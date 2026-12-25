import json
import runpy

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from comfy.cli_args import args

with pytest.MonkeyPatch.context() as patch:
    patch.setattr(args, "cpu", not torch.cuda.is_available())
    from qwen4_minimal_w4w8_test import _init_missing_linear_weights, _make_tiny_qwen4_config

import comfy.memory_management as memory
import comfy.ops as ops
from comfy.text_encoders import qwen4
from script_examples.pack_mxfp6_dense_and_fp8_hc import pack_file, pack_mxfp6_dense_and_fp8_hc


def test_collection_preserves_cpu_mode(monkeypatch):
    monkeypatch.setattr(args, "cpu", torch.cuda.is_available())
    before = args.cpu
    runpy.run_path(__file__)
    assert args.cpu == before


@pytest.mark.parametrize("mode", ["e2m3", "e3m2"])
@pytest.mark.parametrize("hc", [False, True])
def test_packed_linear_round_trip_and_offload(mode, hc):
    torch.manual_seed(23)
    prefix = "model.layers.1." + ("mlp_hyper_connection.input_mix_weight_down." if hc else "self_attn.o_proj.")
    weight = torch.randn(128, 256)
    packed, report = pack_mxfp6_dense_and_fp8_hc({prefix + "weight": weight}, mode, hc_per_row=hc)
    stats = report[prefix + "weight"]
    assert stats["cosine"] > (0.998 if mode == "e3m2" else 0.999)
    assert stats["snr_db"] > 24
    sd = {key.removeprefix(prefix): value for key, value in packed.items()}
    linear = ops.mixed_precision_ops(compute_dtype=torch.float32).Linear(256, 128, bias=False)
    linear.load_state_dict(sd)
    assert linear.layout_type == ("FP8HCLinear" if hc else "MXFP6Linear")
    linear.to(dtype=torch.bfloat16).to(dtype=torch.float32)
    linear.load_state_dict(linear.state_dict())
    signature = []
    assert qwen4._packed_graph_safe(linear, torch.device("cpu"), signature)
    assert signature and not qwen4._packed_graph_safe(linear, torch.device("meta"), [])
    buffer = torch.empty(memory.vram_aligned_size(linear.weight), dtype=torch.uint8)
    resident, = memory.interpret_gathered_like([linear.weight], buffer)
    resident.copy_(linear.weight)
    ref = resident.dequantize()
    assert torch.equal(ref, linear.weight.dequantize())
    assert torch.equal(resident.requantize_from_float(ref).dequantize(), ref)
    x = torch.randn(1, 4, 256)
    assert torch.equal(linear(x), F.linear(x, ref))
    linear.weight_function = [lambda w: w * 2]
    assert torch.equal(linear(x), F.linear(x, ref * 2))
    linear.weight_function = []
    linear.load_state_dict({"weight": weight})
    assert linear.quant_format is None and torch.equal(linear(x), F.linear(x, weight))


def test_g32_conversion_and_invalid_scales():
    prefix = "model.layers.3.linear_attn.in_proj_z."
    key = prefix + "weight"
    sd = {key: torch.randint(-127, 128, (32, 128), dtype=torch.int8),
          prefix + "weight_scale": torch.rand(32, 4).half(),
          prefix + "comfy_quant": torch.tensor(list(json.dumps({"format": "w8a8_g32"}).encode()), dtype=torch.uint8)}
    result, _ = pack_mxfp6_dense_and_fp8_hc(sd, fp32_scales=True)
    assert result[prefix + "weight_scale"].dtype == torch.float32
    assert sd[key].dtype == torch.int8
    linear = ops.mixed_precision_ops().Linear(128, 32, bias=False)
    result[prefix + "weight_scale"] = torch.ones(32, 3)
    with pytest.raises(ValueError, match="Invalid mxfp6"):
        linear.load_state_dict({k.removeprefix(prefix): v for k, v in result.items()})


def test_packed_hybrid_forward(monkeypatch):
    torch.manual_seed(61)
    config = _make_tiny_qwen4_config()
    operations = ops.mixed_precision_ops(compute_dtype=torch.float32, full_precision_mm=True)
    original = qwen4.Qwen4(config, torch.float32, "cpu", ops=operations)
    _init_missing_linear_weights(original, device="cpu", dtype=torch.float32)
    sd = original.state_dict()
    packed, report = pack_mxfp6_dense_and_fp8_hc(sd)
    assert len(report) == 7 + 14
    for key in sd:
        if key not in report:
            assert packed[key] is sd[key]
    model = qwen4.Qwen4(config, torch.float32, "cpu", ops=operations)
    model.load_state_dict(packed)
    model.requires_grad_(False)
    for module in model.modules():
        module.comfy_force_cast_weights = True
    calls = []
    resolve = ops.resolve_comfy_kitchen_nvrtc_op

    def record(name, device):
        if name in ("fp8_hc_down", "fp8_hc_dense", "mxfp6_dense"):
            calls.append(name)
        return resolve(name, device)

    monkeypatch.setattr(ops, "resolve_comfy_kitchen_nvrtc_op", record)
    tokens = torch.tensor([[4, 12, 33, 127]])
    with ops.use_quantized_matmul(model, torch.device("cpu")):
        logits, _ = model.forward_logits(tokens, last_only=True)
    assert torch.isfinite(logits).all()
    assert calls.count("mxfp6_dense") == 7
    assert calls.count("fp8_hc_down") == 2
    assert calls.count("fp8_hc_dense") == 12
    assert model.model.layers[0].mlp_hyper_connection.input_mix_weight_down._full_precision_mm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for per-block replay")
@pytest.mark.parametrize("allow_pdl", [False, True])
def test_packed_block_graph_replay(allow_pdl):
    torch.manual_seed(29)
    config = _make_tiny_qwen4_config(allow_pdl=allow_pdl)
    operations = ops.mixed_precision_ops(compute_dtype=torch.bfloat16)
    source = qwen4.Qwen4(config, torch.bfloat16, "cpu", ops=operations)
    _init_missing_linear_weights(source, device="cpu", dtype=torch.bfloat16)
    packed, _ = pack_mxfp6_dense_and_fp8_hc(source.state_dict())
    device = torch.device("cuda:0")
    results = []
    for enable_graph in (False, True):
        model = qwen4.Qwen4(config, torch.bfloat16, device, ops=operations)
        model.load_state_dict(packed)
        model.requires_grad_(False)
        model.model.enable_block_cuda_graphs = enable_graph
        counters = qwen4.attach_qwen4_execution_counters(model)
        cache = model.create_cache(batch_size=1, max_seq_len=32, device=device, dtype=torch.bfloat16)
        steps = []
        for ids in ([1, 3, 5, 7], [11], [13], [17], [19]):
            logits, cache = model.forward_logits(torch.tensor([ids], device=device), past_key_values=cache, last_only=True)
            steps.append(logits.clone())
        if enable_graph:
            assert counters.graph_block_replays > 0
        results.append(torch.stack(steps))
        model.model.invalidate_cuda_graphs()
    torch.testing.assert_close(*results, atol=5e-3, rtol=5e-3)


def test_file_conversion_preserves_metadata(tmp_path):
    name = "model.language_model.layers.0.self_attn.q_proj"
    source, dest = tmp_path / "input.safetensors", tmp_path / "output.safetensors"
    layers = {name: {"format": "w8a8_g32", "scale_is_amax": False}}
    save_file({name + ".weight": torch.ones(32, 64, dtype=torch.int8), name + ".weight_scale": torch.ones(32, 2)},
              source, metadata={"_quantization_metadata": json.dumps({"layers": layers}), "tag": "test"})
    metrics = pack_file(source, dest)
    assert metrics[name + ".weight"]["packed_bytes"] == 1600
    with safe_open(dest, framework="pt", device="cpu") as f:
        assert f.metadata()["tag"] == "test"
        assert json.loads(f.metadata()["_quantization_metadata"])["layers"][name]["format"] == "mxfp6"
        assert f.get_tensor(name + ".weight_scale").unique().item() == 125
    with pytest.raises(FileExistsError):
        pack_file(source, dest)


@pytest.mark.parametrize("inject", [True, False])
@pytest.mark.parametrize("fmt", ["fp8_hc", "w8a8_g32"])
def test_pre_mix_dispatch_and_fallback(monkeypatch, inject, fmt):
    config = qwen4.Qwen4Config(hidden_size=32, hc_lowrank=32)
    source = qwen4.HyperConnection(config, inject, ops=ops.manual_cast)
    state = {key: torch.randn_like(weight) * 0.01 for key, weight in source.state_dict().items()}
    prefix = "hyper_connection_mixer."
    packed, report = pack_mxfp6_dense_and_fp8_hc({prefix + k: v for k, v in state.items()}, hc_quant=fmt)
    assert len(report) == 2 + inject
    state = {k.removeprefix(prefix): v for k, v in packed.items()}
    hc = qwen4.HyperConnection(config, inject, ops=ops.mixed_precision_ops(compute_dtype=torch.bfloat16))
    hc.load_state_dict(state)
    hc.requires_grad_(False)
    for module in hc.modules():
        module.comfy_force_cast_weights = True
    x = torch.randn(1, 6, 4, 32, dtype=torch.bfloat16)
    resolve = ops.resolve_comfy_kitchen_nvrtc_op
    calls = []

    def fused(rows, norm, dq, ds, uq, us, iq, ins, *, eps, hc_count):
        calls.append(rows)
        assert norm.shape == (4, 32) and hc_count == 4 and eps == hc.hc_norm.eps
        assert ds.shape == (32, 4) and us.shape == (128, 1)
        assert (iq is not None) == (ins is not None) == inject
        return rows[:, :, 0].flatten(0, 1), rows[..., 0].float().flatten(0, 1) if inject else None

    op = None
    op_name = "qwen4_hc_pre_mix_fp8" if fmt == "fp8_hc" else "qwen4_hc_pre_mix_w8a8_g32"
    monkeypatch.setattr(ops, "resolve_comfy_kitchen_nvrtc_op",
                        lambda name, dev: op if name == op_name else resolve(name, dev))
    with ops.use_quantized_matmul(hc, x.device):
        fallback, _ = hc.pre_mix(x)
        assert torch.isfinite(fallback).all()
        op = fused
        mixed, gate = hc.pre_mix(x)
        hc.input_mix_weight_up.weight_function = [lambda w: w]
        hc.pre_mix(x)
        hc.input_mix_weight_up.weight_function = []
        hc.input_mix_weight_down._full_precision_mm = True
        hc.pre_mix(x)
    assert len(calls) == 1 and torch.equal(mixed, x[:, :, 0])
    assert torch.equal(gate, x[..., 0].float()) if inject else gate is None


@pytest.mark.parametrize("dynamic", [False, True])
def test_convert_hc_to_g32(monkeypatch, dynamic):
    config = qwen4.Qwen4Config(hidden_size=32, hc_lowrank=32)
    operations = ops.mixed_precision_ops() if dynamic else ops.manual_cast
    hc = qwen4.HyperConnection(config, dtype=torch.bfloat16, ops=operations)
    _init_missing_linear_weights(hc, device="cpu", dtype=torch.bfloat16)
    hc.requires_grad_(False)
    x = torch.randn(1, 2, 4, 32, dtype=torch.bfloat16)
    expected = hc.pre_mix(x)
    down = hc.input_mix_weight_down
    if dynamic:
        down._v = object()
        down._v_signature = object()
        down._v_weight = down.weight.detach()
        pin = torch.zeros(memory.vram_aligned_size(down.weight), dtype=torch.uint8)
        down._pins = {"weights": {"pin": pin}}
    qwen4.convert_qwen4_hc_to_w8a8_g32(hc)
    if dynamic:
        assert hc.input_mix_weight_down is down and down._v_signature is down._v_weight is None
        assert torch.equal(memory.interpret_gathered_like([down.weight], pin)[0], down.weight)
    assert not hasattr(hc, "_hc_fused_cache")
    assert hc.combined_down_inject.linears == (hc.input_mix_weight_down, hc.block_inject_weight)
    for linear in (hc.input_mix_weight_down, hc.input_mix_weight_up, hc.block_inject_weight):
        assert linear.quant_format == "w8a8_g32" and linear.weight.dtype == torch.int8
        assert linear._dp4a_adapter.qweight.data_ptr() == linear.weight.data_ptr()
        assert linear._dp4a_adapter.w_amax_f16 is linear._dp4a_w_amax
    weight = hc.input_mix_weight_down.weight
    qwen4.convert_qwen4_hc_to_w8a8_g32(hc)
    assert hc.input_mix_weight_down.weight is weight
    if ops.resolve_comfy_kitchen_nvrtc_op("qwen4_hc_pre_mix_w8a8_g32", x.device) is not None:
        torch.testing.assert_close(hc._pre_mix_w8a8_g32(x), expected, atol=0.01, rtol=0.02)
    monkeypatch.setattr(ops, "resolve_comfy_kitchen_nvrtc_op", lambda *args: None)
    torch.testing.assert_close(hc.pre_mix(x), expected, atol=0.01, rtol=0.02)
