import json

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from comfy.cli_args import args

args.cpu = True

import comfy.memory_management as memory
import comfy.ops as ops
from comfy.text_encoders import qwen4
from script_examples.pack_mxfp6_dense_and_fp8_hc import pack_file, pack_mxfp6_dense_and_fp8_hc
from qwen4_minimal_w4w8_test import _init_missing_linear_weights, _make_tiny_qwen4_config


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
    assert len(report) == 7 + 10
    for key in sd:
        if key not in report:
            assert packed[key] is sd[key]
    model = qwen4.Qwen4(config, torch.float32, "cpu", ops=operations)
    model.load_state_dict(packed)
    model.requires_grad_(False)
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
    assert calls.count("fp8_hc_dense") == 8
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
