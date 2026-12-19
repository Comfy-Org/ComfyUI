from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention  # noqa: E402
import comfy_extras.nodes_sparse_attention as sparse  # noqa: E402


class _Contract:
    api = 1
    architecture = "h3_keyless_core50_v1"
    core_blocks = 50
    token_refiner = "native_qkv"
    token_refiner_blocks = 2
    routing_source = "value"
    retrieval_source = "raw_projected_value"
    projection_attr = "qv_proj"
    qv_order = "q_effective;v"


class _KeylessAttention:
    def __init__(self):
        self.qv_proj = object()
        self.route_norm = object()


class _KeylessDiffusion:
    def __init__(self, *, contract=None):
        self.blocks = [SimpleNamespace(attn=_KeylessAttention()) for _ in range(50)]
        setattr(
            self,
            sparse.KEYLESS_H3_CONTRACT_KEY,
            _Contract() if contract is None else contract,
        )


class _Sampling:
    def percent_to_sigma(self, value):
        return 1.0 - float(value)


class _Patcher:
    def __init__(self, diffusion):
        self.diffusion = diffusion
        self.sampling = _Sampling()
        self.model_options = {"transformer_options": {}}
        self.callbacks = []
        self.replacements = []
        self.clone_calls = 0

    def get_model_object(self, name):
        if name == "diffusion_model":
            return self.diffusion
        if name == "model_sampling":
            return self.sampling
        raise KeyError(name)

    def clone(self):
        self.clone_calls += 1
        clone = _Patcher(self.diffusion)
        clone.model_options = {
            "transformer_options": dict(self.model_options["transformer_options"])
        }
        return clone

    def add_callback_with_key(self, *args):
        self.callbacks.append(args)

    def set_model_patch_replace(self, patch, *keys):
        self.replacements.append((patch, keys))


def _apply(model, *, vsa=False):
    return sparse.apply_block_sparse_attention(
        model,
        tau=1.3,
        topk_ratio=0.0,
        vsa=vsa,
        spark_attn=False,
        start_percent=0.2,
        end_percent=1.0,
        min_tokens=0,
        dense_blocks=set(),
        sink_conditioning="exact_kv_and_rows",
        extra_tokens=0,
        verbose=False,
    )


def test_keyless_contract_requires_qv_route_topology_without_fake_k():
    diffusion = _KeylessDiffusion()
    contract = sparse._keyless_h3_contract(diffusion)

    assert contract is getattr(diffusion, sparse.KEYLESS_H3_CONTRACT_KEY)
    assert all(hasattr(block.attn, "qv_proj") for block in diffusion.blocks)
    assert all(not hasattr(block.attn, "qkv_proj") for block in diffusion.blocks)
    assert all(not hasattr(block.attn, "k_norm") for block in diffusion.blocks)


def test_malformed_explicit_keyless_contract_fails_closed():
    diffusion = _KeylessDiffusion(
        contract=SimpleNamespace(
            api=1,
            architecture="h3_keyless_core50_v1",
            core_blocks=50,
            token_refiner="native_qkv",
            token_refiner_blocks=2,
            routing_source="key",
            retrieval_source="raw_projected_value",
            projection_attr="qv_proj",
            qv_order="q_effective;v",
        )
    )

    with pytest.raises(ValueError, match="routing_source"):
        sparse._keyless_h3_contract(diffusion)


@pytest.mark.parametrize(
    ("selection", "topk_ratio", "token_aug", "sink_q", "key_order_from"),
    [
        ({"selection": "sol-attn", "tau": 1.3}, 0.0, 64, [2, 3], None),
        ({"selection": "sla", "keep_percent": 20.0}, 0.2, 64, [2, 3], None),
        ({"selection": "spark-attn", "keep_percent": 20.0}, 0.2, 0, [0, 3], 192),
    ],
)
def test_keyless_sparse_methods_use_generic_override(
    monkeypatch, selection, topk_ratio, token_aug, sink_q, key_order_from,
):
    class NativeH3:
        pass

    class KeylessNativeSubclass(_KeylessDiffusion, NativeH3):
        pass

    monkeypatch.setattr(sparse, "MiniMaxH3Model", NativeH3)
    source = _Patcher(KeylessNativeSubclass())

    patched, = sparse.BlockSparseAttention.execute(
        source, selection, 0.0, 1.0, min_tokens=0, extra_tokens=64,
        sink_conditioning="text_and_audio",
    ).result
    options = patched.model_options["transformer_options"]

    assert source.clone_calls == 1
    assert source.model_options["transformer_options"] == {}
    assert set(options) == {"optimized_attention_override"}
    assert patched.replacements == []
    assert len(patched.callbacks) == 2

    options["minimax_h3_layout"] = SimpleNamespace(
        seq_len=256,
        segments=[(0, 64, "text"), (64, 128, "ref_video"), (128, 192, "audio"), (192, 256, "video")],
    )
    q, route, v = (torch.full((1, 1, 256, 128), value, dtype=torch.bfloat16) for value in (1, 2, 3))
    calls = []

    def sol_attn(q_in, route_in, v_in, **kwargs):
        assert q_in.data_ptr() == q.data_ptr()
        assert route_in.data_ptr() == route.data_ptr()
        assert v_in.data_ptr() == v.data_ptr()
        calls.append(kwargs)
        return v_in

    monkeypatch.setattr(sparse, "_ineligible", lambda *args: None)
    monkeypatch.setattr(sparse.ck, "sol_attn", sol_attn)
    out = optimized_attention(
        *(AttentionTensorContainer(tensor) for tensor in (q, route, v)), 1,
        skip_reshape=True, transformer_options=options,
    )

    torch.testing.assert_close(out, v.reshape(1, 256, 128))
    call, = calls
    assert call["sink_blocks"] == [0, 3]
    assert call["sink_q"] == sink_q
    assert call["topk_ratio"] == topk_ratio
    assert call["token_aug"] == token_aug
    assert call.get("key_order_from") == key_order_from


def test_keyless_vsa_fails_before_clone_or_callback_installation(monkeypatch):
    class NativeH3:
        pass

    class KeylessNativeSubclass(_KeylessDiffusion, NativeH3):
        pass

    monkeypatch.setattr(sparse, "MiniMaxH3Model", NativeH3)
    source = _Patcher(KeylessNativeSubclass())

    with pytest.raises(ValueError, match="VSA selection is not compatible"):
        _apply(source, vsa=True)

    assert source.clone_calls == 0
    assert source.model_options["transformer_options"] == {}
    assert source.callbacks == []


def test_native_h3_still_installs_chunked_block_producer(monkeypatch):
    class NativeH3:
        def __init__(self):
            self.blocks = [
                SimpleNamespace(attn=SimpleNamespace(to_gate_compress=None))
                for _ in range(3)
            ]

    monkeypatch.setattr(sparse, "MiniMaxH3Model", NativeH3)
    source = _Patcher(NativeH3())

    patched = _apply(source, vsa=False)

    assert len(patched.replacements) == 3
    assert all(keys == ("dit", "double_block", i) for i, (_, keys) in enumerate(patched.replacements))
