import pytest
import torch

from comfy import model_detection, supported_models, utils
from comfy.ldm.hunyuan_video import movieroll
from comfy.ldm.hunyuan_video.model import HunyuanVideo
from comfy.model_sampling import time_snr_shift


def test_movieroll_detection():
    sd = {
        "img_in.proj.weight": torch.empty(2048, 65, 1, 1, 1, device="meta"),
        "final_layer.linear.weight": torch.empty(32, 2048, device="meta"),
        "txt_in.input_embedder.weight": torch.empty(2048, 3584, device="meta"),
        "txt_in.individual_token_refiner.blocks.0.norm1.weight": torch.empty(0),
        "cond_type_embedding.weight": torch.empty(0),
        "byt5_in.fc1.weight": torch.empty(0),
    }
    for i in range(54):
        sd[f"double_blocks.{i}.img_attn_qkv.weight"] = torch.empty(0)
    assert type(model_detection.model_config_from_unet(sd, "")) is supported_models.MovieRoll
    sd["vision_in.proj.0.weight"] = torch.empty(1152)
    assert type(model_detection.model_config_from_unet(sd, "")) is supported_models.HunyuanVideo15
    sd["img_in.proj.weight"] = torch.empty(2048, 98, 1, 1, 1, device="meta")
    assert type(model_detection.model_config_from_unet(sd, "")) is supported_models.HunyuanVideo15_SR_Distilled
    del sd["vision_in.proj.0.weight"]
    sd["img_in.proj.weight"] = torch.empty(2048, 129, 1, 1, 1, device="meta")
    assert type(model_detection.model_config_from_unet(sd, "")) is supported_models.HunyuanImage21Refiner


def test_history_visibility_and_replacement():
    config = dict(in_channels=65, out_channels=32, patch_size=[1, 1, 1], hidden_size=32,
                  num_heads=2, depth=7, depth_single_blocks=0, axes_dim=[4, 6, 6], theta=256,
                  mlp_ratio=2, qkv_bias=True, context_in_dim=16, vec_in_dim=None, vision_in_dim=None,
                  byt5=False, guidance_embed=False, meanflow=False, meanflow_sum=False,
                  use_cond_type_embedding=True, operations=torch.nn)
    model = movieroll.MovieRoll(**config)
    reference = HunyuanVideo(**config)
    reference.load_state_dict(model.state_dict())
    history = [[] for _ in range(7)]
    x = torch.randn(1, 32, 5, 1, 2)
    text = torch.randn(1, 3, 16)
    t = torch.tensor([1000.])
    result = model(x, t, text, history=history, chunk_lengths=[5])
    expected = reference(torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 0, 0, 33)), t, text)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
    assert not any(history)

    # Two different histories must change only the image output of one block.
    block = model.double_blocks[0]
    img, txt, vec = torch.randn(1, 2, 32), torch.randn(1, 3, 32), torch.randn(1, 1, 32)
    pe = model.pe_embedder(torch.zeros(1, 2, 3))
    past = torch.randn(2, 1, 2, 4, 16)
    a, ta, _ = movieroll._block(block, img.clone(), txt.clone(), vec, None, pe, [past], {})
    b, tb, _ = movieroll._block(block, img, txt, vec, None, pe, [-past], {})
    torch.testing.assert_close(ta, tb)
    assert not torch.allclose(a, b)

    for n in (5, 4, 4):
        model(x[:, :, :n], torch.zeros(1), None, history=history)
    assert [sum(k.shape[2] for k, _ in layer) for layer in history] == [26] * 6 + [18]
    before = [len(layer) for layer in history]
    model(x, torch.tensor([200., 500.]), text, history=history, chunk_lengths=[1, 4])
    assert [len(layer) for layer in history] == before


@pytest.mark.parametrize("chunks", [1, 2, 5, 19, 20])
def test_rollout(chunks):
    calls = []
    writes = []

    class Denoiser:
        double_blocks = [None]

        def __call__(self, x, t, context, history, transformer_options, **kwargs):
            if context is None:
                assert t.item() == 0
                writes.append((len(history[0]), x.shape[2]))
                history[0].append(len(writes))
                return
            calls.append((x.clone(), t))
            return torch.ones_like(x)

    sigmas = time_snr_shift(5, torch.arange(1000, -1, -200) / 1000)
    progress = utils.ProgressBar(chunks + 4)
    samples = movieroll.rollout(Denoiser(), torch.zeros(1), None, (1, 32, 4 * chunks + 1, 1, 1), sigmas, 42, {}, progress)
    assert len(calls) == chunks + 4
    assert len(writes) == (23 if chunks == 20 else chunks - 1)
    assert [i for i, (prev, _) in enumerate(writes) if prev == 0] == [i for i in (0, 18) if i < chunks - 1]
    assert samples.shape[2] == 4 * chunks + 1
    torch.testing.assert_close(samples[:, :, :5], calls[0][0] - 1)
    for r, (x, t) in enumerate(calls):
        torch.testing.assert_close(t, sigmas[:min(r + 1, 5)].flip(0) * 1000)
        if r < chunks:
            n = 5 if r == 0 else 4
            end = 5 + 4 * r
            torch.testing.assert_close(samples[:, :, end - n:end], x[:, :, -n:] - 1)


def test_movieroll_quant_detection():
    sd = {
        "img_in.proj.weight": torch.empty(2048, 65, 1, 1, 1, device="meta"),
        "final_layer.linear.weight": torch.empty(32, 2048, device="meta"),
        "txt_in.input_embedder.weight": torch.empty(2048, 3584, device="meta"),
        "txt_in.individual_token_refiner.blocks.0.norm1.weight": torch.empty(0),
        "cond_type_embedding.weight": torch.empty(0),
        "byt5_in.fc1.weight": torch.empty(0),
    }
    for i in range(54):
        sd[f"double_blocks.{i}.img_attn_qkv.weight"] = torch.empty(0)
    cfg = model_detection.model_config_from_unet(sd, "")
    assert type(cfg) is supported_models.MovieRoll

    # ComfyUI-native quantized weights carry comfy_quant alongside weight_scale and must be allowed.
    comfy_quant_sd = dict(sd)
    comfy_quant_sd["double_blocks.0.img_attn_qkv.weight_scale"] = torch.empty(1, device="meta")
    comfy_quant_sd["double_blocks.0.img_attn_qkv.comfy_quant"] = torch.empty(1, device="meta")
    model = cfg.get_model(comfy_quant_sd, device="meta")
    assert model is not None

    # 4-bit packed linear weights halve the second dimension; routing and logical width must still resolve to 3584.
    packed_sd = dict(comfy_quant_sd)
    packed_sd["txt_in.input_embedder.weight"] = torch.empty(2048, 1792, dtype=torch.uint8, device="meta")
    packed_cfg = model_detection.model_config_from_unet(packed_sd, "")
    assert type(packed_cfg) is supported_models.MovieRoll
    packed_model = packed_cfg.get_model(packed_sd, device="meta")
    assert packed_model.diffusion_model.txt_in.input_embedder.in_features == 3584

    # Raw MovieRoll INT8 (weight_scale without comfy_quant) and folded AdaLN must be rejected.
    raw_int8_sd = dict(sd)
    raw_int8_sd["double_blocks.0.img_attn_qkv.weight_scale"] = torch.empty(1, device="meta")
    with pytest.raises(ValueError):
        cfg.get_model(raw_int8_sd, device="meta")

    folded_sd = dict(sd)
    folded_sd["adaln_basis"] = torch.empty(1, device="meta")
    with pytest.raises(ValueError):
        cfg.get_model(folded_sd, device="meta")


def test_generate_model_sampling_and_empty_mask(monkeypatch):
    from comfy import model_base

    class DummySampling:
        def __init__(self, scale):
            self.scale = scale

        def sigma(self, timesteps):
            return timesteps * self.scale

    captured = {}

    def fake_rollout(dit, context, byt5, shape, sigmas, seed, options, progress):
        captured["context_shape"] = tuple(context.shape)
        captured["sigmas"] = sigmas.clone()
        return torch.zeros(shape)

    monkeypatch.setattr(movieroll, "rollout", fake_rollout)

    class DummyModel:
        def __init__(self):
            self.diffusion_model = None
            self.model_sampling = DummySampling(0.001)

        def get_dtype_inference(self):
            return torch.float32

        def process_latent_out(self, x):
            return x

    dummy = DummyModel()
    patched = DummySampling(0.002)
    # Empty mask (all zeros) should not produce a zero-token context.
    positive = (torch.randn(1, 4, 16), {"attention_mask": torch.zeros(1, 4, dtype=torch.long)})
    model_base.MovieRoll.generate(dummy, positive, (1, 32, 5, 1, 1), 0, torch.device("cpu"), {}, model_sampling=patched)
    assert captured["context_shape"] == (1, 4, 16)
    torch.testing.assert_close(captured["sigmas"], torch.arange(1000, -1, -200, dtype=torch.float32) * 0.002)

    # Normal mask keeps only active tokens.
    positive2 = (torch.randn(1, 4, 16), {"attention_mask": torch.tensor([[1, 1, 0, 0]])})
    model_base.MovieRoll.generate(dummy, positive2, (1, 32, 5, 1, 1), 0, torch.device("cpu"), {})
    assert captured["context_shape"] == (1, 2, 16)
    torch.testing.assert_close(captured["sigmas"], torch.arange(1000, -1, -200, dtype=torch.float32) * 0.001)
