import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management as model_management
import comfy.supported_models as supported_models
import comfy.supported_models_base as supported_models_base


@pytest.mark.parametrize("model_class", [supported_models.QwenImage, supported_models.QwenImage21])
def test_qwen_image_fp16_follows_load_device(monkeypatch, model_class):
    device_310 = object()
    device_other = object()
    monkeypatch.setattr(model_management, "is_ascend_310", lambda device=None: device is device_310)

    config = model_class({"image_model": "qwen_image"})
    assert config.supported_inference_dtypes_for(device_310) == [torch.float16, torch.bfloat16, torch.float32]
    assert config.supported_inference_dtypes_for(device_other) == [torch.bfloat16, torch.float32]
    # the class-level list is never mutated, so another load on a different device is unaffected
    assert config.supported_inference_dtypes == [torch.bfloat16, torch.float32]


def test_models_without_the_310_flag_keep_their_dtypes(monkeypatch):
    monkeypatch.setattr(model_management, "is_ascend_310", lambda device=None: True)
    config = supported_models_base.BASE({"image_model": "test"})

    assert config.supported_inference_dtypes_for() == [torch.float16, torch.bfloat16, torch.float32]
    config.supported_inference_dtypes = [torch.bfloat16, torch.float32]
    assert config.supported_inference_dtypes_for() == [torch.bfloat16, torch.float32]
