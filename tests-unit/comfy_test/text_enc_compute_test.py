import pytest
import torch

import comfy.cli_args

if not torch.cuda.is_available():
    comfy.cli_args.args.cpu = True

import comfy.model_management as model_management
from comfy.cli_args import parser


def test_bf16_text_enc_compute_cli():
    assert parser.parse_args(["--bf16-text-enc-compute"]).bf16_text_enc_compute is True


def test_fp32_text_enc_compute_choice_is_removed():
    with pytest.raises(SystemExit):
        parser.parse_args(["--fp32-text-enc-compute"])


def test_text_encoder_compute_dtype(monkeypatch):
    monkeypatch.setattr(model_management.args, "bf16_text_enc_compute", False)
    assert model_management.text_encoder_compute_dtype() is torch.float32

    monkeypatch.setattr(model_management.args, "bf16_text_enc_compute", True)
    assert model_management.text_encoder_compute_dtype() is torch.bfloat16
