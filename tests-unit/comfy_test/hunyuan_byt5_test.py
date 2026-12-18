import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy.text_encoders.hunyuan_image import HunyuanImageTokenizer  # noqa: E402


def test_byt5_glyph_text_is_literal():
    tokens = HunyuanImageTokenizer().tokenize_with_weights('a sign that says "OPEN (24h)"')["byt5"][0]
    assert [t for t, _ in tokens] == [b + 3 for b in 'Text "OPEN (24h)". '.encode("utf-8")] + [1]
    assert all(w == 1.0 for _, w in tokens)
