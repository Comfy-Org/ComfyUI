import types

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy.model_state import ModelState
from comfy.sd1_clip import SDClipModel
from comfy.text_encoders.qwen35 import Qwen35ClipModel


class VisionModel:
    def __init__(self):
        self.table = torch.arange(64, dtype=torch.float32).reshape(8, 8)
        self.embeds = None
        self.positions = None

    def get_input_embeddings(self):
        return lambda ids, out_dtype: self.table[ids].to(out_dtype)

    def preprocess_embed(self, embed, device):
        return embed["data"], embed["grid"]

    def generate(self, embeds, *args, **kwargs):
        self.embeds = embeds
        self.positions = kwargs["position_ids"]
        return [3]


def generate(tokens, metadata):
    transformer = VisionModel()
    clip = types.SimpleNamespace(
        transformer=transformer, execution_device=torch.device("cpu"),
        special_tokens={"pad": -1}, model_state=ModelState(metadata=metadata),
    )
    clip.process_tokens = types.MethodType(SDClipModel.process_tokens, clip)
    result = Qwen35ClipModel.generate(
        clip, {"qwen35": tokens}, do_sample=False, max_length=1,
        temperature=1.0, top_k=0, top_p=1.0, min_p=0.0,
        repetition_penalty=1.0, seed=0, mtp=False,
    )
    assert result == [3]
    return transformer


def image():
    return {"type": "image", "data": torch.full((4, 8), 0.5), "grid": torch.tensor([[1, 4, 4]])}


@pytest.mark.parametrize("position", [0, 127, 407])
def test_resumed_image_positions_start_at_saved_position_not_cache_length(position):
    model = generate([[(1, 1.0), (image(), 1.0), (2, 1.0)]],
                     {"pending": [7], "position": position, "length": 2048})
    expected = torch.tensor([
        [0, 1, 2, 2, 2, 2, 4],
        [0, 1, 2, 2, 3, 3, 4],
        [0, 1, 2, 3, 2, 3, 4],
    ]) + position
    torch.testing.assert_close(model.positions, expected.to(model.positions.dtype), rtol=0, atol=0)
    assert torch.equal(model.embeds[0, :2], model.table[[7, 1]])
    assert torch.equal(model.embeds[0, 2:6], torch.full((4, 8), 0.5))
    assert torch.equal(model.embeds[0, -1], model.table[2])


def test_resumed_turn_can_append_multiple_images():
    model = generate([[(1, 1.0), (image(), 1.0), (2, 1.0), (image(), 1.0), (3, 1.0)]],
                     {"pending": [7], "position": 407, "length": 2048})
    expected = torch.tensor([
        [0, 1, 2, 2, 2, 2, 4, 5, 5, 5, 5, 7],
        [0, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6, 7],
        [0, 1, 2, 3, 2, 3, 4, 5, 6, 5, 6, 7],
    ]) + 407
    torch.testing.assert_close(model.positions, expected.to(model.positions.dtype), rtol=0, atol=0)


def test_first_image_turn_keeps_its_existing_positions():
    model = generate([[(1, 1.0), (image(), 1.0), (2, 1.0)]], {})
    expected = torch.tensor([
        [0, 1, 1, 1, 1, 3],
        [0, 1, 1, 2, 2, 3],
        [0, 1, 2, 1, 2, 3],
    ])
    torch.testing.assert_close(model.positions, expected.to(model.positions.dtype), rtol=0, atol=0)


def test_text_continuation_keeps_its_existing_positions_and_pending_token():
    model = generate([[(1, 1.0), (2, 1.0)]], {"pending": [7], "position": 407})
    assert torch.equal(model.positions, torch.tensor([[407, 408, 409]]))
    assert torch.equal(model.embeds[0], model.table[[7, 1, 2]])


def test_continuation_still_requires_one_sequence():
    with pytest.raises(ValueError, match="one .*sequence"):
        generate([[(1, 1.0)], [(2, 1.0)]], {"pending": [7], "position": 407})
