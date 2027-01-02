from unittest.mock import Mock

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy.ldm.sam3d_body.model.model import SAM3DBody


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_hand_refinement_passes_previous_estimate_in_decoder_dtype(dtype):
    model = Mock(spec=SAM3DBody)
    model.forward_decoder.return_value = None, [{}]

    # The MHR head returns float32 pose parameters even with a half-precision decoder.
    pose = torch.arange(10, dtype=torch.float32).reshape(2, 5)
    camera = torch.ones(2, 3, dtype=dtype)
    mhr = dict(zip(("pred_pose_raw", "shape", "scale", "hand", "face"), pose.split(1, dim=1)))
    mhr["pred_cam"] = camera
    output = {
        "mhr": mhr,
        "image_embeddings": torch.zeros(2, 4, 1, 1, dtype=dtype),
        "condition_info": torch.zeros(2, 3, dtype=dtype),
    }

    SAM3DBody.run_keypoint_prompt(model, {}, output, torch.zeros(2, 1, 3))

    estimate = model.forward_decoder.call_args.kwargs["prev_estimate"]
    torch.testing.assert_close(estimate, torch.cat([pose.to(dtype), camera], dim=1).unsqueeze(1))
