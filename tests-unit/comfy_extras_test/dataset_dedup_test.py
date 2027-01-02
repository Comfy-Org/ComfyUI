import pytest
import torch

from comfy_extras.nodes_dataset import ImageDeduplicationNode


@pytest.mark.parametrize("threshold, kept", [
    (1.0, [0, 1, 2]),
    (63 / 64, [0, 2]),
    (62 / 64, [0]),
])
def test_dedup_compares_only_kept_images_at_threshold(threshold, kept):
    images = torch.zeros(4, 8, 8, 3)
    images[1, 0, 0] = 1
    images[2, 0, :2] = 1
    images[3] = images[1]

    result = ImageDeduplicationNode.execute([images], similarity_threshold=[threshold]).args[0]

    assert torch.equal(torch.cat(result), images[kept])
