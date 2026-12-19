import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_api.latest import Types
from comfy_extras.nodes_mesh_postprocess import BakeTextureFromViews


def bake_plane(second_exposure, camera_offset=0.5, **options):
    size = 64
    mesh = Types.MESH(
        vertices=torch.tensor([[[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]]]),
        faces=torch.tensor([[[0, 1, 2], [0, 2, 3]]]),
        uvs=torch.tensor([[[0., 0.], [1., 0.], [1., 1.], [0., 1.]]]),
    )
    cameras, images = [], []
    for x, exposure in ((-camera_offset, 1.0), (camera_offset, second_exposure)):
        cameras.append({
            "position": {"x": x, "y": 0., "z": 2.}, "target": {"x": x, "y": 0., "z": 0.},
            "cameraType": "orthographic", "frustum": {"top": 1., "bottom": -1.},
        })
        # The green stripe on the right is visible only to the second camera.
        surface_x = x + (torch.arange(size) + 0.5) * 2 / size - 1
        row = torch.where(surface_x[:, None] > 0.6, torch.tensor([0.3, 0.6, 0.2]), torch.tensor([0.2, 0.3, 0.4]))
        row[surface_x.abs() > 1] = 0
        images.append((row * exposure).expand(size, size, 3))
    return BakeTextureFromViews.execute(mesh, torch.stack(images), size, 4.0, camera_info=cameras, **options).result


def test_matches_exposure_using_the_shared_surface():
    option = next(i for i in BakeTextureFromViews.define_schema().inputs if i.id == "match_exposure")
    assert option.optional and option.default is False
    default, confidence = bake_plane(1.1)
    off, _ = bake_plane(1.1, match_exposure=False)
    matched, matched_confidence = bake_plane(1.1, match_exposure=True)

    torch.testing.assert_close(default, off, atol=0, rtol=0)
    torch.testing.assert_close(matched_confidence, confidence)
    # Left, centre and right texels see the first camera, both cameras and the second camera, respectively.
    expected = torch.tensor([[0.2, 0.3, 0.4], [0.2, 0.3, 0.4], [0.3, 0.6, 0.2]])
    torch.testing.assert_close(default[0, 32, [8, 32, 56]], expected * torch.tensor([[1.], [1.05], [1.1]]))
    torch.testing.assert_close(matched[0, 32, [8, 32, 56]], expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize(("second_exposure", "gain"), [(0.5, 1.15), (1.5, 0.85)])
def test_limits_exposure_correction(second_exposure, gain):
    matched, _ = bake_plane(second_exposure, match_exposure=True)
    expected = torch.tensor([0.3, 0.6, 0.2]) * second_exposure * gain
    torch.testing.assert_close(matched[0, 32, 56], expected)


@pytest.mark.parametrize(("second_exposure", "camera_offset"), [(1., 0.5), (1.1, 1.)],
                         ids=["same-exposure", "no-overlap"])
def test_keeps_exposure_when_no_correction_is_needed_or_possible(second_exposure, camera_offset):
    original, _ = bake_plane(second_exposure, camera_offset)
    matched, _ = bake_plane(second_exposure, camera_offset, match_exposure=True)
    torch.testing.assert_close(matched, original)


def test_ignores_masked_overlap():
    masks = torch.zeros(2, 64, 64)
    masks[0, :, :30] = 1
    masks[1, :, 34:] = 1
    original, _ = bake_plane(1.1, camera_offset=0., mask=masks)
    matched, _ = bake_plane(1.1, camera_offset=0., mask=masks, match_exposure=True)
    torch.testing.assert_close(matched, original)
