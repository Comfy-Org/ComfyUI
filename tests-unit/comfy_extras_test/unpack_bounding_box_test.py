import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_images import BoundingBox, UnpackBoundingBox  # noqa: E402


def test_unpacks_fields_in_order():
    box = {"x": 10, "y": 20, "width": 300, "height": 400}

    assert UnpackBoundingBox.execute(box).result == (10, 20, 300, 400)


def test_round_trips_primitive_bounding_box():
    box = BoundingBox.execute(1, 2, 3, 4).result[0]

    assert UnpackBoundingBox.execute(box).result == (1, 2, 3, 4)


def test_unpacks_single_detection_from_detector_output():
    detections = [[{"x": 10.4, "y": 20.6, "width": 300.0, "height": 400.2, "label": "cat", "score": 0.9}]]

    result = UnpackBoundingBox.execute(detections).result

    assert result == (10, 21, 300, 400)
    assert all(isinstance(v, int) for v in result)


@pytest.mark.parametrize("boxes", [[], [[]], [[{"x": 1, "y": 2, "width": 3, "height": 4}] * 2]])
def test_rejects_zero_or_several_boxes(boxes):
    with pytest.raises(ValueError, match="exactly one bounding box"):
        UnpackBoundingBox.execute(boxes)


def test_schema_has_four_int_outputs():
    schema = UnpackBoundingBox.define_schema()

    assert [o.display_name for o in schema.outputs] == ["x", "y", "width", "height"]
    assert {o.io_type for o in schema.outputs} == {"INT"}
