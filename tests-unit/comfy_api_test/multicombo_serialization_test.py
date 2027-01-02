import logging

import pytest

from comfy_api.latest._io import Autogrow, Combo, DynamicCombo, FolderType, MultiCombo, PriceBadge, Schema, UploadType


def test_multicombo_serializes_multi_select_as_object():
    multi_combo = MultiCombo.Input(
        id="providers",
        options=["a", "b", "c"],
        default=["a"],
    )

    serialized = multi_combo.as_dict()

    assert serialized["multiselect"] is True
    assert "multi_select" in serialized
    assert serialized["multi_select"] == {}


def test_multicombo_serializes_multi_select_with_placeholder_and_chip():
    multi_combo = MultiCombo.Input(
        id="providers",
        options=["a", "b", "c"],
        default=["a"],
        placeholder="Select providers",
        chip=True,
    )

    serialized = multi_combo.as_dict()

    assert serialized["multiselect"] is True
    assert serialized["multi_select"] == {
        "placeholder": "Select providers",
        "chip": True,
    }


def test_combo_does_not_serialize_multiselect():
    """Regular Combo should not have multiselect in its serialized output."""
    combo = Combo.Input(
        id="choice",
        options=["a", "b", "c"],
    )

    serialized = combo.as_dict()

    # Combo sets multiselect=False, but prune_dict keeps False (not None),
    # so it should be present but False
    assert serialized.get("multiselect") is False
    assert "multi_select" not in serialized


def _validate_combo_values(val, combo_options, is_multiselect):
    """Reproduce the validation logic from execution.py for testing."""
    if is_multiselect and isinstance(val, list):
        return [v for v in val if v not in combo_options]
    else:
        return [val] if val not in combo_options else []


def test_multicombo_validation_accepts_valid_list():
    options = ["a", "b", "c"]
    assert _validate_combo_values(["a", "b"], options, True) == []


def test_multicombo_validation_rejects_invalid_values():
    options = ["a", "b", "c"]
    assert _validate_combo_values(["a", "x"], options, True) == ["x"]


def test_multicombo_validation_accepts_empty_list():
    options = ["a", "b", "c"]
    assert _validate_combo_values([], options, True) == []


def test_combo_validation_rejects_list_even_with_valid_items():
    """A regular Combo should not accept a list value."""
    options = ["a", "b", "c"]
    invalid = _validate_combo_values(["a", "b"], options, False)
    assert len(invalid) > 0


def test_multicombo_serializes_upload_and_selection_counts():
    multi_combo = MultiCombo.Input(
        id="image",
        options=["a.png", "b.png"],
        default=[],
        upload=UploadType.image,
        image_folder=FolderType.input,
        min=0,
        max=1,
    )

    serialized = multi_combo.as_dict()

    assert serialized["image_upload"] is True
    assert serialized["image_folder"] == "input"
    assert serialized["min"] == 0
    assert serialized["max"] == 1
    assert serialized["multi_select"] == {}


def _bounded_without_upload():
    return MultiCombo.Input("files", options=["a", "b"], min=0, max=2)


@pytest.mark.parametrize("make_input,expected_id", [
    pytest.param(lambda: Autogrow.Input("group", template=Autogrow.TemplatePrefix(_bounded_without_upload(), prefix="files", max=3)), "group.files", id="autogrow"),
    pytest.param(lambda: DynamicCombo.Input("mode", options=[
        DynamicCombo.Option("one", [_bounded_without_upload()]),
        DynamicCombo.Option("two", [_bounded_without_upload()]),
    ]), "mode.files", id="dynamic-combo"),
    pytest.param(lambda: DynamicCombo.Input("outer", options=[
        DynamicCombo.Option("one", [DynamicCombo.Input("inner", options=[DynamicCombo.Option("a", [_bounded_without_upload()])])]),
    ]), "outer.inner.files", id="nested-dynamic-combo"),
])
def test_multicombo_bounds_without_upload_warn_inside_dynamic_inputs(caplog, request, make_input, expected_id):
    node_id = f"Nested_{request.node.callspec.id}"
    schema = Schema(node_id=node_id, inputs=[make_input()])
    schema.finalize()

    with caplog.at_level(logging.WARNING):
        schema.validate()
        schema.validate()

    assert caplog.messages == [f"{node_id}: MultiCombo min and max are ignored without upload on ['{expected_id}']"]


@pytest.mark.parametrize("kwargs,warns", [
    pytest.param({"extra_dict": {"image_upload": True}, "min": 0, "max": 1}, False, id="upload-in-extra-dict"),
    pytest.param({"extra_dict": {"min": 2, "max": 2}}, True, id="bounds-in-extra-dict"),
])
def test_multicombo_bounds_warning_reads_serialized_options(caplog, request, kwargs, warns):
    node_id = f"Extra_{request.node.callspec.id}"
    schema = Schema(node_id=node_id, inputs=[MultiCombo.Input("files", options=["a", "b"], **kwargs)])
    schema.finalize()

    with caplog.at_level(logging.WARNING):
        schema.validate()

    assert caplog.messages == ([f"{node_id}: MultiCombo min and max are ignored without upload on ['files']"] if warns else [])


def test_multicombo_bounds_warning_waits_for_a_valid_schema(caplog):
    broken = Schema(node_id="WarnAfterValidate", inputs=[_bounded_without_upload()], price_badge=PriceBadge(expr=""))
    broken.finalize()
    fixed = Schema(node_id="WarnAfterValidate", inputs=[_bounded_without_upload(), MultiCombo.Input("more", options=["a"], max=1)])
    fixed.finalize()

    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError):
            broken.validate()
        fixed.validate()

    assert caplog.messages == ["WarnAfterValidate: MultiCombo min and max are ignored without upload on ['files', 'more']"]
