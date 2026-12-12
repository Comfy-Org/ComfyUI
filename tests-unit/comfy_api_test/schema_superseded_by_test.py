import pytest

from comfy_api.latest import io


def _make_node(**schema_kwargs):
    class _Node(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="TestSupersededNode",
                display_name="Test Superseded Node",
                category="test",
                inputs=[],
                outputs=[io.Int.Output()],
                **schema_kwargs,
            )

        @classmethod
        def execute(cls):
            return io.NodeOutput(1)

    return _Node


def test_superseded_by_and_sunset_date_are_serialized():
    info = _make_node(superseded_by="TestReplacementNode", sunset_date="2027-02-10").GET_NODE_INFO_V1()

    assert info["superseded_by"] == "TestReplacementNode"
    assert info["sunset_date"] == "2027-02-10"
    assert info["deprecated"] is False


def test_superseded_by_and_sunset_date_default_to_none():
    info = _make_node().GET_NODE_INFO_V1()

    assert info["superseded_by"] is None
    assert info["sunset_date"] is None


@pytest.mark.parametrize("sunset_date", ["Feb 10 2027", "2027-13-01", "", "20270210", "2027-W06-3"])
def test_invalid_sunset_date_is_rejected(sunset_date):
    with pytest.raises(ValueError, match="sunset_date"):
        _make_node(sunset_date=sunset_date).GET_NODE_INFO_V1()


@pytest.mark.parametrize("superseded_by", ["", "TestSupersededNode"])
def test_invalid_superseded_by_is_rejected(superseded_by):
    with pytest.raises(ValueError, match="superseded_by"):
        _make_node(superseded_by=superseded_by).GET_NODE_INFO_V1()


def test_new_fields_do_not_shift_positional_schema_arguments():
    schema = io.Schema("Legacy", "Legacy", "test", [], [], [], "", [], False, False, False, True)

    assert schema.is_experimental is True
    assert schema.superseded_by is None
