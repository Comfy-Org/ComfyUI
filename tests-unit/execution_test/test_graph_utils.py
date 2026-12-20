import pytest

from comfy_execution.graph_utils import is_link, is_malformed_link, validate_expanded_graph_links


def test_is_link_accepts_plain_list_with_integer_output_index():
    assert is_link(["node", 0])


def test_is_link_rejects_float_output_index():
    assert not is_link(["node", 0.0])


def test_is_link_rejects_negative_output_index():
    assert not is_link(["node", -1])


def test_is_link_rejects_list_subclasses():
    class LinkList(list):
        pass

    assert not is_link(LinkList(["node", 0]))


def test_is_link_rejects_non_plain_node_id_and_bool_index():
    class NodeId(str):
        pass

    assert not is_link([NodeId("node"), 0])
    assert not is_link(["node", True])


class _StrSubclass(str):
    pass


@pytest.mark.parametrize(
    "value",
    [
        ["1", -1],
        ["1", True],
        ["1", 0.0],
        [_StrSubclass("1"), 0],
        type("ListSubclass", (list,), {})(["1", 0]),
    ],
)
def test_is_malformed_link_flags_link_shapes_is_link_rejects(value):
    assert is_malformed_link(value)


@pytest.mark.parametrize("value", [["1", 0], ["a", "b"], ("1", 0), [1, 0], ["1", 0, 1], "1"])
def test_is_malformed_link_ignores_links_and_non_link_values(value):
    assert not is_malformed_link(value)


def test_validate_expanded_graph_links_rejects_malformed_input_link():
    graph = {"child": {"class_type": "Node", "inputs": {"value": ["parent", -1]}}}

    with pytest.raises(ValueError, match="child"):
        validate_expanded_graph_links([(graph, (["child", 0],))])


def test_validate_expanded_graph_links_rejects_malformed_output_link():
    graph = {"child": {"class_type": "Node", "inputs": {"value": ["parent", 0]}}}

    with pytest.raises(ValueError, match="output 0"):
        validate_expanded_graph_links([(graph, (["child", 1.0],))])


def test_validate_expanded_graph_links_accepts_valid_expansions():
    graph = {"child": {"class_type": "Node", "inputs": {"value": ["parent", 0], "text": "a"}}}

    validate_expanded_graph_links([(None, ("plain",)), (graph, (["child", 0], 5))])
