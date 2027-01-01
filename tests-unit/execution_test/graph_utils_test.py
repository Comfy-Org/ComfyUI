from comfy_execution.graph_utils import add_graph_prefix


def test_add_graph_prefix_keeps_node_metadata():
    graph = {
        "1": {
            "class_type": "SaveImage",
            "inputs": {"images": ["2", 0]},
            "override_display_id": "7",
            "_meta": {"title": "Save"},
        },
        "2": {"class_type": "EmptyImage", "inputs": {}},
    }
    new_graph, outputs = add_graph_prefix(graph, [["1", 0]], "x.")
    assert new_graph["x.1"]["inputs"] == {"images": ["x.2", 0]}
    assert new_graph["x.1"]["override_display_id"] == "7"
    assert new_graph["x.1"]["_meta"] == {"title": "Save"}
    assert outputs == (["x.1", 0],)
