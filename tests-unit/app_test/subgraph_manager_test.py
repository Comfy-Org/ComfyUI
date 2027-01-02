import pytest

from app import subgraph_manager


@pytest.mark.asyncio
async def test_subgraphs_in_bracketed_directories(tmp_path, monkeypatch):
    root = tmp_path / "ComfyUI [portable]"
    custom_nodes = root / "custom_nodes"
    custom = custom_nodes / "example" / "subgraphs" / "custom.json"
    blueprint = root / "blueprints" / "builtin.json"
    for path in (custom, blueprint):
        path.parent.mkdir(parents=True)
        path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(subgraph_manager, "__file__", str(root / "app" / "subgraph_manager.py"))
    monkeypatch.setattr(subgraph_manager.folder_paths, "get_folder_paths", lambda _: [str(custom_nodes)])

    entries = await subgraph_manager.SubgraphManager().get_all_subgraphs([])
    assert {entry["name"]: entry["info"]["node_pack"] for entry in entries.values()} == {
        "custom": "custom_nodes.example",
        "builtin": "comfyui",
    }
