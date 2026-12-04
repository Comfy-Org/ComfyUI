import importlib


def test_inpaint_node_module_can_be_imported():
    module = importlib.import_module("custom_nodes.comfyui_gemini_direct.gemini_inpaint")
    assert hasattr(module, "GeminiImageEditInpaintDirect")
