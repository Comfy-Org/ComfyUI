import pytest

import execution
import nodes


class _Source:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("STRING", {"default": "a"})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    CATEGORY = "test"

    def run(self, value):
        return (value,)


class _Sink:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "test"

    def run(self, value):
        return {"ui": {"text": [value]}}


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "UndeclaredLinkSource", _Source)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "UndeclaredLinkSink", _Sink)


def _prompt(extra_link):
    return {
        "1": {"class_type": "UndeclaredLinkSource", "inputs": {"value": "x"}},
        "2": {"class_type": "UndeclaredLinkSink", "inputs": {"value": ["1", 0], "not_declared": extra_link}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_link", [["404", 0], ["1", 5]])
async def test_dangling_link_on_undeclared_input_fails_validation(registered, extra_link):
    valid, _, outputs, node_errors = await execution.validate_prompt("p", _prompt(extra_link), None)
    assert not valid
    assert node_errors["2"]["errors"][0]["type"] == "bad_linked_input"
    assert node_errors["2"]["errors"][0]["extra_info"]["input_name"] == "not_declared"


@pytest.mark.asyncio
async def test_valid_link_on_undeclared_input_still_allowed(registered):
    # accept_all_inputs nodes legitimately receive links on undeclared inputs
    valid, _, outputs, node_errors = await execution.validate_prompt("p", _prompt(["1", 0]), None)
    assert valid, node_errors
