import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import execution
import nodes
from comfy_api.latest import io
from comfy_extras.nodes_primitive import Combo


pytestmark = pytest.mark.asyncio


class V1Target:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"sampler_name": (["euler", "heun"],)}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"


class V3Target(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="V3Target", inputs=[io.Combo.Input("choice", options=["euler", "dpm"])], outputs=[], is_output_node=True)

    @classmethod
    def execute(cls, choice):
        return io.NodeOutput()


class MultiTarget(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MultiTarget", inputs=[io.MultiCombo.Input("choice", options=["euler", "dpm"])], outputs=[], is_output_node=True)

    @classmethod
    def execute(cls, choice):
        return io.NodeOutput()


class OptOutTarget(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="OptOutTarget", inputs=[io.Combo.Input("choice", options=["euler"])], outputs=[], is_output_node=True)

    @classmethod
    def validate_inputs(cls, choice):
        return True

    @classmethod
    def execute(cls, choice):
        return io.NodeOutput()


@pytest.fixture(autouse=True)
def register(monkeypatch):
    for name, cls in [("PrimitiveCombo", Combo), ("V1Target", V1Target), ("V3Target", V3Target), ("MultiTarget", MultiTarget), ("OptOutTarget", OptOutTarget)]:
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, cls)


@pytest.mark.parametrize("value,targets,bad_inputs", [
    pytest.param("euler", {"V1Target": "sampler_name", "V3Target": "choice"}, {}, id="valid-v1-and-v3"),
    pytest.param("heun", {"V1Target": "sampler_name", "V3Target": "choice"}, {"V3Target": "choice"}, id="missing-from-v3-only"),
    pytest.param("bogus", {"V1Target": "sampler_name", "V3Target": "choice"}, {"V1Target": "sampler_name", "V3Target": "choice"}, id="missing-from-both"),
    pytest.param("bogus", {"OptOutTarget": "choice"}, {}, id="target-opts-out"),
    pytest.param({"__value__": ["euler", "bogus"]}, {"MultiTarget": "choice"}, {"MultiTarget": "choice"}, id="multiselect"),
])
async def test_linked_primitive_combo_checked_against_each_target(value, targets, bad_inputs):
    prompt = {"src": {"class_type": "PrimitiveCombo", "inputs": {"value": value}}}
    for class_type, input_name in targets.items():
        prompt[class_type] = {"class_type": class_type, "inputs": {input_name: ["src", 0]}}

    valid, _, good_outputs, errors = await execution.validate_prompt("combo", prompt, None)

    good = sorted(set(targets) - set(bad_inputs))
    assert valid is bool(good)
    assert sorted(good_outputs) == good
    if not bad_inputs:
        assert errors == {}
        return
    assert list(errors) == ["src"]
    src_errors = errors["src"]["errors"]
    assert [e["type"] for e in src_errors] == ["value_not_in_list"] * len(bad_inputs)
    assert [e["extra_info"]["input_name"] for e in src_errors] == ["value"] * len(bad_inputs)
    assert sorted(e["details"].split(" of ")[-1] for e in src_errors) == sorted(f"{t} {t} input '{name}'" for t, name in bad_inputs.items())


class AnyTarget(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="AnyTarget", inputs=[io.AnyType.Input("anything")], outputs=[], is_output_node=True)

    @classmethod
    def execute(cls, anything):
        return io.NodeOutput()


class StringTarget(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="StringTarget", inputs=[io.String.Input("text")], outputs=[], is_output_node=True)

    @classmethod
    def execute(cls, text):
        return io.NodeOutput()


@pytest.mark.parametrize("source,value,target,error_suffixes", [
    pytest.param("V1Target.sampler_name", "heun", "AnyTarget", [], id="bound-valid"),
    pytest.param("V1Target.sampler_name", "bogus", "AnyTarget", [" of V1Target.sampler_name"], id="bound-invalid-into-any"),
    pytest.param("V1Target.sampler_name", "heun", "V3Target", [" of V3Target t input 'choice'"], id="bound-valid-but-target-rejects"),
    pytest.param("V1Target.sampler_name", "bogus", "V3Target", [" of V1Target.sampler_name"], id="bound-rejects-first"),
    pytest.param("V1Target.sampler_name", "heun", "StringTarget", [], id="bound-valid-into-string"),
    pytest.param("V1Target.sampler_name", "bogus", "StringTarget", [" of V1Target.sampler_name"], id="bound-invalid-into-string"),
    pytest.param("Missing.sampler_name", "bogus", "AnyTarget", [], id="source-not-installed"),
    pytest.param("V1Target.nope", "bogus", "AnyTarget", [], id="source-input-missing"),
    pytest.param("OptOutTarget.choice", "bogus", "AnyTarget", [], id="source-validates-itself"),
    pytest.param("", "bogus", "AnyTarget", [], id="unbound"),
])
async def test_primitive_combo_source_binding(monkeypatch, source, value, target, error_suffixes):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "AnyTarget", AnyTarget)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "StringTarget", StringTarget)
    input_name = {"V3Target": "choice", "StringTarget": "text"}.get(target, "anything")
    prompt = {
        "src": {"class_type": "PrimitiveCombo", "inputs": {"source": source, "value": value}},
        "t": {"class_type": target, "inputs": {input_name: ["src", 0]}},
    }

    valid, _, _, errors = await execution.validate_prompt("combo", prompt, None)

    assert valid is (not error_suffixes)
    if not error_suffixes:
        assert errors == {}
        return
    assert list(errors) == ["src"]
    src_errors = errors["src"]["errors"]
    assert [(e["type"], e["extra_info"]["input_name"]) for e in src_errors] == [("value_not_in_list", "value")] * len(error_suffixes)
    assert sorted(e["details"][e["details"].index(" of "):] for e in src_errors) == sorted(error_suffixes)
