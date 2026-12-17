import asyncio

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import execution
from comfy_api.latest import io
from comfy_api_nodes.util._helpers import get_comfy_api_headers

PROMPT_ID = "11111111-1111-4111-8111-111111111111"


def _headers_sent_by_api_node(extra_data: dict) -> dict[str, str]:
    """Run an API node the way the executor does and return the headers it would send to comfy-api."""
    sent = []

    class ApiNode(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="TestApiNode", category="test", is_api_node=True)

        @classmethod
        def execute(cls):
            sent.append(get_comfy_api_headers(cls))
            return io.NodeOutput()

    inputs, _, v3_data = execution.get_input_data({}, ApiNode, "1", extra_data=extra_data)
    asyncio.run(execution._async_map_node_over_list(PROMPT_ID, "1", ApiNode, inputs, "execute", v3_data=v3_data))
    return sent[0]


def test_run_attribution_headers_are_added_to_the_existing_ones():
    extra_data = {"api_key_comfy_org": "key", "comfy_usage_source": "my-script"}
    baseline = _headers_sent_by_api_node(extra_data)
    assert baseline["Comfy-Job-Id"] == PROMPT_ID

    headers = _headers_sent_by_api_node(
        {**extra_data, "comfy_platform_job_id": "platform-job", "comfy_deployment_id": "deployment"}
    )

    assert headers == {**baseline, "Comfy-Platform-Job-Id": "platform-job", "Comfy-Deployment-Id": "deployment"}


@pytest.mark.parametrize("value", ["", None, 123, {"id": "x"}])
def test_run_attribution_headers_need_a_non_empty_string(value):
    headers = _headers_sent_by_api_node({"comfy_platform_job_id": value, "comfy_deployment_id": value})
    assert headers == _headers_sent_by_api_node({})
    assert "Comfy-Platform-Job-Id" not in headers
    assert "Comfy-Deployment-Id" not in headers
    assert headers["Comfy-Job-Id"] == PROMPT_ID


@pytest.mark.parametrize(("key", "header", "other_header"), [
    ("comfy_platform_job_id", "Comfy-Platform-Job-Id", "Comfy-Deployment-Id"),
    ("comfy_deployment_id", "Comfy-Deployment-Id", "Comfy-Platform-Job-Id"),
])
def test_run_attribution_headers_are_independent(key, header, other_header):
    headers = _headers_sent_by_api_node({key: "value"})
    assert headers[header] == "value"
    assert other_header not in headers


def test_legacy_node_receives_run_attribution_hidden_inputs():
    class LegacyNode:
        @classmethod
        def INPUT_TYPES(cls):
            return {"hidden": {"platform_job_id": "COMFY_PLATFORM_JOB_ID", "deployment_id": "COMFY_DEPLOYMENT_ID"}}

    extra_data = {"comfy_platform_job_id": "platform-job", "comfy_deployment_id": "deployment"}
    assert execution.get_input_data({}, LegacyNode, "1", extra_data=extra_data)[0] == {
        "platform_job_id": ["platform-job"], "deployment_id": ["deployment"],
    }
    assert execution.get_input_data({}, LegacyNode, "1")[0] == {"platform_job_id": [None], "deployment_id": [None]}
