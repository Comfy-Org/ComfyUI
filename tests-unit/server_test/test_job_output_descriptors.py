import asyncio
from unittest.mock import MagicMock

import pytest
from aiohttp.test_utils import TestClient, TestServer


@pytest.mark.asyncio
async def test_job_output_descriptors_preserve_files_and_exclude_unrelated_payloads(
    monkeypatch,
):
    from comfy.cli_args import args

    monkeypatch.setattr(args, "cpu", True)
    import execution
    import server

    prompt_server = server.PromptServer(asyncio.get_running_loop(), MagicMock(enabled=False))
    prompt_server.add_routes()
    queue = prompt_server.prompt_queue

    files = [
        {"filename": "b.png", "subfolder": "sub", "type": "output", "preview_id": "thumb"},
        {"filename": "a.png", "subfolder": "", "type": "temp"},
    ]
    media = {"filename": "clip.mp4", "format": "video/mp4", "frame_rate": 30}
    diagnostic = "x" * 5_000_000
    outputs = {
        "9": {"images": files, "animated": [False, True]},
        "2": {"gifs": [media], "diagnostics": [diagnostic]},
        "7": {"files": ["shape.GLB"], "text": ["inline text", "model.glb"]},
        "1": {"report": [diagnostic]},
    }

    def put(job_id):
        queue.put((0, job_id, {"graph": "private workflow"}, {"create_time": 1}, [], {"secret": "credential"}))

    def finish(job_id, status, result):
        put(job_id)
        _, index = queue.get(timeout=0)
        queue.task_done(
            index,
            {"outputs": result, "meta": {"execution": "details"}},
            execution.PromptQueue.ExecutionStatus(status, status == "success", []),
            process_item=lambda item: item[:5],
        )

    finish("completed", "success", outputs)
    finish("failed", "error", {"7": {"text": ["partial text"]}})
    put("running")
    queue.get(timeout=0)
    put("pending")

    async with TestClient(TestServer(prompt_server.app)) as client:
        for route in ("/api/jobs/missing/outputs", "/api/jobs/not-a-uuid/outputs"):
            response = await client.get(route)
            assert response.status == 404
            assert await response.json() == {"error": "Job not found"}

        for active in ("running", "pending"):
            response = await client.get(f"/api/jobs/{active}/outputs")
            assert await response.json() == {"id": active, "outputs": {}}

        first_revision = f"{queue.output_revision_namespace}:0"
        failed_revision = f"{queue.output_revision_namespace}:1"
        response = await client.get("/api/jobs/failed/outputs")
        assert await response.json() == {
            "id": "failed",
            "output_revision": failed_revision,
            "outputs": {"7": {"text": ["partial text"]}},
        }

        full = await (await client.get("/api/jobs/completed")).json()
        assert "output_revision" not in full
        assert full["outputs"]["1"]["report"] == [diagnostic]
        assert full["workflow"]["prompt"] == {"graph": "private workflow"}
        assert full["execution_meta"] == {"execution": "details"}

        async def list_revisions():
            response = await client.get("/api/jobs?status=completed,failed")
            return {job["id"]: job["output_revision"] for job in (await response.json())["jobs"]}

        assert await list_revisions() == {"completed": first_revision, "failed": failed_revision}

        def reject_full_history_read(*args, **kwargs):
            pytest.fail("The output route tried to read full history")

        monkeypatch.setattr(queue, "get_history", reject_full_history_read)
        response = await client.get("/api/jobs/completed/outputs")
        assert response.status == 200
        assert response.content_length < 1024
        projected = await response.json()
        assert list(projected["outputs"]) == ["9", "2", "7"]
        assert projected == {
            "id": "completed",
            "output_revision": first_revision,
            "outputs": {
                "9": {"images": files, "animated": [False, True]},
                "2": {"gifs": [media]},
                "7": {
                    "files": [{"filename": "shape.GLB", "type": "output", "subfolder": "", "mediaType": "3d"}],
                    "text": ["inline text", "model.glb"],
                },
            },
        }

        queue.wipe_queue()
        put("completed")
        assert await (await client.get("/api/jobs/completed/outputs")).json() == {"id": "completed", "outputs": {}}
        _, index = queue.get(timeout=0)
        assert await (await client.get("/api/jobs/completed/outputs")).json() == {"id": "completed", "outputs": {}}
        queue.task_done(index, {"outputs": {"9": {"images": list(reversed(files))}}}, execution.PromptQueue.ExecutionStatus("success", True, []), process_item=lambda item: item[:5])
        newer = await (await client.get("/api/jobs/completed/outputs")).json()
        assert newer["output_revision"] != projected["output_revision"]
        assert newer["outputs"]["9"]["images"] == list(reversed(files))

        queue.delete_history_item("completed")
        assert (await client.get("/api/jobs/completed/outputs")).status == 404
        queue.wipe_history()
        assert (await client.get("/api/jobs/failed/outputs")).status == 404


def test_text_with_3d_suffix_is_not_a_file_descriptor():
    from comfy_execution.jobs import (
        count_previewable_outputs, get_outputs_summary, normalize_outputs, project_job_outputs,
    )

    outputs = {"1": {"text": ["model.glb"]}}
    assert normalize_outputs(outputs) == outputs
    assert project_job_outputs(outputs) == outputs
    assert count_previewable_outputs(outputs) == 0
    assert get_outputs_summary(outputs) == (0, {
        "nodeId": "1", "mediaType": "text", "content": "model.glb",
    })


@pytest.mark.parametrize("flags, animation_only", [([False], [True]), ((False,), (True,))])
def test_projection_preserves_animated_key_position(flags, animation_only):
    from comfy_execution.jobs import project_job_outputs

    outputs = {
        "1": {"images": [{"filename": "a.png"}], "animated": flags,
              "audio": [{"filename": "a.wav"}]},
        "2": {"animated": animation_only},
    }
    projected = project_job_outputs(outputs)
    assert list(projected) == ["1"]
    assert list(projected["1"]) == ["images", "animated", "audio"]
    assert projected["1"] == outputs["1"]


def test_previewable_count_matches_projected_file_descriptors():
    from comfy_execution.jobs import count_previewable_outputs, get_outputs_summary, project_job_outputs

    first = {"filename": "a.png"}
    second = {"filename": "b.png"}
    audio = {"filename": "c.wav", "format": 42}
    outputs = {"1": {"images": ({}, first, second), "audio": [audio]}}
    projected = project_job_outputs(outputs)
    assert projected == {"1": {"images": [first, second], "audio": [audio]}}
    assert count_previewable_outputs(outputs) == count_previewable_outputs(projected) == 3
    assert get_outputs_summary(outputs)[1]["filename"] == "a.png"
