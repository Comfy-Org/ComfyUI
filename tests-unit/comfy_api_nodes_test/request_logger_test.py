import folder_paths
from comfy_api_nodes.util import request_logger


def test_run_attribution_headers_are_redacted_in_api_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path))
    request_logger.log_request_response(
        operation_id="op",
        request_method="POST",
        request_url="https://api.comfy.org/proxy/test",
        request_headers={
            "Comfy-Platform-Job-Id": "platform-job",
            "Comfy-Deployment-Id": "deployment-1",
            "Comfy-Job-Id": "prompt-id",
        },
    )

    (log_file,) = (tmp_path / "api_logs").iterdir()
    log = log_file.read_text(encoding="utf-8")
    assert '"Comfy-Platform-Job-Id": "***"' in log
    assert '"Comfy-Deployment-Id": "***"' in log
    assert '"Comfy-Job-Id": "prompt-id"' in log
    assert "platform-job" not in log
    assert "deployment-1" not in log
