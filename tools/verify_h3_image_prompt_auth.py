"""Live auth/VRAM route checks for phone-studio H3 image prompt writing."""
import json
import urllib.error
import urllib.request

BASES = ("http://127.0.0.1:8188", "http://100.85.179.0:8188")


def call(base, path, *, method="GET", body=None, origin=None, timeout=30):
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if origin is not None:
        headers["Origin"] = origin
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
            return response.status, raw
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", "replace")
        return error.code, raw


def main():
    status, health = call(BASES[0], "/mobile/health")
    assert status == 200 and '"ok"' in health, health

    # Loopback Host + Tailscale Origin: Comfy origin middleware returns empty 403.
    status, body = call(
        BASES[0], "/gemma_interview/turn", method="POST", body={"model": "x"},
        origin="http://100.85.179.0:8188", timeout=10,
    )
    assert status == 403, (status, body)

    # Matching Host/Origin reaches the handler (400 = bad model, past auth).
    status, body = call(
        BASES[0], "/gemma_interview/turn", method="POST", body={"model": "x"},
        origin="http://127.0.0.1:8188", timeout=10,
    )
    assert status == 400, (status, body)

    # Phone bridges must work for the same Origin the page uses on each Host.
    for base in BASES:
        origin = base
        status, body = call(base, "/mobile/prepare-vram", method="POST", body={}, origin=origin, timeout=60)
        assert status in (200, 409), (base, status, body)
        status, body = call(
            base, "/mobile/h3-image-prompt", method="POST", body={"prompt": ""},
            origin=origin, timeout=30,
        )
        assert status == 400, (base, status, body)
        assert "장면" in json.loads(body).get("error", ""), body
        print("OK bridges on", base)

    print("PASS auth/vram route checks")
    print("OK turn 403 on Host/Origin mismatch")
    print("OK turn past auth on matching Origin")


if __name__ == "__main__":
    main()
