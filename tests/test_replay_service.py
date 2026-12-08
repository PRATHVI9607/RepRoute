import threading
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from scripts.replay_service import create_app


@pytest.fixture
def setup_service(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    (root / "data.npz").write_bytes(b"stub")
    (root / "bundle").mkdir()
    out = tmp_path / "outputs"
    out.mkdir()
    started, release = threading.Event(), threading.Event()

    def worker(*_args):
        started.set()
        release.wait(5)
        return {"summary": {"n_windows": 1}, "rows": []}

    app = create_app(root, out, "secret-value", "http://localhost:5173", worker=worker)
    with TestClient(app, base_url="http://127.0.0.1:8001") as client:
        yield client, root, out, started, release
        release.set()


def headers(token="secret-value", origin="http://localhost:5173"):
    return {"X-Replay-Token": token, "Origin": origin}


def payload(**changes):
    return {
        "windows": "data.npz",
        "bundle": "bundle",
        "output": "run-1",
        "participant_index": 0,
        "count": 1,
        "period_ms": 20,
        **changes,
    }


def test_auth_origin_and_host_are_required(setup_service):
    client, *_ = setup_service
    assert client.get("/runs/current").status_code == 403
    assert client.get("/runs/current", headers=headers(token="bad")).status_code == 403
    bad_origin = headers(origin="http://evil.test")
    assert client.get("/runs/current", headers=bad_origin).status_code == 403
    bad_host = {**headers(), "Host": "evil.test"}
    assert client.get("/runs/current", headers=bad_host).status_code == 403


def test_rejects_escape_symlink_invalid_and_collision(setup_service, tmp_path):
    client, root, out, *_ = setup_service
    (root / "escape").symlink_to(tmp_path, target_is_directory=True)
    for values in (
        {"windows": "../outside"},
        {"windows": "/etc/passwd"},
        {"bundle": "escape"},
        {"output": "../escape"},
        {"count": 0},
        {"period_ms": -1},
    ):
        response = client.post("/runs", json=payload(**values), headers=headers())
        assert response.status_code in (400, 422)
    (out / "existing").mkdir()
    response = client.post("/runs", json=payload(output="existing"), headers=headers())
    assert response.status_code == 409


def test_only_one_active_run(setup_service):
    client, _, _, started, release = setup_service
    assert client.post("/runs", json=payload(), headers=headers()).status_code == 202
    assert started.wait(3)
    assert client.post("/runs", json=payload(output="run-2"), headers=headers()).status_code == 409
    assert client.get("/runs/current", headers=headers()).json()["state"] in {"queued", "running"}
    release.set()


def test_worker_failure_does_not_leak_sensitive_details(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    (root / "data.npz").touch()
    (root / "bundle").mkdir()
    out = tmp_path / "outputs"
    out.mkdir()

    def worker(*_args):
        raise RuntimeError("secret /private/path")

    app = create_app(root, out, "secret-value", "http://localhost:5173", worker=worker)
    with TestClient(app, base_url="http://127.0.0.1:8001") as client:
        assert client.post("/runs", json=payload(), headers=headers()).status_code == 202
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            result = client.get("/runs/current", headers=headers()).json()
            if result["state"] == "failed":
                break
            threading.Event().wait(0.01)
        assert result["state"] == "failed"
        assert "secret" not in str(result)
        assert "/private/path" not in str(result)
