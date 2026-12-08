import asyncio
import json
import shutil
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from scripts import shhs_replay
from scripts.shhs_replay import load_inputs, replay


@pytest.fixture(scope="module")
def shhs_fixture(ws, bundle_dir, tmp_path_factory):
    root = tmp_path_factory.mktemp("shhs-replay")
    bundle = root / "bundle"
    shutil.copytree(bundle_dir, bundle)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["dataset_id"] = "shhs-v1"
    manifest_path.write_text(json.dumps(manifest))
    windows = root / "windows.npz"
    replace(ws, dataset_id="shhs-v1").save(windows)
    return windows, bundle


def test_real_runtime_loopback(shhs_fixture):
    ws, bundle = load_inputs(*shhs_fixture, participant_index=0, count=2)
    rows = asyncio.run(replay(ws, bundle, period_ms=10))
    assert len(rows) == 2
    assert all("flag" in row for row in rows)


@pytest.mark.parametrize(("index", "count"), [(-1, 1), (9999, 1), (0, 0)])
def test_rejects_invalid_selection(shhs_fixture, index, count):
    with pytest.raises(ValueError, match=r"participant|count"):
        load_inputs(*shhs_fixture, participant_index=index, count=count)


@pytest.mark.parametrize("field", ["dataset_id", "sample_rate_hz", "x"])
def test_rejects_mismatched_windows(shhs_fixture, tmp_path, field):
    from kai.contracts.windows import WindowSet

    path, bundle = shhs_fixture
    ws = WindowSet.load(path)
    changes = {
        "dataset_id": "other",
        "sample_rate_hz": ws.sample_rate_hz + 1,
        "x": np.pad(ws.x, ((0, 0), (0, 1))),
    }
    bad = tmp_path / "bad.npz"
    replace(ws, **{field: changes[field]}).save(bad)
    with pytest.raises(ValueError, match="do not match"):
        load_inputs(bad, bundle, participant_index=0, count=1)


def test_missing_and_corrupt_bundle(shhs_fixture, tmp_path):
    windows, bundle = shhs_fixture
    with pytest.raises(FileNotFoundError):
        load_inputs(windows, tmp_path / "missing", 0, 1)
    bad = tmp_path / "bundle"
    shutil.copytree(bundle, bad)
    (bad / "predictor.npz").write_bytes(b"broken")
    from kai.edge.bundle import BundleError

    with pytest.raises(BundleError):
        load_inputs(windows, bad, 0, 1)


def test_cli_real_replay(shhs_fixture, tmp_path):
    windows, bundle = shhs_fixture
    out = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.shhs_replay",
            "--windows",
            str(windows),
            "--bundle",
            str(bundle),
            "--out",
            str(out),
            "--participant-index",
            "0",
            "--count",
            "2",
            "--period-ms",
            "10",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads((out / "summary.json").read_text())
    rows = [json.loads(line) for line in (out / "windows.jsonl").read_text().splitlines()]
    assert summary["n_windows"] == 2
    assert summary["independent_evaluation"] is False
    assert len(rows) == 2
    assert "window_id" not in rows[0]
    assert "bearing_id" not in rows[0]
    assert str(windows) not in (out / "summary.json").read_text()


def test_cli_refuses_existing_output(shhs_fixture, tmp_path):
    windows, bundle = shhs_fixture
    marker = tmp_path / "marker"
    marker.write_text("keep")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.shhs_replay",
            "--windows",
            str(windows),
            "--bundle",
            str(bundle),
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert marker.read_text() == "keep"


@pytest.mark.parametrize("period", ["0", "-1", "nan"])
def test_cli_rejects_invalid_period(shhs_fixture, tmp_path, period):
    windows, bundle = shhs_fixture
    out = tmp_path / "output"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.shhs_replay",
            "--windows",
            str(windows),
            "--bundle",
            str(bundle),
            "--out",
            str(out),
            "--period-ms",
            period,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert not out.exists()


def test_cli_rejects_output_inside_bundle(shhs_fixture):
    windows, bundle = shhs_fixture
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.shhs_replay",
            "--windows",
            str(windows),
            "--bundle",
            str(bundle),
            "--out",
            str(bundle / "new-output"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert not (bundle / "new-output").exists()


def test_cloud_failure_closes_listener(shhs_fixture, monkeypatch):
    ws, bundle = load_inputs(*shhs_fixture, participant_index=0, count=1)
    listeners = []
    original = asyncio.start_server

    async def start(*args, **kwargs):
        listener = await original(*args, **kwargs)
        listeners.append(listener)
        return listener

    async def fail(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(asyncio, "start_server", start)
    monkeypatch.setattr(shhs_replay, "run_edge", fail)
    with pytest.raises(RuntimeError, match="simulated failure"):
        asyncio.run(replay(ws, bundle, period_ms=10))
    assert not listeners[0].is_serving()


def test_cli_missing_input_does_not_create_output(tmp_path):
    out = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.shhs_replay",
            "--windows",
            str(tmp_path / "missing.npz"),
            "--bundle",
            str(tmp_path / "bundle"),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert not out.exists()


def test_service_runs_real_runtime(shhs_fixture, tmp_path):
    pytest.importorskip("fastapi")
    import threading

    from fastapi.testclient import TestClient
    from scripts.replay_service import _worker, create_app

    windows, bundle = shhs_fixture
    out = tmp_path / "outputs"
    out.mkdir()
    finished = threading.Event()

    def worker(*args):
        try:
            return _worker(*args)
        finally:
            finished.set()

    app = create_app(windows.parent, out, "test-secret", "http://localhost:5173", worker)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        headers = {"origin": "http://localhost:5173", "x-replay-token": "test-secret"}
        result = client.post(
            "/runs",
            headers=headers,
            json={
                "windows": windows.name,
                "bundle": bundle.name,
                "output": "run",
                "count": 2,
                "period_ms": 10,
            },
        )
        assert result.status_code == 202
        assert finished.wait(60)
        result = client.get("/runs/current", headers=headers).json()
        assert result["state"] == "completed"
        assert result["summary"]["n_windows"] == 2
        assert len(result["rows"]) == 2
        assert (out / "run" / "summary.json").exists()
