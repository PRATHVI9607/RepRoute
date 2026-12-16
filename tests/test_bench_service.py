from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from scripts import bench_replay, bench_service

from kai.contracts.representation import REP_CODES

CONFIG = {
    "dataset_id": "pu-v1",
    "bundle_id": "test-bundle",
    "units": ["K004", "KA07"],
    "alphas": [0.02, 0.05, 0.1],
    "link_rates_bps": [64000.0, 256000.0, 1000000.0],
    "counts": [10, 20, 30],
    "period_ms": 20.0,
    "selector": "s1_greedy_safe",
    "notice": "Functional replay only.",
}


def headers(token: str = "secret-value", origin: str = "http://localhost:5173") -> dict[str, str]:
    return {"X-Replay-Token": token, "Origin": origin}


@pytest.fixture
def service(tmp_path: Path):
    dataset = tmp_path / "data.npz"
    dataset.write_bytes(b"stub")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    out = tmp_path / "outputs"
    out.mkdir()
    started = threading.Event()
    release = threading.Event()

    def worker(_dataset: Path, _bundle: Path, _out: Path, _body: object) -> dict:
        started.set()
        release.wait(5)
        return {
            "summary": {
                "dataset": "pu-v1",
                "bundle_id": "test-bundle",
                "n_windows": 10,
                "delivered_windows": 10,
                "total_wire_bytes": 440,
                "secret": "must-not-leak",
            },
            "rows": [
                {
                    "sequence": 0,
                    "rep": "r6_bottleneck",
                    "flag": "certified",
                    "bytes": 44,
                    "latency_ms": 2.5,
                    "decision": 2,
                    "late": False,
                    "safe": ["r6_bottleneck", "r4_summary"],
                    "raw_decision": 2,
                    "secret": "must-not-leak",
                }
            ],
        }

    app = bench_service.create_app(
        dataset,
        bundle,
        out,
        "secret-value",
        "http://localhost:5173",
        worker=worker,
        config=CONFIG,
    )
    with TestClient(app, base_url="http://127.0.0.1:8766") as client:
        yield client, started, release, out


def test_guard_requires_loopback_host_exact_origin_and_token(tmp_path: Path) -> None:
    dataset = tmp_path / "data.npz"
    dataset.write_bytes(b"stub")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    out = tmp_path / "outputs"
    out.mkdir()
    app = bench_service.create_app(
        dataset,
        bundle,
        out,
        "secret-value",
        "http://localhost:5173",
        worker=lambda *_args: {},
        config=CONFIG,
    )
    with TestClient(app, base_url="http://localhost:8766") as wrong_host:
        assert wrong_host.get("/config", headers=headers()).status_code == 403
    with TestClient(app, base_url="http://127.0.0.1:8766") as client:
        assert client.get("/config").status_code == 403
        assert client.get("/config", headers=headers(token="wrong")).status_code == 403
        evil = headers(origin="http://evil.example")
        assert client.get("/config", headers=evil).status_code == 403
        assert client.get("/config", headers=headers()).status_code == 200
        assert client.get("/docs", headers=headers()).status_code == 404
        assert client.get("/openapi.json", headers=headers()).status_code == 404


def test_config_exposes_only_supported_controls(service, tmp_path: Path) -> None:
    client, *_ = service
    body = client.get("/config", headers=headers()).json()
    assert body == CONFIG
    assert "secret-value" not in json.dumps(body)


def test_validation_rejects_unsupported_controls(service) -> None:
    client, *_ = service
    base = {"unit": "KA07", "alpha": 0.05, "shape_bps": 1000000.0, "count": 10}
    assert client.post("/runs", headers=headers(), json=base).status_code == 202
    client.get("/runs/current", headers=headers())
    # The first request started; subsequent invalid requests must be rejected before state changes.
    for change in (
        {"unit": "NOPE"},
        {"alpha": 0.5},
        {"shape_bps": 12345.0},
        {"count": 5},
        {"count": 31},
        {"output": "../escape"},
    ):
        response = client.post("/runs", headers=headers(), json={**base, **change})
        assert response.status_code in (409, 422)
        if "output" in change:
            assert response.status_code == 422


def test_one_active_run_and_sanitized_completion(service, tmp_path: Path) -> None:
    client, started, release, out = service
    body = {"unit": "KA07", "alpha": 0.02, "shape_bps": 256000.0, "count": 10}
    first = client.post("/runs", headers=headers(), json=body)
    assert first.status_code == 202
    assert started.wait(5)
    assert client.post("/runs", headers=headers(), json=body).status_code == 409
    assert client.get("/runs/current", headers=headers()).json()["state"] in {"queued", "running"}
    release.set()
    for _ in range(100):
        status = client.get("/runs/current", headers=headers()).json()
        if status["state"] == "completed":
            break
        time.sleep(0.02)
    assert status["state"] == "completed"
    assert status["summary"]["total_wire_bytes"] == 440
    assert "secret" not in status["summary"]
    assert status["rows"][0]["rep"] == "r6_bottleneck"
    assert "secret" not in status["rows"][0]
    dumped = json.dumps(status)
    assert str(tmp_path) not in dumped
    assert "secret-value" not in dumped
    assert "must-not-leak" not in dumped
    # Output directories are generated under the configured root, not supplied by the browser.
    assert list(out.iterdir()) == []


def test_worker_failure_is_redacted(tmp_path: Path) -> None:
    dataset = tmp_path / "data.npz"
    dataset.write_bytes(b"stub")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    out = tmp_path / "outputs"
    out.mkdir()
    failed = threading.Event()

    def worker(*_args: object) -> dict:
        try:
            raise RuntimeError("secret-value failed reading /private/path")
        finally:
            failed.set()

    app = bench_service.create_app(
        dataset,
        bundle,
        out,
        "secret-value",
        "http://localhost:5173",
        worker=worker,
        config=CONFIG,
    )
    with TestClient(app, base_url="http://127.0.0.1:8766") as client:
        response = client.post(
            "/runs",
            headers=headers(),
            json={"unit": "KA07", "alpha": 0.05, "shape_bps": 1000000.0, "count": 10},
        )
        assert response.status_code == 202
        assert failed.wait(5)
        for _ in range(100):
            status = client.get("/runs/current", headers=headers()).json()
            if status["state"] == "failed":
                break
            time.sleep(0.02)
    assert status["state"] == "failed"
    assert status["error"] == "Replay failed; check local inputs and logs."
    assert "secret-value" not in json.dumps(status)
    assert "/private/path" not in json.dumps(status)


def test_service_rejects_overlapping_roots(tmp_path: Path) -> None:
    dataset = tmp_path / "data.npz"
    dataset.write_bytes(b"stub")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    with pytest.raises(ValueError, match="overlap"):
        bench_service.create_app(
            dataset,
            bundle,
            tmp_path,
            "secret-value",
            "http://localhost:5173",
            worker=lambda *_args: {},
            config=CONFIG,
        )
    with pytest.raises(ValueError, match="token"):
        bench_service.create_app(
            dataset,
            bundle,
            tmp_path / "out",
            "",
            "http://localhost:5173",
            worker=lambda *_args: {},
            config=CONFIG,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [("count", 0), ("count", 31), ("alpha", 1.5), ("shape_bps", 123.0)],
)
def test_load_inputs_validates_before_reading(field: str, value: object, tmp_path: Path) -> None:
    kwargs = {"count": 10, "alpha": 0.05, "shape_bps": 1000000.0}
    kwargs[field] = value
    with pytest.raises(ValueError, match="must be"):
        bench_replay.load_inputs(
            tmp_path / "missing.npz",
            tmp_path / "missing-bundle",
            "KA07",
            **kwargs,
        )


def test_cli_refuses_missing_input_without_creating_output(tmp_path: Path) -> None:
    out = tmp_path / "out"
    result = bench_replay.main(
        [
            "--windows",
            str(tmp_path / "missing.npz"),
            "--bundle",
            str(tmp_path / "bundle"),
            "--out",
            str(out),
            "--unit",
            "KA07",
            "--alpha",
            "0.05",
            "--shape-bps",
            "1000000",
        ]
    )
    assert result != 0
    assert not out.exists()


@pytest.mark.xdist_group("fold")
def test_real_runtime_replays_synthetic_windows(ws, bundle_dir, tmp_path: Path) -> None:
    windows = tmp_path / "windows.npz"
    ws.save(windows)
    config = bench_replay.describe_inputs(windows, bundle_dir)
    unit = config["units"][0]
    alpha = config["alphas"][0]
    sub, bundle = bench_replay.load_inputs(windows, bundle_dir, unit, 10, alpha, 1000000.0)
    rows, summary = bench_replay.replay(
        sub, bundle, alpha, 1000000.0, period_ms=20.0, unit=unit
    )
    assert len(rows) == summary["n_windows"] == 10
    assert summary["raw_wire_bytes_per_window"] == 28 + 2 * ws.window_n
    assert summary["raw_wire_bytes_total"] == 10 * summary["raw_wire_bytes_per_window"]
    assert summary["total_wire_bytes"] == sum(row["bytes"] for row in rows)
    assert summary["independent_evaluation"] is False
    assert set(rows[0]) == {
        "sequence",
        "rep",
        "flag",
        "bytes",
        "latency_ms",
        "decision",
        "late",
        "safe",
        "raw_decision",
    }
    assert all(row["rep"] != "r0_raw" or row["bytes"] >= 2 * ws.window_n for row in rows)
    dumped = json.dumps({"summary": summary, "rows": rows})
    assert str(windows) not in dumped
    assert str(bundle_dir) not in dumped
    assert "window_id" not in rows[0]


def test_row_projection_handles_flushed_deferred_and_nominal_deadline() -> None:
    records = [
        {
            "rep": -1,
            "flag": "deferred",
            "rep_code": -1,
            "bytes": 0,
            "deadline_ms": 5.0,
            "safe": [False, False],
        },
        {
            "rep": -1,
            "flag": "deferred",
            "rep_code": REP_CODES["r0_raw"],
            "bytes": 8220,
            "payload_bytes": 8192,
            "latency_ms": 100.0,
            "deadline_ms": 5.0,
            "decision": 2,
            "safe": [True, False],
        },
        {
            "rep": -1,
            "flag": "dropped",
            "rep_code": -1,
            "bytes": 0,
            "deadline_ms": 5.0,
            "safe": [False],
        },
        {
            "rep": 1,
            "flag": "certified",
            "rep_code": REP_CODES["r6_bottleneck"],
            "bytes": 44,
            "latency_ms": 300.0,
            "deadline_ms": 200.0,
            "decision": 1,
            "safe": [True, True],
        },
    ]
    rows = bench_replay._row_projection(records, ["r0_raw", "r6_bottleneck"], [2, 2, 2, 1])
    assert rows[0]["rep"] == "deferred"
    assert rows[0]["decision"] is None
    assert rows[0]["late"] is False
    assert rows[1]["rep"] == "r0_raw"
    assert rows[1]["bytes"] == 8220
    assert rows[1]["decision"] == 2
    # record deadline_ms is remaining time at decision time, not the nominal deadline
    assert rows[1]["late"] is False
    assert rows[2]["rep"] == "dropped"
    assert rows[2]["decision"] is None
    assert rows[3]["rep"] == "r6_bottleneck"
    assert rows[3]["late"] is True


def test_service_cli_refuses_overlap_before_creating_output(tmp_path: Path, monkeypatch) -> None:
    dataset = tmp_path / "data.npz"
    dataset.write_bytes(b"stub")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    nested = bundle / "nested-output"
    monkeypatch.setenv("REPROUTE_BENCH_TOKEN", "secret-value")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench_service",
            "--dataset",
            str(dataset),
            "--bundle",
            str(bundle),
            "--output-root",
            str(nested),
        ],
    )
    with pytest.raises(SystemExit):
        bench_service.main()
    assert not nested.exists()

    existing_file = tmp_path / "output.txt"
    existing_file.write_text("occupied", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench_service",
            "--dataset",
            str(dataset),
            "--bundle",
            str(bundle),
            "--output-root",
            str(existing_file),
        ],
    )
    with pytest.raises(SystemExit):
        bench_service.main()
    assert existing_file.read_text(encoding="utf-8") == "occupied"


def test_non_ascii_token_input_is_rejected_without_type_error(service) -> None:
    client, *_ = service
    assert bench_service._token_matches("t\u00f6k\u00e9n", "secret-value") is False
    assert bench_service._token_matches("secret-value", "secret-value") is True
    response = client.get(
        "/config",
        headers=[(b"x-replay-token", b"\xff"), (b"origin", b"http://localhost:5173")],
    )
    assert response.status_code == 403
