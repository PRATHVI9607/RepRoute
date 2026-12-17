from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from scripts import bench_replay

from kai.contracts.representation import REP_CODES


@pytest.mark.parametrize(
    ("field", "value"),
    [("count", 0), ("count", 2001), ("alpha", 1.5), ("shape_bps", 123.0)],
)
def test_load_inputs_validates_before_reading(field: str, value: object, tmp_path: Path) -> None:
    kwargs = {"count": 10, "alpha": 0.05, "shape_bps": 1000000.0}
    kwargs[field] = value
    with pytest.raises(ValueError, match="must be"):
        bench_replay.load_inputs(
            tmp_path / "missing.npz",
            tmp_path / "missing-bundle",
            0,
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
            "--unit-index",
            "0",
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
    assert config["units"] == list(range(len(config["units"])))
    unit = config["units"][0]
    alpha = config["alphas"][0]
    sub, bundle = bench_replay.load_inputs(windows, bundle_dir, unit, 10, alpha, 1000000.0)
    rows, summary = bench_replay.replay(
        sub, bundle, alpha, 1000000.0, period_ms=20.0, unit_index=unit
    )
    assert len(rows) == summary["n_windows"] == 10
    assert summary["raw_wire_bytes_per_window"] == 28 + 2 * ws.window_n
    assert summary["raw_wire_bytes_total"] == 10 * summary["raw_wire_bytes_per_window"]
    assert summary["total_wire_bytes"] == sum(row["bytes"] for row in rows)
    assert summary["unit_index"] == 0
    assert "unit" not in summary
    delivered = sum(row["decision"] is not None for row in rows)
    assert summary["bytes_saved_n_delivered"] == delivered
    assert summary["raw_wire_bytes_total"] == delivered * summary["raw_wire_bytes_per_window"]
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


def test_shhs_is_refused_before_any_unit_id_is_exposed(ws, tmp_path: Path) -> None:
    windows = tmp_path / "shhs.npz"
    dataclasses.replace(ws, dataset_id="shhs1").save(windows)
    with pytest.raises(ValueError, match="SHHS is refused"):
        bench_replay.describe_inputs(windows, tmp_path / "no-bundle")
    with pytest.raises(ValueError, match="SHHS is refused"):
        bench_replay.load_inputs(windows, tmp_path / "no-bundle", 0, 10, 0.05, 1000000.0)
