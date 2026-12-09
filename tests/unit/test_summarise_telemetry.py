import importlib.util
import json
from pathlib import Path

import msgpack
import pytest

spec = importlib.util.spec_from_file_location(
    "summarise_telemetry",
    Path(__file__).resolve().parents[2] / "scripts" / "pi" / "summarise_telemetry.py",
)
assert spec
assert spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

REPS = ["r0_raw", "r1_lossless", "r2a_wavelet"]


def _rec(i, rep, nbytes, latency=None, deadline=250.0):
    r = {"window_id": i, "rep": rep, "bytes": nbytes, "deadline_ms": deadline,
         "bandwidth_bps": 1e6}  # fmt: skip
    if latency is not None:
        r["latency_ms"] = latency
    return r


def test_summarise_counts_and_quantiles():
    recs = [
        _rec(0, 0, 500, 10.0),
        _rec(1, 0, 500, 20.0),
        _rec(2, 1, 100, 300.0),  # delivered late: a miss
        _rec(3, 2, 50),  # undelivered: a miss
    ]
    s = mod.summarise(recs, REPS)
    assert s["windows"] == 4
    assert s["delivered"] == 3
    assert s["rep_hist"] == {"r0_raw": 2, "r1_lossless": 1, "r2a_wavelet": 1}
    assert s["median_wire_bytes"] == pytest.approx(300.0)
    assert s["deadline_misses"] == 2
    assert s["latency_p50_ms"] == pytest.approx(20.0)
    assert s["latency_p95_ms"] == pytest.approx(272.0)


def test_summarise_empty_and_undelivered_only():
    assert mod.summarise([], REPS)["latency_p50_ms"] is None
    s = mod.summarise([_rec(0, 0, 10)], REPS)
    assert s["delivered"] == 0
    assert s["latency_p95_ms"] is None
    assert s["deadline_misses"] == 1


def test_load_reads_msgpack_and_manifest(tmp_path):
    (tmp_path / "t.msgpack").write_bytes(msgpack.packb([_rec(0, 1, 7, 5.0)]))
    (tmp_path / "manifest.json").write_text(json.dumps({"rep_ids": REPS}))
    s = mod.load(tmp_path / "t.msgpack", tmp_path / "manifest.json")
    assert s["rep_hist"] == {"r1_lossless": 1}


def test_md_row():
    s = mod.summarise([_rec(0, 0, 500, 10.0), _rec(1, 1, 100)], REPS)
    row = mod.md_row("1mbit", s)
    assert row.startswith("| 1mbit | r0_raw 1, r1_lossless 1 | 300.0 | 1/2 |")
    assert row.endswith("| 1 |")
