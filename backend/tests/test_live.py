from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from app import live, main
from fastapi.testclient import TestClient

client = TestClient(main.app)


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    tel, health = tmp_path / "t.jsonl", tmp_path / "h.csv"
    monkeypatch.setenv("REPROUTE_LIVE_TELEMETRY", str(tel))
    monkeypatch.setenv("REPROUTE_LIVE_HEALTH", str(health))
    return tel, health


def rec(i: int, t: float | None, rep: str = "r2b_wavelet", **kw: object) -> str:
    d: dict[str, object] = {"window_id": i, "rep_id": rep, "decision": 1, "cloud_ms": 10.0 + i,
                            "payload_bytes": 100, "peer": "pi"}
    if t is not None:
        d["t_unix"] = t
    return json.dumps({**d, **kw})


def test_missing_and_empty(paths: tuple[Path, Path]) -> None:
    body = client.get("/api/live").json()
    assert body["status"] == "no_data" and body["health"] is None and body["recent"] == []
    paths[0].write_text("")
    assert client.get("/api/live").json()["status"] == "no_data"


def test_streaming_stats_and_health(paths: tuple[Path, Path]) -> None:
    now = time.time()
    paths[0].write_text("\n".join(rec(i, now - 10 + i, rep="edge_decision" if i % 2 else "r2b_wavelet") for i in range(10)) + "\n")
    paths[1].write_text(f"t_unix,temp_c,throttled,mem_avail_mb,edge_rss_mb,load1\n{now-1},55.5,0,800,40,0.3\n")
    body = client.get("/api/live?window_s=60").json()
    assert body["status"] == "streaming" and body["last_seen_s"] < 3
    assert body["peers"] == {"pi": 10}
    assert body["stats"]["rep_share"] == {"r2b_wavelet": 0.5, "edge_decision": 0.5}
    assert body["stats"]["windows_per_min"] == pytest.approx(60, rel=0.2)
    assert body["stats"]["cloud_ms_median"] in (14.0, 15.0)
    assert body["health"]["latest"]["temp_c"] == 55.5 and len(body["health"]["series"]) == 1


def test_idle(paths: tuple[Path, Path]) -> None:
    paths[0].write_text(rec(1, time.time() - 120) + "\n")
    assert client.get("/api/live").json()["status"] == "idle"


def test_old_schema_without_t_unix_uses_mtime(paths: tuple[Path, Path]) -> None:
    paths[0].write_text(rec(1, None) + "\n" + rec(2, None) + "\n")
    body = client.get("/api/live").json()
    assert body["status"] == "streaming"
    assert body["stats"]["windows_per_min"] is None and body["stats"]["n"] == 2


def test_malformed_skipped(paths: tuple[Path, Path]) -> None:
    paths[0].write_text("{bad\n[1]\n" + rec(1, time.time()) + "\n{\"x\":1}\n")
    assert len(client.get("/api/live").json()["recent"]) == 1


def test_large_file_tail_only(paths: tuple[Path, Path]) -> None:
    now = time.time()
    line = rec(0, now, pad="x" * 200) + "\n"
    n = (live.TAIL_BYTES // len(line)) * 3
    with paths[0].open("w") as f:
        for i in range(n):
            f.write(rec(i, now, pad="x" * 200) + "\n")
    body = client.get("/api/live").json()
    assert len(body["recent"]) == 200 and body["recent"][-1]["window_id"] == n - 1
    assert body["stats"]["n"] < n  # head was never read


def test_audited_window_counts_once_and_wire_bytes_add_overhead(paths: tuple[Path, Path]) -> None:
    now = time.time()
    lines = [rec(i, now - 10 + i) for i in range(10)] + [rec(3, now - 6.5, rep="r0_raw")]  # audit of window 3
    paths[0].write_text("\n".join(lines) + "\n")
    stats = client.get("/api/live?window_s=60").json()["stats"]
    assert stats["n"] == 11 and stats["n_windows"] == 10
    assert stats["rep_share"]["r0_raw"] == pytest.approx(1 / 11)  # share of frames
    span = 10.0  # first record is 10 s old
    assert stats["windows_per_min"] == pytest.approx(10 / span * 60, rel=0.05)
    assert stats["wire_bytes_per_s"] == pytest.approx(11 * (100 + live.FRAME_OVERHEAD_BYTES) / span, rel=0.05)
