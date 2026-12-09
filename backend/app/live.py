"""Live edge telemetry: bounded tail reads of the cloud JSONL and the optional device-health CSV."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

from . import repository as repo

TAIL_BYTES = 2_000_000
STREAMING_S = 15.0
RECENT = 200
HEALTH_POINTS = 300
FRAME_OVERHEAD_BYTES = 28  # kai.contracts.frame.OVERHEAD_BYTES; the backend does not import kai
MAX_LINE_BYTES = 65_536


def telemetry_path() -> Path:
    env = os.environ.get("REPROUTE_LIVE_TELEMETRY")
    if env:
        return Path(env)
    return repo.safe_path(repo.DATA_ROOT, "experiments/live/cloud-telemetry.jsonl") or Path(os.devnull)


def health_path() -> Path:
    env = os.environ.get("REPROUTE_LIVE_HEALTH")
    if env:
        return Path(env)
    return repo.safe_path(repo.DATA_ROOT, "experiments/live/edge-health.csv") or Path(os.devnull)


def _tail_lines(path: Path, keep_head: bool = False) -> tuple[list[str], float] | None:
    """Last <= TAIL_BYTES of a file as lines (partial first line dropped), plus mtime."""
    try:
        with path.open("rb") as handle:
            stat = os.fstat(handle.fileno())
            head = b""
            if stat.st_size > TAIL_BYTES:
                if keep_head:
                    head = handle.readline(MAX_LINE_BYTES)
                handle.seek(stat.st_size - TAIL_BYTES)
                blob = handle.read()
                blob = blob[blob.find(b"\n") + 1:]  # drop the cut line
            else:
                blob = handle.read()
    except OSError:
        return None
    return (head + blob).decode("utf-8", errors="replace").splitlines(), stat.st_mtime


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _record(line: str) -> dict[str, Any] | None:
    try:
        raw = json.loads(line)
    except ValueError:
        return None
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {
        "window_id": raw.get("window_id") if isinstance(raw.get("window_id"), int) else None,
        "rep_id": str(raw.get("rep_id", "unknown")),
        "payload_bytes": _num(raw.get("payload_bytes")),
        "cloud_ms": _num(raw.get("cloud_ms")),
        "t_unix": _num(raw.get("t_unix")),
        "peer": str(raw.get("peer", "unknown")),
    }
    return out if out["window_id"] is not None else None


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def _health(now: float, window_s: float) -> dict[str, Any] | None:
    tail = _tail_lines(health_path(), keep_head=True)
    if tail is None or len(tail[0]) < 2:
        return None
    lines = tail[0]
    names = [n.strip() for n in lines[0].split(",")]
    rows: list[dict[str, float | None]] = []
    for line in lines[1:]:
        cells = line.split(",")
        if len(cells) != len(names):
            continue
        row: dict[str, float | None] = {}
        for name, cell in zip(names, cells, strict=True):
            try:
                row[name] = _num(float(cell))
            except ValueError:
                row[name] = None
        rows.append(row)
    if not rows:
        return None
    series = [
        {"t_unix": r.get("t_unix"), "temp_c": r.get("temp_c")}
        for r in rows
        if r.get("t_unix") is not None and r["t_unix"] >= now - window_s  # type: ignore[operator]
    ]
    return {"latest": rows[-1], "series": series[-HEALTH_POINTS:]}


def snapshot(window_s: float = 300.0, now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    tail = _tail_lines(telemetry_path())
    records = [r for r in map(_record, tail[0]) if r] if tail else []
    base: dict[str, Any] = {
        "window_s": window_s, "status": "no_data", "last_seen_s": None, "peers": {},
        "stats": None, "recent": [], "health": _health(now, window_s),
    }
    if not records or tail is None:
        return base
    stamps = [r["t_unix"] for r in records if r["t_unix"] is not None]
    last = max(stamps) if stamps else tail[1]  # no t_unix at all: file mtime
    age = max(0.0, now - last)
    base["status"] = "streaming" if age < STREAMING_S else "idle"
    base["last_seen_s"] = age
    peers: dict[str, int] = {}
    for r in records:
        peers[r["peer"]] = peers.get(r["peer"], 0) + 1
    base["peers"] = peers
    base["recent"] = records[-RECENT:]
    timed = [r for r in records if r["t_unix"] is not None and r["t_unix"] >= now - window_s]
    win = timed if stamps else records
    rep_n: dict[str, int] = {}
    for r in win:
        rep_n[r["rep_id"]] = rep_n.get(r["rep_id"], 0) + 1
    cloud = [r["cloud_ms"] for r in win if r["cloud_ms"] is not None]
    rate = bytes_s = None
    if stamps and timed:
        span = max(1.0, min(window_s, now - min(r["t_unix"] for r in timed)))
        # an audited window sends two frames (raw + rep): count windows once
        rate = len({(r["peer"], r["window_id"]) for r in timed}) / span * 60
        bytes_s = sum((r["payload_bytes"] or 0) + FRAME_OVERHEAD_BYTES for r in timed) / span
    base["stats"] = {
        "n": len(win), "n_windows": len({(r["peer"], r["window_id"]) for r in win}),
        "windows_per_min": rate, "wire_bytes_per_s": bytes_s,
        # denominator: frames (audit frames included), not windows
        "rep_share": {k: v / len(win) for k, v in rep_n.items()} if win else {},
        "cloud_ms_median": _quantile(cloud, 0.5), "cloud_ms_p95": _quantile(cloud, 0.95),
    }
    return base
