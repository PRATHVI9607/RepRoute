"""Summarise one edge telemetry msgpack (msgpack + numpy only; runs on the laptop or the Pi).

summarise_telemetry.py telemetry.msgpack --manifest <bundle>/manifest.json [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import msgpack
import numpy as np


def summarise(records: list[dict], rep_ids: list[str]) -> dict:
    """Per-run figures. A window is delivered when it has `latency_ms`; a miss is a delivered
    window later than its own `deadline_ms`, or an undelivered one (deferred, stale)."""
    hist = Counter(rep_ids[r["rep"]] if 0 <= r["rep"] < len(rep_ids) else str(r["rep"])
                   for r in records)  # fmt: skip
    done = [r for r in records if "latency_ms" in r]
    lat = np.array([r["latency_ms"] for r in done], dtype=float)
    out: dict = {
        "windows": len(records),
        "delivered": len(done),
        "rep_hist": dict(sorted(hist.items())),
        "median_wire_bytes": float(np.median([r["bytes"] for r in records])) if records else None,
        "deadline_misses": sum(
            1 for r in records if "latency_ms" not in r or r["latency_ms"] > r["deadline_ms"]
        ),
        "median_bandwidth_bps": (
            float(np.median([r["bandwidth_bps"] for r in records])) if records else None
        ),
    }
    for key, q in (("latency_p50_ms", 50), ("latency_p95_ms", 95)):
        out[key] = float(np.percentile(lat, q)) if len(lat) else None
    return out


def load(telemetry: Path, manifest: Path) -> dict:
    records = msgpack.unpackb(telemetry.read_bytes())
    return summarise(records, json.loads(manifest.read_text())["rep_ids"])


def md_row(label: str, s: dict) -> str:
    f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
    hist = ", ".join(f"{k} {v}" for k, v in s["rep_hist"].items())
    return (
        f"| {label} | {hist} | {f(s['median_wire_bytes'])} | {s['delivered']}/{s['windows']} "
        f"| {f(s['latency_p50_ms'])} | {f(s['latency_p95_ms'])} | {s['deadline_misses']} |"
    )


MD_HEADER = (
    "| scenario | representations | median wire bytes | delivered | latency p50 ms "
    "| latency p95 ms | deadline misses |\n|---|---|---|---|---|---|---|"
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("telemetry", type=Path)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--md-row", metavar="LABEL", help="print one Markdown table row, not JSON")
    args = ap.parse_args()
    s = load(args.telemetry, args.manifest)
    if args.md_row:
        print(md_row(args.md_row, s))
    else:
        json.dump(s, sys.stdout, indent=1)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
