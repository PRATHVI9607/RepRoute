"""Soak report: device health over time plus per-run delivery and latency drift (exploratory).

soak_report.py --health health.csv --manifest <bundle>/manifest.json run1.msgpack run2.msgpack ...

Health CSV columns (scripts/pi soak loop): t_unix,temp_c,throttled,mem_avail_mb,edge_rss_mb,load1.
Drift is descriptive: the median latency of the first and last `--edge-n` delivered windows of a
run, and the least-squares slope of the edge RSS while an edge process was alive.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import msgpack
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from summarise_telemetry import MD_HEADER, md_row, summarise

RSS_ALIVE_MB = 20  # below this no edge process was running (between runs)


def health(rows: list[dict[str, str]]) -> dict:
    t = np.array([float(r["t_unix"]) for r in rows])
    rss = np.array([float(r["edge_rss_mb"]) for r in rows])
    alive = rss >= RSS_ALIVE_MB
    slope = None
    if alive.sum() >= 3 and np.ptp(t[alive]) > 0:
        slope = float(np.polyfit((t[alive] - t[0]) / 3600.0, rss[alive], 1)[0])
    temp = np.array([float(r["temp_c"]) for r in rows])
    mem = np.array([float(r["mem_avail_mb"]) for r in rows])
    return {
        "samples": len(rows),
        "hours": float((t[-1] - t[0]) / 3600.0) if len(t) else 0.0,
        "temp_c_min": float(temp.min()),
        "temp_c_max": float(temp.max()),
        "throttled_flags": sorted({r["throttled"] for r in rows}),
        "mem_avail_mb_min": float(mem.min()),
        "edge_rss_mb_max": float(rss.max()),
        "edge_rss_mb_per_h": slope,
    }


def drift(records: list[dict], edge_n: int) -> dict:
    lat = [r["latency_ms"] for r in records if "latency_ms" in r]
    if len(lat) < 2 * edge_n:
        return {"first_p50_ms": None, "last_p50_ms": None}
    return {
        "first_p50_ms": float(np.median(lat[:edge_n])),
        "last_p50_ms": float(np.median(lat[-edge_n:])),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--health", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--edge-n", type=int, default=100)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    rep_ids = json.loads(args.manifest.read_text())["rep_ids"]
    with args.health.open() as fh:
        h = health(list(csv.DictReader(fh)))
    runs = []
    for p in args.runs:
        recs = msgpack.unpackb(p.read_bytes())
        runs.append({"file": p.name, **summarise(recs, rep_ids), **drift(recs, args.edge_n)})
    f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
    print(
        f"Health: {h['samples']} samples over {h['hours']:.2f} h; temperature "
        f"{h['temp_c_min']:.1f}-{h['temp_c_max']:.1f} C; throttled flags "
        f"{', '.join(h['throttled_flags'])}; min available memory "
        f"{h['mem_avail_mb_min']:.0f} MB; edge RSS max {h['edge_rss_mb_max']:.0f} MB, "
        f"slope {f(h['edge_rss_mb_per_h'])} MB/h.\n"
    )
    print(MD_HEADER)
    for r in runs:
        print(md_row(r["file"], r))
    print(f"\nLatency drift, median of first vs last {args.edge_n} delivered windows (ms):")
    for r in runs:
        print(f"- {r['file']}: {f(r['first_p50_ms'])} -> {f(r['last_p50_ms'])}")
    if args.json:
        args.json.write_text(json.dumps({"health": h, "runs": runs}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
