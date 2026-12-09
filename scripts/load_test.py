"""Cloud load test: one cloud (loopback, ephemeral port) and K concurrent simulated edges.

    uv run --no-sync python scripts/load_test.py [--quick] [--ks 1,2,4] [--windows 100]

Each edge replays HAR windows through `kai.edge.runtime.run_edge` at a fast period. The cloud runs
as its own process so its CPU and RSS are its own. The edges share this process (one event loop),
so past a few edges the edge side, not the cloud, can be the bottleneck: read "windows/s" with that
in mind. Output: experiments/load/<date>/load.json and load.md. Exploratory.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from kai.edge.bundle import load_bundle
from kai.edge.runtime import EdgeConfig, run_edge

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "transfer/har/artifacts/bundles/12f4c8d563b9"
WINDOWS = ROOT / "transfer/har/data/processed/har.npz"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_cloud(port: int) -> subprocess.Popen:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "KAI_WORK": str(ROOT / "transfer/har")}
    cmd = [sys.executable, "-m", "kai.cloud.server", str(BUNDLE), "--host", "127.0.0.1"]
    proc = subprocess.Popen(
        [*cmd, "--port", str(port)],
        env=env,
        cwd=ROOT,
        preexec_fn=lambda: os.nice(5),  # noqa: PLW1509
    )
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"cloud exited with {proc.returncode}")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return proc
        except OSError:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("cloud did not start within 120 s")


async def _sample_rss(p: psutil.Process, peak: list[int]) -> None:
    while True:
        peak[0] = max(peak[0], p.memory_info().rss)
        await asyncio.sleep(0.2)


async def _run_k(
    bundle, k: int, port: int, x, ids, period_ms: float, cloud: psutil.Process
) -> dict:
    cfg = EdgeConfig(
        alpha=0.05, mission=bundle.mission, deadline_ms=250.0, period_ms=period_ms, load=0.0
    )
    cpu0, t0 = cloud.cpu_times(), time.perf_counter()
    peak = [cloud.memory_info().rss]
    sampler = asyncio.create_task(_sample_rss(cloud, peak))
    results = await asyncio.gather(
        *[
            run_edge(bundle, cfg, bundle.prices, bundle.energy, x, ids, "127.0.0.1", port)
            for _ in range(k)
        ],
        return_exceptions=True,
    )
    wall = time.perf_counter() - t0
    sampler.cancel()
    cpu1 = cloud.cpu_times()
    cpu_s = cpu1.user + cpu1.system - cpu0.user - cpu0.system
    errors = [repr(r) for r in results if isinstance(r, BaseException)]
    records = [r for res in results if not isinstance(res, BaseException) for r in res]
    lat = np.array([r["latency_ms"] for r in records if "latency_ms" in r])
    sent = k * len(x)
    q = (lambda p: float(np.percentile(lat, p))) if len(lat) else (lambda _p: None)
    return {
        "k": k,
        "windows_per_edge": len(x),
        "wall_s": round(wall, 2),
        "windows_per_s": round(len(records) / wall, 1),
        "delivered_pct": round(100.0 * len(lat) / sent, 1),
        "latency_p50_ms": q(50),
        "latency_p95_ms": q(95),
        "latency_p99_ms": q(99),
        "cloud_cpu_pct": round(100.0 * max(0.0, cpu_s) / wall, 1),
        "cloud_rss_mb": round(peak[0] / 2**20, 1),
        "edge_errors": errors,
    }


def _md(rows: list[dict], meta: dict) -> str:
    f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
    head = (
        f"# Cloud load test ({meta['date']})\n\n"
        f"HAR bundle {BUNDLE.name}, {meta['windows']} windows per edge, "
        f"period {meta['period_ms']} ms, "
        f"loopback, {meta['cpus']} logical CPUs. Edges share one Python process, so large K "
        "is partly an edge-side limit. CPU % is of one core. Exploratory.\n\n"
        "| K | windows/s | delivered % | p50 ms | p95 ms | p99 ms "
        "| cloud CPU % | cloud RSS MB | edge errors |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    body = "".join(
        f"| {r['k']} | {r['windows_per_s']} | {r['delivered_pct']} | {f(r['latency_p50_ms'])} "
        f"| {f(r['latency_p95_ms'])} | {f(r['latency_p99_ms'])} | {r['cloud_cpu_pct']} "
        f"| {r['cloud_rss_mb']} | {len(r['edge_errors'])} |\n"
        for r in rows
    )
    return head + body


async def main_async(args: argparse.Namespace) -> list[dict]:
    ks = [int(v) for v in args.ks.split(",")]
    n = args.windows
    with np.load(WINDOWS) as z:
        x, ids = z["x"][:n], z["window_id"][:n]
    bundle = load_bundle(BUNDLE)
    port = _free_port()
    assert port != 7400
    proc = _start_cloud(port)
    rows = []
    try:
        cloud = psutil.Process(proc.pid)
        for k in ks:
            print(f"K={k} ...", flush=True)
            rows.append(await _run_k(bundle, k, port, x, ids, args.period_ms, cloud))
            print(
                f"  {rows[-1]['windows_per_s']} win/s, delivered {rows[-1]['delivered_pct']} %, "
                f"p95 {rows[-1]['latency_p95_ms']}, errors {len(rows[-1]['edge_errors'])}"
            )
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="K in 1,2,4 and 20 windows each")
    ap.add_argument("--ks", default=None, help="comma list; default 1,2,4,8,16,32")
    ap.add_argument("--windows", type=int, default=None, help="windows per edge (default 100)")
    ap.add_argument("--period-ms", type=float, default=20.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.ks = args.ks or ("1,2,4" if args.quick else "1,2,4,8,16,32")
    args.windows = args.windows or (20 if args.quick else 100)
    os.nice(10)  # a soak test may be measuring on this machine
    rows = asyncio.run(main_async(args))
    date = dt.date.today().isoformat()
    out = args.out or ROOT / "experiments/load" / (date + ("-quick" if args.quick else ""))
    out.mkdir(parents=True, exist_ok=True)
    meta = {"date": date, "windows": args.windows, "period_ms": args.period_ms,
            "cpus": os.cpu_count(), "quick": args.quick}  # fmt: skip
    (out / "load.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    (out / "load.md").write_text(_md(rows, meta))
    print(f"-> {out}")
    return 1 if any(r["edge_errors"] for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
