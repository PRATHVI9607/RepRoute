"""Pi-side entry: `check` (health checks) and `run` (replay through the edge runtime).

Edge install only (numpy + onnxruntime + msgpack ...). `run` mirrors `kai edge` and adds
--period-ms (faster-than-real-time replay) and --attempts (bounded connect retries).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import logging
import shutil
import ssl
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from kai.contracts import frame as fr
from kai.edge.bundle import BundleError, load_bundle
from kai.edge.runtime import EdgeConfig, EdgeLinkError, connect_with_backoff, run_edge
from kai.link.framing import PING_CODE, read_reply
from kai.link.tls import client_context, load_dir

# NSRR terms: SHHS windows and ids never leave the machine that holds the licence
ALLOWED_DATASETS = ("har", "sleepedf")


def _vcgencmd(*args: str) -> str:
    exe = shutil.which("vcgencmd")
    if exe is None:
        return "n/a"
    return subprocess.run([exe, *args], capture_output=True, text=True, check=False).stdout.strip()


def _tls(args: argparse.Namespace) -> ssl.SSLContext | None:
    """Mutual TLS with --tls-dir (its device files must exist), plain TCP without it."""
    d = args.tls_dir
    if d is None:
        return None
    missing = [f for f in ("device.crt", "device.key", "ca.crt") if not (d / f).is_file()]
    if missing:
        raise SystemExit(f"--tls-dir {d} lacks {', '.join(missing)}: not falling back to plain TCP")
    return client_context(*load_dir(d, "device"))


async def _ping(host: str, port: int, attempts: int, ctx: ssl.SSLContext | None) -> float:
    reader, writer = await connect_with_backoff(host, port, attempts, ssl=ctx)
    rtts = []
    for _ in range(6):
        t0 = time.perf_counter_ns()
        writer.write(fr.pack(fr.Frame(PING_CODE, b"\0\0\0\0", 0, 0, b"")))
        await writer.drain()
        await read_reply(reader)
        rtts.append((time.perf_counter_ns() - t0) / 1e6)
    writer.close()
    return min(rtts[1:])


def check(args: argparse.Namespace) -> int:
    ok = True

    def report(good: bool, msg: str) -> None:
        nonlocal ok
        ok &= good
        print(("  ok    " if good else "  FAIL  ") + msg)

    try:
        b = load_bundle(args.bundle)  # recomputes every file hash against the manifest
    except (BundleError, OSError, ValueError) as err:
        report(False, f"bundle {args.bundle}: {err}")
        return 1
    m = b.manifest
    digest = hashlib.sha256((args.bundle / "manifest.json").read_bytes()).hexdigest()[:16]
    report(True, f"bundle files match manifest: id {m.bundle_id} dataset {m.dataset_id}")
    print(f"        manifest sha256 {digest} git {m.git_sha[:10]} reps {len(m.rep_ids)}")
    report(m.dataset_id.startswith(ALLOWED_DATASETS), f"dataset {m.dataset_id!r} may run here")
    if args.expect_id:
        report(m.bundle_id == args.expect_id, f"bundle id == expected {args.expect_id}")
    with np.load(args.windows) as z:
        shape, n_ids = z["x"].shape, len(z["window_id"])
    report(
        len(shape) == 2 and shape[1] == m.window_n and shape[0] == n_ids,
        f"replay {shape} matches window_n {m.window_n}",
    )
    throttled = _vcgencmd("get_throttled")
    report(throttled in ("n/a", "throttled=0x0"), f"vcgencmd get_throttled: {throttled}")
    try:
        rtt = asyncio.run(_ping(args.host, args.port, args.attempts, _tls(args)))
        mode = " over mTLS" if _tls(args) else ""
        report(True, f"cloud {args.host}:{args.port} answers PING{mode}, rtt {rtt:.2f} ms")
    except EdgeLinkError as err:
        report(False, str(err))
    return 0 if ok else 1


def run(args: argparse.Namespace) -> int:
    with np.load(args.windows) as z:
        x, ids = z["x"][: args.n], z["window_id"][: args.n]
    b = load_bundle(args.bundle)
    if args.expect_id and b.manifest.bundle_id != args.expect_id:
        sys.exit(f"bundle id {b.manifest.bundle_id} != expected {args.expect_id}")
    if not b.manifest.dataset_id.startswith(ALLOWED_DATASETS):
        sys.exit(f"dataset {b.manifest.dataset_id!r} must not be replayed from this device")
    period = args.period_ms or 1000.0 * b.manifest.window_n / b.manifest.sample_rate_hz
    link = {"shape_bps": args.shape_bps, "initial_bps": args.initial_bps or args.shape_bps or 1e6}
    cfg = EdgeConfig(
        alpha=args.alpha, selector=args.selector, mission=b.mission,
        deadline_ms=args.deadline_ms, period_ms=period, load=args.load, **link,
    )  # fmt: skip
    t0 = time.perf_counter()
    try:
        records = asyncio.run(
            run_edge(
                b, cfg, b.prices, b.energy, x, ids, args.host, args.port, args.telemetry,
                max_attempts=args.attempts, ssl_context=_tls(args),
            )
        )  # fmt: skip
    except (EdgeLinkError, ValueError, RuntimeError) as err:
        print(f"FAIL: {type(err).__name__}: {err}", file=sys.stderr)
        return 1
    done = [r for r in records if "latency_ms" in r]
    lat = np.array([r["latency_ms"] for r in done])
    print(
        f"{len(records)} windows in {time.perf_counter() - t0:.1f} s, {len(done)} delivered, "
        f"period {period:.1f} ms, telemetry -> {args.telemetry}"
    )
    if len(lat):
        med = float(np.median(lat))
        mad = float(np.median(np.abs(lat - med)))
        print(f"latency ms: median {med:.1f}  MAD {mad:.1f}  max {lat.max():.1f}")
    return 0  # undelivered windows (deferred, stale) are in the telemetry, not a crash


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["check", "run"])
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--windows", type=Path, required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=7400)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--deadline-ms", type=float, default=250.0)
    ap.add_argument("--selector", default="s1_greedy_safe")
    ap.add_argument("--period-ms", type=float, default=0.0, help="0: the window's real period")
    ap.add_argument("--shape-bps", type=float, default=None, help="app-level uplink pacing")
    ap.add_argument("--initial-bps", type=float, default=None, help="first bandwidth estimate")
    ap.add_argument("--load", type=float, default=None, help="fixed edge load (default: measured)")
    ap.add_argument("--attempts", type=int, default=10, help="bounded connect retries")
    ap.add_argument("--tls-dir", type=Path, default=None, help="device.crt/.key + ca.crt: mTLS")
    ap.add_argument("--expect-id", default="")
    ap.add_argument("--telemetry", type=Path, default=Path("logs/telemetry.msgpack"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return check(args) if args.cmd == "check" else run(args)


if __name__ == "__main__":
    sys.exit(main())
