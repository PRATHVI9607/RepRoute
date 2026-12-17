"""Replay real processed windows through the edge-cloud runtime for the replay bench (/bench)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from kai.cloud.heads import HeadZoo
from kai.cloud.server import CloudServer
from kai.contracts.frame import OVERHEAD_BYTES
from kai.contracts.representation import REP_CODES
from kai.contracts.windows import WindowSet
from kai.edge.bundle import Bundle, BundleError, load_bundle
from kai.edge.runtime import EdgeConfig, run_edge

LINK_RATES_BPS = (64000.0, 256000.0, 1000000.0)
# 20 ms per window: 2000 windows replay in ~40 s, inside the page's 120 s poll limit
MAX_COUNT = 2000
PERIOD_MS = 20.0
SELECTOR = "s1_greedy_safe"
DEADLINE_MS = 250.0


def _check_compatibility(ws: WindowSet, bundle: Bundle) -> None:
    manifest = bundle.manifest
    if (
        ws.dataset_id != manifest.dataset_id
        or ws.window_n != manifest.window_n
        or not np.isclose(ws.sample_rate_hz, manifest.sample_rate_hz, rtol=0, atol=1e-8)
    ):
        raise ValueError("Windows do not match bundle metadata")


def _refuse_shhs(ws: WindowSet) -> None:
    if ws.dataset_id.lower().startswith("shhs"):
        raise ValueError("SHHS is refused: unit IDs are NSRR participant IDs (DUA)")


def _test_units(ws: WindowSet, bundle: Bundle) -> list[int]:
    """Indexes of the units the bundle's fold held out as test; [] when its split file is absent."""
    m = bundle.manifest
    root = Path(__file__).resolve().parents[1]
    paths = [*root.glob(f"data/splits/*_{m.split_id}.json"),
             *root.glob(f"transfer/*/data/splits/*_{m.split_id}.json")]  # fmt: skip
    if len(paths) != 1:
        return []
    folds = json.loads(paths[0].read_text())["folds"]
    fold = next((f for f in folds if f["fold"] == m.fold and f.get("repeat", 0) == m.repeat), None)
    if fold is None:
        return []
    test = set(fold["test"])
    return [i for i, unit in enumerate(np.unique(ws.bearing_id).tolist()) if unit in test]


def describe_inputs(dataset: Path, bundle_path: Path) -> dict[str, Any]:
    """Return the bounded control surface for these local artifacts."""
    ws = WindowSet.load(dataset)
    _refuse_shhs(ws)
    bundle = load_bundle(bundle_path)
    _check_compatibility(ws, bundle)
    unit_windows = np.unique(ws.bearing_id, return_counts=True)[1]
    alphas = sorted(
        {round(float(entry.alpha), 12) for entry in bundle.lambdas.entries if entry.variant == "v0"}
    )
    if not alphas:
        raise ValueError("Bundle has no v0 alpha calibrations")
    return {
        "dataset_id": ws.dataset_id,
        "bundle_id": bundle.manifest.bundle_id,
        # Indexes only: raw unit IDs never reach the browser.
        "units": list(range(len(unit_windows))),
        "unit_windows": [int(n) for n in unit_windows],
        # Units the bundle never trained or calibrated on: the only honest ones to replay.
        "test_units": _test_units(ws, bundle),
        "alphas": alphas,
        "link_rates_bps": list(LINK_RATES_BPS),
        "max_count": MAX_COUNT,
        "period_ms": PERIOD_MS,
        "selector": SELECTOR,
        "notice": "Accelerated localhost replay of real processed windows; functional slice only, "
        "not a certified result.",
    }


def load_inputs(
    windows_path: Path,
    bundle_path: Path,
    unit_index: int,
    count: int,
    alpha: float,
    shape_bps: float,
) -> tuple[WindowSet, Bundle]:
    if not isinstance(count, int) or not 1 <= count <= MAX_COUNT:
        raise ValueError(f"count must be an integer in 1..{MAX_COUNT}")
    if not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be a finite value in (0, 1)")
    if not isinstance(shape_bps, (int, float)) or not any(
        math.isclose(float(shape_bps), rate, rel_tol=0.0, abs_tol=1e-9) for rate in LINK_RATES_BPS
    ):
        raise ValueError(f"shape_bps must be one of {list(LINK_RATES_BPS)}")
    if not isinstance(unit_index, int) or isinstance(unit_index, bool) or unit_index < 0:
        raise ValueError("unit_index must be a non-negative integer")

    ws = WindowSet.load(windows_path)
    _refuse_shhs(ws)
    bundle = load_bundle(bundle_path)
    _check_compatibility(ws, bundle)
    alphas = [float(entry.alpha) for entry in bundle.lambdas.entries if entry.variant == "v0"]
    if not any(math.isclose(float(alpha), value, rel_tol=0.0, abs_tol=1e-12) for value in alphas):
        raise ValueError(f"alpha must be one of this bundle's v0 calibrations: {sorted(alphas)}")
    units = np.unique(ws.bearing_id)
    if unit_index >= len(units):
        raise ValueError("unit_index is not present in these windows")
    indexes = np.flatnonzero(ws.bearing_id == units[unit_index])[:count]
    return ws.take(indexes), bundle


def _row_projection(
    records: list[dict[str, Any]],
    rep_ids: list[str],
    raw_decisions: list[int],
) -> list[dict[str, Any]]:
    code_to_rep = {REP_CODES[rep_id]: rep_id for rep_id in rep_ids if rep_id in REP_CODES}
    rows: list[dict[str, Any]] = []
    for sequence, record in enumerate(records):
        rep_raw = record.get("rep")
        rep_code = record.get("rep_code")
        flag = str(record.get("flag", "unknown"))
        if isinstance(rep_code, (int, np.integer)) and int(rep_code) in code_to_rep:
            rep = code_to_rep[int(rep_code)]
        elif flag in {"deferred", "dropped"}:
            rep = flag
        elif isinstance(rep_raw, (int, np.integer)) and 0 <= int(rep_raw) < len(rep_ids):
            rep = rep_ids[int(rep_raw)]
        elif rep_raw == -1 or rep_raw is None:
            rep = "deferred"
        else:
            rep = f"rep_{rep_raw}"
        latency = record.get("latency_ms")
        latency_ms = round(float(latency), 3) if latency is not None else None
        safe_flags = record.get("safe") or []
        safe = [
            rep_ids[index]
            for index, allowed in enumerate(safe_flags)
            if allowed and 0 <= index < len(rep_ids)
        ]
        decision = record.get("decision")
        rows.append(
            {
                "sequence": sequence,
                "rep": rep,
                "flag": flag,
                "bytes": int(record.get("bytes", 0)),
                "latency_ms": latency_ms,
                "decision": int(decision) if decision is not None else None,
                "late": bool(
                    latency is not None and decision is not None and float(latency) > DEADLINE_MS
                ),
                "safe": safe,
                "raw_decision": int(raw_decisions[sequence]),
            }
        )
    return rows


async def _replay_async(
    ws: WindowSet, bundle: Bundle, alpha: float, shape_bps: float, period_ms: float
) -> list[dict[str, Any]]:
    zoo = HeadZoo(bundle.path)
    server = CloudServer(zoo)
    listener = await asyncio.start_server(server.serve_client, "127.0.0.1", 0)
    try:
        port = listener.sockets[0].getsockname()[1]
        cfg = EdgeConfig(
            alpha=float(alpha),
            selector=SELECTOR,
            mission=bundle.mission,
            deadline_ms=DEADLINE_MS,
            period_ms=period_ms,
            shape_bps=float(shape_bps),
        )
        records = await run_edge(
            bundle,
            cfg,
            bundle.prices,
            bundle.energy,
            ws.x,
            ws.window_id,
            "127.0.0.1",
            port,
        )
    finally:
        listener.close()
        await listener.wait_closed()

    raw = zoo.reps.get("r0_raw")
    if raw is None:
        raise ValueError("Bundle menu has no r0_raw reference")
    raw_decisions = [
        int(zoo.head("r0_raw", raw.decode_for_head(payload)))
        for payload in (raw.encode(window) for window in ws.x)
    ]
    return _row_projection(records, list(bundle.manifest.rep_ids), raw_decisions)


def replay(
    ws: WindowSet,
    bundle: Bundle,
    alpha: float,
    shape_bps: float,
    period_ms: float = PERIOD_MS,
    unit_index: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one short slice and return compact rows plus an explicit non-certified summary."""
    if not math.isfinite(period_ms) or period_ms <= 0:
        raise ValueError("period must be positive and finite")
    records = asyncio.run(_replay_async(ws, bundle, alpha, shape_bps, period_ms))
    raw_per_window = int(2 * ws.window_n + OVERHEAD_BYTES)
    total_wire_bytes = sum(row["bytes"] for row in records)
    delivered = [row for row in records if row["decision"] is not None]
    raw_total = raw_per_window * len(delivered)
    compared = [row for row in delivered if row["raw_decision"] is not None]
    disagreements = sum(row["decision"] != row["raw_decision"] for row in compared)
    summary = {
        "dataset": ws.dataset_id,
        "bundle_id": bundle.manifest.bundle_id,
        "unit_index": unit_index,
        "alpha": float(alpha),
        "link_bps": float(shape_bps),
        "period_ms": float(period_ms),
        "selector": SELECTOR,
        "n_windows": len(records),
        "delivered_windows": len(delivered),
        "frames": len(delivered),
        "total_wire_bytes": total_wire_bytes,
        "raw_wire_bytes_per_window": raw_per_window,
        "raw_wire_bytes_total": raw_total,
        "bytes_saved_n_delivered": len(delivered),
        "bytes_saved_pct": round((1.0 - total_wire_bytes / raw_total) * 100.0, 2)
        if raw_total
        else None,
        "decision_count": len(compared),
        "disagreement_count": disagreements,
        "decision_agreement_pct": round((1.0 - disagreements / len(compared)) * 100.0, 2)
        if compared
        else None,
        "late_windows": sum(bool(row["late"]) for row in delivered),
        "representations": dict(sorted(Counter(row["rep"] for row in records).items())),
        "independent_evaluation": False,
        "notice": "Accelerated functional replay of recorded windows; not a certified "
        "statistical result.",
    }
    return records, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--unit-index", type=int, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--shape-bps", type=float, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--period-ms", type=float, default=PERIOD_MS)
    args = parser.parse_args(argv)

    out = args.out.resolve()
    if out.exists():
        print("Bench replay refused: output directory already exists.", file=sys.stderr)
        return 2
    sources = (args.windows.resolve(), args.bundle.resolve())
    for source in sources:
        if out == source or out in source.parents or source in out.parents:
            print("Bench replay refused: output must not overlap inputs.", file=sys.stderr)
            return 2
    try:
        ws, bundle = load_inputs(
            args.windows,
            args.bundle,
            args.unit_index,
            args.count,
            args.alpha,
            args.shape_bps,
        )
        rows, summary = replay(
            ws, bundle, args.alpha, args.shape_bps, args.period_ms, unit_index=args.unit_index
        )
    except (ValueError, OSError, BundleError) as exc:
        print(f"Bench replay refused: {exc}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=False)
    with (out / "windows.jsonl").open("x", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    with (out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Functional bench replay: {len(rows)} windows written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
