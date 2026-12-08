"""Replay processed SHHS windows through an existing bundle on localhost."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

from kai.cloud.heads import HeadZoo
from kai.cloud.server import CloudServer
from kai.contracts.windows import WindowSet
from kai.edge.bundle import Bundle, load_bundle
from kai.edge.runtime import EdgeConfig, run_edge


def load_inputs(
    windows_path: Path, bundle_path: Path, participant_index: int, count: int
) -> tuple[WindowSet, Bundle]:
    if participant_index < 0 or count <= 0:
        raise ValueError("participant index must be nonnegative and count positive")
    ws = WindowSet.load(windows_path)
    bundle = load_bundle(bundle_path)
    manifest = bundle.manifest
    if (
        ws.dataset_id != "shhs-v1"
        or ws.dataset_id != manifest.dataset_id
        or ws.window_n != manifest.window_n
        or not np.isclose(ws.sample_rate_hz, manifest.sample_rate_hz, rtol=0, atol=1e-8)
    ):
        raise ValueError("SHHS windows do not match bundle metadata")
    participants = np.unique(ws.bearing_id)
    if participant_index >= len(participants):
        raise ValueError("participant index out of range")
    indexes = np.flatnonzero(ws.bearing_id == participants[participant_index])[:count]
    if not len(indexes):
        raise ValueError("participant has no windows")
    return ws.take(indexes), bundle


async def replay(ws: WindowSet, bundle: Bundle, period_ms: float) -> list[dict]:
    if not np.isfinite(period_ms) or period_ms <= 0:
        raise ValueError("period must be positive and finite")
    server = CloudServer(HeadZoo(bundle.path))
    listener = await asyncio.start_server(server.serve_client, "127.0.0.1", 0)
    try:
        cfg = EdgeConfig(
            alpha=0.05, selector="s1_greedy_safe", mission=bundle.mission, period_ms=period_ms
        )
        return await run_edge(
            bundle,
            cfg,
            bundle.prices,
            bundle.energy,
            ws.x,
            ws.window_id,
            "127.0.0.1",
            listener.sockets[0].getsockname()[1],
        )
    finally:
        listener.close()
        await listener.wait_closed()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--participant-index", type=int, default=0)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--period-ms", type=float, default=20.0)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error("output directory already exists")
    for source in (args.windows.resolve(), args.bundle.resolve()):
        if out == source or out in source.parents or source in out.parents:
            parser.error("output directory must not overlap input paths")
    if not np.isfinite(args.period_ms) or args.period_ms <= 0:
        parser.error("period must be positive and finite")
    ws, bundle = load_inputs(args.windows, args.bundle, args.participant_index, args.count)
    records = asyncio.run(replay(ws, bundle, args.period_ms))
    fields = ("rep", "flag", "bytes", "latency_ms", "decision", "cloud_error", "audited")
    rows = [
        {
            "sequence": i,
            **{
                key: (value.item() if isinstance(value, np.generic) else value)
                for key in fields
                if (value := record.get(key)) is not None
            },
        }
        for i, record in enumerate(records)
    ]
    summary = {
        "dataset": "shhs-v1",
        "bundle_id": bundle.manifest.bundle_id,
        "n_windows": len(rows),
        "requested_windows": len(ws),
        "delivered_windows": sum("decision" in row for row in rows),
        "period_ms": args.period_ms,
        "selector": "s1_greedy_safe",
        "alpha": 0.05,
        "independent_evaluation": False,
        "notice": "Functional replay only; participant independence and deployment validity "
        "are not established.",
    }
    out.mkdir(parents=True, exist_ok=False)
    with (out / "windows.jsonl").open("x") as stream:
        stream.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    with (out / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Functional replay: {len(rows)} windows; output saved to {out}")


if __name__ == "__main__":
    main()
