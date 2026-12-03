"""Replay one Sleep-EDF test night through the real edge/cloud runtime (ADR 0033, exploratory).

    KAI_WORK=transfer/sleepedf python scripts/demo.py     (or `make demo`)

Three policies on the same night over loopback sockets, the edge shaping its uplink with the
runtime's token bucket: b14 (a frame per window), b14_delta (send on change + heartbeat) and
kai_cdc (also suppress predicted flickers, τ̂ calibrated at alpha). Writes
experiments/demo/<policy>.jsonl (one object per window) and experiments/demo/summary.json.
The night's real id is not written.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import tempfile
from pathlib import Path

import numpy as np
import typer
from sklearn.metrics import f1_score

from kai.bench.bundle import BundleMeta, build_bundle, git_state
from kai.bench.config import ROOT, energy_of, load_config, prices_of, work
from kai.bench.experiments import fold_dirs, load_profiles
from kai.certify import delta
from kai.cloud.heads import HeadZoo
from kai.cloud.server import CloudServer
from kai.contracts.windows import WindowSet
from kai.edge.bundle import Bundle, load_bundle
from kai.edge.runtime import EdgeConfig, run_edge
from kai.tasks.pipeline import Table

POLICIES = {"b14": "off", "b14_delta": "exact", "kai_cdc": "cdc"}  # name → delta mode


async def run_policy(bundle: Bundle, cfg: EdgeConfig, x: np.ndarray) -> list[dict]:
    server = CloudServer(HeadZoo(bundle.path))
    srv = await asyncio.start_server(server.serve_client, "127.0.0.1", 0)
    port = srv.sockets[0].getsockname()[1]
    try:
        b = bundle
        return await run_edge(b, cfg, b.prices, b.energy, x, np.arange(len(x)), "127.0.0.1", port)
    finally:
        srv.close()
        await srv.wait_closed()


def main(
    out: Path = ROOT / "experiments" / "demo",
    alpha: float = 0.05,
    rate_bps: float = 1e6,
    period_ms: float = 20.0,
    deadline_ms: float = 250.0,
) -> None:
    cfg = load_config(["dataset=sleepedf"])
    fold = fold_dirs(cfg)[0]
    assert fold.name == "s0_r0f0", fold
    ws = WindowSet.load(work() / cfg.dataset.windows)
    table = Table.load(fold / "table.npz")  # same row order as `ws`
    o = delta.order(table.bearing_id, table.window_id)
    o = o[table.of("test")[o]]
    night = o[table.bearing_id[o] == table.bearing_id[o[0]]]  # first test unit, in window order
    x, label = ws.x[night], ws.label[night]
    period_s = ws.x.shape[1] / ws.sample_rate_hz

    meta = BundleMeta.from_fold(fold, ws.dataset_id, ws.sample_rate_hz)
    profiles, overheads = load_profiles()
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "dataset": "Sleep-EDF", "unit_index": 0, "alpha": alpha, "rate_bps": rate_bps,
        "period_ms": period_ms, "n_windows": len(x),
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_sha": git_state()[0], "policies": {},
    }  # fmt: skip
    with tempfile.TemporaryDirectory(prefix="kai-demo-") as tmp:
        path = build_bundle(
            fold, Path(tmp), profiles, overheads, meta, prices_of(cfg), energy_of(cfg),
            cfg.profile.mission,
        )  # fmt: skip
        bundle = load_bundle(path)
        if bundle.delta is not None:  # τ̂ = -1 means CRC certified no suppression at this α
            summary["cdc_tau_by_alpha"] = {str(a): t for a, t in bundle.delta.tau.items()}
        for name, mode in POLICIES.items():
            edge_cfg = EdgeConfig(
                alpha=alpha, selector="b14", delta=mode, period_ms=period_ms,  # type: ignore[arg-type]
                shape_bps=rate_bps, deadline_ms=deadline_ms, load=0.0,
            )  # fmt: skip
            recs = asyncio.run(run_policy(bundle, edge_cfg, x))
            rows = [
                {
                    "window_id": i, "t_s": i * period_s, "label": int(label[i]),
                    "f_raw": r["f_raw"], "held": r["held"], "sent": bool(r["sent"]),
                    "wire_bytes": r["bytes"], "latency_ms": r["eff_latency_ms"],
                    "late": bool(r["late"]),
                }
                for i, r in enumerate(recs)
            ]  # fmt: skip
            (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            held = np.array([r["held"] for r in rows])
            frames = sum(r["sent"] for r in rows)
            summary["policies"][name] = {
                "wire_bytes_total": sum(r["wire_bytes"] for r in rows), "frames": frames,
                "rate_silent": 1.0 - frames / len(rows),
                "disagreement": float(np.mean(held != [r["f_raw"] for r in rows])),
                "macro_f1_vs_label": float(f1_score(label, held, average="macro")),
                "late_rate": float(np.mean([r["late"] for r in rows])),
            }  # fmt: skip
    base = summary["policies"]["b14"]["wire_bytes_total"]
    for p in summary["policies"].values():
        p["bytes_vs_b14"] = p["wire_bytes_total"] / base
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    typer.echo(json.dumps(summary["policies"], indent=1))


if __name__ == "__main__":
    typer.run(main)
