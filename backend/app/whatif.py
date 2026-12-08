"""Bandwidth what-if: per-bandwidth means of a stored E3 grid (results.parquet), no live run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

KAI = "kai_s1_v0"
BASELINE = "b14_edge_inference"
LINK, N_SENSORS, LOAD = "static", 1, 0.0
_COLS = [
    "fold",
    "link",
    "bandwidth_bps",
    "deadline_ms",
    "load",
    "n_sensors",
    "alpha",
    "policy",
    "cost",
    "bytes",
    "slo_violation",
    "rate_certified",
]


def grid_options(path: Path) -> dict[str, list[float]]:
    frame = pd.read_parquet(path, columns=["alpha", "deadline_ms"])
    return {
        "alphas": sorted(frame.alpha.unique().tolist()),
        "deadlines_ms": sorted(frame.deadline_ms.unique().tolist()),
    }


def per_bandwidth(path: Path, alpha: float, deadline_ms: float) -> dict[str, Any]:
    """Fold-mean cost, bytes and representation shares of Kai and b14 at each stored bandwidth."""
    share_cols = [c for c in pd.read_parquet(path).columns if c.startswith("share/")]
    frame = pd.read_parquet(path, columns=_COLS + share_cols)
    cell = frame[
        (frame.link == LINK)
        & (frame.n_sensors == N_SENSORS)
        & (frame.load == LOAD)
        & (frame.alpha == alpha)
        & (frame.deadline_ms == deadline_ms)
        & frame.policy.isin([KAI, BASELINE])
    ]
    mean = cell.groupby(["policy", "bandwidth_bps"]).mean(numeric_only=True)
    rows = []
    for bw in sorted(cell.bandwidth_bps.unique().tolist()):
        if (KAI, bw) not in mean.index or (BASELINE, bw) not in mean.index:
            continue
        k, b = mean.loc[(KAI, bw)], mean.loc[(BASELINE, bw)]
        shares = {c.removeprefix("share/"): float(k[c]) for c in share_cols}
        rows.append(
            {
                "bandwidth_bps": bw,
                "kai": {
                    "cost": float(k.cost),
                    "bytes": float(k.bytes),
                    "slo_violation": float(k.slo_violation),
                    "rate_certified": float(k.rate_certified),
                    "shares": shares,
                    "top_rep": max(shares, key=lambda r: shares[r]),
                },
                "b14": {
                    "cost": float(b.cost),
                    "bytes": float(b.bytes),
                    "slo_violation": float(b.slo_violation),
                },
                "cost_ratio": float(k.cost / b.cost) if b.cost else None,
            }
        )
    return {"n_folds": int(cell.fold.nunique()), "bandwidths": rows}
