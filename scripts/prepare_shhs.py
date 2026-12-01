"""Build transfer/shhs/data/processed/shhs.npz and the L1 split manifest from the raw SHHS nights
fetched by scripts/fetch_shhs.py (pre-registration 2026-11-10 and ADR 0032: split seed 20261012,
5 folds, one repeat)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import typer

from kai.data import shhs
from kai.data.splits import make_l1_splits, save_manifest

WORK = Path(__file__).resolve().parents[1] / "transfer" / "shhs"


def main(
    full_scale_uv: float = shhs.FULL_SCALE_UV,
    seed: int = 20261012,  # ADR 0032
    n_folds: int = 5,
    n_repeats: int = 1,
) -> None:
    ws, report = shhs.build_windowset(WORK / "data/raw", full_scale_uv)
    skipped = cast("dict[str, list[str]]", report["skipped_nights"])
    typer.echo(f"skipped nights per reason: { {k: len(v) for k, v in skipped.items()} }")
    out = WORK / "data/processed/shhs.npz"
    ws.save(out)
    # nights are dropped and counted before fold assignment; one stratum, leave-participants-out
    strata = dict.fromkeys(sorted(set(ws.bearing_id.tolist())), 0)
    l1 = make_l1_splits(strata, ws.dataset_id, seed, n_folds, n_repeats)
    path = save_manifest(l1, WORK / "data/splits")
    (WORK / "data/processed/shhs.report.json").write_text(json.dumps(report, indent=1))
    typer.echo(json.dumps(report))
    typer.echo(f"wrote {out} and {path.name}")


if __name__ == "__main__":
    typer.run(main)
