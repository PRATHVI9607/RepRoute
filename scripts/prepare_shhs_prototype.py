"""Prepare SHHS prototype data separately from the registered study artifacts.

Example: uv run --no-sync python scripts/prepare_shhs_prototype.py
The output directory must not already exist. The sample is not a confirmatory study.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kai.data import shhs
from kai.data.splits import make_l1_splits, save_manifest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "transfer" / "shhs-prototype"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=DEFAULT / "data" / "prepared")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory already exists; choose a new directory")
    ws, report = shhs.build_windowset(args.raw)
    strata = dict.fromkeys(sorted(set(ws.bearing_id.tolist())), 0)
    manifest = make_l1_splits(strata, ws.dataset_id, seed=20261012, n_folds=5, n_repeats=1)
    args.out.mkdir(parents=True, exist_ok=False)
    ws.save(args.out / "shhs.npz")
    save_manifest(manifest, args.out / "splits")
    (args.out / "shhs.report.json").write_text(json.dumps(report, indent=1))
    print(
        f"Prepared {report['n_subjects']} participants in {args.out} (prototype, not confirmatory)."
    )


if __name__ == "__main__":
    main()
