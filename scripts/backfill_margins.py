"""Write `margins_<tag>.npz` (cloud-head softmax margins, M1) next to every finished fold.

    uv run --no-sync python scripts/backfill_margins.py --work transfer/har --dataset har

One process; CPU-heavy on big datasets (re-encodes every window per representation).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True, help="the KAI_WORK directory")
    ap.add_argument("--dataset", required=True, help="har | speechcmd | sleepedf | ...")
    args = ap.parse_args()
    os.environ["KAI_WORK"] = str(args.work.resolve())  # before work() is first called

    import numpy as np

    from kai.bench.config import load_config, work
    from kai.bench.evaluate import escalation_margins
    from kai.bench.experiments import fold_dirs
    from kai.tasks.pipeline import Table

    cfg = load_config([f"dataset={args.dataset}"])
    for fold in fold_dirs(cfg):
        t0 = time.perf_counter()
        table = Table.load(fold / "table.npz")
        out = escalation_margins(fold, table, work() / cfg.dataset.windows)  # raises on parity
        cols = np.isfinite(out[0]).any(axis=0) if out is not None else []
        reps = [r for r, ok in zip(table.rep_ids, cols, strict=False) if ok]
        print(
            f"{fold.name}: n={len(table.window_id)} reps_with_margins={len(reps)} "
            f"parity=ok {time.perf_counter() - t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
