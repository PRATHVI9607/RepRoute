"""Exploratory: does neighbouring-epoch context raise label macro-F1 above f_raw's? (ADR 0033 notes)

For every fold: f_raw's class probabilities on every window (its stored ONNX model), then a
context head on [p_t, p_{t-1}, …, p_{t-K}] (causal, deployable live) or on [p_{t-K} … p_{t+K}]
(two-sided, offline overnight scoring), within each unit in window order. The head and K are
chosen by inner cross-validation over `ptrain` units only (never `calib` or `test`); f_raw was
trained on `train`, so its outputs on `ptrain` are honest. Test is scored once per fold. Every
candidate is printed, losers included. Label macro-F1, not agreement with f_raw.

    KAI_WORK=transfer/sleepedf uv run --no-sync python scripts/context_head.py dataset=sleepedf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from kai.bench.config import load_config, work
from kai.bench.experiments import fold_dirs
from kai.certify import delta
from kai.cloud.heads import _softmax
from kai.contracts.schemas import PARTITIONS
from kai.contracts.windows import WindowSet
from kai.tasks.pipeline import Table

KS = (0, 1, 2, 4, 8, 16, 32)  # 16, 32 added after K = 8 won every fold (exploratory)


def proba(fold: Path, x: np.ndarray) -> np.ndarray:
    s = ort.InferenceSession((fold / "f_raw.onnx").read_bytes(), providers=["CPUExecutionProvider"])
    out = [
        s.run(None, {"x": (x[i : i + 2048] / np.float32(32768))[:, None, :]})[0]
        for i in range(0, len(x), 2048)
    ]
    return np.asarray(_softmax(np.concatenate(out).astype(np.float64)))


def context(p: np.ndarray, unit: np.ndarray, k: int, two_sided: bool) -> np.ndarray:
    """Rows in stream order; neighbours outside the unit are zeros (plus an indicator)."""
    cols = [p]
    for s in range(1, k + 1):
        for sh in (s, -s) if two_sided else (s,):
            q = np.roll(p, sh, axis=0)
            same = np.roll(unit, sh) == unit
            if sh > 0:
                same[:sh] = False
            else:
                same[sh:] = False
            cols += [q * same[:, None], same[:, None].astype(float)]
    return np.hstack(cols)


def fit(x: np.ndarray, y: np.ndarray) -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(x, y)


def main(argv: list[str]) -> None:
    cfg = load_config(argv)
    ws = WindowSet.load(work() / cfg.dataset.windows)
    folds = fold_dirs(cfg)  # current split and seed only, as every experiment
    rows = []
    for fold in folds:
        t = Table.load(fold / "table.npz")
        if not np.array_equal(ws.window_id, t.window_id):
            raise ValueError(f"{fold}: window ids differ")
        o = delta.order(t.bearing_id, t.window_id)
        unit, part, lab = t.bearing_id[o], t.partition[o], t.label[o]
        p = proba(fold, ws.x[o])
        f_raw = t.yhat[o, 0]
        if (p.argmax(1) != f_raw).mean() > 1e-3:  # same input scaling as the pipeline (x / 32768)
            raise ValueError(f"{fold}: f_raw.onnx argmax disagrees with the stored f_raw decisions")
        pt, te = part == PARTITIONS.index("ptrain"), part == PARTITIONS.index("test")
        rec: dict[str, object] = {
            "fold": fold.name,
            "f_raw_test_macro_f1": float(f1_score(lab[te], f_raw[te], average="macro")),
        }
        for two in (False, True):
            name = "two_sided" if two else "causal"
            inner = {}
            for k in KS:
                x = context(p, unit, k, two)
                scores = []
                for a, b in GroupKFold(5).split(x[pt], lab[pt], unit[pt]):
                    m = fit(x[pt][a], lab[pt][a])
                    scores.append(f1_score(lab[pt][b], m.predict(x[pt][b]), average="macro"))
                inner[k] = float(np.mean(scores))
            best = max(inner, key=lambda k: inner[k])
            x = context(p, unit, best, two)
            m = fit(x[pt], lab[pt])
            yhat = m.predict(x[te])
            change = (yhat[1:] != yhat[:-1])[(unit[te][1:] == unit[te][:-1])].mean()
            rec[name] = {
                "inner_cv_macro_f1": inner,
                "k": best,
                "test_macro_f1": float(f1_score(lab[te], yhat, average="macro")),
                "test_change_rate": float(change),
            }
        rows.append(rec)
        print(json.dumps(rec), flush=True)
    out = work() / "experiments" / "context_head.json"
    out.write_text(json.dumps(rows, indent=1))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:])
