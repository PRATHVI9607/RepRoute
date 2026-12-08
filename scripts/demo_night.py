"""Night-replay data for the frontend (exploratory): one held-out Sleep-EDF participant.

Expert hypnogram, f_raw, and the neighbour-window context head (two-sided and causal) for the
first test participant of fold s0_r0f0, plus the bytes sent per window by kai_cdc when the stored
live-runtime trace (experiments/demo/kai_cdc.jsonl, scripts/demo.py) is for the same night.
f_raw comes from the fold's stored ONNX; the head is `scripts/context_head.py`'s, fitted on `ptrain`
only with the K stored in `experiments/context_head.json` (no class offsets). The participant id is
not written. Sleep-EDF only: nothing here may ever be built from NSRR/SHHS data.

    KAI_WORK=transfer/sleepedf uv run --no-sync python scripts/demo_night.py
"""

from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np
from sklearn.metrics import f1_score

from kai.bench.config import ROOT, load_config, work
from kai.bench.experiments import fold_dirs
from kai.certify import delta
from kai.contracts.schemas import PARTITIONS
from kai.contracts.windows import WindowSet
from kai.tasks.pipeline import Table

FOLD = "s0_r0f0"
OUT = ROOT / "experiments" / "demo" / "night-sleepedf.json"
TRACE = ROOT / "experiments" / "demo" / "kai_cdc.jsonl"


def _context_head():
    path = ROOT / "scripts" / "context_head.py"
    spec = importlib.util.spec_from_file_location("context_head", path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def trace_bytes(trace: list[dict], label: np.ndarray) -> list[int] | None:
    """Wire bytes per window of a stored trace, only if it is demonstrably the same night.

    Same night means same length and same label sequence; otherwise None (the UI omits the strip).
    """
    if len(trace) != len(label) or [w["label"] for w in trace] != label.tolist():
        return None
    return [int(w["wire_bytes"]) for w in trace]


def macro(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(f1_score(y, yhat, average="macro"))


def main() -> None:
    ch = _context_head()
    cfg = load_config(["dataset=sleepedf"])
    fold = next(f for f in fold_dirs(cfg) if f.name == FOLD)
    stored_rows = json.loads((work() / "experiments" / "context_head.json").read_text())
    ks = {r["fold"]: r for r in stored_rows}[FOLD]
    t = Table.load(fold / "table.npz")
    ws = WindowSet.load(work() / cfg.dataset.windows)
    o = delta.order(t.bearing_id, t.window_id)
    unit, part, lab = t.bearing_id[o], t.partition[o], t.label[o]
    te, pt = part == PARTITIONS.index("test"), part == PARTITIONS.index("ptrain")
    night_unit = unit[te][0]  # first test participant, in window order
    night = unit == night_unit
    keep = pt | night  # whole units only, so neighbours stay contiguous
    x, u, y, p_part = ws.x[o][keep], unit[keep], lab[keep], pt[keep]
    p = ch.proba(fold, x)
    is_night = u == night_unit
    f_raw = p.argmax(1)
    out_heads = {}
    for name, two in (("causal", False), ("two_sided", True)):
        k = int(ks[name]["k"])
        feats = ch.context(p, u, k, two)
        m = ch.fit(feats[p_part], y[p_part])
        out_heads[name] = (k, m.predict(feats[is_night]))
    y_n, raw_n = y[is_night], f_raw[is_night]
    lines = TRACE.read_text().splitlines() if TRACE.is_file() else []
    trace = [json.loads(line) for line in lines if line.strip()]
    wire = trace_bytes(trace, y_n)
    stored = {
        "f_raw": ks["f_raw_test_macro_f1"],
        "causal": ks["causal"]["test_macro_f1"],
        "two_sided": ks["two_sided"]["test_macro_f1"],
    }
    none_note = "No stored decision trace for this night: bytes per window omitted."
    doc = {
        "dataset": "Sleep-EDF",
        "participant": "participant A",
        "fold": FOLD,
        "n_windows": len(y_n),
        "period_s": float(ws.x.shape[1] / ws.sample_rate_hz),
        "stages": ["W", "N1", "N2", "N3", "REM"],
        "label": y_n.tolist(),
        "f_raw": raw_n.tolist(),
        "causal": out_heads["causal"][1].tolist(),
        "two_sided": out_heads["two_sided"][1].tolist(),
        "k": {"causal": out_heads["causal"][0], "two_sided": out_heads["two_sided"][0]},
        "night_macro_f1": {
            "f_raw": macro(y_n, raw_n),
            "causal": macro(y_n, out_heads["causal"][1]),
            "two_sided": macro(y_n, out_heads["two_sided"][1]),
        },
        "fold_macro_f1": stored,
        "bytes_policy": "kai_cdc" if wire else None,
        "wire_bytes": wire,
        "wire_bytes_total": sum(wire) if wire else None,
        "bytes_note": None if wire else none_note,
        "note": (
            "Exploratory. Head fitted on ptrain only, class offsets not used. "
            "One night, so it illustrates and does not certify."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, separators=(",", ":")))
    print(OUT, doc["night_macro_f1"], doc["bytes_policy"])


if __name__ == "__main__":
    sys.exit(main())
