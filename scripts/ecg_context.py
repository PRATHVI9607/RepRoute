"""Exploratory: does a neighbour-window context head on frozen ECGFounder raise Icentia label
macro-F1 above ECGFounder alone? (added after the ecg_fm.py results were seen)

Per fold: frozen ECGFounder embeddings (ecg_fm.py), StandardScaler + LogisticRegression fit on
`train` only (C by GroupKFold over train units), its class probabilities on `ptrain` and `test`
(honest: the model never saw them). Then the context head exactly as context_head.py: K by inner
GroupKFold over `ptrain` units only, causal and two-sided, with and without ptrain-tuned class
offsets. Test is scored once per fold. Label macro-F1; f_raw's test macro-F1 is for reference.
PTB-XL has one window per patient, so context is meaningless there.

    KAI_WORK=transfer/icentia uv run --no-sync python scripts/ecg_context.py dataset=icentia \
        [smoke=true] [out=<json>]
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from kai.bench.config import load_config, work
from kai.certify import delta
from kai.tasks import train as tr

HERE = Path(__file__).parent


def _load(name: str):  # scripts/ is not a package
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fm, ch = _load("ecg_fm"), _load("context_head")
OPTS = {"smoke", "out"}


def mf1(y: np.ndarray, p: np.ndarray) -> float:
    return float(f1_score(y, p, average="macro"))


def pick_c(e: np.ndarray, y: np.ndarray, unit: np.ndarray) -> tuple[int, dict[str, float], float]:
    """C by GroupKFold over train units only; every candidate is returned."""
    n = min(5, len(np.unique(unit)))
    inner = {}
    for c in fm.CS:
        s = [
            mf1(y[b], fm.lr(c).fit(e[a], y[a]).predict(e[b]))
            for a, b in GroupKFold(n).split(e, y, unit)
        ]
        inner[str(c)] = float(np.mean(s))
    return n, inner, max(fm.CS, key=lambda c: inner[str(c)])


def head(p: dict, unit: dict, y: dict, two: bool, n_inner: int, k_cls: int) -> dict:
    """Context head as context_head.py: K by inner CV on ptrain only, one test score."""
    yp = y["ptrain"]
    inner = {}
    for k in ch.KS:
        x = ch.context(p["ptrain"], unit["ptrain"], k, two)
        s = [
            mf1(yp[b], ch.fit(x[a], yp[a]).predict(x[b]))
            for a, b in GroupKFold(n_inner).split(x, yp, unit["ptrain"])
        ]
        inner[k] = float(np.mean(s))
    best = max(inner, key=lambda k: inner[k])
    xp = ch.context(p["ptrain"], unit["ptrain"], best, two)
    xt = ch.context(p["test"], unit["test"], best, two)
    oof = np.zeros((len(yp), k_cls))
    for a, b in GroupKFold(n_inner).split(xp, yp, unit["ptrain"]):
        oof[b] = ch.full_logp(ch.fit(xp[a], yp[a]), xp[b], k_cls)
    off = ch.tune_offsets(oof, yp)
    m = ch.fit(xp, yp)
    return {
        "inner_cv_macro_f1": inner,
        "k": best,
        "test_macro_f1": mf1(y["test"], m.predict(xt)),
        "offsets": off.tolist(),
        "test_macro_f1_offsets": mf1(y["test"], (ch.full_logp(m, xt, k_cls) + off).argmax(1)),
    }


def main(argv: list[str]) -> None:
    opts = dict(a.split("=", 1) for a in argv if a.split("=", 1)[0] in OPTS)
    smoke = opts.get("smoke", "false").lower() == "true"
    cfg = load_config([a for a in argv if a.split("=", 1)[0] not in OPTS])
    if not str(cfg.dataset.id).startswith("icentia"):
        raise ValueError("ecg_context.py needs dataset=icentia: PTB-XL has one window per patient")
    ws = fm.WindowSet.load(work() / cfg.dataset.windows)
    dev = tr.resolve_device("auto")
    k_cls = int(ws.label.max()) + 1
    plan = fm.make_plan(cfg, ws, smoke)
    need = np.unique(np.concatenate([v for _, _, pos in plan for v in pos.values()]))
    row = np.full(len(ws.x), -1, np.int64)
    row[need] = np.arange(len(need))
    t0 = time.time()
    _, e = fm.encode(fm.load_encoder(), ws.x, need, dev, float(ws.sample_rate_hz))
    print(f"encoded {len(need)} records in {time.time() - t0:.0f} s on {dev}", flush=True)

    def logp(m, x: np.ndarray) -> np.ndarray:
        return ch.full_logp(m, x, k_cls)

    rows = []
    for fold, t, pos in plan:
        t0 = time.time()
        # window order within unit as context_head.py; partitions hold disjoint units
        for n, v in pos.items():
            pos[n] = v[delta.order(ws.bearing_id[v], ws.window_id[v])]
        y = {n: ws.label[v] for n, v in pos.items()}
        unit = {n: ws.bearing_id[v] for n, v in pos.items()}
        emb = {n: e[row[v]] for n, v in pos.items()}
        rec: dict[str, object] = {
            "fold": fold.name,
            "smoke": smoke,
            "f_raw_test_macro_f1": mf1(t.label[pos["test"]], t.yhat[pos["test"], 0]),
            **{f"n_{n}": len(v) for n, v in pos.items()},
        }
        n_tr, inner_c, c_best = pick_c(emb["train"], y["train"], unit["train"])
        m0 = fm.lr(c_best).fit(emb["train"], y["train"])
        lp = {n: logp(m0, emb[n]) for n in ("ptrain", "test")}
        p = {n: np.exp(v) for n, v in lp.items()}
        off0 = ch.tune_offsets(lp["ptrain"], y["ptrain"])
        rec.update(
            inner_folds_c=n_tr, inner_cv_c_macro_f1=inner_c, c=c_best,
            encoder_test_macro_f1=mf1(y["test"], lp["test"].argmax(1)),
            encoder_offsets_test_macro_f1=mf1(y["test"], (lp["test"] + off0).argmax(1)),
        )  # fmt: skip
        n_inner = min(5, len(np.unique(unit["ptrain"])))
        if n_inner < 2:
            raise ValueError(f"{fold.name}: ptrain has fewer than 2 units, no inner CV possible")
        rec["inner_folds"] = n_inner
        for two in (False, True):
            rec["two_sided" if two else "causal"] = head(p, unit, y, two, n_inner, k_cls)
        rec["minutes"] = round((time.time() - t0) / 60, 1)
        rows.append(rec)
        print(json.dumps(rec), flush=True)
    out = work() / "experiments" / opts.get("out", "ecg_context.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"smoke": smoke, "cs": fm.CS, "ks": ch.KS, "folds": rows}, indent=1))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:])
