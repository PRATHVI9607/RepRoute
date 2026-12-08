"""Exploratory: does a pretrained EEG foundation model beat f_raw on Sleep-EDF label macro-F1?

Added after the f_raw and context-head results were seen: exploratory, never a pre-registered
verdict. Label macro-F1 and Cohen's kappa against the hypnogram, not agreement with f_raw.

Model: CBraMod (Wang et al., ICLR 2025, arXiv:2412.07236; github.com/wjq-learning/CBraMod, code MIT;
weights https://huggingface.co/weighting666/CBraMod, Apache-2.0), pretrained on TUEG, 200 Hz, 1-s
patches, any channel count. The modules below are a compact re-write of their models/cbramod.py and
models/criss_cross_transformer.py, keeping parameter names so the checkpoint loads unchanged.
Weights are NOT in the repo: ~/.cache/kai/models/CBraMod.pth, from
https://huggingface.co/weighting666/CBraMod/resolve/main/pretrained_weights.pth

Input spec (their ISRUC sleep-staging pipeline): 30-s epoch = [channels, 30 patches, 200 samples]
at 200 Hz, microvolts / 100. Ours: Fpz-Cz, 3072 samples at 102.4 Hz (int16, +-250 uV full scale)
-> uV -> resample_poly 125/64 -> 6000 samples at 200 Hz -> / 100 -> [1, 30, 200]. The encoder is
frozen; the embedding is the mean over the 30 patch tokens of the last layer (200-d), dropout off.

Per fold: StandardScaler + LogisticRegression on `train` only, C by GroupKFold over train units
(never ptrain, calib or test); test scored once. Its class probabilities on ptrain/test (honest:
trained on train) feed context_head.py's context head (causal and two-sided), K and class offsets
chosen on ptrain units only. Every candidate (all C, all K) is recorded.

    KAI_WORK=transfer/sleepedf uv run --no-sync python scripts/eeg_fm.py dataset=sleepedf \
        [smoke=true] [out=<json>]
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from kai.bench.config import load_config, work
from kai.bench.experiments import fold_dirs
from kai.certify import delta
from kai.contracts.schemas import PARTITIONS
from kai.contracts.windows import WindowSet
from kai.data.sleepedf import FULL_SCALE_UV
from kai.tasks import train as tr
from kai.tasks.pipeline import Table

WEIGHTS = Path.home() / ".cache" / "kai" / "models" / "CBraMod.pth"
FS_OUT, UP, DOWN, PATCH, N_PATCH, SCALE_UV = 200, 125, 64, 200, 30, 100.0
D, FF, HEADS, LAYERS = 200, 800, 8, 12
# fixed before the full run; 1e-6, 1e-5 added after the smoke run chose the 1e-4 edge
CS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
BATCH = 64
SETTINGS = {
    "weights": WEIGHTS.name, "fs_out": FS_OUT, "scale_uv": SCALE_UV, "cs": CS,
    "embedding": "mean over 30 patch tokens, last layer",
}  # fmt: skip
OPTS = {"smoke", "out"}


class Layer(nn.Module):
    """Pre-norm layer, criss-cross attention: half the channels attend across EEG channels, half
    across time patches."""

    def __init__(self) -> None:
        super().__init__()
        self.self_attn_s = nn.MultiheadAttention(D // 2, HEADS // 2, batch_first=True)
        self.self_attn_t = nn.MultiheadAttention(D // 2, HEADS // 2, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(D, FF), nn.Linear(FF, D)
        self.norm1, self.norm2 = nn.LayerNorm(D), nn.LayerNorm(D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x [B, C, P, D]
        b, c, p, _ = x.shape
        h = self.norm1(x)
        xs = h[..., : D // 2].transpose(1, 2).reshape(b * p, c, D // 2)
        xt = h[..., D // 2 :].reshape(b * c, p, D // 2)
        xs = self.self_attn_s(xs, xs, xs, need_weights=False)[0]
        xt = self.self_attn_t(xt, xt, xt, need_weights=False)[0]
        xs = xs.reshape(b, p, c, D // 2).transpose(1, 2)
        x = x + torch.cat((xs, xt.reshape(b, c, p, D // 2)), dim=3)
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(Layer() for _ in range(LAYERS))


class Patch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.positional_encoding = nn.Sequential(nn.Conv2d(D, D, (19, 7), (1, 1), (9, 3), groups=D))
        self.mask_encoding = nn.Parameter(torch.zeros(PATCH), requires_grad=False)  # unused
        g = lambda: (nn.GroupNorm(5, 25), nn.GELU())  # noqa: E731
        self.proj_in = nn.Sequential(
            nn.Conv2d(1, 25, (1, 49), (1, 25), (0, 24)), *g(),
            nn.Conv2d(25, 25, (1, 3), (1, 1), (0, 1)), *g(),
            nn.Conv2d(25, 25, (1, 3), (1, 1), (0, 1)), *g(),
        )  # fmt: skip
        self.spectral_proj = nn.Sequential(nn.Linear(PATCH // 2 + 1, D))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, C, P, 200]
        b, c, p, s = x.shape
        z = self.proj_in(x.reshape(b, 1, c * p, s))
        z = z.permute(0, 2, 1, 3).reshape(b, c, p, D)
        spec = torch.fft.rfft(x.reshape(b * c * p, s), dim=-1, norm="forward").abs()
        z = z + self.spectral_proj(spec.reshape(b, c, p, -1))
        return z + self.positional_encoding(z.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class CBraMod(nn.Module):
    """CBraMod backbone; `proj_out` (a linear layer in the checkpoint) is dropped: embeddings are
    the encoder output."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_embedding, self.encoder = Patch(), Encoder()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.patch_embedding(x)
        for layer in self.encoder.layers:
            z = layer(z)
        return z


def load_encoder() -> CBraMod:
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"{WEIGHTS}: download it first (see module docstring)")
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.startswith("proj_out.")}
    net = CBraMod()
    net.load_state_dict(sd, strict=True)
    return net.eval()


def prep(x_int16: np.ndarray) -> torch.Tensor:
    """int16 [n, 3072] at 102.4 Hz -> [n, 1, 30, 200] at 200 Hz, uV / 100."""
    uv = x_int16.astype(np.float32) * np.float32(FULL_SCALE_UV / np.iinfo(np.int16).max)
    z = resample_poly(uv, UP, DOWN, axis=1).astype(np.float32) / np.float32(SCALE_UV)
    if z.shape[1] != PATCH * N_PATCH:
        raise ValueError(f"{z.shape[1]} samples after resampling, need {PATCH * N_PATCH}")
    return torch.from_numpy(np.ascontiguousarray(z)).reshape(len(z), 1, N_PATCH, PATCH)


@torch.no_grad()
def encode(net: CBraMod, x: np.ndarray, dev: torch.device) -> np.ndarray:
    net.to(dev)
    out = [
        net(prep(x[i : i + BATCH]).to(dev)).mean((1, 2)).cpu().numpy()
        for i in range(0, len(x), BATCH)
    ]
    return np.concatenate(out)


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    return float(f1_score(y, p, average="macro"))


def lr(c: float) -> object:
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
    )


def import_context_head() -> object:
    path = Path(__file__).with_name("context_head.py")
    spec = importlib.util.spec_from_file_location("context_head", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_plan(cfg, ws: WindowSet, smoke: bool) -> list:
    P = {n: PARTITIONS.index(n) for n in ("train", "ptrain", "test")}
    plan = []
    for fold in fold_dirs(cfg)[: 1 if smoke else None]:
        t = Table.load(fold / "table.npz")
        if not np.array_equal(ws.window_id, t.window_id):
            raise ValueError(f"{fold}: window ids differ")
        pos = {n: np.flatnonzero(t.partition == p) for n, p in P.items()}
        if np.intersect1d(t.bearing_id[pos["train"]], t.bearing_id[pos["test"]]).size:
            raise ValueError(f"{fold}: train and test share units")
        if smoke:  # a contiguous mid-night chunk of a few units, so context stays meaningful
            n_units = {"train": 6, "ptrain": 3, "test": 3}
            for n, v in pos.items():
                keep = []
                for u in np.unique(t.bearing_id[v])[: n_units[n]]:
                    r = v[t.bearing_id[v] == u]
                    keep.append(r[100:260])
                pos[n] = np.concatenate(keep)
        plan.append((fold, t, pos))
    return plan


def context_part(ch, m, e, y, unit, wid, pt, te, k_cls) -> dict[str, object]:
    """Context head on the probabilities of the train-only LR, in stream order within unit."""
    rows = np.concatenate([pt, te])
    o = rows[delta.order(unit[rows], wid[rows])]
    p = np.exp(ch.full_logp(m.steps[-1][1], m.steps[0][1].transform(e[o]), k_cls))
    u, lab = unit[o], y[o]
    is_pt, is_te = np.isin(o, pt), np.isin(o, te)
    n_in = min(5, len(np.unique(u[is_pt])))
    if n_in < 2:
        raise ValueError("ptrain has fewer than 2 units")
    rec: dict[str, object] = {"ctx_inner_folds": n_in}
    for two in (False, True):
        inner_k = {}
        for k in ch.KS:
            x = ch.context(p, u, k, two)
            s = [
                macro_f1(lab[is_pt][b], ch.fit(x[is_pt][a], lab[is_pt][a]).predict(x[is_pt][b]))
                for a, b in GroupKFold(n_in).split(x[is_pt], lab[is_pt], u[is_pt])
            ]
            inner_k[k] = float(np.mean(s))
        best_k = max(inner_k, key=lambda k: inner_k[k])
        x = ch.context(p, u, best_k, two)
        oof = np.zeros((int(is_pt.sum()), k_cls))
        for a, b in GroupKFold(n_in).split(x[is_pt], lab[is_pt], u[is_pt]):
            oof[b] = ch.full_logp(ch.fit(x[is_pt][a], lab[is_pt][a]), x[is_pt][b], k_cls)
        off = ch.tune_offsets(oof, lab[is_pt])
        cm = ch.fit(x[is_pt], lab[is_pt])
        yh = cm.predict(x[is_te])
        yh_off = (ch.full_logp(cm, x[is_te], k_cls) + off).argmax(1)
        rec["two_sided" if two else "causal"] = {
            "inner_cv_macro_f1": inner_k,
            "k": best_k,
            "test_macro_f1": macro_f1(lab[is_te], yh),
            "test_kappa": float(cohen_kappa_score(lab[is_te], yh)),
            "offsets": off.tolist(),
            "test_macro_f1_offsets": macro_f1(lab[is_te], yh_off),
        }
    return rec


def main(argv: list[str]) -> None:
    opts = dict(a.split("=", 1) for a in argv if a.split("=", 1)[0] in OPTS)
    smoke = opts.get("smoke", "false").lower() == "true"
    cfg = load_config([a for a in argv if a.split("=", 1)[0] not in OPTS])
    if not str(cfg.dataset.id).startswith("sleepedf"):
        raise ValueError("eeg_fm.py is for dataset=sleepedf only (SHHS data must not be used here)")
    ws = WindowSet.load(work() / cfg.dataset.windows)
    if abs(float(ws.sample_rate_hz) - 102.4) > 1e-6 or ws.x.shape[1] != 3072:
        raise ValueError(
            f"need 3072 samples at 102.4 Hz, got {ws.x.shape[1]} at {ws.sample_rate_hz}"
        )
    ch = import_context_head()
    dev = tr.resolve_device("auto")
    k_cls = int(ws.label.max()) + 1

    plan = make_plan(cfg, ws, smoke)
    need = np.unique(np.concatenate([v for _, _, pos in plan for v in pos.values()]))
    row = np.full(len(ws.x), -1, np.int64)
    row[need] = np.arange(len(need))  # window -> row of the cache below

    net = load_encoder()
    t0 = time.time()
    e = encode(net, ws.x[need], dev)
    print(f"encoded {len(need)} epochs in {time.time() - t0:.0f} s on {dev}", flush=True)
    y_all, unit_all = ws.label[need], ws.bearing_id[need]

    out = work() / "experiments" / opts.get("out", "eeg_fm_smoke.json" if smoke else "eeg_fm.json")
    rows = []
    for fold, t, pos in plan:
        t0 = time.time()
        r = {n: row[v] for n, v in pos.items()}
        tr_, pt, te = r["train"], r["ptrain"], r["test"]
        y, unit = y_all, unit_all
        n_inner = min(5, len(np.unique(unit[tr_])))
        if n_inner < 2:
            raise ValueError(f"{fold}: train has fewer than 2 units")
        inner = {}
        for c in CS:
            s = [
                macro_f1(y[tr_][b], lr(c).fit(e[tr_][a], y[tr_][a]).predict(e[tr_][b]))
                for a, b in GroupKFold(n_inner).split(e[tr_], y[tr_], unit[tr_])
            ]
            inner[str(c)] = float(np.mean(s))
            print(f"    C={c:g} inner macro-F1 {inner[str(c)]:.3f}", flush=True)
        best_c = max(CS, key=lambda c: inner[str(c)])
        m = lr(best_c).fit(e[tr_], y[tr_])
        pred = m.predict(e[te])
        rec: dict[str, object] = {
            "fold": fold.name,
            "f_raw_test_macro_f1": macro_f1(t.label[pos["test"]], t.yhat[pos["test"], 0]),
            "f_raw_test_kappa": float(
                cohen_kappa_score(t.label[pos["test"]], t.yhat[pos["test"], 0])
            ),
            "n_train": len(tr_), "n_ptrain": len(pt), "n_test": len(te), "inner_folds": n_inner,
            "inner_cv_macro_f1": inner, "c": best_c,
            "test_macro_f1": macro_f1(y[te], pred),
            "test_kappa": float(cohen_kappa_score(y[te], pred)),
        }  # fmt: skip

        rec.update(context_part(ch, m, e, y, unit, ws.window_id[need], pt, te, k_cls))
        rec["minutes"] = round((time.time() - t0) / 60, 1)
        rows.append(rec)
        print(json.dumps(rec), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"settings": SETTINGS, "smoke": smoke, "folds": rows}, indent=1))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:])
