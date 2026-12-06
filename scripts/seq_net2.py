"""Exploratory: dual-view (raw + log-STFT) sequence model, optional SHHS pretraining, vs f_raw.

Extends scripts/seq_net.py (same folds, train-only fitting, grouped hold-out early stopping, test
scored once, causal forward GRU vs two-sided BiGRU). Changes, all fixed in SETTINGS before any run:
dual-view epoch encoder, SEQ_LEN 21, 2-layer GRU, N1-boosted class weights, optional pretraining on
SHHS (aggregate metrics only are written; no SHHS data or ids reach any output).

    KAI_WORK=transfer/sleepedf uv run --no-sync python scripts/seq_net2.py dataset=sleepedf \
        [pretrain=shhs] [n1_boost=1.5] [smoke=true] [out=<json>]
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from sklearn.metrics import cohen_kappa_score, f1_score
from torch import nn

from kai.bench.config import ROOT, load_config, work
from kai.bench.experiments import fold_dirs
from kai.certify import delta
from kai.contracts.schemas import PARTITIONS
from kai.contracts.windows import WindowSet
from kai.data import hmc, sleepedf
from kai.tasks import train as tr
from kai.tasks.models import RawNet
from kai.tasks.pipeline import Table

SEQ_LEN, WIDTH, HIDDEN, GRU_LAYERS, BATCH, LR = 21, 32, 128, 2, 8, 1e-3
N_FFT, HOP, BINS, STFT_WIDTH = 205, 102, (1, 61), 16  # 2 s Hann, ~50 % overlap, 0.5-30 Hz
MAX_EPOCHS, PATIENCE = 20, 4
PRE_EPOCHS, PRE_CHUNKS, PRE_VAL_UNITS = 5, 6000, 40
SETTINGS: dict[str, object] = {
    "seq_len": SEQ_LEN,
    "width": WIDTH,
    "hidden": HIDDEN,
    "gru_layers": GRU_LAYERS,
    "stft_n_fft": N_FFT,
    "stft_hop": HOP,
    "stft_bins": BINS,
    "stft_width": STFT_WIDTH,
    "batch": BATCH,
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "lr": LR,
    "n1_boost": 1.5,
    "pretrain_epochs": PRE_EPOCHS,
    "pretrain_chunks_per_epoch": PRE_CHUNKS,
    "pretrain_val_units": PRE_VAL_UNITS,
    "pretrain_lr": LR,
}
N1 = hmc.LABELS["N1"]


class StftBranch(nn.Module):
    """log(1 + |STFT|^2) over 0.5-30 Hz of one epoch -> small 2-D CNN -> vector."""

    def __init__(self, width: int, out: int) -> None:
        super().__init__()
        self.n_fft, self.hop, (self.lo, self.hi) = N_FFT, HOP, BINS
        self.register_buffer("win", torch.hann_window(self.n_fft))
        c = width
        self.cnn = nn.Sequential(
            nn.BatchNorm2d(1),
            nn.Conv2d(1, c, 3, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c, 2 * c, 3, padding=1),
            nn.BatchNorm2d(2 * c),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(2 * c, 4 * c, 3, padding=1),
            nn.BatchNorm2d(4 * c),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(4 * c, out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, N] -> [B, out]
        with torch.autocast(x.device.type, enabled=False):
            spec = torch.stft(
                x.float(), self.n_fft, self.hop, window=self.win, center=False, return_complex=True
            )
            s = torch.log1p(spec.abs().pow(2))[:, self.lo : self.hi]  # [B, F, T]
        return self.cnn(s[:, None])


class SeqNet2(nn.Module):
    def __init__(self, k: int, bidirectional: bool) -> None:
        super().__init__()
        enc = RawNet(k, WIDTH).net
        self.raw = nn.Sequential(*list(enc)[:-1])  # [B, 4 * WIDTH]
        self.stft = StftBranch(STFT_WIDTH, 4 * WIDTH)
        self.drop = nn.Dropout(0.3)
        self.gru = nn.GRU(
            8 * WIDTH,
            HIDDEN,
            num_layers=GRU_LAYERS,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=0.2,
        )
        self.out = nn.Linear(HIDDEN * (2 if bidirectional else 1), k)

    def embed(self, x: torch.Tensor) -> torch.Tensor:  # [B, N] in [-1, 1) -> [B, D]
        return torch.cat([self.raw(x[:, None, :]), self.stft(x)], dim=1)

    def head(self, e: torch.Tensor) -> torch.Tensor:  # [B, L, D] -> [B, L, k]
        return self.out(self.gru(self.drop(e))[0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, L, N] -> [B, L, k]
        b, s, n = x.shape
        return self.head(self.embed(x.reshape(b * s, n)).reshape(b, s, -1))


def chunk_starts(pos: np.ndarray, unit: np.ndarray, offset: int) -> np.ndarray:
    """Starts of non-overlapping SEQ_LEN chunks inside each unit (positions `pos`, stream order)."""
    out = [np.empty(0, np.int64)]
    for u in np.unique(unit[pos]):
        p = pos[unit[pos] == u]
        out.append(p[offset : len(p) - SEQ_LEN + 1 : SEQ_LEN])
    return np.concatenate(out)


def gather(x: np.ndarray, starts: np.ndarray, dev: torch.device) -> torch.Tensor:
    idx = starts[:, None] + np.arange(SEQ_LEN)
    return torch.from_numpy(x[idx]).to(dev).float() / 32768.0


@torch.no_grad()
def score(
    model: SeqNet2,
    x: np.ndarray,
    unit: np.ndarray,
    pos: np.ndarray,
    dev: torch.device,
    causal: bool,
) -> np.ndarray:
    """Decision for every window in `pos`: window t sits at offset L-1 (causal) or L//2 of a
    SEQ_LEN window of its unit, clamped at the unit's ends (as the many-to-many training saw)."""
    model.eval()
    pred = np.empty(len(pos), np.int64)
    for u in np.unique(unit[pos]):
        sel = np.flatnonzero(unit[pos] == u)
        p = pos[sel]
        emb = torch.cat(
            [
                model.embed(torch.from_numpy(x[p[i : i + 256]]).to(dev).float() / 32768.0)
                for i in range(0, len(p), 256)
            ]
        )
        n, s = len(p), min(SEQ_LEN, len(p))
        t = np.arange(n)
        start = np.clip(t - (s - 1 if causal else s // 2), 0, n - s)
        out = []
        for i in range(0, n, 1024):
            idx = torch.from_numpy(start[i : i + 1024, None] + np.arange(s)).to(dev)
            logits = model.head(emb[idx])
            off = torch.from_numpy(t[i : i + 1024] - start[i : i + 1024]).to(dev)
            out.append(logits[torch.arange(len(off), device=dev), off].argmax(-1).cpu().numpy())
        pred[sel] = np.concatenate(out)
    return pred


def weights(lab: np.ndarray, k: int, dev: torch.device, n1_boost: float) -> torch.Tensor:
    w = tr._class_weights(lab, k, dev)
    w[N1] *= n1_boost
    return w


def fit(
    x, lab, unit, tr_pos, k, causal, seed, dev, *, n1_boost, max_epochs, patience, lr,
    init=None, max_chunks=None, val_units=None, holdout_frac=0.15, tag="",
):  # fmt: skip
    rng = np.random.default_rng([seed, 41, int(causal)])
    torch.manual_seed(seed)
    val = tr.grouped_holdout(unit[tr_pos], rng, holdout_frac)
    fit_pos, val_pos = tr_pos[~val], tr_pos[val]
    if val_units is not None:  # cap early-stopping cost (pretraining only)
        keep = np.unique(unit[val_pos])[:val_units]
        val_pos = val_pos[np.isin(unit[val_pos], keep)]
    model = SeqNet2(k, bidirectional=not causal).to(dev)
    if init is not None:
        model.load_state_dict(init)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    w = weights(lab[fit_pos], k, dev, n1_boost)
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
    best, best_f1, history, stale = None, -1.0, [], 0
    for ep in range(max_epochs):
        model.train()
        starts = rng.permutation(chunk_starts(fit_pos, unit, int(rng.integers(SEQ_LEN))))
        if max_chunks is not None:
            starts = starts[:max_chunks]
        for b in range(0, len(starts), BATCH):
            s = starts[b : b + BATCH]
            yb = torch.from_numpy(lab[s[:, None] + np.arange(SEQ_LEN)]).to(dev)
            with torch.autocast(dev.type, torch.float16, enabled=dev.type == "cuda"):
                logits = model(gather(x, s, dev))
            loss = F.cross_entropy(logits.float().reshape(-1, k), yb.reshape(-1), weight=w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        vp = score(model, x, unit, val_pos, dev, causal)
        f1 = float(f1_score(lab[val_pos], vp, average="macro"))
        history.append(f1)
        name = "causal" if causal else "two_sided"
        print(f"  {tag}{name} epoch {ep} val macro-F1 {f1:.3f}", flush=True)
        if f1 > best_f1:
            best, best_f1, stale = copy.deepcopy(model.state_dict()), f1, 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best)
    return model, history


def notify(msg: str) -> None:
    if shutil.which("notify-send"):
        subprocess.run(["notify-send", "kai-seq2", msg], check=False)


def load_shhs(target: object, smoke: bool):
    """SHHS windows in stream order: (x int16, label, unit). Same 3072-sample grid and label map as
    the target are required, else raise (no resampling is then needed)."""
    if tuple(hmc.LABELS.items()) != tuple(sleepedf.LABELS.items()):
        raise ValueError("label maps of hmc/shhs and sleepedf differ")
    scfg = OmegaConf.load(ROOT / "configs" / "dataset" / "shhs.yaml")
    ws = WindowSet.load(ROOT / "transfer" / "shhs" / str(scfg.windows))
    if ws.x.shape[1] != target.x.shape[1] or abs(ws.sample_rate_hz - target.sample_rate_hz) > 0.5:  # type: ignore[attr-defined]
        raise ValueError(
            f"SHHS {ws.x.shape[1]} samples @ {ws.sample_rate_hz} Hz != target "
            f"{target.x.shape[1]} @ {target.sample_rate_hz}: add resample_poly"  # type: ignore[attr-defined]
        )
    o = delta.order(ws.bearing_id, ws.window_id)
    x, unit, lab = np.ascontiguousarray(ws.x[o]), ws.bearing_id[o], ws.label[o]
    if smoke:  # 6 units
        keep = np.flatnonzero(np.isin(unit, np.unique(unit)[:6]))
        x, unit, lab = x[keep], unit[keep], lab[keep]
    print(f"pretrain data: {len(np.unique(unit))} units, {len(x)} windows", flush=True)
    return x, lab, unit


def pretrain_all(ws, k, cfg, dev, kw, pretrain, smoke):
    """Pretrained state dicts per variant ({causal: sd}) plus aggregate info."""
    init: dict[bool, dict] = {}
    info: dict[str, object] = {"source": pretrain or None}
    if not pretrain:
        return init, info
    px, plab, punit = load_shhs(ws, smoke)
    for causal in (True, False):
        t0 = time.time()
        m, h = fit(
            px, plab, punit, np.arange(len(px)), k, causal, int(cfg.seed), dev, **kw,
            max_epochs=2 if smoke else PRE_EPOCHS, max_chunks=None if smoke else PRE_CHUNKS,
            val_units=PRE_VAL_UNITS, holdout_frac=0.03, tag="pretrain ",
        )  # fmt: skip
        name = "causal" if causal else "two_sided"
        init[causal] = {n: v.detach().cpu().clone() for n, v in m.state_dict().items()}
        info[f"{name}_val_macro_f1_by_epoch"] = h
        info[f"{name}_minutes"] = round((time.time() - t0) / 60, 1)
        del m
        torch.cuda.empty_cache()
    return init, info


def main(argv: list[str]) -> None:
    opts = dict(a.split("=", 1) for a in argv if a.split("=", 1)[0] in OPTS)
    smoke = opts.get("smoke", "false").lower() == "true"
    pretrain = opts.get("pretrain", "")
    SETTINGS["n1_boost"] = n1_boost = float(opts.get("n1_boost", "1.5"))
    cfg = load_config([a for a in argv if a.split("=", 1)[0] not in OPTS])
    if pretrain not in ("", "shhs"):
        raise ValueError(f"pretrain={pretrain!r}: only 'shhs'")
    if pretrain and str(cfg.dataset.id).startswith("shhs"):
        raise ValueError("pretrain=shhs with dataset=shhs would see calib/test units")
    max_epochs = 2 if smoke else MAX_EPOCHS
    dev = tr.resolve_device("auto")
    ws = WindowSet.load(work() / cfg.dataset.windows)
    o = delta.order(ws.bearing_id, ws.window_id)
    x = np.ascontiguousarray(ws.x[o])  # int16, stream order
    unit, lab = ws.bearing_id[o], ws.label[o]
    k = int(lab.max()) + 1
    kw = {"n1_boost": n1_boost, "patience": PATIENCE, "lr": LR}
    init, pre_info = pretrain_all(ws, k, cfg, dev, kw, pretrain, smoke)
    nparams = sum(p.numel() for p in SeqNet2(k, True).parameters())
    print(f"params (two-sided): {nparams / 1e6:.2f} M", flush=True)
    out = (
        work() / "experiments" / opts["out"]
        if "out" in opts
        else work() / "experiments" / ("seq_net2_smoke.json" if smoke else "seq_net2.json")
    )
    rows = []
    for fold in fold_dirs(cfg)[: 1 if smoke else None]:
        t0 = time.time()
        t = Table.load(fold / "table.npz")
        if not np.array_equal(ws.window_id, t.window_id):
            raise ValueError(f"{fold}: window ids differ")
        part, f_raw = t.partition[o], t.yhat[o, 0]
        tr_pos = np.flatnonzero(part == PARTITIONS.index("train"))
        te_pos = np.flatnonzero(part == PARTITIONS.index("test"))
        if np.intersect1d(unit[tr_pos], unit[te_pos]).size:
            raise ValueError(f"{fold}: train and test share units")
        if smoke:
            tr_pos = tr_pos[np.isin(unit[tr_pos], np.unique(unit[tr_pos])[:6])]
            te_pos = te_pos[np.isin(unit[te_pos], np.unique(unit[te_pos])[:2])]
        rec: dict[str, object] = {
            "fold": fold.name,
            "f_raw_test_macro_f1": float(f1_score(lab[te_pos], f_raw[te_pos], average="macro")),
            "f_raw_test_kappa": float(cohen_kappa_score(lab[te_pos], f_raw[te_pos])),
        }
        for causal in (True, False):
            model, hist = fit(
                x, lab, unit, tr_pos, k, causal, int(cfg.seed), dev, **kw,
                max_epochs=max_epochs, init=init.get(causal),
            )  # fmt: skip
            yhat = score(model, x, unit, te_pos, dev, causal)
            rec["causal" if causal else "two_sided"] = {
                "val_macro_f1_by_epoch": hist,
                "test_macro_f1": float(f1_score(lab[te_pos], yhat, average="macro")),
                "test_kappa": float(cohen_kappa_score(lab[te_pos], yhat)),
            }
            del model
            torch.cuda.empty_cache()
        rec["minutes"] = round((time.time() - t0) / 60, 1)
        rows.append(rec)
        print(json.dumps(rec), flush=True)
        notify(
            f"{fold.name}: f_raw {rec['f_raw_test_macro_f1']:.3f}, "
            f"causal {rec['causal']['test_macro_f1']:.3f}, "  # type: ignore[index]
            f"two-sided {rec['two_sided']['test_macro_f1']:.3f}"  # type: ignore[index]
        )
        out.write_text(
            json.dumps(
                {
                    "settings": SETTINGS,
                    "pretrain": pre_info,
                    "params": nparams,
                    "smoke": smoke,
                    "folds": rows,
                },
                indent=1,
            )
        )
    notify("ALL DONE")


OPTS = {"smoke", "pretrain", "n1_boost", "out"}

if __name__ == "__main__":
    main(sys.argv[1:])
