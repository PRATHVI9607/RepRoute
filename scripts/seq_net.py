"""Exploratory: an end-to-end sequence model on the raw signal vs f_raw (label macro-F1).

Per fold of the current split: a CNN epoch encoder (RawNet, wider) and a GRU over sequences of
L windows of one unit in window order, trained end to end on `train` units only, early stopping
on a grouped hold-out of `train` units. Two variants: forward GRU (causal, deployable live: the
decision for window t uses windows ≤ t) and bidirectional GRU (two-sided, offline scoring).
Test is scored once per fold. All settings below were fixed before the first run.

    KAI_WORK=transfer/sleepedf uv run --no-sync python scripts/seq_net.py dataset=sleepedf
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
from sklearn.metrics import cohen_kappa_score, f1_score
from torch import nn

from kai.bench.config import load_config, work
from kai.bench.experiments import fold_dirs
from kai.certify import delta
from kai.contracts.schemas import PARTITIONS
from kai.contracts.windows import WindowSet
from kai.tasks import train as tr
from kai.tasks.models import RawNet
from kai.tasks.pipeline import Table

SEQ_LEN, WIDTH, HIDDEN, BATCH, MAX_EPOCHS, PATIENCE, LR = 20, 32, 128, 8, 20, 4, 1e-3
SETTINGS = {
    "seq_len": SEQ_LEN,
    "width": WIDTH,
    "hidden": HIDDEN,
    "batch": BATCH,
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "lr": LR,
}


class SeqNet(nn.Module):
    def __init__(self, k: int, bidirectional: bool) -> None:
        super().__init__()
        enc = RawNet(k, WIDTH).net
        self.encoder = nn.Sequential(*list(enc)[:-1])  # drop the classifier: [B, 4 * WIDTH]
        self.drop = nn.Dropout(0.3)
        self.gru = nn.GRU(4 * WIDTH, HIDDEN, batch_first=True, bidirectional=bidirectional)
        self.out = nn.Linear(HIDDEN * (2 if bidirectional else 1), k)

    def embed(self, x: torch.Tensor) -> torch.Tensor:  # [B, N] in [-1, 1) -> [B, D]
        return self.encoder(x[:, None, :])

    def head(self, e: torch.Tensor) -> torch.Tensor:  # [B, L, D] -> [B, L, k]
        return self.out(self.gru(self.drop(e))[0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, L, N] -> [B, L, k]
        b, s, n = x.shape
        return self.head(self.embed(x.reshape(b * s, n)).reshape(b, s, -1))


def chunk_starts(pos: np.ndarray, unit: np.ndarray, offset: int) -> np.ndarray:
    """Starts of non-overlapping SEQ_LEN chunks inside each unit (positions `pos`, stream order)."""
    out = []
    for u in np.unique(unit[pos]):
        p = pos[unit[pos] == u]
        out.append(p[offset : len(p) - SEQ_LEN + 1 : SEQ_LEN])
    return np.concatenate(out)


def gather(x: np.ndarray, starts: np.ndarray, dev: torch.device) -> torch.Tensor:
    idx = starts[:, None] + np.arange(SEQ_LEN)
    return torch.from_numpy(x[idx]).to(dev).float() / 32768.0


@torch.no_grad()
def score(
    model: SeqNet, x: np.ndarray, unit: np.ndarray, pos: np.ndarray, dev: torch.device, causal: bool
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
                model.embed(torch.from_numpy(x[p[i : i + 512]]).to(dev).float() / 32768.0)
                for i in range(0, len(p), 512)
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


def fit(x, lab, unit, tr_pos, k, causal, seed, dev):
    rng = np.random.default_rng([seed, 41, int(causal)])
    torch.manual_seed(seed)
    val = tr.grouped_holdout(unit[tr_pos], rng)
    fit_pos, val_pos = tr_pos[~val], tr_pos[val]
    model = SeqNet(k, bidirectional=not causal).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    w = tr._class_weights(lab[fit_pos], k, dev)
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
    best, best_f1, history, stale = None, -1.0, [], 0
    for ep in range(MAX_EPOCHS):
        model.train()
        starts = rng.permutation(chunk_starts(fit_pos, unit, int(rng.integers(SEQ_LEN))))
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
        print(f"  {name} epoch {ep} val macro-F1 {f1:.3f}", flush=True)
        if f1 > best_f1:
            best, best_f1, stale = copy.deepcopy(model.state_dict()), f1, 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best)
    return model, history


def notify(msg: str) -> None:
    if shutil.which("notify-send"):
        subprocess.run(["notify-send", "kai-seq", msg], check=False)


def main(argv: list[str]) -> None:
    cfg = load_config(argv)
    dev = tr.resolve_device("auto")
    ws = WindowSet.load(work() / cfg.dataset.windows)
    o = delta.order(ws.bearing_id, ws.window_id)
    x = np.ascontiguousarray(ws.x[o])  # int16, stream order
    unit, lab = ws.bearing_id[o], ws.label[o]
    k = int(lab.max()) + 1
    rows = []
    for fold in fold_dirs(cfg):
        t0 = time.time()
        t = Table.load(fold / "table.npz")
        if not np.array_equal(ws.window_id, t.window_id):
            raise ValueError(f"{fold}: window ids differ")
        part, f_raw = t.partition[o], t.yhat[o, 0]
        tr_pos = np.flatnonzero(part == PARTITIONS.index("train"))
        te_pos = np.flatnonzero(part == PARTITIONS.index("test"))
        if np.intersect1d(unit[tr_pos], unit[te_pos]).size:
            raise ValueError(f"{fold}: train and test share units")
        rec: dict[str, object] = {
            "fold": fold.name,
            "f_raw_test_macro_f1": float(f1_score(lab[te_pos], f_raw[te_pos], average="macro")),
            "f_raw_test_kappa": float(cohen_kappa_score(lab[te_pos], f_raw[te_pos])),
        }
        for causal in (True, False):
            model, hist = fit(x, lab, unit, tr_pos, k, causal, int(cfg.seed), dev)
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
            f"two-sided {rec['two_sided']['test_macro_f1']:.3f}"
        )  # type: ignore[index]
        out = work() / "experiments" / "seq_net.json"
        out.write_text(json.dumps({"settings": SETTINGS, "folds": rows}, indent=1))
    notify("ALL DONE")


if __name__ == "__main__":
    main(sys.argv[1:])
