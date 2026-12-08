"""Exploratory: does a pretrained 1-lead ECG foundation model beat f_raw on PTB-XL label macro-F1?

Added after the f_raw results were seen: exploratory, never a pre-registered verdict. Label macro-F1
against the diagnostic label, not agreement with f_raw. f_raw's test macro-F1 is recorded per fold
for comparison (its stored decisions in table.npz).

Model: ECGFounder 1-lead checkpoint (Li et al. 2024, arXiv:2410.04133; PKUDigitalHealth/ECGFounder,
code and weights MIT-licensed, (c) 2025 PKUDigitalHealth). The Net1D below is a compact re-write of
their net1d.py (Shenda Hong, MIT), keeping parameter names so the checkpoint loads unchanged.
Weights are NOT in the repo: ~/.cache/kai/models/ECGFounder_1lead.pth, from
https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/1_lead_ECGFounder.pth

Input spec (their config.json and dataset.py): 500 Hz, 10 s = 5000 samples, per-record z-score.
Ours: 500 Hz lead II, first 4096 samples -> int16 counts / 1000 (PTB-XL gain, mV; the z-score makes
the gain irrelevant) -> z-score per record -> zero-padded (= the mean) to 5000. No resampling.
Blocks use BatchNorm in eval mode (the checkpoint holds running statistics).

The encoder is frozen and run once over all needed records; the input of its last block is cached.
  variant=a  embedding (mean over time of the last block) -> StandardScaler + LogisticRegression,
             C by GroupKFold over units on train + ptrain only (never calib or test).
  variant=b  fine-tune last block + fresh 3-class head on cached features, early stopping on a
             unit-grouped hold-out of `train` only, fixed epoch budget.
Test is scored once per fold. Every candidate (all C values, all epochs) is recorded.

    KAI_WORK=transfer/ptbxl uv run --no-sync python scripts/ecg_fm.py dataset=ptbxl \
        [variant=a|b] [smoke=true] [out=<json>]
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from kai.bench.config import load_config, work
from kai.bench.experiments import fold_dirs
from kai.contracts.schemas import PARTITIONS
from kai.contracts.windows import WindowSet
from kai.tasks import train as tr
from kai.tasks.pipeline import Table

WEIGHTS = Path.home() / ".cache" / "kai" / "models" / "ECGFounder_1lead.pth"
IN_LEN, GAIN_ADC_PER_MV = 5000, 1000.0  # Icentia gain differs; the z-score removes it
FILTERS = (64, 160, 160, 400, 400, 1024, 1024)
BLOCKS = (2, 2, 2, 3, 3, 4, 4)
KERNEL, STRIDE, GROUP_W, BASE = 16, 2, 16, 64
# 1e-6, 1e-5 added after every PTB-XL fold chose the old grid edge 1e-4 (ecg_fm.json; exploratory)
CS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
EPOCHS, PATIENCE, BATCH, LR_BLOCK, LR_HEAD = 8, 3, 64, 1e-4, 1e-3
SETTINGS = {
    "weights": WEIGHTS.name, "in_len": IN_LEN, "gain_adc_per_mv": GAIN_ADC_PER_MV, "cs": CS,
    "epochs": EPOCHS, "patience": PATIENCE, "batch": BATCH,
    "lr_block": LR_BLOCK, "lr_head": LR_HEAD,
}  # fmt: skip
OPTS = {"smoke", "variant", "out", "fit"}


class Same(nn.Module):
    """Conv1d with 'same' padding (TF-style, as the original)."""

    def __init__(self, cin: int, cout: int, k: int, stride: int, groups: int = 1) -> None:
        super().__init__()
        self.k, self.stride = k, stride
        self.conv = nn.Conv1d(cin, cout, k, stride, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = max(0, (-(-x.shape[-1] // self.stride) - 1) * self.stride + self.k - x.shape[-1])
        return self.conv(F.pad(x, (p // 2, p - p // 2)))


def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class Block(nn.Module):
    """BN-Swish-1x1 -> BN-Swish-grouped kxk -> BN-Swish-1x1, squeeze-excite, shortcut."""

    def __init__(self, cin: int, cout: int, down: bool, first: bool) -> None:
        super().__init__()
        self.cin, self.cout, self.down, self.first = cin, cout, down, first
        self.stride = STRIDE if down else 1
        self.bn1, self.bn2 = nn.BatchNorm1d(cin), nn.BatchNorm1d(cout)
        self.bn3 = nn.BatchNorm1d(cout)
        self.conv1 = Same(cin, cout, 1, 1)
        self.conv2 = Same(cout, cout, KERNEL, self.stride, cout // GROUP_W)
        self.conv3 = Same(cout, cout, 1, 1)
        self.se_fc1, self.se_fc2 = nn.Linear(cout, cout // 2), nn.Linear(cout // 2, cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o = x if self.first else swish(self.bn1(x))
        o = self.conv2(swish(self.bn2(self.conv1(o))))
        o = self.conv3(swish(self.bn3(o)))
        o = o * torch.sigmoid(self.se_fc2(swish(self.se_fc1(o.mean(-1)))))[:, :, None]
        if self.down:  # max-pool shortcut, zero 'same' padding
            p = STRIDE - 1
            x = F.max_pool1d(F.pad(x, (p // 2, p - p // 2)), STRIDE)
        if self.cout != self.cin:  # zero-pad channels symmetrically
            c1 = (self.cout - self.cin) // 2
            x = F.pad(x, (0, 0, c1, self.cout - self.cin - c1))
        return o + x


class Stage(nn.Module):
    def __init__(self, cin: int, cout: int, n: int, first: bool) -> None:
        super().__init__()
        self.block_list = nn.ModuleList(
            Block(cin if i == 0 else cout, cout, i == 0, first and i == 0) for i in range(n)
        )


class Net1D(nn.Module):
    """ECGFounder trunk without the classifier. `trunk` stops before the last block."""

    def __init__(self) -> None:
        super().__init__()
        self.first_conv, self.first_bn = Same(1, BASE, KERNEL, 2), nn.BatchNorm1d(BASE)
        cins = (BASE, *FILTERS[:-1])
        self.stage_list = nn.ModuleList(
            Stage(c, f, n, i == 0)
            for i, (c, f, n) in enumerate(zip(cins, FILTERS, BLOCKS, strict=True))
        )
        self.blocks = [b for s in self.stage_list for b in s.block_list]

    @property
    def last(self) -> Block:
        return self.blocks[-1]

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        x = swish(self.first_bn(self.first_conv(x)))
        for b in self.blocks[:-1]:
            x = b(x)
        return x


def load_encoder() -> Net1D:
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"{WEIGHTS}: download it first (see module docstring)")
    # shortcut: weights_only=False, the checkpoint's optimizer state pickles a numpy scalar; the
    # file comes from the official MIT repo over HTTPS. Re-save as a plain state_dict to drop this.
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=False)["state_dict"]
    sd = {k: v for k, v in sd.items() if not k.startswith("dense.")}
    net = Net1D()
    net.load_state_dict(sd, strict=True)
    return net.eval()


def prep(x_int16: np.ndarray, fs: float = 500.0) -> list[torch.Tensor]:
    """int16 counts [n, L] -> z-scored views of 5000 samples at 500 Hz: [n, 1, 5000] each.

    500 Hz (PTB-XL, L <= 5000): one view, zero-padded. 250 Hz (Icentia, 4096 = 16.4 s): upsampled
    x2, then two 10 s crops (start, end) so every beat lies in at least one view."""
    mv = x_int16.astype(np.float32) / np.float32(GAIN_ADC_PER_MV)
    if abs(fs - 250) < 0.5:
        mv = resample_poly(mv, 2, 1, axis=1).astype(np.float32)
    elif abs(fs - 500) >= 0.5:
        raise ValueError(f"{fs} Hz: only 250 or 500")
    crops = [mv] if mv.shape[1] <= IN_LEN else [mv[:, :IN_LEN], mv[:, -IN_LEN:]]
    out = []
    for c in crops:
        z = (c - c.mean(1, keepdims=True)) / (c.std(1, keepdims=True) + 1e-8)
        z = np.pad(z, ((0, 0), (0, IN_LEN - z.shape[1])))
        out.append(torch.from_numpy(np.ascontiguousarray(z))[:, None, :])
    return out


@torch.no_grad()
def encode(
    net: Net1D, x: np.ndarray, idx: np.ndarray, dev: torch.device, fs: float = 500.0
) -> tuple[np.ndarray | None, np.ndarray]:
    """(cached last-block inputs fp16 [n, 1024, T] or None with several views, embeddings fp32
    [n, 1024] averaged over views) for rows `idx`."""
    net.to(dev)
    h, e = [], []
    for i in range(0, len(idx), 32):
        views = prep(x[idx[i : i + 32]], fs)
        emb = []
        for v in views:
            with torch.autocast(dev.type, torch.float16, enabled=dev.type == "cuda"):
                t = net.trunk(v.to(dev))
            t = t.float()
            if len(views) == 1:
                h.append(t.half().cpu().numpy())
            emb.append(net.last(t).mean(-1).cpu().numpy())
        e.append(np.mean(emb, axis=0))
    return (np.concatenate(h) if h else None), np.concatenate(e)


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    return float(f1_score(y, p, average="macro"))


def lr(c: float) -> object:
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
    )


def variant_a(e, y, unit, fit, te, n_inner) -> dict[str, object]:
    inner = {}
    for c in CS:
        s = [
            macro_f1(y[fit][b], lr(c).fit(e[fit][a], y[fit][a]).predict(e[fit][b]))
            for a, b in GroupKFold(n_inner).split(e[fit], y[fit], unit[fit])
        ]
        inner[str(c)] = float(np.mean(s))
        print(f"    C={c:g} inner macro-F1 {inner[str(c)]:.3f}", flush=True)
    best = max(CS, key=lambda c: inner[str(c)])
    pred = lr(best).fit(e[fit], y[fit]).predict(e[te])
    return {"inner_cv_macro_f1": inner, "c": best, "test_macro_f1": macro_f1(y[te], pred)}


def variant_b(net, h, y, unit, tr_pos, te, k, seed, dev) -> dict[str, object]:
    rng = np.random.default_rng([seed, 77])
    torch.manual_seed(seed)
    val = tr.grouped_holdout(unit[tr_pos], rng, 0.15)
    fit, vpos = tr_pos[~val], tr_pos[val]
    block, head = copy.deepcopy(net.last).to(dev), nn.Linear(FILTERS[-1], k).to(dev)
    opt = torch.optim.AdamW(
        [
            {"params": block.parameters(), "lr": LR_BLOCK},
            {"params": head.parameters(), "lr": LR_HEAD},
        ],
        weight_decay=1e-4,
    )
    w = tr._class_weights(y[fit], k, dev)

    def logits(rows: np.ndarray) -> torch.Tensor:
        return head(block(torch.from_numpy(h[rows]).to(dev).float()).mean(-1))

    @torch.no_grad()
    def predict(rows: np.ndarray) -> np.ndarray:
        block.eval()
        return np.concatenate(
            [logits(rows[i : i + 256]).argmax(-1).cpu().numpy() for i in range(0, len(rows), 256)]
        )

    best, best_f1, hist, stale = None, -1.0, [], 0
    for ep in range(EPOCHS):
        block.train()  # BN statistics adapt; trunk is frozen and cached
        order = fit[rng.permutation(len(fit))]
        for i in range(0, len(order), BATCH):
            r = order[i : i + BATCH]
            loss = F.cross_entropy(logits(r), torch.from_numpy(y[r]).to(dev), weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        f1 = macro_f1(y[vpos], predict(vpos))
        hist.append(f1)
        print(f"    epoch {ep} val macro-F1 {f1:.3f}", flush=True)
        if f1 > best_f1:
            best = (copy.deepcopy(block.state_dict()), copy.deepcopy(head.state_dict()))
            best_f1, stale = f1, 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    block.load_state_dict(best[0])
    head.load_state_dict(best[1])
    return {"val_macro_f1_by_epoch": hist, "test_macro_f1": macro_f1(y[te], predict(te))}


def make_plan(cfg, ws: WindowSet, smoke: bool) -> list:
    P = {n: PARTITIONS.index(n) for n in ("train", "ptrain", "test")}
    plan = []  # (fold, rows of train / ptrain / test), sub-sampled in smoke
    for fold in fold_dirs(cfg)[: 1 if smoke else None]:
        t = Table.load(fold / "table.npz")
        if not np.array_equal(ws.window_id, t.window_id):
            raise ValueError(f"{fold}: window ids differ")
        pos = {n: np.flatnonzero(t.partition == p) for n, p in P.items()}
        if np.intersect1d(t.bearing_id[pos["train"]], t.bearing_id[pos["test"]]).size:
            raise ValueError(f"{fold}: train and test share units")
        if smoke:
            m = {"train": 60, "ptrain": 30, "test": 30}  # evenly spaced: rows may be label-sorted
            pos = {n: v[np.linspace(0, len(v) - 1, m[n]).astype(int)] for n, v in pos.items()}
        plan.append((fold, t, pos))
    return plan


def main(argv: list[str]) -> None:
    opts = dict(a.split("=", 1) for a in argv if a.split("=", 1)[0] in OPTS)
    smoke = opts.get("smoke", "false").lower() == "true"
    variant = opts.get("variant", "a")
    fit_on = opts.get("fit", "train+ptrain")
    if fit_on not in ("train", "train+ptrain"):
        raise ValueError(f"fit={fit_on!r}: only 'train' or 'train+ptrain'")
    if variant not in ("a", "b"):
        raise ValueError(f"variant={variant!r}: only 'a' or 'b'")
    cfg = load_config([a for a in argv if a.split("=", 1)[0] not in OPTS])
    if not str(cfg.dataset.id).startswith(("ptbxl", "icentia")):
        raise ValueError("ecg_fm.py is for dataset=ptbxl (500 Hz) or icentia (250 Hz), one lead")
    ws = WindowSet.load(work() / cfg.dataset.windows)
    fs = float(ws.sample_rate_hz)
    if abs(fs - 500) <= 0.5 and ws.x.shape[1] > IN_LEN:
        raise ValueError(f"500 Hz windows longer than {IN_LEN} samples")
    if variant == "b" and abs(fs - 500) > 0.5:
        raise ValueError("variant=b caches one view: 500 Hz only")
    dev = tr.resolve_device("auto")
    k = int(ws.label.max()) + 1

    plan = make_plan(cfg, ws, smoke)
    need = np.unique(np.concatenate([v for _, _, pos in plan for v in pos.values()]))
    row = np.full(len(ws.x), -1, np.int64)
    row[need] = np.arange(len(need))  # window -> row of the caches below

    net = load_encoder()
    t0 = time.time()
    h, e = encode(net, ws.x, need, dev, fs)
    print(f"encoded {len(need)} records in {time.time() - t0:.0f} s on {dev}", flush=True)

    out = work() / "experiments" / opts.get("out", "ecg_fm_smoke.json" if smoke else "ecg_fm.json")
    rows = []
    for fold, t, pos in plan:
        t0 = time.time()
        y, unit = ws.label[need], ws.bearing_id[need]
        r = {n: row[v] for n, v in pos.items()}
        rec: dict[str, object] = {
            "fold": fold.name,
            "variant": variant,
            "fit": fit_on,
            "f_raw_test_macro_f1": macro_f1(t.label[pos["test"]], t.yhat[pos["test"], 0]),
            "n_train": len(r["train"]), "n_ptrain": len(r["ptrain"]), "n_test": len(r["test"]),
        }  # fmt: skip
        if variant == "a":
            # train + ptrain by default; fit=train matches f_raw's training set. Never calib/test.
            fit = r["train"] if fit_on == "train" else np.concatenate([r["train"], r["ptrain"]])
            n_inner = min(5, len(np.unique(unit[fit])))
            rec["inner_folds"] = n_inner
            rec.update(variant_a(e, y, unit, fit, r["test"], n_inner))
        else:
            rec.update(variant_b(net, h, y, unit, r["train"], r["test"], k, int(cfg.seed), dev))
        rec["minutes"] = round((time.time() - t0) / 60, 1)
        rows.append(rec)
        print(json.dumps(rec), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"settings": SETTINGS, "smoke": smoke, "folds": rows}, indent=1))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:])
