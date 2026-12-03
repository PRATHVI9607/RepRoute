"""Deterministic training loops and ONNX export (lab plane only)."""

from __future__ import annotations

import copy
import io
import os
import time
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from torch import nn

from kai.tasks.models import (
    VQVAE,
    AutoEncoder,
    Bottleneck,
    EnvNet,
    KinNet,
    LogMelNet,
    RawNet,
    SpecNet,
    W2VClassifier,
)

# cuBLAS needs this for deterministic GEMMs; it is read when CUDA initialises, so set it at import
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ONNX_OPSET = 17
Step = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def resolve_device(device: str = "auto") -> torch.device:
    """`auto` picks CUDA when a GPU build of torch is installed, else CPU (the PRD default)."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "device=cuda requested but this torch build has no CUDA (see README: GPU)"
        )
    return torch.device(device)


def to_tensor(x_int16: np.ndarray) -> torch.Tensor:
    """int16 windows [n, N] → float32 [n, 1, N] in [-1, 1): the input convention of every model."""
    return torch.from_numpy(x_int16.astype(np.float32) / 32768.0).unsqueeze(1)


@contextmanager
def _deterministic() -> Iterator[None]:
    """Deterministic kernels for one training run; the caller's global setting is restored."""
    before = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before, warn_only=warn_only)


@_deterministic()
def _fit(
    model: nn.Module,
    step: Step,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    seed: int,
    device: torch.device,
    batch: int = 128,
    lr: float = 2e-3,
) -> list[float]:
    """AdamW + one-cycle schedule; batch order comes from a seeded numpy Generator."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 1])
    model.to(device).train()
    xt, yt = to_tensor(x), torch.from_numpy(y.astype(np.int64))
    batch = min(batch, max(8, len(xt) // 8))  # tiny datasets still get ≥ 8 steps per epoch
    n_batches = max(1, len(xt) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * n_batches)
    history = []
    for _ in range(epochs):
        order, total = rng.permutation(len(xt)), 0.0
        for b in range(n_batches):
            idx = torch.from_numpy(order[b * batch : (b + 1) * batch])
            loss = step(xt[idx].to(device), yt[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach())
        history.append(total / n_batches)
    model.eval().cpu()
    return history


def _spectral_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Vibration is noise-like, so waveform MSE alone teaches little; match the log-spectrum too."""
    fx, fy = torch.fft.rfft(x.squeeze(1)).abs(), torch.fft.rfft(y.squeeze(1)).abs()
    return F.l1_loss(torch.log1p(fy), torch.log1p(fx))


def n_classes(y: np.ndarray) -> int:
    """Output width from the labels (3 bearing classes; up to 10 on the transfer datasets)."""
    return int(y.max()) + 1


def _class_weights(y: np.ndarray, k: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(y, minlength=k).astype(np.float32)
    return torch.from_numpy(counts.sum() / (k * np.maximum(counts, 1))).to(device)


def train_rawnet(
    x: np.ndarray, y: np.ndarray, epochs: int, seed: int, device: torch.device
) -> RawNet:
    torch.manual_seed(seed)
    model = RawNet(n_classes(y))
    w = _class_weights(y, n_classes(y), device)
    _fit(model, lambda xb, yb: F.cross_entropy(model(xb), yb, weight=w), x, y, epochs, seed, device)
    return model


def _fit_front_linear(
    model: SpecNet,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    cs: tuple[float, ...],
) -> SpecNet:
    """Fit standardisation + multinomial logistic regression on a model's fixed front-end.

    The only hyper-parameter, the regularisation strength, is chosen from `cs` by bearing-grouped
    inner CV on the training bearings. Deterministic and CPU-only; the fitted weights are copied
    into the torch module so that the model exports to ONNX like every other one.
    """
    feats = predict(model.front, x.astype(np.float32) / 32768.0).astype(np.float64)
    mean, scale = feats.mean(0), np.maximum(feats.std(0), 1e-9)
    z = (feats - mean) / scale

    def make(c: float) -> LogisticRegression:
        return LogisticRegression(C=c, max_iter=3000, class_weight="balanced", random_state=seed)

    if len(np.unique(groups)) < 2:  # no grouped CV on one group: take the middle regularisation
        best = make(cs[len(cs) // 2]).fit(z, y)
    else:
        folds = list(GroupKFold(min(3, len(np.unique(groups)))).split(z, y, groups))
        scores = {
            c: np.mean(
                [
                    f1_score(y[va], make(c).fit(z[tr], y[tr]).predict(z[va]), average="macro")
                    for tr, va in folds
                ]
            )
            for c in cs
        }
        best = make(max(scores, key=scores.__getitem__)).fit(z, y)
    with torch.no_grad():
        model.mean.copy_(torch.from_numpy(mean).float())
        model.scale.copy_(torch.from_numpy(scale).float())
        model.linear.weight.zero_()
        model.linear.bias.fill_(-1e9)  # classes absent from training can never be predicted
        # a binary fit has one row, scoring the second class against the first
        if len(best.classes_) == 2:
            lo, hi = best.classes_
            model.linear.weight[lo] = 0.0
            model.linear.bias[lo] = 0.0
            model.linear.weight[hi] = torch.from_numpy(best.coef_[0]).float()
            model.linear.bias[hi] = float(best.intercept_[0])
        else:
            for row, cls in enumerate(best.classes_):
                # multiclass only: the binary case is handled above
                # nosemgrep: kai-coef-row-index
                model.linear.weight[cls] = torch.from_numpy(best.coef_[row]).float()
                model.linear.bias[cls] = float(best.intercept_[row])
    return model.eval()


def train_specnet(x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> SpecNet:
    """The spectral-shape reference model (ADR 0004)."""
    return _fit_front_linear(
        SpecNet(x.shape[1], n_classes(y)), x, y, groups, seed, (0.01, 0.1, 1.0)
    )


def train_kinnet(x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> KinNet:
    """The fault-order reference model for long windows (ADR 0012); same penalty grid as EnvNet."""
    cs = tuple(1.0 / (2 * len(x) * penalty) for penalty in (0.1, 0.3, 1.0))
    model = _fit_front_linear(KinNet(x.shape[1], n_classes(y)), x, y, groups, seed, cs)
    assert isinstance(model, KinNet)
    return model


def train_envnet(x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> EnvNet:
    """The envelope-spectrum reference model (ADR 0006).

    The search preferred strong shrinkage: a mean-loss L2 penalty of 0.1–1, which in
    scikit-learn's parametrisation is C = 1 / (2 n penalty).
    """
    # shortcut: C is scaled by the full training size, so the inner CV (fits on about 2/3 of it)
    # scores each penalty about 1.5x stronger than the final fit; the trained folds were made this
    # way, change it only together with retraining them (ADR 0010)
    cs = tuple(1.0 / (2 * len(x) * penalty) for penalty in (0.1, 0.3, 1.0))
    model = _fit_front_linear(EnvNet(x.shape[1], n_classes(y)), x, y, groups, seed, cs)
    assert isinstance(model, EnvNet)
    return model


def train_bottleneck(
    x: np.ndarray, y: np.ndarray, dim: int, epochs: int, seed: int, device: torch.device
) -> Bottleneck:
    torch.manual_seed(seed)
    model = Bottleneck(x.shape[1], dim, n_classes(y))
    w = _class_weights(y, n_classes(y), device)
    _fit(model, lambda xb, yb: F.cross_entropy(model(xb), yb, weight=w), x, y, epochs, seed, device)
    return model


def train_front_bottleneck(
    teacher: SpecNet, x: np.ndarray, dim: int, epochs: int, seed: int, device: torch.device
) -> nn.Sequential:
    """R6 as supervised compression in the split-computing sense (ADR 0006, addendum).

    The edge runs the reference model's own fixed front-end and a learned `dim`-value projection;
    the projection is trained so that a small head on the noisy latent reproduces the teacher's
    class probabilities. Returns the edge encoder `front → Linear → Tanh` with the teacher's
    standardisation folded into the linear layer.
    """
    torch.manual_seed(seed)
    teacher = copy.deepcopy(teacher).to(device).eval()
    down = nn.Linear(teacher.front.n_features, dim)
    head = nn.Sequential(
        nn.Linear(dim, 64), nn.ReLU(inplace=True), nn.Linear(64, teacher.linear.out_features)
    )
    student = nn.ModuleDict({"down": down, "head": head})

    def step(xb: torch.Tensor, _: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats = (teacher.front(xb) - teacher.mean) / teacher.scale
            target = torch.softmax(teacher.linear(feats), 1)
        z = torch.tanh(down(feats))
        z = z + (torch.rand_like(z) - 0.5) / 127.0  # stand-in for int8 quantisation noise
        return F.kl_div(torch.log_softmax(head(z), 1), target, reduction="batchmean")

    _fit(student, step, x, np.zeros(len(x)), epochs, seed, device)
    teacher.cpu()
    proj = nn.Linear(teacher.front.n_features, dim)
    with torch.no_grad():
        proj.weight.copy_(down.weight / teacher.scale)
        proj.bias.copy_(down.bias - (down.weight * (teacher.mean / teacher.scale)).sum(1))
    return nn.Sequential(teacher.front, proj, nn.Tanh()).eval()


def train_autoencoder(
    x: np.ndarray, dim: int, epochs: int, seed: int, device: torch.device
) -> AutoEncoder:
    torch.manual_seed(seed)
    model = AutoEncoder(x.shape[1], dim)
    scale = float(to_tensor(x[:512]).std()) + 1e-8  # put the waveform loss on a unit scale

    def step(xb: torch.Tensor, _: torch.Tensor) -> torch.Tensor:
        out = model(xb)
        return F.mse_loss(out / scale, xb / scale) + _spectral_loss(xb / scale, out / scale)

    _fit(model, step, x, np.zeros(len(x)), epochs, seed, device)
    return model


def train_vqvae(
    x: np.ndarray, code_dim: int, epochs: int, seed: int, device: torch.device
) -> VQVAE:
    torch.manual_seed(seed)
    model = VQVAE(code_dim)
    scale = float(to_tensor(x[:512]).std()) + 1e-8

    def step(xb: torch.Tensor, _: torch.Tensor) -> torch.Tensor:
        out, vq_loss = model(xb)
        return (
            F.mse_loss(out / scale, xb / scale) + _spectral_loss(xb / scale, out / scale) + vq_loss
        )

    with torch.no_grad():  # start the codebook on real encoder outputs to avoid dead codes
        z = model.encoder.latents(to_tensor(x[:1024])).reshape(-1, code_dim)
        pick = np.random.default_rng([seed, 2]).choice(len(z), len(model.encoder.codebook))
        model.encoder.codebook.copy_(z[torch.from_numpy(pick)])
    _fit(model, step, x, np.zeros(len(x)), epochs, seed, device)
    return model


@_deterministic()
def train_logmel_head(
    feats: np.ndarray,
    target: np.ndarray,
    n_mels: int,
    n_frames: int,
    seed: int,
    device: torch.device,
    epochs: int = 30,
    batch: int = 128,
    lr: float = 3e-3,
) -> LogMelNet:
    """Distil f_raw's decision into the R10 head (ADR 0018). Fixed recipe, nothing tuned on test.

    Augmentation: each batch is shifted by up to two frames in time (a word does not start at a
    fixed offset in the window).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 2])
    model = LogMelNet(n_classes(target), n_mels, n_frames).to(device).train()
    xt = torch.from_numpy(np.array(feats, np.float32))
    yt = torch.from_numpy(target.astype(np.int64))
    batch = min(batch, max(8, len(xt) // 8))  # tiny sets still get ≥ 8 steps per epoch
    n_batches = max(1, len(xt) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * n_batches)
    for _ in range(epochs):
        order = rng.permutation(len(xt))
        for b in range(n_batches):
            idx = torch.from_numpy(order[b * batch : (b + 1) * batch])
            xb = xt[idx].to(device)
            grid = xb[:, 1:].reshape(-1, n_frames, n_mels)
            grid = torch.roll(grid, int(rng.integers(-2, 3)), dims=1)
            xb = torch.cat([xb[:, :1], grid.flatten(1)], 1)
            loss = F.cross_entropy(model(xb[:, None, :]), yt[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return model.eval().cpu()


@torch.no_grad()
def predict(model: nn.Module, x_float: np.ndarray, batch: int = 512) -> np.ndarray:
    """Run a model on float32 windows [n, N] (already scaled to [-1, 1)) on CPU."""
    model.eval()
    xt = torch.from_numpy(np.array(x_float, dtype=np.float32)).unsqueeze(1)  # copy: may be a memmap
    return np.concatenate([model(xt[i : i + batch]).numpy() for i in range(0, len(xt), batch)])


def export_onnx(model: nn.Module, window_n: int) -> bytes:
    """Export with a pinned opset and a dynamic batch axis; returns the serialised model."""
    model.eval()
    buf = io.BytesIO()
    with warnings.catch_warnings():
        # the legacy TorchScript exporter is deliberate: pinned opset, no onnxscript dependency
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            model,
            (torch.zeros(1, 1, window_n),),
            buf,  # type: ignore[arg-type]  # a file-like object is supported at run time
            input_names=["x"],
            output_names=["y"],
            dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
            opset_version=ONNX_OPSET,
            dynamo=False,
        )
    onnx.checker.check_model(onnx.load_from_string(buf.getvalue()))
    return buf.getvalue()


# --- wav2vec2 f_raw (ADR 0028 B) -----------------------------------------------------------------

W2V_LR_BACKBONE = 3e-5
W2V_LR_HEAD = 1e-3


def grouped_holdout(groups: np.ndarray, rng: np.random.Generator, frac: float = 0.15) -> np.ndarray:
    """Boolean mask of a speaker-grouped validation split (at least one group, never all)."""
    ids = np.unique(groups)
    if len(ids) < 2:
        return np.zeros(len(groups), bool)
    k = int(np.clip(round(frac * len(ids)), 1, len(ids) - 1))
    return np.isin(groups, rng.choice(ids, size=k, replace=False))


def predict_on(
    model: nn.Module, x_float: np.ndarray, device: torch.device, batch: int = 64
) -> np.ndarray:
    """Logits on `device` in fp32 (no autocast); the model is returned to CPU afterwards."""
    model.to(device).eval()
    xt = torch.from_numpy(np.array(x_float, dtype=np.float32)).unsqueeze(1)
    with torch.no_grad():
        out = [model(xt[i : i + batch].to(device)).cpu().numpy() for i in range(0, len(xt), batch)]
    model.cpu()
    return np.concatenate(out)


def train_w2v(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
    device: torch.device,
    epochs: int = 5,
    batch: int = 16,
) -> W2VClassifier:
    """Fine-tune wav2vec2-base (CNN feature extractor frozen) on the fold's train windows.

    Early stopping looks only at a speaker-grouped slice of `x` itself (the caller passes the
    fold's `train` units; ptrain / calib / test never get here). Seeds come from `rng`.
    """
    seed = int(rng.integers(2**31 - 1))
    torch.manual_seed(seed)
    val = grouped_holdout(groups, rng)
    fit_x, fit_y = x[~val], y[~val]
    model = W2VClassifier(n_classes(y))
    for p in model.backbone.feature_extractor.parameters():
        p.requires_grad_(False)
    head_params = list(model.head.parameters())
    body = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": body, "lr": W2V_LR_BACKBONE}, {"params": head_params, "lr": W2V_LR_HEAD}],
        weight_decay=1e-4,
    )
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    w = _class_weights(fit_y, n_classes(y), device)
    model.to(device)
    xt, yt = to_tensor(fit_x), torch.from_numpy(fit_y.astype(np.int64))
    best, best_f1 = copy.deepcopy(model.state_dict()), -1.0
    for _ in range(epochs):
        model.train()
        model.backbone.feature_extractor.eval()
        order = rng.permutation(len(xt))
        for b in range(0, len(xt), batch):
            idx = torch.from_numpy(order[b : b + batch])
            with torch.autocast(device.type, torch.float16, enabled=amp):
                logits = model(xt[idx].to(device))
            loss = F.cross_entropy(logits.float(), yt[idx].to(device), weight=w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if not val.any():
            best = copy.deepcopy(model.state_dict())
            continue
        # batch 16: the optimizer state is still on the 4 GB GPU here (64 hit an OOM retry)
        pred = predict_on(model, x[val].astype(np.float32) / 32768.0, device, 16).argmax(1)
        model.to(device)
        f1 = float(f1_score(y[val], pred, average="macro"))
        if f1 > best_f1:
            best, best_f1 = copy.deepcopy(model.state_dict()), f1
    model.load_state_dict(best)
    return model.cpu().eval()


def export_w2v_onnx(model: W2VClassifier, window_n: int, tol: float = 1e-3) -> bytes:
    """ONNX export plus a parity check against PyTorch on random clips; raises above `tol`."""
    import onnxruntime as ort

    blob = export_onnx(model, window_n)
    probe = torch.from_numpy(
        np.random.default_rng(0).uniform(-0.5, 0.5, (2, 1, window_n)).astype(np.float32)
    )
    with torch.no_grad():
        ref = model.cpu().eval()(probe).numpy()
    got = ort.InferenceSession(blob, providers=["CPUExecutionProvider"]).run(
        None, {"x": probe.numpy()}
    )[0]
    diff = float(np.abs(ref - got).max())
    if diff > tol:
        raise RuntimeError(f"w2v ONNX parity failed: max |diff| {diff:.2e} > {tol:.0e}")
    return blob


def time_gpu_ms(
    model: nn.Module, window_n: int, device: torch.device, warmup: int = 10, repeats: int = 50
) -> tuple[float, float]:
    """Cloud-side time of one window (batch 1, fp32): median and MAD in ms."""
    model.to(device).eval()
    x = torch.zeros(1, 1, window_n, device=device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    times = []
    with torch.no_grad():
        for i in range(warmup + repeats):
            sync()
            t0 = time.perf_counter_ns()
            model(x)
            sync()
            if i >= warmup:
                times.append((time.perf_counter_ns() - t0) / 1e6)
    model.cpu()
    med = float(np.median(times))
    return med, float(np.median(np.abs(np.array(times) - med)))
