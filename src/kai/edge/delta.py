"""Edge side of send-on-change and certified delta coding (ADR 0033). numpy only.

`DeltaGate` replays `kai.certify.delta.replay` online, one window at a time: the persistence score
is the logistic model of `certify.delta.persistence_weights`, applied with exported weights.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

DeltaMode = Literal["off", "exact", "cdc"]
DELTA_MODES: tuple[DeltaMode, ...] = ("off", "exact", "cdc")
LAGS = 4  # same constants as kai.certify.delta (`_LAGS`, `_RUN_CAP`); the tests compare both
RUN_CAP = 10


@dataclass(frozen=True)
class DeltaModel:
    """The bundle's `delta.json`: logistic weights over [one-hot(held·k + d), count, run]."""

    k: int
    W: npt.NDArray[np.float64]  # [k·k + 2]
    b: float
    heartbeat_windows: int
    tau: dict[float, float]  # α → τ̂ (calibrated on calib, ADR 0033)

    @staticmethod
    def load(path: Path) -> DeltaModel:
        z = json.loads(path.read_text())
        return DeltaModel(
            int(z["k"]), np.asarray(z["W"], np.float64), float(z["b"]),
            int(z["heartbeat_windows"]), {float(a): float(t) for a, t in z["tau"].items()},
        )  # fmt: skip

    def dump(self, path: Path) -> None:
        path.write_text(json.dumps({
            "k": self.k, "W": self.W.tolist(), "b": self.b,
            "heartbeat_windows": self.heartbeat_windows,
            "tau": {str(a): t for a, t in self.tau.items()},
        }, indent=1))  # fmt: skip


def persistence_score(
    W: npt.NDArray[np.float64], b: float, held: int, d: int, count: int, run: int
) -> float:
    """P(d persists to the next window | held, d, count, run). `d` ≥ k is clipped to k − 1
    (shortcut: an unseen class takes the last class's weight)."""
    k = round((len(W) - 2) ** 0.5)
    h, c = min(held, k - 1), min(d, k - 1)
    z = W[h * k + c] + W[k * k] * count + W[k * k + 1] * run + b
    return float(1.0 / (1.0 + np.exp(-z)))


@dataclass
class DeltaGate:
    """Decides, per window of one stream, whether to send f_raw's decision `d`.

    off: always. exact: on a change or after `heartbeat_windows` silent windows. cdc: as exact, but
    a change is suppressed when persistence_score ≤ tau. The first window is always sent.
    `held` is what the receiver holds if every sent frame arrives."""

    mode: DeltaMode
    heartbeat_windows: int = 20
    tau: float = -1.0
    model: DeltaModel | None = None
    held: int = -1
    since: int = 0
    run: int = 0
    _recent: deque[int] = field(default_factory=lambda: deque(maxlen=LAGS))
    _first: bool = True

    def __post_init__(self) -> None:
        if self.mode not in DELTA_MODES:
            raise ValueError(f"unknown delta mode {self.mode!r}; expected one of {DELTA_MODES}")
        if self.mode == "cdc" and self.model is None:
            raise ValueError("delta mode 'cdc' needs persistence weights (the bundle has none)")

    def step(self, d: int) -> tuple[bool, float | None]:
        """Feed f_raw's decision for the next window; return (send, persistence score)."""
        count = sum(1 for r in self._recent if r == d)  # previous LAGS decisions of the stream
        self.run = min(self.run + 1, RUN_CAP) if not self._first and d == self._recent[-1] else 1
        score = None
        if self._first or self.mode == "off":
            send = True
        else:
            self.since += 1
            change = d != self.held
            if change and self.mode == "cdc":
                assert self.model is not None
                score = persistence_score(self.model.W, self.model.b, self.held, d, count, self.run)
                change = score > self.tau
            send = change or self.since >= self.heartbeat_windows
        self._recent.append(d)
        self._first = False
        if send:
            self.held, self.since = d, 0
        return send, score
