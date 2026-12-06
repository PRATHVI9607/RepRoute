"""Send-on-change (b14Δ) and certified delta coding (CDC), ADR 0033 (exploratory).

All arrays are in stream order: sorted by (unit, window_id), see `order`. The receiver holds the
last decision it was sent; the edge runs f_raw, so it knows every decision `d`.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
Bool = npt.NDArray[np.bool_]

_LAGS = 4  # recent decisions counted by the "count" feature
_RUN_CAP = 10


def order(unit: npt.NDArray[np.generic], window_id: npt.NDArray[np.generic]) -> I64:
    """Stable sort index by (unit, window_id)."""
    return np.lexsort((window_id, unit)).astype(np.int64)


def first_mask(unit: npt.NDArray[np.generic]) -> Bool:
    """True on the first window of each unit (`unit` already in stream order)."""
    return np.asarray(np.r_[True, unit[1:] != unit[:-1]], dtype=np.bool_)


def causal_features(d: I64, first: Bool) -> F64:
    """[n, 2]: how many of the previous 4 decisions of the unit equal d_t, and the run length of
    d_t (capped at 10). Both use the past and present of the unit only."""
    n = len(d)
    i = np.arange(n)
    pos = i - np.maximum.accumulate(np.where(first, i, 0))  # index of the window within its unit
    cnt = np.zeros(n)
    for lag in range(1, _LAGS + 1):
        back = np.r_[np.full(min(lag, n), -1), d[: max(n - lag, 0)]]
        cnt += (pos >= lag) & (d == back)
    start = np.maximum.accumulate(np.where(first | (d != np.r_[d[:1], d[:-1]]), i, 0))
    run = np.minimum(i - start + 1, _RUN_CAP)
    return np.stack([cnt, run.astype(float)], axis=1)


def _design(d: I64, held: I64, feats: F64, k: int) -> F64:
    onehot = np.zeros((len(d), k * k))
    onehot[np.arange(len(d)), held * k + d] = 1.0
    return np.hstack([onehot, feats])


def persistence_table(d: I64, first: Bool, fit_mask: Bool, k: int) -> F64:
    """p[t, h] = P(d_{t+1} == d_t) if the receiver holds h, a logistic model on
    [one-hot(h·K + d_t), count, run], fitted on the rows of `fit_mask` (ptrain) that have a
    successor in the same unit, with h = d_{t-1} as the proxy for the receiver's state."""
    feats = causal_features(d, first)
    prev = np.where(first, d, np.r_[d[:1], d[:-1]])
    y_next = np.r_[d[1:] == d[:-1], False]
    has_next = np.r_[~first[1:], False]
    rows = fit_mask & has_next
    y = y_next[rows]
    if len(np.unique(y)) < 2:  # nothing to learn from: a constant score
        return np.full((len(d), k), float(y.mean()) if len(y) else 1.0)
    clf = LogisticRegression(max_iter=3000).fit(_design(d, prev, feats, k)[rows], y)
    cols = [clf.predict_proba(_design(d, np.full(len(d), h), feats, k))[:, 1] for h in range(k)]
    return np.stack(cols, axis=1)


def replay(d: I64, first: Bool, p: F64, tau: float, heartbeat_windows: int) -> tuple[I64, Bool]:
    """The receiver's held decision and the send mask. A unit's first window is always sent; later
    a window is sent if d_t differs from the held decision and p[t, held] > tau, or if
    `heartbeat_windows` windows passed since the last send. tau < 0 never suppresses."""
    n = len(d)
    held_out = np.empty(n, np.int64)
    sent = np.zeros(n, bool)
    dl, fl, pl = d.tolist(), first.tolist(), p.tolist()
    held = since = 0
    for i in range(n):
        if fl[i]:
            held, since, sent[i] = dl[i], 0, True
        else:
            since += 1
            if (dl[i] != held and pl[i][held] > tau) or since >= heartbeat_windows:
                held, since, sent[i] = dl[i], 0, True
        held_out[i] = held
    return held_out, sent


def unit_losses(held: I64, d: I64, unit: npt.NDArray[np.generic]) -> F64:
    """Per unit (sorted unit labels): share of its windows whose held decision differs from d."""
    _, inv = np.unique(unit, return_inverse=True)
    wrong = np.bincount(inv, weights=(held != d).astype(float))
    return np.asarray(wrong / np.bincount(inv), dtype=np.float64)


def raw_losses(
    d: I64, first: Bool, unit: npt.NDArray[np.generic], p: F64, grid: F64, heartbeat_windows: int
) -> F64:
    """[len(grid), n_units] path-dependent per-unit losses L_u(τ); need not be monotone in τ."""
    rows = [unit_losses(replay(d, first, p, float(t), heartbeat_windows)[0], d, unit) for t in grid]
    return np.stack(rows)


def monotone_losses(
    d: I64, first: Bool, unit: npt.NDArray[np.generic], p: F64, grid: F64, heartbeat_windows: int
) -> F64:
    """The same, monotonised along the (ascending) grid: L̃_u(τ_j) = max_{i<=j} L_u(τ_i)."""
    raw = raw_losses(d, first, unit, p, grid, heartbeat_windows)
    return np.asarray(np.maximum.accumulate(raw, axis=0), dtype=np.float64)


def cdc_calibrate(
    d: I64,
    first: Bool,
    unit: npt.NDArray[np.generic],
    p: F64,
    calib_mask: Bool,
    alpha: float,
    grid: F64,
    heartbeat_windows: int,
) -> tuple[float, float]:
    """(τ̂, monotonisation gap): see `cdc_threshold`. The gap is mean_u(L̃_u − L_u) at τ̂ on calib,
    how much the monotonisation costs; it is descriptive."""
    m = calib_mask
    # RuntimeError, not ValueError: callers treat ValueError as "no delta model" (ADR 0034)
    if grid[0] >= 0 or not np.isfinite(p[m]).all():
        raise RuntimeError("grid[0] must be < 0 (suppress nothing) and scores must be finite")
    raw = raw_losses(d[m], first[m], unit[m], p[m], grid, heartbeat_windows)
    lt = np.maximum.accumulate(raw, axis=0)
    n = lt.shape[1]
    ok = (n * lt.mean(axis=1) + 1.0) / (n + 1.0) <= alpha
    j = int(np.flatnonzero(ok).max()) if ok.any() else 0
    return float(grid[j]), float((lt[j] - raw[j]).mean())


def cdc_threshold(
    d: I64,
    first: Bool,
    unit: npt.NDArray[np.generic],
    p: F64,
    calib_mask: Bool,
    alpha: float,
    grid: F64,
    heartbeat_windows: int,
) -> float:
    """τ̂ for CDC: the largest ascending-grid τ with (n·mean_u L̃_u(τ) + 1)/(n + 1) ≤ α over the n
    calibration units; `grid[0]` must suppress nothing (loss 0) and is returned if none qualifies.
    The grid is fixed in advance, never taken from calib quantiles.

    Guarantee (CRC, Angelopoulos et al., Thm 1, on the monotonised unit losses): if units are
    exchangeable and the score model and grid do not depend on calib or test, then for a new unit
    E[L(τ̂)] ≤ E[L̃(τ̂)] ≤ α, where L is the share of the unit's whole stream (all its windows, in
    window order, first window sent) whose held decision differs from f_raw's. Delivery is
    excluded: lost or late frames are SLO events. Expected over units, not per fold or per unit."""
    return cdc_calibrate(d, first, unit, p, calib_mask, alpha, grid, heartbeat_windows)[0]


def persistence_weights(d: I64, first: Bool, fit_mask: Bool, k: int) -> tuple[F64, float]:
    """The logistic model of `persistence_table` as weights (W [k·k + 2], b), for the edge's numpy
    scorer (`kai.edge.delta.persistence_score`). Same fit; a constant target gives zero weights and
    the logit of its mean (clipped), as `persistence_table` gives a constant score."""
    feats = causal_features(d, first)
    prev = np.where(first, d, np.r_[d[:1], d[:-1]])
    y_next = np.r_[d[1:] == d[:-1], False]
    rows = fit_mask & np.r_[~first[1:], False]
    y = y_next[rows]
    if len(np.unique(y)) < 2:
        m = float(np.clip(y.mean() if len(y) else 1.0, 1e-9, 1.0 - 1e-9))
        return np.zeros(k * k + 2), float(np.log(m / (1.0 - m)))
    clf = LogisticRegression(max_iter=3000).fit(_design(d, prev, feats, k)[rows], y)
    return clf.coef_[0].astype(np.float64), float(clf.intercept_[0])


def table_from_weights(W: F64, b: float, d: I64, first: Bool, k: int) -> F64:
    """[n, k] p[t, h] from exported weights: equals `persistence_table` for the weights it fits."""
    cnt, run = causal_features(d, first).T
    base = W[k * k] * cnt + W[k * k + 1] * run + b
    z = np.stack([W[h * k + d] + base for h in range(k)], axis=1)
    return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=np.float64)
