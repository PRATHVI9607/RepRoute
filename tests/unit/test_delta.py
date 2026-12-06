"""ADR 0033 (exploratory): send-on-change replay and the CDC threshold."""

from __future__ import annotations

import numpy as np
import pytest

from kai.certify import delta

GRID = np.r_[-1.0, np.linspace(0.05, 0.95, 37)]
H = 20


def _stream(rng: np.random.Generator, n_units: int, n_win: int, flicker: float = 0.15):
    """Sticky 3-state Markov decisions per unit, with single-window flickers."""
    d = np.zeros((n_units, n_win), np.int64)
    for u in range(n_units):
        s = int(rng.integers(3))
        for t in range(n_win):
            if rng.random() < 0.03:
                s = int(rng.integers(3))
            d[u, t] = s
        flick = rng.random(n_win) < flicker
        flick[0] = False
        d[u, flick] = (d[u, flick] + rng.integers(1, 3, flick.sum())) % 3
    unit = np.repeat(np.arange(n_units), n_win)
    return d.ravel(), unit, delta.first_mask(unit)


def _p(d: np.ndarray, first: np.ndarray) -> np.ndarray:
    """A fixed (seeded) score, so the loss rises smoothly with tau."""
    u = np.random.default_rng(7).random(len(d))[:, None]
    return np.repeat(u, 3, axis=1)


def test_order_is_stable_by_unit_then_window() -> None:
    o = delta.order(np.array([1, 0, 1, 0]), np.array([0, 1, 1, 0]))
    assert o.tolist() == [3, 1, 0, 2]


def test_negative_tau_is_exact_send_on_change() -> None:
    d, _, first = _stream(np.random.default_rng(1), 5, 50)
    held, sent = delta.replay(d, first, _p(d, first), -1.0, 10**9)
    assert (held == d).all()
    assert sent.sum() == (first | (d != np.r_[d[:1], d[:-1]])).sum()


def test_heartbeat_forces_a_send_after_h_windows() -> None:
    d = np.zeros(50, np.int64)
    first = np.zeros(50, bool)
    first[0] = True
    _, sent = delta.replay(d, first, np.zeros((50, 1)), 0.5, H)  # no change at all
    assert np.flatnonzero(sent).tolist() == [0, 20, 40]


def test_suppression_holds_the_old_decision() -> None:
    d = np.array([0, 0, 1, 0, 0])
    first = np.array([True, False, False, False, False])
    held, sent = delta.replay(d, first, np.full((5, 2), 0.2), 0.5, H)
    assert held.tolist() == [0] * 5
    assert sent.tolist() == [True, False, False, False, False]
    assert delta.unit_losses(held, d, np.zeros(5, int)).tolist() == [0.2]


def test_causal_features_count_and_run() -> None:
    d = np.array([0, 0, 1, 1, 1, 0, 5, 5])
    first = np.array([1, 0, 0, 0, 0, 0, 1, 0], bool)
    f = delta.causal_features(d, first)
    assert f[:, 1].tolist() == [1, 2, 1, 2, 3, 1, 1, 2]
    assert f[:, 0].tolist() == [0, 1, 0, 1, 2, 1, 0, 1]


def test_monotonised_curve_is_non_decreasing_and_starts_at_zero() -> None:
    d, unit, first = _stream(np.random.default_rng(2), 40, 100)
    lt = delta.monotone_losses(d, first, unit, _p(d, first), GRID, H)
    assert (lt[0] == 0).all()
    assert (np.diff(lt, axis=0) >= 0).all()


def test_no_certified_tau_falls_back_to_no_suppression() -> None:
    d, unit, first = _stream(np.random.default_rng(3), 4, 100)  # 1/(n+1) > alpha
    mask = np.ones(len(d), bool)
    assert delta.cdc_threshold(d, first, unit, _p(d, first), mask, 0.05, GRID, H) == GRID[0]


def test_threshold_is_valid_over_random_calib_test_splits() -> None:
    rng = np.random.default_rng(0)
    n_units, n_win = 300, 100
    d, unit, first = _stream(rng, n_units, n_win)
    p = _p(d, first)
    raw = delta.raw_losses(d, first, unit, p, GRID, H)  # [grid, unit]: split-independent
    for alpha in (0.05, 0.10):
        loss = []
        for _ in range(200):
            cal = np.zeros(n_units, bool)
            cal[rng.permutation(n_units)[: n_units // 2]] = True
            tau = delta.cdc_threshold(d, first, unit, p, cal[unit], alpha, GRID, H)
            j = int(np.flatnonzero(tau == GRID)[0])
            loss.append(raw[j][~cal].mean())
        se = np.std(loss, ddof=1) / np.sqrt(len(loss))
        assert np.mean(loss) <= alpha + 3 * se
        assert max(loss) > 0  # not vacuous: some suppression happens


def test_monotonisation_matters() -> None:
    """A raw loss that falls along the grid (0.417 at τ=0.3, 0.333 at τ=0.6): CRC must use the
    running max, so τ=0.6 is not certified at α=0.69 though its raw loss alone would pass."""
    d = np.array([2, 0, 1, 1, 1, 2, 1, 1, 1, 0, 0, 0])
    p = np.array(
        [[0.5, 0.2, 0.6], [0.0, 0.8, 0.4], [0.3, 0.7, 0.9], [0.2, 0.5, 0.9], [0.3, 0.2, 0.3],
         [0.2, 0.7, 0.4], [1.0, 0.5, 0.3], [0.8, 0.9, 0.5], [0.4, 0.6, 0.5], [0.6, 0.1, 0.8],
         [0.6, 0.9, 0.9], [0.2, 1.0, 0.2]]
    )  # fmt: skip
    first, unit, grid = np.eye(1, 12, dtype=bool)[0], np.zeros(12, int), np.array([-1.0, 0.3, 0.6])
    raw = delta.raw_losses(d, first, unit, p, grid, 4)[:, 0]
    assert raw == pytest.approx([0.0, 5 / 12, 4 / 12])
    lt = delta.monotone_losses(d, first, unit, p, grid, 4)[:, 0]
    assert lt == pytest.approx([0.0, 5 / 12, 5 / 12])
    tau, gap = delta.cdc_calibrate(d, first, unit, p, np.ones(12, bool), 0.69, grid, 4)
    assert (tau, gap) == (-1.0, 0.0)


def test_calibrate_rejects_bad_grid_and_nan_scores() -> None:
    d, first, unit = np.array([0, 1]), np.array([True, False]), np.zeros(2, int)
    p, m = np.full((2, 2), 0.5), np.ones(2, bool)
    with pytest.raises(RuntimeError):
        delta.cdc_calibrate(d, first, unit, p, m, 0.1, np.array([0.1, 0.5]), 4)
    with pytest.raises(RuntimeError):
        delta.cdc_calibrate(d, first, unit, np.full((2, 2), np.nan), m, 0.1, GRID, 4)
