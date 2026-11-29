"""M1 escalation threshold: CRC on s = 1 - margin, escalate iff s > λ̂."""

from __future__ import annotations

import numpy as np
import pytest

from kai.certify import crc
from kai.select.policies import choose_r_star


def brute(s: np.ndarray, d: np.ndarray, alpha: float) -> float:
    """Largest grid τ (just below each distinct s, or the ends) with (Σ 1{d, s≤τ} + 1)/(n+1) ≤ α."""
    n = len(s)
    grid = [-1.0, 1.0] + [float(np.nextafter(t, -np.inf)) for t in np.unique(s)]
    return max(t for t in grid if (np.sum(d & (s <= t)) + 1) / (n + 1) <= alpha + 1e-9)


def esc_count(s: np.ndarray, lam: float) -> int:
    return int(np.sum(s > lam))


@pytest.mark.parametrize("seed", range(20))
def test_matches_grid(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(25, 120))
    margin = np.round(rng.random(n), 2)  # rounding forces ties
    s = 1 - margin
    d = rng.random(n) < 0.3 * s
    alpha = 0.1
    lam = crc.escalation_threshold(margin, d, alpha)
    ref = brute(s, d, alpha)
    assert esc_count(s, lam) == esc_count(s, ref)
    assert (np.sum(d & (s <= lam)) + 1) / (n + 1) <= alpha + 1e-9


def test_monotone_in_alpha() -> None:
    rng = np.random.default_rng(1)
    margin = rng.random(300)
    d = rng.random(300) < 0.4 * (1 - margin)
    counts = [
        esc_count(1 - margin, crc.escalation_threshold(margin, d, a))
        for a in (0.02, 0.05, 0.1, 0.2)
    ]
    assert counts == sorted(counts, reverse=True)


def test_tie_at_boundary_escalates() -> None:
    # alpha·(n+1) - 1 = 0 allowed losses; the disagreeing window at s = 0.5 must escalate
    margin = np.array([0.9] * 8 + [0.5, 0.5])
    d = np.array([False] * 8 + [True, False])
    lam = crc.escalation_threshold(margin, d, 0.1)
    assert crc.escalate_mask(margin, lam)[8]
    assert not crc.escalate_mask(margin, lam)[:8].any()


def test_small_n_all_escalate() -> None:
    margin = np.full(5, 0.99)
    lam = crc.escalation_threshold(margin, np.zeros(5, bool), 0.05)  # needs n >= 19
    assert lam == crc.RAW_ONLY
    assert crc.escalate_mask(margin, lam).all()


def test_no_losses_no_escalation() -> None:
    margin = np.linspace(0, 1, 50)
    lam = crc.escalation_threshold(margin, np.zeros(50, bool), 0.1)
    assert not crc.escalate_mask(margin, lam).any()


def test_group_singletons_equal_window() -> None:
    rng = np.random.default_rng(3)
    margin = rng.random(80)
    d = rng.random(80) < 0.3 * (1 - margin)
    a = crc.escalation_threshold(margin, d, 0.1)
    b = crc.escalation_threshold(margin, d, 0.1, groups=np.arange(80))
    assert a == b


def test_group_too_few_units_all_escalate() -> None:
    rng = np.random.default_rng(4)
    margin = rng.random(200)
    d = np.zeros(200, bool)
    lam = crc.escalation_threshold(margin, d, 0.05, groups=np.repeat(np.arange(10), 20))
    assert lam == crc.RAW_ONLY
    assert crc.escalate_mask(margin, lam).all()


def test_nan_raises() -> None:
    with pytest.raises(ValueError, match="NaN"):
        crc.escalation_threshold(np.array([0.5, np.nan]), np.array([True, False]), 0.5)


def _pt(rates: list[float], n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """s_pt/d_pt with column 0 = raw; column k has disagreement concentrated at high s."""
    rng = np.random.default_rng(0)
    s = rng.random((n, len(rates) + 1))
    d = np.zeros((n, len(rates) + 1), bool)
    for k, r in enumerate(rates, start=1):
        d[:, k] = rng.random(n) < r * s[:, k]
    return s, d


def test_choose_cheaper_when_escalation_equal() -> None:
    s, d = _pt([0.2])
    s = np.column_stack([s[:, 0], s[:, 1], s[:, 1]])  # identical scores and labels
    d = np.column_stack([d[:, 0], d[:, 1], d[:, 1]])
    assert choose_r_star(s, d, np.array([1.0, 0.5, 0.3]), 1.0, 0.1, [1, 2]) == 2


def test_choose_fewer_escalations_when_cost_equal() -> None:
    s, d = _pt([0.05, 0.6])  # rep 2 disagrees far more, so it must escalate more
    assert choose_r_star(s, d, np.array([1.0, 0.4, 0.4]), 1.0, 0.1, [1, 2]) == 1


def test_choose_never_raw() -> None:
    s, d = _pt([0.2])
    with pytest.raises(ValueError, match="raw"):
        choose_r_star(s, d, np.array([1.0, 0.5]), 1.0, 0.1, [0])


def test_choose_all_infinite_cost_message() -> None:
    s, d = _pt([0.2])
    with pytest.raises(ValueError, match="infinite expected cost"):
        choose_r_star(s, d, np.array([1.0, 0.5]), np.inf, 0.1, [1])
