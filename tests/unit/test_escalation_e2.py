"""M1 escalation rows (ADR 0030, exploratory): r* choice, risk, bytes, group variant gating."""

from __future__ import annotations

import numpy as np
import pytest

from kai.bench.evaluate import escalation_rows
from kai.contracts.schemas import PARTITIONS
from kai.tasks.pipeline import Table


def _make(n_cal_units: int, per_unit: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    parts = {"ptrain": 5, "calib": n_cal_units, "test": 10}
    part, unit = [], []
    u = 0
    for name, n_units in parts.items():
        for _ in range(n_units):
            part += [PARTITIONS.index(name)] * per_unit  # type: ignore[arg-type]
            unit += [u] * per_unit
            u += 1
    n = len(part)
    d1 = rng.random(n) < 0.3  # informative rep: disagrees 30 %, low margin there
    d2 = rng.random(n) < 0.3  # uninformative rep: margin independent of d
    yhat = np.zeros((n, 3), np.int64)
    yhat[:, 1], yhat[:, 2] = d1, d2
    margin = np.full((n, 3), np.nan)
    margin[:, 1] = np.where(d1, rng.uniform(0, 0.5, n), rng.uniform(0.5, 1, n))
    margin[:, 2] = rng.uniform(0, 1, n)
    payload = np.tile(np.array([1000, 100, 100]), (n, 1))
    t = Table(
        ("r0", "r1", "r2"), np.arange(n), np.array(unit), np.array(part), np.zeros(n, int),
        yhat, payload, np.zeros((n, 1)),
    )  # fmt: skip
    return t, margin


def test_informative_rep_chosen_and_risk_bounded():
    t, m = _make(30)
    cost = np.array([10.0, 1.0, 1.0])
    rows = escalation_rows(t, m, (0.05,), cost, True)
    esc = next(r for r in rows if r["variant"] == "esc")
    assert esc["rep"] == "r1"
    assert esc["risk"] <= 0.05 + 0.02
    assert esc["esc_rate"] < 1
    assert esc["uplink_frame_bytes_vs_raw"] < 1
    assert "bytes_vs_raw" not in esc


def test_group_variant_raw_only_when_few_units():
    cost = np.array([10.0, 1.0, 1.0])
    few = escalation_rows(*_make(10), (0.05,), cost, True)
    assert {r["variant"] for r in few} == {"esc", "esc_group"}
    g = next(r for r in few if r["variant"] == "esc_group")
    assert g["esc_rate"] == 1
    assert g["risk"] == g["risk_unit_mean"] == 0
    assert g["uplink_frame_bytes_vs_raw"] > 1  # r* + raw, with overhead
    many = escalation_rows(*_make(19), (0.05,), cost, True)
    assert next(r for r in many if r["variant"] == "esc_group")["esc_rate"] < 1


def test_nonfinite_margin_on_calib_or_test_raises():
    cost = np.array([10.0, 1.0, 1.0])
    for name in ("calib", "test"):
        t, m = _make(30)
        m[t.of(name), 1] = np.nan  # r1 stays finite on ptrain, so it is the r*
        with pytest.raises(ValueError, match=name):
            escalation_rows(t, m, (0.05,), cost, True)


def test_no_candidate_returns_empty():
    t, m = _make(30)
    m[:, 1:] = np.nan
    assert escalation_rows(t, m, (0.05,), np.array([10.0, 1.0, 1.0]), True) == []
