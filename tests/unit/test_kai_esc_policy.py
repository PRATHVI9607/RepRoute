"""ADR 0030 (exploratory): the kai_esc policy in the E3/E5 zoo."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from test_committee import _profiles, fold  # noqa: F401  (fixtures)

from kai.bench import evaluate as ev
from kai.bench.calibrate import Scored
from kai.certify import crc
from kai.certify.fit import fit_predictor
from kai.contracts.schemas import EnergyModel, Prices
from kai.select.cost import Overheads


def _cell() -> ev.Cell:
    return ev.Cell("static", 1e6, 250.0, 0.0, 1, 0.1)


def _load(path, table, monkeypatch, windows_path):
    pred = fit_predictor(
        table.phi[table.of("ptrain")], table.d[table.of("ptrain")], table.rep_ids, "logistic", 0
    )
    monkeypatch.setattr(ev, "scored_fold", lambda *a: Scored(table, pred, pred.predict(table.phi)))
    prices = Prices(name="t", story="t", p_byte=1.0, p_j=0.0, p_cpu_ms=5.0, p_late_ms=1000.0)
    return ev.load_fold(
        path, _profiles(), Overheads(0.05, 0.02, 0.01), prices,
        EnergyModel(p_cpu_w=2.0, e_bit_j=1e-7), (0.1,), 0.05, 64.0, "logistic",
        windows_path=windows_path,
    )  # fmt: skip


@pytest.fixture
def ctx(monkeypatch, fold):  # noqa: F811
    """load_fold reads margins from the cache only (ADR 0030), so warm it first, as E2 does."""
    table, path, _, _ = fold
    (path / "table.npz").write_bytes(b"x")  # as test_committee's ctx (the cache key reads it)
    assert ev.escalation_margins(path, table, path / "w.npz") is not None
    return _load(path, table, monkeypatch, path / "w.npz")


def test_kai_esc_needs_a_warm_cache(monkeypatch, fold) -> None:  # noqa: F811
    table, path, _, _ = fold
    (path / "table.npz").write_bytes(b"x")
    assert _load(path, table, monkeypatch, path / "w.npz").esc is None  # never computed in E3


def test_kai_esc_is_offered_and_runs(ctx) -> None:
    assert ctx.esc is not None
    assert ctx.esc_margin is not None
    k, _ = ctx.esc[0.1]
    assert k >= 1
    assert ev.ESC_POLICY in ev.policies(ctx, _cell(), "fidelity_first")
    (row,) = ev.run_cell(ctx, _cell(), "fidelity_first", "main", 60, 0, (ev.ESC_POLICY,))
    assert 0.0 <= row["rate_escalated"] <= 1.0
    # every window sends r*; escalated ones also send raw
    assert row["bytes"] >= ctx.scored.table.payload_bytes[:, k].min()
    assert row["rate_certified"] + row["rate_uncertified"] + row["rate_deferred"] <= 1.0 + 1e-9


def test_kai_esc_absent_without_windows_path(ctx, fold, monkeypatch) -> None:  # noqa: F811
    table, path, _, _ = fold
    bare = _load(path, table, monkeypatch, None)
    assert bare.esc is None
    assert ev.ESC_POLICY not in ev.policies(bare, _cell(), "fidelity_first")
    assert np.isfinite(ctx.esc_margin[:, 1:]).any()


def test_kai_esc_group_is_offered_with_the_same_r_star(ctx) -> None:
    assert ctx.esc_group is not None
    assert ctx.esc_group[0.1][0] == ctx.esc[0.1][0]
    assert ev.ESC_GROUP_POLICY in ev.policies(ctx, _cell(), "fidelity_first")
    (row,) = ev.run_cell(ctx, _cell(), "fidelity_first", "main", 60, 0, (ev.ESC_GROUP_POLICY,))
    assert 0.0 <= row["rate_escalated"] <= 1.0


def test_kai_esc_group_escalates_everything_with_too_few_calib_units(ctx) -> None:
    t = ctx.scored.table
    assert len(np.unique(t.bearing_id[t.of("calib")])) < np.ceil(1 / 0.1) - 1
    assert ctx.esc_group[0.1][1] == crc.RAW_ONLY
    wl = ctx.workload(60, esc_alpha=0.1, esc_kind="group")
    assert wl.escalate is not None
    assert wl.escalate.all()


def test_kai_esc_group_lambda_is_the_group_crc_on_calib(ctx) -> None:
    t = ctx.scored.table
    units = np.array([f"u{i}" for i in range(len(t.bearing_id))])  # every window its own unit
    t2 = dataclasses.replace(t, bearing_id=units)
    k, _ = ctx.esc[0.1]
    cal = t2.of("calib")
    lam = ev._esc_lambda(t2, ctx.esc_margin, k, 0.1, group=True)
    assert lam != crc.RAW_ONLY
    assert lam == crc.escalation_threshold(
        ctx.esc_margin[cal, k], t2.d[cal, k], 0.1, groups=units[cal]
    )
