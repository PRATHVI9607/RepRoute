"""ADR 0030 (exploratory): the kai_esc policy in the E3/E5 zoo."""

from __future__ import annotations

import numpy as np
import pytest
from test_committee import _profiles, fold  # noqa: F401  (fixtures)

from kai.bench import evaluate as ev
from kai.bench.calibrate import Scored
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
