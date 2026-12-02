"""Exploratory: kai_s1_v0_edge = kai_s1_v0 with column 0 replaced by b14 (f_raw on the edge)."""

from __future__ import annotations

import numpy as np
import pytest
from test_committee import ctx, fold  # noqa: F401  (fixtures)

from kai.bench import evaluate as ev


def _cell() -> ev.Cell:
    return ev.Cell("static", 1e6, 250.0, 0.0, 1, 0.1)


def _rows(ctx, only, n=60):  # noqa: F811
    return {r["policy"]: r for r in ev.run_cell(ctx, _cell(), "fidelity_first", "main", n, 0, only)}


def test_in_main_zoo_only(ctx) -> None:  # noqa: F811
    assert ev.KAI_EDGE_POLICY in ev.policies(ctx, _cell(), "fidelity_first", "main")
    assert ev.KAI_EDGE_POLICY not in ev.policies(ctx, _cell(), "fidelity_first", "ablation")
    assert ev.required_bytes(ctx, ev.KAI_EDGE_POLICY, None) >= ev.required_bytes(  # type: ignore[arg-type]
        ctx,
        "kai_s1_v0",
        None,  # type: ignore[arg-type]
    )


def test_edge_beats_raw_when_it_is_cheapest(ctx) -> None:  # noqa: F811
    """Raw is 2000 B on a 1 Mbit/s link and the edge decision 1 B: the edge column wins."""
    names = (ev.KAI_EDGE_POLICY, ev.EDGE_POLICY, "kai_s1_v0")
    rows = _rows(ctx, names)
    assert set(rows) == set(names)
    cost = {n: rows[n]["bytes"] for n in names}
    assert cost[ev.KAI_EDGE_POLICY] <= cost[ev.EDGE_POLICY] + 1e-9
    assert cost[ev.KAI_EDGE_POLICY] <= cost["kai_s1_v0"] + 1e-9


def test_column_zero_counts_as_d_zero(ctx) -> None:  # noqa: F811
    w = ctx.workload(20, scores="edge")
    assert not w.d[:, 0].any()
    row = _rows(ctx, (ev.KAI_EDGE_POLICY,))[ev.KAI_EDGE_POLICY]
    assert np.isfinite(row["risk_certified_joint"])


def test_other_policies_unchanged(ctx) -> None:  # noqa: F811
    both = _rows(ctx, ("kai_s1_v0", ev.EDGE_POLICY, ev.KAI_EDGE_POLICY))
    alone = _rows(ctx, ("kai_s1_v0", ev.EDGE_POLICY))
    for n, r in alone.items():
        assert r == pytest.approx(both[n]) or all(
            (a == b) or (isinstance(a, float) and np.isnan(a) and np.isnan(b))
            for a, b in zip(r.values(), both[n].values(), strict=True)
        )
