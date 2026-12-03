"""ADR 0033 (exploratory): silent windows in the DES, and b14_delta / kai_cdc on a fold."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from test_committee import ctx, fold  # noqa: F401  (fixtures)

from kai.bench import evaluate as ev
from kai.certify.runtime import Certifier
from kai.link import traces as tr
from kai.link.des import Scenario, _settle_silent, simulate
from kai.select.policies import Static
from toy import toy_model, toy_workload

MODEL = toy_model()


def _run(silent, n=8, bps=1e6, deadline=200.0):
    work = toy_workload(np.random.default_rng(0), n)
    work.d[:, 0] = False
    work = replace(work, silent=np.asarray(silent, bool))
    scen = Scenario(tr.static(bps), deadline_ms=deadline, rtt_ms=20)
    return work, simulate(scen, work, Static(0), Certifier(lam=0.05), MODEL)


def test_silent_windows_put_nothing_on_the_link_and_agree() -> None:
    silent = [False, True, True, False, True, True, True, False]
    _, res = _run(silent)
    s = np.array(silent)
    assert (res.wire_bytes[s] == 0).all()
    assert (res.wire_bytes[~s] > 0).all()
    assert not res.disagreed.any()
    assert not res.audited[s].any()
    assert res.silent is not None
    assert res.silent.tolist() == silent


def test_silent_window_after_a_delayed_frame_inherits_its_lateness() -> None:
    # a raw frame takes ~170 ms at 100 kbit/s: late against a 100 ms deadline
    _, res = _run([False, True, True], n=3, bps=1e5, deadline=100.0)
    assert res.late[0]
    assert res.latency_ms[2] <= res.latency_ms[1] <= res.latency_ms[0]  # same frame, later arrival
    assert res.late[1] == (res.latency_ms[1] > 100.0)
    assert res.late[1]  # arrivals are a few ms apart: it still waits for the late frame


def test_silent_latency_rule_by_hand() -> None:
    _, res = _run([True, False, True, True, False, True], n=6)
    res.latency_ms[:] = [0.0, 100.0, 0.0, 0.0, np.nan, 0.0]
    arrived = np.arange(6) * 0.04
    _settle_silent(res, np.array([True, False, True, True, False, True]), arrived, 90.0)
    assert res.latency_ms[0] == 0.0
    assert not res.late[0]  # no earlier frame
    assert res.latency_ms[2] == pytest.approx(60.0)  # frame 1 lands at 140 ms, window 2 came at 80
    assert res.latency_ms[3] == pytest.approx(20.0)
    assert not res.late[2]
    assert not res.late[3]
    assert np.isnan(res.latency_ms[5])
    assert res.late[5]  # the frame behind it never landed


@pytest.fixture
def dctx(ctx):  # noqa: F811
    return replace(ctx, **ev.delta_state(ctx.scored.table, ctx_alphas(ctx)))


def ctx_alphas(c) -> tuple[float, ...]:
    return tuple(c.lambdas)


def test_delta_state_is_lazy(ctx) -> None:  # noqa: F811
    assert ctx.delta_silent is None


def test_both_policies_run_on_the_fixture_fold(dctx) -> None:
    ctx = dctx  # noqa: F811
    cell = ev.Cell("static", 1e6, 250.0, 0.0, 1, 0.1)
    names = (ev.EDGE_POLICY, ev.DELTA_POLICY, ev.CDC_POLICY)
    assert ev.DELTA_POLICY not in ev.policies(ctx, cell, "fidelity_first", "main")
    assert set(names) <= set(ev.policies(ctx, cell, "fidelity_first", "delta"))
    rows = {r["policy"]: r for r in ev.run_cell(ctx, cell, "fidelity_first", "delta", 60, 0, names)}
    assert set(rows) == set(names)
    assert rows[ev.DELTA_POLICY]["risk_all"] == 0.0
    assert rows[ev.CDC_POLICY]["bytes"] <= rows[ev.DELTA_POLICY]["bytes"] + 1e-9
    assert rows[ev.DELTA_POLICY]["bytes"] <= rows[ev.EDGE_POLICY]["bytes"] + 1e-9
    assert "rate_silent" not in rows[ev.EDGE_POLICY]


def test_stream_block_is_contiguous_and_starts_with_a_frame(dctx) -> None:
    ctx = dctx  # noqa: F811
    t = ctx.scored.table
    idx = ev.stream_block(t, "test", 30, 3)
    w = ctx.workload(30, stream=True, seed=3, silent_of="delta")
    assert w.silent is not None
    assert not w.silent[0]
    same = t.bearing_id[idx][1:] == t.bearing_id[idx][:-1]
    assert (np.diff(t.window_id[idx])[same] > 0).all()
