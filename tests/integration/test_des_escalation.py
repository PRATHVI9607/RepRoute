"""Escalation to raw in the DES (ADR 0030): the cloud asks for the window again as raw."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest

from kai.bench import evaluate as ev
from kai.certify.runtime import Certifier
from kai.contracts.frame import OVERHEAD_BYTES
from kai.contracts.schemas import FLAGS
from kai.link import traces as tr
from kai.link.des import Scenario, simulate
from kai.select.policies import Static
from toy import toy_model, toy_workload

MODEL = toy_model()
CHEAP = 3  # features: 128 B
B_CHEAP, B_RAW = 128, 2048
RATE = 1e6


def _run(escalate, deadline_ms=500.0, n=4):
    work = replace(toy_workload(np.random.default_rng(0), n), escalate=escalate)
    sc = Scenario(tr.static(RATE), deadline_ms=deadline_ms, rtt_ms=20.0, window_period_ms=1000.0)
    return simulate(sc, work, Static(CHEAP), Certifier(lam=0.05), MODEL)


def _one(deadline_ms=500.0):
    return _run(np.array([True, False, False, False]), deadline_ms)


def test_escalate_none_is_identical_to_all_false() -> None:
    a, b = _run(None), _run(np.zeros(4, bool))
    for f in fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y), err_msg=f.name)
    assert not a.escalated.any()


def test_escalated_window_pays_both_frames_and_one_extra_round_trip() -> None:
    base, res = _run(None), _one()
    assert res.wire_bytes[0] == B_CHEAP + B_RAW + 2 * OVERHEAD_BYTES
    assert res.wire_bytes[1] == base.wire_bytes[1]
    raw_tx_ms = (B_RAW + OVERHEAD_BYTES) * 8 / RATE * 1000
    assert res.latency_ms[0] >= base.latency_ms[0] + 20.0 + raw_tx_ms
    assert not res.disagreed[0]
    assert res.escalated.tolist() == [True, False, False, False]
    assert not res.late[0]
    assert res.flag[0] == base.flag[0]
    assert abs(res.conservation_error) < 1e-6


def test_tight_deadline_makes_the_escalated_window_uncertified_and_late() -> None:
    res = _one(deadline_ms=30.0)
    assert res.flag[0] == FLAGS.index("uncertified")
    assert res.late[0]
    assert not res.disagreed[0]
    assert abs(res.conservation_error) < 1e-6


def test_metrics_report_the_escalation_rate() -> None:
    cell = ev.Cell("static", RATE, 30.0, 0.0, 1, 0.05)
    m = ev.metrics(_one(30.0), cell, MODEL)
    assert m["rate_escalated"] == pytest.approx(0.25)
    assert m["rate_escalated_late"] == pytest.approx(0.25)
    assert ev.metrics(_run(None), cell, MODEL)["rate_escalated"] == 0.0
