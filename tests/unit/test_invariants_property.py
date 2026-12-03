"""Hypothesis properties that make the docs/REVIEW.md invariants executable."""

from __future__ import annotations

import asyncio
import itertools
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from kai.bench import evaluate as ev
from kai.certify import delta as cd
from kai.certify.runtime import Certifier
from kai.contracts import frame as fr
from kai.contracts.schemas import FLAGS
from kai.edge.delta import DeltaGate
from kai.link import framing
from kai.link import traces as tr
from kai.link.des import Scenario, simulate
from kai.select.policies import Static
from toy import toy_model, toy_workload

SET = settings(max_examples=60, deadline=None)

U8, U32, U64 = (st.integers(0, 2**n - 1) for n in (8, 32, 64))
frames = st.builds(
    fr.Frame, U8, st.binary(min_size=4, max_size=4), U32, U64, st.binary(max_size=300)
)


@SET
@given(frames)
def test_frame_round_trip(f: fr.Frame) -> None:
    assert fr.unpack(fr.pack(f)) == f


_BAD = {
    "ts_ns": st.sampled_from([-1, 2**64, -(2**40), 2**70]),
    "window_id": st.sampled_from([-1, 2**32, 2**40]),
    "rep_code": st.sampled_from([-1, 256, 2**20]),
}


@SET
@given(frames, st.sampled_from(list(_BAD)), st.data())
def test_pack_out_of_range_raises_frame_error(f: fr.Frame, field: str, data: st.DataObject) -> None:
    bad = data.draw(_BAD[field])
    with pytest.raises(fr.FrameError):
        fr.pack(replace(f, **{field: bad}))


@SET
@given(frames, st.data())
def test_flipped_byte_raises_frame_error(f: fr.Frame, data: st.DataObject) -> None:
    buf = bytearray(fr.pack(f))
    i = data.draw(st.integers(0, len(buf) - 1))
    buf[i] ^= data.draw(st.integers(1, 255))
    with pytest.raises(fr.FrameError):
        fr.unpack(bytes(buf))


@SET
@given(st.lists(st.integers(0, 3), min_size=1, max_size=200), st.integers(1, 30))
def test_delta_gate_matches_offline_replay(ds: list[int], heartbeat: int) -> None:
    gate = DeltaGate("exact", heartbeat_windows=heartbeat)
    online = np.array([gate.step(d)[0] for d in ds])
    d = np.array(ds, np.int64)
    first = cd.first_mask(np.zeros(len(d), np.int64))  # one unit
    _, offline = cd.replay(d, first, np.zeros((len(d), 4)), tau=-1.0, heartbeat_windows=heartbeat)
    assert (online == offline).all()


_finite = st.floats(0, 1e7, allow_nan=False)


@SET
@given(
    st.floats(0, 50, allow_nan=False),
    st.floats(1e3, 1e6),
    st.floats(0.01, 2.0),
    st.lists(_finite, min_size=2, max_size=6),
)
def test_finish_time_bounded_and_monotone(
    t0: float, bps: float, step_s: float, sizes: list[float]
) -> None:
    trace = tr.Trace("t", step_s, np.array([bps, 0.0, bps / 3, bps * 2]))
    ends = [trace.finish_time(t0, n) for n in sorted(sizes)]
    assert ends[0] >= t0
    assert all(a <= b + 1e-9 for a, b in itertools.pairwise(ends))


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -1.0])
def test_finish_time_rejects_bad_nbytes(bad: float) -> None:
    with pytest.raises(ValueError, match="nbytes"):
        tr.static(1e5).finish_time(0.0, bad)


def _read_reply(data: bytes) -> framing.Reply:
    async def run() -> framing.Reply:
        r = asyncio.StreamReader()
        r.feed_data(data)
        r.feed_eof()
        return await framing.read_reply(r)

    return asyncio.run(run())


@SET
@given(st.binary(max_size=200))
def test_read_reply_decodes_or_frame_error(body: bytes) -> None:
    data = len(body).to_bytes(4, "big") + body
    try:
        reply = _read_reply(data)
    except fr.FrameError:
        return
    assert isinstance(reply, framing.Reply)


MODEL = toy_model()
CERT = Certifier(lam=0.05)
CELL = ev.Cell("static", 1e6, 100.0, 0.0, 8, 0.1)
_SC = Scenario(tr.static(1e5), deadline_ms=100, n_sensors=8)
N = 24
RES = simulate(_SC, toy_workload(np.random.default_rng(5), N), Static(0), CERT, MODEL)


def _bools() -> st.SearchStrategy[np.ndarray]:
    return st.lists(st.booleans(), min_size=N, max_size=N).map(lambda x: np.array(x, bool))


@settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    silent=_bools(),
    disagreed=_bools(),
    certified=_bools(),
    late=_bools(),
    unsent=_bools(),
)
def test_metrics_empty_mask_rates_are_nan_and_sent_excludes_silent(
    silent: np.ndarray,
    disagreed: np.ndarray,
    certified: np.ndarray,
    late: np.ndarray,
    unsent: np.ndarray,
) -> None:
    flag = np.where(certified, FLAGS.index("certified"), FLAGS.index("deferred"))
    rep = np.where(unsent, -1, 0)
    res = replace(RES, silent=silent, disagreed=disagreed, flag=flag, late=late, rep=rep)
    m = ev.metrics(res, CELL, MODEL)
    sent = (rep >= 0) & ~silent
    cert_sent = certified & sent
    for key, mask, vals in (
        ("risk_sent", sent, disagreed),
        ("risk_certified", cert_sent, disagreed),
        ("slo_violation_silent", silent, late),
        ("slo_violation_sent", ~silent, late),
    ):
        if mask.any():
            assert m[key] == pytest.approx(vals[mask].mean()), key
        else:
            assert np.isnan(m[key]), key


@SET
@given(st.integers(1, 40), st.integers(0, 10_000), st.sampled_from([1e3, 1e5]))
def test_des_flags_valid_and_bytes_conserved(n: int, seed: int, bps: float) -> None:
    # shortcut: per-window flag is a single index by construction; check range + byte conservation
    sc = Scenario(tr.static(bps), deadline_ms=100, n_sensors=8)
    res = simulate(sc, toy_workload(np.random.default_rng(seed), n), Static(0), CERT, MODEL)
    assert ((res.flag >= 0) & (res.flag < len(FLAGS))).all()
    assert abs(res.conservation_error) < 1e-6 * max(1.0, res.offered_bytes)
