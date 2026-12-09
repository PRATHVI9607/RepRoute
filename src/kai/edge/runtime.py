"""Edge runtime loop (PRD §5.1): probe → predict → safe set → select → encode ONE → send.

numpy + onnxruntime only. Latency is measured on the edge clock: a window's end-to-end latency is
`ack received - window arrival - RTT/2` (the reply's return trip is not part of the uplink path).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import ssl as ssl_mod
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import msgpack
import numpy as np
import onnxruntime as ort
import psutil

from kai.certify.aci import AdaptiveLambda, AuditSampler
from kai.certify.drift import DriftMonitor
from kai.certify.probe import probe
from kai.certify.runtime import Certifier
from kai.contracts import frame as fr
from kai.contracts.decision_trace import DecisionTraceWriter, TraceProvenance
from kai.contracts.representation import REP_CODES
from kai.contracts.schemas import EnergyModel, Prices, Variant
from kai.edge.bundle import Bundle
from kai.edge.delta import DELTA_MODES, DeltaGate, DeltaMode
from kai.link.framing import DECISION_CODE, PING_CODE, read_reply
from kai.link.tls import CLOUD_NAME
from kai.link.traces import HarmonicMeanEstimator
from kai.select.base import NO_REP, Decision, Mission, Selector, Window
from kai.select.cost import CostModel, Profiles, State
from kai.select.policies import CascadeSafe, GreedySafe, MpcSafe

# "b14": f_raw runs on the edge and only its decision is sent (ADR 0031, 0033)
SELECTOR_NAMES = ("s1_greedy_safe", "s2_mpc_safe", "s1_cascade", "b14")
SPIN_S = 2e-3  # the last stretch of a pacing wait yields instead of trusting a ~1 ms timer
logger = logging.getLogger(__name__)


def _now_s() -> float:
    return time.perf_counter_ns() / 1e9


async def _wait_until(t_s: float) -> None:
    """Sleep until `t_s` (perf-counter seconds) without blocking the event loop.

    asyncio timers fire up to ~1 ms late, so the bulk is a timer and the final `SPIN_S` is a
    yielding spin: the reply reader keeps running and the wait stays sub-millisecond precise.
    """
    while (left_s := t_s - _now_s()) > 0:
        await asyncio.sleep(left_s - SPIN_S if left_s > SPIN_S else 0)


def _validate_selector(selector: str) -> None:
    """Fail closed: a typo must not silently run a different policy."""
    if selector not in SELECTOR_NAMES:
        expected = ", ".join(repr(name) for name in SELECTOR_NAMES)
        raise ValueError(f"unknown selector {selector!r}; expected one of {expected}")


class EdgeLinkError(ConnectionError):
    """The link to the cloud could not be (re)established, or was lost during a run."""


def _validate_ranges(cfg: EdgeConfig) -> None:
    """Fail loud at start: a nonsense value must not surface as a late, obscure crash."""
    checks = (
        (0.0 < cfg.alpha < 1.0, "alpha must be in (0, 1)"),
        (cfg.deadline_ms > 0, "deadline_ms must be > 0"),
        (cfg.late_cap_factor >= 1.0, "late_cap_factor must be >= 1"),
        (cfg.period_ms > 0, "period_ms must be > 0"),
        (cfg.load is None or 0.0 <= cfg.load <= 1.0, "load must be None or in [0, 1]"),
        (0.0 <= cfg.p_audit <= 1.0, "p_audit must be in [0, 1]"),
        (cfg.shape_bps is None or cfg.shape_bps > 0, "shape_bps must be None or > 0"),
        (cfg.initial_bps > 0, "initial_bps must be > 0"),
        (cfg.defer_buffer_windows >= 1, "defer_buffer_windows must be >= 1"),
        (cfg.probe_s > 0, "probe_s must be > 0"),
        (cfg.heartbeat_windows >= 1, "heartbeat_windows must be >= 1"),
    )
    bad = [msg for ok, msg in checks if not ok]
    if bad:
        raise ValueError("invalid EdgeConfig: " + "; ".join(bad))


@dataclass(frozen=True)
class EdgeConfig:
    alpha: float = 0.05
    variant: Variant = "v0"
    selector: str = "s1_greedy_safe"  # one of SELECTOR_NAMES
    mission: Mission = "fidelity_first"
    deadline_ms: float = 250.0
    late_cap_factor: float = 10.0  # certified_late sends only if deliverable within cap·D
    period_ms: float = 64.0
    load: float | None = None  # None → measure with psutil
    p_audit: float = 0.0
    use_aci: bool = False
    use_drift: bool = False
    shape_bps: float | None = None  # app-level pacing for loopback runs without tc/netem
    initial_bps: float = 1e6
    defer_buffer_windows: int = 256  # store-and-forward capacity (ladder step 2)
    probe_s: float = 1.0  # an idle link forwards one cached window this often to re-measure itself
    seed: int = 0
    delta: DeltaMode = "off"  # ADR 0033: send on change (exact) / certified suppression (cdc)
    heartbeat_windows: int = 20
    tau: float | None = None  # cdc threshold; None → the bundle's τ̂ for `alpha`

    def __post_init__(self) -> None:
        _validate_selector(self.selector)
        _validate_ranges(self)
        if self.delta not in DELTA_MODES:
            raise ValueError(f"unknown delta mode {self.delta!r}; expected one of {DELTA_MODES}")
        if self.delta != "off" and self.selector != "b14":
            raise ValueError("delta coding needs the edge decision: selector='b14'")
        if self.selector == "s1_cascade" and (self.use_aci or self.use_drift):
            raise ValueError("the cascade certificate supports neither ACI nor the drift monitor")


MIN_SAMPLE_BYTES = 1000  # smaller frames cannot measure throughput (see `Edge._acks`)


def _f_raw_session(bundle: Bundle) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(
        (bundle.path / "f_raw.onnx").read_bytes(), opts, providers=["CPUExecutionProvider"]
    )


def delta_gate(bundle: Bundle, cfg: EdgeConfig) -> DeltaGate:
    """The send-on-change gate of this run; refuses a cdc run the bundle cannot support."""
    model, tau = bundle.delta, cfg.tau
    if cfg.delta == "cdc":
        if model is None:
            raise ValueError("this bundle has no persistence weights (delta.json): rebuild it")
        if tau is None and cfg.alpha not in model.tau:
            raise ValueError(f"delta.json is calibrated for α in {sorted(model.tau)}")
        tau = model.tau[cfg.alpha] if tau is None else tau
    return DeltaGate(cfg.delta, cfg.heartbeat_windows, -1.0 if tau is None else tau, model)


class NeedsBundleError(RuntimeError):
    """The cloud holds no head for a contract hash this edge is sending."""


def build_certifier(bundle: Bundle, cfg: EdgeConfig) -> Certifier:
    _validate_selector(cfg.selector)
    drift = DriftMonitor(bundle.phi_ref) if cfg.use_drift else None
    if cfg.selector == "s1_cascade":
        if bundle.cascade is None:
            raise ValueError("this bundle predates the cascade (ADR 0011): rebuild it")
        if cfg.alpha not in bundle.cascade:
            raise ValueError(
                f"the bundle's cascade is calibrated for α in {sorted(bundle.cascade)}"
            )
        # ACI re-reads thresholds calibrated on the plain scores; drift needs the probe on every
        # window, which the cascade skips
        if cfg.use_aci or cfg.use_drift:
            raise ValueError("the cascade certificate supports neither ACI nor the drift monitor")
        prior, cascade_lam = bundle.cascade[cfg.alpha]
        return Certifier(cascade_lam, prior=prior)
    entry = bundle.lambdas.get(cfg.variant, cfg.alpha)
    lam = (
        np.array([entry.lam_per_rep[r] for r in bundle.manifest.rep_ids])
        if entry.lam_per_rep is not None
        else entry.lam
    )
    assert lam is not None
    aci = AdaptiveLambda(bundle.calib_m, cfg.alpha) if cfg.use_aci else None
    return Certifier(lam, aci, drift)


def build_selector(
    bundle: Bundle, cfg: EdgeConfig, prices: Prices, energy: EnergyModel
) -> Selector:
    _validate_selector(cfg.selector)
    plan = CostModel(Profiles.from_list(bundle.profiles), bundle.overheads, energy, prices)
    if cfg.selector == "s1_greedy_safe":
        return GreedySafe(
            plan, cfg.mission, deadline_nominal_ms=cfg.deadline_ms,
            late_cap_factor=cfg.late_cap_factor,
        )  # fmt: skip
    if cfg.selector == "s2_mpc_safe":
        return MpcSafe(plan, cfg.period_ms, mission=cfg.mission)
    if cfg.selector == "s1_cascade":
        return CascadeSafe(plan, cfg.mission)
    raise ValueError(f"selector {cfg.selector!r} has no implementation")


class Edge:
    def __init__(
        self,
        bundle: Bundle,
        cfg: EdgeConfig,
        selector: Selector | None,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        trace_writer: DecisionTraceWriter | None = None,
        retain_records: bool = True,
    ) -> None:
        self.bundle, self.cfg, self.selector = bundle, cfg, selector
        self.reader, self.writer = reader, writer
        self.trace_writer = trace_writer
        self.retain_records = retain_records
        self._trace_pending: set[int] = set()
        self.certifier = None if cfg.selector == "b14" else build_certifier(bundle, cfg)
        self.audit = AuditSampler(cfg.p_audit, np.random.default_rng([cfg.seed, 7]))
        self.est = HarmonicMeanEstimator(cfg.initial_bps)
        self.rtt_ms = 0.0
        self.backlog = 0.0  # bytes sent and not yet acknowledged
        self._in_flight: deque[tuple[int, int, float, int]] = (
            deque()
        )  # (window, rep_code, t_send, bytes)
        self._last_ack = _now_s()  # no ack yet: the probe clock starts at construction
        self._pace_free_at = 0.0
        # shaped frames wait for the pacer in a sender task, not in the edge loop (ADR 0028 §13)
        self._tx: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue()
        self._deferred: deque[tuple[int, np.ndarray]] = deque()
        self.records: dict[int, dict] = {}
        self.needs_bundle = False
        self._free = np.zeros(0, dtype=bool)  # the cascade's free set of the current window
        if cfg.selector == "b14" and trace_writer is not None:
            raise ValueError("the b14 edge decision has no decision trace")
        self._f_raw = _f_raw_session(bundle) if cfg.selector == "b14" else None
        self._gate = delta_gate(bundle, cfg) if cfg.selector == "b14" else None

    # --- transport --------------------------------------------------------------------------
    async def _send(self, window_id: int, rep_code: int, chash: bytes, payload: bytes) -> float:
        """Queue (shaped) or write (unshaped) one frame; returns its token-bucket delay.

        With `shape_bps` the frame's slot on the emulated uplink is reserved here, but the wait
        for it happens in `_sender`, so edge compute and transmission overlap as in kai.link.des.
        The returned delay is informational (`pace_ms`); the caller does not wait for it.
        The frame is stamped when its serialization starts, not when it is released: goodput
        samples and `_backlog_seen` measure from that moment (ADR 0013, addendum). `_in_flight`
        and `backlog` count it from the enqueue, in the order the sender writes.
        """
        buf = fr.pack(fr.Frame(rep_code, chash, window_id, time.time_ns(), payload))
        pace_s = 0.0
        t_start = _now_s()
        if self.cfg.shape_bps:  # token-bucket pacing: emulate a rate-limited uplink in-process
            now = t_start
            t_start = max(now, self._pace_free_at)
            self._pace_free_at = t_start + len(buf) * 8.0 / self.cfg.shape_bps
            pace_s = max(0.0, self._pace_free_at - now)
            self._tx.put_nowait((self._pace_free_at, buf))
        else:
            self.writer.write(buf)
            await self.writer.drain()  # backpressure: a slow cloud must not grow the buffer
        self.backlog += len(buf)
        self._in_flight.append((window_id, rep_code, t_start, len(buf)))
        return pace_s

    async def _sender(self) -> None:
        """Release queued frames when their serialization time has elapsed (`_wait_until`, not a
        plain asyncio timer: its ~1 ms tick would add an offset the DES does not model)."""
        while True:
            release_s, buf = await self._tx.get()
            await _wait_until(release_s)
            self.writer.write(buf)
            await self.writer.drain()
            self._tx.task_done()

    async def measure_rtt(self, samples: int = 5) -> float:
        rtts = []
        for _ in range(samples + 1):  # the first ping warms the connection and is discarded
            t0 = time.perf_counter_ns()
            self.writer.write(fr.pack(fr.Frame(PING_CODE, b"\0\0\0\0", 0, 0, b"")))
            await self.writer.drain()
            await read_reply(self.reader)
            rtts.append((time.perf_counter_ns() - t0) / 1e6)
        self.rtt_ms = float(min(rtts[1:]))
        return self.rtt_ms

    async def _acks(self) -> None:
        """Consume cloud replies: latency, goodput samples, audit feedback."""
        while True:
            try:
                reply = await read_reply(self.reader)
            except (asyncio.IncompleteReadError, ConnectionResetError):
                return
            now = _now_s()
            window_id, rep_code, t_send, nbytes = self._in_flight.popleft()
            self.backlog -= nbytes
            # Goodput sample. A frame sent into an idle link is acknowledged one round trip after
            # its last byte left, so the round trip is removed; a queued frame is acknowledged one
            # transmission time after its predecessor. Tiny frames finish in less than the timing
            # noise and would only measure the delay, so they do not produce a sample.
            if t_send >= self._last_ack:
                # the ack also waited for the cloud's decode + head: not link time (ADR 0019)
                elapsed = now - t_send - self.rtt_ms / 1000.0 - reply.cloud_ms / 1000.0
            else:
                elapsed = now - self._last_ack
            if nbytes >= MIN_SAMPLE_BYTES and elapsed > 1e-4:
                self.est.add(nbytes * 8.0 / elapsed)
            self._last_ack = now
            if reply.status == "NEEDS_BUNDLE":
                self.needs_bundle = True
                continue
            rec = self.records[window_id]
            if reply.status == "STALE":  # the cloud holds a newer decision and ignored this frame
                rec["stale"] = True
                continue
            if reply.status != "OK":  # the cloud could not decode it: no decision, no latency
                rec["cloud_error"] = reply.status
                continue
            if rep_code == rec["rep_code"]:  # the live frame (not the audit copy)
                rec["latency_ms"] = (now - rec["t_arrive"]) * 1000.0 - self.rtt_ms / 2.0
                rec["decision"] = reply.decision
                rec["cloud_ms"] = reply.cloud_ms
                # raw agrees with itself, once acked (des)
                if rec.pop("agree_pending", False) and self.certifier is not None:
                    self.certifier.feedback(False)
            if reply.disagreed >= 0:
                rec["disagreed"] = reply.disagreed
                # the certificate covers certified decisions only (kai.link.des)
                if rec["flag"] == "certified" and self.certifier is not None:
                    self.certifier.feedback(bool(reply.disagreed))

    # --- the loop ---------------------------------------------------------------------------
    def _link_recovered(self, raw_wire_bytes: float) -> bool:
        """Forward cached raw only if it fits between two arrivals, or as a periodic probe."""
        fits = raw_wire_bytes * 8000.0 / self.est.last_bps <= self.cfg.period_ms
        return fits or _now_s() - self._last_ack >= self.cfg.probe_s

    def _backlog_seen(self) -> float:
        """Unacknowledged bytes minus the estimated progress of the frame currently on the wire."""
        if not self._in_flight:
            return 0.0
        _, _, t_send, nbytes = self._in_flight[0]
        elapsed = _now_s() - max(t_send, self._last_ack)
        return self.backlog - min(nbytes, self.est.bps * max(elapsed, 0.0) / 8.0)

    def _load(self) -> float:
        if self.cfg.load is not None:
            return self.cfg.load
        # the core the edge runs on: an all-core mean hides it, and the first call returns 0.0
        core = psutil.Process().cpu_num()
        return min(psutil.cpu_percent(None, percpu=True)[core] / 100.0, 0.95)

    async def run_b14(self, windows: np.ndarray, window_ids: np.ndarray) -> list[dict]:
        """b14 (f_raw on the edge) with optional send-on-change (ADR 0033). A frame carries the
        decision byte; its window_id is the sequence number. Per window the record holds `f_raw`,
        `sent`, `held` (what the cloud holds after it) and `eff_latency_ms`: a silent window is
        served by the frame of the last sending window, so its latency is that frame's completion
        minus its own arrival, floored at 0 (None if that frame never arrived). One run is one
        unit: neither the gate nor the cloud's held decision resets inside a run (`run_edge`
        checks this)."""
        assert self._f_raw is not None
        assert self._gate is not None
        cfg, gate = self.cfg, self._gate
        await self.measure_rtt()
        acks = asyncio.create_task(self._acks())
        sender = asyncio.create_task(self._sender())
        period_s = cfg.period_ms / 1000.0
        t_start = self._last_ack = _now_s()
        try:
            for n, (x, wid) in enumerate(zip(windows, window_ids.tolist(), strict=True)):
                t_arrive = t_start + n * period_s
                await asyncio.sleep(max(0.0, t_arrive - _now_s()))
                t_work = _now_s()
                raw = self.bundle.reps[0]  # the cloud's input to f_raw: int16 round trip, scaled
                xf = raw.decode_for_head(raw.encode(x))[None, None, :].astype(np.float32)
                logits = self._f_raw.run(None, {"x": xf})[0]
                d = int(logits[0].argmax())
                send, score = gate.step(d)
                rec = {
                    "window_id": wid, "t_arrive": t_arrive, "f_raw": d, "sent": send,
                    "persistence": score, "rep_code": -1, "bytes": 0, "pace_ms": 0.0,
                    "flag": "certified", "payload_bytes": None, "live_wire_bytes": None,
                }  # fmt: skip
                self.records[wid] = rec
                if send:
                    rec["rep_code"], rec["payload_bytes"] = DECISION_CODE, 1
                    rec["live_wire_bytes"] = rec["bytes"] = 1 + fr.OVERHEAD_BYTES
                    rec["pace_ms"] = await self._send(wid, DECISION_CODE, b"\0" * 4, bytes([d]))
                    rec["pace_ms"] *= 1e3
                rec["edge_ms"] = (_now_s() - t_work) * 1000.0
            await self._flush_tx(sender)
            await self._drain(acks)
        finally:
            sender.cancel()
            await self._close(acks)
        return self._with_held(window_ids)

    def _with_held(self, window_ids: np.ndarray) -> list[dict]:
        held, last = -1, None  # what the cloud holds; the last sending window's record
        out = []
        for w in window_ids.tolist():
            rec = self.records[w]
            if rec["sent"]:
                last = rec
                if "decision" in rec:  # delivered: the cloud's own reply
                    held = rec["decision"]
            rec["held"] = held
            rec["eff_latency_ms"] = (
                max(0.0, last["t_arrive"] + last["latency_ms"] / 1e3 - rec["t_arrive"]) * 1e3
                if last is not None and "latency_ms" in last and not rec["sent"]
                else rec.get("latency_ms")
                if rec["sent"]
                else None
            )
            rec["late"] = (
                rec["eff_latency_ms"] is None or rec["eff_latency_ms"] > self.cfg.deadline_ms
            )
            out.append(rec)
        return out

    async def run(self, windows: np.ndarray, window_ids: np.ndarray) -> list[dict]:  # noqa: PLR0912, PLR0915
        if self.cfg.selector == "b14":
            return await self.run_b14(windows, window_ids)
        psutil.cpu_percent(None, percpu=True)  # prime: the first reading would be 0.0
        await self.measure_rtt()
        acks = asyncio.create_task(self._acks())
        sender = asyncio.create_task(self._sender())
        reps = self.bundle.reps
        chash = [bytes.fromhex(r.contract_hash()) for r in reps]

        async def send_rep(wid: int, k: int, x: np.ndarray, live: bool) -> None:
            payload = reps[k].encode(x)
            rec = self.records[wid]
            if live:
                rec["rep_code"] = REP_CODES[reps[k].rep_id]
                rec["payload_bytes"] = len(payload)
                rec["live_wire_bytes"] = len(payload) + fr.OVERHEAD_BYTES
            rec["bytes"] += len(payload) + fr.OVERHEAD_BYTES
            rec["pace_ms"] += (
                await self._send(wid, REP_CODES[reps[k].rep_id], chash[k], payload) * 1e3
            )

        raw_wire = reps[0].size_model().q95_bytes + fr.OVERHEAD_BYTES
        period_s = self.cfg.period_ms / 1000.0
        t_start = _now_s()
        self._last_ack = t_start
        try:
            for n, (x, wid) in enumerate(zip(windows, window_ids.tolist(), strict=True)):
                t_arrive = t_start + n * period_s  # scheduled arrival: the loop may wake late
                await asyncio.sleep(max(0.0, t_arrive - _now_s()))
                if self.needs_bundle:
                    break
                if self._deferred and self.backlog == 0 and self._link_recovered(raw_wire):
                    old_wid, old_x = self._deferred.popleft()
                    await send_rep(old_wid, 0, old_x, live=True)
                t_work = _now_s()
                state = State(
                    bandwidth_bps=self.est.bps,
                    rtt_ms=self.rtt_ms,
                    backlog_bytes=self._backlog_seen(),
                    load=self._load(),
                    # time already spent since arrival is gone from the budget (kai.link.des)
                    deadline_ms=self.cfg.deadline_ms - (t_work - t_arrive) * 1000.0,
                )
                dec, safe, predictor_scores = self._decide(x, state)
                decide_s = _now_s() - t_work
                rec = {
                    "window_id": wid, "t_arrive": t_arrive, "rep": dec.rep, "flag": dec.flag,
                    "rep_code": -1, "bytes": 0, "pace_ms": 0.0, "audited": False,
                    "bandwidth_bps": state.bandwidth_bps,
                    "backlog_bytes": state.backlog_bytes, "rtt_ms": state.rtt_ms,
                    "load": state.load, "deadline_ms": state.deadline_ms,
                    "safe": safe.tolist(),
                    "probed": safe is not self._free,
                    "predictor_scores": (
                        predictor_scores.tolist() if predictor_scores is not None else None
                    ),
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "payload_bytes": None, "live_wire_bytes": None,
                }  # fmt: skip
                self.records[wid] = rec
                if self.trace_writer is not None:
                    self._trace_pending.add(wid)
                t_send = _now_s()  # bookkeeping above is not edge compute: time decide + send only
                if dec.rep != NO_REP:
                    # select-then-encode: one encoder runs
                    await send_rep(wid, dec.rep, x, live=True)
                    if self.audit.should_audit():
                        if dec.rep != 0:
                            rec["audited"] = True
                            await send_rep(wid, 0, x, live=False)
                        elif dec.flag == "certified":
                            # raw agrees with itself: fed when its ack arrives (kai.link.des)
                            rec["agree_pending"] = True
                elif dec.flag == "deferred":
                    if len(self._deferred) >= self.cfg.defer_buffer_windows:
                        dropped_wid, _ = self._deferred.popleft()  # buffer full: drop the oldest
                        self.records[dropped_wid]["flag"] = "dropped"
                    self._deferred.append((wid, x))
                # shortcut: encoding runs inside the event loop, so it can delay the sender by at
                # most one encode; move it to a thread if encodes grow past ~1 ms
                rec["edge_ms"] = (
                    decide_s + _now_s() - t_send
                ) * 1000.0  # nothing waits for the pacer
            await self._flush_tx(sender)
            await self._drain(acks)
            self._flush_completed_traces()
        finally:
            sender.cancel()
            await self._close(acks)
            self._flush_completed_traces(include_deferred=True)  # also when the run failed
        if not self.retain_records:
            return []
        return [self.records[w] for w in window_ids.tolist() if w in self.records]

    def _decide(
        self, x: np.ndarray, state: State
    ) -> tuple[Decision, np.ndarray, np.ndarray | None]:
        """Select-then-encode. A cascade serves the window from its free set when it can, and
        only then pays for the probe and the predictor (ADR 0011)."""
        assert self.certifier is not None  # b14 never decides here
        assert self.selector is not None
        pre = getattr(self.selector, "select_without_scores", None)
        if pre is not None:
            self._free = self.certifier.free_set(len(self.bundle.reps))
            dec = pre(self._free, state)
            if dec is not None:
                return dec, self._free, None
        phi = probe(x)
        ghat = self.bundle.predictor.predict(phi)
        safe = self.certifier.safe_set(ghat, phi)
        return self.selector.select(Window(safe, ghat, phi), state), safe, ghat

    def _flush_completed_traces(self, include_deferred: bool = False) -> None:
        if self.trace_writer is None:
            return
        for wid in tuple(self._trace_pending):
            rec = self.records[wid]
            if not include_deferred and any(item[0] == wid for item in self._in_flight):
                continue
            if (
                not include_deferred
                and rec.get("flag") == "deferred"
                and rec.get("rep_code", -1) < 0
            ):
                continue
            self.trace_writer.write_window(self._trace_record(rec))
            self._trace_pending.remove(wid)
            if not self.retain_records:
                del self.records[wid]

    def _trace_record(self, rec: dict) -> dict:
        assert self.trace_writer is not None
        reps = self.bundle.reps
        scores = rec.get("predictor_scores")
        safe = rec.get("safe") or []
        candidates = [
            {
                "representation_id": rep.rep_id,
                "predictor_score": float(scores[i])
                if scores is not None and i < len(scores) and math.isfinite(float(scores[i]))
                else None,
                "eligible": bool(safe[i]) if i < len(safe) else False,
            }
            for i, rep in enumerate(reps)
        ]
        selected_code = rec.get("rep_code", -1)
        selected_rep = next(
            (rep.rep_id for rep in reps if REP_CODES.get(rep.rep_id) == selected_code), None
        )
        threshold = self.certifier.threshold if self.certifier is not None else None
        if isinstance(threshold, np.ndarray):
            threshold_value: float | list[float | None] | None = [
                float(v) if math.isfinite(float(v)) else None for v in threshold
            ]
        else:
            threshold_value = (
                float(threshold) if threshold is not None and np.isfinite(threshold) else None
            )
        transmission_status = (
            "delivered"
            if "latency_ms" in rec
            else "error"
            if rec.get("cloud_error")
            else "deferred"
            if rec.get("flag") == "deferred"
            else "dropped"
            if rec.get("flag") == "dropped"
            else "not_sent"
        )
        provenance = self.trace_writer.provenance
        return {
            "window_id": int(rec["window_id"]),
            "timestamp_utc": rec["timestamp_utc"],
            "dataset_id": provenance.dataset_id,
            "experiment_id": provenance.experiment_id,
            "fold": provenance.fold,
            "repeat": provenance.repeat,
            "seed": provenance.seed,
            "git_sha": provenance.git_sha,
            "config_hash": provenance.config_hash,
            "reference_prediction": None,
            "candidates": candidates,
            "certification": {
                "variant": "cascade" if self.cfg.selector == "s1_cascade" else self.cfg.variant,
                "alpha": self.cfg.alpha,
                "threshold": threshold_value,
                "safe_representation_ids": [
                    item["representation_id"] for item in candidates if item["eligible"]
                ],
                "outcome": rec.get("flag"),
                "status": "recorded",
            },
            "cost_evaluation": {
                "bandwidth_bps": rec.get("bandwidth_bps"),
                "rtt_ms": rec.get("rtt_ms"),
                "backlog_bytes": rec.get("backlog_bytes"),
                "deadline_ms": rec.get("deadline_ms"),
                "edge_load": rec.get("load"),
                "estimated_transmission_cost": None,
                "unavailable_reason": "The selector does not expose its per-candidate cost vector.",
            },
            "selection": {
                "policy": self.cfg.selector,
                "selected_representation_id": selected_rep,
                "status": rec.get("flag"),
                "reason": None,
                "probed": bool(rec.get("probed")),
                "probe_rate": None,
            },
            "encoding": {
                "payload_bytes": rec.get("payload_bytes"),
                "frame_overhead_bytes": fr.OVERHEAD_BYTES
                if rec.get("payload_bytes") is not None
                else None,
                "edge_time_ms": rec.get("edge_ms"),
            },
            "transmission": {
                "status": transmission_status,
                "wire_bytes": rec.get("live_wire_bytes"),
                "total_wire_bytes_including_audit": rec.get("bytes"),
                "pace_ms": rec.get("pace_ms"),
                "latency_ms": rec.get("latency_ms"),
                "error": rec.get("cloud_error"),
            },
            "cloud": {
                "frame_validation": "accepted" if "decision" in rec else "unavailable",
                "decode_status": "decoded" if "decision" in rec else rec.get("cloud_error"),
                "prediction": rec.get("decision"),
                "processing_ms": rec.get("cloud_ms"),
                "measured_head_ms": rec.get("measured_cloud_head_ms"),
                "reference_disagreement": rec.get("disagreed"),
                "audit_status": "recorded" if "disagreed" in rec else "not audited or not returned",
            },
        }

    async def _flush_tx(self, sender: asyncio.Task[None]) -> None:
        """Wait for shaped frames still queued; a dead sender must not hang the join."""
        joined = asyncio.create_task(self._tx.join())
        await asyncio.wait({joined, sender}, return_when=asyncio.FIRST_COMPLETED)
        if sender.done():
            joined.cancel()
            sender.result()  # re-raise what the sender hit

    async def _drain(self, acks: asyncio.Task[None]) -> None:
        """Wait for outstanding replies; raise what the reply reader hit."""
        deadline = _now_s() + 5.0 + self.cfg.deadline_ms / 1000.0
        while self._in_flight and not acks.done() and not self.needs_bundle:
            if _now_s() >= deadline:
                break
            await asyncio.sleep(0.01)
        if acks.done():
            acks.result()  # the reply reader died: raise its error instead of losing it
        if self.needs_bundle:
            raise NeedsBundleError("cloud replied NEEDS_BUNDLE: edge and cloud bundles differ")
        if self._in_flight:
            why = "the cloud closed the stream" if acks.done() else "the drain timed out"
            logger.warning("%d frames left unacknowledged: %s", len(self._in_flight), why)

    async def _close(self, acks: asyncio.Task[None]) -> None:
        acks.cancel()
        self.writer.close()
        with contextlib.suppress(ConnectionError):
            await self.writer.wait_closed()


def _validate_run_inputs(
    bundle: Bundle, windows: np.ndarray, window_ids: np.ndarray, host: str, port: int
) -> None:
    if not host:
        raise ValueError("cloud host is empty")
    if not 0 < port < 65536:
        raise ValueError(f"cloud port {port} is outside 1..65535")
    if len(windows) == 0 or len(windows) != len(window_ids):
        raise ValueError(
            f"need equal, non-empty windows and ids; got {len(windows)}/{len(window_ids)}"
        )
    expected = (bundle.manifest.window_n,)
    if windows.shape[1:] != expected:
        raise ValueError(f"windows have shape {windows.shape[1:]}; the bundle expects {expected}")


async def _tls_connect(
    host: str, port: int, ctx: ssl_mod.SSLContext, timeout_s: float
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(host, port, ssl=ctx, server_hostname=CLOUD_NAME), timeout_s
    )
    try:
        writer.write(fr.pack(fr.Frame(PING_CODE, b"\0\0\0\0", 0, 0, b"")))
        await writer.drain()
        # a link that drops right after the handshake must not hang the edge: TimeoutError retries
        await asyncio.wait_for(read_reply(reader), timeout_s)
    except BaseException:
        writer.close()
        raise
    return reader, writer


async def connect_with_backoff(
    host: str,
    port: int,
    max_attempts: int = 10,
    base_s: float = 0.5,
    cap_s: float = 8.0,
    ssl: ssl_mod.SSLContext | None = None,
    timeout_s: float = 10.0,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Open the cloud connection, waiting base·2^k s (capped at `cap_s`) between attempts.

    The cloud may still be loading its models, or the Wi-Fi may drop for a moment. After
    `max_attempts` failures an `EdgeLinkError` names the endpoint and the last OS error.
    With `ssl`, a rejected handshake is not retried: it raises at once. TLS 1.3 reports a refused
    client certificate only on the first read, so one PING round trip finishes the check.
    """
    last: OSError | None = None
    for attempt in range(max_attempts):
        try:
            if ssl is None:
                return await asyncio.open_connection(host, port)
            return await _tls_connect(host, port, ssl, timeout_s)
        except (ssl_mod.SSLError, EOFError, asyncio.IncompleteReadError, fr.FrameError) as err:
            raise EdgeLinkError(f"TLS handshake with cloud failed: {err}") from err
        except OSError as err:  # incl. resets (cloud restarting) and timeouts: retried
            last = err
            if attempt + 1 < max_attempts:
                wait_s = min(cap_s, base_s * 2.0**attempt)
                logger.warning(
                    "cloud %s:%d unreachable (%s); retry %d/%d in %.1f s",
                    host, port, err, attempt + 1, max_attempts - 1, wait_s,
                )  # fmt: skip
                await asyncio.sleep(wait_s)
    raise EdgeLinkError(
        f"cannot reach the cloud at {host}:{port} after {max_attempts} attempts: {last}"
    ) from last


async def run_edge(
    bundle: Bundle,
    cfg: EdgeConfig,
    prices: Prices,
    energy: EnergyModel,
    windows: np.ndarray,
    window_ids: np.ndarray,
    host: str,
    port: int,
    telemetry: Path | None = None,
    selector: Selector | None = None,
    decision_trace: Path | None = None,
    trace_provenance: TraceProvenance | None = None,
    retain_records: bool = True,
    max_attempts: int = 10,
    ssl_context: ssl_mod.SSLContext | None = None,
) -> list[dict]:
    if decision_trace is not None and trace_provenance is None:
        raise ValueError("decision trace output requires explicit run provenance")
    if not retain_records and decision_trace is None:
        raise ValueError("stream-only execution requires a decision trace output")
    _validate_run_inputs(bundle, windows, window_ids, host, port)
    if cfg.selector == "b14":
        delta_gate(bundle, cfg)  # fail before a connection is open
        if np.any(np.diff(window_ids) <= 0):  # ids restart per unit: a multi-unit stream
            raise ValueError("b14 takes one unit per run: window_ids must strictly increase")
    reader, writer = await connect_with_backoff(host, port, max_attempts, ssl=ssl_context)
    trace_writer = (
        DecisionTraceWriter(decision_trace, trace_provenance)
        if decision_trace and trace_provenance
        else None
    )
    edge = Edge(
        bundle,
        cfg,
        selector
        or (None if cfg.selector == "b14" else build_selector(bundle, cfg, prices, energy)),
        reader,
        writer,
        trace_writer=trace_writer,
        retain_records=retain_records,
    )
    completed = False
    try:
        records = await edge.run(windows, window_ids)
        completed = True
    except (ConnectionError, asyncio.IncompleteReadError) as err:
        if isinstance(err, EdgeLinkError):
            raise
        # not retried in place: the cloud's per-connection state (held decision, pending audits)
        # is gone, so a resumed stream would not be the run that was configured
        raise EdgeLinkError(
            f"link to {host}:{port} lost mid-run ({err!r}); restart the run"
        ) from err
    finally:
        if trace_writer is not None:
            trace_writer.close(complete=completed)
    if telemetry is not None and retain_records:
        telemetry.parent.mkdir(parents=True, exist_ok=True)
        telemetry.write_bytes(msgpack.packb(records))
    return records
