"""Send-on-change (b14_delta) and certified delta coding (kai_cdc) in the real edge/cloud runtime
(ADR 0033, exploratory): loopback sockets, a toy bundle, a sticky stream built from its windows."""

from __future__ import annotations

import asyncio
import dataclasses
import subprocess
import sys

import numpy as np
import pytest

from kai.certify import delta
from kai.cloud.heads import HeadZoo
from kai.cloud.server import CloudServer, Hold
from kai.contracts import frame as fr
from kai.contracts.schemas import EnergyModel, Prices
from kai.contracts.windows import WindowSet
from kai.edge.bundle import Bundle, load_bundle
from kai.edge.delta import DeltaGate, DeltaModel, persistence_score
from kai.edge.runtime import EdgeConfig, run_edge
from kai.link.framing import DECISION_CODE

pytestmark = pytest.mark.xdist_group("fold")
PRICES = Prices(name="t", story="t", p_byte=1.0, p_j=0.0, p_cpu_ms=0.0, p_late_ms=100.0)
ENERGY = EnergyModel(p_cpu_w=1.0, e_bit_j=1e-7)
H = 8


def run_loop(bundle: Bundle, cfg: EdgeConfig, x: np.ndarray, ids: np.ndarray):
    async def main():
        server = CloudServer(HeadZoo(bundle.path))
        srv = await asyncio.start_server(server.serve_client, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        try:
            return await run_edge(bundle, cfg, PRICES, ENERGY, x, ids, "127.0.0.1", port)
        finally:
            srv.close()
            await srv.wait_closed()

    return asyncio.run(main())


@pytest.fixture(scope="module")
def two_classes(bundle_dir, ws: WindowSet) -> tuple[np.ndarray, np.ndarray, int]:
    """One window of each of two f_raw decisions, and the number of classes."""
    zoo = HeadZoo(bundle_dir)
    d = np.array([zoo.decide("r0_raw", zoo.reps["r0_raw"].encode(w)) for w in ws.x[:60]])
    if len(set(d.tolist())) < 2:
        pytest.skip("the toy f_raw predicts one class")
    a, b = (int(np.flatnonzero(d == c)[0]) for c in sorted(set(d.tolist()))[:2])
    return ws.x[a], ws.x[b], int(d.max()) + 1


def stream(a: np.ndarray, b: np.ndarray, runs: list[tuple[int, int]]):
    """Windows in runs of (0 → a, 1 → b, length); window_id = sequence number."""
    x = np.stack([(a, b)[c] for c, n in runs for _ in range(n)])
    return x, np.arange(len(x))


def cfg_of(mode: str, heartbeat: int = H, **kw) -> EdgeConfig:
    return EdgeConfig(
        selector="b14", delta=mode, heartbeat_windows=heartbeat, period_ms=4, shape_bps=1e7,
        deadline_ms=2000, **kw,
    )  # fmt: skip


def with_model(bundle_dir, k: int, a: int, b: int) -> Bundle:
    """Persistence weights that suppress the a → b change and nothing else."""
    W = np.zeros(k * k + 2)
    W[a * k + b] = -10.0
    return dataclasses.replace(load_bundle(bundle_dir), delta=DeltaModel(k, W, 2.0, H, {0.05: 0.5}))


def test_exact_holds_f_raw_on_every_delivered_window(bundle_dir, two_classes) -> None:
    a, b, _ = two_classes
    x, ids = stream(a, b, [(0, 14), (1, 14), (0, 14), (1, 5), (0, 5)])  # sticky: 4 changes
    off = run_loop(load_bundle(bundle_dir), cfg_of("off"), x, ids)
    exact = run_loop(load_bundle(bundle_dir), cfg_of("exact"), x, ids)
    zoo = HeadZoo(bundle_dir)  # the edge's f_raw is the cloud's f_raw on the raw window
    assert [r["f_raw"] for r in off] == [
        zoo.decide("r0_raw", zoo.reps["r0_raw"].encode(w)) for w in x
    ]
    assert all(r["sent"] for r in off)
    assert len(off) == len(x)
    assert [r["f_raw"] for r in off] == [r["f_raw"] for r in exact]  # same f_raw, same stream
    assert all("decision" in r and r["held"] == r["f_raw"] for r in exact if r["sent"])
    assert all(r["held"] == r["f_raw"] for r in exact if not r["late"])
    assert all(r["held"] == r["f_raw"] for r in off)
    sent = [r["sent"] for r in exact]
    assert sent[0]
    assert sum(sent) < len(x) / 2
    assert sum(r["bytes"] for r in exact) == sum(sent) * (1 + fr.OVERHEAD_BYTES)
    assert all(r["eff_latency_ms"] is not None and not r["late"] for r in exact)


def test_heartbeat_after_h_silent_windows(bundle_dir, two_classes) -> None:
    a, b, _ = two_classes
    x, ids = stream(a, b, [(0, 25)])
    rec = run_loop(load_bundle(bundle_dir), cfg_of("exact"), x, ids)
    assert [i for i, r in enumerate(rec) if r["sent"]] == [0, H, 2 * H, 3 * H]


def test_cdc_sends_no_more_than_exact(bundle_dir, two_classes) -> None:
    a, b, k = two_classes
    d = [int(r["f_raw"]) for r in run_loop(load_bundle(bundle_dir), cfg_of("exact"),
                                           *stream(a, b, [(0, 1), (1, 1)]))]  # fmt: skip
    bundle = with_model(bundle_dir, max(k, 2), d[0], d[1])
    x, ids = stream(a, b, [(0, 6), (1, 6), (0, 6), (1, 6), (0, 6)])
    exact = run_loop(bundle, cfg_of("exact", 100), x, ids)  # no heartbeat in 30 windows
    cdc = run_loop(bundle, cfg_of("cdc", 100), x, ids)
    n_exact, n_cdc = sum(r["sent"] for r in exact), sum(r["sent"] for r in cdc)
    assert n_cdc < n_exact  # the a → b changes are suppressed
    assert all(
        r["persistence"] is not None for r in cdc[1:] if r["f_raw"] != r["held"] or r["sent"]
    )
    # the gate and the lab replay agree, so τ̂ calibrated in the lab is the τ̂ the edge applies
    f = np.array([r["f_raw"] for r in cdc])
    p = delta.table_from_weights(
        bundle.delta.W, bundle.delta.b, f, delta.first_mask(np.zeros(len(f))), k
    )
    held, sent = delta.replay(f, delta.first_mask(np.zeros(len(f))), p, 0.5, 100)
    assert [bool(s) for s in sent] == [r["sent"] for r in cdc]
    assert [int(h) for h in held] == [r["held"] for r in cdc if r["held"] >= 0]


def test_gate_matches_the_lab_replay(rng: np.random.Generator) -> None:
    k = 3
    d = np.repeat(rng.integers(0, k, 40), rng.integers(1, 6, 40))[:120].astype(np.int64)
    first = np.zeros(len(d), bool)
    first[0] = True
    first[60] = True  # a second unit
    W, b = delta.persistence_weights(d, first, np.ones(len(d), bool), k)
    p = delta.table_from_weights(W, b, d, first, k)
    assert np.allclose(p, delta.persistence_table(d, first, np.ones(len(d), bool), k))
    for tau in (-1.0, 0.3, 0.6):
        _, sent = delta.replay(d, first, p, tau, H)
        got = []
        for i, di in enumerate(d.tolist()):
            if first[i]:
                gate = DeltaGate("cdc", H, tau, DeltaModel(k, W, b, H, {}))
            got.append(gate.step(di)[0])
        assert got == sent.tolist()
    s = persistence_score(W, b, 1, 2, 3, 4)  # the scorer is the model's sigmoid
    assert s == pytest.approx(
        float(1 / (1 + np.exp(-(W[1 * k + 2] + 3 * W[k * k] + 4 * W[k * k + 1] + b))))
    )


def test_cloud_ignores_a_stale_sequence_number(bundle_dir) -> None:
    server = CloudServer(HeadZoo(bundle_dir))
    hold = Hold()

    def send(seq: int, decision: int):
        f = fr.Frame(DECISION_CODE, b"\0" * 4, seq, 0, bytes([decision]))
        return server.handle(f, {}, hold)

    assert send(5, 2).status == "OK"
    stale = send(3, 1)
    assert (stale.status, stale.decision, hold.decision, hold.seq) == ("STALE", 2, 2, 5)
    assert send(6, 1).decision == 1
    assert hold.seq == 6
    bad = server.handle(fr.Frame(DECISION_CODE, b"\0" * 4, 7, 0, b"\1\2"), {}, hold)
    assert bad.status == "BAD_PAYLOAD"


def test_delta_needs_the_edge_decision_and_the_weights(bundle_dir, two_classes) -> None:
    with pytest.raises(ValueError, match="selector='b14'"):
        EdgeConfig(delta="exact")
    a, b, _ = two_classes
    bare = dataclasses.replace(load_bundle(bundle_dir), delta=None)
    with pytest.raises(ValueError, match="persistence weights"):
        run_loop(bare, cfg_of("cdc"), *stream(a, b, [(0, 3)]))


def test_kai_edge_has_no_forbidden_imports() -> None:
    code = (
        "import sys, kai.edge.runtime, kai.edge.delta, kai.edge.bundle, kai.contracts.frame;"
        "heavy = ('torch', 'sklearn', 'pandas', 'scipy', 'lightgbm');"
        "bad = {m for m in heavy if m in sys.modules};"
        "print(sorted(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    # kai.edge.bundle imports the predictor (numpy); the edge modules must not pull the heavy stack
    assert out.stdout.strip() == "[]", out.stdout


def test_b14_rejects_a_multi_unit_stream(bundle_dir, two_classes) -> None:
    """Window ids restart per unit; the gate and the held decision would leak across units."""
    a, b, _ = two_classes
    x, _ = stream(a, b, [(0, 3), (1, 3)])
    with pytest.raises(ValueError, match="one unit"):
        run_loop(load_bundle(bundle_dir), cfg_of("exact"), x, np.array([0, 1, 2, 0, 1, 2]))
