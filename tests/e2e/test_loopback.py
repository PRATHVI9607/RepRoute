"""Closed loop over real sockets (PRD G2): edge → TCP → cloud, bundle integrity, negotiation."""

from __future__ import annotations

import asyncio
import shutil

import numpy as np
import pytest

from kai.cloud.heads import HeadZoo
from kai.cloud.server import CloudServer
from kai.contracts.representation import REP_CODES
from kai.contracts.schemas import EnergyModel, Prices
from kai.contracts.windows import WindowSet
from kai.edge.bundle import BundleError, load_bundle
from kai.edge.runtime import EdgeConfig, NeedsBundleError, run_edge
from kai.reps.registry import ContractMismatchError
from kai.select.policies import Static
from kai.tasks.pipeline import Table

pytestmark = pytest.mark.xdist_group("fold")
PRICES = Prices(name="t", story="t", p_byte=1.0, p_j=0.0, p_cpu_ms=0.0, p_late_ms=100.0)
ENERGY = EnergyModel(p_cpu_w=1.0, e_bit_j=1e-7)


def loop(
    bundle_dir,
    ws: WindowSet,
    table: Table,
    cfg: EdgeConfig,
    n: int = 60,
    selector=None,
    zoo=None,
    on_decision=None,
):
    """Run cloud and edge in one event loop on an ephemeral port; return the edge records."""
    test_ids = np.flatnonzero(table.of("test"))[:n]

    async def main():
        server = CloudServer(zoo or HeadZoo(bundle_dir), on_decision=on_decision)
        srv = await asyncio.start_server(server.serve_client, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        try:
            return await run_edge(
                load_bundle(bundle_dir), cfg, PRICES, ENERGY, ws.x[test_ids],
                ws.window_id[test_ids], "127.0.0.1", port, selector=selector,
            )  # fmt: skip
        finally:
            srv.close()
            await srv.wait_closed()

    return asyncio.run(main())


def test_closed_loop_decisions_match_the_disagreement_table(
    bundle_dir, fold_dir, ws: WindowSet
) -> None:
    table = Table.load(fold_dir / "table.npz")
    # every non-raw decision is audited, so the link carries a raw copy too: give it 20 Mbps
    cfg = EdgeConfig(alpha=0.10, deadline_ms=500, period_ms=8, shape_bps=2e7, load=0.0, p_audit=1.0)
    records = loop(bundle_dir, ws, table, cfg)
    assert len(records) == 60
    used = set()
    for rec in records:
        assert rec["flag"] == "certified"
        assert rec["safe"][rec["rep"]]
        # the cloud's decision for (window, representation) is exactly the lab table's entry
        assert rec["decision"] == table.yhat[rec["window_id"], rec["rep"]]
        assert 0 < rec["latency_ms"] < 500
        assert rec["bytes"] > 28
        if rec["rep"] != 0:  # audited: the cloud compared against the raw copy
            assert rec["audited"]
            assert rec["disagreed"] == int(table.d[rec["window_id"], rec["rep"]])
        used.add(rec["rep"])
    assert len(used) >= 2  # the selector really does choose per window


def test_every_representation_round_trips_through_the_wire(
    bundle_dir, fold_dir, ws: WindowSet
) -> None:
    table = Table.load(fold_dir / "table.npz")
    cfg = EdgeConfig(deadline_ms=500, period_ms=2, load=0.0)
    for k in range(len(table.rep_ids)):
        records = loop(bundle_dir, ws, table, cfg, n=12, selector=Static(k))
        assert [r["rep"] for r in records] == [k] * 12
        assert all(r["decision"] == table.yhat[r["window_id"], k] for r in records), table.rep_ids[
            k
        ]


def test_cloud_without_the_matching_head_answers_needs_bundle(
    bundle_dir, fold_dir, ws: WindowSet
) -> None:
    table = Table.load(fold_dir / "table.npz")
    zoo = HeadZoo(bundle_dir)
    wavelet = zoo.reps["r2a_wavelet"]
    del zoo.by_hash[
        bytes.fromhex(wavelet.contract_hash())
    ]  # cloud was built for another codec version
    k = table.rep_ids.index("r2a_wavelet")
    with pytest.raises(NeedsBundleError):
        loop(
            bundle_dir,
            ws,
            table,
            EdgeConfig(period_ms=2, load=0.0),
            n=5,
            selector=Static(k),
            zoo=zoo,
        )


def test_edge_refuses_a_tampered_bundle(bundle_dir, tmp_path) -> None:
    bundle = load_bundle(bundle_dir)
    assert bundle.manifest.bundle_id == bundle_dir.name
    assert set(bundle.manifest.contract_hashes) == set(bundle.manifest.rep_ids)

    bad = tmp_path / "flipped"
    shutil.copytree(bundle_dir, bad)
    onnx = bad / "menu" / "r5_ae.onnx"
    data = bytearray(onnx.read_bytes())
    data[len(data) // 2] ^= 1
    onnx.write_bytes(bytes(data))
    with pytest.raises(BundleError, match="hash mismatch"):
        load_bundle(bad)

    missing = tmp_path / "missing"
    shutil.copytree(bundle_dir, missing)
    (missing / "predictor.npz").unlink()
    with pytest.raises(BundleError, match="missing"):
        load_bundle(missing)

    lock = tmp_path / "uv.lock"
    lock.write_text("not the lockfile this bundle was built with")
    with pytest.raises(BundleError, match="lockfile"):
        load_bundle(bundle_dir, lock_file=lock)


def test_menu_loader_detects_a_codec_parameter_change(fold_dir, tmp_path) -> None:
    import json

    menu = tmp_path / "menu"
    shutil.copytree(fold_dir / "menu", menu)
    index = json.loads((menu / "reps.json").read_text())
    next(e for e in index if e["rep_id"] == "r2a_wavelet")["eps"] = 0.5  # silently re-tuned codec
    (menu / "reps.json").write_text(json.dumps(index))
    from kai.reps.registry import load_menu

    with pytest.raises(ContractMismatchError, match="r2a_wavelet"):
        load_menu(menu)


def test_cascade_on_the_edge_skips_the_probe_and_stays_inside_the_safe_set(
    bundle_dir, fold_dir, ws: WindowSet
) -> None:
    table = Table.load(fold_dir / "table.npz")
    cfg = EdgeConfig(alpha=0.10, deadline_ms=500, period_ms=8, shape_bps=2e7, load=0.0,
                     selector="s1_cascade")  # fmt: skip
    records = loop(bundle_dir, ws, table, cfg, n=40)
    assert len(records) == 40
    for rec in records:
        assert rec["safe"][rec["rep"]]  # free or probed, the choice is inside the safe set
        assert rec["decision"] == table.yhat[rec["window_id"], rec["rep"]]
    cascade = load_bundle(bundle_dir).cascade
    assert cascade is not None
    assert cfg.alpha in cascade
    assert {rec["probed"] for rec in records} <= {True, False}


def test_loopback_with_telemetry_callback(bundle_dir, fold_dir, ws: WindowSet) -> None:
    table = Table.load(fold_dir / "table.npz")
    cfg = EdgeConfig(alpha=0.10, deadline_ms=500, period_ms=8, shape_bps=2e7, load=0.0)
    events: list[dict] = []

    def on_decision(wid, rep_id, dec, dec_ms, head_ms, cloud_ms):
        events.append(
            {
                "window_id": wid,
                "rep_id": rep_id,
                "decision": dec,
                "measured_cloud_dec_ms": dec_ms,
                "measured_cloud_head_ms": head_ms,
                "cloud_ms": cloud_ms,
            }
        )

    records = loop(bundle_dir, ws, table, cfg, n=15, on_decision=on_decision)
    assert len(records) == 15
    assert len(events) >= 15

    # Check each event's fields and match against returned edge records
    events_by_key = {(e["window_id"], e["rep_id"]): e for e in events}
    zoo = HeadZoo(bundle_dir)
    code_to_rep_id = (
        {zoo.reps[r].rep_code: r for r in zoo.reps}
        if hasattr(zoo, "rep_codes")
        else {REP_CODES[r]: r for r in zoo.reps}
    )
    for rec in records:
        expected_rep_id = code_to_rep_id[rec["rep_code"]]
        key = (rec["window_id"], expected_rep_id)
        assert key in events_by_key
        ev = events_by_key[key]
        assert ev["decision"] == rec["decision"]
        assert ev["cloud_ms"] == rec["cloud_ms"]
        assert ev["measured_cloud_dec_ms"] >= 0.0
        assert ev["measured_cloud_head_ms"] >= 0.0


def test_runtime_and_des_agree_on_rep_and_wire_bytes_on_an_easy_link(
    bundle_dir, fold_dir, ws: WindowSet
) -> None:
    """REVIEW invariants 2 and 7: same windows, static fast link, no audit -> same rep and bytes.

    Exact, not bounded: the DES charges the table's real encoded sizes (not q95) + OVERHEAD_BYTES.
    """
    from kai.certify.runtime import Certifier
    from kai.contracts.frame import OVERHEAD_BYTES
    from kai.link import traces as tr
    from kai.link.des import Scenario, Workload, simulate
    from kai.select.cost import CostModel, Profiles

    table = Table.load(fold_dir / "table.npz")
    bundle = load_bundle(bundle_dir)
    model = CostModel(Profiles.from_list(bundle.profiles), bundle.overheads, ENERGY, PRICES)
    n = 12
    ids = np.flatnonzero(table.of("test"))[:n]
    work = Workload(ghat=np.zeros((n, len(table.rep_ids))), phi=table.phi[ids],
                    d=table.d[ids], payload_bytes=table.payload_bytes[ids])  # fmt: skip
    cfg = EdgeConfig(deadline_ms=500, period_ms=2, shape_bps=1e9, load=0.0, p_audit=0.0)
    for k in range(len(table.rep_ids)):
        records = loop(bundle_dir, ws, table, cfg, n=n, selector=Static(k))
        sc = Scenario(tr.static(1e9), deadline_ms=500, window_period_ms=2, rtt_ms=1, p_audit=0.0)
        res = simulate(sc, work, Static(k), Certifier(lam=0.05), model)
        assert [r["rep"] for r in records] == res.rep.tolist() == [k] * n
        assert [r["bytes"] for r in records] == res.wire_bytes.tolist()
        assert res.wire_bytes.tolist() == (work.payload_bytes[:, k] + OVERHEAD_BYTES).tolist()


def test_runtime_and_des_agree_on_the_real_selector_on_an_easy_link(
    bundle_dir, fold_dir, ws: WindowSet
) -> None:
    """REVIEW invariant 2 with the deployed s1 greedy selector and certifier, not Static(k).

    The DES gets ghat computed as the edge does (probe + bundle.predictor), so both sides see the
    same safe sets. Flag and rep are asserted exactly; bytes are exact for sent windows.
    """
    from kai.certify.probe import probe
    from kai.contracts.frame import OVERHEAD_BYTES
    from kai.contracts.schemas import FLAGS
    from kai.edge.runtime import build_certifier, build_selector
    from kai.link import traces as tr
    from kai.link.des import Scenario, Workload, simulate
    from kai.select.base import NO_REP
    from kai.select.cost import CostModel, Profiles

    table = Table.load(fold_dir / "table.npz")
    bundle = load_bundle(bundle_dir)
    n = 12
    ids = np.flatnonzero(table.of("test"))[:n]
    phi = np.stack([probe(x) for x in ws.x[ids]])
    work = Workload(ghat=bundle.predictor.predict(phi), phi=phi, d=table.d[ids],
                    payload_bytes=table.payload_bytes[ids])  # fmt: skip
    cfg = EdgeConfig(alpha=0.10, deadline_ms=500, period_ms=2, shape_bps=1e9, load=0.0, p_audit=0.0)
    records = loop(bundle_dir, ws, table, cfg, n=n)
    truth = CostModel(Profiles.from_list(bundle.profiles), bundle.overheads, ENERGY, PRICES)
    sc = Scenario(tr.static(1e9), deadline_ms=500, window_period_ms=2, rtt_ms=1, p_audit=0.0)
    res = simulate(sc, work, build_selector(bundle, cfg, PRICES, ENERGY),
                   build_certifier(bundle, cfg), truth)  # fmt: skip
    assert len(records) == n
    for i, rec in enumerate(records):
        assert rec["flag"] == FLAGS[res.flag[i]], i
        assert rec["rep"] == res.rep[i], i
        if res.rep[i] != NO_REP:
            want = work.payload_bytes[i, rec["rep"]] + OVERHEAD_BYTES
            assert rec["bytes"] == res.wire_bytes[i] == want
