# ruff: noqa: E501, PLR0915, B007, UP031  (one-off screenshot helpers, not library code)
"""Trace ONE real 64 ms Paderborn window through the edge and over TCP to a real `kai cloud`.

Every step calls the same code the edge runtime and the cloud server run: probe → predictor →
certifier (safe set) → selector → encoder → wire frame → socket → cloud decode + head → reply.
Step timings: 20 warm-up calls, then the median and MAD of 200 timed calls (perf_counter_ns).
The raw copy of the same window is sent too, so the cloud reports whether the two decisions agree.

Usage: python scripts/shots/window_trace.py <bundle_dir> <windows.npz> <split.json> <out.json>
"""

import asyncio
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from kai.certify import probe as probe_mod
from kai.contracts import frame as fr
from kai.contracts.representation import REP_CODES
from kai.contracts.windows import WindowSet
from kai.edge.bundle import load_bundle
from kai.edge.runtime import EdgeConfig, build_certifier, build_selector
from kai.link.framing import read_reply
from kai.select.base import Window
from kai.select.cost import CostModel, Profiles, State

PORT = 7413


def timed(fn, *args, n=200, warm=20):
    for _ in range(warm):
        out = fn(*args)
    t = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        out = fn(*args)
        t.append((time.perf_counter_ns() - t0) / 1e6)
    med = float(np.median(t))
    return out, med, float(np.median(np.abs(np.array(t) - med)))


def line(s=""):
    print(s, flush=True)


async def send(frames):
    for attempt in range(60):  # the cloud may still be loading its models
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", PORT)
            break
        except OSError:
            await asyncio.sleep(0.5)
    out = []
    for buf in frames:
        t0 = time.perf_counter_ns()
        writer.write(buf)
        await writer.drain()
        reply = await read_reply(reader)
        out.append((reply, (time.perf_counter_ns() - t0) / 1e6))
    writer.close()
    return out


def main() -> None:
    bundle_dir, npz, split, out = (Path(a) for a in sys.argv[1:5])
    ws = WindowSet.load(npz)
    fold = json.loads(split.read_text())["folds"][0]
    test = np.flatnonzero(np.isin(ws.bearing_id, fold["test"]))
    i = int(np.random.default_rng(0).choice(test))
    x, wid = ws.x[i], int(ws.window_id[i])
    b = load_bundle(bundle_dir)
    reps = b.reps
    names = [r.rep_id for r in reps]
    cfg = EdgeConfig(alpha=0.05, mission=b.mission, deadline_ms=250.0)
    cert = build_certifier(b, cfg)
    sel = build_selector(b, cfg, b.prices, b.energy)
    plan = CostModel(Profiles.from_list(b.profiles), b.overheads, b.energy, b.prices)
    state = State(bandwidth_bps=2e6, rtt_ms=20.0, backlog_bytes=0.0, load=0.0, deadline_ms=250.0)

    cloud = subprocess.Popen(
        ["uv", "run", "--no-sync", "kai", "cloud", str(bundle_dir), "--port", str(PORT)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        n = len(x)
        line(
            f"== one window: {ws.dataset_id}  window_id {wid}  unit {ws.bearing_id[i]}  "
            f"true class {int(ws.label[i])}"
        )
        line(
            f"   {n} int16 samples @ {ws.sample_rate_hz:g} Hz = {1000 * n / ws.sample_rate_hz:g} ms"
            f"  ->  raw payload {x.nbytes} B"
        )
        line()
        line("-- EDGE (numpy + onnxruntime only) " + "-" * 50)
        phi, t_probe, m_probe = timed(probe_mod.probe, x)
        line(
            f"1 probe        {t_probe:7.3f} ms (MAD {m_probe:.3f})  {len(phi)} features: "
            f"rms {phi[0]:.4g} ... "
        )
        ghat, t_pred, m_pred = timed(b.predictor.predict, phi)
        line(
            f"2 predictor    {t_pred:7.3f} ms (MAD {m_pred:.3f})  g^ = predicted disagreement score per rep"
        )
        safe, t_safe, _ = timed(cert.safe_set, ghat)
        lam = float(np.atleast_1d(cert.threshold).max())
        line(
            f"3 certifier    {t_safe:7.3f} ms              safe if g^ <= lambda = {lam:.4f} (alpha 0.05)"
        )
        cost, feas = plan.evaluate(state)
        dec, t_sel, _ = timed(sel.select, Window(safe, ghat, phi), state)
        line(
            f"4 selector     {t_sel:7.3f} ms              S1 greedy-safe: cheapest safe AND feasible"
        )
        line(
            f"   link state: {state.bandwidth_bps / 1e6:g} Mbit/s, RTT {state.rtt_ms:g} ms, "
            f"deadline {state.deadline_ms:g} ms"
        )
        line(f"   {'rep':<14}{'g^':>8}{'safe':>6}{'bytes':>7}{'cost':>11}{'feasible':>9}")
        sizes = []
        for k, r in enumerate(reps):
            p = r.encode(x)
            sizes.append(len(p))
            mark = "  <== chosen" if k == dec.rep else ""
            line(
                f"   {r.rep_id:<14}{ghat[k]:8.4f}{'yes' if safe[k] else 'no':>6}{len(p):7d}"
                f"{cost[k]:11.3e}{'yes' if feas[k] else 'no':>9}{mark}"
            )
        rep = reps[dec.rep]
        payload, t_enc, m_enc = timed(rep.encode, x)
        line(
            f"5 encode       {t_enc:7.3f} ms (MAD {m_enc:.3f})  {rep.rep_id}: {x.nbytes} B -> "
            f"{len(payload)} B   flag: {dec.flag}"
        )
        chash = bytes.fromhex(rep.contract_hash())
        frame = fr.Frame(REP_CODES[rep.rep_id], chash, wid, time.time_ns(), payload)
        buf = fr.pack(frame)
        line(
            f"6 frame        {len(buf)} B on the wire = 24 B header + {len(payload)} B payload + 4 B CRC32"
        )
        h = buf.hex()
        fields = [
            ("magic 'KA'", 0, 2),
            ("proto", 2, 3),
            ("rep_id", 3, 4),
            ("contract", 4, 8),
            ("window_id", 8, 12),
            ("ts_ns", 12, 20),
            ("len", 20, 24),
        ]
        for name, a, z in fields:
            line(f"   {name:<10} {h[2 * a : 2 * z]}")
        line(
            f"   payload    {h[48 : 48 + 2 * min(16, len(payload))]}{'...' if len(payload) > 16 else ''}"
        )
        line(f"   crc32      {h[-8:]}")
        raw = reps[0]
        raw_buf = fr.pack(
            replace(
                frame,
                rep_code=REP_CODES[raw.rep_id],
                contract_hash=bytes.fromhex(raw.contract_hash()),
                payload=raw.encode(x),
            )
        )
        line()
        line("-- LINK: TCP to kai cloud on 127.0.0.1:%d " % PORT + "-" * 43)
        (r1, rtt1), (r0, rtt0) = asyncio.run(send([buf, raw_buf]))
        line(f"7 send {rep.rep_id} frame ({len(buf)} B)   reply after {rtt1:.2f} ms")
        line(f"8 send r0_raw audit copy ({len(raw_buf)} B)  reply after {rtt0:.2f} ms")
        line()
        line("-- CLOUD (decode + head, same code as `kai cloud`) " + "-" * 34)
        line(
            f"   {rep.rep_id:<14} status {r1.status}  decision {r1.decision}  cloud {r1.cloud_ms:.3f} ms"
        )
        line(
            f"   r0_raw        status {r0.status}  decision {r0.decision}  cloud {r0.cloud_ms:.3f} ms"
            f"  (= f_raw's decision)"
        )
        line(
            f"   audit: disagreed = {r0.disagreed}   (0 = the cheap payload gave f_raw's decision)"
        )
        line(
            f"   bytes saved: {x.nbytes} B raw -> {len(buf)} B frame ({x.nbytes / len(buf):.0f}x smaller)"
        )
    finally:
        cloud.terminate()
        cloud.wait()
    out.write_text(
        json.dumps(
            {
                "dataset": ws.dataset_id,
                "window_id": wid,
                "unit": str(ws.bearing_id[i]),
                "label": int(ws.label[i]),
                "fs": ws.sample_rate_hz,
                "x": x.tolist(),
                "phi": phi.tolist(),
                "reps": names,
                "ghat": ghat.tolist(),
                "lam": lam,
                "safe": safe.tolist(),
                "sizes": sizes,
                "cost": cost.tolist(),
                "feasible": feas.tolist(),
                "chosen": int(dec.rep),
                "flag": dec.flag,
                "frame_hex": buf.hex(),
                "raw_frame_bytes": len(raw_buf),
                "t_ms": {
                    "probe": t_probe,
                    "predictor": t_pred,
                    "certifier": t_safe,
                    "selector": t_sel,
                    "encode": t_enc,
                    "send+cloud": rtt1,
                    "cloud": r1.cloud_ms,
                },
                "decision": r1.decision,
                "raw_decision": r0.decision,
                "disagreed": r0.disagreed,
                "state": {
                    "bandwidth_bps": state.bandwidth_bps,
                    "rtt_ms": state.rtt_ms,
                    "deadline_ms": state.deadline_ms,
                },
            }
        )
    )


if __name__ == "__main__":
    main()
