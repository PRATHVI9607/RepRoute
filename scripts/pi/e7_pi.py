"""Exploratory H7 on real hardware: the DES against the edge running on a Raspberry Pi.

E7 (`kai exp e7`) runs the edge on the laptop over loopback. Here the edge runs on the Pi over the
real Wi-Fi with mutual TLS; the cloud runs on the laptop. Fixed before the first run (2026-12-09):
  - bundle of the first fold built with the Pi's measured edge times (`KAI_PROFILE=rpi4`,
    `artifacts/profiles/rpi4.json` from `scripts/pi/profile.sh`);
  - rates 256 kbit/s, 1 Mbit/s, 5 Mbit/s by the runtime's token bucket (as E7), load 0, alpha 0.05,
    deadline 250 ms, selector s1_greedy_safe, 300 test windows (`ev.spread`), period 1000 ms in both
    the Pi run and the DES (the real 5.12 s HAR period would take 77 min; the DES gets the same
    period, so the comparison is like for like);
  - the DES gets the Pi's median measured RTT; the rtt = 0 DES (E7's setting) is reported too;
  - verdict by E7's rule (`_h7_summary`: p50 gap <= 10 %, selection agreement >= 85 %).
Exploratory: added after the pre-registered E7, not a verdict of record.

    KAI_WORK=transfer/har uv run --no-sync python scripts/pi/e7_pi.py \
        --pi hikigaya@fuyutsuki.local --cloud-host 192.168.0.102 --tls-dir ~/.config/kai/pki
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

import msgpack
import numpy as np

RATES_BPS = (256e3, 1e6, 5e6)
N_WINDOWS = 300
PERIOD_MS = 1000.0


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def main() -> int:  # noqa: PLR0915 - one linear run, kept in order
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi", required=True, help="user@host of the Pi")
    ap.add_argument("--cloud-host", required=True, help="laptop IP as the Pi sees it")
    ap.add_argument("--port", type=int, default=7400)
    ap.add_argument("--tls-dir", type=Path, required=True, help="ca.crt, cloud.crt/.key")
    ap.add_argument("--out", type=Path, default=Path(f"experiments/pi/{date.today()}"))
    args = ap.parse_args()
    os.environ.setdefault("KAI_PROFILE", "rpi4")

    from kai.bench import evaluate as ev
    from kai.bench.config import energy_of, load_config, prices_of
    from kai.bench.experiments import _bundle_for, _h7_summary, _sim_vs_real
    from kai.edge.runtime import EdgeConfig, build_certifier, build_selector
    from kai.link import traces as tr
    from kai.link.des import Scenario, Workload, simulate
    from kai.select.cost import CostModel, Profiles

    cfg = load_config(["dataset=har"])
    bundle, path, ws, table, test = _bundle_for(cfg)
    prices, energy = prices_of(cfg), energy_of(cfg)
    model = CostModel(Profiles.from_list(bundle.profiles), bundle.overheads, energy, prices)
    pick = ev.spread(test, N_WINDOWS)
    phi = table.phi[pick].astype(np.float64)
    work = Workload(bundle.predictor.predict(phi), phi, table.d[pick], table.payload_bytes[pick])
    bid = bundle.manifest.bundle_id
    print(f"bundle {bid} (edge times from {os.environ['KAI_PROFILE']}), {len(pick)} windows")

    if sh("ssh", args.pi, "systemctl is-active kai-edge || true").strip() == "active":
        sys.exit("kai-edge runs on the Pi: stop it (make pi-down), it would share CPU and Wi-Fi")
    with tempfile.TemporaryDirectory() as tmp:
        npz = Path(tmp) / "e7.npz"
        np.savez(npz, x=ws.x[pick], window_id=ws.window_id[pick])
        probe = f"test -d ~/kai-edge/bundle/{bid} && echo y || true"
        had = sh("ssh", args.pi, probe).strip() == "y"
        sh("ssh", args.pi, f"mkdir -p ~/kai-edge/bundle/{bid} ~/kai-edge/logs")
        files = map(str, sorted(path.iterdir()))
        sh("scp", "-q", "-r", *files, f"{args.pi}:kai-edge/bundle/{bid}/")
        sh("scp", "-q", str(npz), f"{args.pi}:kai-edge/e7.npz")

    cloud = subprocess.Popen(
        [sys.executable, "-m", "kai.cloud.server", str(path), "--host", "0.0.0.0",
         "--port", str(args.port), "--tls-dir", str(args.tls_dir)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )  # fmt: skip
    rows, rows_rtt0, rtts = [], [], []
    try:
        time.sleep(8)  # head zoo load
        if cloud.poll() is not None:  # e.g. the port is held by kai-cloud with another bundle
            sys.exit(f"cloud exited with {cloud.returncode}; is port {args.port} free?")
        for bps in RATES_BPS:
            tel = f"logs/e7-{int(bps)}.msgpack"
            out = sh(
                "ssh", args.pi,
                f"cd ~/kai-edge && venv/bin/python edge_run.py run --bundle bundle/{bid} "
                f"--windows e7.npz --host {args.cloud_host} --port {args.port} --tls-dir tls "
                f"--n {N_WINDOWS} --period-ms {PERIOD_MS} --shape-bps {bps} --load 0 "
                f"--expect-id {bid} --telemetry {tel}",
            )  # fmt: skip
            print(f"{bps / 1e3:.0f} kbit/s: {out.strip().splitlines()[-1]}")
            with tempfile.TemporaryDirectory() as tmp:
                sh("scp", "-q", f"{args.pi}:kai-edge/{tel}", tmp)
                recs = msgpack.unpackb((Path(tmp) / Path(tel).name).read_bytes())
            rtt = float(np.nanmedian([r.get("rtt_ms", np.nan) for r in recs]))
            rtts.append(rtt)
            edge_cfg = EdgeConfig(
                alpha=0.05, deadline_ms=250.0, period_ms=PERIOD_MS, load=0.0,
                selector="s1_greedy_safe", shape_bps=bps, initial_bps=bps,
                mission=cfg.profile.mission,
            )  # fmt: skip
            for r_ms, dest in ((rtt, rows), (0.0, rows_rtt0)):
                scen = Scenario(tr.static(bps), 250.0, load=0.0, n_sensors=1,
                                window_period_ms=PERIOD_MS, rtt_ms=r_ms)  # fmt: skip
                sim = simulate(
                    scen, work, build_selector(bundle, edge_cfg, prices, energy),
                    build_certifier(bundle, edge_cfg), model,
                )  # fmt: skip
                dest.append(_sim_vs_real(recs, sim, bps) | {"des_rtt_ms": r_ms})
    finally:
        cloud.terminate()
        cloud.wait(10)
        if not had:  # run_edge.sh needs exactly one bundle dir on the Pi
            sh("ssh", args.pi, f"rm -rf ~/kai-edge/bundle/{bid} ~/kai-edge/e7.npz")

    backend = (
        "Raspberry Pi 4 edge over home Wi-Fi with mutual TLS, laptop cloud, token-bucket pacing, "
        f"{len(pick)} windows per rate at a {PERIOD_MS:.0f} ms period"
    )
    summary = {
        "status": "exploratory (not a pre-registered verdict)",
        "edge_profile": os.environ["KAI_PROFILE"],
        "des_rtt_measured": _h7_summary(backend, rows, bundle, "s1_greedy_safe"),
        "des_rtt_zero": _h7_summary(backend, rows_rtt0, bundle, "s1_greedy_safe"),
        "pi_rtt_ms_median_per_rate": rtts,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "e7-pi.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    for name, key in (("measured RTT", "des_rtt_measured"), ("RTT 0", "des_rtt_zero")):
        s = summary[key]
        print(f"DES with {name}: H7_pass={s['H7_pass']} max p50 gap {s['max_p50_rel_gap']:.3f} "
              f"min agreement {s['min_selection_agreement']:.3f}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
