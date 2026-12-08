"""Profile the edge plane on this device; writes a profile for `load_profiles(edge_profile=...)`.

Edge install only. Measures per representation t_enc_ms (warm-up, `repeats` timed calls, one call
per window period as in E1, median + MAD + q95, perf_counter_ns) and the probe / predictor /
selector overheads, plus peak RSS. Cloud-side numbers (size, t_dec_ms, t_head_ms, load and I/O
exponents, t_io_ms) are copied from the bundle's laptop profile: this device cannot measure them,
and the document says so under "copied_from_bundle".
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import types
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

try:  # profiler.py imports the cloud head zoo, which imports lightgbm; the Pi has neither
    import lightgbm  # noqa: F401
except ImportError:
    sys.modules["lightgbm"] = types.ModuleType("lightgbm")

from kai.certify.probe import probe
from kai.edge.bundle import load_bundle
from kai.edge.runtime import EdgeConfig, build_certifier, build_selector
from kai.profile.memory import baseline_rss_bytes, peak_rss_bytes
from kai.profile.profiler import core_metadata, p_core, pin_process, summarise, time_ms
from kai.select.base import Window
from kai.select.cost import State


def _model() -> str:
    try:
        return Path("/proc/device-tree/model").read_bytes().rstrip(b"\0").decode()
    except OSError:
        return platform.machine()


def _governor() -> str:
    path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return path.read_text().strip() if path.exists() else "unknown"


def _vmhwm_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM"):
            return int(line.split()[1]) * 1024
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--windows", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("profiles/rpi4.json"))
    ap.add_argument("--repeats", type=int, default=60)
    ap.add_argument("--core", type=int, default=int(os.environ.get("PI_CORE", p_core())))
    args = ap.parse_args()
    if args.repeats < 30:
        sys.exit("--repeats must be >= 30 (timing protocol)")

    b = load_bundle(args.bundle)
    with np.load(args.windows) as z:
        sample = z["x"][:64]
    pin_process({args.core})
    # same duty cycle rule as E1: one call per window period, periods above 64 ms timed at 64 ms
    period = min(1000.0 * b.manifest.window_n / b.manifest.sample_rate_hz, 64.0)
    before = core_metadata(args.core)

    keys = ("t_enc_ms", "t_enc_mad_ms", "t_enc_q95_ms")
    profiles = []
    for p in b.profiles:
        rep = next(r for r in b.reps if r.rep_id == p.rep_id)
        timed = time_ms(lambda i, r=rep: r.encode(sample[i]), len(sample), args.repeats, 5, period)
        profiles.append(p.model_copy(update=dict(zip(keys, summarise(timed), strict=True))))

    cfg = EdgeConfig(mission=b.mission)
    cert, greedy = build_certifier(b, cfg), build_selector(b, cfg, b.prices, b.energy)
    state, phi0 = State(1e6, 20.0, 0.0, 0.0, 250.0), b.phi_ref[0]
    phis = [probe(w) for w in sample]
    ghats = [b.predictor.predict(p) for p in phis]

    def t(fn: Callable[[int], object]) -> float:
        return summarise(time_ms(fn, len(sample), args.repeats, period_ms=period))[0]

    overheads = replace(
        b.overheads,
        t_probe_ms=t(lambda i: probe(sample[i])),
        t_pred_ms=t(lambda i: b.predictor.predict(phis[i])),
        t_sel_ms=t(lambda i: greedy.select(Window(cert.safe_set(ghats[i]), ghats[i], phi0), state)),
    )
    peak = {
        "f_raw": peak_rss_bytes("f_raw", args.bundle),
        "baseline": baseline_rss_bytes(),
        "this_process": _vmhwm_bytes(),
    }
    doc = {
        "machine": {
            "node": platform.node(),
            "cpu": _model(),
            "python": platform.python_version(),
            "pinned_core": args.core,
        },
        "bundle_id": b.manifest.bundle_id,
        "energy_source": "modelled",
        "timing": {
            "duty_cycle_period_ms": period,
            "repeats": args.repeats,
            "warmup": 5,
            "governor": _governor(),
            "core_before": before,
            "core_after": core_metadata(args.core),
        },
        "profiles": [p.model_dump() for p in profiles],
        "overheads": asdict(overheads),
        "peak_rss_bytes": peak,
        "copied_from_bundle": ["size_*", "t_dec_ms", "t_head_ms", "load_exponent", "t_io_ms"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1))
    print(f"{len(profiles)} reps -> {args.out}")
    for p in profiles:
        print(f"  {p.rep_id:16s} t_enc {p.t_enc_ms:8.3f} ms  MAD {p.t_enc_mad_ms:7.3f}")
    print(f"  overheads {overheads}\n  peak RSS bytes {peak}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
