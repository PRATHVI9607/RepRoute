# ruff: noqa: E501  (one-off screenshot helpers, not library code)
"""Light-mode walk-through of one 64 ms window, drawn from window_trace.py's JSON (no new numbers).

Usage: python scripts/shots/window_figure.py docs/screenshots/data/window_trace.json <out.png>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from kai.analysis.plots import INK, MUTED, NEUTRAL, SERIES, style

d = json.loads(Path(sys.argv[1]).read_text())
style()
plt.rcParams.update({"axes.titlesize": 10.5})
x = np.array(d["x"], dtype=float)
fs, reps, chosen = d["fs"], d["reps"], d["chosen"]
safe, ghat, sizes = np.array(d["safe"]), np.array(d["ghat"]), np.array(d["sizes"])
fig = plt.figure(figsize=(15, 13.5))
gs = fig.add_gridspec(4, 2, height_ratios=[1, 1.15, 0.75, 0.9], hspace=0.6, wspace=0.3)

# 1. the window
ax = fig.add_subplot(gs[0, :])
t = np.arange(len(x)) / fs * 1000
ax.plot(t, x, lw=0.6, color=SERIES[0])
ax.set_xlim(0, t[-1])
ax.set_xlabel("time (ms)")
ax.set_ylabel("int16 sample")
ax.set_title(
    f"1  The window arrives: {d['dataset']} bearing {d['unit']} (outer-race fault), "
    f"{len(x)} samples at {fs / 1000:g} kHz = {len(x) / fs * 1000:g} ms = {2 * len(x):,} bytes raw"
)

# 2. probe + predictor + certifier
ax = fig.add_subplot(gs[1, 0])
power = np.abs(np.fft.rfft(x / 32768.0)) ** 2
f = np.fft.rfftfreq(len(x), 1 / fs) / 1000
ax.semilogy(f[1:], power[1:], lw=0.6, color=SERIES[0])
ax.set_xlabel("frequency (kHz)")
ax.set_ylabel("power")
ax.set_title(
    f"2  Probe: one FFT + time statistics -> {len(d['phi'])} numbers  ({d['t_ms']['probe']:.2f} ms)"
)

ax = fig.add_subplot(gs[1, 1])
y = np.arange(len(reps))
cols = [SERIES[2] if s else SERIES[7] for s in safe]
ax.barh(y, np.maximum(ghat, 1e-4), color=cols, height=0.6)
ax.axvline(d["lam"], color=INK, ls="--", lw=1.2)
ax.text(
    d["lam"] * 1.1,
    0.4,
    f"lambda = {d['lam']:.4f}\n(calibrated, alpha = 0.05)",
    fontsize=8,
    color=INK,
    va="center",
)
ax.set_xscale("log")
ax.set_yticks(y, reps)
ax.invert_yaxis()
ax.set_xlabel("predicted disagreement score g^ (log)")
ax.set_title(
    f"3  Predictor + certifier: safe if g^ <= lambda  ({d['t_ms']['predictor'] + d['t_ms']['certifier']:.3f} ms)"
)
ax.get_yticklabels()[chosen].set_fontweight("bold")
ax.legend(
    handles=[
        Rectangle((0, 0), 1, 1, color=SERIES[2], label="safe"),
        Rectangle((0, 0), 1, 1, color=SERIES[7], label="not safe"),
    ],
    loc=(0.74, 0.42),
)

# 4. selector: bytes / cost among the safe set
ax = fig.add_subplot(gs[2, 0])
cols = [SERIES[3] if k == chosen else (SERIES[2] if safe[k] else NEUTRAL) for k in range(len(reps))]
ax.barh(y, sizes, color=cols, height=0.6)
for k, s in enumerate(sizes):
    ax.text(
        s * 1.1,
        k,
        f"{s:,} B" + ("  <- chosen" if k == chosen else ""),
        va="center",
        fontsize=8,
        color=INK if k == chosen else MUTED,
        fontweight="bold" if k == chosen else "normal",
    )
ax.set_xscale("log")
ax.set_xlim(right=sizes.max() * 12)
ax.set_yticks(y, reps, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("payload bytes (log); green = safe, grey = not safe")
st = d["state"]
ax.set_title(
    f"4  Selector: cheapest safe + feasible  ({st['bandwidth_bps'] / 1e6:g} Mbit/s, "
    f"D = {st['deadline_ms']:g} ms; {d['t_ms']['selector']:.3f} ms)"
)

# 5. the frame on the wire
ax = fig.add_subplot(gs[2, 1])
h = d["frame_hex"]
n = len(h) // 2
fields = [
    ("magic", 0, 2),
    ("ver", 2, 3),
    ("rep", 3, 4),
    ("contract", 4, 8),
    ("window_id", 8, 12),
    ("ts_ns", 12, 20),
    ("len", 20, 24),
    ("payload", 24, n - 4),
    ("crc32", n - 4, n),
]
fc = [SERIES[0]] * 7 + [SERIES[3], SERIES[4]]
for (name, a, z), c in zip(fields, fc, strict=True):
    ax.add_patch(Rectangle((a, 0), z - a, 1, facecolor=c, alpha=0.35, edgecolor=INK, lw=0.8))
    rot = 90 if z - a <= 2 else 0
    ax.text(
        (a + z) / 2,
        0.62 if not rot else 0.72,
        name,
        ha="center",
        va="center",
        fontsize=7.5,
        color=INK,
        rotation=rot,
    )
    ax.text(
        (a + z) / 2,
        0.25,
        h[2 * a : 2 * min(z, a + 4)] + ("…" if z - a > 4 else ""),
        ha="center",
        va="center",
        fontsize=6.5,
        family="DejaVu Sans Mono",
        color=MUTED,
        rotation=rot,
    )
ax.set_xlim(0, n)
ax.set_ylim(-0.1, 1.1)
ax.set_yticks([])
ax.set_xlabel("byte offset in the frame")
ax.grid(False)
ax.set_title(
    f"5  Encode ({d['t_ms']['encode']:.2f} ms) + frame: {n} B on the wire "
    f"= 24 header + {n - 28} payload + 4 CRC"
)

# 6. timeline
ax = fig.add_subplot(gs[3, :])
tm = d["t_ms"]
stages = [
    ("probe", tm["probe"], SERIES[0]),
    (
        "predictor + certifier\n+ selector",
        tm["predictor"] + tm["certifier"] + tm["selector"],
        SERIES[0],
    ),
    ("encode", tm["encode"], SERIES[0]),
    ("TCP send + cloud decode/head + reply", tm["send+cloud"], SERIES[3]),
]
t0 = 0.0
for k, (name, dur, c) in enumerate(stages):
    ax.barh(0, dur, left=t0, color=c, alpha=0.85 if k == 3 else 0.5 + 0.15 * k, edgecolor="white")
    ax.annotate(
        f"{name}  {dur:.3f} ms",
        (t0 + dur / 2, 0),
        xytext=(t0 + dur / 2, 0.85 - 0.35 * (k % 2)),
        ha="center",
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6},
    )
    t0 += dur
ax.axvline(t0, color=INK, lw=1)
ax.text(
    t0,
    -0.55,
    f"  decision back at the edge: {t0:.2f} ms\n  cloud decision {d['decision']} = "
    f"f_raw's {d['raw_decision']} (audit disagreed = {d['disagreed']})",
    fontsize=8.5,
    va="center",
)
ax.set_ylim(-0.9, 1.2)
ax.set_xlim(0, t0 * 1.6)
ax.set_yticks([])
ax.set_xlabel("time since the window was ready (ms); the next window arrives after 64 ms")
ax.set_title(
    "6  End to end on this laptop: edge steps (blue), then the link to the real `kai cloud` "
    "and its reply (orange)"
)
fig.suptitle(
    "One 64 ms window through Kai: measured on a real window, real edge code, real cloud "
    "over TCP (localhost)",
    fontsize=13,
    fontweight="bold",
    x=0.01,
    ha="left",
)
fig.text(
    0.01,
    0.005,
    "Step times: median of 200 calls after 20 warm-up (perf_counter_ns). Link is "
    "localhost TCP, so the send time has no real network delay. Source: "
    "docs/screenshots/data/window_trace.json (scripts/shots/window_trace.py).",
    fontsize=8,
    color=MUTED,
)
fig.savefig(sys.argv[2], dpi=150, bbox_inches="tight")
print(sys.argv[2])
