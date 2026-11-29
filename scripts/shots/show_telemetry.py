# ruff: noqa: E501  (one-off screenshot helpers, not library code)
"""Print an edge telemetry file (`kai edge --telemetry`) as a per-window table plus totals.

Usage: python scripts/shots/show_telemetry.py <telemetry.msgpack> <rows to show>
"""

import collections
import sys

import msgpack

from kai.contracts.representation import REP_CODES

name = {v: k for k, v in REP_CODES.items()}
rec = msgpack.unpackb(open(sys.argv[1], "rb").read())  # noqa: SIM115
print(
    f"{'window':>7} {'safe':>4}  {'sent':<14}{'flag':<11}{'bytes':>6}{'edge ms':>9}{'latency ms':>11}"
    f"{'decision':>9}"
)
for r in rec[: int(sys.argv[2])]:
    print(
        f"{r['window_id']:>7} {sum(r['safe']):>4}  {name.get(r.get('rep_code'), '-'):<14}{r['flag']:<11}"
        f"{r['bytes']:>6}{r.get('edge_ms', float('nan')):>9.2f}{r.get('latency_ms', float('nan')):>11.2f}"
        f"{r.get('decision', '-'):>9}"
    )
print("    ...")
lat = sorted(r["latency_ms"] for r in rec if "latency_ms" in r)
print(f"flags: {dict(collections.Counter(r['flag'] for r in rec))}")
print(
    "sent:  "
    + ", ".join(
        f"{k} {v}"
        for k, v in collections.Counter(name.get(r.get("rep_code"), "-") for r in rec).most_common()
    )
)
print(
    f"bytes: {sum(r['bytes'] for r in rec):,} on the wire for {len(rec)} windows "
    f"(raw would be {len(rec) * (8192 + 28):,});  median latency {lat[len(lat) // 2]:.1f} ms"
)
