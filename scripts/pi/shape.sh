#!/usr/bin/env bash
# Laptop: shape the Pi's Wi-Fi egress toward the cloud port, replay through the edge at each rate,
# and summarise the telemetry. Only traffic to the cloud port is shaped (ssh stays fast).
#   PI=user@host IFACE=wlan0 N=100 PERIOD_MS=500 [TLS_DIR=...] scripts/pi/shape.sh
# Safety: the qdisc is removed on EXIT/INT/TERM, and a transient timer on the Pi removes it
# even if this laptop dies. Manual undo: ssh $PI 'sudo tc qdisc del dev wlan0 root'
set -euo pipefail
cd "$(dirname "$0")/../.."
PI="${PI:-hikigaya@fuyutsuki.local}"
IFACE="${IFACE:-wlan0}"
DS="${DS:-har}"
N="${N:-100}"
PERIOD_MS="${PERIOD_MS:-500}"
day="$(date +%F)"
out="experiments/pi/$day"
mkdir -p "$out/shaping"
report="$out/shaping-report.md"
rsh() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$PI" "$@"; }

port="$(rsh 'grep -h "^CLOUD_PORT=" ~/kai-edge/edge.env | cut -d= -f2' || true)"
port="${CLOUD_PORT:-${port:-7400}}"
bid="${BUNDLE_ID:-$(rsh 'grep -h "^EXPECT_BUNDLE_ID=" ~/kai-edge/edge.env | cut -d= -f2' || true)}"
manifest="transfer/$DS/artifacts/bundles/$bid/manifest.json"
[ -f "$manifest" ] || { echo "no manifest $manifest (set BUNDLE_ID)" >&2; exit 1; }
if [ "$(rsh 'systemctl is-active kai-edge' || true)" = active ] && [ -z "${FORCE:-}" ]; then
  echo "kai-edge service is running on the Pi: stop it first (make pi-down) or set FORCE=1" >&2
  exit 1
fi

run_s=$((N * PERIOD_MS / 1000 + 120))   # remote timeout per scenario
guard_s=$((run_s + 90))                 # the Pi removes the qdisc by itself after this

clear_qdisc() { rsh "sudo tc qdisc del dev $IFACE root 2>/dev/null; true" || true; }
cleanup() {
  clear_qdisc
  rsh 'sudo systemctl stop kai-shape-guard.timer 2>/dev/null; true' || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

shape() {  # $1 = tbf rate or "netem"; the cloud port goes to band 3, everything else is untouched
  clear_qdisc
  local leaf
  case "$1" in
    netem) leaf="netem delay 40ms 20ms distribution normal loss gemodel 1% 10% 70% 0.1% rate 1mbit" ;;
    *) leaf="tbf rate $1 burst 6000 latency 300ms" ;;
  esac
  rsh "sudo sh -c '
    tc qdisc add dev $IFACE root handle 1: prio bands 3 priomap 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 &&
    tc qdisc add dev $IFACE parent 1:3 handle 30: $leaf &&
    tc filter add dev $IFACE protocol ip parent 1: prio 1 u32 match ip dport $port 0xffff flowid 1:3'"
}

{
  echo "# Link shaping on the Pi ($day)"
  echo
  echo "Pi \`$PI\`, interface \`$IFACE\`, egress to cloud port $port, N=$N, period $PERIOD_MS ms, bundle $bid."
  echo "Rates use tbf (burst 6000 B, latency 300 ms); \`bursty\` is netem: 40 ms +-20 ms delay, Gilbert-Elliott"
  echo "loss (1% to bad, 10% back, 70% loss in bad, 0.1% in good), rate 1 mbit. Exploratory, one run each."
  echo
  uv run --no-sync python -c "
import sys; sys.path.insert(0,'scripts/pi')
from summarise_telemetry import MD_HEADER; print(MD_HEADER)"
} >"$report"

for sc in 64kbit 256kbit 1mbit 4mbit bursty; do
  echo "== $sc"
  rate="$sc"; [ "$sc" = bursty ] && rate=netem
  rsh "sudo systemctl stop kai-shape-guard.timer 2>/dev/null; sudo systemd-run --quiet --unit=kai-shape-guard --on-active=$guard_s sh -c 'tc qdisc del dev $IFACE root; true'" || true
  rsh 'systemctl is-active kai-shape-guard.timer >/dev/null' \
    || { echo "Pi-side undo timer not active: not shaping" >&2; exit 1; }
  shape "$rate"
  tlsenv=""; [ -n "${TLS_DIR:-}" ] && tlsenv="TLS_DIR=$TLS_DIR "
  rc=0
  rsh "cd ~/kai-edge && ${tlsenv}N=$N PERIOD_MS=$PERIOD_MS timeout $run_s ./run_edge.sh" \
    >"$out/shaping/$sc.log" 2>&1 || rc=$?
  clear_qdisc
  rsh 'sudo systemctl stop kai-shape-guard.timer 2>/dev/null; true' || true
  tel="$(rsh 'ls -t ~/kai-edge/logs/telemetry-*.msgpack 2>/dev/null | head -1' || true)"
  if [ "$rc" -eq 0 ] && [ -n "$tel" ] && scp -q "$PI:$tel" "$out/shaping/$sc.msgpack"; then
    uv run --no-sync python scripts/pi/summarise_telemetry.py "$out/shaping/$sc.msgpack" \
      --manifest "$manifest" --md-row "$sc" >>"$report"
  else
    echo "| $sc | run failed (exit $rc), see shaping/$sc.log | - | - | - | - | - |" >>"$report"
  fi
done
echo "report: $report"
