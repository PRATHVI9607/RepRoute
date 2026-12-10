#!/usr/bin/env bash
# Laptop: the Pi product-readiness chain, one stage after another (exploratory measurements).
#   PI=user@host DS=har DEVICE=<cert name> TLS_DIR=<laptop pki dir> scripts/pi/product_tests.sh [stage ...]
# Stages (default: all, in this order):
#   deploy  rebuild the edge wheel, reinstall on the Pi, export bundle + certs, install both services
#   live    TLS cloud service + 30 min edge stream with Pi health samples; checks the /api/live view
#   tls     plain TCP vs mutual TLS, interleaved, same bundle and windows (TLS overhead)
#   fault   scripts/pi/fault_test.sh a-d (needs the enabled edge service)
#   shape   scripts/pi/shape.sh (edge service stopped)
#   load    scripts/load_test.py, full K list (laptop only)
#   e7      scripts/pi/e7_pi.py (sim vs Pi, exploratory H7)
# Logs: ~/.cache/kai/product/<stamp>/<stage>.log; results in experiments/pi/<date>/ and experiments/load/.
# notify-send on every stage start, OK, FAIL and at the end. A failed stage does not stop later ones,
# except deploy (everything after it needs the new code on the Pi).
# Final state: cloud service stopped, edge service stopped (enabled), Pi Wi-Fi on, no qdisc.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
PI="${PI:-hikigaya@fuyutsuki.local}"
DS="${DS:-har}"
DEVICE="${DEVICE:-fuyutsuki}"
TLS_DIR="$(readlink -f "${TLS_DIR:-$HOME/.config/kai/pki}")"
export KAI_WORK="${KAI_WORK:-transfer/$DS}"
day="$(date +%F)"
out="experiments/pi/$day"
logs="$HOME/.cache/kai/product/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out" "$logs"
stages=("$@")
[ ${#stages[@]} -gt 0 ] || stages=(deploy live tls fault shape load e7)
telemetry="$KAI_WORK/experiments/live/cloud-telemetry.jsonl"

note() { echo "== $(date -Is) $*"; notify-send "kai product tests" "$*" 2>/dev/null || true; }
rsh() { ssh -o ConnectTimeout=10 "$PI" "$@"; }
pi_health() { rsh 'echo "$(vcgencmd measure_temp) $(vcgencmd get_throttled) mem_avail_mb=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)"'; }

st_deploy() {
  systemctl --user stop kai-cloud 2>/dev/null || true   # a transient soak cloud may hold the port
  rsh 'sudo systemctl stop kai-edge 2>/dev/null; true'
  scripts/pi/build_edge_wheel.sh "$PI" || return 1
  rsh 'cd ~/kai-edge && bash install.sh' || return 1
  rsh 'rm -rf ~/kai-edge/bundle'   # one bundle on the Pi: run_edge.sh picks the only one
  DEVICE="$DEVICE" KAI_PKI="$TLS_DIR" scripts/pi/export_bundle.sh "$DS" "$PI" || return 1
  rsh 'test -f ~/kai-edge/tls/device.crt' || { echo "no device cert on the Pi"; return 1; }
  local bid; bid="$(rsh 'basename ~/kai-edge/bundle/*')"   # the bundle just exported
  DS="$DS" BUNDLE_ID="$bid" TLS_DIR="$TLS_DIR" deploy/install-cloud-service.sh || return 1
  systemctl --user start kai-cloud || return 1
  sleep 10
  rsh 'cd ~/kai-edge && bash install.sh --service && sleep 5 && sudo systemctl stop kai-edge' || return 1
  systemctl --user is-active kai-cloud
}

st_live() {
  systemctl --user restart kai-cloud && sleep 10
  local before; before=$(wc -l <"$telemetry" 2>/dev/null || echo 0)
  rsh 'cd ~/kai-edge || exit 1; mkdir -p soak; H=soak/health-tls-$(date +%Y%m%d-%H%M%S).csv
    echo "t_unix,temp_c,throttled,mem_avail_mb,edge_rss_mb,load1" > $H
    ( while true; do t=$(vcgencmd measure_temp | tr -dc "0-9."); th=$(vcgencmd get_throttled | cut -d= -f2)
      ma=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)
      rss=$(ps -C python -o rss= 2>/dev/null | awk "{s+=\$1} END{print int(s/1024)}")
      echo "$(date +%s),$t,$th,$ma,${rss:-0},$(cut -d" " -f1 /proc/loadavg)" >> $H; sleep 30; done ) >/dev/null 2>&1 &  # own statement: $! must be the loop
    hp=$!; N=1800 PERIOD_MS=1000 ./run_edge.sh; rc=$?; kill $hp; exit $rc' || return 1
  local after; after=$(wc -l <"$telemetry")
  echo "cloud telemetry lines added: $((after - before))"
  REPROUTE_LIVE_TELEMETRY="$telemetry" PYTHONPATH=backend uv run --no-sync --with fastapi python - <<'EOF'
from app import live
s = live.snapshot(window_s=600)
print({k: s[k] for k in ("status", "peers")}, s["stats"])
assert s["peers"].get("fuyutsuki"), "no records from the Pi's certificate name"
EOF
  local h; h=$(rsh 'ls -t ~/kai-edge/soak/health-tls-*.csv | head -1')
  local tel; tel=$(rsh 'ls -t ~/kai-edge/logs/telemetry-*.msgpack | head -1')
  scp -q "$PI:$h" "$out/health-tls-soak.csv" && scp -q "$PI:$tel" "$out/telemetry-tls-soak.msgpack"
  uv run --no-sync python scripts/pi/soak_report.py --health "$out/health-tls-soak.csv" \
    --manifest "$(manifest)" "$out/telemetry-tls-soak.msgpack" --json "$out/tls-soak.json" \
    | tee "$out/tls-soak.md"
}

manifest() { ls -d "$KAI_WORK"/artifacts/bundles/"$(rsh 'basename ~/kai-edge/bundle/*')"/manifest.json; }

st_tls() {  # interleaved plain / TLS, 200 windows at 500 ms each, cloud by hand on the same port
  systemctl --user stop kai-cloud; rsh 'sudo systemctl stop kai-edge'
  local b; b="$(dirname "$(manifest)")"
  printf '%s\n\n' "# Plain TCP vs mutual TLS on the Pi ($day, exploratory)" >"$out/tls-overhead.md"
  uv run --no-sync python -c "
import sys; sys.path.insert(0,'scripts/pi')
from summarise_telemetry import MD_HEADER; print(MD_HEADER)" >>"$out/tls-overhead.md"
  for i in 1 2; do
    for mode in plain tls; do
      local arg=(--allow-plain); [ "$mode" = tls ] && arg=(--tls-dir "$TLS_DIR")
      CUDA_VISIBLE_DEVICES= uv run --no-sync kai cloud "$b" --host 0.0.0.0 --port 7400 "${arg[@]}" &
      local cp=$!; sleep 10
      local env="N=200 PERIOD_MS=500"; [ "$mode" = plain ] && env="$env TLS_DIR=/nonexistent"
      rsh "cd ~/kai-edge && $env ./run_edge.sh" >"$logs/tls-$mode-$i.log" 2>&1 || echo "$mode $i FAILED"
      kill "$cp"; wait "$cp" 2>/dev/null
      local tel; tel=$(rsh 'ls -t ~/kai-edge/logs/telemetry-*.msgpack | head -1')
      scp -q "$PI:$tel" "$out/tls-$mode-$i.msgpack"
      uv run --no-sync python scripts/pi/summarise_telemetry.py "$out/tls-$mode-$i.msgpack" \
        --manifest "$(manifest)" --md-row "$mode run $i" >>"$out/tls-overhead.md"
    done
  done
  cat "$out/tls-overhead.md"
}

st_fault() {
  systemctl --user start kai-cloud
  PI="$PI" DS="$DS" TLS_DIR="$TLS_DIR" scripts/pi/fault_test.sh
}

st_shape() {
  rsh 'sudo systemctl stop kai-edge'
  systemctl --user start kai-cloud && sleep 10
  PI="$PI" IFACE=wlan0 N=100 PERIOD_MS=500 scripts/pi/shape.sh
}

st_load() { uv run --no-sync python scripts/load_test.py; }

st_e7() {
  systemctl --user stop kai-cloud; rsh 'sudo systemctl stop kai-edge'
  uv run --no-sync python scripts/pi/e7_pi.py --pi "$PI" --cloud-host "$(rsh 'echo $SSH_CLIENT' | cut -d' ' -f1)" \
    --tls-dir "$TLS_DIR" --out "$out"
}

failed=()
for s in "${stages[@]}"; do
  note "start $s"
  echo "before: $(pi_health 2>&1)" >"$logs/$s.log"
  if "st_$s" >>"$logs/$s.log" 2>&1; then
    note "$s OK"
  else
    note "$s FAIL (log $logs/$s.log)"; failed+=("$s")
    [ "$s" = deploy ] && break
  fi
  echo "after: $(pi_health 2>&1)" >>"$logs/$s.log"
done
systemctl --user stop kai-cloud 2>/dev/null; rsh 'sudo systemctl stop kai-edge; sudo tc qdisc del dev wlan0 root 2>/dev/null; sudo nmcli radio wifi on; true'
note "ALL DONE; failed: ${failed[*]:-none}; logs $logs"
