#!/usr/bin/env bash
# Laptop: fault-injection scenarios for the cloud (user service kai-cloud) and the Pi edge service.
#   scripts/pi/fault_test.sh [a b c d]          default: all four
#   a  cloud stopped mid-run, then restarted: edge fails (EdgeLinkError), systemd restarts it
#   b  Pi Wi-Fi off for 20 s (a timer on the Pi switches it back on regardless of this script)
#   c  Pi reboot mid-run: the enabled service must come back after boot
#   d  cloud started only after the edge: the edge waits with backoff and connects
# Env: PI=user@host  DS=har  X=90 (resume budget, s)  DOWN_S=10  WIFI_OFF_S=20  TLS_DIR=...
# "Stream resumed" = the cloud telemetry file (transfer/$DS/experiments/live/cloud-telemetry.jsonl)
# gains new lines. Needs: the cloud unit installed (deploy/install-cloud-service.sh), kai-edge enabled
# on the Pi, passwordless sudo and nmcli on the Pi. Do not run it during another measurement.
# Final state: cloud running, Pi Wi-Fi on, kai-edge in the state it had at the start.
set -u
cd "$(dirname "$0")/../.."
PI="${PI:-hikigaya@fuyutsuki.local}"
DS="${DS:-har}"
X="${X:-90}"
DOWN_S="${DOWN_S:-10}"
WIFI_OFF_S="${WIFI_OFF_S:-20}"
work="${KAI_WORK_DIR:-$PWD/transfer/$DS}"
tel="$work/experiments/live/cloud-telemetry.jsonl"
day="$(date +%F)"
out="experiments/pi/$day"
mkdir -p "$out"
report="$out/fault-report.md"
scenarios=("$@"); [ ${#scenarios[@]} -gt 0 ] || scenarios=(a b c d)

rsh() { ssh -o BatchMode=yes -o ConnectTimeout=8 "$PI" "$@"; }
now() { date +%s.%N; }
since() { awk -v a="$1" -v b="$(now)" 'BEGIN{printf "%.1f", b-a}'; }
count() { [ -f "$tel" ] && wc -l <"$tel" || echo 0; }
log() { echo "[$(date +%T)] $*"; }

# wait until the cloud telemetry has >= 3 new lines since $1 (a line count); <= $2 seconds
wait_growth() {
  local base="$1" limit="$2" t0; t0="$(now)"
  while [ "$(count)" -lt $((base + 3)) ]; do
    [ "$(awk -v a="$t0" -v b="$(now)" 'BEGIN{print (b-a > '"$limit"')}')" = 1 ] && return 1
    sleep 1
  done
}
wait_ssh() {  # $1 = up|down, $2 = limit s
  local t0; t0="$(now)"
  while true; do
    if rsh true 2>/dev/null; then [ "$1" = up ] && return 0; else [ "$1" = down ] && return 0; fi
    [ "$(awk -v a="$t0" -v b="$(now)" 'BEGIN{print (b-a > '"$2"')}')" = 1 ] && return 1
    sleep 1
  done
}

cloud_up() {
  systemctl --user cat kai-cloud >/dev/null 2>&1 || DS="$DS" TLS_DIR="${TLS_DIR:-}" PLAIN="${PLAIN:-0}" deploy/install-cloud-service.sh
  systemctl --user start kai-cloud
}
start_stream() {  # fresh edge run, wait for decisions to arrive
  cloud_up
  rsh 'sudo systemctl reset-failed kai-edge; sudo systemctl restart kai-edge' || return 1
  local b; b="$(count)"
  wait_growth "$b" 60
}
edge_events() {  # $1 = epoch on the Pi; prints "<EdgeLinkError lines> <service starts>"
  rsh "journalctl -u kai-edge --since @$1 --no-pager | awk '/EdgeLinkError/{e++} /Started kai-edge/{s++} END{print e+0, s+0}'"
}

edge_was_active="$(rsh 'systemctl is-active kai-edge' 2>/dev/null || echo unknown)"
restore() {  # guaranteed final state, best effort (the Pi-side timers cover an unreachable Pi)
  systemctl --user start kai-cloud 2>/dev/null
  rsh 'sudo nmcli radio wifi on' 2>/dev/null
  case "$edge_was_active" in
    active) rsh 'sudo systemctl start kai-edge' 2>/dev/null ;;
    inactive) rsh 'sudo systemctl stop kai-edge' 2>/dev/null ;;
  esac
}
trap restore EXIT
trap 'exit 130' INT TERM

rows=()
record() { rows+=("| $1 | $2 | $3 | $4 |"); log "$1: $2 $4"; }

scenario_a() {
  local t0pi t base ev r
  start_stream || { record "a cloud killed" FAIL "-" "stream did not start"; return; }
  t0pi="$(rsh date +%s)"
  systemctl --user stop kai-cloud; sleep "$DOWN_S"
  base="$(count)"
  ev="$(edge_events "$t0pi")"
  systemctl --user start kai-cloud; t="$(now)"
  if wait_growth "$base" "$X"; then
    r="PASS"; case "$ev" in 0\ *) r="FAIL" ;; esac
    record "a cloud killed" "$r" "$(since "$t") s" "edge (EdgeLinkError lines, starts) after ${DOWN_S} s outage: $ev; budget $X s"
  else
    record "a cloud killed" FAIL ">$X s" "no new decisions; edge events: $ev"
  fi
}

scenario_b() {
  rsh 'command -v nmcli >/dev/null' || { record "b wifi down" SKIP "-" "no nmcli on the Pi"; return; }
  start_stream || { record "b wifi down" FAIL "-" "stream did not start"; return; }
  local t0pi t base ev=""
  t0pi="$(rsh date +%s)"
  # undo first: the Pi switches Wi-Fi on again after $((WIFI_OFF_S + 5)) s whatever happens to this script
  rsh "sudo systemctl stop kai-wifi-guard.timer 2>/dev/null; sudo systemd-run --quiet --unit=kai-wifi-guard --on-active=$((WIFI_OFF_S + 5)) nmcli radio wifi on" \
    || { record "b wifi down" FAIL "-" "could not arm the Pi-side undo, nothing was changed"; return; }
  rsh 'systemctl is-active kai-wifi-guard.timer >/dev/null' \
    || { record "b wifi down" FAIL "-" "Pi-side undo timer not active, nothing was changed"; return; }
  base="$(count)"; t="$(now)"
  timeout 8 ssh -o BatchMode=yes "$PI" 'sudo nmcli radio wifi off' >/dev/null 2>&1
  log "Wi-Fi off; waiting for the Pi to return (undo armed on the Pi)"
  if ! wait_ssh up $((WIFI_OFF_S + 120)); then
    record "b wifi down" FAIL ">$((WIFI_OFF_S + 120)) s" "Pi not reachable again; check it by hand"; return
  fi
  local t_ssh; t_ssh="$(since "$t")"
  ev="$(edge_events "$t0pi")"
  if wait_growth "$base" "$X"; then
    record "b wifi down" PASS "$(since "$t") s" "off ${WIFI_OFF_S} s; Pi reachable after ${t_ssh} s; edge (EdgeLinkError lines, starts): $ev; budget $X s after return"
  else
    record "b wifi down" FAIL ">$X s" "Pi back after ${t_ssh} s but no new decisions; edge events: $ev"
  fi
}

scenario_c() {
  rsh 'systemctl is-enabled kai-edge >/dev/null' \
    || { record "c pi reboot" FAIL "-" "kai-edge not enabled on the Pi (install.sh --service), nothing was changed"; return; }
  start_stream || { record "c pi reboot" FAIL "-" "stream did not start"; return; }
  local t base
  t="$(now)"
  timeout 8 ssh -o BatchMode=yes "$PI" 'sudo systemctl reboot' >/dev/null 2>&1
  wait_ssh down 60 || { record "c pi reboot" FAIL "-" "Pi did not go down"; return; }
  sleep 5; base="$(count)"   # in-flight decisions have landed
  if ! wait_ssh up 300; then record "c pi reboot" FAIL ">300 s" "Pi not reachable after reboot"; return; fi
  local t_boot; t_boot="$(since "$t")"
  if wait_growth "$base" "$X"; then
    record "c pi reboot" PASS "$(since "$t") s" "Pi reachable after ${t_boot} s; stream resumed from boot (budget $X s after ssh is up)"
  else
    record "c pi reboot" FAIL ">$X s" "Pi up after ${t_boot} s but the service did not stream: $(rsh 'systemctl is-active kai-edge' 2>/dev/null)"
  fi
}

scenario_d() {
  rsh 'sudo systemctl stop kai-edge'; systemctl --user stop kai-cloud
  rsh 'sudo systemctl reset-failed kai-edge; sudo systemctl start kai-edge' || { record "d cloud late" FAIL "-" "cannot start edge"; return; }
  local base t0pi t
  t0pi="$(rsh date +%s)"; sleep "$DOWN_S"
  base="$(count)"; systemctl --user start kai-cloud; t="$(now)"
  if wait_growth "$base" "$X"; then
    record "d cloud late" PASS "$(since "$t") s" "cloud started ${DOWN_S} s after the edge; edge (EdgeLinkError lines, starts): $(edge_events "$t0pi"); budget $X s"
  else
    record "d cloud late" FAIL ">$X s" "edge did not connect; edge events: $(edge_events "$t0pi")"
  fi
}

for s in "${scenarios[@]}"; do
  log "scenario $s"
  case "$s" in a) scenario_a ;; b) scenario_b ;; c) scenario_c ;; d) scenario_d ;; *) echo "unknown scenario $s" >&2 ;; esac
done

{
  echo "# Fault test ($day)"
  echo
  echo "Pi \`$PI\`, dataset $DS, resume budget $X s. Resume = new lines in the cloud telemetry. Exploratory."
  echo
  echo "| scenario | result | time to resume | detail |"
  echo "|---|---|---|---|"
  printf '%s\n' "${rows[@]}"
} >"$report"
echo "report: $report"
grep -q '| FAIL |' "$report" && exit 1
exit 0
