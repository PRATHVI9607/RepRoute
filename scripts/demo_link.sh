#!/usr/bin/env bash
# Edge <-> cloud demo on two terminals (one laptop) or two laptops on the same network.
#   scripts/demo_link.sh pack  [TLS=1]          stage bundle + 500 HAR test windows (+ certs) in $STAGE
#   scripts/demo_link.sh cloud                  cloud: one line per window; telemetry for the Live edge page
#   scripts/demo_link.sh edge  [CLOUD=<ip>]     edge: replays the windows, 1 per PERIOD_MS
# Env: DS (har | sleepedf), BUNDLE_ID (default: newest), STAGE (dist-pi/demo), PORT (7400),
#      PERIOD_MS (1000), N (500), KAI_PKI (~/.config/kai/pki), DEVICE (demo-edge).
# TLS: a stage packed with TLS=1 holds the edge's certificate; cloud and edge then both use mutual TLS
# (ADR 0035), and the cloud listens on the network. Without it the cloud stays on 127.0.0.1.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
DS="${DS:-har}"
STAGE="${STAGE:-dist-pi/demo}"
PORT="${PORT:-7400}"
PKI="${KAI_PKI:-$HOME/.config/kai/pki}"
DEVICE="${DEVICE:-demo-edge}"
export KAI_WORK="${KAI_WORK:-transfer/$DS}" CUDA_VISIBLE_DEVICES=
bundle() {
  local d=("$STAGE"/bundle/*/)
  [ ${#d[@]} -eq 1 ] && [ -d "${d[0]}" ] || { echo "no staged bundle in $STAGE: run '$0 pack' first" >&2; exit 1; }
  echo "${d[0]%/}"
}

case "${1:-}" in
pack)
  OUT="$STAGE" scripts/pi/export_bundle.sh "$DS" "" "${BUNDLE_ID:-}" "${N:-500}"
  if [ "${TLS:-0}" = 1 ]; then
    [ -f "$PKI/ca.crt" ] && [ -f "$PKI/cloud.crt" ] || { echo "no CA/cloud cert: scripts/pi/make_certs.sh ca && scripts/pi/make_certs.sh cloud" >&2; exit 1; }
    [ -f "$PKI/$DEVICE.crt" ] || scripts/pi/make_certs.sh device "$DEVICE"
    (umask 077; mkdir -p "$STAGE/tls")
    cp "$PKI/ca.crt" "$STAGE/tls/ca.crt"
    cp "$PKI/$DEVICE.crt" "$STAGE/tls/device.crt"
    install -m 600 "$PKI/$DEVICE.key" "$STAGE/tls/device.key"
    echo "TLS: $STAGE/tls holds the private key of '$DEVICE': copy it only to your own edge machine"
  fi
  echo "edge laptop: copy $STAGE to the same path in its clone of this repo, then run '$0 edge CLOUD=<this laptop ip>'"
  ;;
cloud)
  b="$(bundle)"
  if [ -d "$STAGE/tls" ]; then
    args=(--host 0.0.0.0 --tls-dir "$PKI")
    ip="$(ip -4 route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p')"
    echo "cloud on ${ip:-<this laptop ip>}:$PORT, mutual TLS. Edge laptop: $0 edge CLOUD=${ip:-<ip>}"
    echo "firewall (ufw): sudo ufw allow from <edge ip> to any port $PORT proto tcp"
  else
    args=(--host 127.0.0.1)
    echo "cloud on 127.0.0.1:$PORT (this laptop only). Second terminal: $0 edge"
  fi
  mkdir -p "$KAI_WORK/experiments/live"
  exec uv run --no-sync kai cloud "$b" --port "$PORT" "${args[@]}" --echo \
    --telemetry-out "$KAI_WORK/experiments/live/cloud-telemetry.jsonl"
  ;;
edge)
  b="$(bundle)"
  tls=(); [ -d "$STAGE/tls" ] && tls=(--tls-dir "$STAGE/tls")
  exec uv run --no-sync python scripts/pi/edge_run.py run --bundle "$b" --windows "$STAGE/replay.npz" \
    --host "${CLOUD:-127.0.0.1}" --port "$PORT" --n "${N:-500}" --period-ms "${PERIOD_MS:-1000}" \
    --telemetry "$STAGE/edge-telemetry.msgpack" "${tls[@]}"
  ;;
*) sed -n 2,9p "$0"; exit 2 ;;
esac
