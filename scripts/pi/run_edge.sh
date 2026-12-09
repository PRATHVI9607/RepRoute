#!/usr/bin/env bash
# Pi: health checks, then replay through the edge runtime. Settings come from edge.env
# (written by export_bundle.sh) or the environment: CLOUD_HOST CLOUD_PORT N ALPHA PERIOD_MS
# EXPECT_BUNDLE_ID BUNDLE REPLAY TLS_DIR.  Log: ~/kai-edge/logs/edge-<time>.log
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
# edge.env supplies defaults only: variables already in the environment win
if [ -f edge.env ]; then
  while IFS='=' read -r k v; do
    [[ $k =~ ^[A-Z_]+$ ]] && [ -z "${!k:-}" ] && export "$k=$v"
  done < edge.env
fi
: "${CLOUD_HOST:?set CLOUD_HOST (the laptop IP) in edge.env or the environment}"
CLOUD_PORT="${CLOUD_PORT:-7400}"
N="${N:-100}"
ALPHA="${ALPHA:-0.05}"
REPLAY="${REPLAY:-replay.npz}"
if [ -z "${BUNDLE:-}" ]; then
  dirs=(bundle/*/)
  [ ${#dirs[@]} -eq 1 ] || { echo "set BUNDLE: found ${#dirs[@]} dirs under bundle/"; exit 1; }
  BUNDLE="${dirs[0]%/}"
fi
# mutual TLS when the device cert is there (make_certs.sh + export_bundle.sh), else plain TCP
TLS_DIR="${TLS_DIR:-$HOME/kai-edge/tls}"
tls=()
[ -f "$TLS_DIR/device.crt" ] && tls=(--tls-dir "$TLS_DIR")
mkdir -p logs
stamp="$(date +%Y%m%d-%H%M%S)"
log="logs/edge-$stamp.log"
common=(--bundle "$BUNDLE" --windows "$REPLAY" --host "$CLOUD_HOST" --port "$CLOUD_PORT"
        --expect-id "${EXPECT_BUNDLE_ID:-}" "${tls[@]}")
{
  echo "== $(date -Is) host=$(hostname) cloud=$CLOUD_HOST:$CLOUD_PORT bundle=$BUNDLE n=$N tls=${tls[1]:-off}"
  echo "== health checks"
  venv/bin/python edge_run.py check "${common[@]}"
  echo "== run"
  venv/bin/python edge_run.py run "${common[@]}" --n "$N" --alpha "$ALPHA" \
    --period-ms "${PERIOD_MS:-0}" --telemetry "logs/telemetry-$stamp.msgpack"
  echo "== done $(date -Is); throttle: $(vcgencmd get_throttled 2>/dev/null || echo n/a)"
} 2>&1 | tee "$log"
exit "${PIPESTATUS[0]}"
