#!/usr/bin/env bash
# Render deploy/kai-cloud.service into ~/.config/systemd/user/ and daemon-reload. Does not start it.
#   DS=har BUNDLE_ID=<id> [PORT=7400] TLS_DIR=/abs/dir | PLAIN=1 deploy/install-cloud-service.sh
# BUNDLE_ID may be omitted when transfer/$DS/artifacts/bundles holds exactly one bundle.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
ds="${DS:-har}"
work="${KAI_WORK_DIR:-$repo/transfer/$ds}"
port="${PORT:-7400}"
uv_bin="$(command -v uv)" || { echo "uv not found in PATH" >&2; exit 1; }
if [ -z "${BUNDLE_ID:-}" ]; then
  mapfile -t found < <(find "$work/artifacts/bundles" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null)
  [ ${#found[@]} -eq 1 ] || { echo "set BUNDLE_ID: found ${#found[@]} bundles in $work/artifacts/bundles" >&2; exit 1; }
  BUNDLE_ID="${found[0]}"
fi
[ -f "$work/artifacts/bundles/$BUNDLE_ID/manifest.json" ] || { echo "no bundle $BUNDLE_ID under $work" >&2; exit 1; }
if [ -n "${TLS_DIR:-}" ]; then
  [ -d "$TLS_DIR" ] || { echo "TLS_DIR $TLS_DIR is not a directory" >&2; exit 1; }
  tls=" --tls-dir $(readlink -f "$TLS_DIR")"
elif [ "${PLAIN:-0}" = 1 ]; then
  tls=" --allow-plain"  # anyone on the LAN can send frames: trusted networks only
else
  echo "set TLS_DIR (mutual TLS), or PLAIN=1 to listen on 0.0.0.0 without TLS" >&2; exit 1
fi
out="${UNIT_DIR:-$HOME/.config/systemd/user}"
mkdir -p "$out" "$work/experiments/live"
sed -e "s|@REPO@|$repo|g" -e "s|@UV@|$uv_bin|g" -e "s|@WORK@|$work|g" \
    -e "s|@BUNDLE@|$BUNDLE_ID|g" -e "s|@PORT@|$port|g" -e "s|@TLS@|$tls|g" \
    "$repo/deploy/kai-cloud.service" > "$out/kai-cloud.service"
[ -n "${UNIT_DIR:-}" ] || systemctl --user daemon-reload
echo "wrote $out/kai-cloud.service (bundle $BUNDLE_ID, port $port,$tls)"
echo "start: systemctl --user start kai-cloud   logs: journalctl --user -u kai-cloud -f"
echo "to survive logout: loginctl enable-linger \$USER"
