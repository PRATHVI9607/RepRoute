#!/usr/bin/env bash
# Pi: measure t_enc_ms per representation (warm-up, median + MAD) and peak RSS -> profiles/rpi4.json
# Run with the Pi idle (no other load); the governor should be `performance`.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
# edge.env supplies defaults only: variables already in the environment win
if [ -f edge.env ]; then
  while IFS='=' read -r k v; do
    [[ $k =~ ^[A-Z_]+$ ]] && [ -z "${!k:-}" ] && export "$k=$v"
  done < edge.env
fi
REPLAY="${REPLAY:-replay.npz}"
if [ -z "${BUNDLE:-}" ]; then
  dirs=(bundle/*/)
  [ ${#dirs[@]} -eq 1 ] || { echo "set BUNDLE: found ${#dirs[@]} dirs under bundle/"; exit 1; }
  BUNDLE="${dirs[0]%/}"
fi
echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
echo "throttle before: $(vcgencmd get_throttled 2>/dev/null || echo n/a)"
# core 3: on a Pi every core is equal, and core 0 takes most interrupts
venv/bin/python profile_edge.py --bundle "$BUNDLE" --windows "$REPLAY" --core "${PI_CORE:-3}" \
  --out profiles/rpi4.json --repeats "${REPEATS:-60}"
echo "throttle after:  $(vcgencmd get_throttled 2>/dev/null || echo n/a)"
echo "fetch on the laptop:  scp <user>@<pi-ip>:kai-edge/profiles/rpi4.json transfer/<ds>/artifacts/profiles/"
