#!/usr/bin/env bash
# Laptop: build the kai wheel + the locked edge requirements, optionally copy them to the Pi.
#   scripts/pi/build_edge_wheel.sh [user@pi-host]
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${OUT:-dist-pi}"
rm -rf "$OUT" && mkdir -p "$OUT"
uv build --wheel --out-dir "$OUT"
# exact versions from uv.lock (core deps + the `edge` extra): no torch, sklearn, pandas, scipy
uv export --frozen --no-dev --extra edge --no-hashes --no-emit-project 2>/dev/null \
  | grep -v '^ *#' > "$OUT/edge-requirements.txt"
cp scripts/pi/install.sh scripts/pi/run_edge.sh scripts/pi/profile.sh scripts/pi/edge_run.py \
   scripts/pi/profile_edge.py scripts/pi/kai-edge.service "$OUT/"
grep -E '^(onnxruntime|numpy|msgpack)==' "$OUT/edge-requirements.txt"
ls "$OUT"
if [ $# -ge 1 ]; then
  ssh "$1" 'mkdir -p ~/kai-edge'
  scp -r "$OUT"/* "$1:kai-edge/"
  echo "copied to $1:~/kai-edge ; next on the Pi: cd ~/kai-edge && bash install.sh"
else
  echo "copy with: scp -r $OUT/* <user>@<pi-ip>:kai-edge/   (mkdir ~/kai-edge on the Pi first)"
fi
