#!/usr/bin/env bash
# Laptop: stage one fold's edge bundle + a small replay subset (HAR or Sleep-EDF only), then copy it
# to the Pi. Never SHHS: NSRR data and ids must not leave this machine.
#   scripts/pi/export_bundle.sh <har|sleepedf> [user@pi-host] [bundle_id] [N=100]
# Env: PORT (7400), LAPTOP_IP (auto), OUT (staging dir, default dist-pi/stage)
set -euo pipefail
cd "$(dirname "$0")/../.."
ds="${1:?usage: export_bundle.sh <har|sleepedf> [user@pi-host] [bundle_id] [N]}"
pi="${2:-}"
id="${3:-}"
n="${4:-100}"
case "$ds" in har | sleepedf) ;; *) echo "refused: only har or sleepedf may leave this machine"; exit 1 ;; esac
export KAI_WORK="transfer/$ds" CUDA_VISIBLE_DEVICES=
bundles="$KAI_WORK/artifacts/bundles"
[ -n "$id" ] || id="$(ls -t "$bundles" | head -1)"
b="$bundles/$id"
[ -f "$b/manifest.json" ] || { echo "no bundle $b"; exit 1; }
read -r dataset split rep fold seed < <(python3 -c "
import json,sys; m=json.load(open('$b/manifest.json'))
print(m['dataset_id'], m['split_id'], m['repeat'], m['fold'], m['seed'])")
case "$dataset" in har* | sleepedf*) ;; *) echo "refused: bundle dataset is $dataset"; exit 1 ;; esac
stage="${OUT:-dist-pi/stage}"
rm -rf "$stage" && mkdir -p "$stage/bundle"
cp -r "$b" "$stage/bundle/$id"
fold_dir="$KAI_WORK/artifacts/folds/$split/s${seed}_r${rep}f${fold}"
nice -n 10 uv run --no-sync kai replay "$fold_dir" "$stage/replay.npz" --n "$n" "dataset=$ds"
ip="${LAPTOP_IP:-$(ip -4 route get 1.1.1.1 | sed -n 's/.* src \([0-9.]*\).*/\1/p')}"
port="${PORT:-7400}"
cat > "$stage/edge.env" <<ENV
CLOUD_HOST=$ip
CLOUD_PORT=$port
EXPECT_BUNDLE_ID=$id
N=$n
ENV
echo "staged $dataset bundle $id, $n windows, cloud $ip:$port"
if [ -n "$pi" ]; then
  ssh "$pi" 'mkdir -p ~/kai-edge/bundle'
  scp -r "$stage/bundle/$id" "$pi:kai-edge/bundle/"
  scp "$stage/replay.npz" "$stage/edge.env" "$pi:kai-edge/"
fi
cat <<MSG

laptop (cloud, keep running):
  KAI_WORK=$KAI_WORK CUDA_VISIBLE_DEVICES= uv run --no-sync kai cloud $b --host 0.0.0.0 --port $port
Pi:
  cd ~/kai-edge && ./run_edge.sh
MSG
