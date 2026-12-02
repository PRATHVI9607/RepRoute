#!/usr/bin/env bash
# SHHS confirmatory pipeline (pre-registration 2026-11-10 + ADR 0032). Run from the repo root after
# scripts/fetch_shhs.py has finished (it leaves transfer/shhs/data/raw/FETCH_OK).
set -euo pipefail
export KAI_WORK=transfer/shhs
run() { uv run --no-sync "$@"; }
# wait for the download unit (kai-shhs-dl) if it is still running
while [ ! -f "$KAI_WORK/data/raw/FETCH_OK" ] && systemctl --user is-active -q kai-shhs-dl; do sleep 60; done
test -f "$KAI_WORK/data/raw/FETCH_OK" || { echo "download not finished" >&2; exit 1; }

run python scripts/prepare_shhs.py
# f_raw: best inner-CV macro-F1 on fold r0f0's training participants (every candidate is recorded)
run python scripts/select_reference.py dataset=shhs
pick=$(run python - <<'EOF'
import json
rows = [json.loads(l) for l in open("experiments/model_search/shhs-v1.jsonl")]
print(max(rows, key=lambda r: r["inner_f1_mean"])["candidate"].split()[0])
EOF
)
sed -i "s/^f_raw: .*/f_raw: $pick  # chosen by scripts\/select_reference.py (inner CV on training participants of r0f0)/" configs/dataset/shhs.yaml
echo "f_raw = $pick"

run kai folds --folds 5 --repeats 1 dataset=shhs
for e in e1 e2 e3 e3s e5 e8 e10; do run kai exp "$e" dataset=shhs; done
run python scripts/report.py --out docs/research/results-shhs.md --dataset "SHHS (confirmatory)"
