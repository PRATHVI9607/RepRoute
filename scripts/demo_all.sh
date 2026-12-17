#!/usr/bin/env bash
# Whole demo in one go: opens one terminal window per part so each shows its own log.
#   dashboard  make demo            UI :5173, API :8000
#   cloud      make demo-cloud      :7400, one line per received window
#   bench      make bench-service   :8766 for /bench Live slice (token printed in its window)
#   edge       make demo-edge       waits for the cloud, then streams N windows
# The dashboard window also runs the SHHS replay service (:8765) when transfer/shhs exists.
# Tokens are passed to the page (VITE_*), so nothing needs pasting.
# Env: N (500), PERIOD_MS (1000), BENCH=0 skips the bench service, SHHS=0 skips the SHHS replay,
#      SPREAD=0 keeps all windows here
#      (on Hyprland each window otherwise goes to its own empty workspace),
#      BENCH_WINDOWS (data/processed/pu.npz), BENCH_BUNDLE (newest pu-v1 bundle).
# Close a window (or Ctrl+C in it) to stop that part.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

TERM_APP="${TERMINAL:-}"
for t in kitty konsole gnome-terminal alacritty foot wezterm xterm; do
  [ -n "$TERM_APP" ] && break
  command -v "$t" >/dev/null && TERM_APP="$t"
done
[ -n "$TERM_APP" ] || { echo "no terminal emulator found; run the make targets in separate terminals" >&2; exit 1; }

busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
ports=(5173 8000 7400)
[ "${BENCH:-1}" = 1 ] && ports+=(8766)
for p in "${ports[@]}"; do
  if busy "$p"; then
    echo "port $p is already in use. Stop the old copy first, e.g.:" >&2
    echo "  systemctl --user stop kai-demo kai-cloud-demo kai-bench   (or Ctrl+C in its terminal)" >&2
    exit 1
  fi
done
[ -f dist-pi/demo/replay.npz ] || { echo "no demo stage: run 'make demo-pack' first" >&2; exit 1; }

# Hyprland: give each window its own empty workspace (2..10), so Super+<n> switches between logs
FREE_WS=()
if [ "${SPREAD:-1}" = 1 ] && command -v hyprctl >/dev/null && hyprctl version >/dev/null 2>&1; then
  mapfile -t FREE_WS < <(hyprctl workspaces -j | python3 -c '
import json, sys
used = {w["id"] for w in json.load(sys.stdin) if w["windows"] > 0}
print("\n".join(str(i) for i in range(2, 11) if i not in used))')
fi
PLACED=()
# place TITLE: move the window with this title to the next free workspace once it appears
place() {
  [ ${#FREE_WS[@]} -gt 0 ] || return 0
  local ws="${FREE_WS[0]}"
  FREE_WS=("${FREE_WS[@]:1}")
  local addr=""
  for _ in $(seq 1 50); do
    addr=$(hyprctl clients -j | python3 -c '
import json, sys
print(next((c["address"] for c in json.load(sys.stdin) if c["title"] == sys.argv[1]), ""))' "$1")
    [ -n "$addr" ] && break
    sleep 0.1
  done
  [ -n "$addr" ] || return 0
  # Hyprland >= 0.57 takes Lua dispatchers; older releases take the classic form
  if hyprctl dispatch "hl.dsp.window.move({ window = \"address:$addr\", workspace = $ws, follow = false })" | grep -qx ok \
    || hyprctl dispatch movetoworkspacesilent "$ws,address:$addr" | grep -qx ok; then
    PLACED+=("$1 -> workspace $ws")
  fi
}

# open TITLE CMD: a new window that keeps its log on screen after the command ends
open() {
  local cmd="cd '$PWD' && $2; echo; echo '[$1 stopped; press Enter to close]'; read -r"
  case "$TERM_APP" in
    kitty) kitty --title "$1" bash -lc "$cmd" ;;
    konsole) konsole -p tabtitle="$1" -e bash -lc "$cmd" ;;
    gnome-terminal) gnome-terminal --title="$1" -- bash -lc "$cmd" ;;
    *) "$TERM_APP" -e bash -lc "$cmd" ;;
  esac >/dev/null 2>&1 &
  disown
  place "$1"
}

token() { python3 -c 'import secrets; print(secrets.token_urlsafe(24))'; }
# newest bundle in $1 whose manifest names dataset $2
newest_bundle() {
  local d
  for d in $(ls -td "$1"/*/ 2>/dev/null); do
    grep -q "\"dataset_id\": *\"$2\"" "$d/manifest.json" 2>/dev/null && { echo "${d%/}"; return; }
  done
}

# bench (/bench Live slice): public Paderborn windows; the page gets the token and connects itself
if [ "${BENCH:-1}" = 1 ]; then
  BENCH_WINDOWS="${BENCH_WINDOWS:-data/processed/pu.npz}"
  BENCH_BUNDLE="${BENCH_BUNDLE:-$(newest_bundle artifacts/bundles pu-v1)}"
  if [ -f "$BENCH_WINDOWS" ] && [ -n "$BENCH_BUNDLE" ]; then
    export REPROUTE_BENCH_TOKEN VITE_BENCH_TOKEN
    REPROUTE_BENCH_TOKEN="$(token)"
    VITE_BENCH_TOKEN="$REPROUTE_BENCH_TOKEN"
  else
    echo "bench skipped: need $BENCH_WINDOWS and a pu-v1 bundle in artifacts/bundles" >&2
    BENCH=0
  fi
fi

# SHHS replay (/shhs-replay): local only (NSRR DUA); make demo starts it when REPROUTE_REPLAY_TOKEN is set
SHHS_ROOT="$PWD/transfer/shhs"
if [ "${SHHS:-1}" = 1 ] && [ -f "$SHHS_ROOT/data/processed/shhs.npz" ] \
  && SHHS_BUNDLE="$(newest_bundle "$SHHS_ROOT/artifacts/bundles" shhs-v1)" && [ -n "$SHHS_BUNDLE" ]; then
  if busy 8765; then
    echo "port 8765 is already in use: SHHS replay skipped" >&2
  else
    # first participant the bundle's fold held out as test; prints an index, never an ID
    participant="$(uv run --no-sync python - "$SHHS_ROOT" "$SHHS_BUNDLE" <<'PY' 2>/dev/null || echo 0
import json, sys
from pathlib import Path
import numpy as np
root, bundle = Path(sys.argv[1]), Path(sys.argv[2])
m = json.loads((bundle / "manifest.json").read_text())
(split,) = list((root / "data/splits").glob(f"*_{m['split_id']}.json"))
fold = next(f for f in json.loads(split.read_text())["folds"]
            if f["fold"] == m["fold"] and f.get("repeat", 0) == m["repeat"])
with np.load(root / "data/processed/shhs.npz", allow_pickle=False) as z:
    units = np.unique(z["bearing_id"]).tolist()
test = set(fold["test"])
print(next(i for i, u in enumerate(units) if u in test))
PY
)"
    mkdir -p "$HOME/kai-replay-out"
    export REPROUTE_REPLAY_TOKEN VITE_REPLAY_TOKEN REPLAY_IN="$SHHS_ROOT" REPLAY_OUT="$HOME/kai-replay-out"
    REPROUTE_REPLAY_TOKEN="$(token)"
    VITE_REPLAY_TOKEN="$REPROUTE_REPLAY_TOKEN"
    export VITE_REPLAY_WINDOWS="data/processed/shhs.npz" VITE_REPLAY_BUNDLE="${SHHS_BUNDLE#"$SHHS_ROOT"/}" \
      VITE_REPLAY_PARTICIPANT="$participant"
  fi
fi

open "kai dashboard" "make demo"
open "kai cloud" "make demo-cloud"
[ "${BENCH:-1}" = 1 ] && open "kai bench" "make bench-service BENCH_WINDOWS='$BENCH_WINDOWS' BENCH_BUNDLE='$BENCH_BUNDLE' BENCH_OUT=\$HOME/kai-bench-out"
# the edge needs the cloud listening first
open "kai edge" "echo 'waiting for the cloud on :7400'; until (exec 3<>/dev/tcp/127.0.0.1/7400) 2>/dev/null; do sleep 1; done; N=${N:-500} PERIOD_MS=${PERIOD_MS:-1000} make demo-edge"

echo "Opened with $TERM_APP:"
[ ${#PLACED[@]} -gt 0 ] && printf '  %s\n' "${PLACED[@]}"
echo "Dashboard: http://localhost:5173"
echo "  /live          edge -> cloud stream"
[ "${BENCH:-1}" = 1 ] && echo "  /bench         Live slice: token filled in, connects by itself"
[ -n "${REPROUTE_REPLAY_TOKEN:-}" ] && echo "  /shhs-replay   token, paths, bundle and a held-out participant filled in"
echo "To stream again: make demo-edge (in any terminal)"
