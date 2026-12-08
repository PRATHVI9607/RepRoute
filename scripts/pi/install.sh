#!/usr/bin/env bash
# Pi: edge-only install into ~/kai-edge/venv (Python 3.12 via uv; the OS python is 3.11/3.13).
#   bash install.sh [--service]     --service also installs and starts kai-edge.service
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
shopt -s nullglob
wheels=(kai-*.whl)
[ ${#wheels[@]} -eq 1 ] || { echo "need exactly one kai-*.whl here (run build_edge_wheel.sh)"; exit 1; }
[ -f edge-requirements.txt ] || { echo "edge-requirements.txt missing"; exit 1; }
[ "$(uname -m)" = aarch64 ] || echo "WARNING: $(uname -m), not aarch64 (64-bit OS needed)"

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 --clear venv
uv pip install --python venv/bin/python -r edge-requirements.txt
uv pip install --python venv/bin/python --no-deps "${wheels[0]}"

# same checks as scripts/verify_env.py --edge-only: edge modules import, lab modules do not load
venv/bin/python - <<'PY'
import importlib.util, subprocess, sys
mods = ["numpy", "onnxruntime", "pywt", "zstandard", "psutil", "msgpack", "pydantic"]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
forbidden = ["torch", "sklearn", "pandas", "scipy", "lightgbm"]
code = ("import sys, kai.edge.runtime, kai.contracts.frame; "
        f"sys.exit(any(m in sys.modules for m in {forbidden!r}))")
leak = subprocess.run([sys.executable, "-c", code], check=False).returncode
import onnxruntime
print("python", sys.version.split()[0], "onnxruntime", onnxruntime.__version__)
if missing or leak:
    sys.exit(f"FAIL: missing {missing}, forbidden modules imported: {bool(leak)}")
print("edge environment OK")
PY

mkdir -p logs profiles
chmod +x run_edge.sh profile.sh
echo "throttle state: $(vcgencmd get_throttled 2>/dev/null || echo 'vcgencmd not available')"
if [ "${1:-}" = "--service" ]; then
  sed -e "s|@USER@|$USER|g" -e "s|@DIR@|$PWD|g" kai-edge.service \
    | sudo tee /etc/systemd/system/kai-edge.service >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable --now kai-edge.service
  echo "service started: journalctl -u kai-edge -f"
fi
