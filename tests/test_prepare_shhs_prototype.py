import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_shhs_prototype.py"


def test_empty_input_fails_without_creating_outputs(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--raw", str(raw), "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "no readable night" in result.stderr
    assert not out.exists()


def test_existing_output_is_never_overwritten(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    marker = out / "shhs.npz"
    marker.write_bytes(b"keep")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--raw", str(raw), "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert marker.read_bytes() == b"keep"
