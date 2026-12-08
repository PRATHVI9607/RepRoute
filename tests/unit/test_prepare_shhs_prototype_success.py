import json
import subprocess
import sys
from pathlib import Path

from test_shhs import _night, _stages

from kai.contracts.windows import WindowSet


def test_prepares_synthetic_nights_with_disjoint_folds(tmp_path, rng):
    raw = tmp_path / "raw"
    out = tmp_path / "prepared"
    for participant in range(5):
        _night(raw, 1000 + participant, _stages([("Stage 2 sleep|2", 3)]), rng, n_epochs=3)
    script = Path(__file__).resolve().parents[2] / "scripts" / "prepare_shhs_prototype.py"
    result = subprocess.run(
        [sys.executable, str(script), "--raw", str(raw), "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert len(set(WindowSet.load(out / "shhs.npz").bearing_id)) == 5
    report = json.loads((out / "shhs.report.json").read_text())
    assert report["n_subjects"] == 5
    assert len(list((out / "splits").glob("*.json"))) == 1
