import importlib.util
import sys
from pathlib import Path

import pytest

_dir = Path(__file__).resolve().parents[2] / "scripts" / "pi"
sys.path.insert(0, str(_dir))
spec = importlib.util.spec_from_file_location("soak_report", _dir / "soak_report.py")
assert spec
assert spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def _row(t, rss, temp=40.0, th="0x0", mem=700):
    return {"t_unix": str(t), "temp_c": str(temp), "throttled": th, "mem_avail_mb": str(mem),
            "edge_rss_mb": str(rss), "load1": "0.1"}  # fmt: skip


def test_rss_slope_ignores_gaps_between_runs():
    # 2 MB/h growth while alive; a between-runs sample (rss 0) must not pull the fit down
    rows = [_row(i * 1800, 80 + i) for i in range(5)] + [_row(5 * 1800, 0, temp=45, th="0x50000")]
    h = mod.health(rows)
    assert h["edge_rss_mb_per_h"] == pytest.approx(2.0)
    assert h["temp_c_max"] == 45.0
    assert h["throttled_flags"] == ["0x0", "0x50000"]
    assert h["hours"] == pytest.approx(2.5)


def test_drift_needs_two_edges():
    recs = [{"latency_ms": float(i)} for i in range(10)] + [{"rep": 0}]
    assert mod.drift(recs, 3) == {"first_p50_ms": 1.0, "last_p50_ms": 8.0}
    assert mod.drift(recs, 6)["first_p50_ms"] is None
