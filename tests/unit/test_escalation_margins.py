"""M1: cloud-head softmax margins per window and representation, cache and parity."""

from __future__ import annotations

import numpy as np
import pytest
from test_committee import COMMITTEE, REPS, C, N, fold  # noqa: F401  (the tiny synthetic fold)

from kai.bench import evaluate as ev


@pytest.fixture
def run(fold):  # noqa: F811
    table, path, heads, x = fold
    (path / "table.npz").write_bytes(b"x")  # _fold_key reads it
    return table, path, heads, x


def test_shapes_nan_column0_and_parity(run) -> None:
    table, path, heads, x = run
    out = ev.escalation_margins(path, table, path / "w.npz")
    assert out is not None
    margin, arg = out
    assert margin.shape == arg.shape == (N, len(REPS))
    assert margin.dtype == np.float64
    assert np.isnan(margin[:, 0]).all()
    assert (arg[:, 0] == -1).all()
    for k in COMMITTEE:  # r0 / r1 have no f_raw.onnx here: skipped
        assert np.array_equal(arg[:, k], table.yhat[:, k])
        p = np.sort(heads[REPS[k]].proba(x), axis=1)
        assert np.allclose(margin[:, k], p[:, -1] - p[:, -2])
    assert np.isnan(margin[:, 1]).all()
    assert ev.escalation_margins(path, table, None) is None


def test_second_call_hits_cache(monkeypatch, run) -> None:
    table, path, _, _ = run
    ev.escalation_margins(path, table, path / "w.npz")
    assert len(list(path.glob("margins_*.npz"))) == 1

    def boom(*a, **k):
        raise AssertionError("recomputed")

    monkeypatch.setattr(ev, "_compute_margins", boom)
    assert ev.escalation_margins(path, table, path / "w.npz") is not None


def test_parity_mismatch_raises_with_count(run) -> None:
    table, path, _, _ = run
    ev.escalation_margins(path, table, path / "w.npz")
    table.yhat[:7, 2] = (table.yhat[:7, 2] + 1) % C
    with pytest.raises(ValueError, match="7 margin argmaxes"):
        ev.escalation_margins(path, table, path / "w.npz")


def test_f_raw_bytes_change_tag(run) -> None:
    _, path, _, _ = run
    (path / "f_raw.onnx").write_bytes(b"a")
    t1 = ev._margins_tag(path)
    (path / "f_raw.onnx").write_bytes(b"b")
    assert ev._margins_tag(path) != t1
