"""Bad input raises a clear ValueError where it enters (docs/REVIEW.md inv 8)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kai.bench import bundle, evaluate
from kai.bench.experiments import require_positive_oracle
from kai.data.splits import find_manifest
from kai.reps.classical import Lossless, Summary
from kai.reps.logmel import LogMel
from kai.reps.registry import _build
from kai.tasks.models import LatentEncoder


@pytest.mark.parametrize("n_files", [0, 2])
def test_find_manifest_wants_exactly_one(tmp_path: Path, n_files: int) -> None:
    for i in range(n_files):
        (tmp_path / f"x_L1_{i}.json").write_text("{}")
    with pytest.raises(ValueError, match="expected exactly one"):
        find_manifest(tmp_path, "x_L1_*.json")


def test_find_manifest_returns_the_one(tmp_path: Path) -> None:
    (tmp_path / "x_L1_a.json").write_text("{}")
    assert find_manifest(tmp_path, "x_L1_*.json").name == "x_L1_a.json"


def test_window_of_one_sample_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        Summary(1)


def test_lossless_decode_checks_length() -> None:
    codec = Lossless(256)
    short = Lossless(100).encode(np.arange(100, dtype=np.int16))
    with pytest.raises(ValueError, match="decoded 100 samples"):
        codec.decode_samples(short)


@pytest.mark.parametrize("n_frames", [0, 16])
def test_logmel_rejects_more_frames_than_samples(n_frames: int) -> None:
    with pytest.raises(ValueError, match="n_frames"):
        LogMel("r10a_logmel", 8, 4000.0, 4, n_frames)


def test_unknown_rep_id_is_named(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown representation"):
        _build("r99_nope", {"window_n": 256}, tmp_path)


def test_latent_encoder_needs_a_multiple_of_the_stride() -> None:
    with pytest.raises(ValueError, match="multiple of 256"):
        LatentEncoder(1000, 8)


def _boom(exc: Exception):
    def f(*_a: object, **_k: object) -> None:
        raise exc

    return f


@pytest.mark.parametrize("call", ["delta_state", "write_delta"])
def test_exploratory_delta_blocks_swallow_only_value_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, call: str
) -> None:
    table = SimpleNamespace(bearing_id=None, window_id=None)
    run = (
        (lambda: evaluate.delta_state(table, (0.1,)))
        if call == "delta_state"
        else (lambda: bundle._write_delta(table, (0.1,), tmp_path / "d.json"))
    )
    mod = evaluate if call == "delta_state" else bundle
    monkeypatch.setattr(mod.delta, "order", _boom(ValueError("one class")))
    assert run() in ({}, None)
    monkeypatch.setattr(mod.delta, "order", _boom(TypeError("bug")))
    with pytest.raises(TypeError):
        run()


def test_zero_oracle_cost_is_rejected() -> None:
    frame = pd.DataFrame({"fold": [0, 1], "policy": ["oracle"] * 2, "cost": [1.0, 0.0]})
    with pytest.raises(ValueError, match="oracle total cost"):
        require_positive_oracle(frame)
    require_positive_oracle(frame.assign(cost=[1.0, 2.0]))
