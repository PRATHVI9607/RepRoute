"""scripts/cross_dataset.py: DerSimonian-Laird pooling (the script is not a package)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "cross_dataset", Path(__file__).parents[2] / "scripts" / "cross_dataset.py"
)
cd = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
spec.loader.exec_module(cd)  # type: ignore[union-attr]


def test_equal_variance_homogeneous_gives_plain_mean() -> None:
    est, lo, hi, tau2 = cd.dl_pool([1.0, 2.0, 3.0], [4.0, 4.0, 4.0])  # Q=0.5 < k-1
    assert tau2 == 0.0
    assert abs(est - 2.0) < 1e-12
    se = (3 / 4.0) ** -0.5
    assert abs(hi - (2 + 1.96 * se)) < 1e-12
    assert abs(lo - (2 - 1.96 * se)) < 1e-12


def test_three_study_example_by_hand() -> None:
    y, v = [0.0, 1.0, 3.0], [1.0, 1.0, 1.0]
    # w=1: fixed=4/3, Q=sum (y-4/3)^2 = 16/9+1/9+25/9 = 14/3; C=3-3/3=2; tau2=(14/3-2)/2=4/3
    tau2 = (14 / 3 - 2) / 2
    est, lo, hi, t = cd.dl_pool(y, v)
    assert abs(t - tau2) < 1e-6
    assert abs(est - 4 / 3) < 1e-6  # equal variances: weights equal
    se = (3 / (1 + tau2)) ** -0.5
    assert np.allclose([lo, hi], [est - 1.96 * se, est + 1.96 * se], atol=1e-6)
