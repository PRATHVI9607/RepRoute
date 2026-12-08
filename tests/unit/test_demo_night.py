"""scripts/demo_night.py: a stored trace is used only when it is the same night."""

import numpy as np
from scripts.demo_night import trace_bytes


def _trace(labels, wire):
    return [{"label": a, "wire_bytes": b} for a, b in zip(labels, wire, strict=True)]


def test_same_night_returns_wire_bytes() -> None:
    label = np.array([0, 0, 2])
    assert trace_bytes(_trace([0, 0, 2], [29, 0, 31]), label) == [29, 0, 31]


def test_different_labels_or_length_omit_the_strip() -> None:
    label = np.array([0, 0, 2])
    assert trace_bytes(_trace([0, 1, 2], [29, 0, 31]), label) is None
    assert trace_bytes(_trace([0, 0], [29, 0]), label) is None
    assert trace_bytes([], label) is None
