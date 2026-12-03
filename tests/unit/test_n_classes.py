"""Trainers size their output from the labels: the transfer datasets have 5, 6 and 10 classes."""

from __future__ import annotations

import numpy as np

from kai.tasks import train as tr


def test_trainers_emit_one_logit_per_class(rng: np.random.Generator) -> None:
    n, window_n, k = 60, 256, 5
    y = np.arange(n) % k
    x = (rng.standard_normal((n, window_n)) * 3000 * (1 + y[:, None])).astype(np.int16)
    groups = np.arange(n) % 6
    xf = x.astype(np.float32) / 32768.0
    spec = tr.train_specnet(x, y, groups, seed=0)
    assert tr.predict(spec, xf).shape == (n, k)
    raw = tr.train_rawnet(x, y, epochs=1, seed=0, device=tr.resolve_device("cpu"))
    assert tr.predict(raw, xf).shape == (n, k)


def test_linear_head_covers_every_class_it_was_trained_on(rng: np.random.Generator) -> None:
    from kai.tasks.heads import _linear

    y = np.arange(50) % 7
    x = rng.standard_normal((50, 4)) + y[:, None]
    head = _linear(x, y, c=1.0, seed=0)
    assert set(head.predict(x).tolist()) <= set(range(7))
    assert head.weight.shape[0] == 7


def test_two_class_fit_among_three_runs_and_predicts(rng: np.random.Generator) -> None:
    n, window_n = 60, 256
    y = (np.arange(n) % 2) * 2  # labels {0, 2} of k=3: sklearn's binary fit has one coef_ row
    x = (rng.standard_normal((n, window_n)) * 3000 * (1 + y[:, None])).astype(np.int16)
    spec = tr.train_specnet(x, y, np.arange(n) % 6, seed=0)
    pred = tr.predict(spec, x.astype(np.float32) / 32768.0)
    assert pred.shape == (n, 3)
    assert set(pred.argmax(1).tolist()) <= {0, 2}  # class 1 was never seen: bias -1e9
