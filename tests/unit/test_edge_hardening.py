"""Edge hardening: config validation fails loud, the connect retry is bounded and ends clearly."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from kai.edge import runtime
from kai.edge.runtime import EdgeConfig, EdgeLinkError, connect_with_backoff


@pytest.mark.parametrize(
    "option",
    [
        {"alpha": 0.0},
        {"alpha": 1.0},
        {"deadline_ms": 0.0},
        {"period_ms": -1.0},
        {"load": 1.5},
        {"p_audit": 2.0},
        {"shape_bps": 0.0},
        {"initial_bps": 0.0},
        {"defer_buffer_windows": 0},
        {"heartbeat_windows": 0},
    ],
)
def test_nonsense_config_is_rejected(option: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="invalid EdgeConfig"):
        EdgeConfig(**option)


def test_default_config_is_valid() -> None:
    EdgeConfig()


def test_connect_retries_with_doubling_backoff_then_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    calls = 0

    async def refuse(host: str, port: int) -> None:
        nonlocal calls
        calls += 1
        raise ConnectionRefusedError("refused")

    async def fake_sleep(s: float) -> None:
        waits.append(s)

    monkeypatch.setattr(runtime.asyncio, "open_connection", refuse)
    monkeypatch.setattr(runtime.asyncio, "sleep", fake_sleep)
    with pytest.raises(EdgeLinkError, match=r"10\.0\.0\.9:7400 after 5 attempts"):
        asyncio.run(connect_with_backoff("10.0.0.9", 7400, max_attempts=5, base_s=0.5, cap_s=1.5))
    assert calls == 5
    assert waits == [0.5, 1.0, 1.5, 1.5]  # doubles, capped, no wait after the last attempt


def test_connect_succeeds_after_transient_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = iter([OSError("down"), ("reader", "writer")])

    async def flaky(host: str, port: int) -> Any:
        item = next(attempts)
        if isinstance(item, OSError):
            raise item
        return item

    async def no_sleep(s: float) -> None:
        pass

    monkeypatch.setattr(runtime.asyncio, "open_connection", flaky)
    monkeypatch.setattr(runtime.asyncio, "sleep", no_sleep)
    assert asyncio.run(connect_with_backoff("h", 1, max_attempts=3)) == ("reader", "writer")


@pytest.mark.parametrize(
    ("host", "port", "x", "ids", "match"),
    [
        ("", 7400, np.zeros((2, 8)), np.arange(2), "host is empty"),
        ("h", 0, np.zeros((2, 8)), np.arange(2), "port"),
        ("h", 7400, np.zeros((0, 8)), np.arange(0), "non-empty"),
        ("h", 7400, np.zeros((2, 8)), np.arange(3), "non-empty"),
        ("h", 7400, np.zeros((2, 9)), np.arange(2), "bundle expects"),
    ],
)
def test_run_inputs_are_checked_before_connecting(
    host: str, port: int, x: np.ndarray, ids: np.ndarray, match: str
) -> None:
    bundle: Any = SimpleNamespace(manifest=SimpleNamespace(window_n=8))
    with pytest.raises(ValueError, match=match):
        runtime._validate_run_inputs(bundle, x, ids, host, port)
