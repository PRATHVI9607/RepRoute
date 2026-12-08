import asyncio
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from kai.link.framing import Reply

spec = importlib.util.spec_from_file_location(
    "synthetic_replay", Path(__file__).resolve().parents[1] / "scripts" / "synthetic_replay.py"
)
assert spec is not None
assert spec.loader is not None
synthetic_replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(synthetic_replay)
replay = synthetic_replay.replay


def test_replay_sends_deterministic_mock_decisions():
    rows = asyncio.run(replay(5))
    assert [row["window_id"] for row in rows] == list(range(5))
    assert [row["decision"] for row in rows] == [0, 1, 2, 3, 4]
    assert all(row["reply_decision"] == row["decision"] for row in rows)
    assert all(row["status"] == "OK" and row["wire_bytes"] == 29 for row in rows)
    assert all(row["round_trip_ms"] >= 0 for row in rows)


@pytest.mark.parametrize("count", [0, -1])
def test_replay_rejects_invalid_count(count):
    with pytest.raises(ValueError, match="count must be positive"):
        asyncio.run(replay(count))


def test_unexpected_reply_fails_and_closes_listener(monkeypatch):
    listeners = []
    original = asyncio.start_server

    async def start(*args, **kwargs):
        listener = await original(*args, **kwargs)
        listeners.append(listener)
        return listener

    async def bad_reply(_reader):
        return Reply(0, 254, "BAD_PAYLOAD")

    monkeypatch.setattr(asyncio, "start_server", start)
    monkeypatch.setattr(synthetic_replay, "read_reply", bad_reply)
    with pytest.raises(RuntimeError, match="unexpected cloud reply"):
        asyncio.run(replay(1))
    assert not listeners[0].is_serving()


def test_cli_writes_labelled_outputs_and_refuses_overwrite(tmp_path):
    command = [
        sys.executable,
        "-m",
        "scripts.synthetic_replay",
        "--count",
        "3",
        "--out",
        str(tmp_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    summary = json.loads((tmp_path / "summary.json").read_text())
    rows = [json.loads(line) for line in (tmp_path / "windows.jsonl").read_text().splitlines()]
    assert summary["synthetic"] is True
    assert summary["certified"] is False
    assert summary["n_windows"] == len(rows) == 3
    before = (tmp_path / "windows.jsonl").read_text()
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert (tmp_path / "windows.jsonl").read_text() == before


def test_cli_rejects_invalid_count(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "scripts.synthetic_replay", "--count", "0", "--out", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert not list(tmp_path.iterdir())
