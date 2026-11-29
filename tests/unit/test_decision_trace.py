import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from kai.contracts.decision_trace import (
    DecisionTraceRecord,
    DecisionTraceWriter,
    TraceProvenance,
)
from kai.edge.runtime import run_edge

_ROW = {
    "window_id": 0,
    "timestamp_utc": "2026-01-01T00:00:00+00:00",
    "candidates": [{"representation_id": "r0", "predictor_score": 0.1, "eligible": True}],
    "certification": {},
    "cost_evaluation": {},
    "selection": {},
    "encoding": {},
    "transmission": {},
    "cloud": {},
}


def test_writer_manifest_window_footer(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    w = DecisionTraceWriter(path, TraceProvenance(run_id="run-1"))
    w.write_window(dict(_ROW))
    w.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["record_type"] for r in rows] == ["manifest", "window", "footer"]
    assert rows[1]["run_id"] == "run-1"
    assert rows[2]["window_count"] == 1
    assert rows[2]["complete"] is True


def test_writer_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    DecisionTraceWriter(path, TraceProvenance(run_id="a")).close()
    with pytest.raises(FileExistsError):
        DecisionTraceWriter(path, TraceProvenance(run_id="a"))


def test_schema_rejects_unknown_and_bad_run_id() -> None:
    with pytest.raises(ValidationError):
        DecisionTraceRecord(run_id="a", bogus=1, **_ROW)
    with pytest.raises(ValidationError):
        TraceProvenance(run_id="a/b")


def test_writer_refuses_nan(tmp_path: Path) -> None:
    w = DecisionTraceWriter(tmp_path / "t.jsonl", TraceProvenance(run_id="a"))
    # pydantic json-mode dump turns NaN into null before json sees it, so test the raw writer
    with pytest.raises(ValueError, match="Out of range"):
        w._write({"x": float("nan")})
    w.close(complete=False)


def test_run_edge_trace_arg_validation(tmp_path: Path) -> None:
    args = (None, None, None, None, None, None, "127.0.0.1", 1)
    with pytest.raises(ValueError, match="provenance"):
        asyncio.run(run_edge(*args, decision_trace=tmp_path / "t.jsonl"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stream-only"):
        asyncio.run(run_edge(*args, retain_records=False))  # type: ignore[arg-type]
