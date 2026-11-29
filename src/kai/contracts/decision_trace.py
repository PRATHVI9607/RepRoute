"""Versioned, append-only edge decision trace records.

Trace files are opt-in diagnostics. They contain only values already observed by the runtime;
missing telemetry remains null and is never synthesized.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TraceProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_.-]+$")
    dataset_id: str | None = None
    experiment_id: str | None = None
    fold: int | None = None
    repeat: int | None = None
    seed: int | None = None
    git_sha: str | None = None
    config_hash: str | None = None
    bundle_id: str | None = None


class TraceCandidate(BaseModel):
    representation_id: str
    predictor_score: float | None = None
    eligible: bool


class DecisionTraceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    record_type: Literal["window"] = "window"
    run_id: str
    window_id: int
    timestamp_utc: str
    dataset_id: str | None = None
    experiment_id: str | None = None
    fold: int | None = None
    repeat: int | None = None
    seed: int | None = None
    git_sha: str | None = None
    config_hash: str | None = None
    reference_prediction: int | None = None
    candidates: list[TraceCandidate]
    certification: dict[str, Any]
    cost_evaluation: dict[str, Any]
    selection: dict[str, Any]
    encoding: dict[str, Any]
    transmission: dict[str, Any]
    cloud: dict[str, Any]


class DecisionTraceWriter:
    """Append one validated JSONL row at a time and never replace an existing trace."""

    def __init__(self, path: Path, provenance: TraceProvenance) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("x", encoding="utf-8", newline="\n")
        self._write(
            {
                "schema_version": 1,
                "record_type": "manifest",
                "created_utc": datetime.now(UTC).isoformat(),
                "provenance": provenance.model_dump(mode="json"),
            }
        )
        self.provenance = provenance
        self._window_count = 0
        self._closed = False

    def write_window(self, value: dict[str, Any]) -> None:
        row = DecisionTraceRecord(run_id=self.provenance.run_id, **value)
        self._write(row.model_dump(mode="json"))
        self._window_count += 1

    def _write(self, value: dict[str, Any]) -> None:
        self._stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        self._stream.flush()

    def close(self, complete: bool = True) -> None:
        if self._closed:
            return
        self._write(
            {
                "schema_version": 1,
                "record_type": "footer",
                "complete": complete,
                "window_count": self._window_count,
            }
        )
        self._stream.close()
        self._closed = True
