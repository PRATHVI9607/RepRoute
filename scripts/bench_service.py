"""Opt-in localhost service for /bench; start with python -m scripts.bench_service."""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from scripts import bench_replay

logger = logging.getLogger(__name__)

SUMMARY_KEYS = (
    "dataset",
    "bundle_id",
    "unit_index",
    "alpha",
    "link_bps",
    "period_ms",
    "selector",
    "n_windows",
    "delivered_windows",
    "frames",
    "total_wire_bytes",
    "raw_wire_bytes_per_window",
    "raw_wire_bytes_total",
    "bytes_saved_n_delivered",
    "bytes_saved_pct",
    "decision_count",
    "disagreement_count",
    "decision_agreement_pct",
    "late_windows",
    "representations",
    "independent_evaluation",
    "notice",
)
ROW_KEYS = (
    "sequence",
    "rep",
    "flag",
    "bytes",
    "latency_ms",
    "decision",
    "late",
    "safe",
    "raw_decision",
)


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    unit: int = Field(ge=0, le=100000)
    alpha: float = Field(gt=0, lt=1, allow_inf_nan=False)
    shape_bps: float = Field(gt=0, allow_inf_nan=False)
    count: int = Field(ge=1, le=bench_replay.MAX_COUNT)


def _worker(dataset: Path, bundle: Path, out: Path, body: RunRequest) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "scripts.bench_replay",
        "--windows",
        str(dataset),
        "--bundle",
        str(bundle),
        "--out",
        str(out),
        "--unit-index",
        str(body.unit),
        "--alpha",
        str(body.alpha),
        "--shape-bps",
        str(body.shape_bps),
        "--count",
        str(body.count),
        "--period-ms",
        str(bench_replay.PERIOD_MS),
    ]
    result = subprocess.run(command, capture_output=True, check=False, timeout=120)
    if result.returncode:
        stderr = result.stderr.decode(errors="replace")[-2000:]
        logger.error("bench_replay failed (rc=%s): %s", result.returncode, stderr)
        raise RuntimeError("Replay failed; verify local artifacts")
    summary_path = out / "summary.json"
    rows_path = out / "windows.jsonl"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in rows_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"summary": summary, "rows": rows[:1000]}


def _overlaps(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def _token_matches(provided: str, token: str) -> bool:
    return hmac.compare_digest(provided.encode("latin-1", "replace"), token.encode("utf-8"))


def _sanitize(summary: dict[str, Any], rows: list[dict[str, Any]]) -> tuple[dict, list[dict]]:
    safe_summary = {key: summary[key] for key in SUMMARY_KEYS if key in summary}
    safe_rows: list[dict[str, Any]] = []
    for row in rows[:1000]:
        projected = {key: row[key] for key in ROW_KEYS if key in row}
        if "safe" in projected:
            projected["safe"] = [str(item) for item in projected["safe"] if isinstance(item, str)][
                :32
            ]
        safe_rows.append(projected)
    return safe_summary, safe_rows


def create_app(
    dataset: Path,
    bundle: Path,
    output_root: Path,
    token: str,
    origin: str,
    worker: Callable[[Path, Path, Path, RunRequest], dict[str, Any]] = _worker,
    config: dict[str, Any] | None = None,
) -> FastAPI:
    if not token or not origin:
        raise ValueError("A non-empty token and origin are required")
    if not dataset.is_file() or not bundle.is_dir():
        raise ValueError("Existing dataset file and bundle directory are required")
    if not output_root.is_dir():
        raise ValueError("Existing output root directory is required")
    dataset, bundle, output_root = dataset.resolve(), bundle.resolve(), output_root.resolve()
    if _overlaps(output_root, dataset) or _overlaps(output_root, bundle):
        raise ValueError("Output root must not overlap the dataset or bundle")
    controls = config if config is not None else bench_replay.describe_inputs(dataset, bundle)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lock = threading.Lock()
    state: dict[str, Any] = {"state": "idle"}

    @app.middleware("http")
    async def guard(request: Request, call_next: Any) -> Any:
        host = request.headers.get("host", "").split(":")[0]
        provided = request.headers.get("x-replay-token", "")
        if (
            host != "127.0.0.1"
            or request.headers.get("origin") != origin
            or not _token_matches(provided, token)
        ):
            return JSONResponse({"detail": "Forbidden"}, status_code=403)
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Replay-Token"],
    )

    def execute(out: Path, body: RunRequest) -> None:
        with lock:
            state.clear()
            state.update(state="running")
        try:
            result = worker(dataset, bundle, out, body)
            safe_summary, safe_rows = _sanitize(result["summary"], result["rows"])
            with lock:
                state.clear()
                state.update(state="completed", summary=safe_summary, rows=safe_rows)
        except Exception:  # noqa: BLE001  # never expose paths, tokens, or traces to the browser
            with lock:
                state.clear()
                state.update(state="failed", error="Replay failed; check local inputs and logs.")

    @app.get("/config")
    def get_config() -> dict[str, Any]:
        return dict(controls)

    @app.post("/runs", status_code=202)
    def start(body: RunRequest) -> dict[str, str]:
        controls_alphas = [float(value) for value in controls["alphas"]]
        controls_rates = [float(value) for value in controls["link_rates_bps"]]
        if (
            body.unit not in controls["units"]
            or not any(abs(body.alpha - value) < 1e-12 for value in controls_alphas)
            or not any(abs(body.shape_bps - value) < 1e-9 for value in controls_rates)
            or body.count > min(controls["max_count"], controls["unit_windows"][body.unit])
        ):
            raise HTTPException(422, "Unsupported replay control")
        with lock:
            if state["state"] in {"queued", "running"}:
                raise HTTPException(409, "A replay is already running")
            out = output_root / f"run-{uuid.uuid4().hex[:12]}"
            while out.exists():
                out = output_root / f"run-{uuid.uuid4().hex[:12]}"
            state.clear()
            state.update(state="queued")
            thread = threading.Thread(target=execute, args=(out, body), daemon=True)
            thread.start()
        return {"state": "queued"}

    @app.get("/runs/current")
    def current() -> dict[str, Any]:
        with lock:
            return state.copy()

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--origin", default="http://localhost:5173")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    token = os.environ.get("REPROUTE_BENCH_TOKEN", "")
    if not token:
        parser.error("set REPROUTE_BENCH_TOKEN to a local secret")
    dataset, bundle = args.dataset.resolve(), args.bundle.resolve()
    output_root = args.output_root.resolve()
    if not dataset.is_file() or not bundle.is_dir():
        parser.error("Existing dataset file and bundle directory are required")
    if _overlaps(output_root, dataset) or _overlaps(output_root, bundle):
        parser.error("Output root must not overlap the dataset or bundle")
    if output_root.exists() and not output_root.is_dir():
        parser.error("Output root must be a directory path")
    try:
        output_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        parser.error(f"Could not create output root: {exc.strerror or 'filesystem error'}")
    try:
        app = create_app(dataset, bundle, output_root, token, args.origin)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
