"""Opt-in local replay service; start with python -m scripts.replay_service."""

from __future__ import annotations

import argparse
import hmac
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


class RunRequest(BaseModel):
    windows: str
    bundle: str
    output: str
    participant_index: int = Field(default=0, ge=0)
    count: int = Field(default=10, ge=1, le=1000)
    period_ms: float = Field(default=20, gt=0, le=60000, allow_inf_nan=False)


def _inside(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or not relative or ".." in path.parts:
        raise HTTPException(400, "Paths must be relative to the configured root")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise HTTPException(400, "Path outside configured root")
    return resolved


def _worker(windows: Path, bundle: Path, out: Path, request: RunRequest) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "scripts.shhs_replay",
        "--windows",
        str(windows),
        "--bundle",
        str(bundle),
        "--out",
        str(out),
        "--participant-index",
        str(request.participant_index),
        "--count",
        str(request.count),
        "--period-ms",
        str(request.period_ms),
    ]
    result = subprocess.run(command, capture_output=True, check=False, timeout=1800)
    if result.returncode:
        raise RuntimeError("Replay failed; verify the bundle and windows locally")
    summary = json.loads((out / "summary.json").read_text())
    rows = [json.loads(line) for line in (out / "windows.jsonl").read_text().splitlines()]
    return {"summary": summary, "rows": rows[:1000]}


def create_app(  # noqa: PLR0915
    input_root: Path,
    output_root: Path,
    token: str,
    origin: str,
    worker: Callable[..., dict[str, Any]] = _worker,
) -> FastAPI:
    if not token or not origin or not input_root.is_dir() or not output_root.is_dir():
        raise ValueError("Existing input/output roots, token and origin are required")
    input_root, output_root = input_root.resolve(), output_root.resolve()
    if (
        input_root == output_root
        or input_root in output_root.parents
        or output_root in input_root.parents
    ):
        raise ValueError("Input and output roots must not overlap")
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
            or not hmac.compare_digest(provided, token)
        ):
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "Forbidden"}, status_code=403)
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Replay-Token"],
    )

    def execute(windows: Path, bundle: Path, out: Path, body: RunRequest) -> None:
        with lock:
            state.clear()
            state.update(state="running")
        try:
            result = worker(windows, bundle, out, body)
            summary = result["summary"]
            rows = result["rows"]
            allowed = ("sequence", "rep", "flag", "bytes", "latency_ms", "decision", "audited")
            safe_rows = [{key: row[key] for key in allowed if key in row} for row in rows[:1000]]
            safe_summary = {
                key: summary[key]
                for key in (
                    "dataset",
                    "bundle_id",
                    "n_windows",
                    "requested_windows",
                    "delivered_windows",
                    "period_ms",
                    "selector",
                    "alpha",
                    "independent_evaluation",
                )
                if key in summary
            }
            with lock:
                state.clear()
                state.update(state="completed", summary=safe_summary, rows=safe_rows)
        except Exception:  # noqa: BLE001  # avoid exposing paths or tokens to the browser
            with lock:
                state.clear()
                state.update(state="failed", error="Replay failed; check local inputs and logs.")

    @app.post("/runs", status_code=202)
    def start(body: RunRequest) -> dict[str, str]:
        windows = _inside(input_root, body.windows)
        bundle = _inside(input_root, body.bundle)
        out = _inside(output_root, body.output)
        if not windows.is_file() or not bundle.is_dir():
            raise HTTPException(400, "Input file or bundle directory is missing")
        with lock:
            if state["state"] in {"queued", "running"}:
                raise HTTPException(409, "A replay is already running")
            if out.exists():
                raise HTTPException(409, "Output already exists")
            state.clear()
            state.update(state="queued")
            try:
                thread = threading.Thread(
                    target=execute, args=(windows, bundle, out, body), daemon=True
                )
                thread.start()
            except RuntimeError:
                state.clear()
                state.update(state="failed", error="Unable to start replay.")
                raise HTTPException(500, "Unable to start replay") from None
        return {"state": "queued"}

    @app.get("/runs/current")
    def current() -> dict[str, Any]:
        with lock:
            return state.copy()

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--origin", default="http://localhost:5173")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    token = os.environ.get("REPROUTE_REPLAY_TOKEN", "")
    app = create_app(args.input_root, args.output_root, token, args.origin)
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
