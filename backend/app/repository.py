from __future__ import annotations

import ast
import csv
import json
import math
import os
import sys
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("REPROUTE_REPO_ROOT", Path(__file__).resolve().parents[2])).resolve()
DATA_ROOT = Path(os.environ.get("KAI_WORK", ROOT)).resolve()
SOURCE_ROOT = ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))


def safe_path(root: Path, relative: str | Path) -> Path | None:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate


def read_json(path: Path) -> Any | None:
    try:
        return sanitize(json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda _token: None,
        ))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def registry_frame() -> tuple[Any | None, str | None]:
    return registry_at(DATA_ROOT / "experiments" / "registry.parquet")


def registry_at(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, "Run registry Parquet file is not present."
    try:
        import pandas as pd

        return pd.read_parquet(path), None
    except Exception as exc:
        reason = "Install backend requirements and check the Parquet artifact."
        return None, f"Registry could not be read ({type(exc).__name__}). {reason}"


def parquet_records(path: Path) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Read a bounded research result table without leaking pandas/numpy scalars to JSON."""
    if not path.is_file():
        return None, "Parquet artifact is not present."
    try:
        resolved = path.resolve()
        modified_ns = path.stat().st_mtime_ns
    except OSError:
        return None, "Parquet artifact could not be accessed."
    return _cached_parquet_records(resolved, modified_ns)


@lru_cache(maxsize=16)
def _cached_parquet_records(path: Path, _modified_ns: int) -> tuple[list[dict[str, Any]] | None, str | None]:
    try:
        import pandas as pd

        frame = pd.read_parquet(path)
        if len(frame) > 10_000:
            return None, "Parquet artifact exceeds the 10,000-row dashboard limit."
        return [sanitize(row) for row in frame.to_dict(orient="records")], None
    except Exception as exc:
        return None, f"Parquet artifact could not be read ({type(exc).__name__})."


def records(frame: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in frame.to_dict(orient="records"):
        row = {key: sanitize(value) for key, value in raw.items()}
        for key in ("params", "metrics"):
            if isinstance(row.get(key), str):
                try:
                    row[key] = json.loads(row[key])
                except json.JSONDecodeError:
                    row[key] = None
        rows.append(row)
    return rows


def sanitize(value: Any) -> Any:
    """Convert numpy scalars and non-finite numbers to JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def csv_records(path: Path) -> tuple[list[dict[str, Any]] | None, str | None]:
    if not path.is_file():
        return None, "CSV artifact is not present."
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            rows = []
            for row in csv.DictReader(stream):
                parsed: dict[str, Any] = {}
                for key, value in row.items():
                    if value is None or value == "":
                        parsed[key] = None
                        continue
                    if len(value) > 1 and value[0] == "0" and value[1].isdigit():
                        parsed[key] = value  # an id like "0001" keeps its zeros
                        continue
                    try:
                        number = float(value)
                        parsed[key] = number if math.isfinite(number) else None
                    except ValueError:
                        parsed[key] = value
                rows.append(parsed)
            return rows, None
    except (OSError, UnicodeError, csv.Error) as exc:
        return None, f"CSV artifact could not be read ({type(exc).__name__})."


def timestamp(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        try:
            return "external-work-root/" + path.resolve().relative_to(DATA_ROOT).as_posix()
        except ValueError:
            return "external-artifact"


def framing_overhead_bytes() -> int | None:
    try:
        from kai.contracts.frame import OVERHEAD_BYTES

        return int(OVERHEAD_BYTES)
    except (ImportError, AttributeError, TypeError, ValueError):
        return None


def registry_paths() -> list[Path]:
    return [
        DATA_ROOT / "experiments/registry.parquet",
        *sorted(DATA_ROOT.glob("transfer/*/experiments/registry.parquet")),
    ]


def all_registry_records() -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    unavailable = []
    paths = registry_paths()
    present = [path for path in paths if path.is_file()]
    for path in paths:
        frame, error = registry_at(path)
        if frame is None:
            if path.is_file() and error:
                unavailable.append(display_path(path))
            continue
        source = display_path(path)
        relative_parts = path.relative_to(DATA_ROOT).parts
        workspace = (
            relative_parts[1]
            if len(relative_parts) > 2 and relative_parts[0] == "transfer"
            else "root"
        )
        for row in records(frame):
            row["registry_source"] = source
            row["registry_workspace"] = workspace
            rows.append(row)
    if not present:
        unavailable.append("Run registry Parquet file is not present.")
    return rows, unavailable


def representation_ids() -> list[str]:
    """Read the literal menu from the implementation without importing model/runtime deps."""
    source = ROOT / "src/kai/reps/registry.py"
    try:
        module = ast.parse(source.read_text(encoding="utf-8"))
        for node in module.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "MENU_ORDER"
                for target in node.targets
            ):
                value = ast.literal_eval(node.value)
                return list(value) if isinstance(value, tuple) else []
    except (OSError, SyntaxError, ValueError):
        pass
    return []
