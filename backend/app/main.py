from __future__ import annotations

import ast
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import live
from . import repository as repo
from . import whatif
from .schemas import (
    ArtifactRecord,
    CertificationDashboard,
    DatasetRecord,
    DecisionsDashboard,
    DecisionTracePage,
    DecisionTraceRun,
    DecisionTraceRuns,
    DecisionTraceSummary,
    HypothesesDashboard,
    HypothesisRecord,
    NetworkDashboard,
    Overview,
    ProjectMetadata,
    RepresentationDashboard,
    RepresentationRecord,
    SelectionDashboard,
)

app = FastAPI(
    title="RepRoute Research Data API",
    version="0.2.0",
    description="Read-only, provenance-aware API over RepRoute artifacts and registries.",
)
origins = [
    origin.strip()
    for origin in __import__("os")
    .environ.get("REPROUTE_CORS_ORIGINS", "http://localhost:5173")
    .split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET"],
    allow_headers=["*"],
)


def registry_rows() -> tuple[list[dict[str, Any]], list[str]]:
    return repo.all_registry_records()


def summary_path(experiment: str, dataset: str | None = None) -> Path:
    workspace = resolve_dataset_workspace(dataset, experiment) if dataset else None
    relative = (
        (Path("transfer") / workspace / "experiments" / experiment / "summary.json")
        if workspace
        else Path("experiments") / experiment / "summary.json"
    )
    path = repo.safe_path(repo.DATA_ROOT, relative)
    if path is None:
        raise HTTPException(422, detail="Artifact path contains an invalid traversal.")
    return path


def resolve_dataset_workspace(dataset: str | None, experiment: str) -> str | None:
    if not dataset:
        return None
    if dataset in {"pu", "pu-v1", "paderborn"}:
        return None
    candidates = [dataset]
    stamps = tuple((path, path.stat().st_mtime_ns) for path in dataset_config_files())
    for config_id, stem in dataset_config_stems(stamps):
        if config_id == dataset:
            candidate = "speechcmd_lm" if stem == "speechcmd_w2v" else stem
            if candidate not in candidates:
                candidates.append(candidate)
    for candidate in candidates:
        path = repo.safe_path(
            repo.DATA_ROOT,
            Path("transfer") / candidate / "experiments" / experiment / "summary.json",
        )
        if path and path.is_file():
            return candidate
    return candidates[0]


def read_summary(experiment: str, dataset: str | None = None) -> tuple[dict[str, Any] | None, Path]:
    path = summary_path(experiment, dataset)
    value = repo.read_json(path)
    return (value if isinstance(value, dict) else None), path


def dataset_config_files() -> list[Path]:
    return sorted((repo.ROOT / "configs/dataset").glob("*.yaml"))


@lru_cache(maxsize=4)
def dataset_config_stems(stamps: tuple[tuple[Path, int], ...]) -> tuple[tuple[str, str], ...]:
    """(id, file stem) per dataset config; keyed by mtimes so an edited config is re-read."""
    out = []
    for config_path, _ in stamps:
        try:
            config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        out.append((str(config.get("id")), config_path.stem))
    return tuple(out)


def split_manifests(dataset_id: str) -> list[dict[str, Any]]:
    candidates = [
        *repo.DATA_ROOT.glob("data/splits/*.json"),
        *repo.DATA_ROOT.glob("transfer/*/data/splits/*.json"),
    ]
    result = []
    for path in candidates:
        manifest = repo.read_json(path)
        if not isinstance(manifest, dict) or manifest.get("dataset_id") != dataset_id:
            continue
        folds = manifest.get("folds")
        if not isinstance(folds, list):
            continue
        repeat_counts = Counter(str(fold.get("repeat")) for fold in folds if isinstance(fold, dict))
        result.append(
            {
                "path": repo.display_path(path),
                "level": manifest.get("level"),
                "seed": manifest.get("seed"),
                "fold_count": len(folds),
                "repeat_count": len(repeat_counts),
                "folds_per_repeat": sorted(set(repeat_counts.values())),
                "unit_counts_per_partition": {
                    partition: [
                        len(fold.get(partition, [])) for fold in folds if isinstance(fold, dict)
                    ]
                    for partition in ("train", "ptrain", "calib", "test")
                },
            }
        )
    return sorted(result, key=lambda row: (str(row.get("level")), str(row.get("path"))))


@lru_cache(maxsize=1)
def dataset_alias_map() -> dict[str, set[str]]:
    aliases: dict[str, set[str]] = {}
    for path in dataset_config_files():
        try:
            config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        identifier = str(config.get("id", path.stem))
        aliases.setdefault(identifier, {identifier}).add(path.stem)
        if path.stem == "speechcmd_w2v":
            aliases[identifier].add("speechcmd_lm")
    return aliases


def row_matches_dataset(row: dict[str, Any], aliases: set[str]) -> bool:
    params = row.get("params")
    if isinstance(params, dict):
        if any(
            str(value) in aliases
            for key, value in params.items()
            if key in {"dataset", "dataset_id"}
        ):
            return True
    expanded = set(aliases)
    for identifier, values in dataset_alias_map().items():
        if identifier in aliases or values.intersection(aliases):
            expanded.update(values)
    workspace = str(row.get("registry_workspace") or "")
    return workspace in expanded or (workspace == "root" and "pu-v1" in expanded)


DATASET_PROFILES: dict[str, tuple[str, str, str, str]] = {
    "pu-v1": ("vibration", "primary benchmark", "bearing", "Paderborn University PU"),
    "har-v1": ("accelerometer", "transfer / sanity check", "subject", "UCI HAR"),
    "hust-v1": ("vibration", "transfer bearing", "bearing", "HUST bearing"),
    "sleepedf-v2": ("EEG", "transfer", "subject", "Sleep-EDF"),
    "ptbxl-v1": ("ECG", "transfer", "patient", "PTB-XL"),
    "hmc-v1": ("EEG", "additional sleep-staging dataset", "subject", "HMC"),
    "icentia-v1": ("ECG", "additional ECG dataset", "patient", "Icentia11k"),
    "uored-v1": ("vibration", "transfer bearing", "bearing", "UORED-VAFCLS"),
    "speechcmd-v1": ("audio", "additional transfer dataset", "speaker", "Speech Commands"),
}


def loader_metadata(stem: str) -> tuple[float | None, int | None]:
    """Read literal processing defaults from the dataset loader, when present."""
    path = repo.ROOT / "src/kai/data" / f"{stem}.py"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None, None
    values: dict[str, int | float] = {}

    def number(node: ast.AST) -> int | float | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            return values.get(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = number(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value if value is not None else None
        if isinstance(node, ast.BinOp):
            left, right = number(node.left), number(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right if right else None
            if isinstance(node.op, ast.FloorDiv):
                return left // right if right else None
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "int"
            and node.args
        ):
            value = number(node.args[0])
            return int(value) if value is not None else None
        return None

    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            resolved = number(value) if value else None
            if len(targets) == 1 and isinstance(targets[0], ast.Name) and resolved is not None:
                values[targets[0].id] = resolved
            elif (
                len(targets) == 1
                and isinstance(targets[0], (ast.Tuple, ast.List))
                and isinstance(value, (ast.Tuple, ast.List))
            ):
                for target, element in zip(targets[0].elts, value.elts):
                    resolved_element = number(element)
                    if isinstance(target, ast.Name) and resolved_element is not None:
                        values[target.id] = resolved_element
    rate = float(values["SAMPLE_RATE_HZ"]) if "SAMPLE_RATE_HZ" in values else None
    window = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "build_windowset":
            defaults = (
                dict(
                    zip(
                        [arg.arg for arg in node.args.args[-len(node.args.defaults) :]],
                        node.args.defaults,
                    )
                )
                if node.args.defaults
                else {}
            )
            if "window_n" in defaults:
                resolved = number(defaults["window_n"])
                window = int(resolved) if resolved is not None else None
    if window is None and isinstance(values.get("EPOCH_N"), (int, float)):
        window = int(values["EPOCH_N"])
        if stem == "sleepedf" and "UP" in values and "DOWN" in values:
            window = int(window * values["UP"] // values["DOWN"])
    return rate, window


def datasets() -> list[DatasetRecord]:
    rows, _ = registry_rows()
    configs_by_id: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
    for config_path in dataset_config_files():
        try:
            config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        dataset_id = str(config.get("id", config_path.stem))
        if dataset_id == "synthetic-v1":
            continue
        configs_by_id.setdefault(dataset_id, []).append((config_path, config))

    result: list[DatasetRecord] = []
    for dataset_id, variants in configs_by_id.items():
        profiles = [entry for entry in variants if entry[0].stem != "pu16k"]
        config_path, config = profiles[0] if profiles else variants[0]
        modality, designation, physical_unit, title = DATASET_PROFILES.get(
            dataset_id, ("unknown", "other configured dataset", "unit not documented", dataset_id)
        )
        stems = {path.stem for path, _ in variants}
        workspaces = set(stems)
        if "speechcmd_w2v" in workspaces:
            workspaces.add("speechcmd_lm")
        aliases = {dataset_id, *stems, *workspaces}
        matched = [row for row in rows if row_matches_dataset(row, aliases)]
        # A configuration file describes intended processing; only a readable NPZ counts as processed.
        data_config = config
        data = processed_data(data_config, config_path.stem)
        split_records = [split for path, _ in variants for split in split_manifests(dataset_id)]
        # Keep each physical manifest once even when several configuration variants share an ID.
        dedup_splits = {str(item.get("path")): item for item in split_records}
        stems_for_source = [path.stem for path, _ in variants if path.stem != "pu16k"]
        metadata_stems = [
            "speechcmd" if stem == "speechcmd_w2v" else stem for stem in stems_for_source
        ]
        rates, windows = (
            zip(*(loader_metadata(stem) for stem in metadata_stems)) if metadata_stems else ((), ())
        )
        unique_rates = {value for value in rates if value is not None}
        unique_windows = {value for value in windows if value is not None}
        configured_window = next(iter(unique_windows)) if len(unique_windows) == 1 else None
        if any(path.stem == "pu16k" for path, _ in variants):
            configured_window = None
        window_variants = []
        for variant_path, _variant_config in variants:
            source_stem = (
                "pu"
                if variant_path.stem == "pu16k"
                else "speechcmd"
                if variant_path.stem == "speechcmd_w2v"
                else variant_path.stem
            )
            _rate, window_size = loader_metadata(source_stem)
            source_note = "dataset loader default"
            if variant_path.stem == "pu16k":
                try:
                    config_text = variant_path.read_text(encoding="utf-8")
                    match = re.search(r"--window-n\s+(\d+)", config_text)
                    if match:
                        window_size = int(match.group(1))
                        source_note = "preparation command documented in pu16k.yaml"
                except OSError:
                    pass
            window_variants.append(
                {"variant": variant_path.stem, "window_samples": window_size, "source": source_note}
            )
        # The root registry belongs to the primary PU benchmark; transfer registries remain isolated.
        compatible_count = len(matched)
        evaluated = compatible_count > 0
        available_experiments: set[str] = set()
        for stem in stems_for_source:
            if stem == "pu":
                workspace_root = repo.DATA_ROOT / "experiments"
            else:
                workspace = "speechcmd_lm" if stem == "speechcmd_w2v" else stem
                workspace_root = repo.DATA_ROOT / "transfer" / workspace / "experiments"
            if workspace_root.is_dir():
                available_experiments.update(
                    child.name
                    for child in workspace_root.iterdir()
                    if child.is_dir() and (child / "summary.json").is_file()
                )
        result.append(
            DatasetRecord(
                id=dataset_id,
                title=title,
                config_path=repo.display_path(config_path),
                windows_path=data["path"],
                available=bool(data["available"]),
                registry_runs=compatible_count,
                reference_model=config.get("f_raw"),
                bottleneck=config.get("bottleneck"),
                split_manifests=list(dedup_splits.values()),
                window_count=data["window_count"],
                class_distribution=data["class_distribution"],
                details_availability=str(data["reason"] or "Processed WindowSet inspected."),
                designation=designation,
                modality=modality,
                sample_rate_hz=next(iter(unique_rates)) if len(unique_rates) == 1 else None,
                configured_window_samples=configured_window,
                physical_unit=physical_unit,
                configuration_variants=[path.stem for path, _ in variants],
                window_variants=window_variants,
                available_experiments=sorted(available_experiments),
                configured_status="configured",
                processed_status="processed"
                if data["available"] and data["window_count"] is not None
                else "present, unreadable"
                if data["available"]
                else "not present",
                evaluated_status="evaluated" if evaluated else "not evaluated",
                compatible_experiment_runs=compatible_count,
            )
        )
    return result


def processed_data(config: dict[str, Any], stem: str) -> dict[str, Any]:
    windows = config.get("windows")
    candidates = [repo.DATA_ROOT / windows] if isinstance(windows, str) else []
    if isinstance(windows, str):
        dataset_id = str(config.get("id", stem))
        workspace = resolve_dataset_workspace(dataset_id, "e1")
        if workspace:
            candidates.append(repo.DATA_ROOT / "transfer" / workspace / windows)
    path = next((item.resolve() for item in candidates if item.is_file()), None)
    if path is None:
        return {
            "available": False,
            "path": windows if isinstance(windows, str) else None,
            "window_count": None,
            "class_distribution": None,
            "reason": "Not available in the current experiment artifacts.",
        }
    try:
        import numpy as np

        with np.load(path, allow_pickle=False) as archive:
            labels = archive["label"]
            distribution = Counter(int(label) for label in labels.tolist())
            return {
                "available": True,
                "path": repo.display_path(path),
                "window_count": len(labels),
                "class_distribution": {
                    str(key): count for key, count in sorted(distribution.items())
                },
                "dataset_id": str(archive["dataset_id"].item()),
                "sample_rate_hz": float(archive["sample_rate_hz"].item()),
                "window_samples": int(archive["x"].shape[1]),
                "reason": None,
            }
    except (ImportError, OSError, KeyError, ValueError, TypeError) as exc:
        return {
            "available": True,
            "path": repo.display_path(path),
            "window_count": None,
            "class_distribution": None,
            "reason": f"Processed file exists but could not be summarized ({type(exc).__name__}).",
        }


def load_profile_rows(dataset: str | None) -> tuple[list[dict[str, Any]] | None, Path, Path]:
    if dataset:
        slug = resolve_dataset_workspace(dataset, "e1")
        if slug is None:
            path = repo.DATA_ROOT / "experiments/e1/profile_table.csv"
            rows, _ = repo.csv_records(path)
            return rows, path, path.with_name("summary.json")
        candidate = repo.safe_path(
            repo.DATA_ROOT,
            Path("transfer") / slug / "experiments/e1/profile_table.csv",
        )
        if candidate and candidate.is_file():
            rows, _ = repo.csv_records(candidate)
            return rows, candidate, candidate.with_name("summary.json")
        if candidate:
            return None, candidate, candidate.with_name("summary.json")
        return (
            None,
            repo.DATA_ROOT / "experiments/e1/profile_table.csv",
            repo.DATA_ROOT / "experiments/e1/summary.json",
        )
    path = repo.DATA_ROOT / "experiments/e1/profile_table.csv"
    rows, _ = repo.csv_records(path)
    return rows, path, path.with_name("summary.json")


def representations(dataset: str | None = None) -> RepresentationDashboard:
    ids = repo.representation_ids()
    profile_rows, path, summary_file = load_profile_rows(dataset)
    summary = repo.read_json(summary_file) or {}
    by_id = {str(row.get("rep_id")): row for row in profile_rows or []}
    raw_payload = (by_id.get("r0_raw") or {}).get("size_mean_bytes")
    framing = repo.framing_overhead_bytes()
    items = []
    for rep_id in ids:
        row = by_id.get(rep_id)
        size = row.get("size_mean_bytes") if row else None
        items.append(
            RepresentationRecord(
                id=rep_id,
                profile_available=row is not None,
                payload_mean_bytes=size,
                payload_q95_bytes=row.get("size_q95_bytes") if row else None,
                wire_mean_bytes=(size + framing)
                if size is not None and framing is not None
                else None,
                compression_ratio=(raw_payload / size) if raw_payload and size else None,
                encode_ms=row.get("t_enc_ms") if row else None,
                encode_q95_ms=row.get("t_enc_q95_ms") if row else None,
                decode_ms=row.get("t_dec_ms") if row else None,
                cloud_head_ms=row.get("t_head_ms") if row else None,
                macro_f1_vs_labels=row.get("macro_f1_mean") if row else None,
                disagreement_vs_reference=row.get("disagreement_mean") if row else None,
                disagreement_sd=row.get("disagreement_sd") if row else None,
                source=repo.display_path(path) if row else None,
            )
        )
    return RepresentationDashboard(
        items=items,
        dataset=dataset,
        framing_overhead_bytes=framing,
        profile_status="available" if profile_rows is not None else "unavailable",
        profile_reason=None
        if profile_rows is not None
        else "Not available in the current experiment artifacts.",
        profile_source=repo.display_path(path) if profile_rows is not None else None,
        experiment="e1",
        fold_count=summary.get("n_folds") if isinstance(summary.get("n_folds"), int) else None,
        generation_timestamp=None,
        freshness_status="unknown",
        freshness_reason="The profile artifact has no scientific generation timestamp; filesystem modification time is not treated as generation provenance.",
        dataset_context=dataset or "pu-v1",
    )


def certification_records(summary: dict[str, Any]) -> list[dict[str, Any]]:
    pattern = re.compile(r"^([^/]+)/a(0\.\d+)/risk_mean$")
    methods = []
    for key, risk in summary.items():
        match = pattern.match(key)
        if not match or not isinstance(risk, (int, float)):
            continue
        method, alpha = match.groups()
        prefix = f"{method}/a{alpha}/"
        methods.append(
            {
                "method": method,
                "alpha": float(alpha),
                "risk_mean": risk,
                "expected_disagreement_risk": risk,
                "risk_mean_definition": "safe-set loss averaged over test windows for V0/V1; greedy policy loss for V2",
                "risk_unit_mean": summary.get(prefix + "risk_unit_mean"),
                "ci_lower": summary.get(prefix + "risk_ci_lo"),
                "ci_upper": summary.get(prefix + "risk_ci_hi"),
                "folds_within_alpha": summary.get(prefix + "folds_within_alpha"),
                "bytes_vs_raw": summary.get(prefix + "bytes_vs_raw"),
                "non_raw_window_fraction": summary.get(prefix + "non_raw_available"),
            }
        )
    return sorted(methods, key=lambda row: (row["alpha"], row["method"]))


def safe_set_result_rows(
    summary_file: Path,
) -> tuple[list[dict[str, Any]], str, str | None, str | None]:
    path = summary_file.with_name("results.parquet")
    rows, error = repo.parquet_records(path)
    if rows is None:
        return [], "unavailable", error, repo.display_path(path)
    keys = (
        "fold",
        "alpha",
        "variant",
        "risk",
        "risk_worst_policy",
        "risk_greedy_policy",
        "risk_unit_mean",
        "safe_set_size",
        "non_raw_available",
        "bytes_vs_raw",
        "n_calib",
        "n_test",
    )
    normalized = [
        {key: row.get(key) for key in keys if key in row}
        for row in rows
        if "safe_set_size" in row or "risk_worst_policy" in row
    ]
    if not normalized:
        return (
            [],
            "unavailable",
            "Result table has no fold-level safe-set metrics.",
            repo.display_path(path),
        )
    return normalized, "available", None, repo.display_path(path)


def hypothesis_specs() -> tuple[str | None, dict[str, dict[str, Any]]]:
    path = repo.ROOT / "docs/research/hypotheses.md"
    content = path.read_text(encoding="utf-8") if path.is_file() else ""
    question_match = re.search(r"## Research question\s+(.+?)(?:\n\n|\Z)", content, re.S)
    question = question_match.group(1).replace("\n", " ").strip() if question_match else None
    specs: dict[str, dict[str, Any]] = {}
    for line in content.splitlines():
        if not line.startswith("| **H"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 5:
            identifier = cells[0].replace("**", "")
            specs[identifier] = {
                "statement": cells[1],
                "metric": cells[2],
                "threshold": cells[3],
                "preregistered": True,
            }
    return question, specs


def holm_results() -> dict[str, tuple[float | None, float | None]]:
    path = repo.DATA_ROOT / "docs/research/results.md"
    if not path.is_file():
        path = repo.ROOT / "docs/research/results.md"
    if not path.is_file():
        return {}
    result = {}
    in_table = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if "| hypothesis | tested over folds | p (raw) | p (Holm) |" in line:
            in_table = True
            continue
        if in_table and line.strip().startswith("|---"):
            continue
        if in_table and not line.strip().startswith("|"):
            break
        if in_table:
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) >= 6 and re.fullmatch(r"H\d+[a-z]?", cells[0]):
                try:
                    result[cells[0]] = (float(cells[2]), float(cells[3]))
                except ValueError:
                    result[cells[0]] = (None, None)
    return result


def hypotheses_dashboard() -> HypothesesDashboard:
    question, specs = hypothesis_specs()
    p_values = holm_results()
    sources = {
        "H1": ("e3", "H1_pass", "H1/b4_extra_cost_vs_oracle"),
        "H2a": ("e2", "H2a_pass", None),
        "H2b": ("e2", "H2b_pass", None),
        "H3": ("e3", "H3_pass", "H3/cost_reduction_vs_b4"),
        "H4": ("e5", "H4_pass", None),
        "H5": ("e5", "H5_pass", "H5/cost_reduction_vs_best_family"),
        "H6": ("e4", "H6_pass", None),
        "H7": ("e7", "H7_pass", None),
    }
    items = []
    for identifier, (experiment, pass_key, effect_key) in sources.items():
        summary, path = read_summary(experiment)
        passed = summary.get(pass_key) if summary else None
        raw_p, holm_p = p_values.get(identifier, (None, None))
        preregistered = specs.get(identifier, {}).get("preregistered")
        if passed is None:
            status = "not_evaluated"
        elif passed and preregistered and holm_p is not None and holm_p < 0.05:
            status = "supported"
        elif passed and not preregistered:
            status = "exploratory"
        else:
            status = "not_supported"
        ci = None
        if summary and identifier == "H3":
            lower = summary.get("H3/cost_reduction_vs_b4_ci_lo")
            upper = summary.get("H3/cost_reduction_vs_b4_ci_hi")
            ci = [lower, upper] if lower is not None and upper is not None else None
        if summary and identifier == "H5":
            lower, upper = summary.get("H5/ci_lo"), summary.get("H5/ci_hi")
            ci = [lower, upper] if lower is not None and upper is not None else None
        items.append(
            HypothesisRecord(
                id=identifier,
                **specs.get(identifier, {}),
                status=status,
                threshold_pass=passed,
                raw_p_value=raw_p,
                holm_adjusted_p_value=holm_p,
                effect_size=summary.get(effect_key) if summary and effect_key else None,
                confidence_interval=ci,
                source=repo.display_path(path) if summary else None,
            )
        )
    return HypothesesDashboard(
        question=question,
        items=items,
        correction="Holm–Bonferroni, family-wise α=0.05 (as reported in docs/research/results.md).",
        source=repo.display_path(repo.ROOT / "docs/research/hypotheses.md"),
    )


def experiment_row(row: dict[str, Any]) -> dict[str, Any]:
    """Add explicitly sourced display metadata without mutating registry fields."""
    params = row.get("params") if isinstance(row.get("params"), dict) else {}
    dataset_value = params.get("dataset", params.get("dataset_id"))
    workspace = str(row.get("registry_workspace") or "")
    if dataset_value:
        dataset_label = str(dataset_value)
        dataset_resolution = "recorded in params"
    elif workspace == "root":
        dataset_label = "Paderborn PU (root registry)"
        dataset_resolution = "registry source workspace; dataset is not serialized in params"
    else:
        config_stems = {path.stem for path in dataset_config_files()}
        stem = "speechcmd_w2v" if workspace == "speechcmd_lm" else workspace
        config = next((path for path in dataset_config_files() if path.stem == stem), None)
        if config and config.stem in config_stems:
            try:
                dataset_id = (yaml.safe_load(config.read_text(encoding="utf-8")) or {}).get("id")
            except (OSError, yaml.YAMLError):
                dataset_id = None
            dataset_label = str(dataset_id) if dataset_id else "Not recorded"
            dataset_resolution = "registry source workspace; dataset is not serialized in params"
        else:
            dataset_label = "Not recorded"
            dataset_resolution = (
                "dataset could not be recovered from params or a matching workspace configuration"
            )
    policy_value = params.get("policy")
    return {
        **row,
        "dataset_label": dataset_label,
        "dataset_resolution": dataset_resolution,
        "policy_label": str(policy_value) if policy_value is not None else "Not recorded",
        "policy_resolution": "recorded in params"
        if policy_value is not None
        else "Registry params are empty; policy cannot be joined to an aggregate experiment artifact for this run.",
    }


def artifact_paths() -> list[Path]:
    roots = [repo.DATA_ROOT / "experiments", *repo.DATA_ROOT.glob("transfer/*/experiments")]
    allowed = {".json", ".csv", ".parquet", ".svg", ".png", ".pdf", ".md"}
    paths = [
        path
        for root in roots
        if root.is_dir()
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in allowed
    ]
    paths.extend((repo.DATA_ROOT / "artifacts/profiles/local.json",))
    return sorted(set(path for path in paths if path.is_file()))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "reproute-research-api"}


@app.get("/api/project", response_model=ProjectMetadata)
def project() -> ProjectMetadata:
    rows, unavailable = registry_rows()
    return ProjectMetadata(
        name="RepRoute",
        description="Representation-aware, risk-certified edge-cloud data offloading research.",
        repository_root="repository-root",
        data_root="configured-work-root",
        registry={
            "status": "unavailable"
            if unavailable and not rows
            else "partially_available"
            if unavailable
            else "available",
            "reason": "; ".join(unavailable) if unavailable else None,
            "source": "Parquet run registries",
        },
        api_version=app.version,
    )


@app.get("/api/overview", response_model=Overview)
def overview() -> Overview:
    rows, unavailable = registry_rows()
    dataset_rows = datasets()
    rows.sort(key=lambda row: str(row.get("created_utc", "")))
    profiles = representations()
    registry_path = repo.DATA_ROOT / "experiments/registry.parquet"
    root_rows = sum(row.get("registry_workspace") == "root" for row in rows)
    transfer_rows = len(rows) - root_rows
    report_path = repo.ROOT / "docs/research/results.md"
    report_text = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""
    report_match = re.search(
        r"Generated by `scripts/report\.py` from the run registry \((\d+) runs\)", report_text
    )
    return Overview(
        registry={
            "status": "unavailable"
            if unavailable and not rows
            else "partially_available"
            if unavailable
            else "available",
            "reason": "; ".join(unavailable) if unavailable else None,
            "source": "Parquet run registries",
        },
        run_count=len(rows) if rows or not unavailable else None,
        dataset_count=len(dataset_rows),
        latest_run=experiment_row(rows[-1]) if rows else None,
        datasets=dataset_rows,
        freshness=repo.timestamp(registry_path) if registry_path.is_file() else "unavailable",
        provenance={
            "registry_path": repo.display_path(registry_path),
            "summary": "Root and transfer registries are counted separately; the root Paderborn count is not combined with the generated Paderborn report snapshot. Filesystem mtime is not scientific generation provenance.",
        },
        representation_count=len(profiles.items),
        representation_profiles_available=sum(item.profile_available for item in profiles.items),
        registry_counts={
            "root_paderborn": root_rows,
            "transfer": transfer_rows,
            "total_readable": len(rows),
            "source": "experiments/registry.parquet plus transfer/*/experiments/registry.parquet",
            "report_snapshot_runs": int(report_match.group(1)) if report_match else None,
            "report_snapshot_source": "docs/research/results.md header; generated Paderborn report",
        },
        processed_dataset_count=sum(
            dataset.processed_status == "processed" for dataset in dataset_rows
        ),
    )


@app.get("/api/datasets", response_model=list[DatasetRecord])
def list_datasets() -> list[DatasetRecord]:
    return datasets()


@app.get("/api/representations", response_model=RepresentationDashboard)
def representation_dashboard(dataset: str | None = None) -> RepresentationDashboard:
    return representations(dataset)


@app.get("/api/certification", response_model=CertificationDashboard)
def certification(
    experiment: str = "e2",
    dataset: str | None = None,
    alpha: float | None = Query(default=None, ge=0, le=1),
    variant: str | None = None,
) -> CertificationDashboard:
    summary, path = read_summary(experiment, dataset)
    set_rows, set_status, set_reason, set_source = safe_set_result_rows(path)
    if alpha is not None:
        set_rows = [row for row in set_rows if row.get("alpha") == alpha]
    if variant:
        set_rows = [row for row in set_rows if row.get("variant") == variant]
    if summary is None:
        return CertificationDashboard(
            experiment=experiment,
            dataset=dataset,
            records=[],
            hypotheses={},
            safe_set_composition={
                "status": "unavailable",
                "reason": "No per-window safe-set membership artifact is available.",
            },
            safe_set_results=set_rows,
            safe_set_results_status=set_status,
            safe_set_results_reason=set_reason,
            safe_set_results_source=set_source,
            calibration_units=None,
            fold_count=None,
            source=repo.display_path(path),
            status="unavailable",
            reason="Not available in the current experiment artifacts.",
        )
    records = certification_records(summary)
    if alpha is not None:
        records = [row for row in records if row.get("alpha") == alpha]
    if variant:
        records = [row for row in records if row.get("method") == variant]
    return CertificationDashboard(
        experiment=experiment,
        dataset=dataset,
        records=records,
        hypotheses={key: summary.get(key) for key in ("H2a_pass", "H2b_pass") if key in summary},
        safe_set_composition={
            "status": "unavailable",
            "reason": "No per-window safe-set membership artifact is available.",
        },
        safe_set_results=set_rows,
        safe_set_results_status=set_status,
        safe_set_results_reason=set_reason,
        safe_set_results_source=set_source,
        calibration_units=summary.get("n_calibration_units"),
        fold_count=summary.get("n_folds"),
        source=repo.display_path(path),
        status="available" if records else "unavailable",
        reason=None
        if records
        else "No certification records match the selected experiment, target alpha, and certificate variant.",
    )


@app.get("/api/selection-cost", response_model=SelectionDashboard)
def selection_cost(
    experiment: str = "e3", dataset: str | None = None, scenario: str | None = None
) -> SelectionDashboard:
    selected = scenario or experiment
    summary, summary_file = read_summary(selected, dataset)
    csv_path = summary_file.with_name("by_policy.csv")
    rows, csv_error = repo.csv_records(csv_path)
    overhead = repo.framing_overhead_bytes()
    if rows is not None and overhead is not None:
        rows = [
            {
                **row,
                "framing_overhead_bytes": overhead,
                "payload_bytes": row.get("bytes") - overhead
                if isinstance(row.get("bytes"), (int, float)) and row.get("bytes") >= overhead
                else None,
            }
            for row in rows
        ]
    return SelectionDashboard(
        experiment=selected,
        dataset=dataset,
        scenario=scenario,
        policies=rows or [],
        summary=summary,
        source=repo.display_path(csv_path) if rows is not None else repo.display_path(summary_file),
        status="available" if rows is not None or summary is not None else "unavailable",
        reason=None
        if rows is not None or summary is not None
        else (csv_error or "Summary is unavailable."),
        selection_distribution={
            "status": "unavailable",
            "reason": "Per-window selected-representation counts are not in the current artifacts.",
        },
    )


@app.get("/api/network-runtime", response_model=NetworkDashboard)
def network_runtime(experiment: str = "e7", dataset: str | None = None) -> NetworkDashboard:
    summary, path = read_summary(experiment, dataset)
    rows = summary.get("rows", []) if summary else []
    backend = summary.get("backend") if summary else None
    observations = re.search(r"(\d+) windows per rate", backend or "")
    classification = (
        "loopback measurement plus DES simulation"
        if backend and "loopback" in backend.casefold()
        else "Docker netem measurement plus DES simulation"
        if backend and "docker" in backend.casefold()
        else "source classification unavailable"
    )
    enriched_rows = (
        [
            {
                **row,
                "experiment": experiment,
                "test_environment": backend,
                "measurement_classification": classification,
                "observations": int(observations.group(1)) if observations else None,
                "delivery_rate": row.get("delivered_real"),
            }
            for row in rows
            if isinstance(row, dict)
        ]
        if isinstance(rows, list)
        else []
    )
    return NetworkDashboard(
        experiment=experiment,
        dataset=dataset,
        backend=backend,
        rows=enriched_rows,
        framing_overhead_bytes=repo.framing_overhead_bytes(),
        source=repo.display_path(path),
        status="available" if rows else "unavailable",
        reason=None if rows else "No runtime rows are available for this experiment.",
        observations_per_setting=int(observations.group(1)) if observations else None,
        measurement_classification=classification,
        test_environment=backend,
    )


@app.get("/api/hypotheses", response_model=HypothesesDashboard)
def hypotheses() -> HypothesesDashboard:
    return hypotheses_dashboard()


@app.get("/api/search")
def global_search(
    q: str = Query(min_length=1, max_length=120), limit: int = Query(default=8, ge=1, le=20)
) -> dict[str, Any]:
    query = q.strip().casefold()
    if not query:
        return {"query": q, "groups": [], "total": 0}
    groups: list[dict[str, Any]] = []

    def add_group(kind: str, candidates: list[dict[str, Any]]) -> None:
        matches = [
            item
            for item in candidates
            if query in " ".join(str(value) for value in item.values()).casefold()
        ]
        if matches:
            groups.append({"kind": kind, "items": matches[:limit], "total": len(matches)})

    add_group(
        "Datasets",
        [
            {
                "id": item.id,
                "title": item.title,
                "subtitle": f"{item.id} · {item.designation} · {item.processed_status}",
                "href": f"/datasets?dataset={item.id}",
            }
            for item in datasets()
        ],
    )
    rows, _ = registry_rows()
    unique_experiments = {
        (str(row.get("registry_workspace")), str(row.get("experiment"))): row for row in rows
    }
    add_group(
        "Experiments",
        [
            {
                "id": f"exp:{row.get('registry_workspace')}:{row.get('experiment')}",
                "title": str(row.get("experiment") or "Experiment"),
                "subtitle": f"{row.get('registry_workspace', 'unknown workspace')} workspace · {row.get('created_utc', 'timestamp not recorded')}",
                "href": f"/experiments?search={row.get('experiment', '')}",
            }
            for row in unique_experiments.values()
        ],
    )
    add_group(
        "Run IDs",
        [
            {
                "id": str(row.get("run_id")),
                "title": str(row.get("run_id")),
                "subtitle": f"{row.get('experiment', 'experiment not recorded')} · {row.get('registry_source', 'registry source unavailable')}",
                "href": f"/experiments?run={row.get('run_id', '')}",
            }
            for row in rows
        ],
    )
    add_group(
        "Representations",
        [
            {
                "id": rid,
                "title": rid,
                "subtitle": "Implementation menu entry; profile measurements may be unavailable.",
                "href": "/representations?representation=" + rid,
            }
            for rid in repo.representation_ids()
        ],
    )
    policy_rows: list[dict[str, Any]] = []
    for path in artifact_paths():
        if path.name != "by_policy.csv":
            continue
        rows_csv, _ = repo.csv_records(path)
        for row in rows_csv or []:
            name = row.get("policy")
            if name is not None:
                policy_rows.append(
                    {
                        "id": f"{repo.display_path(path)}:{name}",
                        "title": str(name),
                        "subtitle": repo.display_path(path),
                        "href": "/selection?scenario="
                        + path.parent.name
                        + "&policy_group=&selection_policies="
                        + str(name),
                    }
                )
    # Keep one result for a policy repeated in multiple rows of the same artifact, but retain source paths.
    policies = list({item["id"]: item for item in policy_rows}.values())
    add_group("Policies", policies)
    add_group(
        "Artifacts",
        [
            {
                "id": item.as_posix(),
                "title": item.name,
                "subtitle": repo.display_path(item),
                "href": "/artifacts?search=" + item.name,
            }
            for item in artifact_paths()
        ],
    )
    hypothesis_data = hypotheses_dashboard()
    add_group(
        "Hypotheses",
        [
            {
                "id": item.id,
                "title": item.id,
                "subtitle": item.statement or item.status,
                "href": "/experiments?hypothesis=" + item.id,
            }
            for item in hypothesis_data.items
        ],
    )
    return {"query": q, "groups": groups, "total": sum(group["total"] for group in groups)}


@app.get("/api/experiments")
def experiments(
    dataset: str | None = None,
    policy: str | None = None,
    scenario: str | None = None,
    search: str | None = None,
    sort_by: str = "created_utc",
    descending: bool = True,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    rows, unavailable = registry_rows()
    if dataset:
        rows = [row for row in rows if row_matches_dataset(row, {dataset})]
    if policy:
        if policy == "Not recorded":
            rows = [
                row
                for row in rows
                if not isinstance(row.get("params"), dict) or not row["params"].get("policy")
            ]
        else:
            rows = [
                row
                for row in rows
                if isinstance(row.get("params"), dict)
                and str(row["params"].get("policy", "")) == policy
            ]
    if scenario:
        rows = [
            row
            for row in rows
            if isinstance(row.get("params"), dict)
            and str(row["params"].get("scenario", "")) == scenario
        ]
    if search:
        query = search.casefold()
        rows = [row for row in rows if query in str(row).casefold()]
    allowed_sort = {"created_utc", "experiment", "seed", "run_id", "git_sha"}
    sort_key = sort_by if sort_by in allowed_sort else "created_utc"

    def sort_value(row: dict[str, Any]) -> tuple[int, float, str]:
        value = row.get(sort_key)  # numbers sort as numbers (seed 2 before 10), the rest as text
        return (
            (0, float(value), "") if isinstance(value, (int, float)) else (1, 0.0, str(value or ""))
        )

    rows.sort(key=sort_value, reverse=descending)
    return {
        "status": "available" if rows or not unavailable else "unavailable",
        "total": len(rows),
        "offset": offset,
        "limit": limit,
        "items": [experiment_row(row) for row in rows[offset : offset + limit]],
        "unavailable_registries": unavailable,
        "source": "root and transfer Parquet registries",
    }


@app.get("/api/runs/{run_id}")
def run_detail(run_id: str, dataset: str | None = None) -> dict[str, Any]:
    rows, unavailable = registry_rows()
    match = next(
        (
            row
            for row in rows
            if str(row.get("run_id")) == run_id
            and (dataset is None or row_matches_dataset(row, {dataset}))
        ),
        None,
    )
    if match is None:
        if unavailable and not rows:
            raise HTTPException(503, detail={"status": "unavailable", "registries": unavailable})
        raise HTTPException(404, detail="Run ID not found in readable experiment registries.")
    return repo.sanitize(experiment_row(match))


@app.get("/api/experiments/compare")
def compare_experiments(
    run_ids: list[str] = Query(min_length=2, max_length=10),
    dimension: str = Query(
        default="auto", pattern="^(auto|policy|network_condition|representation|dataset_transfer)$"
    ),
) -> dict[str, Any]:
    if len(set(run_ids)) != len(run_ids):
        raise HTTPException(422, detail="Run IDs must be unique.")
    rows, unavailable = registry_rows()
    by_id = {str(row.get("run_id")): row for row in rows}
    missing = [run_id for run_id in run_ids if run_id not in by_id]
    if missing:
        raise HTTPException(
            404,
            detail={
                "message": "One or more run IDs are not in readable registries.",
                "missing": missing,
                "unavailable_registries": unavailable,
            },
        )
    selected = [by_id[run_id] for run_id in run_ids]

    def conditions(row: dict[str, Any]) -> dict[str, Any]:
        params = row.get("params") if isinstance(row.get("params"), dict) else {}
        display = experiment_row(row)
        registry_source = Path(str(row.get("registry_source") or "experiments/registry.parquet"))
        meta_path = repo.safe_path(
            repo.DATA_ROOT,
            registry_source.parent / str(row.get("experiment") or "") / "results.meta.json",
        )
        meta = repo.read_json(meta_path) if meta_path else None
        folds = meta.get("folds") if isinstance(meta, dict) else None
        dataset_value = params.get("dataset", params.get("dataset_id")) or display.get(
            "dataset_label"
        )
        workspace = str(row.get("registry_workspace") or "")
        if params.get("dataset", params.get("dataset_id")):
            dataset_value = params.get("dataset", params.get("dataset_id"))
        elif workspace == "root":
            dataset_value = "pu-v1"
        else:
            dataset_value = next(
                (
                    identifier
                    for identifier, aliases in dataset_alias_map().items()
                    if workspace in aliases
                ),
                None,
            )
        return {
            "dataset": str(dataset_value) if dataset_value is not None else None,
            "task": str(params.get("task", params.get("task_id")) or "") or None,
            "experiment": str(row.get("experiment") or "") or None,
            "experiment_family": "e7"
            if str(row.get("experiment") or "").lower() == "e7d"
            else (
                re.match(r"^(e\d+)(?:_|$)", str(row.get("experiment") or ""), re.I).group(1).lower()
                if re.match(r"^(e\d+)(?:_|$)", str(row.get("experiment") or ""), re.I)
                else None
            ),
            "split_id": (str(meta.get("split_id") or "") or None)
            if isinstance(meta, dict)
            else None,
            "fold_count": len(str(folds).split(",")) if folds else None,
            "config_hash": str(meta.get("config_hash") or "") if isinstance(meta, dict) else None,
            "run_config_hash": str(row.get("config_hash") or "") or None,
            "workload": str(params.get("workload", params.get("scenario")) or "") or None,
            "policy": str(params.get("policy") or "") or None,
            "representation": str(
                params.get("representation_id", params.get("representation")) or ""
            )
            or None,
            "params_available": bool(params),
            "metadata_source": repo.display_path(meta_path)
            if meta_path and meta_path.is_file()
            else None,
        }

    by_run = {str(row.get("run_id")): conditions(row) for row in selected}
    datasets = {value["dataset"] for value in by_run.values() if value["dataset"]}
    split_ids = {value["split_id"] for value in by_run.values() if value["split_id"]}
    families = {
        value["experiment_family"] for value in by_run.values() if value["experiment_family"]
    }
    dimension_field = {
        "policy": "policy",
        "network_condition": "workload",
        "representation": "representation",
    }.get(dimension)
    missing = sorted(
        field
        for field in ("dataset", "experiment_family")
        if any(not value.get(field) for value in by_run.values())
    )
    if dimension != "dataset_transfer" and any(
        not value.get("split_id") for value in by_run.values()
    ):
        missing.append("split_id")
    if dimension_field and any(not value.get(dimension_field) for value in by_run.values()):
        missing.append(dimension_field)
    missing = sorted(set(missing))
    fields_differ: list[str] = []
    if len(datasets) > 1 and dimension != "dataset_transfer":
        fields_differ.append("dataset/task")
    if len(split_ids) > 1 and dimension != "dataset_transfer":
        fields_differ.append("evaluation split protocol")
    if len(families) > 1:
        fields_differ.append("experiment/metric family")
    tasks = {value["task"] for value in by_run.values() if value["task"]}
    if len(tasks) > 1:
        fields_differ.append("task definition")

    metric_sets = [set((row.get("metrics") or {}).keys()) for row in selected]
    common_metric_keys = sorted(set.intersection(*metric_sets)) if metric_sets else []
    if fields_differ:
        status, category = "incompatible", "not_comparable"
        reason = "Runs differ on required comparison conditions: " + ", ".join(fields_differ) + "."
    elif missing:
        status, category = "cannot_establish", "metadata_missing"
        reason = (
            "Compatibility cannot be established because required provenance is missing: "
            + ", ".join(missing)
            + "."
        )
    elif not common_metric_keys:
        status, category = "cannot_establish", "metadata_missing"
        reason = "No metric key is recorded in every selected run, so a shared comparison cannot be established."
    elif dimension == "dataset_transfer":
        if len(datasets) < 2:
            status, category = "cannot_establish", "metadata_missing"
            reason = "Dataset-transfer comparison requires at least two distinct, provenance-resolved datasets."
        else:
            status, category = "compatible_with_caveats", "comparable_with_caveats"
            reason = "The same experiment/metric family is recorded across distinct datasets. Values are shown side by side as descriptive transfer evidence; task/label definitions may vary, so direct deltas and pooled summaries are withheld."
    elif dimension_field:
        dimension_values = {
            value[dimension_field] for value in by_run.values() if value[dimension_field]
        }
        same_experiment = len({value["experiment"] for value in by_run.values()}) == 1
        same_config = (
            all(value["config_hash"] for value in by_run.values())
            and len({value["config_hash"] for value in by_run.values()}) == 1
        )
        if len(dimension_values) > 1:
            status, category = "compatible_with_caveats", "comparable_with_caveats"
            reason = f"Dataset and evaluation split match; comparing the recorded {dimension.replace('_', ' ')} dimension. Treat differences descriptively and consult the per-run provenance."
        elif same_experiment and same_config:
            status, category = "compatible", "strictly_comparable"
            reason = f"Dataset, evaluation split, and {dimension.replace('_', ' ')} match."
        else:
            status, category = "compatible_with_caveats", "comparable_with_caveats"
            reason = f"Dataset, evaluation split, and {dimension.replace('_', ' ')} match, but experiment configurations differ."
    else:
        same_experiment = len({value["experiment"] for value in by_run.values()}) == 1
        same_config = (
            all(value["config_hash"] for value in by_run.values())
            and len({value["config_hash"] for value in by_run.values()}) == 1
        )
        workload_values = {value["workload"] for value in by_run.values() if value["workload"]}
        policy_values = {value["policy"] for value in by_run.values() if value["policy"]}
        if (
            same_experiment
            and same_config
            and len(workload_values) <= 1
            and len(policy_values) <= 1
        ):
            status, category = "compatible", "strictly_comparable"
            reason = "Dataset, recorded evaluation split, experiment family, and experiment configuration match."
        else:
            status, category = "compatible_with_caveats", "comparable_with_caveats"
            reason = "Dataset, recorded evaluation split, and experiment family match; experiment configurations differ or secondary workload/policy metadata is incomplete. Interpret this as a descriptive comparison."

    metric_keys = common_metric_keys if status in {"compatible", "compatible_with_caveats"} else []
    metrics = []
    for key in metric_keys:
        values = {run_id: (by_id[run_id].get("metrics") or {}).get(key) for run_id in run_ids}
        baseline = values[run_ids[0]]
        metrics.append(
            {
                "metric": key,
                **values,
                "delta_vs_first": None
                if dimension == "dataset_transfer"
                else {
                    run_id: value - baseline
                    if isinstance(value, (int, float)) and isinstance(baseline, (int, float))
                    else None
                    for run_id, value in values.items()
                },
            }
        )
    return {
        "status": status,
        "category": category,
        "run_ids": run_ids,
        "items": [experiment_row(row) for row in selected],
        "metrics": metrics,
        "compatibility": {
            "runs": by_run,
            "differing_fields": fields_differ,
            "missing_required_fields": missing,
        },
        "reason": reason,
        "metric_comparison": (
            "Shared metric fields are shown by dataset. No cross-dataset deltas are calculated; no missing value is treated as zero."
            if dimension == "dataset_transfer"
            else "Only metric keys present in every selected run are compared; no missing value is treated as zero."
        ),
        "dimension": dimension,
        "source": "root and transfer Parquet registries",
    }


@app.get("/api/experiments/catalog")
def experiment_catalog(prefix: str = "e3") -> dict[str, Any]:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", prefix):
        raise HTTPException(422, detail="Invalid experiment prefix.")
    roots = [repo.DATA_ROOT / "experiments", *repo.DATA_ROOT.glob("transfer/*/experiments")]
    items = []
    for root in roots:
        for path in sorted(root.glob(f"{prefix}*/summary.json")):
            metadata = repo.read_json(path.with_name("results.meta.json"))
            items.append(
                {
                    "id": path.parent.name,
                    "dataset": path.parents[2].name
                    if path.parents[1].name == "experiments" and path.parents[3].name == "transfer"
                    else None,
                    "summary_available": repo.read_json(path) is not None,
                    "metadata": metadata,
                    "source": repo.display_path(path),
                    "modified_utc": repo.timestamp(path),
                }
            )
    return {"items": items, "count": len(items), "prefix": prefix}


@app.get("/api/results/summary")
def result_summary(experiment: str = "e1", dataset: str | None = None) -> dict[str, Any]:
    summary, path = read_summary(experiment, dataset)
    return {
        "status": "available" if summary is not None else "unavailable",
        "reason": None
        if summary is not None
        else "Not available in the current experiment artifacts.",
        "experiment": experiment,
        "dataset": dataset,
        "summary": summary,
        "source": repo.display_path(path),
        "modified_utc": repo.timestamp(path) if path.is_file() else None,
    }


@app.get("/api/decisions", response_model=DecisionsDashboard)
def decisions(
    experiment: str = "e3",
    dataset: str | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
) -> DecisionsDashboard:
    dataset_prefix = Path("transfer") / dataset if dataset else Path()
    root = repo.safe_path(repo.DATA_ROOT, dataset_prefix / "artifacts/folds")
    files = sorted(root.glob("**/table.npz")) if root and root.is_dir() else []
    if not files:
        return DecisionsDashboard(
            status="unavailable",
            experiment=experiment,
            reason="Per-window decision records (candidate scores, safe set, selected representation and cloud outcome) are not available in the current experiment artifacts.",
        )
    return DecisionsDashboard(
        status="unavailable",
        experiment=experiment,
        reason="Fold tables are present, but the Phase 1 API has no validated read-only decision projection for this artifact schema.",
        source=repo.display_path(files[0]),
    )


TRACE_DIR = repo.DATA_ROOT / "decision-traces"


def trace_file(run_id: str) -> Path | None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", run_id):
        raise HTTPException(422, detail="Invalid run ID.")
    return repo.safe_path(TRACE_DIR, f"{run_id}.jsonl")


def trace_manifest(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("rb") as stream:
            raw = json.loads(stream.readline().decode("utf-8"))
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 8192))
            tail = stream.read().decode("utf-8").splitlines()
        footer = json.loads(tail[-1]) if tail else {}
        if raw.get("record_type") != "manifest" or raw.get("schema_version") != 1:
            return None
        if (raw.get("provenance") or {}).get("run_id") != path.stem:
            return None
        if footer.get("record_type") != "footer" or footer.get("schema_version") != 1:
            raw["trace_complete"] = False
            raw["footer_window_count"] = None
        else:
            raw["trace_complete"] = bool(footer.get("complete"))
            raw["footer_window_count"] = footer.get("window_count")
        return raw
    except (OSError, UnicodeError, json.JSONDecodeError, AttributeError):
        return None


def iter_trace_records(path: Path):
    with path.open(encoding="utf-8") as stream:
        next(stream, None)
        for line_number, line in enumerate(stream, start=2):
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeError):
                raise ValueError(f"Corrupted trace JSONL at line {line_number}.") from None
            if row.get("record_type") == "footer":
                continue
            if row.get("record_type") != "window" or row.get("schema_version") != 1:
                raise ValueError(f"Unsupported trace record at line {line_number}.")
            if row.get("run_id") != path.stem:
                raise ValueError(f"Trace run ID does not match its file at line {line_number}.")
            yield row


def registry_run_for_trace(run_id: str) -> dict[str, Any] | None:
    rows, _ = registry_rows()
    return next((row for row in rows if str(row.get("run_id")) == run_id), None)


@app.get("/api/decision-traces/runs", response_model=DecisionTraceRuns)
def decision_trace_runs(
    dataset: str | None = None, experiment: str | None = None
) -> DecisionTraceRuns:
    rows, unavailable = registry_rows()
    if dataset:
        rows = [row for row in rows if row_matches_dataset(row, {dataset})]
    if experiment:
        rows = [row for row in rows if str(row.get("experiment") or "") == experiment]
    files = sorted(TRACE_DIR.glob("*.jsonl")) if TRACE_DIR.is_dir() else []
    manifests = {path.stem: trace_manifest(path) for path in files}
    items_by_id: dict[str, DecisionTraceRun] = {}
    for row in rows:
        run_id = str(row.get("run_id") or "")
        manifest = manifests.get(run_id)
        dataset_label = experiment_row(row).get("dataset_label")
        items_by_id[run_id] = DecisionTraceRun(
            run_id=run_id,
            experiment=str(row.get("experiment") or "") or None,
            dataset=str(dataset_label) if dataset_label else None,
            trace_available=manifest is not None,
            trace_status=("available" if manifest.get("trace_complete") else "incomplete trace")
            if manifest
            else "not recorded for this historical run",
        )
    for run_id, manifest in manifests.items():
        if run_id in items_by_id or manifest is None:
            continue
        provenance = manifest.get("provenance") or {}
        if dataset and provenance.get("dataset_id") != dataset:
            continue
        if experiment and provenance.get("experiment_id") != experiment:
            continue
        items_by_id[run_id] = DecisionTraceRun(
            run_id=run_id,
            experiment=provenance.get("experiment_id"),
            dataset=provenance.get("dataset_id"),
            trace_available=True,
            trace_status="available",
        )
    items = sorted(items_by_id.values(), key=lambda item: (not item.trace_available, item.run_id))
    available_count = sum(item.trace_available for item in items)
    return DecisionTraceRuns(
        status="available" if available_count else "unavailable",
        items=items,
        total=len(items),
        available_count=available_count,
        unavailable_count=len(items) - available_count,
        reason=None
        if available_count
        else "No versioned per-window traces are recorded for the matching runs.",
        source="run registry and versioned decision-traces JSONL",
    )


@app.get("/api/decision-traces/runs/{run_id}/summary", response_model=DecisionTraceSummary)
def decision_trace_summary(run_id: str) -> DecisionTraceSummary:
    path = trace_file(run_id)
    if path is None or not path.is_file():
        registered = registry_run_for_trace(run_id)
        if registered is None:
            raise HTTPException(
                404, detail="Run ID was not found in readable registries or trace manifests."
            )
        return DecisionTraceSummary(
            status="unavailable",
            run_id=run_id,
            reason="This historical run did not record a versioned per-window decision trace. Earlier telemetry is not associated with this run in a validated trace schema.",
        )
    manifest = trace_manifest(path)
    if manifest is None:
        return DecisionTraceSummary(
            status="corrupt",
            run_id=run_id,
            source=repo.display_path(path),
            reason="Trace manifest is missing, malformed, or uses an unsupported schema version.",
        )
    outcomes: Counter[str] = Counter()
    representation_counts: Counter[str] = Counter()
    count = 0
    try:
        for row in iter_trace_records(path):
            count += 1
            outcomes[str(row.get("transmission", {}).get("status") or "unavailable")] += 1
            selected_rep = row.get("selection", {}).get("selected_representation_id")
            if selected_rep:
                representation_counts[str(selected_rep)] += 1
    except (OSError, ValueError) as exc:
        return DecisionTraceSummary(
            status="corrupt", run_id=run_id, source=repo.display_path(path), reason=str(exc)
        )
    complete = manifest.get("trace_complete") is True
    return DecisionTraceSummary(
        status="available" if complete else "incomplete",
        run_id=run_id,
        provenance=manifest.get("provenance"),
        window_count=count,
        outcomes=dict(outcomes),
        representation_counts=dict(representation_counts),
        source=repo.display_path(path),
        reason=None
        if complete
        else "Trace ended without a successful completion footer; the recorded windows are partial.",
    )


@app.get("/api/decision-traces/runs/{run_id}/windows", response_model=DecisionTracePage)
def decision_trace_windows(
    run_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    search: str | None = None,
) -> DecisionTracePage:
    path = trace_file(run_id)
    if path is None or not path.is_file():
        if registry_run_for_trace(run_id):
            return DecisionTracePage(
                status="unavailable",
                run_id=run_id,
                offset=offset,
                limit=limit,
                reason="This historical run did not record a versioned per-window decision trace.",
            )
        raise HTTPException(
            404, detail="Run ID was not found in readable registries or trace manifests."
        )
    if trace_manifest(path) is None:
        return DecisionTracePage(
            status="corrupt",
            run_id=run_id,
            offset=offset,
            limit=limit,
            reason="Trace manifest is missing, malformed, or uses an unsupported schema version.",
        )
    items: list[dict[str, Any]] = []
    total = 0
    try:
        for row in iter_trace_records(path):
            if search and search.casefold() not in str(row.get("window_id", "")).casefold():
                continue
            if total >= offset and len(items) < limit:
                items.append(row)
            total += 1
    except (OSError, ValueError) as exc:
        return DecisionTracePage(
            status="corrupt", run_id=run_id, offset=offset, limit=limit, reason=str(exc)
        )
    return DecisionTracePage(
        status="available",
        run_id=run_id,
        items=items,
        total=total,
        offset=offset,
        limit=limit,
        source=repo.display_path(path),
    )


def trace_window(run_id: str, window_id: int) -> tuple[Path, dict[str, Any]]:
    path = trace_file(run_id)
    if path is None or not path.is_file():
        if registry_run_for_trace(run_id):
            raise HTTPException(
                404,
                detail="This historical run did not record a versioned per-window decision trace.",
            )
        raise HTTPException(
            404, detail="Run ID was not found in readable registries or trace manifests."
        )
    if trace_manifest(path) is None:
        raise HTTPException(500, detail="Trace manifest is missing, malformed, or unsupported.")
    try:
        for row in iter_trace_records(path):
            if row.get("window_id") == window_id:
                return path, row
    except (OSError, ValueError) as exc:
        raise HTTPException(500, detail=str(exc)) from exc
    raise HTTPException(404, detail="Window ID was not found in this run's trace.")


@app.get("/api/decision-traces/runs/{run_id}/windows/{window_id}")
def decision_trace_window(run_id: str, window_id: int) -> dict[str, Any]:
    path, row = trace_window(run_id, window_id)
    return {"status": "available", "source": repo.display_path(path), "item": row}


@app.get("/api/decision-traces/runs/{run_id}/windows/{window_id}/stages/{stage}")
def decision_trace_stage(run_id: str, window_id: int, stage: str) -> dict[str, Any]:
    allowed = {
        "input",
        "candidates",
        "certification",
        "cost_evaluation",
        "selection",
        "encoding",
        "transmission",
        "cloud",
    }
    if stage not in allowed:
        raise HTTPException(422, detail=f"Stage must be one of: {', '.join(sorted(allowed))}.")
    path, row = trace_window(run_id, window_id)
    value: Any = row.get(stage)
    if stage == "input":
        value = {
            key: row.get(key)
            for key in (
                "window_id",
                "timestamp_utc",
                "dataset_id",
                "experiment_id",
                "fold",
                "repeat",
                "reference_prediction",
            )
        }
    return {
        "status": "available" if value is not None else "unavailable",
        "run_id": run_id,
        "window_id": window_id,
        "stage": stage,
        "data": value,
        "reason": None
        if value is not None
        else "This execution stage did not record these fields.",
        "source": repo.display_path(path),
    }


@app.get("/api/artifacts")
def artifacts(
    search: str | None = None,
    kind: str | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=500),
) -> dict[str, Any]:
    items = []
    for path in artifact_paths():
        relative = repo.display_path(path)
        if search and search.casefold() not in relative.casefold():
            continue
        file_kind = path.suffix.lstrip(".").lower()
        if kind and file_kind != kind.lower():
            continue
        items.append(
            ArtifactRecord(
                path=relative,
                kind=file_kind,
                status="present",
                modified_utc=repo.timestamp(path),
                size_bytes=path.stat().st_size,
                scientific_status="unverified; presence alone is not validation",
            )
        )
    return {
        "items": items[offset : offset + limit],
        "total": len(items),
        "offset": offset,
        "limit": limit,
        "freshness_basis": "filesystem modification time; generation time and scientific status are separate",
    }


@app.get("/api/artifacts/preview")
def artifact_preview(path: str = Query(min_length=1, max_length=400)) -> dict[str, Any]:
    allowed = {repo.display_path(item): item for item in artifact_paths()}
    candidate = allowed.get(path)
    if candidate is None:
        raise HTTPException(404, detail="Artifact is not in the read-only artifact index.")
    if candidate.suffix.lower() not in {".json", ".csv", ".md"}:
        raise HTTPException(
            415, detail="Preview is supported for JSON, CSV and Markdown artifacts only."
        )
    if candidate.stat().st_size > 1_000_000:
        raise HTTPException(413, detail="Artifact exceeds the 1 MB preview limit.")
    if candidate.suffix.lower() == ".json":
        content = repo.read_json(candidate)
        if content is None:
            raise HTTPException(422, detail="Artifact is not valid JSON.")
    elif candidate.suffix.lower() == ".csv":
        content, error = repo.csv_records(candidate)
        if error:
            raise HTTPException(422, detail=error)
    else:
        content = candidate.read_text(encoding="utf-8")
    return {
        "path": path,
        "modified_utc": repo.timestamp(candidate),
        "content": content,
        "preview_only": True,
    }


@app.get("/api/hypotheses/source")
def hypotheses_source() -> dict[str, Any]:
    path = repo.ROOT / "docs/research/hypotheses.md"
    return {
        "status": "available" if path.is_file() else "unavailable",
        "content": path.read_text(encoding="utf-8") if path.is_file() else None,
        "source": repo.display_path(path),
    }


# ---- Demo replay, E3-delta simulation results and confirmatory verdicts (read-only) ----------------
DEMO_POLICIES = ("b14", "b14_delta", "kai_cdc")


class DemoWindow(BaseModel):
    window_id: int
    t_s: float
    label: int = Field(ge=0, le=4)
    f_raw: int = Field(ge=0, le=4)
    held: int | None = Field(ge=0, le=4)
    sent: bool
    wire_bytes: int = Field(ge=0)
    latency_ms: float | None = None
    late: bool


def _demo_file(name: str) -> Path:
    path = repo.safe_path(repo.DATA_ROOT, Path("experiments") / "demo" / name)
    if path is None or not path.is_file():
        raise HTTPException(404, detail=f"Demo artifact experiments/demo/{name} is not available.")
    return path


@app.get("/api/demo/summary")
def demo_summary() -> dict[str, Any]:
    value = repo.read_json(_demo_file("summary.json"))
    if not isinstance(value, dict) or not isinstance(value.get("policies"), dict):
        raise HTTPException(422, detail="Demo summary is malformed.")
    return value


@app.get("/api/demo/stream/{policy}")
def demo_stream(policy: str) -> dict[str, Any]:
    if policy not in DEMO_POLICIES:
        raise HTTPException(
            404, detail=f"Unknown demo policy; expected one of {', '.join(DEMO_POLICIES)}."
        )
    windows = []
    for number, line in enumerate(
        _demo_file(f"{policy}.jsonl").read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            windows.append(DemoWindow.model_validate_json(line).model_dump())
        except ValueError as error:
            raise HTTPException(
                422, detail=f"{policy}.jsonl line {number} is invalid: {error.__class__.__name__}."
            ) from error
    return {"policy": policy, "n_windows": len(windows), "windows": windows}


@app.get("/api/delta-results")
def delta_results() -> dict[str, Any]:
    items = []
    for path in sorted(repo.DATA_ROOT.glob("transfer/*/experiments/e3_delta/summary.json")):
        value = repo.read_json(path)
        if isinstance(value, dict):
            items.append({"dataset": path.parents[2].name, "summary": value})
    return {
        "status": "exploratory",
        "note": "E3-delta (ADR 0033) was decided after the confirmatory results were seen; the pre-registered E3 zoo is unchanged.",
        "datasets": items,
    }


_VERDICT_COLUMNS = ("hypothesis", "threshold", "p", "holm_p", "nb_p", "verdict")


@app.get("/api/confirmatory/{dataset}")
def confirmatory(dataset: str) -> dict[str, Any]:
    return _confirmatory_payload(dataset)


def _confirmatory_payload(dataset: str) -> dict[str, Any]:
    if not re.fullmatch(r"[a-z0-9_]+", dataset):
        raise HTTPException(422, detail="Invalid dataset name.")
    path = repo.safe_path(repo.DATA_ROOT, Path("docs/research") / f"results-{dataset}.md")
    if path is None or not path.is_file():
        raise HTTPException(404, detail=f"No confirmatory report for {dataset}.")
    section = re.split(r"(?m)^## ", "\n" + path.read_text(encoding="utf-8"))
    body = next((s for s in section if s.startswith("Confirmatory family")), None)
    if body is None:
        raise HTTPException(404, detail="Report has no confirmatory family section.")
    rows = []
    for line in body.splitlines():
        cells = [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]
        if (
            line.startswith("|")
            and len(cells) == len(_VERDICT_COLUMNS)
            and not set(cells[0]) <= set("-: ")
        ):
            rows.append(dict(zip(_VERDICT_COLUMNS, cells, strict=True)))
    rows = [r for r in rows if r["hypothesis"] != "hypothesis"]
    if not rows:
        raise HTTPException(422, detail="Confirmatory table could not be read.")
    return {
        "dataset": dataset,
        "heading": body.splitlines()[0],
        "rows": rows,
        "source": f"docs/research/results-{dataset}.md",
    }


# ---- Night replay, before/after results and bandwidth what-if (exploratory, read-only) -------------
@app.get("/api/demo/night")
def demo_night() -> dict[str, Any]:
    """One held-out Sleep-EDF night written by scripts/demo_night.py (never SHHS)."""
    value = repo.read_json(_demo_file("night-sleepedf.json"))
    if not isinstance(value, dict) or not isinstance(value.get("label"), list):
        raise HTTPException(422, detail="Night replay file is malformed.")
    return value


@app.get("/api/context-results")
def context_results() -> dict[str, Any]:
    """docs/research/context-head.json, written by `scripts/context_report.py --json`."""
    path = repo.safe_path(repo.DATA_ROOT, "docs/research/context-head.json")
    value = repo.read_json(path) if path else None
    if path is None or not isinstance(value, dict) or not isinstance(value.get("datasets"), list):
        raise HTTPException(404, detail="docs/research/context-head.json is not available.")
    return value


WHATIF_EXPERIMENTS = ("e3", "e3_slow10")


def _e3_grid(dataset: str, experiment: str) -> Path | None:
    workspace = resolve_dataset_workspace(dataset, experiment)
    relative = Path("transfer") / workspace / "experiments" if workspace else Path("experiments")
    path = repo.safe_path(repo.DATA_ROOT, relative / experiment / "results.parquet")
    return path if path and path.is_file() else None


@app.get("/api/bandwidth-whatif")
def bandwidth_whatif(
    dataset: str = Query(default="sleepedf", pattern=r"^[a-z0-9_-]+$"),
    experiment: str = "e3",
    alpha: float = 0.05,
    deadline_ms: float = 250.0,
) -> dict[str, Any]:
    """Kai versus b14 at each stored link speed of an E3 grid (static link, 1 sensor, no load)."""
    if experiment not in WHATIF_EXPERIMENTS:
        raise HTTPException(
            404, detail=f"Unknown experiment; expected one of {', '.join(WHATIF_EXPERIMENTS)}."
        )
    path = _e3_grid(dataset, experiment)
    if path is None:
        raise HTTPException(404, detail=f"No stored {experiment} grid for {dataset}.")
    options = whatif.grid_options(path)
    if alpha not in options["alphas"] or deadline_ms not in options["deadlines_ms"]:
        raise HTTPException(
            422, detail=f"alpha and deadline_ms must be stored grid values: {options}."
        )
    body = whatif.per_bandwidth(path, alpha, deadline_ms)
    return {
        "dataset": dataset,
        "experiment": experiment,
        "alpha": alpha,
        "deadline_ms": deadline_ms,
        "grid": {"link": whatif.LINK, "n_sensors": whatif.N_SENSORS, "load": whatif.LOAD},
        "policies": {"kai": whatif.KAI, "baseline": whatif.BASELINE},
        "options": options,
        "source": repo.display_path(path),
        **body,
    }


# ---- Evaluator bench: committed evidence only (read-only) ---------------------------------------
def _artifact_path(relative: str) -> Path | None:
    path = repo.safe_path(repo.DATA_ROOT, relative)
    return path if path is not None and path.is_file() else None


def _artifact_json(relative: str) -> dict[str, Any] | None:
    path = _artifact_path(relative)
    value = repo.read_json(path) if path is not None else None
    return value if isinstance(value, dict) else None


def _artifact_text(relative: str) -> str | None:
    path = _artifact_path(relative)
    if path is None:
        return None
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None


def _bench_shhs_section() -> tuple[dict[str, Any] | None, str | None]:
    try:
        confirm = _confirmatory_payload("shhs")
    except (HTTPException, OSError, UnicodeError):
        return None, "Committed SHHS confirmatory table is not available."
    e5 = _artifact_json("transfer/shhs/experiments/e5/summary.json")
    if e5 is None:
        return None, "Committed SHHS E5 summary is not available."
    try:
        reduction = float(e5["H5/cost_reduction_vs_best_family"]) * 100.0
        ci_lo = float(e5["H5/ci_lo"]) * 100.0
        ci_hi = float(e5["H5/ci_hi"]) * 100.0
    except (KeyError, TypeError, ValueError):
        return None, "Committed SHHS E5 summary is malformed."
    rows = {row["hypothesis"]: row for row in confirm["rows"]}
    hypotheses = [
        {
            "hypothesis": row["hypothesis"],
            "verdict": row["verdict"],
            "p": row["p"],
            "holm_p": row["holm_p"],
        }
        for row in confirm["rows"]
    ]

    def hypothesis_metric(hypothesis: str, label: str, prefix: str) -> dict[str, str]:
        row = rows.get(hypothesis, {"p": "—", "holm_p": "—", "verdict": "not available"})
        return {
            "label": label,
            "value": row["verdict"],
            "detail": f"{prefix} · p={row['p']}, Holm p={row['holm_p']}",
        }

    metrics = [
        {
            "label": "Lower total cost vs best single family",
            "value": f"{reduction:.1f}%",
            "detail": f"95% CI {ci_lo:.1f}–{ci_hi:.1f}% · E5 over {e5.get('n_folds', '—')} folds",
        },
        hypothesis_metric("S-H2a", "Risk inside α + 1 pp", "S-H2a"),
        hypothesis_metric("S-H6", "Cheaper certified escalation at α = 0.02", "S-H6"),
        hypothesis_metric("S-H3′", "Cost on a slow edge (vs B4 and raw edge)", "S-H3′"),
    ]
    section = {
        "id": "shhs",
        "title": "Sleep staging — SHHS",
        "status": "confirmatory",
        "summary": f"On the pre-registered SHHS family, certified selection reduced total cost "
        f"by {reduction:.1f}% versus the best single family. Verdicts in the committed table: "
        + "; ".join(f"{row['hypothesis']} {row['verdict']}" for row in confirm["rows"])
        + ".",
        "metrics": metrics,
        "hypotheses": hypotheses,
        "caveats": [
            "Confirmatory only for the pre-registered SHHS family; the slow-edge cost "
            "hypothesis S-H3′ was not supported.",
            "S-H2a is a +1 pp non-inferiority check, not evidence that expected risk ≤ α.",
            "S-H6 uses a 50% margin and α = 0.02 was chosen after seeing other datasets; "
            "passing it does not show expected risk ≤ α.",
            "Exploratory device/load results do not change any pre-registered verdict.",
        ],
        "sources": [
            "docs/research/results-shhs.md",
            "transfer/shhs/experiments/e5/summary.json",
        ],
    }
    return section, None


def _bench_sleepedf_section() -> tuple[dict[str, Any] | None, str | None]:
    night = _artifact_json("experiments/demo/night-sleepedf.json")
    summary = _artifact_json("experiments/demo/summary.json")
    if night is None or summary is None:
        return None, "Committed Sleep-EDF night/demo files are not available."
    try:
        f_raw = float(night["night_macro_f1"]["f_raw"]) * 100.0
        two_sided = float(night["night_macro_f1"]["two_sided"]) * 100.0
        wire_bytes = int(night["wire_bytes_total"])
        summary_windows = int(summary["n_windows"])
        b14_total = int(summary["policies"]["b14"]["wire_bytes_total"])
        n_windows = int(night["n_windows"])
        if summary_windows <= 0:
            raise ValueError("demo summary has no windows")
        # b14 sends one 29-byte decision frame per window; normalize if a fixture covers a
        # shorter slice than the committed night.
        b14_wire_bytes = round(b14_total / summary_windows * n_windows)
    except (KeyError, TypeError, ValueError):
        return None, "Committed Sleep-EDF night/demo data is malformed."
    saved_pct = (1.0 - wire_bytes / b14_wire_bytes) * 100.0 if b14_wire_bytes else None
    saved_text = f" ({saved_pct:.1f}% less)" if saved_pct is not None else ""
    section = {
        "id": "sleepedf",
        "title": "Sleep staging — one Sleep-EDF night",
        "status": "exploratory",
        "summary": "One held-out Sleep-EDF night: the two-sided head raised night macro-F1 "
        "slightly in the stored replay, and the separate stored kai_cdc replay sent far fewer "
        "bytes than b14 sending one decision frame per window. Illustrative only.",
        "metrics": [
            {
                "label": "Night macro-F1 (two-sided vs raw)",
                "value": f"{two_sided:.1f}% vs {f_raw:.1f}%",
                "detail": f"One night, {n_windows:,} windows; exploratory stored replay",
            },
            {
                "label": "Wire data",
                "value": f"{wire_bytes:,} B",
                "detail": f"Stored kai_cdc replay vs {b14_wire_bytes:,} B for b14 sending one "
                f"decision frame per window{saved_text}",
            },
        ],
        "hypotheses": [],
        "caveats": [
            "One night only; the two-sided macro-F1 head and the kai_cdc byte trace are "
            "separate recorded artifacts and this exploratory slice does not certify a result.",
            "Sleep-EDF is not SHHS and does not change the SHHS confirmatory verdicts.",
        ],
        "sources": [
            "experiments/demo/night-sleepedf.json",
            "experiments/demo/summary.json",
        ],
    }
    return section, None


def _parse_faults(text: str) -> tuple[int, int, list[float]]:
    total = passed = 0
    times: list[float] = []
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 4 and cells[1] in {"PASS", "FAIL"}:
            total += 1
            if cells[1] == "PASS":
                passed += 1
                match = re.match(r"([0-9]+(?:\.[0-9]+)?)\s*s", cells[2])
                if match:
                    times.append(float(match.group(1)))
    return passed, total, times


def _parse_tls_latencies(text: str, column: int = 4) -> tuple[list[float], list[float]]:
    plain: list[float] = []
    tls: list[float] = []
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and cells[0].startswith(("plain run", "tls run")):
            try:
                value = float(cells[column])
            except ValueError:
                continue
            (plain if cells[0].startswith("plain") else tls).append(value)
    return plain, tls


def _bench_device_section() -> tuple[dict[str, Any] | None, str | None]:
    soak = _artifact_json("experiments/pi/2026-12-10/soak-both-ps-off/soak.json")
    faults = _artifact_text("experiments/pi/2026-12-10/fault-report.md")
    tls = _artifact_text("experiments/pi/2026-12-10/tls-overhead.md")
    e7 = _artifact_json("experiments/pi/2026-12-10/e7-both-ps-off/e7-pi.json")
    load = _artifact_json("experiments/load/2026-12-10/load.json")
    if soak is None or faults is None or tls is None or e7 is None or load is None:
        return None, "Committed Raspberry Pi/load evidence files are not available."
    metrics: list[dict[str, str]] = []
    try:
        health = soak["health"]
        run = soak["runs"][0]
        windows = int(run["windows"])
        delivered = int(run["delivered"])
        hours = float(health["hours"])
        p50 = float(run["latency_p50_ms"])
        p95 = float(run["latency_p95_ms"])
        misses = int(run["deadline_misses"])
        metrics.append(
            {
                "label": "Soak delivery",
                "value": f"{delivered}/{windows}",
                "detail": f"{hours:.2f} h with Wi-Fi power saving off · median {p50:.1f} ms · "
                f"p95 {p95:.1f} ms · {misses} late",
            }
        )
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    passed, total, fault_times = _parse_faults(faults)
    if total:
        resume = f"{min(fault_times):.1f}–{max(fault_times):.1f} s" if fault_times else "recorded"
        metrics.append(
            {
                "label": "Fault recovery",
                "value": f"{passed}/{total} pass",
                "detail": f"resumed in {resume} after {total} injected faults (cloud stop, "
                "Wi-Fi loss, reboot, late cloud)",
            }
        )
    plain, tls_p50 = _parse_tls_latencies(tls)
    plain95, tls_p95 = _parse_tls_latencies(tls, 5)
    if plain and tls_p50 and plain95 and tls_p95:
        metrics.append(
            {
                "label": "mTLS vs plain TCP",
                "value": f"p50 {min(tls_p50):.1f}–{max(tls_p50):.1f} ms TLS vs "
                f"{min(plain):.1f}–{max(plain):.1f} ms plain",
                "detail": f"p95 {min(tls_p95):.1f}–{max(tls_p95):.1f} ms TLS vs "
                f"{min(plain95):.1f}–{max(plain95):.1f} ms plain TCP across "
                f"{len(tls_p50)} small runs; no verdict",
            }
        )
    try:
        measured = e7["des_rtt_measured"]
        gap = float(measured["max_p50_rel_gap"])
        agreement = float(measured["min_selection_agreement"])
        metrics.append(
            {
                "label": "Simulator latency check",
                "value": "met" if gap <= 0.10 and agreement >= 0.85 else "not met",
                "detail": f"max relative p50 gap {gap:.3f} vs 0.10 exploratory rule; "
                f"selection agreement {agreement * 100.0:.0f}%",
            }
        )
    except (KeyError, TypeError, ValueError):
        pass
    try:
        row = next(row for row in load["rows"] if int(row["k"]) == 32)
        throughput = float(row["windows_per_s"])
        delivered_pct = float(row["delivered_pct"])
        cpu_pct = float(row["cloud_cpu_pct"])
        metrics.append(
            {
                "label": "Cloud load at K=32",
                "value": f"{throughput:,.0f} windows/s",
                "detail": f"K={int(row['k'])} simulated edges · {delivered_pct:.0f}% delivered · "
                f"{cpu_pct:.1f}% of one core",
            }
        )
    except (KeyError, StopIteration, TypeError, ValueError):
        pass
    if not metrics:
        return None, "Committed Raspberry Pi/load evidence could not be parsed."
    section = {
        "id": "device",
        "title": "Device, link and load — Raspberry Pi 4",
        "status": "exploratory",
        "summary": "Exploratory product-readiness runs on one Raspberry Pi and one home network. "
        "They are useful engineering signals, not confirmatory results.",
        "metrics": metrics,
        "hypotheses": [],
        "caveats": [
            "Exploratory, not pre-registered; one Pi and one home network; short runs.",
            "Power saving mattered: the 2.13 h soak with defaults on saw Wi-Fi disconnects and "
            "deadline misses; 0.71 h with power saving off delivered 500/500, which is not proof "
            "that drops are gone.",
            "The simulator-vs-Pi latency rule failed in all three runs (exploratory H7).",
        ],
        "sources": [
            "experiments/pi/2026-12-10/soak-both-ps-off/soak.json",
            "experiments/pi/2026-12-10/fault-report.md",
            "experiments/pi/2026-12-10/tls-overhead.md",
            "experiments/pi/2026-12-10/README.md",
            "experiments/pi/2026-12-10/e7-both-ps-off/e7-pi.json",
            "experiments/load/2026-12-10/load.json",
        ],
    }
    return section, None


@app.get("/api/bench/evidence")
def bench_evidence() -> dict[str, Any]:
    """Recorded, committed results for the evaluator bench; never re-runs anything."""
    builders = (
        ("shhs", _bench_shhs_section),
        ("sleepedf", _bench_sleepedf_section),
        ("device", _bench_device_section),
    )
    sections = []
    unavailable = []
    for section_id, builder in builders:
        section, reason = builder()
        if section is None:
            unavailable.append(
                {"id": section_id, "reason": reason or "Committed evidence is not available."}
            )
        else:
            sections.append(section)
    status = "unavailable" if not sections else "partial" if unavailable else "available"
    return {
        "status": status,
        "notice": "Recorded evidence only; nothing is re-run by this endpoint. Confirmatory and "
        "exploratory labels follow the source artifacts.",
        "sections": sections,
        "unavailable": unavailable,
    }


@app.get("/api/live")
def live_edge(window_s: float = Query(default=300.0, ge=10.0, le=3600.0)) -> dict[str, Any]:
    """Tail of the cloud telemetry JSONL (live, uncertified) plus optional device health."""
    return live.snapshot(window_s)
