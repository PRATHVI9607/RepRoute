"""`kai` command line: train folds, run experiments, build bundles, run the edge and the cloud."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

if TYPE_CHECKING:
    from kai.contracts.windows import WindowSet

app = typer.Typer(no_args_is_help=True, add_completion=False)
Overrides = Annotated[list[str] | None, typer.Argument(help="Hydra overrides, e.g. scenario=mini")]


def _windows_fingerprint(ws: WindowSet) -> str:
    """Cheap identity of a WindowSet: shape, ids, labels and a strided sample of x."""
    import hashlib

    h = hashlib.sha256(repr(ws.x.shape).encode())
    for a in (ws.window_id, ws.label, ws.x[:: max(1, len(ws.x) // 4096)]):
        h.update(a.tobytes())
    return h.hexdigest()


@app.command()
def folds(
    repeats: int = 1,
    folds: int = 5,
    level: str = "L1",
    seed: int = 0,
    epochs_raw: int = 30,
    epochs_latent: int = 15,
    f_raw: Annotated[
        str, typer.Option(help="env | kin | spec | wave; default: the dataset's")
    ] = "",
    f_raw_candidates: Annotated[
        str, typer.Option(help="comma list, first = incumbent; default: the dataset's")
    ] = "",
    f_raw_rule: Annotated[
        str, typer.Option(help="ptrain_bootstrap | ptrain_best; default: the dataset's")
    ] = "",
    head_trials: int = 10,
    bottleneck: Annotated[
        str, typer.Option(help="R6 encoder: generic | teacher_front; default: the dataset's")
    ] = "",
    bottleneck_dim: int = 16,
    extra_wavelets: Annotated[
        bool, typer.Option(help="add the r2c/r2d mid-size wavelets (ADR 0016, exploratory)")
    ] = False,
    logmel: Annotated[
        bool, typer.Option(help="add the r10a/r10b log-mel grids (ADR 0018, exploratory)")
    ] = False,
    device: str = "auto",
    force: bool = False,
    stale: Annotated[
        bool, typer.Option(help="retrain only folds of another recipe or windows; keep the rest")
    ] = False,
    overrides: Overrides = None,
) -> None:
    """Train models and build the Disagreement Table for leave-bearings-out folds."""
    from kai.bench.config import load_config, work
    from kai.contracts.windows import WindowSet
    from kai.data.splits import find_manifest, load_manifest
    from kai.tasks.pipeline import FoldConfig, run_fold

    cfg = load_config(overrides)
    ws = WindowSet.load(work() / cfg.dataset.windows)
    manifest_path = find_manifest(
        work() / cfg.dataset.splits_dir, f"{ws.dataset_id}_{level}_*.json"
    )
    manifest = load_manifest(manifest_path)
    fingerprint = _windows_fingerprint(ws)
    candidates = tuple(c for c in f_raw_candidates.split(",") if c) or tuple(
        getattr(cfg.dataset, "f_raw_candidates", ())
    )
    fold_cfg = FoldConfig(
        f_raw or (candidates[0] if candidates else cfg.dataset.f_raw),
        epochs_raw,
        epochs_latent,
        f_raw_candidates=candidates,
        f_raw_rule=(f_raw_rule or getattr(cfg.dataset, "f_raw_rule", "")) if candidates else "",
        head_trials=head_trials,
        bottleneck=bottleneck or cfg.dataset.bottleneck,
        bottleneck_dim=bottleneck_dim,
        extra_wavelets=extra_wavelets,
        logmel=logmel,
        seed=seed,
        device=device,
    )
    for fold in manifest.folds:
        if fold.repeat >= repeats or fold.fold >= folds:
            continue
        out = (
            work()
            / cfg.dataset.folds_dir
            / manifest.split_id
            / f"s{seed}_r{fold.repeat}f{fold.fold}"
        )
        if (out / "metrics.json").exists() and not force:
            stored = out / "fold_config.json"
            stamp = out / "windows.json"
            problem = ""
            if not stored.exists() or json.loads(stored.read_text()) != fold_cfg.recipe():
                problem = "was trained with another recipe (or an unrecorded one)"
            elif not stamp.exists():  # trust on first use
                stamp.write_text(json.dumps({"fingerprint": fingerprint}))
            elif json.loads(stamp.read_text()).get("fingerprint") != fingerprint:
                problem = "was trained on other windows (the dataset file was rebuilt)"
            if problem and not stale:
                raise typer.BadParameter(f"{out} {problem}; rerun with --force or --stale")
            if not problem:
                typer.echo(f"skip {out.name} (done, same recipe)")
                continue
        t0 = time.perf_counter()
        _, metrics = run_fold(ws, fold, fold_cfg, out, work() / "data/interim/cache")
        (out / "windows.json").write_text(json.dumps({"fingerprint": fingerprint}))
        f1 = {k.split("/")[1]: round(v, 3) for k, v in metrics.items() if k.startswith("macro_f1/")}
        dis = {
            k.split("/")[2]: round(v, 3)
            for k, v in metrics.items()
            if k.startswith("disagreement/test/")
        }
        typer.echo(
            f"{out.name} {time.perf_counter() - t0:.0f}s\n  macro_f1 {json.dumps(f1)}"
            f"\n  disagree {json.dumps(dis)}"
        )


@app.command()
def synth(seed: int = 0, bearings_per_class: int = 10, windows_per_condition: int = 8) -> None:
    """Write the synthetic fixture dataset and its split manifests (smoke tests, CI mini-paper)."""
    import numpy as np

    from kai.bench.config import work
    from kai.data.splits import make_l1_splits, make_l2_splits, save_manifest
    from kai.data.synthetic import CONDITIONS, make_synthetic

    rng = np.random.default_rng(seed)
    ws = make_synthetic(rng, bearings_per_class, windows_per_condition)
    ws.save(work() / "data/processed/synthetic.npz")
    l1 = make_l1_splits(ws.bearing_labels(), ws.dataset_id, seed, n_folds=3, n_repeats=2)
    for manifest in (l1, make_l2_splits(l1, list(CONDITIONS))):
        typer.echo(save_manifest(manifest, work() / "data/splits"))


@app.command()
def exp(name: str, overrides: Overrides = None) -> None:
    """Run one experiment (e1 … e8, e10) and print its summary."""
    from kai.bench import experiments
    from kai.bench.config import load_config

    table = {fn.__name__.split("_")[0]: fn for fn in experiments.EXPERIMENTS}
    if name not in table:
        raise typer.BadParameter(f"unknown experiment {name!r}; choose from {sorted(table)}")
    summary = table[name](load_config(overrides))
    typer.echo(json.dumps(summary, indent=1, default=float))


@app.command()
def bundle(fold: Path, overrides: Overrides = None) -> None:
    """Freeze one trained fold into an immutable calibration bundle for the chosen price preset."""
    from kai.bench.bundle import BundleMeta, build_bundle
    from kai.bench.config import energy_of, load_config, prices_of, work
    from kai.bench.experiments import load_profiles
    from kai.contracts.windows import WindowSet

    cfg = load_config(overrides)
    ws = WindowSet.load(work() / cfg.dataset.windows)
    meta = BundleMeta.from_fold(fold, ws.dataset_id, ws.sample_rate_hz)
    profiles, overheads = load_profiles()
    out = work() / "artifacts" / "bundles"
    path = build_bundle(
        fold, out, profiles, overheads, meta, prices_of(cfg), energy_of(cfg), cfg.profile.mission
    )
    typer.echo(path)


@app.command()
def replay(fold: Path, out: Path, n: int = 2000, overrides: Overrides = None) -> None:
    """Export the test windows of a fold as a replay file for `kai edge` (Docker, Raspberry Pi)."""
    import numpy as np

    from kai.bench.config import load_config, work
    from kai.contracts.windows import WindowSet
    from kai.tasks.pipeline import Table

    ws = WindowSet.load(work() / load_config(overrides).dataset.windows)
    test = np.flatnonzero(Table.load(fold / "table.npz").of("test"))[:n]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, x=ws.x[test], window_id=ws.window_id[test])
    typer.echo(f"{len(test)} windows → {out}")


@app.command()
def cloud(
    bundle_dir: Path,
    host: str = "0.0.0.0",
    port: int = 7400,
    tls_dir: Path | None = None,
    telemetry_out: Path | None = None,
    allow_plain: bool = False,
    echo: bool = False,
) -> None:
    """Run the cloud server for one bundle (mutual TLS when --tls-dir is given; --echo prints
    one line per window)."""
    from kai.cloud.server import serve
    from kai.link.tls import load_dir, server_context

    ctx = server_context(*load_dir(tls_dir, "cloud")) if tls_dir else None
    asyncio.run(serve(bundle_dir, host, port, telemetry_out, ctx, allow_plain, echo))


@app.command()
def edge(
    bundle_dir: Path,
    windows: Path,
    host: str = "127.0.0.1",
    port: int = 7400,
    tls_dir: Path | None = None,
    n: int = 500,
    alpha: float = 0.05,
    deadline_ms: float = 250.0,
    selector: str = "s1_greedy_safe",
    p_audit: float = 0.0,
    shape_bps: float | None = None,
    telemetry: Path = Path("experiments/edge_telemetry.msgpack"),
    record_decision_trace: bool = False,
    trace_run_id: str | None = None,
    trace_dataset_id: str | None = None,
    trace_experiment_id: str | None = None,
    trace_fold: int | None = None,
    trace_repeat: int | None = None,
    trace_git_sha: str | None = None,
    trace_config_hash: str | None = None,
) -> None:
    """Replay windows through the edge runtime against a running cloud.

    Needs only the edge install (numpy + onnxruntime): prices, energy model and mission come from
    the bundle, so there is no torch and no config system on the device.
    """
    import numpy as np

    from kai.bench.config import work
    from kai.contracts.decision_trace import TraceProvenance
    from kai.edge.bundle import load_bundle
    from kai.edge.runtime import EdgeConfig, run_edge
    from kai.link.tls import client_context, load_dir

    with np.load(windows) as z:
        x, ids = z["x"][:n], z["window_id"][:n]
    b = load_bundle(bundle_dir)
    period = 1000.0 * b.manifest.window_n / b.manifest.sample_rate_hz
    edge_cfg = EdgeConfig(
        alpha=alpha, selector=selector, mission=b.mission, deadline_ms=deadline_ms,
        period_ms=period, p_audit=p_audit, shape_bps=shape_bps,
    )  # fmt: skip
    trace_path = None
    trace_provenance = None
    if record_decision_trace:
        if not trace_run_id:
            raise typer.BadParameter("--trace-run-id is required with --record-decision-trace")
        trace_path = work() / "decision-traces" / f"{trace_run_id}.jsonl"
        trace_provenance = TraceProvenance(
            run_id=trace_run_id,
            dataset_id=trace_dataset_id,
            experiment_id=trace_experiment_id,
            fold=trace_fold,
            repeat=trace_repeat,
            seed=edge_cfg.seed,
            git_sha=trace_git_sha,
            config_hash=trace_config_hash,
            bundle_id=b.manifest.bundle_id,
        )
    ctx = client_context(*load_dir(tls_dir, "device")) if tls_dir else None
    records = asyncio.run(
        run_edge(
            b,
            edge_cfg,
            b.prices,
            b.energy,
            x,
            ids,
            host,
            port,
            telemetry,
            decision_trace=trace_path,
            trace_provenance=trace_provenance,
            retain_records=not record_decision_trace,
            ssl_context=ctx,
        )
    )
    if record_decision_trace:
        typer.echo(f"{len(ids)} windows processed in trace-only mode; JSONL trace → {trace_path}")
        return
    done = [r for r in records if "latency_ms" in r]
    typer.echo(f"{len(records)} windows, {len(done)} delivered, telemetry → {telemetry}")


if __name__ == "__main__":
    app()
