"""Build an immutable calibration bundle from one trained fold (PRD §5.4). Lab plane."""

from __future__ import annotations

import datetime as dt
import json
import logging
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from kai.bench.calibrate import ALPHAS, calibrate, cascade_certificate
from kai.bench.evaluate import CDC_GRID, DELTA_HEARTBEAT_WINDOWS, scored_fold
from kai.certify import crc, delta
from kai.contracts.schemas import PARTITIONS, BundleManifest, EnergyModel, Prices, RepProfile
from kai.edge.bundle import bundle_id_of, sha256_file
from kai.edge.delta import DeltaModel
from kai.reps.registry import load_menu
from kai.select.base import Mission
from kai.select.cost import Overheads
from kai.tasks.pipeline import Table
from kai.tasks.train import ONNX_OPSET

ROOT = Path(__file__).resolve().parents[3]


def git_state(root: Path = ROOT) -> tuple[str, bool]:
    """(HEAD sha, dirty). A repository without commits reports ("uncommitted", True)."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        )

    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        return "uncommitted", True
    return head.stdout.strip(), bool(git("status", "--porcelain").stdout.strip())


def lock_hash(root: Path = ROOT) -> str:
    lock = root / "uv.lock"
    return sha256_file(lock) if lock.exists() else "no-lockfile"


@dataclass(frozen=True)
class BundleMeta:
    dataset_id: str
    split_id: str
    repeat: int
    fold: int
    seed: int
    sample_rate_hz: float

    @staticmethod
    def from_fold(fold_dir: Path, dataset_id: str, sample_rate_hz: float) -> BundleMeta:
        """Read split id, seed, repeat and fold from `<split_id>/s<seed>_r<repeat>f<fold>`."""
        seed, rest = fold_dir.name.split("_")
        repeat, fold = rest[1:].split("f")
        return BundleMeta(
            dataset_id, fold_dir.parent.name, int(repeat), int(fold), int(seed[1:]), sample_rate_hz
        )


def _write_delta(table: Table, alphas: tuple[float, ...], path: Path) -> None:
    """ADR 0033: persistence weights fitted on ptrain, τ̂ per α calibrated on calib (the same grid
    and heartbeat as the E3Δ simulation). Skipped, with a warning, if the fold cannot support it
    (no stream structure or one class): the exploratory policies need it, nothing else does."""
    try:
        o = delta.order(table.bearing_id, table.window_id)
        unit, part = table.bearing_id[o], table.partition[o]
        d = table.yhat[o, 0].astype(np.int64)
        first, k = delta.first_mask(unit), int(d.max()) + 1
        W, b = delta.persistence_weights(d, first, part == PARTITIONS.index("ptrain"), k)
        p = delta.table_from_weights(W, b, d, first, k)
        calib = part == PARTITIONS.index("calib")
        tau = {
            a: delta.cdc_calibrate(d, first, unit, p, calib, a, CDC_GRID, DELTA_HEARTBEAT_WINDOWS)[
                0
            ]
            for a in alphas
        }
        DeltaModel(k, W, b, DELTA_HEARTBEAT_WINDOWS, tau).dump(path)
    except ValueError as err:  # an empty or one-class fold; anything else is a bug
        logging.getLogger(__name__).warning("no delta.json in this bundle: %s", err)


def build_bundle(
    fold_dir: Path,
    out_root: Path,
    profiles: list[RepProfile],
    overheads: Overheads,
    meta: BundleMeta,
    prices: Prices,
    energy: EnergyModel,
    mission: Mission = "fidelity_first",
    cost_cal: np.ndarray | None = None,
    alphas: tuple[float, ...] = ALPHAS,
    delta: float = 0.1,
) -> Path:
    """Fit the predictor on ptrain, calibrate on calib, and freeze everything with hashes."""
    scored = scored_fold(fold_dir, seed=meta.seed)
    table = scored.table
    ghat_cal, d_cal = scored.part("calib")
    out_root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".building-", dir=out_root))  # concurrent builds never meet
    shutil.copytree(fold_dir / "menu", tmp / "menu")
    shutil.copytree(fold_dir / "heads", tmp / "heads")
    shutil.copy(fold_dir / "f_raw.onnx", tmp / "f_raw.onnx")
    scored.predictor.save(tmp / "predictor.npz")
    lambdas = calibrate(ghat_cal, d_cal, table.rep_ids, alphas, delta, cost_cal)
    (tmp / "lambda.json").write_text(lambdas.model_dump_json(indent=1))
    by_id = {p.rep_id: p for p in profiles}
    ordered = [by_id[r] for r in table.rep_ids]
    (tmp / "profiles.json").write_text(
        json.dumps(
            {
                "profiles": [p.model_dump() for p in ordered],
                "overheads": asdict(overheads),
                # the deployment preset travels with the bundle: the edge has no config system
                "prices": prices.model_dump(),
                "energy": energy.model_dump(),
                "mission": mission,
            },
            indent=1,
        )
    )
    pd.DataFrame([p.model_dump() for p in ordered]).to_parquet(
        tmp / "profiles.parquet", index=False
    )
    np.save(tmp / "calib_m.npy", crc.first_loss_threshold(ghat_cal, d_cal))
    d_ptrain = table.d[table.of("ptrain")]
    cascade = {a: cascade_certificate(ghat_cal, d_cal, d_ptrain, a) for a in alphas}
    (tmp / "cascade.json").write_text(  # ADR 0011; inf is written as null
        json.dumps(
            {
                str(a): {"prior": [None if np.isinf(v) else float(v) for v in p], "lam": lam}
                for a, (p, lam) in cascade.items()
            },
            indent=1,
        )
    )
    _write_delta(table, alphas, tmp / "delta.json")
    phi_cal = table.phi[table.of("calib")]
    np.save(tmp / "phi_ref.npy", phi_cal[:: max(1, len(phi_cal) // 2000)])

    reps = load_menu(tmp / "menu")
    files = {str(p.relative_to(tmp)): sha256_file(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
    sha, dirty = git_state()
    manifest = BundleManifest(
        bundle_id=bundle_id_of(files),
        created_utc=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        git_sha=sha,
        git_dirty=dirty,
        lock_hash=lock_hash(),
        dataset_id=meta.dataset_id,
        split_id=meta.split_id,
        repeat=meta.repeat,
        fold=meta.fold,
        seed=meta.seed,
        window_n=reps[0].window_n,
        sample_rate_hz=meta.sample_rate_hz,
        onnx_opset=ONNX_OPSET,
        rep_ids=list(table.rep_ids),
        contract_hashes={r.rep_id: r.contract_hash() for r in reps},
        files=files,
    )
    (tmp / "manifest.json").write_text(manifest.model_dump_json(indent=1))
    final = out_root / manifest.bundle_id
    if final.exists():  # same content → same id: bundles are immutable, nothing to do
        shutil.rmtree(tmp)
    else:
        tmp.rename(final)
    return final
