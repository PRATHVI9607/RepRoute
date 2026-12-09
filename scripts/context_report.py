"""Exploratory: tabulate every stored context-head (scripts/context_head.py) and pretrained-ECG
(scripts/ecg_fm.py) run across datasets.

Label macro-F1 on test units, not agreement with f_raw; added after the results were seen, no test,
no certificate. Every dataset that has a `context_head.json` is listed, losses included.

    uv run --no-sync python scripts/context_report.py [--out docs/research/context-head.md] \
        [--json docs/research/context-head.json]

`--json` writes the same numbers as data for the frontend before/after page: per dataset f_raw,
every context variant and every stored encoder run (losses included), the best exploratory candidate
(picked after seeing the results, so a selection, not a certified method), and the speech w2v
f_raw (its e1 summary).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from kai.bench.config import ROOT

OUT = ROOT / "docs" / "research" / "context-head.md"
VARIANTS = {
    "f_raw": lambda r: r["f_raw_test_macro_f1"],
    "f_raw + offsets": lambda r: r["f_raw_offsets_test_macro_f1"],
    "causal": lambda r: r["causal"]["test_macro_f1"],
    "causal + offsets": lambda r: r["causal"]["test_macro_f1_offsets"],
    "two-sided": lambda r: r["two_sided"]["test_macro_f1"],
    "two-sided + offsets": lambda r: r["two_sided"]["test_macro_f1_offsets"],
}


def runs() -> dict[str, list[dict]]:
    """Dataset name -> per-fold rows; the root workdir is Paderborn."""
    paths = {"paderborn": ROOT / "experiments" / "context_head.json"}
    paths |= {
        p.parents[1].name: p for p in sorted(ROOT.glob("transfer/*/experiments/context_head.json"))
    }
    return {name: json.loads(p.read_text()) for name, p in paths.items() if p.exists()}


def cell(rows: list[dict], get) -> str:
    try:
        v = np.array([get(r) for r in rows], dtype=float)
    except KeyError:
        return "—"  # run predates this variant
    return f"{v.mean():.3f} ({v.min():.3f}–{v.max():.3f})"


def gain(rows: list[dict], get) -> str:
    """Per-fold change over f_raw: range and how many folds improved."""
    try:
        d = np.array([get(r) - r["f_raw_test_macro_f1"] for r in rows], dtype=float)
    except KeyError:
        return "—"
    return f"{d.min():+.3f} to {d.max():+.3f}, {int((d > 0).sum())}/{len(d)} up"


def fm_files() -> list[Path]:
    return sorted(ROOT.glob("transfer/*/experiments/ecg_fm*.json")) + sorted(
        ROOT.glob("transfer/*/experiments/eeg_fm*.json")
    )


def fm_table() -> list[str]:
    """Frozen/fine-tuned ECGFounder runs (scripts/ecg_fm.py), every stored file, losses included."""
    lines = [
        "## Pretrained ECG / EEG encoders (exploratory)",
        "",
        "ECGFounder 1-lead (MIT; pretrained on HEEDB 12-lead hospital ECGs, not these datasets). "
        "Variant a: frozen embeddings + logistic regression on train + ptrain (more data than "
        "f_raw's train), C by unit-grouped inner CV. Variant b: last block fine-tuned on train. "
        "`eeg_fm.json`: CBraMod (code MIT, weights Apache-2.0; pretrained on TUEG EEG) frozen "
        "embeddings + logistic regression on train (Sleep-EDF only); its context-head results "
        "are in the file.",
        "",
        "| dataset | file | variant | folds | f_raw | encoder | per-fold change | C chosen |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in fm_files():
        rows = json.loads(p.read_text())["folds"]
        variant = rows[0].get("variant", "a")
        default_fit = "train" if variant == "b" or p.name.startswith("eeg") else "train+ptrain"
        d = np.array([r["test_macro_f1"] - r["f_raw_test_macro_f1"] for r in rows])
        cs = sorted({f"{r['c']:g}" for r in rows if "c" in r}) or ["—"]
        lines.append(
            f"| {p.parents[1].name} | {p.name} | {variant}"
            f" ({rows[0].get('fit', default_fit)})"
            f" | {len(rows)} | "
            + cell(rows, lambda r: r["f_raw_test_macro_f1"])
            + " | "
            + cell(rows, lambda r: r["test_macro_f1"])
            + f" | {d.min():+.3f} to {d.max():+.3f}, {int((d > 0).sum())}/{len(d)} up | "
            + ", ".join(cs)
            + " |"
        )
    return lines


def stat(v: np.ndarray) -> dict[str, float]:
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def encoder_runs() -> list[dict]:
    out = []
    for p in fm_files():
        rows = json.loads(p.read_text())["folds"]
        f0 = np.array([r["f_raw_test_macro_f1"] for r in rows])
        f1 = np.array([r["test_macro_f1"] for r in rows])
        out.append(
            {
                "dataset": p.parents[1].name,
                "name": f"CBraMod frozen {p.stem.removeprefix('eeg_fm') or 'default'}"
                if p.name.startswith("eeg")
                else f"ECGFounder {p.stem.removeprefix('ecg_fm') or 'default'} "
                f"(variant {rows[0]['variant']})",
                "source": str(p.relative_to(ROOT)),
                "folds": len(rows),
                "f_raw": stat(f0),
                "macro_f1": stat(f1),
                "delta_mean": float((f1 - f0).mean()),
                "folds_up": int((f1 > f0).sum()),
            }
        )
    return out


def speech_w2v() -> dict | None:
    """Speech: original f_raw (wave) vs the w2v f_raw, both from the stored e1 summaries."""
    paths = {
        n: ROOT / "transfer" / n / "experiments" / "e1" / "summary.json"
        for n in ("speechcmd", "speechcmd_w2v")
    }
    if not all(p.exists() for p in paths.values()):
        return None
    f = {n: json.loads(p.read_text())["f_raw_macro_f1"] for n, p in paths.items()}
    return {
        "dataset": "speechcmd",
        "f_raw": f["speechcmd"],
        "macro_f1": f["speechcmd_w2v"],
        "delta": f["speechcmd_w2v"] - f["speechcmd"],
        "source": [str(p.relative_to(ROOT)) for p in paths.values()],
    }


def as_json(data: dict[str, list[dict]]) -> dict:
    encoders = encoder_runs()
    datasets = []
    for name, rows in data.items():
        base = np.array([r["f_raw_test_macro_f1"] for r in rows], dtype=float)
        cands = []
        for label, get in list(VARIANTS.items())[1:]:
            try:
                v = np.array([get(r) for r in rows], dtype=float)
            except KeyError:
                continue
            cands.append(
                {"name": label, "kind": "context head", **stat(v)}
                | {"delta_mean": float((v - base).mean()), "folds_up": int((v > base).sum())}
            )
        cands.extend(
            {"name": e["name"], "kind": "pretrained encoder", **e["macro_f1"]}
            | {"delta_mean": e["delta_mean"], "folds_up": e["folds_up"]}
            for e in encoders
            if e["dataset"] == name
        )
        best = max(cands, key=lambda c: c["mean"]) if cands else None
        datasets.append(
            {
                "dataset": name,
                "folds": len(rows),
                "f_raw": stat(base),
                "candidates": cands,
                "best": best,
            }
        )
    return {
        "status": "exploratory",
        "note": "Added after seeing results; best = highest mean over the candidates listed, a "
        "selection, not a certified method. Label macro-F1 on test units, per-fold mean.",
        "datasets": datasets,
        "speech_w2v": speech_w2v(),
    }


def main(
    out: Path = OUT,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="also write the data as JSON")
    ] = None,
) -> None:
    data = runs()
    if json_out is not None:
        json_out.write_text(json.dumps(as_json(data), indent=1) + "\n")
    head = "| dataset | folds | " + " | ".join(VARIANTS) + " |"
    lines = [
        "# Context head across datasets (exploratory)",
        "",
        "Generated by `scripts/context_report.py` from each workdir's "
        "`experiments/context_head.json`. Label macro-F1 on test units, mean over folds (per-fold "
        "min–max). Added after seeing results: no hypothesis test, no certificate, not agreement "
        "with f_raw. The causal head uses past windows only (live); the two-sided head also uses "
        "future windows (offline). K and the class offsets are chosen on `ptrain` only. Paderborn "
        "has 15 folds (3 repeats share test units).",
        "",
        head,
        "|" + "---|" * (len(VARIANTS) + 2),
    ]
    lines += [
        f"| {n} | {len(r)} | " + " | ".join(cell(r, g) for g in VARIANTS.values()) + " |"
        for n, r in data.items()
    ]
    lines += [
        "",
        "Per-fold change over f_raw:",
        "",
        "| dataset | " + " | ".join(list(VARIANTS)[1:]) + " |",
    ]
    lines += ["|" + "---|" * len(VARIANTS)]
    lines += [
        f"| {n} | " + " | ".join(gain(r, g) for g in list(VARIANTS.values())[1:]) + " |"
        for n, r in data.items()
    ]
    lines += ["", *fm_table()]
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    typer.run(main)
