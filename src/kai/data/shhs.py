"""SHHS visit 1 (NSRR) sleep staging: EDF + NSRR XML → WindowSet (pre-registration of 2026-11-10).

Sleep Heart Health Study, `shhs1`; channel `EEG` (C4-A1, 125 Hz) is resampled by 512/625 to
102.4 Hz (3072 samples per 30-s epoch, as Sleep-EDF / HMC). The whole night is resampled first and
then cut on the 30-s grid. Stages come from `<ScoredEvent>` elements of the NSRR XML (parsed with
`xml.etree`, never evaluated): Wake→W, stages 1/2→N1/N2, stages 3+4→N3, REM; movement and
unscored epochs are dropped. 30 min of wake is kept on each side of the sleep period. The unit
("bearing") is `S{nsrrid}`. A night whose channel is missing, not 125 Hz or unreadable is dropped
and counted, never replaced. EDF headers and XML are untrusted data. int16 at ±250 µV full scale.

At most 300 epochs per night are used (fixed per-night draw, see `subsample`).

Layout under `raw_dir`: `polysomnography/edfs/shhs1/shhs1-<id>.edf`,
`polysomnography/annotations-events-nsrr/shhs1/shhs1-<id>-nsrr.xml` and optionally
`selected.json` (`{"release": ..., "nsrrid": [...]}`, written by `scripts/fetch_shhs.py`).
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.signal import resample_poly

from kai.contracts.windows import WindowSet
from kai.data.hmc import LABELS
from kai.data.pu import quantise
from kai.data.sleepedf import EPOCH_S, MARGIN_EPOCHS, read_header, read_signal

SOURCE_RATE_HZ = 125.0
UP, DOWN = 512, 625
SAMPLE_RATE_HZ = SOURCE_RATE_HZ * UP / DOWN  # 102.4
EPOCH_N = int(EPOCH_S * SAMPLE_RATE_HZ)  # 3072
DATASET_ID = "shhs-v1"
CHANNEL = "EEG"
CONDITION = "night"
FULL_SCALE_UV = 250.0
N_SELECTED = 1000
EPOCHS_PER_NIGHT = 300
EDF_DIR = "polysomnography/edfs/shhs1"
XML_DIR = "polysomnography/annotations-events-nsrr/shhs1"
SELECTED = "selected.json"
STAGES = {
    "Wake|0": 0,
    "Stage 1 sleep|1": 1,
    "Stage 2 sleep|2": 2,
    "Stage 3 sleep|3": 3,
    "Stage 4 sleep|4": 3,  # N3 = stages 3 + 4
    "REM sleep|5": 4,
}
DROPPED_STAGES = ("Movement|6", "Unscored|9")
_EDF = re.compile(r"shhs1-(\d+)\.edf")


def select_participants(nsrrids: Iterable[int], n: int = N_SELECTED) -> list[int]:
    """Pre-registered draw: `default_rng(0).choice(sorted(ids), n, replace=False)`."""
    ids = sorted(nsrrids)
    return [int(i) for i in np.random.default_rng(0).choice(ids, n, replace=False)]


def read_stage_events(xml: bytes) -> list[tuple[float, float, str]]:
    """(start_s, duration_s, concept) of every `Stages|Stages` event. Raises ValueError."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as e:
        raise ValueError(f"malformed XML: {e}") from e
    out: list[tuple[float, float, str]] = []
    for ev in root.iter("ScoredEvent"):
        if (ev.findtext("EventType") or "").strip() != "Stages|Stages":
            continue
        concept = (ev.findtext("EventConcept") or "").strip()
        try:
            start, dur = float(ev.findtext("Start") or ""), float(ev.findtext("Duration") or "")
        except ValueError as e:
            raise ValueError(f"bad Start/Duration for {concept!r}") from e
        if not (np.isfinite(start) and np.isfinite(dur)):
            raise ValueError(f"non-finite Start/Duration for {concept!r}")
        out.append((start, dur, concept))
    if not out:
        raise ValueError("no Stages|Stages event")
    return out


def stage_epochs(events: Iterable[tuple[float, float, str]]) -> dict[int, int]:
    """30-s epoch index (from the recording start) → stage label; movement/unscored are absent.
    Raises ValueError on an unknown concept, an off-grid event or an epoch scored twice."""
    epochs: dict[int, int] = {}
    for start_s, dur_s, concept in events:
        if concept not in STAGES and concept not in DROPPED_STAGES:
            raise ValueError(f"unknown stage {concept!r}")
        if start_s % EPOCH_S or dur_s % EPOCH_S or start_s < 0 or dur_s < 0:
            raise ValueError(f"{concept} at {start_s} s for {dur_s} s is off the 30-s grid")
        if concept in DROPPED_STAGES:
            continue
        first = int(start_s) // EPOCH_S
        for k in range(first, first + int(dur_s) // EPOCH_S):
            if epochs.setdefault(k, STAGES[concept]) != STAGES[concept]:
                raise ValueError(f"epoch {k} scored twice")
    return epochs


def subsample(n_kept: int, nsrrid: int) -> npt.NDArray[np.int64]:
    """Sorted indices of the epochs used: all if n_kept <= EPOCHS_PER_NIGHT, else a fixed draw."""
    if n_kept <= EPOCHS_PER_NIGHT:
        return np.arange(n_kept, dtype=np.int64)
    rng = np.random.default_rng([0, int(nsrrid)])
    return np.sort(rng.choice(n_kept, EPOCHS_PER_NIGHT, replace=False)).astype(np.int64)


def night_epochs(
    edf: bytes, xml: bytes, nsrrid: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], Counter[str]]:
    """Used epochs of one night (≤ EPOCHS_PER_NIGHT): [n, 3072] µV at 102.4 Hz, labels, counts.
    Dropped counts include `n_kept` and `n_used` (before / after the subsample).
    Raises KeyError if the channel is absent, ValueError on anything else unexpected."""
    h = read_header(edf)
    if CHANNEL not in h.labels:
        raise KeyError(CHANNEL)
    i = h.labels.index(CHANNEL)
    if h.units[i] != "uV" or h.samples_per_record[i] != h.record_s * SOURCE_RATE_HZ:
        raise ValueError(f"{CHANNEL}: {h.units[i]}, {h.samples_per_record[i]}/{h.record_s} s")
    epochs = stage_epochs(read_stage_events(xml))
    sleep = [k for k, v in epochs.items() if v > 0]
    if not sleep:
        raise ValueError("no sleep epoch")
    x = resample_poly(read_signal(edf, h, CHANNEL), UP, DOWN)
    n_signal = len(x) // EPOCH_N
    dropped: Counter[str] = Counter()
    kept: list[int] = []
    for k in range(max(0, min(sleep) - MARGIN_EPOCHS), max(sleep) + MARGIN_EPOCHS + 1):
        if k not in epochs:
            dropped["unannotated"] += 1  # movement, unscored or never scored
        elif k >= n_signal:
            dropped["beyond_signal"] += 1
        else:
            kept.append(k)
    use = np.asarray(kept, dtype=np.int64)[subsample(len(kept), nsrrid)]
    windows = x[: n_signal * EPOCH_N].reshape(n_signal, EPOCH_N)[use]
    counts = Counter({**dropped, "n_kept": len(kept), "n_used": len(use)})
    return windows, np.asarray([epochs[int(k)] for k in use], dtype=np.int64), counts


def _participants(raw_dir: Path) -> list[int]:
    sel = raw_dir / SELECTED
    if sel.exists():
        return sorted(int(i) for i in json.loads(sel.read_text())["nsrrid"])
    found = (_EDF.fullmatch(p.name) for p in (raw_dir / EDF_DIR).glob("shhs1-*.edf"))
    return sorted(int(m[1]) for m in found if m)


def build_windowset(
    raw_dir: Path, full_scale_uv: float = FULL_SCALE_UV
) -> tuple[WindowSet, dict[str, object]]:
    """Every selected participant (or every EDF found) under `raw_dir`."""
    ids = _participants(raw_dir)
    xs, bids, labels = [], [], []
    dropped: Counter[str] = Counter()
    skipped: dict[str, list[str]] = {k: [] for k in ("missing", "channel_missing", "unreadable")}
    per_night: dict[str, dict[str, int]] = {}
    clipped = 0
    for nsrrid in ids:
        unit = f"S{nsrrid}"
        edf_p = raw_dir / EDF_DIR / f"shhs1-{nsrrid}.edf"
        xml_p = raw_dir / XML_DIR / f"shhs1-{nsrrid}-nsrr.xml"
        if not (edf_p.exists() and xml_p.exists()):
            skipped["missing"].append(unit)
            continue
        try:
            epochs, y, d = night_epochs(edf_p.read_bytes(), xml_p.read_bytes(), nsrrid)
        except KeyError:
            skipped["channel_missing"].append(unit)
            continue
        except (ValueError, UnicodeDecodeError):  # malformed file or not 125 Hz: counted
            skipped["unreadable"].append(unit)
            continue
        q, c = quantise(epochs, full_scale_uv)
        clipped += c
        per_night[unit] = {"n_kept": d.pop("n_kept"), "n_used": d.pop("n_used")}
        dropped += d
        xs.append(q)
        bids += [unit] * len(q)
        labels.append(y)
    if not xs:
        raise ValueError(f"no readable night under {raw_dir}: {skipped}")
    x = np.concatenate(xs)
    y = np.concatenate(labels)
    ws = WindowSet(
        x=x,
        window_id=np.arange(len(x), dtype=np.int64),
        bearing_id=np.asarray(bids),
        condition=np.full(len(x), CONDITION),
        label=y,
        sample_rate_hz=SAMPLE_RATE_HZ,
        dataset_id=DATASET_ID,
    )
    report: dict[str, object] = {
        "n_windows": len(x),
        "n_subjects": len(set(bids)),
        "n_selected": len(ids),
        "windows_per_class": {c: int((y == k).sum()) for c, k in LABELS.items()},
        "epochs_per_night_max": EPOCHS_PER_NIGHT,
        "per_night": per_night,
        "dropped_epochs": dict(dropped),
        "skipped_nights": skipped,
        "clipped_samples": clipped,
        "clipped_fraction": clipped / x.size,
        "window_n": int(x.shape[1]),
        "channel": CHANNEL,
        "full_scale_uv": full_scale_uv,
        "sample_rate_hz": SAMPLE_RATE_HZ,
    }
    return ws, report
