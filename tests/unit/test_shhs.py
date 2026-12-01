"""SHHS loader on tiny synthetic EDF + NSRR XML, and the pure helpers of scripts/fetch_shhs.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from test_sleepedf import _edf

from kai.data import shhs

m = shhs.MARGIN_EPOCHS


def _xml(events: list[tuple[str, int, int, str]]) -> bytes:
    body = "".join(
        f"<ScoredEvent><EventType>{t}</EventType><EventConcept>{c}</EventConcept>"
        f"<Start>{s}</Start><Duration>{d}</Duration></ScoredEvent>"
        for c, s, d, t in events
    )
    return f"<PSGAnnotation><ScoredEvents>{body}</ScoredEvents></PSGAnnotation>".encode()


def _stages(spec: list[tuple[str, int]]) -> bytes:
    """[(concept, n_epochs)] laid end to end from 0 s."""
    out, t = [], 0
    for concept, n in spec:
        out.append((concept, t, 30 * n, "Stages|Stages"))
        t += 30 * n
    return _xml(out)


def _eeg(n_epochs: int, rng, label: str = "EEG", spr: int = 125) -> tuple[dict, np.ndarray]:
    n_rec = n_epochs * 30
    d = rng.integers(-100, 100, size=n_rec * spr).astype(np.int16)
    sig = {
        "label": label,
        "unit": "uV",
        "spr": spr,
        "pmin": -2048,
        "pmax": 2047,
        "dmin": -2048,
        "dmax": 2047,
        "data": d,
    }
    return sig, d


def _night(raw: Path, nsrrid: int, xml: bytes, rng, n_epochs=160, **kw) -> None:
    sig, _ = _eeg(n_epochs, rng, **kw)
    (raw / shhs.EDF_DIR).mkdir(parents=True, exist_ok=True)
    (raw / shhs.XML_DIR).mkdir(parents=True, exist_ok=True)
    edf = _edf([sig], n_epochs * 30, 1.0)
    (raw / shhs.EDF_DIR / f"shhs1-{nsrrid}.edf").write_bytes(edf)
    (raw / shhs.XML_DIR / f"shhs1-{nsrrid}-nsrr.xml").write_bytes(xml)


SPEC = [
    ("Wake|0", 70),
    ("Stage 2 sleep|2", 2),
    ("Stage 3 sleep|3", 1),
    ("Stage 4 sleep|4", 1),
    ("REM sleep|5", 1),
    ("Stage 1 sleep|1", 1),
    ("Movement|6", 1),
    ("Unscored|9", 1),
    ("Wake|0", 82),
]


def test_build_maps_stages_trims_margins_and_resamples(tmp_path, rng) -> None:
    _night(tmp_path, 1001, _stages(SPEC), rng)
    ws, report = shhs.build_windowset(tmp_path)
    assert ws.window_n == 3072 == shhs.EPOCH_N
    assert ws.sample_rate_hz == pytest.approx(102.4)
    assert ws.dataset_id == "shhs-v1"
    assert set(ws.bearing_id.tolist()) == {"S1001"}
    assert ws.x.dtype == np.int16
    # sleep is epochs 70..75; movement (76) and unscored (77) lie in the margin: dropped, counted
    assert len(ws) == (75 + m + 1) - (70 - m) - 2
    assert ws.label[m : m + 6].tolist() == [2, 2, 3, 3, 4, 1]  # stages 3 and 4 are both N3
    assert set(ws.label.tolist()) <= {0, 1, 2, 3, 4}
    assert report["n_subjects"] == 1
    assert report["dropped_epochs"]["unannotated"] == 2


def test_margins_are_30_minutes(tmp_path, rng) -> None:
    spec = [("Wake|0", 100), ("Stage 2 sleep|2", 3), ("Wake|0", 100)]
    _night(tmp_path, 7, _stages(spec), rng, n_epochs=210)
    ws, _ = shhs.build_windowset(tmp_path)
    assert len(ws) == 3 + 2 * m
    assert (ws.label[:m] == 0).all()


def test_resample_length(rng) -> None:
    from scipy.signal import resample_poly

    assert len(resample_poly(np.zeros(30 * 125), shhs.UP, shhs.DOWN)) == 3072


def test_missing_channel_and_wrong_rate_are_dropped_and_counted(tmp_path, rng) -> None:
    _night(tmp_path, 1, _stages(SPEC), rng)
    _night(tmp_path, 2, _stages(SPEC), rng, label="EEG(sec)")
    _night(tmp_path, 3, _stages(SPEC), rng, spr=250)
    _night(tmp_path, 4, b"<not xml", rng)
    (tmp_path / shhs.SELECTED).write_text(json.dumps({"release": "x", "nsrrid": [1, 2, 3, 4, 5]}))
    ws, report = shhs.build_windowset(tmp_path)
    assert set(ws.bearing_id.tolist()) == {"S1"}
    skipped = report["skipped_nights"]
    assert skipped["channel_missing"] == ["S2"]
    assert skipped["unreadable"] == ["S3", "S4"]
    assert skipped["missing"] == ["S5"]


def test_select_participants_is_the_registered_draw() -> None:
    ids = list(range(5000, 5000 + 1500))
    a = shhs.select_participants(reversed(ids))
    assert a == shhs.select_participants(ids, 1000)
    assert len(set(a)) == 1000
    ref = np.random.default_rng(0).choice(sorted(ids), 1000, replace=False)
    assert a == [int(i) for i in ref]


@pytest.mark.parametrize(
    "bad",
    [
        b"<a><b></a>",
        b"",
        _xml([]),  # no stage events at all
        _xml([("Wake|0", 0, 30, "Stages|Stages"), ("REM sleep|5", 0, 30, "Stages|Stages")]),
    ],
)
def test_bad_xml_raises_value_error(bad) -> None:
    with pytest.raises(ValueError, match=r"XML|Stages|twice"):
        shhs.stage_epochs(shhs.read_stage_events(bad))


def test_unknown_offgrid_and_non_numeric_events_rejected() -> None:
    with pytest.raises(ValueError, match="unknown"):
        shhs.stage_epochs([(0, 30, "Stage 9|9")])
    with pytest.raises(ValueError, match="grid"):
        shhs.stage_epochs([(10, 30, "Wake|0")])
    with pytest.raises(ValueError, match="Start/Duration"):
        shhs.read_stage_events(_xml([("Wake|0", 0, 30, "Stages|Stages")]).replace(b">0<", b">x<"))


def test_non_stage_events_are_ignored() -> None:
    xml = _xml([("Arousal|Arousal", 5, 3, "Arousals|Arousals"), ("Wake|0", 0, 30, "Stages|Stages")])
    assert shhs.read_stage_events(xml) == [(0.0, 30.0, "Wake|0")]


# ---- scripts/fetch_shhs.py, pure helpers, no network ----


def _fetch():
    path = Path(__file__).resolve().parents[2] / "scripts" / "fetch_shhs.py"
    spec = importlib.util.spec_from_file_location("fetch_shhs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fetch_urls_and_scrub() -> None:
    f = _fetch()
    assert f.file_url("a/b c.edf", "TOK") == (
        "https://sleepdata.org/datasets/shhs/files/a/TOK/m/nsrr-gem-v0-7-0/a/b%20c.edf"
    )
    u = f.listing_url("polysomnography/edfs/shhs1", "TOK")
    assert u.startswith(
        "https://sleepdata.org/api/v1/datasets/shhs/files.json?path=polysomnography"
    )
    assert u.endswith("auth_token=TOK")
    assert "TOK" not in f.scrub(f"failed {u}", "TOK")
    assert f.night_paths(12) == (
        "polysomnography/edfs/shhs1/shhs1-12.edf",
        "polysomnography/annotations-events-nsrr/shhs1/shhs1-12-nsrr.xml",
    )


def test_fetch_md5_skip_and_never_leaks_token(tmp_path) -> None:
    import hashlib

    f = _fetch()
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    md5 = hashlib.md5(b"abc").hexdigest()
    assert f.up_to_date(p, md5)
    assert not f.up_to_date(p, "0" * 32)
    assert not f.up_to_date(tmp_path / "none", md5)
    assert f.download("x.bin", md5, tmp_path, "TOK", None) == "skipped"  # no network touched


def test_subsample_is_deterministic_and_keeps_short_nights() -> None:
    a = shhs.subsample(500, 42)
    assert a.tolist() == shhs.subsample(500, 42).tolist()
    assert len(a) == shhs.EPOCHS_PER_NIGHT
    assert len(set(a.tolist())) == 300
    assert (np.diff(a) > 0).all()
    assert a.max() < 500
    ref = np.sort(np.random.default_rng([0, 42]).choice(500, 300, replace=False))
    assert a.tolist() == ref.tolist()
    assert a.tolist() != shhs.subsample(500, 43).tolist()
    assert shhs.subsample(299, 1).tolist() == list(range(299))


def test_window_count_is_sum_of_min_kept_300(tmp_path, rng) -> None:
    long_ = [("Wake|0", 100), ("Stage 2 sleep|2", 200), ("Wake|0", 100)]  # kept 320 > 300
    _night(tmp_path, 1, _stages(long_), rng, n_epochs=400)
    _night(tmp_path, 2, _stages(SPEC), rng)  # kept 124 < 300
    ws, report = shhs.build_windowset(tmp_path)
    pn = report["per_night"]
    assert pn["S1"] == {"n_kept": 320, "n_used": 300}
    assert pn["S2"] == {"n_kept": 124, "n_used": 124}
    assert len(ws) == sum(min(v["n_kept"], 300) for v in pn.values()) == 424
