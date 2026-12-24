"""S11-10: on Auto, a first guess at the direction that the detector overrules is not kept.

The door (`baseline.characterisation_baseline`) guesses which way the events run before it
masks them. On events longer than its two narrowest detrend windows the guess can be wrong:
the mask then points away from the events, the baseline is pulled into them and every depth
reads a few percent shallow (289 pA for a 300 pA blockade), while the table's own direction is
right. The detectors now take the estimate once more in the direction they measure.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import nanoscope  # noqa: F401
from nanoscope.analysis import detect as detect_module
from nanoscope.analysis import detect_cusum as cusum_module
from nanoscope.analysis import ml_detect
from nanoscope.analysis.baseline import characterisation_baseline, measured_polarity
from nanoscope.analysis.characterize import recharacterize_span
from nanoscope.analysis.context import SimpleAnalysisContext
from nanoscope.analysis.detect import detect_events
from nanoscope.analysis.detect_cusum import detect_events_cusum
from nanoscope.analysis.detection_thresholds import detection_threshold_tracks
from nanoscope.analysis.ml_modules import MLDetect
from nanoscope.analysis.modules import DetectCusum, DetectSchmitt, detection_signal
from nanoscope.core.document import CalibratedChannel
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta

FS = 50_000.0
N = 250_000
DEPTH = 300.0
DETECTORS = [(detect_events, "detect.schmitt"), (detect_events_cusum, "detect.cusum")]


def _trace(dwell_ms: float, n_events: int = 7, seed: int = 3) -> np.ndarray:
    """5 s at 1000 pA, noise 8 pA, `n_events` blockades of 300 pA running DOWN."""
    rng = np.random.default_rng(seed)
    x = np.full(N, 1000.0) + rng.normal(0.0, 8.0, N)
    d = int(dwell_ms * 1e-3 * FS)
    for start in np.linspace(0.05 * N, 0.95 * N, n_events).astype(int):
        x[start:start + d] -= DEPTH
    return np.ascontiguousarray(x, dtype=np.float32)


#: The door guesses +1 on the first, -1 on its mirror image; both are the wrong way round.
LONG = {-1: _trace(40.0), +1: np.ascontiguousarray(-_trace(40.0))}


def _context(data: np.ndarray, params: dict) -> SimpleAnalysisContext:
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    channel = CalibratedChannel(info=info, data=data, units="pA", sample_rate_hz=FS, t0_s=0.0)
    meta = RecordingMeta(path=Path("synthetic.dat"), format_name="synthetic",
                         n_samples=int(data.size), sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, channels=(info,), t0_s=0.0)
    return SimpleAnalysisContext(channel=channel, meta=meta, params=params)


def _count_estimates(monkeypatch) -> list:
    """Every polarity the detectors hand the door, in order."""
    asked: list = []

    def door(*args, **kwargs):
        asked.append(kwargs.get("polarity"))
        return characterisation_baseline(*args, **kwargs)

    monkeypatch.setattr(detect_module, "characterisation_baseline", door)
    monkeypatch.setattr(cusum_module, "characterisation_baseline", door)
    return asked


@pytest.mark.parametrize("direction", [-1, +1])
@pytest.mark.parametrize("detector,_module_id", DETECTORS)
def test_auto_measures_long_events_as_the_override_does(detector, _module_id, direction,
                                                        monkeypatch):
    x = LONG[direction]
    assert measured_polarity(x, FS) == -direction, "the recording no longer fools the guess"
    given, given_prov = detector(x, FS, polarity=direction, min_dwell_s=1e-3)

    asked = _count_estimates(monkeypatch)
    df, prov = detector(x, FS, min_dwell_s=1e-3)

    pd.testing.assert_frame_equal(df, given, check_exact=True)
    assert asked == [None, direction]           # the guess, then ONE estimate the other way
    assert prov["polarity"] == prov["baseline_polarity"] == direction
    assert prov["polarity_source"] == "measured"
    assert prov["polarity_evidence"] == given_prov["polarity_evidence"]
    assert prov["baseline_median_pA"] == given_prov["baseline_median_pA"]
    assert len(df) == 7 and np.all(np.abs(df["depth_pA"].to_numpy() - DEPTH) < 2.0)
    said = prov["measurement_quality"]["messages"]
    assert not [m for m in said if "Baseline construction used polarity" in m]


@pytest.mark.parametrize("detector,_module_id", DETECTORS)
def test_a_row_rebuilt_from_its_record_is_the_detected_row(detector, _module_id):
    """A hand edit or a merge measures a row in the table's direction, and so did the table."""
    x = LONG[-1]
    df, prov = detector(x, FS, min_dwell_s=1e-3)
    row = df.iloc[3]
    again = recharacterize_span(x, FS, int(row.start_idx), int(row.end_idx), provenance=prov)
    assert again["baseline_pA"].iloc[0] == row.baseline_pA
    assert again["depth_pA"].iloc[0] == row.depth_pA


@pytest.mark.parametrize("detector,module_id", DETECTORS)
def test_the_threshold_lines_of_a_rebuilt_table_are_still_drawn(detector, module_id):
    """The rails are rebuilt from the record: with the side the estimate was masked on."""
    x = LONG[-1]
    df, prov = detector(x, FS, min_dwell_s=1e-3)
    assert detection_threshold_tracks(
        detection_signal(x, FS, prov), FS, prov, module_id=module_id).rails


@pytest.mark.parametrize("dwell_ms,n_events", [(2.0, 40), (12.0, 12)])
@pytest.mark.parametrize("detector,_module_id", DETECTORS)
def test_an_agreeing_guess_gives_the_table_it_gave_before(detector, _module_id, dwell_ms,
                                                          n_events, monkeypatch):
    x = _trace(dwell_ms, n_events)
    assert measured_polarity(x, FS) == -1
    asked = _count_estimates(monkeypatch)
    df, prov = detector(x, FS, min_dwell_s=1e-3)
    assert asked == [None]                      # no second estimate

    # The run as it was before: the door's estimate is used and the vote taken over it.
    for module in (detect_module, cusum_module):
        monkeypatch.setattr(module, "follow_measured_direction",
                            lambda result, *args, **kwargs: (result, None))
    before, before_prov = detector(x, FS, min_dwell_s=1e-3)
    pd.testing.assert_frame_equal(df, before, check_exact=True)
    skip = {"detected_at"}
    assert {k: v for k, v in prov.items() if k not in skip} == \
        {k: v for k, v in before_prov.items() if k not in skip}


def test_a_second_vote_the_other_way_never_asks_a_third_time(monkeypatch):
    votes = iter([-1, +1])

    def vote(cur, baseline, *, k):
        polarity = next(votes)
        return polarity, {"verdict": "measured", "polarity": polarity}

    monkeypatch.setattr(detect_module, "detect_polarity", vote)
    x = LONG[-1]
    guess = characterisation_baseline(x, FS)
    assert guess.polarity == +1
    asked = _count_estimates(monkeypatch)
    result, kept = detect_module.follow_measured_direction(
        guess, np.asarray(x, np.float64), x, FS, k=5.0, config=None)
    assert asked == [-1] and result.polarity == -1
    assert kept[0] == -1                        # the vote that chose the direction stands


@pytest.mark.parametrize("module_cls", [DetectSchmitt, DetectCusum])
def test_high_pass_rows_are_measured_on_the_rebuilt_estimate(module_cls):
    """With High-pass on, rows are measured without it: on the same Auto estimate."""
    params = {"hp_enabled": True, "hp_cutoff_hz": 5.0, "min_dwell_s": 1e-3}
    auto = module_cls().run(_context(LONG[-1], dict(params))).payload
    given = module_cls().run(_context(LONG[-1], {**params, "polarity": -1})).payload
    assert auto.provenance["polarity"] == auto.provenance["baseline_polarity"] == -1
    assert auto.provenance["baseline_median_pA"] == given.provenance["baseline_median_pA"]
    deep = auto.df[auto.df["depth_pA"] > 100.0]
    assert len(deep) >= 7 and abs(float(deep["depth_pA"].median()) - DEPTH) < 2.0


class _EventModel:
    """Stands for a trained network: fires where the normalised trace leaves the open pore."""

    def predict(self, arr, verbose=0):
        return np.clip(np.abs(np.asarray(arr, dtype=np.float32)), 0.0, 1.0).astype(np.float16)


def test_ml_rows_are_measured_on_the_rebuilt_estimate(monkeypatch):
    wrapper = ml_detect.KerasEventModel(
        model=_EventModel(), window=1024, path="<fake>", mtime=0.0,
        input_shape=(None, 1024, 1), output_shape=(None, 1024, 1))
    monkeypatch.setattr(ml_detect, "load_keras_model", lambda _path: wrapper)
    result = MLDetect().run(_context(
        LONG[-1], {"model_path": "/fake/model.keras", "enter": 0.5, "exit": 0.3})).payload
    assert result.provenance["polarity"] == result.provenance["baseline_polarity"] == -1
    assert len(result.df) == 7
    assert np.all(np.abs(result.df["depth_pA"].to_numpy() - DEPTH) < 2.0)
