"""Direction: Auto on a recording digitised more coarsely than its noise.

More than half the samples can then sit on one value. The direction vote measures nothing on some
of its windows and can answer +1 for downward blockades, which put the baseline on the blockade
level and listed the open-pore stretches as events (S11-11). Refusing every such recording cured
that and lost the ones Auto had right. Taking the commonest value for the open pore turned others
upside down: a pore clogged most of the time has the clog there. So a run whose baseline leaves
that value now asks for the direction, and any other is measured. Synthetic data only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nanoscope.analysis import manual_events as me, ml_detect
from nanoscope.analysis.baseline import (
    DEFAULT_BASELINE, BaselineConfig, characterisation_baseline, measured_polarity)
from nanoscope.analysis.context import SimpleAnalysisContext
from nanoscope.analysis.detect import (
    DIRECTION_UNCLEAR, detect_events, leaves_the_commonest_value)
from nanoscope.analysis.detect_cusum import detect_events_cusum
from nanoscope.analysis.ml_modules import MLDetect
from nanoscope.core.document import CalibratedChannel
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta

FS = 50_000.0
DETECTORS = [detect_events, detect_events_cusum]


def _trace(sign, noise, level, *, seed=7, fs=FS, depth=30.0, length=100, count=40, n=200_000):
    """Events of ``depth`` on an open pore at ``level``, digitised to whole units."""
    rng = np.random.default_rng(seed)
    x = level + rng.normal(0.0, noise, n)
    starts = np.linspace(0.05, n / fs - 0.1, count)
    spans = [(int(s * fs), int(s * fs) + length) for s in starts]
    for start, stop in spans:
        x[start:stop] += sign * depth
    x = np.round(x).astype(np.float32)
    assert 2 * np.count_nonzero(x == np.median(x)) > x.size, "the trace this file is about"
    return x, spans


def _clogged(clog_s=0.4, share=0.8, noise=0.45, seed=3):
    """An open pore at -1000 with blockades of 30 towards zero, clogged at -600 for most of the
    recording: the commonest value is the clog."""
    rng = np.random.default_rng(seed)
    n, period = int(10.0 * FS), clog_s / share
    x = -999.8 + rng.normal(0.0, noise, n)
    shut = np.zeros(n, dtype=bool)
    for start in np.arange(period - clog_s, 10.0, period):
        shut[int(start * FS):int((start + clog_s) * FS)] = True
    x[shut] += 400.0
    spans = []
    for start in range(int(0.02 * FS), n - 1000, int(0.04 * FS)):
        if not shut[max(0, start - 500):start + 600].any():
            x[start:start + 100] += 30.0
            spans.append((start, start + 100))
    x = np.round(x).astype(np.float32)
    assert np.median(x) == -600.0
    return x, spans


def _accepted(frame):
    return frame[frame["accepted"]]


#: (seed, noise, level, samples per event, events) whose first direction guess is +1 for
#: DOWNWARD blockades: the released build listed the stretches between them.
MISJUDGED = [(1, 0.45, 1000.2, 100, 40), (1, 0.5, 1000.3, 250, 60), (2, 0.5, 1000.3, 100, 40)]


@pytest.mark.parametrize("detect", DETECTORS)
@pytest.mark.parametrize("sign, noise", [(-1, 0.5), (1, 0.55)])
def test_auto_measures_what_the_direction_given_does(detect, sign, noise):
    x, spans = _trace(sign, noise, 1000.4)
    auto, info = detect(x, FS)
    given, _ = detect(x, FS, polarity=sign)
    assert info["polarity"] == info["baseline_polarity"] == sign
    rows = _accepted(auto)
    assert abs(len(rows) - len(spans)) <= 1
    assert rows["depth_pA"].median() == pytest.approx(30.0, abs=1.0)
    for column in ("start_idx", "end_idx", "depth_pA", "accepted"):
        np.testing.assert_array_equal(auto[column], given[column])


@pytest.mark.parametrize("detect", DETECTORS)
@pytest.mark.parametrize("seed, noise, level, length, count", MISJUDGED)
def test_a_wrong_first_guess_is_asked_about(detect, seed, noise, level, length, count):
    x, spans = _trace(-1, noise, level, seed=seed, length=length, count=count)
    assert measured_polarity(x, FS) == 1
    with pytest.raises(ValueError, match="direction of the events cannot be measured") as said:
        detect(x, FS)
    assert str(said.value) == DIRECTION_UNCLEAR
    for way_on in ({"polarity": -1}, {"filter_cutoff_hz": FS / 5}):
        frame, info = detect(x, FS, **way_on)
        rows = _accepted(frame)
        assert info["polarity"] == -1 and rows["depth_pA"].median() == pytest.approx(30.0, abs=1.5)
        if detect is detect_events:
            assert len(rows) == count
            assert np.abs(rows["start_idx"].to_numpy() - [s for s, _ in spans]).max() <= 5


@pytest.mark.parametrize("detect", DETECTORS)
@pytest.mark.parametrize("scene", [{}, {"clog_s": 0.7, "share": 0.7, "noise": 0.35},
                                   {"clog_s": 7.5, "share": 0.75}])
def test_a_clogged_pore_whose_events_go_up_is_not_turned_round(detect, scene):
    x, spans = _clogged(**scene)
    with pytest.raises(ValueError) as said:
        detect(x, FS)
    assert "sit on one value" in str(said.value)
    if "clog_s" not in scene:
        frame, _ = detect(x, FS, polarity=1)
        depths = _accepted(frame)["depth_pA"]
        assert np.count_nonzero(np.abs(depths - 30.0) < 3.0) >= 0.7 * len(spans)


def test_a_right_first_guess_that_strays_a_little_is_kept():
    """Its baseline leaves the commonest value by more than a step on 1.5 % of the open pore."""
    x, _ = _trace(-1, 0.65, 1000.3, seed=2, fs=20_000.0, depth=20.0, length=20, count=30, n=80_000)
    frame, info = detect_events(x, 20_000.0)
    assert info["polarity"] == -1 and len(_accepted(frame)) == 30


@pytest.mark.parametrize("make, sign", [
    (lambda: _trace(-1, 0.5, 1000.4), -1), (lambda: _trace(1, 0.55, 1000.4), 1),
    (lambda: _trace(-1, 0.45, 1000.2, seed=1), -1),        # a depth of 0 pA before
    (lambda: _trace(-1, 0.5, 1000.3, seed=2), -1), (_clogged, 1)])
def test_a_marked_event_has_its_depth(make, sign):
    x, spans = make()
    contract = me.build_contract(x, FS, "pA", config=DEFAULT_BASELINE, recording="r", doc_id="d",
                                 marked=spans[5:6])
    assert contract.polarity == sign
    for i, (start, stop) in enumerate(spans[:8]):
        row = me.measure_hand_row(x, FS, start, stop, provenance=contract.provenance, units="pA",
                                  recording="r", pore_id="p", event_id=i).iloc[0]
        assert row["depth_pA"] == pytest.approx(30.0, abs=1.5)


def test_a_contract_built_without_a_mark_is_not_kept_for_one_the_other_way():
    x, spans = _trace(-1, 0.45, 1000.2, seed=1)
    empty = me.build_contract(x, FS, "pA", config=DEFAULT_BASELINE, recording="r", doc_id="d",
                              marked=())
    assert empty.votes == (1, None) and empty.for_marked(x, spans[:1]) is None
    assert empty.for_marked(x, ()) is empty


class _Model:
    """Stands for a trained network: fires where the normalised trace leaves the open pore."""

    def predict(self, arr, verbose=0):
        return np.clip(np.abs(np.asarray(arr, dtype=np.float32)), 0.0, 1.0).astype(np.float16)


@pytest.mark.parametrize("make, doubt", [
    (lambda: _trace(-1, 0.45, 1000.2, seed=1)[0], True), (lambda: _clogged()[0], True),
    (lambda: _trace(-1, 0.5, 1000.4)[0], False)])
def test_an_ml_run_has_no_override_so_it_says_the_direction_is_in_doubt(monkeypatch, make, doubt):
    wrapper = ml_detect.KerasEventModel(
        model=_Model(), window=1024, path="<fake>", mtime=0.0,
        input_shape=(None, 1024, 1), output_shape=(None, 1024, 1))
    monkeypatch.setattr(ml_detect, "load_keras_model", lambda _path: wrapper)
    x = make()
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    channel = CalibratedChannel(info=info, data=x, units="pA", sample_rate_hz=FS, t0_s=0.0)
    meta = RecordingMeta(path=Path("synthetic.dat"), format_name="synthetic", n_samples=int(x.size),
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, channels=(info,),
                         t0_s=0.0)
    result = MLDetect().run(SimpleAnalysisContext(
        channel=channel, meta=meta,
        params={"model_path": "/fake/model.keras", "enter": 0.5, "exit": 0.3}))
    said = [w for w in result.warnings if "is in doubt" in w]
    assert len(said) == doubt
    assert bool(result.payload.provenance.get("polarity_warning")) == doubt


@pytest.mark.parametrize("detect", DETECTORS)
def test_what_has_no_measurable_noise_is_refused_and_told_the_way_on(detect):
    x, spans = _trace(1, 0.5, 1000.0)
    for polarity in (None, 1):
        with pytest.raises(ValueError, match="no measurable noise.*enable Low-pass"):
            detect(x, FS, polarity=polarity)
    rows = _accepted(detect(x, FS, filter_cutoff_hz=FS / 5)[0])
    assert rows["depth_pA"].median() == pytest.approx(30.0, abs=1.5)
    if detect is detect_events:
        assert len(rows) == len(spans)
    with pytest.raises(ValueError, match="digitised more coarsely than its noise"):
        me.build_contract(x, FS, "pA", config=DEFAULT_BASELINE, recording="r", doc_id="d")
    with pytest.raises(ValueError, match="no measurable noise") as flat:
        detect(np.full(100_000, 5.0, dtype=np.float32), FS)
    assert "Low-pass" not in str(flat.value)            # nothing a filter could bring back


def test_only_a_recording_with_most_samples_on_one_value_is_judged_by_it():
    """Any other is not, even with a baseline masked the wrong way; nor is one with no side."""
    rng = np.random.default_rng(3)
    x = (1000.0 + rng.normal(0.0, 3.0, 100_000)).astype(np.float32)
    for start in range(5_000, 95_000, 3_000):
        x[start:start + 100] -= 60.0
    for side in (1, -1):
        assert not leaves_the_commonest_value(
            characterisation_baseline(x, FS, polarity=side), x.astype(float), slice(None))
    coarse, _ = _trace(-1, 0.45, 1000.2, seed=1)
    wrong = characterisation_baseline(coarse, FS, polarity=1)
    assert leaves_the_commonest_value(wrong, coarse.astype(float), slice(None))
    for method in ("savgol", "block_median", "constant"):
        sideless = characterisation_baseline(
            coarse, FS, polarity=1, config=BaselineConfig(method=method, window_s=0.2))
        assert not sideless.takes_a_side
        assert not leaves_the_commonest_value(sideless, coarse.astype(float), slice(None))
