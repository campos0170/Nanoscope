"""`detector_tuning.suggest_settings`: settings for a false-event target, measured on the
recording's own noise.

The claims worth testing are the ones a user would act on, so most of these run the whole
function on a synthetic recording and then check it against what the detector really does on
INDEPENDENT noise of the same generator (same settings, new seeds): the suggestion's false events
must meet the target within Poisson error, the form's own settings must be shown to be too
sensitive where they are, and the planted-event table must be what the detector finds. The rest
pin the contract `gui.suggest_settings_dialog` is written against: the fields, the refusals,
determinism, progress, cancel, and the plain-text summary.

Synthetic traces only (`truth.synth_trace`, 20 kHz so that the file runs in minutes).
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import re
import time
import types

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis import detector_tuning as dt
from nanoscope.analysis import truth
from nanoscope.analysis.cancel import OperationCancelled, cancel_scope, current_cancel
from nanoscope.analysis.detect import detect_events
from nanoscope.analysis.detect_cusum import detect_events_cusum
from nanoscope.analysis.filters import lowpass, noise_rms

FS = 20_000.0
I0 = -1000.0
NOISE = 15.0
CUSUM_FORM = {"cusum_k": 0.75, "cusum_h": 28.0, "min_dwell_s": 1e-3, "merge_gap_s": 5e-4}
SCHMITT_FORM = {"k_in": 5.0, "k_out": 2.0}


def _recording(seed=1, *, minutes=2.0, pink=0.0, per_min=60, dwell=(2e-3, 8e-3),
               depth_sigma=(6.0, 12.0), i0=I0) -> truth.SynthRecording:
    """White (or white + 1/f) noise of 15 pA with events `depth_sigma` noise sigmas deep.
    A negative `i0` makes the events run up (polarity +1), a positive one down (-1)."""
    rec, _ = truth.synth_trace(
        fs=FS, duration_s=minutes * 60, i0_pA=i0, noise_pA=NOISE, n_events=int(per_min * minutes),
        dwell_range_s=dwell, depth_frac_range=tuple(d * NOISE / abs(i0) for d in depth_sigma),
        pink_frac=pink, seed=seed)
    return rec


def _mirrored(rec: truth.SynthRecording) -> truth.SynthRecording:
    """The same recording with every sample negated and the polarity turned: events the other
    way. A polarity of None stays None (the detector has to find out)."""
    return dataclasses.replace(
        rec, data=-rec.data, polarity=None if rec.polarity is None else -rec.polarity)


def _on_auto(rec: truth.SynthRecording) -> truth.SynthRecording:
    """The recording as the Detection tab hands it over when the polarity is on Auto."""
    return dataclasses.replace(rec, polarity=None)


def _with_drift(rec: truth.SynthRecording, peak_pA=200.0, seed=3) -> truth.SynthRecording:
    """A slow random-walk baseline drift as large as the events themselves (they are 90-180 pA
    deep): the case in which `baseline.derive_polarity` finds no evidence and answers +1
    whichever way the events run. Measured on this very recording (see the test that uses it)."""
    walk = np.cumsum(np.random.default_rng(seed).standard_normal(rec.n))
    walk -= np.median(walk)
    return rec.with_current(rec.data + (peak_pA / np.abs(walk).max()) * walk)


def _with_close_pairs(rec: truth.SynthRecording, n_pairs=40, length=40, gap=1, depth_sigma=10.0):
    """Events in twos with `gap` samples between them (2 ms each at 20 kHz by default, 10 sigma
    deep): real neighbours that a merge gap of 0.1 ms or more joins into one."""
    x = rec.data.copy()
    starts = np.random.default_rng(8).choice(
        np.arange(10_000, rec.n - 10_000, 2_000), size=n_pairs, replace=False)
    for start in starts:
        for offset in (0, length + gap):
            x[start + offset:start + offset + length] += rec.polarity * depth_sigma * NOISE
    return dataclasses.replace(rec, data=x)


def _kwargs(module_id, covered, form, shortest_dwell_s=None):
    """What a Detect run would hand the detector for a current or suggested setting."""
    kw = dict(form)
    if module_id == dt.SCHMITT:
        kw.update(k_in=covered["k_in"], k_out=covered["k_out"],
                  merge_gap_s=None if covered["merge_gap_s"] <= 0 else covered["merge_gap_s"])
        if shortest_dwell_s is not None:
            kw["min_dwell_s"] = shortest_dwell_s
        if "min_dwell_s" in covered:                    # covered only when it differs from the form's
            kw["min_dwell_s"] = covered["min_dwell_s"]
    else:
        kw.update({k: covered[k] for k in ("cusum_k", "cusum_h", "min_dwell_s")})
    return kw


def _false_events_on_independent_noise(detector, kwargs, *, pink, minutes=8.0, seed0=900):
    """The real detector, no help from the module, on pure noise from the same generator with
    new seeds: (events, minutes)."""
    run = truth._detect(detector)
    n = 0
    for chunk in range(int(minutes // 2)):
        noise, _ = truth.synth_trace(fs=FS, duration_s=120.0, i0_pA=I0, noise_pA=NOISE,
                                     n_events=0, pink_frac=pink, seed=seed0 + chunk)
        n += len(run(noise, **kwargs).df)
    return n, minutes


def _within_poisson(n, target_per_min, minutes, *, factor=1.5):
    """`n` events in `minutes` are no more than `factor` times the target rate, beyond the
    Poisson scatter of a count that size (three standard deviations; the old factor was 3).
    1.5 is the tightest factor the evidence supports: the six-recording validation (10
    independent minutes each) never went over 1.0 times the target, and the three checks that
    use this (probe p14_poisson.py) read 38 events in 8 min for a target of 3 (4.75 per minute:
    a 2-minute recording's selection effect, 1.6 times the target; an allowance of 38.7 at
    factor 1.0 and 54.0 at 1.5), and 3 and 7 for a target of 1 (allowance 22.4)."""
    mean = factor * target_per_min * minutes
    return n <= mean + 3.0 * math.sqrt(max(mean, 1.0))


def _shown(value: float) -> str:
    """The rule `summary_text` documents: three significant digits, a whole number from 1000."""
    return f"{value:.0f}" if abs(value) >= 1000 else f"{value:.3g}"


def _direction_notes(s: dt.SettingsSuggestion) -> list[str]:
    """The always-present note that says which way the events were taken to run."""
    return [n for n in s.notes if n.startswith("Events were taken to go")]


def _without_direction(s: dt.SettingsSuggestion) -> dt.SettingsSuggestion:
    """`s` less that note, which differs between a given direction and a voted one."""
    said = _direction_notes(s)
    return dataclasses.replace(s, notes=tuple(n for n in s.notes if n not in said))


# ---------------------------------------------------------------------------------------------
# shared work (a suggestion costs 5-30 s, so it is made once per module)
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def white_rec():
    return _recording(1)


@pytest.fixture(scope="module")
def white_schmitt(white_rec):
    request = dt.TuningRequest(dt.SCHMITT, SCHMITT_FORM, target_false_per_min=3.0, seed=1)
    return dt.suggest_settings(white_rec, request)


@pytest.fixture(scope="module")
def minute_rec():
    return _recording(7, minutes=1.0)


@pytest.fixture(scope="module")
def minute_schmitt(minute_rec):
    request = dt.TuningRequest(dt.SCHMITT, SCHMITT_FORM, target_false_per_min=20.0, seed=3)
    return dt.suggest_settings(minute_rec, request)


# =============================================================================================
# 1. white noise + events: the suggestion meets the target, on the bench and on new noise
# =============================================================================================
def test_the_schmitt_suggestion_meets_the_target_on_the_recording_and_on_independent_noise(white_schmitt):
    s = white_schmitt
    assert s.module_id == dt.SCHMITT and s.polarity == 1
    assert s.false_suggested.n_false <= math.floor(3.0 * s.false_suggested.noise_minutes)
    n, minutes = _false_events_on_independent_noise(
        detect_events, _kwargs(dt.SCHMITT, s.suggested, SCHMITT_FORM), pink=0.0)
    assert _within_poisson(n, 3.0, minutes), (n, minutes, s.suggested)


def test_a_tighter_target_never_gives_a_looser_threshold(white_rec, white_schmitt):
    tight = dt.suggest_settings(
        white_rec, dt.TuningRequest(dt.SCHMITT, SCHMITT_FORM, target_false_per_min=0.25, seed=1))
    assert tight.target_false_per_min == 0.25
    assert tight.suggested["k_in"] >= white_schmitt.suggested["k_in"]


# =============================================================================================
# 2./3. 1/f noise, with and without a low-pass: CUSUM at its defaults fires, the suggestion not
# =============================================================================================
@pytest.mark.parametrize("lowpass_hz", [None, 5000.0], ids=["1/f", "1/f+low-pass"])
def test_the_cusum_defaults_fire_on_1_over_f_noise_and_the_suggestion_does_not(lowpass_hz):
    form = {**CUSUM_FORM, **({} if lowpass_hz is None else {"filter_cutoff_hz": lowpass_hz})}
    s = dt.suggest_settings(
        _recording(2, pink=0.4), dt.TuningRequest(dt.CUSUM, form, target_false_per_min=1.0, seed=2))
    n_old, minutes = _false_events_on_independent_noise(detect_events_cusum, form, pink=0.4)
    n_new, _ = _false_events_on_independent_noise(
        detect_events_cusum, _kwargs(dt.CUSUM, s.suggested, form), pink=0.4)
    assert n_old / minutes > 1.0, "premise: the form's settings are too sensitive for this noise"
    # the count made on the recording says so too, and agrees with the independent one
    assert 0.5 < s.false_current.per_min / (n_old / minutes) < 2.0
    assert _within_poisson(n_new, 1.0, minutes), (n_new, minutes, s.suggested)
    assert n_new < n_old
    assert s.suggested["cusum_k"] > s.current["cusum_k"] or s.suggested["cusum_h"] > s.current["cusum_h"]
    assert any("A low-pass at" in note for note in s.notes) == (lowpass_hz is not None)
    # the planted events DID go through the low-pass; what they lack is the amplifier's own
    # filter and the Preprocess stages (the recording is already conditioned)
    caveat = next(n for n in s.notes if "rectangular steps" in n)
    assert "amplifier's own filter" in caveat and "Preprocess stages" in caveat
    assert ("went through the low-pass like the rest" in caveat) == (lowpass_hz is not None)
    assert ("did not go through" in caveat) == (lowpass_hz is None)
    assert not re.search(r"\(about|\bus\b|µs", caveat)


# =============================================================================================
# 4. the merge gap
# =============================================================================================
def _long_shallow():
    return _recording(5, per_min=30, dwell=(6e-3, 2e-2), depth_sigma=(3.0, 4.0))


def test_a_merge_gap_is_raised_when_planted_long_events_split():
    s = dt.suggest_settings(_long_shallow(), dt.TuningRequest(
        dt.SCHMITT, {"k_in": 4.0, "k_out": 1.6}, target_false_per_min=10.0, seed=1))
    assert s.split_long_current > 0.05
    assert s.suggested["merge_gap_s"] > 0 and "merge_gap_s" in s.changed
    assert s.split_long_suggested < s.split_long_current
    assert any("merge gap was raised" in note for note in s.notes)


@pytest.mark.parametrize("gap_s", [3e-4, 2e-3], ids=["0.3 ms", "2 ms"])
def test_a_gap_the_user_set_is_never_reduced_or_turned_off(gap_s):
    form = {"k_in": 4.0, "k_out": 1.6, "merge_gap_s": gap_s}
    s = dt.suggest_settings(_long_shallow(), dt.TuningRequest(
        dt.SCHMITT, form, target_false_per_min=10.0, seed=1))
    assert s.current["merge_gap_s"] == gap_s
    assert s.suggested["merge_gap_s"] >= gap_s
    if gap_s >= max(dt._MERGE_LADDER_S):
        assert s.suggested["merge_gap_s"] == gap_s and "merge_gap_s" not in s.changed


class _StubStudy:
    """Just enough of `_Study` to run the merge-gap rule on tables written by hand."""

    def __init__(self, tables, meets=True, form_gap=0.0):
        self.tables, self.meets_target = tables, meets
        self.now = {"merge_gap_s": form_gap}
        self.progress = lambda fraction, message: None
        self.tried = []
        self.asked_joined = []

    def recall(self, planted, full):
        return self.tables[full["merge_gap_s"]]

    def events_joined_by(self, gap_s):
        self.asked_joined.append(gap_s)
        return (7, 100)

    def try_setting(self, full):
        rate = dt.FalseRate(0 if self.meets_target else 99, 4.0, 0.0, 0.75)
        tried = dt._Tried(dict(full), rate, meets=self.meets_target)
        self.tried.append(tried)
        return tried


def _split_table(split_of_20_found, found=20):
    """Planted-events table whose long cells have `found` found and `split_of_20_found` split."""
    return pd.DataFrame({
        "dwell_s": [1e-3, 2e-2], "depth_sigma": [5.0, 5.0], "depth": [75.0, 75.0],
        "n_planted": [20, 20], "n_found": [20, found], "n_split": [0, split_of_20_found]})


def _outcome(table, gap=0.0):
    chosen = dt._Tried({"merge_gap_s": gap, "k_in": 4.5, "k_out": 1.8, "min_dwell_s": 2e-5},
                       dt.FalseRate(1, 4.0, 0.25, 1.2), meets=True)
    return dt._Outcome([chosen], chosen, None, table, table)


def test_the_merge_rule_leaves_the_gap_alone_when_long_events_do_not_split():
    stub = _StubStudy({})
    out = _outcome(_split_table(1))                       # 1 of 20 split = 5 %: not above 5 %
    dt._raise_merge_gap_if_long_events_split(stub, out)
    assert out.chosen.full["merge_gap_s"] == 0.0 and out.merge_raised_from is None
    assert stub.tried == [] and stub.asked_joined == [] and out.joined == (0, 0)


def test_the_merge_rule_takes_the_smallest_gap_that_brings_splitting_under_5_percent():
    stub = _StubStudy({1e-4: _split_table(8), 2e-4: _split_table(1), 5e-4: _split_table(0)})
    out = _outcome(_split_table(12))
    dt._raise_merge_gap_if_long_events_split(stub, out)
    assert out.chosen.full["merge_gap_s"] == 2e-4 and out.merge_raised_from == 0.0
    # what the chosen gap joins of the recording's own events is asked for that gap, once
    assert stub.asked_joined == [2e-4] and out.joined == (7, 100)


def test_the_merge_rule_takes_the_lowest_splitting_when_none_gets_under_5_percent():
    stub = _StubStudy({1e-4: _split_table(10), 2e-4: _split_table(7), 5e-4: _split_table(9)})
    out = _outcome(_split_table(12))
    dt._raise_merge_gap_if_long_events_split(stub, out)
    assert out.chosen.full["merge_gap_s"] == 2e-4


def test_the_merge_rule_refuses_a_gap_that_costs_recall_or_false_events():
    costly = _split_table(0)
    costly["n_found"] = [20, 15]                          # 5 planted events fewer: 12.5 points of recall
    stub = _StubStudy({1e-4: costly, 2e-4: costly, 5e-4: costly})
    out = _outcome(_split_table(12))
    dt._raise_merge_gap_if_long_events_split(stub, out)
    assert out.chosen.full["merge_gap_s"] == 0.0
    noisy = _StubStudy({g: _split_table(0) for g in dt._MERGE_LADDER_S}, meets=False)
    out = _outcome(_split_table(12))
    dt._raise_merge_gap_if_long_events_split(noisy, out)
    assert out.chosen.full["merge_gap_s"] == 0.0 and len(noisy.tried) == len(dt._MERGE_LADDER_S)


def test_the_merge_rule_only_looks_above_the_form_s_gap():
    stub = _StubStudy({5e-4: _split_table(0)}, form_gap=3e-4)
    out = _outcome(_split_table(12), gap=3e-4)
    dt._raise_merge_gap_if_long_events_split(stub, out)
    assert out.chosen.full["merge_gap_s"] == 5e-4
    stub = _StubStudy({}, form_gap=5e-4)                  # nothing on the ladder is larger
    out = _outcome(_split_table(12), gap=5e-4)
    dt._raise_merge_gap_if_long_events_split(stub, out)
    assert out.chosen.full["merge_gap_s"] == 5e-4 and stub.tried == []


# -- what a raised gap costs on the recording's own, closely spaced events ----------------------
def _study_holding_events(*pieces):
    """A study whose recording's own events (rows found at the chosen setting) are these
    (starts, ends) pairs, one per piece."""
    rec = truth.SynthRecording(data=np.zeros(5000, np.float32), sample_rate_hz=FS, polarity=1)
    study = dt._Study(rec, dt.TuningRequest(dt.SCHMITT, SCHMITT_FORM), None)
    study.own_events = [(np.array(s, dtype=np.int64), np.array(e, dtype=np.int64)) for s, e in pieces]
    return study


def test_the_events_a_gap_would_join_are_counted_with_the_detectors_own_grouping_rule():
    # at 20 kHz a gap of 0.5 ms is 10 samples. A and B are 5 apart; C and D 200; E, F, G a chain
    # of 4s; H and I 35 apart but short beside the space between them
    study = _study_holding_events(
        ([0, 105, 1000, 1300], [100, 200, 1100, 1400]),
        ([0, 14, 28], [10, 24, 38]),
        ([0, 40], [5, 45]))
    assert study.events_joined_by(1e-4) == (0, 9)            # 2 samples: nothing is that close
    assert study.events_joined_by(2.5e-4) == (3, 9)          # 5 samples: A+B, and the chain E+F+G
    assert study.events_joined_by(5e-4) == (3, 9)
    # a window of 40 samples reaches H and I, but together they fill under half of their span:
    # the detector's occupancy brake refuses that merge, and so does the count
    assert study.events_joined_by(2e-3) == (3, 9)


def test_a_raised_gap_says_how_many_of_the_recordings_own_events_it_joins(tiny_study):
    def notes_for(joined, total):
        out = _outcome(_split_table(1), gap=5e-4)
        out.merge_raised_from, out.joined = 0.0, (joined, total)
        return [n for n in dt._notes(tiny_study, out, ("merge_gap_s",), out.chosen.rate, 0.0)
                if "closer together than" in n]

    said = notes_for(45, 500)
    assert len(said) == 1
    assert said[0].startswith("About 9 % of this recording's own events (45 of 500 found at these "
                              "thresholds) are closer together than 0.5 ms; a Merge gap of 0.5 ms "
                              "joins them")
    assert "separate events" in said[0]
    assert_a_plain_sentence(said[0])
    assert len(notes_for(2, 100)) == 1                       # the bar: two in a hundred
    assert notes_for(1, 100) == [] and notes_for(0, 40) == [] and notes_for(0, 0) == []
    # no raised gap, no cost to report, whatever the count
    out = _outcome(_split_table(1))
    out.joined = (45, 500)
    assert not any("closer together" in n
                   for n in dt._notes(tiny_study, out, (), out.chosen.rate, 0.0))


def test_a_setting_at_the_sensitive_end_of_its_ladder_says_exactly_which_end(tiny_study):
    """Schmitt has one ladder, so its lowest start threshold is the most sensitive setting it
    tries. CUSUM has two: the lowest threshold h at some drift k is the end of the h ladder
    only (a smaller k, which did not meet the target, would be more sensitive still), so its
    note names the drift and does not call the setting the most sensitive one."""
    changed = ("k_in", "k_out")
    out = _outcome(_split_table(0))
    out.chosen.full.update(k_in=2.0, k_out=0.8)
    said = dt._notes(tiny_study, out, changed, out.chosen.rate, 0.0)[0]
    assert said == ("The most sensitive setting on its ladder (Start threshold 2 sigma, End threshold "
                    "0.8 sigma, Merge gap off) already meets the target on this recording; this "
                    "tool does not look past the ends of its ladders.")
    out.chosen.full.update(k_in=2.5, k_out=1.0)
    assert not any("ends of its ladders" in n
                   for n in dt._notes(tiny_study, out, changed, out.chosen.rate, 0.0))

    study = dt._Study(_recording(4, minutes=0.5, per_min=120),
                      dt.TuningRequest(dt.CUSUM, dict(CUSUM_FORM), 5.0, seed=4), None)
    study.build_pieces(1.0)
    study.measure_sigma()
    changed = ("cusum_k", "cusum_h")
    chosen = dt._Tried({**study.now, "cusum_k": 1.0, "cusum_h": 6.0},
                       dt.FalseRate(1, 0.5, 2.0, 9.5), meets=True)
    out = dt._Outcome([chosen], chosen, None, _split_table(0), _split_table(0))
    said = dt._notes(study, out, changed, chosen.rate, 0.0)[0]
    assert said == ("At Drift (k) 1 sigma the lowest Threshold (h) on the ladder, 6 σ·samples, "
                    "already meets the target on this recording; this tool does not look past "
                    "the ends of its ladders, so a lower threshold was not tried.")
    assert_a_plain_sentence(said)
    chosen.full["cusum_h"] = 8.0
    assert not any("ends of its ladders" in n
                   for n in dt._notes(study, out, changed, chosen.rate, 0.0))
    # the form's own value is a rung: a form below the fixed ladder moves its end
    low = dt._Study(_recording(4, minutes=0.5, per_min=120),
                    dt.TuningRequest(dt.CUSUM, {**CUSUM_FORM, "cusum_h": 4.0}, 5.0, seed=4), None)
    low.build_pieces(1.0)
    low.measure_sigma()
    chosen = dt._Tried({**low.now, "cusum_k": 1.0, "cusum_h": 6.0},
                       dt.FalseRate(1, 0.5, 2.0, 9.5), meets=True)
    out = dt._Outcome([chosen], chosen, None, _split_table(0), _split_table(0))
    assert not any("ends of its ladders" in n for n in dt._notes(low, out, changed, chosen.rate, 0.0))
    chosen.full["cusum_h"] = 4.0
    assert dt._notes(low, out, changed, chosen.rate, 0.0)[0].startswith(
        "At Drift (k) 1 sigma the lowest Threshold (h) on the ladder, 4 σ·samples, already meets")


def test_a_limit_that_needs_more_than_the_bench_says_what_was_measured(tiny_study):
    """The bench is whole pieces, so it can hold up to one piece more than the 8 minutes it aims
    for at most: the note gives the minutes measured and the bound THEY give, not the 8."""
    import copy

    class _LongBench(type(tiny_study)):
        minutes = property(lambda self: 8.86)

    study = copy.copy(tiny_study)
    study.__class__ = _LongBench
    study.target = 0.25
    out = _outcome(_split_table(0))
    said = [n for n in dt._notes(study, out, ("k_in",), out.chosen.rate, 0.0)
            if "min of noise to resolve" in n]
    assert said == [
        "A limit of 0.25 false events per minute needs about 16 min of noise to resolve; 8.9 min "
        "was measured (about 8 min is the most this tool takes), so no setting can be shown to "
        f"be below {dt._num(dt.upper95_per_min(0, 8.86))} per minute."]
    assert dt._num(dt.upper95_per_min(0, 8.86)) == "0.338"
    assert_a_plain_sentence(said[0])
    assert tiny_study.target == 5.0 and tiny_study.minutes < 1.0, "the shared study is untouched"


def test_cusum_drops_a_share_of_events_that_sit_exactly_at_min_dwell_and_schmitt_does_not():
    """What the first column of the planted-event table shows for CUSUM, and the figures the
    user guide quotes for it ("The first column sits at Shortest event to keep").

    200 rectangular events of exactly 1 ms and 10 sigma on white noise at 50 kHz, once with
    events down and once up. CUSUM at the form's defaults (k 0.75, h 28) keeps about 70 to 74 %
    of them with Min dwell at 1 ms, 90 % at 0.8 ms and 92 to 94 % at 0.5 ms; Schmitt (5 / 2)
    keeps every one. The cause is CUSUM's own (`detect_cusum.cusum_onset_recovery_regions`: the
    event level is frozen over the detection delay, and when it comes out too deep the end of
    the event is placed early), so a row measured a sample short of Min dwell is dropped. This
    pins what the table reports, not a property of this module: if the detector changes, the
    guide's figures change with this test."""
    fs, sigma, n_events, dwell, spacing = 50_000.0, 5.0, 200, 50, 2500
    rng = np.random.default_rng(3)
    kept = {}
    for up in (False, True):
        x = 200.0 + rng.normal(0.0, sigma, n_events * spacing + 5000)
        starts = 2500 + np.arange(n_events) * spacing
        for start in starts:
            x[start:start + dwell] += (10 * sigma) if up else -(10 * sigma)
        rec = truth.SynthRecording(data=x.astype(np.float32), sample_rate_hz=fs,
                                   polarity=1 if up else -1, name="synthetic", units="pA")
        for name, detector, thresholds in (
                ("schmitt", detect_events, {"k_in": 5.0, "k_out": 2.0}),
                ("cusum", detect_events_cusum, {"cusum_k": 0.75, "cusum_h": 28.0,
                                                "merge_gap_s": None})):
            for min_dwell_s in (1e-3, 0.8e-3, 0.5e-3):
                rows = truth._detect(detector)(rec, baseline=None, min_dwell_s=min_dwell_s,
                                               **thresholds).df
                rows = rows[rows["accepted"].to_numpy(dtype=bool)]
                row_start, row_end = rows["start_idx"].to_numpy(), rows["end_idx"].to_numpy()
                kept[name, up, min_dwell_s] = sum(
                    bool(np.any((row_start < s + dwell) & (row_end > s))) for s in starts)
    for up in (False, True):
        assert [kept["schmitt", up, m] for m in (1e-3, 0.8e-3, 0.5e-3)] == [n_events] * 3
        assert 0.70 * n_events <= kept["cusum", up, 1e-3] <= 0.74 * n_events, kept
        assert 0.88 * n_events <= kept["cusum", up, 0.8e-3] <= 0.92 * n_events, kept
        assert 0.92 * n_events <= kept["cusum", up, 0.5e-3] <= 0.94 * n_events, kept


def test_a_merge_gap_raised_on_a_recording_with_close_neighbours_says_what_it_joins():
    """The planted events sit far apart, so only the recording's own rows can show that a gap of
    0.1 ms or more joins neighbours: 40 pairs of 2 ms events one sample apart."""
    rec = _with_close_pairs(_long_shallow())
    s = dt.suggest_settings(rec, dt.TuningRequest(
        dt.SCHMITT, {"k_in": 4.0, "k_out": 1.6}, target_false_per_min=10.0, seed=1))
    assert s.suggested["merge_gap_s"] > 0 and any("merge gap was raised" in n for n in s.notes)
    said = [n for n in s.notes if "closer together than" in n]
    assert len(said) == 1, s.notes
    found = re.search(r"\((\d+) of (\d+) found at these thresholds\) are closer together than "
                      r"([\d.]+) ms; a Merge gap of \3 ms joins them", said[0])
    assert found, said[0]
    joined, total, gap_ms = int(found.group(1)), int(found.group(2)), float(found.group(3))
    assert gap_ms == pytest.approx(s.suggested["merge_gap_s"] * 1e3)
    # the planted step looks at the first minute of the recording, which holds about half of the
    # 40 pairs (and the pieces into which its long, shallow events fall are close neighbours too)
    assert joined >= 15 and joined / total > 0.15


# =============================================================================================
# 5. the shortest event kept
# =============================================================================================
@pytest.mark.parametrize("module_id, form", [(dt.CUSUM, CUSUM_FORM), (dt.SCHMITT, SCHMITT_FORM)],
                         ids=["cusum", "schmitt"])
def test_the_shortest_event_reaches_min_dwell_and_the_first_dwell_of_the_table(module_id, form, minute_rec):
    s = dt.suggest_settings(minute_rec, dt.TuningRequest(
        module_id, form, target_false_per_min=20.0, shortest_dwell_s=3e-4, seed=1))
    assert s.shortest_dwell_s == 3e-4
    assert s.recall_suggested["dwell_s"].min() == pytest.approx(3e-4)
    assert s.recall_current["dwell_s"].min() == pytest.approx(3e-4)
    # both detectors: Min dwell is covered, from the form's value to the shortest event
    assert s.suggested["min_dwell_s"] == 3e-4 and "min_dwell_s" in s.changed
    assert s.current["min_dwell_s"] == pytest.approx(1e-3 if module_id == dt.CUSUM else 2e-5)
    assert list(s.current)[-1] == "min_dwell_s" == list(s.suggested)[-1]       # after the others


def test_without_a_shortest_event_the_form_s_min_dwell_is_used(minute_schmitt):
    # Schmitt's own default is 20 us: under two samples at 20 kHz, so the table starts at two
    default = inspect.signature(detect_events).parameters["min_dwell_s"].default
    assert minute_schmitt.shortest_dwell_s == pytest.approx(default)
    assert minute_schmitt.recall_suggested["dwell_s"].min() == pytest.approx(2.0 / FS)


# =============================================================================================
# 6. direction: a recording whose events run the other way gives the same answer
# =============================================================================================
@pytest.mark.parametrize("module_id, form", [(dt.SCHMITT, SCHMITT_FORM), (dt.CUSUM, CUSUM_FORM)],
                         ids=["schmitt", "cusum"])
def test_the_mirrored_recording_gives_the_same_suggestion_and_tables(module_id, form, minute_rec):
    request = dt.TuningRequest(module_id, form, target_false_per_min=20.0, seed=3)
    a = dt.suggest_settings(minute_rec, request)
    b = dt.suggest_settings(_mirrored(minute_rec), request)
    assert (a.polarity, b.polarity) == (1, -1)
    assert a.suggested == b.suggested and a.changed == b.changed
    assert a.false_current == b.false_current and a.false_suggested == b.false_suggested
    pd.testing.assert_frame_equal(a.recall_current, b.recall_current)
    pd.testing.assert_frame_equal(a.recall_suggested, b.recall_suggested)
    pd.testing.assert_frame_equal(a.candidates, b.candidates)
    assert _without_direction(a).notes == _without_direction(b).notes
    assert a.sigma == pytest.approx(b.sigma)
    # every suggestion says which way the events were taken to run and where that came from
    assert _direction_notes(a) == ["Events were taken to go up, as the Direction setting says."]
    assert _direction_notes(b) == ["Events were taken to go down, as the Direction setting says."]
    for note in (*_direction_notes(a), *_direction_notes(b)):
        assert_a_plain_sentence(note)
        assert f"  - {note}" in dt.summary_text(a if note in a.notes else b)
        assert not re.search(r"blockade|enhancement", note, re.IGNORECASE)


# =============================================================================================
# 6b. direction on Auto: the detector votes, the vote is held
# =============================================================================================
def _same_suggestion(a: dt.SettingsSuggestion, b: dt.SettingsSuggestion) -> bool:
    """Every field equal, `elapsed_s` apart."""
    return all(_same_value(getattr(a, f.name), getattr(b, f.name))
               for f in dataclasses.fields(dt.SettingsSuggestion) if f.name != "elapsed_s")


@pytest.mark.parametrize("module_id, form", [(dt.SCHMITT, SCHMITT_FORM), (dt.CUSUM, CUSUM_FORM)],
                         ids=["schmitt", "cusum"])
@pytest.mark.parametrize("i0, direction", [(I0, 1), (-I0, -1)], ids=["events-up", "events-down"])
def test_auto_polarity_finds_the_direction_on_a_drifting_recording_and_holds_it(module_id, form, i0, direction):
    """A drift as large as the events: the detector's own vote reads the direction, and the
    answer is then exactly the one the explicit direction gives."""
    rec = _with_drift(_recording(6, minutes=1.0, i0=i0))
    assert rec.polarity == direction
    if direction < 0:
        from nanoscope.analysis.baseline import derive_polarity
        assert derive_polarity(np.asarray(rec.data, dtype=np.float32)) == 1, (
            "premise: this drift fools derive_polarity (it answers +1 for events that run down); "
            "if that is no longer so, the case no longer separates the detector's vote from it")
    request = dt.TuningRequest(module_id, form, target_false_per_min=20.0, seed=3)
    explicit = dt.suggest_settings(rec, request)
    auto = dt.suggest_settings(_on_auto(rec), request)
    assert auto.polarity == explicit.polarity == direction
    assert _same_suggestion(_without_direction(auto), _without_direction(explicit))
    assert not any("could not be measured" in n for n in auto.notes)
    way = "up" if direction > 0 else "down"
    assert _direction_notes(auto) == [
        f"Events were taken to go {way}, as the detector measured on this recording."]
    assert _direction_notes(explicit) == [
        f"Events were taken to go {way}, as the Direction setting says."]


@pytest.mark.parametrize("module_id, form", [(dt.SCHMITT, SCHMITT_FORM), (dt.CUSUM, CUSUM_FORM)],
                         ids=["schmitt", "cusum"])
def test_the_mirrored_recording_gives_the_same_suggestion_on_auto(module_id, form, minute_rec):
    request = dt.TuningRequest(module_id, form, target_false_per_min=20.0, seed=3)
    up = dt.suggest_settings(_on_auto(minute_rec), request)
    down = dt.suggest_settings(_on_auto(_mirrored(minute_rec)), request)
    assert (up.polarity, down.polarity) == (1, -1)
    differing = {f.name for f in dataclasses.fields(dt.SettingsSuggestion)
                 if f.name not in ("elapsed_s", "polarity")
                 and not _same_value(getattr(_without_direction(up), f.name),
                                     getattr(_without_direction(down), f.name))}
    assert differing == set()
    assert _direction_notes(up) == [
        "Events were taken to go up, as the detector measured on this recording."]
    assert _direction_notes(down) == [
        "Events were taken to go down, as the detector measured on this recording."]


@pytest.mark.parametrize("module_id, form", [(dt.SCHMITT, SCHMITT_FORM), (dt.CUSUM, CUSUM_FORM)],
                         ids=["schmitt", "cusum"])
def test_auto_polarity_on_a_recording_with_no_events_says_it_could_not_vote(module_id, form):
    rec, _ = truth.synth_trace(fs=FS, duration_s=60.0, i0_pA=I0, noise_pA=NOISE, n_events=0, seed=21)
    s = dt.suggest_settings(_on_auto(rec), dt.TuningRequest(module_id, form, 20.0, seed=3))
    assert s.polarity in (-1, 1)
    said = [n for n in s.notes if "could not be measured" in n]
    assert len(said) == 1
    assert ("running up" if s.polarity > 0 else "running down") in said[0]
    assert "planted-event table assumes it" in said[0]
    assert_a_plain_sentence(said[0])
    assert _direction_notes(s) == []                  # that sentence IS the direction note
    # the false events do not depend on the direction: the same answer as with either one given
    other = dt.suggest_settings(dataclasses.replace(rec, polarity=s.polarity),
                                dt.TuningRequest(module_id, form, 20.0, seed=3))
    assert other.false_suggested == s.false_suggested and other.suggested == s.suggested
    assert not any("could not be measured" in n for n in other.notes)
    assert _direction_notes(other) == [
        f"Events were taken to go {'up' if s.polarity > 0 else 'down'}, as the Direction setting says."]


# =============================================================================================
# 7. determinism
# =============================================================================================
def test_the_same_request_gives_the_same_suggestion_bit_for_bit(minute_rec, minute_schmitt):
    again = dt.suggest_settings(minute_rec, dt.TuningRequest(
        dt.SCHMITT, SCHMITT_FORM, target_false_per_min=20.0, seed=3))
    differing = {f.name for f in dataclasses.fields(dt.SettingsSuggestion)
                 if not _same_value(getattr(again, f.name), getattr(minute_schmitt, f.name))}
    assert differing == {"elapsed_s"}


def _same_value(a, b):
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        return True
    return bool(a == b) or (isinstance(a, float) and math.isnan(a) and math.isnan(b))


def test_another_seed_plants_another_noise_but_asks_the_same_question(minute_rec, minute_schmitt):
    other = dt.suggest_settings(minute_rec, dt.TuningRequest(
        dt.SCHMITT, SCHMITT_FORM, target_false_per_min=20.0, seed=4))
    assert other.seed == 4 and other.false_current == minute_schmitt.false_current
    # the thresholds come from the false-event count, which has no randomness in it; the planted
    # events, and so the recall tables, are drawn from the seed
    assert other.suggested["k_in"] == minute_schmitt.suggested["k_in"]
    assert not other.recall_suggested.equals(minute_schmitt.recall_suggested)


# =============================================================================================
# 8. progress and cancel
# =============================================================================================
def test_progress_rises_to_one_and_every_detection_reports(minute_rec, monkeypatch):
    runs = []
    original = dt._detect

    def counting(detector):
        inner = original(detector)

        def detect(rec, **kwargs):
            runs.append(len(calls))                 # how many progress calls had been made
            return inner(rec, **kwargs)
        return detect

    calls = []
    monkeypatch.setattr(dt, "_detect", counting)
    dt.suggest_settings(
        minute_rec, dt.TuningRequest(dt.SCHMITT, SCHMITT_FORM, 20.0, seed=3),
        progress=lambda fraction, message: calls.append((fraction, message)))
    fractions = [f for f, _ in calls]
    assert fractions == sorted(fractions) and 0.0 <= fractions[0] and fractions[-1] == 1.0
    assert all(isinstance(m, str) and m for _, m in calls)
    assert len(runs) > 10
    assert all(later > earlier for earlier, later in zip(runs, runs[1:])), \
        "a detection ran without a progress report before it"


def test_cancel_raises_the_apps_exception_promptly_and_leaves_nothing_behind(minute_rec):
    before = minute_rec.data.copy()
    polls = {"n": 0, "tripped_at": None}

    def token():
        polls["n"] += 1
        if polls["n"] > 25 and polls["tripped_at"] is None:
            polls["tripped_at"] = time.perf_counter()
        return polls["tripped_at"] is not None

    request = dt.TuningRequest(dt.CUSUM, CUSUM_FORM, 20.0, seed=3)
    with cancel_scope(token):
        with pytest.raises(OperationCancelled):
            dt.suggest_settings(minute_rec, request)
    assert time.perf_counter() - polls["tripped_at"] < 5.0
    assert current_cancel() is None
    np.testing.assert_array_equal(minute_rec.data, before)
    assert dict(request.detect_kwargs) == CUSUM_FORM


def test_a_recording_that_was_cancelled_before_it_started_does_no_work(minute_rec):
    with cancel_scope(lambda: True):
        t0 = time.perf_counter()
        with pytest.raises(OperationCancelled):
            dt.suggest_settings(minute_rec, dt.TuningRequest(dt.SCHMITT, SCHMITT_FORM, 20.0))
    assert time.perf_counter() - t0 < 3.0


# =============================================================================================
# 9. refusals, as sentences a user can read
# =============================================================================================
def _request(**changes):
    base = dict(module_id=dt.SCHMITT, detect_kwargs=SCHMITT_FORM, target_false_per_min=1.0)
    return dt.TuningRequest(**{**base, **changes})


#: Every refusal the module makes itself, as the window will show it: the request that causes it
#: and a pattern the sentence must contain. (A refusal the DETECTOR makes -- a threshold it
#: cannot use -- is its own text and is passed on.)
_REFUSALS = {
    "detector": (dict(module_id="detect.ml"), "Schmitt and CUSUM"),
    "target-zero": (dict(target_false_per_min=0.0), "above zero"),
    "target-nan": (dict(target_false_per_min=float("nan")), "above zero"),
    "target-inf": (dict(target_false_per_min=float("inf")), "above zero"),
    "shortest-negative": (dict(shortest_dwell_s=-1e-3), "cannot be negative"),
    "shortest-above-max": (dict(detect_kwargs={**SCHMITT_FORM, "max_dwell_s": 1e-3},
                                shortest_dwell_s=2e-3), "shorter than Max dwell"),
    "reference": (dict(detect_kwargs={**SCHMITT_FORM, "baseline_config": types.SimpleNamespace(
        open_pore_reference=object())}), "open-pore reference"),
    "cutoff": (dict(detect_kwargs={**SCHMITT_FORM, "filter_cutoff_hz": FS}), "low-pass cutoff"),
}


@pytest.mark.parametrize("name", list(_REFUSALS))
def test_every_refusal_is_a_whole_sentence_that_says_what_to_do(name, minute_rec):
    changes, pattern = _REFUSALS[name]
    with pytest.raises(ValueError, match=pattern) as caught:
        dt.suggest_settings(minute_rec, _request(**changes))
    text = str(caught.value)
    assert_a_plain_sentence(text)
    assert "measure again" in text or "Choose" in text


def test_a_recording_of_a_few_samples_is_refused_in_a_sentence():
    rec = truth.SynthRecording(data=np.zeros(500, np.float32), sample_rate_hz=FS, polarity=1)
    with pytest.raises(ValueError, match="only 500 samples") as caught:
        dt.suggest_settings(rec, _request())
    assert_a_plain_sentence(str(caught.value))


@pytest.mark.parametrize("rate", [None, 0.0, -20000.0, float("nan")],
                         ids=["none", "zero", "negative", "nan"])
@pytest.mark.parametrize("module_id", [dt.SCHMITT, dt.CUSUM])
def test_a_recording_without_a_usable_sample_rate_is_refused_in_a_sentence(rate, module_id, minute_rec):
    """A TypeError (None / 2) or a ZeroDivisionError is not something the window can show."""
    rec = dataclasses.replace(minute_rec, sample_rate_hz=rate)
    with pytest.raises(ValueError, match="sample rate") as caught:
        dt.suggest_settings(rec, _request(module_id=module_id, detect_kwargs=(
            SCHMITT_FORM if module_id == dt.SCHMITT else CUSUM_FORM)))
    assert_a_plain_sentence(str(caught.value))
    assert "measure again" in str(caught.value)


def assert_a_plain_sentence(text: str) -> None:
    """What the window prints as 'Measuring failed: <text> Nothing was changed.'"""
    assert text[0].isupper() and text.endswith(".") and not text.endswith("..")
    assert not re.search(r"\b(None|nan|inf)\b|[{}_]|\bkey\b", text), text
    assert "  " not in text and "\n" not in text


def test_settings_the_detector_refuses_come_back_as_its_own_error(minute_rec):
    with pytest.raises(ValueError, match="k_out"):
        dt.suggest_settings(minute_rec, _request(detect_kwargs={"k_in": 3.0, "k_out": 4.0}))


def test_too_little_quiet_signal_is_passed_on_in_a_sentence(minute_rec, monkeypatch):
    def refuse(*args, **kwargs):
        raise ValueError("only 12 event-free samples remain after excising detections in "
                         "'x'; too few to build a noise-only null.")
    monkeypatch.setattr(dt, "_event_free_trace", refuse)
    with pytest.raises(ValueError) as caught:
        dt.suggest_settings(minute_rec, _request(target_false_per_min=20.0))
    text = str(caught.value)
    assert text.startswith("There is not enough quiet signal in this recording")
    assert "only 12 samples are left" in text and "noise-only null" not in text
    assert_a_plain_sentence(text)


def test_a_detector_that_stamps_no_direction_is_refused_with_the_way_out(minute_rec, monkeypatch):
    original = dt._detect

    def stamping_nothing(detector):
        inner = original(detector)

        def detect(rec, **kwargs):
            found = inner(rec, **kwargs)
            found.provenance.pop("polarity", None)
            return found
        return detect

    monkeypatch.setattr(dt, "_detect", stamping_nothing)
    with pytest.raises(ValueError, match="Set Direction to Down or Up") as caught:
        dt.suggest_settings(_on_auto(minute_rec), _request(target_false_per_min=20.0))
    assert_a_plain_sentence(str(caught.value))
    assert "on the Detect tab" in str(caught.value)
    # with a direction given nobody has to vote, so the same detector is no obstacle
    dt.suggest_settings(minute_rec, _request(target_false_per_min=20.0))


# =============================================================================================
# 10./11. the target cannot be met; the form already meets it
# =============================================================================================
def _with_opposite_spikes(rec, n=30):
    """Transients of 30 sigma and 2 ms in the direction OPPOSITE to the events: a detector
    counts them as false events at every threshold on the ladder."""
    x = rec.data.copy()
    for start in np.random.default_rng(5).choice(np.arange(5000, rec.n - 5000, 100), size=n, replace=False):
        x[start:start + 40] -= rec.polarity * 30 * NOISE
    return dataclasses.replace(rec, data=x)


@pytest.mark.parametrize("module_id, form, strictest", [
    (dt.SCHMITT, SCHMITT_FORM, {"k_in": max(dt._SCHMITT_K_LADDER)}),
    (dt.CUSUM, CUSUM_FORM, {"cusum_k": max(dt._CUSUM_K_LADDER), "cusum_h": max(dt._CUSUM_H_LADDER)}),
], ids=["schmitt", "cusum"])
def test_an_unreachable_target_suggests_the_strictest_setting_and_says_so(module_id, form, strictest):
    s = dt.suggest_settings(_with_opposite_spikes(_recording(1)), dt.TuningRequest(
        module_id, form, target_false_per_min=1.0, seed=1))
    for key, value in strictest.items():
        assert s.suggested[key] == value
    assert not s.candidates["meets_target"].any() and int(s.candidates["chosen"].sum()) == 1
    assert s.false_suggested.per_min > 1.0
    assert s.notes[0].startswith("No setting tried keeps false events within 1 per minute")
    assert f"{_shown(s.false_suggested.per_min)} per minute" in s.notes[0]
    assert "target was not reached" in s.notes[0]
    if module_id == dt.CUSUM:
        # the CUSUM threshold's unit as the form spells it (a Detection tab box ends " σ·samples"),
        # in a note and in the copied summary alike
        text = dt.summary_text(s)
        assert "Threshold (h) 160 σ·samples" in s.notes[0]
        assert "Threshold (h): 28 σ·samples -> 160 σ·samples" in text
        assert not re.search(r"sigma[-·]samples", text)


def test_settings_that_are_already_the_best_are_left_alone(white_rec):
    form = {"k_in": 4.5, "k_out": 1.8, "merge_gap_s": 2e-3}
    s = dt.suggest_settings(white_rec, dt.TuningRequest(
        dt.SCHMITT, form, target_false_per_min=10.0, seed=1))
    assert s.changed == () and s.suggested == s.current
    assert s.false_suggested == s.false_current
    assert s.notes[0].startswith("The settings in the form already meet the target")
    assert s.recall_suggested.equals(s.recall_current)
    assert int(s.candidates["chosen"].sum()) == 1


# =============================================================================================
# 12. the plain-text summary
# =============================================================================================
def test_the_summary_holds_every_number_and_reads_as_sentences(white_schmitt, minute_schmitt):
    for s in (white_schmitt, minute_schmitt):
        text = dt.summary_text(s)
        for rate in (s.false_current, s.false_suggested):
            for value in (rate.noise_minutes, rate.per_min, rate.upper95_per_min):
                assert _shown(value) in text
            assert f"{rate.n_false} false events in" in text
        for key in s.current:
            assert dt._LABELS[key] in text
        assert f"{_shown(s.target_false_per_min)} per minute" in text and s.recording in text
        assert _shown(s.sigma) in text and f"Seed: {s.seed}" in text
        for table in (s.recall_current, s.recall_suggested):
            for row in table.itertuples():
                percent = 100.0 * row.n_found / row.n_planted
                assert f"{_shown(percent)} % ({row.n_found} of {row.n_planted})" in text
            for dwell in table["dwell_s"].unique():
                assert f"{_shown(dwell * 1e3)} ms" in text
            for depth_sigma in table["depth_sigma"].unique():
                assert f"{_shown(depth_sigma)} sigma" in text
        for value in (s.split_long_current, s.split_long_suggested):
            assert (f"{_shown(value * 100)} %" in text) or math.isnan(value)
        for note in s.notes:
            assert f"  - {note}" in text
        assert not re.search(r"\b(nan|None|inf)\b", text) and "{" not in text
        sentences = [line for line in text.splitlines() if line and not line.startswith("  ")
                     and not line.endswith(":")]
        assert sentences and all(line.endswith(".") for line in sentences), sentences


def test_the_summary_says_what_changed_and_what_did_not(white_schmitt):
    text = dt.summary_text(white_schmitt)
    for key in white_schmitt.changed:
        line = next(l for l in text.splitlines() if l.strip().startswith(dt._LABELS[key] + ":"))
        assert line.rstrip().endswith("(changed)")
    for key in set(white_schmitt.current) - set(white_schmitt.changed):
        line = next(l for l in text.splitlines() if l.strip().startswith(dt._LABELS[key] + ":"))
        assert "(changed)" not in line


def test_the_headline_quotes_what_the_form_gives_as_a_rate_not_a_count(white_schmitt):
    """The count for the settings now in the form stops once it is far over its allowance, so it
    can be a thousand events in ten seconds beside two in four minutes for the suggestion: a
    count of its own says nothing against those. A rate is comparable whatever it was counted on."""
    assert white_schmitt.changed and white_schmitt.false_suggested.n_false >= 0
    now = dt.FalseRate(n_false=1503, noise_minutes=1.0 / 6.0, per_min=1503 * 6.0, upper95_per_min=9100.0)
    s = dataclasses.replace(white_schmitt, false_current=now)
    headline = next(line for line in dt.summary_text(s).splitlines()
                    if line.startswith("Suggested for this recording"))
    assert headline.endswith(f"against {_shown(now.per_min)} per minute with the settings now in the form.")
    assert "1503" not in headline


# =============================================================================================
# the fields, the way the dialog reads them
# =============================================================================================
def test_the_fields_are_what_the_contract_says(white_schmitt):
    s = white_schmitt
    assert (s.module_id, s.recording, s.units, s.polarity) == (dt.SCHMITT, "synthetic", "pA", 1)
    assert s.sigma == pytest.approx(NOISE, rel=0.25) and s.target_false_per_min == 3.0
    assert list(s.current) == ["k_in", "k_out", "merge_gap_s"] == list(s.suggested)
    assert all(isinstance(v, float) for v in (*s.current.values(), *s.suggested.values()))
    assert set(s.changed) == {k for k in s.current if s.current[k] != s.suggested[k]}
    assert s.current["k_in"] == 5.0 and s.current["k_out"] == 2.0 and s.current["merge_gap_s"] == 0.0
    for rate in (s.false_current, s.false_suggested):
        assert rate.per_min == pytest.approx(rate.n_false / rate.noise_minutes)
        assert rate.upper95_per_min >= rate.per_min > -1
        assert rate.upper95_per_min == pytest.approx(dt.upper95_per_min(rate.n_false, rate.noise_minutes))
    for table in (s.recall_current, s.recall_suggested):
        assert list(table.columns) == list(dt.RECALL_COLUMNS) == [
            "dwell_s", "depth_sigma", "depth", "n_planted", "n_found", "n_split"]
        assert len(table) == 36 and (table["n_planted"] == 20).all()
        assert (table["n_found"] <= table["n_planted"]).all() and (table["n_split"] <= table["n_found"]).all()
        assert table["depth"].to_numpy() == pytest.approx(table["depth_sigma"].to_numpy() * s.sigma)
        assert list(table["depth_sigma"].unique()) == [2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
    assert s.candidates.columns.tolist() == [
        "k_in", "k_out", "merge_gap_s", "noise_minutes", "n_false", "false_per_min",
        "upper95_per_min", "meets_target", "mean_recall", "chosen"]
    assert int(s.candidates["chosen"].sum()) == 1
    chosen = s.candidates[s.candidates["chosen"]].iloc[0]
    assert (chosen["k_in"], chosen["k_out"], chosen["merge_gap_s"]) == tuple(s.suggested.values())
    assert chosen["mean_recall"] == pytest.approx(
        s.recall_suggested["n_found"].sum() / s.recall_suggested["n_planted"].sum())
    assert isinstance(s.notes, tuple) and all(isinstance(n, str) and n.endswith(".") for n in s.notes)
    assert any("rectangular steps" in n for n in s.notes)         # the planted-event caveat, every time
    assert s.seed == 1 and s.elapsed_s > 0


def test_the_two_recall_tables_are_on_one_grid(white_schmitt):
    """The window pivots them by (dwell, depth) side by side: same cells, same order, same count."""
    cells = ["dwell_s", "depth_sigma", "depth", "n_planted"]
    pd.testing.assert_frame_equal(white_schmitt.recall_current[cells], white_schmitt.recall_suggested[cells])


@pytest.mark.parametrize("module_id, form", [(dt.SCHMITT, SCHMITT_FORM), (dt.CUSUM, CUSUM_FORM)],
                         ids=["schmitt", "cusum"])
def test_what_the_form_has_off_reaches_the_detector_as_none_and_is_never_dropped(
        module_id, form, minute_rec, monkeypatch):
    """A Detect run hands the detector an explicit None for what is off. CUSUM reads a MISSING
    merge gap as its 0.5 ms default, so dropping the key would turn 'off' into 'on'."""
    seen = []
    original = dt._detect

    def spying(detector):
        inner = original(detector)

        def detect(rec, **kwargs):
            seen.append(dict(kwargs))
            return inner(rec, **kwargs)
        return detect

    monkeypatch.setattr(dt, "_detect", spying)
    off = {**form, "merge_gap_s": None, "max_dwell_s": None, "filter_cutoff_hz": None}
    s = dt.suggest_settings(minute_rec, dt.TuningRequest(module_id, off, 20.0, seed=3))
    assert len(seen) > 10
    assert "merge_gap_s" in seen[0] and seen[0]["merge_gap_s"] is None
    assert all("max_dwell_s" in k and k["max_dwell_s"] is None for k in seen)
    assert not any(k.get("filter_cutoff_hz") for k in seen)
    if module_id == dt.CUSUM:
        assert all("merge_gap_s" in k and k["merge_gap_s"] is None for k in seen)
    else:
        assert s.current["merge_gap_s"] == 0.0      # off is reported as 0.0; it may be suggested on


def test_a_schmitt_form_whose_min_dwell_already_is_the_shortest_event_is_left_alone(minute_rec):
    """When the form's Min dwell and the shortest event asked for are the same number, Min dwell
    is not one of Schmitt's keys: the three of the contract, and nothing about Min dwell."""
    s = dt.suggest_settings(minute_rec, dt.TuningRequest(
        dt.SCHMITT, {**SCHMITT_FORM, "min_dwell_s": 3e-4}, 20.0, shortest_dwell_s=3e-4, seed=3))
    assert list(s.current) == ["k_in", "k_out", "merge_gap_s"] == list(s.suggested)
    assert s.shortest_dwell_s == 3e-4 and s.recall_current["dwell_s"].min() == pytest.approx(3e-4)
    assert "min_dwell_s" not in s.candidates.columns


def test_a_schmitt_min_dwell_other_than_the_shortest_event_is_covered_and_measured_as_it_is(
        minute_rec, monkeypatch):
    """`detect_kwargs['min_dwell_s']` is the FORM's Min dwell, always. 'Now' (its false events
    and its planted events) is measured with exactly it, every candidate and the suggestion with
    the shortest event, and Min dwell becomes the fourth key: the form's value, then the shortest
    event."""
    seen = []
    original = dt._detect

    def spying(detector):
        inner = original(detector)

        def detect(rec, **kwargs):
            seen.append(kwargs["min_dwell_s"])
            return inner(rec, **kwargs)
        return detect

    monkeypatch.setattr(dt, "_detect", spying)
    s = dt.suggest_settings(minute_rec, dt.TuningRequest(
        dt.SCHMITT, {**SCHMITT_FORM, "min_dwell_s": 1e-4}, 20.0, shortest_dwell_s=5e-4, seed=3))
    assert list(s.current) == ["k_in", "k_out", "merge_gap_s", "min_dwell_s"] == list(s.suggested)
    assert s.current["min_dwell_s"] == 1e-4 and s.suggested["min_dwell_s"] == 5e-4
    assert "min_dwell_s" in s.changed and s.shortest_dwell_s == 5e-4
    assert set(seen) == {1e-4, 5e-4}
    # the table has one row for the settings now in the form, measured at the form's Min dwell,
    # and every other row at the shortest event
    form_rows = s.candidates[s.candidates["min_dwell_s"] == 1e-4]
    assert len(form_rows) == 1 and int(form_rows["n_false"].iloc[0]) == s.false_current.n_false
    assert set(s.candidates["min_dwell_s"]) == {1e-4, 5e-4}
    assert s.candidates.columns.tolist()[:4] == ["k_in", "k_out", "merge_gap_s", "min_dwell_s"]


def test_a_changed_min_dwell_alone_is_a_change_and_not_nothing_was_changed(minute_rec):
    """The form's thresholds are the most sensitive on the ladder and meet the (generous)
    target: the only thing the suggestion changes is Min dwell, so it must not read as
    'nothing was changed' and must offer the key."""
    form = {"k_in": 2.0, "k_out": 0.8, "merge_gap_s": max(dt._MERGE_LADDER_S)}   # nothing to raise
    s = dt.suggest_settings(minute_rec, dt.TuningRequest(
        dt.SCHMITT, form, 1e6, shortest_dwell_s=3e-4, seed=3))
    assert s.changed == ("min_dwell_s",)
    assert (s.suggested["k_in"], s.suggested["k_out"]) == (2.0, 0.8)
    assert s.current["min_dwell_s"] == pytest.approx(2e-5) and s.suggested["min_dwell_s"] == 3e-4
    assert not any("nothing was changed" in n or n.startswith("The settings in the form already")
                   for n in s.notes)
    text = dt.summary_text(s)
    assert "nothing was changed" not in text
    assert any(line.rstrip().endswith("(changed)") and line.strip().startswith("Min dwell:")
               for line in text.splitlines())


def test_a_recording_whose_noise_level_changes_says_each_stretch_was_judged_by_its_own(minute_rec, minute_schmitt):
    """A Detect run measures its noise level once on the whole recording; the study measures it
    on each stretch it is handed, which flatters a recording whose noise level moves."""
    x = minute_rec.data.copy()
    cut = int(10 * FS)                                        # the first piece is 10 s long
    x[cut:] += np.random.default_rng(1).normal(0.0, 26.0, x.size - cut).astype(np.float32)
    s = dt.suggest_settings(minute_rec.with_current(x), dt.TuningRequest(
        dt.SCHMITT, SCHMITT_FORM, 20.0, seed=3))
    note = next(n for n in s.notes if "noise level differs" in n)
    assert "by a factor of 1.9" in note or "by a factor of 2" in note
    assert "Detect run uses one level" in note
    assert not any("noise level differs" in n for n in minute_schmitt.notes)


def test_a_short_cusum_recording_says_how_little_noise_it_measured_and_what_that_allows():
    rec = _recording(9, minutes=0.5)
    request = dt.TuningRequest(
        dt.CUSUM,
        {**CUSUM_FORM, "baseline": np.zeros(rec.n), "exclude_regions": [(0.0, 1.0)], "polarity": -1},
        target_false_per_min=1.0, seed=1)
    s = dt.suggest_settings(rec, request)
    assert s.false_suggested.noise_minutes == pytest.approx(0.5, abs=0.01) and s.polarity == 1
    short = next(n for n in s.notes if "noise measured here is" in n)
    assert "0.5 min" in short and "4.0 min that 1 false event per minute needs" in short
    counted = s.false_suggested.noise_minutes      # the 0.5 min less the spans left out
    assert f"as high as {_shown(dt.upper95_per_min(0, counted))} per minute" in short
    assert not any("surrogate" in n.lower() for n in s.notes)
    assert any("precomputed baseline or excluded regions" in n for n in s.notes)


# =============================================================================================
# a recording too short for its target: the count rests on the recording alone, and says so
# =============================================================================================
@pytest.fixture(scope="module")
def short_white():
    return _recording(11, minutes=2 / 3, per_min=60)


@pytest.fixture(scope="module", params=[dt.SCHMITT, dt.CUSUM], ids=["schmitt", "cusum"])
def short_suggestion(request, short_white):
    form = SCHMITT_FORM if request.param == dt.SCHMITT else CUSUM_FORM
    return dt.suggest_settings(
        short_white, dt.TuningRequest(request.param, form, target_false_per_min=1.0, seed=1))


def test_a_short_recording_is_counted_on_its_own_minutes_and_no_others(short_suggestion, short_white):
    """Surrogates of the noise (`truth.aaft_surrogate`) are permutations of the recording's own
    samples: pooled with it they added minutes and no evidence, and made 40 s of data read as
    4 minutes. Every count, bound and allowance now rests on the recording's own minutes."""
    s, minutes = short_suggestion, short_white.n / short_white.sample_rate_hz / 60.0
    for rate in (s.false_current, s.false_suggested):
        assert rate.noise_minutes <= minutes + 1e-9
    assert s.candidates["noise_minutes"].max() <= minutes + 1e-9
    assert s.false_suggested.noise_minutes == pytest.approx(minutes, abs=0.01)
    if s.candidates.loc[s.candidates["chosen"], "meets_target"].iloc[0]:
        assert s.false_suggested.n_false <= math.floor(1.0 * s.false_suggested.noise_minutes)
    assert s.false_suggested.upper95_per_min == pytest.approx(
        dt.upper95_per_min(s.false_suggested.n_false, s.false_suggested.noise_minutes))


def test_a_short_recording_says_the_bench_is_short_for_either_detector(short_suggestion, short_white):
    s = short_suggestion
    minutes = short_white.n / short_white.sample_rate_hz / 60.0
    counted = s.candidates["noise_minutes"].max()   # the recording less the spans left out
    assert counted < minutes
    short = next(n for n in s.notes if "noise measured here is" in n)
    assert f"{counted:.1f} min, shorter than the 4.0 min that 1 false event per minute needs" in short
    assert f"as high as {_shown(dt.upper95_per_min(0, counted))} per minute (95 % bound)" in short
    assert not any("surrogate" in n.lower() for n in s.notes)


def test_a_long_enough_recording_is_not_called_short(white_schmitt):
    assert white_schmitt.false_suggested.noise_minutes <= 2.0 + 1e-9
    assert not any("noise measured here is" in n for n in white_schmitt.notes)


@pytest.mark.parametrize("seconds, minutes_wanted", [
    (300.5, 4.0), (121.0, 2.0), (60.0, 4.0), (45.0, 4.0), (480.0, 4.0), (1300.0, 8.0)])
def test_a_recording_that_is_not_a_whole_number_of_minutes_gets_the_minutes_it_has(seconds, minutes_wanted):
    """Equal pieces of at most a minute: 300.5 s is six of 50.08 s, and taking ceil(4 min / 60 s)
    = 4 of them measured 3.34 min of a recording that holds more than the 4 a target of 1
    needs, and then said the recording was short."""
    rec = truth.SynthRecording(data=np.zeros(int(seconds * FS), np.float32), sample_rate_hz=FS, polarity=1)
    study = dt._Study(rec, dt.TuningRequest(dt.SCHMITT, SCHMITT_FORM), None)
    spans = study.spans(minutes_wanted)
    got = sum(b - a for a, b in spans) / FS / 60.0
    assert got >= min(minutes_wanted, seconds / 60.0) - 1e-9
    assert got <= seconds / 60.0 + 1e-9
    assert got < minutes_wanted + 1.0                         # not wasteful: under one piece too many
    assert all(a < b for a, b in spans) and all(x[1] <= y[0] for x, y in zip(spans, spans[1:]))


# =============================================================================================
# the machinery the answer stands on
# =============================================================================================
@pytest.mark.parametrize("detector, kwargs", [
    (detect_events, {"k_in": 4.0, "k_out": 1.6}),
    (detect_events_cusum, {"cusum_k": 1.0, "cusum_h": 14.0, "min_dwell_s": 2e-4}),
], ids=["schmitt", "cusum"])
def test_handing_the_detector_a_filtered_trace_finds_what_its_own_low_pass_finds(detector, kwargs):
    """The study filters each piece once and hands the detector no cutoff (with a low-pass in
    the kwargs every detection filtered and re-estimated the baseline again: 3-4 times slower).
    That is the same measurement only if the detector does nothing with the cutoff but filter:
    same event bounds, event for event. (CUSUM with ``cusum_edges`` not classic also reads the
    cutoff, for the guard of its edge rules: the one exception, named in `_split_lowpass`. The
    kwargs here leave the edges Classic.)"""
    rec = _recording(3, minutes=0.5, pink=0.3, per_min=120, dwell=(1e-3, 6e-3), depth_sigma=(3.0, 8.0))
    low = {"filter_cutoff_hz": 4000.0, "filter_order": 8, "filter_kind": "bessel"}
    own = truth._detect(detector)(rec, **kwargs, **low).df
    filtered = rec.with_current(lowpass(rec.data, FS, 4000.0, order=8, kind="bessel"))
    given = truth._detect(detector)(filtered, **kwargs).df
    assert len(own) > 5
    np.testing.assert_array_equal(own["start_idx"].to_numpy(), given["start_idx"].to_numpy())
    np.testing.assert_array_equal(own["end_idx"].to_numpy(), given["end_idx"].to_numpy())


def test_the_poisson_upper_bound_matches_the_textbook_values():
    # one-sided 95 %: 3.00 events for none seen, 4.74 for one, 9.15 for four (per minute of noise)
    assert dt.upper95_per_min(0, 1.0) == pytest.approx(2.9957, abs=1e-3)
    assert dt.upper95_per_min(1, 1.0) == pytest.approx(4.7439, abs=1e-3)
    assert dt.upper95_per_min(4, 2.0) == pytest.approx(9.1535 / 2.0, abs=1e-3)


def _planted(starts, lengths, dwell_idx, depth_idx):
    return dt._Planted(
        data=np.zeros(1), baseline=np.zeros(1), starts=np.asarray(starts, dtype=np.int64),
        lengths=np.asarray(lengths, dtype=np.int64), dwell_idx=np.asarray(dwell_idx),
        depth_idx=np.asarray(depth_idx), dwells_s=np.array([1e-3, 5e-3]),
        depths_sigma=np.array([2.0, 5.0]), depths=np.array([30.0, 75.0]))


def test_scoring_counts_overlap_and_splits_per_cell():
    # four planted events [100,200) [300,400) [500,600) [700,800), one per cell
    planted = _planted([100, 300, 500, 700], [100] * 4, [0, 0, 1, 1], [0, 1, 0, 1])
    found = pd.DataFrame({"start_idx": [90, 310, 330, 380, 900], "end_idx": [150, 320, 350, 450, 950],
                          "accepted": True})
    table = dt._score(found, planted)
    assert list(table.columns) == list(dt.RECALL_COLUMNS) and len(table) == 4
    by_cell = {(r.dwell_s, r.depth_sigma): (r.n_planted, r.n_found, r.n_split) for r in table.itertuples()}
    assert by_cell[(1e-3, 2.0)] == (1, 1, 0)      # event 1: one row overlaps it
    assert by_cell[(1e-3, 5.0)] == (1, 1, 1)      # event 2: three rows inside it, so split
    assert by_cell[(5e-3, 2.0)] == (1, 0, 0)      # events 3 and 4: nothing
    assert by_cell[(5e-3, 5.0)] == (1, 0, 0)
    # a detection that only touches the edge sample does not count: [200,300) abuts event 1
    edge = dt._score(pd.DataFrame({"start_idx": [200], "end_idx": [300], "accepted": [True]}), planted)
    assert int(edge["n_found"].sum()) == 0
    none = pd.DataFrame({"start_idx": [], "end_idx": [], "accepted": []})
    assert dt._score(none, planted)["n_found"].sum() == 0


def test_a_row_a_detect_run_would_not_accept_is_not_a_find_and_not_a_piece():
    planted = _planted([100, 300, 500, 700], [100] * 4, [0, 0, 1, 1], [0, 1, 0, 1])
    found = pd.DataFrame({
        "start_idx": [95, 295, 305, 495], "end_idx": [205, 301, 399, 605],
        "accepted": [False, True, True, True]})          # the first is over Max dwell, say
    by_cell = {(r.dwell_s, r.depth_sigma): (r.n_planted, r.n_found, r.n_split)
               for r in dt._score(found, planted).itertuples()}
    assert by_cell[(1e-3, 2.0)] == (1, 0, 0)      # only a rejected row overlaps it: not found
    assert by_cell[(1e-3, 5.0)] == (1, 1, 1)      # two accepted rows: found, in pieces
    assert by_cell[(5e-3, 2.0)] == (1, 1, 0)
    assert by_cell[(5e-3, 5.0)] == (1, 0, 0)
    # a rejected row beside an accepted one is not a piece either
    both = pd.DataFrame({"start_idx": [95, 150], "end_idx": [149, 205], "accepted": [True, False]})
    cell = dt._score(both, planted).set_index(["dwell_s", "depth_sigma"]).loc[(1e-3, 2.0)]
    assert (cell["n_found"], cell["n_split"]) == (1, 0)


def test_a_false_event_is_every_row_even_one_a_detect_run_would_reject(minute_rec):
    """The planted events are found only through accepted rows, the false events are every row:
    a noise firing longer than Max dwell is still a firing, and counting it can only make a
    suggestion stricter."""
    study = dt._Study(_with_opposite_spikes(minute_rec, n=30), dt.TuningRequest(
        dt.SCHMITT, {**SCHMITT_FORM, "max_dwell_s": 1e-3}, 20.0, seed=1), None)
    study.build_pieces(1.0)
    study.measure_sigma()
    full = study.candidate(k_in=6.0, k_out=2.4)
    rows = [study.run(p.mirror, p.baseline, full).df for p in study.pieces]
    rejected = sum(int((~df["accepted"]).sum()) for df in rows)
    assert rejected >= 25, "premise: the 2 ms transients are over a Max dwell of 1 ms and not accepted"
    assert study.false_events(full, give_up_above=10**9).n_false >= 28     # all 30, bar a few by an event


def test_with_max_dwell_set_the_long_planted_events_read_as_not_found(minute_rec):
    """Rows over Max dwell come back flagged and not accepted, and a user who keeps accepted
    events does not have them: the long, deep columns must not read as found (before, any row
    that overlapped an event counted)."""
    s = dt.suggest_settings(minute_rec, dt.TuningRequest(
        dt.SCHMITT, {**SCHMITT_FORM, "max_dwell_s": 5e-3}, 20.0, shortest_dwell_s=1e-3, seed=3))
    for table in (s.recall_current, s.recall_suggested):
        deep = table[table["depth_sigma"] >= 7.0]
        assert deep[deep["dwell_s"] > 8e-3]["n_found"].sum() == 0
        assert deep[deep["dwell_s"] < 4e-3]["n_found"].sum() > 0.8 * deep[deep["dwell_s"] < 4e-3]["n_planted"].sum()


def test_split_long_counts_only_the_long_found_events():
    table = pd.DataFrame({
        "dwell_s": [1e-3, 1e-3, 6e-3, 2e-2], "depth_sigma": [2.0, 5.0, 2.0, 2.0],
        "depth": [1.0] * 4, "n_planted": [20] * 4, "n_found": [10, 20, 8, 12], "n_split": [9, 9, 2, 3]})
    assert dt._split_long(table) == pytest.approx(5 / 20)
    assert math.isnan(dt._split_long(table[table["dwell_s"] < 5e-3]))


@pytest.fixture(scope="module")
def tiny_study():
    rec = _recording(4, minutes=0.5, per_min=120)
    request = dt.TuningRequest(dt.SCHMITT, {**SCHMITT_FORM, "filter_cutoff_hz": 4000.0}, 5.0, seed=4)
    study = dt._Study(rec, request, None)
    study.build_pieces(1.0)
    study.measure_sigma()
    return study


def test_the_mirror_piece_has_the_noise_level_of_the_real_piece(tiny_study):
    """The false-event count is made at the threshold in picoamps the real run would apply,
    which is only so if the turned-over trace has the very same MAD (events and all)."""
    for piece in tiny_study.pieces:
        real = noise_rms(piece.data.astype(np.float64) - piece.baseline)
        mirrored = noise_rms(piece.mirror.astype(np.float64) - piece.baseline)
        assert mirrored == pytest.approx(real, rel=1e-4)
        np.testing.assert_allclose(piece.mirror + piece.data, 2 * piece.baseline, atol=1e-2)


def test_stopping_early_never_changes_whether_a_setting_meets_the_allowance(tiny_study):
    """A count only grows, so a count that has passed the allowance has failed for good: the
    early exit may report fewer minutes, never a different verdict."""
    for k_in in (3.0, 3.5, 4.0, 5.0):
        full = tiny_study.candidate(k_in=k_in, k_out=0.4 * k_in)
        whole = tiny_study.false_events(full, give_up_above=10**9)
        for allowance in (0, 2, 10, 200):
            early = tiny_study.false_events(full, give_up_above=allowance)
            assert (early.n_false <= allowance) == (whole.n_false <= allowance)
            assert early.noise_minutes <= whole.noise_minutes + 1e-12


def test_the_first_piece_is_a_short_screen(tiny_study):
    assert tiny_study.pieces[0].minutes == pytest.approx(10.0 / 60.0, rel=1e-3)
    assert sum(p.minutes for p in tiny_study.pieces) == pytest.approx(0.5, rel=1e-3)


def test_nothing_the_caller_handed_in_is_changed(white_rec):
    before = white_rec.data.copy()
    kwargs = {**SCHMITT_FORM, "filter_cutoff_hz": 4000.0}
    request = dt.TuningRequest(dt.SCHMITT, kwargs, target_false_per_min=20.0, seed=1)
    dt.suggest_settings(white_rec, request)
    np.testing.assert_array_equal(white_rec.data, before)
    assert dict(request.detect_kwargs) == kwargs


# =============================================================================================
# stages that ring: the lobes beside a deep event are not noise
# =============================================================================================
def test_the_guard_spans_are_the_events_padded_clipped_and_merged():
    events = pd.DataFrame({"start_idx": [100, 130, 1000, 5], "end_idx": [120, 150, 1010, 8]})
    starts, stops = dt._guard_spans(events, n=1030, pad=20)
    # (5, 8) -> [0, 28) clipped at the start; (100, 120) and (130, 150) -> [80, 140) and
    # [110, 170), which overlap and merge; (1000, 1010) -> [980, 1030) clipped at the end
    assert starts.tolist() == [0, 80, 980] and stops.tolist() == [28, 170, 1030]
    assert [a.dtype for a in (starts, stops)] == [np.int64, np.int64]
    empty = dt._guard_spans(events.iloc[:0], n=1030, pad=20)
    assert empty[0].size == 0 and empty[1].size == 0


def test_a_detection_that_touches_a_guarded_span_is_not_counted():
    guard = (np.array([0, 80, 980]), np.array([28, 170, 1030]))
    rows = pd.DataFrame({"start_idx": [10, 28, 60, 170, 200, 1020],
                         "end_idx": [20, 60, 85, 200, 300, 1100]})
    # inside the first span, abutting it, overlapping the second, abutting it, clear, overlapping
    assert dt._outside_the_guard(rows, guard) == 3
    assert dt._outside_the_guard(rows, (np.zeros(0, np.int64), np.zeros(0, np.int64))) == 6
    assert dt._outside_the_guard(rows.iloc[:0], guard) == 0


def _smoothed_recording(*, with_events: bool):
    """White noise, with or without deep, long events (the same noise either way), through the
    Savitzky-Golay smoother of the Preprocess chain at its default 1 ms window: the noise comes
    down to a third and the smoother leaves a lobe of the opposite sign beside every event."""
    from nanoscope.analysis.modules import preprocess_for_detection
    rec = _recording(13, minutes=1.0, per_min=100 if with_events else 0,
                     dwell=(3e-3, 2e-2), depth_sigma=(20.0, 40.0))
    return rec.with_current(preprocess_for_detection(rec.data, FS, {"savgol_enabled": True}))


def test_the_lobes_a_smoother_leaves_beside_deep_events_do_not_make_the_target_unreachable():
    """Before the guard, the opposite-direction count at Schmitt start 5 sigma behind the
    smoother was 2 on the noise alone and 321 with the events (probe p12_ringing.py, 3 min at
    50 kHz): the events' own lobes were counted as false events and the target could not be
    met. The same noise without the events is the reference."""
    request = dt.TuningRequest(dt.SCHMITT, SCHMITT_FORM, target_false_per_min=5.0, seed=1)
    with_events = dt.suggest_settings(_smoothed_recording(with_events=True), request)
    noise_only = dt.suggest_settings(_smoothed_recording(with_events=False), request)
    chosen = with_events.candidates[with_events.candidates["chosen"]].iloc[0]
    assert bool(chosen["meets_target"]), with_events.notes[0]
    assert with_events.suggested["k_in"] < max(dt._SCHMITT_K_LADDER)
    assert with_events.suggested["k_in"] <= noise_only.suggested["k_in"] + 1.0


def test_the_guard_hides_only_what_lies_beside_an_event(tiny_study):
    """On a recording with no ringing the guard takes out the detections that fall in the 2 ms
    around the deep events and no others, and those are few: about the share of the recording
    it covers."""
    assert 0.0 < tiny_study.guarded_share < 0.05
    gone_total = counted_total = 0
    for k_in in (3.0, 3.5, 4.0):
        full = tiny_study.candidate(k_in=k_in, k_out=0.4 * k_in)
        guarded = tiny_study.false_events(full, give_up_above=10**9)
        saved = tiny_study.pieces
        tiny_study.pieces = [dataclasses.replace(p, guard=(np.zeros(0, np.int64),) * 2) for p in saved]
        try:
            raw = tiny_study.false_events(full, give_up_above=10**9)
        finally:
            tiny_study.pieces = saved
        # the guarded time is not searched, so it is not among the minutes counted on either
        assert guarded.noise_minutes == pytest.approx(
            raw.noise_minutes * (1.0 - tiny_study.guarded_share))
        assert 0 <= raw.n_false - guarded.n_false
        gone_total += raw.n_false - guarded.n_false
        counted_total += raw.n_false
    assert gone_total <= 0.1 * counted_total + 2, (gone_total, counted_total)


def test_the_counting_note_says_what_the_guard_left_out(white_schmitt):
    note = next(n for n in white_schmitt.notes if n.startswith("False events were counted"))
    assert "within 2 ms of the deepest events" in note and "% of the recording" in note
    assert "left out" in note and "overshoot the baseline" in note
    # the assumption is said before the guard, so "That assumes" points at the counting
    assert note.index("That assumes the noise") < note.index("Detections within 2 ms")
    assert_a_plain_sentence(note)


@pytest.mark.parametrize("k_out, ratio", [(0.8, 0.16), (2.0, 0.4), (3.5, 0.7)],
                         ids=["under 1 sigma", "default", "high"])
def test_every_rung_keeps_the_users_k_out_to_k_in_ratio_below_the_start_threshold(k_out, ratio):
    """A k_out under 1 sigma was raised to 1.0 on every rung but the form's own (the ratio then
    changed with the rung), and an End threshold must stay below the Start threshold."""
    rec = truth.SynthRecording(data=np.zeros(5000, np.float32), sample_rate_hz=FS, polarity=1)
    study = dt._Study(rec, dt.TuningRequest(dt.SCHMITT, {"k_in": 5.0, "k_out": k_out}), None)
    ladder = study.schmitt_ladder()
    assert [r["k_in"] for r in ladder] == sorted({*dt._SCHMITT_K_LADDER, 5.0})
    for rung in ladder:
        assert rung["k_out"] < rung["k_in"]
        assert rung["k_out"] == pytest.approx(min(ratio * rung["k_in"], rung["k_in"] - 0.1), abs=0.006)


@pytest.mark.parametrize("module_id, form, thresholds, says, never", [
    (dt.SCHMITT, SCHMITT_FORM, {"k_in": 4.5, "k_out": 1.8}, "low-pass", None),
    (dt.CUSUM, CUSUM_FORM, {"cusum_k": 0.75, "cusum_h": 28.0}, "Merge gap", "low-pass"),
], ids=["schmitt", "cusum"])
def test_the_split_note_recommends_only_what_helps_that_detector(module_id, form, thresholds, says, never):
    """A low-pass makes CUSUM fire more on slow wobbles (the module's own CUSUM note says so),
    so it is no remedy for events that come back in pieces there; Merge gap is."""
    study = dt._Study(_recording(4, minutes=0.5, per_min=120),
                      dt.TuningRequest(module_id, form, 5.0, seed=4), None)
    study.build_pieces(1.0)
    study.measure_sigma()
    chosen = dt._Tried(study.candidate(**thresholds), dt.FalseRate(1, 4.0, 0.25, 1.2), meets=True)
    out = dt._Outcome([chosen], chosen, None, _split_table(1), _split_table(1))
    notes = dt._notes(study, out, tuple(thresholds)[:1], chosen.rate, 0.25)
    note = next(n for n in notes if n.startswith("Events of 5 ms or longer still split"))
    assert "in 25 % of cases" in note and says in note
    if never:
        assert never not in note.lower()
    assert_a_plain_sentence(note)
