"""Suggest settings judges "is this enough noise for the limit" on the minutes it counted on, which
leave out what lies beside deep events, and says which of the two made them fall short."""
from __future__ import annotations

import copy
import types

import numpy as np

import nanoscope  # noqa: F401  -> runs bootstrap.py (import-order discipline)
from nanoscope.analysis import detector_tuning as dt
from nanoscope.analysis import truth

FS = 10_000.0


def _recording(seconds: float, every: int) -> truth.SynthRecording:
    """White noise with a 12-sigma event of 1 ms every `every` samples."""
    n = int(seconds * FS)
    x = 100.0 + np.random.default_rng(5).normal(0.0, 1.0, n)
    for start in range(100, n - 100, every):
        x[start:start + 10] -= 12.0
    return truth.SynthRecording(data=x.astype(np.float32), sample_rate_hz=FS, polarity=-1)


def _suggest(rec: truth.SynthRecording) -> dt.SettingsSuggestion:
    # a limit of 4 per minute needs 1 minute of noise, and a 3-minute recording has that
    return dt.suggest_settings(rec, dt.TuningRequest(dt.SCHMITT, {}, 4.0, seed=1))


def _about_minutes(notes) -> list[str]:
    return [n for n in notes if "min that" in n or "min of noise to resolve" in n]


def test_a_count_cut_short_by_the_events_says_so_and_why():
    s = _suggest(_recording(180.0, every=80))        # 1 min is taken, over half of it left out
    counted = s.false_suggested.noise_minutes
    assert counted < 0.9
    [said] = _about_minutes(s.notes)
    assert said.startswith(f"The noise counted here is {counted:.1f} min, shorter than the 1.0 "
                           "min that 4 false events per minute needs, because another ")
    assert "min lay within 2 ms of deep events and was left out" in said
    assert f"as high as {dt._num(dt.upper95_per_min(0, counted))} per minute (95 % bound)" in said


def test_a_recording_a_little_short_also_names_the_time_left_out():
    s = _suggest(_recording(57.0, every=80))         # 0.95 of the 1.0 min, over half of it left out
    counted = s.false_suggested.noise_minutes
    assert counted < 0.5
    [said] = _about_minutes(s.notes)
    assert said.startswith(f"The noise measured here is {counted:.1f} min, shorter than the 1.0 "
                           "min that 4 false events per minute needs, and another ")
    assert "min lay within 2 ms of deep events and was left out. With no false event" in said


def test_nothing_is_said_when_little_is_left_out():
    s = _suggest(_recording(180.0, every=20_000))    # an event every 2 s
    assert s.false_suggested.noise_minutes < 1.0, "some time is left out"
    assert _about_minutes(s.notes) == []


def test_a_limit_past_the_bench_names_what_was_left_out_of_it():
    """The cap on the bench is one reason for too little noise; the events can be a second."""
    study = dt._Study(_recording(30.0, every=800), dt.TuningRequest(dt.SCHMITT, {}, 0.1, seed=1),
                      None)
    study.build_pieces(0.5)
    study.measure_sigma()

    class _Held(type(study)):
        minutes = property(lambda self: 3.0)
        guarded_minutes = property(lambda self: 5.2)

    held = copy.copy(study)
    held.__class__ = _Held
    chosen = dt._Tried({**study.now}, dt.FalseRate(0, 3.0, 0.0, 1.0), meets=True)
    table = types.SimpleNamespace()
    out = dt._Outcome([chosen], chosen, None, table, table)
    [said] = _about_minutes(dt._notes(held, out, ("k_in",), chosen.rate, 0.0))
    assert said == (
        "A limit of 0.1 false events per minute needs about 40 min of noise to resolve; 3.0 min "
        "was measured (about 8 min is the most this tool takes, and 5.2 min of what it took lay "
        "within 2 ms of deep events and was left out), so no setting can be shown to be below "
        f"{dt._num(dt.upper95_per_min(0, 3.0))} per minute.")
