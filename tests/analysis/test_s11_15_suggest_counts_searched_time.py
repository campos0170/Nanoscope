"""S11-15: Suggest settings divided its false-event count by time it had not counted.

Detections within 2 ms of the deep events are left out of the count, so that time was not
searched; the rate, its 95 % bound, the minutes shown and the pass/fail used all of it.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from nanoscope.analysis import detector_tuning as dt
from nanoscope.analysis import truth

FS = 50_000.0
SECONDS = 30.0


def _recording(spacing: int, first: int = 300):
    """12-sigma events of 1 ms every `spacing` samples on white noise."""
    rng = np.random.default_rng(5)
    n = int(SECONDS * FS)
    x = np.full(n, 100.0) + rng.normal(0.0, 1.0, n)
    for s in range(first, n, spacing):
        x[s:s + 50] -= 12.0
    return truth.SynthRecording(data=x.astype(np.float32), sample_rate_hz=FS, polarity=-1)


def _request():
    return dt.TuningRequest(dt.SCHMITT, {}, target_false_per_min=1.0, seed=1)


def test_the_count_is_divided_by_the_time_it_was_made_on():
    s = dt.suggest_settings(_recording(2500), _request())       # 20 events a second
    note = next(n for n in s.notes if n.startswith("False events were counted"))
    share = float(re.search(r"([\d.]+) % of the recording\) were left out", note).group(1)) / 100.0
    assert share == pytest.approx(0.10, abs=0.01), note
    searched = SECONDS / 60.0 * (1.0 - share)
    for rate in (s.false_current, s.false_suggested):
        assert rate.noise_minutes == pytest.approx(searched, rel=0.005)
        assert rate.upper95_per_min == pytest.approx(dt.upper95_per_min(rate.n_false, searched),
                                                     rel=0.005)
    assert s.candidates["noise_minutes"].max() == pytest.approx(searched, rel=0.005)
    assert f"on this recording itself ({s.false_suggested.noise_minutes:.1f} min)" in note


def test_a_recording_with_nothing_left_to_count_on_is_refused_in_a_sentence():
    """An event of 1 ms every 4 ms: every sample lies within 2 ms of one."""
    with pytest.raises(ValueError, match="no noise left to count false events on"):
        dt.suggest_settings(_recording(200, first=50), _request())
