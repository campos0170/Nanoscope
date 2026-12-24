"""S11-11: a coarsely digitised recording under Direction: Auto gave an upside-down table.

With more than half the samples on one value the direction vote measures nothing and answers +1,
which for downward blockades puts the masked baseline on the blockade level: the accepted rows were
the open-pore stretches between the blockades. The same trace with the direction given is refused
for its zero noise, and Auto no longer measures it either: it says that it cannot tell the
direction (test_s11r_coarse_recordings_ask_for_the_direction.py). Both name the low-pass.
"""

from __future__ import annotations

import numpy as np
import pytest

from nanoscope.analysis.baseline import BaselineConfig
from nanoscope.analysis.detect import detect_events
from nanoscope.analysis.detect_cusum import detect_events_cusum

FS = 50_000.0
N = 200_000
I0, DEPTH, LENGTH = 1000.0, 100.0, 100
STARTS = np.linspace(10_000, 190_000, 40).astype(int)
DETECTORS = [detect_events, detect_events_cusum]


def _trace(noise_steps: float) -> np.ndarray:
    """40 downward blockades on a trace digitised to whole units."""
    rng = np.random.default_rng(0)
    x = np.full(N, I0) + rng.normal(0.0, noise_steps, N)
    for s in STARTS:
        x[s:s + LENGTH] -= DEPTH
    return np.round(x).astype(np.float32)


@pytest.mark.parametrize("detect", DETECTORS)
@pytest.mark.parametrize("noise_steps", [0.3, 0.5, 0.7])
def test_auto_is_refused_as_a_given_direction_is(detect, noise_steps):
    x = _trace(noise_steps)
    for polarity, why in ((-1, "no measurable noise"), (None, "cannot be measured on this")):
        with pytest.raises(ValueError, match=f"{why}.*enable Low-pass on the Preprocess tab"):
            detect(x, FS, polarity=polarity)


@pytest.mark.parametrize("detect", DETECTORS)
def test_one_step_more_noise_finds_the_blockades(detect):
    df, prov = detect(_trace(1.2), FS)
    assert prov["polarity"] == -1
    assert int(df["accepted"].sum()) >= 30
    assert df.loc[df["accepted"], "baseline_pA"].median() == pytest.approx(I0, abs=1.0)


@pytest.mark.parametrize("detect", DETECTORS)
def test_a_baseline_that_takes_no_side_still_runs_on_auto(detect):
    """The Savitzky-Golay baseline does not use the vote, and finds these events."""
    df, prov = detect(_trace(0.5), FS, baseline_config=BaselineConfig(method="savgol", window_s=0.2))
    assert prov["polarity"] == -1
    assert int(df["accepted"].sum()) >= 30


@pytest.mark.parametrize("detect", DETECTORS)
def test_a_low_pass_that_smooths_the_steps_lets_auto_run(detect):
    df, prov = detect(_trace(0.5), FS, filter_cutoff_hz=5_000.0)
    assert prov["polarity"] == -1
    assert int(df["accepted"].sum()) >= 30
