"""S11-45: a channel that holds a few exact levels is a signal, not a dead channel.

detect_dead took the smallest gap between two values for the ADC step, so a noise-free I-V
staircase (-100 to +100 mV in 20 mV steps), a polarity flip or an idealised current sat "within
8 steps of zero" and opened as "no signal": the voltage hidden and I-V disabled, a current
channel locked out of Detect.
"""
from __future__ import annotations

import numpy as np
import pytest

from nanoscope.core.types import detect_dead
from nanoscope.io.base import open_document


def _held(levels, per_level):
    return np.repeat(np.asarray(levels, np.float32), per_level)


def _idealised(n, every, width):
    """A noise-free open pore at 100 pA with a blockade to 60 pA every ``every`` samples."""
    x = np.full(n, 100.0, np.float32)
    for start in range(every // 2, n - width, every):
        x[start:start + width] = 60.0
    return x


@pytest.mark.parametrize("x", [
    pytest.param(_held(range(-100, 101, 20), 400), id="staircase"),
    pytest.param(_held([100, -100] * 3, 400), id="polarity-flip"),
    pytest.param(_idealised(20_000, 480, 20), id="idealised-current"),
    pytest.param(_idealised(3_000_000, 5_000, 100), id="long-recording"),
    # one probe sample per half period: only neighbouring samples show the levels are held
    pytest.param(np.tile(_held([100, -100], 150), 10_000), id="long-square-wave"),
])
def test_a_channel_that_holds_its_levels_is_live(x):
    assert detect_dead(x) == (False, None)


def test_adc_noise_around_zero_stays_dead():
    codes = np.random.default_rng(0).integers(-5, 6, 100_000)     # the ABF IN13 shape
    dead, why = detect_dead((codes * 3.05e-4).astype(np.float32))
    assert dead and why.startswith("no signal:"), why


def test_a_quiet_channel_that_only_flickers_stays_dead():
    x = np.zeros(100_000, np.float32)
    x[np.random.default_rng(0).choice(x.size, 1_000, replace=False)] = 3.05e-4
    assert detect_dead(x)[0]


def test_a_stepped_voltage_column_opens_as_a_live_channel(tmp_path):
    volts = np.repeat(np.arange(-100, 101, 20), 400)
    amps = volts * 2.5 + np.random.default_rng(1).normal(0.0, 3.0, volts.size)
    path = tmp_path / "iv_staircase.csv"
    path.write_text("time_s,current,voltage\n" + "".join(
        f"{i * 1e-4:.4f},{amps[i]:.3f},{volts[i]:.1f}\n" for i in range(volts.size)),
        encoding="utf-8")

    channels = open_document(path).meta.channels

    assert [c.is_dead for c in channels] == [False, False], [c.dead_reason for c in channels]
