"""S11-44 -- a trace figure does not call an undeclared unit pA.

The Summary tab and the Noise page say "units unknown" for a recording that declares no unit; the
report trace figure labelled its current "(pA)".
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from nanoscope.core.document import CalibratedChannel, XAxis
from nanoscope.core.types import ChannelInfo, ChannelKind
from nanoscope.plot import figures

FS = 100_000.0


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


@pytest.mark.parametrize(("declared", "label"), [("", "current (units unknown)"),
                                                 ("nA", "current (nA)"),
                                                 ("pA", "current (pA)")])
def test_the_trace_figure_labels_the_current_with_the_channel_unit(declared, label):
    data = np.random.default_rng(1).normal(100.0, 1.5, 20_000).astype(np.float32)
    info = ChannelInfo(index=0, name="current", raw_units=declared, kind=ChannelKind.CURRENT)
    channel = CalibratedChannel(info=info, data=data, units=declared, sample_rate_hz=FS, t0_s=0.0)
    axis = XAxis(values=np.arange(data.size) / FS, unit="s", is_time=True)

    _fig, ax = figures.trace_preview(channel, axis)

    assert ax.get_ylabel() == label
