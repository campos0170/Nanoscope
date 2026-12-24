"""S11-64: the Noise CSV's ``time_domain_rms`` read 0.0 on every row of an ordinary noisy
recording. The value is measured only under an underflowed spectrum; an unmeasured one is now an
empty cell, never a zero. Synthetic data in ``tmp_path``.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd

from nanoscope.gui import psd_panel

from .test_psd import _fed_window
from .test_s5_numedge_underflow_rms import _underflow_curve


def test_an_unmeasured_time_domain_rms_is_an_empty_cell(qapp, qtbot, tmp_path):
    page, _ = _fed_window(qtbot, tmp_path)                    # noisy: sigma 3 pA
    assert page.has_data()
    out = tmp_path / "noise.csv"
    page.export_data(str(out))
    data = pd.read_csv(out)
    assert set(data["part"]) == {"curve", "flicker_fit"}
    assert data["time_domain_rms"].isna().all(), data["time_domain_rms"].unique()[:5]
    assert not data["spectral_underflow"].any()


def test_a_measured_time_domain_rms_is_still_written(qapp):
    curve = _underflow_curve()
    assert curve.time_rms > 0.0 and psd_panel._measured_time_rms(curve) == curve.time_rms
    curve.time_rms = 0.0                    # underflowed and below the robust estimate too
    assert np.isnan(psd_panel._measured_time_rms(curve))
