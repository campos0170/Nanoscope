"""S11-40: Export processed trace keeps one time stamp per sample late in a fast recording.

``time_s`` was written with the nine significant digits of the float32 sample column, so past
1000 s at 250 kHz several samples shared one stamp, and File > Open then refused the file the app
had just written ("column 0 is not monotonically increasing").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis.conditioning import (BASELINE_CORRECTION_ZERO_CENTERED_DISPLAY,
                                             write_baseline_correction, write_processed_trace)
from nanoscope.io.base import open_document


@pytest.mark.parametrize("fs, start_idx", [
    (250_000.0, 300_000_000),             # 1200 s into a 250 kHz recording
    (1_000_000.0, 2_000_000_000),         # 2000 s at 1 MHz
])
def test_late_rows_keep_their_own_time_and_the_file_opens_again(tmp_path, fs, start_idx):
    samples = (100.0 + np.random.default_rng(0).normal(0.0, 1.5, 2000)).astype(np.float32)

    out = write_processed_trace(tmp_path / "late.csv", samples, fs, units="pA",
                                start_idx=start_idx)

    t = pd.read_csv(out["data"])["time_s"].to_numpy()
    assert np.all(np.diff(t) > 0), f"{int((np.diff(t) <= 0).sum())} stamps did not advance"
    np.testing.assert_allclose(t, (start_idx + np.arange(t.size)) / fs, rtol=0.0, atol=0.01 / fs)
    document = open_document(out["data"])
    assert document.meta.sample_rate_hz == pytest.approx(fs, rel=1e-4)
    np.testing.assert_array_equal(document.channels[0], samples)


def test_the_baseline_correction_export_keeps_one_time_stamp_per_sample_too(tmp_path):
    fs, start_idx = 250_000.0, 300_000_000
    x = np.linspace(100.0, 101.0, 2000)

    out = write_baseline_correction(tmp_path / "late.csv", x, x, x - x, fs, start_idx=start_idx,
                                    mode=BASELINE_CORRECTION_ZERO_CENTERED_DISPLAY)

    t = pd.read_csv(out["data"])["time_s"].to_numpy()
    assert np.all(np.diff(t) > 0), f"{int((np.diff(t) <= 0).sum())} stamps did not advance"
    np.testing.assert_allclose(t, (start_idx + np.arange(t.size)) / fs, rtol=0.0, atol=0.01 / fs)
