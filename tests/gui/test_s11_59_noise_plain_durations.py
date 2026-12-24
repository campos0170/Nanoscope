"""S11-59: the Noise page wrote any stretch of 10 s or more in exponent form ('1.2e+04 ms').

A 12 s recording is shorter than most, so the read-out under Start/End, the single-shot FFT
caption, the spectrogram caption and the refusal of an empty window all showed it. Synthetic data.
"""
from __future__ import annotations

import os
import re

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from nanoscope.gui import psd_panel
from nanoscope.gui.psd_panel import VIEW_FFT, VIEW_SPECTROGRAM

from .test_psd import _fed_window

EXPONENT = re.compile(r"\de\+\d+ ms", re.IGNORECASE)


@pytest.fixture
def page(qapp, qtbot, tmp_path):
    return _fed_window(qtbot, tmp_path, n=600_000)[0]         # 12 s at 50 kHz


def test_a_twelve_second_stretch_is_written_in_plain_figures(page):
    assert page.has_data()
    assert page._seg_label.text() == "600,000 samples · 12,000 ms"
    page.set_view(VIEW_FFT)
    assert "(12,000 ms)" in page.caption_text(VIEW_FFT)
    page.set_view(VIEW_SPECTROGRAM)
    assert "over 0–12,000 ms." in page.caption_text(VIEW_SPECTROGRAM)
    for view in (VIEW_FFT, VIEW_SPECTROGRAM):
        assert not EXPONENT.search(page.caption_text(view)), page.caption_text(view)


def test_the_refusal_of_an_empty_window_late_in_a_long_recording_is_plain_too(page):
    page.set_segment(11.0, 11.0)
    reason = page._span_for(page._primary_rec())
    assert "11,000–11,000 ms window holds 0 sample(s)" in reason, reason


@pytest.mark.parametrize("ms,text", [
    (0.0, "0"), (2.06, "2.06"), (400.0, "400"), (9999.0, "9999"), (9999.5, "9,999.5"),
    (12_000.0, "12,000"), (12_345.6, "12,345.6"), (7_200_000.0, "7,200,000"),
])
def test_milliseconds_are_never_written_in_exponent_form(ms, text):
    assert psd_panel._ms_text(ms) == text
