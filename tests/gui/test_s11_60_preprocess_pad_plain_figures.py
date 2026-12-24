"""S11-60: the Preprocess Time status wrote a duration of 100 ms to 10 s in exponent form
('longer than the ±8e+03 ms padding'), which a recording sampled above 200 kHz reaches, because
its preview padding cap is shorter than 10 s. Synthetic data only.
"""
from __future__ import annotations

import os
import re

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.analysis import conditioning_preview as cp
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.signal_conditioning import _seconds_text, _settles_text

from .test_signal_conditioning_previews import (_dispose, _idle, _new_window, _open,
                                               _registered, _zoom_main)

EXPONENT = re.compile(r"\de\+\d+ ms", re.IGNORECASE)
FS = 250_000.0


@pytest.mark.parametrize("seconds,text", [
    (0.0021, "2.1 ms"), (0.099, "99 ms"), (0.0999, "100 ms"), (0.1, "100 ms"),
    (0.2, "200 ms"), (2.0, "2000 ms"), (8.0, "8000 ms"), (40.0, "40000 ms"),
])
def test_a_duration_is_written_in_plain_figures(seconds, text):
    assert _seconds_text(seconds) == text


def test_the_settling_sentence_of_an_eight_second_pad_is_plain():
    assert _settles_text("High-pass", 40.0, 8.0) == (
        "High-pass settles over 40000 ms, longer than the ±8000 ms padding")


def test_the_time_status_of_a_fast_recording_names_the_padding_in_plain_figures(
        qtbot, tmp_path, monkeypatch, _registered):
    monkeypatch.setattr(MainWindow, "_offer_startup_recovery", lambda self: None)
    monkeypatch.setattr(cp, "MAX_PREVIEW_PAD_SAMPLES", 50_000)     # a 200 ms pad limit
    n = 750_000                                                     # 3 s at 250 kHz
    samples = (100.0 + np.random.default_rng(4).normal(0.0, 2.0, n)).astype(np.float32)
    meta = RecordingMeta(
        path=tmp_path / "fast.dat", format_name="synthetic", n_samples=n, sample_rate_hz=FS,
        rate_provenance=Provenance.FILE_META,
        channels=(ChannelInfo(index=0, name="current", raw_units="pA",
                              kind=ChannelKind.CURRENT),))
    window, _ = _new_window()
    try:
        did = window._session.add_document(TraceDocument(meta=meta, channels=(samples,)))
        window._create_default_layers(window._session.document(did))
        window._on_selection(did, 0)
        window._analysis_panel.detection_panel.set_params(
            {"filter_cutoff_hz": None, "hp_enabled": True, "hp_cutoff_hz": 1.0})
        ws = _open(window, qtbot)
        _zoom_main(window, qtbot, 1.4, 1.6)
        _idle(qtbot, ws)
        status = ws.time_status.text()
        assert "High-pass settles over 40000 ms, longer than the ±200 ms padding" in status
        assert not EXPONENT.search(status), status
    finally:
        window._dirty = False
        _dispose(window)
