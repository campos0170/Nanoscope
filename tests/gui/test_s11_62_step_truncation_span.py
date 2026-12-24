"""S11-62: the Response tab's Step view said 'The span is truncated at 10 s each side' for any
sample rate. The cap is 500,000 samples a side, so at 250 kHz the curve drawn ends at ±2 s, and a
high-pass can only be truncated above 50 kHz, where the sentence was always false. Synthetic data.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

from .test_signal_conditioning_previews import (_dispose, _idle, _new_window, _open,
                                               _registered, _until)


@pytest.mark.parametrize("fs,cutoff,span", [(250_000.0, 0.2, "2000 ms"),
                                            (100_000.0, 0.1, "5000 ms")])
def test_the_truncation_sentence_states_the_span_drawn(
        qtbot, tmp_path, monkeypatch, _registered, fs, cutoff, span):
    monkeypatch.setattr(MainWindow, "_offer_startup_recovery", lambda self: None)
    n = 50_000
    samples = (100.0 + np.random.default_rng(4).normal(0.0, 2.0, n)).astype(np.float32)
    meta = RecordingMeta(
        path=tmp_path / "fast.dat", format_name="synthetic", n_samples=n, sample_rate_hz=fs,
        rate_provenance=Provenance.FILE_META,
        channels=(ChannelInfo(index=0, name="current", raw_units="pA",
                              kind=ChannelKind.CURRENT),))
    window, _ = _new_window()
    try:
        did = window._session.add_document(TraceDocument(meta=meta, channels=(samples,)))
        window._create_default_layers(window._session.document(did))
        window._on_selection(did, 0)
        det = window._analysis_panel.detection_panel
        det.set_params({"filter_cutoff_hz": None, "hp_enabled": True, "hp_cutoff_hz": cutoff})
        det.select_stage("highpass")
        ws = _open(window, qtbot, tab="response")
        ws.set_response_view("step")
        _idle(qtbot, ws)
        _until(lambda: not ws._response_posted)
        step = ws._last_response.step
        assert step.truncated and -step.t_s[0] == pytest.approx(500_000 / fs)
        note = ws.response_view_widgets("step")["note"].text()
        assert f"The span is truncated at {span} each side. " in note, note
    finally:
        window._dirty = False
        _dispose(window)
