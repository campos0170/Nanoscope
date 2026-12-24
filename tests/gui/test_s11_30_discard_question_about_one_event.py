"""S11-30: the discard question about a table with one event is a sentence.

It read "Its 1 event leave the project, and so do the plots, figures and exports that read them."

Synthetic data only, with ``meta.path`` under ``tmp_path``.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.analysis.detect import detect_events
from nanoscope.analysis.events import EventSet
from nanoscope.core.analysis import AnalysisResult
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 50_000.0
N = 50_000
S = "detect.schmitt"


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()


def _table(w: MainWindow, tmp_path, events: int) -> tuple:
    """A recording with ``events`` pulses and the Schmitt table of them; its key."""
    x = np.full(N, 100.0) + np.random.default_rng(0).normal(0.0, 1.5, N)
    for k in range(events):
        x[10_000 * (k + 1):10_000 * (k + 1) + 300] -= 30.0
    x = np.ascontiguousarray(x, dtype=np.float32)
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pore.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc = TraceDocument(meta=meta, channels=(x,))
    doc_id = w._session.add_document(doc)
    w._create_default_layers(doc)
    w._on_selection(doc_id, 0)
    frame, prov = detect_events(x, FS, baseline=100.0, min_dwell_s=1e-4)
    assert len(frame) == events, "setup: the pulses were not found"
    w._session.add_result(AnalysisResult(
        module_id=S, module_version="1.0", doc_id=doc_id, channel=0, params={},
        calibration_fingerprint=w._session.calibration(doc_id, 0).fingerprint(),
        payload=EventSet(frame, prov)))
    return (doc_id, 0, S), len(frame)


def test_one_event_takes_a_singular_verb_and_pronoun(window, tmp_path):
    key, n = _table(window, tmp_path, 1)
    question = window._discard_table_question(key, n)
    assert ("Its 1 event leaves the project, and so do the plots, figures and exports that "
            "read it.") in question, question


def test_two_events_keep_the_plural(window, tmp_path):
    key, n = _table(window, tmp_path, 2)
    question = window._discard_table_question(key, n)
    assert ("Its 2 events leave the project, and so do the plots, figures and exports that "
            "read them.") in question, question
