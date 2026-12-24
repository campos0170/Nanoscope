"""S11-41: Cancel in "Which events?" says nothing; "no events" is for having none.

Cancel in the scope box of File ▸ Export ▸ Export event statistics… left "There are no events to
export statistics for." on the status bar with the tables still there.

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
N = 100_000
_NONE = "There are no events to export statistics for."
_EVENTS = [(10_000, 10_300), (20_000, 20_250), (30_000, 30_400), (60_000, 60_350)]


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()


def _install(w: MainWindow, tmp_path) -> str:
    x = np.full(N, 100.0) + np.random.default_rng(0).normal(0.0, 1.5, N)
    for start, end in _EVENTS:
        x[start:end] -= 30.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pore.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc = TraceDocument(meta=meta, channels=(np.ascontiguousarray(x, dtype=np.float32),))
    doc_id = w._session.add_document(doc)
    w._create_default_layers(doc)
    w._on_selection(doc_id, 0)
    return doc_id


def _land(w: MainWindow, doc_id: str, module_id: str) -> None:
    session = w._session
    frame, prov = detect_events(session.document(doc_id).channels[0], FS, baseline=100.0,
                                min_dwell_s=1e-4)
    session.add_result(AnalysisResult(
        module_id=module_id, module_version="1.0", doc_id=doc_id, channel=0, params={},
        calibration_fingerprint=session.calibration(doc_id, 0).fingerprint(),
        payload=EventSet(frame, prov)))


def test_cancel_in_the_scope_box_says_nothing(window, tmp_path, blocked_modals):
    doc_id = _install(window, tmp_path)
    _land(window, doc_id, "detect.schmitt")
    _land(window, doc_id, "detect.cusum")           # two tables: "Which events?" is asked
    window.statusBar().clearMessage()
    window._export_event_statistics()               # the modal guard answers Cancel
    assert [m.title for m in blocked_modals] == ["Export event statistics"], blocked_modals
    assert window.statusBar().currentMessage() == ""


def test_with_no_events_it_says_so(window, tmp_path, blocked_modals):
    _install(window, tmp_path)
    window.statusBar().clearMessage()
    window._export_event_statistics()
    assert window.statusBar().currentMessage() == _NONE
    assert not blocked_modals
