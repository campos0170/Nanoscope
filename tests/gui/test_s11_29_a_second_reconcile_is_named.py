"""S11-29: the step of a repeated Reconcile is named for the command.

Running Events ▸ Reconcile detector results a second time replaces the Reconciled table, and the
Edit menu named that step after whichever rows differed: "Undo Resize event mask" after one
CUSUM event was rejected, with no mask resized.

Synthetic data only, with ``meta.path`` under ``tmp_path``.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.reconcile_dialog import ReconcileDialog

FS = 50_000.0
N = 100_000
S, C = "detect.schmitt", "detect.cusum"
_EVENTS = [(10_000, 10_300), (20_000, 20_250), (30_000, 30_400), (60_000, 60_350)]


def _trace() -> np.ndarray:
    x = np.full(N, 100.0) + np.random.default_rng(0).normal(0.0, 1.5, N)
    for start, end in _EVENTS:
        x[start:end] -= 30.0
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()


class _Create(ReconcileDialog):
    """Preview, then Create: the two presses, with no modal loop."""

    def exec(self):
        self.preview()
        self._accept_current_preview()
        return self.result()


def _install(w: MainWindow, tmp_path) -> None:
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pore.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc = TraceDocument(meta=meta, channels=(_trace(),))
    doc_id = w._session.add_document(doc)
    w._create_default_layers(doc)
    w._on_selection(doc_id, 0)


def _detect(w: MainWindow, qtbot, module_id: str) -> None:
    combo = w._analysis_panel.detection_panel.detector_combo
    combo.setCurrentIndex(combo.findData(module_id))
    with qtbot.waitSignal(w._analysis_controller.finished, timeout=30_000):
        w._analysis_panel.trigger_detection()
    qtbot.wait(20)


def test_undo_and_redo_name_the_reconcile(window, tmp_path, qtbot):
    _install(window, tmp_path)
    _detect(window, qtbot, S)
    _detect(window, qtbot, C)
    window._make_reconcile_dialog = lambda sources: _Create(sources, window)
    window._reconcile_detections()                              # the first Reconciled table

    selector = window._analysis_panel._result_selector
    selector.setCurrentIndex(selector.findData(C))
    first = int(window._analysis_panel.current_detection().payload.df["event_id"].iloc[0])
    assert window._analysis_panel._table.set_accepted_by_id(first, False)
    window._reconcile_detections()                              # and it replaces that one

    window._on_edit_menu_about_to_show()
    assert window._act_undo.text() == "Undo Reconcile detector results"
    window._act_undo.trigger()
    assert window.statusBar().currentMessage() == "Undone: Reconcile detector results."
    window._on_edit_menu_about_to_show()
    assert window._act_redo.text() == "Redo Reconcile detector results"
