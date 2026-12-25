"""S11-27: a setting changed while a first detection is undone stays undoable.

Detect, Undo, change a setting, Redo, Undo: the screen is back to no table with the changed
setting, but Undo was greyed out. The Redo that brought the table back was taken for a new birth,
so the step made with no table was handed to the table, and the next Undo took the table away
with the step still filed under it.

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

FS = 50_000.0
N = 100_000
S = "detect.schmitt"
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


def _install(w: MainWindow, tmp_path) -> str:
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pore.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc = TraceDocument(meta=meta, channels=(_trace(),))
    doc_id = w._session.add_document(doc)
    w._create_default_layers(doc)
    w._on_selection(doc_id, 0)
    return doc_id


def _row(w: MainWindow, action) -> tuple:
    w._on_edit_menu_about_to_show()             # commits an edit still in its pause
    return action.text(), action.isEnabled()


def test_the_setting_is_still_undoable_once_the_run_is_undone_again(window, qtbot, tmp_path):
    doc_id = _install(window, tmp_path)
    det = window._analysis_panel.detection_panel
    k_in = det.k_in.value()
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        window._analysis_panel.trigger_detection()
    qtbot.wait(20)
    window._act_undo.trigger()                              # the first run taken back
    det.k_in.setValue(k_in + 2.0)
    named = (f"Undo Change start threshold {k_in:g} → {k_in + 2.0:g}", True)
    assert _row(window, window._act_undo) == named

    window._act_redo.trigger()                              # the run back
    assert window._session.results.get(doc_id, 0, S) is not None
    assert _row(window, window._act_undo) == ("Undo Schmitt detection", True)

    window._act_undo.trigger()                              # and taken back again
    assert window._session.results.get(doc_id, 0, S) is None
    assert _row(window, window._act_undo) == named
    window._act_undo.trigger()
    assert det.k_in.value() == pytest.approx(k_in)
