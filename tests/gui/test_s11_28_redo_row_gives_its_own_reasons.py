"""S11-28: the greyed Redo row answers for redo steps, not the Undo row's reasons.

With nothing undone it could read "Redo — this table's oldest history was dropped at the 30-step
ceiling (2 steps lost)" or "Redo — nothing on this table; the Schmitt detector (31 steps) on this
channel". Both count UNDO steps: there was nothing to redo anywhere.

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
from nanoscope.core.history import MAX_DEPTH
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 50_000.0
N = 100_000
S, C = "detect.schmitt", "detect.cusum"
_EVENTS = [(10_000, 10_300), (20_000, 20_250), (30_000, 30_400), (60_000, 60_350)]
_NOTHING = "Redo — nothing to redo on this event table"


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


def _detect(w: MainWindow, qtbot, module_id: str) -> None:
    combo = w._analysis_panel.detection_panel.detector_combo
    combo.setCurrentIndex(combo.findData(module_id))
    with qtbot.waitSignal(w._analysis_controller.finished, timeout=30_000):
        w._analysis_panel.trigger_detection()
    qtbot.wait(20)


def _clicks(w: MainWindow, n: int) -> None:
    """``n`` accept/reject clicks on the first event, each one a step."""
    first = int(w._analysis_panel.current_detection().payload.df["event_id"].iloc[0])
    for i in range(n):
        assert w._analysis_panel._table.set_accepted_by_id(first, i % 2 == 1)


def _redo_row(w: MainWindow) -> str:
    w._on_edit_menu_about_to_show()
    return w._act_redo.text()


def test_the_ceiling_is_not_reported_on_a_redo_row_with_nothing_undone(window, tmp_path,
                                                                        qtbot):
    _install(window, tmp_path)
    _detect(window, qtbot, S)
    _clicks(window, MAX_DEPTH + 2)
    assert _redo_row(window) == _NOTHING


def test_another_table_is_named_on_the_redo_row_only_when_it_holds_redo_steps(window, tmp_path,
                                                                              qtbot):
    _install(window, tmp_path)
    _detect(window, qtbot, S)
    _clicks(window, 3)
    _detect(window, qtbot, C)
    assert _redo_row(window) == _NOTHING

    selector = window._analysis_panel._result_selector
    selector.setCurrentIndex(selector.findData(S))
    window._act_undo.trigger()                          # one step of the Schmitt table undone
    selector.setCurrentIndex(selector.findData(C))
    assert _redo_row(window) == (
        "Redo — nothing on this table; the Schmitt detector (1 step) on this channel")
