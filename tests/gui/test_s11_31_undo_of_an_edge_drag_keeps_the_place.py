"""S11-31: Undo / Redo of a mask edit that moved an event's START keeps everyone's place.

Undoing a drag of the start edge in the Event inspector put the inspector back on the first event
with its filter reset to All, the gallery's selection on the first tile and the Results table on no
row, although the table held the same events. An end-edge drag kept the place: the windows told
the two apart by ``start_idx``, which only a start edge moves. The guide promises the filter, the
event and the gallery selection are kept while the restored table holds the same events.

Everything goes through the real MainWindow and a mouse drag on the inspector's mask. A drag of the
mask's BODY, which leaves the event off its old span altogether, is covered too.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import (mirrors the other GUI tests). --------------------
import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtCore
from PySide6.QtTest import QTest

from nanoscope.analysis import curation_view as cv
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

from .trace_rig import drag, free_mouse, point_at  # noqa: F401

Qt = QtCore.Qt

FS = 50_000.0
I0 = -1000.0
N_EVENTS = 12
SPANS = [(4_000 + i * 5_000, 4_000 + i * 5_000 + 300 + (i * 137) % 900) for i in range(N_EVENTS)]
N = SPANS[-1][1] + 4_000
TARGET = 7


def _signal() -> np.ndarray:
    rng = np.random.default_rng(7)
    x = np.full(N, I0, dtype=np.float64) + rng.normal(0.0, 8.0, N)
    for s, e in SPANS:
        x[s:e] += 300.0
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.fixture
def win(qapp, qtbot, free_mouse):
    w = MainWindow(recovery_enabled=False)
    qtbot.addWidget(w)
    w.resize(1512, 900)
    w.show()
    qtbot.wait(30)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _df(win):
    return win._analysis_panel.current_detection().payload.df


def _bounds(win, event_id):
    row = _df(win).loc[_df(win).event_id == event_id].iloc[0]
    return int(row.start_idx), int(row.end_idx)


def _open_and_detect(win, qtbot, tmp_path):
    """A detected recording with both curation windows open, the inspector on event ``TARGET``
    (walked to with its arrow key, under a filter the curator chose)."""
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "edge.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc_id = win._session.add_document(TraceDocument(meta=meta, channels=(_signal(),)))
    win._create_default_layers(win._session.document(doc_id))
    win._on_selection(doc_id, 0)
    win._analysis_panel._detection.min_dwell_s.setValue(1e-4)
    with qtbot.waitSignal(win._analysis_controller.finished, timeout=20_000):
        win._act_run_detection.trigger()
    qtbot.wait(60)
    win._act_event_inspector.trigger()
    qtbot.wait(30)
    win._act_event_gallery.trigger()
    qtbot.wait(30)
    insp, gal = win._event_inspector, win._event_gallery
    insp.move(0, 0)
    insp.resize(780, 700)
    qtbot.wait(30)
    assert len(_df(win)) == N_EVENTS
    insp._filter_combo.setCurrentIndex(insp._filter_combo.findText("Accepted only"))
    for _ in range(TARGET):
        _key(qtbot, insp, Qt.Key_Right)
    assert insp.current_event_id() == TARGET
    return insp, gal


def _key(qtbot, insp, key, modifiers=Qt.NoModifier):
    insp.activateWindow()
    insp._plot_widget.setFocus(Qt.OtherFocusReason)
    qtbot.wait(5)
    QTest.keyClick(insp._plot_widget, key, modifiers)
    qtbot.wait(30)


def _drag_mask(qtbot, insp, at: str, by_samples: int) -> None:
    """Drag the mask's start edge, or its body, ``by_samples`` samples with the mouse."""
    x0, x1 = insp._region.getRegion()
    x = {"start": x0, "body": (x0 + x1) / 2.0}[at]
    vb = insp._plot.vb
    drag(insp._plot_widget, point_at(insp._plot_widget, vb, x, 0.5),
         point_at(insp._plot_widget, vb, x + by_samples / FS, 0.5))
    qtbot.wait(40)


def _where(win, insp, gal):
    return (insp.current_event_id(), insp.current_filter(), gal.selected_event_ids(),
            win._analysis_panel.selected_event_id())


@pytest.mark.parametrize("at,by_samples", [("start", -40), ("body", 400)])
def test_undo_and_redo_of_a_mask_drag_that_moves_the_start_keep_the_place(
        win, qtbot, tmp_path, at, by_samples):
    insp, gal = _open_and_detect(win, qtbot, tmp_path)
    before = _bounds(win, TARGET)
    _drag_mask(qtbot, insp, at, by_samples)
    after = _bounds(win, TARGET)
    assert after[0] != before[0], "the drag did not move the start"
    if at == "body":
        assert after[0] >= before[1], "the body drag was meant to leave the old span"
    assert win._act_undo.text() == "Undo Resize event mask"
    here = (TARGET, "Accepted only", [TARGET], TARGET)
    assert _where(win, insp, gal) == here

    _key(qtbot, insp, Qt.Key_Z, Qt.ControlModifier)
    assert _bounds(win, TARGET) == before
    assert _where(win, insp, gal) == here

    _key(qtbot, insp, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)
    assert _bounds(win, TARGET) == after
    assert _where(win, insp, gal) == here


def test_undo_of_a_revert_that_moved_the_start_keeps_the_place(win, qtbot, tmp_path):
    insp, gal = _open_and_detect(win, qtbot, tmp_path)
    detected = _bounds(win, TARGET)
    _drag_mask(qtbot, insp, "start", -40)
    dragged = _bounds(win, TARGET)
    assert insp._revert_btn.isEnabled()
    QTest.mouseClick(insp._revert_btn, Qt.LeftButton)
    qtbot.wait(40)
    assert _bounds(win, TARGET) == detected
    here = (TARGET, "Accepted only", [TARGET], TARGET)
    _key(qtbot, insp, Qt.Key_Z, Qt.ControlModifier)
    assert _bounds(win, TARGET) == dragged
    assert _where(win, insp, gal) == here


# -- the rule itself ---------------------------------------------------------------------------
def _table(starts, ends=None, ids=None):
    n = len(starts)
    ends = [s + 50 for s in starts] if ends is None else ends
    return pd.DataFrame({"event_id": np.arange(n) if ids is None else ids,
                         "start_idx": starts, "end_idx": ends,
                         "accepted": np.ones(n, dtype=bool)})


def test_one_moved_row_is_the_same_events_however_far_it_moved():
    table = _table([0, 100, 200, 300])
    for start, end in [(190, 250), (262, 290), (201, 250)]:
        edited = table.copy()
        edited.loc[2, ["start_idx", "end_idx"]] = [start, end]
        assert cv.same_events_after_edit(table, edited), (start, end)
        assert cv.can_keep_place(table, edited), (start, end)
    assert cv.same_events_after_edit(table, table.copy())


def test_more_moved_rows_new_ids_or_another_count_are_another_table():
    table = _table([0, 100, 200, 300])
    two = _table([0, 110, 210, 300])
    renumbered = table.assign(event_id=[0, 1, 2, 9])
    shorter = table.iloc[:3]
    for other in (two, renumbered, shorter):
        assert not cv.same_events_after_edit(table, other)
    assert not cv.can_keep_place(table, two) and not cv.can_keep_place(table, renumbered)
    assert not cv.same_events_after_edit(None, table)
    assert not cv.same_events_after_edit(table, None)
