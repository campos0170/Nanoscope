"""S11-32: the gallery selects the event the inspector steps to, parked tile or not.

With the gallery's Show filter on Unreviewed, a decision that takes a tile out of the subset parks
the gallery's cursor on the next tile with nothing selected. When the inspector then moved onto
that very event (Advance after decision, or a plain arrow), the gallery's mirror saw "already
there" and returned before selecting it, so A / R / Space in the gallery acted on nothing. Under
All the same step selects the tile.

Everything goes through the real MainWindow and both curation windows' own keys.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import (mirrors the other GUI tests). --------------------
import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtCore
from PySide6.QtTest import QTest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

Qt = QtCore.Qt

FS = 50_000.0
I0 = -1000.0
SPANS = [(4_000 + i * 5_000, 4_000 + i * 5_000 + 400) for i in range(8)]
N = SPANS[-1][1] + 4_000


def _signal() -> np.ndarray:
    rng = np.random.default_rng(7)
    x = np.full(N, I0, dtype=np.float64) + rng.normal(0.0, 8.0, N)
    for s, e in SPANS:
        x[s:e] += 300.0
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.fixture
def win(qapp, qtbot):
    w = MainWindow(recovery_enabled=False)
    qtbot.addWidget(w)
    w.resize(1512, 900)
    w.show()
    qtbot.wait(30)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _curating_unreviewed(win, qtbot, tmp_path, *, advance: bool):
    """A detection with both curation windows open, the gallery showing Unreviewed."""
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "park.dat", format_name="synthetic", n_samples=N,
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
    assert len(win._analysis_panel.current_detection().payload.df) == len(SPANS)
    if insp._advance_check.isChecked() != advance:
        QTest.mouseClick(insp._advance_check, Qt.LeftButton)
        qtbot.wait(20)
    assert insp._advance_check.isChecked() is advance
    gal.filter_box.setCurrentIndex(gal.filter_box.findText("Unreviewed"))
    qtbot.wait(20)
    return insp, gal


def _ikey(qtbot, insp, key):
    insp.activateWindow()
    insp._plot_widget.setFocus(Qt.OtherFocusReason)
    qtbot.wait(5)
    QTest.keyClick(insp._plot_widget, key)
    qtbot.wait(40)


def _gkey(qtbot, gal, key):
    gal.activateWindow()
    gal.view.setFocus(Qt.OtherFocusReason)
    qtbot.wait(5)
    QTest.keyClick(gal.view, key)
    qtbot.wait(40)


def _state(insp, gal):
    return insp.current_event_id(), gal.current_event_id(), gal.selected_event_ids()


def _accepted(win):
    return win._analysis_panel.current_detection().payload.df.accepted.astype(int).tolist()


def test_an_advance_made_in_the_inspector_leaves_the_gallery_on_that_tile(win, qtbot, tmp_path):
    insp, gal = _curating_unreviewed(win, qtbot, tmp_path, advance=True)
    _ikey(qtbot, insp, Qt.Key_Right)
    _ikey(qtbot, insp, Qt.Key_R)                       # reject event 1, advance to event 2
    assert _state(insp, gal) == (2, 2, [2])
    before = _accepted(win)
    _gkey(qtbot, gal, Qt.Key_R)                        # the gallery's own R acts on event 2
    after = _accepted(win)
    assert before[2] == 1 and after[2] == 0
    assert after[:2] + after[3:] == before[:2] + before[3:]


def test_a_plain_arrow_step_onto_the_parked_tile_selects_it(win, qtbot, tmp_path):
    insp, gal = _curating_unreviewed(win, qtbot, tmp_path, advance=False)
    _ikey(qtbot, insp, Qt.Key_Right)
    _ikey(qtbot, insp, Qt.Key_R)                       # event 1 leaves; gallery parks on 2
    assert _state(insp, gal) == (1, 2, [])
    _ikey(qtbot, insp, Qt.Key_Right)                   # the inspector steps onto the parked tile
    assert _state(insp, gal) == (2, 2, [2])
    _ikey(qtbot, insp, Qt.Key_Right)
    assert _state(insp, gal) == (3, 3, [3])
    _ikey(qtbot, insp, Qt.Key_Left)
    assert _state(insp, gal) == (2, 2, [2])


def test_the_gallerys_own_decision_still_leaves_the_cursor_parked_unselected(win, qtbot,
                                                                              tmp_path):
    insp, gal = _curating_unreviewed(win, qtbot, tmp_path, advance=False)
    _ikey(qtbot, insp, Qt.Key_Right)
    assert _state(insp, gal) == (1, 1, [1])
    _gkey(qtbot, gal, Qt.Key_R)
    assert gal.selected_event_ids() == [] and gal.current_event_id() == 2
    _gkey(qtbot, gal, Qt.Key_Right)                    # the first arrow takes the tile beside it
    assert gal.selected_event_ids() == [2]


def test_a_tile_the_mirror_picks_is_where_the_next_gallery_arrow_starts(win, qtbot, tmp_path):
    """A mirror onto another event left the parked state behind it, so the gallery's next arrow
    stepped from the tile decided earlier instead of the tile just selected."""
    insp, gal = _curating_unreviewed(win, qtbot, tmp_path, advance=False)
    _ikey(qtbot, insp, Qt.Key_Right)
    _gkey(qtbot, gal, Qt.Key_R)                        # parked beside the decided event 1
    win._analysis_panel.select_event(5)                # a click on the events table
    qtbot.wait(40)
    assert gal.selected_event_ids() == [5]
    _gkey(qtbot, gal, Qt.Key_Right)
    assert gal.selected_event_ids() == [6]
