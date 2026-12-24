"""Closing a recording while levels are fitted and a curation window holds its table.

The close handler retires the level fit, which re-renders the Event inspector. A window that
still held the closed recording's table then read its time axis and raised ``KeyError``, and the
rest of the close handler was skipped: the export commands and Fit sub-state levels stayed live
with no recording selected. A window that was only hidden raised the same on the next accept or
row click in the table, and the level fit of a recording that was not the selected one stayed in
hand, with Export sub-state levels still live.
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

FS = 100_000.0
N = 100_000
# Six: the event density export needs five accepted events in a recording.
EVENTS = [(10_000, 10_300), (25_000, 25_250), (40_000, 40_400), (55_000, 55_200),
          (70_000, 70_300), (85_000, 85_250)]


def _doc(path):
    rng = np.random.default_rng(0)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    for s, e in EVENTS:
        x[s:e] -= 30.0
        x[(s + e) // 2:e] -= 12.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=x.size,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    return TraceDocument(meta=meta, channels=(np.ascontiguousarray(x, dtype=np.float32),))


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _open(window, path) -> str:
    doc = _doc(path)
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    return doc_id


def _select(window, doc_id) -> None:
    window._file_dock.focus_document(doc_id)
    window._on_selection(doc_id, 0)


def _detect(window, qtbot, doc_id) -> None:
    _select(window, doc_id)
    panel = window._analysis_panel
    panel.detection_panel.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        panel.trigger_detection()
    qtbot.wait(20)


def _fit(window, qtbot) -> None:
    window._fit_levels()
    qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=60_000)
    qtbot.wait(20)
    assert window._level_fit is not None


def _rows(window) -> dict:
    names = ("_act_export_events", "_act_export_levels", "_act_export_training",
             "_act_export_density", "_act_fit_levels", "_act_event_inspector")
    return {name: getattr(window, name).isEnabled() for name in names}


def _assert_rows_follow_the_session(window) -> None:
    before = _rows(window)
    window._sync_export_action()
    assert before == _rows(window), "a command was left live, or greyed, by the close"


@pytest.mark.parametrize("others", [1, 0], ids=["one_of_two", "the_last"])
def test_closing_the_shown_recording_with_levels_and_both_windows_open(
        window, qtbot, tmp_path, others):
    survivors = [_open(window, tmp_path / "kept.dat") for _ in range(others)]
    closed = _open(window, tmp_path / "closed.dat")
    for doc_id in survivors:
        _detect(window, qtbot, doc_id)
    _detect(window, qtbot, closed)
    window._open_event_inspector()
    window._open_event_gallery()
    _fit(window, qtbot)

    window._close_document(closed)          # an exception in a slot fails the test
    qtbot.wait(20)

    assert window._current_selection is None
    assert window._level_fit is None
    assert window._event_inspector._doc_id != closed
    assert window._event_gallery._doc_id != closed
    rows = _rows(window)
    assert not (rows["_act_export_events"] or rows["_act_export_levels"]
                or rows["_act_export_training"] or rows["_act_fit_levels"]
                or rows["_act_event_inspector"]), rows
    assert rows["_act_export_density"] is bool(survivors)
    _assert_rows_follow_the_session(window)


def test_closing_a_hidden_recording_takes_its_level_fit_in_hand_with_it(window, qtbot, tmp_path):
    shown = _open(window, tmp_path / "shown.dat")
    hidden = _open(window, tmp_path / "hidden.dat")
    _detect(window, qtbot, hidden)
    _fit(window, qtbot)
    _select(window, shown)                  # no detection there: the fit stays in hand
    assert window._level_fit is not None and window._act_export_levels.isEnabled()

    window._close_document(hidden)
    qtbot.wait(20)

    assert window._level_fit is None
    assert not window._act_export_levels.isEnabled()
    assert not window._act_export_density.isEnabled()
    _assert_rows_follow_the_session(window)


def test_a_hidden_inspector_lets_go_of_the_recording_it_showed_before_it_is_fed_again(
        window, qtbot, tmp_path):
    shown = _open(window, tmp_path / "shown.dat")
    closed = _open(window, tmp_path / "closed.dat")
    _detect(window, qtbot, shown)
    _detect(window, qtbot, closed)
    window._open_event_inspector()
    window._event_inspector.close()
    window._close_document(closed)
    qtbot.wait(20)
    _select(window, shown)
    ids = [int(i) for i in window._analysis_panel.current_detection().payload.df["event_id"]]

    window._analysis_panel.eventSelected.emit(ids[1])       # a row click in the table
    window._analysis_panel.set_event_accepted(ids[0], False)
    qtbot.wait(20)

    assert window._event_inspector._doc_id != closed
    window._open_event_inspector()
    qtbot.wait(20)
    assert window._event_inspector._doc_id == shown
