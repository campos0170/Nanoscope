"""Sweep 11 repair of S11-02/03 and S11-24: the sub-state level fits.

* Only two fits hold their re-fit inputs, and a fit that holds none takes neither place. A fit
  without them counted as one of the two whenever it was looked at, or set aside, and pushed out
  one that still held its inputs: the next mask edit there deleted the event's levels.
* The refusal to re-fit states that rule. It does not speak of the recordings worked on last:
  going back to a fit that has lost its inputs does not give them back.
* Undo and Redo keep the levels of every event whose span is still in the table, under the
  ``event_id`` it has now (a merge numbers the events anew), and the status line tells an event
  with another span from one that is no longer there.

SYNTHETIC ONLY: the recordings are arrays in ``TraceDocument``s.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  (Qt bootstrap before any Qt import)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pyqtgraph as pg
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui import main_window as MW

from ._inspector_hosting import close_window, private_settings, settle  # noqa: F401

FS = 100_000.0
EVENTS = [(10_000, 10_300), (30_000, 30_250), (50_000, 50_400), (70_000, 70_200)]
#: The same, with a second dip 50 samples after the first, which one Merge joins to it.
CLOSE = [EVENTS[0], (10_350, 10_600), *EVENTS[1:]]
SCHMITT = "detect.schmitt"


@pytest.fixture
def window(qtbot, private_settings):  # noqa: F811
    win = MW.MainWindow()
    qtbot.addWidget(win)
    win.resize(1440, 880)
    win.show()
    settle()
    try:
        yield win
    finally:
        close_window(win)


def _open(window, folder, name="pore.dat", events=EVENTS, channels=1) -> str:
    rng = np.random.default_rng(0)
    x = np.full(100_000, 100.0) + rng.normal(0.0, 1.5, 100_000)
    for start, end in events:
        x[start:end] -= 30.0
        x[(start + end) // 2:end] -= 12.0          # a second level inside each event
    infos = tuple(ChannelInfo(index=i, name=f"current{i}", raw_units="pA",
                              kind=ChannelKind.CURRENT) for i in range(channels))
    meta = RecordingMeta(path=folder / name, format_name="synthetic", n_samples=x.size,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=infos)
    doc = TraceDocument(meta=meta, channels=tuple(
        np.ascontiguousarray(x, dtype=np.float32) for _ in range(channels)))
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    return doc_id


def _detect(window, qtbot, merge_gap_ms=None) -> None:
    panel = window._analysis_panel
    panel._detection.min_dwell_s.setValue(5e-4)
    if merge_gap_ms is not None:
        panel._detection.merge_gap_ms.setValue(merge_gap_ms)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        panel.trigger_detection()
    settle()


def _fit(window, qtbot) -> None:
    window._fit_levels()
    qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=30_000)
    settle()


def _frame(window):
    return window._analysis_panel.current_detection().payload.df


def _spans(table) -> list:
    """``[(event_id, start, end)]`` of an event table, or of a level table's groups."""
    if table is None or table.empty:
        return []
    groups = table.groupby("event_id").agg(start=("start_idx", "min"), end=("end_idx", "max"))
    return sorted((int(i), int(a), int(b)) for i, a, b in groups.itertuples())


def _stored_levels(window, doc_id):
    fit = window._session.results.get(doc_id, 0, "fit.levels")
    return None if fit is None else fit.payload


def _steps_drawn(window) -> int:
    """The sub-state steps the trace draws."""
    return sum(len(np.asarray(item.getData()[1])[0::3])
               for items in window._trace_view._overlays.values() for item in items
               if isinstance(item, pg.PlotDataItem) and item.zValue() == 6)


def _assert_levels_everywhere(window, doc_id, events, folder, monkeypatch) -> None:
    """The store, the window, the inspector, the gallery, the trace and the export hold the
    levels of exactly ``events``."""
    stored = _stored_levels(window, doc_id)
    assert _spans(stored) == sorted(events)
    assert _spans(window._level_fit.payload) == sorted(events)
    assert _spans(window._event_inspector._levels) == sorted(events), "Event inspector"
    assert _spans(window._event_gallery._levels) == sorted(events), "Event gallery"
    assert _steps_drawn(window) == len(stored), "steps on the trace"
    out = folder / "levels.csv"
    monkeypatch.setattr(MW, "ask_export_path", lambda *a, **k: out)
    window._act_export_levels.trigger()
    assert _spans(pd.read_csv(out)) == sorted(events), "Export sub-state levels"


def _shorten(window, qtbot, doc_id, row=0, by=60) -> tuple:
    """Drag the end of one event's mask earlier in the Event inspector; its new (id, start, end)."""
    window._open_event_inspector()
    inspector = window._event_inspector
    event_id, start, end = (int(_frame(window).iloc[row][c])
                            for c in ("event_id", "start_idx", "end_idx"))
    inspector.show_event(event_id)
    x = window._session.x_axis(doc_id).values
    inspector._region.setRegion((float(x[start]), float(x[end - by])))
    inspector._region.sigRegionChangeFinished.emit(inspector._region)
    settle()
    moved = int(_frame(window).iloc[row]["end_idx"])
    assert moved < end, "setup: the span moved"
    return event_id, start, moved


def _undo(window) -> str:
    window._act_undo.trigger()
    settle(60)
    return window.statusBar().currentMessage()


def _redo(window) -> str:
    window._act_redo.trigger()
    settle(60)
    return window.statusBar().currentMessage()


def _three_fitted(window, qtbot, folder) -> list:
    ids = []
    for name in ("a.dat", "b.dat", "c.dat"):
        ids.append(_open(window, folder, name))
        _detect(window, qtbot)
        _fit(window, qtbot)
    return ids


# -- the two fits that hold their re-fit inputs -------------------------------------------------
def test_looking_at_fitted_recordings_leaves_the_last_two_their_refit_inputs(window, qtbot,
                                                                             tmp_path):
    a, b, c = _three_fitted(window, qtbot, tmp_path)     # a's inputs were let go at c's fit
    for doc_id in (a, b, c):
        window._on_selection(doc_id, 0)
        settle()

    for doc_id in (c, b):
        window._on_selection(doc_id, 0)
        settle()
        edited = _shorten(window, qtbot, doc_id)
        assert edited in _spans(_stored_levels(window, doc_id)), window.statusBar().currentMessage()

    # ...and still only two: the one fitted first has none.
    window._on_selection(a, 0)
    settle()
    _shorten(window, qtbot, a)
    assert "no longer in memory" in window.statusBar().currentMessage()


def test_a_fit_without_inputs_takes_no_place_among_those_set_aside(window, qtbot, tmp_path):
    a, b, c = _three_fitted(window, qtbot, tmp_path)
    window._ask_to_discard_table = lambda _question: True
    for doc_id in (b, c, a):                             # a, set aside last, holds no inputs
        window._on_selection(doc_id, 0)
        window._act_discard_table.trigger()
        settle()
    for doc_id in (a, c, b):                             # Undo gives the newest discard back first
        window._on_selection(doc_id, 0)
        _undo(window)
    assert _spans(_stored_levels(window, b)) == _spans(_frame(window)), "setup: b and its fit"

    edited = _shorten(window, qtbot, b)

    assert edited in _spans(_stored_levels(window, b)), window.statusBar().currentMessage()


def _refusal(window, qtbot, doc_id, row=0) -> str:
    """What the status line says when an edited event is not re-fitted."""
    _shorten(window, qtbot, doc_id, row=row)
    said = window.statusBar().currentMessage()
    assert "no longer in memory" in said, said
    assert "it is kept for only a few fits at a time" in said, said
    assert "recording" not in said, said
    return said


def test_the_refusal_states_the_rule_after_going_back_to_a_fit(window, qtbot, tmp_path):
    a, b, _c = _three_fitted(window, qtbot, tmp_path)    # a's inputs were let go at c's fit
    window._on_selection(a, 0)
    settle()
    for row in (0, 1):                                   # a is now the one worked on last
        _refusal(window, qtbot, a, row=row)

    # ...while b, worked on before it, still has its inputs.
    window._on_selection(b, 0)
    settle()
    edited = _shorten(window, qtbot, b)
    assert edited in _spans(_stored_levels(window, b)), window.statusBar().currentMessage()


def test_the_refusal_is_true_with_one_recording_open(window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path, channels=3)
    for channel in range(3):
        window._on_selection(doc_id, channel)
        settle()
        _detect(window, qtbot)
        _fit(window, qtbot)
    window._on_selection(doc_id, 0)
    settle()

    _refusal(window, qtbot, doc_id)


# -- Undo and Redo ------------------------------------------------------------------------------
def _close_pair(window, qtbot, folder) -> str:
    doc_id = _open(window, folder, events=CLOSE)
    _detect(window, qtbot, merge_gap_ms=0.0)
    assert len(_frame(window)) == 5, "setup: the two close dips are two events"
    window._open_event_inspector()
    window._open_event_gallery()
    window._analysis_panel.merge_controls.window_ms.setValue(1.0)
    window._on_merge_with_next(int(_frame(window)["event_id"].iloc[0]))
    settle(60)
    assert len(_frame(window)) == 4, "setup: merged"
    return doc_id


def test_undo_of_a_merge_keeps_the_levels_of_the_events_it_only_renumbered(window, qtbot,
                                                                           tmp_path, monkeypatch):
    doc_id = _close_pair(window, qtbot, tmp_path)
    _fit(window, qtbot)
    fitted = _spans(_frame(window))

    said = _undo(window)

    others = _spans(_frame(window))[2:]                  # 30 000 onwards, numbered one higher
    assert [s[1:] for s in others] == [s[1:] for s in fitted[1:]]
    assert [s[0] for s in others] == [s[0] + 1 for s in fitted[1:]]
    assert "dropped for 1 event(s) whose span changed" in said, said
    assert "went with them" not in said, said
    _assert_levels_everywhere(window, doc_id, others, tmp_path, monkeypatch)

    said = _redo(window)

    assert said == "Redone: Merge events."
    _assert_levels_everywhere(window, doc_id, fitted[1:], tmp_path, monkeypatch)

    # ...and a mask edit of a renumbered event re-fits that one, in place of its own group.
    _undo(window)
    edited = _shorten(window, qtbot, doc_id, row=3)
    stored = _stored_levels(window, doc_id)
    mine = stored[stored["event_id"] == edited[0]]
    assert edited in _spans(stored) and len(mine) == int(mine["n_levels"].iloc[0])
    assert len(_spans(stored)) == 3


def test_redo_of_a_merge_counts_both_events_it_joins(window, qtbot, tmp_path, monkeypatch):
    doc_id = _close_pair(window, qtbot, tmp_path)
    _undo(window)
    _fit(window, qtbot)

    said = _redo(window)

    assert "dropped for 2 event(s) whose span changed" in said, said
    _assert_levels_everywhere(window, doc_id, _spans(_frame(window))[1:], tmp_path, monkeypatch)


def test_undo_of_a_hand_added_event_says_its_levels_went_with_it(window, qtbot, tmp_path,
                                                                 monkeypatch):
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot)
    window._open_event_inspector()
    window._open_event_gallery()
    assert window._file_hand_made_event(doc_id, 0, 20_000, 20_200).ok
    settle(60)
    _fit(window, qtbot)
    assert len(_spans(_stored_levels(window, doc_id))) == 5

    said = _undo(window)

    assert said.startswith("Undone: Add event."), said
    assert "The sub-state levels of 1 event(s) no longer in the table went with them." in said
    assert "span changed" not in said, said
    _assert_levels_everywhere(window, doc_id, _spans(_frame(window)), tmp_path, monkeypatch)
