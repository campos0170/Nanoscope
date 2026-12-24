"""S11-25: Undo of "Discard this detection table" brings the sub-state level fit back with it.

The table came back without the levels fitted on it: they left the trace, and *Export sub-state
levels* stayed greyed out. Redo takes table and fit away again. The same holds for a first run
that is undone and redone.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui import main_window as MW
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
EVENTS = [(10_000, 10_300), (30_000, 30_250), (50_000, 50_400), (70_000, 70_200)]
SCHMITT = "detect.schmitt"


def _doc(folder, name="pore.dat"):
    rng = np.random.default_rng(0)
    x = np.full(100_000, 100.0) + rng.normal(0.0, 1.5, 100_000)
    for s, e in EVENTS:
        x[s:e] -= 30.0
        x[(s + e) // 2:e] -= 12.0          # a second level inside each event
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=folder / name, format_name="synthetic", n_samples=x.size,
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


def _open(window, folder, name="pore.dat"):
    doc = _doc(folder, name)
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    return doc_id


def _detect(window, qtbot, detector=None):
    panel = window._analysis_panel
    if detector is not None:
        combo = panel._detection.detector_combo
        combo.setCurrentIndex(combo.findData(detector))
    panel._detection.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        panel.trigger_detection()
    qtbot.wait(20)


def _fit(window, qtbot):
    window._fit_levels()
    qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=30_000)
    qtbot.wait(20)


@pytest.fixture
def fitted(window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot)
    _fit(window, qtbot)
    assert window._level_fit is not None and len(window._level_fit.payload) > len(EVENTS)
    return window, doc_id


def _discard(window, qtbot):
    window._ask_to_discard_table = lambda _question: True
    window._act_discard_table.trigger()
    qtbot.wait(20)


def _undo(window, qtbot):
    window._undo_events()
    qtbot.wait(20)


def _redo(window, qtbot):
    window._redo_events()
    qtbot.wait(20)


def _table(window, doc_id, module_id=SCHMITT):
    return window._session.results.get(doc_id, 0, module_id)


def _frame(window):
    return window._analysis_panel.current_detection().payload.df


def _assert_fit(window, doc_id, rows):
    fit = window._session.results.get(doc_id, 0, "fit.levels")
    assert fit is not None and window._level_fit is fit, "the level fit did not come back"
    assert len(fit.payload) == rows
    assert window._act_export_levels.isEnabled()
    assert window._level_fit_frame is _frame(window), "anchored to the table that came back"
    assert window._analysis_panel._level_step_hint(_frame(window)) is not None, "not on the trace"


def _assert_no_fit(window, doc_id):
    assert window._session.results.get(doc_id, 0, "fit.levels") is None
    assert window._level_fit is None and not window._act_export_levels.isEnabled()


def test_undo_brings_the_fit_back_and_redo_takes_it_away_again(fitted, qtbot, tmp_path,
                                                               monkeypatch):
    window, doc_id = fitted
    rows = len(window._level_fit.payload)

    _discard(window, qtbot)
    assert _table(window, doc_id) is None
    _assert_no_fit(window, doc_id)

    _undo(window, qtbot)
    assert window.statusBar().currentMessage().startswith("Undone")
    _assert_fit(window, doc_id, rows)
    out = tmp_path / "levels.csv"
    monkeypatch.setattr(MW, "ask_export_path", lambda *a, **k: out)
    window._act_export_levels.trigger()
    assert len(pd.read_csv(out)) == rows

    _redo(window, qtbot)
    assert _table(window, doc_id) is None
    _assert_no_fit(window, doc_id)

    _undo(window, qtbot)
    _assert_fit(window, doc_id, rows)


def test_a_mask_edit_after_the_undo_still_refits_that_event(fitted, qtbot):
    """The fit comes back with what a re-fit of one event needs, not as one reopened from a
    project, whose edited events lose their levels."""
    window, doc_id = fitted
    _discard(window, qtbot)
    _undo(window, qtbot)
    first = int(_frame(window)["event_id"].iloc[0])

    window._open_event_inspector()
    inspector = window._event_inspector
    inspector.show_event(first)
    start, end = (int(_frame(window).iloc[0][c]) for c in ("start_idx", "end_idx"))
    x = window._session.x_axis(doc_id).values
    inspector._region.setRegion((float(x[start]), float(x[end - 60])))
    inspector._region.sigRegionChangeFinished.emit(inspector._region)
    qtbot.wait(20)
    assert int(_frame(window).iloc[0]["end_idx"]) != end, "setup: the span moved"

    assert first in set(window._level_fit.payload["event_id"]), window.statusBar().currentMessage()


def test_the_fit_that_came_back_survives_a_later_undo(fitted, qtbot):
    """It is anchored as before: an Undo of curation on the restored table keeps it."""
    window, doc_id = fitted
    rows = len(window._level_fit.payload)
    _discard(window, qtbot)
    _undo(window, qtbot)

    window._analysis_panel.set_event_accepted(int(_frame(window)["event_id"].iloc[1]), False)
    qtbot.wait(20)
    _undo(window, qtbot)

    assert bool(_frame(window)["accepted"].all()), "setup: the reject was undone"
    _assert_fit(window, doc_id, rows)


def test_redo_of_an_undone_first_run_returns_its_fit(fitted, qtbot):
    window, doc_id = fitted
    rows = len(window._level_fit.payload)

    _undo(window, qtbot)                       # the newest step is the run itself
    assert _table(window, doc_id) is None, "setup: the run was undone"
    _assert_no_fit(window, doc_id)

    _redo(window, qtbot)
    _assert_fit(window, doc_id, rows)


def test_a_fit_made_since_on_another_table_is_not_replaced(window, qtbot, tmp_path):
    """One level fit per recording and channel: the one made after the discard stands."""
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot, "detect.cusum")
    _detect(window, qtbot, SCHMITT)
    _fit(window, qtbot)
    _discard(window, qtbot)
    assert window._analysis_panel.current_detection().module_id == "detect.cusum"
    _fit(window, qtbot)
    newer = window._session.results.get(doc_id, 0, "fit.levels")
    assert newer is not None

    _undo(window, qtbot)

    assert _table(window, doc_id) is not None, "setup: the discard was undone"
    assert window._session.results.get(doc_id, 0, "fit.levels") is newer


def test_only_the_two_fits_set_aside_last_keep_their_refit_inputs(window, qtbot, tmp_path):
    """The inputs hold a baseline track as long as the recording."""
    ids = []
    for name in ("a.dat", "b.dat", "c.dat"):
        ids.append(_open(window, tmp_path, name))
        _detect(window, qtbot)
        _fit(window, qtbot)
        _discard(window, qtbot)

    kept = [bool(record[2]) for record in window._level_fits_set_aside.values()]
    assert kept == [False, True, True]

    # ...and closing a recording lets its set-aside fit go.
    window._session.close_document(ids[1])
    assert [record[0].doc_id for record in window._level_fits_set_aside.values()] == [
        ids[0], ids[2]]
