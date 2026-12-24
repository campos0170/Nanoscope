"""S11-24: Undo and Redo of an edit keep the sub-state level fit.

Every Undo or Redo installs a new frame, and the fit was kept only while the very frame it was
fitted on was still stored: undoing one accept/reject click silently discarded every level.
Events whose span the step changes still lose theirs, and the status line says so.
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
EVENTS = [(10_000, 10_300), (30_000, 30_250), (50_000, 50_400), (70_000, 70_200)]


def _doc(folder):
    rng = np.random.default_rng(0)
    x = np.full(100_000, 100.0) + rng.normal(0.0, 1.5, 100_000)
    for s, e in EVENTS:
        x[s:e] -= 30.0
        x[(s + e) // 2:e] -= 12.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=folder / "pore.dat", format_name="synthetic", n_samples=x.size,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    return TraceDocument(meta=meta, channels=(np.ascontiguousarray(x, dtype=np.float32),))


@pytest.fixture
def fitted(qapp, qtbot, tmp_path):
    window = MainWindow()
    qtbot.addWidget(window)
    doc = _doc(tmp_path)
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    panel = window._analysis_panel
    panel._detection.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        panel.trigger_detection()
    qtbot.wait(20)
    window._fit_levels()
    qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=30_000)
    qtbot.wait(20)
    yield window, doc_id
    window._analysis_controller.abort()
    window._dirty = False


def _frame(window):
    return window._analysis_panel.current_detection().payload.df


def _assert_fit(window, doc_id, events):
    fit = window._session.results.get(doc_id, 0, "fit.levels")
    assert fit is not None and window._level_fit is fit, "the level fit was discarded"
    assert set(fit.payload["event_id"]) == set(events)
    assert window._act_export_levels.isEnabled()
    assert window._level_fit_frame is _frame(window), "anchored to the restored table"


def test_undo_and_redo_of_a_reject_keep_every_level(fitted, qtbot):
    window, doc_id = fitted
    ids = [int(i) for i in _frame(window)["event_id"]]
    rows = len(window._level_fit.payload)
    window._analysis_panel.set_event_accepted(ids[1], False)
    qtbot.wait(20)

    window._undo_events()
    qtbot.wait(20)

    _assert_fit(window, doc_id, ids)
    assert bool(_frame(window)["accepted"].all()), "setup: the reject was undone"
    assert "levels dropped" not in window.statusBar().currentMessage()

    window._redo_events()
    qtbot.wait(20)

    _assert_fit(window, doc_id, ids)
    assert len(window._level_fit.payload) == rows
    # ...and the re-fit inputs stayed with it.
    assert window._level_fit_inputs is not None


def test_undoing_a_resize_drops_only_that_events_levels_and_says_so(fitted, qtbot):
    window, doc_id = fitted
    ids = [int(i) for i in _frame(window)["event_id"]]
    window._open_event_inspector()
    insp = window._event_inspector
    insp.show_event(ids[0])
    start, end = (int(_frame(window).iloc[0][c]) for c in ("start_idx", "end_idx"))
    x = window._session.x_axis(doc_id).values
    insp._region.setRegion((float(x[start]), float(x[end - 60])))
    insp._region.sigRegionChangeFinished.emit(insp._region)
    qtbot.wait(20)
    assert int(_frame(window).iloc[0]["end_idx"]) != end, "setup: the span moved"
    assert ids[0] in set(window._level_fit.payload["event_id"]), "setup: re-fitted"

    window._undo_events()
    qtbot.wait(20)

    _assert_fit(window, doc_id, ids[1:])
    said = window.statusBar().currentMessage()
    assert said.startswith("Undone") and "dropped for 1 event(s)" in said, said
