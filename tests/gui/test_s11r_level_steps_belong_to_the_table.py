"""The level steps on the trace belong to the event table they were fitted on.

One recording and channel can hold a table per detector. With levels fitted on one of them and
another on screen, the trace drew the steps while the Event inspector, the gallery and the
Summary showed none, as they should.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pyqtgraph as pg
import pytest

from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
N = 100_000
SCHMITT, CUSUM = "detect.schmitt", "detect.cusum"


def _csv(folder, name: str, seed: int = 5):
    rng = np.random.default_rng(seed)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    for s in range(5_000, 90_000, 10_000):
        x[s:s + 400] -= 30.0
        x[s + 200:s + 400] -= 12.0
    t = np.arange(N, dtype=np.float64) / FS
    path = folder / name
    pd.DataFrame({"time": np.round(t, 6), "current": np.round(x, 4)}).to_csv(path, index=False)
    return path


def _new_window(qtbot) -> MainWindow:
    w = MainWindow()
    qtbot.addWidget(w)
    return w


@pytest.fixture
def window(qapp, qtbot):
    w = _new_window(qtbot)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _open(window, qtbot, path) -> str:
    window.open_paths([str(path)])
    qtbot.waitUntil(lambda: window._active_open is None and not window._open_queue,
                    timeout=30_000)
    return window._session.doc_id_for_source(str(path.resolve()))


def _select(window, qtbot, doc_id) -> None:
    window._file_dock.focus_document(doc_id)
    window._on_selection(doc_id, 0)
    qtbot.wait(20)


def _show(window, qtbot, detector: str) -> None:
    combo = window._analysis_panel.detection_panel.detector_combo
    combo.setCurrentIndex(combo.findData(detector))
    qtbot.wait(20)


def _detect(window, qtbot, detector: str) -> None:
    _show(window, qtbot, detector)
    panel = window._analysis_panel
    panel.detection_panel.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        panel.trigger_detection()
    qtbot.wait(20)
    assert panel.current_detection().module_id == detector


def _fit(window, qtbot) -> None:
    window._act_fit_levels.trigger()
    qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=60_000)
    qtbot.wait(20)
    assert window._level_fit is not None


def _steps(window) -> int:
    """How many level steps the trace draws (the level ink is the plot item at z 6)."""
    return sum(len(item.getData()[0]) // 3
               for items in window._trace_view._overlays.values() for item in items
               if isinstance(item, pg.PlotDataItem) and item.zValue() == 6)


def _expect(window, table: str, drawn: int) -> None:
    assert window._analysis_panel.current_detection().module_id == table
    assert _steps(window) == drawn, (table, _steps(window))


def test_the_steps_show_over_the_fitted_table_only(window, qtbot, tmp_path):
    doc_id = _open(window, qtbot, _csv(tmp_path, "a.csv"))
    _select(window, qtbot, doc_id)
    _detect(window, qtbot, SCHMITT)
    window._open_event_inspector()
    _fit(window, qtbot)
    drawn = len(window._level_fit.payload)
    _expect(window, SCHMITT, drawn)

    _detect(window, qtbot, CUSUM)           # some of its spans match the fitted ones exactly
    _expect(window, CUSUM, 0)
    assert window._event_inspector._levels is None

    _show(window, qtbot, SCHMITT)
    _expect(window, SCHMITT, drawn)
    _show(window, qtbot, CUSUM)
    _expect(window, CUSUM, 0)

    _fit(window, qtbot)                     # a fit on this table takes the steps over
    drawn = len(window._level_fit.payload)
    _expect(window, CUSUM, drawn)
    _show(window, qtbot, SCHMITT)
    _expect(window, SCHMITT, 0)


def test_a_fit_put_down_for_another_recording_is_still_placed(window, qtbot, tmp_path):
    a = _open(window, qtbot, _csv(tmp_path, "a.csv"))
    b = _open(window, qtbot, _csv(tmp_path, "b.csv", seed=6))
    _select(window, qtbot, a)
    _detect(window, qtbot, SCHMITT)
    _fit(window, qtbot)
    drawn = len(window._level_fit.payload)
    _detect(window, qtbot, CUSUM)           # a's table on screen is now not the fitted one
    _select(window, qtbot, b)
    _detect(window, qtbot, SCHMITT)
    _fit(window, qtbot)                     # b's fit is the one in hand

    _select(window, qtbot, a)

    _expect(window, CUSUM, 0)
    _show(window, qtbot, SCHMITT)
    _expect(window, SCHMITT, drawn)


def test_undo_and_redo_of_a_curation_step_keep_the_steps(window, qtbot, tmp_path):
    doc_id = _open(window, qtbot, _csv(tmp_path, "a.csv"))
    _select(window, qtbot, doc_id)
    _detect(window, qtbot, SCHMITT)
    _fit(window, qtbot)
    drawn = len(window._level_fit.payload)
    first = int(window._analysis_panel.current_detection().payload.df["event_id"].iloc[0])
    window._analysis_panel.set_event_accepted(first, False)
    qtbot.wait(20)
    rejected = _steps(window)
    assert rejected < drawn

    window._undo_events()
    qtbot.wait(20)
    _expect(window, SCHMITT, drawn)
    window._redo_events()
    qtbot.wait(20)
    _expect(window, SCHMITT, rejected)


@pytest.mark.parametrize("on_screen_at_save", [SCHMITT, CUSUM])
def test_a_reopened_project_draws_them_over_the_fitted_table_only(window, qtbot, tmp_path,
                                                                  on_screen_at_save):
    doc_id = _open(window, qtbot, _csv(tmp_path, "a.csv"))
    _select(window, qtbot, doc_id)
    _detect(window, qtbot, CUSUM)
    _detect(window, qtbot, SCHMITT)
    _fit(window, qtbot)                     # a reopened fit goes to the table its levels tile
    drawn = len(window._level_fit.payload)
    _show(window, qtbot, on_screen_at_save)
    project = tmp_path / "study.nanoscope"
    assert window._write_project(str(project))
    window._dirty = False

    again = _new_window(qtbot)
    with qtbot.waitSignal(again.projectRestored, timeout=60_000):
        again._open_project(str(project))
    qtbot.wait(50)

    _expect(again, on_screen_at_save, drawn if on_screen_at_save == SCHMITT else 0)
    _show(again, qtbot, SCHMITT)
    _expect(again, SCHMITT, drawn)
    _show(again, qtbot, CUSUM)
    _expect(again, CUSUM, 0)
    again._analysis_controller.abort()
    again._dirty = False
