"""An emptied, unnamed session is not unsaved (sweep 11, S11-77).

The Analysis panel's settings, filed in the live workspace, count as work to lose even with
nothing else in the session. Writing a recovery copy filed them; and so did closing the last
recording of a low sample rate, whose narrower frequency boxes moved as they widened again.
Either way, after "Close and discard the events" the empty window kept its bullet and Quit
asked to save nothing. So did a setting changed before the recording was closed: the settings
left on the form then are not unsaved work, and only a change made afterwards is. Which of
two recordings is closed last makes no difference, and the recovery copies of what was
discarded are not offered at the next start.
"""
from __future__ import annotations

import os
from pathlib import Path

import nanoscope  # noqa: F401  (headless-platform default before Qt loads)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

from nanoscope.core.analysis_workspace import ANALYSIS_PANEL_ARTIFACT_ID
from nanoscope.gui.main_window import MainWindow


def _write_csv(path: Path, fs: float) -> None:
    rng = np.random.default_rng(8)
    current = 100.0 + rng.normal(0, 1.0, 60_000)
    for start in range(1_000, 58_000, 6_000):
        current[start:start + 300] -= 30.0
    pd.DataFrame({"time": np.arange(current.size) / fs, "current": current}).to_csv(
        path, index=False)


@pytest.mark.parametrize("fs", [50_000.0, 20_000.0])
def test_an_emptied_session_is_clean_after_a_recovery_copy(qtbot, tmp_path, fs):
    csv = tmp_path / "rec.csv"
    _write_csv(csv, fs)
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    window.open_paths([str(csv)])
    qtbot.waitUntil(lambda: len(window._session.documents()) == 1
                    and window._active_open is None and not window._open_queue, timeout=60_000)
    doc_id = window._session.doc_id_for_source(str(csv.resolve()))
    window._analysis_panel.detection_panel.detect_button.click()
    qtbot.waitUntil(lambda: window._session.results.get(doc_id, 0, "detect.schmitt") is not None
                    and not window._analysis_controller.is_busy(), timeout=60_000)

    snapshot = window._capture_recovery_snapshot(window._session_revision)

    kept = [artifact.artifact_id for artifact in snapshot.state.workspace.artifacts]
    assert ANALYSIS_PANEL_ARTIFACT_ID in kept, kept      # the copy itself has the settings

    window._close_current()                              # File > Close recording

    assert not window._session.documents()
    assert not window._has_work_to_lose()
    assert not window.windowTitle().startswith("•"), window.windowTitle()


@pytest.mark.parametrize("then_undone", [False, True])
def test_settings_left_on_the_form_of_an_emptied_session_are_not_unsaved_work(
        qtbot, tmp_path, then_undone):
    first, second = tmp_path / "rec.csv", tmp_path / "next.csv"
    _write_csv(first, 50_000.0)
    _write_csv(second, 50_000.0)
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    asked: list = []
    window._confirm_close_choice = lambda: (asked.append(True), "cancel")[1]

    def open_recording(path):
        window.open_paths([str(path)])
        qtbot.waitUntil(lambda: len(window._session.documents()) == 1
                        and window._active_open is None and not window._open_queue,
                        timeout=60_000)
        return window._session.doc_id_for_source(str(path.resolve()))

    doc_id = open_recording(first)
    threshold = window._analysis_panel.detection_panel.k_in
    threshold.setValue(6.0)                              # a setting changed...
    qtbot.wait(900)
    if then_undone:
        window._act_undo.trigger()                       # ...and taken back
        qtbot.wait(100)
    assert window.windowTitle().startswith("•")
    window._analysis_panel.detection_panel.detect_button.click()
    qtbot.waitUntil(lambda: window._session.results.get(doc_id, 0, "detect.schmitt") is not None
                    and not window._analysis_controller.is_busy(), timeout=60_000)

    window._close_current()                              # File > Close recording
    qtbot.wait(100)

    assert not window._session.documents()
    assert window.windowTitle() == "NanoScope"
    assert not window._has_work_to_lose()

    open_recording(second)                               # ...and no mark comes back
    assert window.windowTitle() == "NanoScope"
    window._close_current()

    threshold.setValue(5.5)                              # a change in the empty window
    qtbot.wait(900)
    assert window.windowTitle().startswith("•")
    window.close()
    assert asked == [True], "Quit did not ask about the change"


def _open_recording(qtbot, window, path: Path) -> str:
    count = len(window._session.documents())
    window.open_paths([str(path)])
    qtbot.waitUntil(lambda: len(window._session.documents()) == count + 1
                    and window._active_open is None and not window._open_queue,
                    timeout=60_000)
    return window._session.doc_id_for_source(str(path.resolve()))


def _detect(qtbot, window, doc_id: str) -> None:
    window._file_dock.focus_document(doc_id)
    window._analysis_panel.detection_panel.detect_button.click()
    qtbot.waitUntil(lambda: window._session.results.get(doc_id, 0, "detect.schmitt") is not None
                    and not window._analysis_controller.is_busy(), timeout=60_000)


def _change_threshold(qtbot, window, value: float) -> None:
    window._analysis_panel.detection_panel.k_in.setValue(value)
    qtbot.wait(900)


def _two_recordings(qtbot, tmp_path, asked: list):
    """A window holding two recordings; Quit records that it asked, and stays open."""
    paths = tmp_path / "rec.csv", tmp_path / "other.csv"
    for path in paths:
        _write_csv(path, 50_000.0)
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    window._confirm_close_choice = lambda: (asked.append(True), "cancel")[1]
    return window, [_open_recording(qtbot, window, path) for path in paths]


@pytest.mark.parametrize("change", [False, True])
@pytest.mark.parametrize("last", ["with events", "without events"])
def test_the_order_two_recordings_are_closed_in_does_not_matter(qtbot, tmp_path, last, change):
    asked: list = []
    window, (with_events, without) = _two_recordings(qtbot, tmp_path, asked)
    window._file_dock.focus_document(with_events)
    if change:
        _change_threshold(qtbot, window, 6.0)
    _detect(qtbot, window, with_events)

    order = (without, with_events) if last == "with events" else (with_events, without)
    for doc_id in order:
        window._close_document(doc_id)                   # the Files dock's Close
        qtbot.wait(100)

    assert not window._session.documents()
    assert window.windowTitle() == "NanoScope"
    window.close()
    assert not asked


def test_a_setting_changed_after_the_discard_is_still_unsaved(qtbot, tmp_path):
    asked: list = []
    window, (with_events, without) = _two_recordings(qtbot, tmp_path, asked)
    _detect(qtbot, window, with_events)
    window._close_document(with_events)

    window._file_dock.focus_document(without)
    _change_threshold(qtbot, window, 6.0)
    window._close_document(without)

    assert window.windowTitle().startswith("•")
    window.close()
    assert asked == [True], "Quit did not ask about the change"


def _write_recovery_copy(qtbot, window) -> None:
    window._flush_recovery_now()
    controller = window._recovery_controller
    qtbot.waitUntil(lambda: not controller.is_busy() and not controller.has_pending(),
                    timeout=60_000)


def _discard_close_with_recovery_on(qtbot, tmp_path, asked: list):
    """One recording, detected and written to a recovery copy, then closed with discard."""
    csv = tmp_path / "rec.csv"
    _write_csv(csv, 50_000.0)
    window = MainWindow(recovery_root=tmp_path / "recovery")
    qtbot.addWidget(window)
    window.show()
    window._confirm_close_choice = lambda: (asked.append(True), "cancel")[1]
    doc_id = _open_recording(qtbot, window, csv)
    _change_threshold(qtbot, window, 6.0)
    _detect(qtbot, window, doc_id)
    _write_recovery_copy(qtbot, window)
    assert "Recovery copy saved" in window._recovery_label.text()
    window._close_current()
    qtbot.wait(100)
    return window


def test_the_next_start_does_not_offer_what_was_discarded(qtbot, tmp_path):
    asked: list = []
    window = _discard_close_with_recovery_on(qtbot, tmp_path, asked)
    assert window.windowTitle() == "NanoScope"
    assert window._recovery_label.text() == ""
    window.close()
    assert not asked

    after = MainWindow(recovery_root=tmp_path / "recovery")
    qtbot.addWidget(after)
    assert not after._recovery_store.list_candidates()


def _saved_project(qtbot, tmp_path) -> Path:
    csv, project = tmp_path / "saved.csv", tmp_path / "finished.nanoscope"
    _write_csv(csv, 50_000.0)
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    _detect(qtbot, window, _open_recording(qtbot, window, csv))
    window._project_path = str(project)
    assert window._run_save()
    window.close()
    return project


@pytest.mark.parametrize("a_project_opened_first", [False, True])
def test_a_quit_that_asks_nothing_leaves_nothing_to_offer(
        qtbot, tmp_path, a_project_opened_first):
    """A calibration alone: neither the close, nor Open Project, nor Quit asks, so the next
    start may not either."""
    asked: list = []
    csv = tmp_path / "rec.csv"
    _write_csv(csv, 50_000.0)
    project = _saved_project(qtbot, tmp_path) if a_project_opened_first else None
    window = MainWindow(recovery_root=tmp_path / "recovery")
    qtbot.addWidget(window)
    window.show()
    window._confirm_close_choice = lambda: (asked.append(True), "cancel")[1]
    _open_recording(qtbot, window, csv)
    window._calibration_panel._gain.setText("2")
    window._calibration_panel._apply()
    _write_recovery_copy(qtbot, window)
    assert "Recovery copy saved" in window._recovery_label.text()
    window._close_current()
    if project is not None:
        with qtbot.waitSignal(window.projectRestored, timeout=60_000):
            window._open_project(str(project))
        assert len(window._session.documents()) == 1
        assert window._recovery_label.text() == "", "the opened project has no copy yet"
    window.close()
    assert not asked

    after = MainWindow(recovery_root=tmp_path / "recovery")
    qtbot.addWidget(after)
    assert not after._recovery_store.list_candidates()


def test_a_change_after_the_discard_still_gets_a_recovery_copy(qtbot, tmp_path):
    window = _discard_close_with_recovery_on(qtbot, tmp_path, [])
    _change_threshold(qtbot, window, 5.5)
    _write_recovery_copy(qtbot, window)
    assert "Recovery copy saved" in window._recovery_label.text()

    window._dirty = False                                # the process dies here
    window._recovery_controller.abort()
    window._recovery_store.release_liveness()

    after = MainWindow(recovery_root=tmp_path / "recovery")
    qtbot.addWidget(after)
    assert len(after._recovery_store.list_candidates()) == 1
