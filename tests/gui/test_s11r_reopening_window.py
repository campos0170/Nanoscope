"""The window while a project reopens: it says what it is doing, and it always comes back.

The whole window is locked until the last recording is in. A header alone can take minutes to
read on a network drive, so the status bar says which recording is being read and offers
Cancel for as long as the lock holds. The Help windows only read, so they stay usable. Nothing
selected meanwhile brings File > Close recording back. An error nobody foresaw, in one
recording or in the restore itself, never leaves the window locked or in restore mode, never
costs the project file anything, and leaves the window as usable as a restore that went well:
clean, with Undo reaching the first edit, and with true reasons for what was left out.

The reads are held inside the worker thread, so a restore stays in flight for as long as a test
needs it to, on any machine.
"""
from __future__ import annotations

import json
import os
import threading
import zipfile
from pathlib import Path

import nanoscope  # noqa: F401  (headless-platform default before Qt loads)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtTest import QTest

from nanoscope.analysis import iv
from nanoscope.core.figure_library import figures
from nanoscope.gui.analysis_explorer import PAGE_IV
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.worker_thread import detached_count
from nanoscope.io.text import TextTraceReader

FS = 20_000.0


def _write_csv(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    current = 100.0 + rng.normal(0, 1.0, 60_000)
    for start in range(1_000, 58_000, 6_000):
        current[start:start + 300] -= 30.0
    pd.DataFrame({"time": np.arange(current.size) / FS, "current": current}).to_csv(
        path, index=False)


def _window(qtbot) -> MainWindow:
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    return window


def _open(qtbot, window, path: Path) -> str:
    count = len(window._session.documents())
    window.open_paths([str(path)])
    qtbot.waitUntil(lambda: len(window._session.documents()) == count + 1
                    and window._active_open is None and not window._open_queue, timeout=60_000)
    return window._session.doc_id_for_source(str(path.resolve()))


def _detect(qtbot, window, doc_id: str) -> None:
    window._file_dock.focus_document(doc_id)
    window._analysis_panel.detection_panel.detect_button.click()
    qtbot.waitUntil(lambda: window._session.results.get(doc_id, 0, "detect.schmitt") is not None
                    and not window._analysis_controller.is_busy(), timeout=60_000)


def _project(qtbot, folder: Path, *, names=("a.csv", "b.csv"), file="p.nanoscope",
             segment_of_first: bool = False) -> Path:
    """A saved project of the named recordings, the first with a detection."""
    window = _window(qtbot)
    docs = []
    for seed, name in enumerate(names):
        _write_csv(folder / name, seed + 1)
        docs.append(_open(qtbot, window, folder / name))
    _detect(qtbot, window, docs[0])
    if segment_of_first:
        segment = window._session.create_segment(docs[0], 0, 30_000, name="cut of a")
        _detect(qtbot, window, segment)
        window._session.create_segment(segment, 0, 10_000, name="cut of the cut")
    project = folder / file
    assert window._write_project(str(project))
    window.close()
    return project


def _records(project: Path) -> dict:
    with zipfile.ZipFile(project) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    return {name: len(manifest.get(name) or [])
            for name in ("documents", "segments", "calibrations", "layers", "results")}


def _hold(monkeypatch, name: str, phase: str):
    """Hold the header read ('probe') or the sample read ('load') of the file ``name``."""
    gate, entered = threading.Event(), threading.Event()
    real = getattr(TextTraceReader, phase)

    def held(reader, *args, **kwargs):
        if reader.path.name == name and not gate.is_set():
            entered.set()
            gate.wait(30)
        return real(reader, *args, **kwargs)

    monkeypatch.setattr(TextTraceReader, phase, held)
    return gate, entered


def _reopen(window, project: Path) -> list:
    restored: list = []
    window.projectRestored.connect(lambda: restored.append(True))
    window._open_project(str(project))
    return restored


def _banner(window) -> str:
    return "" if window._info_bar.isHidden() else window._info_bar._label.text()


def _names(window) -> list[str]:
    return sorted(doc.display_name for doc in window._session.documents())


class _Hides(QtCore.QObject):
    def __init__(self, widget) -> None:
        super().__init__()
        self.count = 0
        widget.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QtCore.QEvent.Type.Hide:
            self.count += 1
        return False


# -- what the locked window says ------------------------------------------------------------
def test_each_read_of_a_reopening_project_is_named_and_can_be_cancelled(qtbot, tmp_path,
                                                                       monkeypatch):
    project = _project(qtbot, tmp_path)
    window = _window(qtbot)
    window.statusBar().showMessage("A line from before the project was opened")
    header, reading_header = _hold(monkeypatch, "b.csv", "probe")
    samples, reading_samples = _hold(monkeypatch, "b.csv", "load")
    hides = _Hides(window._progress)
    restored = _reopen(window, project)
    line = "Reopening p.nanoscope: recording 2 of 2 (b.csv)"

    qtbot.waitUntil(reading_header.is_set, timeout=60_000)
    assert window.statusBar().currentMessage() == line
    assert window._progress.isVisible()
    assert (window._progress.minimum(), window._progress.maximum()) == (0, 0)
    assert window._cancel_btn.isVisible() and window._cancel_btn.isEnabled()

    window.statusBar().showMessage("another message", 50)     # ...and when it has gone:
    qtbot.waitUntil(lambda: window.statusBar().currentMessage() == line, timeout=10_000)

    header.set()
    qtbot.waitUntil(reading_samples.is_set, timeout=60_000)
    assert window.statusBar().currentMessage() == line
    assert window._progress.isVisible() and window._progress.format() == "Opening b.csv…"
    assert window._progress.maximum() == 100
    assert hides.count == 0, "the bar flickered between two reads"

    samples.set()
    qtbot.waitUntil(lambda: bool(restored), timeout=60_000)
    assert not window._progress.isVisible() and not window._cancel_btn.isVisible()
    assert window.statusBar().currentMessage() == "Project restored."
    window.statusBar().showMessage("later", 50)
    qtbot.waitUntil(lambda: window.statusBar().currentMessage() == "", timeout=10_000)


def test_cancel_during_a_header_read_leaves_neither_line_nor_bar(qtbot, tmp_path, monkeypatch):
    project = _project(qtbot, tmp_path)
    window = _window(qtbot)
    header, reading_header = _hold(monkeypatch, "b.csv", "probe")
    restored = _reopen(window, project)
    qtbot.waitUntil(reading_header.is_set, timeout=60_000)
    assert window._cancel_btn.isVisible() and window._cancel_btn.isEnabled()

    window._cancel_btn.click()

    qtbot.waitUntil(lambda: bool(restored), timeout=60_000)
    header.set()
    assert window.centralWidget().isEnabled()
    assert not window._progress.isVisible() and not window._cancel_btn.isVisible()
    assert window.statusBar().currentMessage().startswith("Project restore cancelled")


def test_a_second_project_opened_meanwhile_takes_the_line_over(qtbot, tmp_path, monkeypatch):
    first = _project(qtbot, tmp_path)
    second = _project(qtbot, tmp_path, names=("c.csv",), file="q.nanoscope")
    window = _window(qtbot)
    header, reading_header = _hold(monkeypatch, "b.csv", "probe")
    other, reading_other = _hold(monkeypatch, "c.csv", "probe")
    restored = _reopen(window, first)
    qtbot.waitUntil(reading_header.is_set, timeout=60_000)

    window._open_project(str(second))

    qtbot.waitUntil(reading_other.is_set, timeout=60_000)
    assert window.statusBar().currentMessage() == (
        "Reopening q.nanoscope: recording 1 of 1 (c.csv); "
        "a run that would not stop is still finishing")     # b.csv's header is still being read
    assert window._progress.isVisible() and window._cancel_btn.isEnabled()
    header.set()
    other.set()
    qtbot.waitUntil(lambda: bool(restored), timeout=60_000)
    assert _names(window) == ["c.csv"]
    assert not window._progress.isVisible() and not window._cancel_btn.isVisible()
    assert window.statusBar().currentMessage() == "Project restored."


def test_a_run_that_would_not_stop_is_said_while_it_runs(qtbot, tmp_path, monkeypatch):
    """The second open cannot stop the header read of the first; the restore's line takes over
    the message that said so, so the line says it, until the run has finished."""
    first = _project(qtbot, tmp_path)
    second = _project(qtbot, tmp_path, names=("c.csv", "d.csv"), file="q.nanoscope")
    window = _window(qtbot)
    qtbot.waitUntil(lambda: detached_count() == 0, timeout=60_000)
    header, reading_header = _hold(monkeypatch, "b.csv", "probe")
    second_header, reading_second = _hold(monkeypatch, "c.csv", "probe")
    last_header, reading_last = _hold(monkeypatch, "d.csv", "probe")
    restored = _reopen(window, first)
    qtbot.waitUntil(reading_header.is_set, timeout=60_000)

    window._open_project(str(second))

    qtbot.waitUntil(reading_second.is_set, timeout=60_000)
    assert window.statusBar().currentMessage() == (
        "Reopening q.nanoscope: recording 1 of 2 (c.csv); "
        "a run that would not stop is still finishing")
    header.set()
    qtbot.waitUntil(lambda: detached_count() == 0, timeout=60_000)
    second_header.set()
    qtbot.waitUntil(reading_last.is_set, timeout=60_000)
    assert window.statusBar().currentMessage() == (
        "Reopening q.nanoscope: recording 2 of 2 (d.csv)")
    last_header.set()
    qtbot.waitUntil(lambda: bool(restored), timeout=60_000)
    assert window.statusBar().currentMessage() == "Project restored."


def test_the_help_windows_stay_usable(qtbot, tmp_path, monkeypatch):
    project = _project(qtbot, tmp_path)
    window = _window(qtbot)
    window._act_user_guide.trigger()                  # read before, and left open
    header, reading_header = _hold(monkeypatch, "b.csv", "probe")
    restored = _reopen(window, project)
    qtbot.waitUntil(reading_header.is_set, timeout=60_000)

    for action, attribute in ((window._act_user_guide, "_user_guide_window"),
                              (window._act_keyboard_shortcuts, "_user_guide_window"),
                              (window._act_about, "_build_info_dialog")):
        assert action.isEnabled()
        action.trigger()
        help_window = getattr(window, attribute)
        assert help_window.isVisible() and help_window.isEnabled(), action.text()

    header.set()
    qtbot.waitUntil(lambda: bool(restored), timeout=60_000)


def test_a_selection_made_meanwhile_does_not_bring_close_recording_back(qtbot, tmp_path,
                                                                        monkeypatch):
    project = _project(qtbot, tmp_path)
    window = _window(qtbot)
    header, reading_header = _hold(monkeypatch, "b.csv", "probe")
    restored = _reopen(window, project)
    qtbot.waitUntil(reading_header.is_set, timeout=60_000)

    window._file_dock.focus_document(window._session.documents()[0].doc_id)

    assert window._current_selection is not None
    assert not window._act_close_recording.isEnabled()
    window.activateWindow()
    key = window._act_close_recording.shortcuts()[0][0]
    QTest.keyClick(window, key.key(), key.keyboardModifiers())
    assert _names(window) == ["a.csv"]
    header.set()
    qtbot.waitUntil(lambda: bool(restored), timeout=60_000)
    assert window._act_close_recording.isEnabled()


# -- errors nobody foresaw ------------------------------------------------------------------
@pytest.mark.parametrize("failing", ["a.csv", "cut of a"])
def test_an_error_in_one_recording_is_reported_and_costs_nothing(qtbot, tmp_path, monkeypatch,
                                                                 failing):
    project = _project(qtbot, tmp_path, segment_of_first=True)
    saved = _records(project)
    window = _window(qtbot)
    add_result = window._session.add_result

    def fails(result):
        if window._session.document(result.doc_id).display_name == failing:
            raise TypeError("injected")
        return add_result(result)

    monkeypatch.setattr(window._session, "add_result", fails)
    restored = _reopen(window, project)
    qtbot.waitUntil(lambda: bool(restored), timeout=60_000)

    assert not window._restoring and window.centralWidget().isEnabled()
    assert not window._progress.isVisible()
    others = {"a.csv": ["b.csv"], "cut of a": ["a.csv", "b.csv"]}[failing]
    assert _names(window) == others
    banner = _banner(window)
    assert f"“{failing}”" in banner and "TypeError: injected" in banner, banner
    if failing == "a.csv":
        for cut in ("cut of a", "cut of the cut"):
            assert f"“{cut}” (its parent recording could not be reopened)" in banner, banner
    else:
        assert ("“cut of the cut” (the segment it was cut from could not be reopened)"
                in banner), banner

    monkeypatch.setattr(window._session, "add_result", add_result)
    assert window._save_project()
    assert _records(project) == saved


@pytest.mark.parametrize("how", ["read cannot start", "file missing", "cancelled"])
def test_every_cut_of_a_recording_left_out_gets_the_true_reason(qtbot, tmp_path, monkeypatch,
                                                                how):
    project = _project(qtbot, tmp_path, segment_of_first=True)
    window = _window(qtbot)
    header = None
    if how == "read cannot start":
        start = window._controller.start

        def fails(path, sample_range=None):
            if path.name == "a.csv":
                raise RuntimeError("injected")
            return start(path, sample_range)

        monkeypatch.setattr(window._controller, "start", fails)
    elif how == "file missing":
        (tmp_path / "a.csv").unlink()
    else:
        header, reading_header = _hold(monkeypatch, "a.csv", "probe")
    restored = _reopen(window, project)
    if header is not None:
        qtbot.waitUntil(reading_header.is_set, timeout=60_000)
        window._cancel_btn.click()
    qtbot.waitUntil(lambda: bool(restored), timeout=60_000)
    if header is not None:
        header.set()

    why = ("its parent recording was not loaded" if how == "cancelled"
           else "its parent recording could not be reopened")
    banner = _banner(window)
    for cut in ("cut of a", "cut of the cut"):
        assert f"“{cut}” ({why})" in banner, banner
    assert "not in this project" not in banner, banner


def test_a_recording_that_fails_late_does_not_leave_the_project_unsaved(qtbot, tmp_path,
                                                                        monkeypatch):
    project = _project(qtbot, tmp_path)
    window = _window(qtbot)
    note = window._note_source_change           # the last step: the event table is in by now

    def fails(doc_id):
        if window._session.document(doc_id).display_name == "a.csv":
            raise TypeError("injected")
        return note(doc_id)

    monkeypatch.setattr(window, "_note_source_change", fails)
    restored = _reopen(window, project)
    qtbot.waitUntil(lambda: bool(restored), timeout=60_000)

    assert _names(window) == ["b.csv"]
    assert window.windowTitle() == "NanoScope — p.nanoscope"
    assert not window._dirty


def _measure(window, doc_id: str, i0: int, i1: int) -> None:
    window._file_dock.focus_document(doc_id)
    panel = window._analysis_panel.measure_panel
    panel.set_active(True)
    x = window._session.x_axis(doc_id).values
    window._trace_view.set_measure_region(float(x[i0]), float(x[i1]))
    QtWidgets.QApplication.processEvents()
    assert panel.add_current()


def test_undo_reaches_the_first_edit_after_a_restore_that_was_given_up(qtbot, tmp_path,
                                                                       monkeypatch):
    _write_csv(tmp_path / "a.csv", 1)
    first = _window(qtbot)
    doc_id = _open(qtbot, first, tmp_path / "a.csv")
    _detect(qtbot, first, doc_id)
    _measure(first, doc_id, 2_000, 5_000)
    first._open_iv()
    first._iv_window._points = [iv.IVPoint(v, 100 * v + 2, "pA", "measured", str(i), f"run {i}")
                                for i, v in enumerate((-.2, -.5, -.8, -1.0))]
    first._iv_window._redraw()
    assert first._save_analysis_figure(PAGE_IV, "One") is not None
    project = tmp_path / "p.nanoscope"
    assert first._write_project(str(project))
    first.close()

    window = _window(qtbot)

    def fails(*args, **kwargs):
        raise TypeError("injected")

    monkeypatch.setattr(window, "_select_after_restore", fails)
    restored = _reopen(window, project)
    qtbot.waitUntil(lambda: bool(restored), timeout=60_000)
    measurements = window._analysis_panel.measure_panel

    _measure(window, window._session.documents()[0].doc_id, 12_000, 15_000)
    assert len(measurements.measurements_df) == 2
    window._act_undo.trigger()
    assert len(measurements.measurements_df) == 1

    saved_figure, = figures(window._analytical_workspace)
    window._delete_saved_figures((saved_figure.artifact_id,))
    assert not figures(window._analytical_workspace)
    window._act_undo.trigger()
    assert [a.payload["name"] for a in figures(window._analytical_workspace)] == ["One"]
    window._dirty = False


def test_a_read_that_cannot_start_is_reported_and_the_restore_goes_on(qtbot, tmp_path,
                                                                      monkeypatch):
    project = _project(qtbot, tmp_path, names=("a.csv", "b.csv", "c.csv"))
    saved = _records(project)
    window = _window(qtbot)
    start = window._controller.start

    def fails(path, sample_range=None):
        if path.name == "b.csv":
            raise RuntimeError("injected")
        return start(path, sample_range)

    monkeypatch.setattr(window._controller, "start", fails)
    restored = _reopen(window, project)
    qtbot.waitUntil(lambda: bool(restored), timeout=60_000)

    assert not window._restoring and window.centralWidget().isEnabled()
    assert _names(window) == ["a.csv", "c.csv"]
    assert "“b.csv” could not be opened (RuntimeError: injected)" in _banner(window)
    assert window._save_project()
    assert _records(project) == saved


@pytest.mark.parametrize("failing", ["_select_after_restore", "_rederive_segments", "probe"])
def test_an_error_in_the_restore_itself_ends_it_and_spares_the_file(qtbot, tmp_path,
                                                                    monkeypatch, failing):
    project = _project(qtbot, tmp_path, segment_of_first=True)
    on_disk = project.read_bytes()
    window = _window(qtbot)

    def fails(*args, **kwargs):
        raise TypeError("injected")

    if failing == "probe":
        probe = window._controller.probe
        monkeypatch.setattr(window._controller, "probe",
                            lambda path: fails() if path.name == "b.csv" else probe(path))
    else:
        monkeypatch.setattr(window, failing, fails)
    asked: list = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (asked.append(True), ("", ""))[1]))
    restored = _reopen(window, project)
    qtbot.waitUntil(lambda: bool(restored), timeout=60_000)

    assert not window._restoring and window.centralWidget().isEnabled()
    assert not window._progress.isVisible()
    assert "could not be reopened completely (TypeError: injected)" in _banner(window)
    assert window.windowTitle() == "NanoScope"
    window._save_project()
    assert asked, "Save wrote over the project it could not reopen"
    assert project.read_bytes() == on_disk
