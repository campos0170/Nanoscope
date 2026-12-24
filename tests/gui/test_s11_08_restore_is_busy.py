"""A project that is still reopening its recordings takes no edit (sweep 11, S11-08).

The restore lasts as long as the slowest recording takes to read. The window used to stay
fully live meanwhile: File > Save Project rewrote the file from the recordings loaded so far
(a curated recording still loading was gone from the project), and an accept/reject or a
re-run of Detect made in that time was neither marked unsaved nor undoable, so Quit dropped
it without asking.

The second recording's load is held here, so the restore is in flight for as long as a test
needs it to be, on any machine.
"""
from __future__ import annotations

import io
import json
import os
import types
import zipfile
from pathlib import Path

import nanoscope  # noqa: F401  (headless-platform default before Qt loads)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtCore, QtWidgets

from nanoscope.gui.main_window import MainWindow

_REAL_CONFIRM = MainWindow._confirm_close_choice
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


def _idle(window) -> bool:
    return window._active_open is None and not window._open_queue


def _doc_of(window, path: Path):
    return window._session.doc_id_for_source(str(path.resolve()))


def _table(window, doc_id):
    result = window._session.results.get(doc_id, 0, "detect.schmitt")
    return None if result is None else result.payload.df


def _accepted(window, doc_id) -> tuple[int, int]:
    df = _table(window, doc_id)
    return int(df["accepted"].sum()), int(len(df))


def _file_tables(project: Path) -> dict[str, tuple[int, int]]:
    """{recording name: (accepted, rows)} for every table the project file holds."""
    out = {}
    with zipfile.ZipFile(project) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for record in manifest["results"]:
            df = pd.read_parquet(io.BytesIO(archive.read(record["events"])))
            out[Path(record["doc_id"]).name] = (int(df["accepted"].sum()), int(len(df)))
        assert len(manifest["documents"]) == 2, manifest["documents"]
    return out


@pytest.fixture
def project(qtbot, tmp_path, monkeypatch):
    """Two recordings, each with a detection and one event rejected, saved and closed."""
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    _write_csv(first, 1)
    _write_csv(second, 2)
    window = _window(qtbot)
    for csv in (first, second):
        count = len(window._session.documents())
        window.open_paths([str(csv)])
        qtbot.waitUntil(lambda: len(window._session.documents()) == count + 1
                        and _idle(window), timeout=60_000)
        doc_id = _doc_of(window, csv)
        window._file_dock.focus_document(doc_id)
        window._analysis_panel.detection_panel.detect_button.click()
        qtbot.waitUntil(lambda: _table(window, doc_id) is not None, timeout=60_000)
        window._analysis_panel.set_event_accepted(1, False)
    path = tmp_path / "study.nanoscope"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(path), "")))
    assert window._save_project_as()
    window.close()
    saved = _file_tables(path)
    assert set(saved) == {"first.csv", "second.csv"}
    return types.SimpleNamespace(path=path, first=first, second=second, saved=saved)


def _open_and_hold(qtbot, monkeypatch, project):
    """Open the project; the first recording lands, the second one's read is held back."""
    window = _window(qtbot)
    held: list[Path] = []
    real_probe = window._controller.probe

    def probe(path):
        if Path(path).name == project.second.name and not held:
            held.append(path)
            return
        real_probe(path)

    monkeypatch.setattr(window._controller, "probe", probe)
    done: list[bool] = []
    window.projectRestored.connect(lambda: done.append(True))
    window._open_project(str(project.path))
    qtbot.waitUntil(lambda: bool(held), timeout=60_000)
    assert window._restoring and len(window._session.documents()) == 1

    def finish():
        real_probe(held[0])
        qtbot.waitUntil(lambda: bool(done), timeout=60_000)

    return window, finish


def _file_menu_action(window, label: str):
    for action in window._file_menu.actions():
        if action.text().replace("&", "").startswith(label):
            return action
    raise AssertionError(label)


def _menu_bar_menus(window) -> dict[str, QtWidgets.QMenu]:
    bar = window.menuBar()
    return {menu.title().replace("&", ""): menu
            for menu in bar.findChildren(QtWidgets.QMenu) if menu.parent() == bar}


def test_a_save_during_a_restore_leaves_the_file_whole(qtbot, monkeypatch, project):
    window, finish = _open_and_hold(qtbot, monkeypatch, project)
    before = project.path.read_bytes()

    assert not _file_menu_action(window, "Save Project…").isEnabled()
    assert window._save_project() is False           # the door Ctrl+S and every Save share
    assert window._save_project_as() is False

    assert project.path.read_bytes() == before
    assert "still reopening" in window.statusBar().currentMessage()

    finish()
    assert len(window._session.documents()) == 2
    assert window._save_project()                    # ...and saving works again afterwards
    assert _file_tables(project.path) == project.saved


def test_the_window_takes_no_edit_while_it_restores(qtbot, monkeypatch, project):
    window, finish = _open_and_hold(qtbot, monkeypatch, project)
    panel = window._analysis_panel.detection_panel
    menus = _menu_bar_menus(window)

    assert not window.centralWidget().isEnabled()
    for dock in window.findChildren(QtWidgets.QDockWidget):
        assert not dock.isEnabled(), dock.windowTitle()
    assert not panel.detect_button.isEnabled()
    for title in ("Edit", "View", "Detect", "Events", "Analysis"):
        assert not menus[title].isEnabled(), title
    for label in ("Open…", "Save Project…", "Save Project As…", "Close recording"):
        assert not _file_menu_action(window, label).isEnabled(), label
    for label in ("Open Project…", "Quit"):
        assert _file_menu_action(window, label).isEnabled(), label
    assert menus["Help"].isEnabled()

    finish()
    assert window.centralWidget().isEnabled()
    for dock in window.findChildren(QtWidgets.QDockWidget):
        assert dock.isEnabled(), dock.windowTitle()
    for title in ("File", "Edit", "View", "Detect", "Events", "Analysis", "Help"):
        assert menus[title].isEnabled(), title
    for label in ("Open…", "Save Project…", "Save Project As…", "Close recording"):
        assert _file_menu_action(window, label).isEnabled(), label
    assert window._recent_menu.isEnabled() and window._export_menu.isEnabled()
    assert not window.windowTitle().startswith("•"), window.windowTitle()


def test_a_recording_opened_during_a_restore_is_refused(qtbot, monkeypatch, project, tmp_path):
    window, finish = _open_and_hold(qtbot, monkeypatch, project)
    extra = tmp_path / "extra.csv"
    _write_csv(extra, 3)

    window.open_paths([str(extra)])                  # a drop, or a file handed over by the OS

    assert "still reopening" in window.statusBar().currentMessage()
    assert extra not in [Path(p) for p in window._open_queue]
    finish()
    assert len(window._session.documents()) == 2
    assert _doc_of(window, extra) is None


def test_an_edit_that_gets_in_anyway_is_left_unsaved(qtbot, monkeypatch, project):
    window, finish = _open_and_hold(qtbot, monkeypatch, project)
    window._confirm_close_choice = types.MethodType(_REAL_CONFIRM, window)
    asked: list[str] = []

    def answer_cancel(box, *_args):
        asked.append(box.text())
        return QtWidgets.QDialog.DialogCode.Rejected

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", answer_cancel, raising=False)
    doc_id = _doc_of(window, project.first)
    window._file_dock.focus_document(doc_id)
    window._on_selection(doc_id, 0)
    assert _accepted(window, doc_id) == project.saved["first.csv"]
    window._analysis_panel.set_event_accepted(2, False)     # reaches the table directly

    finish()

    assert window.windowTitle().startswith("•"), window.windowTitle()
    window.close()
    assert asked and window.isVisible(), (asked, window.isVisible())
    window._dirty = False


def test_cancelling_a_restore_unlocks_the_window(qtbot, monkeypatch, project):
    window, _finish = _open_and_hold(qtbot, monkeypatch, project)
    assert not window.centralWidget().isEnabled()
    assert window.statusBar().isEnabled()            # where the progress bar and Cancel are

    window._cancel_load()

    assert not window._restoring
    assert window.centralWidget().isEnabled()
    assert all(dock.isEnabled() for dock in window.findChildren(QtWidgets.QDockWidget))
    assert _file_menu_action(window, "Save Project…").isEnabled()
    window._dirty = False


def test_a_second_project_opened_during_a_restore_unlocks_at_its_own_end(
        qtbot, monkeypatch, project):
    window, _finish = _open_and_hold(qtbot, monkeypatch, project)
    done: list[bool] = []
    window.projectRestored.connect(lambda: done.append(True))

    window._open_project(str(project.path))          # the second Open Project
    qtbot.waitUntil(lambda: bool(done), timeout=60_000)

    assert not window._restoring and len(window._session.documents()) == 2
    assert window.centralWidget().isEnabled()
    assert _file_menu_action(window, "Save Project…").isEnabled()
    assert not window.windowTitle().startswith("•"), window.windowTitle()


@pytest.mark.parametrize("stray", [False, True], ids=["", "wrong wrapper"])
def test_another_open_window_is_locked_too(qtbot, monkeypatch, project, stray):
    """``stray``: what Qt answers holds the old wrapper of a deleted layout item where a widget is
    meant, as PySide hands one out now and then. The lock asked it for its window type, and that
    error kept the whole project closed."""
    window = _window(qtbot)
    window.open_paths([str(project.first)])
    qtbot.waitUntil(lambda: len(window._session.documents()) == 1 and _idle(window),
                    timeout=60_000)
    doc_id = _doc_of(window, project.first)
    window._file_dock.focus_document(doc_id)
    window._analysis_panel.detection_panel.detect_button.click()
    qtbot.waitUntil(lambda: _table(window, doc_id) is not None, timeout=60_000)
    window._act_event_gallery.trigger()
    gallery = next(top for top in QtWidgets.QApplication.topLevelWidgets()
                   if top is not window and top.isVisible()
                   and "gallery" in top.windowTitle().lower())
    if stray:
        item, bar, app = QtWidgets.QWidgetItem(gallery), window.menuBar(), QtWidgets.QApplication
        lock, tops = window._lock_for_restore, app.topLevelWidgets
        docks, menus = window.findChildren, bar.findChildren
        file_menu = window._file_menu
        actions = file_menu.actions

        def lock_with_a_stray():
            with monkeypatch.context() as patch:
                patch.setattr(app, "topLevelWidgets", staticmethod(
                    lambda: [item, *(top for top in tops() if top is not gallery)]))
                patch.setattr(app, "focusWidget", staticmethod(lambda: item))
                patch.setattr(window, "findChildren", lambda kind: [item, *docks(kind)[1:]])
                patch.setattr(bar, "findChildren", lambda kind: [item, *menus(kind)])
                patch.setattr(file_menu, "actions", lambda: [item, *actions()])
                lock()

        monkeypatch.setattr(window, "_lock_for_restore", lock_with_a_stray)

    held: list[Path] = []
    real_probe = window._controller.probe

    def probe(path):
        if Path(path).name == project.second.name and not held:
            held.append(path)
            return
        real_probe(path)

    monkeypatch.setattr(window._controller, "probe", probe)
    done: list[bool] = []
    window.projectRestored.connect(lambda: done.append(True))
    window._dirty = False
    window._open_project(str(project.path))
    qtbot.waitUntil(lambda: bool(held), timeout=60_000)

    assert not gallery.isEnabled()
    assert not any(dock.isEnabled() for dock in window.findChildren(QtWidgets.QDockWidget))
    assert not _menu_bar_menus(window)["Edit"].isEnabled()
    assert not _file_menu_action(window, "Save Project…").isEnabled()

    real_probe(held[0])
    qtbot.waitUntil(lambda: bool(done), timeout=60_000)
    assert len(window._session.documents()) == 2
    assert gallery.isEnabled() and _menu_bar_menus(window)["Edit"].isEnabled()
    assert all(dock.isEnabled() for dock in window.findChildren(QtWidgets.QDockWidget))
    gallery.close()
