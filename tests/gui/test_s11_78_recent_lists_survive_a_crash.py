"""Open Recent and Open Recent Project are written as they change (sweep 11, S11-78).

They reached the settings only from a normal close, so after a crash, a force-quit or a power
loss neither list named anything opened or saved in the session that died.
"""
from __future__ import annotations

import os
from pathlib import Path

import nanoscope  # noqa: F401  (headless-platform default before Qt loads)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
from PySide6 import QtCore, QtWidgets

from nanoscope.gui.main_window import MainWindow


def _write_csv(path: Path) -> None:
    pd.DataFrame({"time": np.arange(2_000) / 20_000.0, "current": np.zeros(2_000)}).to_csv(
        path, index=False)


def _window(qtbot) -> MainWindow:
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    return window


def _stored(key: str) -> list[str]:
    value = QtCore.QSettings().value(key, []) or []
    return [value] if isinstance(value, str) else list(value)


def test_the_lists_are_stored_without_a_close(qtbot, tmp_path, monkeypatch):
    csv, project = tmp_path / "pore.csv", tmp_path / "study.nanoscope"
    _write_csv(csv)
    window = _window(qtbot)
    window.open_paths([str(csv)])
    qtbot.waitUntil(lambda: len(window._session.documents()) == 1
                    and window._active_open is None and not window._open_queue, timeout=60_000)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(project), "")))
    assert window._save_project_as()

    # No close: what the next launch reads is what is on disk now.
    assert str(csv.resolve()) in _stored("recentFiles")
    assert str(project.resolve()) in _stored("recentProjects")
    after_the_crash = _window(qtbot)
    assert str(csv.resolve()) in after_the_crash._recent
    assert str(project.resolve()) in after_the_crash._recent_projects

    window._clear_recent()
    window._clear_recent_projects()
    assert _stored("recentFiles") == [] and _stored("recentProjects") == []
    window._dirty = False
