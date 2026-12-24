"""Sweep 11, S11-84: Window > Reset Window Layout names the panels by their titles.

The question still said "File manager" after that panel was renamed Recordings.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  (Qt bootstrap before any Qt import)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets

from ._inspector_hosting import (  # noqa: F401  (fixtures)
    build_window, close_window, private_settings, settle)


def test_the_reset_question_names_the_left_panel_by_its_title(private_settings, qtbot,  # noqa: F811
                                                              monkeypatch):
    window = build_window(qtbot)
    asked: list[str] = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec",
                        lambda box: asked.append(box.informativeText()))  # nothing is chosen

    window._window_menu.aboutToShow.emit()      # the row is built when the menu opens
    window._act_reset_window_layout.trigger()
    settle()

    title = window._file_dock.windowTitle()
    assert title == "Recordings"
    assert len(asked) == 1
    assert f"The {title}, Inspector and Results panels" in asked[0]
    close_window(window)
