"""S11-34: the gallery's Label box tooltip names the command that edits the label list.

It ended 'Edit the list with "Labels…".', and nothing in the app has that name. The command is
Events ▸ Event labels…, which the inspector's own Label tooltip and the gallery's status line
already name.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import (mirrors the other GUI tests). --------------------
import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets

from nanoscope.core.session import Session
from nanoscope.gui.event_gallery import EventGalleryWindow
from nanoscope.gui.main_window import MainWindow


def _menu_paths(window) -> set[str]:
    """Every command of the menu bar, as ``"Menu ▸ Command"``. Read through ``findChildren``:
    ``QAction.menu()`` returns a wrapper that deletes the live menu when it is dropped."""
    paths = set()
    for menu in window.menuBar().findChildren(QtWidgets.QMenu):
        name = menu.title().replace("&", "")
        for action in menu.actions():
            paths.add(f"{name} ▸ {action.text().replace('&', '')}")
    return paths


def test_the_command_the_tooltip_names_is_in_the_menu_bar(qapp, qtbot):
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    assert "Events ▸ Event labels…" in _menu_paths(window)
    window._dirty = False


def test_the_label_box_tooltip_names_the_event_labels_command(qapp, qtbot):
    gallery = EventGalleryWindow(Session())
    qtbot.addWidget(gallery)
    tip = gallery.label_box.toolTip()
    assert "Events ▸ Event labels…" in tip
    assert "“Labels…”" not in tip and '"Labels…"' not in tip
