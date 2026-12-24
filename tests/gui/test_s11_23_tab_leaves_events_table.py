"""S11-23: Tab and Shift+Tab leave the Events table; j, k and the arrow keys move inside it.

Left at Qt's default, Tab stepped the table cell by cell, wrapped from the last cell to the
first and never let go of the keyboard, changing the selected event at every row change. The
Summary table keeps Tab inside, on purpose (tests/gui/test_advisory_headlines.py).
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest

from . import p1_hosting as H
from ._inspector_hosting import build_window, close_window, private_settings, settle  # noqa: F401

Qt = QtCore.Qt


@pytest.fixture
def table_with_the_keyboard(qtbot, private_settings, qapp):
    """A six-event detection, event 1 selected, the keyboard in the Events table."""
    window = build_window(qtbot, size=(1512, 875))
    table = window._analysis_panel._table
    table.select_event(1)
    settle()
    window.activateWindow()
    qtbot.waitUntil(lambda: QtWidgets.QApplication.activeWindow() is window, timeout=3000)
    table.view.setFocus(Qt.TabFocusReason)
    qtbot.waitUntil(lambda: QtWidgets.QApplication.focusWidget() is table.view, timeout=3000)
    yield window, table
    close_window(window)


def _press(window, key, modifiers=Qt.NoModifier):
    QTest.keyClick(H.window_handle(window), key, modifiers)
    settle(5)


@pytest.mark.parametrize("key, modifiers", [(Qt.Key_Tab, Qt.NoModifier),
                                            (Qt.Key_Backtab, Qt.ShiftModifier)],
                         ids=["Tab", "Shift+Tab"])
def test_tab_leaves_the_table_and_keeps_the_selected_event(table_with_the_keyboard, key,
                                                           modifiers):
    window, table = table_with_the_keyboard
    selected = table.selected_event_ids()
    assert selected, "setup: an event is selected"

    _press(window, key, modifiers)

    assert QtWidgets.QApplication.focusWidget() is not table.view
    assert table.selected_event_ids() == selected


def test_j_k_and_the_arrows_still_move_inside_the_table(table_with_the_keyboard):
    window, table = table_with_the_keyboard
    view = table.view
    for key, step in ((Qt.Key_J, 1), (Qt.Key_Down, 1), (Qt.Key_K, -1), (Qt.Key_Up, -1)):
        row = view.currentIndex().row()
        _press(window, key)
        assert view.currentIndex().row() == row + step, key
        assert QtWidgets.QApplication.focusWidget() is view, key

    column = view.currentIndex().column()
    _press(window, Qt.Key_Right)
    assert view.currentIndex().column() > column
    assert QtWidgets.QApplication.focusWidget() is view
