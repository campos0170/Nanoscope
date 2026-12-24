"""S11-90: Tab runs down the Detect tab in the order it is drawn.

The Controls list and "Event reference..." are built last and drawn first, so real Tab presses
reached them after the whole form and jumped back up the tab; in the Essential view "Show
advanced tools..." was reached the same way.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest

from . import p1_hosting as H
from ._inspector_hosting import build_window, close_window, private_settings, settle  # noqa: F401

Qt = QtCore.Qt


def _tab_stops(win, ap):
    """Widgets real Tab presses reach from the Inspector's tab bar, until focus leaves Detect."""
    bar = win._inspector_tabs.tabBar()
    win.activateWindow()
    bar.setFocus(Qt.TabFocusReason)
    settle()
    assert QtWidgets.QApplication.focusWidget() is bar
    stops = []
    for _ in range(60):
        QTest.keyClick(H.window_handle(win), Qt.Key_Tab)
        settle(5)
        widget = QtWidgets.QApplication.focusWidget()
        if widget is None or not ap.isAncestorOf(widget):
            break
        stops.append(widget)
    return stops


@pytest.mark.parametrize("level", ["advanced", "essential"])
def test_tab_starts_at_the_top_row_and_never_moves_up(qtbot, private_settings, qapp, level):
    win = build_window(qtbot, size=(1512, 875))
    try:
        ap = win._analysis_panel
        det = ap.detection_panel
        win._reveal_detection_panel()
        det.show_detection_tab()
        det.set_control_level(level)
        settle(60)
        stops = _tab_stops(win, ap)

        tops = [w.mapTo(win, QtCore.QPoint(0, 0)).y() for w in stops]
        assert all(later >= earlier - 12 for earlier, later in zip(tops, tops[1:])), tops
        order = [det.control_level_selector, det.baseline_reference_button, det.detect_button,
                 det.detector_combo]
        assert [w for w in stops if w in order] == order
        if level == "essential":
            assert det.advanced_tools_button in stops
            assert stops.index(det.advanced_tools_button) < stops.index(det.detector_combo)
    finally:
        close_window(win)
