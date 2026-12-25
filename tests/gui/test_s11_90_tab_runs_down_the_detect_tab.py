"""S11-90: Tab runs down the Detect page in the order it is drawn.

The page is put together from controls made in another order (the detector list is built after
the thresholds and drawn above them, the run button is built early and drawn last), so real Tab
presses could jump back up the page.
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


@pytest.mark.parametrize("folds_open", [False, True])
def test_tab_starts_at_the_top_row_and_never_moves_up(qtbot, private_settings, qapp, folds_open):
    win = build_window(qtbot, size=(1512, 875))
    try:
        ap = win._analysis_panel
        det = ap.detection_panel
        win._reveal_detection_panel()
        det.show_detection_tab()
        for fold in (det.detection_advanced, det.detection_checks):
            fold.set_expanded(folds_open)
        det.set_runnable(True, "")
        settle(60)
        stops = [w for w in _tab_stops(win, ap) if det._detection_page.isAncestorOf(w)]

        order = [det.detector_list, det.k_in, det.k_out, det.min_dwell_s, det.polarity_override,
                 det.detection_advanced.toggle,
                 *([det.noise_policy, det.noise_window_s, det.max_dwell_s, det.merge_gap_ms]
                   if folds_open else []),
                 det.detection_checks.toggle,
                 *([det.suggest_button, det.sweep_button, det.null_button, det.recovery_button]
                   if folds_open else []),
                 det.detect_button]
        assert [w for w in stops if w in order] == order
        tops = [w.mapTo(win, QtCore.QPoint(0, 0)).y() for w in stops]
        assert all(later >= earlier - 12 for earlier, later in zip(tops, tops[1:])), [
            (type(w).__name__, getattr(w, "text", str)(), y) for w, y in zip(stops, tops)][-6:]
    finally:
        close_window(win)
