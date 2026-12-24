"""Sweep 11, S11-91: the Format tab's log link names the "Data & analysis" tab as the tab does.

A button's text is a mnemonic string: the single "&" of 'Change Log in Data & analysis' was taken
as an Alt-letter mark and not drawn. The tab it names is spelled "Data && analysis" for that reason.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  (Qt bootstrap before any Qt import)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets

from nanoscope.core.session import Session
from nanoscope.gui import figure_text
from nanoscope.gui.plots_panel import HISTOGRAM, PlotsWindow

from . import p1_hosting as H


def test_the_log_link_spells_the_tab_as_the_tab_does(qtbot):
    figure_text.GATE.reset()
    page = PlotsWindow(Session())
    page.auto_plot = False
    page.set_plot_type(HISTOGRAM)
    explorer = H.hosted(qtbot, page, "distributions")
    pane = explorer.inspector().pane("distributions")
    H.show_format(explorer)
    pane.format_pane.refresh()
    for _ in range(3):
        QtWidgets.QApplication.processEvents()
    ref = next(r for r in pane.format_pane.elements() if r.key == "axis.bottom")
    pane.format_pane.show_element(ref)
    QtWidgets.QApplication.processEvents()
    link = pane.format_pane.current_panel().log_link
    assert link.isVisible()

    tab = explorer.inspector()._tabs.tabText(0)

    assert tab == "Data && analysis"
    assert link.text() == f"Change Log in {tab}"
