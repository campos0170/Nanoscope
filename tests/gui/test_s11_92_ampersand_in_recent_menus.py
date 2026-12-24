"""A recent file or project with "&" in its name is listed whole (sweep 11, S11-92).

A menu takes one "&" for a mnemonic mark, so "Zn & Cu_18h.dat" was drawn without it.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  (headless-platform default before Qt loads)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from nanoscope.gui.main_window import MainWindow


def test_both_recent_menus_double_the_ampersand(qtbot, tmp_path):
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window._recent = [str(tmp_path / "Zn & Cu_18h.dat")]
    window._recent_projects = [str(tmp_path / "pore A&B.nanoscope")]
    window._rebuild_recent_menu()
    window._rebuild_recent_projects_menu()

    assert window._recent_menu.actions()[0].text() == "Zn && Cu_18h.dat"
    assert window._recent_projects_menu.actions()[0].text() == "pore A&&B.nanoscope"
