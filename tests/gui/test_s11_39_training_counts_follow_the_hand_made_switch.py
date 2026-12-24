"""S11-39 -- the counts in "Export events for training" are the rows each choice writes.

With "Include hand-made events in exports" switched off the question still counted the hand-made
events, so it offered "Reviewed decisions (1)" for a file that choice would write with no rows,
and it warned of label conflicts in a row it was not going to write. The status line now says how
many hand-made events were left out.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import re
from types import SimpleNamespace

import pandas as pd
import pytest
from PySide6 import QtWidgets

from nanoscope.gui import main_window as mw

from .test_manual_event_door import (  # noqa: F401  (``win`` is a fixture)
    _MISSED, _open, _table, win)


@pytest.fixture
def asked(monkeypatch, tmp_path):
    """The training question answered ``asked.pick``, its numbers and every other box kept."""
    seen = SimpleNamespace(dest=tmp_path / "train.csv", pick="Accepted candidates",
                           offered={}, reviewed_on=None, tooltip="", others=[])

    def exec_(box):
        if "Which events" not in box.text():
            seen.others.append(box.windowTitle())
            return 0
        seen.offered = {name: int(n) for name, n in re.findall(
            r"(Reviewed decisions|Accepted candidates|All raw candidates) \((\d+)\)",
            box.informativeText())}
        reviewed = next(b for b in box.buttons() if b.text().startswith("Reviewed"))
        seen.reviewed_on, seen.tooltip = reviewed.isEnabled(), reviewed.toolTip()
        return 0

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", exec_)
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "clickedButton",
        lambda box: next((b for b in box.buttons() if b.text() == seen.pick), None))
    monkeypatch.setattr(mw, "ask_export_path", lambda *a, **k: seen.dest)
    return seen


def _export(win, asked, pick: str, name: str) -> int:
    asked.pick, asked.dest = pick, asked.dest.with_name(name)
    assert win._act_export_training.isEnabled()
    win._act_export_training.trigger()
    QtWidgets.QApplication.processEvents()
    assert asked.dest.exists(), f"nothing was written; boxes shown: {asked.others}"
    return len(pd.read_csv(asked.dest))


def test_each_count_is_what_that_choice_writes_with_hand_made_events_switched_off(
        win, asked, tmp_path):
    doc_id = _open(win, tmp_path)                          # two detected events, unreviewed
    assert win._analysis_panel.add_manual_event(doc_id, 0, *_MISSED).ok
    win._act_include_hand_made.setChecked(False)
    try:
        for pick, label, name in (("Accepted candidates", "Accepted candidates", "a.csv"),
                                  ("All raw candidates", "All raw candidates", "b.csv")):
            written = _export(win, asked, pick, name)
            assert asked.offered == {"Reviewed decisions": 0, "Accepted candidates": 2,
                                     "All raw candidates": 2}
            assert written == asked.offered[label] == 2
            status = win.statusBar().currentMessage()
            assert "1 hand-made event(s) left out." in status, status
        assert asked.reviewed_on is False
        assert "switched off" in asked.tooltip, asked.tooltip
        # A label conflict on the hand-made row, which stays behind, is nothing to ask about.
        df = _table(win, doc_id, "detect.schmitt")
        df.loc[df["source"] == "manual", "flag"] = "molecule=apo|holo"
        assert _export(win, asked, "Accepted candidates", "c.csv") == 2
        assert asked.others == [], "nothing to resolve in the rows being written"
    finally:
        win._act_include_hand_made.setChecked(True)


def test_with_the_switch_on_the_hand_made_event_is_counted_and_written(win, asked, tmp_path):
    doc_id = _open(win, tmp_path)
    assert win._analysis_panel.add_manual_event(doc_id, 0, *_MISSED).ok

    written = _export(win, asked, "Accepted candidates", "all.csv")

    assert asked.offered == {"Reviewed decisions": 1, "Accepted candidates": 3,
                             "All raw candidates": 3}
    assert written == 3 and asked.reviewed_on is True
    assert "left out" not in win.statusBar().currentMessage()
