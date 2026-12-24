"""Guided first analysis, step 3, and the open-pore reference document name the unit the form takes.

The Selected open-pore intervals form takes milliseconds (its columns read "Start (ms)" and
"End (ms)"), while the step and docs/OPEN_PORE_REFERENCE.md told the reader to enter seconds: 1
and 2 typed as the step said became 1 ms to 2 ms, accepted without a word. The test reads the unit
off the live form and off what it stores, then checks that the two texts say the same.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401,E402  -> runs bootstrap.py, fixes the plugin path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path  # noqa: E402

from nanoscope.gui.baseline_panel import BaselinePanel  # noqa: E402
from nanoscope.gui.first_analysis_guide import STEPS  # noqa: E402

DOCS = Path(__file__).resolve().parents[2] / "docs"


def test_step_three_and_the_reference_document_name_the_unit_the_form_takes(qapp, qtbot):
    panel = BaselinePanel()
    qtbot.addWidget(panel)
    panel.set_recording(10_000.0, ("recording-a", 0), duration_s=5.0)
    panel.set_gate(True)
    editor = panel.reference_editor
    editor.mode.setCurrentIndex(editor.mode.findData("intervals"))

    # What the form takes: its own column headers, and what two typed numbers are stored as.
    headers = [editor.table.horizontalHeaderItem(c).text() for c in range(editor.table.columnCount())]
    assert headers == ["Start (ms)", "End (ms)"], headers
    editor.add_button.click()
    editor.table.item(0, 0).setText("1")
    editor.table.item(0, 1).setText("2")
    stored = panel.params()["baseline_open_pore_reference"]["intervals_s"]
    assert stored == [[0.001, 0.002]], stored

    sentence = next(s for s in STEPS[2].instructions.split(". ") if "start/end times" in s)
    assert "in milliseconds from the recording start" in sentence, sentence

    document = " ".join((DOCS / "OPEN_PORE_REFERENCE.md").read_text(encoding="utf-8").split())
    assert "Interval times are milliseconds from the start of the currently loaded recording" in document
    assert "Interval times are seconds" not in document
