"""The user guide calls the Preprocess workspace what its title bar says.

Section 9b said Undo runs "from the Signal Conditioning window", a name no window or menu row
carries any more; the window is the Preprocess workspace.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401,E402  -> runs bootstrap.py, fixes the plugin path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path  # noqa: E402

from nanoscope.gui.signal_conditioning import SignalConditioningWindow  # noqa: E402

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "USER_GUIDE.md"


def test_the_guide_calls_the_workspace_by_the_name_on_its_title_bar(qapp, qtbot):
    window = SignalConditioningWindow()
    qtbot.addWidget(window)
    title = window.windowTitle()
    assert title == "Preprocess workspace", title

    flat = " ".join(GUIDE.read_text(encoding="utf-8").split())
    assert f"run Edit ▸ Undo and Redo from the {title}, where the chain is edited" in flat
    assert "Signal Conditioning" not in flat
