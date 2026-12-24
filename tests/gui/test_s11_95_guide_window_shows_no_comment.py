"""Help ▸ User guide… shows none of the comments written in the guide file.

The window hands the file to Qt's Markdown reader, which ends a comment at its first line break:
the second line of the comment above section 9b, "(MANUAL_ZN_WORKFLOW.md) still link to it. -->",
was drawn as a line of text. The test reads the window's text and looks for any line of any
comment in the file, so a comment written over several lines cannot come back unnoticed.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401,E402  -> runs bootstrap.py, fixes the plugin path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import re  # noqa: E402

from nanoscope.gui.user_guide_window import UserGuideWindow, read_guide  # noqa: E402


def test_no_comment_of_the_guide_file_is_shown(qapp, qtbot):
    source = read_guide()
    comments = re.findall(r"<!--(.*?)-->", source, re.S)
    assert comments, "precondition: the guide file has at least one comment"

    window = UserGuideWindow()
    qtbot.addWidget(window)
    shown = window.browser.toPlainText()

    assert "<!--" not in shown
    assert "-->" not in shown
    for comment in comments:
        for line in comment.splitlines():
            line = line.strip()
            assert not line or line not in shown, line
    assert "9b. Undoing a change" in shown.splitlines(), "the heading below the comment is still shown"
