"""``ElidingComboBox``: a closed combo that ends in an ellipsis instead of being cut mid-letter.

Fusion paints a combo's current text clipped at the edge of its field (no ellipsis, nothing to say it
is cut) and several panels give such a combo a small minimum width on the promise that it elides:
"Welch PSD (averaged noise spectru", "2025-07-18_Acid_30h_-100", "Apo-ferritin ... thr 0.10 / min".
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from nanoscope.gui.inspector_widgets import ElidingComboBox

NAME = "2025-07-18_Acid_30h_-100mV_run07_long_recording_name.abf"
PHRASE = "Welch PSD (averaged noise spectrum)"


def _combo(qtbot, *items, width=200, **kwargs) -> ElidingComboBox:
    combo = ElidingComboBox(**kwargs)
    qtbot.addWidget(combo)
    combo.addItems(list(items))
    combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(8)
    combo.resize(width, 28)
    combo.show()
    QtWidgets.QApplication.processEvents()
    return combo


def test_a_wide_face_paints_the_whole_text_and_adds_nothing_to_the_tooltip(qtbot):
    combo = _combo(qtbot, "b.dat", NAME, width=600)
    combo.setToolTip("The primary recording.")
    assert combo.shown_text() == "b.dat" and combo.toolTip() == "The primary recording."
    combo.setCurrentIndex(1)                     # 57 characters still fit 600 px
    assert combo.shown_text() == NAME and combo.toolTip() == "The primary recording."


def test_a_narrow_face_ends_in_an_ellipsis_keeps_the_end_and_tips_the_whole_text(qtbot):
    combo = _combo(qtbot, NAME, "b.dat", width=200)
    combo.setToolTip("The primary recording.")
    shown = combo.shown_text()
    assert "…" in shown and shown != NAME
    assert shown.endswith(".abf") and shown.startswith("2025")       # a file name: elided in the middle
    assert combo.toolTip() == f"{NAME}\n\nThe primary recording."
    assert combo.currentText() == NAME and combo.itemText(0) == NAME   # nothing else is touched


def test_a_phrase_can_elide_at_the_right(qtbot):
    combo = _combo(qtbot, PHRASE, width=170, elide=QtCore.Qt.ElideRight)
    shown = combo.shown_text()
    assert shown.endswith("…") and PHRASE.startswith(shown[:-1])
    assert combo.toolTip() == PHRASE                                   # no tooltip of its own: the text


def test_the_tooltip_follows_the_selection_and_the_width(qtbot):
    combo = _combo(qtbot, NAME, "b.dat", width=200)
    combo.setToolTip("Own tip.")
    assert NAME in combo.toolTip()
    combo.setCurrentIndex(1)                                           # "b.dat" fits
    assert combo.toolTip() == "Own tip."
    combo.setCurrentIndex(0)
    assert NAME in combo.toolTip()
    combo.resize(700, 28)
    QtWidgets.QApplication.processEvents()
    assert combo.shown_text() == NAME and combo.toolTip() == "Own tip."
    combo.setToolTip("")                                               # clearing the caller's tip
    assert combo.toolTip() == ""
    combo.resize(200, 28)
    QtWidgets.QApplication.processEvents()
    assert combo.toolTip() == NAME


def test_items_replaced_with_signals_blocked_are_read_again_when_the_tooltip_is_asked_for(qtbot):
    """A list reloaded in place under ``blockSignals`` (the ML preset list does this) tells the
    combo nothing; the tooltip must not go on leading with a text that is no longer there."""
    combo = _combo(qtbot, NAME, width=200)
    assert combo.toolTip() == NAME
    combo.blockSignals(True)
    combo.clear()
    combo.addItem("b.dat")                                             # fits: nothing to add
    combo.blockSignals(False)
    assert combo.toolTip() == NAME                                     # the premise: stale
    where = QtCore.QPoint(5, 5)
    QtWidgets.QApplication.sendEvent(
        combo, QtGui.QHelpEvent(QtCore.QEvent.Type.ToolTip, where, combo.mapToGlobal(where)))
    assert combo.toolTip() == ""
    QtWidgets.QToolTip.hideText()


def test_the_face_is_painted_elided(qtbot):
    """What reaches the screen is the elided text: the face is pixel for pixel what a plain combo
    paints when its one item IS the elided text, and not what Fusion paints for the whole name."""
    def plain(text):
        box = QtWidgets.QComboBox()
        qtbot.addWidget(box)
        box.addItem(text)
        box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        box.setMinimumContentsLength(8)
        box.resize(200, 28)
        box.show()
        QtWidgets.QApplication.processEvents()
        return box.grab().toImage()

    combo = _combo(qtbot, NAME, width=200)
    assert combo.grab().toImage() == plain(combo.shown_text())
    assert combo.grab().toImage() != plain(NAME)


def test_an_editable_combo_is_left_as_qt_paints_it(qtbot):
    combo = _combo(qtbot, NAME, width=200)
    combo.setEditable(True)
    QtWidgets.QApplication.processEvents()
    assert combo.shown_text() == NAME           # no elision of text a user is typing in
    combo.grab()                                # and painting it does not raise


@pytest.mark.parametrize("empty", (True, False))
def test_an_empty_combo_has_no_tip_and_does_not_raise(qtbot, empty):
    combo = _combo(qtbot, *(() if empty else ("",)), width=120)
    combo.setToolTip("Own tip.")
    assert combo.shown_text() == "" and combo.toolTip() == "Own tip."
    combo.grab()
