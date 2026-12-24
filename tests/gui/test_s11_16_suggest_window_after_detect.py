"""S11-16: once Detect has run the suggested values, the window no longer says to press Detect.

"Use these values" writes the values and the window says nothing was detected yet. It went on
saying so after Detect had made a table with exactly those values.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtCore
from PySide6.QtTest import QTest

from nanoscope.analysis.modules import register_all
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui import suggest_settings_dialog as dialog_mod
from nanoscope.gui.main_window import MainWindow

FS = 50_000.0
WAIT = 60_000


@pytest.fixture
def win(qapp, qtbot):
    register_all()
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._batch_controller.abort()


def _add(win, tmp_path):
    rng = np.random.default_rng(7)
    x = np.full(41 * 6_000, 100.0) + rng.normal(0.0, 1.0, 41 * 6_000)
    for i in range(40):
        start = 3_000 + i * 6_000
        x[start:start + int(rng.integers(100, 250))] -= 6.0
    arr = np.ascontiguousarray(x, dtype=np.float32)
    path = tmp_path / "a.dat"
    path.write_bytes(b"synthetic a" * 64)
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=int(arr.size),
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, t0_s=0.0,
                         channels=(info,))
    doc = TraceDocument(meta=meta, channels=(arr,))
    doc_id = win._session.add_document(doc)
    win._create_default_layers(doc)
    win._on_selection(doc_id, 0)
    QTest.qWait(30)
    return doc_id


def test_the_window_follows_the_detect_that_runs_the_suggested_values(win, qtbot, tmp_path):
    ap = win._analysis_panel
    det = ap.detection_panel
    _add(win, tmp_path)
    QTest.mouseClick(det.suggest_button, QtCore.Qt.LeftButton)
    qtbot.wait(100)
    dialog = ap._suggest_dialog
    with qtbot.waitSignal(win._analysis_controller.finished, timeout=WAIT):
        QTest.mouseClick(dialog.measure_button, QtCore.Qt.LeftButton)
    qtbot.wait(200)
    assert dialog.use_button.isEnabled(), "setup: the measurement suggested no change"

    QTest.mouseClick(dialog.use_button, QtCore.Qt.LeftButton)
    qtbot.wait(100)
    assert dialog.notice() == dialog_mod.TAKEN_TEXT

    with qtbot.waitSignal(win._analysis_controller.finished, timeout=WAIT):
        QTest.mouseClick(det.detect_button, QtCore.Qt.LeftButton)
    qtbot.wait(300)
    assert det.detect_button.text() == "Detect"
    assert "press Detect" not in dialog.notice(), dialog.notice()
    assert dialog.notice() == dialog_mod.TAKEN_DETECTED_TEXT

    # taking the table back takes the sentence back with it; redoing it says it again
    win._act_undo.trigger()
    qtbot.wait(300)
    assert dialog.notice() != dialog_mod.TAKEN_DETECTED_TEXT
    win._act_redo.trigger()
    qtbot.wait(300)
    assert dialog.notice() == dialog_mod.TAKEN_DETECTED_TEXT
