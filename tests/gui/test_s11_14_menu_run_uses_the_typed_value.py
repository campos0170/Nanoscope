"""S11-14: Ctrl/Cmd+D and Detect > Run detection use what is typed in the box being edited.

The CUSUM Drift and Threshold boxes and the stage boxes commit on focus-out or Return, and
neither the shortcut nor a Mac menu click moves the focus: the run used the old value and
then wrote it back over the number just typed.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from nanoscope.analysis.modules import register_all
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

from . import p1_hosting as H

FS = 50_000.0
N = 60_000


@pytest.fixture
def window(qapp, qtbot):
    register_all()
    w = MainWindow()
    qtbot.addWidget(w)
    w.resize(1512, 875)
    w.show()
    qtbot.waitExposed(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _open(w, tmp_path):
    rng = np.random.default_rng(0)
    x = np.full(N, -1000.0) + rng.normal(0.0, 8.0, N)
    for start, stop in ((5_000, 5_400), (15_000, 15_500), (25_000, 25_600), (40_000, 40_500)):
        x[start:stop] -= 300.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pore.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc = TraceDocument(meta=meta, channels=(np.ascontiguousarray(x, dtype=np.float32),))
    doc_id = w._session.add_document(doc)
    w._create_default_layers(doc)
    w._on_selection(doc_id, 0)
    QtWidgets.QApplication.processEvents()
    return doc_id


def _type(qtbot, field, text):
    """Type into ``field`` and leave the keyboard there, the value uncommitted."""
    top = field.window()
    top.raise_()
    top.activateWindow()
    qtbot.waitUntil(lambda: QtWidgets.QApplication.activeWindow() is top, timeout=3000)
    field.setFocus(Qt.OtherFocusReason)
    qtbot.waitUntil(lambda: QtWidgets.QApplication.focusWidget() is field, timeout=3000)
    field.selectAll()
    QTest.keyClicks(field, text)


def _run(qtbot, window, press):
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        press()
    QTest.qWait(200)
    return window._analysis_panel.current_detection()


def _cusum(window):
    det = window._analysis_panel.detection_panel
    window._reveal_detection_panel()
    det.show_detection_tab()
    det.set_detector("detect.cusum")
    QtWidgets.QApplication.processEvents()
    return det


def test_ctrl_d_runs_with_the_threshold_typed_in_the_box(window, tmp_path, qtbot):
    _open(window, tmp_path)
    det = _cusum(window)
    _type(qtbot, det.cusum_h, "12")

    res = _run(qtbot, window, lambda: QTest.keyClick(
        H.window_handle(det.cusum_h), Qt.Key_D, Qt.ControlModifier))

    assert res.params["cusum_h"] == pytest.approx(12.0)
    assert det.cusum_h.value() == pytest.approx(12.0)


def test_the_menu_row_runs_with_the_drift_typed_in_the_box(window, tmp_path, qtbot):
    _open(window, tmp_path)
    det = _cusum(window)
    _type(qtbot, det.cusum_k, "1.25")

    res = _run(qtbot, window, window._act_run_detection.trigger)

    assert res.params["cusum_k"] == pytest.approx(1.25)
    assert det.cusum_k.value() == pytest.approx(1.25)


def test_the_menu_row_commits_a_cutoff_typed_in_the_preprocess_workspace(
        window, tmp_path, qtbot):
    """The stage editors sit in their own window, outside the Detection panel."""
    _open(window, tmp_path)
    det = window._analysis_panel.detection_panel
    window._reveal_detection_panel()
    det.show_preprocess_tab()
    det.filter_enabled.setChecked(True)
    det.select_stage("lowpass")
    window._open_signal_conditioning()
    QtWidgets.QApplication.processEvents()
    assert det.filter_cutoff_hz.isVisible()
    assert det.filter_cutoff_hz.window() is not window
    _type(qtbot, det.filter_cutoff_hz, "5000")

    res = _run(qtbot, window, window._act_run_detection.trigger)

    assert res.params["filter_cutoff_hz"] == pytest.approx(5000.0)
