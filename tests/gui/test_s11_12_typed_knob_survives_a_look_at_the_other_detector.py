"""S11-12: a Min dwell / Merge gap the user typed survives a look at the other detector.

The Detector box moves Min dwell and Merge gap to the chosen detector's defaults only while
they still hold a default the app put there. Judged by value alone, a typed value that equals
the other detector's default (1 ms or 0.5 ms on Schmitt, 0.02 ms or 0 on CUSUM) was taken for
the app's own and replaced on the way back, with no word, and Detect ran with the default.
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
from nanoscope.gui.main_window import MainWindow

S, C = "detect.schmitt", "detect.cusum"
FS = 50_000.0
WAIT = 60_000


@pytest.fixture(autouse=True)
def _registered():
    register_all()
    yield


@pytest.fixture
def win(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    qtbot.waitExposed(w)
    yield w
    w._analysis_controller.abort()
    w._batch_controller.abort()


def _trace(seed=7, n_events=40, depth=10.0, noise=1.0, base=100.0, spacing=3_000):
    """Half the events are 0.4 ms long (20 samples), half 3 ms (150 samples)."""
    rng = np.random.default_rng(seed)
    x = np.full((n_events + 1) * spacing, base) + rng.normal(0.0, noise, (n_events + 1) * spacing)
    for i in range(n_events):
        start = 1_500 + i * spacing
        x[start:start + (20 if i % 2 == 0 else 150)] -= depth
    return np.ascontiguousarray(x, dtype=np.float32)


def _add(win, tmp_path, name, arr):
    path = tmp_path / name
    path.write_bytes(b"synthetic " + name.encode() * 64)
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


def _panel(win):
    det = win._analysis_panel.detection_panel
    for index in range(det.mode_tabs.count()):
        if det.mode_tabs.tabText(index) == "Detection":
            det.mode_tabs.setCurrentIndex(index)
    return det


def _type(box, text):
    box.setFocus()
    box.selectAll()
    QTest.keyClicks(box, text)
    QTest.keyClick(box, QtCore.Qt.Key_Tab)


def _detector(det, qtbot, module_id):
    det.detector_combo.setCurrentIndex(det.detector_combo.findData(module_id))
    qtbot.wait(60)


def _detect(win, det, qtbot, doc_id, module_id):
    with qtbot.waitSignal(win._analysis_controller.finished, timeout=WAIT):
        QTest.mouseClick(det.detect_button, QtCore.Qt.LeftButton)
    qtbot.wait(100)
    return win._session.results.get(doc_id, 0, module_id)


def test_a_schmitt_min_dwell_typed_as_cusums_default_survives_a_look_at_cusum(
        win, qtbot, tmp_path):
    det = _panel(win)
    doc_id = _add(win, tmp_path, "a.dat", _trace())
    _type(det.min_dwell_s, "1")                       # 1 ms, CUSUM's default
    _detector(det, qtbot, C)
    _detector(det, qtbot, S)

    assert det.min_dwell_s.value() == pytest.approx(1e-3)
    res = _detect(win, det, qtbot, doc_id, S)
    assert res.params["min_dwell_s"] == pytest.approx(1e-3)
    assert int((res.payload.df["dwell_s"] < 1e-3).sum()) == 0


def test_cusum_values_typed_as_schmitts_defaults_survive_a_look_at_schmitt(
        win, qtbot, tmp_path):
    det = _panel(win)
    doc_id = _add(win, tmp_path, "a.dat", _trace())
    _detector(det, qtbot, C)
    _type(det.min_dwell_s, "0.02")                    # 0.02 ms, Schmitt's default
    _type(det.merge_gap_ms, "0")                      # merging off, Schmitt's default
    _detector(det, qtbot, S)
    _detector(det, qtbot, C)

    assert det.min_dwell_s.value() == pytest.approx(2e-5)
    assert det.merge_gap_ms.value() == 0.0
    res = _detect(win, det, qtbot, doc_id, C)
    assert res.params["min_dwell_s"] == pytest.approx(2e-5)
    assert res.params["merge_gap_s"] is None


def test_a_typed_value_kept_for_a_recording_survives_a_look_at_a_cusum_table(
        win, qtbot, tmp_path):
    """The draft of a recording with no table carries who wrote each knob."""
    det = _panel(win)
    other = _add(win, tmp_path, "b.dat", _trace(seed=8))
    _detector(det, qtbot, C)
    assert _detect(win, det, qtbot, other, C) is not None
    _detector(det, qtbot, S)
    mine = _add(win, tmp_path, "a.dat", _trace())
    _type(det.min_dwell_s, "1")

    win._on_selection(other, 0)                       # b's CUSUM table takes the combo
    QTest.qWait(30)
    assert det.detector_choice() == C
    win._on_selection(mine, 0)
    QTest.qWait(30)
    _detector(det, qtbot, S)

    assert det.min_dwell_s.value() == pytest.approx(1e-3)


def test_a_knob_left_at_the_default_still_follows_the_detector(win, qtbot, tmp_path):
    det = _panel(win)
    _add(win, tmp_path, "a.dat", _trace())
    _detector(det, qtbot, C)
    assert (det.min_dwell_s.value(), det.merge_gap_ms.value()) == (
        pytest.approx(1e-3), pytest.approx(0.5))
    _detector(det, qtbot, S)
    assert (det.min_dwell_s.value(), det.merge_gap_ms.value()) == (pytest.approx(2e-5), 0.0)
