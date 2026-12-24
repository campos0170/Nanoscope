"""S11-13: a setting typed while a detection runs stays on the form when the run lands.

The form stays enabled during a run. What was typed then was not run, but the landing put
the form back to the run's values: the edit was gone, with no mark on the Detect button.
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

S = "detect.schmitt"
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


def _trace(seed=7, n_events=200, depth=10.0, noise=1.0, base=100.0, spacing=3_000):
    rng = np.random.default_rng(seed)
    x = np.full((n_events + 1) * spacing, base) + rng.normal(0.0, noise, (n_events + 1) * spacing)
    for i in range(n_events):
        start = 1_500 + i * spacing
        x[start:start + int(rng.integers(100, 250))] -= depth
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


def _run(win, det, qtbot, during=lambda: None):
    """Press Detect, do ``during`` while the run is in flight, then let it land."""
    with qtbot.waitSignal(win._analysis_controller.finished, timeout=WAIT):
        QTest.mouseClick(det.detect_button, QtCore.Qt.LeftButton)
        assert win._analysis_controller.is_busy()
        during()
    qtbot.wait(200)


def _table(win, doc_id):
    return win._session.results.get(doc_id, 0, S)


def _chip(win):
    return win._analysis_panel._table.notice_text()


def test_a_value_typed_during_a_first_run_stays_and_is_marked(win, qtbot, tmp_path):
    det = _panel(win)
    doc_id = _add(win, tmp_path, "a.dat", _trace())

    _run(win, det, qtbot, during=lambda: _type(det.k_in, "9"))

    assert _table(win, doc_id).params["k_in"] == 5.0
    assert det.k_in.value() == 9.0
    assert det.detect_button.text() == "Detect ●"
    assert "Settings changed" in _chip(win)


def test_a_value_typed_during_a_rerun_stays_and_is_marked(win, qtbot, tmp_path):
    det = _panel(win)
    doc_id = _add(win, tmp_path, "a.dat", _trace())
    _run(win, det, qtbot)
    _type(det.k_in, "6")

    _run(win, det, qtbot, during=lambda: _type(det.k_in, "9"))

    assert _table(win, doc_id).params["k_in"] == 6.0
    assert det.k_in.value() == 9.0
    assert det.detect_button.text() == "Detect ●"


def test_typing_back_what_was_launched_leaves_nothing_pending(win, qtbot, tmp_path):
    det = _panel(win)
    doc_id = _add(win, tmp_path, "a.dat", _trace())
    _run(win, det, qtbot)
    _type(det.k_in, "6")

    def there_and_back():
        _type(det.k_in, "9")
        _type(det.k_in, "6")

    _run(win, det, qtbot, during=there_and_back)

    assert _table(win, doc_id).params["k_in"] == 6.0
    assert det.k_in.value() == 6.0
    assert det.detect_button.text() == "Detect"


def test_a_value_typed_during_a_run_survives_a_look_away_before_it_lands(
        win, qtbot, tmp_path):
    det = _panel(win)
    other = _add(win, tmp_path, "b.dat", _trace(seed=8, n_events=5))
    doc_id = _add(win, tmp_path, "a.dat", _trace())

    def type_and_look_away():
        _type(det.k_in, "9")
        win._on_selection(other, 0)

    _run(win, det, qtbot, during=type_and_look_away)
    win._on_selection(doc_id, 0)
    qtbot.wait(100)

    assert _table(win, doc_id).params["k_in"] == 5.0
    assert det.k_in.value() == 9.0
    assert det.detect_button.text() == "Detect ●"
