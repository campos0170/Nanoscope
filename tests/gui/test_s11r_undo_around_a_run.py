"""One Undo takes a detection run back with the settings that led to it, and nothing else.

A setting changed while the run worked is newer than the run, so its own Undo comes first; a
setting of the form without a table stays with that form. Each test drives one order of typing,
running, Undo and Redo through a real window.

Synthetic data only, with ``meta.path`` under ``tmp_path``.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest

from nanoscope.analysis.modules import register_all
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

S = "detect.schmitt"
C = "detect.cusum"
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
    w.resize(1512, 875)
    w.show()
    qtbot.waitExposed(w)
    yield w
    w._analysis_controller.abort()
    w._batch_controller.abort()
    w._dirty = False


def _trace(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.full(121 * 3_000, 100.0) + rng.normal(0.0, 1.0, 121 * 3_000)
    for i in range(120):
        start = 1_500 + i * 3_000
        x[start:start + int(rng.integers(100, 250))] -= 10.0
    return np.ascontiguousarray(x, dtype=np.float32)


def _add(win, tmp_path, name: str = "a.dat", seed: int = 7) -> str:
    path = tmp_path / name
    path.write_bytes(b"synthetic " + name.encode())          # a calibration is written beside it
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    arr = _trace(seed)
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=int(arr.size),
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, t0_s=0.0,
                         channels=(info,))
    doc_id = win._session.add_document(TraceDocument(meta=meta, channels=(arr,)))
    win._create_default_layers(win._session.document(doc_id))
    win._on_selection(doc_id, 0)
    QTest.qWait(30)
    return doc_id


def _show(win, doc_id: str) -> None:
    win._on_selection(doc_id, 0)
    QTest.qWait(30)


def _form(win):
    det = win._analysis_panel.detection_panel
    for index in range(det.mode_tabs.count()):
        if det.mode_tabs.tabText(index) == "Detection":
            det.mode_tabs.setCurrentIndex(index)
    return det


def _type(box, text: str) -> None:
    box.setFocus()
    box.selectAll()
    QTest.keyClicks(box, text)
    QTest.keyClick(box, QtCore.Qt.Key_Tab)


def _detect(win, qtbot, during=lambda: None) -> None:
    """Press Detect, do ``during`` while the run is in flight, then let it land."""
    det = _form(win)
    with qtbot.waitSignal(win._analysis_controller.finished, timeout=WAIT):
        QTest.mouseClick(det.detect_button, QtCore.Qt.LeftButton)
        assert win._analysis_controller.is_busy()
        during()
    qtbot.wait(100)


def _batch(win, qtbot, during=lambda: None) -> None:
    with qtbot.waitSignal(win._batch_controller.finished, timeout=WAIT):
        win._batch_detect()
        assert win._batch_controller.is_busy()
        during()
    qtbot.wait(100)


def _apply_gain(win, qtbot, gain: str) -> None:
    win._calibration_panel._gain.setText(gain)
    win._calibration_panel._btn_apply.click()
    qtbot.wait(20)


def _undo(win) -> str:
    """Press Edit > Undo and return the name it had; "" when it was greyed."""
    win._on_edit_menu_about_to_show()
    if not win._act_undo.isEnabled():
        return ""
    name = win._act_undo.text()
    win._act_undo.trigger()
    QTest.qWait(30)
    return name


def _redo(win) -> str:
    win._on_edit_menu_about_to_show()
    if not win._act_redo.isEnabled():
        return ""
    name = win._act_redo.text()
    win._act_redo.trigger()
    QTest.qWait(30)
    return name


def _has_table(win, doc_id: str, module: str = S) -> bool:
    return win._session.results.get(doc_id, 0, module) is not None


def _boxes(det) -> tuple[float, float]:
    return det.k_in.value(), det.k_out.value()


# -- a setting typed while the run works is newer than the run ----------------------------------

def test_typed_during_a_first_run_is_undone_before_the_run_and_its_setting(win, qtbot, tmp_path):
    doc_id = _add(win, tmp_path)
    det = _form(win)
    _type(det.k_in, "6")

    _detect(win, qtbot, during=lambda: _type(det.k_out, "2.5"))

    assert _undo(win) == "Undo Change k_out 2 → 2.5"
    assert _has_table(win, doc_id) and _boxes(det) == (6.0, 2.0)
    assert _undo(win) == "Undo Schmitt detection and 1 setting change"
    assert not _has_table(win, doc_id) and _boxes(det) == (5.0, 2.0)
    assert _redo(win) == "Redo Schmitt detection and 1 setting change"
    assert _redo(win) == "Redo Change k_out 2 → 2.5"
    assert _has_table(win, doc_id) and _boxes(det) == (6.0, 2.5)


def test_typed_during_a_rerun_is_undone_before_the_rerun_and_its_setting(win, qtbot, tmp_path):
    doc_id = _add(win, tmp_path)
    det = _form(win)
    _detect(win, qtbot)
    _type(det.k_in, "6")

    _detect(win, qtbot, during=lambda: _type(det.k_out, "2.5"))

    assert _undo(win) == "Undo Change k_out 2 → 2.5"
    assert _undo(win) == "Undo Re-run detection and 1 setting change"
    assert _boxes(det) == (5.0, 2.0)
    assert win._session.results.get(doc_id, 0, S).params["k_in"] == 5.0


def test_typed_during_a_run_with_no_setting_before_it_leaves_the_run_alone(win, qtbot, tmp_path):
    doc_id = _add(win, tmp_path)
    det = _form(win)

    _detect(win, qtbot, during=lambda: _type(det.k_out, "2.5"))

    assert _undo(win) == "Undo Change k_out 2 → 2.5"
    assert _undo(win) == "Undo Schmitt detection"
    assert not _has_table(win, doc_id)


def test_typed_and_typed_back_during_a_run_leaves_two_steps_that_each_change_something(
        win, qtbot, tmp_path):
    """The second value may still be waiting to become a step when the run lands."""
    _add(win, tmp_path)
    det = _form(win)
    _detect(win, qtbot)

    def there_and_back():
        _type(det.k_out, "1")
        win._on_edit_menu_about_to_show()                   # the first is a step already
        _type(det.k_out, "2")

    _detect(win, qtbot, during=there_and_back)

    assert _boxes(det) == (5.0, 2.0) and det.detect_button.text() == "Detect"
    assert _undo(win) == "Undo Change k_out 1 → 2"
    assert _boxes(det) == (5.0, 1.0)
    assert _undo(win) == "Undo Change k_out 2 → 1"
    assert _boxes(det) == (5.0, 2.0)
    assert _undo(win) == "Undo Re-run detection"


def test_redo_pressed_during_a_run_is_newer_than_the_run(win, qtbot, tmp_path):
    doc_id = _add(win, tmp_path)
    det = _form(win)
    _type(det.k_in, "6")
    assert _undo(win) == "Undo Change k_in 5 → 6"          # launched with Start 5

    _detect(win, qtbot, during=lambda: _redo(win))

    assert _boxes(det) == (6.0, 2.0) and det.detect_button.text() == "Detect ●"
    assert _undo(win) == "Undo Change k_in 5 → 6"
    assert _has_table(win, doc_id) and _boxes(det) == (5.0, 2.0)
    assert _undo(win) == "Undo Schmitt detection"
    assert not _has_table(win, doc_id)


def test_undo_pressed_during_a_first_run_stays_on_the_form(win, qtbot, tmp_path):
    doc_id = _add(win, tmp_path)
    det = _form(win)
    _type(det.k_in, "6")

    _detect(win, qtbot, during=lambda: _undo(win))

    assert win._session.results.get(doc_id, 0, S).params["k_in"] == 6.0
    assert det.k_in.value() == 5.0 and det.detect_button.text() == "Detect ●"
    assert _redo(win) == "Redo Change k_in 5 → 6"
    assert det.k_in.value() == 6.0 and det.detect_button.text() == "Detect"


def test_undo_pressed_during_a_rerun_stays_on_the_form(win, qtbot, tmp_path):
    doc_id = _add(win, tmp_path)
    det = _form(win)
    _detect(win, qtbot)
    _type(det.k_in, "6")

    _detect(win, qtbot, during=lambda: _undo(win))

    assert win._session.results.get(doc_id, 0, S).params["k_in"] == 6.0
    assert det.k_in.value() == 5.0 and det.detect_button.text() == "Detect ●"


def test_typed_during_a_re_measure_stays_and_is_undone_first(win, qtbot, tmp_path):
    doc_id = _add(win, tmp_path)
    det = _form(win)
    _detect(win, qtbot)

    with qtbot.waitSignal(win._analysis_controller.finished, timeout=WAIT):
        win._analysis_panel.remeasure_active_detection()
        assert win._analysis_controller.is_busy()
        _type(det.k_in, "9")
    qtbot.wait(100)

    assert det.k_in.value() == 9.0 and det.detect_button.text() == "Detect ●"
    assert _undo(win) == "Undo Change k_in 5 → 9"
    assert _undo(win) == "Undo Re-measure depths"
    assert _has_table(win, doc_id)


def test_typed_during_a_re_measure_started_from_the_comparison_is_undone_first(
        win, qtbot, tmp_path, monkeypatch):
    """The report's "Re-measure now" launches while the comparison's own ``finished`` is still
    being delivered, so the end of the comparison must leave the new run's mark alone."""
    from nanoscope.gui.panels import EstimatorCompareDialog

    doc_id = _add(win, tmp_path)
    det = _form(win)
    _detect(win, qtbot)
    monkeypatch.setattr(EstimatorCompareDialog, "exec",
                        lambda self: QtWidgets.QDialog.DialogCode.Accepted)   # "Re-measure now"
    controller = win._analysis_controller
    with qtbot.waitSignal(controller.finished, timeout=WAIT):
        win._act_compare_baseline.trigger()
    assert controller.is_busy()                                 # the re-measure is running

    with qtbot.waitSignal(controller.finished, timeout=WAIT):
        _type(det.k_in, "9")
    qtbot.wait(100)

    assert det.k_in.value() == 9.0 and det.detect_button.text() == "Detect ●"
    assert _undo(win) == "Undo Change k_in 5 → 9"
    assert _undo(win) == "Undo Re-measure depths"
    assert _has_table(win, doc_id)


def test_typed_during_a_batch_run_is_undone_before_the_run_and_its_setting(win, qtbot, tmp_path):
    doc_id = _add(win, tmp_path)
    det = _form(win)
    _type(det.k_in, "6")

    _batch(win, qtbot, during=lambda: _type(det.k_out, "2.5"))

    assert det.k_out.value() == 2.5 and det.detect_button.text() == "Detect ●"
    assert _undo(win) == "Undo Change k_out 2 → 2.5"
    assert _undo(win) == "Undo Schmitt detection and 1 setting change"
    assert not _has_table(win, doc_id) and _boxes(det) == (5.0, 2.0)


def test_a_cancelled_run_leaves_no_mark(win, qtbot, tmp_path):
    doc_id = _add(win, tmp_path)
    det = _form(win)
    _type(det.k_in, "6")
    QTest.mouseClick(det.detect_button, QtCore.Qt.LeftButton)
    assert win._analysis_controller.is_busy()

    win._cancel_load()
    qtbot.wait(100)

    assert getattr(win, "_launch_mark", None) is None and not _has_table(win, doc_id)
    _detect(win, qtbot)                                     # the next run takes the setting
    assert _undo(win) == "Undo Schmitt detection and 1 setting change"
    assert not _has_table(win, doc_id) and det.k_in.value() == 5.0


# -- the form without a table keeps its own settings --------------------------------------------

def test_typed_while_a_first_run_is_undone_survives_redo_and_undo(win, qtbot, tmp_path):
    doc_id = _add(win, tmp_path)
    det = _form(win)
    _type(det.k_in, "6")
    _detect(win, qtbot)
    assert _undo(win) == "Undo Schmitt detection and 1 setting change"
    _type(det.k_out, "2.5")

    assert _redo(win) == "Redo Schmitt detection and 1 setting change"
    assert _boxes(det) == (6.0, 2.0)
    assert _undo(win) == "Undo Schmitt detection and 1 setting change"
    assert not _has_table(win, doc_id) and _boxes(det) == (5.0, 2.5)
    assert _undo(win) == "Undo Change k_out 2 → 2.5"
    assert _boxes(det) == (5.0, 2.0)


# -- a first run takes every setting that made it, wherever it stands ---------------------------

def test_first_run_takes_both_settings_around_a_calibration(win, qtbot, tmp_path):
    doc_id = _add(win, tmp_path)
    det = _form(win)
    _type(det.k_in, "6")
    _apply_gain(win, qtbot, "2")
    _type(det.k_out, "2.5")

    _detect(win, qtbot)

    assert _undo(win) == "Undo Schmitt detection and 2 setting changes"
    assert not _has_table(win, doc_id) and _boxes(det) == (5.0, 2.0)
    assert _undo(win) == "Undo Apply calibration"
    assert _redo(win) == "Redo Apply calibration"
    assert _redo(win) == "Redo Schmitt detection and 2 setting changes"
    assert _has_table(win, doc_id) and _boxes(det) == (6.0, 2.5)


def test_first_run_takes_its_setting_across_another_recordings_calibration(win, qtbot, tmp_path):
    other = _add(win, tmp_path, "b.dat", seed=8)
    doc_id = _add(win, tmp_path, "a.dat")
    det = _form(win)
    _type(det.k_in, "6")
    win._on_edit_menu_about_to_show()                       # commits the edit
    _show(win, other)
    _apply_gain(win, qtbot, "2")
    _show(win, doc_id)

    _detect(win, qtbot)

    assert _undo(win) == "Undo Schmitt detection and 1 setting change"
    assert not _has_table(win, doc_id) and det.k_in.value() == 5.0


def _discard(win, qtbot, doc_id: str) -> None:
    win._ask_to_discard_table = lambda _question: True
    win._act_discard_table.trigger()
    qtbot.wait(50)
    assert not _has_table(win, doc_id)


def test_a_run_after_a_discard_takes_the_settings_it_was_made_with(win, qtbot, tmp_path):
    """One of them changed before the Discard: left a step of its own, it had nothing to
    change once the old table came back."""
    doc_id = _add(win, tmp_path)
    det = _form(win)
    _detect(win, qtbot)
    _type(det.k_in, "6")
    win._on_edit_menu_about_to_show()                       # commits the edit
    _discard(win, qtbot, doc_id)
    _type(det.k_out, "2.5")
    _detect(win, qtbot)

    assert _undo(win) == "Undo Schmitt detection and 2 setting changes"
    assert not _has_table(win, doc_id) and _boxes(det) == (5.0, 2.0)
    assert _undo(win) == "Undo Discard the Schmitt table"
    assert _has_table(win, doc_id)
    assert _undo(win) == "Undo Schmitt detection"
    assert not _has_table(win, doc_id) and _undo(win) == ""


def test_undoing_past_a_discard_ends_at_the_starting_settings(win, qtbot, tmp_path):
    """Undo takes back the change made after the Discard, then the Discard, and on to the
    first run: the session ends with the settings it began with."""
    doc_id = _add(win, tmp_path)
    det = _form(win)
    _detect(win, qtbot)
    _type(det.k_out, "1")
    win._on_edit_menu_about_to_show()
    _discard(win, qtbot, doc_id)
    _type(det.k_out, "2.5")

    while _undo(win):
        pass

    assert not _has_table(win, doc_id) and _boxes(det) == (5.0, 2.0)


# -- Batch detect reads the box being typed in ---------------------------------------------------

def test_batch_detect_uses_the_value_being_typed(win, qtbot, tmp_path):
    doc_id = _add(win, tmp_path)
    det = win._analysis_panel.detection_panel
    win._reveal_detection_panel()
    det.show_detection_tab()
    det.set_detector(C)
    QtWidgets.QApplication.processEvents()
    box = det.cusum_h
    top = box.window()
    top.raise_()
    top.activateWindow()
    qtbot.waitUntil(lambda: QtWidgets.QApplication.activeWindow() is top, timeout=3000)
    box.setFocus(QtCore.Qt.OtherFocusReason)
    qtbot.waitUntil(lambda: QtWidgets.QApplication.focusWidget() is box, timeout=3000)
    box.selectAll()
    QTest.keyClicks(box, "9")                               # typed, not committed

    _batch(win, qtbot)

    assert win._session.results.get(doc_id, 0, C).params["cusum_h"] == pytest.approx(9.0)
    assert box.value() == pytest.approx(9.0)
