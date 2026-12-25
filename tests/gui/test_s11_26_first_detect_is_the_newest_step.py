"""S11-26: a first detection is the newest step, so Edit ▸ Undo takes it back first.

After Calibration ▸ Apply and a first Detect with the form untouched, the table's birth was filed
at the OLDEST end of the undo journal, so Ctrl+Z took back the calibration (deleting the
``.npcal.json`` beside the recording) while the events just detected stayed; only a later press
reached the detection. Now the detection is first. A setting changed before the calibration still
goes with the run that used it: taken away on its own the table would leave that step unreachable.

Synthetic data only, with ``meta.path`` under ``tmp_path``.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.analysis.detect import detect_events
from nanoscope.analysis.events import EventSet
from nanoscope.core.analysis import AnalysisResult
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 50_000.0
N = 100_000
S = "detect.schmitt"
_EVENTS = [(10_000, 10_300), (20_000, 20_250), (30_000, 30_400), (60_000, 60_350)]


def _trace(seed: int) -> np.ndarray:
    x = np.full(N, 100.0) + np.random.default_rng(seed).normal(0.0, 1.5, N)
    for start, end in _EVENTS:
        x[start:end] -= 30.0
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()


def _install(w: MainWindow, tmp_path, name: str = "pore.dat", seed: int = 0) -> str:
    path = tmp_path / name
    path.write_bytes(b"synthetic")          # the calibration file goes beside a real file
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=N, sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, channels=(info,))
    doc = TraceDocument(meta=meta, channels=(_trace(seed),))
    doc_id = w._session.add_document(doc)
    w._create_default_layers(doc)
    w._on_selection(doc_id, 0)
    return doc_id


def _apply_gain_2(w: MainWindow, qtbot) -> None:
    w._calibration_panel._gain.setText("2")
    w._calibration_panel._btn_apply.click()
    qtbot.wait(20)


def _detect(w: MainWindow, qtbot) -> None:
    with qtbot.waitSignal(w._analysis_controller.finished, timeout=30_000):
        w._analysis_panel.trigger_detection()
    qtbot.wait(20)


def _undo_row(w: MainWindow) -> str:
    w._on_edit_menu_about_to_show()
    return w._act_undo.text()


def _redo_row(w: MainWindow) -> str:
    w._on_edit_menu_about_to_show()
    return w._act_redo.text()


def _state(w: MainWindow, doc_id: str) -> tuple:
    return (w._session.results.get(doc_id, 0, S) is not None,
            w._session.calibration(doc_id, 0).gain)


def test_after_apply_and_a_first_detect_the_first_undo_is_the_detection(window, qtbot, tmp_path):
    doc_id = _install(window, tmp_path)
    sidecar = tmp_path / "pore.dat.npcal.json"
    _apply_gain_2(window, qtbot)
    assert sidecar.exists(), "setup: no calibration file"
    _detect(window, qtbot)

    assert _undo_row(window) == "Undo Schmitt detection"
    window._act_undo.trigger()
    assert _state(window, doc_id) == (False, 2.0)
    assert sidecar.exists(), "the calibration file went with the wrong press"

    assert _undo_row(window) == "Undo Apply calibration"
    window._act_undo.trigger()
    assert _state(window, doc_id) == (False, 1.0)

    assert _redo_row(window) == "Redo Apply calibration"       # oldest first, and back
    window._act_redo.trigger()
    assert _redo_row(window) == "Redo Schmitt detection"
    window._act_redo.trigger()
    assert _state(window, doc_id) == (True, 2.0)


def test_after_a_batch_detect_the_first_undo_is_the_detection(window, qtbot, tmp_path):
    doc_a = _install(window, tmp_path, "a.dat", 0)
    _apply_gain_2(window, qtbot)
    doc_b = _install(window, tmp_path, "b.dat", 1)
    _apply_gain_2(window, qtbot)
    with qtbot.waitSignal(window._batch_controller.finished, timeout=30_000):
        window._batch_detect()
    qtbot.wait(100)
    for doc_id in (doc_a, doc_b):
        window._on_selection(doc_id, 0)
        assert _undo_row(window) == "Undo Schmitt detection", doc_id


def test_a_setting_changed_before_the_calibration_still_goes_with_the_run(window, qtbot,
                                                                          tmp_path):
    doc_id = _install(window, tmp_path)
    det = window._analysis_panel.detection_panel
    k_in = det.k_in.value()
    det.k_in.setValue(k_in + 1.0)
    _undo_row(window)                                   # commits the edit
    _apply_gain_2(window, qtbot)
    _detect(window, qtbot)

    assert _undo_row(window) == "Undo Schmitt detection and 1 setting change"
    window._act_undo.trigger()
    assert _state(window, doc_id) == (False, 2.0)
    assert det.k_in.value() == pytest.approx(k_in)

    assert _undo_row(window) == "Undo Apply calibration"
    window._act_undo.trigger()
    assert _state(window, doc_id) == (False, 1.0)
    assert not window._act_undo.isEnabled(), window._act_undo.text()

    window._act_redo.trigger()
    assert _redo_row(window) == "Redo Schmitt detection and 1 setting change"
    window._act_redo.trigger()
    assert _state(window, doc_id) == (True, 2.0)
    assert det.k_in.value() == pytest.approx(k_in + 1.0)


def test_a_draft_the_table_did_not_run_stays_reachable(window, qtbot, tmp_path):
    """A table another route made keeps the edit as its form's draft (13.4 Q6): Undo takes the
    draft while the table is there, then the table, then the calibration."""
    doc_b = _install(window, tmp_path, "b.dat", 1)
    det = window._analysis_panel.detection_panel
    k_in = det.k_in.value()
    det.k_in.setValue(k_in + 1.0)
    _undo_row(window)
    _apply_gain_2(window, qtbot)
    _install(window, tmp_path, "a.dat", 0)
    session = window._session
    signal = session.document(doc_b).channels[0]
    frame, prov = detect_events(signal, FS, baseline=100.0, min_dwell_s=1e-4)
    session.add_result(AnalysisResult(              # lands on B while A is on screen
        module_id=S, module_version="1.0", doc_id=doc_b, channel=0, params={},
        calibration_fingerprint=session.calibration(doc_b, 0).fingerprint(),
        payload=EventSet(frame, prov)))
    qtbot.wait(20)

    window._on_selection(doc_b, 0)
    for expected in (f"Undo Change start threshold {k_in:g} → {k_in + 1.0:g}", "Undo Schmitt detection",
                     "Undo Apply calibration"):
        assert _undo_row(window) == expected
        window._act_undo.trigger()
    assert window._session.results.get(doc_b, 0, S) is None
    assert det.k_in.value() == pytest.approx(k_in)


def test_a_batch_table_born_off_screen_takes_its_setting_with_it(window, qtbot, tmp_path):
    doc_b = _install(window, tmp_path, "b.dat", 1)
    det = window._analysis_panel.detection_panel
    k_in = det.k_in.value()
    det.k_in.setValue(k_in + 1.0)
    _undo_row(window)
    _apply_gain_2(window, qtbot)
    _install(window, tmp_path, "a.dat", 0)              # the batch is launched from here
    with qtbot.waitSignal(window._batch_controller.finished, timeout=30_000):
        window._batch_detect()
    qtbot.wait(100)

    window._on_selection(doc_b, 0)
    # The batch ran the form that setting is in, so it made B's table and goes with it.
    assert _undo_row(window) == "Undo Schmitt detection and 1 setting change"
    window._act_undo.trigger()
    assert window._session.results.get(doc_b, 0, S) is None
    assert det.k_in.value() == pytest.approx(k_in)
    assert _undo_row(window) == "Undo Apply calibration"
