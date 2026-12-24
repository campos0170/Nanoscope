"""The sentences about missing sub-state levels name a step that brings them back.

Two of them did not. A fit overtaken by a gain edit said "run the fit again", which *Fit sub-state
levels* refuses on the table the edit left stale. And the Event inspector promised a re-fit on a mask
edit for every standing fit, also one whose re-fit inputs are gone from memory: a fit reopened with a
project, or one let go because two others were fitted since.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. ----------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtWidgets

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
N = 72_000
EVENTS = [(8_000, 8_300), (22_000, 22_250), (36_000, 36_400), (50_000, 50_300), (64_000, 64_260)]
SCHMITT, MANUAL = "detect.schmitt", "detect.manual"
RERUN = "re-run Analysis ▸ Fit sub-state levels (CUSUM)…"
ON_RELEASE = "re-fitted on release"


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    w._ask_to_discard_table = lambda _question: True
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _recording(window, tmp_path, name: str, seed: int) -> str:
    """Five events of two levels, 30 and 42 pA below a 100 pA open pore."""
    x = np.full(N, 100.0) + np.random.default_rng(seed).normal(0.0, 1.5, N)
    for start, end in EVENTS:
        x[start:end] -= 30.0
        x[(start + end) // 2:end] -= 12.0
    path = tmp_path / f"{name}.dat"
    path.write_bytes(b"synthetic")
    meta = RecordingMeta(
        path=path, format_name="synthetic", n_samples=N, sample_rate_hz=FS,
        rate_provenance=Provenance.FILE_META,
        channels=(ChannelInfo(index=0, name="current", raw_units="pA",
                              kind=ChannelKind.CURRENT),))
    doc = TraceDocument(meta=meta, channels=(np.ascontiguousarray(x, dtype=np.float32),))
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    return doc_id


def _detect(window, qtbot, doc_id) -> None:
    window._on_selection(doc_id, 0)
    detection = window._analysis_panel.detection_panel
    detection.detector_combo.setCurrentIndex(detection.detector_combo.findData(SCHMITT))
    detection.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        window._analysis_panel.trigger_detection()
    qtbot.wait(20)


def _idle(window, qtbot) -> None:
    qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=60_000)
    qtbot.wait(20)


def _fit(window, qtbot) -> None:
    window._fit_levels()
    _idle(window, qtbot)


def _set_gain(window, qtbot, gain: str) -> None:
    calibration = window._calibration_panel
    calibration._gain.setText(gain)
    calibration._units.setText("pA")
    calibration.apply_button.click()
    qtbot.wait(50)


def _levels(window, doc_id, event_id: "int | None" = None) -> int:
    fit = window._session.results.get(doc_id, 0, "fit.levels")
    if fit is None:
        return 0
    return len(fit.payload) if event_id is None else int((fit.payload.event_id == event_id).sum())


def _frame(window):
    return window._analysis_panel.current_detection().payload.df


def _move_end(window, qtbot, event_id: int, samples: int) -> None:
    """Drag the right edge of an event in the Inspector and let go."""
    inspector = window._event_inspector
    inspector.show_event(event_id)
    row = _frame(window).set_index("event_id").loc[event_id]
    x = window._session.x_axis(window._analysis_panel.current_detection().doc_id).values
    inspector._region.setRegion((float(x[int(row.start_idx)]),
                                 float(x[int(row.end_idx) + samples])))
    inspector._region.sigRegionChangeFinished.emit(inspector._region)
    qtbot.wait(20)


def _note(window, qtbot, event_id: int) -> str:
    window._open_event_inspector()
    window._event_inspector.show_event(event_id)
    qtbot.wait(20)
    return window._event_inspector.level_note()


# -- a fit overtaken while it runs --------------------------------------------------------------

def test_a_fit_overtaken_by_a_gain_edit_sends_the_user_to_the_detection(window, qtbot, tmp_path):
    doc_id = _recording(window, tmp_path, "a", 1)
    _detect(window, qtbot, doc_id)
    window._act_fit_levels.trigger()
    assert window._analysis_controller.is_busy(), "setup: the fit is running"
    _set_gain(window, qtbot, "2")
    _idle(window, qtbot)

    said = window.statusBar().currentMessage()
    assert said.startswith("Sub-state fit discarded"), said
    assert said.endswith("run the detection again, then fit the levels."), said

    _detect(window, qtbot, doc_id)
    _fit(window, qtbot)
    assert _levels(window, doc_id) == 2 * len(EVENTS), window.statusBar().currentMessage()


def test_a_fit_overtaken_on_a_manual_table_sends_the_user_to_rebuild(window, qtbot, tmp_path):
    doc_id = _recording(window, tmp_path, "a", 1)
    window._on_selection(doc_id, 0)
    for start, end in EVENTS:
        assert window._analysis_panel.add_manual_event(doc_id, 0, start, end).ok
    window._act_fit_levels.trigger()
    assert window._analysis_controller.is_busy(), "setup: the fit is running"
    _set_gain(window, qtbot, "2")
    _idle(window, qtbot)

    said = window.statusBar().currentMessage()
    assert said.startswith("Sub-state fit discarded"), said
    assert said.endswith("rebuild the Manual table, then fit the levels."), said


def test_a_fit_overtaken_by_an_edit_can_be_run_again(window, qtbot, tmp_path):
    doc_id = _recording(window, tmp_path, "a", 1)
    _detect(window, qtbot, doc_id)
    window._act_fit_levels.trigger()
    assert window._analysis_controller.is_busy(), "setup: the fit is running"
    window._analysis_panel.set_event_accepted(0, False)
    _idle(window, qtbot)

    said = window.statusBar().currentMessage()
    assert said.startswith("Sub-state fit discarded"), said
    assert said.endswith("run the fit again."), said

    window._act_fit_levels.trigger()
    _idle(window, qtbot)
    assert _levels(window, doc_id) == 2 * (len(EVENTS) - 1), window.statusBar().currentMessage()


# -- the Inspector's notes on a fit that cannot re-fit one event ----------------------------------

def _fitted_without_event_0(window, qtbot, tmp_path, why: str, others: int) -> str:
    """Levels on a recording whose event 0 has none, then on ``others`` more; back on the first."""
    ids = [_recording(window, tmp_path, name, seed)
           for seed, name in enumerate("abc"[:1 + others], start=1)]
    first = ids[0]
    _detect(window, qtbot, first)
    if why == "rejected":
        window._analysis_panel.set_event_accepted(0, False)
        _fit(window, qtbot)
    else:
        _fit(window, qtbot)
        window._open_event_inspector()
        row = _frame(window).iloc[0]
        _move_end(window, qtbot, 0, -int(row.end_idx - row.start_idx - 8))
    for doc_id in ids[1:]:
        _detect(window, qtbot, doc_id)
        _fit(window, qtbot)
    window._on_selection(first, 0)
    qtbot.wait(20)
    assert _levels(window, first) == 2 * (len(EVENTS) - 1), "setup: the other events have theirs"
    return first


def _undo_the_reason(window, qtbot, why: str) -> None:
    if why == "rejected":
        window._analysis_panel.set_event_accepted(0, True)
        qtbot.wait(20)
        _move_end(window, qtbot, 0, -30)
    else:
        _move_end(window, qtbot, 0, 200)


@pytest.mark.parametrize("why", ["rejected", "short"])
def test_the_note_names_the_command_once_the_refit_inputs_are_gone(window, qtbot, tmp_path, why):
    doc_id = _fitted_without_event_0(window, qtbot, tmp_path, why, others=2)

    note = _note(window, qtbot, 0)
    assert ON_RELEASE not in note, note
    assert note.count(RERUN) == 1 and note.endswith(f"then {RERUN} to measure it."), note

    _undo_the_reason(window, qtbot, why)
    assert _levels(window, doc_id, 0) == 0, "setup: a mask edit measures nothing here"
    _fit(window, qtbot)
    assert _levels(window, doc_id, 0) >= 2, window.statusBar().currentMessage()
    assert _note(window, qtbot, 0) == ""


@pytest.mark.parametrize("why", ["rejected", "short"])
def test_the_note_promises_a_refit_where_a_mask_edit_does_it(window, qtbot, tmp_path, why):
    doc_id = _fitted_without_event_0(window, qtbot, tmp_path, why, others=0)

    assert _note(window, qtbot, 0).endswith(f"and they are {ON_RELEASE}.")

    _undo_the_reason(window, qtbot, why)
    assert _levels(window, doc_id, 0) >= 2, window.statusBar().currentMessage()


def test_the_note_names_the_command_after_a_project_is_reopened(window, qtbot, tmp_path,
                                                                monkeypatch):
    csv = tmp_path / "a.csv"
    x = np.full(N, 100.0) + np.random.default_rng(1).normal(0.0, 1.5, N)
    for start, end in EVENTS:
        x[start:end] -= 30.0
        x[(start + end) // 2:end] -= 12.0
    np.savetxt(csv, np.column_stack([np.arange(N) / FS, x]), delimiter=",", fmt=["%.6f", "%.4f"],
               header="time,current", comments="")
    window.open_paths([str(csv)])
    qtbot.waitUntil(lambda: window._active_open is None and not window._open_queue, timeout=60_000)
    doc_id = window._session.documents()[0].doc_id
    _detect(window, qtbot, doc_id)
    window._analysis_panel.set_event_accepted(0, False)
    _fit(window, qtbot)
    project = tmp_path / "study.nanoscope"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(project), "")))
    assert window._save_project_as()

    reopened = MainWindow()
    qtbot.addWidget(reopened)
    try:
        with qtbot.waitSignal(reopened.projectRestored, timeout=60_000):
            reopened._open_project(str(project))
        qtbot.wait(100)
        doc_id = reopened._session.documents()[0].doc_id
        reopened._on_selection(doc_id, 0)
        assert _levels(reopened, doc_id) == 2 * (len(EVENTS) - 1), "setup: the fit came back"

        note = _note(reopened, qtbot, 0)
        assert ON_RELEASE not in note, note
        assert note.endswith(f"Accept it again, then {RERUN} to measure it."), note
    finally:
        reopened._analysis_controller.abort()
        reopened._dirty = False
