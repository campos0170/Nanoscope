"""*Fit sub-state levels* refuses a table the recording has moved away from.

The fit reads the live trace against the noise and the depths stored in the event table. After a
gain change it ran without a word on the stale table and found one level where there are two.
It now says why it did not run, as Add event and Re-measure do, before any dialog or job.

So on such a table no other sentence may send the user to that command: the status line after a
Redo, and the Event inspector's note on missing levels, name what has to happen first (run the
detection again, or rebuild the Manual table). A mask edit on a table from another gain, offset or
sample rate is refused before it starts; on a Manual table whose open-pore estimator moved it still
goes ahead, and names that step too.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis import cusum
from nanoscope.core.document import TraceDocument
from nanoscope.core.sample_rate import SampleRateDeclaration
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.event_inspector import (
    level_gap_cold,
    level_gap_empty,
    level_gap_failed,
    level_gap_rejected,
    level_gap_too_short,
    level_gap_unfitted,
)
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
N = 100_000
EVENTS = [(10_000, 10_300), (30_000, 30_250), (50_000, 50_400), (70_000, 70_200)]
CALIBRATION_MOVED = ("No levels were fitted. Re-run first — the calibration changed since this "
                     "table was detected.")


def _doc(path):
    rng = np.random.default_rng(0)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    for s, e in EVENTS:
        x[s:e] -= 30.0
        x[(s + e) // 2:e] -= 12.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=x.size,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    return TraceDocument(meta=meta, channels=(np.ascontiguousarray(x, dtype=np.float32),))


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


@pytest.fixture
def modals(monkeypatch):
    seen = []
    for kind in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QtWidgets.QMessageBox, kind,
                            staticmethod(lambda *a, **k: seen.append(a)))
    return seen


def _open(window, tmp_path) -> str:
    doc = _doc(tmp_path / "pore.dat")
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    return doc_id


def _detect(window, qtbot) -> None:
    panel = window._analysis_panel
    panel.detection_panel.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        panel.trigger_detection()
    qtbot.wait(20)


def _calibrate(window, qtbot, gain: str, units: str = "pA") -> None:
    window._calibration_panel._gain.setText(gain)
    window._calibration_panel._units.setText(units)
    window._calibration_panel.apply_button.click()
    qtbot.wait(50)


def _fit(window, qtbot) -> None:
    assert window._act_fit_levels.isEnabled(), "the refusal is said; the command stays live"
    window._act_fit_levels.trigger()
    qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=60_000)
    qtbot.wait(20)


def _refused(window, doc_id, sentence: str) -> None:
    assert window.statusBar().currentMessage() == sentence
    assert window._level_fit is None
    assert window._session.results.get(doc_id, 0, "fit.levels") is None
    assert window._level_fit_pending is None
    assert window._act_fit_levels.isEnabled()


def test_a_gain_edit_refuses_the_fit_until_the_recording_is_detected_again(
        window, qtbot, tmp_path, modals):
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot)
    _calibrate(window, qtbot, "0.001", "nA")

    _fit(window, qtbot)

    _refused(window, doc_id, CALIBRATION_MOVED)
    assert not modals
    _detect(window, qtbot)
    _fit(window, qtbot)
    levels = window._level_fit.payload
    assert (levels.groupby("event_id").size() == 2).all(), levels


def _offset(window, qtbot, offset: str) -> None:
    window._calibration_panel._offset.setText(offset)
    window._calibration_panel.apply_button.click()
    qtbot.wait(50)


def test_an_offset_edit_refuses_it_too_and_a_change_taken_back_does_not(window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path)
    _offset(window, qtbot, "5")
    _detect(window, qtbot)
    _offset(window, qtbot, "7")
    _fit(window, qtbot)
    _refused(window, doc_id, CALIBRATION_MOVED)

    _offset(window, qtbot, "5")              # back to the calibration the table was made under
    _fit(window, qtbot)
    assert window._level_fit is not None


def test_a_unit_label_edit_is_not_stale(window, qtbot, tmp_path):
    _open(window, tmp_path)
    _detect(window, qtbot)
    _calibrate(window, qtbot, "1", "nA")
    _fit(window, qtbot)
    assert window._level_fit is not None


def test_a_declared_sample_rate_refuses_it_with_the_line_s_own_sentence(window, qtbot, tmp_path,
                                                                        modals):
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot)
    window._session.set_sample_rate_declaration(
        doc_id, SampleRateDeclaration("sample_rate", sample_rate_hz=50_000.0))
    qtbot.wait(50)

    _fit(window, qtbot)

    line = window._analysis_panel._stale_edit_refusal(
        window._analysis_panel.current_detection(), "No levels were fitted.")
    assert line is not None and "Re-run detection" in line
    _refused(window, doc_id, line)
    assert not modals


def test_a_stale_manual_table_is_told_to_rebuild(window, qtbot, tmp_path, modals):
    doc_id = _open(window, tmp_path)
    assert window._analysis_panel.add_manual_event(doc_id, 0, *EVENTS[0]).ok
    qtbot.wait(20)
    _calibrate(window, qtbot, "2")

    _fit(window, qtbot)

    assert window.statusBar().currentMessage().startswith("No levels were fitted. ")
    assert "Rebuild the Manual table first." in window.statusBar().currentMessage()
    assert window._level_fit is None and not modals


# -- the other sentences that send the user to the command --------------------------------------

def _inspector(window, qtbot):
    window._open_event_inspector()
    qtbot.wait(20)
    return window._event_inspector


def _drag(window, qtbot, doc_id, row: int, by: int) -> None:
    """Move the end of event ``row``'s mask by ``by`` samples, as a drag in the Inspector does."""
    insp = window._event_inspector
    df = insp.frame()
    insp.show_event(int(df["event_id"].iloc[row]))
    x = window._session.x_axis(doc_id).values
    start, end = int(df.iloc[row]["start_idx"]), int(df.iloc[row]["end_idx"])
    insp._region.setRegion((float(x[start]), float(x[end + by])))
    insp._region.sigRegionChangeFinished.emit(insp._region)
    qtbot.wait(20)


def _declare_half_rate(window, qtbot, doc_id) -> None:
    window._session.set_sample_rate_declaration(
        doc_id, SampleRateDeclaration("sample_rate", sample_rate_hz=50_000.0))
    qtbot.wait(50)


def _said(window) -> str:
    return window.statusBar().currentMessage()


def test_after_a_gain_edit_a_dragged_edge_is_refused_and_names_the_way_that_works(
        window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot)
    insp = _inspector(window, qtbot)
    _fit(window, qtbot)
    end = int(insp.frame()["end_idx"].iloc[0])
    levels = window._level_fit.payload.copy()
    _calibrate(window, qtbot, "2")

    _drag(window, qtbot, doc_id, 0, -60)

    assert _said(window).startswith("The event's bounds were not changed. "), _said(window)
    assert _said(window).endswith("Re-run detection first."), _said(window)
    assert int(insp.frame()["end_idx"].iloc[0]) == end
    assert window._level_fit.payload.equals(levels), "a refused edit took levels away"
    _detect(window, qtbot)                  # what it says ...
    _fit(window, qtbot)
    end = int(insp.frame()["end_idx"].iloc[0])
    _drag(window, qtbot, doc_id, 0, -60)    # ... works
    assert int(insp.frame()["end_idx"].iloc[0]) == end - 60
    assert window._level_fit is not None


def test_a_redo_on_a_stale_table_names_the_way_that_works(window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot)
    _inspector(window, qtbot)
    _fit(window, qtbot)
    _drag(window, qtbot, doc_id, 0, -60)    # re-fitted over the new span
    window._undo_events()
    qtbot.wait(20)
    assert _said(window).endswith(          # a current table: the command is named, and runs
        "re-run Analysis ▸ Fit sub-state levels (CUSUM)… to measure them."), _said(window)
    _fit(window, qtbot)                     # the fit covers the old span again
    _calibrate(window, qtbot, "2")

    window._redo_events()
    qtbot.wait(20)

    assert _said(window).startswith("Redone: Resize event mask."), _said(window)
    assert _said(window).endswith(
        "whose span changed — run the detection again, then fit the levels."), _said(window)


def test_the_inspector_note_names_the_way_that_works_and_the_command_once_it_is_back(
        window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot)
    insp = _inspector(window, qtbot)
    first = int(insp.frame()["event_id"].iloc[0])
    window._analysis_panel.set_event_accepted(first, False)
    _fit(window, qtbot)
    window._analysis_panel.set_event_accepted(first, True)
    insp.show_event(first)
    qtbot.wait(20)
    head = f"No sub-state levels for event {first}: the standing fit does not cover it. "
    by_command = head + "Re-run Analysis ▸ Fit sub-state levels (CUSUM)… to measure it."
    assert insp.level_note() == by_command

    _declare_half_rate(window, qtbot, doc_id)      # no navigation: the window hears of it

    assert insp.level_note() == head + "Run the detection again, then fit the levels."
    assert insp.level_note() in insp._readout.text()

    window._undo_events()                          # the declaration taken back
    qtbot.wait(50)
    assert insp.level_note() == by_command


def test_a_reason_recorded_on_a_current_table_gives_way_while_the_table_is_stale(
        window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot)
    insp = _inspector(window, qtbot)
    _fit(window, qtbot)
    first = int(insp.frame()["event_id"].iloc[0])
    window._analysis_panel.set_event_accepted(first, False)
    _drag(window, qtbot, doc_id, 0, -60)
    recorded = insp.level_note()
    assert recorded.endswith("Accept it again, then edit the mask again and they are re-fitted "
                             "on release."), recorded

    _declare_half_rate(window, qtbot, doc_id)      # the edit it names is now refused

    assert insp.level_note() == (
        f"Sub-state levels dropped for event {first}: it is rejected, and the fit measures "
        "accepted events only. Accept it again, run the detection again, then fit the levels.")

    window._undo_events()
    qtbot.wait(50)
    assert insp.level_note() == recorded


@pytest.mark.parametrize("route, ending", [
    ("too_short", "Rebuild the Manual table, widen the mask past 10 samples if it is still "
                  "shorter, then fit the levels."),
    ("rejected", "Accept it again, rebuild the Manual table, then fit the levels."),
    ("cold", "Rebuild the Manual table, then fit the levels."),
    ("raised", "Rebuild the Manual table, then fit the levels."),
    ("empty", "Rebuild the Manual table, then fit the levels."),
])
def test_every_reason_for_a_missing_level_names_the_first_step_on_a_stale_table(
        window, qtbot, tmp_path, monkeypatch, route, ending):
    """The one table the command refuses whose edges still move: a Manual table whose
    open-pore estimator was changed on the form after the fit. The edit re-fits, or says why
    not."""
    doc_id = _open(window, tmp_path)
    for start, end in EVENTS[:3]:
        assert window._analysis_panel.add_manual_event(doc_id, 0, start, end).ok
    qtbot.wait(20)
    insp = _inspector(window, qtbot)
    _fit(window, qtbot)
    baseline = window._analysis_panel.baseline_panel
    baseline.rough_s.setValue(baseline.rough_s.value() * 4)
    qtbot.wait(50)
    assert window._analysis_panel.level_fit_refusal(
        window._analysis_panel.current_detection()) is not None
    df = insp.frame()
    row = df.iloc[0]
    by = -((int(row["end_idx"]) - int(row["start_idx"])) // 2)
    if route == "too_short":
        by = int(row["start_idx"]) + cusum.MIN_SAMPLES_FOR_LEVELS - 1 - int(row["end_idx"])
    elif route == "rejected":
        window._analysis_panel.set_event_accepted(int(row["event_id"]), False)
    elif route == "cold":
        window._level_fit_inputs = None         # as after reopening the project
    elif route == "raised":
        def boom(*a, **k):
            raise RuntimeError("synthetic failure")
        monkeypatch.setattr(cusum, "fit_event_levels", boom)
    else:
        monkeypatch.setattr(cusum, "fit_event_levels", lambda *a, **k: cusum.empty_levels())

    _drag(window, qtbot, doc_id, 0, by)

    assert insp.level_note() == _said(window)
    assert insp.level_note().startswith("Sub-state levels dropped for event "), insp.level_note()
    assert insp.level_note().endswith(ending), insp.level_note()
    assert "Fit sub-state levels" not in insp.level_note()


def test_a_manual_table_is_told_to_rebuild_in_the_notes_too(window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path)
    for start, end in EVENTS[:3]:
        assert window._analysis_panel.add_manual_event(doc_id, 0, start, end).ok
    qtbot.wait(20)
    insp = _inspector(window, qtbot)
    ids = [int(i) for i in insp.frame()["event_id"]]
    window._analysis_panel.set_event_accepted(ids[1], False)
    _fit(window, qtbot)                         # accepted events only: ids[1] has no levels
    baseline = window._analysis_panel.baseline_panel
    baseline.rough_s.setValue(baseline.rough_s.value() * 4)     # the estimator moved
    qtbot.wait(50)
    insp.show_event(ids[1])
    qtbot.wait(20)
    assert insp.level_note() == (
        f"Sub-state levels dropped for event {ids[1]}: it is rejected, and the fit measures "
        "accepted events only. Accept it again, rebuild the Manual table, then fit the levels.")

    window._level_fit_inputs = None             # a reopened project's fit cannot re-fit
    _drag(window, qtbot, doc_id, 0, -60)

    assert insp.level_note() == _said(window)
    assert insp.level_note().endswith(
        "Rebuild the Manual table, then fit the levels."), insp.level_note()


@pytest.mark.parametrize("build", [
    lambda **k: level_gap_too_short(0, n_samples=9, min_samples=10, **k),
    lambda **k: level_gap_rejected(0, **k),
    lambda **k: level_gap_rejected(0, standing_fit=False, **k),
    lambda **k: level_gap_cold(0, **k),
    lambda **k: level_gap_failed(0, detail="synthetic failure", **k),
    lambda **k: level_gap_empty(0, standing_fit=False, **k),
    lambda **k: level_gap_unfitted(0, **k),
])
def test_no_sentence_names_the_command_for_a_table_that_refuses_it(build):
    current, stale = build(), build(first_step="rebuild the Manual table")
    assert "Manual" not in current
    assert "Fit sub-state levels" not in stale, stale
    assert "ebuild the Manual table" in stale and stale.endswith("then fit the levels."), stale
