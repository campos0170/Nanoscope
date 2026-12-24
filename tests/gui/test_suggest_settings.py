"""Suggest settings… -- the window half: the button, the dialog, and the job behind them.

"Suggest settings…" sits in the Detection tab's row of validation studies and proposes, for a
false-event limit the user names, the most sensitive Schmitt or CUSUM settings that meet it on
the recording's own noise. The analysis (``analysis/detector_tuning``) measures; THIS file pins
the window around it, with a fast fake in place of the measurement:

* the button: where it sits, when it is enabled, what it says, what it hands the panel;
* the refusals, each with its sentence, before anything starts;
* the dialog: inputs prefilled from the form, "Measuring…", the headline, the three tables
  and the notes with the numbers of the suggestion, Copy summary, closing with the recording;
* the job: one through the controller (label, progress, cancel, replace, failure), with a
  recording built as the studies build theirs, a KNOWN direction, and what a Detect run hands
  its detector;
* "Use these values": every changed key into the right field and unit, as a typed edit would
  be -- the un-run mark, ONE undo step, nothing detected, no stored table moved -- and the
  default-switching of min dwell and merge gap not writing over it;
* out of date: any change of what was measured says so and takes "Use these values" away;
* the dialog at its default size with the Mac's 13 px font: no clipped label;
* the guide and the inventory quote what the app says.

One test at the end runs the REAL analysis on a small recording; it is skipped while the module
is the contract stub.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import ast
import json
import re
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from nanoscope.analysis import detector_tuning
from nanoscope.analysis.cancel import check_cancelled
from nanoscope.analysis.detector_tuning import (
    CUSUM, SCHMITT, SettingsSuggestion, TuningRequest, summary_text)
from nanoscope.analysis.modules import (
    DETECTOR_PRIVATE_KEYS, DETREND_PARAM_KEYS, FILTER_PARAM_KEYS, preprocess_for_detection)
from nanoscope.core.calibration import ChannelCalibration
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui import suggest_settings_dialog as dialog_mod
from nanoscope.gui.analysis_panel import AnalysisPanel
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.panels import DetectionPanel
from nanoscope.gui.suggest_settings_dialog import (
    IDLE, MEASURING, RESULT, SuggestSettingsDialog, false_rate_rows, format_setting,
    headline_text, recall_rows, setting_rows, split_text, values_to_write)

from . import inspector_layout_rig as rig
from ._fake_tuning import make_cusum_suggestion, make_suggestion

FS = 50_000.0
N = 130_000

BUTTON = "Suggest settings…"
TIP = ("Suggests the most sensitive thresholds that keep false events under a rate you "
       "choose, measured on this recording's own noise. Nothing in the form changes until "
       "you press Use these values.")
NO_SELECTION = "Select a current recording and channel first."
DETECTORS_ONLY = "Suggest settings works with the Schmitt and CUSUM detectors only."
HIGHPASS = ("Suggest settings needs High-pass off: with it on, the far edge of each event also "
            "crosses the baseline the other way, and this measurement counts its false events on "
            "that side. Turn High-pass off and measure again.")
SAVGOL_NOTE = ("Baseline drift is set to “Savitzky-Golay baseline (subtract)”. Beside a deep, long "
               "event that method leaves the trace on the far side of the baseline for as long as "
               "its window, well beyond the 2 ms left out around each deep event, and what was "
               "found there was counted as false events. The suggestion may therefore be stricter "
               "than this recording needs; the other Baseline drift methods did not do this in "
               "tests on synthetic recordings.")
REFERENCE_START = "User reference intervals/current belong to this recording"
STOPPED = "Measuring stopped before it finished. Nothing was changed."
STEP_LABEL = "Use suggested settings"
DOT = "Detect ●"


# ================================================================================================
# builders
# ================================================================================================

def _trace(seed: int = 3) -> np.ndarray:
    """30 blockades of 2-5 ms and 20-40 pA on a 100 pA open pore with 1.5 pA white noise."""
    rng = np.random.default_rng(seed)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    pos = 2_000
    for _ in range(30):
        dwell = int(rng.integers(100, 250))
        x[pos:pos + dwell] -= float(rng.uniform(20.0, 40.0))
        pos += 4_000
    return np.ascontiguousarray(x, dtype=np.float32)


def _doc(path: Path, arr: np.ndarray, fs: float | None = FS) -> TraceDocument:
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(
        path=path, format_name="synthetic", n_samples=int(arr.size), sample_rate_hz=fs,
        rate_provenance=Provenance.FILE_META if fs else Provenance.UNKNOWN, t0_s=0.0,
        channels=(info,))
    return TraceDocument(meta=meta, channels=(arr,))


def _open(window: MainWindow, tmp_path: Path, name: str = "pore_a.dat", *,
          arr: np.ndarray | None = None, fs: float | None = FS) -> tuple[str, int]:
    """One synthetic recording whose ``meta.path`` exists (the seed reads it), selected."""
    path = tmp_path / name
    path.write_bytes(b"synthetic " + name.encode() * 64)
    doc = _doc(path, _trace() if arr is None else arr, fs)
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    return doc_id, 0


@pytest.fixture(autouse=True)
def _modules_registered():
    from nanoscope.analysis.modules import register_all
    try:
        register_all()
    except Exception:       # registered by an earlier test of the process
        pass
    yield


@pytest.fixture
def make_window(qapp, qtbot):
    made: list[MainWindow] = []

    def make() -> MainWindow:
        w = MainWindow()
        qtbot.addWidget(w)
        made.append(w)
        return w

    yield make
    for w in made:
        w._analysis_controller.abort()
        w._controller.abort()


@pytest.fixture
def window(make_window):
    return make_window()


@pytest.fixture
def modals(monkeypatch):
    """Every ``QMessageBox.exec`` (the window's "Analysis failed" box) recorded, not shown."""
    shown: list[str] = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec",
                        lambda self: shown.append(self.text()) or 0)
    return shown


class Calls:
    """What the fake measurement was handed, and what it hands back."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.hold: threading.Event | None = None     # when set, the fake waits for it (cancellably)
        self.fail: Exception | None = None

    def __len__(self) -> int:
        return len(self.calls)

    @property
    def rec(self):
        return self.calls[-1][0]

    @property
    def request(self) -> TuningRequest:
        return self.calls[-1][1]


@pytest.fixture
def fake(monkeypatch) -> Calls:
    """``detector_tuning.suggest_settings`` replaced by a fast fake with the real signature.

    The panel's job imports the module at call time on the worker thread, so patching the
    attribute is what the worker picks up. It echoes the request's own settings as ``current``
    and suggests fixed values, so every expected number here is known.
    """
    state = Calls()

    def fake_suggest(rec, request, *, progress=None):
        state.calls.append((rec, request))
        if progress is not None:
            progress(0.0, "fake: start")
        if state.hold is not None:
            deadline = time.monotonic() + 30.0
            while not state.hold.is_set() and time.monotonic() < deadline:
                check_cancelled()
                time.sleep(0.005)
        if progress is not None:
            progress(0.5, "fake: planted events")
            progress(1.0, "fake: done")
        if state.fail is not None:
            raise state.fail
        kw = request.detect_kwargs
        if request.module_id == SCHMITT:
            current = {"k_in": float(kw["k_in"]), "k_out": float(kw["k_out"]),
                       "merge_gap_s": float(kw.get("merge_gap_s") or 0.0)}
            suggested = {"k_in": 4.5, "k_out": 1.8, "merge_gap_s": 0.0002}
            shortest = request.shortest_dwell_s
            # as the analysis does: Min dwell is one of the Schmitt settings only when the
            # shortest event asked for differs from the form's Min dwell (the kwargs' own)
            if abs(float(shortest) - float(kw["min_dwell_s"])) > 1e-12:
                current["min_dwell_s"] = float(kw["min_dwell_s"])
                suggested["min_dwell_s"] = float(shortest)
        else:
            current = {"cusum_k": float(kw["cusum_k"]), "cusum_h": float(kw["cusum_h"]),
                       "min_dwell_s": float(kw["min_dwell_s"])}
            suggested = {"cusum_k": 1.0, "cusum_h": 20.0,
                         "min_dwell_s": float(request.shortest_dwell_s)}
            shortest = request.shortest_dwell_s
        return make_suggestion(
            request.module_id, current=current, suggested=suggested, recording=rec.name,
            target=request.target_false_per_min, shortest_dwell_s=shortest)

    monkeypatch.setattr(detector_tuning, "suggest_settings", fake_suggest)
    return state


def _panel(window: MainWindow) -> AnalysisPanel:
    return window._analysis_panel


def _form(window: MainWindow) -> DetectionPanel:
    return window._analysis_panel.detection_panel


def _press(window: MainWindow, qtbot) -> SuggestSettingsDialog:
    """Press the real button; the dialog it opens."""
    _form(window).suggest_button.click()
    qtbot.wait(20)
    dialog = _panel(window)._suggest_dialog
    assert dialog is not None and dialog.isVisible()
    return dialog


def _measure(window: MainWindow, qtbot, dialog: SuggestSettingsDialog) -> None:
    """Press Measure and wait for the job's answer to land in the window."""
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=120_000):
        dialog.measure_button.click()
    qtbot.wait(40)


def _use(dialog: SuggestSettingsDialog, qtbot) -> None:
    dialog.use_button.click()
    qtbot.wait(60)


def _refusals(window: MainWindow) -> list[str]:
    said: list[str] = []
    _panel(window).runRefused.connect(said.append)
    return said


def _detect(window: MainWindow, qtbot) -> None:
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        _panel(window).trigger_detection()
    qtbot.wait(40)


def _choose(window: MainWindow, qtbot, module_id: str) -> None:
    _form(window).set_detector(module_id)
    qtbot.wait(30)


# ================================================================================================
# 1. the button
# ================================================================================================

def test_the_button_sits_with_the_three_studies_and_says_what_it_does(qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    button = panel.suggest_button
    assert button.text() == BUTTON
    assert button.toolTip() == TIP
    # One or two sentences, and the second says nothing changes until "Use these values".
    assert TIP.count(". ") + 1 == 2 and "Use these values" in TIP and "!" not in TIP
    pinned = panel.page_actions[panel._detection_page]
    for sibling in (panel.detect_button, panel.sweep_button, panel.null_button,
                    panel.recovery_button):
        assert pinned.isAncestorOf(sibling) and sibling.parentWidget() is button.parentWidget()
    assert pinned.isAncestorOf(button)
    layout = button.parentWidget().layout()
    items = [layout.itemAt(i).layout() for i in range(layout.count())
             if layout.itemAt(i).layout() is not None]
    grid = next(g for g in items if g.indexOf(button) >= 0)
    assert all(grid.indexOf(b) >= 0 for b in (panel.sweep_button, panel.null_button,
                                              panel.recovery_button))


def test_the_button_is_enabled_for_both_detectors_and_follows_the_run_gate(qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    button = panel.suggest_button
    assert button.isEnabled()
    panel.set_detector(CUSUM)
    assert button.isEnabled() and not panel.sweep_button.isEnabled(), (
        "CUSUM greys the two Schmitt-only studies, not this one")
    panel.set_runnable(False, "Select a CURRENT channel to run detection.")
    assert not button.isEnabled()
    panel.set_detector(SCHMITT)                  # the detector alone does not open the gate
    assert not button.isEnabled()
    panel.set_runnable(True)
    assert button.isEnabled()
    panel.set_detector(CUSUM)
    assert button.isEnabled()
    # The gate is the Null control button's, in every combination.
    for runnable in (False, True):
        for detector in (SCHMITT, CUSUM):
            panel.set_runnable(runnable, "" if runnable else "no")
            panel.set_detector(detector)
            assert button.isEnabled() == panel.null_button.isEnabled() == runnable


def test_the_button_goes_with_the_other_studies_at_the_essential_level(qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    panel.set_control_level("advanced")
    tabs = panel.mode_tabs
    tabs.setCurrentIndex([tabs.tabText(i) for i in range(tabs.count())].index("Detection"))
    studies = (panel.sweep_button, panel.null_button, panel.recovery_button, panel.suggest_button)
    assert all(b.isVisibleTo(panel) for b in studies)
    panel.set_control_level("essential")
    assert not any(b.isVisibleTo(panel) for b in studies)
    assert "settings suggestion" in panel.advanced_tools_button.toolTip()
    panel.set_control_level("advanced")
    assert all(b.isVisibleTo(panel) for b in studies)
    assert panel.suggest_button.isEnabled(), "the level never touches the gate"


def test_the_click_hands_the_panel_the_form_narrowed_to_the_selected_detector(qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    got: list[dict] = []
    panel.suggestRequested.connect(got.append)
    panel.suggest_button.click()
    assert got == [panel.surrogate_params()]
    assert {"k_in", "k_out", "min_dwell_s", "merge_gap_s"} <= set(got[0])
    assert not {"cusum_k", "cusum_h", "detector"} & set(got[0])
    panel.set_detector(CUSUM)
    panel.suggest_button.click()
    assert got[1] == panel.surrogate_params() and got[1]["detector"] == CUSUM
    assert {"cusum_k", "cusum_h"} <= set(got[1]) and "k_in" not in got[1]


@pytest.mark.parametrize("size", [(1512, 900), (1280, 800)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_the_button_is_whole_in_the_pinned_row_below_the_others(qtbot, size):
    window = rig.build(qtbot, size)
    try:
        area = rig.show_page(window, "Detection")
        det = window._analysis_panel.detection_panel
        page = det._detection_page
        assert area.verticalScrollBar().value() == 0
        rig.assert_whole(det.suggest_button, page)
        before = rig.rectangle(det.suggest_button, window)
        area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())
        rig.settle(window)
        assert rig.rectangle(det.suggest_button, window) == before, "it is pinned, not scrolled"
        box = {n: rig.rectangle(getattr(det, n), page) for n in
               ("detect_button", "sweep_button", "null_button", "recovery_button",
                "suggest_button")}
        assert box["suggest_button"].top() > box["null_button"].bottom()
        assert box["suggest_button"].top() > box["recovery_button"].bottom()
        assert box["null_button"].top() == box["recovery_button"].top()
        # the four that were there did not move
        assert box["detect_button"].top() == box["sweep_button"].top()
        hit = window.childAt(det.suggest_button.mapTo(window, det.suggest_button.rect().center()))
        assert hit is det.suggest_button or det.suggest_button.isAncestorOf(hit)
        # ...and its whole text has room, at the Mac's own font size too
        need = det.suggest_button.fontMetrics().horizontalAdvance(BUTTON)
        assert det.suggest_button.width() >= need + 12
    finally:
        rig.close_window(window)


# ================================================================================================
# 2. the refusals, each with its sentence, before anything starts
# ================================================================================================

def test_refused_with_no_recording_selected(window, fake):
    said = _refusals(window)
    _panel(window)._on_suggest_requested(_form(window).surrogate_params())
    assert said == [NO_SELECTION]
    assert _panel(window)._suggest_dialog is None and len(fake) == 0


def test_refused_with_no_sample_rate(window, tmp_path, fake):
    _open(window, tmp_path, fs=None)
    said = _refusals(window)
    _panel(window)._on_suggest_requested(_form(window).surrogate_params())
    assert len(said) == 1 and said[0].startswith("Sample rate unknown"), said
    assert not _form(window).suggest_button.isEnabled(), "the gate says the same on the button"
    assert _panel(window)._suggest_dialog is None and len(fake) == 0


def test_refused_when_the_reference_mode_is_not_automatic(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    editor = _panel(window).baseline_panel.reference_editor
    editor.mode.setCurrentIndex(editor.mode.findData("constant"))
    editor.current.setText("100")
    assert _panel(window).baseline_panel.reference_mode() == "constant"
    said = _refusals(window)
    _panel(window)._on_suggest_requested(_form(window).surrogate_params())
    assert len(said) == 1 and said[0].startswith(REFERENCE_START), said
    assert said[0].endswith("Return to Automatic explicitly to use them.")
    assert len(fake) == 0 and _panel(window)._suggest_dialog is None


@pytest.mark.parametrize("module_id", [CUSUM, SCHMITT])
def test_refused_with_high_pass_on_at_the_button_and_at_measure(
        window, tmp_path, qtbot, fake, module_id):
    """Both detectors: the false events are counted on the far side of the baseline, and on a
    high-passed trace that is where the far edge of every real event goes (and on auto the
    direction vote itself can come out reversed), so the count would be of events."""
    _open(window, tmp_path)
    _choose(window, qtbot, module_id)
    dialog = _press(window, qtbot)
    _form(window).set_params({"hp_enabled": True})
    qtbot.wait(20)
    said = _refusals(window)
    dialog.measure_button.click()                # the form moved after the window opened
    qtbot.wait(20)
    assert said == [HIGHPASS]
    assert dialog.notice() == HIGHPASS and dialog.state() == IDLE
    assert _panel(window)._pending is None and len(fake) == 0
    said.clear()
    _form(window).suggest_button.click()         # and the button itself says no
    assert said == [HIGHPASS]
    # High-pass off again: the same window measures
    _form(window).set_params({"hp_enabled": False})
    qtbot.wait(20)
    said.clear()
    _measure(window, qtbot, dialog)
    assert said == [] and len(fake) == 1 and dialog.state() == RESULT
    assert fake.request.module_id == module_id


def test_refused_for_a_detector_that_is_neither_schmitt_nor_cusum(window, tmp_path, fake):
    _open(window, tmp_path)
    said = _refusals(window)
    _panel(window)._on_suggest_requested({**_form(window).surrogate_params(),
                                          "detector": "detect.keras"})
    assert said == [DETECTORS_ONLY]
    assert len(fake) == 0 and _panel(window)._suggest_dialog is None


def test_refused_when_the_shortest_event_is_not_below_the_maximum_dwell(
        window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    _form(window).max_dwell_s.setValue(0.002)         # 2 ms
    dialog = _press(window, qtbot)
    dialog.shortest_spin.setValue(0.005)               # 5 ms: above the maximum
    said = _refusals(window)
    dialog.measure_button.click()
    qtbot.wait(20)
    assert len(said) == 1 and said[0].startswith("Suggest settings refused — maximum dwell"), said
    assert dialog.notice() == said[0] and len(fake) == 0 and _panel(window)._pending is None


def test_refused_by_the_run_gate_while_a_batch_holds_it(make_window, tmp_path, qtbot, fake):
    window = make_window()
    for i in range(2):
        _open(window, tmp_path, f"r{i}.dat", arr=_trace(i))
    dialog = _press(window, qtbot)
    window._batch_detect()                              # a batch pass holds the analysis domain
    assert window._batch_controller.is_busy()
    dialog.measure_button.click()
    qtbot.wait(20)
    assert _panel(window)._pending is None and len(fake) == 0
    assert dialog.state() == IDLE and dialog.measure_button.isEnabled()
    text = dialog.notice()
    assert "batch detection" in text.lower() and "settings suggestion" in text.lower(), text
    assert "nothing was started" in text.lower() and "cancel" in text.lower()
    assert window.statusBar().currentMessage() == text, "the status bar says it too"
    # (whether the batch is still running by now depends on the machine: not asserted)
    deadline = time.monotonic() + 60
    while window._batch_controller.is_busy() and time.monotonic() < deadline:
        qtbot.wait(20)


def test_the_gate_names_a_settings_suggestion_when_it_is_the_one_in_the_way():
    from nanoscope.gui import worker_thread as wt

    assert wt.describe_job("suggest_settings") == "A settings suggestion"


# ================================================================================================
# 3. the dialog: inputs, the job, the answer
# ================================================================================================

def test_the_dialog_opens_prefilled_from_the_form_and_follows_it_until_edited(
        window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    form = _form(window)
    form.min_dwell_s.setValue(3e-5)
    dialog = _press(window, qtbot)
    assert dialog.windowTitle() == "Suggest settings — Schmitt"
    assert dialog.for_label.text() == "Recording: pore_a.dat · current"
    assert dialog.false_events_spin.value() == 1.0
    assert dialog.false_events_spin.minimum() == 0.01 and dialog.false_events_spin.maximum() == 600.0
    assert dialog.false_events_spin.suffix() == " per minute"
    assert dialog.shortest_spin.value() == pytest.approx(3e-5)
    assert isinstance(dialog.shortest_spin, type(form.min_dwell_s))      # seconds stored, ms shown
    assert dialog.shortest_spin.text() == "0.0300 ms"
    assert dialog.state() == IDLE and not dialog.use_button.isEnabled()
    assert not dialog.copy_button.isEnabled() and dialog.measure_button.isEnabled()
    assert dialog.measure_button.text() == "Measure" and dialog.use_button.text() == "Use these values"
    assert dialog.copy_button.text() == "Copy summary" and dialog.close_button.text() == "Close"
    assert not dialog.isModal()
    # it follows the form (a new detector moves Min dwell) until the user types in it
    form.min_dwell_s.setValue(5e-5)
    qtbot.wait(20)
    assert dialog.shortest_spin.value() == pytest.approx(5e-5)
    _choose(window, qtbot, CUSUM)
    assert dialog.windowTitle() == "Suggest settings — CUSUM"
    assert dialog.shortest_spin.value() == pytest.approx(form.min_dwell_s.value())
    dialog.shortest_spin.setValue(4e-4)               # the user's own
    form.min_dwell_s.setValue(2e-3)
    qtbot.wait(20)
    assert dialog.shortest_spin.value() == pytest.approx(4e-4), "an edit of the user's is kept"
    assert dialog.shortest_changed()


def test_pressing_the_button_again_raises_the_open_window_and_starts_nothing(
        window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    dialog = _press(window, qtbot)
    dialog.false_events_spin.setValue(0.25)
    again = _press(window, qtbot)
    assert again is dialog and dialog.false_events_spin.value() == 0.25
    assert len(fake) == 0 and _panel(window)._pending is None


def test_measure_runs_one_job_through_the_controller_with_progress(
        window, tmp_path, qtbot, fake, monkeypatch):
    _open(window, tmp_path)
    panel = _panel(window)
    seen: list[tuple] = []
    real = panel._controller.run_callable
    monkeypatch.setattr(panel._controller, "run_callable",
                        lambda fn, label="callable", **kw: seen.append((label, kw)) or real(
                            fn, label=label, **kw))
    ticks: list[tuple[float, str]] = []
    window._analysis_controller.progressed.connect(lambda f, m: ticks.append((f, m)))
    started: list[str] = []
    window._analysis_controller.started.connect(started.append)
    dialog = _press(window, qtbot)
    dialog.false_events_spin.setValue(0.5)
    _measure(window, qtbot, dialog)
    assert seen == [("suggest_settings", {"wants_progress": True})]
    assert started == ["suggest_settings"]
    assert [m for _f, m in ticks] == ["fake: start", "fake: planted events", "fake: done"]
    fractions = [f for f, _m in ticks]
    assert fractions == sorted(fractions) and 0.0 <= fractions[0] and fractions[-1] == 1.0
    assert panel._pending is None and panel._pending_sel is None
    assert dialog.state() == RESULT and dialog.status_label.text() == ""
    assert not window._analysis_controller.is_busy()


def test_while_it_measures_the_dialog_says_so_and_a_second_press_is_refused(
        window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    panel = _panel(window)
    fake.hold = threading.Event()
    dialog = _press(window, qtbot)
    dialog.measure_button.click()
    # the worker's first progress message crosses threads: wait for it, do not assume a delay
    qtbot.waitUntil(lambda: dialog.state() == MEASURING
                    and "fake: start" in window._progress.format(), timeout=10_000)
    assert dialog.state() == MEASURING and dialog.status_label.text() == "Measuring…"
    assert not dialog.measure_button.isEnabled()
    assert not dialog.false_events_spin.isEnabled() and not dialog.shortest_spin.isEnabled()
    assert not dialog.use_button.isEnabled() and not dialog.copy_button.isEnabled()
    assert panel._pending == "suggest" and window._analysis_controller.is_busy()
    assert window._progress.isVisibleTo(window.statusBar()), "the ordinary job feedback is up"
    assert "fake: start" in window._progress.format()
    said = _refusals(window)
    panel._on_suggest_measure(1.0, 2e-5, False)       # another door to the same Measure
    assert said == [AnalysisPanel._SUGGEST_BUSY]
    assert len(fake) == 1, "one job, not two"
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        fake.hold.set()
    qtbot.wait(40)
    assert dialog.state() == RESULT and dialog.measure_button.isEnabled()


def test_the_request_is_what_a_detect_run_hands_its_detector(window, tmp_path, qtbot, fake):
    """Schmitt: a recording built as the studies build theirs, the form's thresholds INCLUDING
    ``k_in`` (the sweep's helper drops it), the low-pass in the kwargs and not in the data, the
    Baseline panel's windows as one config, ``None`` for what is off. On Auto the recording
    carries NO direction: the analysis has the detector measure it (`derive_polarity`, the
    Schmitt studies' vote, answers "up" on a drifting recording whichever way its events run)."""
    _open(window, tmp_path)
    form = _form(window)
    form.set_params({"notch_enabled": True, "filter_cutoff_hz": 5000.0})
    form.k_in.setValue(6.0)
    form.k_out.setValue(2.5)
    dialog = _press(window, qtbot)
    dialog.false_events_spin.setValue(0.5)
    _measure(window, qtbot, dialog)
    rec, request = fake.rec, fake.request
    # the recording: conditioned by the chain, the low-pass NOT applied, polarity known
    raw = _panel(window)._session.calibrated(*_panel(window)._sel).data
    expected = preprocess_for_detection(np.ascontiguousarray(raw, dtype=np.float32), FS,
                                        form.params())
    assert np.array_equal(rec.data, np.asarray(expected, dtype=np.float32))
    assert not np.array_equal(rec.data, np.asarray(raw, dtype=np.float32)), "the notch ran"
    assert rec.polarity is None and rec.sample_rate_hz == FS
    assert rec.name == "pore_a.dat" and rec.units == "pA" and rec.n == N
    # the request
    assert request.module_id == SCHMITT
    assert request.target_false_per_min == 0.5
    assert request.shortest_dwell_s == pytest.approx(2e-5)
    kw = request.detect_kwargs
    assert kw["k_in"] == 6.0 and kw["k_out"] == 2.5
    assert kw["noise_policy"] == "auto" and kw["noise_window_s"] == pytest.approx(0.25)
    assert kw["min_dwell_s"] == pytest.approx(2e-5)
    assert kw["max_dwell_s"] is None and kw["merge_gap_s"] is None        # off, as a run passes it
    assert kw["filter_cutoff_hz"] == 5000.0 and "filter_order" in kw and "filter_kind" in kw
    assert kw["baseline_config"] is not None
    assert not ({"polarity", "detector", "cusum_k", "cusum_h"} & set(kw))
    assert not (set(DETREND_PARAM_KEYS) | set(FILTER_PARAM_KEYS)) & set(kw), (
        "the conditioning keys are applied to the data, not handed to the detector")
    assert not (DETECTOR_PRIVATE_KEYS[CUSUM] & set(kw))


@pytest.mark.parametrize("module_id", [SCHMITT, CUSUM])
def test_the_requests_kwargs_run_the_detector_they_are_for_as_a_detect_run_does(
        window, tmp_path, qtbot, fake, module_id):
    """The analysis calls the detector function with ``rec`` and these kwargs. Handed to it the
    way ``truth._detect`` does, they must run, and find exactly the events a Detect run of the
    same form finds: that is what "what a Detect run hands the detector" means."""
    from nanoscope.analysis.context import SimpleAnalysisContext
    from nanoscope.analysis.detect import detect_events
    from nanoscope.analysis.detect_cusum import detect_events_cusum
    from nanoscope.analysis.modules import DetectCusum, DetectSchmitt

    _open(window, tmp_path)
    form = _form(window)
    form.set_params({"notch_enabled": True, "filter_cutoff_hz": 8000.0, "merge_gap_s": 3e-4})
    _choose(window, qtbot, module_id)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    rec, request = fake.rec, fake.request
    detector = detect_events if module_id == SCHMITT else detect_events_cusum
    frame, _prov = detector(rec.data, rec.sample_rate_hz, polarity=rec.polarity,
                            recording=rec.name, **request.detect_kwargs)
    panel = _panel(window)
    module = DetectSchmitt() if module_id == SCHMITT else DetectCusum()
    ctx = SimpleAnalysisContext(panel._session.calibrated(*panel._sel),
                                panel._session.document(panel._sel[0]).meta,
                                panel._form_params())
    expected = module.run(ctx).payload.df
    assert len(frame) == len(expected) >= 20, (len(frame), len(expected))
    assert (frame["start_idx"].to_numpy() == expected["start_idx"].to_numpy()).all()


def test_on_auto_the_direction_is_left_to_the_analysis_and_an_override_is_used_as_given(
        window, tmp_path, qtbot, fake):
    """CUSUM on Auto, like Schmitt: the recording is handed over with no direction and the
    analysis has the detector measure it on the real trace and holds it (the window makes no
    measuring pass of its own); an override is used as given."""
    _open(window, tmp_path)
    _choose(window, qtbot, CUSUM)
    ticks: list[tuple[float, str]] = []
    window._analysis_controller.progressed.connect(lambda f, m: ticks.append((f, m)))
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    assert fake.rec.polarity is None, "Auto: the analysis measures it with the detector"
    request = fake.request
    assert request.module_id == CUSUM
    kw = request.detect_kwargs
    assert kw["cusum_k"] == 0.75 and kw["cusum_h"] == 28.0
    assert kw["min_dwell_s"] == pytest.approx(1e-3)
    assert kw["merge_gap_s"] == pytest.approx(5e-4), "the CUSUM default the form carries"
    assert request.shortest_dwell_s == pytest.approx(1e-3)
    assert not ({"k_in", "k_out", "noise_policy", "noise_window_s", "polarity"} & set(kw))
    assert "baseline_config" in kw
    fractions = [f for f, _m in ticks]
    assert fractions == sorted(fractions) and ticks[0][1] == "fake: start"
    assert 0.0 <= fractions[0] and fractions[-1] == 1.0
    # an override: used as the user set it
    _form(window).set_polarity(1)
    qtbot.wait(20)
    _measure(window, qtbot, dialog)
    assert fake.rec.polarity == 1


def test_the_seed_follows_what_is_measured(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    first = fake.request.seed
    _measure(window, qtbot, dialog)
    assert fake.request.seed == first, "pressing Measure again on the same things: the same seed"
    dialog.false_events_spin.setValue(2.0)
    _measure(window, qtbot, dialog)
    assert fake.request.seed != first
    _form(window).k_in.setValue(6.5)
    dialog.false_events_spin.setValue(1.0)
    qtbot.wait(20)
    _measure(window, qtbot, dialog)
    assert fake.request.seed != first


def test_the_answer_shows_the_headline_the_tables_and_the_notes(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    s = dialog.suggestion()
    assert isinstance(s, SettingsSuggestion) and dialog.state() == RESULT
    # one headline sentence: what is suggested, on how many minutes, and against what
    head = dialog.headline_label.text()
    assert head.startswith("Suggested for this recording: Start 4.5 sigma, End 1.8 sigma, "
                           "Merge gap 0.2 ms. Measured on 4.0 min of this recording's own noise: "
                           "0 false events (under 0.75 per minute at 95 %), against 7.8 per minute with the "
                           "settings now in the form.")
    assert "!" not in head
    # the three tables carry the numbers of the object
    assert dialog.setting_table.rows() == [
        ["Setting", "Now", "Suggested", ""],
        ["Start (k_in)", "5 sigma", "4.5 sigma", "changed"],
        ["End (k_out)", "2 sigma", "1.8 sigma", "changed"],
        ["Merge gap", "off", "0.2 ms", "changed"]]
    rows = dialog.false_table.rows()
    assert rows[0] == ["", "False events", "Noise measured", "Per minute", "Upper bound (95 %)"]
    assert rows[1][:3] == ["Now", "31", "4.0 min"] and rows[2][:3] == ["Suggested", "0", "4.0 min"]
    assert rows[1][3] == "7.8" and rows[1][4] == "under 10" and rows[2][3] == "0"
    assert rows[2][4] == "under 0.75"
    recall = dialog.recall_table.rows()
    dwells = sorted(set(s.recall_current["dwell_s"]))
    sigmas = sorted(set(s.recall_current["depth_sigma"]))
    assert recall[0] == ["Depth"] + [f"{d * 1e3:.3g} ms" for d in dwells]
    assert len(recall) == 1 + len(sigmas)
    for r, sigma in enumerate(sigmas, 1):
        depth = float(s.recall_current[s.recall_current.depth_sigma == sigma].depth.iloc[0])
        assert recall[r][0] == f"{sigma:g} sigma ({depth:.3g} pA)", "sigma AND the channel's units"
        for c, dwell in enumerate(dwells, 1):
            def pct(frame):
                hit = frame[(frame.depth_sigma == sigma) & (frame.dwell_s == dwell)]
                return int(100 * hit.n_found.iloc[0] / hit.n_planted.iloc[0] + 0.5)
            assert recall[r][c] == f"{pct(s.recall_current)} → {pct(s.recall_suggested)} %"
    assert dialog.split_label.text() == (
        "Events of 5 ms or longer split into pieces: now 40 %, suggested 8 %.")
    # the notes: one bullet each, whole sentences, in order
    assert [label.text() for label in dialog.note_labels] == ["•  " + n for n in s.notes]
    assert all(n.endswith(".") for n in s.notes)
    assert dialog.use_button.isEnabled() and dialog.copy_button.isEnabled()
    assert dialog.notice() == "" and not dialog.notice_label.isVisibleTo(dialog)


@pytest.mark.parametrize("chain, said", [
    ({"detrend_enabled": True, "detrend_method": "savgol"}, True),
    ({"detrend_enabled": True, "detrend_method": "block_median"}, False),
    ({"detrend_enabled": False, "detrend_method": "savgol"}, False),
], ids=["savgol baseline on", "another method on", "savgol chosen but off"])
def test_a_savitzky_golay_baseline_is_said_among_the_notes(
        window, tmp_path, qtbot, fake, chain, said):
    """The analysis is handed the conditioned trace and cannot know the chain; the window
    can. A Savitzky-Golay baseline leaves the trace on the far side of the baseline beside
    a deep, long event for as long as its window, which is counted as false events: the
    suggestion can be stricter than needed, and the result says so (it is not refused)."""
    assert AnalysisPanel._SUGGEST_SAVGOL_DETREND_NOTE == SAVGOL_NOTE
    _open(window, tmp_path)
    assert _form(window).set_params(chain) is None
    qtbot.wait(20)
    assert {k: _form(window).params()[k] for k in chain} == chain
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    assert dialog.state() == RESULT, dialog.notice()
    notes = dialog.suggestion().notes
    assert (SAVGOL_NOTE in notes) == said
    if said:
        assert notes[-1] == SAVGOL_NOTE and notes.count(SAVGOL_NOTE) == 1, (
            "after the analysis's own notes, once")
        assert dialog.note_labels[-1].text() == "•  " + SAVGOL_NOTE
        QtWidgets.QApplication.clipboard().setText("before")
        dialog.copy_button.click()
        assert SAVGOL_NOTE in QtWidgets.QApplication.clipboard().text(), (
            "the copied summary carries it too")


def test_a_cusum_answer_shows_cusum_rows_and_writes_min_dwell(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    _choose(window, qtbot, CUSUM)
    dialog = _press(window, qtbot)
    dialog.shortest_spin.setValue(2e-5)
    _measure(window, qtbot, dialog)
    assert dialog.windowTitle() == "Suggest settings — CUSUM"
    assert dialog.setting_table.rows() == [
        ["Setting", "Now", "Suggested", ""],
        ["Drift (k)", "0.75 sigma", "1 sigma", "changed"],
        ["Threshold (h)", "28 sigma·samples", "20 sigma·samples", "changed"],
        ["Min dwell", "1 ms", "0.02 ms", "changed"]]
    assert dialog.headline_label.text().startswith(
        "Suggested for this recording: Drift 1 sigma, Threshold 20 sigma·samples, "
        "Min dwell 0.02 ms.")
    assert fake.request.shortest_dwell_s == pytest.approx(2e-5)
    assert dialog.values() == {"cusum_k": 1.0, "cusum_h": 20.0, "min_dwell_s": pytest.approx(2e-5)}


# ================================================================================================
# 4. cancel, replace, fail, close: the dialog stays usable and nothing is half-done
# ================================================================================================

def test_cancel_leaves_the_dialog_usable(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    panel = _panel(window)
    fake.hold = threading.Event()
    dialog = _press(window, qtbot)
    dialog.measure_button.click()
    qtbot.wait(80)
    assert dialog.state() == MEASURING and window._cancel_btn.isVisibleTo(window.statusBar())
    window._cancel_btn.click()                           # the status bar's own Cancel
    qtbot.wait(100)
    assert dialog.state() == IDLE and dialog.notice() == STOPPED
    assert dialog.status_label.text() == "" and dialog.measure_button.isEnabled()
    assert dialog.false_events_spin.isEnabled() and not dialog.use_button.isEnabled()
    assert panel._pending is None and panel._suggest_job is None
    assert not window._analysis_controller.is_busy()
    # ...and it measures again
    fake.hold = None
    _measure(window, qtbot, dialog)
    assert dialog.state() == RESULT and dialog.notice() == ""


def test_another_analysis_taking_over_releases_the_dialog(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    fake.hold = threading.Event()
    dialog = _press(window, qtbot)
    dialog.measure_button.click()
    qtbot.wait(80)
    assert dialog.state() == MEASURING
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=120_000):
        _form(window).null_button.click()               # the controller replaces its own job
    qtbot.wait(40)
    assert dialog.state() == IDLE and dialog.notice() == STOPPED
    assert dialog.measure_button.isEnabled() and _panel(window)._pending is None


def test_a_failed_measurement_says_so_in_the_window_and_leaves_it_usable(
        window, tmp_path, qtbot, fake, modals):
    _open(window, tmp_path)
    fake.fail = ValueError("only 12 event-free samples remain after excising detections; "
                           "too few to build a noise-only bench.")
    dialog = _press(window, qtbot)
    with qtbot.waitSignal(window._analysis_controller.failed, timeout=60_000):
        dialog.measure_button.click()
    qtbot.wait(40)
    assert dialog.state() == IDLE and dialog.measure_button.isEnabled()
    assert dialog.notice() == ("Measuring failed: only 12 event-free samples remain after "
                               "excising detections; too few to build a noise-only bench. "
                               "Nothing was changed.")
    assert modals and "only 12 event-free samples" in modals[0], "the ordinary failure box"
    assert _panel(window)._pending is None and not dialog.use_button.isEnabled()


def test_closing_the_recording_closes_the_dialog(window, tmp_path, qtbot, fake):
    doc_id, _ch = _open(window, tmp_path)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    assert dialog.state() == RESULT
    window._session.close_document(doc_id)
    qtbot.wait(40)
    assert not dialog.isVisible() and dialog.state() == IDLE
    assert dialog.suggestion() is None and not dialog.use_button.isEnabled()
    assert _panel(window)._suggest_measured_for is None


def test_an_answer_for_a_recording_closed_meanwhile_lands_on_nothing(
        window, tmp_path, qtbot, fake):
    doc_id, _ch = _open(window, tmp_path)
    fake.hold = threading.Event()
    dialog = _press(window, qtbot)
    dialog.measure_button.click()
    qtbot.wait(60)
    window._session.close_document(doc_id)
    qtbot.wait(40)
    assert not dialog.isVisible()
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        fake.hold.set()
    qtbot.wait(40)
    assert dialog.state() == IDLE and dialog.suggestion() is None
    assert _panel(window)._pending is None and _panel(window)._suggest_job is None


def test_an_answer_that_lands_while_the_window_is_closed_is_waiting_when_it_reopens(
        window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    fake.hold = threading.Event()
    dialog = _press(window, qtbot)
    dialog.measure_button.click()
    qtbot.wait(60)
    dialog.close_button.click()                     # closed while it measures
    assert not dialog.isVisible()
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        fake.hold.set()
    qtbot.wait(40)
    assert dialog.state() == RESULT and not dialog.isVisible()
    assert "Suggest settings has finished" in window.statusBar().currentMessage()
    again = _press(window, qtbot)
    assert again is dialog and dialog.state() == RESULT and dialog.use_button.isEnabled()


def test_the_window_keeps_naming_the_recording_a_result_is_about(window, tmp_path, qtbot, fake):
    doc_a, _ = _open(window, tmp_path)
    doc_b, _ = _open(window, tmp_path, "pore_b.dat", arr=_trace(7))
    window._on_selection(doc_a, 0)
    qtbot.wait(30)
    dialog = _press(window, qtbot)
    assert dialog.for_label.text() == "Recording: pore_a.dat · current"
    _measure(window, qtbot, dialog)
    window._on_selection(doc_b, 0)
    qtbot.wait(40)
    assert dialog.is_out_of_date()
    assert dialog.for_label.text() == "Recording: pore_a.dat · current", "the result is about A"
    again = _press(window, qtbot)                         # the button, now for B
    assert again is dialog and dialog.is_out_of_date()
    assert dialog.for_label.text() == "Recording: pore_a.dat · current"
    _measure(window, qtbot, dialog)                       # ...and Measure measures B
    assert fake.rec.name == "pore_b.dat" and not dialog.is_out_of_date()
    assert dialog.for_label.text() == "Recording: pore_b.dat · current"


def test_a_window_closed_after_reading_its_answer_opens_clean(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    dialog = _press(window, qtbot)
    dialog.false_events_spin.setValue(0.2)
    _measure(window, qtbot, dialog)
    dialog.close_button.click()
    again = _press(window, qtbot)
    assert again is dialog and dialog.state() == IDLE and dialog.suggestion() is None
    assert dialog.false_events_spin.value() == 0.2, "the limit the user last chose stays"


# ================================================================================================
# 5. Use these values
# ================================================================================================

def _stored(window: MainWindow):
    panel = _panel(window)
    return window._session.results.get(*panel._sel, SCHMITT)


def test_use_writes_every_changed_schmitt_key_in_the_right_unit(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    form = _form(window)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    assert dialog.values() == {"k_in": 4.5, "k_out": 1.8, "merge_gap_s": 0.0002}, (
        "the analysis's keys, times in seconds")
    _use(dialog, qtbot)
    assert form.k_in.value() == 4.5 and form.k_out.value() == 1.8
    assert form.merge_gap_ms.value() == pytest.approx(0.2), "a MILLISECONDS box"
    assert form.merge_gap_ms.text() == "0.2000 ms  (0 = off)"
    params = form.params()
    assert params["merge_gap_s"] == pytest.approx(2e-4), "the key stays seconds"
    assert params["min_dwell_s"] == pytest.approx(2e-5), "Min dwell was not touched"
    assert dialog.is_taken() and not dialog.use_button.isEnabled()
    assert dialog.notice() == dialog_mod.TAKEN_TEXT
    assert "Nothing was detected" in window.statusBar().currentMessage()


def test_use_writes_cusum_k_h_and_min_dwell_in_the_right_unit(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    _choose(window, qtbot, CUSUM)
    form = _form(window)
    dialog = _press(window, qtbot)
    dialog.shortest_spin.setValue(2e-5)             # 0.02 ms: shorter than CUSUM's 1 ms default
    _measure(window, qtbot, dialog)
    _use(dialog, qtbot)
    assert form.cusum_k.value() == 1.0 and form.cusum_h.value() == 20.0
    assert form.min_dwell_s.value() == pytest.approx(2e-5), "a SECONDS box"
    assert form.min_dwell_s.text() == "0.0200 ms"
    assert form.params()["min_dwell_s"] == pytest.approx(2e-5)
    assert form.merge_gap_ms.value() == pytest.approx(0.5), "the merge gap is the form's own"
    assert form.k_in.value() == 5.0, "the other detector's page is untouched"


def test_the_shortest_event_goes_to_min_dwell_only_when_the_user_changed_it(
        window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    form = _form(window)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    assert "min_dwell_s" not in dialog.values()
    assert fake.request.detect_kwargs["min_dwell_s"] == pytest.approx(2e-5)
    # now the user asks for 0.05 ms: it is measured with, shown, and written
    dialog.shortest_spin.setValue(5e-5)
    assert dialog.shortest_changed()
    _measure(window, qtbot, dialog)
    assert fake.request.shortest_dwell_s == pytest.approx(5e-5)
    assert fake.request.detect_kwargs["min_dwell_s"] == pytest.approx(2e-5), (
        "the kwargs keep the form's Min dwell: Now is the form, and the analysis measures the "
        "candidates with the shortest event and reports Min dwell among the settings")
    assert dialog.values()["min_dwell_s"] == pytest.approx(5e-5)
    assert dialog.setting_table.rows()[-1] == ["Min dwell", "0.02 ms", "0.05 ms", "changed"]
    assert "Min dwell 0.05 ms" in dialog.headline_label.text()
    _use(dialog, qtbot)
    assert form.min_dwell_s.value() == pytest.approx(5e-5) and form.k_in.value() == 4.5


def test_use_runs_nothing_and_changes_no_stored_result(window, tmp_path, qtbot, fake, monkeypatch):
    _open(window, tmp_path)
    _detect(window, qtbot)
    panel, form = _panel(window), _form(window)
    table = _stored(window)
    frame = table.payload.df.copy()
    assert table is not None and len(frame) >= 20
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    runs: list = []
    monkeypatch.setattr(panel, "_run_detection", lambda *a, **k: runs.append(a) or False)
    monkeypatch.setattr(panel._controller, "start", lambda *a, **k: runs.append(a) or False)
    monkeypatch.setattr(panel._controller, "run_callable", lambda *a, **k: runs.append(a) or False)
    # Every signal the session has: a figure goes stale on a session notice, a table changes by
    # a result, a recalibration or a re-declared rate -- none of which a form edit is.
    changes: list = []
    session = window._session
    names = [n for n in dir(type(session)) if isinstance(getattr(type(session), n, None),
                                                         QtCore.Signal)]
    assert {"resultsChanged", "calibrationChanged", "sampleRateChanged", "documentOpened",
            "documentClosed", "layersChanged"} <= set(names)
    for name in names:
        getattr(session, name).connect(lambda *a, name=name: changes.append(name))
    _use(dialog, qtbot)
    assert runs == [] and changes == []
    assert panel._pending is None and not window._analysis_controller.is_busy()
    assert _stored(window) is table and panel.current_detection() is table
    pd.testing.assert_frame_equal(table.payload.df, frame)
    assert window._figure_workspace is None, "no figure surface was touched"
    assert form.k_in.value() == 4.5


def test_use_marks_the_form_as_edited_and_detect_shows_its_dot(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    _detect(window, qtbot)
    form = _form(window)
    window._analysis_panel.refresh_chain_status()
    assert form.detect_button.text() == "Detect"
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    assert form.detect_button.text() == "Detect", "measuring alone changes nothing"
    _use(dialog, qtbot)
    _panel(window).refresh_chain_status()
    assert form.detect_button.text() == DOT
    assert _panel(window)._form_dirty and window._dirty, "the form and the project are edited"
    assert _panel(window)._table.notice_text(), "the table's own chip says its settings changed"


def test_use_is_one_named_undo_step_and_undo_takes_all_of_it_back(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    _detect(window, qtbot)
    form = _form(window)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    scope = window._form_scope()
    history = window._settings_history
    before = len(history._undo.get(scope, []))
    start = {k: form.params()[k] for k in ("k_in", "k_out", "merge_gap_s")}
    _use(dialog, qtbot)
    steps = history._undo.get(scope, [])
    assert len(steps) == before + 1, "three keys, one step"
    assert steps[-1].label == STEP_LABEL
    assert window._act_undo.text() == f"Undo {STEP_LABEL}"
    window._act_undo.trigger()
    qtbot.wait(60)
    assert {k: form.params()[k] for k in start} == start, "all three keys came back at once"
    window._act_redo.trigger()
    qtbot.wait(60)
    assert (form.k_in.value(), form.k_out.value()) == (4.5, 1.8)
    assert form.merge_gap_ms.value() == pytest.approx(0.2)


def test_use_before_any_detection_is_also_one_named_undo_step(window, tmp_path, qtbot, fake):
    """The usual first use: a recording nobody has detected on yet. Still one named step, and
    Undo takes every value back at once."""
    _open(window, tmp_path)
    form = _form(window)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    scope = window._form_scope()
    history = window._settings_history
    before = len(history._undo.get(scope, []))
    start = {k: form.params()[k] for k in ("k_in", "k_out", "merge_gap_s")}
    _use(dialog, qtbot)
    steps = history._undo.get(scope, [])
    assert len(steps) == before + 1, "three keys, one step"
    assert steps[-1].label == STEP_LABEL
    assert window._act_undo.text() == f"Undo {STEP_LABEL}"
    window._act_undo.trigger()
    qtbot.wait(60)
    assert {k: form.params()[k] for k in start} == start, "all three keys came back at once"


def test_use_sets_what_a_typed_edit_sets_and_nothing_more(make_window, tmp_path, qtbot, fake):
    """The same three values typed into the boxes, in a twin window: every flag, step and mark
    the form, the project and the table carry comes out the same."""
    def watched(window):
        _open(window, tmp_path, f"twin_{id(window)}.dat")
        _detect(window, qtbot)
        window._analysis_panel.refresh_chain_status()
        return window

    def state(window):
        panel, form = _panel(window), _form(window)
        panel.refresh_chain_status()
        window._checkpoint_form()           # a pending typed edit becomes its step now
        scope = window._form_scope()
        return {
            "params": {k: form.params()[k] for k in ("k_in", "k_out", "merge_gap_s",
                                                      "min_dwell_s", "max_dwell_s")},
            "detect": form.detect_button.text(),
            "chip": bool(panel._table.notice_text()),
            "form_dirty": panel._form_dirty,
            "project_dirty": window._dirty,
            "steps": len(window._settings_history._undo.get(scope, [])),
            "table_rows": len(panel.current_detection().payload.df),
            "run_pending": form.run_pending(),
        }

    typed = watched(make_window())
    form = _form(typed)
    form.k_in.setValue(4.5)
    form.k_out.setValue(1.8)
    form.merge_gap_ms.setValue(0.2)
    twin = state(typed)

    used = watched(make_window())
    dialog = _press(used, qtbot)
    _measure(used, qtbot, dialog)
    _use(dialog, qtbot)
    assert state(used) == twin


def test_the_detector_default_switching_does_not_write_over_what_use_wrote(
        window, tmp_path, qtbot, fake):
    """Min dwell and merge gap re-seed to the new detector's defaults when the COMBO moves and
    the box still holds the other's default. Use these values never moves the combo, so the
    values it writes -- here exactly the other detector's defaults -- stay."""
    _open(window, tmp_path)
    form = _form(window)
    _choose(window, qtbot, CUSUM)
    assert form.min_dwell_s.value() == pytest.approx(1e-3)            # CUSUM's own defaults
    assert form.merge_gap_ms.value() == pytest.approx(0.5)
    reseeded: list = []
    _panel(window).formReseeded.connect(reseeded.append)
    # Schmitt's defaults are 0.02 ms and merge off: write exactly those
    written = form.apply_suggested_settings({"min_dwell_s": 2e-5, "merge_gap_s": 0.0})
    qtbot.wait(40)
    assert written == ["min_dwell_s", "merge_gap_s"]
    assert form.min_dwell_s.value() == pytest.approx(2e-5) and form.merge_gap_ms.value() == 0.0
    assert reseeded == [], "no re-seed ran"
    assert form.detector_choice() == CUSUM
    # and through the dialog, with the real combo untouched, the same
    dialog = _press(window, qtbot)
    dialog.shortest_spin.setValue(2e-5)
    _measure(window, qtbot, dialog)
    _use(dialog, qtbot)
    assert form.min_dwell_s.value() == pytest.approx(2e-5)
    assert form.cusum_k.value() == 1.0 and reseeded == []


def test_use_keeps_k_out_under_k_in_as_a_typed_edit_does(qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    panel.k_in.setValue(6.0)
    panel.k_out.setValue(5.5)
    panel.apply_suggested_settings({"k_in": 4.0, "k_out": 1.6})      # lower k_in than k_out was
    assert (panel.k_in.value(), panel.k_out.value()) == (4.0, 1.6)
    panel.apply_suggested_settings({"k_out": 3.2, "k_in": 8.0})      # k_in raised past the old k_out
    assert (panel.k_in.value(), panel.k_out.value()) == (8.0, 3.2), (
        "k_in is written first, or the form's ceiling on k_out would have cut it")
    panel.apply_suggested_settings({"k_in": 3.0, "k_out": 2.0})
    panel.apply_suggested_settings({"k_in": 6.0, "k_out": 4.5})      # k_out above the OLD k_in
    assert (panel.k_in.value(), panel.k_out.value()) == (6.0, 4.5)
    panel.apply_suggested_settings({"k_in": 3.0, "k_out": 3.0})      # not below: the form clamps
    assert panel.k_in.value() == 3.0 and panel.k_out.value() < panel.k_in.value()
    typed = DetectionPanel()
    qtbot.addWidget(typed)
    typed.k_in.setValue(3.0)
    typed.k_out.setValue(3.0)
    assert typed.k_out.value() == panel.k_out.value(), "exactly what typing the same does"


def test_the_panel_refuses_what_it_cannot_write_and_writes_nothing(qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    before = panel.params()
    heard: list = []
    panel.paramsChanged.connect(heard.append)
    applied: list = []
    panel.suggestionApplied.connect(applied.append)
    for values, why in (
            ({"k_in": 4.0, "bogus": 1.0}, "bogus"),                  # a key it does not know
            ({"k_in": 4.0, "cusum_k": 1.0}, "cusum_k"),              # the other detector's key
            ({"k_in": float("nan")}, "finite"),
            ({"k_in": "four"}, "not a number"),
            ({"k_in": 4.0, "merge_gap_s": 5.0}, "range"),            # 5 s = 5000 ms > 1000 ms
            ({"k_in": 400.0}, "range")):
        with pytest.raises(ValueError) as caught:
            panel.apply_suggested_settings(values)
        assert why in str(caught.value), (values, str(caught.value))
        assert panel.params() == before and heard == [] and applied == []
    panel.set_detector(CUSUM)
    with pytest.raises(ValueError, match="k_in"):
        panel.apply_suggested_settings({"k_in": 4.0})
    assert panel.apply_suggested_settings({}) == [] and applied == []


def test_use_announces_the_keys_once_after_the_last_write(qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    seen: list = []
    order: list[str] = []
    panel.paramsChanged.connect(lambda p: order.append("params"))
    panel.suggestionApplied.connect(lambda keys: (order.append("applied"), seen.append(keys)))
    written = panel.apply_suggested_settings(
        {"merge_gap_s": 0.0002, "k_out": 1.8, "k_in": 4.5})
    assert written == ["k_in", "k_out", "merge_gap_s"] and seen == [written]
    assert order[-1] == "applied" and order.count("applied") == 1 and order.count("params") >= 3


def test_a_refused_write_is_said_and_the_result_stays(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    said = _refusals(window)
    dialog.useRequested.emit({"k_in": 4.5, "cusum_k": 1.0})     # a key of the other detector
    qtbot.wait(20)
    assert len(said) == 1 and said[0].startswith("Nothing was changed: cusum_k")
    assert dialog.notice() == said[0] and dialog.state() == RESULT and not dialog.is_taken()
    assert _form(window).k_in.value() == 5.0


# ================================================================================================
# 6. out of date
# ================================================================================================

def _stale(dialog) -> bool:
    return dialog.is_out_of_date() and not dialog.use_button.isEnabled()


def test_a_form_edit_marks_the_result_out_of_date_and_takes_use_away(
        window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    assert not dialog.is_out_of_date() and dialog.use_button.isEnabled()
    _form(window).k_in.setValue(_form(window).k_in.value() + 1.0)
    qtbot.wait(20)
    assert _stale(dialog)
    assert dialog.notice() == dialog_mod.OUT_OF_DATE_TEXT
    assert dialog.notice().startswith("Out of date — measure again")
    assert dialog.notice_label.isVisibleTo(dialog) and dialog.copy_button.isEnabled()
    assert dialog.suggestion() is not None, "the numbers stay on screen"
    assert dialog.summary().startswith(dialog_mod.OUT_OF_DATE_TEXT)
    # measuring again clears it
    _measure(window, qtbot, dialog)
    assert not dialog.is_out_of_date() and dialog.use_button.isEnabled()


@pytest.mark.parametrize("edit", [
    pytest.param(lambda w, f, p: f.set_params({"notch_enabled": True}), id="preprocess-chain"),
    pytest.param(lambda w, f, p: f.set_params({"filter_cutoff_hz": 4000.0}), id="low-pass"),
    pytest.param(lambda w, f, p: f.min_dwell_s.setValue(4e-5), id="min-dwell"),
    pytest.param(lambda w, f, p: f.merge_gap_ms.setValue(0.3), id="merge-gap"),
    pytest.param(lambda w, f, p: f.set_polarity(1), id="polarity"),
    pytest.param(lambda w, f, p: f.set_detector(CUSUM), id="detector-combo"),
    pytest.param(lambda w, f, p: p.baseline_panel.rough_s.setValue(
        p.baseline_panel.rough_s.value() + 0.2), id="baseline-settings"),
])
def test_what_the_measurement_depends_on_each_marks_it_out_of_date(
        window, tmp_path, qtbot, fake, edit):
    _open(window, tmp_path)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    assert not dialog.is_out_of_date()
    edit(window, _form(window), _panel(window))
    qtbot.wait(40)
    assert _stale(dialog), dialog.notice()


def test_another_recording_or_a_new_calibration_marks_it_out_of_date(
        window, tmp_path, qtbot, fake):
    doc_a, _ = _open(window, tmp_path)
    doc_b, _ = _open(window, tmp_path, "pore_b.dat", arr=_trace(7))
    window._on_selection(doc_a, 0)
    qtbot.wait(30)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    assert not dialog.is_out_of_date()
    window._session.set_calibration(doc_a, 0, ChannelCalibration(gain=1.5), write_sidecar=False)
    qtbot.wait(40)
    assert _stale(dialog), "a new calibration changes every sample"
    _measure(window, qtbot, dialog)
    assert not dialog.is_out_of_date()
    window._on_selection(doc_b, 0)
    qtbot.wait(40)
    assert _stale(dialog), "this was measured on the other recording"


def test_a_signal_that_changes_nothing_does_not_mark_it_out_of_date(
        window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    form = _form(window)
    form.k_in.setValue(form.k_in.value())                 # no change, no signal
    form.set_params(form.params())                        # the same form written back
    _panel(window)._refresh_suggest_dialog()
    qtbot.wait(30)
    assert not dialog.is_out_of_date() and dialog.use_button.isEnabled()


def test_an_answer_that_lands_after_the_form_moved_is_out_of_date_on_arrival(
        window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    fake.hold = threading.Event()
    dialog = _press(window, qtbot)
    dialog.measure_button.click()
    qtbot.wait(60)
    _form(window).k_in.setValue(7.0)                       # while it measures
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        fake.hold.set()
    qtbot.wait(40)
    assert dialog.state() == RESULT and _stale(dialog)


def test_after_use_the_form_moving_again_makes_the_taken_result_out_of_date(
        window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    _use(dialog, qtbot)
    assert dialog.is_taken() and not dialog.is_out_of_date(), (
        "writing the suggestion is not a change that outdates it")
    _form(window).k_in.setValue(9.0)
    qtbot.wait(20)
    assert _stale(dialog) and not dialog.is_taken()


def test_the_form_coming_back_makes_the_result_current_again(window, tmp_path, qtbot, fake):
    """Out of date is a fact about the form NOW: an Undo of "Use these values" (or an edit put
    back) returns it to what the result was measured for, and the result can be used again."""
    _open(window, tmp_path)
    _detect(window, qtbot)
    form = _form(window)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    _use(dialog, qtbot)
    assert dialog.is_taken() and not dialog.use_button.isEnabled()
    window._act_undo.trigger()                    # the one step of the values
    qtbot.wait(80)
    assert form.k_in.value() == 5.0
    assert not dialog.is_taken() and not dialog.is_out_of_date()
    assert dialog.use_button.isEnabled() and dialog.notice() == ""
    window._act_redo.trigger()                    # ...and redo is the taken form again
    qtbot.wait(80)
    assert form.k_in.value() == 4.5 and dialog.is_taken() and not dialog.use_button.isEnabled()
    form.k_in.setValue(7.0)                       # an edit: neither measured nor taken
    qtbot.wait(20)
    assert _stale(dialog)
    form.k_in.setValue(5.0)                       # put back, all three, to what it was measured for
    form.k_out.setValue(2.0)
    form.merge_gap_ms.setValue(0.0)
    qtbot.wait(20)
    assert not dialog.is_out_of_date() and dialog.use_button.isEnabled()
    _use(dialog, qtbot)
    assert dialog.is_taken() and form.k_in.value() == 4.5


def test_changing_the_inputs_after_a_result_says_the_numbers_answer_the_old_question(
        window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    dialog = _press(window, qtbot)
    dialog.false_events_spin.setValue(0.5)
    _measure(window, qtbot, dialog)
    assert dialog.notice() == ""
    dialog.false_events_spin.setValue(2.0)
    assert dialog.notice() == (
        "The result below was measured for 0.5 false events per minute and a shortest event "
        "of 0.02 ms. Measure again to use the new values.")
    assert dialog.use_button.isEnabled(), "it is still what was measured"
    dialog.false_events_spin.setValue(0.5)
    assert dialog.notice() == ""


# ================================================================================================
# 7. Copy summary
# ================================================================================================

def test_copy_summary_puts_the_analysis_text_on_the_clipboard(window, tmp_path, qtbot, fake):
    _open(window, tmp_path)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    QtWidgets.QApplication.clipboard().setText("before")
    dialog.copy_button.click()
    assert QtWidgets.QApplication.clipboard().text() == summary_text(dialog.suggestion())
    assert dialog.status_label.text() == "Summary copied to the clipboard."
    _form(window).k_in.setValue(9.0)
    qtbot.wait(20)
    dialog.copy_button.click()                              # out of date: still copyable, and says so
    assert QtWidgets.QApplication.clipboard().text() == (
        dialog_mod.OUT_OF_DATE_TEXT + "\n\n" + summary_text(dialog.suggestion()))


# ================================================================================================
# 8. the words: pure functions of a suggestion
# ================================================================================================

def test_the_headline_in_its_four_cases():
    s = make_suggestion()
    assert headline_text(s) == (
        "Suggested for this recording: Start 4.5 sigma, End 1.8 sigma, Merge gap 0.2 ms. "
        "Measured on 4.0 min of this recording's own noise: 0 false events (under 0.75 per "
        "minute at 95 %), against 7.8 per minute with the settings now in the form.")
    # the settings already meet the limit and nothing more sensitive does
    same = make_suggestion(suggested={"k_in": 5.0, "k_out": 2.0, "merge_gap_s": 0.0},
                           false_now=0, false_new=0)
    assert same.changed == ()
    assert headline_text(same) == (
        "The settings in the form already meet your limit of 1 false event per minute, and "
        "nothing more sensitive does; nothing was changed. Measured on 4.0 min of this "
        "recording's own noise: 0 false events (under 0.75 per minute at 95 %).")
    # the limit was not reached: the strictest setting tried is suggested, and it says so
    missed = make_suggestion(false_now=40, false_new=12, target=0.5)
    assert headline_text(missed) == (
        "No setting tried reached your limit of 0.5 false events per minute on this "
        "recording's own noise. The strictest one tried is suggested: Start 4.5 sigma, End 1.8 "
        "sigma, Merge gap 0.2 ms. Measured on 4.0 min of this recording's own noise: 12 false "
        "events (3 per minute, under 4.9 per minute at 95 %), against 10 per minute with the settings now "
        "in the form.")
    # ...and settings already as strict as anything tried, still over the limit
    stuck = make_suggestion(suggested={"k_in": 5.0, "k_out": 2.0, "merge_gap_s": 0.0},
                            false_now=12, false_new=12, target=0.5)
    assert headline_text(stuck) == (
        "The settings in the form are already the strictest tried, and they still give 3 false "
        "events per minute, above your limit of 0.5 false events per minute. Nothing was "
        "changed. Measured on 4.0 min of this recording's own noise: 12 false events (under "
        "4.9 per minute at 95 %).")
    for s_ in (s, same, missed, stuck):
        assert "!" not in headline_text(s_) and headline_text(s_).count("  ") == 0


def test_a_suggestion_that_changes_nothing_offers_nothing_to_take(qtbot):
    dialog = SuggestSettingsDialog()
    qtbot.addWidget(dialog)
    same = make_suggestion(suggested={"k_in": 5.0, "k_out": 2.0, "merge_gap_s": 0.0},
                           false_now=0, false_new=0)
    dialog.set_context(detector="Schmitt", recording="pore_a.dat · current",
                       form_min_dwell_s=2e-5, fresh=True)
    dialog.show_result(same, asked=(1.0, 2e-5), shortest_changed=False, form_min_dwell_s=2e-5)
    assert dialog.values() == {} and not dialog.use_button.isEnabled()
    assert dialog.setting_table.rows()[1:] == [
        ["Start (k_in)", "5 sigma", "5 sigma", "same"],
        ["End (k_out)", "2 sigma", "2 sigma", "same"],
        ["Merge gap", "off", "off", "same"]]
    assert "nothing was changed" in dialog.headline_label.text()
    assert dialog.use_button.toolTip().startswith("Nothing to take")
    assert dialog.copy_button.isEnabled()


def test_each_setting_is_shown_as_the_form_will_hold_it():
    assert format_setting("k_in", 4.5) == "4.5 sigma"
    assert format_setting("k_out", 1.8000000000000003) == "1.8 sigma"
    assert format_setting("cusum_k", 0.7500001) == "0.75 sigma"
    assert format_setting("cusum_h", 28.0) == "28 sigma·samples"
    assert format_setting("merge_gap_s", 0.0) == "off"
    assert format_setting("merge_gap_s", None) == "off", "the detector's own spelling of off"
    assert format_setting("merge_gap_s", 0.0002) == "0.2 ms"
    assert format_setting("min_dwell_s", 2e-5) == "0.02 ms"
    assert format_setting("min_dwell_s", 1e-3) == "1 ms"


def test_the_rows_hold_every_number_of_the_suggestion():
    s = make_cusum_suggestion(false_now=7, false_new=2, minutes=2.5, units="nA")
    assert [r[0] for r in false_rate_rows(s)] == ["", "Now", "Suggested"]
    assert false_rate_rows(s)[1][1:3] == ["7", "2.5 min"]
    assert false_rate_rows(s)[2][1:3] == ["2", "2.5 min"]
    assert recall_rows(s)[1][0].endswith(" nA)"), "the channel's own units"
    assert split_text(make_suggestion(split_now=float("nan"), split_new=0.0)) == (
        "Events of 5 ms or longer split into pieces: now none found, suggested 0 %.")
    assert values_to_write(s) == {"cusum_k": 1.0, "cusum_h": 20.0, "min_dwell_s": 2e-5}
    sch = make_suggestion()
    assert values_to_write(sch, shortest_changed=True, shortest_s=5e-5) == {
        "k_in": 4.5, "k_out": 1.8, "merge_gap_s": 0.0002, "min_dwell_s": 5e-5}
    # an empty planted table is said, not drawn
    empty = make_suggestion()
    object.__setattr__(empty, "recall_current", empty.recall_current.iloc[0:0])
    object.__setattr__(empty, "recall_suggested", empty.recall_suggested.iloc[0:0])
    assert recall_rows(empty) == []


# ================================================================================================
# 9. fits its content at the default size, at the Mac's 13 px font
# ================================================================================================

SPARE = 6


@pytest.fixture
def mac_font(qapp):
    """The Mac's system font at its real size: 13 px. Widgets read it when they are built."""
    old = qapp.font()
    font = QtGui.QFont(".AppleSystemUIFont")
    font.setPixelSize(13)
    qapp.setFont(font)
    try:
        yield
    finally:
        qapp.setFont(old)


def _no_clipped_text(dialog: QtWidgets.QDialog) -> None:
    """Every label has the room its text needs, every button and box too."""
    labels = [w for w in dialog.findChildren(QtWidgets.QLabel) if w.isVisibleTo(dialog)
              and w.text() and w.objectName() != "qt_spinbox_lineedit"]
    assert labels
    for label in labels:
        if label.wordWrap():
            need = label.heightForWidth(label.width())
            assert need <= label.height() + 1, (
                f"{label.text()[:50]!r}: wrapped text needs {need} px, has {label.height()}")
        else:
            need = label.fontMetrics().horizontalAdvance(label.text())
            assert label.width() >= need + 0, (
                f"{label.text()!r} needs {need} px and its label is {label.width()} px wide")
    for button in dialog.findChildren(QtWidgets.QPushButton):
        need = button.fontMetrics().horizontalAdvance(button.text())
        assert button.width() >= need + SPARE, (button.text(), need, button.width())
    for spin in dialog.findChildren(QtWidgets.QAbstractSpinBox):
        edit = spin.lineEdit()
        need = edit.fontMetrics().horizontalAdvance(edit.text())
        assert edit.width() >= need + SPARE, (edit.text(), need, edit.width())


@pytest.mark.parametrize("make,detector", [(make_suggestion, "Schmitt"),
                                           (make_cusum_suggestion, "CUSUM")])
def test_the_dialog_fits_its_content_at_the_default_size(qtbot, mac_font, make, detector):
    dialog = SuggestSettingsDialog()
    qtbot.addWidget(dialog)
    dialog.set_context(detector=detector, recording="pore_a.dat · current",
                       form_min_dwell_s=2e-5, fresh=True)
    dialog.show()
    rig.settle(dialog)
    assert dialog.size().width() == SuggestSettingsDialog.DEFAULT_SIZE[0]
    _no_clipped_text(dialog)                                    # the empty state
    s = make(notes=("A short note.",
                    "A much longer note that has to wrap onto a second and a third line "
                    "because it says three separate things about this recording's own noise "
                    "and what the planted events could and could not show about it. " * 2))
    dialog.show_result(s, asked=(1.0, 2e-5), shortest_changed=False, form_min_dwell_s=2e-5)
    rig.settle(dialog)
    scroll = dialog.scroll
    assert scroll.horizontalScrollBar().maximum() == 0, "no sideways scrolling at the default size"
    content = scroll.widget()
    assert content.minimumSizeHint().width() <= scroll.viewport().width()
    _no_clipped_text(dialog)
    for table in (dialog.setting_table, dialog.false_table, dialog.recall_table):
        for line in table.cells:
            for label in line:
                assert label.width() >= label.fontMetrics().horizontalAdvance(label.text()), (
                    label.text(), label.width())
    # a long recording name and the out-of-date notice wrap, not clip
    dialog.set_context(detector=detector, recording="2025-07-18_Acid_30h_-100mV_run07_a_very_long_"
                       "recording_name_that_goes_on_and_on.abf · IN15", form_min_dwell_s=2e-5)
    dialog.mark_out_of_date()
    rig.settle(dialog)
    _no_clipped_text(dialog)
    dialog.begin_measuring()
    rig.settle(dialog)
    _no_clipped_text(dialog)
    dialog.show_problem((HIGHPASS + " ") * 2)
    rig.settle(dialog)
    _no_clipped_text(dialog)


def test_the_dialog_has_room_for_its_buttons_in_a_real_window_at_13_px(
        qapp, qtbot, mac_font, tmp_path, fake):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    rig.settle(window)
    try:
        _open(window, tmp_path)
        window._analysis_panel.detection_panel.set_control_level("advanced")
        dialog = _press(window, qtbot)
        _measure(window, qtbot, dialog)
        rig.settle(dialog)
        _no_clipped_text(dialog)
        det = _form(window)
        need = det.suggest_button.fontMetrics().horizontalAdvance(BUTTON)
        assert det.suggest_button.width() >= need + SPARE
    finally:
        window._analysis_controller.abort()


# ================================================================================================
# 10. the code's own rules
# ================================================================================================

def _gui_imports(path: Path) -> set[str]:
    reached: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            reached.add(node.module.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 1:
            reached |= {a.name for a in node.names}
    return reached


def test_the_dialog_imports_no_sibling_panel_and_panels_py_does_not_import_the_dialog():
    root = Path(nanoscope.__file__).resolve().parent / "gui"
    assert _gui_imports(root / "suggest_settings_dialog.py") == {"time_controls"}
    assert "suggest_settings_dialog" not in _gui_imports(root / "panels.py")
    src = (root / "suggest_settings_dialog.py").read_text()
    tree = ast.parse(src)
    assert not any(isinstance(n, ast.Attribute) and n.attr == "WA_DeleteOnClose"
                   for n in ast.walk(tree)), "closing hides it (MainWindow's teardown closes it)"
    assert not any(isinstance(n, (ast.FunctionDef, ast.Attribute)) and getattr(n, "name", getattr(
        n, "attr", "")) in ("eventFilter", "Slot") for n in ast.walk(tree))


def test_the_dialog_survives_its_own_close_and_the_teardown_sweep(window, tmp_path, qtbot, fake):
    """close() hides it, never deletes it: MainWindow's teardown closes every window it owns
    while the panel still holds the Python wrapper (see test_dialog_lifetime_no_delete_on_close)."""
    import shiboken6

    _open(window, tmp_path)
    dialog = _press(window, qtbot)
    _measure(window, qtbot, dialog)
    assert dialog.testAttribute(QtCore.Qt.WA_DeleteOnClose) is False
    dialog.close()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    QtCore.QCoreApplication.processEvents()
    assert shiboken6.isValid(dialog) and dialog.isHidden()
    for holder in window._owned_background_holders():        # what teardown asks close() of
        if isinstance(holder, QtWidgets.QWidget) and holder is dialog:
            holder.close()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert shiboken6.isValid(dialog)
    again = _press(window, qtbot)                            # the same window, opened clean, usable
    assert again is dialog and dialog.state() == IDLE
    _measure(window, qtbot, dialog)
    assert dialog.state() == RESULT


def test_the_window_reaches_the_analysis_module_only_by_the_names_of_the_contract():
    """The lead drops agent A's module over the stub: nothing in the window may import, or read
    off the module, anything but the names the design file's public API lists."""
    root = Path(nanoscope.__file__).resolve().parent
    allowed = {"SCHMITT", "CUSUM", "TuningRequest", "FalseRate", "SettingsSuggestion",
               "suggest_settings", "summary_text"}
    seen = 0
    for name in ("gui/suggest_settings_dialog.py", "gui/analysis_panel.py"):
        tree = ast.parse((root / name).read_text())
        aliases = {"tuning", "detector_tuning"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("detector_tuning"):
                seen += 1
                assert {a.name for a in node.names} <= allowed, (name, [a.name for a in node.names])
            if isinstance(node, ast.ImportFrom) and node.module == "analysis":
                seen += sum(a.name == "detector_tuning" for a in node.names)
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id in aliases):
                seen += 1
                assert node.attr in allowed, (name, node.attr)
    assert seen >= 4, "the window does use the module: the guard must have found its imports"


# ================================================================================================
# 11. the guide and the inventory quote the app
# ================================================================================================

_DOCS = Path(nanoscope.__file__).resolve().parents[1] / "docs"


def _inventory() -> list[dict]:
    return json.loads((_DOCS / "inventory.json").read_text(encoding="utf-8"))


def _controls() -> list[dict]:
    return [c for area in _inventory() for c in area["controls"]]


def _one(label: str, group: str) -> dict:
    hits = [c for c in _controls() if c["label"] == label and c.get("group") == group]
    assert len(hits) == 1, f"expected exactly one {label!r} in {group!r}, got {len(hits)}"
    return hits[0]


def test_the_inventory_quotes_the_button_and_the_dialog(qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    entry = _one(panel.suggest_button.text(), "Detection ▸ buttons")
    assert entry["kind"] == "button"
    assert panel.suggest_button.toolTip() in entry["what_it_does"], "the tooltip, verbatim"
    detection_tab = next(c for c in _controls() if c["label"] == "Detection"
                         and c.get("group") == "DetectionPanel tab strip")
    assert "Suggest settings…" in detection_tab["what_it_does"]
    dialog = SuggestSettingsDialog()
    qtbot.addWidget(dialog)
    group = "Suggest settings dialog (opened by Suggest settings…)"
    for widget, kind in ((dialog.false_events_label, "spinbox"),
                         (dialog.shortest_label, "spinbox"),
                         (dialog.measure_button, "button"), (dialog.use_button, "button"),
                         (dialog.copy_button, "button"), (dialog.close_button, "button")):
        text = widget.text()
        assert _one(text, group)["kind"] == kind, text
    # the sentences it says are quoted word for word, from the live strings
    notes = " ".join(c.get("what_it_does", "") + " " + c.get("notes", "")
                     for c in _controls() if c.get("group") == group)
    for sentence in (dialog_mod.OUT_OF_DATE_TEXT, dialog_mod.TAKEN_TEXT,
                     dialog_mod.TAKEN_DETECTED_TEXT, dialog_mod.MEASURING_TEXT,
                     AnalysisPanel._SUGGEST_NEEDS_HIGHPASS_OFF,
                     AnalysisPanel._SUGGEST_DETECTORS_ONLY, AnalysisPanel._SUGGEST_NO_SELECTION,
                     AnalysisPanel._SUGGEST_STEP_LABEL):
        assert sentence in notes or any(
            sentence in str(c.get("notes", "")) + str(c.get("what_it_does", ""))
            for c in _controls()), sentence


def test_the_user_guide_describes_it_and_quotes_what_the_app_says():
    guide = (_DOCS / "USER_GUIDE.md").read_text(encoding="utf-8")
    section = guide[guide.index("**Suggest settings…**"):]
    section = section[:section.index("### Batch detect")]
    # the guide wraps its lines and quotes in "> " blocks: compare the words, not the breaks
    flat = " ".join(re.sub(r"\s*\n\s*(>\s*)?", " ", section).split())
    for needle in ("False events allowed", "Shortest event to keep", "Measure", "Use these values",
                   "Copy summary", "Out of date — measure again", "Edit ▸ Undo",
                   "not saved in the project", "planted", "own noise", "Detect ●",
                   AnalysisPanel._SUGGEST_NEEDS_HIGHPASS_OFF,
                   AnalysisPanel._SUGGEST_SAVGOL_DETREND_NOTE,
                   AnalysisPanel._SUGGEST_DETECTORS_ONLY, AnalysisPanel._SUGGEST_NO_SELECTION,
                   dialog_mod.TAKEN_TEXT, dialog_mod.TAKEN_DETECTED_TEXT, dialog_mod.MEASURING_TEXT,
                   f"Undo {AnalysisPanel._SUGGEST_STEP_LABEL}"):
        assert needle in flat, f"the guide's Suggest settings section lacks {needle!r}"
    studies = guide[guide.index("### Threshold sweep & controls"):guide.index("### Batch detect")]
    assert "Suggest settings…" in studies.split("The three studies:")[0], (
        "the table of buttons names it")


# ================================================================================================
# 12. the real analysis on a small recording (skipped while the module is the contract stub)
# ================================================================================================

def _real_module() -> bool:
    """False while ``suggest_settings`` is the contract stub: it raises NotImplementedError
    before it reads an argument, the real one does not."""
    try:
        detector_tuning.suggest_settings(None, None)
    except NotImplementedError:
        return False
    except Exception:
        return True
    return True


needs_real_module = pytest.mark.skipif(
    not _real_module(), reason="analysis/detector_tuning is still the contract stub")


def _small_trace(seed: int = 11, n: int = 150_000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.full(n, 100.0) + rng.normal(0.0, 1.5, n)
    pos = 3_000
    while pos < n - 6_000:
        dwell = int(rng.integers(150, 400))
        x[pos:pos + dwell] -= float(rng.uniform(8.0, 40.0))
        pos += 5_000
    return np.ascontiguousarray(x, dtype=np.float32)


@needs_real_module
@pytest.mark.parametrize("module_id", [SCHMITT, CUSUM])
def test_end_to_end_with_the_real_analysis(window, tmp_path, qtbot, module_id):
    _open(window, tmp_path, arr=_small_trace())
    _choose(window, qtbot, module_id)
    dialog = _press(window, qtbot)
    dialog.false_events_spin.setValue(2.0)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=600_000):
        dialog.measure_button.click()
    qtbot.wait(60)
    assert dialog.state() == RESULT, dialog.notice()
    s = dialog.suggestion()
    assert isinstance(s, SettingsSuggestion) and s.module_id == module_id
    assert s.target_false_per_min == 2.0 and s.polarity in (-1, 1)
    assert set(s.current) == set(s.suggested) and set(s.changed) <= set(s.suggested)
    expected = ({"k_in", "k_out", "merge_gap_s"} if module_id == SCHMITT
                else {"cusum_k", "cusum_h", "min_dwell_s"})
    assert set(s.suggested) == expected
    for frame in (s.recall_current, s.recall_suggested):
        assert list(frame.columns) == ["dwell_s", "depth_sigma", "depth", "n_planted",
                                       "n_found", "n_split"]
    assert dialog.headline_label.text() and dialog.setting_table.rows()[0][0] == "Setting"
    assert summary_text(s)
    before = {k: _form(window).params()[k] for k in s.suggested}
    if dialog.values():
        _use(dialog, qtbot)
        now = _form(window).params()
        assert any(now[k] != before[k] for k in s.changed), "something was written"
    assert not window._analysis_controller.is_busy()


@needs_real_module
def test_end_to_end_schmitt_reports_min_dwell_when_the_shortest_event_differs(
        window, tmp_path, qtbot):
    """The real analysis, not the fake. A Shortest event that is not the form's Min dwell
    comes back as a fourth Schmitt setting: "Now" is the form's Min dwell, "Suggested" the
    shortest event; the window shows the row once (its own fallback row and note stay out)
    and Use these values writes it. On auto the direction the detector measured is said."""
    _open(window, tmp_path, arr=_small_trace())
    form = _form(window)
    assert form.min_dwell_s.value() == pytest.approx(2e-5)
    dialog = _press(window, qtbot)
    dialog.false_events_spin.setValue(2.0)
    dialog.shortest_spin.setValue(1e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=600_000):
        dialog.measure_button.click()
    qtbot.wait(60)
    assert dialog.state() == RESULT, dialog.notice()
    s = dialog.suggestion()
    assert list(s.current) == list(s.suggested) == ["k_in", "k_out", "merge_gap_s", "min_dwell_s"]
    assert s.current["min_dwell_s"] == pytest.approx(2e-5), "Now is measured with the form's"
    assert s.suggested["min_dwell_s"] == pytest.approx(1e-4) and "min_dwell_s" in s.changed
    rows = dialog.setting_table.rows()
    assert [row[0] for row in rows].count("Min dwell") == 1
    assert rows[-1] == ["Min dwell", "0.02 ms", "0.1 ms", "changed"]
    notes = [label.text() for label in dialog.note_labels]
    assert not any(n.startswith("•  Min dwell was set to") for n in notes), (
        "the analysis covers Min dwell itself: the window's own note would say it twice")
    assert "•  Events were taken to go down, as the detector measured on this recording." in notes
    assert "Min dwell 0.1 ms" in dialog.headline_label.text()
    assert dialog.values()["min_dwell_s"] == pytest.approx(1e-4)
    _use(dialog, qtbot)
    assert form.min_dwell_s.value() == pytest.approx(1e-4)
    assert not window._analysis_controller.is_busy()
