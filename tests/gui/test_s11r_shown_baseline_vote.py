"""The baseline shown from the form votes on the direction at the level a run of that form does.

With Polarity on auto (measure) the Schmitt trigger settles the direction on the excursions beyond
its Enter threshold, CUSUM on those beyond 5 sigma. Where shallow events run one way and deep ones
the other the two can disagree, so a line judged at a fixed 5 sigma runs along the event level
while the table is measured from the open pore. The
line, the zero-centred preview and the health check after "Estimate window settings" all vote at
the form's level, and the line is drawn again when that level changes. A table that is no run of
the form (Manual, ML, Reconciled) was measured in a direction of its own, and the line follows it.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis import ml_detect
from nanoscope.analysis.modules import register_all
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui import analysis_panel as analysis_panel_mod
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.reconcile_dialog import ReconcileDialog

FS = 50_000.0
N = 250_000
SCHMITT = "detect.schmitt"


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


DWELL = 7500
STARTS = np.linspace(0.02 * N, 0.965 * N, 16).astype(int)
DEEP = [int(start) for start in STARTS[1::4]]


def _two_sizes(sign: int) -> np.ndarray:
    """150 ms events on a baseline of 0 pA: four of 37 sigma that run the way of ``sign``, twelve
    of 6.5 sigma the other way. At 5 sigma the many shallow ones are the events; an Enter threshold
    of 8 sees the deep ones only."""
    x = np.random.default_rng(3).normal(0.0, 8.0, N)
    for start in STARTS:
        x[start:start + DWELL] += sign * (300.0 if start in DEEP else -52.0)
    return x


def _raised(sign: int = 1) -> np.ndarray:
    """Seven 150 ms events that raise a current of 1000 pA for a fifth of the time: a pore blocked
    most of the time looks the same, so Auto asks."""
    x = 1000.0 + np.random.default_rng(3).normal(0.0, 8.0, N)
    for start in RAISED:
        x[start:start + DWELL] += 300.0
    return sign * x


RAISED = [int(start) for start in np.linspace(0.05 * N, 0.93 * N, 7)]


def _open(window, tmp_path, x) -> str:
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pore.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc = TraceDocument(meta=meta, channels=(np.ascontiguousarray(x, dtype=np.float32),))
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    QtWidgets.QApplication.processEvents()
    return doc_id


def _capture(window) -> dict:
    """The last baseline drawn on the trace; emptied by the caller before the next one."""
    drawn: dict = {}
    view = window._trace_view
    draw = view.set_baseline_track

    def keep(doc, channel, idx, values):
        if values is None:                          # the line was taken off the trace
            drawn.clear()
        else:
            drawn["idx"], drawn["values"] = np.asarray(idx), np.asarray(values)
        return draw(doc, channel, idx, values)

    view.set_baseline_track = keep
    return drawn


def _detect(window, qtbot, doc_id, module_id=SCHMITT):
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=90_000):
        window._analysis_panel.trigger_detection()
    result = window._session.results.get(doc_id, 0, module_id)
    assert result is not None
    return result.payload.df


def _gap(drawn: dict, df) -> float:
    """The widest distance between the drawn line and the table's baseline, at the events."""
    middle = ((df.start_idx + df.end_idx) / 2).to_numpy(dtype=float)
    at = np.interp(middle, drawn["idx"], drawn["values"])
    return float(np.max(np.abs(at - df.baseline_pA.to_numpy(dtype=float))))


def _matches(drawn: dict, df) -> bool:
    return "values" in drawn and _gap(drawn, df) < 30.0


def _at(drawn: dict, start: int = DEEP[0]) -> float:
    """The level of the drawn line within the event that begins at ``start``."""
    inside = np.arange(start, start + DWELL)
    return float(np.median(np.interp(inside, drawn["idx"], drawn["values"])))


@pytest.mark.parametrize("sign", [+1, -1])
def test_the_line_is_the_tables_baseline_after_a_detect_at_another_enter(
        window, qtbot, tmp_path, sign):
    doc_id = _open(window, tmp_path, _two_sizes(sign))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.baseline_panel.show_track.setChecked(True)
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)

    panel.detection_panel.k_in.setValue(8.0)
    df = _detect(window, qtbot, doc_id)

    assert len(df) == 4, "the vote at this Enter threshold finds the four deep events"
    assert np.all(np.abs(df.baseline_pA) < 20.0)
    qtbot.waitUntil(lambda: _matches(drawn, df), timeout=20_000)


def test_the_line_is_drawn_again_when_enter_changes_the_vote(window, qtbot, tmp_path):
    _open(window, tmp_path, _two_sizes(+1))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.baseline_panel.show_track.setChecked(True)
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)
    assert _at(drawn) > 200.0, "premise: at 5 sigma these events are part of the baseline"

    drawn.clear()
    panel.detection_panel.k_in.setValue(8.0)
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)

    assert abs(_at(drawn)) < 20.0


def test_a_cusum_run_is_drawn_at_its_own_vote_whatever_enter_holds(window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path, _two_sizes(-1))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.detection_panel.k_in.setValue(8.0)          # Schmitt's level, not CUSUM's
    detector = panel.detection_panel.detector_combo
    detector.setCurrentIndex(detector.findData("detect.cusum"))
    panel.baseline_panel.show_track.setChecked(True)

    df = _detect(window, qtbot, doc_id, "detect.cusum")

    shallow = [start for start in STARTS if start not in DEEP]
    rows = df[[any(s <= at < s + DWELL for s in shallow) for at in df.start_idx]]
    assert len(rows) >= len(shallow), "at 5 sigma the shallow ones are the events"
    qtbot.waitUntil(lambda: _matches(drawn, rows), timeout=20_000)
    assert _at(drawn) < -200.0                        # and the deep ones part of the baseline


def test_switching_the_detector_draws_the_line_at_the_new_vote(window, qtbot, tmp_path):
    """Enter 8 finds the baseline under the deep events; CUSUM's 5 sigma does not."""
    _open(window, tmp_path, _two_sizes(-1))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.detection_panel.k_in.setValue(8.0)
    panel.baseline_panel.show_track.setChecked(True)
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)
    assert abs(_at(drawn)) < 20.0

    drawn.clear()
    detector = panel.detection_panel.detector_combo
    detector.setCurrentIndex(detector.findData("detect.cusum"))
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)

    assert _at(drawn) < -200.0


def test_the_line_follows_the_direction_of_the_manual_table_on_screen(window, qtbot, tmp_path):
    """The marked event gives the Manual table its direction where the form's Auto has to ask."""
    doc_id = _open(window, tmp_path, _raised())
    drawn = _capture(window)
    panel = window._analysis_panel
    said: list[str] = []
    say = panel.baseline_panel.say_view_problem
    panel.baseline_panel.say_view_problem = lambda text: (said.append(text), say(text))[1]
    panel.baseline_panel.show_track.setChecked(True)
    qtbot.waitUntil(lambda: any("Set Override" in text for text in said), timeout=20_000)
    assert "values" not in drawn
    tables = panel._result_selector
    tables.setCurrentIndex(tables.findData("detect.manual"))
    assert panel.add_manual_event(doc_id, 0, RAISED[2], RAISED[2] + DWELL).ok
    rows = window._session.results.get(doc_id, 0, "detect.manual").payload.df
    assert abs(float(rows.baseline_pA.iloc[0]) - 1000.0) < 20.0
    qtbot.waitUntil(lambda: _matches(drawn, rows), timeout=20_000)

    said.clear()
    window._act_undo.trigger()                       # no marked event left: it asks again
    qtbot.waitUntil(lambda: any("Set Override" in text for text in said), timeout=20_000)
    assert "values" not in drawn
    assert said[-1].startswith("The baseline could not be drawn here: The direction of the events ")
    window._act_redo.trigger()
    qtbot.waitUntil(lambda: _matches(drawn, rows), timeout=20_000)


def _a_model_that_finds_the_deep_events(monkeypatch) -> None:
    class Model:
        def predict(self, arr, verbose=0):
            return np.zeros(np.asarray(arr).shape, dtype=np.float16)

    loaded = ml_detect.KerasEventModel(model=Model(), window=3072, path="<fake>", mtime=0.0,
                                       input_shape=(None, 3072, 1), output_shape=(None, 3072, 1))
    regions = ml_detect.ml_detect_regions

    def found(*args, **kwargs):
        _regions, probability, provenance = regions(*args, **kwargs)
        return [(start, start + DWELL - 1) for start in DEEP], probability, provenance

    monkeypatch.setattr(ml_detect, "TENSORFLOW_AVAILABLE", True)
    monkeypatch.setattr(ml_detect, "load_keras_model", lambda _path: loaded)
    monkeypatch.setattr(ml_detect, "ml_detect_regions", found)


@pytest.mark.parametrize("sign", [-1, +1])
def test_the_line_follows_the_direction_of_the_ml_table_on_screen(
        window, qtbot, tmp_path, monkeypatch, sign):
    """ML votes at 5 sigma whatever Enter holds."""
    _a_model_that_finds_the_deep_events(monkeypatch)
    doc_id = _open(window, tmp_path, _two_sizes(sign))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.detection_panel.k_in.setValue(8.0)
    panel.baseline_panel.show_track.setChecked(True)
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)

    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        assert panel._launch_ml({"model_path": "fake.keras", "enter": 0.5, "exit": 0.4,
                                 "range_start": 0, "range_stop": N,
                                 **panel.baseline_panel.params()})
    rows = window._session.results.get(doc_id, 0, "detect.keras").payload.df

    assert len(rows) == 4
    assert np.all(np.abs(rows.baseline_pA) > 200.0), "premise: ML's vote is the other one here"
    qtbot.waitUntil(lambda: _matches(drawn, rows), timeout=20_000)


def test_the_line_follows_the_direction_of_the_reconciled_table_on_screen(
        window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path, _two_sizes(-1))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.detection_panel.k_in.setValue(8.0)
    _detect(window, qtbot, doc_id)
    assert panel.add_manual_event(doc_id, 0, DEEP[2] - 6000, DEEP[2] - 5000).ok

    class Created(ReconcileDialog):
        def exec(self):                             # Preview, then Create, with no modal loop
            self.preview()
            self._accept_current_preview()
            return self.result()

    window._make_reconcile_dialog = lambda sources: Created(sources, window)
    window._reconcile_detections()
    rows = panel.current_detection().payload.df
    assert panel.current_detection().module_id == "detect.reconciled"
    panel.baseline_panel.show_track.setChecked(True)
    qtbot.waitUntil(lambda: _matches(drawn, rows), timeout=20_000)

    drawn.clear()
    detector = panel.detection_panel.detector_combo         # a run of CUSUM votes the other way
    detector.setCurrentIndex(detector.findData("detect.cusum"))
    assert panel.current_detection().module_id == "detect.reconciled"
    panel._schedule_baseline_view_refresh()                 # what any other refresh does
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)

    assert _matches(drawn, rows), _gap(drawn, rows)


@pytest.mark.parametrize("detector,enter,open_pore", [
    (SCHMITT, 8.0, True), (SCHMITT, 5.0, False), ("detect.cusum", 8.0, False)])
def test_the_zero_centred_preview_votes_as_the_forms_detector_does(
        window, detector, enter, open_pore):
    panel = window._analysis_panel
    x = _two_sizes(+1)
    baseline, _corrected, _warnings, _actual = analysis_panel_mod._baseline_workspace_arrays(
        x, FS, reference_config=panel.baseline_panel.config(), reference_source="default",
        runtime_params={"polarity": None, "detector": detector, "k_in": enter},
        mode=analysis_panel_mod._BASELINE_WORKSPACE_ZERO)

    level = float(np.median(baseline[DEEP[0]:DEEP[0] + DWELL]))
    assert (abs(level) < 20.0) is open_pore, level


def test_the_zero_centred_preview_is_marked_stale_when_the_vote_changes(window, qtbot, tmp_path):
    _open(window, tmp_path, _two_sizes(+1))
    panel = window._analysis_panel
    workspace = panel.baseline_workspace
    assert workspace.output_mode() == analysis_panel_mod._BASELINE_WORKSPACE_ZERO
    before = panel._baseline_workspace_current_recipe_signature()
    marked: list[str] = []
    mark = workspace.mark_preview_stale
    workspace.mark_preview_stale = lambda reason=None: (marked.append(reason), mark(reason))[1]

    panel.detection_panel.k_in.setValue(8.0)

    assert any("auto (measure)" in str(reason) for reason in marked), marked
    assert panel._baseline_workspace_current_recipe_signature() != before


def test_the_health_check_after_estimating_votes_at_the_forms_enter_threshold(
        window, qtbot, tmp_path, monkeypatch):
    _open(window, tmp_path, _two_sizes(+1))
    panel = window._analysis_panel
    panel.detection_panel.k_in.setValue(8.0)
    levels: list[float] = []
    follow = analysis_panel_mod.follow_measured_direction

    def spy(*args, **kwargs):
        levels.append(float(kwargs["k"]))
        return follow(*args, **kwargs)

    monkeypatch.setattr(analysis_panel_mod, "follow_measured_direction", spy)

    with qtbot.waitSignal(window._analysis_controller.finished, timeout=90_000):
        panel._on_probe_requested()

    assert levels == [8.0]
