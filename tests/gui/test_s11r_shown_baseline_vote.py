"""The baseline shown from the form votes on the direction at the level a run of that form does.

With Polarity on auto (measure) the Schmitt trigger settles the direction with a vote at its Enter
threshold, CUSUM at 5 sigma. On very long events the two can disagree, so a line judged
at a fixed 5 sigma runs along the event level while the table is measured from the open pore. The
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


def _long_events(sign: int) -> np.ndarray:
    """Seven 150 ms events of 300 pA on a 1000 pA open pore."""
    rng = np.random.default_rng(3)
    x = np.full(N, 1000.0) + rng.normal(0.0, 8.0, N)
    for start in np.linspace(0.05 * N, 0.93 * N, 7).astype(int):
        x[start:start + 7500] += sign * 300.0
    return x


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


@pytest.mark.parametrize("sign,enter", [(+1, 8.0), (-1, 4.0)])
def test_the_line_is_the_tables_baseline_after_a_detect_at_another_enter(
        window, qtbot, tmp_path, sign, enter):
    doc_id = _open(window, tmp_path, _long_events(sign))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.baseline_panel.show_track.setChecked(True)
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)

    panel.detection_panel.k_in.setValue(enter)
    df = _detect(window, qtbot, doc_id)

    assert len(df) == 7, "the vote at this Enter threshold finds the seven events"
    assert np.all(np.abs(df.baseline_pA - 1000.0) < 20.0)
    qtbot.waitUntil(lambda: _matches(drawn, df), timeout=20_000)


def test_the_line_is_drawn_again_when_enter_changes_the_vote(window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path, _long_events(+1))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.baseline_panel.show_track.setChecked(True)
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)
    events = np.arange(int(0.05 * N), int(0.05 * N) + 7500)          # the first of the seven

    def inside() -> float:
        return float(np.median(np.interp(events, drawn["idx"], drawn["values"])))

    assert inside() > 1050.0, "premise: the vote at 5 sigma is pulled into these events"

    drawn.clear()
    panel.detection_panel.k_in.setValue(8.0)
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)

    assert abs(inside() - 1000.0) < 20.0


def test_a_cusum_run_is_drawn_at_its_own_vote_whatever_enter_holds(window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path, _long_events(-1))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.detection_panel.k_in.setValue(4.0)          # Schmitt's level, not CUSUM's
    detector = panel.detection_panel.detector_combo
    detector.setCurrentIndex(detector.findData("detect.cusum"))
    panel.baseline_panel.show_track.setChecked(True)

    df = _detect(window, qtbot, doc_id, "detect.cusum")

    assert len(df)
    qtbot.waitUntil(lambda: _matches(drawn, df), timeout=20_000)


def test_switching_the_detector_draws_the_line_at_the_new_vote(window, qtbot, tmp_path):
    """Enter 4 finds the open pore for downward events; CUSUM's 5 sigma does not."""
    _open(window, tmp_path, _long_events(-1))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.detection_panel.k_in.setValue(4.0)
    panel.baseline_panel.show_track.setChecked(True)
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)
    events = np.arange(int(0.05 * N), int(0.05 * N) + 7500)
    assert abs(np.median(np.interp(events, drawn["idx"], drawn["values"])) - 1000.0) < 20.0

    drawn.clear()
    detector = panel.detection_panel.detector_combo
    detector.setCurrentIndex(detector.findData("detect.cusum"))
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)

    assert np.median(np.interp(events, drawn["idx"], drawn["values"])) < 950.0


def test_the_line_follows_the_direction_of_the_manual_table_on_screen(window, qtbot, tmp_path):
    """The marked blockade gives the Manual table its direction where the form's vote is misled."""
    doc_id = _open(window, tmp_path, _long_events(-1))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.baseline_panel.show_track.setChecked(True)
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)
    start = int(np.linspace(0.05 * N, 0.93 * N, 7)[2])

    def inside() -> float:
        at = np.arange(start, start + 7500)
        return float(np.median(np.interp(at, drawn["idx"], drawn["values"])))

    assert inside() < 950.0, "premise: the form's vote is pulled into these events"
    tables = panel._result_selector
    tables.setCurrentIndex(tables.findData("detect.manual"))
    assert panel.add_manual_event(doc_id, 0, start, start + 7500).ok
    rows = window._session.results.get(doc_id, 0, "detect.manual").payload.df
    assert abs(float(rows.baseline_pA.iloc[0]) - 1000.0) < 20.0
    qtbot.waitUntil(lambda: _matches(drawn, rows), timeout=20_000)

    window._act_undo.trigger()                       # no marked event left: the form's vote again
    qtbot.waitUntil(lambda: "values" in drawn and inside() < 950.0, timeout=20_000)
    window._act_redo.trigger()
    qtbot.waitUntil(lambda: _matches(drawn, rows), timeout=20_000)


def _a_model_that_finds_the_seven_events(monkeypatch) -> None:
    class Model:
        def predict(self, arr, verbose=0):
            return np.zeros(np.asarray(arr).shape, dtype=np.float16)

    loaded = ml_detect.KerasEventModel(model=Model(), window=3072, path="<fake>", mtime=0.0,
                                       input_shape=(None, 3072, 1), output_shape=(None, 3072, 1))
    regions = ml_detect.ml_detect_regions

    def found(*args, **kwargs):
        _regions, probability, provenance = regions(*args, **kwargs)
        starts = np.linspace(0.05 * N, 0.93 * N, 7).astype(int)
        return [(int(s), int(s) + 7499) for s in starts], probability, provenance

    monkeypatch.setattr(ml_detect, "TENSORFLOW_AVAILABLE", True)
    monkeypatch.setattr(ml_detect, "load_keras_model", lambda _path: loaded)
    monkeypatch.setattr(ml_detect, "ml_detect_regions", found)


@pytest.mark.parametrize("sign,enter", [(-1, 4.0), (+1, 8.0)])
def test_the_line_follows_the_direction_of_the_ml_table_on_screen(
        window, qtbot, tmp_path, monkeypatch, sign, enter):
    """ML votes at 5 sigma whatever Enter holds."""
    _a_model_that_finds_the_seven_events(monkeypatch)
    doc_id = _open(window, tmp_path, _long_events(sign))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.detection_panel.k_in.setValue(enter)
    panel.baseline_panel.show_track.setChecked(True)
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)

    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        assert panel._launch_ml({"model_path": "fake.keras", "enter": 0.5, "exit": 0.4,
                                 "range_start": 0, "range_stop": N,
                                 **panel.baseline_panel.params()})
    rows = window._session.results.get(doc_id, 0, "detect.keras").payload.df

    assert len(rows) == 7
    assert np.all(np.abs(rows.baseline_pA - 1000.0) > 200.0), "premise: ML's vote is misled here"
    qtbot.waitUntil(lambda: _matches(drawn, rows), timeout=20_000)


def test_the_line_follows_the_direction_of_the_reconciled_table_on_screen(
        window, qtbot, tmp_path):
    doc_id = _open(window, tmp_path, _long_events(-1))
    drawn = _capture(window)
    panel = window._analysis_panel
    panel.detection_panel.k_in.setValue(4.0)
    _detect(window, qtbot, doc_id)
    start = int(np.linspace(0.05 * N, 0.93 * N, 7)[2])
    assert panel.add_manual_event(doc_id, 0, start - 6000, start - 5000).ok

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
    detector = panel.detection_panel.detector_combo         # a run of CUSUM would be misled here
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
    x = _long_events(+1)
    baseline, _corrected, _warnings, _actual = analysis_panel_mod._baseline_workspace_arrays(
        x, FS, reference_config=panel.baseline_panel.config(), reference_source="default",
        runtime_params={"polarity": None, "detector": detector, "k_in": enter},
        mode=analysis_panel_mod._BASELINE_WORKSPACE_ZERO)

    level = float(np.median(baseline[int(0.05 * N):int(0.05 * N) + 7500]))
    assert (abs(level - 1000.0) < 20.0) is open_pore, level


def test_the_zero_centred_preview_is_marked_stale_when_the_vote_changes(window, qtbot, tmp_path):
    _open(window, tmp_path, _long_events(+1))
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
    _open(window, tmp_path, _long_events(+1))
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
