"""A gain edit after detection leaves a table's numbers in the unit they were measured in, and
every surface that prints them says that unit. The Event inspector, the gallery, Event waveforms
and the Summary used to print them with the new one (a 36 pA depth as "36 nA"), and a unit
declared after detection was forgotten at the next gain edit: the table read "units unknown" and
Distributions said the recording declares none. Undo and a saved figure keep the name too, and a
table on an old calibration takes no row measured on the new one."""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import Qt

from nanoscope.analysis import modules
from nanoscope.core.analysis_workspace import capture_event_plots, restore_event_plots
from nanoscope.core.document import TraceDocument
from nanoscope.core.project import load_project, save_project
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.core.unit_label_state import WORKSPACE_KEY
from nanoscope.gui import event_plot_panel
from nanoscope.gui.main_window import MainWindow

FS = 50_000.0
N = 150_000


def _signal(scale: float) -> np.ndarray:
    rng = np.random.default_rng(7)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    for i in range(24):
        start = 3_000 + i * 6_000
        x[start:start + 150 + 10 * i] -= 30.0
    return np.ascontiguousarray(x * scale, dtype=np.float32)


def _finish(window: MainWindow) -> None:
    window._analysis_controller.abort()
    window._controller.abort()
    window._batch_controller.abort()
    window._dirty = False


@pytest.fixture
def window(qapp, qtbot):
    modules.register_all()
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    _finish(w)


def _detect(window, qtbot) -> None:
    window._analysis_panel._detection.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        window._analysis_panel.trigger_detection()
    qtbot.wait(60)


def _open_and_detect(window, qtbot, tmp_path, units: str, scale: float = 1.0) -> str:
    path = tmp_path / "recording.dat"
    path.write_bytes(b"synthetic " * 64)
    info = ChannelInfo(index=0, name="current", raw_units=units, kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=N, sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, channels=(info,))
    doc_id = window._session.add_document(TraceDocument(meta=meta, channels=(_signal(scale),)))
    window._create_default_layers(window._session.document(doc_id))
    window._on_selection(doc_id, 0)
    _detect(window, qtbot)
    return doc_id


def _calibrate(window, qtbot, gain: str, units: str) -> None:
    """Apply in the Calibration panel: one undo step, as a user makes it."""
    panel = window._calibration_panel
    panel._gain.setText(gain)
    panel._units.setText(units)
    panel._apply()
    qtbot.wait(80)


def _table(window):
    return window._analysis_panel.current_detection().payload.df


def _header(window) -> str:
    model = window._analysis_panel._table._model
    return model.headerData(model._columns.index("depth_pA"), Qt.Horizontal)


def _summary_rows(window) -> list[str]:
    table = window._analysis_panel._stats.summary_table
    return [table.verticalHeaderItem(i).text() for i in range(table.rowCount())]


def _reject_one(window, qtbot) -> None:
    """A curation step, which fills the Summary again."""
    window._analysis_panel.set_event_accepted(int(_table(window)["event_id"].iloc[0]), False)
    qtbot.wait(60)


def _inspector(window, qtbot):
    window._open_event_inspector()
    inspector = window._event_inspector
    inspector.show_event(int(_table(window)["event_id"].iloc[1]))
    qtbot.wait(40)
    return inspector


def _line(inspector, start: str) -> str:
    text = inspector._readout.text()
    return next(line for line in text.splitlines() if line.startswith(start))


def _said(line: str) -> str:
    """The unit a readout line states after its number ("" for a bare number)."""
    words = line.replace("⚠", "").split()
    return words[-1] if words[-1].isalpha() else ""


def _caption(window, qtbot) -> str:
    window._act_event_gallery.trigger()
    gallery = window._event_gallery
    gallery.set_sort("Depth (deepest first)")
    qtbot.wait(40)
    return gallery.caption_for(_table(window).iloc[1])


def _waveforms(window, qtbot):
    window._act_event_plots.trigger()
    qtbot.wait(100)
    page = window._event_plot_window
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.waitUntil(lambda: page._density_counts is not None, timeout=30_000)
    return page


def _distribution_details(window, qtbot) -> str:
    window._act_plots.trigger()
    qtbot.wait(100)
    plots = window._plots_window
    plots.set_histogram_column("depth_pA")
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.wait(300)
    return plots.details_text()


def _step_to_gain(window, qtbot, action, doc_id: str, gain: float) -> None:
    """Edit ▸ Undo or Redo until the channel has ``gain`` (the edit can carry more than one
    step, which is not what this file is about)."""
    for _ in range(4):
        if window._session.calibration(doc_id, 0).gain == gain:
            break
        action.trigger()
        qtbot.wait(80)
    assert window._session.calibration(doc_id, 0).gain == gain


def test_a_unit_declared_after_detection_names_the_table_after_a_gain_edit(window, qtbot,
                                                                           tmp_path):
    doc_id = _open_and_detect(window, qtbot, tmp_path, "")
    assert _header(window) == "Median depth (units unknown)"
    _calibrate(window, qtbot, "1", "pA")          # a label alone: the numbers are these
    assert _header(window) == "Median depth (pA)"
    _calibrate(window, qtbot, "0.001", "nA")
    assert _header(window) == "Median depth (pA) ⚠"
    _step_to_gain(window, qtbot, window._act_undo, doc_id, 1.0)
    assert _header(window) == "Median depth (pA)"
    _step_to_gain(window, qtbot, window._act_redo, doc_id, 0.001)
    assert _header(window) == "Median depth (pA) ⚠"

    _reject_one(window, qtbot)
    assert "median depth (pA, accepted)" in _summary_rows(window)
    assert _said(_line(_inspector(window, qtbot), "median depth")) == "pA"
    assert _caption(window, qtbot).endswith("pA")
    assert "Units of" not in _distribution_details(window, qtbot)


def test_the_table_keeps_its_unit_beside_a_trace_in_the_new_one(window, qtbot, tmp_path):
    _open_and_detect(window, qtbot, tmp_path, "nA", 1e-3)
    amplitude = _inspector(window, qtbot)._amplitude
    amplitude.method.setCurrentIndex(amplitude.method.findData("manual"))
    _calibrate(window, qtbot, "1000", "pA")
    assert _header(window) == "Median depth (nA) ⚠"

    inspector = _inspector(window, qtbot)
    assert _said(_line(inspector, "median depth")) == "nA"
    assert _said(_line(inspector, "baseline")) == "nA"
    title = inspector._event_title(_table(window).iloc[1])
    assert " nA" in title and " pA" not in title
    assert inspector._plot.getAxis("left").labelUnits == "pA"       # the live trace
    # The manual level box reads the stored depth's level while the table is stale.
    assert inspector._amplitude.level.suffix() == " nA"

    assert _caption(window, qtbot).endswith("nA")

    page = _waveforms(window, qtbot)
    assert page._density_main.getAxis("left").labelText == "Median depth (nA)"
    target = tmp_path / "density.csv"
    page.export_data(str(target))
    data = pd.read_csv(target, keep_default_na=False)
    assert set(data["source_units"]) == {"nA"}
    assert set(data["y_left_display_unit"]) == {"nA"}
    page.set_view("Ensemble")
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.waitUntil(lambda: page._ensemble is not None, timeout=30_000)
    assert page._ensemble_plot.getAxis("left").labelText == "Current (pA)"
    # ECD integrates that trace against the table's baselines: it has no one unit.
    page.set_view("Density")
    page.set_y_metric("ecd")
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.wait(100)
    assert page._density_main.getAxis("left").labelText == "ECD (mixed units)"

    _reject_one(window, qtbot)
    rows = _summary_rows(window)
    assert "median depth (nA, accepted)" in rows
    assert "noise RMS (nA, whole recording)" in rows
    assert not [row for row in rows if "pA" in row]


def test_a_table_measured_before_any_unit_is_not_named_by_a_later_one(window, qtbot, tmp_path):
    _open_and_detect(window, qtbot, tmp_path, "")
    _calibrate(window, qtbot, "0.001", "nA")      # one step: the gain and its unit together
    assert _header(window) == "Median depth (units unknown) ⚠"
    assert _said(_line(_inspector(window, qtbot), "median depth")) == ""
    _reject_one(window, qtbot)
    assert "median depth (units unknown, accepted)" in _summary_rows(window)
    details = _distribution_details(window, qtbot)
    assert ("Units of depth_pA unknown: these values were measured before a unit was "
            "declared, and a new detection names them.") in details
    assert "declares none" not in details
    _detect(window, qtbot)
    assert _header(window) == "Median depth (nA)"


@pytest.mark.parametrize("saved_by", ["this version", "an earlier version"])
def test_after_save_and_reopen_a_stale_table_keeps_its_unit(window, qtbot, tmp_path, saved_by):
    source = tmp_path / "recording.csv"
    pd.DataFrame({"time": np.arange(N) / FS,
                  "current": _signal(1.0).astype(np.float64)}).to_csv(source, index=False)
    window.open_paths([str(source)])
    qtbot.waitUntil(lambda: len(window._session.documents()) == 1
                    and window._active_open is None and not window._open_queue,
                    timeout=30_000)
    doc_id = window._session.documents()[0].doc_id
    window._on_selection(doc_id, 0)
    session = window._session
    # In memory only, so the reopened channel starts from its defaults.
    session.set_calibration(doc_id, 0, replace(session.calibration(doc_id, 0), target_units="pA"),
                            write_sidecar=False)
    _detect(window, qtbot)
    session.set_calibration(doc_id, 0, replace(session.calibration(doc_id, 0), gain=2.0,
                                               target_units="nA"), write_sidecar=False)
    qtbot.wait(80)
    assert _header(window) == "Median depth (pA) ⚠"
    _waveforms(window, qtbot)
    project = tmp_path / "kept.nanoscope"
    assert window._write_project(str(project))
    if saved_by == "an earlier version":        # it saved no unit but the run's own stamp
        state = load_project(project)
        del state.workspace.extra[WORKSPACE_KEY]
        save_project(project, state)

    again = MainWindow()
    qtbot.addWidget(again)
    try:
        with qtbot.waitSignal(again.projectRestored, timeout=60_000):
            again._open_project(str(project))
        qtbot.wait(100)
        restored = again._session.documents()[0].doc_id
        again._on_selection(restored, 0)
        qtbot.wait(60)
        assert _header(again) == "Median depth (pA) ⚠"
        assert _said(_line(_inspector(again, qtbot), "median depth")) == "pA"
        again._act_event_plots.trigger()
        qtbot.wait(200)
        axis = again._event_plot_window._density_main.getAxis("left")
        assert axis.labelText == "Median depth (pA)"      # the saved figure's depths
        # The unit comes from the project, or else from the run's stamp: never from the
        # channel's opening defaults, which are replaced before the tables are back.
        remembered = again._session.unit_label_under(restored, 0, (1.0, 0.0))
        assert remembered == ("pA" if saved_by == "this version" else None)
    finally:
        _finish(again)


def _reset_calibration(window, qtbot) -> None:
    """Reset to default in the Calibration panel, its sidecar question answered yes."""
    panel = window._calibration_panel
    panel._confirm_sidecar_removal = lambda *args, **kwargs: True
    panel._reset()
    qtbot.wait(80)


def _assert_named(window, qtbot, unit: str) -> None:
    """The Events header, the inspector, the gallery and the Summary say ``unit``."""
    assert _header(window).startswith(f"Median depth ({unit})")
    assert _said(_line(_inspector(window, qtbot), "median depth")) == unit
    assert _caption(window, qtbot).endswith(unit)
    assert f"median depth ({unit}, accepted)" in _summary_rows(window)


def test_undo_and_redo_put_back_the_name_a_stale_table_had(window, qtbot, tmp_path):
    doc_id = _open_and_detect(window, qtbot, tmp_path, "")
    _calibrate(window, qtbot, "1", "pA")
    _detect(window, qtbot)
    _calibrate(window, qtbot, "0.001", "nA")
    _calibrate(window, qtbot, "1", "nA")            # a slip: the unit box still says nA
    _assert_named(window, qtbot, "nA")
    _step_to_gain(window, qtbot, window._act_undo, doc_id, 0.001)
    _assert_named(window, qtbot, "pA")
    _step_to_gain(window, qtbot, window._act_redo, doc_id, 1.0)
    _assert_named(window, qtbot, "nA")


def test_undo_of_a_reset_names_the_table_as_it_was(window, qtbot, tmp_path):
    doc_id = _open_and_detect(window, qtbot, tmp_path, "")
    _calibrate(window, qtbot, "1", "pA")
    _detect(window, qtbot)
    _calibrate(window, qtbot, "2", "pA")
    _reset_calibration(window, qtbot)
    assert _header(window) == "Median depth (units unknown)"     # no unit declared now
    _step_to_gain(window, qtbot, window._act_undo, doc_id, 2.0)
    assert _header(window) == "Median depth (pA) ⚠"
    _assert_named(window, qtbot, "pA")
    assert "Units of" not in _distribution_details(window, qtbot)


def test_a_unit_withdrawn_after_the_run_still_names_its_numbers(window, qtbot, tmp_path):
    """Declared pA, detected, the declaration reset, then a gain edit: the run was in pA."""
    _open_and_detect(window, qtbot, tmp_path, "")
    _calibrate(window, qtbot, "1", "pA")
    _detect(window, qtbot)
    _reset_calibration(window, qtbot)
    assert _header(window) == "Median depth (units unknown)"
    _calibrate(window, qtbot, "2", "pA")
    assert _header(window) == "Median depth (pA) ⚠"
    assert "Units of" not in _distribution_details(window, qtbot)


def test_a_manual_table_measured_before_any_unit_is_not_named_pa(window, qtbot, tmp_path):
    """A Manual table is stamped "pA" whether or not the recording declared it."""
    doc_id = _open_and_detect(window, qtbot, tmp_path, "")
    panel = window._analysis_panel
    selector = panel._result_selector
    selector.setCurrentIndex(selector.findData("detect.manual"))
    qtbot.wait(60)
    assert panel.add_manual_event(doc_id, 0, 500, 700).ok
    qtbot.wait(60)
    assert panel.current_detection().module_id == "detect.manual"
    assert _header(window) == "Median depth (units unknown)"
    _calibrate(window, qtbot, "0.001", "nA")
    assert _header(window) == "Median depth (units unknown) ⚠"


@pytest.mark.parametrize("declared, corrected", [("pA", "nA"), ("", "pA")])
def test_a_saved_waveform_figure_is_named_as_it_was_saved(window, qtbot, tmp_path, declared,
                                                          corrected):
    """The label was corrected, or first declared, after the run, so the run's stamp says
    something else than the figure did."""
    source = tmp_path / "recording.csv"
    pd.DataFrame({"time": np.arange(N) / FS,
                  "current": _signal(1.0).astype(np.float64)}).to_csv(source, index=False)
    window.open_paths([str(source)])
    qtbot.waitUntil(lambda: len(window._session.documents()) == 1
                    and window._active_open is None and not window._open_queue,
                    timeout=30_000)
    doc_id = window._session.documents()[0].doc_id
    window._on_selection(doc_id, 0)
    if declared:
        _calibrate(window, qtbot, "1", declared)
    _detect(window, qtbot)
    _calibrate(window, qtbot, "1", corrected)
    page = _waveforms(window, qtbot)
    said = f"Median depth ({corrected})"
    assert page._density_main.getAxis("left").labelText == said
    _calibrate(window, qtbot, "1000", "zA")          # the figure is not updated
    assert page._density_main.getAxis("left").labelText == said
    project = tmp_path / "kept.nanoscope"
    assert window._write_project(str(project))

    again = MainWindow()
    qtbot.addWidget(again)
    try:
        with qtbot.waitSignal(again.projectRestored, timeout=60_000):
            again._open_project(str(project))
        qtbot.wait(100)
        again._on_selection(again._session.documents()[0].doc_id, 0)
        again._act_event_plots.trigger()
        qtbot.wait(200)
        page = again._event_plot_window
        assert page._density_main.getAxis("left").labelText == said
        target = tmp_path / "density.csv"
        page.export_data(str(target))
        data = pd.read_csv(target, keep_default_na=False)
        assert set(data["source_units"]) == {corrected}
        assert set(data["y_left_display_unit"]) == {corrected}
    finally:
        _finish(again)


def test_a_figure_saved_without_its_depths_unit_asks_the_stored_table(window, qtbot, tmp_path):
    _open_and_detect(window, qtbot, tmp_path, "nA", 1e-3)
    page = _waveforms(window, qtbot)
    _calibrate(window, qtbot, "1000", "pA")
    artifact = capture_event_plots(page)
    payload = dict(artifact.payload)
    assert payload.pop("table_units") == "nA"
    payload["units"] = "pA"
    assert not restore_event_plots(page, replace(artifact, payload=payload)).skipped
    assert page._density_main.getAxis("left").labelText == "Median depth (nA)"
    assert page._ensemble_plot.getAxis("left").labelText == "Current (pA)", "drawn at the new gain"
    assert page._metric_label(event_plot_panel._M_ECD) == "ECD (mixed units)"


@pytest.mark.parametrize("declared, unit, ecd", [
    ("nA", "nA", "ECD (nA·s)"), ("", "units unknown", "ECD (units unknown)")])
def test_an_older_figure_drawn_before_a_unit_was_declared_has_one_unit(
        window, qtbot, tmp_path, declared, unit, ecd):
    """An older version wrote pA on the figure of a recording that declares no unit. Reopened, its
    depths took the unit declared since while its trace kept pA, and its ECD read "mixed units"."""
    _open_and_detect(window, qtbot, tmp_path, "")
    page = _waveforms(window, qtbot)
    artifact = capture_event_plots(page)
    payload = {k: v for k, v in artifact.payload.items() if k != "table_units"} | {"units": "pA"}
    if declared:
        _calibrate(window, qtbot, "1", declared)

    assert not restore_event_plots(page, replace(artifact, payload=payload)).skipped

    assert page._density_main.getAxis("left").labelText == f"Median depth ({unit})"
    assert page._ensemble_plot.getAxis("left").labelText == f"Current ({unit})"
    assert page._metric_label(event_plot_panel._M_ECD) == ecd


def _fragmented() -> np.ndarray:
    """The signal with one translocation in two pieces 0.4 ms apart, for Merge all to join."""
    x = _signal(1.0).copy()
    x[146_000:146_200] -= 30.0
    x[146_220:146_500] -= 30.0
    return x


def test_a_table_on_an_old_calibration_takes_no_row_measured_now(window, qtbot, tmp_path):
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "recording.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc_id = window._session.add_document(TraceDocument(meta=meta, channels=(_fragmented(),)))
    window._create_default_layers(window._session.document(doc_id))
    window._on_selection(doc_id, 0)
    _detect(window, qtbot)
    panel = window._analysis_panel
    selector = panel._result_selector
    _calibrate(window, qtbot, "0.001", "nA")
    said = ("Calibration changed since this detection ran — the blockade depths and ECDs are "
            "computed against the old gain/offset and are now stale.")
    assert panel._stale.message() == said
    before = _table(window).copy(deep=True)

    def unchanged(outcome: str) -> None:
        pd.testing.assert_frame_equal(_table(window), before)
        status = window.statusBar().currentMessage()
        assert status == f"{outcome} {said} Re-run detection first.", status

    out = panel.add_manual_event(doc_id, 0, 500, 700)
    qtbot.wait(40)
    assert not out.ok
    unchanged("Nothing was added.")
    assert "Re-run detection first." in panel.fit_context(doc_id, 0)     # the Measure preview

    inspector = _inspector(window, qtbot)
    row = before.iloc[1]
    xs = window._session.x_axis(doc_id).values
    window.statusBar().clearMessage()
    inspector._region.setRegion((float(xs[int(row["start_idx"])]),
                                 float(xs[int(row["end_idx"]) + 25])))
    inspector._region.sigRegionChangeFinished.emit(inspector._region)
    qtbot.wait(40)
    unchanged("The event's bounds were not changed.")

    window.statusBar().clearMessage()
    panel.merge_controls.set_window_s(5e-3)
    panel.merge_controls.merge_all_btn.click()
    qtbot.waitUntil(lambda: panel._pending is None and panel._merge_job is None, timeout=30_000)
    qtbot.wait(40)
    unchanged("Nothing was merged.")

    # A Manual table made now is on the new gain, so its row cannot be copied across either.
    selector.setCurrentIndex(selector.findData("detect.manual"))
    qtbot.wait(60)
    assert panel.add_manual_event(doc_id, 0, 500, 700).ok
    qtbot.wait(60)
    window.statusBar().clearMessage()
    assert panel.copy_hand_made_events("detect.schmitt") is None
    qtbot.wait(40)
    selector.setCurrentIndex(selector.findData("detect.schmitt"))
    qtbot.wait(60)
    pd.testing.assert_frame_equal(_table(window), before)

    _detect(window, qtbot)                          # the way forward the sentence names
    n = len(_table(window))
    assert panel.add_manual_event(doc_id, 0, 500, 700).ok
    assert len(_table(window)) == n + 1
    assert _table(window)["depth_pA"].abs().median() < 1.0          # one gain, in nA


def test_closing_a_recording_drops_the_units_it_was_shown_in(window, qtbot, tmp_path):
    doc_id = _open_and_detect(window, qtbot, tmp_path, "pA")
    _calibrate(window, qtbot, "2", "nA")
    assert window._session.unit_label_under(doc_id, 0, (1.0, 0.0)) == "pA"
    assert window._session.unit_label_under(doc_id, 0, (2.0, 0.0)) == "nA"
    window._session.close_document(doc_id)
    assert window._session.unit_label_under(doc_id, 0, (1.0, 0.0)) is None
    assert window._session.unit_label_under(doc_id, 0, (2.0, 0.0)) is None
