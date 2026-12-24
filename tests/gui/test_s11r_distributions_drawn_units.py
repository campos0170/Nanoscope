"""Units of drawn, exported and reopened Distributions figures follow Calibration.

A recording's unit can be set or corrected after detection. The figure of its table, live or
reopened from a project, names that unit (the numbers are the same) and keeps the run's unit only
for numbers measured under another gain. Synthetic data only."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from nanoscope.analysis import modules
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.plots_panel import PlotsWindow

FS = 100_000.0
N = 150_000


def _write_csv(path, *, scale: float = 1.0, seed: int = 1, upward: bool = False):
    rng = np.random.default_rng(seed)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    starts = np.linspace(4_000, N - 6_000, 60).astype(int)
    dwell = np.clip((rng.exponential(0.002, 60) + 0.0006) * FS, 60, 1500).astype(int)
    for start, samples in zip(starts, dwell):
        x[start:start + samples] -= 30.0 * (1 + 0.1 * rng.standard_normal())
    if upward:      # Curve fit's Apply refuses a trace with no upward pulse at all
        for start in (9_500, 60_250, 100_300):
            x[start:start + 150] += 25.0
    pd.DataFrame({"time": np.arange(N) / FS, "current": x * scale}).to_csv(path, index=False, encoding="utf-8")
    return path


def _stop(w):
    w._analysis_controller.abort()
    w._controller.abort()
    w._batch_controller.abort()
    w._dirty = False


@pytest.fixture
def windows(qapp, qtbot):
    modules.register_all()
    made: list[MainWindow] = []

    def make() -> MainWindow:
        w = MainWindow(recovery_enabled=False)
        qtbot.addWidget(w)
        made.append(w)
        return w

    yield make
    for w in made:
        _stop(w)


def _open_detect(w, qtbot, path, units=None) -> str:
    """Open a recording, declare ``units`` in Calibration when given, and detect."""
    with qtbot.waitSignal(w._session.documentOpened, timeout=60_000):
        w.open_paths([str(path)])
    qtbot.wait(100)
    doc_id = w._session.doc_id_for_source(str(path.resolve()))
    if units is not None:
        _calibrate(w, doc_id, target_units=units)
    _detect(w, qtbot, doc_id)
    return doc_id


def _detect(w, qtbot, doc_id):
    w._on_selection(doc_id, 0)
    with qtbot.waitSignal(w._analysis_controller.finished, timeout=60_000):
        w._analysis_panel.trigger_detection()
    qtbot.wait(60)


def _calibrate(w, doc_id, **fields):
    w._session.set_calibration(doc_id, 0, replace(w._session.calibration(doc_id, 0), **fields))


def _update(w, qtbot):
    w._analysis_explorer.toolbar().update_action.trigger()
    qtbot.wait(200)


def _distributions(w, qtbot, column="depth_pA"):
    w._act_plots.trigger()
    qtbot.wait(100)
    page = w._plots_window
    page.set_histogram_column(column)
    _update(w, qtbot)
    return page


def _table(w, doc_id):
    return w._session.results.get(doc_id, 0, "detect.schmitt").payload.df


def _save_and_reopen(w, qtbot, windows, project):
    assert w._write_project(str(project))
    _stop(w)
    return _reopen(qtbot, windows, project)


def _reopen(qtbot, windows, project):
    again = windows()
    with qtbot.waitSignal(again.projectRestored, timeout=60_000):
        again._open_project(str(project))
    qtbot.wait(200)
    again._act_plots.trigger()
    qtbot.wait(200)
    owner = again._figure_workspace
    return again, owner.page(owner.most_recent("distributions"))


def _exported(page, tmp_path, column="depth_pA"):
    """The exported CSV, and the units its x values are in."""
    target = tmp_path / "plot.csv"
    assert page.export_data(str(target)) is not None
    data = pd.read_csv(target, keep_default_na=False, encoding="utf-8")
    return data, set(data["bin_left_display_unit"]) | set(data[f"{column}_display_unit"])


def _texts(combo):
    return [combo.itemText(i) for i in range(combo.count())]


def _tick(page, *names):
    for i in range(page._source_list.count()):
        item = page._source_list.item(i)
        on = any(n in item.text() for n in names)
        item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)


# -- a saved and reopened figure draws a copy of the rows -----------------------------------------

@pytest.mark.parametrize("before, now", [(None, "nA"), (None, "pA"), ("nA", "pA"), (None, None)])
def test_a_reopened_figure_names_the_unit_calibration_has(windows, qtbot, tmp_path, before, now):
    w = windows()
    doc_id = _open_detect(w, qtbot, _write_csv(tmp_path / "pore.csv"), before)
    if now is not None:
        _calibrate(w, doc_id, target_units=now)
    unit = now or ""
    page = _distributions(w, qtbot)
    assert _exported(page, tmp_path)[1] == {unit}
    again, page = _save_and_reopen(w, qtbot, windows, tmp_path / "s.nanoscope")
    assert _exported(page, tmp_path)[1] == {unit}
    assert ("declares none" in page.details_text()) == (now is None)
    name = f"Median depth ({unit or 'units unknown'})"
    assert name in _texts(page._hist_col)
    assert page._range_labels["xmin"].text() == (f"X min ({unit})" if unit else "X min")


def test_a_unit_set_after_the_figure_was_saved_reaches_it(windows, qtbot, tmp_path):
    w = windows()
    path = _write_csv(tmp_path / "pore.csv")
    _open_detect(w, qtbot, path)
    _distributions(w, qtbot)
    again, page = _save_and_reopen(w, qtbot, windows, tmp_path / "s.nanoscope")
    assert _exported(page, tmp_path)[1] == {""}
    _calibrate(again, again._session.doc_id_for_source(str(path.resolve())), target_units="nA")
    _update(again, qtbot)
    assert _exported(page, tmp_path)[1] == {"nA"}
    assert "Median depth (nA)" in _texts(page._hist_col)


def test_a_unit_survives_a_rejected_event_and_its_undo(windows, qtbot, tmp_path):
    w = windows()
    doc_id = _open_detect(w, qtbot, _write_csv(tmp_path / "pore.csv"))
    _calibrate(w, doc_id, target_units="nA")
    page = _distributions(w, qtbot)

    def table():
        return w._session.results.get(doc_id, 0, "detect.schmitt").payload.df

    w._analysis_panel.set_event_accepted(3, False)
    qtbot.wait(200)
    assert not table()["accepted"].all()
    assert _exported(page, tmp_path)[1] == {"nA"}
    for _press in range(3):                       # the figure's own step first, then the reject
        w._act_undo.trigger()
        qtbot.wait(300)
        assert _exported(page, tmp_path)[1] == {"nA"}
        if table()["accepted"].all():
            break
    assert table()["accepted"].all()
    assert page.sources()[0].df is not table()     # the figure still draws the rows it took
    page._bins.setValue(page._bins.value() + 3)
    qtbot.wait(300)
    assert _exported(page, tmp_path)[1] == {"nA"}


# -- numbers measured before a gain edit keep the unit they are in --------------------------------

@pytest.mark.parametrize("door", ["live", "reopened"])
def test_numbers_measured_under_another_gain_keep_their_unit(windows, qtbot, tmp_path, door):
    w = windows()
    path = _write_csv(tmp_path / "pore.csv")
    doc_id = _open_detect(w, qtbot, path, "nA")
    page = _distributions(w, qtbot)
    before, units = _exported(page, tmp_path)
    assert units == {"nA"}
    _calibrate(w, doc_id, gain=1000.0, target_units="pA")
    _update(w, qtbot)
    data, units = _exported(page, tmp_path)
    assert units == {"nA"}                                    # the rows did not move
    np.testing.assert_allclose(data["bin_left"].astype(float), before["bin_left"].astype(float))
    if door == "reopened":
        w, page = _save_and_reopen(w, qtbot, windows, tmp_path / "s.nanoscope")
        assert _exported(page, tmp_path)[1] == {"nA"}
        doc_id = w._session.doc_id_for_source(str(path.resolve()))
    _detect(w, qtbot, doc_id)        # measured again at the new gain; the figure awaits Update plot
    assert _exported(page, tmp_path)[1] == {"nA"}
    _update(w, qtbot)
    data, units = _exported(page, tmp_path)
    assert units == {"pA"}
    assert data["bin_left"].astype(float).median() > 100 * before["bin_left"].astype(float).median()


@pytest.mark.parametrize("before, now", [(None, "nA"), ("nA", "pA")])
@pytest.mark.parametrize("door", ["undo", "reopened"])
def test_a_copy_is_named_as_the_events_table_is_after_a_gain_edit(
        windows, qtbot, tmp_path, door, before, now):
    """The unit was set after the detection, so the run's own stamp does not name it."""
    w = windows()
    path = _write_csv(tmp_path / "pore.csv")
    doc_id = _open_detect(w, qtbot, path, before)
    _calibrate(w, doc_id, target_units=now)
    page = _distributions(w, qtbot)
    if door == "undo":
        w._analysis_panel.set_event_accepted(3, False)
        qtbot.wait(200)
        for _press in range(3):                   # the figure's own step first, then the reject
            w._act_undo.trigger()
            qtbot.wait(300)
            if _table(w, doc_id)["accepted"].all():
                break
        assert _table(w, doc_id)["accepted"].all()
    else:
        w, page = _save_and_reopen(w, qtbot, windows, tmp_path / "s.nanoscope")
        doc_id = w._session.doc_id_for_source(str(path.resolve()))
        w._on_selection(doc_id, 0)
    assert page.sources()[0].df is not _table(w, doc_id)      # the figure draws a copy of the rows
    _calibrate(w, doc_id, gain=1000.0)
    page._bins.setValue(page._bins.value() + 3)
    qtbot.wait(300)
    model = w._analysis_panel._table._model
    names = [str(model.headerData(c, Qt.Orientation.Horizontal)) for c in range(model.columnCount())]
    assert [n for n in names if n.startswith(f"Median depth ({now})")], names
    assert _exported(page, tmp_path)[1] == {now}
    assert f"Median depth ({now})" in _texts(page._hist_col)


@pytest.mark.parametrize("gone", ["closed", "missing"])
def test_a_figure_keeps_its_unit_once_the_recording_is_gone(windows, qtbot, tmp_path, gone):
    """The run is stamped pA, the unit corrected to nA, and the figure drawn in nA."""
    w = windows()
    path = _write_csv(tmp_path / "pore.csv", scale=0.001)
    doc_id = _open_detect(w, qtbot, path, "pA")
    _calibrate(w, doc_id, target_units="nA")
    page = _distributions(w, qtbot)
    before, units = _exported(page, tmp_path)
    assert units == {"nA"}
    if gone == "closed":
        with qtbot.waitSignal(w._session.documentOpened, timeout=60_000):
            w.open_paths([str(_write_csv(tmp_path / "other.csv", scale=0.001, seed=4))])
        w._session.close_document(doc_id)
        qtbot.wait(150)
    else:
        assert w._write_project(str(tmp_path / "s.nanoscope"))
        _stop(w)
        path.rename(tmp_path / "gone.bak")
        w, page = _reopen(qtbot, windows, tmp_path / "s.nanoscope")
    page._bins.setValue(page._bins.value() + 3)
    qtbot.wait(300)
    data, units = _exported(page, tmp_path)
    assert data["bin_left"].astype(float).iloc[0] == before["bin_left"].astype(float).iloc[0]
    assert units == {"nA"}
    assert "Median depth (nA)" in _texts(page._hist_col)


@pytest.mark.parametrize("then", ["gain put back", "detected again"])
def test_an_older_versions_figure_keeps_its_unit(windows, qtbot, tmp_path, monkeypatch, then):
    """It was saved with the gain that was live, not the one its numbers were measured under."""
    w = windows()
    path = _write_csv(tmp_path / "pore.csv", scale=0.001)
    with monkeypatch.context() as older:
        older.setattr(PlotsWindow, "_with_measured_gain", lambda self, src: src)
        older.setattr(PlotsWindow, "_units_of_source", lambda self, src: None)
        doc_id = _open_detect(w, qtbot, path, "nA")
        _distributions(w, qtbot)
        _calibrate(w, doc_id, gain=1000.0, target_units="pA")
        _update(w, qtbot)
        assert w._write_project(str(tmp_path / "s.nanoscope"))
        _stop(w)
    w, page = _reopen(qtbot, windows, tmp_path / "s.nanoscope")
    assert _exported(page, tmp_path)[1] == {"nA"}
    doc_id = w._session.doc_id_for_source(str(path.resolve()))
    if then == "gain put back":
        _calibrate(w, doc_id, gain=1.0, target_units="nA")
    else:
        _detect(w, qtbot, doc_id)
    page._bins.setValue(page._bins.value() + 3)
    qtbot.wait(300)
    data, units = _exported(page, tmp_path)
    assert data["bin_left"].astype(float).abs().max() < 1       # still the numbers in nA
    assert units == {"nA"}


def test_update_plot_keeps_a_reopened_figure_saved_after_a_gain_edit(windows, qtbot, tmp_path):
    """Nothing was detected again, so there is no new table to install and the PCA stays."""
    w = windows()
    doc_id = _open_detect(w, qtbot, _write_csv(tmp_path / "pore.csv"), "nA")
    w._act_plots.trigger()
    qtbot.wait(100)
    page = w._plots_window
    page.set_plot_type("PCA")
    page.set_feature_selection(["snr", "depth_pA", "dwell_s"])
    _update(w, qtbot)
    _calibrate(w, doc_id, gain=1000.0, target_units="pA")
    _update(w, qtbot)
    page.run_pca()
    qtbot.wait(300)
    assert page._pca_result is not None
    again, page = _save_and_reopen(w, qtbot, windows, tmp_path / "s.nanoscope")
    assert page._pca_result is not None
    _update(again, qtbot)
    assert page._pca_result is not None and "PCA on" in page.details_text()


# -- an export describes what is drawn, whatever is ticked since ----------------------------------

def test_the_export_states_the_unit_of_the_drawn_recordings(windows, qtbot, tmp_path):
    w = windows()
    for name, unit, scale, seed in (("nano", "nA", 0.001, 2), ("pico", "pA", 1.0, 1)):
        path = _write_csv(tmp_path / f"{name}.csv", scale=scale, seed=seed)
        _open_detect(w, qtbot, path, unit)
    page = _distributions(w, qtbot)
    _tick(page, "pico")
    _update(w, qtbot)
    assert _exported(page, tmp_path)[1] == {"pA"}
    for draft in (("nano",), ("nano", "pico")):       # ticked, Update plot not pressed
        _tick(page, *draft)
        qtbot.wait(100)
        assert _exported(page, tmp_path)[1] == {"pA"}, draft
    _update(w, qtbot)
    assert _exported(page, tmp_path)[1] == {"mixed units"}
    _tick(page, "pico")
    qtbot.wait(100)
    assert _exported(page, tmp_path)[1] == {"mixed units"}
    _again, page = _save_and_reopen(w, qtbot, windows, tmp_path / "s.nanoscope")
    assert _exported(page, tmp_path)[1] == {"mixed units"}


# -- a fit kept from an earlier draw is not replayed under another unit ---------------------------

def _fit_text(page, qtbot):
    """The fit's label and the estimate and interval lines of Details, once nothing is pending."""
    qtbot.wait(100)
    qtbot.waitUntil(lambda: not page._pending_notes and not page._inflight_notes
                    and page._fit_label_item is not None, timeout=90_000)
    lines = [line.strip() for line in page.details_text().splitlines()
             if line.strip().startswith(("τ", "θ", "k =", "95% CI"))]
    return [page._fit_label_item.plain_text(), *lines]


@pytest.mark.parametrize("model", ["exponential", "exponential + gamma (bimodal)"])
def test_a_corrected_unit_reaches_the_fit_text(windows, qtbot, tmp_path, model):
    w = windows()
    doc_id = _open_detect(w, qtbot, _write_csv(tmp_path / "pore.csv"))
    _calibrate(w, doc_id, target_units="nA")                  # typed by mistake
    page = _distributions(w, qtbot, "ecd_pA_s")
    page.set_fit(model)
    before = _fit_text(page, qtbot)
    assert any("nA·s" in line for line in before), before
    def fits():
        kinds = ("fullfit", "expgammafit", "ci-expgamma")
        return sum(key[0] in kinds for key in page._note_cache)

    kept = fits()
    page._bins.setValue(page._bins.value() + 3)               # same unit: nothing is fitted again
    qtbot.wait(300)
    assert fits() == kept
    page._bins.setValue(page._bins.value() - 3)
    _calibrate(w, doc_id, target_units="pA")                  # corrected
    _update(w, qtbot)
    after = _fit_text(page, qtbot)
    assert not [line for line in after if "nA" in line], after
    assert after == [line.replace("nA", "pA") for line in before]       # the same numbers


# -- the pickers and range boxes name the unit after Update plot ----------------------------------

@pytest.mark.parametrize("before, now", [(None, "pA"), (None, "nA"), ("nA", "pA")])
def test_pickers_name_a_unit_set_after_the_plot(windows, qtbot, tmp_path, before, now):
    w = windows()
    doc_id = _open_detect(w, qtbot, _write_csv(tmp_path / "pore.csv"), before)
    page = _distributions(w, qtbot)
    page.set_feature_selection(["snr", "depth_pA"])
    page._range_edits["xmin"].setText("5")
    page._range_edits["xmax"].setText("60")
    page._apply_axis_range()
    chosen = page.feature_selection()
    manual = page._manual_x
    features = page._features.keys()
    columns = [c.currentText() for c in (page._hist_col, page._scatter_x, page._scatter_y,
                                         page._kde_x, page._kde_y, page._heatmap_x, page._heatmap_y)]
    _calibrate(w, doc_id, target_units=now)
    _update(w, qtbot)
    name = f"Median depth ({now})"
    combos = (page._hist_col, page._scatter_x, page._scatter_y,
              page._kde_x, page._kde_y, page._heatmap_x, page._heatmap_y)
    for combo in combos:
        assert name in _texts(combo), _texts(combo)
    labels = [page._features.model.item(i).text() for i in range(page._features.model.rowCount())]
    assert name in labels, labels
    assert [c.currentText() for c in combos] == columns
    assert page.feature_selection() == chosen and page._features.keys() == features
    assert page._manual_x == manual and page._range_edits["xmin"].text() == "5"
    assert page._range_labels["xmin"].text() == f"X min ({now})"
    assert not page._stale
    owner = w._figure_workspace
    assert owner.get(owner.current_id()).spec.result.status == "current"


# -- after a reopen the pickers name the ticked recording, as before the save ---------------------

@pytest.mark.parametrize("plotted", [True, False])
def test_reopened_pickers_name_the_ticked_recording(windows, qtbot, tmp_path, plotted):
    """Ticks moved since the last draw (or nothing drawn yet) are restored without a draw."""
    w = windows()
    for name, unit, scale, seed in (("nano", "nA", 0.001, 2), ("pico", "pA", 1.0, 1)):
        _open_detect(w, qtbot, _write_csv(tmp_path / f"{name}.csv", scale=scale, seed=seed), unit)
    w._act_plots.trigger()
    qtbot.wait(100)
    page = w._plots_window
    page.set_histogram_column("depth_pA")
    _tick(page, "pico")
    if plotted:
        _update(w, qtbot)
    _tick(page, "nano")
    qtbot.wait(100)

    def named(page):
        return ([t for t in _texts(page._hist_col) if t.startswith("Median depth")],
                page._range_labels["xmin"].text())

    assert named(page) == (["Median depth (nA)"], "X min (nA)")
    _again, page = _save_and_reopen(w, qtbot, windows, tmp_path / "s.nanoscope")
    assert named(page) == (["Median depth (nA)"], "X min (nA)")


# -- an applied curve fit does not depend on the words for its units -------------------------------

def _scatter_page(w, qtbot):
    w._act_plots.trigger()
    qtbot.wait(100)
    page = w._plots_window
    page.set_plot_type("Scatter")
    page.set_scatter_columns("dwell_s", "depth_pA")
    _update(w, qtbot)
    return page


def _curve_fit(page, qtbot):
    """A linear fit run in the Curve fit dialog, not yet applied."""
    page.open_nonlinear_fit()
    dialog = page._nonlinear_controller().dialog
    dialog.model_combo.setCurrentIndex(dialog.model_combo.findData("linear"))
    dialog.start_fit()
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=30_000)
    return dialog


def _assert_named(page, unit, parameters):
    state = page.nonlinear_fit_state()
    assert state is not None, page.statusBar().currentMessage()
    assert state["result"]["parameters"] == parameters
    assert state["source"]["y_unit"] == unit and state["parameter_units"]["intercept"] == unit
    assert f" [{unit}] vs " in page.details_text()
    assert "Nonlinear fit cleared" not in page.statusBar().currentMessage()


@pytest.mark.parametrize("column, name, words", [
    ("depth_pA", "Median depth", "units unknown"),
    ("frac_depth", "Fractional depth ΔI/I₀", "unitless")])
def test_curve_fit_calls_an_undeclared_current_unknown(windows, qtbot, tmp_path, column, name, words):
    """A current has a unit also where the recording declares none; a ratio has none to declare."""
    w = windows()
    _open_detect(w, qtbot, _write_csv(tmp_path / "pore.csv", upward=True))
    page = _scatter_page(w, qtbot)
    page.set_scatter_columns("dwell_s", column)
    _update(w, qtbot)
    dialog = _curve_fit(page, qtbot)
    assert f"{name} [{words}]" in dialog.units.text(), dialog.units.text()
    tips = {dialog.parameters.item(i, 0).text(): dialog.parameters.item(i, 0).toolTip()
            for i in range(dialog.parameters.rowCount())}
    assert tips["intercept"] == f"Unit: {words}"
    dialog.apply_result()
    dialog.close()
    _update(w, qtbot)
    assert f"{name} [{words}] vs " in page.details_text()
    units = page.nonlinear_fit_state()["parameter_units"]
    slope = words if words == "units unknown" else f"{words}/s"
    assert units == {"slope": slope, "intercept": words}
    assert f"({words}); residual" in page._presentation_residual_note


@pytest.mark.parametrize("before, now, door", [
    ("nA", "pA", "live"), (None, "nA", "live"), (None, "nA", "reopened"), ("nA", "pA", "dialog")])
def test_a_unit_edit_keeps_the_curve_fit(windows, qtbot, tmp_path, before, now, door):
    w = windows()
    path = _write_csv(tmp_path / "pore.csv", upward=True)
    doc_id = _open_detect(w, qtbot, path, before)
    page = _scatter_page(w, qtbot)
    dialog = _curve_fit(page, qtbot)
    parameters = dict(dialog._result["result"]["parameters"])
    if door != "dialog":                      # "dialog": the fit waits for Apply until the end
        dialog.apply_result()
        dialog.close()
        _update(w, qtbot)
    if door == "reopened":
        w, page = _save_and_reopen(w, qtbot, windows, tmp_path / "s.nanoscope")
        doc_id = w._session.doc_id_for_source(str(path.resolve()))
    page.statusBar().clearMessage()
    _calibrate(w, doc_id, target_units=now)
    _update(w, qtbot)
    if door == "dialog":
        dialog.apply_result()
        dialog.close()
        qtbot.wait(100)
    _assert_named(page, now, parameters)


def test_other_plotted_values_still_clear_the_curve_fit(windows, qtbot, tmp_path):
    w = windows()
    doc_id = _open_detect(w, qtbot, _write_csv(tmp_path / "pore.csv", upward=True))
    page = _scatter_page(w, qtbot)
    dialog = _curve_fit(page, qtbot)
    dialog.apply_result()
    dialog.close()
    assert page.nonlinear_fit_state() is not None
    _calibrate(w, doc_id, target_units="nA")
    w._analysis_panel.set_event_accepted(3, False)      # one point fewer on the figure
    qtbot.wait(200)
    _update(w, qtbot)
    assert page.nonlinear_fit_state() is None
    assert "Nonlinear fit cleared" in page.statusBar().currentMessage()


# -- sentences about a table measured before the gain or unit was set ------------------------------

def _two_recordings(w, qtbot, tmp_path, gains=(None, None)):
    """Two recordings that declare no unit, detected (under ``gains`` when given), overlaid."""
    ids = []
    for name, seed, gain in zip(("a", "b"), (1, 2), gains):
        ids.append(_open_detect(w, qtbot, _write_csv(tmp_path / f"{name}.csv", seed=seed)))
        if gain is not None:
            _calibrate(w, ids[-1], gain=gain)
            _detect(w, qtbot, ids[-1])
    page = _distributions(w, qtbot)
    _tick(page, "a.csv", "b.csv")
    _update(w, qtbot)
    return ids, page


def test_details_say_the_tables_were_measured_before_the_gain_and_unit(windows, qtbot, tmp_path):
    w = windows()
    ids, page = _two_recordings(w, qtbot, tmp_path)
    assert "Units of depth_pA unknown: the recording declares none." in page.details_text()
    assert "The current gain is UNCALIBRATED" in page.details_text()

    _calibrate(w, ids[0], gain=2.0, target_units="pA")          # one recording only
    _update(w, qtbot)
    assert "Units of depth_pA unknown: the recording declares none." in page.details_text()

    _calibrate(w, ids[1], gain=2.0, target_units="pA")
    _update(w, qtbot)
    text = page.details_text()
    assert ("Units of depth_pA unknown: these values were measured before a unit was "
            "declared, and a new detection names them.") in text
    assert "The gain these numbers were measured under is uncalibrated" in text
    assert "declares none" not in text and "UNCALIBRATED" not in text

    for doc_id in ids:
        _detect(w, qtbot, doc_id)
    _update(w, qtbot)
    text = page.details_text()
    assert "unknown" not in text and "uncalibrated" not in text.lower(), text


def test_details_name_the_calibrations_the_numbers_were_measured_under(windows, qtbot, tmp_path):
    w = windows()
    ids, page = _two_recordings(w, qtbot, tmp_path, gains=(2.0, 3.0))
    assert "These recordings do NOT share a current calibration" in page.details_text()
    for doc_id in ids:
        _calibrate(w, doc_id, gain=4.0)
    _update(w, qtbot)
    text = page.details_text()
    assert "These numbers were measured under DIFFERENT current calibrations" in text
    assert "do NOT share" not in text


# -- the words are rewritten where they stand ------------------------------------------------------

def _click_feature(page, key, qtbot):
    feats = page._features
    row = next(i for i in range(feats.proxy.rowCount())
               if feats.proxy.index(i, 0).data(Qt.ItemDataRole.UserRole) == key)
    index = feats.proxy.index(row, 0)
    feats.view.scrollTo(index)
    QTest.mouseClick(feats.view.viewport(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, feats.view.visualRect(index).center())
    qtbot.wait(150)


def test_a_features_click_after_a_unit_edit_rewrites_the_rows(windows, qtbot, tmp_path):
    """The click redraws the PCA page and the redraw names the new unit while Qt is still
    delivering the clicked row's signal: rebuilding the list there deletes that row under Qt."""
    w = windows()
    doc_id = _open_detect(w, qtbot, _write_csv(tmp_path / "pore.csv"))
    w._act_plots.trigger()
    qtbot.wait(100)
    page = w._plots_window
    page.set_plot_type("PCA")
    page.set_feature_selection(["snr", "depth_pA", "dwell_s"])
    _update(w, qtbot)
    page.run_pca()
    qtbot.wait(300)
    rebuilt = []
    page._features.model.modelAboutToBeReset.connect(lambda: rebuilt.append(True))
    model = page._features.model
    for unit in ("nA", "pA", "nA", "pA"):
        _calibrate(w, doc_id, target_units=unit)
        qtbot.wait(100)
        was = "frac_depth" in page.feature_selection()
        _click_feature(page, "frac_depth", qtbot)
        assert not rebuilt
        assert ("frac_depth" in page.feature_selection()) != was
        labels = [model.item(i).text() for i in range(model.rowCount())]
        assert f"Median depth ({unit})" in labels, labels
