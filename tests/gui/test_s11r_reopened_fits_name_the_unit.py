"""A reopened Distributions figure names one unit of current: its fit label, equation and Details
follow the recording, as its axes do.

Builds up to 52.38.33 wrote pA on every current, whatever the recording declared, and saved the
fits with it. No number changes when the name does. Synthetic data only."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis import modules, stats
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.plots_panel import PlotsWindow

FS = 100_000.0
N = 150_000


def _write_csv(path, scale):
    rng = np.random.default_rng(1)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    starts = np.linspace(4_000, N - 6_000, 60).astype(int)
    dwell = np.clip((rng.exponential(0.002, 60) + 0.0006) * FS, 60, 1500).astype(int)
    for start, samples in zip(starts, dwell):
        x[start:start + samples] -= 30.0 * (1 + 0.1 * rng.standard_normal())
    for start in (9_500, 60_250, 100_300):      # Curve fit's Apply wants an upward pulse too
        x[start:start + 150] += 25.0
    pd.DataFrame({"time": np.arange(N) / FS, "current": x * scale}).to_csv(path, index=False, encoding="utf-8")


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


def _stop(w):
    w._analysis_controller.abort()
    w._controller.abort()
    w._batch_controller.abort()
    w._dirty = False


def _update(w, qtbot):
    w._analysis_explorer.toolbar().update_action.trigger()
    qtbot.wait(200)


def _draw(w, qtbot, figure):
    w._act_plots.trigger()
    qtbot.wait(100)
    page = w._plots_window
    if figure in ("mixture", "charge"):
        page.set_histogram_column("depth_pA" if figure == "mixture" else "ecd_pA_s")
        page._norm_combo.setCurrentText("density")
        page.set_fit("gaussian-mixture" if figure == "mixture" else "gamma (peaked)")
        if figure == "mixture":
            page.set_fit_components(2)           # one population: its notes quote the numbers
    else:
        page.set_plot_type("Scatter")
        page.set_scatter_columns("dwell_s", "depth_pA")
        if figure == "line":
            page.set_scatter_fit("linear")
    _update(w, qtbot)
    if figure == "curve fit":
        page.open_nonlinear_fit()
        dialog = page._nonlinear_controller().dialog
        dialog.model_combo.setCurrentIndex(dialog.model_combo.findData("linear"))
        dialog.start_fit()
        qtbot.waitUntil(lambda: dialog._worker is None, timeout=30_000)
        dialog.apply_result()
        dialog.close()
    qtbot.wait(100)
    qtbot.waitUntil(lambda: not page._pending_notes and not page._inflight_notes, timeout=90_000)
    return page


def _said(page):
    """The label on the figure and the lines of Details that quote the fit."""
    starts = ("μ", "θ", "k =", "y =", "95% ", "UNIDENTIFIED", "COMPONENTS NOT", "slope", "Median depth")
    lines = [line.strip() for line in page.details_text().splitlines()]
    return [page._fit_label_item.plain_text(),
            *(line for line in lines if line.startswith(starts) and not line.startswith("y = counts"))]


def _words(lines):
    """The words of each line: a reopened mixture lists the same numbers in another order."""
    return sorted(sorted(line.split()) for line in lines)


def _open(w, qtbot, project):
    with qtbot.waitSignal(w.projectRestored, timeout=60_000):
        w._open_project(str(project))
    qtbot.wait(200)
    w._act_plots.trigger()
    qtbot.wait(200)
    owner = w._figure_workspace
    return owner.page(owner.most_recent("distributions"))


@pytest.mark.parametrize("figure, unit", [
    ("mixture", "nA"), ("mixture", None), ("mixture", "pA"), ("charge", "nA"),
    ("line", "nA"), ("line", None), ("curve fit", "nA")])
def test_fits_saved_as_pA_open_in_the_recordings_unit(windows, qtbot, tmp_path, monkeypatch, figure, unit):
    path, project = tmp_path / "pore.csv", tmp_path / "s.nanoscope"
    _write_csv(path, 0.001 if unit == "nA" else 1.0)
    w = windows()
    with monkeypatch.context() as older:         # how a build up to 52.38.33 named and saved it
        older.setattr(PlotsWindow, "_recording_units", lambda self, sources=None: None)
        older.setattr(PlotsWindow, "_units_of_source", lambda self, src: None)
        with qtbot.waitSignal(w._session.documentOpened, timeout=60_000):
            w.open_paths([str(path)])
        doc_id = w._session.doc_id_for_source(str(path.resolve()))
        if unit is not None:
            calibration = w._session.calibration(doc_id, 0)
            w._session.set_calibration(doc_id, 0, replace(calibration, target_units=unit))
        w._on_selection(doc_id, 0)
        with qtbot.waitSignal(w._analysis_controller.finished, timeout=60_000):
            w._analysis_panel.trigger_detection()
        qtbot.wait(60)
        page = _draw(w, qtbot, figure)
        saved = _said(page)
        assert any("pA" in line.replace("depth_pA", "") for line in saved), saved
        assert w._write_project(str(project))
        _stop(w)

    def named_now(line):
        line = line.replace("depth_pA", "<column>")
        if unit:
            line = line.replace("pA", unit)
        else:
            line = line.replace(", y in pA", "").replace(" pA", "")
        return line.replace("<column>", "depth_pA")

    w = windows()
    page = _open(w, qtbot, project)
    opened = _said(page)
    assert _words(opened) == _words(named_now(line) for line in saved)
    assert not w._dirty

    again = tmp_path / "again.nanoscope"          # saved by this build: the name it has now
    assert w._write_project(str(again))
    _stop(w)
    assert _words(_said(_open(windows(), qtbot, again))) == _words(opened)


def _fit(warnings, **units):
    return stats.FitResult({name: 1.0 for name in units}, {}, 0.0, 0.0, 0.0, 30, "model",
                           meta={"param_units": units, "warnings": warnings, "t_min": 2.0})


def test_naming_a_fits_unit_changes_no_number():
    notes = ["UNIDENTIFIED COMPONENT(S): mu_1 = 23.1 pA has a 95% CI of [1, 40] pA — wider than "
             "2*sigma_1 (4 pA). The fit does not know where these components are.",
             "samples whose baseline is more than 100 pA wrong", "Median depth (depth_pA)"]
    fit = _fit(notes, mu_1="pA", sigma_1="pA", w_1="")
    named = fit.named_in("nA")
    assert named.params == fit.params and named.meta["t_min"] == 2.0
    assert named.meta["param_units"] == {"mu_1": "nA", "sigma_1": "nA", "w_1": ""}
    assert named.meta["warnings"] == [notes[0].replace("pA", "nA"), *notes[1:]]
    assert fit.meta["param_units"]["mu_1"] == "pA" and fit.meta["warnings"] == notes      # a copy
    assert fit.named_in("pA") is fit


def _bimodal():
    rng = np.random.default_rng(3)
    values = 5.0 + np.concatenate([rng.exponential(4.0, 80), rng.gamma(20.0, 1.0, 120)])
    return values[values < 45.0]


@pytest.mark.parametrize("fit", [
    lambda x, unit: stats.fit_dwell_exponential(
        x, t_min=5.0, t_max=45.0, n_components=3, n_boot=30, quantity="depth_pA", unit=unit),
    lambda x, unit: stats.fit_dwell_exp_gamma(
        x, t_min=5.0, t_max=45.0, quantity="depth_pA", unit=unit),
    lambda x, unit: stats.fit_dwell_exp_gamma(x, t_min=5.0, quantity="depth_pA", unit=unit),
    lambda x, unit: stats.fit_depth_gaussians(
        x, n_components=1, depth_floor=12.0, n_boot=30, quantity="depth_pA", unit=unit),
    lambda x, unit: stats.fit_depth_gaussians(
        x, n_components=3, depth_floor=12.0, n_boot=30, quantity="depth_pA", unit=unit),
], ids=["exponential", "exp_gamma", "exp_gamma_low", "gaussian", "gaussian_3"])
@pytest.mark.parametrize("unit", ["nA", ""])
def test_a_renamed_fit_says_what_a_fit_made_in_that_unit_says(fit, unit):
    """Whatever sentences a fitter writes about its own numbers and limits."""
    x = _bimodal()
    renamed, made = fit(x, "pA").named_in(unit), fit(x, unit)
    assert any("pA" in note for note in fit(x, "pA").meta["warnings"])
    assert renamed.meta["warnings"] == made.meta["warnings"]
    assert renamed.meta["param_units"] == made.meta["param_units"]
    assert renamed.params == made.params


def test_a_fit_saved_without_a_unit_takes_one_where_a_unit_belongs():
    named = _fit([], w_exp="", tau="", k="", theta="").named_in("nA·s")
    assert named.meta["param_units"] == {"w_exp": "", "tau": "nA·s", "k": "", "theta": "nA·s"}
    bare = named.named_in("")
    assert set(bare.meta["param_units"].values()) == {""}
