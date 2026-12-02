"""Distributions: a NEW dwell histogram opens on a log x axis, and nothing stored or chosen is overruled.

Dwell times span decades, so thirty LINEAR bins put nearly every event in the first two bars
(the 2026-11-10 assessment). The Histogram page already has the control that fixes it, **Log x**
(a log axis with log-spaced bins); what changes is its starting value, and only for a dwell column:

* a new Distributions figure whose histogram is of ``dwell_s`` starts with Log x ticked;
* Depth, Fractional depth and every other column start linear, as before;
* while nobody has decided the box it follows the column, both ways (dwell -> depth -> dwell);
  a decision (a click, the axis dialog, a typed configuration that differs from the column's
  default) stays through every later change of column;
* a figure saved in a project keeps exactly what it stored: a saved linear dwell histogram
  reopens linear, whether the file spells ``log_x`` out or leaves it out;
* Reset figure puts the look back, never an analysis setting, so it leaves Log x where it is;
* the fit, the bar heights and the residual strip are the same numbers on log bins as the
  arithmetic says (known synthetic dwell times, no RNG).

Real routes: the Distributions window fed a table, and a MainWindow with synthetic recordings,
the real ``_write_project`` and a fresh window's ``_open_project``. Synthetic data; offscreen.
"""
from __future__ import annotations

import json
import os
import zipfile
from dataclasses import replace
from pathlib import Path

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtCore, QtWidgets

from nanoscope.core import project as project_format
from nanoscope.core.session import Session
from nanoscope.gui import figure_text
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.plots_panel import (
    HistogramConfig, PlotConfig, PlotsWindow, plot_config_from_json, plot_config_to_json,
)

from .test_plots_reopen_figure import _main, _recordings, _reopen, _settle

TAU = 0.004          # s: the exponential the synthetic dwell times are exact quantiles of
N = 2000


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(MainWindow, "_offer_startup_recovery", lambda self: None)
    figure_text.GATE.reset()
    QtCore.QSettings().remove(PlotsWindow._TPL_SETTINGS_KEY)
    yield
    figure_text.GATE.reset()
    QtCore.QSettings().remove(PlotsWindow._TPL_SETTINGS_KEY)


# -- builders ---------------------------------------------------------------------------------

def _table(n: int = N, tau: float = TAU) -> pd.DataFrame:
    """An event table whose dwell times are the EXACT quantiles of an exponential of mean
    ``tau``, so every bar height and every fitted number has a closed form to be held to."""
    q = (np.arange(n) + 0.5) / n
    depth = 50.0 + 5.0 * np.sin(np.arange(n) * 0.37)
    return pd.DataFrame({
        "dwell_s": -tau * np.log1p(-q), "depth_pA": depth, "frac_depth": depth / 200.0,
        "snr": 8.0 + np.cos(np.arange(n) * 0.11),
        "accepted": np.ones(n, dtype=bool), "filter_limited": np.zeros(n, dtype=bool)})


def _heavy_table() -> pd.DataFrame:
    """A table with a long tail, as real dwell times have: 1900 exact quantiles of a 2 ms
    exponential and 100 events spread geometrically from 50 ms to 400 ms."""
    n = 1900
    q = (np.arange(n) + 0.5) / n
    dwell = np.concatenate([-0.002 * np.log1p(-q), np.geomspace(0.05, 0.4, 100)])
    frame = _table(len(dwell))
    frame["dwell_s"] = dwell
    return frame


def _window(qtbot, frame: pd.DataFrame | None = None) -> PlotsWindow:
    w = PlotsWindow(Session())
    qtbot.addWidget(w)
    w.resize(1200, 800)
    w.show()
    qtbot.waitExposed(w)
    w.set_data({"probe": _table() if frame is None else frame})
    return w


def _drawn(w: PlotsWindow):
    """The first histogram's (edges, heights) as drawn."""
    item = w._hist_items[0]
    return np.asarray(item.xData, dtype=float), np.asarray(item.yData, dtype=float)


def _bottom_is_log(w: PlotsWindow) -> bool:
    return bool(w._plot.getAxis("bottom").logMode)


# -- the new default --------------------------------------------------------------------------

def test_a_new_dwell_histogram_opens_on_a_log_x_axis_with_log_spaced_bins(qapp, qtbot):
    w = _window(qtbot, _heavy_table())
    assert w._plot_type_combo.currentText() == "Histogram"
    assert w._hist_col.currentText() == "dwell_s"
    assert w._hist_logx.isChecked() and w.config().histogram.log_x is True
    w._plot_btn.click()
    _settle()
    assert _bottom_is_log(w)
    edges, counts = _drawn(w)
    ratios = edges[1:] / edges[:-1]
    assert ratios.max() / ratios.min() == pytest.approx(1.0, abs=1e-6), "bins are not log-spaced"
    assert counts.sum() == 2000, "a log axis must not drop an event"
    assert counts[:2].sum() / 2000 < 0.05, counts


def test_the_same_events_on_linear_bins_are_what_the_assessment_saw(qapp, qtbot):
    """The premise, measured: on thirty linear bins the first two hold nearly every event."""
    w = _window(qtbot, _heavy_table())
    w.set_log_x(False)
    w._plot_btn.click()
    _settle()
    edges, counts = _drawn(w)
    assert not _bottom_is_log(w)
    np.testing.assert_allclose(np.diff(edges), np.diff(edges)[0])
    assert counts[:2].sum() / 2000 > 0.90, counts


@pytest.mark.parametrize("column", ["depth_pA", "frac_depth", "snr"])
def test_other_columns_still_open_linear(qapp, qtbot, column):
    w = _window(qtbot)
    w.set_histogram_column(column)
    assert not w._hist_logx.isChecked() and w.config().histogram.log_x is False
    w._plot_btn.click()
    _settle()
    assert not _bottom_is_log(w)
    edges, _counts = _drawn(w)
    np.testing.assert_allclose(np.diff(edges), np.diff(edges)[0])


def test_a_table_with_no_dwell_column_opens_linear(qapp, qtbot):
    w = _window(qtbot, _table()[["depth_pA", "frac_depth", "accepted", "filter_limited"]])
    assert w._hist_col.currentText() not in ("dwell_s", "dwell", "dwell_time_s")
    assert not w._hist_logx.isChecked()


def test_a_figure_made_in_the_explorer_opens_its_dwell_histogram_on_log(qapp, qtbot, tmp_path):
    """The real route: Analysis > Distributions on a MainWindow with a detected recording."""
    window, plots = _recordings(qtbot, tmp_path)
    assert plots._hist_col.currentText() == "dwell_s"
    assert plots._hist_logx.isChecked()
    plots._plot_btn.click()
    _settle()
    assert _bottom_is_log(plots)
    plots.set_histogram_column("depth_pA")
    assert not plots._hist_logx.isChecked()
    window._dirty = False


# -- a change of column: the default follows, a decision stays --------------------------------

def test_until_the_box_is_decided_it_follows_the_column_both_ways(qapp, qtbot):
    w = _window(qtbot)
    bins = w._bins.value()
    seen = []
    for column in ("depth_pA", "dwell_s", "frac_depth", "dwell_s"):
        w.set_histogram_column(column)
        seen.append((column, w._hist_logx.isChecked()))
    assert seen == [("depth_pA", False), ("dwell_s", True), ("frac_depth", False),
                    ("dwell_s", True)]
    assert w._bins.value() == bins, "the bin count is nobody's default to move"


def test_a_click_on_log_x_stays_through_a_round_trip_through_depth(qapp, qtbot):
    """Unticked on dwell, then depth, then dwell again: still linear. The default must not
    overwrite what the user chose."""
    w = _window(qtbot)
    w._hist_logx.click()                                  # a person unticks it on dwell
    assert not w._hist_logx.isChecked()
    w.set_histogram_column("depth_pA")
    assert not w._hist_logx.isChecked()
    w.set_histogram_column("dwell_s")
    assert not w._hist_logx.isChecked(), "the default overwrote an explicit choice"


def test_a_log_x_ticked_on_depth_stays_through_dwell_and_back(qapp, qtbot):
    w = _window(qtbot)
    w.set_histogram_column("depth_pA")
    w._hist_logx.click()                                  # a person ticks it on depth
    assert w._hist_logx.isChecked()
    for column in ("dwell_s", "depth_pA", "frac_depth"):
        w.set_histogram_column(column)
        assert w._hist_logx.isChecked(), column


def test_a_choice_survives_a_pick_that_clears_a_typed_title(qapp, qtbot):
    """A column pick clears a typed title, and that correction reinstalls the window's state.
    The reinstall must not read the choice back as nobody's: unticked on dwell equals depth's
    default while depth is shown, and the next pick of dwell used to tick the box again."""
    w = _window(qtbot)
    w.set_title("my title")
    w._hist_logx.click()                                  # a person unticks it on dwell
    w.set_histogram_column("depth_pA")
    assert w.config().style.title == "", "the premise: this pick cleared the typed title"
    assert not w._hist_logx.isChecked()
    w.set_histogram_column("dwell_s")
    assert not w._hist_logx.isChecked(), "the default overwrote an explicit choice"

    other = _window(qtbot)
    other.set_histogram_column("depth_pA")
    other.set_title("my title")
    other._hist_logx.click()                              # a person ticks it on depth
    other.set_histogram_column("dwell_s")
    assert other._hist_logx.isChecked()
    other.set_histogram_column("depth_pA")
    assert other._hist_logx.isChecked(), "the default overwrote an explicit choice"


def test_an_untouched_box_still_follows_the_column_when_a_pick_clears_a_typed_title(qapp, qtbot):
    """The other side of the same reinstall: with nothing decided, the box keeps following."""
    w = _window(qtbot)
    w.set_title("my title")
    w.set_histogram_column("depth_pA")
    assert not w._hist_logx.isChecked()
    w.set_title("another")
    w.set_histogram_column("dwell_s")
    assert w._hist_logx.isChecked()


def test_set_log_x_is_a_decision_even_when_the_box_is_already_there(qapp, qtbot):
    """``set_log_x(True)`` on a dwell histogram changes nothing on screen (it opened on log x),
    so no ``toggled`` is emitted; it is still the caller's decision and a pick of depth keeps it."""
    w = _window(qtbot)
    assert w._hist_logx.isChecked()
    w.set_log_x(True)
    w.set_histogram_column("depth_pA")
    assert w._hist_logx.isChecked(), "a named state was treated as nobody's"


def test_the_axis_dialogs_log_scale_counts_as_a_decision(qapp, qtbot):
    """Axis properties writes the page's own Log box with ``setChecked`` (no click)."""
    w = _window(qtbot)
    w._hist_logx.setChecked(False)
    w.set_histogram_column("depth_pA")
    w.set_histogram_column("dwell_s")
    assert not w._hist_logx.isChecked()


def test_the_pick_and_the_default_it_brings_are_one_undo_step(qapp, qtbot):
    w = _window(qtbot)
    w._plot_btn.click()
    _settle()
    w.set_histogram_column("depth_pA")
    w._plot_btn.click()
    _settle()
    assert not w._hist_logx.isChecked()
    assert w.undo_config()
    assert w._hist_col.currentText() == "dwell_s" and w._hist_logx.isChecked()
    assert w.redo_config()
    assert w._hist_col.currentText() == "depth_pA" and not w._hist_logx.isChecked()


def test_a_blank_window_given_data_again_follows_the_default(qapp, qtbot):
    w = _window(qtbot)
    w.set_log_x(False)
    w.reset_state()
    assert not w._hist_logx.isChecked()
    w.set_data({"probe": _table()})
    assert w._hist_col.currentText() == "dwell_s" and w._hist_logx.isChecked()


def test_a_configuration_installed_whole_is_taken_as_it_says(qapp, qtbot):
    """``apply_config`` is a decision: a blank configuration over a dwell column is linear."""
    w = _window(qtbot)
    assert w._hist_logx.isChecked()
    w.apply_config(PlotConfig(histogram=HistogramConfig(column="dwell_s")))
    assert not w._hist_logx.isChecked()
    w.set_histogram_column("depth_pA")
    w.set_histogram_column("dwell_s")
    assert not w._hist_logx.isChecked()


# -- what is stored is kept --------------------------------------------------------------------

def test_a_stored_linear_dwell_histogram_stays_linear(qapp, qtbot, tmp_path):
    """A JSON configuration naming a linear dwell histogram, explicit or by omission."""
    explicit = plot_config_to_json(PlotConfig(histogram=HistogramConfig(column="dwell_s",
                                                                        log_x=False)))
    assert explicit["histogram"]["log_x"] is False
    omitted = json.loads(json.dumps(explicit))
    del omitted["histogram"]["log_x"]
    for name, payload in (("explicit", explicit), ("omitted", omitted)):
        w = _window(qtbot)
        assert w._hist_logx.isChecked(), "premise: a fresh window is on the new default"
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        assert w.import_config_json(path)
        assert plot_config_from_json(payload).histogram.log_x is False
        assert not w._hist_logx.isChecked(), name
        assert not [lost for lost in w._config_losses.names if lost.startswith("histogram.")], (
            name, w._config_losses.names)
        w.set_histogram_column("depth_pA")
        w.set_histogram_column("dwell_s")
        assert not w._hist_logx.isChecked(), f"{name}: the default overruled a stored choice"


def test_a_stored_log_dwell_histogram_stays_log(qapp, qtbot, tmp_path):
    payload = plot_config_to_json(PlotConfig(histogram=HistogramConfig(column="dwell_s",
                                                                       log_x=True)))
    w = _window(qtbot)
    w.set_log_x(False)
    path = tmp_path / "log.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert w.import_config_json(path)
    assert w._hist_logx.isChecked()


def _tamper_histogram(src: Path, dst: Path, *, drop_log_x: bool, log_x: bool | None = None) -> int:
    """The project at ``src`` rewritten as an older build wrote it (a v12 workspace whose
    Distributions artifact either spells Log x out as ``log_x`` or has no such key)."""
    from nanoscope.core.figure_codecs import encode_legacy, record_from_artifact
    from nanoscope.core.figure_spec import FIGURE_ARTIFACT_KIND
    state = project_format.load_project(src)
    rewritten = 0
    artifacts = []
    for artifact in state.workspace.artifacts:
        if artifact.kind == FIGURE_ARTIFACT_KIND:
            record = record_from_artifact(artifact)
            if record.spec.kind == "distributions":
                artifact = encode_legacy(record.spec, record.resources)
                fields = artifact.payload["config"]["fields"]["histogram"]["fields"]
                if drop_log_x:
                    fields.pop("log_x", None)
                else:
                    fields["log_x"] = bool(log_x)
                rewritten += 1
        artifacts.append(artifact)
    state.workspace.artifacts = artifacts
    project_format.save_project(dst, state)
    with zipfile.ZipFile(dst) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(members[project_format.MANIFEST_NAME])
    manifest["version"] = 12
    members[project_format.MANIFEST_NAME] = json.dumps(manifest).encode()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return rewritten


def _draft_log_x_in(path: Path) -> list:
    """The values of ``histogram.log_x`` in the drafts of the Distributions figures of a saved
    project (an empty list when the key is not stored)."""
    from nanoscope.core.figure_spec import FIGURE_ARTIFACT_KIND
    found = []
    for artifact in project_format.load_project(path).workspace.artifacts:
        if artifact.kind == FIGURE_ARTIFACT_KIND and artifact.payload.get("kind") == "distributions":
            draft = artifact.payload["recipe"]["draft"]
            found.extend(draft[key] for key in draft if key == "histogram.log_x")
    return found


def _open(qtbot, path: Path):
    again = _main(qtbot)
    with qtbot.waitSignal(again.projectRestored, timeout=20000):
        again._open_project(str(path))
    again._open_plots()
    _settle()
    return again, again._plots_window


def test_a_project_saved_with_a_linear_dwell_histogram_reopens_linear(qapp, qtbot, tmp_path):
    """What 46.45.9 wrote for every new figure: Log x spelled out as false."""
    window, plots = _recordings(qtbot, tmp_path)
    plots.set_log_x(False)
    plots._plot_btn.click()
    _settle()
    assert not _bottom_is_log(plots)
    again, reopened = _reopen(qtbot, window, tmp_path)
    assert reopened._hist_col.currentText() == "dwell_s"
    assert not reopened._hist_logx.isChecked() and reopened.config().histogram.log_x is False
    assert not _bottom_is_log(reopened)
    reopened.set_histogram_column("depth_pA")
    reopened.set_histogram_column("dwell_s")
    assert not reopened._hist_logx.isChecked(), "the default overruled the saved choice"
    again._dirty = False


def test_a_project_saved_with_a_log_dwell_histogram_reopens_log(qapp, qtbot, tmp_path):
    window, plots = _recordings(qtbot, tmp_path)
    assert plots._hist_logx.isChecked()
    plots._plot_btn.click()
    _settle()
    again, reopened = _reopen(qtbot, window, tmp_path)
    assert reopened._hist_logx.isChecked() and _bottom_is_log(reopened)
    again._dirty = False


@pytest.mark.parametrize("how", ["log_x spelled false", "log_x left out"])
def test_an_older_project_reopens_linear_whether_it_spells_log_x_out_or_not(
        qapp, qtbot, tmp_path, how):
    """A v12 project from before this change: its Distributions figure either stored
    ``log_x: false`` or has no ``log_x`` key at all. Both reopen exactly as they were drawn, on
    a linear axis; neither lets the new default (or the window's own state) decide."""
    window, plots = _recordings(qtbot, tmp_path)
    plots._plot_btn.click()
    _settle()
    saved = tmp_path / "now.nanoscope"
    assert window._write_project(str(saved))
    window._dirty = False
    older = tmp_path / "older.nanoscope"
    assert _tamper_histogram(saved, older, drop_log_x=how.endswith("left out"), log_x=False) == 1
    again, reopened = _open(qtbot, older)
    assert reopened._hist_col.currentText() == "dwell_s"
    assert not reopened._hist_logx.isChecked(), how
    reopened._plot_btn.click()
    _settle()
    assert not _bottom_is_log(reopened), how
    again._dirty = False


def test_the_omission_survives_a_save_in_the_current_format_and_reopens_linear(
        qapp, qtbot, tmp_path):
    """An older project that never stored ``log_x``, opened and saved again WITHOUT its figure
    being woken (so the page never wrote anything back): the version-13 file still has no
    ``histogram.log_x`` in the figure's draft, and opening that file gives a linear histogram.
    The window's own start (log, for a dwell column) must not fill the gap; the frozen defaults
    of the format do, and they say linear."""
    window, plots = _recordings(qtbot, tmp_path)
    plots._plot_btn.click()
    _settle()
    saved = tmp_path / "now.nanoscope"
    assert window._write_project(str(saved))
    window._dirty = False
    assert _draft_log_x_in(saved) == [True]                  # premise: today's file spells it out
    older = tmp_path / "older.nanoscope"
    assert _tamper_histogram(saved, older, drop_log_x=True) == 1

    middle = _main(qtbot)                                    # opens it; the Distributions figure stays asleep
    with qtbot.waitSignal(middle.projectRestored, timeout=20000):
        middle._open_project(str(older))
    resaved = tmp_path / "resaved.nanoscope"
    assert middle._write_project(str(resaved))
    middle._dirty = False
    assert project_format.load_project(resaved).workspace.artifacts
    assert _draft_log_x_in(resaved) == [], "premise: the version-13 file does not store log_x"

    again, reopened = _open(qtbot, resaved)
    assert reopened._hist_col.currentText() == "dwell_s"
    assert not reopened._hist_logx.isChecked() and reopened.config().histogram.log_x is False
    reopened._plot_btn.click()
    _settle()
    assert not _bottom_is_log(reopened)
    again._dirty = False


# -- Reset figure -------------------------------------------------------------------------------

@pytest.mark.parametrize("ticked", [True, False])
def test_reset_figure_leaves_log_x_where_it_is(qapp, qtbot, ticked):
    """Reset figure puts the look and the words back; Log x is an analysis setting."""
    w = _window(qtbot)
    w.set_log_x(ticked)
    w.set_title("typed title")
    w._appearance_widget.reset_figure()
    _settle()
    assert w._hist_logx.isChecked() is ticked


# -- the numbers on log bins ---------------------------------------------------------------------
#
# These hold the EXISTING Log x option to the arithmetic, whatever the box starts at: the dwell
# times are exact quantiles of an exponential of mean TAU, so a bar, a fitted curve and a
# residual all have a closed form. A bin expected to hold fewer than ~20 events is left out of
# the relative comparisons (the quantile that lands in it is 0 or 1 whatever the expectation).

def _log_window(qtbot) -> PlotsWindow:
    w = _window(qtbot)
    w.set_log_x(True)
    return w


def _expected_counts(edges: np.ndarray, n: int = N, tau: float = TAU) -> np.ndarray:
    return n * (np.exp(-edges[:-1] / tau) - np.exp(-edges[1:] / tau))


def test_bar_heights_are_the_exponentials_own_counts_on_log_bins(qapp, qtbot):
    w = _log_window(qtbot)
    w._plot_btn.click()
    _settle()
    edges, counts = _drawn(w)
    assert _bottom_is_log(w)
    # exact quantiles: every bin is within one event of the closed form, and none is lost
    assert np.abs(counts - _expected_counts(edges)).max() <= 1.0
    assert counts.sum() == N


@pytest.mark.parametrize("norm,total", [("count", float(N)), ("probability per bin", 1.0)])
def test_count_and_probability_normalisation_total_on_log_bins(qapp, qtbot, norm, total):
    w = _log_window(qtbot)
    w.set_normalization(norm)
    w._plot_btn.click()
    _settle()
    _edges, heights = _drawn(w)
    assert heights.sum() == pytest.approx(total)


def test_density_normalisation_integrates_to_one_over_the_widths_on_log_bins(qapp, qtbot):
    w = _log_window(qtbot)
    w.set_normalization("density")
    w._plot_btn.click()
    _settle()
    edges, heights = _drawn(w)
    widths = np.diff(edges)
    assert (heights * widths).sum() == pytest.approx(1.0, rel=1e-9)
    # ...and each well-populated bar is the exponential's density averaged over its bin
    want_counts = _expected_counts(edges)
    mean_density = (np.exp(-edges[:-1] / TAU) - np.exp(-edges[1:] / TAU)) / widths
    big = want_counts >= 20
    assert big.sum() >= 10
    np.testing.assert_allclose(heights[big], mean_density[big], rtol=0.05)


def _fitted(qtbot, norm: str):
    w = _log_window(qtbot)
    w.set_normalization(norm)
    w.set_fit("exponential")
    w._plot_btn.click()
    _settle()
    (fit,) = w.fit_results().values()
    return w, fit


def test_the_exponential_fit_does_not_read_the_bins(qapp, qtbot):
    """The same sample gives the same tau whether Log x is on or off: the fit reads the
    events, the picture reads the bins."""
    w, on = _fitted(qtbot, "count")
    assert w._hist_logx.isChecked() and _bottom_is_log(w)
    w.set_log_x(False)
    _settle()
    assert not _bottom_is_log(w)
    (off,) = w.fit_results().values()
    assert on.params["tau_1"] == off.params["tau_1"]
    assert on.params["tau_1"] == pytest.approx(TAU, rel=0.01)


@pytest.mark.parametrize("norm", ["count", "probability per bin", "density"])
def test_the_fit_curve_lands_on_the_bars_on_log_bins(qapp, qtbot, norm):
    """The overlay is scaled by the LOCAL linear bin width x * ln10 * du: at each bin's
    geometric centre it equals the exponential's own bar, for every normalisation."""
    w, _fit = _fitted(qtbot, norm)
    edges, bars = _drawn(w)
    curve = w._fit_items[0]
    centres = np.sqrt(edges[:-1] * edges[1:])
    at = np.interp(np.log10(centres), np.log10(np.asarray(curve.xData, dtype=float)),
                   np.asarray(curve.yData, dtype=float))
    big = _expected_counts(edges) >= 20
    assert big.sum() >= 10
    np.testing.assert_allclose(at[big], bars[big], rtol=0.05)


def test_the_residual_strip_is_standardised_per_log_bin(qapp, qtbot):
    """binned_residuals reads the edges. On exact quantiles of the fitted family every
    standardised residual is ordinary counting noise, whatever the width of its log bin."""
    w, _fit = _fitted(qtbot, "count")
    res, log_x = w._presentation_residual
    assert log_x is True
    r = np.asarray(res["residual"], dtype=float)
    centres = np.asarray(res["centers"], dtype=float)
    edges, _bars = _drawn(w)
    assert r.size >= 10 and np.isfinite(r).all()
    assert np.abs(r).max() < 2.0, r
    assert res["reduced_chi2"] < 1.5
    # pooled bins (every expected count >= 5) lie inside the drawn range, in order
    assert 10 <= r.size <= edges.size - 1
    assert (np.diff(centres) > 0).all() and edges[0] <= centres[0] and centres[-1] <= edges[-1]
