"""With Preprocess's Normalize on, what the app prints beside a depth is the scale it is on.

The run divides the picoamps out, and every table, figure and file of it went on saying pA: a
blockade of 300 pA read "20.1 pA". dI/I0 divided that by a baseline Normalize had moved to about
zero and came out at 50 or 100. The numbers of such a table now carry the short name of their scale
(σ, noise σ, fraction of span, model input), and dI/I0 is measured from where zero current lands,
so it is the ratio on the recording itself. With Normalize off nothing changes.

Synthetic data only.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from nanoscope.analysis import modules
from nanoscope.analysis.events import EventSet
from nanoscope.core.analysis import OverlayKind
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui import main_window
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.panels import EstimatorCompareDialog

FS = 50_000.0
N = 150_000
I0, DEPTH, NOISE = -1000.0, 300.0, 15.0
SCHMITT = "detect.schmitt"
#: The unit each Normalize mode puts a table in.
MODES = {"robust": "noise σ", "zscore": "σ", "minmax": "fraction of span",
         "model_input": "model input"}


def _signal(seed: int = 7) -> np.ndarray:
    """An open pore of -1000 pA with 24 blockades of 300 pA."""
    rng = np.random.default_rng(seed)
    x = np.full(N, I0) + rng.normal(0.0, NOISE, N)
    for i in range(24):
        start = 3_000 + i * 6_000
        x[start:start + 150 + 10 * i] += DEPTH
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.fixture
def window(qapp, qtbot):
    modules.register_all()
    w = MainWindow(recovery_enabled=False)
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._controller.abort()
    w._batch_controller.abort()
    w._dirty = False


def _open(window, tmp_path, name="recording.dat", seed=7, millivolts=None) -> str:
    path = tmp_path / name
    path.write_bytes(f"synthetic {name}".encode() * 64)
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=N, sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, channels=(info,),
                         nominal_voltage_mV=millivolts)
    doc_id = window._session.add_document(TraceDocument(meta=meta, channels=(_signal(seed),)))
    window._create_default_layers(window._session.document(doc_id))
    window._on_selection(doc_id, 0)
    return doc_id


def _detect(window, qtbot, doc_id: str, mode: str | None) -> pd.DataFrame:
    """Press Detect with Normalize off (``mode`` None) or on."""
    window._on_selection(doc_id, 0)
    form = window._analysis_panel._detection
    if mode is not None:
        form.normalize_mode.setCurrentIndex(form.normalize_mode.findData(mode))
    form.normalize_enabled.setChecked(mode is not None)
    form.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        window._analysis_panel.trigger_detection()
    qtbot.wait(60)
    table = window._session.results.get(doc_id, 0, SCHMITT).payload
    assert len(table.df) == 24
    assert bool(table.provenance.get("normalize_enabled")) == (mode is not None)
    return table.df


def _header(window) -> str:
    model = window._analysis_panel._table._model
    return model.headerData(model._columns.index("depth_pA"), Qt.Horizontal)


def _summary(window) -> dict[str, str]:
    table = window._analysis_panel._stats.summary_table
    return {table.verticalHeaderItem(i).text(): table.item(i, 0).text()
            for i in range(table.rowCount())}


# -- the table itself --------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", [None, *MODES])
def test_the_events_table_and_the_summary_name_the_scale(window, qtbot, tmp_path, mode):
    doc_id = _open(window, tmp_path)
    plain = _detect(window, qtbot, doc_id, None)
    df = _detect(window, qtbot, doc_id, mode) if mode else plain
    unit = MODES.get(mode, "pA")

    assert _header(window) == f"Median depth ({unit})"
    rows = _summary(window)
    assert f"median depth ({unit}, accepted)" in rows
    assert f"noise RMS ({unit}, whole recording)" in rows
    if mode is not None:
        assert not [row for row in rows if "pA" in row]
    # the ratio is the recording's own whichever scale the depths are on; the model input clips
    ratio = df["frac_depth"].median()
    if mode == "model_input":
        assert 0.0 < ratio < plain["frac_depth"].median()
    else:
        assert ratio == pytest.approx(DEPTH / abs(I0), abs=0.005)
        np.testing.assert_allclose(df["frac_depth"], plain["frac_depth"], rtol=2e-3)


# -- the event windows -------------------------------------------------------------------------------

def _said(line: str) -> str:
    """What a readout line says after its number."""
    words = line.replace("⚠", "").split()
    at = next(i for i in range(len(words) - 1, -1, -1) if any(c.isdigit() for c in words[i]))
    return " ".join(words[at + 1:])


@pytest.mark.parametrize("mode", [None, "robust"])
def test_the_inspector_the_gallery_and_the_plots_name_the_scale(window, qtbot, tmp_path, mode):
    doc_id = _open(window, tmp_path)
    df = _detect(window, qtbot, doc_id, mode)
    unit = MODES.get(mode, "pA")

    window._open_event_inspector()
    inspector = window._event_inspector
    inspector.show_event(int(df["event_id"].iloc[1]))
    qtbot.wait(40)
    readout = inspector._readout.text().splitlines()
    for quantity in ("median depth", "baseline"):
        assert _said(next(line for line in readout if line.startswith(quantity))) == unit
    title = inspector._event_title(df.iloc[1])
    assert f" {unit}" in title and ("pA" in title) == (mode is None)
    assert inspector._plot.getAxis("left").labelUnits == unit

    window._act_event_gallery.trigger()
    gallery = window._event_gallery
    gallery.set_sort("Depth (deepest first)")
    qtbot.wait(40)
    assert gallery.caption_for(df.iloc[1]).endswith(unit)
    # its tiles draw the calibrated trace, which a scaled depth cannot give the height for
    top, bottom, _span = gallery.envelope_for(1, 80)
    assert np.ptp(np.concatenate([top, bottom])) > 0.6
    assert gallery.shared_scale_box.isEnabled() == (mode is None)
    assert ("each tile on its own scale" in gallery.status.text()) == (mode is not None)

    window._act_plots.trigger()
    qtbot.wait(100)
    plots = window._plots_window
    plots.set_histogram_column("depth_pA")
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.wait(300)
    target = tmp_path / "histogram.csv"
    plots.export_data(str(target))
    data = pd.read_csv(target, keep_default_na=False, encoding="utf-8")
    assert set(data["bin_left_display_unit"]) == {unit}
    axis = plots._plot.getAxis("bottom")
    assert axis.labelText == f"Median depth ({unit if mode else 'depth_pA'})"
    plots.set_histogram_column("ecd_pA_s")
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.wait(300)
    assert axis.labelText == (f"ecd_pA_s ({unit}·s)" if mode else "ecd_pA_s")

    window._act_event_plots.trigger()
    qtbot.wait(100)
    page = window._event_plot_window
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.waitUntil(lambda: page._density_counts is not None, timeout=30_000)
    assert page._density_main.getAxis("left").labelText == f"Median depth ({unit})"
    target = tmp_path / "density.csv"
    page.export_data(str(target))
    data = pd.read_csv(target, keep_default_na=False, encoding="utf-8")
    assert set(data["y_left_display_unit"]) == {unit}
    # the charge is the table's own: its baselines cannot be taken from the picoamps of the trace
    page._set_combo_data(page._y_combo, "ecd")
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.waitUntil(lambda: page._density_main.getAxis("left").labelText.startswith("ECD"),
                    timeout=30_000)
    assert page._density_main.getAxis("left").labelText == f"ECD ({unit}·s)"
    charge = page._metric_values("ecd", window._session.results.get(doc_id, 0, SCHMITT).payload)
    # signed there, positive where the current falls: these blockades of a negative current raise it
    np.testing.assert_allclose(charge, -df["ecd_pA_s"], rtol=0.02)


@pytest.mark.parametrize("mode", [None, "robust"])
def test_fitted_levels_are_drawn_on_the_trace_only_where_they_are_on_its_scale(
        window, qtbot, tmp_path, monkeypatch, mode):
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot, doc_id, mode)
    panel = window._analysis_panel
    drawn: list = []
    add = panel._trace_view.add_overlay
    monkeypatch.setattr(panel._trace_view, "add_overlay",
                        lambda doc, channel, hint: drawn.append(hint) or add(doc, channel, hint))
    window._act_fit_levels.trigger()
    qtbot.waitUntil(lambda: window._session.results.get(doc_id, 0, "fit.levels") is not None,
                    timeout=30_000)
    qtbot.wait(100)
    levels = [hint for hint in drawn if hint.kind is OverlayKind.STEP]
    assert bool(levels) == (mode is None)
    said = window.statusBar().currentMessage()
    assert said.startswith("Fitted ") and ("The levels are in noise σ" in said) == (mode is not None)


@pytest.mark.parametrize("mode", [None, *MODES])
def test_the_studies_print_the_scale(window, qtbot, tmp_path, mode):
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot, doc_id, mode)
    panel = window._analysis_panel
    params = {**panel._detection.surrogate_params(), **panel._baseline.params()}
    recording = panel._surrogate_builder(params, detector_measures_polarity=True)()
    assert recording.units == MODES.get(mode, "pA")


# -- the Measure tab ---------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", [None, "robust"])
def test_the_measure_tab_measures_on_the_tables_scale_and_says_so(window, qtbot, tmp_path, mode):
    doc_id = _open(window, tmp_path)
    df = _detect(window, qtbot, doc_id, mode)
    unit = MODES.get(mode, "pA")
    row = df.iloc[3]
    panel = window._analysis_panel.measure_panel
    panel.set_active(True)
    seconds = window._session.x_axis(doc_id).values
    window._trace_view.set_measure_region(float(seconds[int(row["start_idx"])]),
                                          float(seconds[int(row["end_idx"])]))
    qtbot.wait(60)
    stats = panel._last_stats
    assert stats["units"] == unit
    assert abs(stats["amplitude"]) == pytest.approx(row["depth_pA"], rel=0.05)
    assert abs(stats["frac_amplitude"]) == pytest.approx(DEPTH / abs(I0), abs=0.02)


# -- several recordings on one axis ------------------------------------------------------------------

#: How the two recordings of a comparison were detected, and what its axis says.
PAIRS = [((None, None), "pA"), (("robust", "robust"), "noise σ"), (("robust", None), "mixed units")]


def _pair(window, qtbot, tmp_path, modes) -> list[str]:
    """Two recordings at -400 and -600 mV, each detected with its own Normalize mode."""
    docs = []
    for i, mode in enumerate(modes):
        docs.append(_open(window, tmp_path, f"pore{i}.dat", seed=i + 1,
                          millivolts=-400.0 - 200.0 * i))
        _detect(window, qtbot, docs[-1], mode)
    return docs


@pytest.mark.parametrize("modes, unit", PAIRS)
def test_a_density_figure_names_the_scale(window, qtbot, tmp_path, monkeypatch, modes, unit):
    _pair(window, qtbot, tmp_path, modes)
    asked: list[str] = []

    def choose_depth(box):
        asked.extend([box.informativeText(), box.defaultButton().text()])

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", choose_depth)
    monkeypatch.setattr(QtWidgets.QMessageBox, "clickedButton", lambda box: box.defaultButton())
    window._act_edit_density.trigger()

    assert asked[0].startswith(f"depth ({unit}) is the absolute blockade.")
    assert asked[1] == f"depth ({unit})"
    editor = window._report_figure_editors[-1]
    try:
        assert editor._figure.axes[0].get_ylabel() == f"Amplitude ({unit})"
        assert editor._provenance["column_units"]["depth_pA"] == unit
        columns = editor._data.attrs["display_columns"]
        assert set(editor._data[columns["display_y_unit"]]) == {MODES.get(m, "pA") for m in modes}
        assert set(editor._data[columns["display_x_unit"]]) == {"ms"}
    finally:
        editor.close()


@pytest.mark.parametrize("modes, unit", PAIRS)
def test_voltage_dependence_names_the_scale(window, qtbot, tmp_path, modes, unit):
    _pair(window, qtbot, tmp_path, modes)
    window._act_vdep.trigger()
    qtbot.wait(100)
    page = window._vdep_window
    page.set_metric("median_depth")
    qtbot.wait(40)
    assert len(page.points()) == 2
    assert page.plot_item().getAxis("left").labelText == f"Median depth ({unit})"
    headers = [page._table.horizontalHeaderItem(i).text() for i in range(page._table.columnCount())]
    assert f"Median depth ({unit})" in headers
    assert page._metric_combo.currentText() == f"Median depth ({unit})"
    differ = "Re-detect with Normalize OFF for every recording on this axis"
    assert (differ in page.details_text()) == (unit == "mixed units")
    # dI/I0 is the recording's own ratio whichever way it was detected: these can be compared
    page.set_metric("median_frac_depth")
    qtbot.wait(40)
    assert [p.value for p in page.points()] == pytest.approx([0.3, 0.3], abs=0.01)
    assert differ not in page.details_text()


def test_voltage_dependence_does_not_offer_the_ratio_of_an_older_table(window, qtbot, tmp_path):
    older, _ = _pair(window, qtbot, tmp_path, ("robust", None))
    _made_by_an_older_version(window, older)
    window._act_vdep.trigger()
    qtbot.wait(100)
    page = window._vdep_window
    page.set_metric("median_frac_depth")
    qtbot.wait(40)
    assert "Re-detect with Normalize OFF for every recording on this axis" in page.details_text()


def _plot(window, qtbot, column) -> str:
    """The details of the Distributions figure over every detected table."""
    window._act_plots.trigger()
    qtbot.wait(100)
    plots = window._plots_window
    plots.set_sources([key for key, src in plots._sources.items() if src.module_id == SCHMITT])
    plots.set_histogram_column(column)
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.wait(300)
    return plots.details_text()


def _made_by_an_older_version(window, doc_id) -> None:
    """The table as a version that did not say where zero current lands stored it."""
    res = window._session.results.get(doc_id, 0, SCHMITT)
    prov = {k: v for k, v in res.payload.provenance.items() if k != "zero_level"}
    df = res.payload.df.copy()
    df["frac_depth"] = df["depth_pA"] / df["baseline_pA"].abs()
    window._session.add_result(replace(res, payload=EventSet(df, prov)))


def test_the_ratio_of_an_older_table_is_said_to_be_wrong_wherever_it_is_shown(
        window, qtbot, tmp_path, monkeypatch):
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot, doc_id, "robust")
    window._act_event_gallery.trigger()
    gallery = window._event_gallery
    qtbot.wait(40)
    assert "dI/I0 > 1" not in gallery.status.text()

    _made_by_an_older_version(window, doc_id)
    window._on_selection(doc_id, 0)
    qtbot.wait(60)
    table = window._session.results.get(doc_id, 0, SCHMITT).payload
    assert table.df["frac_depth"].median() > 1
    older = "detected with Normalize on by an earlier version"
    assert older in window._analysis_panel._stats.summary_tooltip("median_frac_depth")
    gallery.set_events(doc_id, 0, table.df, SCHMITT, table.provenance)
    assert older in gallery._fraction_note() and "not a blockade fraction" not in gallery._fraction_note()

    target = tmp_path / "events.csv"
    monkeypatch.setattr(main_window, "ask_export_path", lambda *args, **kwargs: target)
    window._act_export_events.trigger()
    meta = json.loads((tmp_path / "events.meta.json").read_text(encoding="utf-8"))
    assert older in meta["provenance"]["frac_depth_note"]


def test_depths_on_two_scales_are_kept_apart_and_the_ratio_is_offered(window, qtbot, tmp_path):
    normalized, _ = _pair(window, qtbot, tmp_path, ("robust", None))
    depths = _plot(window, qtbot, "depth_pA")
    assert "these depths are multiples of that scale and not picoamps" in depths
    assert "frac_depth (dI/I0) can be plotted instead" in depths
    assert "Re-detect with Normalize OFF" not in _plot(window, qtbot, "frac_depth")

    _made_by_an_older_version(window, normalized)
    for column in ("depth_pA", "frac_depth"):
        said = _plot(window, qtbot, column)
        assert "frac_depth is NOT a way out" in said and "Detecting again measures it rightly." in said


# -- what is written to a file -----------------------------------------------------------------------

@pytest.mark.parametrize("mode", [None, "robust"])
def test_the_files_that_leave_the_app_name_the_scale(window, qtbot, tmp_path, monkeypatch, mode):
    doc_id = _open(window, tmp_path)
    df = _detect(window, qtbot, doc_id, mode)
    unit = MODES.get(mode, "pA")

    target = tmp_path / "events.csv"
    monkeypatch.setattr(main_window, "ask_export_path", lambda *args, **kwargs: target)
    window._act_export_events.trigger()
    assert json.loads((tmp_path / "events.meta.json").read_text(encoding="utf-8"))["units"] == unit
    written = pd.read_csv(target, comment="#")
    np.testing.assert_allclose(written["depth_pA"], df["depth_pA"], rtol=1e-4)   # the key stays

    statistics = pd.read_csv(
        window._analysis_panel.export_event_statistics(tmp_path / "statistics.csv"))
    assert set(statistics["units"]) == {unit}
    np.testing.assert_allclose(statistics["amplitude"].abs(), df["depth_pA"], rtol=0.05)
    np.testing.assert_allclose(statistics["frac_amplitude"].abs(), df["frac_depth"], atol=0.02)


# -- the baseline's own messages ---------------------------------------------------------------------

@pytest.mark.parametrize("mode", [None, "robust"])
def test_the_baselines_messages_name_the_scale(window, qtbot, tmp_path, monkeypatch, mode):
    doc_id = _open(window, tmp_path)
    _detect(window, qtbot, doc_id, mode)
    unit = MODES.get(mode, "pA")
    panel = window._analysis_panel
    said: list[tuple] = []
    panel.baselineJobStatus.connect(lambda *args: said.append(args))
    shown: list[str] = []
    monkeypatch.setattr(EstimatorCompareDialog, "exec",
                        lambda self: shown.append(self.summary_label.text()) or 0)
    for start in (panel.compare_baseline_estimators, panel.remeasure_active_detection,
                  panel._on_probe_requested):
        with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
            start()
        qtbot.wait(120)

    # 10 pA is a shift worth reporting; on another scale it is the noise
    limit = re.search(r"moves more than ([\d.]+) (.+?)\.(?: |$)", shown[0])
    assert limit.group(2) == unit
    assert float(limit.group(1)) == pytest.approx(10.0 if mode is None else 1.0, rel=0.1)
    messages = {state: text for state, text in said if state in ("compared", "remeasured")}
    assert set(messages) == {"compared", "remeasured"}, said
    for text in (*messages.values(), *shown):
        found = re.search(r"edian depth \S+ (?:→|->) [\d.e+-]+ ([^(]*) \(", text)
        assert found and found.group(1) == unit, text
    noise = re.search(r"Noise \(robust sigma\).*?<b>([\d.]+) (.+?)</b>",
                      panel._baseline.summary_label.text())
    assert noise and noise.group(2) == unit
    assert float(noise.group(1)) == pytest.approx(NOISE if mode is None else 1.0, rel=0.1)
