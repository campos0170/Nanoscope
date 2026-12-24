"""S11-88: the Curve fit dialog of Voltage dependence names its data as the page does.

It listed "Voltage series: capture_rate_hz": the page's old name and an internal column key.
The line under it, the plot axes and the fit's summary name the data the same way, with the unit
once, while the fit record keeps its column keys. Distributions, whose data are table columns,
names them as its column lists do. Synthetic data only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui import nonlinear_fit_dialog, voltage_dep_panel
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.nonlinear_fit_dialog import result_summary, with_result_summary
from nanoscope.gui.plots_panel import PlotsWindow

FS = 100_000.0


def _trace(seed, n_events, n=400_000):
    rng = np.random.default_rng(seed)
    x = np.full(n, 100.0) + rng.normal(0.0, 1.5, n)
    starts = np.linspace(5_000, n - 10_000, n_events).astype(int)
    dwell = np.clip((rng.exponential(0.002, n_events) + 0.0006) * FS, 60, 2500).astype(int)
    for s, d in zip(starts, dwell):
        x[s:s + d] -= 30.0 * (1 + 0.1 * rng.standard_normal())
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow(recovery_enabled=False)
    qtbot.addWidget(w)
    w.show()
    yield w
    w._analysis_controller.abort()


def test_the_curve_fit_data_is_named_as_the_page_is(window, qtbot, tmp_path):
    for seed, millivolts, n_events in ((1, 400.0, 30), (2, 500.0, 60), (3, 600.0, 90)):
        arr = _trace(seed, n_events)
        info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
        meta = RecordingMeta(path=tmp_path / f"pore {millivolts:.0f} mV.dat", format_name="synthetic",
                             n_samples=arr.size, sample_rate_hz=FS, channels=(info,),
                             rate_provenance=Provenance.FILE_META, nominal_voltage_mV=millivolts)
        doc = TraceDocument(meta=meta, channels=(arr,))
        doc_id = window._session.add_document(doc)
        window._create_default_layers(doc)
        window._on_selection(doc_id, 0)
        with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
            window._analysis_panel.trigger_detection()
        qtbot.wait(30)
    window._act_vdep.trigger()                        # Analysis > Voltage dependence
    qtbot.wait(100)
    page = window._vdep_window
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.waitUntil(lambda: page._scatter_item is not None, timeout=30_000)
    page._nonlinear_fit_btn.click()                   # Curve fit...
    qtbot.wait(200)
    dialog = page._nonlinear_controller().dialog
    listed = [dialog.source_combo.itemText(i) for i in range(dialog.source_combo.count())]
    assert listed == ["Voltage dependence: " + page._metric_combo.currentText()]
    assert listed == ["Voltage dependence: Capture rate (Hz)"]
    assert dialog.units.text().startswith("X: Applied voltage [V]; Y: Capture rate [Hz].")
    assert _axes(dialog.draft_preview) == ("Applied voltage", "Capture rate")

    dialog.model_combo.setCurrentIndex(dialog.model_combo.findData("linear"))
    dialog.start_fit()
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=30_000)
    assert _axes(dialog.preview) == ("Applied voltage", "Capture rate")
    assert dialog.residual.getAxis("bottom").labelText == "Applied voltage"
    assert dialog.residual.getAxis("left").toolTip().startswith("Capture rate: ")
    assert "Capture rate [Hz] vs Applied voltage [V]" in dialog.results.toPlainText()
    record = dialog._result["source"]
    assert (record["x_name"], record["y_name"]) == ("voltage_V", "capture_rate_hz")
    dialog.close()


def _axes(plot):
    return plot.getAxis("bottom").labelText, plot.getAxis("left").labelText


def _open(qtbot, paths):
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    window.open_paths([str(path) for path in paths])
    qtbot.waitUntil(lambda: window._active_open is None and not window._open_queue, timeout=60_000)
    return window


def test_a_fit_saved_in_the_earlier_words_is_stated_once_after_reopening(qapp, qtbot, tmp_path,
                                                                         monkeypatch):
    paths = []
    for seed, millivolts, n_events in ((1, 400, 30), (2, 500, 60), (3, 600, 90)):
        x = _trace(seed, n_events)
        paths.append(tmp_path / f"pore_{millivolts}mV.csv")
        pd.DataFrame({"time": np.round(np.arange(x.size) / FS, 6),
                      "current_pA": np.round(x.astype(float), 4)}).to_csv(paths[-1], index=False)
    window = _open(qtbot, paths)
    for doc in window._session.documents():
        window._on_selection(doc.doc_id, 0)
        with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
            window._analysis_panel.trigger_detection()
        qtbot.wait(30)
    window._act_vdep.trigger()
    page = window._vdep_window
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.waitUntil(lambda: page._scatter_item is not None, timeout=30_000)
    page.open_nonlinear_fit()
    dialog = page._nonlinear_controller().dialog
    dialog.model_combo.setCurrentIndex(dialog.model_combo.findData("linear"))
    dialog.start_fit()
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=30_000)
    project = tmp_path / "p.nanoscope"
    with monkeypatch.context() as earlier:
        # An earlier build wrote the summary with the column keys.
        earlier.setattr(nonlinear_fit_dialog, "_shown_name", str)
        dialog.apply_result()
        assert "capture_rate_hz [Hz] vs voltage_V [V]" in page.details_text()
        assert window._write_project(str(project))
    dialog.close()
    window._dirty = False
    window._analysis_controller.abort()

    again = _open(qtbot, [])
    again._open_project(str(project))
    qtbot.waitUntil(lambda: again._active_open is None and not again._open_queue, timeout=60_000)
    again._act_vdep.trigger()
    qtbot.wait(200)
    text = again._vdep_window.details_text()
    assert again._vdep_window.nonlinear_fit_state() is not None
    assert text.count("Nonlinear fit:") == 1
    assert "Capture rate [Hz] vs Applied voltage [V]" in text
    assert "capture_rate_hz [Hz] vs voltage_V [V]" not in text
    again._dirty = False
    again._analysis_controller.abort()


def test_a_distributions_summary_in_the_earlier_words_is_reworded_not_repeated(qapp, qtbot,
                                                                              monkeypatch):
    dwell = np.linspace(0.001, 0.009, 40)
    page = PlotsWindow(Session())
    qtbot.addWidget(page)
    page.set_data({"apo": pd.DataFrame({"dwell_s": dwell, "depth_pA": 20.0 + 1000.0 * dwell})})
    page.set_plot_type("Scatter")
    page.set_scatter_columns("dwell_s", "depth_pA")
    page.open_nonlinear_fit()
    dialog = page._nonlinear_controller().dialog
    dialog.model_combo.setCurrentIndex(dialog.model_combo.findData("linear"))
    dialog.start_fit()
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=30_000)
    with monkeypatch.context() as earlier:
        earlier.setattr(nonlinear_fit_dialog, "_shown_name", str)
        dialog.apply_result()
    assert "depth_pA [pA] vs dwell_s [s]" in page.details_text()

    # What reopening a project does once the page's saved Details are back.
    page.restore_nonlinear_fit_state(page.nonlinear_fit_state())

    text = page.details_text()
    assert text.count("Nonlinear fit:") == 1
    assert "Median depth [pA] vs Dwell time [s]" in text
    assert "depth_pA [pA] vs dwell_s [s]" not in text
    dialog.close()


def test_notes_under_a_saved_summary_stay_when_it_is_reworded():
    state = {"source": {"label": "rec", "x_name": "dwell_s", "x_unit": "s",
                        "y_name": "depth_pA", "y_unit": "pA"},
             "result": {"config": {"model": "linear"}, "parameters": {"slope": 2.0},
                        "metrics": {"r_squared": 0.5}}}
    now = result_summary(state)
    then = now.replace("Median depth [pA] vs Dwell time [s]", "depth_pA [pA] vs dwell_s [s]")
    assert then != now
    page = "n = 40 events\n\n{}\nBands: see the note.\n\nSaved image → figure.png"
    assert with_result_summary(page.format(then), state) == page.format(now)
    assert with_result_summary(page.format(now), state) == page.format(now)
    assert with_result_summary("n = 40 events", state) == "n = 40 events\n\n" + now


def test_every_metric_of_the_page_keeps_its_name_in_the_curve_fit():
    from nanoscope.gui.nonlinear_fit_dialog import _shown_name

    for label, metric in voltage_dep_panel._METRIC_LABELS:
        assert _shown_name(metric) == label.split(" (")[0]


def test_the_curve_fit_of_table_columns_names_them_as_distributions_does(qapp, qtbot):
    dwell = np.linspace(0.001, 0.009, 40)
    page = PlotsWindow(Session())
    qtbot.addWidget(page)
    page.set_data({"apo": pd.DataFrame({
        "dwell_s": dwell, "depth_pA": 20.0 + 1000.0 * dwell, "rise_s": dwell / 10.0,
        "my_ratio": dwell * 3.0})})
    page.set_plot_type("Scatter")
    page.set_scatter_columns("dwell_s", "depth_pA")
    page.open_nonlinear_fit()
    dialog = page._nonlinear_controller().dialog

    assert dialog.units.text().startswith("X: Dwell time [s]; Y: Median depth [pA].")
    assert _axes(dialog.draft_preview) == ("Dwell time", "Median depth")
    weights = {dialog.weighting.itemData(i): dialog.weighting.itemText(i)
               for i in range(dialog.weighting.count())}
    assert weights["rise_s"] == "σ from Rise time"
    assert weights["my_ratio"] == "σ from my_ratio"      # a column of the user's own
    data = page._nonlinear_drawn_datasets[0]
    assert (data.x_name, data.y_name) == ("dwell_s", "depth_pA")
    dialog.close()
