"""A column the app now declares (a count, a sample index, a current) had no declared unit
before. A figure saved then records that, and a range typed on such an axis made the figure
refuse to open: "A unit change cannot transfer a pin to a different stored quantity"."""
from __future__ import annotations

import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

from nanoscope.core import quantity_display
from nanoscope.core.figure_quantity_basis import quantity_witness
from nanoscope.core.quantity_display import (AxisDisplayBasis, QuantityError, QuantityPresentation,
                                             convert_pin, quantity_for)
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.plots_panel import (AxesConfig, FrozenMap, HistogramConfig, PlotConfig,
                                       migrate_plot_quantity)


def _undeclared(column):
    """The axes of a density histogram as they were recorded for an undeclared column."""
    label = column.replace("_", " ").capitalize()
    x = QuantityPresentation(column, label, "unknown", "", "", known=False, source="unknown",
                             extra={"description": "", "dtype": ""})
    y = QuantityPresentation("histogram.density:" + column, "Density", "density", "", "",
                             known=False)
    return FrozenMap(quantity_witness({"bottom": AxisDisplayBasis(x), "left": AxisDisplayBasis(y)}))


@pytest.mark.parametrize("column", ("consensus_support", "drawn_start_idx", "orig_start_idx",
                                    "level_pA", "study_acceptance_floor_pA", "study_merge_ms"))
def test_limits_typed_on_an_undeclared_column_are_kept_as_typed(column):
    saved = PlotConfig(histogram=HistogramConfig(column=column, normalization="density"),
                       axes=AxesConfig(x_min="1", x_max="3", y_min="0", y_max="0.5",
                                       quantity_display=_undeclared(column)))
    opened = migrate_plot_quantity(saved)
    assert (opened.axes.x_min, opened.axes.x_max, opened.axes.y_min, opened.axes.y_max) == (
        "1", "3", "0", "0.5")
    # ...and the figure now records the declaration, so it is not converted a second time.
    assert opened.axes.quantity_display["axes"]["bottom"]["quantity"]["known"] is True
    assert migrate_plot_quantity(opened) == opened


def test_limits_on_an_undeclared_column_are_not_read_as_another_unit():
    # A duration is shown in ms: a bare number typed on an undeclared axis is not a time.
    saved = PlotConfig(histogram=HistogramConfig(column="dwell_s"),
                       axes=AxesConfig(x_min="1", x_max="3",
                                       quantity_display=_undeclared("dwell_s")))
    with pytest.raises(QuantityError):
        migrate_plot_quantity(saved)
    assert quantity_for("dwell_s").factor == 1000.0


def test_limits_on_a_current_with_no_unit_are_not_carried_into_pa():
    # The column was declared (a current) and only its unit was not: that is a unit change.
    old = QuantityPresentation("depth_pA", "Depth", "current", "", "", known=False)
    with pytest.raises(QuantityError):
        convert_pin({"min": "1"}, old, quantity_for("depth_pA"))


def _window(qtbot):
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    return window


def _close(window):
    window._dirty = False
    window._analysis_controller.abort()


def _record(path):
    rng = np.random.default_rng(3)
    x = np.full(100_000, 100.0) + rng.normal(0.0, 1.5, 100_000)
    for i, start in enumerate(range(5_000, 95_000, 6_000)):
        x[start:start + 100 + 20 * i] -= 30.0 + i
    pd.DataFrame({"time": np.round(np.arange(x.size) / 100_000.0, 6),
                  "current_pA": np.round(x, 4)}).to_csv(path, index=False)


@pytest.mark.parametrize("column", ("drawn_start_idx", "orig_start_idx"))
def test_a_project_saved_before_the_column_was_declared_still_opens(qapp, qtbot, tmp_path,
                                                                    monkeypatch, column):
    data, project = tmp_path / "down.csv", tmp_path / "p.nanoscope"
    _record(data)
    with monkeypatch.context() as earlier:
        earlier.setattr(quantity_display, "_FIELDS",
                        {k: v for k, v in quantity_display._FIELDS.items() if k != column})
        window = _window(qtbot)
        window.open_paths([str(data)])
        qtbot.waitUntil(lambda: window._active_open is None and not window._open_queue,
                        timeout=30_000)
        doc = window._session.documents()[0]
        window._on_selection(doc.doc_id, 0)
        panel = window._analysis_panel
        if column == "drawn_start_idx":
            for start in range(5_000, 95_000, 6_000):
                panel.add_manual_event(doc.doc_id, 0, start, start + 200)
            panel._result_selector.setCurrentIndex(
                panel._result_selector.findData("detect.manual"))
        else:
            with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
                panel.trigger_detection()
        qtbot.wait(50)
        window._open_plots()
        page = window._plots_window
        page.set_plot_type("Histogram")
        page.set_histogram_column(column)
        page.set_axis_range(xmin=1.0, xmax=90_000.0)
        saved = page.config()
        assert saved.axes.quantity_display["axes"]["bottom"]["quantity"]["known"] is False
        assert window._write_project(str(project))
        _close(window)

    window = _window(qtbot)
    window._open_project(str(project))
    refused = []
    window._ensure_figure_workspace().requestFailed.connect(
        lambda _key, text: refused.append(text))
    window._open_plots()
    assert refused == []
    opened = window._plots_window.config()
    assert (opened.histogram.column, opened.axes.x_min, opened.axes.x_max) == (
        column, "1.0", "90000.0")
    _close(window)
