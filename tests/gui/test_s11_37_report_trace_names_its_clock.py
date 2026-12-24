"""S11-37 -- the report trace figure names the clock of its time axis.

Both window callers left the recording's metadata out of ``trace_preview``, so every exported
trace figure said, on its x axis, which clock its origin is on "was not supplied to this
figure", and its source CSV held ``t0_s = NaN`` although the window knew the origin.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. ----------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtWidgets

from nanoscope.core import clock
from nanoscope.gui import report_figure_window
from nanoscope.gui.main_window import MainWindow
from nanoscope.plot import figures

FS = 100_000.0
N = 100_000
T0 = 2.0
NAMED = "ms (instrument clock — this recording starts at t₀ = 2000.0 ms)"


@pytest.fixture
def window(qapp, qtbot, tmp_path):
    w = MainWindow()
    qtbot.addWidget(w)
    rng = np.random.default_rng(0)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    for s in range(5_000, 90_000, 10_000):
        x[s:s + 300] -= 30.0
    t = T0 + np.arange(N, dtype=np.float64) / FS
    src = tmp_path / "pore.csv"
    pd.DataFrame({"time": np.round(t, 6), "current": np.round(x, 4)}).to_csv(src, index=False)
    w.open_paths([str(src)])
    qtbot.waitUntil(lambda: w._active_open is None and not w._open_queue, timeout=30_000)
    doc = w._session.documents()[0]
    w._on_selection(doc.doc_id, 0)
    panel = w._analysis_panel
    panel.detection_panel.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(w._analysis_controller.finished, timeout=60_000):
        panel.trigger_detection()
    assert clock.axis_label(
        "s", clock.INSTRUMENT, clock.clock_offset_s(doc.meta), display_unit="ms") == NAMED
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def test_the_exported_trace_figure_names_the_clock(window, tmp_path, monkeypatch):
    labels = {}
    real = figures.save_figure

    def spy(fig, path, **kw):
        labels[Path(path).stem] = fig.axes[0].get_xlabel()
        return real(fig, path, **kw)

    monkeypatch.setattr(figures, "save_figure", spy)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "report"), "")))
    window._act_export_figure.trigger()

    assert labels["report_trace"] == NAMED
    trace = pd.read_csv(tmp_path / "report_trace.csv", encoding="utf-8")
    assert set(trace["t0_s"]) == {T0}


def test_the_trace_figure_opened_in_the_editor_names_the_clock(window, monkeypatch):
    opened = []
    monkeypatch.setattr(report_figure_window, "open_report_figure",
                        lambda owner, figure, data, **kw: opened.append((figure, data)) or "editor")

    assert window._edit_report_figure(kind="trace") == "editor"

    figure, data = opened[0]
    assert figure.axes[0].get_xlabel() == NAMED
    assert set(data["t0_s"]) == {T0}
