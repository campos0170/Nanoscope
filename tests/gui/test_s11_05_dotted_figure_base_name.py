"""S11-05 -- a figure base name with a dot in it keeps the whole name.

"Zn 0.5mM", "figures v1.2" and "run 2026.12.23" are ordinary names for an export. The
writer cut such a name at its last dot (``Path.with_suffix``), so *Generate Report figures*
wrote one figure of four -- the three others replaced each other on the same three files --
and still said it had written four. *Export density figure* cut its name the same way.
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

from nanoscope.gui.main_window import MainWindow
from nanoscope.plot import figures

FS = 100_000.0
N = 200_000
FIGURES = ("dwell", "depth", "scatter", "trace")
EXTENSIONS = ("pdf", "png", "csv")


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _detected(window, qtbot, tmp_path):
    rng = np.random.default_rng(5)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    for i, s in enumerate(range(10_000, 190_000, 20_000)):
        x[s:s + 300 + 20 * i] -= 30.0
    t = np.arange(N, dtype=np.float64) / FS
    src = tmp_path / "pore.csv"
    pd.DataFrame({"time": np.round(t, 6), "current": np.round(x, 4)}).to_csv(src, index=False)
    window.open_paths([str(src)])
    qtbot.waitUntil(lambda: window._active_open is None and not window._open_queue,
                    timeout=30_000)
    doc = window._session.documents()[0]
    window._on_selection(doc.doc_id, 0)
    panel = window._analysis_panel
    panel.detection_panel.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        panel.trigger_detection()


@pytest.mark.parametrize("answer, base", [
    ("Zn 0.5mM.pdf", "Zn 0.5mM"),          # what the Mac panel returns for a typed base
    ("run 2026.12.23", "run 2026.12.23"),  # a bare base name whose last part looks like one
])
def test_report_figures_keep_a_dotted_base_name(window, qtbot, tmp_path, monkeypatch,
                                                answer, base):
    _detected(window, qtbot, tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(out / answer), "PDF (*.pdf)")))
    window._act_export_figure.trigger()

    assert sorted(p.name for p in out.iterdir()) == sorted(
        f"{base}_{n}.{e}" for n in FIGURES for e in EXTENSIONS)
    assert window.statusBar().currentMessage().startswith(f"Wrote 4 figure(s) next to {base} ")


def test_density_figure_keeps_a_dotted_name(window, qtbot, tmp_path, monkeypatch):
    _detected(window, qtbot, tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(out / "Zn 0.5mM density.pdf"), "")))
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "clickedButton",
        lambda self: next((b for b in self.buttons() if b.text() == "depth (pA)"), None))
    window._act_export_density.trigger()

    assert sorted(p.name for p in out.iterdir()) == [
        f"Zn 0.5mM density.{e}" for e in ("csv", "pdf", "png")]


@pytest.mark.parametrize("given, stem", [
    ("Zn 0.5mM", "Zn 0.5mM"),
    ("figures v1.2.PNG", "figures v1.2"),
    ("run 2026.12.23.csv", "run 2026.12.23"),
    ("fig.pdf", "fig"),
])
def test_only_a_figure_extension_is_taken_off(given, stem):
    assert [p.name for p in figures.figure_output_paths(Path("out") / given)] == [
        f"{stem}.{e}" for e in EXTENSIONS]
