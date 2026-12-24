"""S11-85: a Distributions figure saved while the ML detector was called "Keras" says "ML".

After Update plot it used to call one table "Keras" in the legend and source list and "ML" in the
caption. The project of the older build is written here with the old name in place. Synthetic
data only.
"""
from __future__ import annotations

import re
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pandas as pd
from PySide6 import QtCore

from nanoscope.core import sources as core_sources
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
N = 100_000
EVENTS = [(10_000, 10_300), (30_000, 30_250), (50_000, 50_400), (70_000, 70_200),
          (85_000, 85_350)]


def _window(qtbot):
    win = MainWindow(recovery_enabled=False)
    qtbot.addWidget(win)
    win.resize(1440, 880)
    win.show()
    return win


def _page(win, qtbot):
    win._sync_analysis_surfaces()
    win._act_plots.trigger()                          # Analysis > Distributions
    qtbot.wait(300)
    owner = win._figure_workspace
    return owner.page(owner.most_recent("distributions"))


def _named(page) -> dict:
    rows = [page._source_list.item(i).text() for i in range(page._source_list.count())]
    legend = [re.sub(r"<[^>]+>", "", str(v)) for v in page._legend_offered.values()]
    return {"list": rows, "legend": legend, "caption": list(page._presentation_provenance)}


def _drawn_legend(page) -> list[str]:
    """The names on the canvas legend (what an exported picture shows)."""
    legend = page._plot.legend
    return [re.sub(r"<[^>]+>", "", label.text).split("  (")[0] for _sample, label in legend.items]


def _write_older_project(qtbot, tmp_path, monkeypatch):
    """A drawn two-source figure (Schmitt and the model table of pore_a.csv) saved with "Keras"."""
    monkeypatch.setattr(core_sources, "DETECTOR_NAMES", MappingProxyType(
        {**core_sources.DETECTOR_NAMES, "detect.keras": "Keras"}))
    rng = np.random.default_rng(0)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    for start, stop in EVENTS:
        x[start:stop] -= 30.0
    csv = tmp_path / "pore_a.csv"
    pd.DataFrame({"time": np.arange(N) / FS, "current": x}).to_csv(csv, index=False)

    win = _window(qtbot)
    with qtbot.waitSignal(win._session.documentOpened, timeout=60_000):
        win.open_paths([str(csv)])
    qtbot.wait(300)
    doc_id = win._session.doc_id_for_source(str(csv.resolve()))
    win._on_selection(doc_id, 0)
    win._analysis_panel._detection.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(win._analysis_controller.finished, timeout=60_000):
        win._analysis_panel.trigger_detection()
    qtbot.wait(100)
    schmitt = win._session.results.get(doc_id, 0, "detect.schmitt")
    provenance = {**(schmitt.payload.provenance or {}), "detector": "ml_keras"}
    payload = replace(schmitt.payload, df=schmitt.payload.df.copy(), provenance=provenance)
    win._session.add_result(replace(schmitt, module_id="detect.keras", params={},
                                    payload=payload))
    qtbot.wait(300)

    page = _page(win, qtbot)
    for i in range(page._source_list.count()):
        page._source_list.item(i).setCheckState(QtCore.Qt.CheckState.Checked)
    qtbot.wait(100)
    win._analysis_explorer.update_current()
    qtbot.waitUntil(lambda: len(page._presentation_sources) == 2, timeout=10_000)
    assert "Keras · pore_a.csv" in _named(page)["list"]
    project = tmp_path / "session.nanoscope"
    assert win._write_project(str(project)) is True
    win._analysis_controller.abort()
    win._controller.abort()
    win.close()
    monkeypatch.undo()
    return project


def test_the_older_figure_calls_the_model_table_ml(qtbot, tmp_path, monkeypatch):
    project = _write_older_project(qtbot, tmp_path, monkeypatch)
    win = _window(qtbot)
    with qtbot.waitSignal(win.projectRestored, timeout=60_000):
        win._open_project(str(project))
    qtbot.wait(400)
    page = _page(win, qtbot)
    both = ["Schmitt · pore_a.csv", "ML · pore_a.csv"]
    assert _named(page)["list"] == both
    assert _drawn_legend(page) == both
    page.set_data_color("#336699")                    # a change of look redraws the saved legend
    qtbot.wait(200)
    assert _drawn_legend(page) == both
    assert _named(page)["caption"][-1].startswith("ML · pore_a.csv: ")

    win._analysis_explorer.update_current()           # Update plot
    qtbot.wait(800)
    named = _named(page)
    assert named["list"] == ["Schmitt · pore_a.csv", "ML · pore_a.csv"]
    assert [row.split("  (")[0] for row in named["legend"]] == named["list"]
    assert any(line.startswith("ML · pore_a.csv: ML") for line in named["caption"]), named
    assert not any("Keras" in text for words in named.values() for text in words), named
    win._analysis_controller.abort()
    win._controller.abort()
