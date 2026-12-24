"""S11-06 -- the density figure holds every recording, even when their labels would read alike.

The groups are a dict keyed by legend label. Two recordings with the same file name in two
folders, or with names that differ only after the 32nd character, got one label, so the later
recording replaced the earlier one: the figure and its source-data CSV left it out, and only
the count in the status line showed it.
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

FS = 100_000.0
N = 100_000
LONG = "insulin_incubation_series_2026_acid_part"


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _open_and_detect(window, qtbot, path: Path, seed: int) -> int:
    rng = np.random.default_rng(seed)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    for i, s in enumerate(range(5_000, 90_000, 9_000)):
        x[s:s + 200 + 25 * i] -= 30.0 + 10.0 * seed
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(N, dtype=np.float64) / FS
    pd.DataFrame({"time": np.round(t, 6), "current": np.round(x, 4)}).to_csv(path, index=False)
    window.open_paths([str(path)])
    qtbot.waitUntil(lambda: window._active_open is None and not window._open_queue,
                    timeout=30_000)
    doc = [d for d in window._session.documents() if Path(d.meta.path) == path][0]
    window._on_selection(doc.doc_id, 0)
    panel = window._analysis_panel
    panel.detection_panel.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        panel.trigger_detection()
    return int(panel.current_detection().payload.df["accepted"].sum())


@pytest.mark.parametrize("names, labels", [
    # one file name in two folders
    (["control/recording.csv", "treated/recording.csv"],
     {"recording (control)", "recording (treated)"}),
    # ...and in two folders of the same name: the folder alone does not tell them apart
    (["a/control/recording.csv", "b/control/recording.csv"],
     {"recording (control)", "recording (control) (2)"}),
    # two names that differ only after the 32nd character take the whole name
    ([f"{LONG}1.csv", f"{LONG}2.csv", "Cu_10h.csv"],
     {f"{LONG}1", f"{LONG}2", "Cu_10h"}),
])
def test_the_density_figure_holds_every_recording(window, qtbot, tmp_path, monkeypatch,
                                                  names, labels):
    total = sum(_open_and_detect(window, qtbot, tmp_path / name, seed)
                for seed, name in enumerate(names))
    out = tmp_path / "density.pdf"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(out), "")))
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "clickedButton",
        lambda self: next((b for b in self.buttons() if b.text() == "depth (pA)"), None))
    window._act_export_density.trigger()

    data = pd.read_csv(out.with_suffix(".csv"), encoding="utf-8")
    assert set(data["group"]) == labels
    assert len(data) == total
    assert window.statusBar().currentMessage().startswith(
        f"Wrote a density figure over {len(names)} recording(s)")
