"""Save Project after the Distributions page leaves no unsaved mark (sweep 11, S11-73).

Gathering the project checkpoints the figure pages, and a page that had changed marked the
session changed. The save had read the revision it was writing before that, so it took the
file for out of date: the title kept its bullet and closing asked to save again.
"""
from __future__ import annotations

import os
from pathlib import Path

import nanoscope  # noqa: F401  (headless-platform default before Qt loads)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
from PySide6 import QtWidgets

from nanoscope.gui.main_window import MainWindow


def _write_csv(path: Path) -> None:
    rng = np.random.default_rng(5)
    current = 100.0 + rng.normal(0, 1.0, 60_000)
    for start in range(1_000, 58_000, 6_000):
        current[start:start + 300] -= 30.0
    pd.DataFrame({"time": np.arange(current.size) / 20_000.0, "current": current}).to_csv(
        path, index=False)


def test_a_save_with_the_distributions_page_open_is_clean(qtbot, tmp_path, monkeypatch):
    csv = tmp_path / "rec.csv"
    _write_csv(csv)
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    window.open_paths([str(csv)])
    qtbot.waitUntil(lambda: len(window._session.documents()) == 1
                    and window._active_open is None and not window._open_queue, timeout=60_000)
    window._analysis_panel.detection_panel.detect_button.click()
    qtbot.waitUntil(lambda: window._analysis_panel.current_detection() is not None
                    and not window._analysis_controller.is_busy(), timeout=60_000)
    window._act_plots.trigger()                              # Analysis > Distributions…
    qtbot.wait(300)

    target = tmp_path / "study.nanoscope"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(target), "")))
    assert window._save_project()

    assert target.exists()
    assert not window.windowTitle().startswith("•"), window.windowTitle()
    assert not window._visible_project_dirty()
