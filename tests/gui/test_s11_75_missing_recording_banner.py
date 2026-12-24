"""The banner for a recording that is missing on reopen starts with the sentence written for
it (sweep 11, S11-75).

The Analysis panel's restore added "source '<path>' is not open." and it led the banner.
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
    rng = np.random.default_rng(7)
    current = 100.0 + rng.normal(0, 1.0, 60_000)
    for start in range(1_000, 58_000, 6_000):
        current[start:start + 300] -= 30.0
    pd.DataFrame({"time": np.arange(current.size) / 20_000.0, "current": current}).to_csv(
        path, index=False)


def test_the_banner_names_the_missing_file_first(qtbot, tmp_path, monkeypatch):
    csv = tmp_path / "pore.csv"
    _write_csv(csv)
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    window.open_paths([str(csv)])
    qtbot.waitUntil(lambda: len(window._session.documents()) == 1
                    and window._active_open is None and not window._open_queue, timeout=60_000)
    doc_id = window._session.doc_id_for_source(str(csv.resolve()))
    window._analysis_panel.detection_panel.detect_button.click()
    qtbot.waitUntil(lambda: window._session.results.get(doc_id, 0, "detect.schmitt") is not None
                    and not window._analysis_controller.is_busy(), timeout=60_000)
    target = tmp_path / "study.nanoscope"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(target), "")))
    assert window._save_project_as()
    window.close()
    csv.rename(tmp_path / "moved.csv")

    again = MainWindow(recovery_enabled=False)
    qtbot.addWidget(again)
    again.show()
    with qtbot.waitSignal(again.projectRestored, timeout=60_000):
        again._open_project(str(target))

    banner = again._info_bar._label.text()
    assert banner.startswith("1 source file(s) could not be found: pore.csv."), banner
    assert "is not open" not in banner, banner
    again._dirty = False
