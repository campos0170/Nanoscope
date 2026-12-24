"""A project saved without a detection table reopens without a warning about one
(sweep 11, S11-74).

The Analysis panel's saved settings name the detector it was showing even when there is no
table. The restore took that name for a saved result and said it was "not available".
"""
from __future__ import annotations

import os
from pathlib import Path

import nanoscope  # noqa: F401  (headless-platform default before Qt loads)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
from PySide6 import QtWidgets

from nanoscope.core.analysis_workspace import capture_analysis_panel, restore_analysis_panel
from nanoscope.gui.main_window import MainWindow


def _write_csv(path: Path) -> None:
    rng = np.random.default_rng(6)
    current = 100.0 + rng.normal(0, 1.0, 60_000)
    for start in range(1_000, 58_000, 6_000):
        current[start:start + 300] -= 30.0
    pd.DataFrame({"time": np.arange(current.size) / 20_000.0, "current": current}).to_csv(
        path, index=False)


def _window(qtbot, csv: Path) -> tuple[MainWindow, str]:
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    window.open_paths([str(csv)])
    qtbot.waitUntil(lambda: len(window._session.documents()) == 1
                    and window._active_open is None and not window._open_queue, timeout=60_000)
    return window, window._session.doc_id_for_source(str(csv.resolve()))


def _detect(qtbot, window, doc_id) -> None:
    window._analysis_panel.detection_panel.detect_button.click()
    qtbot.waitUntil(lambda: window._session.results.get(doc_id, 0, "detect.schmitt") is not None
                    and not window._analysis_controller.is_busy(), timeout=60_000)


def test_reopening_a_project_without_a_table_says_nothing(qtbot, tmp_path, monkeypatch):
    csv = tmp_path / "rec.csv"
    _write_csv(csv)
    window, doc_id = _window(qtbot, csv)
    _detect(qtbot, window, doc_id)
    window._act_undo.trigger()                               # the detection is taken back
    qtbot.waitUntil(lambda: window._session.results.get(doc_id, 0, "detect.schmitt") is None)
    target = tmp_path / "study.nanoscope"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(target), "")))
    assert window._save_project_as()
    window.close()

    again = MainWindow(recovery_enabled=False)
    qtbot.addWidget(again)
    again.show()
    with qtbot.waitSignal(again.projectRestored, timeout=60_000):
        again._open_project(str(target))

    banner = "" if again._info_bar.isHidden() else again._info_bar._label.text()
    assert banner == ""


def test_a_table_that_was_saved_and_is_gone_is_still_reported(qtbot, tmp_path):
    csv = tmp_path / "rec.csv"
    _write_csv(csv)
    window, doc_id = _window(qtbot, csv)
    _detect(qtbot, window, doc_id)
    saved = capture_analysis_panel(window._analysis_panel)
    window._dirty = False
    window.close()

    bare, _doc = _window(qtbot, csv)                         # the recording, with no table
    report = restore_analysis_panel(bare._analysis_panel, saved)

    assert any("'detect.schmitt' is not available" in text for text in report.warnings), \
        report.warnings
