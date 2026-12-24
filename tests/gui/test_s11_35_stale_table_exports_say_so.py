"""S11-35 -- an exported table that is stale says so, and records its calibration.

After the gain changes and before detection is re-run, the table on screen wears the amber
"Depths stale" line. *Export events* and *Export events for training* wrote its old-gain numbers
under the ordinary "Wrote ..." line, with a sidecar that held neither the calibration the depths
were measured under nor any word that the table was stale.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. ----------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis import scoring
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
N = 100_000
DOORS = (("_act_export_events", "events.csv"),
         ("_act_export_training", "training.csv"))


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


@pytest.fixture
def export(window, monkeypatch, tmp_path):
    """Click one of the table exports; return ``(status line, sidecar)``."""
    dest: dict[str, Path] = {}
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(dest["path"]), "")))
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "clickedButton",
        lambda self: next((b for b in self.buttons() if b.text() == "Accepted candidates"), None))

    def run(door: str, name: str):
        dest["path"] = tmp_path / name
        action = getattr(window, door)
        assert action.isEnabled(), door
        action.trigger()
        side = dest["path"].with_suffix(".meta.json")
        return (window.statusBar().currentMessage(),
                json.loads(side.read_text(encoding="utf-8")))

    return run


def _detected(window, qtbot, tmp_path) -> None:
    rng = np.random.default_rng(5)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    for i, s in enumerate(range(5_000, 90_000, 10_000)):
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
    qtbot.wait(20)
    window._sync_export_action()


def _set_gain(window, qtbot, gain: str) -> None:
    cal = window._calibration_panel
    cal._gain.setText(gain)
    cal._units.setText("pA")
    cal.apply_button.click()
    qtbot.wait(50)
    window._sync_export_action()


def test_a_current_table_records_its_calibration_and_no_warning(window, qtbot, tmp_path, export):
    _detected(window, qtbot, tmp_path)
    for door, name in DOORS:
        status, side = export(door, name)
        assert "stale" not in status, door
        assert (side["cal_gain"], side["cal_offset"]) == (1.0, 0.0), door
        assert "stale" not in side, door


def test_a_table_stale_on_its_calibration_is_written_and_says_so(window, qtbot, tmp_path, export):
    _detected(window, qtbot, tmp_path)
    _set_gain(window, qtbot, "2")
    for door, name in DOORS:
        status, side = export(door, name)
        assert status.startswith("Wrote "), door
        assert "⚠ This table is stale: Calibration changed since this detection ran" in status, door
        # the calibration the depths in the CSV were measured under, not the live one
        assert (side["cal_gain"], side["cal_offset"]) == (1.0, 0.0), door
        assert side["stale"].startswith("Calibration changed since this detection ran"), door


def test_the_levels_writer_records_the_calibration_and_the_stale_note_it_is_given(tmp_path):
    levels = pd.DataFrame({"event_id": [0, 0], "level_idx": [0, 1], "n_levels": [2, 2],
                           "t_start_s": [0.05, 0.0515], "dwell_s": [0.0015, 0.0015],
                           "depth_pA": [30.0, 40.0]})
    out = scoring.write_levels_export(levels, tmp_path / "levels.csv",
                                      calibration=(2.0, 0.5), stale="Calibration changed.")

    side = json.loads(out["meta"].read_text(encoding="utf-8"))
    assert (side["cal_gain"], side["cal_offset"], side["stale"]) == (2.0, 0.5,
                                                                    "Calibration changed.")
