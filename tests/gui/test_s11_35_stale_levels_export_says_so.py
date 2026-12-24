"""S11-35, the sub-state levels export: a stale level table says so and records its calibration.

After the gain changes, *Export sub-state levels* wrote the old-gain depths under the ordinary
"Wrote ..." line, with a sidecar that held neither the calibration they were measured under nor
any word that they were stale. The judgement is about the numbers written, which are the fit's.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. ----------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json

import numpy as np
import pandas as pd
import pytest

from nanoscope.gui import main_window as MW
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
N = 100_000


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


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


def _fit(window, qtbot) -> None:
    window._fit_levels()
    qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=60_000)
    qtbot.wait(20)


def _set_gain(window, qtbot, gain: str) -> None:
    calibration = window._calibration_panel
    calibration._gain.setText(gain)
    calibration._units.setText("pA")
    calibration.apply_button.click()
    qtbot.wait(50)


@pytest.fixture
def export(window, monkeypatch, tmp_path):
    """Click *Export sub-state levels*; return ``(status line, sidecar)``."""
    out = tmp_path / "levels.csv"
    monkeypatch.setattr(MW, "ask_export_path", lambda *a, **k: out)

    def run():
        window._sync_export_action()
        assert window._act_export_levels.isEnabled()
        window._act_export_levels.trigger()
        sidecar = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
        return window.statusBar().currentMessage(), sidecar

    return run


def test_a_current_fit_records_its_calibration_and_no_warning(window, qtbot, tmp_path, export):
    _detected(window, qtbot, tmp_path)
    _fit(window, qtbot)

    said, sidecar = export()

    assert said.startswith("Wrote ") and "stale" not in said, said
    assert (sidecar["cal_gain"], sidecar["cal_offset"]) == (1.0, 0.0)
    assert "stale" not in sidecar


def test_levels_measured_under_an_earlier_calibration_are_written_and_say_so(window, qtbot,
                                                                             tmp_path, export):
    _detected(window, qtbot, tmp_path)
    _fit(window, qtbot)
    _set_gain(window, qtbot, "2")

    said, sidecar = export()

    assert said.startswith("Wrote "), said
    assert "⚠ This table is stale: Calibration changed since this detection ran" in said, said
    # the calibration the depths in the CSV were measured under, not the live one
    assert (sidecar["cal_gain"], sidecar["cal_offset"]) == (1.0, 0.0)
    assert sidecar["stale"].startswith("Calibration changed since this detection ran")


def _fit_on_the_stale_table(window, qtbot, monkeypatch) -> None:
    """A fit measured after the gain left its table behind. The menu refuses that, but project
    files saved by builds that did not can still hold such a fit, so the export judges it."""
    with monkeypatch.context() as patched:
        patched.setattr(window._analysis_panel, "level_fit_refusal", lambda res: None)
        _fit(window, qtbot)


def test_levels_fitted_since_the_gain_change_rest_on_the_old_detection(window, qtbot, tmp_path,
                                                                       export, monkeypatch):
    """The fit reads the live trace, but takes its noise, direction and open-pore settings from
    the table, which is stale."""
    _detected(window, qtbot, tmp_path)
    _set_gain(window, qtbot, "2")
    _fit_on_the_stale_table(window, qtbot, monkeypatch)

    said, sidecar = export()

    assert "⚠ This table is stale: The events these levels were fitted on were detected" in said
    assert sidecar["cal_gain"] == 2.0, "the calibration the depths were measured under"
    assert sidecar["stale"].startswith("The events these levels were fitted on were detected")


def test_levels_fitted_under_a_gain_since_taken_back_are_stale(window, qtbot, tmp_path, export,
                                                                monkeypatch):
    """The table is current again, the fit is not."""
    _detected(window, qtbot, tmp_path)
    _set_gain(window, qtbot, "2")
    _fit_on_the_stale_table(window, qtbot, monkeypatch)
    _set_gain(window, qtbot, "1")

    said, sidecar = export()

    assert "⚠ This table is stale: Calibration changed since these sub-state levels" in said, said
    assert sidecar["cal_gain"] == 2.0
    assert sidecar["stale"].startswith("Calibration changed since these sub-state levels")
