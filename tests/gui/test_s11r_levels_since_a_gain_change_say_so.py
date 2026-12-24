"""S11-35, sub-state levels fitted since a gain change: the export says what they rest on.

*Fit sub-state levels* reads the live trace but takes its noise level, event direction and open-pore
settings from the event table. With the gain corrected and detection not re-run, the levels can be
wrong (one level where there are two, four where there are two, negative depths), so their export
says it, and names the step that repairs them. A change of the open-pore estimator is said beside
it: the levels are still measured with the table's own.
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
EVENTS = [(10_000, 10_300), (30_000, 30_250), (50_000, 50_400), (70_000, 70_200)]
OLD_DETECTION = "The events these levels were fitted on were detected under another gain/offset"
ESTIMATOR = "The open-pore estimator changed since this detection ran"


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _open(window, qtbot, tmp_path) -> str:
    """Four events 30 pA below a 100 pA open pore, their second half 42 pA below it."""
    x = np.full(N, 100.0) + np.random.default_rng(0).normal(0.0, 1.5, N)
    for start, end in EVENTS:
        x[start:end] -= 30.0
        x[(start + end) // 2:end] -= 12.0
    t = np.arange(N, dtype=np.float64) / FS
    src = tmp_path / "pore.csv"
    pd.DataFrame({"time": np.round(t, 6), "current": np.round(x, 4)}).to_csv(src, index=False)
    window.open_paths([str(src)])
    qtbot.waitUntil(lambda: window._active_open is None and not window._open_queue,
                    timeout=30_000)
    doc_id = window._session.documents()[0].doc_id
    window._on_selection(doc_id, 0)
    window._analysis_panel.detection_panel.min_dwell_s.setValue(5e-4)
    return doc_id


def _detect(window, qtbot) -> None:
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        window._analysis_panel.trigger_detection()
    qtbot.wait(20)


def _fit(window, qtbot) -> None:
    """Fit the levels, also on a table that has gone stale. The command refuses that, but a project
    saved by a build that did not can hold such a fit, so the export still has to judge it."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(window._analysis_panel, "level_fit_refusal", lambda res: None)
        window._fit_levels()
        qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=60_000)
        qtbot.wait(20)


def _set_gain(window, qtbot, gain: str) -> None:
    calibration = window._calibration_panel
    calibration._gain.setText(gain)
    calibration._units.setText("pA")
    calibration.apply_button.click()
    qtbot.wait(50)


def _change_estimator(window, qtbot) -> None:
    baseline = window._analysis_panel.baseline_panel
    baseline.rough_s.setValue(0.05)
    baseline.base_s.setValue(0.01)
    qtbot.wait(900)


@pytest.fixture
def export(window, monkeypatch, tmp_path):
    """Click *Export sub-state levels*; return ``(rows, sidecar, status line)``."""
    out = tmp_path / "levels.csv"
    monkeypatch.setattr(MW, "ask_export_path", lambda *a, **k: out)

    def run():
        window._sync_export_action()
        assert window._act_export_levels.isEnabled()
        window._act_export_levels.trigger()
        sidecar = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
        return pd.read_csv(out), sidecar, window.statusBar().currentMessage()

    return run


def _assert_two_levels(rows, gain: float) -> None:
    """Both levels of every event, at 30 and 42 pA times the gain below the open pore."""
    assert rows.groupby("event_id").size().tolist() == [2, 2, 2, 2]
    for _, event in rows.groupby("event_id"):
        assert sorted(event["depth_pA"]) == pytest.approx(
            [30.0 * abs(gain), 42.0 * abs(gain)], rel=0.05)


@pytest.mark.parametrize("gain", ["2", "10", "0.1", "-1"])
def test_the_export_says_the_detection_is_old_and_a_rerun_repairs_it(window, qtbot, tmp_path,
                                                                     export, gain):
    _open(window, qtbot, tmp_path)
    _detect(window, qtbot)
    _set_gain(window, qtbot, gain)
    _fit(window, qtbot)

    _, sidecar, said = export()

    assert sidecar["cal_gain"] == float(gain), "the calibration the levels were measured under"
    assert sidecar["stale"].startswith(OLD_DETECTION), sidecar.get("stale")
    assert "Re-run detection and then" in sidecar["stale"]
    assert said.endswith("⚠ This table is stale: " + sidecar["stale"]), said

    _detect(window, qtbot)
    _fit(window, qtbot)
    rows, sidecar, said = export()
    assert "stale" not in said and "stale" not in sidecar, said
    _assert_two_levels(rows, float(gain))


def test_an_estimator_change_is_still_said_after_the_gain_change(window, qtbot, tmp_path, export):
    _open(window, qtbot, tmp_path)
    _detect(window, qtbot)
    _change_estimator(window, qtbot)
    _fit(window, qtbot)
    _, sidecar, _ = export()
    assert sidecar["stale"].startswith(ESTIMATOR), "setup: the estimator alone is said"

    _set_gain(window, qtbot, "2")
    _fit(window, qtbot)
    _, sidecar, said = export()

    assert sidecar["stale"].startswith(OLD_DETECTION) and ESTIMATOR in sidecar["stale"]
    assert said.endswith("⚠ This table is stale: " + sidecar["stale"]), said


def test_an_estimator_change_is_still_said_when_the_gain_is_taken_back(window, qtbot, tmp_path,
                                                                       export):
    """The table is on the live gain again and the fit is not: both are said."""
    _open(window, qtbot, tmp_path)
    _detect(window, qtbot)
    _change_estimator(window, qtbot)
    _set_gain(window, qtbot, "2")
    _fit(window, qtbot)
    _set_gain(window, qtbot, "1")

    _, sidecar, _ = export()

    assert sidecar["stale"].startswith("Calibration changed since these sub-state levels")
    assert ESTIMATOR in sidecar["stale"], sidecar["stale"]


def test_a_typed_open_pore_current_is_to_be_checked_before_the_rerun(window, qtbot, tmp_path,
                                                                     export):
    """A known current typed under the old gain stays as typed, so a re-run would reuse it."""
    _open(window, qtbot, tmp_path)
    _set_gain(window, qtbot, "1")       # declares pA, which a typed current needs
    editor = window._analysis_panel.baseline_panel.reference_editor
    editor.mode.setCurrentIndex(editor.mode.findData("constant"))
    editor.current.setText("100")
    editor.current.editingFinished.emit()
    qtbot.wait(40)
    _detect(window, qtbot)
    _set_gain(window, qtbot, "2")
    _fit(window, qtbot)

    _, sidecar, _ = export()

    assert sidecar["stale"].startswith(OLD_DETECTION), sidecar["stale"]
    assert "check it against this gain/offset first. Re-run detection" in sidecar["stale"]

    # ...and with the current typed again for this gain, the steps the sentence names repair it.
    editor.current.setText("200")
    editor.current.editingFinished.emit()
    qtbot.wait(40)
    _detect(window, qtbot)
    _fit(window, qtbot)
    rows, sidecar, said = export()
    assert "stale" not in said and "stale" not in sidecar, said
    _assert_two_levels(rows, 2.0)


def test_an_automatic_open_pore_is_not_asked_to_be_checked(window, qtbot, tmp_path, export):
    _open(window, qtbot, tmp_path)
    _detect(window, qtbot)
    _set_gain(window, qtbot, "2")
    _fit(window, qtbot)

    _, sidecar, _ = export()

    assert "typed" not in sidecar["stale"], sidecar["stale"]


def test_a_manual_table_is_told_to_be_rebuilt(window, qtbot, tmp_path, export):
    doc_id = _open(window, qtbot, tmp_path)
    for start, end in EVENTS:
        window._file_hand_made_event(doc_id, 0, start, end)
        qtbot.wait(20)
    assert window._analysis_panel.current_detection().module_id == "detect.manual"
    _change_estimator(window, qtbot)
    _set_gain(window, qtbot, "2")
    _fit(window, qtbot)

    _, sidecar, _ = export()

    assert sidecar["stale"].startswith(
        "The events these levels were fitted on were built under another gain/offset")
    assert "Rebuild the Manual table and then" in sidecar["stale"]
    assert "Re-run detection" not in sidecar["stale"]
    assert "estimator changed since this Manual table was built" in sidecar["stale"]

    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        assert window._analysis_panel.rebuild_manual_table() == "started"
    qtbot.wait(20)
    _fit(window, qtbot)
    rows, sidecar, said = export()
    assert "stale" not in said and "stale" not in sidecar, said
    _assert_two_levels(rows, 2.0)
