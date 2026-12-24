"""A project saved over a file whose rows all end with the delimiter opens without a warning.

Builds before 2026-12-23 read such a file with one more channel, unnamed and without a value, and
saved a default calibration and a layer for it. The reader leaves the column out now (S11-46), and
the two records then said at every opening, also after a save, that the recording lost a channel.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. ----------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace

import numpy as np
import pytest

from nanoscope.core.project import load_project, save_project
from nanoscope.gui.main_window import MainWindow

FS = 50_000.0
N = 40_000


@pytest.fixture
def windows(qapp, qtbot):
    made = []

    def make() -> MainWindow:
        w = MainWindow()
        qtbot.addWidget(w)
        made.append(w)
        return w

    yield make
    for w in made:
        w._analysis_controller.abort()
        w._dirty = False


def _reopen(windows, qtbot, path) -> MainWindow:
    w = windows()
    with qtbot.waitSignal(w.projectRestored, timeout=60_000):
        w._open_project(str(path))
    qtbot.wait(50)
    return w


def _banner(w) -> str:
    return w._info_bar._label.text() if w._info_bar.isVisibleTo(w) else ""


def _channels_of(path) -> set:
    state = load_project(path)
    return {(type(r).__name__, r.channel) for r in (*state.calibrations, *state.layers)}


@pytest.fixture
def old_project(windows, qtbot, tmp_path):
    """``old_project(**calibration)``: a project as such a build saved it, events included. The
    keywords change its calibration record of the empty channel."""
    x = np.full(N, 100.0) + np.random.default_rng(0).normal(0.0, 1.0, N)
    for start in range(1_000, N - 600, 6_000):
        x[start:start + 300] -= 30.0
    csv = tmp_path / "rig.csv"
    csv.write_text("time,current,\n" + "".join(
        f"{i / FS:.6f},{value:.4f},\n" for i, value in enumerate(x)))
    w = windows()
    with qtbot.waitSignal(w._session.documentOpened, timeout=30_000):
        w.open_paths([str(csv)])
    qtbot.wait(30)
    doc_id = w._session.documents()[0].doc_id
    w._on_selection(doc_id, 0)
    w._analysis_panel.detection_panel.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(w._analysis_controller.finished, timeout=60_000):
        w._analysis_panel.trigger_detection()
    qtbot.wait(20)
    path = tmp_path / "old.nanoscope"
    assert w._write_project(str(path))

    def make(**calibration):
        state = load_project(path)
        of_the_column = dict(channel=1, channel_name="", channel_kind="unknown")
        blank = dict(gain=1.0, offset=0.0, target_units="", note="", kind=None)
        state.calibrations.append(
            replace(state.calibrations[0], **{**of_the_column, **blank, **calibration}))
        state.layers.append(replace(state.layers[0], **{
            **of_the_column, **{k: v for k, v in calibration.items() if k == "channel_name"}}))
        save_project(path, state)
        assert _channels_of(path) == {("CalibrationRec", 0), ("CalibrationRec", 1),
                                      ("LayerRec", 0), ("LayerRec", 1)}, "setup"
        return path

    return make


def test_the_project_opens_and_saves_without_a_word_about_the_column(windows, qtbot, tmp_path,
                                                                     old_project):
    w = _reopen(windows, qtbot, old_project())

    doc_id = w._session.documents()[0].doc_id
    assert len(w._session.results.get(doc_id, 0, "detect.schmitt").payload.df) == 7
    assert _banner(w) == ""

    again = tmp_path / "again.nanoscope"
    assert w._write_project(str(again))
    assert "could not be re-attached" not in w.statusBar().currentMessage()
    assert _channels_of(again) == {("CalibrationRec", 0), ("LayerRec", 0)}


@pytest.mark.parametrize("kept", [dict(gain=2.0), dict(note="electrode replaced"),
                                  dict(channel_name="voltage")])
def test_a_record_that_says_something_is_still_reported_and_kept(windows, qtbot, tmp_path,
                                                                 old_project, kept):
    w = _reopen(windows, qtbot, old_project(**kept))

    assert "name" in _banner(w) and "“rig.csv” calibration (no channel is named" in _banner(w)
    again = tmp_path / "again.nanoscope"
    assert w._write_project(str(again))
    assert ("CalibrationRec", 1) in _channels_of(again)
