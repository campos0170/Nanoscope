"""Sweep 11, S11-83: with no recording open (or none selected), nothing speaks of "this recording".

The Preprocess stage read "No current channel on this recording to filter." beside Calibrate and
Detect saying "Open and select a recording first.", and the calibration chip said "This recording
has no live current channel to calibrate." and pointed at a control with no channel to act on.
The first-analysis guide's "Show Open-pore baseline" button takes its reason from the same status.

SYNTHETIC ONLY: the one recording is an array in a ``TraceDocument``.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  (Qt bootstrap before any Qt import)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.status_chip import CalibrationChip
from nanoscope.gui.workflow_status import Stage, compute_status

OPEN_A_RECORDING = "Open and select a recording first."


def _session(folder, *, with_a_recording: bool) -> Session:
    session = Session()
    if with_a_recording:
        info = ChannelInfo(index=0, name="IN15", raw_units="pA", kind=ChannelKind.CURRENT)
        meta = RecordingMeta(path=folder / "a.dat", format_name="synthetic", n_samples=100,
                             sample_rate_hz=1000.0, rate_provenance=Provenance.FILE_META,
                             channels=(info,))
        session.add_document(TraceDocument(meta=meta, channels=(np.zeros(100, np.float32),)))
    return session


@pytest.fixture(params=[False, True], ids=["nothing_open", "open_but_not_selected"])
def status(request, tmp_path):
    return compute_status(_session(tmp_path, with_a_recording=request.param), None, None)


def test_the_three_locked_stages_give_the_same_reason(status):
    for stage in (Stage.CALIBRATE, Stage.FILTER, Stage.DETECT):
        assert status.stage(stage).reason == OPEN_A_RECORDING, stage


def test_the_calibration_chip_does_not_speak_of_this_recording(qtbot, status):
    chip = CalibrationChip()
    qtbot.addWidget(chip)

    chip.set_status(status.calibration)

    assert chip.toolTip() == OPEN_A_RECORDING + "\nClick to open the Calibration panel."
    assert chip.text() == "No current channel"
