"""The locked stages say what to DO, not only what is wrong.

[MEASURED] 2026-12-16, on the owner's own Yokogawa CSV opened through this tree: the file
declares both of its channels in volts and neither as a current — which is the truth, an
amplifier's current output IS volts on the wire — so CALIBRATE, FILTER and DETECT all locked
with

    "No current channel on this recording to detect on."

and nothing on any of the four surfaces a stuck user reads said that one combo, two panels away,
turns all three back on. The same app already does this properly in
``MeasurePanel._non_current_export_refusal``, which refuses and then names both ways out.

These pin the remedy onto the sentence, in ONE spelling shared by the strip and the chip, and
pin the two cases where it must stay off: a recording that cannot act on it, and no recording
at all.
"""

from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.status_chip import CalibrationChip
from nanoscope.gui.workflow_status import (
    DECLARE_THE_CURRENT,
    CalibrationState,
    CalibrationStatus,
    Stage,
    compute_status,
)

FS = 5_000.0
N = 1_000
LOCKED = (Stage.CALIBRATE, Stage.FILTER, Stage.DETECT)


def _doc(tmp_path, *, dead=False) -> TraceDocument:
    """A Yokogawa-shaped recording: two channels, both raw ADC volts, neither a current."""
    channels = tuple(
        ChannelInfo(index=i, name=n, raw_units="V", kind=ChannelKind.RAW_VOLTAGE,
                    is_dead=dead, dead_reason="constant 0.0" if dead else None)
        for i, n in enumerate(("CH2", "CH3")))
    arrs = tuple(np.zeros(N, dtype=np.float32) if dead
                 else np.random.default_rng(i).normal(0.2, 0.01, N).astype(np.float32)
                 for i in range(2))
    meta = RecordingMeta(path=tmp_path / "cell1.csv", format_name="Text trace", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=channels)
    return TraceDocument(meta=meta, channels=arrs)


def test_every_locked_stage_names_the_control_that_unlocks_it(tmp_path):
    s = Session()
    did = s.add_document(_doc(tmp_path))
    st = compute_status(s, did, None)
    assert st.calibration.state is CalibrationState.NO_CHANNEL
    for stage in LOCKED:
        reason = st.stage(stage).reason
        assert not st.stage(stage).available, stage
        assert "No current channel on this recording" in reason, reason
        assert DECLARE_THE_CURRENT in reason, reason
        assert "Treat this channel as: current" in reason, reason


def test_the_remedy_is_one_sentence_the_strip_and_the_chip_share(qapp, tmp_path):
    """The chip must not spell it its own way: S7-D3 ended one drift between these two
    surfaces and a second copy of this sentence would start another."""
    s = Session()
    did = s.add_document(_doc(tmp_path))
    st = compute_status(s, did, None)
    chip = CalibrationChip()
    try:
        chip.set_status(st.calibration)
        assert DECLARE_THE_CURRENT in chip.toolTip()
        assert DECLARE_THE_CURRENT in st.stage(Stage.DETECT).reason
    finally:
        chip.deleteLater()


def test_a_recording_whose_channels_are_all_dead_is_not_sent_to_the_combo(tmp_path):
    """Declaring a DEAD channel the current unlocks nothing — ``Session.is_live_current``
    requires a live one — so advice that cannot work is worse than the bare statement."""
    s = Session()
    did = s.add_document(_doc(tmp_path, dead=True))
    st = compute_status(s, did, None)
    for stage in LOCKED:
        reason = st.stage(stage).reason
        assert "No current channel on this recording" in reason, reason
        assert DECLARE_THE_CURRENT not in reason, reason


def test_the_chip_of_an_all_dead_recording_does_not_offer_it_either(qapp, tmp_path):
    """The chip's generic tooltip carries the remedy unconditionally — a static map cannot
    know every channel here is dead — so ``compute_status`` spells the sentence out for this
    case rather than let the chip send the user where the strip just, correctly, did not."""
    s = Session()
    did = s.add_document(_doc(tmp_path, dead=True))
    st = compute_status(s, did, None)
    chip = CalibrationChip()
    try:
        chip.set_status(st.calibration)
        assert DECLARE_THE_CURRENT not in chip.toolTip(), chip.toolTip()
        assert "No current channel on this recording" in chip.toolTip()
    finally:
        chip.deleteLater()


def test_with_nothing_open_there_is_nothing_to_declare(tmp_path):
    """The advice is about a recording. With none open the stages say so instead."""
    st = compute_status(Session(), None, None)
    for stage in LOCKED:
        assert DECLARE_THE_CURRENT not in st.stage(stage).reason, stage
    # ...and the chip is not told to say "this recording" about a recording there is none of:
    # its generic tooltip does (S11-83), so it is given the stages' own sentence.
    assert st.calibration.issue == "Open and select a recording first."


def test_the_remedy_goes_away_once_a_current_channel_exists(tmp_path):
    """It is advice for a state, not decoration: once the user has declared the channel the
    stages have something else to say."""
    from nanoscope.core.calibration import ChannelCalibration

    s = Session()
    did = s.add_document(_doc(tmp_path))
    s.set_calibration(did, 1, ChannelCalibration(kind=ChannelKind.CURRENT),
                      write_sidecar=False)
    st = compute_status(s, did, None)
    for stage in LOCKED:
        assert st.stage(stage).available, stage
        assert DECLARE_THE_CURRENT not in st.stage(stage).reason, stage


def test_an_override_that_took_the_current_away_still_names_the_way_back(tmp_path):
    """The cause clause and the remedy are not alternatives: the user who set the override
    is exactly the user who needs to know where it lives."""
    from nanoscope.core.calibration import ChannelCalibration

    s = Session()
    did = s.add_document(_doc(tmp_path))
    s.set_calibration(did, 1, ChannelCalibration(kind=ChannelKind.VOLTAGE),
                      write_sidecar=False)
    st = compute_status(s, did, None)
    reason = st.stage(Stage.DETECT).reason
    assert "Calibration-panel override" in reason, reason
    assert DECLARE_THE_CURRENT in reason, reason
    assert st.calibration.issue.endswith(DECLARE_THE_CURRENT), st.calibration.issue
