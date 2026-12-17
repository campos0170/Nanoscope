"""One declaration, a whole folder of recordings: *Apply to N matching…* on the Calibration tab.

THE CASE. A rig writes one file per cell, and the thing those files cannot say is which of their
channels is the ionic current — a Yokogawa's `VUnit` is `V` for both, because an amplifier's
current output is volts on the wire. So the user declares it by hand, on this tab, once per
recording. [MEASURED] 2026-12-16 on the owner's eight FL993 exports: identical channel layout
(`CH2`/`CH3`, both raw volts), identical declaration, eight identical trips through this panel,
and nothing in the app able to say "and the other seven".

What these pin is as much what the button must NOT do: it must not reach a recording whose
channels are a different shape, it must not write without being told, and it must not delete a
saved calibration file (or drop a note out of one) in a batch where the confirmations written for
a single recording would arrive seven at a time and be answered by reflex.
"""

from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json

import numpy as np
import pytest

from nanoscope.core.calibration import ChannelCalibration, sidecar_path
from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.calibration_panel import CalibrationPanel

FS = 5_000.0
N = 2_000
NOTE = "gain measured against the 1 MOhm resistor — do not lose this"


def _doc(tmp_path, name, *, names=("CH2", "CH3"), units="V",
         kind=ChannelKind.RAW_VOLTAGE) -> TraceDocument:
    """A two-channel recording shaped like a Yokogawa export: both channels raw volts, neither
    declared a current."""
    channels = tuple(ChannelInfo(index=i, name=n, raw_units=units, kind=kind)
                     for i, n in enumerate(names))
    rng = np.random.default_rng(len(name))
    arrs = tuple(rng.normal(0.2, 0.01, N).astype(np.float32) for _ in names)
    (tmp_path / name).write_bytes(b"x,y\n")
    meta = RecordingMeta(path=tmp_path / name, format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=channels)
    return TraceDocument(meta=meta, channels=arrs)


def _session(tmp_path, *names, **kw):
    s = Session()
    ids = [s.add_document(_doc(tmp_path, n, **kw)) for n in names]
    return s, ids


def _panel(qtbot, session, doc_id, channel=1, *, confirm=True):
    p = CalibrationPanel(session)
    qtbot.addWidget(p)
    p._confirm_sidecar_removal = lambda path, **kw: True
    p._confirm_note_loss = lambda path, lost, **kw: True
    #: The seam the batch asks through; the real one lists the recordings it would write to.
    p._confirm_apply_to_matching = lambda names, skipped, ch: confirm
    p.set_selection(doc_id, channel)
    return p


def _declare_current(panel):
    """Fill the boxes the way a user declaring the current channel does."""
    panel._gain.setText("1")
    panel._offset.setText("0")
    panel._units.setText("pA")
    idx = panel._treat_as.findData(ChannelKind.CURRENT)
    assert idx >= 0, "the kind combo must offer 'current'"
    panel._treat_as.setCurrentIndex(idx)


def _defaults_into_boxes(panel, session, doc_id, ch):
    """Put this channel's OPENED defaults in the boxes, with no kind override — what a user
    types when they mean "as the file declares". Committed to a recording that has a saved
    calibration, this is the write that deletes its file."""
    opened = session.opened_default(doc_id, ch)
    panel._gain.setText(f"{opened.gain:g}")
    panel._offset.setText(f"{opened.offset:g}")
    panel._units.setText(opened.target_units)
    idx = panel._treat_as.findData(None)
    assert idx >= 0, "the kind combo must offer 'as the file declares'"
    panel._treat_as.setCurrentIndex(idx)


# ================================================================================================
# who the button can reach
# ================================================================================================
def test_one_open_recording_has_nothing_to_apply_to(qtbot, tmp_path):
    s, (a,) = _session(tmp_path, "cell1.csv")
    p = _panel(qtbot, s, a)
    assert p._matching_targets() == []
    assert not p._btn_apply_all.isEnabled()
    assert "No other open recording" in p._btn_apply_all.toolTip()


def test_the_button_names_how_many_recordings_it_would_write_to(qtbot, tmp_path):
    """The count is IN THE LABEL: this writes a file next to the user's data for every
    recording it reaches, and how many that is must be legible before it is pressed."""
    s, ids = _session(tmp_path, "cell1.csv", "cell2.csv", "cell3.csv")
    p = _panel(qtbot, s, ids[0])
    assert [name for _, name in p._matching_targets()] == ["cell2.csv", "cell3.csv"]
    assert p._btn_apply_all.isEnabled()
    assert p._btn_apply_all.text() == "Apply to 2 matching…"


def test_a_differently_shaped_recording_is_not_a_target(qtbot, tmp_path):
    """Same channel count, different names: a calibration that converts 'CH3' says nothing
    about a channel called 'IN15', and guessing that it does is how a gain lands on the wrong
    signal."""
    s = Session()
    a = s.add_document(_doc(tmp_path, "cell1.csv"))
    s.add_document(_doc(tmp_path, "other.abf", names=("IN14", "IN15"), units="pA",
                        kind=ChannelKind.CURRENT))
    p = _panel(qtbot, s, a)
    assert p._matching_targets() == []


def test_closing_a_recording_updates_the_count(qtbot, tmp_path):
    s, ids = _session(tmp_path, "cell1.csv", "cell2.csv", "cell3.csv")
    p = _panel(qtbot, s, ids[0])
    assert p._btn_apply_all.text() == "Apply to 2 matching…"
    s.close_document(ids[2])
    assert p._btn_apply_all.text() == "Apply to 1 matching…"


# ================================================================================================
# what it writes
# ================================================================================================
def test_the_declaration_reaches_every_matching_recording(qtbot, tmp_path):
    s, ids = _session(tmp_path, "cell1.csv", "cell2.csv", "cell3.csv")
    p = _panel(qtbot, s, ids[0])
    _declare_current(p)
    p._apply()                      # the selected one, as always
    p._apply_to_matching()          # ...and its twins

    for did in ids:
        assert s.effective_kind(did, 1) is ChannelKind.CURRENT
        assert s.calibration(did, 1).target_units == "pA"
        assert s.resolve_current_channel(did, None) == 1, "the pipeline unlocks on each"
    for name in ("cell2.csv", "cell3.csv"):
        stored = json.loads(sidecar_path(tmp_path / name).read_text())
        assert stored["channels"]["1"]["treat_as_kind"] == "current"
    assert "Applied to 2 other recording(s)." in p.status_text()


def test_the_untouched_channel_of_a_target_is_left_alone(qtbot, tmp_path):
    """It applies to the SAME channel index, and only that one."""
    s, ids = _session(tmp_path, "cell1.csv", "cell2.csv")
    p = _panel(qtbot, s, ids[0])
    _declare_current(p)
    p._apply_to_matching()
    assert s.effective_kind(ids[1], 0) is ChannelKind.RAW_VOLTAGE


def test_declining_the_confirmation_writes_nothing(qtbot, tmp_path):
    s, ids = _session(tmp_path, "cell1.csv", "cell2.csv")
    p = _panel(qtbot, s, ids[0], confirm=False)
    _declare_current(p)
    p._apply_to_matching()
    assert s.effective_kind(ids[1], 1) is ChannelKind.RAW_VOLTAGE
    assert not sidecar_path(tmp_path / "cell2.csv").exists()
    assert p.status_text() == "Nothing changed."


def test_each_recording_gets_its_own_undoable_step(qtbot, tmp_path):
    """MainWindow scopes an undo step per (recording, channel) off ``commitStarting``; the
    batch emits one per recording, so Edit ▸ Undo can take them back one at a time."""
    s, ids = _session(tmp_path, "cell1.csv", "cell2.csv", "cell3.csv")
    p = _panel(qtbot, s, ids[0])
    seen: list[tuple[str, int, str]] = []
    p.commitStarting.connect(lambda d, c, a: seen.append((d, c, a)))
    _declare_current(p)
    p._apply_to_matching()
    assert seen == [(ids[1], 1, "Apply"), (ids[2], 1, "Apply")]


# ================================================================================================
# what it refuses to do in a batch
# ================================================================================================
def test_a_target_keeps_its_own_note(qtbot, tmp_path):
    """THE defect the first draft of this feature had. A note is evidence about ONE channel —
    "measured against the 1 MOhm resistor" — so the batch must not carry the selected
    channel's note onto the others. It did: every target came out holding cell1's note and
    its own was gone from a file nothing reported as changed."""
    s, ids = _session(tmp_path, "cell1.csv", "cell2.csv")
    s.set_calibration(ids[1], 1, ChannelCalibration(gain=2.0, offset=0.0, target_units="pA",
                                                    note=NOTE))
    p = _panel(qtbot, s, ids[0])
    _declare_current(p)
    p._apply_to_matching()

    assert s.calibration(ids[1], 1).note == NOTE, "cell2's own note survives"
    assert s.calibration(ids[1], 1).gain == 1.0, "...while the numbers it was sent do arrive"
    assert s.effective_kind(ids[1], 1) is ChannelKind.CURRENT
    assert json.loads(sidecar_path(tmp_path / "cell2.csv").read_text())[
        "channels"]["1"]["note"] == NOTE


def test_a_recording_whose_saved_file_would_be_deleted_is_skipped_and_named(qtbot, tmp_path):
    """Committing defaults everywhere DELETES the user's .npcal.json. The confirmation that
    guards it is written for one recording in front of the user; in a batch it is not raised
    seven times — the recording is skipped, by name, and the rest still go through."""
    s, ids = _session(tmp_path, "cell1.csv", "cell2.csv", "cell3.csv")
    s.set_calibration(ids[1], 1, ChannelCalibration(gain=2.0, offset=0.0, target_units="pA"))
    assert sidecar_path(tmp_path / "cell2.csv").exists()

    p = _panel(qtbot, s, ids[0])
    _defaults_into_boxes(p, s, ids[0], 1)
    p._apply_to_matching()

    assert sidecar_path(tmp_path / "cell2.csv").exists(), "cell2's file is untouched"
    assert s.calibration(ids[1], 1).gain == 2.0
    assert "Skipped 1" in p.status_text() and "cell2.csv" in p.status_text()


def test_a_batch_that_could_only_destroy_writes_nothing_at_all(qtbot, tmp_path):
    s, ids = _session(tmp_path, "cell1.csv", "cell2.csv")
    s.set_calibration(ids[1], 1, ChannelCalibration(gain=2.0, offset=0.0, target_units="pA"))
    p = _panel(qtbot, s, ids[0])
    _defaults_into_boxes(p, s, ids[0], 1)
    asked: list[int] = []
    p._confirm_apply_to_matching = lambda names, skipped, ch: asked.append(1) or True
    p._apply_to_matching()
    assert asked == [], "nothing to apply means nothing to ask about"
    assert sidecar_path(tmp_path / "cell2.csv").exists()
    assert "Nothing applied" in p.status_text()


def test_the_batch_commits_through_the_one_guarded_path(qtbot, tmp_path):
    """The AST guard in test_sidecar_safety pins ``set_calibration`` to ``_commit``; this is
    the behavioural half — the batch really does go through it, so a target that WOULD delete
    a sidecar still meets the confirmation rather than slipping past it."""
    s, ids = _session(tmp_path, "cell1.csv", "cell2.csv")
    p = _panel(qtbot, s, ids[0])
    calls: list[tuple] = []
    real = p._commit
    p._commit = lambda cal, **kw: calls.append(kw.get("target")) or real(cal, **kw)
    _declare_current(p)
    p._apply_to_matching()
    assert calls == [(ids[1], 1)]
