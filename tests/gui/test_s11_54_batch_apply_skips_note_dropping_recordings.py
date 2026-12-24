"""S11-54 -- "Apply to N matching..." skips and names a recording whose note the write would drop.

Its tooltip and its confirmation said so, but only a write that would DELETE a file was skipped. A
target that keeps its file through another calibrated channel was listed as one to write, raised its
own "Apply will erase 1 calibration note" question in the middle of the batch, and was named nowhere
when that was cancelled.
"""

from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace

import numpy as np

from nanoscope.core.calibration import sidecar_path
from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.calibration_panel import CalibrationPanel

N = 2_000
NOTE = "gain measured against the 1 MOhm resistor on 2026-02-14"


def _open(tmp_path, *names):
    """Two-channel recordings of one layout; returns (session, ids, data paths)."""
    session = Session()
    ids, paths = [], []
    channels = tuple(ChannelInfo(index=i, name=n, raw_units="V", kind=ChannelKind.RAW_VOLTAGE)
                     for i, n in enumerate(("CH2", "CH3")))
    for name in names:
        path = tmp_path / name
        path.write_bytes(b"x,y\n")
        arrays = tuple(np.random.default_rng(i).normal(0.2, 0.01, N).astype(np.float32)
                       for i in range(2))
        meta = RecordingMeta(path=path, format_name="synthetic", n_samples=N,
                             sample_rate_hz=5_000.0, rate_provenance=Provenance.FILE_META,
                             channels=channels)
        ids.append(session.add_document(TraceDocument(meta=meta, channels=arrays)))
        paths.append(path)
    return session, ids, paths


def _calibrated_before(session, doc_id, *, note=""):
    """Both channels calibrated in an earlier sitting, so the file outlives a reset of CH3."""
    session.set_calibration(doc_id, 0, replace(session.calibration(doc_id, 0), gain=5.0))
    session.set_calibration(doc_id, 1, replace(session.calibration(doc_id, 1), gain=1000.0,
                                               target_units="pA", note=note))


def _press_apply_to_matching(qtbot, session, source_id):
    """The source channel is as it opened; its values are sent to the matching recordings."""
    panel = CalibrationPanel(session)
    qtbot.addWidget(panel)
    questions, confirmations = [], []
    panel._confirm_note_loss = lambda path, lost, **kw: questions.append(path.name) or True
    panel._confirm_sidecar_removal = lambda path, **kw: questions.append(path.name) or True
    panel._confirm_apply_to_matching = (
        lambda names, skipped, ch: confirmations.append((list(names), list(skipped))) or True)
    panel.set_selection(source_id, 1)
    panel._btn_apply_all.click()
    return panel, confirmations, questions


def test_the_recording_with_a_note_to_lose_is_skipped_and_named(qtbot, tmp_path):
    session, ids, paths = _open(tmp_path, "cell1.csv", "cell2.csv", "cell3.csv")
    _calibrated_before(session, ids[1], note=NOTE)
    _calibrated_before(session, ids[2])
    before = sidecar_path(paths[1]).read_bytes()

    panel, confirmations, questions = _press_apply_to_matching(qtbot, session, ids[0])

    assert confirmations == [(["cell3.csv"], ["cell2.csv"])]
    assert questions == [], "no per-recording question in the middle of a batch"
    assert sidecar_path(paths[1]).read_bytes() == before, "the noted file is left as it was"
    assert session.calibration(ids[1], 1).gain == 1000.0
    assert session.calibration(ids[2], 1).gain == 1.0, "the other one still gets it"
    line = panel.status_text()
    assert line.startswith("Applied to 1 other recording(s)."), line
    assert "Skipped 1 that would lose a saved calibration file or a note: cell2.csv." in line, line


def test_when_every_recording_would_lose_a_note_nothing_is_written_and_all_are_named(
        qtbot, tmp_path):
    session, ids, paths = _open(tmp_path, "cell1.csv", "cell2.csv", "cell3.csv")
    _calibrated_before(session, ids[1], note=NOTE)
    _calibrated_before(session, ids[2], note="second rig, checked 2026-03-01")
    before = [sidecar_path(p).read_bytes() for p in paths[1:]]

    panel, confirmations, questions = _press_apply_to_matching(qtbot, session, ids[0])

    assert confirmations == [] and questions == [], "nothing to apply means nothing to ask about"
    assert [sidecar_path(p).read_bytes() for p in paths[1:]] == before
    line = panel.status_text()
    assert line.startswith("Nothing applied"), line
    assert "cell2.csv, cell3.csv" in line, line
