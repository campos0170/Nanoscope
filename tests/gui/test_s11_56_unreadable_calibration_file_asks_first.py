"""S11-56 -- a calibration file that cannot be read is not replaced without a question.

A ``<recording>.npcal.json`` with a JSON slip (a hand edit that left a trailing comma) is ignored
when the recording opens, with a word only in File info. The next Apply wrote a new file over it,
gain and note included, and said "Applied - saved to ...": the two questions a calibration commit
asks (the file is deleted, a note leaves it) both read the file, and found nothing to lose in one
that does not parse.
"""

from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json

import numpy as np
import pytest

from nanoscope.core.calibration import (
    CalibrationSet,
    load_sidecar,
    sidecar_path,
    sidecar_unreadable,
)
from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.calibration_panel import CalibrationPanel

N = 2_000
NOTE = "250 pA/V, headstage B, measured 2026-03-02"
TRAILING_COMMA = (
    '{"version": 2, "channels": {"0": {"gain": 250.0, "offset": 0.0, "target_units": "pA",\n'
    f'  "note": "{NOTE}"}},}}}}\n')
LATER_VERSION_WITHOUT_A_NOTE = (
    '{"version": 99, "channels": {"0": {"gain": 250.0, "offset": 0.0, "target_units": "pA"}}}')


def _doc(tmp_path, name) -> TraceDocument:
    channel = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    path = tmp_path / name
    path.write_bytes(b"x,y\n")
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=N, sample_rate_hz=10_000.0,
                         rate_provenance=Provenance.FILE_META, channels=(channel,))
    signal = np.random.default_rng(0).normal(0.4, 0.006, N).astype(np.float32)
    return TraceDocument(meta=meta, channels=(signal,))


def _open(tmp_path, *names, written=None):
    """``written``: {name: text} of the calibration files already beside those recordings."""
    for name, text in (written or {}).items():
        sidecar_path(tmp_path / name).write_text(text, encoding="utf-8")
    session = Session()
    ids = [session.add_document(_doc(tmp_path, name)) for name in names]
    return session, ids


def _panel(qtbot, session, doc_id):
    panel = CalibrationPanel(session)
    qtbot.addWidget(panel)
    panel.set_selection(doc_id, 0)
    return panel


@pytest.mark.parametrize("text", [TRAILING_COMMA, LATER_VERSION_WITHOUT_A_NOTE],
                         ids=["trailing comma", "later version"])
def test_apply_asks_before_replacing_it_and_cancel_keeps_the_file(
        qtbot, tmp_path, blocked_modals, text):
    session, (doc_id,) = _open(tmp_path, "pore.csv", written={"pore.csv": text})
    side = sidecar_path(tmp_path / "pore.csv")
    assert any("ignored" in i for i in session.document(doc_id).meta.issues)
    before = side.read_bytes()
    panel = _panel(qtbot, session, doc_id)
    panel._gain.setText("200")
    blocked_modals.clear()
    panel._btn_apply.click()                       # the guard answers the question with Cancel

    assert len(blocked_modals) == 1, blocked_modals
    asked = blocked_modals[0]
    assert "pore.csv.npcal.json, which cannot be read" in asked.text, asked.text
    assert side.read_bytes() == before, "Cancel keeps the file as it was"
    assert panel.status_text() == "Nothing changed."
    assert session.calibration(doc_id, 0).gain == 1.0


def test_confirming_replaces_it(qtbot, tmp_path):
    session, (doc_id,) = _open(tmp_path, "pore.csv", written={"pore.csv": TRAILING_COMMA})
    panel = _panel(qtbot, session, doc_id)
    asked = []
    panel._confirm_unreadable_replace = (
        lambda path, why, **kw: asked.append((path.name, why, kw["action"])) or True)
    panel._gain.setText("200")
    panel._btn_apply.click()

    assert [(name, action) for name, _why, action in asked] == [("pore.csv.npcal.json", "Apply")]
    assert asked[0][1], "the reason it could not be read is shown"
    side = sidecar_path(tmp_path / "pore.csv")
    assert json.loads(side.read_text(encoding="utf-8"))["channels"]["0"]["gain"] == 200.0
    assert panel.status_text() == f"Applied · saved to {side.name}"


def test_a_file_the_open_read_asks_nothing(qtbot, tmp_path, blocked_modals):
    good = json.dumps({"version": 2, "channels": {"0": {
        "gain": 250.0, "offset": 0.0, "target_units": "pA", "note": ""}}})
    session, (doc_id,) = _open(tmp_path, "pore.csv", written={"pore.csv": good})
    panel = _panel(qtbot, session, doc_id)
    panel._gain.setText("200")
    blocked_modals.clear()
    panel._btn_apply.click()

    assert blocked_modals == []
    assert panel.status_text() == "Applied · saved to pore.csv.npcal.json"


def test_apply_to_matching_skips_and_names_a_recording_with_an_unreadable_file(qtbot, tmp_path):
    session, ids = _open(tmp_path, "cell1.csv", "cell2.csv", "cell3.csv",
                         written={"cell2.csv": TRAILING_COMMA})
    before = sidecar_path(tmp_path / "cell2.csv").read_bytes()
    panel = _panel(qtbot, session, ids[0])
    questions, confirmations = [], []
    panel._confirm_unreadable_replace = lambda path, why, **kw: questions.append(path) or True
    panel._confirm_apply_to_matching = (
        lambda names, skipped, ch: confirmations.append((list(names), list(skipped))) or True)
    panel._gain.setText("200")
    panel._btn_apply_all.click()

    assert confirmations == [(["cell3.csv"], ["cell2.csv"])]
    assert questions == [], "no per-recording question in the middle of a batch"
    assert sidecar_path(tmp_path / "cell2.csv").read_bytes() == before
    assert session.calibration(ids[1], 0).gain == 1.0
    assert session.calibration(ids[2], 0).gain == 200.0
    assert "Skipped 1" in panel.status_text() and "cell2.csv" in panel.status_text()


@pytest.mark.parametrize("text", [
    TRAILING_COMMA,
    "not json at all",
    "[1]",
    '"text"',
    '{"version": 99, "channels": {}}',
    '{"version": true, "channels": {}}',
    '{"channels": {}}',
    '{"version": 2}',
    '{"version": 2, "channels": []}',
    '{"version": 2, "channels": {"0": {"gain": NaN, "offset": 0.0}}}',
])
def test_the_question_covers_exactly_the_files_an_open_refuses_whole(tmp_path, text):
    data = tmp_path / "pore.csv"
    sidecar_path(data).write_text(text, encoding="utf-8")
    calib = CalibrationSet()
    issues = load_sidecar(data, "doc", calib, _doc(tmp_path, "pore.csv").meta.channels)

    assert len(issues) == 1 and "ignored" in issues[0], issues
    assert sidecar_unreadable(data), text


@pytest.mark.parametrize("text", [
    '{"version": 2, "channels": {}}',
    '{"version": 1, "channels": {"0": {"gain": 2.0, "offset": 0.0}}}',
    '{"version": 2, "channels": {"0": {"gain": "not a number", "offset": 0.0}}}',
])
def test_a_file_the_open_reads_is_not_called_unreadable(tmp_path, text):
    data = tmp_path / "pore.csv"
    sidecar_path(data).write_text(text, encoding="utf-8")
    assert sidecar_unreadable(data) is None


def test_no_file_at_all_is_not_unreadable(tmp_path):
    assert sidecar_unreadable(tmp_path / "pore.csv") is None
