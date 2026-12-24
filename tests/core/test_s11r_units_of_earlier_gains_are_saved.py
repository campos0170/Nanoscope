"""What a channel called its unit under its earlier gains goes into the project and comes back.

A unit label leaves the numbers as they are: a table measured under an earlier gain is named by
what the recording last called its unit under that gain. Only the session knew that, so a reopened
project named such a table by the stamp of its run: pA over numbers in nA where the unit had been
corrected after the run. Synthetic data only."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from nanoscope.core.calibration import ChannelCalibration
from nanoscope.core.document import TraceDocument
from nanoscope.core.project import (
    AnalyticalWorkspace, DocumentRef, ProjectState, load_project, save_project,
)
from nanoscope.core.project_relocation import rekey_project
from nanoscope.core.segment import persistent_key
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.core.unit_label_state import (
    UNREADABLE_KEY, WORKSPACE_KEY, capture_unit_labels, prepare_unit_label_workspace,
    restore_unit_labels,
)


def _doc(path, *names, kind=ChannelKind.CURRENT):
    infos = tuple(ChannelInfo(i, name, "", kind) for i, name in enumerate(names))
    data = np.zeros(1000, dtype=np.float32)
    meta = RecordingMeta(path, "Text trace", len(data), 100.0, Provenance.MEASURED, infos)
    return TraceDocument(meta, (data,) * len(infos))


def _live(tmp_path, *names, name="recording.csv"):
    session = Session()
    doc = _doc(tmp_path / name, *(names or ("current",)))
    return session, doc, session.add_document(doc)


def _calibrate(session, doc_id, *steps, ch=0):
    for gain, unit in steps:
        session.set_calibration(doc_id, ch, ChannelCalibration(gain=gain, target_units=unit),
                                write_sidecar=False)


CORRECTED = ((0.1, "pA"), (0.1, "nA"), (100.0, "pA"))


def test_the_unit_of_an_earlier_gain_survives_the_project(qapp, tmp_path):
    session, doc, doc_id = _live(tmp_path)
    _calibrate(session, doc_id, *CORRECTED)
    records = capture_unit_labels(session)
    assert records == [{"doc_id": persistent_key(doc), "channel": 0, "channel_name": "current",
                        "channel_kind": "current", "labels": [[0.1, 0.0, "nA"]]}], (
        "the corrected unit, and not the calibration the channel has now")

    state = ProjectState(documents=[DocumentRef(persistent_key(doc))],
                         workspace=AnalyticalWorkspace(extra={WORKSPACE_KEY: records}))
    saved = load_project(save_project(tmp_path / "s.nanoscope", state)).workspace.extra

    again, _doc_again, again_id = _live(tmp_path)
    assert restore_unit_labels(again, again_id, saved[WORKSPACE_KEY]) == ()
    _calibrate(again, again_id, (100.0, "pA"))
    assert again.unit_label_under(again_id, 0, (0.1, 0.0)) == "nA"
    assert capture_unit_labels(again, saved[WORKSPACE_KEY]) == records


@pytest.mark.parametrize("steps", [(), ((0.1, "nA"),), ((0.1, "pA"), (0.1, "nA"), (0.1, ""))])
def test_nothing_is_saved_while_there_is_only_one_gain(qapp, tmp_path, steps):
    session, _doc_, doc_id = _live(tmp_path)
    _calibrate(session, doc_id, *steps)
    assert capture_unit_labels(session) == []


def test_the_projects_calibration_has_the_last_word_on_its_own_gain(qapp, tmp_path):
    """An older version keeps the section but does not update it, so it can hold a label for the
    gain the recording has now."""
    session, doc, doc_id = _live(tmp_path)
    restore_unit_labels(session, doc_id, [
        {"doc_id": persistent_key(doc), "channel": 0, "channel_name": "current",
         "channel_kind": "current", "labels": [[0.1, 0.0, "nA"], [0.5, 0.0, "nA"]]}])
    _calibrate(session, doc_id, (0.1, "pA"))
    assert session.unit_labels(doc_id, 0) == {(0.1, 0.0): "pA", (0.5, 0.0): "nA"}


def test_the_record_of_a_recording_that_is_not_open_is_kept(qapp, tmp_path):
    session, _doc_, doc_id = _live(tmp_path)
    _calibrate(session, doc_id, *CORRECTED)
    records = capture_unit_labels(session)

    other, _other_doc, other_id = _live(tmp_path, name="other.csv")
    _calibrate(other, other_id, (1.0, ""), (2.0, "pA"))
    merged = capture_unit_labels(other, records)
    assert merged[:-1] == records and merged[-1]["labels"] == [[1.0, 0.0, ""]]

    session.close_document(doc_id)
    assert capture_unit_labels(session, records) == records


def test_what_the_session_knows_replaces_what_was_saved(qapp, tmp_path):
    session, doc, doc_id = _live(tmp_path)
    _calibrate(session, doc_id, *CORRECTED)
    records = capture_unit_labels(session)

    _calibrate(session, doc_id, (0.1, "fA"), (100.0, "pA"))
    assert [rec["labels"] for rec in capture_unit_labels(session, records)] == [[[0.1, 0.0, "fA"]]]

    fresh, _doc_again, _id = _live(tmp_path)               # opened by hand: it knows nothing
    assert capture_unit_labels(fresh, records) == [], "an old answer must not outlive its session"


def test_a_recording_opened_by_hand_keeps_the_units_of_its_waiting_tables(qapp, tmp_path):
    """The project could not reopen it, so its tables go back into the file as they were."""
    session, doc, doc_id = _live(tmp_path)
    _calibrate(session, doc_id, (0.1, "nA"), (0.2, "nA"), (100.0, "pA"))
    records = capture_unit_labels(session)
    keys = {persistent_key(doc)}

    fresh, _doc_again, fresh_id = _live(tmp_path)
    kept = capture_unit_labels(fresh, records, unrestored=keys)
    assert kept == records == capture_unit_labels(fresh, kept, unrestored=keys)
    _calibrate(fresh, fresh_id, (0.2, "fA"), (7.0, "pA"))
    merged = capture_unit_labels(fresh, kept, unrestored=keys)
    assert [rec["labels"] for rec in merged] == [[[0.1, 0.0, "nA"], [0.2, 0.0, "fA"]]]
    assert capture_unit_labels(fresh, merged, unrestored=keys) == merged


def test_two_channels_of_one_name_keep_a_record_each(qapp, tmp_path):
    session, doc, doc_id = _live(tmp_path, "current", "current")
    for ch, unit in enumerate(("nA", "fA")):
        _calibrate(session, doc_id, (0.1, unit), (2.0, "pA"), ch=ch)
    records = capture_unit_labels(session, capture_unit_labels(session))
    assert [(rec["channel"], rec["labels"]) for rec in records] == [
        (0, [[0.1, 0.0, "nA"]]), (1, [[0.1, 0.0, "fA"]])]

    again, _doc_again, again_id = _live(tmp_path, "current", "current")
    restore_unit_labels(again, again_id, records)
    assert [again.unit_label_under(again_id, ch, (0.1, 0.0)) for ch in (0, 1)] == ["nA", "fA"]


def test_a_record_follows_its_channel_and_waits_for_one_that_is_gone(qapp, tmp_path):
    session, _doc_, doc_id = _live(tmp_path, "current", "second")
    _calibrate(session, doc_id, *CORRECTED)
    records = capture_unit_labels(session)

    turned, _turned_doc, turned_id = _live(tmp_path, "second", "current")
    assert restore_unit_labels(turned, turned_id, records) == ()
    assert turned.unit_label_under(turned_id, 1, (0.1, 0.0)) == "nA"
    assert turned.unit_label_under(turned_id, 0, (0.1, 0.0)) is None

    without, _without_doc, without_id = _live(tmp_path, "second")
    assert restore_unit_labels(without, without_id, records) == ()
    assert without.unit_labels(without_id, 0) == {}
    assert capture_unit_labels(without, records) == records


def test_a_segment_has_its_own_record(qapp, tmp_path):
    session, doc, doc_id = _live(tmp_path)
    _calibrate(session, doc_id, (0.1, "nA"))
    segment = session.create_segment(doc_id, 100, 400, name="part")
    _calibrate(session, segment, (0.1, "fA"), (3.0, "pA"))
    records = capture_unit_labels(session)
    uid = persistent_key(session.document(segment))
    assert [rec["doc_id"] for rec in records] == [uid]

    again, _doc_again, again_id = _live(tmp_path)
    assert restore_unit_labels(again, again_id, records) == () and not again.unit_labels(again_id, 0)
    restore_unit_labels(again, again_id, records, match_key=uid)
    assert again.unit_label_under(again_id, 0, (0.1, 0.0)) == "fA"


def test_a_record_follows_its_recording_to_another_folder(qapp, tmp_path):
    session, doc, doc_id = _live(tmp_path)
    _calibrate(session, doc_id, *CORRECTED)
    state = ProjectState(workspace=AnalyticalWorkspace(
        extra={WORKSPACE_KEY: capture_unit_labels(session)}))
    moved = str(tmp_path / "elsewhere" / "recording.csv")
    found = rekey_project(state, {persistent_key(doc): moved})
    assert found.workspace.extra[WORKSPACE_KEY][0]["doc_id"] == moved


def test_damaged_and_future_entries_are_kept_and_never_applied(qapp, tmp_path):
    session, doc, doc_id = _live(tmp_path)
    good = {"doc_id": persistent_key(doc), "channel": 0, "channel_name": "current",
            "channel_kind": "current", "labels": [[0.1, 0.0, "nA"]]}
    damaged = [{**good, "labels": labels} for labels in (
        None, 5, "nA", {"0.1": "nA"}, [[0.1, "nA"]], [[0.1, 0.0, 7]], [[0.0, 0.0, "nA"]],
        [[float("nan"), 0.0, "nA"]], [["x", 0.0, "nA"]], [[0.1, None, "nA"]],
        [[10 ** 400, 0.0, "nA"]])]                          # too long for a float
    damaged += [{**good, "future": 1}, {k: v for k, v in good.items() if k != "channel"},
                {**good, "channel": "first"}, {**good, "channel": float("inf")}]
    strange = [None, 3, "pore.csv", ["pore.csv"]]
    saved = [*strange, *damaged]
    before = deepcopy(saved)

    messages = restore_unit_labels(session, doc_id, saved)

    assert session.unit_labels(doc_id, 0) == {}
    assert len(messages) == len(saved)
    assert sum(message.startswith(doc.display_name) for message in messages) == len(damaged)
    _calibrate(session, doc_id, *CORRECTED)
    kept = capture_unit_labels(session, saved)
    assert repr(kept[:-1]) == repr(before) and kept[-1]["labels"] == [[0.1, 0.0, "nA"]]


@pytest.mark.parametrize("unreadable", [None, {}, "unknown", 3])
def test_an_unreadable_section_is_quarantined_never_overwritten(qapp, tmp_path, unreadable):
    extra = {WORKSPACE_KEY: unreadable, UNREADABLE_KEY: {"older": True}}
    assert prepare_unit_label_workspace(extra)
    assert extra[WORKSPACE_KEY] == []
    assert extra[UNREADABLE_KEY] == {"older": True} and extra[UNREADABLE_KEY + "_1"] == unreadable
    assert prepare_unit_label_workspace({}) == () and prepare_unit_label_workspace(extra) == ()
    session, _doc_, doc_id = _live(tmp_path)
    assert len(restore_unit_labels(session, doc_id, unreadable)) == 1
    if unreadable is not None:
        with pytest.raises(ValueError, match="unreadable"):
            capture_unit_labels(session, unreadable)
