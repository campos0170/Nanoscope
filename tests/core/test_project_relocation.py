"""A project that travelled with its recordings finds them beside itself, and only them.

The end-to-end half (a real window) is ``tests/gui/test_project_found_beside.py``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from nanoscope.core.analysis_workspace import fingerprint_frame
from nanoscope.core.identity import fingerprint_source
from nanoscope.core.project import (
    AnalyticalWorkspace, CalibrationRec, DocumentRef, FitRec, LayerRec, ProjectState, ResultRec,
    SegmentRec, WorkspaceArtifact,
)
from nanoscope.core.project_relocation import locate_recordings_beside, rekey_project

OLD = "/Users/colleague/Desktop/study/run1.abf"


def _recording(path: Path, content: bytes = b"samples") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _state(stored: str, original: Path) -> ProjectState:
    return ProjectState(documents=[DocumentRef(stored, None, fingerprint_source(original, 7))])


def _locate(state: ProjectState, folder: Path):
    return locate_recordings_beside(state, folder / "study.nanoscope")


@pytest.mark.parametrize("stored", [
    OLD, r"C:\Users\colleague\Desktop\study\run1.abf", r"\\server\share\study\run1.abf"])
@pytest.mark.parametrize("where", ["run1.abf", "study/run1.abf"])
def test_the_same_recording_is_found_beside_the_project(tmp_path, stored, where):
    here = _recording(tmp_path / where)
    state = _state(stored, here)
    located = _locate(state, tmp_path)
    assert located.found == ((stored, str(here.resolve())),)
    assert located.state.documents[0].path == str(here.resolve())
    assert located.state.documents[0].source == state.documents[0].source
    assert state.documents[0].path == stored, "the caller's state was modified"
    assert "run1.abf" in located.notes()[0]


def test_a_namesake_with_other_contents_is_reported_and_not_used(tmp_path):
    state = _state(OLD, _recording(tmp_path / "elsewhere" / "original", b"samples"))
    _recording(tmp_path / "run1.abf", b"SAMPLES")          # same name, same size
    located = _locate(state, tmp_path)
    assert located.state is state and not located.found
    assert "its contents differ" in located.notes()[0]


def test_the_right_copy_wins_over_a_nearer_namesake(tmp_path):
    right = _recording(tmp_path / "study" / "run1.abf", b"samples")
    _recording(tmp_path / "run1.abf", b"another recording")
    located = _locate(_state(OLD, right), tmp_path)
    assert located.found == ((OLD, str(right.resolve())),)
    assert not located.declined


def test_a_project_without_a_stamp_never_guesses(tmp_path):
    _recording(tmp_path / "run1.abf")
    located = _locate(ProjectState(documents=[DocumentRef(OLD)]), tmp_path)
    assert not located.found
    assert "stored no size and content digest" in located.notes()[0]


def test_a_recording_still_at_its_path_is_left_alone(tmp_path):
    original = _recording(tmp_path / "raw" / "run1.abf")
    _recording(tmp_path / "project" / "run1.abf")
    state = _state(str(original), original)
    located = _locate(state, tmp_path / "project")
    assert located.state is state and located.notes() == []


def test_nothing_beside_the_project_says_nothing(tmp_path):
    state = _state(OLD, _recording(tmp_path / "elsewhere" / "original"))
    located = _locate(state, tmp_path)
    assert located.state is state and located.notes() == []


def test_one_file_never_answers_for_two_recordings(tmp_path):
    """Two byte-identical recordings, one copy: merging them would pool their events."""
    here = _recording(tmp_path / "run1.abf")
    other = "/Users/colleague/Desktop/repeat/run1.abf"
    state = _state(OLD, here)
    state.documents.append(DocumentRef(other, None, state.documents[0].source))
    located = _locate(state, tmp_path)
    assert [d.path for d in located.state.documents] == [str(here.resolve()), other]


def test_every_record_follows_its_recording_and_no_other():
    new, bystander = "/here/run1.abf", "/Volumes/backup" + OLD
    frame = pd.DataFrame({"depth_pA": [1.0]})
    state = ProjectState(
        documents=[DocumentRef(OLD), DocumentRef(bystander)],
        segments=[SegmentRec("seg-1", OLD, 0, 5, "cut")],
        calibrations=[CalibrationRec(OLD, 0, 1.0, 0.0, "pA", "unknown")],
        layers=[LayerRec(OLD, 0, "#fff", True, 0.0), LayerRec(bystander, 0, "#fff", True, 0.0)],
        results=[ResultRec(OLD, 0, "detect.schmitt", frame, provenance={"file": OLD})],
        fits=[FitRec(OLD, 0, "fit.dwell")],
        colours=[{"key": f"{OLD}#0", "slot": 0}, {"key": f"{bystander}#0", "slot": 1}],
        source_labels={f"{OLD}#0@detect.manual": "mine"},
        measurements=pd.DataFrame({"doc_key": pd.array([OLD, "seg-1"], dtype="string")}),
        workspace=AnalyticalWorkspace(
            artifacts=[WorkspaceArtifact("a", "plots", payload={
                "recipe": {"source_key": OLD, "keys": [f"{OLD}#0", f"facet:source:{OLD}"]},
                "model": OLD + ".keras"}, tables={"rows": frame})],
            extra={"event_table_choices_v1": [{"doc_id": OLD}]}),
    )
    got = rekey_project(state, {OLD: new})
    assert [d.path for d in got.documents] == [new, bystander]
    assert got.segments[0].parent_key == new
    assert [got.calibrations[0].doc_id, got.results[0].doc_id, got.fits[0].doc_id] == [new] * 3
    assert [lay.doc_id for lay in got.layers] == [new, bystander]
    assert [c["key"] for c in got.colours] == [f"{new}#0", f"{bystander}#0"]
    assert got.source_labels == {f"{new}#0@detect.manual": "mine"}
    assert list(got.measurements["doc_key"]) == [new, "seg-1"]
    assert got.measurements["doc_key"].dtype == state.measurements["doc_key"].dtype
    payload = got.workspace.artifacts[0].payload
    assert payload["recipe"] == {"source_key": new,
                                 "keys": [f"{new}#0", f"facet:source:{new}"]}
    assert payload["model"] == OLD + ".keras", "a different file was renamed"
    assert got.workspace.extra["event_table_choices_v1"] == [{"doc_id": new}]
    # What was computed is history, and saved figures are stamped over it.
    assert got.results[0].provenance == {"file": OLD}
    assert got.results[0].events is frame


def test_a_hand_measurement_table_its_frozen_copy_and_their_stamp_move_together():
    """A figure refuses a frozen input whose stamp is not the one its recipe quotes."""
    table = pd.DataFrame({"doc_key": pd.array([OLD], dtype="string"), "depth_pA": [1.0]})
    state = ProjectState(measurements=table, workspace=AnalyticalWorkspace(artifacts=[
        WorkspaceArtifact("a", "plots", payload={"stamp": fingerprint_frame(table)},
                          tables={"frozen": table.copy()})]))
    got = rekey_project(state, {OLD: "/here/run1.abf"})
    artifact = got.workspace.artifacts[0]
    assert artifact.payload["stamp"] == fingerprint_frame(got.measurements)
    assert artifact.payload["stamp"] == fingerprint_frame(artifact.tables["frozen"])
    assert artifact.payload["stamp"] != fingerprint_frame(table)
