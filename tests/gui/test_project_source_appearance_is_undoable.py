"""A project source's NAME and COLOUR are undoable.

The fourth gap of the 2026-12-17 undo audit. A recording's project alias and ink are kept in
two registries on the session, keyed by the PERSISTENT source key, and three doors wrote them
with no step of any kind: the shared appearance editor's "project default" button, the Plots
window's two source buttons, and the File Manager's own "Layer colour…" — which does not even
go through ``Session.set_source_appearance``, so it announces nothing at all.

Project-wide, not per recording: a project deliberately keeps the appearance of a source whose
recording is closed (the Project sources table lists those), so there is no recording for the
"never change a recording that is not on screen" rule to protect.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.main_window_shared import _SOURCE_APPEARANCE_SCOPE

FS = 50_000.0


def _doc(tmp_path, *, name="appearance.dat") -> TraceDocument:
    signal = np.full(20_000, -900.0, dtype=np.float32)
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / name, format_name="synthetic",
                         n_samples=int(signal.size), sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, channels=(info,))
    return TraceDocument(meta=meta, channels=(signal,))


@pytest.fixture
def window(qapp, qtbot, tmp_path):
    w = MainWindow(recovery_enabled=False)
    qtbot.addWidget(w)
    doc = _doc(tmp_path)
    doc_id = w._session.add_document(doc)
    w._create_default_layers(doc)
    w._on_selection(doc_id, 0)
    yield w
    w._dirty = False


def _key(window) -> str:
    """The persistent source key of the recording the window just opened."""
    from nanoscope.core.segment import persistent_key
    from nanoscope.core.layer import colour_key

    doc = window._session.documents()[0]
    return colour_key(persistent_key(doc), 0)


def test_renaming_a_project_source_can_be_undone(window):
    key = _key(window)
    window._session.set_source_appearance(key, label="Apo \u2212700 mV")
    assert window._session.source_labels.label(key) == "Apo \u2212700 mV"

    window._undo_events()
    assert window._session.source_labels.label(key) == ""


def test_the_edit_menu_names_the_source_that_moved(window):
    key = _key(window)
    window._session.set_source_appearance(key, label="Apo \u2212700 mV")
    window._sync_undo_actions()
    assert window._act_undo.text() == "Undo Rename source \u201cApo \u2212700 mV\u201d"

    window._undo_events()
    window._sync_undo_actions()
    assert window._act_redo.text() == "Redo Rename source \u201cApo \u2212700 mV\u201d"
    window._redo_events()
    assert window._session.source_labels.label(key) == "Apo \u2212700 mV"


def test_a_colour_comes_back_and_the_trace_follows_it(window):
    """The session's own door is what pushes an ink into the live layers, so the undo goes
    through it: a trace left drawn in the undone colour is the failure to avoid."""
    key = _key(window)
    layer = next(l for l in window._session.layers()
                 if l.doc_id == window._session.documents()[0].doc_id)
    was = layer.color
    window._session.set_source_appearance(key, color="#ff8800")
    assert window._session.colours.inks[key] == "#ff8800"
    assert layer.color == "#ff8800"

    window._sync_undo_actions()
    assert window._act_undo.text() == "Undo Recolour source \u201c" + key + "\u201d"
    window._undo_events()
    assert key not in window._session.colours.inks
    assert layer.color == was, "the trace kept the undone colour"


def test_clearing_a_name_is_its_own_step(window):
    key = _key(window)
    window._session.set_source_appearance(key, label="Apo")
    window._session.set_source_appearance(key, label="")
    window._sync_undo_actions()
    assert window._act_undo.text() == "Undo Clear the name of \u201cApo\u201d"
    window._undo_events()
    assert window._session.source_labels.label(key) == "Apo"


def test_a_source_coloured_after_the_step_keeps_what_the_user_gave_it(window, tmp_path):
    """The write moves only the sources the step moved: a key touched since is not in its
    difference, and keeps its colour."""
    key = _key(window)
    other = "other-recording#0"
    window._session.set_source_appearance(key, label="Apo")
    window._session.set_source_appearance(other, color="#223344")

    window._undo_events()          # takes back the colour of `other`, the newest step
    assert other not in window._session.colours.inks
    window._undo_events()          # ...and now the name of `key`
    assert window._session.source_labels.label(key) == ""
    assert other not in window._session.colours.inks


def test_a_closed_recordings_source_is_still_undoable(window, qtbot):
    """No recording on screen to protect: a project keeps the appearance of sources whose
    recordings are gone, and the Project sources table edits exactly those."""
    key = "a-recording-nobody-has-open#0"
    window._session.set_source_appearance(key, label="Old run")
    window._sync_undo_actions()
    assert window._act_undo.isEnabled()
    assert window._settings_on_screen(_SOURCE_APPEARANCE_SCOPE) is True
    window._undo_events()
    assert window._session.source_labels.label(key) == ""


def test_a_layer_colour_from_the_file_manager_is_a_step(window):
    """That door writes the ink registry directly and emits nothing: the File Manager's own
    view signal is what makes it a step."""
    key = _key(window)
    layer = window._session.layers()[0]
    window._session.set_layer_color(layer.layer_id, "#00aa55")
    assert window._session.colours.inks[key] == "#00aa55"

    window._file_dock.viewStateEdited.emit()
    window._undo_events()
    assert key not in window._session.colours.inks


def test_a_project_restore_leaves_nothing_to_undo(window, tmp_path, qtbot):
    key = _key(window)
    window._session.set_source_appearance(key, label="Apo", color="#ff8800")
    project = tmp_path / "appearance.nanoproj"
    window._write_project(project)

    other = MainWindow(recovery_enabled=False)
    qtbot.addWidget(other)
    try:
        with qtbot.waitSignal(other.projectRestored, timeout=30_000):
            other._open_project(str(project))
        qtbot.wait(20)
        assert other._session.source_labels.label(key) == "Apo"
        assert not other._settings_history.can_undo(_SOURCE_APPEARANCE_SCOPE)
    finally:
        other._dirty = False


def test_the_ceiling_message_names_the_sources(window):
    window._settings_history.stepsDepthDropped.emit(_SOURCE_APPEARANCE_SCOPE, 1)
    said = window.statusBar().currentMessage()
    assert "the project\u2019s source names and colours" in said
