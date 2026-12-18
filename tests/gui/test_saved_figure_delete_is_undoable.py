"""Deleting a saved figure is a step on Edit ▸ Undo, not a disappearance.

A saved figure is the most expensive thing a project holds: a finished plot with its data,
its provenance and its styling captured. Until 2026-12-17 the Analysis Explorer's delete
dropped the artifacts and marked the project dirty, and nothing anywhere could put them
back -- its own dialog said so, promising that deleted LIVE figures could be restored and
nothing at all for the saved ones.
"""
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis import iv
from nanoscope.core.figure_library import figures
from nanoscope.core.project import WorkspaceArtifact
from nanoscope.gui.analysis_explorer import PAGE_IV
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.main_window_shared import _SAVED_FIGURES_SCOPE


@pytest.fixture
def window(qtbot, monkeypatch):
    def unexpected(_parent, title, message, *args, **kwargs):
        pytest.fail(f"Unexpected dialog: {title}: {message}")
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", unexpected)
    win = MainWindow(recovery_enabled=False)
    qtbot.addWidget(win)
    win._open_iv()
    panel = win._iv_window
    panel._points = [iv.IVPoint(v, 100 * v + 2, "pA", "measured", str(i), f"run {i}")
                     for i, v in enumerate((-.2, -.5, -.8, -1.0))]
    panel._redraw()
    qtbot.wait(20)
    yield win
    win._dirty = False
    if win._figure_library is not None:
        win._figure_library.close()


def _save(window, name):
    entry = window._save_analysis_figure(PAGE_IV, name)
    assert entry is not None
    return entry


def _names(window):
    return [a.payload.get("name") for a in figures(window._analytical_workspace)]


def test_deleting_a_saved_figure_can_be_undone(window):
    entry = _save(window, "I–V for paper")
    window._delete_saved_figures((entry.artifact_id,))
    assert _names(window) == []

    window._undo_events()
    assert _names(window) == ["I–V for paper"]
    # The artifact comes back whole, not rebuilt: the same id, and the snapshot, data and
    # provenance inside it are the bytes that were captured. (Identity is not asserted --
    # the app replaces an artifact object on an ordinary rename, so the figure the Explorer
    # holds need not be the object ``_save_analysis_figure`` handed back.)
    back = figures(window._analytical_workspace)[0]
    assert back == entry
    assert back.artifact_id == entry.artifact_id
    assert back.blobs == entry.blobs


def test_the_edit_menu_names_the_deletion(window):
    one = _save(window, "One")
    window._delete_saved_figures((one.artifact_id,))
    window._sync_undo_actions()
    assert window._act_undo.text() == "Undo Delete 1 saved figure"

    window._undo_events()
    two, three = _save(window, "Two"), _save(window, "Three")
    window._delete_saved_figures((two.artifact_id, three.artifact_id))
    window._sync_undo_actions()
    assert window._act_undo.text() == "Undo Delete 2 saved figures"


def test_undo_puts_the_figures_back_in_their_saved_order(window):
    first, second, third = (_save(window, n) for n in ("First", "Second", "Third"))
    window._delete_saved_figures((second.artifact_id,))
    assert _names(window) == ["First", "Third"]

    window._undo_events()
    assert _names(window) == ["First", "Second", "Third"]
    assert [a.artifact_id for a in figures(window._analytical_workspace)] == [
        first.artifact_id, second.artifact_id, third.artifact_id]


def test_redo_deletes_them_again(window):
    entry = _save(window, "Spare")
    window._delete_saved_figures((entry.artifact_id,))
    window._undo_events()
    assert _names(window) == ["Spare"]

    window._redo_events()
    assert _names(window) == []


def test_saving_a_figure_is_not_a_step(window):
    """Nothing is lost by saving, so it makes no step -- but it IS adopted at once, or the
    next deletion's one press would take this figure back out with the deleted one."""
    _save(window, "Kept")
    window._sync_undo_actions()
    assert "saved figure" not in window._act_undo.text()
    assert window._settings_history.undo_depth(_SAVED_FIGURES_SCOPE) == 0


def test_a_figure_saved_after_the_deletion_survives_the_undo(window):
    """The hazard a blind snapshot would carry: writing the old list back over a project
    that has gained a figure since would delete the newer one -- an undo that destroys
    work, in the feature whose purpose is that figures are not lost."""
    gone = _save(window, "Deleted")
    window._delete_saved_figures((gone.artifact_id,))
    later = _save(window, "Saved afterwards")

    window._undo_events()
    assert sorted(_names(window)) == ["Deleted", "Saved afterwards"]

    # ...and the redo takes back only what the step itself deleted.
    window._redo_events()
    assert _names(window) == ["Saved afterwards"]
    assert figures(window._analytical_workspace)[0] is later


def test_the_undo_leaves_every_other_artifact_where_it_was(window):
    """Figures share the workspace with everything else a project keeps -- analyses, plots,
    a plugin's own artifacts, including kinds this build has never heard of. An undo that
    reordered or dropped one of those would be a worse bug than the one it fixes."""
    first = _save(window, "First")
    other = WorkspaceArtifact(artifact_id="plugin.something", kind="some.plugin.kind",
                              schema_version=3, payload={"keep": True})
    window._analytical_workspace.artifacts.append(other)
    second = _save(window, "Second")
    before = list(window._analytical_workspace.artifacts)
    assert before.index(other) == 1

    window._delete_saved_figures((first.artifact_id, second.artifact_id))
    assert _names(window) == []
    assert other in window._analytical_workspace.artifacts

    window._undo_events()
    assert _names(window) == ["First", "Second"]
    assert window._analytical_workspace.artifacts.index(other) == 1
    assert [a.artifact_id for a in window._analytical_workspace.artifacts] == [
        a.artifact_id for a in before]


def test_a_deletion_of_nothing_makes_no_step(window):
    _save(window, "Untouched")
    window._sync_undo_actions()
    was = window._act_undo.text()
    window._delete_saved_figures(("no-such-artifact",))
    window._sync_undo_actions()
    assert _names(window) == ["Untouched"]
    assert window._act_undo.text() == was


def test_the_first_deletion_in_a_reopened_project_takes_back_only_itself(window, qtbot,
                                                                        tmp_path):
    """The whole project comes back from disk at once. If this scope were still sitting on
    the empty list this window was built with, that first deletion's one press would measure
    itself against nothing and offer to erase every figure the project was opened with."""
    for name in ("Kept", "Doomed"):
        _save(window, name)
    project = tmp_path / "figures.nanoscope"
    assert window._write_project(str(project))

    other = MainWindow(recovery_enabled=False)
    qtbot.addWidget(other)
    with qtbot.waitSignal(other.projectRestored, timeout=15000):
        other._open_project(str(project))
    assert _names(other) == ["Kept", "Doomed"]
    # A restore is a reconstruction, not an edit: it leaves nothing to undo.
    assert other._settings_history.undo_depth(_SAVED_FIGURES_SCOPE) == 0

    doomed = figures(other._analytical_workspace)[1]
    other._delete_saved_figures((doomed.artifact_id,))
    assert _names(other) == ["Kept"]
    other._undo_events()
    assert _names(other) == ["Kept", "Doomed"]
    other._dirty = False
    if other._figure_library is not None:
        other._figure_library.close()


def test_the_dialog_says_a_saved_figure_can_be_put_back(window, monkeypatch):
    """The Explorer used to promise restoration for live figures only -- correctly, because
    a saved one could not be put back. Now that it can, the dialog says so."""
    entry = _save(window, "Promised")
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda _p, _t, message, *a, **k: asked.append(message)
                        or QtWidgets.QMessageBox.StandardButton.No)
    window._analysis_explorer._delete_figures((entry.artifact_id,))
    assert asked, "the Explorer asked nothing before deleting"
    assert "Deleting a saved figure can be undone with Edit ▸ Undo." in asked[0]
    # Declined, so nothing moved.
    assert _names(window) == ["Promised"]


def test_renaming_a_saved_figure_is_not_a_step_and_the_new_name_comes_back(window):
    """A name can be retyped; a deleted figure cannot. So a rename makes no step -- and when
    the figure IS deleted later, what comes back carries the name the user typed, not the one
    it was saved under. (The app replaces the artifact object on a rename, so a step holding
    the old object would otherwise hand back the old name.)"""
    _save(window, "Working title")
    window._figure_library.rename_current("Final title")
    window._checkpoint_everything()        # what ⌘Z and the Edit menu do first
    window._sync_undo_actions()
    assert window._settings_history.undo_depth(_SAVED_FIGURES_SCOPE) == 0
    assert "figure" not in window._act_undo.text().lower()
    assert _names(window) == ["Final title"]

    current = figures(window._analytical_workspace)[0]
    window._delete_saved_figures((current.artifact_id,))
    window._undo_events()
    assert _names(window) == ["Final title"]


def test_the_ceiling_message_names_the_figures_rather_than_a_recording(window):
    """Every other settings scope belongs to a recording and the 30-step ceiling's status
    line looks its name up by doc_id. This scope has no doc_id at all, so the wiring that
    reads one has to cope -- it used to be ``scope[1]``, which this scope cannot answer."""
    window._settings_history.stepsDepthDropped.emit(_SAVED_FIGURES_SCOPE, 2)
    said = window.statusBar().currentMessage()
    assert said.startswith("Undo history for “the project\u2019s saved figures” is at its")
    assert said.endswith("its 2 oldest steps have been dropped and cannot be undone.")
