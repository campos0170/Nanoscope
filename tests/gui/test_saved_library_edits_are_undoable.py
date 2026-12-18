"""The user's saved libraries — preprocessing protocols and model presets — are undoable.

Design §3.8 put them outside undo because they are preferences kept on this computer, and
the four dialogs that write them said "This cannot be undone" out loud. A chain tuned over
a week is worth as much as the figure made from it, and the names are typed from memory, so
the owner asked for them back on 2026-12-17: every write of a library that takes something
away is now one named step of Edit ▸ Undo, and a write that takes nothing away is adopted.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> bootstrap, fixes the Qt plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QInputDialog, QMessageBox

from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.main_window_shared import _library_scope
from nanoscope.gui.panels import DetectionPanel


@pytest.fixture(autouse=True)
def _clean_stores():
    """Both libraries start and end empty: the store is process-wide (the suite points
    QSettings at a temp .ini), so one test's protocol would otherwise be in the next one's
    combo — and, here, in the next one's undo stack."""
    def _clear():
        s = QSettings()
        s.remove(DetectionPanel._PROTO_SETTINGS_KEY)
        s.remove(DetectionPanel._ML_PRESET_SETTINGS_KEY)
        s.sync()
    _clear()
    yield
    _clear()


@pytest.fixture
def win(qtbot):
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    yield window
    window._dirty = False


def _panel(win) -> DetectionPanel:
    return win._analysis_panel.detection_panel


def _protocols():
    return DetectionPanel.library_store("protocols")


def _save_as(win, monkeypatch, name, *, overwrite=True):
    """Save the chain on screen under ``name``, answering both dialogs."""
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: (name, True)))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda *a, **k: QMessageBox.Yes if overwrite else QMessageBox.No))
    _panel(win)._save_protocol()


def _delete(win, monkeypatch, name, *, confirm=True):
    panel = _panel(win)
    panel._select_protocol(name)
    monkeypatch.setattr(panel, "_confirm_delete_protocol", lambda _n: confirm)
    panel._delete_protocol()


def test_deleting_a_protocol_can_be_undone(win, monkeypatch):
    _save_as(win, monkeypatch, "mains")
    stored = dict(_protocols()["mains"])
    assert stored

    _delete(win, monkeypatch, "mains")
    assert "mains" not in _protocols()

    win._undo_events()
    assert _protocols()["mains"] == stored, "the stored chain came back changed"


def test_the_edit_menu_names_the_library_step(win, monkeypatch):
    _save_as(win, monkeypatch, "mains")
    _delete(win, monkeypatch, "mains")
    win._sync_undo_actions()
    assert win._act_undo.text() == "Undo Delete protocol \u2018mains\u2019"

    win._undo_events()
    win._sync_undo_actions()
    assert win._act_undo.text() != "Undo Delete protocol \u2018mains\u2019"
    assert win._act_redo.text() == "Redo Delete protocol \u2018mains\u2019"


def test_overwriting_a_protocol_puts_the_saved_chain_back(win, monkeypatch):
    """Not the chain on screen: what an undo owes the user is the chain that was stored."""
    panel = _panel(win)
    _save_as(win, monkeypatch, "mains")
    before = dict(_protocols()["mains"])
    # Move the form, then save onto the same name.
    panel.set_params({**panel.params(), "notch_enabled": not panel.params()["notch_enabled"]})
    _save_as(win, monkeypatch, "mains")
    after = dict(_protocols()["mains"])
    assert after != before

    win._sync_undo_actions()
    assert win._act_undo.text() == "Undo Overwrite protocol \u2018mains\u2019"
    on_screen = dict(panel.params())
    win._undo_events()
    assert _protocols()["mains"] == before
    # ...and the form is not touched by a library step: the chain on screen is the user's,
    # whatever the library holds. (The combo drops to “— manual —” instead, because it may
    # only name a protocol the form still IS.)
    assert panel.params() == on_screen


def test_redo_deletes_it_again(win, monkeypatch):
    _save_as(win, monkeypatch, "mains")
    _delete(win, monkeypatch, "mains")
    win._undo_events()
    assert "mains" in _protocols()
    win._redo_events()
    assert "mains" not in _protocols()


def test_every_write_is_a_step_so_the_history_is_linear(win, monkeypatch):
    """A save under a free name is a step too, and it has to be: the library is keyed by a
    name the user retypes, so only a linear history can promise that an undo never lands
    the chain it restores on top of one saved since."""
    _save_as(win, monkeypatch, "mains")
    win._sync_undo_actions()
    assert win._act_undo.text() == "Undo Save protocol \u2018mains\u2019"
    assert win._settings_history.undo_depth(_library_scope("protocols")) == 1

    win._undo_events()
    assert "mains" not in _protocols()
    win._redo_events()
    assert "mains" in _protocols()


def test_a_protocol_saved_after_the_deletion_is_taken_back_first(win, monkeypatch):
    """The hazard a blind write-back would carry is that restoring the old library deletes
    the protocol saved since. A linear history answers it by order: the save is the newest
    step, so the first press takes THAT back and the second restores the deleted one."""
    _save_as(win, monkeypatch, "doomed")
    _delete(win, monkeypatch, "doomed")
    _save_as(win, monkeypatch, "later")

    win._undo_events()
    assert sorted(_protocols()) == []
    win._undo_events()
    assert sorted(_protocols()) == ["doomed"]

    win._redo_events()
    assert sorted(_protocols()) == []
    win._redo_events()
    assert sorted(_protocols()) == ["later"]


def test_a_name_saved_again_after_the_deletion_is_taken_back_before_the_older_chain(
        win, monkeypatch):
    """A NAME can be reused where an artifact id cannot, which is why the history is linear.
    Delete ‘mains’, save a different chain under ‘mains’: the first press takes back THAT
    save (the name goes), and only the second brings the deleted chain back — the newer
    chain is never silently overwritten by the older one."""
    panel = _panel(win)
    _save_as(win, monkeypatch, "mains")
    original = dict(_protocols()["mains"])
    _delete(win, monkeypatch, "mains")
    panel.set_params({**panel.params(), "notch_enabled": not panel.params()["notch_enabled"]})
    _save_as(win, monkeypatch, "mains")
    fresh = dict(_protocols()["mains"])
    assert fresh != original

    win._undo_events()
    assert "mains" not in _protocols()
    win._undo_events()
    assert _protocols()["mains"] == original


def test_a_model_preset_deletion_is_its_own_step(win, monkeypatch):
    panel = _panel(win)
    DetectionPanel._store_ml_user_presets({"mine": {"preprocess": {}, "decode": {}}})
    panel._reload_ml_user_presets()
    win._adopt_library("ml_presets")   # the store was seeded behind the panel's back
    monkeypatch.setattr(panel, "_confirm_delete_ml_preset", lambda _n: True)
    idx = panel.ml_preset.findData("mine")
    assert idx >= 0
    panel.ml_preset.setCurrentIndex(idx)
    panel._delete_ml_preset()
    assert "mine" not in DetectionPanel.library_store("ml_presets")

    win._sync_undo_actions()
    assert win._act_undo.text() == "Undo Delete model preset \u2018mine\u2019"
    win._undo_events()
    assert "mine" in DetectionPanel.library_store("ml_presets")


def test_the_step_is_offered_with_no_recording_open_at_all(win, monkeypatch):
    """A library belongs to the user, not to a recording, so the rule that a press never
    changes a recording that is not on screen has nothing to protect here."""
    assert not win._session.documents()
    _save_as(win, monkeypatch, "mains")
    _delete(win, monkeypatch, "mains")
    win._sync_undo_actions()
    assert win._act_undo.isEnabled()
    assert win._settings_on_screen(_library_scope("protocols")) is True


def test_the_ceiling_message_names_the_library_rather_than_the_figures(win):
    win._settings_history.stepsDepthDropped.emit(_library_scope("protocols"), 1)
    said = win.statusBar().currentMessage()
    assert "your saved preprocessing protocols" in said
    assert "saved figures" not in said


def test_renaming_a_protocol_onto_another_is_one_step(win, monkeypatch):
    """The rename MOVES a stored chain, and onto an occupied name it destroys the occupant --
    the write the CHANGELOG quotes as its example, and the one the panel's own question now
    promises is undoable."""
    panel = _panel(win)
    _save_as(win, monkeypatch, "mains")
    kept = dict(_protocols()["mains"])
    panel.set_params({**panel.params(), "notch_enabled": not panel.params()["notch_enabled"]})
    _save_as(win, monkeypatch, "spare")
    moved = dict(_protocols()["spare"])
    assert moved != kept, "setup: the two protocols hold different chains"

    panel._select_protocol("spare")
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("mains", True)))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    panel._rename_protocol()
    assert sorted(_protocols()) == ["mains"]
    assert _protocols()["mains"] == moved
    assert win._act_undo.text() == (
        "Undo Rename protocol ‘spare’ to ‘mains’ over the one saved there")

    win._undo_events()
    assert _protocols()["mains"] == kept, "the chain the rename replaced did not come back"
    assert _protocols()["spare"] == moved, "the name the rename emptied did not come back"


def test_importing_protocols_is_one_step(win, monkeypatch):
    """An import adds without overwriting, so nothing is destroyed -- and it is a step all the
    same, because the entries are keyed by names the user retypes and only a straight sequence
    of every write can promise that an undo never lands on somebody else's chain."""
    panel = _panel(win)
    _save_as(win, monkeypatch, "mains")
    before = dict(_protocols())

    report = panel.merge_protocols({
        "from a colleague": panel.protocol_library()["mains"],
        "another": panel.protocol_library()["mains"],
    })
    assert len(report.added) + len(report.renamed) == 2, report
    assert win._act_undo.text() == "Undo Import 2 protocols"

    win._undo_events()
    assert dict(_protocols()) == before, "the import was not taken back whole"


def test_saving_a_model_preset_is_one_step(win, monkeypatch):
    """The ML tab's save and overwrite, the two emitters the first round left untested."""
    panel = _panel(win)
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("run 3", True)))
    panel._save_ml_preset_as()
    stored = dict(DetectionPanel.library_store("ml_presets"))
    assert "run 3" in stored
    assert win._act_undo.text() == "Undo Save model preset ‘run 3’"

    # The same name again is an overwrite, which the panel asks about first.
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    pre = panel.ml_preprocess_config()
    panel.set_ml_params({**panel.ml_params(),
                         "ml_preprocess": pre.replace(notch_q=18.0).to_dict()})
    panel._save_ml_preset_as()
    assert win._act_undo.text() == "Undo Overwrite model preset ‘run 3’", (
        win._act_undo.text())
    changed = dict(DetectionPanel.library_store("ml_presets"))
    assert changed != stored, "setup: the overwrite stored different numbers"

    win._undo_events()
    assert DetectionPanel.library_store("ml_presets") == stored
    win._undo_events()
    assert "run 3" not in DetectionPanel.library_store("ml_presets")


def test_the_model_preset_dialog_says_the_deletion_can_be_taken_back(win):
    """It was the one dialog of the four that still promised the write could not be undone,
    months after the deletion became a step."""
    panel = _panel(win)
    seen = []
    original = DetectionPanel._ask_to_delete
    try:
        DetectionPanel._ask_to_delete = staticmethod(
            lambda _parent, _title, text: seen.append(text) or False)
        panel._confirm_delete_ml_preset("run 3")
    finally:
        DetectionPanel._ask_to_delete = original
    assert seen, "the confirmation was never asked"
    assert "cannot be undone" not in seen[0], seen[0]
    assert "Edit ▸ Undo takes the deletion back." in seen[0], seen[0]


def test_the_dialogs_no_longer_promise_that_the_write_cannot_be_undone(win, monkeypatch):
    panel = _panel(win)
    _save_as(win, monkeypatch, "mains")
    asked = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda _p, _t, message, *a, **k: asked.append(message) or QMessageBox.No))
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("mains", True)))
    panel._save_protocol()
    assert asked and "Edit \u25b8 Undo takes it back." in asked[0]
    assert "cannot be undone" not in asked[0]
    # ...and the delete prompt says what puts it back.
    assert "Edit \u25b8 Undo puts the chain back" in _delete_prompt_text(panel)


def _delete_prompt_text(panel) -> str:
    """The delete confirmation's words, read without a modal."""
    seen = []
    original = DetectionPanel._ask_to_delete
    try:
        DetectionPanel._ask_to_delete = staticmethod(
            lambda _parent, _title, text: seen.append(text) or False)
        panel._confirm_delete_protocol("mains")
    finally:
        DetectionPanel._ask_to_delete = original
    return seen[0] if seen else ""
