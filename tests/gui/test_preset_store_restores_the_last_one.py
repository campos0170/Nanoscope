"""The last saved template or preset a write replaced or forgot can be put back.

Six destructive writes touch the three QSettings stores that hold saved plot recipes — the
Distributions templates, the five analytical windows' templates, and the appearance presets —
and five of the six dialogs used to say the write "cannot be undone", truthfully: nothing
anywhere could put one back. Edit ▸ Undo deliberately does not reach a plot (design §4.2,
stated three times in the guide) and the plot's own ⌘Z holds configurations, not store
entries, so since 2026-12-17 the stores keep the way back themselves: one entry, offered as
an "Undo delete" button in the window where the user is standing.
"""
from __future__ import annotations

import json
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QSettings

from nanoscope.gui.plot_appearance import preset_store
from nanoscope.gui.plot_templates import (WindowTemplateControls, _settings_key,
                                          load_window_templates)

_KIND = "noise-spectrum"


@pytest.fixture(autouse=True)
def _clean_store():
    """The stores are process-wide, and so is the one-deep restore."""
    def _clear():
        s = QSettings()
        s.remove(_settings_key(_KIND))
        s.sync()
        preset_store()._undo = None
        preset_store()._undo_label = ""
    _clear()
    yield
    _clear()


@pytest.fixture
def controls(qapp, qtbot):
    widget = WindowTemplateControls(
        _KIND, capture=lambda: ({"setting": 1}, None), recall=lambda s, a: None,
        note="A template carries this window's settings and look.")
    qtbot.addWidget(widget)
    return widget


def _entries():
    raw = QSettings().value(_settings_key(_KIND), "", type=str)
    return json.loads(raw) if raw else {}


def test_deleting_a_template_leaves_it_restorable_and_the_restore_puts_it_back(controls):
    controls.save_template("mine")
    stored = dict(_entries()["mine"])
    assert preset_store().pending() == "Undo saving \u201cmine\u201d"

    assert controls.delete_template("mine")
    assert "mine" not in _entries()
    assert preset_store().pending() == "Undo deleting \u201cmine\u201d"

    assert preset_store().restore()
    assert _entries()["mine"] == stored, "the stored template came back changed"
    assert preset_store().pending() == "", "the restore is one deep"


def test_overwriting_a_template_keeps_the_replaced_one(controls):
    controls.save_template("mine")
    first = dict(_entries()["mine"])
    controls._capture = lambda: ({"setting": 2}, None)
    controls.save_template("mine", overwrite=True)
    assert _entries()["mine"] != first
    assert preset_store().pending() == "Undo overwriting \u201cmine\u201d"

    preset_store().restore()
    assert _entries()["mine"] == first


def test_renaming_onto_a_name_puts_both_names_back(controls):
    """A RENAME-OVERWRITE IS TWO ENTRIES. Remembering the overwritten one alone, the restore
    wrote it back over the settings the rename had MOVED there -- which after the rename live
    under that name and nowhere else -- so the press named "Undo overwriting" destroyed the
    very payload the user had just renamed."""
    controls.save_template("a")
    moved = dict(_entries()["a"])
    controls._capture = lambda: ({"setting": 2}, None)
    controls.save_template("b")
    occupant = dict(_entries()["b"])
    assert moved != occupant, "setup: the two names hold different settings"

    assert controls.rename_template("a", "b", overwrite=True)
    assert sorted(_entries()) == ["b"]
    assert _entries()["b"] == moved
    assert preset_store().pending() == "Undo overwriting \u201cb\u201d"

    assert preset_store().restore()
    # Both halves go back where they were: the entry the rename replaced, and the name it
    # emptied, with the settings that moved out of it.
    assert _entries()["b"] == occupant
    assert _entries()["a"] == moved


def test_a_template_added_since_survives_the_restore(controls):
    """One entry, never the whole store: a project open installs templates additively while
    these windows are open, and another window of this application writes the same key."""
    controls.save_template("mine")
    controls.delete_template("mine")
    entries = _entries()
    entries["from-a-project"] = {"schema": 1}
    QSettings().setValue(_settings_key(_KIND), json.dumps(entries))

    preset_store().restore()
    assert sorted(_entries()) == ["from-a-project", "mine"]


def test_a_name_taken_since_is_not_overwritten_by_the_restore(controls):
    controls.save_template("mine")
    controls.delete_template("mine")
    controls._capture = lambda: ({"setting": 99}, None)
    controls.save_template("mine")          # the name is the user's again, with new settings
    fresh = dict(_entries()["mine"])

    # That save took the restore's place -- the memory is one deep and names what IT undoes.
    assert preset_store().pending() == "Undo saving \u201cmine\u201d"
    preset_store().restore()
    assert "mine" not in _entries(), (
        "undoing the newer save removes the newer entry; it never writes the older one over "
        "whatever stands there")
    assert fresh


def test_a_name_a_project_took_since_refuses_the_restore(controls):
    """THE WRITER THAT DOES NOT PASS THROUGH `remember`. The test above is answered by the
    memory being one deep -- the newer save replaced it. A project open writes these same keys
    through ``gui.plot_preset_sync``, which takes a freed name verbatim and never calls
    ``remember``, so the memory of the deletion survives it: pressing Undo delete would put
    the old local payload over the carried one. The docstring promised that check; nothing
    made it."""
    controls.save_template("paper figure")
    controls.delete_template("paper figure")
    assert preset_store().pending() == "Undo deleting “paper figure”"

    entries = _entries()
    entries["paper figure"] = {"carried": "by the project"}   # what install_project_presets does
    QSettings().setValue(_settings_key(_KIND), json.dumps(entries))

    assert preset_store().restore() is False
    assert _entries()["paper figure"] == {"carried": "by the project"}
    assert preset_store().pending() == "", "a spent memory goes on being offered"


def test_the_button_names_what_it_would_put_back_and_is_dead_when_nothing_is(controls):
    assert not controls.undo_button.isEnabled()
    assert controls.undo_button.text() == "Undo delete"

    controls.save_template("mine")
    controls.delete_template("mine")
    assert controls.undo_button.isEnabled()
    assert controls.undo_button.text() == "Undo deleting \u201cmine\u201d"

    controls.undo_button.click()
    assert "mine" in _entries()
    assert not controls.undo_button.isEnabled()


def test_the_restore_changes_no_plot_and_no_window_setting(controls):
    """A template is a recipe in the preferences. Putting one back is not a request to
    change what is on screen -- the recall button is."""
    recalled = []
    controls._recall = lambda settings, appearance: recalled.append(settings)
    controls.save_template("mine")
    controls.delete_template("mine")
    preset_store().restore()
    assert recalled == []
    assert controls.selected() is None


def test_an_appearance_preset_is_restorable_too(qapp, qtbot):
    from nanoscope.gui.plot_appearance import PlotAppearanceWidget

    widget = PlotAppearanceWidget()
    qtbot.addWidget(widget)
    key = widget._PRESETS_KEY
    QSettings().remove(key)
    try:
        assert widget.save_user_preset("look")
        stored = dict(widget.user_preset_states()["look"])
        assert widget.delete_user_preset("look")
        assert "look" not in widget.user_preset_states()
        assert widget.undo_preset_button.isEnabled()

        widget.undo_preset_button.click()
        assert widget.user_preset_states()["look"] == stored
    finally:
        QSettings().remove(key)
        QSettings().sync()


def test_edit_undo_still_does_not_reach_these_stores(qapp, qtbot, controls):
    """The rule this restore exists to keep: the main window's stack holds the project, and
    a saved template is a preference on this computer."""
    from nanoscope.gui.main_window import MainWindow

    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    try:
        controls.save_template("mine")
        controls.delete_template("mine")
        window._checkpoint_everything()
        window._sync_undo_actions()
        assert not window._act_undo.isEnabled()
    finally:
        window._dirty = False
