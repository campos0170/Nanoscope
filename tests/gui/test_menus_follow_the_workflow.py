"""The menu bar follows the workflow: Detect, Events, Analysis, and File ▸ Export
(pytest-qt, offscreen).

One Analysis menu used to hold every command, grouped by section headings. Qt hands a section
heading to a native macOS menu as a plain separator, so on a Mac the groups had no names. The
groups are now menus, in the order of the workflow strip, and what is written out sits under
File ▸ Export. This is where the commands LIVE only: each keeps its label, shortcut, tooltip
and wiring (``test_analysis_launcher.py`` pins those). What is pinned here is the shape the
user sees and the things that shape could silently lose:

* the order of the menu bar and the rows of each of the four menus;
* that no group is named by a section heading, which a Mac does not draw;
* that a command is listed once (Analysis home and Guided first analysis used to be in two);
* that a gated row is right whichever of these menus is opened;
* the Alt mnemonics, which must not be ambiguous inside a menu;
* the status-bar sentences written for the export commands: they are pushed there by a
  ``hovered`` connection made on every menu under the bar, and a submenu built later than
  that walk would be left out of it;
* the sentence of a row of the menu itself, which a submenu closing must not wipe when the
  pointer leaves the submenu for that row (the same holds for File ▸ Open Recent).
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtWidgets

from nanoscope.gui.main_window import MainWindow

#: What each menu lists, top to bottom, as the user reads it. ``None`` is a line.
DETECT = (
    "Preprocess workspace…", None,
    "Run detection", "Batch detect (all open recordings)…", None,
    "Load ML model…", "Run ML detection…", None,
    "Measure event", "Add event from cursors",
)
EVENTS = (
    "Event inspector…", "Event gallery…", "Event labels…", None,
    "Reconcile detector results…", "Discard this detection table…",
    "Compare baseline estimators…", None,
    "Convert old measurements to events…", "Copy hand-made events to…",
)
ANALYSIS = (
    "Analysis home…", None,
    "Distributions…", "Distribution summaries…", "Comparison figures…", "Event waveforms…",
    "Fit sub-state levels (CUSUM)…", "Generate Subpopulations…", "Open saved Subpopulations…",
    None,
    "Noise spectrum…", "Noise spectrum of the measured region", "I-V / conductance…",
    "Voltage dependence…", None,
    "Incubation study…", "Figure Library…",
)
EXPORT = (
    "Export events…", "Export processed trace…", "Export event statistics…",
    "Export events for training…", "Export sub-state levels…", None,
    "Include hand-made events in exports", None,
    "Generate Report figures…", "Edit standard report figure…", "Export density figure…",
    "Edit density figure…", "Density figure style…",
)


@pytest.fixture
def win(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


def _plain(text: str) -> str:
    return text.replace("&", "")


def _listed(menu) -> tuple:
    return tuple(None if a.isSeparator() else _plain(a.text()) for a in menu.actions())


def _stage_menus(win) -> dict:
    return {"Detect": win._detect_menu, "Events": win._events_menu,
            "Analysis": win._analysis_menu, "Export": win._export_menu}


def _menus_under_the_bar(win) -> list:
    """Every menu and submenu, through ``findChildren``: ``QAction.menu()`` hands the QMenu to
    Python, which deletes it with the wrapper."""
    return win.menuBar().findChildren(QtWidgets.QMenu)


def test_the_menu_bar_is_in_the_order_of_the_workflow(win):
    titles = [_plain(a.text()) for a in win.menuBar().actions() if a.text()]
    assert titles == ["File", "Edit", "View", "Detect", "Events", "Analysis", "Window", "Help"]


@pytest.mark.parametrize("name, rows", [("Detect", DETECT), ("Events", EVENTS),
                                        ("Analysis", ANALYSIS), ("Export", EXPORT)])
def test_each_menu_lists_these_rows_in_this_order(win, name, rows):
    assert _listed(_stage_menus(win)[name]) == rows


def test_no_group_is_named_by_a_section_heading(win):
    """A native macOS menu draws a section heading as one more line and drops its words, so a
    group that only a heading names has no name on a Mac. Lines are plain; names are menus."""
    for name, menu in _stage_menus(win).items():
        headings = [a.text() for a in menu.actions() if a.isSeparator() and a.text()]
        assert headings == [], f"{name} names a group with a heading: {headings}"


def test_export_is_a_submenu_of_file_below_save_project_as(win):
    file_menu = win._file_menu
    assert _plain(file_menu.title()) == "File"
    rows = file_menu.actions()
    export_row = win._export_menu.menuAction()
    save_as = next(a for a in rows if _plain(a.text()) == "Save Project As…")
    assert rows.index(export_row) == rows.index(save_as) + 1
    assert win._export_menu.title() == "E&xport"
    holders = [a for a in rows if "&x" in a.text().lower()]
    assert holders == [export_row], "Alt+X must open Export and nothing else in File"


def test_the_forty_commands_are_each_listed_once_and_two_duplicates_are_gone(win):
    """Detect 7, Events 8, Analysis 14 and Export 11. No command is in two menus: Analysis
    home… used to be in Analysis and Help, and Guided first analysis… too; each is now where
    its name says."""
    placed = [a for menu in _stage_menus(win).values() for a in menu.actions()
              if not a.isSeparator()]
    assert len(placed) == 7 + 8 + 14 + 11 == len(set(placed))
    for action in placed + [win._act_first_analysis_guide]:
        homes = [_plain(m.title()) for m in _menus_under_the_bar(win) if action in m.actions()]
        assert len(homes) == 1, f"{_plain(action.text())!r} is listed in {homes}"
    help_menu = next(m for m in _menus_under_the_bar(win) if _plain(m.title()) == "Help")
    assert win._act_first_analysis_guide in help_menu.actions()
    assert win._act_analysis_home in win._analysis_menu.actions()


def test_each_command_belongs_to_the_menu_that_lists_it(win):
    """A command is made on its own menu (``menu.addAction(text)``), as every other row of the
    window is: the menu owns it and is its parent. That is where Qt sends a hovered row's
    status tip when a menu is popped up on its own; a row whose parent is the window sends
    it there instead, and the empty tip of a row with no sentence wipes the status bar."""
    for name, menu in _stage_menus(win).items():
        strays = [_plain(a.text()) for a in menu.actions()
                  if not a.isSeparator() and a.parent() is not menu]
        assert strays == [], f"{name} lists commands another object owns: {strays}"
    help_menu = next(m for m in _menus_under_the_bar(win) if _plain(m.title()) == "Help")
    assert win._act_first_analysis_guide.parent() is help_menu


def test_no_two_rows_of_one_menu_share_an_alt_mnemonic(win):
    """Splitting one menu into four put rows side by side that never were (Compare… and
    Copy…, Fit sub-state levels and Figure Library): each row with a mnemonic has its own."""
    for name, menu in _stage_menus(win).items():
        keys = [a.text()[a.text().index("&") + 1].lower() for a in menu.actions()
                if not a.isSeparator() and "&" in a.text()]
        assert len(keys) == len(set(keys)), f"{name}: {sorted(keys)}"


def _gated(win) -> list:
    """Rows that are greyed with nothing open, one for every gate the menus re-derive."""
    return [win._act_run_detection, win._act_batch_detect, win._act_run_ml_detection,
            win._act_export_processed, win._act_reconcile, win._act_discard_table,
            win._act_plots, win._act_event_gallery, win._act_export_figure]


@pytest.mark.parametrize("opened", ["_file_menu", "_export_menu", "_detect_menu",
                                    "_events_menu", "_analysis_menu"])
def test_opening_any_of_the_five_menus_puts_every_gate_right(win, opened):
    """A gate can move without a signal reaching the window (a Calibration override, a stage
    ticked on the Preprocess form), so it is re-derived when a menu opens. Every gate, on each
    of the menus that hold a gated row: a row moved between them cannot be left stale."""
    gated = _gated(win)
    assert not any(a.isEnabled() for a in gated), "nothing is open: these are all greyed"
    for action in gated:
        action.setEnabled(True)                 # stale, as a missed signal would leave it
    getattr(win, opened).aboutToShow.emit()
    assert [_plain(a.text()) for a in gated if a.isEnabled()] == []


def test_the_export_submenu_is_wired_for_the_hover_sentences_like_every_other_menu(qapp, win):
    """``_install_menu_hover_help`` walks the finished menu bar, so the submenu must exist by
    then: it paints tooltips, and a hovered command's sentence reaches the status bar. The
    gesture is driven through ``hovered`` on the popped-up submenu; the arrow-key route is
    covered for the top menus by ``test_wa2_menu_help_reaches_the_status_bar.py``."""
    export = win._export_menu
    assert export.toolTipsVisible()
    command = win._act_include_hand_made          # live with nothing open, and has a sentence
    assert command in export.actions() and command.toolTip()
    export.popup(QtCore.QPoint(0, 0))
    qapp.processEvents()
    try:
        export.hovered.emit(command)
        assert win.statusBar().currentMessage() == " ".join(command.toolTip().split())
    finally:
        export.close()
        qapp.processEvents()


def test_all_twelve_menus_show_their_rows_sentences(win):
    """The eight on the bar and the four submenus (Open Recent, Open Recent Project, Export,
    Panels): each paints tooltips where Qt draws the menu, and pushes a hovered row's sentence
    to the status bar where it does not (a Mac)."""
    titled = [m for m in _menus_under_the_bar(win) if m.title()]
    assert sorted(_plain(m.title()) for m in titled) == sorted([
        "File", "Edit", "View", "Detect", "Events", "Analysis", "Window", "Help",
        "Open Recent", "Open Recent Project", "Export", "Panels"])
    assert all(m.toolTipsVisible() for m in titled)


@pytest.fixture
def popups_stay_open(qapp):
    """``tests/conftest.py`` arms a net that closes any open popup menu within 25 ms of the next
    event-loop turn, so that a stray menu can never block the suite. The test below keeps a
    menu open across several turns on purpose (the withdrawal it checks is queued for the next
    one), so the net is stopped for its duration and started again after it."""
    import conftest
    assert conftest._ensure_popup_closer()
    timer = conftest._POPUP_CLOSER._timer
    timer.stop()
    yield
    timer.start()


def _file_export(win):
    """(menu, its submenu, a row inside the submenu, a row of the menu that has a sentence)."""
    target = next(a for a in win._file_menu.actions() if a.text() == "&Save Project…")
    return win._file_menu, win._export_menu, win._act_density_style, target


def _file_open_recent(win):
    file_menu = win._file_menu
    inside = next(a for a in win._recent_menu.actions() if not a.isSeparator())
    target = next(a for a in file_menu.actions() if a.text() == "Open &Project…")
    return file_menu, win._recent_menu, inside, target


@pytest.mark.parametrize("where", [_file_export, _file_open_recent],
                         ids=["file_export", "file_open_recent"])
def test_leaving_a_submenu_for_a_row_of_its_menu_keeps_that_rows_sentence(
        qapp, qtbot, win, popups_stay_open, where):
    """On macOS the status bar is the only place a menu row's sentence can be read. Moving the
    pointer from a submenu to a row of the menu that opened it shows that row's sentence at
    once (``hovered``) and only then hides the submenu, whose ``aboutToHide`` queues the
    withdrawal of the menu sentence: that queued call used to remove the sentence of the row
    the pointer was on, leaving the row highlighted and the bar empty until the pointer
    moved. The sentence must stay while the row is highlighted, and go when the menu closes."""
    top, sub, inside, target = where(win)
    sentence = " ".join(target.toolTip().split())
    assert sentence and win._menu_action_help(target) == sentence, (
        "the row this test moves to must carry a written sentence")
    bar = win.statusBar()
    bar.clearMessage()
    top.popup(QtCore.QPoint(0, 0))
    qapp.processEvents()
    try:
        top.setActiveAction(sub.menuAction())              # the submenu opens
        assert sub.isVisible()
        sub.setActiveAction(inside)                         # the pointer is on one of its rows
        top.setActiveAction(target)                         # ... and moves to a row of the menu
        assert not sub.isVisible() and top.isVisible()
        qtbot.wait(200)                                     # the queued withdrawal has run
        assert top.isVisible() and top.activeAction() is target
        assert bar.currentMessage() == sentence, (
            f"the row is highlighted but the status bar shows {bar.currentMessage()!r}")

        top.close()                                         # the menu really closes
        qtbot.wait(200)
        assert bar.currentMessage() == ""
    finally:
        top.close()
        qapp.processEvents()
