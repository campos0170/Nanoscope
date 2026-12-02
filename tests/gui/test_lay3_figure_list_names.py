"""The Figures list shows a figure's name whole whenever the row has room for it.

MEASURED BEFORE THE FIX (unmodified HEAD 8ff29fa, the Mac's 13 px font): hosted in the Analysis
workspace at its default 1280 x 820 the list is 260 px wide (viewport 254), and its two columns
were 127 px each: "Distributions 1" (89 px) had a text area of 81 px and was painted
"Distri...ions 1" beside a State column that said "Current · Dormant" in 112 of its 127 px, and
said "Current" in 47 of them on the rows that had no suffix.

THE RULE after the fix: names first, then badges, and a badge's status word always. The State column
takes what the widest name leaves of the row (all of its own width when the names are short, no more
than its status word when they are not); a name is elided only when the row cannot hold it even then,
and the badge is the part that is cut, with its whole text in the tooltip.

THE CAUSE is ``figure_list.py``: the State column was set to ``ResizeToContents`` but the
header's ``stretchLastSection`` was left at Qt's default for a tree, True, and the last section is
stretched whatever mode it was given. Column 0 (Stretch) and column 1 (the last section) then
split the row in two, and the name had half of it less the tree's own indentation (40 px for a
figure under a group). ``file_dock.py`` turns that default off; this list did not.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from types import SimpleNamespace as NS

import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from nanoscope.gui.analysis_explorer import AnalysisExplorer
from nanoscope.gui.figure_list import FigureList

from .p2_shell_rig import Controller, record

#: Pixels of room to spare: the font on the owner's screen is not the one measured here.
SPARE = 6
NARROWEST = 180          # FigureList.setMinimumWidth
WIDEST = 340             # FigureList.setMaximumWidth


@pytest.fixture
def mac_font(qapp):
    """The Mac's 13 px system font (the offscreen default is 12 px); read when widgets are built."""
    old = qapp.font()
    font = QtGui.QFont(".AppleSystemUIFont")
    font.setPixelSize(13)
    qapp.setFont(font)
    try:
        yield
    finally:
        qapp.setFont(old)


@pytest.fixture
def isolated_settings(qapp):
    org, app_name = qapp.organizationName(), qapp.applicationName()
    qapp.setOrganizationName("NanoScopeTest")
    qapp.setApplicationName("Lay3FigureList")
    QtCore.QSettings().clear()
    try:
        yield
    finally:
        QtCore.QSettings().clear()
        qapp.setOrganizationName(org)
        qapp.setApplicationName(app_name)


def _settle() -> None:
    for _ in range(3):
        QtWidgets.QApplication.processEvents()


def _text_room(tree: QtWidgets.QTreeWidget, item: QtWidgets.QTreeWidgetItem, column: int = 0):
    """``(width the text needs, width the cell gives it)`` as the item delegate lays it out."""
    index = tree.indexFromItem(item, column)
    option = QtWidgets.QStyleOptionViewItem()
    tree.initViewItemOption(option)
    option.rect = tree.visualRect(index)
    option.widget = tree
    tree.itemDelegateForIndex(index).initStyleOption(option, index)
    style = tree.style()
    text_rect = style.subElementRect(QtWidgets.QStyle.SE_ItemViewItemText, option, tree)
    margin = style.pixelMetric(QtWidgets.QStyle.PM_FocusFrameHMargin, option, tree) + 1
    return option.fontMetrics.horizontalAdvance(item.text(column)), text_rect.width() - 2 * margin


def _shown(tree, item) -> str:
    """The name as the row paints it: whole, or Qt's elision of it for the room it has."""
    need, room = _text_room(tree, item)
    option = QtWidgets.QStyleOptionViewItem()
    tree.initViewItemOption(option)
    delegate = tree.itemDelegateForIndex(tree.indexFromItem(item, 0))
    delegate.initStyleOption(option, tree.indexFromItem(item, 0))
    return item.text(0) if need <= room else option.fontMetrics.elidedText(
        item.text(0), option.textElideMode, max(0, room))


def _state_floor(listing) -> int:
    """The width of the widest status word ("Stale", "Saved result") and the ellipsis after it, with
    the cell's margins: the part of a badge that is never cut."""
    tree = listing.tree
    pad = 2 * (tree.style().pixelMetric(QtWidgets.QStyle.PM_FocusFrameHMargin) + 1) + 2
    return max(tree.fontMetrics().horizontalAdvance(i.text(1).split(" · ")[0] + "…") + pad
               for i in listing._items.values())


def _records(*named):
    out = []
    for name, status in named:
        value = record(name)
        value.spec.result.status = status
        out.append(value)
    return tuple(out)


def _hosted(qtbot, records):
    """The Analysis workspace at its default size. Nothing is loaded in it, so every live row
    says '... · Dormant': the longest State text the list ever has to carry."""
    explorer = AnalysisExplorer()
    qtbot.addWidget(explorer)
    explorer.resize(1280, 820)
    explorer.bind_figure_workspace(Controller(*records))
    explorer.show()
    _settle()
    return explorer, explorer.figures_list()


TYPICAL = (("Distributions 1", "current"), ("Distributions 2", "stale"),
           ("Noise 1", "empty"), ("Event waveforms 3", "current"))
#: ...and with a pinned figure, whose badge ("Saved result") has the longest status word.
PINNED = TYPICAL + (("I-V curve 12", "frozen"),)


# ================================================================================================
# the Analysis workspace, at its default size
# ================================================================================================

def test_the_state_column_no_longer_takes_half_the_row(isolated_settings, mac_font, qtbot):
    """THE ROOT CAUSE, as numbers: the name column was 127 of 254 px."""
    explorer, listing = _hosted(qtbot, _records(*TYPICAL))
    tree = listing.tree
    header = tree.header()
    assert not header.stretchLastSection()
    name, state = header.sectionSize(0), header.sectionSize(1)
    assert name + state == pytest.approx(tree.viewport().width(), abs=2)
    assert name >= 0.6 * tree.viewport().width(), (
        f"the name column is {name} px of {tree.viewport().width()} (State {state})")


def test_a_default_figure_name_is_shown_whole_in_the_default_list(isolated_settings, mac_font, qtbot):
    """'Distributions 1' was painted 'Distri...ions 1' in a row with room to spare."""
    records = _records(*TYPICAL)
    _explorer, listing = _hosted(qtbot, records)
    tree = listing.tree
    assert listing.width() == 260                       # the default, unmoved
    for key in ("Distributions 1", "Distributions 2", "Noise 1", "Event waveforms 3"):
        item = next(i for i in listing._items.values() if i.text(0) == key)
        need, room = _text_room(tree, item)
        # The widest name is given what it asks for (measured from the live font, so exact on any
        # screen); every other name has the difference over.
        assert room >= need + (0 if key == "Event waveforms 3" else SPARE), (
            f"{key!r}: needs {need} px, the cell gives {room}")
        assert _shown(tree, item) == key


def test_a_pinned_figure_costs_the_names_only_what_its_status_word_needs(
        isolated_settings, mac_font, qtbot):
    """'Saved result' is the longest status word. Its row keeps it (cut after it, never inside it),
    and the other names are still whole in the default list."""
    records = _records(*PINNED)
    _explorer, listing = _hosted(qtbot, records)
    tree = listing.tree
    pinned = next(i for i in listing._items.values() if i.text(0) == "I-V curve 12")
    need, room = _text_room(tree, pinned, 1)
    painted = pinned.text(1) if need <= room else tree.fontMetrics().elidedText(
        pinned.text(1), QtCore.Qt.ElideRight, room)
    assert painted.startswith("Saved result"), painted
    assert "Saved result" in pinned.toolTip(1)
    for key in ("Distributions 1", "Distributions 2", "Noise 1", "I-V curve 12"):
        item = next(i for i in listing._items.values() if i.text(0) == key)
        need, room = _text_room(tree, item)
        assert room >= need + SPARE, f"{key!r}: needs {need} px, the cell gives {room}"


def test_every_badge_keeps_its_status_word_and_tips_the_rest(isolated_settings, mac_font, qtbot):
    """Stale / Saved result / No data / Current, each with its '· Dormant': the badge may be cut
    after its status word (the whole of it is in the tooltip); the status word may not."""
    records = _records(*PINNED)
    _explorer, listing = _hosted(qtbot, records)
    tree = listing.tree
    metrics = tree.fontMetrics()
    for item in listing._items.values():
        need, room = _text_room(tree, item, 1)
        word = item.text(1).split(" · ")[0]
        painted = item.text(1) if need <= room else metrics.elidedText(
            item.text(1), QtCore.Qt.ElideRight, room)
        assert painted.startswith(word), (
            f"{item.text(0)!r}: the State cell paints {painted!r} in {room} px; the status "
            f"word {word!r} needs {metrics.horizontalAdvance(word)}")
        if need > room:                                  # cut: the whole badge is one hover away
            assert word in item.toolTip(1)


def test_a_snapshot_row_and_an_unsupported_row_keep_their_room(isolated_settings, mac_font, qtbot):
    records = _records(*TYPICAL)
    _explorer, listing = _hosted(qtbot, records)
    saved = (NS(artifact_id="figure.one", payload={
        "name": "Panel A", "page_id": "iv", "source_label": "Synthetic", "created_at": "2026-11-03"}),
        NS(artifact_id="figure.two", payload={
            "name": "Distributions 1 snapshot with a long name", "page_id": "iv",
            "source_label": "Synthetic", "created_at": "2026-11-03"}))
    listing.set_records(records, saved,
                        unsupported=({"id": "future.id", "name": "Future format", "kind": "new",
                                      "reason": "Schema 99 is newer"},),
                        saved_status={"figure.one": ("Saved snapshot", "Not verified"),
                                      "figure.two": ("Outdated", "The source changed")})
    _settle()
    tree = listing.tree
    for key in ("future.id", "figure.one"):             # short names: whole, with room over
        item = listing._items[key]
        need, room = _text_room(tree, item)
        assert room >= need + SPARE, f"{item.text(0)!r}: needs {need}, room {room}"
        assert item.text(0) in item.toolTip(0)
    long_row = listing._items["figure.two"]            # too long for the row: cut, and tipped whole
    need, room = _text_room(tree, long_row)
    assert need > room and _shown(tree, long_row) != long_row.text(0)
    assert long_row.toolTip(0).startswith(long_row.text(0))


def test_a_rename_is_shown_whole_when_it_fits_and_tipped_when_it_does_not(
        isolated_settings, mac_font, qtbot):
    records = _records(*TYPICAL)
    controller = Controller(*records)
    explorer = AnalysisExplorer()
    qtbot.addWidget(explorer)
    explorer.resize(1280, 820)
    explorer.bind_figure_workspace(controller)
    explorer.show()
    _settle()
    listing = explorer.figures_list()
    key = records[0].spec.figure_id
    controller.rename(key, "Dwell 7")
    qtbot.waitUntil(lambda: listing._items[key].text(0) == "Dwell 7")
    item = listing._items[key]
    need, room = _text_room(listing.tree, item)
    assert room >= need + SPARE and _shown(listing.tree, item) == "Dwell 7"
    long_name = "Distribution of dwell times, run 07, accepted events only, after the re-detection"
    controller.rename(key, long_name)
    qtbot.waitUntil(lambda: listing._items[key].text(0) == long_name)
    item = listing._items[key]
    need, room = _text_room(listing.tree, item)
    assert need > room and _shown(listing.tree, item) != long_name
    assert "…" in _shown(listing.tree, item) or "..." in _shown(listing.tree, item)
    assert item.toolTip(0).startswith(long_name)          # elided: the whole name is in the tip


# ================================================================================================
# the widths the list allows
# ================================================================================================

@pytest.mark.parametrize("width", (NARROWEST, 220, 300, WIDEST))
def test_a_name_is_elided_only_when_the_row_cannot_hold_it(isolated_settings, mac_font, qtbot, width):
    """At every width the list allows: the badge keeps its status word and takes nothing the names
    need beyond that, so a name that is elided is one the row really has no room for."""
    records = _records(*TYPICAL)
    listing = FigureList()
    qtbot.addWidget(listing)
    listing.resize(width, 600)
    listing.show()
    listing.set_records(records, (), current=records[0].spec.figure_id,
                        loaded={records[0].spec.figure_id})
    listing.resize(width, 600)
    _settle()
    tree = listing.tree
    header = tree.header()
    viewport, floor = tree.viewport().width(), _state_floor(listing)
    state, name_need = header.sectionSize(1), tree.sizeHintForColumn(0)
    assert header.sectionSize(0) + state == pytest.approx(viewport, abs=2)
    # The badge keeps its status word, but never more than half the row (what the name had before).
    floor = min(floor, viewport // 2)
    assert floor <= state <= max(floor, viewport - name_need) + 1, (
        f"at {width} px the State column is {state} (floor {floor}, names ask for {name_need} of {viewport})")
    assert header.sectionSize(0) >= viewport - viewport // 2 - 1, "the name has less than it had before"
    for item in listing._items.values():
        need, room = _text_room(tree, item)
        if need > room:                  # elided: the names ask for more than the row has beyond the floor
            assert name_need > viewport - floor - 2, (item.text(0), name_need, viewport, floor)
            assert item.toolTip(0).startswith(item.text(0))
        else:
            assert _shown(tree, item) == item.text(0)


def test_a_wider_list_never_takes_room_from_the_names(isolated_settings, mac_font, qtbot):
    """Names are served first: the room they get only grows as the list widens, and the widest
    default-sized name ('Event waveforms 3', 117 px) is whole from the list's default width up."""
    records = _records(*TYPICAL)
    listing = FigureList()
    qtbot.addWidget(listing)
    rooms, fits = [], {}
    for width in (NARROWEST, 220, 260, 300, WIDEST):
        listing.resize(width, 600)
        listing.show()
        listing.set_records(records, (), current=records[0].spec.figure_id)
        listing.resize(width, 600)
        _settle()
        widest = next(i for i in listing._items.values() if i.text(0) == "Event waveforms 3")
        need, room = _text_room(listing.tree, widest)
        rooms.append(room)
        fits[width] = need <= room
    assert rooms == sorted(rooms), rooms
    assert fits[260] and fits[300] and fits[WIDEST] and not fits[NARROWEST], fits


def test_the_names_keep_their_room_when_a_scrollbar_narrows_the_list(isolated_settings, mac_font, qtbot):
    """Forty figures need a vertical scrollbar, which takes 18 px of the viewport without the list
    being resized: the name column is refitted once the scrollbar is there."""
    records = _records(*(("Distributions %d" % n, "current") for n in range(1, 40)),
                       ("Event waveforms 41", "current"))
    listing = FigureList()
    qtbot.addWidget(listing)
    listing.resize(260, 300)
    listing.show()
    listing.set_records(records, (), current=records[0].spec.figure_id)
    listing.resize(260, 300)
    qtbot.waitUntil(lambda: listing.tree.verticalScrollBar().isVisible())
    _settle()
    widest = listing._items[records[-1].spec.figure_id]
    qtbot.waitUntil(lambda: _text_room(listing.tree, widest)[0] <= _text_room(listing.tree, widest)[1])
    header = listing.tree.header()
    assert header.sectionSize(0) + header.sectionSize(1) == pytest.approx(
        listing.tree.viewport().width(), abs=2)


def test_opening_a_group_refits_the_columns_to_the_names_it_shows(isolated_settings, mac_font, qtbot):
    """A group closed when the rows were built has its names counted out; opening it counts them in.
    (No figure is current, so nothing scrolls the group open behind the test's back.)"""
    records = _records(*TYPICAL)
    listing = FigureList()
    qtbot.addWidget(listing)
    listing.resize(260, 400)
    listing.show()
    listing.set_records(records, ())
    listing.tree.collapseItem(listing.tree.topLevelItem(0))             # "Live"
    listing.set_records(records, ())                                    # rebuilt with it closed
    _settle()
    assert not listing.tree.topLevelItem(0).isExpanded()
    assert listing.tree.header().sectionSize(1) < _state_floor(listing)   # nothing on screen to badge
    listing.tree.expandItem(listing.tree.topLevelItem(0))
    _settle()
    widest = next(i for i in listing._items.values() if i.text(0) == "Event waveforms 3")
    need, room = _text_room(listing.tree, widest)
    assert need <= room, f"after opening 'Live' the widest name needs {need} px, its cell gives {room}"
    assert listing.tree.header().sectionSize(1) >= _state_floor(listing)  # and the badges are back
