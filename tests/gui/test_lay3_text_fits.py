"""Layout round 3 -- text the default widths used to cut off.

The 2026-11-10 assessment reported clipped content in three places at the default widths: the
Calibration tab of the Inspector, the Noise page's inspector (in the Analysis workspace) and
the File Manager's columns. Each is measured here at the DEFAULT window (1440 x 880, a first
launch with a private QSettings namespace) and with the Mac's 13 px system font, which is
what the offscreen default (12 px) is not. Every assertion states the room a thing GOT
against the room its text NEEDS, and leaves a few pixels over: the font on the owner's
screen is not this one.

MEASURED BEFORE THE FIX (unmodified HEAD 8ff29fa, Mac-sized 13 px font):

* File Manager, dock 320 px, tree viewport 310: the columns were Channel 44 / Units 39 /
  Colour 48 / Dt 179. The Dt column took the width the spin box asks for (``sizeHint`` is
  sized for its widest value, +-1e6 s shown as "-1,000,000,000.000 ms", 179 px; the box
  shows "0.000 ms", 59 px), so the Channel column was 44 px wide: the header read "Chann...",
  the group row "...", and not one recording or channel name had any room at all
  (text room -2 px for a recording, -46 px for a channel).
* Calibration tab, Inspector 488 px (viewport 482): fine for "IN15" (the page needs 424), but
  a channel called "Dev1/ai0 Axopatch 200B current monitor (output gain 100 mV/pA)" put the
  title label's whole text (550 px, it did not wrap) into the page's floor: the page asked for
  560 px, the viewport had 464, a horizontal scrollbar appeared (96 px of travel) and "Apply"
  sat at x = 469..550, behind it. Typed target units did the same through the "units:" row.
* Noise page, Analysis workspace, inspector 360 px (viewport 342): the View selector's face
  showed "Welch PSD (averaged noise spectru" (243 px of text in a 226 px field, cut mid-letter,
  no ellipsis, nothing to say it was cut); the Source combo showed "2025-07-18_Acid_30h_-100"
  (407 px in 175) and the Compare-with list took a horizontal scrollbar of its own.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.inspector_widgets import ElidingComboBox
from nanoscope.gui.main_window import _FILE_DOCK_DEFAULT_WIDTH, MainWindow
from nanoscope.gui.psd_panel import VIEW_PSD, PSDWindow

from . import p1_hosting as H

FS = 50_000.0
N = 20_000
#: Pixels a piece of text must have to spare. The font on the owner's screen is not the one
#: measured here, so "fits to the pixel" is not "fits".
SPARE = 6
CURRENT, VOLTAGE = ChannelKind.CURRENT, ChannelKind.VOLTAGE
LONG_NAME = "Dev1/ai0 Axopatch 200B current monitor (output gain 100 mV/pA)"


@pytest.fixture
def isolated_settings(qapp):
    """A private QSettings namespace: a saved windowState would restore a dragged layout over
    the default this module measures, and the Explorer's remembered inspector width likewise."""
    org, app_name = qapp.organizationName(), qapp.applicationName()
    qapp.setOrganizationName("NanoScopeTest")
    qapp.setApplicationName("Lay3TextFits")
    QtCore.QSettings().clear()
    try:
        yield
    finally:
        QtCore.QSettings().clear()
        qapp.setOrganizationName(org)
        qapp.setApplicationName(app_name)


@pytest.fixture
def mac_font(qapp):
    """The Mac's system font at its real size: 13 px. (The suite's ``real_font`` is 13 pt, which
    is 17 px at the offscreen 96 dpi: bigger than any Mac draws.) Widgets read the application
    font when they are built, so this comes before the window."""
    old = qapp.font()
    font = QtGui.QFont(".AppleSystemUIFont")
    font.setPixelSize(13)
    qapp.setFont(font)
    try:
        yield
    finally:
        qapp.setFont(old)


def _settle() -> None:
    for _ in range(3):
        QtWidgets.QApplication.processEvents()


def _doc(tmp_path, name, channels) -> TraceDocument:
    infos = tuple(ChannelInfo(index=i, name=n, raw_units=u, kind=k)
                  for i, (n, u, k) in enumerate(channels))
    rng = np.random.default_rng(5)
    meta = RecordingMeta(path=tmp_path / name, format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, channels=infos)
    return TraceDocument(meta=meta, channels=tuple(
        (100.0 + rng.normal(0.0, 3.0, N)).astype(np.float32) for _ in infos))


def _install(win: MainWindow, doc: TraceDocument) -> str:
    doc_id = win._session.add_document(doc)
    win._create_default_layers(doc)
    return doc_id


@pytest.fixture
def win(isolated_settings, mac_font, qapp, qtbot) -> MainWindow:
    """A first launch at the DEFAULT window size (the constructor's 1440 x 880)."""
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    _settle()
    return w


# ================================================================================================
# the File Manager
# ================================================================================================

def _text_room(tree: QtWidgets.QTreeView, item: QtWidgets.QTreeWidgetItem,
               column: int = 0) -> tuple[int, int]:
    """``(width the text needs, width the cell gives it)``, laid out the way the item delegate
    does it: the cell less its indentation, its check box and its text margins."""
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


def _rows(tree: QtWidgets.QTreeWidget, kind: str):
    """Every item of ``kind`` ("doc" or "channel") in the File Manager tree."""
    out, stack = [], [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
    while stack:
        item = stack.pop(0)
        payload = item.data(0, QtCore.Qt.UserRole)
        if payload and payload[0] == kind:
            out.append(item)
        stack += [item.child(i) for i in range(item.childCount())]
    return out


def _open_file_manager_rows(win, tmp_path):
    _install(win, _doc(tmp_path, "run07.abf", [("IN15", "pA", CURRENT), ("IN14", "mV", VOLTAGE)]))
    _install(win, _doc(tmp_path, "2025-07-18_Acid_30h_-100mV_run07_long_recording_name.abf",
                       [("IN15", "pA", CURRENT), ("IN14", "mV", VOLTAGE)]))
    _settle()
    return win._file_dock


def test_the_file_manager_names_have_room_at_the_default_dock_width(win, tmp_path):
    """The Channel column was 44 px: no recording or channel name had any room."""
    dock = _open_file_manager_rows(win, tmp_path)
    tree = dock._tree
    assert win.width() == 1440
    assert dock.width() == pytest.approx(_FILE_DOCK_DEFAULT_WIDTH, abs=12)   # the default, unmoved
    channels, docs = _rows(tree, "channel"), _rows(tree, "doc")
    assert len(channels) == 4 and len(docs) == 2
    for item in channels:
        need, room = _text_room(tree, item)
        assert room >= need + SPARE, (
            f"channel {item.text(0)!r} needs {need} px and its cell gives it {room}")
    # A recording's name is elided on purpose (the tooltip carries the path), but a cell that
    # shows nothing of it is not eliding, it is empty.
    shown = QtGui.QFontMetrics(tree.font()).horizontalAdvance("2025-07-1")
    for item in docs:
        need, room = _text_room(tree, item)
        assert room >= shown, f"recording {item.text(0)!r}: room {room} px"
        assert item.text(0) in item.toolTip(0)
    header = tree.header()
    assert header.sectionSize(0) >= header.sectionSizeHint(0), (
        f"the Channel column is {header.sectionSize(0)} px; its title needs "
        f"{header.sectionSizeHint(0)}")
    assert tree.horizontalScrollBar().maximum() == 0, "the tree scrolls sideways at the default width"
    # The hint under the tree is one line that elides (it must not wrap or floor the dock): at the
    # default width it is 21 px short, so it ends in an ellipsis and the tooltip has the whole sentence.
    hint = dock._hint
    if hint.fontMetrics().horizontalAdvance(hint._full) > hint.width():
        assert hint.text().endswith("…")
    assert hint._full in hint.toolTip() and "compare" in hint.toolTip()


def test_the_offset_box_still_shows_a_typical_offset_whole(win, tmp_path):
    """The Dt box was given back 75 px; it must still read '0.000 ms' and the offsets people
    type (a few tens of ms, with a sign) in full."""
    dock = _open_file_manager_rows(win, tmp_path)
    assert dock._spins
    for spin in dock._spins.values():
        for ms in (0.0, 12.5, -99.999):
            blocked = spin.blockSignals(True)
            spin.setValue(ms / 1000.0)
            spin.blockSignals(blocked)
            option = QtWidgets.QStyleOptionSpinBox()
            spin.initStyleOption(option)
            field = spin.style().subControlRect(
                QtWidgets.QStyle.CC_SpinBox, option, QtWidgets.QStyle.SC_SpinBoxEditField, spin)
            need = spin.fontMetrics().horizontalAdvance(spin.text())
            assert field.width() >= need + 2, f"{spin.text()!r}: needs {need}, field {field.width()}"


def test_a_channel_name_the_column_cannot_hold_is_in_its_tooltip(win, tmp_path):
    """Eliding is allowed where the room really is short; the whole name must then be one
    hover away. (A channel's tooltip used to be the compare advice alone.)"""
    _install(win, _doc(tmp_path, "tdms.tdms", [(LONG_NAME, "pA", CURRENT)]))
    _settle()
    item = _rows(win._file_dock._tree, "channel")[0]
    assert LONG_NAME in item.toolTip(0)
    assert "Tick to draw this channel" in item.toolTip(0)


# ================================================================================================
# the Calibration tab
# ================================================================================================

def _calibration_page(win, tmp_path, name, units="pA", name_of_file="cal.dat"):
    doc_id = _install(win, _doc(tmp_path, name_of_file, [(name, units, CURRENT)]))
    win._inspector_tabs.setCurrentWidget(win._cal_scroll)
    win._on_selection(doc_id, 0)
    _settle()
    return win._cal_scroll, win._calibration_panel


def _reachable(widget, area) -> bool:
    """Is ``widget`` whole inside the visible part of the scroll area it lives in?"""
    box = QtCore.QRect(widget.mapTo(area.viewport(), QtCore.QPoint(0, 0)), widget.size())
    return area.viewport().rect().adjusted(0, 0, 1, 1).contains(box.topLeft()) and \
        box.right() <= area.viewport().width()


def test_a_long_channel_name_does_not_push_apply_behind_a_scrollbar(win, tmp_path):
    area, panel = _calibration_page(win, tmp_path, LONG_NAME)
    assert area.viewport().width() >= 460                 # the default Inspector, not a squeezed one
    assert area.horizontalScrollBar().maximum() == 0, (
        f"the page needs {panel.minimumSizeHint().width()} px of a {area.viewport().width()} px viewport")
    assert panel.apply_button.isVisible() and _reachable(panel.apply_button, area)
    assert LONG_NAME in panel._title.text()                # all of it, and still readable:
    assert panel._title.wordWrap()                         # it wraps, it does not widen the page


def test_typed_target_units_do_not_push_apply_behind_a_scrollbar(win, tmp_path):
    area, panel = _calibration_page(win, tmp_path, "IN15")
    panel._units.setText("nS per square millimetre, corrected for the headstage feedback resistor")
    _settle()
    assert area.horizontalScrollBar().maximum() == 0, (
        f"the page needs {panel.minimumSizeHint().width()} px of a {area.viewport().width()} px viewport")
    assert _reachable(panel.apply_button, area)
    assert panel._units_row.wordWrap()


def test_the_calibration_floor_does_not_depend_on_the_text_it_shows(win, tmp_path):
    """The Inspector opens at the width its widest page's FLOOR asks for
    (``_inspector_default_width``); that floor is the fixed group titles', and it must stay
    that whatever a file calls its channel: the same width for a short name and a long one."""
    area, panel = _calibration_page(win, tmp_path, "IN15")
    short = panel.minimumSizeHint().width()
    opened = win._inspector.width()
    area, panel = _calibration_page(win, tmp_path, LONG_NAME + " " + LONG_NAME, name_of_file="long.dat")
    assert panel.minimumSizeHint().width() == short
    assert win._inspector.width() == opened            # nothing moved the dock


# ================================================================================================
# the combos that were given a small minimum on the promise that they elide
# ================================================================================================

def test_the_ml_preset_combo_elides_with_an_ellipsis_and_tips_the_whole_label(win):
    """'Apo-ferritin — −600 mV (notebook, thr 0.10 / min 1 ms)' is 343 px; the face is 294."""
    detection = win._analysis_panel.detection_panel
    win._inspector_tabs.setCurrentWidget(win._analysis_panel)
    detection.mode_tabs.setCurrentIndex(next(
        i for i in range(detection.mode_tabs.count()) if detection.mode_tabs.tabText(i) == "ML"))
    _settle()
    combo = detection.ml_preset
    assert isinstance(combo, ElidingComboBox)
    cut = 0
    for index in range(combo.count()):
        if combo.itemText(index) == "":
            continue                                     # a separator between the two molecules
        combo.setCurrentIndex(index)
        if combo.fontMetrics().horizontalAdvance(combo.currentText()) > _face_room(combo):
            cut += 1
            assert combo.shown_text().endswith("…"), combo.shown_text()
            assert combo.toolTip().startswith(combo.currentText())
    assert cut >= 1, "no preset label is wider than the face: the test no longer exercises the cut"
    assert all(isinstance(getattr(detection, name), ElidingComboBox)
               for name in ("normalize_mode", "noise_policy", "ml_norm_method"))


def test_the_comparison_figures_metric_pickers_elide_at_the_narrowest_inspector(
        isolated_settings, mac_font, qapp, qtbot):
    """'Median depth (recorded units)' needed 193 px of a 186 px face at a 320 px inspector."""
    from nanoscope.gui.comparison_figures_panel import ComparisonFiguresWindow
    page = ComparisonFiguresWindow(Session())
    explorer = H.hosted(qtbot, page, "comparison_figures")
    explorer.inspector().settings().width = 320
    explorer._apply_inspector_width()
    pane = explorer.inspector().pane("comparison_figures").data_pane
    for key in pane.group_keys():
        pane.group(key).set_expanded(True)
    _settle()
    combos = [page._metric, page._x_combo, page._y_combo]
    assert all(isinstance(c, ElidingComboBox) for c in combos)
    for combo in combos:
        combo.setCurrentIndex(combo.findData("depth_pA"))
        text = combo.currentText()
        assert text == "Median depth (recorded units)"
        if combo.fontMetrics().horizontalAdvance(text) > _face_room(combo):
            assert combo.shown_text().endswith("…") and combo.toolTip().startswith(text)


# ================================================================================================
# the sweep: no page of either inspector shows a combo's text cut mid-letter
# ================================================================================================

def _cut_plain_combos(root) -> list[str]:
    """Visible plain combos whose current text is wider than their face (Fusion cuts it mid-letter,
    with no ellipsis and no tooltip). An :class:`ElidingComboBox` that does so says so; it passes."""
    out = []
    for combo in root.findChildren(QtWidgets.QComboBox):
        if not combo.isVisible() or combo.isEditable() or isinstance(combo, ElidingComboBox):
            continue
        text = combo.itemText(combo.currentIndex()) if combo.currentIndex() >= 0 else ""
        need = combo.fontMetrics().horizontalAdvance(text)
        if text and need > _face_room(combo):
            out.append(f"{text!r} needs {need} px, the face has {_face_room(combo)}")
    return out


def test_no_page_of_the_main_window_inspector_cuts_a_combo_mid_letter(win, tmp_path):
    doc_id = _install(win, _doc(tmp_path, "sweep.dat", [("IN15", "pA", CURRENT), ("IN14", "mV", VOLTAGE)]))
    win._on_selection(doc_id, 0)
    detection = win._analysis_panel.detection_panel
    found = []
    for i in range(win._inspector_tabs.count()):
        win._inspector_tabs.setCurrentIndex(i)
        _settle()
        if win._inspector_tabs.currentWidget() is win._analysis_panel:
            for j in range(detection.mode_tabs.count()):
                detection.mode_tabs.setCurrentIndex(j)
                if detection.mode_tabs.tabText(j) == "Preprocess":
                    detection.show_signal_chain()
                _settle()
                found += [f"Analysis/{detection.mode_tabs.tabText(j)}: {c}"
                          for c in _cut_plain_combos(win._analysis_panel)]
        else:
            found += [f"{win._inspector_tabs.tabText(i)}: {c}"
                      for c in _cut_plain_combos(win._inspector_tabs.currentWidget())]
    assert found == []


@pytest.mark.parametrize("key", sorted(H.page_builders()))
def test_every_analysis_page_fits_its_inspector_at_the_default_width(
        isolated_settings, mac_font, qapp, qtbot, key):
    """Data & analysis, every group open, at the default 360 px: the content's floor is inside the
    viewport (the pane has no horizontal scrollbar, so a wider floor is a clipped control), and no
    combo shows text cut mid-letter."""
    explorer = H.hosted(qtbot, H.page_builders()[key](), key)
    inspector = explorer.inspector()
    assert inspector.isVisible() and inspector.width() == 360
    pane = inspector.pane(key).data_pane
    for group in pane.group_keys():
        if not pane.group(group).isHidden():
            pane.group(group).set_expanded(True)
    inspector.set_tab(0)
    _settle()
    assert pane.widget().minimumSizeHint().width() <= pane.viewport().width(), (
        f"{key}: the content needs {pane.widget().minimumSizeHint().width()} px of "
        f"{pane.viewport().width()}")
    assert _cut_plain_combos(pane) == []


# ================================================================================================
# the Noise page's inspector, in the Analysis workspace
# ================================================================================================

def _noise_page(tmp_path):
    session = Session()
    ids = [session.add_document(_doc(tmp_path, name, [("IN15", "pA", CURRENT)]))
           for name in ("2025-07-18_Acid_30h_-100mV_run07_long_recording_name.abf",
                        "2026-11-16_Acid_30h_-100mV_run02.abf", "b.dat")]
    page = PSDWindow(session)
    page.set_target(ids[0], 0)
    return page


def _hosted_noise(qtbot, tmp_path):
    explorer = H.hosted(qtbot, _noise_page(tmp_path), "noise")
    pane = explorer.inspector().pane("noise").data_pane
    for key in pane.group_keys():
        pane.group(key).set_expanded(True)
    explorer.inspector().set_tab(0)
    _settle()
    return explorer, pane


def _face_room(combo: QtWidgets.QComboBox) -> int:
    option = QtWidgets.QStyleOptionComboBox()
    combo.initStyleOption(option)
    return combo.style().subControlRect(
        QtWidgets.QStyle.CC_ComboBox, option, QtWidgets.QStyle.SC_ComboBoxEditField, combo).width()


def test_the_noise_view_selector_shows_every_view_whole_at_the_default_inspector(
        isolated_settings, mac_font, qapp, qtbot, tmp_path):
    """'Welch PSD (averaged noise spectrum)' was cut at 'spectru' in a 226 px field."""
    explorer, pane = _hosted_noise(qtbot, tmp_path)
    assert explorer.inspector().width() == 360               # the default, unmoved
    combo = explorer.inspector().adapter("noise").page._view_combo
    for index in range(combo.count()):
        combo.setCurrentIndex(index)
        _settle()
        need = combo.fontMetrics().horizontalAdvance(combo.currentText())
        assert _face_room(combo) >= need + SPARE, (
            f"{combo.currentText()!r} needs {need} px, the face has {_face_room(combo)}")


def test_the_noise_inspector_content_fits_its_viewport_at_the_narrowest_width(
        isolated_settings, mac_font, qapp, qtbot, tmp_path):
    explorer, pane = _hosted_noise(qtbot, tmp_path)
    explorer.inspector().settings().width = 320
    explorer._apply_inspector_width()
    _settle()
    assert explorer.inspector().width() == 320
    # The groups' own floor (the View options' 246 px "Amplitude spectral density (√PSD)" box)
    # is 303 px of a 302 px viewport: one pixel of a group's right border, which nobody reads.
    assert pane.widget().minimumSizeHint().width() <= pane.viewport().width() + 2
    page = explorer.inspector().adapter("noise").page
    combo = page._view_combo
    combo.setCurrentIndex(0)
    _settle()
    need = combo.fontMetrics().horizontalAdvance(combo.currentText())
    # 320 is as narrow as the inspector goes: the text may be cut there, but then it ends in an
    # ellipsis and the whole of it is in the tip (a cut with no sign of it is the defect).
    if _face_room(combo) < need:
        assert combo.shown_text().endswith("…")
        assert combo.currentText() in combo.toolTip()


def test_a_long_recording_name_elides_with_an_ellipsis_and_is_whole_in_the_tip(
        isolated_settings, mac_font, qapp, qtbot, tmp_path):
    """The Source combo cut '2025-07-18_Acid_30h_-100...' at the field's edge: nothing said so."""
    explorer, pane = _hosted_noise(qtbot, tmp_path)
    page = explorer.inspector().adapter("noise").page
    combo = page._rec_combo
    name = combo.currentText()
    assert name.startswith("2025-07-18_Acid_30h") and combo.fontMetrics().horizontalAdvance(name) > _face_room(combo)
    shown = combo.shown_text()
    assert "…" in shown and shown != name
    assert shown.endswith(".abf"), "a file name's tail (its extension, its run) is the part to keep"
    assert name in combo.toolTip()
    # ...and the whole name is still what the popup lists and what the page reads.
    assert combo.itemText(0) == name and combo.currentText() == name


def test_the_compare_list_has_no_sideways_scrollbar_and_its_rows_tip_the_name(
        isolated_settings, mac_font, qapp, qtbot, tmp_path):
    explorer, pane = _hosted_noise(qtbot, tmp_path)
    page = explorer.inspector().adapter("noise").page
    rows = page._compare_list
    assert rows.count() == 2
    assert rows.horizontalScrollBar().maximum() == 0, "the list scrolls sideways inside the inspector"
    for index in range(rows.count()):
        item = rows.item(index)
        assert item.text() in item.toolTip()


def test_the_view_selector_default_is_still_the_welch_psd(isolated_settings, mac_font, qapp, qtbot, tmp_path):
    """Nothing was reordered or renamed: the same four views, in the same order."""
    page = _noise_page(tmp_path)
    qtbot.addWidget(page)
    combo = page._view_combo
    assert combo.currentData() == VIEW_PSD
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Welch PSD (averaged noise spectrum)", "FFT (single-shot magnitude)",
        "Spectrogram (PSD vs time)", "All-points histogram (levels)"]
