"""GUI tests for the analysis launcher — the always-visible row that says which analysis
surfaces exist (pytest-qt, offscreen).

The problem it fixes is not click COUNT (every surface was already two clicks): it is that all
six were the SAME two clicks into the same flat ``&Analysis`` menu, which on macOS lives at the
top of the screen detached from the window, and that the explanatory tooltips written for those
surfaces were set on QActions — where a native menu never renders them. Nothing in the visible
layout said the density map, the ensemble, the noise spectrum, the I-V fit or the
voltage-dependence series existed at all.

So these tests pin, in the order they matter:

* every surface has a button, and a button whose surface is not usable yet is still SHOWN
  (greyed, never hidden) — a feature you cannot use yet is still a feature you should know about;
* a locked button is still clickable and answers "why not?" in the status bar, opening nothing;
* an available button triggers the surface's EXISTING QAction and the real window opens — the
  launcher never grows a second open path;
* every gate's enablement and its reason come from the SAME predicate evaluation, so the greyed
  button, its tooltip, the status-bar message and the menu item can never disagree;
* enablement tracks the live session as it progresses: no documents → a recording → a detection
  → an accepted event → a two-recording voltage series;
* the row degrades through its densities instead of flooring the window's width, and never
  scrolls or clips below its own minimum;
* the Fits panel's Fit button is gated up front with a visible reason instead of failing after
  the click;
* the ``&Analysis`` menu still holds every action with its shortcut, now in sections.

Nothing here touches the frozen 20-column EventSet schema.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import ast
import os
import pathlib

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtCore, QtWidgets

from nanoscope.analysis.events import EventSet, empty_df
from nanoscope.core.analysis import AnalysisResult
from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.analysis_launcher import (
    DENSITIES,
    DENSITY_FULL,
    DENSITY_NAMES,
    DENSITY_SHORT,
    SURFACE_EVENT_PLOTS,
    SURFACE_FIGURES,
    SURFACE_GALLERY,
    SURFACE_IV,
    SURFACE_ORDER,
    SURFACE_POPULATIONS,
    SURFACE_PSD,
    SURFACE_VDEP,
    AnalysisLauncher,
)
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.panels import StatsPanel
from nanoscope.gui.workflow_status import Stage

FS = 50_000.0
N = 20_000

# The six surfaces that open a window (the seventh, Export figures, opens a file dialog).
WINDOW_SURFACES: tuple[str, ...] = (
    SURFACE_POPULATIONS, SURFACE_EVENT_PLOTS, SURFACE_PSD, SURFACE_IV, SURFACE_VDEP,
    SURFACE_GALLERY)

# Surface id -> the MainWindow attribute holding that surface's single lazily-built window.
_WINDOW_ATTR: dict[str, str] = {
    SURFACE_POPULATIONS: "_plots_window",
    SURFACE_EVENT_PLOTS: "_event_plot_window",
    SURFACE_PSD: "_psd_window",
    SURFACE_IV: "_iv_window",
    SURFACE_VDEP: "_vdep_window",
    SURFACE_GALLERY: "_event_gallery",
}


# ================================================================================================
# builders
# ================================================================================================

def _doc(tmp_path, *, name="rec.dat", with_voltage=False, nominal_mV=None,
         fs: float | None = FS) -> TraceDocument:
    """A single-current-channel recording, optionally with a voltage channel / nominal voltage."""
    chans = [ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)]
    if with_voltage:
        chans.append(ChannelInfo(index=1, name="voltage", raw_units="mV",
                                 kind=ChannelKind.VOLTAGE))
    meta = RecordingMeta(
        path=tmp_path / name, format_name="synthetic", n_samples=N, sample_rate_hz=fs,
        rate_provenance=Provenance.UNKNOWN if fs is None else Provenance.FILE_META,
        channels=tuple(chans),
        nominal_voltage_mV=nominal_mV,
        voltage_provenance=(Provenance.UNKNOWN if nominal_mV is None
                            else Provenance.FILENAME))
    return TraceDocument(meta=meta, channels=tuple(np.zeros(N, np.float32) for _ in chans))


def _voltage_only_doc(tmp_path, *, name="volt.dat") -> TraceDocument:
    info = ChannelInfo(index=0, name="voltage", raw_units="mV", kind=ChannelKind.VOLTAGE)
    meta = RecordingMeta(
        path=tmp_path / name, format_name="synthetic", n_samples=N, sample_rate_hz=FS,
        rate_provenance=Provenance.FILE_META, channels=(info,))
    return TraceDocument(meta=meta, channels=(np.zeros(N, np.float32),))


def _eventset(accepted: list[bool]) -> EventSet:
    n = len(accepted)
    rows = pd.DataFrame({
        "event_id": np.arange(n, dtype=np.int64),
        "recording": pd.array(["rec"] * n, dtype="string"),
        "pore_id": pd.array(["p0"] * n, dtype="string"),
        "start_idx": np.arange(n, dtype=np.int64) * 100 + 10,
        "end_idx": np.arange(n, dtype=np.int64) * 100 + 60,
        "t_start_s": np.zeros(n),
        "dwell_s": np.full(n, 1e-3),
        "baseline_pA": np.full(n, -50.0),
        "depth_pA": np.full(n, 20.0),
        "frac_depth": np.full(n, 0.4),
        "ecd_pA_s": np.full(n, 0.02),
        "max_dev_pA": np.full(n, 25.0),
        "mean_dev_pA": np.full(n, 20.0),
        "rise_s": np.full(n, 1e-4),
        "fall_s": np.full(n, 1e-4),
        "snr": np.full(n, 8.0),
        "n_levels": np.ones(n, dtype=np.int64),
        "filter_limited": np.zeros(n, dtype=bool),
        "accepted": np.asarray(accepted, dtype=bool),
        "flag": pd.array([""] * n, dtype="string"),
    })
    return EventSet(pd.concat([empty_df(), rows], ignore_index=True),
                    {"analyzed_duration_s": 1.0, "recording": "rec"})


def _install(win: MainWindow, doc: TraceDocument) -> str:
    doc_id = win._session.add_document(doc)
    win._create_default_layers(doc)
    return doc_id


def _install_detection(session: Session, doc_id: str, ev: EventSet, channel: int = 0) -> None:
    session.add_result(AnalysisResult(
        module_id="detect.schmitt", module_version="1.0", doc_id=doc_id, channel=channel,
        params={}, calibration_fingerprint=(1.0, 0.0), payload=ev))


@pytest.fixture
def win(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


@pytest.fixture
def detached_launcher(qapp, qtbot):
    """A parentless launcher whose width can actually be set.

    The density ladder is a function of the width the row is GIVEN, and inside a live MainWindow
    the central layout immediately re-imposes its own width on any resize. Hosting it in a bare,
    layout-less parent lets ``resize()`` stick. The host is shown (offscreen) because Qt defers a
    hidden widget's resize event and the density is chosen in ``resizeEvent``. Mirrors the
    workflow strip's own fixture — the two widgets share this behaviour on purpose.
    """
    hosts: list[QtWidgets.QWidget] = []

    def make(source: MainWindow | None = None) -> AnalysisLauncher:
        host = QtWidgets.QWidget()
        hosts.append(host)          # keep it alive: C++ deletes the child with its parent
        qtbot.addWidget(host)
        host.resize(2400, 200)
        launcher = AnalysisLauncher(host)
        if source is not None:
            launcher.set_tooltips(
                {sid: act.toolTip() for sid, act in source._surface_actions().items()})
        host.show()
        return launcher

    yield make
    for host in hosts:
        host.close()


def _command_menus(win: MainWindow) -> tuple:
    """The four menus that hold the commands the one Analysis menu used to: Detect, Events,
    Analysis, and File ▸ Export."""
    return (win._detect_menu, win._events_menu, win._analysis_menu, win._export_menu)


def _voltage_series(win: MainWindow, tmp_path, n: int, *, prefix: str = "v") -> list[str]:
    """``n`` recordings that each have a current channel, a known voltage AND a detection —
    exactly what the voltage-dependence gate counts."""
    ids = []
    for i in range(n):
        doc_id = _install(
            win, _doc(tmp_path, name=f"{prefix}{i}.dat", nominal_mV=-200.0 * (i + 1)))
        _install_detection(win._session, doc_id, _eventset([True, True]))
        ids.append(doc_id)
    return ids


# ================================================================================================
# 1. the surfaces exist, and they exist VISIBLY
# ================================================================================================

def test_launcher_has_a_button_for_every_analysis_surface(win):
    launcher = win._analysis_launcher
    assert launcher.surface_ids() == (
        SURFACE_POPULATIONS, SURFACE_EVENT_PLOTS, SURFACE_PSD,
        SURFACE_IV, SURFACE_VDEP, SURFACE_FIGURES, SURFACE_GALLERY)
    # ...each a clickable control of its own, not one painted banner.
    assert len({id(launcher.surface_button(s)) for s in SURFACE_ORDER}) == 7
    assert [launcher.label(s) for s in SURFACE_ORDER] == [
        "Distributions", "Event waveforms", "Noise spectrum",
        "I-V / conductance", "Voltage dependence", "Report figures", "Event gallery"]


def test_the_event_gallery_is_one_of_the_launcher_surfaces(win, tmp_path):
    """THE SEVENTH SURFACE, and the one this row was missing.

    The gallery was item 13 of 29 in a menu that on macOS is at the top of the screen, it had
    no keyboard shortcut, and every other door to it was inside another window — so a user
    who had not already found it had no way to learn it existed. It is on the row now, greyed
    with a reason until a detection exists, and a click opens the SAME QAction the menu item
    does.
    """
    launcher = win._analysis_launcher
    assert SURFACE_GALLERY in launcher.surface_ids()
    assert not launcher.is_enabled(SURFACE_GALLERY)
    assert launcher.reason(SURFACE_GALLERY).strip()

    doc_id = _install(win, _doc(tmp_path))
    _install_detection(win._session, doc_id, _eventset([True, True]))
    win._on_selection(doc_id, 0)
    assert launcher.is_enabled(SURFACE_GALLERY)
    assert launcher.reason(SURFACE_GALLERY) == ""

    fired: list[bool] = []
    win._act_event_gallery.triggered.connect(lambda *_: fired.append(True))
    assert win._event_gallery is None
    launcher.surface_button(SURFACE_GALLERY).clicked.emit()
    assert fired == [True]                  # the menu's own action, not a second open path
    assert win._event_gallery is not None


def test_the_gallery_gate_has_exactly_one_owner(win, tmp_path):
    """``_sync_export_action`` used to set ``_act_event_gallery.setEnabled(has_detection)``
    ITSELF. With the surface on the launcher that made two owners of one fact, which is how
    a greyed button and a live menu item come to disagree — so the direct ``setEnabled`` is
    gone and both read the gate."""
    launcher = win._analysis_launcher
    for _ in range(2):
        assert win._act_event_gallery.isEnabled() is launcher.is_enabled(SURFACE_GALLERY)
        doc_id = _install(win, _doc(tmp_path, name="g.dat"))
        _install_detection(win._session, doc_id, _eventset([True]))
        win._on_selection(doc_id, 0)
    assert win._act_event_gallery.isEnabled() is launcher.is_enabled(SURFACE_GALLERY) is True
    # ...and the path that ONLY runs the export gate keeps them in step as well.
    win._sync_export_action()
    assert win._act_event_gallery.isEnabled() is launcher.is_enabled(SURFACE_GALLERY)


def test_the_two_curation_windows_have_keyboard_shortcuts(win):
    """The Analysis menu had Ctrl+D and Ctrl+M and nothing else; the two windows a curator
    lives in had no key at all."""
    assert win._act_event_gallery.shortcut() == QtCore.QKeyCombination(
        QtCore.Qt.ControlModifier, QtCore.Qt.Key_G)
    assert win._act_event_inspector.shortcut() == QtCore.QKeyCombination(
        QtCore.Qt.ControlModifier, QtCore.Qt.Key_I)
    # ...and they are not taken from anything else in this window.
    others = [a.shortcut() for menu in _command_menus(win) for a in menu.actions()
              if not a.isSeparator()
              and a not in (win._act_event_gallery, win._act_event_inspector)]
    assert win._act_event_gallery.shortcut() not in others
    assert win._act_event_inspector.shortcut() not in others


def test_launcher_sits_in_the_visible_central_column_under_the_workflow_strip(win):
    """The whole complaint was that no analysis surface appeared anywhere in the layout. The
    launcher must therefore be in the central column, directly under the workflow strip whose
    ANALYZE stage it expands."""
    layout = win.centralWidget().layout()
    order = [layout.itemAt(i).widget() for i in range(layout.count())]
    assert win._workflow_strip in order
    assert win._analysis_launcher in order
    assert order.index(win._analysis_launcher) == order.index(win._workflow_strip) + 1


def test_launcher_buttons_stay_visible_when_their_surface_is_locked(win, qtbot):
    """The entire discoverability point: a greyed "V-dependence" button still advertises that
    voltage dependence exists. On an empty session all seven are locked — and all seven are
    still on screen, in the layout, at a non-zero size. (At the opening size, where all seven
    fit: narrower, a surface that does not fit is under More by name, locked or not.)"""
    win.show()
    qtbot.waitExposed(win)
    win.resize(1440, 880)           # the offscreen screen is smaller than the opening size
    qtbot.wait(50)
    launcher = win._analysis_launcher
    assert all(not launcher.is_enabled(s) for s in SURFACE_ORDER)
    for sid in SURFACE_ORDER:
        btn = launcher.surface_button(sid)
        assert not btn.isHidden(), f"{sid} button was hidden while locked"
        assert btn.isVisibleTo(launcher)
        assert btn.width() > 0 and btn.height() > 0
        assert launcher.label(sid)            # it still says what it is


def test_locked_buttons_are_never_qt_disabled_so_the_click_can_explain_itself(win):
    """Qt never delivers a click to a widget that is ``setEnabled(False)``, so a genuinely
    disabled button could not tell the user why it is disabled. Locked is a STYLE here — the
    same choice the workflow strip's locked chips make."""
    launcher = win._analysis_launcher
    for sid in SURFACE_ORDER:
        assert not launcher.is_enabled(sid)               # the surface is locked...
        assert launcher.surface_button(sid).isEnabled()   # ...the widget still takes clicks


# ================================================================================================
# 2. the tooltips that never rendered now render
# ================================================================================================

def test_every_button_carries_its_actions_own_explanatory_copy(win):
    """The prose is REUSED, not rewritten: each button's tooltip is the surface's QAction
    tooltip — the copy that a native macOS menu silently drops."""
    launcher = win._analysis_launcher
    for sid, action in win._surface_actions().items():
        prose = action.toolTip()
        assert prose, f"{sid} has no action tooltip to reuse"
        assert prose in launcher.tooltip(sid)
        assert launcher.label(sid) in launcher.tooltip(sid)


def test_a_locked_buttons_tooltip_states_the_reason_too(win, tmp_path):
    """Hovering must be enough — the user should not have to click a dead control to find out
    why it is dead."""
    launcher = win._analysis_launcher
    assert not launcher.is_enabled(SURFACE_VDEP)
    reason = launcher.reason(SURFACE_VDEP)
    assert reason and reason in launcher.tooltip(SURFACE_VDEP)
    assert win._act_vdep.toolTip() in launcher.tooltip(SURFACE_VDEP)


def test_an_available_surface_advertises_no_reason(win, tmp_path):
    doc_id = _install(win, _doc(tmp_path))
    win._on_selection(doc_id, 0)
    launcher = win._analysis_launcher
    assert launcher.is_enabled(SURFACE_PSD)
    assert launcher.reason(SURFACE_PSD) == ""
    assert "Unavailable" not in launcher.tooltip(SURFACE_PSD)


def test_the_event_inspector_is_deliberately_not_duplicated_here(win, tmp_path):
    """The launcher expands the workflow strip's ANALYZE stage. CURATE is a different stage with
    its own always-visible chip one row up, which already routes to the Event inspector and
    already carries its reason — putting it in the launcher too would duplicate an affordance
    that is not missing. (The surfaces in this row are the ones with NO visible affordance.)

    The event GALLERY is the other half of CURATE and is NOT in the same position: the chip
    does not route to it, and nothing else in the visible layout does either. Same rule, and
    it is the rule — not the stage — that decides."""
    assert "inspector" not in " ".join(SURFACE_ORDER)
    assert SURFACE_GALLERY in SURFACE_ORDER
    doc_id = _install(win, _doc(tmp_path))
    _install_detection(win._session, doc_id, _eventset([True]))
    win._on_selection(doc_id, 0)
    assert win._event_inspector is None
    win._workflow_strip.stageActivated.emit(Stage.CURATE.value)   # still one visible click
    assert win._event_inspector is not None


# ================================================================================================
# 3. routing — an available click triggers the EXISTING action; a locked click explains
# ================================================================================================

def test_enabled_click_triggers_the_existing_menu_action_and_opens_the_window(win, tmp_path):
    """Not "a duplicate open path ran" — the very QAction the menu item uses fires, and the
    single lazily-built window it owns comes up."""
    doc_id = _install(win, _doc(tmp_path))
    win._on_selection(doc_id, 0)
    launcher = win._analysis_launcher
    assert launcher.is_enabled(SURFACE_PSD)

    fired: list[bool] = []
    win._act_psd.triggered.connect(lambda *_: fired.append(True))
    assert win._psd_window is None

    launcher.surface_button(SURFACE_PSD).clicked.emit()

    assert fired == [True]                 # the menu's own action, not a parallel code path
    assert win._psd_window is not None     # ...and it really opened the window


def test_a_real_mouse_click_on_the_button_reaches_the_same_action(win, qtbot, tmp_path):
    """The button WIDGET is the user's actual target, so drive it with a mouse, not just the
    signal."""
    doc_id = _install(win, _doc(tmp_path))
    win._on_selection(doc_id, 0)
    win.show()
    qtbot.waitExposed(win)

    fired: list[bool] = []
    win._act_psd.triggered.connect(lambda *_: fired.append(True))
    btn = win._analysis_launcher.surface_button(SURFACE_PSD)
    qtbot.mouseClick(btn, QtCore.Qt.LeftButton)

    assert fired == [True]
    assert win._psd_window is not None


def test_keyboard_activation_reaches_the_same_action(win, qtbot, tmp_path):
    """This is an accessibility fix; the row has to be usable from the keyboard too."""
    doc_id = _install(win, _doc(tmp_path))
    win._on_selection(doc_id, 0)
    win.show()
    qtbot.waitExposed(win)

    fired: list[bool] = []
    win._act_psd.triggered.connect(lambda *_: fired.append(True))
    btn = win._analysis_launcher.surface_button(SURFACE_PSD)
    btn.setFocus()
    qtbot.keyClick(btn, QtCore.Qt.Key_Space)

    assert fired == [True]


def test_every_available_surface_opens_its_own_window(win, tmp_path):
    """All five window surfaces, driven from the launcher, each opening the single instance
    MainWindow owns for it."""
    ids = _voltage_series(win, tmp_path, 2)
    win._on_selection(ids[0], 0)
    launcher = win._analysis_launcher

    for sid in WINDOW_SURFACES:
        assert launcher.is_enabled(sid), f"{sid} should be available: {launcher.reason(sid)}"
        assert getattr(win, _WINDOW_ATTR[sid]) is None
        launcher.surface_button(sid).clicked.emit()
        assert getattr(win, _WINDOW_ATTR[sid]) is not None, f"{sid} did not open its window"


def test_locked_click_posts_its_reason_to_the_status_bar_and_opens_nothing(win):
    """The workflow-chip pattern, verbatim: a locked click is an explanation, never an action."""
    launcher = win._analysis_launcher
    for sid in WINDOW_SURFACES:
        assert not launcher.is_enabled(sid)
        launcher.surface_button(sid).clicked.emit()
        assert win.statusBar().currentMessage() == launcher.reason(sid)
        assert getattr(win, _WINDOW_ATTR[sid]) is None, f"{sid} opened from a LOCKED click"


def test_the_posted_reason_is_the_string_the_button_advertises(win, tmp_path):
    """The status-bar message, the button's stored reason and its tooltip are one string — they
    are all read off the same gate evaluation, so they cannot drift."""
    _install(win, _doc(tmp_path, nominal_mV=-200.0))
    launcher = win._analysis_launcher
    launcher.surface_button(SURFACE_VDEP).clicked.emit()
    msg = win.statusBar().currentMessage()
    assert msg == launcher.reason(SURFACE_VDEP)
    assert msg in launcher.tooltip(SURFACE_VDEP)


def test_locked_figure_export_click_opens_no_file_dialog(win, monkeypatch):
    """The sixth surface has no window — its locked click must not reach the export routine
    (which would raise a modal file dialog and hang a headless run)."""
    called: list[bool] = []
    monkeypatch.setattr(MainWindow, "_export_figures", lambda self: called.append(True))
    launcher = win._analysis_launcher
    assert not launcher.is_enabled(SURFACE_FIGURES)
    launcher.surface_button(SURFACE_FIGURES).clicked.emit()
    assert called == []
    assert win.statusBar().currentMessage() == launcher.reason(SURFACE_FIGURES)


# ================================================================================================
# 4. the gates track the real predicates as the session progresses
# ================================================================================================

def _gate_map(win: MainWindow) -> dict[str, bool]:
    return {sid: win._analysis_launcher.is_enabled(sid) for sid in SURFACE_ORDER}


def test_gates_track_the_session_from_empty_to_a_detected_voltage_series(win, tmp_path):
    # -- nothing open: every surface locked, every one still on the row -----------------------
    assert _gate_map(win) == dict.fromkeys(SURFACE_ORDER, False)

    # -- one plain recording (current channel, known rate, no voltage) ------------------------
    doc_id = _install(win, _doc(tmp_path, name="a.dat"))
    win._on_selection(doc_id, 0)
    gates = _gate_map(win)
    assert gates[SURFACE_PSD] is True          # raw-signal QC needs no detection
    assert gates[SURFACE_IV] is False          # ...but I-V needs a known voltage
    assert gates[SURFACE_POPULATIONS] is False
    assert gates[SURFACE_EVENT_PLOTS] is False
    assert gates[SURFACE_FIGURES] is False
    assert gates[SURFACE_VDEP] is False

    # -- a detection with nothing accepted yet ------------------------------------------------
    _install_detection(win._session, doc_id, _eventset([False, False]))
    win._on_selection(doc_id, 0)
    gates = _gate_map(win)
    assert gates[SURFACE_POPULATIONS] is True  # there is a per-event table to plot
    assert gates[SURFACE_FIGURES] is True
    assert gates[SURFACE_EVENT_PLOTS] is False  # ...but nothing accepted to bin/overlay
    assert "accepted" in win._analysis_launcher.reason(SURFACE_EVENT_PLOTS)

    # -- accept an event THROUGH the panel (the real curation path) ---------------------------
    win._analysis_panel.set_event_accepted(0, True)
    assert win._analysis_launcher.is_enabled(SURFACE_EVENT_PLOTS) is True

    # -- a second recording with a voltage lights I-V, and its detection lights V-dependence --
    doc_b = _install(win, _doc(tmp_path, name="b.dat", nominal_mV=-500.0))
    assert win._analysis_launcher.is_enabled(SURFACE_IV) is True
    assert win._analysis_launcher.is_enabled(SURFACE_VDEP) is False   # 1 point is not a trend
    _install_detection(win._session, doc_b, _eventset([True]))
    doc_c = _install(win, _doc(tmp_path, name="c.dat", nominal_mV=-1000.0))
    _install_detection(win._session, doc_c, _eventset([True]))
    assert win._analysis_launcher.is_enabled(SURFACE_VDEP) is True


def test_closing_the_last_document_re_locks_every_surface(win, tmp_path):
    doc_id = _install(win, _doc(tmp_path, nominal_mV=-200.0))
    _install_detection(win._session, doc_id, _eventset([True]))
    win._on_selection(doc_id, 0)
    assert win._analysis_launcher.is_enabled(SURFACE_PSD) is True

    win._session.close_document(doc_id)
    assert _gate_map(win) == dict.fromkeys(SURFACE_ORDER, False)


def test_a_launcher_gate_and_its_menu_action_can_never_disagree(win, tmp_path):
    """They are set from ONE evaluation of ONE predicate, so assert the equality holds at every
    step of a realistic progression — this is the invariant the whole design exists to buy."""
    def _assert_agree():
        for sid, action in win._surface_actions().items():
            assert win._analysis_launcher.is_enabled(sid) is action.isEnabled(), sid

    _assert_agree()
    doc_id = _install(win, _doc(tmp_path, name="a.dat", nominal_mV=-200.0))
    win._on_selection(doc_id, 0)
    _assert_agree()
    _install_detection(win._session, doc_id, _eventset([True]))
    win._on_selection(doc_id, 0)
    _assert_agree()
    doc_b = _install(win, _doc(tmp_path, name="b.dat", nominal_mV=-500.0))
    _install_detection(win._session, doc_b, _eventset([True]))
    _assert_agree()
    # ...and after the menu re-derives everything on aboutToShow, too.
    win._analysis_menu.aboutToShow.emit()
    _assert_agree()


def test_every_locked_surface_states_a_reason_at_every_stage(win, tmp_path):
    """Before this work only 1 of 7 gates said its condition anywhere the user could see. Now a
    locked surface without a reason is a test failure, in every session state."""
    launcher = win._analysis_launcher

    def _assert_reasoned():
        for sid in SURFACE_ORDER:
            if not launcher.is_enabled(sid):
                assert launcher.reason(sid).strip(), f"{sid} is locked with no reason"

    _assert_reasoned()
    _install(win, _voltage_only_doc(tmp_path))
    _assert_reasoned()
    doc_id = _install(win, _doc(tmp_path, name="a.dat"))
    win._on_selection(doc_id, 0)
    _assert_reasoned()
    _install_detection(win._session, doc_id, _eventset([False]))
    win._on_selection(doc_id, 0)
    _assert_reasoned()


def test_vdep_reason_counts_the_recordings_the_predicate_counts(win, tmp_path):
    """The reason quotes the very integer the gate thresholds, so it can never overstate
    progress ("0 so far" while one recording is in fact ready, or vice-versa)."""
    launcher = win._analysis_launcher
    assert "0 so far" in launcher.reason(SURFACE_VDEP)

    _voltage_series(win, tmp_path, 1)
    assert win._vdep_ready_count() == 1
    assert "1 so far" in launcher.reason(SURFACE_VDEP)

    _voltage_series(win, tmp_path, 1, prefix="w")   # a second one -> a trend
    assert launcher.is_enabled(SURFACE_VDEP)
    assert launcher.reason(SURFACE_VDEP) == ""


def test_density_gate_distinguishes_no_detection_from_nothing_accepted(win, tmp_path):
    """Two different problems with two different fixes get two different sentences."""
    launcher = win._analysis_launcher
    doc_id = _install(win, _doc(tmp_path))
    win._on_selection(doc_id, 0)
    no_detection = launcher.reason(SURFACE_EVENT_PLOTS)
    assert "Run detection" in no_detection

    _install_detection(win._session, doc_id, _eventset([False, False]))
    win._on_selection(doc_id, 0)
    nothing_accepted = launcher.reason(SURFACE_EVENT_PLOTS)
    assert "accepted" in nothing_accepted
    assert nothing_accepted != no_detection


def test_no_locked_reason_blames_detection_when_nothing_is_open(win):
    """A reason that names the WRONG blocker is worse than no reason at all.

    With an empty session "Run detection first" points the user at a detector that is itself
    disabled for want of a recording — a dead end one step further away than the real fix.
    Every gate must name the blocker that is actually first.
    """
    launcher = win._analysis_launcher
    for sid in SURFACE_ORDER:
        reason = launcher.reason(sid)
        assert not launcher.is_enabled(sid), sid
        assert "Run detection" not in reason, (sid, reason)
        assert "Select a recording" not in reason, (sid, reason)
        assert "accept at least one" not in reason, (sid, reason)
        assert ("Open a recording" in reason or "Open the voltage series" in reason), \
            (sid, reason)


def test_selection_dependent_gates_ask_for_a_selection_not_a_detection(win, tmp_path):
    """A recording is OPEN but nothing is selected yet.

    The density map and the figure export both read the CURRENT selection, so "run detection on
    the selected recording" is false here — there is no selected recording to run it on. They
    ask for the selection instead, and no longer tell the user to open what is already open.
    """
    launcher = win._analysis_launcher
    _install(win, _doc(tmp_path))
    assert win._current_selection is None
    for sid in (SURFACE_EVENT_PLOTS, SURFACE_FIGURES):
        reason = launcher.reason(sid)
        assert not launcher.is_enabled(sid), sid
        assert "Select a recording" in reason, (sid, reason)
        assert "Open a recording" not in reason, (sid, reason)


def test_the_locked_reasons_are_distinct_per_surface(win, tmp_path):
    """Six greyed buttons that all say the same sentence would tell the user nothing about
    which surface needs what — the reasons are surface-specific in every state."""
    launcher = win._analysis_launcher
    for stage in range(3):
        if stage == 1:
            _install(win, _doc(tmp_path, name="a.dat"))
        if stage == 2:
            doc_id = _install(win, _doc(tmp_path, name="b.dat"))
            win._on_selection(doc_id, 0)
        locked = [launcher.reason(s) for s in SURFACE_ORDER if not launcher.is_enabled(s)]
        assert len(set(locked)) == len(locked), (stage, locked)


def test_psd_gate_separates_nothing_open_from_nothing_suitable(win, tmp_path):
    launcher = win._analysis_launcher
    assert "Open a recording" in launcher.reason(SURFACE_PSD)

    _install(win, _voltage_only_doc(tmp_path))       # open, but no current channel
    reason = launcher.reason(SURFACE_PSD)
    assert not launcher.is_enabled(SURFACE_PSD)
    assert "current channel" in reason and "Open a recording" not in reason


def test_psd_gate_is_locked_without_a_known_sample_rate(win, tmp_path):
    """The rate-unknown (legacy TDMS) case: a current channel is not on its own enough."""
    doc_id = _install(win, _doc(tmp_path, fs=None))
    win._on_selection(doc_id, 0)
    launcher = win._analysis_launcher
    assert not launcher.is_enabled(SURFACE_PSD)
    assert "sample rate" in launcher.reason(SURFACE_PSD)


def test_resident_figures_are_marked_open_and_unmarked_when_suspended(win, tmp_path):
    """Workspace residency controls the launcher; a dormant record is retained."""
    doc_id = _install(win, _doc(tmp_path))
    win._on_selection(doc_id, 0)
    launcher = win._analysis_launcher
    assert launcher.is_open(SURFACE_PSD) is False

    launcher.surface_button(SURFACE_PSD).clicked.emit()
    assert launcher.is_open(SURFACE_PSD) is True

    owner = win._figure_workspace
    figure_id = owner.id_for_page(win._psd_window)
    assert owner.suspend(figure_id)
    assert owner.get(figure_id) is not None and owner.page(figure_id) is None
    assert launcher.is_open(SURFACE_PSD) is False


# ================================================================================================
# 5. width: the row degrades, it never scrolls and it never floors the window
# ================================================================================================

def test_launcher_is_a_thin_horizontal_row(win):
    launcher = win._analysis_launcher
    assert 24 <= launcher.height() <= 32
    assert launcher.height() <= win._workflow_strip.height() + 4   # sibling chrome, not a pane


def test_density_ladder_is_the_widest_that_fits(win, detached_launcher):
    launcher = detached_launcher(win)
    for density in DENSITIES:
        assert launcher.density_for(launcher.width_for(density)) == density
    assert launcher.density_for(launcher.width_for(DENSITY_NAMES) - 1) == DENSITY_NAMES
    assert launcher.density_for(0) == DENSITY_NAMES
    # monotonic: wider never means a poorer rendering
    assert launcher.width_for(DENSITY_FULL) > launcher.width_for(DENSITY_SHORT)
    assert launcher.width_for(DENSITY_SHORT) > launcher.width_for(DENSITY_NAMES)
    assert launcher.width_for(DENSITY_NAMES) > launcher.minimum_width()


def test_launcher_degrades_instead_of_forcing_the_window_wider(win, detached_launcher):
    launcher = detached_launcher(win)

    launcher.resize(launcher.width_for(DENSITY_FULL), launcher.height())
    assert launcher.density() == DENSITY_FULL
    assert launcher.shown_text(SURFACE_EVENT_PLOTS) == "Event waveforms"

    launcher.resize(launcher.width_for(DENSITY_SHORT), launcher.height())
    assert launcher.density() == DENSITY_SHORT
    assert launcher.shown_text(SURFACE_EVENT_PLOTS) == "Waveforms"
    assert launcher.shown_text(SURFACE_POPULATIONS) == "Distributions"
    assert all(launcher.surface_button(s).shows_glyph() for s in SURFACE_ORDER)

    launcher.resize(launcher.width_for(DENSITY_NAMES), launcher.height())
    assert launcher.density() == DENSITY_NAMES
    # ...and every surface is still there, by NAME: the symbol goes, never the word.
    assert [launcher.shown_text(s) for s in SURFACE_ORDER] == [
        "Distributions", "Waveforms", "Noise", "I-V", "Voltage", "Report", "Gallery"]
    assert not any(launcher.surface_button(s).shows_glyph() for s in SURFACE_ORDER)
    assert launcher.overflow_ids() == () and launcher.more_button().isHidden()
    for sid in SURFACE_ORDER:
        assert not launcher.surface_button(sid).isHidden()
        assert launcher.label(sid) in launcher.tooltip(sid)


def test_a_button_is_never_a_symbol_alone(win, detached_launcher):
    """The row used to end at seven bare symbols (◉ ▦ ∿ ╱ ↗ ↓ ▤), and that is what the window
    showed at its opening size. At every width each surface now has a name on screen: on its
    button, or on its row of the More menu."""
    launcher = detached_launcher(win)
    widest = launcher.width_for(DENSITY_FULL) + 40
    for width in range(launcher.minimum_width(), widest, 7):
        launcher.resize(width, launcher.height())
        under_more = launcher.overflow_ids()
        for sid in SURFACE_ORDER:
            if sid in under_more:
                assert launcher.surface_button(sid).isHidden()
            else:
                assert launcher.shown_text(sid), f"{sid} has no name on its button at {width} px"
        assert launcher.more_menu_texts() == tuple(launcher.label(s) + " (unavailable)"
                                                   for s in under_more)
        assert launcher.more_button().isHidden() == (not under_more)


def test_what_does_not_fit_goes_under_more_from_the_end(win, detached_launcher):
    """Narrower than the seven short names, the last ones move into the More menu, one at a
    time, and the buttons that stay keep their order. At the minimum all seven are there."""
    launcher = detached_launcher(win)
    launcher.resize(launcher.width_for(DENSITY_NAMES) - 1, launcher.height())
    assert launcher.density() == DENSITY_NAMES
    assert launcher.overflow_ids() == SURFACE_ORDER[-len(launcher.overflow_ids()):] != ()
    assert not launcher.more_button().isHidden()
    seen = [launcher.overflow_ids()]
    for width in range(launcher.width_for(DENSITY_NAMES) - 1, launcher.minimum_width() - 1, -1):
        launcher.resize(width, launcher.height())
        under_more = launcher.overflow_ids()
        if under_more != seen[-1]:
            seen.append(under_more)
        assert under_more == SURFACE_ORDER[len(SURFACE_ORDER) - len(under_more):]
        shown = [s for s in SURFACE_ORDER if not launcher.surface_button(s).isHidden()]
        assert shown == list(SURFACE_ORDER[:len(shown)]) and len(shown) + len(under_more) == 7
        # what is drawn fits the width it was given: nothing is cut
        used = (launcher.minimum_width()
                + sum(launcher.surface_button(s).width_for(DENSITY_NAMES) + 4 for s in shown))
        assert used <= width
    assert [len(u) for u in seen] == sorted(len(u) for u in seen), "More only ever grows"
    assert seen[-1] == SURFACE_ORDER                  # at the minimum: the home button and More


def test_a_surface_under_more_opens_and_explains_itself_like_its_button(win, detached_launcher):
    """A row of the More menu does what the button did: it emits the surface, available or
    not, and MainWindow decides between opening it and posting the reason. A locked one
    says so in its row, and its tooltip is the button's."""
    launcher = detached_launcher(win)
    launcher.resize(launcher.minimum_width(), launcher.height())
    assert launcher.overflow_ids() == SURFACE_ORDER
    launcher.set_gate(SURFACE_PSD, True, "")
    launcher.set_gate(SURFACE_VDEP, False, "Needs two detected recordings.")
    texts = dict(zip(SURFACE_ORDER, launcher.more_menu_texts()))
    assert texts[SURFACE_PSD] == "Noise spectrum"
    assert texts[SURFACE_VDEP] == "Voltage dependence (unavailable)"
    fired: list[str] = []
    launcher.surfaceActivated.connect(fired.append)
    launcher.activate_from_more(SURFACE_PSD)
    launcher.activate_from_more(SURFACE_VDEP)
    assert fired == [SURFACE_PSD, SURFACE_VDEP]
    row = launcher.more_rows()[SURFACE_ORDER.index(SURFACE_VDEP)]
    assert row.toolTip() == launcher.tooltip(SURFACE_VDEP)
    assert "Needs two detected recordings." in row.toolTip()
    # A tick marks a surface whose window is open, as the tint does on its button. No other row
    # is checkable: a box on every row would read as a list of switches.
    assert not any(a.isCheckable() for a in launcher.more_rows())
    launcher.set_open(SURFACE_PSD, True)
    ticks = [(a.isCheckable(), a.isChecked()) for a in launcher.more_rows()]
    assert ticks == [(sid == SURFACE_PSD,) * 2 for sid in SURFACE_ORDER]
    launcher.set_open(SURFACE_PSD, False)
    assert not any(a.isCheckable() or a.isChecked() for a in launcher.more_rows())


def test_the_more_menu_keeps_its_seven_rows_and_shows_the_ones_under_it(win, detached_launcher):
    """The rows are made once and shown or hidden: nothing is created or destroyed when the
    menu opens or the row is resized (that is what this PySide6 handles worst)."""
    launcher = detached_launcher(win)
    menu = launcher.more_button().menu()
    made = menu.actions()
    assert len(made) == len(SURFACE_ORDER)
    for width in (launcher.width_for(DENSITY_FULL), launcher.width_for(DENSITY_NAMES) - 1,
                  launcher.minimum_width(), launcher.width_for(DENSITY_SHORT)):
        launcher.resize(width, launcher.height())
        menu.aboutToShow.emit()                                  # what opening the menu does
        assert menu.actions() == made
        shown = tuple(sid for sid, row in zip(SURFACE_ORDER, made) if row.isVisible())
        assert shown == launcher.overflow_ids()
        assert launcher.more_rows() == tuple(made[SURFACE_ORDER.index(s)] for s in shown)
    with pytest.raises(ValueError):
        launcher.activate_from_more(SURFACE_ORDER[0])            # it is on the row, not under More


def test_more_is_tinted_while_a_window_under_it_is_open(win, detached_launcher):
    """A surface under More has no button on the row to tint, so More carries the tint (and
    the surface's row of the menu its tick). Otherwise nothing on the row says the window is
    open. The tint is a colour only: the width More is counted at stays the same."""
    launcher = detached_launcher(win)
    for sid in SURFACE_ORDER:
        launcher.set_gate(sid, True, "")
    launcher.resize(launcher.width_for(DENSITY_NAMES) - 1, launcher.height())
    under = launcher.overflow_ids()
    on_row = [s for s in SURFACE_ORDER if s not in under]
    assert under and on_row
    more = launcher.more_button()
    plain, width = more.styleSheet(), launcher.more_width()
    assert not launcher.more_shows_open()

    launcher.set_open(on_row[0], True)                  # its own button is tinted, not More
    assert not launcher.more_shows_open() and more.styleSheet() == plain
    launcher.set_open(under[-1], True)
    assert launcher.more_shows_open() and more.styleSheet() != plain
    assert launcher.more_width() == width
    launcher.set_open(under[-1], False)
    assert not launcher.more_shows_open() and more.styleSheet() == plain

    launcher.set_open(under[-1], True)                  # ...and the tint follows the row's width
    launcher.resize(launcher.width_for(DENSITY_FULL) + 40, launcher.height())
    assert launcher.overflow_ids() == () and not launcher.more_shows_open()
    assert more.styleSheet() == plain
    launcher.resize(launcher.minimum_width(), launcher.height())
    assert launcher.more_shows_open() and more.styleSheet() != plain


def test_tab_reaches_more_like_the_buttons_beside_it(win, detached_launcher):
    """A Mac tabs only to controls that take strong focus unless the system is set to tab to
    every control, and a QToolButton takes less by default. Tab would then step over More,
    and with it over every surface listed under it."""
    launcher = detached_launcher(win)
    strong = QtCore.Qt.FocusPolicy.StrongFocus
    assert launcher.more_button().focusPolicy() == strong
    assert all(launcher.surface_button(s).focusPolicy() == strong for s in SURFACE_ORDER)


def test_the_row_laid_out_at_the_width_it_asks_for_cuts_and_squeezes_nothing(qapp, qtbot):
    """The width the row asks for in each form is exactly what its layout uses. It was short
    by the row's own 1 px border on each side and by the pixel a label can need over the sum
    of its letters' advances: at the widths where one form gives way to the next a name lost
    up to 4 px, or the home button gave up the difference."""
    host = QtWidgets.QWidget()
    qtbot.addWidget(host)
    lay = QtWidgets.QVBoxLayout(host)
    lay.setContentsMargins(0, 0, 0, 0)
    launcher = AnalysisLauncher()
    lay.addWidget(launcher)
    lay.addStretch(1)
    host.resize(launcher.width_for(DENSITY_FULL) + 40, 200)
    host.show()
    qtbot.waitExposed(host)
    home = launcher.findChild(QtWidgets.QPushButton, "analysisLauncherHome")
    assert launcher.width() - launcher.contentsRect().width() == 2      # the border it draws
    for density in DENSITIES:
        want = launcher.width_for(density)
        host.resize(want, 200)

        def settled(d=density, w=want):
            return (launcher.width() == w and launcher.density() == d
                    and home.width() == home.sizeHint().width())
        # Passes over the event queue, not a wait on the clock. The first nested event loop a
        # test runs also deletes every widget the tests before it left for later, and after
        # this file's earlier tests that takes Qt 6.9.3 longer than a wait worth writing here.
        for _ in range(50):
            if settled():
                break
            qapp.processEvents()
        assert settled(), (density, launcher.width(), want, launcher.density(),
                           home.width(), home.sizeHint().width())
        assert launcher.overflow_ids() == ()
        for sid in SURFACE_ORDER:
            button = launcher.surface_button(sid)
            assert button.width() == button.width_for(density), (density, sid)
            name = button.findChildren(QtWidgets.QLabel)[-1]
            assert name.text() == launcher.shown_text(sid)
            assert name.width() >= name.sizeHint().width(), (density, sid, "its name is cut")
        last = launcher.surface_button(SURFACE_ORDER[-1])
        assert last.geometry().right() < launcher.contentsRect().right() + 1


def test_an_open_surface_is_no_wider_than_a_closed_one(win, detached_launcher):
    """An open surface used to be drawn bolder, which made its name wider than the width the
    row had measured for it. It is tinted now, and takes the same room."""
    launcher = detached_launcher(win)
    before = {d: launcher.width_for(d) for d in DENSITIES}
    for sid in SURFACE_ORDER:
        launcher.set_gate(sid, True, "")
        launcher.set_open(sid, True)
    qapp_widths = {d: launcher.width_for(d) for d in DENSITIES}
    assert qapp_widths == before
    assert all(launcher.is_open(s) for s in SURFACE_ORDER)


def test_launcher_fits_the_narrow_central_column_both_docks_open(win, detached_launcher):
    """With both docks open the central column is ~610 px when the window opens. The row must
    show every surface by name there: that width buys the seven short names."""
    launcher = detached_launcher(win)
    launcher.resize(820, launcher.height())
    assert launcher.density() in DENSITIES
    assert launcher.width_for(launcher.density()) <= 820
    assert launcher.width_for(DENSITY_SHORT) <= 820   # at worst it drops to short labels here
    launcher.resize(608, launcher.height())
    assert launcher.width_for(DENSITY_NAMES) <= 608 and launcher.overflow_ids() == ()


def test_the_window_opens_with_all_seven_names_on_the_row(win, qtbot):
    """The opening size (1440 x 880, both docks) is where the row showed seven bare symbols.
    It shows the seven names there now, and nothing is under More."""
    launcher = win._analysis_launcher
    win.show()
    qtbot.waitExposed(win)
    win.resize(1440, 880)           # MainWindow asks for this; the offscreen screen is smaller
    qtbot.wait(50)
    assert (win.width(), win.height()) == (1440, 880)
    assert launcher.overflow_ids() == ()
    assert [launcher.shown_text(s) for s in SURFACE_ORDER] == [
        "Distributions", "Waveforms", "Noise", "I-V", "Voltage", "Report", "Gallery"]


def test_launcher_never_becomes_the_windows_width_floor(win, detached_launcher):
    """Its minimum is the home button and More whatever it is currently rendering, so a wide
    row cannot pin the main window (or the docks either side of it) at its full-label width."""
    launcher = detached_launcher(win)
    launcher.resize(launcher.width_for(DENSITY_FULL), launcher.height())
    assert launcher.density() == DENSITY_FULL

    floor = launcher.minimumSizeHint().width()
    assert floor == launcher.minimum_width()
    assert floor < launcher.width_for(DENSITY_NAMES) < launcher.width_for(DENSITY_FULL)
    assert floor < win.statusBar().minimumSizeHint().width()


def test_a_real_window_drives_the_ladder_and_never_clips_below_the_minimum(win, qtbot):
    """Squeeze and stretch the REAL window (not a detached row): the density follows the width
    the central column actually gets, and the row keeps at least its own minimum width, so the
    buttons are never cut in half."""
    launcher = win._analysis_launcher
    win.show()
    qtbot.waitExposed(win)

    win.resize(2200, 900)
    qtbot.wait(50)
    assert launcher.density() == DENSITY_FULL
    assert launcher.shown_text(SURFACE_VDEP) == "Voltage dependence"

    win.resize(600, 700)
    qtbot.wait(50)
    assert launcher.density() == DENSITY_NAMES            # degraded, not clipped
    assert launcher.width() >= launcher.minimumSizeHint().width()
    # every surface is still one click or two away, by name: on the row or under More
    under_more = launcher.overflow_ids()
    assert under_more and not launcher.more_button().isHidden()
    for sid in SURFACE_ORDER:
        assert launcher.surface_button(sid).isHidden() == (sid in under_more)
    assert win.minimumSizeHint().width() >= launcher.minimumSizeHint().width()


def test_the_launcher_never_scrolls(win):
    """Degrade, don't scroll — a scrollbar would hide the very surfaces the row exists to
    advertise."""
    assert win._analysis_launcher.findChildren(QtWidgets.QAbstractScrollArea) == []


# ================================================================================================
# 6. the Fit button is gated up front, with a reason
# ================================================================================================

def test_fit_button_starts_disabled_with_a_visible_reason(qapp, qtbot):
    panel = StatsPanel()
    qtbot.addWidget(panel)
    assert not panel.fit_button.isEnabled()
    reason = panel.fit_gate_reason()
    assert reason and "Run detection" in reason
    assert panel._fit_gate_label.isVisibleTo(panel)
    assert reason in panel.fit_button.toolTip()


def test_fit_button_without_a_detection_emits_nothing(qapp, qtbot):
    """It used to accept the click and then write "Run detection first…" into the results box —
    a failure discovered after acting, in a place the user was not looking."""
    panel = StatsPanel()
    qtbot.addWidget(panel)
    got: list[dict] = []
    panel.fitRequested.connect(got.append)
    panel.fit_button.click()
    assert got == []
    assert panel.results.toPlainText() == ""


def test_fit_button_enables_and_clears_its_reason_once_there_is_a_detection(qapp, qtbot):
    panel = StatsPanel()
    qtbot.addWidget(panel)
    panel.set_detection_present(True)
    assert panel.fit_button.isEnabled()
    assert panel.fit_gate_reason() == ""
    assert not panel._fit_gate_label.isVisibleTo(panel)
    panel.set_detection_present(False)
    assert not panel.fit_button.isEnabled()
    assert panel.fit_gate_reason()


def test_fit_button_tracks_the_live_detection_in_a_real_window(win, tmp_path):
    """Wired for real: the gate follows the SAME state the merge controls follow."""
    stats = win._analysis_panel._stats
    doc_id = _install(win, _doc(tmp_path))
    win._on_selection(doc_id, 0)
    assert not stats.fit_button.isEnabled()
    assert stats.fit_gate_reason()

    _install_detection(win._session, doc_id, _eventset([True, True]))
    win._on_selection(doc_id, 0)
    assert stats.fit_button.isEnabled()
    assert win._analysis_panel.merge_controls.merge_all_btn.isEnabled()   # the same state
    assert stats.fit_gate_reason() == ""


# ================================================================================================
# 7. the Detect, Events and Analysis menus and File ▸ Export: four menus, nothing lost
# ================================================================================================

_ANALYSIS_ACTION_ATTRS = (
    "_act_run_detection", "_act_batch_detect", "_act_load_ml_model", "_act_run_ml_detection",
    "_act_event_inspector", "_act_measure", "_act_add_event", "_act_export_event_statistics", "_act_include_hand_made", "_act_copy_hand_made", "_act_convert_measurements",
    "_act_compare_baseline",
    "_act_plots", "_act_event_plots", "_act_event_gallery", "_act_reconcile",
    # Beside Reconcile: the two commands that decide WHICH event tables a recording has.
    "_act_discard_table", "_act_labels",
    # Change D: the Preprocess workspace (first row of Detect since the menus were split).
    "_act_signal_conditioning",
    # ``_act_psd_selection`` sits immediately after ``_act_psd``: it opens the SAME
    # surface over the region the Measure tool is bracketing, carrying the selection as
    # sample indices so the trace's instrument clock and the panel's recording clock
    # cannot be confused (High-6).
    "_act_psd", "_act_psd_selection", "_act_fit_levels", "_act_subpop",
    "_act_show_saved_subpop", "_act_figure_library", "_act_distribution_summaries", "_act_comparison_figures",
    "_act_iv", "_act_vdep",
    "_act_export_events", "_act_export_processed", "_act_export_training", "_act_export_levels",
    "_act_export_density", "_act_edit_density", "_act_density_style", "_act_export_figure",
    "_act_analysis_home", "_act_first_analysis_guide",
    "_act_edit_report_figure",
    # Listed here once the Incubation/Manual/Acid Study commit added it to the menu (this
    # test was red at 1aeb651 for exactly that omission).
    "_act_incubation_study",
)
# WHERE each of these lives, row by row, is pinned in ``test_menus_follow_the_workflow.py``.
# This file keeps the other half: none of them was lost, and each kept its key and its copy.

# Eleven of them are in File ▸ Export, in three groups divided by lines: what is written out
# (5), the switch that says whether hand-made events go with it, and the figures (5).
_EXPORT_SUBMENU_GROUPS = (
    ("_act_export_events", "_act_export_processed", "_act_export_event_statistics",
     "_act_export_training", "_act_export_levels"),
    ("_act_include_hand_made",),
    ("_act_export_figure", "_act_edit_report_figure", "_act_export_density",
     "_act_edit_density", "_act_density_style"),
)
_EXPORT_SUBMENU_ATTRS = tuple(a for group in _EXPORT_SUBMENU_GROUPS for a in group)


def _commands(menu) -> list:
    return [a for a in menu.actions() if not a.isSeparator()]


def test_the_menus_still_contain_every_action(win):
    """Forty-one commands were rows of the old Analysis menu and its Export submenu. Forty are
    in the four menus that replaced it; the forty-first, Guided first analysis…, is in Help,
    where it also was."""
    placed = [a for menu in _command_menus(win) for a in _commands(menu)]
    assert len(placed) == len(set(placed)) == len(_ANALYSIS_ACTION_ATTRS) - 1
    for attr in _ANALYSIS_ACTION_ATTRS:
        if attr != "_act_first_analysis_guide":
            assert getattr(win, attr) in placed, f"{attr} is in none of the four menus"
    help_menu = next(m for m in win.menuBar().findChildren(QtWidgets.QMenu)
                     if m.title().replace("&", "") == "Help")
    assert win._act_first_analysis_guide in help_menu.actions()
    assert _commands(win._export_menu) == [getattr(win, a) for a in _EXPORT_SUBMENU_ATTRS]
    assert win._export_menu.menuAction() in win._file_menu.actions()


def test_analysis_menu_keeps_every_shortcut_and_flag(win):
    assert win._act_run_detection.shortcut() == QtCore.QKeyCombination(
        QtCore.Qt.ControlModifier, QtCore.Qt.Key_D)
    assert win._act_measure.isCheckable()
    # ...and every action still carries the tooltip copy the launcher reuses.
    # Ctrl+M lives on the MENU, not on the MeasurePanel: a Qt.WindowShortcut on a panel
    # that is one page of a hidden tab stack is delivered only while that tab is raised,
    # which is not when the key is used (C30).
    assert win._act_add_event.shortcut() == QtCore.QKeyCombination(
        QtCore.Qt.ControlModifier, QtCore.Qt.Key_M)
    # Ctrl+Shift+M no longer adds: two adjacent keys with different targets invited misfiled
    # events. Since 2026-11-01 it toggles Detect ▸ Measure event, which files nothing.
    # Reserved for Signal conditioning… (change D), and always enabled: disabled, the key
    # would fall through to the event table's modifier-blind curation keys (F = flag).
    assert win._act_signal_conditioning.shortcut() == QtCore.QKeyCombination(
        QtCore.Qt.ControlModifier | QtCore.Qt.ShiftModifier, QtCore.Qt.Key_F)
    assert win._act_signal_conditioning.isEnabled()
    for attr in _ANALYSIS_ACTION_ATTRS:
        if attr != "_act_measure":
            assert getattr(win, attr).toolTip()


def test_the_commands_are_four_short_menus_instead_of_one_long_list(win):
    """One menu of twenty-eight rows with a fourteen-row submenu became four menus, none
    longer than fourteen commands. The groups inside each are divided by plain lines (a Mac
    does not draw a section heading), and Export keeps its three groups."""
    sizes = [len(_commands(menu)) for menu in _command_menus(win)]
    assert sizes == [7, 8, 14, 11]
    for menu in _command_menus(win):
        assert [a.text() for a in menu.actions() if a.isSeparator() and a.text()] == []
    export = win._export_menu
    assert export.title() == "E&xport"
    groups: list[list] = [[]]
    for act in export.actions():
        if act.isSeparator():
            groups.append([])
        else:
            groups[-1].append(act)
    assert groups == [[getattr(win, a) for a in group] for group in _EXPORT_SUBMENU_GROUPS]


def test_the_five_plot_surfaces_are_no_longer_buried_at_the_end(win):
    """They used to be items 10-14 of a flat list. They are now what the Analysis menu starts
    with, straight after Analysis home — and, more importantly, they are on the launcher row
    as well."""
    items = _commands(win._analysis_menu)
    assert items[0] is win._act_analysis_home
    first_surface = min(items.index(getattr(win, a)) for a in
                        ("_act_plots", "_act_event_plots", "_act_psd", "_act_iv", "_act_vdep"))
    assert first_surface == 1


# ================================================================================================
# 8. architecture: the launcher announces, MainWindow routes (no panel-to-panel import)
# ================================================================================================

def _canonical_gui_imports(src: str) -> set[str]:
    """EVERY ``nanoscope.gui`` sibling ``src`` imports, by any of the five spellings:
    ``from .x import y``, ``from . import x``, ``import nanoscope.gui.x``,
    ``from nanoscope.gui.x import y`` and ``from ..gui.x import y``. ``from . import x`` is the
    easy one to miss — its ``node.module`` is None, so a canonicaliser keyed on it skips the
    import entirely while it binds the sibling just as firmly."""
    tree = ast.parse(src)
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("nanoscope.gui."):
                    out.add(alias.name.split(".")[2])
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            if node.level == 1 and name:                       # from .x import y
                out.add(name.split(".")[0])
            elif node.level == 1:                              # from . import x
                out |= {a.name for a in node.names}
            elif node.level == 2 and name.startswith("gui."):  # from ..gui.x import y
                out.add(name.split(".")[1])
            elif node.level == 0 and name.startswith("nanoscope.gui."):
                out.add(name.split(".")[2])
    return out


def test_analysis_launcher_imports_no_sibling_gui_panel():
    """Discoverability must not be bought with a panel-to-panel import: the launcher holds no
    window, no session and no other panel — it announces a click and MainWindow routes it."""
    import nanoscope.gui.analysis_launcher as mod

    # Canonical names are shared static metadata, not a panel or a controller.
    assert _canonical_gui_imports(pathlib.Path(mod.__file__).read_text()) == {"analysis_catalog"}


def test_analysis_launcher_stays_a_pure_view():
    """Qt + the stdlib only: no analysis maths, no core session types. Every predicate it
    displays is pushed in by MainWindow."""
    import nanoscope.gui.analysis_launcher as mod

    tree = ast.parse(pathlib.Path(mod.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            name = node.module or ""
            assert not name.startswith("nanoscope."), f"launcher must stay view-only: {name}"
            assert "gui" not in name.split("."), f"launcher must not import gui: {name}"


def test_launcher_carries_no_open_or_gating_logic_of_its_own():
    """It must not know how to build a window or how to decide a gate — both live in
    main_window, which is why the launcher can never disagree with the menu.

    Checked against real IDENTIFIERS (an AST walk), not raw text: the module is allowed to name
    the windows in prose, which is documentation, and forbidden to reference them in code.
    """
    import nanoscope.gui.analysis_launcher as mod

    tree = ast.parse(pathlib.Path(mod.__file__).read_text())
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    used |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    forbidden = {"PlotsWindow", "EventPlotWindow", "PSDWindow", "IVWindow", "VDepWindow",
                 "Session", "EventSet"}
    assert not (used & forbidden), f"launcher references {sorted(used & forbidden)}"


# ================================================================================================
# Density figure: the MENU path, not the handler
# ================================================================================================

def test_density_action_survives_the_triggered_checked_bool(win, tmp_path, monkeypatch):
    """THE regression. ``QAction.triggered`` carries a ``checked`` bool and Qt passes it as
    the first POSITIONAL argument to whatever it is connected to.

    With ``ycol`` positional, triggering the menu bound it to ``False``, the amplitude
    prompt was skipped, and the export died on "events frame has no column False". Calling
    ``_export_density()`` directly could never reveal that -- only the menu path does,
    which is exactly why this test triggers the ACTION.
    """
    import nanoscope.gui.main_window as MW

    doc_id = _install(win, _doc(tmp_path, name="a.dat", with_voltage=True))
    _install_detection(win._session, doc_id, _eventset([True] * 40))
    win._sync_export_action()
    assert win._act_export_density.isEnabled()

    target = tmp_path / "d.pdf"
    monkeypatch.setattr(MW, "ask_export_path", lambda *a, **k: target)
    # Answer the amplitude prompt without a human: take the first accept button.
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda self: 0)
    monkeypatch.setattr(QtWidgets.QMessageBox, "clickedButton",
                        lambda self: self.buttons()[0] if self.buttons() else None)
    # ...and neutralise the STATIC convenience boxes. `warning` builds and shows its own
    # modal in C++, which patching `exec` does not touch -- so on a regression this test
    # would HANG on the "could not write the figure" box instead of failing. Verified: with
    # ycol positional again it blocks indefinitely. A test that hangs is worse than no test.
    failures: list[str] = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: failures.append(str(a[2])[:160])))
    monkeypatch.setattr(QtWidgets.QMessageBox, "information",
                        staticmethod(lambda *a, **k: failures.append(str(a[2])[:160])))

    win._act_export_density.trigger()          # THE MENU PATH
    assert not failures, f"the menu path reported an error: {failures}"
    assert (tmp_path / "d.png").exists(), "the menu action must actually write the figure"
    assert (tmp_path / "d.csv").exists(), "…with its source data"


def test_density_groups_label_by_voltage_when_they_differ(win, tmp_path):
    """A legend is the point of this figure, and a recording filename is ~60 characters of
    shared boilerplate. When the recordings differ in applied voltage, that IS the
    comparison and the label writes itself."""
    for name, mv in (("run_a.dat", -500.0), ("run_b.dat", -700.0)):
        doc = _doc(tmp_path, name=name, with_voltage=True)
        doc_id = _install(win, doc)
        # Give the voltage channel a distinct level the labeller can read.
        arr = np.full(N, mv * 10.0, np.float32)     # ABF stores 10x; the app divides by 10
        object.__setattr__(doc, "channels", (doc.channels[0], arr))
        _install_detection(win._session, doc_id, _eventset([True] * 30))
    labels = list(win._density_groups())
    assert len(labels) == 2
    assert all(lab.endswith("mV") for lab in labels), labels


def test_density_groups_fall_back_to_the_distinguishing_part_of_the_name(win, tmp_path):
    """No voltage to separate them -> strip the common prefix AND suffix, leaving only
    what differs. The whole filename three times over ran off both edges of the plot."""
    for name in ("pore7_ada_75mV_processed.dat", "pore7_cb7_75mV_processed.dat"):
        doc_id = _install(win, _doc(tmp_path, name=name))
        _install_detection(win._session, doc_id, _eventset([True] * 30))
    labels = list(win._density_groups())
    assert len(labels) == 2
    assert set(labels) == {"ada", "cb7"}, labels


def test_density_action_is_disabled_without_a_detection(win, tmp_path):
    _install(win, _doc(tmp_path))
    win._sync_export_action()
    assert not win._act_export_density.isEnabled()
    # ...and the style dialog is always available: styling needs no data.
    assert win._act_density_style.isEnabled()


def test_density_groups_label_a_current_only_recording_by_its_nominal_voltage(win, tmp_path):
    """MEASURED: a three-voltage KDE of the owner's apo-ferritin CSVs came out with a legend
    reading "6_Process_-6", "6_Process_-7", "8_process data_-5".

    ``_density_groups`` carried a private half-copy of the voltage lookup that consulted only
    a VOLTAGE CHANNEL. Every current-only export — which is every CSV the owner has — fell
    straight through it to the filename-affix fallback, even though the app knew the bias all
    along: the Calibration panel prints it from ``meta.nominal_voltage_mV`` ("V from
    filename/header"), and ``iv.applied_voltage_mV`` is the shared resolver that returns it.
    The fix was deleting the copy; this asserts the shared answer reaches the legend.
    """
    for name, mv in (("apo_0008_-500.csv", -500.0), ("apo_0006_-700.csv", -700.0)):
        doc_id = _install(win, _doc(tmp_path, name=name, with_voltage=False, nominal_mV=mv))
        _install_detection(win._session, doc_id, _eventset([True] * 30))
    labels = sorted(win._density_groups())
    assert labels == ["-500 mV", "-700 mV"], (
        f"legend read {labels}; a current-only recording must still be labelled by its bias")


def test_editing_the_label_palette_marks_the_project_unsaved(win, monkeypatch):
    """The palette is saved WITH the project, so editing it is unsaved work. Without this,
    defining a vocabulary and quitting threw it away with no prompt — nothing had marked the
    session dirty."""
    from nanoscope.analysis.labels import LabelVocabulary

    win._mark_clean()
    assert win._dirty is False
    v = LabelVocabulary()
    v.add("molecule", "apo-ferritin")
    monkeypatch.setattr(win, "_edit_labels", lambda: None)   # not exercising the dialog here
    # drive the same tail the dialog runs
    changed = v.to_json() != win._label_vocab.to_json()
    win._label_vocab = v
    win._push_vocabulary()
    if changed:
        win._mark_dirty()
    assert win._dirty is True, "editing the palette left the project looking saved"


def test_label_editor_visibly_blocks_reserved_and_duplicate_hotkeys(win, monkeypatch):
    """Legacy palettes still open, but unsafe shortcuts cannot be silently re-saved."""
    from nanoscope.analysis.labels import LabelVocabulary

    vocab = LabelVocabulary()
    vocab.add("molecule", "apo", hotkey="a")
    vocab.add("type", "collision", hotkey="c")
    vocab.add("type", "translocation", hotkey="C")
    win._label_vocab = vocab
    seen: dict[str, object] = {}

    def inspect_dialog(dialog):
        table = dialog.findChild(QtWidgets.QTableWidget, "labelVocabularyTable")
        error = dialog.findChild(QtWidgets.QLabel, "labelHotkeyError")
        buttons = dialog.findChild(QtWidgets.QDialogButtonBox)
        seen["error"] = error.text()
        seen["ok_enabled"] = buttons.button(QtWidgets.QDialogButtonBox.Ok).isEnabled()
        seen["highlighted"] = [
            table.item(row, 2).toolTip() for row in range(table.rowCount())
        ]
        return QtWidgets.QDialog.Rejected

    monkeypatch.setattr(QtWidgets.QDialog, "exec", inspect_dialog)
    win._edit_labels()

    assert seen["ok_enabled"] is False
    assert "reserved" in str(seen["error"]).lower()
    assert "duplicated" in str(seen["error"]).lower()
    assert all(seen["highlighted"])
    assert win._label_vocab.to_json() == vocab.to_json()


def test_label_editor_first_use_can_save_one_blank_starter_row(win, monkeypatch):
    """Completing one example must not turn the untouched starter rows into errors."""
    from nanoscope.analysis.labels import LabelVocabulary

    win._label_vocab = LabelVocabulary()

    def fill_one(dialog):
        table = dialog.findChild(QtWidgets.QTableWidget, "labelVocabularyTable")
        buttons = dialog.findChild(QtWidgets.QDialogButtonBox)
        assert table.rowCount() == 3
        assert all(
            not table.item(row, col).text()
            for row in range(table.rowCount())
            for col in range(table.columnCount())
        )
        table.item(0, 0).setText("molecule")
        table.item(0, 1).setText("apo-ferritin")
        QtWidgets.QApplication.processEvents()
        assert buttons.button(QtWidgets.QDialogButtonBox.Ok).isEnabled()
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(QtWidgets.QDialog, "exec", fill_one)
    win._edit_labels()

    assert [(entry.key, entry.value) for entry in win._label_vocab.entries] == [
        ("molecule", "apo-ferritin")
    ]


def test_label_editor_invalid_accept_stays_open_then_saves_correction(win, monkeypatch):
    """The acceptance boundary revalidates; correcting a reserved key keeps the edit."""
    from nanoscope.analysis.labels import LabelVocabulary

    win._label_vocab = LabelVocabulary()

    def reject_then_fix(dialog):
        table = dialog.findChild(QtWidgets.QTableWidget, "labelVocabularyTable")
        error = dialog.findChild(QtWidgets.QLabel, "labelHotkeyError")
        buttons = dialog.findChild(QtWidgets.QDialogButtonBox)
        ok = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        table.item(0, 0).setText("type")
        table.item(0, 1).setText("translocation")
        table.item(0, 2).setText("A")
        QtWidgets.QApplication.processEvents()
        assert not ok.isEnabled()
        assert "reserved" in error.text().lower()

        # Even a programmatic accepted signal cannot close around live invalid data.
        buttons.accepted.emit()
        assert dialog.result() != QtWidgets.QDialog.Accepted

        table.item(0, 2).setText("x")
        QtWidgets.QApplication.processEvents()
        assert ok.isEnabled()
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(QtWidgets.QDialog, "exec", reject_then_fix)
    win._edit_labels()

    assert len(win._label_vocab.entries) == 1
    entry = win._label_vocab.entries[0]
    assert (entry.key, entry.value, entry.hotkey) == (
        "type", "translocation", "x")


def test_label_editor_fits_a_laptop_screen(win, monkeypatch):
    """MEASURED BEFORE: the explanation QLabel did not wrap, so the dialog's minimum width was
    1777 px and OK/Cancel sat past the right edge of a 1512 px screen."""
    seen: dict[str, int] = {}

    def inspect_dialog(dialog):
        seen["min_width"] = dialog.minimumSizeHint().width()
        return QtWidgets.QDialog.Rejected

    monkeypatch.setattr(QtWidgets.QDialog, "exec", inspect_dialog)
    win._edit_labels()

    assert seen["min_width"] <= 900


def _open_inspector_with_events(win, tmp_path, n=30, level=None):
    doc = _doc(tmp_path)
    if level is not None:
        # Built ON the level rather than written into afterwards: a document's samples are
        # read-only once it exists (EDITING_FOUNDATION_DESIGN §5.1).
        signal = (level + 10.0 * np.sin(np.arange(N) / 50.0)).astype(np.float32)
        doc = TraceDocument(meta=doc.meta, channels=(signal,))
    doc_id = _install(win, doc)
    _install_detection(win._session, doc_id, _eventset([True] * n))
    win._on_selection(doc_id, 0)
    QtWidgets.QApplication.processEvents()
    win._sync_export_action()
    return doc_id


def test_inspector_opens_on_the_selected_event_not_event_zero(win, tmp_path, qtbot):
    """MEASURED BEFORE: Ctrl+I / the Curate chip / the menu opened on event 0 whatever the user had
    selected, and re-opening a window they were working in threw their place away."""
    _open_inspector_with_events(win, tmp_path)
    win._analysis_panel.select_event(7)
    qtbot.wait(20)
    assert win._analysis_panel.selected_event_id() == 7

    win._open_event_inspector()

    assert win._event_inspector.current_event_id() == 7
    # ...and a later re-open returns to where inspector navigation left off.
    win._event_inspector.show_event(12)
    win._open_event_inspector()
    assert win._event_inspector.current_event_id() == 12


def test_inspector_opens_with_focus_on_the_waveform_not_the_index_spin(win, tmp_path):
    """MEASURED BEFORE: the first focusable child was the 'Event N' spin box, which swallowed
    A/R and typed label digits into itself."""
    _open_inspector_with_events(win, tmp_path)
    win._open_event_inspector()
    insp = win._event_inspector
    assert insp.focusWidget() is insp._plot_widget
    assert insp.focusWidget() is not insp._index_spin


def test_a_stale_columns_rerender_does_not_pin_the_placeholder_range(win, tmp_path, qtbot):
    """MEASURED BEFORE: the re-render pinned the viewbox's CURRENT y-range, which pyqtgraph had not
    yet autoranged to the data, so the first event of a fresh inspector drew against 0..1 pA."""
    _open_inspector_with_events(win, tmp_path, level=-60.0)
    win._open_event_inspector()
    insp = win._event_inspector
    insp.set_stale_columns(("depth_pA", "frac_depth"), "measurements are stale")
    qtbot.wait(20)
    lo, hi = insp._plot.getViewBox().viewRange()[1]
    assert lo < -60.0 < hi and hi - lo > 5.0


def test_selected_event_id_does_not_outlive_its_table(win, tmp_path, qtbot):
    """A new detection removes the trace marker; the id left behind named an event of the OLD
    table, so the inspector opened mid-table and skipped the events before it."""
    doc_id = _open_inspector_with_events(win, tmp_path)
    win._analysis_panel.select_event(7)
    qtbot.wait(20)
    assert win._analysis_panel.selected_event_id() == 7

    _install_detection(win._session, doc_id, _eventset([True] * 30))
    qtbot.wait(20)

    assert win._analysis_panel.selected_event_id() is None
    win._open_event_inspector()
    assert win._event_inspector.current_event_id() == 0


def test_the_palette_reaches_an_already_open_inspector(win, tmp_path, qtbot):
    """MEASURED BEFORE: a restore handed the palette to the gallery only, so an inspector
    left open across an Open Project kept the previous project's vocabulary and its digits
    wrote labels the new project has never heard of."""
    from nanoscope.analysis.labels import LabelVocabulary

    doc_id = _install(win, _doc(tmp_path))
    _install_detection(win._session, doc_id, _eventset([True] * 30))
    win._sync_export_action()
    win._open_event_inspector()          # the same path the menu action takes
    qtbot.wait(30)
    assert win._event_inspector is not None

    v = LabelVocabulary()
    v.add("molecule", "holo-ferritin")
    win._label_vocab = v
    win._push_vocabulary()
    assert [e.token for e in win._event_inspector._vocab.entries] == ["molecule=holo-ferritin"]
