"""The analysis launcher — a thin, always-visible row that says which analysis surfaces exist.

The five plot windows, the figure export and the event gallery were reachable only through
``&Analysis``, a flat ~14-item menu that on macOS lives at the top of the SCREEN, detached from
the window. Nothing in the visible layout said the density map, the ensemble overlay, the noise
spectrum, the I-V fit, the voltage-dependence series or the event gallery existed at all, and
the explanatory copy written for exactly that
purpose was set on ``QAction.setToolTip`` — where a native menu never renders it. This widget is
where that copy finally shows up, on a control the user can actually see.

It is the sibling of :class:`~nanoscope.gui.workflow_rail.WorkflowStrip` and sits directly under
it: the strip says *where you are* in ``Open › Calibrate › Filter › Detect › Curate › Analyze`;
this row expands that last stage into the seven surfaces it actually means. (CURATE keeps its
own chip one row up, which is why the Event INSPECTOR is deliberately NOT duplicated here — the
event GALLERY is, because the chip does not route to it and nothing else in the layout does
either.)

Three rules make it an accessibility fix rather than another place to get stuck:

* **A gated button stays visible.** It is greyed, never hidden and never removed — a dim
  "V-dependence" button still advertises that voltage dependence exists, which is the entire
  point. Discoverability cannot depend on the feature already being usable.
* **A gated button is still clickable, and clicking it explains itself.** Qt never delivers a
  click to a widget that is ``setEnabled(False)``, so a genuinely disabled button could not tell
  the user why it is disabled. The locked state is therefore styling, exactly as it is for a
  locked :class:`WorkflowStrip` chip: the button emits :attr:`surfaceActivated` either way and
  ``main_window`` decides between "trigger the action" and "post the reason to the status bar".
* **The reason is pushed in, never invented here.** ``main_window`` derives ``(enabled, reason)``
  from the ONE predicate that also drives the menu action's ``setEnabled``, so the greyed button,
  its tooltip and the menu can never disagree about reality.

Width: the central column is ~610 px when the window opens with both docks, so like the strip
this row must never be the thing that stops the window getting narrower. It degrades through
three densities — symbol and full name, symbol and short name, short name alone — and a button
is never a symbol alone: a symbol says nothing to someone who has not learnt it (the row used to
end at seven bare symbols, which is what the opening size showed). When even the short names do
not all fit, the last ones move into a *More* menu at the end of the row, so its minimum is the
home button and *More*. It never scrolls and never clips below that minimum.

This widget imports Qt and nothing else — no sibling gui panel (AST-guarded); ``main_window``
is the sole wirer, as it is for every other panel.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets
from .analysis_catalog import ANALYSIS_LABELS

__all__ = [
    "AnalysisLauncher",
    "Surface",
    "SURFACES",
    "SURFACE_ORDER",
    "SURFACE_POPULATIONS",
    "SURFACE_EVENT_PLOTS",
    "SURFACE_PSD",
    "SURFACE_IV",
    "SURFACE_VDEP",
    "SURFACE_FIGURES",
    "SURFACE_GALLERY",
    "DENSITIES",
    "DENSITY_FULL",
    "DENSITY_SHORT",
    "DENSITY_NAMES",
]

# -- surface ids (stable strings; main_window maps each to its EXISTING QAction) -----------------
SURFACE_POPULATIONS = "populations"    # PlotsWindow
SURFACE_EVENT_PLOTS = "event_plots"    # EventPlotWindow (density map / ensemble)
SURFACE_PSD = "psd"                    # PSDWindow
SURFACE_IV = "iv"                      # IVWindow
SURFACE_VDEP = "vdep"                  # VDepWindow
SURFACE_FIGURES = "figures"            # Export figure…
SURFACE_GALLERY = "gallery"            # EventGalleryWindow (the contact sheet)


@dataclass(frozen=True)
class Surface:
    """One launchable analysis surface.

    ``label`` is what the button says when there is room; ``short`` is the name it falls back
    to, and what survives all the way down; ``glyph`` is drawn beside the name while there is
    room for both and is never shown without it.
    The explanatory prose is NOT here — it is copied off the surface's existing QAction by
    :meth:`AnalysisLauncher.set_tooltips`, so there is exactly one copy of it in the app.
    """

    sid: str
    label: str
    short: str
    glyph: str


SURFACES: tuple[Surface, ...] = (
    # "Populations" has no honest abbreviation, so it does not get one — the short density
    # exists to save the width the OTHER six can spare, not to mangle every label.
    Surface(SURFACE_POPULATIONS, ANALYSIS_LABELS["distributions"], "Distributions", "◉"),
    Surface(SURFACE_EVENT_PLOTS, ANALYSIS_LABELS["event_waveforms"], "Waveforms", "▦"),
    Surface(SURFACE_PSD, ANALYSIS_LABELS["noise"], "Noise", "∿"),
    Surface(SURFACE_IV, ANALYSIS_LABELS["iv"], "I-V", "╱"),
    Surface(SURFACE_VDEP, ANALYSIS_LABELS["voltage_series"], "Voltage", "↗"),
    Surface(SURFACE_FIGURES, ANALYSIS_LABELS["report_figures"], "Report", "↓"),
    # The seventh, and the only one that CURATES rather than plots. It is here for the
    # reason the other six are: it had no visible affordance at all — item 13 of the
    # ``&Analysis`` menu, no shortcut, and otherwise reachable only from inside another
    # window. The Event INSPECTOR stays out (the strip's CURATE chip is its always-visible
    # door); the gallery has no chip of its own, which is exactly the gap this row fills.
    Surface(SURFACE_GALLERY, ANALYSIS_LABELS["event_gallery"], "Gallery", "▤"),
)
SURFACE_ORDER: tuple[str, ...] = tuple(s.sid for s in SURFACES)
_BY_ID: dict[str, Surface] = {s.sid: s for s in SURFACES}

# Density levels, widest first — `_relayout` picks the widest one that fits.
DENSITY_FULL = "full"        # "◉ Distributions   ▦ Event waveforms   ∿ Noise spectrum  …"
DENSITY_SHORT = "short"      # "◉ Distributions   ▦ Waveforms   ∿ Noise  …"
DENSITY_NAMES = "names"      # "Distributions   Waveforms   Noise  …   More ▾"   (no symbols)
DENSITIES: tuple[str, ...] = (DENSITY_FULL, DENSITY_SHORT, DENSITY_NAMES)

# Colours consistent with the app's dark instrument theme and with the workflow strip above.
_ACCENT = "#4FC3F7"       # an available surface (and, brighter, an open one)
_TEXT = "#c3c9d1"         # an available surface's label
_DIM = "#6b7178"          # a locked surface — visible, plainly not usable yet
_OPEN_BG = "#1d2a33"      # the same accent-tinted highlight the strip's CURRENT chip uses
_HOVER_BG = "#2b323a"

# Geometry. One short row of chrome, never taller than the strip above it.
_MIN_HEIGHT = 24
_MAX_HEIGHT = 32
_GLYPH_W = 14
_BTN_PAD = 8       # per-side content margin inside a button
_BTN_PAD_NAMES = 6 # the same in the names-only form (the workflow strip's chip padding): the
                   # seven names then fit the opening size with room to spare, not by a pixel
_BTN_GAP = 6       # glyph-to-label gap inside a button
_BTN_SPACING = 4   # gap between buttons
_EDGE_PAD = 6      # per-side content margin of the row itself
_BORDER = 1        # the row's own border, per side: it takes its width from the buttons too

_LOCKED_PREFIX = "Unavailable: "
_MORE_TEXT = "More ▾"
_MORE_LOCKED_SUFFIX = " (unavailable)"


class _SurfaceButton(QtWidgets.QFrame):
    """One flat launcher button: the surface's name, with its glyph while there is room.

    A QFrame rather than a QPushButton for the same reason the workflow strip's chip is one: it
    must keep receiving clicks while it is LOCKED, so it can answer "why not?" instead of
    swallowing the click. Keyboard activation is wired explicitly (Space / Enter) so the row is
    reachable by Tab as well as by mouse.
    """

    clicked = QtCore.Signal()

    def __init__(self, surface: Surface, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("SurfaceButton")
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self._surface = surface
        self._enabled = False
        self._reason = ""
        self._prose = ""
        self._open = False
        self._density = DENSITY_FULL

        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(_BTN_PAD, 0, _BTN_PAD, 0)
        lay.setSpacing(_BTN_GAP)
        self._glyph = QtWidgets.QLabel(surface.glyph)
        self._glyph.setFixedWidth(_GLYPH_W)
        self._glyph.setAlignment(QtCore.Qt.AlignCenter)
        self._text = QtWidgets.QLabel(surface.label)
        lay.addWidget(self._glyph)
        lay.addWidget(self._text)

        self._restyle()
        self._render_text()

    # -- state ------------------------------------------------------------------------------
    def set_gate(self, enabled: bool, reason: str) -> None:
        """Grey/ungrey the button and record why it is locked. Never hides it."""
        self._enabled = bool(enabled)
        self._reason = reason if not self._enabled else ""
        self._restyle()

    def set_prose(self, prose: str) -> None:
        """The surface's explanatory copy, lifted off its existing QAction."""
        self._prose = prose or ""
        self._restyle()

    def set_open(self, is_open: bool) -> None:
        """Tint the button while its window is open (it re-focuses rather than re-opening)."""
        self._open = bool(is_open)
        self._restyle()

    def set_density(self, density: str) -> None:
        self._density = density
        self._render_text()

    # -- rendering --------------------------------------------------------------------------
    def _restyle(self) -> None:
        colour = _ACCENT if (self._enabled and self._open) else (
            _TEXT if self._enabled else _DIM)
        glyph_colour = _ACCENT if self._enabled else _DIM
        # ONE weight, open or not. An open surface used to be drawn bolder, and a bolder name
        # is a few pixels wider than the width this row measured and fitted it to.
        self._glyph.setStyleSheet(f"color:{glyph_colour}; background:transparent;")
        self._text.setStyleSheet(
            f"color:{colour}; background:transparent; font-weight:500;")
        bg = _OPEN_BG if self._open else "transparent"
        self.setStyleSheet(
            f"#SurfaceButton {{ background:{bg}; border:none; border-radius:5px; }}"
            f"#SurfaceButton:hover {{ background:{_HOVER_BG}; }}")
        tip = self.tooltip_text()
        self.setToolTip(tip)
        self.setAccessibleName(self._surface.label)
        self.setAccessibleDescription(tip)

    def tooltip_text(self) -> str:
        """The surface's prose, plus the gate reason when it is locked (both, never one)."""
        parts = [self._surface.label]
        if self._prose:
            parts.append(self._prose)
        if not self._enabled and self._reason:
            parts.append(_LOCKED_PREFIX + self._reason)
        return "\n\n".join(parts)

    def _render_text(self) -> None:
        self._glyph.setVisible(self._density != DENSITY_NAMES)
        pad = self._pad_for(self._density)
        self.layout().setContentsMargins(pad, 0, pad, 0)
        self._text.setText(self.text_for(self._density))

    # -- measurement (so the row can choose a density before it is laid out) -----------------
    def text_for(self, density: str) -> str:
        """The name this button shows at ``density``. Never empty: no density is a bare glyph."""
        return self._surface.label if density == DENSITY_FULL else self._surface.short

    @staticmethod
    def _pad_for(density: str) -> int:
        return _BTN_PAD_NAMES if density == DENSITY_NAMES else _BTN_PAD

    def _text_width(self, text: str) -> int:
        """The width the name's label asks for, measured the way a QLabel measures its own
        text. The sum of the letters' advances can be a pixel less, and a row counted from
        advances cut a name by that pixel, or squeezed the home button, at the exact widths
        where one form gives way to the next."""
        flags = int(QtCore.Qt.AlignLeft | QtCore.Qt.TextExpandTabs)
        return self._text.fontMetrics().boundingRect(0, 0, 2000, 2000, flags, text).width()

    def width_for(self, density: str) -> int:
        """The width this button needs at ``density``, from font metrics — no layout required."""
        w = 2 * self._pad_for(density) + self._text_width(self.text_for(density))
        if density != DENSITY_NAMES:
            w += _GLYPH_W + _BTN_GAP
        return w

    # -- introspection ----------------------------------------------------------------------
    def surface(self) -> Surface:
        return self._surface

    def is_enabled(self) -> bool:
        """Whether the surface is available. NOT ``QWidget.isEnabled`` — see the class docstring:
        the widget stays Qt-enabled while locked so the click can post the reason."""
        return self._enabled

    def reason(self) -> str:
        return self._reason

    def shown_text(self) -> str:
        """What the button is actually rendering right now ("" while it is under More)."""
        return self._text.text() if self._text.isVisible() else ""

    def shows_glyph(self) -> bool:
        """Whether the glyph is drawn beside the name right now."""
        return self._glyph.isVisible()

    # -- activation -------------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if event.button() == QtCore.Qt.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter, QtCore.Qt.Key_Space):
            self.clicked.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class AnalysisLauncher(QtWidgets.QFrame):
    """A thin, always-visible row of flat buttons — one per analysis surface."""

    surfaceActivated = QtCore.Signal(str)   # a button was clicked (surface id), locked or not
    homeRequested = QtCore.Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("AnalysisLauncher")
        self.setStyleSheet(
            "#AnalysisLauncher{background:#22272e; border:1px solid #333941; "
            "border-radius:5px;}")
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.setFixedHeight(
            max(_MIN_HEIGHT, min(_MAX_HEIGHT, self.fontMetrics().height() + 10)))

        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(_EDGE_PAD, 0, _EDGE_PAD, 0)
        root.setSpacing(_BTN_SPACING)

        self._home_btn = QtWidgets.QPushButton(ANALYSIS_LABELS["analysis_home"])
        self._home_btn.setObjectName("analysisLauncherHome")
        self._home_btn.setToolTip("Browse all analyses, figure tools and a guided first analysis. No recording is required.")
        self._home_btn.clicked.connect(self.homeRequested)
        root.addWidget(self._home_btn)

        self._buttons: dict[str, _SurfaceButton] = {}
        for surface in SURFACES:
            btn = _SurfaceButton(surface)
            btn.clicked.connect(lambda s=surface.sid: self.surfaceActivated.emit(s))
            self._buttons[surface.sid] = btn
            root.addWidget(btn)

        # MORE: where the surfaces go that do not fit even as short names. A QToolButton with
        # a popup rather than a row that clips: every surface keeps a name the user can read
        # and click at any width. Its menu holds one row per surface, made ONCE here and shown
        # or hidden when the menu opens (:meth:`_fill_more_menu`): actions created and destroyed
        # on every open are what this PySide6 handles worst (the Window menu is built once for
        # the same reason).
        self._more_btn = QtWidgets.QToolButton()
        self._more_btn.setObjectName("analysisLauncherMore")
        self._more_btn.setText(_MORE_TEXT)
        self._more_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self._more_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        # Tab reaches it as it reaches the buttons beside it: a QToolButton takes Tab focus
        # only where the system tabs to every control, which a Mac does not do by default.
        self._more_btn.setFocusPolicy(QtCore.Qt.StrongFocus)
        self._more_menu = QtWidgets.QMenu(self._more_btn)
        self._more_menu.setToolTipsVisible(True)
        self._more_rows: dict[str, QtGui.QAction] = {}
        for surface in SURFACES:
            row = self._more_menu.addAction(surface.label)
            row.setVisible(False)
            row.triggered.connect(
                lambda _checked=False, s=surface.sid: self.surfaceActivated.emit(s))
            self._more_rows[surface.sid] = row
        self._more_menu.aboutToShow.connect(self._fill_more_menu)
        self._more_btn.setMenu(self._more_menu)
        self._more_btn.setVisible(False)
        root.addWidget(self._more_btn)

        # Trailing stretch keeps the row left-aligned under the workflow strip instead of
        # smeared across a wide window; the buttons keep their natural widths.
        root.addStretch(1)
        self._density = DENSITY_FULL
        self._overflow: tuple[str, ...] = ()
        self._more_tinted: bool | None = None
        self._restyle_more()
        self._apply_density(DENSITY_FULL)

    # -- state pushed in by main_window (the sole wirer) --------------------------------------
    def set_tooltips(self, prose: dict[str, str]) -> None:
        """Adopt each surface's existing explanatory copy, keyed by surface id.

        ``main_window`` passes each surface's ``QAction.toolTip()`` straight through, so the
        prose written for the menu is REUSED rather than rewritten — and it renders here,
        which on a native macOS menu it never did.
        """
        for sid, text in prose.items():
            btn = self._buttons.get(sid)
            if btn is not None:
                btn.set_prose(text)

    def set_gate(self, sid: str, enabled: bool, reason: str = "") -> None:
        """Set one surface's availability and, when locked, the reason a click will post."""
        btn = self._buttons.get(sid)
        if btn is not None:
            btn.set_gate(enabled, reason)

    def set_open(self, sid: str, is_open: bool) -> None:
        """Indicate that this surface's (single, re-focusing) window is currently open."""
        btn = self._buttons.get(sid)
        if btn is not None:
            btn.set_open(is_open)
            self._restyle_more()

    # -- density: degrade instead of forcing the window wider ---------------------------------
    def width_for(self, density: str) -> int:
        """Total width the row needs at ``density``."""
        n = len(self._buttons) + 1
        return (2 * (_BORDER + _EDGE_PAD) + self._home_btn.sizeHint().width()
                + sum(b.width_for(density) for b in self._buttons.values())
                + _BTN_SPACING * max(0, n - 1))

    def density_for(self, width: int) -> str:
        """The widest density that fits ``width`` — names alone is the fallback, with the
        surfaces that do not fit under More (:meth:`overflow_for`)."""
        for density in DENSITIES:
            if self.width_for(density) <= width:
                return density
        return DENSITIES[-1]

    def density(self) -> str:
        """Which of :data:`DENSITIES` is currently rendered."""
        return self._density

    def more_width(self) -> int:
        """The width the More button takes when it is shown."""
        self._more_btn.ensurePolished()
        return self._more_btn.sizeHint().width()

    def overflow_for(self, width: int) -> tuple[str, ...]:
        """The surfaces that go under More at ``width``, in display order: none while every
        short name fits, otherwise the last ones, as many as it takes for the rest and the
        More button to fit."""
        if self.width_for(DENSITY_NAMES) <= width:
            return ()
        used = (2 * (_BORDER + _EDGE_PAD) + self._home_btn.sizeHint().width() + _BTN_SPACING
                + self.more_width())
        kept = 0
        for sid in SURFACE_ORDER:
            used += _BTN_SPACING + self._buttons[sid].width_for(DENSITY_NAMES)
            if used > width:
                break
            kept += 1
        return SURFACE_ORDER[kept:]

    def overflow_ids(self) -> tuple[str, ...]:
        """The surfaces that are under More right now (empty while every button is shown)."""
        return self._overflow

    def _apply_density(self, density: str, overflow: tuple[str, ...] = ()) -> None:
        self._density = density
        self._overflow = tuple(overflow)
        for sid, btn in self._buttons.items():
            btn.set_density(density)
            btn.setVisible(sid not in self._overflow)
        self._more_btn.setVisible(bool(self._overflow))
        self._restyle_more()
        hidden = ", ".join(_BY_ID[sid].label for sid in self._overflow)
        self._more_btn.setToolTip(f"More analyses: {hidden}." if hidden else "")
        self._more_btn.setAccessibleName("More analyses")

    def more_shows_open(self) -> bool:
        """Whether More is tinted: a surface under it has its window open."""
        return any(self._buttons[sid]._open for sid in self._overflow)

    def _restyle_more(self) -> None:
        """Tint More while a surface under it has its window open, as that surface's own
        button is tinted on the row: otherwise nothing on the row would say so. One weight
        either way, so the tint never changes the width the row measured."""
        tinted = self.more_shows_open()
        if tinted == self._more_tinted:
            return                      # asked on every gate sync: restyle only on a change
        self._more_tinted = tinted
        colour, bg = (_ACCENT, _OPEN_BG) if tinted else (_TEXT, "transparent")
        self._more_btn.setStyleSheet(
            f"#analysisLauncherMore{{color:{colour}; background:{bg}; border:none; "
            f"border-radius:5px; padding:0 {_BTN_PAD}px; font-weight:500;}}"
            f"#analysisLauncherMore:hover{{background:{_HOVER_BG};}}"
            "#analysisLauncherMore::menu-indicator{image:none; width:0;}")

    def _relayout(self) -> None:
        chosen = self.density_for(self.width())
        overflow = self.overflow_for(self.width()) if chosen == DENSITY_NAMES else ()
        if chosen != self._density or overflow != self._overflow:
            self._apply_density(chosen, overflow)

    def _fill_more_menu(self) -> None:
        """Bring the More menu up to date: a row, by its full name, for each surface that is
        under More right now, and none for the others. A locked surface keeps a row that can
        be clicked — it says "(unavailable)" and the click posts the reason, as a click on its
        greyed button does — so nothing under More is harder to find out about than it was
        on the row."""
        for sid, row in self._more_rows.items():
            btn = self._buttons[sid]
            under = sid in self._overflow
            row.setVisible(under)
            if not under:
                continue
            row.setText(btn.surface().label + ("" if btn.is_enabled() else _MORE_LOCKED_SUFFIX))
            row.setToolTip(btn.tooltip_text())
            # A tick for a surface whose window is open (the tint of its button). Only those
            # rows are checkable: a box on every row would read as a list of switches, and a
            # click here opens a window.
            row.setCheckable(btn._open)
            row.setChecked(btn._open)

    def more_button(self) -> QtWidgets.QToolButton:
        """The More button (hidden while every surface has a button on the row)."""
        return self._more_btn

    def more_rows(self) -> tuple[QtGui.QAction, ...]:
        """The rows the More menu shows right now, top to bottom."""
        self._fill_more_menu()
        return tuple(self._more_rows[sid] for sid in self._overflow)

    def more_menu_texts(self) -> tuple[str, ...]:
        """What the More menu lists right now, top to bottom."""
        return tuple(row.text() for row in self.more_rows())

    def activate_from_more(self, sid: str) -> None:
        """Choose ``sid``'s row of the More menu (what a click on it does)."""
        if sid not in self._overflow:
            raise ValueError(f"{sid!r} is on the row, not under More")
        self._fill_more_menu()
        self._more_rows[sid].trigger()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        self._relayout()

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 (Qt override)
        return QtCore.QSize(self.width_for(DENSITY_FULL), self.height())

    def minimum_width(self) -> int:
        """The narrowest this row gets: the home button and More, every surface under it."""
        return (2 * (_BORDER + _EDGE_PAD) + self._home_btn.sizeHint().width() + _BTN_SPACING
                + self.more_width())

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 (Qt override)
        # The home button and More, NOT whatever is rendered right now — otherwise a wide row
        # would floor the whole main window at its full-label width and the user could not
        # make the window (or the docks either side of it) narrower.
        return QtCore.QSize(self.minimum_width(), self.height())

    # -- introspection (main_window + tests read through these; nothing reaches inside) -------
    def surface_ids(self) -> tuple[str, ...]:
        """Every surface this row launches, in display order."""
        return SURFACE_ORDER

    def label(self, sid: str) -> str:
        """``sid``'s full name, whether or not the current density is rendering it."""
        return _BY_ID[sid].label

    def shown_text(self, sid: str) -> str:
        """What ``sid``'s button renders at the current density ("" while it is under More)."""
        return self._buttons[sid].shown_text()

    def is_enabled(self, sid: str) -> bool:
        """Whether ``sid`` is available. A False here means GREYED, never hidden."""
        return self._buttons[sid].is_enabled()

    def reason(self, sid: str) -> str:
        """Why ``sid`` is locked ("" when it is available)."""
        return self._buttons[sid].reason()

    def tooltip(self, sid: str) -> str:
        """``sid``'s rendered tooltip — its name, its prose and (when locked) its reason."""
        return self._buttons[sid].toolTip()

    def is_open(self, sid: str) -> bool:
        """Whether ``sid``'s window is currently marked open."""
        return self._buttons[sid]._open

    def surface_button(self, sid: str) -> _SurfaceButton:
        """The button widget for ``sid`` (exposed so a click can be simulated in tests)."""
        return self._buttons[sid]
