"""The "Suggest settings…" window: what was measured on this recording's own noise, and the
button that takes it.

A plain, non-modal dialog over one
:class:`~nanoscope.analysis.detector_tuning.SettingsSuggestion`. Two inputs and a Measure
button; then, in the same window, one sentence with the suggestion and its evidence, the
settings now and suggested, the false events per minute on noise alone, the planted events
found, and the notes. Tables are grids of labels, not plots: every number is text a person can
read and copy, and colour is never the only carrier of a meaning.

It reaches no panel and starts nothing. It ANNOUNCES -- :attr:`SuggestSettingsDialog.measureRequested`
(what the two inputs say) and :attr:`SuggestSettingsDialog.useRequested` (the form keys to write, in
the analysis's own units: seconds for every time) -- and its owner, the Analysis panel, does the rest
and hands the answer back (:meth:`SuggestSettingsDialog.show_result`) or says what became of the run
(:meth:`~SuggestSettingsDialog.show_problem`, :meth:`~SuggestSettingsDialog.say`,
:meth:`~SuggestSettingsDialog.mark_out_of_date`, :meth:`~SuggestSettingsDialog.mark_taken`). Never
``WA_DeleteOnClose``: closing hides it, and MainWindow's teardown sweep closes every window in its tree.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..analysis.detector_tuning import SettingsSuggestion, summary_text
from .time_controls import SecondsSpinBox

__all__ = [
    "SuggestSettingsDialog",
    "false_rate_rows",
    "format_setting",
    "headline_text",
    "meets_target",
    "recall_rows",
    "setting_rows",
    "split_text",
    "values_to_write",
]

#: The window's states, so the owner and the tests name them the same way.
IDLE, MEASURING, RESULT = "idle", "measuring", "result"

#: ``key -> (the form's label for it, the short name a sentence uses, the unit, decimals)``. The
#: label is the Detection tab's own row name; the decimals are what that row's box keeps in the
#: unit shown (the two times are seconds in the analysis and milliseconds on screen), so a value
#: is shown as the form will hold it.
_SETTINGS: dict[str, tuple[str, str, str, int]] = {
    "k_in": ("Start threshold", "Start", "sigma", 2),
    "k_out": ("End threshold", "End", "sigma", 2),
    "cusum_k": ("Drift (k)", "Drift", "sigma", 3),
    "cusum_h": ("Threshold (h)", "Threshold", "sigma·samples", 2),
    "min_dwell_s": ("Min dwell", "Min dwell", "ms", 4),
    "merge_gap_s": ("Merge gap", "Merge gap", "ms", 4),
}
_TIME_KEYS = frozenset({"min_dwell_s", "merge_gap_s"})

#: The grey the app's own notes use (``color:#8b9199;`` in the Detection tab).
_NOTE_STYLE = "color:#8b9199;"

EMPTY_TEXT = ("Press Measure to find the most sensitive settings that keep false events under "
              "the limit above, measured on this recording's own noise. Nothing in the form "
              "changes until you press Use these values.")
MEASURING_BODY = ("Measuring this recording's own noise at a range of settings. It can take a "
                  "minute or more; Cancel is in the status bar.")
OUT_OF_DATE_TEXT = ("Out of date — measure again. The form, the Preprocess chain or the "
                    "recording changed after this was measured.")
TAKEN_TEXT = ("These values are in the form now. Nothing was detected: press Detect to run "
              "them.")
#: Once a Detect has run them, the table on screen was made with the form as it stands.
TAKEN_DETECTED_TEXT = ("These values are in the form and the table on screen was detected "
                       "with them.")
MEASURING_TEXT = "Measuring…"
USE_TIP = ("Writes the suggested values into the Detection form, as if you had typed them. "
           "Nothing is detected: press Detect to run them. Edit ▸ Undo takes them back.")


# ================================================================================================
# the words: pure functions of one suggestion, so the window and its tests read the same text
# ================================================================================================

def _number(key: str, value) -> float:
    """``value`` as a number: the merge gap's ``None`` is the detector's "off", which the
    analysis spells 0.0 in a suggestion."""
    return 0.0 if value is None and key == "merge_gap_s" else float(value)


def format_setting(key: str, value: float) -> str:
    """``value`` with its unit, as the form would show it: ``4.5 sigma``, ``0.2 ms``; a merge
    gap of 0 is ``off``."""
    value = _number(key, value)
    if key == "merge_gap_s" and not value:
        return "off"
    shown = value * (1e3 if key in _TIME_KEYS else 1.0)
    return f"{round(shown, _SETTINGS[key][3]):g} {_SETTINGS[key][2]}"


def _events(n: int) -> str:
    n = int(n)
    return f"{n:,} false event" if n == 1 else f"{n:,} false events"


def _minutes(minutes: float) -> str:
    """Minutes of noise: ``4.0 min``, and seconds below one minute."""
    minutes = float(minutes)
    if minutes < 1.0:
        return f"{minutes * 60:.0f} s"
    return f"{minutes:.1f} min" if minutes < 10 else f"{minutes:.0f} min"


def _rate(value: float) -> str:
    """A rate per minute to two significant figures, halves rounded up: ``0.75``, ``7.8``,
    ``11``; zero is ``0``."""
    value = float(value)
    if value <= 0.0:
        return "0"
    digits = 2 if value < 1.0 else (1 if value < 10.0 else 0)
    scale = 10 ** digits
    return f"{int(value * scale + 0.5) / scale:g}"


def _limit(per_min: float) -> str:
    """``1 false event per minute`` / ``0.5 false events per minute``."""
    return (f"{per_min:g} false event per minute" if float(per_min) == 1.0
            else f"{per_min:g} false events per minute")


def meets_target(s: SettingsSuggestion) -> bool:
    """The suggested settings' measured rate is at or under the limit (the point estimate, as
    the analysis judges it; the 95 % bound is reported beside it and never used to refuse)."""
    return float(s.false_suggested.per_min) <= float(s.target_false_per_min) + 1e-12


def values_to_write(s: SettingsSuggestion, *, shortest_changed: bool = False,
                    shortest_s: float | None = None) -> dict[str, float]:
    """What "Use these values" writes, ``{form key: value}``, times in SECONDS: every key the
    suggestion CHANGED, and "Shortest event to keep" as Min dwell when the user changed it in
    the window (for CUSUM the suggestion carries ``min_dwell_s`` and has changed it itself)."""
    out = {key: _number(key, s.suggested[key]) for key in s.suggested if key in s.changed}
    if shortest_changed and "min_dwell_s" not in s.suggested:
        out["min_dwell_s"] = float(s.shortest_dwell_s if shortest_s is None else shortest_s)
    return out


def _settings_phrase(s: SettingsSuggestion, shortest_changed: bool) -> str:
    """``Start 4.5 sigma, End 1.8 sigma, Merge gap 0.2 ms``: every key the suggestion covers,
    and Min dwell when the user asked for a shortest event it does not cover."""
    values = dict(s.suggested)
    if shortest_changed and "min_dwell_s" not in values:
        values["min_dwell_s"] = s.shortest_dwell_s
    return ", ".join(f"{_SETTINGS[k][1]} {format_setting(k, v)}" for k, v in values.items())


def headline_text(s: SettingsSuggestion, *, shortest_changed: bool = False) -> str:
    """The one sentence on top: what is suggested and the evidence for it, or why nothing is.

    Four cases, each plain about what it did: a suggestion that meets the limit; the settings
    already in the form meeting it with nothing more sensitive that does (nothing changed);
    a limit nobody reached (the strictest setting tried is suggested); and settings already as
    strict as anything tried that still miss it (nothing changed)."""
    noise = f"Measured on {_minutes(s.false_suggested.noise_minutes)} of this recording's own noise"
    suggested = (f"{_events(s.false_suggested.n_false)} (under "
                 f"{_rate(s.false_suggested.upper95_per_min)} per minute at 95 %)")
    # The two counts can be on different amounts of noise (a count stops once it is past what
    # decides it), so the settings in the form are quoted as a rate.
    now = f"{_rate(s.false_current.per_min)} per minute"
    limit = _limit(s.target_false_per_min)
    taken = _settings_phrase(s, shortest_changed)
    meets = meets_target(s)
    changed = bool(values_to_write(s, shortest_changed=shortest_changed))
    if meets and changed:
        return (f"Suggested for this recording: {taken}. {noise}: {suggested}, against {now} "
                f"with the settings now in the form.")
    if meets:
        return (f"The settings in the form already meet your limit of {limit}, and nothing "
                f"more sensitive does; nothing was changed. {noise}: {suggested}.")
    if changed:
        return (f"No setting tried reached your limit of {limit} on this recording's own "
                f"noise. The strictest one tried is suggested: {taken}. {noise}: "
                f"{_events(s.false_suggested.n_false)} ({_rate(s.false_suggested.per_min)} per "
                f"minute, under {_rate(s.false_suggested.upper95_per_min)} per minute at "
                f"95 %), against {now} with the settings now in the form.")
    return (f"The settings in the form are already the strictest tried, and they still give "
            f"{_rate(s.false_suggested.per_min)} false events per minute, above your limit of "
            f"{limit}. Nothing was changed. {noise}: {suggested}.")


def setting_rows(s: SettingsSuggestion, *, shortest_changed: bool = False,
                 form_min_dwell_s: float | None = None) -> list[list[str]]:
    """The Setting | Now | Suggested table, a header row first, then one row per key the
    suggestion covers (and Min dwell, when the user asked for a shortest event this detector's
    suggestion does not cover). A row's last column says in words whether it changed."""
    rows = [["Setting", "Now", "Suggested", ""]]
    for key in s.suggested:
        rows.append([_SETTINGS[key][0], format_setting(key, s.current[key]),
                     format_setting(key, s.suggested[key]),
                     "changed" if key in s.changed else "same"])
    if shortest_changed and "min_dwell_s" not in s.suggested:
        now = 0.0 if form_min_dwell_s is None else form_min_dwell_s
        rows.append([_SETTINGS["min_dwell_s"][0], format_setting("min_dwell_s", now),
                     format_setting("min_dwell_s", s.shortest_dwell_s), "changed"])
    return rows


def false_rate_rows(s: SettingsSuggestion) -> list[list[str]]:
    """The false-events table: now and suggested, each with the count, the minutes of noise it
    was counted on, the rate and its 95 % upper bound."""
    rows = [["", "False events", "Noise measured", "Per minute", "Upper bound (95 %)"]]
    for name, rate in (("Now", s.false_current), ("Suggested", s.false_suggested)):
        rows.append([name, f"{int(rate.n_false):,}", _minutes(rate.noise_minutes),
                     _rate(rate.per_min), f"under {_rate(rate.upper95_per_min)}"])
    return rows


def _percent(found: float, planted: float) -> str:
    return "–" if not planted else f"{int(100.0 * float(found) / float(planted) + 0.5)}"


def recall_rows(s: SettingsSuggestion) -> list[list[str]]:
    """The planted-event table: a header row of dwells (ms), then one row per depth -- in
    sigma AND in the channel's units -- each cell ``now → suggested`` in percent. Empty when
    nothing was planted."""
    frames = [f for f in (s.recall_current, s.recall_suggested) if len(f)]
    if not frames:
        return []
    dwells = sorted({float(d) for f in frames for d in f["dwell_s"]})
    sigmas = sorted({float(d) for f in frames for d in f["depth_sigma"]})
    depth_of: dict[float, float] = {}
    for f in frames:
        for sigma, depth in zip(f["depth_sigma"], f["depth"]):
            depth_of.setdefault(float(sigma), float(depth))

    def cell(frame, sigma, dwell) -> str:
        hit = frame[np.isclose(frame["dwell_s"], dwell, rtol=1e-9, atol=0.0)
                    & np.isclose(frame["depth_sigma"], sigma, rtol=1e-9, atol=0.0)]
        return _percent(hit["n_found"].sum(), hit["n_planted"].sum()) if len(hit) else "–"

    rows = [["Depth"] + [f"{d * 1e3:.3g} ms" for d in dwells]]
    for sigma in sigmas:
        label = f"{sigma:g} sigma ({depth_of[sigma]:.3g} {s.units})"
        rows.append([label] + [
            f"{cell(s.recall_current, sigma, d)} → {cell(s.recall_suggested, sigma, d)} %"
            for d in dwells])
    return rows


def recall_caption(s: SettingsSuggestion) -> str:
    per_cell = ""
    for frame in (s.recall_current, s.recall_suggested):
        if len(frame):
            per_cell = f", {int(frame['n_planted'].max())} per cell"
            break
    return ("Share of the planted events found, now → suggested. Rows are depths, columns are "
            "dwell times. The events are rectangular, planted in this recording's own noise in "
            f"the direction its events run{per_cell}.")


def split_text(s: SettingsSuggestion) -> str:
    def part(x) -> str:
        return "none found" if x is None or not np.isfinite(x) else f"{100.0 * float(x):.0f} %"
    return (f"Events of 5 ms or longer split into pieces: now {part(s.split_long_current)}, "
            f"suggested {part(s.split_long_suggested)}.")


# ================================================================================================
# a grid of labels
# ================================================================================================

class _LabelGrid(QtWidgets.QWidget):
    """A small table made of labels: ``rows[0]`` is the header, the first column names the
    row, the rest are values. Labels never wrap, so their widths come from their text and the
    grid cannot be narrower than what it says. Each cell carries an accessible name with its
    row and column, since a screen reader sees labels, not a table."""

    def __init__(self, rows: list[list[str]], *, bold_cells: frozenset = frozenset(),
                 text_columns: frozenset = frozenset(), parent=None) -> None:
        super().__init__(parent)
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(3)
        bold = QtGui.QFont(self.font())
        bold.setBold(True)
        self.cells: list[list[QtWidgets.QLabel]] = []
        for r, row in enumerate(rows):
            line = []
            for c, text in enumerate(row):
                label = QtWidgets.QLabel(text)
                label.setTextFormat(QtCore.Qt.PlainText)
                label.setWordWrap(False)
                label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
                left = c == 0 or c in text_columns
                label.setAlignment((QtCore.Qt.AlignLeft if left else QtCore.Qt.AlignRight)
                                   | QtCore.Qt.AlignVCenter)
                if r == 0 or (r, c) in bold_cells:
                    label.setFont(bold)
                if r and c and text:
                    label.setAccessibleName(f"{row[0]}, {rows[0][c] or 'value'}: {text}")
                # Header on grid row 0, a rule on row 1, the data rows below it.
                grid.addWidget(label, r if r == 0 else r + 1, c)
                line.append(label)
            self.cells.append(line)
            if r == 0:
                rule = QtWidgets.QFrame()
                rule.setFrameShape(QtWidgets.QFrame.HLine)
                rule.setFrameShadow(QtWidgets.QFrame.Plain)
                grid.addWidget(rule, 1, 0, 1, max(1, len(row)))

    def rows(self) -> list[list[str]]:
        """The text of every cell, header first, as the user reads it."""
        return [[label.text() for label in line] for line in self.cells]


# ================================================================================================
# the dialog
# ================================================================================================

class SuggestSettingsDialog(QtWidgets.QDialog):
    """Inputs, a result and the buttons that act on it. See the module docstring.

    Emits:
        measureRequested(float, float, bool): "False events allowed" (per minute), "Shortest
            event to keep" (seconds), and whether the user changed that second input from what
            the form's Min dwell said. The owner starts the job, or refuses and says so
            (:meth:`say`).
        useRequested(dict): ``{form key: value}`` -- the keys to write into the Detection form,
            times in seconds. The owner writes them and calls :meth:`mark_taken`.
    """

    measureRequested = QtCore.Signal(float, float, bool)
    useRequested = QtCore.Signal(dict)

    DEFAULT_SIZE = (820, 680)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("suggestSettingsDialog")
        self.setWindowTitle("Suggest settings")
        self.setModal(False)
        self.setWindowModality(QtCore.Qt.WindowModality.NonModal)
        self._state = IDLE
        self._suggestion: SettingsSuggestion | None = None
        self._out_of_date = False
        self._taken = False
        #: Whether the table on screen was made with the form as it stands (the owner's
        #: verdict, `set_detected`): what a window whose values were taken says.
        self._detected = False
        #: A sentence the owner asked the window to say (a refusal, a stop, a failure), until
        #: the next measurement or result replaces it.
        self._say = ""
        #: What the shown result was measured for: the two inputs, and whether the second was
        #: the user's own; the form's Min dwell at that moment.
        self._asked: tuple[float, float] | None = None
        self._shortest_changed_at_measure = False
        self._min_dwell_at_measure: float | None = None
        self._form_min_dwell_s: float | None = None
        self._shortest_edited = False
        self._programmatic = False
        #: ``(detector name, recording line)`` the owner last gave; shown while idle.
        self._context: tuple[str, str] = ("", "")

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        self.for_label = QtWidgets.QLabel("")
        self.for_label.setTextFormat(QtCore.Qt.PlainText)
        self.for_label.setWordWrap(True)
        self.for_label.setStyleSheet(_NOTE_STYLE)
        root.addWidget(self.for_label)

        self.false_events_spin = QtWidgets.QDoubleSpinBox()
        self.false_events_spin.setDecimals(2)
        self.false_events_spin.setRange(0.01, 600.0)
        self.false_events_spin.setSingleStep(0.1)
        self.false_events_spin.setValue(1.0)
        self.false_events_spin.setSuffix(" per minute")
        self.false_events_spin.setKeyboardTracking(False)
        self.false_events_spin.setAccessibleName("False events allowed, per minute")
        self.false_events_spin.setToolTip(
            "How many false events per minute of this recording's own noise you accept. The "
            "suggestion is the most sensitive setting found that stays at or under it.")
        self.shortest_spin = SecondsSpinBox()
        self.shortest_spin.setDecimals(7)
        self.shortest_spin.setRange(0.0, 1.0)
        self.shortest_spin.setSingleStep(1e-5)
        self.shortest_spin.setValue(2e-5)
        self.shortest_spin.setKeyboardTracking(False)
        self.shortest_spin.setAccessibleName("Shortest event to keep, in milliseconds")
        self.shortest_spin.setToolTip(
            "The shortest event you want kept. The suggested settings are measured with it as "
            "Min dwell, and the planted-event table starts at this dwell (at two samples, if it "
            "is shorter). It becomes the form's Min dwell when you use the values, if it differs "
            "from the form's.")
        self.false_events_label = QtWidgets.QLabel("False events allowed")
        self.false_events_label.setBuddy(self.false_events_spin)
        self.shortest_label = QtWidgets.QLabel("Shortest event to keep")
        self.shortest_label.setBuddy(self.shortest_spin)

        self.measure_button = QtWidgets.QPushButton("Measure")
        self.measure_button.setDefault(True)
        self.measure_button.setToolTip(
            "Measures this recording's own noise at a range of settings and proposes the "
            "most sensitive ones that stay at or under your limit. It can take a minute or "
            "more; Cancel is in the status bar.")
        #: A short line right of Measure: "Measuring…", "Summary copied to the clipboard.".
        self.status_label = QtWidgets.QLabel("")
        self.status_label.setTextFormat(QtCore.Qt.PlainText)

        inputs = QtWidgets.QHBoxLayout()
        inputs.setContentsMargins(0, 0, 0, 0)
        inputs.setSpacing(8)
        inputs.addWidget(self.false_events_label)
        inputs.addWidget(self.false_events_spin)
        inputs.addSpacing(16)
        inputs.addWidget(self.shortest_label)
        inputs.addWidget(self.shortest_spin)
        inputs.addSpacing(16)
        inputs.addWidget(self.measure_button)
        inputs.addWidget(self.status_label, 1)
        root.addLayout(inputs)

        #: The sentences that matter more than the line above: out of date, taken, a refusal,
        #: a stop or failure, inputs that no longer match the result. Hidden when empty.
        self.notice_label = QtWidgets.QLabel("")
        self.notice_label.setObjectName("suggestNotice")
        self.notice_label.setTextFormat(QtCore.Qt.PlainText)
        self.notice_label.setWordWrap(True)
        self.notice_label.setStyleSheet(
            "QLabel#suggestNotice { border: 1px solid #d99a2b; border-radius: 3px; "
            "padding: 5px 8px; }")
        self.notice_label.setVisible(False)
        root.addWidget(self.notice_label)

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.scroll.setObjectName("suggestResult")
        self.scroll.setMinimumHeight(160)
        root.addWidget(self.scroll, 1)
        self._clear_result()

        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(8)
        self.use_button = QtWidgets.QPushButton("Use these values")
        self.use_button.setAutoDefault(False)
        self.copy_button = QtWidgets.QPushButton("Copy summary")
        self.copy_button.setAutoDefault(False)
        self.copy_button.setToolTip("Puts a plain-text summary of this result on the clipboard.")
        self.close_button = QtWidgets.QPushButton("Close")
        self.close_button.setAutoDefault(False)
        buttons.addWidget(self.use_button)
        buttons.addWidget(self.copy_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        root.addLayout(buttons)

        self.resize(*self.DEFAULT_SIZE)
        self.measure_button.clicked.connect(self._on_measure_clicked)
        self.use_button.clicked.connect(self._on_use_clicked)
        self.copy_button.clicked.connect(self._on_copy_clicked)
        self.close_button.clicked.connect(self.close)
        self.shortest_spin.valueChanged.connect(self._on_shortest_changed)
        self.false_events_spin.valueChanged.connect(self._sync)
        self.shortest_spin.valueChanged.connect(self._sync)
        self.setTabOrder(self.false_events_spin, self.shortest_spin)
        self.setTabOrder(self.shortest_spin, self.measure_button)
        self._sync()

    # -- what the owner tells the window --------------------------------------------------------
    def set_context(self, *, detector: str, recording: str, form_min_dwell_s: float | None,
                    fresh: bool = False) -> None:
        """Say what the window is about: the detector's name (the title), the recording and
        channel (the line under it) and the form's Min dwell (what "Shortest event to keep"
        follows until the user types in it). ``fresh`` is a new opening: the result, the
        notices and what was typed in the second input are forgotten.

        The title and the recording line say what a result or a running measurement is ABOUT, so
        they change only while the window shows neither; the next Measure takes the new ones."""
        self._context = (str(detector), str(recording))
        self._form_min_dwell_s = None if form_min_dwell_s is None else float(form_min_dwell_s)
        if fresh:
            self.reset()
            return
        if self._state == IDLE:
            self._apply_context()
        if not self._shortest_edited and self._form_min_dwell_s is not None:
            self._set_shortest(self._form_min_dwell_s)
        self._sync()

    def _apply_context(self) -> None:
        detector, recording = self._context
        self.setWindowTitle(f"Suggest settings — {detector}" if detector else "Suggest settings")
        self.for_label.setText(f"Recording: {recording}" if recording else "")

    def reset(self) -> None:
        """Forget the result and the second input's edit: the window as a new opening shows it.
        The limit on false events stays as it was left."""
        self._state, self._suggestion = IDLE, None
        self._out_of_date = self._taken = False
        self._asked = None
        self._say = ""
        self._shortest_edited = False
        self._apply_context()
        if self._form_min_dwell_s is not None:
            self._set_shortest(self._form_min_dwell_s)
        self.status_label.setText("")
        self._clear_result()
        self._sync()

    def begin_measuring(self) -> None:
        """The job started. The last result is cleared: it was for other inputs."""
        self._state, self._suggestion = MEASURING, None
        self._out_of_date = self._taken = False
        self._asked = None
        self._say = ""
        self._apply_context()
        self.status_label.setText(MEASURING_TEXT)
        self._clear_result(MEASURING_BODY)
        self._sync()

    def say(self, text: str) -> None:
        """A sentence above the result, with nothing else changed: a refusal before anything
        started (a result on show stays on show) or a refusal to write."""
        self._say = str(text)
        self._sync()

    def show_problem(self, text: str) -> None:
        """No result: the measurement was stopped, replaced or failed. ``text`` is a sentence
        that says what happened and that nothing was changed. The window is usable again."""
        self._state, self._suggestion = IDLE, None
        self._out_of_date = self._taken = False
        self._asked = None
        self._say = str(text)
        self.status_label.setText("")
        self._clear_result()
        self._sync()

    def show_result(self, suggestion: SettingsSuggestion, *, asked: tuple[float, float],
                    shortest_changed: bool, form_min_dwell_s: float | None = None) -> None:
        """Show what was measured. ``asked`` is ``(false events allowed per minute, shortest
        event in seconds)`` the measurement ran for, ``shortest_changed`` whether the user had
        changed the second from the form's Min dwell when they pressed Measure, and
        ``form_min_dwell_s`` that Min dwell."""
        self._state, self._suggestion = RESULT, suggestion
        self._out_of_date = self._taken = False
        self._say = ""
        self._asked = (float(asked[0]), float(asked[1]))
        self._shortest_changed_at_measure = bool(shortest_changed)
        self._min_dwell_at_measure = form_min_dwell_s
        self.status_label.setText("")
        self._build_result(suggestion, bool(shortest_changed), form_min_dwell_s)
        self._sync()

    def mark_out_of_date(self) -> None:
        """What was measured is for settings, a Preprocess chain or a recording that are no
        longer there: the result stays on screen, dimmed, under the words, and cannot be
        used."""
        if self._state != RESULT or self._out_of_date:
            return
        self._out_of_date = True
        self._taken = False
        self._sync()

    def mark_taken(self) -> None:
        """The values are in the form: say so, and offer nothing more to take."""
        if self._state != RESULT:
            return
        self._taken, self._out_of_date = True, False
        self._detected = False
        self._say = ""
        self.status_label.setText("")
        self._sync()

    def set_detected(self, detected: bool) -> None:
        """Whether the table on screen was detected with what the form holds (the Detect
        button's own test): once it was, the taken window no longer says to press Detect."""
        if bool(detected) != self._detected:
            self._detected = bool(detected)
            self._sync()

    def mark_current(self) -> None:
        """The form is back to what the result was measured for (an Undo of the values, or an
        edit put back): the result is current again and can be used."""
        if self._state != RESULT or not (self._out_of_date or self._taken):
            return
        self._taken = self._out_of_date = False
        self._sync()

    # -- what the owner and the tests read --------------------------------------------------------
    def state(self) -> str:
        return self._state

    def suggestion(self) -> SettingsSuggestion | None:
        return self._suggestion

    def is_out_of_date(self) -> bool:
        return self._out_of_date

    def is_taken(self) -> bool:
        return self._taken

    def notice(self) -> str:
        """The boxed sentence(s) above the result, or ``""``."""
        return self.notice_label.text()

    def values(self) -> dict[str, float]:
        """What Use these values would write now, ``{form key: seconds or sigma}`` (``{}``
        with no result)."""
        if self._suggestion is None:
            return {}
        return values_to_write(self._suggestion,
                               shortest_changed=self._shortest_changed_at_measure,
                               shortest_s=self._asked[1] if self._asked else None)

    def shortest_changed(self) -> bool:
        """The user changed "Shortest event to keep" from what the form's Min dwell said."""
        return bool(self._shortest_edited and self._form_min_dwell_s is not None
                    and abs(self.shortest_spin.value() - self._form_min_dwell_s) > 1e-9)

    def summary(self) -> str:
        """What Copy summary puts on the clipboard: the analysis's own plain text, under a
        line saying so when the result is out of date."""
        if self._suggestion is None:
            return ""
        text = summary_text(self._suggestion)
        return (OUT_OF_DATE_TEXT + "\n\n" + text) if self._out_of_date else text

    # -- building the result ----------------------------------------------------------------------
    def _clear_result(self, body: str = EMPTY_TEXT) -> None:
        for name in ("headline_label", "setting_table", "false_table", "recall_table",
                     "split_label", "recall_caption_label"):
            setattr(self, name, None)
        self.note_labels: list[QtWidgets.QLabel] = []
        self.empty_label = QtWidgets.QLabel(body)
        self.empty_label.setTextFormat(QtCore.Qt.PlainText)
        self.empty_label.setWordWrap(True)
        self.empty_label.setStyleSheet(_NOTE_STYLE)
        self.empty_label.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        holder = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(holder)
        lay.setContentsMargins(0, 4, 0, 4)
        lay.addWidget(self.empty_label)
        lay.addStretch(1)
        self._set_content(holder)

    def _set_content(self, widget: QtWidgets.QWidget) -> None:
        old = self.scroll.takeWidget()
        self.scroll.setWidget(widget)
        if old is not None:
            old.setParent(None)
            old.deleteLater()

    @staticmethod
    def _title(text: str) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel(text)
        label.setTextFormat(QtCore.Qt.PlainText)
        font = QtGui.QFont(label.font())
        font.setBold(True)
        label.setFont(font)
        return label

    @staticmethod
    def _paragraph(text: str, *, note: bool = False) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel(text)
        label.setTextFormat(QtCore.Qt.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        label.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        if note:
            label.setStyleSheet(_NOTE_STYLE)
        return label

    def _build_result(self, s: SettingsSuggestion, shortest_changed: bool,
                      form_min_dwell_s: float | None) -> None:
        holder = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(holder)
        lay.setContentsMargins(0, 4, 4, 4)
        lay.setSpacing(8)
        self.empty_label = None
        self.headline_label = self._paragraph(headline_text(s, shortest_changed=shortest_changed))
        self.headline_label.setObjectName("suggestHeadline")
        lay.addWidget(self.headline_label)

        rows = setting_rows(s, shortest_changed=shortest_changed,
                            form_min_dwell_s=form_min_dwell_s)
        bold = frozenset((r, 2) for r, row in enumerate(rows) if r and row[3] == "changed")
        lay.addWidget(self._title("Settings"))
        self.setting_table = _LabelGrid(rows, bold_cells=bold, text_columns=frozenset({3}))
        lay.addWidget(self.setting_table, 0, QtCore.Qt.AlignLeft)

        lay.addWidget(self._title("False events per minute (opposite direction)"))
        self.false_table = _LabelGrid(false_rate_rows(s))
        lay.addWidget(self.false_table, 0, QtCore.Qt.AlignLeft)

        lay.addWidget(self._title("Planted events found"))
        recall = recall_rows(s)
        if recall:
            self.recall_caption_label = self._paragraph(recall_caption(s), note=True)
            lay.addWidget(self.recall_caption_label)
            self.recall_table = _LabelGrid(recall)
            lay.addWidget(self.recall_table, 0, QtCore.Qt.AlignLeft)
        else:
            lay.addWidget(self._paragraph("No planted events were tested.", note=True))
        self.split_label = self._paragraph(split_text(s))
        lay.addWidget(self.split_label)

        # The analysis's own notes, as they are. (Min dwell needs none: when the shortest event
        # asked for is not the form's, it is one of the suggested settings and has its row.)
        notes = list(s.notes)
        self.note_labels = []
        if notes:
            lay.addWidget(self._title("Notes"))
        for note in notes:
            label = self._paragraph("•  " + str(note))
            self.note_labels.append(label)
            lay.addWidget(label)

        lay.addWidget(self._paragraph(
            f"Measured in {s.elapsed_s:.0f} s, seed {s.seed}. This result is not saved in "
            f"the project.", note=True))
        lay.addStretch(1)
        self._set_content(holder)

    # -- reactions ----------------------------------------------------------------------------------
    def _set_shortest(self, seconds: float) -> None:
        self._programmatic = True
        try:
            self.shortest_spin.setValue(float(seconds))
        finally:
            self._programmatic = False

    def _on_shortest_changed(self, _value: float) -> None:
        if not self._programmatic:
            self._shortest_edited = True

    def _mismatch(self) -> str:
        """While a result is shown: a sentence when the inputs no longer match what it was
        measured for, since the numbers below answer the earlier question."""
        if self._state != RESULT or self._asked is None:
            return ""
        target, shortest = self._asked
        same = (abs(float(self.false_events_spin.value()) - target) <= 1e-9
                and abs(float(self.shortest_spin.value()) - shortest) <= 1e-12)
        return "" if same else (
            f"The result below was measured for {_limit(target)} and a shortest event of "
            f"{shortest * 1e3:.4g} ms. Measure again to use the new values.")

    def _sync(self, *_args) -> None:
        """Bring every widget in line with the state: what is enabled, the boxed sentence, the
        dimming of a result that is out of date."""
        measuring = self._state == MEASURING
        for widget in (self.measure_button, self.false_events_spin, self.shortest_spin):
            widget.setEnabled(not measuring)
        has = self._state == RESULT and self._suggestion is not None
        usable = has and bool(self.values()) and not self._out_of_date and not self._taken
        self.use_button.setEnabled(usable)
        if usable:
            tip = USE_TIP
        elif not has:
            tip = "Nothing to take yet: press Measure."
        elif self._out_of_date:
            tip = "Out of date: measure again."
        elif self._taken:
            tip = "These values are already in the form."
        else:
            tip = "Nothing to take: the settings in the form are already the best found."
        self.use_button.setToolTip(tip)
        self.copy_button.setEnabled(has)
        parts = [self._say] if self._say else []
        if has and self._out_of_date:
            parts.append(OUT_OF_DATE_TEXT)
        elif has and self._taken:
            parts.append(TAKEN_DETECTED_TEXT if self._detected else TAKEN_TEXT)
        elif self._mismatch():
            parts.append(self._mismatch())
        self.notice_label.setText("\n".join(parts))
        self.notice_label.setVisible(bool(parts))
        content = self.scroll.widget()
        if content is not None:
            stale = has and self._out_of_date
            if stale and content.graphicsEffect() is None:
                effect = QtWidgets.QGraphicsOpacityEffect(content)
                effect.setOpacity(0.45)
                content.setGraphicsEffect(effect)
            elif not stale and content.graphicsEffect() is not None:
                content.setGraphicsEffect(None)

    def _on_measure_clicked(self) -> None:
        if self._state == MEASURING:
            return
        self.measureRequested.emit(float(self.false_events_spin.value()),
                                   float(self.shortest_spin.value()), self.shortest_changed())

    def _on_use_clicked(self) -> None:
        values = self.values()
        if values and not self._out_of_date and not self._taken:
            self.useRequested.emit(values)

    def _on_copy_clicked(self) -> None:
        text = self.summary()
        if text:
            QtWidgets.QApplication.clipboard().setText(text)
            self.status_label.setText("Summary copied to the clipboard.")
