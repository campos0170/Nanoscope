"""Pure, Qt-free derivation of the two ease-of-use affordances' state from a Session.

Two GUI features read everything they draw from here, so their logic is testable
without a QApplication and can never drift apart:

* the **calibration chip** (status bar) — is the ACTIVE recording's current-channel
  conversion at its default, user-set, damaged, or unavailable. Neither an identity
  gain nor a non-default gain establishes physical calibration;
* the **workflow strip** (above the signal viewer) — a stepper over the fixed pipeline
  ``Open → Calibrate → Preprocess → Detect → Curate → Analyze`` telling the user where they
  are and what is unlocked next.

Design rules honoured here (see ``gui/main_window.py`` for the wiring contract):

* This module imports ONLY core/analysis value types — never a GUI panel, never Qt at
  runtime. ``Session`` is referenced for typing only (guarded by ``TYPE_CHECKING``), so
  importing this module does not pull in PySide6.
* The legacy "calibrated" state ID REUSES the model's user-set-vs-default notion — the
  test ``core.calibration.save_sidecar`` uses to decide whether a channel's conversion
  differs from the default it opened with (``Session.opened_default``). The chip and the
  sidecar can therefore never disagree about whether settings changed. It is not a
  scientific verification flag.
* Detection is read through the ``ResultStore`` (``session.results``), the same access the
  analysis panel uses — this never reimplements detection or touches the frozen 20-column
  EventSet schema.
* "Current channel" is ``Session.effective_kind`` — the user's Calibration-panel override
  when there is one, the header otherwise — resolved through
  ``Session.resolve_current_channel``, the SAME resolver the panes rank by and Batch detect
  targets. This module used to read ``ChannelInfo.kind`` (the header) directly, and the
  consequence was measured on a 2 s CSV of the owner's own -700 mV recording with neutral
  column headers: after "Treat this channel as: current" + pA + gain 2.5 was applied and
  Batch detect had stored 15 events on that channel, the chip read "No current channel"
  and the strip locked CALIBRATE / FILTER / DETECT with "No current channel on this
  recording" — a flatly false statement about a channel the app had just calibrated, drawn
  with a pA axis and detected on. The user reads that as "this recording cannot be
  analysed" and stops.
* A gain that RUINED the channel is not "calibrated". ``Session.calibration_issues`` is
  the authority on what a calibration did to the samples; a channel it reports non-finite
  is rendered DAMAGED (amber, the issue as the tooltip) and CALIBRATE is not done, so the
  chip can never certify as physical a channel the File info panel is reporting as ruined.
* When the user's own "Treat this channel as" override is WHY a recording has no current
  channel, the locked sentence names it -- and it is ONE sentence, built once
  (``_no_current_reason``), carried to the three locked stage reasons AND to
  ``CalibrationStatus.issue`` for the chip. It was measured reaching three of the four:
  the strip named IN15's override while the chip beside it said the recording had no
  live current channel; and on an undeclared recording it reached none, because the note
  only listed channels the FILE had declared current.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from ..analysis.events import EventSet, REVIEW_COL, REVIEW_DONE, REVIEW_NONE, review_of
from ..core.sources import DETECTION_MODULE_IDS, detector_name
from ..core.types import ChannelKind

if TYPE_CHECKING:  # typing only — keeps this module free of a runtime Qt import
    from ..core.analysis import AnalysisResult
    from ..core.session import Session

__all__ = [
    "CalibrationState",
    "CalibrationStatus",
    "Stage",
    "StageStatus",
    "PipelineStatus",
    "PIPELINE_ORDER",
    "NoTableShown",
    "compute_status",
]

# ================================================================================================
# Calibration status — the chip's whole model
# ================================================================================================

class CalibrationState(Enum):
    """State of the ACTIVE recording's current-channel gain."""

    NO_CHANNEL = "no_channel"    # no live current channel to calibrate
    UNCALIBRATED = "uncalibrated"  # default settings; physical calibration is unverified
    CALIBRATED = "calibrated"    # compatibility ID: non-default settings, not physical verification
    DAMAGED = "damaged"          # a gain is set but it made the channel non-finite — NOT physical
    # ^^ Measured on IN15 of the owner's 15 s -1000 mV ABF: gain 1e38 previewed finite
    # float64 numbers, Apply committed it, ``apply()`` (float32) turned every one of
    # 749,651 samples into -inf, and the chip read "✓ Gain set: ×1e+38 → pA" with the
    # tooltip "so reported magnitudes are physical" while the File info panel, one dock
    # over, said "every one of 749,651 samples is non-finite". The green tick is the one
    # claim a user relies on to stop checking; it may not be made over a ruined channel.


@dataclass(frozen=True)
class CalibrationStatus:
    """What the calibration chip renders.

    ``detail`` is a short "gain → units" summary populated for the CALIBRATED and DAMAGED
    cases; ``channel`` is the resolved current-channel index (``None`` when there is none);
    ``issue`` is the SPECIFIC sentence the chip must show in place of its generic tooltip,
    empty whenever the generic one is exact: ``Session.calibration_issues``' own sentence
    for DAMAGED, and for NO_CHANNEL the strip's own CALIBRATE reason when the user's
    "Treat this channel as" override is why there is no current channel. That second case
    was measured missing: after IN15 (header current) was re-declared a voltage, the strip's
    CALIBRATE tooltip read "(IN15 is declared current by the file but your Calibration-panel
    override treats it as voltage)" while the chip one glance away still said "This
    recording has no live current channel to calibrate." -- the reason was derived once and
    reached three of its four consumers. Carrying it here is what lets the chip and the
    strip read alike, the way the DAMAGED chip and the File info panel already do.
    """

    state: CalibrationState
    label: str
    detail: str = ""
    channel: int | None = None
    issue: str = ""

    @property
    def is_uncalibrated(self) -> bool:
        return self.state is CalibrationState.UNCALIBRATED

    @property
    def is_calibrated(self) -> bool:
        return self.state is CalibrationState.CALIBRATED

    @property
    def is_damaged(self) -> bool:
        return self.state is CalibrationState.DAMAGED


# ================================================================================================
# Pipeline stages — the strip's model
# ================================================================================================

class Stage(Enum):
    """The fixed analysis pipeline, in order. Values are stable string ids the strip emits
    on click and ``main_window`` maps to an existing reveal action."""

    OPEN = "open"
    CALIBRATE = "calibrate"
    FILTER = "filter"
    DETECT = "detect"
    CURATE = "curate"
    ANALYZE = "analyze"


PIPELINE_ORDER: tuple[Stage, ...] = (
    Stage.OPEN, Stage.CALIBRATE, Stage.FILTER, Stage.DETECT, Stage.CURATE, Stage.ANALYZE,
)

# The optional FILTER stage never blocks and is never the "current" step: current_stage
# walks Open → Calibrate → Detect → Curate → Analyze.
_CURRENT_WALK: tuple[Stage, ...] = (
    Stage.OPEN, Stage.CALIBRATE, Stage.DETECT, Stage.CURATE, Stage.ANALYZE,
)

_STAGE_LABELS: dict[Stage, str] = {
    Stage.OPEN: "Open",
    Stage.CALIBRATE: "Calibrate",
    Stage.FILTER: "Preprocess",
    Stage.DETECT: "Detect",
    Stage.CURATE: "Curate",
    Stage.ANALYZE: "Analyze",
}


@dataclass(frozen=True)
class StageStatus:
    """One stage of the strip.

    ``done``       — the step's goal is met.
    ``available``  — the step can be acted on now (its precondition is met).
    ``optional``   — informational; never blocks and is never "current" (FILTER only).
    ``current``    — the earliest available, not-done, non-optional step (the "you are here").
    ``reason``     — what the step does, or why it is locked; the tooltip and the status-bar
                     message shown when a locked stage is clicked.
    """

    stage: Stage
    label: str
    done: bool
    available: bool
    reason: str
    optional: bool = False
    current: bool = False


@dataclass(frozen=True)
class PipelineStatus:
    """Everything the strip and chip need for one (recording, channel) target."""

    calibration: CalibrationStatus
    stages: tuple[StageStatus, ...]
    current_stage: Stage | None

    def stage(self, stage: Stage) -> StageStatus:
        """The :class:`StageStatus` for ``stage`` (always present — the pipeline is fixed)."""
        for st in self.stages:
            if st.stage is stage:
                return st
        raise KeyError(stage)  # pragma: no cover - stages always covers PIPELINE_ORDER


# ================================================================================================
# Derivation
# ================================================================================================

def _resolve_current_channel(session: "Session", doc_id: str, channel: int | None) -> int | None:
    """Map the selection to the current channel the pipeline acts on — THROUGH THE SESSION'S
    resolver (``Session.resolve_current_channel``), which is the same policy the analysis
    panel uses and the same kind (``Session.effective_kind``) the panes rank by: keep the
    selection if it is already a live current channel, else the recording's first live
    current channel, else ``None``. Not re-implemented here on purpose: a second copy that
    read the header was how this module came to deny a channel the app had just calibrated."""
    return session.resolve_current_channel(doc_id, channel)


#: Header kinds under which a "Treat this channel as" override to a NON-current kind is why
#: the recording resolves to no current channel: the header said current and the override
#: took it away, or the header said nothing (``UNKNOWN`` / ``RAW_VOLTAGE``) and the override
#: chose something other than current for it. A re-declaration between two declared
#: non-current kinds (voltage <-> conductance) is not why there is no current channel and is
#: deliberately NOT named in that sentence.
_OVERRIDE_TAKES_THE_CURRENT_FROM: frozenset[ChannelKind] = frozenset(
    (ChannelKind.CURRENT, ChannelKind.UNKNOWN, ChannelKind.RAW_VOLTAGE))


def _overridden_away_note(session: "Session", doc_id: str) -> str:
    """Why a recording resolves to no current channel when the user's OWN "Treat this channel
    as" override is the reason -- the clause (no punctuation) the locked reasons and the
    chip's sentence are built from, or ``""`` when no override is involved.

    Named so the locked strip and chip do not read as "this recording cannot be analysed"
    when the real state is "you told the app this is a voltage". It covers BOTH shapes the
    override exists for: a channel the file declared current ("IN15 is declared current by
    the file but your Calibration-panel override treats it as voltage") and a channel the
    file left undeclared ("the file says Untitled is unknown and your Calibration-panel
    override treats it as voltage"). The wave-1 note listed only the first, and the
    consequence was measured on the undeclared 2 s CSV of the owner's -700 mV recording:
    corrected to current, detected on (15 events), then set back to voltage, the Detect gate
    read "this is a voltage channel (your Calibration-panel override; the file says
    unknown)" while the rail read "No current channel on this recording to detect on." --
    the user's own override, the only reason the channel the app had detected on a minute
    ago was gone, named nowhere on the two guided surfaces.

    "Override" is read as the session's effective kind differing from the header -- the same
    resolver every surface uses, and the same test the analysis panel's gate applies before
    it says "your Calibration-panel override"."""
    meta = session.document(doc_id).meta
    parts: list[str] = []
    for info in meta.channels:
        if info.is_dead or info.kind not in _OVERRIDE_TAKES_THE_CURRENT_FROM:
            continue
        treated = session.effective_kind(doc_id, info.index)
        if treated is info.kind or treated is ChannelKind.CURRENT:
            continue
        name = info.name or f"channel {info.index}"
        if info.kind is ChannelKind.CURRENT:
            parts.append(f"{name} is declared current by the file but your "
                         f"Calibration-panel override treats it as {treated.value}")
        else:
            parts.append(f"the file says {name} is {info.kind.value} and your "
                         f"Calibration-panel override treats it as {treated.value}")
    return ", ".join(parts)


#: THE ONE CONTROL that resolves "no current channel", named in the locked sentence itself.
#: Worded exactly as ``MeasurePanel._non_current_export_refusal`` names it, because they are the
#: same instruction about the same combo and a user who met both should not have to work out
#: that they are.
DECLARE_THE_CURRENT = ('Set “Treat this channel as: current” on the Calibration tab to say '
                       'which channel it is.')


#: The locked sentence for "no recording to speak of" (nothing open, or nothing selected): the
#: stages and the chip say it instead of one about "this recording".
_OPEN_A_RECORDING = "Open and select a recording first."


def _can_declare_a_current(session: "Session", doc_id: str | None) -> bool:
    """Whether :data:`DECLARE_THE_CURRENT` is advice this recording can act on.

    False with no recording open (there is nothing to declare anything about) and false when
    every channel is flagged dead at load -- ``Session.is_live_current`` requires a LIVE
    channel, so on an all-dead recording the override changes the kind and unlocks nothing,
    and sending the user to a combo that cannot help is worse than the bare statement.
    """
    if doc_id is None or not session.has_document(doc_id):
        return False
    return any(not info.is_dead for info in session.document(doc_id).meta.channels)


def _no_current_reason(verb: str, note: str, fix: bool = False) -> str:
    """THE locked sentence -- "No current channel on this recording to <verb>." -- with the
    override clause in parentheses when there is one, and the REMEDY when there is one.

    One builder for the three locked stage reasons and the chip's sentence, so the four can
    never disagree about why -- or, now, about what to do.

    WHY THE REMEDY IS HERE. The sentence named the problem and never the control that solves
    it, on the four surfaces a stuck user reads first. [MEASURED] on the owner's own Yokogawa
    CSV (2026-12-16): the file declares both of its channels in volts and neither as a
    current -- which is the truth, an amplifier's current output IS volts on the wire -- so
    CALIBRATE, FILTER and DETECT all locked with "No current channel on this recording to
    detect on." and nothing anywhere said that one combo two panels away turns all three back
    on. The same app already does this properly in
    ``MeasurePanel._non_current_export_refusal``, which refuses and then names both ways out;
    this is that courtesy on the surfaces that lock, and in the same words.

    ``fix`` is the caller's answer to "can this recording act on that advice" -- see
    :func:`_can_declare_a_current`. It is not re-derived here: this builder takes strings and
    is called four times, and a session lookup inside it would be the fifth place that has to
    agree about one fact.
    """
    head = (f"No current channel on this recording to {verb} ({note})." if note
            else f"No current channel on this recording to {verb}.")
    return f"{head} {DECLARE_THE_CURRENT}" if fix else head


def _is_user_calibrated(session: "Session", doc_id: str, info) -> bool:
    """The authoritative "gain is user-set, not the default" test — the comparison
    ``core.calibration.save_sidecar`` makes to decide a channel differs from its default: the
    live calibration's (gain, offset) fingerprint OR its target units differ from the default
    the channel OPENED with (``Session.opened_default``). The sidecar also counts a "Treat
    this channel as" override, which says what the channel is, not how it converts, so it is
    left out here. For a current channel the default is identity, so this reports only
    whether conversion settings differ, not whether they are correct.

    The OPENED default, not ``CalibrationSet.default_for(info)`` asked again: without the
    channel's median that answer is gain 0.1 for every voltage-mV channel, so a host-guest
    voltage channel that opened at 1.0 read as "gain settings entered" with nothing entered."""
    cal = session.calibration(doc_id, info.index)
    default = session.opened_default(doc_id, info.index)
    return not (cal.fingerprint() == default.fingerprint()
                and cal.target_units == default.target_units)


def _calibration_detail(session: "Session", doc_id: str, info) -> str:
    """A compact 'gain → units' summary for the CALIBRATED chip, e.g. ``×2500 → nS``."""
    cal = session.calibration(doc_id, info.index)
    units = cal.target_units or info.raw_units
    detail = f"×{cal.gain:g}"
    if cal.offset:
        detail += f" {cal.offset:+g}"
    if units:
        detail += f" → {units}"
    return detail


def _detection_eventset(session: "Session", doc_id: str, channel: int) -> EventSet | None:
    """The stored detection :class:`EventSet` for ``(doc_id, channel)``, or ``None``.

    Reuses the shared detector registry exactly as the analysis panel does (including the
    derived reconciled table), then any other result on this channel whose payload is an
    EventSet, so a future detector still registers as "detected". Fit results (whose payload
    is not an EventSet) are correctly ignored."""
    for mid in DETECTION_MODULE_IDS:
        res = session.results.get(doc_id, channel, mid)
        if res is not None and isinstance(res.payload, EventSet):
            if mid == "detect.manual" and not len(res.payload.df):
                continue        # an empty Manual table is not a detection the rail should claim
            return res.payload
    for res in session.results.for_doc(doc_id):
        if res.channel == channel and isinstance(res.payload, EventSet):
            return res.payload
    return None


@dataclass(frozen=True)
class NoTableShown:
    """``compute_status``'s ``shown`` when the Results panel is on ``(doc_id, channel)`` and has no
    table there: the detector it names, ``module_id``, has none stored. Unlike ``shown=None``, which
    says nothing about the screen."""

    doc_id: str
    channel: int
    module_id: str


def _shown_eventset(shown: "AnalysisResult | None", doc_id: str, channel: int) -> EventSet | None:
    """The table on screen (``shown``), if it is a detection of ``(doc_id, channel)``, else
    ``None``. An empty Manual table counts, with its 0 events: it is the table on screen."""
    if shown is None or shown.doc_id != doc_id or shown.channel != channel:
        return None
    events = shown.payload
    return events if isinstance(events, EventSet) else None


def _table_to_choose(session: "Session", doc_id: str, channel: int) -> str:
    """The detector name of the table the Table selector can show for a detector that has none, or
    ``""``: the first stored one, an empty Manual table aside."""
    for mid in DETECTION_MODULE_IDS:
        res = session.results.get(doc_id, channel, mid)
        if (res is not None and isinstance(res.payload, EventSet)
                and (mid != "detect.manual" or len(res.payload.df))):
            return detector_name(mid)
    return ""


def _accepted_count(events: EventSet) -> int:
    """Candidates included by the existing analysis mask, not a human-review count."""
    return int(events.df["accepted"].sum())


def _review_progress(events: EventSet) -> tuple[int, int, int, int]:
    """Read the canonical ledger without creating columns or inferring attention.

    Return explicit reviewed, explicit unreviewed, unknown and unresolved-conflict
    counts. A detector's accepted mask is deliberately not evidence of a review.
    Even a legacy human rejection does not prove that every other row was checked.
    """
    df = events.df
    values = df[REVIEW_COL].to_numpy(dtype=object) if REVIEW_COL in df else [None] * len(df)
    tokens = [review_of({REVIEW_COL: value}) for value in values]
    reviewed = tokens.count(REVIEW_DONE)
    unreviewed = tokens.count(REVIEW_NONE)
    unknown = len(df) - reviewed - unreviewed
    conflict_col = "consensus_curation_conflict"
    conflicts = (int(df[conflict_col].astype("string").fillna("").str.strip().ne("").sum())
                 if conflict_col in df else 0)
    return reviewed, unreviewed, unknown, conflicts


def compute_status(session: "Session", doc_id: str | None, channel: int | None, *,
                   shown: "AnalysisResult | NoTableShown | None" = None) -> PipelineStatus:
    """Derive the full :class:`PipelineStatus` for the ACTIVE target ``(doc_id, channel)``.

    Robust to every degenerate input: ``doc_id`` ``None`` or not open, a recording with no
    current channel, a dead current channel, a user-set gain that overflowed the channel
    (DAMAGED: CALIBRATE available and not done, its reason the session's own damage
    sentence, so the "you are here" lands on the remedy). OPEN is derived from the number of open
    recordings (not from the target), so the strip reports "a recording is open" even before a
    selection lands; every later stage is about the target recording's current channel.

    ``shown`` is the result whose table the Results panel has on screen, or a
    :class:`NoTableShown` when the panel is on this channel and has none; ``None`` says nothing
    about the screen. A detection table of that channel is what Detect and Curate count -- it is
    the table their chips open. With no table on screen Detect is not done and Curate is locked,
    saying which table is missing and how to get one. Otherwise (nothing said, or the screen is
    on another recording or channel) they count the channel's first stored table.

    ``current_stage`` is the earliest AVAILABLE, not-done stage in
    ``Open → Calibrate → Detect → Curate → Analyze`` (the optional FILTER is skipped). It is
    OPEN on an empty session, advances as the user progresses, and reaches ANALYZE
    after recorded review of the whole nonempty detection table. ANALYZE is always
    an available metadata-only home entry; individual analyses retain their own gates.
    """
    has_doc = doc_id is not None and session.has_document(doc_id)
    any_open = len(session.documents()) >= 1

    # -- resolve the current channel + calibration --------------------------------------------
    cur_ch: int | None = None
    cur_info = None
    no_current_note = ""
    # Derived ONCE, beside the note, and handed to every locked sentence: four surfaces
    # quoting one answer, which is this module's whole rule.
    can_declare = _can_declare_a_current(session, doc_id)
    if has_doc:
        meta = session.document(doc_id).meta
        cur_ch = _resolve_current_channel(session, doc_id, channel)
        if cur_ch is not None:
            cur_info = meta.channels[cur_ch]
        else:
            no_current_note = _overridden_away_note(session, doc_id)

    if cur_info is None:
        calibration = CalibrationStatus(
            state=CalibrationState.NO_CHANNEL,
            label="No current channel",
            channel=None,
            # The chip's sentence is the strip's CALIBRATE reason, verbatim, when the user's
            # own override is why; empty when the chip's generic tooltip is exact. It is
            # ALSO spelled out when this recording cannot act on the remedy, because the
            # generic tooltip in `status_chip` carries that remedy unconditionally and a
            # static map cannot know that every channel here is dead. Without this the chip
            # would send a user to a combo the strip has just, correctly, not mentioned.
            # With NOTHING open (or selected) the generic tooltip is not exact either: it
            # speaks of "this recording" and its channels, so the chip says what the stages do.
            issue=(_OPEN_A_RECORDING if not has_doc else
                   _no_current_reason("calibrate", no_current_note, can_declare)
                   if no_current_note or not can_declare else ""),
        )
    elif _is_user_calibrated(session, doc_id, cur_info):
        # A user-set gain that RUINED the channel is reported as damage, never as
        # "calibrated": Session.calibration_issues is the one authority on what apply()
        # did to the samples (memoised per calibration; reads only the cached raw extremes
        # in the normal case), and the File info panel already prints its sentence. The
        # chip and the strip must agree with that panel, not contradict it in green.
        issues = session.calibration_issues(doc_id, cur_ch)
        if issues:
            calibration = CalibrationStatus(
                state=CalibrationState.DAMAGED,
                label="Calibration ruined the channel",
                detail=_calibration_detail(session, doc_id, cur_info),
                channel=cur_ch,
                issue=" ".join(issues),
            )
        else:
            calibration = CalibrationStatus(
                state=CalibrationState.CALIBRATED,
                label="Gain settings entered",
                detail=_calibration_detail(session, doc_id, cur_info),
                channel=cur_ch,
                issue=("Non-default gain, offset or units have been entered. This does not verify "
                       "the amplifier conversion, physical units or open-pore reference. "
                       "Check these against the acquisition settings before interpreting magnitudes."),
            )
    else:
        calibration = CalibrationStatus(
            state=CalibrationState.UNCALIBRATED,
            label="Default gain settings",
            channel=cur_ch,
            issue=("The current channel still uses its default gain settings. Those settings may be "
                   "appropriate for already calibrated input, but NanoScope has not verified them. "
                   "Confirm gain, offset, units and open-pore reference against the acquisition settings."),
        )

    # -- detection + curation state -----------------------------------------------------------
    events = None
    missing = ""       # the detector the Results panel names while it has no table for it here
    no_table = ""      # ...the sentence for that, when another table can be chosen instead
    if has_doc and cur_ch is not None:
        if isinstance(shown, NoTableShown) and (shown.doc_id, shown.channel) == (doc_id, cur_ch):
            missing = detector_name(shown.module_id)
            choose = _table_to_choose(session, doc_id, cur_ch)
            way = "press Run ML detection" if shown.module_id == "detect.keras" else "press Detect"
            if choose:
                no_table = (f"No {missing} table on this channel yet: {way}, or choose the "
                            f"{choose} table in the Table selector.")
        else:
            events = _shown_eventset(shown, doc_id, cur_ch)
            if events is None:
                events = _detection_eventset(session, doc_id, cur_ch)
    has_detection = events is not None
    accepted = _accepted_count(events) if events is not None else 0
    total = len(events.df) if events is not None else 0

    has_current = cur_ch is not None

    # -- assemble the stages ------------------------------------------------------------------
    raw: dict[Stage, StageStatus] = {}

    raw[Stage.OPEN] = StageStatus(
        stage=Stage.OPEN,
        label=_STAGE_LABELS[Stage.OPEN],
        done=any_open,
        available=True,
        reason=("A recording is open." if any_open
                else "Open a recording (.abf, .h5, .tdms, .csv) to begin."),
    )

    if has_current:
        cal_done = calibration.state is CalibrationState.CALIBRATED
        if cal_done:
            cal_reason = ("Gain settings entered; physical calibration is not verified. "
                          "Confirm gain, offset, units and open-pore reference before interpreting magnitudes.")
        elif calibration.state is CalibrationState.DAMAGED:
            # Not done, still available: the strip's "you are here" lands on CALIBRATE
            # with the damage sentence, which is where the remedy is.
            cal_reason = (f"The current-channel gain ({calibration.detail}) ruined the "
                          f"channel, so nothing measured on it is physical: {calibration.issue}")
        else:
            cal_reason = ("Review the current-channel gain, offset and units against acquisition settings. "
                          "Default gain may be correct for calibrated input; physical calibration is not verified.")
        raw[Stage.CALIBRATE] = StageStatus(
            stage=Stage.CALIBRATE, label=_STAGE_LABELS[Stage.CALIBRATE],
            done=cal_done, available=True, reason=cal_reason,
        )
    else:
        reason = (_no_current_reason("calibrate", no_current_note, can_declare)
                  if has_doc else _OPEN_A_RECORDING)
        raw[Stage.CALIBRATE] = StageStatus(
            stage=Stage.CALIBRATE, label=_STAGE_LABELS[Stage.CALIBRATE],
            done=False, available=False, reason=reason)

    raw[Stage.FILTER] = StageStatus(
        stage=Stage.FILTER, label=_STAGE_LABELS[Stage.FILTER],
        done=False, available=has_current, optional=True,
        reason=("Optional: pre-filter the current signal (low-pass, notch, detrend, "
                "baseline) before detection. Opens the Preprocess workspace."
                if has_current else
                _no_current_reason("filter", no_current_note, can_declare) if has_doc
                else _OPEN_A_RECORDING),
    )

    if has_current:
        raw[Stage.DETECT] = StageStatus(
            stage=Stage.DETECT, label=_STAGE_LABELS[Stage.DETECT],
            done=has_detection, available=True,
            reason=(f"Detection result available: {total} candidate row(s), {accepted} accepted by the analysis mask. "
                    "Acceptance is not evidence of human review." if has_detection else
                    no_table or
                    "Detect candidate events on the current channel with Schmitt, CUSUM or a compatible ML model."),
        )
    else:
        reason = (_no_current_reason("detect on", no_current_note, can_declare)
                  if has_doc else _OPEN_A_RECORDING)
        raw[Stage.DETECT] = StageStatus(
            stage=Stage.DETECT, label=_STAGE_LABELS[Stage.DETECT],
            done=False, available=False, reason=reason)

    if has_detection and total:
        reviewed, unreviewed, unknown, conflicts = _review_progress(events)
        curate_done = reviewed == total and not conflicts
        review_reason = (f"{accepted} accepted candidate(s) in the analysis mask; "
                         f"human review recorded for {reviewed} of {total} rows. ")
        if unreviewed:
            review_reason += f"{unreviewed} row(s) are explicitly unreviewed. "
        if unknown:
            review_reason += f"Review status not verified for {unknown} row(s) with no recognized review record. "
        if conflicts:
            review_reason += f"Resolve {conflicts} conflicting curation decision(s). "
        review_reason += ("Recorded review is complete, not a validation of molecular identity."
                          if curate_done else "Open the Event inspector to review candidates.")
        raw[Stage.CURATE] = StageStatus(
            stage=Stage.CURATE, label=_STAGE_LABELS[Stage.CURATE],
            done=curate_done, available=True,
            reason=review_reason,
        )
    else:
        manual = session.results.get(doc_id, cur_ch, "detect.manual") if has_detection else None
        if manual is not None and manual.payload is events:
            other = _table_to_choose(session, doc_id, cur_ch)
            why = ("The Manual table has no events yet: bracket an event on the trace and press "
                   "Ctrl+M")
            why += f", or choose the {other} table in the Table selector." if other else "."
        elif has_detection:
            why = ("The detection contains no candidates to review. Check the trace and detector "
                   "settings, or open Analyze for recording-level quality checks.")
        elif no_table:
            why = no_table
        else:
            why = ((f"No {missing} table on this channel yet. " if missing else "")
                   + "Detect candidates first, then review them in the Event inspector.")
        raw[Stage.CURATE] = StageStatus(
            stage=Stage.CURATE, label=_STAGE_LABELS[Stage.CURATE],
            done=False, available=False, reason=why)
    raw[Stage.ANALYZE] = StageStatus(
        stage=Stage.ANALYZE, label=_STAGE_LABELS[Stage.ANALYZE],
        done=False, available=True,
        reason=("Open Analysis home to choose event analyses, recording-level quality checks and exports. "
                "Opening the home page does not run an analysis. Noise/PSD requires a current channel; "
                "event analyses require suitable detected or saved results."),
    )

    # -- pick the current stage ---------------------------------------------------------------
    current_stage: Stage | None = None
    for stage in _CURRENT_WALK:
        st = raw[stage]
        if st.available and not st.done:
            current_stage = stage
            break

    stages = tuple(
        raw[s] if raw[s].stage is not current_stage
        else StageStatus(stage=raw[s].stage, label=raw[s].label, done=raw[s].done,
                         available=raw[s].available, reason=raw[s].reason,
                         optional=raw[s].optional, current=True)
        for s in PIPELINE_ORDER
    )

    return PipelineStatus(calibration=calibration, stages=stages, current_stage=current_stage)
