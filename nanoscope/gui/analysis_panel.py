"""The analysis inspector tab: params form + Run + results + navigation (PORT_PLAN §6, gap #5).

``AnalysisPanel`` is the one place the ported DSP meets the live viewer. Like
:class:`~nanoscope.gui.calibration_panel.CalibrationPanel` it is constructed with
the :class:`~nanoscope.core.session.Session` and driven by
``MainWindow.set_selection``; it never talks to another top-level panel, only to
Session (via signals) and to the :class:`~nanoscope.gui.trace_view.TraceView` it
was handed (the documented viewer seam — ``add_overlay`` / ``zoom_x_to`` /
``set_filter_preview``).

What it does:

* **Run** — :class:`DetectionPanel` emits ``detectRequested(params)``; the panel
  gates on ``accepts_kinds`` (channel is CURRENT) and ``requires_time_base``
  (``sample_rate_hz`` is not None) and launches ``detect.schmitt`` on the shared
  :class:`~nanoscope.gui.analysis_worker.AnalysisController`.
* **Results** — on ``session.resultsChanged`` for the current selection it fills
  the :class:`EventTable` + :class:`StatsPanel`, shows the polarity evidence, and
  redraws the span overlays (removing the previous ones first).
* **Navigation** — clicking an event row zooms the trace to it
  (``TraceView.zoom_x_to``) and drops a single MARKER overlay on it.
* **Staleness** — every result carries the ``calibration_fingerprint`` it was
  computed under; when the live calibration diverges (the user's deferred
  current-gain workflow guarantees this fires) a banner offers a re-run.
* **Filter preview (D4)** — the DetectionPanel's "show on trace" toggle drives the
  managed low-pass preview curve on the pane.
* **Fits / sweep / null / recovery** — all run on the controller's cancellable
  callable path. Fits consume detached event-table snapshots and only install
  results if the source is still current when the worker returns.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from PySide6 import QtCore, QtWidgets

from ..analysis import ml_detect
from ..analysis.baseline import (
    FALLBACK_CLAMPED,
    ConstantBaselineWarning,
    adapt_to_length,
    baseline_config_from_params,
    baseline_subtracted,
    characterisation_baseline,
    collect_baseline_warnings,
    estimated_wander,
    quoted_scale,
    remove_baseline_wander,
    baseline_wander_result,
)
from ..analysis.baseline_probe import BaselineProposal
from ..analysis.characterize import recharacterize_span
from ..analysis.detect import (
    DRAWN_DIRECTION_UNCLEAR, follow_measured_direction, gap_window_samples,
)
from ..analysis.conditioning import (
    BASELINE_CORRECTION_RETAINED_OFFSET_RUNTIME,
    BASELINE_CORRECTION_ZERO_CENTERED_DISPLAY,
    baseline_correction_export_paths,
    chain_description,
    characterization_trace,
    conditioned_trace,
    conditioning_params,
    write_baseline_correction,
)
from ..analysis.conditioning_preview import ConditioningSource
from ..analysis.conditioning_recipes import (
    DETREND_METHOD_LABELS,
    STAGE_ENABLE_KEY,
    STAGE_KEYS,
    STAGE_TITLES,
    UNRECORDED,
    ChainStatus,
    judge_chain,
    python_script,
    read_protocols_file,
    recipes_equal,
    reset_stage_params,
    revert_params,
    revert_withheld,
    stages_that_differ,
    write_protocols_file,
)
from ..analysis.events import (
    MANUAL_MODULE_ID,
    STALE_CALIBRATION_TEXT,
    EventSet,
    analysed_span,
    mark_reviewed,
    stale_calibration_reason,
    stale_rate_hz,
    stale_rate_reason,
)
from ..analysis.edge_fit import Catch, EdgeFit, catch_event, estimate_open_pore_tau, fit_edges
from ..analysis.measurement_conversion import ConversionRow, TargetChannel, plan_conversion
from ..analysis.event_statistics import event_statistics_frame
from ..core.atomic_write import staged_path
from ..analysis.manual_events import (
    MANUAL_MODULE_VERSION,
    EdgeRecord,
    ManualContract,
    CarryReport,
    CopyReport,
    build_contract,
    carry_hand_rows,
    contract_key,
    copy_hand_rows,
    delete_hand_rows,
    hand_made_mask,
    empty_manual_events,
    insert_hand_row,
    measure_hand_row,
    rebuild_manual_events,
)
from ..analysis.measurement_quality import report_recording_messages
from ..core.acquisition import acquisition_snapshot_messages
from ..analysis.merge import (
    MIN_MERGE_OCCUPANCY,
    merge_by_gap,
    merge_region,
    span_occupancy,
)
from ..analysis.modules import (
    CUSUM_EDGE_DEFAULTS,
    DETECTOR_PRIVATE_KEYS,
    DETREND_PARAM_KEYS,
    FILTER_PARAM_KEYS,
    FIT_CALIBRATION_MOVED,
    FIT_EVENTS_CHANGED,
    FIT_OTHER_TABLE,
    FIT_UNRECORDED,
    FitVerdict,
    any_preprocess_enabled,
    characterization_params,
    conditioned_with_zero,
    detection_params_from_provenance,
    detection_signal,
    detection_signal_key,
    detector_kwargs,
    detrend_method_kwargs,
    fit_depth,
    fit_dwell,
    judge_stored_fit,
    omit_default_cusum_edge_settings,
    reconcile_result,
)
from ..analysis.remeasure import (
    REMEASURED_COLUMNS,
    RemeasureResult,
    curation_snapshot,
    describe_stored_baseline,
    frozen_for_dispatch,
    merge_guard_snapshot,
    merge_late_curation,
)
from ..analysis.labels import label_conflicts
from ..analysis.lineage import LiveInputs, judge_inputs, made_with
from ..analysis.reconcile import (
    CONSENSUS_LABEL_CONFLICTS_COL,
    CONSENSUS_MODULE_ID,
    clear_curation_conflicts,
    reconciliation_source_fingerprint,
)
from ..analysis.scoring import ADDED_COLUMN, ensure_added_column, score_detection
from ..core.analysis import AnalysisResult, OverlayHint, OverlayKind
from ..core.confidence import NOT_KEPT_NOTE, ConfidenceTrack
from ..core import clock
from ..core.quantity_display import normalized_unit, result_units
from ..core.segment import persistent_key
from ..core.session import Session
from ..core.sources import (
    DETECTION_MODULE_IDS as STORED_DETECTION_MODULE_IDS,
    detector_name,
)
from ..core.types import ChannelKind, Provenance
from ..plot.style import PALETTE
from .advisory_text import advisory_headline
from .analysis_worker import AnalysisController
from .baseline_panel import BaselinePanel
from .baseline_workspace import BaselineCorrectionWorkspace
from .baseline_view_worker import BaselineViewWorker
from ..analysis.background_correction import (
    BackgroundRecipe, correct_background, export_background, background_export_paths,
)
from .categorical import category_colour
from .export_paths import ask_export_path
from .hand_row_preview import HandRowPreview
from .inspector_widgets import _commit_focused_field
from .measure_panel import MeasurePanel
from .merge_panel import MergePanel
from .panels import (
    DetectionPanel, EventTable, ScorePanel, StatsPanel, SweepDialog, _near, study_direction_text,
)
from .overlays import (EDGE_CORRECTED, EDGE_HAND, EDGE_MARK_HEX, STEP_LEVEL_HEX,
                       THRESHOLD_TRACK_HEX)
from .trace_view import TraceView

__all__ = ["AnalysisPanel", "MergeReport"]


class MergeReport(NamedTuple):
    """Outcome of a post-detection merge, so MainWindow can post an honest status line.

    ``status`` is one of ``"ok"`` (a merge happened), ``"noop"`` (nothing was within the
    window / region), ``"low_occupancy"`` (something WAS within the window / region and
    every candidate was refused — see :data:`~nanoscope.analysis.merge.MIN_MERGE_OCCUPANCY`),
    ``"no_detection"`` (no active detection to merge), ``"reconciled"`` (the active
    derived table is curation-only), ``"no_selection"`` (a region merge with no
    usable on-trace Measure selection), or ``"stale_rate"`` (the table was detected at
    a rate the recording no longer has, or measured under another gain or offset, so it is
    not edited in place -- the sentence is in ``refusal``). ``focus_id`` is the ``event_id``
    the Event Inspector should advance to after a "Merge with next" (``-1`` when not
    applicable)."""

    status: str
    n_before: int
    n_after: int
    focus_id: int = -1
    #: The window the merge was asked for, in seconds, so a report that arrives LATE
    #: (the "Merge all" job runs off-thread — see
    #: :meth:`AnalysisPanel.merge_all_subevents`) can still say what it was merging
    #: within. MainWindow used to hold this in a local, which only works while the
    #: answer comes back inside the call.
    window_s: float | None = None
    #: How many candidate groups the occupancy floor DECLINED to merge. Non-zero with
    #: ``status == "low_occupancy"`` (nothing merged at all) and also with
    #: ``status == "ok"`` (some runs merged, others were mostly open pore). A refusal
    #: nobody prints is indistinguishable from the merge silently not working — which is
    #: the complaint the floor exists to answer — so MainWindow's ``_post_merge_status``
    #: says so in both cases.
    n_refused_low_occupancy: int = 0
    #: What a refused merge says on the status bar -- non-empty with ``status ==
    #: "stale_rate"`` only. It says which of the two moved, which a status token cannot.
    refusal: str = ""

class AddOutcome(NamedTuple):
    """What :meth:`AnalysisPanel.add_manual_event` did, so every gesture reports the same way.

    ``message`` is the sentence for the status bar either way: a refusal names the reason and
    the way forward, a success names the table the event landed in and how to undo it."""

    ok: bool
    message: str
    event_id: int | None = None
    module_id: str | None = None
    #: True when this add also created the channel's Manual table.
    created_table: bool = False


class ConversionReport(NamedTuple):
    """What :meth:`AnalysisPanel.convert_measurements` did, by measurement id."""

    #: ``(measurement_id, event_id)`` of each row that became an event.
    converted: tuple[tuple[int, int], ...] = ()
    #: ``(measurement_id, reason)`` of each row left out.
    skipped: tuple[tuple[int, str], ...] = ()
    created_table: bool = False

    def sentence(self) -> str:
        n = len(self.converted)
        text = f"Converted {n} measurement{'s' if n != 1 else ''} to Manual event{'s' if n != 1 else ''}."
        if self.skipped:
            m = len(self.skipped)
            text += (f" {m} left out: {self.skipped[0][1]}"
                     + ("." if m == 1 else " (and others)."))
        return text


class _FitContext(NamedTuple):
    """Everything the edge fit and the catch need about the table a hand-made event is going
    into, gathered once per gesture from the table's own provenance."""

    module_id: str
    signal: np.ndarray
    fs: float
    polarity: int
    noise_rms: float
    tau: float
    baseline: Any            # per-sample track, or None for a legacy table
    filter_rise_s: float | None
    rise_s: float | None
    starts: np.ndarray       # the table's events, sorted by start
    ends: np.ndarray
    accepted: np.ndarray
    n: int
    #: What a hand-made row of this table is stamped and measured under (the add door and the
    #: Measure tab's preview read the same fields, so they cannot disagree).
    provenance: Any = None
    units: str = "pA"
    recording: str = ""
    pore_id: str = ""
    next_id: int = 0
    basis_kind: str = "raw"
    basis_text: str = "the raw signal"


class _ManualRebuild(NamedTuple):
    """What the Manual-table rebuild job hands back: the recomputed contract and the table
    re-measured under it. A plain value: the worker never touches the session."""

    doc_id: str
    channel: int
    contract: ManualContract
    events: EventSet


def _failure_sentence(message: str) -> str:
    """A worker's ``"ValueError: text"`` as a sentence for a person: the exception's name dropped
    and a full stop at the end."""
    text = str(message).strip()
    head, sep, tail = text.partition(": ")
    if sep and head.isidentifier() and head.endswith(("Error", "Exception")):
        text = tail.strip()
    return text if text.endswith((".", "!", "?")) else text + "."


class _SuggestLaunch(NamedTuple):
    """What a "Suggest settings…" measurement was started for: the recording and channel, what
    the form and the recording were (`AnalysisPanel._suggest_signature`), the two inputs and
    whether the second was the user's own, and the form's Min dwell. The answer is judged
    against it when it lands."""

    target: tuple[str, int]
    signature: tuple | None
    asked: tuple[float, float]
    shortest_changed: bool
    form_min_dwell_s: float


_MODULE_ID = "detect.schmitt"
_ML_MODULE_ID = "detect.keras"
#: The owner's one-sided sequential CUSUM detector, selected by the Detection tab's own
#: detector combo (``params()["detector"]``). NOT to be confused with
#: :mod:`nanoscope.analysis.cusum`, which fits sub-state LEVELS inside events a detector
#: has already found -- a different algorithm at a different stage.
_CUSUM_MODULE_ID = "detect.cusum"
# Every detector (plus the derived reconciled table) produces the SAME EventSet shape and
# feeds the SAME table / overlays /
# inspector / plots / exports. The panel tracks WHICH one is currently displayed in
# ``_active_detection``; everything downstream is module-id-agnostic.
_DETECTION_MODULE_IDS = tuple(STORED_DETECTION_MODULE_IDS)

_RECONCILED_EDIT_REFUSAL = (
    "The Reconciled table is curation-only. Switch to a source detector table, "
    "add or merge there, then reconcile again."
)
_RECONCILED_ADD_REFUSAL = (
    "Nothing was added: Reconciled is derived. Show Schmitt or CUSUM and add the event "
    "there, or show the Manual table."
)
_RECONCILED_BASELINE_REFUSAL = (
    "The Reconciled table can contain rows from different detector conditioning and "
    "cannot be re-measured against one baseline. Switch to a source detector table, "
    "re-measure there, then reconcile again."
)
_RECONCILED_STALE_REFUSAL = (
    "A Reconciled table cannot be refreshed directly because its rows can come from "
    "different source detectors and preprocessing chains. Switch to each source detector "
    "table, refresh the stale source results, then reconcile again."
)
_RECONCILED_SOURCE_CHANGE_REFUSAL = (
    "This Reconciled table is a preserved snapshot, not a result that can be refreshed "
    "in place. Review or restore its changed or missing source tables, then reconcile "
    "again."
)

# The ML detector's OWN preprocessing/decode contract, carried verbatim from the panel
# into the module's params (and therefore into the stored result, so a run is
# reproducible). Deliberately NOT the general Preprocess-tab keys: an ML run never
# touches preprocess_for_detection.
_ML_CONFIG_KEYS = (
    "ml_preset", "ml_preprocess", "ml_decode",
    "ml_preset_customized", "ml_preset_deviations",
)

# The comparison is a reading aid, not a second full-resolution trace viewer.  A few
# thousand evenly-spaced samples preserve slow baseline shape and event density while
# keeping a 15 M-sample recording responsive when a worker result crosses back to Qt.
_BASELINE_WORKSPACE_PREVIEW_POINTS = 6_000
_BASELINE_WORKSPACE_ZERO = BASELINE_CORRECTION_ZERO_CENTERED_DISPLAY
_BASELINE_WORKSPACE_RETAINED = BASELINE_CORRECTION_RETAINED_OFFSET_RUNTIME

#: The controller labels (the ``label=`` each launch passes to ``run_callable``) of the jobs that
#: own a "busy" button: the Baseline panel's "Measuring…" (the open-pore probe and the reference
#: preview) and the Baseline-correction workspace's "Refreshing comparison…". Both buttons are
#: switched on BEFORE the launch (the widget does it on the click), so when a job REPLACES
#: another, :meth:`AnalysisPanel._on_controller_replaced` may release a button only if the job
#: taking over is not one of the jobs that needs it lit.
_BASELINE_BUSY_JOBS = frozenset({"baseline_probe", "open_pore_reference_preview"})
_WORKSPACE_BUSY_JOBS = frozenset({"baseline_correction_preview", "baseline_correction_export"})


def _direction_vote_k(params: Mapping[str, Any]) -> float:
    """The sigmas of the vote that settles the polarity on auto for the detector a form selects.

    The Schmitt trigger votes at its Enter threshold and CUSUM at 5 sigma. A baseline shown
    from the form has to vote at the same level, or on very long events it can settle on the
    other direction than the run of that form does.
    """
    if str(params.get("detector") or _MODULE_ID) == _MODULE_ID:
        return float(params.get("k_in", 5.0))
    return 5.0


def _baseline_workspace_arrays(
    raw: np.ndarray,
    fs: float,
    *,
    reference_config: Any,
    reference_source: str,
    runtime_params: Mapping[str, Any],
    mode: str,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], Mapping[str, Any] | None]:
    """Return fitted baseline, correction, advisories and actual fit provenance.

    This is deliberately narrower than :func:`conditioned_trace`: the workspace
    compares one baseline operation at a time.  Its retained-offset branch is the
    Baseline drift *stage* itself, byte-for-byte in formula with
    ``remove_baseline_wander``; any other enabled preprocessing stage remains a
    separate, explicitly named part of the Signal chain.  Collapsing them into this
    graph would make an orange low-pass or high-pass output look like a baseline
    correction, which is exactly the ambiguity this workspace exists to remove.
    """
    x = np.asarray(raw)
    polarity_value = runtime_params.get("polarity")
    polarity = None if polarity_value is None else int(polarity_value)
    result_warnings: tuple[str, ...] = ()
    fit_provenance: Mapping[str, Any] | None = None
    with collect_baseline_warnings() as kernel_warnings:
        if mode == _BASELINE_WORKSPACE_ZERO:
            result = characterisation_baseline(
                x, float(fs), config=reference_config, polarity=polarity,
                param_source=str(reference_source), health=False, cache=False,
            )
            if polarity is None:  # on Auto, the estimate Detect measures against (S11-10)
                result, _ = follow_measured_direction(
                    result, x, x, float(fs), k=_direction_vote_k(runtime_params),
                    config=reference_config, param_source=str(reference_source),
                    health=False, cache=False, ask=DRAWN_DIRECTION_UNCLEAR)
            baseline = np.asarray(result.baseline)
            corrected = baseline_subtracted(x, baseline)
            # Short recordings can clamp the requested windows or fall back to a
            # constant fit.  The result, not the form, is the authority on what
            # actually ran and which advisories belong in an exported record.
            result_warnings = tuple(str(item) for item in result.warnings if str(item))
            fit_provenance = result.provenance()
        elif mode == _BASELINE_WORKSPACE_RETAINED:
            method = str(runtime_params.get("detrend_method", "block_median"))
            window_s = float(runtime_params.get("detrend_window_s", 0.5))
            method_kwargs = detrend_method_kwargs(runtime_params)
            # One shared estimator result supplies the rail, retained-offset output
            # and warnings; the preview never repeats a costly fit.
            result = baseline_wander_result(
                x, float(fs), method=method, window_s=window_s,
                polarity=polarity, **method_kwargs)
            baseline, corrected = result.baseline, result.corrected
        else:
            raise ValueError(f"Unknown baseline workspace mode: {mode!r}")
    warnings = tuple(dict.fromkeys((
        *result_warnings,
        *(str(item) for item in kernel_warnings if str(item)),
    )))
    return (np.asarray(baseline), np.asarray(corrected), warnings, fit_provenance)


_BASELINE_WORKSPACE_OTHER_STAGES: tuple[tuple[str, str], ...] = (
    ("notch_enabled", "notch"),
    ("median_enabled", "median"),
    ("hp_enabled", "high_pass"),
    ("rmean_enabled", "running_mean"),
    ("savgol_enabled", "savgol"),
    ("normalize_enabled", "normalize"),
)


def _baseline_workspace_excluded_stages(params: Mapping[str, Any]) -> tuple[str, ...]:
    """Enabled processing stages deliberately outside a baseline-only comparison."""
    stages = [name for flag, name in _BASELINE_WORKSPACE_OTHER_STAGES if params.get(flag)]
    if params.get("filter_cutoff_hz") is not None:
        stages.append("low_pass")
    return tuple(stages)


def _baseline_workspace_recipe_signature(
    *,
    mode: str,
    runtime_params: Mapping[str, Any],
    reference_params: Mapping[str, Any],
    reference_source: str,
) -> tuple[Any, ...]:
    """Immutable signature for every control that can change a job or its label."""
    if mode == _BASELINE_WORKSPACE_ZERO:
        recipe = tuple(sorted((str(key), repr(value))
                              for key, value in reference_params.items()))
        polarity = runtime_params.get("polarity")
        vote = None if polarity is not None else _direction_vote_k(runtime_params)
        return (mode, str(reference_source), repr(polarity), vote, recipe)
    runtime = tuple((key, repr(runtime_params.get(key)))
                    for key in ("polarity", *DETREND_PARAM_KEYS))
    return (mode, runtime, _baseline_workspace_excluded_stages(runtime_params))


def _baseline_workspace_preview(
    raw: np.ndarray,
    baseline: np.ndarray,
    corrected: np.ndarray,
    fs: float,
    *,
    max_points: int = _BASELINE_WORKSPACE_PREVIEW_POINTS,
) -> dict[str, np.ndarray]:
    """Evenly decimate a complete baseline comparison for the small workspace plot."""
    x = np.asarray(raw)
    b = np.asarray(baseline)
    out = np.asarray(corrected)
    if x.ndim != 1 or b.shape != x.shape or out.shape != x.shape:
        raise ValueError("baseline workspace arrays must be one-dimensional and equally long")
    n = int(x.size)
    if n == 0:
        return {
            "time_s": np.empty(0, dtype=np.float64),
            "raw": np.empty(0, dtype=np.float32),
            "baseline": np.empty(0, dtype=np.float32),
            "corrected": np.empty(0, dtype=np.float32),
        }
    count = min(n, max(2, int(max_points)))
    indices = np.arange(n, dtype=np.int64) if count == n else np.linspace(
        0, n - 1, num=count, dtype=np.int64)
    return {
        "time_s": indices.astype(np.float64) / float(fs),
        "raw": np.asarray(x[indices], dtype=np.float32),
        "baseline": np.asarray(b[indices], dtype=np.float32),
        "corrected": np.asarray(out[indices], dtype=np.float32),
    }

#: *** THE NOTCH-LINE CAP. *** The most notch lines an ML preprocess run may be configured
#: with through this panel. ``notch_sequential`` runs one zero-phase ``filtfilt`` over the
#: WHOLE analysed range PER LINE by contract (see its docstring — the passes are
#: deliberately sequential, not one SOS), measured at 0.8-0.9 ms/line on 60k samples,
#: i.e. ~200 ms/line at the app's own 15 M-sample SOFT_SAMPLE_CEILING. The trained
#: presets use 3 lines (60/120/180); 32 is enough for a 50 Hz mains comb past 1.5 kHz —
#: more harmonics than any recording here has ever needed — while bounding the worst
#: configurable cost at ~6 s per run at the ceiling. Without the cap, ONE accidental
#: clipboard paste of a spreadsheet column into the freeform "notch lines" box committed
#: every subsequent ML preprocess run to 10,923 identical passes (~35-40 min at the
#: ceiling), with the only on-screen trace being a preset-status line naming the field.
#: The refusal names this limit and the count it refused — never a silent truncation,
#: which would run a different filter than the one the box displays.
#:
#: ONE constant, not two. The Preprocess tab's explicit "lines" box grew the same cap in
#: sweep 7 (S7-NOTCH1: a truncated 10,923-value paste cost 42 s per detection on the
#: -600 mV file), and it lives on the DetectionPanel because that panel owns the box;
#: this name is kept for the ML launcher and its tests, as an ALIAS, so the two boxes
#: on one panel can never be capped differently. (``panels`` cannot import this module
#: back — it would be circular — so the definition sits there and the alias here.)
_ML_NOTCH_MAX_LINES = DetectionPanel.NOTCH_MAX_LINES

# The two staleness stamps a stored result carries, and the repair each one wants.
# They are NOT interchangeable and the difference is the whole of §4.2.3: a
# calibration change invalidates the detection (the thresholds were in the old
# gain), so it re-DETECTS; a baseline change invalidates only the amplitudes, so it
# RE-MEASURES and the curated event set survives. Wiring one button to
# "re-run the detection" for both would answer a baseline change by destroying every
# accept/reject the owner had made.
#: The identity :meth:`AnalysisPanel._show_empty` points the owned per-recording panels
#: at. NOT ``None``: ``BaselinePanel.set_recording(fs, target=None)`` documents ``None``
#: as "do not judge", so the panel kept the previous recording's windows, its
#: ``'measured on this recording, and confirmed'`` source line AND its standing
#: ACCEPTED-OVER-FAILED-HEALTH-CHECKS mark on screen after that recording was CLOSED —
#: a readout describing a file that is no longer open, which is the defect
#: :meth:`AnalysisPanel._clear_results` exists to prevent, on a panel it owns rather than
#: on one of its own labels. "Nothing selected" is a target like any other; it is one
#: value so re-entering it twice is navigation and costs nothing. It carries the same
#: ``(doc_id, channel)`` shape as a real one and can never collide with a real doc_id
#: (a document's id is derived from a path; see :mod:`nanoscope.core.identity`).
_NOTHING_SELECTED = ("<no recording selected>", -1)

_STALE_CALIBRATION = "calibration"
_STALE_BASELINE = "baseline"
_STALE_RECONCILIATION_SOURCE = "reconciliation_source"
_STALE_SAMPLE_RATE = "sample_rate"
_STALE_PROCESSING_POLICY = "processing_policy"
#: The columns a sample-rate change leaves wrong: everything the detector derived from
#: ``fs`` (events.SCHEMA units of seconds, and the ECD whose dt they set). Sample indices
#: are untouched, which is why the rows are badged rather than discarded.
_RATE_COLUMNS: tuple[str, ...] = ("t_start_s", "dwell_s", "rise_s", "fall_s", "ecd_pA_s")
_STALE_ACTION_TIPS = {
    _STALE_PROCESSING_POLICY: (
        "Re-run detection with the current baseline endpoint policy. Review "
        "curation before replacing the event table; the saved measurements remain unchanged."),
    _STALE_CALIBRATION: (
        "Run this SAME detection again under the new gain/offset. The event table is "
        "replaced, so curation on the current rows does not survive."),
    _STALE_SAMPLE_RATE: (
        "Run this SAME detection again under the declared sample rate. The filters, the "
        "dwell limits and every time column ran at the old rate; the event table is "
        "replaced, so curation on the current rows does not survive."),
    _STALE_BASELINE: (
        "Re-measure the amplitude columns of these events against the open-pore "
        "estimator now configured. Events are NOT re-detected: every span, and every "
        "accept/reject and hand-written flag on it, is kept."),
}
#: The one-line verdict the Results panel's status line leads with, per staleness kind.
#: The full sentence (``_StaleBanner.message()``) is unchanged and sits behind Details;
#: `_judge_staleness` passes a more specific verdict where the reason is narrower.
_STALE_SUMMARIES = {
    _STALE_PROCESSING_POLICY: "Results stale — baseline policy changed",
    _STALE_CALIBRATION: "Depths stale — calibration changed",
    _STALE_SAMPLE_RATE: "Times stale — sample rate changed",
    _STALE_BASELINE: "Depths stale — estimator changed",
    _STALE_RECONCILIATION_SOURCE: "Source table changed",
}


class _Staleness(NamedTuple):
    """What the amber line says about a table (:meth:`AnalysisPanel._staleness`): the sentence,
    the kind the action button dispatches on, the button's label, a narrower one-line verdict
    than the kind's own (``None`` keeps :data:`_STALE_SUMMARIES`'), and the columns the event
    table badges ⚠."""

    text: str
    kind: str
    action_label: str
    summary: str | None
    columns: tuple[str, ...]


def _badged_columns(*, times: bool, amplitudes: bool) -> tuple[str, ...]:
    """The columns a stale table's badge covers: the TIME columns a rate change leaves wrong
    (:data:`_RATE_COLUMNS`), the AMPLITUDE columns a calibration or estimator change leaves
    wrong (``REMEASURED_COLUMNS``), or both, without a repeat."""
    cols = _RATE_COLUMNS if times else ()
    if amplitudes:
        cols += tuple(c for c in REMEASURED_COLUMNS if c not in cols)
    return cols


#: What the amber line's Details calls each input ``analysis.lineage`` judges -- the labels its
#: own sentences open with, so a row and the sentence behind it name the input alike.
_INPUT_TITLES = {
    "rate": "Sample rate",
    "calibration": "Calibration",
    "baseline": "Open-pore estimator",
    "chain": "Signal chain",
    "thresholds": "Thresholds",
}
_RESULTS_EMPTY_TEXT = "Run detection to see events, summaries and quality scores."


def _params_from_stamp(prov: Mapping[str, Any]) -> dict[str, Any]:
    """The form's settings from a detector's provenance stamp, the CUSUM thresholds included.

    ``detection_params_from_provenance`` projects onto the Schmitt form's keys
    (``DETECT_PARAM_KEYS``), which drops ``cusum_k`` and ``cusum_h``: the chain notice never
    judged a legacy CUSUM table's k and h, while ``analysis.lineage`` (``_run_params``, which
    reads the same stamp through ``preprocess_params_from_provenance``) keeps them for the
    Details list. ONE RECORD, the detector's own stamp, read the same by both, so the notice
    and the Details list cannot disagree on that table. The form seeded from it gets the run's
    k and h too, and the stale banner's Re-run replays them instead of the form's.
    """
    params = detection_params_from_provenance(prov)
    for key in DETECTOR_PRIVATE_KEYS[_CUSUM_MODULE_ID]:
        if key in prov:
            params[key] = prov[key]
    return params


def schmitt_params_from_result(res: AnalysisResult | None) -> dict[str, Any]:
    """The settings a stored Schmitt detection ran under, or ``{}`` if they cannot be known.

    Two sources, in order of fidelity:

    1. ``res.params`` — the exact dict the module was handed. Present on every live run and,
       since project v3, on every restored one.
    2. the EventSet provenance — the detector's own stamp of its thresholds and its
       preprocessing chain (:func:`_params_from_stamp`, which keeps a CUSUM run's k and h).
       The fallback for a v1/v2 project, which stored no params at all and therefore came
       back with ``params={}`` (or, re-measured before that was repaired, with the
       estimator's ``baseline_*`` keys alone, which overlay the stamp's).

    ``{}`` means "the run cannot be reproduced": the caller must fall back to the live form
    rather than pretend, because a detection re-run under settings that are not the ones on
    screen replaces the event table — and every hand curation on it — with something else.
    """
    if res is None:
        return {}
    events = res.payload
    params = dict(res.params or {})
    prov = events.provenance if isinstance(events, EventSet) else {}
    if (params and prov and res.module_id in (_MODULE_ID, _CUSUM_MODULE_ID)
            and all(str(k).startswith("baseline_") for k in params)):
        # The estimator's keys alone name no run: a v1/v2 table re-measured before
        # `_remeasure_finished` kept its stamp stored nothing else. The run is still the
        # stamp's (its own baseline keys left out, as these replace them).
        try:
            stamp = _params_from_stamp({k: v for k, v in prov.items()
                                        if not str(k).startswith("baseline_")})
        except (TypeError, ValueError):
            stamp = {}
        params = {**stamp, **params}
    if params and res.module_id == _MODULE_ID:
        params.setdefault("noise_policy", prov.get("noise_policy", "global"))
        params.setdefault("noise_window_s", prov.get("noise_window_s", 0.25))
    reference_key = "baseline_open_pore_reference"
    error_key = "baseline_reference_restore_error"
    reference_flags = ("baseline_reference_applied", "baseline_estimator_bypassed")
    if (reference_key in prov or prov.get(error_key)
            or any(prov.get(key) for key in reference_flags)):
        # A partial saved params map must not hide what actually measured the
        # rows. Recover an omitted reference only from VALID provenance; two
        # explicit recipes must agree. An invalid restore stays a visible draft,
        # not an exception escaping a Qt slot or a quiet Automatic substitution.
        from ..analysis.baseline import BaselineConfig, baseline_config_from_params
        try:
            stored = BaselineConfig.reproducible_from(prov)
            stored_reference = getattr(stored, "open_pore_reference", None)
            if params.get(error_key):
                raise ValueError(str(params[error_key]))
            if reference_key in params or isinstance(params.get("baseline_config"), BaselineConfig):
                explicit, _ = baseline_config_from_params(params)
                if explicit.open_pore_reference != stored_reference:
                    raise ValueError("The saved parameters and measurement provenance contain contradictory open-pore references.")
            if params:
                if reference_key not in params:
                    params[reference_key] = prov.get(reference_key)
                return params
            return _params_from_stamp(prov)
        except (TypeError, ValueError) as exc:
            # The non-reference controls still need the legacy projection:
            # e.g. low-pass-off provenance stores filter_order=None, which is
            # not an integer widget value, and percentile uses a kernel name.
            # Remove only the failed reference instruction while projecting,
            # then restore it below as an explicitly invalid draft.
            draft = dict(params) if params else _params_from_stamp({
                key: value for key, value in prov.items()
                if key not in (reference_key, error_key, *reference_flags)})
            for key in (reference_key, *reference_flags):
                if key in prov and key not in draft:
                    draft[key] = prov[key]
            draft.setdefault(reference_key, None)
            draft[error_key] = (f"Stored reference cannot be restored: {exc} "
                                "Review and choose a reference deliberately before detecting; "
                                "the saved events are unchanged.")
            return draft
    if params:
        return params
    if isinstance(events, EventSet) and events.provenance:
        try:
            return _params_from_stamp(events.provenance)
        except (TypeError, ValueError):
            if (events.provenance.get("baseline_reference_applied")
                    or events.provenance.get("baseline_estimator_bypassed")
                    or events.provenance.get("baseline_open_pore_reference") is not None):
                # Preserve the invalid assertion for the editor/backend to refuse.
                # Do not project it into an apparently valid Automatic recipe.
                return dict(events.provenance)
            raise
    return {}


def _baseline_summary_rows(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """The open-pore reference a detection's depths were measured against, for display.

    Read from the STORED detection's provenance, never from the live baseline form:
    the form holds what the next run would use, and after a parameter edit (or a
    project reopened under a different default) those are two different windows.
    Showing the form's numbers beside the stored table's depths would state a
    provenance that is simply not the one the numbers have — the same class of
    mistake the stale-column badge exists to prevent.

    Returns ``{}``-safe placeholders rather than raising: an old project, or an ML
    detection stamped before the baseline keys existed, still has a table worth
    showing and must say "not recorded" rather than nothing.
    """
    rough = provenance.get("baseline_rough_s")
    base = provenance.get("baseline_base_s")
    fingerprint = provenance.get("baseline_fingerprint")
    if rough is None or base is None:
        window = "not recorded"
    else:
        window = f"rough {float(rough) * 1000:g} ms / base {float(base) * 1000:g} ms"
    if provenance.get("baseline_open_pore_reference") is not None:
        window = describe_stored_baseline(provenance)
    return {
        "baseline_window": window,
        "baseline_fingerprint": str(fingerprint) if fingerprint else "not recorded",
    }


#: What the noise row reads when the table has no one figure to show.
_NOISE_PER_SOURCE = "per source table"
_NOISE_NOT_RECORDED = "not recorded"
_NOISE_VARIES = "varies between rows"
#: How far ``snr * noise`` may miss ``depth_pA``, relative to the larger of the depth and the
#: noise, before a row counts as divided by another figure. A float32 round trip stays inside.
_NOISE_MATCH_RTOL = 1e-6


def _snr_summary_rows(df: pd.DataFrame,
                      provenance: Mapping[str, Any] | None) -> dict[str, Any]:
    """The median SNR of the accepted rows, and the noise figure ``snr`` is divided by.

    ``median_snr`` is ``None`` with no accepted row, and NaN when no accepted row has a
    finite ``snr``. ``noise_rms_pA`` is the detection's figure, or a text where there is
    none to show. Every row is checked against the figure, accepted or not, so curation
    cannot change it. Never raises on the provenance: it runs while a table is being shown.
    """
    snr = df["snr"].to_numpy(dtype=float)
    accepted = df["accepted"].to_numpy(dtype=bool)
    median = None
    if accepted.any():
        kept = snr[accepted & np.isfinite(snr)]
        median = float(np.median(kept)) if kept.size else float("nan")
    rows: dict[str, Any] = {"median_snr": median, "noise_rms_pA": _NOISE_NOT_RECORDED}

    prov = provenance if isinstance(provenance, Mapping) else {}
    if "reconciliation" in prov:
        rows["noise_rms_pA"] = _NOISE_PER_SOURCE
        return rows
    try:
        noise = float(prov.get("noise_rms_pA"))
    except (TypeError, ValueError, OverflowError):
        return rows
    if not (np.isfinite(noise) and noise > 0):
        return rows

    depth = df["depth_pA"].to_numpy(dtype=float)
    checked = np.isfinite(depth) & np.isfinite(snr)
    depth, checked_snr = depth[checked], snr[checked]
    with np.errstate(over="ignore"):   # a huge figure overflows into a mismatch, not a warning
        miss = np.abs(checked_snr * noise - depth)
    varies = (miss > _NOISE_MATCH_RTOL * np.maximum(np.abs(depth), noise)).any()
    rows["noise_rms_pA"] = _NOISE_VARIES if varies else noise
    return rows


def _scroll_wrap(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
    """Put ``widget`` inside a resizable :class:`QScrollArea` that imposes NO width floor.

    This is the one pattern that keeps the Inspector dock draggable in both directions. A
    ``QScrollArea`` reports its own tiny ``minimumSizeHint`` instead of its child's, so a
    control stack that cannot physically shrink (a row of push buttons never wraps and
    ``qSmartMinSize`` will not take a button below its text) stops dictating how narrow the
    dock may be. The child keeps its natural width; ``Qt.ScrollBarAsNeeded`` — the default,
    pinned here so it survives a restyle — hands the user a horizontal scrollbar the moment
    the viewport is narrower than that.
    """
    area = QtWidgets.QScrollArea()
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
    area.setMinimumWidth(0)
    area.setWidget(widget)
    return area


def _pin_scroll_height(area: QtWidgets.QScrollArea, content: QtWidgets.QWidget) -> None:
    """Pin ``area`` at ``content``'s natural height PLUS the room a horizontal scrollbar
    would need — reserving that room where the LAYOUT can actually hand it over, and
    without imposing a height floor.

    Two things are being bought here, and both are about the strip not moving.

    * A ``widgetResizable`` scroll area is ``Expanding`` in both directions, so a short
      fixed-height control group dropped into a tall pane would be stretched to fill it.
      The cap keeps the strip the height it asked for and leaves the rest of the pane to
      the widget below.
    * ``Qt.ScrollBarAsNeeded`` makes a horizontal scrollbar APPEAR when the dock is dragged
      narrower than the content. If the area were capped at exactly the content height that
      scrollbar would have to take its 15-18 px out of the content — the group would
      re-flow, and a button the user was aiming at would move.

    A MAXIMUM IS NOT A GRANT, and pretending otherwise is what this function got wrong the
    first time. It set ``setMaximumHeight(natural + frame + bar)`` and left the reserved
    room to "the caller's trailing stretch"; but the enclosing ``QVBoxLayout`` hands a
    non-stretch child its ``sizeHint``, and a ``QScrollArea``'s sizeHint is ``frame +
    content.sizeHint()`` — a trailing ``addStretch`` contributes 0 to that. Measured on the
    owner's 1512x900 with a fresh profile: maximumHeight 115, actual height 97 at EVERY
    Inspector width from 860 down to 140, i.e. the 18 px was never taken up. So when the
    scrollbar was finally needed it did the one thing the paragraph above forbids — at dock
    260 the viewport went 258x95 -> 220x77, the 95 px of content no longer fitted, a
    VERTICAL scrollbar appeared too (max 18, stealing another 18 px of width), and "Merge
    events in selection" (content y=59..84) was bottom-clipped by 7 px. That width is
    reachable without any dragging: ``test_window_layout`` saves an Inspector width of 180.

    So the reservation is made in the one place the layout reads — ``content``'s own
    ``sizeHint`` — from the SAME ``bar`` that sizes the cap: a trailing spacer of exactly
    ``bar`` pixels whose *minimum* is zero. Now the granted height and the reserved height
    are one quantity: the area's sizeHint is ``natural + bar + frame``, which is also its
    maximum, so the layout grants exactly that. Wide, the spacer holds the empty 18 px
    under the group; narrow, the horizontal scrollbar takes the spacer's place and the
    viewport is still ``natural`` tall, so the content fits, no vertical scrollbar appears
    and nothing above it shifts by a pixel.

    Only the MAXIMUM is set. A minimum would propagate into ``QDockWidget::minimumSize``
    the same way a width floor does, and a short window (the suite measures at 775x450)
    could no longer make the dock shorter than this strip — which is also why the spacer's
    minimum has to be zero rather than ``bar``.
    """
    natural = max(content.sizeHint().height(), content.minimumSizeHint().height())
    frame = 2 * area.frameWidth()
    bar = area.horizontalScrollBar().sizeHint().height()
    layout = content.layout()
    if layout is not None:
        # sizeHint ``bar``, minimum 0, and it absorbs any surplus the pane hands over
        # instead of letting the control group above it stretch.
        layout.addItem(QtWidgets.QSpacerItem(
            0, bar, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding))
    area.setMaximumHeight(natural + frame + bar)
    # ...and the floor is taken away, for the reason the docstring gives. A bare
    # ``QScrollArea`` reports ``minimumSizeHint() == 90x90`` whatever it holds, and that 90
    # would ADD to the event table's own 129 inside this pane: measured, it pushed
    # ``MainWindow.minimumSizeHint().height()`` from 363 px to 459 px, so a window the user
    # (or the suite, which measures at 775x450) asked to be 450 px tall came back 459.
    # ``qSmartMinSize`` only honours an explicit minimum that is greater than zero, so 1 px
    # is how "no floor" is spelled; the strip still takes its full ``sizeHint`` height
    # wherever the pane has the room, which at 1512x900 it does with 187 px left for the
    # table.
    area.setMinimumHeight(1)


class _ElidedLabel(QtWidgets.QLabel):
    """A QLabel that elides to the width it is GIVEN instead of demanding the width its
    text wants.

    A plain QLabel reports ``minimumSizeHint().width() == the full text width``, and that
    number propagates all the way up to ``QDockWidget::minimumSize()`` — so this panel's
    long "recording · channel · kind · units" title silently became a floor on how narrow
    the user could drag the Inspector dock. Here the full string stays ``text()`` (callers
    and tests are unaffected), only the painted copy is elided, and the horizontal minimum
    is zero: the dock can be dragged narrow and the title still reads.

    PLAIN TEXT, EXPLICITLY. The one string this label carries is
    "recording · channel · kind · units", and every one of those four pieces comes
    verbatim out of the FILE — the path the user chose, ``ChannelInfo.name`` and
    ``raw_units`` off the header (``io/text.py`` takes the CSV column header verbatim as
    the channel name). A QLabel left at ``Qt::AutoText`` runs ``mightBeRichText()`` over
    what it is handed and parses it as HTML the moment a '<' is followed by a recognised
    tag name, so a channel really named ``I<sub>0</sub>`` was painted ``I0`` and one named
    ``Ch <A>`` was painted ``Ch`` — the part of the name that distinguishes it deleted on
    its way to the screen, while ``text()`` still returned the whole thing, which is why
    the one test on this title (asserting on the source) went green over it. Same rule and
    same remedy as ``file_info_panel``/``status_chip``/``event_gallery``; the reason is
    spelled out at length in ``baseline_panel._check_html``.
    """

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setTextFormat(QtCore.Qt.PlainText)
        self._full = ""
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt override)
        self._full = text
        self._apply_elide()

    def text(self) -> str:  # noqa: N802 (Qt override)
        return self._full

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 (Qt override)
        # Preferred width tracks the FULL text (so a wide dock shows all of it); deriving it
        # from the elided copy instead would let the label ratchet itself narrower.
        return QtCore.QSize(self.fontMetrics().horizontalAdvance(self._full),
                            super().sizeHint().height())

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 (Qt override)
        return QtCore.QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        self._apply_elide()

    def _apply_elide(self) -> None:
        elided = self.fontMetrics().elidedText(
            self._full, QtCore.Qt.ElideRight, max(0, self.width()))
        if elided != QtWidgets.QLabel.text(self):
            QtWidgets.QLabel.setText(self, elided)


def _opening_words(text: str) -> str:
    """The first word of ``text`` — two when the first is an article like "A"."""
    words = text.split(" ")
    if len(words[0]) < 3 and len(words) > 1:
        return " ".join(words[:2])
    return words[0]


class _StaleLineLabel(_ElidedLabel):
    """The stale notice's one line. ``text()`` is always the full line (the first variant).

    The painted copy is the first variant that shows ``must_show`` whole, elided after it;
    the gated line passes the refusal's opening words, and its narrower variants drop the
    verdict, never the refusal, so the reason starts on screen however narrow the dock."""

    def set_line(self, variants: tuple[str, ...], must_show: str = "") -> None:
        self._variants = tuple(variants)
        self._must_show = must_show
        self.setText(self._variants[0])

    def _apply_elide(self) -> None:
        variants = getattr(self, "_variants", ())
        must = getattr(self, "_must_show", "")
        if not variants or variants[0] != self._full:
            variants, must = (self._full,), ""
        width = max(0, self.width())
        metrics = self.fontMetrics()
        elided = ""
        for text in variants:
            # Judged on the text Qt would actually paint, not on a width estimate.
            elided = metrics.elidedText(text, QtCore.Qt.ElideRight, width)
            if not must or must in elided:
                break
        if elided != QtWidgets.QLabel.text(self):
            QtWidgets.QLabel.setText(self, elided)


class _NoWidthFloor(QtWidgets.QFrame):
    """A row container that keeps its HEIGHT minimum but demands no width.

    A row of fixed-width buttons otherwise floors every dock above it (``qSmartMinSize``);
    the Results dock sits under the trace, so its floor would floor the signal viewer.
    Here a too-narrow dock clips the row's right end instead."""

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 (Qt override)
        return QtCore.QSize(0, super().minimumSizeHint().height())


class _CompactTabStyle(QtWidgets.QProxyStyle):
    """The application's style with less vertical tab padding. Fusion's document-mode
    tabs are 36 px at the 13 pt reference look, a whole table row of the Results dock.
    Shrinking the tab's size hint instead clips descenders: the text rect keeps the
    style's padding, so the padding itself is what has to change."""

    def pixelMetric(self, metric, option=None, widget=None) -> int:  # noqa: N802
        if metric == QtWidgets.QStyle.PM_TabBarTabVSpace:
            return 6
        return super().pixelMetric(metric, option, widget)


class _StaleBanner(QtWidgets.QFrame):
    """The amber status line shown when a stored result no longer matches the live settings.

    ONE LINE, IN A RESERVED SLOT. It lives in the Results panel's second header row, which
    has a fixed height whether the line is up or not (the grey event-count summary holds the
    slot otherwise), so a staleness flip moves no pixel of the table, the tabs or the
    Inspector. The line is ``⚠ <short verdict>``, the action button and Details; the FULL
    sentence (``message()``, unchanged — the docs quote it) is in the Details popup, and in
    the line's tooltip.

    TWO stamps can go stale, and they want DIFFERENT repairs, so the banner carries
    one action button whose label and meaning are set with the message:

    * the ``calibration_fingerprint`` -- the gain/offset moved, so the whole
      detection has to run again ("Re-run");
    * the ``baseline_fingerprint`` -- the open-pore estimator moved, so the
      amplitudes have to be measured again but the events themselves, and every
      hand curation on them, must survive ("Re-measure depths").

    A single hard-wired handler was fine while there was one stamp. With two it
    would silently re-DETECT for a baseline change -- replacing the event table,
    and with it every accept/reject the owner had made -- which is precisely the
    outcome §4.2.3 exists to prevent. So the button emits an intent and the panel
    dispatches on the reason it last showed.

    THE BUTTON IS GATED, AND THE GATE IS SHOWN. The panel's Detect / ML / probe buttons
    take the detection gate through `AnalysisPanel._regate`; this button used to take
    nothing, so after the reverse "Treat this channel as: voltage" override the Detect
    button greyed out with the override named while the banner above it kept a live
    "Re-run" whose click landed on `_run_detection`'s silent gate return -- no run, no
    status line, banner unchanged (sweep-7 fix-up D2, measured on the owner's -1000 mV
    ABF). And a stored run whose notch list the box would refuse (S7-NOTCH1's replay
    guard) was refused on every press with advice -- "fix the list on the Preprocess
    tab" -- that this button can never take, because Re-run replays the result's STORED
    dict, never the box (CW-1). `set_action_gate` is the one door the panel's resolver
    (`AnalysisPanel._stale_action_refusal`) pushes through: the button is disabled and
    the reason is printed ON THE LINE, after the verdict ("· Re-run unavailable: ..."),
    the way the Detect button's gate label prints its own. The reason therefore STARTS on
    screen before any click and is never only in a tooltip; on a narrow dock the line
    elides, and the full refusal is one click away in Details (``_why``).

    THE LINE NAMES ONE INPUT; DETAILS LISTS THEM ALL. The verdict keeps its order of
    precedence -- rate, then calibration, then the estimator -- so a table stale on two
    counts named only the first, and a re-run that repaired it left the second to be found
    afterwards. The third label in the pane (``_inputs``) lists every input the table was
    made with, each judged on its own (``analysis.lineage``), as made → now, with the action
    that repairs it. The panel hands it a source (:meth:`set_inputs_source`) and the list is
    read again each time the pane opens: a chain or threshold edit does not re-judge the
    line, and the list must not describe the form as it stood before it.
    """

    actionRequested = QtCore.Signal(str)   # one of _STALE_* below
    #: The line was explicitly shown (True) or hidden (False). Its host swaps the slot's
    #: other occupant (the grey summary) on it, so the slot is never empty or doubled.
    shownChanged = QtCore.Signal(bool)

    def __init__(self, on_action, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("staleNotice")
        self.setStyleSheet(
            "QFrame#staleNotice{background:#5a3d00; border:1px solid #7a5510;"
            " border-radius:4px;}"
            "QLabel{border:none; color:#ffd479;}")
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(6, 0, 2, 0)
        lay.setSpacing(4)
        self._summary = _StaleLineLabel()
        lay.addWidget(self._summary, 1)
        self._kind = _STALE_CALIBRATION
        self._verdict = ""
        self._refusal = ""
        self._btn = QtWidgets.QPushButton("Re-run")
        self._btn.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self._btn.clicked.connect(lambda: self.actionRequested.emit(self._kind))
        self.actionRequested.connect(on_action)
        lay.addWidget(self._btn)
        # A plain clicked -> popup(), never setMenu/InstantPopup: QToolButton's own popup
        # runs a C++ QMenu::exec that nothing can interrupt.
        self._details = QtWidgets.QToolButton()
        self._details.setText("Details")
        self._details.setFocusPolicy(QtCore.Qt.StrongFocus)
        self._details.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self._details.setToolTip("Show the full sentence: what changed and what the button does.")
        self._details.clicked.connect(self._open_details)
        lay.addWidget(self._details)
        # The popup is built ONCE and kept; it is never read back through .menu().
        self._details_menu = QtWidgets.QMenu(self)
        pane = QtWidgets.QFrame()
        pane_lay = QtWidgets.QVBoxLayout(pane)
        pane_lay.setContentsMargins(10, 8, 10, 8)
        pane_lay.setSpacing(6)
        self._label = QtWidgets.QLabel()
        # The sentence the docs quote, verbatim, and the full refusal under it.
        self._why = QtWidgets.QLabel()
        # ...and, last, every input the table was made with (see the class docstring).
        self._inputs = QtWidgets.QLabel()
        for label in (self._label, self._why, self._inputs):
            label.setTextFormat(QtCore.Qt.PlainText)
            label.setWordWrap(True)
            label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            label.setFixedWidth(420)
            pane_lay.addWidget(label)
        self._why.setVisible(False)
        self._inputs.setVisible(False)
        self._inputs_source = None
        self._details_action = QtWidgets.QWidgetAction(self._details_menu)
        self._details_action.setDefaultWidget(pane)
        self._details_menu.addAction(self._details_action)
        self._details_pane = pane
        # LAST: the setVisible override below touches the menu.
        self.setVisible(False)

    def setVisible(self, visible: bool) -> None:  # noqa: N802 (Qt override)
        was_shown = not self.isHidden()
        super().setVisible(visible)
        menu = getattr(self, "_details_menu", None)
        if menu is not None and not visible:
            menu.hide()
        if was_shown != (not self.isHidden()):
            self.shownChanged.emit(not self.isHidden())

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 (Qt override)
        return QtCore.QSize(0, super().minimumSizeHint().height())

    def fit_height(self, height: int) -> None:
        """Make the line ``height`` tall: the buttons give up vertical padding, not text,
        so the status line costs no more height than the toolbar row above it."""
        border = max(0, self.sizeHint().height() - self.layout().sizeHint().height())
        for button in (self._btn, self._details):
            button.setFixedHeight(max(1, int(height) - border))

    def _open_details(self) -> None:
        self.refresh_inputs()
        self._details_pane.adjustSize()
        # A QMenu keeps the height of its first open. Taking the action out and putting it
        # back makes it measure the pane again, so a list that grew is not cut off.
        self._details_menu.removeAction(self._details_action)
        self._details_menu.addAction(self._details_action)
        self._details_menu.popup(
            self._details.mapToGlobal(QtCore.QPoint(0, self._details.height())))

    def set_inputs_source(self, source) -> None:
        """``source() -> str``: the list of inputs Details shows under the sentence, ``""``
        for none. Read by :meth:`refresh_inputs`."""
        self._inputs_source = source

    def refresh_inputs(self) -> None:
        """Read the list of inputs from its source onto the pane; an empty list hides it."""
        try:
            text = str(self._inputs_source() or "") if self._inputs_source is not None else ""
        except Exception:  # noqa: BLE001 — the list under the line must never take the line down
            text = ""
        self._inputs.setText(text)
        self._inputs.setVisible(bool(text))

    def inputs_text(self) -> str:
        """The list of inputs Details shows under the sentence (tests read this)."""
        return self._inputs.text()

    def show_message(self, text: str, kind: str = _STALE_CALIBRATION,
                     action_label: str = "Re-run", summary: str | None = None) -> None:
        self._label.setText(text)
        self._kind = str(kind)
        self._verdict = "⚠ " + (summary or _STALE_SUMMARIES.get(self._kind, "Results stale"))
        self._btn.setText(action_label)
        # A fresh message starts with the action offered; the panel pushes the gate's
        # real answer right after (`_judge_staleness` -> `_sync_stale_action`).
        self.set_action_gate(True)
        self.setVisible(True)

    def set_action_gate(self, ok: bool, why: str = "") -> None:
        """Enable the offered action, or disable it and say why -- on the line, in
        Details AND in the button's tooltip. ``why`` is the panel's sentence (the
        detection gate's reason, or the replay refusal); this only frames it with the
        action's own label so "Re-run is unavailable: ..." reads about the button beside
        it."""
        ok = bool(ok)
        self._btn.setEnabled(ok)
        if ok:
            self._btn.setToolTip(_STALE_ACTION_TIPS.get(self._kind, ""))
            self._refusal = ""
            self._why.clear()
            self._why.setVisible(False)
        else:
            self._refusal = str(why)
            text = f"{self._btn.text()} is unavailable: {why}"
            self._btn.setToolTip(text)
            self._why.setText(text)
            self._why.setVisible(True)
        self._sync_line()

    def _sync_line(self) -> None:
        tip = self._label.text()
        if self._btn.isEnabled():
            self._summary.set_line((self._verdict,))
        else:
            # Narrower variants give up the verdict word by word (it is in the tooltip and in
            # Details), then the action's name (it is on the greyed button beside the line),
            # then the ⚠ (the amber pill says it), never the refusal's opening words.
            action = self._btn.text()
            refusal = f"unavailable: {self._refusal}"
            head = self._verdict.split(" — ")[0]
            variants = [f"{self._verdict} · {action} {refusal}"]
            if head != self._verdict:
                variants.append(f"{head} · {action} {refusal}")
            variants += [f"{head} · {refusal}", f"⚠ {action} {refusal}", f"⚠ {refusal}",
                         refusal]
            self._summary.set_line(
                tuple(variants), must_show="unavailable: " + _opening_words(self._refusal))
            tip += "\n\n" + self._why.text()
        self._summary.setToolTip(tip)

    def action_refusal(self) -> str:
        """Why the action button is disabled, or ``""`` while it is offered (tests and
        the status line read this)."""
        return "" if self._btn.isEnabled() else self._why.text()

    @property
    def kind(self) -> str:
        """Which staleness the banner is currently reporting (tests read this)."""
        return self._kind

    def action_text(self) -> str:
        """The action button's label (tests read this)."""
        return self._btn.text()

    def message(self) -> str:
        return self._label.text()


class AnalysisPanel(QtWidgets.QWidget):
    """Detection params + run + results table + event navigation + staleness.

    The results half (status line, Events/Summary/Fits/Detector score, the event table) is one
    widget, ``_results_host``, which a host may take with :meth:`take_results_widget` and
    dock elsewhere; this panel keeps owning and wiring everything inside it.

    Two signals FORWARD the owned :class:`EventTable`'s row selection and curation
    so MainWindow can keep the standalone Event Inspector in sync WITHOUT reaching
    into the table (the panel stays the owner of the table + overlays):

        eventSelected(int): a table row was selected (event_id).
        eventAcceptanceChanged(int, bool): an event's accepted state changed.
        eventFlagChanged(int, str): an event gained the curator's own flag.
    """

    eventSelected = QtCore.Signal(int)
    eventAcceptanceChanged = QtCore.Signal(int, bool)
    #: The 'f' key on the event table added ``FLAG_CURATED`` to a row. Carries the row's
    #: FULL new flag set, because the cell is a set of reasons and the interesting fact is
    #: what it now says, not what was added to it.
    eventFlagChanged = QtCore.Signal(int, str)
    #: The table ON SCREEN was swapped for another stored detection of the same recording
    #: and channel -- by the Results dock's Table selector or by the Detection tab's detector
    #: combo (which can also leave no table at all: that detector has not run here). Nothing
    #: was written and the target did not change, so neither ``resultsChanged`` nor a
    #: retarget tells anyone. Carries nothing: the receiver reads :meth:`current_detection`.
    #: MainWindow (the sole wirer) re-feeds the surfaces that hold the frame (S8-XS1).
    resultSwitched = QtCore.Signal()
    #: A baseline re-measure / comparison refused, started, or finished. One token
    #: per outcome, so MainWindow (the sole wirer) can post ONE honest status line
    #: whether the job was launched from the menu or from the stale banner's button.
    #: Without it the banner's click could refuse in silence -- and a click that
    #: does nothing and says nothing is the failure mode this project has already
    #: ruled against for every gated button.
    baselineJobStatus = QtCore.Signal(str, str)   # token, human message
    #: A run this panel would have started, or an answer it received, that could not be
    #: used — and WHY, in one sentence for the status bar. MainWindow (the sole wirer)
    #: posts it. Two things travel here and both used to happen in total silence: a
    #: "Visible view" run whose target is not on screen, and a detection that came back
    #: for a load of the recording that no longer exists (it was closed and reopened while
    #: the detector ran). A discarded answer that says nothing is indistinguishable from a
    #: detector that found nothing.
    runRefused = QtCore.Signal(str)               # human message
    #: Why the last hand-add said no, when it said so itself ("" otherwise): MainWindow's
    #: generic "could not be added" line must not cover it.
    last_missed_refusal = ""
    #: A 'Merge all' finished (or was refused / dropped) — carrying its
    #: :class:`MergeReport`. That merge runs OFF-THREAD (it costs 3.3-8.7 s on the
    #: owner's recordings), so its outcome cannot be the return value of the click;
    #: MainWindow, the sole wirer, posts this with the same ``_post_merge_status`` it
    #: uses for the two synchronous merge entry points.
    mergeFinished = QtCore.Signal(object)         # MergeReport
    #: The shown result was just re-judged for staleness -- the badge set on the events
    #: table (``_table.stale_columns``) and the banner were (re)written, whether to a
    #: stale state or back to clean. Carries nothing: the receiver reads the tuple and
    #: the banner's sentence off this panel, so the SAME set reaches every surface.
    #: MainWindow (the sole wirer) pushes them onto the Event Gallery and the Event
    #: Inspector (S7-POP1): those two windows repeated a badged depth with no mark, and
    #: the Preprocess-knob and calibration paths into `_check_staleness` never reached a
    #: surface refresh -- the badge could move while the gallery sat on top of the banner.
    stalenessChanged = QtCore.Signal()
    #: A detection run is ABOUT to be started that will replace a stored event table, and
    #: whatever curation is on that table has to be recoverable when it lands.
    #:
    #: The panel does not (and must not) know :class:`~nanoscope.core.history.EventHistory`
    #: exists — MainWindow is the sole wirer of undo, exactly as it is of everything else —
    #: so this is the seam: MainWindow connects it to its own ``_checkpoint_everything``.
    #: Why BEFORE rather than relying on the checkpoint the arriving result triggers:
    #: ``checkpoint`` pushes the state it last COMMITTED, so an unannounced in-place
    #: curation edit (the class of door ``checkpoint_all`` exists to catch) would otherwise
    #: be skipped over and Ctrl+Z would restore the table as it stood BEFORE that curation.
    #: Free when nothing has changed, by the same contract that lets four redundant signals
    #: drive a checkpoint.
    willReplaceEvents = QtCore.Signal()
    #: Asks the host (MainWindow, the sole wirer) to show and raise the dock this panel's
    #: results surface lives in. Carries nothing: panels never touch docks.
    resultsRevealRequested = QtCore.Signal()
    #: The amber stale line was shown (True) or hidden (False), by ANY path — including a
    #: repoint to a recording with nothing to show, which re-judges nothing and so emits no
    #: ``stalenessChanged``. Lets the host say so while the Results dock is closed.
    staleLineShownChanged = QtCore.Signal(bool)
    #: The form-versus-detection chain verdict (:meth:`chain_status`) was re-judged.
    conditioningStateChanged = QtCore.Signal()
    #: A sentence for the status bar (protocol import/export, Copy as Python).
    statusMessage = QtCore.Signal(str)
    #: What the detection-threshold lines on the trace now show, or why there are none
    #: (`detection_thresholds_note`). Emitted when the toggle moves and whenever the
    #: sentence changes; ``""`` when the toggle is off.
    thresholdLinesChanged = QtCore.Signal(str)
    #: A hand-made event was filed: its ``event_id`` and the table's module id. The windows that
    #: show the table land on it quietly (no zoom, no pan), which `resultsChanged` cannot tell
    #: them to do.
    eventAdded = QtCore.Signal(int, str)
    #: Open the Signal Conditioning window on this stage key ("" = the current one).
    openSignalConditioningRequested = QtCore.Signal(str)
    openPreprocessRequested = QtCore.Signal(str)
    #: THE FORM HISTORY'S SIX SIGNALS (design §3.2-3.4, §5.2). The Detection, ML and
    #: Baseline forms are one set of widgets showing whichever event table is on screen,
    #: filed under :meth:`form_key`; MainWindow (the sole wirer) turns these into steps.
    #: A USER edit changed a form: a hand edit, a recall, a reset, a revert.
    formEdited = QtCore.Signal()
    #: The app wrote the forms itself (a seed, a draft put back, an undo, a clamp), so the
    #: result is adopted, never recorded. Once per write, when the writing guard closes.
    formWritten = QtCore.Signal()
    #: The key about to leave the screen, or whose form a landing is about to re-seed over a
    #: change made while the run worked: BEFORE anything changes the form.
    formLeaving = QtCore.Signal(object)
    #: ``(old_key, new_key)``, once the form for ``new_key`` is in place.
    formArrived = QtCore.Signal(object, object)
    #: A named user action just changed the form: the label its step goes by.
    formStepNamed = QtCore.Signal(str)
    #: The detector combo re-seeded the shared knobs of the form on screen, ``{key: (before,
    #: after)}``, announced while the form still reads as it stood before the combo moved.
    formReseeded = QtCore.Signal(object)

    def __init__(self, session: Session, controller: AnalysisController,
                 trace_view: TraceView, parent=None) -> None:
        super().__init__(parent)
        self._session = session
        self._controller = controller
        self._trace_view = trace_view

        self._sel: tuple[str, int] | None = None
        self._reference_preview_dialog = None  # see _finish_reference_preview
        self._baseline_view_timer = QtCore.QTimer(self)
        self._baseline_view_timer.setSingleShot(True)
        self._baseline_view_timer.setInterval(200)
        self._baseline_view_timer.timeout.connect(self._apply_baseline_views)
        self._baseline_conditioned_cache = None
        self._baseline_view_worker = BaselineViewWorker(self)
        self._baseline_view_worker.ready.connect(self._finish_baseline_view)
        self._baseline_view_worker.failed.connect(self._fail_baseline_view)
        self._baseline_view_identity = None
        self._baseline_view_drawn_for: tuple[Any, float | None] | None = None
        #: The (runnable, reason) last pushed to the owned panels by `_regate`, so a
        #: calibration edit that leaves the gate where it was pushes nothing.
        self._gate_shown: tuple[bool, str] | None = None
        self._overlay_ids: list[str] = []      # span overlays for the current result
        self._marker_id: str | None = None      # the single selected-event marker
        #: View > Show detection thresholds. OFF by default and not saved: a display
        #: preference for the table on screen, owned here because this panel owns that table.
        self._thresholds_shown = False
        self._threshold_note = ""
        #: ``(key, ThresholdTracks | message)`` for the last table reproduced, keyed on
        #: everything the rails depend on (`threshold_signal_key` plus the recording, its
        #: calibration and length) -- so a curation edit, which re-judges staleness, never
        #: rebuilds the baseline.
        self._threshold_cache: tuple[tuple, object] | None = None
        #: The key the rails now standing on the trace were drawn from, so a re-judge that
        #: changed nothing re-issues nothing.
        self._threshold_drawn_key: tuple | None = None
        #: View > ML confidence track: whether the user asked for the ML table's probability
        #: pane. A PREFERENCE, not a fact about a table -- it stands across table switches
        #: and recordings, and the pane is drawn only while an ML table is on screen
        #: (`_sync_confidence_track`). Off at every launch.
        self._confidence_shown = False
        #: event_id -> subpopulation id, or None. A VIEW of a finished report, installed by
        #: MainWindow (see set_subpop_labels); never read from, and never written to, the
        #: events frame.
        self._subpop_labels: dict[int, int] | None = None
        #: ``(doc_id, channel, frame) -> bool``, installed by MainWindow (see set_level_fit_check).
        self._level_fit_check = None
        self._selected_id: int | None = None    # event_id under the marker (for edit re-zoom)
        self._pending: str | None = None        # in-flight controller job kind
        self._fit_job = None
        #: The (doc_id, channel) the in-flight job was LAUNCHED on. A surrogate study runs
        #: off-thread for many seconds, and the user is free to select another recording while
        #: it does; without this the answer lands on whatever happens to be selected when it
        #: returns.
        self._pending_sel: tuple[str, int] | None = None
        #: Revision + target + calibration fingerprint + units + complete baseline
        #: recipe signature captured when the compact
        #: Baseline Correction comparison was launched.  A baseline fit can take
        #: long enough for a user to select another recording, recalibrate it, or
        #: edit the baseline controls; its graph must then be marked stale rather
        #: than presented as the current answer.
        self._baseline_workspace_job: tuple[
            int, tuple[str, int], tuple[Any, ...], str, tuple[Any, ...]
        ] | None = None
        self._baseline_workspace_revision = 0
        self._baseline_workspace_syncing = False
        self._baseline_workspace_runtime_signature: tuple[tuple[str, str], ...] | None = None
        #: What an in-flight 'Merge all' will be checked against when it lands:
        #: ``(doc_id, channel, module_id, n_before, window_s, event_ids, geometry,
        #: curation)``. See :meth:`_finish_merge_all`.
        self._merge_job: tuple[Any, ...] | None = None
        #: Surrogate-study state, keyed by (doc_id, channel) — NOT panel-global.
        #: ``_recovery`` holds each target's ``recovery_map`` frame (the eta(t) a dwell fit
        #: divides by) and ``_fdr`` each target's ``null_control`` dict (the false-positive
        #: rate on the readout). Both were single slots keyed by nothing, so selecting
        #: another recording silently carried them over: B's dwell fit ran with A's eta(t)
        #: and printed "measured eta(t) on [...]" as if it had been measured on B, and the
        #: FDR label kept showing A's percentage under B's name.
        self._recovery: dict[tuple[str, int], Any] = {}
        self._fdr: dict[tuple[str, int], dict] = {}
        #: THE STANDING "ACCEPTED OVER … FAILED HEALTH CHECKS" MARK, keyed by
        #: ``(doc_id, channel, rough_s, base_s)`` -> the ``(proposal, proposal_health)``
        #: that was refused and confirmed anyway.
        #:
        #: Per-target like ``_fdr`` / ``_recovery`` above, and per-VALUE as well, because
        #: that is precisely what `BaselinePanel` says the mark is: it stands "for as long
        #: as the form holds these numbers". Its own two clears are written for the LEAVING
        #: direction only (``set_recording`` on a target change, ``set_params`` on a seed),
        #: and navigating away and back re-seeds the very same condemned windows out of the
        #: stored detection's params — so the form held the numbers while the sentence
        #: written to say "these depths are not certifiable" had reverted to the panel's
        #: most reassuring one. Keying on the WINDOWS rather than on the click means the
        #: mark comes back exactly when they do and never otherwise: an edit, a Reset or a
        #: clean re-proposal moves the form off those values and the mark stays down.
        #: Written by `_remember_baseline_mark`, replayed by `_restore_baseline_mark`.
        self._baseline_marks: dict[
            tuple[str, int, float, float], tuple[BaselineProposal, Any]] = {}
        #: ``(target, proposal, health)`` currently ON OFFER. At most one exists — a
        #: proposal belongs to the recording it was measured on and
        #: `BaselinePanel.set_recording` drops it on every target change — and it is kept
        #: so an acceptance is remembered with the PROPOSAL-SCOPE health that condemned
        #: it, not with whatever health block happens to be on screen when the user clicks
        #: (a Detect between the probe and the Apply replaces it with a detection-scope
        #: one, and the two are not interchangeable: see `BaselinePanel.set_health`).
        self._baseline_offer: tuple[tuple[str, int], BaselineProposal, Any] | None = None
        #: One-entry memo for :meth:`_active_signal`'s conditioned trace: (key, array).
        self._cond_cache: tuple[tuple[Any, ...], np.ndarray] | None = None
        #: ``(doc_id, channel, module_id)`` an in-flight re-measure was launched for.
        #: Keyed by the RESULT, not by the selection: a re-measure takes seconds and a
        #: table installed under whichever detection happens to be shown when it lands
        #: would silently replace a different recording's events with these.
        self._remeasure_target: tuple[str, int, str] | None = None
        #: While a Re-measure's table lands, the key it lands on, else None. MainWindow names
        #: the undo step by it: with the estimator unchanged nothing in the result tells a
        #: Re-measure from a re-run that landed on the same rows.
        self.landing_remeasure: tuple[str, int, str] | None = None
        #: True while an Undo or a Redo puts a table back over a form without one that still has
        #: a change to undo (`MainWindow._write_detection_table`). That table is no first table:
        #: the draft of that form stays where it is.
        self.table_put_back = False

        #: Set by `_say_baseline`; `_on_remeasure_finished` uses it to guarantee
        #: exactly one terminal message per started job.
        self._baseline_said = False
        #: The last `EstimatorComparison` computed, for the status line and the tests.
        self._last_comparison: Any = None
        #: The curator-visible state of the table when an in-flight re-measure was
        #: dispatched, and the baseline params it is measuring with. Both are
        #: captured at dispatch because both can change under a job that takes
        #: seconds while the table stays live.
        self._remeasure_curation: Any = None
        self._remeasure_params: dict[str, Any] | None = None
        # Which detector's result is currently shown (Schmitt or Keras ML). Every
        # "fetch the current detection" read goes through this, so ML events use the
        # identical table/overlay/inspector/plot/export path as Schmitt events.
        self._active_detection: str = _MODULE_ID
        #: What the Detection tab's detector combo said the last time this panel looked.
        #: ``paramsChanged`` carries every knob on the tab, so this is how a change of
        #: DETECTOR is told from a change of threshold — see :meth:`_on_params_changed`.
        self._combo_detector: str = _MODULE_ID
        #: Re-entrancy guard for :meth:`_show_detector_choice`: showing the chosen
        #: detector's stored run re-seeds the form, which emits ``paramsChanged`` again.
        self._switching_detector = False
        #: Re-entrancy guard for the result selector above the shared event table. Unlike
        #: the detector form's combo (which can name only Schmitt/CUSUM), this selector
        #: names every stored EventSet, including ML and the derived reconciled table.
        self._switching_result = False
        #: The stored result the form was last SEEDED from. The form must agree with the
        #: table on screen (see :meth:`_seed_form_from`), and it already does whenever this
        #: is the result being shown — so a selection re-emitted for the same target and
        #: the same table has nothing to do, and doing it anyway is how a user's edits got
        #: thrown away (C24). A different object here means a genuinely different table:
        #: a project restore installing the saved run, a detector switch, a re-detection.
        self._seeded_from: AnalysisResult | None = None
        #: The table each channel shows, per (doc_id, channel): what the Table selector names.
        #: Written with ``_active_detection`` (:meth:`_set_active_detection`), so it follows the
        #: table on screen through every door that changes it (the selector, a newly installed
        #: run, Reconcile, the detector combo) and comes back with the channel and the project.
        #: A hand-made event is filed in the table on screen (:meth:`target_module_id`), the one
        #: Edit ▸ Undo walks back.
        self._chosen_table: dict[tuple[str, int], str] = {}
        #: Manual-table contracts already built, by `manual_events.contract_key`. A contract
        #: costs a whole-recording baseline, so it is built once per (recording, channel,
        #: rate, calibration, estimator) and reused by every add and by the selector.
        self._manual_contracts: dict[tuple[Any, ...], ManualContract] = {}
        #: One-entry memo of the float32 array a Manual table is measured on. The baseline
        #: memo is keyed on the IDENTITY of the array it is handed, so the contract and every
        #: row must be handed the same object.
        self._raw_cache: tuple[tuple[Any, ...], np.ndarray] | None = None
        #: ``(doc_id, channel, frozen EventSet)`` of an in-flight Manual rebuild: what the
        #: install compares the live table against, so a row added or curated while the job
        #: ran is not overwritten by a three-second-old view of it.
        self._manual_job: tuple[str, int, EventSet] | None = None
        #: Open-pore autocorrelation times already measured for a detector table, by
        #: (doc_id, channel, module_id, fs) and the run that made the table (its signal chain,
        #: estimator and run stamp): tau barely depends on the rows, and measuring it is a pass
        #: over the recording.
        self._tau_cache: dict[tuple[Any, ...], float] = {}
        #: ``(doc_id, channel, module_id)`` of a table the panel must keep on screen while it
        #: writes ANOTHER table (a copy into Manual): a write makes its table the shown one,
        #: and a copy is not a request to move.
        self._hold_shown: tuple[str, int, str] | None = None
        #: "Suggest settings…" (see :meth:`_on_suggest_requested`): its window, built on the first
        #: press; the launch of the job in flight (what the answer is judged against when it lands);
        #: what the result on screen was measured for (`_suggest_signature`), and what the form
        #: held once its values were taken; whether a result landed while the window was closed;
        #: the document the window is about; the write in progress ("Use these values" moves the
        #: form on purpose); the last refusal sentence said.
        self._suggest_dialog = None
        self._suggest_job: _SuggestLaunch | None = None
        self._suggest_measured_for: tuple | None = None
        self._suggest_taken_for: tuple | None = None
        self._suggest_unseen = False
        self._suggest_doc: str | None = None
        self._suggest_applying = False
        self._last_refusal = ""

        self._build_ui()
        self._wire_session()
        self._wire_trace_view()
        self._wire_controller()
        self._init_conditioning()
        self._init_form_history()
        self._init_suggest_settings()
        self._show_empty()

    # -- construction ----------------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        self._title = _ElidedLabel("No channel selected")
        self._title.setStyleSheet("font-weight:600; font-size:13px;")
        # One line over the tabs. It names the channel detection runs on; over the Recording
        # page, where any channel can be calibrated, it names the file instead.
        self._recording_title = _ElidedLabel("")
        self._recording_title.setStyleSheet("font-weight:600; font-size:13px;")
        self._recording_title.hide()
        root.addWidget(self._title)
        root.addWidget(self._recording_title)

        # Built here, laid out in the results surface's status line below.
        self._stale = _StaleBanner(self._on_stale_action)
        self._stale.set_inputs_source(self._stale_inputs_text)

        self._detection = DetectionPanel()
        #: The form's Direction and direction vote when last looked at (``_on_params_changed``).
        self._form_direction = self._direction_of(self._detection.params())
        #: What the Detection tab's "measured" polarity line reads before anything has been
        #: measured, taken from the widget itself instead of re-typed here so the two files
        #: cannot drift apart. It is what that line must read again the moment this panel is
        #: pointed at a recording with no measurement of its own — see
        #: :meth:`_show_polarity_evidence`, which is where both halves of that readout live.
        self._polarity_unmeasured = self._detection.polarity_readout.text()
        self._stats = StatsPanel()
        # Scores the DETECTOR against the user's curation of the current detection
        # (matched / spurious / missed + precision / recall / F1). Sits with the summary.
        self._score = ScorePanel()
        # Post-detection sub-event merge (a curation-style edit): its two buttons emit
        # intent only; MainWindow (the sole wirer) routes them onto the active detection
        # via this panel's merge_* engine methods. Gated on there being a detection.
        self._result_selector = QtWidgets.QComboBox()
        self._result_selector.setObjectName("eventResultSelector")
        self._result_selector.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._result_selector.setMinimumContentsLength(12)
        # The first thing in the Results toolbar to give way on a narrow dock: its popup
        # keeps the full item text, so the closed box may elide down to this minimum while
        # the buttons beside it stay whole.
        self._result_selector.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        self._result_selector.setMinimumWidth(96)
        self._result_selector.setToolTip(
            "Choose which stored detector result is shown below. Switching only changes "
            "the view; every source table and its curation stays stored."
        )
        self._merge = MergePanel(table_selector=self._result_selector)
        self._table = EventTable()
        # The manual event-measurement tool (cursor selection + live stats + saveable
        # table). AnalysisPanel OWNS it and hands it the SAME shared TraceView it got,
        # so the Measure region lands on the real panes; it talks only to Session +
        # that TraceView, never to the sibling panels above it.
        self._measure = MeasurePanel(self._session, self._trace_view)

        # The measure tool is the FOURTH mode tab, beside Preprocess / Detection / ML
        # detector: all four are ways of producing (or measuring) the events that land in
        # the ONE shared event table below, so they belong in one tab strip rather than
        # with the tool buried at the bottom of a scroll under the table. This panel still
        # owns the widget — DetectionPanel only hosts the page (it never wires it), and
        # every signal below is connected here exactly as before.
        #
        # It is wrapped in a scroll area first, and that is load-bearing, not cosmetic: its
        # un-wrappable button row ("Measure event (cursors)" + "Snap to view" + "Snap to
        # selected event") has a hard 438 px layout minimum, a tab widget's minimum width is
        # the MAX of its pages', and that number propagates straight into
        # QDockWidget::minimumSize() — the bound QDockAreaLayout refuses to drag a separator
        # past. Unwrapped, it pinned the Inspector at ~458 px and the signal viewer could
        # never be made wider. Wrapped, the panel keeps its natural width and a narrow dock
        # simply scrolls it horizontally.
        measure_scroll = _scroll_wrap(self._measure)
        self._detection.set_measure_widget(measure_scroll)

        # The open-pore baseline controls, owned here for exactly the reasons
        # MeasurePanel is: the widget must reach an off-thread job and this panel is
        # the only launcher of analysis jobs, while ``panels.py`` imports no sibling
        # gui module and must stay that way. DetectionPanel only HOSTS the page.
        self._baseline = BaselinePanel()
        self._baseline_workspace = BaselineCorrectionWorkspace(
            self._baseline,
            method_choices=self._detection.baseline_drift_method_choices(),
        )
        self._detection.set_baseline_widget(self._baseline_workspace)
        # "Show on trace" on the Signal page is the baseline panel's own box, seen from there.
        self._detection.baselineOverlayRequested.connect(self._baseline.show_track.setChecked)
        self._baseline.show_track.toggled.connect(self._detection.set_baseline_overlay_shown)
        self._baseline.viewStatusChanged.connect(self._detection.set_baseline_view_note)
        self._detection.detectorPicked.connect(self._on_detector_picked)
        # Opening Analysis starts on the baseline workspace rather than leaving its
        # familiar overlay/residual controls hidden behind the Preprocess-section
        # switcher.  Signal-chain controls remain one explicit selection away.
        # This is especially important in a compact Inspector, where an invisible
        # overlay checkbox is indistinguishable from a feature that no longer exists.
        self._detection.show_open_pore_baseline()

        # THE RESULTS SURFACE. Settings and results are separate surfaces: the parameter
        # forms keep the Inspector's full height, and everything a run produced lives in
        # `_results_host`, which MainWindow docks under the trace (`take_results_widget`).
        # A standalone panel keeps it inline below the forms. This panel owns every
        # widget, signal and slot in it either way.
        #
        # Two header rows of FIXED height, then the tabs. Nothing in the header appears,
        # disappears or changes height on a staleness flip, a gate change or an edit:
        #   1. resultsToolbar: Table [selector] [Columns…] [Merge…] constants… [⚠ n advisories]
        #   2. resultsStatusLine: the grey event count, OR the amber stale line, one slot.
        self._results_present = False
        self._results_host = QtWidgets.QWidget()
        self._results_host.setObjectName("resultsSurface")
        results_layout = QtWidgets.QVBoxLayout(self._results_host)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.setSpacing(2)

        self._results_toolbar = _NoWidthFloor()
        self._results_toolbar.setObjectName("resultsToolbar")
        toolbar = QtWidgets.QHBoxLayout(self._results_toolbar)
        # Tight: at 1280x800 the 13 pt row is within a few px of the dock's width.
        toolbar.setContentsMargins(2, 0, 2, 0)
        toolbar.setSpacing(4)
        toolbar.addWidget(QtWidgets.QLabel("Table"))
        toolbar.addWidget(self._result_selector)
        self._table.column_toolbar.removeWidget(self._table.columns_button)
        toolbar.addWidget(self._table.columns_button)
        self.merge_toggle = QtWidgets.QToolButton()
        self.merge_toggle.setObjectName("mergeToggle")
        self.merge_toggle.setText("Merge…")
        self.merge_toggle.setCheckable(True)
        self.merge_toggle.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.merge_toggle.setToolTip(
            "Show the Merge sub-events controls above the event table: stitch fragments "
            "within a time window (Merge all) or inside the Measure selection.")
        # ON must read from across the screen, on any tab: Fusion's own checked shade is
        # 7/255 off the unchecked one. (The size hint is the same checked or not.)
        self.merge_toggle.setStyleSheet(
            "QToolButton#mergeToggle:checked { background:#1d3a47;"
            " border:1px solid #4FC3F7; border-radius:4px; }")
        toolbar.addWidget(self.merge_toggle)
        # The table's constant columns, said once, in the toolbar's free run instead of a
        # caption row above the table (which cost the dock a table row). Ignored width: it
        # only takes what the buttons leave, and its tooltip carries the whole text.
        constants = self._table.constants_label
        self._table.layout().removeWidget(constants)
        constants.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        toolbar.addWidget(constants, 1)
        toolbar.addStretch(0)
        # The "⚠ Chain changed" chip leaves the table's own toolbar row (emptied above) for
        # this one. This row has no width to spare at 1280x800, so here the chip gives up its
        # slot while hidden and, shown, takes only what the buttons leave (shared 3:1 with the
        # constants label, eliding down to "⚠…"; its tooltip and menu carry the whole notice).
        # Columns…, Merge… and the advisories link are never squeezed by it.
        chip = self._table.notice_chip
        self._table.column_toolbar.removeWidget(chip)
        policy = chip.sizePolicy()
        policy.setHorizontalPolicy(QtWidgets.QSizePolicy.Ignored)
        policy.setRetainSizeWhenHidden(False)
        chip.setSizePolicy(policy)
        toolbar.addWidget(chip, 3)
        self._result_notice = QtWidgets.QLabel()
        self._result_notice.setWordWrap(False)
        self._result_notice.setTextFormat(QtCore.Qt.RichText)
        self._result_notice.setOpenExternalLinks(False)
        self._result_notice.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self._result_notice.linkActivated.connect(lambda _link: self.show_result_summary())
        self._result_notice.hide()
        toolbar.addWidget(self._result_notice)
        self._results_toolbar.setFixedHeight(max(
            self._result_selector.sizeHint().height(),
            self._table.columns_button.sizeHint().height(),
            self.merge_toggle.sizeHint().height()))
        results_layout.addWidget(self._results_toolbar)

        self._results_status = _NoWidthFloor()
        self._results_status.setObjectName("resultsStatusLine")
        status = QtWidgets.QHBoxLayout(self._results_status)
        status.setContentsMargins(0, 0, 0, 0)
        status.setSpacing(0)
        self._results_summary = _ElidedLabel(_RESULTS_EMPTY_TEXT)
        self._results_summary.setStyleSheet("color:#8b9199;")
        status.addWidget(self._results_summary, 1)
        status.addWidget(self._stale, 1)
        self._stale.shownChanged.connect(self._on_stale_shown)
        row_height = self._results_toolbar.maximumHeight()
        self._stale.fit_height(row_height)
        self._results_status.setFixedHeight(max(
            row_height, self._results_summary.sizeHint().height()))
        results_layout.addWidget(self._results_status)

        self.results_tabs = QtWidgets.QTabWidget()
        tab_bar = self.results_tabs.tabBar()
        # Parented to the bar, so it lives exactly as long as the bar that uses it.
        tab_style = _CompactTabStyle(QtWidgets.QApplication.style().name())
        tab_style.setParent(tab_bar)
        tab_bar.setStyle(tab_style)
        self.results_tabs.setDocumentMode(True)
        self.results_tabs.setElideMode(QtCore.Qt.ElideRight)
        # An explicit 0 is ignored by qSmartMinSize; 1 px is how "no floor" is spelled.
        self.results_tabs.setMinimumSize(1, 1)
        results_layout.addWidget(self.results_tabs, 1)

        events_page = QtWidgets.QWidget()
        event_layout = QtWidgets.QVBoxLayout(events_page)
        event_layout.setContentsMargins(0, 0, 0, 0)
        event_layout.setSpacing(4)
        merge_host = QtWidgets.QWidget()
        merge_layout = QtWidgets.QVBoxLayout(merge_host)
        merge_layout.setContentsMargins(0, 0, 0, 0)
        merge_layout.addWidget(self._merge)
        from .inspector_widgets import InspectorScrollArea
        merge_scroll = _scroll_wrap(merge_host)
        _pin_scroll_height(merge_scroll, merge_host)
        # Shown above the table only while Merge… is checked; it takes its height from the
        # table, which is the deliberate cost of a deliberate toggle. It keeps its whole
        # height: the page scrolls instead (below), so this floor never reaches the dock.
        merge_scroll.setMinimumHeight(merge_scroll.maximumHeight())
        merge_scroll.setVisible(False)
        self._merge_scroll = merge_scroll
        self.merge_toggle.toggled.connect(self._set_merge_shown)
        event_layout.addWidget(merge_scroll)
        # The selector lives in the Results toolbar, so the merge group's own caption for
        # it is redundant.
        for label in self._merge.findChildren(QtWidgets.QLabel):
            if label.text() == 'Table':
                label.hide()
        # Compact rows: 24 px on the Mac (13 pt is 13 px at its 72 dpi, line height 16),
        # 28 at the offscreen 96 dpi reference; Fusion's are 30 there. One line to revert.
        view = self._table.view
        rows = view.verticalHeader()
        rows.setMinimumSectionSize(1)
        rows.setDefaultSectionSize(max(20, view.fontMetrics().height() + 8))
        # Never painted squeezed: below header + one row + scrollbar the page scrolls.
        view.setMinimumHeight(
            view.horizontalHeader().sizeHint().height() + rows.defaultSectionSize()
            + view.horizontalScrollBar().sizeHint().height() + 2 * view.frameWidth())
        event_layout.addWidget(self._table, 1)
        # A short dock (dragged down, or Merge… open at the default height) CLIPS the page
        # behind a scrollbar instead of compressing the table's captions into its header.
        # The dock keeps no height floor: the tab widget's own minimum is 1 px.
        events_scroll = QtWidgets.QScrollArea()
        events_scroll.setObjectName("eventsPage")
        events_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        events_scroll.setWidgetResizable(True)
        events_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        events_scroll.setFocusPolicy(QtCore.Qt.NoFocus)
        events_scroll.setWidget(events_page)
        self._events_page = events_page
        self.results_tabs.addTab(events_scroll, "Events")
        self.results_tabs.addTab(InspectorScrollArea(self._stats), "Summary")
        self.results_tabs.addTab(InspectorScrollArea(self._stats.fits_page), "Fits")
        self.results_tabs.addTab(InspectorScrollArea(self._score), "Detector score")
        for index, tip in enumerate((
                "The event table: one row per event, curated with the checkbox or a/r/f. "
                "On the trace, a dashed edge is a boundary moved by hand (an Event Inspector "
                "mask drag or a merge) and dotted edges mark an event drawn by hand; "
                "unmarked edges are where the detector put them. A table saved before the "
                "detector's own bounds were recorded can mark only hand-drawn events and "
                "merges that took one in.",
                "Counts, rates and distributions of this table, with its advisories.",
                "Dwell and depth fits of the accepted events of the table shown. A fit "
                "made on another table, or before this one changed, is not shown.",
                "How the detector scores against your curation.")):
            self.results_tabs.setTabToolTip(index, tip)
        root.addWidget(self._detection, 1)
        root.addWidget(self._results_host, 1)
        self._sync_results_presence(False)

        # -- panel signals ---------------------------------------------------------------------
        self._detection.detectRequested.connect(self._on_detect_requested)
        self._detection.sweepRequested.connect(self._on_sweep_requested)
        self._detection.nullControlRequested.connect(self._on_null_requested)
        self._detection.recoveryRequested.connect(self._on_recovery_requested)
        self._detection.suggestRequested.connect(self._on_suggest_requested)
        self._detection.paramsChanged.connect(self._on_params_changed)
        self._detection.previewFilterToggled.connect(self._on_preview_toggled)
        self._detection.mlDetectRequested.connect(self._on_ml_detect_requested)
        self._result_selector.currentIndexChanged.connect(self._show_result_choice)
        # The notch-line flood guard (see _ML_NOTCH_MAX_LINES). The box itself lives on the
        # DetectionPanel, but the DetectionPanel deliberately wires nothing and launches
        # nothing — this panel is the single launcher of analysis jobs, so the bound on what
        # a config may commit a run to is enforced here, at the same seam that starts the
        # runs. Two layers, both honest: the commit-time guard below refuses an over-cap
        # EDIT the moment it is committed (editingFinished — the panel's own
        # commit-on-finish idiom) and restores the box, and _launch_ml refuses an over-cap
        # RUN however its params arrived (a stored result replayed by the stale banner's
        # Re-run, a programmatic caller), so no path around the box exists.
        #: The last committed "notch lines" text that was UNDER the cap — what an over-cap
        #: commit is rolled back to, so a refusal never leaves the box holding a config
        #: the refusal just said may not run (two surfaces disagreeing). Seeded from the
        #: widget's initial (preset) text; tracked on textChanged so preset loads and
        #: set_ml_params replays keep it current without needing a commit of their own.
        self._ml_notch_ok_text: str = self._detection.ml_notch_freqs.text()
        self._ml_notch_reverting = False   # re-entrancy guard: the rollback below re-commits
        self._detection.ml_notch_freqs.textChanged.connect(self._on_ml_notch_text_changed)
        self._detection.ml_notch_freqs.editingFinished.connect(self._on_ml_notch_committed)
        # The SIBLING box on the Preprocess tab (S7-NOTCH1). The DetectionPanel refuses an
        # over-cap or illegal list itself (its `_commit_notch_lines`: rollback + the orange
        # note under the box) because it owns that widget; what it cannot do is reach the
        # status bar, and the ML box's refusal does (through ``runRefused``, above). Same
        # sentence on both surfaces. The latch on ``textEdited`` -- user edits only, never
        # the panel's own rollback ``setText`` -- is what makes the forward fire once per
        # refused EDIT: a Tab out of the untouched, rolled-back box re-commits legally and
        # keeps the standing note (by the DetectionPanel's design) but must not re-post it.
        self._notch_lines_edited = False
        self._detection.notch_freqs.textEdited.connect(self._on_notch_lines_edited)
        self._detection.notch_freqs.editingFinished.connect(self._on_notch_lines_committed)
        self._stats.fitRequested.connect(self._on_fit_requested)
        self._table.eventSelected.connect(self._on_event_selected)
        self._table.eventSelected.connect(self.eventSelected)   # forward for the Event Inspector
        # A curation edit (table checkbox, table keyboard, or a routed Event Inspector decision on
        # the shared df) refreshes the summary AND the span overlays, then forwards for the inspector.
        self._table.acceptanceChanged.connect(self._on_acceptance_changed)
        self._table.acceptanceChanged.connect(self.eventAcceptanceChanged)
        # The 'f' key writes the curator's own token into the shared frame. It is a
        # mutation of the event table exactly as an accept/reject is, so it announces
        # itself the same way — otherwise the only thing that would notice is the
        # history's next comparison, and the dirty flag would wait for it.
        self._table.flagChanged.connect(self.eventFlagChanged)
        # The Measure tab asks this panel what an event under its cursors would be: the table it
        # goes to, the signal that table measures on, and the row it would store.
        self._measure.set_basis_provider(self.preview_hand_row)
        # The baseline controls emit intent only; this panel runs the probe off-thread
        # (the whole job -- conditioning + probe + health pass -- measured 2 s on the
        # owner's 3 M-sample recording and 6 s on 9 M samples; see _on_probe_requested)
        # and pushes the proposal back. Nothing is applied without the user's
        # confirming click.
        self._baseline.probeRequested.connect(self._on_probe_requested)
        # ...and a change to those controls re-judges the detection on screen at
        # once. Without this the estimator can be replaced while a table measured by
        # the old one is displayed, with nothing saying so until the next selection
        # change -- the silent 15x the whole migration exists to make impossible.
        self._baseline.paramsChanged.connect(self._on_baseline_params_changed)
        self._baseline.addReferenceSelectionRequested.connect(self._add_open_pore_selection)
        self._baseline.referencePreviewRequested.connect(self._on_reference_preview_requested)
        # ...and the two VIEW boxes, which ask for a drawing rather than a measurement.
        # Both land on one slot because the two compose into ONE picture (a subtracted
        # trace with its own rail on it is a flat line at zero), and the panel emits both
        # on either box for exactly that reason.
        self._baseline.showBaselineToggled.connect(self._on_baseline_view_changed)
        self._baseline.subtractBaselineToggled.connect(self._on_baseline_view_changed)
        # The workspace is a presentation/co-ordination layer only.  It emits a
        # user's intent; the legacy BaselinePanel remains the owner of I0 settings,
        # DetectionPanel remains the owner of the runtime detrend parameters, and
        # this AnalysisPanel remains the only launcher of a background calculation.
        self._baseline_workspace.refreshRequested.connect(self._on_baseline_workspace_refresh)
        self._baseline_workspace.exportRequested.connect(self._on_baseline_workspace_export)
        self._baseline_workspace.advancedRequested.connect(
            self._detection.show_baseline_drift)
        self._baseline_workspace.runtimeEnabledRequested.connect(
            self._on_baseline_workspace_runtime_enabled)
        self._baseline_workspace.runtimeMethodRequested.connect(
            self._on_baseline_workspace_runtime_method)
        self._baseline_workspace.modeChanged.connect(self._on_baseline_workspace_mode_changed)
        self._baseline_workspace.recipeChanged.connect(self._on_background_recipe_changed)
        self._baseline_workspace.referenceEditRequested.connect(
            lambda: self.openPreprocessRequested.emit("reference"))
        self._session.documentOpened.connect(self._refresh_background_sources)
        self._session.documentClosed.connect(self._refresh_background_sources)
        self._session.calibrationChanged.connect(self._refresh_background_sources)
        self._session.sampleRateChanged.connect(self._refresh_background_sources)
        self._sync_baseline_workspace()

    def _wire_session(self) -> None:
        self._session.resultsChanged.connect(self._on_results_changed)
        self._session.calibrationChanged.connect(self._on_calibration_changed)
        self._session.sampleRateChanged.connect(self._on_sample_rate_changed)
        self._session.documentClosed.connect(self._on_document_closed)

    def _wire_trace_view(self) -> None:
        """The plot tells this panel what became of the preview curve it asked for.

        The panel owns the REQUEST (the checkbox) and the error line; the view owns the
        CURVE, and it is the view that destroys and re-applies the curve on gestures this
        panel never hears — View ▸ Stacked/Overlay and every channel show/hide both land
        on `TraceView.rebuild`. So the one fact the two must agree on ("is the processed
        trace actually on the plot?") travels on one signal, and this is the only place it
        is subscribed to.
        """
        self._trace_view.sigFilterPreviewChanged.connect(self._on_preview_state_changed)

    def _wire_controller(self) -> None:
        # The controller is shared; only THIS panel launches analysis jobs, so every
        # terminal signal here is ours. failed/cancelled are surfaced by MainWindow's
        # status chrome; the panel just resets its own pending state + handles results.
        self._controller.finished.connect(self._on_controller_finished)
        self._controller.failed.connect(self._on_controller_failed)
        self._controller.cancelled.connect(self._on_controller_cancelled)
        # A job the controller REPLACES reports none of the three above (abort() emits nothing),
        # so what this panel recorded about it is forgotten on the controller's own say-so.
        self._controller.replaced.connect(self._on_controller_replaced)
        # The last sentence a refusal said, from either door (this panel's `runRefused`, the run
        # gate's `refused`): "Suggest settings" shows the same words in its own window.
        self.runRefused.connect(self._remember_refusal)
        self._controller.refused.connect(self._remember_refusal)

    def _remember_refusal(self, sentence: str) -> None:
        self._last_refusal = str(sentence)

    # -- selection -------------------------------------------------------------------------------
    def set_selection(self, doc_id: str, channel: int) -> None:
        """Pushed in by MainWindow. Repoints the panel at (doc_id, channel), gates the
        detector honestly, and loads any stored result for it.

        Detection is inherently a CURRENT-channel operation, so the panel STICKS to the document's
        current channel: selecting the voltage channel (e.g. to calibrate it) must not abandon the
        analyte channel and grey out Detect. Only if the user explicitly selects a current channel do
        we honour that exact channel (supports a rig with more than one).

        RE-POINTING AT THE TARGET ALREADY SHOWN IS NAVIGATION, AND NAVIGATION COSTS NOTHING.
        This method drops overlays, clears the marker and — through
        :meth:`_load_stored_detection` — RE-SEEDS the whole form from the stored run. All of
        that is right when the target changes and wrong when it does not, because the second
        half silently discards whatever the user has dialled in since. Measured: edit ``k_in``
        5.0 -> 7.0, then click the VOLTAGE row of the same recording (which resolves back to
        this same current channel, deliberately) and ``k_in`` was 5.0 again, the whole
        preprocessing chain re-applied, with no prompt and nothing in the status bar.

        The identity used is ``doc_id``, which is per-LOAD (see :mod:`nanoscope.core.identity`),
        so closing a recording and reopening the same file is correctly a different target and
        does re-seed. ``MeasurePanel.set_selection`` and ``BaselinePanel.set_recording`` already
        held their own halves of this rule; this is the same rule at the panel that owns them.
        """
        if not self._session.has_document(doc_id):
            self._show_empty()
            return
        meta = self._session.document(doc_id).meta
        channel = self._resolve_analysis_channel(doc_id, channel)
        if self._sel == (doc_id, channel):
            # Same target. Re-gate (a calibration or a rate could have changed under us)
            # and let the owned panels decide for themselves — MeasurePanel and
            # BaselinePanel both no-op on an unchanged target — but touch neither the
            # form nor the overlays.
            self._regate()
            self._measure.set_selection(doc_id, channel)
            self._push_measure_conditioning()
            self._sync_surrogate_readouts()
            self._sync_baseline_workspace()
            # ...unless the TABLE changed underneath the unchanged target. A project
            # restore installs the saved run into a session already pointed here, and the
            # form has to follow it or the user is shown app defaults over somebody else's
            # numbers — which is the entire reason `_seed_form_from` exists. "Same target"
            # is not "same table"; only the second one means there is nothing to do.
            shown = self._stored_to_show(doc_id, channel)
            if shown is not self._seeded_from:
                # Another table is another form key, so the form leaves and arrives
                # around it; a new result object of the same table only re-seeds.
                old = self._form_shown
                self._leave_form(old, self._form_key_showing(shown))
                with self._writing_form():
                    self._load_stored_detection(doc_id, channel)
                self._arrive_form(old)
            return

        # The form leaves first, BEFORE anything below moves it: `set_recording` clamps the
        # frequency boxes to the new recording's Nyquist, so a draft taken after it would
        # keep the clamp instead of the value typed (design §5.3).
        old = self._form_shown
        self._leave_form(old, None)
        # Leaving the previous selection: drop its overlays + any live preview.
        self._baseline_view_timer.stop()
        self._baseline_conditioned_cache = None
        self._clear_overlays()
        self._clear_marker()
        self._clear_threshold_lines()
        self._selected_id = None
        self._trace_view.clear_filter_preview()
        self._baseline_workspace.clear_preview(
            "Recording changed — refresh the comparison for this trace.")
        # ...and the preview's error line with them. The message names the PREVIOUS
        # recording's numbers ("window_s=60s is longer than the recording (0.5s)"),
        # which is simply false about the recording now arriving — and the preview
        # toggle is dropped a few lines down, so there is no live request left for
        # the message to describe.
        self._detection.set_preview_error("")

        self._sel = (doc_id, channel)
        # The measure tool follows the SAME resolved CURRENT channel; a target change
        # clears its cursor region (it belonged to the previous channel's pane).
        self._measure.set_selection(doc_id, channel)
        # ...and the chain the form is asking for, which a target change does not carry:
        # a restored Preprocess form may never emit `paramsChanged` at all.
        self._push_measure_conditioning()
        fs = meta.sample_rate_hz

        # Everything from here to the seed writes the forms for the APP (a clamp, the
        # baseline reset, the seed or the draft), so none of it is the user's edit.
        with self._writing_form():
            # Gate: detection runs on CURRENT channels with a known sample rate. The
            # Schmitt buttons and the ML detector share this gate (ML also needs a model
            # loaded + TensorFlow, which the panel ANDs in itself). ``_regate`` also writes
            # the title -- what the channel is TREATED AS, and what the file says when the
            # two differ -- from the same resolver the gate reads.
            self._detection.set_recording(fs)
            runnable, reason = self._regate()
            # ``set_recording`` drops any proposal from the previous file. ``target`` as
            # well as the rate: it is what ends a CONFIRMED per-recording configuration
            # (see `BaselinePanel.set_recording`). Re-selecting the same channel is
            # navigation and must cost the user nothing; moving to another recording must
            # not carry his 2.0 / 0.5 s over onto it. The gate itself was set by
            # ``_regate`` above; it is re-asserted here because ``set_recording`` is the
            # call that resets the panel.
            self._clear_baseline_notice()
            rate_and_length = self._active_rate_and_length()
            duration = (rate_and_length[1] / rate_and_length[0]) if rate_and_length else None
            self._baseline.set_recording(fs, (doc_id, channel), duration_s=duration)
            self._baseline_workspace.restore_form_state({})
            self._refresh_background_sources()
            self._baseline.set_gate(runnable, reason)
            self._regate()
            # The two view boxes are a STANDING preference and the trace under them just
            # changed: re-apply them to the new selection, and (through the clear inside)
            # take the previous recording's rail down. Without this a rail ticked on the
            # -600 mV run stayed up over the -1000 mV one, claimed by nothing on screen.
            self._apply_baseline_views()
            self._sync_baseline_workspace()

            # Reflect the preview toggle onto the new pane (usually off after a switch).
            if self._detection.filter_preview.isChecked():
                self._detection.filter_preview.setChecked(False)

            self._sync_surrogate_readouts()
            # The seed, or this key's draft in its place (design §5.2).
            self._load_stored_detection(doc_id, channel)
        self._arrive_form(old)
        # Said only now, with the form seeded: ``set_recording`` above clamped the boxes to
        # this recording's Nyquist, and the seed or the draft that followed may have set
        # them again.
        self._say_clamp()

    def _say_clamp(self) -> None:
        """Put the Detection form's clamp notice on the status line (design §5.3): which
        frequency someone set that this recording's Nyquist cannot hold, and what the form
        reads instead — the value a run here would use. Nothing is said, and the line is left
        as it was, when nothing is clamped."""
        notice = self._detection.clamp_notice()
        if notice:
            self.statusMessage.emit(notice)

    def _study_detector(self) -> str | None:
        """WHICH DETECTOR a study result has to be about to be shown here, or ``None``.

        The module id of the table on screen (Schmitt, CUSUM, Keras, Reconciled, Study,
        Manual). With no table on screen it is the detector the form names, because that
        is the detector the next Null control would run. ``None`` with no selection.
        """
        if self._sel is None:
            return None
        res = self._stored_detection()
        if res is not None:
            return str(res.module_id)
        return self._detection.detector_choice()

    #: Why a recovery map that exists is not on offer for the table on screen.
    _RECOVERY_OTHER_TABLE = ("This recording's recovery map was measured with Schmitt, "
                             "so it is not used for this table.")
    #: The status line when a recovery map lands while the table on screen is not a
    #: Schmitt table: it is stored, and the efficiency box does not light up.
    _RECOVERY_LANDED_ELSEWHERE = ("Recovery map finished for Schmitt; it is used for "
                                  "fits of a Schmitt table.")

    def _sync_surrogate_readouts(self) -> None:
        """Point the FDR label and the 'use measured efficiency' toggle at the CURRENT
        target AND THE DETECTOR OF THE TABLE ON SCREEN.

        Both readouts describe a surrogate study run on one (doc_id, channel); neither is a
        property of the panel. Repointing the panel therefore has to repoint them — showing
        the new target's own numbers, or none at all — rather than leave the previous
        recording's on screen where they read as this one's.

        ...and a study is a measurement of ONE DETECTOR. A Null control result is shown
        only when the detector it was run with (its ``detector`` tag; a result with no
        tag was made by Schmitt, the only detector the study ran before the tag existed)
        is :meth:`_study_detector`. The recovery map is measured with Schmitt by
        construction, so the efficiency toggle is on offer only for a Schmitt table.
        Before this rule both were keyed on the recording alone: a Schmitt Null control's
        count stayed on the Summary tab under a CUSUM table of the same recording, and
        the Schmitt recovery map weighted a dwell fit of CUSUM rows.

        A result that is on file but hidden is NOT "not measured". The readout then
        says what was measured and where it is shown (``StatsPanel.set_fdr``'s
        ``measured_for``): under a Keras, Manual or Reconciled table the old "not
        measured (run Null control)" asked for a click that files one more hidden
        result and could never fill the label.

        Called from both halves of every repoint -- :meth:`_show_result` and
        :meth:`_clear_results` -- as well as on a selection change and when a study lands.
        """
        detector = self._study_detector()
        entry = self._fdr.get(self._sel) if self._sel is not None else None
        hidden = None
        if entry is not None:
            tag = entry.get("detector") if isinstance(entry, Mapping) else None
            if str(tag or _MODULE_ID) != detector:
                entry, hidden = None, entry
        self._stats.set_fdr(entry, measured_for=hidden)
        has_map = self._sel is not None and self._sel in self._recovery
        usable = has_map and detector == _MODULE_ID
        self._stats.set_recovery_available(
            usable, self._RECOVERY_OTHER_TABLE if has_map and not usable else
            study_direction_text(getattr(self._recovery[self._sel], "attrs", None))
            if usable else "")

    def _load_stored_detection(self, doc_id: str, channel: int) -> None:
        """Show the stored detection for this selection, if any. Prefers the
        previously-active detector, then Schmitt, then ML, so a selection round-trip
        keeps showing the same detector's events (and updates ``_active_detection``).

        Repointing at a target also RE-SEEDS the detection form from that target's stored
        Schmitt run, so the settings on the tab are the settings that produced the table on
        screen. Without it a reopened project showed the panel's defaults over restored
        events — and Detect / Re-run then quietly detected something else. A table the user
        left with edits that never ran gets those back instead (:meth:`_fill_form`)."""
        with self._writing_form():
            res = self._stored_to_show(doc_id, channel)
            if res is not None:
                self._set_active_detection(res.module_id)
                self._seeded_from = res
                self._fill_form(res)
                self._show_result(res)
                return
            self._seeded_from = None
            self._fill_form(None)
            self._clear_results()

    def _set_active_detection(self, module_id: str) -> None:
        """THE ONE WRITER of ``_active_detection`` — and the one place the detector combo
        is made to agree with the table on screen.

        THE MEASURED DEFECT: the combo lied. Detect with Schmitt (115 events), switch the
        combo to CUSUM and run it (213 events), then set the combo back to "Schmitt trigger
        (hysteresis)" — and ``_active_detection`` was still ``detect.cusum``. The table kept
        showing CUSUM's 213 rows under a combo reading Schmitt, and a channel round-trip did
        not fix it because :meth:`_stored_to_show` prefers ``_active_detection``. The stored
        Schmitt run was genuinely stranded: present in memory, invisible, and reachable only
        by pressing Run — the one action that destroys it.

        Two facts must not drift apart, so they are written together: what
        ``_stored_detection`` fetches, and what the combo names. The combo covers only the
        two threshold detectors; an ML result keeps its own tab and leaves the combo alone
        (a combo cannot name ``detect.keras``, so writing to it would be the same lie in
        the other direction).

        ...and the channel's remembered table with them (S9-01). Measured: pick Schmitt in the
        Table selector, then Reconcile. Reconciled took the screen while the choice still said
        Schmitt, so Ctrl+M filed the event into Schmitt with "Ctrl+Z undoes it", and Ctrl+Z,
        keyed to the table on screen, took back the curator's last Reconciled ruling instead.
        The choice is written only when the channel shown HOLDS ``module_id``'s table, so it is
        the table on screen: a save writes it and a reopen shows it. The project restore also
        calls this with the panel-wide id the project saved (Schmitt by default) over a channel
        that may have no such table; recording that as the channel's choice made a channel with
        no table refuse Ctrl+M after a reopen ("Schmitt has no stored table on this channel")
        instead of starting its Manual table.
        """
        self._active_detection = module_id
        if module_id in (_MODULE_ID, _CUSUM_MODULE_ID):
            self._combo_detector = module_id
            # The combo re-seeds the knobs the two detectors share as it moves
            # (`DetectionPanel._on_detector_changed`): the app's write, not the user's edit.
            with self._writing_form():
                self._detection.set_detector(module_id)
        if (self._sel is not None and self._session.has_document(self._sel[0])
                and self._session.results.get(*self._sel, module_id) is not None):
            self._chosen_table[self._sel] = module_id

    def _available_detection_results(self) -> tuple[AnalysisResult, ...]:
        """Every stored EventSet for the resolved selection, in the shared source order."""
        if self._sel is None or not self._session.has_document(self._sel[0]):
            return ()
        doc_id, channel = self._sel
        out: list[AnalysisResult] = []
        for module_id in _DETECTION_MODULE_IDS:
            res = self._session.results.get(doc_id, channel, module_id)
            if res is not None and isinstance(res.payload, EventSet):
                out.append(res)
        return tuple(out)

    def _sync_result_selector(self) -> None:
        """Make the table selector name what is actually shown and everything recoverable.

        The threshold-detector combo owns runnable detector parameters and therefore cannot
        name an ML table or the reconciled derived table.  This combo owns only display.
        Its entries are rebuilt from ResultStore, so switching away never strands a result.
        """
        results = self._available_detection_results()
        # The Manual table is ALWAYS on offer on a channel that can hold an event, even
        # before one exists: choosing it is how a user starts working by hand with no
        # detector run first. It is created when it is chosen (or on the first Ctrl+M).
        manual_stored = any(r.module_id == MANUAL_MODULE_ID for r in results)
        offer_manual = (not manual_stored) and self._manual_offered()
        active_present = (any(r.module_id == self._active_detection for r in results)
                          or (offer_manual and self._active_detection == MANUAL_MODULE_ID))
        self._result_selector.blockSignals(True)
        try:
            self._result_selector.clear()
            if not active_present and self._sel is not None:
                self._result_selector.addItem(
                    f"{detector_name(self._active_detection)} — no stored result", None)
            for res in results:
                n = len(res.payload.df)
                if res.module_id == MANUAL_MODULE_ID:
                    # Hand-drawn rows are events, not candidates a detector proposed.
                    label = ("Manual — no events yet" if n == 0 else
                             f"Manual — {n:,} event{'s' if n != 1 else ''}")
                else:
                    suffix = "candidate" if n == 1 else "candidates"
                    label = f"{detector_name(res.module_id)} — {n:,} {suffix}"
                self._result_selector.addItem(label, res.module_id)
            if offer_manual:
                self._result_selector.addItem("Manual — no events yet", MANUAL_MODULE_ID)
            if not results and not offer_manual and self._sel is None:
                self._result_selector.addItem("No event table", None)
            idx = self._result_selector.findData(self._active_detection)
            self._result_selector.setCurrentIndex(idx if idx >= 0 else 0)
            self._result_selector.setEnabled(bool(results) or offer_manual)
        finally:
            self._result_selector.blockSignals(False)

    def _manual_offered(self) -> bool:
        """Whether the Table selector offers the Manual table for the shown target: a current
        channel with a sample rate, the same two facts the add door needs."""
        if self._sel is None or not self._session.has_document(self._sel[0]):
            return False
        try:
            return bool(self._gate_for(*self._sel)[0])
        except Exception:  # noqa: BLE001 — a half-built selection offers nothing
            return False

    @QtCore.Slot(int)
    def _show_result_choice(self, index: int) -> None:
        """Show one stored result selected above the table; mutate no result."""
        if self._sel is None or self._switching_result:
            return
        module_id = self._result_selector.itemData(index)
        if not isinstance(module_id, str) or not module_id:
            return
        doc_id, channel = self._sel
        res = self._session.results.get(doc_id, channel, module_id)
        if res is None and module_id == MANUAL_MODULE_ID and self._manual_offered():
            # Choosing Manual before it exists creates it empty: that is the user's choice.
            previous = self._chosen_table.get((doc_id, channel))
            self._chosen_table[(doc_id, channel)] = module_id
            if self._create_manual_table(doc_id, channel) is None:
                # Nothing was created, so the table on screen did not change, nor does the choice.
                if previous is None:
                    self._chosen_table.pop((doc_id, channel), None)
                else:
                    self._chosen_table[(doc_id, channel)] = previous
                self._sync_result_selector()
            return
        if res is None or not isinstance(res.payload, EventSet):
            self._sync_result_selector()
            return
        self._chosen_table[(doc_id, channel)] = module_id
        self._list_follows_table(module_id)
        if module_id == self._active_detection and res is self._seeded_from:
            return
        # Another table is another form: the one leaving keeps its un-run edits as its
        # draft, captured before the combo below moves (design §5.2).
        old = self._form_shown
        self._leave_form(old, self._form_key_showing(res))
        self._switching_result = True
        try:
            with self._writing_form():
                self._set_active_detection(module_id)
                self._seeded_from = res
                self._fill_form(res)
                self._show_result(res)
        finally:
            self._switching_result = False
        self._arrive_form(old)
        # AFTER the guard is down, and said once the table really is on screen: what listens
        # re-reads ``current_detection()`` and may call back into this panel.
        self.resultSwitched.emit()

    def _list_follows_table(self, module_id: str) -> None:
        """Put the detector list on the kind of form the table shown was made with: the ML
        model's or a threshold detector's (`_set_active_detection` says which of the two).

        For a table that was chosen or that just landed (a run, Undo). Going to another
        recording leaves the list alone: with the ML model picked, one recording after
        another is run with it, whatever tables they already hold."""
        if module_id == _ML_MODULE_ID:
            self._detection.pick_detector(DetectionPanel.ML_CHOICE)
        elif module_id in (_MODULE_ID, _CUSUM_MODULE_ID) and self._detection.ml_selected():
            self._detection.pick_detector(self._detection.detector_choice())

    def _on_detector_picked(self, choice: str) -> None:
        """The user picked a detector in the list: show that detector's table if it has one.

        Between the two threshold detectors `_show_detector_choice` has already done it. This
        is the other half, to and from the ML model, through the Table selector's own door,
        so the form that leaves keeps its draft. No table of that detector: nothing moves.
        A Manual or a Reconciled table on screen stays: no detector in the list names it."""
        wanted = _ML_MODULE_ID if choice == DetectionPanel.ML_CHOICE else choice
        if (self._sel is None or wanted == self._active_detection
                or self._active_detection not in (_MODULE_ID, _CUSUM_MODULE_ID, _ML_MODULE_ID)):
            return
        index = self._result_selector.findData(wanted)
        if index >= 0 and index != self._result_selector.currentIndex():
            self._result_selector.setCurrentIndex(index)

    def _show_detector_choice(self, module_id: str) -> None:
        """The user moved the detector combo: show THAT detector's stored run, or nothing.

        This is the door the audit found missing. With two detectors on one channel the
        only way back to the first one's table used to be Run — which replaces it, with
        every hand rejection on it (see :meth:`confirm_replacing_curation`). Both runs are
        already stored: ``ResultStore`` is keyed ``(doc_id, channel, module_id)`` and holds
        them side by side. Selecting a detector now simply SHOWS its table.

        A detector that has not run here shows nothing, through the same
        :meth:`_clear_results` every other "this target has no result" path uses. Nothing is
        destroyed either way — the other detector's run stays in the store and comes back
        the moment the combo does.

        Left alone when the table on screen belongs to the ML detector: that result lives on
        its own tab and this combo does not name it.

        NOT WHILE THE COMBO IS STILL MOVING. The combo re-seeds the two knobs the detectors
        share as it moves (`DetectionPanel._on_detector_changed`), one ``paramsChanged`` per
        knob, and the first of them is what reaches here. Switching then put the other knob's
        re-seed on top of the table that had just arrived -- over its own run's merge gap,
        or over a draft the user had left there -- so the switch waits for
        :meth:`_on_detector_combo_settled`, when every knock-on has landed, and the form the
        table leaves is filed as it stood before the combo moved (`_form_override`).
        """
        if self._detection.detector_combo.currentIndex() != self._combo_index_settled:
            self._detector_switch_due = module_id
            return
        if self._sel is None or self._switching_detector or self._switching_result:
            return
        if self._active_detection not in (_MODULE_ID, _CUSUM_MODULE_ID):
            return
        if module_id == self._active_detection:
            return
        doc_id, channel = self._sel
        res = self._session.results.get(doc_id, channel, module_id)
        old = self._form_shown
        # The draft keeps what the user left, not the combo's re-seed of the shared knobs.
        self._form_override = dict(self._form_knock_on_base)
        try:
            self._leave_form(old, self._form_key_showing(res))
        finally:
            self._form_override = None
        self._chosen_table[(doc_id, channel)] = module_id
        self._switching_detector = True
        try:
            with self._writing_form():
                self._active_detection = module_id
                if res is not None:
                    self._seeded_from = res
                    self._fill_form(res)
                    self._show_result(res)
                else:
                    self._seeded_from = None
                    self._fill_form(None)
                    self._clear_results()
        finally:
            self._switching_detector = False
        self._arrive_form(old)
        # The second door that swaps the table on screen without writing anything -- and the
        # one that can leave NO table on screen, which the surfaces must be told as well.
        self.resultSwitched.emit()

    def _stored_to_show(self, doc_id: str, channel: int) -> AnalysisResult | None:
        """WHICH stored detection this target shows: the previously-active detector, then
        Schmitt, then ML. The one place that order is written down — :meth:`set_selection`
        asks it to decide whether anything has changed, and :meth:`_load_stored_detection`
        asks it to decide what to display, and the two must never disagree.

        The table this target remembers comes first (the one it last showed, or a choice a
        project restored): it is per channel and survives a switch of recording, which the
        panel-wide ``_active_detection`` does not."""
        chosen = self._chosen_table.get((doc_id, int(channel)))
        for mid in dict.fromkeys(
                (*((chosen,) if chosen else ()), self._active_detection, *_DETECTION_MODULE_IDS)):
            res = self._session.results.get(doc_id, channel, mid)
            if res is not None:
                return res
        return None

    def _seed_form_from(self, res: AnalysisResult) -> None:
        """Put a stored detection's settings back into the form THAT DETECTOR uses.

        The rule is one sentence and it is the same for both detectors: **the settings on
        the tab are the settings that produced the table on screen.** Otherwise Run
        re-detects something else and replaces the table — with every hand curation on it —
        without the user having changed anything.

        Each detector seeds its OWN tab. The two do not share a form and never write over
        each other: a Schmitt result leaves the ML tab alone and an ML result leaves the
        Schmitt tab alone, so switching detectors on one channel is lossless in both
        directions.

        This used to return early for anything that was not Schmitt, justified by "an ML
        result's params share no keys with this form". That was true of the Schmitt form
        and irrelevant: the ML tab is a form too, and it was the one being left stale.
        Measured: a result stored under ``notebook3`` / ``enter=0.9`` came back onto a panel
        reading ``notebook1`` / ``enter=0.5`` / ``smoothing=9`` — verbatim the failure this
        method exists to prevent, on the detector whose preprocessing chain IS its contract
        with the trained model.

        Silent when the settings are unknowable (a pre-v3 project whose provenance recorded
        nothing) — the form then keeps showing values that at least came from the user."""
        # Both threshold detectors seed the same form: their params share every key the
        # form holds except the two CUSUM thresholds, and `schmitt_params_from_result`
        # reads only what the result actually recorded.
        if res.module_id in (_MODULE_ID, _CUSUM_MODULE_ID):
            params = schmitt_params_from_result(res)
            if params:
                if res.module_id == _CUSUM_MODULE_ID:
                    # A CUSUM table records its two edge settings only when they are not the
                    # defaults (a classic, no-rejoin run stamps nothing, and every table made
                    # before they existed has none), so a table that holds neither was made
                    # with the defaults and seeds the form with them: not with the Half own
                    # depth an earlier table left on the boxes, which would re-run this one
                    # with other edges.
                    params = {**CUSUM_EDGE_DEFAULTS, **params}
                self._detection.set_params(params)
                # The shared knobs are the table's now: its detector's defaults where they
                # hold them, else the run's own values, which are not (`_form_defaulted`).
                self._form_defaulted = self._knobs_at_defaults(res.module_id)
                # ...and the baseline windows with them. Without this the form showed the
                # app default over a table measured with something else -- the same defect
                # the Schmitt seeding above exists to fix, on the parameter that decides
                # every depth in that table.
                self._baseline.set_params(params)
        elif res.module_id == _ML_MODULE_ID:
            # The model PATH is deliberately not restored: the file it names may be gone,
            # renamed or retrained, and a panel claiming a model is loaded when it is not
            # would arm a Run button that cannot run. The pipeline is what a stored run
            # can honestly put back, and it is what decides the numbers.
            self._detection.set_ml_params(dict(res.params or {}))
            # The open-pore estimator is the one object an ML run shares with a Schmitt run:
            # _launch_ml merges ``self._baseline.params()`` into the run, so the stored params
            # carry it. Not seeding it left the baseline form on the app default over a table
            # measured with the confirmed windows, which raised a false "estimator changed"
            # banner on every reopen and made "Re-measure depths" apply the defaults.
            # Only a non-empty params dict is seeded: a pre-v3 ML result has no Schmitt-shaped
            # provenance for the fallback in schmitt_params_from_result to read.
            if res.params:
                baseline_params = schmitt_params_from_result(res)
                if baseline_params:
                    self._baseline.set_params(baseline_params)
        if self._sel is not None:
            self._regate()
            self._apply_baseline_views()

    def _stored_detection(self) -> AnalysisResult | None:
        """The currently-active detection result for the selection (Schmitt or ML), or
        None. The single 'fetch the current detection' accessor -- every consumer
        (summary, spans, navigation, staleness, fits) reads through it, so switching
        detectors is just a change of ``_active_detection``."""
        if self._sel is None:
            return None
        doc_id, channel = self._sel
        if not self._session.has_document(doc_id):
            return None
        return self._session.results.get(doc_id, channel, self._active_detection)

    # -- the form history: one form per event table (design §3.4, §5.2, §5.3) ------------------
    #: The Detection-form keys the detector combo re-seeds by itself as it moves
    #: (`DetectionPanel._on_detector_changed`): the knobs both detectors share but default
    #: differently. Read off the panel's own table, so a third shared knob comes along.
    _DETECTOR_KNOCK_ON_KEYS: tuple[str, ...] = tuple(sorted(
        {key for defaults in DetectionPanel._DETECTOR_DEFAULTS.values() for key in defaults}))

    @property
    def _form_defaulted(self) -> dict[str, Any] | None:
        """The record of the shared knobs the app put on the form (see `_init_form_history`):
        the Detection panel's (`DetectionPanel.app_knobs`), which the combo's re-seed reads and
        which notes a hand edit itself."""
        return self._detection.app_knobs

    @_form_defaulted.setter
    def _form_defaulted(self, record: dict[str, Any] | None) -> None:
        self._detection.app_knobs = record

    def _init_form_history(self) -> None:
        """State and wiring for the form history (kept out of _build_ui, like the judge's)."""
        #: Un-run edits per form key, ``{key: form_state()}``, for every key NOT on screen.
        #: The key on screen keeps its edits in the widgets, and `_form_dirty` says whether
        #: there are any; leaving files them here, arriving takes them back out.
        self._form_drafts: dict[tuple[str, int, str | None], dict[str, Any]] = {}
        self._form_dirty = False
        #: The form as the last seed (or carry-over) of the key on screen left it, None when
        #: a draft came back instead: what tells an edit nobody ran from a form an undo has
        #: walked back (`_fill_form`). Taken when the writing guard closes (`_form_seed_due`).
        self._form_seed: dict[str, Any] | None = None
        self._form_seed_due = False
        #: The key whose form the widgets hold: what the form LEAVES. Usually
        #: :meth:`form_key`, but not while a result is landing: the store already holds the
        #: new table when ``resultsChanged`` arrives, while the form is still the old key's.
        self._form_shown: tuple[str, int, str | None] | None = None
        #: The key `formLeaving` is announcing, which :meth:`form_key` answers while it is
        #: announced: a listener checkpointing the old key must be able to read it.
        self._form_key_leaving: tuple[str, int, str | None] | None = None
        #: Depth of open writing guards, and whether the outermost one wrote anything.
        self._form_writes = 0
        self._form_wrote = False
        #: The form key a run this panel started FROM THE FORM was launched on (None for the
        #: stale banner's Re-run, which replays the stored run instead), and, while such a
        #: run or a Re-measure lands, the key it came from. See :meth:`_on_results_changed`.
        self._form_run_from: tuple[str, int, str | None] | None = None
        self._landing_form_run: tuple[str, int, str | None] | None = None
        #: The form that run was launched with (`form_state`), while it lands too, and the form
        #: keys the user has typed into since the launch: what was typed then was not run.
        self._form_run_state: dict[str, Any] | None = None
        self._landing_form_state: dict[str, Any] | None = None
        self._edited_since_run: set[tuple[str, int, str | None] | None] = set()
        #: The form a batch pass was launched from, while its tables land, and what a first
        #: table's arrival moved in the draft it took (`_move_first_draft`), until MainWindow
        #: carries it into the steps that change hands with it (`first_table_carry`).
        self._landing_batch_form: dict[str, Any] | None = None
        self._first_table_moves: dict[tuple[str, int, str | None], dict[str, tuple]] = {}
        #: The shared knobs the form on screen holds at a detector's defaults because the app
        #: put them there -- the combo's re-seed, a seed from a table at its detector's
        #: defaults, the panel's start -- ``{knob: value}``, and per draft as it was filed: only
        #: those follow a first table (`_knobs_toward`), never a value the user typed that
        #: happens to equal a default. They travel with the widgets (a look away to a form
        #: with no table and no draft keeps them). None while unknown -- a draft a project put
        #: back, which does not record it -- and then the combo's rule by value applies.
        self._form_defaulted: dict[str, Any] | None = self._knobs_at_defaults(
            self._detection.detector_choice())
        self._draft_defaulted: dict[tuple[str, int, str | None], dict[str, Any] | None] = {}
        #: The detector combo: the index it last settled on, the switch it asked for while
        #: moving, whether its knock-on moved the form meanwhile, the shared knobs as they
        #: stood before it moved, and that value laid over `form_state` while it is filed.
        self._combo_index_settled = self._detection.detector_combo.currentIndex()
        self._detector_switch_due: str | None = None
        self._form_absorbed = False
        self._form_knock_on_base: dict[str, Any] = {}
        self._form_override: dict[str, Any] | None = None
        self._form_settle()
        # Connected after every other listener of these signals: the panel's own reactions
        # (the detector switch in `_on_params_changed` above all) run first.
        self._detection.paramsChanged.connect(self._on_detection_form_changed)
        self._detection.mlParamsChanged.connect(self._on_form_changed)
        self._baseline.paramsChanged.connect(self._on_form_changed)
        self._baseline_workspace.recipeChanged.connect(self._on_form_changed)
        self._baseline_workspace.modeChanged.connect(self._on_form_changed)
        # ...and after the DetectionPanel's two slots on the combo, so this one runs last.
        self._detection.detector_combo.currentIndexChanged.connect(
            self._on_detector_combo_settled)
        # The actions that know their own name label their step (design §3.2).
        self._detection.protocolRecalled.connect(
            lambda name: self._name_form_step(f"Recall protocol ‘{name}’"))
        self._detection.mlPresetLoaded.connect(
            lambda key: self._name_form_step(
                f"Load ML preset ‘{self._detection._ml_preset_label(key)}’"))
        self._baseline.resetPerformed.connect(self._name_form_step)

    def form_key(self) -> tuple[str, int, str | None] | None:
        """WHICH FORM IS ON SCREEN: ``(doc_id, channel, module_id)`` of the event table on
        screen -- the key Edit ▸ Undo already walks (`MainWindow._undo_key`) -- or
        ``(doc_id, channel, None)`` while the recording and channel show no table, or None
        with no target.

        The forms are ONE set of widgets showing whichever table is selected, so the table
        is what their history and their drafts are filed under (design §3.4): a switch of
        table is a switch of form exactly as a switch of recording is."""
        if self._form_key_leaving is not None:
            return self._form_key_leaving
        return self._form_key_showing(self._stored_detection())

    def _form_key_showing(self, res: AnalysisResult | None) -> tuple[str, int, str | None] | None:
        """:meth:`form_key` with ``res`` on screen: the key a switch is about to show."""
        if self._sel is None:
            return None
        if res is not None and isinstance(res.payload, EventSet):
            return (res.doc_id, int(res.channel), res.module_id)
        return (self._sel[0], int(self._sel[1]), None)

    def form_state(self) -> dict[str, Any]:
        """The three forms as plain data: what :meth:`restore_form_state` puts back.

        ``{"detection", "intents", "ml", "baseline"}``: the Detection form's ``params()``,
        what its frequency boxes were set to (`DetectionPanel.frequency_intents`, which a
        clamped box's value cannot say), ``ml_params()`` and the Baseline form's own
        ``form_state()``. Lists, never tuples, and a copy, so a snapshot equals itself after
        a trip through JSON and nothing later writes into it.

        Left out on purpose: ``"detector"`` -- the table on screen decides which detector
        the form shows, so a draft or an undo putting a detector back would switch tables
        under the user -- and ``"model_path"``, which `set_ml_params` deliberately does not
        restore (a model file can be gone; the pipeline is what a run can put back).
        """
        detection = self._detection.params()
        detection.pop("detector", None)
        if self._form_override:
            detection.update(self._form_override)
        ml = self._detection.ml_params()
        ml.pop("model_path", None)
        return self._plain_form_state({
            "detection": detection,
            "intents": self._detection.frequency_intents(),
            "ml": ml,
            "baseline": self._baseline.form_state(),
            "background": self._baseline_workspace.form_state(),
        })

    @classmethod
    def _plain_form_state(cls, value: Any) -> Any:
        """``value`` as plain, unshared data: mappings become dicts, tuples lists."""
        if isinstance(value, Mapping):
            return {key: cls._plain_form_state(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._plain_form_state(item) for item in value]
        return deepcopy(value)

    def restore_form_state(self, state: Mapping[str, Any]) -> None:
        """SET the three forms to a :meth:`form_state` snapshot: the door an undo, a redo
        and a draft coming back all use.

        A SET, NOT A SEED. Each part goes back through its form's own exact restore, never
        through a seed: ``BaselinePanel.set_params`` steps aside for a confirmed form, which
        is right for a stored run arriving on its own and wrong for the user's own state
        coming back. The Detection form takes ``set_params`` and then what its frequency
        boxes were set to, so a value clamped here comes back as the value set. A part that
        is absent is left alone.

        Under the writing guard, so none of it reads as an edit, and it says so ONCE at the
        end (`formWritten`), after the chain notice and the amber line have been judged
        again. The form now holds edits nothing has run: the key on screen counts as edited,
        and while a run is in flight it counts as changed after the launch
        (`_typed_while_running`), so the landing leaves it on the form.
        """
        with self._writing_form():
            self._form_wrote = True
            detection = state.get("detection")
            if isinstance(detection, Mapping):
                # A snapshot is the WHOLE form, and one written before the two CUSUM edge
                # settings existed (a draft in a project from build 46.45.9, an old Undo
                # entry) holds neither: that form was Classic, no rejoin, so it goes back
                # as that and not as whatever the boxes hold now. ``detector`` is not part
                # of a snapshot (see `form_state`), which is why `set_params` cannot tell
                # these dicts from a partial update and this has to say it.
                self._detection.set_params({
                    **CUSUM_EDGE_DEFAULTS,
                    **{key: value for key, value in detection.items() if key != "detector"}})
            intents = state.get("intents")
            if isinstance(intents, Mapping):
                self._detection.restore_frequency_intents(intents)
            ml = state.get("ml")
            if isinstance(ml, Mapping) and ml:
                self._detection.set_ml_params(
                    {key: value for key, value in ml.items() if key != "model_path"})
            baseline = state.get("baseline")
            if isinstance(baseline, Mapping):
                self._baseline.restore_form_state(baseline)
            background = state.get("background")
            if isinstance(background, Mapping):
                self._baseline_workspace.restore_form_state(background)
                self._refresh_background_sources()
            self._form_dirty = True
            self._note_edit_during_run()
            res = self._stored_detection()
            if res is not None:
                self._check_staleness(res)
            self.refresh_chain_status()

    def form_drafts(self) -> dict[tuple[str, int, str | None], dict[str, Any]]:
        """Every draft, ``{(doc_id, channel, module_id or None): form_state}``, as a copy:
        the un-run edits of each table the user left, and of the one on screen when it has
        any -- they are a draft too, and a project saved now must keep them (decision 4)."""
        drafts = {key: deepcopy(state) for key, state in self._form_drafts.items()}
        key = self._form_shown
        if (key is not None and (self._form_dirty or self._baseline_workspace.has_recipe_draft())
                and self._session.has_document(key[0])):
            drafts[key] = self.form_state()
        return drafts

    def set_form_drafts(self, drafts: Mapping[Any, Any]) -> None:
        """Replace every draft (a project restore). A key on screen that has one shows it
        at once, as an arrival would; one that has none is no longer edited. A key that is
        not ``(doc_id, channel, module_id or None)`` or a state that is not a mapping is
        dropped: this panel cannot file it."""
        kept: dict[tuple[str, int, str | None], dict[str, Any]] = {}
        for key, state in dict(drafts or {}).items():
            if (isinstance(key, (tuple, list)) and len(key) == 3 and isinstance(key[0], str)
                    and isinstance(key[1], int) and (key[2] is None or isinstance(key[2], str))
                    and isinstance(state, Mapping)):
                kept[(key[0], int(key[1]), key[2])] = self._plain_form_state(state)
        self._form_drafts = kept
        # A project does not record which knobs of a draft the app put there (`_form_defaulted`).
        self._draft_defaulted = dict.fromkeys(kept)
        on_screen = self._form_shown
        draft = self._form_drafts.pop(on_screen, None) if on_screen is not None else None
        if draft is not None and self._restore_draft(draft):
            self._form_seed = None
            self._form_defaulted = self._draft_defaulted.pop(on_screen, None)
        else:
            self._form_dirty = False
            # The form holds what the restore wrote (a project's recipe, the defaults), no
            # edit of anyone's: as at the panel's start, its knobs at the shown detector's
            # defaults are the app's. Left as it was, the record described the form before the
            # restore: a recipe's re-seeded CUSUM knobs read as typed, and rode a first Schmitt
            # table.
            self._form_defaulted = self._knobs_at_defaults(self._detection.detector_choice())

    @contextlib.contextmanager
    def _writing_form(self):
        """THE WRITING GUARD: every write the APP makes to the forms runs inside it -- a seed
        from a stored run, a draft coming back, :meth:`restore_form_state`, a clamp or the
        baseline reset of a new target, a project restore.

        While it is up the forms' change signals are not the user's edits: no `formEdited`,
        and the form is not marked edited. When the outermost one closes it says
        `formWritten` once if anything was written, so the history adopts the result rather
        than recording it -- the race design §3.9 names, of a seed taken for a step.
        Re-entrant: an inner write is part of the outer one."""
        self._form_writes += 1
        try:
            yield
        finally:
            self._form_writes -= 1
            if not self._form_writes:
                # A write that moved the table under the form without a switch (the project
                # restore's own choice of table) leaves the form filed under that table.
                if self._form_key_leaving is None:
                    self._form_shown = self.form_key()
                if self._form_seed_due:
                    self._form_seed_due = False
                    self._form_seed = self.form_state()
                self._form_settle()
                if self._form_wrote:
                    self._form_wrote = False
                    self.formWritten.emit()

    def _form_settle(self) -> None:
        """Remember the knobs the detector combo re-seeds, as the form holds them now: what
        a draft is filed with if the combo moves next (`_show_detector_choice`)."""
        params = self._detection.params()
        self._form_knock_on_base = {key: params.get(key) for key in self._DETECTOR_KNOCK_ON_KEYS}

    def _knobs_at_defaults(self, module_id: str) -> dict[str, Any]:
        """The shared knobs the Detection form holds at ``module_id``'s defaults, as
        ``{knob: value}`` (`_form_defaulted`)."""
        params = self._detection.params()
        return {key: params.get(key)
                for key, default in DetectionPanel._DETECTOR_DEFAULTS.get(module_id, {}).items()
                if _near(float(params.get(key) or 0.0), default)}

    def _combo_moving(self) -> bool:
        """The detector combo is mid-move with a switch of table due once it settles."""
        return (self._detector_switch_due is not None and self._combo_index_settled
                != self._detection.detector_combo.currentIndex())

    def _on_detection_form_changed(self, params: dict[str, Any]) -> None:
        if not self._form_writes and not self._combo_moving():
            self._form_knock_on_base = {
                key: params.get(key) for key in self._DETECTOR_KNOCK_ON_KEYS}
        self._on_form_changed(params)

    def _on_form_changed(self, *_a) -> None:
        """One of the three forms changed: a write of the app's under the guard, the detector
        combo's own knock-on while it moves, or else the user's edit."""
        if self._form_writes:
            self._form_wrote = True
        elif self._combo_moving():
            self._form_absorbed = True
        else:
            self._form_dirty = True
            self._note_edit_during_run()
            self.formEdited.emit()

    def _note_edit_during_run(self) -> None:
        """The user changed the form on screen, by typing or by Undo or Redo: while a run is in
        flight the run did not take that change (:meth:`_typed_while_running`)."""
        if self._form_run_state is not None:
            self._edited_since_run.add(self.form_key())

    def _launched_from_form(self) -> None:
        """A run has started from the form on screen: remember which form, and what it held."""
        self._form_run_from = self.form_key()
        self.note_run_started()

    def note_run_started(self) -> None:
        """A run that reads the form has started (Detect, Run ML, Re-measure, Batch detect):
        remember what the form holds now, so that what is changed from here on is known not to
        have been run."""
        self._form_run_state = self.form_state()
        self._edited_since_run = set()

    @property
    def landing_launched_run(self) -> bool:
        """Whether the table landing now is the answer of a run started here: a Detect, a Run
        ML, the stale banner's Re-run, a Re-measure or a batch pass."""
        return (self._landing_form_state is not None or self._landing_batch_form is not None
                or self.landing_remeasure is not None)

    def _typed_while_running(self, key: tuple[str, int, str | None] | None,
                             state: Mapping[str, Any] | None) -> bool:
        """Whether form ``key``, holding ``state`` as the run launched from it lands, was changed
        after the launch (typed, undone or redone) and is no longer what was launched: those
        changes were not run."""
        launched = (self._landing_form_state if self._landing_form_state is not None
                    else self._landing_batch_form)
        return (launched is not None and state is not None
                and key in self._edited_since_run and state != launched)

    def _on_detector_combo_settled(self, *_a) -> None:
        """The detector combo has finished moving -- this slot is connected after the
        DetectionPanel's own two, so every knock-on has landed: make the switch it asked
        for now (:meth:`_show_detector_choice`)."""
        self._combo_index_settled = self._detection.detector_combo.currentIndex()
        # With no table on screen the form's detector decides which study result is
        # shown (`_study_detector`), and not every combo move ends in a table switch
        # (`_show_detector_choice` returns early when the last table shown was an ML or
        # Manual one). A switch that does happen re-judges again through `_show_result`
        # / `_clear_results`.
        self._sync_surrogate_readouts()
        module_id, self._detector_switch_due = self._detector_switch_due, None
        absorbed, self._form_absorbed = self._form_absorbed, False
        if module_id is None:
            return
        shown, base = self._form_shown, dict(self._form_knock_on_base)
        self._show_detector_choice(module_id)
        if absorbed and self._form_shown == shown:
            # No other form came on screen (the ML table is shown, or neither detector has
            # a table here). The re-seed follows the detector choice, which is no step, so it
            # is none either (the owner's answer to 13.4 Q3): `formReseeded` is announced
            # while the form still reads as it stood before the combo moved, so an edit in
            # its pause becomes a step without the re-seed, and the re-seed is then adopted.
            params = self._detection.params()
            moved = {key: (base.get(key), params.get(key)) for key in base
                     if base.get(key) != params.get(key)}
            self._form_settle()
            if moved and self._form_defaulted is not None:
                self._form_defaulted.update({key: now for key, (_was, now) in moved.items()})
            if moved:
                self._form_override = base
                try:
                    self.formReseeded.emit(moved)
                finally:
                    self._form_override = None
                self.formWritten.emit()

    def _name_form_step(self, label: str) -> None:
        """A user action that knows its own name changed the form: forward the label its step
        goes by (`formStepNamed`). A recall, a preset load or a reset made by the app's own
        writes is not a step and says nothing."""
        if self._form_writes:
            return
        self._form_dirty = True
        self._note_edit_during_run()
        self.formStepNamed.emit(label)

    def _leave_form(self, old: tuple[str, int, str | None] | None,
                    new: tuple[str, int, str | None] | None) -> None:
        """The form for ``old`` is about to leave the screen for ``new``: say so
        (`formLeaving`) BEFORE anything moves it, and file what it leaves behind.

        Its un-run edits become its draft, taken now -- before a clamp to the next
        recording's Nyquist or the baseline reset of a new target can touch them, so the
        draft holds the 20 kHz typed and not the 12.5 kHz a slower recording reads (design
        §5.3). A key left with no edits keeps no draft; a closed recording keeps none at all.
        ``new`` only says whether the key changes at all (None: it does)."""
        if old is None or old == new:
            return
        if (self._form_dirty or self._baseline_workspace.has_recipe_draft()) and self._session.has_document(old[0]):
            self._form_drafts[old] = self.form_state()
            # Filed while the detector combo moves (`_form_override`): the record as the move
            # found it, like the values.
            defaulted = (self._detection.knobs_before_move if self._form_override
                         else self._form_defaulted)
            self._draft_defaulted[old] = None if defaulted is None else dict(defaulted)
        else:
            self._form_drafts.pop(old, None)
            self._draft_defaulted.pop(old, None)
        self._form_dirty = False
        self._form_key_leaving = old
        try:
            self.formLeaving.emit(old)
        finally:
            self._form_key_leaving = None

    def _arrive_form(self, old: tuple[str, int, str | None] | None) -> None:
        """Say which form is on screen now (`formArrived`), once it is in place."""
        new = self.form_key()
        if new != old:
            self.formArrived.emit(old, new)

    def _fill_form(self, res: AnalysisResult | None) -> None:
        """Put the form for the key now on screen in place: its draft, or the seed.

        The rule "the settings on the tab are the settings that produced the table on
        screen" (:meth:`_seed_form_from`) becomes: they are, unless you changed them
        (design §5.2). Measured on ``27ec0eb``: an edit of the low-pass on A was gone after a
        look at B and back -- the return re-seeded A from its stored run -- and when A had no
        run, the form kept B's numbers. So:

        * a key ARRIVING with a draft gets the draft back instead of the seed (and instead
          of the baseline reset and the carry-over before it), and stays edited;
        * a key arriving with none is seeded as before, and is not edited;
        * the SAME key with a new result object (an event undo or redo, a batch run, a
          merge) is re-seeded unless the form holds edits nobody ran -- edited, and no
          longer what the last seed put there. Re-seeding over those threw them away when
          the user took back a curation step; a form an undo has walked back to the seed
          has nothing to lose, and follows the table as before.
        """
        with self._writing_form():
            key = self.form_key()
            shown, self._form_shown = self._form_shown, key
            if key != shown:
                draft = self._form_drafts.pop(key, None) if key is not None else None
                defaulted = self._draft_defaulted.pop(key, None) if key is not None else None
                if draft is not None and self._restore_draft(draft):
                    self._form_seed = None
                    self._form_defaulted = defaulted
                    return
            elif self._form_dirty and (self._form_seed is None
                                       or self.form_state() != self._form_seed):
                self._form_drafts.pop(key, None)
                # The form on screen is the user's now. The seed it was compared with belongs
                # to an OLDER table than the one just installed under it (measured: after the
                # redo of a press the seed still held the first run's form), so a value typed
                # back to it would read as "an undo walked it back" and the next event undo
                # would re-seed the edit away. Only a real seed sets it again.
                self._form_seed = None
                return
            if res is not None:
                # The seed writes the baseline windows with no signal of their own.
                self._form_wrote = True
                self._seed_form_from(res)
                if self._form_shown != key:
                    # The run's own detector moved the combo, and the form of the table it
                    # switched to has taken the screen with its draft (a batch run made while
                    # the combo showed CUSUM carries ``detector: detect.cusum``). That form's
                    # bookkeeping is its own; marking it unedited here dropped the edit from
                    # the next save (S10-FORM2, on screen).
                    return
            self._form_dirty = False
            # Read when the guard closes, with the table shown: showing it can put a
            # standing baseline mark back (`_restore_baseline_mark`).
            self._form_seed_due = True

    def _restore_draft(self, draft: Mapping[str, Any]) -> bool:
        """Put ``draft`` on the form, or nothing: a draft the form cannot take (a project
        edited by hand, or written by another build) would raise half way and leave the form
        holding another table's values, unmarked (S10-FORM1). The form goes back to what it
        held, the draft is dropped, the status line says so, and the caller seeds as for a
        key with no draft. Returns whether the draft was put back."""
        before = self.form_state()
        try:
            self.restore_form_state(draft)
            return True
        except Exception as exc:  # noqa: BLE001 - a slot must never raise into Qt
            self.restore_form_state(before)
            self.statusMessage.emit(
                f"The unsaved settings edits kept for this table could not be put back, and "
                f"were dropped ({exc}).")
            return False

    def can_run(self) -> bool:
        """Whether detection can run on the panel's CURRENT (resolved) target — the single source of
        truth for both the panel's Detect button and MainWindow's Run-detection menu action, so the
        two never disagree (the menu must not stay grey while the button is live, or vice-versa).

        DELIBERATELY BLIND TO WHETHER SOMETHING ELSE IS RUNNING. A batch pass in flight
        does not grey this button out, and that is a decision rather than an omission: Qt
        never delivers a click to a disabled widget, so a Detect greyed out by a batch
        could not tell the user it was the batch — the user would be left with a dead
        button and a guess. The click is allowed to land and the run gate answers it by
        name (:mod:`nanoscope.gui.worker_thread`). What this method reports is the
        PERMANENT gate — is this even a current channel, does it have a rate — which is a
        property of the target the user cannot resolve by waiting."""
        if self._sel is None:
            return False
        doc_id, channel = self._sel
        if not self._session.has_document(doc_id):
            return False
        runnable, _ = self._gate_for(doc_id, channel)
        return runnable and self._open_pore_reference_problem() is None

    def can_run_ml(self) -> bool:
        """Whether ML detection can run: the Schmitt channel gate (CURRENT channel,
        known rate) AND TensorFlow is importable AND a model is loaded. The single
        source of truth for both the panel's Run-ML button and MainWindow's
        Run-ML-detection menu action, so the two never disagree."""
        if not self.can_run():
            return False
        if self._baseline.reference_mode() != "automatic":
            return False
        if not ml_detect.TENSORFLOW_AVAILABLE:
            return False
        return self._detection.model_path() is not None

    def trigger_ml_detection(self) -> None:
        """Public entry point for MainWindow's Detect ▸ Run ML detection action.
        Runs with the current ML form parameters (gating is enforced downstream)."""
        self._on_ml_detect_requested(self._detection.ml_params())

    def load_ml_model(self) -> None:
        """Public entry point for MainWindow's Detect ▸ Load ML model action —
        opens the panel's own file dialog so the model state lives in one place."""
        self._detection.browse_model()

    def _resolve_analysis_channel(self, doc_id: str, channel: int) -> int:
        """Map the selected channel to the one detection should run on -- through the SESSION.

        Keep the selection if the session says it is a live current channel (its EFFECTIVE
        kind: the user's Calibration-panel override, else the header), else the
        recording's first live current channel so analysis stays put when the user clicks
        voltage, else the selection itself so the gate can explain honestly why detection
        is off. The policy is :meth:`Session.resolve_current_channel` -- the same one the
        workflow strip and the calibration chip resolve with -- and it is deliberately not
        re-derived here.

        Until sweep 7 this read ``meta.channels[ch].kind``, the header, while Batch detect
        one menu item over read the override (S7-CAL1). Measured on a 2 s CSV of the
        owner's own -700 mV recording with neutral column headers (both channels
        ``unknown``), after "Treat this channel as: current" + pA: Run detection stayed
        disabled with "Detection runs on CURRENT channels; this is a unknown channel." --
        quoting the header the user had just corrected -- while Batch detect ran on that
        exact channel and stored 15 events. The reverse override (IN15, header current,
        marked VOLTAGE on the -1000 mV ABF) left Run detection ENABLED on a channel the
        user had just called a command voltage. One resolver ends both.
        """
        resolved = self._session.resolve_current_channel(doc_id, channel)
        return channel if resolved is None else resolved

    def _gate_for(self, doc_id: str, channel: int) -> tuple[bool, str]:
        """The detection gate for ONE target, from the session's effective kind -- THE call
        every gate in this panel goes through (`set_selection`, `can_run`, `_run_detection`,
        `_regate`), so no path can read the header again. The header kind rides along so a
        refusal caused by the user's own override says so."""
        meta = self._session.document(doc_id).meta
        return self._gate(self._session.effective_kind(doc_id, channel),
                          meta.sample_rate_hz, header_kind=meta.channels[channel].kind)

    def _open_pore_reference_problem(self, params=None, *, module_id=None) -> str | None:
        """One safe refusal for the form, keyboard/menu launch and stored replay."""
        from ..analysis.reference_context import validate_open_pore_context
        try:
            if params is None:
                problem = self._baseline.reference_error()
                if problem:
                    return problem
                if self._baseline.reference_mode() == "automatic":
                    return None
                params = self._form_params()
            if params.get("baseline_reference_restore_error"):
                return str(params["baseline_reference_restore_error"])
            if (params.get("baseline_open_pore_reference") is None and getattr(
                    params.get("baseline_config"), "open_pore_reference", None) is None
                    and not params.get("baseline_reference_applied")
                    and not params.get("baseline_estimator_bypassed")):
                return None
            if self._sel is None:
                return "Select a current recording and channel first."
            runnable, reason = self._gate_for(*self._sel)
            if not runnable:
                return reason
            channel = self._session.calibrated(*self._sel)
            validate_open_pore_context(
                params, units=channel.units,
                module_id=module_id or str(params.get("detector") or _MODULE_ID))
        except (ValueError, TypeError, KeyError) as exc:
            return str(exc)
        return None

    def _add_open_pore_selection(self) -> None:
        """Copy the active Measure cursors in SAMPLE coordinates, not plot-clock seconds."""
        if self._sel is None or self._trace_view.measure_target() != self._sel:
            self.runRefused.emit("Select an open-pore interval with Measure cursors on this recording first.")
            return
        bounds = self._trace_view.measure_bounds()
        rate = self._active_rate_and_length()
        if bounds is None or rate is None:
            self.runRefused.emit("A valid time base and Measure cursor interval are required.")
            return
        fs, n = rate
        start, end = (int(v) for v in bounds)
        if not 0 <= start < end <= n:
            self.runRefused.emit("Open-pore interval is outside this recording; it was not clipped or copied.")
            return
        if not self._baseline.add_reference_interval(start / fs, end / fs):
            self.runRefused.emit(self._baseline.reference_error() or
                                "That interval could not be added; review the reference intervals.")

    def _reference_redetection_needed(self, res: AnalysisResult | None) -> bool:
        from ..analysis.baseline import BaselineConfig
        from ..analysis.reference_context import reference_change_requires_detection
        if res is None or not isinstance(res.payload, EventSet):
            return False
        live = self._live_baseline_config()
        if live is None:
            return False
        provenance = res.payload.provenance or {}
        has_saved_reference = (
            "baseline_open_pore_reference" in provenance
            or provenance.get("baseline_reference_restore_error")
            or provenance.get("baseline_reference_applied")
            or provenance.get("baseline_estimator_bypassed"))
        if (self._detrend_policy_staleness(res) and not has_saved_reference
                and live.open_pore_reference is None):
            # An obsolete baseline kernel requires the SAME stored detector
            # settings to be run again. It is not a change to a supplied physical
            # reference and must not redirect Re-run to the current edited form.
            return False
        try:
            old = BaselineConfig.reproducible_from(provenance)
        except (TypeError, ValueError):
            return True  # an unrebuildable user recipe cannot be safely re-measured
        return reference_change_requires_detection(old, live)

    @staticmethod
    def _gate(kind: ChannelKind, fs: float | None, *,
              header_kind: ChannelKind | None = None) -> tuple[bool, str]:
        """Runnable, and if not, why -- in the user's own terms.

        ``kind`` is what the channel is TREATED AS (the session's effective kind);
        ``header_kind`` is what the file declared. When they differ, the refusal must
        name the override rather than the header: "this is a voltage channel" over IN15,
        whose header the user can see says current, reads as the app contradicting the
        file, when it is honouring the user's own Calibration-panel choice.
        """
        if kind is not ChannelKind.CURRENT:
            why = (f"{kind.value} channel" if header_kind in (None, kind) else
                   f"{kind.value} channel (your Calibration-panel override; the file says "
                   f"{header_kind.value})")
            return False, f"Detection runs on CURRENT channels; this is a {why}."
        if fs is None:
            return False, ("Sample rate unknown — dwell time is undefined without a "
                           "time base, so detection is disabled for this recording.")
        return True, ""

    def _kind_label(self, doc_id: str, channel: int) -> str:
        """What the channel is treated as, for the title -- and what the file says when the
        user's override differs from it: ``current (file says unknown)``. The same shape the
        Calibration panel's title took in sweep 7, so the two panels read alike."""
        header = self._session.document(doc_id).meta.channels[channel].kind
        kind = self._session.effective_kind(doc_id, channel)
        if kind is header:
            return kind.value
        return f"{kind.value} (file says {header.value})"

    def _regate(self, *, reassert: bool = True) -> tuple[bool, str]:
        """Re-judge the current target: the gate on the Schmitt buttons, the ML button and
        the baseline probe, and the title -- all from the session's effective kind, in one
        place. Called when the target is (re)pointed and when a calibration edit lands on
        it, because a "Treat this channel as" override IS a calibration edit and it moves
        the gate: without this the panel's Detect button kept the answer from the last
        repoint while the Detect menu (which asks `can_run` afresh) had moved on -- two
        surfaces disagreeing about one fact. Returns the gate so `set_selection` can
        thread it on.

        ``reassert=False`` (the calibration-edit path) pushes the gate to the owned panels
        only when the ANSWER moved: ``BaselinePanel.set_gate(ok=True)`` hides that panel's
        gate label, which is also where a REFUSED-proposal notice is posted, and a gain
        edit is no reason to take a standing refusal off the screen. A repoint always
        reasserts, exactly as it did before this method existed.
        """
        assert self._sel is not None
        doc_id, channel = self._sel
        meta = self._session.document(doc_id).meta
        info = meta.channels[channel]
        self._title.setText(
            f"{meta.path.name}  ·  {info.name}  ·  {self._kind_label(doc_id, channel)}"
            + (f"  ·  {info.raw_units}" if info.raw_units else ""))
        runnable, reason = self._gate_for(doc_id, channel)
        baseline_runnable, baseline_reason = runnable, reason
        if runnable:
            problem = self._open_pore_reference_problem()
            if problem:
                runnable, reason = False, problem
        if reassert or (runnable, reason) != self._gate_shown:
            self._detection.set_runnable(runnable, reason)
            manual_reference = self._baseline.reference_mode() != "automatic"
            self._detection.set_ml_runnable(
                runnable and not manual_reference,
                "User open-pore references currently support Schmitt/CUSUM only." if manual_reference else reason)
            # The baseline probe rides the SAME gate as detection (a CURRENT channel with
            # a known rate), so the two can never disagree about whether this recording
            # can be measured.
            self._baseline.set_gate(baseline_runnable, baseline_reason)
        self._gate_shown = (runnable, reason)
        # ...and the stale banner's button, which is the one other door into a run on
        # this target. Always, not only when the answer moved: the banner's own gate also
        # depends on the stored result (its replayable notch list), and this is cheap.
        self._sync_stale_action()
        return runnable, reason

    def _rerun_params(self, res: AnalysisResult | None) -> dict[str, Any]:
        """The Schmitt dict the stale banner's Re-run replays: the RESULT's stored settings,
        or the live form only when the run cannot be known (see `schmitt_params_from_result`).
        One spelling, read by the launcher (`_on_rerun`) and by the gate that decides whether
        the button may be offered (`_stale_action_refusal`), so the two judge one dict.

        A threshold table replays its OWN detector: a batch run used to record the combo's
        (``detector: detect.cusum`` on a Schmitt table, 13.6), and a saved project keeps it."""
        params = schmitt_params_from_result(res)
        if params and res.module_id in (_MODULE_ID, _CUSUM_MODULE_ID):
            params["detector"] = res.module_id
        return params or self._detection.params()

    def _stale_action_refusal(self, res: AnalysisResult | None) -> str | None:
        """Why the stale banner's offered action could not run now, or ``None`` if it can.

        THE ONE RESOLVER for that button. Two answers are folded in, in the order the
        launchers apply them:

        * the detection gate (`_gate_for`) -- both actions run on the selected channel,
          and a re-measure is a baseline job, which rides the same gate as the probe;
          so a channel the user's override has made a voltage refuses Re-run and
          Re-measure in the gate's own words (D2);
        * for Re-run, whether the dict it would replay may run at all: an ML result
          with no model path cannot be run again, and a Schmitt result whose stored
          notch list the Preprocess box would refuse is refused here BEFORE any click,
          with the sentence naming the door that does run the box (CW-1) -- the
          replay-time refusal in `_run_detection` stays as the belt-and-braces for a
          programmatic caller.
        """
        if res is None or self._sel is None:
            return None
        # A reconciled table is a derived collection of complete canonical source rows,
        # not one detector run whose parameters can be replayed.  In particular, falling
        # through the ordinary non-ML branch below would silently run Schmitt and replace
        # the derived table with an unrelated detector result.  Keep the refusal ahead of
        # every ordinary run/baseline gate so the banner never offers the wrong repair.
        if res.module_id == CONSENSUS_MODULE_ID:
            return (
                _RECONCILED_SOURCE_CHANGE_REFUSAL
                if self._stale.kind == _STALE_RECONCILIATION_SOURCE
                else _RECONCILED_STALE_REFUSAL
            )
        doc_id, channel = self._sel
        if not self._session.has_document(doc_id):
            return None
        runnable, reason = self._gate_for(doc_id, channel)
        if not runnable:
            return reason
        if res.module_id == MANUAL_MODULE_ID:
            # A Manual table is repaired by Rebuild, never re-run; the gate above is its
            # only precondition (a rate, on a current channel).
            return None
        if self._reference_redetection_needed(res):
            return self._open_pore_reference_problem()
        if self._stale.kind not in (_STALE_CALIBRATION, _STALE_SAMPLE_RATE, _STALE_PROCESSING_POLICY):
            return None
        if self._active_detection == _ML_MODULE_ID:
            if not res.params.get("model_path"):
                return ("this ML result records no model path, so the same model cannot "
                        "be run again; load a model on the Detect tab (Detector ▸ "
                        "Machine-learning model) and press Run.")
            return None
        replay = self._rerun_params(res)
        return (self._open_pore_reference_problem(replay) or self._notch_replay_why(replay)
                or self._cutoff_replay_why(replay))

    def _cutoff_replay_why(self, params: Mapping[str, Any]) -> str | None:
        """Why the stored dict's frequencies cannot be replayed at the LIVE rate, or None.

        The cutoffs' half of `_notch_replay_why`, and it exists for the same reason (CW-1):
        a detection made at 100 kHz with a 10 kHz low-pass, re-run after the recording was
        declared to be 10 kHz, is refused by the kernel (``filter_cutoff_hz`` must be below
        fs/2) AFTER the click has already dismissed the banner — a stale table left standing
        with nothing offered. Re-run replays the result's STORED dict; the door that reads
        the box is Detect, so that is the door the sentence names.
        """
        if self._sel is None or not self._session.has_document(self._sel[0]):
            return None
        fs = self._session.document(self._sel[0]).meta.sample_rate_hz
        if not fs:
            return None
        nyquist = float(fs) / 2.0
        checks = (
            ("filter_cutoff_hz", "low-pass cutoff", bool(params.get("filter_enabled", True))),
            ("hp_cutoff_hz", "high-pass cutoff", bool(params.get("hp_enabled"))),
            ("notch_freq_hz", "notch frequency",
             bool(params.get("notch_enabled")) and params.get("notch_freqs") is None),
        )
        for key, name, enabled in checks:
            if not enabled or params.get(key) is None:
                continue
            try:
                value = float(params[key])
            except (TypeError, ValueError):
                continue
            if value >= nyquist:
                return (f"this run's stored {name} ({value:,.6g} Hz) is not below the Nyquist "
                        f"frequency of the recording's declared sample rate ({nyquist:,.6g} "
                        f"Hz). Re-run replays this run's STORED settings, never the box: set "
                        f"a cutoff below {nyquist:,.6g} Hz on the Signal tab and press "
                        f"Detect.")
        freqs = params.get("notch_freqs")
        if params.get("notch_enabled") and freqs is not None:
            # The explicit list: the kernel applies only the lines strictly below Nyquist
            # (filters.notch_frequencies) and refuses a list that leaves none.
            try:
                lines = [float(f) for f in freqs]
            except (TypeError, ValueError):
                lines = []
            if lines and all(f >= nyquist for f in lines):
                return (f"none of this run's stored notch lines ("
                        f"{', '.join(f'{f:,.6g}' for f in lines)} Hz) is below the Nyquist "
                        f"frequency of the recording's declared sample rate ({nyquist:,.6g} "
                        f"Hz). Re-run replays this run's STORED list, never the box: fix the "
                        f"list in the Preprocess workspace (Signal tab ▸ Open "
                        f"Preprocess workspace…, Notch stage) and press Detect.")
        return None

    def _sync_stale_action(self, res: AnalysisResult | None = None) -> None:
        """Push the resolver's answer onto the banner's button. ``res`` is the result
        being judged (staleness paths); ``None`` reads the stored one (the gate paths)."""
        if res is None:
            res = self._stored_detection()
        why = self._stale_action_refusal(res)
        self._stale.set_action_gate(why is None, why or "")

    @property
    def measure_panel(self) -> MeasurePanel:
        """The owned manual-measurement panel. Exposed so MainWindow can wire its
        ``Detect ▸ Measure event`` menu toggle to the same widget — the panel stays
        the owner; MainWindow only drives it, exactly as it does with detection."""
        return self._measure

    def install_recording_page(self, page: QtWidgets.QWidget) -> None:
        """Add MainWindow's Recording page as the first of the Inspector's tabs."""
        self._detection.install_recording_page(page)
        tabs = self._detection.mode_tabs

        def follow(*_a) -> None:
            on = tabs.currentWidget() is page
            self._title.setVisible(not on)
            self._recording_title.setVisible(on)

        tabs.currentChanged.connect(follow)
        follow()

    def set_recording_title(self, text: str) -> None:
        self._recording_title.setText(text)

    @property
    def detection_panel(self) -> DetectionPanel:
        """The owned DetectionPanel. Exposed (read-only) so MainWindow's workflow-rail
        reveal can raise the panel's inner Preprocess / Detection tab — the panel stays
        the sole owner of the detection form; MainWindow only drives which tab shows."""
        return self._detection

    def current_detection(self) -> AnalysisResult | None:
        """The stored detection :class:`AnalysisResult` for the current selection, or None.

        Public accessor so MainWindow's *Export figure…* action can pull the current
        analysis's events without reaching into this panel's private state — the panel
        stays the single owner of the results/selection. Returns whichever detector's
        result is active (Schmitt or ML), so exports/plots/inspector follow it.
        """
        return self._stored_detection()

    def current_target(self) -> tuple[str, int] | None:
        """The resolved ``(document, current-channel)`` this panel is showing."""
        return self._sel

    def current_events(self) -> EventSet | None:
        """The current detection's :class:`EventSet` — frame AND provenance — or None.

        Public accessor so MainWindow can push the detector's provenance
        (``min_dwell_s``, ``max_dwell_s``, ``filter_rise_s``, ``threshold_out_pA``)
        into the Plots window alongside the frame. Without it that window has to
        guess the detection floor, and a guessed floor is a biased tau.
        """
        res = self.current_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return None
        return res.payload

    def current_events_df(self):
        """The current detection's per-event ``DataFrame`` (the FULL, uncurated
        frame), or None when there is no detection for the selection.

        Public accessor so MainWindow's *Plots…* action can hand the whole event
        table to the standalone :class:`~nanoscope.gui.plots_panel.PlotsWindow`
        without reaching into this panel's private state — the panel stays the
        single owner of the results/selection. The window itself does the
        accepted-only filtering, so this deliberately returns the full frame.
        """
        res = self.current_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return None
        return res.payload.df

    # -- run -------------------------------------------------------------------------------------
    def detection_params(self) -> dict[str, Any]:
        """The DetectionPanel's current Schmitt + preprocessing parameters.

        Public accessor so MainWindow's *Batch detect* action can run the SAME
        params the interactive Detect button would, without reaching into this
        panel's private DetectionPanel — the panel stays the single owner of the
        detection form."""
        return self._form_params()

    def batch_detection_params(self) -> dict[str, Any]:
        """:meth:`detection_params` for a run over MANY recordings: the same form, plus
        the recording its ``baseline_param_source`` is ABOUT (`BaselinePanel.batch_params`).

        The interactive Detect button runs on the recording the form was filled in
        for, so its source is the truth. A batch runs the same form on recordings it
        was NOT filled in for, and until sweep 7 stamped the selected recording's
        ``'proposed'`` on all of them (S7-DET1). `baseline.resolve_param_source`
        reads the scope inside each detector run and stamps every other recording
        ``'batch'`` -- with its own never-measured advisory, its own panel label and
        the truthful source in the exported ``.meta.json``.

        The dict is the same for either threshold detector: it carries both detectors'
        thresholds and ``"detector"``, exactly as a single Detect's does, and the module
        that runs strips the other detector's keys (`modules._detect_kwargs`). Which
        module a batch starts is :meth:`batch_detector`."""
        return {**self._detection.params(), **self._baseline.batch_params()}

    def batch_detector(self) -> str:
        """The module id Detect ▸ Batch detect runs: the detector THE FORM names
        (``detect.schmitt`` or ``detect.cusum``), which is also the ``"detector"`` of
        :meth:`batch_detection_params` and what a single Detect would start
        (:meth:`_run_detection`). The form decides, not the table on screen: with an ML,
        Manual or Reconciled table shown the combo still names one of the two threshold
        detectors. Anything else falls back to Schmitt; ML is never batched."""
        module_id = str(self._detection.detector_choice() or _MODULE_ID)
        return module_id if module_id in (_MODULE_ID, _CUSUM_MODULE_ID) else _MODULE_ID

    def _form_params(self) -> dict[str, Any]:
        """The detection form's params WITH the open-pore baseline block merged in.

        One function, so a batch run, the Detect button, the menu action and a
        surrogate study cannot disagree about which baseline measured the depths.
        The baseline keys are ``baseline_*`` and are consumed by
        ``modules._CONSUMED_PARAM_KEYS`` before ``detect_events`` is called, so they
        never reach the detector as loose kwargs — they reach it as one
        `BaselineConfig` resolved by ``baseline.baseline_config_from_params``."""
        return {**self._detection.params(), **self._baseline.params()}

    @property
    def baseline_panel(self) -> BaselinePanel:
        """The owned open-pore baseline controls. Exposed for MainWindow exactly as
        ``measure_panel`` and ``merge_controls`` are — the panel stays the owner."""
        return self._baseline

    @property
    def baseline_workspace(self) -> BaselineCorrectionWorkspace:
        """The compact Baseline Correction comparison and export workspace.

        ``baseline_panel`` remains the compatibility/public seam for the established
        I0 estimator controls.  This separate accessor gives new callers the
        workspace without inviting them to reach through it for those controls.
        """
        return self._baseline_workspace

    def trigger_detection(self) -> None:
        """Run with the current form parameters (gating is enforced downstream).

        DELIBERATELY UNPROMPTED. This is the programmatic entry point — a script, the
        tests — and a modal on it would be a modal nobody clicked for. The curation
        question belongs to a GESTURE, and there are exactly THREE of them; the list is
        written out so the next person does not have to re-derive it:

        * the Detection tab's **Detect** button → :meth:`_on_detect_requested`;
        * the Detection tab's ML **Run** button → :meth:`_on_ml_detect_requested`;
        * the stale banner's **Re-run** button → :meth:`_on_stale_action`.

        Plus MainWindow's Detect ▸ Run detection (⌘D), which is a gesture in another
        module and therefore gets its own gated door here,
        :meth:`trigger_detection_from_menu` — as do Signal Conditioning's "Run
        detection…" button and the event table's "Run detection with the form's chain…"
        chip entry, which go through that same door. Every one of those four asks
        :meth:`confirm_replacing_curation` first. NOTE that the banner's Re-run does not
        come through this method at all — it replays the RESULT's stored params through
        :meth:`_on_rerun`, which is why gating this method would not have caught it.
        """
        self._run_detection(self._form_params())

    def trigger_detection_from_menu(self) -> None:
        """MainWindow's Detect ▸ Run detection action, curation prompt and all.

        The menu item is a person's click exactly as the Detect button is, so it asks the
        same question (:meth:`confirm_replacing_curation`) — and it is a separate method
        rather than a flag on :meth:`trigger_detection` because a default decides
        behaviour, and the default for a programmatic run must be "do what you were told".
        """
        self.commit_field_being_typed()
        params = self._form_params()
        if not self.confirm_replacing_curation(str(params.get("detector") or _MODULE_ID)):
            return
        self._run_detection(params)

    def commit_field_being_typed(self) -> None:
        """Put on the form what is being typed into a Detect-tab box, as a click on a run button
        does. A menu or a shortcut leaves the focus in the box, so its value is not on the form
        yet (CUSUM Drift and Threshold, a stage's cutoff). The stage editors and the reference
        boxes may sit in another window."""
        focus = QtWidgets.QApplication.focusWidget()
        for scope in (self._detection, self._detection.filter_stack, self._baseline):
            if isinstance(focus, QtWidgets.QWidget) and (
                    focus is scope or scope.isAncestorOf(focus)):
                _commit_focused_field(scope)
                break

    def _on_detect_requested(self, params: dict[str, Any]) -> None:
        # The DetectionPanel emits its OWN params; the baseline block lives beside it
        # and has to be merged in here, or pressing Detect would silently run the
        # app default over whatever the user just confirmed.
        merged = {**params, **self._baseline.params()}
        if not self.confirm_replacing_curation(str(merged.get("detector") or _MODULE_ID)):
            return
        self._run_detection(merged)

    @staticmethod
    def hand_work_at_stake(df: pd.DataFrame) -> dict[str, int]:
        """Counts of human work a wholesale result replacement would destroy.

        This is the GUI's one pure counter for the single-run prompt, reconciled-result
        prompt and batch-run prompt. ``n_notes`` follows the history stack's canonical
        distinction exactly: every flag token outside ``DERIVED_FLAGS`` is a curator
        note/label (including the built-in ``flagged`` token), while automatic detector
        reasons are reproducible. ``n_reviewed`` protects an affirmative review even when
        it did not change the default accepted value.
        """
        from ..analysis.events import (
            DERIVED_FLAGS,
            REVIEW_COL,
            REVIEW_DONE,
            flag_tokens,
            is_automatic_rejection,
        )

        out = {
            "n_hand_rejected": 0,
            "n_added": 0,
            "n_notes": 0,
            "n_reviewed": 0,
            "n_amplitude_curated": 0,
        }
        if len(df) == 0:
            return out
        if "flag" in df.columns:
            cells = df["flag"].astype("string").fillna("")
            parsed = {value: set(flag_tokens(value)) for value in cells.unique()}
            notes = {value: bool(tokens - DERIVED_FLAGS)
                     for value, tokens in parsed.items()}
            automatic = {value: is_automatic_rejection(value) for value in parsed}
            out["n_notes"] = int(cells.map(notes).to_numpy(dtype=bool).sum())
            derived_only = cells.map(automatic).to_numpy(dtype=bool)
        else:
            derived_only = np.zeros(len(df), dtype=bool)
        accepted = (df["accepted"].to_numpy(dtype=bool)
                    if "accepted" in df.columns else np.ones(len(df), dtype=bool))
        # Hand-MADE events are carried into the new run (`install_detection_result`), so
        # nothing about them is at stake: counted here they would raise a prompt about work
        # the re-run keeps. Everything else a person did to a DETECTED row still is.
        mine = ~hand_made_mask(df)
        if "flag" in df.columns:
            out["n_notes"] = int((cells.map(notes).to_numpy(dtype=bool) & mine).sum())
        out["n_hand_rejected"] = int((~accepted & ~derived_only & mine).sum())
        if ADDED_COLUMN in df.columns:
            out["n_added"] = int((df[ADDED_COLUMN].to_numpy(dtype=bool) & mine).sum())
        if REVIEW_COL in df.columns:
            reviewed = (df[REVIEW_COL].astype("string") == REVIEW_DONE).fillna(False)
            out["n_reviewed"] = int((reviewed.to_numpy(dtype=bool) & mine).sum())
        if "amplitude_method" in df.columns:
            choices = df["amplitude_method"].astype("string").fillna("").str.strip()
            out["n_amplitude_curated"] = int(
                (choices.ne("").to_numpy(dtype=bool) & mine).sum())
        return out

    @staticmethod
    def hand_curation_at_stake(df: pd.DataFrame) -> tuple[int, int]:
        """Compatibility pair ``(n_hand_rejected, n_added)`` for older callers/tests.

        The counts a person can recognise. A rejection with NO reason, or with a reason
        outside the derivable vocabulary, is a person's decision and a new run cannot
        recover it; one carrying only a derivable token (``clipped_by_boundary``,
        ``non_finite``, …) is re-derived from the new span and costs nothing. The question
        is put to :func:`~nanoscope.analysis.events.is_automatic_rejection`, which is the
        one place that distinction is defined — the same call
        ``core.history._hand_curation`` makes for the Edit menu's warning, so the prompt
        and the warning cannot disagree about the number.
        """
        counts = AnalysisPanel.hand_work_at_stake(df)
        return counts["n_hand_rejected"], counts["n_added"]

    def confirm_replacing_curation(self, module_id: str) -> bool:
        """Ask before a re-run throws away work a PERSON did. True = go ahead.

        THE MEASURED DEFECT. Hand-reject 10 events on the -1000 mV recording (105 accepted
        of 115), press Run again, and 115 came back accepted with no prompt, no dialog and
        nothing in the status bar until after the fact. It is reachable by accident the
        moment two detectors exist: switch to CUSUM to peek, switch back, and Run used to
        be the only door back to the Schmitt table — the door that destroys it.

        WHAT COUNTS AS WORK A PERSON DID is not "any rejected row": a rejection the next
        run will simply re-derive (``clipped_by_boundary``, ``non_finite``, …) costs
        nothing and must not raise a prompt, or the prompt becomes noise and is clicked
        through. That distinction is
        :func:`~nanoscope.analysis.events.is_automatic_rejection`'s — the SAME authority
        ``core.history._hand_curation`` asks for the Edit menu's post-hoc warning and
        ``remeasure.merge_late_curation`` asks for its carry-over — so this prompt and that
        warning cannot quote different numbers for the same loss. It is counted here rather
        than imported because no GUI module may import the undo stack's module (MainWindow
        is its sole wirer, and ``test_undo_events`` enforces it); the two are held to the
        same answer by ``tests/gui/test_wa_undo_rerun_prompt.py`` instead.

        CANCEL IS THE DEFAULT AND ESCAPE IS CANCEL **BY IDENTITY**. The answer is read as
        ``clickedButton() is replace``, never off a standard-button enum and never off
        ``buttons()`` order — a previous bug in this codebase made the destructive button
        the Enter default because ``buttons()`` returns LAYOUT order. A dialog that is
        dismissed rather than answered (Escape, the window close box, a suppressed modal in
        the test harness) therefore returns False and the table survives.

        THIS IS THE GESTURE'S GATE, NOT THE RUN'S. It sits on EVERY door a user presses,
        and the whole list is here so a fourth one cannot be added by accident:
        the Detect button (:meth:`_on_detect_requested`), the ML Run button
        (:meth:`_on_ml_detect_requested`), Detect ▸ Run detection
        (:meth:`trigger_detection_from_menu`) and the stale banner's Re-run
        (:meth:`_on_stale_action`) — because it is a question about intent, and only a
        person can answer it. The banner was the one that got away: it is a button, but it
        launched through the programmatic replay ``_on_rerun``, so it destroyed 10 hand
        rejections with no prompt for as long as the other three were gated (measured,
        ``wave-a/verify-does-it-hold/v10_stale_rerun.py``). The RECOVERABILITY half is not
        gated at all: every launch, gesture or programmatic, emits
        :attr:`willReplaceEvents` from :meth:`_run_detection`, so an undo step exists
        either way.

        NOT A DOOR: the banner's other face, "Re-measure" (a stale BASELINE stamp), goes to
        :meth:`remeasure_active_detection`, which keeps the events and every accept/reject
        on them. Prompting there would be the noise this docstring's second paragraph
        warns about — there is nothing at stake to lose.
        """
        if self._sel is None:
            return True
        doc_id, channel = self._sel
        if not self._session.has_document(doc_id):
            return True
        prior = self._session.results.get(doc_id, channel, module_id)
        if prior is None or not isinstance(prior.payload, EventSet):
            return True
        work = self.hand_work_at_stake(prior.payload.df)
        n_rejected = work["n_hand_rejected"]
        n_added = work["n_added"]
        n_notes = work["n_notes"]
        n_reviewed = work["n_reviewed"]
        n_amplitudes = work["n_amplitude_curated"]
        if not any(work.values()):
            return True

        def _plural(n: int, noun: str) -> str:
            return f"{n} {noun}" if n == 1 else f"{n} {noun}s"

        parts = []
        if n_rejected:
            parts.append(_plural(n_rejected, "event") + " you rejected by hand")
        if n_added:
            parts.append(_plural(n_added, "event") + " you added by hand")
        if n_notes:
            parts.append(
                f"{n_notes} event{'s' if n_notes != 1 else ''} with labels/notes")
        if n_reviewed:
            parts.append(_plural(n_reviewed, "reviewed event"))
        if n_amplitudes:
            parts.append(_plural(n_amplitudes, "saved amplitude choice"))
        stake = " and ".join(parts)
        reconciling = module_id == CONSENSUS_MODULE_ID
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Warning)
        box.setWindowTitle(
            "Replace reconciled table" if reconciling else "Re-run detection")
        box.setText(f"This recording has {stake}.")
        if reconciling:
            box.setInformativeText(
                "Creating a new reconciled result replaces the previous reconciled table "
                "and its curation. The original Schmitt, CUSUM and ML source tables are "
                "not changed.\n\nEdit ▸ Undo (⌘Z) puts this curated reconciled table back "
                "if you go ahead.")
        else:
            box.setInformativeText(
                "Re-running the detector replaces the whole table, and the new rows carry "
                "none of that curation — the detector has never seen it.\n\n"
                "Edit ▸ Undo (⌘Z) puts the curated table back if you go ahead.")
        replace = box.addButton("Replace the table", QtWidgets.QMessageBox.DestructiveRole)
        cancel = box.addButton("Cancel", QtWidgets.QMessageBox.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        if box.clickedButton() is replace:
            return True
        self.runRefused.emit(
            ("Reconciliation cancelled" if reconciling else "Detection cancelled")
            + f" — the table keeps {stake}.")
        return False

    def _run_detection(self, params: dict[str, Any]) -> bool:
        """Launch a Schmitt run; True when a job actually started.

        The bool is what lets the stale banner be dismissed by a RUN rather than by a CLICK
        (see :meth:`_on_rerun`) — both early returns here are silent refusals."""
        if self._sel is None:
            return False
        doc_id, channel = self._sel
        meta = self._session.document(doc_id).meta
        runnable, reason = self._gate_for(doc_id, channel)
        if not runnable:
            # Belt-and-braces, OUT LOUD. The gated buttons cannot reach here, but two
            # doors could and did: the stale banner's Re-run before it took the gate,
            # and MainWindow's Run detection action, which syncs its enabled state only
            # on a selection change -- so under the reverse override it stayed live and
            # this return was a click that did nothing and said nothing (D2).
            self.runRefused.emit(f"Detection refused — {reason}")
            return False
        problem = self._open_pore_reference_problem(params)
        if problem:
            self.runRefused.emit(f"Detection refused — {problem}")
            return False
        # Reject an impossible finite dwell interval before a worker or progress
        # indicator is started. Other kernel validations keep their normal path.
        problem = self.dwell_interval_problem(params)
        if problem:
            self.runRefused.emit(f"Detection refused — {problem}")
            return False
        # The Schmitt half of the notch-line cap (S7-NOTCH1; mirror of `_launch_ml`).
        # The DetectionPanel's box refuses an over-cap or illegal list itself, so
        # ``params()`` can never carry one -- but the stale banner's Re-run replays the
        # STORED dict of a result (`schmitt_params_from_result`) and a project written
        # before the cap can hold 10,923 lines that never went through the box. Refuse by
        # name, never trim: running 32 of a stored run's 10,923 lines would be a different
        # filter than the one the provenance would then claim.
        why = self._notch_replay_refusal(params)
        if why is not None:
            self.runRefused.emit(why)
            return False
        # ``start`` consults the run gate and may refuse (a batch pass already holds the
        # analysis domain), announcing it itself. Record the pending job only if a job
        # actually exists: a ``_pending`` naming a run that never started makes the next
        # controller signal — from something else entirely — look like this one's answer.
        # WHICH detector the user picked in the tab's detector combo. Defaulting to
        # Schmitt keeps every caller that predates the combo (and every stored params dict
        # written before it existed) running exactly the detector it always ran.
        if not self._controller.start(str(params.get("detector") or _MODULE_ID),
                                      doc_id, channel, params=dict(params),
                                      pore_id=meta.stem_key):
            return False
        # A run HAS started and it will replace whatever table is stored under this
        # detector. Commit the current one NOW rather than trusting the checkpoint the
        # arriving result triggers: that one pushes the last COMMITTED state, so an
        # unannounced in-place curation edit would be jumped past and Ctrl+Z would restore
        # a table from before it. See :attr:`willReplaceEvents`.
        self.willReplaceEvents.emit()
        self._pending, self._pending_sel = "detect", self._sel
        self._launched_from_form()
        return True

    @staticmethod
    def dwell_interval_problem(params: Mapping[str, Any]) -> str | None:
        """Why ``params`` hold an impossible dwell interval (a maximum dwell that is on and
        not above the minimum), or ``None``. ONE sentence for the two doors that refuse it
        before anything starts: a single Detect (``Detection refused — ``) and Batch detect
        (``Batch detect refused — ``), which would otherwise fail every recording inside the
        kernel. A maximum of ``None`` or 0 is off."""
        try:
            minimum = float(params.get("min_dwell_s"))
            maximum = float(params.get("max_dwell_s"))
        except (TypeError, ValueError):
            return None  # None means the maximum is disabled.
        if np.isfinite(minimum) and np.isfinite(maximum) and 0 < maximum <= minimum:
            return (f"maximum dwell ({maximum * 1000:g} ms) must exceed "
                    f"minimum dwell ({minimum * 1000:g} ms). Increase the maximum or set it to 0 (off).")
        return None

    @staticmethod
    def _notch_replay_refusal(params: Mapping[str, Any]) -> str | None:
        """Why a Schmitt param dict may NOT run its explicit notch list, or ``None``.

        Judged by the DetectionPanel's own :meth:`~DetectionPanel.notch_lines_refusal`
        -- the ONE definition of a list the box may hold (the line cap, and every entry a
        positive finite number) -- over the list spelled back into the box's text form,
        so a stored dict is held to exactly the standard a paste is, in the same words.
        Only an ENABLED notch with an explicit list is judged: with the stage off no pass
        runs, and ``None`` is the series spelling (``notch_freq_hz`` / ``notch_harmonics``),
        which is bounded by its own spin boxes.
        """
        why = AnalysisPanel._notch_replay_why(params)
        return None if why is None else f"Detection refused — {why}"

    @staticmethod
    def _notch_replay_why(params: Mapping[str, Any]) -> str | None:
        """The body of `_notch_replay_refusal`, without the "Detection refused" frame, so
        the stale banner can print the same sentence under a disabled Re-run.

        The advice names the door that runs the box. It used to say "fix the list on
        the Preprocess tab and run again", which the banner's Re-run can never honour:
        Re-run replays the result's STORED dict (`_rerun_params`), and the stored dict
        is not editable from the UI -- measured on the owner's 0004 ABF, a legal list
        typed into the box and a second press brought back the identical 400-character
        refusal (CW-1). The Detect button is the door that reads the box."""
        if not params.get("notch_enabled"):
            return None
        freqs = params.get("notch_freqs")
        if freqs is None:
            return None
        try:
            tokens = [str(f) for f in freqs]
        except TypeError:
            tokens = [str(freqs)]
        why = DetectionPanel.notch_lines_refusal(", ".join(tokens))
        if why is None:
            return None
        body = why[len("Refused: "):] if why.startswith("Refused: ") else why
        return (f"the notch list this run would replay was not accepted: {body} Re-run "
                f"replays this run's STORED list, never the box: fix the list in the "
                f"Preprocess workspace (Filters & drift ▸ Notch stage, "
                f"“use an explicit line list”) and press Detect.")

    def _on_notch_lines_edited(self, _text: str) -> None:
        """A USER edit of the Preprocess tab's "lines" box (never the panel's rollback)."""
        self._notch_lines_edited = True

    def _on_notch_lines_committed(self) -> None:
        """Forward the DetectionPanel's standing notch-list refusal to the status line, once
        per refused edit -- the same ``runRefused`` road the ML box's refusal takes, so both
        boxes on the panel announce a refusal the same way. The sentence is read off the
        note the panel just painted under the box (its ``⚠`` line), so the status bar can
        never say something the panel does not; the DetectionPanel has no refusal signal
        of its own (it deliberately wires nothing). Runs AFTER the panel's own commit
        handler (connected first, in its ``__init__``)."""
        if not self._notch_lines_edited:
            return
        self._notch_lines_edited = False
        note = self._detection.notch_lines_note.text()
        marker = "\n⚠ "
        if marker not in note:
            return
        self.runRefused.emit(
            f"“lines” (Preprocess workspace ▸ Notch): {note.split(marker, 1)[1].strip()}")

    # -- ML detection (off-thread through the same controller) ------------------------------------
    def _on_ml_notch_text_changed(self, text: str) -> None:
        """Track the last under-cap "notch lines" contents (see the wiring comment).

        textChanged, not editingFinished, so the panel's OWN programmatic writes — a
        preset load, :meth:`DetectionPanel.set_ml_params` replaying a stored run — keep
        the rollback target current: those never emit editingFinished, and rolling an
        over-cap paste back to a value from before a replay would restore a config the
        user was no longer looking at. An over-cap value is simply never recorded, which
        is the entire mechanism: the rollback target is by construction always legal."""
        if len(DetectionPanel._parse_notch_freqs(text)) <= _ML_NOTCH_MAX_LINES:
            self._ml_notch_ok_text = text

    def _on_ml_notch_committed(self) -> None:
        """Refuse an over-cap "notch lines" commit, out loud, and roll the box back.

        Runs on the same editingFinished the DetectionPanel commits the field on (its
        handler is connected first, so the CUSTOM latch has already fired — harmless: a
        hand edit did happen, it was just refused). The refusal goes through
        ``runRefused`` — the same status-bar line every other "the panel declined to do
        what the gesture asked" message uses — and NAMES the cap and the count, because
        the failure this guards against is precisely a config change with no on-screen
        magnitude. The rollback then re-commits the restored text through the widget's
        own editingFinished, so the DetectionPanel re-derives its preset-status line from
        what the box now actually holds instead of leaving it describing the refused
        paste (two surfaces must not disagree)."""
        if self._ml_notch_reverting:
            return
        n_lines = len(DetectionPanel._parse_notch_freqs(self._detection.ml_notch_freqs.text()))
        if n_lines <= _ML_NOTCH_MAX_LINES:
            return
        self._ml_notch_reverting = True
        try:
            self._detection.ml_notch_freqs.setText(self._ml_notch_ok_text)
            self._detection.ml_notch_freqs.editingFinished.emit()
        finally:
            self._ml_notch_reverting = False
        self.runRefused.emit(
            f"“notch lines” accepts at most {_ML_NOTCH_MAX_LINES} lines — this edit held "
            f"{n_lines:,}. Each line is one zero-phase filtfilt pass over the whole "
            f"analysed range on every ML preprocess run, so {n_lines:,} lines would be "
            f"minutes of filtering. The box was restored to its previous contents.")

    def _on_ml_detect_requested(self, ui_params: dict[str, Any]) -> None:
        """Launch an ML run: resolve the 'Visible view / Whole recording' choice into
        concrete sample indices (the panel owns the trace view that knows the visible
        window), then start ``detect.keras`` on the shared controller. Gating is
        enforced here AND the button is disabled anyway (belt-and-braces).

        The curation prompt sits here, on the GESTURE, for the same reason it sits on
        ``_on_detect_requested`` rather than on ``_launch_ml``: it is a question about
        intent (see :meth:`confirm_replacing_curation`), and an ML re-run destroys hand
        curation exactly as a Schmitt one does."""
        if self._sel is None or not self.can_run_ml():
            return
        if not self.confirm_replacing_curation(_ML_MODULE_ID):
            return
        doc_id, channel = self._sel
        n = self._session.document(doc_id).meta.n_samples
        if ui_params.get("range_source") == "whole":
            i0, i1 = 0, n
        else:
            rng = self._visible_sample_range(doc_id, channel, n)
            if rng is None:
                # "Visible view" over a channel that is not visible. Substituting the
                # whole recording — which is what happened for as long as this returned a
                # tuple unconditionally — runs a slow detection over 10x the data the user
                # asked for and labels the result with a range they never chose. Say what
                # is wrong and run nothing; the gesture is one tick of a checkbox away
                # from working.
                doc = self._session.document(doc_id)
                name = doc.meta.channels[channel].name if channel < len(
                    doc.meta.channels) else f"channel {channel}"
                # THE FIRST REAL BLOCKER, not a downstream one. Two different things reach
                # here and they need different instructions: the channel is not drawn at all,
                # or it is drawn and the view has been panned off the end of it.
                if self._trace_view.visible_x_range_for(doc_id, channel) is None:
                    self.runRefused.emit(
                        f"“{doc.display_name} — {name}” is not on screen, so there is no "
                        f"visible view of it to detect over. Tick that channel in the "
                        f"Recordings panel, or choose “Whole recording”.")
                else:
                    axis = self._trace_view.x_axis_for(doc_id, channel)
                    unit = axis.unit
                    lo = float(axis.values[0]) if axis.values.size else 0.0
                    hi = float(axis.values[-1]) if axis.values.size else 0.0
                    self.runRefused.emit(
                        f"The view is panned off “{doc.display_name} — {name}”: it holds no "
                        f"samples at all, so there is nothing visible to detect over. This "
                        f"recording runs {lo:,.6g}–{hi:,.6g} {unit}. Zoom back onto it, or "
                        f"choose “Whole recording”.")
                return
            i0, i1 = rng
        full: dict[str, Any] = {
            "model_path": ui_params.get("model_path"),
            "enter": float(ui_params.get("enter", ml_detect.DEFAULT_ENTER)),
            "exit": float(ui_params.get("exit", ml_detect.DEFAULT_EXIT)),
            "range_source": ui_params.get("range_source", "visible"),
            "range_start": int(i0),
            "range_stop": int(i1),
        }
        # The model's OWN preprocessing/decode configs, passed straight through as the
        # JSON-safe dicts the panel built. Absent (an older stored param set) means the
        # module keeps its pre-existing apo-legacy behaviour.
        for key in _ML_CONFIG_KEYS:
            if key in ui_params:
                full[key] = ui_params[key]
        # ...AND THE CHARACTERISATION BASELINE, exactly as the Schmitt run gets it
        # (:meth:`_run_detection` merges ``self._baseline.params()`` the same way).
        # MLDetect reads ``baseline_*`` off its params for the event-masked baseline
        # every depth is referenced to (ml_modules.py, `baseline_config_from_params`)
        # — but ml_params() deliberately carries none, its docstring even saying the
        # Preprocess tab "is not involved in an ML run at all". The consequence,
        # measured on the owner's three apo recordings: press "Measure this
        # recording", accept the proposal, Run ML — and every depth in the table was
        # still measured at the DEFAULT 0.5 s / 0.1 s window with
        # baseline_param_source='default', while the standing advisory told the user
        # to do the very thing they had just done. The ML preprocessing chain (the
        # tab's masked_rough_s etc.) is the MODEL's normalisation and is a different
        # object; this merge touches only the measurement baseline. Provenance now
        # records the accepted windows and 'proposed', so the advisory can finally
        # be satisfied on the ML path too.
        full.update(self._baseline.params())
        self._launch_ml(full)

    def _launch_ml(self, full_params: dict[str, Any]) -> bool:
        """Start the ML module on the controller with a fully-resolved param dict
        (model_path, enter/exit, and CONCRETE range_start/range_stop indices). True when a
        job actually started — see :meth:`_run_detection` for why the bool matters."""
        if self._sel is None:
            return False
        problem = self._open_pore_reference_problem(full_params, module_id=_ML_MODULE_ID)
        if problem:
            self.runRefused.emit(problem)
            return False
        # The other half of the notch-line cap (see _ML_NOTCH_MAX_LINES and the commit-time
        # guard): EVERY ML start funnels through here — the Run button, the menu action,
        # the stale banner's Re-run replaying a STORED param dict — so a flooded config
        # that never went through the box (an old project, a programmatic caller) is still
        # refused before it costs anything, by the same name. Refusing (False) rather than
        # trimming: running 32 of a stored run's 10,923 lines would be a different filter
        # than the one the provenance would then claim. Only an ENABLED notch is gated —
        # with the stage off, no pass runs and there is no cost to refuse.
        pre = full_params.get("ml_preprocess")
        if isinstance(pre, Mapping) and pre.get("notch_enabled", True):
            n_lines = len(pre.get("notch_freqs") or ())
            if n_lines > _ML_NOTCH_MAX_LINES:
                self.runRefused.emit(
                    f"ML detection refused: this configuration's notch list holds "
                    f"{n_lines:,} lines and “notch lines” is capped at "
                    f"{_ML_NOTCH_MAX_LINES} — each line is one zero-phase filtfilt pass "
                    f"over the analysed range, so {n_lines:,} lines would be minutes of "
                    f"filtering per run. Trim the notch list under More settings on "
                    f"the Detect tab and run again.")
                return False
        doc_id, channel = self._sel
        meta = self._session.document(doc_id).meta
        if not self._controller.start(_ML_MODULE_ID, doc_id, channel,
                                      params=dict(full_params), pore_id=meta.stem_key):
            return False   # refused by the run gate; see _run_detection
        # Same reason as the Schmitt/CUSUM launch: the table this run will replace has to
        # be committed BEFORE it is replaced, or an unannounced curation edit is jumped
        # past. See :attr:`willReplaceEvents`.
        self.willReplaceEvents.emit()
        self._pending, self._pending_sel = "ml_detect", self._sel
        self._launched_from_form()
        return True

    def _visible_sample_range(self, doc_id: str, channel: int,
                              n: int) -> tuple[int, int] | None:
        """Map the visible x-window OF (doc_id, channel) to ``[i_start, i_stop)`` sample
        indices, or None when there is no visible view of that channel to map.

        ``searchsorted`` on the (ascending) x-axis values works for both a time axis
        (seconds) and a rate-unknown sample axis.

        TWO different questions, and conflating them is what made "Visible view" lie twice.

        *Which x window?* — :meth:`TraceView.visible_x_range_for` asks the pane that DRAWS
        this channel, and returns None when nothing does. This used to read
        ``anchor_plot()``, i.e. whichever pane happens to be first, and then fall back to
        ``0, n`` — the whole recording — when the numbers came out degenerate. So a channel
        that was not on screen at all got another recording's window searched into its axis
        and, when that collapsed, silently detected over EVERYTHING while the control said
        "Visible view". Measured: (0, 4000) of 40000 after a project restore.

        *Which axis?* — ``x_axis_for`` is the axis the curve is actually drawn against
        (the document's, shifted by the layer's ``time_offset_s``). Searching the native
        axis instead answers about a different stretch of the recording on any aligned
        layer.

        None is a REFUSAL, not an error: the caller says what is wrong and runs nothing.
        The one remaining fallback (a DEGENERATE window — zero-width, but sitting on the
        data — on a channel that IS drawn) still returns the whole recording, because there
        the user is looking at the recording and the whole of it is the honest superset of a
        zero-width view.

        A window that lies ENTIRELY OFF the data is a different thing and is refused. It is
        not degenerate, it is disjoint, and the whole recording is not a superset of nothing.
        [MEASURED] on the owner's own ABF, whose ``t0_s`` is 61.303 s so its x-axis runs
        61.30–121.18 s: panning to 10–20 s and pressing Run with "Visible view" selected gave
        ``i0 = i1 = 0``, took the fallback, and analysed all 2,993,798 samples — 59.876 s —
        with ``analyzed_duration_s`` recording that in provenance while the control still read
        "Visible view".
        """
        rng = self._trace_view.visible_x_range_for(doc_id, channel)
        if rng is None:
            return None
        xmin, xmax = rng
        vals = self._trace_view.x_axis_for(doc_id, channel).values
        if vals.size == 0:
            return 0, n
        i0 = int(np.clip(np.searchsorted(vals, xmin, side="left"), 0, n))
        i1 = int(np.clip(np.searchsorted(vals, xmax, side="right"), 0, n))
        if i1 <= i0:
            if float(xmax) < float(vals[0]) or float(xmin) > float(vals[-1]):
                return None
            return 0, n
        return i0, i1

    def _on_stale_action(self, kind: str) -> None:
        """The stale banner's button — A GESTURE. Dispatches on WHICH stamp went stale.

        The two repairs are not interchangeable and must never be confused: a
        calibration change re-DETECTS (the thresholds were in the old gain, so the
        events themselves are in question, and the table is replaced); a baseline
        change to legacy automatic windows RE-MEASURES (the events are right, only their amplitudes were read
        against the wrong open-pore reference, and every accept/reject on them has
        to survive). Sending a baseline change down the re-detect path would answer
        it by destroying the owner's curation -- which is exactly what §4.2.3 says
        the offered button must not do.

        AND THE RE-DETECT HALF ASKS FIRST, because this is a button a PERSON CLICKS.
        Measured through a real MainWindow at 1512x900 on the 749k-sample -1000 mV apo
        recording (`wave-a/verify-does-it-hold/v10_stale_rerun.py`): hand-reject 10 of
        115 events (105 accepted), nudge the gain by 5%, click the banner's "Re-run" --
        `accepted 105 -> 115`, `*** NO MODAL APPEARED ***`. The Detect button on the very
        same state asked (`['Cancel', 'Replace the table']`). The curation prompt had been
        put on the two doors that were then known to be gestures (`_on_detect_requested`,
        `trigger_detection_from_menu`) while this one kept going through `_on_rerun`, the
        DELIBERATELY unprompted launcher -- so the loss the prompt exists to prevent was
        still one click away, through a third door.

        THE GATE BELONGS HERE, NOT IN :meth:`_on_rerun`, for the same reason it is not in
        :meth:`_run_detection`: `_on_rerun` is also the programmatic replay (scripts, and
        `test_staleness_regressions` / `test_s7_fixup_stale_banner_action_gate` call it
        directly), and a modal nobody clicked for would block them. A gesture asks; a
        caller that was told what to do does what it was told.

        A changed explicit user reference is different: it requires fresh residual
        noise, Auto polarity and candidates, so its baseline banner offers Detect
        with the live settings and the same curation confirmation as the Detect button.

        The banner is NOT dismissed on a cancel: nothing was recomputed, so the warning
        that the depths on screen were read under the old gain is still true -- the same
        invariant `_on_rerun` records for its own early returns.
        """
        res = self._stored_detection()
        if res is not None and res.module_id == CONSENSUS_MODULE_ID:
            # Defensive even though `_stale_action_refusal` disables the visible button:
            # tests, scripts and queued Qt signals can invoke this slot directly.
            self.runRefused.emit(
                _RECONCILED_SOURCE_CHANGE_REFUSAL
                if kind == _STALE_RECONCILIATION_SOURCE
                else _RECONCILED_STALE_REFUSAL
            )
            return
        if res is not None and res.module_id == MANUAL_MODULE_ID:
            self.rebuild_manual_table()
            return
        if self._reference_redetection_needed(res):
            self._on_detect_requested(self._detection.params())
            return
        if kind == _STALE_BASELINE:
            self.remeasure_active_detection()
            return
        # `_active_detection` is what `_stored_detection` fetches and what the re-run
        # replaces, so the prompt counts the stake on the table the click would destroy
        # (an ML result when the ML tab is showing, the Schmitt one otherwise).
        if not self.confirm_replacing_curation(self._active_detection):
            return
        self._on_rerun()

    def _on_rerun(self) -> None:
        """Recompute THIS detection under the new calibration. THE LAUNCHER, NOT THE DOOR.

        Reached from the stale banner's Re-run *through* :meth:`_on_stale_action`, which is
        where the curation prompt lives — and reached bare by scripts and by the staleness
        tests, which is why the prompt is NOT here. Anything added to this method runs
        without a person having asked for it.

        Two things have to be true, and neither was.

        The banner is dismissed only once a run is actually launched. Hiding it first made
        every path that returns early — an ML result with no model path, no selection, a
        detector the gate has since disabled — a banner-DISMISSING NO-OP: the click removed
        the only warning that the depths on screen were computed under the old gain, and
        nothing recomputed them. The result then read as current for the rest of the session,
        and a fresh warning could only come from ANOTHER calibration edit.

        And it re-runs the params the RESULT was computed with, not whatever the form
        happens to show. "Re-run" here means "the same detection, new calibration" (the ML
        branch always meant that); taking the live form instead silently re-detected with
        different settings — after a reload, with the panel's DEFAULTS — and every hand
        curation went with the replaced event table.
        """
        res = self._stored_detection()
        if res is not None and res.module_id == "detect.study":
            self.runRefused.emit(
                "Study candidates were imported from the manual study workspace. "
                "Rerun its detection stages there, or run a source detector here and "
                "explicitly return those detections to the study.")
            return
        if res is not None and res.module_id == MANUAL_MODULE_ID:
            # A Manual table was never produced by a detector: re-running one over it would
            # replace the user's work with an unrelated Schmitt table.
            self.runRefused.emit(
                "The Manual table is never re-run. Use Rebuild to re-measure its events under "
                "the current rate, calibration and baseline.")
            return
        if res is not None and res.module_id == CONSENSUS_MODULE_ID:
            # Never reinterpret the derived table as the panel's ordinary Schmitt result.
            # This is the programmatic backstop for callers that bypass the stale banner.
            self.runRefused.emit(
                _RECONCILED_SOURCE_CHANGE_REFUSAL
                if self._stale.kind == _STALE_RECONCILIATION_SOURCE
                else _RECONCILED_STALE_REFUSAL
            )
            return
        if self._active_detection == _ML_MODULE_ID:
            if res is None or not res.params.get("model_path"):
                # Nothing to re-run -- and the banner stays up, because it is still true.
                # Said, not swallowed: the button is gated off for this (see
                # `_stale_action_refusal`), so only a programmatic caller lands here.
                self.runRefused.emit(
                    "Re-run refused — this ML result records no model path, so the same "
                    "model cannot be run again.")
                return
            # Re-run the SAME model over the SAME range/thresholds under the new
            # calibration (the stored params already carry resolved indices).
            launched = self._launch_ml({
                k: res.params[k]
                for k in ("model_path", "enter", "exit",
                          "range_source", "range_start", "range_stop",
                          *_ML_CONFIG_KEYS)
                if k in res.params
            })
        else:
            launched = self._run_detection(self._rerun_params(res))
        if launched:
            self._stale.setVisible(False)
            # Started here, but not FROM THE FORM: it replays the stored run, so whatever
            # the form holds that nobody ran is still un-run when it lands (design §5.2).
            self._form_run_from = None

    # -- surrogate studies (off-thread; they re-detect on full-trace surrogates) -----------------
    def _surrogate_builder(self, detect_params: dict[str, Any], *,
                           detector_measures_polarity: bool = False):
        """A zero-arg callable that builds the study's ``truth.SynthRecording``
        ON THE WORKER THREAD.

        ``detector_measures_polarity`` (the CUSUM Null control, and Suggest settings for both
        detectors): when the form's
        polarity is Auto the recording is built with ``polarity=None``, so the detector
        measures the sign on the real run exactly as a Detect run on Auto does, and
        `truth.null_control` holds that sign for the event-free and surrogate runs. Off
        (the Schmitt studies), an Auto polarity is the one a Detect run of this form takes:
        that run is made here, Baseline panel, High-pass and all, and its direction read off
        it. Where it stops to ask for the direction the study stops with the same question.
        (They used to vote with `derive_polarity`, which reads the drift of a drifting trace,
        the steps of a gating pore, and events that fill two fifths of the recording, the
        wrong way round.)

        The SAME conditioning chain detection applies (every enabled stage of
        `preprocess_for_detection`, the baseline-drift removal and the High-pass among
        them) is baked into the wrapped signal, and the studies detect on that trace.
        The low-pass is NOT baked in: the detector still owns it via
        ``filter_cutoff_hz`` in the detect kwargs -- `detect_events` for the three
        Schmitt studies, `detect_events_cusum` for the CUSUM Null control. The
        conditioning keys are stripped from those kwargs, so the detector never sees
        them. Polarity is the user's override, else measured as described above.

        WITH HIGH-PASS ON THIS IS NOT THE TRACE A DETECT RUN READS ITS EVENTS FROM. A
        Detect run only localises on the high-passed trace and measures the direction
        and every row on the trace without the High-pass
        (`modules._run_highpass_dual_path`). A study has the high-passed trace alone,
        and on it the far edge of each event also fires in the opposite direction: the
        polarity vote can come out reversed and the opposite-direction count is not a
        noise count. So :meth:`_on_null_requested` REFUSES CUSUM while High-pass is
        enabled, and a CUSUM recording is never built with it on. The Schmitt studies
        run with High-pass on as they always did.

        WHY A BUILDER RATHER THAN THE RECORDING. This used to run the whole conditioning
        chain inline, on the GUI thread, before the job reached the controller. Measured
        on the owner's 2,993,798-sample -600 mV apo ABF, interleaved min-of-5: **81 ms**
        with no stage enabled, **130 ms** with the notch on, **361 ms** with all six —
        and it is linear in n, so his 50,495,999-sample ATP recording pays roughly
        seventeen times that. A third of a second of dead window on his smallest file,
        and seconds on his largest, is the freeze a user answers by clicking again.
        Inside the job it costs nothing visible, it polls the cancel token between
        stages (:func:`~nanoscope.analysis.modules.preprocess_for_detection`), and a
        parameter the kernels refuse now produces the SAME "Analysis failed" box that
        the identical parameter produces on Detect — which is the consistency the
        previous fix here was reaching for and could not have while the two errors came
        out of two different places.

        The Session lookups stay on the GUI thread, as everywhere else in this app: the
        closure captures plain value objects (an array, a rate, a name, a units string)
        and never touches the Session, a widget or Qt.
        """
        doc_id, channel = self._sel  # type: ignore[misc]
        ch = self._session.calibrated(doc_id, channel)
        raw = ch.data
        fs = ch.sample_rate_hz
        units = normalized_unit(detect_params) or ch.units
        doc = self._session.document(doc_id)
        name, meta = doc.display_name, doc.meta
        params = dict(detect_params)
        detect_form = {**params, **self._baseline.params(), "pore_id": meta.stem_key}

        def direction_of_a_detect_run() -> int:
            from ..analysis.context import SimpleAnalysisContext
            from ..analysis.modules import DetectSchmitt

            run = DetectSchmitt().run(SimpleAnalysisContext(ch, meta, detect_form))
            return int(run.payload.provenance["polarity"])

        def build():
            from ..analysis.truth import SynthRecording

            pol = params.get("polarity")
            if pol is None and not detector_measures_polarity:
                pol = direction_of_a_detect_run()
            data = np.ascontiguousarray(raw, dtype=np.float32)
            data, zero = conditioned_with_zero(data, fs, params)
            return SynthRecording(data=data, sample_rate_hz=float(fs),
                                  polarity=None if pol is None else int(pol),
                                  name=name, units=units, zero_level=zero)

        return build

    @staticmethod
    def _detect_kwargs_for_truth(params: dict[str, Any]) -> dict[str, Any]:
        """The truth machinery passes polarity itself (from the SynthRecording); strip it
        and any None off-sentinels the sweep grid would otherwise fight with k_in. The
        detrend and filter keys are already applied to the wrapped signal, so strip them
        too — they are not detect_events kwargs."""
        drop = {"polarity", "k_in", *DETREND_PARAM_KEYS, *FILTER_PARAM_KEYS}
        out = {k: v for k, v in params.items() if k not in drop}
        return {k: v for k, v in out.items() if v is not None}

    @staticmethod
    def _study_direction(polarity: Any, params: Mapping[str, Any]) -> dict[str, Any]:
        """What a study is stamped with to say which way it looked, and who said so. Read by
        `panels.study_direction_text`."""
        return {"direction": int(polarity),
                "direction_from": "measured" if params.get("polarity") is None else "override"}

    #: The two Schmitt-only studies refuse another detector's dict. The buttons are
    #: disabled with CUSUM selected; these are for any other route to the handlers.
    _SWEEP_SCHMITT_ONLY = ("Sweep threshold works with the Schmitt detector only. "
                           "Select Schmitt, or use Null control with CUSUM.")
    _RECOVERY_SCHMITT_ONLY = ("Recovery map works with the Schmitt detector only. "
                              "Select Schmitt to measure it.")

    def _on_sweep_requested(self, params: dict[str, Any]) -> None:
        if self._refuse_reference_surrogate(params):
            return
        if str(params.get("detector") or _MODULE_ID) != _MODULE_ID:
            # The sweep walks the Schmitt ``k_in``; run on a CUSUM dict it would sweep
            # a threshold the selected detector does not have.
            self.runRefused.emit(self._SWEEP_SCHMITT_ONLY)
            return
        if self._sel is None:
            return
        build = self._surrogate_builder(params)
        kw = self._detect_kwargs_for_truth(params)

        def job():
            from ..analysis.truth import sweep_threshold
            rec = build()
            out = sweep_threshold(rec, detect_kwargs=kw)
            out.attrs.update(self._study_direction(rec.polarity, params))
            return out

        # ``_pending`` is set only once a job exists: the run gate can refuse (a batch
        # pass holds the analysis domain) and announces that itself, and a ``_pending``
        # naming a run that never started makes the NEXT controller signal look like
        # this one's answer.
        if self._controller.run_callable(job, label="sweep_threshold"):
            self._pending, self._pending_sel = "sweep", self._sel

    def _refuse_reference_surrogate(self, params=None) -> bool:
        explicit = (params or {}).get("baseline_open_pore_reference") is not None or getattr(
            (params or {}).get("baseline_config"), "open_pore_reference", None) is not None
        if (not explicit and self._baseline.reference_mode() == "automatic"
                and not self._baseline.reference_error()):
            return False
        self.runRefused.emit(
            "User reference intervals/current belong to this recording, not randomized "
            "surrogates. Threshold sweep, null control and recovery studies are not yet "
            "validated with this reference mode. Return to Automatic explicitly to use them.")
        return True

    def _on_reference_preview_requested(self) -> None:
        """Run production detection on a frozen recipe without installing its result."""
        if self._sel is None or self._baseline.reference_mode() == "automatic":
            return
        problem = self._open_pore_reference_problem()
        if problem:
            self.runRefused.emit(problem)
            return
        target = self._sel
        runnable, reason = self._gate_for(*target)
        if not runnable:
            self.runRefused.emit(reason)
            return
        params = deepcopy(self._form_params())
        problem = self._notch_replay_why(params)
        if problem:
            self.runRefused.emit(problem)
            return
        chan = self._session.calibrated(*target)
        meta = self._session.document(target[0]).meta
        fingerprint = tuple(self._session.calibration(*target).fingerprint())
        params["pore_id"] = meta.stem_key
        signature = deepcopy(self._form_params())

        def job():
            from ..analysis.context import SimpleAnalysisContext
            from ..analysis.modules import DetectSchmitt, DetectCusum
            from ..analysis.preview_capture import capture_detection_trace
            from .open_pore_preview import decimate_reference_trace
            module = DetectCusum() if params.get("detector") == _CUSUM_MODULE_ID else DetectSchmitt()
            with capture_detection_trace() as capture:
                result = module.run(SimpleAnalysisContext(chan, meta, params))
            conditioned, reference = capture.require_single()
            events = result.payload
            fs = float(chan.sample_rate_hz)
            frame, prov = events.df, events.provenance
            payload = decimate_reference_trace(
                np.arange(conditioned.size, dtype=np.float64) / fs,
                conditioned, reference)
            payload.update({
                "event_start_s": frame["start_idx"].to_numpy(dtype=float) / fs,
                "event_end_s": frame["end_idx"].to_numpy(dtype=float) / fs,
                "event_level_pA": (frame["baseline_pA"].to_numpy(dtype=float)
                    + float(prov.get("polarity", -1)) * frame["depth_pA"].to_numpy(dtype=float)),
                "event_count": len(frame), "polarity": prov.get("polarity"),
                "noise_pA": prov.get("noise_rms_pA"),
                "warnings": list(result.warnings),
                "reference_details": prov.get("baseline_reference_details", {}),
                "title": f"{meta.path.name} · channel {target[1]} · {module.label}",
                "settings": signature, "calibration": fingerprint,
            })
            return payload  # never AnalysisResult: the common sink must not install a preview

        self._baseline.set_busy(True)
        if self._controller.run_callable(job, label="open_pore_reference_preview"):
            self._pending, self._pending_sel = "open_pore_reference_preview", target
        else:
            self._baseline.set_busy(False)

    def _finish_reference_preview(self, obj: object, target) -> None:
        self._baseline.set_busy(False)
        if (not isinstance(obj, dict) or target is None or target != self._sel
                or not self._session.has_document(target[0])):
            self.runRefused.emit("Reference preview discarded: its recording is no longer selected.")
            return
        if (obj.get("settings") != self._form_params()
                or self._open_pore_reference_problem() is not None
                or tuple(obj.get("calibration", ())) != tuple(
                    self._session.calibration(*target).fingerprint())):
            self.runRefused.emit("Reference preview discarded: settings or calibration changed. Preview again.")
            return
        from .open_pore_preview import OpenPorePreviewDialog
        # Never WA_DeleteOnClose (see build_info_dialog.py's docstring for why): a fresh
        # dialog is built per preview run rather than updated in place, so without explicit
        # disposal each "Preview reference and detection..." press would otherwise leave a
        # hidden dialog parented under `self` for the life of the session. Dispose the
        # PREVIOUS instance ourselves, on our own schedule, instead of leaning on the
        # attribute to make MainWindow's blanket close()-teardown sweep delete it — that
        # sweep can run while something else still holds this wrapper. deleteLater() is
        # safe even if the dialog was already closed by the user.
        previous = self._reference_preview_dialog
        if previous is not None:
            previous.close()
            previous.deleteLater()
        dialog = OpenPorePreviewDialog(obj, parent=self)
        self._reference_preview_dialog = dialog
        dialog.show()

    # -- the baseline probe (off-thread, through the same controller) -----------------------------
    def _on_baseline_view_changed(self, _on: bool) -> None:
        """Either view box moved. Both are redrawn, for the current selection only."""
        self._apply_baseline_views()
        self._sync_baseline_workspace()

    def _schedule_baseline_view_refresh(self) -> None:
        """Coalesce edits; staleness/gates update immediately, drawings after typing."""
        if self._sel is None or not (self._baseline.show_baseline() or self._baseline.subtract_baseline()):
            self._baseline_view_timer.stop()
            return
        self._baseline.say_view_problem("Baseline view updating — the previous drawing is still shown.")
        self._baseline_view_timer.start()

    def _conditioned_for_baseline_view(self, signal, fs, params):
        """One display-only trace cache, invalidated by recording/calibration/chain."""
        signature = tuple(sorted((str(k), repr(v)) for k, v in conditioning_params(params).items()))
        key = (self._sel, float(fs), tuple(self._session.calibration(*self._sel).fingerprint()), signature)
        cached = self._baseline_conditioned_cache
        if cached is not None and cached[0] == key and cached[1] is signal:
            return cached[2]
        out = conditioned_trace(signal, fs, params)
        self._baseline_conditioned_cache = (key, signal, out)
        return out

    def abort_background_previews(self) -> None:
        """Release display-only work on project reset/close without blocking Qt."""
        self._baseline_view_timer.stop()
        self._baseline_view_identity = None
        self._baseline_view_worker.abort()
        self._baseline.clear_view_status()

    @staticmethod
    def _direction_of(params: Mapping[str, Any]) -> tuple[Any, float | None]:
        """The form's polarity, and on auto (None) the sigmas its run votes at to settle it."""
        polarity = params.get("polarity")
        return (polarity, None if polarity is not None else _direction_vote_k(params))

    def _baseline_view_direction(self) -> tuple[Any, float | None]:
        """The direction the baseline on the trace is built for: the form's, except on Auto with
        a table on screen that is no run of the form (Manual, ML, Reconciled). Its rows were
        measured in the direction it records, the baseline's own where it names that."""
        direction = self._direction_of(self._detection.params())
        shown = self._stored_detection() if direction[0] is None else None
        if (shown is not None and shown.module_id not in (_MODULE_ID, _CUSUM_MODULE_ID)
                and len(shown.payload.df) and tuple(shown.calibration_fingerprint)
                == tuple(self._session.calibration(*self._sel).fingerprint())):
            recorded = shown.payload.provenance or {}
            for key in ("baseline_polarity", "polarity"):
                if recorded.get(key) in (-1, 1):
                    return int(recorded[key]), None
        return direction

    def _follow_table_direction(self) -> None:
        """Draw a shown baseline again when another table on screen turns its direction."""
        if self._sel is not None and self._baseline_view_direction() != self._baseline_view_drawn_for:
            self._schedule_baseline_view_refresh()

    def _baseline_view_stamp(self):
        if self._sel is None:
            return None
        return (self._background_source_stamp(*self._sel),
                repr(self._baseline.params()), repr(conditioning_params(self._detection.params())),
                repr(self._baseline_view_direction()),
                self._baseline.show_baseline(), self._baseline.subtract_baseline())

    def _apply_baseline_views(self) -> None:
        """Calculate a source-bound main-trace rail/residual off the GUI thread."""
        self.abort_background_previews()
        self._trace_view.clear_baseline_views()
        panel = self._baseline
        panel.say_view_problem('')
        if not (panel.show_baseline() or panel.subtract_baseline()):
            return
        if self._sel is None:
            panel.say_view_problem('Select a current recording to show its baseline.')
            return
        doc_id, channel = self._sel
        if not self._session.has_document(doc_id):
            return
        chan = self._session.calibrated(doc_id, channel)
        fs = chan.sample_rate_hz
        if fs is None:
            panel.say_view_problem('A sample rate is required to draw a baseline in time.')
            return
        manual = panel.reference_mode() != 'automatic' or bool(panel.reference_error())
        if manual:
            problem = self._open_pore_reference_problem()
            if problem:
                panel.say_view_problem(problem)
                return
        config = self._live_baseline_config()
        source = panel.param_source()
        params = dict(self._form_params())
        polarity, vote_k = self._baseline_view_drawn_for = self._baseline_view_direction()
        raw = np.asarray(chan.data)
        identity = self._baseline_view_stamp()
        self._baseline_view_identity = identity
        panel.say_view_problem('Calculating baseline display in the background…')
        def calculate():
            from ..analysis.baseline import characterisation_baseline, decimate_track
            signal = conditioned_trace(raw, float(fs), params) if manual else raw
            result = characterisation_baseline(signal, float(fs), config=config,
                polarity=None if polarity is None else int(polarity),
                param_source=source, health=False)
            if polarity is None:  # on Auto, draw what Detect measures against (S11-10)
                result, _ = follow_measured_direction(result, signal, signal, float(fs),
                    k=vote_k, config=config, param_source=source, health=False,
                    ask=DRAWN_DIRECTION_UNCLEAR)
            return {'baseline': result.baseline, 'track': decimate_track(result.baseline)}
        self._baseline_view_worker.submit(identity, calculate)

    def _finish_baseline_view(self, identity, result):
        if identity != self._baseline_view_identity or identity != self._baseline_view_stamp():
            return
        self._baseline_view_identity = None
        self._baseline.say_view_problem('')
        if self._sel is None:
            return
        if self._baseline.subtract_baseline():
            self._trace_view.set_baseline_subtracted(*self._sel, result['baseline'])
        if self._baseline.show_baseline():
            self._trace_view.set_baseline_track(*self._sel, *result['track'])

    def _fail_baseline_view(self, identity, message):
        if identity == self._baseline_view_identity and identity == self._baseline_view_stamp():
            self._baseline_view_identity = None
            self._baseline.say_view_problem(
                f'The baseline could not be drawn here: {_failure_sentence(message)}')

    # -- unified baseline-correction workspace --------------------------------------------------
    def _sync_baseline_workspace(self, params: Mapping[str, Any] | None = None) -> None:
        """Reflect the two existing baseline contracts in their shared workspace.

        This only copies state *out* of the owner widgets.  In particular, it does
        not calculate a baseline, enable a filter, or replace a stored detection.
        The small guard prevents a direct legacy checkbox click from being echoed back
        as a new workspace mode change.
        """
        if not hasattr(self, "_baseline_workspace"):
            return
        runtime = dict(params) if params is not None else self._detection.params()
        self._baseline_workspace_syncing = True
        try:
            self._baseline_workspace.sync_runtime(runtime)
            self._baseline_workspace.sync_display_state(
                self._baseline.show_baseline(), self._baseline.subtract_baseline())
        finally:
            self._baseline_workspace_syncing = False

        self._sync_preprocess_reference_summary()
        # A newly selected/restored form may never emit paramsChanged.  Record its
        # baseline-specific signature here so the first subsequent drift edit can
        # still invalidate a preview rather than being mistaken for initialization.
        self._baseline_workspace_runtime_signature = self._baseline_workspace_signature(runtime)

    def _sync_preprocess_reference_summary(self) -> None:
        panel = self._baseline
        if panel.reference_mode() == "automatic":
            summary = (f"Event reference: automatic · Rough {panel.rough_s.value() * 1000:g} ms · "
                       f"Base {panel.base_s.value() * 1000:g} ms")
        else:
            summary = "Event reference: " + panel.reference_editor.mode.currentText()
            error = panel.reference_error()
            if error:
                summary += " · needs attention: " + str(error)
        self._baseline_workspace.sync_reference_summary(summary)
        self._detection.sync_preprocess_summary(summary)

    @staticmethod
    def _baseline_workspace_signature(params: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
        """The subset of a Detection form capable of changing drift comparison bytes."""
        return (tuple((key, repr(params.get(key))) for key in ("polarity", *DETREND_PARAM_KEYS)),
                _baseline_workspace_excluded_stages(params))

    def _background_source_stamp(self, doc_id, channel):
        if not self._session.has_document(doc_id):
            return None
        doc = self._session.document(doc_id)
        chan = self._session.calibrated(doc_id, channel)
        return (doc_id, int(channel), id(doc), float(chan.sample_rate_hz or 0),
                int(np.asarray(chan.data).size), str(chan.units),
                tuple(self._session.calibration(doc_id, channel).fingerprint()))

    def _background_reference(self):
        choice = self._baseline_workspace.background.state().get('reference')
        if not isinstance(choice, Mapping):
            return None
        matches = [doc for doc in self._session.documents()
                   if persistent_key(doc) == choice.get('doc_key')]
        if len(matches) != 1:
            return None
        channel = choice.get('channel')
        if not isinstance(channel, int) or not 0 <= channel < len(matches[0].meta.channels):
            return None
        return (matches[0].doc_id, channel)

    def _refresh_background_sources(self, *_args):
        if not hasattr(self, '_baseline_workspace'):
            return
        choices = []
        for doc in self._session.documents():
            for ch in doc.meta.channels:
                if self._session.effective_kind(doc.doc_id, ch.index) == ChannelKind.CURRENT:
                    choices.append((f'{doc.display_name} · {ch.name}',
                                    {'doc_key': persistent_key(doc), 'channel': int(ch.index)}))
        editor = self._baseline_workspace.background
        editor.set_references(choices)
        if self._sel is not None and self._session.has_document(self._sel[0]):
            chan = self._session.calibrated(*self._sel)
            editor.set_context(len(chan.data) / chan.sample_rate_hz if chan.sample_rate_hz else None,
                               str(chan.units or 'pA'),
                               {'doc_key': persistent_key(self._session.document(self._sel[0])),
                                'channel': int(self._sel[1]), 'units': str(chan.units or 'pA'),
                                'calibration': list(self._session.calibration(*self._sel).fingerprint()),
                                'sample_rate_hz': float(chan.sample_rate_hz) if chan.sample_rate_hz else None})
        else:
            editor.set_context(None, editor.state()['units'], None)
        if editor.source_key() == 'recording':
            self._baseline_workspace.mark_preview_stale(
                'Reference sources changed — calculate comparison again.')

    def _on_background_recipe_changed(self):
        self._baseline_workspace.mark_preview_stale(
            'Background recipe changed — calculate comparison to inspect current settings.')

    def _baseline_workspace_current_recipe_signature(self) -> tuple[Any, ...]:
        draft = self._baseline_workspace.form_state()
        reference = self._background_reference()
        reference_stamp = self._background_source_stamp(*reference) if reference else None
        automatic = _baseline_workspace_recipe_signature(
            mode=self._baseline_workspace.output_mode(),
            runtime_params=self._detection.params(),
            reference_params=self._baseline.params(),
            reference_source=self._baseline.param_source())
        return (automatic, json.dumps(draft, sort_keys=True), reference_stamp)

    def _mark_baseline_workspace_runtime_change(self, params: Mapping[str, Any]) -> None:
        """Invalidate a comparison only when its own runtime recipe moved."""
        signature = self._baseline_workspace_signature(params)
        old, self._baseline_workspace_runtime_signature = (
            self._baseline_workspace_runtime_signature, signature)
        if old is not None and old != signature:
            self._baseline_workspace.mark_preview_stale(
                "Baseline-drift settings changed — refresh the comparison before relying on it.")

    def _on_baseline_workspace_mode_changed(self, mode: str) -> None:
        """Comparison/export choice never silently changes the main trace."""
        if not self._baseline_workspace_syncing:
            self._baseline_workspace.mark_preview_stale(
                'Output choice changed — calculate comparison. Main trace and detection are unchanged.')

    def _on_baseline_workspace_runtime_enabled(self, enabled: bool) -> None:
        """Proxy the explicit runtime opt-in to DetectionPanel, its sole owner."""
        self._detection.set_params({"detrend_enabled": bool(enabled)})
        self._sync_baseline_workspace()
        self._baseline_workspace.mark_preview_stale(
            "Runtime correction changed — refresh the comparison before relying on it.")

    def _on_baseline_workspace_runtime_method(self, method: str) -> None:
        """Proxy the estimator selection without duplicating DetectionPanel validation."""
        complaint = self._detection.set_detrend_method(str(method))
        self._sync_baseline_workspace()
        if complaint:
            self._baseline_workspace.set_status(complaint, warning=True)
            return
        self._baseline_workspace.mark_preview_stale(
            "Baseline-drift method changed — refresh the comparison before relying on it.")

    def _baseline_workspace_target(
        self,
    ) -> tuple[tuple[str, int], Any, float, str, tuple[Any, ...]] | None:
        """Resolve an honest current/rate/calibration snapshot for a workspace job."""
        if self._sel is None:
            self._baseline_workspace.clear_preview("Select a current recording first.")
            return None
        doc_id, channel = self._sel
        if not self._session.has_document(doc_id):
            self._baseline_workspace.clear_preview("That recording is no longer open.")
            return None
        runnable, reason = self._gate_for(doc_id, channel)
        if not runnable:
            self._baseline_workspace.clear_preview(reason)
            return None
        chan = self._session.calibrated(doc_id, channel)
        if chan.sample_rate_hz is None:
            # Defensive duplication of the gate: a caller cannot produce a
            # seconds-based baseline just because a stale gate happened to say yes.
            self._baseline_workspace.clear_preview(
                "Sample rate unknown — a baseline in seconds cannot be calculated.")
            return None
        fingerprint = self._background_source_stamp(doc_id, channel)
        return ((doc_id, channel), chan, float(chan.sample_rate_hz),
                self._selection_units(), fingerprint)

    @staticmethod
    def _baseline_workspace_note(mode: str, runtime_enabled: bool,
                                 other_stages: bool, warnings: tuple[str, ...]) -> str:
        """One honest, compact status sentence for a completed comparison."""
        if mode == _BASELINE_WORKSPACE_ZERO:
            text = ("Visual residual only — it is not used for detection or the "
                    "processed-trace export.")
        else:
            text = (
                "Runtime Baseline drift is enabled for detection and processed export."
                if runtime_enabled else
                "Preview only — enable runtime correction to use it for detection "
                "or processed-trace export.")
            if other_stages:
                text += " Other enabled Signal chain stages are not included here."
        if warnings:
            text += " Advisory: " + " ".join(warnings)
        return text

    def _prepare_background_calculation(self, target_info):
        """Validate UI/source snapshots on the GUI thread; return pure worker work."""
        target, chan, fs, units, stamp = target_info
        doc = self._session.document(target[0])
        raw = np.ascontiguousarray(np.asarray(chan.data))
        mode = self._baseline_workspace.output_mode()
        params = dict(self._detection.params())
        source = self._baseline_workspace.background.source_key()
        reference_source = self._baseline.param_source()
        reference_params = dict(self._baseline.params())
        config = self._baseline.config()
        metadata = {'recording': doc.display_name, 'doc_key': persistent_key(doc),
                    'channel': int(target[1]), 'channel_name': doc.meta.channels[target[1]].name,
                    'sample_rate_hz': fs, 'units': units,
                    'calibration': list(self._session.calibration(*target).fingerprint()),
                    'instrument_origin_s': clock.instrument_origin_s(doc.meta),
                    'comparison_scope': 'raw_calibrated_whole_recording',
                    'raw_data_preserved': True}
        if source == 'automatic':
            if mode == _BASELINE_WORKSPACE_ZERO and self._baseline.reference_mode() != 'automatic':
                raise ValueError('Choose Current open-pore reference as the background source to inspect/export the user reference.')
            if mode == _BASELINE_WORKSPACE_ZERO and self._baseline.reference_error():
                raise ValueError(self._baseline.reference_error())
            excluded = _baseline_workspace_excluded_stages(params)
            def calculate():
                baseline, corrected, warnings, actual = _baseline_workspace_arrays(
                    raw, fs, reference_config=config, reference_source=reference_source,
                    runtime_params=params, mode=mode)
                return dict(raw=raw, baseline=baseline, corrected=corrected,
                            warnings=warnings, actual=actual, custom=None)
            info = dict(mode=mode, params=params, reference_source=reference_source,
                        reference_params=reference_params, excluded=excluded,
                        metadata=metadata, source=source)
        else:
            self._baseline_workspace.background.require_current_context()
            if source == 'intervals' and self._baseline.reference_error():
                raise ValueError(self._baseline.reference_error())
            recipe = BackgroundRecipe.from_dict(self._baseline_workspace.background.recipe(
                'zero_residual' if mode == _BASELINE_WORKSPACE_ZERO else 'retained_offset',
                reference_params.get('baseline_open_pore_reference')))
            ref_kwargs = {}
            if source == 'recording':
                reference = self._background_reference()
                if reference is None:
                    raise ValueError('The reference recording is missing or ambiguous. Reopen it and choose its channel.')
                if reference == target:
                    raise ValueError('Choose an independent reference channel, not the target channel itself.')
                if self._session.effective_kind(*reference) != ChannelKind.CURRENT:
                    raise ValueError('The reference channel must be a current channel.')
                refdoc = self._session.document(reference[0])
                refchan = self._session.calibrated(*reference)
                if not refchan.sample_rate_hz:
                    raise ValueError('The reference recording needs a declared sample rate.')
                ref_kwargs = dict(reference=np.ascontiguousarray(np.asarray(refchan.data)),
                                  reference_fs=float(refchan.sample_rate_hz), reference_units=str(refchan.units),
                                  reference_metadata={'recording':refdoc.display_name,
                                    'doc_key':persistent_key(refdoc), 'channel':int(reference[1]),
                                    'calibration':list(self._session.calibration(*reference).fingerprint()),
                                    'instrument_origin_s':clock.instrument_origin_s(refdoc.meta)})
            def calculate():
                result = correct_background(raw, fs, recipe, units=units,
                                            source_metadata=metadata, **ref_kwargs)
                return dict(raw=result.raw, baseline=result.baseline, corrected=result.corrected,
                            warnings=result.warnings, actual=None, custom=result)
            info = dict(mode=mode, params=params, source=source, metadata=metadata, excluded=())
        return calculate, info

    def _on_baseline_workspace_refresh(self) -> None:
        target_info = self._baseline_workspace_target()
        if target_info is None:
            return
        target, _chan, fs, units, stamp = target_info
        try:
            calculate, info = self._prepare_background_calculation(target_info)
            recipe_signature = self._baseline_workspace_current_recipe_signature()
        except (ValueError, TypeError, KeyError) as exc:
            self._baseline_workspace.set_busy(False)
            self._baseline_workspace.mark_preview_stale(str(exc))
            return
        self._baseline_workspace_revision += 1
        revision = self._baseline_workspace_revision
        def job():
            result = calculate()
            return dict(revision=revision, mode=info['mode'], source=info['source'],
                        preview=_baseline_workspace_preview(result['raw'],result['baseline'],result['corrected'],fs),
                        units=units, runtime_enabled=bool(info['params'].get('detrend_enabled')),
                        other_stages=bool(info['excluded']), warnings=result['warnings'])
        self._baseline_workspace.set_busy(True)
        if self._controller.run_callable(job, label='baseline_correction_preview'):
            self._pending, self._pending_sel = 'baseline_workspace_preview', target
            self._baseline_workspace_job = (revision,target,stamp,units,recipe_signature)
        else:
            self._baseline_workspace.set_busy(False)
            self._baseline_workspace.mark_preview_stale('Another analysis is running; calculate comparison when it finishes.')

    def _on_baseline_workspace_export(self) -> None:
        self.export_baseline_correction()

    def export_baseline_correction(self, path: str | Path | None = None) -> bool:
        """Recalculate CURRENT settings, write full arrays and launch provenance."""
        target_info = self._baseline_workspace_target()
        if target_info is None:
            return False
        target, _chan, fs, units, stamp = target_info
        try:
            calculate, info = self._prepare_background_calculation(target_info)
            signature = self._baseline_workspace_current_recipe_signature()
        except (ValueError, TypeError, KeyError) as exc:
            self._baseline_workspace.set_status(str(exc), warning=True)
            return False
        doc = self._session.document(target[0])
        if path is None:
            path = ask_export_path(self, title='Calculate and export current background settings',
                suggestion=f'{Path(doc.display_name).stem}_background_correction.csv',
                filters='CSV (*.csv);;All files (*)',
                outputs=baseline_correction_export_paths if info['source']=='automatic' else background_export_paths)
            if path is None:
                return False
        out_path = Path(path)
        self._baseline_workspace_revision += 1
        revision = self._baseline_workspace_revision
        def job():
            result = calculate()
            if result['custom'] is not None:
                out = export_background(out_path, result['custom'])
            else:
                zero = info['mode'] == _BASELINE_WORKSPACE_ZERO
                fitted = (result['actual'] if zero else {'baseline_estimator':'signal_chain_baseline_drift',
                    **{key:info['params'].get(key) for key in ('polarity', *DETREND_PARAM_KEYS)}})
                runtime = None if zero else {key:info['params'].get(key) for key in ('polarity', *DETREND_PARAM_KEYS)}
                out = write_baseline_correction(out_path, result['raw'],result['baseline'],result['corrected'],fs,
                    mode=info['mode'],units=units,start_idx=0,t0_s=clock.instrument_origin_s(doc.meta),
                    baseline_params=fitted,runtime_params=runtime,
                    baseline_source=info['reference_source'] if zero else 'baseline_drift_estimate',
                    warnings=result['warnings'],comparison_scope='open_pore_reference_display_only' if zero else 'baseline_drift_stage_only',
                    excluded_runtime_stages=() if zero else info['excluded'],recording=doc.display_name,
                    doc_key=persistent_key(doc),channel=doc.meta.channels[target[1]].name,channel_index=target[1],
                    span='whole recording (baseline fitted on whole recording)',
                    cal_gain=info['metadata']['calibration'][0],cal_offset=info['metadata']['calibration'][1])
            return dict(revision=revision,out=out,mode=info['mode'],n_samples=len(result['raw']))
        self._baseline_workspace.set_busy(True, 'Calculating and exporting current settings…')
        if self._controller.run_callable(job,label='baseline_correction_export'):
            self._pending,self._pending_sel='baseline_workspace_export',target
            self._baseline_workspace_job=(revision,target,stamp,units,signature)
            return True
        self._baseline_workspace.set_busy(False)
        self._baseline_workspace.set_status('Another analysis is running; export when it finishes.',warning=True)
        return False

    def _finish_baseline_workspace_export(
        self, obj: object, target: tuple[str, int] | None
    ) -> None:
        """Report an export without pretending it belongs to a later selection."""
        job, self._baseline_workspace_job = self._baseline_workspace_job, None
        self._baseline_workspace.set_busy(False)
        if not isinstance(obj, Mapping) or job is None:
            self._baseline_workspace.set_status(
                "Baseline correction export returned an unexpected result.", warning=True)
            return
        out = obj.get("out")
        if not isinstance(out, Mapping) or "data" not in out or "meta" not in out:
            self._baseline_workspace.set_status(
                "Baseline correction export did not produce its CSV and sidecar.", warning=True)
            return
        data, meta = Path(out["data"]), Path(out["meta"])
        message = (
            f"Wrote {int(obj.get('n_samples', 0)):,} baseline-correction samples to "
            f"{data.name}, with provenance in {meta.name}.")
        _revision, launched_target, launched_fp, launched_units, launched_recipe = job
        snapshot_matches = (
            target == launched_target and self._sel == launched_target and
            self._session.has_document(launched_target[0]) and
            self._background_source_stamp(*launched_target) == launched_fp)
        if snapshot_matches:
            settings_match = (
                self._selection_units() == launched_units and
                self._baseline_workspace_current_recipe_signature() == launched_recipe)
            if settings_match:
                self._baseline_workspace.set_status(message)
            else:
                # The file is valid and its sidecar records the launch-time recipe.
                # Say explicitly that the controls now describe a different output,
                # rather than allowing a late completion to look current.
                self._baseline_workspace.set_status(
                    message + " It uses the settings captured when export started; "
                    "the current baseline settings changed while it ran.",
                    warning=True)
        else:
            # The file is still valid — its sidecar names the launch-time calibration
            # snapshot — but do not overwrite the new target's workspace status with a
            # completion that it did not request.
            self.runRefused.emit(message + " It belongs to the recording/calibration snapshot at launch.")

    def _finish_baseline_workspace_preview(
        self, obj: object, target: tuple[str, int] | None
    ) -> None:
        """Install a completed compact comparison only on its original snapshot."""
        job, self._baseline_workspace_job = self._baseline_workspace_job, None
        self._baseline_workspace.set_busy(False)
        if not isinstance(obj, Mapping) or job is None:
            self._baseline_workspace.mark_preview_stale(
                "The comparison returned an unexpected result; refresh it again.")
            return
        revision, launched_target, launched_fp, launched_units, launched_recipe = job
        if (target != launched_target or self._sel != launched_target or
                int(obj.get("revision", -1)) != revision or
                not self._session.has_document(launched_target[0])):
            self._baseline_workspace.mark_preview_stale(
                "The recording changed while this comparison ran; refresh it for the current view.")
            return
        current_fp = self._background_source_stamp(*launched_target)
        if current_fp != launched_fp:
            self._baseline_workspace.mark_preview_stale(
                "Source, sample rate or calibration changed while this comparison ran; calculate it again.")
            return
        if (self._selection_units() != launched_units or
                self._baseline_workspace_current_recipe_signature() != launched_recipe):
            self._baseline_workspace.mark_preview_stale(
                "Baseline settings changed while this comparison ran; refresh it for "
                "the controls now on screen.")
            return
        preview = obj.get("preview")
        if not isinstance(preview, Mapping):
            self._baseline_workspace.mark_preview_stale(
                "The comparison did not contain plottable samples; refresh it again.")
            return
        warnings = tuple(str(item) for item in obj.get("warnings", ()) if str(item))
        mode = str(obj.get("mode", ""))
        self._baseline_workspace.set_preview(
            np.asarray(preview.get("time_s", ())), np.asarray(preview.get("raw", ())),
            np.asarray(preview.get("baseline", ())), np.asarray(preview.get("corrected", ())),
            units=str(obj.get("units", "")), mode=mode,
            message=(self._baseline_workspace_note(
                mode, bool(obj.get("runtime_enabled")), bool(obj.get("other_stages")), warnings)
                if obj.get('source', 'automatic') == 'automatic' else
                'Custom background comparison only — raw data and detector input are unchanged. '
                'Other processing stages are not included. ' + ' '.join(warnings)),
        )

    def _on_probe_requested(self) -> None:
        """Measure this recording's timescales off-thread and offer a proposal.

        NEVER on the GUI thread. The whole job this method dispatches -- conditioning,
        the probe, and the health second pass on what it proposes -- was measured at
        1.97 s (median of three presses) on the owner's 3 M-sample -600 mV apo file
        and 6.38 s on the 9 M-sample -700 mV file, and click-to-proposal wall time is
        within 60 ms of the callable, so that is the job, not the pump. (An earlier
        version of this docstring said "230 ms on the 3 M-sample apo file"; that
        number was ``ProbeResult.elapsed_s``, the PROBE STAGE alone, and it is what
        the ``baseline_probe`` docstring's table describes -- it was never the
        button.) A probe is exactly the kind of thing a user presses twice if the
        window stops repainting for two seconds.

        The probe runs on the quantitative CHARACTERIZATION trace rebuilt from the live
        form. That is the same chain classical detection uses for baseline and amplitude
        measurement, with high-pass omitted even when the orange candidate-localization
        preview includes it. A proposal measured on raw data would still size its
        windows against mains hum and other enabled conditioning the measurement path
        does not see. It is handed the polarity the detection form has settled on,
        because everything the probe measures is one-sided: `derive_polarity` reads +1
        on the owner's own drifting raw traces, and a probe pointed the wrong way
        measures the drift's dwell distribution instead of the events'.
        """
        if self._baseline.reference_mode() != "automatic" or self._baseline.reference_error():
            self._baseline.set_busy(False)
            self.runRefused.emit("Automatic window proposals are not used with a user open-pore reference.")
            return
        if self._sel is None:
            self._baseline.set_busy(False)
            return
        doc_id, channel = self._sel
        ch = self._session.calibrated(doc_id, channel)
        fs = ch.sample_rate_hz
        if fs is None:
            self._baseline.set_busy(False)
            self._baseline.set_gate(
                False, "This recording has no sample rate, so a window in seconds "
                       "has no meaning here.")
            return
        params = self._detection.params()
        pol = params.get("polarity")
        raw = np.asarray(ch.data)
        # Bound as a plain pure function, not through ``self``: the closure runs on the
        # worker thread and must not hold a widget. Unlike the orange preview's
        # candidate-localization trace, this quantitative path omits high-pass.
        condition = characterization_trace

        def job():
            # Conditioned INSIDE the job: the chain itself is ~120 ms on a 3 M-sample
            # recording, which belongs off the GUI thread with the probe rather than
            # in front of it.
            data, zero = condition(raw, float(fs), params), 0.0
            if params.get("normalize_enabled"):
                _, zero = conditioned_with_zero(
                    np.ascontiguousarray(raw, dtype=np.float32), float(fs),
                    characterization_params(params))
            with quoted_scale(normalized_unit(params), zero):
                return measure(data, zero)

        def measure(data, zero):
            from ..analysis.baseline import characterisation_baseline
            from ..analysis.baseline_probe import probe_and_propose
            proposal = probe_and_propose(data, float(fs), zero=zero,
                                         polarity=None if pol is None else int(pol))
            # ...AND THE VERDICT ON WHAT IT PROPOSES, in the same job.
            #
            # The six health checks used to be computed only by a DETECTION and read back
            # out of its provenance, so the block that justifies these windows appeared
            # only after the run they were supposed to inform — and on the Preprocess tab,
            # which the user has left by then. The confirmation click, which decides every
            # depth_pA in the table, was made blind.
            #
            # It is the same estimator, at the PROPOSED config, on the SAME quantitative
            # characterization trace, at the polarity the probe settled on, so the
            # checks shown here are the checks the detection will stamp — not an
            # approximation of them.
            # Measured cost of this second pass on the owner's own recordings: 560 ms
            # (-600 mV, 3.0 M samples), 2.6 s (-500 mV, 12.5 M), 3.8 s (-700 mV, 9.1 M),
            # roughly the probe again. It is off-thread and cancellable like everything
            # else on this controller, and it buys the one click in the app that must not
            # be guessed at.
            health = None
            try:
                checked = characterisation_baseline(
                    data, float(fs), config=proposal.config,
                    polarity=(int(proposal.probe.polarity)
                              if proposal.probe is not None else None),
                    health=True, cache=False)
                if pol is None:  # on Auto, a detection may take the other side (S11-10)
                    # No question: where the direction cannot be told, these checks are what
                    # condemns the windows.
                    checked, _ = follow_measured_direction(
                        checked, data, data, float(fs), k=_direction_vote_k(params),
                        config=proposal.config, cache=False, ask=None, zero=zero)
                health = checked.health
            except Exception:  # noqa: BLE001
                # A refusal here must not cost the user the proposal: an estimator that
                # will not run on these windows is exactly what the panel then says,
                # rather than swallowing the whole probe.
                health = None
            return (proposal, health)

        if self._controller.run_callable(job, label="baseline_probe"):
            self._pending, self._pending_sel = "probe", self._sel
        else:
            self._baseline.set_busy(False)   # refused: the spinner must not outlive the run

    @staticmethod
    def _recording_identity(source_key: str) -> str:
        """What this recording IS, for seeding: its bytes when they can be read.

        A PATH IS A NAME, NOT A RECORDING -- ``core.identity``'s opening line, and the
        reason :class:`~nanoscope.core.identity.SourceFingerprint` exists. Seeding off
        the source key made the published percentage a property of where the file sat.
        MEASURED, wired ``MainWindow``, the owner's -700 mV apo recording copied
        byte-for-byte to three names (all md5 ``1a4d0c62d443fd4fd235f72fd48c0356``),
        opened, channel 2 selected, nothing else touched: seeds
        **1592734707 / 1091228298 / 1722390092** -- three "reproducible" numbers for one
        recording. The tooltip's promise that pressing the button again reproduces the
        counts held only for a fixed path, so the figure published off a scratch copy is
        not the figure the owner sees when he opens his own file.

        SIZE + DIGEST, NOT ``mtime_ns``, and not ``n_samples``. ``mtime_ns`` is carried by
        the fingerprint for the MESSAGE only and is explicitly never a mismatch on its own
        -- copying a file preserves it and re-saving one in a sync folder changes it -- so
        letting it into the seed would re-seed a recording that had merely been touched.
        ``n_samples`` is not passed because it is the count a *document* loaded, and this
        method must answer the same way for the same bytes however they were opened.

        ``None`` back from :func:`fingerprint_source` means UNKNOWN, not "changed": a
        segment's persistent key is a ``segment_uid`` and not a file at all, and a source
        on a disconnected volume is unreadable. Both fall back to the source key, which is
        the pre-fix behaviour and is still stable for the whole life of that identity --
        so a segment reproduces too, it just reproduces off its uid instead of off bytes
        it does not have.

        TWO THINGS THIS IS NOT, both of which the reader should know:

        * **It runs on the GUI thread**, inside ``_on_null_requested``, before the job
          exists. Measured on the owner's own files, min of 7: **0.33 ms** on the 108 MB
          -700 mV recording and **0.33 ms** on the 150 MB -500 mV one -- the fingerprint
          reads three 256 KiB blocks regardless of size, so it is flat. That is a
          non-issue for a local disk and it is NOT a guarantee: a source on a sleeping
          external drive or an unresponsive mount can stall ``open``/``read`` for
          seconds, and :func:`fingerprint_source` catches ``OSError``, not slowness.
        * **It fingerprints the bytes on disk NOW, while the analysis runs on the bytes
          loaded THEN.** Re-export over the same filename while the recording is open and
          the next click seeds differently against unchanged in-memory data, so the
          tooltip's "pressing it again reproduces these counts" quietly stops being true
          until the file is reloaded. The load-time fingerprint the app already keeps
          (``MainWindow._restore_sources``) is the right input and is not reachable from
          a staticmethod on this panel.
        """
        from ..core.identity import fingerprint_source

        fp = fingerprint_source(source_key)
        if fp is None:
            return f"key:{source_key}"
        return f"bytes:{fp.size}:{fp.digest}"

    @staticmethod
    def _null_seed(target: tuple[str, int], settings: Mapping[str, Any]) -> int:
        """The seed the Null control runs under, derived from WHAT IS BEING MEASURED.

        `truth.null_control` draws its noise refill and every one of its AAFT surrogates
        from a single Generator, and handed ``rng=None`` that Generator is seeded from OS
        entropy. So the percentage this panel printed was a different percentage every
        time the button was pressed. Measured through this panel on the owner's -700 mV
        apo recording -- five clicks against the same 1164 real detections, nothing
        else touched:
        **17.0 / 24.0 / 20.3 / 13.8 / 19.0 %**, a 10.2-point spread on a number the reader
        takes for a property of the pore. (The battery of 2026-08-22 measured the same
        thing on the same file: 23.7 / 18.2 / 15.6 / 13.2 / 20.6 %.)

        Seeding is HALF the answer and this docstring is the other half's signpost: one
        seeded draw out of a distribution whose surrogate counts span 42 to 643 is a
        *reproducible* meaningless number unless the spread travels with it. That is
        :meth:`StatsPanel.set_fdr`'s job, and it needs the seed to do it -- so the seed
        is stamped into the result dict the job returns (``out["seed"]``), additively,
        the way every other provenance in this app travels with its number rather than
        beside it.

        WHY THIS SEED AND NOT A CONSTANT, AND NOT A COUNTER:

        * It is a function of the recording and of the settings, so **pressing the
          button again reproduces the number exactly** -- which is the whole claim -- while
          changing a setting draws a genuinely independent null instead of replaying one
          phase randomisation over every recording in the app.
        * It is derived from ``source_of(doc_id)``, not from ``doc_id`` itself: a doc_id
          carries a per-LOAD suffix, so closing and reopening the same file would
          otherwise re-seed it and the same recording would print a different rate
          tomorrow.
        * It is blake2b, not :func:`hash`, which is salted per process -- an app restart
          must not change a published number either.

        AND THE TWO HALVES THAT WERE WRONG THE FIRST TIME, both of which made this seed a
        function of something OTHER than what was measured:

        * **The recording is its bytes, not its path.** See :meth:`_recording_identity`:
          the source key is reduced to a content fingerprint, so three copies of one file
          under three names seed identically and a re-export over the same filename does
          not silently keep the old draw.
        * **``settings`` is EVERY setting that reaches the surrogate**, which is the whole
          detection form -- not the ``detect_events`` kwargs. The 8 ``DETREND_PARAM_KEYS``
          and 15 ``FILTER_PARAM_KEYS`` are stripped before the DETECTOR sees them, because
          they are not its kwargs; they are not stripped before the SURROGATE sees them,
          because :meth:`_surrogate_builder` runs ``preprocess_for_detection`` with the
          full form and the AAFT surrogates are drawn from *that* conditioned trace.
          Seeding off the stripped dict meant toggling the notch, the median, the
          high-pass or the Savitzky-Golay replayed the same phase randomisation while this
          docstring claimed a changed setting "draws a genuinely independent null".
          MEASURED, wired ``MainWindow``, -700 mV, channel 2: notch toggled -> seed
          **1592734707**, unchanged; median + high-pass + Savitzky-Golay + detrend all
          toggled on top of it -> **1592734707**, still unchanged. With surrogate counts
          spanning 19x inside a single run, a difference read as "the notch changed the
          false-positive rate" was mostly the draw the two runs shared.
        """
        from ..core.identity import source_of

        # The two CUSUM edge settings count only when they are NOT their defaults: a form
        # that never touched them is the form every CUSUM Null control was seeded from before
        # they existed, so its seed (and the number it reproduces) does not move. A Schmitt
        # study's dict has neither key (`DetectionPanel.surrogate_params`).
        settings = omit_default_cusum_edge_settings(settings)
        payload = repr((AnalysisPanel._recording_identity(source_of(str(target[0]))),
                        int(target[1]),
                        sorted((str(k), repr(v)) for k, v in settings.items())))
        return int.from_bytes(
            hashlib.blake2b(payload.encode("utf-8"), digest_size=4).digest(), "big")

    #: Null control runs the two detectors the Detection tab offers and refuses any
    #: other id. The combo cannot name one; this is for any other route to the handler.
    _NULL_DETECTORS_ONLY = "Null control works with the Schmitt and CUSUM detectors only."
    #: ...and CUSUM only with High-pass off (see :meth:`_on_null_requested`).
    _NULL_CUSUM_NEEDS_HIGHPASS_OFF = (
        "Null control with CUSUM needs High-pass off: with it on, the far edge of each "
        "event also fires in the opposite direction. Turn High-pass off and run it again.")

    def _on_null_requested(self, params: dict[str, Any]) -> None:
        """Run Null control WITH THE DETECTOR THE FORM NAMES.

        ``params`` is `DetectionPanel.surrogate_params()`: narrowed to the selected
        detector, with ``"detector"`` present only when it is not Schmitt.

        * **Schmitt** (no ``detector`` key, or ``detect.schmitt``): the lines this
          handler always ran -- the same kwargs filter, the same recording builder, the
          same `null_control` call with no ``detector=``. Existing Schmitt numbers and
          seeds do not move. A ``detector`` key is not a `detect_events` argument and
          is left out of the kwargs, so a dict that names ``detect.schmitt`` runs; the
          button's own dict carries no such key and its call is unchanged.
        * **CUSUM**: the call a CUSUM Detect makes. The kwargs come from
          `modules.detector_kwargs`, which forwards ``merge_gap_s=None`` (the Schmitt
          filter drops ``None``, and CUSUM would then merge at its own 0.5 ms default
          although the form says "off"). The baseline is the Baseline panel's, resolved
          by the same `baseline_config_from_params` a run uses. On Auto polarity the
          detector measures the sign itself.

        TWO REFUSALS, both through ``runRefused`` and both before anything starts:

        * **A detector that is neither Schmitt nor CUSUM.** It used to fall into the
          Schmitt branch, die on the worker with an unexpected-keyword ``TypeError``,
          and would otherwise have filed a Schmitt count under the foreign id.
        * **CUSUM while High-pass is enabled on the form** (``hp_enabled``), on Auto
          polarity and with an override alike. The study detects on the high-passed
          trace, where the far edge of each event also fires in the opposite direction.
          On Auto the detector's vote on that trace can be reversed -- a CUSUM Detect
          does not trust it and re-measures the direction without the High-pass
          (`modules._run_highpass_dual_path`) -- so the study ran the other way from
          the table beside it. With an override the direction is right and the
          opposite-direction count the readout leads with is still the far edges, not
          noise. The Schmitt study is not refused: it runs as it always did.

        The result is stamped on the worker with the detector and its two thresholds,
        beside the seed, so the readout can say what was measured and
        :meth:`_sync_surrogate_readouts` can show it only under that detector's table.
        The CUSUM stamp also carries ``filter_cutoff_hz`` (``None`` when the low-pass is
        off): the low-pass changes how often CUSUM fires on noise, so the readout names
        it beside k and h.
        """
        if self._refuse_reference_surrogate(params):
            return
        module_id = str(params.get("detector") or _MODULE_ID)
        if module_id not in (_MODULE_ID, _CUSUM_MODULE_ID):
            self.runRefused.emit(self._NULL_DETECTORS_ONLY)
            return
        if module_id == _CUSUM_MODULE_ID and params.get("hp_enabled"):
            self.runRefused.emit(self._NULL_CUSUM_NEEDS_HIGHPASS_OFF)
            return
        if self._sel is None:
            return
        if module_id == _CUSUM_MODULE_ID:
            from ..analysis.detect_cusum import detect_events_cusum
            # The Baseline panel's block joins the form, as on Detect (`_form_params`):
            # it is what the detector's baseline is resolved from, and -- through the
            # seed line below -- a setting that reaches the surrogate.
            params = {**params, **self._baseline.params()}
            # ``baseline_config`` joins these on the worker (see ``job``).
            kw = {k: v for k, v in detector_kwargs(params, module_id).items()
                  if k != "polarity"}
            build = self._surrogate_builder(params, detector_measures_polarity=True)
            detector: Any = detect_events_cusum
            thresholds = {"cusum_k": params.get("cusum_k"),
                          "cusum_h": params.get("cusum_h"),
                          # The cutoff the detector is handed in ``kw``; None is "off".
                          "filter_cutoff_hz": params.get("filter_cutoff_hz"),
                          # The edge settings it is handed, only where they are not the
                          # defaults: the readout names them, and says nothing for a run
                          # that never touched them (`_fdr_detector_label`).
                          **omit_default_cusum_edge_settings(
                              {k: params[k] for k in CUSUM_EDGE_DEFAULTS if k in params})}
        else:
            build = self._surrogate_builder(params)
            # ``detector`` is this panel's routing key, never a `detect_events`
            # argument. The button's dict has none, so its kwargs are what they were.
            kw = {k: v for k, v in params.items()
                  if k not in ("polarity", "detector") and k not in DETREND_PARAM_KEYS
                  and k not in FILTER_PARAM_KEYS and v is not None}
            detector = None
            thresholds = {"k_in": params.get("k_in"), "k_out": params.get("k_out")}
        # SEED FROM ``params``, THE WHOLE FORM -- not from ``kw``. ``kw`` is what the
        # DETECTOR takes; ``build`` closes over ``params`` and conditions the trace the
        # surrogates are drawn from with all of it. See :meth:`_null_seed`.
        seed = self._null_seed(self._sel, params)

        def job():
            from ..analysis.truth import null_control
            # A dict copy so the stamps are this panel's annotation and never a
            # mutation of what `null_control` handed back.
            rec = build()
            if detector is None:
                # The Schmitt call shape, unchanged: no ``detector=``.
                out = dict(null_control(rec, detect_kwargs=kw, rng=seed))
            else:
                # The Baseline panel's block, resolved by the resolver a run uses and
                # ON THE WORKER, where a run resolves it: a value the estimator refuses
                # then reaches the user as the same "Analysis failed" box Detect shows,
                # not as an exception inside a button's slot.
                cfg = baseline_config_from_params(params)[0]
                out = dict(null_control(
                    rec, detect_kwargs={**kw, "baseline_config": cfg}, rng=seed,
                    detector=detector))
            out["seed"] = int(seed)
            out["detector"] = module_id
            out["thresholds"] = dict(thresholds)
            # On Auto the CUSUM detector measured it, and `null_control` hands it back.
            looked = rec.polarity if rec.polarity is not None else out.get("polarity")
            if looked is not None:
                out.update(self._study_direction(looked, params))
            return out

        if self._controller.run_callable(job, label="null_control"):
            self._pending, self._pending_sel = "null", self._sel

    #: The map plants events that are fractions of the open-pore current. High-pass takes that
    #: current out of the trace, and every cell then read 0 %.
    _RECOVERY_NEEDS_HIGHPASS_OFF = (
        "Recovery map needs High-pass off: the events it plants are fractions of the open-pore "
        "current, which High-pass removes. Turn High-pass off and run it again.")

    def _on_recovery_requested(self, params: dict[str, Any]) -> None:
        if self._refuse_reference_surrogate(params):
            return
        if str(params.get("detector") or _MODULE_ID) != _MODULE_ID:
            # The map is the Schmitt detector's efficiency; it divides the dwell
            # likelihood, so a map measured with the wrong detector biases tau silently.
            self.runRefused.emit(self._RECOVERY_SCHMITT_ONLY)
            return
        if self._sel is None:
            return
        if params.get("hp_enabled"):
            self.runRefused.emit(self._RECOVERY_NEEDS_HIGHPASS_OFF)
            return
        build = self._surrogate_builder(params)
        kw = {k: v for k, v in params.items()
              if k != "polarity" and k not in DETREND_PARAM_KEYS
              and k not in FILTER_PARAM_KEYS and v is not None}

        def job():
            from ..analysis.truth import recovery_map
            rec = build()
            out = recovery_map(rec, detect_kwargs=kw)
            out.attrs.update(self._study_direction(rec.polarity, params))
            return out

        if self._controller.run_callable(job, label="recovery_map"):
            self._pending, self._pending_sel = "recovery", self._sel

    # -- Suggest settings (off-thread; measures this recording's own noise, proposes, changes nothing) --
    #: The refusals, as the sentences the status bar says (``runRefused``) and the window shows.
    _SUGGEST_NO_SELECTION = "Select a current recording and channel first."
    #: Suggest settings measures the two detectors the Detection tab offers, as Null control does.
    _SUGGEST_DETECTORS_ONLY = "Suggest settings works with the Schmitt and CUSUM detectors only."
    #: ...and only with High-pass off, for BOTH detectors. The false events are counted in the
    #: direction opposite to the events, and on a high-passed trace the far edge of every real
    #: event crosses the baseline that way: the count is then of event edges, not of noise, and
    #: on auto the direction vote itself can come out reversed (the reason CUSUM's Null control
    #: is refused there, see :meth:`_on_null_requested`). The Schmitt studies run with High-pass
    #: on because they count on an event-free trace; this measurement cannot.
    _SUGGEST_NEEDS_HIGHPASS_OFF = (
        "Suggest settings needs High-pass off: with it on, the far edge of each event also "
        "crosses the baseline the other way, and this measurement counts its false events on "
        "that side. Turn High-pass off and measure again.")
    #: Said among a result's notes when Baseline drift uses the Savitzky-Golay baseline. That
    #: method's fit is pulled into a deep, long event and leaves the trace on the far side of
    #: the baseline for as long as its window (0.2 s by default), which the 2 ms the analysis
    #: leaves out around each deep event does not reach. Measured on synthetic recordings
    #: (`detector_tuning._Study.false_events`): with 150 events a minute of 1 to 50 ms and 10 to
    #: 30 sigma the Schmitt suggestion moved from start 5 to start 7; with 100 a minute of 1 to
    #: 10 ms and 6 to 14 sigma it did not move, and block median, percentile, ASLS, event-masked
    #: median and robust median did not move it in either. Stricter than needed is the safe
    #: side, so this is said, not refused (High-pass, which makes the limit unreachable, is).
    _SUGGEST_SAVGOL_DETREND_NOTE = (
        f"{STAGE_TITLES['detrend']} is set to “{DETREND_METHOD_LABELS['savgol']}”. Beside a "
        "deep, long event that method leaves the trace on the far side of the baseline for as "
        "long as its window, well beyond the 2 ms left out around each deep event, and what "
        "was found there was counted as false events. The suggestion may therefore be stricter "
        "than this recording needs; the other Baseline drift methods did not do this in tests "
        "on synthetic recordings.")
    _SUGGEST_BUSY = ("A settings suggestion is already being measured. Wait for it to finish, "
                     "or press Cancel in the status bar.")
    _SUGGEST_STOPPED = "Measuring stopped before it finished. Nothing was changed."
    #: The name of the undo step "Use these values" makes (Edit ▸ Undo "Use suggested settings").
    _SUGGEST_STEP_LABEL = "Use suggested settings"

    def _init_suggest_settings(self) -> None:
        """What makes a shown suggestion out of date, and the name of "Use these values"' undo
        step. The moments that count are the ones the un-run mark and the stale chip already
        listen to: any Detection or Preprocess parameter, the baseline settings, which form is
        on screen (another recording or table), the recording's calibration and time base."""
        for signal in (self._detection.paramsChanged, self._baseline.paramsChanged,
                       self.formArrived, self._session.calibrationChanged,
                       self._session.sampleRateChanged):
            signal.connect(self._refresh_suggest_dialog)
        self._detection.suggestionApplied.connect(
            lambda _keys: self._name_form_step(self._SUGGEST_STEP_LABEL))

    def _suggest_refusal(self, params: Mapping[str, Any], shortest_s: float | None = None) -> str:
        """The sentence that refuses a settings suggestion on ``params`` now, or ``""``.

        Said once through ``runRefused`` (the studies' channel: the status bar) and returned,
        so the window can show the same words. Nothing has started when this says no. The
        reference mode, the detector and High-pass are the three studies' own rules
        (:meth:`_refuse_reference_surrogate`, :meth:`_on_null_requested`); the run gate is the
        same ``_gate_for`` Detect asks, and a batch or another analysis holding the analysis
        domain is refused by the controller when the job is submitted
        (:meth:`_on_suggest_measure`)."""
        def refuse(sentence: str) -> str:
            self.runRefused.emit(sentence)
            return sentence

        if self._sel is None:
            return refuse(self._SUGGEST_NO_SELECTION)
        runnable, reason = self._gate_for(*self._sel)
        if not runnable:
            return refuse(reason)
        self._last_refusal = ""
        if self._refuse_reference_surrogate(params):     # says its own sentence
            return self._last_refusal
        module_id = str(params.get("detector") or _MODULE_ID)
        if module_id not in (_MODULE_ID, _CUSUM_MODULE_ID):
            return refuse(self._SUGGEST_DETECTORS_ONLY)
        if params.get("hp_enabled"):
            return refuse(self._SUGGEST_NEEDS_HIGHPASS_OFF)
        if shortest_s is not None:
            problem = self.dwell_interval_problem(
                {"min_dwell_s": shortest_s, "max_dwell_s": params.get("max_dwell_s")})
            if problem:
                return refuse(f"Suggest settings refused — {problem}")
        return ""

    def _on_suggest_requested(self, params: dict[str, Any]) -> None:
        """The Detection tab's "Suggest settings…": open its window. Nothing is measured until
        Measure, and the same refusals are asked again then (the form can move meanwhile).

        ``params`` is `DetectionPanel.surrogate_params()`, as Null control gets it."""
        if self._suggest_refusal(params):
            return
        from .suggest_settings_dialog import MEASURING, SuggestSettingsDialog

        dialog = self._suggest_dialog
        if dialog is None:
            dialog = self._suggest_dialog = SuggestSettingsDialog(self)
            dialog.measureRequested.connect(self._on_suggest_measure)
            dialog.useRequested.connect(self._on_suggest_use)
        # A new opening starts clean; one that is still on screen, still measuring, or holds
        # an answer that landed while it was closed is shown as it is.
        fresh = not (dialog.isVisible() or dialog.state() == MEASURING or self._suggest_unseen)
        dialog.set_context(**self._suggest_context(params), fresh=fresh)
        self._suggest_doc = self._sel[0]
        self._suggest_unseen = False
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        self._refresh_suggest_dialog()

    def _suggest_context(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """What the window says it is about: the detector, the recording and channel, and the
        form's Min dwell (what "Shortest event to keep" starts at)."""
        doc_id, channel = self._sel
        doc = self._session.document(doc_id)
        return {"detector": detector_name(str(params.get("detector") or _MODULE_ID)),
                "recording": f"{doc.display_name} · {doc.meta.channels[channel].name}",
                "form_min_dwell_s": float(params.get("min_dwell_s") or 0.0)}

    def _suggest_signature(self) -> tuple | None:
        """Everything a measurement depends on, to compare for equality: the recording and
        channel, its calibration and sample rate, the Detection form narrowed to the selected
        detector (the Preprocess chain, the thresholds, the dwell and merge limits, polarity) and
        the baseline settings. The window's own two inputs are not part of it. None with no
        recording."""
        if self._sel is None or not self._session.has_document(self._sel[0]):
            return None
        doc_id, channel = self._sel
        params = {**self._detection.surrogate_params(), **self._baseline.params()}
        params.pop("baseline_param_source", None)    # who chose the windows, not what they are
        return (self._sel,
                tuple(self._session.calibration(doc_id, channel).fingerprint()),
                float(self._session.document(doc_id).meta.sample_rate_hz or 0.0),
                tuple(sorted((str(k), repr(v)) for k, v in params.items())))

    def _refresh_suggest_dialog(self, *_args) -> None:
        """The form, the recording or the chain moved: a result on screen is for settings that
        are no longer there ("Out of date"), a window with no result follows the form (detector
        name, recording, Min dwell), and a recording that is gone takes the window with it."""
        dialog = self._suggest_dialog
        if dialog is None or self._suggest_applying:
            return
        if self._sel is None or not self._session.has_document(self._sel[0]):
            self._close_suggest_dialog()
            return
        from .suggest_settings_dialog import IDLE, RESULT

        # The window keeps the title and recording line of a result or a run it shows, and
        # follows the form (Min dwell) in every state.
        dialog.set_context(**self._suggest_context(self._detection.surrogate_params()))
        if dialog.state() == IDLE:
            self._suggest_doc = self._sel[0]
        elif dialog.state() == RESULT and self._suggest_measured_for is not None:
            # What the form is NOW against what the result was measured for, and against what
            # the form held once the values were taken: out of date only while it is neither
            # (an Undo of "Use these values" puts the form back where the result is current).
            now = self._suggest_signature()
            if now == self._suggest_measured_for:
                dialog.mark_current()
            elif now == self._suggest_taken_for:
                if not dialog.is_taken():
                    dialog.mark_taken()
                    dialog.set_detected(self._compute_chain_status().kind == "match")
            else:
                dialog.mark_out_of_date()

    def _close_suggest_dialog(self) -> None:
        """Close the window and forget what it showed (its recording closed or none is selected)."""
        dialog = self._suggest_dialog
        self._suggest_measured_for = self._suggest_taken_for = None
        self._suggest_unseen = False
        self._suggest_doc = None
        if dialog is not None:
            dialog.close()
            dialog.reset()

    def _on_suggest_measure(self, false_per_min: float, shortest_s: float,
                            shortest_changed: bool) -> None:
        """The window's Measure: refuse in a sentence, or start the job through the controller.

        The recording is built ON THE WORKER from the same conditioned trace the studies use
        (:meth:`_surrogate_builder`). The direction is the user's override when there is one. On
        Auto the recording is handed over with none, for both detectors, and the analysis has
        the selected detector measure it on the real trace and holds it, as CUSUM's Null control
        does.
        ``detect_kwargs`` are what a Detect run hands the detector for this form (the Baseline
        panel's windows as one `BaselineConfig`, resolved on the worker; ``None`` for a limit
        that is off, as a run passes it), without the direction and the conditioning keys.

        The seed follows what is measured (the recording's bytes, the whole form, the two
        inputs), so pressing Measure again on the same things gives the same answer."""
        dialog = self._suggest_dialog
        if dialog is None:
            return
        if self._pending == "suggest":
            self.runRefused.emit(self._SUGGEST_BUSY)
            return
        params = {**self._detection.surrogate_params(), **self._baseline.params()}
        refused = self._suggest_refusal(params, shortest_s)
        if refused:
            dialog.say(refused)         # nothing started: a result on show stays on show
            return
        module_id = str(params.get("detector") or _MODULE_ID)
        form_min_dwell_s = float(params.get("min_dwell_s") or 0.0)
        build = self._surrogate_builder(
            params, detector_measures_polarity=params.get("polarity") is None)
        kw = {k: v for k, v in detector_kwargs(params, module_id).items() if k != "polarity"}
        # The kwargs keep the FORM's Min dwell: "Now" is measured with exactly the form, and the
        # analysis measures every candidate with the shortest event asked for and reports Min
        # dwell as one of the suggested settings when the two differ (both detectors). A value
        # typed here that equals the form's is not a change.
        shortest_changed = bool(shortest_changed) and abs(float(shortest_s) - form_min_dwell_s) > 1e-12
        seed = self._null_seed(self._sel, {**params, "_suggest_false_per_min": float(false_per_min),
                                           "_suggest_shortest_dwell_s": float(shortest_s)})
        launch = _SuggestLaunch(self._sel, self._suggest_signature(),
                                (float(false_per_min), float(shortest_s)), bool(shortest_changed),
                                form_min_dwell_s)
        # What the analysis cannot know (it is handed the conditioned trace, not the chain):
        # said with its own notes, so the window and the copied summary both carry it.
        chain_notes = ((self._SUGGEST_SAVGOL_DETREND_NOTE,)
                       if params.get("detrend_enabled") and params.get("detrend_method") == "savgol"
                       else ())

        def job(report):
            from dataclasses import replace

            from ..analysis import detector_tuning as tuning

            detect_kwargs = {**kw, "baseline_config": baseline_config_from_params(params)[0]}
            # On Auto the recording goes over with NO direction and the analysis lets the
            # selected detector measure it on the real trace, as a Detect run on Auto does,
            # then holds it (`detector_tuning`, "WHICH WAY THE EVENTS RUN").
            rec = build()

            def progress(fraction: float, message: str = "") -> None:
                report(min(1.0, max(0.0, float(fraction))), str(message))

            request = tuning.TuningRequest(
                module_id=module_id, detect_kwargs=detect_kwargs,
                target_false_per_min=float(false_per_min),
                shortest_dwell_s=float(shortest_s), seed=int(seed))
            suggestion = tuning.suggest_settings(rec, request, progress=progress)
            if chain_notes:
                suggestion = replace(suggestion, notes=(*suggestion.notes, *chain_notes))
            return suggestion

        self._suggest_job = launch
        self._last_refusal = ""
        if self._controller.run_callable(job, label="suggest_settings", wants_progress=True):
            self._pending, self._pending_sel = "suggest", self._sel
            self._suggest_measured_for = self._suggest_taken_for = None
            # What the window will say this run is about: the recording and detector measured.
            dialog.set_context(**self._suggest_context(params))
            self._suggest_doc = self._sel[0]
            dialog.begin_measuring()
        else:
            # The run gate said no (a batch or another analysis holds it) and said so itself.
            self._suggest_job = None
            dialog.say(self._last_refusal or
                       "The measurement could not start. Nothing was changed.")

    def _finish_suggest(self, obj: object, target: tuple[str, int] | None) -> None:
        """The job's answer: into the window, judged against the form as it is NOW (the user
        can have moved on while it measured)."""
        launch, self._suggest_job = self._suggest_job, None
        dialog = self._suggest_dialog
        if launch is None or dialog is None or target is None or target != launch.target:
            return      # its recording was closed, or the window is gone: nothing to show it in
        from ..analysis.detector_tuning import SettingsSuggestion

        if not isinstance(obj, SettingsSuggestion):
            dialog.show_problem("The measurement did not return a result. Nothing was changed.")
            return
        dialog.show_result(obj, asked=launch.asked, shortest_changed=launch.shortest_changed,
                           form_min_dwell_s=launch.form_min_dwell_s)
        self._suggest_measured_for, self._suggest_taken_for = launch.signature, None
        self._refresh_suggest_dialog()
        if not dialog.isVisible():
            self._suggest_unseen = True
            self.statusMessage.emit(
                "Suggest settings has finished. Open Suggest settings… to read it.")

    def _suggest_stopped(self, sentence: str) -> None:
        """A measurement ended with no answer (cancelled, replaced, failed): the window is
        usable again and says so."""
        self._suggest_job = None
        if self._suggest_dialog is not None:
            self._suggest_dialog.show_problem(sentence)

    def _on_suggest_use(self, values: dict[str, float]) -> None:
        """The window's Use these values: write them into the Detection form as a typed edit
        would, and nothing else (`DetectionPanel.apply_suggested_settings`). The form moves
        on purpose here, so the window is told that rather than left to judge its own result
        out of date."""
        dialog = self._suggest_dialog
        if dialog is None:
            return
        self._suggest_applying = True
        try:
            self._detection.apply_suggested_settings(values)
        except ValueError as exc:
            sentence = f"Nothing was changed: {exc}"
            self.runRefused.emit(sentence)
            dialog.say(sentence)
            return
        finally:
            self._suggest_applying = False
        self._suggest_taken_for = self._suggest_signature()   # the result stands for this form too
        dialog.mark_taken()
        self.statusMessage.emit("The suggested settings are in the form. Nothing was detected: "
                                "press Detect to run them.")

    def _announce_discarded(self, res: AnalysisResult) -> None:
        """Say that an answer arrived for a recording that is no longer there.

        The two cases read differently and the user's next move differs with them, so they
        are two sentences: the recording was CLOSED (nothing to do), or it is still open but
        this answer belongs to an earlier LOAD of it — which is the case that used to install
        silently and wrongly, and the one where "run it again" is the actual remedy.
        """
        from ..core.identity import source_of

        source = source_of(res.doc_id)
        live = self._session.doc_id_for_source(source)
        # The reopened document's own display name when there is one (a segment's is the
        # user's, not its synthetic path); otherwise the file name, which is all that is
        # left once the recording is gone.
        name = (self._session.document(live).display_name if live is not None
                else Path(source).name) or "that recording"
        if live is not None:
            self.runRefused.emit(
                f"“{name}” was closed and reopened while that run was in flight, so its "
                f"answer describes a recording that is no longer loaded. It was discarded "
                f"— run it again on the recording that is open now.")
        else:
            self.runRefused.emit(
                f"“{name}” was closed while that run was in flight; its answer was "
                f"discarded.")

    # -- controller results ----------------------------------------------------------------------
    def _on_controller_finished(self, obj: object) -> None:
        pending, self._pending = self._pending, None
        # The target the job was LAUNCHED on — a surrogate study takes seconds and the user
        # may have moved on. Its answer belongs to that recording, not to the current one.
        target, self._pending_sel = self._pending_sel, None
        if isinstance(obj, AnalysisResult):
            # Detection (and any AnalysisResult) is stored on the MAIN THREAD here; the
            # resulting resultsChanged drives _on_results_changed to refresh + redraw.
            #
            # ...but ONLY if THE LOAD it was computed on is still open. A detection that
            # lands after its document was closed is a result about nothing: close_document
            # has already run ResultStore.drop_doc, so storing it would re-populate the store
            # for a dead document and mark the session dirty.
            #
            # ``doc_id`` now names the LOAD, not the path (core.identity), which is what
            # makes this check true rather than merely usually true. It used to pass for a
            # DIFFERENT load of the same file: close the recording mid-detection, reopen it —
            # at another range, or after re-exporting it — and the stale answer installed
            # itself onto the new document. Measured: a 100,000-sample detection landing on a
            # re-opened 4,000-sample load, all five events past the end of the file and
            # ``analyzed_duration_s`` 1.0 s against a true 0.04 s, so the capture rate was
            # wrong by 25x with nothing on screen to say so.
            # A run started from the form lands on the form that made it, which then holds
            # no un-run edits (`_on_results_changed`); the key it was started on says where.
            launched_from, self._form_run_from = self._form_run_from, None
            launched_as, self._form_run_state = self._form_run_state, None
            if self._session.has_document(obj.doc_id):
                own = pending in ("detect", "ml_detect")
                self._landing_form_run = launched_from if own else None
                self._landing_form_state = launched_as if own else None
                try:
                    self.install_detection_result(obj)
                finally:
                    self._landing_form_run = self._landing_form_state = None
            else:
                self._announce_discarded(obj)
            return
        # ...and only if that recording is still open. Same rule as the detection sink above:
        # a file's doc_id is its path, so an answer stored under a closed document would
        # re-attach to it on its next open and present a stale eta(t) / FDR as fresh.
        if target is not None and not self._session.has_document(target[0]):
            target = None
        if pending == "distribution_fits":
            self._finish_distribution_fits(obj, target)
        elif pending == "open_pore_reference_preview":
            self._finish_reference_preview(obj, target)
        elif pending == "baseline_workspace_preview":
            self._finish_baseline_workspace_preview(obj, target)
        elif pending == "baseline_workspace_export":
            self._finish_baseline_workspace_export(obj, target)
        elif pending == "probe":
            # A probe belongs to the recording it was measured on. The user is free to
            # select another one while it runs, and a proposal that landed on the wrong
            # file would be applied to it with a confirming click -- the same class of
            # defect the surrogate studies below are keyed against.
            self._baseline.set_busy(False)
            # The probe job returns (proposal, health): the windows it offers AND the
            # estimator's verdict on them, so the confirmation click is not blind (see
            # the job in :meth:`_on_probe_requested`). A bare BaselineProposal is still
            # accepted — a project restored from a session that predates this, and every
            # test that hands the panel a proposal directly, must keep working.
            proposal, health = obj if isinstance(obj, tuple) and len(obj) == 2 \
                else (obj, None)
            if target is not None and self._sel == target and isinstance(
                    proposal, BaselineProposal):
                self._baseline.set_proposal(proposal)
                self._baseline.set_health(health, measured_for="proposal")
                # Remember the OFFER beside showing it. If the user accepts it over the
                # refusal, the standing mark that acceptance raises has to survive the
                # user navigating to another recording and back, and the only honest way
                # to raise that mark again is to replay this exact pair — the proposal
                # and the health that condemned it. See `_restore_baseline_mark`.
                self._baseline_offer = (target, proposal, health)
        elif pending in ("remeasure", "compare"):
            # NOT gated on ``target``/``self._sel``: a re-measure belongs to the
            # RESULT it was launched for, which is tracked separately. Gating it on
            # the selection would silently drop the answer when the user clicked
            # another recording during the seconds it takes -- leaving the table
            # marked stale, the click apparently ignored, and no way to tell that
            # from a failure.
            if isinstance(obj, RemeasureResult):
                self._on_remeasure_finished(obj, install=(pending == "remeasure"))
            else:
                self._remeasure_target = None
                self._remeasure_curation = None
                self._remeasure_params = None
        elif pending == "manual_rebuild":
            # Belongs to the TABLE it was launched for, not to the selection (see
            # `_finish_manual_rebuild`), exactly like the re-measure above.
            self._finish_manual_rebuild(obj)
        elif pending == "merge_all":
            # NOT gated on ``target``/``self._sel``, for the reason the re-measure
            # branch above is not: the merge belongs to the RESULT it was launched for,
            # which `_merge_job` tracks. Gating it on the selection would drop the whole
            # job in silence whenever the user clicked another recording during it.
            self._finish_merge_all(obj)
        elif pending == "sweep":
            self._show_sweep(obj)
        elif pending == "null" and isinstance(obj, dict):
            if target is not None:
                # Filed, then judged like every other repoint: it is shown only if the
                # table on screen is the detector it was measured with.
                self._fdr[target] = obj
                self._sync_surrogate_readouts()
                tag = str(obj.get("detector") or _MODULE_ID)
                if self._sel == target and tag != self._study_detector():
                    # The table on screen is another detector's (the user moved the
                    # combo while it ran, or it is an ML, Manual or Reconciled table).
                    # Kept, not shown -- and said, or the click reads as ignored. It
                    # says where the result is shown, not "show that table": there
                    # may be no such table yet.
                    name = detector_name(tag)
                    self.statusMessage.emit(
                        f"Null control finished for {name}; it is shown with a {name} "
                        f"table.")
        elif pending == "recovery":
            if target is not None:
                self._recovery[target] = obj
                self._sync_surrogate_readouts()
                if self._sel == target and self._study_detector() != _MODULE_ID:
                    # The map is the Schmitt detector's and the table on screen is
                    # not a Schmitt table (the user moved on while it ran): it is
                    # kept and the efficiency box stays grey. Said, like the hidden
                    # Null control result above, or the click reads as ignored.
                    self.statusMessage.emit(self._RECOVERY_LANDED_ELSEWHERE)
        elif pending == "suggest":
            # Into its window, not into the project: a suggestion is read and taken or not.
            self._finish_suggest(obj, target)

    #: What the last install carried over from the table it replaced (tests and the batch
    #: summary read it); ``None`` when nothing was carried.
    last_carry_report: CarryReport | None = None
    #: ``last_carry_report`` in words, for the line that names what a re-run destroyed.
    last_carry_sentence: str = ""

    def install_detection_result(self, res: AnalysisResult, *, announce: bool = True,
                                 batch_form: Mapping[str, Any] | None = None
                                 ) -> CarryReport | None:
        """Store a finished detection, keeping the hand-made events of the table it replaces.

        THE one door a detector's answer goes through (the single Run and the batch pass), so a
        re-run no longer throws away what a person drew: each hand-made row is re-measured under
        the new run, labels move onto a detection of the same event, and the status line says
        what was kept and what was left out (`manual_events.carry_hand_rows`). It runs on the GUI
        thread, once, only when the old table holds hand-made rows; the cost is one
        whole-recording baseline for the new run's signal (about 0.3 s per 3 M samples)."""
        report = None
        installed = res
        old = (None if res.module_id in (MANUAL_MODULE_ID, CONSENSUS_MODULE_ID)
               else self._session.results.get(res.doc_id, res.channel, res.module_id))
        if (old is not None and isinstance(old.payload, EventSet)
                and isinstance(res.payload, EventSet)
                and hand_made_mask(old.payload.df).any()):
            name = detector_name(res.module_id)
            try:
                signal, fs = self._active_signal(
                    res.payload.provenance, strict=True, key=(res.doc_id, res.channel))
                if signal is None or fs is None:
                    raise ValueError("this channel has no samples or no sample rate")
                units = self._session.calibrated(res.doc_id, res.channel).units or "pA"
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
                try:
                    events, report = carry_hand_rows(
                        res.payload, old.payload.df, signal, fs=float(fs), units=units,
                        old_module_id=res.module_id)
                finally:
                    QtWidgets.QApplication.restoreOverrideCursor()
                installed = reconcile_result(res, events)
            except Exception as exc:  # noqa: BLE001 — the run's answer must still land
                report = None
                installed = res
                self.runRefused.emit(
                    f"The hand-made events in the previous {name} table could not be carried "
                    f"into the new one ({exc}). Undo brings the previous table back.")
        self.last_carry_report = report
        self.last_carry_sentence = (
            "" if report is None else
            report.sentence(detector_name(res.module_id), len(installed.payload.df)))
        # BEFORE the install: the history's own line about what this run destroyed arrives
        # during `add_result` and appends this sentence to itself (MainWindow), so it must not
        # be overwritten afterwards. With nothing destroyed, this stays the status line.
        if announce and report is not None:
            self.statusMessage.emit(self.last_carry_sentence)
        # A batch's table lands with the form the pass was launched from (``batch_form``): a
        # first table ran a recording's draft only when that draft is this form (`_landing_ran`).
        self._landing_batch_form = None if batch_form is None else dict(batch_form)
        try:
            self._session.add_result(installed)
        finally:
            self._landing_batch_form = None
        return report

    def _on_controller_failed(self, _msg: str) -> None:
        pending = self._pending
        failed_target = self._pending_sel
        self._pending = None   # MainWindow shows the message box
        self._pending_sel = None
        if pending == "suggest":
            # The window says it too: the box MainWindow raises is modal and goes away.
            self._suggest_stopped(f"Measuring failed: {_failure_sentence(_msg)} "
                                  "Nothing was changed.")
        if pending == "distribution_fits":
            self._fit_job = None
            self._stats.set_fit_busy(False)
            self._stats.set_fit_text(
                f"Fitting failed: {_failure_sentence(_msg)} Previous fits are unchanged.")
        # Whatever raised, the result on screen is the one that was there before, and its
        # staleness is a fact about it, not about the job: re-judge it, so a launched
        # re-run that failed (a stored cutoff the declared rate refuses) cannot leave a
        # stale table standing with the banner it dismissed. Idempotent on every other
        # failure.
        res = self._stored_detection()
        if res is not None:
            self._check_staleness(res)
        if pending in ("remeasure", "compare") and self._remeasure_target is not None:
            # ONE TERMINAL MESSAGE PER STARTED JOB, on the failure path too. Every
            # baseline entry point emits ``('started', "Re-measuring N events…")`` and
            # MainWindow leaves it in the status bar until something replaces it, so a
            # raise inside the worker used to leave that sentence standing for the rest
            # of the session -- a job that had been discarded, still reading as running,
            # beside a modal the user has already dismissed. `_on_remeasure_finished`
            # guarantees this for every way of FINISHING; this is the way of failing.
            self._say_baseline(
                "failed",
                "Re-measure discarded: it could not finish. The table is unchanged.")
        # A re-measure that raised must not leave its target armed: the next
        # finished job of ANY kind would otherwise be able to reach the install
        # path with an answer that was never computed for it.
        self._remeasure_target = None
        self._remeasure_curation = None
        self._remeasure_params = None
        if pending == "manual_rebuild":
            self._manual_job = None
            self.runRefused.emit("The Manual table could not be rebuilt. It is unchanged.")
        # A 'Merge all' that raised says so ONCE, on this path as on the finishing one:
        # MainWindow leaves the "Merging N events…" line in the status bar until
        # something replaces it, so a silent exit reads as a job still running.
        if pending == "merge_all" and self._merge_job is not None:
            job, self._merge_job = self._merge_job, None
            self.mergeFinished.emit(
                MergeReport("failed", int(job[3]), int(job[3]), window_s=float(job[4])))
        self._merge_job = None
        # A probe that raised (an unrunnable filter cutoff, a detrend window longer
        # than the trace) must not leave the button reading "Measuring…" for ever --
        # a busy widget that never comes back is indistinguishable from a hang, and
        # the panel refuses a second probe while it thinks one is in flight.
        self._baseline.set_busy(False)
        if pending in ("baseline_workspace_preview", "baseline_workspace_export"):
            self._baseline_workspace_job = None
            self._baseline_workspace.set_busy(False)
            if failed_target == self._sel:
                self._baseline_workspace.mark_preview_stale(
                    f'Background calculation refused: {_failure_sentence(_msg)} '
                    'Previous comparison and raw data are unchanged.')

    def _on_controller_cancelled(self) -> None:
        self.forget_pending_job()

    def _on_controller_replaced(self, label: str) -> None:
        """The controller dropped the job in flight to start ``label``: forget what was
        recorded about the dropped one.

        A replaced job reaches none of the terminal slots above, so without this its records
        outlived it. The Merge-all check-list and the re-measure target are what
        ``study_event_bridge._assert_idle`` reads as "an operation is running": after Detect
        replaced a Merge-all or a Re-measure the Manual and Acid studies refused to prepare a
        review for the rest of the session with nothing running (S8-THREAD2), and a probe
        replaced by Detect left its button reading "Measuring…" for as long as the recording
        stayed selected (S8-THREAD1).

        Runs inside the controller's ``start()`` / ``run_callable()``, before the caller has
        recorded the NEW job — it does that once the controller has said yes — so clearing
        the records cannot touch the new job's. The two busy buttons are the exception: the
        launch lights them BEFORE it asks the controller (the widget does so on the click),
        so a button is released only when the job taking over does not need it lit. A
        comparison replaced by an export keeps its button; a probe replaced by Detect loses it.

        Nothing the dropped job still says can undo this: the controller's sender guard
        discards its stale terminal signals (see ``AnalysisController._stop``), so none reaches
        :meth:`_on_controller_finished` to take the new job's ``_pending`` for its own."""
        dropped = self._pending
        self._forget_job_records()
        if label not in _BASELINE_BUSY_JOBS:
            self._baseline.set_busy(False)
        if label not in _WORKSPACE_BUSY_JOBS and hasattr(self, "_baseline_workspace"):
            self._baseline_workspace.set_busy(False)
            if dropped in ("baseline_workspace_preview", "baseline_workspace_export"):
                # set_busy(False) leaves the line it lit ("Calculating comparison in the
                # background…") standing; say what became of the comparison instead.
                self._baseline_workspace.mark_preview_stale(
                    "Another analysis took over before this finished — refresh comparison "
                    "to run it again.")

    def forget_pending_job(self) -> None:
        """Drop the record of the in-flight controller job. Public because
        ``AnalysisController.abort()`` deliberately emits NOTHING, so a Cancel driven
        from the status bar (or a session clear) never reaches
        :meth:`_on_controller_cancelled` — and a ``_pending`` left pointing at an
        abandoned sweep is exactly the state in which a later answer gets routed to the
        wrong study. MainWindow calls this from its cancel path; the panel does not
        reach for the window. A job REPLACED by another is announced by the controller
        itself: see :meth:`_on_controller_replaced`."""
        self._forget_job_records()
        # Same reason as in :meth:`_on_controller_failed`: an abandoned probe must
        # release the button, or Cancel leaves it saying "Measuring…" indefinitely.
        self._baseline.set_busy(False)
        if hasattr(self, "_baseline_workspace"):
            self._baseline_workspace.set_busy(False)

    def _forget_job_records(self) -> None:
        """Everything recorded about the in-flight job — the records only, not the busy
        buttons. Split out because a REPLACEMENT must clear these but may not clear a button
        the incoming job has already lit."""
        if self._pending == "distribution_fits":
            self._stats.set_fit_busy(False)
            self._stats.set_fit_text("Fitting cancelled. Previous fits are unchanged.")
        if self._pending == "suggest":
            # Cancelled, or replaced by another analysis: no answer is coming, and the
            # window must not go on saying "Measuring…".
            self._suggest_stopped(self._SUGGEST_STOPPED)
        self._fit_job = None
        self._pending = None
        self._pending_sel = None
        self._remeasure_target = None
        self._remeasure_curation = None
        self._remeasure_params = None
        # An abandoned 'Merge all' must not leave a check-list behind for a LATER answer
        # to be validated against — the same rule, for the same reason, as the
        # re-measure snapshots above it.
        self._merge_job = None
        self._baseline_workspace_job = None
        self._manual_job = None

    def _show_sweep(self, sweep_df) -> None:
        try:
            dlg = SweepDialog(sweep_df, self)
        except Exception:  # a malformed sweep frame must not crash the panel
            return
        dlg.kChosen.connect(self._detection.k_in.setValue)
        dlg.exec()

    # -- results display -------------------------------------------------------------------------
    def _on_results_changed(self, doc_id: str, module_id: str) -> None:
        # resultsChanged carries (doc_id, module_id) but not the channel, so a write to a
        # sibling channel used to be fetched by the selected channel's: its own older table of
        # that module took the screen and, with it, the channel's remembered table (a Batch
        # detect on channel 0 put channel 1's old Schmitt over its CUSUM). The session says
        # which channel it is announcing; a write to another one changes nothing shown here.
        if self._sel is None or doc_id != self._sel[0]:
            self._table_landed_elsewhere(doc_id, module_id)
            return
        written = self._session.announcing
        if (written is not None and written[0] == doc_id and written[2] == module_id
                and written[1] != self._sel[1]):
            self._table_landed_elsewhere(doc_id, module_id)
            return
        # A source table can be replaced while its derived Reconciled snapshot is on
        # screen (Undo/Redo, a scripted install, or another detector run). Preserve and
        # re-judge that snapshot instead of silently switching away from the warning it
        # now needs to show. The updated source remains available in the result selector.
        shown = self._stored_detection()
        if (shown is not None
                and shown.module_id == CONSENSUS_MODULE_ID
                and module_id != CONSENSUS_MODULE_ID
                and module_id in self._reconciliation_input_fingerprints(shown)):
            self._check_staleness(shown)
            return
        if module_id in _DETECTION_MODULE_IDS:
            res = self._session.results.get(doc_id, self._sel[1], module_id)
            if (self._hold_shown is not None and shown is not None
                    and self._hold_shown == (shown.doc_id, shown.channel, shown.module_id)
                    and module_id != shown.module_id):
                self._sync_result_selector()
                return
            if (res is not None and module_id != MANUAL_MODULE_ID and shown is not None
                    and shown.module_id == MANUAL_MODULE_ID
                    and self._chosen_table.get(self._sel) == MANUAL_MODULE_ID):
                # The user chose Manual for this channel and is working in it: a detector
                # finishing (or a Schmitt undo) must not pull the table out from under
                # their cursor. The selector learns the new table; the status line says so.
                self._sync_result_selector()
                n = len(res.payload.df) if isinstance(res.payload, EventSet) else 0
                self.statusMessage.emit(
                    f"{detector_name(module_id)} finished: {n:,} "
                    f"event{'s' if n != 1 else ''}. Choose it in the Table selector to see it.")
                return
            if res is not None:
                # The form that leaves is the one in the widgets: the store holds the new
                # table already, so `form_key` names it before the form has followed.
                old, new = self._form_shown, self._form_key_showing(res)
                if self.landing_launched_run and old == new and old in self._edited_since_run:
                    # Changed while the run worked, the last change perhaps still in its
                    # pause: it is a step before the landing re-seeds the form, or the
                    # re-seed adopts it without one and the step before it has nothing left
                    # to change.
                    self.formLeaving.emit(old)
                # A recording and channel's first table lands on the key that stood for
                # it, ``(doc, ch, None)`` (design §3.4). Only a table BORN here: a re-run of
                # a table that existed lands from a batch while the combo shows a detector
                # with no table, and taking that form's edit with it lost it (S10-FORM2).
                first = (old is not None and new is not None and old[2] is None
                         and new[:2] == old[:2] and not self.table_put_back
                         and (self._session.announcing is None
                              or self._session.announcing_new))
                made_here = (self._landing_form_run is not None
                             and self._landing_form_run == old and (new == old or first))
                if (new == old or first) and self._typed_while_running(old, self.form_state()):
                    # Changed while the run was in flight, so the run did not take it: it
                    # stays on the form, edited, over the new seed (a first table takes it as
                    # its draft, below).
                    self._form_dirty, self._form_seed = True, None
                elif made_here or (first and self._made_from_form_on_screen(res)):
                    # A run this panel started from the form lands on the form that made
                    # it (Detect, Run ML, Re-measure; not a batch run, an undo, or the
                    # banner's Re-run, which replays the stored run): that form holds no
                    # un-run edits any more, and the key's draft goes (design §5.2). So
                    # does a first table another door made from the form as it stands.
                    self._form_dirty = False
                    self._form_drafts.pop(new, None)
                self._leave_form(old, new)
                if first:
                    # `_leave_form` filed the form that stood for the table as a draft of NO
                    # table, which nothing would ever take out again. The table is the one
                    # that draft stood for, so the draft moves to it and `_fill_form` puts it
                    # back over the seed: an edit nobody ran stays on the form, edited, as on
                    # a table that already existed (the owner's answer to 13.4 Q6). Its steps
                    # move with it (`formArrived`). A run from the form consumed it above, and
                    # a batch launched from this form ran it (`_landing_ran`): it is seeded.
                    self._move_first_draft(old, new, res)
                with self._writing_form():
                    # A freshly (re-)computed detection becomes the active one shown, so
                    # its events populate the table/overlays regardless of which detector
                    # produced them.
                    self._set_active_detection(module_id)
                    self._list_follows_table(module_id)
                    # ...and the form follows the table, here as on selection change and
                    # project reopen: "the settings on the tab are the settings that
                    # produced the table on screen" (`_seed_form_from`). This signal also
                    # carries Edit ▸ Undo/Redo (`EventHistory.undo` installs the restored
                    # run through `session.add_result`, the same door as everything else),
                    # which used to leave the NEWER run's stages ticked over the restored
                    # table — Detect then re-ran with filters the shown events never had.
                    # Guarded by identity, exactly like `set_selection`'s same-target
                    # branch: a redraw of the result the form was already seeded from must
                    # not stamp over what the user has dialled in since -- nor may a new
                    # result of the same table, while the form holds edits nobody has run
                    # (`_fill_form`).
                    if new != old or res is not self._seeded_from:
                        self._seeded_from = res
                        self._fill_form(res)
                    self._show_result(res)
                self._arrive_form(old)
        elif module_id in ("fit.dwell", "fit.depth"):
            self._refresh_fit_text()

    def _table_landed_elsewhere(self, doc_id: str, module_id: str) -> None:
        """A table landed on a recording and channel this panel is not showing (a batch run, or
        a Detect that lands after a look away). The panel never arrives at it, so what
        :meth:`_on_results_changed` does for a table born on screen does not happen: the form
        that stood for the table, ``(doc, ch, None)``, stays filed as a draft of no table, and
        nothing would ever take it out. It is the new table's draft now, as on screen (13.4
        Q6), unless what landed ran it: the form's own run, or a batch launched from that
        same form (`_move_first_draft`). The steps made on that form change hands in
        MainWindow (`_on_table_landed`).

        Only for a table BORN by this landing: a re-run of a table that already existed did
        not come from that form, which keeps its edit (design 13.4 Q6; S10-FORM2)."""
        written = self._session.announcing
        if (written is not None and written[0] == doc_id and written[2] == module_id
                and module_id in _DETECTION_MODULE_IDS and self._session.announcing_new
                and not self.table_put_back):
            stood_for_it, key = (doc_id, written[1], None), (doc_id, written[1], module_id)
            if (self._landing_form_run == stood_for_it and not self._typed_while_running(
                    stood_for_it, self._form_drafts.get(stood_for_it))):
                self._form_drafts.pop(stood_for_it, None)
            self._move_first_draft(stood_for_it, key, self._session.results.get(*key))

    def _move_first_draft(self, old: tuple[str, int, None], new: tuple[str, int, str],
                          res: AnalysisResult | None) -> None:
        """Table ``res`` (key ``new``) is the first its recording and channel have got: the
        draft of no table, ``old``, becomes its draft, unless the landing ran it.

        The draft first takes the knobs the detector combo re-seeded for ANOTHER detector
        (`_knobs_toward`): under 13.4 Q3 that re-seed is no edit, and a Schmitt table kept
        CUSUM's min dwell and merge gap as "Settings changed" that no Undo could take back.
        What it moved is kept for the steps that change hands with the draft
        (`first_table_carry`), so an Undo of them cannot put those knobs back either. A draft
        whose only difference from what ran was that re-seed was run, and goes. A value the
        user typed is never taken for the re-seed's (`_draft_defaulted`)."""
        draft = self._form_drafts.pop(old, None)
        defaulted = self._draft_defaulted.pop(old, None)
        self._first_table_moves.pop(new, None)
        if draft is None or res is None or self._landing_ran(draft):
            return
        moves = self._knobs_toward(res, draft, defaulted)
        if moves:
            draft["detection"].update({key: now for key, (_was, now) in moves.items()})
            self._first_table_moves[new] = moves
            # ...put there by the app, as the combo's re-seed is.
            if defaulted is not None:
                defaulted.update({key: now for key, (_was, now) in moves.items()})
        if not self._landing_ran(draft):
            self._form_drafts[new] = draft
            # The record goes with the draft: dropped, the draft put back read every knob
            # as typed, and the look-aways it rode treated the app's knobs as the user's.
            self._draft_defaulted[new] = defaulted

    def _knobs_toward(self, res: AnalysisResult, state: Mapping[str, Any],
                      defaulted: Mapping[str, Any] | None) -> dict[str, tuple[Any, Any]]:
        """The detector combo's rule (`DetectionPanel._on_detector_changed`) for a form that
        meets a table of the other threshold detector without the combo moving:
        ``{knob: (value, the table's)}`` for each knob the two share that ``state`` still
        holds at the OTHER detector's default. The table's value, not its detector's default,
        is what takes its place: it is what the seed would have put there.

        Only a knob the app put there, ``defaulted`` (`_form_defaulted`): a merge gap of
        0.5 ms typed on a Schmitt form is the user's, and stays. ``None`` (a draft a project
        put back) cannot tell them apart, and takes the rule by value alone."""
        detection, params = state.get("detection"), res.params or {}
        if (res.module_id not in DetectionPanel._DETECTOR_DEFAULTS
                or not isinstance(detection, Mapping)):
            return {}
        moves: dict[str, tuple[Any, Any]] = {}
        for other_id, theirs in DetectionPanel._DETECTOR_DEFAULTS.items():
            if other_id == res.module_id:
                continue
            for key, default in theirs.items():
                if key not in detection or key not in params:
                    continue
                value, table = detection[key], params[key]
                try:
                    # ``None`` is "off" (`DetectionPanel.params`), the merge gap's 0.
                    if defaulted is not None and (key not in defaulted or not _near(
                            float(value or 0.0), float(defaulted[key] or 0.0))):
                        continue
                    if _near(float(value or 0.0), default) and float(value or 0.0) != float(
                            table or 0.0):
                        moves[key] = (value, table)
                except (TypeError, ValueError):
                    continue
        return moves

    def first_table_carry(self, key: tuple[str, int, str | None]) -> dict[str, tuple]:
        """What the arrival of first table ``key`` moved in the draft it took,
        ``{knob: (value, value it took)}`` (`_move_first_draft`), handed out once: MainWindow
        carries it into the steps that change hands with that draft."""
        return self._first_table_moves.pop(tuple(key), {})

    def _landing_ran(self, draft: Mapping[str, Any]) -> bool:
        """Whether the table landing now ran the form ``draft`` holds: a batch launched from
        that very form (`_landing_batch_form`), every part of it -- the ML form, the frequency
        intents and the baseline reference as much as the detection settings, which is all a
        Schmitt or CUSUM pass records. A batch made from another form, a hand-made table and an undo's
        install ran no draft (13.4 Q6); the form's own run is `_landing_form_run`'s."""
        launched = self._landing_batch_form
        plain = self._plain_form_state
        return launched is not None and plain(draft) == plain(launched)

    def _made_from_form_on_screen(self, res: AnalysisResult) -> bool:
        """Whether threshold table ``res``, a first table landing on screen by a door that is
        neither the form's own run nor a batch (a script's ``add_result`` of a run made from
        `_form_params`), recorded the form as it stands: every setting a run of it reads,
        value for value. It ran every edit the form holds, as Detect would have, so they are
        no un-run edit to keep over it (13.4 Q6); kept, an open-pore reference the table
        restores came back from a look away as typed, not restored. Not when the ML form,
        which no threshold table records, was edited since this key's seed, nor when a draft
        came back in place of a seed: those keep the draft (`_landing_ran`)."""
        seed = self._form_seed
        if (self._landing_batch_form is not None or seed is None
                or res.module_id not in (_MODULE_ID, _CUSUM_MODULE_ID)
                or self.form_state().get("ml") != seed.get("ml")):
            return False
        # A table that recorded neither CUSUM edge setting was made with their defaults
        # (`CUSUM_EDGE_DEFAULTS`), so for those two an absent key is the default, not a miss.
        params, plain = {**CUSUM_EDGE_DEFAULTS, **(res.params or {})}, self._plain_form_state
        return all(key in params and plain(params[key]) == plain(value)
                   for key, value in self._form_params().items())

    def take_results_widget(self) -> QtWidgets.QWidget:
        """Hand the results surface to a host (MainWindow's Results dock). Only the Qt
        parent changes; this panel still owns every widget, signal and slot in it."""
        self.layout().removeWidget(self._results_host)
        return self._results_host

    def results_height_for_rows(self, rows: int) -> int:
        """Height of the results surface at which ``rows`` table rows are visible.

        Layout arithmetic, so it answers before the window is shown."""
        host = self._results_host.layout()
        margins = host.contentsMargins()
        table = self._table
        view = table.view
        spacing = table.layout().spacing()
        return int(
            margins.top() + margins.bottom()
            + self._results_toolbar.maximumHeight() + host.spacing()
            + self._results_status.maximumHeight() + host.spacing()
            + self.results_tabs.tabBar().sizeHint().height()
            + table.selection_label.sizeHint().height() + spacing
            + view.horizontalHeader().sizeHint().height()
            + view.horizontalScrollBar().sizeHint().height()
            + 2 * view.frameWidth()
            + int(rows) * view.verticalHeader().defaultSectionSize())

    def _on_stale_shown(self, shown: bool) -> None:
        # One slot, two occupants: the grey count while the table is current, the amber
        # line while it is stale.
        self._results_summary.setVisible(not shown)
        self.staleLineShownChanged.emit(bool(shown))

    def _set_merge_shown(self, shown: bool) -> None:
        if shown:
            self.results_tabs.setCurrentIndex(0)
        self._merge_scroll.setVisible(bool(shown))

    def _sync_results_presence(self, present: bool, count: int = 0) -> None:
        self._results_present = present
        if not present:
            self._result_notice.hide()
            self._results_summary.setText(_RESULTS_EMPTY_TEXT)

    def show_result_summary(self) -> None:
        """Reveal the existing summary/fit controls without rerunning analysis."""
        if self._results_present:
            self.resultsRevealRequested.emit()
            self.results_tabs.setCurrentIndex(1)
            if not self._stats.warnings_label.isHidden():
                area = self.results_tabs.widget(1)
                label = self._stats.warnings_label
                area.ensureWidgetVisible(label)
                # ...and, while it shows headlines, the switch under it: the headlines are
                # only a way in, and a dock this short would otherwise leave the way to the
                # full sentences just below the edge. (Not once it is open: the block is long
                # then, and the switch is at its far end.)
                toggle = self._stats.warnings_toggle
                if not toggle.isHidden() and not toggle.isChecked():
                    area.ensureWidgetVisible(toggle, 50, 4)
                # THE HEADING WINS when both do not fit. Bringing the switch into view
                # scrolls the block's top out of it, and a reader sent here by "N
                # advisories" must land on the heading and the first advisory, not on the
                # tail of the third. (A block taller than the viewport is also centred by
                # ensureWidgetVisible; this puts its top at the top.)
                bar = area.verticalScrollBar()
                top = label.mapTo(area.widget(), QtCore.QPoint(0, 0)).y()
                if bar.value() > top:
                    bar.setValue(top)

    def _show_result(self, res: AnalysisResult) -> None:
        events = res.payload
        if not isinstance(events, EventSet):
            return
        # Materialise the 'added' marker (default False) on the shared df the moment a
        # detection is shown, so it round-trips through save/load + exports and the
        # score can read it even before the user hand-adds a missed event.
        ensure_added_column(events.df)
        self._sync_result_selector()
        # WHICH UNIT the table's currents are in, so its headers never say pA for a channel
        # that is in nA, or that declares nothing.
        self._table.set_units(result_units(self._session, res))
        self._table.set_events(events)
        # WHICH CLOCK the table's t_start_s is on, relative to the trace beside it. The
        # offset belongs to what is DRAWN (meta.t0_s + the layer's alignment nudge), so
        # it comes from the shared TraceView, and it is pushed on every result rather
        # than read once: opening another recording changes it (10.25 / 61.30 / 0 s on
        # the owner's three files) and a stale offset is a wrong label, not a missing one.
        self._table.set_clock_offset(
            self._trace_view.clock_offset_for(res.doc_id, res.channel))
        self._fill_summary(events)
        self._show_result_advisories(res)
        self._sync_results_presence(True, len(events.df))
        prov = events.provenance or {}
        # Pushed on EVERY result, present or absent (see `_show_polarity_evidence`) —
        # a detection whose provenance recorded no measurement is not a reason to keep
        # showing the last recording that did.
        self._show_polarity_evidence(prov.get("polarity_evidence"))
        # The baseline's own verdict on the run that produced this table -- a mask that
        # found nothing, a mask that swallowed the recording, a rough pass measuring
        # drift instead of events, a trace too short for the two-pass structure. Every
        # one of those regimes returns a finite, plausible, WRONG baseline with no
        # exception anywhere, so the checks are the only thing standing between the
        # user and a silently mis-measured depth column. Shown for the detection on
        # screen, Schmitt or ML alike, and read from provenance so a reopened project
        # still shows it.
        # ...and, BEFORE that block is pushed, whether the windows it describes were ones
        # the app itself refused and the user accepted anyway. The re-seed that puts those
        # windows back (`_seed_form_from`) has already run by the time a result is shown,
        # and it clears the mark that says so; this is where the mark comes back with them.
        # It must run FIRST: the replay puts the accepted proposal briefly back on offer,
        # which is a PROPOSAL-scope health block, and the detection-scope one below is the
        # verdict on the table on screen — the two are never interchangeable, so the last
        # word here has to be the detection's.
        self._restore_baseline_mark()
        self._baseline.set_health(prov.get("baseline_health"),
                                  measured_for="detection")
        # ...and the windows the run ACTUALLY used, when they are not the form's: a
        # clamped run on a short cut kept showing the asked-for 0.5 / 0.1 s (S7-DET3).
        self._baseline.set_run_windows(prov)

        # Overlays: remove the previous, then draw this result on the pane. The event SPANS are
        # drawn from the LIVE (curated) df so a reject persists on the trace across selection
        # round-trips (not just until the next edit); any NON-span overlay the module declared is
        # drawn from res.overlays as-is. _redraw_spans_from_df clears the tracked overlays first.
        self._clear_marker()
        self._redraw_spans_from_df()
        doc_id, channel = res.doc_id, res.channel
        for hint in res.overlays:
            if hint.kind is OverlayKind.SPAN:
                continue   # spans come from the curated df above, not the frozen detection snapshot
            self._overlay_ids.append(self._trace_view.add_overlay(doc_id, channel, hint))
        self._sync_confidence_track(res)

        self._check_staleness(res)
        self._refresh_fit_text()
        self._refresh_score()
        curation_only = res.module_id == CONSENSUS_MODULE_ID
        # A reconciled table is a derived curation surface. Its rows can come from
        # different conditioning chains and its membership provenance is cluster-shaped,
        # so geometry edits belong on a source table followed by a new reconciliation.
        self._measure.set_detection_present(
            not curation_only,
            _RECONCILED_EDIT_REFUSAL if curation_only else "",
        )
        self._merge.set_detection_present(
            not curation_only,
            _RECONCILED_EDIT_REFUSAL if curation_only else "",
        )
        # The Fit button is gated on exactly the same state as the merge controls: there is a
        # detection on this target to fit. It used to have no gate at all and reported the
        # failure into its own results box AFTER the click.
        self._stats.set_detection_present(True)
        # The study readouts belong to the DETECTOR of the table now on screen.
        self._sync_surrogate_readouts()
        self._follow_table_direction()

    def _show_result_advisories(self, res: AnalysisResult) -> None:
        """Keep recorded caveats and current advisory validity beside the summary.

        The quality check only validates its saved evidence against this table; it
        never reruns detection or silently qualifies an edited measurement. Hardware
        bandwidth describes the stored run, not today's acquisition editor values.
        All text stays in Summary/Details and the notice, outside plot artwork.
        """
        events = res.payload
        if not isinstance(events, EventSet):
            return
        provenance = events.provenance or {}
        warnings = tuple(dict.fromkeys(str(item) for item in (
            *res.warnings,
            *report_recording_messages(events.df, provenance),
            *acquisition_snapshot_messages(provenance),
        ) if str(item)))
        self._stats.set_warnings(warnings)
        n = len(warnings)
        # Short on the toolbar so the buttons beside it never clip on a narrow dock; the
        # long phrase is the accessible name and leads the tooltip.
        self._result_notice.setText(
            f'<a style="color:#ffb454" href="summary">⚠ {n} advisories</a>'
            if warnings else '')
        self._result_notice.setAccessibleName(f"Analysis advisories ({n})")
        # One headline bullet per advisory: a tooltip is a glance, and the sentences are on
        # the Summary tab, behind its "Show full text" switch.
        self._result_notice.setToolTip(
            f"Analysis advisories ({n}) — click to review them on the Summary tab.\n\n"
            + '\n'.join(f"• {advisory_headline(w)}" for w in warnings) if warnings else '')
        self._result_notice.setVisible(bool(warnings))

    def _show_polarity_evidence(self, evidence: Any) -> None:
        """THE ONLY WRITER of the Detection tab's "measured" polarity line — both answers.

        Both, in one method, because the defect was that only one of them had a writer.
        :meth:`_show_result` pushed the evidence when a detection's provenance carried a
        dict and NOTHING ever put the line back, so one recording's measurement —
        "blockade (down): 18 down / 0 up (confidence 1.00, measured)" — stayed on screen
        for a recording whose own events go the other way, with an empty event table
        beside it, and stayed after that recording was CLOSED, under a title reading "No
        channel selected".

        It is not a decorative readout. Polarity is the direction the whole depth column
        is measured against, this line is what a user consults before setting the
        override for a recording he has not detected yet, and it carries the word
        "measured" and a confidence of 1.00 — so a claim about the wrong file is read as
        a decisive statement about this one, and the wrong override "does not raise an
        error, it simply detects almost nothing" (the app's own manual).

        ``DetectionPanel.set_polarity_evidence`` stays the only writer of a MEASUREMENT;
        this is the only writer of its ABSENCE, and the text it restores is the widget's
        own initial "not yet measured", captured at construction (``_polarity_unmeasured``).
        The reset would sit better in ``panels.py`` as ``set_polarity_evidence(None)``;
        that file is not this change's to edit, and keeping both halves in this one method
        is what stops the pair from drifting in the meantime.
        """
        if isinstance(evidence, dict):
            self._detection.set_polarity_evidence(evidence)
            return
        self._detection.polarity_readout.setText(self._polarity_unmeasured)

    def _fill_summary(self, events: EventSet) -> None:
        df = events.df
        n = len(df)
        summary: dict[str, Any] = {
            "n_events": n,
            "n_accepted": int(df["accepted"].to_numpy(dtype=bool).sum()) if n else 0,
            "n_filter_limited": int(df["filter_limited"].to_numpy(dtype=bool).sum()) if n else 0,
            "n_pores": events.n_pores if n else 0,
        }
        # The fits drop accepted-AND-filter-limited events by default; show that
        # count next to the toggle so the user knows the fit's n before running it.
        if n:
            both = (df["accepted"].to_numpy(dtype=bool)
                    & df["filter_limited"].to_numpy(dtype=bool))
            self._stats.set_filter_limited_count(int(both.sum()))
        else:
            self._stats.set_filter_limited_count(0)
        try:
            summary["rate_hz"] = events.rate_hz()
        except ValueError:
            summary["rate_hz"] = None
        # A RATE MUST NAME THE ROWS IT COUNTED. `EventSet.rate_hz` divides ALL rows by
        # the analysed duration, and this table shows "n accepted" one row above it, so
        # the two disagreed whenever anything was curated out: -600 mV merged has 240
        # rows of which 239 are accepted (one `clipped_by_boundary`), and the Summary
        # read 4.008 Hz where the report's master table and the Voltage-dependence
        # panel both quote 3.992. Three surfaces, two denominators, nothing on screen
        # saying which. The panel now shows the accepted-only rate -- the same basis as
        # the other two surfaces -- and `rate_hz` stays as it was for the module scalar
        # that stamps it into provenance.
        summary["rate_accepted_hz"] = None
        dur = events.provenance.get("analyzed_duration_s")
        if n and dur:
            summary["rate_accepted_hz"] = float(
                df["accepted"].to_numpy(dtype=bool).sum()) / float(dur)
        # A MEDIAN MUST NAME THE ROWS IT COUNTED, exactly like the rate above it. These
        # four were taken over the WHOLE frame while "n accepted" and the rate beside
        # them were taken over the accepted rows, so rejecting the 30 deepest of 115
        # events moved "n accepted" 115 -> 85 and left "median depth (pA) 90.33" — a
        # number describing rows the curator had just thrown away — sitting directly
        # underneath it, byte-identical, with nothing on screen saying the two rows
        # count different sets. The Plots window opened on the same detection filters to
        # accepted events by default, so the two surfaces also disagreed about the same
        # column of the same table (FE-02).
        #
        # `EventSet.accepted` is the app's own answer to which rows a summary is over
        # ("Only curated-in events. This is what figures and fits should use"), and it
        # is the basis the Voltage-dependence panel's medians already use
        # (`voltage_dep._metric_value`, accepted_only=True). The labels in
        # `StatsPanel._SUMMARY_ROWS` say "accepted" so the basis is READ, not inferred.
        acc = df["accepted"].to_numpy(dtype=bool) if n else np.zeros(0, dtype=bool)
        adf = df[acc]
        if len(adf):
            summary["median_dwell_us"] = float(np.median(adf["dwell_s"].to_numpy())) * 1e6
            fractions = adf["frac_depth"].to_numpy(dtype=float)
            summary["median_frac_depth"] = (float(np.median(fractions[np.isfinite(fractions)]))
                                            if np.isfinite(fractions).any() else float("nan"))
            # A DEPTH DOES NOT TRAVEL ALONE. `frac_depth` is a ratio, and a ratio with
            # no numerator and no denominator on screen is a number the reader cannot
            # check: the summary showed dI/I0 and nothing else, so "measured against
            # what?" was answerable only by scrolling the event table sideways past two
            # constant text columns, or by exporting the provenance sidecar. These are
            # the SAME rows the two medians above are taken over, so the three numbers
            # are arithmetically consistent by construction.
            summary["median_depth_pA"] = float(np.nanmedian(adf["depth_pA"].to_numpy()))
            summary["median_baseline_pA"] = float(
                np.nanmedian(adf["baseline_pA"].to_numpy()))
        else:
            # Every row rejected (or nothing detected) is not a median of zero rows: the
            # rows read "—", the same as an empty detection, because there is no
            # accepted event to take a median of and inventing one over the rejected
            # rows is the defect this branch exists to avoid.
            summary["median_dwell_us"] = None
            summary["median_frac_depth"] = None
            summary["median_depth_pA"] = None
            summary["median_baseline_pA"] = None
        # ...and WHICH open-pore estimator produced them, read from the detection's own
        # provenance rather than from the live form: the form is what the NEXT run would
        # use, and after a parameter edit those are different windows. The export
        # sidecar already carries the fingerprint for exactly this reason; the surface
        # the user actually reads did not.
        summary.update(_baseline_summary_rows(events.provenance or {}))
        # The median SNR moves with curation; the noise it divides by belongs to the run.
        summary.update(_snr_summary_rows(df, events.provenance))
        # ...and in WHAT UNIT. The amplitude rows used to be captioned "(pA)" no matter
        # what channel produced them — on an HDF5 whose loader note reads "Units are not
        # declared in this file. Magnitudes suggest nA" the Summary asserted picoamps
        # while the PSD window on the same channel printed "(units unknown)". The panel
        # is handed the unit the table's numbers were measured in, which a gain edit does
        # not change (`result_units`), and says "units unknown" when there is none, which
        # is what every other read-out in the app already does (FE-04).
        shown = self._stored_detection()
        self._stats.set_units(result_units(self._session, shown)
                              if shown is not None and shown.payload is events
                              else self._selection_units())
        self._stats.set_summary(summary, events.provenance)
        # The Results status line's count. This is its one writer, and it reruns on every
        # curation through `_refresh_summary_from_table`.
        self._results_summary.setText(
            f"{n:,} event{'s' if n != 1 else ''} · {summary['n_accepted']:,} accepted")

    def _selection_units(self, target: tuple[str, int] | None = None) -> str:
        """The units the selected channel's numbers are in, or ``""`` when undeclared.

        ``calibration.target_units`` when the user has set one, else the file's
        ``raw_units`` — the same two-step, in the same order, as
        ``trace_view._effective_units``, so the y-axis of the trace and the caption on
        the Summary cannot name one channel two ways. Never raises and never guesses: a
        panel with no selection, a document that has closed under it, or a channel index
        the meta does not carry all read as "undeclared", which the labels state.
        ``target`` asks it of another ``(doc_id, channel)`` than the selection.
        """
        target = target or self._sel
        if target is None:
            return ""
        doc_id, channel = target
        try:
            cal = self._session.calibration(doc_id, channel)
            info = self._session.document(doc_id).meta.channels[channel]
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            return ""
        return str(getattr(cal, "target_units", "") or getattr(info, "raw_units", "") or "")

    def _refresh_summary_from_table(self) -> None:
        """Curation edits the acceptance in place; recompute the accepted count."""
        if self._sel is None:
            return
        res = self._stored_detection()
        if res is not None and isinstance(res.payload, EventSet):
            self._fill_summary(res.payload)
            self._show_result_advisories(res)
            # The accepted count is what a stored fit is judged against, and this is the one
            # place every in-place curation lands (table click, key, Inspector, Gallery).
            self._refresh_fit_text()

    def _on_acceptance_changed(self, *args) -> None:
        """Any curation edit (from the table or a routed Event Inspector decision on the shared df)
        refreshes the accepted summary AND redraws the span overlays so only the accepted events
        stay shaded — curation flows to the trace, exactly as it flows to exports/plots. It also
        re-scores the detector, since accepting/rejecting a detection moves it between TP and FP.

        AND IT RECORDS THAT A PERSON RULED. ``accepted`` is only half a curation: the
        status a row reports is derived from (``review``, ``accepted``), so an event a
        curator accepted read 'unreviewed' — indistinguishable from one nobody had ever
        looked at — until this call landed. THE ONE SITE, deliberately: every single-row
        accept/reject in this panel goes through ``EventTable``'s model, whose write
        announces ``acceptanceChanged``, so the Event Inspector's routed decision
        (:meth:`set_event_accepted`) and a click on the table's own checkbox are the same
        door. A second call inside ``set_event_accepted`` would be a second writer for
        one gesture.

        BEFORE THE FORWARD, so the ruling reaches the undo stack. ``eventAcceptanceChanged``
        is what MainWindow checkpoints on (it is connected to this signal AFTER this slot,
        and Qt delivers direct connections in connection order), so the review write is in
        the frame the checkpoint snapshots. Recorded beside it instead, Ctrl+Z would walk
        the acceptance back and leave the reviewedness standing.
        """
        self._mark_rows_reviewed_by_id(args[0] if args else None)
        self._refresh_summary_from_table()
        self._redraw_spans_from_df()
        self._refresh_score()

    def _mark_rows_reviewed_by_id(self, event_id: object) -> None:
        """Record that a person ruled on ``event_id``, on the LIVE frame. Best effort.

        ``mark_reviewed`` takes POSITIONS, not labels (an event table's index is not
        guaranteed unique), so the id is resolved to positions here — every row carrying
        it, which is one row on any frame this app builds.

        Never raises into a curation gesture: a checkbox that throws because the frame is
        mid-rebuild would lose the accept the user actually asked for, and the reviewed
        half is the smaller loss of the two. ``mark_reviewed`` returns 0 and touches
        nothing when there is nothing to mark, so a no-op costs an empty checkpoint at
        worst — never a phantom undo step.
        """
        if event_id is None or self._sel is None:
            return
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return
        df = res.payload.df
        if "event_id" not in df.columns or len(df) == 0:
            return
        try:
            rows = np.flatnonzero(
                df["event_id"].to_numpy(dtype=np.int64) == int(event_id))
            if rows.size:
                clear_curation_conflicts(df, rows)
                mark_reviewed(df, rows=rows)
        except Exception:                                   # noqa: BLE001
            return

    # -- item 13: the full-recording map, cut by subpopulation -----------------------------------
    def set_subpop_labels(self, assignment: Mapping[int, int] | None) -> None:
        """Colour the event spans by subpopulation, or (``None``) go back to one amber shade.

        ``assignment`` maps ``event_id`` -> subpopulation id and is READ FROM a finished
        :class:`~nanoscope.analysis.subpop_report.SubpopReport` by ``MainWindow``, which is the
        only thing here that knows what a report is. Nothing is computed on this side and
        nothing is stored on the events frame: the colouring is a VIEW of an analysis result,
        and writing it into the shared df would make a provisional mixture assignment look like
        a measured column that survives to the exports.

        An id this map does not name (an event the gate dropped, or one added since the run)
        keeps the "in no class" grey :mod:`~nanoscope.gui.categorical` gives every negative id,
        rather than silently borrowing class 0's colour.
        """
        self._subpop_labels = None if assignment is None else {
            int(k): int(v) for k, v in dict(assignment).items()}
        self._redraw_spans_from_df()

    def subpop_labels(self) -> dict[int, int] | None:
        """The installed event_id -> subpopulation map, or ``None``."""
        return None if self._subpop_labels is None else dict(self._subpop_labels)

    def _redraw_spans_from_df(self) -> None:
        """Rebuild the SPAN overlay from the ACCEPTED events in the shared df.

        ``detect.schmitt`` emits exactly one overlay (a SPAN over every event), so replacing the
        panel's tracked span overlay with an accepted-only span is lossless. The single selected
        MARKER is tracked separately (``_marker_id``) and untouched here.

        WITH A SUBPOPULATION MAP INSTALLED THIS BECOMES ONE HINT PER CLASS, NOT ONE PER EVENT.
        That is the whole reason the colouring is affordable: the anti-``10k-LinearRegionItem``
        design gives one batched graphics item per hint, so four subpopulations over eleven
        hundred events cost four items and four paints -- the same order as the single amber
        overlay it replaces, and not the 1076 the obvious per-event colouring would cost. Every
        hint keeps ``label="events"``, because every one of them IS the detection's span overlay;
        the class travels in ``color`` and in ``name`` (see :class:`OverlayHint`).
        """
        if self._sel is None:
            return
        doc_id, channel = self._sel
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return
        df = res.payload.df
        self._clear_overlays()
        if len(df) == 0:
            return
        accepted = df["accepted"].to_numpy(dtype=bool)
        starts = df["start_idx"].to_numpy(dtype=np.int64)[accepted]
        stops = df["end_idx"].to_numpy(dtype=np.int64)[accepted]
        if starts.size == 0:
            return   # nothing accepted -> no shaded spans (an honest empty overlay)
        for hint in self._span_hints(df, accepted, starts, stops):
            self._overlay_ids.append(self._trace_view.add_overlay(doc_id, channel, hint))
        # The edges a person moved or drew, marked over the same accepted spans. Built here,
        # beside the spans, so every path that redraws the spans -- a curation edit, a mask
        # drag, Revert, a merge, an undo -- redraws the marks from the same rows.
        for hint in self._edge_hints(df, accepted):
            self._overlay_ids.append(self._trace_view.add_overlay(doc_id, channel, hint))
        # ...and the fitted sub-state levels ON TOP of those spans, whenever a level fit
        # is stored for this selection. Tracked in the same _overlay_ids list, so every
        # path that clears/rebuilds the spans clears/rebuilds the levels with them. Not those
        # of a table on the scale of Normalize, which the trace here is not on.
        step = None if normalized_unit(res.payload.provenance) else self._level_step_hint(df)
        if step is not None:
            self._overlay_ids.append(self._trace_view.add_overlay(doc_id, channel, step))

    #: The level ink's ONE name (overlays.STEP_LEVEL_HEX — the inspector's _CUSUM_HEX
    #: is the same import). render_step overrides the hint's colour with it anyway
    #: (how a level reads is the SURFACE's call, and that renderer says why), so this
    #: value no longer decides any paint — but a hint declaring the retired green
    #: would be a false record of what is drawn, and the one-name rule is exactly how
    #: the inspector and the trace were stopped from drifting apart about level colour.
    _LEVEL_HEX = STEP_LEVEL_HEX

    def _level_step_hint(self, df) -> OverlayHint | None:
        """One STEP hint for the stored CUSUM level fit, or ``None`` when there is none.

        Read from the SAME store entry the inspector and the export read
        (``"fit.levels"``), passed through the SAME reconciler the inspector and the
        export pass it through (a level group whose parent span moved is dropped, not
        drawn wrong), and filtered to the ACCEPTED events only — the exact set whose
        spans are shaded above. Until this producer existed, ``OverlayKind.STEP`` was
        declared in the enum and emitted by nothing: sub-state levels were visible in
        the Event Inspector and invisible on the main trace (owner note #18).
        """
        if self._sel is None:
            return None
        doc_id, channel = self._sel
        res = self._session.results.get(doc_id, channel, "fit.levels")
        if res is None or tuple(res.calibration_fingerprint) != tuple(
                self._session.calibration(doc_id, channel).fingerprint()):
            return None     # measured on another calibration: not a level of this trace
        if self._level_fit_check is not None and not self._level_fit_check(doc_id, channel, df):
            return None     # fitted on another detector's table of this recording and channel
        levels = res.payload
        if levels is None or getattr(levels, "empty", True):
            return None
        from ..analysis.cusum import reconcile_levels
        kept, _dropped = reconcile_levels(levels, df)
        if kept is None or kept.empty:
            return None
        acc_ids = df.loc[df["accepted"].astype(bool), "event_id"].astype(np.int64)
        kept = kept[kept["event_id"].astype(np.int64).isin(set(acc_ids.tolist()))]
        if kept.empty:
            return None
        return OverlayHint(
            OverlayKind.STEP,
            starts=kept["start_idx"].to_numpy(dtype=np.int64),
            stops=kept["end_idx"].to_numpy(dtype=np.int64),
            values=kept["level_pA"].to_numpy(dtype=np.float64),
            label="levels", color=self._LEVEL_HEX, name="sub-state levels",
        )

    def forget_table(self, doc_id: str, channel: int, module_id: str) -> None:
        """Public entry point (MainWindow): the stored event table at this key is GONE.

        Needed for the same reason :meth:`redraw_overlays` is -- ``ResultStore.drop`` emits
        no signal, and ``_on_results_changed`` only ever hears about tables that ARRIVE. A
        panel left unaware goes on showing a table the project no longer holds, and the
        first curation click then edits an ``AnalysisResult`` nothing can save.

        Does the repoint the panel would do for a channel that has nothing: drops the choice
        that named the gone table, clears what belongs to the PANE (overlays, the marker, the
        threshold lines, the selected event, the confidence track -- the things
        :meth:`_clear_results` deliberately leaves to its callers), and re-reads the channel,
        which shows another stored table if there is one and empties the panel if there is
        not. The form leaves and arrives around it, as on any other repoint, so an unsaved
        draft is not stranded on a table that no longer exists.
        """
        sel = (doc_id, int(channel))
        if self._chosen_table.get(sel) == module_id:
            del self._chosen_table[sel]
        if self._sel != sel:
            return                      # not the channel on screen: nothing is showing it
        shown = self._active_detection == module_id or self._stored_detection() is None
        if not shown:
            self._sync_result_selector()
            return
        self._clear_overlays()
        self._clear_marker()
        self._clear_threshold_lines()
        self._selected_id = None
        self._sync_confidence_track(None)
        old = self._form_shown
        self._leave_form(old, self._form_key_showing(self._stored_to_show(*sel)))
        self._load_stored_detection(*sel)
        self._arrive_form(old)
        self._sync_result_selector()

    def set_level_fit_check(self, check) -> None:
        """``check(doc_id, channel, frame) -> bool``: was the stored level fit measured on the
        table that holds ``frame``? The level steps are drawn over that table only. MainWindow
        keeps each fit's table and answers; without an answer the fit is drawn over any table."""
        self._level_fit_check = check

    def redraw_overlays(self) -> None:
        """Public entry point (MainWindow) after the stored level fit changed — fitted
        ("fit.levels" added) or retired (dropped). Needed because resultsChanged only
        triggers a redraw for detection modules, and a store ``drop()`` emits no signal
        at all — without this the STEP overlay would appear/vanish only on the next
        curation edit."""
        self._redraw_spans_from_df()

    def _span_hints(self, df, accepted: np.ndarray, starts: np.ndarray,
                    stops: np.ndarray) -> list[OverlayHint]:
        """One SPAN hint for the whole detection, or one per subpopulation when coloured.

        The groups are emitted in ASCENDING CLASS ORDER with the unassigned group last, the
        same order :func:`~nanoscope.gui.categorical.category_counts` lists a legend in -- so
        the trace and the report window enumerate the classes the same way.
        """
        if not self._subpop_labels:
            return [OverlayHint(OverlayKind.SPAN, starts=starts, stops=stops, label="events")]
        ids = df["event_id"].to_numpy(dtype=np.int64)[accepted]
        # -1 is categorical's "in no class" sentinel and is what an event the report never
        # saw must be drawn as; it is NOT a class the mixture found.
        classes = np.array([self._subpop_labels.get(int(e), -1) for e in ids], dtype=np.int64)
        out: list[OverlayHint] = []
        for cid in sorted({int(c) for c in classes.tolist()}, key=lambda c: (c < 0, c)):
            mask = classes == cid
            out.append(OverlayHint(
                OverlayKind.SPAN,
                starts=starts[mask], stops=stops[mask], label="events",
                color=category_colour(cid).name(),
                name=(f"subpop {cid}" if cid >= 0 else "not in the report"),
            ))
        return out

    # -- marks on the edges a person moved or drew -----------------------------------------------
    def _edge_hints(self, df, accepted: np.ndarray) -> list[OverlayHint]:
        """At most TWO EDGE hints for the accepted rows: corrected edges, hand-made events.

        The rule is `analysis.boundary_marks` (detector rows compared with their recorded
        original bounds; hand-made rows by the one hand-made definition), so the trace and the
        Inspector's Revert agree about which edges moved. An edge is its row's ``start_idx`` or
        its half-open ``end_idx``, the same indices the span shade is drawn from. A table with
        neither kind of row adds nothing, so a fresh detection's overlays are what they were.
        """
        from ..analysis.boundary_marks import boundary_marks

        marks = boundary_marks(df)
        starts = df["start_idx"].to_numpy(dtype=np.int64)
        ends = df["end_idx"].to_numpy(dtype=np.int64)
        acc = np.asarray(accepted, dtype=bool)
        hand = acc & marks.hand
        corrected = np.concatenate((starts[acc & marks.start_corrected],
                                    ends[acc & marks.end_corrected]))
        out: list[OverlayHint] = []
        if corrected.size:
            out.append(OverlayHint(OverlayKind.EDGE, starts=corrected, label=EDGE_CORRECTED,
                                   color=EDGE_MARK_HEX, name="boundary moved by hand"))
        if hand.any():
            out.append(OverlayHint(OverlayKind.EDGE,
                                   starts=np.concatenate((starts[hand], ends[hand])),
                                   label=EDGE_HAND, color=EDGE_MARK_HEX,
                                   name="event drawn by hand"))
        return out

    # -- View > Show detection thresholds ----------------------------------------------------------
    def set_detection_thresholds_shown(self, on: bool) -> str:
        """Draw (or stop drawing) the thresholds the table on screen was detected with.

        Returns the sentence that now describes them -- what is drawn, or why nothing is --
        and emits it (`thresholdLinesChanged`) even when it did not change: a toggle the user
        just moved deserves an answer on the status bar.
        """
        self._thresholds_shown = bool(on)
        before = self._threshold_note
        self._apply_threshold_lines()
        if self._threshold_note == before:     # `_say_thresholds` emitted only on a change
            self.thresholdLinesChanged.emit(self._threshold_note)
        return self._threshold_note

    def detection_thresholds_shown(self) -> bool:
        return self._thresholds_shown

    def detection_thresholds_note(self) -> str:
        """What the threshold lines on the trace show, or why there are none ("" when off)."""
        return self._threshold_note

    def _say_thresholds(self, note: str) -> None:
        if note != self._threshold_note:
            self._threshold_note = note
            self.thresholdLinesChanged.emit(note)

    def _clear_threshold_lines(self) -> None:
        self._trace_view.clear_threshold_tracks()
        self._threshold_drawn_key = None

    def _apply_threshold_lines(self) -> None:
        """Put on the trace exactly what the toggle asks for the table on screen, or say why not.

        CLEAR-THEN-APPLY, the rule `_apply_baseline_views` keeps and for its reason: the rails
        are a per-layer request behind a per-table toggle, so a rail left from the previous
        table would be claimed by nothing on screen. The only exception is a re-judge that
        changed nothing (the same table, the same key): the standing rails are left alone.

        Every refusal is a sentence and draws nothing -- the rule the app's other honest
        surfaces keep: a stale table, an ML/hand-made/reconciled table, a chain that moves
        the localization signal off the trace's level, or a record the reproduction does not
        land on (`analysis.detection_thresholds`). Display only: no table, sample or zoom is
        touched, and the reproduction is cached so curation never pays for it twice.
        """
        from ..analysis.detection_thresholds import (
            ThresholdsUnavailable, detection_threshold_tracks, threshold_refusal,
            threshold_signal_key)

        prefix = "Detection thresholds are not drawn: "
        if not self._thresholds_shown:
            self._clear_threshold_lines()
            self._say_thresholds("")
            return
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            self._clear_threshold_lines()
            self._say_thresholds(prefix + "there is no event table on screen.")
            return
        doc_id, channel = res.doc_id, int(res.channel)
        if not self._session.has_document(doc_id):
            self._clear_threshold_lines()
            self._say_thresholds(prefix + "the table's recording is closed.")
            return
        prov = res.payload.provenance or {}
        # THE AMBER LINE'S OWN JUDGE, not a second copy of its rules: what it calls stale
        # for the sample indices or the gain is stale for the thresholds too.
        if self._sample_rate_staleness(res) is not None or self._calibration_moved(res):
            self._clear_threshold_lines()
            self._say_thresholds(
                prefix + "this table is stale (the calibration or the sample rate changed "
                "since it was detected), so its thresholds are not levels of the trace drawn "
                "now. Re-run the detection to draw them.")
            return
        chan = self._session.calibrated(doc_id, channel)
        n = int(np.asarray(chan.data).size)
        reason = threshold_refusal(res.module_id, prov, n_samples=n)
        if reason is not None:
            self._clear_threshold_lines()
            self._say_thresholds(prefix + reason)
            return
        try:
            calib = tuple(self._session.calibration(doc_id, channel).fingerprint())
        except Exception:  # noqa: BLE001 — a missing calibration is a key, not an error
            calib = None
        key = (doc_id, channel, res.module_id, n, chan.sample_rate_hz, calib,
               threshold_signal_key(prov))
        if key == self._threshold_drawn_key and self._trace_view.has_threshold_tracks(
                doc_id, channel):
            return
        cached = self._threshold_cache
        if cached is not None and cached[0] == key:
            outcome = cached[1]
        else:
            try:
                signal, fs = self._active_signal(prov, strict=True, key=(doc_id, channel))
                if signal is None or fs is None:
                    raise ThresholdsUnavailable("the recording has no sample rate.")
                outcome = detection_threshold_tracks(signal, fs, prov, module_id=res.module_id)
            except ThresholdsUnavailable as exc:
                outcome = str(exc)
            except Exception as exc:                 # noqa: BLE001
                # A display toggle must not take the window down, and must not go silent.
                outcome = f"the detector's signal could not be rebuilt ({exc})."
            self._threshold_cache = (key, outcome)
        self._clear_threshold_lines()
        if isinstance(outcome, str):
            self._say_thresholds(prefix + outcome)
            return
        self._trace_view.set_threshold_tracks(doc_id, channel, [
            (rail.label, rail.name, rail.idx, rail.values, THRESHOLD_TRACK_HEX)
            for rail in outcome.rails])
        self._threshold_drawn_key = key
        self._say_thresholds(outcome.description)

    # -- detector score (vs the user's curation) -------------------------------------------------
    def _refresh_score(self) -> None:
        """Recompute the detector-vs-curation score for the CURRENT detection and push it
        to the ScorePanel (or blank it when there is no detection). Called on every result
        change, curation edit, mask edit, batch curation and hand-added missed event."""
        res = self._stored_detection()
        if (res is None or not isinstance(res.payload, EventSet)
                or res.module_id == MANUAL_MODULE_ID):
            # A Manual table has no detector behind it: every row is "added", so scoring it
            # would print a recall of 0 against a detector that never ran.
            self._score.clear()
            return
        self._score.set_score(score_detection(res.payload.df))

    def current_score(self):
        """The current detection's :class:`ScoreResult`, or None. Public accessor for
        MainWindow / tests; the panel stays the owner of the results/selection."""
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return None
        return score_detection(res.payload.df)

    # -- manual events: the one add door -----------------------------------------------------------
    #: Where :meth:`add_manual_event` last stood, for MainWindow's status line.
    last_add_outcome: AddOutcome | None = None

    def target_module_id(self, doc_id: str, channel: int) -> str:
        """The table a hand-made event on ``(doc_id, channel)`` is filed in.

        On the channel shown, THE TABLE ON SCREEN, which the Table selector names: it is the
        table Edit ▸ Undo walks back, so the add's "Ctrl+Z undoes it" is true, and with
        Reconciled on screen the door refuses rather than file into a source table out of view
        (S9-01). Otherwise the channel's CHOSEN table (remembered per channel), else the table it
        would show, else Manual: a channel with no table at all files into the Manual table,
        which the door creates."""
        channel = int(channel)
        if (doc_id, channel) == self._sel:
            shown = self._stored_detection()
            if shown is not None:
                return shown.module_id
        chosen = self._chosen_table.get((doc_id, channel))
        if chosen:
            return chosen
        shown = self._stored_to_show(doc_id, channel)
        return shown.module_id if shown is not None else MANUAL_MODULE_ID

    def chosen_tables(self) -> dict[tuple[str, int], str]:
        """A copy of the per-channel table choices, ``{(doc_id, channel): module_id}``."""
        return dict(self._chosen_table)

    def apply_chosen_table(self, doc_id: str, channel: int, module_id: str) -> None:
        """Record a restored choice. Quiet: it decides which stored table the channel shows, and
        so where its hand-made events are filed, once the channel is selected; nothing on screen
        changes now."""
        self._chosen_table[(doc_id, int(channel))] = str(module_id)

    def stored_to_show(self, doc_id: str, channel: int) -> AnalysisResult | None:
        """The stored table the panel shows (or would show) for ``(doc_id, channel)``: the table
        that channel remembers (the one it last showed), else the table on screen. Public so a
        figure that wants ONE table per recording and channel asks the same question the panel
        answers."""
        return self._stored_to_show(doc_id, int(channel))

    def target_table_name(self, doc_id: str, channel: int) -> str:
        """The short name of :meth:`target_module_id` ("Schmitt", "Manual"), for the trace label."""
        return detector_name(self.target_module_id(doc_id, channel))

    def _undo_hint(self) -> str:
        from PySide6 import QtGui
        return QtGui.QKeySequence("Ctrl+Z").toString(QtGui.QKeySequence.NativeText)

    def _row_identity(self, df: pd.DataFrame, doc_id: str) -> tuple[str, str]:
        """The ``recording`` and ``pore_id`` for a hand-made row: the table's own (from any
        existing row, so the event is never a lone stranger), else the recording's file name
        and stem key, which is what a detector stamps. Not the in-memory ``doc_id`` the
        old empty-table fallback wrote."""
        if len(df):
            return str(df["recording"].iloc[0]), str(df["pore_id"].iloc[0])
        meta = self._session.document(doc_id).meta
        return meta.path.name, meta.stem_key

    def _manual_contract(self, doc_id: str, channel: int,
                         marked: tuple[tuple[int, int], ...] = ()) -> ManualContract:
        """The measurement contract of the Manual table on ``(doc_id, channel)``: built once per
        recording, channel, rate, calibration and estimator, then reused.

        ``marked`` is the ``(start, end)`` spans of the events about to be filed, empty when there
        is none to hand. They decide the direction when the recording's two votes differ
        (`build_contract`), so a stored contract is reused only for spans that give its
        direction, and the other direction gets a contract of its own.

        Runs the whole-recording baseline (about 0.3 s per 3 M samples), so a caller on the GUI
        thread owns the wait cursor. Raises ``ValueError`` with a sentence a person can act on."""
        got = self._raw_signal(doc_id, channel)
        if got is None:
            raise ValueError("this recording has no samples or no sample rate")
        signal, fs = got
        meta = self._session.document(doc_id).meta
        ch = self._session.calibrated(doc_id, channel)
        cfg, source = baseline_config_from_params(self._baseline.params())
        resolved, _token = adapt_to_length(cfg, int(signal.size), fs)
        calibration = tuple(float(v) for v in self._session.calibration(doc_id, channel).fingerprint())
        key = contract_key(doc_id, channel, signal.size, fs, calibration,
                           resolved.fingerprint(fs))
        last = self._manual_contracts.get(key)
        if last is not None:
            for stored in (last, self._manual_contracts.get((*key, -last.polarity))):
                hit = None if stored is None else stored.for_marked(signal, marked)
                if hit is not None:
                    return hit
        contract = build_contract(
            signal, fs, ch.units, config=cfg, param_source=source,
            recording=meta.path.name, calibration_fingerprint=calibration,
            doc_id=doc_id, channel=channel, marked=marked)
        while len(self._manual_contracts) >= 8:
            self._manual_contracts.pop(next(iter(self._manual_contracts)))
        self._manual_contracts[contract.key] = contract
        self._manual_contracts[key] = contract
        self._manual_contracts[(*key, contract.polarity)] = contract
        return contract

    def _manual_result(self, doc_id: str, channel: int, contract: ManualContract,
                       events: EventSet) -> AnalysisResult:
        """A Manual table over ``events``, stamped with the contract's calibration and estimator."""
        return AnalysisResult(
            module_id=MANUAL_MODULE_ID, module_version=MANUAL_MODULE_VERSION,
            doc_id=doc_id, channel=int(channel), params={},
            calibration_fingerprint=contract.calibration_fingerprint,
            payload=events, baseline_fingerprint=contract.baseline_fingerprint)

    def _create_manual_table(self, doc_id: str, channel: int) -> AnalysisResult | None:
        """Install the channel's EMPTY Manual table and show it, or say why it cannot exist.

        Returns the stored result, or ``None`` after announcing the reason."""
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            contract = self._manual_contract(doc_id, channel)
        except Exception as exc:  # noqa: BLE001 — a key press must never raise into Qt
            self.runRefused.emit(f"The Manual table could not be created: {exc}")
            return None
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        res = self._manual_result(doc_id, channel, contract, empty_manual_events(contract))
        self._session.add_result(res)
        return self._session.results.get(doc_id, channel, MANUAL_MODULE_ID)

    def _unfiled_manual_table(self, doc_id: str, channel: int,
                              marked: tuple[tuple[int, int], ...]) -> AnalysisResult:
        """The Manual table the first events of a channel go into, not stored: a new empty one,
        or the stored one that holds no rows, on the basis ``marked`` (their spans) gives it. A
        table without rows has not settled its direction (`build_contract`).

        Shows the wait cursor over the baseline. Raises as :meth:`_manual_contract` does."""
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            contract = self._manual_contract(doc_id, channel, marked)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        res = self._session.results.get(doc_id, channel, MANUAL_MODULE_ID)
        if res is None:
            return self._manual_result(doc_id, channel, contract, empty_manual_events(contract))
        prov = contract.events_provenance()
        prov["detected_at"] = res.payload.provenance.get("detected_at", prov["detected_at"])
        return reconcile_result(
            res, EventSet(res.payload.df, prov),
            calibration_fingerprint=contract.calibration_fingerprint,
            baseline_fingerprint=contract.baseline_fingerprint)

    #: The Manual table's sentence for an open-pore estimator that changed since it was built.
    _MANUAL_ESTIMATOR_STALE = (
        "The open-pore estimator changed since this Manual table was built, so its depths are "
        "stale. Rebuild the Manual table first.")

    def _manual_stale_reason(self, res: AnalysisResult, *,
                             on_screen: bool = True) -> str | None:
        """Why a Manual table cannot take another row as it stands, in its own words, or
        ``None``. The three stamps a detector table is judged by, with "Rebuild" for the
        way forward: a Manual table is never re-run.

        Asked of the table's OWN recording, so the Plots window can ask it of a Manual table
        that is not on screen; ``on_screen=False`` then leaves the estimator out, as
        :meth:`_staleness` does, because the form it is judged against is another table's."""
        if not isinstance(res.payload, EventSet) or not self._session.has_document(res.doc_id):
            return None
        policy_reason = self._detrend_policy_staleness(res)
        if policy_reason:
            return policy_reason
        live_fs = self._session.document(res.doc_id).meta.sample_rate_hz
        stamped = stale_rate_hz(res.payload.provenance, live_fs)
        if stamped is not None:
            now = "unknown" if not live_fs else f"{float(live_fs):,.6g} Hz"
            return (f"The sample rate changed since this Manual table was built "
                    f"({stamped:,.6g} Hz → {now}): every time in it is on the old rate. "
                    "Rebuild the Manual table first.")
        if self._calibration_moved(res):
            return stale_calibration_reason(
                res.calibration_fingerprint,
                self._session.calibration(res.doc_id, int(res.channel)).fingerprint(),
                manual=True)
        if on_screen and self._baseline_staleness(res) is not None:
            return self._MANUAL_ESTIMATOR_STALE
        return None

    def rebuild_manual_table(self) -> str:
        """Re-measure every event of the shown Manual table under the live rate, calibration
        and open-pore estimator. The repair for a Manual table whose basis moved.

        Re-measure cannot do this: it refuses a table on another clock and holds ``t_start_s``
        and ``dwell_s`` fixed. Rebuild keeps the indices and the ids, recomputes the contract
        from the live recording and re-measures each row from its stored span, so times move
        with a declared rate and amplitudes follow the calibration. A hand rejection and the
        curator's own flags survive; automatic tokens are re-derived. Off the GUI thread.

        Returns ``'started'``, or a token naming why not (the sentence is on ``runRefused``)."""
        res = self._stored_detection()
        if res is None or res.module_id != MANUAL_MODULE_ID or not isinstance(res.payload, EventSet):
            self.runRefused.emit("Show the Manual table first, then rebuild it.")
            return "no_table"
        if self._pending is not None:
            self.runRefused.emit("Another analysis is still running — wait for it to finish, "
                                 "or cancel it.")
            return "busy"
        doc_id, channel = self._sel
        runnable, why = self._gate_for(doc_id, channel)
        got = self._raw_signal(doc_id, channel) if runnable else None
        if got is None:
            self.runRefused.emit(f"Nothing was rebuilt: {why or 'this channel has no samples.'}")
            return "no_signal"
        signal, fs = got
        meta = self._session.document(doc_id).meta
        units = self._session.calibrated(doc_id, channel).units or "pA"
        cfg, source = baseline_config_from_params(self._baseline.params())
        calibration = tuple(float(v) for v in self._session.calibration(doc_id, channel).fingerprint())
        frozen = frozen_for_dispatch(res.payload)
        marked = tuple(zip(frozen.df["start_idx"].tolist(), frozen.df["end_idx"].tolist()))

        def job() -> _ManualRebuild:
            contract = build_contract(
                signal, fs, units, config=cfg, param_source=source,
                recording=meta.path.name, calibration_fingerprint=calibration,
                doc_id=doc_id, channel=channel, marked=marked)
            return _ManualRebuild(doc_id, channel, contract,
                                  rebuild_manual_events(frozen, signal, contract, units=units))

        if not self._controller.run_callable(job, label="manual_rebuild"):
            return "busy"
        self._pending, self._pending_sel = "manual_rebuild", self._sel
        self._manual_job = (doc_id, channel, frozen)
        self.statusMessage.emit(
            f"Rebuilding the Manual table ({len(frozen.df):,} event"
            f"{'s' if len(frozen.df) != 1 else ''})…")
        return "started"

    def _finish_manual_rebuild(self, obj: object) -> None:
        """Install a finished rebuild, or say why it was not installed. Exactly one sentence."""
        job, self._manual_job = self._manual_job, None
        if job is None or not isinstance(obj, _ManualRebuild):
            return
        doc_id, channel, frozen = job
        live = (self._session.results.get(doc_id, channel, MANUAL_MODULE_ID)
                if self._session.has_document(doc_id) else None)
        if live is None or not isinstance(live.payload, EventSet):
            self.statusMessage.emit("The Manual table was closed while it was rebuilt. "
                                    "Nothing changed.")
            return
        cols = [c for c in ("event_id", "start_idx", "end_idx", "accepted", "flag", "note", "review")
                if c in frozen.df.columns]
        cur = live.payload.df
        if (len(cur) != len(frozen.df) or any(c not in cur.columns for c in cols)
                or not cur[cols].reset_index(drop=True).equals(
                    frozen.df[cols].reset_index(drop=True))):
            self.runRefused.emit("The Manual table changed while it was being rebuilt (an event "
                                 "was added or curated), so the rebuild was not applied. "
                                 "Nothing changed; rebuild again.")
            return
        contract = obj.contract
        self._manual_contracts[contract.key] = contract
        new_res = reconcile_result(
            live, obj.events, calibration_fingerprint=contract.calibration_fingerprint,
            baseline_fingerprint=contract.baseline_fingerprint)
        self._session.add_result(new_res)
        n = len(obj.events.df)
        self.statusMessage.emit(
            f"Rebuilt the Manual table: {n:,} event{'s' if n != 1 else ''} re-measured at "
            f"{float(contract.provenance['fs']):,.6g} Hz. {self._undo_hint()} undoes it.")

    def _judge_manual_staleness(self, res: AnalysisResult, *,
                                on_screen: bool = True) -> _Staleness | None:
        """The amber line for a Manual table: the three stamps, each repaired by Rebuild.
        :meth:`_staleness`'s verdict for this kind of table, ``on_screen`` as it reads it."""
        live_fs = self._session.document(res.doc_id).meta.sample_rate_hz
        calibration_moved = self._calibration_moved(res)
        if stale_rate_hz(res.payload.provenance, live_fs) is not None:
            return _Staleness(
                text=self._manual_stale_reason(res, on_screen=on_screen),
                kind=_STALE_SAMPLE_RATE, action_label="Rebuild",
                summary="Times and depths stale — the sample rate changed",
                columns=_badged_columns(times=True, amplitudes=calibration_moved))
        reason = self._manual_stale_reason(res, on_screen=on_screen)
        if reason is None:
            return None
        return _Staleness(
            text=reason, kind=_STALE_CALIBRATION if calibration_moved else _STALE_BASELINE,
            action_label="Rebuild",
            summary=("Depths stale — the calibration changed" if calibration_moved
                     else "Depths stale — the open-pore estimator changed"),
            columns=REMEASURED_COLUMNS)

    # -- converting the old measurement list ----------------------------------------------------------
    def converted_measurement_ids(self) -> set[int]:
        """Measurement ids some live table already holds as events (``legacy_measurement_ids``)."""
        out: set[int] = set()
        for res in self._session.results.all():
            if not isinstance(res.payload, EventSet):
                continue
            df = res.payload.df
            if "legacy_measurement_ids" not in df.columns:
                continue
            for cell in df["legacy_measurement_ids"].dropna().astype(str):
                for part in cell.split(","):
                    part = part.strip()
                    if part.isdigit():
                        out.add(int(part))
        return out

    def conversion_target(self) -> TargetChannel | None:
        """The channel a conversion would place rows on: the one the panel has selected, if it
        is a current channel with samples."""
        if self._sel is None or not self._session.has_document(self._sel[0]):
            return None
        doc_id, channel = self._sel
        if not self._gate_for(doc_id, channel)[0]:
            return None
        doc = self._session.document(doc_id)
        meta = doc.meta
        cal = self._session.calibration(doc_id, channel)
        return TargetChannel(
            doc_key=persistent_key(doc), channel_index=channel,
            channel_name=meta.channels[channel].name, n_samples=int(meta.n_samples),
            fs=meta.sample_rate_hz,
            units=self._session.calibrated(doc_id, channel).units or "",
            cal_gain=float(cal.gain), cal_offset=float(cal.offset))

    def conversion_plan(self) -> list[ConversionRow]:
        """Every row of the saved measurement list, with whether it can be converted now."""
        return plan_conversion(
            self._measure.measurements_df, self.conversion_target(),
            converted_ids=self.converted_measurement_ids(),
            open_doc_keys=[persistent_key(d) for d in self._session.documents()])

    def convert_measurements(self, measurement_ids) -> ConversionReport:
        """Make the chosen measurements accepted, reviewed hand-made events in this channel's
        Manual table, in ONE undo step. Rows that cannot be placed, or overlap an event already
        there, are left out with the reason; the measurement list is not touched. The note of an
        event is the measurement's label, and ``legacy_measurement_ids`` records which
        measurement it came from."""
        plan = {r.measurement_id: r for r in self.conversion_plan()}
        target = self.conversion_target()
        skipped: list[tuple[int, str]] = []
        rows = []
        for mid in sorted({int(i) for i in measurement_ids}):
            row = plan.get(mid)
            if row is None:
                skipped.append((mid, "it is not in the measurement list"))
            elif not row.placeable:
                skipped.append((mid, row.reason))
            else:
                rows.append(row)
        if target is None or not rows:
            if not rows and not skipped:
                self.runRefused.emit("Nothing was converted: no measurement was chosen.")
            elif skipped:
                self.runRefused.emit("Nothing was converted: " + skipped[0][1] + ".")
            return ConversionReport((), tuple(skipped))
        doc_id, channel = self._sel
        created = False
        try:
            res = self._session.results.get(doc_id, channel, MANUAL_MODULE_ID)
            if res is not None:
                stale = self._manual_stale_reason(res)
                if stale is not None:
                    self.runRefused.emit(f"Nothing was converted. {stale}")
                    return ConversionReport((), tuple(skipped))
            if res is None or not len(res.payload.df):
                created = res is None
                res = self._unfiled_manual_table(
                    doc_id, channel, tuple((row.start, row.end) for row in rows))
            prov = dict(res.payload.provenance or {})
            signal, fs = self._active_signal(prov, strict=True)
        except Exception as exc:  # noqa: BLE001
            self.runRefused.emit(f"Nothing was converted: {exc}")
            return ConversionReport((), tuple(skipped))
        units = self._session.calibrated(doc_id, channel).units or "pA"
        df = res.payload.df
        recording, pore_id = self._row_identity(df, doc_id)
        next_id = (int(df["event_id"].max()) + 1) if len(df) else 0
        converted: list[tuple[int, int]] = []
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            for row in sorted(rows, key=lambda r: (r.start, r.end)):
                hit = self._events_overlapping(df, row.start, row.end)
                if hit:
                    skipped.append((row.measurement_id, f"it overlaps event {hit[0]}"))
                    continue
                try:
                    fresh = measure_hand_row(
                        signal, float(fs), row.start, row.end, provenance=prov, units=units,
                        recording=recording, pore_id=pore_id, event_id=next_id,
                        note=row.label or None, legacy_ids=str(row.measurement_id),
                        edge=EdgeRecord(bounds_source="start=drawn;end=drawn",
                                        drawn_start=row.start, drawn_end=row.end))
                except (ValueError, IndexError) as exc:
                    skipped.append((row.measurement_id, f"it could not be measured ({exc})"))
                    continue
                df = insert_hand_row(df, fresh)
                converted.append((row.measurement_id, next_id))
                next_id += 1
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        report = ConversionReport(tuple(converted), tuple(skipped), created)
        if converted:
            self._chosen_table[(doc_id, channel)] = MANUAL_MODULE_ID
            if created:
                self._session.add_result(res)
                res = self._session.results.get(doc_id, channel, MANUAL_MODULE_ID) or res
            self._session.add_result(reconcile_result(res, EventSet(df, prov)))
        self.statusMessage.emit(report.sentence() + (f" {self._undo_hint()} undoes it."
                                                    if converted else ""))
        return report

    def copy_targets(self) -> list[str]:
        """The module ids the shown table's hand-made events could be copied to: every other
        stored table on this recording and channel except the derived Reconciled one, and the
        Manual table (made on the way if it does not exist yet)."""
        shown = self._stored_detection()
        if shown is None or self._sel is None:
            return []
        out = [r.module_id for r in self._available_detection_results()
               if r.module_id not in (shown.module_id, CONSENSUS_MODULE_ID)]
        if (MANUAL_MODULE_ID not in out and shown.module_id != MANUAL_MODULE_ID
                and self._manual_offered()):
            out.append(MANUAL_MODULE_ID)
        return out

    def copy_hand_made_events(self, target_module_id: str) -> CopyReport | None:
        """Copy the hand-made events of the shown table into another table of this channel.

        The copies are measured under the TARGET's provenance (so they are comparable with its
        detected rows), carry an ``origin`` so running this twice copies nothing twice, and are
        independent of the originals from here on. One undo step on the target; the source is
        untouched. Returns the report (also said on the status line), or ``None`` when nothing
        could be attempted (the reason is on ``runRefused``)."""
        source = self._stored_detection()
        if source is None or not isinstance(source.payload, EventSet) or self._sel is None:
            self.runRefused.emit("Nothing to copy: there is no table on screen.")
            return None
        doc_id, channel = self._sel
        if not hand_made_mask(source.payload.df).any():
            self.runRefused.emit(
                f"Nothing to copy: {detector_name(source.module_id)} holds no hand-made events.")
            return None
        if target_module_id in (source.module_id, CONSENSUS_MODULE_ID):
            self.runRefused.emit(
                "Choose another table to copy into: Reconciled is derived, and a table "
                "cannot be copied into itself.")
            return None
        target = self._session.results.get(doc_id, channel, target_module_id)
        created = False
        try:
            if target is None:
                if target_module_id != MANUAL_MODULE_ID:
                    self.runRefused.emit(
                        f"{detector_name(target_module_id)} has no stored table on this channel.")
                    return None
            elif target_module_id == MANUAL_MODULE_ID:
                stale = self._manual_stale_reason(target)
                if stale is not None:
                    self.runRefused.emit(f"Nothing was copied. {stale}")
                    return None
            else:
                stale = self._stale_edit_refusal(target, "Nothing was copied.")
                if stale is not None:
                    self.runRefused.emit(stale)
                    return None
            if target_module_id == MANUAL_MODULE_ID and (
                    target is None or not len(target.payload.df)):
                created = target is None
                # The rows the copy places: hand-made and accepted, as `copy_hand_rows` takes.
                rows = source.payload.df
                rows = rows.loc[hand_made_mask(rows) & rows["accepted"].to_numpy(dtype=bool)]
                target = self._unfiled_manual_table(
                    doc_id, channel,
                    tuple(zip(rows["start_idx"].tolist(), rows["end_idx"].tolist())))
            signal, fs = self._active_signal(target.payload.provenance, strict=True)
            if signal is None or fs is None:
                self.runRefused.emit("Nothing was copied: this channel has no samples.")
                return None
        except Exception as exc:  # noqa: BLE001 — a degenerate trace must not raise into Qt
            self.runRefused.emit(f"Nothing was copied: {exc}")
            return None
        units = self._session.calibrated(doc_id, channel).units or "pA"
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            new_events, report = copy_hand_rows(
                source.payload.df, target.payload, signal, fs=float(fs), units=units,
                source_module_id=source.module_id)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        said = report.sentence(detector_name(source.module_id), detector_name(target_module_id))
        if report.copied:
            self._hold_shown = (doc_id, channel, source.module_id)
            try:
                if created:
                    self._session.add_result(target)
                    target = (self._session.results.get(doc_id, channel, target_module_id)
                              or target)
                self._session.add_result(reconcile_result(target, new_events))
            finally:
                self._hold_shown = None
        self.statusMessage.emit(said)
        return report

    # -- edge fitting and catching (the cursor keys' analysis) ----------------------------------
    def fit_context(self, doc_id: str, channel: int,
                    marked: tuple[tuple[int, int], ...] = ()) -> "_FitContext | str":
        """The basis an edge fit or a catch on ``(doc_id, channel)`` runs on, or the sentence
        saying why there is none. The TARGET table's own signal, polarity, noise and baseline
        track, so a fitted bound is a bound of the same measurement the row will get.

        ``marked`` is the span being looked at, when there is one: a Manual table without rows
        takes its direction from it as the add will (`_unfiled_manual_table`)."""
        channel = int(channel)
        if self._sel != (doc_id, channel) or not self._session.has_document(doc_id):
            return "The cursors are not on the channel shown in the Detect tab."
        runnable, _why = self._gate_for(doc_id, channel)
        if not runnable:
            meta = self._session.document(doc_id).meta
            if meta.sample_rate_hz is None:
                return ("An event needs a sample rate for its dwell time: declare one on "
                        "the Recording tab.")
            return "Events are added on a current channel."
        module_id = self.target_module_id(doc_id, channel)
        if module_id == CONSENSUS_MODULE_ID:
            return _RECONCILED_ADD_REFUSAL.replace("Nothing was added: ", "")
        res = self._session.results.get(doc_id, channel, module_id)
        try:
            if res is None and module_id == MANUAL_MODULE_ID:
                unfiled = self._unfiled_manual_table(doc_id, channel, marked).payload
                prov = dict(unfiled.provenance)
                df = unfiled.df
            elif res is None or not isinstance(res.payload, EventSet):
                return f"{detector_name(module_id)} has no stored table on this channel."
            else:
                prov = dict(res.payload.provenance or {})
                df = res.payload.df
                if module_id == MANUAL_MODULE_ID:
                    stale = self._manual_stale_reason(res)
                    if stale is not None:
                        return stale
                    if marked and not len(df):
                        unfiled = self._unfiled_manual_table(doc_id, channel, marked).payload
                        prov = dict(unfiled.provenance)
                else:
                    stale = self._stale_edit_refusal(res, "")
                    if stale is not None:
                        return stale.strip()
            signal, fs = self._active_signal(prov, strict=True)
        except Exception as exc:  # noqa: BLE001 — the reason, not a traceback, in the status bar
            return f"This table's signal could not be rebuilt ({exc})."
        if signal is None or fs is None:
            return "This channel has no samples."
        polarity = prov.get("polarity")
        noise = prov.get("noise_rms_pA")
        try:
            noise = float(noise)
        except (TypeError, ValueError):
            noise = float("nan")
        if polarity not in (-1, 1) or not np.isfinite(noise) or noise <= 0:
            return ("This table recorded no polarity or noise level, so its edges cannot be "
                    "fitted: place them by hand (Shift+S, Shift+F).")
        from ..analysis.baseline import BaselineConfig

        baseline = None
        try:
            cfg = BaselineConfig.reproducible_from(prov)
            if cfg is not None:
                baseline = characterisation_baseline(
                    signal, float(fs), config=cfg, polarity=int(polarity), health=False,
                    on_nonfinite="interpolate").baseline
        except Exception:  # noqa: BLE001 — no track: the fit estimates a level from the flanks
            baseline = None
        starts = np.array([], dtype=np.int64)
        ends = np.array([], dtype=np.int64)
        accepted = np.array([], dtype=bool)
        rise_s = None
        if len(df):
            order = np.argsort(df["start_idx"].to_numpy(dtype=np.int64), kind="stable")
            starts = df["start_idx"].to_numpy(dtype=np.int64)[order]
            ends = df["end_idx"].to_numpy(dtype=np.int64)[order]
            accepted = df["accepted"].to_numpy(dtype=bool)[order]
            rises = df["rise_s"].to_numpy(dtype=float)
            rises = rises[np.isfinite(rises) & (rises > 0)]
            if rises.size >= 5:
                rise_s = float(np.median(rises))
        filter_rise = prov.get("filter_rise_s")
        try:
            filter_rise = float(filter_rise) if filter_rise is not None else None
        except (TypeError, ValueError):
            filter_rise = None
        tau = self._open_pore_tau(doc_id, channel, module_id, prov, signal, float(fs), baseline,
                                  noise, starts, ends)
        recording, pore_id = self._row_identity(df, doc_id)
        chain = "" if module_id == MANUAL_MODULE_ID else chain_description(prov)
        name = detector_name(module_id)
        return _FitContext(
            module_id, signal, float(fs), int(polarity), noise, tau, baseline,
            filter_rise, rise_s, starts, ends, accepted, int(signal.size),
            provenance=prov,
            units=self._session.calibrated(doc_id, channel).units or "pA",
            recording=recording, pore_id=pore_id,
            next_id=(int(df["event_id"].max()) + 1) if len(df) else 0,
            basis_kind="processed" if chain else "raw",
            basis_text=(f"{name}'s signal ({chain})" if chain else "the raw signal"))

    def hand_made_summary(self, doc_id: str, channel: int) -> str:
        """``"Hand-made here: Manual 3, Schmitt 2"`` for the tables stored on the channel, or the
        sentence saying there are none yet."""
        parts = []
        for module_id in _DETECTION_MODULE_IDS:
            res = self._session.results.get(doc_id, int(channel), module_id)
            if res is None or not isinstance(res.payload, EventSet):
                continue
            k = int(hand_made_mask(res.payload.df).sum())
            if k:
                parts.append(f"{detector_name(module_id)} {k}")
        return ("Hand-made here: " + ", ".join(parts)) if parts else "No hand-made events yet"

    def preview_hand_row(self, doc_id: str, channel: int, start: int, end: int, *,
                         want_row: bool = True) -> HandRowPreview:
        """A dry run of :meth:`add_manual_event` for the Measure tab: the table the span would be
        filed in, the signal that table measures on, and (``want_row``) the row it would store.

        Reads exactly what the door reads (:meth:`fit_context`, the same span refusals, the same
        `measure_hand_row`), changes nothing and emits nothing. The first call on a channel
        builds the Manual contract (a whole-recording baseline) under a wait cursor, once."""
        channel = int(channel)
        ctx = self.fit_context(doc_id, channel, marked=((int(start), int(end)),))
        if isinstance(ctx, str):
            return HandRowPreview(reason=ctx)
        name = detector_name(ctx.module_id)
        summary = self.hand_made_summary(doc_id, channel)
        n = ctx.n
        start = int(np.clip(int(start), 0, n))
        end = int(np.clip(int(end), 0, n))
        base = float("nan")
        if ctx.baseline is not None and end > start:
            try:
                track = np.asarray(ctx.baseline)[start:end]
                finite = track[np.isfinite(track)]
                if finite.size:
                    base = float(finite.mean())
            except (TypeError, ValueError, IndexError):
                base = float("nan")
        common = dict(table=name, module_id=ctx.module_id, basis_kind=ctx.basis_kind,
                      basis_text=ctx.basis_text, signal=ctx.signal, fs=ctx.fs,
                      polarity=ctx.polarity, noise_rms=ctx.noise_rms, baseline=base,
                      zero_level=float((ctx.provenance or {}).get("zero_level") or 0.0),
                      units=normalized_unit(ctx.provenance), hand_counts=summary)
        if end <= start:
            return HandRowPreview(refusal="The span is empty.", **common)
        stored = self._session.results.get(doc_id, channel, ctx.module_id)
        df = stored.payload.df if stored is not None and isinstance(stored.payload, EventSet) else None
        refusal = self._span_refusal(ctx.provenance or {}, df, name, n, start, end)
        if refusal is not None:
            return HandRowPreview(refusal=refusal, **common)
        if not want_row:
            return HandRowPreview(**common)
        try:
            row = measure_hand_row(
                ctx.signal, ctx.fs, start, end, provenance=ctx.provenance or {},
                units=ctx.units, recording=ctx.recording, pore_id=ctx.pore_id,
                event_id=ctx.next_id,
                edge=EdgeRecord(bounds_source="start=drawn;end=drawn",
                                drawn_start=start, drawn_end=end))
        except (ValueError, IndexError) as exc:
            return HandRowPreview(refusal=f"The span could not be measured ({exc}).", **common)
        return HandRowPreview(row=row.iloc[0].to_dict(), **common)

    def _span_refusal(self, prov: Mapping[str, Any], df: pd.DataFrame | None, name: str,
                      n: int, start: int, end: int, *, door: bool = False) -> str | None:
        """Why ``[start, end)`` cannot join a table as it stands, or ``None``: outside the
        stretch the detector searched, or overlapping an event it already has. The add door
        (``door=True``, whose sentences say nothing was added) and the Measure tab's preview ask
        this one question."""
        a0, a1 = analysed_span(prov, n)
        if start < a0 or end > a1:
            return (("Nothing was added: that" if door else "That")
                    + f" span is outside the stretch {name} searched (samples {a0:,} to "
                    f"{a1:,}). Add it to the Manual table, or re-run the detector over the "
                    "whole recording.")
        covered = self._events_overlapping(df, start, end) if df is not None else []
        if covered:
            return (f"That span overlaps event {covered[0]}"
                    + (f" and {len(covered) - 1} more" if len(covered) > 1 else "")
                    + f", which {name} already has" + (", so nothing was added" if door else "")
                    + ". Select that event to curate it, or bracket only the stretch between "
                    "events.")
        return None

    def _open_pore_tau(self, doc_id: str, channel: int, module_id: str, prov: Mapping[str, Any],
                       signal: np.ndarray, fs: float, baseline: Any, noise: float,
                       starts: np.ndarray, ends: np.ndarray) -> float:
        """The open-pore autocorrelation time the fit's z-tests answer for: the Manual table's
        contract carries it; a detector table's is measured once from its own rows and cached."""
        stored = prov.get("open_pore_tau")
        try:
            if stored is not None and np.isfinite(float(stored)) and float(stored) >= 1.0:
                return float(stored)
        except (TypeError, ValueError):
            pass
        # Keyed on the table's own RUN, not only on its estimator: a re-run with another
        # low-pass (or none) keeps the baseline fingerprint, and the first run's tau and filter
        # floor came back for it (S9-12). The signal digest names the low-pass and the rest of
        # the chain the tau is measured on; ``detected_at`` is new on every run and survives an
        # add or a merge, so a tau is measured once per run, not once per edit.
        key = (doc_id, channel, module_id, fs, str(detection_signal_key(prov)),
               str(prov.get("baseline_fingerprint")), str(prov.get("detected_at")))
        hit = self._tau_cache.get(key)
        if hit is not None:
            return hit
        tau = 1.0
        if baseline is not None:
            from ..analysis.cusum import filter_autocorr_time

            floor = None
            cutoff = prov.get("filter_cutoff_hz")
            try:
                if cutoff is not None:
                    floor = filter_autocorr_time(
                        fs, float(cutoff), order=int(prov.get("filter_order") or 8),
                        kind=str(prov.get("filter_kind") or "bessel"))
            except (TypeError, ValueError):
                floor = None
            try:
                tau = float(estimate_open_pore_tau(
                    np.asarray(signal, dtype=np.float64) - np.asarray(baseline, dtype=np.float64),
                    list(zip(starts.tolist(), ends.tolist())) if starts.size else None,
                    noise_rms=noise, fs=fs, filter_autocorr=floor))
            except Exception:  # noqa: BLE001
                tau = 1.0
        if len(self._tau_cache) >= 16:
            self._tau_cache.pop(next(iter(self._tau_cache)))
        self._tau_cache[key] = tau
        return tau

    @staticmethod
    def _neighbours(ctx: "_FitContext", start: int, end: int) -> tuple[int, int]:
        """``(lo, hi)``: the previous event's end and the next event's start around
        ``[start, end)``, or the recording's edges. No fit window crosses them."""
        lo, hi = 0, ctx.n
        if ctx.starts.size:
            before = ctx.ends[ctx.ends <= start]
            after = ctx.starts[ctx.starts >= end]
            lo = int(before.max()) if before.size else 0
            hi = int(after.min()) if after.size else ctx.n
        return lo, hi

    def fit_span_edges(self, doc_id: str, channel: int, start: int, end: int, *,
                       px_samples: float | None = None,
                       edges: tuple[str, ...] = ("start", "end"),
                       drawn: bool = False,
                       bounds: tuple[int, int] | None = None,
                       provisional: bool = False) -> tuple[EdgeFit | None, str]:
        """Fit the edges of a placed span to the step each sits on, on the target table's own
        measurement basis. ``(fit, "")``, or ``(None, sentence)`` when nothing could be tried.
        ``drawn``: the span came from one drag (`fit_edges`'s ``drawn``). ``bounds``: outer
        limits no window crosses, on top of the annotated neighbours (an unannotated one's gap).
        ``provisional``: the span is room opened beside one edge, not an event, so it says
        nothing about the direction (`fit_context`'s ``marked``)."""
        ctx = self.fit_context(doc_id, channel,
                               marked=() if provisional else ((int(start), int(end)),))
        if isinstance(ctx, str):
            return None, ctx
        lo, hi = self._neighbours(ctx, int(start), int(end))
        if bounds is not None:
            lo, hi = max(lo, int(bounds[0])), min(hi, int(bounds[1]))
        fit = fit_edges(
            ctx.signal, ctx.fs, int(start), int(end), polarity=ctx.polarity,
            noise_rms=ctx.noise_rms, tau=ctx.tau, lo=lo, hi=hi, baseline=ctx.baseline,
            edges=edges, px_samples=px_samples, rise_s=ctx.rise_s,
            filter_rise_s=ctx.filter_rise_s, drawn=drawn)
        return fit, ""

    def catch_event_at(self, doc_id: str, channel: int, sample: float, *, px_samples: float,
                       view_lo: int, view_hi: int) -> tuple[Catch | None, str]:
        """Find the event under ``sample`` and fit both its edges (the ``C`` key). ``(catch,
        "")`` -- whose own ``ok`` / ``reason`` carry a refusal such as "No event under the
        pointer" -- or ``(None, sentence)`` when no table can take one."""
        ctx = self.fit_context(doc_id, channel)
        if isinstance(ctx, str):
            return None, ctx
        p = int(round(float(sample)))
        if ctx.starts.size and bool(((ctx.starts <= p) & (p < ctx.ends)).any()):
            return Catch(ok=False, reason="The pointer is on an event already in the table"), ""
        lo, hi = self._neighbours(ctx, p, p + 1)
        catch = catch_event(
            ctx.signal, ctx.fs, float(sample), polarity=ctx.polarity, noise_rms=ctx.noise_rms,
            baseline=ctx.baseline, lo=lo, hi=hi, view_lo=int(view_lo), view_hi=int(view_hi),
            px_samples=float(px_samples), tau=ctx.tau, rise_s=ctx.rise_s,
            filter_rise_s=ctx.filter_rise_s)
        return catch, ""

    #: The scopes of :meth:`export_event_statistics`.
    STATISTICS_SCOPES = ("shown", "channel", "manual")

    def event_statistics_tables(self, scope: str) -> list[AnalysisResult]:
        """The stored event tables a statistics export of ``scope`` covers, non-empty ones only:
        ``shown`` (the table on screen), ``channel`` (every table on this recording and channel)
        or ``manual`` (every Manual table in the project)."""
        if scope == "shown":
            res = self._stored_detection()
            found = [res] if res is not None else []
        elif scope == "channel":
            found = list(self._available_detection_results())
        elif scope == "manual":
            found = list(self._session.results.for_module(MANUAL_MODULE_ID))
        else:
            raise ValueError(f"unknown scope {scope!r}; one of {self.STATISTICS_SCOPES}")
        return [r for r in found
                if isinstance(r.payload, EventSet) and len(r.payload.df)
                and self._session.has_document(r.doc_id)]

    def _statistics_staleness(self, res: AnalysisResult) -> tuple[str, str] | None:
        """Why the statistics export leaves ``res`` out, or ``None``: ``(cause, sentence)``, the
        cause for the "Left out:" list and the sentence, way forward first, for a refusal.

        The amber line's own two tests (``stale_rate_reason`` and :meth:`_calibration_moved`).
        Each row is re-measured on today's signal against the ``baseline_pA`` the table stored,
        so a table on an old calibration mixed two gains in one row. Measured (S9-02): a 300 pA
        event over -1000 pA, then the gain corrected to 2, came out with baseline -1000 (old
        gain), level -1399 (new gain), amplitude -399, frac_amplitude -0.40 and SNR -48.5,
        stamped ``cal_gain`` 2.0, with nothing said."""
        name = detector_name(res.module_id)
        policy_reason = self._detrend_policy_staleness(res)
        if policy_reason:
            return ("under an obsolete baseline policy", policy_reason)
        meta = self._session.document(res.doc_id).meta
        way = ("first rebuild the Manual table" if res.module_id == MANUAL_MODULE_ID
               else "first re-run its source detectors, then reconcile again"
               if res.module_id == CONSENSUS_MODULE_ID else "first re-run detection")
        if stale_rate_reason(res.payload.provenance, meta.sample_rate_hz) is not None:
            return ("on another sample rate",
                    f"{way}. The {name} table was measured on another sample rate than "
                    f"{meta.path.name} has now, so its times are on a clock the trace no longer "
                    "has.")
        if self._calibration_moved(res):
            return ("on the old calibration",
                    f"{way}. The calibration changed since the {name} table was measured, so "
                    "its baselines are on the old gain, and statistics measured on the "
                    "re-calibrated signal against them would mix the two.")
        return None

    def export_event_statistics(self, path: str | Path | None = None, *, scope: str = "shown",
                                amplitude_method: str = "median") -> Path | None:
        """Write the full statistics (mean, median, std, variance, min, max, ptp, rms, skewness,
        kurtosis, area, amplitude, SNR...) of every event of the chosen tables to one CSV.

        The columns are the manual-measurement table's (`measure.MEASUREMENT_SCHEMA`, then
        `signal_basis`, then `table` and `event_id`), so a file made from hand-made events reads
        like the measurement lists it replaces, and works for automatic tables too. Each row is
        measured on the signal its table was measured on, with the table's own baseline, noise
        and polarity. Several tables, or every Manual table of several recordings, land in ONE
        file. A table on another clock or calibration than its recording is left out and said so
        (:meth:`_statistics_staleness`); the table on screen alone is refused before the file
        dialog, with the way forward.

        ``path`` None asks (the `ask_export_path` seam). Returns the file written, or ``None``."""
        tables = self.event_statistics_tables(scope)
        if not tables:
            self.statusMessage.emit("There are no events to export statistics for.")
            return None
        stale = [self._statistics_staleness(res) for res in tables]
        if scope == "shown" and stale[0] is not None:
            self.runRefused.emit("Nothing was exported — " + stale[0][1])
            return None
        if path is None:
            chosen = ask_export_path(
                self, title="Export event statistics", suggestion="event_statistics.csv",
                filters="CSV (*.csv);;All files (*)")
            if chosen is None:
                return None
            path = chosen
        frames: list[pd.DataFrame] = []
        left_out: list[str] = []
        skipped_rows = 0
        for res, why in zip(tables, stale):
            name = detector_name(res.module_id)
            meta = self._session.document(res.doc_id).meta
            if why is not None:
                left_out.append(f"{name} of {meta.path.name} ({why[0]})")
                continue
            try:
                signal, fs = self._active_signal(res.payload.provenance, strict=True,
                                                 key=(res.doc_id, res.channel))
            except Exception as exc:  # noqa: BLE001 — name the table, keep the rest
                left_out.append(f"{name} of {meta.path.name} ({exc})")
                continue
            if signal is None or fs is None:
                left_out.append(f"{name} of {meta.path.name} (no samples or rate)")
                continue
            ch = self._session.calibrated(res.doc_id, res.channel)
            cal = self._session.calibration(res.doc_id, res.channel)
            origin = clock.instrument_origin_s(meta)      # a segment's is its parent's clock
            frame, skipped = event_statistics_frame(
                res.payload.df, signal, float(fs), provenance=res.payload.provenance or {},
                table_name=name, units=ch.units or "", recording=meta.path.name,
                doc_key=persistent_key(self._session.document(res.doc_id)),
                channel_name=meta.channels[res.channel].name, channel_index=res.channel,
                cal_gain=float(cal.gain), cal_offset=float(cal.offset),
                t0_s=float("nan") if origin is None else float(origin),
                amplitude_method=amplitude_method)
            skipped_rows += len(skipped)
            if len(frame):
                frames.append(frame)
        if not frames:
            self.runRefused.emit("Nothing was exported: " + (
                "; ".join(left_out) if left_out else "no event could be measured."))
            return None
        out = pd.concat(frames, ignore_index=True)
        target = Path(path)
        try:
            with staged_path(target) as staged:
                out.to_csv(staged, index=False)
        except Exception as exc:  # noqa: BLE001 — reported, never an escaping slot
            self.runRefused.emit(f"Could not write the export: {exc}")
            return None
        said = f"Wrote statistics for {len(out):,} events to {target.name}."
        if skipped_rows:
            said += f" {skipped_rows} too short or non-finite to measure were left out."
        if left_out:
            said += " Left out: " + "; ".join(left_out) + "."
        self.statusMessage.emit(said)
        return target

    def delete_hand_made_events(self, event_ids) -> list[int]:
        """Remove hand-made events from the shown table, one undo step; the ids removed.

        Only hand-made rows can go: a detected row is the detector's record, and rejecting it
        is how it leaves the count. Deleting is for the span drawn in a hurry, which the overlap
        rule would otherwise keep refusing for good (a rejected row still blocks its span)."""
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return []
        if res.module_id == CONSENSUS_MODULE_ID:
            self.runRefused.emit(_RECONCILED_EDIT_REFUSAL)
            return []
        new_df, removed = delete_hand_rows(res.payload.df, [int(i) for i in event_ids])
        if not removed:
            self.runRefused.emit("Only hand-made events can be deleted. Reject a detected "
                                 "event to take it out of the count.")
            return []
        self._session.add_result(
            reconcile_result(res, EventSet(new_df, dict(res.payload.provenance or {}))))
        n = len(removed)
        self.statusMessage.emit(
            f"Deleted {n} hand-made event{'s' if n != 1 else ''} "
            f"({', '.join(str(i) for i in removed[:6])}{'…' if n > 6 else ''}). "
            f"{self._undo_hint()} brings {'it' if n == 1 else 'them'} back.")
        return removed

    def add_manual_event(self, doc_id: str, channel: int, start: int, end: int, *,
                         edge: EdgeRecord | None = None, note: str | None = None) -> AddOutcome:
        """File the span ``[start, end)`` of ``(doc_id, channel)`` as a hand-made event.

        THE one door every manual gesture goes through: Ctrl+M and the Measure tab's Add, and
        the cursor keys. Takes sample indices, not the Measure region, so a gesture that never
        draws a region can call it. The event lands in the channel's TARGET table (see
        :meth:`target_module_id`): Schmitt, CUSUM, Keras or a study table, or the Manual table,
        which is created empty when it does not exist yet. The row is measured on the table's
        own basis by `recharacterize_span`, is ``added`` / ``manual`` / ``reviewed``, and joins
        the table in time order, so the results table, the overlays, the gallery, the inspector
        and every export see it at once. One undo step.

        Every refusal changes nothing, creates nothing and says why, in a sentence that names the
        way forward; ``last_missed_refusal`` holds it for callers that read it, and
        ``runRefused`` carries it to the status bar.
        """
        self.last_missed_refusal = ""
        channel = int(channel)

        def refuse(sentence: str) -> AddOutcome:
            self.last_missed_refusal = sentence
            self.runRefused.emit(sentence)
            self.last_add_outcome = AddOutcome(False, sentence)
            return self.last_add_outcome

        if self._sel != (doc_id, channel) or not self._session.has_document(doc_id):
            return refuse("Nothing was added: the span is not on the channel shown in the "
                          "Detect tab. Select that channel, then add the event.")
        gate = self._gate_add_refusal(doc_id, channel)
        if gate is not None:
            return refuse(gate)
        got = self._raw_signal(doc_id, channel)
        if got is None:
            return refuse("Nothing was added: this channel has no samples.")
        raw, fs = got
        n = int(raw.size)
        start = int(np.clip(int(start), 0, n))
        end = int(np.clip(int(end), 0, n))
        if end <= start:
            return refuse("Nothing was added: the span is empty.")

        module_id = self.target_module_id(doc_id, channel)
        name = detector_name(module_id)
        table_refusal = self._table_add_refusal(doc_id, channel, module_id)
        if table_refusal is not None:
            return refuse(table_refusal)
        res = self._session.results.get(doc_id, channel, module_id)
        created = False
        try:
            if module_id == MANUAL_MODULE_ID and (res is None or not len(res.payload.df)):
                created = res is None
                res = self._unfiled_manual_table(doc_id, channel, ((start, end),))
        except Exception as exc:  # noqa: BLE001 — the contract can fail on a degenerate trace
            return refuse(f"Nothing was added: {exc}")

        events = res.payload
        prov = dict(events.provenance or {})
        df = events.df
        why = self._span_refusal(prov, df, name, n, start, end, door=True)
        if why is not None:
            return refuse(why)
        try:
            signal, _ = self._active_signal(prov, strict=True)
        except Exception as exc:  # noqa: BLE001 — surface the reason instead of measuring raw
            return refuse(f"Nothing was added: this table's signal could not be rebuilt ({exc}).")
        if signal is None:
            return refuse("Nothing was added: this channel has no samples.")

        ensure_added_column(df)
        recording, pore_id = self._row_identity(df, doc_id)
        new_id = (int(df["event_id"].max()) + 1) if len(df) else 0
        units = self._session.calibrated(doc_id, channel).units or "pA"
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            row = measure_hand_row(
                signal, float(fs), start, end, provenance=prov, units=units,
                recording=recording, pore_id=pore_id, event_id=new_id, note=note,
                edge=edge or EdgeRecord(bounds_source="start=drawn;end=drawn",
                                        drawn_start=start, drawn_end=end))
        except (ValueError, IndexError) as exc:
            return refuse(f"Nothing was added: the span could not be measured ({exc}).")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        new_events = EventSet(insert_hand_row(df, row), prov)
        if created:
            # The empty table first, so the history has an "absent" baseline to step back
            # to: the first checkpoint of a key is silent, and the row's is the undo step.
            self._chosen_table[(doc_id, channel)] = MANUAL_MODULE_ID
            self._session.add_result(res)
            res = self._session.results.get(doc_id, channel, MANUAL_MODULE_ID) or res
        self._session.add_result(reconcile_result(res, new_events))
        message = f"Added event {new_id} to {name}. {self._undo_hint()} undoes it."
        stored = self._session.results.get(doc_id, channel, module_id)
        crow = (stored.payload.df.loc[stored.payload.df["event_id"] == new_id]
                if stored is not None else None)
        if crow is not None and len(crow) and not bool(crow["accepted"].iloc[0]):
            message = (f"Added event {new_id} to {name}, but it was rejected automatically "
                       f"({crow['flag'].iloc[0] or 'see its flag'}). {self._undo_hint()} undoes it.")
        self.last_add_outcome = AddOutcome(True, message, new_id, module_id, created)
        self.eventAdded.emit(int(new_id), module_id)
        return self.last_add_outcome

    def _gate_add_refusal(self, doc_id: str, channel: int) -> str | None:
        """The door's refusal of a channel that takes no events, or ``None``."""
        if self._gate_for(doc_id, channel)[0]:
            return None
        if self._session.document(doc_id).meta.sample_rate_hz is None:
            return ("Nothing was added: an event needs a sample rate for its dwell time. The "
                    "readout works without one; declare a rate on the Recording tab to add events.")
        kind = self._session.effective_kind(doc_id, channel)
        return ("Nothing was added: events are added on a current channel, and this is a "
                f"{kind.value} channel.")

    def _table_add_refusal(self, doc_id: str, channel: int, module_id: str) -> str | None:
        """The door's refusal of ANY span for the table ``module_id`` (Reconciled, a stale
        table, a detector with no stored table), or ``None``."""
        if module_id == CONSENSUS_MODULE_ID:
            return _RECONCILED_ADD_REFUSAL
        res = self._session.results.get(doc_id, int(channel), module_id)
        try:
            if module_id == MANUAL_MODULE_ID:
                stale = None if res is None else self._manual_stale_reason(res)
                return None if stale is None else f"Nothing was added. {stale}"
            if res is None or not isinstance(res.payload, EventSet):
                return (f"Nothing was added: {detector_name(module_id)} has no stored table on "
                        "this channel. Show a table, or the Manual table.")
            return self._stale_edit_refusal(res, "Nothing was added.")
        except Exception as exc:  # noqa: BLE001 — the reason, not a traceback
            return f"Nothing was added: {exc}"

    def refuse_add_for_the_table(self, doc_id: str, channel: int) -> bool:
        """Refuse an add as :meth:`add_manual_event` would, before any span is looked at, when
        the channel takes no events or the table it files into takes no hand-made row
        (Reconciled, a stale table, a detector with no stored table): the door's own sentence,
        through its own ``last_missed_refusal``, ``runRefused`` and ``last_add_outcome``. False,
        and nothing said, otherwise. Cheap (no contract, no signal), so a gesture asks it before
        anything about its mask: the reason is the table, not the cursors, and the Measure
        tab's preview names it first too."""
        channel = int(channel)
        if self._sel != (doc_id, channel) or not self._session.has_document(doc_id):
            return False                     # the door's own first sentence says it
        sentence = (self._gate_add_refusal(doc_id, channel)
                    or self._table_add_refusal(doc_id, channel,
                                               self.target_module_id(doc_id, channel)))
        if sentence is None:
            return False
        self.last_missed_refusal = sentence
        self.runRefused.emit(sentence)
        self.last_add_outcome = AddOutcome(False, sentence)
        return True

    def add_current_selection_as_event(self) -> int | None:
        """Add the Measure cursors' span as a hand-made event; the ``event_id``, or ``None``.

        A thin wrapper over :meth:`add_manual_event` that reads the span from the trace's
        Measure region. The cursors have to be ON THIS RECORDING: ``measure_bounds`` hands back
        sample indices with no recording attached, and the region may sit on another pane."""
        self.last_missed_refusal = ""
        if self._sel is None:
            return None
        doc_id, channel = self._sel
        if self.target_module_id(doc_id, channel) == CONSENSUS_MODULE_ID:
            # The derived table says so even before a region is drawn: the reason is the
            # table, not the cursors.
            self.last_missed_refusal = _RECONCILED_ADD_REFUSAL
            self.runRefused.emit(_RECONCILED_ADD_REFUSAL)
            return None
        target = self._trace_view.measure_target()
        bounds = self._trace_view.measure_bounds()
        if bounds is None or target is None:
            self.last_missed_refusal = (
                "Measure is on but no region is selected. Press C over the event to catch it, "
                "or drag across it." if self._trace_view.measure_empty() else
                "No region is selected on the trace. Turn on Measure and drag across the event.")
            return None
        if target != self._sel:
            self.last_missed_refusal = (
                "The cursors are on another recording or channel than the one in the Detect "
                "tab. Select that channel and try again.")
            return None
        out = self.add_manual_event(doc_id, channel, int(bounds[0]), int(bounds[1]))
        return out.event_id if out.ok else None

    @staticmethod
    def _events_overlapping(df: pd.DataFrame, start: int, end: int) -> list[int]:
        """``event_id`` of every row whose ``[start_idx, end_idx)`` meets ``[start, end)``."""
        if not len(df):
            return []
        first = df["start_idx"].to_numpy(dtype=float)
        last = df["end_idx"].to_numpy(dtype=float)
        hit = (first < end) & (last > start)           # NaN compares False
        return [int(i) for i in df["event_id"].to_numpy()[hit]]

    @staticmethod
    def _missed_identity(df: pd.DataFrame, doc_id: str) -> tuple[str, str]:
        """The recording + pore_id to stamp on a hand-added event: copy the detection's own
        (from any existing row) so the added event is never a lone stranger; fall back to the
        doc_id when the detection is empty."""
        if len(df):
            return str(df["recording"].iloc[0]), str(df["pore_id"].iloc[0])
        return doc_id, doc_id

    def _characterize_missed(self, data: np.ndarray, fs: float, start: int, end: int,
                             provenance: dict[str, Any], units: str,
                             recording: str, pore_id: str) -> pd.Series | None:
        """Characterize a single hand-added event at ``[start, end)``.

        Delegates to :func:`~nanoscope.analysis.characterize.recharacterize_span`, the ONE
        row-rebuild path — the same call the gap merge and the Event Inspector's mask resize
        make, so a hand-added event is measured on exactly the same basis as a merged or a
        resized one. This method was a third private copy of that padded-window measurement;
        the copies were what let the three paths disagree about ``flag`` and ``accepted``.

        ``prior=None`` says this row replaces nothing, so nothing is inherited: the automatic
        rules are judged purely on the new span. Returns the single SCHEMA row as a Series with
        ABSOLUTE indices, or None if the window is degenerate.

        ``data`` is expected to be the CONDITIONED trace (``_active_signal``), not ``ch.data``."""
        try:
            out = recharacterize_span(
                data, float(fs), start, end,
                provenance=provenance,
                prior=None,
                recording=recording,
                pore_id=pore_id,
                units=units or "pA",
            )
        except (ValueError, IndexError):
            return None
        if len(out) == 0:
            return None
        return out.iloc[0]

    # -- post-detection sub-event merge (curation-style; mutates the active EventSet) ------------
    @property
    def merge_controls(self) -> MergePanel:
        """The owned sub-event merge controls. Exposed so MainWindow (the sole wirer) can route the
        whole-trace / region merge signals onto this panel's ``merge_*`` engine methods — the panel
        stays the owner of the results/selection + curation refresh (exactly as with ``measure_panel``)."""
        return self._merge

    def merge_window_s(self) -> float:
        """The merge window (seconds) set on the controls, so the Event Inspector's 'Merge with
        next' stitches with the SAME window as the whole-trace 'Merge all'."""
        return self._merge.window_s()

    def _active_signal(
        self, provenance: dict[str, Any] | None = None, *, strict: bool = False,
        key: tuple[str, int] | None = None,
    ) -> tuple[np.ndarray | None, float | None]:
        """The trace a re-characterization must measure on, + the sample rate.

        NOT the raw channel. ``detect_events`` measured every reported ``depth_pA`` /
        ``baseline_pA`` / ``rise_s`` on ``lowpass(preprocess_for_detection(raw))``, so a
        merge that re-characterizes the union span on ``ch.data`` reports a different
        quantity under the same column names as the rows it sits next to. Measured on the
        user's -600 mV recording at the default 10 kHz Bessel, merged ``frac_depth`` came
        out 2.6% off at the median (and further with a slower filter, up to a sign flip).
        :func:`~nanoscope.analysis.modules.detection_signal` rebuilds the conditioning
        from the detection's own provenance; a detection that recorded no preprocessing
        is left alone.

        ``(None, None)`` when there is no live target or the rate is unknown (dwell —
        hence a merge — is undefined then). Cached: ~0.12 s for a 3 M-sample recording,
        and the merge entry points are on the GUI thread.
        """
        target = key if key is not None else self._sel
        if target is None:
            return None, None
        doc_id, channel = target
        if not self._session.has_document(doc_id):
            return None, None
        ch = self._session.calibrated(doc_id, channel)
        data = np.asarray(ch.data)
        fs = ch.sample_rate_hz
        if fs is None or data.size == 0:
            return None, None
        if provenance is None:
            return data, float(fs)
        if provenance.get("detector") == "manual" and provenance.get("signal_basis") == "raw":
            # A Manual table is measured on the raw calibrated channel, and every row of it
            # must be handed the same array object (the baseline memo is keyed on identity).
            got = self._raw_signal(doc_id, channel)
            return (None, None) if got is None else got

        try:
            calib = self._session.calibration(doc_id, channel).fingerprint()
        except Exception:  # noqa: BLE001 — a missing calibration must not break a merge
            calib = None
        key = (doc_id, channel, int(data.size), float(fs), calib,
               detection_signal_key(provenance))
        if self._cond_cache is not None and self._cond_cache[0] == key:
            return self._cond_cache[1], float(fs)
        try:
            out = detection_signal(data, float(fs), provenance)
        except Exception:  # noqa: BLE001 — a bad stored param must not break a merge
            if strict:
                # The hand-add door must not fall back to measuring on the raw channel under
                # a table's name: it refuses and says why.
                raise
            out = data
        self._cond_cache = (key, out)
        return out, float(fs)

    def _raw_signal(self, doc_id: str, channel: int) -> tuple[np.ndarray, float] | None:
        """The float32 contiguous raw calibrated channel and its rate, or ``None`` when the
        recording has no samples or no rate. One array per (recording, channel, rate,
        calibration), so a contract and the rows measured under it share the baseline memo."""
        ch = self._session.calibrated(doc_id, channel)
        data = np.asarray(ch.data)
        fs = ch.sample_rate_hz
        if fs is None or data.size == 0:
            return None
        try:
            calib = tuple(self._session.calibration(doc_id, channel).fingerprint())
        except Exception:  # noqa: BLE001
            calib = None
        key = (doc_id, int(channel), int(data.size), float(fs), calib)
        if self._raw_cache is not None and self._raw_cache[0] == key:
            return self._raw_cache[1], float(fs)
        arr = np.ascontiguousarray(data, dtype=np.float32)
        self._raw_cache = (key, arr)
        return arr, float(fs)

    def _stale_merge_report(self, res: AnalysisResult,
                            window_s: float | None = None) -> MergeReport | None:
        """The report a merge returns INSTEAD of merging a table that is on another clock than
        its recording, or was measured under another gain or offset (``None``: go ahead). All
        three entry points ask this first, before ``_active_signal`` -- a merge
        re-characterizes the union spans at the LIVE rate and calibration, so the merged rows
        would be a second clock or gain inside a table the amber line calls entirely the old
        one (S8-DATA1). Nothing runs, nothing moves, no undo step."""
        refusal = self._stale_edit_refusal(res, "Nothing was merged.")
        if refusal is None:
            return None
        n = len(res.payload.df)
        return MergeReport("stale_rate", n, n, window_s=window_s, refusal=refusal)

    def _install_merged(self, res: AnalysisResult, new_events: EventSet) -> None:
        """Re-install a merged EventSet under the SAME (doc, channel, module) key. The resulting
        ``resultsChanged`` drives ``_show_result`` (table + spans + summary + score) and MainWindow
        re-feeds the inspector — the identical refresh path accept/reject and hand-added events use,
        so a merge is just another curation edit downstream.

        Through `modules.reconcile_result`, never a bare ``replace(res, payload=...)``: a
        merge shrinks the frame, and a result whose ``provenance['n_events']`` and
        composed warnings still describe the pre-merge table is what put "1 of 317
        event(s)" over 247 rows and "71 ... curated OUT" into the subpopulation report
        (S7-DET4). All three merge entry points land here, so all three are covered."""
        self._session.add_result(reconcile_result(res, new_events))

    def merge_all_subevents(self, window_s: float) -> MergeReport:
        """Merge sub-events across the WHOLE active detection within ``window_s`` — the
        'Merge all' entry point. **OFF THE GUI THREAD.**

        MEASURED 3.3-8.7 s ON THE OWNER'S OWN RECORDINGS -- comparable to the
        detector's own runtime on 9 M samples, because it re-characterizes every
        surviving span against the conditioned trace. It used to run right here, on
        the GUI thread, with no progress bar, no busy cursor and no status message:
        the window simply stopped repainting for up to nine seconds after a click. A
        frozen window is a window the user clicks again, and this app has already
        written that lesson down twice (see :meth:`remeasure_active_detection`, whose
        docstring says it in as many words about a 3.3 s job).

        It now goes through the same controller everything else expensive uses, which
        is what the finding meant by "the app has a cancellation system it is not
        using here": MainWindow's status-bar progress and its Cancel button are wired
        to ``AnalysisController.started`` / ``finished``, so moving the work here buys
        all three missing affordances at once, plus the ambient cancel token the
        kernels already poll.

        Returns ``'started'`` (or a refusal) IMMEDIATELY; the real outcome arrives on
        :attr:`mergeFinished` and MainWindow posts it with the same
        ``_post_merge_status`` it always did.

        The other two merge entry points stay synchronous ON PURPOSE. Their cost is
        bounded by a selection or by one forward run, not by the table: merging a
        region of a handful of events is milliseconds, and putting a controller job
        (and its refusal-when-busy) in front of it would buy nothing and cost the
        Event Inspector's "merge, then advance" its immediacy.
        """
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return MergeReport("no_detection", 0, 0, window_s=float(window_s))
        if res.module_id == CONSENSUS_MODULE_ID:
            n = len(res.payload.df)
            return MergeReport("reconciled", n, n, window_s=float(window_s))
        stale = self._stale_merge_report(res, float(window_s))
        if stale is not None:
            return stale
        signal, fs = self._active_signal(res.payload.provenance)
        if signal is None or fs is None:
            return MergeReport("no_detection", 0, 0, window_s=float(window_s))
        before = len(res.payload.df)
        if self._pending is not None:
            return MergeReport("busy", before, before, window_s=float(window_s))
        # FROZEN AT DISPATCH, for the reason `frozen_for_dispatch` exists: the table,
        # the Event Inspector and Undo/Redo all curate `res.payload.df` IN PLACE and it
        # stays live for the seconds this runs. Handing the worker that frame would put
        # a pandas frame under two threads.
        events = frozen_for_dispatch(res.payload)

        def job():
            return merge_by_gap(events, signal, fs, max_gap_s=float(window_s))

        if not self._controller.run_callable(job, label="merge_all"):
            return MergeReport("busy", before, before, window_s=float(window_s))
        self._pending, self._pending_sel = "merge_all", self._sel
        # What the answer will be checked against on the way in. Geometry AND curation:
        # the merged table is built from the dispatch-time frame, so installing it over
        # a frame the user has edited since would silently undo the edit.
        self._merge_job = (
            res.doc_id, res.channel, res.module_id, before, float(window_s),
            events.df["event_id"].to_numpy(dtype=np.int64).copy(),
            events.df[["start_idx", "end_idx"]].to_numpy(dtype=np.int64).copy(),
            # ``merge_guard_snapshot``, NOT ``curation_snapshot``: the guard asks "did
            # the user rule on a row while this ran", and the answer is ``accepted`` +
            # ``flag``. ``curation_snapshot`` widened to include ``review`` for the
            # re-measure install (which CAN carry a late review forward), and read here
            # a single "mark reviewed" click during a Merge all made the guard say the
            # rows moved and threw a finished merge away. Must change together with the
            # comparison in `_merge_outcome` -- the snapshot and the diff are one shape.
            merge_guard_snapshot(events.df),
        )
        return MergeReport("started", before, before, window_s=float(window_s))

    def _finish_merge_all(self, obj: object) -> None:
        """Install a finished 'Merge all', or drop it and say so. Emits exactly one
        :attr:`mergeFinished`, on every path.

        THREE THINGS CAN HAVE CHANGED under a job that takes seconds, and the answer
        was computed from none of them:

        * the recording or the detection is gone — drop;
        * the rows moved (an Undo, a Redo, a mask drag, a hand-added event, another
          merge) — drop, because the merged table's rows are not those rows;
        * **the user curated** — drop. A merge is built from the dispatch-time frame
          and installing it would replace an accept/reject the user made while it ran.
          The re-measure path can carry late curation forward because it keeps every
          row; a merge deletes rows, so there is no honest row to carry a decision
          onto, and the only truthful options are "drop" and "say so".
        """
        job, self._merge_job = self._merge_job, None
        if job is None:
            return
        doc_id, channel, module_id, before, window_s, ids, geom, curation = job
        report = self._merge_outcome(
            obj, doc_id, channel, module_id, before, window_s, ids, geom, curation)
        self.mergeFinished.emit(report)

    def _merge_outcome(self, obj: object, doc_id: str, channel: int, module_id: str,
                       before: int, window_s: float, ids, geom, curation) -> MergeReport:
        if not (isinstance(obj, tuple) and len(obj) == 2):
            return MergeReport("dropped", before, before, window_s=window_s)
        if not self._session.has_document(doc_id):
            return MergeReport("dropped", before, before, window_s=window_s)
        res = self._session.results.get(doc_id, channel, module_id)
        if res is None or not isinstance(res.payload, EventSet):
            return MergeReport("dropped", before, before, window_s=window_s)
        live = res.payload.df
        moved = (len(live) != ids.size
                 or not np.array_equal(live["event_id"].to_numpy(dtype=np.int64), ids)
                 or not np.array_equal(
                     live[["start_idx", "end_idx"]].to_numpy(dtype=np.int64), geom)
                 or not merge_guard_snapshot(live).equals(curation))
        if moved:
            return MergeReport("dropped", before, len(live), window_s=window_s)
        new_events, n = obj
        # ``merge_by_gap`` returns a MergeOutcome — still the (eventset, n_merged) pair,
        # with the occupancy refusals attached. A plain tuple (an older cached job, a
        # test double) reads as zero refusals rather than raising.
        refused = int(getattr(obj, "n_refused", 0))
        if n == 0:
            # Refused is NOT a no-op: "No sub-events within 10 ms to merge" would be a
            # lie about a table where ten runs were within the window and every one of
            # them was mostly open pore.
            status = "low_occupancy" if refused else "noop"
            return MergeReport(status, before, before, window_s=window_s,
                               n_refused_low_occupancy=refused)
        self._install_merged(res, new_events)
        return MergeReport("ok", before, len(new_events.df), window_s=window_s,
                           n_refused_low_occupancy=refused)

    def merge_selection_subevents(self) -> MergeReport:
        """Merge every detected event overlapping the on-trace Measure selection into one (the
        'Merge events in selection' entry point; an explicit selection overrides the window). Needs
        the Measure region active ON THIS TARGET — returns ``no_selection`` when there is none.

        The selection has to be on the recording being merged, and that is not implied by there
        being a selection at all: :meth:`TraceView.measure_bounds` returns SAMPLE INDICES, and the
        Measure region may well be sitting on another recording's pane (MainWindow's PSD action
        guards the identical pattern with :meth:`TraceView.measure_target`, for the identical
        reason). Merging one recording's indices into another recording's event table would
        collapse whichever rows happen to live at those sample numbers — a silent, wrong,
        undo-able-but-invisible edit."""
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return MergeReport("no_detection", 0, 0)
        if res.module_id == CONSENSUS_MODULE_ID:
            n = len(res.payload.df)
            return MergeReport("reconciled", n, n)
        stale = self._stale_merge_report(res)
        if stale is not None:
            return stale
        target = self._trace_view.measure_target()
        bounds = self._trace_view.measure_bounds()
        if bounds is None or target is None or self._sel is None or target != self._sel:
            # A region on ANOTHER recording is reported as "no selection" deliberately:
            # from this target's point of view there is none, and the status line's
            # "drag a region on the trace first" is the action that fixes it either way.
            return MergeReport("no_selection", 0, 0)
        signal, fs = self._active_signal(res.payload.provenance)
        if signal is None or fs is None:
            return MergeReport("no_detection", 0, 0)
        i0, i1 = int(bounds[0]), int(bounds[1])
        before = len(res.payload.df)
        out = merge_region(res.payload, signal, fs, t0_s=i0 / fs, t1_s=i1 / fs)
        new_events, n = out
        refused = int(getattr(out, "n_refused", 0))
        if n == 0:
            # The drag covered two or more events and they were mostly open pore: say
            # that, rather than "fewer than two events overlap the selection".
            status = "low_occupancy" if refused else "noop"
            return MergeReport(status, before, before, n_refused_low_occupancy=refused)
        self._install_merged(res, new_events)
        return MergeReport("ok", before, len(new_events.df))

    def merge_event_with_next(self, event_id: int, window_s: float) -> MergeReport:
        """Merge the given event with the following event(s) within ``window_s`` (the Event
        Inspector's 'Merge with next'): walk the forward run under the SAME gap rule, merge just
        that local run (``index_range`` keeps the rest untouched) and report the ``event_id`` to
        advance to. A no-op when nothing sits within the window ahead.

        THE WALK IS BOUNDED BY OCCUPANCY, not only by the gap. "Merge with next" is one click on
        one event, but the run it walks is transitive like every other merge path: on a regularly
        spaced train the loop ran to the end of the recording, and the single click produced one
        row spanning hundreds of milliseconds. The run therefore stops growing as soon as taking
        the next event would drop it below
        :data:`~nanoscope.analysis.merge.MIN_MERGE_OCCUPANCY` — the user gets the fragments that
        really are one translocation and keeps the rest, instead of an all-or-nothing refusal on a
        button whose whole point is to work event by event."""
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return MergeReport("no_detection", 0, 0)
        if res.module_id == CONSENSUS_MODULE_ID:
            n = len(res.payload.df)
            return MergeReport("reconciled", n, n, window_s=float(window_s))
        stale = self._stale_merge_report(res, float(window_s))
        if stale is not None:
            return stale
        signal, fs = self._active_signal(res.payload.provenance)
        if signal is None or fs is None:
            return MergeReport("no_detection", 0, 0)
        df = res.payload.df
        before = len(df)
        order = np.argsort(df["start_idx"].to_numpy(dtype=np.int64), kind="stable")
        starts = df["start_idx"].to_numpy(dtype=np.int64)[order]
        ends = df["end_idx"].to_numpy(dtype=np.int64)[order]
        ids = df["event_id"].to_numpy(dtype=np.int64)[order]
        pos = np.flatnonzero(ids == int(event_id))
        if pos.size == 0:
            return MergeReport("no_detection", before, before)
        p = int(pos[0])
        max_gap = gap_window_samples(window_s, fs)
        run_end = p
        # ``cur_end`` is the running MAXIMUM end of the run, matching
        # ``group_starts_by_gap``: a curated table can hold a short event nested inside a
        # long one, and comparing against the previous row's end alone would read a huge
        # gap after the nested one and stop the walk early.
        cur_end = int(ends[p])
        refused = 0
        while run_end + 1 < starts.size and (starts[run_end + 1] - cur_end) <= max_gap:
            if (span_occupancy(starts[p:run_end + 2], ends[p:run_end + 2])
                    < MIN_MERGE_OCCUPANCY):
                refused = 1
                break
            run_end += 1
            cur_end = max(cur_end, int(ends[run_end]))
        if run_end == p:
            # Nothing was taken: either nothing was within the window (noop) or the one
            # candidate ahead would have made a span that is mostly open pore.
            status = "low_occupancy" if refused else "noop"
            return MergeReport(status, before, before, int(event_id),
                               n_refused_low_occupancy=refused)
        i0, i1 = int(starts[p]), cur_end
        out = merge_by_gap(
            res.payload, signal, fs, max_gap_s=float(window_s), index_range=(i0, i1))
        new_events, n = out
        refused += int(getattr(out, "n_refused", 0))
        if n == 0:
            status = "low_occupancy" if refused else "noop"
            return MergeReport(status, before, before, int(event_id),
                               n_refused_low_occupancy=refused)
        self._install_merged(res, new_events)
        return MergeReport("ok", before, len(new_events.df), self._event_after(new_events.df, i0),
                           n_refused_low_occupancy=refused)

    @staticmethod
    def _event_after(new_df: pd.DataFrame, merged_start: int) -> int:
        """The ``event_id`` to browse to after a 'Merge with next': the first event starting at or
        after the merged event's end, else the merged event itself (it was the last)."""
        s = new_df["start_idx"].to_numpy(dtype=np.int64)
        e = new_df["end_idx"].to_numpy(dtype=np.int64)
        ids = new_df["event_id"].to_numpy(dtype=np.int64)
        if ids.size == 0:
            return -1
        mpos = np.flatnonzero(s == int(merged_start))
        if mpos.size == 0:
            return int(ids[0])
        m = int(mpos[0])
        after = np.flatnonzero(s >= int(e[m]))
        return int(ids[after[0]]) if after.size else int(ids[m])

    # -- migration: re-measure against the configured estimator ----------------------------------
    def remeasure_active_detection(self) -> str:
        """Re-measure the shown detection's amplitudes against the live estimator.

        THE OFFERED BUTTON of §4.2.3, and everything about it is deliberate:

        * it is only ever reached by a CLICK -- no code path calls it on load, on
          selection, or after a config edit, because a number that changes 15x
          between two openings of the same project with no prompt is
          indistinguishable from data corruption;
        * it re-measures, it does not re-detect, so the curated event set survives;
        * it runs off the GUI thread, because 1641 events on the owner's 3 M-sample
          apo file cost ~3.3 s and a frozen window during a destructive-looking
          operation is how a user concludes the app has hung and force-quits it;
        * it is cancellable, through the ambient token the controller installs.

        Returns a status token for MainWindow's status line: ``'started'``,
        ``'no_detection'``, ``'no_signal'``, ``'no_config'`` or ``'busy'``.
        """
        if self._pending is not None:
            return self._refuse_baseline_job("busy")
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return self._refuse_baseline_job("no_detection")
        if res.module_id == CONSENSUS_MODULE_ID:
            return self._refuse_baseline_job("reconciled")
        if res.module_id == MANUAL_MODULE_ID:
            # A Manual table is repaired by Rebuild: the re-measure engine refuses a table on
            # another clock and holds times fixed, which is exactly what a Manual table needs
            # moved after a rate declaration.
            return self.rebuild_manual_table()
        stale = self._stale_edit_refusal(res, "Nothing was re-measured.", calibration=False)
        if stale is not None:
            return self._refuse_baseline_job("stale_rate", stale)
        if self._calibration_moved(res):
            # A re-measure reads the LIVE calibration and keeps the table's old calibration
            # stamp, so it would install depths under the new gain stamped as the old one,
            # and the line above the table would go on saying they are stale.
            return self._refuse_baseline_job("stale_calibration")
        if self._reference_redetection_needed(res):
            return self._refuse_baseline_job("reference_redetect")
        signal, fs = self._active_signal(res.payload.provenance)
        if signal is None or fs is None:
            return self._refuse_baseline_job("no_signal")
        cfg = self._live_baseline_config()
        if cfg is None:
            return self._refuse_baseline_job("no_config")
        if not self._launch_remeasure(res, signal, float(fs), cfg, "remeasure"):
            # The run gate refused (a batch pass is in flight). Same blocker, same word:
            # "busy" already means "another analysis is still running".
            return self._refuse_baseline_job("busy")
        self._say_baseline(
            "started", f"Re-measuring {len(res.payload.df)} events against "
                       f"{cfg.describe()}…")
        return "started"

    def compare_baseline_estimators(self) -> str:
        """Run §4.2.7's comparison and show it. Installs nothing by itself.

        Same job, same code path, same numbers as the button it sits beside -- the
        dialog is handed the comparison that came out of the very rows a re-measure
        would install, so it cannot describe a computation the button would not do.
        """
        if self._pending is not None:
            return self._refuse_baseline_job("busy")
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return self._refuse_baseline_job("no_detection")
        if res.module_id == CONSENSUS_MODULE_ID:
            return self._refuse_baseline_job("reconciled")
        if res.module_id == MANUAL_MODULE_ID:
            return self._refuse_baseline_job(
                "manual", "The Manual table is measured on the raw trace under the confirmed "
                          "open-pore estimator. To see what another estimator changes, show a "
                          "detector table and compare there; Rebuild re-measures this one.")
        stale = self._stale_edit_refusal(res, "Nothing was re-measured.", calibration=False)
        if stale is not None:
            return self._refuse_baseline_job("stale_rate", stale)
        if self._reference_redetection_needed(res):
            return self._refuse_baseline_job("reference_redetect")
        signal, fs = self._active_signal(res.payload.provenance)
        if signal is None or fs is None:
            return self._refuse_baseline_job("no_signal")
        cfg = self._live_baseline_config()
        if cfg is None:
            return self._refuse_baseline_job("no_config")
        if not self._launch_remeasure(res, signal, float(fs), cfg, "compare"):
            return self._refuse_baseline_job("busy")
        self._say_baseline(
            "started", "Comparing open-pore estimators on this recording…")
        return "started"

    #: The refusals both baseline entry points share, in the user's terms. One
    #: sentence per blocker, named here so the menu path and the banner path cannot
    #: describe the same refusal two different ways.
    _BASELINE_REFUSALS = {
        "busy": "Another analysis is still running — wait for it to finish, or "
                "cancel it.",
        "no_detection": "Run detection on a current channel first — there are no "
                        "events to measure.",
        "no_signal": "This recording has no sample rate, so an open-pore window in "
                     "seconds has no meaning here.",
        "no_config": "The open-pore baseline controls are not set — open the "
                     "Signal tab, press Edit baseline… and choose (or probe for) a window.",
        "reconciled": _RECONCILED_BASELINE_REFUSAL,
        "stale_calibration": "Nothing was re-measured. Re-run first — the calibration "
                             "changed since this table was detected.",
        "reference_redetect": "The user open-pore reference changed. Preview it, then press Detect "
                              "to recompute noise, polarity and event candidates. Depth-only "
                              "re-measurement would leave the old detection in place.",
    }

    def _say_baseline(self, token: str, message: str) -> None:
        """The ONE place `baselineJobStatus` is emitted. Every other spelling is a
        path that can forget to say it finished, and MainWindow leaves the last
        sentence in the status bar until something replaces it -- so a silent exit
        reads as a job still running. An AST guard in
        ``tests/gui/test_baseline_migration.py`` keeps this the only emitter."""
        self._baseline_said = True
        self.baselineJobStatus.emit(token, message)

    def _refuse_baseline_job(self, token: str, message: str | None = None) -> str:
        """Say why, then return the token. Never a silent no-op: a click that does
        nothing and explains nothing is indistinguishable from a hang.

        ``message`` is for the one refusal whose sentence names numbers (``stale_rate``: the
        two rates), which a table of fixed sentences cannot hold. The kernel's own refusal of
        the same table (``remeasure._require_same_rate``) used to be the only one, and reached
        the user as a ``ValueError`` modal (S8-DATA4)."""
        self._say_baseline(
            token, self._BASELINE_REFUSALS.get(token, "") if message is None else message)
        return token

    def _launch_remeasure(self, res: AnalysisResult, signal: np.ndarray, fs: float,
                          config: Any, mode: str) -> bool:
        """Start the shared re-measure job off-thread; True when it actually started.
        ``mode`` decides what is done with the answer when it lands (install it, or only
        report it).

        False means the run gate refused (a batch pass is in flight). The caller must then
        NOT say "started" — this surface's contract is exactly one terminal message per
        started job, and a "Re-measuring 1641 events…" that no job will ever finish is the
        stuck-status-line defect that contract exists to prevent."""
        # FROZEN AT DISPATCH. `res.payload`'s frame is the one the results table, the
        # Event Inspector and Undo/Redo curate IN PLACE, and it stays live for the 3-4 s
        # this runs; handing it to the worker put a pandas frame under two threads.
        # After this line, everything the user does is unambiguously an edit made
        # DURING the job, which is what lets the install have one rule for all of them.
        events = frozen_for_dispatch(res.payload)
        # The detector's OWN polarity, not one measured here: a re-measure must
        # reproduce the frame the rows were detected in. `derive_polarity` reads +1
        # on the owner's raw drifting traces, and a one-sided mask pointed the wrong
        # way moves the baseline by up to 312 pA.
        pol = events.provenance.get("polarity") if events.provenance else None
        source = self._baseline.param_source()
        # The table stays LIVE for the seconds this runs, and the model curates the
        # shared frame in place. Snapshot what the curator had said when the job was
        # dispatched, so the install can carry over anything he says while it runs
        # instead of overwriting it with a three-second-old view of his intent.
        # ...and the params block the run is measuring with, captured at the same
        # instant as the config so the two cannot disagree. `BaselinePanel.params()`
        # is the ONE definition of which keys are parameters and which are derived
        # (the fingerprint is derived, and a derived value in a params dict is a
        # value that can contradict the parameters beside it).
        params_snapshot = dict(self._baseline.params())
        curation = curation_snapshot(events.df)

        def job():
            from ..analysis.remeasure import remeasure_events
            return remeasure_events(
                events, signal, fs, config=config,
                polarity=int(pol) if pol in (-1, 1) else None,
                param_source=source,
            )

        # Nothing about the in-flight job is recorded until the job exists. A refused
        # start that had already overwritten ``_remeasure_target`` / ``_remeasure_curation``
        # would leave a LATER answer to be installed against this one's snapshot.
        if not self._controller.run_callable(job, label=f"baseline_{mode}"):
            return False
        self._pending, self._pending_sel = mode, self._sel
        self._remeasure_target = (res.doc_id, res.channel, res.module_id)
        self._remeasure_curation = curation
        self._remeasure_params = params_snapshot
        self.note_run_started()
        return True

    def _on_remeasure_finished(self, result: Any, install: bool) -> None:
        """A finished re-measure lands here, and says so exactly once.

        The wrapper is the invariant, not politeness: every entry point emits
        ``baselineJobStatus('started', ...)`` and MainWindow puts that in the status
        bar, so a path that finishes without a terminal message leaves "Comparing
        open-pore estimators on this recording…" on screen for the rest of the
        session. Measured: the compare path emitted ONE signal ever when the dialog
        was dismissed rather than accepted, and four more exits (recording closed,
        detection replaced, target lost) said nothing at all. A guarantee that has to
        be repeated at six ``return`` statements is a guarantee one of them will
        forget, so it is written once here.
        """
        self._baseline_said = False
        try:
            self._remeasure_finished(result, install)
        finally:
            if not self._baseline_said:
                self._say_baseline(
                    "dropped",
                    "The re-measure finished, but the detection it was measuring is "
                    "no longer on screen. Nothing changed.")

    def _remeasure_finished(self, result: Any, install: bool) -> None:
        """The body. See `_on_remeasure_finished` for why it is wrapped.

        Three things can have changed under a job that takes seconds, and each is
        answered rather than assumed:

        * **The user curated.** The table stays live throughout, so the live rows are
          diffed against the snapshot taken at dispatch, per column, and anything he
          said in the meantime is carried onto the result by
          `remeasure.merge_late_curation` -- a retraction as faithfully as a
          rejection, while the row's freshly RE-DERIVED automatic tokens stay the new
          measurement's.
        * **The rows moved, or are not the same rows** -- an Undo, a Redo, an Event
          Inspector mask drag, a merge, a hand-added event, a fresh detection. Those
          are not what was measured, so the answer is dropped and SAID; installing
          over them would undo the edit under a status line denying it.
        * **The recording or the detection is gone.** The answer is dropped, the same
          rule the surrogate studies follow.

        The target is re-resolved from the STORE rather than from the result object
        the job captured, for exactly the first reason.
        """
        target, self._remeasure_target = self._remeasure_target, None
        before, self._remeasure_curation = self._remeasure_curation, None
        params_block, self._remeasure_params = self._remeasure_params, None
        if target is None:
            return
        doc_id, channel, module_id = target
        if not self._session.has_document(doc_id):
            return
        res = self._session.results.get(doc_id, channel, module_id)
        if res is None or not isinstance(res.payload, EventSet):
            return
        if not install:
            # Terminate the status line BEFORE the modal dialog: `exec()` blocks, so
            # a message emitted after it would leave "Comparing…" standing for as
            # long as the report is open, and would never arrive at all if the user
            # dismissed it (the measured defect -- one signal, ever).
            c = result.comparison
            units = self._medians_unit(res)
            self._say_baseline(
                "compared",
                f"Compared {c.n_events} events: median depth "
                f"{c.median_old_depth_pA:.4g} → {c.median_new_depth_pA:.4g}"
                f"{' ' + units if units else ''} ({c.median_ratio:.3g}×). Nothing changed.")
            self._show_comparison(result.comparison, units)
            return

        df = result.events.df
        # UNCONDITIONAL. `merge_late_curation` is not only the curation carry -- it is
        # where the answer is checked against the rows the store holds NOW
        # (`remeasure.assert_answer_describes`), and that check is the only thing that
        # makes the sentence this method ends with true rather than asserted. Behind
        # `if before is not None` the whole precondition was skippable by whichever
        # path lost the snapshot; a null snapshot is the honest stand-in for "no
        # curation was made", and it leaves the geometry check running.
        if before is None:
            before = curation_snapshot(res.payload.df)
        try:
            df = merge_late_curation(df, res.payload.df, before)
        except ValueError as exc:
            # The rows MOVED, or are not the same rows (an Undo, a Redo, an Event
            # Inspector mask drag, a merge, a hand-added event, a fresh detection).
            # Those are not what was measured, so the answer is dropped and SAID --
            # installing over them would silently undo the edit the user just made,
            # under a status line claiming the geometry was unchanged.
            self._say_baseline("superseded", f"Re-measure discarded: {exc}")
            return

        # Through `reconcile_result`, so the result's warnings are REBUILT from the rows
        # and the provenance rather than replaced by the new baseline's list alone.
        # ``warnings=tuple(result.comparison.warnings)`` here deleted every advisory the
        # detector had authored -- filter-limited, boundary-clipped, saturated-rail,
        # notch-settling, smoothing, normalized-units, detrend, polarity -- and no
        # surface restored them; measured: four warnings before the click, one after,
        # with the three filter-limited rows still accepted and still exported (S7
        # MISSED-1). The new estimator's own advisories arrive through
        # ``provenance['baseline_warnings']``, which the engine now stamps.
        run = dict(res.params or {})
        if (all(str(k).startswith("baseline_") for k in run)
                and res.module_id in (_MODULE_ID, _CUSUM_MODULE_ID)):
            # A v1/v2 table stored no params: its run is known from the detector's stamp
            # alone. Start from that, or the estimator's keys below become the whole run,
            # and the table is judged, reverted and re-run without its chain, thresholds or
            # polarity (the stamp is read only while params name no run). A table re-measured
            # before this held those keys alone, and is repaired the same way.
            try:
                run = schmitt_params_from_result(res)
            except (TypeError, ValueError):
                run = {}    # an unreadable stamp; the install must still land
        new_res = reconcile_result(
            res, EventSet(df, result.events.provenance),
            # The params a "Re-run" would reproduce this result with. Left alone, they
            # would go on naming the estimator that has just been replaced, so a
            # later calibration re-run would silently measure the depths back down
            # again -- and `params` and `provenance` would disagree about one result.
            params={**{k: v for k, v in run.items() if not str(k).startswith("baseline_")},
                    **(params_block or {})},
            baseline_fingerprint=result.fingerprint,
        )
        # Through the store, so the SAME refresh path a merge and a curation edit use
        # repaints the table, the spans, the summary and the staleness banner. A Re-measure
        # is run from the form on screen as Detect is (`_on_results_changed`).
        self._landing_form_run = target
        self._landing_form_state, self._form_run_state = self._form_run_state, None
        self.landing_remeasure = (doc_id, int(channel), module_id)
        try:
            self._session.add_result(new_res)
        finally:
            self._landing_form_run = self._landing_form_state = None
            self.landing_remeasure = None
        self._last_comparison = result.comparison
        c = result.comparison
        units = self._medians_unit(res)
        self._say_baseline(
            "remeasured",
            f"Re-measured {c.n_events} events: median depth "
            f"{c.median_old_depth_pA:.4g} → {c.median_new_depth_pA:.4g}"
            f"{' ' + units if units else ''} "
            f"({c.median_ratio:.3g}×). Detection geometry and curation unchanged.")

    def _medians_unit(self, res: AnalysisResult) -> str:
        """The one unit of a "median depth a → b" sentence about ``res``: the stored depths'
        and the live channel's, or "" when those differ or neither is declared. A table detected
        with Normalize on is re-measured on its own scale."""
        stored = result_units(self._session, res)
        if normalized_unit(res.payload.provenance):
            return stored
        return stored if stored == self._selection_units((res.doc_id, int(res.channel))) else ""

    def _show_comparison(self, comparison: Any, units: str = "pA") -> None:
        from .panels import EstimatorCompareDialog

        self._last_comparison = comparison
        dlg = EstimatorCompareDialog(comparison, self, units=units)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            # "Re-measure now" from inside the report. Goes through the ordinary
            # entry point, so the gating, the target resolution and the off-thread
            # dispatch are the same ones the banner's button uses.
            self.remeasure_active_detection()

    @property
    def last_comparison(self) -> Any:
        """The most recent comparison this panel computed (tests and MainWindow's
        status line read it; nothing else depends on it)."""
        return self._last_comparison

    def selected_event_id(self) -> int | None:
        """The ``event_id`` under the trace marker, or None when nothing is selected.

        Gated on the marker, not on ``_selected_id`` alone: installing a new detection removes
        the marker but leaves the remembered id, which would name an event of the OLD table."""
        return self._selected_id if self._marker_id is not None else None

    def select_event(self, event_id: int) -> None:
        """Public entry point (the Event Inspector) to select an event exactly as a table-row
        click would: highlight the matching row, which drives the trace zoom + marker via
        :meth:`_on_event_selected`. The panel stays the owner of the table + overlays."""
        self._table.select_event(int(event_id))

    def event_ids(self) -> np.ndarray:
        """The ``event_id`` column of the event table on screen (empty when there is none)."""
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return np.empty(0, dtype=np.int64)
        df = res.payload.df
        if "event_id" not in df.columns:
            return np.empty(0, dtype=np.int64)
        return df["event_id"].to_numpy(dtype=np.int64)

    def go_to_event(self, event_id: int) -> bool:
        """View ▸ Go to event…: select ``event_id`` AND frame the trace on it, every time.

        :meth:`select_event` is a table-row click, and a click on the row that is already
        current changes no selection, so nothing re-zooms: after panning away from the
        selected event, "go to" it would have done nothing at all. When the selection did
        not run (the marker is the one that was there before) this runs the same framing a
        selection change runs (:meth:`_on_event_selected`), so the two ways in cannot frame
        differently. ``False`` when the table on screen has no such event — nothing is
        moved then.
        """
        if not np.any(self.event_ids() == int(event_id)):
            return False
        before = (self._selected_id, self._marker_id)
        self._table.select_event(int(event_id))
        if (self._selected_id, self._marker_id) == before:
            self._on_event_selected(int(event_id))
        return True

    def set_event_accepted(self, event_id: int, accepted: bool) -> None:
        """Public entry point (the Event Inspector) to curate one event THROUGH the table model,
        so the checkbox repaints and the summary + span overlays refresh via the model's
        ``acceptanceChanged``. The shared df is the single source of truth."""
        self._table.set_accepted_by_id(int(event_id), bool(accepted))

    def refresh_after_edit(self, event_id: int) -> None:
        """Public entry point (the Event Inspector) after it RESIZED event ``event_id`` on the
        shared df — new ``[start_idx, end_idx]`` and recomputed stats. Repaint that table row,
        redraw the span overlay (the span moves to the new bounds) and refresh the summary; if the
        edited event is the selected one, re-zoom + re-drop its marker at the new bounds. The panel
        stays the owner of the table + overlays — the inspector only edits the shared df + emits."""
        self._table.refresh_event(int(event_id))
        self._redraw_spans_from_df()
        self._refresh_summary_from_table()
        self._refresh_score()
        if self._selected_id is not None and int(event_id) == int(self._selected_id):
            self._on_event_selected(int(event_id))

    def resync_curation(self) -> None:
        """Public entry point (the Event Inspector) after a BATCH curation (Accept all / Reject all)
        rewrote the whole ``accepted`` column on the shared df. Reset the table so every checkbox
        repaints from the df, redraw the span overlay to the accepted set and refresh the summary —
        a model reset, not per-cell, because every row may have flipped at once."""
        res = self._stored_detection()
        if res is not None and isinstance(res.payload, EventSet):
            df = res.payload.df
            if CONSENSUS_LABEL_CONFLICTS_COL in df.columns and "flag" in df.columns:
                # This audit column is live curator state, not frozen creation metadata.
                # Applying/clearing a label can resolve a merged ``key=a|b`` conflict;
                # recompute before the label signal reaches the undo checkpoint/export gate.
                df[CONSENSUS_LABEL_CONFLICTS_COL] = pd.array(
                    ["|".join(sorted(label_conflicts(flag)))
                     for flag in df["flag"].to_numpy(dtype=object)],
                    dtype="string",
                )
        self._table.refresh_all()
        self._redraw_spans_from_df()
        self._refresh_summary_from_table()
        self._refresh_score()

    def _refresh_fit_text(self, failed: Mapping[str, str] | None = None) -> None:
        """Show the fits THE TABLE ON SCREEN has stored — and, for a stored fit that is not
        its own, one sentence saying so. Nothing when there is nothing to say.

        WRITES ON EVERY EXIT, including the empty one. It used to write only when the
        target had a fit (``if parts:``, no else), and the only writer of the empty
        string was :meth:`_clear_results`, which a repoint reaches only when the new
        target has no DETECTION at all. So with two detected recordings, fitting A and
        then selecting B left A's dwell/depth summary verbatim in the Fits box beside B's
        own event table, title, Summary and baseline — measured: "n = 115 ... tau_1 =
        0.0161541 s" from the -1000 mV run under a title naming the -600 mV file whose
        Summary read 317 events. ``FitResult.summary()`` carries no doc_id, path or
        channel, so nothing on screen said whose numbers those were, and a round trip
        between the two recordings did not clear it.

        The empty box is the honest answer for a target with no fit: the Fit button
        beside it is live and says so. A fit that FAILED is a different sentence, written
        by :meth:`_on_fit_requested` from the exception it caught — text this method
        cannot re-derive from the store, so the press hands it in as ``failed``
        (``{"dwell": "dwell fit failed: ...", ...}``) and it is laid out in the failed
        half's place, beside whatever the store holds for the other.

        THE SAME RULE ONE LEVEL DOWN (S8-RD1): "the target" is a recording AND a table.
        The store keeps one dwell fit and one depth fit per recording and channel, so the
        Schmitt, CUSUM and Reconciled tables of a recording share one slot, and this box
        printed whatever sat in it beside whichever table the Table selector named —
        Schmitt's n = 316 under CUSUM's 370 candidates, the same fit beside a merged
        table (246 accepted), a re-run (44 events) and an Undo of either, and after a
        half-failed Fit one detector's dwell fit beside another's depth fit. A fit is
        printed only when ``judge_stored_fit`` says it belongs to the table shown — the
        export's own two guards plus the table the fit records — and the rest are named
        in :meth:`_fit_not_shown_notes` with the way out. ONE helper, because the box has
        to be redrawn from every route that changes what it sits beside: a table shown
        (the selector, a merge, a re-run, Undo, a reopened project), a fit landing, and
        an accept/reject (:meth:`_refresh_summary_from_table`). Patching each route left
        the next one out.
        """
        parts: list[str] = []
        res = self._stored_detection()
        if self._sel is not None and res is not None and isinstance(res.payload, EventSet):
            doc_id, channel = self._sel
            elsewhere: list[tuple[str, FitVerdict]] = []
            for mid, kind in (("fit.dwell", "dwell"), ("fit.depth", "depth")):
                if failed and kind in failed:
                    parts.append(failed[kind])
                    continue
                stored = self._session.results.get(doc_id, channel, mid)
                if stored is None or not hasattr(stored.payload, "summary"):
                    continue
                verdict = judge_stored_fit(stored, res)
                if verdict.current:
                    parts.append(stored.payload.summary())
                else:
                    elsewhere.append((kind, verdict))
            parts.extend(self._fit_not_shown_notes(res, elsewhere))
        self._stats.set_fit_text("\n\n".join(parts))

    def _fit_not_shown_notes(
        self, res: AnalysisResult, elsewhere: list[tuple[str, FitVerdict]],
    ) -> list[str]:
        """One sentence per reason a stored fit is NOT printed beside the table ``res``, each
        saying what is wrong with it and what to do (every one ends in "press Fit": a fit of
        the table as it stands is one click and a second away, and the stored one is neither
        wrong nor lost — it simply is not about this table).

        Fits that share a reason and a source are named in one sentence, so a Schmitt pair
        sitting under CUSUM reads as one fact rather than two copies of it.

        THE EVENTS CAN CHANGE WHERE THE COUNT CANNOT SEE IT. A fit records a digest of the
        values it fitted (``FitVerdict.digest_moved``), so an event swapped, resized or
        re-measured at an unchanged count is caught -- and the count sentence would then read
        "made on 316 accepted events and the table has 316 now", a change described as none.
        Where the counts agree (or the fit recorded none), the digest is the only witness and
        the sentence says what it saw. A re-measure moves ``frac_depth`` and not ``dwell_s``,
        so it stales the depth fit alone; ``digest_moved`` is in the grouping key so the two
        halves of a pair are named together only when one sentence is true of both.
        """
        if not elsewhere:
            return []
        groups: dict[tuple[str, str, int | None, bool], list[str]] = {}
        for kind, v in elsewhere:
            groups.setdefault((v.reason, v.made_on, v.n_fit, v.digest_moved), []).append(kind)
        n_now = elsewhere[0][1].n_now             # the same table, so the same count, for all
        this = f"this {detector_name(res.module_id)} table"
        notes: list[str] = []
        for (reason, made_on, n_fit, digest_moved), kinds in groups.items():
            one = len(kinds) == 1
            subject = f"The stored {' and '.join(kinds)} {'fit' if one else 'fits'}"
            was = "was" if one else "were"
            if reason == FIT_OTHER_TABLE:
                where = f"the {detector_name(made_on)} table"
                if n_fit is not None:
                    where += f" ({n_fit:,} accepted events)"
                notes.append(f"{subject} belong{'s' if one else ''} to {where}, not to {this} "
                             f"— press Fit to fit this one.")
            elif reason == FIT_EVENTS_CHANGED and digest_moved and n_fit in (None, n_now):
                notes.append(
                    f"{subject} predate{'s' if one else ''} a change to {this}: the fitted "
                    f"events changed since the fit (swapped, resized or re-measured) — press "
                    f"Fit to fit it as it stands.")
            elif reason == FIT_EVENTS_CHANGED:
                notes.append(
                    f"{subject} predate{'s' if one else ''} a change to {this}: "
                    f"{'it' if one else 'they'} {was} made on {n_fit:,} accepted events and the "
                    f"table has {n_now:,} now (curated, merged, re-run or changed by Undo "
                    f"since) — press Fit to fit it as it stands.")
            elif reason == FIT_CALIBRATION_MOVED:
                doc_id, channel = self._sel
                live = self._session.calibration(doc_id, channel).fingerprint()
                if tuple(res.calibration_fingerprint) != tuple(live):
                    # The TABLE is the outdated one (its amber line says so): another Fit
                    # would land under the new calibration on events measured under the old.
                    tail = (", and the calibration has changed since the table was detected "
                            "— re-run detection, then press Fit.")
                else:
                    tail = " — press Fit to fit this one."
                notes.append(f"{subject} {was} made under a different calibration than {this} "
                             f"was measured under{tail}")
            elif reason == FIT_UNRECORDED:
                they = "it" if one else "they"
                notes.append(
                    f"{subject} record{'s' if one else ''} no table (an earlier NanoScope, or "
                    f"the Distributions page, saved {'it' if one else 'them'}), so {they} "
                    f"{'is' if one else 'are'} not shown beside {this} — press Fit to fit "
                    f"this one.")
        return notes

    # -- event navigation ------------------------------------------------------------------------
    def _on_event_selected(self, event_id: int) -> None:
        if self._sel is None:
            return
        doc_id, channel = self._sel
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return
        df = res.payload.df
        match = df.index[df["event_id"].to_numpy(dtype=np.int64) == int(event_id)]
        if len(match) == 0:
            return
        self._selected_id = int(event_id)   # remembered so a later mask edit can re-zoom + re-mark
        row = df.loc[match[0]]
        start_idx = int(row["start_idx"])
        end_idx = int(row["end_idx"])

        # The axis the CURVE is drawn against (through the layer's alignment offset), not the
        # document's native one. Zooming to a native-axis x on an aligned layer frames a
        # stretch of trace `time_offset_s` away from the event the user clicked — the same
        # offset-0 mistake as the visible-range mapping above.
        xax = self._trace_view.x_axis_for(doc_id, channel)
        vals = xax.values
        if vals.size == 0:
            return
        i0 = int(np.clip(start_idx, 0, vals.size - 1))
        i1 = int(np.clip(end_idx, 0, vals.size - 1))
        x0, x1 = float(vals[i0]), float(vals[i1])
        # ONE padded-zoom implementation (TraceView.zoom_to_span), shared with the manual
        # measurement table's return-to-measurement, so the two framings never diverge.
        self._trace_view.zoom_to_span(
            x0, x1, min_pad=(vals[1] - vals[0]) * 8 if vals.size > 1 else 0.0)

        # A single MARKER overlay highlights the dived-into event.
        self._clear_marker()
        marker = OverlayHint(
            OverlayKind.MARKER,
            starts=np.array([start_idx], dtype=np.int64),
            stops=np.array([end_idx], dtype=np.int64),
            color=PALETTE["selected"],
        )
        self._marker_id = self._trace_view.add_overlay(doc_id, channel, marker)

        # Hand the selection to the measure tool so "Snap to selected event" can jump
        # the cursors here. The owner pushes it in; the measure panel never reaches back.
        self._measure.set_selected_event(doc_id, channel, start_idx, end_idx)

    # -- filter preview (D4) ---------------------------------------------------------------------
    def _on_preview_toggled(self, on: bool) -> None:
        if on:
            self._update_filter_preview()
        else:
            self._trace_view.clear_filter_preview()
            # Unticking withdraws the request; an error line kept standing would
            # describe a preview nobody is asking for (and would then survive into
            # the next tick, where it may no longer be true).
            self._detection.set_preview_error("")

    def _on_preview_state_changed(self, reason: str) -> None:
        """The plot's managed preview curve appeared, or could not be drawn.

        THE TICKED BOX AND THE PLOT MUST NOT DISAGREE IN SILENCE. Every other way a
        preview fails to appear already reaches the user through this one error line —
        an unknown sample rate, a cutoff above Nyquist, a detrend window that achieved
        nothing — and the two that did not were the ones the panel could not see: any
        `TraceView.rebuild` (View ▸ Stacked/Overlay, or showing/hiding ANY channel) tore
        the curve off the plot, and ticking the box for a channel that is not layered
        drew nothing. Both left "show processed trace on the plot" ticked over a plot
        with no orange curve and an empty error line — indistinguishable from a
        processed trace that happens to lie on the raw one, on the only surface that
        shows what the detector will actually run on.

        The view now re-applies the curve itself and reports what it could not do; this
        renders that report. Guarded on the checkbox because the line belongs to a
        request the user is making: with the box unticked there is no request, and
        `_on_preview_toggled` has already cleared the line.
        """
        if not self._detection.filter_preview.isChecked():
            return
        self._detection.set_preview_error(reason)

    def _on_params_changed(self, params: dict[str, Any]) -> None:
        # WHICH DETECTOR the combo names, before anything about the preview. The combo has
        # no signal of its own (the DetectionPanel deliberately wires nothing and emits
        # only ``paramsChanged``), so a change of detector arrives here indistinguishable
        # from a change of threshold -- and is told apart by the remembered value. See
        # :meth:`_show_detector_choice` for why a switch has to move the TABLE.
        chosen = str(params.get("detector") or _MODULE_ID)
        if chosen != self._combo_detector:
            self._combo_detector = chosen
            self._show_detector_choice(chosen)
        # THE MEASURE TOOL LEARNS ABOUT THE FORM ON THE SAME SIGNAL THE PREVIEW DOES.
        # Unconditionally, and BEFORE the preview's early return -- the Measure basis is
        # about what the numbers are computed from, not about what is drawn, so a chain
        # the user ticked with "show processed trace" OFF still has to reach it.
        self._push_measure_conditioning()
        self._mark_baseline_workspace_runtime_change(params)
        self._sync_baseline_workspace(params)
        if self._sel is not None and (self._baseline.reference_mode() != "automatic"
                                     or self._baseline.reference_error()):
            self._regate()
            self._schedule_baseline_view_refresh()
        # A baseline shown from the form follows its polarity and, on auto, the level of its
        # direction vote, which Enter and the detector choice move. Read from the form as it
        # is now: a detector switch above may have filled it from a stored table.
        direction = self._direction_of(self._detection.params())
        old, self._form_direction = self._form_direction, direction
        if direction != old:
            self._schedule_baseline_view_refresh()
            # (a change of the polarity itself is flagged by the runtime signature above)
            if (direction[0] == old[0]
                    and self._baseline_workspace.output_mode() == _BASELINE_WORKSPACE_ZERO):
                self._baseline_workspace.mark_preview_stale(
                    "The sigma level that settles the polarity on Automatic changed — "
                    "refresh the comparison before relying on it.")
        # Recompute the preview if it is live and ANY stage is still on; clear when the
        # low-pass AND every pre-detection filter (notch / high-pass / detrend / savgol)
        # are off.
        if not self._detection.filter_preview.isChecked():
            return
        if params.get("filter_cutoff_hz") is None and not any_preprocess_enabled(params):
            self._trace_view.clear_filter_preview()
            self._detection.set_preview_error("")   # nothing left for it to be about
        else:
            self._update_filter_preview()

    def _push_measure_conditioning(self) -> None:
        """Tell the Measure tool which chain the Preprocess form is currently asking for.

        WHY THIS EXISTS. :class:`~nanoscope.gui.measure_panel.MeasurePanel` talks to
        Session and to its TraceView and to no sibling panel, so the form's parameters
        can only arrive from outside, through ``set_conditioning``. Until this call there
        was exactly one pusher — ``MainWindow._sync_processed_export``, which re-asks the
        form when a command menu opens or the Measure action re-syncs — so a filter
        ticked on the Signal tab reached the Measure panel only if the user happened
        to open a menu first. Before that it fell back to
        ``MeasurePanel._stored_detection_chain``, i.e. a STORED detection, and with none
        on this channel the *Processed signal* item stayed greyed and a measurement on it
        was refused with "no filter stage is enabled on the Signal tab" — while the
        orange processed curve computed from that very form was on the plot. The
        measurement itself was never wrong; the panel was simply never told.

        SAME SIGNAL AS THE PREVIEW CURVE. ``paramsChanged`` is the one thing the panel
        gets whenever any knob on the Preprocess/Detection form moves, and it is already
        what re-draws the preview (:meth:`_update_filter_preview`); the basis now learns
        on the same edit, so the two surfaces that describe the conditioned signal can no
        longer disagree about whether it exists.

        THE MERGED FORM, not ``DetectionPanel.params()`` alone. ``set_conditioning``
        compares what it is handed against what it holds and throws its conditioned-trace
        memo away when the two differ; pushing a bare detection form here and the merged
        :meth:`detection_params` from ``MainWindow`` would make those two pushes differ on
        the ``baseline_*`` keys and re-condition the whole recording (16-85 ms at 749 k
        samples) on every menu open. One shape from both doors, so an unchanged form stays
        the no-op that ``set_conditioning``'s docstring promises its callers.

        Also called from :meth:`_on_selection`, because a form can arrive already
        configured with no edit at all: QSettings restores the Preprocess stages from the
        last session, and the first ``paramsChanged`` after that may never come.
        """
        self._measure.set_conditioning(self.detection_params())

    @staticmethod
    def _conditioned_from_form(
        raw: np.ndarray, fs: float, params: dict[str, Any]
    ) -> np.ndarray:
        """``raw`` as candidate localization will see it, from the LIVE form.

        ``lowpass(preprocess_for_detection(raw))`` -- the same two steps, in the same
        order, with the user's own low-pass DESIGN rather than the kernel defaults.

        This is the orange preview's candidate-localization path. The baseline probe
        uses :func:`~nanoscope.analysis.conditioning.characterization_trace` instead,
        so high-pass can help find boundaries without high-pass itself erasing the DC
        baseline used for classical event-table amplitudes. Every other enabled stage
        still applies; Normalize can still recenter that branch. The provenance-driven `_active_signal` is the sibling
        of this for rows that have ALREADY been measured; this one is for a live form
        that has not run yet.

        Raises whatever the kernels raise (a cutoff above Nyquist, a detrend window
        longer than the trace); the preview turns that into a visible message.

        DELEGATES to :func:`~nanoscope.analysis.conditioning.conditioned_trace`, which is
        THE definition. This body used to be a bit-identical copy of it, which is two
        writers for one array: the Measure tool and the processed-trace export read the
        pure module while the preview read this method. The method stays because it is
        the panel's own door (a GUI class may not be imported by ``analysis/``); what it
        no longer is, is a second answer.
        """
        return conditioned_trace(raw, fs, params)

    def _update_filter_preview(self) -> None:
        """Draw the candidate-localization trace: the full pre-detection chain
        (notch / high-pass / baseline-drift / savgol, whichever are on) THEN low-passed
        (if on). preprocess_for_detection performs the chain exactly as detection does;
        the low-pass is applied here to mirror what detect_events does internally, so the
        single managed orange preview is the true localization signal — even when only
        one pre-detection stage is enabled. With high-pass on, quantitative baseline and
        amplitude measurements use the companion chain with that one stage omitted."""
        if self._sel is None:
            return
        params = self._detection.params()
        cutoff = params.get("filter_cutoff_hz")
        preprocess_on = any_preprocess_enabled(params)
        doc_id, channel = self._sel
        ch = self._session.calibrated(doc_id, channel)
        fs = ch.sample_rate_hz
        if cutoff is None and not preprocess_on:
            # No stage on -> nothing to preview; any standing objection is about a
            # request that no longer exists.
            self._trace_view.clear_filter_preview()
            self._detection.set_preview_error("")
            return
        if fs is None:
            # Same first blocker as the detection gate (a legacy TDMS stores no
            # rate): every stage is designed in Hz / seconds, so the processed
            # trace cannot be computed. Refuse OUT LOUD through the same error line
            # as a misconfigured stage — a ticked box that draws nothing and says
            # nothing is exactly the vanished-curve failure this label exists to
            # eliminate.
            self._trace_view.clear_filter_preview()
            self._detection.set_preview_error(
                "sample rate unknown — the filter stages are designed in Hz and "
                "seconds, so the processed trace cannot be computed for this "
                "recording (detection is disabled for the same reason).")
            return
        try:
            with collect_baseline_warnings() as kernel_warns:
                processed = self._conditioned_from_form(
                    np.asarray(ch.data), float(fs), params)
        except Exception as exc:  # noqa: BLE001
            # A bad cutoff (>= fs/2) or a detrend window longer than the trace is a user
            # error, not a crash: clear the preview, but SAY which stage objected —
            # a silently vanishing curve gave the user nothing to act on.
            self._trace_view.clear_filter_preview()
            self._detection.set_preview_error(str(exc))
            return
        # A stage can also RETURN without raising while its kernel warns it achieved
        # nothing: a detrend window equal to the trace length yields ONE block ("the
        # baseline is effectively constant and cannot track drift",
        # ConstantBaselineWarning) and hands back the input untouched. One millisecond
        # more window raises the honest "longer than the recording" ValueError above;
        # this is the same misconfiguration one spinbox step to the other side of that
        # cliff, so it gets the same treatment — clear the curve, put the kernel's own
        # words on the error line (whose fixed prefix says "unavailable", which a
        # cleared curve keeps true). Softer at-risk advisories do NOT clear a preview
        # that is genuinely different from the raw trace.
        degenerate = [w for w in kernel_warns if isinstance(w, ConstantBaselineWarning)]
        if degenerate:
            self._trace_view.clear_filter_preview()
            self._detection.set_preview_error(" ".join(str(w) for w in degenerate))
            return
        self._detection.set_preview_error("")
        self._trace_view.set_filter_preview(doc_id, channel, np.asarray(processed))

    # -- distribution fits (detached snapshots on the shared cancellable worker) ----------------
    def _on_fit_requested(self, opts: dict[str, Any]) -> None:
        if self._pending == "distribution_fits":
            self._controller.abort()
            self.forget_pending_job()
            return
        if self._sel is None:
            return
        doc_id, channel = self._sel
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            self._stats.set_fit_text("Run detection first — there are no events to fit.")
            return
        from ..core.analysis_workspace import fingerprint_frame
        from ..analysis.cancel import OperationCancelled, check_cancelled
        fp = self._session.calibration(doc_id, channel).fingerprint()
        provenance_stamp = json.dumps(res.payload.provenance, sort_keys=True, default=repr)
        stamp = (res, fingerprint_frame(res.payload.df), fp, provenance_stamp)
        snapshot = deepcopy(res)
        # The recovery map is the SCHMITT detector's efficiency. It weights a fit of a
        # Schmitt table and of nothing else, whatever the caller asked for: applied to
        # CUSUM (or ML, Manual, Reconciled) rows it biases tau and the fit text then
        # says "measured eta(t)" about a detector that was never measured.
        eff = (deepcopy(self._recovery.get((doc_id, channel)))
               if opts.get("use_efficiency") and res.module_id == _MODULE_ID else None)
        use_fl = bool(opts.get("use_filter_limited", False))
        dwell_k = int(opts.get("n_components_dwell", 1))
        depth_k = int(opts.get("n_components_depth", 1))

        def job():
            results, failed = {}, {}
            for name, fitter, extra in (
                ("dwell", fit_dwell, {"n_components": dwell_k, "efficiency": eff}),
                ("depth", fit_depth, {"n_components": depth_k}),
            ):
                check_cancelled()
                try:
                    results[name] = fitter(snapshot, doc_id=doc_id, channel=channel,
                        use_filter_limited=use_fl, calibration_fingerprint=fp,
                        detection_module_id=snapshot.module_id, **extra)
                except OperationCancelled:
                    raise
                except Exception as exc:
                    failed[name] = f"{name} fit failed: {exc}"
            check_cancelled()
            return {"results": results, "failed": failed}

        if self._controller.run_callable(job, label="distribution_fits"):
            self._pending, self._pending_sel = "distribution_fits", (doc_id, channel)
            self._fit_job = stamp
            self._stats.set_fit_busy(True)
            self._stats.set_fit_text("Fitting dwell and Gaussian depth distributions in the background…")

    def _finish_distribution_fits(self, obj, target) -> None:
        from ..core.analysis_workspace import fingerprint_frame
        stamp, self._fit_job = self._fit_job, None
        self._stats.set_fit_busy(False)
        if stamp is None or target is None:
            self._stats.set_fit_text("Fitting discarded: its source recording is no longer open.")
            return
        source, rows, calibration, provenance_stamp = stamp
        current = self._session.results.get(*target, source.module_id)
        same = (current is source and isinstance(current.payload, EventSet)
                and fingerprint_frame(current.payload.df) == rows
                and json.dumps(current.payload.provenance, sort_keys=True, default=repr) == provenance_stamp
                and self._session.calibration(*target).fingerprint() == calibration)
        if not same:
            self._stats.set_fit_text("Fitting discarded: the source events or calibration changed during the run. Run Fit again.")
            return
        failed = dict(obj.get("failed", {}))
        # Replace the pair only after a completed, noncancelled, still-current run.
        for name in ("dwell", "depth"):
            result = obj.get("results", {}).get(name)
            if result is None:
                self._session.results.drop(*target, f"fit.{name}")
            else:
                self._session.add_result(result)
        if self._sel == target:
            self._refresh_fit_text(failed)

    # -- staleness -------------------------------------------------------------------------------
    def _check_staleness(self, res: AnalysisResult) -> None:
        """Re-judge the shown result and announce it (``stalenessChanged``) -- every path,
        the badge-set ones and the clear one alike, because a surface that only hears
        "went stale" keeps its marks after the banner is gone."""
        self._judge_staleness(res)
        if not self._stale.isHidden():
            self._stale.refresh_inputs()
        self.stalenessChanged.emit()
        self._schedule_chain_judge()     # after the existing logic; never raises
        # The threshold lines are judged at the same moment, by the same judge: a table the
        # amber line calls stale has thresholds that are not this trace's either.
        self._apply_threshold_lines()

    def _judge_staleness(self, res: AnalysisResult) -> None:
        """Mark the shown result stale when either stamp no longer matches. Never fix it.

        The calibration stamp is checked first and, when it has moved, it is the one
        that gets the button: a gain change moved the thresholds the detector ran
        with, so the events themselves are questionable and only a re-detection
        answers it. A re-measure on top of a stale calibration would produce
        confidently-wrong depths against the right open-pore reference.

        The baseline stamp is the migration case. It is stale when it is ABSENT
        (this table predates the stamp -- and absence is exactly the signal: those
        are the rows the 10 ms block median measured) or when it differs from the
        estimator now configured in the Preprocess tab.

        The verdict is :meth:`_staleness`'s, the judge the Plots window asks too; this puts
        it on the line and on the table's badges.
        """
        stale = None if self._sel is None else self._staleness(res)
        if stale is None:
            self._stale.setVisible(False)
            self._table.set_stale_columns(())
            return
        self._stale.show_message(stale.text, kind=stale.kind, action_label=stale.action_label,
                                 summary=stale.summary)
        self._sync_stale_action(res)
        self._table.set_stale_columns(stale.columns)

    def _staleness(self, res: AnalysisResult, *, on_screen: bool = True) -> _Staleness | None:
        """What the amber line says about ``res``, or ``None`` when it says nothing.

        THE ONE JUDGE of a stored table. :meth:`_judge_staleness` puts it on screen and the
        Plots window asks it of every table it draws (:meth:`table_staleness`), so a column
        the event table badges and a column the plot marks are one answer, not two copies of
        the rules that drift (the window used to check the calibration alone, and its own
        docstring said so).

        ``on_screen=False`` judges a table that is NOT the one on screen: its rate and its
        calibration, each asked of the table's own recording and channel, and its reconciled
        sources. The open-pore estimator and the open-pore reference are left out: they are
        judged against the Baseline form, and the form on screen belongs to the table on
        screen, so another table would be called stale against settings that are not its own.
        """
        policy_reason = self._detrend_policy_staleness(res)
        if policy_reason:
            return _Staleness(
                text=policy_reason,
                kind=_STALE_PROCESSING_POLICY,
                action_label=("Rebuild" if res.module_id == MANUAL_MODULE_ID else
                              "Refresh sources first" if res.module_id == CONSENSUS_MODULE_ID
                              else "Re-run"),
                summary=None, columns=_badged_columns(times=True, amplitudes=True))
        if res.module_id == MANUAL_MODULE_ID and isinstance(res.payload, EventSet):
            return self._judge_manual_staleness(res, on_screen=on_screen)
        reconciled = res.module_id == CONSENSUS_MODULE_ID
        # The rate stamp first: it is the one that moves the TIME columns, and a
        # re-detection is the only repair for a table whose filters, dwell limits and
        # seconds all ran at a rate the document no longer has. When the calibration
        # moved as well, the amplitude columns keep their badges too — a rate badge
        # must not read as a certificate for depths measured under the old gain.
        rate_reason = self._sample_rate_staleness(res)
        if rate_reason is not None:
            calibration_moved = self._calibration_moved(res)
            if calibration_moved:
                rate_reason += (" The calibration changed since this detection ran as well, "
                                "so its amplitude columns are stale too; one re-run repairs "
                                "both.")
            return _Staleness(
                text=rate_reason + (" Refresh the source detector results, then reconcile "
                                    "again." if reconciled else ""),
                kind=_STALE_SAMPLE_RATE,
                action_label="Refresh sources first" if reconciled else "Re-run",
                summary=("Times and depths stale — rate and calibration changed"
                         if calibration_moved else None),
                columns=_badged_columns(times=True, amplitudes=calibration_moved))
        if self._calibration_moved(res):
            reference_changed = (on_screen and not reconciled
                                 and self._reference_redetection_needed(res))
            # The amplitude columns are stale either way, and badging them is about
            # the NUMBERS, not about which stamp moved.
            #
            # `REMEASURED_COLUMNS`, not §4.2.5's six: ``baseline_pA`` moves too (0.36x
            # on the owner's apo file) and it is the column the other six are computed
            # FROM. Leaving it unbadged beside a badged ``depth_pA`` puts the wrong
            # open-pore reference on screen with no mark on it, and invites reading it
            # as the trustworthy number that explains the badge next to it.
            return _Staleness(
                text=(STALE_CALIBRATION_TEXT
                      + (" Refresh the source detector results, then reconcile again."
                         if reconciled else
                         " The user reference also changed; run detection with the live "
                         "settings." if reference_changed else "")),
                kind=_STALE_CALIBRATION,
                action_label=("Refresh sources first" if reconciled else "Run detection"
                              if reference_changed else "Re-run"),
                summary=("Calibration and open-pore reference changed"
                         if reference_changed else None),
                columns=REMEASURED_COLUMNS)
        source_reason = self._reconciliation_source_staleness(res)
        if source_reason is not None:
            # The preserved snapshot's frozen measurements have not changed. This is a
            # lineage warning, not a claim that its amplitude columns are numerically bad.
            return _Staleness(text=source_reason, kind=_STALE_RECONCILIATION_SOURCE,
                              action_label="Review sources first", summary=None, columns=())
        if not on_screen:
            return None
        reason = self._baseline_staleness(res)
        reference_changed = not reconciled and self._reference_redetection_needed(res)
        if reference_changed:
            reason = ("The user open-pore reference changed. The existing event table is unchanged. "
                      "Preview the reference, then run detection to recompute noise, polarity "
                      "and candidates. Review any existing curation before replacing it.")
        if reason is None:
            return None
        if reference_changed:
            verdict = "Open-pore reference changed"
        elif reconciled:
            verdict = "Estimator changed — refresh the sources"
        elif not res.baseline_fingerprint:
            # The migration case: no stamp at all, so nothing "changed" — the table
            # simply predates the estimator now in use.
            verdict = "Depths stale — predates the current estimator"
        else:
            verdict = None
        return _Staleness(
            text=reason + (" Refresh the source detector results, then reconcile again."
                           if reconciled else ""),
            kind=_STALE_BASELINE,
            action_label=("Refresh sources first"
                          if reconciled else "Run detection"
                          if reference_changed else "Re-measure depths"),
            summary=verdict,
            columns=REMEASURED_COLUMNS)

    def table_staleness(self, doc_id: str, channel: int,
                        module_id: str) -> tuple[tuple[str, ...], str]:
        """The columns of a stored table that the event table badges ⚠, and the amber line's
        sentence for them -- ``((), "")`` when it badges none.

        The Plots window's staleness provider (``PlotsWindow.set_staleness_provider``, which
        MainWindow sets): that window draws the tables of every open recording, and its marks
        are :meth:`_staleness`'s verdict, the line's own. The rate and the calibration are
        judged for every table, on its own recording; the open-pore estimator only for the
        table on screen, whose form it is judged against. A verdict that badges nothing (a
        reconciled snapshot whose sources moved) gives no columns."""
        if not self._session.has_document(doc_id):
            return (), ""
        res = self._session.results.get(doc_id, int(channel), str(module_id))
        if res is None or not isinstance(res.payload, EventSet):
            return (), ""
        stale = self._staleness(res, on_screen=res is self._stored_detection())
        return ((), "") if stale is None else (stale.columns, stale.text)

    def estimator_staleness(self, res: AnalysisResult) -> str:
        """Why ``res``'s open-pore estimator is out of date, whatever its calibration says, or
        ``""``: the baseline policy for any table, the estimator set on the form only for the
        table on screen, whose form it is.

        The amber line names one cause, the calibration before the estimator, so an export that
        writes its own sentence about the calibration asks for this one as well."""
        reason = self._detrend_policy_staleness(res)
        if reason is None and res is self._stored_detection():
            reason = self._baseline_staleness(res)
            if reason is not None and res.module_id == MANUAL_MODULE_ID:
                reason = self._MANUAL_ESTIMATOR_STALE
        return reason or ""

    def _stale_inputs_text(self, res: AnalysisResult | None = None) -> str:
        """The amber line's Details list: every input the table on screen was made with, each
        judged on its own (:func:`~nanoscope.analysis.lineage.judge_inputs`), as made → now,
        with the action that repairs it. ``""`` when there is no table to list.

        The live side is the one the line itself judges: the recording's rate, the channel's
        calibration, the Detection form's chain and thresholds (the chain notice's form), and
        the estimator a fresh run would stamp here, from :meth:`_live_baseline_stamp` -- the
        one place that stamp is computed, dormant windows under an unchanged reference
        included. Where :meth:`_baseline_staleness` calls the estimator current (that rule,
        an imported study table's fixed baseline), the list says the same, so the line and
        the list under it cannot disagree.

        The actions are the line's own buttons, by kind of table: a Manual table is rebuilt,
        a reconciled one is refreshed from its sources, and a changed open-pore reference
        means a fresh detection. A rate the recording no longer knows is declared first: a
        bare Re-run has no clock to run on.
        """
        if res is None:
            res = self._stored_detection()
        if (res is None or self._sel is None or not isinstance(res.payload, EventSet)
                or not self._session.has_document(res.doc_id)):
            return ""
        rate = self._session.document(res.doc_id).meta.sample_rate_hz
        resolved = self._live_baseline_judged(res)
        if resolved is None:
            estimator = None
        elif self._baseline_staleness(res) is None:
            estimator = res.baseline_fingerprint or None
        else:
            cfg, _token, _form, fs, _n = resolved
            estimator = self._live_baseline_stamp(res, cfg, fs)
        form = self._detection.params()
        verdicts = judge_inputs(made_with(res), LiveInputs(
            rate_hz=rate,
            calibration=tuple(
                self._session.calibration(res.doc_id, int(res.channel)).fingerprint()),
            baseline_fingerprint=estimator, chain=form, thresholds=form), fs=rate)

        manual = res.module_id == MANUAL_MODULE_ID
        reconciled = res.module_id == CONSENSUS_MODULE_ID
        reference_changed = not (manual or reconciled) and self._reference_redetection_needed(res)
        if manual:
            rerun = remeasure = "Rebuild"
        elif reconciled:
            rerun = remeasure = "Refresh sources first"
        else:
            rerun, remeasure = "Re-run", "Re-measure depths"
        # Re-measure refuses a table on another clock (stale_rate): its re-run repairs both.
        rate_moved = any(v.name == "rate" and v.state == "changed" for v in verdicts)
        actions = {
            "rate": rerun if rate else (
                "Declare the rate (Inspector ▸ Recording ▸ Sample rate / time unit…), then "
                + rerun),
            "calibration": "Run detection" if reference_changed else rerun,
            "baseline": ("Run detection" if reference_changed else
                         rerun if rate_moved else remeasure),
        }
        # The chain and the thresholds follow the Revert controls' own verdict: when Revert
        # cannot put the form back (lineage says "re-run"), every Revert is greyed (S10-STAGE2).
        for v in verdicts:
            if v.name in ("chain", "thresholds"):
                actions[v.name] = ("Revert, or re-run to apply" if v.action == "revert"
                                   else f"{rerun} to apply")
        lines = ["Inputs, as made → now:"]
        policy_reason = self._detrend_policy_staleness(res)
        if policy_reason:
            lines.append(f"• Baseline endpoint policy: {policy_reason}")
        for v in verdicts:
            title = _INPUT_TITLES[v.name]
            if v.action:
                was, now = v.was, v.now
                if v.name == "baseline" and resolved is not None:
                    # The stamps are digests; say which estimators they are, as the line's
                    # sentence does -- the live one resolved at this rate, as the stored one
                    # was, so a decimation reads as what a run here would use -- and keep
                    # the digests only where the words agree.
                    was = describe_stored_baseline(res.payload.provenance)
                    now = resolved[0].resolve(resolved[3]).describe()
                    if was == now:
                        was, now = f"{was} ({v.was})", f"{now} ({v.now})"
                lines.append(f"• {title}: {was} → {now} — {actions[v.name]}")
            elif v.state == "same":
                lines.append(f"• {title}: {v.was} — unchanged"
                             if v.name in ("rate", "calibration") else f"• {title}: unchanged")
            else:
                lines.append(f"• {v.sentence}")
        return "\n".join(lines)

    def _sample_rate_staleness(self, res: AnalysisResult) -> str | None:
        """The THIRD stamp, read where the detectors already wrote it: the ``fs`` in the
        EventSet's provenance (``detect.py`` / ``detect_cusum.py`` / ``reconcile.py``)
        against the document's live rate. A result with no such stamp (an older table, a
        payload that is not an EventSet) says nothing, and so nothing is said.

        The rule and the sentence are :func:`~nanoscope.analysis.events.stale_rate_reason`'s,
        and this is also THE QUESTION THE EDITING DOORS ASK (:meth:`_stale_edit_refusal`):
        what the amber line says is stale is what hand-add, the merges and the re-measure
        entry points refuse to write into, so no door can edit where the line is up or
        refuse where it offers no Re-run (S8-DATA1).

        Asked of the table's OWN recording, as :meth:`_calibration_moved` is, so the Plots
        window can ask it of a table that is not on screen; for the table on screen that is
        the selected recording, as it always was."""
        if not isinstance(res.payload, EventSet) or not self._session.has_document(res.doc_id):
            return None
        return stale_rate_reason(
            res.payload.provenance, self._session.document(res.doc_id).meta.sample_rate_hz)

    def _calibration_moved(self, res: AnalysisResult) -> bool:
        """Whether ``res`` was measured under another calibration than its channel has now: the
        test behind every "Depths stale — the calibration changed" line, asked of the table's
        OWN recording and channel, so the statistics export can ask it of a table not on screen."""
        live = self._session.calibration(res.doc_id, int(res.channel)).fingerprint()
        return tuple(res.calibration_fingerprint) != tuple(live)

    def _stale_edit_refusal(self, res: AnalysisResult, outcome: str,
                            *, calibration: bool = True) -> str | None:
        """What an in-place door says INSTEAD of writing into ``res``: ``outcome`` ("Nothing
        was added.") and then the amber line's own sentence -- or ``None`` when the table is on
        its recording's live clock and calibration and the door goes ahead exactly as it
        always did.

        A door that writes ``t_start_s`` / ``dwell_s`` reads the LIVE rate; a table stamped at
        another one would hold two clocks, with the line above it still saying every time in it
        is on the old one. Detections keep the rate they were measured at and are never silently
        re-scaled (USER_GUIDE section 2), so the way forward is the line's Re-run. The same
        holds for gain and offset: a row measured after they changed would be on another
        calibration than the rows beside it, and the table has one unit for them all. Every
        door calls this BEFORE it reads or writes anything, so a refusal leaves no
        half-applied state and no undo step.

        ``calibration=False`` is for the doors that write no row of the table: Re-measure and
        *Fit sub-state levels* judge the calibration themselves and say so in the short
        "Re-run first" sentence, and the estimator comparison writes nothing."""
        reason = self._sample_rate_staleness(res) or self._detrend_policy_staleness(res)
        if (reason is None and calibration and isinstance(res.payload, EventSet)
                and self._session.has_document(res.doc_id)):
            reason = stale_calibration_reason(
                res.calibration_fingerprint,
                self._session.calibration(res.doc_id, int(res.channel)).fingerprint(),
                manual=res.module_id == MANUAL_MODULE_ID)
        return None if reason is None else f"{outcome} {reason}"

    def level_fit_refusal(self, res: AnalysisResult) -> str | None:
        """Why *Fit sub-state levels* cannot run on ``res``, or ``None``. The fit reads the live
        trace against the noise and depths recorded in the table, so it is judged as Add event
        and Re-measure judge: a Manual table by its own stamps, a detector table by the clock,
        the detrend policy and the calibration."""
        outcome = "No levels were fitted."
        if res.module_id == MANUAL_MODULE_ID:
            stale = self._manual_stale_reason(res)
            return None if stale is None else f"{outcome} {stale}"
        refusal = self._stale_edit_refusal(res, outcome, calibration=False)
        if refusal is None and self._calibration_moved(res):
            return (f"{outcome} Re-run first — the calibration changed since this table was "
                    "detected.")
        return refusal

    def level_fit_first_step(self, res: AnalysisResult | None) -> str:
        """What has to happen before *Fit sub-state levels* will run on ``res``, worded to go
        before "then fit the levels", or ``""`` when it runs on the table as it stands. Every
        sentence that sends the user to that command names this first."""
        if (res is None or not isinstance(res.payload, EventSet)
                or not self._session.has_document(res.doc_id)
                or self.level_fit_refusal(res) is None):
            return ""
        return ("rebuild the Manual table" if res.module_id == MANUAL_MODULE_ID
                else "run the detection again")

    @staticmethod
    def _detrend_policy_staleness(res: AnalysisResult) -> str | None:
        """A saved event table cannot silently acquire a newer baseline kernel."""
        if not isinstance(res.payload, EventSet):
            return None
        from ..analysis.baseline import BaselineConfig, BaselinePolicyChangedError
        try:
            BaselineConfig.reproducible_from(res.payload.provenance)
        except BaselinePolicyChangedError as exc:
            message = str(exc)
            repair = ("Rebuild the Manual table with current settings" if res.module_id == MANUAL_MODULE_ID
                      else "Refresh source detector results and reconcile again" if res.module_id == CONSENSUS_MODULE_ID
                      else "Re-run detection with current settings")
            return message.replace("Re-run detection with current settings", repair).replace(
                "re-run detection with current settings", repair)
        except (TypeError, ValueError):
            # Invalid supplied-reference drafts have their own validation and
            # deliberate reference-selection workflow; they are not policy changes.
            return None
        return None

    @staticmethod
    def _reconciliation_input_fingerprints(res: AnalysisResult) -> dict[str, str]:
        """Recorded source-module digests for a reconciled snapshot, if available."""
        if res.module_id != CONSENSUS_MODULE_ID or not isinstance(res.payload, EventSet):
            return {}
        provenance = res.payload.provenance or {}
        reconciliation = provenance.get("reconciliation")
        if not isinstance(reconciliation, Mapping):
            return {}
        raw = reconciliation.get("input_result_fingerprints")
        if not isinstance(raw, Mapping):
            return {}
        return {
            str(module_id): str(digest)
            for module_id, digest in raw.items()
            if str(module_id) and digest is not None
        }

    def _reconciliation_source_staleness(self, res: AnalysisResult) -> str | None:
        """Explain whether a preserved Reconciled snapshot predates its source tables."""
        recorded = self._reconciliation_input_fingerprints(res)
        if not recorded:
            return None  # legacy snapshot: no source digest means no comparison to make
        missing: list[str] = []
        changed: list[str] = []
        for module_id, expected in sorted(recorded.items()):
            source = self._session.results.get(res.doc_id, res.channel, module_id)
            if source is None:
                missing.append(detector_name(module_id))
                continue
            try:
                actual = reconciliation_source_fingerprint(source)
            except (TypeError, ValueError):
                changed.append(detector_name(module_id))
                continue
            if actual != expected:
                changed.append(detector_name(module_id))
        if not missing and not changed:
            return None
        details = []
        if changed:
            details.append("changed: " + ", ".join(changed))
        if missing:
            details.append("missing: " + ", ".join(missing))
        return (
            "This Reconciled table is a preserved snapshot that predates changes to its "
            f"source results ({'; '.join(details)}). Review or restore those source "
            "tables, then reconcile again. This snapshot remains unchanged and available "
            "for review and export."
        )

    def _baseline_staleness(self, res: AnalysisResult) -> str | None:
        """Why this result's open-pore estimator is stale, or ``None`` when it is not.

        Spells the reason out rather than saying "stale", because the size of the
        change is the whole point: on the owner's -600 mV apo file the same events
        measured by the two estimators differ by more than an order of magnitude,
        and on a clean recording they differ by nothing. He cannot tell those apart
        from the stored row, which is why the message names the old estimator and
        points at the report that measures the difference on THIS recording.
        """
        if self._sel is None:
            return None
        policy_reason = self._detrend_policy_staleness(res)
        if policy_reason:
            return policy_reason
        # Imported study candidates deliberately use a fixed, reproducible native
        # reference on their prepared trace. The main detector form is not that
        # source's configuration. Explicit native remeasurement replaces this
        # fingerprint and returns to the ordinary live-settings comparison.
        if res.module_id == "detect.study" and isinstance(res.payload, EventSet):
            from ..analysis.baseline import BaselineConfig
            prov = res.payload.provenance or {}
            fixed = prov.get("study_fixed_baseline_fingerprint")
            if fixed and fixed == res.baseline_fingerprint == prov.get("baseline_fingerprint"):
                cfg = BaselineConfig.reproducible_from(prov)
                if cfg is not None and cfg.method == "constant":
                    return None
        resolved = self._live_baseline_judged(res)
        if resolved is None:
            return None
        cfg, token, live, fs, n = resolved
        want = self._live_baseline_stamp(res, cfg, fs)
        have = res.baseline_fingerprint
        if have == want:
            return None
        prov = res.payload.provenance if isinstance(res.payload, EventSet) else None
        old = describe_stored_baseline(prov)
        if token == FALLBACK_CLAMPED:
            now = (f"{cfg.describe()} — the Signal tab's {live.describe()}, CLAMPED to "
                   f"this recording's {n * 1000 / fs:g} ms length, which is what a fresh run "
                   f"here would use")
        elif token is not None:
            now = (f"{cfg.describe()} — the Signal tab's {live.describe()} cannot run "
                   f"on this recording's {n:,} samples, so a fresh run here measures a "
                   f"global median")
        else:
            now = live.describe()
        if not have:
            return (
                f"These events were measured with {old} — this table predates the "
                "open-pore estimator now in use. Depth, frac_depth, ECD, mean/max "
                "deviation and SNR can change by more than 10x on recordings whose "
                "events are long compared with half that window. Nothing has been "
                "re-measured: use Events ▸ Compare baseline estimators… to see the "
                "size of the change on this recording first.")
        return (
            f"The open-pore estimator changed since this detection ran: these events "
            f"were measured with {old}, and {now} is configured now. "
            "Depth, frac_depth, ECD, mean/max deviation and SNR are stale.")

    @staticmethod
    def _live_baseline_stamp(res: AnalysisResult, cfg: Any, fs: float) -> str:
        """The estimator stamp ``res``'s rows are judged against: what a fresh run here would
        stamp them with, ``cfg`` being the live config a run would resolve
        (:meth:`_live_baseline_for_run`). THE one place the live side of the comparison is
        computed.

        UNDER A USER-PROVIDED OPEN-PORE REFERENCE THE ESTIMATOR'S WINDOWS ARE DORMANT —
        "retained, not applied" (``BaselineConfig``) — yet the fingerprint still hashes
        them, and must: a stored reference table records the windows it carried, and without
        them every such table would read stale. So when the table was measured under the
        SAME reference the form holds now, the live side takes the table's own dormant
        fields and only the reference and the rate are judged. Measured before this: Back to
        default under a constant reference moved only those windows, and the table read "The
        open-pore estimator changed since this detection ran", naming the one reference as
        both the old estimator and the new, over a Re-measure that changed no number. A
        CHANGED reference is not this rule's: it needs a fresh detection
        (``reference_change_requires_detection``), and is judged there."""
        from ..analysis.baseline import BaselineConfig

        if cfg.open_pore_reference is not None and isinstance(res.payload, EventSet):
            try:
                old = BaselineConfig.reproducible_from(res.payload.provenance)
                if old is not None and old.open_pore_reference == cfg.open_pore_reference:
                    cfg = cfg.replace(**{f: getattr(old, f) for f in BaselineConfig._FIELDS})
            except (TypeError, ValueError):
                pass          # an unrebuildable recipe is judged as it stands, never as same
        return cfg.fingerprint(fs)

    def _live_baseline_for_run(self):
        """The estimator a fresh run WOULD use on the selected recording, or ``None``:
        ``(resolved config, clamp token or None, the form's config, fs, n_samples)``.

        The form's config is passed through `baseline.adapt_to_length` -- the SAME clamp
        `characterisation_baseline` applies before it fingerprints and stamps a run --
        so the staleness judge compares like with like. Comparing the FORM's fingerprint
        raised a permanent, false banner on every short cut: a 0.08 s segment of the
        owner's -600 mV file detected at the default 0.5 / 0.1 s is stamped with the
        clamped 80 / 16 ms fingerprint (sha256:31991df77507), the form's 500 / 100 ms
        never matches it, "The open-pore estimator changed since this detection ran"
        stood over a CLAMPED line saying the opposite, nine columns were badged on the
        table, the gallery and the inspector, and the offered Re-measure re-measured to
        the identical fingerprint and left the banner up for good (X4). Stale means
        "differs from what a fresh run would use on THIS recording", and a fresh run
        clamps.
        """
        live = self._live_baseline_config()
        if live is None:
            return None
        rate = self._active_rate_and_length()
        if rate is None:
            return None
        fs, n = rate
        cfg, token = adapt_to_length(live, n, fs)
        return cfg, token, live, fs, n

    def _live_baseline_judged(self, res: AnalysisResult):
        """:meth:`_live_baseline_for_run`, resolved at the rate ``res`` was DETECTED at when
        that is not the recording's rate now. The estimator's decimation is counted in samples
        and derived from the rate, so a rate declared since moved the stamp with no estimator
        setting touched: Details listed the estimator as changed and offered a Re-measure that
        the table refuses until it is re-run (S10-LIN1). The rate verdict carries that change;
        this one judges the settings the user sets."""
        resolved = self._live_baseline_for_run()
        if resolved is None or not isinstance(res.payload, EventSet):
            return resolved
        cfg, token, live, fs, n = resolved
        stamped = stale_rate_hz(res.payload.provenance, fs)
        if stamped is None:
            return resolved
        cfg, token = adapt_to_length(live, n, stamped)
        return cfg, token, live, stamped, n

    def _live_baseline_config(self):
        """The estimator the Preprocess tab is currently set to, or ``None``.

        Read through the panel's own resolver so the comparison is against the
        config a fresh run WOULD use, not against a second reading of the form."""
        try:
            from ..analysis.baseline import baseline_config_from_params
            return baseline_config_from_params(self._baseline.params())[0]
        except Exception:  # noqa: BLE001 — a half-typed form must not raise a banner
            return None

    def _active_rate_and_length(self) -> tuple[float, int] | None:
        """The selected channel's ``(sample rate, sample count)``, or ``None``. The
        fingerprint depends on both: ``decim`` is derived from ``base_s * fs``, and the
        windows themselves are clamped to the count (`adapt_to_length`), so a comparison
        made without them would call every result stale on a rate-less recording and
        every clamped one stale for ever. Read off the same calibrated channel a run
        measures on, so the count is the one the estimator will see."""
        if self._sel is None:
            return None
        doc_id, channel = self._sel
        if not self._session.has_document(doc_id):
            return None
        try:
            ch = self._session.calibrated(doc_id, channel)
            fs = ch.sample_rate_hz
            n = int(np.asarray(ch.data).size)
        except Exception:  # noqa: BLE001
            return None
        return (float(fs), n) if fs else None

    def _on_sample_rate_changed(self, doc_id: str) -> None:
        """The recording's time base was re-declared (``Session.set_sample_rate_declaration``).

        The target is unchanged, so this is NOT a re-selection (which would re-seed the
        form over whatever the user has dialled in); it is the same-target refresh
        ``set_selection`` performs, plus the one thing that path leaves alone because
        nothing used to move it: the live rate, pushed to the Detection form (its
        Nyquist-bounded spins and rise-time readout) and the Baseline panel (its derived
        decimation and the recording's duration; same target, so no reset). Then the
        stored result is re-judged — its rows carry seconds computed at the old rate.
        """
        if self._sel is None or self._sel[0] != doc_id:
            return
        channel = self._sel[1]
        fs = self._session.document(doc_id).meta.sample_rate_hz
        # A clamp to the new Nyquist is the app's write, not the user's edit.
        with self._writing_form():
            self._detection.set_recording(fs)
            self._say_clamp()      # final here: nothing re-seeds the form after a re-declaration
            rate_and_length = self._active_rate_and_length()
            duration = (rate_and_length[1] / rate_and_length[0]) if rate_and_length else None
            self._baseline.set_recording(fs, (doc_id, channel), duration_s=duration)
        runnable, reason = self._regate()
        self._baseline.set_gate(runnable, reason)
        res = self._stored_detection()
        if res is not None:
            self._check_staleness(res)
        # The live "processed trace" preview and the baseline comparison were computed at
        # the old rate (a 40 Hz low-pass designed at 100 Hz is a 40 kHz one at 100 kHz, and
        # the re-attached curve would sit on the new axis saying nothing): recompute the
        # one and mark the other stale, exactly as a calibration edit does below.
        if self._detection.filter_preview.isChecked():
            self._update_filter_preview()
        self._trace_view.clear_baseline_views()
        self._schedule_baseline_view_refresh()
        self._baseline_workspace.mark_preview_stale(
            "Sample rate changed — refresh the baseline comparison before relying on it.")
        self._sync_baseline_workspace()

    def _on_calibration_changed(self, doc_id: str, channel: int) -> None:
        if self._sel is None or self._sel[0] != doc_id:
            return
        # A "Treat this channel as" override is a calibration edit (it lives on the
        # ChannelCalibration), and it moves what this recording's selection RESOLVES to
        # and whether the target passes the gate (S7-CAL1). Follow the session: if the
        # override made another channel the recording's current channel, repoint there
        # exactly as MainWindow's own push would; if the target stands, re-gate it in
        # place so the Detect button and the Detect menu (`can_run`) keep one answer.
        target = self._resolve_analysis_channel(doc_id, self._sel[1])
        if target != self._sel[1]:
            self.set_selection(doc_id, target)
            return
        if channel != self._sel[1]:
            return   # another channel of this recording; nothing here is about it
        self._regate(reassert=False)
        res = self._stored_detection()
        if res is not None:
            self._check_staleness(res)
            # The Fits box words a calibration-withheld fit by the LIVE calibration ("re-run
            # detection" or "press Fit"), so it is redrawn with the line it sits under, or
            # it contradicted that line both ways after an Apply or its Undo (S10-LIN2).
            self._refresh_fit_text()
            # ...and fitted sub-state levels leave the trace with the gain they were measured
            # on (and come back with it).
            if self._session.results.get(doc_id, channel, "fit.levels") is not None:
                self._redraw_spans_from_df()
        # THE EVENTS HEADERS AND THE CAPTION NAME THE TABLE'S OWN NUMBERS
        # (`result_units`). `target_units` is a label and does not touch the array
        # ("Only gain/offset alter the ARRAY; target_units is a label" —
        # core/calibration.fingerprint), so declaring the channel nA on an unchanged
        # gain says at once what the numbers on screen have been in all along. After a
        # gain or offset edit they keep the unit they were measured in, never the new
        # one, and an Undo or Redo of a label takes that back on both surfaces. With no
        # table yet they name the channel's unit, as they did when it was selected.
        units = result_units(self._session, res) if res is not None else self._selection_units()
        self._table.set_units(units)
        self._stats.set_units(units)
        # The live "processed trace" preview is computed from session.calibrated(),
        # which this edit just changed. Recompute it through the SAME path the tick
        # uses (_update_filter_preview reads the fresh calibrated data and redraws,
        # or clears with the error line naming the failing stage) — otherwise the
        # orange curve keeps OLD-calibration values on a pane whose raw curves and
        # axis label are already in the new one: two curves disagreeing by the whole
        # edit, and after a pA -> nA change y-autorange spans both, squashing the
        # real trace to a hairline. The measure panel re-measures on this same
        # signal for the same reason; the preview is the other surface derived from
        # the calibrated signal.
        if self._detection.filter_preview.isChecked():
            self._update_filter_preview()
        # Both automatic and supplied references are drawn against the calibrated
        # current. Clear the old-unit rail immediately and calculate its replacement
        # off-thread; keeping it would subtract the old gain from the new signal.
        self._apply_baseline_views()
        self._baseline_workspace.mark_preview_stale(
            "Calibration changed — refresh the baseline comparison before relying on it.")
        self._sync_baseline_workspace()

    def _on_baseline_params_changed(self, _params: dict[str, Any]) -> None:
        """The user edited (or applied a proposal to) the open-pore estimator.

        Re-judge the shown detection immediately, for the same reason the
        calibration edit does: a stamp that only gets compared when a result is
        first displayed leaves the user looking at depths measured by an estimator
        he has just replaced, with nothing on screen saying so.
        """
        if self._sel is not None:
            self._regate()
        if self._baseline.reference_mode() != "automatic":
            self._baseline.set_health(None)
        self._schedule_baseline_view_refresh()
        res = self._stored_detection()
        if res is not None:
            self._check_staleness(res)
        self._remember_baseline_mark()
        self._sync_preprocess_reference_summary()
        self._baseline_workspace.mark_preview_stale(
            "Open-pore baseline settings changed — refresh the comparison before relying on it.")

    def _clear_baseline_notice(self) -> None:
        """Drop the baseline panel's REFUSED notice when the panel is repointed.

        Third readout of the same family, one panel along. ``BaselinePanel._post`` writes
        the notice — "REFUSED — 2 of the checks in Baseline health CONDEMN the windows
        proposed above (…)" — and NOTHING ever writes its absence: ``set_gate(ok=True)``
        hides the label without emptying it, and ``set_gate(ok=False)`` (the empty panel's
        own "Select a CURRENT channel…") touches neither its text nor its visibility. So a
        refusal survived every repoint that could not hide it: measured, a first Apply
        click refused on a gating recording left that banner VISIBLE, verbatim, after
        selecting a voltage-only recording where no baseline can be measured at all, and
        after closing every document, naming a proposal that no longer exists and checks
        that never condemned anything on screen.

        The notice is about ONE proposal on ONE recording, and a target change drops the
        proposal (`BaselinePanel.set_recording`) — so by the time the new target is stated
        there is nothing the sentence could be about. Called on the two paths that repoint
        this panel, immediately BEFORE the new gate is stated, so the new recording's own
        blocker (if it has one) is posted over silence rather than over the last one's.

        Like :meth:`_show_polarity_evidence`, this writes only the ABSENCE: ``_post``
        stays the single writer of the message itself, so the two files cannot drift over
        the wording. It would sit better in ``baseline_panel.py`` as part of
        ``set_recording``, beside the proposal it already drops; that file is not this
        change's to edit.
        """
        self._baseline.gate_label.setText("")
        self._baseline.gate_label.setVisible(False)

    def _remember_baseline_mark(self) -> None:
        """Follow the standing "ACCEPTED OVER … FAILED HEALTH CHECKS" mark for THIS target.

        ``paramsChanged`` is the one signal the panel gets whenever the mark can begin:
        `BaselinePanel` emits it from ``apply_proposal``, which is the only method that
        raises the mark. So this is the seam where an acceptance is observable, and it is
        the only writer of :attr:`_baseline_marks`.

        WHAT IS RECORDED IS A PAIR OF WINDOWS, NOT AN EVENT. The entry is keyed by the
        values in the form at the moment of the acceptance, so nothing here has to guess
        when the mark "ends": a hand edit, a Reset or a clean re-proposal simply move the
        form off those values and :meth:`_restore_baseline_mark` finds nothing to restore.
        That is the panel's own rule ("for as long as the form holds these numbers") read
        literally, and it is why an edit that is later DISCARDED — the round trip re-seeds
        the stored detection's params over it — correctly brings the mark back with them.

        A mark is remembered only when the offer behind it is still identifiable (the live
        proposal is the one this panel put on offer for this target), so what is replayed
        later is a real refusal the user really overrode, never a reconstruction.
        """
        sel = self._sel
        if sel is None or not self._baseline.accepted_condemned():
            return
        offer = self._baseline_offer
        if offer is None or offer[0] != sel or offer[1] is not self._baseline.proposal():
            # The mark stands but this panel cannot name the offer behind it (the replay
            # in `_restore_baseline_mark` is re-raising it, or a driver called
            # ``apply_proposal`` directly). Record nothing rather than a guess.
            return
        params = self._baseline.params()
        self._baseline_marks[
            (sel[0], sel[1], float(params["baseline_rough_s"]),
             float(params["baseline_base_s"]))] = (offer[1], offer[2])

    def _restore_baseline_mark(self) -> None:
        """Raise the mark again when the windows it was about come back. THE OTHER HALF.

        `BaselinePanel`'s own comment says the mark stands "for as long as the form holds
        these numbers, because the screen that has to say 'these windows were condemned'
        is the screen the user reads the resulting depth on". Two of its clears are
        written for the LEAVING direction — ``set_recording`` on a target change and
        ``set_params`` on a seed — and neither has a return direction, so the ordinary
        gesture of clicking to another recording and back put the condemned windows back
        in the form (out of the stored detection's own params) under the panel's most
        reassuring sentence, with ``accepted_condemned()`` empty and the amber styling
        gone. The health block below still listed the failing checks, so the two surfaces
        disagreed about one fact.

        THE MARK IS NOT RE-TYPED HERE, IT IS RE-EARNED. This does not compose the sentence
        or reach into the other panel's state: it puts the SAME proposal and the SAME
        proposal-scope health back on offer and confirms it with ``override=True`` — the
        call the user's second click made — so `BaselinePanel` stays the single writer of
        the mark, of its wording and of its styling, and the two files cannot drift. The
        offer is withdrawn immediately afterwards (``set_proposal(None)``), which also
        disarms the override, so no later condemned proposal can be accepted in one click.

        Called from :meth:`_show_result` because that is where the windows come back: the
        re-seed reaches the form only when there IS a stored detection to seed from, and
        the mark must not outlive the numbers. Guarded so it can only ever restore, never
        invent — the mark must be down, the windows must be exactly the remembered pair,
        and a live proposal on offer is never destroyed to make room for a replay.
        """
        sel = self._sel
        if sel is None:
            return
        if self._baseline.accepted_condemned():
            return          # still standing (same-target redraw): nothing to restore
        if self._baseline.proposal() is not None or self._baseline.is_busy():
            # A live offer is on screen, or a probe is in flight and about to put one
            # there. Neither is ours to replace — `set_proposal` would drop the offer and
            # take the spinner off a button that is still measuring.
            return
        params = self._baseline.params()
        # THE WHOLE QUESTION, asked in one lookup: were exactly THESE windows, on THIS
        # recording, accepted over a refusal? Anything else the form might be holding —
        # a hand edit, a Reset, a clean re-proposal — simply misses.
        key = (sel[0], sel[1], float(params["baseline_rough_s"]),
               float(params["baseline_base_s"]))
        entry = self._baseline_marks.get(key)
        if entry is None:
            return
        proposal, health = entry
        # The replay confirms through the form's own door, which a hand confirmation uses
        # too: under the writing guard it is the app's write, not an edit to keep.
        with self._writing_form():
            self._baseline.set_proposal(proposal)
            self._baseline.set_health(health, measured_for="proposal")
            self._baseline.apply_proposal(override=True)
            self._baseline.set_proposal(None)
        if not self._baseline.accepted_condemned():
            # The replay did not re-raise it (a proposal whose health no longer condemns
            # it cannot be "accepted over" anything). Forget it rather than leave a memory
            # that promises a mark the panel does not show.
            self._baseline_marks.pop(key, None)

    # -- teardown --------------------------------------------------------------------------------
    def _on_document_closed(self, doc_id: str) -> None:
        # Drop the closed recording's surrogate-study state. A file's doc_id is its path, so a
        # kept entry would re-attach to the SAME file on its next open — presenting a stale
        # eta(t) / FDR as a fresh measurement of a possibly re-calibrated recording.
        # ...and the standing baseline mark with them, for the same reason: it names the
        # windows of ONE load, and a kept entry would re-raise "ACCEPTED OVER 2 FAILED
        # HEALTH CHECKS" over a re-opened file whose user has been refused nothing.
        # ...and the drafts of its tables: they name this load, which no table will show
        # again, and a project saved later must not carry them.
        for store in (self._recovery, self._fdr, self._baseline_marks, self._chosen_table,
                      self._form_drafts, self._draft_defaulted):
            for key in [k for k in store if k[0] == doc_id]:
                del store[key]
        # ...and the Suggest settings window that is about it: a suggestion for a recording
        # that is gone has nothing to be taken on. A measurement still running for it lands
        # on nothing (`_finish_suggest` finds no launch).
        if self._suggest_doc == doc_id:
            self._close_suggest_dialog()
        if self._suggest_job is not None and self._suggest_job.target[0] == doc_id:
            self._suggest_job = None
        # ...and the hand-made-event machinery keyed on this load: the table choice (above), the
        # Manual contracts built on its signal, the open-pore taus, the float32 raw copy.
        for cache in (self._manual_contracts,):
            for key in [k for k in cache if isinstance(k, tuple) and k and k[0] == doc_id]:
                del cache[key]
        for key in [k for k in self._tau_cache if k[0] == doc_id]:
            del self._tau_cache[key]
        if self._raw_cache is not None and self._raw_cache[0][0] == doc_id:
            self._raw_cache = None
        # The OFFER too: a proposal is measured on one recording, and this one is gone.
        if self._baseline_offer is not None and self._baseline_offer[0][0] == doc_id:
            self._baseline_offer = None
        if self._sel is not None and self._sel[0] == doc_id:
            self._show_empty()
        else:
            self._sync_surrogate_readouts()

    def _clear_overlays(self) -> None:
        for oid in self._overlay_ids:
            self._trace_view.remove_overlay(oid)
        self._overlay_ids = []

    def _clear_marker(self) -> None:
        if self._marker_id is not None:
            self._trace_view.remove_overlay(self._marker_id)
            self._marker_id = None

    # -- the ML confidence pane (View > ML confidence track) ------------------------------------
    def set_confidence_track_shown(self, on: bool) -> None:
        """Ask for (or withdraw) the confidence pane under the trace for ML tables.

        Called by MainWindow's View action. Turning it on with no ML table on screen draws
        nothing, and says so on the status bar: an option that does nothing silently reads
        as an option that is broken."""
        self._confidence_shown = bool(on)
        res = self._stored_detection()
        drawn = self._sync_confidence_track(res)
        if self._confidence_shown and not drawn:
            if self._trace_view.confidence_requested():
                # An ML table IS on screen, but its channel is not a pane of the trace (the
                # layer is hidden). The request stands and the pane appears with the channel.
                self.statusMessage.emit(
                    "ML confidence track: the ML table's channel is hidden in the trace. "
                    "Show the channel to draw it.")
            else:
                self.statusMessage.emit(
                    "ML confidence track: no ML table on screen. It is drawn under the trace "
                    "while an ML detection's table is shown.")

    def confidence_track_shown(self) -> bool:
        """Whether the user has asked for the confidence pane (drawn or not)."""
        return self._confidence_shown

    def _sync_confidence_track(self, res: AnalysisResult | None) -> bool:
        """THE ONE WRITER of the confidence-pane request, from the table on screen.

        Called from both halves of a repoint (:meth:`_show_result` and its negative twin
        :meth:`_clear_results`, and :meth:`_show_empty`), so the pane can only ever describe
        the table the Results dock is showing: an ML table's pane never survives a switch to
        the Schmitt table or to another recording. An ML table with no kept probability (one
        restored from a project, or detected before it was kept) gets the pane with
        :data:`NOT_KEPT_NOTE` instead of a curve. Display only -- nothing here touches the
        table. Returns whether the pane is ON SCREEN now: an ML table whose channel is hidden
        gets a standing request (drawn when the channel comes back) and returns False, so
        the View action can say why nothing appeared."""
        if (not self._confidence_shown or res is None or res.module_id != _ML_MODULE_ID
                or not isinstance(res.payload, EventSet)):
            if self._trace_view.confidence_requested():
                self._trace_view.clear_confidence_track()
            return False
        track = getattr(res, "confidence", None)
        if isinstance(track, ConfidenceTrack):
            return self._trace_view.set_confidence_track(res.doc_id, res.channel, track)
        return self._trace_view.set_confidence_track(res.doc_id, res.channel, None,
                                                     note=NOT_KEPT_NOTE)

    def _clear_results(self) -> None:
        """THE NEGATIVE TWIN OF :meth:`_show_result` — the other half of one repoint.

        Every readout on this panel describes ONE (doc_id, channel). Pointing the panel
        at a target that has nothing to show is not "leave the screen as it was": it is
        the moment the previous recording's answers silently become claims about this
        one. That is why :meth:`_sync_surrogate_readouts` exists for the FDR pair, why
        ``BaselinePanel.set_recording`` drops a proposal, and why the preview error line
        is emptied on a selection change. The rule belongs to the PAIR, not to either
        half of it:

            **whatever `_show_result` writes from a result, this writes from its
            absence.** A readout with only a positive writer states the last recording
            that had one, under this recording's title.

        Two were missing it, both found by the same sweep at two different boundaries,
        and both are now single-writer methods called from both halves:

        * the Fits box — :meth:`_refresh_fit_text` wrote only when the new target HAD a
          fit, so one recording's dwell/depth summary stood beside another's event table.
        * the Detection tab's measured-polarity line — see
          :meth:`_show_polarity_evidence`; pushed only when provenance carried a dict,
          never reset, so it survived onto a recording whose events go the opposite way
          and onto an empty window with no document open at all.

        The rest already held the rule and are listed so the next reader can check the
        pair at a glance: the event table (``set_events``), the stale-column badges, the
        clock the table's t-columns are labelled on, the Summary block (``clear_summary``
        also drops the warnings and the filter-limited count), the staleness banner, the
        detector score, and the three detection-present gates. Overlays and the marker
        belong to the previous target's PANE and are dropped by ``set_selection`` /
        ``_show_empty`` before this runs.

        THREE MORE LIVE ON THE BASELINE PANEL and are handled at the repoint itself
        rather than here, because they are not written from a RESULT: the open-pore
        windows and their source line, the standing ACCEPTED-OVER-FAILED-HEALTH-CHECKS
        mark (:meth:`_restore_baseline_mark` — the one readout that must come BACK, not
        merely be cleared, because it describes numbers the re-seed puts back), and the
        REFUSED notice (:meth:`_clear_baseline_notice`). All three used to survive a
        repoint, and all three survived onto an EMPTY panel — ``set_recording(None)``
        means "do not judge", so with the last document closed they still described it.
        """
        self._table.set_units(self._selection_units() if self._sel is not None else None)
        self._table.set_events(_empty_events())
        self._sync_results_presence(False)
        self._table.set_stale_columns(())
        # WHICH CLOCK the (now empty) table's t-columns are labelled on. `_show_result`
        # pushes this on every result for exactly this reason: the offset is a property
        # of the recording pointed at (10.25 / 61.30 / 0 s on the owner's three files),
        # so a header note left on the previous recording's t0 is a wrong label, and one
        # left standing over an empty table is the label the NEXT run's rows land under.
        self._table.set_clock_offset(
            self._trace_view.clock_offset_for(*self._sel)
            if self._sel is not None and self._session.has_document(self._sel[0])
            else None)
        self._stats.clear_summary()
        # ...and the row labels' UNITS with them. They belong to the channel, not to the
        # cleared numbers: left standing they would caption the NEXT run's depths — or
        # an empty panel — in the units of the recording the user just repointed away
        # from, which is the same wrong-label failure the clock offset above is cleared
        # for. With no selection this reads "" and the labels say "units unknown".
        self._stats.set_units(self._selection_units())
        self._refresh_fit_text()
        self._show_polarity_evidence(None)
        self._follow_table_direction()
        # The baseline health block, when what is on screen is the verdict on a
        # DETECTION: with no detection shown it describes a table that is not there.
        # A 'proposal'-scope block is left alone — it belongs to the proposal on offer
        # above it, which this method knows nothing about. (A target CHANGE also clears
        # it through `BaselinePanel.set_recording`; the twin must not depend on another
        # panel's housekeeping for the same-target paths that reach here.)
        if self._baseline.health_scope() == "detection":
            self._baseline.set_health(None, measured_for="detection")
        self._baseline.set_run_windows(None)
        self._stale.setVisible(False)
        self._score.clear()
        self._measure.set_detection_present(False)
        self._merge.set_detection_present(False)
        self._stats.set_detection_present(False)
        self._sync_confidence_track(None)
        self._sync_result_selector()
        self._schedule_chain_judge()
        # ...and the threshold lines, whose absence is said rather than left standing.
        self._apply_threshold_lines()
        # ...and the study readouts: with no table shown the form's detector decides.
        self._sync_surrogate_readouts()

    def _show_empty(self) -> None:
        # The form leaves before the two resets below move it (a closed recording's form
        # keeps no draft: `_leave_form`), and arrives as no form at all.
        old = self._form_shown
        self._leave_form(old, None)
        self._baseline_view_timer.stop()
        self._baseline_conditioned_cache = None
        self._clear_overlays()
        self._clear_marker()
        self._clear_threshold_lines()   # `_clear_results` below says why there are none
        self._selected_id = None
        self._trace_view.clear_filter_preview()
        self._sync_confidence_track(None)
        # The preview error line belongs to the recording it named; with none
        # selected there is nothing it could be about (same rule as set_selection).
        self._detection.set_preview_error("")
        # ...and so does the REQUEST. `set_selection` already drops the tick when the
        # target changes; this is the same gesture with nothing to move to (the last
        # recording was closed), and a box left ticked over a plot showing "Open a
        # recording" is a control claiming a state it no longer has.
        if self._detection.filter_preview.isChecked():
            self._detection.filter_preview.setChecked(False)
        self._measure.clear()
        self._sel = None
        self.abort_background_previews()
        self._refresh_background_sources()
        self._sync_surrogate_readouts()   # no target -> no FDR, no efficiency
        self._title.setText("No channel selected")
        self._detection.set_runnable(False, "Select a CURRENT channel to run detection.")
        with self._writing_form():
            self._detection.set_recording(None)
            # Same message as the detector's, because it is the same first blocker: a
            # proposal and a health block both belong to a recording, and with none
            # selected there is nothing they could be about.
            #
            # `_NOTHING_SELECTED` rather than the ``None`` this used to pass: ``None``
            # means "do not judge" to `BaselinePanel.set_recording`, so it dropped the
            # proposal and the health block but left the WINDOWS, the source line and the
            # standing ACCEPTED-OVER mark exactly as the closed recording had them — the
            # panel went on saying "These values: measured on this recording, and
            # confirmed — ACCEPTED OVER 2 FAILED HEALTH CHECKS … see Baseline health
            # below" under the title "No channel selected", pointing at a health block this
            # method had just emptied. Naming the empty selection as a target is the same
            # repoint every other readout here gets.
            self._clear_baseline_notice()
            self._baseline.set_recording(None, _NOTHING_SELECTED)
            self._baseline.set_gate(False, "Select a CURRENT channel to measure its baseline.")
        self._sync_baseline_workspace()
        self._clear_results()
        self._form_shown = None
        self._form_dirty = False
        self._form_seed = None
        self._arrive_form(old)


    # -- the signal chain: judge, protocols, Copy as Python -----------------------------------
    def _init_conditioning(self) -> None:
        """State and wiring for the chain-versus-detection judge (kept out of _build_ui)."""
        self._chain_status = ChainStatus.none()
        self._chain_judge_timer = QtCore.QTimer(self)
        self._chain_judge_timer.setSingleShot(True)
        self._chain_judge_timer.setInterval(0)
        self._chain_judge_timer.timeout.connect(self._judge_chain_now)
        # Connected AFTER _on_params_changed, so the judge runs after its logic (whichever
        # of its returns it takes); _check_staleness schedules it at its own end.
        self._detection.paramsChanged.connect(self._schedule_chain_judge)
        self._detection.openSignalConditioningRequested.connect(
            self.openSignalConditioningRequested)
        self._detection.openPreprocessRequested.connect(self.openPreprocessRequested)
        self._detection.filter_preview.toggled.connect(lambda *_: self._sync_baseline_workspace())
        self._detection.protocolNotice.connect(self.statusMessage)
        self._table.noticeActionRequested.connect(self._on_chain_notice_action)

    def _schedule_chain_judge(self, *_a) -> None:
        """Coalesce: ~40 paramsChanged per set_params become ONE judgement."""
        self._chain_judge_timer.start()

    def _judge_chain_now(self) -> None:
        """Re-judge the form against the shown detection. Never raises."""
        try:
            status = self._compute_chain_status()
        except Exception:  # noqa: BLE001 - a verdict must never break a slot
            status = ChainStatus.unknown()
        self._apply_chain_status(status)

    def _judged_run(self) -> tuple[str, dict[str, Any] | None, float | None] | None:
        """What the chain judge compares the form with: the module of the detection on
        screen, the params it ran with (None for a table this chain did not make, ``{}``
        when nothing was recorded) and the recording's rate. None when nothing is shown.

        One reader for the judge and for a stage's Revert, so the Signal Conditioning
        window never offers a stage Revert that the notice beside it denies."""
        res = self._stored_detection()
        if res is None or not isinstance(res.payload, EventSet):
            return None
        module_id = str(res.module_id)
        run = (schmitt_params_from_result(res)
               if module_id in (_MODULE_ID, _CUSUM_MODULE_ID) else None)
        fs = None
        if self._sel is not None and self._session.has_document(self._sel[0]):
            fs = self._session.document(self._sel[0]).meta.sample_rate_hz
        return module_id, run, fs

    def _compute_chain_status(self) -> ChainStatus:
        judged = self._judged_run()
        if judged is None:
            return ChainStatus.none()
        module_id, run, fs = judged
        return judge_chain(self._detection.params(), run, module_id=module_id,
                           detector_label=detector_name(module_id), fs=fs)

    def _apply_chain_status(self, status: ChainStatus) -> None:
        previous = self._chain_status
        self._chain_status = status
        differs = status.kind == "differs"
        self._detection.set_chain_status(status.sentence, differs)
        # Detect reads "Detect ●" on this same verdict, pushed with the chip below, so the
        # button and the chip move together on every route that re-judges.
        self._detection.set_run_pending(differs)
        if self._suggest_dialog is not None:    # its "press Detect" sentence follows the button
            self._suggest_dialog.set_detected(status.kind == "match")
        # "Settings" once a threshold differs: the difference is no longer the chain's alone,
        # and Revert puts the thresholds back too (design 7.2).
        notice = "⚠ Settings changed" if status.thresholds_differ else "⚠ Chain changed"
        self._table.set_notice(notice if differs else "", status.sentence if differs else "")
        self._table.set_notice_revert(settings=status.thresholds_differ,
                                      enabled=bool(status.revert_params))
        # Every field, not the sentence alone: the sentence names three differences, so a
        # fourth could change under it, and the window's stage marks follow every one.
        if previous != status:
            self.conditioningStateChanged.emit()

    def chain_status(self) -> ChainStatus:
        """The last verdict: how the form's chain relates to the detection on screen."""
        return self._chain_status

    def refresh_chain_status(self) -> ChainStatus:
        """Judge now (instead of on the next event-loop pass) and return the verdict."""
        self._chain_judge_timer.stop()
        self._judge_chain_now()
        return self._chain_status

    def revert_chain_to_shown_detection(self) -> bool:
        """Put back on the form what differs from the run of the detection on screen, as
        one named step: the stages that differ and, for a Schmitt/CUSUM run, the thresholds
        it recorded. Nothing else is written. This used to rewrite all 37 chain keys and
        fill the ones the run never recorded with defaults (defect 7).

        False, with nothing written, when nothing differs. When the run did not record a
        setting that differs, Revert cannot put the form back (``revert_params`` is None),
        so the judge's sentence, which says so and offers a run, goes to the status line:
        the chip menu and the window disable their Revert then, but a click that does
        nothing must still say why.
        """
        status = self.refresh_chain_status()
        if status.kind != "differs":
            return False
        if not status.revert_params:
            self.statusMessage.emit(status.sentence)
            return False
        what = "settings" if status.thresholds_differ else "chain"
        self._detection.set_params(status.revert_params)
        self.refresh_chain_status()
        self.formStepNamed.emit(f"Revert {what} to {status.detector_label}'s run")
        self.statusMessage.emit(
            f"Form reverted to the {what} the {status.detector_label} detection on screen "
            f"ran with.")
        return True

    # -- one stage at a time: Revert and Reset (design §6) ----------------------------------
    def _stage_inputs(self) -> tuple[dict[str, Any], dict[str, Any], float | None, str] | None:
        """``(form, run, fs, detector label)`` for a stage's Revert, or None when there is
        no recorded run to put a stage back to: no detection shown, a table this chain did
        not make, or a run that recorded nothing (the judge's "unknown")."""
        # As in the judge: a legacy provenance that will not project must never break a
        # slot, nor the window push that asks this with every verdict.
        try:
            judged = self._judged_run()
        except Exception:  # noqa: BLE001
            return None
        if judged is None or not judged[1]:
            return None
        module_id, run, fs = judged
        return self._detection.params(), run, fs, detector_name(module_id)

    def stages_that_differ(self) -> frozenset[str]:
        """The stages whose settings differ from the run of the detection on screen: the
        rows the Signal Conditioning window marks. Empty when nothing is compared."""
        inputs = self._stage_inputs()
        if inputs is None:
            return frozenset()
        form, run, fs, _label = inputs
        return stages_that_differ(form, run, fs=fs)

    def _stage_revert(self, key: str) -> tuple[dict[str, Any] | None, str]:
        """``(what stage key's Revert writes, the status line that says so)``, or
        ``(None, why it may not)``: there is no recorded run to put the stage back to, the
        stage does not differ, or it differs on a setting the run never recorded, which a
        Revert would leave differing (``revert_params`` None). ``key`` is a stage key."""
        title = STAGE_TITLES[key]
        inputs = self._stage_inputs()
        if inputs is None:
            return None, (f"Nothing to revert the {title} stage to: no Schmitt/CUSUM "
                          f"detection on screen recorded the chain it ran with.")
        form, run, fs, label = inputs
        if key not in stages_that_differ(form, run, fs=fs):
            return None, (f"The {title} stage already holds the settings the {label} "
                          f"detection on screen ran with.")
        params = revert_params(form, run, stages=key, fs=fs)
        if params is None:
            why = revert_withheld(form, run, stages=key, fs=fs)
            if why and why != UNRECORDED:
                return None, (f"Revert cannot restore {why}, so the {title} stage cannot be "
                              f"put back. Run detection to apply it.")
            return None, (f"The {title} stage differs on a setting the {label} run did not "
                          f"record, so Revert cannot put it back. Run detection to apply it.")
        return params, (f"{title} stage reverted to the settings the {label} detection on "
                        f"screen ran with.")

    def can_revert_stage(self, key: str) -> bool:
        """Whether stage ``key`` differs from the run AND its Revert can put it back."""
        return key in STAGE_KEYS and self._stage_revert(key)[0] is not None

    def revert_stage(self, key: str) -> bool:
        """Put the run's settings back on stage ``key`` alone, as one named step. The other
        stages and the thresholds stay as they are. False, with the reason on the status
        line, when it cannot (see :meth:`can_revert_stage`)."""
        if key not in STAGE_KEYS:
            return False
        params, sentence = self._stage_revert(key)
        if params is not None:
            self._detection.set_params(params)
            self.refresh_chain_status()
            self.formStepNamed.emit(f"Revert {STAGE_TITLES[key]} stage")
        self.statusMessage.emit(sentence)
        return params is not None

    def reset_stage(self, key: str) -> bool:
        """Put stage ``key``'s default settings (``CHAIN_DEFAULTS``) on the form, as one
        named step. Its on/off stays as it is: a running stage keeps running, and the
        low-pass, whose on/off is its cutoff, keeps its cutoff. False, with nothing
        written, when the stage already holds its defaults."""
        title = STAGE_TITLES.get(key)
        if title is None:
            return False
        defaults = reset_stage_params(key)
        form = self._detection.params()
        # Judged on what the boxes can hold: a default at or above this recording's Nyquist
        # (the 100 Hz high-pass under 200 Hz) reads as the box's ceiling once set, so
        # comparing with the default itself reset again on every press.
        held = {k: min(float(v), getattr(self._detection, k).maximum())
                for k, v in defaults.items()
                if k in ("filter_cutoff_hz", "hp_cutoff_hz", "notch_freq_hz") and v is not None}
        if recipes_equal(form, {**form, **defaults, **held}):
            self.statusMessage.emit(f"The {title} stage already holds its default settings.")
            return False
        self._detection.set_params(defaults)
        self.refresh_chain_status()
        self.formStepNamed.emit(f"Reset {title} stage")
        switch = STAGE_ENABLE_KEY[key]
        kept = ("its cutoff is unchanged" if switch is None
                else f"it is still {'on' if form.get(switch) else 'off'}")
        self.statusMessage.emit(f"{title} stage reset to its default settings; {kept}.")
        return True

    def _on_chain_notice_action(self, key: str) -> None:
        if key == "revert":
            self.revert_chain_to_shown_detection()
        elif key == "run":
            self.trigger_detection_from_menu()
        elif key == "open":
            self.openSignalConditioningRequested.emit("")

    def visible_sample_range(self) -> tuple[int, int] | None:
        """The main trace's visible ``[i0, i1)`` of the selected channel, or None."""
        if self._sel is None or not self._session.has_document(self._sel[0]):
            return None
        doc_id, channel = self._sel
        n = int(self._session.document(doc_id).meta.n_samples)
        return self._visible_sample_range(doc_id, channel, n)

    def conditioning_source_key(self) -> tuple[str, int, int] | None:
        """``(doc_id, channel, n_samples)`` of the selected channel, or None."""
        if self._sel is None or not self._session.has_document(self._sel[0]):
            return None
        doc_id, channel = self._sel
        return (doc_id, int(channel), int(self._session.document(doc_id).meta.n_samples))

    def conditioning_source(self) -> ConditioningSource | None:
        """The selected channel's calibrated samples for the Signal Conditioning previews.

        The array is the Session's own (never written in place), so a worker may read it
        while the GUI moves on; the offset is the one the main trace draws it through."""
        if self._sel is None or not self._session.has_document(self._sel[0]):
            return None
        doc_id, channel = self._sel
        try:
            ch = self._session.calibrated(doc_id, channel)
        except (TypeError, IndexError, KeyError):
            return None
        cal = self._session.calibration(doc_id, channel)
        return ConditioningSource(
            doc_id=doc_id, channel=int(channel), label=self.conditioning_source_label(),
            data=np.asarray(ch.data), fs=ch.sample_rate_hz, units=str(ch.units or ""),
            x_offset_s=self._trace_view.clock_offset_for(doc_id, channel),
            cal_gain=float(cal.gain), cal_offset=float(cal.offset))

    def conditioning_source_label(self) -> str:
        """``'<recording> · <channel>'`` for the Signal Conditioning title, or ""."""
        if self._sel is None or not self._session.has_document(self._sel[0]):
            return ""
        doc_id, channel = self._sel
        doc = self._session.document(doc_id)
        try:
            ch_name = doc.meta.channels[channel].name or f"channel {channel}"
        except (IndexError, AttributeError):
            ch_name = f"channel {channel}"
        return f"{doc.display_name} · {ch_name}"

    def export_protocols(self, parent: QtWidgets.QWidget | None = None) -> bool:
        """Write the user's protocols to a JSON exchange file the user chooses."""
        library, unreadable = self._detection.protocol_library_report()
        skipped = (f" Skipped {len(unreadable)} stored protocol(s) that could not be read: "
                   + ", ".join(f"“{n}”" for n in unreadable) + "." if unreadable else "")
        if not library:
            self.statusMessage.emit(
                "No protocols of your own to export yet — save the chain with “Save as…” "
                "first (the three built-in protocols ship with every NanoScope)." + skipped)
            return False

        def with_suffix(p: Path) -> Path:
            return p if p.suffix.lower() == ".json" else p.with_name(p.name + ".json")

        # The overwrite prompt must judge the file that is really written.
        path = ask_export_path(parent or self, title="Export conditioning protocols",
                               suggestion="conditioning-protocols.json",
                               filters="NanoScope conditioning protocols (*.json)",
                               outputs=lambda p: [with_suffix(Path(p))])
        if path is None:
            return False
        target = with_suffix(Path(path))
        from .. import __version__
        try:
            write_protocols_file(target, library, app_version=str(__version__))
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(parent or self, "Export conditioning protocols",
                                          f"Could not write {target.name}: {exc}")
            return False
        n = len(library)
        self.statusMessage.emit(
            f"Exported {n} protocol{'s' if n != 1 else ''} to {target.name}." + skipped)
        return True

    def import_protocols(self, parent: QtWidgets.QWidget | None = None) -> bool:
        """Add the protocols of a JSON exchange file to the user's library (never overwrites)."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent or self, "Import conditioning protocols", "",
            "NanoScope conditioning protocols (*.json);;All files (*)")
        if not path:
            return False
        try:
            imported, refused = read_protocols_file(
                path, max_notch_lines=DetectionPanel.NOTCH_MAX_LINES)
        except ValueError as exc:
            self.statusMessage.emit(f"Import refused: {exc}")
            QtWidgets.QMessageBox.warning(parent or self, "Import conditioning protocols",
                                          str(exc))
            return False
        report = self._detection.merge_protocols(imported, refused=refused)
        self.statusMessage.emit(report.sentence())
        if refused:
            QtWidgets.QMessageBox.warning(
                parent or self, "Import conditioning protocols",
                report.sentence())
        return bool(report.added or report.renamed)

    def copy_chain_as_python(self, window: tuple[int, int] | None = None) -> str:
        """Put a script that rebuilds the processed trace on the clipboard; return it."""
        from PySide6 import QtGui

        from .. import __version__
        from ..core.segment import SegmentDocument

        if self._sel is None or not self._session.has_document(self._sel[0]):
            self.statusMessage.emit("Select a recording first: the script rebuilds the "
                                    "processed trace of the selected channel.")
            return ""
        doc_id, channel = self._sel
        doc = self._session.document(doc_id)
        meta = doc.meta
        cal = self._session.calibration(doc_id, channel)
        info = meta.channels[channel]
        path: str | None = str(meta.path)
        loaded = meta.loaded_range
        source = doc                    # the recording the script opens
        segment = None
        path_note = ""
        if isinstance(doc, SegmentDocument):
            origin = doc.origin
            parent_doc = next((d for d in self._session.documents()
                               if persistent_key(d) == origin.parent_key
                               and not isinstance(d, SegmentDocument)), None)
            if parent_doc is None:
                path, loaded = None, None
                path_note = (f"the parent recording of segment “{origin.name}”; then cut "
                             f"[{origin.i0}, {origin.i1}) before conditioning")
            else:
                path, loaded = str(parent_doc.meta.path), parent_doc.meta.loaded_range
            segment = (int(origin.i0), int(origin.i1))
            source = parent_doc
        offset = self._trace_view.clock_offset_for(doc_id, channel)
        params = self._detection.params()
        # A rate declared in File info is not in the file: the script computes with it, and
        # can only check that the file still reads as it did.
        fs_declared = meta.rate_provenance is Provenance.USER
        file_fs = (self._session.time_base_as_read(source.doc_id).sample_rate_hz
                   if fs_declared and source is not None else None)
        script = python_script(
            params, path=path, channel_index=int(channel),
            channel_name=str(info.name or ""), units=str(cal.target_units or info.raw_units or ""),
            fs=meta.sample_rate_hz, cal_gain=float(cal.gain), cal_offset=float(cal.offset),
            loaded_range=(None if loaded is None else (int(loaded.start), int(loaded.stop))),
            segment=segment, t0_s=float(offset if offset is not None else meta.t0_s),
            window=window, app_version=str(__version__), polarity=params.get("polarity"),
            path_note=path_note, fs_declared=fs_declared, file_fs=file_fs,
            rebased_origin_s=clock.rebased_origin_s(offset))
        QtGui.QGuiApplication.clipboard().setText(script)
        n = script.count("\n")
        self.statusMessage.emit(
            f"Copied a {n}-line Python script that rebuilds this processed trace to the "
            f"clipboard.")
        return script


def _empty_events() -> EventSet:
    from ..analysis.events import empty_df
    return EventSet(empty_df(), {"analyzed_duration_s": 1.0})
