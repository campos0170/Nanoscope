"""Suggest detector settings for a false-event rate the user names, on the recording's own noise.

The question it answers: "I can live with N false events per minute -- what are the most
sensitive Schmitt or CUSUM settings for THIS recording?" It detects nothing in the user's data
and changes no setting; it proposes, shows what the proposal costs and what it buys, and leaves
the decision to the caller (`gui.suggest_settings_dialog`).

WHAT IT MEASURES, on the recording it is handed (the conditioned trace, every enabled
Preprocess stage applied, the low-pass left to the detector as in a Detect run):

* **False events per minute** of each candidate setting, counted IN THE DIRECTION OPPOSITE TO
  THE EVENTS on the recording itself. Events run one way and noise does not care which, so what
  a setting finds on the far side of the baseline is its noise firings -- on the real spectrum,
  the real baseline and the same noise level (events and all) the real run would use. This
  replaces the event-free trace `truth.null_control` builds; see `_Study.false_events`. Every
  row the detector returns is a false event, including the ones a Detect run would then mark
  not accepted (a firing longer than Max dwell is still a firing): counting them can only make
  a suggestion stricter, never looser. The exception is a detection within 2 ms of a deep event
  (one the strictest setting finds): a Butterworth low-pass or the Savitzky-Golay smoother
  leaves a lobe of the opposite sign there, which is the event's own reflection and not noise.
  (A Savitzky-Golay baseline detrend leaves lobes as long as its window, which 2 ms does not
  reach; the guard halves what they add and no more. See `_Study.false_events`.)
* **Planted events found**: rectangular events of known depth and dwell, added to this
  recording's own noise with its real events removed, in the events' own direction, through the
  same detector at the settings now in the form and at the suggested ones. A planted event is
  FOUND when a row a Detect run would ACCEPT overlaps it (``accepted`` true): with Max dwell
  set, the dwells beyond it come back flagged and de-accepted, and read as not found.

THE NOISE IT COUNTS ON is the recording and nothing else: about 8 minutes of it at most, in
equal pieces of at most a minute spread over its length (whole pieces are taken, so the count
can run up to one piece over the minutes wanted), and ``FalseRate.noise_minutes`` is always
minutes of the recording, the ones counted on: the pieces less what is left out beside their deep
events (above). Where fewer than 4 / target minutes are counted (the recording is shorter, the
tool takes no more, or time was left out beside deep events) a note says so and why, with the
95 % bound that goes with what was counted; no noise is added to lengthen it. (An earlier
version pooled surrogates of the noise with the recording. `truth.aaft_surrogate` returns a
permutation of its input, so a copy has the recording's own samples and fires where they do: it
shrank the stated bound without adding evidence, and was taken out.)

WHAT IT DOES NOT MEASURE. Real events in the opposite direction count as false events here, so
a recording with events both ways gets a stricter suggestion than it needs (never a looser one).
Noise that is not symmetric (spikes of one sign) is under-counted. Planted events go through
the form's low-pass, when there is one, like everything else, but not through the amplifier's
own filter or the Preprocess stages the recording has already had, so they are sharper than
real ones and events near the recording's rise time are found more readily here than in
practice. The result is a
measurement on a few minutes of data with its Poisson uncertainty stated, not a guarantee. The
Preprocess chain is never changed.

WHICH WAY THE EVENTS RUN. ``rec.polarity`` is +1 or -1 (the user's override, or a caller that
knows) and then it is used as given for every run, or it is ``None`` (the Detection tab on Auto)
and BOTH detectors accept that: the selected detector function is run with ``polarity=None`` on
the recording, exactly as a Detect run on Auto does, and the sign it stamps in
``provenance['polarity']`` is then held for every later run (the noise bench, the candidates,
the planted events), the way `truth.null_control(detector=...)` holds it. That vote, not
`baseline.derive_polarity`, because on a recording whose slow drift is as large as its events
`derive_polarity` finds no evidence and answers +1 whichever way the events run. A detector that
stamps no usable sign is refused with a sentence that sends the user to the polarity Override.
When the vote is not 'measured' (no events to vote with: the detector falls back, and says so in
its ``polarity_warning``) the suggestion still stands -- the false events do not depend on the
direction -- and a note says which direction was used and that the planted events assume it.
``SettingsSuggestion.polarity`` is the direction every run used.

Signal-first and Qt-free: it takes a `truth.SynthRecording`, built as the surrogate studies
build theirs (`AnalysisPanel._surrogate_builder`), and reuses their machinery (`_detect`,
`_baseline_of`, `_event_free_trace`, `_draw_noise`, `_ranges`) rather than copying it. Numbers
in `summary_text` are shown to three significant digits.
"""

from __future__ import annotations

import inspect
import math
import re
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .baseline import require_polarity
from .cancel import check_cancelled
from .detect import (
    detect_events,
    gap_window_samples,
    group_starts_by_gap,
    split_low_occupancy_groups,
)
from .detect_cusum import (
    DEFAULT_CUSUM_H,
    DEFAULT_CUSUM_K,
    DEFAULT_CUSUM_MERGE_GAP_S,
    DEFAULT_CUSUM_MIN_DWELL_S,
    OPPOSITE_GUARD_S,
    detect_events_cusum,
)
from .filters import lowpass, noise_rms
from .truth import (
    SynthRecording,
    _baseline_of,
    _detect,
    _draw_noise,
    _event_free_trace,
    _ranges,
)

__all__ = [
    "SCHMITT",
    "CUSUM",
    "RECALL_COLUMNS",
    "TuningRequest",
    "FalseRate",
    "SettingsSuggestion",
    "suggest_settings",
    "summary_text",
]

SCHMITT = "detect.schmitt"
CUSUM = "detect.cusum"


# ---------------------------------------------------------------------------
# the contract
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TuningRequest:
    """What to tune and for how many false events per minute.

    ``detect_kwargs`` is what a Detect run hands the detector function for this form, without
    the polarity (the recording carries it) and without the conditioning keys (already applied
    to the recording's data). A threshold that is missing means the detector function's own
    default. A key the form has OFF holds an explicit None (``merge_gap_s``, ``max_dwell_s``,
    ``filter_cutoff_hz``) and is handed on as it is, never dropped: a MISSING ``merge_gap_s``
    means CUSUM's own 0.5 ms. ``shortest_dwell_s`` is the shortest event the user wants kept:
    ``None`` takes the kwargs' ``min_dwell_s``, else the detector function's default.
    ``detect_kwargs['min_dwell_s']`` is always the FORM's Min dwell, whatever the shortest event
    is: the settings now in the form are measured with exactly the form's, every candidate and
    the suggestion with ``shortest_dwell_s``.
    """

    module_id: str
    detect_kwargs: Mapping[str, Any]
    target_false_per_min: float = 1.0
    shortest_dwell_s: float | None = None
    seed: int = 0


@dataclass(frozen=True)
class FalseRate:
    """False events counted on ``noise_minutes`` of the recording (never more than it has; the
    spans left out beside deep events are not among them), with a one-sided 95 % upper bound."""

    n_false: int
    noise_minutes: float
    per_min: float
    upper95_per_min: float


@dataclass(frozen=True)
class SettingsSuggestion:
    """The answer. ``current`` / ``suggested`` hold ONLY the keys this detector's suggestion
    covers, times in seconds and a merge gap of 0.0 meaning off, in the same order: Schmitt
    k_in, k_out, merge_gap_s -- and min_dwell_s, last, only when the shortest event asked for
    is not the form's Min dwell (then ``current`` holds the form's and ``suggested`` the shortest
    event, and the key is in ``changed``); CUSUM cusum_k, cusum_h, min_dwell_s. ``elapsed_s`` is
    the one field that differs between two runs of the same request."""

    module_id: str
    recording: str
    units: str
    polarity: int                       # +1 / -1, the direction every run used (voted on Auto)
    sigma: float                        # the noise RMS the thresholds are multiples of, in `units`
    target_false_per_min: float
    shortest_dwell_s: float
    current: dict[str, float]
    suggested: dict[str, float]
    changed: tuple[str, ...]            # keys whose suggested value differs from current
    false_current: FalseRate
    false_suggested: FalseRate
    recall_current: pd.DataFrame        # one row per (dwell, depth) cell, columns RECALL_COLUMNS
    recall_suggested: pd.DataFrame
    split_long_current: float           # fraction of FOUND planted events >= 5 ms in > 1 row
    split_long_suggested: float
    candidates: pd.DataFrame            # one row per setting tried
    notes: tuple[str, ...]              # user-facing whole sentences
    seed: int
    elapsed_s: float


#: Columns of the two recall tables, in order.
RECALL_COLUMNS = ("dwell_s", "depth_sigma", "depth", "n_planted", "n_found", "n_split")

#: The settings each detector's suggestion covers, in the order `current` / `suggested` list them
#: (a Schmitt study adds ``min_dwell_s`` at the end when the shortest event is not the form's).
_KEYS = {
    SCHMITT: ("k_in", "k_out", "merge_gap_s"),
    CUSUM: ("cusum_k", "cusum_h", "min_dwell_s"),
}
_THRESHOLDS = {SCHMITT: ("k_in", "k_out"), CUSUM: ("cusum_k", "cusum_h")}
_DETECTORS: dict[str, Callable[..., Any]] = {SCHMITT: detect_events, CUSUM: detect_events_cusum}
_DETECTOR_NAMES = {SCHMITT: "Schmitt", CUSUM: "CUSUM"}
#: The Detection tab's own row labels, so the text reads like the form it came from.
_LABELS = {
    "k_in": "Start (k_in)", "k_out": "End (k_out)", "merge_gap_s": "Merge gap",
    "cusum_k": "Drift (k)", "cusum_h": "Threshold (h)", "min_dwell_s": "Min dwell",
}
_MS_KEYS = ("merge_gap_s", "min_dwell_s")


# ---------------------------------------------------------------------------
# the ladders and the knobs of the method
# ---------------------------------------------------------------------------
#: Candidate start thresholds, in noise sigmas; the form's own value is added. The end threshold
#: follows the user's own k_out / k_in ratio. The two rungs below 3 are for a long minimum dwell,
#: which leaves a quiet recording nothing to fire on until the threshold is that low (2 ms on
#: white noise: no false event down to 3, measured); a failing rung costs one 10 s piece.
_SCHMITT_K_LADDER = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0)
#: The form's own lowest End (k_out): the user's k_out / k_in ratio is kept on every rung down
#: to it, and no lower (a ratio times the lowest rung could round to zero).
_K_OUT_FLOOR = 0.1
_CUSUM_K_LADDER = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
_CUSUM_H_LADDER = (6.0, 8.0, 10.0, 14.0, 20.0, 28.0, 40.0, 56.0, 80.0, 112.0, 160.0)
#: Merge gaps tried for a Schmitt run whose long events split, smallest first (seconds).
_MERGE_LADDER_S = (1e-4, 2e-4, 5e-4)

#: One stretch of the recording is at most this long (seconds): the unit the detector, the
#: baseline and the early exit work on.
#: A recording with fewer samples than this is refused: nothing can be measured on it.
_MIN_SAMPLES = 2000
#: Pieces whose noise levels differ by more than this factor get a note (see `measure_sigma`).
_NOISE_SPREAD_NOTED = 1.2
_PIECE_S = 60.0
_SCREEN_S = 10.0
#: The detector votes on the direction over about this much of the bench (seconds; pieces are
#: added until it is reached, so up to one piece more): a Detect run on Auto votes over the whole
#: recording, and a few minutes of it carry the same vote.
_VOTE_MAX_S = 240.0
#: A target of T false events per minute needs about this many events seen at the boundary to be
#: told from twice T, i.e. this many / T minutes of noise.
_EVENTS_AT_TARGET = 4.0
#: About this much noise at most, in minutes (whole pieces are taken, so up to one piece more):
#: the cost is linear in it and the answer is not.
_MAX_BENCH_MIN = 8.0
#: Cap on false events counted for the settings now in the form: past this the rate is not in
#: doubt and the rest of the bench would only cost time.
_GIVE_UP_COUNT = 1000

#: The planted grid: depths in noise sigmas, six dwells between the shortest event kept and 20 ms.
_PLANT_DEPTHS_SIGMA = (2.0, 3.0, 4.0, 5.0, 7.0, 10.0)
_PLANT_DWELLS = 6
_PLANT_MAX_DWELL_S = 20e-3
_PLANT_PER_CELL = 20
_PLANT_MIN_GAP_S = 2e-3
_PLANT_GAP_IN_DWELLS = 10
_PLANT_LEAD_S = 0.2
#: "Long" events, the ones a split costs a dwell time on, and how much splitting is too much.
_LONG_EVENT_S = 5e-3
_SPLIT_TOLERATED = 0.05
_SPLIT_NOTED = 0.10
#: A merge gap may cost this much mean recall (fraction) and still be suggested.
_MERGE_RECALL_COST = 0.01
#: A raised merge gap gets a note when it would join at least this fraction of the events the
#: recording really has: two in a hundred is a visible change to the event count and to a dwell
#: histogram, and the planted events (spaced far apart) cannot show it.
_JOINED_NOTED = 0.02
#: Two CUSUM frontier points within this much mean recall (fraction) are a tie; the one nearer
#: the settings now in the form wins.
_RECALL_TIE = 0.01


def _default(fn: Callable[..., Any], name: str) -> Any:
    """The detector function's own default for a keyword."""
    return inspect.signature(fn).parameters[name].default


def upper95_per_min(n_false: int, minutes: float) -> float:
    """One-sided 95 % Poisson upper bound on a rate: `n_false` events seen in `minutes`."""
    return float(chi2.ppf(0.95, 2 * (int(n_false) + 1)) / 2.0 / minutes)


def _false_rate(n_false: int, minutes: float) -> FalseRate:
    return FalseRate(
        n_false=int(n_false), noise_minutes=float(minutes),
        per_min=float(n_false / minutes), upper95_per_min=upper95_per_min(n_false, minutes),
    )


class _Progress:
    """The progress callback behind one door, so the fraction it reports can only rise, and
    every detection run reports (`tick` repeats the last stage when nothing new is known)."""

    def __init__(self, callback: Callable[[float, str], None] | None) -> None:
        self._callback = callback
        self._fraction = 0.0
        self._message = "starting"

    def __call__(self, fraction: float, message: str) -> None:
        self._fraction = max(self._fraction, min(1.0, float(fraction)))
        self._message = message
        self.tick()

    def tick(self) -> None:
        if self._callback is not None:
            self._callback(self._fraction, self._message)


# ---------------------------------------------------------------------------
# the study: one recording, one request
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Piece:
    """A stretch of the recording as the detector sees it, prepared once.

    ``data`` has the low-pass applied and ``baseline`` is measured on it, both once, so the
    dozens of detections a study runs on the piece do not each repeat them: with a low-pass in
    the kwargs every call re-filtered and re-estimated (0.8-1.3 s per minute of trace, against
    0.2-0.4 s without). ``mirror`` is the same trace turned over about its baseline, which puts
    the noise on the opposite side of the baseline into the events' direction. ``guard`` is
    where an opposite-direction detection is not noise: the spans (sorted, disjoint, in
    samples) within `OPPOSITE_GUARD_S` of the deep events the strictest setting finds.
    """

    raw: SynthRecording        # as handed in: conditioned, low-pass not applied
    data: np.ndarray           # float32, low-pass applied
    baseline: np.ndarray       # float64, measured on ``data``
    mirror: np.ndarray         # float32, 2 * baseline - data
    guard: tuple[np.ndarray, np.ndarray]    # int64 (starts, stops) of the guarded spans

    @property
    def minutes(self) -> float:
        return self.data.size / self.raw.sample_rate_hz / 60.0

    @property
    def guarded_samples(self) -> int:
        return int(np.sum(self.guard[1] - self.guard[0]))

    @property
    def counted_minutes(self) -> float:
        """Minutes of the piece outside `guard`: what a false-event count on it was made on."""
        return (self.data.size - self.guarded_samples) / self.raw.sample_rate_hz / 60.0


@dataclass(frozen=True)
class _Planted:
    """The planted-events trace, prepared like a piece, and where every event sits."""

    data: np.ndarray
    baseline: np.ndarray
    starts: np.ndarray         # int64, first sample of each planted event
    lengths: np.ndarray        # int64, samples
    dwell_idx: np.ndarray      # which dwell column each event belongs to
    depth_idx: np.ndarray      # which depth row
    dwells_s: np.ndarray       # the realised dwell of each column, seconds
    depths_sigma: np.ndarray
    depths: np.ndarray         # in the recording's units


#: "The direction held for the study", as opposed to None, which asks the detector to vote.
_HELD = object()


@dataclass
class _Tried:
    """One setting whose false events were counted."""

    full: dict[str, float]
    rate: FalseRate
    meets: bool
    mean_recall: float = float("nan")
    chosen: bool = False


class _Study:
    """Everything one `suggest_settings` call keeps between its steps."""

    def __init__(self, rec: SynthRecording, request: TuningRequest,
                 progress: Callable[[float, str], None] | None) -> None:
        self.rec = rec
        self.request = request
        self.fs = float(rec.sample_rate_hz)
        # None until the detector has voted (see `vote_direction`); then held for every run
        self.polarity: int | None = None if rec.polarity is None else int(rec.polarity)
        self.voted = False                              # the detector, not the caller, chose it
        self.direction_undetermined = False             # the vote found no events to vote with
        self.module_id = request.module_id
        self.detector = _DETECTORS[self.module_id]
        self.detect = _detect(self.detector)
        self.progress = _Progress(progress)
        self.target = float(request.target_false_per_min)
        self.form_kw, self.lowpass_spec = _split_lowpass(self.detector, request.detect_kwargs)
        self.baseline_config = self.form_kw.get("baseline_config")
        self.now = self._settings_in_the_form()
        self.shortest = self._shortest_dwell()
        self.keys = self._covered_keys()
        self.pieces: list[_Piece] = []
        # the events the recording really has at the setting the planted events were made for,
        # one (starts, ends) pair per piece looked at: what a larger merge gap would join
        self.own_events: list[tuple[np.ndarray, np.ndarray]] = []
        self.sigma = float("nan")
        self.noise_spread = 1.0         # noisiest piece over quietest, in noise RMS
        self.rng = np.random.default_rng([int(request.seed), 1])

    # -- settings ----------------------------------------------------------------------------
    def _settings_in_the_form(self) -> dict[str, float]:
        """Every setting this study varies or holds, as the form has them (merge gap 0 = off)."""
        kw = self.form_kw

        def given(key: str, default: float) -> float:
            return float(default if kw.get(key) is None else kw[key])

        # a merge gap of None is "off" and must stay so; only a MISSING one means the default
        gap = kw["merge_gap_s"] if "merge_gap_s" in kw else (
            DEFAULT_CUSUM_MERGE_GAP_S if self.module_id == CUSUM else None)
        full = {"merge_gap_s": 0.0 if gap is None else float(gap)}
        if self.module_id == SCHMITT:
            full["k_in"] = given("k_in", _default(detect_events, "k_in"))
            full["k_out"] = given("k_out", _default(detect_events, "k_out"))
            full["min_dwell_s"] = given("min_dwell_s", _default(detect_events, "min_dwell_s"))
        else:
            full["cusum_k"] = given("cusum_k", DEFAULT_CUSUM_K)
            full["cusum_h"] = given("cusum_h", DEFAULT_CUSUM_H)
            full["min_dwell_s"] = given("min_dwell_s", DEFAULT_CUSUM_MIN_DWELL_S)
        return full

    def _shortest_dwell(self) -> float:
        asked = self.request.shortest_dwell_s
        return self.now["min_dwell_s"] if asked is None else float(asked)

    def _covered_keys(self) -> tuple[str, ...]:
        """The settings the suggestion covers: the contract's, and for Schmitt also Min dwell
        when the shortest event asked for is not the form's (CUSUM always covers it)."""
        keys = _KEYS[self.module_id]
        if self.module_id == SCHMITT and not _same(self.shortest, self.now["min_dwell_s"]):
            keys = (*keys, "min_dwell_s")
        return keys

    def candidate(self, **thresholds: float) -> dict[str, float]:
        """A setting to try: the form's, with these thresholds and the shortest event kept."""
        return {**self.now, **thresholds, "min_dwell_s": self.shortest}

    def kwargs_for(self, full: Mapping[str, float]) -> dict[str, Any]:
        """The detector kwargs for a setting: the form's, with every varied key replaced."""
        kw = dict(self.form_kw)
        kw["min_dwell_s"] = float(full["min_dwell_s"])
        kw["merge_gap_s"] = None if full["merge_gap_s"] <= 0 else float(full["merge_gap_s"])
        for key in _THRESHOLDS[self.module_id]:
            kw[key] = float(full[key])
        return kw

    def covered(self, full: Mapping[str, float]) -> dict[str, float]:
        """`full` cut down to the keys the suggestion covers, in their order."""
        return {key: float(full[key]) for key in self.keys}

    # -- running the detector ----------------------------------------------------------------
    def run(self, data: np.ndarray, baseline: np.ndarray | None, full: Mapping[str, float],
            *, polarity: Any = _HELD):
        """One detection on a prepared trace: the EventSet (table and provenance).

        ``baseline=None`` lets the detector measure it, as a Detect run does; ``polarity``
        is the direction held for the study unless the caller passes another (None: vote)."""
        check_cancelled()
        self.progress.tick()
        rec = SynthRecording(data=data, sample_rate_hz=self.fs,
                             polarity=self.polarity if polarity is _HELD else polarity,
                             name=self.rec.name, units=self.rec.units,
                             zero_level=self.rec.zero_level)
        return self.detect(rec, baseline=baseline, **self.kwargs_for(full))

    def low_passed(self, raw: SynthRecording) -> np.ndarray:
        """`raw`'s samples with the form's low-pass applied (the detector's own filter, once)."""
        if self.lowpass_spec is None:
            return raw.data
        return lowpass(raw.data, self.fs, self.lowpass_spec[0],
                       order=self.lowpass_spec[1], kind=self.lowpass_spec[2])

    def baseline_of(self, raw: SynthRecording, data: np.ndarray) -> np.ndarray:
        """The baseline the detector would measure on `data` (`raw`'s low-passed samples), in
        the direction held for the study: `raw` has to carry it."""
        baseline, _ = _baseline_of(raw.with_current(data), self.baseline_config)
        return baseline

    def prepare(self, raw: SynthRecording) -> tuple[np.ndarray, np.ndarray]:
        """`raw` with the low-pass applied, and the baseline the detector would measure on it."""
        data = self.low_passed(raw)
        return np.asarray(raw.with_current(data).data), self.baseline_of(raw, data)

    # -- the pieces of noise -----------------------------------------------------------------
    def spans(self, want_minutes: float) -> list[tuple[int, int]]:
        """Equal pieces of at most a minute, as many as the bench wants, spread over the
        recording rather than taken from its start. The first piece is cut short: a setting
        that fires thousands of times a minute is over its allowance within seconds, and the
        short piece is where it is found out."""
        n_total = self.rec.n
        n_avail = max(1, math.ceil(n_total / (_PIECE_S * self.fs)))
        bounds = np.linspace(0, n_total, n_avail + 1).round().astype(np.int64)
        # the pieces are equal, so a recording that is not a whole number of minutes has pieces
        # shorter than a minute, and it takes more of them than minutes wanted to get there
        piece_s = n_total / self.fs / n_avail
        n_take = min(n_avail, max(1, math.ceil(want_minutes * 60.0 / piece_s - 1e-9)))
        chosen = np.unique(np.round(np.linspace(0, n_avail - 1, n_take)).astype(int))
        spans = [(int(bounds[j]), int(bounds[j + 1])) for j in chosen]
        screen = int(round(_SCREEN_S * self.fs))
        if spans[0][1] - spans[0][0] > 2 * screen:
            first = spans.pop(0)
            spans[:0] = [(first[0], first[0] + screen), (first[0] + screen, first[1])]
        return spans

    def build_pieces(self, want_minutes: float) -> None:
        """Cut, low-pass, find out which way the events run if nobody said, then measure each
        piece's baseline in that direction (the baseline's mask points one way) and where its
        deepest events are (`_Piece.guard`)."""
        spans = self.spans(want_minutes)
        cut = []
        for i, (start, stop) in enumerate(spans):
            self.progress(0.02 + 0.03 * i / len(spans), "preparing the recording")
            check_cancelled()
            raw = self.rec.with_current(self.rec.data[start:stop])
            cut.append((raw, self.low_passed(raw)))
        if self.polarity is None:
            self.vote_direction([data for _, data in cut])
        else:
            # the detector must accept the form's settings before anything slow starts; it
            # says why when it does not (a vote run does the same, below)
            self.run(cut[0][1], None, self.now)
        pad = int(round(OPPOSITE_GUARD_S * self.fs))
        for i, (raw, data) in enumerate(cut):
            self.progress(0.05 + 0.04 * i / len(cut), "measuring the baseline")
            check_cancelled()
            raw = replace(raw, polarity=self.polarity)
            baseline = self.baseline_of(raw, data)
            mirror = (2.0 * baseline - data.astype(np.float64)).astype(np.float32)
            data = np.asarray(data, dtype=np.float32)
            self.progress(0.05 + 0.04 * (i + 0.5) / len(cut), "finding the deepest events")
            deepest = self.run(data, baseline, self.strictest()).df
            self.pieces.append(_Piece(raw, data, baseline, mirror,
                                      _guard_spans(deepest, data.size, pad)))
        if not self.minutes > 0:
            raise ValueError(
                f"Every sample of this recording lies within {_ms(OPPOSITE_GUARD_S)} of one of its "
                "deepest events, so there is no noise left to count false events on. Use a longer "
                "recording, or one with fewer events, and measure again.")

    def vote_direction(self, traces: list[np.ndarray]) -> None:
        """Which way do the events run? Ask the detector, as a Detect run on Auto does.

        The selected detector function runs once at the settings now in the form with
        ``polarity=None`` and no baseline of its own given, over the pieces of the bench laid
        end to end; the sign it stamps in ``provenance['polarity']`` is held from here on. A
        vote that is not 'measured' (nothing stood out to vote with) still leaves the sign the
        detector falls back on, and is remembered so that the notes can say so."""
        self.progress(0.03, "measuring which way the events run")
        kept, samples = [], 0
        for trace in traces:                                # as much as a Detect run would see,
            kept.append(trace)                              # up to a few minutes' worth
            samples += trace.size
            if samples >= _VOTE_MAX_S * self.fs:
                break
        joined = kept[0] if len(kept) == 1 else np.concatenate(kept)
        provenance = self.run(joined, None, self.now, polarity=None).provenance
        direction = provenance.get("polarity")
        if direction not in (-1, 1):
            raise ValueError(
                "The detector could not tell which way the events in this recording run, so "
                "Suggest settings cannot tell which side of the baseline to measure on. Choose "
                "the polarity Override (up or down) on the Detection tab and measure again.")
        self.polarity = int(direction)
        self.voted = True
        verdict = (provenance.get("polarity_evidence") or {}).get("verdict")
        self.direction_undetermined = verdict != "measured"

    @property
    def minutes(self) -> float:
        """Minutes of the recording the false events are counted on: the pieces, less the guarded
        spans, where a detection is not counted."""
        return float(sum(p.counted_minutes for p in self.pieces))

    @property
    def guarded_minutes(self) -> float:
        """The minutes of the pieces that lie in a guarded span (`minutes` leaves them out)."""
        return float(sum(p.guarded_samples / p.raw.sample_rate_hz for p in self.pieces) / 60.0)

    @property
    def guarded_share(self) -> float:
        """The fraction of those samples that lie in a guarded span (`_Piece.guard`)."""
        return float(sum(p.guarded_samples for p in self.pieces)
                     / sum(p.data.size for p in self.pieces))

    def measure_sigma(self) -> None:
        """The noise RMS the thresholds are multiples of: what the detector measures on each
        piece (`filters.noise_rms` of the trace less its baseline, the very expression
        `detect_events` stamps as ``noise_rms_pA``), the median over the pieces.

        The spread between the pieces is kept too: the detector measures its noise level on
        each piece it is handed, a Detect run measures it once on the whole recording, so a
        recording whose noise level changes along its length is judged here stretch by stretch
        against each stretch's own level, which flatters it (see the note in `_notes`)."""
        levels = [noise_rms(p.data.astype(np.float64) - p.baseline) for p in self.pieces]
        self.sigma = float(np.median(levels))
        self.noise_spread = float(max(levels) / min(levels)) if min(levels) > 0 else 1.0

    # -- false events ------------------------------------------------------------------------
    def allowed(self) -> int:
        """Most false events the whole bench may show and still meet the target."""
        return int(math.floor(self.target * self.minutes + 1e-9))

    def false_events(self, full: Mapping[str, float], *, give_up_above: int) -> FalseRate:
        """False events of a setting: its detections in the OPPOSITE direction, piece by piece.

        WHY THE OPPOSITE DIRECTION AND NOT AN EVENT-FREE TRACE. `truth.null_control` excises the
        detected events and refills them from the quiet stretches. That is only a noise bench
        for settings at least as sensitive as the ones that found the events: every excursion
        that would be a false event at a STRICTER setting also crossed the more sensitive one,
        was excised with the events, and is not in the bench. Measured on 3 min of 1/f noise
        with a 5 kHz low-pass and 600 planted events, against 6 independent minutes of pure
        noise (events per minute, truth -> excised at Schmitt 3/1.2): start 4.0: 49 -> 0,
        start 5.0: 0.33 -> 0; CUSUM k 1.5 h 20: 39 -> 12, k 2.0 h 10: 18 -> 3. Excised at a
        strict setting the bench keeps the real shallow events instead and counts them (start
        5.0: 0.33 -> 54). Counting on the far side of the baseline needs no excision at all:
        the same data, the same baseline, and -- the mirror trace has the same MAD as the real
        one -- the same threshold in picoamps the real run would apply: 744 / 211 / 241 / 101 /
        41 against 752 / 207 / 256 / 109 / 43 for five CUSUM settings, and within Poisson
        error of the forward count on the identical noise without events.

        WHAT IS NOT COUNTED: a detection within `OPPOSITE_GUARD_S` of a deep event (`_Piece.guard`).
        A Butterworth low-pass and the Savitzky-Golay smoother leave a lobe of the opposite
        sign beside every deep event, and the far side of the baseline then holds the events'
        own reflections, not noise. Measured on 3 min of white noise with 150 events a minute
        of 1 to 50 ms and 10 to 30 sigma, against the same noise without the events (opposite
        detections at Schmitt start 5.0, noise only -> with events, unguarded -> guarded):
        Savitzky-Golay smoother 2 -> 321 -> 1, Butterworth 3 -> 9 -> 2, and a Bessel low-pass
        3 -> 2 -> 2 (probes p12_ringing.py, p12b_guarded.py). A Savitzky-Golay baseline detrend
        (0.2 s window) leaves lobes that last as long as its window, beyond any pad: 3 -> 18 ->
        13 here, and CUSUM (0.5, 160) 0 -> 133 -> 65; the guard halves it and no more. The
        spans are found once per piece at the strictest setting, not at the setting counted: at
        a sensitive setting the forward detections are noise firings that cover the trace, and
        a guard made from them hides the very firings being counted. Measured on 3 min of white
        noise with 200 events a minute (p13_guard.py), a guard made at the setting counted covers
        94, 58, 20 and 6 % of the recording at start 2.0, 2.5, 3.0 and 3.5 and takes 93, 54, 17
        and 5 % off their counts (127218 -> 8846 at 2.0): the rates the candidates table and
        the form's own row report would be understated; at the deciding rungs it makes no
        difference (19 -> 19, 3 -> 3). A span is a fixed share of the recording whatever the
        setting, so what the guard hides of the noise is that share (`guarded_share`, 1.5 %
        there) or less: 11 of 1505 at 3.5 sigma, none of the 19 and 3 at 4.5 and 5.

        The count stops as soon as it is past `give_up_above`: it only grows, so a setting
        already over its allowance is over it however the rest of the bench turns out, and the
        rest would only cost time.
        """
        n, minutes = 0, 0.0
        for p in self.pieces:
            n += _outside_the_guard(self.run(p.mirror, p.baseline, full).df, p.guard)
            minutes += p.counted_minutes       # not p.minutes: nothing is counted in the guard
            if n > give_up_above:
                break
        return _false_rate(n, minutes)

    def try_setting(self, full: Mapping[str, float]) -> _Tried:
        allowed = self.allowed()
        rate = self.false_events(full, give_up_above=allowed)
        return _Tried(dict(full), rate, meets=rate.n_false <= allowed)

    # -- the search --------------------------------------------------------------------------
    def schmitt_ladder(self) -> list[dict[str, float]]:
        """Start thresholds from the most sensitive up; the end threshold keeps the user's ratio
        (a k_out under 1 sigma stays under 1 sigma), and stays below the start threshold."""
        k_now, k_out_now = self.now["k_in"], self.now["k_out"]
        ladder = []
        for k_in in sorted({*_SCHMITT_K_LADDER, k_now}):
            if k_in == k_now:
                k_out = k_out_now
            else:
                k_out = min(max(round(k_out_now / k_now * k_in, 2), _K_OUT_FLOOR),
                            round(k_in - 0.1, 2))
            ladder.append(self.candidate(k_in=k_in, k_out=k_out))
        return ladder

    def strictest(self) -> dict[str, float]:
        """The strictest setting on the ladders: it finds only the deepest events, which are the
        ones whose lobes can reach a threshold worth suggesting (see `false_events`)."""
        if self.module_id == SCHMITT:
            return self.schmitt_ladder()[-1]
        return self.candidate(cusum_k=max(_CUSUM_K_LADDER), cusum_h=max(_CUSUM_H_LADDER))

    def search_schmitt(self) -> tuple[list[_Tried], _Tried]:
        tried: list[_Tried] = []
        ladder = self.schmitt_ladder()
        for i, full in enumerate(ladder):
            self.progress(0.20 + 0.40 * i / len(ladder),
                          f"counting false events at start {full['k_in']:g} sigma")
            tried.append(self.try_setting(full))
            if tried[-1].meets:
                break
        return tried, tried[-1]

    def search_cusum(self) -> tuple[list[_Tried], list[_Tried]]:
        """For each drift k the smallest threshold h that meets the target: the frontier.

        The false events of CUSUM can only fall as k or h rise. So walking k from the strictest
        down, a threshold that failed at a stricter k fails at every smaller one and is not
        tried again, and once no h meets the target at some k none does at any smaller k: about
        a third of the evaluations of trying every pair, and the same frontier. The frontier
        comes back from the smallest k up.
        """
        tried: list[_Tried] = []
        frontier: list[_Tried] = []
        ks = sorted({*_CUSUM_K_LADDER, self.now["cusum_k"]}, reverse=True)
        hs = sorted({*_CUSUM_H_LADDER, self.now["cusum_h"]})
        floor = 0
        for i, k in enumerate(ks):
            for j in range(floor, len(hs)):
                self.progress(0.20 + 0.40 * i / len(ks),
                              f"counting false events at drift {k:g}, threshold {hs[j]:g}")
                tried.append(self.try_setting(self.candidate(cusum_k=k, cusum_h=hs[j])))
                if tried[-1].meets:
                    frontier.append(tried[-1])
                    floor = j
                    break
            else:
                break
        return tried, frontier[::-1]

    # -- planted events ----------------------------------------------------------------------
    def planted_dwells(self) -> np.ndarray:
        """Six log-spaced dwells from the shortest event kept to 20 ms, in whole samples."""
        low = max(self.shortest, 2.0 / self.fs)
        high = max(_PLANT_MAX_DWELL_S, 2.0 * low)
        samples = np.maximum(2, np.round(np.geomspace(low, high, _PLANT_DWELLS) * self.fs))
        return np.unique(samples.astype(np.int64)) / self.fs

    def quiet_noise(self, full: Mapping[str, float], at_least: int) -> np.ndarray:
        """This recording's noise, baseline subtracted, with the events `full` finds excised
        and refilled from the quiet stretches (`truth._event_free_trace`), piece after piece
        until there are `at_least` samples of it.

        The events to excise come from `full`, the setting the search settled on: it keeps its
        own false events to about the target, so little noise goes with the real events. (The
        false-event COUNT does not come from this trace; see `false_events`.) The events found
        are kept as well, as the recording's own (`events_joined_by`)."""
        noise, have = [], 0
        for p in self.pieces:
            found = self.run(p.data, p.baseline, full)
            kept = found.df[found.df["accepted"].to_numpy(dtype=bool)]
            self.own_events.append((kept["start_idx"].to_numpy(dtype=np.int64),
                                    kept["end_idx"].to_numpy(dtype=np.int64)))
            try:
                free = _event_free_trace(p.raw, found, {}, self.rng, self.baseline_config)
            except ValueError as exc:
                raise _too_little_quiet_signal(exc) from None
            raw_baseline, _ = _baseline_of(p.raw, self.baseline_config)
            noise.append(free - raw_baseline)
            have += free.size
            if have >= at_least:
                break
        return np.concatenate(noise)

    def events_joined_by(self, gap_s: float) -> tuple[int, int]:
        """(joined, total): of the events the recording really has at the setting the planted
        events were made for, how many a merge gap of `gap_s` would fold into a neighbour. The
        detector's own rule and occupancy brake, run on those rows (the planted events sit
        far apart and cannot show this)."""
        window = gap_window_samples(gap_s, self.fs)
        joined = total = 0
        for starts, ends in self.own_events:
            total += int(starts.size)
            if starts.size > 1:
                group_start = group_starts_by_gap(starts, ends, window)
                group_start, _, _ = split_low_occupancy_groups(starts, ends, group_start)
                joined += int(starts.size - np.count_nonzero(group_start))
        return joined, total

    def plant(self, full: Mapping[str, float]) -> _Planted:
        """Events of every (dwell, depth) cell, 20 each, in random order, in the events'
        direction, in this recording's noise; low-passed and given its baseline like a piece.
        (`truth._place_events` takes one gap for every event; the gap here follows the dwell.)"""
        dwells = self.planted_dwells()
        depths_sigma = np.array(_PLANT_DEPTHS_SIGMA)
        depths = depths_sigma * self.sigma
        cells = np.array([(i, j) for i in range(dwells.size) for j in range(depths.size)
                          for _ in range(_PLANT_PER_CELL)])
        cells = cells[self.rng.permutation(len(cells))]
        lengths = np.round(dwells[cells[:, 0]] * self.fs).astype(np.int64)
        longer_neighbour = np.maximum(lengths, np.concatenate(([0], lengths[:-1])))
        gaps = np.maximum(int(round(_PLANT_MIN_GAP_S * self.fs)),
                          _PLANT_GAP_IN_DWELLS * longer_neighbour)
        gaps = gaps + self.rng.integers(0, np.maximum(gaps // 4, 1))
        lead = int(round(_PLANT_LEAD_S * self.fs))
        starts = lead + np.cumsum(lengths + gaps) - lengths     # a gap before every event
        n_total = int(starts[-1] + lengths[-1] + lead)
        events = np.zeros(n_total)
        idx, label = _ranges(starts, lengths)
        events[idx] = depths[cells[label, 1]]
        level = float(np.median(self.pieces[0].raw.data))      # any constant would do; a real one
        noise = _draw_noise(self.quiet_noise(full, int(1.5 * n_total)), n_total, self.rng)
        trace = level + noise + self.polarity * events
        raw = SynthRecording(data=trace.astype(np.float32), sample_rate_hz=self.fs,
                             polarity=self.polarity, name=self.rec.name, units=self.rec.units,
                             zero_level=self.rec.zero_level)
        data, baseline = self.prepare(raw)
        return _Planted(data, baseline, starts.astype(np.int64), lengths, cells[:, 0], cells[:, 1],
                        dwells, depths_sigma, depths)

    def recall(self, planted: _Planted, full: Mapping[str, float]) -> pd.DataFrame:
        """The planted-events table for a setting: what it finds, cell by cell."""
        found = self.run(planted.data, planted.baseline, full).df
        return _score(found, planted)


# ---------------------------------------------------------------------------
# helpers on tables and kwargs
# ---------------------------------------------------------------------------
def _too_little_quiet_signal(refusal: ValueError) -> ValueError:
    """`truth._event_free_trace`'s refusal, in a sentence for the person who pressed Measure.
    Its own text ('too few to build a noise-only null') is for the study's author; the figure
    in it is what the reader can use."""
    left = re.search(r"only (\d[\d,]*) event-free samples", str(refusal))
    detail = ("" if left is None
              else f" (only {left.group(1)} samples are left once its events are set aside)")
    return ValueError(
        "There is not enough quiet signal in this recording to measure what the settings would "
        f"find in it{detail}. Use a longer recording, or one with fewer events, and measure again.")


def _guard_spans(events: pd.DataFrame, n: int, pad: int) -> tuple[np.ndarray, np.ndarray]:
    """The span of every event, `pad` samples wider each side, clipped to [0, n) and merged
    where they touch: sorted, disjoint (starts, stops)."""
    if not len(events):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    start = np.maximum(events["start_idx"].to_numpy(dtype=np.int64) - pad, 0)
    stop = np.minimum(events["end_idx"].to_numpy(dtype=np.int64) + pad, n)
    order = np.argsort(start, kind="stable")
    start, stop = start[order], stop[order]
    new = np.concatenate(([True], start[1:] > np.maximum.accumulate(stop)[:-1]))
    return start[new], np.maximum.reduceat(stop, np.flatnonzero(new))


def _outside_the_guard(rows: pd.DataFrame, guard: tuple[np.ndarray, np.ndarray]) -> int:
    """How many detections touch none of the guarded spans: the ones that are noise."""
    if not len(rows) or not guard[0].size:
        return int(len(rows))
    g_start, g_stop = guard
    # spans overlapping a row: those starting before it ends, less those stopping by its start
    first = np.searchsorted(g_stop, rows["start_idx"].to_numpy(dtype=np.int64), side="right")
    after = np.searchsorted(g_start, rows["end_idx"].to_numpy(dtype=np.int64), side="left")
    return int(np.count_nonzero(after <= first))


def _split_lowpass(detector: Callable[..., Any], detect_kwargs: Mapping[str, Any]
                   ) -> tuple[dict[str, Any], tuple[float, int, str] | None]:
    """The kwargs without the low-pass keys, and the low-pass they describe (cutoff, order,
    kind) or None. The detector applies that filter to whatever it is handed, so handing it the
    filtered trace and no cutoff finds exactly the same events (a test pins that for both
    detectors) -- the study filters each piece once instead of once per detection. The
    polarity, a precomputed baseline and excluded regions belong to the real trace, not to the
    pieces the study builds, and are left out.

    One exception, accepted: CUSUM with ``cusum_edges`` not ``"classic"`` also reads the
    cutoff, to widen the guard of its edge rules by half of that filter's rise, and it cannot
    know the rise of a filter applied here. The study's detections then use the two-sample
    guard, and some edges land a few samples from where a Detect run of the same form puts
    them (measured on noise at 5 kHz: the counts of false events differ by under 1 %)."""
    kw = {k: v for k, v in dict(detect_kwargs).items()
          if k not in ("polarity", "recording", "check_polarity", "baseline", "exclude_regions")}
    cutoff = kw.pop("filter_cutoff_hz", None)
    order = kw.pop("filter_order", None)
    kind = kw.pop("filter_kind", None)
    if cutoff is None:
        return kw, None
    return kw, (float(cutoff),
                int(_default(detector, "filter_order") if order is None else order),
                str(_default(detector, "filter_kind") if kind is None else kind))


def _score(found: pd.DataFrame, planted: _Planted) -> pd.DataFrame:
    """Count, per cell, the planted events a row a Detect run would accept overlaps (found), and
    the found ones two or more such rows overlap (split). A row marked not accepted (longer than
    Max dwell, clipped by the edge) is not a find: a user keeping accepted events would not
    have the event."""
    kept = found[found["accepted"].to_numpy(dtype=bool)]
    starts = kept["start_idx"].to_numpy(dtype=np.int64)
    ends = kept["end_idx"].to_numpy(dtype=np.int64)
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], np.maximum.accumulate(ends[order])
    # rows that overlap an event: those starting before it ends, less those ending by its start
    first = np.searchsorted(ends, planted.starts, side="right")
    after = np.searchsorted(starts, planted.starts + planted.lengths, side="left")
    rows = np.maximum(after - first, 0)
    rows_out = []
    for i, dwell in enumerate(planted.dwells_s):
        for j, depth_sigma in enumerate(planted.depths_sigma):
            here = (planted.dwell_idx == i) & (planted.depth_idx == j)
            rows_out.append((float(dwell), float(depth_sigma), float(planted.depths[j]),
                             int(here.sum()), int((here & (rows >= 1)).sum()),
                             int((here & (rows >= 2)).sum())))
    return pd.DataFrame(rows_out, columns=list(RECALL_COLUMNS))


def _mean_recall(table: pd.DataFrame) -> float:
    return float(table["n_found"].sum() / table["n_planted"].sum())


def _split_long(table: pd.DataFrame) -> float:
    """Fraction of the FOUND planted events of 5 ms or longer that came back in pieces."""
    long = table[table["dwell_s"] >= _LONG_EVENT_S]
    found = int(long["n_found"].sum())
    return float(long["n_split"].sum() / found) if found else float("nan")


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _num(value: float) -> str:
    """A number to three significant digits (a whole number from a thousand up), the way
    `summary_text` shows every number."""
    return f"{value:.0f}" if abs(value) >= 1000 else f"{value:.3g}"


# ---------------------------------------------------------------------------
# the two searches, start to finish
# ---------------------------------------------------------------------------
@dataclass
class _Outcome:
    """What a search settled on, before it is written up."""

    tried: list[_Tried]
    chosen: _Tried
    planted: _Planted
    table_now: pd.DataFrame
    table_chosen: pd.DataFrame
    merge_raised_from: float | None = None   # Schmitt: the form's gap, when it is raised
    joined: tuple[int, int] = (0, 0)         # ... and (events it joins, events found) in the recording


def _suggest_schmitt(st: _Study) -> _Outcome:
    """Thresholds from the false-event bench, then the merge gap from the planted events."""
    tried, chosen = st.search_schmitt()
    st.progress(0.62, "planting events in this recording's noise")
    planted = st.plant(chosen.full)
    table_now = st.recall(planted, st.now)
    table_chosen = st.recall(planted, chosen.full)
    chosen.mean_recall = _mean_recall(table_chosen)
    outcome = _Outcome(tried, chosen, planted, table_now, table_chosen)
    _raise_merge_gap_if_long_events_split(st, outcome)
    return outcome


def _raise_merge_gap_if_long_events_split(st: _Study, out: _Outcome) -> None:
    """Long planted events that come back in pieces: the smallest merge gap that fixes it.

    Only when more than 5 % of the long events found are split at the form's gap. The gap is
    never turned off or made smaller than the user set it. A larger gap is taken when it brings
    the splitting under 5 % (or, failing that, lowers it most), costs at most one point of
    mean recall, and the false events at the chosen thresholds still meet the target. What it
    costs on events that really sit close together, which the planted events (far apart) cannot
    show, is counted on the recording's own events and left in `out.joined`.
    """
    base_split = _split_long(out.table_chosen)
    if not base_split > _SPLIT_TOLERATED:
        return
    base_recall = _mean_recall(out.table_chosen)
    options = []
    for gap in (g for g in _MERGE_LADDER_S if g > st.now["merge_gap_s"]):
        st.progress(0.70, f"trying a merge gap of {gap * 1e3:g} ms")
        full = {**out.chosen.full, "merge_gap_s": gap}
        table = st.recall(out.planted, full)
        options.append((gap, full, table, _split_long(table)))
    under = [o for o in options if o[3] <= _SPLIT_TOLERATED]
    ordered = under if under else sorted(options, key=lambda o: (o[3], o[0]))
    for gap, full, table, split in ordered:
        if not split < base_split or _mean_recall(table) < base_recall - _MERGE_RECALL_COST:
            continue
        counted = st.try_setting(full)
        out.tried.append(counted)
        if not counted.meets:
            continue
        counted.mean_recall = _mean_recall(table)
        out.chosen, out.table_chosen = counted, table
        out.merge_raised_from = st.now["merge_gap_s"]
        out.joined = st.events_joined_by(gap)
        return


def _suggest_cusum(st: _Study) -> _Outcome:
    """The frontier of (k, h) that meets the target, then the point on it that finds the most
    planted events (the one nearest the form's settings when two are within a point)."""
    tried, frontier = st.search_cusum()
    if not frontier:
        # no h meets the target at any k: the strictest setting on both ladders, flagged as missed
        st.progress(0.62, "planting events in this recording's noise")
        planted = st.plant(tried[-1].full)
        return _Outcome(tried, tried[-1], planted, st.recall(planted, st.now),
                        st.recall(planted, tried[-1].full))
    st.progress(0.62, "planting events in this recording's noise")
    planted = st.plant(frontier[0].full)
    table_now = st.recall(planted, st.now)
    tables = {}
    for i, point in enumerate(frontier):
        st.progress(0.70 + 0.15 * i / len(frontier), "counting the planted events found")
        tables[id(point)] = st.recall(planted, point.full)
        point.mean_recall = _mean_recall(tables[id(point)])
    best = max(p.mean_recall for p in frontier)
    near = [p for p in frontier if p.mean_recall >= best - _RECALL_TIE]
    chosen = min(near, key=lambda p: _distance_from_form(st, p))
    return _Outcome(tried, chosen, planted, table_now, tables[id(chosen)])


def _distance_from_form(st: _Study, point: _Tried) -> float:
    """How far a CUSUM setting is from the form's, in ratios of k and h."""
    return (abs(math.log(point.full["cusum_k"] / st.now["cusum_k"]))
            + abs(math.log(point.full["cusum_h"] / st.now["cusum_h"])))


# ---------------------------------------------------------------------------
# the answer
# ---------------------------------------------------------------------------
def suggest_settings(rec: SynthRecording, request: TuningRequest, *,
                     progress: Callable[[float, str], None] | None = None) -> SettingsSuggestion:
    """The most sensitive settings of the requested detector that keep false events within the
    target on `rec`'s own noise, with the evidence.

    `rec` is the conditioned trace. ``rec.polarity`` is +1 or -1 and then used as given for every
    run, or ``None`` -- for BOTH detectors -- and then the selected detector function votes the
    direction on the recording at the settings in the form, as a Detect run on Auto does, and
    the sign it stamps in ``provenance['polarity']`` is held for every later run (the module
    docstring says why that and not `derive_polarity`). ``SettingsSuggestion.polarity`` is the
    direction used. `request.detect_kwargs` is what a Detect run hands the detector for this
    form: a key that is off holds an explicit None (``merge_gap_s``, ``max_dwell_s``,
    ``filter_cutoff_hz``) and is handed on as such, never dropped. Nothing is detected in the
    recording and no setting is changed. The recording's noise is measured in the direction
    opposite to its events, leaving out what lies within 2 ms of a deep event (see
    `_Study.false_events`); fewer than 4 / target minutes counted is reported as such, with its
    cause and the bound it gives. The settings covered are `SettingsSuggestion`'s: for Schmitt
    Min dwell only when the shortest event asked for is not the form's
    (``request.detect_kwargs`` always holds the form's), for CUSUM always.

    Cancellation is the ambient token (`analysis.cancel.check_cancelled`, polled before every
    detection). ``progress(fraction, message)`` is called with a fraction that only rises and
    ends at 1.0, and at least once before every detection run. The same recording, request and
    seed give the same suggestion, bit for bit, except for ``elapsed_s``.

    Raises ValueError, always with a whole sentence a user can act on, for a detector other
    than Schmitt or CUSUM, a recording with no sample rate, a target that is not positive, a
    shortest event that cannot work, a low-pass cutoff the sample rate cannot carry, a user
    reference for the open pore, a detector that stamps no usable direction, settings the
    detector refuses (its own message), and a recording with too little quiet signal to
    measure on.
    """
    t0 = time.perf_counter()
    _validate(rec, request)
    study = _Study(rec, request, progress)
    study.build_pieces(min(_MAX_BENCH_MIN, _EVENTS_AT_TARGET / study.target))
    study.progress(0.09, "measuring the noise")
    study.measure_sigma()
    study.progress(0.16, "counting false events at the settings in the form")
    false_now = study.false_events(study.now, give_up_above=max(_GIVE_UP_COUNT, study.allowed()))
    outcome = _suggest_schmitt(study) if study.module_id == SCHMITT else _suggest_cusum(study)
    study.progress(0.90, "writing up")
    suggestion = _assemble(study, outcome, false_now, time.perf_counter() - t0)
    study.progress(1.0, "done")
    return suggestion


def _validate(rec: SynthRecording, request: TuningRequest) -> None:
    """Refuse what cannot be measured, before anything is computed. Every message is read by a
    user as it stands (the window shows it whole), so each is a sentence that says what to do."""
    if request.module_id not in _DETECTORS:
        raise ValueError(
            "Suggest settings works with the Schmitt and CUSUM detectors only. Choose one of "
            "them on the Detection tab and measure again.")
    rate = rec.sample_rate_hz
    if rate is None or not (math.isfinite(rate) and rate > 0):
        raise ValueError(
            "This recording has no sample rate above zero, so times and frequencies cannot be "
            "measured on it. Set the sample rate of the recording and measure again.")
    if rec.polarity is not None:
        require_polarity(rec.polarity)
    if rec.n < _MIN_SAMPLES:
        raise ValueError(
            f"This recording has only {rec.n} samples, too few to measure noise on. Select a "
            f"stretch of at least {_MIN_SAMPLES} samples and measure again.")
    target = request.target_false_per_min
    if not (math.isfinite(target) and target > 0):
        raise ValueError(
            "The number of false events allowed per minute must be above zero. Enter a number "
            "above zero and measure again.")
    shortest = request.shortest_dwell_s
    if shortest is not None and not (math.isfinite(shortest) and shortest >= 0):
        raise ValueError(
            "Shortest event to keep cannot be negative. Enter zero or a positive time and "
            "measure again.")
    kw = request.detect_kwargs
    if getattr(kw.get("baseline_config"), "open_pore_reference", None) is not None:
        raise ValueError(
            "The open-pore reference you chose belongs to this recording, not to the noise "
            "measured here, so Suggest settings cannot use it. Set the open-pore reference "
            "back to Automatic and measure again.")
    max_dwell = kw.get("max_dwell_s")
    if shortest is not None and max_dwell is not None and shortest >= max_dwell:
        raise ValueError(
            f"Shortest event to keep ({shortest * 1e3:g} ms) must be shorter than Max dwell "
            f"({max_dwell * 1e3:g} ms). Lower the first or raise the second and measure again.")
    cutoff, nyquist = kw.get("filter_cutoff_hz"), rate / 2.0
    if cutoff is not None and not (0 < cutoff < nyquist):
        raise ValueError(
            f"The low-pass cutoff ({cutoff:g} Hz) has to be above 0 and below half the sample "
            f"rate ({nyquist:g} Hz). Change the low-pass and measure again.")


def _assemble(st: _Study, out: _Outcome, false_now: FalseRate,
              elapsed_s: float) -> SettingsSuggestion:
    chosen = out.chosen
    now_tried = _Tried(dict(st.now), false_now, meets=false_now.n_false <= st.allowed(),
                       mean_recall=_mean_recall(out.table_now))
    # the settings in the form get one row, with the count made for `false_current`
    rows = [now_tried if _same_full(t.full, st.now) else t for t in out.tried]
    if not any(r is now_tried for r in rows):
        rows.append(now_tried)
    false_chosen = chosen.rate if chosen.meets else st.false_events(
        chosen.full, give_up_above=max(_GIVE_UP_COUNT, st.allowed()))
    if _same_full(chosen.full, st.now):
        chosen = now_tried
    chosen.chosen = True
    current, suggested = st.covered(st.now), st.covered(chosen.full)
    changed = tuple(k for k in st.keys if not _same(current[k], suggested[k]))
    split_now, split_chosen = _split_long(out.table_now), _split_long(out.table_chosen)
    return SettingsSuggestion(
        module_id=st.module_id, recording=st.rec.name, units=st.rec.units, polarity=st.polarity,
        sigma=st.sigma, target_false_per_min=st.target, shortest_dwell_s=st.shortest,
        current=current, suggested=suggested, changed=changed,
        false_current=false_now, false_suggested=false_chosen,
        recall_current=out.table_now, recall_suggested=out.table_chosen,
        split_long_current=split_now, split_long_suggested=split_chosen,
        candidates=_candidates_table(st, rows, chosen),
        notes=_notes(st, out, changed, false_chosen, split_chosen),
        seed=int(st.request.seed), elapsed_s=float(elapsed_s),
    )


def _same_full(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
    return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)


def _candidates_table(st: _Study, rows: list[_Tried], chosen: _Tried) -> pd.DataFrame:
    out = []
    for t in rows:
        out.append({
            **st.covered(t.full),
            "noise_minutes": t.rate.noise_minutes, "n_false": t.rate.n_false,
            "false_per_min": t.rate.per_min, "upper95_per_min": t.rate.upper95_per_min,
            "meets_target": bool(t.meets), "mean_recall": t.mean_recall,
            "chosen": t is chosen,
        })
    return pd.DataFrame(out).sort_values(list(st.keys), kind="stable", ignore_index=True)


# ---------------------------------------------------------------------------
# what the user is told
# ---------------------------------------------------------------------------
def _notes(st: _Study, out: _Outcome, changed: tuple[str, ...], false_chosen: FalseRate,
           split_chosen: float) -> tuple[str, ...]:
    chosen, target, notes = out.chosen, st.target, []
    needed = _EVENTS_AT_TARGET / target
    if not chosen.meets:
        notes.append(
            f"No setting tried keeps false events within {_num(target)} per minute on this "
            f"recording: the strictest ({_describe(st, chosen.full)}) still gives "
            f"{_num(false_chosen.per_min)} per minute, so it is suggested and the target was "
            "not reached.")
    elif not changed:
        notes.append(
            "The settings in the form already meet the target and no more sensitive setting "
            "does; nothing was changed.")
    elif _at_the_floor(st, chosen) and st.module_id == SCHMITT:
        notes.append(
            f"The most sensitive setting on its ladder ({_describe(st, chosen.full)}) already "
            "meets the target on this recording; this tool does not look past the ends of its "
            "ladders.")
    elif _at_the_floor(st, chosen):
        # CUSUM has two ladders: the lowest h at this k is the end of one of them only (a
        # smaller k, which did not meet the target, would be more sensitive still)
        notes.append(
            f"At {_LABELS['cusum_k']} {_value_text('cusum_k', chosen.full['cusum_k'])} the "
            f"lowest {_LABELS['cusum_h']} on the ladder, "
            f"{_value_text('cusum_h', chosen.full['cusum_h'])}, already meets the target on "
            "this recording; this tool does not look past the ends of its ladders, so a lower "
            "threshold was not tried.")
    wanted = _per_minute(target)
    # Whether the noise is enough for the limit is judged on the minutes counted, which leave
    # the guarded spans out, and the sentence says why they fall short: the recording holds too
    # little, the tool takes no more than `_MAX_BENCH_MIN`, or time was left out. Where time was
    # left out it is named beside either of the other two.
    bound = _num(upper95_per_min(0, st.minutes))
    left_out = f"{st.guarded_minutes:.1f} min"
    beside = f"lay within {_ms(OPPOSITE_GUARD_S)} of deep events and was left out"
    if st.minutes + st.guarded_minutes + 1e-9 < min(needed, _MAX_BENCH_MIN):
        also = f", and another {left_out} {beside}" if round(st.guarded_minutes, 1) > 0 else ""
        notes.append(
            f"The noise measured here is {st.minutes:.1f} min, shorter than the {needed:.1f} "
            f"min that {wanted} needs{also}. With no false event seen the rate could still be as "
            f"high as {bound} per minute (95 % bound), so read the false-event counts as rough.")
    elif needed > _MAX_BENCH_MIN:
        most = f"about {_MAX_BENCH_MIN:.0f} min is the most this tool takes"
        if round(st.minutes, 1) < _MAX_BENCH_MIN and round(st.guarded_minutes, 1) > 0:
            most += f", and {left_out} of what it took {beside}"
        notes.append(
            f"A limit of {wanted} needs about {needed:.0f} min of noise to resolve; "
            f"{st.minutes:.1f} min was measured ({most}), so no setting can be shown to be "
            f"below {bound} per minute.")
    elif round(st.minutes, 1) < round(needed, 1) and round(st.guarded_minutes, 1) > 0:
        notes.append(
            f"The noise counted here is {st.minutes:.1f} min, shorter than the {needed:.1f} "
            f"min that {wanted} needs, because another {left_out} {beside}. With no false "
            f"event seen the rate could still be as high as {bound} per minute (95 % bound), "
            "so read the false-event counts as rough.")
    if out.merge_raised_from is not None:
        gap = chosen.full["merge_gap_s"]
        notes.append(
            f"The merge gap was raised from {_ms(out.merge_raised_from)} to {_ms(gap)}: long "
            "events were coming back in pieces, and the larger gap joins them while the false "
            "events stay within the target and at most one point of the planted events is lost.")
        joined, total = out.joined
        if total and joined / total >= _JOINED_NOTED:
            notes.append(
                f"About {_num(100.0 * joined / total)} % of this recording's own events "
                f"({joined} of {total} found at these thresholds) are closer together than "
                f"{_ms(gap)}; a Merge gap of {_ms(gap)} joins them, which is right for the "
                "pieces of one event and wrong for separate events that close.")
    if st.noise_spread > _NOISE_SPREAD_NOTED:
        notes.append(
            f"The noise level differs between stretches of this recording, by a factor of "
            f"{_num(st.noise_spread)} from the quietest to the noisiest. The false events were "
            "counted stretch by stretch, each against its own noise level, whereas a Detect run "
            "uses one level for the whole recording, so on its noisier stretches it will fire "
            "more than counted here.")
    if split_chosen > _SPLIT_NOTED:
        remedy = ("A low-pass in the Preprocess tab, or a larger Merge gap, reduces splitting; "
                  "this tool does not change the Preprocess chain." if st.module_id == SCHMITT
                  else "A larger Merge gap on the Detection tab reduces splitting; this tool "
                       "leaves CUSUM's Merge gap as it is in the form.")
        notes.append(
            f"Events of 5 ms or longer still split into pieces in {split_chosen * 100:.0f} % of "
            f"cases at these settings. {remedy}")
    if (st.module_id == CUSUM and st.lowpass_spec is not None
            and chosen.full["cusum_k"] > st.now["cusum_k"] + 1e-9):
        notes.append(
            f"A low-pass at {_num(st.lowpass_spec[0])} Hz is on. It makes neighbouring samples "
            "alike, so slow wobbles of the noise last longer and CUSUM fires on them; that is "
            f"why the drift k rose from {_num(st.now['cusum_k'])} to "
            f"{_num(chosen.full['cusum_k'])}.")
    dropped = sorted(k for k in ("baseline", "exclude_regions") if k in st.request.detect_kwargs)
    if dropped:
        notes.append(
            "A precomputed baseline or excluded regions belong to the real trace, so they were "
            "not used on the noise measured here.")
    notes.append(_direction_note(st))
    share = st.guarded_share
    guard = (f"Detections within {_ms(OPPOSITE_GUARD_S)} of the deepest events (the ones the "
             f"strictest setting finds, {_num(100.0 * share)} % of the recording) were left out, "
             "and that time is not in the minutes counted: beside a deep event a filter or "
             "smoother can make the trace overshoot the baseline, and that overshoot is not "
             "noise." if share > 0 else
             f"Detections within {_ms(OPPOSITE_GUARD_S)} of a deep event would have been left "
             "out (a filter or smoother can make the trace overshoot the baseline there), but "
             "the strictest setting finds no events in this recording, so nothing was.")
    notes.append(
        "False events were counted in the direction opposite to your events, on this recording "
        f"itself ({st.minutes:.1f} min). That assumes the noise is as likely to go one way as "
        "the other; real events in that direction are counted too, so a recording with events "
        f"both ways gets a stricter suggestion than it needs. {guard}")
    notes.append(_planted_caveat(st))
    return tuple(notes)


def _direction_note(st: _Study) -> str:
    """Which way the events were taken to run, and where that came from (always said: a
    reversed vote counts the real events as false ones, and the only symptom is a target that
    cannot be reached)."""
    way = "up" if st.polarity > 0 else "down"
    if st.direction_undetermined:
        return ("The direction of the events could not be measured on this recording because "
                "no events stood out to vote with; the direction the detector falls back on "
                f"(events running {way}) was used, and the planted-event table assumes it.")
    source = ("as the detector measured on this recording" if st.voted
              else "as the polarity Override says")
    return f"Events were taken to go {way}, {source}."


def _planted_caveat(st: _Study) -> str:
    through = ("went through the low-pass like the rest of the trace, but not through the "
               "amplifier's own filter or the other Preprocess stages"
               if st.lowpass_spec is not None else
               "did not go through the amplifier's own filter or the Preprocess stages")
    return (
        "The planted events are rectangular steps added to this recording's own noise. They "
        f"{through} the recording has had, so they are sharper than real events: ones close "
        "to or shorter than the recording's rise time are found more readily here than they "
        "would be in a real recording, and the shortest and shallowest cells of the table are "
        "the best case.")


def _at_the_floor(st: _Study, point: _Tried) -> bool:
    """Is `point` at the sensitive end of the ladder that was tried? Schmitt: the lowest start
    threshold. CUSUM: the lowest threshold h, at whatever drift k. The form's own value is a
    rung of the ladder tried, so a form below the fixed rungs moves the end with it."""
    if st.module_id == SCHMITT:
        return _same(point.full["k_in"], min(*_SCHMITT_K_LADDER, st.now["k_in"]))
    return _same(point.full["cusum_h"], min(*_CUSUM_H_LADDER, st.now["cusum_h"]))


def _ms(seconds: float) -> str:
    return "off" if seconds <= 0 else f"{_num(seconds * 1e3)} ms"


def _per_minute(rate: float) -> str:
    """'1 false event per minute', '3 false events per minute'."""
    return f"{_num(rate)} false event{'' if rate == 1 else 's'} per minute"


def _describe(st: _Study, full: Mapping[str, float]) -> str:
    """A setting in words, with the form's row labels and units."""
    return ", ".join(f"{_LABELS[k]} {_value_text(k, full[k])}" for k in st.keys)


def _value_text(key: str, value: float) -> str:
    """A setting's value with its unit; the CUSUM threshold's is spelt as the form spells it."""
    if key in _MS_KEYS:
        return _ms(value)
    return f"{_num(value)} σ·samples" if key == "cusum_h" else f"{_num(value)} sigma"


def summary_text(s: SettingsSuggestion) -> str:
    """The plain-text summary the dialog copies: the headline, the settings now and suggested,
    the false events of each, the planted events found, and the notes. Numbers are shown to
    three significant digits; times in milliseconds."""
    name = _DETECTOR_NAMES[s.module_id]
    lines = [
        f"Suggested settings for {s.recording} with the {name} detector.",
        f"False events allowed: {_num(s.target_false_per_min)} per minute. "
        f"Shortest event to keep: {_ms(s.shortest_dwell_s)}. Noise level (sigma): "
        f"{_num(s.sigma)} {s.units}. Seed: {s.seed}.",
        "",
        _headline(s),
        "",
        "Settings, now -> suggested:",
    ]
    for key in s.current:
        mark = "  (changed)" if key in s.changed else ""
        lines.append(f"  {_LABELS[key]}: {_value_text(key, s.current[key])} -> "
                     f"{_value_text(key, s.suggested[key])}{mark}")
    lines += ["", "False events per minute, counted on this recording's own noise:",
              f"  Now: {_false_text(s.false_current)}",
              f"  Suggested: {_false_text(s.false_suggested)}",
              "", "Planted events found, now -> suggested (percent found; found of planted):"]
    lines += _recall_lines(s)
    lines += [f"Events of 5 ms or longer split into pieces: now {_percent(s.split_long_current)}, "
              f"suggested {_percent(s.split_long_suggested)}."]
    if s.notes:
        lines += ["", "Notes:"] + [f"  - {note}" for note in s.notes]
    return "\n".join(lines)


def _percent(fraction: float) -> str:
    return "none found" if not math.isfinite(fraction) else f"{_num(fraction * 100)} %"


def _false_text(rate: FalseRate) -> str:
    return (f"{rate.n_false} false events in {_num(rate.noise_minutes)} min, "
            f"{_num(rate.per_min)} per minute (under {_num(rate.upper95_per_min)} per minute "
            "at 95 %).")


def _headline(s: SettingsSuggestion) -> str:
    now, then = s.false_current, s.false_suggested
    meets = then.n_false <= math.floor(s.target_false_per_min * then.noise_minutes + 1e-9)
    settings = ", ".join(f"{_LABELS[k]} {_value_text(k, s.suggested[k])}" for k in s.suggested)
    if not meets:
        return (f"No setting tried keeps false events within {_num(s.target_false_per_min)} per "
                f"minute on this recording; the strictest, {settings}, still gives "
                f"{_num(then.per_min)} per minute.")
    if not s.changed:
        return (f"The settings in the form already meet {_per_minute(s.target_false_per_min)} "
                f"({then.n_false} in {_num(then.noise_minutes)} min of this recording's noise, "
                f"under {_num(then.upper95_per_min)} per minute at 95 %); nothing was changed.")
    return (f"Suggested for this recording: {settings}. Measured on {_num(then.noise_minutes)} "
            f"min of this recording's own noise: {then.n_false} false events (under "
            f"{_num(then.upper95_per_min)} per minute at 95 %), against {_num(now.per_min)} per "
            "minute with the settings now in the form.")


def _recall_lines(s: SettingsSuggestion) -> list[str]:
    """One line per depth: its cells across the dwells, 'now -> suggested' in percent."""
    dwells = list(dict.fromkeys(s.recall_current["dwell_s"]))
    lines = ["  depth (sigma / " + s.units + ") by dwell: "
             + "  ".join(f"{_num(d * 1e3)} ms" for d in dwells)]
    for depth_sigma in dict.fromkeys(s.recall_current["depth_sigma"]):
        cells = []
        for dwell in dwells:
            a = _cell(s.recall_current, dwell, depth_sigma)
            b = _cell(s.recall_suggested, dwell, depth_sigma)
            cells.append(f"{_cell_text(a)} -> {_cell_text(b)}")
        depth = float(_cell(s.recall_current, dwells[0], depth_sigma)["depth"])
        lines.append(f"  {_num(depth_sigma)} sigma / {_num(depth)} {s.units}:  "
                     + "  |  ".join(cells))
    return lines


def _cell(table: pd.DataFrame, dwell: float, depth_sigma: float) -> pd.Series:
    row = table[(table["dwell_s"] == dwell) & (table["depth_sigma"] == depth_sigma)]
    return row.iloc[0]


def _cell_text(row: pd.Series) -> str:
    found, planted = int(row["n_found"]), int(row["n_planted"])
    return f"{_num(100.0 * found / planted)} % ({found} of {planted})"
