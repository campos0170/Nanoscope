"""CUSUM EVENT DETECTION: find translocations with a sequential changepoint test.

READ THIS FIRST -- THIS IS NOT ``analysis.cusum``. :mod:`nanoscope.analysis.cusum`
is a LEVEL FITTER: it runs *inside* an event a detector already found and resolves
its sub-states. This module is a DETECTOR: it runs on the whole trace and decides
where the events are in the first place. Same statistic, opposite ends of the
pipeline; nothing here imports from there and nothing there imports from here.

WHAT IT IS. A one-sided sequential CUSUM (Page's test) for downward blockades, with
a state-dependent recovery test:

* **onset** -- a CUSUM of ``z - k`` against the open pore (reference level 0),
  firing when the statistic reaches ``h``. The onset SAMPLE is Page's changepoint
  estimate (the last time the statistic sat at zero), not the crossing sample, so a
  60-sample detection delay still returns the true first sample of the step.
* **recovery** -- a second CUSUM, of ``(event_level - z) - k``, i.e. the mirror test
  asking "has the trace come back to the open pore?" measured against the level the
  event was actually observed at. That level is estimated ONCE, over the detection
  delay window, and FROZEN for the event's whole life. Being referenced to the
  observed level rather than to an absolute threshold is what lets ONE ``(k, h)``
  close a 3-sigma and a 30-sigma event equally well, and it keeps a stepped event
  whole as long as its steps stay within ``k`` of the frozen level. What it does NOT
  do is track: a step that drops more than ``k`` below the frozen level reads as a
  recovery and ends the event -- see the note in `cusum_onset_recovery_regions`.
  Two opt-in settings, ``cusum_rejoin`` (keeps such a stepped event whole) and
  ``cusum_edges`` (where each region's first and last sample are placed), change
  that; both are off by default, and with both off this module is the algorithm
  described here, sample for sample.
* then **fixed temporal merging** and **minimum-duration filtering**, in that order.

Provenance stamps ``detector = "cusum_sequential"``. The Schmitt path stamps
``"schmitt_hysteresis"``; the two are directly comparable because everything below
the region-finding -- baseline, noise scale, merge rule, occupancy brake,
characterisation, flags -- is the SAME shared code, not a second copy of it.

WHERE THE ALGORITHM CAME FROM. Cell "23D. CUSUM EVENT SEGMENTER" of the owner's
``Paper1_ApoFerritin_SyntheticBenchmark_v8`` notebook (byte-identical in the v4.1,
v5 and v6 variants), whose own freeze record describes it as "one-sided sequential
CUSUM for downward blockade onset with state-dependent recovery CUSUM". The
defaults here, ``k = 0.75`` / ``h = 28``, are that notebook's exact-label calibrated
operating point on apo-ferritin at -600 mV (precision 0.854, recall 0.993, F1 0.918
at IoU >= 0.30, transferred unchanged to -500/-700 mV) -- the only point the
owner's own write-up reports as performing well, and the only one selected against
exact ground truth rather than against weak labels. See ``PARAMETER_NOTES``.

THREE THINGS THE PORT DELIBERATELY CHANGED, and why each one is not optional:

1. **Sign.** The notebook hardcodes ``z = (median(x) - x)/sigma`` -- "blockades go
   down in the SIGNED current". That is false for the owner's own recordings: at
   -600 mV the open pore sits near -1000 pA, so a blockade that reduces |I| moves
   the SIGNED current UP. The notebook detector run verbatim on his own files finds
   ZERO events. This module runs on ``z = dev / noise`` with
   ``dev = polarity * (current - baseline)``, the app's universal in-event
   direction, so it works at either bias sign and on enhancement data for free.
2. **Baseline and noise scale.** The notebook takes a scalar median and its own
   1.4826*MAD, computed inside the detector, over the whole array. This module
   takes the shared ``baseline.characterisation_baseline`` (which may be a full
   length array) and ``filters.noise_rms`` on the residual -- the same two numbers
   the Schmitt and ML paths use. Without that, the same event reports a different
   depth depending on which detector found it; that defect is documented at
   ``ml_modules.py`` and cost 67.69 pA vs 32.04 pA on one real event. It also means
   ``k = 0.75 sigma`` is the SAME sigma the table's ``snr`` column is divided by.
3. **NaN.** The notebook's guard catches a NaN only if it happens to poison the
   median; otherwise NaN propagates into the statistic, every ``>= h`` and ``<= 0``
   comparison goes False, and the state machine STALLS SILENTLY -- it stops
   detecting from that sample to the end of the trace and reports nothing wrong.
   This module refuses at the door through ``detect._check_finite``, exactly as
   ``detect_events`` does.

WHAT HAPPENS TO A TRACE THAT BEGINS MID-EVENT, because the received answer ("the
onset test sees a change, so it cannot see an event that has already started") is
only half right and the half it gets wrong matters. The statistic starts at zero and
``z`` is ALREADY positive at sample 0, so it accumulates from the first sample and
fires with Page's candidate at 0. [MEASURED] a 4001-sample leading event in a 20,000
sample trace comes back as exactly ``(0, 4000)``, flagged ``clipped_by_boundary`` and
NOT accepted -- which is the right answer, because its true onset is outside the
array and its dwell is only a lower bound. The blind spot opens ONLY when the
depressed level is a big enough fraction of the trace to move the BASELINE (in the
notebook, the whole-array median it takes internally); ``z`` is then near zero
throughout and there is genuinely nothing to see. That is a property of the baseline
estimate, not of the test -- which is one more reason this port uses the shared
characterisation baseline instead of a median computed inside the detector.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, NamedTuple, Sequence

import numpy as np
import pandas as pd

from .baseline import BaselineConfig, characterisation_baseline, require_polarity
from .cancel import CancelFlag, check_cancelled, propagate_cancel
from .characterize import characterize
from .detect import (
    MARGINAL_MERGE_OCCUPANCY,
    MIN_MERGE_OCCUPANCY,
    _analysed,
    _as_baseline,
    _check_finite,
    _exclusion_samples,
    _kept_samples,
    _validate_detection_timing,
    _unmeasurable_noise_message,
    _on_one_value,
    detect_polarity,
    follow_measured_direction,
    forced_polarity_warning,
    recording_direction_warning,
    gap_window_samples,
    group_starts_by_gap,
    split_low_occupancy_groups,
)
from .events import empty_df, n_clipped_boundary, span_provenance
from .filters import lowpass, measure_rise_time, noise_rms
from .measurement_quality import build_measurement_quality

try:  # pragma: no cover - packaging detail
    from importlib.metadata import version as _pkg_version

    _VERSION = _pkg_version("nanoscope")
except Exception:  # pragma: no cover
    _VERSION = "unknown"

__all__ = [
    "detect_events_cusum",
    "cusum_onset_recovery_regions",
    "CusumRegions",
    "CUSUM_EDGES",
    "CUSUM_LEVEL_FLOOR_OFFSET",
    "END_RULES",
    "START_RULES",
    "DEFAULT_CUSUM_K",
    "DEFAULT_CUSUM_H",
    "DEFAULT_CUSUM_MERGE_GAP_S",
    "DEFAULT_CUSUM_MIN_DWELL_S",
    "OPPOSITE_GUARD_S",
    "PARAMETER_NOTES",
]


# ---------------------------------------------------------------------------
# the calibrated operating point
# ---------------------------------------------------------------------------
#: Drift/slack of the sequential test, in units of the MAD noise sigma. NOT pA, and
#: not a multiple of anything measured at runtime: it is a fixed standardized
#: constant chosen by grid search. An excursion shallower than ``k`` sigma can never
#: grow the statistic, so ``k`` is the depth floor of the whole detector.
DEFAULT_CUSUM_K = 0.75

#: Decision threshold of the sequential test, also in sigma-units of accumulated
#: evidence. The detection delay for an event of depth ``d`` sigma is roughly
#: ``h / (d - k)`` samples -- 6 samples for a 5-sigma event at these defaults -- and
#: the onset ESTIMATE is corrected for it, so a large ``h`` costs latency and
#: closing accuracy, not onset accuracy.
#:
#: Chosen by grid-search F1, NOT by an average-run-length design. There is no ARL
#: target anywhere in the source notebooks; do not describe it as one.
DEFAULT_CUSUM_H = 28.0

#: 0.50 ms at the owner's 50 kHz -- ``CUSUM_MERGE_GAP_MS`` in the notebook. An order
#: of magnitude wider than the 0.06 ms his Schmitt/hysteresis weak-labeller uses on
#: the host-guest and Zn/Cu series, because apo-ferritin events are 10-30 ms and
#: recross far more.
DEFAULT_CUSUM_MERGE_GAP_S = 5e-4

#: 1.00 ms -- ``CUSUM_MAIN_MIN_EVENT_MS``. The notebook also carries a 0.10 ms
#: "native" variant, but only as a sensitivity REPORT; the primary analysis is 1 ms.
DEFAULT_CUSUM_MIN_DWELL_S = 1e-3

#: The event-level floor: the frozen recovery reference is never allowed below
#: ``k + CUSUM_LEVEL_FLOOR_OFFSET``.
#:
#: LOAD-BEARING, and the one magic number in the algorithm. The recovery statistic
#: accumulates ``(event_level - z) - k`` per sample, so once the trace is back at the
#: open pore (``z ~ 0``) its drift is ``event_level - k`` and the event needs
#: ``h / (event_level - k)`` samples to close.
#:
#: WHEN THE FLOOR BINDS, exactly. The onset statistic is zero at ``start-1`` and never
#: resets before it crosses, so ``count * (event_level - k) = g_crossing >= h`` -- i.e.
#: ``event_level >= k + h/count``, and the raw level is STRICTLY above ``k`` however
#: bad the estimate is. So the floor binds precisely when the detection delay exceeds
#: ``h / 0.25 = 4h`` samples, which is the shallow-event regime (an event only ``k +
#: epsilon`` deep takes forever to trigger and is then estimated at ``k + epsilon``).
#: There the recovery drift ``h/count`` is arbitrarily small and the closing latency
#: ``h / (h/count) = count`` samples is unbounded: a 60-sample-delay event needs
#: another 60 samples to close, a 600-sample-delay event another 600. The floor caps
#: that latency at ``h / 0.25 = 4h`` samples -- 24 at ``h = 6``, 112 at ``h = 28``.
#:
#: The failure it prevents is therefore not "the drift is negative" (it cannot be) but
#: "the trace runs out before the recovery arrives": measured, a 10,000-sample /
#: 0.6-sigma event at ``k = 0.5, h = 6`` closes at its true last sample with the floor
#: and RUNS TO THE END OF THE TRACE without it, whenever fewer than 60 samples remain.
#:
#: It is a bare literal in the source notebook with no comment. What it DOES is the
#: above; WHY 0.25 rather than 0.1 or 0.5 is not recorded anywhere and is not
#: reconstructible -- see ``PARAMETER_NOTES``.
CUSUM_LEVEL_FLOOR_OFFSET = 0.25

#: The rules for WHERE a region ENDS once the recovery test has fired. Every one of them
#: leaves the onset, the frozen level, the recovery decision and the sample the next scan
#: starts at exactly as they are, so the same firings are found whichever is chosen; only
#: the region's last sample moves, never earlier than Page's estimate and never past the
#: recovery crossing.
#:
#: * ``"page"`` -- the detector as specified and as shipped: Page's estimate for the
#:   recovery test, the last sample at which its statistic sat at zero.
#: * ``"half_level"`` -- Page's estimate, unless the trace is still beyond HALF the frozen
#:   level two or more samples after it. Then the end is the best single step from the
#:   event back to the open pore, judged against half the frozen level and searched
#:   between Page's estimate and the recovery crossing -- in practice the last sample
#:   still beyond half the frozen level. A one-sample difference (what a band-limited
#:   edge puts between the two definitions) is left alone, and with the detector's own
#:   low-pass on the two samples grow by half that filter's rise (``end_margin``).
#: * ``"half_own"`` -- ``"half_level"`` judged against half of the event's OWN level
#:   (`_own_level`: the median of the region from the onset crossing to Page's end)
#:   instead of half the frozen level. Behind an acquisition filter the frozen level of a
#:   deep event is a mean over its rising edge and comes out too shallow, so half of it is
#:   not the half-amplitude point. Same window, same guard.
END_RULES = ("page", "half_level", "half_own")

#: The rules for WHERE a region STARTS once the onset test has fired. The onset decision,
#: the onset crossing sample, the frozen level (still the mean from PAGE'S start to the
#: crossing), the recovery decision and the sample the next scan starts at are the same
#: under every rule, so the same firings are found; only the region's first sample moves,
#: never earlier than Page's estimate and never later than the onset crossing.
#:
#: * ``"page"`` -- the detector as specified and as shipped: Page's estimate for the onset
#:   test, the sample after the last one at which the statistic sat at zero. That is the
#:   first sample deeper than ``k`` of the run that led to the crossing: the foot of a
#:   band-limited edge, or the first sample of a noise excursion that happened to precede
#:   the event.
#: * ``"half_level"`` -- Page's estimate, unless the best single step from the open pore
#:   INTO the event, judged against half the frozen level and searched between Page's
#:   estimate and the onset crossing, lies two or more samples later. Then the region
#:   starts at that step: in practice the first sample beyond half the frozen level. The
#:   mirror of the end rule of the same name, with the same guard and the same allowance
#:   for the detector's own low-pass.
#: * ``"half_own"`` -- ``"half_level"`` judged against half of the event's own level
#:   (`_own_level`) instead of half the frozen level. An event that begins with a shallow
#:   lead-in has a frozen level that is mostly the lead-in's, so half of it keeps the
#:   lead-in; half of the event's own level cuts it off.
START_RULES = ("page", "half_level", "half_own")

#: What ``cusum_edges`` accepts on `detect_events_cusum`: ``"classic"`` places BOTH edges by
#: ``"page"`` (the shipped detector), ``"half_level"`` and ``"half_own"`` place both by that
#: rule. A different rule at each end stays reachable only through the core's own
#: parameters (`cusum_onset_recovery_regions`), not through the detector.
CUSUM_EDGES = ("classic", "half_level", "half_own")
_EDGE_RULE = {"classic": "page", "half_level": "half_level", "half_own": "half_own"}

#: `_own_level` falls back to the frozen level when the region holds fewer samples than
#: this between the onset crossing and Page's end: a median of two or three samples, some
#: of them on an edge, is no better than the frozen mean.
_OWN_LEVEL_MIN_SAMPLES = 5

#: ``"half_level"`` and ``"half_own"`` keep Page's estimate unless the half-level step lies
#: at least this many samples from it. One sample is what separates "within ``k`` of the
#: level" from "beyond half of it" on the edge of a band-limited event, and that
#: difference is a convention, not an error.
_HALF_LEVEL_MIN_MOVE = 2

#: Guard, in seconds, around every KEPT true-direction region -- the ones that become
#: rows -- when the run counts its own opposite-direction detections
#: (`_opposite_direction_counts`). An opposite-direction region that overlaps a kept
#: region padded by this much on each side is attached to an event -- filter
#: overshoot beside the row -- and is left out of ``n_opposite_isolated``. 2 ms is
#: the pad `truth._event_free_trace` already uses to keep event edges out of its
#: noise pool.
#:
#: IT DOES NOT COVER A HIGH-PASSED TRACE. There the kept region holds only the ONSET
#: of an event, and the far edge of every event longer than about this guard fires
#: in the opposite direction well outside the pad. Measured through the CUSUM module
#: on clean one-way events of 3 to 8 ms over white noise (6 s at 50 kHz, default k
#: and h): no opposite region at all with High-pass off; with a 100 Hz High-pass, 27
#: of them beside 25 rows, 16 isolated. So on a high-passed trace
#: ``n_opposite_isolated`` is not a noise estimate, and `modules._build_warnings`
#: says so instead of blaming noise.
OPPOSITE_GUARD_S = 2e-3

#: Threshold handed to `detect_polarity` for the evidence record. The polarity
#: measurement is a property of the recording, not of the detector, so it uses the
#: app's usual 5-sigma coherent-excursion test rather than this detector's ``k``
#: (which is 0.75 sigma and would count noise as excursions). Same constant and same
#: reasoning as the ML path's ``_POLARITY_K``.
_POLARITY_K = 5.0

#: What is known -- and what is NOT known -- about the numbers above. Kept next to
#: them because a later re-tune must not silently inherit an operating point whose
#: provenance is this thin.
PARAMETER_NOTES: dict[str, str] = {
    "source": (
        "Exact-label calibration on apo-ferritin at -600 mV, 480 labelled events "
        "(precision 0.854, recall 0.993, F1 0.918 at IoU >= 0.30); transferred "
        "unchanged to -500/-700 mV."
    ),
    "alternatives": (
        "Two weak-label operating points also exist and are both WORSE: "
        "k=2.5/h=24 (F1 0.074, recall 0.039) and k=2.5/h=6 (F1 0.397). They were "
        "selected against Teacher weak labels, not ground truth."
    ),
    "not_recovered": (
        "The benchmark's own frozen CUSUM_FREEZE.json is on a Colab Drive path "
        "that is not on this machine, and every notebook has its CUSUM-section "
        "outputs cleared, so the printed 'Selected k / Selected h' is gone. These "
        "are the manuscript's numbers, not the freeze file's."
    ),
    "no_per_project_values": (
        "The host-guest, Zn2-insulin and Cu2-insulin projects NEVER ran this "
        "detector -- they use a Schmitt/hysteresis weak labeller. There are no "
        "per-project (k, h) values for them and none may be invented."
    ),
    "level_floor": (
        "The 0.25 in the event-level floor is uncommented in the source. Its "
        "effect is known (>= 0.25 sigma of recovery drift); the choice of "
        "magnitude is not recorded."
    ),
}


# ---------------------------------------------------------------------------
# the sequential core
# ---------------------------------------------------------------------------
#: Chunk size the vectorised scan starts at, and the ceiling it doubles up to.
#:
#: The recurrence is sequential per sample, so it is evaluated CHUNK AT A TIME with
#: the closed form ``g_i = S_i - min(S_0..S_i)`` (see `_scan_to_threshold`), which is
#: three numpy passes per chunk and no Python per-sample loop. The chunk starts small
#: and doubles because a scan usually stops early: restarting every scan at a 1 M
#: sample chunk would compute a megasample of statistic to find a crossing 40 samples
#: away, once per event. Doubling bounds the wasted work at ~2x the distance actually
#: scanned while keeping the number of Python iterations logarithmic.
#:
#: [MEASURED] on an 11.3 M-sample trace at 50 kHz (226 s, 2258 planted events, 15 pA
#: noise): the core is 0.23 s and the whole of `detect_events_cusum` is 1.09 s, the
#: rest of which is `characterize`. A per-sample Python loop over the same array is
#: three orders of magnitude slower and was never an option.
_SCAN_CHUNK_START = 1024
_SCAN_CHUNK_MAX = 1 << 20


class CusumRegions(NamedTuple):
    """What the sequential core found.

    Attributes:
        regions: ``(start, end)`` sample pairs, **INCLUSIVE at both ends** -- the
            notebook's convention, kept here so this function can be checked against
            it sample for sample. `detect_events_cusum` converts to the app's
            exclusive ends (``end + 1``) before anything else touches them; getting
            that wrong shortens every dwell by one sample.
        n_open_at_end: how many regions were closed by the END OF THE TRACE rather
            than by the recovery test. At most 1, since such a region terminates the
            scan. Reported, never dropped: `characterize` flags it
            ``clipped_by_boundary`` and de-accepts it, which is strictly better than
            the notebook (which keeps it silently, unmarked).
        n_rejoined: how many onset firings the core folded into the region before them
            (``rejoin=True`` only, else 0): the firing's first sample touched the
            previous region, so it CONTINUED that region instead of being appended. The
            number of onset firings is therefore ``len(regions) + n_rejoined``.
    """

    regions: list[tuple[int, int]]
    n_open_at_end: int
    n_rejoined: int = 0


def _scan_to_threshold(
    z: np.ndarray,
    start: int,
    h: float,
    sign: float,
    offset: float,
    cancel: CancelFlag | None,
) -> tuple[int, int]:
    """First crossing of a one-sided CUSUM over ``sign*z + offset``, from ``start``.

    Runs the recurrence

        g = max(0, g + sign*z[i] + offset),   g = 0 at ``start``

    and returns ``(crossing, candidate)``: the first ``i`` with ``g >= h``, and Page's
    changepoint estimate for it -- ``1 + (last index whose statistic was 0)``, which
    is the sample the excursion is estimated to have begun at. ``(-1, -1)`` if the
    statistic never reaches ``h`` before the end of the array.

    Both the onset and the recovery test are this same function; only the increment
    differs (``+z - k`` vs ``-z + level - k``), which is why it takes ``sign`` and
    ``offset`` rather than a pre-built increment array -- building one would mean an
    extra full-length temporary per event.

    VECTORISED, not a per-sample loop. With ``S_j`` the cumulative increment and
    ``S`` extended by a leading zero, the reset recurrence has the closed form
    ``g_i = S_i - min(S_0 .. S_i)``, and the candidate is the LAST index attaining
    that running minimum: both are ``np.minimum.accumulate`` /
    ``np.maximum.accumulate``. The running minimum is re-zeroed at each chunk
    boundary (only differences matter) so ``S`` cannot drift to a magnitude where
    float64 resolution approaches ``h`` on a multi-million-sample trace.
    """
    n = int(z.size)
    run_min = 0.0            # running min of the extended cumulative sum, renormalised to 0
    run_arg = int(start)     # ABSOLUTE sample index the running min was last attained at
    s_off = 0.0              # cumulative sum carried into this chunk, same renormalisation
    pos = int(start)
    width = _SCAN_CHUNK_START

    while pos < n:
        stop = min(n, pos + width)
        chunk = z[pos:stop]
        m = stop - pos

        # S[j] is the cumulative increment through absolute sample pos+j. The constant
        # part of the increment is accumulated analytically rather than materialised.
        s = np.cumsum(chunk)
        if sign < 0:
            np.negative(s, out=s)
        s += offset * np.arange(1, m + 1, dtype=np.float64)
        s += s_off

        run_mins = np.minimum.accumulate(s)
        np.minimum(run_mins, run_min, out=run_mins)
        g = s - run_mins

        # Positions attaining the running minimum are exactly where the statistic is 0,
        # i.e. where a candidate onset is (re)armed. Equality is exact: `run_mins` is
        # built from these very floats by minimum.accumulate, so no tolerance is needed.
        # The index written is the candidate itself (one PAST the zero sample), and the
        # filler is the carried candidate, which is <= every index in this chunk's
        # accumulate -- so maximum.accumulate yields "the most recent candidate".
        armed = np.where(s == run_mins, np.arange(pos + 1, stop + 1, dtype=np.int64), run_arg)
        last_arg = np.maximum.accumulate(armed)

        hits = np.flatnonzero(g >= h)
        if hits.size:
            j = int(hits[0])
            return pos + j, int(last_arg[j])

        base = float(run_mins[-1])
        s_off = float(s[-1]) - base
        run_min = 0.0
        run_arg = int(last_arg[-1])
        pos = stop
        width = min(width * 2, _SCAN_CHUNK_MAX)
        # One poll per chunk. A chunk is a handful of vectorised numpy calls that
        # cannot be interrupted from Python, so this is the finest granularity a
        # Cancel can achieve here -- and at the 1 M ceiling it is ~10 ms of work.
        check_cancelled(cancel)

    return -1, -1


def _own_level(z: np.ndarray, cross: int, end_page: int, level: float,
               level_floor: float) -> float:
    """The event's own level, for the ``"half_own"`` rule.

    The median of the region from the onset crossing to Page's end, floored like the
    frozen level. It is read only to place the two edges; the recovery test never sees
    it. With fewer than `_OWN_LEVEL_MIN_SAMPLES` samples there it is the frozen level,
    so a very short region is placed exactly as ``"half_level"`` places it.
    """
    body = z[cross:end_page + 1]
    if body.size < _OWN_LEVEL_MIN_SAMPLES:
        return level
    return max(float(np.median(body)), level_floor)


def _first_step_in(z: np.ndarray, start: int, cross: int, half: float) -> int:
    """First sample of the best single step from the open pore INTO the event.

    The mirror of `_last_step_back`. The step that maximises the Gaussian likelihood of
    "at the open pore before, at the event level from here on" is the ``r`` in
    ``[start, cross]`` that maximises the sum of ``half - z[j]`` over
    ``j = start .. r - 1``. ``r = start`` (an empty sum, worth 0) means nothing before
    the crossing reads as open pore, and ties go to the earlier ``r``, so a sample
    sitting exactly on ``half`` belongs to the event. The crossing sample itself is
    always inside: the search never returns a sample after it.
    """
    w = z[start:cross]
    if w.size == 0:
        return start
    gains = np.concatenate(([0.0], np.cumsum(half - w)))
    return start + int(np.argmax(gains))


def _place_start(z: np.ndarray, start_page: int, cross: int, ref_level: float,
                 least: int) -> int:
    """The first sample of a region under ``"half_level"`` or ``"half_own"``.

    ``start_page`` is what the shipped detector returns and ``ref_level`` the level the
    step is judged against (the frozen level, or the event's own). Nothing here is
    consulted by the state machine: the crossing, the frozen level and the recovery scan
    are already decided from ``start_page``. The step is taken only when it lies
    ``least`` or more samples after Page's estimate; either way the result is a sample
    in ``[start_page, cross]``.
    """
    r = _first_step_in(z, start_page, cross, 0.5 * ref_level)
    return r if r - start_page >= least else start_page


def _last_step_back(z: np.ndarray, lo: int, cross_off: int, half: float) -> int:
    """First sample of the best single step back to the open pore in ``[lo, cross_off]``.

    The step that maximises the Gaussian likelihood of "at the event level before, at
    the open pore from here on" is the ``r`` that maximises the sum of ``half - z[j]``
    over ``j = r .. cross_off``, ``half`` being midway between the two levels.
    ``r = cross_off + 1`` (an empty sum, worth 0) means the trace never came back above
    ``half`` for good, and ties go to the later ``r``, so a sample sitting exactly on
    ``half`` still belongs to the event.
    """
    w = z[lo:cross_off + 1]
    if w.size == 0:
        return cross_off + 1
    gains = np.append(np.cumsum((half - w)[::-1])[::-1], 0.0)
    return lo + gains.size - 1 - int(np.argmax(gains[::-1]))


def _place_end(z: np.ndarray, end_page: int, cross_off: int, ref_level: float,
               least: int) -> int:
    """The INCLUSIVE last sample of a region under ``"half_level"`` or ``"half_own"``.

    ``end_page`` is what the shipped detector returns. Nothing here is consulted by the
    state machine: the recovery crossing ``cross_off`` is already decided, and where the
    next onset scan starts does not depend on what this returns. The step is taken only
    when it lies ``least`` or more samples after Page's estimate; either way the result
    is a sample in ``[end_page, cross_off]``.
    """
    r = _last_step_back(z, end_page + 1, cross_off, 0.5 * ref_level)
    end = max(end_page, r - 1)
    return end if end - end_page >= least else end_page


def cusum_onset_recovery_regions(
    dev_sigma: np.ndarray,
    k: float,
    h: float,
    *,
    level_floor_offset: float = CUSUM_LEVEL_FLOOR_OFFSET,
    end_rule: str = "page",
    start_rule: str = "page",
    end_margin: float = 0.0,
    rejoin: bool = False,
    cancel: CancelFlag | None = None,
) -> CusumRegions:
    """The two-state sequential core: standardized deviation in, INCLUSIVE spans out.

    Args:
        dev_sigma: ``dev / noise`` -- the deviation in units of the noise sigma,
            POSITIVE INSIDE AN EVENT (the app's universal convention). This is the
            only place the notebook's sign flip lives; callers hand it ``dev``, not
            ``median - current``.
        k: Drift constant, in sigma. An excursion shallower than this is invisible.
        h: Decision threshold, in accumulated sigma.
        level_floor_offset: The event level is floored at ``k + this``; see
            :data:`CUSUM_LEVEL_FLOOR_OFFSET` for why removing it is fatal. Exposed
            so a test can remove it and watch the event run to the end of the trace,
            not because it is a knob anyone should turn.
        end_rule: Where the region's last sample is placed once the recovery test has
            fired, one of :data:`END_RULES` (anything else raises ``ValueError``);
            ``"page"`` is the shipped placement. It moves the END only: the onset, the
            frozen level, the recovery crossing and where the next scan starts are the
            same under every rule.
        start_rule: Where the region's first sample is placed once the onset test has
            fired, one of :data:`START_RULES` (anything else raises ``ValueError``);
            ``"page"`` is the shipped placement. It moves the START only, to a sample
            between Page's estimate and the onset crossing: the crossing, the frozen
            level (still taken from Page's estimate), the recovery crossing and where the
            next scan starts are the same under every rule, and so is the end.
        end_margin: The 10-90 % rise, in samples, of a low-pass the caller applied (0
            for none). ``"half_level"`` and ``"half_own"`` ask for half of it more
            before they move an edge; no other rule reads it.
        rejoin: ``False`` is the shipped scan. ``True`` resumes the onset scan where the
            return began and lets a piece that touches the region before it continue that
            region; see REJOINING below. It changes no decision of either test.
        cancel: Polled once per scan chunk.

    Returns:
        :class:`CusumRegions` -- inclusive ``(start, end)`` pairs, sorted and
        non-overlapping by construction (the machine cannot be in two events at once,
        and a fresh onset candidate is armed only after the previous event closes; with
        ``rejoin`` the core itself folds a piece that touches the region before it into
        that region, and counts it in ``n_rejoined``).

    THE STATE DEPENDENCE, precisely, because it is the part a well-meaning
    "improvement" breaks. At the instant onset fires -- and ONLY then -- the recovery
    reference is set to the MEAN of ``dev_sigma`` over ``[onset_estimate, crossing]``,
    i.e. over the detection delay, which for a deep event is a handful of samples. It
    is then FROZEN for the event's whole life; it is not a median, it is not
    re-estimated, and it does NOT track the trace.

    WHAT FREEZING BUYS, and what it costs, both measured rather than asserted --
    because the intuitive story ("a frozen deep reference keeps a shallow second level
    inside the same event") is the wrong way round and it is worth saying so here
    where someone will otherwise re-derive it.

    It buys two things. The criterion is DEPTH-RELATIVE, so one ``(k, h)`` closes a
    3-sigma and a 30-sigma event equally well where an absolute recovery threshold
    would need tuning per depth. And the whole closing rule is FIXED AT ONSET: the
    recovery latency ``h / (event_level - k)`` is known the moment the event starts,
    and the emitted boundary does not depend on what the event does afterwards.

    It costs multi-level events. The recovery statistic grows whenever the trace comes
    back to within ``k`` of the frozen level, so a step MORE than ``k`` shallower reads
    as a recovery and ends the event. [MEASURED] 50 samples at 6 sigma stepping to 5.0
    sigma for 400, at k=0.75/h=28: frozen returns ``[(500, 549), (662, 949)]`` while a
    running-mean variant returns ``[(500, 949)]`` -- the running mean decays toward the
    shallow level, its drift dies, and it keeps the event whole. Both answers are
    pinned in ``test_detect_cusum.py::test_t8_the_frozen_level_does_not_track_the_trace``.
    The frozen one is the owner's algorithm and ``merge_gap_s`` is the repair; do NOT
    "improve" it into a running mean, which is a different detector with a different
    calibration.

    REJOINING, the opt-in repair for that step (``rejoin=True``; ``cusum_rejoin`` on the
    detector), leaves the frozen level, the onset test and the recovery test exactly as
    they are. It changes only where the scan resumes and whether a piece that touches the
    region before it is kept apart from it. The shipped scan resumes at ``cross_off + 1``
    once a region has closed, so the samples spent confirming a "return" that was only a
    step to a shallower level are never offered to the onset test, and the rest of the
    blockade comes out late as a second region, or is lost. With ``rejoin`` the scan
    resumes at Page's end plus one, where the return began, and a piece whose first
    sample is on or before the sample after the previous region's last one CONTINUES that
    region instead of being appended: T8's trace above comes back as ``[(500, 949)]``,
    whatever the merge step does afterwards. Neither ``rejoin`` nor the edge rules are in
    the owner's notebook; with both at their defaults this function is the algorithm
    above, sample for sample.

    THE PRICE OF FREEZING IT, measured, because it is what ``merge_gap_s`` is for. The
    level is a mean of ``count = ceil(h/(depth-k))`` samples, so its standard error is
    ``1/sqrt(count)`` sigma -- and for a DEEP event that count is tiny (2 samples at
    depth 20 sigma with the default ``h = 28``). The recovery drift inside the event is
    then ``level_error - k``, which turns positive whenever the level is overestimated
    by more than ``k``, and the event closes early and is emitted as two fragments.
    On 15 pA Gaussian noise: 4 % of 20-sigma/1.5 ms events split, 3 % of 8-sigma and
    5-sigma/10 ms events, 0 % of 3-sigma/10 ms events (whose 12-sample window estimates
    the level well). This is a property of the algorithm as the owner specified it --
    the spec is explicit that there is no minimum-sample requirement and no
    re-estimation -- and the 0.5 ms ``merge_gap_s`` default is what stitches the
    fragments back together. Do not "fix" it by widening the window here; that changes
    the detector.
    """
    z = np.asarray(dev_sigma, dtype=np.float64)
    if z.ndim != 1:
        raise ValueError(f"dev_sigma must be 1-D, got shape {z.shape}")
    k = float(k)
    h = float(h)
    if not np.isfinite(k) or k <= 0:
        raise ValueError(
            f"cusum_k must be finite and positive, got {k!r}. It is the drift of a "
            "one-sided test; at k <= 0 the statistic grows on pure noise and the "
            "detector fires everywhere."
        )
    if not np.isfinite(h) or h <= 0:
        raise ValueError(
            f"cusum_h must be finite and positive, got {h!r}. It is the evidence "
            "required to declare an event; at h <= 0 every sample declares one."
        )
    if end_rule not in END_RULES:
        raise ValueError(f"end_rule must be one of {END_RULES}, got {end_rule!r}")
    if start_rule not in START_RULES:
        raise ValueError(f"start_rule must be one of {START_RULES}, got {start_rule!r}")
    end_margin = float(end_margin)
    if not np.isfinite(end_margin) or end_margin < 0:
        raise ValueError(f"end_margin must be finite and not negative, got {end_margin!r}")

    n = int(z.size)
    regions: list[tuple[int, int]] = []
    n_open_at_end = 0
    n_rejoined = 0
    level_floor = k + float(level_floor_offset)
    place_start = start_rule != "page"
    place_end = end_rule != "page"
    wants_own = "half_own" in (start_rule, end_rule)
    # An edge moves only when the half-level step lies at least this many samples from
    # Page's estimate (`_HALF_LEVEL_MIN_MOVE`), half of the low-pass's rise more.
    least = _HALF_LEVEL_MIN_MOVE + int(np.ceil(0.5 * end_margin))

    i = 0
    while i < n:
        # -- onset: CUSUM of (z - k) against the open pore ------------------
        cross, candidate = _scan_to_threshold(z, i, h, +1.0, -k, cancel)
        if cross < 0:
            break
        start = min(max(candidate, 0), cross)

        # -- freeze the recovery reference over the detection delay ---------
        level = float(z[start:cross + 1].mean())
        level = max(level, level_floor)

        # -- recovery: CUSUM of ((level - z) - k), from the sample after the
        #    crossing (the crossing sample itself is consumed by the firing) --
        cross_off, candidate_off = _scan_to_threshold(z, cross + 1, h, -1.0, level - k, cancel)
        if cross_off < 0:
            # No recovery before the array ends. The notebook emits the open event
            # ending at the last sample and so do we -- the event is real signal and
            # dropping it would hide a clog. Downstream, `characterize`'s clip_bounds
            # rule flags it clipped_by_boundary and de-accepts it. Only its start can
            # be placed; its end is the end of the trace.
            first = start
            if place_start:
                ref = level
                if start_rule == "half_own":
                    ref = _own_level(z, cross, n - 1, level, level_floor)
                first = _place_start(z, start, cross, ref, least)
            if rejoin and regions and first <= regions[-1][1] + 1:
                regions[-1] = (regions[-1][0], n - 1)     # the open piece continues it
                n_rejoined += 1
            else:
                regions.append((first, n - 1))
            n_open_at_end += 1
            break

        end = max(start, candidate_off - 1)      # INCLUSIVE (Page's end)
        end_page = end
        first = start
        if place_start or place_end:
            # Both edges are placed from Page's two estimates, which are final by now;
            # neither placement reads the other's result.
            own = _own_level(z, cross, end_page, level, level_floor) if wants_own else level
            if place_start:
                ref = own if start_rule == "half_own" else level
                first = _place_start(z, start, cross, ref, least)
            if place_end:
                ref = own if end_rule == "half_own" else level
                end = _place_end(z, end_page, cross_off, ref, least)
        if rejoin:
            # Resume where the return began, and let a piece that starts on or before the
            # sample after the previous region's end continue that region.
            if regions and first <= regions[-1][1] + 1:
                regions[-1] = (regions[-1][0], max(regions[-1][1], end))
                n_rejoined += 1
            else:
                regions.append((first, end))
            i = end_page + 1
        else:
            regions.append((first, end))
            i = cross_off + 1

    return CusumRegions(regions, n_open_at_end, n_rejoined)


# ---------------------------------------------------------------------------
# the run's own opposite-direction count
# ---------------------------------------------------------------------------
def _opposite_direction_counts(
    z: np.ndarray,
    k: float,
    h: float,
    *,
    fs: float,
    merge_gap_s: float | None,
    min_samples: int,
    ex: Sequence[tuple[int, int]],
    forward_starts: np.ndarray,
    forward_ends: np.ndarray,
    cancel: CancelFlag | None,
    end_rule: str = "page",
    start_rule: str = "page",
    end_margin: float = 0.0,
    rejoin: bool = False,
) -> dict[str, Any]:
    """Count what the same finder and gates report in the OPPOSITE direction.

    ``z`` is the run's own standardized deviation, so the baseline, the noise sigma,
    ``k``, ``h`` and the level floor are exactly the ones the true-direction pass
    used, and so are the finder's edge rules and its rejoin (``end_rule``,
    ``start_rule``, ``end_margin``, ``rejoin``: the same finder, not a stricter or a
    looser one). IT IS CONSUMED: its sign is flipped IN PLACE here (a full-length
    float64 copy is 90 MB on an 11.3 M-sample trace), so the caller must own the array
    and must not read it afterwards. The flip lives inside this function, not at the
    call site, so that everything the opposite pass does to the run is in ONE place:
    a test that replaces this function runs the detector with the whole pass
    removed, the flip included, and compares the rows.

    The regions then go through the same three gates in the same order -- merge,
    minimum duration in samples, exclusion -- and are only COUNTED: nothing here is
    characterised, no row is written, and no number the event table carries is read
    or changed.

    THE GATES ARE REPEATED HERE, NOT SHARED with `detect_events_cusum`, on purpose:
    extracting them would have meant editing the arithmetic that produces the event
    table. `tests/analysis/test_cusum_opposite_direction.py` holds the two copies
    together by checking that this count on a trace equals ``n_events`` on the
    mirrored trace.

    ``forward_starts`` / ``forward_ends`` are the KEPT true-direction regions, in app
    coordinates (end exclusive): what the forward path had left after its own merge,
    minimum duration and exclusion, i.e. the regions that become rows. They are read
    here, never recomputed.

    Returns the four provenance keys:

    * ``n_opposite_events`` -- regions left after the gates; comparable with
      ``n_events``.
    * ``n_opposite_isolated`` -- those that do not overlap any KEPT true-direction
      region padded by `OPPOSITE_GUARD_S` on each side. A lobe attached to a row is
      therefore not counted, however long it lasts, as long as it starts inside the
      pad after the row or ends inside the pad before it. The anchor is the kept
      regions and NOT the raw firings on purpose: a short noise firing that the
      minimum duration later rejects would otherwise blank 4 ms around itself, and
      the count would fall exactly when noise fires densely.
    * ``n_opposite_reference`` -- how many kept true-direction regions there were,
      frozen here. It is the number the isolated count is read against, and it does
      not follow the table: a later merge, hand edit or re-measure changes
      ``n_events`` and leaves this alone.
    * ``opposite_guard_s`` -- that pad, so a reader knows what "isolated" meant.

    WHAT THE COUNT IS NOT. It is a count, never a rate, and it gates nothing. Where
    events really run both ways it counts real events, so it is an upper bound on
    the noise firings, not a measurement of them. It also inherits three biases:
    the masked baseline masks event-side excursions only; ``z`` is not re-centred,
    so a baseline offset raises one direction's effective ``k`` and lowers the
    other's; and a true-direction noise firing next to a real event merges into it
    while an opposite one cannot.

    NOT A NOISE ESTIMATE ON A HIGH-PASSED TRACE. The guard does not cover that case.
    A high-pass turns the far edge of every event longer than about the guard into
    an excursion the other way, and the kept region there holds only the event's
    onset, so that excursion is far outside the pad and is counted as isolated --
    once per real event, on a recording with no noise firing at all (see
    `OPPOSITE_GUARD_S` for the measurement). This function cannot see how its input
    was conditioned; `modules._build_warnings` reads ``hp_enabled`` from the run's
    provenance and words the advisory accordingly.

    AT VERY LOW ``h`` THE ISOLATED COUNT COLLAPSES. Once the kept rows are dense
    their pads cover most of the trace, so few opposite regions are isolated although
    there are as many of them as rows (measured on 10 s of noise only, 30% pink,
    5 kHz low-pass, minimum dwell 0.1 ms, k 0.5 / h 3: 3352 opposite regions against
    3397 rows, 114 isolated). That is why ``n_opposite_events`` is stamped beside it
    and the advisory has a second trigger on it.

    COST. One more pass of the sequential core, which costs about 40 microseconds
    per firing. At the default ``k`` and ``h`` that is 0.1 to 0.2 s on 5,000,000
    samples. Where noise fires densely -- very low ``h`` -- the core is most of the
    run, so the run can take up to about twice as long (one measurement on a busy
    machine, 5,000,000 samples of noise at k 0.3 / h 1, 409,455 firings: 25.7 s
    without this pass, 41.6 s with it). The cost is linear in the number of
    firings; nothing here is quadratic.
    """
    # The one write this pass makes to anything the run owns: the sign of ``z``.
    np.negative(z, out=z)
    # The same finder means the same placement rules and the same rejoin. The keywords
    # are passed only when one is in force, so the shipped call is the one it always was.
    extra: dict[str, Any] = {}
    if end_rule != "page" or start_rule != "page" or rejoin:
        extra = {
            "end_rule": end_rule, "start_rule": start_rule,
            "end_margin": end_margin, "rejoin": rejoin,
        }
    found = cusum_onset_recovery_regions(z, k, h, cancel=cancel, **extra)
    s = np.asarray([a for a, _ in found.regions], dtype=np.int64)
    e = np.asarray([b + 1 for _, b in found.regions], dtype=np.int64)
    # Two int64 arrays hold everything the gates need; the list of tuples is not
    # read again, and at dense firing it is the larger of the two.
    del found
    if merge_gap_s is not None and s.size > 1:
        g = group_starts_by_gap(s, e, gap_window_samples(merge_gap_s, fs))
        g, _refused, _marginal = split_low_occupancy_groups(s, e, g)
        s, e = s[g], e[np.concatenate((g[1:], [True]))]
    keep = (e - s) >= min_samples
    s, e = s[keep], e[keep]
    for i0, i1 in ex:
        keep = ~((s < i1) & (e > i0))
        s, e = s[keep], e[keep]
    n_events = int(s.size)
    n_isolated = n_events
    f0 = np.asarray(forward_starts, dtype=np.int64)
    f1 = np.asarray(forward_ends, dtype=np.int64)
    n_reference = int(f0.size)
    if n_events and n_reference:
        pad = int(round(OPPOSITE_GUARD_S * fs))
        # The kept regions are sorted by start, so the padded starts are sorted; the
        # padded ends are made non-decreasing so "any kept region starting before
        # this one ends reaches past its start" is one lookup.
        f0 = f0 - pad
        f1 = np.maximum.accumulate(f1 + pad)
        j = np.searchsorted(f0, e, side="left")
        near = (j > 0) & (f1[np.maximum(j - 1, 0)] > s)
        n_isolated = int((~near).sum())
    return {
        "n_opposite_events": n_events,
        "n_opposite_isolated": n_isolated,
        "n_opposite_reference": n_reference,
        "opposite_guard_s": OPPOSITE_GUARD_S,
    }


# ---------------------------------------------------------------------------
# the app-facing detector
# ---------------------------------------------------------------------------
@propagate_cancel
def detect_events_cusum(
    signal: np.ndarray,
    fs: float,
    *,
    polarity: int | None = None,
    cusum_k: float = DEFAULT_CUSUM_K,
    cusum_h: float = DEFAULT_CUSUM_H,
    cusum_edges: str = "classic",
    cusum_rejoin: bool = False,
    min_dwell_s: float = DEFAULT_CUSUM_MIN_DWELL_S,
    max_dwell_s: float | None = None,
    baseline: np.ndarray | float | None = None,
    baseline_config: BaselineConfig | None = None,
    baseline_param_source: str = "default",
    filter_cutoff_hz: float | None = None,
    filter_order: int = 8,
    filter_kind: str = "bessel",
    merge_gap_s: float | None = DEFAULT_CUSUM_MERGE_GAP_S,
    exclude_regions: Sequence[tuple[float, float]] | None = None,
    pore_id: str = "",
    recording: str = "",
    units: str = "pA",
    zero_level: float = 0.0,
    cancel: CancelFlag | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Find translocation events with a sequential CUSUM test and characterise them.

    Same contract as `detect.detect_events` -- ``(20-column events.SCHEMA frame,
    provenance dict)`` -- and the same baseline, noise, polarity, merge, exclusion,
    characterisation and flag machinery. Only the region-finding differs. See the
    module docstring for what the algorithm is and for the three deliberate
    departures from the source notebook.

    Args:
        signal: Current trace samples (1-D); upcast to float64 internally.
        fs: Sample rate in Hz.
        polarity: +1 or -1 making ``dev = polarity*(current-baseline)`` positive in
            events. ``None`` measures it from the data. Anything else is REFUSED --
            it is a direction, not a gain (`baseline.require_polarity`). This matters
            more here than on the Schmitt path: the notebook this came from assumed a
            direction, and the assumption is wrong for the owner's own recordings.
        cusum_k: Drift, in units of the noise sigma. See :data:`DEFAULT_CUSUM_K`.
        cusum_h: Decision threshold. See :data:`DEFAULT_CUSUM_H`.
        cusum_edges: Where each region's first and last sample are placed, one rule for
            BOTH edges (:data:`CUSUM_EDGES`; anything else raises ``ValueError``).
            ``"classic"`` is the default and the shipped placement, Page's estimate for
            each test. ``"half_level"`` and ``"half_own"`` move an edge to the best
            single step between the open pore and the event when that step lies two or
            more samples later than Page's estimate (half of the rise of this
            detector's own low-pass more when ``filter_cutoff_hz`` is set), judged
            against half the frozen level or half the event's own level
            (:data:`START_RULES`, :data:`END_RULES`).
            They change no firing, only the regions the merge and the minimum duration
            then act on, so ``n_merged``, ``n_rejected_short`` and ``n_events`` can
            differ. ``"half_level"`` without ``cusum_rejoin`` relies on the merge step to
            join the two pieces of a stepped blockade, and repairs a step only while the
            second level stays above half of the first when ``h`` is large.
            ``"half_own"`` gives the most exact edges on spikes and slow onsets, and cuts
            a shallow lead-in off an event that begins with one. A value other than
            ``"classic"`` is stamped as ``cusum_edges``; the shipped run stamps nothing
            new.
        cusum_rejoin: ``False`` is the shipped scan. ``True`` resumes the onset scan where
            a region's return began and lets a piece that touches the region before it
            continue that region, which keeps a blockade that steps to a shallower level
            whole whatever the merge gap (see REJOINING in
            `cusum_onset_recovery_regions`). [MEASURED] on synthetic blockades: a
            12-sigma blockade that steps to 60 % of its depth comes back as one row of
            the right dwell in 1 of 400 events as shipped at k 2 / h 160 and in all 400
            with rejoin. Single-level events are mostly left as they are (band-limited
            events of 10 sigma and deeper: 99 % or more of the rows are the same rows
            with it on; 94 % at 4 sigma with k 0.75 / h 28). Where the shipped scan cut
            a single-level event short, rejoin brings the rest back: for unfiltered
            square events of 10 sigma at k 0.75 / h 28, 81 % of the rows are the same
            rows and the share that comes out right rises from 86 % to 97 %. A slowly
            returning tail is FOLLOWED, so those regions run long: with a 1 ms
            exponential return after a 10-sigma event at k 2 / h 28, 42 % of events come
            out right as shipped and 7 % with rejoin alone. When on, ``cusum_rejoin``
            and ``n_cusum_rejoined`` are stamped; the shipped run stamps nothing new.
        min_dwell_s: Events shorter than this are dropped, AFTER the merge.
        max_dwell_s: Events longer than this are kept, flagged and de-accepted by
            `characterize` -- never dropped. This is the app's answer to the
            notebook's total absence of a maximum event length; a pore that clogs
            produces one enormous region there, silently.
        baseline: Precomputed baseline, or ``None`` to measure it through the shared
            `baseline.characterisation_baseline`. Passing an array bypasses the
            estimator, so no ``baseline_fingerprint`` is stamped.
        baseline_config: The shared estimator configuration -- the SAME object the
            Schmitt and ML paths take, so one recording yields one baseline whichever
            detector found the event.
        baseline_param_source: How those parameters were chosen (`baseline.PARAM_SOURCES`).
        filter_cutoff_hz: Optional pre-filter, applied before detection AND
            characterisation; events with ``dwell_s < 2*rise_s`` are marked
            ``filter_limited``.
        filter_order: Order of that low-pass (ignored by ``'gaussian'``).
        filter_kind: ``'bessel'`` | ``'butter'`` | ``'gaussian'``; all zero-phase.
        merge_gap_s: Merge events separated by less than this gap, through the SHARED
            gap rule and its occupancy brake. ``None`` disables merging.
        exclude_regions: ``[(t0,t1),...]`` seconds to ignore; the time is subtracted
            from ``analyzed_duration_s``, overlapping events are removed, and nothing in
            there has a say in the direction of an Auto run.
        pore_id: Physical pore identifier stamped into every row.
        recording: Source recording name stamped into every row.
        units: Signal units label.
        zero_level: Where zero current lies on `signal`: 0, except on a trace that
            Normalize has moved. dI/I0 is measured from there, and on Auto it tells a
            blockade from an event that raises the current. Stamped when it is not 0.
        cancel: Zero-arg predicate; ``None`` uses the ambient token, which is what
            makes a GUI-worker detection stoppable. Raises `cancel.OperationCancelled`.

    Returns:
        ``(df, provenance)``.

    THE AUDIT TRAIL BALANCES::

        n_cusum_firings
          - n_merged             (folded into a neighbour by merge_gap_s)
          - n_rejected_short     (shorter than min_dwell_s, applied AFTER the merge)
          - n_rejected_excluded  (overlapped an excluded region)
          == n_events

    in the order the gates are applied. Note there are only THREE rejection terms
    where the Schmitt path has four: this detector has no equivalent of
    ``n_rejected_below_enter``, because a region is only ever emitted once the
    statistic has already crossed ``h`` -- there is no such thing as a candidate that
    failed the test. ``n_clipped_boundary``, ``n_open_at_end``, ``n_merges_refused``
    and ``n_merges_marginal`` are deliberately NOT terms: none of them drops a row.
    `tests/analysis/test_detect_cusum_audit_trail.py` pins the identity.

    WITH ``cusum_rejoin`` ON the identity holds unchanged and ``n_cusum_firings`` is still
    its head: it counts the regions the core RETURNED, which are what the gates act on.
    The pieces the core folded into the region before them are counted apart, in
    ``n_cusum_rejoined``, so the number of onset firings is
    ``n_cusum_firings + n_cusum_rejoined``.

    THE RUN ALSO COUNTS ITS OWN OPPOSITE DIRECTION. After the gates above, the same
    finder runs once more on the sign-flipped deviation -- same baseline, sigma,
    ``k``, ``h`` and level floor -- and its regions pass the same merge, minimum
    duration and exclusion gates (`_opposite_direction_counts`). Four keys are
    stamped, on the empty-table path too:

    * ``n_opposite_events``    -- opposite-direction regions after the gates,
      comparable with ``n_events``.
    * ``n_opposite_isolated``  -- those not overlapping any KEPT true-direction
      region (after merge, minimum duration and exclusion: the regions that become
      rows) padded by ``opposite_guard_s`` on each side.
    * ``n_opposite_reference`` -- the number of those kept regions, frozen at
      detection time (0 on the empty-table path). The advisory reads the isolated
      count against THIS, not against ``n_events``, which follows later edits.
    * ``opposite_guard_s``     -- that pad (`OPPOSITE_GUARD_S`).

    They are NOT terms of the audit identity and they change no row: the pass only
    counts. It is a count, never a rate, and it gates nothing; where events really
    run both ways it counts real events. On a HIGH-PASSED trace it is not a noise
    estimate either: the far edge of each event also fires in the opposite direction
    there (see `OPPOSITE_GUARD_S`).

    WHAT IT COSTS. One more pass of the sequential core. At the default ``k`` and
    ``h`` that adds 0.1 to 0.2 s on 5,000,000 samples. The core costs about 40
    microseconds per firing, so where noise fires densely -- very low ``h`` -- it is
    most of the run, and the run can take up to about twice as long.

    Gotcha: ``analyzed_duration_s`` -- the denominator of every rate -- accounts for
    ``exclude_regions``, so it is the recorded duration only when nothing was excluded.
    """
    if fs is None:
        raise ValueError("fs is required; dwell is undefined without a sample rate")
    fs = float(fs)
    _validate_detection_timing(fs, min_dwell_s, max_dwell_s, merge_gap_s)
    # k and h are validated inside the core, where the recurrence they break lives.
    # Same gate as the Schmitt path for polarity, and for the same reason.
    if polarity is not None:
        require_polarity(polarity)
    if cusum_edges not in CUSUM_EDGES:
        raise ValueError(f"cusum_edges must be one of {CUSUM_EDGES}, got {cusum_edges!r}")
    edge_rule = _EDGE_RULE[cusum_edges]
    cusum_rejoin = bool(cusum_rejoin)

    check_cancelled(cancel)

    # -- optional pre-filter -------------------------------------------------
    if getattr(baseline_config, "open_pore_reference", None) is not None:
        from .reference_context import validate_open_pore_context
        validate_open_pore_context({"baseline_config": baseline_config},
                                  units=units, module_id="detect.cusum")
        if baseline is not None:
            raise ValueError("Choose a reproducible open-pore reference or a supplied baseline, not both.")
    filter_rise_s: float | None = None
    work = np.asarray(signal)
    if filter_cutoff_hz is not None:
        if not (0 < filter_cutoff_hz < fs / 2):
            raise ValueError(
                f"filter_cutoff_hz ({filter_cutoff_hz}) must be in (0, fs/2) = "
                f"(0, {fs / 2})"
            )
        work = lowpass(signal, fs, filter_cutoff_hz, order=filter_order, kind=filter_kind)
        filter_rise_s = float(
            measure_rise_time(fs, filter_cutoff_hz, order=filter_order, kind=filter_kind)
        )

    cur = np.asarray(work, dtype=np.float64)
    if cur.ndim != 1:
        raise ValueError(f"signal must be 1-D, got shape {cur.shape}")
    if cur.size == 0:
        raise ValueError("recording is empty")
    # THE DOOR. One NaN is enough to stall the sequential recurrence permanently and
    # silently (module docstring, departure 3), so it is refused here rather than
    # detected-around. Same helper as `detect_events`, not a copy of it.
    _check_finite(cur, "recording current")
    n = cur.size

    polarity_requested = polarity
    est_polarity = None if polarity is None else int(polarity)

    # -- excluded regions ----------------------------------------------------
    ex = _exclusion_samples(exclude_regions, n, fs)
    excluded_samples = sum(i1 - i0 for i0, i1 in ex)
    analyzed_duration_s = (n - excluded_samples) / fs
    if analyzed_duration_s <= 0:
        raise ValueError(
            "exclude_regions removes the entire recording; nothing left to analyse."
        )
    kept = _kept_samples(ex, n)

    # -- baseline: the SHARED estimator, never a local median ----------------
    check_cancelled(cancel)
    baseline_provided = baseline is not None
    baseline_prov: dict[str, Any] = {}
    baseline_warnings: tuple[str, ...] = ()
    vote: tuple[int, dict[str, Any]] | None = None    # `detect_polarity`'s, when already taken
    if baseline is None:
        # `work`, not `cur`: the door's whole-recording memo is keyed on array
        # identity and `cur` is a fresh object on every call. See the long note at
        # the same point in `detect.detect_events`.
        result = characterisation_baseline(
            work, fs, config=baseline_config, polarity=est_polarity,
            param_source=baseline_param_source,
        )
        if polarity is None:
            result, vote = follow_measured_direction(
                result, cur, work, fs, k=_POLARITY_K, config=baseline_config,
                param_source=baseline_param_source, cancel=cancel, zero=zero_level, kept=kept)
        base = _as_baseline(result.baseline, n)
        baseline_method = result.config.method
        baseline_prov = result.provenance()
        baseline_warnings = result.warnings
    else:
        base = _as_baseline(baseline, n)
        baseline_method = "provided"
    _check_finite(base, "baseline")

    from .preview_capture import publish_detection_trace
    publish_detection_trace(cur, base)

    resid = cur - base
    noise = float(noise_rms(resid))
    supplied = baseline_provided or bool(baseline_prov.get("baseline_reference_applied"))
    if not np.isfinite(noise) or noise <= 0:
        raise ValueError(_unmeasurable_noise_message(
            noise, "noise RMS", supplied_baseline=supplied and bool(np.any(cur != cur[0])),
            stepped=filter_cutoff_hz is None and _on_one_value(cur) is not None,
        ))

    # -- polarity ------------------------------------------------------------
    check_cancelled(cancel)
    measured_polarity, evidence = vote or detect_polarity(
        _analysed(cur, kept), _analysed(base, kept), k=_POLARITY_K, zero=zero_level)
    if polarity is None:
        polarity = measured_polarity
        polarity_source = "measured"
    else:
        polarity = int(polarity)
        polarity_source = "provided"

    polarity_warning = None
    if polarity_source == "provided":
        # The user's own instruction is not second-guessed, except against a direction the
        # recording says decisively (the same sentence `detect_events` writes).
        polarity_warning = forced_polarity_warning(
            evidence, polarity, None if supplied else _analysed(work, kept), fs, zero_level)
    if polarity_warning is None and evidence["verdict"] == "undetermined":
        polarity_warning = (
            "polarity is undetermined (no coherent excursions above threshold); "
            f"proceeding with polarity={polarity:+d}."
        )
    elif polarity_source == "provided":
        pass
    elif evidence.get("decided_by") == "recording":
        polarity_warning = recording_direction_warning(evidence)
    elif polarity_source == "measured" and evidence.get("decided_by") == "coherent_samples":
        polarity_warning = (
            f"polarity run vote was ambiguous ({evidence['n_down_runs']} down / "
            f"{evidence['n_up_runs']} up coherent runs) and the direction was taken "
            f"from the coherent signal mass instead (confidence "
            f"{evidence['confidence']:.2f}). If the direction is wrong, set "
            "Direction on the Detect tab or disable the smoothing filter."
        )
    elif (
        polarity_source == "measured"
        and "decided_by" in evidence
        and not evidence.get("corroborated_by_samples", False)
    ):
        polarity_warning = (
            f"polarity was measured at low confidence ({evidence['confidence']:.2f}); "
            f"proceeding with polarity={polarity:+d}. If the event count looks wrong, "
            "set Direction on the Detect tab."
        )

    # -- the standardized deviation the sequential test runs on --------------
    # THIS LINE IS THE PORT. The notebook computes (median - current)/MAD inside the
    # detector and thereby hardcodes "down is an event"; here the direction comes from
    # `polarity` and the scale is the app's own noise_rms -- so `cusum_k = 0.75` is
    # 0.75 of the very sigma the table's `snr` column is divided by, and the detector
    # works at either bias sign.
    # One temporary, not two: on an 11.3 M-sample float64 trace each full-length
    # intermediate is 90 MB, and `dev` on its own is never wanted here.
    z = resid * (polarity / noise)

    # Excluded regions are detected THROUGH, then overlapping events dropped -- the
    # Schmitt path's reasoning applies unchanged: zeroing them would truncate a
    # straddling event into a spurious short one ending exactly at the edge.

    # -- the sequential core -------------------------------------------------
    check_cancelled(cancel)
    # The edge rules and the rejoin are opt-in. Nothing is added to the call unless one
    # is in force, so the shipped run calls the core exactly as it always did, and the
    # opposite-direction pass below gets the same ones.
    core_kwargs: dict[str, Any] = {}
    if edge_rule != "page" or cusum_rejoin:
        core_kwargs = {
            "end_rule": edge_rule,
            "start_rule": edge_rule,
            "end_margin": 0.0 if filter_rise_s is None else float(filter_rise_s * fs),
            "rejoin": cusum_rejoin,
        }
    found = cusum_onset_recovery_regions(z, cusum_k, cusum_h, cancel=cancel, **core_kwargs)
    n_cusum_firings = len(found.regions)

    if n_cusum_firings:
        starts = np.asarray([s for s, _ in found.regions], dtype=np.int64)
        # INCLUSIVE -> EXCLUSIVE, once, here, at the boundary between the notebook's
        # convention and the app's (events.SCHEMA: end_idx is "one past the last
        # sample"). Everything below this line is in app coordinates.
        ends = np.asarray([e + 1 for _, e in found.regions], dtype=np.int64)
    else:
        starts = np.zeros(0, dtype=np.int64)
        ends = np.zeros(0, dtype=np.int64)

    # -- STEP 1: MERGE (before the duration gate -- the owner's stated order) --
    # The SHARED rule, not a second copy: `group_starts_by_gap` compares against the
    # group's running maximum end, and `split_low_occupancy_groups` refuses a group
    # that is mostly open pore. The gap ARITHMETIC is identical to the notebook's
    # (`next.start - prev.end_exclusive` is the same number as its
    # `s - e_inclusive - 1`), so this is the notebook's merge plus a brake it does
    # not have. The brake is kept rather than skipped because the pathology it exists
    # for is one spinbox away here too: 40 clean events spaced 8 ms apart merged at a
    # 10 ms window became ONE row of dwell 312.40 ms and depth 0.70 pA on the Schmitt
    # path, and nothing about a CUSUM region makes it immune.
    n_before_merge = int(starts.size)
    n_merges_refused = 0
    n_merges_marginal = 0
    refused_merge_occupancy: list[float] = []
    if merge_gap_s is not None and starts.size > 1:
        is_group_start = group_starts_by_gap(
            starts, ends, gap_window_samples(merge_gap_s, fs)
        )
        is_group_start, refused, marginal = split_low_occupancy_groups(
            starts, ends, is_group_start
        )
        n_merges_refused = len(refused)
        n_merges_marginal = len(marginal)
        refused_merge_occupancy = [round(float(o), 4) for o in refused]
        is_group_end = np.concatenate((is_group_start[1:], [True]))
        starts, ends = starts[is_group_start], ends[is_group_end]
    n_merged = n_before_merge - int(starts.size)

    # -- STEP 2: MINIMUM DURATION, in SAMPLES ---------------------------------
    # The notebook's own rule: `minimum_samples = max(1, round(min_event_ms*fs/1000))`
    # and keep iff the inclusive length is >= that. It is a rounded SAMPLE count,
    # where `detect_events` compares seconds directly (`dwell >= min_dwell_s`); the
    # two differ only when `min_dwell_s * fs` is not an integer, and this path keeps
    # the owner's arithmetic so a run here reproduces his notebook sample for sample.
    # The `max(1, ...)` means min_dwell_s = 0 still requires a non-empty event, which
    # every region already is.
    min_samples = max(1, int(round(float(min_dwell_s) * fs)))
    long_enough = (ends - starts) >= min_samples
    n_rejected_short = int((~long_enough).sum())
    starts, ends = starts[long_enough], ends[long_enough]

    # -- STEP 3: drop anything touching an excluded region --------------------
    n_rejected_excluded = 0
    if ex and starts.size:
        drop = np.zeros(starts.size, dtype=bool)
        for i0, i1 in ex:  # a handful of regions, never a loop over samples
            drop |= (starts < i1) & (ends > i0)
        n_rejected_excluded = int(drop.sum())
        starts, ends = starts[~drop], ends[~drop]

    # Overwritten below from the rows that actually carry the flag; this pre-count
    # exists only because provenance is assembled before characterisation.
    n_clipped = int(((starts <= 0) | (ends >= n)).sum()) if starts.size else 0

    # -- the same finder and gates, in the OPPOSITE direction: counted only ---
    # `z` is this function's own array and nothing below reads it, so the helper
    # flips it in place rather than copying it (a full-length float64 temporary is
    # 90 MB on an 11.3 M-sample trace); it is dropped straight after, so a later edit
    # cannot read the flipped values by accident. Nothing above this line is touched
    # by it: the event table is already decided. `starts` / `ends` are the KEPT
    # regions the gates above left -- the ones that become rows -- and are only read:
    # the guard is anchored on them, not on the raw firings, and their count is the
    # frozen reference.
    #
    # The forward pass's own region list is released first. `starts` / `ends` carry
    # the kept regions and the only other thing still wanted from it is one count,
    # so there is no reason to hold a tuple per firing while the second pass builds
    # its own list (a tuple of two ints is about 120 bytes in CPython: 120 MB at a
    # million firings, which is what a very low h produces).
    n_open_at_end = int(found.n_open_at_end)
    n_rejoined = int(found.n_rejoined)
    del found
    check_cancelled(cancel)
    opposite = _opposite_direction_counts(
        z, cusum_k, cusum_h,
        fs=fs, merge_gap_s=merge_gap_s, min_samples=min_samples, ex=ex,
        forward_starts=starts, forward_ends=ends, cancel=cancel, **core_kwargs,
    )
    del z

    provenance: dict[str, Any] = {
        "nanoscope_version": _VERSION,
        # NOT "cusum": `analysis.cusum` is the sub-state level fitter and a bare
        # "cusum" in an exported provenance record would be unreadable a year from
        # now. The name says which stage of the pipeline this was.
        "detector": "cusum_sequential",
        "detected_at": datetime.now(timezone.utc).isoformat(),
        "recording": recording,
        "source": recording or None,
        "pore_id": pore_id,
        "units": units,
        "fs": fs,
        "n_samples": n,
        "duration_s": n / fs,
        "analyzed_duration_s": analyzed_duration_s,
        "exclude_regions": [tuple(map(float, r)) for r in (exclude_regions or [])],
        "excluded_duration_s": excluded_samples / fs,
        "cusum_k": float(cusum_k),
        "cusum_h": float(cusum_h),
        #: The frozen recovery reference's floor, in sigma. Stamped because it is the
        #: difference between an event that closes and an event that swallows the rest
        #: of the recording, and it is invisible in (k, h) alone.
        "cusum_level_floor": float(cusum_k) + CUSUM_LEVEL_FLOOR_OFFSET,
        #: WHICH sigma `cusum_k` and `cusum_h` are counted in. The notebook's is a
        #: MAD over the raw array computed inside the detector; this is the app's
        #: residual noise, the same number `noise_rms_pA` reports and every `snr` is
        #: divided by. A reader comparing thresholds across the two needs to know.
        "cusum_sigma_source": "MAD (filters.noise_rms) of current - baseline",
        "min_dwell_s": float(min_dwell_s),
        "min_dwell_samples": int(min_samples),
        "max_dwell_s": None if max_dwell_s is None else float(max_dwell_s),
        "merge_gap_s": None if merge_gap_s is None else float(merge_gap_s),
        "noise_rms_pA": noise,
        "noise_method": "MAD (filters.noise_rms)",
        "polarity": polarity,
        "polarity_requested": polarity_requested,
        "polarity_source": polarity_source,
        "polarity_measured": measured_polarity,
        "polarity_evidence": evidence,
        "polarity_warning": polarity_warning,
        **({"zero_level": float(zero_level)} if zero_level else {}),
        "baseline_method": baseline_method,
        "baseline_provided": baseline_provided,
        "baseline_median_pA": float(np.median(base)),
        # The estimator's own block, written by its ONE writer, so a CUSUM row and a
        # Schmitt row on the same recording carry the same baseline_fingerprint.
        **baseline_prov,
        "baseline_warnings": list(baseline_warnings),
        "filter_cutoff_hz": None if filter_cutoff_hz is None else float(filter_cutoff_hz),
        "filter_kind": None if filter_cutoff_hz is None else str(filter_kind),
        "filter_order": (
            None
            if filter_cutoff_hz is None or filter_kind == "gaussian"
            else int(filter_order)
        ),
        "filter_zero_phase": None if filter_cutoff_hz is None else True,
        "filter_rise_s": filter_rise_s,
        # THE AUDIT TRAIL, and it BALANCES:
        #
        #   n_cusum_firings
        #     - n_merged             (folded into a neighbour by merge_gap_s)
        #     - n_rejected_short     (shorter than min_dwell_s, AFTER the merge)
        #     - n_rejected_excluded  (overlapped an excluded region)
        #     == n_events
        #
        # in that order, because that is the order the gates are applied above. There
        # is no `n_rejected_below_enter` term and there cannot be one: the Schmitt
        # trigger emits a candidate run on the EXIT threshold and then tests its peak
        # against the ENTER threshold (98.5 % of its candidates die there), whereas a
        # CUSUM region does not exist until the test has already passed.
        #
        # With `cusum_rejoin` on the head is still the number of regions the core
        # RETURNED; the pieces it folded into the region before them are counted apart
        # (`n_cusum_rejoined`, stamped below), so the onset firings number
        # `n_cusum_firings + n_cusum_rejoined`.
        "n_cusum_firings": n_cusum_firings,
        "n_merged": n_merged,
        "n_rejected_short": n_rejected_short,
        "n_rejected_excluded": n_rejected_excluded,
        #: Regions closed by the END OF THE TRACE rather than by the recovery test --
        #: the recovery statistic never reached `h` before the array ran out.
        #:
        #: NOT A TERM of the identity, for the same reason `n_clipped_boundary` is
        #: not: the row is KEPT. It is the honest name for a specific failure the
        #: notebook has no word for at all -- a pore that clogs, or an event level so
        #: badly underestimated that recovery became unreachable -- and it is counted
        #: separately from `n_clipped_boundary` because they are different claims: this
        #: one is about the DETECTOR running out of trace, that one is about the ROW
        #: touching the edge of the analysed span (a merge or a min-dwell rejection can
        #: leave one true and the other false).
        "n_open_at_end": n_open_at_end,
        #: Merges the gap rule proposed and the occupancy floor declined. NOT a term:
        #: a refused merge drops nothing, it only declines to fold rows together, so
        #: its events are already inside `n_events`. Counted because "12 proposed, 12
        #: declined" is otherwise indistinguishable from "nothing was close enough".
        "n_merges_refused": n_merges_refused,
        "refused_merge_occupancy": refused_merge_occupancy,
        #: Merges KEPT between MIN_MERGE_OCCUPANCY and MARGINAL_MERGE_OCCUPANCY.
        "n_merges_marginal": n_merges_marginal,
        "min_merge_occupancy": MIN_MERGE_OCCUPANCY,
        "marginal_merge_occupancy": MARGINAL_MERGE_OCCUPANCY,
        #: Rows cut off by the edge of the analysed span; kept, flagged and NOT
        #: accepted. Re-derived from the rows below.
        "n_clipped_boundary": n_clipped,
        #: What the same finder and gates report in the OPPOSITE direction on this
        #: run's own deviation: ``n_opposite_events``, ``n_opposite_isolated``,
        #: ``n_opposite_reference`` (the kept true-direction regions at this moment,
        #: frozen) and ``opposite_guard_s``. NOT terms of the identity above --
        #: nothing is dropped or added because of them -- and a count, never a rate.
        **opposite,
        **span_provenance(0, n),
    }
    # The two opt-in settings are stamped only when they are in force, so a default run
    # carries exactly the keys it always did. `n_cusum_rejoined` is the pieces the core
    # folded into the region before them (see the audit trail above).
    if cusum_edges != "classic":
        provenance["cusum_edges"] = str(cusum_edges)
    if cusum_rejoin:
        provenance["cusum_rejoin"] = True
        provenance["n_cusum_rejoined"] = n_rejoined

    if starts.size == 0:
        provenance["n_events"] = 0
        provenance["n_filter_limited"] = 0
        df = empty_df()
        provenance["measurement_quality"] = build_measurement_quality(cur, base, df, fs, provenance)
        return df, provenance

    # `characterize` is the app's SINGLE writer of every event row and the sole owner
    # of `flag` and `accepted`. This detector computes no depth, no dwell, no ECD --
    # exactly like the notebook, which also returns only regions, and exactly like the
    # ML path, which hands its regions here the same way.
    df = characterize(
        cur,
        base,
        starts,
        ends,
        fs,
        polarity,
        noise_rms=noise,
        filter_rise_s=filter_rise_s,
        max_dwell_s=max_dwell_s,
        clip_bounds=(0, n),
        pore_id=pore_id,
        recording=recording,
        units=units,
        zero_level=zero_level,
        cancel=cancel,
    )

    if filter_rise_s is not None:
        limited = df["dwell_s"].to_numpy() < 2.0 * filter_rise_s
        df["filter_limited"] = df["filter_limited"].to_numpy(dtype=bool) | limited

    # Report what the ROWS say, not what a parallel computation predicted.
    provenance["n_clipped_boundary"] = n_clipped_boundary(df)
    provenance["n_events"] = int(len(df))
    provenance["n_filter_limited"] = int(df["filter_limited"].sum())
    provenance["measurement_quality"] = build_measurement_quality(cur, base, df, fs, provenance)
    return df, provenance
