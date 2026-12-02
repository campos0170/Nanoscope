"""The OPT-IN settings of the CUSUM event detector (`analysis.detect_cusum`): where a
region's two edges are placed, and whether the scan rejoins a blockade that stepped.

Both are off by default, and with both off the detector must return exactly the regions,
rows and provenance it always did -- the first section pins that, and the existing
``test_detect_cusum*.py`` files pin the shipped answers themselves (T1-T12). What is
tested here:

  1. defaults        the explicit default equals no argument; nothing new is stamped;
                     the core is called with NO extra keyword; ``CusumRegions`` still
                     builds from two arguments
  2. rejoin          T8's array, an open piece, sharp-edged events (left as they are),
                     a slowly returning tail (followed), and a model of the join rule
  3. edge rules      the bounds, the two-sample guard and ``end_margin``, a case where each
                     rule moves an edge by two or more samples, and the shallow lead-in
  4. invariants      every rule pair with rejoin on and off: sorted, disjoint, inside the
                     array, and the scan ends on adversarial input
  5. the detector    a stepped blockade through ``detect_events_cusum``: rows, provenance
                     and the audit identity
  6. refusals        an unknown rule, ``cusum_edges`` or ``end_margin`` raises
  7. the opposite pass receives the same rules and the same rejoin

Synthetic data only. The hand-made arrays are in z units (``dev / noise``), where the
core works; the detector-level tests use the deterministic dither of
``test_detect_cusum.py`` (sigma exactly 1.4826 pA), so their boundaries are exact.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis import detect_cusum as dc
from nanoscope.analysis.detect_cusum import (
    CUSUM_EDGES,
    END_RULES,
    START_RULES,
    CusumRegions,
    cusum_onset_recovery_regions,
    detect_events_cusum,
)

FS = 50_000.0
RULES = ("page", "half_level", "half_own")
PAIRS = list(itertools.product(RULES, RULES))          # (end_rule, start_rule)
OPERATING_POINTS = [(0.75, 28.0), (0.5, 6.0), (2.0, 28.0), (2.0, 160.0)]

#: Everything an opt-in setting could stamp. A default run carries none of it.
NEW_KEYS = ("cusum_edges", "cusum_rejoin", "n_cusum_rejoined",
            "cusum_end_rule", "cusum_start_rule")


# ================================================================================
# helpers
# ================================================================================

def _noisy_z(seed: int, n: int = 12_000) -> np.ndarray:
    """Unit white noise with planted events of six shapes: rectangles, rectangles behind
    a 7-sample boxcar, ramped edges, a step to 60 % of the depth, a shallow lead-in and
    an exponential return. Depth 3 to 20 sigma, dwell 8 to 300 samples."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, n)
    pos = int(rng.integers(100, 300))
    while pos < n - 800:
        shape = ("rect", "smooth", "ramp", "step", "lead", "tail")[int(rng.integers(6))]
        depth = float(rng.uniform(3.0, 20.0))
        dwell = int(rng.integers(8, 300))
        ev = np.zeros(dwell + 100)
        ev[:dwell] = depth
        if shape == "smooth":
            ev = np.convolve(ev, np.ones(7) / 7, mode="same")
        elif shape == "ramp":
            ev[:12] = np.linspace(0.0, depth, 12)
            ev[dwell:dwell + 20] = np.linspace(depth, 0.0, 20)
        elif shape == "step":
            ev[dwell // 3:dwell] = 0.6 * depth
        elif shape == "lead":
            ev[:10] = 0.25 * depth
        elif shape == "tail":
            ev[dwell:] = depth * np.exp(-np.arange(1, 101) / 30.0)
        z[pos:pos + ev.size] += ev
        pos += ev.size + int(rng.integers(40, 600))
    return z


class Firing(NamedTuple):
    """One firing of the scan, INCLUSIVE, in the notebook's terms."""

    start: int                 # Page's estimate for the onset test
    cross: int                 # the onset crossing
    end: int                   # Page's estimate for the recovery test
    cross_off: int | None      # the recovery crossing; None for the piece left open
    level: float               # the frozen recovery reference


def _reference_firings(z, k, h, *, resume_at_page_end=False) -> list[Firing]:
    """Every firing of the scan, from the specification's per-sample recurrence.

    The shipped scan resumes at the sample after the recovery crossing; with
    ``resume_at_page_end`` it resumes at Page's end plus one, which is what ``rejoin``
    does. Written sample by sample on purpose: it shares no code and no vectorised
    closed form with the module, so it is a model of the scan, not a copy of it.
    """
    out: list[Firing] = []
    n = z.size
    i = 0
    while i < n:
        g, cand, start, cross = 0.0, i, None, None
        for j in range(i, n):
            prev = g
            g += z[j] - k
            if g <= 0:
                g, cand = 0.0, j + 1
            elif prev == 0:
                cand = j
            if g >= h:
                start, cross = max(0, min(cand, j)), j
                break
        if start is None:
            break
        level = max(float(z[start:cross + 1].mean()), k + dc.CUSUM_LEVEL_FLOOR_OFFSET)
        g2, cand2, closed = 0.0, cross + 1, None
        for j in range(cross + 1, n):
            prev = g2
            g2 += (level - z[j]) - k
            if g2 <= 0:
                g2, cand2 = 0.0, j + 1
            elif prev == 0:
                cand2 = j
            if g2 >= h:
                closed = j
                break
        if closed is None:
            out.append(Firing(start, cross, n - 1, None, level))
            break
        end = max(start, cand2 - 1)
        out.append(Firing(start, cross, end, closed, level))
        i = end + 1 if resume_at_page_end else closed + 1
    return out


def _joined(firings: list[Firing]) -> list[tuple[int, int]]:
    """The rejoin rule, as a model: a piece that starts on or before the sample after the
    previous region's last one continues that region."""
    regions: list[tuple[int, int]] = []
    for f in firings:
        if regions and f.start <= regions[-1][1] + 1:
            regions[-1] = (regions[-1][0], max(regions[-1][1], f.end))
        else:
            regions.append((f.start, f.end))
    return regions


def _expected_edges(z, f: Firing, k, start_rule, end_rule, margin) -> tuple[int, int]:
    """Where a firing's two edges go under the two rules, from their DEFINITION, by
    brute force: the step maximising the Gaussian likelihood, searched sample by sample.

    The start is the ``r`` in ``[start, cross]`` maximising ``sum(half - z[start:r])``
    (a tie goes to the earlier one); the end is ``r - 1`` for the ``r`` in
    ``[end + 1, cross_off + 1]`` maximising ``sum(half - z[r:cross_off + 1])`` (a tie
    goes to the later one); an edge moves only if the step is ``least`` or more samples
    from Page's.
    """
    floor = k + dc.CUSUM_LEVEL_FLOOR_OFFSET
    body = z[f.cross:f.end + 1]
    own = f.level if body.size < 5 else max(float(np.median(body)), floor)
    least = 2 + int(np.ceil(0.5 * margin))

    first = f.start
    if start_rule != "page":
        half = 0.5 * (own if start_rule == "half_own" else f.level)
        gains, run = [0.0], 0.0
        for j in range(f.start, f.cross):
            run += half - z[j]
            gains.append(run)
        r = f.start + gains.index(max(gains))
        first = r if r - f.start >= least else f.start

    if f.cross_off is None:
        return first, z.size - 1
    last = f.end
    if end_rule != "page":
        half = 0.5 * (own if end_rule == "half_own" else f.level)
        gains, run = [0.0], 0.0                     # gains[m] is for r = cross_off + 1 - m
        for j in range(f.cross_off, f.end, -1):
            run += half - z[j]
            gains.append(run)
        best = max(gains)
        m = min(i for i, g in enumerate(gains) if g == best)       # the later r
        r = f.cross_off + 1 - m
        end = max(f.end, r - 1)
        last = end if end - f.end >= least else f.end
    return first, last


def _first_beyond(z, level) -> int:
    """First sample at or beyond ``level``: where a noiseless edge crosses it."""
    return int(np.flatnonzero(z >= level)[0])


def _last_beyond(z, level) -> int:
    return int(np.flatnonzero(z >= level)[-1])


def _same(a, b) -> bool:
    """Deep equality that reads NaN as equal to NaN (a provenance dict carries some)."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return (type(a) is type(b) and len(a) == len(b)
                and all(_same(x, y) for x, y in zip(a, b)))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b, equal_nan=True)
    if isinstance(a, float):
        return isinstance(b, float) and (a == b or (a != a and b != b))
    return bool(a == b)


# ---- hand-made arrays (z units) -------------------------------------------------

def _t8() -> np.ndarray:
    """T8 of ``test_detect_cusum.py``: 50 samples at 6 sigma, then 400 at 5.0."""
    z = np.zeros(2000)
    z[500:550] = 6.0
    z[550:950] = 5.0
    return z


def _ramped() -> np.ndarray:
    """Samples 500..599: a ramp 1, 2 .. 10, 80 samples at 10, then the ramp back."""
    ramp = np.linspace(1.0, 10.0, 10)
    z = np.zeros(2000)
    z[500:510] = ramp
    z[510:590] = 10.0
    z[590:600] = ramp[::-1]
    return z


def _sharp_rise_slow_fall() -> np.ndarray:
    z = np.zeros(2000)
    z[500:600] = 10.0
    z[600:620] = np.linspace(9.5, 0.0, 20)           # 9.5, 9.0 .. 0.5, 0
    return z


def _boxcar(depth: float, width: int = 9) -> np.ndarray:
    """A rectangle over samples 500..599 behind a ``width``-sample moving average: what a
    smoothing filter makes of it. ``depth / 2`` is first reached at sample 500."""
    rect = np.zeros(2000)
    rect[500:600] = depth
    return np.convolve(rect, np.ones(width) / width, mode="same")


def _lead_in(n_deep: int) -> np.ndarray:
    """A 10-sample lead-in at 2 sigma, then ``n_deep`` samples at 12 sigma."""
    z = np.zeros(2000)
    z[500:510] = 2.0
    z[510:510 + n_deep] = 12.0
    return z


def _stepped(frac: float) -> np.ndarray:
    """12 sigma for 50 samples, then 400 samples at ``frac`` of that."""
    z = np.zeros(3000)
    z[500:550] = 12.0
    z[550:950] = 12.0 * frac
    return z


def _tail() -> np.ndarray:
    """12 sigma for 100 samples, then a 1 ms (50-sample) exponential return."""
    z = np.zeros(3000)
    z[500:600] = 12.0
    z[600:1500] = 12.0 * np.exp(-np.arange(1, 901) / 50.0)
    return z


# ---- detector-level fixtures ------------------------------------------------------

#: ``noise_rms`` of the repeating (+1, -1, 0) pA dither, exactly (median 0, MAD 1 pA).
DITHER_SIGMA = 1.4826
_DITHER = np.array([1.0, -1.0, 0.0])
_EVENT_EPS = 1e-9                  # keeps characterize from flagging a flat event saturated
I0 = -1000.0


def _dithered_current(n: int, spans) -> np.ndarray:
    """An open pore of +-0.675 sigma dither (below ``k``, so the onset statistic sits at
    exactly zero) with square downward blockades ``(first, last, depth_sigma)``, INCLUSIVE.
    The blockade samples carry no dither, so every boundary is exact."""
    cur = I0 + np.resize(_DITHER, n)
    alt = np.where(np.arange(n) % 2 == 0, _EVENT_EPS, -_EVENT_EPS)
    for a, b, depth in spans:
        cur[a:b + 1] = I0 - depth * DITHER_SIGMA + alt[a:b + 1]
    return cur


def _run(cur, **kw):
    kw.setdefault("baseline", I0)
    kw.setdefault("polarity", -1)
    kw.setdefault("min_dwell_s", 0.0)
    kw.setdefault("merge_gap_s", None)
    return detect_events_cusum(cur, FS, **kw)


def _rows(df) -> list[tuple[int, int]]:
    """``[(start_idx, end_idx), ...]`` -- EXCLUSIVE ends, the schema's convention."""
    return list(zip(df["start_idx"].tolist(), df["end_idx"].tolist()))


def _stepped_blockades() -> np.ndarray:
    """Two 12-sigma blockades that step to 60 % of their depth (7.2 sigma), and one
    plain 10-sigma event. Merging off, the shipped scan reports five rows."""
    return _dithered_current(30_000, [
        (2000, 2099, 12.0), (2100, 2499, 7.2),
        (6000, 6099, 12.0), (6100, 6499, 7.2),
        (10_000, 10_299, 10.0),
    ])


# ================================================================================
# 1. the defaults
# ================================================================================

def test_the_rule_names_are_exactly_these_three():
    assert END_RULES == ("page", "half_level", "half_own")
    assert START_RULES == ("page", "half_level", "half_own")
    assert CUSUM_EDGES == ("classic", "half_level", "half_own")
    assert set(dc.__all__) >= {"END_RULES", "START_RULES", "CUSUM_EDGES"}


def test_regions_still_build_from_two_arguments():
    found = CusumRegions([(1, 2)], 0)
    assert found.regions == [(1, 2)] and found.n_open_at_end == 0 and found.n_rejoined == 0
    assert CusumRegions([], 1, 3).n_rejoined == 3


@pytest.mark.parametrize("k,h", OPERATING_POINTS)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_default_core_is_the_shipped_scan(seed, k, h):
    """No argument, the explicit defaults, and a margin nothing reads all give the
    regions the per-sample recurrence gives."""
    z = _noisy_z(seed)
    plain = cusum_onset_recovery_regions(z, k, h)
    explicit = cusum_onset_recovery_regions(
        z, k, h, end_rule="page", start_rule="page", rejoin=False)
    margin = cusum_onset_recovery_regions(
        z, k, h, end_rule="page", start_rule="page", end_margin=9.0, rejoin=False)
    assert plain == explicit == margin
    assert plain.n_rejoined == 0

    firings = _reference_firings(z, k, h)
    assert len(firings) > 10                        # the trace exercised it
    assert plain.regions == [(f.start, f.end) for f in firings]
    assert plain.n_open_at_end == int(firings[-1].cross_off is None)


def _frame_and_provenance(cur, **kw):
    df, prov = _run(cur, merge_gap_s=5e-4, min_dwell_s=2e-4, **kw)
    return df, {k: v for k, v in prov.items() if k != "detected_at"}


def test_the_detector_with_the_defaults_spelled_out_is_the_detector_without_them():
    rng = np.random.default_rng(31)
    cur = I0 + rng.normal(0.0, 15.0, 80_000)
    for a, dwell, depth in [(5000, 300, 150.0), (12_000, 90, 220.0), (20_000, 600, 120.0),
                            (30_000, 150, 180.0), (30_160, 120, 180.0), (45_000, 250, 160.0),
                            (60_000, 40, 200.0), (70_000, 500, 140.0)]:
        cur[a:a + dwell] -= depth
        if a == 12_000:                              # a stepped blockade among them
            cur[a + 30:a + dwell] += 0.4 * depth

    df0, prov0 = _frame_and_provenance(cur)
    df1, prov1 = _frame_and_provenance(cur, cusum_edges="classic", cusum_rejoin=False)
    assert len(df0) >= 5
    pd.testing.assert_frame_equal(df0, df1)
    assert _same(prov0, prov1)

    for prov in (prov0, prov1):
        assert not [key for key in NEW_KEYS if key in prov]
        assert prov["n_cusum_firings"] - prov["n_merged"] - prov["n_rejected_short"] \
            - prov["n_rejected_excluded"] == prov["n_events"]


def test_a_default_run_stamps_nothing_new_on_the_empty_table_path_either():
    cur = I0 + np.random.default_rng(32).normal(0.0, 15.0, 30_000)
    for kw in ({}, {"cusum_edges": "classic", "cusum_rejoin": False}):
        df, prov = _run(cur, cusum_k=3.0, cusum_h=60.0, **kw)
        assert len(df) == 0 and prov["n_events"] == 0
        assert not [key for key in NEW_KEYS if key in prov]


def _record_core_calls(monkeypatch):
    """Replace the core with a recorder that still runs it; returns the list of keyword
    sets it was called with (``cancel`` left out: the decorator supplies it)."""
    calls: list[dict] = []
    core = dc.cusum_onset_recovery_regions

    def recorder(z, k, h, **kwargs):
        calls.append({key: v for key, v in kwargs.items() if key != "cancel"})
        return core(z, k, h, **kwargs)

    monkeypatch.setattr(dc, "cusum_onset_recovery_regions", recorder)
    return calls


def test_a_default_run_calls_the_core_with_no_extra_keyword(monkeypatch):
    """Existing tests replace the core with stand-ins that take ``(z, k, h, **kwargs)``;
    the shipped call must stay what it was, forward pass and opposite pass alike."""
    calls = _record_core_calls(monkeypatch)
    cur = _stepped_blockades()
    _run(cur)
    _run(cur, cusum_edges="classic", cusum_rejoin=False)
    assert calls == [{}, {}, {}, {}]


# ================================================================================
# 2. rejoin
# ================================================================================

def test_t8s_array_comes_back_whole_with_rejoin_and_as_shipped_without():
    z = _t8()
    shipped = cusum_onset_recovery_regions(z, 0.75, 28.0)
    assert shipped.regions == [(500, 549), (662, 949)]
    assert shipped.n_rejoined == 0

    joined = cusum_onset_recovery_regions(z, 0.75, 28.0, rejoin=True)
    assert joined.regions == [(500, 949)]
    assert joined.n_rejoined == 1
    assert joined.n_open_at_end == 0


def test_an_open_piece_continues_the_region_before_it():
    """The step never returns: the second piece is left open at the end of the trace, and
    with rejoin it continues the first region instead of being appended."""
    z = _t8()
    z[550:] = 5.0
    shipped = cusum_onset_recovery_regions(z, 0.75, 28.0)
    assert shipped.regions == [(500, 549), (662, 1999)]
    assert shipped.n_open_at_end == 1 and shipped.n_rejoined == 0

    joined = cusum_onset_recovery_regions(z, 0.75, 28.0, rejoin=True)
    assert joined.regions == [(500, 1999)]
    assert joined.n_open_at_end == 1
    assert joined.n_rejoined == 1


@pytest.mark.parametrize("end_rule,start_rule", PAIRS)
def test_rejoin_leaves_sharp_edged_single_level_events_as_they_are(end_rule, start_rule):
    z = np.zeros(8000)
    spans = [(300, 399, 6.0), (1500, 1519, 20.0), (2600, 3399, 3.0), (4000, 4009, 12.0),
             (5200, 5299, 8.0), (6500, 6504, 30.0)]
    for a, b, depth in spans:
        z[a:b + 1] = depth
    expected = [(a, b) for a, b, _ in spans]
    for rejoin in (False, True):
        found = cusum_onset_recovery_regions(
            z, 0.75, 28.0, end_rule=end_rule, start_rule=start_rule, rejoin=rejoin)
        assert found.regions == expected, (end_rule, start_rule, rejoin)
        assert found.n_rejoined == 0


def test_rejoin_follows_a_slowly_returning_tail():
    """A 1 ms exponential return at k 2 / h 28: the shipped scan cuts the event into
    pieces and the rejoin runs on down the tail -- a region that is long, not right."""
    z = _tail()
    shipped = cusum_onset_recovery_regions(z, 2.0, 28.0)
    joined = cusum_onset_recovery_regions(z, 2.0, 28.0, rejoin=True)
    assert shipped.regions == [(500, 608), (627, 648)]
    assert joined.regions == [(500, 678)]
    assert joined.n_rejoined == 3
    true_last = 599
    assert shipped.regions[-1][1] > true_last
    assert joined.regions[-1][1] > shipped.regions[-1][1]


@pytest.mark.parametrize("frac,late_start", [(0.6, 608), (0.3, 576)])
def test_a_blockade_that_steps_to_a_shallower_level_comes_back_whole_with_rejoin(frac, late_start):
    """12 sigma stepping to ``frac`` of its depth, at the large h of k 2 / h 160. As
    shipped the step reads as a return and the rest comes out late, where the recovery
    test was confirmed (the step is at 550); the 0.6 case is the one the notes measure."""
    z = _stepped(frac)
    shipped = cusum_onset_recovery_regions(z, 2.0, 160.0)
    assert shipped.regions == [(500, 549), (late_start, 949)]

    joined = cusum_onset_recovery_regions(z, 2.0, 160.0, rejoin=True)
    assert joined.regions == [(500, 949)]
    assert joined.n_rejoined == 1


def test_rejoin_joins_only_a_piece_that_touches_the_region_before_it():
    """The join rule is "starts on or before the sample after the region's end". One
    sample at the open-pore level where the scan resumes (the step is at 550) makes the
    second piece start a sample late: it is appended, not joined. The same sample ten
    samples on, inside a piece that has already begun, changes nothing."""
    whole = cusum_onset_recovery_regions(_stepped(0.3), 2.0, 160.0, rejoin=True)
    assert whole.regions == [(500, 949)] and whole.n_rejoined == 1

    z = _stepped(0.3)
    z[550] = 0.0
    late = cusum_onset_recovery_regions(z, 2.0, 160.0, rejoin=True)
    assert late.regions == [(500, 549), (551, 949)] and late.n_rejoined == 0
    # ... which is still 24 samples nearer than the piece the shipped scan reports
    assert cusum_onset_recovery_regions(z, 2.0, 160.0).regions == [(500, 549), (575, 949)]

    z = _stepped(0.3)
    z[560] = 0.0
    inside = cusum_onset_recovery_regions(z, 2.0, 160.0, rejoin=True)
    assert inside.regions == [(500, 949)] and inside.n_rejoined == 1


@pytest.mark.parametrize("late", [1, 3])
def test_a_piece_that_starts_a_few_samples_late_is_left_to_the_merge_gap(late):
    """The detector on a 12-sigma blockade whose 7.2-sigma second level begins ``late``
    samples after the first ends, at k 2 / h 160. Rejoin brings the second piece up to the
    step but does not join it: that is the merge step's job, so the form's Merge gap has
    to stay on. As shipped the piece starts some fifty samples on, further than the
    form's 0.5 ms (25 samples), and stays a row of its own with or without the gap."""
    cur = _dithered_current(30_000, [(2000, 2099, 12.0), (2100 + late, 2499, 7.2)])
    kw = {"cusum_k": 2.0, "cusum_h": 160.0}

    apart, prov = _run(cur, cusum_rejoin=True, **kw)
    assert _rows(apart) == [(2000, 2100), (2100 + late, 2500)]
    assert prov["n_cusum_rejoined"] == 0 and prov["n_merged"] == 0

    joined, prov = _run(cur, cusum_rejoin=True, merge_gap_s=5e-4, **kw)
    assert _rows(joined) == [(2000, 2500)]
    assert prov["n_cusum_rejoined"] == 0 and prov["n_merged"] == 1

    for gap in (None, 5e-4):
        shipped, _prov = _run(cur, merge_gap_s=gap, **kw)
        (a0, a1), (b0, b1) = _rows(shipped)
        assert (a0, a1, b1) == (2000, 2100, 2500) and b0 - a1 > 25


def test_half_level_alone_repairs_a_step_only_while_the_second_level_is_above_half():
    """Without rejoin, ``half_level`` hands the samples between the step and the recovery
    crossing back to the first region, so the two pieces touch and the merge step joins
    them -- but only while the second level stays above half of the first. Below that
    the last sample beyond half the frozen level is the step itself, and the gap stays."""
    above = cusum_onset_recovery_regions(_stepped(0.6), 2.0, 160.0, end_rule="half_level")
    (a0, a1), (b0, b1) = above.regions
    assert (a0, a1, b1) == (500, 607, 949) and b0 == a1 + 1       # touching

    below = cusum_onset_recovery_regions(_stepped(0.3), 2.0, 160.0, end_rule="half_level")
    (a0, a1), (b0, b1) = below.regions
    assert a1 == 549 and b0 > a1 + 1                              # the gap is still there


def test_the_stepped_blockade_is_found_whole_in_most_noisy_events_only_with_rejoin():
    """The 12-sigma blockade stepping to 60 % at k 2 / h 160, on white noise: as shipped
    almost none comes back as one region, with rejoin almost all do."""
    n_events, spacing = 60, 2000
    rng = np.random.default_rng(9)
    z = rng.normal(0.0, 1.0, n_events * spacing)
    for e in range(n_events):
        a = e * spacing + 400
        z[a:a + 100] += 12.0
        z[a + 100:a + 500] += 7.2

    def n_whole(found):
        whole = 0
        for e in range(n_events):
            a = e * spacing + 400
            hit = [(s, t) for s, t in found.regions if t >= a and s <= a + 499]
            whole += len(hit) == 1 and hit[0][0] <= a + 5 and hit[0][1] >= a + 499 - 5
        return whole

    assert n_whole(cusum_onset_recovery_regions(z, 2.0, 160.0)) <= 0.1 * n_events
    assert n_whole(cusum_onset_recovery_regions(z, 2.0, 160.0, rejoin=True)) >= 0.9 * n_events


@pytest.mark.parametrize("k,h", OPERATING_POINTS)
@pytest.mark.parametrize("seed", [4, 5, 6])
def test_rejoin_with_page_edges_is_the_join_rule_applied_to_the_scan_that_resumes_early(seed, k, h):
    """A model of the rejoin: the firings of the scan that resumes at Page's end plus
    one, joined by the rule. Nothing is shared with the module."""
    z = _noisy_z(seed)
    firings = _reference_firings(z, k, h, resume_at_page_end=True)
    found = cusum_onset_recovery_regions(z, k, h, rejoin=True)
    assert found.regions == _joined(firings)
    assert len(found.regions) + found.n_rejoined == len(firings)
    assert found.n_rejoined > 0                      # the join rule was exercised
    assert found.n_open_at_end == int(firings[-1].cross_off is None)


# ================================================================================
# 3. the edge rules
# ================================================================================

@pytest.mark.parametrize("margin", [0.0, 5.0])
@pytest.mark.parametrize("k,h", OPERATING_POINTS)
@pytest.mark.parametrize("seed", [7, 8])
def test_every_edge_is_placed_where_the_rule_defines_it_and_inside_its_bounds(seed, k, h, margin):
    """Against the brute-force definition, for all nine rule pairs: and, whichever rule,
    the start lies in [Page's start, the onset crossing] and the end in [Page's end,
    the recovery crossing] -- so the same firings are found and the regions stay disjoint."""
    z = _noisy_z(seed)
    firings = _reference_firings(z, k, h)
    n_start_moved = n_end_moved = 0
    for end_rule, start_rule in PAIRS:
        found = cusum_onset_recovery_regions(
            z, k, h, end_rule=end_rule, start_rule=start_rule, end_margin=margin)
        assert len(found.regions) == len(firings)
        for (first, last), f in zip(found.regions, firings):
            assert f.start <= first <= f.cross
            if f.cross_off is None:
                assert last == z.size - 1                  # only the start is placed
            else:
                assert f.end <= last <= f.cross_off
            assert (first, last) == _expected_edges(z, f, k, start_rule, end_rule, margin)
            n_start_moved += first != f.start
            n_end_moved += last != f.end
    assert n_start_moved > 0 and n_end_moved > 0           # the rules actually moved edges


@pytest.mark.parametrize("seed", [10, 11])
def test_the_two_edges_are_placed_independently(seed):
    """Both edges are placed from Page's two estimates: the start does not depend on the
    end rule and the end not on the start rule."""
    z = _noisy_z(seed)
    by_pair = {p: cusum_onset_recovery_regions(
        z, 0.75, 28.0, end_rule=p[0], start_rule=p[1]).regions for p in PAIRS}
    for end_rule, start_rule in PAIRS:
        regions = by_pair[(end_rule, start_rule)]
        starts_alone = [s for s, _ in by_pair[("page", start_rule)]]
        ends_alone = [e for _, e in by_pair[(end_rule, "page")]]
        assert [s for s, _ in regions] == starts_alone
        assert [e for _, e in regions] == ends_alone


def test_a_ramped_onset_moves_the_start_of_each_half_rule_by_two_or_more_samples():
    """Ten ramp samples 1, 2 .. 10 into a plateau of 10 and out again. Page starts at the
    foot of the ramp (500). ``half_level`` is judged against half the FROZEN level, the
    mean over the ramp the test needed to fire (4.5): the first sample beyond 2.25 is
    502. ``half_own`` is judged against half the event's own level, the plateau (10): the
    first sample beyond 5 is 504."""
    z = _ramped()
    assert cusum_onset_recovery_regions(z, 0.75, 28.0).regions == [(500, 596)]

    half_level = cusum_onset_recovery_regions(z, 0.75, 28.0, start_rule="half_level")
    half_own = cusum_onset_recovery_regions(z, 0.75, 28.0, start_rule="half_own")
    assert half_level.regions == [(502, 596)]
    assert half_own.regions == [(504, 596)]
    assert half_level.regions[0][0] == _first_beyond(z, 0.5 * 4.5) == 502
    assert half_own.regions[0][0] == _first_beyond(z, 0.5 * 10.0) == 504


def test_the_guard_asks_for_half_the_low_pass_rise_more_before_it_moves_an_edge():
    """A move must be ``2 + ceil(end_margin / 2)`` samples or more. The ramp's moves are 2
    (``half_level``) and 4 (``half_own``), so a margin of 1 refuses the first, and the
    second goes on being taken up to a margin of 4."""
    z = _ramped()

    def start(rule, margin):
        return cusum_onset_recovery_regions(
            z, 0.75, 28.0, start_rule=rule, end_margin=margin).regions[0][0]

    assert [start("half_level", m) for m in (0.0, 0.5, 1.0, 2.0)] == [502, 500, 500, 500]
    assert [start("half_own", m) for m in (0.0, 1.0, 4.0, 5.0)] == [504, 504, 504, 500]


@pytest.mark.parametrize("rule", ["half_level", "half_own"])
def test_a_slow_return_moves_the_end_by_two_or_more_samples(rule):
    """The edge rises sharply, so the frozen level IS the event's level (10) and both
    rules judge against 5. The trace then falls by half a unit per sample: Page ends the
    region at 600, where the fall starts, and the last sample at or beyond 5 is 609."""
    z = _sharp_rise_slow_fall()
    assert cusum_onset_recovery_regions(z, 0.75, 28.0).regions == [(500, 600)]
    found = cusum_onset_recovery_regions(z, 0.75, 28.0, end_rule=rule)
    assert found.regions == [(500, 609)]
    assert found.regions[0][1] == _last_beyond(z, 5.0) == 609


def test_half_own_places_a_deep_event_behind_a_smoothing_kernel_where_half_level_does_not():
    """A 10-sigma and a 20-sigma rectangle behind a 9-sample moving average: the rise is
    a ramp, and the frozen level is a mean over it, too shallow to be the event's level.
    ``half_own`` starts the region at the first sample at or beyond half the plateau --
    where the rectangle begins -- from Page's foot of the ramp; ``half_level`` moves it
    by two samples at 10 sigma and not at all at 20."""
    for depth, half_level_start in ((10.0, 498), (20.0, 496)):
        z = _boxcar(depth)
        page = cusum_onset_recovery_regions(z, 0.75, 28.0).regions[0][0]
        half_level = cusum_onset_recovery_regions(z, 0.75, 28.0, start_rule="half_level")
        half_own = cusum_onset_recovery_regions(z, 0.75, 28.0, start_rule="half_own")
        assert page == 496
        assert half_level.regions[0][0] == half_level_start
        assert half_own.regions[0][0] == _first_beyond(z, 0.5 * depth) == 500


def test_a_shallow_lead_in_is_cut_off_by_half_own_and_kept_by_half_level():
    z = _lead_in(30)                                        # 10 samples at 2, then 30 at 12
    assert cusum_onset_recovery_regions(z, 0.75, 28.0).regions == [(500, 539)]
    keeps = cusum_onset_recovery_regions(z, 0.75, 28.0, start_rule="half_level")
    cuts = cusum_onset_recovery_regions(z, 0.75, 28.0, start_rule="half_own")
    assert keeps.regions == [(500, 539)]                    # the lead-in is in the region
    assert cuts.regions == [(510, 539)]                     # the region starts at the 12s
    # the same with rejoin on: the lead-in is not a step
    assert cusum_onset_recovery_regions(z, 0.75, 28.0, start_rule="half_own", rejoin=True).regions \
        == [(510, 539)]


def test_a_sample_exactly_on_half_belongs_to_the_event_at_both_edges():
    """The two tie rules, on arrays where the tie is real: a sample sitting exactly on half
    the reference level is the event's, at the start (the earlier step wins) and at the end
    (the later step wins)."""
    onset = np.array([0.0, 0.0, 3.0, 6.0, 6.0])
    assert dc._first_step_in(onset, 0, 4, 3.0) == 2          # the event starts ON the half sample
    ending = np.array([6.0, 6.0, 3.0, 0.0, 0.0])
    step = dc._last_step_back(ending, 0, 4, 3.0)
    assert step == 3 and step - 1 == 2                       # ... and ends ON it


def test_the_own_level_needs_five_samples_and_falls_back_to_the_frozen_level_below_that():
    """With four deep samples the region from the crossing to Page's end holds three, so
    ``half_own`` is judged against the frozen level, exactly as ``half_level`` is, and
    keeps the lead-in; with eight it holds seven and cuts it."""
    short = _lead_in(4)
    assert cusum_onset_recovery_regions(short, 0.75, 28.0, start_rule="half_own").regions \
        == cusum_onset_recovery_regions(short, 0.75, 28.0, start_rule="half_level").regions \
        == [(500, 513)]
    long = _lead_in(8)
    assert cusum_onset_recovery_regions(long, 0.75, 28.0, start_rule="half_level").regions \
        == [(500, 517)]
    assert cusum_onset_recovery_regions(long, 0.75, 28.0, start_rule="half_own").regions \
        == [(510, 517)]


@pytest.mark.parametrize("end_rule,start_rule", PAIRS)
def test_only_the_start_of_the_piece_left_open_is_placed(end_rule, start_rule):
    """No recovery before the trace ends: the region runs to the last sample whatever the
    end rule says, and the start is placed as for any other region."""
    z = np.zeros(2000)
    z[1800:1810] = np.linspace(1.0, 10.0, 10)
    z[1810:] = 10.0
    found = cusum_onset_recovery_regions(z, 0.75, 28.0, end_rule=end_rule, start_rule=start_rule)
    first = {"page": 1800, "half_level": 1802, "half_own": 1804}[start_rule]
    assert found.regions == [(first, 1999)]
    assert found.n_open_at_end == 1


# ================================================================================
# 4. invariants: sorted, disjoint, inside the array, and the scan ends
# ================================================================================

def _check_regions(found: CusumRegions, n: int) -> None:
    previous_end = -1
    for first, last in found.regions:
        assert type(first) is int and type(last) is int
        assert 0 <= first <= last <= n - 1
        assert first > previous_end                         # sorted, and disjoint
        previous_end = last
    assert found.n_open_at_end in (0, 1)
    if found.n_open_at_end:
        assert found.regions and found.regions[-1][1] == n - 1
    assert len(found.regions) <= max(n, 1)


@pytest.mark.parametrize("rejoin", [False, True])
@pytest.mark.parametrize("end_rule,start_rule", PAIRS)
@pytest.mark.parametrize("k,h", [(0.75, 28.0), (2.0, 160.0), (0.5, 6.0)])
def test_regions_are_sorted_disjoint_and_inside_the_array_for_every_combination(
        k, h, end_rule, start_rule, rejoin):
    n_regions = 0
    for seed in (21, 22):
        z = _noisy_z(seed)
        found = cusum_onset_recovery_regions(
            z, k, h, end_rule=end_rule, start_rule=start_rule, end_margin=3.0, rejoin=rejoin)
        _check_regions(found, z.size)
        n_regions += len(found.regions)
        assert (found.n_rejoined > 0) <= rejoin               # only a rejoin counts pieces
        firings = _reference_firings(z, k, h, resume_at_page_end=rejoin)
        assert len(found.regions) + found.n_rejoined == len(firings)
    assert n_regions > 10


@pytest.fixture
def guarded_scan(monkeypatch):
    """Fail, rather than hang, if the loop stops advancing: a scan that makes progress
    runs the sequential test at most twice per firing, and there are at most ``n``
    firings. Returns the call counter; the test resets it before each input."""
    real = dc._scan_to_threshold
    calls = [0]

    def counting(z, start, *args, **kwargs):
        calls[0] += 1
        assert calls[0] <= 2 * z.size + 10, "the scan is not advancing"
        return real(z, start, *args, **kwargs)

    monkeypatch.setattr(dc, "_scan_to_threshold", counting)
    return calls


def _adversarial_inputs():
    rng = np.random.default_rng(41)
    open_at_end = np.zeros(3000)
    open_at_end[2800:] = 8.0
    ramped_open = np.zeros(1000)
    ramped_open[900:910] = np.linspace(1.0, 10.0, 10)
    ramped_open[910:] = 10.0
    return {
        "a constant deep array": (np.full(5000, 10.0), 0.75, 28.0),
        "an event open at the end": (open_at_end, 0.75, 28.0),
        "a ramped event open at the end": (ramped_open, 0.75, 28.0),
        "one deep sample": (np.array([50.0]), 0.75, 28.0),
        "nothing at all": (np.zeros(0), 0.75, 28.0),
        "a flat trace": (np.zeros(4000), 0.75, 28.0),
        "noise at a very low h": (rng.normal(0.0, 1.0, 4000), 0.1, 0.2),
        "noise at a low k and h": (rng.normal(0.0, 1.0, 4000), 0.3, 1.0),
    }


@pytest.mark.parametrize("rejoin", [False, True])
@pytest.mark.parametrize("end_rule,start_rule", PAIRS)
def test_the_scan_ends_on_adversarial_input(guarded_scan, end_rule, start_rule, rejoin):
    for name, (z, k, h) in _adversarial_inputs().items():
        guarded_scan[0] = 0
        found = cusum_onset_recovery_regions(
            z, k, h, end_rule=end_rule, start_rule=start_rule, rejoin=rejoin)
        _check_regions(found, z.size)
        if name == "a constant deep array":
            assert found.regions == [(0, 4999)] and found.n_open_at_end == 1
        if name == "an event open at the end":
            assert found.regions == [(2800, 2999)] and found.n_open_at_end == 1
        if name in ("nothing at all", "a flat trace"):
            assert found.regions == [] and found.n_rejoined == 0
        if name == "one deep sample":
            assert found.regions == [(0, 0)] and found.n_open_at_end == 1
        if name == "noise at a very low h":
            assert len(found.regions) + found.n_rejoined > 100       # it really fired densely


# ================================================================================
# 5. through the detector: a stepped blockade
# ================================================================================

def test_a_stepped_blockade_is_two_rows_as_shipped_and_one_with_rejoin():
    """Merging off. The second level (7.2 sigma) is 4.8 below the frozen 12, so the shipped
    scan closes the first region at the step and picks the rest up seven samples later."""
    cur = _stepped_blockades()
    df, prov = _run(cur)
    assert _rows(df) == [(2000, 2100), (2107, 2500), (6000, 6100), (6107, 6500),
                         (10_000, 10_300)]
    assert prov["n_cusum_firings"] == 5

    df_j, prov_j = _run(cur, cusum_rejoin=True)
    assert _rows(df_j) == [(2000, 2500), (6000, 6500), (10_000, 10_300)]
    assert prov_j["cusum_rejoin"] is True
    assert prov_j["n_cusum_rejoined"] == 2
    assert prov_j["n_cusum_firings"] == 3
    # the onset firings are the same five: three regions and the two pieces folded in
    assert prov_j["n_cusum_firings"] + prov_j["n_cusum_rejoined"] == prov["n_cusum_firings"]
    assert "cusum_edges" not in prov_j
    assert df_j["dwell_s"].iloc[0] == pytest.approx(500 / FS)


def test_rejoin_does_not_depend_on_the_merge_step_and_the_default_does():
    cur = _stepped_blockades()
    merged, _ = _run(cur, merge_gap_s=5e-4)
    assert _rows(merged) == [(2000, 2500), (6000, 6500), (10_000, 10_300)]      # merge joins

    on, _ = _run(cur, merge_gap_s=5e-4, cusum_rejoin=True)
    off, _ = _run(cur, merge_gap_s=None, cusum_rejoin=True)
    assert _rows(on) == _rows(off) == _rows(merged)


def test_cusum_edges_places_the_rows_edges_and_is_stamped_when_it_is_not_classic():
    lead = _dithered_current(20_000, [(5000, 5009, 2.0), (5010, 5039, 12.0)])
    starts = {}
    for edges in CUSUM_EDGES:
        df, prov = _run(lead, cusum_edges=edges)
        starts[edges] = _rows(df)
        assert ("cusum_edges" in prov) == (edges != "classic")
        if edges != "classic":
            assert prov["cusum_edges"] == edges
        assert "cusum_rejoin" not in prov and "n_cusum_rejoined" not in prov
    assert starts["classic"] == starts["half_level"] == [(5000, 5040)]    # lead-in kept
    assert starts["half_own"] == [(5010, 5040)]                           # lead-in cut off

    # half_level hands the samples between a step and its confirmation to the first
    # region, so the two rows touch; the merge step then joins them
    cur = _stepped_blockades()
    df, _ = _run(cur, cusum_edges="half_level")
    assert _rows(df)[:2] == [(2000, 2107), (2107, 2500)]


def test_rejoin_and_the_edge_rules_together_stamp_both_and_keep_the_same_firings():
    cur = _stepped_blockades()
    onset_firings = set()
    for edges in CUSUM_EDGES:
        df, prov = _run(cur, cusum_edges=edges, cusum_rejoin=True)
        assert prov["cusum_rejoin"] is True and type(prov["n_cusum_rejoined"]) is int
        assert ("cusum_edges" in prov) == (edges != "classic")
        assert [key for key in prov if key in ("cusum_end_rule", "cusum_start_rule")] == []
        onset_firings.add(prov["n_cusum_firings"] + prov["n_cusum_rejoined"])
        assert len(df) == 3
    assert onset_firings == {5}


def test_the_empty_table_path_stamps_the_settings_that_are_on():
    cur = I0 + np.random.default_rng(33).normal(0.0, 15.0, 30_000)
    df, prov = _run(cur, cusum_k=3.0, cusum_h=60.0, cusum_edges="half_own", cusum_rejoin=True)
    assert len(df) == 0
    assert prov["cusum_edges"] == "half_own"
    assert prov["cusum_rejoin"] is True and prov["n_cusum_rejoined"] == 0


def _gated_trace():
    """Stepped blockades, a plain event, two events 10 samples apart (merged), two
    five-sample events (too short) and one inside the excluded region."""
    return _dithered_current(40_000, [
        (2000, 2099, 12.0), (2100, 2499, 7.2),
        (6000, 6099, 12.0), (6100, 6499, 7.2),
        (10_000, 10_299, 10.0),
        (14_000, 14_099, 10.0), (14_110, 14_209, 10.0),
        (18_000, 18_004, 10.0), (19_000, 19_004, 10.0),
        (30_000, 30_299, 10.0),
    ])


@pytest.mark.parametrize("cusum_rejoin", [False, True])
@pytest.mark.parametrize("cusum_edges", CUSUM_EDGES)
def test_the_audit_trail_balances_with_every_setting(cusum_edges, cusum_rejoin):
    """firings - merged - short - excluded == events, with the head still the number of
    regions the core returned (``n_cusum_firings``); the onset firings are that plus the
    pieces folded in."""
    cur = _gated_trace()
    exclude = [(30_050 / FS, 30_100 / FS)]
    df, prov = detect_events_cusum(
        cur, FS, baseline=I0, polarity=-1, merge_gap_s=5e-4, min_dwell_s=2e-4,
        exclude_regions=exclude, cusum_edges=cusum_edges, cusum_rejoin=cusum_rejoin)
    assert prov["n_cusum_firings"] - prov["n_merged"] - prov["n_rejected_short"] \
        - prov["n_rejected_excluded"] == prov["n_events"] == len(df) == 4
    assert prov["n_merged"] >= 1 and prov["n_rejected_short"] == 2
    assert prov["n_rejected_excluded"] == 1
    # ten onset firings: two per stepped blockade, one for the plain event, two for the
    # pair, two too short and one excluded; rejoin folds the second piece of each
    # stepped blockade into its first and the regions the core returns number eight
    assert prov["n_cusum_firings"] + prov.get("n_cusum_rejoined", 0) == 10
    if cusum_rejoin:
        assert prov["n_cusum_rejoined"] == 2 and prov["n_cusum_firings"] == 8
    else:
        assert "n_cusum_rejoined" not in prov and prov["n_cusum_firings"] == 10


# ================================================================================
# 6. refusals
# ================================================================================

@pytest.mark.parametrize("bad", ["bounded", "relevel", "half_amplitude", "half_level_always",
                                 "half_own_always", "Page", "", None, 1])
def test_an_unknown_edge_rule_is_refused_naming_the_allowed_values(bad):
    z = np.zeros(100)
    with pytest.raises(ValueError, match=r"end_rule must be one of .*page.*half_level.*half_own"):
        cusum_onset_recovery_regions(z, 0.75, 28.0, end_rule=bad)
    with pytest.raises(ValueError, match=r"start_rule must be one of .*page.*half_level.*half_own"):
        cusum_onset_recovery_regions(z, 0.75, 28.0, start_rule=bad)


@pytest.mark.parametrize("bad", ["page", "Classic", "half_level_always", "bounded", "", None, 0])
def test_an_unknown_cusum_edges_is_refused_listing_the_three_values(bad):
    cur = I0 + np.random.default_rng(34).normal(0.0, 15.0, 5000)
    with pytest.raises(ValueError, match=r"cusum_edges must be one of .*classic.*half_level.*half_own"):
        _run(cur, cusum_edges=bad)


def test_a_rule_is_refused_before_any_work_is_done():
    """Even on an empty array, so a bad name cannot hide behind a trace with no firing."""
    with pytest.raises(ValueError, match="end_rule"):
        cusum_onset_recovery_regions(np.zeros(0), 0.75, 28.0, end_rule="nope")


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_the_end_margin_must_be_finite_and_not_negative(bad):
    with pytest.raises(ValueError, match="end_margin"):
        cusum_onset_recovery_regions(np.zeros(100), 0.75, 28.0, end_margin=bad)


# ================================================================================
# 7. the opposite pass runs the same finder
# ================================================================================

def test_the_opposite_pass_receives_the_same_rules_and_the_same_rejoin(monkeypatch):
    calls = _record_core_calls(monkeypatch)
    cur = _stepped_blockades()

    _run(cur, cusum_edges="half_own", cusum_rejoin=True)
    forward, opposite = calls
    assert forward == opposite == {
        "end_rule": "half_own", "start_rule": "half_own", "end_margin": 0.0, "rejoin": True}

    calls.clear()
    _run(cur, cusum_edges="half_level")
    forward, opposite = calls
    assert forward == opposite == {
        "end_rule": "half_level", "start_rule": "half_level", "end_margin": 0.0, "rejoin": False}

    calls.clear()
    _run(cur, cusum_rejoin=True)
    forward, opposite = calls
    assert forward == opposite == {
        "end_rule": "page", "start_rule": "page", "end_margin": 0.0, "rejoin": True}


def test_the_margin_is_the_detectors_own_low_pass_rise_in_samples(monkeypatch):
    calls = _record_core_calls(monkeypatch)
    cur = I0 + np.random.default_rng(35).normal(0.0, 15.0, 40_000)
    for a in (5000, 15_000, 25_000):
        cur[a:a + 300] -= 150.0
    _run(cur, filter_cutoff_hz=8000.0, cusum_edges="half_level")
    forward, opposite = calls
    assert forward == opposite
    assert forward["end_margin"] > 0.0
    _run(cur, filter_cutoff_hz=8000.0)                       # the default: nothing passed
    assert calls[2:] == [{}, {}]
    from nanoscope.analysis.filters import measure_rise_time
    assert forward["end_margin"] == pytest.approx(
        float(measure_rise_time(FS, 8000.0, order=8, kind="bessel")) * FS)


def test_the_opposite_helper_forwards_its_keywords_only_when_one_is_in_force(monkeypatch):
    seen: list[dict] = []

    def stand_in(z, k, h, **kwargs):
        seen.append({key: v for key, v in kwargs.items() if key != "cancel"})
        return CusumRegions([], 0)

    monkeypatch.setattr(dc, "cusum_onset_recovery_regions", stand_in)
    common = dict(fs=FS, merge_gap_s=None, min_samples=1, ex=[],
                  forward_starts=np.zeros(0, dtype=np.int64),
                  forward_ends=np.zeros(0, dtype=np.int64), cancel=None)
    dc._opposite_direction_counts(np.zeros(100), 0.75, 28.0, **common)
    dc._opposite_direction_counts(np.zeros(100), 0.75, 28.0, **common,
                                  end_rule="page", start_rule="page", end_margin=3.0)
    dc._opposite_direction_counts(np.zeros(100), 0.75, 28.0, **common,
                                  end_rule="half_level", start_rule="half_own", end_margin=2.5)
    dc._opposite_direction_counts(np.zeros(100), 0.75, 28.0, **common, rejoin=True)
    assert seen == [
        {},
        {},
        {"end_rule": "half_level", "start_rule": "half_own", "end_margin": 2.5, "rejoin": False},
        {"end_rule": "page", "start_rule": "page", "end_margin": 0.0, "rejoin": True},
    ]
