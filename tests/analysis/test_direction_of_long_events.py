"""Which way the events run, where they are long or fill much of the recording.

On Auto a blockade of 70 to 500 ms could turn a run upside down: the windows the direction was
voted in see only the two edges of such an event, one each way, and over a baseline that follows it
the open pore between two events is what stands out. Detect then listed the open stretches. Now
brief excursions and long ones are asked apart, and what the recording's own excursions say is not
overturned by the residual. Where the trace reads as well one way as the other, the run stops and
says what to set.

Synthetic data only: every trace is built here, with its answer.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import lfilter

import nanoscope  # noqa: F401
from nanoscope.analysis import manual_events, ml_detect
from nanoscope.analysis.baseline import (
    DEFAULT_BASELINE, baseline_wander_result, characterisation_baseline, derive_polarity,
    estimated_wander, measured_polarity, remove_baseline_wander)
from nanoscope.analysis.baseline_probe import probe_and_propose
from nanoscope.analysis.context import SimpleAnalysisContext
from nanoscope.analysis.detect import (
    DirectionUnclearError, detect_events, detect_polarity, direction_question,
    forced_polarity_warning)
from nanoscope.analysis.detect_cusum import detect_events_cusum
from nanoscope.analysis.filters import lowpass, savgol
from nanoscope.analysis.ml_modules import MLDetect
from nanoscope.analysis.modules import (
    DetectCusum, DetectSchmitt, detection_signal, detection_signal_key, preprocess_for_detection)
from nanoscope.core.document import CalibratedChannel
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta

FS = 20_000.0
N = 600_000                                    # 30 s
DEPTH, NOISE = 300.0, 10.0
DETECTORS = [detect_events, detect_events_cusum]
UNCLEAR = "The direction of the events cannot be measured on this recording: "


def _pore(dwell_s, share, step=DEPTH, *, level=-1000.0, n=N, seed=4, room=0.6):
    """An open pore at ``level`` that spends ``share`` of the time in events of ``dwell_s`` that
    move the current by ``step``, and the spans of the events. A blockade moves it toward zero."""
    rng = np.random.default_rng(seed)
    x = level + rng.normal(0.0, NOISE, n)
    dwell = int(dwell_s * FS)
    period, spans = dwell / share, []
    for i in range(int((n - 2_000) / period)):
        start = 1_000 + int(i * period) + int(rng.integers(0, max(1, int((period - dwell) * room))))
        x[start:start + dwell] += step
        spans.append((start, start + dwell))
    return x, spans


def _f32(x):
    return np.ascontiguousarray(x, dtype=np.float32)


def _context(x, params):
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    return SimpleAnalysisContext(
        channel=CalibratedChannel(info=info, data=_f32(x), units="pA", sample_rate_hz=FS, t0_s=0.0),
        meta=RecordingMeta(path=Path("synthetic.dat"), format_name="synthetic", n_samples=x.size,
                           sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                           channels=(info,), t0_s=0.0),
        params=params)


# -- the first reading -------------------------------------------------------------------------------

@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
@pytest.mark.parametrize("dwell_ms, share", [
    *((ms, share) for ms in (40, 70, 150, 500) for share in (0.10, 0.30, 0.45)),
    # events as long as the narrowest windows, filling nearly half of the time
    *((ms, share) for ms in (3, 5, 8, 20) for share in (0.46, 0.475)),
])
def test_blockades_of_any_length_are_read_as_blockades(dwell_ms, share, sign):
    x, _ = _pore(dwell_ms * 1e-3, share)
    known = measured_polarity(_f32(sign * x), FS)
    assert (int(known), known.question) == (sign, None)


def _with_brief_events(x, rng, step, spacing_s=0.05, dwell_s=1e-3):
    for start in range(1_500, x.size - 1_500, int(spacing_s * FS)):
        start += int(rng.integers(0, int(spacing_s * FS / 2)))
        x[start:start + int(dwell_s * FS)] += step
    return x


def _drifting(rng):
    """Brief blockades on a level that drifts by twice their depth."""
    t = np.linspace(0.0, 1.0, N)
    x = -1000.0 + 300.0 * np.sin(2 * np.pi * 1.3 * t) + rng.normal(0.0, NOISE, N)
    return _with_brief_events(x, rng, 150.0)


def _gating(rng, step=-350.0, lasts_s=0.15, every_s=0.4):
    """Brief blockades on a pore that steps between two open levels."""
    x = -1000.0 + rng.normal(0.0, NOISE, N)
    for start in range(0, N, int(every_s * FS)):
        x[start:start + int(lasts_s * FS)] += step
    return _with_brief_events(x, rng, 150.0)


def _flickering(rng):
    """Blockades of 150 ms that reopen halfway, briefly, again and again."""
    x, spans = _pore(0.15, 0.25)
    for start, stop in spans:
        for at in range(start + 200, stop - 200, 400):
            x[at:at + 30] -= 0.6 * DEPTH
    return x


@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
@pytest.mark.parametrize("scene", [_drifting, _gating, _flickering])
def test_drift_gating_and_flicker_do_not_turn_the_reading(scene, sign):
    x = scene(np.random.default_rng(8))
    known = measured_polarity(_f32(sign * x), FS)
    assert (int(known), known.question) == (sign, None)


@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
@pytest.mark.parametrize("dwell_ms", [70, 150])
def test_a_cut_of_about_a_second_is_read_like_a_longer_one(dwell_ms, sign):
    """Too short for most of the windows, so the first one used to settle the vote alone."""
    for seconds in (1.1, 1.3):
        for seed in range(4):
            x, spans = _pore(dwell_ms * 1e-3, 0.4, n=int(seconds * FS), seed=seed)
            assert len(spans) >= 2 and int(measured_polarity(_f32(sign * x), FS)) == sign


# -- a few events, and something slow beside them ----------------------------------------------------

def _wander(rng):
    """The slow wander of an ordinary pore: some tens of pA over seconds."""
    knots = np.arange(0, N + int(0.5 * FS), int(0.5 * FS))
    return np.interp(np.arange(N), knots, 60.0 * rng.normal(0.0, 1.0, knots.size))


def _with_a_few_events(x, count, step=240.0, dwell_s=2e-3):
    spans = []
    for start in np.linspace(20_000, N - 60_000, count).astype(int):
        x[start:start + int(dwell_s * FS)] += step
        spans.append((int(start), int(start) + int(dwell_s * FS)))
    return x, spans


def _runs_as_given(detect, x, sign, spans, **options):
    """An Auto run lists what one with the direction given lists; Schmitt's is every event."""
    table, info = detect(x, FS, **options)
    given, _ = detect(x, FS, polarity=sign, **options)
    assert info["polarity"] == info["baseline_polarity"] == sign
    for column in ("start_idx", "end_idx", "depth_pA", "baseline_pA", "accepted"):
        np.testing.assert_array_equal(table[column], given[column])
    first, last = table["start_idx"].to_numpy(), table["end_idx"].to_numpy()
    if detect is detect_events:
        assert all(((first < stop) & (last > start)).any() for start, stop in spans)
    return table


def _slow_raises(x, step=-100.0, lasts_s=0.5):
    for start in (int(0.31 * N), int(0.72 * N)):
        x[start:start + int(lasts_s * FS)] += step
    return x


@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
@pytest.mark.parametrize("beside", ["slow raises", "wander"])
@pytest.mark.parametrize("detect", DETECTORS)
def test_a_few_brief_blockades_outweigh_what_is_slow(detect, beside, sign):
    for seed in range(3):
        rng = np.random.default_rng(seed)
        x = -1000.0 + rng.normal(0.0, NOISE, N)
        x = _slow_raises(x) if beside == "slow raises" else x + _wander(rng)
        x, spans = _with_a_few_events(x, 6)
        _runs_as_given(detect, _f32(sign * x), sign, spans, min_dwell_s=5e-4)


@pytest.mark.parametrize("step", [DEPTH, -DEPTH], ids=["blockades", "raises"])
@pytest.mark.parametrize("detect", DETECTORS)
def test_spikes_do_not_outvote_events_the_baseline_does_not_follow(detect, step):
    """25 ms events, and twice as many spikes of 0.5 ms the other way: more of them, in less time."""
    x, spans = _pore(0.025, 0.05, step)
    for (_, end), (start, _) in zip(spans, spans[1:]):
        for third in (1, 2):
            at = end + third * (start - end) // 3
            x[at:at + 10] -= 0.5 * step
    _runs_as_given(detect, _f32(x), int(np.sign(step)), spans, min_dwell_s=5e-3)


@pytest.mark.parametrize("detect", DETECTORS)
def test_a_spike_or_two_do_not_turn_the_reading_of_long_blockades(detect):
    """An electrical spike may be many times as high as the blockades are deep."""
    for depth in (70.0, 300.0):
        for height in (1.0, 4.0):
            x, spans = _pore(0.15, 0.15, depth)
            for start in ((spans[4][1] + spans[5][0]) // 2, (spans[20][1] + spans[21][0]) // 2):
                x[start:start + 20] -= height * depth
            table, info = detect(_f32(x), FS, min_dwell_s=5e-4)
            assert info["polarity"] == 1 and len(table)


@pytest.mark.parametrize("dwell_s, share, spikes", [(0.1, 0.1, 120), (0.07, 0.1, 200), (0.3, 0.2, 60)])
@pytest.mark.parametrize("detect", DETECTORS)
def test_spikes_that_run_both_ways_say_nothing(detect, dwell_s, share, spikes):
    """As many up as down, 0.5 ms each and between the blockades, and more than there are blockades."""
    for seed in (4, 5):
        x, spans = _pore(dwell_s, share, seed=seed)
        taken = np.zeros(N, dtype=bool)
        for start, stop in spans:
            taken[start - 100:stop + 100] = True
        free = [at for at in np.random.default_rng(seed).integers(500, N - 500, 5 * spikes)
                if not taken[at - 20:at + 30].any()]
        for i, at in enumerate(free[:2 * spikes]):
            x[at:at + 10] += DEPTH if i % 2 else -DEPTH
        _runs_as_given(detect, _f32(x), 1, spans, min_dwell_s=5e-4)


@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
@pytest.mark.parametrize("dwell_s, share, step, smooth", [
    (2.5e-4, 0.015, 400.0, lambda x: savgol(x, FS, window_s=5e-4, polyorder=3)),
    (2.5e-4, 0.015, 400.0, lambda x: savgol(x, FS, window_s=1e-3, polyorder=3)),
    (0.04, 0.2, 200.0, lambda x: lowpass(x, FS, 100.0, order=8, kind="butter")),
], ids=["brief, narrow window", "brief, usual window", "long, sharp low-pass"])
@pytest.mark.parametrize("detect", DETECTORS)
def test_the_lobes_a_smoothing_filter_leaves_are_not_events(
        detect, dwell_s, share, step, smooth, sign):
    """One before and one after each event, the other way: twice as many as there are events."""
    for seed in (4, 5, 6):
        x, spans = _pore(dwell_s, share, step, n=250_000, seed=seed)
        _runs_as_given(detect, smooth(_f32(sign * x)), sign, spans, min_dwell_s=1e-4)


@pytest.mark.parametrize("detect", DETECTORS)
def test_a_recording_with_no_events_is_not_asked_about(detect):
    for seed in range(4):
        rng = np.random.default_rng(seed)
        detect(_f32(1000.0 + rng.normal(0.0, NOISE, N) + _wander(rng)), FS, min_dwell_s=5e-4)


@pytest.mark.parametrize("level, step", [(0.0, -240.0), (1000.0, 240.0), (1000.0, -240.0)],
                         ids=["down, no zero", "up", "down"])
@pytest.mark.parametrize("detect", DETECTORS)
def test_brief_events_are_not_lost_beside_slow_excursions_the_other_way(detect, level, step):
    """Every one leaves from the level the current is on most of the time, and none lies within a
    slow excursion."""
    rng = np.random.default_rng(6)
    x = level + rng.normal(0.0, NOISE, N)
    slow = np.zeros(N, dtype=bool)
    for at in np.linspace(0.12, 0.85, 3):
        start = int(at * N)
        x[start:start + int(0.3 * FS)] -= step / 3
        slow[start - 1_000:start + int(0.3 * FS) + 1_000] = True
    spans = []
    for start in np.arange(3_000, N - 3_000, int(0.2 * FS)):
        if not slow[start - 100:start + 100].any():
            x[start:start + int(1e-3 * FS)] += step
            spans.append((start, start + int(1e-3 * FS)))
    _runs_as_given(detect, _f32(x), int(np.sign(step)), spans, min_dwell_s=5e-4)


# -- what lies beside the events, and would turn the reading were it counted --------------------------

def _slowed(x, lasts_s):
    """``x`` behind a filter of this time constant."""
    keep = np.exp(-1 / (lasts_s * FS))
    return lfilter([1 - keep], [1, -keep], x)


def _slow_edges(seed, spans=None):
    """Edges of 4 ms: of the current's jumps, most are the ends of the gaps between blockades."""
    ideal = np.zeros(N)
    for start, stop in spans or _pore(0.04, 0.3, seed=seed)[1]:
        ideal[start:stop] = DEPTH
    return -1000.0 + _slowed(ideal, 4e-3) + np.random.default_rng(seed).normal(0.0, NOISE, N)


def _slow_edges_and_gaps_of_every_length(seed):
    rng, dwell, spans, at = np.random.default_rng(seed), int(0.04 * FS), [], 1_000
    while at < N - 3_000:
        spans.append((at, at + dwell))
        at += dwell + 20 + int(rng.exponential(0.06 * FS))
    return _slow_edges(seed, spans)


def _wandering(seed):
    """Blockades of 60 ms on a level that wanders by some 80 pA within seconds."""
    wander = _slowed(np.random.default_rng(seed).normal(0.0, 1.0, N), 1.0)
    return _pore(0.06, 0.4, seed=seed)[0] + 80.0 * wander / wander.std()


def _on_a_wave(dwell_s, share, height, cycles):
    def scene(seed):
        phase = 2 * np.pi * cycles * np.arange(N) / N + seed
        return _pore(dwell_s, share, seed=seed)[0] + height * np.sin(phase)
    return scene


def _on_steps(seed):
    """Three times the open level moves by a third of a blockade, for good."""
    rng = np.random.default_rng(1000 + seed)
    x = _pore(0.05, 0.05, seed=seed)[0]
    for start in (1, 2, 3):
        x[start * N // 4 + int(rng.integers(-9_000, 9_000)):] += rng.choice([-100.0, 100.0])
    return x


def _flipping(seed):
    """Brief blockades on a pore that flips to a second level and back, every 5 ms or so."""
    rng = np.random.default_rng(1000 + seed)
    x, at, up = -1000.0 + rng.normal(0.0, NOISE, N), 0, False
    while at < N:
        lasts = 20 + int(rng.exponential(5e-3 * FS))
        x[at:at + lasts] += 240.0 * up
        at, up = at + lasts, not up
    return _with_brief_events(x, rng, 100.0, dwell_s=2e-3)


def _stepping(seed):
    return _gating(np.random.default_rng(1000 + seed), -150.0, 0.05, 0.1)


def _few_raises(seed):
    """Of their edges, more run one way than the other, by chance."""
    return -_pore(0.1, 0.05, -100.0, n=200_000, seed=seed)[0]


@pytest.mark.parametrize("sign", [1, -1], ids=["events up", "events down"])
@pytest.mark.parametrize("scene, seeds", [
    (_slow_edges, (0, 1, 2)), (_wandering, (0, 2, 3)), (_on_steps, (2, 3, 4)), (_stepping, (0, 1)),
    (_flipping, (0, 1, 3)), (_few_raises, (0, 1)), (_on_a_wave(0.3, 0.1, 300.0, 8), (0, 1)),
    (_on_a_wave(0.3, 0.2, 600.0, 8), (4, 5)),
], ids=["slow edges", "wander", "level steps", "a second level", "flips", "a few raises", "a wave",
        "a high wave"])
def test_what_lies_beside_the_events_does_not_turn_the_reading(scene, seeds, sign):
    for seed in seeds:
        known = measured_polarity(_f32(sign * scene(seed)), FS)
        assert (int(known), known.question) == (sign, None), seed


@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
@pytest.mark.parametrize("scene", [_slow_edges, _slow_edges_and_gaps_of_every_length, _wandering])
@pytest.mark.parametrize("detect", DETECTORS)
def test_blockades_of_one_length_are_not_outvoted_by_the_jumps_beside_them(detect, scene, sign):
    """Counted alone, what jumps there runs the other way: a run on Auto would list the gaps, and
    the right Override would be doubted."""
    for seed in (0, 2):
        x = _f32(sign * scene(seed))
        assert detect(x, FS, min_dwell_s=5e-3)[1]["polarity"] == sign
        assert not detect(x, FS, min_dwell_s=5e-3, polarity=sign)[1].get("polarity_warning")


@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
def test_a_run_goes_by_the_excursions_its_own_threshold_reaches(sign):
    """Enter at 15 sigma: the many shallow excursions the other way are none of its events."""
    rng = np.random.default_rng(5)
    x = _with_brief_events(-1000.0 + rng.normal(0.0, NOISE, N), rng, -100.0, spacing_s=0.1)
    x, spans = _with_a_few_events(x, 60, DEPTH)
    x = _f32(sign * x)
    assert int(measured_polarity(x, FS)) == -sign
    _runs_as_given(detect_events, x, sign, spans, min_dwell_s=5e-4, k_in=15.0)
    assert not detect_events(x, FS, polarity=sign, min_dwell_s=5e-4,
                             k_in=15.0)[1].get("polarity_warning")


# -- a whole run -------------------------------------------------------------------------------------

def _events(table):
    """The middle samples and the depths of a table's rows."""
    return ((table["start_idx"] + table["end_idx"]) // 2).to_numpy(), table["depth_pA"].to_numpy()


@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
@pytest.mark.parametrize("dwell_ms, share", [(70, 0.2), (70, 0.45), (150, 0.3), (300, 0.45),
                                             (500, 0.3)])
@pytest.mark.parametrize("detect", DETECTORS)
def test_with_the_windows_the_recording_asks_for_auto_finds_every_long_blockade(
        detect, dwell_ms, share, sign):
    """Estimate window settings, Use proposed windows, Detect."""
    x, spans = _pore(dwell_ms * 1e-3, share)
    x = _f32(sign * x)
    proposal = probe_and_propose(x, FS)
    assert proposal.probe.polarity == sign
    table, info = detect(x, FS, min_dwell_s=5e-3, baseline_config=proposal.config)

    assert info["polarity"] == info["baseline_polarity"] == sign
    assert info["polarity_source"] == "measured"
    middles, depths = _events(table)
    found = [np.flatnonzero((middles >= start) & (middles < stop)) for start, stop in spans]
    assert min(map(len, found)) >= 1 and sum(map(len, found)) == len(table)
    np.testing.assert_allclose([depths[rows].max() for rows in found], DEPTH, atol=3.0)


@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
@pytest.mark.parametrize("dwell_ms, share", [(70, 0.2), (70, 0.45), (150, 0.4), (300, 0.4)])
@pytest.mark.parametrize("detect", DETECTORS)
def test_a_baseline_that_follows_the_blockades_does_not_list_the_open_stretches(
        detect, dwell_ms, share, sign):
    x, spans = _pore(dwell_ms * 1e-3, share)
    x = _f32(sign * x)
    table = _runs_as_given(detect, x, sign, (), min_dwell_s=5e-3)
    blocked = np.zeros(x.size, dtype=bool)
    for start, stop in spans:
        blocked[start:stop] = True
    middles, depths = _events(table)
    assert blocked[middles].all() and (depths > 0).all()


@pytest.mark.parametrize("detect", DETECTORS)
def test_a_run_the_recording_decided_says_what_it_rests_on(detect):
    x, spans = _pore(0.07, 0.45)
    x = _f32(x)
    known = measured_polarity(x, FS)
    assert (int(known), known.rests_on) == (1, "long")
    _, info = detect(x, FS, min_dwell_s=5e-3)
    evidence = info["polarity_evidence"]
    assert evidence["decided_by"] == "recording" and evidence["verdict"] == "measured"
    assert (evidence["polarity"], evidence["direction"], evidence["physical"]) == (1, "up", "blockade")
    # one vote: the counts are those of the excursions that decided, the residual's stay beside them
    assert (evidence["n_down"], evidence["n_up"]) == (known.n_down, known.n_up)
    assert evidence["n_up"] == pytest.approx(sum(b - a for a, b in spans), rel=0.05)
    assert evidence["n_down_runs"] > evidence["n_up_runs"]
    assert info["polarity_warning"].startswith("events up were measured on the recording itself")


def test_a_given_direction_is_not_doubted_where_the_recording_itself_agrees():
    x, _ = _pore(0.07, 0.45)
    x = _f32(x)
    # over the baseline of the usual windows the residual votes against the blockades ...
    followed = characterisation_baseline(x, FS, polarity=1).baseline
    vote, evidence = detect_polarity(x.astype(np.float64), followed, k=5.0)
    assert (vote, evidence["verdict"]) == (-1, "measured")
    assert "The Direction setting is forcing events up" in forced_polarity_warning(evidence, 1)
    # ... and the recording itself does not
    assert forced_polarity_warning(evidence, 1, x, FS) is None
    for detect in DETECTORS:
        assert not detect(x, FS, min_dwell_s=5e-3, polarity=1)[1].get("polarity_warning")


@pytest.mark.parametrize("dwell_s, share", [(0.01, 0.1), (0.04, 0.2), (0.07, 0.4), (0.2, 0.3), (1.0, 0.3)])
@pytest.mark.parametrize("detect", DETECTORS)
def test_the_wrong_direction_is_pointed_out_at_any_length(detect, dwell_s, share):
    """On a long blockade the run lists the open stretches, and the residual agrees with it."""
    for sign in (1, -1):
        x = _f32(sign * _pore(dwell_s, share)[0])
        for more in ({}, {"hp": True}):
            if more:
                module = DetectSchmitt if detect is detect_events else DetectCusum
                info = module().run(_context(x, {**HIGHPASS, "polarity": -sign})).payload.provenance
            else:
                info = detect(x, FS, min_dwell_s=5e-3, polarity=-sign)[1]
            assert info["polarity"] == -sign
            assert info["polarity_warning"].startswith(
                f"The Direction setting is forcing events {'down' if sign > 0 else 'up'}")


# -- where the trace reads either way, the run asks --------------------------------------------------

GIVE_THE_CURRENT = (
    " If the pore is blocked most of the time, also choose Known open-pore current under Edit "
    "baseline… on the Signal tab and enter that current in pA: without it most events are missed.")
BLOCKED_OR_RAISED = ("the current is further from zero than the level it is on most of the time. "
                     "Set Direction, on the Detect tab, to {} if the events are blockades, or to {} "
                     "if they raise the current.")
TWO_LEVELS = ("and it has no zero to tell the open pore by. Set Direction, on the Detect tab, to "
              "Down if the upper level is the open pore, or to Up if the lower one is.")


def _openings_of_every_length():
    """A pore blocked for 65 % of the time."""
    rng = np.random.default_rng(3)
    x = -1000.0 + rng.normal(0.0, NOISE, N)
    at = 500
    while at < N - 2_000:
        blocked = max(3, int(rng.exponential(0.0093 * FS)))
        x[at:at + blocked] += DEPTH
        at += blocked + max(3, int(rng.exponential(0.005 * FS)))
    return x


def _brief_against_long():
    """Excursions of 300 ms, with brief ones within them that go back most of the way, on a trace
    around zero: the events may be the long ones or the brief ones."""
    x, spans = _pore(0.3, 0.35, -DEPTH, level=0.0)
    for start, stop in spans:
        for at in range(start + 200, stop - 200, 300):
            x[at:at + 20] += 0.9 * DEPTH
    return x


@pytest.mark.parametrize("trace, says", [
    # further from zero for a fifth of the time: a pore blocked for four fifths, or raises
    (lambda: _pore(0.15, 0.2, -DEPTH)[0], BLOCKED_OR_RAISED.format("Up", "Down")),
    (lambda: _pore(0.15, 0.6)[0], BLOCKED_OR_RAISED.format("Up", "Down")),
    # the same of brief excursions, from a quarter of the time on
    (lambda: _pore(0.003, 0.33, -DEPTH)[0], BLOCKED_OR_RAISED.format("Up", "Down")),
    # level steps of 20 ms, a third of the time: as well the openings of a pore blocked for the rest
    (lambda: _gating(np.random.default_rng(8), -350.0, 0.02, 0.06), BLOCKED_OR_RAISED.format("Up", "Down")),
    # openings of 5 ms on average and of every length: no one window sees them all
    (lambda: _openings_of_every_length(), BLOCKED_OR_RAISED.format("Up", "Down")),
    # a trace around zero has nothing to tell the open pore by
    (lambda: _pore(0.15, 0.47, level=0.0)[0], TWO_LEVELS),
    (lambda: _brief_against_long(), "long excursions run down and the brief ones within them run up. "
     "Set Direction, on the Detect tab, to Down if the long ones are the events, or to Up "
     "if the brief ones are."),
], ids=["raised or blocked", "blocked most of the time", "brief", "level steps", "of every length",
        "no zero", "brief against long"])
def test_a_trace_that_reads_both_ways_is_asked_about_and_the_override_settles_it(trace, says):
    x = _f32(trace())
    known = measured_polarity(x, FS)
    assert known.question
    assert direction_question(known).startswith(UNCLEAR)
    assert direction_question(known).endswith(says + GIVE_THE_CURRENT)
    for detect in DETECTORS:
        with pytest.raises(DirectionUnclearError) as stopped:
            detect(x, FS, min_dwell_s=5e-4)
        assert str(stopped.value) == direction_question(known)
        assert stopped.value.likelier == int(known)
        for override in (-1, 1):
            table, info = detect(x, FS, min_dwell_s=5e-4, polarity=override)
            assert info["polarity"] == override
            # it did as it was told to, which is no reason to doubt it
            assert not info.get("polarity_warning")


@pytest.mark.parametrize("sign", [1, -1], ids=["blocked", "raised"])
@pytest.mark.parametrize("dwell_s, share", [(0.003, 0.6), (0.02, 0.6), (0.02, 0.85), (0.15, 0.7)])
@pytest.mark.parametrize("detect", DETECTORS)
def test_with_the_open_pore_current_given_a_run_needs_no_override(detect, dwell_s, share, sign):
    """What the question tells a person whose pore is not open most of the time. The Override alone
    does not do: it leaves the automatic baseline on the level the pore is on most of the time."""
    x, spans = _pore(dwell_s, share, sign * DEPTH)
    x = _f32(x)
    given = replace(DEFAULT_BASELINE, open_pore_reference={
        "version": 1, "mode": "constant", "current_pA": -1000.0})

    def run(**more):
        table, info = detect(x, FS, min_dwell_s=5e-4, **more)
        starts, ends = table["start_idx"].to_numpy(), table["end_idx"].to_numpy()
        return info, np.mean([bool(np.any(
            np.minimum(ends, stop) - np.maximum(starts, start) >= 0.8 * (stop - start)))
            for start, stop in spans])

    assert run(polarity=sign)[1] < 0.35
    info, found = run(baseline_config=given)
    assert info["polarity"] == sign and found > 0.7
    # over that current the run knows which Override is right, whatever the recording looks like
    assert not run(baseline_config=given, polarity=sign)[0].get("polarity_warning")
    assert run(baseline_config=given, polarity=-sign)[0]["polarity_warning"].startswith(
        f"The Direction setting is forcing events {'down' if sign > 0 else 'up'}")
    assert _contract(x, config=given).polarity == sign


@pytest.mark.parametrize("dwell_s, share", [(0.15, 0.10), (0.003, 0.11), (0.003, 0.24)])
def test_events_that_raise_the_current_for_less_of_the_time_are_read_as_they_run(dwell_s, share):
    known = measured_polarity(_f32(_pore(dwell_s, share, -DEPTH)[0]), FS)
    assert (int(known), known.question) == (-1, None)


@pytest.mark.parametrize("lasts_s", [0.15, 0.25, 0.39, 0.6])
@pytest.mark.parametrize("detect", DETECTORS)
def test_a_recording_of_a_fraction_of_a_second_is_not_asked_about_sooner(detect, lasts_s):
    """Raises of 0.5 ms for 15 % of the time are brief ones, however short the recording is."""
    rng = np.random.default_rng(4)
    x = -1000.0 + rng.normal(0.0, NOISE, int(lasts_s * FS))
    spans = [(start, start + 10) for start in np.arange(60, x.size - 80, 66) + rng.integers(0, 40)]
    for start, stop in spans:
        x[start:stop] -= 160.0
    table = _runs_as_given(detect, _f32(x), -1, spans, min_dwell_s=1e-4)
    assert len(table) >= 0.9 * len(spans)


@pytest.mark.parametrize("detect", DETECTORS)
def test_what_is_excluded_has_no_say_in_the_direction(detect):
    out = {"exclude_regions": [(9.5, 20.5)], "min_dwell_s": 5e-4}

    # one long raise beside many brief ones: a question, unless it is left out
    x, _ = _pore(1e-3, 0.05, -160.0)
    x[int(10 * FS):int(15 * FS)] -= 160.0
    with pytest.raises(DirectionUnclearError):
        detect(_f32(x), FS, min_dwell_s=5e-4)
    assert detect(_f32(x), FS, **out)[1]["polarity"] == -1

    # interference the other way, more often than the pore has events
    x, spans = _pore(1e-3, 0.01, 240.0)
    beats = np.arange(int(10 * FS), int(20 * FS), int(6e-3 * FS))
    for at in beats + np.random.default_rng(2).integers(0, int(4e-3 * FS), beats.size):
        x[at:at + 15] -= 300.0
    assert detect(_f32(x), FS, min_dwell_s=5e-4)[1]["polarity"] == -1
    table, info = detect(_f32(x), FS, **out)
    outside = [span for span in spans if span[1] < 9.5 * FS or span[0] > 20.5 * FS]
    assert info["polarity"] == 1 and 0.9 * len(outside) <= len(table) <= len(outside)
    assert not info["polarity_warning"]

    # nor is a direction the person gave doubted for it
    assert detect(_f32(x), FS, polarity=1, min_dwell_s=5e-4)[1]["polarity_warning"]
    given = detect(_f32(x), FS, polarity=1, **out)[1]
    assert not given["polarity_warning"] and given["polarity_evidence"]["direction"] == "up"


def test_a_question_at_the_runs_own_threshold_is_put_aside_where_the_usual_one_settles_it():
    """Enter at 25 sigma: the blockades of 20 sigma no longer count, and what is left are a few
    deep ones the other way."""
    rng = np.random.default_rng(2)
    x, _ = _pore(0.003, 0.2, 20 * NOISE)
    for start in rng.integers(1_000, N - 7_000, 25):
        x[start:start + 5_000] = -1000.0 - 40 * NOISE + rng.normal(0.0, NOISE, 5_000)
    x = _f32(x)
    assert measured_polarity(x, FS, k=25.0).question and not measured_polarity(x, FS).question
    for detect in DETECTORS:
        options = {"k_in": 25.0} if detect is detect_events else {}
        assert detect(x, FS, min_dwell_s=5e-4, **options)[1]["polarity"] == int(measured_polarity(x, FS))


# -- with High-pass on, events are found on one trace and measured on the other ---------------------

HIGHPASS = {"hp_enabled": True, "hp_cutoff_hz": 0.5, "min_dwell_s": 5e-4}


@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
@pytest.mark.parametrize("module", [DetectSchmitt, DetectCusum])
def test_the_recording_without_the_high_pass_settles_what_the_high_passed_one_cannot(module, sign):
    x, spans = _pore(0.3, 0.2)
    for start, stop in spans:
        for at in range(start + 200, stop - 200, 300):         # it reopens halfway, briefly
            x[at:at + 20] -= 0.6 * DEPTH
    x = _f32(sign * x)
    assert not measured_polarity(x, FS).question
    assert measured_polarity(preprocess_for_detection(x, FS, HIGHPASS), FS).question
    prov = module().run(_context(x, HIGHPASS)).payload.provenance
    assert (prov["polarity"], prov["polarity_source"]) == (sign, "measured")
    assert prov["candidate_localization_attempts"] == 1        # it took the likelier way, rightly


@pytest.mark.parametrize("module", [DetectSchmitt, DetectCusum])
def test_with_the_high_pass_on_the_same_question_is_asked(module):
    x = _f32(_pore(0.15, 0.2, -DEPTH)[0])
    with pytest.raises(DirectionUnclearError) as stopped:
        module().run(_context(x, HIGHPASS))
    assert str(stopped.value) == direction_question(measured_polarity(x, FS))


@pytest.mark.parametrize("module", [DetectSchmitt, DetectCusum])
def test_with_the_high_pass_on_a_direction_is_explained_and_doubted_alike(module):
    def said(x, **more):
        return module().run(_context(x, {**HIGHPASS, **more})).payload.provenance["polarity_warning"]

    x = _f32(_pore(0.07, 0.45)[0])
    assert said(x).startswith("events up were measured on the recording itself")
    assert not said(x, polarity=1)
    assert "The Direction setting is forcing events down" in said(_f32(_pore(0.01, 0.1)[0]), polarity=-1)


# -- the callers that cannot ask ---------------------------------------------------------------------

def _contract(x, *, config=DEFAULT_BASELINE, **kwargs):
    return manual_events.build_contract(x, FS, "pA", config=config, recording="r.dat",
                                        doc_id="d", channel=0, **kwargs)


@pytest.mark.parametrize("step", [-DEPTH, DEPTH], ids=["down", "up"])
def test_a_manual_table_takes_the_direction_of_its_first_event_where_a_run_would_ask(step):
    x, spans = _pore(0.05, 0.47, step, level=0.0)
    x = _f32(x)
    assert measured_polarity(x, FS).question == "two_levels"
    decided = _contract(x, marked=spans[:1]).provenance
    assert (decided["polarity"], decided["polarity_source"]) == (np.sign(step), "marked_events")
    # nothing is marked yet: the table opens, and its first event is still to decide
    assert _contract(x, marked=()).provenance["polarity_source"] == "measured_polarity"
    with pytest.raises(ValueError, match="cannot be measured on this recording"):
        _contract(x)


@pytest.fixture
def model_finds(monkeypatch):
    """A run of a model that finds just these events."""
    monkeypatch.setattr(ml_detect, "load_keras_model", lambda _path: ml_detect.KerasEventModel(
        model=SimpleNamespace(predict=lambda a, verbose=0: np.zeros(np.shape(a), np.float16)),
        window=1024, path="<fake>", mtime=0.0, input_shape=(None, 1024, 1),
        output_shape=(None, 1024, 1)))
    regions = ml_detect.ml_detect_regions

    def run(x, spans, **more):
        monkeypatch.setattr(ml_detect, "ml_detect_regions", lambda *args, **kwargs: (
            [(start, stop - 1) for start, stop in spans], *regions(*args, **kwargs)[1:]))
        found = MLDetect().run(_context(
            x, {"model_path": "/fake/model.keras", "enter": 0.5, "exit": 0.3, **more})).payload
        assert len(found.df) == len(spans)
        return found

    return run


def test_a_model_run_says_when_the_direction_is_in_doubt(model_finds):
    said = model_finds(*_pore(0.15, 0.2, -DEPTH)).provenance["polarity_warning"]
    assert "is in doubt: for 20 % of the time the current is further from zero" in said
    assert said.endswith("Check the depths against the trace.")


def test_a_model_run_says_what_its_direction_rests_on(model_finds):
    found = model_finds(*_pore(0.07, 0.45)).provenance
    assert found["polarity"] == 1
    assert found["polarity_warning"].startswith("events up were measured on the recording itself")


def test_a_model_run_on_a_range_asks_the_range(model_finds):
    """The voltage is reversed after two thirds: what the recording says is wrong of the rest."""
    turned = 2 * N // 3
    x, spans = _pore(0.002, 0.004)
    x[turned:] *= -1.0
    assert int(measured_polarity(_f32(x), FS)) == 1
    for first, last, sign in ((0, turned, 1), (turned, N, -1)):
        found = model_finds(
            x, [(start - first, stop - first) for start, stop in spans if first <= start < last],
            range_source="view", range_start=first, range_stop=last)
        assert found.provenance["polarity"] == sign and len(found.df) > 15
        np.testing.assert_allclose(found.df["depth_pA"], DEPTH, atol=10.0)


def test_the_proposed_windows_read_a_busy_pore_the_right_way_round():
    """60 ms open, 40 ms blocked: read upside down, it proposed windows a tenth as long."""
    x, _ = _pore(0.04, 0.4)
    proposal = probe_and_propose(_f32(x), FS)
    assert proposal.probe.polarity == 1
    assert proposal.probe.state_dwell_s == pytest.approx(0.04, rel=0.1)
    assert proposal.config.base_s >= 0.2


# -- the Baseline drift stage ------------------------------------------------------------------------
#
# Three of its methods mask the events' side. On Auto they took it from the median of the whole
# trace, which a drift as large as the events, or events for two fifths of the time, turn round.

ONE_SIDED = ["masked_median", "percentile", "asls"]


def _on_a_drift(dwell_s, share):
    x, spans = _pore(dwell_s, share)
    return x + 200.0 * np.sin(2 * np.pi * 4 * np.arange(N) / N), spans


def _stage(method, polarity=None, **more):
    return {"detrend_enabled": True, "detrend_method": method, "polarity": polarity,
            "min_dwell_s": 1e-3, **more}


@pytest.mark.parametrize("highpass", [False, True], ids=["", "highpass"])
@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
@pytest.mark.parametrize("method", ONE_SIDED)
def test_on_auto_the_drift_stage_masks_the_side_the_events_run_to(method, sign, highpass):
    x, spans = _on_a_drift(0.1, 0.3)
    x = _f32(sign * x)
    more = {"hp_enabled": highpass, "hp_cutoff_hz": 0.5}
    auto = DetectSchmitt().run(_context(x, _stage(method, **more))).payload
    given = DetectSchmitt().run(_context(x, _stage(method, sign, **more))).payload
    assert auto.provenance["polarity"] == sign
    assert auto.df.equals(given.df)
    middles, depths = _events(auto.df)
    found = [np.flatnonzero((middles >= start) & (middles < stop)) for start, stop in spans]
    assert min(map(len, found)) >= 1
    np.testing.assert_allclose([depths[rows].max() for rows in found], DEPTH, atol=6.0)


def test_a_table_made_before_replays_the_side_it_was_made_with():
    x = _f32(-_on_a_drift(0.1, 0.3)[0])
    assert derive_polarity(x) == 1                        # the drift; the events run down
    old = remove_baseline_wander(x, FS, method="masked_median", polarity=1)
    new = remove_baseline_wander(x, FS, method="masked_median", polarity=-1)
    assert not np.array_equal(old, new)

    prov = dict(DetectSchmitt().run(_context(x, _stage("masked_median"))).payload.provenance)
    np.testing.assert_array_equal(detection_signal(x, FS, prov), new)
    before = {key: value for key, value in prov.items() if key != "detrend_direction_policy"}
    assert len(before) == len(prov) - 1
    np.testing.assert_array_equal(detection_signal(x, FS, before), old)
    assert detection_signal_key(prov) != detection_signal_key(before)
    # what the form asks for is what the next run does
    np.testing.assert_array_equal(preprocess_for_detection(x, FS, _stage("masked_median")), new)


def test_a_table_of_the_default_method_replays_alike_with_and_without_the_rule():
    x = _f32(-_on_a_drift(0.02, 0.1)[0])
    given = DetectSchmitt().run(_context(x, _stage("block_median", -1))).payload.provenance
    assert "detrend_direction_policy" not in given
    auto = dict(DetectSchmitt().run(_context(x, _stage("block_median"))).payload.provenance)
    here = detection_signal(x, FS, auto)
    del auto["detrend_direction_policy"]
    np.testing.assert_array_equal(detection_signal(x, FS, auto), here)


@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
def test_the_stage_says_that_it_eats_long_events_on_auto_too(sign):
    """Read the other way, its health called this one sound."""
    x, _ = _pore(0.3, 0.1)
    for polarity in (None, sign):
        health = baseline_wander_result(_f32(sign * x), FS, polarity=polarity).health
        assert health.polarity == sign
        assert not health.check("detrend_attenuation").ok


@pytest.mark.parametrize("sign", [1, -1], ids=["negative pore", "positive pore"])
@pytest.mark.parametrize("highpass", [False, True], ids=["", "highpass"])
def test_a_stage_that_worked_is_not_called_an_overshoot(highpass, sign):
    x, _ = _pore(0.07, 0.44)
    auto, given = (DetectSchmitt().run(_context(_f32(sign * x), _stage(
        "block_median", polarity, hp_enabled=highpass, hp_cutoff_hz=0.5))).payload.provenance
        for polarity in (None, sign))
    assert auto["detrend_warnings"] == given["detrend_warnings"]
    assert not [text for text in given["detrend_warnings"] if "health: overshoot" in text]


@pytest.mark.parametrize("method", ["block_median", *ONE_SIDED])
def test_the_drawn_wander_is_the_one_the_stage_takes_off(method):
    x = _f32(-_on_a_drift(0.1, 0.3)[0])
    drawn = estimated_wander(x, FS, method=method)
    taken = baseline_wander_result(x, FS, method=method).baseline
    np.testing.assert_array_equal(drawn, np.asarray(taken, dtype=np.float32))
