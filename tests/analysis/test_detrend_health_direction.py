"""The Detrend health check reads the detrended trace in the direction its events run.

THE DEFECT (found 2026-11-11, fixed 2026-11-30). The detrend stage judges its own work with
``baseline_health``, and that block reads the trace through a CANONICAL frame -- events down --
chosen by a polarity. With Direction = Auto the stage took that polarity from
``derive_polarity`` of the RAW trace. That function centres on the global median and sets its
5-sigma threshold from the trace's own MAD, so a trace whose slow drift is as big as the events
(a 20-25 pA span against 30 pA events and 2 pA noise, here) has a MAD wide enough that nothing
crosses the threshold at all, and it takes its documented no-evidence exit: ``+1``. A recording
whose events run DOWN was then judged in the frame of one whose events run up, the events became
``samples above +4 sigma``, and the stage reported "Detrend health: overshoot is 103.571: 725
samples above +4 sigma against 7 below" over a detrend that had done its job. A recording whose
events run UP was right only because ``+1`` is that exit's answer; on two random-walk baselines
(seeds 35 and 52 below) the same function answered -1 for events that run up, and they were
reported in the same way.

THE RULE NOW. Auto reads the direction off the recording's own excursions
(``measured_polarity``, 2026-12-24) and, where those do not settle it, off the DETRENDED trace
(``trace - baseline``), the frame ``derive_polarity`` assumes. An explicit Direction is the
user's and is never second-guessed: a wrong one is reported in its own frame, as it always was.
A one-sided estimator is handed the same direction; a table made before that is replayed with the
one it had (``test_direction_of_long_events``).

Synthetic traces only: a known open-pore level (either sign), drift, noise and square events.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from nanoscope.analysis.baseline import baseline_wander_result, collect_baseline_warnings
from nanoscope.analysis.modules import preprocess_for_detection

FS = 20_000.0
N = int(10 * FS)
DEPTH = 30.0          # pA, 15 sigma
NOISE = 2.0           # pA
WINDOW_S = 0.1        # a working detrend window for 3 ms events
SLOW_P2P = 120.0      # pA: four times the event depth


def _trace(base: float, event_dir: int, drift: str, seed: int = 0, *, dwell_s: float = 3e-3,
           n_events: int = 12) -> np.ndarray:
    """``base + drift + noise``, with ``n_events`` square events ``DEPTH`` toward ``event_dir``.

    ``drift``: ``"none"``; ``"slow"``, a ramp plus a slow sine that spans ``SLOW_P2P``; or
    ``"walk"``, a smoothed 100 Hz random walk spanning 100 pA, from ``seed``.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(N) / FS
    if drift == "slow":
        shape = 0.6 * (t / t[-1] - 0.5) + 0.4 * np.sin(2 * np.pi * t / (10.0 / 1.5))
        wander = SLOW_P2P * shape / np.ptp(shape)
    elif drift == "walk":
        steps = np.cumsum(rng.normal(size=1004))
        walk = np.convolve(steps, np.ones(5) / 5, mode="valid")[:1000]
        wander = np.interp(t, np.arange(1000) / 100.0, walk)
        wander = 100.0 * (wander - wander.mean()) / np.ptp(wander)
    else:
        wander = np.zeros(N)
    x = base + wander + rng.normal(0.0, NOISE, N)
    gap = N // n_events
    width = int(round(dwell_s * FS))
    for start in np.arange(n_events) * gap + gap // 3:
        x[start:start + width] += event_dir * DEPTH
    return x.astype(np.float32)


def _result(x: np.ndarray, polarity: int | None, window_s: float = WINDOW_S):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return baseline_wander_result(
            x, FS, method="block_median", window_s=window_s, polarity=polarity)


def _params(polarity: int | None, window_s: float = WINDOW_S) -> dict:
    return {"detrend_enabled": True, "detrend_method": "block_median",
            "detrend_window_s": window_s, "polarity": polarity}


def _door_notes(x: np.ndarray, polarity: int | None, window_s: float = WINDOW_S) -> list[str]:
    """What ``preprocess_for_detection`` -- the app's own door -- says about the detrend."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with collect_baseline_warnings() as sink:
            preprocess_for_detection(x, FS, _params(polarity, window_s))
    return [str(w) for w in sink if str(w).startswith("Detrend health")]


# ======================================================================================
# the reported case, its mirror, no drift, a baseline of either sign
# ======================================================================================

@pytest.mark.parametrize("base", [-100.0, 100.0], ids=["base-100pA", "base+100pA"])
@pytest.mark.parametrize("event_dir", [-1, 1], ids=["events-down", "events-up"])
@pytest.mark.parametrize("drift", ["slow", "none"])
def test_auto_is_judged_in_the_direction_the_events_run(base, event_dir, drift):
    """Both baseline signs, so both 'toward zero' and 'away from zero' events, each way."""
    res = _result(_trace(base, event_dir, drift), None)
    overshoot = res.health.check("overshoot")
    assert res.health.polarity == event_dir, (
        f"the health block was read with polarity {res.health.polarity:+d} over events that "
        f"run {'down' if event_dir < 0 else 'up'}: {overshoot.message[:90]}")
    assert overshoot.ok and overshoot.value < 0.05, overshoot.message


@pytest.mark.parametrize(
    "event_dir, seed",
    [(-1, 0), (-1, 1), (1, 35), (1, 52)],
    ids=["down-walk0", "down-walk1", "up-walk35", "up-walk52"])
def test_auto_is_judged_in_the_direction_the_events_run_on_a_wandering_baseline(event_dir, seed):
    """The defect is not only a down-events one: on these two random-walk baselines it is the
    events that run UP that were judged as if they ran down."""
    res = _result(_trace(-100.0, event_dir, "walk", seed), None)
    overshoot = res.health.check("overshoot")
    assert res.health.polarity == event_dir, overshoot.message[:90]
    assert overshoot.ok and overshoot.value < 0.05, overshoot.message


@pytest.mark.parametrize(
    "event_dir, drift, seed",
    [(-1, "slow", 0), (-1, "walk", 0), (1, "walk", 35)],
    ids=["down-slow", "down-walk", "up-walk"])
def test_the_detection_door_carries_no_overshoot_note_on_auto(event_dir, drift, seed):
    """End to end through ``preprocess_for_detection``: a working detrend says nothing
    about overshoot (``prov['detrend_warnings']`` and the Stats warnings read from here)."""
    notes = _door_notes(_trace(-100.0, event_dir, drift, seed), None)
    assert not [n for n in notes if "overshoot" in n], notes


@pytest.mark.parametrize("drift, seed", [("slow", 0), ("walk", 0), ("none", 0)])
def test_a_trace_and_its_negation_are_judged_as_mirrors(drift, seed):
    """Negating a recording negates its events and its drift: Auto must answer with the mirrored
    direction and the same verdict on every check, not with a default."""
    x = _trace(-100.0, -1, drift, seed)
    down, up = _result(x, None), _result((-x).astype(np.float32), None)
    assert (down.health.polarity, up.health.polarity) == (-1, 1)
    assert [c.level for c in down.health.checks] == [c.level for c in up.health.checks]
    assert (down.health.check("overshoot").value
            == pytest.approx(up.health.check("overshoot").value))


# ======================================================================================
# a REAL overshoot is still reported, whichever way the events run
# ======================================================================================

@pytest.mark.parametrize("event_dir", [-1, 1], ids=["events-down", "events-up"])
@pytest.mark.parametrize("drift", ["none", "slow"])
def test_a_detrend_that_really_overshoots_is_still_reported_on_auto(event_dir, drift):
    """A 20 ms window over 80 ms events rides into them: the baseline dives into each event and
    the trace then shoots past it on the way out. That is the overshoot the check exists for."""
    x = _trace(-100.0, event_dir, drift, dwell_s=0.08, n_events=20)
    explicit = _result(x, event_dir, window_s=0.02).health.check("overshoot")
    assert not explicit.ok, "premise: in the events' own frame this detrend overshoots"
    auto = _result(x, None, window_s=0.02).health.check("overshoot")
    assert not auto.ok, auto.message[:120]
    notes = _door_notes(x, None, window_s=0.02)
    assert any(n.startswith("Detrend health: overshoot") for n in notes), notes


# ======================================================================================
# an explicit Direction is the user's, right or wrong
# ======================================================================================

@pytest.mark.parametrize("event_dir", [-1, 1], ids=["events-down", "events-up"])
def test_an_explicit_wrong_direction_is_reported_in_its_own_frame_not_corrected(event_dir):
    """Direction set against the events: the health block keeps the user's frame, so the events
    read as samples beyond +4 sigma and the overshoot check says so. It is not silently turned
    round to match the data; the right explicit direction on the same trace is clean."""
    x = _trace(-100.0, event_dir, "slow")
    wrong = -event_dir
    said = _result(x, wrong)
    overshoot = said.health.check("overshoot")
    assert said.health.polarity == wrong
    assert not overshoot.ok and f"from polarity {wrong:+d}" in overshoot.message, overshoot.message
    assert any("overshoot" in n for n in _door_notes(x, wrong))
    assert _result(x, event_dir).health.check("overshoot").ok
