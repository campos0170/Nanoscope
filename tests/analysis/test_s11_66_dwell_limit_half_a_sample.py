"""S11-66: the dwell fits are cut half a sample below the gate, because dwells are whole samples.

A detector reports a dwell as a whole number of samples, so a dwell of ``k`` samples stands for
true durations on both sides of ``k``. With the detection limit at the gate itself the
exponential time constant of events a few samples long read half a sample low (90 us for a
planted 100 us at 50 kHz), and its interval left the true value out.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pytest

import nanoscope  # noqa: F401
from nanoscope.analysis.detect import detect_events
from nanoscope.analysis.events import empty_df
from nanoscope.analysis.modules import dwell_fit_inputs, resolve_t_min
from nanoscope.analysis.stats import fit_dwell_exponential, fit_dwell_peaked

FS = 50_000.0
H = 1.0 / FS                                   # one sample
SLOTS, PITCH = 2500, 400


@lru_cache(maxsize=None)
def _detected(tau_samples: int):
    """The Schmitt table of 2,500 blockades whose durations are drawn from one exponential law,
    each starting at a random point between two samples."""
    rng = np.random.default_rng(0)
    x = np.full((SLOTS + 4) * PITCH, 1000.0) + rng.normal(0.0, 8.0, (SLOTS + 4) * PITCH)
    true = rng.exponential(tau_samples, SLOTS)
    phase = rng.uniform(0.0, 1.0, SLOTS)
    for i in range(SLOTS):
        at = 2 * PITCH + i * PITCH
        x[at + int(math.ceil(phase[i])):at + int(math.ceil(phase[i] + true[i]))] -= 300.0
    return detect_events(x.astype(np.float32), FS)


def _table(dwell: np.ndarray, filter_limited: np.ndarray | None = None):
    df = empty_df().reindex(range(dwell.size)).reset_index(drop=True)
    df["dwell_s"] = dwell
    df["accepted"] = True
    df["filter_limited"] = False if filter_limited is None else filter_limited
    df["flag"] = ""
    return df


@pytest.mark.parametrize("tau_samples", [5, 10])
def test_the_time_constant_of_short_events_is_the_planted_one(tau_samples):
    inp = dwell_fit_inputs(_detected(tau_samples))
    assert inp.t_min == pytest.approx(0.5 * H)            # the default gate is one sample
    assert inp.gate_s == pytest.approx(H) and inp.t_min_source == "min_dwell_s"

    fit = fit_dwell_exponential(inp.dwell, t_min=inp.t_min, n_boot=200, seed=0)

    planted = tau_samples * H
    assert fit.params["tau_1"] == pytest.approx(planted, rel=0.04)
    low, high = fit.ci["tau_1"]
    assert low <= planted <= high
    # ...and the verdict on the curve reads each whole-sample value over its own bin.
    assert fit.meta["gof"]["describes_data"] is True, fit.meta["gof"]


def test_the_other_dwell_families_share_the_limit():
    """Cut at the gate, a gamma fit of these exponential events read a shape of 0.3."""
    inp = dwell_fit_inputs(_detected(5))

    fit = fit_dwell_peaked(inp.dwell, model="gamma", t_min=inp.t_min, n_boot=0)

    assert 0.8 < fit.params["k"] < 1.25, fit.params                # exponential events: k = 1
    assert fit.meta["gof"]["describes_data"] is True, fit.meta["gof"]


@pytest.mark.parametrize("record,kept,source", [
    ({"min_dwell_s": 2e-5}, 1, "min_dwell_s"),               # Schmitt's default
    ({"min_dwell_s": 5e-5}, 3, "min_dwell_s"),               # 2.5 samples keep 3
    ({"min_dwell_s": 6e-5}, 3, "min_dwell_s"),               # 3 samples, in floating point
    ({"min_dwell_s": 1e-3}, 50, "min_dwell_s"),
    ({"detector": "cusum_sequential", "min_dwell_samples": 10, "min_dwell_s": 2e-4},
     10, "min_dwell_samples/fs"),
    ({"detector": "detect.cusum", "min_dwell_s": 2.1e-4}, 10, "min_dwell_samples/fs"),
    ({}, 1, "1/fs"),
])
def test_the_limit_stands_half_a_sample_below_the_shortest_dwell_kept(record, kept, source):
    t_min, said, _note = resolve_t_min({"fs": FS, **record})

    assert said == source
    assert t_min == pytest.approx((kept - 0.5) * H, rel=1e-12)


def test_without_a_sample_rate_there_is_no_sample_to_halve():
    assert resolve_t_min({"min_dwell_s": 5e-5})[:2] == (5e-5, "min_dwell_s")
    assert resolve_t_min({}, observed_min=9e-5)[:2] == (9e-5, "observed_min")


def test_a_filter_rise_floor_is_placed_the_same_way():
    longer = (20 + np.random.default_rng(1).integers(0, 200, 200)) * H
    dwell = np.r_[np.full(10, 3 * H), longer]
    df = _table(dwell, np.arange(dwell.size) < 10)
    record = {"fs": FS, "min_dwell_s": H, "filter_rise_s": 4.1 * H}     # 2 x rise: 8.2 samples

    inp = dwell_fit_inputs((df, record))

    assert inp.t_min_source == "2*filter_rise_s"
    assert inp.t_min == pytest.approx(8.5 * H) and inp.gate_s == pytest.approx(9 * H)
    assert dwell_fit_inputs((df, record), use_filter_limited=True).t_min == pytest.approx(0.5 * H)


def test_a_typed_limit_is_used_as_typed():
    dwell = (5 + np.random.default_rng(2).integers(0, 50, 100)) * H

    inp = dwell_fit_inputs((_table(dwell), {"fs": FS, "min_dwell_s": H}), t_min=5 * H)

    assert (inp.t_min, inp.t_min_source, inp.gate_s) == (5 * H, "explicit", None)
