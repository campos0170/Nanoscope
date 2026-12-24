"""With Max dwell on, a dwell fit is cut half a sample above the longest dwell the detector keeps.

A dwell is a whole number of samples. The detector keeps ``min_dwell_s <= k / fs <= max_dwell_s``,
so the continuous law fitted to those counts runs from half a sample below the shortest to half a
sample above the longest. With only the lower limit moved the time constant reads far too long
when Max dwell is about one time constant.

The data are whole-sample counts of exponential durations started at a random point in a sample,
which are exactly geometric, so the likelihood of the counts themselves is the reference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis import modules, stats

FS = 50_000.0
TAU_S = 200e-6                                     # ten samples
GATE_S = 1.0 / FS                                  # every dwell of a sample or more is kept


def _table(max_s: float, *, n: int = 6000, seed: int = 11) -> pd.DataFrame:
    """Events as a run with this Max dwell flags them: the longer ones are not accepted."""
    q = np.exp(-1.0 / (TAU_S * FS))
    counts = np.random.default_rng(seed).geometric(1.0 - q, n)
    return pd.DataFrame({"dwell_s": counts / FS, "accepted": counts / FS <= max_s,
                         "filter_limited": np.zeros(n, dtype=bool)})


def _inputs(table: pd.DataFrame, max_s: float) -> modules.DwellFitInputs:
    return modules.dwell_fit_inputs(
        (table, {"min_dwell_s": GATE_S, "max_dwell_s": max_s, "fs": FS}))


def _counts_likelihood_tau(dwell: np.ndarray, longest: int) -> float:
    """The time constant that is likeliest for geometric counts kept from 1 to ``longest``."""
    mean = float(np.mean(np.rint(dwell * FS)))
    low, high = 1e-9, 1.0 - 1e-9
    for _ in range(200):                           # the expected count rises with q
        q = 0.5 * (low + high)
        expected = 1.0 / (1.0 - q) - longest * q ** longest / (1.0 - q ** longest)
        low, high = (q, high) if expected < mean else (low, q)
    return -1.0 / np.log(q) / FS


@pytest.mark.parametrize("max_s,longest", [
    (0.2e-3, 10),                                  # one time constant
    (0.219e-3, 10),                                # not a whole number of samples
    (0.3e-3, 15),                                  # 0.3e-3 * fs rounds to just under 15
    (0.4e-3, 20),
])
def test_the_time_constant_with_a_max_dwell_is_that_of_the_counts(max_s, longest):
    inputs = _inputs(_table(max_s), max_s)
    fit = stats.fit_dwell_exponential(inputs.dwell, t_min=inputs.t_min, t_max=inputs.t_max,
                                      n_boot=0)

    assert fit.params["tau_1"] == pytest.approx(
        _counts_likelihood_tau(inputs.dwell, longest), rel=0.03)
    assert inputs.t_max == pytest.approx((longest + 0.5) / FS, rel=1e-12)
    assert inputs.ceiling_s == pytest.approx(longest / FS, rel=1e-12)
    assert inputs.t_min == pytest.approx(0.5 / FS, rel=1e-12)


def test_a_sample_holding_longer_events_is_not_cut_and_names_the_setting():
    table = _table(0.2e-3)
    table["accepted"] = True                       # the long ones were taken back by hand

    inputs = _inputs(table, 0.2e-3)

    assert inputs.t_max is None and inputs.ceiling_s is None
    note = next(n for n in inputs.notes if "was NOT applied" in n)
    assert "max_dwell_s = 0.0002 s" in note, note


def test_a_saved_fit_is_read_with_the_limits_it_was_made_with():
    inputs = _inputs(_table(0.2e-3), 0.2e-3)       # 0.5 to 10.5 samples

    at_the_gate = modules.inputs_of_saved_fit(
        inputs, {"t_min": GATE_S, "t_min_source": "min_dwell_s", "t_max": 0.2e-3}, FS)
    half_a_sample_out = modules.inputs_of_saved_fit(
        inputs, {"t_min": inputs.t_min, "t_min_source": "min_dwell_s",
                 "t_max": inputs.t_max}, FS)
    typed = modules.inputs_of_saved_fit(
        inputs, {"t_min": 1e-4, "t_min_source": "explicit", "t_max": inputs.t_max}, FS)

    assert (at_the_gate.t_min, at_the_gate.gate_s, at_the_gate.ceiling_s) == (GATE_S, None, None)
    assert (half_a_sample_out.t_min, half_a_sample_out.ceiling_s) == (inputs.t_min,
                                                                      inputs.ceiling_s)
    assert half_a_sample_out.gate_s == pytest.approx(GATE_S, rel=1e-12)
    assert (typed.t_min, typed.gate_s) == (inputs.t_min, inputs.gate_s)
