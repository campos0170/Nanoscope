"""S11-65: the goodness-of-fit verdict compares whole-sample dwell times over their sample bins.

A detector reports a dwell as a whole number of samples, so a table of short events is mostly
ties: at a time constant of a few samples one value holds a tenth of the rows, and no
continuous curve can come closer than half of that.  The verdict then said the fitted curve did
not describe events that followed the fitted law exactly.
"""
from __future__ import annotations

import numpy as np
import pytest

from nanoscope.analysis import stats as S

FS = 50_000.0
T_MIN = 1.0 / FS                      # one sample: the Schmitt default at 50 kHz


def _detector_counts(durations, rng):
    """Samples covered by blockades of ``durations`` (in samples) that start between two
    samples, which is what a detector reports; a blockade covering none is not detected."""
    phase = rng.uniform(0.0, 1.0, durations.size)
    counts = np.ceil(phase + durations) - np.ceil(phase)
    return counts[counts >= 1]


def _two_sided_ks(fit, sample):
    """The distance against the continuous curve, computed apart from the code under test."""
    x = np.sort(sample)
    f = np.asarray(S.cdf_from(fit.meta["family"], fit.params, fit.meta)(x), float)
    i = np.arange(1, x.size + 1)
    return float(max(np.max(i / x.size - f), np.max(f - (i - 1) / x.size)))


def _floored(tau_samples):
    """1,000 dwells of the fitted law itself, cut to whole samples."""
    true = T_MIN + np.random.default_rng(0).exponential(tau_samples / FS, 1000)
    return np.maximum(1, np.floor(true * FS + 1e-9)) / FS


def test_whole_sample_dwells_of_the_fitted_law_are_not_called_a_misfit():
    sampled = _floored(10)

    fit = S.fit_dwell_exponential(sampled, t_min=T_MIN, n_boot=0)

    gof = fit.meta["gof"]
    assert _two_sided_ks(fit, sampled) > gof["ks_critical_001"]     # the continuous comparison
    assert gof["describes_data"] is True, gof


def test_the_largest_tie_no_longer_sets_the_distance():
    # At a time constant of 5 samples the fitted tau itself reads half a sample low (a separate
    # fault), so the verdict is not asserted here: only that the ties no longer set the number.
    sampled = _floored(5)

    fit = S.fit_dwell_exponential(sampled, t_min=T_MIN, n_boot=0)

    assert fit.meta["gof"]["ks"] < 0.4 * _two_sided_ks(fit, sampled), fit.meta["gof"]


@pytest.mark.parametrize("family", ["exponential", "gamma"])
def test_detector_style_counts_of_the_fitted_law_are_described(family):
    rng = np.random.default_rng(0)
    if family == "exponential":
        counts = _detector_counts(rng.exponential(10.0, 2500), rng)
        fit = S.fit_dwell_exponential(counts / FS, t_min=T_MIN, n_boot=0)
    else:
        counts = _detector_counts(rng.gamma(2.0, 8.0, 2500), rng)
        fit = S.fit_dwell_peaked(counts / FS, model="gamma", t_min=T_MIN, n_boot=0)

    gof = fit.meta["gof"]
    assert gof["describes_data"] is True, gof


def test_a_table_from_another_law_is_still_rejected():
    rng = np.random.default_rng(0)
    counts = _detector_counts(rng.gamma(4.0, 5.0, 2000), rng)     # peaked, not exponential

    fit = S.fit_dwell_exponential(counts / FS, t_min=T_MIN, n_boot=0)

    assert fit.meta["gof"]["describes_data"] is False, fit.meta["gof"]
    assert "DOES NOT DESCRIBE" in fit.meta["gof"]["note"]


def test_a_continuous_sample_keeps_the_two_sided_distance():
    x = T_MIN + np.random.default_rng(0).exponential(2e-4, 800)

    fit = S.fit_dwell_exponential(x, t_min=T_MIN, n_boot=0)

    assert fit.meta["gof"]["ks"] == pytest.approx(_two_sided_ks(fit, x), abs=1e-12)


def test_ties_that_are_not_on_a_grid_are_not_widened():
    x = T_MIN + np.random.default_rng(0).exponential(2e-4, 500)
    doubled = np.r_[x, x]                       # every value twice, no regular step

    fit = S.fit_dwell_exponential(doubled, t_min=T_MIN, n_boot=0)

    assert fit.meta["gof"]["ks"] == pytest.approx(_two_sided_ks(fit, doubled), abs=1e-12)
