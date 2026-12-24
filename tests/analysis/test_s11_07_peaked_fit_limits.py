"""S11-07: the gamma and inverse-Gaussian dwell fits refuse values outside their own limits.

The exponential and the exponential + gamma fit have always refused a table that holds an event
shorter than the detection limit (one added by hand, say).  The two peaked families divide the
same likelihood by the probability mass above that limit and never looked at the rows: five short
rows moved k by -35 % and lambda by -76 % with no warning, and the model comparison was then won
by the two families that had not checked.
"""
from __future__ import annotations

import numpy as np
import pytest

from nanoscope.analysis import stats as S

T_MIN = 1e-3
SHORT = np.array([1e-4, 2e-4, 3e-4, 4e-4, 5e-4])
PEAKED = ("gamma", "inverse-gaussian")


def _cut_sample() -> np.ndarray:
    """500 dwell times of a gamma law (k 2, theta 1 ms) cut at the 1 ms detection limit."""
    raw = np.random.default_rng(0).gamma(2.0, 1e-3, 20_000)
    return raw[raw >= T_MIN][:500]


@pytest.mark.parametrize("model", PEAKED)
def test_events_below_the_detection_limit_are_refused(model):
    dwell = np.r_[_cut_sample(), SHORT]
    with pytest.raises(ValueError,
                       match=r"^5 event\(s\) are shorter than the stated detection limit "
                             r"t_min=0\.001 s \(min dwell = 0\.0001 s\)"):
        S.fit_dwell_peaked(dwell, model=model, t_min=T_MIN, n_boot=0)


@pytest.mark.parametrize("model", PEAKED)
def test_events_above_the_upper_limit_are_refused(model):
    dwell = _cut_sample()
    t_max = float(np.sort(dwell)[-4])                    # three events are longer
    with pytest.raises(ValueError,
                       match=r"^3 event\(s\) are longer than the stated upper limit t_max="):
        S.fit_dwell_peaked(dwell, model=model, t_min=T_MIN, t_max=t_max, n_boot=0)


@pytest.mark.parametrize("model", PEAKED)
def test_the_refusal_speaks_the_fitted_column(model):
    depth = np.r_[np.linspace(50.0, 90.0, 40), 5.0]
    with pytest.raises(ValueError,
                       match=r"^1 depth_pA value\(s\) are below the stated lower limit "
                             r"t_min=10 pA \(min depth_pA = 5 pA\)"):
        S.fit_dwell_peaked(depth, model=model, t_min=10.0, quantity="depth_pA", unit="pA",
                           n_boot=0)


@pytest.mark.parametrize("model", PEAKED)
def test_a_sample_inside_its_limits_still_fits(model):
    dwell = _cut_sample()
    fit = S.fit_dwell_peaked(dwell, model=model, t_min=T_MIN, t_max=float(dwell.max()),
                             n_boot=0)
    assert fit.n == 500 and np.isfinite(fit.bic)


def test_the_model_comparison_refuses_every_family_alike():
    rows = S.compare_dwell_models(np.r_[_cut_sample(), SHORT], t_min=T_MIN)
    assert len(rows) == len(S.DWELL_MODEL_LABELS)
    assert [r["bic"] for r in rows] == [None] * len(rows)
    assert all("5 event(s) are shorter than the stated detection limit" in r["error"]
               for r in rows), [r["error"] for r in rows]
