"""S11-67: the exponential + gamma fit no longer tells the user to request a bootstrap.

Details said "request a background bootstrap to estimate uncertainty", and no control in the app
can request one.
"""
from __future__ import annotations

import numpy as np

from nanoscope.analysis import stats as S


def test_the_note_says_no_interval_is_computed_and_asks_for_nothing():
    rng = np.random.default_rng(0)
    dwell = np.r_[rng.exponential(5e-4, 60), rng.gamma(20.0, 5e-4, 140)] + 2e-5

    fit = S.fit_dwell_exp_gamma(dwell, t_min=2e-5)

    assert fit.ci == {}
    lines = [w for w in fit.meta["warnings"] if "bootstrap" in w]
    assert len(lines) == 1, fit.meta["warnings"]
    assert lines[0].startswith("no bootstrap CIs requested for this costly family")
    assert "no uncertainty interval is computed for it" in lines[0]
    assert "request a" not in lines[0]
