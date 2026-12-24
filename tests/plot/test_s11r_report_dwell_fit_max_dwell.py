"""The report's dwell figure is fitted with the limit Max dwell set, as Fits and Distributions are.

Generate Report figures fits the dwell histogram itself when the table has no saved fit. It took
the shortest dwell the detector keeps from the table and nothing at the other end: with Max dwell
at one time constant the figure printed 0.41 ms for a true 1 ms.
"""
from __future__ import annotations

from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import nanoscope  # noqa: F401
from nanoscope.analysis import modules, stats
from nanoscope.plot import figures

FS = 50_000.0
TAU_S = 1e-3                                       # fifty samples


def _events(max_s: float | None, *, taken_back: bool = False):
    """A table whose run flagged every event longer than ``max_s``."""
    q = np.exp(-1.0 / (TAU_S * FS))
    dwell = np.random.default_rng(5).geometric(1.0 - q, 6000) / FS
    kept = np.ones(dwell.size, dtype=bool) if max_s is None or taken_back else dwell <= max_s
    provenance = {"min_dwell_s": 1.0 / FS, "fs": FS}
    if max_s is not None:
        provenance["max_dwell_s"] = max_s
    return SimpleNamespace(provenance=provenance, df=pd.DataFrame(
        {"dwell_s": dwell, "accepted": kept, "filter_limited": np.zeros(dwell.size, dtype=bool)}))


def _figure_fit(monkeypatch, events):
    """The fit the figure makes for itself, and the text it prints."""
    fits = []
    fitter = stats.fit_dwell_exponential

    def keep(*args, **kwargs):
        fits.append(fitter(*args, **{**kwargs, "n_boot": 0}))
        return fits[-1]

    monkeypatch.setattr(stats, "fit_dwell_exponential", keep)
    fig, ax = figures.dwell_histogram(events, fit=True)
    printed = " ".join(text.get_text() for text in ax.texts)
    plt.close(fig)
    assert len(fits) == 1
    return fits[0], printed


def test_the_report_fit_models_max_dwell(monkeypatch):
    events = _events(TAU_S)                        # Max dwell at one time constant
    inputs = modules.dwell_fit_inputs((events.df, events.provenance))

    fit, printed = _figure_fit(monkeypatch, events)

    assert fit.params["tau_1"] == pytest.approx(TAU_S, rel=0.12)
    assert (fit.meta["t_min"], fit.meta["t_max"]) == pytest.approx((inputs.t_min, inputs.t_max))
    assert "$t_{max}$ = 1.01 ms" in printed, printed


@pytest.mark.parametrize("max_s,taken_back", [(None, False), (TAU_S, True)])
def test_a_table_that_was_not_cut_is_fitted_without_an_upper_limit(monkeypatch, max_s, taken_back):
    fit, printed = _figure_fit(monkeypatch, _events(max_s, taken_back=taken_back))

    assert fit.meta.get("t_max") is None
    assert fit.params["tau_1"] == pytest.approx(TAU_S, rel=0.04)
    assert "t_{max}" not in printed
