"""The two CUSUM edge settings, from the Detection form through the REAL detector.

``test_cusum_edges_form.py`` pins the plumbing (which keys travel where) and
``tests/analysis/test_detect_cusum_edges.py`` pins the detector by its own arguments. This
file joins the two ends: what the form sends is run by ``DetectCusum`` with nothing replaced,
and the rows and the stamp are the ones the settings promise.

  1. the form offers exactly the detector's rules, and its defaults are the detector's
  2. a form that was never touched gives the rows of a form from before the settings existed
  3. every choice runs, on the plain path and on the High-pass path, and is stamped; a
     default is left out of the recorded run; the form's Low-pass with a rule that is not
     Classic
  4. the reason the settings exist: a blockade that steps to a shallower level is cut as
     Classic and comes back whole with Rejoin after a step, or with Half level and the
     Merge gap
  5. a value the detector does not know is refused by name, not mapped to something else

Synthetic data only.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis import detect_cusum
from nanoscope.analysis.modules import (
    CUSUM_EDGE_DEFAULTS,
    CUSUM_EDGES_CHOICES,
    DetectCusum,
)
from nanoscope.gui.panels import DetectionPanel

C = "detect.cusum"
EDGES, REJOIN = "cusum_edges", "cusum_rejoin"
FS = 50_000.0
N_EVENTS = 12
SPACING = 8_000
NEAR = 3            # samples: an edge this close to the planted one counts as placed


@pytest.fixture
def form(qapp, qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    panel.set_detector(C)
    return panel


def _stepped_trace():
    """Twelve blockades that step to a shallower level, and where each begins and ends.

    Open pore 100 pA, white noise of 1 pA. Each blockade is 12 pA deep for 100 to 300
    samples and then 60 % of that for 300 to 700 samples, with sharp edges. Returns the
    trace and the planted ``(start, end)`` pairs, the end exclusive.
    """
    rng = np.random.default_rng(20261202)
    x = 100.0 + rng.normal(0.0, 1.0, (N_EVENTS + 1) * SPACING)
    truth = []
    for i in range(N_EVENTS):
        start = 4_000 + i * SPACING
        first = int(rng.integers(100, 301))
        second = int(rng.integers(300, 701))
        x[start:start + first] -= 12.0
        x[start + first:start + first + second] -= 0.6 * 12.0
        truth.append((start, start + first + second))
    return np.ascontiguousarray(x, dtype=np.float32), truth


def _params(panel: DetectionPanel, **over) -> dict:
    """What the form sends, at Drift 2 and Threshold 160, direction set by hand."""
    panel.set_params({"cusum_k": 2.0, "cusum_h": 160.0})
    params = panel.params()
    assert params["detector"] == C
    params.update(polarity=-1, filter_cutoff_hz=None, hp_enabled=False, hp_cutoff_hz=50.0,
                  pore_id="p")
    params.update(over)
    return params


def _rows(res) -> list[tuple[int, int]]:
    df = res.payload.df
    rows = list(zip(df["start_idx"].astype(int).tolist(), df["end_idx"].astype(int).tolist()))
    assert rows == sorted(rows), "rows out of order"
    assert all(b > a for a, b in rows), "an empty row"
    assert all(rows[i + 1][0] >= rows[i][1] for i in range(len(rows) - 1)), "rows overlap"
    return rows


def _whole(rows, truth) -> int:
    """How many planted blockades are ONE row whose two edges are where they were planted."""
    return sum(any(abs(a - s) <= NEAR and abs(b - e) <= NEAR for a, b in rows)
               for s, e in truth)


def _run(context_factory, params):
    x, truth = _stepped_trace()
    return DetectCusum().run(context_factory(x, fs=FS, params=params)), truth


# ================================================================================================
# 1. one list of rules, one set of defaults
# ================================================================================================

def test_the_form_offers_exactly_the_detectors_rules_and_its_defaults_are_the_detectors(form):
    assert CUSUM_EDGES_CHOICES == detect_cusum.CUSUM_EDGES
    combo = form.cusum_edges
    assert tuple(combo.itemData(i) for i in range(combo.count())) == detect_cusum.CUSUM_EDGES
    takes = inspect.signature(detect_cusum.detect_events_cusum).parameters
    assert {key: takes[key].default for key in CUSUM_EDGE_DEFAULTS} == CUSUM_EDGE_DEFAULTS
    fresh = form.params()
    assert {key: fresh[key] for key in CUSUM_EDGE_DEFAULTS} == CUSUM_EDGE_DEFAULTS


# ================================================================================================
# 2. the untouched form is the form from before the settings existed
# ================================================================================================

@pytest.mark.parametrize("hp", [False, True], ids=["plain", "high_pass"])
def test_an_untouched_form_gives_the_rows_and_the_stamp_of_a_form_without_the_keys(
        form, context_factory, hp):
    params = _params(form, hp_enabled=hp)
    assert (params[EDGES], params[REJOIN]) == ("classic", False)
    now, _truth = _run(context_factory, params)
    legacy = {k: v for k, v in params.items() if k not in CUSUM_EDGE_DEFAULTS}
    before, _truth = _run(context_factory, legacy)

    pd.testing.assert_frame_equal(now.payload.df, before.payload.df)
    a, b = dict(now.payload.provenance), dict(before.payload.provenance)
    a.pop("detected_at", None)
    b.pop("detected_at", None)
    assert a == b
    assert not {EDGES, REJOIN, "n_cusum_rejoined"} & set(a), "a default run stamps nothing new"


# ================================================================================================
# 3. every choice runs on both paths and says so in its stamp
# ================================================================================================

@pytest.mark.parametrize("hp", [False, True], ids=["plain", "high_pass"])
@pytest.mark.parametrize("rejoin", [False, True], ids=["no_rejoin", "rejoin"])
@pytest.mark.parametrize("edges", detect_cusum.CUSUM_EDGES)
def test_every_choice_of_the_form_runs_and_is_stamped(form, context_factory, edges, rejoin, hp):
    form.set_params({EDGES: edges, REJOIN: rejoin})
    params = _params(form, hp_enabled=hp)
    assert (params[EDGES], params[REJOIN]) == (edges, rejoin)
    res, _truth = _run(context_factory, params)

    assert _rows(res), "no event found"
    prov = res.payload.provenance
    assert prov.get(EDGES) == (None if edges == "classic" else edges)
    assert prov.get(REJOIN) == (True if rejoin else None)
    assert ("n_cusum_rejoined" in prov) == rejoin
    if rejoin:
        assert isinstance(prov["n_cusum_rejoined"], int) and prov["n_cusum_rejoined"] >= 0
    # The stored run keeps a choice that is not the default, for the out-of-date mark and
    # for Revert, and leaves a default out: a build from before the settings existed
    # replays a stored run whole, and must still be able to re-run a table made at them.
    assert (EDGES in res.params) == (edges != "classic")
    assert (REJOIN in res.params) == rejoin
    assert (res.params.get(EDGES, "classic"), res.params.get(REJOIN, False)) == (edges, rejoin)
    assert (prov["n_cusum_firings"] - prov["n_merged"] - prov["n_rejected_short"]
            - prov["n_rejected_excluded"]) == prov["n_events"] == len(res.payload.df)


@pytest.mark.parametrize("edges", ["half_level", "half_own"])
def test_a_rule_that_is_not_classic_runs_with_the_forms_low_pass_on(
        form, context_factory, edges):
    """The form's Low-pass with a rule that is not Classic, through the real detector. (That
    the guard of the edge rules then grows by half of the filter's rise is pinned on the
    core, in ``tests/analysis/test_detect_cusum_edges.py``.)"""
    form.set_params({EDGES: edges, REJOIN: True})
    sharp, truth = _run(context_factory, _params(form))
    smooth, _ = _run(context_factory, _params(form, filter_cutoff_hz=5_000.0))
    rows = _rows(smooth)
    prov = smooth.payload.provenance
    assert prov[EDGES] == edges and prov[REJOIN] is True
    assert len(rows) == N_EVENTS
    assert rows != _rows(sharp), "the cutoff did not reach the detector"
    # every blockade is still one row, its edges within 12 samples of where it was planted
    # (the rise of this filter is about 5 samples)
    assert sum(any(abs(a - s) <= 12 and abs(b - e) <= 12 for a, b in rows)
               for s, e in truth) == N_EVENTS


# ================================================================================================
# 4. what the settings are for
# ================================================================================================

def test_a_stepped_blockade_is_cut_as_classic_and_whole_with_rejoin_or_half_level(
        form, context_factory):
    classic, truth = _run(context_factory, _params(form))
    cut = _rows(classic)
    assert _whole(cut, truth) == 0, "Classic at Drift 2 / Threshold 160 cuts every one"
    assert len(cut) > N_EVENTS

    form.set_params({REJOIN: True})
    rejoined, _ = _run(context_factory, _params(form))
    assert _whole(_rows(rejoined), truth) == N_EVENTS
    assert len(rejoined.payload.df) == N_EVENTS
    assert rejoined.payload.provenance["n_cusum_rejoined"] >= N_EVENTS

    # Rejoin does not lean on the merge step: with the Merge gap off it is the same table.
    apart, _ = _run(context_factory, _params(form, merge_gap_s=None))
    assert _rows(apart) == _rows(rejoined)

    # Half level leaves two pieces that touch, and the form's Merge gap joins them ...
    form.set_params({EDGES: "half_level", REJOIN: False})
    half, _ = _run(context_factory, _params(form))
    assert _whole(_rows(half), truth) >= N_EVENTS - 1
    # ... so with the Merge gap off the blockades are cut again.
    unmerged, _ = _run(context_factory, _params(form, merge_gap_s=None))
    assert _whole(_rows(unmerged), truth) <= 1


# ================================================================================================
# 5. a value the detector does not know
# ================================================================================================

@pytest.mark.parametrize("bad", ["Classic", "half", "page", ""])
def test_a_value_the_detector_does_not_know_is_refused_by_name(form, context_factory, bad):
    params = _params(form)
    params[EDGES] = bad
    with pytest.raises(ValueError, match="cusum_edges must be one of"):
        _run(context_factory, params)
