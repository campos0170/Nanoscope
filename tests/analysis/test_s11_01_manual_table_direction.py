"""S11-01: a Manual table took long events as pointing the other way.

Events longer than the two narrowest detrend windows behind `baseline.measured_polarity` (10 and
30 ms) leave only their edges in those frames, and those two outvote the wider ones. Every
hand-made row of such a recording then read a negative depth, dI/I0 and SNR, accepted and with no
warning. The table's direction is now checked on the residual over its own baseline, as the
detectors check theirs.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from nanoscope.analysis import manual_events as me
from nanoscope.analysis.baseline import DEFAULT_BASELINE
from nanoscope.analysis.detect import detect_events

FS = 50_000.0
N = 250_000          # 5 s
STEP = 300.0

#: (open-pore level, signed event step): both signs of the bias, events both ways
ORIENTATIONS = [(1000.0, -STEP), (1000.0, STEP), (-1000.0, STEP), (-1000.0, -STEP)]


def _recording(base: float, step: float, dwell_ms: float, n_events: int = 7, seed: int = 3):
    rng = np.random.default_rng(seed)
    x = np.full(N, base, dtype=np.float64) + rng.normal(0.0, 8.0, N)
    width = int(dwell_ms * 1e-3 * FS)
    spans = []
    for s in np.linspace(0.05 * N, 0.95 * N, n_events).astype(int):
        x[s:s + width] += step
        spans.append((int(s), int(s) + width))
    return np.ascontiguousarray(x, dtype=np.float32), spans


def _contract(sig):
    return me.build_contract(sig, FS, "pA", config=DEFAULT_BASELINE, recording="r.dat",
                             doc_id="d", channel=0)


def _row(sig, contract, span, event_id):
    return me.measure_hand_row(sig, FS, span[0], span[1], provenance=contract.provenance,
                               units="pA", recording="r.dat", pore_id="p", event_id=event_id)


@pytest.mark.parametrize("base,step", ORIENTATIONS)
def test_long_events_are_measured_the_way_the_detector_measures_them(base, step):
    sig, spans = _recording(base, step, dwell_ms=40.0)
    truth = 1 if step > 0 else -1
    contract = _contract(sig)
    _df, detected = detect_events(sig, FS)

    assert contract.polarity == detected["polarity"] == truth
    # the baseline was built on the same side as the rows are read: a mask on the other side
    # lets the event into its own baseline (289 pA for this 300 pA step)
    assert contract.provenance["baseline_polarity"] == truth
    for i, span in enumerate(spans):
        row = _row(sig, contract, span, i).iloc[0]
        assert row["depth_pA"] == pytest.approx(STEP, abs=5.0)
        assert row["frac_depth"] == pytest.approx(STEP / 1000.0, abs=0.005)
        assert row["snr"] > 0 and bool(row["accepted"])


@pytest.mark.parametrize("base,step", ORIENTATIONS)
def test_short_events_keep_the_direction_the_first_vote_gave(base, step):
    sig, _spans = _recording(base, step, dwell_ms=4.0)
    contract = _contract(sig)
    assert contract.polarity == (1 if step > 0 else -1)
    assert contract.provenance["polarity_source"] == "measured_polarity"


def test_a_bad_sample_does_not_stop_the_check():
    sig, _spans = _recording(1000.0, -STEP, dwell_ms=40.0)
    sig[500] = np.nan
    assert _contract(sig).polarity == -1


def test_rebuild_repairs_a_table_saved_the_wrong_way_round():
    """Re-measure depths on a Manual table rebuilds it under a new contract."""
    sig, spans = _recording(1000.0, -STEP, dwell_ms=40.0)
    contract = _contract(sig)
    wrong = dataclasses.replace(
        contract, provenance={**contract.provenance, "polarity": -contract.polarity})
    table = me.empty_manual_events(wrong)
    df = table.df
    for i, span in enumerate(spans):
        df = me.insert_hand_row(df, _row(sig, wrong, span, i))
    assert (df["depth_pA"] < 0).all()                      # what such a saved table holds
    table = me.EventSet(df, wrong.events_provenance())

    rebuilt = me.rebuild_manual_events(table, sig, _contract(sig), units="pA")

    assert rebuilt.provenance["polarity"] == -1
    assert rebuilt.df["depth_pA"].to_numpy() == pytest.approx(STEP, abs=5.0)
    assert (rebuilt.df["snr"] > 0).all()
