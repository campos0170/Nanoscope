"""The direction of a Manual table comes from the marked events where the recording's two votes
differ.

`measured_polarity` can take brief spikes between a few long events for the events; the detectors'
`detect_polarity` on the residual over the baseline can count the level steps of a gating pore
instead of its events. While the two agree they decide. When
they differ, the events the person marked do. On a recording digitised more coarsely than its
noise the two can be wrong together, and nothing is measured where no noise is left.
"""

from __future__ import annotations

import numpy as np
import pytest

from nanoscope.analysis import manual_events as me
from nanoscope.analysis.baseline import DEFAULT_BASELINE, BaselineConfig

from .test_baseline_seam import FAST_GATE_LEVEL_S, gating_trace

FS = 50_000.0
GATE_DEPTH, GATE_DWELL = 120.0, 100


def _gating_blockades():
    """The fast gating pore of test_baseline_seam.py (an open level stepping -400/-110 pA every
    20 ms, 120 pA blockades DOWN) with the spans of the blockades that lie wholly on the -400 pA
    level, 4 ms from the nearest step: read off the trace, as a person marking them would."""
    x = gating_trace(depth=GATE_DEPTH, dwell=GATE_DWELL)
    level = int(FAST_GATE_LEVEL_S * FS)
    spans = []
    for block in range(0, x.size, 2 * level):                  # the even blocks sit at -400
        below = np.flatnonzero(x[block:block + level] < -400.0 - GATE_DEPTH / 2.0)
        for run in np.split(below, np.flatnonzero(np.diff(below) > 1) + 1):
            if run.size >= GATE_DWELL - 3 and 200 <= run[0] and run[-1] < level - 200:
                spans.append((block + int(run[0]), block + int(run[-1]) + 1))
    return x, spans


def _build(sig, **kwargs):
    return me.build_contract(sig, FS, "pA", config=kwargs.pop("config", DEFAULT_BASELINE),
                             recording="r.dat", doc_id="d", channel=0, **kwargs)


def _rows(sig, contract, spans):
    return [me.measure_hand_row(sig, FS, s, e, provenance=contract.provenance, units="pA",
                                recording="r.dat", pore_id="p", event_id=i).iloc[0]
            for i, (s, e) in enumerate(spans)]


@pytest.mark.parametrize("mirror", [1.0, -1.0], ids=["blockades-down", "mirrored-up"])
def test_marked_blockades_decide_on_a_gating_pore(mirror):
    trace, spans = _gating_blockades()
    assert len(spans) > 60
    sig = mirror * trace
    truth = -int(mirror)
    marked = spans[10:60:10]

    contract = _build(sig, marked=marked)

    # the premise: the two votes differ here, the first one right
    assert contract.votes == (truth, -truth)
    assert contract.polarity == contract.provenance["polarity"] == truth
    assert contract.provenance["polarity_source"] == "marked_events"
    assert contract.provenance["baseline_polarity"] == truth
    for row in _rows(sig, contract, marked):
        assert row["depth_pA"] == pytest.approx(GATE_DEPTH, abs=30.0)
        assert row["frac_depth"] > 0 and row["snr"] > 0 and bool(row["accepted"])
    # one marked blockade says the same
    assert _build(sig, marked=marked[:1]).polarity == truth
    # and with none at hand the first vote stands
    unmarked = _build(sig, marked=())
    assert (unmarked.polarity, unmarked.provenance["polarity_source"]) == (truth, "measured_polarity")


@pytest.mark.parametrize("mirror", [1.0, -1.0], ids=["blockades-down", "mirrored-up"])
def test_a_first_mark_beside_a_level_step_does_not_turn_the_table(mirror):
    trace, clean = _gating_blockades()
    sig = mirror * trace
    truth = -int(mirror)
    # One blockade on the -110 pA level, bracketed 2 ms loose on each side. The mark holds no
    # level step, but the next one, at 56000, lies inside the stretch read after it.
    event, first = (55_734, 55_834), (55_634, 55_934)
    assert np.median(trace[slice(*event)]) < -170.0 < np.median(trace[first[0]:event[0]])
    assert np.median(trace[first[1]:first[1] + 300]) < -300.0
    # the premise: pooled into one median, the two sides lie beyond the mark's own level
    pooled = np.concatenate([sig[first[0] - 300:first[0]], sig[first[1]:first[1] + 300]])
    assert np.sign(np.median(sig[slice(*first)]) - np.median(pooled)) == -truth

    assert me.marked_polarity(sig, [first]) != -truth
    contract = _build(sig, marked=[first])
    assert contract.polarity == truth
    for row in _rows(sig, contract, clean[10:50:10]):
        assert row["depth_pA"] == pytest.approx(GATE_DEPTH, abs=30.0) and row["snr"] > 0


def _long_events_and_spikes(base, step, *, n=250_000, dwell=2_000, n_events=7, n_spikes=8, seed=3):
    """40 ms events, and between them a few more brief spikes the other way: the first vote takes
    the spikes, the second the events."""
    rng = np.random.default_rng(seed)
    x = np.full(n, base, dtype=np.float64) + rng.normal(0.0, 8.0, n)
    starts = np.linspace(0.05 * n, 0.9 * n, n_events).astype(int)
    for s in starts:
        x[s:s + dwell] += step
    for k in range(n_spikes):
        at = starts[k % (n_events - 1)] + dwell + 6_000 + 12_000 * (k // (n_events - 1))
        x[at:at + 25] -= 0.5 * step
    return (np.ascontiguousarray(x, dtype=np.float32),
            [(int(s), int(s) + dwell) for s in starts])


@pytest.mark.parametrize("base,step", [(1000.0, -300.0), (1000.0, 300.0),
                                       (-1000.0, 300.0), (-1000.0, -300.0)])
def test_a_marked_event_corrects_the_first_vote(base, step):
    sig, spans = _long_events_and_spikes(base, step)
    truth = 1 if step > 0 else -1

    held = _build(sig, marked=())
    assert held.votes == (-truth, truth)                       # the premise, the first one wrong
    assert held.polarity == -truth and held.provenance["polarity_source"] == "measured_polarity"
    # a stored contract is never handed to a caller whose spans run the other way
    assert held.for_marked(sig, spans[:1]) is None

    decided = _build(sig, marked=spans[:1])
    assert (decided.polarity, decided.provenance["polarity_source"]) == (truth, "marked_events")
    assert decided.provenance["baseline_polarity"] == truth
    for row in _rows(sig, decided, spans):
        assert row["depth_pA"] == pytest.approx(300.0, abs=5.0) and row["snr"] > 0
    # ...nor the other way round, and the same direction is handed on, saying what decided
    assert decided.for_marked(sig, ()) is None
    again = decided.for_marked(sig, spans[2:4])
    assert again.polarity == truth and again.provenance["polarity_source"] == "marked_events"


@pytest.mark.parametrize("step", [-300.0, 300.0], ids=["down", "up"])
def test_a_neighbouring_event_beside_a_marked_one_does_not_silence_it(step):
    truth = int(np.sign(step))
    sig, spans = _long_events_and_spikes(-1000.0 * truth, step, n_spikes=12)
    s, e = spans[2]
    sig = sig.copy()
    sig[e + 100:e + 1300] += np.float32(1.1 * step)      # a deeper one 2 ms after, 24 ms long
    # the premise: the two sides of the marked event give opposite signs
    before, inside, after = (np.median(sig[a:b]) for a, b in ((2 * s - e, s), (s, e),
                                                             (e, 2 * e - s)))
    assert np.sign(inside - before) == truth == -np.sign(inside - after)
    assert _build(sig, marked=()).votes == (-truth, truth)

    contract = _build(sig, marked=[(s, e)])
    assert (contract.polarity, contract.provenance["polarity_source"]) == (truth, "marked_events")
    assert _rows(sig, contract, [(s, e)])[0]["depth_pA"] == pytest.approx(300.0, abs=5.0)


def test_votes_that_agree_are_not_moved_by_a_marked_span():
    rng = np.random.default_rng(3)
    x = np.full(250_000, 1000.0) + rng.normal(0.0, 8.0, 250_000)
    for s in np.linspace(12_500, 237_500, 7).astype(int):
        x[s:s + 2_000] -= 300.0                                # 40 ms: both votes read them
    sig = x.astype(np.float32)
    contract = _build(sig, marked=())
    assert contract.votes == (-1, -1)
    wrong_way = [(10_000, 11_000)]                              # open level, no event in it
    same = contract.for_marked(sig, wrong_way)
    assert same is contract
    assert _build(sig, marked=wrong_way).provenance["polarity_source"] == "measured_polarity"


@pytest.mark.parametrize("sign", [-1.0, 1.0], ids=["down", "up"])
def test_a_coarse_recording_files_nothing_whichever_way_its_events_run(sign):
    rng = np.random.default_rng(0)
    x = np.full(200_000, 1000.0) + rng.normal(0.0, 0.5, 200_000)
    spans = [(int(s), int(s) + 100) for s in np.linspace(10_000, 190_000, 40)]
    for s, e in spans:
        x[s:e] += sign * 100.0
    sig = np.round(x).astype(np.float32)

    no_noise = "The recording shows no measurable noise"
    with pytest.raises(ValueError, match=no_noise):
        _build(sig, marked=spans)
    if sign > 0:
        for marked in (None, ()):
            with pytest.raises(ValueError, match=no_noise):
                _build(sig, marked=marked)
    else:       # its first vote is wrong. No event says so yet, so a table without rows may exist
        assert _build(sig, marked=()).votes == (1, None)
        with pytest.raises(ValueError, match="direction of the events cannot be measured"):
            _build(sig)

    # as Detect on Auto, only where the estimator masks one side: a smoothed baseline still runs
    contract = _build(sig, config=BaselineConfig(method="savgol", window_s=0.2), marked=spans)
    assert contract.polarity == int(sign)


def test_marked_polarity_reads_each_span_against_the_samples_beside_it():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 1.0, 10_000)
    x[1000:1400] -= 20.0
    x[1400:1800] += 20.0                                        # two marked events, touching
    x[6000:6400] += 20.0
    assert me.marked_polarity(x, [(6000, 6400)]) == 1
    assert me.marked_polarity(x, [(1000, 1400)]) == -1
    both = [(1000, 1400), (1400, 1800), (6000, 6400)]
    assert me.marked_polarity(x, both) == 1                     # majority: -1, +1, +1
    assert me.marked_polarity(x, both[:2]) is None              # one each way: no sign
    # the other spans' samples are not "beside": a deeper event touching the first hides it
    z = rng.normal(0.0, 1.0, 10_000)
    z[1000:1400] -= 20.0
    z[1400:1800] -= 40.0
    assert me.marked_polarity(z, [(1000, 1400)]) is None
    assert me.marked_polarity(z, [(1000, 1400), (1400, 1800)]) == -1
    # a span over a step of the open level lies between its two sides, near and far: no sign
    w = rng.normal(0.0, 14.0, 10_000) - 110.0
    w[5000:] -= 290.0
    w[4950:5050] -= 120.0
    assert me.marked_polarity(w, [(4950, 5050)]) is None
    # no sign: flat, empty, outside the recording, or nothing beside it
    flat = np.zeros(1000)
    assert me.marked_polarity(flat, [(100, 200)]) is None
    assert me.marked_polarity(x, [(5, 5)]) is None
    assert me.marked_polarity(x, [(20_000, 30_000)]) is None
    assert me.marked_polarity(x, [(0, x.size)]) is None
    assert me.marked_polarity(x, []) is None
    # clipped to the recording, and a non-finite sample is not read
    y = np.zeros(1000)
    y[:100] = -5.0
    y[10] = np.nan
    y[150] = np.inf
    assert me.marked_polarity(y, [(-50, 100)]) == -1
