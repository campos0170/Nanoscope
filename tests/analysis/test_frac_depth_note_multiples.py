"""The dI/I0 > 1 sentence gives the multiple the current grew BY and the multiple it grew TO.

``frac_depth`` is ``depth_pA / |baseline_pA|``. For an event that moves AWAY from zero (an
enhancement: the current magnitude grows) the event's current is ``(1 + dI/I0)`` times the open
pore: planted open pore 100 pA, event current 336 pA, dI/I0 2.36 -- the current grew BY 2.36 times
the open pore, TO 3.36 times it. The sentence used to say "GREW during the event, to about 2.36×
the open pore", which is the growth printed as the destination.

The two enhancement cases of the four mirror cases carry the same planted geometry:

    B  positive baseline +500 pA, events UP   to +1680 pA   (dI/I0 2.36, level 3.36 x the open pore)
    D  negative baseline -500 pA, events DOWN to -1680 pA   (the same, sign flipped)

(A and C are the same depth the other way, through zero: the event ends at -680 / +680 pA, which is
``-(dI/I0 - 1)`` times the open pore. The sentence is given the value alone and cannot tell those
from an enhancement; it keeps the reading the owner's recordings have, current growing away from
zero, and still ends by telling the reader to check the polarity and the DC offset.)
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from nanoscope.analysis.detect import detect_events
from nanoscope.analysis.events import frac_depth_flag, frac_depth_note
from nanoscope.gui.advisory_text import advisory_headline

FS = 50_000.0
N = 200_000
STARTS = [20_000 + 30_000 * k for k in range(5)]
LENGTH = 1_000
#: (baseline, event level) in pA for the four mirror cases, depth 1180 pA = 2.36 x |baseline|.
PLANTED = {"B": (+500.0, +1680.0), "D": (-500.0, -1680.0),
           "A": (+500.0, -680.0), "C": (-500.0, +680.0)}


def _multiples(note: str) -> list[float]:
    """The numbers the sentence prints as multiples of the open pore ("2.36×")."""
    return [float(m) for m in re.findall(r"(\d+\.\d+)×", note)]


def _recording(case: str) -> np.ndarray:
    base, level = PLANTED[case]
    noise = np.random.default_rng(11).normal(0.0, 5.0, N)
    x = np.full(N, base) + noise
    for s in STARTS:
        x[s:s + LENGTH] = level + noise[s:s + LENGTH]
    return x


# ================================================================================================
# the sentence
# ================================================================================================

@pytest.mark.parametrize("value", [1.0001, 1.36, 1.81, 2.345, 2.357, 2.36, 2.574, 3.1, 12.5])
def test_the_note_says_how_much_the_current_grew_by_and_what_it_grew_to(value):
    note = frac_depth_note(value)
    by, to, other_side = _multiples(note)
    assert by == pytest.approx(value, abs=0.006)
    assert to == pytest.approx(value + 1.0, abs=0.006)
    assert round(to - by, 2) == 1.0, "the two printed multiples are one open pore apart"
    # the other reading (an event that moved toward zero and crossed it): v - 1 on the far side
    assert other_side == pytest.approx(value - 1.0, abs=0.006)
    assert (f"If the event moved toward zero instead, the current crossed zero and ended at "
            f"about {other_side:.2f}× the open pore on the other side.") in note
    assert f"GREW during the event, by about {by:.2f}× the open pore, to about {to:.2f}× it." in note
    # What the other consumers, the tests and the figure notes read it by is unchanged.
    assert "ABOVE 1" in note and "not a blockade fraction" in note
    assert note.endswith("before quoting this as a blockade depth.")
    assert frac_depth_flag(value) == " ⚠>1"


def test_the_note_for_the_reported_enhancement_reads_2_36_by_and_3_36_to():
    assert frac_depth_note(2.358) == (
        "dI/I0 = 2.358 is ABOVE 1, so this is not a blockade fraction: the current magnitude "
        "GREW during the event, by about 2.36× the open pore, to about 3.36× it. If the event "
        "moved toward zero instead, the current crossed zero and ended at about 1.36× the open "
        "pore on the other side. A blockade would be between 0 and 1. Check the polarity and "
        "the amplifier's DC offset before quoting this as a blockade depth.")


@pytest.mark.parametrize("value", [0.42, 1.0, 0.0, float("nan"), float("inf"), None, "x"])
def test_no_note_at_or_below_one_and_none_for_what_is_not_a_number(value):
    assert frac_depth_note(value) == ""
    assert frac_depth_flag(value) == ""


def test_the_first_sentence_survives_the_advisory_headline_cutter():
    """The cutter keeps the first sentence of an advisory, whole when it fits 230 characters:
    both multiples must reach a reader who sees only the headline."""
    note = frac_depth_note(2.36)
    head = advisory_headline(note)
    assert _multiples(head) == [2.36, 3.36]
    assert head.endswith("to about 3.36× it.")
    assert len(head) < 230 and head == note.split(". If the event")[0] + "."


# ================================================================================================
# the numbers it quotes are the numbers of a recording of known levels
# ================================================================================================

@pytest.mark.parametrize("case", ["B", "D"])
def test_the_multiples_are_the_real_growth_and_the_real_level_of_an_enhancement(case):
    """Planted levels, measured by the detector: the sentence's first number is what the
    current grew BY and its second is what it grew TO, in open-pore currents, in both signs of
    the baseline (B: events up on +500, D: events down on -500)."""
    base, level = PLANTED[case]
    x = _recording(case)
    df, prov = detect_events(x, FS, min_dwell_s=2e-4)
    assert len(df) == len(STARTS)
    assert prov["polarity"] == (+1 if case == "B" else -1)
    value = float(np.median(df["frac_depth"]))
    assert value == pytest.approx(2.36, abs=0.01)
    pore = float(np.median(df["baseline_pA"]))
    real = float(np.median([np.median(x[a:b]) for a, b in zip(df["start_idx"], df["end_idx"])]))
    assert real / pore == pytest.approx(level / base, abs=0.01)             # the event is 3.36x

    by, to, _other_side = _multiples(frac_depth_note(value))
    assert to == pytest.approx(real / pore, abs=0.01), "the second number is where it got to"
    assert by == pytest.approx(real / pore - 1.0, abs=0.01), "the first is how far it went"


def test_the_two_enhancement_cases_get_the_same_words():
    notes = []
    for case in ("B", "D"):
        df, _prov = detect_events(_recording(case), FS, min_dwell_s=2e-4)
        notes.append(frac_depth_note(round(float(np.median(df["frac_depth"])), 3)))
    assert notes[0] == notes[1]


@pytest.mark.parametrize("case", ["A", "C"])
def test_through_zero_the_event_ends_on_the_other_side_at_dI_over_I0_minus_one(case):
    """What the value means when the event CROSSES zero (events toward zero, deeper than the
    open pore): the current reverses and ends at ``-(dI/I0 - 1)`` open pores. The note does not
    claim otherwise by accident -- it cannot see the baseline or the direction -- so this pins
    the fact the report quotes for that case."""
    base, level = PLANTED[case]
    x = _recording(case)
    df, _prov = detect_events(x, FS, min_dwell_s=2e-4)
    value = float(np.median(df["frac_depth"]))
    pore = float(np.median(df["baseline_pA"]))
    real = float(np.median([np.median(x[a:b]) for a, b in zip(df["start_idx"], df["end_idx"])]))
    assert value == pytest.approx(2.36, abs=0.01)
    assert real / pore == pytest.approx(-(value - 1.0), abs=0.01)
    assert np.sign(real) == -np.sign(pore)
    # ...and the note's second sentence gives exactly that reading
    assert ("crossed zero and ended at about 1.36× the open pore on the other side"
            in frac_depth_note(value))
