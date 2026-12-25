"""A polarity the USER forced against a direction the detector measures decisively is said so.

``detect_events`` and ``detect_events_cusum`` always measure the polarity for the evidence
record, and a provided polarity is "the user's own instruction", so none of the soft notes
second-guessed it. That left one silent failure: forcing the direction the events do NOT go.
Measured on a recording whose events go up (negative baseline, 73 events), with the Override on
"events down": 0 down against 87 up coherent runs at confidence 1.00, 1 event found instead of
73, and advisories that listed only the baseline's masked fraction and its overshoot -- nothing
named the Override as the cause.

The sentence now exists for exactly that case: the provided direction disagrees with a verdict
``measured`` whose confidence the detector itself calls decisive (``_RUN_VOTE_DECISIVE``). An
ambiguous vote, an agreeing one and an undetermined one say nothing new, and no number moves.

The four cases are one noise and event realisation ``s(t)`` (events negative-going) on a
baseline ``b``:  A = b + s (positive baseline, events down), B = b - s (positive, up),
C = -b - s (negative, up), D = -b + s (negative, down).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis import detect as detect_mod
from nanoscope.analysis.detect import (_RUN_VOTE_DECISIVE, detect_events, detect_polarity,
                                       forced_polarity_warning)
from nanoscope.analysis.detect_cusum import detect_events_cusum
from nanoscope.analysis.modules import (
    DetectCusum,
    DetectSchmitt,
    _build_warnings,
    _polarity_warning_from_evidence,
)
from nanoscope.gui.advisory_text import advisory_headline

FS = 20_000.0
N = 200_000
BASE = 500.0
CASES = ("A", "B", "C", "D")
#: What Auto measures per case: the polarity of the SIGNED current (a blockade on a negative
#: baseline goes up).
RIGHT = {"A": -1, "B": +1, "C": +1, "D": -1}
WORD = {-1: "down", +1: "up"}


def _trace(case: str) -> np.ndarray:
    rng = np.random.default_rng(31)
    s = rng.normal(0.0, 5.0, N)
    for i in range(30):
        a = 4_000 + i * 6_000
        s[a:a + 100 + (i % 4) * 100] -= 100.0 + 200.0 * ((i * 7) % 10) / 9.0
    return {"A": BASE + s, "B": BASE - s, "C": -BASE - s, "D": -BASE + s}[case]


def _sentences(prov, df) -> list[str]:
    return [w for w in _build_warnings(prov, df) if "The Direction setting" in w]


def _template(sentence: str) -> str:
    """The sentence with its numbers and its two direction words taken out."""
    return re.sub(r"\b(up|down)\b", "DIR", re.sub(r"[+-]?\d+(?:\.\d+)?", "#", sentence))


# ================================================================================================
# Schmitt
# ================================================================================================

@pytest.mark.parametrize("case", CASES)
def test_a_forced_direction_against_a_decisive_measurement_says_so_once(case):
    x, right = _trace(case), RIGHT[case]
    wrong = -right

    # Auto and the direction the events really go: nothing about an Override.
    for forced in (None, right):
        df, prov = detect_events(x, FS, polarity=forced)
        assert prov["polarity"] == right and len(df) >= 25
        assert prov["polarity_warning"] is None
        assert _sentences(prov, df) == []

    df, prov = detect_events(x, FS, polarity=wrong)
    ev = prov["polarity_evidence"]
    assert prov["polarity_source"] == "provided" and prov["polarity"] == wrong
    assert ev["verdict"] == "measured" and ev["polarity"] == right
    assert ev["confidence"] >= _RUN_VOTE_DECISIVE, "the fixture's measurement is decisive"
    assert prov["polarity_warning"] is not None
    [sentence] = _sentences(prov, df)
    assert sentence == prov["polarity_warning"]

    n_forced = ev["n_down"] if wrong == -1 else ev["n_up"]
    n_measured = ev["n_down"] if right == -1 else ev["n_up"]
    assert sentence == (
        f"The Direction setting is forcing events {WORD[wrong]} (polarity={wrong:+d}), but the recording "
        f"measures events {WORD[right]} ({n_measured} {WORD[right]} against {n_forced} "
        f"{WORD[wrong]} coherent runs, confidence {ev['confidence']:.2f}); if that is not "
        "intended, set Direction to Automatic.")
    # One plain sentence: the headline cutter keeps all of it, and it says no physics.
    assert advisory_headline(sentence) == sentence
    assert sentence.count(". ") == 0 and "blockade" not in sentence and "enhancement" not in sentence


def test_the_four_cases_get_the_same_sentence_up_to_the_two_direction_words():
    """The mirror: the words differ only where the direction does."""
    templates = set()
    for case in CASES:
        df, prov = detect_events(_trace(case), FS, polarity=-RIGHT[case])
        [sentence] = _sentences(prov, df)
        templates.add(_template(sentence))
    assert len(templates) == 1, templates


@pytest.mark.parametrize("case", ["B", "C"])
def test_the_advisory_changes_no_detection_number(case, monkeypatch):
    """Only the sentence is new: the table and every other provenance entry are the same
    whether or not the advisory is written."""
    x, wrong = _trace(case), -RIGHT[case]
    df_with, prov_with = detect_events(x, FS, polarity=wrong)
    assert prov_with["polarity_warning"] is not None
    monkeypatch.setattr(detect_mod, "forced_polarity_warning", lambda *a, **k: None)
    df_without, prov_without = detect_events(x, FS, polarity=wrong)
    assert prov_without["polarity_warning"] is None
    pd.testing.assert_frame_equal(df_with, df_without, check_exact=True)
    # The wall-clock stamp differs between any two runs; the warning and the quality block
    # (which quotes it) are the two entries that carry the sentence.
    skip = {"polarity_warning", "measurement_quality", "detected_at"}
    keys = set(prov_with) - skip
    assert keys == set(prov_without) - skip
    for key in keys:
        a, b = prov_with[key], prov_without[key]
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        else:
            assert repr(a) == repr(b), key


def _vote_trace(*, n_up_runs: int, up_len: int, n_down_runs: int, down_len: int,
                amp: float = 20.0, seed: int = 1) -> np.ndarray:
    """A zero-baseline trace with exactly the requested coherent runs each way."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, 200_000)
    pos = 5_000
    for _ in range(n_up_runs):
        x[pos:pos + up_len] += amp
        pos += up_len + 5_000
    for _ in range(n_down_runs):
        x[pos:pos + down_len] -= amp
        pos += down_len + 5_000
    return x


def test_an_ambiguous_vote_is_not_quoted_against_the_users_direction():
    """3 up runs against 2 down (confidence 0.2) with near-equal sample mass: the detector
    itself does not call that decisive, so a forced direction either way draws no sentence."""
    x = _vote_trace(n_up_runs=3, up_len=30, n_down_runs=2, down_len=30)
    pol, ev = detect_polarity(x, 0.0)
    assert ev["verdict"] == "measured" and ev["confidence"] < _RUN_VOTE_DECISIVE
    for forced in (-1, +1):
        df, prov = detect_events(x, FS, baseline=0.0, polarity=forced)
        assert prov["polarity_source"] == "provided"
        assert prov["polarity_warning"] is None, (forced, prov["polarity_warning"])


def test_a_decisive_sample_mass_counts_and_is_quoted_as_samples():
    """Two long down runs against two short up runs: the run vote is a tie and the coherent
    sample mass (400 against 60) decides, decisively. Forcing UP is forcing against it, and the
    sentence says what was counted."""
    x = _vote_trace(n_up_runs=2, up_len=30, n_down_runs=2, down_len=200)
    pol, ev = detect_polarity(x, 0.0)
    assert pol == -1 and ev["decided_by"] == "coherent_samples"
    assert ev["confidence"] >= _RUN_VOTE_DECISIVE and ev["reported_vote"] == "coherent_samples"
    df, prov = detect_events(x, FS, baseline=0.0, polarity=+1)
    assert prov["polarity_warning"] == (
        "The Direction setting is forcing events up (polarity=+1), but the recording measures events "
        f"down ({ev['n_down']} down against {ev['n_up']} up coherent samples, confidence "
        f"{ev['confidence']:.2f}); if that is not intended, set Direction to Automatic.")
    df, prov = detect_events(x, FS, baseline=0.0, polarity=-1)         # agreeing: nothing
    assert prov["polarity_warning"] is None


# ================================================================================================
# CUSUM and the result of the module (what the Summary lists)
# ================================================================================================

@pytest.mark.parametrize("case", ["C", "D"])
def test_cusum_says_it_in_the_same_words(case):
    x, right = _trace(case), RIGHT[case]
    df, prov = detect_events_cusum(x, FS, polarity=right)
    assert prov["polarity_warning"] is None and _sentences(prov, df) == []
    df, prov = detect_events_cusum(x, FS, polarity=-right)
    ev = prov["polarity_evidence"]
    assert ev["verdict"] == "measured" and ev["confidence"] >= _RUN_VOTE_DECISIVE
    [sentence] = _sentences(prov, df)
    assert sentence.startswith(f"The Direction setting is forcing events {WORD[-right]} (polarity={-right:+d}), "
                               f"but the recording measures events {WORD[right]} (")
    schmitt_df, schmitt_prov = detect_events(x, FS, polarity=-right)
    assert _template(sentence) == _template(schmitt_prov["polarity_warning"])


@pytest.mark.parametrize("module_cls", [DetectSchmitt, DetectCusum])
@pytest.mark.parametrize("high_pass", [False, True])
def test_the_result_carries_the_sentence_with_and_without_high_pass(
        context_factory, module_cls, high_pass):
    """The module adapter has its own polarity advisory for the high-pass split run
    (``_polarity_warning_from_evidence``), which used to return nothing for a provided one."""
    x, right = _trace("C"), RIGHT["C"]
    extra = {"hp_enabled": True, "hp_cutoff_hz": 40.0} if high_pass else {}
    params = {"min_dwell_s": 5e-4, **extra}
    ok = module_cls().run(context_factory(x.astype(np.float32), fs=FS,
                                          params={**params, "polarity": right}))
    assert [w for w in ok.warnings if "The Direction setting" in w] == []
    bad = module_cls().run(context_factory(x.astype(np.float32), fs=FS,
                                           params={**params, "polarity": -right}))
    [sentence] = [w for w in bad.warnings if "The Direction setting" in w]
    assert f"The Direction setting is forcing events {WORD[-right]} (polarity={-right:+d})" in sentence
    assert bad.payload.provenance["polarity_warning"] == sentence


def test_the_high_passed_candidate_vote_never_says_the_override_sentence(
        context_factory, monkeypatch):
    """With High-pass on, the candidate run votes on the HIGH-PASSED trace, where the far edge
    of every event rings the other way and can reverse the vote, and its polarity may be one the
    path itself provided on a retry. Its "The Direction setting is forcing ..." sentence used to be kept in
    two exported provenance keys although the Override was right. The Override is judged once,
    on the trace without the High-pass; the candidate vote's evidence is still recorded."""
    from nanoscope.analysis import modules as modules_mod

    x, right = _trace("A"), RIGHT["A"]
    real = modules_mod.detect_events
    said: list[str] = []

    def reversed_vote(signal, fs, **kw):
        df, prov = real(signal, fs, **kw)
        forced = kw.get("polarity")
        if forced is not None:           # a ringing-reversed, decisive vote on this trace
            evidence = {**(prov.get("polarity_evidence") or {}), "verdict": "measured",
                        "polarity": -int(forced), "confidence": 1.0,
                        "n_down": 87 if forced == +1 else 0, "n_up": 87 if forced == -1 else 0}
            prov = {**prov, "polarity_evidence": evidence, "polarity_measured": -int(forced),
                    "polarity_warning": forced_polarity_warning(evidence, int(forced))}
            said.append(prov["polarity_warning"])
        return df, prov

    monkeypatch.setattr(modules_mod, "detect_events", reversed_vote)
    result = DetectSchmitt().run(context_factory(
        x.astype(np.float32), fs=FS,
        params={"min_dwell_s": 5e-4, "hp_enabled": True, "hp_cutoff_hz": 40.0,
                "polarity": right}))
    assert said and all("The Direction setting is forcing" in s for s in said), "the premise: it was said"
    prov = result.payload.provenance
    assert [w for w in result.warnings if "The Direction setting" in w] == []
    for key in ("polarity_warning", "candidate_signal_polarity_warning",
                "detection_polarity_warning"):
        assert "The Direction setting" not in str(prov.get(key)), key
    assert prov["candidate_signal_polarity_evidence"]["polarity"] == -right, "evidence kept"


def test_the_adapter_advisory_for_a_provided_polarity_is_the_same_sentence():
    ev = {"verdict": "measured", "polarity": +1, "confidence": 1.0, "n_down": 0, "n_up": 87}
    sentence = _polarity_warning_from_evidence(ev, -1, measured=False)
    assert sentence == (
        "The Direction setting is forcing events down (polarity=-1), but the recording measures events up "
        "(87 up against 0 down coherent runs, confidence 1.00); if that is not intended, set "
        "Direction to Automatic.")
    assert _polarity_warning_from_evidence(ev, +1, measured=False) is None       # agreeing
    weak = {**ev, "confidence": 0.2, "n_down": 4, "n_up": 6}
    assert _polarity_warning_from_evidence(weak, -1, measured=False) is None     # not decisive
    tie = {**ev, "verdict": "tie", "confidence": 0.0}
    assert _polarity_warning_from_evidence(tie, -1, measured=False) is None
    # What it said before for a measured polarity is untouched.
    assert _polarity_warning_from_evidence(ev, +1, measured=True) is None
