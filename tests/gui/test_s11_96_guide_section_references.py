"""Every "§" reference in the user guide is a section the guide has.

Section 9b sent the reader to "§3.6 above" for how a run takes its settings back. That number is a
section of a design document; the guide's section 3 is Calibration and has no numbered subsections.
The paragraph meant is in section 9b itself, below the sentence, and the guide now names it.
"""
from __future__ import annotations

import re
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "USER_GUIDE.md"
PARAGRAPH = "Undoing a run takes back the settings that led to it"


def _section_numbers(text: str) -> set[str]:
    return set(re.findall(r"^#{2,4} (\d+[a-z]?(?:\.\d+)*)\.? ", text, re.M))


def test_every_section_reference_names_a_section_of_the_guide():
    text = GUIDE.read_text(encoding="utf-8")
    numbers = _section_numbers(text)
    assert "9b" in numbers, "precondition: the headings are read"
    cited = set(re.findall(r"§§?(\d+[a-z]?(?:\.\d+)*)", text))
    assert cited, "precondition: the guide cites sections"
    assert not sorted(cited - numbers), sorted(cited - numbers)


def test_the_run_and_settings_sentence_points_at_its_paragraph_below():
    flat = " ".join(GUIDE.read_text(encoding="utf-8").split())
    sentence = f"as *{PARAGRAPH}*, below, describes for a re-run"
    assert sentence in flat
    assert f"**{PARAGRAPH}.**" in flat[flat.index(sentence):], "the paragraph it names follows"
