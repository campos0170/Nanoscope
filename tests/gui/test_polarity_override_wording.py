"""The Polarity "Override" names a DIRECTION, not a physical reading.

It used to offer "blockade (down, -1)" and "enhancement (up, +1)". That ties the word to the
direction, and the word is a statement about the sign of the open-pore current: on a negative
baseline an ordinary blockade goes UP (the app's own "Found in data" line says "blockade (up)"
there). Measured on a negative-baseline recording with 73 events, choosing the row by its word
("blockade") forced events down and found 1 event instead of 73, and nothing said the choice was
the reason. The rows now say only which way the events go on the trace as drawn:

    auto (measure)      events down (−1)      events up (+1)

The stored value is, and always was, the number (None / -1 / +1): a project or a form draft
holds ``params()['polarity']`` and never the text, so a recording saved before the rename
restores to the same row.

The second half is the sentence the result now carries when the forced direction goes against a
direction the detector itself calls decisive (the measured run counts, at a confidence it
arbitrates no further): one plain sentence that names the Override.

The four cases are one noise and event realisation ``s(t)`` (events negative-going) on a
baseline ``b``:  A = b + s (positive baseline, events down), B = b - s (positive, up),
C = -b - s (negative, up), D = -b + s (negative, down).
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import json
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.analysis import conditioning_recipes as cr
from nanoscope.analysis.detect import detect_events
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.panels import DetectionPanel

#: The three rows, in order. The minus sign is the true minus (U+2212) the panel's other signed
#: labels use ("[−1, +1]"), and the rows carry no physical word.
ROWS = ["Automatic", "Down", "Up"]
OLD_ROWS = ["auto (measure)", "blockade (down, -1)", "enhancement (up, +1)"]
AUTO, DOWN, UP = 0, 1, 2

FS = 20_000.0
N = 200_000
BASE = 500.0
CASES = ("A", "B", "C", "D")
#: What Auto measures per case (the signed current: a blockade on a negative baseline goes UP).
RIGHT = {"A": -1, "B": +1, "C": +1, "D": -1}


def _trace(case: str) -> np.ndarray:
    rng = np.random.default_rng(31)
    s = rng.normal(0.0, 5.0, N)
    for i in range(30):
        a = 4_000 + i * 6_000
        s[a:a + 100 + (i % 4) * 100] -= 100.0 + 200.0 * ((i * 7) % 10) / 9.0
    x = {"A": BASE + s, "B": BASE - s, "C": -BASE - s, "D": -BASE + s}[case]
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()


def _open(w: MainWindow, case: str, tmp_path) -> str:
    x = _trace(case)
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / f"override_{case}.dat", format_name="synthetic",
                         n_samples=x.size, sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, channels=(info,))
    doc_id = w._session.add_document(TraceDocument(meta=meta, channels=(x,)))
    w._create_default_layers(w._session.document(doc_id))
    w._on_selection(doc_id, 0)
    return doc_id


def _detect(w: MainWindow, qtbot, doc_id: str):
    with qtbot.waitSignal(w._analysis_controller.finished, timeout=60_000):
        w._analysis_panel.trigger_detection()
    qtbot.wait(20)
    return w._session.results.get(doc_id, 0, "detect.schmitt")


# ================================================================================================
# the rows name only a direction
# ================================================================================================

def test_the_override_rows_name_only_the_direction(qapp, qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    rows = [panel.polarity_override.itemText(i) for i in range(panel.polarity_override.count())]
    assert rows == ROWS
    for text in rows:
        assert "blockade" not in text.lower() and "enhancement" not in text.lower(), text


def test_the_override_tooltip_says_the_direction_is_as_drawn_and_what_decides_the_word(
        qapp, qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    tip = panel.polarity_override.toolTip()
    assert "as drawn on the trace" in tip
    assert "blockade" in tip and "enhancement" in tip
    assert "sign of the open-pore current" in tip
    assert "negative baseline" in tip and "goes UP" in tip
    assert "Automatic reads the direction from the data" in tip and "the line below" in tip


def test_the_stored_choice_is_the_number_and_every_lookup_still_finds_the_row(qapp, qtbot):
    """``polarity_choice`` and ``set_polarity`` go by index and ``params()`` carries the number,
    so renaming the rows moves nothing that is stored or restored."""
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    for index, value in ((AUTO, None), (DOWN, -1), (UP, +1)):
        panel.polarity_override.setCurrentIndex(index)
        assert panel.polarity_choice() == value
        assert panel.params()["polarity"] == value
        panel.polarity_override.setCurrentIndex(AUTO if index != AUTO else UP)   # move away
        panel.set_polarity(value)
        assert panel.polarity_override.currentIndex() == index
        panel.polarity_override.setCurrentIndex(AUTO if index != AUTO else UP)
        panel.set_params({"polarity": value})
        assert panel.polarity_override.currentIndex() == index
        assert panel.polarity_override.currentText() == ROWS[index]
    panel.set_polarity(0)                               # not a direction: ignored
    panel.set_polarity(7)
    assert panel.polarity_override.currentIndex() == UP


def test_the_direction_is_in_view_and_not_repeated_in_the_folded_line(qapp, qtbot):
    """The row is one of the page's main settings, with Found under it. The line that says what is
    folded under More settings does not name it."""
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    for index in (AUTO, DOWN, UP):
        panel.polarity_override.setCurrentIndex(index)
        qapp.processEvents()
        folded = panel.detection_advanced_summary.text()
        assert folded == "Noise automatic · no max dwell · no merging"
        assert not panel.detection_advanced.isAncestorOf(panel.polarity_override)


@pytest.mark.parametrize("index", [AUTO, DOWN, UP])
def test_a_form_draft_or_project_saved_with_the_old_rows_restores_to_the_same_row(
        window, index):
    """What a build before the rename wrote holds the NUMBER (``AnalysisPanel.form_state`` is
    ``DetectionPanel.params`` plus the other forms', validated by ``core.form_draft_state`` as
    a number or None), never the row's text; so it restores to the same row, and so does the
    snapshot this build writes. Neither text, old or new, is in the saved form."""
    panel = window._analysis_panel
    det = panel.detection_panel
    value = (None, -1, +1)[index]
    # A form state exactly as 46.45.9 wrote it: the polarity is a plain JSON number.
    old = json.loads(json.dumps({**panel.form_state(),
                                 "detection": {**panel.form_state()["detection"],
                                               "polarity": value}}))
    det.polarity_override.setCurrentIndex(AUTO if index != AUTO else UP)
    panel.restore_form_state(old)
    assert det.polarity_override.currentIndex() == index
    assert det.polarity_choice() == value

    saved = json.dumps(panel.form_state())
    for text in (*OLD_ROWS, *ROWS[1:]):
        assert text not in saved
    det.polarity_override.setCurrentIndex(AUTO if index != AUTO else UP)
    panel.restore_form_state(json.loads(saved))
    assert det.polarity_override.currentIndex() == index


# ================================================================================================
# one vocabulary: the "Settings changed" notice says what the Override rows say
# ================================================================================================

def _chain_form(**over) -> dict:
    """A complete form as the chain judge reads it: the drift stage off unless asked."""
    return {**cr.complete_recipe({"filter_cutoff_hz": 10_000.0, "detrend_enabled": False}),
            "k_in": 5.0, "k_out": 3.0, "min_dwell_s": 2e-5, "max_dwell_s": None,
            "merge_gap_s": None, "polarity": None, **over}


@pytest.mark.parametrize("case", CASES)
def test_the_settings_changed_notice_names_the_direction_in_the_override_rows_words(
        qapp, qtbot, case):
    """The notice and the Details rows used to call polarity -1 "blockade" and +1 "enhancement"
    while the Override said otherwise (and on a negative baseline both words were backwards).
    They take the Override's own words now, by the direction the detector measured, in all four
    mirror cases: "Down" is "Down" whether the baseline is positive or negative."""
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    rows = [panel.polarity_override.itemText(i) for i in range(panel.polarity_override.count())]
    word = {None: rows[0], -1: rows[1], +1: rows[2]}
    assert word == {None: "Automatic", -1: "Down", +1: "Up"}

    measured = detect_events(_trace(case).astype(np.float64), FS)[1]["polarity"]
    assert measured == RIGHT[case]
    for drift in (False, True):                 # the polarity as a setting, and as the drift stage's
        for ran, now in ((None, measured), (measured, None)):
            status = cr.judge_chain(_chain_form(detrend_enabled=drift, polarity=now),
                                    _chain_form(detrend_enabled=drift, polarity=ran),
                                    module_id="detect.schmitt", detector_label="Schmitt")
            change = f"direction {word[ran]} → {word[now]}"
            assert [d.text for d in status.diffs] == [
                ("baseline drift " if drift else "") + change]
            assert status.headline.endswith(change)
            if not drift:
                assert status.headline == "⚠ Settings changed: " + change
            assert "blockade" not in status.sentence and "enhancement" not in status.sentence


# ================================================================================================
# the result says so when the forced direction goes against a decisive measurement
# ================================================================================================

def _override_sentences(res) -> list[str]:
    return [w for w in res.warnings if "The Direction setting is forcing" in w]


@pytest.mark.parametrize("case", CASES)
def test_the_summary_says_when_the_override_goes_against_a_decisive_measurement(
        window, qtbot, tmp_path, case):
    """All four cases, the same recording mirrored: on Auto, and with the Override on the
    direction the events really go, nothing is said; forced the other way, the detection finds
    almost nothing and the Summary's advisories carry ONE sentence that names the Override, the
    direction it forces and the direction measured, and reaches the screen whole."""
    doc_id = _open(window, case, tmp_path)
    det = window._analysis_panel.detection_panel
    right = RIGHT[case]
    word = {-1: "down", +1: "up"}

    det.polarity_override.setCurrentIndex(AUTO)
    res = _detect(window, qtbot, doc_id)
    assert res.payload.provenance["polarity"] == right
    n_events = len(res.payload.df)
    assert n_events >= 25
    assert _override_sentences(res) == []

    det.polarity_override.setCurrentIndex(DOWN if right == -1 else UP)        # the right way
    res = _detect(window, qtbot, doc_id)
    assert len(res.payload.df) == n_events
    assert _override_sentences(res) == []

    det.polarity_override.setCurrentIndex(UP if right == -1 else DOWN)        # the wrong way
    res = _detect(window, qtbot, doc_id)
    assert len(res.payload.df) < n_events // 2, "the wrong direction finds a fraction of them"
    [sentence] = _override_sentences(res)
    assert f"events {word[-right]} (polarity={-right:+d})" in sentence
    assert f"measures events {word[right]}" in sentence
    assert sentence.endswith("set Direction to Automatic.")
    assert "blockade" not in sentence and "enhancement" not in sentence
    stats = window._analysis_panel._stats
    assert sentence in stats.warnings_text()
    assert sentence in stats.warnings_label.text(), "the headline must not cut the sentence"
