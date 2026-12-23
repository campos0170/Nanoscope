"""The Summary's median SNR and the noise figure the table's ``snr`` column is divided by.

Three layers are pinned apart: the pure ``(table, provenance) -> two values`` function, the
panel that shows them, and the real fill after a detection, a curation edit and a
reconciliation. The tooltips and the guide's sentences are pinned whole.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis.events import SCHEMA, EventSet, empty_df
from nanoscope.analysis.modules import DetectCusum, DetectSchmitt
from nanoscope.analysis.reconcile import CONSENSUS_MODULE_ID, reconcile_detections
from nanoscope.gui import analysis_panel as AP
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.panels import StatsPanel

from .test_reconcile_workflow import _window as _reconcile_window
from .test_s4_fe_summary_rows_and_units import _open_and_detect, _reject_deepest, _value

NOISE = 4.0
DASH = "—"
NEW_KEYS = ("median_snr", "noise_rms_pA")
TEXTS = ("per source table", "not recorded", "varies between rows")

#: The two new tooltips, whole: paragraphs one blank line apart.
MEDIAN_SNR_TIP = "\n\n".join((
    "Median of the event table's snr over the ACCEPTED rows of this detection — the same rows "
    "as the medians above it.",
    "snr = depth_pA / noise RMS: a depth measured against the noise of the recording, not the "
    "score an event was detected at.",
    "In a Reconciled table each row keeps the noise RMS of the table it came from.",
))
NOISE_TIP = "\n\n".join((
    "The noise RMS this table's snr column is divided by, stored with the detection: 1.4826 × "
    "the median absolute deviation of the trace the detection measured its depths on, after "
    "that run's baseline is subtracted, taken over the whole recording. Re-measure depths "
    "keeps this figure, so after a re-measure it is the noise about the earlier baseline, not "
    "about the one the rows below name.",
    "It belongs to the detection, so accepting or rejecting events does not change it. It is "
    "NOT the Noise spectrum page's Total RMS noise, which integrates a spectrum; and when "
    "detection used a High-pass or local noise thresholds, it can differ from the noise those "
    "thresholds were set from.",
    "Instead of a number this row can read 'per source table' (a Reconciled table stores no "
    "figure of its own: each row keeps its source table's), 'not recorded' (the table carries "
    "no usable figure) or 'varies between rows' (some rows were divided by a different "
    "number).",
    "The unit in the row label is the channel's own, and reads 'units unknown' when neither "
    "the file nor Calibration has declared one. If Schmitt or CUSUM ran with Normalize on "
    "(Preprocess), the figure is in the normalized scale, not in that unit.",
))

#: What the guide says about the two rows: its two sentences after a run, and its snr column.
GUIDE_SAYS = (
    "The Summary also gives the **median SNR** of the accepted events and the **noise RMS** "
    "that the table's SNR column is divided by: the median moves when you accept or reject "
    "events, the noise RMS belongs to the detection and does not.",
    "A Reconciled table stores no noise RMS of its own, so that row reads *per source table*.",
    "| `snr` | `depth / noise RMS`. The Summary shows its median over the accepted events, and "
    "the noise RMS itself. |",
)


# ================================================================================================
# builders
# ================================================================================================
def _row(snr: float, accepted: bool = True, depth: float | None = None) -> tuple:
    """A (depth_pA, snr, accepted) triple; the depth agrees with NOISE unless given."""
    return (snr * NOISE if depth is None else depth, snr, accepted)


def _frame(*rows: tuple) -> pd.DataFrame:
    """A schema-true events frame from ``_row`` triples; every other cell is filler."""
    df = empty_df()
    for i, (depth, snr, accepted) in enumerate(rows):
        df.loc[i] = {
            "event_id": i, "recording": "rec", "pore_id": "p",
            "start_idx": 100 * i, "end_idx": 100 * i + 50, "t_start_s": 0.001 * i,
            "dwell_s": 5e-4, "baseline_pA": -1000.0, "depth_pA": depth,
            "frac_depth": 0.1, "ecd_pA_s": 0.05, "max_dev_pA": 110.0,
            "mean_dev_pA": 100.0, "rise_s": 1e-5, "fall_s": 1e-5, "snr": snr,
            "n_levels": 1, "filter_limited": False, "accepted": accepted, "flag": "",
        }
    return df.astype({c: d for c, (d, _, _) in SCHEMA.items()})


def _summary(df: pd.DataFrame, provenance) -> dict:
    """The function under test, with any warning it raises turned into a failure."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return AP._snr_summary_rows(df, provenance)


def _noise_row(df: pd.DataFrame, provenance=None):
    return _summary(df, {"noise_rms_pA": NOISE} if provenance is None
                    else provenance)["noise_rms_pA"]


# ================================================================================================
# the pure function -- median SNR
# ================================================================================================
def test_the_function_returns_exactly_the_two_summary_keys():
    assert set(_summary(_frame(_row(5.0)), {"noise_rms_pA": NOISE})) == set(NEW_KEYS)
    assert set(_summary(_frame(), None)) == set(NEW_KEYS)


def test_median_snr_is_taken_over_the_accepted_rows_only():
    df = _frame(_row(2.0), _row(3.0), _row(4.0), _row(50.0, False), _row(90.0, False))
    assert float(np.median(df["snr"])) == 4.0, "control: the all-rows median is another number"
    assert _summary(df, {})["median_snr"] == 3.0
    one_accepted = _frame(_row(5.0), _row(9.0, False))
    assert _summary(one_accepted, {})["median_snr"] == 5.0


def test_median_snr_ignores_rows_without_a_finite_snr():
    up = _frame(_row(2.0), _row(np.nan, depth=8.0), _row(np.inf, depth=8.0),
                _row(6.0), _row(7.0))
    down = _frame(_row(2.0), _row(-np.inf, depth=8.0), _row(6.0), _row(7.0))
    for df in (up, down):              # one infinity each: two of opposite sign would cancel
        assert _summary(df, {})["median_snr"] == 6.0


def test_median_snr_keeps_negative_and_very_large_values():
    assert _summary(_frame(_row(-7.0), _row(-3.0), _row(-1.0)), {})["median_snr"] == -3.0
    huge = _frame(_row(1e300), _row(2e300), _row(3e300))
    assert _summary(huge, {})["median_snr"] == 2e300


@pytest.mark.parametrize("rows", [(), (_row(2.0, False), _row(9.0, False))],
                         ids=["no rows", "every row rejected"])
def test_median_snr_is_none_when_no_row_is_accepted(rows):
    assert _summary(_frame(*rows), {"noise_rms_pA": NOISE})["median_snr"] is None


def test_median_snr_is_nan_when_no_accepted_row_has_a_finite_snr():
    mixed = _frame(_row(np.nan, depth=8.0), _row(np.inf, depth=8.0), _row(5.0, False))
    all_nan = _frame(_row(np.nan, depth=8.0), _row(np.nan, depth=8.0), _row(5.0, False))
    for df in (mixed, all_nan):
        median = _summary(df, {})["median_snr"]
        assert median is not None and np.isnan(median)


# ================================================================================================
# the pure function -- the noise figure
# ================================================================================================
def test_a_figure_the_rows_agree_with_is_returned_as_a_float():
    value = _noise_row(_frame(_row(2.0), _row(9.0, False)),
                       {"noise_rms_pA": np.float32(NOISE)})
    assert type(value) is float and value == NOISE


def test_an_empty_table_with_a_valid_figure_shows_the_figure():
    assert _noise_row(_frame()) == NOISE


@pytest.mark.parametrize("provenance", [
    {"reconciliation": {"version": 1}},
    {"reconciliation": {}, "noise_rms_pA": NOISE},
    {"reconciliation": None, "noise_rms_pA": "a word"},
    {"reconciliation": {"input_provenance": {"detect.schmitt": {"noise_rms_pA": NOISE}}}},
], ids=["block only", "with a figure", "with a bad figure", "figures nested inside"])
def test_a_reconciled_table_reads_per_source_table(provenance):
    """Recognised first, so neither a figure nor the rows can change the answer."""
    assert _noise_row(_frame(_row(2.0)), provenance) == "per source table"
    assert _noise_row(_frame(_row(2.0, depth=999.0)), provenance) == "per source table"


@pytest.mark.parametrize("provenance", [
    pytest.param(None, id="no provenance"),
    pytest.param({}, id="empty provenance"),
    pytest.param("not a mapping", id="provenance is a string"),
    pytest.param(float("nan"), id="provenance is a number"),
    pytest.param({"noise_rms_pA": None}, id="figure is None"),
    pytest.param({"noise_rms_pA": "a word"}, id="figure is a word"),
    pytest.param({"noise_rms_pA": {"noise_rms_pA": NOISE}}, id="figure is a mapping"),
    pytest.param({"noise_rms_pA": [NOISE]}, id="figure is a list"),
    pytest.param({"noise_rms_pA": float("nan")}, id="figure is nan"),
    pytest.param({"noise_rms_pA": float("inf")}, id="figure is plus infinity"),
    pytest.param({"noise_rms_pA": float("-inf")}, id="figure is minus infinity"),
    pytest.param({"noise_rms_pA": 0.0}, id="figure is zero"),
    pytest.param({"noise_rms_pA": -NOISE}, id="figure is negative"),
    pytest.param({"noise_rms_pA": 10 ** 400}, id="figure is too large for a float"),
])
def test_a_missing_or_unusable_figure_reads_not_recorded(provenance):
    """Including over rows that no figure could agree with: the figure is judged first."""
    for df in (_frame(), _frame(_row(2.0, depth=999.0), _row(3.0, False))):
        rows = _summary(df, provenance)
        assert rows["noise_rms_pA"] == "not recorded"


def test_a_figure_nested_under_polarity_evidence_is_never_read():
    nested = {"polarity_evidence": {"noise_rms_pA": NOISE}}
    assert _noise_row(_frame(_row(2.0)), nested) == "not recorded"
    both = {"noise_rms_pA": NOISE, "polarity_evidence": {"noise_rms_pA": 99.0}}
    assert _noise_row(_frame(_row(2.0)), both) == NOISE


def test_no_other_noise_figure_is_read_in_its_place():
    df = _frame(_row(2.0))
    others = {"detection_noise_rms_pA": 61.0, "measurement_noise_rms_pA": 61.0}
    assert _noise_row(df, {"noise_rms_pA": NOISE, **others}) == NOISE
    for key in others:
        assert _noise_row(df, {key: NOISE}) == "not recorded", key


def test_a_float32_round_trip_does_not_read_as_varying():
    noise = 3.6789
    depths = (0.0123456, 7.1234567, 123.456789, 4567.891234)
    exact = [(d, d / noise, True) for d in depths]
    for depth32, snr32 in ((True, False), (False, True), (True, True)):
        rows = [(float(np.float32(d)) if depth32 else d,
                 float(np.float32(s)) if snr32 else s, a) for d, s, a in exact]
        assert rows != exact, "control: the round trip changed the stored numbers"
        assert _noise_row(_frame(*rows), {"noise_rms_pA": noise}) == noise


@pytest.mark.parametrize("off, expected", [
    (5e-7, NOISE),
    (-5e-7, NOISE),
    (5e-6, "varies between rows"),
    (1e-3, "varies between rows"),
    (-1e-3, "varies between rows"),
])
def test_one_row_off_by_more_than_one_part_in_a_million_reads_varies(off, expected):
    df = _frame(_row(10.0), _row(20.0, depth=20.0 * NOISE * (1.0 + off)), _row(30.0))
    assert _noise_row(df) == expected


@pytest.mark.parametrize("miss, expected", [(2e-6, NOISE), (1e-5, "varies between rows")])
def test_the_allowance_of_a_shallow_row_is_a_millionth_of_the_noise(miss, expected):
    depth = 0.001                                      # far below the noise of 4
    assert _noise_row(_frame(_row((depth + miss) / NOISE, depth=depth))) == expected


@pytest.mark.parametrize("parts, expected", [(0.5, NOISE), (1.5, "varies between rows")])
def test_the_allowance_is_the_larger_of_depth_and_noise_not_their_sum(parts, expected):
    depth = NOISE                                      # their sum would allow twice as much
    miss = parts * 1e-6 * NOISE
    assert _noise_row(_frame(_row((depth + miss) / NOISE, depth=depth))) == expected


@pytest.mark.parametrize("scale", [1.0, 1e-3, 1e-12], ids=["pA", "nA", "A"])
def test_the_verdict_does_not_depend_on_the_scale_of_the_channel(scale):
    """A channel in nA, or a normalized trace, stores a figure far below 1."""
    noise = NOISE * scale

    def table(off: float) -> pd.DataFrame:
        return _frame((10.0 * noise, 10.0, True),
                      (20.0 * noise * (1.0 + off), 20.0, False),
                      (30.0 * noise, 30.0, True))

    assert _noise_row(table(0.0), {"noise_rms_pA": noise}) == noise
    assert _noise_row(table(5e-7), {"noise_rms_pA": noise}) == noise
    assert _noise_row(table(5e-6), {"noise_rms_pA": noise}) == "varies between rows"


def test_a_negative_depth_is_judged_by_its_size_and_sign():
    assert _noise_row(_frame(_row(-30.0), _row(0.0))) == NOISE
    assert _noise_row(_frame(_row(30.0, depth=-30.0 * NOISE))) == "varies between rows"

    deep = -4000.0                                     # in size, far above the noise of 4
    for off, expected in ((5e-7, NOISE), (5e-6, "varies between rows")):
        assert _noise_row(_frame(_row(deep / NOISE, depth=deep * (1.0 + off)))) == expected

    noise = 3.6789
    depth32 = float(np.float32(-4567.891234))
    snr32 = float(np.float32(-4567.891234 / noise))
    assert abs(snr32 * noise - depth32) > 1e-6 * noise, "control: the depth's size is needed"
    assert _noise_row(_frame((depth32, snr32, True)), {"noise_rms_pA": noise}) == noise


def test_a_rejected_row_that_contradicts_the_figure_counts():
    df = _frame(_row(10.0), _row(20.0, False, depth=999.0))
    assert _noise_row(df) == "varies between rows"


def test_a_whole_table_divided_by_another_figure_reads_varies():
    df = _frame(_row(1.0, depth=43.32), _row(2.0, depth=86.64))
    assert _noise_row(df, {"noise_rms_pA": 3.68}) == "varies between rows"


@pytest.mark.parametrize("figure, rows", [
    (NOISE, (_row(10.0), _row(20.0), _row(30.0))),
    (NOISE, (_row(10.0), _row(20.0, depth=999.0), _row(30.0))),
    (None, (_row(10.0), _row(20.0), _row(30.0))),
], ids=["a figure", "a contradiction", "no figure"])
def test_accepting_or_rejecting_rows_never_changes_the_noise_row(figure, rows):
    provenance = {"noise_rms_pA": figure}
    seen = {_noise_row(_frame(*[(d, s, bool(mask >> i & 1)) for i, (d, s, _) in enumerate(rows)]),
                       provenance)
            for mask in range(8)}
    assert len(seen) == 1, seen


def test_rows_without_a_finite_depth_or_snr_are_not_checked():
    df = _frame(_row(10.0),
                _row(np.nan, depth=999.0),
                _row(123.0, depth=np.nan),
                _row(np.inf, depth=999.0),
                _row(123.0, depth=np.inf))
    assert _noise_row(df) == NOISE


def test_a_huge_figure_reads_varies_without_a_warning():
    assert _noise_row(_frame(_row(20.0)), {"noise_rms_pA": 1e308}) == "varies between rows"


# ================================================================================================
# the function on the detectors' own tables
# ================================================================================================
@pytest.mark.parametrize("module, params", [
    (DetectSchmitt, {"k_in": 5.0, "k_out": 2.0}),
    (DetectCusum, {"cusum_k": 0.75, "cusum_h": 28.0}),
], ids=["schmitt", "cusum"])
def test_a_high_pass_detection_reads_the_noise_its_rows_were_divided_by(context_factory,
                                                                        module, params):
    raw = 100.0 + np.random.default_rng(0).normal(0.0, 1.5, 100_000)
    for i, (start, stop) in enumerate(((10_000, 10_300), (30_000, 30_250), (50_000, 50_400),
                                       (70_000, 70_200), (85_000, 85_350))):
        raw[start:stop] -= 30.0 + 4.0 * i
    context = context_factory(raw.astype(np.float32), fs=100_000.0, params={
        **params, "min_dwell_s": 5e-4, "hp_enabled": True, "hp_cutoff_hz": 40.0})
    events = module().run(context).payload
    stored = events.provenance["noise_rms_pA"]
    value = _noise_row(events.df, events.provenance)
    assert len(events.df) > 0
    assert type(value) is float and value == float(stored)
    assert value != events.provenance["detection_noise_rms_pA"]


# ================================================================================================
# the panel
# ================================================================================================
@pytest.fixture
def panel(qapp, qtbot):
    p = StatsPanel()
    qtbot.addWidget(p)
    return p


def _index(key: str) -> int:
    return [k for _label, k in StatsPanel._SUMMARY_ROWS].index(key)


def test_the_two_rows_sit_between_the_open_pore_and_the_baseline_window(panel):
    keys = [k for _label, k in StatsPanel._SUMMARY_ROWS]
    start = keys.index("median_baseline_pA")
    assert keys[start:start + 4] == ["median_baseline_pA", "median_snr", "noise_rms_pA",
                                     "baseline_window"]
    assert panel.summary_table.rowCount() == len(keys)


def test_the_noise_label_carries_the_declared_unit_and_the_snr_label_none(panel):
    panel.set_units("nA")
    assert panel.summary_label("noise_rms_pA") == "noise RMS (nA, whole recording)"
    assert panel.summary_label("median_snr") == "median SNR (accepted)"


def test_the_noise_label_says_units_unknown_when_none_is_declared(panel):
    assert panel.summary_label("noise_rms_pA") == "noise RMS (units unknown, whole recording)"
    assert "(pA" not in panel.summary_label("noise_rms_pA")
    assert panel.summary_label("median_snr") == "median SNR (accepted)"


@pytest.mark.parametrize("key", NEW_KEYS)
def test_each_new_row_explains_itself_on_its_cell_and_on_its_name(panel, key):
    tip = StatsPanel._ROW_TIPS[key]

    def both_say_it() -> bool:
        header = panel.summary_table.verticalHeaderItem(_index(key))
        return panel.summary_tooltip(key) == tip == header.toolTip()

    assert both_say_it()
    for units in ("nA", ""):
        panel.set_units(units)
        assert both_say_it(), units
    panel.set_summary({"median_snr": 6.0, "noise_rms_pA": "not recorded"})
    assert both_say_it()
    panel.clear_summary()
    assert both_say_it()


@pytest.mark.parametrize("key, text", [("median_snr", MEDIAN_SNR_TIP),
                                       ("noise_rms_pA", NOISE_TIP)], ids=NEW_KEYS)
def test_a_new_rows_tooltip_reads_in_full(key, text):
    assert StatsPanel._ROW_TIPS[key] == text


def test_the_noise_tooltip_quotes_every_text_the_row_can_read():
    said = (AP._NOISE_PER_SOURCE, AP._NOISE_NOT_RECORDED, AP._NOISE_VARIES)
    assert said == TEXTS
    for text in said:
        assert f"'{text}'" in StatsPanel._ROW_TIPS["noise_rms_pA"], text


def test_the_dwell_tooltip_counts_no_medians():
    assert StatsPanel._ROW_TIPS["median_dwell_us"] == (
        "Median of the event table's dwell_s over the ACCEPTED rows of this detection — the "
        "same rows the medians below it are taken over, and the same rows the rate above it "
        "counts.")


def _guide_text() -> str:
    path = Path(__file__).resolve().parents[2] / "docs" / "USER_GUIDE.md"
    return path.read_text(encoding="utf-8")


def test_the_guide_uses_the_words_the_app_shows():
    guide = " ".join(_guide_text().split())
    for sentence in GUIDE_SAYS:
        assert sentence in guide, sentence
    reads = re.search(r"stores no noise RMS of its own, so that row reads \*([^*]+)\*\.", guide)
    assert reads is not None and reads.group(1) == AP._NOISE_PER_SOURCE


def test_the_guide_says_it_where_it_describes_the_summary_after_a_run():
    after_a_run = [p for p in _guide_text().split("\n\n")
                   if p.startswith("After a run the **Summary** shows counts and rates")]
    assert len(after_a_run) == 1
    said = " ".join(after_a_run[0].split())
    assert GUIDE_SAYS[0] in said and GUIDE_SAYS[1] in said


def test_a_figure_is_shown_with_four_significant_digits(panel):
    panel.set_summary({"median_snr": 12.3456, "noise_rms_pA": 3.678912})
    assert panel.summary_text("median_snr") == "12.35"
    assert panel.summary_text("noise_rms_pA") == "3.679"


@pytest.mark.parametrize("text", TEXTS)
def test_a_text_is_shown_as_it_is(panel, text):
    panel.set_summary({"noise_rms_pA": text})
    assert panel.summary_text("noise_rms_pA") == text


@pytest.mark.parametrize("median", [None, float("nan")], ids=["none", "nan"])
def test_a_median_of_nothing_reads_as_the_dash(panel, median):
    panel.set_summary({"median_snr": median, "noise_rms_pA": 3.0})
    assert panel.summary_text("median_snr") == DASH


def test_clearing_the_summary_puts_the_dash_back(panel):
    panel.set_summary({"median_snr": 6.0, "noise_rms_pA": 3.0})
    panel.clear_summary()
    assert [panel.summary_text(k) for k in NEW_KEYS] == [DASH, DASH]


# ================================================================================================
# the real fill
# ================================================================================================
@pytest.fixture
def win(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


def _detected(win):
    return win._analysis_panel.current_detection().payload


def _accepted_median(df: pd.DataFrame) -> str:
    snr = df.loc[df["accepted"].to_numpy(dtype=bool), "snr"].to_numpy(dtype=float)
    return f"{np.median(snr[np.isfinite(snr)]):.4g}"


def test_a_detection_shows_the_accepted_median_and_the_stored_noise(win, tmp_path):
    _open_and_detect(win, tmp_path)
    events = _detected(win)
    assert _value(win, "median_snr") == _accepted_median(events.df)
    assert _value(win, "noise_rms_pA") == f"{events.provenance['noise_rms_pA']:.4g}"


def test_rejecting_rows_moves_the_median_snr_and_leaves_the_noise(win, tmp_path):
    _open_and_detect(win, tmp_path)
    median, noise = _value(win, "median_snr"), _value(win, "noise_rms_pA")
    _reject_deepest(win, 4)
    assert _value(win, "median_snr") != median
    assert _value(win, "median_snr") == _accepted_median(_detected(win).df)
    assert _value(win, "noise_rms_pA") == noise


def test_rejecting_every_row_dashes_the_median_and_keeps_the_noise(win, tmp_path):
    _open_and_detect(win, tmp_path)
    noise = _value(win, "noise_rms_pA")
    _reject_deepest(win, len(_detected(win).df))
    assert _value(win, "median_snr") == DASH
    assert _value(win, "noise_rms_pA") == noise != DASH


def test_a_row_divided_by_another_figure_reads_varies_on_screen(win, tmp_path):
    """Rejecting that row does not hide it: the fill hands the function the whole table."""
    _open_and_detect(win, tmp_path)
    events = _detected(win)
    df = events.df.copy()
    odd = df.index[0]
    df.loc[odd, "snr"] *= 1.5
    for accepted in (True, False):
        df.loc[odd, "accepted"] = accepted
        win._analysis_panel._fill_summary(EventSet(df, events.provenance))
        assert _value(win, "noise_rms_pA") == "varies between rows", accepted
        assert _value(win, "median_snr") == _accepted_median(df) != DASH


def test_a_detection_without_the_figure_reads_not_recorded(win, tmp_path):
    _open_and_detect(win, tmp_path)
    events = _detected(win)
    median = _value(win, "median_snr")
    stripped = EventSet(events.df, {
        k: v for k, v in events.provenance.items() if k != "noise_rms_pA"})
    win._analysis_panel._fill_summary(stripped)
    assert _value(win, "noise_rms_pA") == "not recorded"
    assert _value(win, "median_snr") == median != DASH


def test_a_table_of_no_events_still_shows_its_noise(win, tmp_path):
    _open_and_detect(win, tmp_path)
    events = _detected(win)
    win._analysis_panel._fill_summary(EventSet(empty_df(), dict(events.provenance)))
    assert _value(win, "median_snr") == DASH
    assert _value(win, "noise_rms_pA") == f"{events.provenance['noise_rms_pA']:.4g}"


def test_a_reconciled_table_reads_per_source_table_and_still_has_a_median(qtbot, tmp_path):
    window, _doc_id, sources = _reconcile_window(qtbot, tmp_path)
    for source, snr in zip(sources, ((8.0, 12.0), (8.0, 4.0))):
        source.payload.df["snr"] = np.asarray(snr)
        source.payload.df["depth_pA"] = np.asarray(snr) * 2.5
        source.payload.provenance["noise_rms_pA"] = 2.5     # a figure per source, none overall
    window._session.add_result(reconcile_detections(sources).result)
    QtWidgets.QApplication.processEvents()
    panel = window._analysis_panel
    assert panel.current_detection().module_id == CONSENSUS_MODULE_ID
    median = _value(window, "median_snr")
    assert median == _accepted_median(panel.current_events_df()) != DASH
    assert _value(window, "noise_rms_pA") == "per source table"
