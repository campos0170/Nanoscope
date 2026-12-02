"""The Event gallery's "Same depth scale" follows the direction of the events.

The shared scale draws every tile on one window around its OWN baseline: room for the whole
depth on the side the events go to, and a quarter of it on the other side for open-pore noise.
That window used to be the same whatever the table's polarity -- ``[baseline - span,
baseline + 0.25 * span]`` -- so for a recording whose events go UP, an event's plateau left
the tile through the top rim: measured on 73 events, 53 of 73 tiles were clipped for events up
against 0 for events down, and a 60 pA event looked like a 300 pA one. Unticking the box was
fine in every case. The window is now turned over for a table whose recorded polarity is +1,
and the level bars (which are placed with the same scale) follow it.

The four cases are ONE noise and event realisation ``s(t)`` (events negative-going) on a
baseline ``b``, so each is the exact mirror of another:

    A  positive baseline, events DOWN   (blockade)     b + s
    B  positive baseline, events UP     (enhancement)  b - s       (A mirrored about b)
    C  negative baseline, events UP     (blockade)    -b - s       (A with its sign flipped)
    D  negative baseline, events DOWN   (enhancement) -b + s       (B with its sign flipped)

so A and D draw the same tile pictures, B and C draw the same, and A and B are vertical
mirrors of each other. Polarity is MEASURED (Auto), as in the app, and handed to the gallery
the way ``MainWindow`` hands it: in the detection's provenance.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis.detect import detect_events
from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.event_gallery import _LEVEL_MIN_TILE_H, EventGalleryWindow

FS = 100_000.0
N = 400_000
BASE = 100.0
NOISE = 0.5
N_EVENTS = 60
WIDTH = 140                         # the Medium tile's waveform width in pixels
CASES = ("A", "B", "C", "D")
#: What Auto must measure for each case (the signed current: a blockade on a negative baseline
#: goes UP).
POLARITY = {"A": -1, "B": +1, "C": +1, "D": -1}


# ================================================================================================
# builders
# ================================================================================================

def _planted() -> list[tuple[int, int, float, float | None]]:
    """``(start, end, depth, second_level_depth_or_None)`` for 60 events.

    Fifty-eight ordinary ones whose depths climb from 10 to 30 pA (every sixth has a second
    level at half the depth, for the level bars), then two deliberate outliers of 60 and 70 pA
    that sit beyond the shared span (its 98th percentile) and may clip at the far rim, exactly
    as a freak deep event does in the real app.
    """
    out = []
    for i in range(N_EVENTS):
        start = 4_000 + i * 6_000
        length = 300 + (i % 5) * 100
        if i < 58:
            depth = 10.0 + 20.0 * i / 57.0
            second = depth * 0.5 if i % 6 == 3 else None
        else:
            depth, second = (60.0, None) if i == 58 else (70.0, None)
        out.append((start, start + length, depth, second))
    return out


def _s() -> np.ndarray:
    """The events and the noise: events negative-going, zero baseline."""
    s = np.random.default_rng(21).normal(0.0, NOISE, N)
    for a, z, d1, d2 in _planted():
        if d2 is None:
            s[a:z] -= d1
        else:
            mid = (a + z) // 2
            s[a:mid] -= d1
            s[mid:z] -= d2
    return s


def _trace(case: str) -> np.ndarray:
    s = _s()
    x = {"A": BASE + s, "B": BASE - s, "C": -BASE - s, "D": -BASE + s}[case]
    return np.ascontiguousarray(x, dtype=np.float32)


def _gallery(case: str, qtbot, tmp_path):
    """A standalone gallery fed with the Auto detection of ``case``;
    ``(gal, doc_id, df, prov, x)``."""
    x = _trace(case)
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / f"mirror_{case}.dat", format_name="synthetic",
                         n_samples=x.size, sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, channels=(info,))
    session = Session()
    doc_id = session.add_document(TraceDocument(meta=meta, channels=(x,)))
    df, prov = detect_events(x, FS, min_dwell_s=2e-4)
    assert len(df) == N_EVENTS, f"case {case}: the detector found {len(df)} of {N_EVENTS} events"
    assert prov["polarity"] == POLARITY[case], (case, prov["polarity"])
    gal = EventGalleryWindow(session)
    qtbot.addWidget(gal)
    gal.set_events(doc_id, 0, df, provenance=dict(prov))
    return gal, doc_id, df, prov, x


def _plateau_on_the_rims(gal, df) -> tuple[int, int]:
    """How many tiles have (at least half of) their event drawn flat on the TOP rim, and on
    the BOTTOM rim, of the tile: the plateau of an event deeper than the window shows."""
    top = bottom = 0
    for i in range(len(df)):
        lo_n, hi_n, (e0, e1) = gal.envelope_for(i, WIDTH)
        a = int(round(e0 * (lo_n.size - 1)))
        z = max(int(round(e1 * (lo_n.size - 1))), a + 1)
        top += float(np.median(hi_n[a:z])) <= 0.0
        bottom += float(np.median(lo_n[a:z])) >= 1.0
    return int(top), int(bottom)


def _beyond_the_span(gal, df) -> int:
    """The deliberate outliers: events deeper than the shared span."""
    return int(np.count_nonzero(np.abs(df["depth_pA"].to_numpy(dtype=float)) > gal._shared_span()))


# ================================================================================================
# the picture: nothing is cut off at the rim the events go to
# ================================================================================================

@pytest.mark.parametrize("case", CASES)
def test_the_shared_scale_keeps_an_event_on_the_tile_whichever_way_it_goes(case, qtbot, tmp_path):
    """The defect: with events UP (B, C) 53 of 73 tiles were cut off at the top; with events
    DOWN (A, D) none were. Whatever the direction, only the deliberate outliers beyond the
    shared span may reach the far rim, and nothing may sit on the rim the events come FROM."""
    gal, _doc, df, prov, _x = _gallery(case, qtbot, tmp_path)
    gal.set_shared_scale(True)
    top, bottom = _plateau_on_the_rims(gal, df)
    outliers = _beyond_the_span(gal, df)
    assert outliers == 2, "the fixture plants two events beyond the shared span"
    far, near = (bottom, top) if prov["polarity"] == -1 else (top, bottom)
    assert near == 0, f"case {case}: {near} tiles flat on the rim the events start from"
    assert far <= outliers, (
        f"case {case} (polarity {prov['polarity']:+d}): {far} of {len(df)} tiles are cut off "
        f"at the rim the events go to; only the {outliers} outliers beyond the span may be")


@pytest.mark.parametrize("case", CASES)
def test_a_deep_event_still_looks_deeper_than_a_shallow_one_in_either_direction(
        case, qtbot, tmp_path):
    """What "Same depth scale" is FOR (its tooltip: "a deep event looks deeper than a shallow
    one"): the excursion drawn is proportional to the depth, up events included."""
    gal, _doc, df, _prov, _x = _gallery(case, qtbot, tmp_path)
    gal.set_shared_scale(True)
    depth = np.abs(df["depth_pA"].to_numpy(dtype=float))
    reach = {}
    for row in (int(np.argmin(depth)), int(np.argsort(depth)[len(depth) // 2])):
        lo, hi, _ = gal.envelope_for(row, WIDTH)
        reach[row] = float(lo.max()) - float(hi.min())
    shallow, deeper = sorted(reach, key=lambda r: depth[r])
    assert depth[deeper] > 1.5 * depth[shallow]
    assert reach[deeper] > reach[shallow] * 1.3, (case, reach, depth[[shallow, deeper]])


def test_up_and_down_events_draw_vertical_mirrors_of_each_other(qtbot, tmp_path):
    """A is the trace, B is A mirrored about the baseline: every tile of B is the vertical
    mirror of the same tile of A. C is A with its sign flipped, so it draws B's picture, and
    D draws A's: the tile follows the direction of the events and not the sign of the baseline."""
    pictures = {}
    for case in CASES:
        gal, _doc, df, _prov, _x = _gallery(case, qtbot, tmp_path)
        gal.set_shared_scale(True)
        pictures[case] = (df["start_idx"].to_numpy(), [gal.envelope_for(i, WIDTH) for i in range(len(df))])
    starts = pictures["A"][0]
    for case in CASES:
        np.testing.assert_array_equal(pictures[case][0], starts)
    # Normalised with 0 at the top, so the mirror of a picture is 1 - y with the bands swapped.
    tol = 0.02
    worst = 0.0
    for (lo_a, hi_a, _), (lo_b, hi_b, _), (lo_c, hi_c, _), (lo_d, hi_d, _) in zip(
            pictures["A"][1], pictures["B"][1], pictures["C"][1], pictures["D"][1]):
        worst = max(worst,
                    float(np.abs(lo_a - (1.0 - hi_b)).max()), float(np.abs(hi_a - (1.0 - lo_b)).max()),
                    float(np.abs(lo_b - lo_c).max()), float(np.abs(hi_b - hi_c).max()),
                    float(np.abs(lo_a - lo_d).max()), float(np.abs(hi_a - hi_d).max()))
    assert worst < tol, f"A/B/C/D tile pictures differ by up to {worst:.3f} of the tile height"


@pytest.mark.parametrize("case", CASES)
def test_the_open_pore_is_drawn_where_the_baseline_is_on_the_tile(case, qtbot, tmp_path):
    """The baseline sits a fifth of the tile in from the rim the events come FROM: 0.2 from the
    top for events down, 0.8 for events up. The open-pore flank of the tile is drawn exactly
    there, which is the line anything else drawn on the tile has to agree with."""
    gal, _doc, df, prov, _x = _gallery(case, qtbot, tmp_path)
    gal.set_shared_scale(True)
    expect = 0.2 if prov["polarity"] == -1 else 0.8
    for row in (0, 17, 40):
        r = df.iloc[row]
        lo_n, hi_n, _ev = gal.envelope_for(row, WIDTH)
        top, full = gal._tile_scale(r, lo_n, hi_n)
        assert (top - float(r["baseline_pA"])) / full == pytest.approx(expect, abs=1e-9)
        flank = slice(0, 12)                              # the open pore before the event
        drawn = float(np.median((lo_n[flank] + hi_n[flank]) / 2.0))
        assert drawn == pytest.approx(expect, abs=0.03), (case, row, drawn)


# ================================================================================================
# what is drawn ON the tile with the same scale: the CUSUM level bars
# ================================================================================================

def _levels_for(df, x) -> tuple[pd.DataFrame, dict[int, list[tuple[int, int]]]]:
    """A level table for the two-level events: one row per level, at the signal's own median
    over the level's samples (what a fit of a flat level returns); and, per table row, the
    sample spans of its two levels."""
    rows, spans = [], {}
    for a, z, _d1, d2 in _planted():
        if d2 is None:
            continue
        row = int(np.argmin(np.abs(df["start_idx"].to_numpy() - a)))
        assert abs(int(df["start_idx"].iloc[row]) - a) < 10
        eid, mid = int(df["event_id"].iloc[row]), (a + z) // 2
        spans[row] = [(a, mid), (mid, z)]
        for s, e in spans[row]:
            rows.append({"event_id": eid, "start_idx": s, "end_idx": e,
                         "level_pA": float(np.median(x[s:e]))})
    return pd.DataFrame(rows), spans


@pytest.mark.parametrize("case", CASES)
def test_level_bars_sit_on_the_trace_whichever_way_the_events_go(case, qtbot, tmp_path):
    """Both bars of every two-level event are drawn, and each lies inside the min/max band of
    the waveform over the samples it annotates -- the same axis as the waveform. (For events
    up the bars of every event deeper than a quarter of the span used to be dropped, because
    the scale put them above the top of the tile.)

    The columns of a level are found the way the envelope cuts its window (``per`` samples to
    a column), which is not exactly the fraction of the window the bar's x extent uses; only
    the y axis is under test here."""
    gal, _doc, df, _prov, x = _gallery(case, qtbot, tmp_path)
    gal.set_shared_scale(True)
    levels, spans = _levels_for(df, x)
    assert len(spans) >= 8
    gal.set_levels(levels)
    eps = 0.02                                            # 2 px on a 100 px tile
    for row, level_spans in spans.items():
        bars = gal.level_bars_for(row, WIDTH, _LEVEL_MIN_TILE_H + 24)
        assert len(bars) == 2, f"case {case} row {row}: {len(bars)} of 2 level bars drawn"
        lo_n, hi_n, _ev = gal.envelope_for(row, WIDTH)
        r = df.iloc[row]
        lo_i, hi_i = gal._envelopes.window_bounds(int(r["start_idx"]), int(r["end_idx"]))
        per = (hi_i - lo_i) // WIDTH
        for (s, e), (f0, f1, y) in zip(level_spans, bars):
            assert f0 == pytest.approx((s - lo_i) / (hi_i - lo_i), abs=1e-9)
            cols = slice((s - lo_i) // per + 1, (e - lo_i) // per - 1)
            assert cols.stop - cols.start >= 5
            inside = (hi_n[cols] - eps <= y) & (y <= lo_n[cols] + eps)
            assert inside.mean() >= 0.9, (
                f"case {case} row {row}: the level bar at y={y:.2f} is on the trace in only "
                f"{inside.mean():.0%} of the columns it spans")


# ================================================================================================
# the other scale, and a table with no recorded direction
# ================================================================================================

@pytest.mark.parametrize("case", CASES)
def test_the_own_scale_picture_does_not_depend_on_the_recorded_direction(case, qtbot, tmp_path):
    """With the box unticked each tile fills its own height top to bottom -- which was right
    in every case -- and it is drawn from the data alone: the polarity stamped on the table
    changes nothing."""
    gal, doc_id, df, prov, _x = _gallery(case, qtbot, tmp_path)
    gal.set_shared_scale(False)
    drawn = {}
    for label, stamp in (("none", None), ("down", -1), ("up", +1)):
        p = {k: v for k, v in prov.items() if k != "polarity"}
        if stamp is not None:
            p["polarity"] = stamp
        gal.set_events(doc_id, 0, df, provenance=p)
        gal.set_shared_scale(False)
        drawn[label] = [gal.envelope_for(i, WIDTH) for i in range(0, len(df), 7)]
    for label in ("down", "up"):
        for (lo_a, hi_a, e_a), (lo_b, hi_b, e_b) in zip(drawn["none"], drawn[label]):
            np.testing.assert_array_equal(lo_a, lo_b)
            np.testing.assert_array_equal(hi_a, hi_b)
            assert e_a == e_b
    for lo_n, hi_n, _ev in drawn["up"]:
        assert float(hi_n.min()) == pytest.approx(0.0, abs=1e-6)
        assert float(lo_n.max()) == pytest.approx(1.0, abs=1e-6)


def test_a_table_with_no_recorded_polarity_keeps_the_window_it_always_had(qtbot, tmp_path):
    """The window for events down is ``[baseline - span, baseline + 0.25 * span]``; a table
    that never recorded its direction (a legacy or hand-built one) still gets exactly that, and
    so does one whose recorded value is not a direction. Only +1 turns the window over."""
    gal, doc_id, df, prov, _x = _gallery("A", qtbot, tmp_path)
    gal.set_shared_scale(True)
    r = df.iloc[10]
    span = gal._shared_span()
    base = float(r["baseline_pA"])
    window = lambda: tuple(gal._tile_scale(r, np.array([0.0]), np.array([0.0])))  # noqa: E731
    without = {k: v for k, v in prov.items() if k != "polarity"}
    for p, expect_top in (
            (without, base + 0.25 * span),
            ({**without, "polarity": None}, base + 0.25 * span),
            ({**without, "polarity": 0}, base + 0.25 * span),
            ({**without, "polarity": "up"}, base + 0.25 * span),
            ({**without, "polarity": -1}, base + 0.25 * span),
            ({**without, "polarity": +1}, base + span),
            ({**without, "polarity": 1.0}, base + span)):
        gal.set_events(doc_id, 0, df, provenance=p)
        top, full = window()
        assert top == pytest.approx(expect_top), p.get("polarity", "(none)")
        assert full == pytest.approx(1.25 * span)
    gal.set_events(doc_id, 0, df)                         # no provenance at all
    assert window()[0] == pytest.approx(base + 0.25 * span)


@pytest.mark.parametrize("polarity", [-1, +1])
def test_a_row_with_no_usable_baseline_is_framed_from_the_extreme_the_events_start_from(
        polarity, qtbot, tmp_path):
    """No finite open pore on the row: the window is anchored on the extreme of the drawn
    samples the events start FROM -- the highest for events down, the lowest for events up --
    and keeps the same room on the same sides as with a baseline."""
    gal, doc_id, df, prov, _x = _gallery("A", qtbot, tmp_path)
    gal.set_shared_scale(True)
    gal.set_events(doc_id, 0, df, provenance={**prov, "polarity": polarity})
    span = gal._shared_span()
    r = df.iloc[10].copy()
    r["baseline_pA"] = np.nan
    lo, hi = np.array([60.0, 80.0, 95.0]), np.array([70.0, 99.0, 104.0])
    top, full = gal._tile_scale(r, lo, hi)
    assert full == pytest.approx(1.25 * span)
    assert top == pytest.approx(60.0 + span if polarity == +1 else 104.0 + 0.25 * span)


# ================================================================================================
# the wired window: MainWindow hands the gallery the detection's direction
# ================================================================================================

@pytest.fixture
def up_win(qapp, qtbot, tmp_path):
    """A MainWindow with the Auto detection of case B (events UP on a positive baseline)."""
    from nanoscope.gui.main_window import MainWindow

    x = _trace("B")
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "up.dat", format_name="synthetic", n_samples=x.size,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, channels=(info,))
    w = MainWindow()
    qtbot.addWidget(w)
    doc_id = w._session.add_document(TraceDocument(meta=meta, channels=(x,)))
    w._create_default_layers(w._session.document(doc_id))
    w._on_selection(doc_id, 0)
    w._analysis_panel._detection.min_dwell_s.setValue(3e-4)
    with qtbot.waitSignal(w._analysis_controller.finished, timeout=60_000):
        w._analysis_panel.trigger_detection()
    qtbot.wait(20)
    yield w, doc_id
    w._analysis_controller.abort()
    w._controller.abort()


def test_the_gallery_opened_from_the_menu_draws_up_events_whole(up_win, qtbot):
    """Through the menu action, as the user does, and through ``MainWindow``'s own hand-over of
    the detection (frame AND provenance), including the cheap re-read it does on a refresh."""
    w, doc_id = up_win
    res = w._session.results.get(doc_id, 0, "detect.schmitt")
    assert res.payload.provenance["polarity"] == +1
    w._act_event_gallery.trigger()
    qtbot.wait(30)
    gal = w._event_gallery
    assert gal is not None
    df = gal.frame()
    assert len(df) >= 55
    gal.set_shared_scale(True)
    top, bottom = _plateau_on_the_rims(gal, df)
    assert bottom == 0
    assert top <= _beyond_the_span(gal, df) <= 3, (top, bottom)

    w._refresh_event_gallery()                            # same frame: the cheap path
    w._refresh_event_gallery(quiet=True)
    top2, bottom2 = _plateau_on_the_rims(gal, df)
    assert (top2, bottom2) == (top, bottom)
