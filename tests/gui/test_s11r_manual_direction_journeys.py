"""Which way a Manual table's events run, through the doors that file rows into it.

Beside a few long blockades, brief spikes the other way are taken for the events by the first of the
two whole-recording votes; on a gating pore the second one is wrong. There the events the person
marks decide: on the empty table made from the Table selector, through the preview, the add, a
converted measurement, a copied row and a rebuild. A table that holds rows keeps its direction.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis.events import MANUAL_MODULE_ID, EventSet
from nanoscope.analysis.measure import coerce_measurements
from nanoscope.core.analysis import AnalysisResult
from nanoscope.core.document import TraceDocument
from nanoscope.core.project import load_project, save_project
from nanoscope.core.segment import persistent_key
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 50_000.0
N = 250_000
I0, DEPTH, DWELL = 1000.0, 300.0, 2_000
SPANS = [(int(s), int(s) + DWELL) for s in np.linspace(0.05 * N, 0.95 * N, 7).astype(int)]
SPIKES = [end + at for _, end in SPANS[:-1] for at in (12_000, 24_000)]   # the first vote says "up"
OPEN_LEVEL = (20_000, 22_000)                                  # no event in it
UPWARD = (68_000, 68_200)                                      # a short stretch a test may raise


def _signal() -> np.ndarray:
    rng = np.random.default_rng(3)
    x = np.full(N, I0, dtype=np.float64) + rng.normal(0.0, 8.0, N)
    for s, e in SPANS:
        x[s:e] -= DEPTH
    for s in SPIKES:
        x[s:s + 25] += 0.5 * DEPTH
    return np.ascontiguousarray(x, dtype=np.float32)


def _doc(tmp_path, signal) -> TraceDocument:
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(
        path=tmp_path / "long.dat", format_name="synthetic", n_samples=int(signal.size),
        sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, channels=(info,))
    return TraceDocument(meta=meta, channels=(signal,))


def _open(win, tmp_path, signal=None) -> str:
    doc_id = win._session.add_document(_doc(tmp_path, _signal() if signal is None else signal))
    win._create_default_layers(win._session.document(doc_id))
    win._on_selection(doc_id, 0)
    return doc_id


@pytest.fixture
def win(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _table(win, doc_id, module_id=MANUAL_MODULE_ID):
    res = win._session.results.get(doc_id, 0, module_id)
    return None if res is None else res.payload


def _direction(win, doc_id):
    prov = _table(win, doc_id).provenance
    return prov["polarity"], prov["polarity_source"]


def _choose_manual(win):
    selector = win._analysis_panel._result_selector
    selector.setCurrentIndex(selector.findData(MANUAL_MODULE_ID))


def _depths(win, doc_id, module_id=MANUAL_MODULE_ID):
    return _table(win, doc_id, module_id).df["depth_pA"].to_numpy()


def test_the_first_event_decides_an_empty_table_and_undo_gives_the_empty_table_back(win, tmp_path):
    doc_id = _open(win, tmp_path)
    panel = win._analysis_panel
    _choose_manual(win)
    empty = _table(win, doc_id)
    assert len(empty.df) == 0
    assert _direction(win, doc_id) == (1, "measured_polarity")   # no span yet: the first vote
    stamped = empty.provenance["detected_at"]

    assert panel.add_manual_event(doc_id, 0, *SPANS[2]).ok

    assert _direction(win, doc_id) == (-1, "marked_events")
    assert _depths(win, doc_id) == pytest.approx([DEPTH], abs=5.0)
    assert _table(win, doc_id).provenance["baseline_polarity"] == -1
    assert _table(win, doc_id).provenance["detected_at"] == stamped

    win._act_undo.trigger()
    assert len(_table(win, doc_id).df) == 0
    assert _direction(win, doc_id) == (1, "measured_polarity")   # the table as it was chosen
    win._act_redo.trigger()
    assert _direction(win, doc_id) == (-1, "marked_events")
    assert _depths(win, doc_id) == pytest.approx([DEPTH], abs=5.0)


def test_the_preview_shows_the_row_the_add_stores_and_later_adds_keep_the_direction(win, tmp_path):
    doc_id = _open(win, tmp_path)
    panel = win._analysis_panel

    preview = panel.preview_hand_row(doc_id, 0, *SPANS[0])
    assert preview.row["depth_pA"] == pytest.approx(DEPTH, abs=5.0)
    assert preview.polarity == -1
    assert _table(win, doc_id) is None                            # a preview stores nothing

    assert panel.add_manual_event(doc_id, 0, *SPANS[0]).ok
    assert _depths(win, doc_id)[0] == pytest.approx(preview.row["depth_pA"], abs=1e-6)
    # a span that would vote the other way does not move a table that holds rows
    assert panel.add_manual_event(doc_id, 0, *OPEN_LEVEL).ok
    assert panel.add_manual_event(doc_id, 0, *SPANS[1]).ok
    assert _direction(win, doc_id) == (-1, "marked_events")
    df = _table(win, doc_id).df
    assert df.loc[df["start_idx"] != OPEN_LEVEL[0], "depth_pA"].to_numpy() == pytest.approx(
        DEPTH, abs=5.0)


def test_a_table_emptied_by_hand_is_decided_again(win, tmp_path):
    doc_id = _open(win, tmp_path)
    panel = win._analysis_panel
    assert panel.add_manual_event(doc_id, 0, *SPANS[0]).ok
    assert panel.delete_hand_made_events(_table(win, doc_id).df["event_id"]) == [0]
    assert len(_table(win, doc_id).df) == 0

    assert panel.add_manual_event(doc_id, 0, *SPANS[3]).ok
    assert _direction(win, doc_id) == (-1, "marked_events")
    assert _depths(win, doc_id) == pytest.approx([DEPTH], abs=5.0)


def test_a_contract_built_for_one_direction_is_not_reused_for_the_other(win, tmp_path):
    signal = _signal()
    signal[UPWARD[0]:UPWARD[1]] += np.float32(DEPTH)
    doc_id = _open(win, tmp_path, signal)
    panel = win._analysis_panel
    assert panel.preview_hand_row(doc_id, 0, *UPWARD).polarity == 1
    assert panel.preview_hand_row(doc_id, 0, *SPANS[0]).polarity == -1
    assert panel.preview_hand_row(doc_id, 0, *UPWARD).polarity == 1
    assert panel._manual_contract(doc_id, 0).polarity == 1        # no span: the first vote
    assert panel.add_manual_event(doc_id, 0, *SPANS[0]).ok
    assert _direction(win, doc_id) == (-1, "marked_events")
    assert _depths(win, doc_id) == pytest.approx([DEPTH], abs=5.0)


def test_fitted_edges_and_the_gap_check_read_the_span_on_hand(win, tmp_path):
    signal = _signal()
    s, e = SPANS[2]
    close = (e + 600, e + 600 + DWELL)                     # a second event 12 ms later
    signal[close[0]:close[1]] -= np.float32(DEPTH)
    doc_id = _open(win, tmp_path, signal)
    panel = win._analysis_panel

    fit, why = panel.fit_span_edges(doc_id, 0, s + 40, e - 40, px_samples=10.0, drawn=True)
    assert why == "" and fit.complete
    assert (fit.start.position, fit.end.position) == pytest.approx((s, e), abs=3)
    # a drag over two events is told apart, as on a table that has a row
    keys = win._trace_keys
    assert keys._holds_more_than_one_event((doc_id, 0), s, close[1])
    assert not keys._holds_more_than_one_event((doc_id, 0), s, e)
    assert _table(win, doc_id) is None


def test_measurements_and_copies_into_an_empty_table_decide_its_direction(win, tmp_path):
    doc_id = _open(win, tmp_path)
    panel = win._analysis_panel
    _choose_manual(win)
    key = persistent_key(win._session.document(doc_id))
    records = [{"measurement_id": i, "recording": "long.dat", "doc_key": key, "channel": "current",
                "channel_index": 0, "start_idx": s, "end_idx": e, "label": "", "units": "pA",
                "cal_gain": 1.0, "cal_offset": 0.0}
               for i, (s, e) in enumerate(SPANS[:3])]
    history = win._measure_history
    history.set_suspended(True)
    try:
        panel.measure_panel.set_measurements_df(coerce_measurements(pd.DataFrame(records)))
        history.checkpoint()
    finally:
        history.set_suspended(False)

    report = panel.convert_measurements([0, 1, 2])

    assert len(report.converted) == 3 and not report.created_table
    assert _direction(win, doc_id) == (-1, "marked_events")
    assert _depths(win, doc_id) == pytest.approx(DEPTH, abs=5.0)

    # copy the same three into the Manual table of a second recording that has only a detector table
    other = tmp_path / "other"
    other.mkdir()
    second = _open(win, other)
    source = _table(win, doc_id)
    win._session.add_result(AnalysisResult(
        module_id="detect.schmitt", module_version="1.0", doc_id=second, channel=0, params={},
        calibration_fingerprint=win._session.calibration(second, 0).fingerprint(),
        payload=EventSet(source.df.copy(), dict(source.provenance))))
    assert panel.current_detection().module_id == "detect.schmitt"
    report = panel.copy_hand_made_events(MANUAL_MODULE_ID)
    assert len(report.copied) == 3
    assert _direction(win, second) == (-1, "marked_events")
    assert _depths(win, second) == pytest.approx(DEPTH, abs=5.0)


def _gating_pore():
    """`gating_trace` of test_baseline_seam.py, an open level stepping -400/-110 pA every 20 ms
    with 120 pA blockades DOWN, and the spans of those that lie wholly on the -400 pA level."""
    rng = np.random.default_rng(5)
    n, level, dwell = 1_200_000, int(0.02 * FS), 100
    x = np.full(n, -400.0) + rng.normal(0.0, 14.0, n)
    for k, s in enumerate(range(0, n, level)):
        if k % 2:
            x[s:s + level] += 290.0
    s, clean = 2000, []
    while s < n - dwell - 2000:
        x[s:s + dwell] -= 120.0
        if (s // level) % 2 == 0 and 200 <= s % level and s % level + dwell <= level - 200:
            clean.append((s, s + dwell))
        s += int(rng.exponential(3000)) + dwell
    return x, clean


@pytest.mark.parametrize("mirror", [1.0, -1.0], ids=["blockades-down", "mirrored-up"])
def test_hand_marked_blockades_on_a_gating_pore_keep_their_direction(win, tmp_path, mirror):
    x, marked = _gating_pore()
    doc_id = _open(win, tmp_path, np.ascontiguousarray(mirror * x, dtype=np.float32))
    panel = win._analysis_panel

    for span in marked[10:60:10]:
        assert panel.add_manual_event(doc_id, 0, *span).ok

    assert _direction(win, doc_id) == (-int(mirror), "marked_events")
    assert _depths(win, doc_id) == pytest.approx(120.0, abs=30.0)
    assert (_table(win, doc_id).df["snr"] > 0).all()
    assert _table(win, doc_id).provenance["noise_rms_pA"] == pytest.approx(35.0, abs=2.0)


@pytest.mark.parametrize("mirror", [1.0, -1.0], ids=["blockades-down", "mirrored-up"])
def test_a_loose_first_mark_beside_a_level_step_does_not_turn_the_table(win, tmp_path, mirror):
    x, clean = _gating_pore()
    doc_id = _open(win, tmp_path, np.ascontiguousarray(mirror * x, dtype=np.float32))
    panel = win._analysis_panel

    # a blockade on the -110 pA level, 2 ms loose on each side, the next level step just after
    assert panel.add_manual_event(doc_id, 0, 55_634, 55_934).ok
    for span in clean[10:50:10]:
        assert panel.add_manual_event(doc_id, 0, *span).ok

    assert _direction(win, doc_id)[0] == -int(mirror)
    df = _table(win, doc_id).df
    assert df.loc[df["start_idx"] != 55_634, "depth_pA"].to_numpy() == pytest.approx(
        120.0, abs=30.0)
    assert _table(win, doc_id).provenance["noise_rms_pA"] == pytest.approx(35.0, abs=2.0)


def test_rebuild_turns_a_table_saved_the_wrong_way_round(win, qtbot, tmp_path):
    doc_id = _open(win, tmp_path)
    panel = win._analysis_panel
    _choose_manual(win)
    for span in SPANS[:3]:
        assert panel.add_manual_event(doc_id, 0, *span).ok
    # a saved table that has the direction the wrong way round, so every depth is negative
    stored = win._session.results.get(doc_id, 0, MANUAL_MODULE_ID)
    wrong = dict(stored.payload.provenance, polarity=1, polarity_source="measured_polarity")
    df = stored.payload.df.copy()
    df["depth_pA"] = -df["depth_pA"]
    win._session.add_result(AnalysisResult(
        module_id=MANUAL_MODULE_ID, module_version=stored.module_version, doc_id=doc_id,
        channel=0, params={}, calibration_fingerprint=stored.calibration_fingerprint,
        payload=EventSet(df, wrong), baseline_fingerprint=stored.baseline_fingerprint))

    assert panel.rebuild_manual_table() == "started"
    qtbot.waitUntil(lambda: "rebuilt_at" in _table(win, doc_id).provenance, timeout=20_000)

    assert _direction(win, doc_id) == (-1, "marked_events")
    assert _depths(win, doc_id) == pytest.approx(DEPTH, abs=5.0)


def test_a_saved_table_keeps_its_direction_after_a_reopen(qapp, qtbot, tmp_path):
    first = MainWindow()
    qtbot.addWidget(first)
    doc_id = _open(first, tmp_path)
    assert first._analysis_panel.add_manual_event(doc_id, 0, *SPANS[0]).ok
    path = tmp_path / "p.nanoscope"
    save_project(path, first._gather_project_state())
    first._dirty = False

    second = MainWindow()
    qtbot.addWidget(second)
    live = second._session.add_document(_doc(tmp_path, _signal()))
    second._create_default_layers(second._session.document(live))
    second._restore_state = load_project(path)
    second._apply_restore_for_doc(live)
    second._on_selection(live, 0)

    assert _direction(second, live) == (-1, "marked_events")
    assert second._analysis_panel.add_manual_event(live, 0, *SPANS[1]).ok
    assert _direction(second, live) == (-1, "marked_events")
    assert _depths(second, live) == pytest.approx(DEPTH, abs=5.0)
    second._dirty = False


@pytest.mark.parametrize("step", [-100.0, 100.0], ids=["down", "up"])
def test_a_coarse_recording_gets_no_manual_event(win, tmp_path, step):
    """Whole-pA digitisation over noise of half a step: most samples are on one value."""
    rng = np.random.default_rng(0)
    x = np.full(200_000, I0) + rng.normal(0.0, 0.5, 200_000)
    spans = [(int(s), int(s) + 100) for s in np.linspace(10_000, 190_000, 40)]
    for s, e in spans:
        x[s:e] += step
    doc_id = _open(win, tmp_path, np.round(x).astype(np.float32))
    panel = win._analysis_panel
    said = []
    panel.runRefused.connect(said.append)

    outcome = panel.add_manual_event(doc_id, 0, *spans[20])
    assert not outcome.ok and _table(win, doc_id) is None
    assert said[0].startswith("Nothing was added: The recording shows no measurable noise")

    _choose_manual(win)
    if step > 0:
        assert _table(win, doc_id) is None
        assert said[-1].startswith(
            "The Manual table could not be created: The recording shows no measurable noise")
    else:       # its first vote is wrong, and with no event marked nothing says so
        assert not panel.add_manual_event(doc_id, 0, *spans[20]).ok
        assert len(_table(win, doc_id).df) == 0
        assert said[-1] == said[0]
    assert panel.preview_hand_row(doc_id, 0, *spans[20]).row is None
