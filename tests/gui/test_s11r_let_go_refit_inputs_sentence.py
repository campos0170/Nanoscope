"""S11-25: why an edited event loses its levels, when the re-fit inputs were let go.

A level fit's re-fit inputs hold a baseline track as long as the recording, so only a few fits keep
them: those last held, and those set aside last by a discard or an undone run. The sentence for an
event that cannot be re-fitted must be true by either route, also with one recording open.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
EVENTS = [(10_000, 10_300), (30_000, 30_250), (50_000, 50_400), (70_000, 70_200)]
WHY = "no longer in memory (it is kept for only a few fits at a time)"


def _doc(folder, channels: int):
    traces = []
    for seed in range(channels):
        x = np.full(100_000, 100.0) + np.random.default_rng(seed).normal(0.0, 1.5, 100_000)
        for s, e in EVENTS:
            x[s:e] -= 30.0
            x[(s + e) // 2:e] -= 12.0          # a second level inside each event
        traces.append(np.ascontiguousarray(x, dtype=np.float32))
    infos = tuple(ChannelInfo(index=i, name=f"current{i}", raw_units="pA", kind=ChannelKind.CURRENT)
                  for i in range(channels))
    meta = RecordingMeta(path=folder / "only.dat", format_name="synthetic", n_samples=100_000,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, channels=infos)
    return TraceDocument(meta=meta, channels=tuple(traces))


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    w._ask_to_discard_table = lambda _question: True
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _open(window, folder, channels=1):
    doc = _doc(folder, channels)
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    return doc_id


def _detect(window, qtbot, dwell=5e-4):
    window._analysis_panel.detection_panel.min_dwell_s.setValue(dwell)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        window._analysis_panel.trigger_detection()
    qtbot.wait(20)


def _fit(window, qtbot):
    window._fit_levels()
    qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=30_000)
    qtbot.wait(20)


def _shorten_first_event(window, qtbot, doc_id):
    """Drag the Inspector's mask of the first event 60 samples in."""
    frame = window._analysis_panel.current_detection().payload.df
    first = int(frame["event_id"].iloc[0])
    window._open_event_inspector()
    inspector = window._event_inspector
    inspector.show_event(first)
    start, end = (int(frame.iloc[0][c]) for c in ("start_idx", "end_idx"))
    x = window._session.x_axis(doc_id).values
    inspector._region.setRegion((float(x[start]), float(x[end - 60])))
    inspector._region.sigRegionChangeFinished.emit(inspector._region)
    qtbot.wait(20)
    return first


def _assert_dropped_and_said(window, first):
    said = window.statusBar().currentMessage()
    assert first not in set(window._level_fit.payload["event_id"]), "setup: the group was dropped"
    assert said.startswith(f"Sub-state levels dropped for event {first}:"), said
    assert WHY in said and "recording" not in said, said
    assert "Re-run Analysis ▸ Fit sub-state levels (CUSUM)…" in said, said


def test_one_recording_discarded_three_times_and_undone_to_the_first_table(window, qtbot,
                                                                           tmp_path):
    doc_id = _open(window, tmp_path)
    first_fit = None
    for dwell in (5e-4, 6e-4, 7e-4):
        _detect(window, qtbot, dwell)
        _fit(window, qtbot)
        first_fit = first_fit or window._level_fit
        window._act_discard_table.trigger()
        qtbot.wait(20)
    for _ in range(12):
        if window._session.results.get(doc_id, 0, "fit.levels") is first_fit:
            break
        window._undo_events()
        qtbot.wait(20)
    assert window._level_fit is first_fit and len(window._session.documents()) == 1

    first = _shorten_first_event(window, qtbot, doc_id)
    _assert_dropped_and_said(window, first)

    # ...and the step the sentence names does what it says: the next edit re-fits the event.
    _fit(window, qtbot)
    _shorten_first_event(window, qtbot, doc_id)
    assert first in set(window._level_fit.payload["event_id"]), window.statusBar().currentMessage()


def test_three_channels_of_one_recording(window, qtbot, tmp_path):
    """The other route: a third fit held lets the first one's inputs go, in one recording."""
    doc_id = _open(window, tmp_path, channels=3)
    for channel in (0, 1, 2):
        window._on_selection(doc_id, channel)
        _detect(window, qtbot)
        _fit(window, qtbot)
    window._on_selection(doc_id, 0)
    qtbot.wait(20)

    first = _shorten_first_event(window, qtbot, doc_id)

    _assert_dropped_and_said(window, first)
