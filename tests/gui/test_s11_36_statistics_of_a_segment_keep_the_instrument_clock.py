"""S11-36: Export event statistics on a segment gives the parent recording's clock origin.

A segment's time axis is rebased to 0, and the statistics CSV wrote that 0 as ``t0_s``, so
``t_start_s + t0_s`` no longer placed an event in the experiment. Every other export writes
the origin the segment was cut at.
"""
from __future__ import annotations

import os
from pathlib import Path

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtWidgets
from PySide6.QtTest import QTest

from nanoscope.core import clock
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
N = 200_000
T0 = 3.0
SEG = (100_000, 200_000)
EVENTS = [(110_000, 110_300), (130_000, 130_250), (150_000, 150_400), (170_000, 170_200)]


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _open(window, qtbot, path):
    window.open_paths([str(path)])
    qtbot.waitUntil(lambda: window._active_open is None and not window._open_queue,
                    timeout=30_000)
    qtbot.wait(50)
    doc = [d for d in window._session.documents() if Path(d.meta.path) == path][0]
    window._on_selection(doc.doc_id, 0)
    return doc.doc_id


def test_the_statistics_of_a_segment_carry_the_origin_it_was_cut_at(
        window, qtbot, tmp_path, monkeypatch, blocked_modals):
    rng = np.random.default_rng(0)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    for start, stop in EVENTS:
        x[start:stop] -= 30.0
    src = tmp_path / "pore.csv"
    t = T0 + np.arange(N, dtype=np.float64) / FS
    pd.DataFrame({"time": np.round(t, 6), "current": np.round(x, 4)}).to_csv(src, index=False)
    parent = _open(window, qtbot, src)

    window._analysis_panel.measure_panel.set_active(True)
    axis = window._session.x_axis(parent).values
    window._trace_view.set_measure_region(float(axis[SEG[0]]), float(axis[SEG[1] - 1]))
    QTest.qWait(20)
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText",
                        staticmethod(lambda *a, **k: ("cut one", True)))
    window._act_create_segment.trigger()
    QTest.qWait(50)
    segment = window._session.segment_documents()[0]
    window._on_selection(segment.doc_id, 0)
    window._analysis_panel.measure_panel.set_active(False)
    panel = window._analysis_panel
    panel.detection_panel.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        panel.trigger_detection()
    qtbot.wait(30)

    target = tmp_path / "stats.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(target), "CSV (*.csv)")))
    window._act_export_event_statistics.trigger()

    origin = clock.instrument_origin_s(segment.meta)
    assert origin == pytest.approx(T0 + SEG[0] / FS), "setup: the segment's parent-clock origin"
    stats = pd.read_csv(target)
    assert len(stats) == len(EVENTS)
    assert stats["t0_s"].to_numpy() == pytest.approx(origin)
