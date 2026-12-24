"""S11-04: an event rejected after the level fit is not in Export sub-state levels.

The trace stopped drawing its levels and Export events left it out, while the level file kept its
rows, unmarked, under a sidecar that counted it.
"""
from __future__ import annotations

import json
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui import main_window as MW
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
EVENTS = [(10_000, 10_300), (30_000, 30_250), (50_000, 50_400), (70_000, 70_200)]


def _doc(folder):
    rng = np.random.default_rng(0)
    x = np.full(100_000, 100.0) + rng.normal(0.0, 1.5, 100_000)
    for s, e in EVENTS:
        x[s:e] -= 30.0
        x[(s + e) // 2:e] -= 12.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=folder / "pore.dat", format_name="synthetic", n_samples=x.size,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    return TraceDocument(meta=meta, channels=(np.ascontiguousarray(x, dtype=np.float32),))


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _export(window, monkeypatch, path):
    monkeypatch.setattr(MW, "ask_export_path", lambda *a, **k: path)
    window._export_levels()
    assert path.exists(), window.statusBar().currentMessage()
    sidecar = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    return pd.read_csv(path), sidecar, window.statusBar().currentMessage()


def test_a_rejected_events_levels_are_left_out_and_said(window, qtbot, tmp_path, monkeypatch):
    doc = _doc(tmp_path)
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    panel = window._analysis_panel
    panel._detection.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        panel.trigger_detection()
    qtbot.wait(20)
    window._fit_levels()
    qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=30_000)
    qtbot.wait(20)
    everything = len(window._level_fit.payload)
    rejected = int(panel.current_detection().payload.df["event_id"].iloc[2])

    panel.set_event_accepted(rejected, False)
    rows, sidecar, said = _export(window, monkeypatch, tmp_path / "levels.csv")

    assert rejected not in set(rows["event_id"]), "a rejected event's levels were exported"
    assert set(rows["event_id"]) == {0, 1, 3}
    assert sidecar["n_events"] == 3 and sidecar["n_rows"] == len(rows)
    assert "1 rejected event(s) were left out" in said
    assert len(window._level_fit.payload) == everything, "the fit itself keeps them"

    panel.set_event_accepted(rejected, True)
    rows, sidecar, said = _export(window, monkeypatch, tmp_path / "again.csv")

    assert len(rows) == everything and sidecar["n_events"] == 4
    assert "left out" not in said
