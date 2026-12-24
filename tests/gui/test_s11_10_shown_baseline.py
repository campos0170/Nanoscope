"""S11-10: "Show this baseline on the trace" draws the estimate an Auto detection measures on.

On blockades longer than the two narrowest detrend windows the first guess at the direction is
wrong, the mask points away from the events and the estimate is pulled into them. The detector
takes it again in the direction it measures, and the drawn rail does the same.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis.modules import register_all
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 50_000.0
N = 250_000


@pytest.fixture
def window(qapp, qtbot):
    register_all()
    w = MainWindow()
    qtbot.addWidget(w)
    w.resize(1512, 875)
    w.show()
    qtbot.waitExposed(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def test_the_shown_baseline_stays_at_the_open_pore_through_long_events(window, qtbot, tmp_path):
    rng = np.random.default_rng(3)
    x = np.full(N, 1000.0) + rng.normal(0.0, 8.0, N)
    spans = [(int(s), int(s) + 2000) for s in np.linspace(0.05 * N, 0.95 * N, 7).astype(int)]
    for start, stop in spans:                                   # 40 ms blockades of 300 pA
        x[start:stop] -= 300.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pore.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc = TraceDocument(meta=meta, channels=(np.ascontiguousarray(x, dtype=np.float32),))
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    QtWidgets.QApplication.processEvents()
    drawn: dict = {}
    view = window._trace_view
    draw = view.set_baseline_track

    def keep(doc, channel, idx, values):
        drawn["idx"], drawn["values"] = np.asarray(idx), np.asarray(values)
        return draw(doc, channel, idx, values)

    view.set_baseline_track = keep
    window._analysis_panel.baseline_panel.show_track.setChecked(True)
    qtbot.waitUntil(lambda: "values" in drawn, timeout=20_000)

    inside = [value for index, value in zip(drawn["idx"], drawn["values"])
              if any(start <= index < stop for start, stop in spans)]
    assert len(inside) > 100
    assert float(np.min(inside)) > 997.0, "the estimate is pulled into the blockades"
