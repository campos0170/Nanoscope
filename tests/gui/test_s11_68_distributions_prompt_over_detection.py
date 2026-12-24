"""S11-68: a Distributions page opened over a detected recording asks for Update plot.

It used to read "No data yet -- run detection or add measurements, then Refresh." on the canvas
and in Details, beside its own source list with that detection ticked. Synthetic data only.
"""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtWidgets

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.plots_constants import _PLOT_PROMPT

FS = 100_000.0


def _trace(seed=1, n=400_000, n_events=120):
    rng = np.random.default_rng(seed)
    x = np.full(n, 100.0) + rng.normal(0.0, 1.5, n)
    starts = np.linspace(5_000, n - 10_000, n_events).astype(int)
    dwell = np.clip((rng.exponential(0.002, n_events) + 0.0006) * FS, 60, 2500).astype(int)
    for s, d in zip(starts, dwell):
        x[s:s + d] -= 30.0 * (1 + 0.1 * rng.standard_normal())
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow(recovery_enabled=False)
    qtbot.addWidget(w)
    w.show()
    yield w
    w._analysis_controller.abort()


def test_a_new_page_over_a_detection_asks_for_update_plot(window, qtbot, tmp_path):
    arr = _trace()
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pore_a.dat", format_name="synthetic", n_samples=arr.size,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, channels=(info,))
    doc = TraceDocument(meta=meta, channels=(arr,))
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        window._analysis_panel.trigger_detection()
    qtbot.wait(30)

    window._act_plots.trigger()                       # Analysis > Distributions
    qtbot.wait(100)
    page = window._plots_window
    assert page.selected_source_keys(), "the detection is listed and ticked"
    assert "No data yet" not in page.details_text()
    assert page._message_item is not None
    assert page._message_item.toPlainText() == _PLOT_PROMPT

    update = window._analysis_explorer.findChild(QtWidgets.QAbstractButton, "analysisUpdateButton")
    update.click()
    qtbot.wait(200)
    assert page._message_item is None, "Update plot then draws the detection"
