"""S11-69: the banner about a refused Update plot goes when that figure next updates.

It used to stay beside a chip that reads CURRENT. Synthetic data only.
"""
from __future__ import annotations

import numpy as np
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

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


def _detected_recording(window, qtbot, tmp_path):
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


def test_the_banner_goes_when_the_same_figure_updates(window, qtbot, tmp_path):
    _detected_recording(window, qtbot, tmp_path)
    window._act_event_plots.trigger()                 # Analysis > Event waveforms
    qtbot.wait(100)
    explorer = window._analysis_explorer
    page = window._event_plot_window
    update = explorer.toolbar().update_action
    update.trigger()
    qtbot.waitUntil(page.has_data, timeout=60_000)

    window._act_undo.trigger()                        # Edit > Undo takes the detection away
    qtbot.wait(100)
    update.trigger()                                  # refused: the saved result is gone
    qtbot.waitUntil(lambda: explorer.refusal_text() != "", timeout=30_000)
    assert "not available" in explorer.refusal_text()

    window._act_redo.trigger()
    qtbot.wait(200)
    update.trigger()                                  # the same figure, now succeeding
    qtbot.waitUntil(lambda: explorer._status_label.text() == "CURRENT", timeout=60_000)
    assert explorer.refusal_text() == ""


def test_another_figures_success_leaves_the_banner(window, qtbot, tmp_path):
    _detected_recording(window, qtbot, tmp_path)
    window._act_event_plots.trigger()
    qtbot.wait(100)
    explorer = window._analysis_explorer
    owner = window._figure_workspace
    other = owner.current_id()
    explorer._figure_request_failed("not-the-figure-in-front", "Choose a source recording.")
    explorer.clear_figure_refusal(other)
    assert explorer.refusal_text().endswith("Choose a source recording.")
    explorer.clear_figure_refusal("not-the-figure-in-front")
    assert explorer.refusal_text() == ""
