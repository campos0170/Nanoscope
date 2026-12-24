"""S11-42: for a recording that declares no unit, Event waveforms labelled the depth and the
current "pA" on the page, in the exported figure and in the CSV."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis import modules
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0


def _trace() -> np.ndarray:
    rng = np.random.default_rng(1)
    x = np.full(400_000, 100.0) + rng.normal(0.0, 1.5, 400_000)
    starts = np.linspace(5_000, 390_000, 120).astype(int)
    dwell = np.clip((rng.exponential(0.002, 120) + 0.0006) * FS, 60, 2500).astype(int)
    for start, samples in zip(starts, dwell):
        x[start:start + samples] -= 30.0 * (1 + 0.1 * rng.standard_normal())
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.fixture
def window(qapp, qtbot):
    modules.register_all()
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._controller.abort()
    w._batch_controller.abort()
    w._dirty = False


@pytest.mark.parametrize("units, said", [("", "units unknown"), ("nA", "nA"), ("pA", "pA")],
                         ids=["undeclared", "nA", "pA"])
def test_event_waveforms_states_only_the_declared_unit(window, qtbot, tmp_path, units, said):
    arr = _trace()
    info = ChannelInfo(index=0, name="current", raw_units=units, kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pore.dat", format_name="synthetic", n_samples=arr.size,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc_id = window._session.add_document(TraceDocument(meta=meta, channels=(arr,)))
    window._create_default_layers(window._session.document(doc_id))
    window._on_selection(doc_id, 0)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        window._analysis_panel.trigger_detection()
    window._act_event_plots.trigger()
    qtbot.wait(100)
    page = window._event_plot_window
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.waitUntil(lambda: page._density_counts is not None, timeout=30_000)

    assert page._density_main.getAxis("left").labelText == f"Median depth ({said})"
    assert f"Median depth ({said})" in page.details_text()
    target = tmp_path / "density.csv"
    page.export_data(str(target))
    data = pd.read_csv(target, keep_default_na=False)
    assert set(data["source_units"]) == {units}
    assert set(data["y_left_display_unit"]) == {units}

    page.set_view("Ensemble")
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.waitUntil(lambda: page._ensemble is not None, timeout=30_000)
    assert page._ensemble_plot.getAxis("left").labelText == f"Current ({said})"
