"""S11-70: Export > Bundle... proposes the figure's name, not its internal id. Synthetic data only."""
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


def test_the_bundle_dialog_proposes_the_figures_name(window, qtbot, tmp_path, monkeypatch):
    import nanoscope.gui.export_paths as export_paths
    asked = []

    def record_instead_of_asking(parent, *, title="", suggestion="", **_kw):
        asked.append(suggestion)
        return None                                   # the user presses Cancel

    monkeypatch.setattr(export_paths, "ask_export_path", record_instead_of_asking)
    _detected_recording(window, qtbot, tmp_path)
    window._act_event_plots.trigger()
    qtbot.wait(100)
    explorer = window._analysis_explorer
    explorer.toolbar().update_action.trigger()
    qtbot.waitUntil(window._event_plot_window.has_data, timeout=60_000)
    owner = window._figure_workspace
    key = owner.current_id()

    window._export_analysis_bundle(key)
    assert asked == [owner.get(key).spec.name + "_figure.zip"]

    # A name with characters a file name cannot hold is spelled as a saved figure's export is.
    owner.rename(key, "Zn 18 h \u00b7 100 mV / run: 2")
    window._export_analysis_bundle(key)
    assert asked[-1] == "Zn 18 h - 100 mV - run_ 2_figure.zip"
