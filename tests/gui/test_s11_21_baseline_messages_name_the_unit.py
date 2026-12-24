"""S11-21: after Re-measure depths and Compare baselines the status line (and the comparison
window's sentence) gave the median depths in pA whatever the channel's unit was."""
from __future__ import annotations

import re

import numpy as np
import pytest

from nanoscope.analysis import modules
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.panels import EstimatorCompareDialog

FS = 50_000.0
N = 250_000


def _signal(scale: float) -> np.ndarray:
    rng = np.random.default_rng(7)
    x = np.full(N, 1000.0, dtype=np.float64) + rng.normal(0.0, 8.0, N)
    for i in range(28):
        start = 4_000 + i * 8_000
        x[start:start + 30 + int(rng.exponential(120))] -= 150.0 + 12.0 * (i % 9)
    return (x * scale).astype(np.float32)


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


@pytest.mark.parametrize("units, scale, unit_text", [
    ("pA", 1.0, " pA"), ("nA", 1e-3, " nA"), ("", 1.0, "")], ids=["pA", "nA", "undeclared"])
def test_compare_and_remeasure_name_the_channel_unit(window, qtbot, tmp_path, monkeypatch,
                                                     units, scale, unit_text):
    path = tmp_path / "recording.dat"
    path.write_bytes(b"synthetic " * 64)
    info = ChannelInfo(index=0, name="current", raw_units=units, kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=N, sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, t0_s=0.0, channels=(info,))
    doc_id = window._session.add_document(TraceDocument(meta=meta, channels=(_signal(scale),)))
    window._create_default_layers(window._session.document(doc_id))
    window._on_selection(doc_id, 0)
    panel = window._analysis_panel
    said = []
    panel.baselineJobStatus.connect(lambda *args: said.append(args))
    shown = []
    monkeypatch.setattr(EstimatorCompareDialog, "exec",
                        lambda self: shown.append(self.summary_label.text()) or 0)
    for start in (panel.trigger_detection, panel.compare_baseline_estimators,
                  panel.remeasure_active_detection):
        with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
            start()
        qtbot.wait(120)

    messages = {state: text for state, text in said if state in ("compared", "remeasured")}
    assert set(messages) == {"compared", "remeasured"}, said
    for text in messages.values():
        found = re.search(r"median depth \S+ → [\d.e+-]+([^(]*) \(", text)
        assert found and found.group(1) == unit_text, text
    sentence = shown[0]
    found = re.search(r"Median depth \S+ -> [\d.e+-]+([^(]*) \(", sentence)
    assert found and found.group(1) == unit_text, sentence
    assert f"moves more than 10{unit_text}." in sentence
