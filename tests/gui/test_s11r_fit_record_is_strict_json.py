"""A curve fit of a recording with no upward event can be applied, saved and exported.

Such a detection has an infinite polarity ratio, and the fit record carries the provenance of
the data it was fitted to. The exported JSON file held the bare word ``Infinity``, which strict
readers refuse, and Apply to figure refused the record. Synthetic data only.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow(recovery_enabled=False)
    qtbot.addWidget(w)
    w.show()
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def test_the_fit_of_a_downward_recording_is_applied_and_exported(window, qtbot, tmp_path):
    rng = np.random.default_rng(3)
    x = np.full(100_000, 100.0) + rng.normal(0.0, 1.5, 100_000)
    for i, start in enumerate(range(5_000, 95_000, 6_000)):
        x[start:start + 100 + 20 * i] -= 30.0 + i
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "down.dat", format_name="synthetic", n_samples=x.size,
                         sample_rate_hz=FS, channels=(info,),
                         rate_provenance=Provenance.FILE_META)
    doc = TraceDocument(meta=meta, channels=(np.ascontiguousarray(x, dtype=np.float32),))
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        window._analysis_panel.trigger_detection()
    qtbot.wait(30)
    provenance = window._analysis_panel.current_detection().payload.provenance
    assert provenance["polarity_evidence"]["ratio"] == float("inf"), "precondition"

    window._open_plots()
    qtbot.wait(100)
    page = window._plots_window
    page.set_plot_type("Scatter")
    page.set_scatter_columns("dwell_s", "depth_pA")
    qtbot.wait(100)
    page.open_nonlinear_fit()
    dialog = page._nonlinear_controller().dialog
    dialog.model_combo.setCurrentIndex(dialog.model_combo.findData("linear"))
    dialog.start_fit()
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=30_000)
    dialog.apply_result()

    assert page.nonlinear_fit_state() is not None
    assert "Fit applied to figure." in dialog.status.text()

    def refuse(word: str):
        raise ValueError(f"the exported fit holds the bare word {word}")

    out = dialog.export_result(tmp_path / "fit.json")
    record = json.loads(out.read_text(encoding="utf-8"), parse_constant=refuse)
    ratio = record["source"]["provenance"]["polarity_evidence"]["ratio"]
    assert ratio == {"__nanoscope_workspace_value__": "float", "value": "inf"}
    dialog.close()
