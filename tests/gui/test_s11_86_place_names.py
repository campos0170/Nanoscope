"""Sweep 11, S11-86: two sentences sent the user to places no screen has.

The Inspector's Detect tab has four pages: Preprocess, Detection, ML, Manual. A model is loaded
on the ML tab (Inspector > Detect > ML), not on "the Detection tab's ML page", and the Preprocess
chain is edited on the Detect tab, not on a "Detection panel".
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> Qt plugin bootstrap
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace

import numpy as np
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis.modules import register_all
from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.analysis_panel import _ML_NOTCH_MAX_LINES
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.psd_panel import PSDWindow

FS = 100_000.0
N = 60_000
ML_TAB = "the Detect tab (Detector ▸ Machine-learning model)"


@pytest.fixture(autouse=True)
def _registered():
    register_all()


def _doc(tmp_path, name="pore_a.dat") -> TraceDocument:
    rng = np.random.default_rng(0)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    for start in (10_000, 30_000, 50_000):
        x[start:start + 300] -= 30.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / name, format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    return TraceDocument(meta=meta, channels=(x.astype(np.float32),))


@pytest.fixture
def window(qapp, qtbot, tmp_path):
    w = MainWindow()
    qtbot.addWidget(w)
    w.resize(1440, 880)
    w.show()
    doc_id = w._session.add_document(_doc(tmp_path))
    w._create_default_layers(w._session.document(doc_id))
    w._on_selection(doc_id, 0)
    qtbot.wait(20)
    yield w, doc_id
    w._analysis_controller.abort()


def test_the_ml_rerun_sentence_names_the_ml_tab(window, qtbot):
    win, doc_id = window
    panel = win._analysis_panel
    panel._detection.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(win._analysis_controller.finished, timeout=60_000):
        panel.trigger_detection()
    qtbot.wait(50)
    schmitt = win._session.results.get(doc_id, 0, "detect.schmitt")
    # An ML table as an older project holds one: no model path recorded with it.
    provenance = dict(schmitt.payload.provenance or {}, detector="ml_keras")
    payload = replace(schmitt.payload, df=schmitt.payload.df.copy(), provenance=provenance)
    win._session.add_result(replace(schmitt, module_id="detect.keras", params={},
                                    payload=payload))
    qtbot.wait(100)

    said = [w.text() for w in win.findChildren(QtWidgets.QLabel)
            if "records no model path" in w.text()]
    said += [w.toolTip() for w in win.findChildren(QtWidgets.QPushButton)
             if "records no model path" in w.toolTip()]

    assert said, "the line for an ML table without a model path was not shown"
    for sentence in said:
        assert f"load a model on {ML_TAB} and press Run." in sentence
        assert "Detection tab" not in sentence


def test_the_ml_notch_list_refusal_names_the_ml_tab(window):
    win, _doc_id = window
    panel = win._analysis_panel
    refused: list[str] = []
    panel.runRefused.connect(refused.append)
    lines = [60.0 * (i + 1) for i in range(_ML_NOTCH_MAX_LINES + 1)]

    assert not panel._launch_ml({"ml_preprocess": {"notch_enabled": True, "notch_freqs": lines}})

    assert refused[-1].endswith("Trim the notch list under More settings on the Detect tab and run again.")
    assert "Detection tab" not in refused[-1]


def test_the_noise_page_names_the_detect_tab(qapp, qtbot, tmp_path):
    session = Session()
    doc_id = session.add_document(_doc(tmp_path))
    page = PSDWindow(session, defer_initial_refresh=True)
    qtbot.addWidget(page)
    page.set_processing_provider(lambda: {"filter_cutoff_hz": 2000.0, "filter_order": 8,
                                          "filter_kind": "bessel"})
    page.set_target(doc_id, 0)

    tip = page._signal_combo.toolTip()
    assert "the trace after the Signal tab's filters as they are set now" in tip
    assert "Detection panel" not in tip

    page.set_signal_basis("processed")
    assert page.inspector_adapter().update() is not False
    details = page.details_text()
    assert "The Signal tab's filters, applied to every curve." in details
    assert "Detection panel" not in details
