"""Sweep 11, S11-89: sentences named a Measure choice the Manual tab no longer offers.

The Preprocess scope line said the chain is used by Measure ‘Processed signal’, and the tooltip
of "show processed trace on the plot" said a manual measurement of ‘Processed signal’ follows the
orange trace. The Raw signal / Processed signal selector is hidden in the app: a hand-added event
is measured on its table's own signal.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> Qt plugin bootstrap
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis import conditioning_recipes as cr
from nanoscope.analysis.modules import register_all
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
N = 60_000
NAMED = "‘Processed signal’"


@pytest.fixture(autouse=True)
def _registered():
    register_all()


@pytest.fixture
def window(qapp, qtbot, tmp_path):
    w = MainWindow()
    qtbot.addWidget(w)
    w.resize(1440, 880)
    w.show()
    rng = np.random.default_rng(4)
    signal = (np.full(N, -1000.0) + rng.normal(0.0, 8.0, N)).astype(np.float32)
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "apo.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc_id = w._session.add_document(TraceDocument(meta=meta, channels=(signal,)))
    w._create_default_layers(w._session.document(doc_id))
    w._on_selection(doc_id, 0)
    qtbot.wait(20)
    yield w
    w._analysis_controller.abort()


def test_the_scope_sentence_names_only_what_uses_the_chain():
    assert cr.SCOPE_SENTENCE.startswith(
        "Used by Schmitt/CUSUM detection, Export processed trace and the Noise page's "
        "Processed signal — ")
    assert "Measure" not in cr.SCOPE_SENTENCE


def test_no_widget_names_a_measure_choice_that_is_not_on_screen(window, qtbot):
    window._act_signal_conditioning.trigger()
    qtbot.wait(100)
    window._act_measure.trigger()
    qtbot.wait(100)
    selectors = [c for c in window.findChildren(QtWidgets.QComboBox)
                 if [c.itemText(i) for i in range(c.count())]
                 == ["Raw signal", "Processed signal"]]
    assert selectors and not any(c.isVisible() for c in selectors)

    offenders = []
    for top in QtWidgets.QApplication.topLevelWidgets():
        for widget in [top, *top.findChildren(QtWidgets.QWidget)]:
            said = [widget.toolTip()]
            if isinstance(widget, (QtWidgets.QLabel, QtWidgets.QAbstractButton)):
                said.append(widget.text())
            offenders += [s for s in said
                          if NAMED in s and ("Measure " + NAMED in s or "measurement of" in s)]
    assert offenders == []

    tip = window._analysis_panel.detection_panel.filter_preview.toolTip()
    assert "An event added by hand is measured on its table's own signal" in tip
