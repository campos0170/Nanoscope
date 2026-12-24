"""Detect on a recording digitised more coarsely than its noise, as a person meets it.

Its direction cannot be measured, so the run is refused in a box. The box names two ways on: they
must exist on screen under those names, and either must find the events. Synthetic data only."""
from __future__ import annotations

import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest

from nanoscope.analysis.modules import register_all
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS, N = 50_000.0, 200_000
STARTS = (np.linspace(0.05, 3.9, 40) * FS).astype(int)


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


def _open(window, tmp_path) -> str:
    """Forty blockades of 30 pA; most samples on 1000 pA. The first guess is that they go up."""
    x = 1000.2 + np.random.default_rng(1).normal(0.0, 0.45, N)
    for start in STARTS:
        x[start:start + 100] -= 30.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "coarse.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, channels=(info,))
    doc = TraceDocument(meta=meta, channels=(np.round(x).astype(np.float32),))
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    QtWidgets.QApplication.processEvents()
    return doc_id


def _table(window, doc_id):
    result = window._session.results.get(doc_id, 0, "detect.schmitt")
    return None if result is None else result.payload


@pytest.mark.parametrize("way_on", ["Low-pass", "Override"])
def test_the_box_names_the_way_on_and_it_works(window, qtbot, tmp_path, monkeypatch, way_on):
    boxes = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda box: boxes.append(box.text()) or 0)
    doc_id = _open(window, tmp_path)
    panel, controller = window._analysis_panel, window._analysis_controller
    with qtbot.waitSignal(controller.failed, timeout=60_000):
        panel.trigger_detection()
    QtWidgets.QApplication.processEvents()

    assert _table(window, doc_id) is None
    assert len(boxes) == 1
    assert "The direction of the events cannot be measured on this recording" in boxes[0]
    assert "enable Low-pass on the Preprocess tab" in boxes[0]
    assert "set Override, under Polarity, to events down or events up" in boxes[0]
    form = panel._detection
    labels = {w.text() for w in panel.findChildren(QtWidgets.QLabel)}
    titles = {g.title() for g in panel.findChildren(QtWidgets.QGroupBox)}
    tabs = {bar.tabText(i) for bar in panel.findChildren(QtWidgets.QTabBar)
            for i in range(bar.count())}
    override = form.polarity_override
    choices = [override.itemText(i) for i in range(override.count())]
    assert "Preprocess" in tabs and form.filter_enabled.text() == "enable Low-pass"
    assert "Override" in labels and "Polarity" in titles
    assert any(c.startswith("events down") for c in choices)
    assert any(c.startswith("events up") for c in choices)

    if way_on == "Low-pass":
        form.filter_cutoff_hz.setValue(FS / 5)
        form.filter_enabled.setChecked(True)
    else:
        override.setCurrentIndex(
            next(i for i, c in enumerate(choices) if c.startswith("events down")))
    with qtbot.waitSignal(controller.finished, timeout=60_000):
        panel.trigger_detection()
    events = _table(window, doc_id)
    rows = events.df[events.df["accepted"]]
    assert events.provenance["polarity"] == -1 and len(rows) == len(STARTS)
    assert np.abs(rows["start_idx"].to_numpy() - STARTS).max() <= 5
    assert rows["depth_pA"].median() == pytest.approx(30.0, abs=1.0)
    assert len(boxes) == 1


def test_the_windows_estimated_there_still_come_with_their_checks(window, qtbot, tmp_path):
    """**Estimate window settings** measures on the wrong side there. What stops its windows is
    their checks and the second click they ask for, so neither may be lost to the question."""
    _open(window, tmp_path)
    baseline = window._analysis_panel._baseline
    before = baseline.rough_s.value(), baseline.base_s.value()
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        baseline._on_probe_clicked()
    qtbot.wait(200)

    assert baseline._health is not None and baseline.condemned_checks()
    QTest.mouseClick(baseline.apply_button, QtCore.Qt.MouseButton.LeftButton)
    assert "anyway" in baseline.apply_button.text()
    assert (baseline.rough_s.value(), baseline.base_s.value()) == before


def test_the_baseline_line_asks_for_the_override_only(window, qtbot, tmp_path):
    """The line is drawn from the trace before the Low-pass: enabling that one is no way on there."""
    _open(window, tmp_path)
    form, baseline = window._analysis_panel._detection, window._analysis_panel._baseline
    form.filter_cutoff_hz.setValue(FS / 5)
    form.filter_enabled.setChecked(True)
    drawn, draw = [], window._trace_view.set_baseline_track
    window._trace_view.set_baseline_track = lambda *line: (drawn.append(line[-1]), draw(*line))[1]
    baseline.show_track.setChecked(True)
    qtbot.waitUntil(lambda: "could not be drawn" in baseline.view_status(), timeout=20_000)

    said = baseline.view_status()
    assert "Set Override, under Polarity, to events down or events up" in said
    assert "enable Low-pass" not in said and "ValueError" not in said

    override = form.polarity_override
    override.setCurrentIndex(next(i for i in range(override.count())
                                  if override.itemText(i).startswith("events down")))
    qtbot.waitUntil(lambda: bool(drawn) and drawn[-1] is not None, timeout=20_000)
    assert np.abs(np.asarray(drawn[-1]) - 1000.0).max() <= 1.0            # one digitiser step
    assert not baseline.view_status()
