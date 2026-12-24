"""Sweep 11, S11-58: Copy as Python for a segment.

A segment's own time axis starts at 0, and its first sample really sits seconds later on the
instrument clock. The copied script called that 0-based axis the instrument clock. It now says
it is the segment's own axis and names where the first sample is on the instrument clock.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> Qt plugin bootstrap
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis.modules import register_all
from nanoscope.core import clock
from nanoscope.gui.main_window import MainWindow

FS = 50_000.0
N = 60_000
T0 = 7.5
SEG = (20_000, 60_000)


@pytest.fixture(autouse=True)
def _registered():
    register_all()


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _open(window, qtbot, tmp_path) -> str:
    rng = np.random.default_rng(0)
    x = 100.0 + rng.normal(0.0, 1.5, N)
    t = T0 + np.arange(N, dtype=np.float64) / FS
    path = tmp_path / "pore.csv"
    rows = "\n".join(f"{ti:.6f},{xi:.4f}" for ti, xi in zip(t, x))
    path.write_text("time,current\n" + rows + "\n", encoding="utf-8")
    window.open_paths([str(path)])
    qtbot.waitUntil(lambda: window._active_open is None and not window._open_queue,
                    timeout=30_000)
    qtbot.wait(20)
    doc_id = window._session.documents()[0].doc_id
    window._on_selection(doc_id, 0)
    return doc_id


def _cut_segment(window, qtbot, monkeypatch, parent_id):
    window._analysis_panel.measure_panel.set_active(True)
    vals = window._session.x_axis(parent_id).values
    window._trace_view.set_measure_region(float(vals[SEG[0]]), float(vals[SEG[1] - 1]))
    qtbot.wait(20)
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText",
                        staticmethod(lambda *a, **k: ("cut", True)))
    window._act_create_segment.trigger()
    qtbot.wait(20)
    seg = window._session.segment_documents()[0]
    window._on_selection(seg.doc_id, 0)
    window._analysis_panel.measure_panel.set_active(False)
    return seg


def _script_and_t(window):
    script = window._analysis_panel.copy_chain_as_python()
    assert script, "Copy as Python put nothing on the clipboard"
    namespace: dict = {}
    exec(compile(script, "<copied script>", "exec"), namespace)   # noqa: S102
    return script, np.asarray(namespace["t"])


def _line(script: str, start: str) -> str:
    (line,) = [ln for ln in script.splitlines() if ln.startswith(start)]
    return line


def test_a_segments_axis_is_not_called_the_instrument_clock(window, qtbot, tmp_path,
                                                            monkeypatch):
    parent_id = _open(window, qtbot, tmp_path)
    seg = _cut_segment(window, qtbot, monkeypatch, parent_id)
    origin = clock.instrument_origin_s(seg.meta)
    assert origin == pytest.approx(T0 + SEG[0] / FS)

    script, t = _script_and_t(window)

    assert t[0] == 0.0, "t is the segment's own axis, as the trace draws it"
    assert _line(script, "T0_S") == (
        "T0_S = 0.0  # this segment's own axis starts at 0; its first sample is at "
        "7.9 s on the instrument clock")
    assert _line(script, "t = ").endswith("# seconds on the segment's own axis (the trace's x axis)")
    assert "instrument clock (the trace's x axis)" not in script
    assert "instrument-clock time of the first loaded sample" not in script


def test_a_segment_shifted_for_alignment_says_so(window, qtbot, tmp_path, monkeypatch):
    parent_id = _open(window, qtbot, tmp_path)
    seg = _cut_segment(window, qtbot, monkeypatch, parent_id)
    window._session.set_layer_time_offset(f"{seg.doc_id}#0", 0.25)

    script, t = _script_and_t(window)

    assert t[0] == pytest.approx(0.25)
    assert _line(script, "T0_S").startswith(
        "T0_S = 0.25  # this segment's own axis, drawn shifted for alignment; ")
    assert "7.9 s on the instrument clock" in _line(script, "T0_S")


def test_a_whole_recording_keeps_the_instrument_clock_wording(window, qtbot, tmp_path):
    _open(window, qtbot, tmp_path)

    script, t = _script_and_t(window)

    assert t[0] == pytest.approx(T0)
    assert _line(script, "T0_S").endswith("# instrument-clock time of the first loaded sample")
    assert _line(script, "t = ").endswith("# seconds, instrument clock (the trace's x axis)")
