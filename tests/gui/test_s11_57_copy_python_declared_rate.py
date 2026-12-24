"""Sweep 11, S11-57: Copy as Python after File info > Sample rate / time unit.

The copied script compared the DECLARED rate with the rate the file reads as, so it always
stopped with SystemExit, while the status line said it rebuilds the processed trace. It now
computes with the declared rate and only checks that the file still reads as it did.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> Qt plugin bootstrap
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from nanoscope.analysis import conditioning_recipes as cr
from nanoscope.analysis.conditioning import conditioned_trace
from nanoscope.analysis.modules import register_all
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.panels import DetectionPanel
from nanoscope.gui.sample_rate_dialog import SampleRateDialog

FS = 50_000.0
N = 100_000


@pytest.fixture(autouse=True)
def _registered():
    register_all()
    QtCore.QSettings().remove("signalConditioning")
    QtCore.QSettings().remove(DetectionPanel._PROTO_SETTINGS_KEY)
    yield
    QtCore.QSettings().remove("signalConditioning")
    QtCore.QSettings().remove(DetectionPanel._PROTO_SETTINGS_KEY)


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _csv(path, *, time_scale: float = 1.0, rate: float = FS, t0: float = 0.0):
    """A noisy 100 pA baseline with a few blockades. ``time_scale`` 1000 writes the time
    column in milliseconds, 1e6 in microseconds (a column the reader refuses as a clock)."""
    rng = np.random.default_rng(5)
    x = 100.0 + rng.normal(0.0, 2.0, N)
    for s in range(8_000, N, 17_000):
        x[s:s + 150] -= 30.0
    t = (t0 + np.arange(N) / rate) * time_scale
    rows = "\n".join(f"{ti:.9f},{xi:.5f}" for ti, xi in zip(t, x))
    path.write_text("time,current\n" + rows + "\n", encoding="utf-8")
    return path


def _open(window, qtbot, path) -> str:
    before = {d.doc_id for d in window._session.documents()}
    window.open_paths([str(path)])
    qtbot.waitUntil(lambda: bool({d.doc_id for d in window._session.documents()} - before)
                    and window._active_open is None, timeout=30_000)
    qtbot.wait(20)
    (did,) = {d.doc_id for d in window._session.documents()} - before
    window._on_selection(did, 0)
    return did


def _declare(window, did, *, rate: str | None = None, unit: str | None = None) -> None:
    dialog = SampleRateDialog(window._session, did, window)
    if unit is not None:
        dialog.mode.setCurrentIndex(dialog.mode.findData("time_unit"))
        dialog.unit.setCurrentIndex(dialog.unit.findData(unit))
    else:
        dialog.mode.setCurrentIndex(dialog.mode.findData("sample_rate"))
        dialog.rate.setText(rate)
    dialog.apply()
    dialog.close()
    dialog.deleteLater()
    QtWidgets.QApplication.processEvents()
    window._on_selection(did, 0)


def _copy(window) -> str:
    panel = window._analysis_panel
    panel.detection_panel.set_params({"filter_cutoff_hz": 5_000.0})
    script = panel.copy_chain_as_python()
    assert script, "Copy as Python put nothing on the clipboard"
    return script


def _run(script: str) -> dict:
    namespace: dict = {}
    exec(compile(script, "<copied script>", "exec"), namespace)   # noqa: S102
    return namespace


def _expected(window, did) -> np.ndarray:
    """What NanoScope computes: the chain on the whole channel at the declared rate."""
    doc = window._session.document(did)
    chain = cr.complete_recipe(window._analysis_panel.detection_panel.params())
    return conditioned_trace(doc.raw(0), doc.meta.sample_rate_hz, chain)


@pytest.mark.parametrize("time_scale,declaration", [
    (1000.0, {"unit": "ms"}),        # time column in milliseconds: reads as 50 Hz
    (1e6, {"unit": "us"}),           # in microseconds: the reader refuses the rate
    (1.0, {"rate": "25000"}),        # the file says 50 kHz, the user declares 25 kHz
], ids=["time unit ms", "time unit us", "sample rate"])
def test_the_copied_script_runs_at_the_declared_rate(window, qtbot, tmp_path, time_scale,
                                                     declaration):
    did = _open(window, qtbot, _csv(tmp_path / "rec.csv", time_scale=time_scale))
    _declare(window, did, **declaration)
    declared = window._session.document(did).meta.sample_rate_hz
    assert declared == pytest.approx(25_000.0 if "rate" in declaration else FS)

    ns = _run(_copy(window))

    assert ns["fs"] == declared
    np.testing.assert_array_equal(ns["processed"], _expected(window, did))


def test_the_declared_script_still_stops_on_a_file_that_reads_differently(window, qtbot,
                                                                          tmp_path):
    did = _open(window, qtbot, _csv(tmp_path / "rec.csv"))
    _declare(window, did, rate="25000")
    script = _copy(window)
    other = _csv(tmp_path / "other.csv", rate=20_000.0)
    path = window._session.document(did).meta.path
    pointed_elsewhere = script.replace(f"PATH = {str(path)!r}", f"PATH = {str(other)!r}")
    assert pointed_elsewhere != script
    with pytest.raises(SystemExit, match="expected the file to read as"):
        _run(pointed_elsewhere)


def test_an_undeclared_script_still_checks_the_rate(window, qtbot, tmp_path):
    did = _open(window, qtbot, _csv(tmp_path / "rec.csv"))
    script = _copy(window)
    assert "if FS is not None and fs != FS:" in script and "FILE_FS" not in script
    np.testing.assert_array_equal(_run(script)["processed"], _expected(window, did))
    other = _csv(tmp_path / "other.csv", rate=20_000.0)
    path = window._session.document(did).meta.path
    with pytest.raises(SystemExit, match="the file says"):
        _run(script.replace(f"PATH = {str(path)!r}", f"PATH = {str(other)!r}"))


def _cut_segment(window, qtbot, monkeypatch, parent_id, i0, i1) -> str:
    window._analysis_panel.measure_panel.set_active(True)
    vals = window._session.x_axis(parent_id).values
    window._trace_view.set_measure_region(float(vals[i0]), float(vals[i1 - 1]))
    qtbot.wait(20)
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText",
                        staticmethod(lambda *a, **k: ("cut", True)))
    window._act_create_segment.trigger()
    qtbot.wait(20)
    seg = window._session.segment_documents()[0]
    window._on_selection(seg.doc_id, 0)
    window._analysis_panel.measure_panel.set_active(False)
    return seg.doc_id


def test_a_segment_of_a_declared_recording(window, qtbot, tmp_path, monkeypatch):
    """The script opens the PARENT file, so it is the parent's own reading it checks."""
    parent_id = _open(window, qtbot, _csv(tmp_path / "rec.csv"))
    _declare(window, parent_id, rate="25000")
    seg_id = _cut_segment(window, qtbot, monkeypatch, parent_id, 20_000, 70_000)

    ns = _run(_copy(window))
    np.testing.assert_array_equal(ns["processed"], _expected(window, seg_id))

    # Parent closed: PATH is set by hand, the declared rate still applies, nothing to check.
    path = window._session.document(parent_id).meta.path
    window._session.close_document(parent_id)
    window._on_selection(seg_id, 0)
    script = _copy(window)
    assert "PATH = None" in script and "FILE_FS" not in script
    ns = _run(script.replace("PATH = None", f"PATH = {str(path)!r}"))
    assert ns["fs"] == pytest.approx(25_000.0)
    np.testing.assert_array_equal(ns["processed"], _expected(window, seg_id))
