"""S11-17: once a run has ended, the status bar no longer says it is running.

``MainWindow._on_analysis_started`` puts "Running …" on the status bar for six seconds, and
nothing took it down when the run ended: after a Detect that took a tenth of a second it stayed
over the finished table, or beside an "Analysis failed" box. The line also named the detector by
its internal id ("detect.schmitt") instead of the word on the buttons.

Synthetic data only, with ``meta.path`` under ``tmp_path``.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 50_000.0
N = 100_000
S, C = "detect.schmitt", "detect.cusum"
_EVENTS = [(10_000, 10_300), (20_000, 20_250), (30_000, 30_400), (60_000, 60_350)]


def _trace() -> np.ndarray:
    x = np.full(N, 100.0) + np.random.default_rng(0).normal(0.0, 1.5, N)
    for start, end in _EVENTS:
        x[start:end] -= 30.0
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()


def _install(w: MainWindow, tmp_path, signal: np.ndarray) -> str:
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pore.dat", format_name="synthetic",
                         n_samples=int(signal.size), sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, channels=(info,))
    doc = TraceDocument(meta=meta, channels=(signal,))
    doc_id = w._session.add_document(doc)
    w._create_default_layers(doc)
    w._on_selection(doc_id, 0)
    return doc_id


def _detector(w: MainWindow, module_id: str) -> None:
    combo = w._analysis_panel.detection_panel.detector_combo
    combo.setCurrentIndex(combo.findData(module_id))


def _status(w: MainWindow) -> str:
    return w.statusBar().currentMessage()


@pytest.mark.parametrize("module_id", [S, C])
def test_a_finished_run_takes_its_running_line_down(window, tmp_path, qtbot, module_id):
    doc_id = _install(window, tmp_path, _trace())
    _detector(window, module_id)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        window._analysis_panel.trigger_detection()
    qtbot.wait(20)
    assert window._session.results.get(doc_id, 0, module_id) is not None, "setup: no table"
    assert "Running" not in _status(window), _status(window)


def test_a_failed_run_takes_its_running_line_down(window, tmp_path, qtbot, blocked_modals):
    _install(window, tmp_path, np.full(N, 100.0, dtype=np.float32))     # no noise to threshold
    with qtbot.waitSignal(window._analysis_controller.failed, timeout=30_000):
        window._analysis_panel.trigger_detection()
    qtbot.wait(20)
    assert blocked_modals, "setup: the failure was not said"
    assert "Running" not in _status(window), _status(window)


def test_the_status_bar_names_the_detector_as_the_buttons_do(window, tmp_path, qtbot):
    _install(window, tmp_path, _trace())
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        window._analysis_panel.trigger_detection()
        assert _status(window) == "Running Schmitt…"
        window._analysis_panel.trigger_detection()      # before the first run can land
        assert _status(window) == (
            "Replaced Schmitt with Schmitt. The previous run's result will not be applied.")


def test_a_sentence_posted_while_the_run_was_going_stays(window, tmp_path, qtbot):
    """Only the "Running …" line is taken down: what was said since stays."""
    _install(window, tmp_path, _trace())
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        window._analysis_panel.trigger_detection()
        window.statusBar().showMessage("A sentence posted since.", 30_000)
    qtbot.wait(20)
    assert _status(window) == "A sentence posted since."
