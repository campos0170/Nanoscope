"""Guided first analysis, steps 6 and 7, name the controls the figure pages show.

Step 6 said "Use Data → Analysis → Appearance → Export" and step 7 said "Save to Figure Library",
but the pages the steps open show the inspector tabs "Data & analysis" and "Format", "Update plot"
and an "Export ▾" button whose row is "Snapshot to Figures…". The test reads the names off the live
pages of all three figure tools step 6 names and checks that the two steps use them.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401,E402  -> runs bootstrap.py, fixes the plugin path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6 import QtWidgets  # noqa: E402

from nanoscope.analysis.detect import detect_events  # noqa: E402
from nanoscope.analysis.events import EventSet  # noqa: E402
from nanoscope.core.analysis import AnalysisResult  # noqa: E402
from nanoscope.core.document import TraceDocument  # noqa: E402
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta  # noqa: E402
from nanoscope.gui.first_analysis_guide import STEPS  # noqa: E402
from nanoscope.gui.main_window import MainWindow  # noqa: E402

FS = 100_000.0
N = 200_000
OPEN_PORE = -1000.0


def _window_with_events(tmp_path, qtbot, qapp):
    """A window showing a synthetic recording with a detection, as a reader of step 6 has one."""
    rng = np.random.default_rng(3)
    signal = OPEN_PORE + rng.normal(0.0, 8.0, N)
    for i in range(10):
        start = 5_000 + i * 10_000
        signal[start:start + 300 + 90 * i] += 150.0 + 35.0 * i
    signal = signal.astype(np.float32)
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.resize(1440, 880)
    window.show()
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "apo.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, channels=(info,))
    doc_id = window._session.add_document(TraceDocument(meta=meta, channels=(signal,)))
    window._create_default_layers(window._session.document(doc_id))
    window._on_selection(doc_id, 0)
    events, provenance = detect_events(signal, FS, baseline=OPEN_PORE, min_dwell_s=1e-4,
                                       recording="apo.dat", pore_id="pore-1")
    window._session.add_result(AnalysisResult(
        module_id="detect.schmitt", module_version="1.0", doc_id=doc_id, channel=0, params={},
        calibration_fingerprint=window._session.calibration(doc_id, 0).fingerprint(),
        payload=EventSet(events, provenance)))
    qapp.processEvents()
    return window


def _names_on_the_page(explorer):
    """The tab and button texts a user can read in the Explorer, ampersand escapes undone."""
    words = []
    for bar in explorer.findChildren(QtWidgets.QTabBar):
        if bar.isVisibleTo(explorer):
            words.extend(bar.tabText(i) for i in range(bar.count()))
    for button in explorer.findChildren(QtWidgets.QAbstractButton):
        if button.isVisibleTo(explorer):
            words.append(button.text())
    return [word.replace("&&", "&") for word in words if word]


def _export_rows(explorer):
    button = explorer.findChild(QtWidgets.QToolButton, "analysisExportButton")
    menu = button.menu()
    menu.aboutToShow.emit()
    return [action.text() for action in menu.actions() if not action.isSeparator()]


def test_steps_six_and_seven_name_the_controls_on_the_figure_pages(qapp, qtbot, tmp_path):
    step_six, step_seven = STEPS[5].instructions, STEPS[6].instructions
    for name in ("Data & analysis", "Update plot", "Format", "Export ▾"):
        assert name in step_six, (name, step_six)
    assert "Export ▾ ▸ Snapshot to Figures…" in step_seven, step_seven
    for old in ("Appearance", "Save to Figure Library"):
        assert old not in step_six + step_seven, old

    window = _window_with_events(tmp_path, qtbot, qapp)
    for tool in (window._act_plots, window._act_distribution_summaries, window._act_comparison_figures):
        tool.trigger()
        explorer = window._analysis_explorer
        qtbot.waitUntil(explorer.isVisible, timeout=30_000)
        qtbot.waitUntil(lambda: any(word.startswith("Update plot") for word in _names_on_the_page(explorer)),
                        timeout=30_000)
        words = _names_on_the_page(explorer)
        for name in ("Data & analysis", "Format", "Export ▾"):
            assert name in words, (tool.text(), name, words)
        assert "Snapshot to Figures…" in _export_rows(explorer), (tool.text(), _export_rows(explorer))
    explorer.close()
