"""The Response tab's log-frequency axis: no two tick labels touch, at any width.

The Magnitude view of the Preprocess workspace's Response tab is the panel's own ``response_plot``,
and it was a bare ``pg.PlotWidget()``: pyqtgraph's stock log axis, which labels every minor tick it
has room for by its own per-level crowding rule. Over a narrow range of frequency on a plot wider
than about 450 px that printed ``0.02 0.03 0.04 ...`` with the labels running into each other
(and, over a wider range, two notations on one axis, ``0.01 0.1 1 10¹``, in an axis scaled to kHz).
The Phase and Group delay views next to it, the Noise spectrum, Distributions and the other plot
windows draw their log axes with the shared ``ReadableLogAxis``, which drops any label whose
rectangle touches one it keeps. The Magnitude view now does too.

Measured as the app measures it: the rectangles pyqtgraph hands the axis to paint, through the
axis's own ``generateDrawSpecs``. The widths in the first test are the plot's, in a plain host
window; the second pair is the real workspace, opened from the Preprocess page, at the width it
opens at and at the narrowest the splitter allows, where this axis never touched (measured before
the change: 0 touching pairs at 760 px and at the squeezed preview). Synthetic data; offscreen.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from nanoscope.gui.axes import ReadableLogAxis
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.panels import DetectionPanel

from .inspector_layout_rig import build, close_window, settle, show_page


def label_rects(axis) -> list[tuple[QtCore.QRectF, str]]:
    """Every tick label the axis would paint right now, as (rectangle, text)."""
    picture = QtGui.QPixmap(max(int(axis.width()), 10), max(int(axis.height()), 10))
    painter = QtGui.QPainter(picture)
    try:
        specs = axis.generateDrawSpecs(painter)
    finally:
        painter.end()
    if specs is None:
        return []
    return [(QtCore.QRectF(rect), str(text)) for rect, _flags, text in specs[2] if str(text).strip()]


def touching(rects, gap: float = 0.0) -> list[tuple[str, str]]:
    """The pairs of labels whose rectangles meet, once each is widened by ``gap`` px a side."""
    return [(a[1], b[1]) for i, a in enumerate(rects) for b in rects[i + 1:]
            if a[0].adjusted(-gap, 0.0, gap, 0.0).intersects(b[0])]


def _pump(times: int = 8) -> None:
    for _ in range(times):
        QtWidgets.QApplication.processEvents()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(MainWindow, "_offer_startup_recovery", lambda self: None)


def test_the_magnitude_axis_is_the_shared_readable_log_axis(qapp, qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    axis = panel.response_plot.getAxis("bottom")
    assert isinstance(axis, ReadableLogAxis)
    assert axis.logMode is True and axis.autoSIPrefix is False
    assert axis.labelText == "frequency" and axis.labelUnits == "Hz"


@pytest.mark.parametrize("width,lo,hi", [
    (600, 1.0, 3.5),        # 10 Hz .. 3.2 kHz on a 545 px axis
    (500, 1.6, 3.94),
    (900, 0.3, 3.0),
    (1200, 0.85, 3.5),
    (700, 1.3, 4.4),
])
def test_no_two_tick_labels_touch_on_a_wide_plot_over_a_narrow_range(qapp, qtbot, width, lo, hi):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    panel.set_recording(250000.0)
    plot = panel.response_plot
    host = QtWidgets.QWidget()
    qtbot.addWidget(host)
    layout = QtWidgets.QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(plot)
    plot.setMaximumHeight(16_777_215)
    host.resize(width, 320)
    host.show()
    qtbot.waitExposed(host)
    _pump()
    plot.getViewBox().setXRange(lo, hi, padding=0)
    _pump()
    rects = label_rects(plot.getAxis("bottom"))
    assert len(rects) >= 5, [text for _r, text in rects]     # the axis draws labels: not vacuous
    assert touching(rects, gap=3.0) == [], [text for _r, text in rects]


def _open_response_tab(qtbot, *, fs: float = 10_000.0):
    window = build(qtbot, (1512, 900))
    detection = window._analysis_panel.detection_panel
    detection.set_recording(fs)
    show_page(window, "Preprocess")
    detection.preprocess_open_button.click()
    settle(window)
    workspace = window._signal_conditioning
    workspace.preview_tabs.setCurrentIndex(2)
    assert workspace.preview_tabs.tabText(2) == "Response"
    settle(workspace)
    return window, workspace, detection.response_plot


def test_the_response_tab_axis_does_not_touch_at_the_default_and_the_narrowest_width(qapp, qtbot):
    window, workspace, plot = _open_response_tab(qtbot)
    try:
        assert plot.window() is workspace and workspace.width() == workspace.DEFAULT_WIDTH
        axis = plot.getAxis("bottom")
        default = label_rects(axis)
        assert len(default) >= 4 and touching(default) == [], [t for _r, t in default]
        wide = plot.width()
        total = sum(workspace.splitter.sizes())
        workspace.splitter.setSizes([total - 1, 1])        # the preview as narrow as it will go
        settle(workspace)
        assert plot.width() < wide
        narrow = label_rects(axis)
        assert len(narrow) >= 3 and touching(narrow) == [], [t for _r, t in narrow]
    finally:
        close_window(window)


def test_the_response_tab_axis_does_not_touch_in_a_wide_workspace(qapp, qtbot):
    """A user who drags the workspace wide: 1500 px, the preview 1100 px across."""
    window, workspace, plot = _open_response_tab(qtbot, fs=250_000.0)
    try:
        detection = window._analysis_panel.detection_panel
        for stage in ("lowpass", "highpass"):
            detection.set_stage_enabled(stage, True)
        workspace.resize(1500, workspace.height())
        total = workspace.splitter.width()
        workspace.splitter.setSizes([300, total - 300])
        settle(workspace)
        _pump(20)
        assert plot.width() > 1000
        rects = label_rects(plot.getAxis("bottom"))
        assert len(rects) >= 4 and touching(rects) == [], [t for _r, t in rects]
    finally:
        close_window(window)
