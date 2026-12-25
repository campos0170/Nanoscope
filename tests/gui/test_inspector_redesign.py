"""Inspector layout changes must not edit analysis inputs or event data."""
from __future__ import annotations

import os
import nanoscope  # noqa: F401
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtCore, QtWidgets

from nanoscope.analysis.detect import detect_events
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.panels import EventTable


def settle():
    for _ in range(6):
        QtWidgets.QApplication.processEvents()


@pytest.fixture
def window(qapp, qtbot):
    org, app = qapp.organizationName(), qapp.applicationName()
    qapp.setOrganizationName('NanoScopeTest')
    qapp.setApplicationName('InspectorRedesign')
    QtCore.QSettings().clear()
    win = MainWindow()
    qtbot.addWidget(win)
    win.resize(1512, 900)
    win.show()
    settle()
    yield win
    win._analysis_controller.abort()
    win._teardown()
    qapp.setOrganizationName(org)
    qapp.setApplicationName(app)


def assert_button_reachable(button):
    assert button.isVisible(), button.text()
    center = button.rect().center()
    assert button.visibleRegion().contains(center), f'{button.text()} is clipped'
    assert button.visibleRegion().boundingRect().height() >= button.height() - 2, button.text()


@pytest.mark.parametrize('width', [320, 460, 560])
def test_navigation_and_primary_actions_stay_visible_while_scrolling(window, width):
    window.resizeDocks([window._inspector], [width], QtCore.Qt.Horizontal)
    panel = window._analysis_panel
    detection = panel.detection_panel
    # 2026-11-11: the Preprocess page's primary action is the door to the workspace (8661d35
    # made the page an overview; "Update comparison" moved into the workspace window), and the
    # overview scrolls in a scroll area of its own, not the page's legacy one (hidden).
    # The other pages pin their action outside the scroller, so it never moves. The door is
    # inside the scrolled overview, and at this window size that has nothing to scroll (range
    # 0), which is the only reason it does not move here; the short-window leg below is the
    # one that scrolls it.
    for show, page, button in (
            (detection.show_preprocess_tab, None, detection.preprocess_open_button),
            (detection.show_detection_tab, detection._detection_page, detection.detect_button),
            (detection.show_ml_tab, detection._ml_page, detection.ml_detect_button),
            (detection.show_measure_tab, detection._measure_page, panel._measure._toggle)):
        show()
        settle()
        scroll = detection.preprocess_overview_scroll if page is None else detection.page_scrolls[page]
        assert scroll.isVisible(), 'the scroll area under test must be the one on screen'
        before = button.mapTo(window, QtCore.QPoint())
        for position in (scroll.verticalScrollBar().maximum(), 0):
            scroll.verticalScrollBar().setValue(position)
            settle()
            assert button.mapTo(window, QtCore.QPoint()) == before
            assert_button_reachable(button)
            assert not detection.mode_tabs.tabBar().visibleRegion().isEmpty()

    # The Preprocess page where it really scrolls: the smallest window the app allows (Results
    # closed; 775x450 is asked for and the window stops at its floor). The door scrolls with
    # the overview here, so scrolling to the end may take it off screen; what holds is that it
    # is whole at the top of the page, that the page's own scroll brings it back, and that the
    # tab bar above the page never leaves.
    window._results_dock.close()
    settle()
    window.resize(775, 450)
    settle()
    detection.show_preprocess_tab()
    settle()
    door, scroll = detection.preprocess_open_button, detection.preprocess_overview_scroll
    bar = scroll.verticalScrollBar()
    assert scroll.isVisible() and bar.maximum() > 0, (
        'the overview must scroll in the smallest window, or this leg proves nothing')
    bar.setValue(0)
    settle()
    assert_button_reachable(door)
    bar.setValue(bar.maximum())
    settle()
    assert not detection.mode_tabs.tabBar().visibleRegion().isEmpty()
    scroll.ensureWidgetVisible(door)
    settle()
    assert_button_reachable(door)


def test_layout_navigation_and_disclosures_do_not_change_scientific_inputs(window, qtbot):
    panel = window._analysis_panel
    detection = panel.detection_panel
    detection.filter_enabled.setChecked(True)
    detection.filter_cutoff_hz.setValue(5000)
    detection.max_dwell_s.setValue(.03)
    detection.merge_gap_ms.setValue(.2)
    before = panel.detection_params()
    ml_before = detection.ml_params()
    with qtbot.assertNotEmitted(detection.paramsChanged):
        for index in range(detection.mode_tabs.count()):
            detection.mode_tabs.setCurrentIndex(index)
            detection.detection_advanced.set_expanded(True)
            detection.detection_advanced.set_expanded(False)
            if hasattr(detection, 'ml_advanced'):
                detection.ml_advanced.set_expanded(True)
                detection.ml_advanced.set_expanded(False)
            panel.baseline_workspace.runtime_details.set_expanded(True)
            panel.baseline_workspace.runtime_details.set_expanded(False)
            settle()
    assert panel.detection_params() == before
    assert detection.ml_params() == ml_before


def test_inactive_detector_does_not_leave_a_gap_in_the_active_form(window):
    detection = window._analysis_panel.detection_panel
    detection.show_detection_tab()
    settle()
    below_thresholds = detection.k_out.mapTo(detection, detection.k_out.rect().bottomLeft()).y()
    dwell_top = detection.min_dwell_s.mapTo(detection, QtCore.QPoint()).y()
    assert dwell_top - below_thresholds < 2 * detection.fontMetrics().height()


def test_the_results_tabs_are_direct_and_live_in_the_results_dock(window):
    # Rewritten for change A: results moved to their own dock, which never collapses, so the
    # tabs are always present and the empty state is the status line's sentence.
    from nanoscope.gui.analysis_panel import _RESULTS_EMPTY_TEXT
    panel = window._analysis_panel
    assert [panel.results_tabs.tabText(i) for i in range(panel.results_tabs.count())] == [
        'Events', 'Summary', 'Fits', 'Detector score']
    assert window._results_dock.isAncestorOf(panel.results_tabs)
    assert not window._inspector.isAncestorOf(panel.results_tabs)
    assert panel.results_tabs.isVisible()
    assert panel._results_summary.text() == _RESULTS_EMPTY_TEXT
    empty_strip = panel._results_status.height()
    panel._sync_results_presence(True, 10)
    settle()
    assert panel._results_status.height() == empty_strip
    for index in range(panel.results_tabs.count()):
        panel.results_tabs.setCurrentIndex(index)
        settle()
        assert panel.detection_panel.mode_tabs.isVisible()


def test_baseline_buttons_fit_without_scrollbar_occlusion(window):
    """2026-11-11: the open-pore reference form and the background comparison are not in the
    Inspector any more (8661d35): "Event reference…" opens the Preprocess workspace on its
    reference route, which hosts both. So the buttons are checked where they live, at the
    smallest size that window allows -- each scrolled into view by its own scroll area where it
    has one, and painted at its full width (a scroll bar over a button would narrow it)."""
    panel = window._analysis_panel
    detection = panel.detection_panel
    detection.show_open_pore_baseline()
    settle()
    workspace = window._signal_conditioning
    assert workspace is not None and workspace.isVisible()
    assert workspace.current_workspace_section() == 'reference'
    workspace.resize(workspace.minimumWidth(), workspace.minimumHeight())
    settle()
    routes = (('reference', (panel.baseline_panel.probe_button, panel.baseline_panel.apply_button,
                             panel.baseline_panel.reset_button)),
              ('comparison', (panel.baseline_workspace.refresh_button,
                              panel.baseline_workspace.export_button,
                              panel.baseline_workspace.expand_button)))
    for route, buttons in routes:
        assert workspace.show_workspace_section(route)
        settle()
        for button in buttons:
            assert button.window() is workspace, button.text()
            scroll = button.parentWidget()
            while scroll is not None and not isinstance(scroll, QtWidgets.QScrollArea):
                scroll = scroll.parentWidget()
            if scroll is not None:
                scroll.ensureWidgetVisible(button)
            settle()
            assert_button_reachable(button)
            assert button.visibleRegion().boundingRect().width() >= button.width() - 2, button.text()
    workspace.hide()


def test_expanded_comparison_is_the_same_live_plot_and_preserves_inputs(window, qtbot):
    panel = window._analysis_panel
    workspace = panel.baseline_workspace
    x = np.linspace(0, 1, 101)
    raw, base = 100 + np.sin(x), np.full_like(x, 100)
    workspace.set_preview(x, raw, base, raw - base)
    before = panel.detection_params()
    original = workspace.preview
    with qtbot.assertNotEmitted(workspace.modeChanged), \
            qtbot.assertNotEmitted(workspace.runtimeEnabledRequested), \
            qtbot.assertNotEmitted(workspace.refreshRequested):
        workspace.expand_comparison()
        settle()
        assert workspace.preview is original
        assert workspace._expanded_dialog.isVisible()
        workspace.set_preview(x, raw + 1, base, raw + 1 - base)
        np.testing.assert_array_equal(workspace.raw_curve.getData()[1], raw + 1)
        workspace.mark_preview_stale('Recording settings changed')
        assert workspace._expanded_status.text() == workspace.preview_status.text()
        workspace._expanded_dialog.close()
        settle()
    assert workspace._expanded_dialog is None
    assert workspace.preview is original
    assert workspace.preview.parentWidget() is workspace._preview_layout.parentWidget()
    assert panel.detection_params() == before


def test_column_preferences_preserve_data_schema_and_restore_by_name(qapp, qtbot):
    settings = QtCore.QSettings()
    settings.remove(EventTable._COLUMN_SETTINGS_KEY)
    raw = 100 + np.random.default_rng(9).normal(0, 1, 10000)
    raw[2000:2250] -= 25
    raw[6000:6250] -= 30
    frame, _ = detect_events(raw.astype(np.float32), 50000, min_dwell_s=.0001)
    before = frame.copy(deep=True)
    table = EventTable()
    qtbot.addWidget(table)
    table.set_events(frame)
    header = table.view.horizontalHeader()
    columns = list(frame.columns)
    order = [columns[header.logicalIndex(i)] for i in range(header.count())]
    # Optional selected-amplitude fields are not in this legacy detector frame.
    # Its actual columns must retain scientific order without inventing fields.
    scientific = [name for name in EventTable._SCIENTIFIC_ORDER if name in columns]
    assert order[:len(scientific)] == scientific
    table.set_column_visible('start_idx', True)
    table.set_column_visible('snr', False)
    header.moveSection(header.visualIndex(columns.index('depth_pA')), 0)
    table.view.sortByColumn(columns.index('depth_pA'), QtCore.Qt.DescendingOrder)
    pd.testing.assert_frame_equal(frame, before, check_exact=True)
    assert list(table.dataframe.columns) == list(before.columns)
    restored = EventTable()
    qtbot.addWidget(restored)
    # Preference keys are column names, independent of source-frame ordering.
    restored.set_events(frame.loc[:, list(reversed(columns))].copy())
    new_columns = list(restored.dataframe.columns)
    assert new_columns[restored.view.horizontalHeader().logicalIndex(0)] == 'depth_pA'
    assert not restored.view.isColumnHidden(new_columns.index('start_idx'))
    assert restored.view.isColumnHidden(new_columns.index('snr'))
    settings.remove(EventTable._COLUMN_SETTINGS_KEY)
