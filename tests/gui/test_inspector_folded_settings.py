"""What the Detect and Signal pages fold away stays set, stays said and stays one click away.

There used to be an Essential / Advanced selector that hid parts of the form. Now each page
folds what is rarely changed under one title, says the folded values in a line, and remembers
what the user opened.
"""
from contextlib import ExitStack

import pytest
from PySide6 import QtCore, QtWidgets

from nanoscope.gui import inspector_widgets, panels


@pytest.fixture
def panel(qtbot, monkeypatch, tmp_path):
    settings = QtCore.QSettings(str(tmp_path / "controls.ini"), QtCore.QSettings.IniFormat)
    monkeypatch.setattr(panels, "QSettings", lambda: settings)
    monkeypatch.setattr(inspector_widgets.QtCore, "QSettings", lambda: settings)
    widget = panels.DetectionPanel()
    qtbot.addWidget(widget)
    widget.set_preprocess_workspace_hosted(True)
    widget.resize(420, 650)
    widget.show()
    return widget


def test_a_fold_opens_next_time_as_it_was_left(panel, qtbot):
    assert not panel.detection_advanced.toggle.isChecked()
    panel.detection_advanced.set_expanded(True)             # the app's own doing: not a choice
    second = panels.DetectionPanel()
    qtbot.addWidget(second)
    assert not second.detection_advanced.toggle.isChecked()
    panel.detection_checks.toggle.click()
    third = panels.DetectionPanel()
    qtbot.addWidget(third)
    assert third.detection_checks.toggle.isChecked()
    assert not third.detection_advanced.toggle.isChecked()


def test_folding_and_picking_change_no_setting_and_run_nothing(panel, qtbot):
    panel.set_recording(50_000)
    panel.set_params({"filter_cutoff_hz": 5_000., "hp_enabled": True,
                      "notch_enabled": True, "savgol_enabled": True,
                      "normalize_enabled": True, "merge_gap_s": .002, "max_dwell_s": .07})
    before, ml_before = panel.params(), panel.ml_params()
    chosen = panel._ml_preset_chosen
    enabled = {name: widget.isEnabled() for name, widget in vars(panel).items()
               if isinstance(widget, (QtWidgets.QAbstractSpinBox, QtWidgets.QCheckBox,
                                      QtWidgets.QComboBox))}
    with ExitStack() as stack:
        for signal in (panel.paramsChanged, panel.detectRequested, panel.mlDetectRequested,
                       panel.mlModelChanged, panel.previewFilterToggled,
                       panel.sweepRequested, panel.nullControlRequested, panel.recoveryRequested):
            stack.enter_context(qtbot.assertNotEmitted(signal))
        for on in (True, False, True):
            for fold in (panel.detection_advanced, panel.detection_checks, panel.ml_advanced,
                         panel.more_filters):
                fold.set_expanded(on)
            panel.show_ml_tab()
            panel.pick_detector(panel.detector_choice())
            panel.show_preprocess_tab()
            panel.show_detection_tab()
    assert panel.params() == before and panel.ml_params() == ml_before
    assert panel._ml_preset_chosen == chosen
    assert {name: getattr(panel, name).isEnabled() for name in enabled} == enabled


def test_the_line_under_more_settings_says_what_is_folded(panel):
    panel.show_detection_tab()
    line = panel.detection_advanced_summary
    assert line.text() == "Noise automatic · no max dwell · no merging"
    panel.set_params({"merge_gap_s": .002, "max_dwell_s": .07})
    assert line.text() == "Noise automatic · max dwell 70 ms · merge gap 2 ms"
    assert panel.params()["max_dwell_s"] == pytest.approx(.07)      # shown in ms, kept in s
    assert line.isVisible() and not panel.max_dwell_s.isVisible()
    panel.detection_advanced.toggle.click()
    assert panel.max_dwell_s.isVisible() and panel.merge_gap_ms.isVisible()
    assert line.isHidden(), "the settings themselves are in view"
    panel.detection_advanced.toggle.click()
    panel.pick_detector("detect.cusum")
    panel.cusum_rejoin.setChecked(True)
    assert "rejoin on" in line.text().lower() and "noise" not in line.text().lower()


def test_the_run_button_says_what_it_runs_on(panel):
    said = panel.run_summary
    assert said.text() == "No filters · whole recording"
    panel.set_params({"filter_cutoff_hz": 5_000.})
    assert said.text() == "Filters: Low-pass · whole recording"
    panel.set_params({"normalize_enabled": True, "hp_enabled": True})
    first = said.text().splitlines()[0]
    assert first.startswith("⚠") and "not in pA" in first and "High-pass is on" in first
    panel.show_ml_tab()
    assert "model" in panel.ml_run_summary.text() and "visible view" in panel.ml_run_summary.text()
    panel.ml_range.setCurrentIndex(1)
    assert "whole recording" in panel.ml_run_summary.text()


def test_a_folded_filter_that_is_on_is_said_on_the_fold(panel):
    panel.show_signal_chain()
    fold = panel.more_filters.toggle
    assert fold.text() == "More filters"
    panel.set_stage_enabled("savgol", True)
    panel.set_stage_enabled("lowpass", True)                # always in view: not counted
    assert fold.text() == "More filters (1 on)"
    assert panel.stage_checks["savgol"].isChecked() and panel.stage_checks["lowpass"].isChecked()


def test_a_tick_on_the_signal_page_is_the_filters_own_switch(panel, qtbot):
    panel.show_signal_chain()
    with qtbot.waitSignal(panel.paramsChanged):
        panel.stage_checks["notch"].click()
    assert panel.params()["notch_enabled"] is True
    panel.notch_enabled.setChecked(False)
    assert not panel.stage_checks["notch"].isChecked()
    assert panel.stage_value_buttons["notch"].text().startswith("off")
    with qtbot.waitSignal(panel.openSignalConditioningRequested) as opened:
        panel.stage_value_buttons["notch"].click()
    assert opened.args == ["notch"]


@pytest.mark.parametrize("width", [300, 360, 420])
def test_the_run_button_stays_in_view_at_any_width_whatever_is_open(panel, qtbot, width):
    panel.resize(width, 600)
    panel.show_detection_tab()
    panel.detection_advanced.set_expanded(True)
    panel.detection_checks.set_expanded(True)
    qtbot.wait(30)
    for button in (panel.detect_button, panel.detector_list):
        assert button.visibleRegion().contains(button.rect().center())
    panel.show_ml_tab()
    qtbot.wait(30)
    assert panel.ml_detect_button.visibleRegion().contains(panel.ml_detect_button.rect().center())


def test_the_list_and_the_threshold_detector_go_together(panel):
    panel.show_detection_tab()
    choices = [panel.detector_list.itemData(i) for i in range(panel.detector_list.count())]
    assert choices == ["detect.schmitt", "detect.cusum", panel.ML_CHOICE]
    panel.pick_detector("detect.cusum")
    assert panel.params()["detector"] == "detect.cusum" and panel.cusum_h.isVisible()
    panel.pick_detector(panel.ML_CHOICE)
    assert panel.ml_selected() and panel.run_button() is panel.ml_detect_button
    assert panel.params()["detector"] == "detect.cusum", "the form underneath is left as it was"
    panel.set_detector("detect.schmitt")                    # a table's settings come back
    assert panel.ml_selected(), "the ML form in view is not taken away"
    panel.pick_detector("detect.schmitt")
    assert not panel.ml_selected() and panel.run_button() is panel.detect_button
    panel.set_detector("detect.cusum")
    assert panel.detector_list.currentData() == "detect.cusum"


def test_moving_about_does_not_touch_project_history_or_results(qtbot):
    from nanoscope.gui.main_window import MainWindow
    window = MainWindow()
    qtbot.addWidget(window)
    detection = window._analysis_panel.detection_panel
    params = window._analysis_panel.detection_params()
    undo, redo = list(window._undo_journal), list(window._redo_journal)
    try:
        with qtbot.assertNotEmitted(window._session.resultsChanged):
            with qtbot.assertNotEmitted(detection.paramsChanged):
                detection.baseline_reference_button.click()
                detection.pick_detector(detection.ML_CHOICE)
                detection.pick_detector("detect.schmitt")
        assert window._analysis_panel.detection_params() == params
        assert list(window._undo_journal) == undo and list(window._redo_journal) == redo
    finally:
        window._analysis_controller.abort()
        window._teardown()
