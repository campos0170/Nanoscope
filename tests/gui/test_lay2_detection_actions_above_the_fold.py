"""Actions stay reachable in the current Inspector, independently of page scroll.

The former whole-column scroll was replaced by page-owned scroll areas and pinned
commands. Test the same visible/clickable guarantees in that current hierarchy,
including the real Preprocess workspace door and the smallest supported window.
"""
import pytest
from PySide6 import QtCore, QtWidgets
from .inspector_layout_rig import build, settle, show_page, rectangle, assert_whole, reveal, close_window

_SCREENS = [(1512, 900), (1440, 900), (1280, 800)]
_CHECKS = ('suggest_button', 'sweep_button', 'null_button', 'recovery_button')
_LONG_REASON = ('Detection runs on CURRENT channels; this is a voltage channel '
                '(your Calibration-panel override; the file says current).')
_SHORT_REASON = 'Sample rate unknown — dwell time is undefined without a time base.'


@pytest.fixture(autouse=True)
def isolated_settings(qapp):
    org, app = qapp.organizationName(), qapp.applicationName()
    qapp.setOrganizationName('NanoScopeTest'); qapp.setApplicationName('CurrentInspectorFold')
    QtCore.QSettings().clear()
    yield
    QtCore.QSettings().clear()
    qapp.setOrganizationName(org); qapp.setApplicationName(app)


@pytest.fixture
def make_window(qtbot):
    windows = []
    def make(size=(1512, 900), width=None):
        window = build(qtbot, size, width)
        windows.append(window)
        return window
    yield make
    for window in windows:
        close_window(window)


@pytest.mark.parametrize('size', _SCREENS, ids=lambda s: f'{s[0]}x{s[1]}')
@pytest.mark.parametrize('ml', [False, True], ids=['threshold', 'ml'])
def test_the_run_button_is_on_screen_whatever_is_open_and_wherever_the_page_is_scrolled(
        make_window, size, ml):
    window = make_window(size)
    area = show_page(window, 'ML' if ml else 'Detect')
    detection = window._analysis_panel.detection_panel
    button = detection.run_button()
    assert button is (detection.ml_detect_button if ml else detection.detect_button)
    assert area.verticalScrollBar().value() == 0
    assert_whole(button, detection._detection_page)
    before = rectangle(button, window)
    for fold in (detection.ml_advanced, detection.detection_advanced, detection.detection_checks):
        fold.set_expanded(True)
    settle(window)
    assert rectangle(button, window) == before, 'opening a fold moves the settings, not the button'
    area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())
    settle(window)
    assert rectangle(button, window) == before
    assert_whole(button, detection._detection_page)
    # A full painted rectangle can still be under another widget; hit-test too.
    hit = window.childAt(button.mapTo(window, button.rect().center()))
    assert hit is button or button.isAncestorOf(hit)


@pytest.mark.parametrize('size', _SCREENS)
def test_the_run_button_is_the_last_thing_on_the_page_and_takes_no_room_from_the_settings(
        make_window, size):
    window = make_window(size)
    area = show_page(window, 'Detect')
    detection = window._analysis_panel.detection_panel
    detection.detection_advanced.set_expanded(True)
    settle(window)
    assert area.viewport().height() > 80
    actions = detection.page_actions[detection._detection_page]
    assert not area.isAncestorOf(detection.detect_button)
    assert actions.isAncestorOf(detection.detect_button)
    assert rectangle(actions, detection._detection_page).top() > rectangle(area, detection._detection_page).bottom()
    for name in ('detector_list',):
        assert_whole(getattr(detection, name), detection._detection_page)
    for name in ('noise_policy', 'noise_window_s', 'k_in', 'k_out', 'min_dwell_s',
                 'polarity_override', 'max_dwell_s', 'merge_gap_ms'):
        reveal(window, getattr(detection, name))
    assert_whole(detection.detect_button)


@pytest.mark.parametrize('size', _SCREENS)
def test_the_main_settings_need_no_scrolling_and_the_checks_unfold_whole(make_window, size):
    window = make_window(size)
    area = show_page(window, 'Detect')
    detection = window._analysis_panel.detection_panel
    assert area.verticalScrollBar().maximum() == 0, 'the page as it opens fits the dock'
    for name in ('k_in', 'k_out', 'min_dwell_s', 'polarity_override'):
        assert_whole(getattr(detection, name), detection._detection_page)
    assert not any(getattr(detection, name).isVisible() for name in _CHECKS)
    detection.detection_checks.toggle.click()
    settle(window)
    for name in _CHECKS:
        reveal(window, getattr(detection, name))


@pytest.mark.parametrize('size', _SCREENS)
def test_response_design_has_a_visible_door_and_opens_the_actual_plot(make_window, size):
    window = make_window(size)
    show_page(window, 'Signal')
    detection = window._analysis_panel.detection_panel
    button = detection.preprocess_open_button
    assert button.text() == 'Open Preprocess workspace…'
    assert_whole(button, detection._preprocess_page)
    before = detection.params()
    button.click()
    settle(window)
    workspace = window._signal_conditioning
    assert workspace is not None and workspace.isVisible()
    workspace.preview_tabs.setCurrentIndex(2)
    assert workspace.preview_tabs.tabText(2) == 'Response'
    settle(workspace)
    assert_whole(detection.response_plot)
    assert detection.response_plot.window() is workspace
    assert detection.params() == before


def test_noise_controls_and_policy_text_do_not_floor_the_inspector(make_window):
    window = make_window(width=460)
    area = show_page(window, 'Detect')
    detection = window._analysis_panel.detection_panel
    detection.detection_advanced.set_expanded(True)
    settle(window)
    assert detection.noise_policy.minimumSizeHint().width() <= 260
    assert area.horizontalScrollBar().maximum() == 0
    for policy in ('auto', 'local', 'global'):
        detection.noise_policy.setCurrentIndex(detection.noise_policy.findData(policy))
        reveal(window, detection.noise_policy)
        assert_whole(detection.detect_button)


def test_the_reason_detection_is_off_does_not_move_the_signal_page(make_window):
    """It is said on the Detect page only, so nothing on Signal can move for it."""
    window = make_window()
    show_page(window, 'Signal')
    detection = window._analysis_panel.detection_panel
    widgets = [*detection.stage_checks.values(), detection.preprocess_open_button]
    widgets = [w for w in widgets if w.isVisible()]
    assert len(widgets) >= 4
    geometries = []
    for runnable, reason in ((False, _LONG_REASON), (True, ''), (False, _SHORT_REASON)):
        detection.set_runnable(runnable, reason)
        settle(window)
        assert not detection._gate_label.isVisible()
        geometries.append([rectangle(w, window) for w in widgets])
        for w in widgets:
            assert_whole(w, detection._preprocess_page)
    assert geometries[0] == geometries[1] == geometries[2]


def test_the_reason_detection_is_off_moves_nothing_on_the_detect_page(make_window):
    window = make_window()
    show_page(window, 'Detect')
    detection = window._analysis_panel.detection_panel
    names = ('detect_button', 'detector_list', 'k_in', 'polarity_override')
    positions = []
    for runnable, reason in ((False, _LONG_REASON), (True, ''), (False, _SHORT_REASON)):
        detection.set_runnable(runnable, reason)
        settle(window)
        assert detection._gate_label.isVisible() is not runnable
        assert detection.run_summary.isVisible() is runnable, 'one line or the other, never both'
        positions.append([rectangle(getattr(detection, n), window) for n in names])
    assert positions[0] == positions[1] == positions[2]


def test_gate_keeps_the_exact_reason_and_run_state(make_window):
    window = make_window()
    show_page(window, 'Detect')
    detection = window._analysis_panel.detection_panel
    detection.set_runnable(False, _LONG_REASON)
    settle(window)
    assert not detection._gate_label.isHidden()
    assert detection._gate_label.text() == _LONG_REASON
    assert not detection.detect_button.isEnabled()
    assert_whole(detection.detect_button)
    detection.set_runnable(True, '')
    settle(window)
    assert detection._gate_label.isHidden() and detection.detect_button.isEnabled()
    assert_whole(detection.detect_button)
