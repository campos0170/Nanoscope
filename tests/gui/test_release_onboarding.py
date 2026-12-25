"""The guided first analysis and keyboard navigation never run science."""
from contextlib import ExitStack
from pathlib import Path

import pytest
from PySide6 import QtCore, QtWidgets

from nanoscope.gui.first_analysis_guide import FirstAnalysisGuide, STEPS
from nanoscope.gui.panels import DetectionPanel
from nanoscope.gui.workflow_rail import WorkflowStrip
from nanoscope.gui.workflow_status import Stage


def test_the_guide_asks_nothing_about_how_much_to_show(qtbot):
    """There is one form. The guide used to open with a choice between two of them."""
    guide = FirstAnalysisGuide()
    qtbot.addWidget(guide)
    guide.show()
    guide.refresh_context()
    said = [w.text() for kind in (QtWidgets.QLabel, QtWidgets.QAbstractButton)
            for w in guide.findChildren(kind)]
    assert not [t for t in said if "Essential" in t or "Advanced" in t], said


@pytest.mark.parametrize("key", [QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter, QtCore.Qt.Key_Space])
def test_workflow_stage_is_keyboard_activatable_even_when_locked(qtbot, key):
    strip = WorkflowStrip()
    qtbot.addWidget(strip)
    chip = strip._chips[Stage.DETECT]
    assert chip.focusPolicy() == QtCore.Qt.StrongFocus
    with qtbot.waitSignal(strip.stageActivated) as signal:
        qtbot.keyClick(chip, key)
    assert signal.args == [Stage.DETECT.value]


def test_guide_teaches_all_reference_modes_and_non_install_preview():
    text = STEPS[2].instructions
    for phrase in ("Automatic", "Known open-pore current", "Selected open-pore intervals",
                   "signed current", "recording start", "Preview reference and detection",
                   "without changing stored results", "fresh detection", "not independently verified"):
        assert phrase in text


def test_the_guide_and_the_docs_call_the_reference_button_what_the_app_does(qtbot):
    """Step 3 sends the reader to the open-pore reference, and the user guide and the control
    reference name the button that goes there: "Edit baseline…", on the Signal tab."""
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    panel.set_preprocess_workspace_hosted(True)     # as the main window has it
    label = panel.baseline_reference_button.text()
    assert label == "Edit baseline…", "precondition: this is the button the step means"
    assert f"Press {label.rstrip('…')} on the Signal tab and choose a reference" in STEPS[2].instructions
    docs = Path(__file__).resolve().parents[2] / "docs"
    guide = " ".join((docs / "USER_GUIDE.md").read_text(encoding="utf-8").split())
    assert f"**{label}**" in guide
    assert f'"label": "{label}"' in (docs / "inventory.json").read_text(encoding="utf-8")
    for where in (STEPS[2].instructions, guide, (docs / "inventory.json").read_text(encoding="utf-8")):
        assert "Baseline reference" not in where


def test_about_dialog_copy_is_explicit_and_local(qtbot, monkeypatch):
    from nanoscope.gui.build_info_dialog import BuildInfoDialog
    from types import SimpleNamespace
    copied = []
    monkeypatch.setattr(QtWidgets.QApplication, "clipboard",
                        lambda: SimpleNamespace(setText=copied.append))
    dialog = BuildInfoDialog()
    qtbot.addWidget(dialog)
    assert copied == []
    dialog.copy_button.click()
    assert copied == [dialog.details.toPlainText()]
    assert "No recording/project names" in copied[0]


@pytest.fixture
def window(qtbot):
    from nanoscope.gui.main_window import MainWindow
    widget = MainWindow(recovery_enabled=False)
    qtbot.addWidget(widget)
    yield widget
    widget._analysis_controller.abort()
    widget._teardown()


def scientific_state(window):
    return (window._analysis_panel.detection_params(),
            window._analysis_panel.detection_panel.ml_params(), window._dirty,
            list(window._undo_journal), list(window._redo_journal))


def no_scientific_signals(stack, window, qtbot):
    panel = window._analysis_panel.detection_panel
    for signal in (window._session.resultsChanged, panel.paramsChanged,
                   panel.detectRequested, panel.mlDetectRequested):
        stack.enter_context(qtbot.assertNotEmitted(signal))


def test_main_window_guide_opens_before_a_recording_and_touches_no_science(window, qtbot):
    assert window._current_selection is None
    before = scientific_state(window)
    with ExitStack() as stack:
        no_scientific_signals(stack, window, qtbot)
        window._act_first_analysis_guide.trigger()
        guide = window._first_analysis_guide
        assert guide.isVisible()
        guide.close()
        window._act_first_analysis_guide.trigger()
        assert window._first_analysis_guide is guide
    assert scientific_state(window) == before


def test_main_window_about_action_opens_owned_local_diagnostics_without_science(window, qtbot, monkeypatch):
    from types import SimpleNamespace
    from nanoscope.gui.build_info_dialog import BuildInfoDialog
    copied = []
    monkeypatch.setattr(QtWidgets.QApplication, "clipboard",
                        lambda: SimpleNamespace(setText=copied.append))
    before = scientific_state(window)
    with ExitStack() as stack:
        no_scientific_signals(stack, window, qtbot)
        assert window.findChildren(BuildInfoDialog) == []
        window._act_about.trigger()
        dialogs = window.findChildren(BuildInfoDialog)
        assert len(dialogs) == 1
        dialog = dialogs[0]
        assert dialog.parent() is window and dialog.isVisible()
        assert dialog.details.isReadOnly()
        from nanoscope import __version__
        assert dialog.details.toPlainText().startswith(f"NanoScope {__version__}\n")
        assert copied == []
        dialog.copy_button.click()
        assert copied == [dialog.details.toPlainText()]
        dialog.close()
    assert scientific_state(window) == before
