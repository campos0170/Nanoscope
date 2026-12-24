"""Sweep 11, S11-80: the commands gated on "the event table on screen" follow the Table selector
and the Detector list.

Both put another stored table (or none) on screen without writing a result. Nothing re-derived
the gates then, so File > Export, Events and Analysis rows and the Event waveforms button kept
the state of the table shown before: greyed on a table with 12 events, or live with no table
on screen.

SYNTHETIC ONLY: the recording is an array in a ``TraceDocument``.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  (Qt bootstrap before any Qt import)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta

from ._inspector_hosting import close_window, private_settings, settle  # noqa: F401

FS = 50_000.0
N = 200_000
SPANS = [(10_000 + 15_000 * k, 10_300 + 15_000 * k) for k in range(12)]

#: Rows that need a table on screen, whatever its detector.
ON_A_TABLE = ("event_inspector", "export_events", "export_training", "compare_baseline",
              "fit_levels", "subpop", "export_event_statistics", "include_hand_made")
#: The density figure overlays every recording's table, so it is gated on any stored table with
#: events, not on the one on screen. It was greyed by the look at the empty Manual table and
#: stayed greyed on the way back.
ON_ANY_TABLE = ("export_density", "edit_density")


@pytest.fixture
def window(qtbot, private_settings, tmp_path):  # noqa: F811
    from nanoscope.gui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    win.resize(1440, 880)
    win.show()
    settle()
    data = np.random.default_rng(5).normal(0.0, 8.0, N) - 1000.0
    for start, end in SPANS:
        data[start:end] += 300.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "gates.dat", format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc_id = win._session.add_document(
        TraceDocument(meta=meta, channels=(data.astype(np.float32),)))
    win._create_default_layers(win._session.document(doc_id))
    win._file_dock.focus_document(doc_id)
    settle()
    win._analysis_panel._detection.min_dwell_s.setValue(1e-4)
    with qtbot.waitSignal(win._analysis_controller.finished, timeout=60_000):
        win._act_run_detection.trigger()
    settle()
    assert _on_screen(win) == ("detect.schmitt", len(SPANS))
    try:
        yield win
    finally:
        close_window(win)


def _on_screen(win):
    result = win._analysis_panel.current_detection()
    return None if result is None else (result.module_id, len(result.payload.df))


def _enabled(win, names=ON_A_TABLE) -> dict:
    return {name: getattr(win, "_act_" + name).isEnabled() for name in names}


def _choose_table(win, module_id: str) -> None:
    selector = win._analysis_panel._result_selector
    selector.setCurrentIndex(selector.findData(module_id))
    settle(80)


def _choose_detector(win, module_id: str) -> None:
    combo = win._analysis_panel._detection.detector_combo
    combo.setCurrentIndex(combo.findData(module_id))
    settle(250)


def test_a_look_at_the_manual_table_and_back_keeps_every_row_live(window):
    """No menu is opened here: the switch itself has to re-derive the gates."""
    before = _enabled(window, ON_A_TABLE + ON_ANY_TABLE)
    assert all(before.values()), before
    launcher = window._analysis_launcher
    assert launcher.is_enabled("event_plots")

    _choose_table(window, "detect.manual")
    assert _on_screen(window) == ("detect.manual", 0)
    _choose_table(window, "detect.schmitt")

    assert _on_screen(window) == ("detect.schmitt", len(SPANS))
    after = _enabled(window, ON_A_TABLE + ON_ANY_TABLE)
    assert after == before, [k for k, v in after.items() if not v]
    assert launcher.is_enabled("event_plots"), launcher.tooltip("event_plots")


def test_with_no_table_on_screen_the_table_commands_are_greyed(window):
    _choose_detector(window, "detect.cusum")              # CUSUM has not run here
    assert _on_screen(window) is None

    assert not any(_enabled(window).values()), [k for k, v in _enabled(window).items() if v]

    _choose_detector(window, "detect.schmitt")
    assert _on_screen(window) == ("detect.schmitt", len(SPANS))
    assert all(_enabled(window).values()), [k for k, v in _enabled(window).items() if not v]


def test_a_table_switch_leaves_a_parked_level_fit_alone(window):
    """The switch re-derives gates only: it must not drop or adopt the CUSUM level fit."""
    _choose_table(window, "detect.manual")      # creates the empty Manual table: a result change
    _choose_table(window, "detect.schmitt")
    fit, frame = object(), object()
    window._level_fit, window._level_fit_frame = fit, frame

    _choose_table(window, "detect.manual")      # from here on nothing is written, only switched
    _choose_table(window, "detect.schmitt")

    assert window._level_fit is fit and window._level_fit_frame is frame
    window._level_fit = window._level_fit_frame = None
