"""Sweep 11 repair of S11-80/81: the workflow strip with no table on screen.

With the Detector box on a detector that has no table on the channel, the Results panel showed
none and the Event inspector menu row was greyed, but the strip went on counting another
detector's table: Detect ticked, a live Curate chip and a live Guided first analysis button that
opened an empty inspector. Detect is now not done and Curate is locked, with one sentence naming
the way on. An empty Manual table on screen counts as the table on screen, with no events.

SYNTHETIC ONLY: the recordings are arrays written by the test.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  (Qt bootstrap before any Qt import)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.workflow_status import Stage

from ._inspector_hosting import close_window, private_settings, settle  # noqa: F401

FS = 50_000.0
SPANS = [(10_000 + 15_000 * k, 10_300 + 15_000 * k) for k in range(12)]
NO_CUSUM = ("No CUSUM table on this channel yet: press Detect, or choose the Schmitt table "
            "in the Table selector.")


def _signal() -> np.ndarray:
    data = np.random.default_rng(5).normal(0.0, 8.0, 200_000) - 1000.0
    for start, end in SPANS:
        data[start:end] += 300.0
    return data


@pytest.fixture
def window(qtbot, private_settings):  # noqa: F811
    win = MainWindow()
    qtbot.addWidget(win)
    win.resize(1440, 880)
    win.show()
    settle()
    try:
        yield win
    finally:
        close_window(win)


def _add(window, folder, name="strip.dat", channels=1) -> str:
    infos = tuple(ChannelInfo(index=i, name=f"current{i}", raw_units="pA",
                              kind=ChannelKind.CURRENT) for i in range(channels))
    meta = RecordingMeta(path=folder / name, format_name="synthetic", n_samples=200_000,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=infos)
    doc_id = window._session.add_document(TraceDocument(
        meta=meta, channels=tuple(_signal().astype(np.float32) for _ in range(channels))))
    window._create_default_layers(window._session.document(doc_id))
    window._file_dock.focus_document(doc_id)
    settle()
    return doc_id


def _detect(window, qtbot) -> None:
    window._analysis_panel._detection.min_dwell_s.setValue(1e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        window._act_run_detection.trigger()
    settle(100)


def _detector_box(window, module_id: str) -> None:
    combo = window._analysis_panel._detection.detector_combo
    combo.setCurrentIndex(combo.findData(module_id))
    settle(250)


def _table_selector(window, module_id: str) -> None:
    selector = window._analysis_panel._result_selector
    selector.setCurrentIndex(selector.findData(module_id))
    settle(100)


def _stage(window, stage):
    return window._workflow_status.stage(stage)


def _assert_alike(window, live: bool) -> None:
    """The Curate chip, the Guided first analysis button and the menu row give one answer."""
    guide, _why = window._first_analysis_availability("event_inspector")
    assert (_stage(window, Stage.CURATE).available, guide,
            window._act_event_inspector.isEnabled()) == (live, live, live)


def test_a_detector_with_no_table_leaves_detect_open_and_curate_locked(window, qtbot, tmp_path):
    _add(window, tmp_path)
    _detect(window, qtbot)
    _assert_alike(window, True)

    _detector_box(window, "detect.cusum")                       # CUSUM has not run here
    assert window._analysis_panel.current_detection() is None

    detect, curate = _stage(window, Stage.DETECT), _stage(window, Stage.CURATE)
    assert not detect.done and detect.available and detect.reason == NO_CUSUM, detect.reason
    assert curate.reason == NO_CUSUM, curate.reason
    _assert_alike(window, False)
    window._on_stage_activated(Stage.CURATE.value)
    assert window.statusBar().currentMessage() == NO_CUSUM
    assert window._event_inspector is None

    _table_selector(window, "detect.schmitt")                    # the way the sentence names
    assert _stage(window, Stage.DETECT).done
    _assert_alike(window, True)


def test_with_no_table_at_all_the_second_half_is_left_out(window, tmp_path):
    _add(window, tmp_path)
    _detector_box(window, "detect.cusum")

    assert _stage(window, Stage.CURATE).reason == (
        "No CUSUM table on this channel yet. Detect candidates first, then review them in "
        "the Event inspector.")
    assert "Table selector" not in _stage(window, Stage.DETECT).reason
    _assert_alike(window, False)


def test_a_table_on_the_other_channel_is_not_denied(window, qtbot, tmp_path):
    doc_id = _add(window, tmp_path, channels=2)
    _detector_box(window, "detect.cusum")
    _detect(window, qtbot)                                       # CUSUM, on channel 0
    assert window._file_dock.focus_channel(doc_id, 1)
    settle(100)

    assert _stage(window, Stage.CURATE).reason == (
        "No CUSUM table on this channel yet. Detect candidates first, then review them in "
        "the Event inspector.")
    _detector_box(window, "detect.schmitt")
    _detect(window, qtbot)                                       # Schmitt, on channel 1
    _detector_box(window, "detect.cusum")

    assert window._session.results.get(doc_id, 0, "detect.cusum") is not None, "setup"
    for stage in (Stage.DETECT, Stage.CURATE):
        assert _stage(window, stage).reason == NO_CUSUM, _stage(window, stage).reason
    _assert_alike(window, False)


def test_an_empty_manual_table_on_screen_is_counted_as_it_is(window, qtbot, tmp_path):
    _add(window, tmp_path)
    _detect(window, qtbot)

    _table_selector(window, "detect.manual")

    assert "0 candidate row(s)" in _stage(window, Stage.DETECT).reason
    curate = _stage(window, Stage.CURATE)
    assert not curate.available and curate.reason == (
        "The Manual table has no events yet: bracket an event on the trace and press Ctrl+M, "
        "or choose the Schmitt table in the Table selector."), curate.reason
    assert window._first_analysis_availability("event_inspector") == (False, curate.reason)


def test_another_recording_selected_is_counted_from_its_own_tables(window, qtbot, tmp_path):
    first = _add(window, tmp_path, "a.dat")
    _detect(window, qtbot)
    _add(window, tmp_path, "b.dat")
    _detector_box(window, "detect.cusum")
    _assert_alike(window, False)

    window._file_dock.focus_document(first)
    settle(100)

    assert "12 candidate row(s)" in _stage(window, Stage.DETECT).reason
    _assert_alike(window, True)


def test_a_reopened_project_with_no_table_on_screen_says_so_on_the_strip(window, qtbot,
                                                                         tmp_path):
    source = tmp_path / "strip.csv"
    pd.DataFrame({"time": np.round(np.arange(200_000) / FS, 6),
                  "current": np.round(_signal(), 4)}).to_csv(source, index=False)

    def loaded():
        return window._active_open is None and not window._open_queue and not window._restoring

    window.open_paths([str(source)])
    qtbot.waitUntil(loaded, timeout=60_000)
    window._file_dock.focus_document(window._session.documents()[0].doc_id)
    settle(100)
    _detect(window, qtbot)
    _detector_box(window, "detect.cusum")
    assert _stage(window, Stage.CURATE).reason == NO_CUSUM
    project = tmp_path / "strip.nanoscope"
    assert window._write_project(str(project)) is not False
    window._session.close_document(window._session.documents()[0].doc_id)
    settle(100)
    window._dirty = False

    window._open_project(str(project))
    qtbot.waitUntil(loaded, timeout=60_000)
    settle(300)

    assert window._analysis_panel.current_detection() is None, "setup: saved with no table shown"
    assert _stage(window, Stage.DETECT).reason == NO_CUSUM, _stage(window, Stage.DETECT).reason
    _assert_alike(window, False)
