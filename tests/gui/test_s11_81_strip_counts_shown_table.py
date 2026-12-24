"""Sweep 11, S11-81: the workflow strip's Detect and Curate chips count the table on screen.

With more than one detection table on a channel they counted the first stored one (Schmitt
before CUSUM): with a CUSUM table on screen the strip still gave the Schmitt counts, while its
Curate chip opened the Event inspector on the CUSUM rows.

SYNTHETIC ONLY: the recording is an array in a ``TraceDocument``.
"""
from __future__ import annotations

import os
import re

import nanoscope  # noqa: F401  (Qt bootstrap before any Qt import)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.analysis.events import EventSet
from nanoscope.core.analysis import AnalysisResult
from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.workflow_status import Stage, compute_status

from ._inspector_hosting import close_window, private_settings, settle  # noqa: F401

FS = 50_000.0
N = 200_000
SPANS = [(10_000 + 15_000 * k, 10_300 + 15_000 * k) for k in range(12)]


def _document(path, n=N) -> TraceDocument:
    data = np.random.default_rng(5).normal(0.0, 8.0, n) - 1000.0
    for start, end in SPANS:
        if end <= n:
            data[start:end] += 300.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=path / "strip.dat", format_name="synthetic", n_samples=n,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    return TraceDocument(meta=meta, channels=(data.astype(np.float32),))


@pytest.fixture
def window(qtbot, private_settings, tmp_path):  # noqa: F811
    from nanoscope.gui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    win.resize(1440, 880)
    win.show()
    settle()
    doc_id = win._session.add_document(_document(tmp_path))
    win._create_default_layers(win._session.document(doc_id))
    win._file_dock.focus_document(doc_id)
    settle()
    win._analysis_panel._detection.min_dwell_s.setValue(1e-4)
    try:
        yield win
    finally:
        close_window(win)


def _run(qtbot, win) -> None:
    with qtbot.waitSignal(win._analysis_controller.finished, timeout=60_000):
        win._act_run_detection.trigger()
    settle(100)


def _counts(win, stage=Stage.DETECT) -> tuple[int, int]:
    text = win._workflow_strip.tooltip(stage)
    if stage is Stage.DETECT:
        found = re.search(r"(\d+) candidate row\(s\), (\d+) accepted", text)
        assert found, text
        return int(found[1]), int(found[2])
    found = re.search(r"(\d+) accepted candidate\(s\).*recorded for (\d+) of (\d+) rows", text)
    assert found, text
    return int(found[3]), int(found[1])


def _on_screen(win) -> tuple[int, int]:
    df = win._analysis_panel.current_detection().payload.df
    return len(df), int(df["accepted"].sum())


def test_the_chips_follow_a_run_a_table_switch_and_a_detector_switch(qtbot, window):
    panel = window._analysis_panel
    _run(qtbot, window)                                              # Schmitt
    for event_id in [int(i) for i in panel.event_ids()][:5]:
        panel.set_event_accepted(event_id, False)
    settle(100)
    schmitt = _on_screen(window)
    assert _counts(window) == schmitt

    combo = panel._detection.detector_combo
    combo.setCurrentIndex(combo.findData("detect.cusum"))
    settle(250)
    _run(qtbot, window)                                              # CUSUM, now on screen
    cusum = _on_screen(window)
    assert panel.current_detection().module_id == "detect.cusum" and cusum != schmitt
    assert _counts(window) == cusum
    assert _counts(window, Stage.CURATE) == cusum

    selector = panel._result_selector
    selector.setCurrentIndex(selector.findData("detect.schmitt"))    # Table selector
    settle(100)
    assert _counts(window) == schmitt
    assert _counts(window, Stage.CURATE) == schmitt

    combo.setCurrentIndex(combo.findData("detect.cusum"))            # Detector list
    settle(250)
    assert _counts(window) == cusum


def _result(module_id, doc_id, rows: int, channel: int = 0) -> AnalysisResult:
    from nanoscope.analysis.events import empty_df

    frame = empty_df()
    for row in range(rows):
        frame.loc[row, "accepted"] = True
    return AnalysisResult(module_id=module_id, module_version="1.0", doc_id=doc_id,
                          channel=channel, params={}, calibration_fingerprint=(1.0, 0.0),
                          payload=EventSet(frame, {}))


def test_compute_status_counts_the_shown_table_when_it_is_this_channels(tmp_path):
    session = Session()
    doc_id = session.add_document(_document(tmp_path, n=20_000))
    schmitt = _result("detect.schmitt", doc_id, 4)
    cusum = _result("detect.cusum", doc_id, 7)
    empty_manual = _result("detect.manual", doc_id, 0)
    elsewhere = _result("detect.cusum", "another recording", 7)
    session.add_result(schmitt)
    session.add_result(cusum)
    session.add_result(empty_manual)

    def total(shown) -> str:
        reason = compute_status(session, doc_id, 0, shown=shown).stage(Stage.DETECT).reason
        return re.search(r"(\d+) candidate row\(s\)", reason)[1]

    assert total(None) == "4"                  # as before: the first stored table
    assert total(cusum) == "7"                 # the table on screen
    assert total(schmitt) == "4"
    assert total(empty_manual) == "0"          # an empty Manual table on screen is what is counted
    assert total(elsewhere) == "4"             # nor is another recording's table
    assert total(_result("detect.cusum", doc_id, 7, channel=1)) == "4"
