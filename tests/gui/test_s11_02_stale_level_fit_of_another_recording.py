"""S11-02: a sub-state level fit goes with its table, whichever fit the window holds.

The window keeps one fit in hand and the store one per recording. Re-detecting a recording retired
its fit only when that was the one in hand, so the old levels stayed: drawn on the new trace at the
old scale, adopted again on the next selection, and exported as that recording's levels.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace

import numpy as np
import pyqtgraph as pg
import pytest

from nanoscope.core.calibration import ChannelCalibration
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
EVENTS = {"a": [(10_000, 10_300), (30_000, 30_250), (50_000, 50_400), (70_000, 70_200)],
          "b": [(20_000, 20_300), (60_000, 60_250), (90_000, 90_400)]}


def _doc(folder, name, events, seed):
    rng = np.random.default_rng(seed)
    x = np.full(100_000, 100.0) + rng.normal(0.0, 1.5, 100_000)
    for s, e in events:
        x[s:e] -= 30.0
        x[(s + e) // 2:e] -= 12.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=folder / name, format_name="synthetic", n_samples=x.size,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    return TraceDocument(meta=meta, channels=(np.ascontiguousarray(x, dtype=np.float32),))


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _open(window, tmp_path, key, seed):
    doc = _doc(tmp_path, f"{key}.dat", EVENTS[key], seed)
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    return doc_id


def _detect(window, qtbot, doc_id):
    window._on_selection(doc_id, 0)
    panel = window._analysis_panel
    panel._detection.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        panel.trigger_detection()
    qtbot.wait(20)


def _fit(window, qtbot):
    window._fit_levels()
    qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=30_000)
    qtbot.wait(20)


def _step_levels(window):
    """The current values (pA) of the level segments drawn on the main trace."""
    out = []
    for items in window._trace_view._overlays.values():
        for it in items:
            if isinstance(it, pg.PlotDataItem) and it.zValue() == 6:
                out.extend(np.asarray(it.getData()[1])[0::3].tolist())
    return out


def _two_fitted(window, qtbot, tmp_path):
    ids = {"a": _open(window, tmp_path, "a", 0), "b": _open(window, tmp_path, "b", 1)}
    for key in ("b", "a"):          # b first, so a's is the fit in hand
        _detect(window, qtbot, ids[key])
        _fit(window, qtbot)
    assert window._level_fit.doc_id == ids["a"]
    return ids


def _regain(window, doc_id, gain):
    window._session.set_calibration(
        doc_id, 0, ChannelCalibration(gain, 0.0, "pA", Provenance.UNKNOWN), write_sidecar=False)


def test_redetecting_a_recording_retires_its_fit_when_another_is_in_hand(window, qtbot,
                                                                         tmp_path):
    ids = _two_fitted(window, qtbot, tmp_path)
    store = window._session.results

    _regain(window, ids["b"], 2.0)
    _detect(window, qtbot, ids["b"])

    assert store.get(ids["b"], 0, "fit.levels") is None, "b's old fit survived its table"
    assert store.get(ids["a"], 0, "fit.levels") is not None, "a's fit is still good"
    assert _step_levels(window) == [], "old-gain levels are drawn on the new trace"
    assert not window._act_export_levels.isEnabled()

    window._on_selection(ids["a"], 0)
    assert window._level_fit is store.get(ids["a"], 0, "fit.levels")
    assert window._act_export_levels.isEnabled() and _step_levels(window)


def test_a_gain_edit_takes_the_levels_off_the_trace_until_it_is_undone(window, qtbot, tmp_path):
    ids = _two_fitted(window, qtbot, tmp_path)
    window._open_event_inspector()
    drawn = _step_levels(window)
    assert drawn and window._event_inspector._levels is not None

    _regain(window, ids["a"], 2.0)

    assert _step_levels(window) == [], "levels measured at gain 1 drawn on a gain-2 trace"
    assert window._event_inspector._levels is None

    _regain(window, ids["a"], 1.0)

    assert _step_levels(window) == drawn
    assert window._event_inspector._levels is not None


def test_a_stored_fit_of_another_gain_is_not_adopted(window, qtbot, tmp_path):
    """What an older build could write into a project: a fit at gain 1 beside the table that had
    been re-detected at gain 2."""
    doc_id = _open(window, tmp_path, "b", 1)
    _detect(window, qtbot, doc_id)
    _fit(window, qtbot)
    old = window._session.results.get(doc_id, 0, "fit.levels")
    _regain(window, doc_id, 2.0)
    _detect(window, qtbot, doc_id)          # retires it...
    window._session.add_result(replace(old))        # ...and the project brings it back

    assert window._level_fit is None
    assert not window._act_export_levels.isEnabled()
    assert _step_levels(window) == []
