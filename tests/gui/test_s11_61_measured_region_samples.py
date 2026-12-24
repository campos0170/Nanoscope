"""S11-61: 'Noise spectrum of the measured region' analysed a stretch shifted from the region.

The region went to the Noise page as seconds through Start and End, which hold 0.1 ms: at 50 kHz
that is five samples, so a 103-sample region was analysed as a different 100 samples while the
status line said 103. The page now takes the region's own samples while both fields read it, also
after Update, in the exported CSV, and after a project is saved and reopened. Synthetic data.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd

from nanoscope.core.project import DocumentRef, ProjectState
from nanoscope.gui.main_window import MainWindow

from . import p1_hosting as H
from .test_plot_window_routes import _main_window, _noisy_csv

FS = 50_000.0
REGION = (100_003, 100_106)                 # 103 samples, 2.00006 to 2.00212 s
READS = (2.0001, 2.0021)                    # what Start and End can show of it, in s


def _curve(window):
    return window._psd_window.curves()[0]


def _samples(curve):
    return (curve.i0, curve.i0 + curve.n_samples)


def _update(window):
    before = _curve(window)
    H.press_update(window._analysis_explorer)
    assert _curve(window) is not before, "Update computed nothing"


def test_the_measured_samples_are_analysed_until_a_field_is_edited(
        qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(MainWindow, "_offer_startup_recovery", lambda self: None)
    recording = tmp_path / "noise.csv"
    _noisy_csv(recording, n=150_000)                            # 3 s at 50 kHz
    source = _main_window(qtbot)
    with qtbot.waitSignal(source.projectRestored, timeout=20_000):
        source._begin_restore(ProjectState(documents=[DocumentRef(str(recording))]))
    source._analysis_panel.measure_panel.set_active(True)
    source._trace_view.set_measure_region(REGION[0] / FS, REGION[1] / FS)
    assert source._trace_view.measure_bounds() == REGION
    source._sync_create_segment_action()
    source._act_psd_selection.trigger()

    page = source._psd_window
    assert _samples(_curve(source)) == REGION
    assert (page._start_spin.value(), page._end_spin.value()) == READS
    assert page._seg_label.text() == "103 samples · 2.06 ms"
    assert "103 samples" in source.statusBar().currentMessage()
    _update(source)
    assert _samples(_curve(source)) == REGION

    out = tmp_path / "noise-export.csv"
    page.export_data(str(out))
    data = pd.read_csv(out)
    assert set(data["segment_start_sample"]) == {REGION[0]}
    assert set(data["requested_start_s"].round(8)) == {REGION[0] / FS}
    assert set(data["requested_end_s"].round(8)) == {REGION[1] / FS}

    project = tmp_path / "region.nanoscope"
    assert source._write_project(str(project))
    source._dirty = False
    reopened = _main_window(qtbot)
    with qtbot.waitSignal(reopened.projectRestored, timeout=20_000):
        reopened._open_project(str(project))
    reopened._open_psd()
    again = reopened._psd_window
    assert _samples(_curve(reopened)) == REGION, "the saved spectrum"
    _update(reopened)
    assert _samples(_curve(reopened)) == REGION, "Update after a reopen"

    # An edit makes the fields the request again: what is typed is what is analysed.
    again._start_spin.setValue(1.0)
    _update(reopened)
    assert _samples(_curve(reopened)) == (50_000, round(again._end_spin.value() * FS))
    reopened._dirty = False
    source._dirty = False
