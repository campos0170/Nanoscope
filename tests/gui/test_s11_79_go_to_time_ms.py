"""Sweep 11, S11-79: View > Go to time... takes the number the axis and the crosshair show.

On a time axis they read MILLISECONDS (the data are stored in seconds), and the box took
seconds: typing 2500 for ``t = 2500 ms`` was cut down to 2 by the box's range and landed on
2000 ms, and the status and out-of-range sentences gave seconds with no unit or called them ms.

SYNTHETIC ONLY: every recording is arrays in a ``TraceDocument`` whose path is in a temporary
folder that holds no file.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  (Qt bootstrap before any Qt import)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtWidgets
from PySide6.QtTest import QTest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta

from ._inspector_hosting import close_window, private_settings, settle  # noqa: F401

FS = 50_000.0
N = 200_000                    # 4 s: the axis runs 0 to 3999.98 ms


@pytest.fixture
def make_window(qtbot, private_settings, tmp_path):  # noqa: F811
    from nanoscope.gui.main_window import MainWindow

    made = []

    def make(**meta):
        win = MainWindow()
        qtbot.addWidget(win)
        made.append(win)
        win.resize(1440, 880)
        win.show()
        settle()
        data = (np.random.default_rng(5).normal(0.0, 8.0, N) - 1000.0).astype(np.float32)
        info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
        doc = TraceDocument(meta=RecordingMeta(
            path=tmp_path / "gototime.dat", format_name="synthetic", n_samples=N,
            channels=(info,), **meta), channels=(data,))
        doc_id = win._session.add_document(doc)
        win._create_default_layers(doc)
        win._on_selection(doc_id, 0)
        settle()
        return win

    yield make
    for win in made:
        close_window(win)


def _timed(make_window, **meta):
    return make_window(sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, **meta)


def _type_into_the_box(win, monkeypatch, text: str) -> dict:
    """Answer Go to time's box as a user does: the same dialog and range, real key events."""
    seen: dict = {}

    def ask(label, value, lo, hi, decimals):
        dialog = QtWidgets.QInputDialog(win)
        dialog.setInputMode(QtWidgets.QInputDialog.DoubleInput)
        dialog.setLabelText(label)
        dialog.setDoubleDecimals(int(decimals))
        dialog.setDoubleRange(float(lo), float(hi))
        dialog.setDoubleValue(float(value))
        dialog.show()
        QtWidgets.QApplication.processEvents()
        spin = dialog.findChild(QtWidgets.QDoubleSpinBox)
        prefilled = spin.text()
        spin.setFocus()
        spin.selectAll()
        QTest.keyClicks(spin, text)
        spin.interpretText()
        got = dialog.doubleValue()
        dialog.close()
        dialog.deleteLater()
        seen.update(label=label, value=value, lo=lo, hi=hi, decimals=decimals,
                    prefilled=prefilled, got=got)
        return got

    monkeypatch.setattr(win, "_ask_trace_time", ask)
    return seen


def test_the_number_the_axis_and_the_crosshair_show_lands_on_that_time(make_window, monkeypatch):
    win = _timed(make_window)
    win._trace_view.zoom_x_to(0.2, 0.6)
    settle(350)
    win._session.set_cursor(2.5)
    settle()
    assert "t = 2500 ms" in win._cursor_label.text()     # the number on screen
    seen = _type_into_the_box(win, monkeypatch, "2500")
    win._session.set_cursor(0.4)
    win.statusBar().clearMessage()

    win._act_go_to_time.trigger()
    settle(350)

    assert (seen["lo"], seen["hi"]) == pytest.approx((0.0, 3999.98))
    assert seen["value"] == pytest.approx(400.0)          # the view's centre, as the axis reads it
    assert seen["got"] == pytest.approx(2500.0)
    assert "t = 2500 ms" in win._cursor_label.text(), win._cursor_label.text()
    view = win._trace_view.anchor_plot().vb.viewRange()[0]
    assert 0.5 * (view[0] + view[1]) == pytest.approx(2.5, abs=1e-4)
    message = win.statusBar().currentMessage()
    assert message == "Centred the trace on 2500 ms — sample 125,000 (event-table index).", message


def test_every_sentence_of_the_seek_gives_milliseconds(make_window):
    win = _timed(make_window)
    win._trace_view.zoom_x_to(0.5, 0.6)
    settle(350)

    assert not win._go_to_time(50.0)
    message = win.statusBar().currentMessage()
    assert message.startswith("50000 ms is outside the trace, which runs 0–3999.98 ms on its "
                              "x axis ("), message

    assert win._go_to_time(0.01)                          # near the start: in view, not centred
    message = win.statusBar().currentMessage()
    assert "Moved the trace to 10 ms" in message and "not centred" in message, message

    win._trace_view.reset_zoom()
    settle(350)
    assert win._go_to_time(0.4)                           # full zoom: only the crosshair moves
    message = win.statusBar().currentMessage()
    assert message.startswith("400 ms is already in view"), message


def test_the_box_and_the_prompt_are_in_ms_on_a_recording_whose_t0_is_not_zero(
        make_window, monkeypatch):
    win = _timed(make_window, t0_s=100.0)
    seen = _type_into_the_box(win, monkeypatch, "100900")
    win._act_go_to_time.trigger()
    settle(350)
    assert (seen["lo"], seen["hi"]) == pytest.approx((100_000.0, 103_999.98))
    assert "add 100000 ms to one" in seen["label"], seen["label"]
    assert "Start time (t_start_s, in ms)" in seen["label"], seen["label"]
    assert seen["got"] == pytest.approx(100_900.0)
    assert win._session.cursor_x == pytest.approx(100.9)
    assert "t = 100900 ms" in win._cursor_label.text(), win._cursor_label.text()


def test_the_table_reads_the_same_number_as_the_box_on_a_zero_t0(make_window, monkeypatch):
    win = _timed(make_window)
    seen = _type_into_the_box(win, monkeypatch, "1000")
    win._act_go_to_time.trigger()
    assert "reads the same number here" in seen["label"] and "add " not in seen["label"]


def test_a_recording_with_no_sample_rate_still_takes_a_sample_number(make_window, monkeypatch):
    win = make_window(sample_rate_hz=None, rate_provenance=Provenance.UNKNOWN)
    seen = _type_into_the_box(win, monkeypatch, "45000")
    win._act_go_to_time.trigger()
    settle(350)
    assert seen["decimals"] == 0 and (seen["lo"], seen["hi"]) == pytest.approx((0, N - 1))
    assert seen["got"] == pytest.approx(45_000)
    assert win._session.cursor_x == pytest.approx(45_000)
    message = win.statusBar().currentMessage()
    assert "45000" in message and " ms" not in message, message
