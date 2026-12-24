"""Sweep 11, S11-82: File > Close recording is greyed while it has no recording to close.

It closes the selected recording. With nothing open, and after the selected one had closed (the
other still listed and drawn, but not selected), the row stayed live and did nothing, saying
nothing. The Recordings panel's own Close button was in the same state.

SYNTHETIC ONLY: every recording is an array in a ``TraceDocument``.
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
N = 20_000


@pytest.fixture
def window(qtbot, private_settings, tmp_path):  # noqa: F811
    from nanoscope.gui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    win.resize(1440, 880)
    win.show()
    settle()
    try:
        yield win
    finally:
        close_window(win)


def _open(win, folder, name: str) -> str:
    data = (np.random.default_rng(len(name)).normal(0.0, 8.0, N) - 1000.0).astype(np.float32)
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=folder / name, format_name="synthetic", n_samples=N,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc_id = win._session.add_document(TraceDocument(meta=meta, channels=(data,)))
    win._create_default_layers(win._session.document(doc_id))
    win._file_dock.focus_document(doc_id)
    settle()
    return doc_id


def _close_row(win):
    file_menu = win._file_menu
    return next(a for a in file_menu.actions() if a.text().replace("&", "") == "Close recording")


def test_nothing_open_greys_the_row_and_the_panel_button(window):
    assert not _close_row(window).isEnabled()
    assert not window._file_dock._btn_close.isEnabled()


def test_after_the_selected_recording_closes_the_row_is_greyed_until_one_is_selected(
        window, tmp_path):
    first = _open(window, tmp_path, "first.dat")
    second = _open(window, tmp_path, "second.dat")
    row, button = _close_row(window), window._file_dock._btn_close
    assert row.isEnabled() and button.isEnabled()

    row.trigger()                                            # closes the selected second
    settle()
    assert not window._session.has_document(second)
    assert window._session.has_document(first)
    assert any(layer.visible and layer.doc_id == first for layer in window._session.layers())
    assert window._current_selection is None                 # drawn, not selected
    assert not row.isEnabled() and not button.isEnabled()

    window._file_dock.focus_document(first)                  # the user clicks the survivor
    settle()
    assert row.isEnabled() and button.isEnabled()

    row.trigger()
    settle()
    assert not window._session.documents()
    assert not row.isEnabled() and not button.isEnabled()


def test_clearing_the_session_for_another_project_greys_the_row(window, tmp_path):
    _open(window, tmp_path, "first.dat")
    _open(window, tmp_path, "second.dat")
    assert _close_row(window).isEnabled()

    window._clear_session()
    settle()

    assert not window._session.documents()
    assert not _close_row(window).isEnabled()
    assert not window._file_dock._btn_close.isEnabled()


def test_the_panel_button_still_closes_the_selected_recording(window, tmp_path):
    doc_id = _open(window, tmp_path, "only.dat")

    window._file_dock._btn_close.click()
    settle()

    assert not window._session.has_document(doc_id)
