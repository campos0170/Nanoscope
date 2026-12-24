"""S11-33: the gallery's page buttons name only the keys that turn the page.

The previous and next buttons said "(PgUp, or ←)" and "(PgDn, or →)". The arrows move between
the tiles of the page and stop at its edge; only PgUp and PgDn turn it, as the guide's key table
says. The behaviour is checked beside the words.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import (mirrors the other GUI tests). --------------------
import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtCore
from PySide6.QtTest import QTest

from nanoscope.analysis.detect import detect_events
from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.event_gallery import EventGalleryWindow

Qt = QtCore.Qt

FS = 100_000.0
N_EVENTS = 30


@pytest.fixture
def gal(qapp, qtbot, tmp_path):
    """A standalone gallery over two pages: 30 events at 24 per page."""
    n = 20_000 * (N_EVENTS + 1)
    rng = np.random.default_rng(1)
    x = np.full(n, 100.0) + rng.normal(0.0, 1.5, n)
    for k in range(N_EVENTS):
        s = 10_000 + 20_000 * k
        x[s:s + 200 + 40 * ((k * 5) % N_EVENTS)] -= 30.0
    arr = np.ascontiguousarray(x, dtype=np.float32)
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pages.dat", format_name="synthetic",
                         n_samples=arr.size, sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, channels=(info,))
    session = Session()
    doc_id = session.add_document(TraceDocument(meta=meta, channels=(arr,)))
    df, _prov = detect_events(arr, FS, min_dwell_s=5e-4)
    assert len(df) == N_EVENTS
    g = EventGalleryWindow(session)
    qtbot.addWidget(g)
    g.set_events(doc_id, 0, df)
    g.resize(1200, 860)
    g.show()
    g.page_size_box.setCurrentIndex(g.page_size_box.findText("24"))
    qtbot.wait(40)
    assert g._model.page_count() == 2 and g.tile_count() == 24
    return g


def _key(qtbot, gal, key):
    gal.activateWindow()
    gal.view.setFocus(Qt.OtherFocusReason)
    qtbot.wait(5)
    QTest.keyClick(gal.view, key)
    qtbot.wait(30)


def _click_tile(qtbot, gal, slot):
    QTest.mouseClick(gal.view.viewport(), Qt.LeftButton, Qt.NoModifier,
                     gal.view.visualRect(gal._model.index(slot, 0)).center())
    qtbot.wait(20)


def test_the_page_buttons_name_pgup_and_pgdn_and_no_arrow(gal):
    assert gal.prev_btn.toolTip() == "Previous page (PgUp)"
    assert gal.next_btn.toolTip() == "Next page (PgDn)"


def test_the_arrows_stop_at_the_page_edge_and_pgup_pgdn_turn_it(gal, qtbot):
    _click_tile(qtbot, gal, gal.tile_count() - 1)
    _key(qtbot, gal, Qt.Key_Right)
    assert gal._model.page() == 0
    _key(qtbot, gal, Qt.Key_PageDown)
    assert gal._model.page() == 1
    _click_tile(qtbot, gal, 0)
    _key(qtbot, gal, Qt.Key_Left)
    assert gal._model.page() == 1
    _key(qtbot, gal, Qt.Key_PageUp)
    assert gal._model.page() == 0
