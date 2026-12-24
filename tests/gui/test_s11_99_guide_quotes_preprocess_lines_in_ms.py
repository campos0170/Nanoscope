"""The user guide quotes the Preprocess workspace's lines in the unit the workspace writes.

The guide gave the Time status in seconds ("window 2.00 s, padded ±1.47 s", "High-pass settles over
400 s", "centre 40.0 s of the 250.1 s view") and the Spectrum resolution note "on a 2.00 s window",
while the workspace writes all of them in milliseconds. Each quote is checked against a line the
workspace produces: numbers may differ, the words, the units and the decimals may not.
"""
from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401,E402  -> runs bootstrap.py, fixes the plugin path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

from nanoscope.analysis import conditioning_preview as cp  # noqa: E402
from nanoscope.analysis.modules import register_all  # noqa: E402
from nanoscope.core.document import TraceDocument  # noqa: E402
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta  # noqa: E402
from nanoscope.gui import main_window as mw  # noqa: E402
from nanoscope.gui import signal_conditioning as sc  # noqa: E402
from nanoscope.gui.panels import DetectionPanel  # noqa: E402

FS = 50_000.0
N = 2_600_000       # 52 s: wider than the preview limit, which is 2,000,000 samples (40 s)
GUIDE = Path(__file__).resolve().parents[2] / "docs" / "USER_GUIDE.md"
NUMBER = r"\d[\d,]*(?:\.\d+)?"


def _pump(ms: int) -> None:
    deadline = time.monotonic() + ms / 1000.0
    while True:
        QtWidgets.QApplication.processEvents()
        if time.monotonic() >= deadline:
            return
        time.sleep(0.003)


def _until(predicate, timeout: int = 40_000) -> None:
    deadline = time.monotonic() + timeout / 1000.0
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout} ms")
        QtWidgets.QApplication.processEvents()
        time.sleep(0.003)


def _quoted(pattern: str) -> str:
    flat = " ".join(GUIDE.read_text(encoding="utf-8").split())
    found = re.search(pattern, flat)
    assert found, f"the guide has no quote matching {pattern!r}"
    return found.group(1)


def _shape(quote: str) -> str:
    """The quote as a pattern: any number with the same number of decimals, the same words."""
    pieces, last = [], 0
    for found in re.finditer(NUMBER, quote):
        pieces.append(re.escape(quote[last:found.start()]))
        _whole, _dot, fraction = found.group(0).partition(".")
        pieces.append(r"\d[\d,]*" + (r"\.\d{%d}" % len(fraction) if fraction else ""))
        last = found.end()
    pieces.append(re.escape(quote[last:]))
    return "".join(pieces)


@pytest.fixture
def window(qapp, qtbot, monkeypatch):
    register_all()
    for key in ("signalConditioning", DetectionPanel._PROTO_SETTINGS_KEY):
        QtCore.QSettings().remove(key)
    monkeypatch.setattr(mw.MainWindow, "_offer_startup_recovery", lambda self: None)
    opened = mw.MainWindow(recovery_enabled=False)
    opened._confirm_close_choice = lambda: mw._CLOSE_DISCARD
    opened.resize(1512, 875)
    opened.show()
    _pump(30)
    yield opened
    if opened._signal_conditioning is not None:
        opened._signal_conditioning.abort()
    opened._analysis_controller.abort()
    opened._dirty = False
    opened.close()
    opened.deleteLater()
    _pump(20)


def _open_recording(window, tmp_path):
    rng = np.random.default_rng(4)
    current = (100.0 + rng.normal(0.0, 2.0, N)).astype(np.float32)
    meta = RecordingMeta(
        path=tmp_path / "rec.dat", format_name="synthetic", n_samples=N, sample_rate_hz=FS,
        rate_provenance=Provenance.FILE_META,
        channels=(ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT),))
    doc_id = window._session.add_document(TraceDocument(meta=meta, channels=(current,)))
    window._create_default_layers(window._session.document(doc_id))
    window._on_selection(doc_id, 0)
    _pump(30)


def _workspace_line(window, workspace, tab, lo, hi):
    window._trace_view.zoom_x_to(lo, hi)
    _pump(50)
    workspace.set_preview_tab(tab)
    _until(lambda: workspace.preview_state() != "pending" and not workspace._debounce.isActive()
           and workspace.worker_idle())
    _pump(30)
    return (workspace.time_status if tab == "time" else workspace.spectrum_note).text()


def test_the_time_status_and_resolution_lines_are_quoted_as_written(window, tmp_path):
    _open_recording(window, tmp_path)
    window._analysis_panel.detection_panel.set_params({"filter_cutoff_hz": 5_000.0})
    window._open_signal_conditioning()
    workspace = window._signal_conditioning

    exact = _workspace_line(window, workspace, "time", 9.0, 11.0)
    assert re.search(_shape(_quoted(r"\*(Exact for these stages · window [^*]+)\*")), exact), exact

    wide = _workspace_line(window, workspace, "time", 0.0, N / FS)
    assert re.search(_shape(_quoted(r"\*(centre [^*]+\(preview limit\))\*")), wide), wide

    note = _workspace_line(window, workspace, "spectrum", 9.0, 11.0)
    assert re.search(_shape(_quoted(r"\*(Δf [^*]+ window)\*")), note), note


def test_the_settling_sentence_is_quoted_as_written():
    # The guide's own case: a 0.1 Hz high-pass at 50 kHz settles over 400 s against the 40 s cap.
    chain = {"hp_enabled": True, "hp_cutoff_hz": 0.1}
    [(title, seconds)] = cp.pad_limited_stages(chain, FS)
    padding = cp.preview_pad_samples(chain, FS) / FS
    written = "Window estimate — " + sc._settles_text(title, seconds, padding)
    assert _quoted(r"\*(Window estimate — High-pass settles over [^*]+ padding)\*") == written
