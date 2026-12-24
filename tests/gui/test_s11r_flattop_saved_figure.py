"""S11-63: Update plot computes a reopened flat-top FFT, whichever build saved it.

An earlier build read the two lowest points of a flat-top FFT another way: a 7 pA tone at 1 Hz
read over 15 pA at 0.5 Hz. A project keeps the drawn arrays and reopens them as saved, and it
does not say which reading made them. Update plot and Refresh from recordings must then give
what a new figure of the same recording gives, not hand the saved arrays back. The other tapers
did not change, so their saved FFT is still served without computing it again.

Synthetic data only; offscreen.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -- Qt bootstrap before the panel imports
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis import psd as psd_mod
from nanoscope.core.analysis_workspace import capture_psd, restore_psd
from nanoscope.core.session import Session
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.psd_panel import VIEW_FFT

from . import p1_hosting as H
from .test_noise_export_and_closed_recording import _managed_page, _through_a_project
from .test_plot_window_routes import _main_window
from .test_s3_units_psd_window import _doc

FS, N = 10_000.0, 20_000            # 2 s: FFT points 0.5 Hz apart, the tone on the second one
TONE_PA, TONE_HZ = 7.0, 1.0
EARLIER_PA = 15.15                  # what the earlier build read at 0.5 Hz


def _idle(window) -> bool:
    return (window._active_open is None and not window._open_queue
            and bool(window._session.documents()))


def _earlier_project(qtbot, tmp_path, monkeypatch):
    """Save a project whose flat-top FFT figure holds that earlier build's lowest point."""
    t = np.arange(N) / FS
    noise = np.random.default_rng(0).normal(0.0, 0.2, N)
    recording = tmp_path / "tone.csv"
    pd.DataFrame({"time": t, "current": 100.0 + TONE_PA * np.sin(2 * np.pi * TONE_HZ * t) + noise}
                 ).to_csv(recording, index=False)
    now = psd_mod.fft_magnitude

    def earlier(*args, **kwargs):
        spectrum = now(*args, **kwargs)
        spectrum.mag[0] = EARLIER_PA
        return spectrum

    with monkeypatch.context() as patch:
        patch.setattr(psd_mod, "fft_magnitude", earlier)
        window = _main_window(qtbot)
        window.open_paths([str(recording)])
        qtbot.waitUntil(lambda: _idle(window), timeout=60_000)
        window._open_psd()
        page = window._psd_window
        page.set_window("flattop")
        page.set_view(VIEW_FFT)
        H.press_update(window._analysis_explorer)
        assert page.fft_spectrum().mag[0] == EARLIER_PA
        project = tmp_path / "earlier.nanoscope"
        assert window._write_project(str(project))
        window._dirty = False
    return project


def _reopen(qtbot, project):
    window = _main_window(qtbot)
    with qtbot.waitSignal(window.projectRestored, timeout=60_000):
        window._open_project(str(project))
    qtbot.waitUntil(lambda: _idle(window), timeout=60_000)
    window._open_psd()
    return window, window._psd_window


def _update_plot(window):
    H.press_update(window._analysis_explorer)


def _refresh_from_recordings(window):
    window._analysis_explorer.toolbar()._refresh_item.trigger()


def _assert_reads_the_tone(page, tmp_path):
    """The tone is the tallest point, on the picture's spectrum and in Export data."""
    np.testing.assert_allclose(page.fft_spectrum().mag[:3], [6.77, TONE_PA, 6.77], atol=0.05)
    table = pd.read_csv(page.export_data(str(tmp_path / "fft.csv")))
    curve = table[table["part"] == "fft_curve"]
    top = curve.loc[curve["peak_amplitude"].idxmax()]
    assert top["frequency_hz"] == pytest.approx(TONE_HZ)
    assert top["peak_amplitude"] == pytest.approx(TONE_PA, abs=0.05)


@pytest.mark.parametrize("saved_again", [False, True], ids=["as-saved", "saved-again-first"])
@pytest.mark.parametrize("gesture", [_update_plot, _refresh_from_recordings],
                         ids=["update-plot", "refresh-from-recordings"])
def test_an_earlier_flat_top_fft_is_computed_again(
        qtbot, tmp_path, monkeypatch, gesture, saved_again):
    monkeypatch.setattr(MainWindow, "_offer_startup_recovery", lambda self: None)
    project = _earlier_project(qtbot, tmp_path, monkeypatch)
    window, page = _reopen(qtbot, project)
    if saved_again:
        # Saved by this build before any Update: the arrays written are still the earlier ones.
        project = tmp_path / "again.nanoscope"
        assert window._write_project(str(project))
        window._dirty = False
        window, page = _reopen(qtbot, project)
    assert page.fft_spectrum().mag[0] == EARLIER_PA, "opening shows the figure as it was saved"

    gesture(window)

    _assert_reads_the_tone(page, tmp_path)
    window._dirty = False


@pytest.mark.parametrize("taper, computed", [("hann", 0), ("flattop", 1)])
def test_only_a_flat_top_fft_is_computed_again(
        qapp, qtbot, tmp_path, monkeypatch, taper, computed):
    session = Session()
    doc_id = session.add_document(_doc(tmp_path, "A.dat", units="pA"))
    page = _managed_page(qtbot, session, doc_id)
    page.set_window(taper)
    page.set_view(VIEW_FFT)
    page.inspector_adapter().update()
    saved = page.fft_spectrum().mag.copy()
    artifact = _through_a_project(tmp_path, capture_psd(page), taper)
    reopened = _managed_page(qtbot, session, None)
    calls = []
    now = psd_mod.fft_magnitude

    def counted(*args, **kwargs):
        calls.append(taper)
        return now(*args, **kwargs)

    monkeypatch.setattr(psd_mod, "fft_magnitude", counted)

    assert not restore_psd(reopened, artifact).skipped
    assert calls == [], "opening computes nothing"
    reopened.inspector_adapter().update()

    assert len(calls) == computed
    np.testing.assert_allclose(reopened.fft_spectrum().mag, saved, rtol=1e-9)
