"""S11-63 -- under the Flat top window the lowest bins of the FFT magnitude read the tone.

The flat-top main lobe reaches four bins each way, so beside DC a tone's own lobe and the lobe
of its mirror image shared bins: the 0.5 Hz point of a 2 s span read 15.1 for a tone of 7 at
1 Hz, the tallest point of the spectrum at the wrong frequency and height. Bins 1 and 2 are
now read from the analytic signal, which has no mirror image. The other six windows are
computed as they were.

The independent references here are ``scipy.signal.hilbert`` and, for the other windows, the
previous formula written out again.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import signal as sp_signal

from nanoscope.analysis.psd import fft_magnitude

FS = 50_000.0
AMP = 7.0
PHASES = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)


def _tone(n, k, phase, amplitude=AMP):
    """A sinusoid exactly on bin ``k`` of an ``n``-sample span."""
    return amplitude * np.cos(2.0 * np.pi * k * np.arange(n) / n + phase)


def _flattop(x):
    return fft_magnitude(x, FS, window="flattop", max_points=0).mag      # mag[i] is bin i + 1


@pytest.mark.parametrize("n", [1667, 8192, 8193, 100_000])
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_a_bin_centred_tone_reads_itself_and_nothing_reads_more(n, k):
    for phase in PHASES:
        mag = _flattop(100.0 + _tone(n, k, phase))

        assert mag[k - 1] == pytest.approx(AMP, abs=1e-8), phase
        assert mag.max() <= AMP * (1.0 + 1e-9), (phase, int(np.argmax(mag)) + 1)


def test_the_spectrum_the_page_draws_peaks_at_the_tone():
    """The page draws the reduced envelope; its low bins pass through one point each."""
    n = 100_000
    spec = fft_magnitude(100.0 + _tone(n, 2, 0.0), FS, window="flattop")

    assert spec.reduced is True
    assert spec.freqs[int(np.argmax(spec.mag))] == pytest.approx(2 * FS / n)
    assert spec.mag.max() == pytest.approx(AMP, abs=1e-8)


@pytest.mark.parametrize("n", [8192, 8193])
def test_two_tones_on_neighbouring_low_bins_read_as_they_do_far_from_dc(n):
    """Two flat-top lobes overlap anywhere; beside DC they must do no more than that."""
    def pair(first_bin, phase_a, phase_b):
        return _tone(n, first_bin, phase_a) + _tone(n, first_bin + 1, phase_b, amplitude=3.0)

    for k in (1, 2, 3):
        for phase_a, phase_b in ((0.0, 0.0), (0.0, np.pi), (1.1, 4.0), (np.pi / 2, 0.3)):
            low = _flattop(pair(k, phase_a, phase_b))
            far = _flattop(pair(1000 + k, phase_a, phase_b))

            assert low[0] == pytest.approx(far[1000], abs=1e-7), (k, phase_a, phase_b)
            assert low[1] == pytest.approx(far[1001], abs=1e-7), (k, phase_a, phase_b)


@pytest.mark.parametrize("n", [8192, 8193])
def test_a_drifting_span_reads_its_analytic_signal_in_bins_1_and_2_only(n):
    x = np.linspace(0.0, 50.0, n) + np.random.default_rng(0).normal(0.0, 3.0, n)
    w = sp_signal.get_window("flattop", n, fftbins=True)
    detrended = x - x.mean()
    analytic = np.abs(np.fft.fft(sp_signal.hilbert(detrended) * w)) / w.sum()
    plain = 2.0 * np.abs(np.fft.rfft(detrended * w)) / w.sum()           # bin 0 upwards

    mag = _flattop(x)

    np.testing.assert_allclose(mag[:2], analytic[1:3], rtol=1e-10)
    np.testing.assert_allclose(mag[2:-1], plain[3:-1], rtol=1e-10, atol=1e-12)
    assert mag[-1] == pytest.approx(plain[-1] / (2.0 if n % 2 == 0 else 1.0), rel=1e-10)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 8, 9])
def test_the_shortest_spans_the_page_accepts(n):
    for k in range(1, min(2, (n - 1) // 2) + 1):                         # never Nyquist
        for phase in PHASES:
            assert _flattop(100.0 + _tone(n, k, phase))[k - 1] == pytest.approx(AMP, abs=1e-8)

    x = 100.0 + np.random.default_rng(0).normal(0.0, 3.0, n)
    mag = _flattop(x)

    assert mag.size == n // 2
    assert np.isfinite(mag).all()
    if n == 2:                                   # one bin, Nyquist: the plain reading stands
        w = sp_signal.get_window("flattop", n, fftbins=True)
        assert mag[0] == pytest.approx(abs(np.fft.rfft((x - x.mean()) * w)[1]) / w.sum())


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_poisoned_flat_top_span_stays_non_finite_and_quiet(bad):
    x = np.random.default_rng(0).normal(0.0, 3.0, 4096)
    x[123] = bad

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spec = fft_magnitude(x, FS, window="flattop", max_points=0)

    assert spec.n_nonfinite == 1
    assert not np.isfinite(spec.mag).any()


def _previous_reading(x, window):
    """The magnitudes ``fft_magnitude`` gave before this change, for any taper but flat top."""
    n = x.size
    w = sp_signal.get_window(window, n, fftbins=True)
    y = np.fft.rfft((x - x.mean()) * w)
    mag = np.abs(y) * (2.0 / float(np.sum(w)))
    if window in ("blackman", "blackmanharris") and y.size > 1:          # bin 1 was solved
        w0 = float(np.sum(w))
        w2 = complex(np.dot(w, np.exp((-2j * np.pi * 2 / n) * np.arange(n, dtype=np.float64))))
        determinant = w0 * w0 - abs(w2) ** 2
        if determinant > np.finfo(np.float64).eps * w0 * w0:
            y1 = complex(y[1])
            mag[1] = 2.0 * abs((w0 * y1 - w2 * np.conjugate(y1)) / determinant)
    mag[0] *= 0.5
    if n % 2 == 0:
        mag[-1] *= 0.5
    return mag[1:]


@pytest.mark.parametrize(
    "window", ["boxcar", "hann", "hamming", "bartlett", "blackman", "blackmanharris"])
def test_the_other_windows_read_what_they_read_before(window):
    # The tolerance is numpy's own: two calls on the same array can differ in the last place.
    rng = np.random.default_rng(0)
    for n in (2, 3, 4, 5, 8, 1667, 8192, 8193):
        for x in (100.0 + rng.normal(0.0, 3.0, n),
                  np.linspace(0.0, 50.0, n),
                  100.0 + _tone(n, 1, 0.3) + _tone(n, 2.5, 1.0, amplitude=3.0)):
            mag = fft_magnitude(x, FS, window=window, max_points=0).mag

            np.testing.assert_allclose(mag, _previous_reading(x, window), rtol=1e-13, atol=1e-12)
