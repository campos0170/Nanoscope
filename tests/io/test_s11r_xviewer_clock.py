"""The header's sample interval against a time column printed to a few decimals.

An Xviewer export states its interval (HResolution) and prints the column to a fixed number of
decimals, so a rate whose interval is not a whole number of the last digit steps by two printed
values. Their mean is what the column says the interval is; either one alone is not.
"""
import numpy as np
import pytest

from nanoscope.core.types import Provenance
from nanoscope.io.base import open_document, probe_path

N = 3_000


def _xviewer(path, times, decimals, hres):
    head = ['"Model","Xviewer"', '"TraceName","CH2","CH3",', f"BlockSize,{len(times)},{len(times)},",
            "VUnit,V,V,", f"HResolution,{hres:.6e},{hres:.6e},", "HUnit,s,s,"]
    rows = [f"{t:.{decimals}f},0.2,{0.4 + (i % 7) * 1e-5:.5f}" for i, t in enumerate(times)]
    path.write_text("\n".join(head + rows) + "\n", encoding="utf-8")
    return path


def _both(path):
    return probe_path(path).meta, open_document(path).meta


@pytest.mark.parametrize("rate, decimals, t0", [
    (120_000, 8, 0.0), (120_000, 8, 100.0), (12_000, 7, 0.0), (12_000, 7, 100.0),
])
def test_a_rounded_column_keeps_the_header_rate_without_a_word(tmp_path, rate, decimals, t0):
    dt = 1.0 / rate
    path = _xviewer(tmp_path / "rounded.csv", t0 + np.arange(N) * dt, decimals, dt)
    for meta in _both(path):
        assert meta.sample_rate_hz == pytest.approx(rate, rel=1e-3)
        assert meta.rate_provenance is Provenance.FILE_META
        assert meta.issues == ()


@pytest.mark.parametrize("off", [0.002, -0.005, 0.005])
@pytest.mark.parametrize("rate, decimals", [(5_000, 6), (120_000, 8)])
def test_a_header_off_from_its_column_is_said_and_its_rate_used(tmp_path, rate, decimals, off):
    dt = 1.0 / rate
    path = _xviewer(tmp_path / "off.csv", np.arange(N) * dt, decimals, dt * (1 + off))
    for meta in _both(path):
        assert meta.sample_rate_hz == pytest.approx(1 / (dt * (1 + off)), rel=1e-6)
        assert meta.rate_provenance is Provenance.FILE_META
        (said,) = meta.issues
        assert "the file header declares a sample interval" in said
        assert "the header's rate was used" in said


def test_a_header_off_is_said_over_time_stamps_counted_from_1970_too(tmp_path):
    """Two large stamps subtract with a jitter of their own; that is not a change of step."""
    dt = 2e-4
    path = _xviewer(tmp_path / "epoch.csv", 1.7e9 + np.arange(N) * dt, 6, dt * 1.005)
    for meta in _both(path):
        assert meta.sample_rate_hz == pytest.approx(1 / (dt * 1.005), rel=1e-6)
        (said,) = meta.issues
        assert "the header's rate was used" in said


def test_a_difference_inside_the_clock_audit_tolerance_is_not_mentioned(tmp_path):
    dt = 2e-4
    path = _xviewer(tmp_path / "close.csv", np.arange(N) * dt, 6, dt * 1.0005)
    for meta in _both(path):
        assert meta.sample_rate_hz == pytest.approx(1 / (dt * 1.0005), rel=1e-6)
        assert meta.issues == ()


def test_a_column_that_changes_its_step_is_refused_where_it_does(tmp_path):
    """The header agrees with most of the column: it is the column that is not uniform."""
    dt = 2e-4
    times = np.arange(N) * dt
    times[500:] = times[500] + np.arange(N - 500) * dt * 1.2
    meta = open_document(_xviewer(tmp_path / "splice.csv", times, 6, dt)).meta
    assert meta.sample_rate_hz is None
    said = " ".join(meta.issues)
    assert "non-uniform interval at sample 501" in said
    assert "header declares a sample interval" not in said


def _header_sentences(meta):
    return [s for s in meta.issues if "header declares a sample interval" in s]


@pytest.mark.parametrize("rate, decimals, factor", [
    (12_000, 6, 2.0), (15_000, 6, 0.5), (48_000, 6, 5.0), (30_000, 7, 2.0),
])
def test_a_header_far_off_a_coarsely_printed_column_is_said(tmp_path, rate, decimals, factor):
    """The two printed steps are too far apart for the file to keep a rate, and the header is
    still a different interval: that is said, and nothing about an even column's end."""
    dt = 1.0 / rate
    path = _xviewer(tmp_path / "far.csv", np.arange(N) * dt, decimals, dt * factor)
    probe, load = _both(path)
    for meta in (probe, load):
        (said,) = _header_sentences(meta)
        step = float(said.split("time column steps by ")[1].split(" s")[0])
        assert step == pytest.approx(dt, rel=1e-3)
        assert not any("near the END" in s or "does not keep one interval" in s
                       for s in meta.issues)
    assert load.sample_rate_hz is None


def test_a_column_that_changes_its_step_under_a_wrong_header_is_refused_where_it_does(tmp_path):
    dt = 2e-4
    times = np.arange(N) * dt
    times[500:] = times[500] + np.arange(N - 500) * dt * 1.2
    meta = open_document(_xviewer(tmp_path / "splice.csv", times, 6, dt * 2)).meta
    assert meta.sample_rate_hz is None
    assert _header_sentences(meta)
    assert "non-uniform interval at sample 501" in " ".join(meta.issues)


@pytest.mark.parametrize("rate, decimals", [
    (70_000, 5), (80_000, 5), (800_000, 6),      # printed steps of one and two last digits
    (12_000, 5), (15_000, 5), (30_000, 5), (48_000, 5),
])
def test_a_coarsely_printed_column_under_its_own_header_is_given_no_other_step(
        tmp_path, rate, decimals):
    """Too coarse to keep a rate, but its mean step is the header's from start to end."""
    dt = 1.0 / rate
    path = _xviewer(tmp_path / "coarse.csv", np.arange(N) * dt, decimals, dt)
    probe, load = _both(path)
    for meta in (probe, load):
        assert not _header_sentences(meta)
        assert not any("near the END" in s or "does not keep one interval" in s
                       for s in meta.issues)
    assert load.sample_rate_hz is None


@pytest.mark.parametrize("t0, off", [(0.0, 0.0015), (1.7e9, 0.0)])
def test_one_missing_sample_neither_hides_nor_makes_a_header_difference(tmp_path, t0, off):
    """The one double step is not part of the column's mean, whatever the header says."""
    dt = 2e-5
    times = t0 + np.arange(N) * dt
    times[700:] += dt
    meta = probe_path(_xviewer(tmp_path / "drop.csv", times, 8, dt * (1 + off))).meta
    assert bool(_header_sentences(meta)) == bool(off)


@pytest.mark.parametrize("khz", [50, 200])
def test_time_stamps_in_ms_counted_from_1970_keep_a_differing_header_rate(tmp_path, khz):
    """Two such stamps subtract to a few values around the median step. Each is within what the
    clock audit allows of that median; not each is within it of their mean."""
    dt = 1e-3 / khz
    hres = f"{dt * 0.995 * 1e3:.6e}"
    head = ['"Model","Xviewer"', '"TraceName","CH2","CH3",', f"BlockSize,{N},{N},", "VUnit,V,V,",
            f"HResolution,{hres},{hres},", "HUnit,ms,ms,"]
    rows = [f"{v:.9f},0.2,{0.4 + (i % 7) * 1e-5:.5f}"
            for i, v in enumerate((1.7e9 + np.arange(N) * dt) * 1e3)]
    path = tmp_path / "epoch_ms.csv"
    path.write_text("\n".join(head + rows) + "\n", encoding="utf-8")
    for meta in _both(path):
        assert meta.sample_rate_hz == pytest.approx(1 / (dt * 0.995), rel=1e-6)
        assert _header_sentences(meta)


@pytest.mark.parametrize("rate, decimals", [(99_500, 5), (9_950, 4)])
def test_an_interval_just_over_one_printed_digit_is_not_read_as_missing_samples(
        tmp_path, rate, decimals):
    """One step in two hundred is two digits long: too few to matter to the median, and not
    a pause either, so the column's mean is still the header's interval."""
    dt = 1.0 / rate
    path = _xviewer(tmp_path / "near_one.csv", np.arange(N) * dt, decimals, dt)
    probe, load = _both(path)
    for meta in (probe, load):
        assert not _header_sentences(meta)
        assert not any("near the END" in s or "does not keep one interval" in s
                       for s in meta.issues)
    assert load.sample_rate_hz is None


@pytest.mark.parametrize("off", [0.0, 0.005])
def test_one_sample_missing_from_a_column_that_steps_by_one_digit(tmp_path, off):
    """100 kHz printed to five decimals: the double step is one digit long too."""
    dt = 1e-5
    times = np.arange(N) * dt
    times[700:] += dt
    meta = probe_path(_xviewer(tmp_path / "drop1.csv", times, 5, dt * (1 + off))).meta
    said = _header_sentences(meta)
    assert bool(said) == bool(off)
    assert all("time column steps by 1e-05 s" in s for s in said)    # the gap is not in it


@pytest.mark.parametrize("counts, off", [(2.01772, -0.005), (2.00807, -0.003)])
def test_a_longer_step_of_exactly_one_and_a_half_medians_is_not_split_by_round_off(
        tmp_path, counts, off):
    """Steps of two and three counts of the last digit: the three-count ones are all of one
    kind, or the column's mean step, which the header differs from, is not what it prints."""
    dt = counts * 1e-6
    path = _xviewer(tmp_path / "two.csv", 100.0 + np.arange(N) * dt, 6, dt * (1 + off))
    (said,) = _header_sentences(probe_path(path).meta)
    step = float(said.split("time column steps by ")[1].split(" s")[0])
    assert step == pytest.approx(dt, rel=2e-3)
