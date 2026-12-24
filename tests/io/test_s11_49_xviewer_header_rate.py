"""A header rate that disagrees with the time column: probe and load give one answer (S11-49).

The probe said "the header's rate was used"; the load judged the column against that rate, called
a uniform column non-uniform, called the declared rate "measured from the first N rows" and left
the recording with no rate at all (sweep 11).
"""
import numpy as np
import pytest

from nanoscope.core.types import Provenance, SampleRange
from nanoscope.io.base import open_document, probe_path

N = 2_000
DT = 2e-4


def _xviewer(path, times, *, hres=DT * 2):
    head = ['"Model","Xviewer"', '"TraceName","CH2","CH3",', f"BlockSize,{len(times)},{len(times)},",
            "VUnit,V,V,", f"HResolution,{hres:.6e},{hres:.6e},", "HUnit,s,s,"]
    rows = [f"{t:.6f},0.2,{0.4 + i * 1e-5:.6f}" for i, t in enumerate(times)]
    path.write_text("\n".join(head + rows) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("window", [None, SampleRange(100, 600), SampleRange(1_900, 5_000)])
def test_the_load_keeps_the_rate_the_probe_announced(tmp_path, window):
    path = _xviewer(tmp_path / "odd.csv", np.arange(N) * DT)
    probe = probe_path(path).meta
    meta = open_document(path, window).meta
    for seen in (probe, meta):
        assert seen.sample_rate_hz == pytest.approx(1 / (DT * 2))
        assert seen.rate_provenance is Provenance.FILE_META
        said = " ".join(seen.issues)
        assert "the header's rate was used" in said
        assert "measured from the first" not in said
        assert "non-uniform" not in said and "Sample rate is unknown" not in said


def test_a_broken_column_drops_the_rate_and_takes_the_claim_back(tmp_path):
    times = np.arange(N) * DT
    times[1_000:] += 0.5                      # a pause half way
    path = _xviewer(tmp_path / "gap.csv", times)
    meta = open_document(path).meta
    assert meta.sample_rate_hz is None and meta.rate_provenance is Provenance.UNKNOWN
    said = " ".join(meta.issues)
    assert "Sample rate is unknown" in said
    assert "header declares a sample interval" in said and "rate was used" not in said
    assert "measured from the first" not in said


def test_a_change_of_step_near_the_end_is_said_of_a_declared_rate_as_declared(tmp_path):
    times = np.arange(N) * DT
    times[1_700:] = times[1_700] + np.arange(N - 1_700) * DT * 3
    path = _xviewer(tmp_path / "splice.csv", times, hres=DT)
    for said in (" ".join(probe_path(path).meta.issues), " ".join(open_document(path).meta.issues)):
        assert "the file header declares" in said
        assert "measured from the first" not in said


def test_a_column_within_tolerance_of_the_header_is_not_called_non_uniform(tmp_path):
    """Header and column 0.5 % apart: the difference is said, and no reason to lose the rate."""
    path = _xviewer(tmp_path / "near.csv", np.arange(N) * DT, hres=DT * 1.005)
    meta = open_document(path).meta
    assert meta.sample_rate_hz == pytest.approx(1 / (DT * 1.005))
    (said,) = meta.issues
    assert "the file header declares a sample interval" in said
    assert "the header's rate was used" in said
