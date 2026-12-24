"""A table that does not hold the header's BlockSize is said so when it is opened (S11-51).

A copy cut short at 3,000 of 10,000 samples was announced as 10,000 and opened as 3,000 with no
word that rows were missing (sweep 11).
"""
import numpy as np
import pytest

from nanoscope.core.types import SampleRange
from nanoscope.io.base import open_document

DT = 2e-4


def _write(path, rows, blocksize):
    head = ['"Model","Xviewer"', '"TraceName","CH2","CH3",', f"BlockSize,{blocksize},",
            "VUnit,V,V,", f"HResolution,{DT:.6e},{DT:.6e},", "HUnit,s,s,"]
    body = [f"{i * DT:.6f},0.2,{0.4 + i * 1e-5:.6f}" for i in range(rows)]
    path.write_text("\n".join(head + body) + "\n", encoding="utf-8")
    return path


def _about_blocksize(meta):
    return [i for i in meta.issues if "BlockSize" in i]


def test_a_file_cut_short_says_how_many_samples_are_missing(tmp_path):
    path = _write(tmp_path / "cut.csv", 3_000, "10000,10000")
    said = _about_blocksize(open_document(path).meta)
    assert len(said) == 1
    assert "10,000" in said[0] and "3,000" in said[0] and "7,000 are missing" in said[0]


def test_a_file_with_more_rows_than_declared_says_so(tmp_path):
    path = _write(tmp_path / "long.csv", 2_000, "500,500")
    said = _about_blocksize(open_document(path).meta)
    assert len(said) == 1 and "more rows than its header states" in said[0]


@pytest.mark.parametrize("blocksize", ["2000,2000", "1999,2001", ""])
def test_a_file_that_holds_what_it_declares_says_nothing(tmp_path, blocksize):
    path = _write(tmp_path / "ok.csv", 2_000, blocksize)
    assert _about_blocksize(open_document(path).meta) == []


def test_only_a_window_that_reaches_the_end_can_tell(tmp_path):
    path = _write(tmp_path / "cut.csv", 3_000, "10000,10000")
    assert _about_blocksize(open_document(path, SampleRange(0, 100)).meta) == []
    reached = open_document(path, SampleRange(2_900, 3_500)).meta
    assert "3,000" in _about_blocksize(reached)[0]
    assert np.isclose(reached.sample_rate_hz, 1 / DT)
