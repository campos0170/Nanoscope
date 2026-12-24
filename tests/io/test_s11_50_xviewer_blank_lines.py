"""An empty line above or inside an Xviewer header block does not break the file (S11-50).

The block's length was counted in non-blank lines and that many PHYSICAL lines were skipped, so
one empty line left the block's last row in the table: the probe and a partial load accepted the
file and File > Open of the whole of it was refused as a ragged table (sweep 11).
"""
import numpy as np
import pytest

from nanoscope.core.types import SampleRange
from nanoscope.io.base import open_document, probe_path
from nanoscope.io.errors import UnsupportedFormatError

N = 2_000
DT = 2e-4
T0 = -2.5


def _head():
    return ['"Model","Xviewer"', '"BlockNumber","1"', '"TraceName","CH2","CH3",',
            f"BlockSize,{N},{N},", "VUnit,V,V,", f"HResolution,{DT:.6e},{DT:.6e},",
            f"HOffset,{T0:.6e},{T0:.6e},", "HUnit,s,s,"]


def _write(path, head, *, between=()):
    rows = [f"{T0 + i * DT:.6f},0.2,{0.4 + i * 1e-5:.6f}" for i in range(N)]
    path.write_bytes(("\r\n".join([*head, *between, *rows]) + "\r\n").encode("utf-8"))
    return path


#: The block with empty lines in it, by where they are.
BLANKS = {
    "above": [""] + _head(),
    "inside": _head()[:4] + [""] + _head()[4:],
    "before_the_last_row": _head()[:-1] + ["", "", _head()[-1]],
}


@pytest.mark.parametrize("case", sorted(BLANKS))
def test_the_whole_file_and_windows_of_it_read_like_the_clean_file(tmp_path, case):
    clean = open_document(_write(tmp_path / "clean.csv", _head()))
    path = _write(tmp_path / f"{case}.csv", BLANKS[case])
    assert probe_path(path).meta.n_samples == N
    doc = open_document(path)
    assert doc.meta.n_samples == N and doc.meta.issues == ()
    assert doc.meta.t0_s == pytest.approx(T0)
    for index in (0, 1):
        np.testing.assert_array_equal(doc.channels[index], clean.channels[index])
    for start, stop in ((0, 50), (1, 51), (900, 1_000), (N - 20, N)):
        part = open_document(path, SampleRange(start, stop))
        np.testing.assert_array_equal(part.channels[1], clean.channels[1][start:stop])
        assert part.meta.t0_s == pytest.approx(T0 + start * DT)


@pytest.mark.parametrize("case", sorted(BLANKS))
def test_the_length_of_the_recording_is_still_counted_right(tmp_path, case):
    path = _write(tmp_path / f"{case}.csv", BLANKS[case])
    with pytest.raises(UnsupportedFormatError, match=f"{N:,}-sample recording"):
        open_document(path, SampleRange(N + 10, N + 20))


def test_an_empty_line_between_the_block_and_the_table_still_works(tmp_path):
    path = _write(tmp_path / "between.csv", _head(), between=[""])
    doc = open_document(path)
    assert doc.meta.n_samples == N
    assert open_document(path, SampleRange(5, 10)).channels[1][0] == doc.channels[1][5]
