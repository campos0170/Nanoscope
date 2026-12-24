"""A delimiter at the END of every row is not a column (sweep 11, S11-46).

A headerless file whose rows end with its delimiter (``0.000000,100.3456,``) split into three
fields, the last one empty. ``float('')`` failed on it, so the FIRST DATA ROW was taken for a
column header: the first sample was lost, the channel was named '100.3456' and an extra all-NaN
channel appeared. Nothing said a row of data had become a header.

The same delimiter can stand under a column header that does not end with it (``time,current``
over ``0.0000,100.35,``): each data row then holds one empty field more than the header names.
"""
import numpy as np
import pytest

from nanoscope.core.types import SampleRange
from nanoscope.io.base import open_document, probe_path
from nanoscope.io.errors import CorruptFileError, UnsupportedFormatError

N = 500


def _values():
    return 100 + np.random.default_rng(1).normal(0, 1, N)


def _write(path, sep, *, values=None, header=None, tail=1, extra_rows=None):
    values = _values() if values is None else values
    rows = [f"{i * 1e-4:.6f}{sep}{values[i]:.4f}{sep * tail}" for i in range(N)]
    for index, row in (extra_rows or {}).items():
        rows[index] = row
    if header:
        rows.insert(0, header)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("sep, suffix", [(",", ".csv"), ("\t", ".txt"), (";", ".csv")])
@pytest.mark.parametrize("tail", [1, 3])
def test_every_sample_is_read_when_each_row_ends_with_the_delimiter(tmp_path, sep, suffix, tail):
    values = _values()
    path = _write(tmp_path / f"rig{tail}{suffix}", sep, values=values, tail=tail)
    probe = probe_path(path).meta
    assert probe.t0_s == 0.0 and [c.name for c in probe.channels] == ["col1"]
    doc = open_document(path)
    assert doc.meta.n_samples == N
    assert doc.meta.t0_s == 0.0
    assert [c.name for c in doc.meta.channels] == ["col1"]
    assert doc.meta.sample_rate_hz == pytest.approx(10_000.0)
    assert doc.meta.issues == ()
    np.testing.assert_allclose(doc.channels[0], values.astype(np.float32), rtol=1e-6)


def test_a_header_row_with_the_trailing_delimiter_names_no_empty_channel(tmp_path):
    path = _write(tmp_path / "named.csv", ",", header="time,current,")
    doc = open_document(path)
    assert doc.meta.n_samples == N
    assert [c.name for c in doc.meta.channels] == ["current"]
    assert doc.meta.issues == ()


def test_a_column_the_header_names_is_kept_even_if_every_cell_of_it_is_empty(tmp_path):
    """Only a delimiter that ends EVERY row, the header included, is dropped."""
    path = _write(tmp_path / "empty_voltage.csv", ",", header="time,current,voltage")
    doc = open_document(path)
    assert [c.name for c in doc.meta.channels] == ["current", "voltage"]
    assert doc.meta.n_samples == N and np.isnan(doc.channels[1]).all()


@pytest.mark.parametrize("window", [(0, 40), (1, 41), (400, N)])
def test_a_window_reads_the_same_rows(tmp_path, window):
    path = _write(tmp_path / "windowed.csv", ",")
    whole = np.asarray(open_document(path).channels[0])
    part = open_document(path, SampleRange(*window))
    np.testing.assert_array_equal(part.channels[0], whole[window[0]:window[1]])


def test_an_instrument_block_over_rows_that_end_with_the_delimiter_keeps_its_names(tmp_path):
    block = ['"Model","Xviewer"', '"TraceName","CH2","CH3",', f"BlockSize,{N},{N},",
             "VUnit,V,V,", "HResolution,2.000000e-04,2.000000e-04,", "HUnit,s,s,"]
    rows = [f"{i * 2e-4:.6f},0.2,{0.4 + i * 1e-5:.6f}," for i in range(N)]
    path = tmp_path / "xviewer.csv"
    path.write_text("\n".join(block + rows) + "\n", encoding="utf-8")
    doc = open_document(path)
    assert [c.name for c in doc.meta.channels] == ["CH2", "CH3"]
    assert doc.meta.n_samples == N and doc.meta.issues == ()
    assert doc.channels[1][0] == pytest.approx(0.4)


def test_a_value_after_the_delimiter_is_refused_not_dropped(tmp_path):
    """Past the lines the scan sampled, a row with something in the empty place is damage."""
    values = 100 + np.random.default_rng(2).normal(0, 1, 2_000)
    rows = [f"{i * 1e-4:.6f},{values[i]:.4f}," for i in range(2_000)]
    rows[1_500] += "7"
    path = tmp_path / "late.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(CorruptFileError, match="a value follows the last column"):
        open_document(path)


@pytest.mark.parametrize("sep, suffix", [(",", ".csv"), ("\t", ".txt"), (";", ".csv")])
def test_a_header_row_without_the_trailing_delimiter_keeps_its_names(tmp_path, sep, suffix):
    values = _values()
    path = _write(tmp_path / f"plain{suffix}", sep, values=values, header=f"time{sep}current")
    probe = probe_path(path).meta
    assert probe.t0_s == 0.0 and [c.name for c in probe.channels] == ["current"]
    doc = open_document(path)
    assert doc.meta.n_samples == N
    assert doc.meta.t0_s == 0.0
    assert [c.name for c in doc.meta.channels] == ["current"]
    assert doc.meta.sample_rate_hz == pytest.approx(10_000.0)
    assert doc.meta.issues == ()
    np.testing.assert_allclose(doc.channels[0], values.astype(np.float32), rtol=1e-6)
    part = open_document(path, SampleRange(41, 80))
    np.testing.assert_array_equal(part.channels[0], doc.channels[0][41:80])


def test_two_signal_columns_under_a_plain_header_keep_their_names(tmp_path):
    rows = [f"{i * 1e-4:.6f},{100 + i % 7},{600 + i % 3}," for i in range(N)]
    path = tmp_path / "two.csv"
    path.write_text("\n".join(["time,current,voltage", *rows]) + "\n", encoding="utf-8")
    doc = open_document(path)
    assert [c.name for c in doc.meta.channels] == ["current", "voltage"]
    assert doc.meta.n_samples == N and doc.meta.issues == ()
    assert [float(c[10]) for c in doc.channels] == [103.0, 601.0]


def test_a_value_after_the_delimiter_under_a_plain_header_is_refused(tmp_path):
    values = 100 + np.random.default_rng(2).normal(0, 1, 2_000)
    rows = [f"{i * 1e-4:.6f},{values[i]:.4f}," for i in range(2_000)]
    rows[1_500] += "7"
    path = tmp_path / "late.csv"
    path.write_text("\n".join(["time,current", *rows]) + "\n", encoding="utf-8")
    with pytest.raises(CorruptFileError, match="a value follows the last column"):
        open_document(path)


@pytest.mark.parametrize("damage", [
    {50: "0.005000,100.0000"},           # one row without the delimiter
    {50: "0.005000,100.0000,7"},         # a value where the others are empty
    {50: "0.005000,100.0000,,"},         # one empty field too many
])
def test_a_table_ragged_in_any_other_way_keeps_its_refusal(tmp_path, damage):
    path = _write(tmp_path / "ragged.csv", ",", header="time,current", extra_rows=damage)
    with pytest.raises(UnsupportedFormatError, match="ragged table"):
        open_document(path)


@pytest.mark.parametrize("header, tail", [("time,current", 2), ("time", 1)])
def test_a_header_more_than_one_field_short_is_still_ragged(tmp_path, header, tail):
    path = _write(tmp_path / "short.csv", ",", header=header, tail=tail)
    with pytest.raises(UnsupportedFormatError, match="ragged table"):
        open_document(path)


def test_an_event_table_whose_rows_end_with_the_delimiter_is_still_refused(tmp_path):
    rows = [f"{i},{i * 10},{i * 10 + 4},{i * 1e-3:.3f},0.0004," for i in range(20)]
    path = tmp_path / "events.csv"
    path.write_text("\n".join(["event_id,start_idx,end_idx,t_start_s,dwell_s", *rows]) + "\n",
                    encoding="utf-8")
    with pytest.raises(UnsupportedFormatError, match="columns of an event table"):
        open_document(path)
