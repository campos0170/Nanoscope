"""A keyed instrument header block above a CSV's table: skipped as rows, READ as declarations.

[MEASURED] before this existed, through ``probe_path`` on this tree, on the owner's own
``FL993, cell1.csv`` (Yokogawa Xviewer, 2 channels, 5 kHz, 915,230 rows):

    UnsupportedFormatError: FL993, cell1.csv: ragged table (2 fields x2, 3 fields x990,
    4 fields x8). This looks like an event-table export, not a trace. Event tables land in v2.

An intact two-channel trace, refused as an event table and sent to wait for a feature, because
the ten-row header block above the table is not the table's width: 2 fields for
``"Model","Xviewer"``, 4 for ``BlockSize,915230,915230,`` and its trailing comma, 3 for every
data row. The user's only way in was a text editor.

These pin both halves of the fix — that the block is not counted as data (a window that counted
it would read ten rows early, silently), and that what it declares is used rather than measured
or left blank.
"""
import os

import nanoscope  # noqa: F401  -> Qt plugin-path bootstrap, per tests/conftest.py
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.core.types import ChannelKind, Provenance, SampleRange
from nanoscope.io.base import open_document, probe_path
from nanoscope.io.errors import UnsupportedFormatError

RATE_HZ = 5000.0
DT_S = 1.0 / RATE_HZ
N = 2_000
T0_S = -205.5514


def _rows(n=N, dt=DT_S, t0=T0_S):
    """The table: time, a stepped 'command', and a noisy 'signal'. Values are exact decimals so
    a shifted read shows up as a different number, not as round-off."""
    out = []
    for i in range(n):
        out.append(f"{t0 + i * dt:.6f},{0.2 if i % 500 else -0.8:.4f},{0.4 + i * 1e-5:.6f}")
    return out


def _xviewer(path, *, rows=None, hunit="s", hresolution=f"{DT_S:.6e}",
             blocksize=str(N), vunit="V", tracename='"TraceName","CH2","CH3",'):
    """A file shaped exactly like the owner's: the block, its trailing commas, its mixed
    quoting (``"Model"`` quoted on one row, ``BlockSize`` bare on the next), then the table."""
    rows = _rows() if rows is None else rows
    head = [
        '"Model","Xviewer"',
        '"BlockNumber","1"',
        tracename,
        f"BlockSize,{blocksize},{blocksize},",
        "Date,2026/10/29,2026/10/29,",
        "Time,16:16:35.860413,16:16:35.860413,",
        f"VUnit,{vunit},{vunit},",
        f"HResolution,{hresolution},{hresolution},",
        f"HOffset,{T0_S:.6e},{T0_S:.6e},",
        f"HUnit,{hunit},{hunit},",
    ]
    path.write_text("\n".join(head + rows) + "\n")
    return path


# --- the refusal this fix removes ---------------------------------------------------------------

def test_xviewer_export_is_not_refused_as_an_event_table(tmp_path):
    """THE regression. The sentence this file used to come back with named a feature that does
    not exist yet, for a file that is a trace."""
    p = _xviewer(tmp_path / "FL993, cell1.csv")
    meta = probe_path(p).meta                      # must not raise
    assert meta.n_samples == N
    assert meta.issues == ()


def test_a_real_ragged_event_table_is_still_refused(tmp_path):
    """The guard is narrowed, not weakened: a table that is ragged where the DATA is stays
    refused, and with the same sentence."""
    p = tmp_path / "Saved Data.csv"
    p.write_text("\n".join(["0.0,1.0,2.0", "0.1,1.0,2.0,3.0,4.0", "0.2,1.0", "0.3,1.0,2.0"]))
    with pytest.raises(UnsupportedFormatError, match="ragged table"):
        probe_path(p)


# --- the block is not data ----------------------------------------------------------------------

def test_samples_are_the_table_not_the_block(tmp_path):
    """Ten rows of header must not become ten samples, and must not shift the first one."""
    p = _xviewer(tmp_path / "trace.csv")
    doc = open_document(p)
    assert doc.meta.n_samples == N
    ch2 = np.asarray(doc.channels[0])
    ch3 = np.asarray(doc.channels[1])
    assert ch2[0] == pytest.approx(-0.8)           # row 0 of the TABLE, not of the file
    assert ch3[0] == pytest.approx(0.4)
    assert ch3[-1] == pytest.approx(0.4 + (N - 1) * 1e-5)
    assert doc.meta.t0_s == pytest.approx(T0_S)


def test_a_window_reads_the_same_rows_as_the_whole_file(tmp_path):
    """The silent half. A window is located by counting DATA rows; counting the block as data
    slides every window ten rows early with ``issues=()``."""
    p = _xviewer(tmp_path / "trace.csv")
    whole = np.asarray(open_document(p).channels[1])
    for start, stop in ((0, 50), (1, 51), (900, 1_000), (N - 20, N)):
        win = open_document(p, SampleRange(start, stop))
        assert np.array_equal(np.asarray(win.channels[1]), whole[start:stop]), (start, stop)
        assert win.meta.t0_s == pytest.approx(T0_S + start * DT_S)


def test_the_requested_range_is_named_against_the_real_length(tmp_path):
    """A window past the end names the recording's length — the block's rows are not part of it."""
    p = _xviewer(tmp_path / "trace.csv")
    with pytest.raises(UnsupportedFormatError, match=f"{N:,}-sample recording"):
        open_document(p, SampleRange(N + 10, N + 20))


# --- what the block declares ----------------------------------------------------------------

def test_rate_comes_from_hresolution_as_file_meta(tmp_path):
    p = _xviewer(tmp_path / "trace.csv")
    meta = probe_path(p).meta
    assert meta.sample_rate_hz == pytest.approx(RATE_HZ)
    assert meta.rate_provenance is Provenance.FILE_META


def test_blocksize_is_the_exact_count_not_an_estimate(tmp_path):
    """A declared count is not a guess, so the probe must not caveat it as one."""
    p = _xviewer(tmp_path / "trace.csv")
    meta = probe_path(p).meta
    assert meta.n_samples == N
    assert not any("estimate" in n for n in meta.notes)
    assert open_document(p).meta.n_samples == N


def test_channels_take_their_names_and_units_from_the_block(tmp_path):
    p = _xviewer(tmp_path / "trace.csv")
    channels = probe_path(p).meta.channels
    assert [c.name for c in channels] == ["CH2", "CH3"]
    assert [c.raw_units for c in channels] == ["V", "V"]
    # Volts off an ADC say what the number IS, never what it MEANS: both channels stay
    # RAW_VOLTAGE, and which one is the current is the user's to declare.
    assert all(c.kind is ChannelKind.RAW_VOLTAGE for c in channels)
    assert any("Calibration panel" in n for n in probe_path(p).meta.notes)


def test_hunit_in_milliseconds_scales_the_rate_and_the_clock(tmp_path):
    """HUnit describes the declared interval AND the time column; both are read in it."""
    rows = [f"{(T0_S + i * DT_S) * 1e3:.3f},0.2,0.4" for i in range(N)]
    p = _xviewer(tmp_path / "ms.csv", rows=rows, hunit="ms",
                 hresolution=f"{DT_S * 1e3:.6e}")
    meta = probe_path(p).meta
    assert meta.sample_rate_hz == pytest.approx(RATE_HZ)
    assert meta.rate_provenance is Provenance.FILE_META
    assert meta.t0_s == pytest.approx(T0_S)


def test_a_header_that_disagrees_with_the_column_says_so_and_still_wins(tmp_path):
    """A spliced or re-sampled export is exactly how these come apart. The instrument's own
    statement is kept — as an ABF header's Hz is — and the disagreement is reported."""
    p = _xviewer(tmp_path / "odd.csv", hresolution=f"{DT_S * 2:.6e}")
    meta = probe_path(p).meta
    assert meta.sample_rate_hz == pytest.approx(RATE_HZ / 2)
    assert any("header declares a sample interval" in i for i in meta.issues)


# --- what is NOT an instrument block ------------------------------------------------------------

def test_an_ordinary_csv_is_untouched(tmp_path):
    """No block: units stay uninferred, the kind still comes from the column name, and the rate
    is still measured off the column."""
    p = tmp_path / "plain.csv"
    p.write_text("time_s,current\n" + "\n".join(
        f"{i * DT_S:.6f},-50.0" for i in range(N)) + "\n")
    meta = probe_path(p).meta
    assert [c.raw_units for c in meta.channels] == [""]
    assert meta.channels[0].kind is ChannelKind.CURRENT
    assert meta.rate_provenance is Provenance.MEASURED


def test_a_short_keyed_preamble_is_not_a_block(tmp_path):
    """Two keyed rows are a stray header, not an instrument block — and without HResolution
    there is nothing to read from them. The file faces the guards as it always did."""
    p = tmp_path / "two.csv"
    p.write_text('"Model","Xviewer"\n"BlockNumber","1"\n'
                 + "\n".join(f"{i * DT_S:.6f},0.2,0.4" for i in range(N)) + "\n")
    with pytest.raises(UnsupportedFormatError, match="ragged table"):
        probe_path(p)


def test_a_block_without_a_sample_interval_is_not_a_block(tmp_path):
    """TraceName alone declares nothing this reader needs; the rows stay in the table and the
    file is refused as ragged, rather than ten of its rows being silently dropped."""
    p = tmp_path / "nores.csv"
    p.write_text('"Model","Xviewer"\n"BlockNumber","1"\n"TraceName","CH2","CH3",\n'
                 "Date,2026/10/29,2026/10/29,\n"
                 + "\n".join(f"{i * DT_S:.6f},0.2,0.4" for i in range(N)) + "\n")
    with pytest.raises(UnsupportedFormatError, match="ragged table"):
        probe_path(p)


def test_a_block_over_a_named_column_header_keeps_both(tmp_path):
    """An exporter may write both. The names come from the column header (the more specific
    claim), the rate still from the block, and no row is lost to either."""
    p = tmp_path / "both.csv"
    head = ['"Model","Xviewer"', '"BlockNumber","1"', '"TraceName","CH2","CH3",',
            f"BlockSize,{N},{N},", f"HResolution,{DT_S:.6e},{DT_S:.6e},", "HUnit,s,s,"]
    rows = [f"{T0_S + i * DT_S:.6f},0.2,0.4" for i in range(N)]
    p.write_text("\n".join(head + ["time_s,current,voltage"] + rows) + "\n")
    doc = open_document(p)
    assert [c.name for c in doc.meta.channels] == ["current", "voltage"]
    assert doc.meta.channels[0].kind is ChannelKind.CURRENT
    assert doc.meta.sample_rate_hz == pytest.approx(RATE_HZ)
    assert doc.meta.n_samples == N


def test_a_block_with_no_rows_under_it_is_refused(tmp_path):
    """A header and nothing else is not a recording, and must not come back as one."""
    p = _xviewer(tmp_path / "empty.csv", rows=[])
    with pytest.raises(UnsupportedFormatError, match="header block"):
        probe_path(p)
