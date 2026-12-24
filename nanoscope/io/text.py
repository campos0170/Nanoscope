from __future__ import annotations

import codecs
import csv
import re
import warnings
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.document import Document, TraceDocument
from ..core.types import (
    LOAD_CHUNK_SAMPLES,
    ChannelInfo,
    ChannelKind,
    Provenance,
    RecordingMeta,
    SampleRange,
    detect_dead,
    detect_quiet,
    kind_for_units,
    normalise_units,
)
from .base import (
    MIN_PLAUSIBLE_RATE_HZ,
    BaseReader,
    Claim,
    DowncastAudit,
    ProgressFn,
    CancelFn,
    RecordingProbe,
    declared_time_unit_note,
    filesystem_refusal,
    foreign_format_redirect,
    implausible_measured_rate_issue,
    register,
    undeclared_low_rate_issue,
    undeclared_rate_is_suspect,
)
from .contract import (
    ReaderReport,
    fallback_encoding_note,
    lossy_encoding_issue,
    rate_disagrees_issue,
    rate_interval_changes_issue,
    short_window_issue,
    window_loaded,
)
from .errors import CorruptFileError, LoadCancelled, UnsupportedFormatError
from ._clock import LoadedClockAudit

FORMAT_NAME = "Text trace"

# UNITS are never inferred from a column name (see §12.4 / [VERIFIED]: the same `time,current`
# header carries -48.83 pA (negative) in one file and +0.295 nA (positive) in another) — raw_units
# stays "" and the user sets units in the Calibration panel. KIND, however, IS taken from an explicit
# column name, exactly as the HDF5 reader maps a `/current` dataset to CURRENT: a column literally
# named "current" is the ionic-current signal regardless of its (unknown) units, and labelling it so
# is what lets event detection run on a CSV. Names that match nothing stay UNKNOWN.
_UNITS_NOTE = "Signal units are not declared in this file. Set them in the Calibration panel."

_NAME_KIND_TOKENS: tuple[tuple[tuple[str, ...], ChannelKind], ...] = (
    (("conductance", "cond"), ChannelKind.CONDUCTANCE),   # before 'current' (neither substrings the other, but explicit)
    (("current", "curr", "ionic"), ChannelKind.CURRENT),
    (("voltage", "bias", "command"), ChannelKind.VOLTAGE),
)


def _kind_from_name(name: str) -> ChannelKind:
    """Kind from an explicit signal column name (units are left unknown). Conservative: only clear
    names map; anything else is UNKNOWN so we never mislabel an arbitrary column."""
    n = (name or "").strip().lower()
    for tokens, kind in _NAME_KIND_TOKENS:
        if any(t in n for t in tokens):
            return kind
    return {"i": ChannelKind.CURRENT, "v": ChannelKind.VOLTAGE,
            "g": ChannelKind.CONDUCTANCE}.get(n, ChannelKind.UNKNOWN)


# THE ONE EXCEPTION to "units are never inferred from a column name", and a narrow one: the TIME
# column's header may name its unit — `time_ms`, `t_us`, `Time (ms)`, `time[s]`, `seconds` — and
# when it does, that is the file's own declaration, exactly as an ABF header's Hz is, and the
# column is read in that unit. [MEASURED] before this existed: a 'time_ms,current_pA' export of
# a 100 kHz recording probed and loaded as 100 Hz, Provenance.MEASURED, issues=() — the header
# said milliseconds in so many letters and nothing read it. Matching is by whole TOKEN (the
# header split on everything that is not a letter or digit), never by substring, so `ms` cannot
# be found inside `items`, a bare `time` or `timestamp` stays undeclared, and a header naming two
# units declares nothing. Nothing here touches a SIGNAL column: raw_units stays "" (see above).
_TIME_UNIT_TOKENS: dict[str, tuple[str, float]] = {
    "s": ("seconds", 1.0), "sec": ("seconds", 1.0), "secs": ("seconds", 1.0),
    "second": ("seconds", 1.0), "seconds": ("seconds", 1.0),
    "ms": ("milliseconds", 1e-3), "msec": ("milliseconds", 1e-3),
    "millisecond": ("milliseconds", 1e-3), "milliseconds": ("milliseconds", 1e-3),
    "us": ("microseconds", 1e-6), "usec": ("microseconds", 1e-6),
    "microsecond": ("microseconds", 1e-6), "microseconds": ("microseconds", 1e-6),
    "ns": ("nanoseconds", 1e-9), "nsec": ("nanoseconds", 1e-9),
    "nanosecond": ("nanoseconds", 1e-9), "nanoseconds": ("nanoseconds", 1e-9),
}
_UNIT_TOKEN_SPLIT = re.compile(r"[^0-9a-z]+")


def _time_unit_from_header(name: str) -> tuple[str, float] | None:
    """``(unit name, seconds per unit)`` declared by the time column's header, or None.

    None is "undeclared" — a bare ``time``, an unknown token, or two different units named
    at once (which is refused rather than guessed between). Both the micro sign (U+00B5) and
    Greek mu (U+03BC) spell ``u``; a header like ``Time (µs)`` is what instrument software
    writes.
    """
    n = (name or "").strip().lower().replace("\u00b5", "u").replace("\u03bc", "u")
    hits = {_TIME_UNIT_TOKENS[t] for t in _UNIT_TOKEN_SPLIT.split(n) if t in _TIME_UNIT_TOKENS}
    if len(hits) != 1:
        return None
    return next(iter(hits))

# --- THE INSTRUMENT HEADER BLOCK (Yokogawa Xviewer, and exporters shaped like it) ---------------
# A keyed preamble ABOVE the table: one row per property, the property's name in field 0 and one
# value per channel after it. It is not a column header — the table under it has no names of its
# own — and its rows are not the table's width, which is why the raggedness guard refused the whole
# file: [MEASURED] on the owner's 'FL993, cell1.csv', `ragged table (2 fields x2, 3 fields x990,
# 4 fields x8). This looks like an event-table export, not a trace. Event tables land in v2` — 2
# fields for `"Model","Xviewer"`, 4 for `BlockSize,915230,915230,` and its trailing comma, 3 for
# every one of the 915,230 data rows. An intact two-channel trace, described as an event table and
# sent to wait for a feature; the user's way out was a text editor.
#
# The block DECLARES what this reader otherwise measures or leaves blank, and that is the reason to
# read it rather than merely skip it: `HResolution` is the sample interval the instrument itself
# states (FILE_META, exactly as an ABF header's Hz is), `BlockSize` the exact row count (so the
# probe stops estimating), `HUnit` the unit the interval AND the time column are written in,
# `VUnit` the signal columns' unit, `TraceName` their names. What it cannot say is which channel
# is the ionic current: `CH2`/`CH3` are the recorder's input sockets, and `VUnit` is `V` for both
# because the amplifier's current output is volts on the wire. That one answer stays the user's,
# in Calibration ▸ "Treat this channel as".
_INSTRUMENT_KEYS: frozenset[str] = frozenset({
    "model", "blocknumber", "groupnumber", "tracename", "tracetotalnumber", "blocksize",
    "date", "time", "vunit", "vresolution", "voffset", "hresolution", "hoffset", "hunit",
    "comment",
})
#: Without BOTH of these the block declares nothing this reader needs, so it is not treated as one
#: and the file goes down the ordinary path (where its rows face the guards like any others).
_INSTRUMENT_REQUIRED: tuple[str, ...] = ("tracename", "hresolution")
#: A one- or two-row preamble is not an instrument block; it is a column header, or a stray line.
_INSTRUMENT_MIN_ROWS = 4


@dataclass(frozen=True)
class _InstrumentHeader:
    """What the keyed block above the table says. Every field is optional except what
    :data:`_INSTRUMENT_REQUIRED` demands: an exporter that omits one must cost the reader
    nothing more than the measurement it was already making."""
    lines: int                  # rows the block holds (non-blank lines: blank ones are not rows)
    names: tuple[str, ...]      # TraceName, one per SIGNAL column (the time column is unnamed)
    units: str                  # VUnit, normalised; "" unless every channel agrees
    time_unit: str | None       # HUnit, as a _TIME_UNIT_TOKENS name
    time_scale_s: float         # seconds per unit of HUnit (1.0 when undeclared)
    dt_s: float | None          # HResolution, in seconds
    t0_s: float | None          # HOffset, in seconds
    n_samples: int | None       # BlockSize (the shortest channel's)
    n_samples_max: int | None = None   # ...and the longest's


def _header_key(field: str) -> str:
    """A block row's property name, normalised. The quotes are the exporter's (`"TraceName"` on
    one row, bare `BlockSize` on the next, in ONE file), and so is the case."""
    return field.strip().strip('"').lower().replace(" ", "")


def _header_values(row: list[str]) -> list[str]:
    """A block row's values, with the exporter's trailing delimiter dropped. `TraceName,CH2,CH3,`
    names two channels, not two and a nameless third."""
    values = [f.strip().strip('"') for f in row[1:]]
    while values and values[-1] == "":
        values.pop()
    return values


def _instrument_header(rows: list[list[str]]) -> _InstrumentHeader | None:
    """The keyed block at the top of ``rows``, or ``None`` when the file does not open with one.

    Deliberately conservative, because a false positive here DELETES data rows: the leading run of
    rows whose first field is a KNOWN key and whose fields are not all numeric, accepted only when
    that run is at least :data:`_INSTRUMENT_MIN_ROWS` long and names both a channel and a sample
    interval. A data row cannot join the run (its first field is a number, not a key), and an
    ordinary one-line `time,current` header cannot either — `time` is a key, but one row is not a
    block, and nothing in it declares an interval.
    """
    block: list[list[str]] = []
    for row in rows:
        if not row or _header_key(row[0]) not in _INSTRUMENT_KEYS or _looks_numeric(row):
            break
        block.append(row)
    if len(block) < _INSTRUMENT_MIN_ROWS:
        return None
    fields: dict[str, list[str]] = {}
    for row in block:
        fields.setdefault(_header_key(row[0]), _header_values(row))
    if any(key not in fields for key in _INSTRUMENT_REQUIRED):
        return None

    def _first_float(key: str) -> float | None:
        values = fields.get(key) or []
        try:
            value = float(values[0])
        except (IndexError, ValueError):
            return None
        return value if np.isfinite(value) else None

    # HUnit scales BOTH the declared interval and the time column, which are written in the same
    # unit — so it goes through the same table a `time_ms` column header does.
    time_unit, time_scale = None, 1.0
    hunit = (fields.get("hunit") or [""])[0].strip().lower()
    hunit = hunit.replace("µ", "u").replace("μ", "u")
    if hunit in _TIME_UNIT_TOKENS:
        time_unit, time_scale = _TIME_UNIT_TOKENS[hunit]

    dt = _first_float("hresolution")
    dt_s = dt * time_scale if dt is not None and dt > 0 else None
    t0 = _first_float("hoffset")
    t0_s = t0 * time_scale if t0 is not None else None

    n_samples: int | None = None
    n_samples_max: int | None = None
    sizes: list[int] = []
    for value in fields.get("blocksize") or []:
        try:
            sizes.append(int(float(value)))
        except ValueError:
            continue
    if sizes and min(sizes) > 0:
        # The shortest channel is how many rows the TABLE has; a longer one cannot be read past it.
        n_samples = min(sizes)
        n_samples_max = max(sizes)

    units = ""
    declared = {normalise_units(v) for v in (fields.get("vunit") or []) if v.strip()}
    if len(declared) == 1:
        units = next(iter(declared))

    return _InstrumentHeader(
        lines=len(block),
        names=tuple(fields.get("tracename") or ()),
        units=units,
        time_unit=time_unit,
        time_scale_s=time_scale,
        dt_s=dt_s,
        t0_s=t0_s,
        n_samples=n_samples,
        n_samples_max=n_samples_max,
    )


# The ONE place a filename is consulted, and only when no VOLTAGE channel exists (which — since
# every text signal column is kind UNKNOWN — is always). Single match only; 0 or >1 => None.
_MV_RE = re.compile(r"([-+]?\d+(?:\.\d+)?)\s*mV", re.IGNORECASE)

# How many lines the cheap probe scan reads. Raggedness in the user's event-table exports first
# appears at row 2 (-1000 mV) and row 17 (-500 mV) — both well inside this window.
_SCAN_LINES = 1000

# The head block decoded strictly to settle the file's encoding, and the tail block read back to
# ask whether the interval measured at the START of the file still holds at its END. These are
# preliminary probe checks; load validates every timestamp, including the middle. Both are one
# seek and one read. [MEASURED] on the owner's 332 MB / 9,800,724-row
# 'nisin_fibrin_trace.csv': probe 0.9 ms -> 1.5 ms, full load unchanged at 0.83 s.
_ENCODING_PROBE_BYTES = 1 << 16
_TAIL_PROBE_BYTES = 1 << 16
_TAIL_PROBE_ROWS = 200

# Bytes per code unit, for the tail seek. A UTF-16 file has no arbitrary seek offset — landing
# between the two bytes of a code unit decodes the rest of the block as garbage — but it does have
# an ALIGNED one, and the alignment is known: the BOM is two bytes, so every code unit begins at an
# even offset. Skipping the tail for those files (which is what an encoding whitelist did) left the
# whole of guard #4 dead on the one encoding Windows instrument software writes by default —
# [MEASURED]: the C6 fixture saved as UTF-16 reported a 0.2000 s recording for a 0.6490 s one,
# 3.25x wrong, issues=(), while its byte-identical UTF-8 twin raised two loud issues.
_TAIL_UNIT_BYTES: dict[str, int] = {"utf-8": 1, "utf-8-sig": 1, "latin-1": 1, "utf-16": 2}

# What one character of the detected encoding costs on disk, for the row-count estimate. The
# str.encode() spelling matters: "utf-16" prepends a BOM to EVERY call, which would add two
# phantom bytes to every row.
_LENGTH_CODEC = {"utf-8-sig": "utf-8", "utf-16": "utf-16-le"}

# A sample interval measured at the end of the file may differ from the one at the start by this
# much before it is a different rate rather than round-off in the time column.
_INTERVAL_TOL = 1e-2
# A header's interval this close to the column's mean step is the column's interval: the same
# tolerance the loaded-clock audit (io._clock.LoadedClockAudit) allows each step.
_HEADER_TOL = 1e-3
# A step over _LONG_STEP median steps is a missing sample or a pause where such steps are few, at
# most _FEW_STEPS of all. A column whose interval is between one and two counts of its last printed
# digit also steps that long, by twice the median and never by _PAUSE_STEP medians. The limit is
# clear of one and a half medians, the longer step of a column with two to three counts to its
# interval, which round-off would otherwise put on both sides of it.
_LONG_STEP = 1.6
_PAUSE_STEP = 2.5
_FEW_STEPS = 0.01
# The whole-file duration may differ from the one the measured rate implies by this much before
# the rate is wrong for this file. Round-off over a 9.8 M-row file accumulates to ~1e-16 relative.
_SPAN_TOL = 1e-3


def _last_digit(token: str) -> float:
    """What one count of a printed number's last digit is worth: 1e-05 for "0.00012"."""
    mantissa, _, exponent = token.strip().lower().partition("e")
    return 10.0 ** (int(exponent or 0) - len(mantissa.partition(".")[2]))


def _column_step(diffs: np.ndarray, resolution: float = 0.0, digit: float = 0.0,
                 declared: float | None = None) -> tuple[float, float | None]:
    """The mean step of a time column, its pauses left out, and the one step all of them keep to.

    A column is printed to a finite number of decimals, so its steps are the two printed values
    either side of the sampled interval, and only their mean says what that interval is: the
    median is one of the two.

    A few steps far longer than the median are missing samples or pauses and are left out. They
    are kept only where keeping them is what gives the ``declared`` interval and none is more
    than one count of the last printed ``digit`` over the median: that is how a column prints
    an interval just over one count.

    The second value is what the loaded timestamps can be audited against: a step that every
    one is within the header tolerance of, give or take ``resolution`` (what the difference of
    two large time stamps cannot resolve, which the loaded-clock audit allows for too). It is
    the median where that holds of the median, as of stamps quantized to a few values around
    it, whose mean can lie further than that from one of them. It is the mean where it holds
    only of the mean, as of two printed values a little over the tolerance apart. It is None
    for a column that keeps to neither, such as a coarsely printed one, though the mean of
    that column is still its interval.
    """
    typical = float(np.median(diffs))
    regular = diffs[diffs <= _PAUSE_STEP * typical]
    core = diffs[diffs <= _LONG_STEP * typical]

    def is_declared(steps: np.ndarray) -> bool:
        return declared is not None and abs(np.mean(steps) - declared) <= _HEADER_TOL * declared

    if regular.size - core.size <= _FEW_STEPS * diffs.size:
        rounding = (regular.max() <= typical + 1.5 * digit
                    and is_declared(regular) and not is_declared(core))
        if not rounding:
            regular = core
    mean = float(np.mean(regular))
    for step in (typical, mean):
        if np.all(np.abs(regular - step) <= _HEADER_TOL * step + resolution):
            return mean, step
    return mean, None


@dataclass(frozen=True)
class _Scan:
    """Result of the cheap header scan, shared by probe() and load() so the two never disagree
    about delimiter, header presence, column layout, rate, encoding or t0."""
    delimiter: str
    has_header: bool
    preamble_lines: int             # physical rows of an instrument header block ABOVE the table
    signal_units: str               # declared by the file's header block; "" == undeclared
    ncols: int
    names: tuple[str, ...]          # per-column display names (header text, or col0/col1/...)
    t0_s: float
    sample_rate_hz: float | None       # None: the column's own units make it unreadable as one
    rate_provenance: Provenance
    time_unit: str | None           # the unit the time column's header declares, or None
    time_scale_s: float             # seconds per unit of the column as written: 1.0, 1e-3, …
    refused_rate_hz: float | None   # the measured rate the floor refused (RecordingMeta.refused_rate_hz)
    est_n_samples: int
    header_bytes: int               # bytes consumed by a header line (0 if none)
    notes: tuple[str, ...]
    issues: tuple[str, ...]
    nominal_voltage_mV: float | None
    voltage_provenance: Provenance
    encoding: str                   # what pandas must be told, NOT a guess made twice
    last_t_s: float | None          # time of the file's final row, read by one tail seek
    estimate_note: str              # probe-only: n_samples is a guess until the file is read
    trailing_fields: int = 0        # empty fields after the last column (a delimiter ends every row)
    column_step_s: float | None = None  # the column's mean step, where it is not the header's
    column_dt_s: float | None = None    # the step its loaded timestamps are audited against then
    declared_rows: tuple[int, int] | None = None   # BlockSize, shortest and longest channel


@contextmanager
def _readable(path: Path):
    """Turn "this file cannot be opened" into a sentence, like the other three readers do.

    The text reader was the only one that converted no ``OSError``: a ``.csv`` that had been
    moved, one on an unmounted share, one whose permissions were wrong and a DIRECTORY named
    ``*.csv`` all escaped as ``FileNotFoundError`` / ``PermissionError`` / ``IsADirectoryError``
    with an absolute path, straight out to the load worker's ``except Exception``. The same three
    inputs with a ``.h5`` extension already came back as a ``CorruptFileError`` with a sentence.

    The classification itself is ``io.base.filesystem_refusal``, shared with the other three
    readers rather than written a fourth time here — which is what fixes the ORDER. Catching
    ``PermissionError`` before ``IsADirectoryError`` looks equivalent and is not: opening a
    mode-000 DIRECTORY raises ``PermissionError``, so a folder was reported as a permission
    problem by this reader and as a folder by the ``.h5``/``.tdms`` ones, and the user who
    followed this dialog's advice found the same file refused with a different sentence.
    """
    try:
        yield
    except OSError as exc:
        message = filesystem_refusal(path, exc)
        if message is None:
            raise CorruptFileError(
                f"{path.name} cannot be read: {exc.strerror or exc}.") from exc
        raise CorruptFileError(message) from None


def _detect_encoding(path: Path) -> tuple[str, str | None]:
    """``(encoding, why_it_is_not_utf8)`` — settled ONCE, and used by every later read.

    The probe used to open with ``errors="replace"`` while ``pd.read_csv`` used neither an
    encoding nor a replacement policy, so the two disagreed about what the file said: a Latin-1
    CSV off Windows instrument software probed clean, with a channel named ``curr?nt`` and a
    plausible sample rate, and then failed at load with a raw codec error. Deciding here means
    the name in the Files list is the name pandas will read.

    Latin-1 as the fallback because it is total — every byte sequence decodes — so the failure
    mode becomes "a column name may have the wrong accent", never "the file will not open".
    """
    with _readable(path):
        with path.open("rb") as fh:
            head = fh.read(_ENCODING_PROBE_BYTES)
    for bom, enc in ((codecs.BOM_UTF8, "utf-8-sig"),
                     (codecs.BOM_UTF16_LE, "utf-16"),
                     (codecs.BOM_UTF16_BE, "utf-16")):
        if head.startswith(bom):
            return enc, None
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as exc:
        # A multi-byte character cut in half by the end of the probe block is not a property of
        # the file, only of where we stopped reading. A bad byte anywhere else is.
        if exc.start < max(0, len(head) - 4):
            bad = head[exc.start]
            return "latin-1", f"byte 0x{bad:02x} at offset {exc.start:,} is not valid UTF-8"
    return "utf-8", None


def _read_sample_lines(path: Path, n: int, encoding: str) -> list[tuple[str, int]]:
    """Return up to n non-blank lines as (stripped_text, raw_byte_length). Byte length includes
    the newline so it can drive a file-size row-count estimate."""
    codec = _LENGTH_CODEC.get(encoding, encoding)
    out: list[tuple[str, int]] = []
    with path.open("r", encoding=encoding, errors="replace", newline="") as fh:
        for _ in range(n):
            raw = fh.readline()
            if not raw:
                break
            stripped = raw.rstrip("\r\n")
            if stripped == "":
                continue
            out.append((stripped, len(raw.encode(codec, errors="replace"))))
    return out


def _tail_times(path: Path, encoding: str, delim: str, ncols: int) -> list[float]:
    """Column 0 of the last few complete rows, from ONE seek to the end of the file.

    This is what turns the sample rate from a statement about the first 1000 rows into a
    statement about the file. Measured on the tree as found: a CSV whose interval changes at row
    1500 reported 0.0600 s for a 0.3300 s recording — 5.5x wrong, ``issues=()`` — because the
    only rows anyone looked at were the ones before the change.

    Returns ``[]`` whenever the tail cannot be trusted (an encoding whose unit size is unknown,
    a short file already covered by the head scan, rows of the wrong width). An empty answer is
    silence, never a finding: this check may add an issue, never remove one.

    For a multi-byte encoding the seek is ALIGNED to a code-unit boundary and decoded with the
    endian-specific codec (there is no BOM in the middle of a file), which is what lets a UTF-16
    CSV be rate-checked at all.
    """
    unit = _TAIL_UNIT_BYTES.get(encoding)
    if unit is None:
        return []
    size = path.stat().st_size
    offset = max(0, size - _TAIL_PROBE_BYTES)
    codec, data_start = encoding, 0
    if unit > 1:
        with path.open("rb") as fh:
            bom = fh.read(2)
        codec = "utf-16-be" if bom == codecs.BOM_UTF16_BE else "utf-16-le"
        data_start = 2 if bom in (codecs.BOM_UTF16_BE, codecs.BOM_UTF16_LE) else 0
        offset -= (offset - data_start) % unit          # land on a code-unit boundary
        offset = max(data_start, offset)
    with path.open("rb") as fh:
        fh.seek(offset)
        blob = fh.read()
    lines = blob.decode(codec, errors="replace").splitlines()
    if offset > data_start:
        lines = lines[1:]              # line 0 is a fragment of whatever row we landed inside
    values: list[float] = []
    # Same splitter as the head scan (quotes and all): a quoted CSV whose tail rows were split
    # the naive way came out the wrong width, every row was discarded, and guard #4 fell silent
    # on the exact files the quoting fix exists for.
    for fields in _split_rows([t.strip() for t in lines], delim):
        if len(fields) != ncols:
            continue
        try:
            values.append(float(fields[0]))
        except ValueError:
            continue
    return values[-_TAIL_PROBE_ROWS:]


def _split_rows(texts: list[str], delim: str) -> list[list[str]]:
    """Lines split into fields THE WAY ``pd.read_csv`` will split them — quoting included.

    The scan used bare ``str.split(delim)`` while ``load()`` hands the file to pandas, so the
    two disagreed about what the file says for any ordinary RFC 4180 CSV, and the scan is the
    half that refuses. A header ``time,"current, pA","voltage, mV"`` — what an instrument or
    Excel writes for a column named ``current, pA`` — counted 5 fields against the data rows'
    3 and was refused as a "ragged table … This looks like an event-table export, not a trace.
    Event tables land in v2", both halves false and the user sent to wait for a feature.
    Excel's QUOTE_ALL output (``"0.000000","-119.8109","-600.0"``) made ``float()`` raise and
    was refused as "column 0 is not numeric, so it is not a time column" — of a column that is
    numeric. In the same script ``pd.read_csv`` parsed both files into 3,000 clean rows.

    ``csv.reader`` is this module's own tool (already imported for ``Sniffer``) and implements
    what pandas' C engine implements, so the guards now judge the table the loader will build.

    The ``csv.Error`` fallback is for BINARY content wearing a ``.csv`` name: ``csv.reader``
    refuses a line containing NUL, and a refusal path must not raise an exception of its own on
    the way to explaining itself. Splitting such a line naively is exactly as meaningless as it
    always was, and the raggedness guard below still refuses the file.
    """
    try:
        return list(csv.reader(texts, delimiter=delim))
    except csv.Error:
        return [t.split(delim) for t in texts]


def _detect_delimiter(path: Path, sample_text: str) -> str:
    """Sniff among comma/tab/semicolon; fall back to ',' for .csv and '\\t' for .txt."""
    try:
        return csv.Sniffer().sniff(sample_text, delimiters=",\t;").delimiter
    except csv.Error:
        return "," if path.suffix.lower() == ".csv" else "\t"


def _looks_numeric(fields: list[str]) -> bool:
    for f in fields:
        try:
            float(f)
        except ValueError:
            return False
    return bool(fields)


# A number written without a period: whole, or with a comma as its decimal mark.
_COMMA_OR_WHOLE_RE = re.compile(r"[-+]?\d+(?:,\d+)?(?:[eE][-+]?\d+)?")
_DECIMAL_COMMA_RE = re.compile(r"[-+]?\d+,\d+(?:[eE][-+]?\d+)?")
_WHOLE_RE = re.compile(r"[-+]?\d+(?:[eE][-+]?\d+)?")
# Digits with separators between them (1,234 / 1.234,5 / 1 234): what "thousands separators" means.
_SEPARATED_DIGITS_RE = re.compile(r"[-+]?\d+(?:[ ,.'\u00a0\u202f]\d+)+(?:[eE][-+]?\d+)?")
# Cells pandas reads as missing rather than as text.
_NA_STRINGS = frozenset({
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
    "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
})
# The columns that make a header an event table's (the schema this app exports).
_EVENT_TABLE_COLUMNS = frozenset({"event_id", "start_idx", "end_idx", "t_start_s", "dwell_s"})
# The end of the header-against-column sentence, taken back if the load ends with no rate.
_HEADER_RATE_USED = "; the header's rate was used"


def _decimal_comma_example(texts: list[str], rows: list[list[str]], delim: str) -> str | None:
    """A number of this table written with a decimal comma, or ``None`` when it is not such a table.

    Two shapes can be told apart from any other table. The first line is skipped as the column
    header it may be.

    * Columns split by a tab or a ';' (``0,0001;100,123``), every field a number with no period
      and at least one with a comma in it. Asked of the raw lines, because without a header the
      delimiter sniffer takes the decimal comma for the delimiter.
    * Columns split by the comma itself under a header of N names, every data row 2N whole
      numbers: each decimal comma became a column break.
    """
    for separator in ("\t", ";"):
        cells = [[f.strip() for f in row] for row in _split_rows(texts[1:], separator)]
        values = [f for row in cells for f in row if f]
        if (cells and all(len(row) > 1 for row in cells)
                and all(_COMMA_OR_WHOLE_RE.fullmatch(f) for f in values)):
            example = next((f for f in values if _DECIMAL_COMMA_RE.fullmatch(f)), None)
            if example is not None:
                return example
    if delim == "," and len(rows) > 1 and len(rows[0]) > 1 and not _looks_numeric(rows[0]):
        width = 2 * len(rows[0])
        if all(len(row) == width and all(_WHOLE_RE.fullmatch(f.strip()) for f in row)
               for row in rows[1:]):
            return f"{rows[1][0].strip()},{rows[1][1].strip()}"
    return None


def _physical_rows(path: Path, encoding: str, rows: int) -> int:
    """How many PHYSICAL lines from the top hold the first ``rows`` non-blank ones (blank lines
    are dropped as :func:`_read_sample_lines` drops them)."""
    kept = 0
    with path.open("r", encoding=encoding, errors="replace", newline="") as fh:
        for number, raw in enumerate(fh, start=1):
            if raw.rstrip("\r\n"):
                kept += 1
                if kept == rows:
                    return number
    return rows


def _voltage_from_filename(stem: str) -> tuple[float | None, Provenance]:
    matches = _MV_RE.findall(stem)
    if len(matches) == 1:
        try:
            return float(matches[0]), Provenance.FILENAME
        except ValueError:
            return None, Provenance.UNKNOWN
    return None, Provenance.UNKNOWN


def _scan(path: Path, encoding: str | None = None) -> _Scan:
    """`_scan_impl` with every filesystem failure converted to a sentence (see `_readable`).

    One wrapper rather than a guard at each of the four places this reader touches the disk
    (the encoding probe, the line read, the tail seek, two ``stat()`` calls), so a fifth cannot
    be added without it.
    """
    with _readable(path):
        # Before any text guard runs: are these bytes text at all? A binary recording renamed
        # .csv used to be described by the raggedness guard as "ragged table (1 fields x696,
        # 2 fields x153, …). This looks like an event-table export, not a trace" — a confident,
        # false description of an intact ABF, and the only one of the twelve wrong-extension
        # combinations that was not merely unhelpful but wrong. The shared redirect names what
        # the bytes really are; see io.base.foreign_format_redirect.
        renamed = foreign_format_redirect(path)
        if renamed is not None:
            raise UnsupportedFormatError(renamed)
        return _scan_impl(path, encoding)


def _scan_impl(path: Path, encoding: str | None = None) -> _Scan:
    """Cheap: reads at most _SCAN_LINES lines, one 64 KB tail block, and the file size. Enforces
    the ragged / monotonic / >=2-column guards, then derives encoding, rate and t0.

    ``encoding`` is normally settled here; ``load()`` passes one explicitly when a mid-file byte
    forced it to fall back, so the second scan reads the file the way pandas will.
    """
    why_not_utf8: str | None = None
    if encoding is None:
        encoding, why_not_utf8 = _detect_encoding(path)
    lines = _read_sample_lines(path, _SCAN_LINES, encoding)
    if not lines:
        refusal = filesystem_refusal(path)
        if refusal is not None:
            raise CorruptFileError(refusal)
        raise UnsupportedFormatError(f"{path.name}: file is empty.")

    sample_text = "\n".join(t for t, _ in lines[:50])
    delim = _detect_delimiter(path, sample_text)

    # ONE split of the sampled lines, honouring quotes, shared by every guard below — so the
    # width count, the header test and the time column all describe the same table, and it is
    # the table pandas will parse. See `_split_rows`.
    rows = _split_rows([t for t, _ in lines], delim)

    # --- the instrument header block, removed BEFORE any guard runs -------------------------
    # The guards below describe the TABLE, and these rows are not part of it; leaving them in is
    # what made the raggedness guard call a two-channel trace an event table (see
    # `_instrument_header`). The delimiter is re-sniffed on the table alone afterwards, so a
    # comma'd block cannot decide the delimiter of a tab-separated table or the reverse.
    instrument = _instrument_header(rows)
    preamble_lines = 0
    preamble_bytes = 0
    if instrument is not None:
        # PHYSICAL lines, which is what load() skips: an empty line above or inside the block is
        # not one of its rows but is one of its lines.
        preamble_lines = _physical_rows(path, encoding, instrument.lines)
        preamble_bytes = sum(b for _, b in lines[:instrument.lines])
        lines = lines[instrument.lines:]
        if len(lines) < 2:
            raise UnsupportedFormatError(
                f"{path.name}: the file is an instrument header block with "
                f"{len(lines)} data row(s) under it.")
        sample_text = "\n".join(t for t, _ in lines[:50])
        delim = _detect_delimiter(path, sample_text)
        rows = _split_rows([t for t, _ in lines], delim)

    # --- a delimiter at the END of every row is not a column --------------------------------
    # `0.0000,100.35,` splits into three fields, the last one empty, and `float('')` made the
    # FIRST DATA ROW look like a column header: the sample was lost, the channel was named
    # '100.35' and an all-NaN channel stood beside it. When EVERY sampled row ends in an empty
    # field (a column header included, so one that names its last column keeps it) the field is
    # the delimiter's, not the table's. load() reads it and drops it.
    trailing_fields = 0
    while all(len(r) > 1 and not r[-1].strip() for r in rows):
        rows = [r[:-1] for r in rows]
        trailing_fields += 1
    # The same delimiter under a column header that does not end with it: `time,current` over
    # `0.0000,100.35,`. Every data row then holds one field more than the header names, and that
    # field is empty.
    if (not trailing_fields and len(rows) > 1 and not _looks_numeric(rows[0])
            and all(len(r) == len(rows[0]) + 1 and not r[-1].strip() for r in rows[1:])):
        rows = [rows[0], *(r[:-1] for r in rows[1:])]
        trailing_fields = 1

    # Header detection: a first row whose fields are all numeric is data, not a header.
    first_fields = rows[0]
    has_header = not _looks_numeric(first_fields)

    # Two refusals that must come before the guards below, which would give a false reason.
    if has_header and _EVENT_TABLE_COLUMNS <= {f.strip() for f in first_fields}:
        raise UnsupportedFormatError(
            f"{path.name}: its header names the columns of an event table (event_id, start_idx, "
            f"dwell_s). This looks like an event-table export, not a trace. Event tables land "
            f"in v2.")
    decimal = _decimal_comma_example([t for t, _ in lines], rows, delim)
    if decimal is not None:
        raise UnsupportedFormatError(
            f"{path.name}: the numbers are written with a comma inside them ('{decimal}'), as a "
            f"decimal-comma locale writes them. Locale-specific number formats are not "
            f"inferred. Re-export with a period as the decimal mark and without thousands "
            f"separators (for example, 0.0001).")

    # The time column's own unit, if its header names one (see _time_unit_from_header — the one
    # header this reader reads a unit from). Decided HERE, before the time base is measured, so
    # every number below — t0, dt, the tail seek, and load()'s per-sample clock audit — is in
    # seconds, and probe() and load() agree through the one _Scan.
    declared = _time_unit_from_header(first_fields[0]) if has_header else None
    time_source = f"the time column '{first_fields[0].strip()}'"
    if declared is None and instrument is not None and instrument.time_unit is not None:
        # HUnit is the block's statement about the same column, and the only one on offer for a
        # table whose columns are unnamed.
        declared = (instrument.time_unit, instrument.time_scale_s)
        time_source = "the HUnit field"
    time_unit, time_scale = declared if declared is not None else (None, 1.0)

    # --- RAGGEDNESS GUARD (guard #1) --------------------------------------------------------
    widths = [len(r) for r in rows]
    width_counts = Counter(widths)
    if len(width_counts) > 1:
        summary = ", ".join(f"{w} fields x{c}" for w, c in sorted(width_counts.items()))
        raise UnsupportedFormatError(
            f"{path.name}: ragged table ({summary}). This looks like an event-table export, "
            f"not a trace. Event tables land in v2.")

    ncols = widths[0]

    # Data rows only (drop a header line) for the numeric guards below.
    data_lines = lines[1:] if has_header else lines
    data_rows = rows[1:] if has_header else rows
    if len(data_lines) < 2:
        raise UnsupportedFormatError(
            f"{path.name}: too few data rows to establish a time base ({len(data_lines)}).")

    # Column 0 as float over the sampled data rows.
    try:
        col0 = np.array([float(r[0]) for r in data_rows], dtype=np.float64)
    except (ValueError, IndexError):
        raise UnsupportedFormatError(
            f"{path.name}: column 0 is not numeric, so it is not a time column.")
    if time_scale != 1.0:
        col0 = col0 * time_scale          # the header's unit, read as seconds

    # --- MONOTONICITY GUARD (guard #2) ------------------------------------------------------
    if not np.all(np.diff(col0) > 0):
        raise UnsupportedFormatError(
            f"{path.name}: column 0 is not monotonically increasing, so it is not a time column.")

    # --- >= 2 columns (guard #3) ------------------------------------------------------------
    if ncols < 2:
        raise UnsupportedFormatError(
            f"{path.name}: only {ncols} column(s); a trace needs a time column plus at least one "
            f"signal column.")

    # --- time base --------------------------------------------------------------------------
    t0_s = float(col0[0])
    diffs = np.diff(col0)
    dt = float(np.median(diffs))
    if not (dt > 0) or not np.isfinite(dt):
        raise UnsupportedFormatError(
            f"{path.name}: could not derive a sample interval from column 0.")
    sample_rate_hz: float | None = 1.0 / dt
    rate_provenance = Provenance.MEASURED

    units_note = _UNITS_NOTE
    if instrument is not None and instrument.units:
        units_note = f"Signal units are declared in the file header as {instrument.units}."
        if kind_for_units(instrument.units) is ChannelKind.RAW_VOLTAGE:
            # The honest half of what the block says, and the half the user has to finish: the
            # instrument digitised volts, so which channel is the ionic current — and what one
            # volt of it is worth — is not in this file at all.
            units_note += (" Raw ADC volts are not picoamps: set each channel's gain and units, "
                           "and which one is the current, in the Calibration panel.")
    report = ReaderReport(notes=(units_note,))
    if why_not_utf8:
        report.note(fallback_encoding_note(encoding, why=why_not_utf8))

    # --- a rate the FILE declares beats one measured off its column -------------------------
    # The same rule the ABF reader keeps for its header's Hz, for the same reason: HResolution is
    # the instrument's own statement of the interval it sampled at, while the column is that
    # statement printed to a finite number of decimals. When they disagree it is worth saying so
    # — a stripped or spliced file is exactly how they come to — but the declaration still wins.
    # Where the column's mean step is not the header's, it is kept: every later question about
    # whether the COLUMN keeps one interval is then asked of it, not of the declaration.
    column_step: float | None = None    # the column's mean step, where it is not the header's
    column_dt: float | None = None      # what the loaded samples are audited against then
    digit = 0.0                         # one count of the column's last printed digit, seconds
    if instrument is not None and instrument.dt_s:
        declared_hz = 1.0 / instrument.dt_s
        printed = Counter(_last_digit(r[0]) for r in data_rows)
        digit = time_scale * printed.most_common(1)[0][0]
        step, kept = _column_step(diffs, resolution=2.0 * float(np.spacing(np.abs(col0).max())),
                                  digit=digit, declared=instrument.dt_s)
        near = _HEADER_TOL * instrument.dt_s
        if abs(instrument.dt_s - step) > near:
            column_step = step
            # An uneven column is asked for its median too: where only a part of it steps
            # otherwise, most of its rows still step by the header's interval, and it is the
            # column that is not uniform, which the audit of the loaded samples says.
            if kept is not None or abs(instrument.dt_s - dt) > near:
                report.issue(
                    f"the file header declares a sample interval of {instrument.dt_s:.6g} s "
                    f"({declared_hz:,.6g} Hz) and its time column steps by {step:.6g} s "
                    f"({1.0 / step:,.6g} Hz){_HEADER_RATE_USED}")
                # The audit refuses an uneven column. Against the step of most of its rows it
                # names the row where the column leaves that step, not the first one.
                column_dt = dt if kept is None else kept
        sample_rate_hz = declared_hz
        rate_provenance = Provenance.FILE_META
        dt = instrument.dt_s

    # --- IS THIS COLUMN IN SECONDS AT ALL? --------------------------------------------------
    # The same question the HDF5 reader asks of /time, for the same reason and with the same
    # answer: a time column logged in microseconds is perfectly uniform, spans exactly what its
    # own step implies, and passes every check below — so the file that is most wrong is the
    # one that looks cleanest, and the rate comes out 10^6x low with issues=(). Three cases:
    #
    # * the header DECLARED the unit (`time_ms`): the column was scaled above, the rate is a
    #   declared one and is not second-guessed (io.base.MIN_PLAUSIBLE_RATE_HZ's own rule for
    #   an ABF header's Hz), and File Info says what was read and from where;
    # * undeclared and below one sample per second: refused, not guessed (the floor);
    # * undeclared and below a kilohertz: the millisecond case the floor cannot see — [MEASURED]
    #   100 Hz, issues=(), for a 'time_ms' column before the header was read, and the same for
    #   a bare 'time' column in ms today. The rate is KEPT and the question is put to the user
    #   (io.base.SUSPECT_UNDECLARED_RATE_HZ), who can answer it in File Info.
    #
    # A rate the FILE declared (HResolution) is in the first case whether or not the block also
    # named the unit: second-guessing an instrument's own interval is precisely what the first
    # case exists to not do.
    refused_rate: float | None = None
    if time_unit is not None:
        # A rate the header declared cannot be re-read in another unit (the dialog disables
        # that choice), so what the note offers is declaring the rate.
        report.note(declared_time_unit_note(
            source=time_source, unit=time_unit, hz=sample_rate_hz,
            declare="the sample rate" if rate_provenance is Provenance.FILE_META else "the unit"))
    elif rate_provenance is Provenance.FILE_META:
        pass
    elif sample_rate_hz < MIN_PLAUSIBLE_RATE_HZ:
        report.issue(implausible_measured_rate_issue(
            source="this file's time column", dt=dt, hz=sample_rate_hz))
        refused_rate = sample_rate_hz       # kept, so a declared UNIT can re-read it
        sample_rate_hz = None
        rate_provenance = Provenance.UNKNOWN
    elif undeclared_rate_is_suspect(sample_rate_hz):
        report.issue(undeclared_low_rate_issue(
            source="this file's time column", dt=dt, hz=sample_rate_hz, header_hint=True))

    own_step = column_step or dt
    declared_rate = rate_provenance is Provenance.FILE_META
    rel_jitter = float(np.std(diffs) / own_step) if dt else 0.0
    if rel_jitter > 1e-3 and sample_rate_hz is not None:
        # Only a MEASURED rate is the column's median; a header's is not taken from the column.
        used = "" if declared_rate else "; sample rate taken as the median interval"
        report.issue(f"time column is non-uniform (std/dt = {rel_jitter:.3g}){used}")

    # --- DOES THAT RATE DESCRIBE THE WHOLE FILE? (guard #4) ----------------------------------
    # dt above is measured from the first _SCAN_LINES rows and then used as the sample rate of
    # the entire recording. One seek to the end of the file says whether that is true. Comparing
    # two directly measured intervals needs no row count, so this is exact even though the
    # probe's n_samples is still an estimate.
    # Skipped when the rate above was refused as implausible: both halves of guard #4 are
    # sentences ABOUT that rate ("the sample rate X Hz was measured from the first N rows, and
    # the rest of the file disagrees"), and a rate this reader has already refused to report is
    # not a thing to then argue with. The refusal itself is the louder statement.
    tail = _tail_times(path, encoding, delim, ncols + trailing_fields)
    if time_scale != 1.0:
        tail = [v * time_scale for v in tail]   # same unit as col0 above
    last_t: float | None = None
    if len(tail) >= 3:
        last_t = float(tail[-1])
        tail_diffs = np.diff(np.asarray(tail, dtype=np.float64))
        tail_diffs = tail_diffs[np.isfinite(tail_diffs) & (tail_diffs > 0)]
        if tail_diffs.size >= 2 and sample_rate_hz is not None:
            # A header's interval is compared mean with mean: one of the two steps a rounded
            # column prints is not its interval.
            dt_tail = (_column_step(tail_diffs, digit=digit)[0] if declared_rate
                       else float(np.median(tail_diffs)))
            if abs(dt_tail - own_step) > _INTERVAL_TOL * own_step:
                report.issue(rate_interval_changes_issue(
                    hz=sample_rate_hz, measured_over=len(data_lines), source="rows",
                    dt_head=own_step, dt_tail=dt_tail, declared=declared_rate))

    # Column names: a column header's text if present, else the instrument block's TraceName
    # (which names the SIGNAL columns only — the time column it describes has no name), else
    # positional. A block that named fewer channels than the table has columns names the ones it
    # named and leaves the rest positional; it is not a reason to refuse the file.
    if has_header:
        names = tuple(f.strip() for f in first_fields)
    elif instrument is not None and instrument.names:
        named = list(instrument.names[:max(0, ncols - 1)])
        named += [f"col{i}" for i in range(1 + len(named), ncols)]
        names = ("time", *named)
    else:
        names = tuple(f"col{i}" for i in range(ncols))

    # n_samples for the probe: BlockSize when the file states it, else
    # file_size / mean_bytes_per_data_row. load() sets exact either way.
    data_bytes = [b for _, b in (lines[1:] if has_header else lines)]
    mean_row_bytes = max(1.0, float(np.mean(data_bytes)))
    header_bytes = preamble_bytes + (lines[0][1] if has_header else 0)
    file_size = path.stat().st_size
    est_n = max(len(data_lines), int((file_size - header_bytes) / mean_row_bytes))
    # NOT in `notes`: load() knows the exact count and must not repeat a caveat that has stopped
    # being true. Kept as its own field so the two callers differ by which one adds it, not by a
    # string match on the note text. Empty when the FILE states the count: a declared number is
    # not an estimate, and saying it is would be a caveat about nothing.
    estimate_note = f"n_samples is an estimate ({est_n:,}) until the file is fully loaded."
    if instrument is not None and instrument.n_samples:
        est_n = instrument.n_samples
        estimate_note = ""

    nominal_v, v_prov = _voltage_from_filename(path.stem)

    return _Scan(
        delimiter=delim,
        has_header=has_header,
        preamble_lines=preamble_lines,
        signal_units=instrument.units if instrument is not None else "",
        ncols=ncols,
        names=names,
        t0_s=t0_s,
        sample_rate_hz=sample_rate_hz,
        rate_provenance=rate_provenance,
        time_unit=time_unit,
        time_scale_s=time_scale,
        refused_rate_hz=refused_rate,
        est_n_samples=est_n,
        header_bytes=header_bytes,
        notes=report.notes,
        issues=report.issues,
        nominal_voltage_mV=nominal_v,
        voltage_provenance=v_prov,
        encoding=encoding,
        last_t_s=last_t,
        estimate_note=estimate_note,
        trailing_fields=trailing_fields,
        column_step_s=column_step,
        column_dt_s=column_dt,
        declared_rows=((instrument.n_samples, instrument.n_samples_max)
                       if instrument is not None and instrument.n_samples else None),
    )


@register
class TextTraceReader(BaseReader):
    format_name = FORMAT_NAME
    extensions = (".csv", ".txt")

    @classmethod
    def sniff(cls, path: Path) -> Claim:
        # Text has no magic bytes; claim WEAK on extension only (never STRONG).
        return Claim.WEAK if path.suffix.lower() in cls.extensions else Claim.NO

    def _channel_infos(self, scan: _Scan, dead: dict[int, tuple[bool, str | None, bool]] | None
                       ) -> tuple[ChannelInfo, ...]:
        infos: list[ChannelInfo] = []
        for out_idx, file_col in enumerate(range(1, scan.ncols)):
            is_dead, reason, is_quiet = (dead.get(out_idx, (False, None, False)) if dead
                                         else (False, None, False))
            name = scan.names[file_col] if file_col < len(scan.names) else f"col{file_col}"
            # Units are NEVER inferred from a column NAME — but a header block that states them
            # is the file declaring them, exactly as a TDMS's are, so they are read when it does.
            # The name still decides the kind where it says one: it is the more specific claim,
            # and `VUnit,V` on a channel called `current` means raw volts of a current, not that
            # the column is a voltage.
            kind = _kind_from_name(name)
            if kind is ChannelKind.UNKNOWN and scan.signal_units:
                kind = kind_for_units(scan.signal_units)
            infos.append(ChannelInfo(
                index=out_idx,
                name=name,
                raw_units=scan.signal_units,
                kind=kind,
                is_dead=is_dead,
                dead_reason=reason,
                is_quiet=is_quiet,
            ))
        return tuple(infos)

    def probe(self) -> RecordingProbe:
        scan = _scan(self.path)
        meta = RecordingMeta(
            path=self.path,
            format_name=FORMAT_NAME,
            n_samples=scan.est_n_samples,
            sample_rate_hz=scan.sample_rate_hz,
            rate_provenance=scan.rate_provenance,
            channels=self._channel_infos(scan, dead=None),
            t0_s=scan.t0_s,
            loaded_range=None,
            nominal_voltage_mV=scan.nominal_voltage_mV,
            voltage_provenance=scan.voltage_provenance,
            notes=scan.notes + ((scan.estimate_note,) if scan.estimate_note else ()),
            issues=scan.issues,
            time_scale_s=scan.time_scale_s,
            refused_rate_hz=scan.refused_rate_hz,
        )
        return RecordingProbe(meta=meta)

    def _read_columns(self, scan: _Scan, signal_cols: list[int],
                      skiprows, nrows: int | None, est_total: int,
                      progress: ProgressFn | None, cancel: CancelFn | None,
                      header: int | None = None, start: int = 0
                      ) -> tuple[list[list[np.ndarray]], list[DowncastAudit], LoadedClockAudit]:
        """One streamed pass over the file, in the encoding ``scan`` settled on.

        ``header`` is ``0`` for a read that starts at the top of the file and ``None`` for a
        windowed one, where ``skiprows`` has already consumed the header line along with
        everything before the window (see ``_window_start``). Columns are selected positionally
        either way, so dropping the header row changes nothing about which column is which.

        Parsed at float64 and downcast to float32 HERE, not by handing pandas
        ``dtype=np.float32`` — which is what this method used to do, and which performed the
        same two steps invisibly (the C tokenizer parses doubles and casts at the end). A text
        file can spell any decimal at all, including magnitudes below float32's smallest
        subnormal that the cast flushes to exactly 0.0, so the cast is taken back from pandas
        and put through the shared audit (``io.base.DowncastAudit`` — one rule with the HDF5
        and TDMS readers, whose float64 datasets have the same hole). The returned audits are
        aligned with ``signal_cols``; the float64 exists one chunk at a time, never whole.
        """
        self._validate_rows(scan, skiprows, nrows, header, progress, cancel, est_total)
        buffers: list[list[np.ndarray]] = [[] for _ in signal_cols]
        audits: list[DowncastAudit] = [
            DowncastAudit(
                f"'{scan.names[c]}'" if c < len(scan.names) else f"col{c}",
                "decimal text")
            for c in signal_cols
        ]
        rows_read = 0
        # A column that does not step at the header's interval says nothing against itself by
        # that: it is audited against its own step. Otherwise the header's is its step.
        clock = LoadedClockAudit(
            "time column",
            1.0 / scan.column_dt_s if scan.column_dt_s else scan.sample_rate_hz, start)
        # The empty fields a trailing delimiter leaves are read (every row has them) and never
        # selected; only the real columns are parsed as numbers.
        width = scan.ncols + scan.trailing_fields
        dtype = ({i: np.float64 for i in range(scan.ncols)} if scan.trailing_fields
                 else np.float64)
        # Selecting only signal columns makes pandas silently discard extra fields in
        # malformed rows. Parse the complete row, including its clock. Explicit names and
        # index_col=False also prevent a malformed first row of a window from becoming an
        # inferred index; pandas' warning about that truncation must become a refusal.
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.ParserWarning)
            with pd.read_csv(
                self.path, sep=scan.delimiter, header=header,
                names=list(range(width)), index_col=False,
                dtype=dtype, chunksize=LOAD_CHUNK_SAMPLES,
                skiprows=skiprows, nrows=nrows, encoding=scan.encoding, engine="c",
            ) as reader:
                for chunk in reader:
                    if cancel is not None and cancel():
                        raise LoadCancelled(f"{self.path.name}: load cancelled.")
                    col0 = chunk.iloc[:, 0].to_numpy(dtype=np.float64, copy=False)
                    if scan.time_scale_s != 1.0:
                        col0 = col0 * scan.time_scale_s   # the header's unit, as in _scan
                    clock.observe(col0)
                    for j, file_col in enumerate(signal_cols):
                        src = chunk.iloc[:, file_col].to_numpy(dtype=np.float64, copy=False)
                        dst = src.astype(np.float32)
                        audits[j].observe(src, dst)
                        buffers[j].append(dst)
                    rows_read += len(chunk)
                    if progress is not None:
                        progress(0.25 + 0.75 * min(1.0, rows_read / est_total),
                                 f"Reading {self.path.name}: {rows_read:,} rows")
        return buffers, audits, clock

    def _validate_rows(self, scan: _Scan, skiprows, nrows: int | None,
                       header: int | None, progress: ProgressFn | None,
                       cancel: CancelFn | None, est_total: int) -> None:
        """Validate complete CSV records, including the first record of each parser chunk.

        pandas' C parser can truncate extra fields at chunk boundaries even without
        usecols. Its handling of short rows also conflates missing fields with numeric
        NaN. A streaming structural pass avoids both ambiguities and respects quoting.
        Only loaded rows are validated, with the same blank-row and window indexing.
        """
        if nrows == 0:
            return
        count = 0
        header_pending = header == 0
        with self.path.open("r", encoding=scan.encoding, newline="") as fh:
            remaining = islice(fh, len(skiprows) if skiprows is not None else 0, None)
            record_has_text = False

            def physical_lines():
                nonlocal record_has_text
                for line in remaining:
                    record_has_text |= bool(line.strip())
                    yield line

            try:
                for row in csv.reader(physical_lines(), delimiter=scan.delimiter, strict=True):
                    blank = not record_has_text
                    record_has_text = False
                    if blank:
                        continue
                    if header_pending:
                        header_pending = False
                        continue
                    if count % LOAD_CHUNK_SAMPLES == 0:
                        if cancel is not None and cancel():
                            raise LoadCancelled(f"{self.path.name}: load cancelled.")
                        if progress is not None:
                            progress(0.25 * min(1.0, count / est_total),
                                     f"Checking rows in {self.path.name}: {count:,}")
                    if len(row) != scan.ncols + scan.trailing_fields:
                        raise CorruptFileError(
                            f"{self.path.name}: ragged table at loaded row {count + 1:,}: "
                            f"expected {scan.ncols + scan.trailing_fields} fields but found "
                            f"{len(row)}. Re-export a rectangular time-and-signal table; no "
                            f"fields were silently discarded or filled in.")
                    if any(f.strip() for f in row[scan.ncols:]):
                        raise CorruptFileError(
                            f"{self.path.name}: ragged table at loaded row {count + 1:,}: a "
                            f"value follows the last column, where the other rows end with an "
                            f"empty field. Re-export a rectangular time-and-signal table; no "
                            f"fields were silently discarded or filled in.")
                    count += 1
                    if nrows is not None and count >= nrows:
                        break
            except csv.Error as exc:
                raise CorruptFileError(
                    f"{self.path.name}: malformed CSV near loaded row {count + 1:,} "
                    f"({exc}).") from exc

    def _not_a_number(self, scan: _Scan, skiprows, nrows: int | None,
                      header: int | None) -> str:
        """The refusal for a value the parser could not read, naming the column and the value.

        Only digits written with separators between them are told to drop thousands separators:
        for a text column (a recording's name, say) that advice cannot work.
        """
        advice = ("Re-export numeric fields without thousands separators (for example, "
                  "-500000.00). Locale-specific number formats are not inferred.")
        where = ""
        try:
            found = self._first_non_number(scan, skiprows, nrows, header)
        except (OSError, csv.Error):
            found = None            # the general sentence stands
        if found is not None:
            row, column, value = found
            where = f": column '{column}' holds {value[:60]!r} at loaded row {row:,}"
            if not _SEPARATED_DIGITS_RE.fullmatch(value.strip()):
                advice = ("A trace is a time column and numeric signal columns; nothing was "
                          "converted or dropped.")
        return (f"{self.path.name}: a time or signal column contains a value that is not a "
                f"plain number{where}. {advice}")

    def _first_non_number(self, scan: _Scan, skiprows, nrows: int | None,
                          header: int | None) -> tuple[int, str, str] | None:
        """``(loaded row, column name, value)`` of the first field the parser cannot read."""
        with self.path.open("r", encoding=scan.encoding, errors="replace", newline="") as fh:
            lines = islice(fh, len(skiprows) if skiprows is not None else 0, None)
            rows = (row for row in csv.reader(lines, delimiter=scan.delimiter)
                    if any(f.strip() for f in row))
            if header == 0:
                next(rows, None)
            for number, row in enumerate(islice(rows, nrows), start=1):
                for name, value in zip(scan.names, row[:scan.ncols]):
                    if value.strip() in _NA_STRINGS:
                        continue
                    try:
                        float(value)
                    except ValueError:
                        return number, name, value
        return None

    def _count_data_rows(self, scan: _Scan) -> int:
        """The file's exact data-row count, by one streamed counting pass.

        Exists for the zero-overlap refusal in ``load()``, which must name the recording's
        real length the way ``clamp_request`` does for the readers that know theirs up front.
        Counts non-blank lines (pandas' default ``skip_blank_lines`` does the same) minus a
        header line and minus an instrument header block, in the encoding the scan settled on.
        """
        with _readable(self.path):
            with self.path.open("r", encoding=scan.encoding, errors="replace",
                                newline="") as fh:
                total = sum(1 for number, line in enumerate(fh)
                            if number >= scan.preamble_lines and line.strip())
        return max(0, total - (1 if scan.has_header else 0))

    def _window_start(self, scan: _Scan, start: int) -> tuple[int, float | None]:
        """Where data row ``start`` really begins, and what the file's own clock says there.

        Returns ``(physical lines to skip, the time column's value at that row or None)``.

        TWO defects, one seam, because they are one mistake made twice: a window was described
        in a unit the file is not indexed in, and its clock was computed where it could be read.

        THE INDEX. ``skiprows=range(1, 1 + start)`` is applied by pandas to PHYSICAL LINES,
        before its own ``skip_blank_lines=True`` drops blanks — while the whole-file load, and
        ``_read_sample_lines``, and ``_count_data_rows``, all index the file by DATA ROW. One
        blank line after the header (what Excel and several instrument exporters write) is
        therefore enough to slide a window one row early, with ``meta.issues`` empty and
        ``meta.loaded_range`` still naming the range that was asked for. [MEASURED] on a
        5,000-row fixture whose values equal their row numbers: ``whole[2000] = 2000.0`` beside
        ``window[0] = 1999.0``, and 1997.0 with a blank every 500 rows. Adjacent windows of one
        file then no longer tile: a row is duplicated at every seam and the tail rows are lost.

        THE CLOCK. A CSV is the one format GUARANTEED to hold a real time column — guard #2
        refuses any file whose column 0 is not monotonically increasing — so the experimental
        time of the first loaded sample is a value this reader can READ, which is what the HDF5
        reader does with ``/time`` at the window's own index. It was instead computed as
        ``file_t0 + start/fs`` from a rate measured over the first 1,000 rows. On a 10 kHz CSV
        whose acquisition paused 5 s mid-file, a window at row 3,500 reported t0 = 0.350000 s
        where the file's own column 0 says 5.350000 s — 5 s of every cursor readout, event
        time, hand measurement and segment rebase, silently, while the byte-identical time base
        written as HDF5 reported the right value beside it.

        Both are answered by the same single streamed pass, which walks the file counting DATA
        rows and reads column 0 off the row it stops on. It costs one text scan of the skipped
        prefix — the same prefix ``pd.read_csv`` is about to walk anyway — and it runs only for
        ``start > 0``, so a whole-file load and a window at the top of the file are untouched.
        [MEASURED] on the owner's 332 MB / 9,554,560-row 'nisin_fibrin_trace.csv', a window at
        sample 5,000,000: the pass is 1.36 s of a 4.14 s load, and it returns the file's own
        99.99999999999999 s — byte-identical to row 5,000,000 of the file — where the old
        computed answer was right only by the accident of that file being uniform.
        """
        skip_lines = 0
        data_seen = 0
        header_pending = scan.has_header
        t_at_start: float | None = None
        with _readable(self.path):
            with self.path.open("r", encoding=scan.encoding, errors="replace",
                                newline="") as fh:
                for number, raw in enumerate(fh):
                    if number < scan.preamble_lines or raw.strip() == "":
                        # The instrument header block sits above the table (`preamble_lines` is
                        # its PHYSICAL lines, blank ones in it included); its rows are no more
                        # data rows than a column header is, and a window that counted them would
                        # start early with issues=() — the same defect this method exists to have
                        # fixed for blank lines, which are not data rows either.
                        skip_lines += 1
                        continue
                    if header_pending:
                        header_pending = False
                        skip_lines += 1
                        continue
                    if data_seen == start:
                        fields = _split_rows([raw.rstrip("\r\n")], scan.delimiter)[0]
                        try:
                            t_at_start = float(fields[0]) * scan.time_scale_s
                        except (ValueError, IndexError):
                            t_at_start = None    # caller falls back to the rate, and says so
                        break
                    data_seen += 1
                    skip_lines += 1
        return skip_lines, t_at_start

    def load(self, sample_range: SampleRange | None = None,
             progress: ProgressFn | None = None,
             cancel: CancelFn | None = None) -> Document:
        scan = _scan(self.path)
        report = ReaderReport(notes=scan.notes, issues=scan.issues)

        signal_cols = list(range(1, scan.ncols))

        # `start` is clamped at 0 only. There is no honest upper clamp here: a CSV's length is an
        # ESTIMATE until its last row is parsed, so clamping against the estimate would be
        # guessing. What the document actually holds is settled below, from what was read.
        skiprows = None
        nrows = None
        start = 0
        header = 0 if scan.has_header else None
        if scan.preamble_lines:
            # pandas counts `skiprows` in PHYSICAL lines from the top, which is exactly what the
            # block occupies; `header` keeps its meaning for the column-name row (if any) that
            # follows it. Everything below indexes by DATA row and is unaffected.
            skiprows = range(0, scan.preamble_lines)
        window_t0_read: float | None = None
        if sample_range is not None:
            start = max(0, int(sample_range.start))
            stop = max(start, int(sample_range.stop))
            nrows = stop - start
            if start > 0:
                # DATA rows, not physical lines, and the window's clock read out of the file
                # rather than computed — see `_window_start`, which answers both in one pass.
                # The header line is skipped along with everything before the window and
                # `header=None` is passed instead, because the columns are selected
                # positionally: there is nothing left for a header row to name.
                skip_lines, window_t0_read = self._window_start(scan, start)
                skiprows = range(0, skip_lines)
                header = None

        est_total = max(1, len(sample_range) if sample_range is not None else scan.est_n_samples)

        # Aligned with signal_cols; empty means nothing was read, so nothing was downcast.
        audits: list[DowncastAudit] = []
        clock = LoadedClockAudit("time column", scan.sample_rate_hz, start)
        try:
            buffers, audits, clock = self._read_columns(
                scan, signal_cols, skiprows, nrows, est_total,
                progress, cancel, header=header, start=start)
        except LoadCancelled:
            raise
        except pd.errors.EmptyDataError:
            # `skiprows` consumed every line in the file: the window starts at or past the last
            # data row. Nothing is wrong with the FILE, so this must not become the corruption
            # sentence — it is the zero-overlap case, and the refusal below names the request
            # and the recording's real length the way the other three readers do. (Reachable
            # only for a window, because the scan has already proved the file has data rows.)
            buffers = [[] for _ in signal_cols]
        except UnicodeDecodeError as exc:
            # The head decoded as UTF-8 and a byte further in did not. Re-read as Latin-1 rather
            # than refusing on the codec error alone: a codec offset is not something a user can
            # act on, and Latin-1 either recovers the file or reaches the row that is actually
            # wrong and can name it.
            where = f"byte 0x{exc.object[exc.start]:02x} at offset {exc.start:,}"
            scan = _scan(self.path, encoding="latin-1")
            report = ReaderReport(notes=scan.notes, issues=scan.issues)
            report.issue(lossy_encoding_issue(self.path.name, "UTF-8", why=where))
            report.note(fallback_encoding_note("latin-1", why="a byte past the file header"))
            if start > 0:
                # The window is re-located in the encoding pandas will now read: blank lines
                # and the value of column 0 are facts about the DECODED file, and this branch
                # has just changed which decoding that is.
                skip_lines, window_t0_read = self._window_start(scan, start)
                skiprows = range(0, skip_lines)
            try:
                buffers, audits, clock = self._read_columns(
                    scan, signal_cols, skiprows, nrows, est_total,
                    progress, cancel, header=header, start=start)
            except LoadCancelled:
                raise
            except pd.errors.EmptyDataError:
                buffers = [[] for _ in signal_cols]
            except (ValueError, OSError, UnicodeDecodeError, pd.errors.ParserError,
                    pd.errors.ParserWarning) as exc2:
                raise CorruptFileError(
                    f"{self.path.name} is not valid UTF-8 ({where}); read as Latin-1 instead, it "
                    f"then failed on the data itself: {exc2}. That row is the one to look at, "
                    f"not the encoding.") from exc2
        except (pd.errors.ParserError, pd.errors.ParserWarning) as exc:
            raise CorruptFileError(
                f"{self.path.name}: the data contains a malformed or ragged row; every row "
                f"must have {scan.ncols + scan.trailing_fields} fields. No extra fields were "
                f"discarded. ({exc})") from exc
        except ValueError as exc:
            raise CorruptFileError(
                self._not_a_number(scan, skiprows, nrows, header)) from exc
        except OSError as exc:
            raise CorruptFileError(f"{self.path.name}: {exc}") from exc

        channels: list[np.ndarray] = []
        for buf in buffers:
            if buf:
                arr = np.concatenate(buf)
            else:
                arr = np.empty(0, dtype=np.float32)
            channels.append(np.ascontiguousarray(arr, dtype=np.float32))

        n = len(channels[0]) if channels else 0
        if n == 0:
            if sample_range is not None:
                # Zero rows read past `start` from a file whose scan already saw data rows:
                # nothing is wrong with the FILE — the REQUEST outran it. This is the
                # zero-overlap boundary of the short-window case (partial overlap gets
                # `short_window_issue` below), and it happens on a project restore whose CSV
                # was re-exported shorter, or live, because the probe's n_samples is a byte
                # estimate that can overshoot the real row count. It used to fall through to
                # the corruption sentence below, which told the user their intact file failed
                # to read; the other three readers refuse the identical request through
                # `clamp_request` with the selects-nothing sentence, and two dialogs must not
                # disagree about the same condition. The exact row count is settled by one
                # cheap counting pass — bounded by `start` itself, since the read just proved
                # the file holds no rows past it.
                #
                # The gate used to be `start > 0`, which left the start == 0 boundary of the
                # same condition outside it: SampleRange(0, 0) — an empty request, which the
                # other three readers answer through `clamp_request` with exactly the sentence
                # below — fell through to "no data rows were read", corruption wording naming
                # neither the request nor the file's real length, for an intact recording. A
                # window is empty because of where it starts AND where it stops; only the
                # request can be at fault here, because the scan above already proved this file
                # has data rows.
                n_rows = self._count_data_rows(scan)
                raise UnsupportedFormatError(
                    f"{self.path.name}: the requested sample range "
                    f"[{sample_range.start:,}, {sample_range.stop:,}) selects nothing in a "
                    f"{n_rows:,}-sample recording.")
            raise CorruptFileError(f"{self.path.name}: no data rows were read.")

        # --- the exact half of guard #4 ---------------------------------------------------------
        # The row count is no longer an estimate, and the file's final timestamp came free with
        # the scan's tail seek, so "does the measured rate describe this file?" now has an exact
        # answer instead of the two-interval comparison the probe had to settle for.
        # A WINDOW that ran off the end of the file also settles the file's exact row count —
        # start + n IS the file length — so the same exact check runs there. A window that
        # stopped short of the end does not establish the whole-file span. Its own timestamps
        # are still checked individually by LoadedClockAudit, without using an estimated count.
        exact_rows: int | None = None
        if sample_range is None:
            exact_rows = n
        elif n < (int(sample_range.stop) - start):        # the read hit EOF
            exact_rows = start + n
        if (exact_rows is not None and scan.last_t_s is not None
                and scan.sample_rate_hz is not None and scan.sample_rate_hz > 0):
            # A header's rate that differs from the column was reported as that; here the
            # question is whether the COLUMN keeps the mean step its first rows have.
            dt = scan.column_step_s or 1.0 / scan.sample_rate_hz
            implied = (exact_rows - 1) * dt
            actual = float(scan.last_t_s) - scan.t0_s
            if abs(actual - implied) > max(_SPAN_TOL * abs(implied), 2.0 * dt):
                report.issue(rate_disagrees_issue(
                    hz=scan.sample_rate_hz, measured_over=min(_SCAN_LINES, exact_rows),
                    source="rows", implied_s=implied, actual_s=actual,
                    declared=scan.rate_provenance is Provenance.FILE_META))

        # The header's own row count (BlockSize) against the rows actually there. Only an exact
        # count can be compared: a window that stopped short of the end says nothing about it.
        if exact_rows is not None and scan.declared_rows is not None:
            fewest, most = scan.declared_rows
            if not fewest <= exact_rows <= most:
                declared = fewest if exact_rows < fewest else most
                report.issue(
                    f"the file header declares {declared:,} samples (BlockSize) and the file "
                    f"holds {exact_rows:,}"
                    + (f": {declared - exact_rows:,} are missing, as from a copy or an export "
                       f"that was cut short" if exact_rows < declared
                       else ": it holds more rows than its header states"))

        # The window asked for rows this file does not have. `loaded_range` is clamped to the
        # truth (that is C28's fix) and used to say nothing about it — the one place
        # `short_read_issue` belonged and was not wired. It is how a project restore behaves when
        # the CSV has been re-exported shorter since the project was saved.
        if sample_range is not None:
            asked = int(sample_range.stop) - start
            if n < asked:
                report.issue(short_window_issue(
                    self.path.name, start=start, asked=asked, got=n))

        # What the float64->float32 downcast destroyed, if anything — the shared rule's
        # sentence (see _read_columns). issue() is None for a faithful cast, which
        # ReaderReport.issue drops, so a normal file adds nothing here.
        for audit in audits:
            report.issue(audit.issue())

        report.issue(clock.issue())
        rate = scan.sample_rate_hz if clock.problem is None else None
        rate_provenance = scan.rate_provenance if rate is not None else Provenance.UNKNOWN
        issues = report.issues
        if rate is None:
            # Nothing used the header's rate after all, so the sentence must not say so.
            issues = tuple(text.removesuffix(_HEADER_RATE_USED) for text in issues)
        # A NaN at a window's first row must never poison every plotted x coordinate.
        # The issue above names the invalid timestamp, and the axis falls back to samples.
        loaded_t0 = (clock.first if clock.first is not None and np.isfinite(clock.first)
                     else 0.0)

        dead = {}
        for i, a in enumerate(channels):
            is_dead, reason = detect_dead(a)
            if (is_dead and reason is not None and reason.startswith("constant 0.0")
                    and i < len(audits) and audits[i].dead_reason() is not None):
                # The flat line is the downcast's doing, not the file's: detect_dead reads the
                # loaded float32 and its "constant 0.0" would assert a property no value in
                # the file has — same substitution the HDF5 and TDMS readers make.
                reason = audits[i].dead_reason()
            # No step is stated by a text file, so neither question is given one.
            dead[i] = (is_dead, reason, not is_dead and detect_quiet(a))

        meta = RecordingMeta(
            path=self.path,
            format_name=FORMAT_NAME,
            n_samples=n,
            sample_rate_hz=rate,
            rate_provenance=rate_provenance,
            channels=self._channel_infos(scan, dead=dead),
            # Always the first loaded timestamp; invalid clocks are disclosed and their
            # rate is unavailable, so a fabricated seconds axis cannot reach analysis.
            t0_s=loaded_t0,
            loaded_range=window_loaded(sample_range, start, n),
            nominal_voltage_mV=scan.nominal_voltage_mV,
            voltage_provenance=scan.voltage_provenance,
            notes=report.notes,
            issues=issues,
            time_scale_s=scan.time_scale_s,
            refused_rate_hz=scan.refused_rate_hz,
        )
        document = TraceDocument(meta=meta, channels=tuple(channels))
        if progress is not None:
            progress(1.0, f"Loaded {self.path.name}")
        return document
