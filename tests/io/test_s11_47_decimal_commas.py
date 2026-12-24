"""A trace written with decimal commas is refused as exactly that (sweep 11, S11-47).

A time,current file as a European rig writes it was refused as "an event-table export, not a
trace" (commas between columns) or "column 0 is not numeric" / "not monotonically increasing"
(tab or ';' between columns). Nothing named the decimal commas.
"""
import numpy as np
import pytest

from nanoscope.io.base import open_document
from nanoscope.io.errors import ReaderError

N = 400


def _comma(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def _write(path, sep, header, *, rows=N):
    v = 100 + np.random.default_rng(5).normal(0, 1, rows)
    body = "\n".join(f"{_comma(i * 1e-4, 4)}{sep}{_comma(v[i], 3)}" for i in range(rows))
    path.write_text(header + body + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("name, sep, header", [
    ("tab_header.txt", "\t", "time\tcurrent\n"),
    ("tab_noheader.txt", "\t", ""),
    ("tab_header.csv", "\t", "time\tcurrent\n"),
    ("semi_header.csv", ";", "time;current\n"),
    ("semi_noheader.csv", ";", ""),
    ("comma_header.csv", ",", "time,current\n"),
    ("comma_header_trailing.csv", ",", "time,current,\n"),
])
def test_the_refusal_names_the_decimal_commas(tmp_path, name, sep, header):
    path = _write(tmp_path / name, sep, header)
    if name.endswith("trailing.csv"):
        path.write_text("\n".join(
            ln if ln.endswith(",") else ln + "," for ln in
            path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    with pytest.raises(ReaderError) as exc:
        open_document(path)
    said = str(exc.value)
    assert "decimal-comma" in said and "Locale-specific number formats are not inferred" in said
    assert "event-table" not in said and "monotonically" not in said


def test_decimal_commas_in_the_signal_alone_are_named_too(tmp_path):
    path = tmp_path / "ms.csv"
    path.write_text("time;current\n" + "\n".join(f"{i};{_comma(100 + i * 0.1, 2)}"
                                                 for i in range(N)) + "\n", encoding="utf-8")
    with pytest.raises(ReaderError, match="decimal-comma"):
        open_document(path)


@pytest.mark.parametrize("name, sep", [("points.txt", "\t"), ("points.csv", ";")])
def test_a_period_decimal_file_in_those_delimiters_still_opens(tmp_path, name, sep):
    path = tmp_path / name
    path.write_text(f"time{sep}current\n" + "\n".join(
        f"{i * 1e-4:.4f}{sep}{100 + i * 0.001:.3f}" for i in range(N)) + "\n", encoding="utf-8")
    assert open_document(path).meta.n_samples == N


def test_grouped_thousands_beside_period_decimals_are_not_called_decimal_commas(tmp_path):
    path = tmp_path / "grouped.txt"
    path.write_text("time\tcurrent\n" + "\n".join(
        f"{i * 1e-4:.4f}\t1,{i:03d}" for i in range(N)) + "\n", encoding="utf-8")
    with pytest.raises(ReaderError) as exc:
        open_document(path)
    assert "decimal-comma" not in str(exc.value)
    assert "without thousands separators" in str(exc.value)
