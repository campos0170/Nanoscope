"""Opening this app's own events export says it is an event table (sweep 11, S11-48).

The export was refused with "a time or signal column contains a value that is not a plain number.
Re-export numeric fields without thousands separators": the file has none, and re-exporting it
changes nothing. ``event_id`` (0, 1, 2 ...) passed for a time column, so the reader's own
event-table sentence was never reached.
"""
import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis.events import SCHEMA
from nanoscope.analysis.scoring import write_events_export
from nanoscope.io.base import open_document, probe_path
from nanoscope.io.errors import CorruptFileError, UnsupportedFormatError


def _events(n=9):
    values = {"int64": np.arange(n), "float64": np.linspace(0.001, 0.5, n),
              "bool": np.ones(n, dtype=bool), "string": ["pore.csv"] * n}
    return pd.DataFrame({name: pd.Series(values[dtype], dtype=dtype)
                         for name, (dtype, _unit, _text) in SCHEMA.items()})


@pytest.mark.parametrize("call", [probe_path, open_document])
@pytest.mark.parametrize("rows", [1, 9])
def test_the_events_export_is_named_as_an_event_table(tmp_path, call, rows):
    path = write_events_export(_events(rows), tmp_path / "events.csv")["data"]
    with pytest.raises(UnsupportedFormatError) as exc:
        call(path)
    said = str(exc.value)
    assert "event-table export, not a trace" in said
    assert "thousands" not in said and "ragged" not in said


def test_a_text_column_names_itself_and_gets_no_thousands_advice(tmp_path):
    path = tmp_path / "notes.csv"
    path.write_text("time,current,note\n" + "\n".join(
        f"{i * 1e-4:.4f},{100 + i},open" for i in range(50)) + "\n", encoding="utf-8")
    with pytest.raises(CorruptFileError) as exc:
        open_document(path)
    said = str(exc.value)
    assert "column 'note' holds 'open' at loaded row 1" in said
    assert "thousands" not in said and "could not convert string to float" not in said


def test_a_late_bad_value_is_located_by_its_loaded_row(tmp_path):
    rows = [f"{i * 1e-4:.4f},{100 + i}" for i in range(3_000)]
    rows[2_000] = "0.2000,n-a"
    path = tmp_path / "late.csv"
    path.write_text("time,current\n" + "\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(CorruptFileError) as exc:
        open_document(path)
    assert "column 'current' holds 'n-a' at loaded row 2,001" in str(exc.value)
