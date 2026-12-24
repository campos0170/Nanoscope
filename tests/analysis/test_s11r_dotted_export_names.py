"""A base name with a dot ('Zn 0.5mM', 'run 2026.12.23') typed into a data export without .csv.

``Path.with_suffix`` takes the part after the last dot for an extension, so an export that named
its files with it would write 'Zn 0.5mM' and 'Zn 0.1mM' to one sidecar.
"""
import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis.background_correction import (BackgroundRecipe, background_export_paths,
                                                      correct_background, export_background)
from nanoscope.analysis.conditioning import (BASELINE_CORRECTION_ZERO_CENTERED_DISPLAY,
                                             baseline_correction_export_paths,
                                             processed_trace_export_paths,
                                             write_baseline_correction, write_processed_trace)
from nanoscope.analysis.scoring import (events_export_paths, levels_export_paths,
                                        training_export_paths, write_events_export,
                                        write_levels_export, write_training_export)
from nanoscope.plot.figures import plot_data_paths, save_plot_data

NAMES = ("Zn 0.5mM", "Zn 0.1mM", "run 2026.12.23")
EVENTS = pd.DataFrame({"start_idx": [0, 10], "end_idx": [5, 15], "dwell_s": [1e-4, 2e-4],
                       "depth_pA": [50.0, 60.0], "accepted": [True, True]})
LEVELS = pd.DataFrame({"event_id": [1, 1], "level_idx": [0, 1], "depth_pA": [30.0, 40.0],
                       "dwell_s": [1e-4, 1e-4]})
SIGNAL = np.linspace(100.0, 101.0, 50)


def _background(path):
    result = correct_background(np.ones(10), 10, BackgroundRecipe(source="recording"), units="pA",
                                reference=np.zeros(10), reference_fs=10, reference_units="pA")
    export_background(path, result)


#: export -> (the paths function the overwrite question asks, the writer)
EXPORTS = {
    "events": (events_export_paths, lambda path: write_events_export(EVENTS, path)),
    "training": (training_export_paths, lambda path: write_training_export(EVENTS, path)),
    "levels": (levels_export_paths, lambda path: write_levels_export(LEVELS, path)),
    "plot data": (plot_data_paths,
                  lambda path: save_plot_data(plot_data_paths(path)[0], EVENTS)),
    "processed trace": (processed_trace_export_paths,
                        lambda path: write_processed_trace(path, SIGNAL, 1_000.0)),
    "baseline correction": (baseline_correction_export_paths,
                            lambda path: write_baseline_correction(
                                path, SIGNAL, SIGNAL, SIGNAL - SIGNAL, 1_000.0,
                                mode=BASELINE_CORRECTION_ZERO_CENTERED_DISPLAY)),
    "background comparison": (background_export_paths, _background),
}


def _ends(export):
    return (".csv",) if export == "plot data" else (".csv", ".meta.json")


@pytest.mark.parametrize("export", sorted(EXPORTS))
def test_each_dotted_name_writes_its_own_files_and_only_the_declared_ones(tmp_path, export):
    paths, write = EXPORTS[export]
    for name in NAMES:
        write(tmp_path / name)
    declared = {p for name in NAMES for p in paths(tmp_path / name)}
    assert set(tmp_path.iterdir()) == declared
    assert {p.name for p in declared} == {name + end for name in NAMES for end in _ends(export)}


@pytest.mark.parametrize("export", sorted(EXPORTS))
def test_a_name_without_a_dot_or_ending_in_csv_keeps_its_plain_files(tmp_path, export):
    paths, _write = EXPORTS[export]
    for typed, table in (("ev", "ev.csv"), ("ev.csv", "ev.csv"),
                         ("Zn 0.5mM.csv", "Zn 0.5mM.csv")):
        got = [p.name for p in paths(tmp_path / typed)]
        stem = table[:-len(".csv")]
        assert got == [table] + [stem + end for end in _ends(export)[1:]]


def test_only_the_training_export_keeps_parquet_and_no_export_keeps_another_extension(tmp_path):
    assert training_export_paths(tmp_path / "ev.parquet")[0].name == "ev.parquet"
    for export, (paths, _write) in EXPORTS.items():
        assert paths(tmp_path / "ev.CSV")[0].name == "ev.CSV", export
        assert paths(tmp_path / "ev.txt")[0].name == "ev.txt.csv", export
        if export != "training":
            assert paths(tmp_path / "ev.parquet")[0].name == "ev.parquet.csv", export
