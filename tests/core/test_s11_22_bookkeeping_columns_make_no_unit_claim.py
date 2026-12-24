"""S11-22: after every detection the Events table headed five of the app's own bookkeeping
columns "(units unknown)". A text, flag or sample-index column has no unit to be unknown."""
from __future__ import annotations

import pytest

from nanoscope.analysis.conditioning import SIGNAL_BASIS_COLUMN
from nanoscope.analysis.cusum import LEVEL_SCHEMA
from nanoscope.analysis.event_amplitude import AMPLITUDE_COLUMNS
from nanoscope.analysis.events import (ORIG_END_COL, ORIG_START_COL, REVIEW_COL, SCHEMA,
                                       SOURCE_COL, STUDY_REVIEW_POLICY_COL)
from nanoscope.analysis.manual_events import ManualContract, empty_manual_events
from nanoscope.analysis.measure import MEASUREMENT_SCHEMA
from nanoscope.analysis.reconcile import _assemble_frame
from nanoscope.analysis.scoring import ADDED_COLUMN
from nanoscope.core.figure_quantity_basis import (migrate_appearance_basis, quantity_witness,
                                                 read_quantity_bases)
from nanoscope.core.quantity_display import (AxisDisplayBasis, QuantityPresentation, column_entry,
                                             quantity_for, with_recording_unit)

OWN_COLUMNS = (ORIG_START_COL, ORIG_END_COL, SOURCE_COL, REVIEW_COL, ADDED_COLUMN,
               *AMPLITUDE_COLUMNS)


def _manual_columns():
    contract = ManualContract(key=(), provenance={}, calibration_fingerprint=(1.0, 0.0),
                              baseline_fingerprint=None, polarity=-1, noise_rms_pA=1.0,
                              open_pore_tau=None, votes=(-1, -1))
    return tuple(empty_manual_events(contract).df.columns)


#: What a study's review table carries besides its measurements: the settings its model run
#: stamps on every row (manual_detection.measure_candidates), the Schmitt study's event kind,
#: and the flags, identifiers and gate threshold of the acid study's candidate catalog.
STUDY_COLUMNS = tuple("study_" + name for name in (
    "detector_file", "detector_md5", "enter_thr", "exit_thr", "merge_ms", "min_event_ms",
    "min_depth_sigma", "window", "i0_mode",
    "kind",
    "polarity", "detector_match", "cusum_match", "student_match", "cusum_resistive_match",
    "cusum_event_id", "threshold_event_id", "student_event_id", "cusum_resistive_event_id",
    "threshold_resistive_event_id", "precursor_of_conductive", "fast_recovery_inside_region",
    "exit_spike", "acceptance_floor_pA"))

#: Every column a table of the app can hold: a detector's, the hand-made and the Reconciled
#: table's, the Events table's extras, the Manual tab's measurement table, a level table and
#: a study's review table.
TABLE_COLUMNS = tuple(dict.fromkeys((
    *SCHEMA, *OWN_COLUMNS, *_manual_columns(), *_assemble_frame([])[0].columns,
    *MEASUREMENT_SCHEMA, SIGNAL_BASIS_COLUMN, *LEVEL_SCHEMA, STUDY_REVIEW_POLICY_COL,
    *STUDY_COLUMNS)))


@pytest.mark.parametrize("column", TABLE_COLUMNS)
def test_no_column_of_an_app_table_says_its_unit_is_unknown(column):
    schema = MEASUREMENT_SCHEMA if column in MEASUREMENT_SCHEMA else SCHEMA
    described = with_recording_unit(quantity_for(column, schema=schema), "pA")
    _key, label, tooltip = column_entry(column, described)
    assert "units unknown" not in label
    assert "undeclared" not in tooltip


@pytest.mark.parametrize("column, label", [
    ("drawn_start_idx", "Drawn start sample (sample)"),
    ("drawn_end_idx", "Drawn end sample (sample)"),
    ("legacy_measurement_ids", "Legacy measurement IDs"),
    ("fit_json", "Edge fit record"),
    ("consensus_support", "Consensus support"),
    ("study_start_idx", "Study start sample (sample)"),
    ("study_enter_thr", "Study enter probability"),
    ("study_merge_ms", "Study merge gap (ms)"),
    ("study_min_depth_sigma", "Study minimum depth (quiet MAD sigma)"),
    ("study_acceptance_floor_pA", "Study acceptance floor (pA)"),
])
def test_a_bookkeeping_column_has_a_plain_header(column, label):
    assert column_entry(column, quantity_for(column, schema=SCHEMA))[1] == label


@pytest.mark.parametrize("column", ("level_pA", "step_pA"))
def test_a_level_current_is_named_in_the_recording_unit(column):
    described = with_recording_unit(quantity_for(column, schema=SCHEMA), "nA")
    assert column_entry(column, described)[1].endswith("(nA)")


@pytest.mark.parametrize("column", OWN_COLUMNS)
def test_an_app_column_never_says_its_units_are_unknown(column):
    _key, label, tooltip = column_entry(column, quantity_for(column, schema=SCHEMA))
    assert "units unknown" not in label
    assert "undeclared" not in tooltip


@pytest.mark.parametrize("column", ("consensus_support", "drawn_start_idx", "level_pA"))
def test_marks_made_on_a_column_before_it_was_declared_stand_as_they_were(column):
    # What a page saved while the column had no entry, and the marks typed on that axis.
    before = QuantityPresentation(column, column.replace("_", " ").capitalize(), "unknown",
                                  "", "", known=False, source="unknown")
    marks = {"min": 1.0, "max": 90000.0, "tick_major": 10000.0}
    saved = {"axes": {"bottom": dict(marks)},
             "quantity_display": quantity_witness({"bottom": AxisDisplayBasis(before)})}
    declared = {"bottom": AxisDisplayBasis(with_recording_unit(
        quantity_for(column, schema=SCHEMA), "pA"))}
    opened = migrate_appearance_basis(saved, declared)
    assert opened["axes"]["bottom"] == marks
    assert read_quantity_bases(opened["quantity_display"]) == declared


def test_a_column_the_app_does_not_know_still_says_so():
    _key, label, _tooltip = column_entry("plugin_surprise_s",
                                         quantity_for("plugin_surprise_s", schema=SCHEMA))
    assert "units unknown" in label
