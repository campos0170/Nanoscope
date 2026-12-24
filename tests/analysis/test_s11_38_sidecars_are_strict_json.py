"""S11-38 -- the ``.meta.json`` beside an exported table is valid JSON.

A recording whose events all go down has an infinite polarity ratio
(``polarity_evidence.ratio = n_down / 0``). The sidecars of the event and level tables wrote it
as the bare word ``Infinity``, which R, JavaScript and ``jq`` refuse. A non-finite number is now
spelled as a project spells one, as the figure bundle's ``provenance.json`` already is. The same
holds for the sidecar of a Subpopulations report and of an exported processed trace, and for the
methods file a signal study writes beside its figures.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from nanoscope.analysis import conditioning, scoring, study_signal, subpop_report
from nanoscope.analysis import incubation_detection, manual_detection
from nanoscope.analysis import subpop_gmm
from nanoscope.analysis.detect import detect_events

FS = 100_000.0
TAG = "__nanoscope_workspace_value__"


def _downward_only() -> "tuple[pd.DataFrame, dict]":
    rng = np.random.default_rng(3)
    x = np.full(40_000, 100.0) + rng.normal(0.0, 1.5, 40_000)
    for s in range(5_000, 35_000, 8_000):
        x[s:s + 300] -= 30.0
    frame, provenance = detect_events(x, FS)
    assert len(frame) >= 3
    assert provenance["polarity_evidence"]["ratio"] == float("inf"), "precondition"
    return frame, dict(provenance)


def _strict(path: Path) -> dict:
    def refuse(word: str):
        raise ValueError(f"{path.name} holds the bare word {word}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


def test_events_and_levels_sidecars_of_a_downward_recording_parse_strictly(tmp_path):
    frame, provenance = _downward_only()
    levels = pd.DataFrame({"event_id": [0, 0], "level_idx": [0, 1], "n_levels": [2, 2],
                           "t_start_s": [0.05, 0.0515], "dwell_s": [0.0015, 0.0015],
                           "depth_pA": [30.0, 40.0]})

    events = scoring.write_events_export(frame, tmp_path / "events.csv", provenance=provenance)
    fitted = scoring.write_levels_export(levels, tmp_path / "levels.csv", provenance=provenance)

    for out in (events, fitted):
        ratio = _strict(out["meta"])["provenance"]["polarity_evidence"]["ratio"]
        assert ratio == {TAG: "float", "value": "inf"}


def test_every_non_finite_value_is_spelled_out_numpy_scalars_included(tmp_path):
    frame, provenance = _downward_only()
    provenance["polarity_evidence"] = {"ratio": np.float32("-inf"), "other": [np.nan, 1.5]}
    provenance["characterization_polarity_evidence"] = {"ratio": float("inf")}

    events = scoring.write_events_export(frame, tmp_path / "events.csv", provenance=provenance)
    training = scoring.write_training_export(
        frame, tmp_path / "training.csv", provenance=provenance)

    evidence = _strict(events["meta"])["provenance"]["polarity_evidence"]
    assert evidence == {"ratio": {TAG: "float", "value": "-inf"},
                        "other": [{TAG: "float", "value": "nan"}, 1.5]}
    contract = _strict(training["meta"])["detrend_contract"]
    assert contract["characterization_polarity_evidence"]["ratio"] == {
        TAG: "float", "value": "inf"}


def test_the_subpopulations_report_sidecar_parses_strictly(tmp_path):
    separation = subpop_gmm.Separation(
        silhouette=0.4, neg_fraction=0.1, nearer_other_fraction=0.1,
        per_subpop={0: (10, float("nan"), 0.1)}, reference_k=2, reference_silhouette=None,
        n_used=10, n_events=10, n_pcs=2, subsampled=False, reference_profile={2: 0.5})
    report = SimpleNamespace(
        meta={"gate_noise_pA": np.float32("nan"), "config": {"min_depth_sigma": float("inf")}},
        warnings=("one",), headline=lambda: "h", text=lambda: "report", tables=lambda: {},
        quantification=SimpleNamespace(separation=separation))

    written = subpop_report.write_report(report, tmp_path / "report")

    meta = _strict(written["meta"])
    assert meta["gate_noise_pA"] == {TAG: "float", "value": "nan"}
    assert meta["config"]["min_depth_sigma"] == {TAG: "float", "value": "inf"}
    assert meta["separation"]["per_subpop"]["0"] == [10, {TAG: "float", "value": "nan"}, 0.1]
    assert meta["warnings"] == ["one"]


def test_the_processed_trace_sidecar_parses_strictly(tmp_path):
    out = conditioning.write_processed_trace(
        tmp_path / "trace.csv", np.zeros(8), FS,
        params={"polarity": -1, "notch_q": float("inf")})

    meta = _strict(out["meta"])
    assert meta["params"] == {"polarity": -1, "notch_q": {TAG: "float", "value": "inf"}}
    assert meta["cal_gain"] is None


def test_the_methods_file_of_a_signal_study_parses_strictly(tmp_path):
    """A study that takes over the detections of a recording with no upward event carries
    that detection's infinite polarity ratio into its methods file."""
    from nanoscope.plot import signal_study_figures

    fs, n = 10_000.0, 60_000
    trace = np.random.default_rng(2).normal(0.0, 1.0, n).astype(np.float32)
    for start in range(3_000, 55_000, 5_000):
        trace[start:start + 60] -= 30.0
    recording = incubation_detection.PreparedRecording(
        "zn_1h", (trace - 200.0).astype(np.float32), trace, fs, n / fs,
        {"tag": "zn_1h", "event_polarity": 1},
        {"event_polarity": 1, "metadata": {"tag": "zn_1h"}})
    events = pd.DataFrame({"event_id": [0, 1], "start_idx": [3_000, 8_000],
                           "end_idx": [3_060, 8_060], "accepted": [True, True]})
    imported = manual_detection.measure_imported_events(
        recording, events, manual_detection.MeasurementSettings(),
        source_provenance={"polarity_evidence": {"ratio": float("inf")}})
    analysis = study_signal.analyze(recording, study_signal.SchmittSettings(), imported=imported)

    signal_study_figures.recording_figures(analysis, None, tmp_path)

    methods = _strict(tmp_path / "signal_zn_1h_methods.json")
    ratio = methods["imported_events"]["source_provenance"]["polarity_evidence"]["ratio"]
    assert ratio == {TAG: "float", "value": "inf"}
