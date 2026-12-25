"""A table detected with Normalize on names the scale it is on, and keeps the recording's dI/I0.

Normalize subtracts a location and divides by a scale, and both detectors measure the trace it
leaves. The depths came out as multiples of the noise and were called pA everywhere, and dI/I0 was
divided by the baseline's distance from the middle of the scale instead of from zero current. A run now carries where zero
current went (``zero_level``): dI/I0 is counted from there, and every number that is on the scale
says which scale it is. With Normalize off nothing changes.

Synthetic traces only.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis import baseline as baseline_module, detector_tuning, subpop_report as SR
from nanoscope.analysis.baseline import (
    BaselineConfig, characterisation_baseline, measured_polarity, quoted_scale, scale_in_use,
)
from nanoscope.analysis.baseline_probe import probe_and_propose, proposal_summary
from nanoscope.analysis.context import SimpleAnalysisContext
from nanoscope.analysis.cusum import fit_event_levels
from nanoscope.analysis.detect import DirectionUnclearError
from nanoscope.analysis.event_statistics import event_statistics_frame
from nanoscope.analysis.events import EventSet, frac_depth_note
from nanoscope.analysis.modules import (
    DetectCusum, DetectSchmitt, conditioned_with_zero, depth_floor_from_provenance,
    detection_signal, fit_depth, normalized_units_warning, preprocess_for_detection,
)
from nanoscope.analysis.reconcile import ReconcileConfig, reconcile_detections
from nanoscope.analysis.remeasure import remeasure_events
from nanoscope.analysis.scoring import (
    write_events_export, write_levels_export, write_training_export,
)
from nanoscope.analysis.truth import SynthRecording, recovery_map
from nanoscope.core.analysis import AnalysisResult
from nanoscope.core.document import CalibratedChannel
from nanoscope.core.quantity_display import (
    normalized_unit, shared_unit, table_unit,
)
from nanoscope.core.sources import keeps_ratio
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta

FS = 50_000.0
N = 150_000
OPEN, DEPTH, NOISE = 1000.0, 300.0, 8.0
MODULES = {"schmitt": DetectSchmitt, "cusum": DetectCusum}
#: mode, the unit it gives a table's currents, and whether the ratio survives it untouched.
MODES = [("zscore", "σ", True), ("robust", "noise σ", True), ("minmax", "fraction of span", True),
         ("model_input", "model input", False)]
UNIT = {mode: unit for mode, unit, _ in MODES}


def _pore(sign: int = 1, depth: float = DEPTH) -> np.ndarray:
    """A pore of 1000 pA at either voltage with 40 blockades of 3 ms, 30 % deep."""
    rng = np.random.default_rng(3)
    x = OPEN + rng.normal(0.0, NOISE, N)
    for i in range(40):
        start = 2_000 + i * 3_600 + int(rng.integers(0, 1_500))
        x[start:start + 150] -= depth
    return np.ascontiguousarray(sign * x, dtype=np.float32)


def _params(mode: str | None, **more) -> dict:
    out = {"min_dwell_s": 1e-3, **more}
    if mode is not None:
        out.update(normalize_enabled=True, normalize_mode=mode)
    return out


def _run(x, mode: str | None = None, detector: str = "schmitt", **more) -> AnalysisResult:
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    channel = CalibratedChannel(info=info, data=x, units="pA", sample_rate_hz=FS, t0_s=0.0)
    meta = RecordingMeta(path=Path("pore.dat"), format_name="synthetic", n_samples=int(x.size),
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, channels=(info,),
                         t0_s=0.0)
    return MODULES[detector]().run(
        SimpleAnalysisContext(channel=channel, meta=meta, params=_params(mode, **more)))


def _levels(x, events) -> pd.DataFrame:
    prov = events.provenance
    signal = detection_signal(x, FS, prov)
    baseline = characterisation_baseline(signal, FS, polarity=prov["polarity"]).baseline
    return fit_event_levels(signal, FS, events.df, baseline=baseline, polarity=prov["polarity"],
                            provenance=prov)


def _older(prov: dict) -> dict:
    """The stamp of a table normalized by a version that did not carry the zero."""
    return {key: value for key, value in prov.items() if key != "zero_level"}


# ================================================================================================
# where zero current goes, and the ratio counted from it
# ================================================================================================
@pytest.mark.parametrize("mode", list(UNIT))
@pytest.mark.parametrize("sign", (1, -1))
def test_the_zero_is_where_the_rescale_puts_it(mode, sign):
    x = _pore(sign)
    y, zero = conditioned_with_zero(x, FS, _params(mode))
    # Normalize is y = (x - location) / scale: read the scale off two samples the clip left alone.
    i, j = np.argsort(np.abs(y))[[0, N // 2]]
    scale = (float(x[i]) - float(x[j])) / (float(y[i]) - float(y[j]))
    assert zero == pytest.approx(float(y[i]) - float(x[i]) / scale, rel=1e-3)
    np.testing.assert_array_equal(y, preprocess_for_detection(x, FS, _params(mode)))


def test_without_normalize_zero_stays_zero():
    x = _pore()
    y, zero = conditioned_with_zero(x, FS, _params(None))
    assert zero == 0.0
    np.testing.assert_array_equal(y, x)


@pytest.mark.parametrize("highpass", (False, True), ids=("", "highpass"))
@pytest.mark.parametrize("sign", (1, -1), ids=("positive", "negative"))
@pytest.mark.parametrize("detector", list(MODULES))
def test_dI_over_I0_is_the_recordings_own(detector, sign, highpass):
    x = _pore(sign)
    more = {"hp_enabled": True, "hp_cutoff_hz": 5.0} if highpass else {}
    plain = _run(x, None, detector, **more).payload
    ratio = plain.df["frac_depth"].to_numpy()
    assert np.median(ratio) == pytest.approx(DEPTH / OPEN, rel=0.02)
    for mode, _unit, exact in MODES:
        events = _run(x, mode, detector, **more).payload
        got = events.df["frac_depth"].to_numpy()
        assert len(got) == len(ratio) == 40
        if exact:
            np.testing.assert_allclose(got, ratio, rtol=2e-3, err_msg=mode)
        else:                              # the clip can only cut a depth short
            assert np.all((got > 0) & (got <= ratio * 1.002)), mode


def test_the_ratio_of_a_levels_table_is_counted_from_the_same_zero():
    x = _pore()
    got = {}
    for mode in (None, "robust"):
        got[mode] = float(_levels(x, _run(x, mode, "cusum").payload)["frac_depth"].median())
    assert got["robust"] == pytest.approx(got[None], rel=5e-3)


@pytest.mark.parametrize("detector", list(MODULES))
def test_the_run_states_the_zero_even_where_it_did_not_move(detector):
    x = _pore() - np.float32(OPEN)                 # a trace whose middle is zero already
    prov = _run(x, "zscore", detector, polarity=-1).payload.provenance
    assert prov["zero_level"] == pytest.approx(0.0, abs=1.0) and keeps_ratio(prov)
    prov = _run(x, None, detector, polarity=-1).payload.provenance
    assert "zero_level" not in prov


# ================================================================================================
# the direction, which zero current helps to tell
# ================================================================================================
def _long_pore(step: float, share: float, dwell_s: float) -> np.ndarray:
    """12 s of a pore at 1000 pA whose events move the current by ``step`` for ``share`` of the time."""
    rng = np.random.default_rng(4)
    n, dwell = int(12 * FS), int(dwell_s * FS)
    x = OPEN + rng.normal(0.0, NOISE, n)
    period = dwell / share
    for i in range(int((n - 2_000) / period)):
        start = 1_000 + int(i * period) + int(rng.integers(0, int((period - dwell) * 0.6)))
        x[start:start + dwell] += step
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.mark.parametrize("step, share", [(-DEPTH, 0.46), (DEPTH, 0.49)],
                         ids=["blocked for 46 %", "blocked for 51 %"])
@pytest.mark.parametrize("mode", [None, *UNIT])
def test_blockades_for_half_of_the_time_are_told_by_the_zero(mode, step, share):
    """Taken for 0 on the scale, where the open pore is, zero turned these readings."""
    x = _long_pore(step, share, 0.005)
    y, zero = conditioned_with_zero(x, FS, _params(mode))
    assert int(measured_polarity(y, FS, zero=zero)) == -1
    assert probe_and_propose(y, FS, zero=zero).probe.polarity == -1
    study = detector_tuning._Study(
        SynthRecording(data=y, sample_rate_hz=FS, polarity=None, zero_level=zero),
        detector_tuning.TuningRequest(detector_tuning.SCHMITT, {}), None)
    study.vote_direction([y])
    assert study.polarity == -1
    for detector in MODULES:
        assert _run(x, mode, detector).payload.provenance["polarity"] == -1


@pytest.mark.parametrize("detector", list(MODULES))
def test_a_recording_that_reads_both_ways_is_asked_about_on_every_scale(detector):
    x = _long_pore(DEPTH, 0.2, 0.15)
    asked = set()
    for mode in (None, *UNIT):
        with pytest.raises(DirectionUnclearError) as stopped:
            _run(x, mode, detector)
        asked.add(str(stopped.value))
    assert len(asked) == 1 and "further from zero than the level it is on most" in asked.pop()


# ================================================================================================
# the unit
# ================================================================================================
def test_each_mode_has_a_short_unit():
    for mode, unit, _ in MODES:
        prov = {"normalize_enabled": True, "normalize_mode": mode, "units": "pA"}
        assert normalized_unit(prov) == table_unit(prov) == unit
    assert normalized_unit({"units": "nA"}) == "" and table_unit({"units": "nA"}) == "nA"
    assert normalized_unit(None) == "" and table_unit(None) is None
    # Stamped by a version that wrote no mode: the z-score was the only one.
    assert normalized_unit({"normalize_enabled": True}) == "σ"


def test_several_tables_share_a_unit_only_where_it_is_one():
    assert shared_unit(["", ""]) is None and shared_unit([]) is None
    assert shared_unit(["σ", "σ"]) == "σ"
    assert shared_unit(["σ", ""]) == shared_unit(["σ", "noise σ"]) == "mixed units"


@pytest.mark.parametrize("mode", list(UNIT))
def test_the_notice_names_the_scale_and_what_dI_over_I0_is(mode):
    result = _run(_pore(), mode)
    said = [w for w in result.warnings if "DIMENSIONLESS" in w]
    assert len(said) == 1
    assert f"“{UNIT[mode]}”" in said[0]
    assert "measured from where Normalize put zero current" in said[0]
    assert ("lower bound" in said[0]) == (mode == "model_input")
    assert "middle of that scale" not in said[0]
    assert keeps_ratio(result.payload.provenance) == (mode != "model_input")
    assert not keeps_ratio(_older(result.payload.provenance))
    older = normalized_units_warning(_older(result.payload.provenance))
    assert "divided by the baseline's distance from the middle of that scale" in older
    assert "Detect again" in older


def test_without_normalize_no_notice_mentions_a_scale():
    assert not [w for w in _run(_pore()).warnings if "DIMENSIONLESS" in w]


# ================================================================================================
# the sentences about the baseline
# ================================================================================================
#: Runs whose baseline prints levels: two levels in evidence, long states, and a drift.
def _two_levels(drift: float = 0.0, share: float = 0.4) -> np.ndarray:
    rng = np.random.default_rng(1)
    n = int(8 * FS)
    x = 150.0 + rng.normal(0.0, 3.0, n) + drift * np.sin(2 * np.pi * np.arange(n) / FS / 0.9)
    for t in np.arange(0.1, 7.7, 0.08 / share):
        x[int(t * FS):int((t + 0.08) * FS)] -= 45.0
    return np.ascontiguousarray(x, dtype=np.float32)


def _baseline_sentences(prov: dict) -> list[str]:
    checks = [c["message"] for c in prov["baseline_health"]["checks"]]
    return checks + list(prov["baseline_warnings"])


#: The past evidence these sentences quote is in pA, and it is in the source as it is printed.
_SOURCE = re.sub(r'"\s*\n\s*f?"', "", Path(baseline_module.__file__).read_text(encoding="utf-8"))


def _measured_in_pA(text: str) -> list[str]:
    return [quoted for quoted in re.findall(r"\S+ \S*\d\S* pA", text) if quoted not in _SOURCE]


@pytest.mark.parametrize("highpass", (False, True), ids=("", "highpass"))
@pytest.mark.parametrize("detector", list(MODULES))
@pytest.mark.parametrize("trace", [_two_levels(), _two_levels(60.0), _two_levels(share=0.2)],
                         ids=("two levels", "drift", "states"))
def test_the_baselines_own_numbers_are_on_the_scale_of_the_trace(trace, detector, highpass):
    more = {"hp_enabled": highpass, "hp_cutoff_hz": 5.0}
    plain = _baseline_sentences(_run(trace, None, detector, **more).payload.provenance)
    assert any(_measured_in_pA(text) for text in plain)
    assert not any("σ" in text for text in plain)
    robust = _baseline_sentences(_run(trace, "robust", detector, **more).payload.provenance)
    assert any(re.search(r"\d noise σ", text) for text in robust)
    assert not [quoted for text in robust for quoted in _measured_in_pA(text)]


def test_the_two_readings_of_a_depth_are_the_ones_of_the_recording():
    """The advisory for a pore with two levels gives dI/I0 against each of them."""
    read = {}
    for mode in (None, "zscore", "robust"):
        prov = _run(_two_levels(), mode).payload.provenance
        text = next(w for w in prov["baseline_warnings"] if "NOT CERTIFIED" in w)
        read[mode] = [float(v) for v in re.findall(r"\b0\.\d{3}\b", text.split("dI/I0 reads")[1])[:2]]
    assert len(read[None]) == 2 and read[None][0] == pytest.approx(45 / 150, abs=0.01)
    for mode in ("zscore", "robust"):
        assert read[mode] == pytest.approx(read[None], abs=0.003)


def test_a_run_leaves_no_scale_behind():
    _run(_pore(), "robust")
    assert scale_in_use() == ("pA", 0.0)
    with pytest.raises(ValueError):
        _run(np.full(N, 5.0, dtype=np.float32), "robust")
    assert scale_in_use() == ("pA", 0.0)


def test_remeasure_describes_the_baseline_on_the_tables_scale():
    x = _two_levels()
    for mode, unit in ((None, "pA"), ("robust", "noise σ")):
        events = _run(x, mode).payload
        signal = detection_signal(x, FS, events.provenance)
        done = remeasure_events(events, signal, FS, config=BaselineConfig(rough_s=1.5, base_s=0.4))
        text = next(w for w in done.events.provenance["baseline_warnings"] if "NOT CERTIFIED" in w)
        assert re.search(r"the tracked one at -?[\d.]+ (.+?), which holds", text).group(1) == unit
        assert text in done.comparison.warnings
        ratio = done.events.df["frac_depth"].median()
        assert ratio == pytest.approx(45 / 150, abs=0.02)


def test_a_baseline_that_moves_is_counted_on_every_scale():
    """The limit was 10 of whatever the table is in: on the noise's scale 0 of 40 events moved and
    the report called re-measuring safe."""
    x = _pore()
    t = np.arange(N) / FS
    swing = (t > 1.0) & (t < 2.0)
    x = x + np.where(swing, 60.0 * np.sin(4 * np.pi * t), 0.0).astype(np.float32)
    moved = {}
    for mode in (None, *UNIT):
        events = _run(x, mode, polarity=-1).payload
        report = remeasure_events(events, detection_signal(x, FS, events.provenance), FS,
                                  config=BaselineConfig(base_s=0.4)).comparison
        moved[mode] = report.n_baseline_moved / report.n_events
        assert report.changed and "re-measuring is safe" not in report.summary()
    assert 0.1 < moved[None] < 0.5
    for mode in UNIT:
        assert moved[mode] == pytest.approx(moved[None], abs=0.1), mode


@pytest.mark.parametrize("mode", list(UNIT))
def test_a_sentence_gives_enough_figures_on_a_small_scale(mode):
    """45 pA of 150 is 0.2 of the span: to one decimal both levels read the same."""
    x = _two_levels()
    prov = _run(x, mode).payload.provenance
    text = next(w for w in prov["baseline_warnings"] if "NOT CERTIFIED" in w)
    unit = re.escape(UNIT[mode])
    here, other = (float(re.search(pattern % unit, text).group(1)) for pattern in
                   (r"the tracked one at (\S+) %s", r"and another at (\S+) %s"))
    y, _ = conditioned_with_zero(x, FS, _params(mode))
    assert abs(here - other) == pytest.approx(
        np.median(y[x > 140]) - np.median(y[x < 115]), rel=0.03)


def test_the_window_proposal_names_the_noises_unit():
    x = _pore()
    assert dict(proposal_summary(probe_and_propose(x, FS), FS))[
        "Noise (robust sigma)"].endswith(" pA")
    y, zero = conditioned_with_zero(x, FS, _params("robust"))
    with quoted_scale("noise σ", zero):
        proposal = probe_and_propose(y, FS, zero=zero)
    assert dict(proposal_summary(proposal, FS))["Noise (robust sigma)"].endswith(" noise σ")


# ================================================================================================
# what is measured and written from a table
# ================================================================================================
@pytest.mark.parametrize("mode", [None, "zscore", "robust", "minmax", "model_input"])
def test_exported_tables_state_the_unit_of_their_currents(mode, tmp_path):
    x = _pore()
    events = _run(x, mode, "cusum").payload
    unit = "pA" if mode is None else UNIT[mode]
    prov = dict(events.provenance)
    write_events_export(events.df, tmp_path / "events.csv", provenance=prov, detector="cusum")
    levels = _levels(x, events)
    write_levels_export(levels, tmp_path / "levels.csv", provenance=prov, detector="cusum")
    write_training_export(events.df, tmp_path / "training.csv", provenance=prov,
                          detector="cusum", include_all=True)
    sidecars = sorted(tmp_path.glob("*.json"))
    assert len(sidecars) == 3
    for path in sidecars:
        assert json.loads(path.read_text(encoding="utf-8"))["units"] == unit, path.name
    assert prov["units"] == "pA"                       # the channel's own unit stays on record
    assert "depth_pA" in pd.read_csv(tmp_path / "events.csv", comment="#").columns


def test_event_statistics_are_on_the_tables_scale():
    x = _pore()
    got = {}
    for mode, unit in ((None, "pA"), ("robust", "noise σ")):
        events = _run(x, mode).payload
        frame, skipped = event_statistics_frame(
            events.df, detection_signal(x, FS, events.provenance), FS,
            provenance=events.provenance, table_name="Schmitt", units="pA", recording="pore.dat",
            doc_key="d", channel_name="current", channel_index=0)
        assert not skipped and set(frame["units"]) == {unit}
        got[mode] = frame
        np.testing.assert_allclose(frame["frac_amplitude"], events.df["frac_depth"], rtol=2e-2)
    np.testing.assert_allclose(got["robust"]["frac_amplitude"], got[None]["frac_amplitude"],
                               rtol=2e-3)


def test_the_depth_floor_is_on_the_scale_of_the_column():
    x = _pore()
    floors = {}
    for mode in (None, "zscore", "robust"):
        events = _run(x, mode).payload
        prov, rows = events.provenance, events.df
        floors[mode] = depth_floor_from_provenance(
            prov, column="frac_depth", baseline_pA=rows["baseline_pA"].to_numpy())
        assert np.all(rows["frac_depth"] > floors[mode])
        assert depth_floor_from_provenance(prov, column="depth_pA") == prov["threshold_out_pA"]
    assert floors["zscore"] == pytest.approx(floors[None], rel=5e-3)
    assert floors["robust"] == pytest.approx(floors[None], rel=5e-3)


def test_the_subpopulation_report_names_the_scale_and_keeps_the_fraction():
    rng = np.random.default_rng(8)
    x = OPEN + rng.normal(0.0, NOISE, 260_000)
    for i, start in enumerate(range(3_000, 256_000, 3_200)):
        x[start:start + 60 + 5 * (i % 7)] -= 200.0 + 25.0 * (i % 5)
    x = np.ascontiguousarray(x, dtype=np.float32)
    config = SR.SubpopConfig(k_grid=(1, 2), n_splits=2, n_boot=0, with_tsne=False)
    said, fraction = {}, {}
    for mode in (None, "robust"):
        events = _run(x, mode).payload
        trace = detection_signal(x, FS, events.provenance)
        table, _gate = SR.feature_table(trace, x, FS, events.accepted, config=config)
        fraction[mode] = float(table["f_sust"].median())
        report = SR.run_subpopulations(trace, x, FS, events.accepted, recording="pore",
                                       config=config)
        said[mode] = re.findall(r"event-excluded (?:baseline|noise) +: \S+ (.+?)(?: \(|$)",
                                report.text(), re.MULTILINE)
    assert said == {None: ["pA", "pA"], "robust": ["noise σ", "noise σ"]}
    assert fraction["robust"] == pytest.approx(fraction[None], rel=5e-3)


def test_the_recovery_map_measures_a_normalized_recording_as_it_does_the_plain_one():
    """It planted fractions of a baseline near zero, and read 0 % in every cell."""
    x = _pore()
    maps = {}
    for mode in (None, "zscore", "robust", "minmax"):
        data, zero = conditioned_with_zero(x, FS, _params(mode))
        maps[mode] = recovery_map(
            SynthRecording(data=data, sample_rate_hz=FS, polarity=-1, zero_level=zero),
            dwell_grid=[1e-3, 3e-3], depth_grid=[0.02, 0.3], n_per_cell=30)
    plain = maps.pop(None)
    assert plain["efficiency"].min() < 0.2 and plain["efficiency"].max() >= 0.95
    for mode, found in maps.items():
        np.testing.assert_allclose(found["efficiency"], plain["efficiency"], atol=0.05, err_msg=mode)
        np.testing.assert_allclose(found["depth_bias"], plain["depth_bias"], atol=0.01, err_msg=mode)


# ================================================================================================
# several detectors in one table
# ================================================================================================
def _merge(*results: AnalysisResult):
    return reconcile_detections(results, config=ReconcileConfig()).result.payload


def test_a_merged_table_stays_on_the_scale_of_its_sources():
    x = _pore()
    merged = _merge(_run(x, "robust", "schmitt"), _run(x, "robust", "cusum"))
    assert table_unit(merged.provenance) == "noise σ" and keeps_ratio(merged.provenance)
    merged = _merge(_run(x, None, "schmitt"), _run(x, None, "cusum"))
    assert table_unit(merged.provenance) == "pA"
    assert not [key for key in merged.provenance if key.startswith("normalize") or key == "zero_level"]


def test_tables_on_different_scales_do_not_merge():
    x = _pore()
    with pytest.raises(ValueError, match="different scales.*noise σ.*Normalize"):
        _merge(_run(x, "robust", "schmitt"), _run(x, None, "cusum"))
    with pytest.raises(ValueError, match="different scales.*noise σ"):
        _merge(_run(x, "robust", "schmitt"), _run(x, "zscore", "cusum"))
    # The same mode after a different chain divides by another noise.
    with pytest.raises(ValueError, match="same Signal Conditioning settings"):
        _merge(_run(x, "robust", "schmitt"),
               _run(x, "robust", "cusum", median_enabled=True, median_window_s=1e-4))


def test_a_table_normalized_by_an_older_version_does_not_merge_with_a_new_one():
    """Its dI/I0 was divided by a baseline near zero: 1385 stood beside 0.30."""
    x = _pore()
    new, old = _run(x, "robust", "schmitt"), _run(x, "robust", "cusum")
    events = old.payload
    old = replace(old, payload=EventSet(events.df, _older(events.provenance)))
    with pytest.raises(ValueError, match="detect.cusum was detected .* earlier version.*Rerun it"):
        _merge(new, old)


def test_the_ratio_of_an_older_table_is_not_explained_as_an_enhancement():
    """It divided by the baseline's distance from the middle of the scale: far above 1 on an
    ordinary blockade, which the app explained as a pore that conducts more during its events."""
    x = _pore()
    plain, events = _run(x, None).payload, _run(x, "robust").payload
    prov = _older(events.provenance)
    df = events.df.assign(frac_depth=events.df["depth_pA"] / events.df["baseline_pA"].abs())
    median = float(df["frac_depth"].median())
    assert median > 1
    said = frac_depth_note(median, prov)
    assert "detected with Normalize on by an earlier version" in said and "GREW" not in said
    assert frac_depth_note(0.3, prov) == ""
    for current in (plain.provenance, events.provenance, None):
        assert frac_depth_note(2.36, current) == frac_depth_note(2.36) and "GREW" in frac_depth_note(2.36)

    again = BaselineConfig(base_s=0.4)
    report = remeasure_events(EventSet(df, prov), detection_signal(x, FS, prov), FS,
                              config=again).comparison
    assert np.all(np.isnan(report.new_frac_depth))
    assert report.n_frac_depth_gt1 == 0 and "frac_depth > 1" not in report.summary()
    report = remeasure_events(events, detection_signal(x, FS, events.provenance), FS,
                              config=again).comparison
    assert np.median(report.new_frac_depth) == pytest.approx(DEPTH / OPEN, rel=0.02)


def test_a_fit_of_the_depths_raises_no_floor_alarm_with_normalize_on():
    x = _pore()
    floors = {}
    for mode in (None, "robust"):
        result = _run(x, mode)
        fit = fit_depth(result.payload, doc_id=result.doc_id, channel=0, n_boot=0)
        assert not [w for w in fit.warnings if "floor" in w.lower()]
        floors[mode] = fit.payload.meta["depth_floor"]
    assert floors["robust"] == pytest.approx(floors[None], rel=5e-3)
