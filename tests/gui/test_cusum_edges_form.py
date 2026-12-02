"""The two CUSUM edge settings on the Detection form: ``cusum_edges`` and ``cusum_rejoin``.

``cusum_edges`` says where each event's start and end are put (Classic, Half level, Half own
depth) and ``cusum_rejoin`` whether a blockade that steps to a shallower level stays one event.
Both belong to the CUSUM detector alone, and both defaults (``"classic"``, ``False``) are the
detector as it was calibrated: nothing a scientist already has may change because the rows
exist.

What is pinned here:

* the registry: both keys are CUSUM's own, so Schmitt never receives them;
* the form: two rows under Threshold (h), their words and tooltips, ``params()`` always
  emitting both, ``paramsChanged`` on a change of either, and the round trip through
  ``set_params`` (JSON included);
* the absent-key rule of ``set_params``: a dict that names its ``detector`` is a whole form,
  and one without the pair (every project, protocol-less session and stored run written before
  the pair existed) restores as Classic / off, never as whatever the boxes held; a partial
  update leaves the pair alone; a value this build does not offer stays visible as
  "Unavailable" and is reported back so the engine can refuse it;
* what each detector is handed: the plain and the High-pass path of a CUSUM run, Batch detect,
  Null control and Suggest settings hand CUSUM the pair's NON-default values (the defaults are
  left out, so a default run is the call the detector always had); Schmitt is never handed
  either; a form that never touched them seeds Null control as it always did;
* the readers of a stored run: a table that recorded neither is a Classic / off table, so the
  judge, Revert, the seeding of the form, the Re-run replay and the Details list all read it
  so, and say nothing about a form left at the defaults; the Undo step, the form drafts, the
  workspace and the Null control readout name the pair in the form's own words;
* the protocols stay chain-only.

The detector function in this build may not take the two keywords yet, so every test that lets
a run reach it goes through a recorder that notes the keywords the module handed over and
leaves out of the real call only the ones the real function does not take.

Synthetic recordings only, each with ``meta.path`` under ``tmp_path``.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import copy
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import inspect
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis import conditioning_recipes as cr
from nanoscope.analysis import detector_tuning as dt
from nanoscope.analysis import lineage, modules, truth
from nanoscope.analysis.events import EventSet, empty_df
from nanoscope.analysis.modules import (
    CUSUM_EDGE_DEFAULTS,
    CUSUM_EDGES_CHOICES,
    DETECT_CUSUM_PARAM_KEYS,
    DETECT_PARAM_KEYS,
    DETECTOR_PRIVATE_KEYS,
    DetectCusum,
    DetectSchmitt,
    detector_kwargs,
    omit_default_cusum_edge_settings,
)
from nanoscope.core import analysis_workspace as workspace
from nanoscope.core.document import TraceDocument
from nanoscope.core.form_draft_state import restore_form_drafts
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.analysis_panel import AnalysisPanel, schmitt_params_from_result
from nanoscope.gui.main_window import MainWindow, _form_step_label
from nanoscope.gui.panels import DetectionPanel, StatsPanel

from ._fake_tuning import make_cusum_suggestion, make_suggestion

S, C = "detect.schmitt", "detect.cusum"
EDGES, REJOIN = "cusum_edges", "cusum_rejoin"
BOTH = (EDGES, REJOIN)
CHOICES = (("Classic", "classic"), ("Half level", "half_level"),
           ("Half own depth", "half_own"))

FS = 50_000.0
N = 60_000
WAIT_MS = 60_000

EDGES_TIP = (
    "Where the start and the end of each event are put. The detector fires on the same "
    "events; only their edges move, so which rows are merged or pass Min dwell can change.\n\n"
    "Classic: each edge is where the detector's running sum began the climb that fired. This "
    "is the detector as it was calibrated.\n\n"
    "Half level: each edge is put at the step that fits best against half of the level the "
    "detector measured when it fired (on a clean edge, the first and the last sample deeper "
    "than half of it), when that is two or more samples later than the Classic edge; with "
    "Low-pass on, half of that filter's rise time more. It takes out the early starts a low "
    "Drift gives, and with the Merge gap on it keeps a blockade that steps to a shallower "
    "level in one row (at a high Threshold only while the second level stays deeper than half "
    "of the first). A current that creeps back slowly is followed further, so those events "
    "come out longer.\n\n"
    "Half own depth: the same, judged against half of the event's own depth (the median of "
    "its body). The most exact edges on spikes, slow onsets and single-level events. An event "
    "that begins with a level shallower than half of its depth can lose that beginning, and a "
    "blockade that steps to less than half of its depth is not repaired; that is what Rejoin "
    "after a step is for.")
REJOIN_TIP = (
    "A blockade that steps to a shallower level can look like a return to the open pore. The "
    "detector then closes the event at the step and reports the rest as a second event, or not at "
    "all.\n\n"
    "With this on, the search for the next event starts again at the point where the return "
    "began, and a piece that begins where the event ended is joined to it inside the detector. A "
    "piece that begins a few samples later is left to the Merge gap, so keep that on. At a high "
    "Threshold a second level as shallow as a quarter of the depth is still missed in about half "
    "of the events.\n\n"
    "The cost: a current that creeps back slowly is followed into its tail, so those events come "
    "out longer, and at a low Drift a few more events less than a millisecond apart are joined.")


# ================================================================================================
# builders
# ================================================================================================

@pytest.fixture
def form(qapp, qtbot):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    return panel


def _pair(panel: DetectionPanel) -> tuple:
    params = panel.params()
    return params[EDGES], params[REJOIN]


def _legacy(panel: DetectionPanel) -> dict:
    """The form as a project written before the pair existed holds it: whole (it names its
    detector) and without either key."""
    return {k: v for k, v in panel.params().items() if k not in BOTH}


def _trace(seed: int = 3) -> np.ndarray:
    """12 blockades of 2-5 ms and 20-40 pA on a 100 pA open pore with 1.5 pA white noise."""
    rng = np.random.default_rng(seed)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    pos = 2_000
    for _ in range(12):
        dwell = int(rng.integers(100, 250))
        x[pos:pos + dwell] -= float(rng.uniform(20.0, 40.0))
        pos += 4_500
    return np.ascontiguousarray(x, dtype=np.float32)


def _open(window: MainWindow, tmp_path, name: str = "pore_a.dat", seed: int = 3):
    """One synthetic recording whose ``meta.path`` exists (the Null control seed reads it),
    selected. Returns ``(doc_id, 0)``."""
    path = tmp_path / name
    path.write_bytes(b"synthetic " + name.encode() * 64)
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(
        path=path, format_name="synthetic", n_samples=N, sample_rate_hz=FS,
        rate_provenance=Provenance.FILE_META, t0_s=0.0, channels=(info,))
    doc = TraceDocument(meta=meta, channels=(_trace(seed),))
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    return doc_id, 0


@pytest.fixture
def window(qapp, qtbot):
    modules.register_all()
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._controller.abort()
    w._batch_controller.abort()


def _choose(window: MainWindow, qtbot, module_id: str) -> None:
    window._analysis_panel.detection_panel.set_detector(module_id)
    qtbot.wait(30)


def _detect(window: MainWindow, qtbot) -> None:
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=WAIT_MS):
        window._analysis_panel.trigger_detection()
    qtbot.wait(40)


@pytest.fixture
def cusum_calls(monkeypatch) -> list[dict]:
    """Every call the module makes to the CUSUM detector function, keywords kept.

    The real function gets the call as it was made, less any of the pair it does not take
    (this build's may not), so a run still lands and the keywords the module handed over are
    what is asserted."""
    real = modules.detect_events_cusum
    takes = set(inspect.signature(real).parameters)
    calls: list[dict] = []

    def recorder(*args, **kwargs):
        calls.append(dict(kwargs))
        return real(*args, **{k: v for k, v in kwargs.items() if k in takes or k not in BOTH})

    monkeypatch.setattr(modules, "detect_events_cusum", recorder)
    return calls


@pytest.fixture
def schmitt_calls(monkeypatch) -> list[dict]:
    """Every call the module makes to Schmitt's detector function, keywords kept."""
    real = modules.detect_events
    calls: list[dict] = []

    def recorder(*args, **kwargs):
        calls.append(dict(kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(modules, "detect_events", recorder)
    return calls


def _no_cusum_keys(calls: list[dict]) -> bool:
    return not any(key.startswith("cusum") for call in calls for key in call)


# ================================================================================================
# 1. the registry
# ================================================================================================

def test_both_settings_are_cusums_own_and_schmitt_is_never_handed_either():
    for key in BOTH:
        assert key in DETECT_CUSUM_PARAM_KEYS
        assert key in DETECTOR_PRIVATE_KEYS[C]
        assert key not in DETECTOR_PRIVATE_KEYS[S]
        assert key not in DETECT_PARAM_KEYS, "the Schmitt form's keys"
    assert CUSUM_EDGE_DEFAULTS == {EDGES: "classic", REJOIN: False}
    assert CUSUM_EDGES_CHOICES == ("classic", "half_level", "half_own")
    assert [value for _label, value in CHOICES] == list(CUSUM_EDGES_CHOICES)


def test_the_kwargs_a_detector_is_handed_follow_the_registry():
    form_params = {"detector": C, "cusum_k": 0.75, "cusum_h": 28.0, "k_in": 5.0, "k_out": 2.0,
                   "min_dwell_s": 1e-3, EDGES: "half_level", REJOIN: True}
    cusum = detector_kwargs(form_params, C)
    assert cusum[EDGES] == "half_level" and cusum[REJOIN] is True
    assert "k_in" not in cusum and "k_out" not in cusum
    assert not any(key.startswith("cusum") for key in detector_kwargs(form_params, S))
    # An unrecognised value goes to CUSUM as it is, for the engine to refuse; never to Schmitt.
    odd = {**form_params, EDGES: "wobble"}
    assert detector_kwargs(odd, C)[EDGES] == "wobble"
    assert EDGES not in detector_kwargs(odd, S)


def test_a_pair_at_its_defaults_is_left_out_of_what_a_detector_is_handed():
    """A default run is the call the detector always had: nothing new in it."""
    at_defaults = {"detector": C, "cusum_k": 0.75, **CUSUM_EDGE_DEFAULTS}
    assert omit_default_cusum_edge_settings(at_defaults) == {"detector": C, "cusum_k": 0.75}
    assert not any(key in detector_kwargs(at_defaults, C) for key in BOTH)
    # One at its default is left out on its own.
    assert omit_default_cusum_edge_settings({EDGES: "half_own", REJOIN: False}) == {
        EDGES: "half_own"}
    assert omit_default_cusum_edge_settings({EDGES: "classic", REJOIN: True}) == {REJOIN: True}
    # Only the exact default is: another spelling of it is for the engine to judge.
    kept = {EDGES: "Classic", REJOIN: 0}
    assert omit_default_cusum_edge_settings(kept) == kept


# ================================================================================================
# 2. the form
# ================================================================================================

def test_the_rows_sit_under_threshold_h_with_their_words_and_tooltips(form):
    layout = form.cusum_k.parentWidget().layout()
    assert isinstance(layout, QtWidgets.QFormLayout)
    rows = []
    for row in range(layout.rowCount()):
        label = layout.itemAt(row, QtWidgets.QFormLayout.ItemRole.LabelRole)
        field = layout.itemAt(row, QtWidgets.QFormLayout.ItemRole.FieldRole)
        rows.append((label.widget().text() if label is not None and label.widget() else None,
                     field.widget() if field is not None else None))
    assert [text for text, _widget in rows[:4]] == [
        "Drift (k)", "Threshold (h)", "Edges", "Stepped events"]
    assert rows[2][1] is form.cusum_edges and rows[3][1] is form.cusum_rejoin

    combo = form.cusum_edges
    assert [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())] == list(CHOICES)
    assert combo.currentData() == "classic" and combo.currentText() == "Classic"
    assert form.cusum_rejoin.text() == "Rejoin after a step"
    assert not form.cusum_rejoin.isChecked()
    assert combo.toolTip() == EDGES_TIP
    assert form.cusum_rejoin.toolTip() == REJOIN_TIP

    # On CUSUM's page and not on Schmitt's, at either control level.
    tabs = form.mode_tabs
    tabs.setCurrentIndex([tabs.tabText(i) for i in range(tabs.count())].index("Detection"))
    for level in ("advanced", "essential"):
        form.set_control_level(level)
        form.set_detector(C)
        assert combo.isVisibleTo(form) and form.cusum_rejoin.isVisibleTo(form), level
        form.set_detector(S)
        assert not combo.isVisibleTo(form) and not form.cusum_rejoin.isVisibleTo(form), level


@pytest.mark.parametrize("rejoin", [False, True])
@pytest.mark.parametrize("label, data", CHOICES, ids=[d for _l, d in CHOICES])
def test_params_always_emits_both_whichever_detector_is_on(form, label, data, rejoin):
    assert _pair(form) == ("classic", False), "an untouched form is at the defaults"
    form.cusum_edges.setCurrentIndex(form.cusum_edges.findText(label))
    form.cusum_rejoin.setChecked(rejoin)
    assert _pair(form) == (data, rejoin)
    assert isinstance(form.params()[REJOIN], bool)
    form.set_detector(S)
    assert _pair(form) == (data, rejoin), "Schmitt's form still carries the pair, unshown"
    form.set_detector(C)
    assert _pair(form) == (data, rejoin)


def test_a_change_of_either_control_emits_params_changed_with_the_new_value(form, qtbot):
    with qtbot.waitSignal(form.paramsChanged, timeout=2000) as blocker:
        form.cusum_edges.setCurrentIndex(1)
    assert blocker.args[0][EDGES] == "half_level" and blocker.args[0][REJOIN] is False
    with qtbot.waitSignal(form.paramsChanged, timeout=2000) as blocker:
        form.cusum_rejoin.setChecked(True)
    assert blocker.args[0][EDGES] == "half_level" and blocker.args[0][REJOIN] is True
    with qtbot.waitSignal(form.paramsChanged, timeout=2000) as blocker:
        form.cusum_edges.setCurrentIndex(0)
    assert blocker.args[0][EDGES] == "classic"


@pytest.mark.parametrize("edges", CUSUM_EDGES_CHOICES)
@pytest.mark.parametrize("rejoin", [False, True])
def test_the_pair_round_trips_through_set_params_and_json(form, edges, rejoin):
    form.set_detector(C)
    form.set_params({EDGES: edges, REJOIN: rejoin})
    whole = form.params()
    assert (whole[EDGES], whole[REJOIN]) == (edges, rejoin)
    stored = json.loads(json.dumps(whole))          # a project file is JSON
    form.set_params({EDGES: "classic", REJOIN: False})
    form.set_params(stored)
    assert _pair(form) == (edges, rejoin)
    # ...and a dict that names only the pair sets only the pair.
    form.set_params({EDGES: "half_level"})
    assert form.params()[REJOIN] is rejoin


def test_a_whole_form_without_the_pair_restores_as_classic_and_off(form):
    """Every project, session and stored run written before the pair existed names its
    detector and holds neither key. It was a Classic form, and it comes back as one rather
    than as what the boxes held (a Half own depth from the last table, say)."""
    form.set_detector(C)
    legacy = _legacy(form)
    assert legacy["detector"] == C and EDGES not in legacy and REJOIN not in legacy
    for detector in (C, S):
        form.set_params({EDGES: "half_own", REJOIN: True})
        form.set_params({**legacy, "detector": detector})
        assert _pair(form) == ("classic", False), detector
    # ...a key the dict does hold is applied, and only the one it lacks is defaulted.
    form.set_params({EDGES: "half_own", REJOIN: True})
    form.set_params({**legacy, REJOIN: True})
    assert _pair(form) == ("classic", True)
    form.set_params({EDGES: "half_own", REJOIN: True})
    form.set_params({**legacy, EDGES: "half_level"})
    assert _pair(form) == ("half_level", False)


def test_a_partial_update_leaves_the_pair_alone(form):
    """A Revert, a stage Reset, a recalled protocol and Suggest settings' keys name no
    detector: they move what they name and nothing else."""
    form.set_params({EDGES: "half_level", REJOIN: True})
    for partial in ({"cusum_k": 0.9}, {"detrend_enabled": False}, {"k_in": 6.0},
                    {"cusum_k": 0.9, "cusum_h": 30.0, "min_dwell_s": 2e-3}):
        form.set_params(partial)
        assert _pair(form) == ("half_level", True), partial


def test_a_rule_this_build_does_not_offer_stays_visible_and_is_reported_back(form):
    combo = form.cusum_edges
    form.set_params({EDGES: "wobble"})
    assert combo.currentText() == "Unavailable: wobble"
    assert form.params()[EDGES] == "wobble", "the engine must be the one to refuse it"
    assert combo.count() == 4
    form.set_params({EDGES: "other"})
    assert combo.count() == 4 and form.params()[EDGES] == "other", "one such entry at a time"
    form.set_params({EDGES: "half_level"})
    assert combo.count() == 3 and combo.currentText() == "Half level"
    assert [combo.itemData(i) for i in range(combo.count())] == list(CUSUM_EDGES_CHOICES)
    form.set_params({EDGES: "wobble"})
    form.set_params({EDGES: None})
    assert combo.count() == 3 and form.params()[EDGES] == "classic", "None is the default"


def test_the_switch_reads_whatever_it_is_given_as_a_switch(form):
    """True or False, never an exception into a slot."""
    form.set_params({REJOIN: 1})
    assert form.params()[REJOIN] is True
    form.set_params({REJOIN: None})
    assert form.params()[REJOIN] is False


# ================================================================================================
# 3. what a run hands the detector (the plain and the High-pass path), by name
# ================================================================================================

def _run_params(panel: DetectionPanel, module_id: str, **over) -> dict:
    panel.set_detector(module_id)
    params = panel.params()
    params.update(polarity=-1, min_dwell_s=0.0002, filter_cutoff_hz=3000.0,
                  hp_enabled=False, hp_cutoff_hz=50.0, pore_id="p")
    params.update(over)
    return params


def _x() -> np.ndarray:
    x = np.random.default_rng(923).normal(100, 0.5, 40_000).astype(np.float32)
    for s, e in [(4000, 4200), (12000, 12500), (21000, 21200), (30000, 30100)]:
        x[s:e] -= 30
    return x


@pytest.mark.parametrize("hp", [False, True], ids=["plain", "high_pass"])
def test_a_cusum_run_is_handed_the_non_default_pair_on_both_paths(
        form, context_factory, cusum_calls, hp):
    form.set_params({EDGES: "half_own", REJOIN: True})
    params = _run_params(form, C, hp_enabled=hp)
    assert params[EDGES] == "half_own" and params[REJOIN] is True
    res = DetectCusum().run(context_factory(_x(), fs=20_000.0, params=params))
    assert res.payload.provenance["n_events"] >= 1
    assert cusum_calls, "the run never reached the detector"
    for call in cusum_calls:
        assert call[EDGES] == "half_own" and call[REJOIN] is True, call
        assert "k_in" not in call and "k_out" not in call
    # The table keeps what the run was handed, for the judge and for Revert.
    assert res.params[EDGES] == "half_own" and res.params[REJOIN] is True


@pytest.mark.parametrize("hp", [False, True], ids=["plain", "high_pass"])
def test_a_default_cusum_run_is_the_call_the_detector_always_had(
        form, context_factory, cusum_calls, hp):
    params = _run_params(form, C, hp_enabled=hp)
    assert params[EDGES] == "classic" and params[REJOIN] is False
    DetectCusum().run(context_factory(_x(), fs=20_000.0, params=params))
    default_keys = [set(call) for call in cusum_calls]
    assert default_keys, "the run never reached the detector"
    assert not any(keys & set(BOTH) for keys in default_keys)
    # ...which is the call a form from before the pair existed makes
    cusum_calls.clear()
    legacy = {k: v for k, v in params.items() if k not in BOTH}
    DetectCusum().run(context_factory(_x(), fs=20_000.0, params=legacy))
    assert [set(call) for call in cusum_calls] == default_keys


@pytest.mark.parametrize("hp", [False, True], ids=["plain", "high_pass"])
def test_a_schmitt_run_is_never_handed_either_whatever_the_form_holds(
        form, context_factory, schmitt_calls, cusum_calls, hp):
    form.set_params({EDGES: "half_level", REJOIN: True})
    params = _run_params(form, S, hp_enabled=hp)
    assert params[EDGES] == "half_level" and params[REJOIN] is True, "the form still holds them"
    res = DetectSchmitt().run(context_factory(_x(), fs=20_000.0, params=params))
    assert res.payload.provenance["n_events"] >= 1
    assert schmitt_calls and _no_cusum_keys(schmitt_calls)
    assert not cusum_calls


# ================================================================================================
# 4. the readers of a stored run: the judge, Revert, lineage, the seed
# ================================================================================================

def _stored_run(panel: DetectionPanel, **over) -> dict:
    """What a CUSUM table made before the pair existed stores: a whole form without it."""
    panel.set_detector(C)
    return {**_legacy(panel), **over}


def test_a_table_that_recorded_neither_is_a_classic_table_for_the_judge(form):
    keys = cr.THRESHOLD_KEYS_BY_MODULE[C]
    assert keys[:4] == ("cusum_k", "cusum_h", EDGES, REJOIN)
    old = _stored_run(form)

    # a form left at the defaults differs in nothing
    assert cr.threshold_differences(form.params(), old, C) == ()
    status = cr.judge_chain(form.params(), old, module_id=C)
    assert status.kind == "match"

    # ...and one moved off them says exactly that, in the form's words
    form.set_params({EDGES: "half_level"})
    [diff] = cr.threshold_differences(form.params(), old, C)
    assert (diff.stage, diff.key, diff.text) == (
        "thresholds", EDGES, "CUSUM edges Classic → Half level")
    form.set_params({EDGES: "half_own", REJOIN: True})
    assert [d.text for d in cr.threshold_differences(form.params(), old, C)] == [
        "CUSUM edges Classic → Half own depth", "CUSUM rejoin off → on"]
    status = cr.judge_chain(form.params(), old, module_id=C, detector_label="CUSUM")
    assert status.kind == "differs" and status.thresholds_differ
    assert "CUSUM edges Classic → Half own depth" in status.sentence
    assert "CUSUM rejoin off → on" in status.sentence
    # Revert writes the RUN's values, the defaults a classic run stands for.
    assert status.revert_params == {EDGES: "classic", REJOIN: False}

    # a table that recorded them is judged as it recorded them
    ran = {**old, EDGES: "half_own", REJOIN: True}
    assert cr.threshold_differences(form.params(), ran, C) == ()
    form.set_params({EDGES: "half_level", REJOIN: False})
    assert [d.text for d in cr.threshold_differences(form.params(), ran, C)] == [
        "CUSUM edges Half own depth → Half level", "CUSUM rejoin on → off"]

    # Schmitt has no such thresholds
    assert cr.threshold_differences(form.params(), old, S) == ()
    assert all(key not in cr.THRESHOLD_KEYS_BY_MODULE[S] for key in BOTH)


def test_a_value_no_form_could_hold_is_left_unjudged_not_guessed_at(form):
    old = _stored_run(form)
    assert cr.threshold_differences({**form.params(), EDGES: 3}, old, C) == ()
    assert cr.threshold_differences({**form.params(), REJOIN: "yes"}, old, C) == ()
    # None is "nothing chosen": the default
    assert cr.threshold_differences({**form.params(), EDGES: None, REJOIN: None}, old, C) == ()
    # a value nothing recognises is a difference, worded as it is written
    [diff] = cr.threshold_differences({**form.params(), EDGES: "wobble"}, old, C)
    assert diff.text == "CUSUM edges Classic → wobble"


def test_the_details_list_reads_a_table_without_the_pair_as_a_classic_one(form):
    old = SimpleNamespace(module_id=C, payload=None, params=_stored_run(form))
    made = lineage.made_with(old)
    assert tuple(made.thresholds) == cr.THRESHOLD_KEYS_BY_MODULE[C]
    assert (made.thresholds[EDGES], made.thresholds[REJOIN]) == ("classic", False)

    live = lineage.LiveInputs(thresholds={k: form.params()[k] for k in made.thresholds})
    verdict = lineage.judge_inputs(made, live)[4]
    assert (verdict.name, verdict.state) == ("thresholds", "same")
    form.set_params({EDGES: "half_level"})
    live = lineage.LiveInputs(thresholds={k: form.params()[k] for k in made.thresholds})
    verdict = lineage.judge_inputs(made, live)[4]
    assert verdict.state == "changed" and "CUSUM edges Classic → Half level" in verdict.sentence

    # A table that recorded no threshold at all is still "not recorded", not a classic one.
    nothing = SimpleNamespace(module_id=C, payload=None, params={})
    assert lineage.made_with(nothing).thresholds is None
    # ...and a table that recorded them is read as it recorded them.
    ran = SimpleNamespace(module_id=C, payload=None,
                          params={**old.params, EDGES: "half_own", REJOIN: True})
    assert (lineage.made_with(ran).thresholds[EDGES],
            lineage.made_with(ran).thresholds[REJOIN]) == ("half_own", True)


def test_a_stamp_that_holds_the_pair_seeds_the_form_with_it_and_one_without_with_the_defaults(
        window, tmp_path, qtbot):
    _open(window, tmp_path)
    panel = window._analysis_panel
    form = panel.detection_panel
    _choose(window, qtbot, C)
    base = {k: v for k, v in panel._form_params().items() if k not in BOTH}

    # a table written from params (every table made since project v3)
    def table(params=None, prov=None):
        payload = EventSet(empty_df(), dict(prov or {})) if prov is not None else None
        return SimpleNamespace(module_id=C, params=params if params is not None else {},
                               payload=payload)

    form.set_params({EDGES: "half_own", REJOIN: True})
    panel._seed_form_from(table(base))
    assert _pair(form) == ("classic", False), "a table that recorded neither was made classic"
    panel._seed_form_from(table({**base, EDGES: "half_level", REJOIN: True}))
    assert _pair(form) == ("half_level", True)

    # a table with no params, read from the detector's own stamp (a v1/v2 project)
    stamp = {"cusum_k": 0.9, "cusum_h": 30.0, "min_dwell_s": 1e-3}
    form.set_params({EDGES: "half_own", REJOIN: True})
    assert schmitt_params_from_result(table(prov=stamp))["cusum_h"] == 30.0
    panel._seed_form_from(table(prov=stamp))
    assert _pair(form) == ("classic", False)
    assert form.cusum_k.value() == pytest.approx(0.9)
    panel._seed_form_from(table(prov={**stamp, EDGES: "half_level", REJOIN: True,
                                      "n_cusum_rejoined": 2}))
    assert _pair(form) == ("half_level", True)


# ================================================================================================
# 5. through the window: the mark, Revert, drafts, Undo, the Re-run replay
# ================================================================================================

def _chip(w: MainWindow) -> str:
    return w._analysis_panel._table.notice_text()


def modules_context(session, sel, params: dict):
    """The context a script builds to run a module on a recording of the session."""
    from nanoscope.analysis.context import SimpleAnalysisContext

    return SimpleAnalysisContext(session.calibrated(sel[0], sel[1]),
                                 session.document(sel[0]).meta, params)


def test_the_form_follows_the_table_on_screen_through_the_judge_revert_and_drafts(
        window, tmp_path, qtbot, cusum_calls):
    sel = _open(window, tmp_path)
    panel = window._analysis_panel
    form = panel.detection_panel
    _choose(window, qtbot, C)

    # A table made at the defaults records neither setting: it is the table a build from
    # before the pair existed stored, and one such a build can still re-run (it hands a
    # stored run to its detector whole, where a keyword it does not know is an error).
    _detect(window, qtbot)
    table = window._session.results.get(*sel, C)
    assert table is not None and len(table.payload.df) >= 5
    assert not set(BOTH) & set(table.params), "a default is not recorded"
    assert _no_cusum_keys([{k: v for k, v in c.items() if k in BOTH} for c in cusum_calls])
    assert panel.refresh_chain_status().kind == "match"
    assert _chip(window) == "" and form.detect_button.text() == "Detect"

    # The mark: a change of either row is an un-run edit.
    form.cusum_edges.setCurrentIndex(1)
    status = panel.refresh_chain_status()
    assert status.kind == "differs"
    assert "CUSUM edges Classic → Half level" in status.sentence
    assert status.revert_params == {EDGES: "classic"}
    assert _chip(window) == "⚠ Settings changed" and form.detect_button.text() == "Detect ●"

    # The stale banner's Re-run replays the table's own settings, never the box: a table that
    # recorded neither is replayed with neither (the detector's own default is Classic).
    replay = panel._rerun_params(table)
    assert not any(key in replay for key in BOTH)
    assert not any(key in detector_kwargs(replay, C) for key in BOTH)

    # Un-run edits are a draft, and a draft written before the pair existed puts it back at
    # the defaults.
    form.cusum_rejoin.setChecked(True)
    drafts = panel.form_drafts()
    [key] = [k for k, state in drafts.items() if state["detection"][EDGES] == "half_level"]
    draft = drafts[key]
    assert (draft["detection"][EDGES], draft["detection"][REJOIN]) == ("half_level", True)
    again = json.loads(json.dumps(draft))
    form.set_params({EDGES: "classic", REJOIN: False})
    panel.set_form_drafts({key: again})
    assert _pair(form) == ("half_level", True), "a draft goes back as it was written"
    old_draft = copy.deepcopy(draft)
    for name in BOTH:
        del old_draft["detection"][name]
    panel.set_form_drafts({key: old_draft})
    assert _pair(form) == ("classic", False), "a draft from before the pair is a Classic form"

    # Revert puts back the table's own values.
    form.set_params({EDGES: "half_own", REJOIN: True})
    assert panel.revert_chain_to_shown_detection() is True
    assert _pair(form) == ("classic", False)
    assert panel.refresh_chain_status().kind == "match"

    # The form seeded from that table is Classic whatever the boxes held.
    form.set_params({EDGES: "half_own", REJOIN: True})
    panel._seed_form_from(table)
    assert _pair(form) == ("classic", False)


def test_a_first_table_made_from_the_form_without_the_pair_ran_every_edit_the_form_holds(
        window, tmp_path, qtbot):
    """A script that adds a CUSUM run made from the form as it stands (and from a build
    that did not write the pair) has run the edits the form holds: none is left un-run."""
    sel = _open(window, tmp_path)
    panel = window._analysis_panel
    form = panel.detection_panel
    _choose(window, qtbot, C)
    form.cusum_k.setValue(0.9)                       # an edit nobody has run
    assert panel._form_dirty

    session = window._session
    params = {k: v for k, v in panel._form_params().items() if k not in BOTH}
    session.add_result(DetectCusum().run(modules_context(session, sel, params)))
    qtbot.wait(40)

    assert session.results.get(*sel, C) is not None
    assert panel._form_dirty is False, "the table ran the form, edits and all"
    assert _pair(form) == ("classic", False)


def test_a_run_with_the_pair_on_is_handed_it_and_keeps_it_for_the_judge(
        window, tmp_path, qtbot, cusum_calls):
    sel = _open(window, tmp_path)
    panel = window._analysis_panel
    form = panel.detection_panel
    _choose(window, qtbot, C)
    form.set_params({EDGES: "half_level", REJOIN: True})

    _detect(window, qtbot)
    table = window._session.results.get(*sel, C)
    assert table is not None
    assert cusum_calls and all(call[EDGES] == "half_level" and call[REJOIN] is True
                               for call in cusum_calls)
    assert (table.params[EDGES], table.params[REJOIN]) == ("half_level", True)
    assert _pair(form) == ("half_level", True), "the form follows the table it made"
    assert panel.refresh_chain_status().kind == "match"
    assert form.detect_button.text() == "Detect"

    # ...and replays it as it was made
    replay = panel._rerun_params(table)
    assert (replay[EDGES], replay[REJOIN]) == ("half_level", True)
    assert detector_kwargs(replay, C)[EDGES] == "half_level"

    form.cusum_rejoin.setChecked(False)
    status = panel.refresh_chain_status()
    assert status.kind == "differs" and "CUSUM rejoin on → off" in status.sentence
    assert status.revert_params == {REJOIN: True}
    assert panel.revert_chain_to_shown_detection() is True
    assert _pair(form) == ("half_level", True)


def test_an_undo_step_names_the_pair_in_the_forms_own_words(window, tmp_path, qtbot):
    _open(window, tmp_path)
    panel = window._analysis_panel
    form = panel.detection_panel
    _choose(window, qtbot, C)

    before = panel.form_state()
    assert before["detection"][EDGES] == "classic" and before["detection"][REJOIN] is False
    form.cusum_edges.setCurrentIndex(1)
    after = panel.form_state()
    assert _form_step_label(before, after, module_id=C) == "Change CUSUM edges Classic → Half level"
    assert _form_step_label(after, before, module_id=C) == "Change CUSUM edges Half level → Classic"
    form.cusum_rejoin.setChecked(True)
    both = panel.form_state()
    assert _form_step_label(after, both, module_id=C) == "Change CUSUM rejoin off → on"
    assert _form_step_label(before, both, module_id=C) == "Change 2 settings"

    # A snapshot comes back whole; one written before the pair existed comes back Classic.
    form.set_params({EDGES: "classic", REJOIN: False})
    panel.restore_form_state(json.loads(json.dumps(both)))
    assert _pair(form) == ("half_level", True)
    old = copy.deepcopy(both)
    for name in BOTH:
        del old["detection"][name]
    panel.restore_form_state(old)
    assert _pair(form) == ("classic", False)


# ================================================================================================
# 6. a saved form: drafts, the workspace, the protocols
# ================================================================================================

def _record(key: str, detection: dict) -> dict:
    return {"doc_id": key, "channel": 0, "channel_name": "current", "module_id": C,
            "state": {"detection": detection}}


def test_a_draft_holding_the_pair_must_hold_it_as_the_form_does(tmp_path):
    recording = tmp_path / "pore.csv"
    recording.write_text("time,current\n0,1\n")
    key = str(recording.resolve())

    def restored(detection):
        drafts, said = restore_form_drafts([_record(key, detection)], key, {0: "current"})
        return drafts, said

    good = {"k_in": 6.0, EDGES: "half_level", REJOIN: True}
    drafts, said = restored(good)
    assert said == () and drafts == {(0, C): {"detection": good}}
    # a draft written before the pair existed is applied as it is, and the form completes it
    old = {"k_in": 6.0}
    drafts, said = restored(old)
    assert said == () and drafts == {(0, C): {"detection": old}}
    # a value the form would read as something else is never applied, and says so
    for bad in ({EDGES: 3}, {EDGES: None}, {REJOIN: "yes"}, {REJOIN: 1}, {REJOIN: None}):
        drafts, said = restored({"k_in": 6.0, **bad})
        assert drafts == {} and len(said) == 1, bad


def _stub_panel(detection: DetectionPanel):
    """Just enough of the analysis panel for the workspace to capture and restore the form."""
    class Baseline:
        def __init__(self):
            self.show_track = QtWidgets.QCheckBox()
            self.subtract_view = QtWidgets.QCheckBox()
            self._params = {}

        def params(self):
            return dict(self._params)

        def set_params(self, value):
            self._params = dict(value)

    class Measure:
        def __init__(self):
            self._method_combo = QtWidgets.QComboBox()
            self._method_combo.addItem("median")
            self._scope_check = QtWidgets.QCheckBox()
            self._markers_check = QtWidgets.QCheckBox()
            self._markers_check.setChecked(True)
            self._basis = "raw"
            self._active = False

        def measurement_basis(self):
            return self._basis

        def is_active(self):
            return self._active

        def markers_visible(self):
            return self._markers_check.isChecked()

        def set_method(self, value):
            self._method_combo.setCurrentText(str(value))

        def set_measurement_basis(self, value):
            self._basis = str(value)

        def set_scoped(self, value):
            self._scope_check.setChecked(bool(value))

        def set_active(self, value):
            self._active = bool(value)

    class Merge:
        value = 0.01

        def window_s(self):
            return self.value

        def set_window_s(self, value):
            self.value = float(value)

    class Panel:
        def __init__(self):
            self.detection_panel = detection
            self.baseline_panel = Baseline()
            self.measure_panel = Measure()
            self.merge_controls = Merge()
            self._active_detection = S
            self._stats = SimpleNamespace(
                n_components_dwell=QtWidgets.QSpinBox(),
                n_components_depth=QtWidgets.QSpinBox(),
                use_efficiency=QtWidgets.QCheckBox(),
                use_filter_limited=QtWidgets.QCheckBox())

        def current_target(self):
            return None

        def current_detection(self):
            return None

    return Panel()


def test_the_workspace_keeps_the_pair_and_one_saved_without_it_restores_classic(form):
    form.set_detector(C)
    panel = _stub_panel(form)
    form.set_params({EDGES: "half_own", REJOIN: True})
    artifact = workspace.capture_analysis_panel(panel)
    saved = artifact.payload["detection_params"]
    assert (saved[EDGES], saved[REJOIN]) == ("half_own", True)

    form.set_params({EDGES: "classic", REJOIN: False})
    report = workspace.restore_analysis_panel(panel, artifact)
    assert report.skipped == (), report.warnings
    assert _pair(form) == ("half_own", True)

    # A workspace written before the pair existed names the detector and lacks both.
    old = copy.deepcopy(artifact)
    for name in BOTH:
        del old.payload["detection_params"][name]
    form.set_params({EDGES: "half_level", REJOIN: True})
    report = workspace.restore_analysis_panel(panel, old)
    assert report.skipped == (), report.warnings
    assert _pair(form) == ("classic", False)
    assert form.params()["detector"] == C


def test_a_protocol_is_chain_only_and_a_recall_leaves_the_pair_alone(form):
    assert not any(key in cr.CHAIN_KEYS for key in BOTH)
    recipe, reasons = cr.validate_recipe({EDGES: "half_level"})
    assert recipe is None and any("cusum_edges" in reason for reason in reasons)
    assert not any(key in cr.complete_recipe({**cr.CHAIN_DEFAULTS, EDGES: "half_level"})
                   for key in BOTH)

    name = next(iter(DetectionPanel._BUILTIN_PROTOCOLS))
    form.set_params({EDGES: "half_own", REJOIN: True})
    form.protocol_combo.setCurrentText(name)
    assert form.protocol_combo.currentText() == name
    assert _pair(form) == ("half_own", True), "a protocol says nothing about the edges"
    # ...and moving the pair does not take the protocol's name off: it is not a chain setting
    form.cusum_edges.setCurrentIndex(0)
    form.cusum_rejoin.setChecked(False)
    assert form.protocol_combo.currentText() == name


# ================================================================================================
# 7. batch detect and the studies
# ================================================================================================

def _batch(window: MainWindow, qtbot) -> None:
    with qtbot.waitSignal(window._batch_controller.finished, timeout=WAIT_MS):
        window._batch_detect()
    qtbot.wait(50)


def test_a_cusum_batch_hands_the_pair_to_cusum_and_a_schmitt_batch_never_to_schmitt(
        window, tmp_path, qtbot, monkeypatch, cusum_calls, schmitt_calls):
    shown: list[str] = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec",
                        lambda self: shown.append(self.text()) or 0)
    a = _open(window, tmp_path, "a.dat", seed=1)
    b = _open(window, tmp_path, "b.dat", seed=2)
    window._on_selection(*a)
    panel = window._analysis_panel
    form = panel.detection_panel
    form.set_params({EDGES: "half_level", REJOIN: True})

    # CUSUM: the form's pair is what every recording's run is handed.
    _choose(window, qtbot, C)
    assert panel.batch_detector() == C
    sent = []
    start = window._batch_controller.start
    monkeypatch.setattr(window._batch_controller, "start",
                        lambda targets, params=None, **kw: (
                            sent.append(dict(params)), start(targets, params, **kw))[1])
    _batch(window, qtbot)
    assert sent and (sent[0][EDGES], sent[0][REJOIN]) == ("half_level", True)
    assert len(cusum_calls) >= 2
    assert all(call[EDGES] == "half_level" and call[REJOIN] is True for call in cusum_calls)
    for sel in (a, b):
        res = window._session.results.get(*sel, C)
        assert res is not None and (res.params[EDGES], res.params[REJOIN]) == ("half_level", True)
    assert not schmitt_calls

    # Schmitt: the same form, and the detector is handed neither.
    _choose(window, qtbot, S)
    assert panel.batch_detector() == S and _pair(form) == ("half_level", True)
    cusum_calls.clear()
    _batch(window, qtbot)
    assert len(schmitt_calls) >= 2 and _no_cusum_keys(schmitt_calls)
    assert not cusum_calls
    for sel in (a, b):
        assert window._session.results.get(*sel, S) is not None
    assert shown == [], f"a batch asked a question: {shown}"


# ================================================================================================
# 8. Null control
# ================================================================================================

_RATE_SHAPE = {
    "n_real": 200, "n_event_free": 3, "per_surrogate": [8, 12, 10, 9, 11],
    "n_surrogate_mean": 10.0, "n_surrogate_std": 1.6, "estimated_fdr": 0.05, "notes": (),
}


@pytest.fixture
def null_calls(monkeypatch) -> list[dict]:
    """``truth.null_control`` replaced by a recorder that keeps its keyword contract."""
    calls: list[dict] = []

    def recorder(rec, *, detect_kwargs=None, n_surrogates=5, rng=None, cancel=None, **extra):
        calls.append({"rec": rec, "rng": rng, "detect_kwargs": dict(detect_kwargs or {}),
                      "extra": dict(extra)})
        out = dict(_RATE_SHAPE)
        out["per_surrogate"] = list(_RATE_SHAPE["per_surrogate"])
        if "detector" in extra:
            out["n_opposite"] = 7
        return out

    monkeypatch.setattr(truth, "null_control", recorder)
    return calls


def _click_null(window: MainWindow, qtbot) -> str:
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=120_000):
        window._analysis_panel.detection_panel.null_button.click()
    qtbot.wait(40)
    return window._analysis_panel._stats.fdr_label.text()


def test_null_control_carries_the_non_default_pair_and_is_what_it_was_without_it(
        window, tmp_path, qtbot, null_calls):
    sel = _open(window, tmp_path)
    panel = window._analysis_panel
    form = panel.detection_panel
    _choose(window, qtbot, C)
    form.cusum_k.setValue(0.75)
    form.cusum_h.setValue(28.0)

    # At the defaults: the call, the stamp and the sentence are what they always were.
    text = _click_null(window, qtbot)
    kw = null_calls[-1]["detect_kwargs"]
    assert null_calls[-1]["extra"] == {"detector": modules.detect_events_cusum}
    assert not any(key in kw for key in BOTH)
    assert set(kw) <= set(inspect.signature(modules.detect_events_cusum).parameters)
    assert panel._fdr[sel]["thresholds"] == {
        "cusum_k": 0.75, "cusum_h": 28.0, "filter_cutoff_hz": None}
    assert text.startswith("CUSUM (k 0.75, h 28, no low-pass): "), text
    default_seed = null_calls[-1]["rng"]
    assert isinstance(default_seed, int)

    # The seed of a form that never touched the pair is the seed it had before they existed.
    settings = panel._detection.surrogate_params()
    assert {k: v for k, v in settings.items() if k not in BOTH} != settings
    assert (AnalysisPanel._null_seed(sel, {k: v for k, v in settings.items() if k not in BOTH})
            == AnalysisPanel._null_seed(sel, settings))

    # Moved off the defaults: CUSUM is handed them, the stamp and the sentence say so, and the
    # draw is another one, as it is for any setting that changes what is counted.
    form.set_params({EDGES: "half_own", REJOIN: True})
    qtbot.wait(20)
    text = _click_null(window, qtbot)
    kw = null_calls[-1]["detect_kwargs"]
    assert kw[EDGES] == "half_own" and kw[REJOIN] is True
    assert panel._fdr[sel]["thresholds"] == {
        "cusum_k": 0.75, "cusum_h": 28.0, "filter_cutoff_hz": None,
        EDGES: "half_own", REJOIN: True}
    assert text.startswith("CUSUM (k 0.75, h 28, no low-pass, Half own depth edges, rejoin): "), text
    assert null_calls[-1]["rng"] != default_seed

    form.set_params({EDGES: "half_level", REJOIN: False})
    qtbot.wait(20)
    text = _click_null(window, qtbot)
    assert panel._fdr[sel]["thresholds"] == {
        "cusum_k": 0.75, "cusum_h": 28.0, "filter_cutoff_hz": None, EDGES: "half_level"}
    assert text.startswith("CUSUM (k 0.75, h 28, no low-pass, Half level edges): "), text
    assert REJOIN not in null_calls[-1]["detect_kwargs"]

    # Schmitt's study is what it was, with the CUSUM page holding the pair.
    form.set_params({EDGES: "half_own", REJOIN: True})
    _choose(window, qtbot, S)
    text = _click_null(window, qtbot)
    schmitt = null_calls[-1]
    assert schmitt["extra"] == {} and _no_cusum_keys([schmitt["detect_kwargs"]])
    assert set(panel._fdr[sel]["thresholds"]) == {"k_in", "k_out"}
    assert text.startswith("Schmitt (k_in "), text


def test_the_readout_names_the_pair_only_where_a_stamp_holds_it():
    def label(**stamp):
        return StatsPanel._fdr_detector_label({
            "detector": C, "thresholds": {"cusum_k": 0.75, "cusum_h": 28.0,
                                          "filter_cutoff_hz": None, **stamp}})

    assert label() == "CUSUM (k 0.75, h 28, no low-pass)"
    assert label(**{EDGES: "half_level"}) == "CUSUM (k 0.75, h 28, no low-pass, Half level edges)"
    assert label(**{REJOIN: True}) == "CUSUM (k 0.75, h 28, no low-pass, rejoin)"
    assert label(**{REJOIN: False}) == "CUSUM (k 0.75, h 28, no low-pass)"
    assert label(**{EDGES: "half_own", REJOIN: True}) == (
        "CUSUM (k 0.75, h 28, no low-pass, Half own depth edges, rejoin)")
    assert label(**{EDGES: "wobble"}) == "CUSUM (k 0.75, h 28, no low-pass, wobble edges)"
    # Schmitt's label never learns of them
    assert StatsPanel._fdr_detector_label({
        "detector": S, "thresholds": {"k_in": 5.0, "k_out": 2.0, EDGES: "half_level"}}
    ) == "Schmitt (k_in 5, k_out 2)"


# ================================================================================================
# 9. Suggest settings
# ================================================================================================

class _Suggestions:
    def __init__(self) -> None:
        self.requests: list[dt.TuningRequest] = []


@pytest.fixture
def suggestions(monkeypatch) -> _Suggestions:
    """``detector_tuning.suggest_settings`` replaced by a fast fake with the real signature."""
    seen = _Suggestions()

    def fake(rec, request, *, progress=None):
        seen.requests.append(request)
        kw = request.detect_kwargs
        if request.module_id == S:
            return make_suggestion(
                S, current={"k_in": float(kw["k_in"]), "k_out": float(kw["k_out"]),
                            "merge_gap_s": float(kw.get("merge_gap_s") or 0.0)},
                suggested={"k_in": 4.5, "k_out": 1.8, "merge_gap_s": 0.0002},
                recording=rec.name, target=request.target_false_per_min,
                shortest_dwell_s=request.shortest_dwell_s)
        return make_cusum_suggestion(
            current={"cusum_k": float(kw["cusum_k"]), "cusum_h": float(kw["cusum_h"]),
                     "min_dwell_s": float(kw["min_dwell_s"])},
            suggested={"cusum_k": 1.0, "cusum_h": 20.0,
                       "min_dwell_s": float(request.shortest_dwell_s)},
            recording=rec.name, target=request.target_false_per_min,
            shortest_dwell_s=request.shortest_dwell_s)

    monkeypatch.setattr(dt, "suggest_settings", fake)
    return seen


def _press_suggest(window: MainWindow, qtbot):
    window._analysis_panel.detection_panel.suggest_button.click()
    qtbot.wait(20)
    dialog = window._analysis_panel._suggest_dialog
    assert dialog is not None and dialog.isVisible()
    return dialog


def _measure(window: MainWindow, qtbot, dialog) -> None:
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=120_000):
        dialog.measure_button.click()
    qtbot.wait(40)


def test_suggest_settings_trials_carry_the_form_s_pair_and_never_propose_it(
        window, tmp_path, qtbot, suggestions):
    _open(window, tmp_path)
    panel = window._analysis_panel
    form = panel.detection_panel
    _choose(window, qtbot, C)

    # At the defaults the trial is the call it always was.
    dialog = _press_suggest(window, qtbot)
    _measure(window, qtbot, dialog)
    assert not any(key in suggestions.requests[-1].detect_kwargs for key in BOTH)

    # Moved off them, the form's pair is in every trial's keywords...
    form.set_params({EDGES: "half_own", REJOIN: True})
    qtbot.wait(40)
    assert dialog.is_out_of_date(), "a change of the pair changes what was measured"
    _measure(window, qtbot, dialog)
    kw = suggestions.requests[-1].detect_kwargs
    assert kw[EDGES] == "half_own" and kw[REJOIN] is True

    # ...and the suggestion is about the three settings it always covers: it proposes no
    # value for the pair, and taking its values leaves the pair where the user put it.
    suggestion = dialog.suggestion()
    assert suggestion is not None and not any(
        key in suggestion.suggested or key in suggestion.current for key in BOTH)
    dialog.use_button.click()
    qtbot.wait(60)
    assert form.cusum_k.value() == pytest.approx(1.0) and form.cusum_h.value() == pytest.approx(20.0)
    assert _pair(form) == ("half_own", True)

    # A hand that tried to write them through the door Suggest uses is refused by name.
    before = form.params()
    with pytest.raises(ValueError, match="cannot write cusum_edges"):
        form.apply_suggested_settings({EDGES: "half_level"})
    assert form.params() == before

    # Schmitt's measurement is never handed the pair and never goes out of date with it.
    _choose(window, qtbot, S)
    dialog = _press_suggest(window, qtbot)
    _measure(window, qtbot, dialog)
    assert _no_cusum_keys([suggestions.requests[-1].detect_kwargs])
    form.set_params({EDGES: "half_level", REJOIN: False})
    qtbot.wait(40)
    assert not dialog.is_out_of_date(), "Schmitt's form does not hold the pair"


def test_the_study_behind_suggest_settings_varies_only_its_own_keys_and_keeps_the_form_s_pair():
    rec, _truth = truth.synth_trace(
        fs=20_000.0, duration_s=6.0, i0_pA=-1000.0, noise_pA=15.0, n_events=20,
        dwell_range_s=(2e-3, 8e-3), depth_frac_range=(0.09, 0.18), seed=1)
    form_kw = {"cusum_k": 0.75, "cusum_h": 28.0, "min_dwell_s": 1e-3, "merge_gap_s": 5e-4,
               EDGES: "half_own", REJOIN: True}
    study = dt._Study(rec, dt.TuningRequest(dt.CUSUM, form_kw, 5.0, seed=4), None)
    assert study.keys == ("cusum_k", "cusum_h", "min_dwell_s")
    trial = study.candidate(cusum_k=1.0, cusum_h=40.0)
    kw = study.kwargs_for(trial)
    assert (kw[EDGES], kw[REJOIN]) == ("half_own", True)
    assert kw["cusum_k"] == 1.0 and kw["cusum_h"] == 40.0
    assert set(study.covered(trial)) == {"cusum_k", "cusum_h", "min_dwell_s"}
    assert not any(key in dt._KEYS[dt.CUSUM] for key in BOTH)
