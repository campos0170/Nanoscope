"""Throwing an event table away — the command the app had no answer for — and taking it back.

Two gaps from the 2026-12-17 undo audit, closed by one mechanism:

* **No UI discarded a detection table.** A table that should never have been run could be run
  over (a re-run leaves a table behind) or carried in the project for ever. Switching away
  only hid it.
* **A FIRST run was not a step.** ``EventHistory.checkpoint`` establishes a first table as the
  baseline and pushes nothing, so the one action the user most often regrets — "I ran Schmitt,
  I changed my mind" — had no Edit ▸ Undo.

Both are the same fact about the event stack: it holds versions of a table that EXISTS, and
cannot represent the table not being there (``checkpoint`` refuses a key the store does not
hold; ``_move`` drops the branch instead of installing onto an absent key). So the window
keeps one ``("detection_table", doc, channel, module_id)`` settings scope per table, whose
compared half is a single bool, and the two gaps close together.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from dataclasses import replace

from nanoscope.analysis.detect import detect_events
from nanoscope.analysis.events import EventSet
from nanoscope.core.analysis import AnalysisResult
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow, _DetectionTableState
from nanoscope.gui.main_window_shared import _detection_table_scope

FS = 50_000.0
N = 60_000
I0 = -1000.0
DEPTH = 300.0
_SPANS = [(5_000, 5_400), (12_000, 12_500), (20_000, 20_600),
          (30_000, 30_500), (40_000, 40_400), (50_000, 50_700)]


def _signal(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.full(N, I0, dtype=np.float64) + rng.normal(0.0, 8.0, N)
    for s, e in _SPANS:
        x[s:e] -= DEPTH
    return np.ascontiguousarray(x, dtype=np.float32)


def _doc(tmp_path, signal, *, name="discard.dat") -> TraceDocument:
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / name, format_name="synthetic",
                         n_samples=int(signal.size), sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, channels=(info,))
    return TraceDocument(meta=meta, channels=(signal,))


def _install(window, doc):
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    channel = next(c.index for c in doc.meta.channels if c.kind is ChannelKind.CURRENT)
    window._on_selection(doc_id, channel)
    return doc_id, channel


def _detect_into(window, doc_id, signal, channel=0, module_id="detect.schmitt"):
    df, prov = detect_events(signal, FS, baseline=I0, min_dwell_s=1e-4)
    events = EventSet(df, prov)
    window._session.add_result(AnalysisResult(
        module_id=module_id, module_version="1.0", doc_id=doc_id, channel=channel,
        params={}, calibration_fingerprint=window._session.calibration(
            doc_id, channel).fingerprint(),
        payload=events))
    return events


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow(recovery_enabled=False)
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


@pytest.fixture
def detected(window, tmp_path):
    signal = _signal()
    doc_id, channel = _install(window, _doc(tmp_path, signal))
    events = _detect_into(window, doc_id, signal, channel)
    return window, doc_id, channel, events


def _discard(window, *, confirm=True):
    """Run the command, answering its confirmation without a modal."""
    seen = []
    window._ask_to_discard_table = lambda text: seen.append(text) or confirm
    window._discard_detection_table()
    return seen[0] if seen else ""


# ================================================================================================
# the command
# ================================================================================================

def test_the_discarded_table_leaves_the_project_and_comes_back_whole(detected, qtbot):
    window, doc_id, channel, events = detected
    key = (doc_id, channel, "detect.schmitt")
    df = window._session.results.get(*key).payload.df
    rejected = int(df["event_id"].iloc[2])
    window._analysis_panel._table.set_accepted_by_id(rejected, False)
    window._checkpoint_everything()

    _discard(window)
    assert window._session.results.get(*key) is None
    assert window._analysis_panel.current_detection() is None

    window._undo_events()
    back = window._session.results.get(*key)
    assert back is not None
    # The CURATION comes back with it: the step hands back the table itself, not a copy
    # taken when the run landed.
    assert not bool(back.payload.df.set_index("event_id").loc[rejected, "accepted"])
    assert window._analysis_panel.current_detection() is not None


def test_the_edit_menu_names_the_discarded_table(detected):
    window, doc_id, channel, _ = detected
    _discard(window)
    window._sync_undo_actions()
    assert window._act_undo.text() == "Undo Discard the Schmitt table"

    window._undo_events()
    window._sync_undo_actions()
    assert window._act_redo.text() == "Redo Discard the Schmitt table"


def test_the_redo_discards_it_again(detected):
    window, doc_id, channel, _ = detected
    key = (doc_id, channel, "detect.schmitt")
    _discard(window)
    window._undo_events()
    assert window._session.results.get(*key) is not None
    window._redo_events()
    assert window._session.results.get(*key) is None


def test_cancelling_the_confirmation_changes_nothing(detected):
    window, doc_id, channel, _ = detected
    key = (doc_id, channel, "detect.schmitt")
    before = window._settings_history.undo_depth(_detection_table_scope(key))
    _discard(window, confirm=False)
    assert window._session.results.get(*key) is not None
    assert window._settings_history.undo_depth(_detection_table_scope(key)) == before


def test_the_question_says_what_goes_and_what_the_undo_cannot_bring_back(detected):
    window, doc_id, channel, events = detected
    df = window._session.results.get(doc_id, channel, "detect.schmitt").payload.df
    window._analysis_panel._table.set_accepted_by_id(int(df["event_id"].iloc[1]), False)
    asked = _discard(window, confirm=False)
    assert f"{len(df)} events" in asked
    assert "1 rejected by hand" in asked          # the hand work is named, not implied
    assert "Edit \u25b8 Undo puts the table back" in asked
    assert "undo history" in asked                # the one thing the undo cannot restore


def test_the_menu_row_is_offered_only_for_a_table_on_screen(window, tmp_path, detected):
    window, doc_id, channel, _ = detected
    window._sync_discard_table_action()
    assert window._act_discard_table.isEnabled()
    assert "6 events" in window._act_discard_table.toolTip()

    _discard(window)
    window._sync_discard_table_action()
    assert not window._act_discard_table.isEnabled()
    assert "no event table to discard" in window._act_discard_table.toolTip()


def test_discarding_one_of_two_tables_leaves_the_other_showing(window, tmp_path):
    signal = _signal()
    doc_id, channel = _install(window, _doc(tmp_path, signal))
    _detect_into(window, doc_id, signal, channel, "detect.schmitt")
    _detect_into(window, doc_id, signal, channel, "detect.cusum")
    window._analysis_panel.apply_chosen_table(doc_id, channel, "detect.cusum")
    window._on_selection(doc_id, channel)
    assert window._undo_key() == (doc_id, channel, "detect.cusum")

    _discard(window)
    assert window._session.results.get(doc_id, channel, "detect.cusum") is None
    # ...and the channel falls back to the table it still has, rather than to nothing.
    shown = window._analysis_panel.current_detection()
    assert shown is not None and shown.module_id == "detect.schmitt"


def test_a_table_that_arrived_since_is_never_replaced_by_the_restored_one(detected, qtbot):
    """The writer's identity guard, asked directly. A press is ordered by the stack, so the
    only way a restore meets a live table is a result that arrived WITHOUT a step of its own
    — a batch pass while the stack is suspended, a restore, a module installing at that key.
    The table the user has now wins; the older one is not written over it."""
    window, doc_id, channel, _ = detected
    key = (doc_id, channel, "detect.schmitt")
    old_table = window._session.results.get(*key)
    _discard(window)
    fresh = _detect_into(window, doc_id, _signal(seed=3), channel)
    qtbot.wait(5)
    assert window._session.results.get(*key).payload is fresh

    window._write_detection_table(
        _detection_table_scope(key), _DetectionTableState(True, old_table))
    assert window._session.results.get(*key).payload is fresh


def test_undoing_after_a_discard_and_a_re_run_walks_back_in_order(detected, qtbot):
    """The stack is linear: the press takes back the LAST thing that happened. After a
    discard and a fresh run, the first press takes the fresh run back and the second brings
    the discarded table back — never the older table over the newer one."""
    window, doc_id, channel, _ = detected
    key = (doc_id, channel, "detect.schmitt")
    first = window._session.results.get(*key).payload
    _discard(window)
    fresh = _detect_into(window, doc_id, _signal(seed=3), channel)
    qtbot.wait(5)
    assert window._session.results.get(*key).payload is fresh

    window._undo_events()
    assert window._session.results.get(*key) is None
    window._undo_events()
    assert window._session.results.get(*key).payload is first


def test_the_steps_go_when_the_recording_closes(detected, qtbot):
    window, doc_id, channel, _ = detected
    key = (doc_id, channel, "detect.schmitt")
    _discard(window)
    assert window._settings_history.undo_depth(_detection_table_scope(key)) == 2  # run, discard

    window._confirm_close_discarding_events = lambda ids: True
    window._close_document(doc_id)
    qtbot.wait(5)
    assert window._settings_history.undo_depth(_detection_table_scope(key)) == 0
    assert not any(k[0] == doc_id for k in window._tables_seen)


# ================================================================================================
# a first run
# ================================================================================================

def test_a_first_detection_can_be_undone(window, tmp_path, qtbot):
    """The gap the owner asked about: "I applied Schmitt and changed my mind"."""
    signal = _signal()
    doc_id, channel = _install(window, _doc(tmp_path, signal))
    key = (doc_id, channel, "detect.schmitt")
    assert window._session.results.get(*key) is None

    _detect_into(window, doc_id, signal, channel)
    qtbot.wait(5)
    window._sync_undo_actions()
    assert window._act_undo.isEnabled()
    assert window._act_undo.text() == "Undo Schmitt detection"

    window._undo_events()
    assert window._session.results.get(*key) is None
    assert window._analysis_panel.current_detection() is None

    window._redo_events()
    assert window._session.results.get(*key) is not None


def test_a_real_first_run_through_the_detector_is_undoable(window, tmp_path, qtbot):
    """The user's own gesture, not the test helper's: the threaded controller, the panel's Run
    button and the form the run reads — the whole path that lands a first table."""
    signal = _signal()
    doc_id, channel = _install(window, _doc(tmp_path, signal))
    key = (doc_id, channel, "detect.schmitt")
    panel = window._analysis_panel
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        panel.trigger_detection()
    qtbot.wait(30)
    assert window._session.results.get(*key) is not None

    window._sync_undo_actions()
    assert window._act_undo.isEnabled()
    window._undo_events()
    assert window._session.results.get(*key) is None
    assert panel.current_detection() is None

    window._redo_events()
    assert window._session.results.get(*key) is not None


def test_a_re_run_stays_one_press_on_the_event_stack(detected, qtbot):
    """The birth step must not double a RE-run: the events themselves are EventHistory's,
    and `present` is the only thing this scope compares."""
    window, doc_id, channel, _ = detected
    key = (doc_id, channel, "detect.schmitt")
    before = window._settings_history.undo_depth(_detection_table_scope(key))
    _detect_into(window, doc_id, _signal(seed=5), channel)
    qtbot.wait(5)
    assert window._settings_history.undo_depth(_detection_table_scope(key)) == before
    window._sync_undo_actions()
    # "detection" is in the birth step's own name too, so only the event stack's wording
    # tells the two apart -- the vacuous half of this assertion is what let that pass.
    assert window._act_undo.text() == "Undo Re-run detection"


def test_a_fresh_run_ends_a_pending_redo_of_a_discard(detected, qtbot):
    """THE NEW TABLE IS NOT THE ONE THE BRANCH WAS ABOUT. A re-run pushes nothing on a scope
    that compares one bool, so "Redo Discard the Schmitt table" stood behind it, still aimed
    at the table that had been there. Pressed, it dropped the table the user had just made --
    and `EventHistory.forget` went with it, so the next Undo installed the OLD table and the
    fresh one was in no stack at all."""
    window, doc_id, channel, _ = detected
    key = (doc_id, channel, "detect.schmitt")
    scope = _detection_table_scope(key)
    window._ask_to_discard_table = lambda *a, **k: True
    window._discard_detection_table()
    window._undo_events()                          # the table is back...
    assert window._session.results.get(*key) is not None
    assert window._settings_history.can_redo(scope), "setup: the discard was redoable"

    _detect_into(window, doc_id, _signal(seed=7), channel)   # ...and a fresh run lands on it
    qtbot.wait(5)
    fresh = window._session.results.get(*key)
    assert fresh is not None, "setup: the run did not land"
    assert not window._settings_history.can_redo(scope), (
        "the discard of the table that WAS there is still offered over the new one")
    window._sync_undo_actions()
    assert "Discard" not in window._act_redo.text()
    window._redo_events()                          # whatever is offered must not drop it
    assert window._session.results.get(*key) is fresh


def test_a_run_after_a_discard_is_a_first_run_again(detected, qtbot):
    """``EventHistory.forget``: without it the pristine copy left behind makes the next run
    read as a re-run, and its undo resurrects the table the user threw away."""
    window, doc_id, channel, _ = detected
    key = (doc_id, channel, "detect.schmitt")
    _discard(window)
    assert not window._history.can_undo(key)

    fresh = _detect_into(window, doc_id, _signal(seed=9), channel)
    qtbot.wait(5)
    window._sync_undo_actions()
    assert window._act_undo.text() == "Undo Schmitt detection"
    window._undo_events()
    assert window._session.results.get(*key) is None, (
        "undoing the run after a discard must leave the table absent, not resurrect the "
        "discarded one")
    assert fresh is not None


def test_a_press_cannot_reach_a_table_on_a_channel_nobody_is_looking_at(window, tmp_path):
    """Design §3.1 for the one scope that can hold a table's ABSENCE: with the table gone the
    scope falls back to the recording, and the recording ALONE let a press put a table back
    onto -- or take one off -- a channel the user is not looking at. Two channels are one
    combo apart."""
    signal = _signal()
    info = [ChannelInfo(index=i, name=f"current {i}", raw_units="pA", kind=ChannelKind.CURRENT)
            for i in range(2)]
    meta = RecordingMeta(path=tmp_path / "two.dat", format_name="synthetic",
                         n_samples=int(signal.size), sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, channels=tuple(info))
    doc = TraceDocument(meta=meta, channels=(signal, _signal(seed=3)))
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 1)
    _detect_into(window, doc_id, _signal(seed=3), 1)        # channel 1's table
    _discard(window)
    assert window._session.results.get(doc_id, 1, "detect.schmitt") is None

    window._on_selection(doc_id, 0)                        # ...and away to channel 0
    scope = _detection_table_scope((doc_id, 1, "detect.schmitt"))
    assert window._settings_history.can_undo(scope), "setup: channel 1's step is still there"
    assert not window._settings_on_screen(scope), (
        "a press would put channel 1's table back while channel 0 is shown")
    window._sync_undo_actions()
    assert "Discard" not in window._act_undo.text()
    window._undo_events()
    assert window._session.results.get(doc_id, 1, "detect.schmitt") is None, (
        "Ctrl+Z on channel 0 changed channel 1")


def test_the_question_counts_the_events_the_user_drew(detected):
    """``hand_work_at_stake`` masks hand-MADE rows out, because it answers "what would a
    RE-RUN destroy" and a re-run carries them over. A discard carries nothing over, so the
    rows a person drew are the work most at stake -- and the prompt could not see them."""
    window, doc_id, channel, events = detected
    panel = window._analysis_panel
    df = window._session.results.get(doc_id, channel, "detect.schmitt").payload.df.copy()
    from nanoscope.analysis.scoring import ADDED_COLUMN, SOURCE_COL
    df[ADDED_COLUMN] = False
    df[SOURCE_COL] = "detected"
    df.loc[df.index[:2], ADDED_COLUMN] = True          # two events drawn by hand
    df.loc[df.index[:2], SOURCE_COL] = "manual"
    stored = window._session.results.get(doc_id, channel, "detect.schmitt")
    window._session.add_result(replace(stored, payload=EventSet(df, stored.payload.provenance)))
    assert panel.hand_work_at_stake(df)["n_added"] == 0, (
        "setup: the re-run counter masks drawn rows, which is the point")

    question = window._discard_table_question((doc_id, channel, "detect.schmitt"), len(df))
    assert "2 you drew yourself" in question, question


def test_the_curation_that_goes_with_an_undone_first_run_is_said(detected, qtbot):
    """``EventHistory.forget`` takes a table's own steps with the table, which the discard
    DIALOG says before the fact. An undone first run has no dialog and the steps go just the
    same, so the window says it afterwards instead of losing them in silence."""
    window, doc_id, channel, events = detected
    key = (doc_id, channel, "detect.schmitt")
    table = window._analysis_panel._table
    for event_id in [int(i) for i in events.df["event_id"].iloc[:2]]:
        assert table.set_accepted_by_id(event_id, False)
    window._checkpoint_everything()
    assert window._history.can_undo(key), "setup: the curation is on the stack"

    for _ in range(6):                                     # ...back to the run that made it
        if window._session.results.get(*key) is None:
            break
        window._undo_events()
    assert window._session.results.get(*key) is None, "setup: the first run was not undone"
    said = window.statusBar().currentMessage()
    assert said.startswith("Undone: Schmitt detection."), said
    assert "The 2 steps taken on that table went with it" in said, said


def _accepted(window, key) -> dict:
    df = window._session.results.get(*key).payload.df
    return dict(zip(df["event_id"].tolist(), df["accepted"].to_numpy(dtype=bool).tolist()))


def test_redo_of_an_undone_first_run_puts_back_the_table_the_undo_took(detected, qtbot):
    """THE TABLE THAT WENT, NOT THE ONE THAT LANDED. Detect, reject an event, ⌘Z, ⌘Z, ⇧⌘Z:
    the second undo takes a table on which the rejection is already taken back, and the redo
    owes that table.

    Found 2026-12-22. The step held the ``AnalysisResult`` the run had installed, and the
    session had long since swapped it for another: ``EventHistory`` installs a new one at
    every undo of a curation. The curation had been written into the first, so the redo
    brought the rejection back with it, and ``forget`` had taken the only step that could
    undo it. What the press says went with the table is that step, and the step is the one
    thing that stays gone."""
    window, doc_id, channel, events = detected
    key = (doc_id, channel, "detect.schmitt")
    rejected = int(events.df["event_id"].iloc[0])
    assert window._analysis_panel._table.set_accepted_by_id(rejected, False)
    window._checkpoint_everything()

    window._undo_events()                                  # the curation...
    went = _accepted(window, key)
    assert went[rejected] is True, "setup: the rejection was not taken back"
    window._undo_events()                                  # ...then the run that made the table
    assert window._session.results.get(*key) is None, "setup: the first run was not undone"
    said = window.statusBar().currentMessage()
    assert said.endswith("The 1 step taken on that table went with it; the table comes back, "
                         "that step does not."), said

    window._redo_events()
    assert _accepted(window, key) == went, (
        "Redo put back the table as the run first installed it, curation and all")
    assert not window._history.can_redo(key), "the step that went with the table came back"
    window._sync_undo_actions()
    assert window._act_undo.text() == "Undo Schmitt detection"


def test_an_undone_discard_puts_back_the_table_as_it_went_the_second_time(detected, qtbot):
    """The same rule from the other end of the step: a REDONE discard takes the table as it
    stands at the redo, and that is the table its undo owes — not the object the first discard
    took. The table has had two rejections since, and only the first was written into that
    object before ``EventHistory`` put another in its place.

    The rejections come back with the table; the two steps that made them do not, which is
    what the redo says as it takes them."""
    window, doc_id, channel, events = detected
    key = (doc_id, channel, "detect.schmitt")
    table = window._analysis_panel._table
    first, second = (int(i) for i in events.df["event_id"].iloc[:2])

    _discard(window)
    window._undo_events()                                  # the table is back, untouched
    assert table.set_accepted_by_id(first, False)
    window._checkpoint_everything()
    window._undo_events()                                  # a new AnalysisResult from here on
    window._redo_events()
    assert table.set_accepted_by_id(second, False)
    window._checkpoint_everything()
    went = _accepted(window, key)
    assert (went[first], went[second]) == (False, False), "setup: two rejections"

    window._sync_undo_actions()
    assert window._act_redo.text() == "Redo Discard the Schmitt table", window._act_redo.text()
    window._redo_events()
    assert window._session.results.get(*key) is None, "setup: the discard was not redone"
    said = window.statusBar().currentMessage()
    assert said.endswith("The 2 steps taken on that table went with it; the table comes back, "
                         "those steps do not."), said
    window._undo_events()
    assert _accepted(window, key) == went, (
        "the undone discard put back the table the FIRST discard took")
    assert not window._history.can_undo(key), "the steps that went with the table came back"


def test_the_panel_repoints_without_stranding_the_form_draft(detected):
    """``AnalysisPanel.forget_table``'s two untested promises. The form LEAVES and ARRIVES
    around the repoint, as on any other switch, so an edit nobody ran is filed for the table
    it was typed on instead of being stranded on a table that no longer exists -- and a
    channel that is NOT on screen is left alone but for the choice that named the gone
    table."""
    window, doc_id, channel, _ = detected
    panel = window._analysis_panel
    det = panel.detection_panel
    det.k_in.setValue(det.k_in.value() + 1.5)       # an edit nobody ran
    before = panel.form_key()

    moves = []
    leave, arrive = panel._leave_form, panel._arrive_form
    panel._leave_form = lambda *a: moves.append(("leave", a)) or leave(*a)
    panel._arrive_form = lambda *a: moves.append(("arrive", a)) or arrive(*a)
    try:
        _discard(window)
    finally:
        panel._leave_form, panel._arrive_form = leave, arrive
    assert [m[0] for m in moves] == ["leave", "arrive"], moves
    assert moves[0][1][0] == before, "the form left under a key that was not the one shown"
    assert panel.current_detection() is None
    assert before in panel.form_drafts(), "the edit was stranded on a table that is gone"


def test_a_channel_nobody_is_looking_at_is_left_alone(window, tmp_path):
    """The early return: the panel repaints for the channel on screen, and for another
    channel drops only the choice that named the gone table."""
    signal = _signal()
    info = [ChannelInfo(index=i, name=f"current {i}", raw_units="pA", kind=ChannelKind.CURRENT)
            for i in range(2)]
    meta = RecordingMeta(path=tmp_path / "two.dat", format_name="synthetic",
                         n_samples=int(signal.size), sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, channels=tuple(info))
    doc = TraceDocument(meta=meta, channels=(signal, _signal(seed=3)))
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 1)
    _detect_into(window, doc_id, _signal(seed=3), 1)
    window._analysis_panel.apply_chosen_table(doc_id, 1, "detect.schmitt")
    window._on_selection(doc_id, 0)                # ...and away
    _detect_into(window, doc_id, signal, 0)
    shown = window._analysis_panel.current_detection()

    window._session.results.drop(doc_id, 1, "detect.schmitt")
    window._analysis_panel.forget_table(doc_id, 1, "detect.schmitt")
    assert window._analysis_panel.current_detection() is shown, (
        "channel 0's table was repainted for a channel nobody is looking at"
    )
    assert window._analysis_panel._chosen_table.get((doc_id, 1)) is None


def test_the_workflow_strip_is_told_when_the_table_goes(detected):
    """``ResultStore.drop`` announces nothing, so every reader is told by hand -- and the
    pipeline strip, the calibration chip and the study-curation bar were left out, going on
    describing the table the discard had just removed."""
    window, doc_id, channel, _ = detected
    calls = []
    window._refresh_workflow_status = lambda *a, **k: calls.append(True)
    _discard(window)
    assert calls, "the workflow strip was never refreshed"

    calls.clear()
    window._undo_events()                                  # ...and the redo of it, too
    calls.clear()
    window._redo_events()
    assert calls, "the redo of a discard left the strip describing the table it removed"


def test_a_project_restore_leaves_nothing_to_undo(window, tmp_path, qtbot):
    """A restore is a seed, not a step: the tables a project brings back are its baseline."""
    signal = _signal()
    doc_id, channel = _install(window, _doc(tmp_path, signal))
    _detect_into(window, doc_id, signal, channel)
    window._checkpoint_everything()
    project = tmp_path / "p.nanoproj"
    window._write_project(project)

    other = MainWindow(recovery_enabled=False)
    qtbot.addWidget(other)
    try:
        with qtbot.waitSignal(other.projectRestored, timeout=30_000):
            other._open_project(str(project))
        qtbot.wait(20)
        assert not other._settings_history.has_any()
        other._sync_undo_actions()
        assert not other._act_undo.isEnabled()
    finally:
        other._analysis_controller.abort()
        other._dirty = False
