"""C-1 — THE STANDALONE WINDOWS KEPT DRAWING THE PRE-CURATION FIT.

Measured on the owner's ``500 pM Apo ferritin…_0006_Process_-600 mV.abf`` (ch 2, 317
events) with Analysis ▸ Plots open on a ``dwell_s`` histogram, "use accepted events
only" ticked and an exponential fit:

===========================  ==========  =====
state                        tau (dwell)      n
===========================  ==========  =====
before curation               0.01429 s    316
after rejecting 159 events    0.01429 s    316
after clicking Refresh       0.008773 s    158
===========================  ==========  =====

**tau overstated by 63%, n wrong by 100%**, with no staleness marking in the legend, the
title or the Details pane — and the exported PNG byte-identical to the pre-curation
figure. The data was never stale: ``core.sources.discover_plot_sources`` passes
``res.payload.df`` BY REFERENCE, so curation writes the very frame the window holds. Only
the drawn scene and the cached fit were.

THE DEFECT IS THE WIRING SET, NOT THE WINDOW. ``_refresh_surface_windows`` was connected
to four signals — ``resultsChanged``, ``documentClosed``, ``measurementsChanged`` and the
measurement stack's ``changed`` — while six others changed what those windows draw:
``eventAcceptanceChanged``, ``eventFlagChanged``, ``curationBatchChanged``,
``eventEdited``, ``labelsChanged``, and (for PSD / I-V / V-dep) ``calibrationChanged`` and
``documentOpened``. ``labelsChanged`` is the proof that a hand-maintained connection list
cannot hold: it arrived with ``analysis/labels.py`` this week and the wiring did not
follow.

So the fix is a declared set (``main_window.SURFACE_MUTATION_SIGNALS``) that the wiring is
DERIVED from, plus its complement (``SURFACE_NEUTRAL_SIGNALS``) carrying a written reason
per signal. The guard tests below fail the day any signal declared on any of those classes
is in neither table — a seventh cannot be added silently, it has to be classified first.

The nastiest property of the original bug, and the reason it survived two hunts: any
unrelated nudge — changing bins, toggling log-x, re-ticking a source — calls ``_redraw()``
and silently repairs the number, so the wrong figure appeared and disappeared with
incidental clicking.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os
import re

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np
import pytest
from PySide6 import QtCore

from nanoscope.analysis.events import FLAG_CURATED
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui import main_window as mw
from nanoscope.gui.main_window import MainWindow


def _tables() -> tuple[dict, dict]:
    """The two classification tables, looked up LATE.

    Deliberately not a module-level import: against a reverted (pre-fix) package the whole
    file would fail to collect, and a collection error proves less than the behavioural
    tests below failing on their own assertions.
    """
    return (getattr(mw, "SURFACE_MUTATION_SIGNALS", {}),
            getattr(mw, "SURFACE_NEUTRAL_SIGNALS", {}))

FS = 100_000.0
#: Thirty events with a deliberate SPREAD of dwell times. Thirty because the Populations
#: window refuses to fit fewer than twenty ("a distribution fit to a handful of events is
#: decoration, not a measurement") and this test is about the FIT, not only the count —
#: the report's headline was tau overstated 63%, with n merely the visible half of it.
_SPANS = [(10_000 * (i + 1), 10_000 * (i + 1) + int(100 * 1.12 ** i)) for i in range(30)]
_N = 330_000


def _trace(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.full(_N, 100.0) + rng.normal(0.0, 1.5, _N)
    for s, e in _SPANS:
        x[s:e] -= 30.0
    return np.ascontiguousarray(x, dtype=np.float32)


def _doc(tmp_path, name: str = "pore_p1.dat") -> TraceDocument:
    arr = _trace()
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / name, format_name="synthetic", n_samples=arr.size,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    return TraceDocument(meta=meta, channels=(arr,))


def _install(window: MainWindow, doc: TraceDocument) -> tuple[str, int]:
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    channel = next(c.index for c in doc.meta.channels if c.kind is ChannelKind.CURRENT)
    window._on_selection(doc_id, channel)
    return doc_id, channel


def _run_detection(window: MainWindow, qtbot, *, min_dwell_s: float = 5e-4) -> None:
    panel = window._analysis_panel
    panel._detection.min_dwell_s.setValue(min_dwell_s)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        panel.trigger_detection()
    qtbot.wait(20)


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()


@pytest.fixture
def detected(window, qtbot, tmp_path):
    doc_id, channel = _install(window, _doc(tmp_path))
    _run_detection(window, qtbot)
    return window, doc_id, channel


def _open_populations(window, qtbot):
    """Analysis ▸ Plots, dwell histogram, accepted-only, exponential fit — the exact
    configuration the report measured on."""
    window._act_plots.trigger()
    pw = window._plots_window
    pw.set_plot_type("Histogram")
    pw.set_histogram_column("dwell_s")
    pw._accepted_check.setChecked(True)
    pw.set_fit("exponential")
    qtbot.wait(10)
    return pw


_N_RE = re.compile(r"n\s*=\s*(\d+)")
_TAU_RE = re.compile(r"(?:tau|τ)\s*=?\s*([0-9.eE+-]+)")


def _drawn_n(pw) -> int:
    hit = _N_RE.search(pw.details_text())
    assert hit, f"the Details pane no longer states n:\n{pw.details_text()}"
    return int(hit.group(1))


def _drawn_tau(pw) -> float | None:
    hit = _TAU_RE.search(pw.details_text())
    return float(hit.group(1)) if hit else None


def _figure_status(window) -> str:
    """The front figure's freshness record: empty / current / stale / frozen."""
    owner = window._figure_workspace
    return owner.get(owner.current_id()).spec.result.status


def _press_update(window, qtbot) -> None:
    """The user's Update plot: the Explorer toolbar's own button."""
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.wait(10)


def _chip(window) -> str:
    """The freshness word the user reads in the Explorer's header, once Qt has run what the
    change queued: the record's status and the status provider are only what it is made from."""
    QtCore.QCoreApplication.processEvents()
    return window._analysis_explorer._status_label.text()


# ================================================================================================
# the measured defect
# ================================================================================================

def test_rejecting_events_marks_the_populations_figure_stale_and_update_moves_the_fit(
        detected, qtbot):
    """THE headline. Reject the long events through the table — the commonest edit in the
    app — and the drawn n AND the fitted tau must follow, with no Refresh click.

    Before the fix both were frozen at their pre-curation values and only the window's own
    Refresh button repaired them.

    2026-11-11: since 8661d35 (plotting redesign) Analysis ▸ Plots is a managed figure, and
    "follow" means: curation marks the plotted figure STALE at once (so the picture on screen
    says it is the pre-curation one) and the plain Update plot — not Refresh from recordings —
    brings n and tau to the curated table. Nothing redraws behind the user's back, and the
    stale mark is what keeps the old numbers from passing for current ones."""
    window, doc_id, channel = detected
    pw = _open_populations(window, qtbot)
    owner = window._figure_workspace
    key = owner.current_id()
    # ``_open_populations`` configures the page through setters, which draw it without
    # committing a result: the user's Update is what makes this a plotted figure.
    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _chip(window) == "CURRENT"

    n_before = _drawn_n(pw)
    tau_before = _drawn_tau(pw)
    assert n_before >= 8, "need enough events for the curation to be a real edit"
    assert tau_before is not None, (
        "the exponential fit must state tau in the Details pane for this test to mean "
        f"anything:\n{pw.details_text()}")

    # Reject the six LONGEST events through the panel (the real curation path).
    df = window._analysis_panel.current_detection().payload.df
    longest = df.sort_values("dwell_s", ascending=False)["event_id"].head(6)
    for ev in longest:
        window._analysis_panel.set_event_accepted(int(ev), False)
    qtbot.wait(10)

    # The figure on screen is still the pre-curation one, and it says so.
    assert _figure_status(window) == "stale"
    assert window._analysis_explorer_status(key, pw) == ("STALE", "stale")
    assert _chip(window) == "STALE"
    assert _drawn_n(pw) == n_before

    _press_update(window, qtbot)
    n_after = _drawn_n(pw)
    tau_after = _drawn_tau(pw)
    assert n_after == n_before - 6, (
        f"Update plot is still drawing n = {n_after} after six rejections "
        f"(was {n_before}); it is showing the pre-curation figure")
    assert tau_after is not None and tau_after < tau_before, (
        f"tau did not follow the curation: {tau_before} -> {tau_after}. Rejecting the "
        "longest events must shorten the fitted dwell constant")
    assert _figure_status(window) == "current"
    assert window._analysis_explorer_status(key, pw) == ("CURRENT", "current")
    assert _chip(window) == "CURRENT"

    # ...and a second Update, or Refresh from recordings (the old window's own Refresh),
    # now finds nothing left to repair. That is the whole claim: the drawn scene already IS
    # the current one.
    _press_update(window, qtbot)
    assert _drawn_n(pw) == n_after
    assert _drawn_tau(pw) == pytest.approx(tau_after, rel=1e-12)
    window._analysis_explorer.refresh_current()
    qtbot.wait(10)
    assert _drawn_n(pw) == n_after
    assert _drawn_tau(pw) == pytest.approx(tau_after, rel=1e-12)


def _spy_on_set_source(epw) -> list[int]:
    """Record the row count of every table handed to the Event waveforms page."""
    seen: list[int] = []
    real = epw.set_source
    epw.set_source = lambda d, c, es, *args, _r=real, _s=seen, **kw: (   # noqa: E731
        _s.append(0 if es is None else len(es.df)), _r(d, c, es, *args, **kw))[1]
    return seen


def test_curation_marks_the_event_waveforms_figure_stale_and_a_follower_updates_to_it(
        detected, qtbot):
    """The density / ensemble figure is explicitly accepted-only and rode the same blind
    refresher. Affected set = {Populations, Event Plots}.

    2026-11-11: since 8661d35 (plotting redesign) Analysis ▸ Event waveforms opens a managed
    figure. One accept/reject no longer feeds it a table (the old per-click ``set_source`` is
    gone on purpose): it marks the figure STALE and leaves the drawn result alone until
    Update plot. The figure that tracks the live detection (Follow selection on) is the one
    whose Update then draws the curated table."""
    window, doc_id, channel = detected
    window._act_event_plots.trigger()
    epw = window._event_plot_window
    assert epw is not None
    owner = window._figure_workspace
    key = owner.current_id()
    assert owner.set_follow_selection(key, True)
    _press_update(window, qtbot)
    df = window._analysis_panel.current_detection().payload.df
    accepted = int(df["accepted"].sum())
    assert _figure_status(window) == "current" and _chip(window) == "CURRENT"
    assert int(epw.density_counts().sum()) == accepted

    seen = _spy_on_set_source(epw)
    window._analysis_panel.set_event_accepted(int(df["event_id"].iloc[0]), False)
    qtbot.wait(10)
    assert _figure_status(window) == "stale", (
        "a single accept/reject never reached the Event waveforms figure")
    assert window._analysis_explorer_status(key, epw) == ("STALE", "stale")
    assert _chip(window) == "STALE"
    assert seen == [], "curation recomputed the figure behind the user's back"
    assert int(epw.density_counts().sum()) == accepted      # the drawn result is untouched

    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _chip(window) == "CURRENT"
    assert int(epw.density_counts().sum()) == accepted - 1, (
        "Update plot did not draw the curated table")


# 2026-11-30: the defect reported to the owner on 2026-11-11 is fixed, and the tests below were
# written against the refusal first. The Event waveforms figure the Analysis menu opens (Follow
# selection off) is pinned to the detection RUN it was made from, not to the bytes of its table:
# its binding is the plain ``result_recipe`` of that run, exactly what every earlier build saved,
# and Update plot and Refresh from recordings accept the stored table of that recording, channel
# and detector while it is still that run (``analysis_workspace.result_run_matches``: the same
# parameters, provenance with its ``detected_at``, calibration and baseline lineage; only the
# content of the table has moved). Accepting, rejecting, flagging and labelling events edit the
# table of the run; a re-detection is another run and is refused as before. Before the fix both
# buttons were refused after ANY curation, with "saved result ... no longer has the same
# event-table content", and the way out (tick Follow selection, Update, untick) had to be
# repeated after every further edit.


def _pin_now(window) -> dict:
    """The recipe a figure pinned to the detection on screen carries, as every build wrote it."""
    from nanoscope.core.analysis_workspace import result_recipe
    return result_recipe(window, window._analysis_panel.current_detection())


def _plotted_pinned_event_waveforms(window, qtbot):
    """Analysis ▸ Event waveforms as the menu opens it (Follow selection off), plotted once."""
    window._act_event_plots.trigger()
    epw = window._event_plot_window
    owner = window._figure_workspace
    key = owner.current_id()
    assert not owner.binding(key)["follow"]
    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _chip(window) == "CURRENT"
    return epw, owner, key


def _drawn(epw) -> int:
    """How many events the figure's event-count map holds."""
    return int(epw.density_counts().sum())


def _event_ids(window) -> list[int]:
    return [int(e) for e in window._analysis_panel.current_detection().payload.df["event_id"]]


def test_a_pinned_event_waveforms_figure_updates_to_the_curated_table(detected, qtbot):
    """What the DEFAULT Event waveforms figure (Follow selection off) does when an event is
    rejected: curation marks it STALE at once and recomputes nothing behind the user's back,
    and Update plot then draws the curated table and clears the mark. The figure stays pinned,
    so the next edit is just as updatable.

    2026-11-30: this was ``..._keeps_its_result_when_curation_changes_its_table``, which pinned
    the refusal (``"no longer has the same event-table content" in the status bar``, the figure
    still STALE, the drawn count unchanged after Update plot) the owner reported as a defect."""
    window, doc_id, channel = detected
    epw, owner, key = _plotted_pinned_event_waveforms(window, qtbot)
    df = window._analysis_panel.current_detection().payload.df
    accepted = int(df["accepted"].sum())
    assert _drawn(epw) == accepted
    pinned = _pin_now(window)

    seen = _spy_on_set_source(epw)
    window._analysis_panel.set_event_accepted(int(df["event_id"].iloc[0]), False)
    qtbot.wait(10)
    assert _figure_status(window) == "stale"
    assert window._analysis_explorer_status(key, epw) == ("STALE", "stale")
    assert _chip(window) == "STALE"
    assert seen == [], "curation recomputed the figure behind the user's back"
    assert _drawn(epw) == accepted          # the drawn result is untouched until Update plot

    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _chip(window) == "CURRENT"
    assert window._analysis_explorer_status(key, epw) == ("CURRENT", "current")
    assert _drawn(epw) == accepted - 1, "Update plot did not draw the curated table"
    assert "no longer has the same" not in window.statusBar().currentMessage()

    assert not owner.binding(key)["follow"], "updating must not turn the pin into a follower"
    assert owner.binding(key)["source"] == pinned, "an Update re-pinned the figure"
    window._analysis_panel.set_event_accepted(int(df["event_id"].iloc[1]), False)
    qtbot.wait(10)
    assert _figure_status(window) == "stale"
    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _drawn(epw) == accepted - 2


def test_the_pin_is_the_plain_recipe_every_earlier_build_saved(detected, qtbot):
    """What a figure pinned in this build carries, byte for byte what build 46.45.9 wrote: the
    one recipe ``result_recipe`` gives, the figure's source, and nothing beside it. Projects
    saved by this build therefore read the same in an older one, and a figure saved by an older
    one needs nothing re-written to be updated (see the legacy-pin test below)."""
    window, doc_id, channel = detected
    window._act_event_plots.trigger()
    owner = window._figure_workspace
    key = owner.current_id()
    recipe = _pin_now(window)
    assert set(recipe) == {"source_key", "channel", "channel_name", "channel_kind", "module_id",
                           "module_version", "event_frame_fingerprint", "result_fingerprint"}
    assert owner.binding(key) == {"follow": False, "source": recipe}


@pytest.mark.parametrize("edit", ["reject", "accept", "accept_all", "flag", "label", "unlabel"])
def test_a_pinned_event_waveforms_figure_updates_after_each_kind_of_curation_again_and_again(
        detected, qtbot, edit):
    """Accept, reject, the Inspector's Accept all, flag, and the Inspector's label and un-label:
    each marks the figure STALE, and each leaves it able to draw the table as it is now and to
    clear the mark, by Update plot and by Refresh from recordings, three times running, without
    the figure ever being re-pinned: its binding still holds the fingerprints it was made with."""
    window, doc_id, channel = detected
    epw, owner, key = _plotted_pinned_event_waveforms(window, qtbot)
    panel = window._analysis_panel
    pinned = _pin_now(window)
    ids = _event_ids(window)
    routes = (lambda: _press_update(window, qtbot),
              lambda: (window._analysis_explorer.refresh_current(), qtbot.wait(10)),
              lambda: _press_update(window, qtbot))

    def accepted_now():
        return int(panel.current_detection().payload.df["accepted"].sum())

    def update_and_check(route):
        qtbot.wait(10)
        assert _figure_status(window) == "stale" and _chip(window) == "STALE"
        window.statusBar().clearMessage()
        routes[route]()
        said = window.statusBar().currentMessage()
        assert _figure_status(window) == "current" and _chip(window) == "CURRENT", said
        assert _drawn(epw) == accepted_now(), "the figure does not draw the table as it is"
        assert "no longer has the same" not in said
        assert not owner.binding(key)["follow"]
        assert owner.binding(key)["source"] == pinned, "an Update re-pinned the figure"

    if edit in ("label", "unlabel"):
        window._label_vocab.add("molecule", "apo-ferritin", "1")
        window._open_event_inspector()
        insp = window._event_inspector
    for i in range(3):
        if edit == "reject":
            panel.set_event_accepted(ids[i], False)
            update_and_check(i)
        elif edit == "accept":
            panel.set_event_accepted(ids[i], False)
            update_and_check(i)
            panel.set_event_accepted(ids[i], True)
            update_and_check(i)
        elif edit == "accept_all":
            panel.set_event_accepted(ids[2 * i], False)
            panel.set_event_accepted(ids[2 * i + 1], False)
            update_and_check(i)
            window._open_event_inspector()
            window._event_inspector.accept_all()      # one gesture, the whole ``accepted`` column
            update_and_check(i)
        elif edit == "flag":
            panel._table._model.set_flag(2 + i, FLAG_CURATED)
            update_and_check(i)           # a flag is a note on the row: the count does not move
        else:
            insp.show_event(ids[3 + i])
            assert insp.apply_label_current("molecule", "apo-ferritin")
            update_and_check(i)
            if edit == "unlabel":
                assert insp.clear_label_current("molecule") == 1
                update_and_check(i)


def test_refresh_from_recordings_takes_the_curated_table_of_a_pinned_event_waveforms_figure(
        detected, qtbot):
    window, doc_id, channel = detected
    epw, owner, key = _plotted_pinned_event_waveforms(window, qtbot)
    n = _drawn(epw)
    window._analysis_panel.set_event_accepted(_event_ids(window)[0], False)
    qtbot.wait(10)
    assert _figure_status(window) == "stale"

    window._analysis_explorer.refresh_current()
    qtbot.wait(10)
    assert _figure_status(window) == "current" and _chip(window) == "CURRENT"
    assert _drawn(epw) == n - 1
    assert "no longer has the same" not in window.statusBar().currentMessage()


@pytest.mark.parametrize("min_dwell_s, why", [
    # nine longer events: another table
    (0.01, "no longer has the same event-table content"),
    # the very same table, but another RUN of the detector (its provenance carries ``detected_at``)
    (5e-4, "has different parameters, provenance, calibration, or baseline lineage"),
])
def test_a_pinned_event_waveforms_figure_still_refuses_a_re_detection(
        detected, qtbot, min_dwell_s, why):
    """The pin is to a detection RUN: curation edits that run's table, a re-detection is another
    run. The figure keeps what it shows, stays STALE and says why, for Update plot and for
    Refresh from recordings alike, with the same sentences as before, and it does so on a table
    that was curated before the re-run too (a curated pin is still not the new run's)."""
    window, doc_id, channel = detected
    epw, owner, key = _plotted_pinned_event_waveforms(window, qtbot)
    n = _drawn(epw)
    window._analysis_panel.set_event_accepted(_event_ids(window)[0], False)
    qtbot.wait(10)
    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _drawn(epw) == n - 1

    _run_detection(window, qtbot, min_dwell_s=min_dwell_s)
    assert _figure_status(window) == "stale"
    seen = _spy_on_set_source(epw)
    for press in (lambda: _press_update(window, qtbot),
                  lambda: (window._analysis_explorer.refresh_current(), qtbot.wait(10))):
        window.statusBar().clearMessage()
        press()
        assert _figure_status(window) == "stale" and _chip(window) == "STALE"
        assert why in window.statusBar().currentMessage()
        assert _drawn(epw) == n - 1, "a refused update changed the saved result"
        assert seen == [], "a refused update handed the page the new detection"


def _pairs_trace(seed: int = 1) -> np.ndarray:
    """Ten sub-event pairs, one every 100 ms: two 1.2 ms dips 0.25 ms apart, which a merge
    joins (a recording that has something for 'Merge' to do)."""
    rng = np.random.default_rng(seed)
    x = np.full(_N, 100.0) + rng.normal(0.0, 1.5, _N)
    for i in range(10):
        start = 10_000 * (i + 1)
        x[start:start + 120] -= 30.0
        x[start + 145:start + 265] -= 30.0
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.fixture
def detected_pairs(window, qtbot, tmp_path):
    arr = _pairs_trace()
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pairs_p1.dat", format_name="synthetic",
                         n_samples=arr.size, sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc_id, channel = _install(window, TraceDocument(meta=meta, channels=(arr,)))
    _run_detection(window, qtbot)
    return window, doc_id, channel


def _drag_mask(window, event_id: int, pad: int = 10) -> None:
    """Widen one event's mask by ``pad`` samples each side through the REAL region drag, as
    releasing the Event Inspector's region handle does."""
    window._open_event_inspector()
    insp = window._event_inspector
    df = window._analysis_panel.current_detection().payload.df
    insp.show_event(event_id)
    row = insp._row_for_id(event_id)
    xs = window._session.x_axis(window._current_selection[0]).values
    start = int(df.iat[row, df.columns.get_loc("start_idx")])
    end = int(df.iat[row, df.columns.get_loc("end_idx")])
    insp._region.setRegion((float(xs[start - pad]), float(xs[end + pad])))
    insp._on_region_edited()


@pytest.mark.parametrize("edit", ["mask_edit", "hand_made_event", "merge_with_next", "merge_all"])
def test_an_edit_of_the_events_that_rewrites_the_runs_provenance_is_still_refused(
        detected_pairs, qtbot, edit):
    """Curation edits the table of the run and leaves the run's lineage alone. These four edits
    of the events themselves (the Inspector's mask drag, a hand-made event, Merge with next and
    Merge all) rebuild rows and also invalidate the run's measurement-quality record in its
    provenance (``provenance['measurement_quality']``: its per-event list is emptied and the old
    report kept as ``previous_report``), so what is stored is no longer the run the figure was
    pinned to, and Update plot says so, with the sentence the frame check gives. Run for real
    on 2026-11-30, not assumed: the run rule accepts exactly what leaves the lineage alone, and
    none of these does."""
    from nanoscope.core.analysis_workspace import result_run_matches

    window, doc_id, channel = detected_pairs
    epw, owner, key = _plotted_pinned_event_waveforms(window, qtbot)
    panel = window._analysis_panel
    pinned = _pin_now(window)
    n = _drawn(epw)
    ids = _event_ids(window)

    if edit == "mask_edit":
        _drag_mask(window, ids[3])
    elif edit == "hand_made_event":
        assert panel.add_manual_event(doc_id, channel, 15_000, 15_400).ok
    elif edit == "merge_with_next":
        first = int(panel.current_detection().payload.df.sort_values("start_idx")["event_id"].iloc[0])
        assert panel.merge_event_with_next(first, 0.001).status == "ok"
    else:
        assert panel.merge_all_subevents(0.001).status == "started"
        qtbot.waitUntil(lambda: panel._pending is None, timeout=30_000)
    qtbot.wait(200)
    assert _figure_status(window) == "stale"
    assert not result_run_matches(window, panel.current_detection(), pinned)

    window.statusBar().clearMessage()
    _press_update(window, qtbot)
    assert _figure_status(window) == "stale" and _chip(window) == "STALE"
    assert "no longer has the same event-table content" in window.statusBar().currentMessage()
    assert _drawn(epw) == n, "a refused update changed the saved result"

    # Edit > Undo takes the edit back, and with it the run the figure was pinned to.
    assert window._act_undo.isEnabled()
    window._act_undo.trigger()
    qtbot.wait(50)
    assert result_run_matches(window, panel.current_detection(), pinned)
    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _drawn(epw) == n


@pytest.mark.parametrize("estimator_moved, why", [
    # the numbers come out the same, the run's lineage does not: the generic sentence
    (False, "has different parameters, provenance, calibration, or baseline lineage"),
    # another estimator: other depths too, so the frame check speaks first
    (True, "no longer has the same event-table content"),
])
def test_re_measuring_depths_is_refused_as_another_lineage(detected, qtbot, estimator_moved, why):
    """Re-measure depths rewrites the run's provenance (it drops ``baseline_provided`` and
    invalidates the measurement-quality record) and, with the estimator moved, its parameters and
    baseline fingerprint too. The stored table is then no longer the run the figure was pinned
    to."""
    window, doc_id, channel = detected
    epw, owner, key = _plotted_pinned_event_waveforms(window, qtbot)
    panel = window._analysis_panel
    n = _drawn(epw)
    if estimator_moved:
        panel.baseline_panel.rough_s.setValue(2.0)
        qtbot.wait(10)
    assert panel.remeasure_active_detection() == "started"
    qtbot.waitUntil(lambda: panel._pending is None, timeout=30_000)
    qtbot.wait(100)
    assert _figure_status(window) == "stale"

    window.statusBar().clearMessage()
    _press_update(window, qtbot)
    assert _figure_status(window) == "stale" and _chip(window) == "STALE"
    assert why in window.statusBar().currentMessage()
    assert _drawn(epw) == n


def test_applying_a_calibration_does_not_refuse_a_pinned_figure_and_never_did(detected, qtbot):
    """WHAT IS TRUE TODAY, NOT WHAT IS WANTED (run on 2026-11-30 because the question was
    asked): Calibration Apply is not refused, and was not before this change either. The stored
    table keeps the calibration stamp it was detected under (the Analysis panel's amber line
    says it is stale), so the pin, which hashes the stored result and never the live
    calibration, still matches it. The figure is marked STALE and Update plot takes it: the
    event-count map from the table's own columns (the old calibration) and the ensemble cut from
    the signal at the new one, side by side. Flip this test when the pin learns to refuse it."""
    window, doc_id, channel = detected
    epw, owner, key = _plotted_pinned_event_waveforms(window, qtbot)
    n = _drawn(epw)
    stored = window._analysis_panel.current_detection()
    assert stored.calibration_fingerprint == (1.0, 0.0)
    cp = window._calibration_panel
    cp.set_selection(doc_id, channel)
    cp._gain.setText("0.5")
    cp._btn_apply.click()
    qtbot.wait(50)
    assert cp.status_text().startswith("Applied"), cp.status_text()
    assert window._session.calibration(doc_id, channel).fingerprint() == (0.5, 0.0)
    assert window._analysis_panel.current_detection().calibration_fingerprint == (1.0, 0.0)
    assert _figure_status(window) == "stale"
    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _drawn(epw) == n
    assert "no longer has the same" not in window.statusBar().currentMessage()


def test_an_identical_ml_re_run_is_the_pinned_detection_as_it_always_was(
        window, qtbot, tmp_path, monkeypatch):
    """The ML detector writes no ``detected_at``, so a re-run with the same model, settings and
    recording has the same lineage and the same rows as the run the figure was pinned to. The
    pin takes it (as it did before this change: the table is byte for byte the pinned one),
    and Update draws it; a re-run of a Schmitt detection never passes, see the re-detection
    test. A stand-in model that fires on the deep samples, so no TensorFlow."""
    from nanoscope.analysis import ml_detect

    class _Model:
        def predict(self, arr, verbose=0):
            return (np.abs(np.asarray(arr, dtype=np.float32)) > 0.5).astype(np.float16)

    wrapper = ml_detect.KerasEventModel(
        model=_Model(), window=3072, path="<fake>", mtime=0.0,
        input_shape=(None, 3072, 1), output_shape=(None, 3072, 1))
    monkeypatch.setattr(ml_detect, "TENSORFLOW_AVAILABLE", True)
    monkeypatch.setattr(ml_detect, "load_keras_model", lambda _path: wrapper)

    def run_ml():
        with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
            window._run_ml_detection()
        qtbot.wait(20)

    _install(window, _doc(tmp_path))
    panel = window._analysis_panel
    panel._detection.set_model_path("/fake/model.keras")
    panel._detection.ml_range.setCurrentIndex(1)          # the whole recording
    run_ml()
    stored = panel.current_detection()
    assert stored.module_id == "detect.keras"
    assert "detected_at" not in (stored.payload.provenance or {})
    epw, owner, key = _plotted_pinned_event_waveforms(window, qtbot)
    n = _drawn(epw)
    assert n == len(stored.payload.df)

    panel.set_event_accepted(_event_ids(window)[0], False)       # curated: the run still matches
    qtbot.wait(10)
    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _drawn(epw) == n - 1

    panel.confirm_replacing_curation = lambda module_id: True    # the user presses "Replace the table"
    run_ml()
    again = panel.current_detection()
    assert again is not stored and int(again.payload.df["accepted"].sum()) == n
    assert _figure_status(window) == "stale"
    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _chip(window) == "CURRENT"
    assert _drawn(epw) == n, "the figure does not draw the table the re-run stored"


def test_undo_of_curation_then_update_works_on_a_pinned_event_waveforms_figure(detected, qtbot):
    """Edit ▸ Undo hands back a REPLAYED table (another object, the same content): the pin
    must take it, whether every edit was undone (the table is as pinned) or only some."""
    window, doc_id, channel = detected
    epw, owner, key = _plotted_pinned_event_waveforms(window, qtbot)
    panel = window._analysis_panel
    n = _drawn(epw)
    ids = _event_ids(window)

    def accepted_now():
        return int(panel.current_detection().payload.df["accepted"].sum())

    def undo():
        assert window._act_undo.isEnabled()
        window._act_undo.trigger()
        qtbot.wait(10)

    panel.set_event_accepted(ids[0], False)
    panel.set_event_accepted(ids[1], False)
    qtbot.wait(10)
    assert accepted_now() == n - 2

    undo()                                    # one rejection is still standing
    assert accepted_now() == n - 1 and _figure_status(window) == "stale"
    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _drawn(epw) == n - 1

    undo()                                    # the table is as it was when the figure was pinned
    assert accepted_now() == n and _figure_status(window) == "stale"
    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _drawn(epw) == n
    assert "no longer has the same" not in window.statusBar().currentMessage()


def test_undoing_a_re_detection_gives_the_pinned_figure_its_curated_table_back(detected, qtbot):
    window, doc_id, channel = detected
    epw, owner, key = _plotted_pinned_event_waveforms(window, qtbot)
    panel = window._analysis_panel
    n = _drawn(epw)
    panel.set_event_accepted(_event_ids(window)[0], False)
    qtbot.wait(10)
    _press_update(window, qtbot)
    assert _drawn(epw) == n - 1

    _run_detection(window, qtbot, min_dwell_s=0.01)
    _press_update(window, qtbot)
    assert _figure_status(window) == "stale"          # refused: another detection
    assert _drawn(epw) == n - 1

    assert window._act_undo.isEnabled()
    window._act_undo.trigger()                        # the re-detection: the curated table is back
    qtbot.wait(10)
    assert len(panel.current_detection().payload.df) == n
    assert int(panel.current_detection().payload.df["accepted"].sum()) == n - 1
    _press_update(window, qtbot)
    assert _figure_status(window) == "current" and _chip(window) == "CURRENT"
    assert _drawn(epw) == n - 1


def _write_csv_recording(path) -> int:
    """A recording that is a FILE (a project can only be reopened onto one): twenty blockades
    on a 100 pA baseline at 100 kHz. Returns how many a detection finds."""
    import pandas as pd

    n_samples = 100_000
    rng = np.random.default_rng(3)
    x = np.full(n_samples, 100.0) + rng.normal(0.0, 1.5, n_samples)
    for i in range(20):
        start = 4_000 * (i + 1)
        x[start:start + 100 + 12 * i] -= 30.0
    pd.DataFrame({"time": np.arange(n_samples) / 100_000.0,
                  "current": x.astype(np.float32)}).to_csv(path, index=False)
    return 20


def _window_on_csv(qtbot, csv):
    """A window with the recording at ``csv`` open (the route a reopened project takes) and
    selected, the way a project round trip needs it: a file, not an in-memory document."""
    from nanoscope.core.project import DocumentRef, ProjectState

    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    with qtbot.waitSignal(window.projectRestored, timeout=20_000):
        window._begin_restore(ProjectState(documents=[DocumentRef(str(csv))]))
    window._on_selection(next(iter(window._session.documents())).doc_id, 0)
    return window


def _reopened(qtbot, path):
    """A new window on the project at ``path``, its Event waveforms figure on screen."""
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    with qtbot.waitSignal(window.projectRestored, timeout=20_000):
        window._open_project(str(path))
    window._on_selection(next(iter(window._session.documents())).doc_id, 0)
    window._open_event_plots()
    qtbot.wait(10)
    return window, window._event_plot_window, window._figure_workspace


def test_a_saved_and_reopened_pinned_event_waveforms_figure_updates_after_curation(
        qapp, qtbot, tmp_path, monkeypatch):
    """The owner's round trip, three times over: pin, save, reopen, curate, Update plot (then
    Refresh from recordings, then Update plot again), each window starting from the project the
    one before wrote. What the project holds is what the figure was pinned with, every time:
    an Update never re-pins, and the next curation still finds the same run."""
    monkeypatch.setattr(MainWindow, "_offer_startup_recovery", lambda self: None)
    csv = tmp_path / "pore_csv.csv"
    events = _write_csv_recording(csv)

    first = _window_on_csv(qtbot, csv)
    _run_detection(first, qtbot)
    epw, owner, key = _plotted_pinned_event_waveforms(first, qtbot)
    assert _drawn(epw) == events
    pinned = _pin_now(first)
    path = tmp_path / "pinned-0.nanoscope"
    assert first._write_project(str(path))
    first._dirty = False

    for round_ in range(3):
        window, epw, owner = _reopened(qtbot, path)
        key = owner.current_id()
        assert not owner.binding(key)["follow"]
        assert owner.binding(key)["source"] == pinned, "the project did not keep the pin"
        assert _drawn(epw) == events - round_      # the saved result, drawn again without a run
        window._analysis_panel.set_event_accepted(_event_ids(window)[round_], False)
        qtbot.wait(10)
        if round_ == 1:
            window._analysis_explorer.refresh_current()
            qtbot.wait(10)
        else:
            _press_update(window, qtbot)
        said = window.statusBar().currentMessage()
        assert _figure_status(window) == "current" and _chip(window) == "CURRENT", said
        assert _drawn(epw) == events - round_ - 1
        assert "no longer has the same" not in said
        assert owner.binding(key)["source"] == pinned, "an Update re-pinned the figure"
        path = tmp_path / f"pinned-{round_ + 1}.nanoscope"
        assert window._write_project(str(path))
        window._dirty = False


@pytest.mark.parametrize("saved_after_curation", [False, True])
def test_a_figure_pinned_and_saved_by_an_older_build_updates_after_curation_with_no_re_pin(
        qapp, qtbot, tmp_path, monkeypatch, saved_after_curation):
    """The figures already in the owner's projects. Build 46.45.9 pinned a figure to the plain
    ``result_recipe`` of the detection and saved nothing else (asserted here, so a project
    written by this build is written the way that build wrote it). Such a project, saved before
    or AFTER the table was curated, reopens, is curated again and Update plot takes the curated
    table: no Follow selection, no re-pin. With the table curated before the save the pin's
    fingerprints match nothing in the project at all, which is the case only the run itself can
    answer."""
    monkeypatch.setattr(MainWindow, "_offer_startup_recovery", lambda self: None)
    csv = tmp_path / "pore_csv.csv"
    events = _write_csv_recording(csv)

    first = _window_on_csv(qtbot, csv)
    _run_detection(first, qtbot)
    epw, owner, key = _plotted_pinned_event_waveforms(first, qtbot)
    pinned = _pin_now(first)
    assert owner.binding(key) == {"follow": False, "source": pinned}
    if saved_after_curation:
        for event_id in _event_ids(first)[:2]:
            first._analysis_panel.set_event_accepted(event_id, False)
        qtbot.wait(10)
        assert _figure_status(first) == "stale"            # saved stale, with the old picture
    path = tmp_path / "older-build.nanoscope"
    assert first._write_project(str(path))
    first._dirty = False

    window, epw, owner = _reopened(qtbot, path)
    key = owner.current_id()
    assert owner.binding(key) == {"follow": False, "source": pinned}
    assert _drawn(epw) == events                           # the saved picture, no run
    window._analysis_panel.set_event_accepted(_event_ids(window)[5], False)
    qtbot.wait(10)
    _press_update(window, qtbot)
    said = window.statusBar().currentMessage()
    assert _figure_status(window) == "current" and _chip(window) == "CURRENT", said
    assert _drawn(epw) == events - (3 if saved_after_curation else 1)
    assert "no longer has the same" not in said
    assert owner.binding(key) == {"follow": False, "source": pinned}


def test_a_follower_stages_the_plain_source_and_nothing_looks_pending(detected, qtbot):
    """A figure that follows the selection behaves as it always did. The recipe it hands its page
    as the staged source is the plain ``result_recipe`` the page itself draws from
    (``_event_window_source_recipe``), so a source that did not move reads as no pending change
    and the figure stays CURRENT; and a curation marks it STALE like any other figure."""
    window, doc_id, channel = detected
    epw, owner, key = _plotted_pinned_event_waveforms(window, qtbot)
    assert owner.set_follow_selection(key, True)
    _press_update(window, qtbot)
    assert _figure_status(window) == "current"

    staged: list[dict] = []
    real = epw.stage_source
    epw.stage_source = lambda recipe, _r=real: (staged.append(dict(recipe or {})), _r(recipe))[1]
    owner.sources_changed(selection_only=True)
    assert staged and all(recipe == _pin_now(window) for recipe in staged)
    assert epw.inspector_adapter().pending().count == 0
    assert _figure_status(window) == "current"

    window._analysis_panel.set_event_accepted(_event_ids(window)[0], False)
    qtbot.wait(10)
    assert _figure_status(window) == "stale"
    _press_update(window, qtbot)
    assert _figure_status(window) == "current"
    assert _drawn(epw) == int(window._analysis_panel.current_detection().payload.df["accepted"].sum())


def test_a_mask_edit_and_a_batch_curation_and_a_label_all_reach_the_refresher(detected, qtbot):
    """``eventEdited``, ``curationBatchChanged`` and ``labelsChanged`` — the three the
    Inspector owns. All three change the shared frame; none of them reached the refresher."""
    window, doc_id, channel = detected
    window._open_event_inspector()
    insp = window._event_inspector

    hits: list[str] = []
    real = window._refresh_surface_windows
    window._refresh_surface_windows = lambda _r=real, _h=hits: (_h.append("x"), _r())[1]

    for signal in (insp.eventEdited, insp.curationBatchChanged, insp.labelsChanged):
        before = len(hits)
        signal.emit(*([0] if signal is insp.eventEdited else []))
        qtbot.wait(5)
        assert len(hits) > before, f"{signal} does not reach _refresh_surface_windows"


def test_a_label_written_in_the_gallery_reaches_the_open_inspector(detected, qtbot):
    """Two views of one frame, and the label a curator writes in one must appear in the
    other. Nothing re-fed the Inspector when the gallery wrote a label."""
    window, doc_id, channel = detected
    window._label_vocab.add("molecule", "apo-ferritin", "1")
    window._open_event_inspector()
    window._open_event_gallery()
    gal, insp = window._event_gallery, window._event_inspector

    df = window._analysis_panel.current_detection().payload.df
    ev = int(df["event_id"].iloc[0])
    insp.show_event(ev)
    assert "apo-ferritin" not in insp._readout.text()

    row = gal._row_for_id(ev)
    idx = gal._model.index_for_df_row(row)
    gal.view.selectionModel().select(idx, QtCore.QItemSelectionModel.ClearAndSelect)
    assert gal.apply_label("molecule", "apo-ferritin") == 1
    qtbot.wait(10)

    assert "apo-ferritin" in insp._readout.text(), (
        "a label written in the gallery never reached the open Event Inspector")


def test_the_refresher_does_not_destroy_the_gallerys_multi_tile_selection(detected, qtbot):
    """The cost of wiring more signals to one refresher, paid once, here.

    Re-feeding the gallery the SAME frame is a re-read, not an install: ``set_events``
    rebuilds the model and puts the cursor back on tile 0, which would throw away the
    multi-tile selection a curator labels with. Five tiles selected, an unrelated refresh,
    five tiles still selected.
    """
    window, doc_id, channel = detected
    window._open_event_gallery()
    gal = window._event_gallery
    sel = QtCore.QItemSelection(gal._model.index(0, 0), gal._model.index(4, 0))
    gal.view.selectionModel().select(sel, QtCore.QItemSelectionModel.ClearAndSelect)
    assert len(gal._selected_rows()) == 5

    window._refresh_surface_windows()
    qtbot.wait(5)
    assert len(gal._selected_rows()) == 5, (
        "an unrelated surface refresh cleared the gallery's selection")


# ================================================================================================
# the guard — a seventh signal cannot be added silently
# ================================================================================================

#: role -> the class whose declared signals that role covers.
_ROLE_CLASSES = {
    "session": "nanoscope.core.session:Session",
    "analysis_panel": "nanoscope.gui.analysis_panel:AnalysisPanel",
    "measure_panel": "nanoscope.gui.measure_panel:MeasurePanel",
    "measure_history": "nanoscope.core.history:MeasurementHistory",
    "settings_history": "nanoscope.core.history:SettingsHistory",
    "event_inspector": "nanoscope.gui.event_inspector:EventInspectorWindow",
    "event_gallery": "nanoscope.gui.event_gallery:EventGalleryWindow",
}


def _resolve(spec: str):
    import importlib

    mod, _, name = spec.partition(":")
    return getattr(importlib.import_module(mod), name)


def _declared_signals(cls) -> list[str]:
    """Signals this class declares ITSELF (Qt's own — destroyed, objectNameChanged,
    windowTitleChanged … — are inherited and are nobody's classification problem)."""
    return sorted(k for k, v in vars(cls).items()
                  if type(v).__name__ in ("Signal", "SignalInstance"))


def _unclassified(role: str, cls) -> list[str]:
    mutating, neutral = _tables()
    wired = set(mutating.get(role, ()))
    return [n for n in _declared_signals(cls)
            if n not in wired and f"{role}.{n}" not in neutral]


def test_every_signal_these_classes_declare_is_classified():
    """THE GUARD. Every signal on every object the refresher listens to is either wired
    or carries a written reason for not being.

    This is what ``labelsChanged`` slipped past. Adding a signal to any of these classes
    now fails here until somebody decides, in writing, whether it changes what a surface
    window draws.
    """
    mutating, _neutral = _tables()
    assert mutating, (
        "nanoscope.gui.main_window declares no SURFACE_MUTATION_SIGNALS: the set of "
        "signals that change what a surface window draws is not stated anywhere")
    missing = {role: _unclassified(role, _resolve(spec))
               for role, spec in _ROLE_CLASSES.items()}
    missing = {r: n for r, n in missing.items() if n}
    assert not missing, (
        "these signals are in NEITHER SURFACE_MUTATION_SIGNALS nor "
        f"SURFACE_NEUTRAL_SIGNALS (nanoscope/gui/main_window.py): {missing}. Decide "
        "whether each one changes what a surface window draws, and say so there.")


def test_the_guard_would_actually_catch_a_new_signal():
    """A test that passes both before and after pins nothing. This one pins the GUARD:
    an unclassified signal on one of these classes must be reported."""
    from PySide6.QtCore import QObject, Signal

    class _Grown(QObject):
        curationBatchChanged = Signal()      # already classified for this role
        somethingNewChanged = Signal()       # ...and this one is not

    assert _unclassified("event_gallery", _Grown) == ["somethingNewChanged"]


def test_every_neutral_claim_names_a_signal_that_exists():
    """The complement of the guard: a reason left behind after a signal is renamed or
    removed would silently re-open the hole it is standing in for."""
    _mutating, neutral = _tables()
    assert neutral, "no signal has been classified as leaving the surfaces alone"
    stale = []
    for qualified in neutral:
        role, _, name = qualified.partition(".")
        assert role in _ROLE_CLASSES, f"{qualified}: unknown role"
        if name not in _declared_signals(_resolve(_ROLE_CLASSES[role])):
            stale.append(qualified)
    assert not stale, f"SURFACE_NEUTRAL_SIGNALS names signals that no longer exist: {stale}"


def test_no_signal_is_in_both_tables():
    mutating, neutral = _tables()
    assert mutating and neutral, "both classification tables must exist to be checked"
    both = [f"{role}.{n}" for role, names in mutating.items()
            for n in names if f"{role}.{n}" in neutral]
    assert not both, f"classified twice, and contradictorily: {both}"


def test_the_registry_is_what_actually_wires_the_refresher(detected, qtbot):
    """The table is load-bearing, not documentation: EVERY name in it, on a live window,
    reaches ``_refresh_surface_windows``.

    Both lazily-built windows are opened first so their roles are wired.
    """
    window, doc_id, channel = detected
    window._open_event_inspector()
    window._open_event_gallery()
    sources = {
        "session": window._session,
        "analysis_panel": window._analysis_panel,
        "measure_panel": window._analysis_panel.measure_panel,
        "measure_history": window._measure_history,
        "event_inspector": window._event_inspector,
        "event_gallery": window._event_gallery,
    }
    mutating, _neutral = _tables()
    assert set(sources) == set(mutating), (
        "a role was added to SURFACE_MUTATION_SIGNALS without an object to wire it to")

    hits: list[str] = []
    real = window._refresh_surface_windows
    window._refresh_surface_windows = lambda _r=real, _h=hits: (_h.append("x"), _r())[1]

    # Signal signatures differ; emit each with the right arity, read off the object.
    args = {
        "resultsChanged": (doc_id, "detect.schmitt"), "documentOpened": (doc_id,),
        "documentClosed": (doc_id,), "calibrationChanged": (doc_id, channel),
        "sampleRateChanged": (doc_id,),
        "eventAcceptanceChanged": (0, True), "eventFlagChanged": (0, ""),
        "eventEdited": (0,), "amplitudeEdited": (0,),
    }
    for role, names in mutating.items():
        for name in names:
            before = len(hits)
            getattr(sources[role], name).emit(*args.get(name, ()))
            qtbot.wait(2)
            assert len(hits) > before, (
                f"SURFACE_MUTATION_SIGNALS[{role!r}] lists {name!r} but emitting it does "
                "not reach _refresh_surface_windows")


def test_wiring_an_unknown_role_or_a_missing_signal_is_a_loud_error(detected):
    """``_wire_surface_refresh`` never skips silently — skipping is the failure mode the
    whole registry replaces."""
    window, _doc_id, _channel = detected
    with pytest.raises(KeyError):
        window._wire_surface_refresh("no_such_role", window._session)
    with pytest.raises(AttributeError):
        window._wire_surface_refresh("event_inspector", window._session)


def test_the_module_still_states_the_set_in_one_place():
    """A reviewer must be able to read the whole answer in one object."""
    mutating, neutral = _tables()
    assert isinstance(mutating, dict) and mutating
    assert all(isinstance(v, tuple) and v for v in mutating.values())
    assert all(isinstance(v, str) and v.strip() for v in neutral.values()), (
        "every neutral claim must carry a reason a reviewer can disagree with")
    # ...and the six the report named are all in it.
    named = {"eventAcceptanceChanged", "curationBatchChanged", "eventFlagChanged",
             "labelsChanged", "eventEdited"}
    wired = {n for names in mutating.values() for n in names}
    assert named <= wired, f"still unwired: {sorted(named - wired)}"
    assert Path(mw.__file__).name == "main_window.py"
