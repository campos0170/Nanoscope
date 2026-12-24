"""A Distributions figure keeps the unit its numbers have: in a reopened project after a gain
edit, and once its recording is closed before the figure was updated.

A project did not save which unit an earlier gain had, so a unit corrected after the detection came
back from a reopen as the one the run was stamped with: pA over numbers in nA. Now it does
(`core/unit_label_state.py`), and each figure saves the unit it was drawn in, for a recording that
is closed or missing. Synthetic data only."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis import modules
from nanoscope.core import quantity_display
from nanoscope.core.project import load_project, save_project
from nanoscope.core.unit_label_state import WORKSPACE_KEY
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.nonlinear_fit_dialog import unit_words

FS = 100_000.0
N = 150_000


def _write_csv(path, seed=1):
    """A recording whose numbers are in nA: an open pore of 0.1 with events 0.03 deep."""
    rng = np.random.default_rng(seed)
    x = np.full(N, 0.1) + rng.normal(0.0, 0.0015, N)
    starts = np.linspace(4_000, N - 6_000, 60).astype(int)
    dwell = np.clip((rng.exponential(0.002, 60) + 0.0006) * FS, 60, 1500).astype(int)
    for start, samples in zip(starts, dwell):
        x[start:start + samples] -= 0.03 * (1 + 0.1 * rng.standard_normal())
    pd.DataFrame({"time": np.arange(N) / FS, "current": x}).to_csv(path, index=False, encoding="utf-8")
    return path


def _stop(w):
    w._analysis_controller.abort()
    w._controller.abort()
    w._batch_controller.abort()
    w._dirty = False


@pytest.fixture
def windows(qapp, qtbot):
    modules.register_all()
    made: list[MainWindow] = []

    def make() -> MainWindow:
        w = MainWindow(recovery_enabled=False)
        qtbot.addWidget(w)
        made.append(w)
        return w

    make.made = made
    yield make
    for w in made:
        _stop(w)


def _open(w, qtbot, path) -> str:
    with qtbot.waitSignal(w._session.documentOpened, timeout=60_000):
        w.open_paths([str(path)])
    qtbot.wait(100)
    doc_id = w._session.doc_id_for_source(str(path.resolve()))
    w._on_selection(doc_id, 0)
    return doc_id


def _detect(w, qtbot, doc_id):
    w._on_selection(doc_id, 0)
    with qtbot.waitSignal(w._analysis_controller.finished, timeout=60_000):
        w._analysis_panel.trigger_detection()
    qtbot.wait(60)


def _calibrate(w, qtbot, doc_id, gain, units):
    """Apply in the Calibration panel."""
    w._on_selection(doc_id, 0)
    panel = w._calibration_panel
    panel._gain.setText(str(gain))
    panel._units.setText(units)
    panel._apply()
    qtbot.wait(80)


def _plot(w, qtbot):
    w._act_plots.trigger()
    qtbot.wait(100)
    page = w._plots_window
    page.set_histogram_column("depth_pA")
    w._analysis_explorer.toolbar().update_action.trigger()
    qtbot.wait(250)
    return page


def _open_project(qtbot, windows, project):
    w = windows()
    with qtbot.waitSignal(w.projectRestored, timeout=60_000):
        w._open_project(str(project))
    qtbot.wait(200)
    return w


def _figure(w, qtbot, figure_id=None):
    """The page of one Distributions figure, the latest unless one is named."""
    w._act_plots.trigger()
    qtbot.wait(200)
    owner = w._figure_workspace
    figure_id = figure_id or owner.most_recent("distributions")
    if owner.page(figure_id) is None:
        owner.activate(figure_id)
        qtbot.wait(200)
    return owner.page(figure_id)


def _reopen(w, qtbot, windows, project, figure_id=None):
    assert w._write_project(str(project))
    _stop(w)
    return _figure(_open_project(qtbot, windows, project), qtbot, figure_id)


def _exported(page, tmp_path):
    """The unit the plot data names, and the first bin it goes with."""
    target = tmp_path / "plot.csv"
    if target.exists():
        target.unlink()
    page.export_data(str(target))
    data = pd.read_csv(target, keep_default_na=False, encoding="utf-8")
    return sorted(set(data["bin_left_display_unit"])), float(data["bin_left"].iloc[0])


def _draw_again(page, qtbot):
    page._bins.setValue(page._bins.value() + 3)
    qtbot.wait(300)


@pytest.mark.parametrize("detected_again", [False, True])
@pytest.mark.parametrize("stamp", ["pA", ""])
def test_a_reopened_figure_keeps_the_unit_it_was_saved_with(windows, qtbot, tmp_path, stamp,
                                                             detected_again):
    w = windows()
    doc_id = _open(w, qtbot, _write_csv(tmp_path / "pore.csv"))
    if stamp:
        _calibrate(w, qtbot, doc_id, 1.0, stamp)
    _detect(w, qtbot, doc_id)                            # the run is stamped with the wrong unit
    _calibrate(w, qtbot, doc_id, 1.0, "nA")              # corrected; the numbers stay
    page = _plot(w, qtbot)
    _calibrate(w, qtbot, doc_id, 1000.0, "pA")
    if detected_again:
        _detect(w, qtbot, doc_id)                        # the figure still holds the first run
    _draw_again(page, qtbot)
    saved, first = _exported(page, tmp_path)
    assert saved == ["nA"] and abs(first) < 1

    page = _reopen(w, qtbot, windows, tmp_path / "s.nanoscope")

    assert _exported(page, tmp_path) == (["nA"], pytest.approx(first))
    _draw_again(page, qtbot)
    units, first = _exported(page, tmp_path)
    assert units == ["nA"] and abs(first) < 1
    assert "Median depth (nA)" in [page._hist_col.itemText(i) for i in range(page._hist_col.count())]


@pytest.mark.parametrize("edit", ["reject", "reject twice", "another recording"])
def test_an_edited_table_keeps_the_unit_after_update_plot(windows, qtbot, tmp_path, edit):
    """Rejecting an event gives the figure another table object, of the same run and gain."""
    w = windows()
    path = _write_csv(tmp_path / "pore.csv")
    doc_id = _open(w, qtbot, path)
    _calibrate(w, qtbot, doc_id, 1.0, "pA")
    _detect(w, qtbot, doc_id)
    _calibrate(w, qtbot, doc_id, 1.0, "nA")
    _plot(w, qtbot)
    _calibrate(w, qtbot, doc_id, 1000.0, "pA")
    page = _reopen(w, qtbot, windows, tmp_path / "s.nanoscope")
    w = windows.made[-1]
    doc_id = w._session.doc_id_for_source(str(path.resolve()))
    w._on_selection(doc_id, 0)
    qtbot.wait(100)

    for row in {"reject": [3], "reject twice": [3, 5]}.get(edit, []):
        table = w._session.results.get(doc_id, 0, "detect.schmitt").payload.df
        w._analysis_panel.set_event_accepted(int(table["event_id"].iloc[row]), False)
        qtbot.wait(100)
        w._analysis_explorer.toolbar().update_action.trigger()
        qtbot.wait(250)
    if edit == "another recording":
        other = _open(w, qtbot, _write_csv(tmp_path / "other.csv", seed=4))
        _calibrate(w, qtbot, other, 1.0, "nA")
        _detect(w, qtbot, other)
        w._on_selection(doc_id, 0)
        w._analysis_explorer.toolbar().update_action.trigger()
        qtbot.wait(250)

    page.set_sources([key for key, src in page._sources.items() if src.doc_id == doc_id][:1])
    _draw_again(page, qtbot)
    units, first = _exported(page, tmp_path)
    assert units == ["nA"] and abs(first) < 1
    assert "Median depth (nA)" in [page._hist_col.itemText(i) for i in range(page._hist_col.count())]


SCHMITT, CUSUM = "detect.schmitt", "detect.cusum"


def _run(w, qtbot, doc_id, detector):
    w._analysis_panel.detection_panel.set_detector(detector)
    qtbot.wait(100)
    with qtbot.waitSignal(w._analysis_controller.finished, timeout=60_000):
        w._analysis_panel.trigger_detection()
    qtbot.wait(100)
    assert w._session.results.get(doc_id, 0, detector) is not None


def _tick(w, qtbot, page, *detectors):
    page.set_sources([key for key, src in page._sources.items() if src.module_id in detectors])
    w._analysis_explorer.toolbar().update_action.trigger()
    qtbot.wait(250)


def _by_an_earlier_version(project):
    """What a version that saved no unit but the runs' own would have written."""
    state = load_project(project)
    del state.workspace.extra[WORKSPACE_KEY]
    save_project(project, state)


def _reopened_with_a_corrected_unit(windows, qtbot, tmp_path, *before, after=(), drawn=SCHMITT,
                                    first="pA", unit="nA", written=lambda project: None):
    """The recording's numbers are in ``unit``, but it said ``first`` while the detectors
    ``before`` ran; those ``after`` ran once it was corrected. The figure shows ``drawn`` (None:
    there is no figure), and the gain changed before the project was saved and opened again.
    ``written`` may change the project's file in between."""
    w = windows()
    path = _write_csv(tmp_path / "pore.csv")
    doc_id = _open(w, qtbot, path)
    if first:
        _calibrate(w, qtbot, doc_id, 1.0, first)
    for detector in before:
        _run(w, qtbot, doc_id, detector)
    _calibrate(w, qtbot, doc_id, 1.0, unit)
    for detector in after:
        _run(w, qtbot, doc_id, detector)
    if drawn is not None:
        _tick(w, qtbot, _plot(w, qtbot), drawn)
    _calibrate(w, qtbot, doc_id, 1000.0, "pA")
    project = tmp_path / "s.nanoscope"
    assert w._write_project(str(project))
    _stop(w)
    written(project)
    w = _open_project(qtbot, windows, project)
    page = None if drawn is None else _figure(w, qtbot)
    doc_id = w._session.doc_id_for_source(str(path.resolve()))
    w._on_selection(doc_id, 0)
    qtbot.wait(100)
    if drawn is None:
        page = _plot(w, qtbot)
    else:
        assert _exported(page, tmp_path)[0] == [unit]
    return w, doc_id, page


def test_undo_of_detect_again_brings_the_unit_back(windows, qtbot, tmp_path):
    """Detect again files a table of another gain under the same name; Undo the earlier one."""
    w, doc_id, page = _reopened_with_a_corrected_unit(windows, qtbot, tmp_path, "detect.schmitt")
    update = w._analysis_explorer.toolbar().update_action

    _detect(w, qtbot, doc_id)
    update.trigger()
    qtbot.wait(250)
    units, first = _exported(page, tmp_path)
    assert units == ["pA"] and abs(first) > 1

    w._act_undo.trigger()
    qtbot.wait(300)
    update.trigger()
    qtbot.wait(250)
    units, first = _exported(page, tmp_path)
    assert units == ["nA"] and abs(first) < 1


@pytest.mark.parametrize("before, after", [((CUSUM, SCHMITT), ()), ((CUSUM,), (SCHMITT,))])
def test_the_other_detectors_table_has_the_recordings_unit(windows, qtbot, tmp_path, before, after):
    """The figure saved Schmitt's table only, run before or after the unit was corrected.
    CUSUM's, ticked after the reopen, was measured under the same gain: one unit on the axis,
    not "mixed units"."""
    w, _doc_id, page = _reopened_with_a_corrected_unit(windows, qtbot, tmp_path, *before, after=after)

    _tick(w, qtbot, page, SCHMITT, CUSUM)

    drawn = {page._sources[key].module_id: page._units_of_source(page._sources[key])
             for key in page._figure_sources}
    assert drawn == {SCHMITT: "nA", CUSUM: "nA"}
    units, first = _exported(page, tmp_path)
    assert units == ["nA"] and abs(first) < 1


@pytest.mark.parametrize("first", ["pA", ""])
def test_the_project_remembers_the_unit_without_a_figure(windows, qtbot, tmp_path, first):
    """Every table of the earlier gain has the unit it was corrected to, whatever its run knew:
    on the Summary tab's own rule as in a new figure."""
    w, doc_id, page = _reopened_with_a_corrected_unit(windows, qtbot, tmp_path, SCHMITT,
                                                     after=(CUSUM,), drawn=None, first=first)
    results = w._session.results
    assert {quantity_display.result_units(w._session, results.get(doc_id, 0, detector))
            for detector in (SCHMITT, CUSUM)} == {"nA"}
    _tick(w, qtbot, page, SCHMITT, CUSUM)
    units, first = _exported(page, tmp_path)
    assert units == ["nA"] and abs(first) < 1


@pytest.mark.parametrize("first", ["pA", ""])
def test_a_runs_own_stamp_names_no_other_table(windows, qtbot, tmp_path, first):
    """A project of an earlier version says nowhere what the unit was corrected to. Schmitt's
    table can then only be named by its run, which knew the wrong unit; CUSUM's run knew the right
    one and must not follow it, here or after the figure of Schmitt's table alone was saved and
    opened again."""
    w, _doc_id, page = _reopened_with_a_corrected_unit(
        windows, qtbot, tmp_path, SCHMITT, after=(CUSUM,), drawn=None, first=first,
        written=_by_an_earlier_version)
    _tick(w, qtbot, page, SCHMITT)
    assert _exported(page, tmp_path)[0] == [first]
    _tick(w, qtbot, page, CUSUM)
    assert _exported(page, tmp_path)[0] == ["nA"]
    assert "Median depth (nA)" in [page._hist_col.itemText(i) for i in range(page._hist_col.count())]

    _tick(w, qtbot, page, SCHMITT)
    page = _reopen(w, qtbot, windows, tmp_path / "again.nanoscope")
    w = windows.made[-1]
    assert _exported(page, tmp_path)[0] == [first]
    _tick(w, qtbot, page, CUSUM)
    assert _exported(page, tmp_path)[0] == ["nA"]


def _names(page, unit):
    """The range labels and the column picker, which are not redrawn by an export."""
    wrong = {"pA": "nA", "nA": "pA"}[unit]
    shown = page._range_labels["xmin"].text()
    depth = [page._hist_col.itemText(i) for i in range(page._hist_col.count())]
    return unit in shown and wrong not in shown and f"Median depth ({unit})" in depth


def test_a_unit_corrected_after_reopening_outlives_the_recording(windows, qtbot, tmp_path):
    """The project was saved while the unit was wrong, so it holds the wrong name. Corrected in the
    reopened project, before a gain change and before the recording is closed and opened again, the
    unit goes with the figure, its duplicate and the project saved next."""
    path = _write_csv(tmp_path / "pore.csv")
    w = windows()
    doc_id = _open(w, qtbot, path)
    _calibrate(w, qtbot, doc_id, 1.0, "pA")
    _detect(w, qtbot, doc_id)
    page = _plot(w, qtbot)
    assert _exported(page, tmp_path)[0] == ["pA"]
    page = _reopen(w, qtbot, windows, tmp_path / "wrong.nanoscope")
    w = windows.made[-1]
    doc_id = w._session.doc_id_for_source(str(path.resolve()))
    _calibrate(w, qtbot, doc_id, 1.0, "nA")
    _calibrate(w, qtbot, doc_id, 1000.0, "pA")
    w._confirm_close_discarding_events = lambda _docs: True
    w._close_document(doc_id)
    qtbot.wait(200)
    _open(w, qtbot, path)
    _draw_again(page, qtbot)
    units, first = _exported(page, tmp_path)
    assert units == ["nA"] and abs(first) < 1 and _names(page, "nA")

    owner = w._figure_workspace
    original = owner.most_recent("distributions")
    copy = owner.duplicate(original)
    qtbot.wait(300)
    _draw_again(owner.page(copy), qtbot)
    assert _exported(owner.page(copy), tmp_path)[0] == ["nA"] and _names(owner.page(copy), "nA")
    page = _reopen(w, qtbot, windows, tmp_path / "right.nanoscope", original)
    _draw_again(page, qtbot)
    assert _exported(page, tmp_path)[0] == ["nA"] and _names(page, "nA")


def test_a_figure_put_aside_has_the_unit_corrected_since(windows, qtbot, tmp_path):
    """Only the latest figures stay in memory. One put aside was saved with the name it had then."""
    w = windows()
    doc_id = _open(w, qtbot, _write_csv(tmp_path / "pore.csv"))
    _calibrate(w, qtbot, doc_id, 1.0, "pA")
    _detect(w, qtbot, doc_id)
    _plot(w, qtbot)
    owner = w._figure_workspace
    first = copy = owner.most_recent("distributions")
    while owner.page(first) is not None:
        copy = owner.duplicate(copy)
        qtbot.wait(100)
    _calibrate(w, qtbot, doc_id, 1.0, "nA")
    _calibrate(w, qtbot, doc_id, 1000.0, "pA")

    page = _reopen(w, qtbot, windows, tmp_path / "s.nanoscope", first)

    _draw_again(page, qtbot)
    units, left = _exported(page, tmp_path)
    assert units == ["nA"] and abs(left) < 1 and _names(page, "nA")


@pytest.mark.parametrize("by_hand", [False, True], ids=["still away", "opened by hand"])
def test_a_save_while_the_recording_was_away_loses_no_unit(windows, qtbot, tmp_path, by_hand):
    """The figure shows Schmitt's table. Opened and saved once while the recording's file is away,
    the project still knows the unit of CUSUM's table when the file is back, also when the file
    came back in time to be opened by hand before the save."""
    path = _write_csv(tmp_path / "pore.csv")
    w = windows()
    doc_id = _open(w, qtbot, path)
    _calibrate(w, qtbot, doc_id, 1.0, "pA")
    for detector in (CUSUM, SCHMITT):
        _run(w, qtbot, doc_id, detector)
    _calibrate(w, qtbot, doc_id, 1.0, "nA")
    _tick(w, qtbot, _plot(w, qtbot), SCHMITT)
    _calibrate(w, qtbot, doc_id, 1000.0, "pA")
    assert w._write_project(str(tmp_path / "a.nanoscope"))
    _stop(w)

    away = path.rename(tmp_path / "away.csv")
    w = _open_project(qtbot, windows, tmp_path / "a.nanoscope")
    assert not w._session.documents()
    assert _exported(_figure(w, qtbot), tmp_path)[0] == ["nA"]
    if by_hand:
        away.rename(path)
        _open(w, qtbot, path)
    assert w._write_project(str(tmp_path / "b.nanoscope"))
    _stop(w)

    if not by_hand:
        away.rename(path)
    w = _open_project(qtbot, windows, tmp_path / "b.nanoscope")
    page = _figure(w, qtbot)
    _tick(w, qtbot, page, SCHMITT, CUSUM)
    units, first = _exported(page, tmp_path)
    assert len(page._figure_sources) == 2 and units == ["nA"] and abs(first) < 1


@pytest.mark.parametrize("damaged", [{"pore.csv": "nA"}, [5]], ids=["the section", "an entry"])
def test_a_damaged_memory_of_units_is_said_once_and_kept(windows, qtbot, tmp_path, damaged):
    """The project opens without it: the table is named by its run, as in an older project."""
    def damage(project):
        state = load_project(project)
        state.workspace.extra[WORKSPACE_KEY] = damaged
        save_project(project, state)

    w, doc_id, _page = _reopened_with_a_corrected_unit(windows, qtbot, tmp_path, SCHMITT,
                                                      drawn=None, written=damage)
    assert w._info_bar._label.text().count("earlier calibrations") == 1, w._info_bar._label.text()
    table = w._session.results.get(doc_id, 0, SCHMITT)
    assert quantity_display.result_units(w._session, table) == "pA"
    assert w._write_project(str(tmp_path / "again.nanoscope"))
    extra = load_project(tmp_path / "again.nanoscope").workspace.extra
    assert damaged in (extra[WORKSPACE_KEY], extra.get(WORKSPACE_KEY + "_unreadable"))


def test_undo_after_reopening_gives_the_older_table_its_unit_back(windows, qtbot, tmp_path):
    """Going back to the older gain under the wrong unit names its table so; Undo takes that back."""
    w, doc_id, page = _reopened_with_a_corrected_unit(windows, qtbot, tmp_path, SCHMITT)
    _calibrate(w, qtbot, doc_id, 1.0, "pA")
    _draw_again(page, qtbot)
    assert _exported(page, tmp_path)[0] == ["pA"]
    w._act_undo.trigger()
    qtbot.wait(300)
    assert w._session.calibration(doc_id, 0).fingerprint() == (1000.0, 0.0)
    _draw_again(page, qtbot)
    assert _exported(page, tmp_path)[0] == ["nA"] and _names(page, "nA")


@pytest.mark.parametrize("stamp", ["", "pA"])
def test_a_unit_set_after_the_plot_outlives_the_recording(windows, qtbot, tmp_path, stamp):
    w = windows()
    doc_id = _open(w, qtbot, _write_csv(tmp_path / "pore.csv"))
    if stamp:
        _calibrate(w, qtbot, doc_id, 1.0, stamp)
    _detect(w, qtbot, doc_id)
    page = _plot(w, qtbot)
    _calibrate(w, qtbot, doc_id, 1.0, "nA")              # no Update plot after it
    _open(w, qtbot, _write_csv(tmp_path / "other.csv", seed=4))
    w._session.close_document(doc_id)
    qtbot.wait(200)

    _draw_again(page, qtbot)

    units, first = _exported(page, tmp_path)
    assert units == ["nA"] and abs(first) < 1
    assert "declares none" not in page.details_text()


@pytest.mark.parametrize("column, unit, said", [
    ("study_peak_depth_pA", "", "units unknown"), ("study_area_pA_s", "", "units unknown"),
    ("depth_pA", "", "units unknown"), ("study_peak_depth_pA", "nA", "nA"),
    ("snr", "", "unitless"), ("study_fraction", "", "unitless")])
def test_curve_fit_names_a_study_current_as_the_pickers_do(column, unit, said):
    assert unit_words(column, unit) == said


@pytest.mark.parametrize("label, held, stamp, manual, unit", [
    ("nA", "pA", "pA", False, "nA"),                     # what the recording called it goes first
    (None, "nA", "pA", False, "nA"),                     # then the figure's name for these rows
    (None, None, "pA", False, "pA"),                     # then their run
    ("", None, "pA", False, "pA"), ("", "nA", "pA", False, "pA"),
    ("", None, "pA", True, ""), (None, None, None, False, "")])
def test_who_names_a_table_of_an_earlier_gain(label, held, stamp, manual, unit):
    session = SimpleNamespace(
        calibration=lambda doc_id, channel: SimpleNamespace(fingerprint=lambda: (2.0, 0.0)),
        unit_label_under=lambda doc_id, channel, fingerprint: label)
    assert quantity_display.stored_units(session, "d", 0, (1.0, 0.0), stamp, manual=manual,
                                         held=held) == unit


class _Payload:
    """A table that counts how often its provenance is read: each read counts its flags."""

    def __init__(self):
        self.reads = 0

    @property
    def provenance(self):
        self.reads += 1
        return {"units": "pA"}


@pytest.mark.parametrize("measured, unit, reads", [((1.0, 0.0), "nA", 0), ((2.0, 0.0), "pA", 1)])
def test_naming_a_table_reads_its_stamp_only_for_another_gain(measured, unit, reads):
    calibration = SimpleNamespace(fingerprint=lambda: (1.0, 0.0), target_units="nA")
    session = SimpleNamespace(
        calibration=lambda doc_id, channel: calibration,
        unit_label_under=lambda doc_id, channel, fingerprint: None,
        document=lambda doc_id: SimpleNamespace(
            meta=SimpleNamespace(channels=[SimpleNamespace(raw_units="")])))
    payload = _Payload()
    result = SimpleNamespace(doc_id="d", channel=0, payload=payload,
                             calibration_fingerprint=measured)

    assert quantity_display.result_units(session, result) == unit
    assert payload.reads == reads
