"""Open Project on a folder that was moved, or sent by a colleague, with its recordings.

The owner's case (2026-12-23): a project from another Mac opened empty although its recording
sat in the same folder. The matching rules are pinned in
``tests/core/test_project_relocation.py``; this drives a real MainWindow.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import zipfile
from pathlib import Path

import pytest
from PySide6 import QtWidgets
from pandas.testing import assert_frame_equal

from nanoscope.core.project import DocumentRef, ProjectState, save_project
from nanoscope.gui.analysis_explorer import PAGE_DISTRIBUTIONS
from nanoscope.gui.main_window import MainWindow

from .test_project_io import _fresh_window, _live, _make_source_project


def _reopen(qtbot, project: Path) -> MainWindow:
    window = _fresh_window(qtbot)
    with qtbot.waitSignal(window.projectRestored, timeout=30_000):
        window._open_project(str(project))
    qtbot.wait(50)
    return window


def _quiet(window: MainWindow) -> None:
    window._analysis_controller.abort()
    window._controller.abort()
    window._dirty = False


def _banner(window: MainWindow) -> str:
    return "" if window._info_bar.isHidden() else window._info_bar._label.text()


@pytest.fixture
def moved(qapp, qtbot, tmp_path):
    """A full project and its two recordings, in a folder that has since been renamed."""
    home = tmp_path / "colleague"
    home.mkdir()
    ctx = _make_source_project(qtbot, home)
    for sidecar in home.glob("*.npcal.json"):
        sidecar.unlink()                    # what comes back came from the project
    here = tmp_path / "received"
    home.rename(here)
    return ctx, here


def test_a_moved_project_opens_whole(qtbot, moved):
    ctx, here = moved
    window = _reopen(qtbot, here / "session.nanoscope")
    sess = window._session
    a, b = _live(sess, here / "pore_a.csv"), _live(sess, here / "pore_b.csv")
    assert a is not None and b is not None
    assert window._carried_over is None, "a record was left behind under the old path"

    assert sess.calibration(a, ctx["ch_a"]).gain == 0.5
    assert sess.calibration(b, ctx["ch_b"]).gain == 2.0
    layer = sess.layer(f"{b}#{ctx['ch_b']}")
    assert (layer.color, layer.visible, layer.time_offset_s) == ("#E57373", False, 0.25)
    for doc, ch, frame in ((a, ctx["ch_a"], ctx["df_a"]), (b, ctx["ch_b"], ctx["df_b"])):
        assert_frame_equal(sess.results.get(doc, ch, "detect.schmitt").payload.df, frame)
    assert window._analysis_panel._stale.isHidden()

    measured = window._analysis_panel.measure_panel.measurements_df
    assert set(measured["doc_key"]) == {str((here / "pore_a.csv").resolve())}
    assert_frame_equal(measured.drop(columns="doc_key"), ctx["meas"].drop(columns="doc_key"))

    text = _banner(window)
    assert "2 recording(s) were not at the path stored in the project" in text
    assert "could not be found" not in text
    assert not window._dirty

    # A save records where they are now, and the next open has nothing to say about it.
    assert window._save_project() is True
    _quiet(window)
    with zipfile.ZipFile(here / "session.nanoscope") as archive:
        manifest = archive.read("manifest.json").decode()
    assert "/colleague/" not in manifest
    assert {Path(d["path"]).parent for d in json.loads(manifest)["documents"]} == {here.resolve()}
    again = _reopen(qtbot, here / "session.nanoscope")
    assert "were not at the path" not in _banner(again)
    _quiet(again)


def test_a_reexported_namesake_is_refused_and_the_work_is_kept(qtbot, moved):
    ctx, here = moved
    path = here / "pore_b.csv"
    path.write_text(path.read_text().replace("100", "101"))
    window = _reopen(qtbot, here / "session.nanoscope")
    assert len(window._session.documents()) == 1
    assert len(window._carried_over["results"]) == 1
    text = _banner(window)
    assert "“pore_b.csv” beside the project was not used" in text
    assert "1 source file(s) could not be found: pore_b.csv." in text
    assert "beside the project file, or back at the same path, and reopen" in text
    _quiet(window)


def test_a_saved_figure_is_as_current_as_it_was_before_the_move(qapp, qtbot, tmp_path,
                                                               monkeypatch):
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda _parent, title, text, *a, **k: pytest.fail(f"{title}: {text}"))
    home = tmp_path / "colleague"
    home.mkdir()
    ctx = _make_source_project(qtbot, home)
    author = _reopen(qtbot, Path(ctx["proj"]))
    author._open_plots()
    plots = author._plots_window
    plots.set_sources(list(plots._sources))      # both recordings and the hand measurements
    plots.set_plot_type("Histogram")
    plots.set_histogram_column("dwell_s")
    plots._plot_btn.click()
    qtbot.wait(50)
    assert author._save_analysis_figure(PAGE_DISTRIBUTIONS, "Dwell") is not None
    status = [author._figure_status(f) for f in author._figure_entries()]
    assert status and status[0][0] == "Current", status
    drawn = plots._plot_data()
    assert author._save_project() is True
    _quiet(author)

    here = tmp_path / "received"
    home.rename(here)
    window = _reopen(qtbot, here / "session.nanoscope")
    assert [window._figure_status(f) for f in window._figure_entries()] == status
    # The open plot comes back too, from its frozen inputs, and draws the same events.
    window._open_plots()
    qtbot.wait(50)
    assert_frame_equal(window._plots_window._plot_data(), drawn)
    assert "unsupported" not in _banner(window) and "changed" not in _banner(window)
    _quiet(window)


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0,
                    reason="needs a folder this user may not search")
def test_a_path_inside_another_accounts_folder_is_a_missing_file(qapp, qtbot, tmp_path):
    """``Path.exists`` raises there, which left the window stuck in a restore that never ended."""
    locked = tmp_path / "their-desktop"
    locked.mkdir()
    project = tmp_path / "p.nanoscope"
    save_project(project, ProjectState(documents=[DocumentRef(str(locked / "run1.abf"))]))
    locked.chmod(0)
    try:
        window = _reopen(qtbot, project)
        assert "1 source file(s) could not be found: run1.abf." in _banner(window)
        assert window._restoring is False
        _quiet(window)
    finally:
        locked.chmod(0o700)
