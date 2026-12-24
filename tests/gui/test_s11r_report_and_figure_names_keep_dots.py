"""A dot in a name the user types is part of the name, in the exports that write several files too.

"Zn 0.5mM" and "Zn 0.1mM", typed without an extension, are two exports. The Subpopulations report
and a saved figure's *Figure…* and *Bundle…* cut both at the dot, so the second replaced the
first; the analysis pages' *Bundle…* refused such a name instead of adding ``.zip``.
"""
from __future__ import annotations

import os
import zipfile
from types import SimpleNamespace

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis import iv, subpop_report
from nanoscope.gui import plot_export_options
from nanoscope.gui.analysis_explorer import PAGE_IV
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.plot_export_options import resolve_export_options


def _report(text: str) -> SimpleNamespace:
    return SimpleNamespace(meta={}, warnings=(), headline=lambda: "h", text=lambda: text,
                           tables=lambda: {"events": pd.DataFrame({"which": [text]})},
                           quantification=None)


def test_two_dotted_report_names_are_two_reports(tmp_path):
    for name in ("Zn 0.5mM", "Zn 0.1mM"):
        written = subpop_report.write_report(_report(name), tmp_path / name)
        assert set(written.values()) == set(subpop_report.report_paths(tmp_path / name, ["events"]))

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "Zn 0.1mM.meta.json", "Zn 0.1mM.txt", "Zn 0.1mM_events.csv",
        "Zn 0.5mM.meta.json", "Zn 0.5mM.txt", "Zn 0.5mM_events.csv"]
    for name in ("Zn 0.5mM", "Zn 0.1mM"):
        assert (tmp_path / f"{name}.txt").read_text(encoding="utf-8") == name


@pytest.mark.parametrize("typed", ["Zn 0.5mM", "Zn 0.5mM.txt", "Zn 0.5mM.TXT", "Zn 0.5mM.csv",
                                   "Zn 0.5mM.meta.json"])
def test_an_ending_the_report_writes_is_not_doubled(tmp_path, typed):
    assert [p.name for p in subpop_report.report_paths(tmp_path / typed, ["events"])] == [
        "Zn 0.5mM.txt", "Zn 0.5mM.meta.json", "Zn 0.5mM_events.csv"]


@pytest.fixture
def window(qapp, qtbot):
    win = MainWindow(recovery_enabled=False)
    qtbot.addWidget(win)
    win._open_iv()
    win._iv_window._points = [iv.IVPoint(v, 100 * v + 2, "pA", "measured", str(i), f"run {i}")
                              for i, v in enumerate((-.2, -.5, -.8, -1.0))]
    win._iv_window._redraw()
    qtbot.wait(20)
    yield win
    win._dirty = False
    if win._figure_library is not None:
        win._figure_library.close()


@pytest.fixture
def typed(monkeypatch, tmp_path):
    """Types a name into every save dialog, and records what the overwrite question says."""
    asked: list[str] = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec",
                        lambda box: asked.append(box.informativeText()) or 0)

    def type_name(name: str) -> list[str]:
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            lambda *a, **k: (str(tmp_path / name), ""))
        return asked
    return type_name


def test_a_saved_figure_s_bundle_and_picture_keep_the_name(window, typed, tmp_path, monkeypatch):
    window._save_analysis_figure(PAGE_IV, "I–V")
    library = window._figure_library
    written = []
    for name in ("Zn 0.5mM", "Zn 0.1mM"):
        asked = typed(name)
        written.append(library.export_current(bundle=True))
        monkeypatch.setattr(
            plot_export_options, "choose_export_options",
            lambda parent, size, **k: resolve_export_options(size, extension=".svg", native=True))
        written.append(library.export_current())

    assert [path and path.name for path in written] == [
        "Zn 0.5mM.zip", "Zn 0.5mM.svg", "Zn 0.1mM.zip", "Zn 0.1mM.svg"]
    assert all(zipfile.is_zipfile(path) for path in written[::2])
    assert asked == []
    assert library.export_current(bundle=True) is None      # the question is answered No
    (question,) = asked
    assert "Zn 0.1mM.zip" in question and "0.5mM" not in question


def test_an_analysis_page_s_bundle_takes_a_dotted_name(window, typed, tmp_path, monkeypatch):
    refused = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: refused.append(a[-1])))
    typed("Zn 0.5mM")

    out = window._export_analysis_bundle(PAGE_IV)

    assert not refused
    assert out == tmp_path / "Zn 0.5mM.zip" and zipfile.is_zipfile(out)
