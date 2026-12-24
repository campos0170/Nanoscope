"""The limits Details names and the dashed line marks are those of the fit on screen.

A dwell fit is cut half a sample below the shortest dwell the detector keeps. A figure restored from
a project shows its saved fit without fitting it again, and that fit may have been made with other
limits (at the gate itself), so while it is shown the limits come from the fit. The Fit box's
tooltip names the same limit.
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import Qt

from nanoscope.core.session import Session
from nanoscope.gui.plots_panel import PlotsWindow

FS = 50_000.0
GATE_S = 1.0 / FS                                   # min_dwell_s: one sample
LIMIT_S = 0.5 / FS
MAX_S = 10.0 / FS


def _frame(seed: int, n: int = 800) -> pd.DataFrame:
    q = np.exp(-1.0 / 5.0)                          # five samples
    counts = np.random.default_rng(seed).geometric(1.0 - q, n)
    return pd.DataFrame({"dwell_s": counts / FS, "accepted": counts <= 10,
                         "filter_limited": np.zeros(n, dtype=bool)})


def _window(qtbot, *, max_s=None, names=("run",)) -> PlotsWindow:
    w = PlotsWindow(Session())
    qtbot.addWidget(w)
    prov = {"min_dwell_s": GATE_S, "fs": FS}
    if max_s is not None:
        prov["max_dwell_s"] = max_s
    frames = {name: _frame(seed) for seed, name in enumerate(names)}
    if max_s is None:
        for frame in frames.values():
            frame["accepted"] = True
    w.set_data(frames, {name: dict(prov) for name in names})
    for row in range(w._source_list.count()):       # every source overlaid
        w._source_list.item(row).setCheckState(Qt.Checked)
    assert w.selected_source_keys() == list(names)
    w.set_plot_type("Histogram")
    w.set_histogram_column("dwell_s")
    w.set_fit("exponential")
    return w


def _saved_at_the_gate(fit) -> None:
    """``fit`` as a file holds it whose limits are the gate and Max dwell themselves."""
    fit.meta["t_min"] = GATE_S
    fit.meta["t_min_source"] = "min_dwell_s"
    if fit.meta.get("t_max") is not None:
        fit.meta["t_max"] = MAX_S


def _lines(w: PlotsWindow, words: str) -> list[str]:
    return [ln for ln in w.details_text().splitlines() if words in ln]


def _marked_at(w: PlotsWindow) -> float:
    at = float(w._limit_line.value())
    return 10.0 ** at if w._hist_logx.isChecked() else at


def test_a_restored_fit_made_at_the_gate_is_marked_at_the_gate(qtbot):
    w = _window(qtbot)
    _saved_at_the_gate(w.fit_result())

    w._render_workspace_snapshot()

    assert _lines(w, "restored snapshot; not recomputed")
    assert _lines(w, "detection limit t_min") == ["detection limit t_min = 2e-05 s (from min_dwell_s)"]
    assert _marked_at(w) == pytest.approx(GATE_S, rel=1e-9)

    w._redraw()                                     # fitted again: the table's own limit

    assert _lines(w, "detection limit t_min") == [
        "detection limit t_min = 1e-05 s (from min_dwell_s), half a sample below the shortest "
        "dwell kept (2e-05 s)"]
    assert _marked_at(w) == pytest.approx(LIMIT_S, rel=1e-9)


def test_a_restored_fit_made_half_a_sample_below_keeps_saying_so(qtbot):
    w = _window(qtbot)

    w._render_workspace_snapshot()

    assert _lines(w, "detection limit t_min") == [
        "detection limit t_min = 1e-05 s (from min_dwell_s), half a sample below the shortest "
        "dwell kept (2e-05 s)"]
    assert _marked_at(w) == pytest.approx(LIMIT_S, rel=1e-9)


def test_each_restored_source_is_named_with_the_limit_of_its_own_fit(qtbot):
    w = _window(qtbot, names=("old", "new"))
    _saved_at_the_gate(w.fit_results()["old"])

    w._render_workspace_snapshot()

    lines = _lines(w, "detection limit t_min")
    assert lines[0] == "old: detection limit t_min = 2e-05 s (from min_dwell_s)", lines
    assert lines[1].startswith("new: detection limit t_min = 1e-05 s (from min_dwell_s), half"), lines


def test_the_upper_limit_is_named_while_the_fit_on_screen_uses_it(qtbot):
    w = _window(qtbot, max_s=MAX_S)
    upper = ("upper limit t_max = 0.00021 s (from max_dwell_s), half a sample above the longest "
             "dwell kept (0.0002 s)")
    assert _lines(w, "upper limit") == [upper]
    assert float(w.fit_result().meta["t_max"]) == pytest.approx(10.5 / FS, rel=1e-12)

    w._render_workspace_snapshot()
    assert _lines(w, "upper limit") == [upper]

    _saved_at_the_gate(w.fit_result())              # cut at Max dwell itself
    w._render_workspace_snapshot()
    assert _lines(w, "upper limit") == []


def test_the_fit_box_tooltip_names_the_limit_the_fit_uses(qtbot):
    w = PlotsWindow(Session())
    qtbot.addWidget(w)

    tip = " ".join(w._fit_combo.toolTip().split())

    assert "cut half a sample below the shortest dwell the detector keeps" in tip
    assert "condition on the detector's min_dwell_s" not in tip
