"""S11-87: the Subpopulations report calls the Manual table "Manual", not "detect.manual".

Both the report window's "Detector:" line and the sentence that says the colouring is held used a
private name table without it. Synthetic data only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis import subpop_report as SR
from nanoscope.analysis.modules import detection_signal
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
N = 420_000
SCHMITT = "detect.schmitt"
MANUAL = "detect.manual"
NAMES = {SCHMITT: "Schmitt", MANUAL: "Manual"}


class _Cheap(SR.SubpopConfig):
    def __init__(self, **kw):
        kw.setdefault("k_grid", (1, 2, 3))
        kw.setdefault("n_splits", 2)
        kw.setdefault("n_boot", 0)
        super().__init__(**kw)


@pytest.mark.parametrize("made_from", [SCHMITT, MANUAL])
def test_both_tables_are_named_by_name(qtbot, tmp_path, made_from):
    rng = np.random.default_rng(3)
    x = np.full(N, 100.0) + rng.normal(0.0, 1.5, N)
    spans = [(2_000 + 4_000 * i, 2_000 + 4_000 * i + int(rng.integers(60, 600)))
             for i in range(100)]
    for start, stop in spans:
        x[start:stop] -= float(rng.uniform(15.0, 45.0))
    csv = tmp_path / "pore_a.csv"
    pd.DataFrame({"time": np.arange(N) / FS, "current": x}).to_csv(csv, index=False)

    win = MainWindow(recovery_enabled=False)
    qtbot.addWidget(win)
    win.resize(1440, 880)
    win.show()
    with qtbot.waitSignal(win._session.documentOpened, timeout=60_000):
        win.open_paths([str(csv)])
    qtbot.wait(300)
    doc_id = win._session.doc_id_for_source(str(csv.resolve()))
    win._on_selection(doc_id, 0)
    panel = win._analysis_panel
    panel._detection.min_dwell_s.setValue(3e-4)
    with qtbot.waitSignal(win._analysis_controller.finished, timeout=60_000):
        panel.trigger_detection()
    qtbot.wait(100)

    # The Manual table, drawn by hand, so that it can be a report's source and be on screen.
    selector = panel._result_selector
    selector.setCurrentIndex(selector.findData(MANUAL))
    qtbot.wait(200)
    for start, stop in spans:
        panel.add_manual_event(doc_id, 0, start, stop)
    qtbot.wait(200)
    selector.setCurrentIndex(selector.findData(made_from))
    qtbot.wait(200)
    res = win._session.results.get(doc_id, 0, made_from)
    assert panel.current_detection() is res

    raw = np.asarray(win._session.calibrated(doc_id, 0).data)
    provenance = dict(res.payload.provenance or {})
    signal = detection_signal(raw, FS, provenance)
    report = SR.run_subpopulations(
        signal, raw, FS, res.payload.accepted, recording=csv.name, duration_s=N / FS,
        config=_Cheap(polarity=SR.polarity_for_features(provenance.get("polarity"))))
    win._subpop_signal_pending = signal
    win._subpop_accepted_ids_pending = frozenset(int(e) for e in res.payload.accepted.df["event_id"])
    win._subpop_source_recipe_pending = win._subpop_result_recipe(res)
    win._subpop_target = res
    win._on_subpop_finished(report)
    qtbot.wait(200)
    source_line = " ".join(win._subpop_window._source_label.text().split())
    assert f"Detector: {NAMES[made_from]}" in source_line, source_line

    other = MANUAL if made_from == SCHMITT else SCHMITT
    selector.setCurrentIndex(selector.findData(other))
    qtbot.wait(300)
    state, reason = win._subpop_state()
    assert state == "away", (state, reason)
    assert f"describes the {NAMES[made_from]} detection" in reason, reason
    assert f"the {NAMES[other]} detection is on screen" in reason, reason
    win._analysis_controller.abort()
    win._controller.abort()
