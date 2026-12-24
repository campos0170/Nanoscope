"""S11-43: for a recording that declares no unit, Distributions printed pA beside the fitted
depth on the figure, in Details and in the CSV's unit columns."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from nanoscope.analysis import modules
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0


def _trace() -> np.ndarray:
    rng = np.random.default_rng(1)
    x = np.full(400_000, 100.0) + rng.normal(0.0, 1.5, 400_000)
    starts = np.linspace(5_000, 390_000, 120).astype(int)
    dwell = np.clip((rng.exponential(0.002, 120) + 0.0006) * FS, 60, 2500).astype(int)
    for start, samples in zip(starts, dwell):
        x[start:start + samples] -= 30.0 * (1 + 0.1 * rng.standard_normal())
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.fixture
def window(qapp, qtbot):
    modules.register_all()
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._controller.abort()
    w._batch_controller.abort()
    w._dirty = False


def _fitted_depth_page(window, qtbot, tmp_path, units: str):
    arr = _trace()
    info = ChannelInfo(index=0, name="current", raw_units=units, kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=tmp_path / "pore.dat", format_name="synthetic", n_samples=arr.size,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    doc_id = window._session.add_document(TraceDocument(meta=meta, channels=(arr,)))
    window._create_default_layers(window._session.document(doc_id))
    window._on_selection(doc_id, 0)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        window._analysis_panel.trigger_detection()
    window._act_plots.trigger()
    qtbot.wait(100)
    page = window._plots_window
    page.set_histogram_column("depth_pA")
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.wait(300)
    page.set_fit("gaussian-mixture")
    qtbot.waitUntil(lambda: "μ" in page._fit_label_item.plain_text(), timeout=30_000)
    return page


def test_a_unit_less_recording_is_never_called_pa(window, qtbot, tmp_path):
    page = _fitted_depth_page(window, qtbot, tmp_path, "")
    assert not re.search(r"\bpA\b", page._fit_label_item.plain_text())
    # The fit lines of Details (the detection advisories under them are worded elsewhere).
    fit_lines = [line for line in page.details_text().splitlines()
                 if line.strip().startswith(("μ =", "95% CI"))]
    assert fit_lines and not [line for line in fit_lines if re.search(r"\bpA\b", line)]
    assert "Units of depth_pA unknown" in page.details_text()
    assert "Median depth (units unknown)" in [page._hist_col.itemText(i)
                                              for i in range(page._hist_col.count())]
    target = tmp_path / "depth.csv"
    page.export_data(str(target))
    data = pd.read_csv(target, keep_default_na=False)
    for column in ("depth_pA_display_unit", "bin_left_display_unit", "bin_right_display_unit"):
        assert set(data[column]) <= {""}, column


def test_a_recording_in_pa_still_says_pa(window, qtbot, tmp_path):
    page = _fitted_depth_page(window, qtbot, tmp_path, "pA")
    assert " pA" in page._fit_label_item.plain_text()
    assert "unknown" not in page.details_text().split("\n")[0]
    assert "Median depth (pA)" in [page._hist_col.itemText(i)
                                   for i in range(page._hist_col.count())]
