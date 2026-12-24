"""S11-09: the Events table headed a recording's own currents "(pA)" whatever its unit was, and
so did the Distributions Column list. A channel declared in nA read a thousand-fold off, and one
that declares nothing was called pA beside a Summary that said "units unknown"."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import Qt

from nanoscope.analysis import modules
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow

FS = 50_000.0
N = 250_000
CURRENT_COLUMNS = ("baseline_pA", "depth_pA", "max_dev_pA", "mean_dev_pA")


def _signal(scale: float) -> np.ndarray:
    rng = np.random.default_rng(7)
    x = np.full(N, 1000.0, dtype=np.float64) + rng.normal(0.0, 8.0, N)
    for i in range(28):
        start = 4_000 + i * 8_000
        x[start:start + 30 + int(rng.exponential(120))] -= 150.0 + 12.0 * (i % 9)
    return (x * scale).astype(np.float32)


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


def _open(window, tmp_path, units: str, scale: float = 1.0) -> str:
    path = tmp_path / "recording.dat"
    path.write_bytes(b"synthetic " * 64)
    info = ChannelInfo(index=0, name="current", raw_units=units, kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=N, sample_rate_hz=FS,
                         rate_provenance=Provenance.FILE_META, t0_s=0.0, channels=(info,))
    document = TraceDocument(meta=meta, channels=(_signal(scale),))
    doc_id = window._session.add_document(document)
    window._create_default_layers(window._session.document(doc_id))
    window._on_selection(doc_id, 0)
    return doc_id


def _open_and_detect(window, qtbot, tmp_path, units: str, scale: float = 1.0) -> str:
    doc_id = _open(window, tmp_path, units, scale)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        window._analysis_panel.trigger_detection()
    qtbot.wait(60)
    return doc_id


def _headers(window) -> dict[str, str]:
    model = window._analysis_panel._table._model
    return {name: model.headerData(i, Qt.Horizontal) for i, name in enumerate(model._columns)}


@pytest.mark.parametrize("units, scale, said, charge", [
    ("pA", 1.0, "pA", "pA*s"),
    ("nA", 1e-3, "nA", "nA*s"),
    ("", 1.0, "units unknown", "units unknown"),
], ids=["pA", "nA", "undeclared"])
def test_events_headers_name_the_recording_unit(window, qtbot, tmp_path, units, scale, said,
                                                charge):
    _open_and_detect(window, qtbot, tmp_path, units, scale)
    headers = _headers(window)
    assert [headers[c] for c in CURRENT_COLUMNS] == [
        f"Baseline current ({said})", f"Median depth ({said})",
        f"Peak excursion ({said})", f"Mean excursion ({said})"]
    assert headers["ecd_pA_s"] == f"Integrated charge deficit ({charge})"


def test_a_label_edit_renames_the_headers_and_a_gain_edit_does_not(window, qtbot, tmp_path):
    doc_id = _open_and_detect(window, qtbot, tmp_path, "")
    session = window._session
    session.set_calibration(doc_id, 0, replace(session.calibration(doc_id, 0), target_units="nA"),
                            write_sidecar=False)
    assert _headers(window)["depth_pA"] == "Median depth (nA)"
    # The rows are the old gain's numbers, so they keep the unit that calibration was last
    # called by (nA, declared after the run), whatever the channel is called now.
    now = session.calibration(doc_id, 0)
    session.set_calibration(doc_id, 0, replace(now, gain=now.gain * 1000.0, target_units="pA"),
                            write_sidecar=False)
    assert _headers(window)["depth_pA"].removesuffix(" ⚠") == "Median depth (nA)"


@pytest.mark.parametrize("units", ["pA", "nA"])
def test_a_unit_set_before_the_first_detection_reaches_the_empty_table(window, tmp_path, units):
    doc_id = _open(window, tmp_path, "")
    assert _headers(window)["depth_pA"] == "Median depth (units unknown)"
    session = window._session
    session.set_calibration(doc_id, 0, replace(session.calibration(doc_id, 0), target_units=units),
                            write_sidecar=False)
    assert _headers(window)["depth_pA"] == f"Median depth ({units})"
    summary = window._analysis_panel._stats.summary_table
    captions = [summary.verticalHeaderItem(i).text() for i in range(summary.rowCount())]
    assert [c for c in captions if c.startswith("median depth") and f"({units}" in c], captions


def test_distributions_names_a_declared_na(window, qtbot, tmp_path):
    _open_and_detect(window, qtbot, tmp_path, "nA", 1e-3)
    window._act_plots.trigger()
    qtbot.wait(100)
    plots = window._plots_window
    plots.set_histogram_column("depth_pA")
    window._analysis_explorer.toolbar().update_action.trigger()
    qtbot.wait(300)
    plots.set_fit("gaussian-mixture")
    qtbot.waitUntil(lambda: "μ" in plots._fit_label_item.plain_text(), timeout=30_000)

    entries = [plots._hist_col.itemText(i) for i in range(plots._hist_col.count())]
    assert "Median depth (nA)" in entries
    assert not [e for e in entries if "(pA" in e]
    label = plots._fit_label_item.plain_text()
    assert " nA" in label and " pA" not in label
    assert " pA" not in plots.details_text()
    assert plots._range_labels["xmin"].text() == "X min (nA)"
    target = tmp_path / "depth.csv"
    plots.export_data(str(target))
    data = pd.read_csv(target)
    for column in ("depth_pA_display_unit", "bin_left_display_unit", "bin_right_display_unit"):
        assert set(data[column].dropna()) == {"nA"}
