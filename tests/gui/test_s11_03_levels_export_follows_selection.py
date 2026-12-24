"""S11-03: Export sub-state levels writes the SELECTION's level fit, described by its own table.

With two fitted recordings the export wrote the last-fitted one's levels whichever was selected,
under the selected recording's sample rate and detector, and its status line named no recording.
"""
from __future__ import annotations

import json
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui import main_window as MW
from nanoscope.gui.main_window import MainWindow

RECORDINGS = {
    "a": ([(10_000, 10_300), (30_000, 30_250), (50_000, 50_400), (70_000, 70_200)], 100_000.0, 0),
    "b": ([(20_000, 20_300), (60_000, 60_250), (90_000, 90_400)], 50_000.0, 1),
}


def _doc(folder, key):
    events, fs, seed = RECORDINGS[key]
    rng = np.random.default_rng(seed)
    x = np.full(100_000, 100.0) + rng.normal(0.0, 1.5, 100_000)
    for s, e in events:
        x[s:e] -= 30.0
        x[(s + e) // 2:e] -= 12.0
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=folder / f"{key}.dat", format_name="synthetic", n_samples=x.size,
                         sample_rate_hz=fs, rate_provenance=Provenance.FILE_META,
                         channels=(info,))
    return TraceDocument(meta=meta, channels=(np.ascontiguousarray(x, dtype=np.float32),))


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._dirty = False


def _open(window, tmp_path, key):
    doc = _doc(tmp_path, key)
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    return doc_id


def _detect(window, qtbot, doc_id, detector=None):
    window._on_selection(doc_id, 0)
    panel = window._analysis_panel
    if detector is not None:
        combo = panel._detection.detector_combo
        combo.setCurrentIndex(combo.findData(detector))
    panel._detection.min_dwell_s.setValue(5e-4)
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=30_000):
        panel.trigger_detection()
    qtbot.wait(20)


def _fit(window, qtbot):
    window._fit_levels()
    qtbot.waitUntil(lambda: not window._analysis_controller.is_busy(), timeout=30_000)
    qtbot.wait(20)


def _export(window, monkeypatch, path):
    monkeypatch.setattr(MW, "ask_export_path", lambda *a, **k: path)
    window._act_export_levels.trigger()
    assert path.exists(), window.statusBar().currentMessage()
    sidecar = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    return pd.read_csv(path), sidecar, window.statusBar().currentMessage()


def test_each_selection_exports_its_own_levels(window, qtbot, tmp_path, monkeypatch):
    ids = {key: _open(window, tmp_path, key) for key in ("a", "b")}
    for key in ("b", "a"):
        _detect(window, qtbot, ids[key])
        _fit(window, qtbot)

    for key in ("b", "a", "b"):
        window._on_selection(ids[key], 0)
        rows, sidecar, said = _export(window, monkeypatch, tmp_path / f"{key}_levels.csv")
        fit = window._session.results.get(ids[key], 0, "fit.levels")
        assert set(rows["recording"]) == {f"{key}.dat"}
        assert len(rows) == len(fit.payload)
        assert os.path.basename(sidecar["source_file"]) == f"{key}.dat"
        assert sidecar["fs"] == RECORDINGS[key][1]
        assert f"{key}.dat" in said


def test_a_recording_without_a_fit_has_nothing_to_export(window, qtbot, tmp_path):
    ids = {key: _open(window, tmp_path, key) for key in ("a", "b")}
    _detect(window, qtbot, ids["b"])
    _detect(window, qtbot, ids["a"])
    _fit(window, qtbot)
    assert window._act_export_levels.isEnabled()

    window._on_selection(ids["b"], 0)

    assert window._level_fit is None and not window._act_export_levels.isEnabled()
    assert window._session.results.get(ids["a"], 0, "fit.levels") is not None

    window._on_selection(ids["a"], 0)

    assert window._act_export_levels.isEnabled()


def test_another_detectors_table_on_screen_does_not_redescribe_the_fit(window, qtbot, tmp_path,
                                                                       monkeypatch):
    doc_id = _open(window, tmp_path, "a")
    _detect(window, qtbot, doc_id)
    _fit(window, qtbot)
    fitted = len(window._level_fit.payload)

    panel = window._analysis_panel
    _detect(window, qtbot, doc_id, "detect.cusum")
    assert panel.current_detection().module_id == "detect.cusum", "setup: CUSUM is on screen"

    rows, sidecar, _said = _export(window, monkeypatch, tmp_path / "levels.csv")

    assert sidecar["detector"] == "detect.schmitt"
    assert len(rows) == fitted
