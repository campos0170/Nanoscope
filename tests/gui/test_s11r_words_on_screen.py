"""Words on screen: long times in plain figures, jobs by their names, two tooltips and the
overwrite question of Export selected figures.

Synthetic data only, with every file under ``tmp_path``.
"""
from __future__ import annotations

import ast
import json
import os
import threading
from pathlib import Path

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis import filters
from nanoscope.analysis.cancel import check_cancelled
from nanoscope.analysis.modules import register_all
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui import export_paths, figure_batch_export_dialog, worker_thread
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.panels import DetectionPanel
from nanoscope.gui.signal_conditioning import _duration_text

from .test_comparison_figures_integration import window as figures_window  # noqa: F401
from .test_p4_batch_main_window import populated

FS = 50_000.0


# -- (A) long times in plain figures ---------------------------------------------------------------

@pytest.mark.parametrize("seconds,text", [
    (0.000025, "0.025 ms"), (0.25, "250 ms"), (0.999, "999 ms"),      # below 1 s: as before
    (0.9995, "999.5 ms"), (1.0, "1000 ms"), (1.466, "1466 ms"),
    (12.0, "12,000 ms"), (7200.0, "7,200,000 ms"), (None, "—"),
])
def test_a_workspace_duration_is_never_written_in_exponent_form(seconds, text):
    assert _duration_text(seconds) == text


@pytest.mark.parametrize("freq_hz", [60.0, 600.0])
def test_the_notch_note_gives_its_settling_pad_in_plain_figures(qapp, qtbot, freq_hz):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    panel.set_recording(100_000.0)
    panel.set_params({"notch_enabled": True, "notch_freq_hz": freq_hz})
    panel.select_stage("notch")

    note = panel.response_note.text()
    settle_ms = 1000 * filters.notch_settle_s(100_000.0, freq_hz, q=30.0, harmonics=3)
    if settle_ms < 999.5:
        assert f"Required settling pad: {settle_ms:.3g} ms (" in note, note   # as before
    else:
        assert f"Required settling pad: {settle_ms:.4g} ms (" in note, note
    assert "e+0" not in note, note


# -- (B) jobs by their names, never by their ids ---------------------------------------------------

#: label: (the command on screen, the line shown while it runs)
NAMED_JOBS = {
    "sweep_threshold": ("Sweep threshold", "Sweeping the threshold…"),
    "null_control": ("Null control", "Running the null control…"),
    "recovery_map": ("Recovery map", "Measuring the recovery map…"),
    "suggest_settings": ("Suggest settings", "Suggesting settings…"),
    "baseline_probe": ("Estimate window settings", "Estimating window settings…"),
    "open_pore_reference_preview": ("Preview reference and detection",
                                    "Previewing the reference and detection…"),
    "baseline_correction_preview": ("Update comparison", "Updating the baseline comparison…"),
    "baseline_correction_export": ("Export current recipe", "Exporting the current recipe…"),
    "baseline_remeasure": ("Re-measure depths", "Re-measuring depths…"),
    "baseline_compare": ("Compare baseline estimators", "Comparing baseline estimators…"),
    "manual_rebuild": ("Rebuild Manual table", "Rebuilding the Manual table…"),
    "merge_all": ("Merge all", "Merging events…"),
    "distribution_fits": ("Fit distributions", "Fitting distributions…"),
    "fit.levels": ("Fit sub-state levels", "Fitting sub-state levels…"),
    "subpopulations": ("Generate Subpopulations", "Generating subpopulations…"),
    "UMAP": ("Generate UMAP", "Generating the UMAP…"),
}
DETECTORS = {"detect.schmitt": "Schmitt", "detect.cusum": "CUSUM", "detect.keras": "ML"}


@pytest.fixture
def shell(qapp, qtbot):
    register_all()
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    yield window
    window._analysis_controller.abort()
    window._dirty = False


@pytest.fixture
def start(shell, qtbot):
    """Start a real job under ``label`` that runs until the test is over (or it is stopped)."""
    release = threading.Event()

    def job():
        while not release.wait(0.02):
            check_cancelled()

    def run(label):
        assert shell._analysis_controller.run_callable(job, label=label)

    yield run
    release.set()
    qtbot.waitUntil(lambda: not shell._analysis_controller.is_busy(), timeout=30_000)


def _on_screen(window):
    return (window.statusBar().currentMessage(), window._progress.format(),
            window._cancel_btn.toolTip())


@pytest.mark.parametrize("label", sorted(NAMED_JOBS))
def test_a_job_is_named_while_it_runs(shell, start, label):
    name, line = NAMED_JOBS[label]
    start(label)
    assert _on_screen(shell) == (line, line, f"Cancel {name}")


@pytest.mark.parametrize("label", sorted(DETECTORS))
def test_a_detector_goes_by_its_name_on_the_bar_too(shell, start, label):
    name = DETECTORS[label]
    start(label)
    assert _on_screen(shell) == (
        f"Running {name}…", f"Analysing ({name})…", f"Cancel {name} detection")


def test_an_id_nobody_named_reads_as_itself(shell, start):
    start("some.new_job")
    assert _on_screen(shell) == ("Running some.new_job…", "Analysing (some.new_job)…",
                                 "Cancel analysis some.new_job")


def test_the_sentence_after_cancel_names_both_jobs(shell, start, monkeypatch):
    start("fit.levels")
    # A recording being opened beside it, which is when the sentence names the jobs.
    monkeypatch.setattr(shell._controller, "is_busy", lambda: True)
    shell._cancel_load()
    assert shell.statusBar().currentMessage() == (
        "Cancelled. Stopped opening a recording and Fit sub-state levels.")


def test_a_replaced_job_is_named(shell, start):
    start("merge_all")
    start("detect.schmitt")
    assert shell.statusBar().currentMessage() == (
        "Replaced Merge all with Schmitt. The previous run's result will not be applied.")


def test_a_refused_batch_detection_names_the_job_in_the_way(shell, start):
    start("fit.levels")
    shell._batch_detect()
    text = shell.statusBar().currentMessage()
    assert text.startswith("A sub-state level fit is already running."), text
    assert "the request for a batch detection was refused" in text, text


@pytest.mark.parametrize("label,words", [("manual_rebuild", "a rebuild of the Manual table"),
                                         ("detect.cusum", "a CUSUM detection"),
                                         ("UMAP", "a UMAP embedding")])
def test_a_refused_request_keeps_the_capitals_of_its_name(label, words):
    job = worker_thread.LiveJob(domain=worker_thread.JOB_ANALYSIS, label="batch.detect",
                                thread=None)
    text = worker_thread.refusal_text(job, label)
    assert f"the request for {words} was refused" in text, text


def test_every_label_the_app_starts_a_job_with_has_a_name():
    """A new job must be named on the progress bar and in the refusal sentence."""
    labels = set()
    for path in sorted((Path(nanoscope.__file__).parent / "gui").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "run_callable"):
                continue
            for keyword in node.keywords:
                if keyword.arg != "label":
                    continue
                if isinstance(keyword.value, ast.Constant):
                    labels.add(keyword.value.value)
                else:       # the one computed label: f"baseline_{mode}"
                    assert ast.unparse(keyword.value) == "f'baseline_{mode}'", path.name
                    labels.update({"baseline_remeasure", "baseline_compare"})
    assert labels == set(NAMED_JOBS)
    assert labels <= set(MainWindow._JOB_WORDS)
    assert labels <= set(worker_thread._JOB_PROSE)


# -- (C) the two tooltips, and what they say -------------------------------------------------------

def _sublevel_trace(seed):
    x = np.full(123_000, 100.0) + np.random.default_rng(seed).normal(0.0, 1.0, 123_000)
    for i in range(40):
        start = 1_500 + i * 3_000
        x[start:start + 300] -= 30.0
        x[start + 150:start + 300] -= 12.0
    return np.ascontiguousarray(x, dtype=np.float32)


def _add(window, tmp_path, name, seed, kinds=("current",)):
    path = tmp_path / name
    path.write_bytes(b"synthetic " + name.encode() * 64)
    arrays, channels = [], []
    for index, kind in enumerate(kinds):
        if kind == "current":
            arrays.append(_sublevel_trace(seed + 10 * index))
            channels.append(ChannelInfo(index, f"current {index}", "pA", ChannelKind.CURRENT))
        else:
            arrays.append(np.full(123_000, -100.0, dtype=np.float32))
            channels.append(ChannelInfo(index, "voltage", "mV", ChannelKind.VOLTAGE))
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=int(arrays[0].size),
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=tuple(channels))
    doc = TraceDocument(meta=meta, channels=tuple(arrays))
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    return doc_id


def _detect(window, qtbot):
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        window._act_run_detection.trigger()
    qtbot.wait(50)


def test_the_levels_tooltip_goes_by_the_channel_and_names_the_fit_it_needs(shell):
    tip = shell._act_export_levels.toolTip()
    for sentence in (
            "Export the levels found by Analysis ▸ Fit sub-state levels: one row per level "
            "of each accepted event",
            "When the selected current channel has a detection, it writes that channel's "
            "levels and is greyed until they have been fitted.",
            "Selecting a current channel that has no detection leaves the command as it was, "
            "so it can still write another channel's levels."):
        assert sentence in tip, tip
    assert "recording" not in tip, tip       # what greys it goes by the channel


def test_the_levels_row_does_what_its_tooltip_says(shell, qtbot, tmp_path, monkeypatch):
    from nanoscope.gui import main_window_exports
    out = tmp_path / "levels.csv"
    monkeypatch.setattr(main_window_exports, "ask_export_path", lambda *a, **k: out)
    monkeypatch.setattr(MainWindow, "_refuse_stale_export", lambda *a: False)
    levels = shell._act_export_levels

    def written():
        shell.statusBar().clearMessage()
        levels.trigger()
        return shell.statusBar().currentMessage()

    shell._analysis_panel._detection.min_dwell_s.setValue(5e-4)
    raw = _add(shell, tmp_path, "raw.dat", 3)
    assert not levels.isEnabled()            # nothing has been fitted yet

    two = _add(shell, tmp_path, "two_channels.dat", 5, kinds=("current", "current"))
    _detect(shell, qtbot)                    # its channel 0: a detection, never fitted
    assert not levels.isEnabled()
    with_voltage = _add(shell, tmp_path, "with_voltage.dat", 7, kinds=("current", "voltage"))
    _detect(shell, qtbot)
    fitted = _add(shell, tmp_path, "fitted.dat", 1)
    _detect(shell, qtbot)
    shell._act_fit_levels.trigger()
    qtbot.waitUntil(lambda: not shell._analysis_controller.is_busy(), timeout=60_000)
    qtbot.wait(50)
    assert levels.isEnabled() and "of fitted.dat" in written()

    # A channel with no detection leaves the command as it was: a recording without one, and
    # the second channel of a recording whose first channel has a detection.
    for doc_id, channel in ((raw, 0), (two, 1)):
        shell._on_selection(doc_id, channel)
        assert levels.isEnabled() and "of fitted.dat" in written()

    # A detection and no level fit greys it, and a channel without a detection leaves it grey.
    # A voltage row stands for the current channel of its recording.
    for doc_id, channel in ((two, 0), (with_voltage, 1)):
        shell._on_selection(fitted, 0)
        assert levels.isEnabled()
        shell._on_selection(doc_id, channel)
        assert not levels.isEnabled()
        shell._on_selection(raw, 0)
        assert not levels.isEnabled()

    shell._on_selection(fitted, 0)
    assert levels.isEnabled() and "of fitted.dat" in written()


def test_the_baseline_tooltip_gives_the_threshold_in_the_channels_unit(shell):
    tip = shell._act_compare_baseline.toolTip()
    assert "moves more than 10 in the channel's own unit (10 pA on a recording in pA)" in tip


def test_the_inventory_quotes_the_two_tooltips_as_they_are(shell):
    areas = json.loads((Path(nanoscope.__file__).resolve().parents[1] / "docs"
                        / "inventory.json").read_text(encoding="utf-8"))
    controls = [c for area in areas for c in area["controls"]]
    for label, tip in (
            ("Export sub-state levels…", shell._act_export_levels.toolTip()),
            ("Compare baseline estimators…", shell._compare_baseline_tooltip)):
        quoted = [c["what_it_does"] for c in controls
                  if c["label"] == label and "(Verbatim tooltip.)" in c["what_it_does"]]
        assert quoted == [f"{tip} (Verbatim tooltip.)"], label


# -- (D) the overwrite question ---------------------------------------------------------------------

def _asked(monkeypatch):
    """Every message box raised, answered with its escape button: (text, informative text)."""
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec",
                        lambda box, *a, **k: said.append((box.text(), box.informativeText())) or 0)
    return said


def test_export_selected_figures_does_not_claim_a_name_nobody_chose(
        figures_window, monkeypatch, tmp_path):
    owner, key, _duplicate, _snapshot = populated(figures_window)
    old = tmp_path / "Apo comparison.svg"
    old.write_text("hand-edited", encoding="utf-8")
    monkeypatch.setattr(figure_batch_export_dialog, "choose_batch_export_options",
                        lambda *a: (tmp_path, ("svg",), "native", 300))
    said = _asked(monkeypatch)

    assert figures_window._export_selected_figures(selected_ids=(key,), saved_ids=()) == ()

    assert said == [("1 existing file(s) will be replaced.",
                     f"Already in {tmp_path}:\n\n  Apo comparison.svg\n\nReplace them?")]
    assert old.read_text(encoding="utf-8") == "hand-edited"


def test_the_sentence_stays_for_a_name_that_becomes_several_files(qapp, monkeypatch, tmp_path):
    targets = [tmp_path / "figures_dwell.pdf", tmp_path / "figures_depth.pdf"]
    for target in targets:
        target.write_bytes(b"old")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "figures.pdf"), "")))
    said = _asked(monkeypatch)

    assert export_paths.ask_export_path(
        None, title="Export figures", suggestion="figures.pdf", filters="PDF (*.pdf)",
        outputs=lambda chosen: targets) is None

    assert len(said) == 1
    assert said[0][1].startswith(f"This export writes more than the name you chose. Already in "
                                 f"{tmp_path}:")
    assert "figures_dwell.pdf" in said[0][1] and "figures_depth.pdf" in said[0][1]
