"""An unused current input, low-passed, recorded beside the pore: it is not flagged dead in a text
file (its few levels are held), and the pore is still what gets selected, drawn and detected on."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import bessel, sosfilt

import nanoscope  # noqa: F401  -> runs bootstrap.py (import-order discipline)
from nanoscope.gui.analysis_explorer import PAGE_NOISE
from nanoscope.gui.main_window import MainWindow

FS = 100_000.0
N = 100_000
LSB = 0.0305


def _idle() -> np.ndarray:
    sos = bessel(4, 2_000.0, fs=FS, output="sos", norm="mag")
    idle = sosfilt(sos, np.random.default_rng(0).normal(0.0, 1.0, N + 2_000))[2_000:]
    return np.round(idle * 0.4 / idle.std()) * LSB


def _pore(noise_sd: float = 1.0) -> np.ndarray:
    pore = 100.0 + np.random.default_rng(1).normal(0.0, noise_sd, N)
    for start in range(5_000, N - 5_000, 4_000):
        pore[start:start + 100] -= 40.0
    return pore


def _staircase() -> np.ndarray:
    """A command voltage from -100 to 100 mV in 20 mV steps: as quiet as any held input."""
    return np.repeat(np.arange(-100.0, 101.0, 20.0), N // 11 + 1)[:N]


def _write(path, **columns) -> None:
    names = list(columns)
    path.write_text("time_s," + ",".join(names) + "\n" + "".join(
        f"{i / FS:.5f}," + ",".join(f"{columns[n][i]:.4f}" for n in names) + "\n"
        for i in range(N)), encoding="utf-8")


@pytest.fixture
def window(qapp, qtbot):
    made = []

    def build() -> MainWindow:
        w = MainWindow()
        qtbot.addWidget(w)
        made.append(w)
        return w

    yield build
    for w in made:
        w._controller.abort()
        w._analysis_controller.abort()
        w._dirty = False


def _settle(qtbot, w: MainWindow) -> None:
    qtbot.waitUntil(lambda: w._active_open is None and not w._open_queue and not w._restoring,
                    timeout=60_000)
    qtbot.wait(50)


def _drawn(w: MainWindow) -> list[int]:
    return sorted(layer.channel for layer in w._session.layers() if layer.visible)


def test_the_pore_is_selected_drawn_and_detected_not_the_unused_input(window, qtbot, tmp_path):
    path = tmp_path / "two_currents.csv"
    _write(path, current_unused=_idle(), current_pore=_pore())
    w = window()
    w.open_paths([str(path)])
    _settle(qtbot, w)
    doc = w._session.documents()[0]
    assert [(c.is_dead, c.is_quiet) for c in doc.meta.channels] == [(False, True), (False, False)]
    assert w._analysis_panel._sel == (doc.doc_id, 1)
    assert _drawn(w) == [1]
    assert [t[:2] for t in w._detectable_targets()] == [(doc.doc_id, 1)]
    assert w._calibration_panel._cur_ch == 1
    binding = w._figure_current_binding(PAGE_NOISE)
    assert binding["source"]["channel"] == 1, binding

    w._act_run_detection.trigger()
    qtbot.waitUntil(lambda: bool(w._session.results.all()), timeout=60_000)
    assert [r.channel for r in w._session.results.all()] == [1]

    # still listed, and drawn when asked for; a project keeps what was drawn
    w._add_document_to_view(doc.doc_id)
    assert _drawn(w) == [0, 1]
    project = tmp_path / "both_drawn.nanoproj"
    assert w._write_project(str(project)) is True
    again = window()
    again._open_project(str(project))
    _settle(qtbot, again)
    assert _drawn(again) == [0, 1]


@pytest.mark.parametrize("columns, selected", [
    pytest.param(lambda: (_idle(), _pore()), 1, id="unused-input-first"),
    pytest.param(lambda: (_staircase(), _pore()), 1, id="held-voltage-first"),
    pytest.param(lambda: (_pore(), _staircase()), 0, id="held-voltage-second"),
    pytest.param(lambda: (_pore(0.0), np.full(N, 100.0)), 0, id="flat-column-after-a-trace"),
])
def test_columns_of_no_stated_kind_open_on_the_one_that_moves_and_are_all_drawn(
        window, qtbot, tmp_path, columns, selected):
    first, second = columns()
    path = tmp_path / "unnamed.csv"
    _write(path, ch1=first, ch2=second)
    w = window()
    w.open_paths([str(path)])
    _settle(qtbot, w)
    doc = w._session.documents()[0]
    assert w._analysis_panel._sel == (doc.doc_id, selected)
    assert w._calibration_panel._sel == (doc.doc_id, selected)
    # a held voltage is as quiet as an unused input, so with no kind stated neither is left out
    assert _drawn(w) == [0, 1]


def test_the_unused_input_alone_is_selected_and_drawn_as_any_channel(window, qtbot, tmp_path):
    path = tmp_path / "idle_only.csv"
    _write(path, current_unused=_idle())
    w = window()
    w.open_paths([str(path)])
    _settle(qtbot, w)
    doc = w._session.documents()[0]
    assert doc.meta.channels[0].is_quiet
    assert w._analysis_panel._sel == (doc.doc_id, 0)
    assert _drawn(w) == [0]
    assert [t[:2] for t in w._detectable_targets()] == [(doc.doc_id, 0)]
