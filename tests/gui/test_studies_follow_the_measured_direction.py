"""Sweep threshold, Null control and Recovery map look for events the way Detect does.

With Polarity on auto (measure) the three Schmitt studies used to take the direction from
`derive_polarity` on the trace as it stands. That counts the drift of a drifting pore and the steps
of a gating one, and it finds nothing where events fill two fifths of the time, so a study could
run upside down on a recording that Detect reads correctly, and nothing said so. They now take the
direction of a Detect run of the same form, stop with its question where it asks one, and say which
way they looked. An Override still wins. Recovery map plants its events in that direction, and it
declines with High-pass on, where every cell read 0 %.

Synthetic traces only.
"""

from __future__ import annotations

# --- Qt bootstrap MUST precede any Qt import. --------------------------------------------------
import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtWidgets

from nanoscope.analysis import truth
from nanoscope.analysis.baseline import derive_polarity
from nanoscope.analysis.modules import conditioned_with_zero
from nanoscope.core.document import TraceDocument
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.main_window import MainWindow
from nanoscope.gui.panels import SweepDialog, study_direction_text

FS = 50_000.0
N = 130_000
DEPTH = 300.0
SCHMITT, CUSUM = "detect.schmitt", "detect.cusum"
MEASURED = "Direction: events {}, as Detect measures it on this recording."
OVERRIDDEN = "Direction: events {}, set by Override."
WAY = {-1: "down", 1: "up"}


def _pore(share: float, sign: int, *, open_pore: float | None = None, drift: float = 150.0,
          dwell_s: float = 0.003) -> np.ndarray:
    """Events of 300 pA that run ``sign`` for ``share`` of the time, on an open pore that drifts by
    ``drift`` either way. They are blockades unless ``open_pore`` says otherwise."""
    rng = np.random.default_rng(5)
    dwell = int(dwell_s * FS)
    period = dwell / share
    level = -1000.0 * sign if open_pore is None else open_pore
    x = level + rng.normal(0.0, 8.0, N) + drift * np.sin(np.arange(N) / N * 2 * np.pi)
    for i in range(int((N - 4000) / period)):
        start = 2000 + int(i * period) + int(rng.integers(0, int((period - dwell) * 0.6)))
        x[start:start + dwell] += sign * DEPTH
    return np.ascontiguousarray(x, dtype=np.float32)


def _unsettled() -> np.ndarray:
    return _pore(0.3, +1, open_pore=1000.0, drift=0.0, dwell_s=0.06)


@pytest.fixture
def window(qapp, qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w._analysis_controller.abort()
    w._controller.abort()
    w._dirty = False


def _open(window, tmp_path, x) -> tuple[str, int]:
    path = tmp_path / "pore.dat"
    path.write_bytes(b"synthetic")                       # the Null control seed reads the file
    info = ChannelInfo(index=0, name="current", raw_units="pA", kind=ChannelKind.CURRENT)
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=int(x.size),
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META, channels=(info,))
    doc = TraceDocument(meta=meta, channels=(x,))
    doc_id = window._session.add_document(doc)
    window._create_default_layers(doc)
    window._on_selection(doc_id, 0)
    return doc_id, 0


def _detect(window, qtbot, sel, module_id=SCHMITT):
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=60_000):
        window._analysis_panel.trigger_detection()
    return window._session.results.get(*sel, module_id).payload


@pytest.fixture
def studies(window, qtbot, monkeypatch):
    """Press a study's button: the recording the study was handed, what came back to the screen,
    and what the app refused. The three studies themselves are replaced by quick stand-ins."""
    handed: list = []
    shown: list[str] = []

    def sweep(rec, **_):
        handed.append(rec)
        out = pd.DataFrame({"k": [3.0, 4.0, 5.0], "n_events": [9, 9, 9],
                            "n_surrogate": [0, 0, 0], "in_plateau": [True] * 3})
        out.attrs["k_recommended"] = 4.0
        return out

    def null(rec, **kwargs):
        handed.append(rec)
        out = {"n_real": 9, "n_event_free": 0, "per_surrogate": [0], "n_surrogate_mean": 0.0,
               "n_surrogate_std": 0.0, "estimated_fdr": 0.0, "notes": ()}
        return {**out, "n_opposite": 0, "polarity": -1} if "detector" in kwargs else out

    def recovery(rec, **_):
        handed.append(rec)
        return pd.DataFrame({"dwell_s": [1e-3], "frac_depth": [0.3], "depth_pA": [300.0],
                             "n_injected": [40], "n_recovered": [40], "efficiency": [1.0]})

    def show_sweep(panel, frame):                         # the dialog, without its modal loop
        dialog = SweepDialog(frame, panel)
        shown.extend(label.text() for label in dialog.findChildren(QtWidgets.QLabel))
        dialog.deleteLater()

    monkeypatch.setattr(truth, "sweep_threshold", sweep)
    monkeypatch.setattr(truth, "null_control", null)
    monkeypatch.setattr(truth, "recovery_map", recovery)
    monkeypatch.setattr(type(window._analysis_panel), "_show_sweep", show_sweep)
    panel = window._analysis_panel
    said: list[str] = []
    panel.runRefused.connect(said.append)
    window._analysis_controller.failed.connect(lambda message, *_: said.append(str(message)))

    def press(name: str):
        handed.clear(), shown.clear(), said.clear()
        button = getattr(panel.detection_panel, f"{name}_button")
        assert button.isEnabled(), name
        button.click()
        qtbot.waitUntil(lambda: bool(handed or said) and not window._analysis_controller.is_busy(),
                        timeout=60_000)
        qtbot.wait(40)
        text = {"sweep": lambda: "\n".join(shown),
                "null": lambda: panel._stats.fdr_label.toolTip(),
                "recovery": lambda: panel._stats.use_efficiency.toolTip()}[name]()
        return (handed[0] if handed else None), text, list(said)

    return press


@pytest.mark.parametrize("sign", [-1, +1])
@pytest.mark.parametrize("share", [0.2, 0.4, 0.5])
def test_each_study_runs_the_way_detect_does(window, qtbot, tmp_path, studies, share, sign):
    sel = _open(window, tmp_path, _pore(share, sign))
    run = _detect(window, qtbot, sel)
    assert run.provenance["polarity"] == sign and run.provenance["polarity_source"] == "measured"

    for name in ("sweep", "null", "recovery"):
        rec, text, said = studies(name)
        assert rec is not None, (name, said)
        assert rec.polarity == sign, name
        assert MEASURED.format(WAY[sign]) in text, (name, text)


def test_a_gating_pore_does_not_turn_them_round(window, qtbot, tmp_path, studies):
    """Its level steps up by more than the events are deep, for 80 ms at a time."""
    rng = np.random.default_rng(7)
    x = 1000.0 + rng.normal(0.0, 8.0, N)
    step = int(0.08 * FS)
    for i in range(0, N, int(step / 0.45)):
        x[i:i + step] += 240.0
    for start in rng.integers(2000, N - 2000, 60):
        x[start:start + 40] -= 100.0
    x = np.ascontiguousarray(x, dtype=np.float32)
    assert derive_polarity(x) == 1
    sel = _open(window, tmp_path, x)
    assert _detect(window, qtbot, sel).provenance["polarity"] == -1
    assert [studies(name)[0].polarity for name in ("sweep", "null", "recovery")] == [-1] * 3


def test_an_override_still_decides(window, qtbot, tmp_path, studies):
    _open(window, tmp_path, _pore(0.2, -1))
    window._analysis_panel.detection_panel.polarity_override.setCurrentText("events up (+1)")
    for name in ("sweep", "null", "recovery"):
        rec, text, _said = studies(name)
        assert rec.polarity == 1, name
        assert OVERRIDDEN.format("up") in text, (name, text)


def test_a_study_asks_what_detect_asks(window, qtbot, tmp_path, studies, blocked_modals):
    """60 ms events that raise the current for 30 % of the time: as well the openings of a pore
    blocked for the rest of it."""
    sel = _open(window, tmp_path, _unsettled())
    panel = window._analysis_panel
    asked: list[str] = []
    window._analysis_controller.failed.connect(lambda message, *_: asked.append(str(message)))
    panel.trigger_detection()
    qtbot.waitUntil(lambda: bool(asked), timeout=60_000)
    assert window._session.results.get(*sel, SCHMITT) is None
    question = asked[0]
    assert "Set Override, under Polarity, to events down" in question
    # on screen the question starts the box, not the name of the program's error
    qtbot.waitUntil(lambda: bool(blocked_modals), timeout=20_000)
    [box] = blocked_modals
    assert box.text.startswith("The direction of the events cannot be measured on this recording: ")
    assert box.text.endswith("without it most events are missed.") and box.text in question

    for name in ("sweep", "null", "recovery"):
        rec, _text, said = studies(name)
        assert rec is None and said == [question], (name, said)

    # Suggest settings measures with the same detector
    panel.detection_panel.suggest_button.click()
    qtbot.wait(20)
    dialog = panel._suggest_dialog
    with qtbot.waitSignal(window._analysis_controller.failed, timeout=60_000):
        dialog.measure_button.click()
    qtbot.wait(40)
    assert dialog.notice() == f"Measuring failed: {box.text} Nothing was changed."

    panel.detection_panel.polarity_override.setCurrentText("events up (+1)")
    assert studies("null")[0].polarity == 1


def test_what_the_question_advises_can_be_done_and_helps(window, qtbot, tmp_path, blocked_modals):
    """A pore blocked for 60 % of the time. The question names two controls; with the open-pore
    current given there, Detect finds the blockades and needs no Override."""
    sel = _open(window, tmp_path, _pore(0.6, -1, drift=0.0, dwell_s=0.02))
    panel = window._analysis_panel
    asked: list[str] = []
    window._analysis_controller.failed.connect(lambda message, *_: asked.append(str(message)))
    panel.trigger_detection()
    qtbot.waitUntil(lambda: bool(asked) and bool(blocked_modals), timeout=60_000)

    button = panel.detection_panel.baseline_reference_button.text().rstrip("…")
    editor = panel.baseline_panel.reference_editor
    known = editor.mode.itemText(editor.mode.findData("constant"))
    assert f"choose {known} under {button} and enter that current in pA" in asked[0]
    editor.mode.setCurrentIndex(editor.mode.findData("constant"))
    editor.current.setText("1000")
    run = _detect(window, qtbot, sel)
    assert (run.provenance["polarity"], run.provenance["polarity_source"]) == (-1, "measured")
    assert len(run.df) == int((N - 4000) / (0.02 * FS / 0.6))
    np.testing.assert_allclose(run.df["dwell_s"], 0.02, atol=2e-4)
    np.testing.assert_allclose(run.df["depth_pA"], DEPTH, atol=5.0)


def test_with_normalize_on_a_study_knows_where_zero_current_is(window, qtbot, tmp_path, studies):
    x = _pore(0.2, -1)
    _open(window, tmp_path, x)
    form = window._analysis_panel.detection_panel
    form.normalize_enabled.setChecked(True)
    scaled, zero = conditioned_with_zero(x, FS, form.params())
    assert abs(zero) > 5.0
    for name in ("sweep", "null", "recovery"):
        rec, _text, said = studies(name)
        assert rec is not None, (name, said)
        assert (rec.polarity, rec.zero_level, rec.units) == (-1, zero, "σ"), name
        np.testing.assert_array_equal(rec.data, scaled)


def test_recovery_map_declines_with_high_pass_on(window, qtbot, tmp_path, studies):
    _open(window, tmp_path, _pore(0.2, -1))
    form = window._analysis_panel.detection_panel
    form.hp_enabled.setChecked(True)
    rec, _text, said = studies("recovery")
    assert rec is None and said == [
        "Recovery map needs High-pass off: the events it plants are fractions of the open-pore "
        "current, which High-pass removes. Turn High-pass off and run it again."]
    for name in ("sweep", "null"):                       # these two count, and need no such current
        assert studies(name)[0].polarity == -1, name


def test_cusum_null_control_names_the_direction_the_detector_measured(
        window, qtbot, tmp_path, studies):
    _open(window, tmp_path, _pore(0.2, -1))
    window._analysis_panel.detection_panel.set_detector(CUSUM)
    qtbot.wait(30)
    rec, text, _said = studies("null")
    assert rec.polarity is None                          # the detector measures it, as in a run
    assert MEASURED.format("down") in text


def test_null_control_counts_what_detect_found(window, qtbot, tmp_path):
    """The study itself, on a pore that drifts by half the depth of its events."""
    sel = _open(window, tmp_path, _pore(0.4, -1))
    run = _detect(window, qtbot, sel)
    panel = window._analysis_panel
    with qtbot.waitSignal(window._analysis_controller.finished, timeout=120_000):
        panel.detection_panel.null_button.click()
    assert panel._fdr[sel]["n_real"] == len(run.df) > 300
    assert "events down" in panel._stats.fdr_label.text()


@pytest.mark.parametrize("open_pore,sign", [(1000.0, -1), (-1000.0, 1), (1000.0, 1), (-1000.0, -1)])
def test_recovery_map_plants_its_events_the_way_the_recordings_run(open_pore, sign):
    """Before, always toward zero: on a pore whose events raise the current it measured the
    efficiency for blockades."""
    x = _pore(0.05, sign, open_pore=open_pore, drift=0.0)
    planted: list = []
    detect = truth._detect

    def spy(detector=None):
        run = detect(detector)

        def keep(rec, **kwargs):
            if rec.meta.get("injected"):
                planted.append(rec)
            return run(rec, **kwargs)
        return keep

    truth._detect = spy
    try:
        out = truth.recovery_map(
            truth.SynthRecording(data=x, sample_rate_hz=FS, polarity=sign),
            dwell_grid=[1e-3, 3e-3], depth_grid=[0.2, 0.3], n_per_cell=20)
    finally:
        truth._detect = detect
    assert out["efficiency"].min() >= 0.95
    assert [rec.polarity for rec in planted] == [sign] * 4
    for rec in planted:
        away = rec.data - open_pore
        deepest = float(away[np.argmax(np.abs(away))])
        assert sign * deepest > 150.0


def test_a_result_made_before_the_stamp_says_nothing():
    assert study_direction_text(None) == study_direction_text({}) == ""
    assert study_direction_text({"direction": 1, "direction_from": "override"}) == (
        OVERRIDDEN.format("up"))
