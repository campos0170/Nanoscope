"""S11-18: a .keras file that is no complete model is refused as such.

A cut-off download, or another file with that name, was taken as the loaded ML model, and Run
ML detection then failed with Keras's "File not found" for a file that exists, or with a bare
KeyError. No TensorFlow is needed here: the loader's library is stubbed to fail as Keras does.
"""
from __future__ import annotations

import os
import zipfile

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtWidgets

from nanoscope.analysis import ml_detect
from nanoscope.gui.panels import DetectionPanel

SENTENCE = "is not a Keras model file"


def _archive(path, *names):
    with zipfile.ZipFile(path, "w") as z:
        for name in names:
            z.writestr(name, "{}" if name.endswith(".json") else "x" * 5000)
    return path


def _broken(tmp_path, kind):
    path = tmp_path / f"{kind}.keras"
    if kind == "notes":
        path.write_text("these are my notes, not a model", encoding="utf-8")
    elif kind == "empty":
        path.write_bytes(b"")
    elif kind == "other_zip":
        _archive(path, "readme.txt")
    else:                                                   # a download cut off part way
        data = _archive(tmp_path / "whole", "config.json", "model.weights.h5").read_bytes()
        path.write_bytes(data[: len(data) // 2])
    return path


@pytest.fixture
def keras_that_fails(monkeypatch):
    class _TF:
        class keras:
            class models:
                @staticmethod
                def load_model(path, compile=False, custom_objects=None):
                    raise ValueError(f"File not found: filepath={path}")

    monkeypatch.setattr(ml_detect, "_import_tf", lambda: _TF)


@pytest.mark.parametrize("kind", ["notes", "empty", "other_zip", "cut_off"])
def test_loading_a_broken_file_says_it_is_no_model(tmp_path, keras_that_fails, kind):
    with pytest.raises(ValueError, match=SENTENCE) as caught:
        ml_detect.load_keras_model(_broken(tmp_path, kind))
    assert f"{kind}.keras" in str(caught.value)
    assert "File not found" not in str(caught.value)


def test_another_failure_of_a_complete_archive_is_reported_as_it_was(tmp_path,
                                                                     keras_that_fails):
    path = _archive(tmp_path / "whole.keras", "config.json")
    with pytest.raises(ValueError, match="File not found"):
        ml_detect.load_keras_model(path)


def test_picking_a_broken_file_is_refused_at_once(qapp, qtbot, tmp_path, monkeypatch,
                                                  blocked_modals):
    panel = DetectionPanel()
    qtbot.addWidget(panel)
    path = _broken(tmp_path, "cut_off")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(path), "Keras model (*.keras)")))

    panel.browse_model()

    assert panel.ml_model_label.text() == "none"
    assert blocked_modals and SENTENCE in blocked_modals[-1].text
