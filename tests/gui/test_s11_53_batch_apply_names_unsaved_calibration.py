"""S11-53 -- "Apply to N matching..." names each recording whose calibration reached no file.

The batch committed each target quietly and dropped what the sidecar write returned, so it read
"Applied to 2 other recording(s)." when one of them sat in a folder that cannot be written, or had
been moved away since it was opened: calibrated in the session, nothing beside its data, no word.
A single Apply on the same recording says so.
"""

from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np

from nanoscope.core import atomic_write
from nanoscope.core.calibration import sidecar_path
from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.calibration_panel import CalibrationPanel

N = 2_000


def _three_recordings(tmp_path):
    """Three two-channel recordings of one layout, each in its own folder."""
    session = Session()
    ids, paths = [], []
    channels = tuple(ChannelInfo(index=i, name=n, raw_units="V", kind=ChannelKind.RAW_VOLTAGE)
                     for i, n in enumerate(("CH2", "CH3")))
    for sub, name in (("a", "cell1.csv"), ("b", "cell2.csv"), ("c", "cell3.csv")):
        (tmp_path / sub).mkdir()
        path = tmp_path / sub / name
        path.write_bytes(b"x,y\n")
        arrays = tuple(np.random.default_rng(i).normal(0.2, 0.01, N).astype(np.float32)
                       for i in range(2))
        meta = RecordingMeta(path=path, format_name="synthetic", n_samples=N,
                             sample_rate_hz=5_000.0, rate_provenance=Provenance.FILE_META,
                             channels=channels)
        ids.append(session.add_document(TraceDocument(meta=meta, channels=arrays)))
        paths.append(path)
    return session, ids, paths


def _panel_declaring_a_current(qtbot, session, doc_id):
    panel = CalibrationPanel(session)
    qtbot.addWidget(panel)
    panel._confirm_apply_to_matching = lambda names, skipped, ch: True
    panel.set_selection(doc_id, 1)
    panel._gain.setText("1000")
    panel._units.setText("pA")
    panel._treat_as.setCurrentIndex(panel._treat_as.findData(ChannelKind.CURRENT))
    return panel


def test_a_recording_whose_file_could_not_be_written_is_named(qtbot, tmp_path, monkeypatch):
    session, ids, paths = _three_recordings(tmp_path)
    panel = _panel_declaring_a_current(qtbot, session, ids[0])
    real = atomic_write.staged_write

    def refusing(target, *args, **kwargs):
        if Path(target).parent == paths[1].parent:
            raise PermissionError(13, "Permission denied", str(target))
        return real(target, *args, **kwargs)

    monkeypatch.setattr(atomic_write, "staged_write", refusing)
    panel._btn_apply_all.click()

    assert not sidecar_path(paths[1]).exists() and sidecar_path(paths[2]).exists()
    assert session.calibration(ids[1], 1).gain == 1000.0, "live in the session all the same"
    line = panel.status_text()
    assert line.startswith("Applied to 2 other recording(s)."), line
    assert "not saved next to the data for cell2.csv:" in line, line
    assert "Permission denied" in line, "the OS's own reason, as a single Apply gives it"
    assert "cell3.csv" not in line, "a recording that was saved is not reported"


def test_a_recording_moved_away_since_it_was_opened_is_named(qtbot, tmp_path):
    session, ids, paths = _three_recordings(tmp_path)
    panel = _panel_declaring_a_current(qtbot, session, ids[0])
    paths[1].rename(tmp_path / "cell2.csv")
    panel._btn_apply_all.click()

    assert not sidecar_path(paths[1]).exists()
    assert not sidecar_path(tmp_path / "cell2.csv").exists()
    line = panel.status_text()
    assert "not saved for cell2.csv: no longer where it was opened from" in line, line
    assert "cell3.csv" not in line, line


def test_a_batch_whose_every_file_was_written_says_nothing_more(qtbot, tmp_path):
    session, ids, _paths = _three_recordings(tmp_path)
    panel = _panel_declaring_a_current(qtbot, session, ids[0])
    panel._btn_apply_all.click()
    assert panel.status_text() == "Applied to 2 other recording(s)."
