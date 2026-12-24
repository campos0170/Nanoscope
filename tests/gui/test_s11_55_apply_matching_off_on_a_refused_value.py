"""S11-55 -- "Apply to N matching..." is offered for the same values as Apply.

With a value the panel refuses (gain 0) Apply was greyed out while the batch button beside it
stayed enabled, and a press did nothing and said nothing.
"""

from __future__ import annotations

import os

import nanoscope  # noqa: F401  -> runs bootstrap.py, fixes the plugin path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import ChannelInfo, ChannelKind, Provenance, RecordingMeta
from nanoscope.gui.calibration_panel import CalibrationPanel

N = 2_000


def _doc(tmp_path, name) -> TraceDocument:
    channels = tuple(ChannelInfo(index=i, name=n, raw_units="V", kind=ChannelKind.RAW_VOLTAGE)
                     for i, n in enumerate(("CH2", "CH3")))
    arrays = tuple(np.random.default_rng(i).normal(0.2, 0.01, N).astype(np.float32)
                   for i in range(2))
    path = tmp_path / name
    path.write_bytes(b"x,y\n")
    meta = RecordingMeta(path=path, format_name="synthetic", n_samples=N, sample_rate_hz=5_000.0,
                         rate_provenance=Provenance.FILE_META, channels=channels)
    return TraceDocument(meta=meta, channels=arrays)


def test_the_batch_button_follows_apply_on_a_refused_value(qtbot, tmp_path):
    session = Session()
    first = session.add_document(_doc(tmp_path, "cell1.csv"))
    session.add_document(_doc(tmp_path, "cell2.csv"))
    panel = CalibrationPanel(session)
    qtbot.addWidget(panel)
    panel.set_selection(first, 1)
    apply, apply_all = panel._btn_apply, panel._btn_apply_all
    assert apply.isEnabled() and apply_all.isEnabled()

    for box, refused in ((panel._gain, "0"), (panel._gain, ""), (panel._gain, "1e999"),
                         (panel._offset, "")):
        was = box.text()
        box.setText(refused)
        assert not apply.isEnabled(), refused
        assert not apply_all.isEnabled(), f"{refused!r}: enabled, and a press would do nothing"
        box.setText(was)
        assert apply.isEnabled() and apply_all.isEnabled(), "offered again once it is a number"

    # A recording that opens while the value is refused must not bring the button back.
    panel._gain.setText("0")
    session.add_document(_doc(tmp_path, "cell3.csv"))
    assert apply_all.text() == "Apply to 2 matching…"
    assert not apply_all.isEnabled()
