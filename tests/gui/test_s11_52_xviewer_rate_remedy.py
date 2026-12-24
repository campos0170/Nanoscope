"""The note on an Xviewer CSV sends the user to something the dialog lets them do (S11-52).

It said "declare the unit under … Sample rate / time unit…", but a rate the header declares has
its unit choice disabled there, and the dialog said the file (which has a time column) had none.
"""
import os

import nanoscope  # noqa: F401  -> Qt plugin-path bootstrap, per tests/conftest.py
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from nanoscope.core.session import Session
from nanoscope.gui.sample_rate_dialog import SampleRateDialog
from nanoscope.io.base import open_document

DT = 2e-4


def _xviewer(path):
    head = ['"Model","Xviewer"', '"TraceName","CH2","CH3",', "BlockSize,500,500,",
            "VUnit,V,V,", f"HResolution,{DT:.6e},{DT:.6e},", "HUnit,s,s,"]
    rows = [f"{i * DT:.6f},0.2,0.4" for i in range(500)]
    path.write_text("\n".join(head + rows) + "\n", encoding="utf-8")
    return path


def _dialog(qtbot, path):
    session = Session()
    doc_id = session.add_document(open_document(path))
    dialog = SampleRateDialog(session, doc_id)
    qtbot.addWidget(dialog)
    return session, doc_id, dialog


def test_the_note_offers_the_rate_and_the_dialog_takes_it(qapp, qtbot, tmp_path):
    session, doc_id, dialog = _dialog(qtbot, _xviewer(tmp_path / "cell.csv"))
    note = next(n for n in session.document(doc_id).meta.notes if "HUnit" in n)
    assert "declare the sample rate under" in note and "declare the unit" not in note
    assert "no time column" not in dialog.header.text()
    assert "declare the sample rate" in dialog.header.text()

    item = dialog.mode.model().item(dialog.mode.findData("sample_rate"))
    assert item.isEnabled()
    dialog.mode.setCurrentIndex(dialog.mode.findData("sample_rate"))
    dialog.rate.setText("10000")
    dialog.apply()
    assert session.document(doc_id).meta.sample_rate_hz == pytest.approx(10_000.0)


def test_a_column_whose_header_names_its_unit_is_still_offered_the_unit(qapp, qtbot, tmp_path):
    path = tmp_path / "ms.csv"
    path.write_text("time_ms,current\n" + "\n".join(
        f"{i * 0.1:.4f},{100 + np.sin(i)}" for i in range(500)) + "\n", encoding="utf-8")
    session, doc_id, dialog = _dialog(qtbot, path)
    note = next(n for n in session.document(doc_id).meta.notes if "milliseconds" in n)
    assert "declare the unit under" in note
    assert dialog.mode.model().item(dialog.mode.findData("time_unit")).isEnabled()
