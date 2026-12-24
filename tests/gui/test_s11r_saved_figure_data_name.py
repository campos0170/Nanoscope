"""A saved figure's "Data…" export keeps a dot in the name the user chose.

"Zn 0.5mM" and "Zn 0.1mM", typed without an extension, are two files: cut at the last dot, both
would be "Zn 0.csv".
"""
from __future__ import annotations

import os

import nanoscope  # noqa: F401
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets

from nanoscope.core.figure_library import FIGURE_KIND
from nanoscope.core.project import WorkspaceArtifact
from nanoscope.gui import figure_bundle
from nanoscope.gui.saved_figure_view import SavedFigureView


class _Snapshot:
    def __init__(self, data):
        self.data_csv_bytes = data


def test_two_dotted_names_get_two_files_and_the_question_names_the_file(
        qapp, qtbot, tmp_path, monkeypatch):
    rows = {"a": b"x,y\n1,1\n", "b": b"x,y\n2,2\n"}
    entries = [WorkspaceArtifact(artifact_id=key, kind=FIGURE_KIND, blobs={}, payload={
        "name": name, "page_id": "iv", "source_label": "s", "created_at": "2026-12-23",
        "snapshot": {"key": key}}) for key, name in (("a", "Zn 0.5mM"), ("b", "Zn 0.1mM"))]
    monkeypatch.setattr(figure_bundle.FigureSnapshot, "from_storage",
                        staticmethod(lambda payload, blobs: _Snapshot(rows[payload["key"]])))
    view = SavedFigureView(None, entries=lambda: entries, status=lambda entry: ("Saved", ""),
                           append=entries.append)
    qtbot.addWidget(view)
    monkeypatch.setattr(view, "_show_current", lambda *a, **k: None)
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec",
                        lambda box: asked.append(box.informativeText()) or 0)

    def export(entry):
        monkeypatch.setattr(view, "current_entry", lambda: entry)
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            lambda *a, **k: (str(tmp_path / entry.payload["name"]), ""))
        return view.export_data()

    written = [export(entry) for entry in entries]

    assert [path and path.name for path in written] == ["Zn 0.5mM.csv", "Zn 0.1mM.csv"]
    assert [path.read_bytes() for path in written] == [rows["a"], rows["b"]]
    assert asked == []
    assert export(entries[0]) is None          # the question is answered No
    (question,) = asked
    assert "Zn 0.5mM.csv" in question and "0.1mM" not in question
    assert view.export_data(tmp_path / "plain").name == "plain.csv"
    assert view.export_data(tmp_path / "typed.CSV").name == "typed.CSV"
