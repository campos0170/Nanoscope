"""Save Project As over another project asks once, and says nothing untrue
(sweep 11, S11-76).

The chooser's overwrite question said the save "writes more than the name you chose"; then a
second question said the file "now exists" and might have been saved "after you chose the
name", about a file that had been there all along. The later questions stay for the cases
they describe: a file that changes after the choice, and this window's own project changed by
another writer.
"""
from __future__ import annotations

import os
from pathlib import Path

import nanoscope  # noqa: F401  (headless-platform default before Qt loads)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtWidgets

from nanoscope.gui.main_window import MainWindow


class _Questions:
    """The save dialog answers with ``name``; each question box is recorded and answered by
    the next entry of ``presses`` (a button's text, or None for Esc)."""

    def __init__(self, monkeypatch):
        self.name: Path | None = None
        self.presses: list = []
        self.asked: list[str] = []
        self.before_press = None
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (str(self.name), "")))
        monkeypatch.setattr(QtWidgets.QMessageBox, "exec",
                            lambda box, *a, **k: self._answer(box), raising=False)

    def _answer(self, box):
        self.asked.append(f"{box.text()} {box.informativeText()}")
        if self.before_press is not None:
            act, self.before_press = self.before_press, None
            act()
        want = self.presses.pop(0) if self.presses else None
        for button in box.buttons():
            if button.text().replace("&", "") == want:
                button.click()
                return 0
        return QtWidgets.QDialog.DialogCode.Rejected


@pytest.fixture
def saved(qtbot, tmp_path, monkeypatch):
    """A window whose project is today.nanoscope, with last_week.nanoscope beside it."""
    questions = _Questions(monkeypatch)
    window = MainWindow(recovery_enabled=False)
    qtbot.addWidget(window)
    window.show()
    for name in ("last_week.nanoscope", "today.nanoscope"):
        questions.name = tmp_path / name
        assert window._save_project_as()
    assert not questions.asked                       # new files: nothing to ask
    questions.old = tmp_path / "last_week.nanoscope"
    questions.current = tmp_path / "today.nanoscope"
    return window, questions


def test_replacing_another_project_asks_once(saved):
    window, questions = saved
    questions.name, questions.presses = questions.old, ["Replace", "Replace the existing file"]

    assert window._save_project_as()

    assert len(questions.asked) == 1, questions.asked
    assert "will be replaced" in questions.asked[0]
    assert "writes more than the name you chose" not in questions.asked[0]


def _written_by_another(path: Path, source: Path) -> int:
    """Another writer replaces ``path`` with a project of its own; its new modification time."""
    path.write_bytes(source.read_bytes())
    stamp = path.stat().st_mtime_ns + 1_000_000_000
    os.utime(path, ns=(stamp, stamp))
    return stamp


def test_a_file_that_changes_after_the_choice_is_asked_about_again(saved):
    window, questions = saved
    questions.name, questions.presses = questions.old, ["Replace", None]
    written: list[int] = []
    questions.before_press = lambda: written.append(
        _written_by_another(questions.old, questions.current))

    assert not window._save_project_as()

    assert len(questions.asked) == 2 and "now exists" in questions.asked[1], questions.asked
    assert questions.old.stat().st_mtime_ns == written[0]        # not replaced


def test_this_projects_own_newer_file_is_still_announced(saved):
    window, questions = saved
    written = _written_by_another(questions.current, questions.old)
    questions.name, questions.presses = questions.current, ["Replace", None]

    assert not window._save_project_as()

    assert len(questions.asked) == 2 and "changed on disk" in questions.asked[1], questions.asked
    assert questions.current.stat().st_mtime_ns == written       # not replaced
