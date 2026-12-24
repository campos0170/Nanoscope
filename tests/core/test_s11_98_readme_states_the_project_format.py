"""The README's "current project format" is the format the app writes.

The README named v11 as the current format while the app had been writing v13. The number is now
compared with ``nanoscope.core.project.VERSION``, so the next format step has to update it.
"""
from __future__ import annotations

import re
from pathlib import Path

from nanoscope.core import project

README = Path(__file__).resolve().parents[2] / "README.md"


def test_the_readme_states_the_project_format_the_app_writes():
    flat = " ".join(README.read_text(encoding="utf-8").split())
    stated = re.findall(r"project format v(\d+)", flat)
    assert stated == [str(project.VERSION)], (stated, project.VERSION)
