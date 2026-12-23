"""Find a project's recordings BESIDE the project when their stored paths lead nowhere.

A ``.nanoscope`` file stores each recording as an absolute path. Send the project and its
recordings to a colleague, or move the folder that holds both, and every one of those paths
is dead while the files sit next to the project. Measured on the owner's desk (2026-12-23):
a project saved at ``/Users/<a colleague>/Desktop/…`` arrived in a folder with its own
recording, and opened empty with "1 source file(s) could not be found".

Two rules, both load-bearing:

* **A name is not a recording.** A file is used only when its size and content digest are
  the ones the project stored (:class:`~nanoscope.core.identity.SourceFingerprint`). A
  namesake that differs, or a project too old to have stored a stamp, is reported and never
  used: reattaching saved events to the wrong signal is the defect that stamp exists for.
* **The path is the identity every other record is filed under**, so using a file somewhere
  else means re-keying all of them (:func:`rekey_project`), not only ``documents``.

Pure: no Qt, no Session, and nothing on disk is written. The project file keeps its old
paths until the user saves it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pandas as pd

from .analysis_workspace import fingerprint_frame
from .identity import describe_source_change, fingerprint_source
from .project import ProjectState

__all__ = ["LocatedProject", "locate_recordings_beside", "rekey_project"]


@dataclass(frozen=True)
class LocatedProject:
    """A project state whose missing recordings point at the copies found beside it."""

    state: ProjectState
    #: ``(stored path, path it was found at)``, in document order.
    found: tuple[tuple[str, str], ...] = ()
    #: ``(file beside the project, why it was not used)`` for a recording still missing.
    declined: tuple[tuple[str, str], ...] = ()

    def notes(self) -> list[str]:
        """What the reopen banner says about this: one sentence group per outcome."""
        out: list[str] = []
        if self.found:
            names = ", ".join(Path(new).name for _old, new in self.found)
            out.append(
                f"{len(self.found)} recording(s) were not at the path stored in the project "
                f"and were found beside it instead (same size and content digest): {names}. "
                f"Save the project to record where they are now.")
        out.extend(f"“{Path(path).name}” beside the project was not used: {why}."
                   for path, why in self.declined)
        return out


def _candidates(stored: str, folders: list[Path]) -> Iterator[Path]:
    """Where a recording stored as ``stored`` could sit under each of ``folders``.

    Its name directly beside the project first, then with one more of its own parent folders
    at a time, so ``…/study/data/run1.abf`` is found in a ``data`` folder beside the project.
    The project may have been written on the other operating system, so the stored path is
    split by ITS rules: every POSIX absolute path starts with ``/`` and no Windows one does.
    """
    pure = PurePosixPath(stored) if stored.startswith("/") else PureWindowsPath(stored)
    parts = [part for part in pure.parts if part != pure.anchor and part != ".."]
    for folder in folders:
        for depth in range(1, len(parts) + 1):
            yield folder.joinpath(*parts[-depth:])


def locate_recordings_beside(state: ProjectState, project_path: str | Path) -> LocatedProject:
    """Point every recording missing from its stored path at its copy beside the project.

    A recording whose stored path still exists is left alone, whatever that file now holds:
    judging it is the restore's job. Returns ``state`` itself when nothing was found.
    """
    project = Path(project_path)
    # os.path here and below: Path.exists and Path.is_file RAISE under a folder this user may
    # not search, which is what a path into another account on this Mac is.
    folders = list(dict.fromkeys((project.absolute().parent, project.resolve().parent)))
    # Two records may never be merged onto one file, so a file answers for one recording.
    taken = {str(Path(ref.path).resolve()) for ref in state.documents
             if os.path.exists(ref.path)}
    found: dict[str, str] = {}
    declined: list[tuple[str, str]] = []
    for ref in state.documents:
        if os.path.exists(ref.path) or ref.path in found:
            continue
        refusal: tuple[str, str] | None = None
        for candidate in _candidates(ref.path, folders):
            if not os.path.isfile(candidate):
                continue
            here = str(candidate.resolve())
            if here in taken:
                continue
            why = _why_not(ref.source, here)
            if not why:
                found[ref.path] = here
                taken.add(here)
                refusal = None
                break
            refusal = refusal or (here, why)
        if refusal is not None:
            declined.append(refusal)
    return LocatedProject(rekey_project(state, found) if found else state,
                          tuple(found.items()), tuple(declined))


def _why_not(saved: Any, path: str) -> str:
    """Why the file at ``path`` may not stand in for the recording ``saved`` describes.

    Empty means it may. This asks for positive evidence, unlike
    :func:`~nanoscope.core.identity.describe_source_change`, where an empty answer also
    covers "there is nothing to compare".
    """
    if saved is None or not saved.size or not saved.digest:
        return ("this project stored no size and content digest for its recording, so the "
                "file cannot be checked against it")
    now = fingerprint_source(path)
    if now is None:
        return "it could not be read"
    if (now.size, now.digest) == (saved.size, saved.digest):
        return ""
    return (f"it is not the recording the project was saved from "
            f"({describe_source_change(saved, now)})")


# ================================================================================================
# re-keying
# ================================================================================================

def rekey_project(state: ProjectState, moved: Mapping[str, str]) -> ProjectState:
    """``state`` with every record filed under a key of ``moved`` filed under its value.

    ``state`` is not modified. What is re-keyed is IDENTITY: documents, segment parents, the
    per-channel records, the colour and label registries, the workspace's recipes (forms,
    table choices, saved figures) and the ``doc_key`` column of the hand measurements.

    What is not: a result's provenance, params and event table. Those say what was computed,
    and a saved figure's freshness stamp is taken over them
    (``analysis_workspace._result_recipe``), so editing one would mark every figure made from
    it "Outdated" because a folder moved.

    The hand measurements are stamped too, ``doc_key`` included. A figure drawn from them
    quotes that stamp and may hold a frozen copy of the table, which is refused when the two
    disagree; so the table, its copies and every quote of the stamp change together.
    """
    rekey_path = _rekeyer(moved)
    stamps: dict[str, str] = {}

    def rekey(text: str) -> str:
        return stamps.get(text) or rekey_path(text)

    def rekey_table(table: pd.DataFrame) -> pd.DataFrame:
        if "doc_key" not in table.columns:
            return table
        column = table["doc_key"]
        new = table.assign(
            doc_key=column.map(lambda v: _walk(v, rekey_path)).astype(column.dtype))
        if not new["doc_key"].equals(column):
            stamps[fingerprint_frame(table)] = fingerprint_frame(new)
        return new

    # The tables first: the payloads quote the stamps this collects.
    measurements = None if state.measurements is None else rekey_table(state.measurements)
    workspace = state.workspace
    tables = [{name: rekey_table(table) for name, table in artifact.tables.items()}
              for artifact in workspace.artifacts]
    return replace(
        state,
        documents=[replace(d, path=rekey(d.path)) for d in state.documents],
        segments=[replace(s, parent_key=rekey(s.parent_key)) for s in state.segments],
        calibrations=[replace(c, doc_id=rekey(c.doc_id)) for c in state.calibrations],
        layers=[replace(lay, doc_id=rekey(lay.doc_id)) for lay in state.layers],
        results=[replace(r, doc_id=rekey(r.doc_id)) for r in state.results],
        fits=[replace(f, doc_id=rekey(f.doc_id)) for f in state.fits],
        colours=_walk(state.colours, rekey),
        source_labels=_walk(state.source_labels, rekey),
        measurements=measurements,
        workspace=replace(
            workspace,
            artifacts=[replace(a, payload=_walk(a.payload, rekey), tables=own,
                               extra=_walk(a.extra, rekey))
                       for a, own in zip(workspace.artifacts, tables)],
            extra=_walk(workspace.extra, rekey)),
    )


def _rekeyer(moved: Mapping[str, str]) -> Callable[[str], str]:
    """Replace a moved recording's key wherever a string IS one or is built from one.

    The app's composite keys append to the path after a ``#`` (``path#0``,
    ``path#0@detect.manual``, a load token) and prefix it with a ``:``-terminated tag
    (``facet:source:path``). Those two characters and the ends of the string are the only
    boundaries accepted: a bare substring replace would also rewrite ``/Volumes/b/data/x.abf``
    when ``/data/x.abf`` moved.
    """
    keys = "|".join(re.escape(k) for k in sorted(moved, key=len, reverse=True))
    pattern = re.compile(rf"(?<![^:])(?:{keys})(?=#|\Z)")
    return lambda text: pattern.sub(lambda match: moved[match.group()], text)


def _walk(value: Any, rekey: Callable[[str], str]) -> Any:
    """``value`` with ``rekey`` applied to every string in it, dict keys included."""
    if isinstance(value, str):
        return rekey(value)
    if isinstance(value, dict):
        return {_walk(k, rekey): _walk(v, rekey) for k, v in value.items()}
    if isinstance(value, list):
        return [_walk(v, rekey) for v in value]
    if isinstance(value, tuple):
        return tuple(_walk(v, rekey) for v in value)
    return value
