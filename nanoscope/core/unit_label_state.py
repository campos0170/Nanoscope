"""What each channel called its unit under its earlier gains, kept in the v11 workspace.

A unit label leaves the numbers as they are, so a table measured under an earlier gain is named
by what the recording last called its unit under that gain (``Session.unit_label_under``), not by
the stamp of its run, which knows nothing of a unit corrected later. The session learns those
labels as the calibration is edited; without this section a reopened project had only the stamps.

The sibling of :mod:`nanoscope.core.sample_rate_state`, with the same contract: one versioned key
in ``workspace.extra`` (no project VERSION bump, because a v11 build preserves unknown extras
byte-for-byte), records keyed by the document's PERSISTENT key and matched with
:func:`~nanoscope.core.identity.same_source` (never a ``doc_id``, which carries a per-load token),
unknown or malformed records preserved verbatim and never applied, and an unreadable section
quarantined rather than overwritten.

A record is ``{"doc_id": <persistent key>, "channel": <index>, "channel_name": <name>,
"channel_kind": <kind>, "labels": [[gain, offset, unit], ...]}``. The calibration the channel has
now is not in it: that one is the project's own record of the calibration.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Iterable

from .calibration import channel_identity, resolve_channel
from .identity import same_source
from .segment import persistent_key

WORKSPACE_KEY = "unit_labels_v1"
UNREADABLE_KEY = WORKSPACE_KEY + "_unreadable"
_FIELDS = {"doc_id", "channel", "channel_name", "channel_kind", "labels"}
#: What reading a damaged record can raise; the last is a number too long for a float.
_DAMAGED = (KeyError, TypeError, ValueError, OverflowError)


def prepare_unit_label_workspace(extra: dict) -> tuple[str, ...]:
    """Quarantine an unreadable section without losing it or blocking future saves."""
    if WORKSPACE_KEY not in extra or isinstance(extra[WORKSPACE_KEY], list):
        return ()
    key = UNREADABLE_KEY
    suffix = 1
    while key in extra:
        key = f"{UNREADABLE_KEY}_{suffix}"
        suffix += 1
    extra[key] = extra[WORKSPACE_KEY]
    extra[WORKSPACE_KEY] = []
    return ("The units of earlier calibrations could not be read. Their original contents are "
            "preserved in the project; tables measured before a gain change show the unit they "
            "were detected with.",)


def _labels_of(rec: Any) -> dict[tuple[float, float], str]:
    """The labels of one record; one of :data:`_DAMAGED` for a damaged one or one written by a
    later build."""
    if set(rec) != _FIELDS:
        raise ValueError("unsupported fields")
    labels = {}
    for gain, offset, unit in rec["labels"]:
        gain, offset = float(gain), float(offset)
        if not (math.isfinite(gain) and math.isfinite(offset) and gain) or not isinstance(unit, str):
            raise ValueError(f"not a calibration and its unit: {[gain, offset, unit]!r}")
        labels[gain, offset] = unit
    return labels


def _channel_of(rec: dict, channels) -> int | None:
    return resolve_channel(channels, rec["channel"], rec["channel_name"], rec["channel_kind"])[0]


def capture_unit_labels(session, previous: Any = None, *, unrestored: Iterable[str] = ()) -> list:
    """The records to save: what the session knows of every open channel, merged over ``previous``
    so a record for a recording that is not open (or one this build cannot read) is kept.

    ``unrestored`` holds the persistent keys of the recordings whose saved tables could not be put
    back and go into the project again as they were. Where the user has opened such a recording by
    hand, the session knows nothing of the gains of those tables: what was saved is then kept under
    what it does know. Otherwise the session's word replaces it, also when it knows nothing: the
    tables went when the recording was closed, and an old label must not outlive a correction."""
    if previous is not None and not isinstance(previous, list):
        raise ValueError("Cannot overwrite an unreadable section of earlier units.")
    records = copy.deepcopy(previous) if previous else []
    unrestored = tuple(unrestored)
    keys = {persistent_key(doc) for doc in session.documents()}

    def channel_in(rec: Any, key: str, channels) -> int | None:
        """The channel of this recording that ``rec`` is about; None for any other record."""
        try:
            _labels_of(rec)
            stored = str(rec["doc_id"])
            # A record of another open recording needs no look at the disk.
            if stored != key and (stored in keys or not same_source(stored, key)):
                return None
            return _channel_of(rec, channels)
        except _DAMAGED:
            return None                     # damaged, or from a later build: kept verbatim

    for doc in session.documents():
        key, channels = persistent_key(doc), doc.meta.channels
        saved: dict[int, dict] = {}
        others = []
        for rec in records:
            channel = channel_in(rec, key, channels)
            if channel is None:
                others.append(rec)
            else:
                saved.setdefault(channel, {}).update(_labels_of(rec))
        records = others
        if saved and not any(same_source(stored, key) for stored in unrestored):
            saved = {}
        for info in channels:
            live = session.calibration(doc.doc_id, info.index).fingerprint()
            labels = saved.get(info.index, {})
            labels.update((fingerprint, unit) for fingerprint, unit
                          in session.unit_labels(doc.doc_id, info.index).items()
                          if fingerprint != live)
            if labels:
                name, kind = channel_identity(info)
                records.append({"doc_id": key, "channel": int(info.index), "channel_name": name,
                                "channel_kind": kind,
                                "labels": [[float(gain), float(offset), unit]
                                           for (gain, offset), unit in labels.items()]})
    return records


def restore_unit_labels(session, doc_id: str, records: Any, *,
                        match_key: str | None = None) -> tuple[str, ...]:
    """Give the session back what was saved for ONE just-landed recording; messages, never raises.

    Called before the project's calibrations go in: ``Session.set_calibration`` then has the last
    word on the label its own gain has now."""
    doc = session.document(doc_id)
    key = match_key if match_key is not None else persistent_key(doc)
    if not isinstance(records, list):
        return ("The units of earlier calibrations could not be restored: expected a list.",)
    messages = []
    for rec in records:
        if not isinstance(rec, dict):
            messages.append("A malformed entry among the units of earlier calibrations was not "
                            "applied.")
            continue
        if not same_source(str(rec.get("doc_id", "")), key):
            continue
        try:
            labels, channel = _labels_of(rec), _channel_of(rec, doc.meta.channels)
        except _DAMAGED as exc:
            messages.append(f"{doc.display_name}: the units of its earlier calibrations were not "
                            f"applied ({exc}).")
            continue
        if channel is not None:             # else the banner says it for the channel's calibration
            session.restore_unit_labels(doc_id, channel, labels)
    return tuple(messages)
