"""The analysis forms' un-run edits, one per event table, kept in the v11 workspace (design §5.2
and §8, the owner's decision 4).

The sibling of :mod:`nanoscope.core.table_choice_state`, with the same contract: one versioned key
in ``workspace.extra`` (no project VERSION bump, because a v11 build preserves unknown extras
byte-for-byte), records keyed by the document's PERSISTENT key and matched with
:func:`~nanoscope.core.identity.same_source` (never a ``doc_id``, which carries a per-load
token), unknown or malformed records preserved verbatim and never applied, and an unreadable
section quarantined rather than overwritten.

A record is ``{"doc_id": <persistent key>, "channel": <index>, "channel_name": <name or None>,
"module_id": <the table's module id, or None for a channel with no table yet>, "state": <the
form, as AnalysisPanel.form_state() gives it>}``. The panel owns the live drafts; this module only
moves them in and out of a project.

ONE RULE DIFFERS FROM THE TABLE CHOICES, and it is why this is not a copy of that module. A
channel's table choice outlives the session's interest in it, so a saved choice is replaced only
by a live one. A draft does not: it is DROPPED when its form produces a run, or when the user
puts the form back, and that absence is information. Merging the live drafts over the previous
save the way the choices are merged kept every draft the session had since run away, and the
next reopen put a form back that its own run had already settled. So the live session is the
authority for exactly the channels it holds (:func:`capture_form_drafts`' ``held``): every
readable record about one of them is replaced by the live drafts, present or not, and a record
about a recording that is not open, or a channel that did not come back as itself, is kept.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping
from typing import Any

from .identity import same_source

WORKSPACE_KEY = "analysis_form_drafts_v1"
UNREADABLE_KEY = WORKSPACE_KEY + "_unreadable"
_FIELDS = {"doc_id", "channel", "channel_name", "module_id", "state"}
#: The parts of a form state this build can put back (``AnalysisPanel.form_state``). A state
#: naming any other part was written by a build that knows more than this one, so its draft
#: is kept for that build and never half-applied by this one.
_PARTS = frozenset({"detection", "intents", "ml", "baseline", "background"})
#: What the forms' restores cast each value of a part to (``DetectionPanel.set_params``,
#: ``BaselinePanel.restore_form_state``): a value they would refuse, or read as something
#: else (``bool("no")``), makes the draft one this build cannot apply (S10-FORM1). A key
#: not named here is not checked; the panel's restore stays the last guard for those.
_NUMBER, _NUMBER_OR_NONE, _FLAG, _TEXT = "number", "number or None", "bool", "str"
_VALUE_KINDS: dict[str, dict[str, str]] = {
    "detection": {
        **dict.fromkeys((
            "k_in", "k_out", "cusum_k", "cusum_h", "min_dwell_s", "filter_order",
            "detrend_window_s", "detrend_percentile", "detrend_asls_lam", "detrend_asls_p",
            "detrend_asls_niter", "detrend_asls_decim", "detrend_rough_s", "detrend_base_s",
            "detrend_mask_sigma", "detrend_dilate_ms", "detrend_sg_poly", "detrend_sg_decim",
            "notch_freq_hz", "notch_harmonics", "notch_q", "median_window_s", "hp_cutoff_hz",
            "hp_order", "rmean_window_s", "savgol_window_s", "savgol_polyorder",
            "normalize_clip_sigma"), _NUMBER),
        **dict.fromkeys(("max_dwell_s", "merge_gap_s", "filter_cutoff_hz", "detrend_decim",
                         "polarity"), _NUMBER_OR_NONE),
        **dict.fromkeys(("detrend_enabled", "notch_enabled", "median_enabled", "hp_enabled",
                         "rmean_enabled", "savgol_enabled", "normalize_enabled",
                         "cusum_rejoin"), _FLAG),
        **dict.fromkeys(("filter_kind", "detrend_method", "hp_kind", "normalize_mode",
                         "cusum_edges"), _TEXT),
    },
    "baseline": {"rough_s": _NUMBER_OR_NONE, "base_s": _NUMBER_OR_NONE, "source": _TEXT},
}


def _kind_ok(kind: str, value: Any) -> bool:
    if kind == _FLAG:
        return isinstance(value, bool)
    if kind == _TEXT:
        return isinstance(value, str)
    if value is None:
        return kind == _NUMBER_OR_NONE
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _values_readable(state: dict) -> bool:
    """Does every value :data:`_VALUE_KINDS` names hold what its form's restore takes?"""
    return (all(_kind_ok(kind, state[part][key])
               for part, kinds in _VALUE_KINDS.items() if part in state
               for key, kind in kinds.items() if key in state[part])
            and ("background" not in state or background_state_readable(state["background"])))


def background_state_readable(state: Any) -> bool:
    """Validate a background editor draft without interpreting unfinished numeric text.

    A future schema is preserved by the project layer rather than partially restored.
    Source bindings are checked structurally here; the editor checks them against the
    active recording and calibration before calculating anything.
    """
    if not isinstance(state, dict) or set(state) != {"output_mode", "draft"}:
        return False
    if state["output_mode"] not in ("zero_centered_display", "retained_offset_runtime"):
        return False
    draft = state["draft"]
    fields = {"version", "source", "units", "binding", "regions", "anchors",
              "interpolation", "edge_policy", "segment_policy", "reference",
              "shift", "scale", "offset", "resampling"}
    if not isinstance(draft, dict) or set(draft) != fields:
        return False
    if type(draft["version"]) is not int or draft["version"] != 1:
        return False
    for key, choices in {
        "source": ("automatic", "anchors", "intervals", "recording"),
        "interpolation": ("constant", "linear", "pchip"),
        "edge_policy": ("refuse", "hold"),
        "segment_policy": ("separate", "continuous"),
        "resampling": ("none", "linear"),
    }.items():
        if draft[key] not in choices:
            return False
    if not all(isinstance(draft[key], str) for key in ("units", "shift", "scale", "offset")):
        return False
    for key in ("regions", "anchors"):
        rows = draft[key]
        if (not isinstance(rows, list) or len(rows) > 10_000
                or any(not isinstance(row, list) or len(row) != 3
                       or not all(isinstance(cell, str) for cell in row) for row in rows)):
            return False

    def source_key(value: Any, fields: set[str]) -> bool:
        return (isinstance(value, dict) and set(value) == fields
                and isinstance(value["doc_key"], str) and bool(value["doc_key"])
                and type(value["channel"]) is int and 0 <= value["channel"] <= 2**31 - 1)

    reference = draft["reference"]
    if reference is not None and not source_key(reference, {"doc_key", "channel"}):
        return False
    binding = draft["binding"]
    if binding is not None:
        if not source_key(binding, {"doc_key", "channel", "units", "calibration", "sample_rate_hz"}):
            return False
        if not isinstance(binding["units"], str) or binding["units"] != draft["units"]:
            return False
        def finite(value: Any) -> bool:
            try:
                return type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                return False
        calibration = binding["calibration"]
        if (not isinstance(calibration, list) or len(calibration) != 2
                or not all(finite(value) for value in calibration)):
            return False
        rate = binding["sample_rate_hz"]
        if rate is not None and (not finite(rate) or rate <= 0):
            return False
    return True


def prepare_form_draft_workspace(extra: dict) -> tuple[str, ...]:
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
    return ("The unsaved analysis-form edits could not be read. Their original contents are "
            "preserved in the project; new edits and everything else can still be saved.",)


def _readable(rec: Any) -> tuple[str, int, str | None, str | None, dict] | None:
    """``(doc_id, channel, channel_name, module_id, state)`` for a record this build can apply,
    or ``None`` for one it cannot: not a dict, a field more or less than :data:`_FIELDS`, a
    value of the wrong type, or a state with a part this build does not know."""
    if not isinstance(rec, dict) or set(rec) != _FIELDS:
        return None
    doc_id, channel = rec["doc_id"], rec["channel"]
    name, module_id, state = rec["channel_name"], rec["module_id"], rec["state"]
    if not isinstance(doc_id, str) or not doc_id:
        return None
    if isinstance(channel, bool) or not isinstance(channel, int) or channel < 0:
        return None
    if name is not None and not isinstance(name, str):
        return None
    if module_id is not None and (not isinstance(module_id, str) or not module_id):
        return None
    if (not isinstance(state, dict) or not state or not set(state) <= _PARTS
            or not all(isinstance(part, dict) for part in state.values())
            or not _values_readable(state)):
        return None
    return doc_id, channel, name, module_id, state


def _applies(rec: tuple, persistent_key: str, channels: Mapping[int, str | None]) -> bool:
    """Would the restore put this readable record on that document? Its recording, a channel
    this load has, and that channel under the name the draft was made for (a record that
    names none predates the check and goes by its index)."""
    doc_id, channel, saved_name, _module_id, _state = rec
    if not same_source(doc_id, persistent_key) or channel not in channels:
        return False
    return saved_name is None or channels[channel] in (None, saved_name)


def capture_form_drafts(live: list[dict[str, Any]], previous: Any = None,
                        held: Iterable[tuple[str, Mapping[int, str | None]]] = ()
                        ) -> list[dict[str, Any]]:
    """The records to save: every live draft, and every previous record the live session cannot
    speak for.

    ``live`` is a list of record dicts (``doc_id`` already the persistent key). ``held`` is
    ``(persistent key, {channel index: channel name})`` for every open document: a previous
    record that the restore would apply to one of those channels is the live session's to
    replace, so it goes, whether or not a live draft takes its place (see the module
    docstring). An unknown or damaged record is kept verbatim, as is a record about a
    recording that is not open."""
    if previous is not None and not isinstance(previous, list):
        raise ValueError("Cannot overwrite an unreadable analysis-form drafts section.")
    held = [(str(key), dict(channels)) for key, channels in held]

    def superseded(rec: Any) -> bool:
        parsed = _readable(rec)
        return parsed is not None and any(_applies(parsed, key, channels)
                                          for key, channels in held)

    kept = [copy.deepcopy(r) for r in (previous or []) if not superseded(r)]
    return kept + [copy.deepcopy(dict(r)) for r in live]


def restore_form_drafts(records: Any, persistent_key: str,
                        channels: Mapping[int, str | None]
                        ) -> tuple[dict[tuple[int, str | None], dict], tuple[str, ...]]:
    """The saved drafts for ONE just-landed document, and what could not be applied; never raises.

    Returns ``({(channel, module_id): state}, messages)``. ``channels`` maps each channel index
    of this load to its name, so a record whose channel was renamed or re-ordered is not put on
    the wrong trace, and one naming a channel this load lacks is not put anywhere. Neither is
    an unknown or damaged record: each is said once in ``messages`` and left in the project."""
    if not isinstance(records, list):
        return {}, ("The unsaved analysis-form edits could not be restored: expected a list.",)
    drafts: dict[tuple[int, str | None], dict] = {}
    messages: list[str] = []
    for rec in records:
        if not isinstance(rec, dict):
            messages.append("A malformed analysis-form draft was not applied.")
            continue
        if not same_source(str(rec.get("doc_id", "")), persistent_key):
            continue
        parsed = _readable(rec)
        if parsed is None:
            messages.append("An analysis-form draft was not applied (its fields are not ones "
                            "this version can read).")
            continue
        if not _applies(parsed, persistent_key, channels):
            messages.append("An analysis-form draft was not applied (the channel is not the "
                            "one it was made for).")
            continue
        _doc_id, channel, _name, module_id, state = parsed
        if (channel, module_id) in drafts:
            # The first one wins, as a duplicate sample-rate declaration does: a later
            # record silently overwriting it would make the file's order decide the form.
            messages.append("A duplicate analysis-form draft for one table was not applied.")
            continue
        drafts[(channel, module_id)] = copy.deepcopy(state)
    return drafts, tuple(messages)
