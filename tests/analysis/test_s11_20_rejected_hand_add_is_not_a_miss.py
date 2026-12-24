"""S11-20 -- a hand-added event the user then rejects is not one the detector missed.

The Detector score counted every hand-added row as "missed", rejected or not, so recall and F1
stayed lowered and matched plus missed no longer equalled the kept truth.
"""
from __future__ import annotations

import pandas as pd

from nanoscope.analysis.scoring import score_detection


def _table(rows: "list[tuple[bool, bool]]") -> pd.DataFrame:
    """(accepted, added) per row."""
    return pd.DataFrame({"event_id": range(len(rows)),
                         "accepted": [a for a, _ in rows],
                         "added": [h for _, h in rows]})


def test_a_rejected_hand_added_event_is_neither_truth_nor_a_miss():
    # 12 detected and kept, 2 detected and rejected, 1 added by hand and then rejected.
    score = score_detection(_table([(True, False)] * 12 + [(False, False)] * 2 + [(False, True)]))

    assert (score.tp, score.fp, score.fn, score.n_truth, score.n_detected) == (12, 2, 0, 12, 14)
    assert score.tp + score.fn == score.n_truth
    assert score.recall == 1.0 and score.missed_ids == []


def test_a_kept_hand_added_event_is_still_a_miss():
    score = score_detection(_table([(True, False)] * 12 + [(True, True), (False, True)]))

    assert (score.tp, score.fn, score.n_truth) == (12, 1, 13)
    assert score.missed_ids == [12]


def test_a_rejected_hand_add_alone_leaves_the_table_unscored():
    """Nothing in the table then disagrees with the detector, so the panel says it is not
    scored yet rather than showing ratios that follow from the construction."""
    score = score_detection(_table([(True, False)] * 3 + [(False, True)]))

    assert score.n_user_gestures == 0
