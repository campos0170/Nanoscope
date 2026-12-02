"""A :class:`SettingsSuggestion` built by hand: what the Suggest settings window shows.

The window's tests (and a probe that grabs its picture) need a suggestion without paying for a
measurement, so this builds one with the shape ``analysis/detector_tuning`` documents: the
dataclasses with their fields, the two recall frames with exactly the documented columns, a
candidates table. The NUMBERS are made up but plausible (a 5 pA-sigma recording at 50 kHz, a
4-minute noise bench). It imports nothing from ``tests`` and nothing from the window, so a probe
can load it by path.
"""
from __future__ import annotations

import math

import pandas as pd

from nanoscope.analysis.detector_tuning import (
    CUSUM, SCHMITT, FalseRate, SettingsSuggestion)

SIGMA = 2.4                                   # pA, the noise RMS the thresholds multiply
DEPTHS = (2.0, 3.0, 4.0, 5.0, 7.0, 10.0)      # sigma
DWELLS = (4e-5, 1e-4, 4e-4, 1.6e-3, 6.3e-3, 2e-2)   # seconds
N_PLANTED = 20

#: ``module id -> (current, suggested, changed)`` as the analysis would hand them over.
SCHMITT_KEYS = ({"k_in": 5.0, "k_out": 2.0, "merge_gap_s": 0.0},
                {"k_in": 4.5, "k_out": 1.8, "merge_gap_s": 0.0002},
                ("k_in", "k_out", "merge_gap_s"))
CUSUM_KEYS = ({"cusum_k": 0.75, "cusum_h": 28.0, "min_dwell_s": 1e-3},
              {"cusum_k": 1.0, "cusum_h": 20.0, "min_dwell_s": 2e-5},
              ("cusum_k", "cusum_h", "min_dwell_s"))


def poisson_upper95(n: int, minutes: float) -> float:
    """One-sided 95 % upper bound on a rate from ``n`` events in ``minutes`` (exact Poisson)."""
    from scipy.stats import chi2

    return float(chi2.ppf(0.95, 2 * (n + 1)) / 2.0 / minutes)


def false_rate(n: int, minutes: float = 4.0) -> FalseRate:
    return FalseRate(n_false=n, noise_minutes=minutes, per_min=n / minutes,
                     upper95_per_min=poisson_upper95(n, minutes))


def recall_frame(*, sensitivity: float, split: float = 0.0, sigma: float = SIGMA) -> pd.DataFrame:
    """One row per (dwell, depth) cell. ``sensitivity`` shifts the found fraction up (0..1)."""
    rows = []
    for dwell in DWELLS:
        for depth in DEPTHS:
            # deeper and longer events are found more often; ``sensitivity`` lowers the bar
            x = 1.1 * math.log(depth / (2.4 - 1.4 * sensitivity)) + 0.35 * math.log10(dwell / 4e-5) - 0.2
            fraction = 1.0 / (1.0 + math.exp(-2.2 * x))
            found = int(round(N_PLANTED * min(1.0, max(0.0, fraction))))
            share = 0.0 if split != split else split           # NaN: none found, none split
            n_split = int(round(found * share)) if dwell >= 5e-3 else 0
            rows.append({"dwell_s": dwell, "depth_sigma": depth, "depth": depth * sigma,
                         "n_planted": N_PLANTED, "n_found": found, "n_split": n_split})
    return pd.DataFrame(rows, columns=["dwell_s", "depth_sigma", "depth", "n_planted",
                                       "n_found", "n_split"])


def make_suggestion(module_id: str = SCHMITT, *, current: dict | None = None,
                    suggested: dict | None = None, changed: tuple[str, ...] | None = None,
                    false_now: int = 31, false_new: int = 0, minutes: float = 4.0,
                    target: float = 1.0, shortest_dwell_s: float | None = None,
                    notes: tuple[str, ...] | None = None, units: str = "pA",
                    split_now: float = 0.4, split_new: float = 0.08,
                    recording: str = "pore_a.dat") -> SettingsSuggestion:
    """A suggestion for ``module_id`` shaped like the analysis's. Every argument overrides one
    field; the defaults describe a Schmitt suggestion that changes all three of its keys."""
    base_current, base_suggested, base_changed = SCHMITT_KEYS if module_id == SCHMITT else CUSUM_KEYS
    current = dict(base_current if current is None else current)
    suggested = dict(base_suggested if suggested is None else suggested)
    if changed is None:
        changed = tuple(k for k in suggested if suggested[k] != current.get(k))
    if shortest_dwell_s is None:
        shortest_dwell_s = suggested.get("min_dwell_s", current.get("min_dwell_s", 2e-5))
    if notes is None:
        notes = (
            "Rectangular events planted in already-filtered noise are sharper than real ones, "
            "so events near or below this recording's rise time of 0.07 ms are found more often "
            "here than they would be in reality.",
            "A low-pass in the Preprocess tab, or a larger Merge gap, reduces splitting; this "
            "tool does not change the Preprocess chain.",
        )
    candidates = pd.DataFrame([
        {**{k: v for k, v in current.items()}, "noise_minutes": minutes, "n_false": false_now,
         "false_per_min": false_now / minutes, "upper95_per_min": poisson_upper95(false_now, minutes),
         "meets_target": false_now / minutes <= target, "mean_recall": 0.51, "chosen": False},
        {**{k: v for k, v in suggested.items()}, "noise_minutes": minutes, "n_false": false_new,
         "false_per_min": false_new / minutes, "upper95_per_min": poisson_upper95(false_new, minutes),
         "meets_target": false_new / minutes <= target, "mean_recall": 0.66, "chosen": True},
    ])
    return SettingsSuggestion(
        module_id=module_id, recording=recording, units=units, polarity=-1, sigma=SIGMA,
        target_false_per_min=target, shortest_dwell_s=float(shortest_dwell_s),
        current=current, suggested=suggested, changed=tuple(changed),
        false_current=false_rate(false_now, minutes), false_suggested=false_rate(false_new, minutes),
        recall_current=recall_frame(sensitivity=0.0, split=split_now),
        recall_suggested=recall_frame(sensitivity=0.5, split=split_new),
        split_long_current=split_now, split_long_suggested=split_new,
        candidates=candidates, notes=tuple(notes), seed=0, elapsed_s=23.4)


def make_cusum_suggestion(**kwargs) -> SettingsSuggestion:
    return make_suggestion(CUSUM, **kwargs)
