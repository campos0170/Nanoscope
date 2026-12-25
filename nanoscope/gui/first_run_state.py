"""Where the first-run claim sits in the settings store, and how to read it.

``gui.app.main`` makes the claim on a brand-new store (``first_analysis_guide.claim_first_run``)
and the window reads it to open the Guided first analysis once. What the readers must agree on
lives here: the key, the two values it takes, and how to read them.

Plain Python over a ``QSettings`` that is handed in: no widget, and nothing imported from ``gui``,
which is what lets a panel import it.
"""

from __future__ import annotations

__all__ = ["FIRST_RUN_DONE", "FIRST_RUN_KEY", "FIRST_RUN_PENDING", "first_run_guide_due"]

#: The settings key of the claim. Absent means no claim was made. ``claim_first_run`` writes it
#: (and takes it back if the store cannot keep it) and ``finish_first_run`` rewrites it; nothing
#: else does.
FIRST_RUN_KEY = "onboarding/first_run_v1"
#: Claimed on a brand-new store, and the Guided first analysis has not opened yet. Written before
#: the window is built, so a launch that dies before the guide opens leaves the next launch to
#: open it.
FIRST_RUN_PENDING = "pending"
#: The guide has opened: the first run is over. The word is a control level of older builds,
#: which read this key too.
FIRST_RUN_DONE = "essential"


def first_run_guide_due(settings) -> bool:
    """True while the claim is pending: the first run was claimed and the guide has not opened."""
    return str(settings.value(FIRST_RUN_KEY, "")) == FIRST_RUN_PENDING
