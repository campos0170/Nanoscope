"""S11-19: the advisory every first detection carries sent the user to the wrong place.

It said to open the Preprocess tab and press "Estimate window settings". That button is not on the
tab: it is on the Event reference page of the Preprocess workspace, which the tab's
"Event reference…" button opens.
"""

from __future__ import annotations

import re

import pytest

from nanoscope.analysis import baseline as B
from nanoscope.gui.baseline_panel import BaselinePanel
from nanoscope.gui.panels import DetectionPanel

ADVISORIES = [B.UNPROBED_DEFAULT_WARNING,
              B.batch_copied_warning(B.BaselineConfig(rough_s=0.5, base_s=0.1))]


@pytest.mark.parametrize("advisory", ADVISORIES, ids=["default", "batch"])
def test_the_advisory_names_the_way_to_the_button_it_asks_for(qapp, qtbot, advisory):
    tab, reference_page = DetectionPanel(), BaselinePanel()
    qtbot.addWidget(tab)
    tab.set_preprocess_workspace_hosted(True)       # as the main window has it
    qtbot.addWidget(reference_page)
    named = re.findall("“([^”]*)”", advisory)
    assert named == [tab.baseline_reference_button.text(),
                     reference_page.probe_button.text()], advisory
