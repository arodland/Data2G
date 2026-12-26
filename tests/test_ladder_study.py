"""scripts/ladder_study.py's trial."""

import sys
from pathlib import Path

import pytest

from data2g.config import PROFILE

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))


@pytest.mark.skipif(PROFILE != "hf", reason="the HF ladder")
def test_a_burst_at_the_end_of_the_lead_is_searched_for():
    """Seed 159 draws a lead of 7999 samples; MPD's delay puts its front's hit past 8000, where the search stopped."""
    import ladder_study as L

    assert L.trial(("n4-qpsk-r1/5", "mpd", 30.0, 159))
