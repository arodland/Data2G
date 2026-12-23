from pathlib import Path

import pytest

from data2g import codes, cpm, threads
from data2g.arq.modes import MODES, is_cpm
from data2g.config import FS


@pytest.mark.parametrize("name", [m for m, s in MODES.items() if is_cpm(s)])
def test_cpm_bps_is_payload_over_the_codewords_airtime(name, monkeypatch):
    """c8w50's symbols are two sub-windows long: its rate goes by the symbol rate, not the tone spacing."""
    for v in threads.VARS:  # ir_study caps threads on import, and raises once numpy is loaded without them
        monkeypatch.setenv(v, "1")
    monkeypatch.syspath_prepend(str(Path(__file__).parent.parent / "scripts"))
    import ladder_page

    s = MODES[name]
    symbols = cpm.stream_symbols(s.grid, 2, False) - cpm.stream_symbols(s.grid, 1, False)
    airtime = symbols * cpm.GRIDS[s.grid].T / FS
    assert ladder_page.bps(s) == pytest.approx(8 * codes.payload_bytes(s) / airtime)
