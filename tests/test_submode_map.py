"""scripts/submode_map.py: what a mode's standing is worked out against, and that the page has every mode."""

from pathlib import Path

import pytest

from data2g import codes, threads
from data2g.arq import modes as M

pytestmark = pytest.mark.skipif(M.FM, reason="the map is of the HF modes")


@pytest.fixture
def S(monkeypatch):
    for v in threads.VARS:  # ir_study caps threads on import, and raises once numpy is loaded without them
        monkeypatch.setenv(v, "1")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import submode_map

    return submode_map


def test_beaten_only_by_modes_its_session_has(S):
    th = S.load()
    for single in (True, False):
        for (m, _), by in S.beaten(th, single).items():
            if by is None:
                continue
            a, b = M.MODES[m], M.MODES[by]
            assert M.width_hz(b) <= M.width_hz(a)
            if M.is_single(b):  # a 2400 Hz session has sc24, the narrower ones sc5
                assert single and b.band == M.single_band(S.BANDS[S.band(a)])


def test_page_has_every_mode(S):
    modes = {d["name"]: d for d in S.modes_of(S.load())}
    assert set(modes) == set(M.MODES)
    for m, d in modes.items():
        assert (d["off"]["is"] == "unused") == M.is_single(M.MODES[m])
        assert d["on"]["is"] != "standby" or d["off"]["is"] in ("front", "niche")
    page = S.build(S.load())
    assert all(f'data-m="{m}"' in page for m in modes)


def test_single_carrier_bps_is_a_long_bursts(S):
    s = M.MODES["sc24-16-r3/4"]
    n = 32
    net = codes.payload_bytes(s) * 8 * n / (M.burst_seconds(s, n + 32) - M.burst_seconds(s, 32))
    assert S.L.bps(s) == pytest.approx(net, rel=0.02)
