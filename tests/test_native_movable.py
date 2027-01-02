"""Native parity of FM's movable bands and of where a receiver asks for them (data2g.movable, data2g.arq.place, the shifter's use of them;
native/core/movable, native/core/arq/place). FM profile only."""

import types

import numpy as np
import pytest

from data2g import codes, config, modem, movable as mv

pytestmark = pytest.mark.skipif(config.PROFILE != "fm", reason="movable bands exist under DATA2G_PROFILE=fm only")
if config.PROFILE == "fm":
    from data2g import fmchannel
    from data2g.arq import phy as PHY, place as PL, policy as G, predictor as P, probe as PR
    from data2g.arq.link import Slot, TxBurst
    from data2g.config import FS


@pytest.fixture(scope="module")
def native():
    return pytest.importorskip("data2g_native")


LAYOUTS = [(300, 6400, "slow", "fm-256l-r87"), (450, 3150, "fast", "fm-qpsk-r21"), (600, 2000, "slow", "fm-16qam-r41"), (300, 5650, "fast", "fm-64l-r50"),
           (900, 4300, "fast", "fm-256l-r67")]


def _coded(lay, n, seed):
    rng = np.random.default_rng(seed)
    return np.array([codes.encode(lay.spec, rng.bytes(codes.payload_bytes(lay.spec)), 0, 0, i) for i in range(n)], dtype=np.uint8)


def test_layouts_match(native):
    N = native.movable
    for args in LAYOUTS:
        lay = mv.Layout(*args)
        for n in (1, 2, 7, 64):
            assert list(N.shape(lay, n)) == list(mv.shape(lay, n)) and list(N.groups(lay, n)) == list(mv.groups(lay, n))
            np.testing.assert_array_equal(N.deal(lay, n), np.ravel(mv.deal(lay, n)))
            assert [tuple(q) for q in N.ready(lay, n)] == [tuple(q) for q in mv.ready(lay, n)]
            assert N.burst_seconds(lay, n) == pytest.approx(mv.burst_seconds(lay, n), abs=1e-12)
        for t in (-3.0, 0.0, 3.0):
            np.testing.assert_allclose(N.tilt(lay, t), mv.tilt(lay, t), rtol=1e-12)
    for cap in (0, 1, 2):
        assert N.plain(cap, mv.CODES[0]) == mv.plain(cap, mv.CODES[0])


@pytest.mark.parametrize("args", LAYOUTS)
def test_bursts_match_both_ways(native, args):
    N, lay, n = native.movable, mv.Layout(*args), 6
    coded = _coded(lay, n, 1)
    x = mv.modulate_coded(coded, lay, 3.0, -1.5)
    np.testing.assert_allclose(N.modulate_coded(coded, lay, 3.0, -1.5), x, atol=1e-9)
    rng = np.random.default_rng(2)
    y = np.concatenate([np.zeros(3000), np.interp(np.arange(len(x)) * (1 + 20e-6), np.arange(len(x)), x), np.zeros(3000)])
    y += rng.normal(0, 0.03, len(y))
    got, want = N.find(y), mv.find(y)
    assert got["layout"] == want["layout"] == lay
    assert {k: got[k] for k in ("n_cw", "start", "at", "end", "band")} == {k: want[k] for k in ("n_cw", "start", "at", "end", "band")}
    assert got["score"] == pytest.approx(want["score"], rel=1e-6)
    a, b = N.pilots_there(y, want), mv.pilots_there(y, want)
    assert a[0] == b[0] and a[1] == pytest.approx(b[1], rel=1e-9)
    a, b = N.soft(y, want), mv.soft(y, want)
    assert a["ready"] == b["ready"] == n and abs(a["clock_ppm"] - b["clock_ppm"]) < 1.0
    np.testing.assert_allclose(10 * np.log10(a["snr"]), 10 * np.log10(b["snr"]), atol=0.1)
    np.testing.assert_allclose(a["symbol_noise"], b["symbol_noise"], rtol=0.02)
    a, b = (np.clip(q["llr"], -30, 30) for q in (a, b))  # (past it Python's 1 - p rounds to nothing)
    assert np.mean(np.abs(a - b)) < 0.01 * np.mean(np.abs(b))
    cut = y[: want["at"] + mv.ready(lay, n)[0][1] * (mv.SYMBOLS[lay.symbol][0] + mv.CP) + mv.CP + 10]
    if len(mv.ready(lay, n)) > 1:
        a, b = N.soft(cut, want, True), mv.soft(cut, want, partial=True)
        assert a["ready"] == b["ready"] > 0
        a, b = (np.clip(q["llr"], -30, 30) for q in (a, b))
        assert np.mean(np.abs(a - b)) < 0.01 * np.mean(np.abs(b))


def test_noise_and_a_late_start_are_no_burst(native):
    N, lay = native.movable, mv.Layout(*LAYOUTS[0])
    rng = np.random.default_rng(3)
    with pytest.raises(ValueError):
        N.find(rng.normal(0, 1, 2 * FS))
    x = np.concatenate([np.zeros(FS // 2), mv.modulate_coded(_coded(lay, 2, 4), lay)])
    assert N.find(x[: FS // 2 + mv.opening_samples() - 300]) is mv.find(x[: FS // 2 + mv.opening_samples() - 300]) is None


@pytest.mark.parametrize("probe", [False, True])
@pytest.mark.parametrize("mode,n", [("fm-256l-r80", 24), ("fm-qpsk-r21", 1), ("qpsk-r1/3", 6)])
def test_a_streamed_burst_is_the_whole_one(native, mode, n, probe):
    """Built a quarter second at a time as built at once: for the card, at full scale."""
    spec = config.SUBMODES[mode]
    rng = np.random.default_rng(5)
    burst = TxBurst(mode, [Slot((7, 0, i), 0, rng.bytes(codes.payload_bytes(spec))) for i in range(n)], 1, 2, probe=probe,
                    place=PL.Place(300, 6400, "slow", 3.0, 1.5) if mode.startswith("fm-") else None)
    want = native.phy.full_scale(native.phy.tx_audio(burst), burst)
    np.testing.assert_allclose(want, PHY.full_scale(PHY.tx_audio(burst), burst), atol=1e-8)
    got = native.phy.tx_stream(burst, FS // 4)
    if probe and not mode.startswith("fm-"):
        assert got is None
        return
    assert got is not None
    np.testing.assert_allclose(got[0], want, atol=1e-8)
    assert n < 20 or got[1][0] < len(want) / 4


def _sounding(radio, cnr, seed=1):
    x = PR.waveform()
    rms = np.sqrt(np.mean(x[np.abs(x) > 0] ** 2))
    drive = {"mic": 1460.0, "flat": 2350.0}[radio] * rms
    return fmchannel.FmChannel("static", radio, cnr, seed=seed, duration_s=6.0, drive_dev_hz=drive).apply(x)


def _same_path(n, p):
    np.testing.assert_allclose(n.density, p.density, atol=1e-6)
    np.testing.assert_allclose(n.levels, p.levels, atol=1e-9)
    np.testing.assert_allclose(n.distortion, p.distortion, rtol=1e-6)
    assert n.sounded == p.sounded and n.roof == p.roof and n.used == p.used
    assert n.shift == pytest.approx(p.shift, abs=1e-6) and n.worse == pytest.approx(p.worse, rel=1e-6)
    assert n.snr_w() == pytest.approx(p.snr_w(), abs=1e-6) and str(n) == str(p)


@pytest.mark.parametrize("radio,cnr", [("mic", 12), ("mic", 25), ("flat", 15), ("flat", 30), (None, 14)])
def test_paths_match(native, radio, cnr):
    N = native.place
    if radio is None:
        p, n = PL.Path.guess(cnr), N.Path.guess(cnr)
    else:
        y = _sounding(radio, cnr)
        p, n = PL.Path.heard(PR.analyse(y)), N.Path.heard(native.probe.analyse(y))
    _same_path(n, p)
    rng = np.random.default_rng(int(cnr))
    for k in range(6):
        for fading in (False, True):
            for most in (3150, np.inf):
                assert n.choose(fading, most) == p.choose(fading, most)
        at = p.choose(k % 2 == 1)
        np.testing.assert_allclose(n.snr_db(at), p.snr_db(at), atol=1e-6)
        for code in mv.CODES:
            assert n.odds(code, at, k % 2 == 1, 0.5 * k) == pytest.approx(p.odds(code, at, k % 2 == 1, 0.5 * k), abs=1e-6)
        assert n.mi(at) == pytest.approx(p.mi(at), abs=1e-9)
        got = p.snr_db(at) + rng.normal(-3.0 if k == 0 else 0.0, 1.0, len(p.snr_db(at)))
        for q in (n, p):
            q.burst(at, got, k != 3)
            q.ordinary(12.0 + k, k != 4)
        _same_path(n, p)


def test_requests_match(native):
    N = native.place
    for v in range(1 << 16):
        b = v.to_bytes(2, "big")
        got = PL.unpack(b)
        if v % 7 == 0:
            assert N.unpack(b) == got
            assert N.pack(*got) == PL.pack(*got)
    for cap in (0, 1, 2):
        assert N.plain(cap) == PL.plain(cap)
    place = PL.Place(300, 6400, "slow", 3.0, 5.0)
    assert N.level_db(place) == place.level_db
    for code in mv.CODES:
        for k in (1, 3, 40):
            assert N.short_step(place, code, k) == PL.short_step(place, code, k)
            assert N.seconds(place, code, k) == pytest.approx(PL.seconds(place, code, k))


class _Station:
    """What GearShifter reads of a link.Station."""

    def __init__(self, cap, rng):
        self.cap, self.peer_recommend, self.peer_reply_recommend, self.peer_size_hint = cap, None, None, 1
        self.peer_wants_dup = self.chat = self.peer_chat = False
        self.peer_queued, self.misses, self.esc_floor, self.last_rx_data, self.tx_end = 0, int(rng.integers(3)), 0, True, None
        self.rx = types.SimpleNamespace(buf={}, submode=None, harq={}, cum=0)
        self.tx = types.SimpleNamespace(pending=lambda: True)


@pytest.mark.parametrize("seed", range(4))
def test_shifters_ask_for_the_same(native, seed):
    """The same bursts heard: the same mode, size, reply and place asked for, and the same sending."""
    from tests.native_subs import gear

    rng = np.random.default_rng(seed)
    Native = gear.substitutions(native)[(G, "GearShifter")]
    p, n = G.GearShifter(), Native()
    y = _sounding("flat" if seed % 2 else "mic", 14 + 4 * seed, seed)
    assert n.place_request() is p.place_request() is None
    used = None
    for t in range(14):
        m = dict(snr_est=float(rng.uniform(6, 22)), spread_est=config.DEFAULT_SPREAD_HZ, delay_est_ms=0.0, headroom=2.0, frames=8.0,
                 n0_spread_db=float(rng.uniform(0, 2.0 if seed == 3 else 0.8)))
        m |= {f"mi_{c}": float(P.capacity(m["snr_est"], c)) for c in P.CONSTS}
        name = "qpsk-r1/3"
        if used is not None and used[1].startswith("fm-"):
            name = used[1]
            lay = used[0].layout(name)
            m["movable"] = (lay, p.path.snr_db(used[0]) + rng.normal(-1, 1, len(lay.carriers)))
        st = _Station(2 if seed else 1, rng)
        for s in (n, p):
            s.observe(m, name, 10.0 * t)
            if t == 5:
                s.sounded(PR.analyse(y))
            s.outcome(name, 3, 4, usable=t % 5 != 4)
        a, b = n.recommend(st), p.recommend(st)
        assert tuple(a) == tuple(b) and n.want == p.want, (t, a, b, n.want, p.want)
        ra, rb = n.place_request(), p.place_request()
        assert (ra[0], bool(ra[1])) == (rb[0], bool(rb[1]))
        _same_path(n.path, p.path)
        used = (p.want, G.decode(b[0])) if p.want else None
        if used:
            assert n.seconds(config.SUBMODES["fm-64l-r50"], 9) == pytest.approx(p.seconds(config.SUBMODES["fm-64l-r50"], 9))
        for s in (n, p):  # and as the sender it asks
            s.take_place(rb[0])
            s.heard_start(t % 3 != 0)
        st.peer_recommend = b[0]
        assert tuple(n.choose(st, 0)) == tuple(p.choose(st, 0))
        for q in (40, 4000, 9000):
            assert tuple(n.shorten(*p.choose(st, 0), q)) == tuple(p.shorten(*p.choose(st, 0), q))
        assert n.next_capacity(st) == p.next_capacity(st) and n.sound_now(7000) == bool(p.sound_now(7000)) and n.mine == p.mine
        assert n.airtime("fm-64l-r50", 9) == pytest.approx(p.airtime("fm-64l-r50", 9))
        assert n.peer_airtime("fm-64l-r50", 9) == pytest.approx(p.peer_airtime("fm-64l-r50", 9))
