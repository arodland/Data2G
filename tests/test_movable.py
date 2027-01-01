"""FM bursts on a movable band (data2g.movable): every band and both symbols round-trip, through the FM simulator as well; the opening
is found, told from other bursts, and never read out of noise. FM profile only."""

import numpy as np
import pytest

from data2g import codes, config, fmchannel, modem

pytestmark = pytest.mark.skipif(config.PROFILE != "fm", reason="movable bursts exist under DATA2G_PROFILE=fm only")
if config.PROFILE == "fm":
    from data2g import movable as mv
    from data2g.config import FS
    from data2g.waveform.sync import SyncError

    LAYOUTS = [mv.Layout(lo, hi, list(mv.SYMBOLS)[i % 2], mv.CODES[i % len(mv.CODES)]) for i, (lo, hi) in enumerate(mv.BANDS)]
else:
    LAYOUTS = []


def _burst(lay, n_cw, seed=0, **kw):
    rng = np.random.default_rng(seed)
    sent = [rng.bytes(codes.payload_bytes(lay.spec)) for _ in range(n_cw)]
    return sent, mv.modulate(sent, lay, **kw)


def _pad(x):
    return np.concatenate([np.zeros(FS // 3), x, np.zeros(FS // 5)])


@pytest.mark.parametrize("lay", LAYOUTS, ids=lambda q: f"{q.low}-{q.top}-{q.symbol}-{q.code}")
def test_every_band_round_trips(lay):
    sent, x = _burst(lay, 3, tilt_db_oct=-3.0, level_db=-4.0)
    r = mv.receive(_pad(x) + 1e-3 * np.random.default_rng(1).standard_normal(len(_pad(x))))
    assert r["layout"] == lay and r["payloads"] == [(p, True) for p in sent]


@pytest.mark.parametrize("symbol", ["fast", "slow"])
@pytest.mark.parametrize("n_cw", [1, 2, 17, 64])
def test_any_length(symbol, n_cw):
    lay = mv.Layout(300, 5650, symbol, "f108-64l-r67")
    sent, x = _burst(lay, n_cw)
    assert len(x) == round(mv.burst_seconds(lay, n_cw) * FS)
    cells = mv.deal(lay, n_cw)
    assert len(np.unique(cells)) == len(cells) == n_cw * lay.spec.coded_bits // lay.bits
    assert mv.receive(_pad(x))["payloads"] == [(p, True) for p in sent]


@pytest.mark.parametrize("radio,lo,hi,tilt,code", [("mic", 450, 2750, -3.0, "f108-64l-r50"), ("flat", 300, 5650, 3.0, "f108-64l-r67")])
@pytest.mark.parametrize("symbol", ["fast", "slow"])
@pytest.mark.parametrize("ppm", [-150.0, 0.0, 150.0])
def test_through_radios_with_unlike_clocks(radio, lo, hi, tilt, code, symbol, ppm):
    lay = mv.Layout(lo, hi, symbol, code)
    sent, x = _burst(lay, 6, tilt_db_oct=tilt)
    y = fmchannel.FmChannel("static", radio, 22.0, seed=3, duration_s=6.0, drive_dev_hz=1400.0, ppm=ppm).apply(_pad(x))
    r = mv.receive(y)
    assert r["payloads"] == [(p, True) for p in sent]
    assert abs(r["clock_ppm"] + ppm) < 15  # (a fast sender's burst is short; the simulator makes it a whole number of samples)


def test_resent_codewords_combine():
    """Two copies at different redundancy versions, each too weak to read alone, read together."""
    lay = mv.Layout(300, 3150, "fast", "f108-64l-r67")
    rng = np.random.default_rng(5)
    sent = [rng.bytes(codes.payload_bytes(lay.spec)) for _ in range(4)]
    buf, alone = [None] * 4, 0
    for rv in (0, 1):
        x = _pad(mv.modulate(sent, lay, rvs=[rv] * 4))
        r = mv.soft(x + 0.42 * rng.standard_normal(len(x)), dict(layout=lay, n_cw=4, at=(at := FS // 3 + config.LEADIN_SAMPLES + mv.opening_samples()),
                                                                 end=at + mv.data_samples(lay, 4)))
        for i in range(4):
            soft = codes.plain(lay.spec, r["llr"][i], i, rv)
            buf[i] = codes.combine(lay.spec, buf[i], soft, rv)
            alone += rv == 0 and codes.decode_many(lay.spec, r["llr"][i][None], index=i)[0][1]
    assert alone == 0
    assert [codes.decode_buffer(lay.spec, b, 1, index=codes.PLAIN)[0] for b in buf] == [(p, True) for p in sent]


def test_an_ordinary_burst_is_not_one_and_the_other_way_round():
    spec = config.SUBMODES["qpsk-r1/2"]
    x = _pad(modem.modulate([bytes(codes.payload_bytes(spec))] * 3, spec))
    with pytest.raises(SyncError):
        mv.receive(x)
    y = _pad(_burst(mv.Layout(300, 3150, "slow", "f108-qpsk-r41"), 3)[1])
    try:
        b = modem.demodulate(y)
    except SyncError:
        return
    assert not any(b.crc_ok)


def test_noise_is_not_one():
    rng = np.random.default_rng(9)
    for radio in ("mic", "flat"):
        y = fmchannel.FmChannel("static", radio, 0.0, seed=1, duration_s=9.0, keyup_s=8.0).apply(np.zeros(8 * FS)) + 1e-3 * rng.standard_normal(8 * FS)
        for i in range(0, 8 * FS - FS, FS // 2):
            with pytest.raises(SyncError):
                mv.find(y[i : i + FS])


def test_a_cut_burst_is_refused():
    lay = mv.Layout(300, 3150, "slow", "f108-qpsk-r41")
    with pytest.raises(SyncError):
        mv.receive(_burst(lay, 4)[1][: -FS // 2])


def test_what_no_layout_has():
    for bad in ((300, 3000, "slow", "f108-qpsk-r41"), (300, 3150, "medium", "f108-qpsk-r41"), (300, 3150, "slow", "qpsk-r1/2")):
        with pytest.raises(ValueError):
            mv.Layout(*bad)
    with pytest.raises(ValueError):
        mv.modulate([], mv.Layout(300, 3150, "slow", "f108-qpsk-r41"))
