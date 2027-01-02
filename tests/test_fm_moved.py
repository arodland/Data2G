"""FM sessions whose data go where the receiver asks (arq.place, issue #677): the request, the path model, two live engines. FM profile only."""

import numpy as np
import pytest

from data2g import config, movable as mv

pytestmark = pytest.mark.skipif(config.PROFILE != "fm", reason="movable bands exist under DATA2G_PROFILE=fm only")
if config.PROFILE == "fm":
    from data2g import fmchannel
    from data2g.arq import engine as E, place as PL, probe as PR, session as S
    from data2g.config import FM_TX_PEAK, FS


def test_every_request_reads_back_and_no_bytes_crash():
    for band in mv.BANDS:
        for symbol in mv.SYMBOLS:
            for tilt in PL.TILTS:
                for back in PL.BACKOFFS:
                    want = (PL.Place(*band, symbol, tilt, back), True, False, True)
                    assert PL.unpack(PL.pack(*want)) == want
    assert PL.unpack(PL.pack(None, False, True)) == (None, False, True, False)
    for v in range(1 << 16):
        place, *_ = PL.unpack(v.to_bytes(2, "big"))
        assert place is None or (place.low, place.top) in mv.BANDS
    with pytest.raises(ValueError):
        PL.unpack(b"\0")


def _path(radio, cnr, seed=1):
    x = PR.waveform()
    rms = np.sqrt(np.mean(x[np.abs(x) > 0] ** 2))
    drive = {"mic": 1460.0, "flat": 2350.0}[radio] * rms  # a unit-rms baseline burst at 15 kHz occupied
    return PL.Path.heard(PR.analyse(fmchannel.FmChannel("static", radio, cnr, seed=seed, duration_s=6.0, drive_dev_hz=drive).apply(x)))


def test_a_sounding_tells_a_mic_path_from_a_flat_one():
    for seed in range(3):
        mic, flat = (_path(r, 25, seed).choose(False) for r in ("mic", "flat"))
        assert mic.top <= 3700 < 5000 <= flat.top, (mic, flat)


def test_without_a_sounding_only_the_baselines_bands():
    place = PL.Path.guess(40.0).choose(False)
    assert place.low >= PL.GUESSED_LOW_HZ and place.top <= PL.GUESSED_TOP_HZ


def _run(a, b, until, seconds, cut_a=0, seed=0, sigma=0.05):
    rng, n, a_on = np.random.default_rng(seed), FS // 10, 0
    a_out = b_out = np.zeros(n)
    for _ in range(int(seconds * 10)):
        a_out, on = a.step(FM_TX_PEAK * b_out + rng.normal(0, sigma, n))
        a_on = a_on + n if on or np.any(a_out) else 0
        heard = a_out if not a_on or a_on > cut_a else np.zeros(n)
        b_out, _ = b.step(FM_TX_PEAK * heard + rng.normal(0, sigma, n))
        if until():
            return True
    return False


def _pair():
    a, b = E.Engine("W1AW", seed=1), E.Engine("K2XYZ", seed=2)
    b.listen()
    a.connect("K2XYZ", 2)
    return a, b


def test_live_engines_sound_then_move_both_ways():
    a, b = _pair()
    there, back = np.random.default_rng(3).bytes(18_000), np.random.default_rng(4).bytes(20_000)
    got_a, got_b, used = bytearray(), bytearray(), set()

    def until():
        got_b.extend(b.session.read())
        got_a.extend(a.session.read())
        used.update((e.call, e.tx[0].place) for e in (a, b) if e.tx is not None and getattr(e.tx[0], "place", None))
        return len(got_b) >= len(there) and len(got_a) >= len(back)

    a.session.write(there)
    b.session.write(back)
    assert _run(a, b, until, 120)
    assert bytes(got_b) == there and bytes(got_a) == back
    assert a.session.policy.path.sounded and b.session.policy.path.sounded
    for call in ("W1AW", "K2XYZ"):  # (a channel flat to 8 kHz: the widest band)
        assert any(c == call and p.top > 5000 for c, p in used), used


def test_a_station_whose_start_is_cut_keys_up_earlier():
    a, b = _pair()
    before = a.ptt_delay
    got = bytearray()

    def until():
        got.extend(b.session.read())
        return len(got) >= 6000

    a.session.write(np.random.default_rng(5).bytes(6000))
    assert _run(a, b, until, 120, cut_a=int(0.3 * FS))
    assert before < a.ptt_delay <= int(E.TX_DELAY_MAX_S * FS) and b.ptt_delay == before
    assert a.session.state == S.CONNECTED


def test_a_short_burst_goes_a_code_slower():
    place = PL.Place(300, 6400, "slow")
    assert PL.short_step(place, "fm-64l-r50", 2) == "fm-64l-r40"
    assert PL.short_step(place, "fm-64l-r50", 40) == "fm-64l-r50" and PL.short_step(place, PL.CODES[0], 1) == PL.CODES[0]
