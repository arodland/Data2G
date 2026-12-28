"""native/core/singlecarrier against data2g/singlecarrier.py: known symbols, the header's read, and the turbo decoder pass
by pass on the same audio and the same decoder's feedback. To tolerances: the port's samples are floats."""

import numpy as np
import pytest

from data2g import codes, constellation, front, hfchannel
from data2g import singlecarrier as sc
from data2g.config import FS, PROFILE

pytestmark = pytest.mark.skipif(PROFILE != "hf", reason="HF only: FM has no universal front")
AT = FS // 2 + front.ofdm_samples()  # where _heard's bursts' first pulse starts


def _heard(name, n_cw, pep_db, fading, seed):
    """A burst's coded bits, its audio with noise, and where its first symbol was sent."""
    spec, rng = sc.MODES[name], np.random.default_rng(seed)
    coded = np.stack([codes.encode(spec, rng.bytes(codes.payload_bytes(spec)), 0, index=i) for i in range(n_cw)])
    y = np.concatenate([np.zeros(FS // 2), sc.modulate_coded(coded, spec) / sc.full_level(spec), np.zeros(FS // 2)])
    y = hfchannel.apply_channel(y, snr_db=None, freq_offset_hz=3.0, ppm=10, fading_preset=fading, seed=seed)
    y = y + rng.normal(scale=np.sqrt(0.25 * FS / 2500 / 10 ** (pep_db / 10)), size=len(y))
    return coded, y, AT + spec.air.samples(sc.SPAN)


def test_known_symbols_and_lengths(native):
    for name, spec in sc.MODES.items():
        for n in (1, 7, sc.MAX_CODEWORDS):
            np.testing.assert_allclose(native.singlecarrier.known_symbols(name, n), sc.known_symbols(spec, n), atol=1e-6)
            assert native.singlecarrier.burst_seconds(name, n) == pytest.approx(sc.burst_seconds(spec, n), rel=1e-12)


@pytest.mark.parametrize("name", sc.MODES)
def test_transmitted_audio(native, name):
    """Sample for sample, to 90 dB under the burst: the clipper's passes run in floats."""
    spec = sc.MODES[name]
    assert native.singlecarrier.full_level(name) == pytest.approx(sc.full_level(spec), rel=1e-12)
    for n in (1, 11):
        coded = np.random.default_rng(n).integers(0, 2, (n, spec.coded_bits)).astype(np.uint8)
        want, got = sc.modulate_coded(coded, spec), native.singlecarrier.modulate_coded(coded, name)
        assert got.shape == want.shape
        assert np.max(np.abs(got - want)) < 3e-5 * np.sqrt(np.mean(want**2))
    with pytest.raises(ValueError):
        native.singlecarrier.modulate_coded(np.zeros((65, spec.coded_bits), np.uint8), name)


@pytest.mark.parametrize("name,n_cw,pep,fading", [("sc24-4-r1/12", 1, 2, "mpp"), ("sc24-16-r3/4", 9, 20, "mpp"),
                                                  ("sc28-64-r5/6", 14, 30, "mpg"), ("sc24-8-r2/3", 3, 40, None)])
def test_read_header(native, name, n_cw, pep, fading):
    _, y, at = _heard(name, n_cw, pep, fading, 11)
    band = sc.MODES[name].air
    want = sc.read_header(y, at, 0.0, band)
    got = native.singlecarrier.read_header(y, at, 0.0, band.front)
    assert want is not None and got[:3] == (want[0].name, *want[1:3]) and got[3] == pytest.approx(want[3], rel=1e-3)
    assert native.singlecarrier.read_header(y[: at + 100], at, 0.0, band.front) is None  # (not in yet)


@pytest.mark.parametrize("name,n_cw,pep,fading", [
    ("sc24-4-r1/12", 2, 3, "mpp"), ("sc24-4-r1/2", 5, 10, "mpp"), ("sc24-8-r2/3", 11, 18, "mpd"), ("sc24-16-r3/4", 9, 24, "mpp"),
    ("sc24-64-r3/4", 40, 30, "mpg"), ("sc28-32-r3/4", 12, 40, None)])
def test_turbo_passes(native, name, n_cw, pep, fading):
    """The first look and three more passes: the same estimates and LLRs, whatever is decoded."""
    spec = sc.MODES[name]
    coded, y, at = _heard(name, n_cw, pep, fading, 5)
    ours, port = sc.Turbo(dict(spec=spec, n_cw=n_cw, cfo=2.0)), native.singlecarrier.Turbo(name, n_cw, 2.0)
    ours.first(y, at), port.first(y, at)
    assert port.looked == ours.looked and port.spread == ours.seen[-1].spread
    assert port.cfo == pytest.approx(ours.cfo, abs=1e-3) and port.n0 == pytest.approx(ours.seen[-1].n0, rel=0.02)
    sent = constellation.modulate(sc.spread(sc.repeat(coded, spec.copies), spec).reshape(-1), constellation.load(spec.constellation))
    rng = np.random.default_rng(1)
    for turn in range(4):
        if turn:
            # a decoder that has some codewords, half knows others and was not run on one
            sure = 1 - 2.0 * coded
            post = sure * rng.uniform(-2, 8, (n_cw, 1)) + rng.normal(size=coded.shape) * 2
            ok = np.arange(n_cw) % 3 == turn % 3
            post[ok] = sc.LLR_SURE * sure[ok]
            post[~ok & (np.arange(n_cw) == 4)] = 0
            ours.again(y, at, post, ok), port.again(y, at, post, ok)
        a, b = ours.soft(), port.soft()
        # as far from what was sent as ours, whatever little the two solvers stop apart
        assert np.mean(np.abs(port.x - sent) ** 2) < 1.02 * np.mean(np.abs(ours.x - sent) ** 2), turn
        assert np.sqrt(np.mean(np.abs(port.x - ours.x) ** 2 / ours.var)) < 0.3, turn
        # At 40 dB the words hardly show the thermal noise: two of N0_STEPS all but tie (evidence 0.07 apart in one of the
        # burst's six parts, single precision's rounding 0.3), and the other pick, macOS arm64's, is 2.1% off
        assert np.median(np.abs(port.var / ours.var - 1)) < (0.05 if pep >= 40 else 0.02), turn
        assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.99, turn
        assert np.mean((a > 0) != (b > 0)) < 0.005, turn


def test_any_pool_size_gives_the_same_bits(native):
    _, y, at = _heard("sc24-16-r3/4", 9, 24, "mpp", 5)
    post = np.random.default_rng(0).normal(size=(9, 3840)) * 5

    def run(n):
        native.set_threads(n)
        t = native.singlecarrier.Turbo("sc24-16-r3/4", 9, 2.0)
        t.first(y, at), t.again(y, at, post, np.zeros(9, bool))
        return t.soft()

    try:
        np.testing.assert_array_equal(run(1), run(4))
    finally:
        native.set_threads(0)


@pytest.mark.parametrize("a,b", [(0, None), (3 * FS, None), (3 * FS, 7 * FS), (3 * FS, 3 * FS + 2400)])
def test_dropouts(native, a, b):
    """A sound card's silence, up to all of a burst: both decoders come through, and lose no more than it covers."""
    coded, y, at = _heard("sc24-16-r3/4", 20, 24, None, 5)
    y[a:b] = 0
    ours, port = sc.Turbo(dict(spec=sc.MODES["sc24-16-r3/4"], n_cw=20, cfo=2.0)), native.singlecarrier.Turbo("sc24-16-r3/4", 20, 2.0)
    for t in ours, port:
        t.first(y, at)
        t.again(y, at, t.soft(), np.zeros(20, bool))
        assert np.isfinite(t.soft()).all()
        if b == 3 * FS + 2400:
            assert np.mean((t.soft() > 0) != (coded == 0)) < 0.05
    assert port.dark_s == pytest.approx(ours.dark_s) and (port.dark_s > 3) == (b is None)
