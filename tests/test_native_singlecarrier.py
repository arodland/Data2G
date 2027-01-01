"""native/core/singlecarrier against data2g/singlecarrier.py: known symbols, the header's read, and the turbo decoder pass
by pass on the same audio and the same decoder's feedback; then receiver::Receiver and arq::ModemRx on such bursts. To
tolerances: the port's samples are floats."""

import dataclasses

import numpy as np
import pytest

from data2g import codes, constellation, front, hfchannel, modem, receiver
from data2g import singlecarrier as sc
from data2g.arq import phy, predictor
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
    return coded, y, AT + spec.air.samples(spec.air.span)


def test_known_symbols_and_lengths(native):
    for name, spec in sc.MODES.items():
        for n in (1, 7, sc.MAX_CODEWORDS):
            np.testing.assert_allclose(native.singlecarrier.known_symbols(name, n), sc.known_symbols(spec, n), atol=1e-6)
            assert native.singlecarrier.burst_seconds(name, n) == pytest.approx(sc.burst_seconds(spec, n), rel=1e-12)


@pytest.mark.parametrize("name", sc.MODES)
def test_transmitted_audio(native, reference, name):
    """Sample for sample, to 90 dB under the burst: the clipper's passes run in floats."""
    spec = sc.MODES[name]
    assert native.singlecarrier.full_level(name) == pytest.approx(sc.full_level(spec), rel=1e-12)
    for n in (1, 11):
        coded = np.random.default_rng(n).integers(0, 2, (n, spec.coded_bits)).astype(np.uint8)
        want, got = reference(sc, "modulate_coded")(coded, spec), native.singlecarrier.modulate_coded(coded, name)
        assert got.shape == want.shape
        assert np.max(np.abs(got - want)) < 3e-5 * np.sqrt(np.mean(want**2))
    with pytest.raises(ValueError):
        native.singlecarrier.modulate_coded(np.zeros((65, spec.coded_bits), np.uint8), name)


@pytest.mark.parametrize("name,n_cw,pep,fading", [("sc24-4-r1/12", 1, 2, "mpp"), ("sc24-16-r3/4", 9, 20, "mpp"),
                                                  ("sc28-64-r5/6", 14, 30, "mpg"), ("sc24-8-r2/3", 3, 40, None),
                                                  ("sc5-4-r1/3", 1, -2, "mpp"), ("sc5-16-r3/4", 6, 14, "mpg"), ("sc24-256-r5/6", 6, 34, "mpp")])
def test_read_header(native, reference, name, n_cw, pep, fading):
    _, y, at = _heard(name, n_cw, pep, fading, 11)
    band = sc.MODES[name].air
    want = reference(sc, "read_header")(y, at, 3.0, band)
    got = native.singlecarrier.read_header(y, at, 3.0, band.front)
    assert want is not None and got[:3] == (want[0].name, *want[1:3]) and got[3] == pytest.approx(want[3], rel=1e-3)
    assert native.singlecarrier.read_header(y[: at + 100], at, 0.0, band.front) is None  # (not in yet)


@pytest.mark.parametrize("name,n_cw,pep,fading", [("sc24-4-r1/2", 1, 10, "mpp"), ("sc24-4-r1/4", 1, 8, "mpp"), ("sc24-8-r2/3", 3, 16, "mpp"),
                                                  ("sc24-64-r5/6", 2, 40, None), ("sc24-32-r3/4", 1, 30, None), ("sc24-4-r1/6", 2, 20, None),
                                                  ("sc5-4-r1/2", 1, 3, "mpp"), ("sc5-16-r2/3", 2, 14, "mpd"), ("sc5-4-r1/3", 1, 10, None)])
@pytest.mark.parametrize("cfo", [2.0, None])
def test_find_words(native, reference, name, n_cw, pep, fading, cfo):
    """A burst without its front, hop by hop. The two slowest modes are not taken without one."""
    spec, band, hop = sc.MODES[name], sc.MODES[name].air, 2000
    _, y, at = _heard(name, n_cw, pep, fading, 11)
    y[: at - band.samples(band.span)] = np.random.default_rng(1).normal(scale=1e-3, size=at - band.samples(band.span))
    want, got = [], []
    # (the last: all at once, where sc24-32-r3/4 x1's last two words are as far apart as the first two)
    for lo, hop in [(lo, hop) for lo in range(0, len(y) - sc.words_end(band) - hop, hop)] + [(0, len(y))]:
        w = reference(sc, "find_words")(y, lo, lo + hop, cfo, band, 60.0)
        g = native.singlecarrier.find_words(y, lo, lo + hop, cfo, band.front, 60.0)
        want += [] if w is None else [(w["spec"].name, w["n_cw"], w["start"], w["end"], w["at"], w["cfo"])]
        got += [] if g is None else [g[:6]]
    assert got == want
    here = {w[:2] for w in want if abs(w[4] - at) < 100}
    if name == "sc24-32-r3/4":
        assert want[-1][:2] == (name, n_cw) and abs(want[-1][4] - at) < 100
    assert here == ({(name, n_cw)} if name in sc.FRONTLESS else set())


@pytest.mark.parametrize("name,n_cw,pep,fading,cut", [("sc24-4-r1/2", 8, 6, "mpp", 0.3), ("sc24-8-r2/3", 12, 16, "mpp", 0.8), ("sc24-16-r3/4", 14, 22, "mpg", 1.0),
                                                      ("sc5-4-r1/2", 5, 2, "mpp", 0.3), ("sc5-16-r3/4", 6, 18, "mpg", 1.2)])
def test_find_words_by_the_second_copy(native, reference, name, n_cw, pep, fading, cut):
    """The opening not heard, nor the audio before it: the same start, before the audio's."""
    band, hop = sc.MODES[name].air, 2000
    _, y, at = _heard(name, n_cw, pep, fading, 12)
    y, at = y[at + int(cut * FS):], -int(cut * FS)
    got = []
    for find in (reference(sc, "find_words"), lambda *a: native.singlecarrier.find_words(*a[:4], band.front, a[5])):
        w = next(w for lo in range(0, len(y) - hop, hop) if (w := find(y, lo, lo + hop, 2.0, band, 60.0)) is not None)
        got.append((w["spec"].name, w["n_cw"], w["start"], w["end"], w["at"], w["cfo"]) if isinstance(w, dict) else tuple(w[:6]))
    assert got[0] == got[1] and got[0][:2] == (name, n_cw) and abs(got[0][4] - at) < 100


@pytest.mark.parametrize("name,n_cw,pep,fading,carriers", [
    ("sc24-4-r1/12", 2, 3, "mpp", ()), ("sc24-4-r1/2", 5, 10, "mpp", ()), ("sc24-8-r2/3", 11, 18, "mpd", ()),
    ("sc24-16-r3/4", 9, 24, "mpp", ()), ("sc24-64-r3/4", 40, 30, "mpg", ()), ("sc28-32-r3/4", 12, 40, None, ()),
    ("sc5-4-r1/3", 3, -2, "mpp", ()), ("sc5-8-r2/3", 6, 9, "mpd", ()), ("sc5-64-r3/4", 5, 24, "mpg", ()),
    ("sc24-256-r3/4", 9, 34, "mpp", ()), ("sc5-256-r5/6", 5, 30, "mpg", ()),
    ("sc24-16-r3/4", 9, 24, "mpp", (1043.3, 1810.7)), ("sc5-16-r3/4", 7, 24, "mpp", (1433.1,))])
def test_turbo_passes(native, reference, name, n_cw, pep, fading, carriers):
    """The first look and three more passes: the same estimates and LLRs, whatever is decoded."""
    spec = sc.MODES[name]
    coded, y, at = _heard(name, n_cw, pep, fading, 5)
    for f in carriers:  # 20 dB under full scale (without_lines)
        y = y + 0.1 * np.sin(2 * np.pi * f * np.arange(len(y)) / FS)
    ours, port = reference(sc, "Turbo")(dict(spec=spec, n_cw=n_cw, cfo=2.0)), native.singlecarrier.Turbo(name, n_cw, 2.0)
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
def test_dropouts(native, reference, a, b):
    """A sound card's silence, up to all of a burst: both decoders come through, and lose no more than it covers."""
    coded, y, at = _heard("sc24-16-r3/4", 20, 24, None, 5)
    y[a:b] = 0
    ours, port = reference(sc, "Turbo")(dict(spec=sc.MODES["sc24-16-r3/4"], n_cw=20, cfo=2.0)), native.singlecarrier.Turbo("sc24-16-r3/4", 20, 2.0)
    for t in ours, port:
        t.first(y, at)
        t.again(y, at, t.soft(), np.zeros(20, bool))
        assert np.isfinite(t.soft()).all()
        if b == 3 * FS + 2400:
            assert np.mean((t.soft() > 0) != (coded == 0)) < 0.05
    assert port.dark_s == pytest.approx(ours.dark_s) and (port.dark_s > 3) == (b is None)


def _events(rx, y, feed):
    return [(kind, ev, at + feed) for at in range(0, len(y), feed) for kind, ev in rx.feed(y[at : at + feed])]


@pytest.mark.parametrize("feed", [800, 1777])
def test_receiver(native, reference, feed):
    """Bursts of both bands, one that stops halfway, noise: the same events at the same feeds, a let-go one's a feed later
    (the look that finds it dark runs after the feed's search), and the same LLRs."""
    parts = [_heard("sc24-16-r3/4", 9, 24, "mpp", 3)[1], _heard("sc28-32-r3/4", 6, 30, "mpg", 4)[1],
             _heard("sc24-4-r1/2", 12, 15, None, 5)[1][: 3 * FS],
             np.random.default_rng(0).normal(scale=0.05, size=6 * FS), _heard("sc24-8-r2/3", 5, 25, "mpd", 6)[1]]
    y = np.concatenate(parts)
    accept = dataclasses.replace(modem.Accept.of(), single_s=16.0)
    want = _events(reference(receiver, "Receiver")(accept), y, feed)
    got = _events(native.receiver.Receiver(accept), y, feed)
    assert [k for k, _, _ in want] == ["header", "burst"] * 4
    assert [e["rx"] is None for k, e, _ in want if k == "burst"] == [False, False, True, False]
    assert len(got) == len(want)
    for (kind, a, t), (k, b, u) in zip(want, got):
        lost = kind == "burst" and a["rx"] is None
        assert k == kind and 0 <= u - t <= (receiver.Receiver.HOP + feed if lost else 0)
        h, g = (a, b) if kind == "header" else (a["header"], b["header"])
        assert g["spec"] == h["spec"].name and g["score"] == pytest.approx(h["score"], rel=1e-3)
        assert all(g[f] == h[f] for f in ("family", "n_cw", "band", "at", "start", "head", "end")) and g["cfo"] == h["cfo"]
        if kind == "burst" and not lost:
            np.testing.assert_array_equal(b["rx"]["audio"], a["rx"]["audio"])
            assert all(b["rx"][f] == a["rx"][f] for f in ("at", "preamble_start", "n_cw"))
            assert np.corrcoef(b["rx"]["turbo"].soft().ravel(), sc.turbo(a["rx"]).soft().ravel())[0, 1] > 0.99


def test_modem_rx(native, reference):
    """A burst that no pass reads, and a resend that reads with what was kept of the first."""
    spec, rng = sc.MODES["sc24-16-r3/4"], np.random.default_rng(5)
    payloads = [rng.bytes(codes.payload_bytes(spec)) for _ in range(12)]
    masks = [(7, 0, seq) for seq in range(12)]
    stores, passes, read = ({}, {}), 0, []
    for rv, seed in ((0, 1), (1, 11)):
        coded = np.stack([codes.encode(spec, payloads[i], rv, phy.mask_value(masks[i]), i) for i in range(12)])
        y = np.concatenate([np.zeros(FS // 2), sc.modulate_coded(coded, spec) / sc.full_level(spec), np.zeros(FS // 2)])
        y = hfchannel.apply_channel(y, snr_db=None, freq_offset_hz=3.0, fading_preset="mpp", seed=seed)
        y += np.random.default_rng(seed).normal(scale=np.sqrt(0.25 * FS / 2500 / 10 ** 1.1), size=len(y))
        r = native.receiver.receive_any(y, FS, None, False, True)
        ours = dict(r, spec=spec)
        ours["turbo"] = reference(sc, "Turbo")(ours)
        ours["turbo"].first(y, r["at"])
        a = reference(phy, "ModemRx")(ours, stores[0])
        b = native.phy.ModemRx(r, stores[1])
        got = [[rx.decode(i, m, rv, m) == p for i, (m, p) in enumerate(zip(masks, payloads))] for rx in (a, b)]
        read.append(np.sum(got, 1))
        passes += b.dd_refines
    assert passes and np.array_equal(read, [[0, 0], [12, 12]]), read


@pytest.mark.parametrize("name,n_cw,pep,fading", [("sc24-4-r1/3", 6, 6, None), ("sc24-16-r2/3", 20, 22, "mpg"), ("sc24-8-r1/2", 30, 14, "mpp")])
def test_measure(native, reference, name, n_cw, pep, fading):
    """phy.measure's reading of the first look."""
    _, y, at = _heard(name, n_cw, pep, fading, 7)
    ours, port = reference(sc, "Turbo")(r := dict(spec=sc.MODES[name], n_cw=n_cw, cfo=2.0, audio=y, at=at, score=1.0, preamble_start=0)), native.singlecarrier.Turbo(name, n_cw, 2.0)
    port.first(y, at)
    want = reference(phy, "measure")(dict(r, family="single", turbo=ours))
    got = native.phy.measure(dict(r, family="single", turbo=port))
    assert {k: got[k] for k in ("spread_est", "delay_est_ms", "headroom", "frames")} == pytest.approx(
        {k: want[k] for k in ("spread_est", "delay_est_ms", "headroom", "frames")}, abs=1e-9)
    assert got["snr_est"] == pytest.approx(want["snr_est"], abs=0.05)
    for c in predictor.CONSTS:
        assert got[f"mi_{c}"] == pytest.approx(want[f"mi_{c}"], abs=3e-3)
