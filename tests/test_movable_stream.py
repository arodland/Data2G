"""Movable-band bursts through receiver.Receiver and arq.phy.MovableRx (issue #677, step 2). FM profile only."""

import numpy as np
import pytest

from data2g import codes, config, fmchannel, modem

pytestmark = [pytest.mark.skipif(config.PROFILE != "fm", reason="movable bursts exist under DATA2G_PROFILE=fm only"),
              pytest.mark.python_only("no native port yet (#677)")]
if config.PROFILE == "fm":
    from data2g import movable as mv, receiver
    from data2g.arq import phy
    from data2g.config import FS

    ACCEPT = modem.Accept.of([n for n, s in config.SUBMODES.items() if s.sync_band in ("w", "f55")])
    TAKES = modem.Accept(ACCEPT.max_cw, movable_s=12.0)
MASK = (7, 0, 3)  # key, direction, sequence number


def _sent(lay, n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.bytes(codes.payload_bytes(lay.spec)) for _ in range(n)]


def _noise(n, seed=0, rms=1e-2):
    return rms * np.random.default_rng(seed).standard_normal(n)


def _feed(rx, y, step=FS // 10):
    out = []
    for i in range(0, len(y), step):
        out += [(k, ev, i + step) for k, ev in rx.feed(y[i : i + step])]
    return out


def _stream(*parts, seed=0):
    x = np.concatenate([np.zeros(2 * FS), *(np.concatenate([p, np.zeros(FS // 2)]) for p in parts), np.zeros(FS)])
    return x + _noise(len(x), seed)


@pytest.mark.parametrize("symbol", ["fast", "slow"])
@pytest.mark.parametrize("step", [160, 1600, 7001])
def test_found_and_read_whatever_the_chunks(symbol, step):
    lay = mv.Layout(300, 5650, symbol, "f108-64l-r67")
    sent = _sent(lay, 40)
    y = _stream(mv.modulate(sent, lay))
    ev = _feed(receiver.Receiver(TAKES), y, step)
    assert [k for k, *_ in ev if k != "partial"] == ["header", "burst"]
    head, r = ev[0][1], ev[-1][1]["rx"]
    assert head["layout"] == lay and head["n_cw"] == 40 and abs(head["start"] - 2 * FS - config.LEADIN_SAMPLES) < 8
    assert codes.decode_many(lay.spec, r["llr"]) == [(p, True) for p in sent]


@pytest.mark.parametrize("symbol", ["fast", "slow"])
def test_groups_are_read_while_the_burst_arrives(symbol):
    lay = mv.Layout(300, 5650, symbol, "f108-64l-r67")
    sent = _sent(lay, 40)
    y = _stream(mv.modulate(sent, lay))
    y = fmchannel.FmChannel("static", "flat", 25.0, seed=2, duration_s=12.0, drive_dev_hz=2000.0, ppm=80.0).apply(y)
    ev = _feed(receiver.Receiver(TAKES), y, 800)
    early = [(e, at) for k, e, at in ev if k == "partial"]
    counts = [e["rx"]["ready"] for e, _ in early]
    assert counts == mv.groups(lay, 40)[:-1] and len(counts) >= 2
    rx = phy.burst_rx(early[0][0]["rx"], {})
    assert isinstance(rx, phy.MovableRx)
    done = []
    for (e, at), n in zip(early, counts):
        assert at < e["header"]["end"] - FS // 2  # well before its end
        done += rx.advance(e["rx"])
        assert done == list(range(n))
    done += rx.advance(ev[-1][1]["rx"])
    assert done == list(range(40)) and all(rx.raw(s) for s in done)


def test_a_codeword_sent_again_on_another_band_combines():
    """Neither copy reads alone; the second goes in the other symbol on a narrower band, at the next redundancy version."""
    first, again = mv.Layout(300, 5650, "slow", "f108-64l-r67"), mv.Layout(450, 2750, "fast", "f108-64l-r67")
    sent, store, rng, key = _sent(first, 4), {}, np.random.default_rng(3), lambda i: ("k", i)
    mask = phy.mask_value(MASK)
    got = []
    for rv, (lay, noise) in enumerate(((first, 0.30), (again, 0.44))):
        x = np.concatenate([np.zeros(FS // 3), _masked(sent, lay, rv, mask), np.zeros(FS // 4)])
        at = FS // 3 + config.LEADIN_SAMPLES + mv.opening_samples()
        y = x + noise * rng.standard_normal(len(x))
        where = dict(family="movable", layout=lay, spec=lay.spec, n_cw=4, at=at, end=at + mv.data_samples(lay, 4), start=0)
        alone = phy.burst_rx(mv.soft(y, where), {})
        assert [alone.decode(i, MASK, rv, key(i)) for i in range(4)] == [None] * 4
        rx = phy.burst_rx(mv.soft(y, where), store)
        got = [rx.decode(i, MASK, rv, key(i)) for i in range(4)]
    assert got == sent


def _masked(sent, lay, rv, mask):
    """movable.modulate with the slots' CRC mask."""
    plain = codes.encode
    codes.encode = lambda spec, p, r=0, index=0: plain(spec, p, r, mask, index)
    try:
        return mv.modulate(sent, lay, rvs=[rv] * len(sent))
    finally:
        codes.encode = plain


def test_ordinary_bursts_before_and_after():
    w, f55, lay = config.SUBMODES["qpsk-r1/2"], config.SUBMODES["f55-64l-r67"], mv.Layout(450, 3700, "slow", "f108-64l-r67")
    a, b, c = [[np.random.default_rng(i).bytes(codes.payload_bytes(s)) for _ in range(3)] for i, s in enumerate((w, f55, w))]
    sent = _sent(lay, 9)
    y = _stream(modem.modulate(a, w), mv.modulate(sent, lay), modem.modulate(b, f55), modem.modulate(c, w))
    bursts = [e for k, e, _ in _feed(receiver.Receiver(TAKES), y) if k == "burst"]
    assert [e["header"]["spec"].name for e in bursts] == [w.name, lay.code, f55.name, w.name]
    assert codes.decode_many(lay.spec, bursts[1]["rx"]["llr"]) == [(p, True) for p in sent]
    assert all(modem.decode_received(bursts[i]["rx"]).payloads == p for i, p in ((0, a), (2, b), (3, c)))


def test_taken_only_if_asked_for_and_short_enough():
    lay = mv.Layout(450, 2750, "fast", "f108-qpsk-r41")
    y = _stream(mv.modulate(_sent(lay, 6), lay))
    for accept in (ACCEPT, modem.Accept(ACCEPT.max_cw, movable_s=1.0)):
        assert not [e for k, e, _ in _feed(receiver.Receiver(accept), y) if k == "burst" and e["header"].get("family") == "movable"]


def test_a_later_versions_code_is_left_alone(monkeypatch):
    lay = mv.Layout(300, 5650, "slow", "f108-64l-r67")
    v = (len(mv.CODES) + 1) << 6 | mv.BANDS.index((300, 5650))
    monkeypatch.setattr(mv, "second_word", lambda _: v << 6 | modem.crc6(v))
    y = _stream(mv.modulate(_sent(lay, 3), lay))
    got = mv.find(y[2 * FS - 800 : 3 * FS])
    assert got["layout"] is None
    assert not [e for k, e, _ in _feed(receiver.Receiver(TAKES), y) if k == "burst" and e["header"].get("family") == "movable"]


def test_a_burst_that_stops_is_let_go(monkeypatch):
    """A lock whose header is not sure (a false one's score) and whose pilots are not there is given up long before the end it claims."""
    lay = mv.Layout(450, 2750, "fast", "f108-qpsk-r21")
    x = mv.modulate(_sent(lay, 12), lay)
    cut = config.LEADIN_SAMPLES + mv.opening_samples()
    y = np.concatenate([np.zeros(2 * FS), x[:cut], np.zeros(len(x) - cut + FS)])
    y += _noise(len(y))
    monkeypatch.setattr(receiver.Receiver, "SUSPECT_SCORE", 2.0)  # (a clean header made suspect)
    rx = receiver.Receiver(TAKES)
    lost = [at for k, e, at in _feed(rx, y) if k == "burst" and e["rx"] is None]
    assert lost and lost[0] < 2 * FS + cut + 4.5 * FS < 2 * FS + len(x)


def test_measured_as_the_shifter_reads_it():
    lay = mv.Layout(300, 3150, "slow", "f108-64l-r67")
    y = _stream(mv.modulate(_sent(lay, 9), lay))
    r = [e["rx"] for k, e, _ in _feed(receiver.Receiver(TAKES), y) if k == "burst"][0]
    m, want = phy.measure(r), 10 * np.log10(1 / (1e-4 * 2500 / (FS / 2)))
    assert abs(m["snr_est"] - want) < 1.5 and set(m) >= {"spread_est", "delay_est_ms", "headroom", "frames", "n0_spread_db"}
