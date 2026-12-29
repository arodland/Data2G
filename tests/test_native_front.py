"""native/core/front against data2g/front.py (#375): the floor header (every
12-bit value's CRC and tones, reads of one and both copies), the
detector's stages (lam, refine) and scan over fronts at fractional starts and
CFOs in noise, and the primed floor score."""

import numpy as np
import pytest

from data2g import codes, cpm, front, hfchannel, modem
from data2g import config

pytestmark = pytest.mark.skipif(config.PROFILE != "hf", reason="FM omits the universal front (data2g.front)")

F = front


def _hdr(v):
    return F.FloorHeader.from_bits(((v >> np.arange(F.HDR_K - 1, -1, -1)) & 1).astype(np.uint8))


def test_header_tables(native):
    for v in range(1 << F.HDR_K):
        h = _hdr(v)
        b = h.bits()
        assert native.front.crc8(v) == int(F.crc8(b) @ (1 << np.arange(7, -1, -1)))
        np.testing.assert_array_equal(native.front.floor_header_tones(h.mode, h.n_data, h.dup, h.version, h.reserved),
                                      F.floor_header_tones(h))
    for name, n, d, ch in (("fsk16r25-r1/2", 5, True, None), ("fsk32r62-r2/3", 0, False, None),
                           ("fsk16r25-r1/3", 0, False, 6), ("fsk8w50-r1/2", 0, False, 3)):
        h = F.floor_header_for(cpm.SPECS[name], n, d, ch)
        assert native.front.floor_header_for(name, n, d, ch) == (h.mode, h.n_data, h.dup, h.version, h.reserved)
    assert native.front.ofdm_samples() == F.ofdm_samples()
    assert native.front.floor_head_samples() == F.floor_head_samples()
    assert [native.front.band_front(b) for b in ("w", "n10", "n4", "w48")] == [F.band_front(b) for b in
                                                                             ("w", "n10", "n4", "w48")]


def test_read_floor_head(native):
    g, mid = F.FLOOR_GRID, 2000 + F.FLOOR_MID_AT
    for i, snr in enumerate((-18.0, -15.0, -12.0, -6.0, 5.0)):  # noise wins to clean
        for h in (F.FloorHeader(i, 2 * i, True), F.FloorHeader(14, i, False)):  # (a Hand call; formats 2 on: not known)
            y = np.zeros(mid + F.floor_head_samples() + 500)
            for s, sym in ((2000, F.floor_head_symbols(h)), (mid, F.floor_copy_symbols(h))):
                y[s:s + F.floor_head_samples()] = F.tones_audio(g, sym, 1.0)
            y = hfchannel.awgn(y, snr, seed=i, s_power=0.5)
            for s1, s2 in ((2000, None), (None, mid), (2000, mid), (2040, None)):
                got, score, lead = native.front.read_floor_head(y, s1, s2, 1.5)
                want, sc, m = F.read_floor_head(y, s1, s2, 1.5)
                assert got == (None if want is None else (want.mode, want.n_data, want.dup, want.version, want.reserved))
                assert (score, lead) == pytest.approx((sc, m), rel=1e-9, abs=1e-9)


def test_narrow_header(native):
    """The 200 Hz head (#508): every header's tones, and reads on noise to clean."""
    for v in range(0, 1 << F.HDR_K, 7):
        h = _hdr(v)
        np.testing.assert_array_equal(native.front.narrow_header_tones(h.mode, h.n_data, h.dup, h.version, h.reserved),
                                      F.narrow_header_tones(h))
    for i, snr in enumerate((-18.0, -15.0, -12.0, 0.0)):
        x = np.concatenate([np.zeros(2000), F.narrow_head_audio(_hdr(611 * i), 1.0), np.zeros(500)])
        y = hfchannel.awgn(x, snr, seed=i, s_power=0.5)
        for s in (2000, 2040, 100):
            got, score, margin = native.front.read_narrow_head(y, s, 11.0)
            h, sc, m = F.read_narrow_head(y, s, 11.0)
            assert got == (h.mode, h.n_data, h.dup, h.version, h.reserved)
            assert (score, margin) == pytest.approx((sc, m), rel=1e-9, abs=1e-9)


def test_hold_s(native):
    for v in range(1 << F.HDR_K):
        h = _hdr(v)
        for narrow in (False, True):
            assert native.front.hold_s(h.mode, h.n_data, h.dup, h.version, h.reserved, narrow) == F.hold_s(h, narrow)


def test_unknown_head(native, reference):
    from data2g import receiver

    Py = reference(receiver, "Receiver")
    held = 0
    for seed, (snr, h) in enumerate(((0.0, F.FloorHeader(9, 11, True)), (-13.0, F.FloorHeader(12, 3, False)),
                                     (-14.0, F.FloorHeader(2, 1, False, version=1)), (-5.0, F.FloorHeader(9, 1, True, version=3)),
                                     (-5.0, F.FloorHeader(1, 2, False)))):
        x = np.concatenate([np.zeros(9001), F.tones_audio(F.FLOOR_GRID, F.floor_head_symbols(h), 1.0), np.zeros(24000)])
        y = hfchannel.apply_channel(x, snr_db=snr, freq_offset_hz=-20.0, seed=seed)
        for k in F.scan(y):
            _same_narrow(native.front.unknown_head(y, _hit(k)), F.unknown_head(y, k))
        a = native.receiver.Receiver(modem.Accept.of(), list(cpm.GRIDS))
        b = Py(modem.Accept.of(), tuple(cpm.GRIDS))
        for i in range(0, len(y), 333):
            a.feed(y[i:i + 333])
            b.feed(y[i:i + 333])
            ua, ub = a.take_unknown(), b.take_unknown()
            assert [(u["narrow"], u["left"]) for u in ua] == [(u["narrow"], u["left"]) for u in ub]
            assert [F.FloorHeader(*u["header"]) for u in ua] == [u["header"] for u in ub]
            assert a.channel_busy == b.channel_busy
            held += b.channel_busy
    assert held


def test_c32r62_mid_block_lock_matches(native, reference):
    """#598: a c32r62 burst whose front faded, streamed through both receivers and offline: the same locks."""
    from data2g import receiver

    Py, spec, locks = reference(receiver, "Receiver"), cpm.SPECS["fsk32r62-r1/3"], 0
    ctl = cpm.CTL[spec.grid]
    for seed, (snr, dup) in enumerate(((0.0, False), (-6.0, True), (-9.0, False), (-20.0, False))):
        rng = np.random.default_rng(seed)
        coded = [codes.encode(ctl, rng.bytes(codes.payload_bytes(ctl)))] * (1 + dup)
        x = cpm.modulate(spec, coded + [codes.encode(spec, rng.bytes(codes.payload_bytes(spec)))], dup)
        x[:front.ofdm_samples()] = 0.0
        y = hfchannel.apply_channel(np.concatenate([np.zeros(9001), x, np.zeros(9000)]), snr_db=snr, freq_offset_hz=-31.0,
                                    seed=seed)
        a = native.receiver.Receiver(modem.Accept.of(), list(cpm.GRIDS))
        b = Py(modem.Accept.of(), tuple(cpm.GRIDS))
        heads = [[h for i in range(0, len(y), 333) for k, h in r.feed(y[i:i + 333]) if k == "header"] for r in (a, b)]
        assert len(heads[0]) == len(heads[1])
        for p, q in zip(*heads):
            assert (p["spec"], p["dup"], p["n_data"], p["start"], p["head"], p["end"]) \
                == (q["spec"].name, q["dup"], q["n_data"], q["start"], q["head"], q["end"])
            assert p["cfo"] == pytest.approx(q["cfo"], rel=1e-9)
            locks += q["spec"] == spec
        p, q = native.receiver.receive_any(y, 16000), reference(receiver, "receive_any")(y, 16000)
        assert (p is None) == (q is None) and (q is None or p["preamble_start"] == q["preamble_start"])
    assert locks >= 2


def _same_narrow(a, b):
    if b is None:
        assert a is None
        return
    h = b["header"]
    assert a["header"] == (h.mode, h.n_data, h.dup, h.version, h.reserved) and a["head"] == b["head"]
    assert (a["cfo"], a["score"]) == pytest.approx((b["cfo"], b["score"]), rel=1e-9)


def test_narrow_head(native, reference):
    from data2g import receiver

    Py = reference(receiver, "Receiver")
    read = 0
    for seed, snr in ((1, 0.0), (2, -14.0), (3, -15.0), (4, -16.0)):
        h = _hdr(2500 + seed)
        x = np.concatenate([np.zeros(9001), F.narrow_head_audio(h, 1.0), np.zeros(9000)])
        y = hfchannel.apply_channel(x, snr_db=snr, freq_offset_hz=33.0, seed=seed)
        py = F.scan(y, narrow=True)
        _same_hits(native.front.scan(y, narrow=True), py)
        for k in py:
            _same_narrow(native.front.narrow_head(y, _hit(k)), F.narrow_head(y, k))
        a = native.receiver.Receiver(modem.Accept.of(), list(cpm.GRIDS))
        b = Py(modem.Accept.of(), tuple(cpm.GRIDS))
        for i in range(0, len(y), 333):  # (off the tracks' T / 4 grid too)
            a.feed(y[i:i + 333])
            b.feed(y[i:i + 333])
        _same_narrow(a.narrow_head, b.narrow_head)
        read += b.narrow_head is not None and b.narrow_head["header"] == h
    assert read >= 2


def _air(seed):
    """A noisy stretch holding an OFDM front, a floor head and a dup copy's mid front, each at its own CFO and a
    start off the symbol grid; their starts."""
    h = F.FloorHeader(1, 3, True)
    y = np.zeros(6 * cpm.FS)
    parts = [(3001, F.tones_audio(F.OFDM_GRID, F.FAMILY[2], 1.0), 0.0),
             (9137, F.tones_audio(F.FLOOR_GRID, F.floor_head_symbols(h), 1.0), 11.3),
             (9137 + F.FLOOR_MID_AT, F.tones_audio(F.FLOOR_GRID, F.floor_copy_symbols(h), 1.0), 11.3)]
    for s, a, f in parts:
        y[s:s + len(a)] += hfchannel.freq_shift(a, f) if f else a
    y[3001:3001 + F.ofdm_samples()] = hfchannel.freq_shift(y[3001:3001 + F.ofdm_samples()], -37.0)
    return hfchannel.awgn(y, -6.0, seed=seed), [s for s, _, _ in parts]


def _same_hits(nat, py):
    assert [(h["kind"], h["index"], h["start"]) for h in nat] == [(h.kind, h.index, h.start) for h in py]
    for a, b in zip(nat, py):
        assert (a["cfo"], a["score"], a["lam"]) == pytest.approx((b.cfo, b.score, b.lam), rel=1e-9, abs=1e-9)


def test_scan(native):
    for seed in (1, 2):
        y, starts = _air(seed)
        py = F.scan(y)
        assert all(any(abs(h.start - s) < 40 for h in py) for s in starts)  # each front found
        _same_hits(native.front.scan(y), py)
        _same_hits(native.front.scan(y, 5000, 20000), F.scan(y, 5000, 20000))
    noise = hfchannel.awgn(np.zeros(3 * cpm.FS), 0.0, seed=9)
    _same_hits(native.front.scan(noise), F.scan(noise))


def test_stages(native):
    y, (s_ofdm, s_floor, _) = _air(4)
    for g, pat, s, f in ((F.OFDM_GRID, np.asarray(F.FAMILY[2], np.uint8), s_ofdm + 13, -30.0),
                         (F.FLOOR_GRID, np.asarray(F.FLOOR, np.uint8), s_floor - 21, 8.0)):
        assert native.front.lam(g.name, pat, y, s, f) == pytest.approx(F.lam(g, pat, y, s, f), rel=1e-9)
        assert native.front.refine(g.name, pat, y, s, f) == pytest.approx(F.refine(g, pat, y, s, f), rel=1e-12)


def test_prime_score(native):
    y, (_, s_floor, _) = _air(5)
    for lo, hi, cfo in ((s_floor - 400, s_floor + 400, 9.0), (100, 1500, 0.0)):
        sc, hit = F.prime_score(y, lo, hi, cfo)
        nsc, nhit = native.front.prime_score(y, lo, hi, cfo)
        if hit is None:
            assert nhit is None and nsc == -np.inf
            continue
        assert nsc == pytest.approx(sc, rel=1e-9)
        assert (nhit["start"], nhit["cfo"], nhit["lam"]) == pytest.approx((hit.start, hit.cfo, hit.lam), rel=1e-9)


# --- layouts, TX, locks and receive_any, native as Python (N2) -----------------------------------------------

def _coded(spec, n_data, dup, rng):
    ctl = cpm.CTL[spec.grid]
    c = [rng.integers(0, 2, ctl.coded_bits).astype(np.uint8)]
    return c * (1 + dup) + [rng.integers(0, 2, spec.coded_bits).astype(np.uint8) for _ in range(n_data)]


def test_front_layouts_and_lengths(native, reference):
    from data2g import config

    layout = reference(cpm, "layout")
    for g in cpm.GRIDS:
        for n_sym in sorted({cpm.stream_symbols(g, n, d) for n in range(cpm.MAX_DATA + 1) for d in (False, True)}):
            a, b = native.cpm.layout(g, n_sym), layout(g, n_sym)
            assert (a["n"], a["front"]) == (b.n, b.front)
            for k in ("sync_rows", "sync_tones", "data_rows"):
                np.testing.assert_array_equal(a[k], getattr(b, k))
            assert [list(r) for r in a["hdr_rows"]] == [list(r) for r in b.hdr_rows]
    for s in cpm.SPECS.values():
        for n_cw, dup in ((1, False), (2, True), (4, False)):
            assert native.cpm.burst_seconds(s.name, n_cw, dup) == reference(cpm, "burst_seconds")(s, n_cw, dup)
    for name in ("ack-1f", "n10-ack-4f", "w48-qpsk-r1/2"):
        assert native.timing.burst_seconds(name, 2) == pytest.approx(
            reference(modem, "burst_seconds")(config.SUBMODES[name], 2), abs=1e-12)


def test_front_tx_audio(native, reference):
    from data2g import config

    rng = np.random.default_rng(21)
    for s in cpm.SPECS.values():
        for n_data, dup in ((0, False), (1, True), (2, False)):
            coded = _coded(s, n_data, dup, rng)
            np.testing.assert_allclose(native.cpm.tx_audio(s.name, coded, dup),
                                       reference(cpm, "modulate")(s, coded, dup), rtol=0, atol=1e-9)
    for grid, name in cpm.CONNECT_HEADER.items():
        s = cpm.SPECS[name]
        coded = _coded(s, 0, False, rng)
        np.testing.assert_allclose(native.cpm.tx_audio(name, coded, False, connect_hash=5),
                                   reference(cpm, "modulate")(s, coded, False, connect_hash=5), rtol=0, atol=1e-9)
    for name in ("ack-1f", "n4-ack-2f", "w48-qpsk-r1/2"):
        spec = config.SUBMODES[name]
        pl = [rng.bytes(_payload(spec))]
        np.testing.assert_allclose(native.modem.modulate(pl, name, [], "", None),
                                   reference(modem, "modulate")(pl, spec), rtol=0, atol=1e-9)


def _payload(spec):
    from data2g import codes

    return codes.payload_bytes(spec)


def _floor_air(name, n_data, dup, seed, snr=-2.0, cfo=-13.0, cut_head=False):
    s = cpm.SPECS[name]
    x = cpm.modulate(s, _coded(s, n_data, dup, np.random.default_rng(seed)), dup)
    if cut_head:
        x[:F.floor_head_samples()] = 0.0
    y = np.concatenate([np.zeros(3000), x, np.zeros(cpm.FS // 2)])
    return hfchannel.apply_channel(y, snr_db=snr, freq_offset_hz=cfo, seed=seed)


def _hit(h):
    return dict(kind=h.kind, index=h.index, start=h.start, cfo=h.cfo, score=h.score, lam=h.lam)


def _same_lock(a, b):
    if b is None:
        assert a is None
        return
    assert a is not None
    for k in ("n_data", "dup", "start", "end", "header_end", "copies", "head"):
        assert a.get(k) == b.get(k), k
    assert a["spec"] == b["spec"].name and a.get("connect_hash") == b.get("connect_hash")
    assert (a["cfo"], a["score"], a["header_score"]) == pytest.approx((b["cfo"], b["score"], b["header_score"]), rel=1e-9)


def test_front_locks(native):
    cases = [("fsk16r25-r1/2", 1, True, 1, False), ("fsk8w50-r1/3", 0, False, 2, False),
             ("fsk8r50-r1/2", 2, True, 3, True), ("fsk32r62-r1/2", 1, False, 4, False),
             ("fsk32r62-r2/3", 0, True, 5, False)]
    seen = set()
    for name, n_data, dup, seed, cut in cases:
        y = _floor_air(name, n_data, dup, seed, cut_head=cut)
        for h in F.scan(y):
            seen.add(h.kind if h.light is None else "light")
            if h.light is not None:
                for c in (1, 2):
                    _same_lock(native.front.light_lock(y, _hit(h), c), F.light_lock(y, h, c))
            elif h.kind in ("floor", "mid"):
                _same_lock(native.front.floor_lock(y, _hit(h)), F.floor_lock(y, h))
        grids = [cpm.SPECS[name].grid]
        for lo, hi, cfo in ((2600, 3400, -12.0), (8000, 9000, 0.0)):
            _same_lock(native.front.prime_lock(y, lo, hi, cfo), F.prime_lock(y, lo, hi, cfo))
            _same_lock(native.front.prime_any(y, lo, hi, cfo, grids), F.prime_any(y, lo, hi, cfo, grids))
        assert native.front.prime_need(grids) == F.prime_need(grids)
    assert {"floor", "mid", "light"} <= seen


def test_front_receive_any(native, reference):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    sys.path.insert(0, str(Path(__file__).parent))
    import outcome_data as O
    from test_native_receiver import same

    from data2g import config, receiver
    from data2g.arq import phy as PHY
    from data2g.waveform import sync

    py_any = reference(receiver, "receive_any")
    FS = cpm.FS
    for name, n, seed in (("qpsk-r1/3", 2, 1), ("n10-ack-4f", 1, 2), ("w48-qpsk-r1/2", 2, 3), ("fsk16r25-r1/2", 2, 4),
                          ("fsk32r62-r1/2", 2, 5), ("fsk8w50-r1/2", 1, 6)):
        rng = np.random.default_rng(seed)
        x = PHY.tx_audio(O.burst(name, n, rng))
        y = hfchannel.awgn(np.concatenate([np.zeros(FS // 2), x, np.zeros(FS // 2)]), 6, seed=seed,
                           s_power=hfchannel.active_power(x))
        want = py_any(y, lead=FS)
        got = native.receiver.receive_any(y, FS, None)
        assert want is not None and got is not None, name
        if want.get("family") == "cpm":
            got = dict(got, spec=cpm.SPECS[got["spec"]])
        else:
            s, f, m, alts = got["acq"]
            got = dict(got, spec=config.SUBMODES[got["spec"]],
                       acq=sync.Acquisition(preamble_start=s, freq_offset=f, metric=m, alternatives=alts))
        same(got, want)
    noise = np.random.default_rng(9).normal(size=4 * FS)
    assert native.receiver.receive_any(noise, 0, None) is None and py_any(noise) is None


@pytest.mark.parametrize("dup, connect_hash", [(False, None), (True, None), (False, 5)])
def test_the_heads_known_rows_match(native, reference, dup, connect_hash):
    """#597: refine and the control's metric with the head (and a dup burst's second copy) as known tones."""
    spec, g = cpm.SPECS["fsk16r25-r1/2"], cpm.GRIDS["c16r25"]
    ctl, rng = cpm.CTL[g.name], np.random.default_rng(31)
    coded = [codes.encode(ctl, rng.bytes(codes.payload_bytes(ctl)))] * (1 + dup)
    x = cpm.modulate(spec, coded, dup, connect_hash=connect_hash)
    y = np.concatenate([np.zeros(900), x, np.zeros(900)])
    y = y + rng.normal(0, 3.0, len(y))
    s0 = 900 + front.floor_head_samples() + 7
    s1, f1 = reference(cpm, "refine")(g, y, s0, 0.7, spec, 0, dup, connect_hash=connect_hash)
    a = native.cpm.refine(g.name, y, s0, 0.7, spec.name, 0, dup, connect_hash)
    assert a[0] == s1 and a[1] == pytest.approx(f1, rel=1e-12, abs=1e-12)
    bins = reference(cpm, "bins")
    n = cpm.layout(g.name, cpm.stream_symbols(g.name, 0, dup)).n
    r = dict(spec=spec, band=g.name, n_cw=1 + dup, n_ctl_slots=1 + dup, dup=dup, Z=bins(g, y, s1, n, f1),
             Z_head=bins(g, y, s1 - 40 * g.T, 40, f1), connect_hash=connect_hash)
    for slot in range(1 + dup):
        want = reference(cpm, "dd_metric")(r, {}, slot)
        got = native.cpm.dd_metric(spec.name, dup, 1 + dup, r["Z"], {}, slot, connect_hash, r["Z_head"])
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)
