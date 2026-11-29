"""native/core/front against data2g/front.py (#375): the floor header (every
12-bit value's CRC and tones, ML reads of noisy and random metrics), the
detector's stages (lam, refine) and scan over fronts at fractional starts and
CFOs in noise, and the primed floor score. None of it reads DATA2G_FRONT."""

import numpy as np
import pytest

from data2g import cpm, front, hfchannel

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


def _same_read(a, b):
    h, m = b
    assert a[0] == (None if h is None else (h.mode, h.n_data, h.dup, h.version, h.reserved))
    assert a[1] == pytest.approx(m, rel=1e-9, abs=1e-9)


def test_read_floor_header(native):
    g = F.FLOOR_GRID
    rng = np.random.default_rng(3)
    for i in range(6):
        h = F.FloorHeader(i % 9, (5 * i) % 16, bool(i & 1))
        t = F.floor_header_tones(h)
        E = rng.exponential(1.0, (F.FLOOR_HDR_SYMS, g.m))
        E[np.arange(F.FLOOR_HDR_SYMS), t] += rng.exponential(1.5 + i, F.FLOOR_HDR_SYMS)  # weak to clean
        M = cpm.tone_metric(g, E, "lock")
        _same_read(native.front.read_floor_header(M), F.read_floor_header(M))
    for _ in range(3):  # noise: the ML word mostly fails its CRC
        M = rng.normal(size=(F.FLOOR_HDR_SYMS, g.m))
        _same_read(native.front.read_floor_header(M), F.read_floor_header(M))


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
