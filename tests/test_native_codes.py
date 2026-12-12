"""native codes' codec (encode, spread, combine, decode) against
data2g/codes.py, on every submode, CPM mode and CPM control codeword.

Integer work (encode, interleave, CRCs, scrambling) is bitwise, and so is
combine (float64 adds in np.add.at's order). Decodes go through each side's
decoder: with --native both use the C++ ones and everything is exact; without
it Python uses numpy's, which round sum-product a little differently
(tests/test_native_ldpc.py), so ok flags and payloads are compared where
the decode converged.
"""

from pathlib import Path

import numpy as np
import pytest

from data2g import codes, config, cpm

SPECS = [*config.SUBMODES.values(), *cpm.SPECS.values(), *cpm.CTL.values()]
IDS = [s.name for s in SPECS]
CODEC = ("crc_bits", "payload_bytes", "rv_cycle", "buffer_len", "rv_positions", "info_bits", "encode", "encode_info",
         "flip", "spread", "despread", "combine", "decode_buffer", "payloads", "decode_many", "decode_llrs",
         "decode_raw", "descramble", "check", "crc_ok", "interleaver", "ir_extent", "decode_posterior",
         "systematic_positions", "zero_tail", "pin", "pin_buffer", "polar_order", "decode_raw_pinned",
         "decode_buffer_pinned", "decode_buffer_raw", "plain", "info_llrs", "info_llrs_buffer", "pad_prior", "add_prior",
         "add_prior_buffer")


@pytest.fixture
def py(monkeypatch, reference):
    """data2g.codes with its own codec functions, even under --native."""
    for attr in CODEC:
        monkeypatch.setattr(codes, attr, reference(codes, attr))
    return codes


def _payloads(spec, rng, n):
    return [rng.bytes(codes.payload_bytes(spec)) for _ in range(n)]


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_tables_and_encode(native, py, spec):
    n = native.codes
    rng = np.random.default_rng(spec.coded_bits + spec.k)
    for attr in ("crc_bits", "payload_bytes", "rv_cycle", "buffer_len"):
        assert getattr(n, attr)(spec.name) == getattr(py, attr)(spec), attr
    np.testing.assert_array_equal(n.interleaver(spec.name), py.interleaver(spec))
    for rv in range(5):
        np.testing.assert_array_equal(n.rv_positions(spec.name, rv), py.rv_positions(spec, rv))
    for (p,), rv, mask, index in zip([_payloads(spec, rng, 1) for _ in range(4)], (0, 1, 2, 3), (0, 1, 0xDEADBEEF, 7),
                                     (0, 5, codes.PLAIN, 63)):
        np.testing.assert_array_equal(n.info_bits(spec.name, p, mask, index), py.info_bits(spec, p, mask, index))
        np.testing.assert_array_equal(n.encode(spec.name, p, rv, mask, index), py.encode(spec, p, rv, mask, index))
        np.testing.assert_array_equal(n.flip(spec.name, index, rv), py.flip(spec, index, rv))
    bits = rng.integers(0, 2, (3, spec.k), dtype=np.uint8)
    for rv in (0, 1, 4):
        np.testing.assert_array_equal(n.encode_info(spec.name, bits, rv), py.encode_info(spec, bits, rv))
    with pytest.raises(ValueError):
        n.encode(spec.name, b"x" * (codes.payload_bytes(spec) + 1))


def test_spread(native, py):
    rng = np.random.default_rng(0)
    for dtype in (np.uint8, np.float64):
        for n_cw, N, m in ((1, 12, 2), (3, 24, 4), (5, 18, 6)):
            x = rng.integers(0, 2, (2, n_cw, N)).astype(dtype)
            s = native.codes.spread(x.reshape(2, -1), n_cw, m)
            np.testing.assert_array_equal(s, py.spread(x, m).reshape(2, -1))
            assert s.dtype == dtype
            np.testing.assert_array_equal(native.codes.despread(s, n_cw, m), py.despread(s, n_cw, m).reshape(2, -1))
            for group in (1, 2, 3):  # windowed interleaving (config.SPREAD_WINDOW): groups of codewords
                s = native.codes.spread(x.reshape(2, -1), n_cw, m, group)
                np.testing.assert_array_equal(s, py.spread(x, m, group).reshape(2, -1))
                np.testing.assert_array_equal(native.codes.despread(s, n_cw, m, group),
                                              py.despread(s, n_cw, m, group).reshape(2, -1))
    for n_cw, N, m, nc, group in ((4, 36, 2, 6, 0), (9, 24, 4, 6, 0), (8, 72, 2, 6, 4), (5, 18, 6, 3, 0),
                                  (8, 240, 2, 48, 0), (16, 120, 2, 48, 0), (40, 96, 2, 48, 0)):  # several groups
        x = rng.integers(0, 2, (2, n_cw, N)).astype(np.float64)  # spread's cell rotation (#474)
        s = native.codes.spread(x.reshape(2, -1), n_cw, m, group, nc)
        np.testing.assert_array_equal(s, py.spread(x, m, group, nc).reshape(2, -1))
        np.testing.assert_array_equal(native.codes.despread(s, n_cw, m, group, nc),
                                      py.despread(s, n_cw, m, group, nc).reshape(2, -1))


def _noisy(spec, coded, rng, sigmas):
    """BPSK-on-AWGN LLRs per row at noise sigmas[row], mapping order; GF(M):
    each symbol's one-hot vector on AWGN, its log-likelihoods (soft_len a row)."""
    s = np.asarray(sigmas)[:, None]
    if spec.code == "gf":
        p = spec.bits_per_cu
        sym = coded.reshape(len(coded), -1, p) @ (1 << np.arange(p)[::-1])
        coded = (np.arange(1 << p) == sym[..., None]).reshape(len(coded), -1)
        y = (2.0 * coded - 1) + s * rng.normal(size=coded.shape)
        return 2 * y / s**2
    y = (1 - 2.0 * coded) + s * rng.normal(size=coded.shape)
    return 2 * y / s**2


def _plain(py, spec, soft, index, rv):
    """Rows of soft values sent at burst positions index[row] (or one), RV rv -> unscrambled (codes.plain)."""
    return np.stack([py.plain(spec, s, int(i), rv) for s, i in zip(soft, np.broadcast_to(index, len(soft)))])


def _same(got, want):
    assert [ok for _, ok in got] == [ok for _, ok in want]
    assert [p for p, ok in got if ok] == [p for p, ok in want if ok]


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_decode(native, py, spec):
    n = native.codes
    rng = np.random.default_rng(spec.k)
    pls = _payloads(spec, rng, 6)
    masks = np.array([0, 1, 2, 0xFFFFFFFF, 12345, 0])
    index = np.array([0, 1, 2, 3, codes.PLAIN, 9])
    coded = np.stack([py.encode(spec, p, 0, int(m), int(i)) for p, m, i in zip(pls, masks, index)])
    sigmas = np.linspace(0.5, 1.4, 6)
    soft = _noisy(spec, coded, rng, sigmas)

    _same(n.decode_many(spec.name, soft, masks, index), py.decode_many(spec, soft, masks, index))
    _same(n.decode_many(spec.name, soft), py.decode_many(spec, soft))
    bits, ok = n.decode_llrs(spec.name, soft, 40, masks, index)
    pbits, pok = py.decode_llrs(spec, soft, 40, crc_mask=masks, index=index)  # the same cap as native's
    np.testing.assert_array_equal(ok, pok)
    np.testing.assert_array_equal(bits[ok], pbits[pok])
    np.testing.assert_array_equal(n.crc_ok(spec.name, pbits, masks, index), py.crc_ok(spec, pbits, masks, index))
    _same(n.payloads(spec.name, pbits, pok.astype(np.uint8), masks, index), py.payloads(spec, pbits, pok, masks, index))
    np.testing.assert_array_equal(n.descramble(spec.name, pbits, 5), py.descramble(spec, pbits, 5))

    cands, usable = n.decode_raw(spec.name, soft, index)
    pc, pu = py.decode_raw(spec, soft, index)
    assert cands.shape == pc.shape
    np.testing.assert_array_equal(usable, pu)
    for b, m in enumerate(masks):
        want = py.check(spec, pc[b], pu[b], int(m))
        assert n.check(spec.name, pc[b], pu[b], int(m)) == want
        if want is not None:
            assert n.check(spec.name, cands[b], usable[b], int(m)) == want

    # HARQ: a weak RV 0 plus an RV 1 resend, scrambled per slot and flipped back
    re = np.stack([py.encode(spec, p, 1, int(m), int(i)) for p, m, i in zip(pls, masks, index)])
    soft1 = _noisy(spec, re, rng, sigmas)
    p0, p1 = _plain(py, spec, soft, index, 0), _plain(py, spec, soft1, index, 1)
    for b, i in enumerate(index):
        np.testing.assert_array_equal(n.plain(spec.name, soft[b], int(i), 1), py.plain(spec, soft[b], int(i), 1))
    buf = n.combine(spec.name, None, p0, 0)
    pbuf = py.combine(spec, None, p0, 0)
    np.testing.assert_array_equal(buf, pbuf)
    same = n.combine(spec.name, buf, p1, [1] * 6)
    assert same is buf  # in place, as np.add.at
    np.testing.assert_array_equal(buf, py.combine(spec, pbuf, p1, [1] * 6))
    for top in (0, 1, 3):
        _same(n.decode_buffer(spec.name, buf, top, masks, codes.PLAIN),
              py.decode_buffer(spec, pbuf, top, masks, index=codes.PLAIN))


LDPC = [s for s in SPECS if s.code in ("ldpc", "gf")]


@pytest.mark.parametrize("spec", LDPC, ids=[s.name for s in LDPC])
def test_decode_posterior(native, py, spec):
    """DD's decode (arq/phy.py): a slot alone, and a combined buffer. GF(M)
    (CPM's coherent DD): per symbol log-probabilities, max 0, compared by
    their decisions (native floors them at log 1e-20, numpy doesn't)."""
    n = native.codes
    rng = np.random.default_rng(spec.k + 5)
    for top in range(5):
        assert n.ir_extent(spec.name, top) == py.ir_extent(spec, top)
    pls = _payloads(spec, rng, 2)
    soft = _noisy(spec, np.stack([py.encode(spec, p, 0, 0, i) for i, p in enumerate(pls)]), rng, [0.6, 1.4])
    soft1 = _noisy(spec, np.stack([py.encode(spec, p, 1, 0, i) for i, p in enumerate(pls)]), rng, [0.6, 1.4])
    gf = spec.code == "gf"

    def same(got, want):
        assert got[1] == want[1]
        assert got[2].shape == want[2].shape == (codes.soft_len(spec),)
        if want[1]:
            np.testing.assert_array_equal(got[0], want[0])
            if gf:
                q = 1 << spec.bits_per_cu
                g, w = got[2].reshape(-1, q), want[2].reshape(-1, q)
                np.testing.assert_array_equal(g.argmax(1), w.argmax(1))
                np.testing.assert_allclose(g.max(1), 0.0, atol=1e-6)
            else:
                np.testing.assert_array_equal(np.sign(got[2]), np.sign(want[2]))

    for b in range(2):
        same(n.decode_posterior(spec.name, soft[b]), py.decode_posterior(spec, soft[b]))
        buf = py.combine(spec, None, py.plain(spec, soft[b], b, 0), 0)
        buf = py.combine(spec, buf, py.plain(spec, soft1[b], b, 1), 1)
        same(n.decode_posterior(spec.name, buf=buf, max_rv=1, rv=1), py.decode_posterior(spec, buf=buf, max_rv=1, rv=1))


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_pin(native, py, spec):
    """Source-aware decoding's inputs (codes.pin): bitwise but for float32."""
    n = native.codes
    rng = np.random.default_rng(spec.k + 9)
    np.testing.assert_array_equal(n.systematic_positions(spec.name), py.systematic_positions(spec))
    for cut in (0, 16, 32):
        np.testing.assert_array_equal(n.zero_tail(spec.name, cut), py.zero_tail(spec, cut))
    soft = rng.normal(size=spec.coded_bits) * 3
    known = rng.integers(-1, 2, spec.k)
    for index in (0, 3):
        np.testing.assert_array_equal(n.pin(spec.name, soft, known, index), py.pin(spec, soft, known, index))
    buf = rng.normal(size=(2, py.buffer_len(spec))) * 3
    np.testing.assert_array_equal(n.pin_buffer(spec.name, buf, known), py.pin_buffer(spec, buf, known))


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_pad_prior(native, py, spec):
    """The padding estimate (codes.pad_prior) and its inputs and use: the
    LLR gathers bitwise, the prior to rounding (exp, atanh, a sum), on noisy
    controls of every length and on all-zero, random and saturated LLRs."""
    n = native.codes
    rng = np.random.default_rng(spec.k + 10)
    pb = py.payload_bytes(spec)
    rows = [np.zeros(spec.k), rng.normal(size=spec.k) * 5, np.full(spec.k, 30.0), np.full(spec.k, -30.0)]
    for content in sorted({1, 2, pb // 3, pb // 2, pb - 1, pb}):
        pay = rng.bytes(content) + bytes(pb - content)
        for index, sigma in ((0, 0.6), (3, 1.0)):
            soft = _noisy(spec, py.encode(spec, pay, 0, 0x99, index)[None], rng, [sigma])[0]
            llr = py.info_llrs(spec, soft, index)
            np.testing.assert_array_equal(n.info_llrs(spec.name, soft, index), llr)
            rows.append(llr)
        buf = py.combine(spec, None, _plain(py, spec, soft[None], index, 0), 0)
        np.testing.assert_array_equal(n.info_llrs_buffer(spec.name, buf[0]), py.info_llrs_buffer(spec, buf[0]))
        rows.append(py.info_llrs_buffer(spec, buf[0]))
    for llr in rows:
        want = py.pad_prior(spec, llr)
        got = n.pad_prior(spec.name, llr)
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)
        assert (want[: 8 * pb] >= 0).all() and (want[:8] == 0).all()
    soft = rng.normal(size=py.soft_len(spec)) * 3
    np.testing.assert_allclose(n.add_prior(spec.name, soft, want, 3), py.add_prior(spec, soft, want, 3), rtol=1e-6)
    buf = rng.normal(size=(2, py.buffer_len(spec))) * 3
    np.testing.assert_allclose(n.add_prior_buffer(spec.name, buf, want), py.add_prior_buffer(spec, buf, want))


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_decode_pinned(native, py, spec):
    """decode_raw_pinned / decode_buffer_pinned: LDPC pins, polar freezes
    (polar_order's payload reversal included); compared where they decode."""
    n = native.codes
    if spec.code == "polar":
        np.testing.assert_array_equal(n.polar_order(spec.name), py.polar_order(spec))
    rng = np.random.default_rng(spec.k + 11)
    pb = py.payload_bytes(spec)
    pay = rng.bytes(pb // 2) + bytes(pb - pb // 2)
    known = py.zero_tail(spec, pb // 2)
    soft = _noisy(spec, py.encode(spec, pay, 0, 0x99, 2)[None], rng, [0.5])
    got, want = n.decode_raw_pinned(spec.name, soft, known, 2), py.decode_raw_pinned(spec, soft, known, 2)
    assert py.check(spec, got[0][0], got[1][0], 0x99) == py.check(spec, want[0][0], want[1][0], 0x99) == pay
    buf = py.combine(spec, None, _plain(py, spec, soft, 2, 0), 0)
    assert n.decode_buffer_pinned(spec.name, buf, 0, known, 0x99) == py.decode_buffer_pinned(spec, buf, 0, known, 0x99)


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_decode_buffer_raw(native, py, spec):
    """decode_buffer_raw: a codeword sent twice (RV 0 in slot 2, RV 1 in
    slot 3) combined and decoded mask open, plain and pinned; compared
    where they decode."""
    n = native.codes
    rng = np.random.default_rng(spec.k + 13)
    pb = py.payload_bytes(spec)
    pay = rng.bytes(pb // 2) + bytes(pb - pb // 2)
    known = py.zero_tail(spec, pb // 2)
    s0 = _noisy(spec, py.encode(spec, pay, 0, 0x99, 2)[None], rng, [0.5])
    s1 = _noisy(spec, py.encode(spec, pay, 1, 0x99, 3)[None], rng, [0.5])
    buf = py.combine(spec, None, _plain(py, spec, s0, 2, 0), 0)
    buf = py.combine(spec, buf, _plain(py, spec, s1, 3, 1), 1)
    for k in (None, known):
        got, want = n.decode_buffer_raw(spec.name, buf, 1, k), py.decode_buffer_raw(spec, buf, 1, k)
        assert got[0].shape == want[0].shape and got[1].shape == want[1].shape
        assert py.check(spec, got[0][0], got[1][0], 0x99) == py.check(spec, want[0][0], want[1][0], 0x99) == pay


def test_gf_check_precision(native, py):
    """#242: a fsk16r25-r1/3 data slot (hilat, -2 dB) that decodes only when the
    GF(M) check update's transforms are double; float32 cancellation turned
    small probabilities negative and the decoder missed the codeword."""
    spec = cpm.SPECS["fsk16r25-r1/3"]
    d = np.load(Path(__file__).parent / "data" / "gf242_fsk16r25_r13.npz")
    soft = d["soft"].astype(np.float64)
    for bits, ok, _ in (native.codes.decode_posterior(spec.name, soft), py.decode_posterior(spec, soft)):
        assert ok
        np.testing.assert_array_equal(bits, d["bits"])
