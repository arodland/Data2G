"""data2g.arq.phy: masked CRCs and resend combining on the real modem."""

import numpy as np
import pytest

from data2g import codes, hfchannel, modem
from data2g.arq import phy as PHY
from data2g.arq.link import Slot, TxBurst
from data2g.config import SC_BANDS, SUBMODES
from conftest import cpm_rx

SPEC = SUBMODES["w48-qpsk-r1/2"]


def burst(payloads, rv=0, key=7):
    # without the universal front: as a CAP_NOFRONT session sends it, read by modem.receive's own search, so
    # an SNR here is the burst's (the front's energy in the reference cost w48 ~2 dB on a 1-codeword burst)
    return TxBurst(SPEC.name, [Slot((key, 0, i), rv, p) for i, p in enumerate(payloads)], 0, front=False)


def hear(b, snr=None, seed=0):
    x = np.concatenate([np.zeros(2400), PHY.tx_audio(b), np.zeros(2400)])
    return modem.receive(hfchannel.apply_channel(x, snr_db=snr, seed=seed) if snr is not None else x)


def test_mask_selects_the_slot_identity():
    rng = np.random.default_rng(0)
    pl = [bytes(rng.integers(0, 256, codes.payload_bytes(SPEC), dtype=np.uint8)) for _ in range(2)]
    rx = PHY.ModemRx(hear(burst(pl)), {})
    assert rx.decode(0, (7, 0, 0), 0, None) == pl[0]
    assert rx.decode(1, (7, 0, 0), 0, None) is None  # another seq
    assert rx.decode(1, (8, 0, 1), 0, None) is None  # another session
    assert rx.decode(1, (7, 1, 1), 0, None) is None  # the other direction
    assert rx.decode(1, (7, 0, 1), 0, None) == pl[1]


def test_session_traffic_reads_without_its_key():
    """Part 97: what's on air is plain once decoded. The scrambler seed is
    the burst position alone, so a listener without the session key reads
    every payload; only the masked CRC needs the key."""
    rng = np.random.default_rng(2)
    pl = [bytes(rng.integers(0, 256, codes.payload_bytes(SPEC), dtype=np.uint8)) for _ in range(3)]
    soft = PHY.soft_bits(hear(burst(pl, key=0xBEEF)))
    for i, p in enumerate(pl):
        payload, ok = codes.decode_many(SPEC, soft[i:i + 1], 0, index=i)[0]
        assert payload == p and not ok


def test_a_slot_decodes_once_for_every_mask(monkeypatch):
    """The scrambler is unkeyed, so asking a slot under several masks (the
    engine tries the session's, KISS's and mask 0 on every burst) costs
    one decode and a CRC check each."""
    rng = np.random.default_rng(3)
    pl = [bytes(rng.integers(0, 256, codes.payload_bytes(SPEC), dtype=np.uint8)) for _ in range(2)]
    r = hear(burst(pl))
    calls = []
    raw = codes.decode_raw
    monkeypatch.setattr(codes, "decode_raw", lambda *a, **k: calls.append(1) or raw(*a, **k))
    monkeypatch.setattr(PHY, "DD", False)
    rx = PHY.ModemRx(r, {})
    assert [rx.decode(0, m, 0, None) for m in [(8, 0, 0), (0, 0, 0), (7, 1, 0), (7, 0, 0)]] == [None] * 3 + [pl[0]]
    assert len(calls) == 1


def test_resend_in_another_slot_combines():
    """A seq first sent in slot 2 and resent at RV 1 in slot 0 (other
    scrambling: codes.flip aligns them) decodes from the pair."""
    rng = np.random.default_rng(1)
    pl = [bytes(rng.integers(0, 256, codes.payload_bytes(SPEC), dtype=np.uint8)) for _ in range(3)]
    store = {}
    first = PHY.ModemRx(hear(burst(pl), snr=0.5, seed=3), store)
    for seed in range(4, 20):  # a draw where slot 2 fails alone
        store.clear()
        if first.decode(2, (7, 0, 2), 0, ("p", 2)) is None:
            break
        first = PHY.ModemRx(hear(burst(pl), snr=0.5, seed=seed), store)
    assert ("p", 2) in store
    resend = TxBurst(SPEC.name, [Slot((7, 0, 2), 1, pl[2])], 0)
    r = hear(resend, snr=0.5, seed=21)
    assert PHY.ModemRx(r, {}).decode(0, (7, 0, 2), 1, ("p", 2)) is None  # the resend alone fails
    assert PHY.ModemRx(r, store).decode(0, (7, 0, 2), 1, ("p", 2)) == pl[2]


def test_failed_slot_combines_with_its_resend():
    """At an SNR where one transmission fails, the stored soft bits plus the
    RV 1 resend decode."""
    rng = np.random.default_rng(1)
    pl = [bytes(rng.integers(0, 256, codes.payload_bytes(SPEC), dtype=np.uint8)) for _ in range(4)]
    store = {}
    first = PHY.ModemRx(hear(burst(pl), snr=0.5, seed=3), store)
    got = [first.decode(i, (7, 0, i), 0, ("p", i)) for i in range(4)]
    assert got.count(None) >= 3 and len(store) == got.count(None)
    again = PHY.ModemRx(hear(burst(pl, rv=1), snr=0.5, seed=4), store)
    assert [again.decode(i, (7, 0, i), 1, ("p", i)) for i in range(4) if got[i] is None] == [
        p for p, g in zip(pl, got) if g is None]


def test_duplicated_control_pair_combines():
    """ARQ_DUP: control codeword 0 at RV 0 in slot 0 and RV 1 in slot 1. At
    an SNR where slot 0 alone mostly fails, the receiver's pair decode
    (link.Station._ctl_pair) mostly succeeds."""
    from data2g.arq import link as L
    from data2g.arq.policy import GearShifter

    rng = np.random.default_rng(5)
    alone = paired = 0
    st = L.Station(1, GearShifter(), key=7)
    # 16 seeds: the pair rate is ~0.69 (66 of 96), so 6 of 8 was a coin
    # flip on which noise draws the code saw
    for seed in range(16):
        pl = [bytes(rng.integers(0, 256, codes.payload_bytes(SPEC), dtype=np.uint8)) for _ in range(3)]
        b = TxBurst(SPEC.name, [Slot(L.ctl_mask(0, 0, 7), 0, pl[0]), Slot(L.ctl_mask(0, 0, 7), 1, pl[0]),
                                Slot(L.data_mask(0, 0, 7), 0, pl[1])], 0)
        rx = PHY.ModemRx(hear(b, snr=-1.5, seed=seed), {})
        alone += rx.decode(0, L.ctl_mask(0, 0, 7), 0, None) == pl[0]
        paired += st._ctl_pair(rx, 0, 0) == pl[0]
    assert alone <= 4 and paired >= 8, (alone, paired)


def test_control_padding_is_pinned_when_a_control_fails():
    """A control is a few bytes, zeroed to its payload (frames.Control.pack).
    At -1 dB, where the plain decode fails, the receiver decodes the slot
    again with the padding pinned (phy.PIN_CUTS) and gets it; raw() offers
    the same candidate (a broadcast control's group is read from it)."""
    from data2g.arq import frames as F
    from data2g.arq.burst import ctl_mask, data_mask

    ctl = F.Control(F.Core(burst_seq=3, acted_on=2, cum=17, k=1, recommend=5), {F.T_REPLY: b"\x05"}).pack(
        codes.payload_bytes(SPEC))[0]
    data = bytes(np.random.default_rng(5).integers(0, 256, codes.payload_bytes(SPEC), dtype=np.uint8))
    b = TxBurst(SPEC.name, [Slot(ctl_mask(0, 0, 7), 0, ctl), Slot(data_mask(0, 1, 7), 0, data)], 0)
    for seed in range(3):
        r = hear(b, snr=-1.0, seed=seed)
        cands, usable = codes.decode_raw(SPEC, PHY.soft_bits(r)[:1], index=[0])
        assert codes.check(SPEC, cands[0], usable[0], PHY.mask_value(ctl_mask(0, 0, 7))) is None  # plain fails
        rx = PHY.ModemRx(r, {})
        assert ctl in rx.raw(0)
        assert rx.decode(0, ctl_mask(0, 0, 7), 0, None) == ctl
        assert rx.decode(0, ctl_mask(0, 0, 8), 0, None) is None  # another session's key still fails


@pytest.mark.hf_only("seed-picked draws at an HF-calibrated SNR on HF channels; FM picks its own on fmchannel")
def test_long_control_is_pinned_where_its_padding_starts():
    """A control carrying an inline codeword (T_INLINE) ends past the fixed
    cuts: at 0 dB a 44 B one fails plain and with PIN_CUTS, and decodes
    leaning toward the padding its soft bits show (codes.pad_prior)."""
    from data2g.arq.burst import ctl_mask, data_mask

    rng = np.random.default_rng(5)
    pb = codes.payload_bytes(SPEC)
    ctl = bytes(rng.integers(1, 256, 44, dtype=np.uint8)) + bytes(pb - 44)
    data = bytes(rng.integers(0, 256, pb, dtype=np.uint8))
    b = TxBurst(SPEC.name, [Slot(ctl_mask(0, 0, 7), 0, ctl), Slot(data_mask(0, 1, 7), 0, data)], 0)
    # seeds where pinning at the exact length decodes: under protocol 15's timing seed 1 is a
    # burst even that can't rescue (seeds 0-11 at -0.5/0/+0.5 dB: adaptive 33 of 36, exact 32);
    # 4 for 3 since #474's cell rotation (29 of seeds 0-39 qualify)
    for seed in (0, 2, 4):
        r = hear(b, snr=0.0, seed=seed)
        prior = codes.pad_prior(SPEC, codes.info_llrs(SPEC, PHY.soft_bits(r)[0], 0))
        assert (prior[: 8 * 42] < 1).all() and (prior[8 * 50 : 8 * pb] > 10).all()
        soft, m = PHY.soft_bits(r)[:1], PHY.mask_value(ctl_mask(0, 0, 7))
        for cut in (None, *PHY.PIN_CUTS):  # plain and each fixed cut fail
            c, u = (codes.decode_raw(SPEC, soft, index=[0]) if cut is None else
                    codes.decode_raw_pinned(SPEC, soft, codes.zero_tail(SPEC, cut), 0))
            assert codes.check(SPEC, c[0], u[0], m) is None
        assert PHY.ModemRx(r, {}).decode(0, ctl_mask(0, 0, 7), 0, None) == ctl


def test_data_slots_are_not_pinned(monkeypatch):
    """Only a control mask (burst.ctl_mask) earns the retry: a failed data
    slot costs no extra decode."""
    from data2g.arq.burst import data_mask

    pl = [bytes(codes.payload_bytes(SPEC))] * 2  # all padding: pinning would rescue it
    r = hear(TxBurst(SPEC.name, [Slot(data_mask(0, i, 7), 0, p) for i, p in enumerate(pl)], 0), snr=-1.0, seed=0)
    calls = []
    pin = codes.pin
    monkeypatch.setattr(codes, "pin", lambda *a, **k: calls.append(1) or pin(*a, **k))
    monkeypatch.setattr(PHY, "DD", False)
    assert PHY.ModemRx(r, {}).decode(1, data_mask(0, 1, 7), 0, None) is None
    assert calls == []


def test_duplicated_control_pair_is_pinned_once_combined():
    """ARQ_DUP: at -4 dB a padded control fails alone even pinned, and the
    pair combined fails plain; combined and pinned (codes.pin_buffer), it
    decodes."""
    from data2g.arq import frames as F
    from data2g.arq import link as L
    from data2g.arq.policy import GearShifter

    ctl = F.Control(F.Core(burst_seq=3, acted_on=2, cum=17, k=1, recommend=5), {F.T_REPLY: b"\x05"}).pack(
        codes.payload_bytes(SPEC))[0]
    data = bytes(np.random.default_rng(5).integers(0, 256, codes.payload_bytes(SPEC), dtype=np.uint8))
    b = TxBurst(SPEC.name, [Slot(L.ctl_mask(0, 0, 7), 0, ctl), Slot(L.ctl_mask(0, 0, 7), 1, ctl),
                            Slot(L.data_mask(0, 0, 7), 0, data)], 0)
    st = L.Station(1, GearShifter(), key=7)
    m = PHY.mask_value(L.ctl_mask(0, 0, 7))
    for seed in range(3):
        r = hear(b, snr=-4.5, seed=seed)  # at -4.0 seed 2 decodes alone (protocol 15)
        soft = PHY.soft_bits(r)
        buf = codes.combine(SPEC, codes.combine(SPEC, None, codes.flip(SPEC, 0, 0) * soft[0], 0),
                            codes.flip(SPEC, 1, 1) * soft[1], 1)
        assert not codes.decode_buffer(SPEC, buf, 1, m, index=codes.PLAIN)[0][1]  # the pair, plain, fails
        rx = PHY.ModemRx(r, {})
        assert rx.decode(0, L.ctl_mask(0, 0, 7), 0, None) is None  # alone, pinned, fails
        assert st._ctl_pair(rx, 0, 0) == ctl


@pytest.mark.hf_only("seed-picked draws at an HF-calibrated SNR on HF channels; FM picks its own on fmchannel")
def test_a_repeated_control_combines_but_never_reads_as_the_burst_before():
    """decode_repeat (docs/arq.md §3a): a codeword that fails in two bursts
    decodes from their sum. A different burst, summed with a strong earlier
    one, decodes to the earlier one's payload under a plain keyed decode;
    decode_repeat scores it on this burst alone and drops it."""
    rng = np.random.default_rng(5)
    pa, pb = (bytes(rng.integers(0, 256, codes.payload_bytes(SPEC), dtype=np.uint8)) for _ in range(2))
    key = ("rep", 1, 0)
    store = {}
    first, again = (PHY.ModemRx(hear(burst([pa]), -1, seed), store) for seed in (1, 51))
    assert first.decode(0, (7, 0, 0), 0, None) is None and again.decode(0, (7, 0, 0), 0, None) is None
    assert first.decode_repeat(0, (7, 0, 0), key) is None
    assert again.decode_repeat(0, (7, 0, 0), key) == pa

    kept = {}
    assert PHY.ModemRx(hear(burst([pa])), kept).decode(0, (9, 0, 0), 0, key) is None  # kept: clean, under another mask
    other = hear(burst([pb]), -1, 0)
    assert PHY.ModemRx(other, dict(kept)).decode(0, (7, 0, 0), 0, key) == pa  # the hazard
    assert PHY.ModemRx(other, dict(kept)).decode_repeat(0, (7, 0, 0), key) is None


def test_a_listener_connects_on_two_weak_tries_of_one_connect():
    """A CONNECT's robust tries are one compact codeword (same nonce). Two
    at -15.75 dB, neither decoding alone or primed, connect a listener once
    the second is combined with the first (Session._repeated_frame)."""
    import random

    from data2g.arq import burst as B
    from data2g.arq import frames as F
    from data2g.arq import session as S
    from data2g.arq.policy import GearShifter
    from data2g.config import FS

    mode = "fsk16r25-r1/2"  # the robust tries' mode: unified 20-byte CONNECT
    body = F.Connect(S.VERSION, "W1AW", "K2XYZ", 0x1234, 2, 10, F.DEFAULT_CAPS, 0).pack()
    x = PHY.tx_audio(B.TxBurst(mode, [B.Slot(B.COMPACT_CONNECT, 0, body + bytes(GearShifter().ctl_payload_bytes(mode) - len(body)))], 0))
    heard = []
    for seed in (10, 24):  # weak on both the HF and FM profiles
        y = hfchannel.awgn(np.concatenate([np.zeros(FS // 2), x, np.zeros(FS // 2)]), -15.75, seed=seed,
                           s_power=hfchannel.active_power(x))
        heard.append(cpm_rx(y, "c16r25"))
    assert all(PHY.ModemRx(r, {}).decode(0, B.COMPACT_CONNECT, 0, None) is None for r in heard)
    for r in heard:  # neither try alone, primed as a listener reads it
        b = S.Session("K2XYZ", GearShifter(), rng=random.Random(2))
        b.listen()
        b.on_rx(PHY.ModemRx(r, {}), 0.0)
        assert b.state == S.LISTEN
    b = S.Session("K2XYZ", GearShifter(), rng=random.Random(2))
    b.listen()
    store = {}
    b.on_rx(PHY.ModemRx(heard[0], store), 0.0)
    assert b.state == S.LISTEN
    b.on_rx(PHY.ModemRx(heard[1], store), 10.0)
    assert b.state == S.CONNECTED and b.peer == "W1AW"


def test_data_mer_catches_tx_distortion_and_leaves_clean_links_unchanged():
    """Issue #290: repeating low-PAPR pilots absorb mild TX clipping into h
    while higher-PAPR data symbols take it as noise. data_mer leaves a clean
    burst's snr_est/mi_* unchanged, and lowers both on a clipped burst whether
    decoded (exact symbols) or undecoded (EM)."""
    from data2g.arq import predictor as P

    spec = SUBMODES["w48-256l-r5/8"]
    rng = np.random.default_rng(7)
    pl = [bytes(rng.integers(0, 256, codes.payload_bytes(spec), dtype=np.uint8)) for _ in range(8)]
    # (without the universal front: the clip level is the OFDM burst's RMS, data2g.front)
    b = TxBurst(spec.name, [Slot((7, 0, i), 0, p) for i, p in enumerate(pl)], 0, front=False)
    x = PHY.tx_audio(b)
    pad = np.zeros(2400)

    # Clean burst at 28 dB: deadband keeps snr_est and mi_* untouched
    r_clean = modem.receive(hfchannel.apply_channel(np.concatenate([pad, x, pad]), snr_db=28.0, seed=1))
    m_clean = PHY.measure(r_clean)
    rx_clean = PHY.ModemRx(r_clean, {}, dd_budget=0.0)
    assert all(rx_clean.decode(i, (7, 0, i), 0, None) == pl[i] for i in range(8))
    u_clean = rx_clean.measure_data(m_clean)
    assert u_clean["snr_est"] == m_clean["snr_est"]
    assert all(u_clean[f"mi_{c}"] == m_clean[f"mi_{c}"] for c in P.CONSTS)
    assert u_clean["mer_db"] > 20.0

    # Mildly clipped burst (1.5x RMS): on whole-pilot rows pilots barely clip
    # (~28 dB) while data fail; on HF scattered pilots the pilots share symbols
    # with data and already see the distortion directly.
    rms = float(np.sqrt(np.mean(x[np.abs(x) > 0] ** 2)))
    xc = np.clip(x, -1.5 * rms, 1.5 * rms)
    r_dist = modem.receive(hfchannel.apply_channel(np.concatenate([pad, xc, pad]), snr_db=28.0, seed=1))
    m_dist = PHY.measure(r_dist)
    if spec.band in SC_BANDS:
        assert m_dist["snr_est"] < 18.0  # scattered pilots catch the clipping directly
        # Also verify data_mer pulls down an over-optimistic pilot estimate (clean est, clipped raw)
        r_check = dict(r_dist, est=r_clean["est"])
        base = m_clean
    else:
        assert m_dist["snr_est"] > 25.0  # whole-row pilots fooled
        r_check = r_dist
        base = m_dist
    rx_dist = PHY.ModemRx(r_check, {}, dd_budget=0.0)
    exact = {i: codes.encode(spec, pl[i], 0, PHY.mask_value((7, 0, i)), index=i) for i in range(8)}
    # Blind EM (0 slots decoded) and exact coded bits both catch the distortion
    u_em = rx_dist.measure_data(base)
    u_ex = PHY.data_mer(r_check, exact, base)
    assert u_em["snr_est"] < base["snr_est"] - 5.0
    assert u_ex["snr_est"] < base["snr_est"] - 5.0
    assert u_em["mer_db"] < base["snr_est"] - 5.0
    assert u_em["mi_c256-snr26"] < base["mi_c256-snr26"] - 0.06
