"""native/core/hand against data2g/hand.py: the frozen tables, Hand audio
(including a payload with every bit set), and a two-channel window's decodes
(payloads, SNR, landing time, both --hand-decoder grids, and a round under the
wrong tag), and the channel layout and widths. The shipped Hand and WIDE."""

import numpy as np
import pytest

from data2g import hand, hfchannel

forms = pytest.mark.parametrize("wide", [False, pytest.param(True, marks=pytest.mark.hf_only("WIDE Hands are HF's"))])


@forms
def test_channels_and_audio(native, wide):
    form = hand.form_for(wide)
    for c in range(form.n_channels):
        assert native.hand.channel_freq(c, wide) == hand.channel_freq(c, form)
        assert native.hand.crc_init(0x5A, c) == hand.crc_init(0x5A, c)
    for w in (500, 1200, 2400, 100, 3000):
        assert native.hand.channels_within(w, wide) == hand.channels_within(w, form)
    for p in (0x1234567890ABC, 2 ** 63 - 1, 2 ** 62):  # bit 62 set: all 63 payload bits
        np.testing.assert_allclose(native.hand.modulate(0x5A, p, 2, wide),
                                   hand.modulate(0x5A, hand.payload_bits(p), 2, form), atol=1e-9)
        np.testing.assert_allclose(native.hand.tx_audio(0x5A, p, 19, 3.7, wide), hand.tx_audio(0x5A, p, 19, 3.7, form), atol=1e-9)


@forms
def test_decode_window(native, wide):
    form = hand.form_for(wide)
    rng = np.random.default_rng(11)
    tag, late = 0x5A, 777  # 777: a start a fraction of a symbol off, so the nailing decides
    y = np.zeros(hand.WINDOW_SAMPLES + hand.slot_offset(7))
    sent = {5: int(rng.integers(0, 2 ** hand.PAYLOAD)), 7: int(rng.integers(0, 2 ** hand.PAYLOAD))}
    for c, p in sent.items():
        x = hand.modulate(tag, hand.payload_bits(p), c, form)
        i = hand.SEARCH_SAMPLES + late + hand.slot_offset(c)  # FM: channel c's time slot
        y[i:i + len(x)] += x
    y = hfchannel.awgn(hfchannel.freq_shift(y, -1.5), 4.0, seed=5)
    # both --hand-decoder grids, in both languages: the same two Hands, the same SNR
    # and the same landing time to within 1e-6 s. cheap searches every T/4 and
    # nails on the search's own CFO grid; the T/16 nail still lands on one nailed
    # sample, so a cheap round and a shipped one differ by a step, never a symbol.
    for rnd in ("full", "cheap"):
        py = hand.decode_window(y, tag, [5, 6, 7], hand.SEARCH_SAMPLES, hand.ROUNDS[rnd], form)
        nat = native.hand.decode_window(y, tag, [5, 6, 7], hand.SEARCH_SAMPLES, round=rnd, wide=wide)
        assert [(r["c"], r["payload"]) for r in py] == [(c, p) for c, p in sent.items()]
        assert [(r["c"], r["payload"]) for r in nat] == [(r["c"], r["payload"]) for r in py]
        for a, b in zip(nat, py):
            assert abs(a["snr"] - b["snr"]) < 1e-6 and abs(a["dt_ms"] - b["dt_ms"]) < 1e-6
    # nailed before the soft bits, in both languages: 1e-6 s is far below the
    # 10 ms one nailed sample can be from the next, so the two land on the same
    # one. And another net's request: a round decoded with the CRC seeded from
    # 0x5B, not the 0x5A these were sent under, answers nothing in either language.
    assert hand.decode_window(y, 0x5B, [5, 6, 7], hand.SEARCH_SAMPLES, form=form) == []
    assert native.hand.decode_window(y, 0x5B, [5, 6, 7], hand.SEARCH_SAMPLES, wide=wide) == []
    # any tag (HAND OVERHEAR): the same Hands, each with the tag it was sent under
    py = hand.decode_window(y, None, [5, 6, 7], hand.SEARCH_SAMPLES, form=form)
    nat = native.hand.decode_window(y, None, [5, 6, 7], hand.SEARCH_SAMPLES, wide=wide)
    assert [(r["c"], r["payload"], r["tag"]) for r in py] == [(c, p, tag) for c, p in sent.items()]
    assert [(r["c"], r["payload"], r["tag"]) for r in nat] == [(r["c"], r["payload"], r["tag"]) for r in py]
