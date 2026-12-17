"""Hand call (data2g/handcall.py, issue #504) and HAND CALL over it (docs/arq.md
§9): Ragtime's callsign packing, the payload's limits, every form through the
streaming receiver (DUP with its first head gone too), a whole round between
two stations, the hold over a heard call's window, a lost call, the command's
replies, one window at a time. `native`: the same numbers and audio."""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

from data2g import front, hand, handcall, hfchannel, modem
from data2g.arq.engine import Engine
from data2g.config import FS
from data2g.host import Host
from data2g.kisslink import KissLink
from data2g.receiver import Receiver

sys.path.insert(0, str(Path(__file__).parent))
from test_hand import BLOCK, link  # noqa: E402
from test_kiss import frame  # noqa: E402

hf = pytest.mark.skipif(not front.ENABLED, reason="FM has no fronts, so no Hand calls")

# Ragtime's packStandardCall, else HAND_HASH_BASE + handCallHash (its core at a893d9e)
CALLS = {"W1AW": 6319593, "AG7EW": 81236007, "2E0ABC": 24014046, "A2B": 2009124, "KC2G": 151209909, "W12AB": 234071019,
         "ZZ9ZZZ": 262177559, "K2CR-7": 265155413, "N0CALL": 267676568, "VE3/W1AW": 264610269, "VK100ARN": 267408054,
         "W1": 265481507, "A22": 264326585}
P = handcall.pack("KC2G", 0x5A, 3.0, 8, 0x1234)


@pytest.fixture
def native_or_none(request):
    try:
        return request.getfixturevalue("native")
    except pytest.skip.Exception:
        return None


def test_callsigns_pack_as_ragtime_packs_them(native_or_none):
    for call, n in CALLS.items():
        text = call if n < handcall.STANDARD_CALLS else f"#{n - handcall.HASH_BASE:06x}"
        assert handcall.pack_call(call) == handcall.pack_call(call.lower()) == n, call
        assert handcall.unpack_call(n) == text
        if native_or_none:
            assert native_or_none.handcall.pack_call(call.lower()) == n and native_or_none.handcall.unpack_call(n) == text
    # between the two ranges, no suffix, and "W1 A" (a space inside): no call
    for n in (handcall.STANDARD_CALLS, handcall.HASH_BASE - 1, 0, CALLS["W1AW"] - 729 - 23 * 27 + 27):
        assert handcall.unpack_call(n) is None, n
        if native_or_none:
            assert native_or_none.handcall.unpack_call(n) is None, n
    for bad in ("", " ", "W1 AW", "W1AW.", "É1AW"):
        with pytest.raises(ValueError):
            handcall.pack_call(bad)
        if native_or_none:
            with pytest.raises(ValueError):
                native_or_none.handcall.pack_call(bad)


def test_payload_limits(native_or_none):
    assert handcall.unpack(P) == handcall.Call("KC2G", 0x5A, 3.0, 8, 0x1234)
    assert handcall.unpack(handcall.pack("W1AW", 0, 15.5, 40, 0xFFFF)) == handcall.Call("W1AW", 0, 15.5, 40, 0xFFFF)
    assert handcall.unpack(handcall.pack("W1AW", 255, 3.3, 1, 0)).delay_s == 3.5  # the nearest half second
    wide = handcall.pack("W1AW", 1, 3.0, 20, 7, wide=True)
    assert wide >> 16 & 63 == 60 and handcall.unpack(wide) == handcall.Call("W1AW", 1, 3.0, 20, 7, True)
    good = ("W1AW", 1, 3.0, 8, 1)
    bad = [good[:i] + (v,) + good[i + 1:] for i, vs in ((1, (-1, 256)), (2, (0.9, 15.6, float("nan"), float("inf"))),
                                                       (3, (0, 41)), (4, (-1, 65536))) for v in vs]
    bad += [("W1AW", 1, 3.0, 0, 1, True), ("W1AW", 1, 3.0, 21, 1, True)]
    for args in bad:
        with pytest.raises(ValueError):
            handcall.pack(*args)
        if native_or_none:
            with pytest.raises(ValueError):
                native_or_none.handcall.pack(*args)
    no_one = [P & ~(31 << 22), P & ~(31 << 22) | 1 << 22, P & ~(63 << 16), P & ~(63 << 16) | 61 << 16, P | 63 << 16,
              P & ((1 << 35) - 1) | handcall.STANDARD_CALLS << 35]  # delays 0 and 0.5, channels 0, 61 and 63, the call
    for p in no_one:
        assert handcall.unpack(p) is None, hex(p)
    if native_or_none:
        rng = np.random.default_rng(504)
        for p in [P, wide, *no_one, *(int(v) for v in rng.integers(0, 2 ** 63, 20000))]:
            c = handcall.unpack(p)
            assert native_or_none.handcall.unpack(p) == (None if c is None else (c.call, c.tag, c.delay_s, c.channels, c.client, c.wide))
        assert native_or_none.handcall.pack("KC2G", 0x5A, 3.0, 8, 0x1234) == P
        assert native_or_none.handcall.pack("W1AW", 1, 3.0, 20, 7, wide=True) == wide


@hf
def test_audio(native_or_none):
    for form, secs in (("FAST", 3.24), ("NORMAL", 4.84), ("DUP", 6.44)):
        for cap in (0, 2):
            x = handcall.tx_audio(P, form, cap)
            assert len(x) == round(secs * FS) and np.max(np.abs(x)) <= 1 + 1e-9
            if native_or_none:
                np.testing.assert_allclose(native_or_none.handcall.tx_audio(P, form, cap), x, atol=1e-7)


def heard(x: np.ndarray, snr_db: float, calls=True, cfo=20.0, gone=()) -> list:
    """The streaming receiver's events for audio x after 2 s of noise, `gone` (s) of it blanked."""
    x = x / np.sqrt(np.mean(x ** 2))
    y = np.concatenate([np.zeros(2 * FS), x, np.zeros(2 * FS)])
    y = hfchannel.apply_channel(y, None, cfo, spans=[(2 + a, 2 + b) for a, b in gone])
    y = hfchannel.awgn(y, snr_db, seed=3, s_power=1.0)
    r = Receiver(modem.Accept.of(None), cpm_grids=("c16r25", "c8r50", "c32r62", "c8w50"))
    r.calls = calls
    return [e for i in range(0, len(y), BLOCK) for e in r.feed(y[i:i + BLOCK])]


@hf
@pytest.mark.parametrize("form", handcall.FORMS)
def test_streaming_receiver_reads_every_form(form):
    x = handcall.tx_audio(P, form)
    (k0, h), (k1, b) = heard(x, -10.0)
    assert (k0, k1) == ("header", "burst") and b["rx"] is None and b["call"]["payload"] == P
    assert (h["call"], h["dup"]) == handcall.FORMS[form] and h["spec"].name == "hand-call"
    assert abs(h["head"] - 2 * FS) < FS // 100 and h["end"] - h["head"] == len(x) and abs(h["cfo"] - 20.0) < 2.0
    assert abs(b["call"]["snr_est"] + 10.0) < 2.0
    assert heard(x, -10.0, calls=False) == []  # a host that predates calls: a reserved mode


@hf
def test_dup_reads_without_its_first_head():
    x = handcall.tx_audio(P, "DUP")
    ev = heard(x, 0.0, gone=[(0.0, 1.6)])
    assert [k for k, _ in ev] == ["header", "burst"] and ev[1][1]["call"]["payload"] == P
    assert heard(handcall.tx_audio(P, "NORMAL"), 0.0, gone=[(0.0, 1.6)]) == []


@hf
def test_a_call_locks_only_for_who_asked_and_never_as_an_expected_reply(native_or_none):
    for form in handcall.FORMS:
        x = handcall.tx_audio(P, form)
        y = hfchannel.awgn(np.concatenate([np.zeros(4000), x, np.zeros(4000)]), 0.0, seed=8, s_power=float(np.mean(x ** 2)))
        hits = [h for h in front.scan(y) if h.kind != "ofdm" and h.lam > 30]
        assert [h.kind for h in hits] == ["floor", "mid"][:1 + (form == "DUP")]
        for h in hits:
            assert front.floor_lock(y, h) is None
            lock = front.floor_lock(y, h, calls=True)
            assert (lock["call"], lock["dup"]) == handcall.FORMS[form] and abs(lock["head"] - 4000) <= 40
            assert lock["end"] - lock["head"] == len(x)
        assert front.prime_lock(y, 3000, 5000, 0.0) is None  # (the window's gate is lower: a reply is expected)
        if native_or_none:
            assert native_or_none.front.prime_score(y, 3000, 5000, 0.0)[1] is None


@hf
@pytest.mark.parametrize("wide", [False, True])
def test_round_between_two_stations(wide):
    """HAND CALL to HAND END, WIDE or not: the call goes at once, the other station answers in the window it opened, and the
    caller reads the Hand on time."""
    a, b = Host(Engine("KC2G", seed=1)), Host(Engine("W1AW", seed=2))
    a.command("HAND CALL 3 90 8 4660 normal" + " wide" * wide)
    b.command("DATA2G ON")
    lines = [[], []]

    def drain(until):
        def f():
            lines[0] += a.engine.take_hand_events()
            lines[1] += b.engine.take_hand_events()
            return until()
        return f

    assert a.out_cmd == ["OK"]
    assert link(a.engine, b.engine, 0.0, 12.0, drain(lambda: any(l.startswith("CALL") for l in lines[1])))
    assert lines[0] == ["HAND CALLED"]
    ref, call = lines[1]
    assert ref.startswith("REF 1 ") and not ref.endswith("LOST")
    assert call == "CALL 1 KC2G 90 3.0 8 4660" + " WIDE" * wide
    b.command("HAND SEND 1 90 3.0 5 1234567890ABC" + " WIDE" * wide)
    link(a.engine, b.engine, 0.0, 15.0, drain(lambda: False))
    deadline = time.monotonic() + 30
    while "HAND END" not in lines[0] and time.monotonic() < deadline:  # (the round decodes on its own thread)
        time.sleep(0.05)
        drain(lambda: None)()
    assert "HAND SENT 5" in lines[1]
    got = [l.split() for l in lines[0] if l.startswith("HAND 5 ")]
    assert len(got) == 1 and int(got[0][2], 16) == 0x1234567890ABC and abs(float(got[0][4])) < 250, lines  # (link: a block late, and the slot to the next block)
    assert lines[0][-1] == "HAND END"


def hear_call(e: Engine, x: np.ndarray, noise: float = 0.02):
    """Feed a call's audio and 0.2 s more; -> the hand lines."""
    rng = np.random.default_rng(4)
    y = np.concatenate([np.zeros(FS), x, np.zeros(FS // 5)])
    y = y + rng.normal(0, noise, len(y))
    for i in range(0, len(y), BLOCK):
        e.step(y[i:i + BLOCK])
    return e.take_hand_events()


@hf
@pytest.mark.parametrize("cancel", [False, True])
def test_a_heard_call_holds_my_bursts_until_its_window_is_over(cancel):
    e = Engine("W1AW", seed=1, kiss=KissLink())
    lines = hear_call(e, handcall.tx_audio(handcall.pack("KC2G", 1, 1.0, 8, 0), "FAST"))
    assert [l.split()[0] for l in lines] == ["REF", "CALL"]
    end = float(lines[0].split()[2])
    if cancel:  # it stops my own Hand and window, not the hold over someone else's
        e.hand_cancel()
    e.kiss.enqueue(frame("APRS", "W1AW", 0x03, b"!beacon"))
    e.send_cq("W1AW", 2)
    rng = np.random.default_rng(5)
    while e.tx is None and e.now < end + 60:
        e.step(rng.normal(0, 0.02, BLOCK))
    over = end + 1.0 + hand.SEARCH_S + hand.LEN_S
    assert over - BLOCK / FS <= e.now < over + 30


@hf
def test_my_own_hand_goes_inside_a_heard_calls_hold():
    e = Engine("W1AW", seed=1)
    lines = hear_call(e, handcall.tx_audio(handcall.pack("KC2G", 1, 2.0, 8, 0), "FAST"))
    e.hand_send(int(lines[1].split()[1]), 1, 2.0, 3, 0x5)
    for _ in range(25):
        e.step(np.zeros(BLOCK))
    assert "HAND SENT 3" in e.take_hand_events()


@hf
def test_a_call_whose_payload_is_gone_is_a_lost_ref():
    x = handcall.tx_audio(P, "NORMAL")
    x[int(1.7 * FS):] = 0.0
    e = Engine("W1AW", seed=1, kiss=KissLink())
    lines = hear_call(e, x)
    assert len(lines) == 1 and lines[0].startswith("REF 1 ") and lines[0].endswith(" LOST")
    e.kiss.enqueue(frame("APRS", "W1AW", 0x03, b"!beacon"))  # and it holds nothing
    rng = np.random.default_rng(5)
    t = e.now
    while e.tx is None and e.now < t + 10:
        e.step(rng.normal(0, 0.02, BLOCK))
    assert e.tx is not None


@hf
def test_hand_call_goes_ahead_of_queued_frames():
    """... which then wait for the window it opens."""
    e = Engine("W1AW", seed=1, kiss=KissLink())
    e.kiss.enqueue(frame("APRS", "W1AW", 0x03, b"!beacon"))
    e.hand_call(1.0, 1, 8, 0, "FAST")
    rng = np.random.default_rng(5)
    submodes = []
    while e.now < 14.0:
        e.step(rng.normal(0, 0.02, BLOCK))
        if e.tx is not None and (not submodes or submodes[-1] != e.tx_submode):
            submodes.append(e.tx_submode)
    assert submodes == ["hand-call"] and e.kiss.queue


@hf
def test_command_replies():
    def reply(line, h=None):
        h = h or Host(Engine("W1AW", seed=1))
        h.out_cmd.clear()
        h.command(line)
        return h.out_cmd

    for line in ("HAND CALL 3 90 8 0 NORMAL", "hand call 1.0 0 1 65535 fast", "HAND CALL 15.5 255 40 0 DUP"):
        assert reply(line) == ["OK"], line
    for line in ("HAND CALL 3 90 8 0", "HAND CALL 3 90 8 0 SLOW", "HAND CALL 0.5 90 8 0 NORMAL", "HAND CALL 16 90 8 0 NORMAL",
                 "HAND CALL 3 256 8 0 NORMAL", "HAND CALL 3 90 0 0 NORMAL", "HAND CALL 3 90 41 0 NORMAL",
                 "HAND CALL 3 90 8 65536 NORMAL", "HAND CALL 3 90 8 -1 NORMAL", "HAND CALL 3 9_0 8 0 NORMAL"):
        assert reply(line) == ["WRONG"], line
    h = Host(Engine("W1AW", seed=1))
    h.command("BW500")
    assert reply("HAND CALL 3 90 9 0 NORMAL", h) == ["WRONG"]  # 8 channels fit
    assert reply("HAND CALL 3 90 8 0 NORMAL", h) == ["OK"]
    for bw, n in (("BW500", 4), ("BW1200", 10), ("BW2300", 20)):
        h2 = Host(Engine("W1AW", seed=1))
        h2.command(bw)
        assert reply(f"HAND CALL 3 90 {n + 1} 0 NORMAL WIDE", h2) == ["WRONG"]
        assert reply(f"HAND CALL 3 90 {n} 0 NORMAL WIDE", h2) == ["OK"]
    # one window at a time, either way round
    assert reply("HAND CALL 3 90 8 0 NORMAL", h) == ["WRONG"]
    assert reply("HAND LISTEN 3 90 1234 0", h) == ["WRONG"]
    assert reply("HAND CANCEL", h) == ["OK"] and h.engine.take_hand_events() == ["HAND END"]
    assert reply("HAND LISTEN 3 90 1234 0", h) == ["OK"]
    assert reply("HAND CALL 3 90 8 0 NORMAL", h) == ["WRONG"]


@hf
def test_a_cancelled_call_never_keys():
    e = Engine("W1AW", seed=1)
    e.hand_call(3.0, 1, 8, 0, "FAST")
    e.hand_cancel()
    assert not any(e.step(np.zeros(BLOCK))[1] for _ in range(20))
    assert e.take_hand_events() == ["HAND END"]


@pytest.mark.skipif(front.ENABLED, reason="FM only")
def test_fm_has_no_hand_calls():
    h = Host(Engine("W1AW", seed=1))
    for wide in ("", " WIDE"):
        h.command("HAND CALL 3 90 8 0 NORMAL" + wide)
    assert h.out_cmd == ["WRONG", "WRONG"]
