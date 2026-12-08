"""Primed reception (docs/arq.md §3a): a peer control that fails blind is
decoded again with what the waiting station expects of it.

Link level: test_arq's lockstep stations through a fake PHY whose control
slots fail blind and pass a primed retry only when the hypothesis' known
bits agree with what was sent, or (adversarial) pass forged controls that
agree with the hypothesis everywhere it pinned. Python and C++ must send
identical bursts. PHY level: ModemRx.decode_known on real codewords.
"""

import logging
import random

import numpy as np
import pytest

from data2g import codes, cpm
from data2g.config import FS, SUBMODES
from data2g.arq import frames as F
from data2g.arq import link as L
from data2g.arq import phy as PHY
from data2g.arq import modes as M
from data2g.arq.burst import Slot, TxBurst, ctl_mask
from data2g.arq.policy import ROBUST_CONNECT

from test_arq import FakeRx, RandomPolicy, payload
from test_native_arq_link import _burst, logged


class PrimeRx(FakeRx):
    """FakeRx whose control slots fail blind with probability `p_ctl`, and
    whose primed retries pass when the hypothesis agrees with what was sent
    (`p_known`), or, with probability `forge`, return a forged control: the
    hypothesis' known bits, random where it knew nothing (a false accept
    that passed the CRC)."""

    def __init__(self, burst, rng, p_cw, store, stats, p_ctl=0.0, p_known=0.8, forge=0.0):
        super().__init__(burst, rng, p_cw, store, stats)
        for i, s in enumerate(burst.slots):
            if s.mask_id[2] >= F.SEQ_MOD and rng.random() < p_ctl:
                self.good[i] = False
        self.p_known, self.forge = p_known, forge

    def decode_known(self, slot, mask_id, template, tmask, pair=False):
        self.stats["primed"] += 1
        if slot >= self.n_cw:
            return None
        s = self.burst.slots[slot]
        if mask_id == s.mask_id and len(template) == len(s.payload) and \
                all((a ^ b) & m == 0 for a, b, m in zip(s.payload, template, tmask)):
            if self.rng.random() < self.p_known:
                self.stats["primed_ok"] += 1
                return s.payload
        if self.rng.random() < self.forge:
            self.stats["forged"] += 1
            return bytes(t & m | self.rng.randrange(256) & ~m & 255 for t, m in zip(template, tmask))
        return None


class BootstrapPolicy(L.Policy):
    """Real control capacities and fixed advice, independent of the outcome model."""

    def __init__(self, mode, dup):
        self.mode, self.want_dup = mode, dup

    def choose(self, station, escalation):
        return self.mode, 1 if M.is_cpm(M.MODES[self.mode]) else 2

    def payload_bytes(self, mode):
        return codes.payload_bytes(M.MODES[mode])

    def ctl_payload_bytes(self, mode):
        spec = M.MODES[mode]
        return codes.payload_bytes(cpm.CTL[spec.grid] if M.is_cpm(spec) else spec)

    def max_ctl(self, mode):
        return M.max_ctl(M.MODES[mode])

    def rv_cycle(self, mode):
        return codes.rv_cycle(M.MODES[mode])

    def recommend(self, station):
        rec = M.encode(ROBUST_CONNECT)
        return rec, 1, rec


def bootstrap_control(cls, mode, dup, direction):
    sender = cls(direction, BootstrapPolicy(mode, dup), master=direction == 0, nod=True)
    receiver = cls(1 - direction, BootstrapPolicy(mode, dup), master=direction == 1, nod=True)
    burst = sender.build()
    stats = dict(mismatch=0, primed=0, primed_ok=0, forged=0)
    rx = PrimeRx(burst, random.Random(1), 0, {}, stats, p_ctl=1, p_known=1)
    rx.n_ctl_slots = 1 if M.is_cpm(M.MODES[mode]) else 0
    hypotheses = receiver.expect(rx)
    assert len(hypotheses) <= L.PRIME_TRIES
    assert receiver.handle(rx), (mode, dup, direction, hypotheses)
    assert receiver.stats["rx_primed"] == 1
    return _burst(burst), hypotheses


@pytest.mark.parametrize("mode", ["ack-4f", pytest.param("fsk16r25-r1/2", marks=pytest.mark.hf_only("CPM: FM has none"))])
@pytest.mark.parametrize("dup", [False, True])
@pytest.mark.parametrize("direction", [0, 1])
def test_first_control_can_be_primed(mode, dup, direction):
    """A first control is recovered after blind failure."""
    bootstrap_control(L.Station, mode, dup, direction)


@pytest.mark.parametrize("mode", ["ack-4f", pytest.param("fsk16r25-r1/2", marks=pytest.mark.hf_only("CPM: FM has none"))])
@pytest.mark.parametrize("dup", [False, True])
@pytest.mark.parametrize("direction", [0, 1])
def test_cpp_first_control_primes_identically(native, pure, mode, dup, direction):
    assert bootstrap_control(native.arq.Station, mode, dup, direction) == \
        bootstrap_control(L.Station, mode, dup, direction)


class DataPolicy(BootstrapPolicy):
    def choose(self, station, escalation):
        return self.mode, 5 if station.tx.pending() else 1


def reply_to_data(cls, dup):
    """The caller's first burst carries data (its bank is full of cumulative-ack ways); the
    callee's control-only reply fails blind and must still be primed."""
    a = cls(0, DataPolicy("fsk16r25-r1/2", dup), master=True, nod=True)
    b = cls(1, DataPolicy("fsk16r25-r1/2", dup), nod=True)
    a.write(bytes(range(64)))
    stats = dict(mismatch=0, primed=0, primed_ok=0, forged=0)
    first = PrimeRx(a.build(), random.Random(1), 0, {}, stats, p_ctl=0, p_known=1)
    first.n_ctl_slots = 1
    assert b.handle(first)
    reply = b.build()
    rx = PrimeRx(reply, random.Random(1), 0, {}, stats, p_ctl=1, p_known=1)
    rx.n_ctl_slots = 1
    hypotheses = a.expect(rx)
    assert a.handle(rx), (dup, hypotheses)
    return _burst(reply), hypotheses


@pytest.mark.hf_only("its bursts are CPM (one control slot): FM has none")
@pytest.mark.parametrize("dup", [False, True])
def test_reply_to_data_can_be_primed(dup):
    reply_to_data(L.Station, dup)


@pytest.mark.hf_only("its bursts are CPM (one control slot): FM has none")
@pytest.mark.parametrize("dup", [False, True])
def test_cpp_reply_to_data_primes_identically(native, pure, dup):
    assert reply_to_data(native.arq.Station, dup) == reply_to_data(L.Station, dup)


def lockstep(seed,cls_a, cls_b, p_burst, p_ctl, n_a, n_b, forge=0.0, modes=("m4", "m22", "m46"), max_cw=20,
             max_turns=4000):
    """Two stations, a's data to b and b's to a, through PrimeRx: -> (trace, outcome, stats)."""
    rng = random.Random(seed)
    data_a, data_b = payload(rng, n_a, "mixed"), payload(rng, n_b, "mixed")
    a = cls_a(0, RandomPolicy(random.Random(seed + 1), 0.2, modes, max_cw), master=True)
    b = cls_b(1, RandomPolicy(random.Random(seed + 2), 0.2, modes, max_cw))
    a.write(data_a)
    b.write(data_b)
    stores, stats, trace = {0: {}, 1: {}}, {"mismatch": 0, "primed": 0, "primed_ok": 0, "forged": 0}, []
    got_a, got_b = bytearray(), bytearray()
    burst, sender = a.build(), a
    for _ in range(max_turns):
        trace.append((sender.direction, _burst(burst)))
        receiver = b if sender is a else a
        ok = False
        if rng.random() >= p_burst:
            ok = receiver.handle(PrimeRx(burst, rng, 0.1, stores[receiver.direction], stats, p_ctl, forge=forge))
        got_a += a.read()
        got_b += b.read()
        # the stream is never corrupted, whatever was accepted
        assert bytes(got_b) == data_a[:len(got_b)] and bytes(got_a) == data_b[:len(got_a)]
        if a.state == L.FAILED or b.state == L.FAILED:
            return trace, ("failed", a.fail_reason or b.fail_reason), stats
        if got_a == data_b and got_b == data_a and not a.tx.pending() and not b.tx.pending():
            return trace, ("done", dict(a.stats), dict(b.stats)), stats
        if ok:
            burst, sender = receiver.build(), receiver
            receiver.answered()
        else:
            burst, sender = a.on_timeout(), a
            if burst is None:
                return trace, ("failed", a.fail_reason), stats
    return trace, ("stuck",), stats


@pytest.mark.parametrize("seed", range(8))
def test_primed_rescues_controls(seed):
    """Control codewords lost blind 30% of the time: primed retries rescue many, and
    every run delivers both streams exactly."""
    modes = [("m4", "m22", "m46"), ("m4", "m46", "c60", "c40")][seed % 2]
    _, out, stats = lockstep(700 + seed, L.Station, L.Station, 0.05, 0.3, 3000, 1500, modes=modes)
    assert out[0] == "done", out
    # a primed codeword counts once its whole control is taken (another may still fail)
    assert 0 < out[1].get("rx_primed", 0) + out[2].get("rx_primed", 0) <= stats["primed_ok"]


def test_prime_off(monkeypatch):
    monkeypatch.setattr(L, "PRIME", False)
    _, out, stats = lockstep(700, L.Station, L.Station, 0.05, 0.3, 3000, 1500)
    assert out[0] == "done" and stats["primed"] == 0


@pytest.mark.parametrize("seed", range(16))
def test_forged_primed_controls_never_corrupt(seed):
    """Adversarial: a third of primed retries return a forged control (a
    false accept). The stream stays an exact prefix (asserted every turn),
    and every run ends in delivery or a bounded disconnect (§10)."""
    modes = [("m4", "m22", "m46"), ("m4", "m46", "c60", "c40")][seed % 2]
    _, out, stats = lockstep(800 + seed, L.Station, L.Station, 0.1, 0.5, 2000, 2000, forge=0.33, modes=modes)
    assert out[0] in ("done", "failed"), out
    assert stats["forged"] > 0


def test_expect_hits_a_clean_reply():
    """No loss: the peer's reply is the first hypothesis for every burst
    after the first exchange (a fixed policy, data one way) until the write's
    tail (its T_INLINE is not predicted)."""
    class Fixed(RandomPolicy):
        def choose(self, station, escalation):
            return "m22", 6

        @property
        def want_dup(self):
            return False

    rng = random.Random(3)
    a, b = L.Station(0, Fixed(rng), master=True), L.Station(1, Fixed(rng))
    a.write(payload(rng, 600, "random"))
    burst, sender, hits = a.build(), a, []
    for turn in range(12):
        receiver = b if sender is a else a
        rx = FakeRx(burst, rng, 0.0, {}, {"mismatch": 0})
        rx.decode_known = lambda *args: None  # primed reception on: expect() is asked by the test only
        true = b"".join(s.payload for s in burst.slots if s.mask_id[2] >= F.SEQ_MOD and s.rv == 0)
        hs = receiver.expect(rx)
        if 2 <= turn < 10:
            t, m, _ = hs[0]
            hits.append(len(t) == len(true) and all((x ^ y) & z == 0 for x, y, z in zip(t, true, m)))
            if not hits[-1]:
                print(turn, receiver.master, true.hex(), [(t.hex(), m.hex()) for t, m, _ in hs])
        assert receiver.handle(rx)
        burst, sender = receiver.build(), receiver
        receiver.answered()
    assert all(hits) and len(hits) == 8


# --- C++ parity -------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(10))
def test_cpp_stations_prime_identically(native, pure, caplog, seed):
    """Hypotheses, primed retries and drops: the same calls in the same order,
    so the same bursts and log lines, Python, C++ and mixed."""
    caplog.set_level(logging.INFO)
    modes = [("m4", "m22", "m46"), ("m4", "m46", "c60", "c40")][seed % 2]
    py, cc = L.Station, native.arq.Station
    args = (0.1, 0.5, 2500, 1200, [0.0, 0.2][seed % 2], modes)
    want, want_log = logged(caplog, lockstep, 600 + seed, py, py, *args)
    assert want[1][0] in ("done", "failed") and want[2]["primed"] > 0
    got, got_log = logged(caplog, lockstep, 600 + seed, cc, cc, *args)
    assert got == want and got_log == want_log
    for pair in ((py, cc), (cc, py)):
        assert lockstep(600 + seed, *pair, *args) == want


# --- PHY: ModemRx.decode_known -------------------------------------------------------------

def _cpm_rx(ctl: bytes, soft: np.ndarray, grid="c16r25"):
    """A received CPM control-only burst whose control slot reads `soft`."""
    spec = cpm.SPECS[next(n for n, s in cpm.SPECS.items() if s.grid == grid)]
    r = dict(family="cpm", spec=spec, band=grid, n_cw=1, n_ctl_slots=1, dup=False, soft=[soft], E=None)
    return PHY.ModemRx(r, {})


def _erased(spec, payload: bytes, mask: int, keep: float, seed: int, flip: float = 0.0) -> np.ndarray:
    """The codeword's soft bits (index 0) as +-4, a deterministic share `keep`
    of them kept and the rest erased (0), a share `flip` of the kept wrong."""
    c = codes.encode(spec, payload, 0, mask, 0)
    x = 4.0 * (1 - 2.0 * c)
    r = np.random.default_rng(seed)
    x[r.random(len(x)) >= keep] = 0.0
    x[r.random(len(x)) < flip] *= -1
    return x


def test_decode_known_rescues_a_cpm_control():
    """An ACK control (8 B) that neither the plain decode nor the padding
    cuts recover: the whole control known but the cumulative ACK (7 bits)
    does, and only with the right template. Erasures (not noise) make the
    premise hold on every platform: 20% of the soft bits kept, seed 5."""
    spec = cpm.CTL["c16r25"]
    mid = ctl_mask(1, 0, 0x5A5A)
    m = PHY.mask_value(mid)
    ctl = F.Control(F.Core(burst_seq=3, acted_on=2, cum=77, recommend=50, size_hint=2),
                    {F.T_REPLY: bytes([50]), F.T_DUPCTL: b""}).pack(codes.payload_bytes(spec))[0]
    rx = _cpm_rx(ctl, _erased(spec, ctl, m, 0.2, 5))
    assert rx.decode(0, mid, 0, None) is None
    known = bytearray(b"\xff" * len(ctl))
    known[2] &= 0x80  # cum: core bits 21..15
    known[1] &= 0xC0
    assert rx.decode_known(0, mid, ctl, bytes(known)) == ctl
    wrong = bytearray(ctl)
    wrong[6] ^= 1  # another T_REPLY value, pinned
    assert _cpm_rx(ctl, _erased(spec, ctl, m, 0.2, 5)).decode_known(0, mid, bytes(wrong), bytes(known)) is None
    other = ctl_mask(1, 0, 0x1234)  # another session's mask: its CRC fails
    assert _cpm_rx(ctl, _erased(spec, ctl, m, 0.2, 5)).decode_known(0, other, ctl, bytes(known)) is None


def test_decode_known_on_noise_and_erasures():
    """Nothing there (all erased, or noise): no primed control, even with
    every payload bit known (the CRC is never known; the score bounds noise)."""
    spec = cpm.CTL["c8r50"]
    mid = ctl_mask(0, 0, 0x5A5A)
    ctl = F.Control(F.Core(cum=5)).pack(codes.payload_bytes(spec))[0]
    full = b"\xff" * len(ctl)
    assert _cpm_rx(ctl, np.zeros(spec.coded_bits), "c8r50").decode_known(0, mid, ctl, full) is None
    rng = np.random.default_rng(11)
    for _ in range(20):
        noise = rng.normal(0, 2.0, spec.coded_bits)
        assert _cpm_rx(ctl, noise, "c8r50").decode_known(0, mid, ctl, full) is None


def test_known_bits_and_score():
    spec = cpm.CTL["c32r62"]
    tmpl, mask = bytes([0xA5, 0x0F]), bytes([0xFF, 0x0F])
    k = codes.known_bits(spec, tmpl, mask)
    pb = codes.payload_bytes(spec)
    assert list(k[:8]) == [1, 0, 1, 0, 0, 1, 0, 1] and list(k[8:16]) == [-1] * 4 + [1] * 4
    assert (k[16:8 * pb + codes.crc_bits(spec)] == -1).all() and (k[8 * pb + codes.crc_bits(spec):] == 0).all()
    p = bytes(range(pb))
    x = 30.0 * (1 - 2.0 * codes.encode(spec, p, 0, 7, 0))
    best = np.log(2) - np.log1p(np.exp(-codes.SCORE_POLAR_CAP))  # polar: |L| clipped
    assert codes.score(spec, x, p, 7, 0) == pytest.approx(spec.coded_bits * best, rel=1e-6)
    assert codes.score(spec, np.zeros(spec.coded_bits), p, 7, 0) == 0.0


def _ack(spec) -> bytes:
    return F.Control(F.Core(burst_seq=3, acted_on=2, cum=77, recommend=50, size_hint=2),
                     {F.T_REPLY: bytes([50]), F.T_DUPCTL: b""}).pack(codes.payload_bytes(spec))[0]


@pytest.mark.parametrize("grid", ["c32r62", "c16r25"])
def test_score_survives_confident_outliers(grid):
    """#342: a control with 11% of its bits confidently wrong (|L| 30: an
    echo past a symbol) still scores PRIMED_SCORE; uncapped it scored about
    -900. A related control (another T_REPLY value) received cleanly does not."""
    spec = cpm.CTL[grid]
    ctl = _ack(spec)
    x = 30.0 * (1 - 2.0 * codes.encode(spec, ctl, 0, 7, 0))
    bad = np.random.default_rng(342).choice(len(x), 39, replace=False)
    x[bad] *= -1
    assert codes.score(spec, x, ctl, 7, 0) >= PHY.PRIMED_SCORE
    wrong = bytearray(ctl)
    wrong[6] ^= 1
    clean = 30.0 * (1 - 2.0 * codes.encode(spec, bytes(wrong), 0, 7, 0))
    assert codes.score(spec, clean, ctl, 7, 0) < -PHY.PRIMED_SCORE


def test_score_leaves_ldpc_uncapped():
    """An LDPC control's neighbours can be 4% of its bits away, under the
    cap's ~17%: its score keeps the full |L|."""
    spec = SUBMODES["w48-16qam-r5/6"]
    p = bytes(i % 256 for i in range(codes.payload_bytes(spec)))
    x = 30.0 * (1 - 2.0 * codes.encode(spec, p, 0, 7, 0))
    assert codes.score(spec, x, p, 7, 0) == pytest.approx(spec.coded_bits * np.log(2), rel=1e-6)
    q = bytearray(p)
    q[0] ^= 1
    assert codes.score(spec, x, bytes(q), 7, 0) < -PHY.PRIMED_SCORE


@pytest.mark.parametrize("name", ["fsk32r62-ctl", "ack-4f", "w48-16qam-r5/6"])
def test_cpp_score_matches_at_large_llrs(native, pure, name):
    """codes.score, C++ against Python, with |L| past the polar cap."""
    spec = cpm.CTL["c32r62"] if name == "fsk32r62-ctl" else SUBMODES[name]
    rng = np.random.default_rng(7)
    p = bytes(rng.integers(0, 256, codes.payload_bytes(spec), dtype=np.uint8))
    x = rng.uniform(-30, 30, spec.coded_bits)
    assert native.codes.score(spec.name, x, p, 7, 0) == pytest.approx(codes.score(spec, x, p, 7, 0), rel=1e-12)


def test_cpp_decode_known_matches(native, pure):
    """ModemRx.decode_known, known_bits and score: C++ against Python on the same soft bits."""
    spec = cpm.CTL["c16r25"]
    mid = ctl_mask(1, 0, 0x5A5A)
    m = PHY.mask_value(mid)
    rng = random.Random(4)
    nphy = native.phy
    for trial in range(30):
        ctl = F.Control(F.Core(burst_seq=rng.randrange(8), cum=rng.randrange(128)),
                        {F.T_REPLY: bytes([rng.randrange(64)])}).pack(codes.payload_bytes(spec))[0]
        soft = _erased(spec, ctl, m, rng.uniform(0.2, 0.5), trial, rng.uniform(0.0, 0.1))
        known = bytes(rng.choice([0, 0xFF, 0xF0]) for _ in ctl)
        r = dict(family="cpm", spec=cpm.SPECS["fsk16r25-r1/3"], band="c16r25", n_cw=1, n_ctl_slots=1, dup=False,
                 soft=[soft], E=None)
        want = PHY.ModemRx(dict(r), {}).decode_known(0, mid, ctl, known)
        got = nphy.ModemRx(dict(r), {}).decode_known(0, mid, ctl, known)
        assert got == want
        assert list(native.codes.known_bits(spec.name, ctl, known)) == list(codes.known_bits(spec, ctl, known))
        assert native.codes.score(spec.name, soft, ctl, m, 0) == pytest.approx(codes.score(spec, soft, ctl, m, 0))


# --- connect frames ---------------------------------------------------------------------

class CpmConnect(L.Policy):
    """Connects in a CPM-like mode: one 20 B control codeword (a compact CONNECT)."""

    def choose(self, station, escalation):
        return "c60", 2

    def payload_bytes(self, m):
        return 60

    def ctl_payload_bytes(self, m):
        return 20

    def max_ctl(self, m):
        return 1

    def rv_cycle(self, m):
        return 4

    def connect_mode(self, cap, tries=0, last=False):
        return "c60"

    def airtime(self, m, n_cw, dup=False):
        return 3.0


class BlindFail:
    """Every blind decode fails; a primed one returns what was sent when the
    hypothesis agrees with it, else (`forge`) the hypothesis with random bits
    where it knew nothing."""

    def __init__(self, burst, forge=None):
        self.burst, self.submode, self.n_cw, self.forge = burst, burst.submode, len(burst.slots), forge
        self.asked = []

    def decode(self, slot, mask_id, rv, key):
        return None

    def forget(self, key):
        pass

    def decode_known(self, slot, mask_id, template, tmask, pair=False):
        s = self.burst.slots[slot]
        self.asked.append(tuple(mask_id))
        if self.forge is not None:
            return bytes(t & m | self.forge.randrange(256) & ~m & 255 for t, m in zip(template, tmask))
        if mask_id == s.mask_id and all((a ^ b) & m == 0 for a, b, m in zip(s.payload, template, tmask)):
            return s.payload
        return None


def handshake(cls, forge=None, t_turn_b=1.0):
    a, b = connect(cls, forge, t_turn_b)
    return a.state, b.state, list(a.events), list(b.events)


def connect(cls, forge=None, t_turn_b=1.0):
    a = cls("W1AW", CpmConnect(), rng=random.Random(1))
    b = cls("K2XYZ", CpmConnect(), rng=random.Random(2))
    b.t_turn = t_turn_b
    b.listen()
    a.connect("K2XYZ", 2, 0.0)
    connect = a.poll(0.0)
    a.on_tx_end(connect, 1.0)
    b.on_rx(BlindFail(connect, forge), 1.5)
    ack = b.poll(10.0)
    if ack is not None:
        b.on_tx_end(ack, 11.0)
        a.on_rx(BlindFail(ack, forge), 11.5)
    return a, b


def turnarounds(cls):
    """(caller's and callee's peer_turn, an idle session's, how much later the
    caller's reply deadline falls for a callee advertising 2.5 s than 1.0 s)."""
    from data2g.arq import session as S

    def deadline(t_turn_b):
        a, b = connect(cls, t_turn_b=t_turn_b)
        assert (a.state, b.state) == (S.CONNECTED, S.CONNECTED)
        burst = a.poll(20.0)
        a.on_tx_end(burst, 21.0)
        return a, b, a.next_event()

    a, b, slow = deadline(2.5)
    *_, fast = deadline(1.0)
    return a.peer_turn(), b.peer_turn(), cls("W1AW", CpmConnect()).peer_turn(), round(slow - fast, 9)


def test_reply_timers_allow_the_peers_t_turn():
    """t_turn is a station's own turnaround, advertised in its CONNECT or
    CONNECT_ACK: the other side's reply timers allow it (before a session,
    their own)."""
    from data2g.arq import session as S
    assert turnarounds(S.Session) == (2.5, 1.0, 1.0, 1.5)


def test_cpp_reply_timers(native, pure):
    assert turnarounds(native.arq.Session) == (2.5, 1.0, 1.0, 1.5)


def test_primed_connect_and_connect_ack():
    """Neither connect frame decodes blind: the callee primes the CONNECT with
    its own call, the caller its CONNECT_ACK with its nonce, and they connect.
    A callee with another t_turn still gets through (its second hypothesis)."""
    from data2g.arq import session as S
    assert handshake(S.Session)[:2] == (S.CONNECTED, S.CONNECTED)
    assert handshake(S.Session, t_turn_b=2.5)[:2] == (S.CONNECTED, S.CONNECTED)


def test_forged_connect_frames_rejected():
    """Forged primed frames (random where unknown): a base-40 caller unpacks only
    for 39^10 / 2^54 (~45%) of 54-bit values, and a CONNECT_ACK's cap over 2 is
    dropped; whatever is accepted is a well-formed frame."""
    from data2g.arq import session as S
    rng = random.Random(9)
    states = [handshake(S.Session, forge=rng)[1] for _ in range(200)]
    assert 0 < states.count(S.CONNECTED) < 120  # 39^10 / 2^54 (~45%) unpack; ~55% rejected by base-40 check


def test_cpp_sessions_prime_connect_identically(native, pure):
    from data2g.arq import session as S
    for kw in (dict(), dict(t_turn_b=2.5)):
        assert handshake(native.arq.Session, **kw) == handshake(S.Session, **kw)
    for seed in range(20):
        assert handshake(native.arq.Session, forge=random.Random(seed)) == handshake(S.Session, forge=random.Random(seed))


# --- the expected slot (cpm.prime_lock, receiver.ReplySlot) ----------------------------------

WIN = int(0.15 * FS)  # the expected slot's half-width: 1200 samples at 8 kHz


def _faded_cpm(seed):
    """A control-only fsk16r25 burst through MPP at -17 dB (phy_session's
    channel, numpy's generator: the same on every platform)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import phy_session as PS

    from data2g.receiver import receive_any
    rng = np.random.default_rng(seed)
    b = TxBurst("fsk16r25-r1/3", [Slot(ctl_mask(1, 0, 7), 0, bytes(rng.integers(0, 256, 20, dtype=np.uint8)))], 0, 2)
    y = PS.ContinuousChannel("mpp", -17.0, seed, 60.0).apply(PHY.tx_audio(b), 10.0)
    return y, receive_any(y, lead=int(PS.PAD_S * PS.FS) + PS.FS // 2), int(PS.PAD_S * PS.FS), PS.CFO_HZ


@pytest.mark.own_sync("cpm.prime_lock on the burst's own copies (a floor grid's priming is front.prime_any)")
@pytest.mark.hf_only("seed 2 is picked as a burst blind acquisition loses on HF mpp at -17 dB; at 16 kHz other seeds are")
def test_prime_lock_finds_what_blind_acquisition_lost():
    """Seed 2: no blind path locks (the front faded); in a +-0.15 s window at
    the known CFO the expected slot finds it, start and word right."""
    y, r, p0, cfo = _faded_cpm(2)
    assert r is None
    lock = cpm.prime_lock(cpm.GRIDS["c16r25"], y, p0 - WIN, p0 + WIN, cfo)
    assert lock is not None and lock["start"] == p0 and lock["spec"].name == "fsk16r25-r1/3" and lock["n_data"] == 0
    assert lock["score"] >= cpm.PRIME_LLR


@pytest.mark.own_sync("cpm.prime_lock on the burst's own copies (a floor grid's priming is front.prime_any)")
def test_prime_lock_on_noise():
    rng = np.random.default_rng(3)
    for g in cpm.GRIDS.values():
        for _ in range(5):
            assert cpm.prime_lock(g, rng.normal(0, 1.0, 6 * FS), WIN, 3 * WIN, 4.5) is None


def test_reply_slot():
    from data2g.receiver import ReplySlot
    s = ReplySlot()
    assert s.window(10.0) is None
    s.heard(0.35, None)
    assert s.window(10.0) is None  # no CFO yet
    for g in (0.3, 0.4, 5.0, None):  # 5 s: not a reply
        s.heard(g, 4.5)
    lo, hi = s.window(10.0)
    assert (lo, hi) == pytest.approx((10.35 - s.TOL_S, 10.35 + s.TOL_S)) and s.cfo == 4.5
    assert s.nod_window(10.0) == pytest.approx((10.35 - s.NOD_HALF_S, 10.35 + s.NOD_HALF_S))  # the median
    # a reply the peer may have held 0.25 s: looked for that much later, and a start that late learned less it
    assert s.window(10.0, 0.25) == pytest.approx((10.35 - s.TOL_S, 10.35 + s.TOL_S + 0.25))
    assert s.nod_window(10.0, 0.25) == pytest.approx((10.35 - s.NOD_HALF_S, 10.35 + s.NOD_HALF_S + 0.25))
    s.heard(0.62, None, 0.25)  # held: 0.37
    s.heard(0.33, None, 0.25)  # sent at once
    assert list(s.gaps)[-2:] == pytest.approx([0.37, 0.33]) and s.window(10.0)[0] == pytest.approx(10.35 - s.TOL_S)
    first = ReplySlot()
    first.heard(0.6, 4.5, 0.25)  # nothing to tell a held start by yet
    assert list(first.gaps) == [0.6]


@pytest.mark.own_sync("cpm.prime_lock on the burst's own copies (a floor grid's priming is front.prime_any)")
def test_cpp_prime_lock_matches(native, pure):
    for seed in range(6):
        y, _, p0, cfo = _faded_cpm(seed)
        for g in cpm.GRIDS.values():
            want = cpm.prime_lock(g, y, p0 - WIN, p0 + WIN, cfo)
            got = native.cpm.prime_lock(g.name, y, p0 - WIN, p0 + WIN, cfo)
            assert (got is None) == (want is None)
            if want is not None:
                assert got["start"] == want["start"] and got["spec"] == want["spec"].name
                assert got["n_data"] == want["n_data"] and got["cfo"] == pytest.approx(want["cfo"])
                assert got["score"] == pytest.approx(want["score"], rel=1e-9)


def _stream(rcv, y, expect=None):
    if expect is not None:
        rcv.expect(*expect)
    out = []
    for i in range(0, len(y), 800):
        out += rcv.feed(y[i:i + 800])
    return out


@pytest.mark.hf_only("seed 2 is picked as a burst blind acquisition loses on HF mpp at -17 dB; at 16 kHz other seeds are")
def test_receiver_expected_slot():
    """The streaming receiver: seed 2's burst, which no blind path locks,
    is found in the expected slot (and decodes), and not without it."""
    from data2g.arq.engine import receive_accept
    from data2g.receiver import Receiver
    y, _, p0, cfo = _faded_cpm(2)
    y = np.concatenate([y, np.random.default_rng(1).normal(0, np.std(y[:p0]), 2 * FS)])
    assert not _stream(Receiver(receive_accept(), cpm_grids=tuple(cpm.GRIDS)), y)
    ev = _stream(Receiver(receive_accept(), cpm_grids=tuple(cpm.GRIDS)), y, (["c16r25"], p0 - WIN, p0 + WIN, cfo))
    assert [k for k, _ in ev] == ["header", "burst"]
    from data2g import front

    step = cpm.GRIDS["c16r25"].T // 32 if front.ENABLED else 0  # (the front's refine grid: front.refine)
    assert abs(ev[0][1]["start"] - (p0 + front.cpm_lead("c16r25"))) <= step and ev[1][1]["rx"] is not None and ev[1][1]["rx"]["spec"].name == "fsk16r25-r1/3"


@pytest.mark.own_sync("cpm.prime_lock on the burst's own copies (a floor grid's priming is front.prime_any)")
@pytest.mark.hf_only("seed 2 is picked as a burst blind acquisition loses on HF mpp at -17 dB; at 16 kHz other seeds are")
def test_receiver_expected_slot_one_grid_a_hop(monkeypatch):
    """Three grids expected, one prime_lock a search hop (the Pi's hop
    budget): the burst's grid tried last is still found in its window, and
    the queue is gone once it is. Noise alone: each grid tried once, then
    nothing queued."""
    from data2g.arq.engine import receive_accept
    from data2g.receiver import Receiver
    y, _, p0, cfo = _faded_cpm(2)
    y = np.concatenate([y, np.random.default_rng(1).normal(0, np.std(y[:p0]), 2 * FS)])
    calls, prime = [], cpm.prime_lock
    monkeypatch.setattr(cpm, "prime_lock", lambda g, *a: calls.append(g.name) or prime(g, *a))
    w = (p0 - WIN, p0 + WIN, cfo)
    rcv = Receiver(receive_accept(), cpm_grids=tuple(cpm.GRIDS))
    rcv.expect(["c8r50", "c32r62", "c16r25"], *w)
    ev, per_feed = [], []
    for i in range(0, len(y), 800):
        n = len(calls)
        ev += rcv.feed(y[i:i + 800])
        per_feed.append(len(calls) - n)
    assert [k for k, _ in ev] == ["header", "burst"] and ev[0][1]["start"] == p0
    assert ev[1][1]["rx"]["spec"].name == "fsk16r25-r1/3" and rcv.n_expected == 0
    if not hasattr(rcv, "_n") or rcv._n is None:  # the Python receiver: counted
        assert calls == ["c8r50", "c32r62", "c16r25"] and max(per_feed) == 1
    noise = np.random.default_rng(2).normal(0, np.std(y[:p0]), len(y))
    rcv = Receiver(receive_accept(), cpm_grids=tuple(cpm.GRIDS))
    rcv.expect(["c8r50", "c32r62", "c16r25"], *w)
    assert not _stream(rcv, noise) and rcv.n_expected == 0


def test_policy_hears_primed_controls_as_lost():
    """The outcome model learned blind control losses: a control only a primed
    retry read is reported to the policy as unusable (as the blind decode saw
    it), a blind one as usable."""
    class Recording(RandomPolicy):
        def __init__(self, rng):
            super().__init__(rng, 0.0, ("m22",), 6)
            self.seen = []

        def outcome(self, submode, decoded, sent, usable=None):
            self.seen.append(usable)

        @property
        def want_dup(self):
            return False

    rng = random.Random(4)
    stats = {"mismatch": 0, "primed": 0, "primed_ok": 0, "forged": 0}
    a, b = L.Station(0, RandomPolicy(rng, 0.0, ("m22",), 6), master=True), L.Station(1, Recording(rng))
    a.write(payload(rng, 400, "random"))
    for turn in range(6):
        assert b.handle(PrimeRx(a.build(), rng, 0.0, {}, stats, p_ctl=float(turn % 2), p_known=1.0))
        assert a.handle(FakeRx(b.build(), rng, 0.0, {}, stats))
        b.answered()
        a.answered()
    assert b.policy.seen == [True, False, True, False, True, False] and b.stats["rx_primed"] == 3


class PollPolicy(RandomPolicy):
    """One CPM-like mode, its control alone unless data waits; a fixed reply recommendation."""

    want_dup = False
    reply = 5

    def __init__(self):
        super().__init__(random.Random(0), 0.0, ("c60",))

    def choose(self, station, escalation):
        return "c60", 3 if station.tx.pending() else 1

    def recommend(self, station):
        return 5, 1, self.reply


def poll_after_data(cls, reply_changes):
    """A caller's poll after a data exchange whose reply was lost, its control lost blind:
    -> (burst, hypotheses, whether a primed retry read it)."""
    a = cls(0, PollPolicy(), master=True, nod=True)
    b = cls(1, PollPolicy(), nod=True)

    def rx(burst, lost=False):
        stats = dict(mismatch=0, primed=0, primed_ok=0, forged=0)
        r = PrimeRx(burst, random.Random(1), 0, {}, stats, p_ctl=int(lost), p_known=1)
        r.n_ctl_slots = 1
        return r

    a.build()  # the first burst: lost
    first = a.on_timeout(allow_repeat=False)
    assert b.handle(rx(first))
    reply = b.build()
    b.answered()
    assert a.handle(rx(reply))
    a.write(bytes(range(64)))
    data = a.build()
    assert len(data.slots) > 1 and b.handle(rx(data))
    b.build()  # its reply: lost
    b.answered()
    if reply_changes:
        a.policy.reply = 6
    poll = a.on_timeout(allow_repeat=False)
    assert len(poll.slots) == 1
    r = rx(poll, True)
    hs = b.expect(r)
    assert len(hs) <= L.PRIME_TRIES
    return _burst(poll), hs, bool(b.handle(r))


@pytest.mark.parametrize("reply_changes", [False, True])
def test_poll_after_data_can_be_primed(reply_changes):
    """The callee primes a caller's poll after data whose reply was lost,
    whether T_REPLY stayed unchanged (omitted) or changed."""
    _, hs, read = poll_after_data(L.Station, reply_changes)
    assert read, hs


@pytest.mark.parametrize("reply_changes", [False, True])
def test_cpp_poll_after_data_primes_identically(native, pure, reply_changes):
    assert poll_after_data(native.arq.Station, reply_changes) == poll_after_data(L.Station, reply_changes)


def burst1_omits_reply_under_data(cls, dup):
    """After burst 0 establishes T_REPLY, burst 1 omits T_REPLY unconditionally in
    wire 1.0. Even with unacked data in flight (tx.base != tx.next filling the
    cum/bitmap bank), burst 1 must prime on hypothesis 0."""
    a = cls(0, DataPolicy("fsk16r25-r1/2", dup), master=True, nod=True)
    b = cls(1, DataPolicy("fsk16r25-r1/2", dup), nod=True)
    stats = dict(mismatch=0, primed=0, primed_ok=0, forged=0)

    def rx(burst, lost=False):
        r = PrimeRx(burst, random.Random(1), 0, {}, stats, p_ctl=int(lost), p_known=1)
        r.n_ctl_slots = 1
        return r

    # burst 0: caller establishes T_REPLY; callee replies with unacked data
    b0 = a.build()
    assert b.handle(rx(b0))
    b.write(bytes(range(64)))
    r0 = b.build()
    b.answered()
    assert b.tx.base < b.tx.next and a.handle(rx(r0))
    # burst 1: caller omits T_REPLY (unchanged); fails blind -> callee primes on hyp 0
    b1 = a.build()
    assert F.T_REPLY not in F.Control.unpack([b1.slots[0].payload]).ext
    r1 = rx(b1, lost=True)
    hs = b.expect(r1)
    assert len(hs) <= L.PRIME_TRIES
    assert F.T_REPLY not in F.Control.unpack([hs[0][0]]).ext
    assert b.handle(r1), (dup, hs)
    assert b.stats["rx_primed"] == 1
    return _burst(b1), hs


@pytest.mark.hf_only("its bursts are CPM (one control slot): FM has none")
@pytest.mark.parametrize("dup", [False, True])
def test_burst1_omitted_reply_primes_under_unacked_data(dup):
    burst1_omits_reply_under_data(L.Station, dup)


@pytest.mark.hf_only("its bursts are CPM (one control slot): FM has none")
@pytest.mark.parametrize("dup", [False, True])
def test_cpp_burst1_omitted_reply_primes_identically(native, pure, dup):
    assert burst1_omits_reply_under_data(native.arq.Station, dup) == \
        burst1_omits_reply_under_data(L.Station, dup)


def bare_first_control(cls, mode):
    """A peer's very first ARQ burst with reply=None and want_dup=False (empty ext)
    is still primed."""
    class BarePolicy(BootstrapPolicy):
        def recommend(self, station):
            return M.encode(ROBUST_CONNECT), 1, None

    sender = cls(0, BarePolicy(mode, False), master=True, nod=True)
    receiver = cls(1, BarePolicy(mode, False), master=False, nod=True)
    burst = sender.build()
    assert not F.Control.unpack([s.payload for s in burst.slots]).ext
    stats = dict(mismatch=0, primed=0, primed_ok=0, forged=0)
    rx = PrimeRx(burst, random.Random(1), 0, {}, stats, p_ctl=1, p_known=1)
    rx.n_ctl_slots = 1 if M.is_cpm(M.MODES[mode]) else 0
    hs = receiver.expect(rx)
    assert len(hs) <= L.PRIME_TRIES
    assert receiver.handle(rx), (mode, hs)
    return _burst(burst), hs


@pytest.mark.parametrize("mode", ["ack-4f", pytest.param("fsk16r25-r1/2", marks=pytest.mark.hf_only("CPM: FM has none"))])
def test_bare_first_control_can_be_primed(mode):
    bare_first_control(L.Station, mode)


@pytest.mark.parametrize("mode", ["ack-4f", pytest.param("fsk16r25-r1/2", marks=pytest.mark.hf_only("CPM: FM has none"))])
def test_cpp_bare_first_control_primes_identically(native, pure, mode):
    assert bare_first_control(native.arq.Station, mode) == bare_first_control(L.Station, mode)
