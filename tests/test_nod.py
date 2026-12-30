"""Nods (docs/arq.md §3b): keyed c16r25 sequences standing for a control-only
reply. Detection on audio, and at link level: T_NODS until acted on, nods
only to a peer that sent it, and every nod a listener takes expands to the
control it stands for, both streams arriving whole through lost bursts and
lost nods."""

import random

import numpy as np
import pytest

from data2g.arq import frames as F
from data2g.arq import link as L
from data2g.arq import nod as N

from test_arq import CTL_BYTES, payload


def test_codebook_and_family():
    assert len(set(N.CODEBOOK)) == N.N_MEANINGS <= N.M
    a, b = N.family(1, 0, 2, 3), N.family(1, 1, 2, 3)
    assert a.shape == (N.M, N.L) and (a == N.family(1, 0, 2, 3)).all() and not (a == b).all()
    # splitmix64, as native nod::family (pinned: a change is a wire change)
    assert N.family(0x1234ABCD, 1, 5, 2)[0, :8].tolist() == FAMILY_PIN
    # each score's threshold holds 0.5e-6 false accepts per slot over a wider window: at +-0.15 s, more beyond
    assert N.thr(1) == N.thr(N.THR_POS) == N.THR and N.thr(31) == pytest.approx(41.26, abs=0.01)
    assert N.sq_thr(1) == N.sq_thr(N.THR_POS) == N.SQ_THR and N.sq_thr(31) == pytest.approx(24.38, abs=0.01)


FAMILY_PIN = [11, 12, 1, 8, 2, 11, 7, 3]


def test_detect():
    rng = np.random.default_rng(5)
    fam = N.family(77, 1, 4, 6)
    pad = np.zeros(3000)
    for m in (0, N.N_MEANINGS - 1):
        x = np.concatenate([pad, N.waveform(fam[m]), pad])
        x = x + rng.normal(0, 0.3, len(x))
        got = N.detect(x, 2700, 3300, 0.0, fam)
        assert got is not None and got[0] == m and abs(got[1] - 3000) < N.GRID.T, got
        assert N.detect(x, 2700, 3300, 0.0, N.family(77, 1, 5, 6)) is None  # another turn's family
    # a reserved meaning is no nod
    x = np.concatenate([pad, N.waveform(fam[N.N_MEANINGS]), pad])
    assert N.detect(x, 2700, 3300, 0.0, fam) is None
    for s in range(20):
        assert N.detect(np.random.default_rng(s).normal(size=12000), 2700, 3300, 0.0, fam) is None


@pytest.mark.hf_only("seed-picked hilat-d draws at an HF-calibrated SNR")
def test_detect_on_fast_fading():
    """#400: on hilat-d at 0 dB the coherent score falls under its threshold
    for nods the square law finds with a wide margin. They are accepted on
    the square law's score."""
    from data2g import hfchannel as H
    fam = N.family(77, 1, 4, 6)
    pad = np.zeros(6000)
    for seed in (3, 7, 9):
        x = np.concatenate([pad, N.waveform(fam[3]), pad])
        y = H.apply_channel(x, 0.0, fading_preset=H.ITU_PRESETS["hilat-d"], seed=seed)
        sq, coh, _, n_pos = N._scores(y, 5700, 6300, 0.0, fam)
        assert N._accept(coh, N.thr(n_pos)) is None  # rejected on the coherent score alone
        got = N.detect(y, 5700, 6300, 0.0, fam)
        assert got is not None and got[0] == 3 and got[2] == pytest.approx(sq[3]), got


class FullRx:
    def __init__(self, burst):
        self.burst, self.submode, self.n_cw = burst, burst.submode, len(burst.slots)

    def decode(self, i, mask_id, rv, key):
        s = self.burst.slots[i]
        return s.payload if mask_id == s.mask_id and rv == s.rv else None

    def forget(self, key):
        pass


@pytest.fixture
def nodding(monkeypatch):
    monkeypatch.setattr(L, "NOD", True)


# real mode names (the C++ station looks them up): two CPM, one OFDM; payload bytes, RV cycle
NOD_MODES = {"fsk16r25-r1/2": (40, 4), "fsk8r50-r1/2": (60, 4), "qpsk-r1/2": (22, 4)}
CPM = ("fsk16r25-r1/2", "fsk8r50-r1/2", L.NOD_MODE)


class AskingPolicy(L.Policy):
    """test_arq.RandomPolicy on real mode names, whose recommendation
    moves: a step or two in band 0, now and then a size hint or reply mode
    that differs."""

    def __init__(self, rng, change=0.2, modes=tuple(NOD_MODES), max_cw=6, p_kept=0.1):
        self.rng, self.change, self.modes, self.max_cw = rng, change, modes, max_cw
        self.dup_rng = random.Random(max_cw * 1000 + int(change * 100))
        self.mode = rng.choice(modes)
        self.idx, self.hint, self.reply, self.p_kept = 5, 1, None, p_kept

    def choose(self, station, escalation):
        if escalation:
            return max(self.modes, key=lambda m: NOD_MODES[m][0]), 2
        if self.rng.random() < self.change:
            self.mode = self.rng.choice(self.modes)
        return self.mode, self.rng.randint(1, self.max_cw)

    def payload_bytes(self, m):
        return NOD_MODES[m][0] if m in NOD_MODES else CTL_BYTES

    def ctl_payload_bytes(self, m):
        return CTL_BYTES if m in CPM else NOD_MODES[m][0]

    def max_ctl(self, m):
        return 1 if m in CPM else 4

    @property
    def want_dup(self):
        return self.dup_rng.random() < 0.3

    def rv_cycle(self, m):
        return NOD_MODES[m][1]

    def recommend(self, station):
        if self.rng.random() < 0.3:
            self.idx = min(47, max(0, self.idx + self.rng.choice((-2, -1, 1, 2))))
        if self.rng.random() < self.p_kept:
            self.hint = self.rng.randrange(4)
        if self.rng.random() < self.p_kept:
            self.reply = self.rng.choice((None, 3, 7))
        return self.idx, self.hint, self.reply


def _reply(ext):
    return ext[F.T_REPLY][0] if ext.get(F.T_REPLY) else None


def _ctl(burst):
    return F.Control.unpack([burst.slots[0].payload])


def run(seed, a_nods=True, b_nods=True, max_turns=3000, truth=None, station=None, trace=None):
    """Lockstep, 15% of bursts lost: -> (a, b, nods expanded, nods taken).
    Peer nod capability (nod_peer) comes from CAP_NODS in CONNECT/CONNECT_ACK.
    `truth`: filled with (sender, its bn) -> whether that nod was delivered.
    `station`: the Station class (default link.Station). `trace`: filled
    with (sender, its nod's meaning or None) per burst sent."""
    station = station or L.Station
    rng = random.Random(seed)
    data_a, data_b = payload(rng, 1500, "mixed"), payload(rng, 100, "mixed")
    a = station(0, AskingPolicy(random.Random(seed + 1)), master=True, nod=a_nods, nod_peer=b_nods)
    b = station(1, AskingPolicy(random.Random(seed + 2)), nod=b_nods, nod_peer=a_nods)
    a.write(data_a)
    b.write(data_b)
    got_a, got_b, nods = bytearray(), bytearray(), [0, 0]
    burst, sender = a.build(nod=True), a
    for _ in range(max_turns):
        receiver = b if sender is a else a
        ok = False
        delivered = rng.random() >= 0.15
        if trace is not None:
            trace.append((sender.direction, None if burst.nod is None else burst.nod[0]))
        if truth is not None and burst.nod is not None:
            truth[(sender.direction, sender._latest)] = delivered
        if delivered:
            if burst.nod is not None:
                meaning, fam = burst.nod
                assert fam == receiver.nod_family()
                p = receiver.nod_payload(meaning)
                assert p is not None
                want, have = _ctl(burst), F.Control.unpack([p])
                assert want.core == have.core, (want.core, have.core)
                for t in (F.T_DUPCTL, F.T_CHAT):
                    assert (t in want.ext) == (t in have.ext)
                # T_REPLY is kept unconditionally across bursts: if omitted on a burst
                # whose reply was unchanged, receiver's peer_reply_recommend holds it
                if F.T_REPLY in want.ext:
                    assert _reply(want.ext) == _reply(have.ext)
                else:
                    assert _reply(have.ext) == receiver.peer_reply_recommend
                nods[0] += 1
                ok = receiver.handle(receiver.nod_rx(meaning))
                nods[1] += ok
            else:
                ok = receiver.handle(FullRx(burst))
        got_a += a.read()
        got_b += b.read()
        assert bytes(got_b) == data_a[:len(got_b)] and bytes(got_a) == data_b[:len(got_a)]
        assert a.state != L.FAILED and b.state != L.FAILED, (a.fail_reason, b.fail_reason)
        if got_a == data_b and got_b == data_a and not a.tx.pending() and not b.tx.pending():
            return a, b, nods
        if ok:
            burst, sender = receiver.build(nod=True), receiver
            receiver.answered()
        else:
            burst, sender = a.on_timeout(), a
            assert burst is not None, a.fail_reason
    raise AssertionError("stuck")


@pytest.mark.parametrize("seed", range(6))
def test_nods_stand_for_their_controls(nodding, seed):
    a, b, nods = run(seed)
    assert nods[1] >= 3 and nods[1] == nods[0], nods
    assert a.nod_peer and b.nod_peer


@pytest.mark.python_only("spies on link.Station._nod_fate")
def test_a_nods_fate_is_settled_right(nodding, monkeypatch):
    """#403: each nod's fate, settled on the peer's next decoded burst, is
    the truth (15% of bursts lost: nods, the replies to them, repeats and
    polls in every order), and a lost one holds the sender's nods."""
    truth, verdicts, fate, n, n_lost = {}, [], L.Station._nod_fate, 0, 0

    def spy(st, seq, acted):
        out = st._nod_out
        lost = st.stats["nod_lost"]
        fate(st, seq, acted)
        if out is not None:
            verdicts.append(((st.direction, out[0]), st.stats["nod_lost"] == lost, st._nod_hold))
            if st.stats["nod_lost"] > lost:
                assert st._nod_hold == st._latest + 1 + min(2 ** (st._nod_lost - 1), L.NOD_HOLD_MAX)
    monkeypatch.setattr(L.Station, "_nod_fate", spy)
    for seed in range(12):
        truth.clear()
        verdicts.clear()
        run(seed, truth=truth)
        for k, heard, _ in verdicts:
            assert truth[k] == heard, (seed, k, heard)
        n_lost += sum(not heard for _, heard, _ in verdicts)
        n += len(verdicts)
    assert n > 100 and n_lost > 5, (n, n_lost)


@pytest.mark.python_only("sets link.Station's nod state directly")
def test_nods_held_after_a_lost_one(nodding):
    """A lost nod holds my nods, longer for each lost in a row; a heard one
    ends the run (the master: a skip in the callee's seq counts as heard)."""
    st = L.Station(0, AskingPolicy(random.Random(1)), master=True, nod=True, nod_peer=True)
    st._latest, st.peer_burst = 10, 3
    st._nod_out = (10, 3)
    st._nod_fate(3, 9)  # the peer repeats its burst 3, acting on my 9: lost
    assert (st._nod_lost, st._nod_hold, st.stats["nod_lost"]) == (1, 12, 1)
    st._nod_out = (12, 4)
    st._latest = 12
    st._nod_fate(5, 11)  # acts on my 11, its seq one on: lost again, a longer hold
    assert (st._nod_lost, st._nod_hold) == (2, 15)
    st._nod_out = (15, 5)
    st._latest = 15
    st._nod_fate(7, 16)  # the callee's seq skips one: it had answered the nod
    assert (st._nod_lost, st.stats["nod_heard"]) == (0, 1)


@pytest.mark.parametrize("seed", range(3))
def test_no_nods_to_a_peer_that_never_advertised(nodding, seed):
    """b without nods (--no-nods / no CAP_NODS): a never nods to it; b's own replies stay full."""
    a, b, nods = run(seed, b_nods=False)
    assert nods == [0, 0] and not a.nod_peer and b.nod_peer


def test_a_kept_field_change_goes_in_full(nodding):
    """A control-only reply whose size_hint (or T_REPLY) differs from my
    previous burst's goes in full: a nod would leave the peer's old one."""
    modes = ("fsk16r25-r1/2",)
    a = L.Station(0, AskingPolicy(random.Random(1), 0.0, modes, p_kept=0.0), master=True, nod=True, nod_peer=True)
    b = L.Station(1, AskingPolicy(random.Random(2), 0.0, modes, p_kept=0.0), nod=True, nod_peer=True)
    a.write(payload(random.Random(3), 2000, "mixed"))
    for _ in range(3):  # a's data, b's control-only reply: nods once anchored
        assert b.handle(FullRx(a.build(nod=True)))
        r = b.build(nod=True)
        assert a.handle(FullRx(r))
    assert r.nod is not None
    for field, value in (("hint", 3), ("reply", 7)):
        assert b.handle(FullRx(a.build(nod=True)))
        setattr(b.policy, field, value)
        r = b.build(nod=True)
        assert r.nod is None
        assert a.handle(FullRx(r))
        assert (a.peer_size_hint, a.peer_reply_recommend) == (b.policy.hint, b.policy.reply)
        assert b.handle(FullRx(a.build(nod=True)))  # unchanged again: nods
        r = b.build(nod=True)
        assert r.nod is not None
        assert F.Control.unpack([a.nod_payload(r.nod[0])]).core.size_hint == b.policy.hint
        assert a.handle(a.nod_rx(r.nod[0]))


@pytest.mark.hf_only("HF flat recommendation table and CPM nods")
def test_cross_band_nods_and_bounds(nodding):
    """The flat 0..52 recommendation table has no band fence: cross-band steps
    within +-2 (fsk8r50-r1/2 <-> fsk32r62-r1/2 <-> qpsk-r1/5, and n10-qpsk-r1/5
    <-> n10-qpsk-r1/3) nod directly; steps past the table end are rejected."""
    from data2g.arq import modes as M

    class FixedRecPolicy(AskingPolicy):
        def recommend(self, station):
            return self.idx, self.hint, self.reply

    for src, dst in (("fsk8r50-r1/2", "fsk32r62-r1/2"),
                     ("fsk32r62-r1/2", "qpsk-r1/5"),
                     ("qpsk-r1/5", "fsk32r62-r1/2"),
                     ("fsk32r62-r1/2", "fsk32r62-r2/3"),
                     ("n10-qpsk-r1/5", "n10-qpsk-r1/3")):
        r0, r1 = M.encode(src), M.encode(dst)
        assert (r1 - r0) in N.REPLY_STEPS, (src, dst, r0, r1)
        pa = FixedRecPolicy(random.Random(1), 0.0, ("fsk16r25-r1/2",), p_kept=0.0)
        pb = FixedRecPolicy(random.Random(2), 0.0, ("fsk16r25-r1/2",), p_kept=0.0)
        pb.idx = r0
        a = L.Station(0, pa, master=True, nod=True, nod_peer=True)
        b = L.Station(1, pb, nod=True, nod_peer=True)
        a.write(payload(random.Random(3), 2000, "mixed"))
        for _ in range(3):
            assert b.handle(FullRx(a.build(nod=True)))
            r = b.build(nod=True)
            assert a.handle(FullRx(r))
        assert b.handle(FullRx(a.build(nod=True)))
        pb.idx = r1
        r = b.build(nod=True)
        assert r.nod is not None, (src, dst, r0, r1)
        p = a.nod_payload(r.nod[0])
        assert p is not None and F.Control.unpack([p]).core.recommend == r1
        assert a.handle(a.nod_rx(r.nod[0])) and a.peer_recommend == r1

    # single carrier on both sides: its slowest modes sit next to the CPM floor's fastest (modes.SINGLE_TABLES)
    if M.SINGLE:
        for src, dst in (("fsk32r62-r2/3", "sc24-4-r1/6"), ("sc24-4-r1/12", "fsk32r62-r1/2")):
            pb = FixedRecPolicy(random.Random(2), 0.0, ("fsk16r25-r1/2",), p_kept=0.0)
            pb.idx = M.encode(src)
            a = L.Station(0, FixedRecPolicy(random.Random(1), 0.0, ("fsk16r25-r1/2",), p_kept=0.0), master=True, nod=True,
                          nod_peer=True, single=True)
            b = L.Station(1, pb, nod=True, nod_peer=True, single=True)
            a.write(payload(random.Random(3), 2000, "mixed"))
            for _ in range(3):
                assert b.handle(FullRx(a.build(nod=True)))
                assert a.handle(FullRx(b.build(nod=True)))
            assert b.handle(FullRx(a.build(nod=True)))
            pb.idx = M.encode(dst)
            r = b.build(nod=True)
            assert r.nod is not None and a.handle(a.nod_rx(r.nod[0])) and M.decode(a.peer_recommend) == dst, (src, dst)

    # Out-of-table step (+1 past the last valid HF mode in the core word) is rejected by nod_payload
    pa = FixedRecPolicy(random.Random(1), 0.0, ("fsk16r25-r1/2",), p_kept=0.0)
    pb = FixedRecPolicy(random.Random(2), 0.0, ("fsk16r25-r1/2",), p_kept=0.0)
    pb.idx = max(r for r in map(M.encode, M.SELECTABLE) if r < M.REC_EXT)
    a = L.Station(0, pa, master=True, nod=True, nod_peer=True)
    b = L.Station(1, pb, nod=True, nod_peer=True)
    a.write(payload(random.Random(3), 2000, "mixed"))
    for _ in range(2):
        assert b.handle(FullRx(a.build(nod=True)))
        assert a.handle(FullRx(b.build(nod=True)))
    assert a.nod_payload(N.INDEX[("unchanged", 1, 0)]) is None


def test_cpp_holds_nods_as_python(nodding, native, pure):
    """#403: the C++ Station settles nods and holds them as Python's: the same
    nod (or none) on every burst of a lossy exchange, the same fate counts."""
    held = 0
    for seed in range(8):
        tp, tc = [], []
        ap, bp, _ = run(seed, trace=tp)
        ac, bc, _ = run(seed, station=native.arq.Station, trace=tc)
        assert tp == tc, seed
        for p, c in ((ap, ac), (bp, bc)):
            assert (p.stats["nod_lost"], p.stats["nod_heard"]) == (c.stats["nod_lost"], c.stats["nod_heard"]), seed
            held += p.stats["nod_lost"]
    assert held > 5


def test_cpp_detects_as_python(native, reference):
    """The C++ family is the Python one, and its detector decides the same
    (meaning and start; the score to rounding) on clean, weak and absent nods."""
    from data2g import hfchannel as H
    family, detect = reference(N, "family"), reference(N, "detect")
    for key in ((0x1234ABCD, 1, 5, 2), (7, 0, 0, 7)):
        assert (np.asarray(native.arq.nod_family(*key)) == family(*key)).all()
    fam = family(77, 1, 4, 6)
    rng = np.random.default_rng(9)
    pad = np.zeros(6000)
    hits = 0
    for trial in range(24):
        m = trial % N.M  # reserved meanings too
        x = np.concatenate([pad, N.waveform(fam[m]) if trial % 6 else np.zeros(N.span()), pad])
        if trial % 4 == 3:  # fast fading: accepted on the square law's score alone (#400)
            x = H.apply_channel(x, 0.0, fading_preset=H.ITU_PRESETS["hilat-d"], seed=trial)
        else:
            x = x + rng.normal(0, [0.3, 1.5, 2.5][trial % 3], len(x))
        lo, hi = (5700, 6300) if trial % 2 else (1200, 10800)  # +-0.6 s: nod.thr raised
        want, got = detect(x, lo, hi, 1.5, fam), native.arq.nod_detect(x, lo, hi, 1.5, fam)
        assert (want is None) == (got is None), (trial, want, got)
        if want is not None:
            hits += 1
            assert want[:2] == tuple(got[:2]) and abs(want[2] - got[2]) < 1e-6 * max(1.0, abs(want[2])), (want, got)
    assert hits >= 6
