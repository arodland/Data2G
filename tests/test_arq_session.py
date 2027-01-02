"""ARQ sessions on a simulated clock: connect, transfer both ways,
disconnect, with loss and dead links. Invariants: delivered bytes are
always an exact prefix, the two stations never key over each other, and
every run ends (docs/arq.md §6, §7, §10)."""

import random

import pytest

from data2g.arq import frames as F
from data2g.arq import link as L
from data2g.arq import session as S

from test_arq import MODES, FakeRx
from conftest import cpm_rx

PTT_S, HEADER_S, DECODE_S = 0.1, 0.25, 0.2


class Policy(L.Policy):
    def __init__(self, rng, change=0.1):
        self.rng, self.change, self.mode = rng, change, "m22"

    def choose(self, station, escalation):
        if escalation:
            return "m46", 2
        if self.rng.random() < self.change:
            self.mode = self.rng.choice(list(MODES))
        return self.mode, self.rng.randint(1, 12)

    def payload_bytes(self, m):
        return MODES[m][0]

    def rv_cycle(self, m):
        return MODES[m][1]

    def connect_mode(self, cap, tries=0, last=False):
        return "m46"  # a connect frame (28 B) in one control codeword

    def airtime(self, m, n_cw, dup=False):
        return 0.4 + 0.12 * n_cw


def run(seed, p_burst=0.0, p_cw=0.0, n_a=2000, n_b=800, die_at=None, horizon=3000.0, ack_loss_first=0,
        b_write_at=None, chat=False, disc_at=None, disc_by="a"):
    """`b_write_at`: the callee writes its data then (idle by then) instead
    of up front; `ack_loss_first` then loses its first bursts from then on.
    `disc_by` ("a" or "b") disconnects once all data is in, not before `disc_at`."""
    rng = random.Random(seed)
    a = S.Session("W1AW", Policy(random.Random(seed + 1)), rng=random.Random(seed + 2))
    b = S.Session("K2XYZ-7", Policy(random.Random(seed + 3)), rng=random.Random(seed + 4))
    data_a = bytes(rng.randrange(256) for _ in range(n_a))
    data_b = bytes(rng.randrange(256) for _ in range(n_b))
    a.set_chat(chat)
    b.set_chat(chat)
    b.listen()
    a.write(data_a)
    if b_write_at is None:
        b.write(data_b)
    a.connect("K2XYZ-7", 2, 0.0)
    stores = {id(a): {}, id(b): {}}
    stats = {"mismatch": 0, "collisions": 0, "bursts": 0}
    air = []  # (start, end, sender) of every transmission
    events = []  # (time, kind, target, payload)
    # as data2g.arq.engine: no poll (nothing built) while the other's burst is
    # on air or pending decode; a burst built earlier and deferred past it
    # could act on a stale ACK
    held = {id(a): set(), id(b): set()}
    got_a, got_b = bytearray(), bytearray()
    disconnect_asked = False
    t = 0.0
    lost_first = ack_loss_first
    while t < horizon:
        if b_write_at is not None and t >= b_write_at and stats.get("b_written") is None:
            b.write(data_b)
            stats["b_written"] = t
        for me, other in ((a, b), (b, a)):
            if held[id(me)]:
                continue
            burst = me.poll(t)
            if burst is None:
                continue
            start = t + PTT_S
            busy_until = max([e for s, e, who in air[-4:] if who is other and e > start], default=None)
            if busy_until is not None:  # listen before talk: defer past their carrier
                start = busy_until + 0.05
            end = start + me.policy.airtime(burst.submode, len(burst.slots))
            if any(s < end and start < e for s, e, _ in air[-4:]):
                stats["collisions"] += 1
            air.append((start, end, me))
            held[id(other)].add(id(burst))
            stats["bursts"] += 1
            events.append((end, "txend", me, burst))
            lost = (die_at is not None and start >= die_at) or rng.random() < p_burst
            if me is b and lost_first > 0 and start >= (b_write_at or 0.0):
                lost, lost_first = True, lost_first - 1
            if not lost:
                events.append((start + HEADER_S, "header", other, burst))
                events.append((end + DECODE_S, "rx", other, burst))
        got_a += a.read()
        got_b += b.read()
        if got_a == data_b and "b_done" not in stats and stats.get("b_written") is not None:
            stats["b_done"] = t
        assert bytes(got_b) == data_a[:len(got_b)]
        assert bytes(got_a) == data_b[:len(got_a)]
        if got_a == data_b and got_b == data_a and not disconnect_asked and t >= (disc_at or 0.0):
            (a if disc_by == "a" else b).disconnect()
            disconnect_asked = True
        if a.state == S.CLOSED and b.state == S.CLOSED and not events and a._out is None and b._out is None:
            break
        nxt = [e[0] for e in events] + [x for x in (s.next_event() for s in (a, b) if not held[id(s)]) if x is not None]
        if b_write_at is not None and stats.get("b_written") is None:
            nxt.append(b_write_at)
        if disc_at is not None and not disconnect_asked:
            nxt.append(disc_at)
        if not nxt:
            break
        t = max(t, min(nxt))
        due = sorted([e for e in events if e[0] <= t], key=lambda e: e[0])
        events = [e for e in events if e[0] > t]
        for when, kind, who, burst in due:
            if kind == "txend":
                who.on_tx_end(burst, when)
                if not any(e[1] == "rx" and e[3] is burst for e in events):
                    held[id(a)].discard(id(burst))  # lost: nothing to wait for
                    held[id(b)].discard(id(burst))
            elif kind == "header":
                who.on_header(burst.submode, len(burst.slots), when)
            else:
                who.on_rx(FakeRx(burst, rng, p_cw, stores[id(who)], stats), when)
                held[id(who)].discard(id(burst))
    return dict(a=a, b=b, got_a=bytes(got_a), got_b=bytes(got_b), data_a=data_a, data_b=data_b, t=t, **stats)


@pytest.mark.parametrize("seed", range(20))
def test_connect_transfer_disconnect(seed):
    p_burst = [0.0, 0.05, 0.15, 0.25][seed % 4]
    p_cw = [0.0, 0.1, 0.2][seed % 3]
    r = run(seed, p_burst, p_cw)
    assert r["collisions"] == 0 and r["mismatch"] == 0
    assert r["got_b"] == r["data_a"] and r["got_a"] == r["data_b"], (r["a"].close_reason, r["b"].close_reason)
    assert r["a"].state == S.CLOSED
    assert r["a"].events[0] == "CONNECTED K2XYZ-7" and r["b"].events[0] == "CONNECTED W1AW"


def test_lost_connect_ack_is_repeated():
    r = run(7, ack_loss_first=2)
    assert r["got_b"] == r["data_a"] and r["got_a"] == r["data_b"]


def test_redial_replaces_a_dead_callee_session():
    """The caller lost my CONNECT_ACK, gave up and dialed again (a new
    nonce): I drop the session it abandoned and answer the new one, instead
    of ignoring it until link lost (on air, recordings/20261002-232711)."""
    def heard(burst):
        return FakeRx(burst, random.Random(0), 0.0, {}, {"mismatch": 0})

    b = S.Session("K2XYZ", Policy(random.Random(3)), rng=random.Random(4))
    b.listen()
    a1 = S.Session("W1AW", Policy(random.Random(1)), rng=random.Random(2))
    a1.connect("K2XYZ", 2, 0.0)
    b.on_rx(heard(a1.poll(0.0)), 1.0)
    assert b.state == S.CONNECTED and b.poll(1.0) is not None  # its CONNECT_ACK, lost
    a2 = S.Session("W1AW", Policy(random.Random(5)), rng=random.Random(6))
    a2.connect("K2XYZ", 2, 40.0)
    assert a2._nonce != a1._nonce
    b.on_rx(heard(a2.poll(40.0)), 41.0)
    ack = b.poll(41.0)
    assert ack is not None and b.events[-2:] == ["DISCONNECTED PEER_RECONNECTED", "CONNECTED W1AW"]
    a2.on_rx(heard(ack), 42.0)
    assert a2.state == S.CONNECTED and a2.station.key == b.station.key


def test_own_cap_bounds_every_answer():
    """A BW500 station's answers to a wider CONNECT are 500 Hz: the refusal and
    the CONNECT_ACK, which says the cap. A caller's redial is answered by the
    station's own cap, not the one of the session it replaces."""
    from data2g.arq import modes as M
    from data2g.arq import policy as G
    from test_tx_const_env import FullRx

    def dial(cap, t, seed):
        a = S.Session("W1AW", G.GearShifter(), rng=random.Random(seed))
        a.connect("K2XYZ", cap, t)
        return a, FullRx(a.poll(t))

    def width(burst):
        return M.width_hz(M.MODES[burst.submode])

    b = S.Session("K2XYZ", G.GearShifter(), rng=random.Random(4))
    b.cap = b.own_cap = 0
    a, conn = dial(2, 0.0, 1)
    b.on_rx(conn, 1.0)  # not listening
    nak = b.poll(1.0)
    assert width(nak) <= 500
    a.on_rx(FullRx(nak), 2.0)
    assert a.state == S.CLOSED and a.close_reason == "NOT_LISTENING"

    b = S.Session("K2XYZ", G.GearShifter(), rng=random.Random(5))
    b.cap = b.own_cap = 0
    b.listen()
    a, conn = dial(2, 0.0, 2)
    b.on_rx(conn, 1.0)
    ack = b.poll(1.0)
    assert width(ack) <= 500
    a.on_rx(FullRx(ack), 2.0)
    assert a.state == b.state == S.CONNECTED and a.cap == b.cap == a.station.cap == b.station.cap == 0

    b.own_cap = 2  # BW2300 during the session
    assert b.cap == 0
    a, conn = dial(2, 40.0, 3)
    b.on_rx(conn, 41.0)
    assert b.state == S.CONNECTED and b.cap == 2


@pytest.mark.parametrize("seed", range(5))
def test_dead_link_closes_both_within_bound(seed):
    r = run(50 + seed, n_a=50000, die_at=20.0)
    assert r["a"].state == S.CLOSED and r["b"].state == S.CLOSED
    assert "LINK" in r["a"].close_reason and "LINK" in r["b"].close_reason
    assert r["t"] <= 20.0 + S.LINK_LOST_S + 5
    assert r["collisions"] == 0


def test_connect_retries_in_the_robust_mode_and_is_answered_in_it():
    """A lost CONNECT is retried in ROBUST_CONNECT; the callee answers in
    the mode the CONNECT came in (MPP -4 dB: 9 of 12 loss-study sessions
    never connected when every try went in qpsk-r1/5)."""
    from data2g.arq import policy as G

    class Good(G.GearShifter):  # recommends a real data mode, not the fallback's 4 B
        def recommend(self, station):
            return G.encode("qpsk-r1/2"), 1, G.encode("qpsk-r1/2")

    a = S.Session("W1AW", Good(), rng=random.Random(1))
    b = S.Session("K2XYZ", Good(), rng=random.Random(2))
    b.listen()
    a.connect("K2XYZ", 2, 0.0)
    first = a.poll(0.0)
    assert first.submode == G.CONNECT[2]
    a.on_tx_end(first, 2.0)  # lost: nobody hears it
    t, retry = 2.0, None
    while retry is None and t < 60:
        t = max(t + 0.1, a.next_event() or t)
        retry = a.poll(t)
    assert retry is not None and retry.submode == G.ROBUST_CONNECT
    a.on_tx_end(retry, t + 4.2)
    b.on_rx(FakeRx(retry, random.Random(3), 0.0, {}, {"mismatch": 0}), t + 4.5)
    ack = b.poll(t + 4.5)
    assert b.state == S.CONNECTED and ack.submode == G.ROBUST_CONNECT


def test_connect_retries_end_in_the_fast_fading_robust_mode():
    """Nothing is measured before a session: the retries go in
    ROBUST_CONNECT (three, their soft bits adding), then two in ROBUST_WIDE
    (RRRWW), whose wider 50 Hz bins survive fast fading and extreme Doppler
    (hilat-d -16 dB: 0.82 vs 0.20; 60 Hz / 7 ms -12 dB: 0.97 vs 0.00).
    One mode on FM."""
    from data2g.arq import policy as G

    g = G.GearShifter()
    want = [G.CONNECT[2], *G.ROBUST_CONNECTS]
    assert len(want) == S.CONNECT_TRIES and [g.connect_mode(2, k) for k in range(S.CONNECT_TRIES)] == want
    assert g.connect_mode(2, 12) == G.ROBUST_WIDE  # a host's RETRIES past the default
    # a host's RETRIES under the default: the last try in ROBUST_WIDE, unless it is the only retry
    for n in range(2, S.CONNECT_TRIES + 1):
        got = [g.connect_mode(2, k, last=k == n - 1) for k in range(n)]
        exp = [G.ROBUST_CONNECT] if n == 2 else list(G.ROBUST_CONNECTS[:n - 2]) + [G.ROBUST_WIDE]
        assert got[1:] == exp
    assert g.connect_mode(2, 1) == g.connect_mode(2, 1, last=False) == G.ROBUST_CONNECT
    a = S.Session("W1AW", g, rng=random.Random(1))
    a.connect("K2XYZ", 2, 0.0)
    t, sent = 0.0, []
    while a.state == S.CONNECTING and t < 300:
        burst = a.poll(t)
        if burst is not None:
            sent.append(burst.submode)
            a.on_tx_end(burst, t + 4.2)  # lost: nobody hears it
        t = max(t + 0.1, a.next_event() or t)
    assert sent == want and a.state == S.CLOSED


def _rx(burst):
    return FakeRx(burst, random.Random(3), 0.0, {}, {"mismatch": 0})


@pytest.mark.parametrize("first_try_heard,ack", [(True, None), (False, None), (False, (-9.0, 1.0)), (False, (3.0, 12.0)),
                                                 (False, (3.0, 1.0)), (False, (-6.0, 2.0))])
def test_a_session_connected_in_the_robust_mode_starts_at_the_robust_floor(first_try_heard, ack):
    """The cap's connect mode was not answered and the retry's was. If the
    caller reads its CONNECT_ACK as a weak or fast path (`ack`: its snr_est
    and spread_est; None: not measured), it starts at the top of the
    escalation floor and its first burst is a robust control-only one, not
    the OFDM fallback (which took two timeouts, ~15 s, to give way to the
    robust mode); the callee takes the floor when that burst arrives. Read
    as a good path (the first CONNECT lost to QRM, or to a callee that was
    scanning), both start at the bottom, as a session made by the first try
    does."""
    from data2g.arq import link as L, policy as G
    from test_arq_policy import measured

    a = S.Session("W1AW", G.GearShifter(), rng=random.Random(1))
    b = S.Session("K2XYZ", G.GearShifter(), rng=random.Random(2))
    b.listen()
    a.write(b"x" * 64)
    a.connect("K2XYZ", 2, 0.0)
    burst, t = a.poll(0.0), 2.0
    assert burst.submode == G.CONNECT[2]
    a.on_tx_end(burst, t)
    if not first_try_heard:  # lost: the retry goes in the robust mode
        burst = None
        while burst is None and t < 60:
            t = max(t + 0.1, a.next_event() or t)
            burst = a.poll(t)
        assert burst.submode == G.ROBUST_CONNECT
        t += 5.0
        a.on_tx_end(burst, t)
    b.policy.observe(measured(-9.0, 12.0), burst.submode, t + 0.3)  # the callee's own reading decides nothing
    b.on_rx(_rx(burst), t + 0.3)
    reply = b.poll(t + 0.3)
    assert b.state == S.CONNECTED and reply.submode == burst.submode
    b.on_tx_end(reply, t + 5.3)
    if ack is not None:
        a.policy.observe(measured(*ack), reply.submode, t + 5.6)
    a.on_rx(_rx(reply), t + 5.6)
    assert a.state == S.CONNECTED
    robust = not first_try_heard and (ack is None or ack[0] < G.ROBUST_START_SNR_DB or ack[1] >= G.ROBUST_START_SPREAD_HZ)
    assert robust == (not first_try_heard and ack not in ((3.0, 1.0), (-6.0, 2.0)))
    floor = L.MAX_ESCALATION if robust else 0
    assert (a.station.esc_floor, b.station.esc_floor) == (floor, 0)  # the callee: not yet
    assert (a.policy.start_bound, b.policy.start_bound) == (robust, False)  # the caller's first data request is bounded
    mine = a.poll(t + 5.6)
    if robust:
        assert mine.submode == (G.ROBUST_FAST if ack and ack[1] >= G.ROBUST_FAST_SPREAD_HZ else G.ROBUST_CONNECT)
        assert len(mine.slots) == 1
    else:
        assert mine.submode == G.FALLBACK[2]
    a.on_tx_end(mine, t + 8.0)
    b.on_rx(_rx(mine), t + 8.3)
    assert b.station.esc_floor == floor  # as the caller started


def test_callee_follows_when_its_first_connect_ack_was_lost():
    """The callee answered the first CONNECT (the cap's mode) and that ACK
    was lost; the caller retries in the robust mode and starts on the
    robust ACK it then hears. The callee, connected since the first try,
    follows the caller's first burst all the same: left at the bottom it
    answered in the OFDM fallback, which a caller at the robust floor on
    such a path does not read."""
    from data2g.arq import link as L, policy as G
    from test_arq_policy import measured

    a = S.Session("W1AW", G.GearShifter(), rng=random.Random(1))
    b = S.Session("K2XYZ", G.GearShifter(), rng=random.Random(2))
    b.listen()
    a.write(b"x" * 64)
    a.connect("K2XYZ", 2, 0.0)
    first = a.poll(0.0)
    a.on_tx_end(first, 2.0)
    b.on_rx(_rx(first), 2.3)
    lost = b.poll(2.3)  # the callee's ACK in the cap's mode: not heard
    assert b.state == S.CONNECTED and lost.submode == G.CONNECT[2]
    b.on_tx_end(lost, 4.5)
    burst, t = None, 4.5
    while burst is None and t < 60:
        t = max(t + 0.1, a.next_event() or t)
        burst = a.poll(t)
    assert burst.submode == G.ROBUST_CONNECT
    a.on_tx_end(burst, t + 5.0)
    b.on_rx(_rx(burst), t + 5.3)
    again = b.poll(t + 5.3)
    assert again.submode == G.ROBUST_CONNECT
    b.on_tx_end(again, t + 10.3)
    a.policy.observe(measured(-9.0, 1.0), again.submode, t + 10.6)
    a.on_rx(_rx(again), t + 10.6)
    assert a.state == S.CONNECTED and (a.station.esc_floor, b.station.esc_floor) == (L.MAX_ESCALATION, 0)
    mine = a.poll(t + 10.6)
    assert mine.submode == G.ROBUST_CONNECT
    a.on_tx_end(mine, t + 15.6)
    b.on_rx(_rx(mine), t + 15.9)
    assert b.station.esc_floor == L.MAX_ESCALATION  # as the caller started


def test_a_policy_with_no_opinion_starts_neither_side_robust():
    """link.Policy's defaults agree: weak_path() False and robust() False,
    so a policy that overrides neither starts both stations at the bottom
    (weak_path() True with robust() False started the caller alone)."""
    from data2g.arq import link as L

    p = Policy(random.Random(1))
    assert p.weak_path() is False and p.robust(p.connect_mode(2, 1)) is False


def test_robust_start_counts_any_retry_mode():
    """A policy may change mode among its connect retries (a last try in
    ROBUST_FAST, say). A session made by such a later try starts at the
    robust floor as one made by the first retry does: its mode is a robust
    one and not the cap's connect mode, whichever try sent it."""
    from data2g.arq import link as L, policy as G

    class LastTryFast(G.GearShifter):
        def connect_mode(self, cap, tries=0, *a, **kw):  # whatever more the interface passes (a last-try flag)
            return G.ROBUST_FAST if tries >= 2 else super().connect_mode(cap, tries, *a, **kw)

    if G.ROBUST_FAST == G.ROBUST_CONNECT:
        pytest.skip("one robust mode on this profile")
    a = S.Session("W1AW", LastTryFast(), rng=random.Random(1))
    b = S.Session("K2XYZ", LastTryFast(), rng=random.Random(2))
    b.listen()
    a.write(b"x" * 64)
    a.connect("K2XYZ", 2, 0.0)
    t, sent = 0.0, []
    while len(sent) < 3 and t < 120:  # the first try and the first retry are lost
        burst = a.poll(t)
        if burst is not None:
            sent.append(burst.submode)
            t += 5.0
            a.on_tx_end(burst, t)
        t = max(t + 0.1, a.next_event() or t)
    assert sent == [G.CONNECT[2], G.ROBUST_CONNECT, G.ROBUST_FAST]
    b.on_rx(_rx(burst), t)
    reply = b.poll(t)
    assert b.state == S.CONNECTED and reply.submode == G.ROBUST_FAST
    b.on_tx_end(reply, t + 4.0)
    a.on_rx(_rx(reply), t + 4.3)  # nothing measured: a weak path
    assert a.state == S.CONNECTED and (a.station.esc_floor, b.station.esc_floor) == (L.MAX_ESCALATION, 0)
    mine = a.poll(t + 4.3)
    assert mine.submode in G.ROBUST_MODES and len(mine.slots) == 1
    a.on_tx_end(mine, t + 8.0)
    b.on_rx(_rx(mine), t + 8.3)
    assert b.station.esc_floor == L.MAX_ESCALATION  # as the caller started


@pytest.mark.parametrize("when", ["before", "between"])
def test_disconnect_drops_a_connect_not_yet_on_air(when):
    """DISCONNECT with no CONNECT on air ends the dial at the next poll, with
    nothing sent (#215: BPQ32 sends ABORT 30 s after its DISCONNECT)."""
    from data2g.arq import policy as G

    a = S.Session("W1AW", G.GearShifter(), rng=random.Random(1))
    a.connect("K2XYZ", 2, 0.0)
    t = 0.0
    if when == "between":
        a.on_tx_end(a.poll(0.0), 2.0)
        t = a.next_event()
        assert a.poll(t) is None and a.state == S.CONNECTING  # no answer: a retry is queued
    a.disconnect()
    assert a.poll(t + 0.1) is None
    assert a.state == S.CLOSED and a.events == ["DISCONNECTED CLIENT unconfirmed"]
    assert a.next_event() is None


def test_disconnect_lets_the_connect_on_air_finish_then_stops():
    """The CONNECT on air has its reply window run, and no retry follows."""
    from data2g.arq import policy as G

    a = S.Session("W1AW", G.GearShifter(), rng=random.Random(1))
    a.connect("K2XYZ", 2, 0.0)
    first = a.poll(0.0)
    a.disconnect()  # keyed, not yet ended
    assert a.state == S.CONNECTING and not a.events
    a.on_tx_end(first, 2.0)
    t = a.next_event()
    assert t > 2.0 and a.poll(t) is None
    assert a.state == S.CLOSED and a.events == ["DISCONNECTED CLIENT unconfirmed"]
    assert a.poll(t + 60.0) is None


def test_a_callee_that_answers_a_given_up_dial_gets_the_disc_next():
    from data2g.arq import policy as G

    a = S.Session("W1AW", G.GearShifter(), rng=random.Random(1))
    b = S.Session("K2XYZ", G.GearShifter(), rng=random.Random(2))
    b.listen()
    a.connect("K2XYZ", 2, 0.0)
    first = a.poll(0.0)
    a.disconnect()
    a.on_tx_end(first, 2.0)
    b.on_rx(_rx(first), 2.2)
    ack = b.poll(2.2)
    b.on_tx_end(ack, 3.0)
    a.on_rx(_rx(ack), 3.2)
    assert a.state == S.DISCONNECTING and a.events == ["CONNECTED K2XYZ"]
    disc = a.poll(3.2)
    b.on_rx(_rx(disc), 4.0)
    assert b.state == S.CLOSED and b.events == ["CONNECTED W1AW", "DISCONNECTED PEER"]


def test_disconnect_with_a_refusal_queued_still_waits_for_the_answer():
    """A NAK to a third station in _out is not a CONNECT to drop: it goes,
    and the CONNECT on air keeps its reply window."""
    from data2g.arq import policy as G

    a = S.Session("W1AW", G.GearShifter(), rng=random.Random(1))
    b = S.Session("K2XYZ", G.GearShifter(), rng=random.Random(2))
    c = S.Session("N0CALL", G.GearShifter(), rng=random.Random(3))
    b.listen()
    a.connect("K2XYZ", 2, 0.0)
    first = a.poll(0.0)
    a.on_tx_end(first, 2.0)
    c.connect("W1AW", 2, 2.1)
    a.on_rx(_rx(c.poll(2.1)), 2.5)
    nak = a._out
    a.disconnect()
    assert a.poll(2.6) is nak and a.state == S.CONNECTING
    a.on_tx_end(nak, 3.0)
    b.on_rx(_rx(first), 2.2)
    a.on_rx(_rx(b.poll(3.2)), 3.4)
    assert a.state == S.DISCONNECTING and a.events == ["CONNECTED K2XYZ"]


def test_a_refusal_sent_leaves_the_reply_timer_alone():
    """A NAK BUSY sent while dialing is not the session's burst: its end
    arms nothing. on_tx_end knows it by identity, so the burst handed back
    must be the one poll gave (the native binding once rebuilt it)."""
    from data2g.arq import policy as G

    a = S.Session("W1AW", G.GearShifter(), rng=random.Random(1))
    c = S.Session("N0CALL", G.GearShifter(), rng=random.Random(2))
    a.connect("K2XYZ", 2, 0.0)
    a.on_tx_end(a.poll(0.0), 2.0)
    deadline = a.next_event()
    c.connect("W1AW", 2, 2.1)
    a.on_rx(FakeRx(c.poll(2.1), random.Random(3), 0.0, {}, {"mismatch": 0}), 2.5)
    nak = a._out
    assert nak is not None and a.poll(2.5) is nak
    a.on_tx_end(nak, 3.0)
    assert a.next_event() == deadline


def test_callee_breaks_idle():
    """Data the callee writes on an idle link goes in its own wake burst, not
    at the caller's next keepalive (KEEPALIVE_S[0] or more away)."""
    r = run(3, n_a=200, n_b=40, b_write_at=120.0)
    assert r["got_a"] == r["data_b"] and r["collisions"] == 0
    assert r["b_done"] - r["b_written"] < S.KEEPALIVE_S[0] - 5


@pytest.mark.parametrize("by", ["a", "b"])
def test_disconnect_breaks_idle(by):
    """Either side's DISCONNECT on an idle link goes out at once (the
    callee's as a wake), not at the caller's next keepalive (up to ~32 s
    late at these times before)."""
    for at in range(100, 160, 4):
        r = run(3, n_a=200, n_b=40, disc_at=at, disc_by=by)
        assert r["a"].state == S.CLOSED and r["b"].state == S.CLOSED and r["collisions"] == 0
        assert r["a"].close_reason.startswith(("CLIENT", "PEER")) and r["b"].close_reason.startswith(("CLIENT", "PEER"))
        assert r["t"] - at < 8, at


def _keyed(monkeypatch, call, **kw):
    """(run(3, n_a=200, n_b=40, **kw), the times `call` keyed a burst)."""
    sent, poll = [], S.Session.poll

    def logged(self, now):
        b = poll(self, now)
        if b is not None and self.call == call:
            sent.append(now)
        return b
    monkeypatch.setattr(S.Session, "poll", logged)
    r = run(3, n_a=200, n_b=40, **kw)
    monkeypatch.undo()
    return r, sent


@pytest.mark.parametrize("dt", [0.3, 1.4, 2.0])
def test_disconnect_while_a_keepalive_is_out_sends_a_disc(dt, monkeypatch):
    """#439: the caller's host says DISCONNECT while its idle poll is on air
    and the callee is gone. The timeout brings DISC tries, and the close is
    the host's (CLIENT unconfirmed) within the DISC budget, not poll retries
    until LINK_LOST (60+ s)."""
    ka = next(t for t in _keyed(monkeypatch, "W1AW", disc_at=1e9, horizon=150.0)[1] if t > 100.0)
    r = run(3, n_a=200, n_b=40, die_at=ka - 0.01, disc_at=ka + dt, horizon=ka + 200)
    assert r["a"].close_reason == "CLIENT unconfirmed"


@pytest.mark.parametrize("after", [0.2, 1.0, 2.5])
def test_a_callee_disconnect_after_the_callers_data_ended_goes_at_once(after, monkeypatch):
    """#439: the callee's host says DISCONNECT soon after its reply to the
    caller's last data (a BBS after the user's B). The caller said its data
    ended and has nothing to answer, so the DISC keys a guard past that
    reply, not at a wake ~5 s on: LinBPQ ABORTs 3 s after DISCONNECT."""
    _, a_sent = _keyed(monkeypatch, "W1AW", disc_at=1e9, horizon=60.0)
    _, b_sent = _keyed(monkeypatch, "K2XYZ-7", disc_at=1e9, horizon=60.0)
    last = max(t for t in b_sent if t < a_sent[-1])  # a callee reply, the caller idling after it
    at = last + after
    assert not any(last < t <= at + 3 for t in a_sent)  # (the caller's keepalive is not involved)
    r, b_disc = _keyed(monkeypatch, "K2XYZ-7", disc_at=at, disc_by="b")
    disc = next(t for t in b_disc if t > at - 1e-9)
    # keyed at most the reply's airtime (here under 2 s) and the guard past
    # it, not a whole wake wait (peer turn + REPLY_START_S + guard + jitter)
    assert disc - last < 2.0 + S.WAKE_GUARD_S < 1.0 + S.REPLY_START_S + S.WAKE_GUARD_S
    assert r["b"].close_reason == "CLIENT" and r["a"].close_reason == "PEER" and r["collisions"] == 0


def test_an_aborted_session_answers_only_its_peers_disc():
    """#439: ABORT closes at once and sends nothing, but answer_disc() still
    takes a DISC from the peer under the session's key and queues its
    DISC_ACK, which closes the caller as acknowledged. Any other burst of
    the peer's is left alone."""
    r = run(3, n_a=200, n_b=40, disc_at=1e9, horizon=40.0)
    a, b = r["a"], r["b"]
    assert a.state == b.state == S.CONNECTED
    rng, stats = random.Random(0), {"mismatch": 0}
    t = a.next_event()
    keepalive = a.poll(t)
    b.abort()
    assert b.state == S.CLOSED and b.close_reason == "ABORT" and b.poll(t) is None
    assert not b.answer_disc(FakeRx(keepalive, rng, 0.0, {}, stats), t + 1.0)
    a.disconnect()
    a.on_tx_end(keepalive, t + 1.0)
    disc = a.poll(a.next_event())  # unanswered: a DISC
    assert a.state == S.DISCONNECTING and disc is not None
    assert b.answer_disc(FakeRx(disc, rng, 0.0, {}, stats), t + 61.0)
    ack = b.poll(t + 61.0)
    assert ack is not None
    a.on_rx(FakeRx(ack, rng, 0.0, {}, stats), t + 62.0)
    assert a.state == S.CLOSED and a.close_reason == "CLIENT"


@pytest.mark.parametrize("lost", [1, 2, 3])
def test_lost_wake_is_recovered(lost):
    """Lost wakes (the repeat too, with 2 or more): the caller's keepalive
    still collects the data, and the callee never keys over the caller."""
    r = run(3, n_a=200, n_b=40, b_write_at=120.0, ack_loss_first=lost)
    assert r["got_a"] == r["data_b"] and r["got_b"] == r["data_a"]
    assert r["collisions"] == 0
    assert r["b_done"] - r["b_written"] < S.KEEPALIVE_S[1] + 10


def test_chat_wakes_back_off():
    """CHAT ON: the callee keeps waking (CSMA-like backoff) through 4 lost
    wakes, and its line arrives within that retry budget."""
    r = run(3, n_a=200, n_b=40, b_write_at=120.0, ack_loss_first=4, chat=True)
    assert r["got_a"] == r["data_b"] and r["collisions"] == 0
    guard = 1.0 + S.REPLY_START_S + S.WAKE_GUARD_S
    budget = sum(guard + S.WAKE_JITTER_S * 2 ** k + 1.0 for k in range(5))  # + airtime
    assert r["b_done"] - r["b_written"] < budget + 5


@pytest.mark.parametrize("chat", [False, True])
def test_short_write_coalesces(chat):
    """CHAT OFF: short writes to an idle caller hold its idle poll
    COALESCE_S for more; a full burst's worth, or CHAT ON, sends at once."""
    from data2g.arq import policy as G

    class Good(G.GearShifter):  # recommends a real data mode, not the fallback's 4 B
        def recommend(self, station):
            return G.encode("qpsk-r1/2"), 1, G.encode("qpsk-r1/2")

    a = S.Session("W1AW", G.GearShifter(), rng=random.Random(1))
    b = S.Session("K2XYZ", Good(), rng=random.Random(2))
    a.set_chat(chat)
    b.listen()
    a.connect("K2XYZ", 2, 0.0)
    t, src, dst = 0.0, a, b
    while a._build_at is None:  # CONNECT, accept, then empty bursts until the caller idles
        assert t < 30
        burst = src.poll(t)
        if burst is None:
            t = max(t + 0.1, src.next_event() or t)
            continue
        src.on_tx_end(burst, t + 1.0)
        t += 1.5
        dst.on_rx(FakeRx(burst, random.Random(3), 0.0, {}, {"mismatch": 0}), t)
        src, dst = dst, src
    a.poll(t)  # the session's clock
    cap = a.policy.next_capacity(a.station)
    assert cap > 100
    a.write(b"x" * 30)
    a.write(b"x" * 30)  # inside the hold: it keeps its end
    assert a._build_at == (float("-inf") if chat else t + S.COALESCE_S)
    a.write(b"x" * cap)  # a full burst
    assert a._build_at == float("-inf")


def _idle_link(hint=1):
    """A connected pair, the caller idling: -> (caller, callee, now, step). step(src, dst, t)
    sends src's next burst (1 s on air, heard 0.5 s after) and returns the time dst heard it."""
    from data2g.arq import policy as G

    class Good(G.GearShifter):  # recommends a real data mode, not the fallback's 4 B
        def recommend(self, station):
            return G.encode("qpsk-r1/2"), hint, G.encode("qpsk-r1/2")

    a = S.Session("W1AW", Good(), rng=random.Random(1))
    b = S.Session("K2XYZ", Good(), rng=random.Random(2))
    b.listen()
    a.connect("K2XYZ", 2, 0.0)

    def step(src, dst, t, drop=False, lose_last=False):
        burst = src.poll(t)
        while burst is None:
            assert t < 60
            t = max(t + 0.01, src.next_event() or t)
            burst = src.poll(t)
        src.on_tx_end(burst, t + 1.0)
        t += 1.5
        if not drop:
            rx = FakeRx(burst, random.Random(3), 0.0, {}, {"mismatch": 0})
            rx.good[-1] = not lose_last  # its last codeword lost
            dst.on_rx(rx, t)
        step.last = burst
        return t

    t, src, dst = 0.0, a, b
    while a._build_at is None:  # CONNECT, accept, then empty bursts until the caller idles
        assert t < 30
        t = step(src, dst, t)
        src, dst = dst, src
    return a, b, t, step


@pytest.mark.parametrize("who", ["callee", "caller"])
@pytest.mark.parametrize("answer", [None, 0.0, 0.24])
def test_reply_is_held_for_the_hosts_answer(who, answer):
    """A burst that brings a station's host data and ends the peer's, with
    nothing to send, holds the reply REPLY_HOLD_S: the host's answer (a BBS
    prompt) rides it instead of waiting for a wake (the callee) or another
    turn (the caller, woken from idle here). No answer: a plain ACK at the
    hold's end. `answer`: when in the hold the host writes; the reply never
    goes later than the hold's end. Meanwhile the air is not free for a
    broadcast burst."""
    a, b, t, step = _idle_link()
    asks, holds = (a, b) if who == "callee" else (b, a)
    asks.write(b"LIST")
    t = step(asks, holds, t)
    assert holds._out is None and holds._build_at == t + S.REPLY_HOLD_S and holds._hold and not holds.idle()
    assert holds.read() == b"LIST"
    assert asks.reply_late() == S.REPLY_HOLD_S  # its burst said `drained`: its slot looks that much later
    wait = S.REPLY_HOLD_S
    if answer is not None:
        assert holds.poll(t + answer) is None  # the session's clock, as its host's write finds it
        holds.write(b"prompt>")
        # a short write to a quiet link waits for more: the hold's end is brought forward to that, never put off
        wait = min(answer + S.COALESCE_S, S.REPLY_HOLD_S)
    t2 = step(holds, asks, t + (answer or 0.0))
    assert t + wait - 0.001 <= t2 - 1.5 <= t + wait + 0.011  # step polls every 10 ms
    assert asks.read() == (b"prompt>" if answer is not None else b"")
    if answer is not None and who == "callee":
        # mid-exchange (no idle poll was waiting): the caller holds for its host's answer to the prompt
        assert a._out is None and a._build_at == t2 + S.REPLY_HOLD_S and not a.idle()


def test_caller_in_a_recovery_answers_at_once():
    """The hold is not for a recovery: a burst that says the callee's reply
    was lost is answered at once though it brings data and ends the callee's."""
    a, b, t, step = _idle_link()
    t = step(a, b, t)  # the caller's idle poll
    t = step(b, a, t, drop=True)  # its answer, lost
    b.write(b"LIST")
    t = step(a, b, t)  # the caller's repeat
    t = step(b, a, t)
    assert a.station.peer_reply_lost and a.read() == b"LIST"
    assert a.reply_late() == 0.0  # the idle poll said nothing of `drained`
    assert a._out is not None and a._build_at is None and not a._hold


def test_the_hold_waits_for_the_drained_end():
    """The hold waits for delivery to reach where the peer said its data
    ended (T_DRAINED), whichever burst completes it: not at the drained
    burst that lost its last codeword, but at the resend that completes
    it, which says no T_DRAINED."""
    a, b, t, step = _idle_link(hint=2)  # bursts of 2 data codewords
    msg = bytes(range(256)) * 3
    a.write(msg)
    t = step(a, b, t, lose_last=True)
    first = F.Control.unpack([step.last.slots[0].payload])
    assert F.T_DRAINED in first.ext and len(step.last.slots) > 2
    assert not b._hold and b._out is not None  # short of it: answered at once
    t = step(b, a, t)  # its ack: the last codeword missing
    t = step(a, b, t)  # the resend
    assert F.T_DRAINED not in F.Control.unpack([step.last.slots[0].payload]).ext
    assert a.reply_late() == S.REPLY_HOLD_S  # it completes my drained data: the reply may be held
    assert b.read() == msg
    assert b._hold and b._build_at == t + S.REPLY_HOLD_S


def test_a_second_burst_leaves_the_callers_hold_standing():
    """A burst heard again while the caller holds its reply (a duplicate
    decode, a late nod) neither answers it at once nor drops it for an idle
    poll: the held reply goes when it was due."""
    a, b, t, step = _idle_link()
    b.write(b"LIST")
    t = step(b, a, t)
    due = a._build_at
    assert due == t + S.REPLY_HOLD_S and a._hold and a.read() == b"LIST"
    heard = a.station.stats["rx_ok"]
    a.on_rx(FakeRx(step.last, random.Random(3), 0.0, {}, {"mismatch": 0}), t + 0.1)
    assert a.station.stats["rx_ok"] == heard + 1
    assert a._out is None and a._build_at == due and a._hold and not a.idle()
    assert step(a, b, t + 0.1) - 1.5 == pytest.approx(due, abs=0.011)


def _frame(body, direction, key=0):
    """A CRC-valid session frame carrying `body` in T_SESS."""
    ctl = F.Control(F.Core(ftype=F.SESSION), {S.T_SESS: body}).pack(46)
    burst = L.TxBurst("m46", [L.Slot(L.ctl_mask(direction, i, key), 0, p) for i, p in enumerate(ctl)], 0)
    return FakeRx(burst, random.Random(0), 0.0, {}, {"mismatch": 0})


def _compact_connect(body):
    """A CRC-valid COMPACT_CONNECT burst carrying `body`."""
    burst = L.TxBurst("m46", [L.Slot(L.COMPACT_CONNECT, 0, body.ljust(46, b"\0"))], 0)
    return FakeRx(burst, random.Random(0), 0.0, {}, {"mismatch": 0})


@pytest.mark.parametrize("bad", [
    "short ack", "ack cap", "callsign", "connect cap",
    "tsess connect bad callsign", "tsess connect valid", "tsess short connect",
    "tsess unknown zero", "tsess unknown high", "tsess unknown in session",
])
def test_malformed_session_frame_is_dropped(bad):
    """A CRC-valid but malformed session frame is dropped as if it had not
    decoded (the peer retries), never raised or answered. Only CONNECT_ACK,
    CONNECT_NAK, DISC and DISC_ACK may ride in T_SESS."""
    a = S.Session("W1AW", Policy(random.Random(1)), rng=random.Random(2))
    b = S.Session("K2XYZ", Policy(random.Random(3)), rng=random.Random(4))
    a.connect("K2XYZ", 2, 0.0)
    conn = a.poll(0.0)
    a.on_tx_end(conn, 0.5)
    b.listen()
    if bad == "callsign":
        b.on_rx(_compact_connect(b"\x1f" + b"\xff" * (F.Connect.BYTES - 1)), 1.0)
        assert b.state == S.LISTEN and b.events == [] and b.poll(1.0) is None
    elif bad == "connect cap":
        b.on_rx(_compact_connect(F.Connect(S.VERSION, "W1AW", "K2XYZ", 1, 3, 10).pack()), 1.0)
        assert b.state == S.LISTEN and b.events == [] and b.poll(1.0) is None
    elif bad == "tsess unknown in session":
        b.on_rx(FakeRx(conn, random.Random(0), 0.0, {}, {"mismatch": 0}), 0.6)
        ack = b.poll(0.6)
        a.on_rx(FakeRx(ack, random.Random(0), 0.0, {}, {"mismatch": 0}), 1.0)
        a.on_tx_end(a.poll(1.0), 1.5)
        assert a.state == S.CONNECTED and a.station is not None
        a.on_rx(_frame(bytes([99, 1, 2, 3]), 1, key=a.station.key), 2.0)
        assert a.state == S.CONNECTED and a.poll(2.0) is None
    else:
        if bad == "short ack":
            body = bytes([F.CONNECT_ACK]) + a._nonce.to_bytes(2, "big")
        elif bad == "ack cap":
            body = F.ConnectAck(a._nonce, 7, 10).pack()
        elif bad == "tsess connect bad callsign":
            body = bytes([F.CONNECT]) + b"\xff" * (F.Connect.BYTES - 1)
        elif bad == "tsess connect valid":
            # version=0 + caller starting with G has byte 0 == 0x01 == F.CONNECT and valid base-40 calls to W1AW
            body = F.Connect(0, "G4XYZ", "W1AW", 1, 2, 10).pack()
            assert body[0] == F.CONNECT
        elif bad == "tsess short connect":
            body = bytes([F.CONNECT])
        elif bad == "tsess unknown zero":
            body = bytes([0])
        else:
            body = bytes([6, 1, 2, 3])
        rx = _frame(body, 1)
        measured = []
        a.policy.measured = {"snr_est": 0.0}
        rx.measure_data = lambda m: measured.append(m) or m
        a.on_rx(rx, 1.0)
        assert a.state == S.CONNECTING and a.station is None and a.poll(1.0) is None
        assert measured == []


@pytest.mark.parametrize("caller", ["", "K2 XYZ"])
def test_a_connect_without_a_usable_caller_is_dropped(caller):
    """A CONNECT whose caller is empty or has a space in it is malformed: the
    host's CONNECTED line can't carry it (an empty one raised out of the
    host, after the session stage's own handler)."""
    from data2g.arq import policy as G

    a = S.Session(caller, G.GearShifter(), rng=random.Random(1))
    b = S.Session("K2XYZ", G.GearShifter(), rng=random.Random(2))
    b.listen()
    a.connect("K2XYZ", 2, 0.0)
    b.on_rx(_rx(a.poll(0.0)), 1.0)
    assert b.state == S.LISTEN and b.events == [] and b.poll(1.0) is None


@pytest.mark.hf_only("ROBUST_CONNECT is CPM on HF only (FM's is n10-qpsk-r1/5, whose payload holds a full Connect)")
def test_compact_connect_over_the_cpm_modem():
    """ROBUST_CONNECT is CPM: its one 20 B control codeword can't hold a
    CONNECT's Control (28 B), so the retry goes compact under its own mask,
    and the callee, hearing it through the real modem, connects and answers
    in it."""
    import numpy as np

    from data2g import cpm
    from data2g.arq import frames as F
    from data2g.arq import phy as PHY
    from data2g.arq import link as L
    from data2g.arq import policy as G
    from data2g.arq.modes import MODES as REAL

    a = S.Session("VE3/W1AW-1", G.GearShifter(), rng=random.Random(1), t_turn=2.5)
    b = S.Session("K2XYZ", G.GearShifter(), rng=random.Random(2))
    b.listen()
    a.connect("K2XYZ", 0, 0.0)
    a.on_tx_end(a.poll(0.0), 2.0)  # lost
    t, retry = 2.0, None
    while retry is None and t < 60:
        t = max(t + 0.1, a.next_event() or t)
        retry = a.poll(t)
    assert retry.submode == G.ROBUST_CONNECT and [s.mask_id for s in retry.slots] == [L.COMPACT_CONNECT]
    c = F.Connect.unpack(retry.slots[0].payload)
    assert c.caller == "VE3/W1AW-1" and c.callee == "K2XYZ" and (c.cap, c.t_turn10) == (0, 25)

    spec = REAL[retry.submode]
    y = np.concatenate([np.zeros(2000), PHY.tx_audio(retry), np.zeros(2000)])
    y += np.random.default_rng(1).normal(0, 0.05, len(y))
    rx = PHY.ModemRx(cpm_rx(y, spec.grid), {})
    assert rx.decode(0, L.ctl_mask(0, 0), 0, None) is None  # the plain connect mask misses it
    b.on_rx(rx, t + 6.0)
    ack = b.poll(t + 6.0)
    assert b.state == S.CONNECTED and b.peer == "VE3/W1AW-1" and b.cap == 0
    assert ack.submode == G.ROBUST_CONNECT and len(ack.slots) == 1


def test_compact_connect_round_trip():
    from data2g.arq import frames as F

    c = F.Connect(S.VERSION, "W1AW", "K2XYZ/P", 0xBEEF, 2, 63, F.CAP_NODS | 0x4200, 0x05)
    p = c.pack()
    assert len(p) == F.COMPACT_BYTES and F.Connect.unpack(p) == c
    with pytest.raises(ValueError):
        F.Connect(S.VERSION, "W1AW", "K2XYZ/P", 0xBEEF, 2, 64).pack()  # t_turn over 6.3 s


def test_reply_lost_is_answered_at_once():
    """The callee's data burst is lost and its control-only answer to the
    caller's repeat says so (reply_lost): the caller must answer at once.
    That control-only burst would otherwise look idle and wait out a
    keepalive, though the callee holds data the caller never heard of."""
    a = S.Session("W1AW", Policy(random.Random(1), change=0.0), rng=random.Random(2))
    b = S.Session("K2XYZ-7", Policy(random.Random(3), change=0.0), rng=random.Random(4))
    b.listen()
    a.connect("K2XYZ-7", 2, 0.0)

    def send(me, other, t, drop=False, before_rx=None):
        burst = None
        while burst is None:
            t = me.next_event()
            burst = me.poll(t)
        end = t + me.policy.airtime(burst.submode, len(burst.slots))
        me.on_tx_end(burst, end)
        if before_rx:
            before_rx()
        if not drop:
            other.on_rx(FakeRx(burst, random.Random(0), 0.0, {}, {"mismatch": 0}), end + DECODE_S)
        return burst, end + DECODE_S

    t = 0.0
    for _ in range(3):  # CONNECT, its ACK, and the caller's first ARQ burst
        _, t = send(a, b, t)
        _, t = send(b, a, t)
    assert a.next_event() > t + S.KEEPALIVE_S[0] - 1  # idle: the keepalive poll is armed
    _, t = send(a, b, t, before_rx=lambda: b.write(bytes(500)))
    data, t = send(b, a, t, drop=True)
    assert data.slots and b.station.tx.pending()
    _, t = send(a, b, t)  # the caller's timeout repeat
    reply, t = send(b, a, t)
    assert a.station.peer_reply_lost and a.next_event() < t + 1  # answered now, not at a keepalive


class OneCwEscalation(Policy):
    """Data in `mode`; an escalated burst is one m46 codeword, all control."""
    mode = "m22"

    def choose(self, station, escalation):
        return ("m46", 1) if escalation else (self.mode, 6)


def _started_pair(write=True):
    """-> (caller, callee, send): connected, the callee's 500 B written as the caller's last burst ends."""
    a = S.Session("W1AW", OneCwEscalation(random.Random(1), change=0.0), rng=random.Random(2))
    b = S.Session("K2XYZ-7", OneCwEscalation(random.Random(3), change=0.0), rng=random.Random(4))
    b.listen()
    a.connect("K2XYZ-7", 2, 0.0)

    def send(me, other, drop=False, before_rx=None, lost=()):
        burst = None
        while burst is None:
            t = me.next_event()
            burst = me.poll(t)
        end = t + me.policy.airtime(burst.submode, len(burst.slots))
        me.on_tx_end(burst, end)
        if before_rx:
            before_rx()
        if not drop:
            rx = FakeRx(burst, random.Random(0), 0.0, {}, {"mismatch": 0})
            for i in lost:
                rx.good[i] = False
            other.on_rx(rx, end + DECODE_S)
        return burst, end + DECODE_S

    for _ in range(3):  # CONNECT, its ACK, and the caller's first ARQ burst
        send(a, b)
        send(b, a)
    send(a, b, before_rx=(lambda: b.write(bytes(500))) if write else None)
    return a, b, send


def test_abandon_is_answered_at_once(monkeypatch):
    """The callee's data burst loses a codeword, and the caller's reply is
    lost; the caller polls (not a repeat), and the callee's escalated answer
    abandons (a submode change) in a control-only burst. The caller must
    answer at once: the callee holds re-sliced data, and idling left it to a
    wake ~5 s later (on air, 2026-10-15: b3 abandon, then the b4 wake, both
    control only)."""
    monkeypatch.setattr(S, "REPEAT_MAX_S", 0.0)  # every timeout polls
    a, b, send = _started_pair()
    data, _ = send(b, a, lost=(1,))
    assert len(data.slots) > 1 and b.station.tx.pending()
    send(a, b, drop=True)
    poll, _ = send(a, b)  # the caller's timeout poll, acting on the data burst
    assert len(poll.slots) == 1
    reply, t = send(b, a)
    assert len(reply.slots) == 1 and a.station.peer_abandon and not a.station.peer_reply_lost
    assert a.next_event() < t + 1  # answered now, not at a keepalive


@pytest.mark.parametrize("idle", [False, True])
def test_a_held_abandon_is_answered_at_once(monkeypatch, idle):
    """The callee's data burst is lost whole. The caller's poll acts on an
    older burst, so the callee may not abandon yet (issue #591): its answer
    is control only, and says `reply lost`. The caller must answer it at
    once, also when its poll was an idle one, not a timeout's (`idle`: the
    lost burst was a wake, and the callee has changed its data mode since);
    the abandon goes on that answer."""
    monkeypatch.setattr(S, "REPEAT_MAX_S", 0.0)
    a, b, send = _started_pair(write=not idle)
    if idle:
        send(b, a)  # neither has data: the caller idles
        b.write(bytes(500))
    data, _ = send(b, a, drop=True)
    assert len(data.slots) > 1 and b.station.tx.pending()
    if idle:
        b.policy.mode = "m46"
    send(a, b)
    assert a.station.recovering != idle
    reply, t = send(b, a)
    assert len(reply.slots) == 1 and a.station.peer_reply_lost and not a.station.peer_abandon
    assert a.next_event() < t + 1  # answered now, not at a keepalive
    for _ in range(20):
        send(a, b)
        send(b, a)
        if not b.station.tx.pending():
            break
    assert a.read() == bytes(500) and a.state == b.state == S.CONNECTED


def test_a_recovery_is_answered_at_once(monkeypatch):
    """The caller's reply to the callee's data is lost; the caller polls,
    and the callee answers in control only (its reply to a poll, escalated),
    holding its data back. The caller must answer at once, not idle into the
    callee's wake (on air 2026-11-15: a lost nod, then 16-32 s each time)."""
    class OneCwEscalation(Policy):
        def choose(self, station, escalation):
            return ("m46", 1) if escalation else ("m22", 6)

    monkeypatch.setattr(S, "REPEAT_MAX_S", 0.0)  # every timeout polls
    a = S.Session("W1AW", OneCwEscalation(random.Random(1), change=0.0), rng=random.Random(2))
    b = S.Session("K2XYZ-7", OneCwEscalation(random.Random(3), change=0.0), rng=random.Random(4))
    b.listen()
    a.connect("K2XYZ-7", 2, 0.0)

    def send(me, other, t, drop=False, before_rx=None):
        burst = None
        while burst is None:
            t = me.next_event()
            burst = me.poll(t)
        end = t + me.policy.airtime(burst.submode, len(burst.slots))
        me.on_tx_end(burst, end)
        if before_rx:
            before_rx()
        if not drop:
            other.on_rx(FakeRx(burst, random.Random(0), 0.0, {}, {"mismatch": 0}), end + DECODE_S)
        return burst, end + DECODE_S

    t = 0.0
    for _ in range(3):  # CONNECT, its ACK, and the caller's first ARQ burst
        _, t = send(a, b, t)
        _, t = send(b, a, t)
    _, t = send(a, b, t, before_rx=lambda: b.write(bytes(3000)))
    data, t = send(b, a, t)  # heard
    assert data.slots and b.station.tx.pending()
    _, t = send(a, b, t, drop=True)  # the caller's reply, lost
    poll, t = send(a, b, t)  # the caller's timeout poll
    assert len(poll.slots) == 1
    reply, t = send(b, a, t)
    assert len(reply.slots) == 1 and b.station.tx.pending()  # control only, data held back
    assert not a.station.peer_abandon and not a.station.peer_reply_lost
    assert a.next_event() < t + 1  # answered now, not at a keepalive


def test_another_stations_burst_is_foreign_but_my_peers_and_a_connect_are_not():
    """A burst under another session's key, heard while I am connected (its
    first codeword converged: the engine asks only then), is foreign: not
    my peer's loss to score. My peer's burst and a third station's CONNECT
    (to be refused) are not."""
    def heard(burst):
        return FakeRx(burst, random.Random(0), 0.0, {}, {"mismatch": 0})

    def connected(caller, callee, seed):
        a = S.Session(caller, Policy(random.Random(seed), change=0), rng=random.Random(seed + 1))
        b = S.Session(callee, Policy(random.Random(seed + 2), change=0), rng=random.Random(seed + 3))
        b.listen()
        a.connect(callee, 2, 0.0)
        b.on_rx(heard(a.poll(0.0)), 1.0)
        a.on_rx(heard(b.poll(1.0)), 2.0)
        assert a.state == S.CONNECTED == b.state
        a.write(b"data")
        return a, b, a.poll(30.0)  # the caller's first burst

    _, b, mine = connected("W1AW", "K2XYZ", 1)
    _, _, other = connected("N0CALL", "K2ABC", 11)
    assert b.foreign(heard(other))
    assert not b.foreign(heard(mine))
    e = S.Session("N1NEW", Policy(random.Random(21)), rng=random.Random(22))
    e.connect("K2XYZ", 2, 0.0)
    assert not b.foreign(heard(e.poll(0.0)))
    assert not S.Session("K2XYZ", Policy(random.Random(31)), rng=random.Random(32)).foreign(heard(other))


def _robust_connected(cap, fast=False):
    """A caller whose first CONNECT (CONNECT[cap]) is lost and whose robust
    retry is answered: it starts at the robust floor, nothing measured (a
    weak path). `fast`: the policy reads fast fading, its session's robust
    mode ROBUST_FAST (FakeRx measures no spread)."""
    from data2g.arq import policy as G

    class P(G.GearShifter):
        def robust_mode(self):
            return G.ROBUST_FAST if fast else super().robust_mode()

    a = S.Session("W1AW", P(), rng=random.Random(1))
    b = S.Session("K2XYZ", P(), rng=random.Random(2))
    b.listen()
    a.write(b"x" * 16)
    a.connect("K2XYZ", cap, 0.0)
    a.on_tx_end(a.poll(0.0), 2.0)  # the first try is lost
    t = a.next_event()
    while (retry := a.poll(t)) is None:
        t = a.next_event()
    a.on_tx_end(retry, t + 5.0)
    b.on_rx(_rx(retry), t + 5.3)
    ack = b.poll(t + 5.3)
    b.on_tx_end(ack, t + 10.0)
    a.on_rx(_rx(ack), t + 10.3)
    assert a.state == S.CONNECTED and b.state == S.CONNECTED
    return a, b, t + 10.3


def _exchange(a, b, t, disc_by, after, drop_disc=0, horizon=900.0):
    """Every burst delivered but the first `drop_disc` DISCs; `disc_by`'s host
    disconnects after `after` bursts. -> [(who, mode, state after poll)]."""
    from data2g.arq import policy as G

    pol, log, dropped, who, asked = G.GearShifter(), [], 0, {"a": a, "b": b}, False
    while t < horizon:
        if len(log) >= after and not asked:
            who[disc_by].disconnect()
            asked = True
        for name, me, other in (("a", a, b), ("b", b, a)):
            before = me.state
            burst = me.poll(t)
            if burst is None:
                continue
            end = t + pol.airtime(burst.submode, len(burst.slots))
            is_disc = before != S.CLOSED and me.state == S.DISCONNECTING
            log.append((name, burst.submode, me.state))
            me.on_tx_end(burst, end)
            if is_disc and dropped < drop_disc:
                dropped += 1
            else:
                other.on_rx(_rx(burst), end + 0.3)
            t = end + 0.3
            break
        else:
            if a.state == b.state == S.CLOSED:
                break  # both closed and nothing left to send
            t = max(t + 0.01, min(x for x in (a.next_event(), b.next_event(), t + 0.5) if x is not None))
    return log


@pytest.mark.parametrize("cap", [0, 1, 2])
@pytest.mark.parametrize("by,after", [("a", 0), ("a", 3), ("b", 1), ("b", 3)])
def test_a_session_at_the_robust_floor_disconnects_in_its_robust_mode(cap, by, after):
    """A session made by a robust retry, its bursts in the robust mode: its
    first DISC goes in that mode, not the cap's connect mode (which a weak
    path does not carry: a 5.2 s timeout before the robust retry, E9), and
    the DISC_ACK answers in it."""
    from data2g.arq import policy as G

    a, b, t = _robust_connected(cap)
    log = _exchange(a, b, t, by, after)
    discs = [m for who, m, st in log if who == by and st == S.DISCONNECTING]
    answer = [m for who, m, st in log if who != by and st == S.CLOSED]
    assert discs and discs[0] == G.ROBUST_CONNECT and answer == [G.ROBUST_CONNECT]
    assert G.CONNECT[cap] not in {m for _, m, _ in log}
    assert a.events[-1].startswith("DISCONNECTED") and b.events[-1].startswith("DISCONNECTED")
    assert {a.events[-1], b.events[-1]} == {"DISCONNECTED CLIENT", "DISCONNECTED PEER"}


@pytest.mark.python_only("a Python robust_mode() override does not reach the native policy's choose()")
def test_every_try_of_a_robust_disc_keeps_its_mode():
    """An unanswered DISC is retried in its own mode: ROBUST_FAST, if the
    session runs in it, is not dropped for the retries' connect_mode
    (ROBUST_CONNECT, whose 25 Hz tones decode nothing on fast fading)."""
    from data2g.arq import policy as G

    if G.ROBUST_FAST == G.ROBUST_CONNECT:
        pytest.skip("one robust mode on this profile")
    from data2g import front

    drop = 1 if front.ENABLED else 2  # (two tries fit DISC_BUDGET_S behind the front: the second answered)
    a, b, t = _robust_connected(2, fast=True)
    log = _exchange(a, b, t, "a", 0, drop_disc=drop)
    assert G.ROBUST_FAST in {m for who, m, st in log if who == "a" and st == S.CONNECTED}
    discs = [m for who, m, st in log if who == "a" and st == S.DISCONNECTING]
    assert discs == [G.ROBUST_FAST] * (drop + 1)
    assert a.events[-1] == "DISCONNECTED CLIENT"


def test_a_session_on_a_good_path_still_disconnects_in_the_connect_mode():
    """A session made by the first CONNECT, its bursts not robust: the DISC
    goes in the cap's connect mode as before, the retries robust."""
    from data2g.arq import policy as G

    a = S.Session("W1AW", G.GearShifter(), rng=random.Random(1))
    b = S.Session("K2XYZ", G.GearShifter(), rng=random.Random(2))
    b.listen()
    a.connect("K2XYZ", 2, 0.0)
    first = a.poll(0.0)
    a.on_tx_end(first, 2.0)
    b.on_rx(_rx(first), 2.3)
    ack = b.poll(2.3)
    b.on_tx_end(ack, 4.0)
    a.on_rx(_rx(ack), 4.3)
    assert a.state == S.CONNECTED and a.station.esc_floor == 0
    log = _exchange(a, b, 4.3, "a", 0, drop_disc=1)
    discs = [m for who, m, st in log if who == "a" and st == S.DISCONNECTING]
    assert discs[:2] == [G.CONNECT[2], G.ROBUST_CONNECT]


@pytest.mark.parametrize("ack,robust", [((3.0, 1.0), False), ((-9.0, 1.0), True), (None, True)])
@pytest.mark.parametrize("who", ["callee", "given_up"])
def test_a_first_turn_disc_follows_the_robust_start_not_the_connect_frames(ack, robust, who):
    """A session made by a robust connect retry, disconnected before any
    link burst has gone its way: the connect frames (the robust retry, the
    CONNECT_ACK in its mode) decide nothing. On a good path (`ack` read
    strong: a first CONNECT a scanning callee missed) the session starts at
    the bottom and the DISC goes in the cap's connect mode; on a weak one
    (read weak or not measured) at the robust floor, and the DISC is robust.
    `who`: the callee's host disconnects before its first turn (its DISC
    replaces its first reply), or the caller's host gave up the dial while
    the retry was on air (its DISC follows the CONNECT_ACK at once). (A
    caller's host disconnecting at CONNECTED still sends the link burst
    queued at connect first.)"""
    from data2g.arq import policy as G
    from test_arq_policy import measured

    a = S.Session("W1AW", G.GearShifter(), rng=random.Random(1))
    b = S.Session("K2XYZ", G.GearShifter(), rng=random.Random(2))
    b.listen()
    a.connect("K2XYZ", 2, 0.0)
    a.on_tx_end(a.poll(0.0), 2.0)  # the first try is lost (a scanning callee, or the path)
    t, retry = 2.0, None
    while retry is None:
        t = max(t + 0.1, a.next_event() or t)
        retry = a.poll(t)
    assert retry.submode == G.ROBUST_CONNECT
    if who == "given_up":
        a.disconnect()  # the retry is on air: its answer is waited for
    t += 5.0
    a.on_tx_end(retry, t)
    b.on_rx(_rx(retry), t + 0.3)
    reply = b.poll(t + 0.3)
    b.on_tx_end(reply, t + 5.3)
    if ack is not None:
        a.policy.observe(measured(*ack), reply.submode, t + 5.6)
    a.on_rx(_rx(reply), t + 5.6)
    t += 5.6
    if who == "given_up":
        disc = a.poll(t)
        assert a.state == S.DISCONNECTING
    else:
        first = a.poll(t)  # the caller's first link burst
        assert first.submode == (G.ROBUST_CONNECT if robust else G.FALLBACK[2])
        a.on_tx_end(first, t + 5.0)
        b.disconnect()
        b.on_rx(_rx(first), t + 5.3)
        disc, t = None, t + 5.3
        while disc is None and t < 300:
            disc = b.poll(t)
            t = max(t + 0.05, b.next_event() or t)
        assert b.state == S.DISCONNECTING
    assert disc.submode == (G.ROBUST_CONNECT if robust else G.CONNECT[2])
