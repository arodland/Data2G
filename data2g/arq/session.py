"""ARQ session (docs/arq.md §6, §7): connect, disconnect and timers
around link.Station. Driven by its caller's clock:

    s.on_header(submode, n_cw, now)   a burst header was decoded (its end is known)
    s.on_rx(rx, now)                  a whole burst arrived (link.RxBurst)
    s.poll(now) -> TxBurst | None     anything to send now?
    s.on_tx_end(burst, now)           that burst finished going out

Timers are absolute times; nothing here sleeps. The same object runs in
the simulator (scripts/linksim.py) and on the air.

Idle rule (docs/arq.md §6a): the caller keeps the link alive with a
poll after a random 15-30 s (KEEPALIVE_S). The callee may break idle with its new
data (a wake burst, WAKE_*), but owns no retry timer: any burst from the
caller cancels its wake, and the caller stays the only station that
retries on a timeout.

Native: arq/session.hpp.
"""

import logging
import random
from dataclasses import dataclass, field

from .. import singlecarrier
from . import burst as B
from . import frames as F
from . import link as L

T_SESS = F.T_SESS  # the extension carrying a session frame (CONNECT_ACK, CONNECT_NAK, DISC, DISC_ACK)
# Wire 1.0 major version (4-bit field in CONNECT): 1 for all of 1.x.
# Pre-1.0 versions (1-5) are retired; incompatible PHY PROTOCOL_VERSION separates them on air.
VERSION = 1
MIN_VERSION = 1
MAX_VERSION = 1
CONNECT_TRIES = 6  # the cap's connect mode, policy.ROBUST_CONNECT_TRIES in ROBUST_CONNECT, one in ROBUST_FAST
DISC_TRIES = 3
# DISC tries stop within this of the first one keyed, a retry going only if
# its reply window ends inside it: BPQ32 sends ABORT 30 s after an unanswered
# DISCONNECT (#215), and the close should reach it first (a second for the
# DISC to key after the host's DISCONNECT)
DISC_BUDGET_S = 29.0
# failed connect frames further apart are not one CONNECT's tries (a robust try and its wait: under 15 s)
REPEAT_GAP_S = 30.0
# past t_turn: a reply's header must have been heard by then. t_turn is the
# replier's from my burst's end to its reply keyed (decode, DD, PTT: the
# engine's turnaround deadline); this covers the rest: audio latency both
# ways, the reply's lead-in, preamble and header (0.4-0.6 s) and the
# receiver's search step (0.25 s)
# (the audio loopback timed out on replies already on air at 1.0). On air
# (recordings/20261002-224419) a reply's whole head was in at 1.9 s and its
# header reported at 2.2 s: 1.5 left no margin for a slower peer or radio
REPLY_START_S = 2.5
IDLE_CLOSE_S = 300.0
KEEPALIVE_S = (15.0, 30.0)  # idle poll: a random wait in this range after each exchange
KEEPALIVE_DOUBLING = False  # v1 (scripts/idle_study.py): the low end, doubling to the high end
LINK_LOST_S = 90.0  # 60 s of retries past the longest keepalive gap
# the callee's wake: after t_turn + REPLY_START_S + WAKE_GUARD_S of silence
# since its last burst (the caller's answer or timeout retry starts within
# t_turn + REPLY_START_S of it; the guard covers PTT, audio latency and
# header detection), plus a random backoff, 0-WAKE_JITTER_S doubling with
# each unanswered send (CSMA-like). A lost wake is repeated identically, at
# most WAKE_TRIES sends per idle period (CHAT_WAKE_TRIES in chat mode).
# A DISC wake after a caller that said its data ended waits WAKE_GUARD_S
# alone (_wake_time).
WAKE_GUARD_S = 1.0
WAKE_JITTER_S = 1.0
WAKE_TRIES = 2
CHAT_WAKE_TRIES = 6
CHAT_KEEPALIVE_S = KEEPALIVE_S  # CHAT ON: the callee's wakes carry its lines (v1 polled every 2-4 s)
REPEAT_MAX_S = 3.0  # repeat a timed-out burst identically only if it is this short
COALESCE_S = 0.1  # CHAT OFF: a short write to an idle link waits this long for more before it goes
# a station with nothing to send holds its reply this long to a burst that
# brought its host data and ended the peer's (T_DRAINED): an interactive
# host's answer (a BBS prompt) then rides it, instead of waiting ~5 s for a
# wake (the callee) or for the callee's reply and another turn (the caller).
# A write ends the hold. Not in a recovery. Either station holds its
# next burst as long when CLEANTXBUFFER's limbo has just settled: the host's
# client, told SETTLED, writes what goes next (after the rest of a record
# begun on air, if any).
REPLY_HOLD_S = 0.25

log = logging.getLogger("data2g.session")

IDLE, LISTEN, CONNECTING, CONNECTED, DISCONNECTING, CLOSED = (
    "idle", "listen", "connecting", "connected", "disconnecting", "closed")
# CONNECT_NAK reasons: the caller stops dialing on any of them
NAK_VERSION, NAK_NOT_LISTENING, NAK_BUSY, NAK_REFUSED, NAK_CAPS = 1, 2, 3, 4, 5
# close reasons (DISCONNECTED's, docs/arq.md §9) are one of these words, then detail if any
NAK_NAMES = {NAK_VERSION: "VERSION", NAK_NOT_LISTENING: "NOT_LISTENING", NAK_BUSY: "BUSY",
             NAK_REFUSED: "REFUSED", NAK_CAPS: "CAPS"}


def _nak_close_reason(reason: int, detail: int) -> str:
    if reason == NAK_VERSION:
        return f"VERSION {detail >> 4}-{detail & 15}" if detail else "VERSION"
    if reason == NAK_CAPS:
        return f"CAPS 0x{detail:02x}" if detail else "CAPS"
    return NAK_NAMES.get(reason, f"REFUSED reason {reason}")


def session_key(caller: str, callee: str, nonce: int) -> int:
    """Nonzero 16-bit key; 0 means no session (connect frames)."""
    h = 0x811C9DC5
    for b in f"{caller}|{callee}|{nonce}".encode():
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return (h & 0xFFFF) or 1


@dataclass
class Session:
    call: str
    policy: L.Policy  # connect_mode and airtime too
    t_turn: float = 1.0
    rng: random.Random = field(default_factory=random.Random)
    peer_t_turn: float | None = None  # from its CONNECT or CONNECT_ACK: how long it takes to reply
    state: str = IDLE
    peer: str = ""
    cap: int = 2
    own_cap: int = 2  # this station's bandwidth cap (Engine.set_cap): `cap` is the session's, at most this when called
    station: L.Station | None = None
    events: list = field(default_factory=list)  # host notifications, oldest first
    close_reason: str = ""
    _nonce: int = 0
    _out: B.TxBurst | None = None
    _due: float | None = None  # when _out may go
    _deadline: float | None = None  # master: reply must be heard by then
    _answer_mode: str | None = None  # callee: the mode the CONNECT came in (its ACK goes in it)
    _tries: int = 0
    _repeat_at: float = float("-inf")  # the last failed connect frame kept for combining
    _follow_start: bool = False  # the callee: take the robust floor if the caller's first burst is robust (_robust_start)
    _last_heard: float = 0.0
    _last_data: float = 0.0
    _idle_wait: float = 0.0
    _build_at: float | None = None  # the caller's idle poll, or a held reply: built when it goes
    _hold: bool = False  # _build_at is a held reply: the air is not free, and it is a direct reply (a nod)
    _quiet_from: float = 0.0  # callee: the end of its last burst, or the last burst heard since
    _wake_wait: float = 0.0  # callee: silence after _quiet_from before a wake
    _wakes: int = 0  # callee: wake bursts sent since the caller was last heard
    _want_disc: bool = False
    _disc_why: str = "CLIENT"  # who wanted the DISC: CLIENT or IDLE
    _sent_disc_ack: bool = False
    _disc_from: float = 0.0  # when the first try of this DISC was keyed (DISC_BUDGET_S)
    _disc_last: bool = False  # the DISC on air is the last try: no retry follows it
    _pending_write: bytearray = field(default_factory=bytearray)
    _nak: B.TxBurst | None = None  # a refusal in _out: not the session's burst (no reply timer, no wake)
    _tx_mode: str = ""  # the mode of my last burst sent (expecting)
    _rx_mode: str = ""  # the mode of the peer's last burst my link took (_session_mode)
    _disc_mode: str | None = None  # every try of this DISC goes in it; None: the policy's connect_mode
    chat: bool = False  # CHAT ON: set with set_chat()
    nods: bool = True  # nods (docs/arq.md §3b): advertises CAP_NODS in CONNECT/CONNECT_ACK unless off
    # under the universal front (data2g.front): advertises CAP_NOFRONT unless off (a CPU-constrained station that
    # wants no detector but the front's)
    nofront: bool = True
    single: bool = singlecarrier.DEFAULT_ON  # the single-carrier modes: advertises CAP_SINGLE (HF)
    tx_const_env: bool = False  # TX constant-envelope (CPM/FSK) only (issue #211): advertises REQ_TX_CONST_ENV
    caps: int | None = None  # override local caps bitmask (None: CAP_NODS when nods enabled)
    req: int = 0  # local mandatory peer-constraint bitmask (8 bits)
    peer_caps: int = 0  # peer's caps from CONNECT / CONNECT_ACK
    peer_req: int = 0  # peer's req from CONNECT / CONNECT_ACK
    idle_close_s: float | None = None  # host TIMEOUT; None: IDLE_CLOSE_S
    connect_tries: int | None = None  # host RETRIES (plus the first); None: CONNECT_TRIES
    aliases: tuple = ()  # more calls this station answers to (VARA's MYCALL takes several)
    accept_connect: object = None  # (caller, callee) -> bool, before a CONNECT is answered: False refuses it (host ACCEPT)
    stats_interval_s: float = 60.0  # throughput line in the log this often while connected (0: off)
    _now: float = 0.0  # the latest time the caller gave
    _stats_since: float = 0.0
    _stats_prev: dict = field(default_factory=dict)
    _connected_at: float = 0.0
    _coalesce_until: float | None = None  # write(): an idle poll or wake held for more data

    # -- host side -------------------------------------------------------------------

    def set_chat(self, on: bool):
        """VARA's CHAT ON / OFF: latency over throughput for this session."""
        self.chat = on
        if self.station is not None:
            self.station.chat = on

    def listen(self):
        self.state = LISTEN

    def connect(self, peer: str, cap: int, now: float):
        self.peer, self.cap, self.state = peer.upper(), cap, CONNECTING
        self._nonce = self.rng.randrange(1 << 16)
        self._tries = 0
        if hasattr(self.policy, "tx_const_env"):
            self.policy.tx_const_env = bool(self.local_req() & F.REQ_TX_CONST_ENV)
        self._queue(self._connect_burst(), now)

    def disconnect(self):
        if self.state in (IDLE, LISTEN, CLOSED):
            return  # nothing to close; a flag left set would end the next session at its first burst
        self._want_disc, self._disc_why = True, "CLIENT"
        if self.state == CONNECTING and self._out is not None and self._out is not self._nak:
            # a CONNECT not yet on air (the first, or a retry's) is dropped and
            # the dial ends at the next poll; one on air has its answer waited for
            self._out, self._due, self._deadline = None, None, float("-inf")
        if self._build_at is not None:
            self._build_at = float("-inf")  # the caller's idle poll: a DISC now instead

    def abort(self):
        """The host's ABORT: closed at once, nothing more sent (a DISC_ACK
        queued is dropped). The link is kept, so answer_disc() can still
        answer the peer."""
        self._close("ABORT")

    def answer_disc(self, rx: B.RxBurst, now: float) -> bool:
        """A closed session (aborted): whether `rx` is a DISC from its peer
        under its key, which then gets its DISC_ACK (poll() sends it). Its
        peer, which never heard of the abort, closes in one exchange instead
        of trying out its DISCs (#439). Nothing else is taken."""
        if self.station is None or self.state != CLOSED:
            return False
        f = self._session_frame(rx)
        if f is None or f["sub"] != F.DISC or f["key"] != self.station.key:
            return False
        self._on_session_frame(f, now)
        return True

    def write(self, data: bytes):
        st = self.station
        if st is None:
            self._pending_write += data
            return
        # CHAT OFF: a write to an empty buffer, less than a full burst, holds
        # the idle poll or wake it brings forward COALESCE_S for more (clients
        # write a message in pieces). A full burst's worth ends the hold.
        holding = self._coalesce_until is not None and self._now < self._coalesce_until
        fresh = holding or not st.tx.pending()
        st.write(data)
        if fresh and not self.chat and (cap := self.policy.next_capacity(st)) is not None and st.new_available() < cap:
            if not holding:
                self._coalesce_until = self._now + COALESCE_S
        else:
            self._coalesce_until = None
        if self._build_at is not None:  # an idle poll due: send it now (or at the hold's end), with the data
            at = self._coalesce_until if self._coalesce_until is not None else float("-inf")
            self._build_at = min(at, self._build_at) if self._hold else at  # a held reply: never later
            self._idle_wait = 0.0

    def read(self) -> bytes:
        return self.station.read() if self.station else b""

    def queued_bytes(self, vara: bool = False) -> tuple[int, int]:
        """(unsent, unacked): host bytes written that are in no codeword
        yet, and that the peer has not acked, sent or not. Writes waiting
        for the session count as both. `vara`: without those written before
        the last CLEANTXBUFFER (VARA drops them all, on air or not)."""
        n = len(self._pending_write)
        if self.station is None:
            return n, n
        u, a = self.station.tx.queued(vara)
        return n + u, n + a

    # -- clock side ------------------------------------------------------------------

    def poll(self, now: float) -> B.TxBurst | None:
        self._now = now
        if self.station is not None:
            self.station.now = now  # the shifter's gap input (link.Station._tx_end)
        if (self.stats_interval_s and self.state in (CONNECTED, DISCONNECTING)
                and now >= self._stats_since + self.stats_interval_s):
            self._log_stats("stats", now, self._stats_since, self._stats_prev)
            self._stats_since, self._stats_prev = now, self._stats()
        if self.state == CLOSED and self._out is None:
            return None
        if self.state in (CONNECTED, DISCONNECTING):
            # the very expressions next_event() reports: (t + d) - t can come
            # out a hair under d, and an event loop then spins at that
            # instant forever (found by scripts/arq_stress.py --sessions)
            if now >= self._last_heard + LINK_LOST_S:
                return self._close("LINK_LOST" if self.state == CONNECTED else f"{self._disc_why} unconfirmed")
            if self.state == CONNECTED and now >= self._last_data + (IDLE_CLOSE_S if self.idle_close_s is None else self.idle_close_s) and not self._want_disc:
                self._want_disc, self._disc_why = True, "IDLE"
        if self._deadline is not None and now >= self._deadline:
            self._deadline = None
            self._on_timeout(now)
        if self._build_at is not None and now >= self._build_at and self.state == CONNECTED:
            self._build_at, held, self._hold = None, self._hold, False
            if not self._disc(now):
                self._queue(self.station.build(nod=held), now)
                self.station.answered()
        if (w := self._wake_time()) is not None and now >= w:
            self._wakes += 1
            self._wake_wait = float("inf")  # until on_tx_end arms the next
            st = self.station
            if self._disc(now):
                log.info("wake: breaking idle with DISC")
            elif self._wakes == 1:
                log.info("wake: breaking idle with %d unacked, %d B queued", st.tx.next - st.tx.base,
                         st.new_available())
                self._queue(st.build(), now)
            else:
                log.info("wake %d: no answer, repeating", self._wakes)
                self._queue(st.last_sent, now)
        if self._out is not None and self._due is not None and now >= self._due:
            out, self._out, self._due = self._out, None, None
            return out
        return None

    def claims(self, rx: B.RxBurst) -> bool:
        """`rx` is my peer's: connected (or disconnecting) and its first
        control codeword decodes under the session key (the station's own
        decode of it is then a memo hit, phy.ModemRx)."""
        st = self.station
        return (st is not None and self.state in (CONNECTED, DISCONNECTING)
                and rx.decode(0, B.ctl_mask(st.peer, 0, st.key), 0, None) is not None)

    def foreign(self, rx: B.RxBurst) -> bool:
        """`rx`, whose first codeword converged (the caller checks: it is
        what was on air), is another station's: I am connected, and it is
        neither my peer's burst nor a session frame (a CONNECT to refuse).
        Not to be scored as my peer's lost control (docs/arq.md §8)."""
        return (self.station is not None and self.state in (CONNECTED, DISCONNECTING) and not self.claims(rx)
                and self._session_frame(rx) is None)

    def idle(self) -> bool:
        """Connected with nothing in flight or queued, either way: the air is
        free for a broadcast burst (the engine's KISS link)."""
        return (self.state == CONNECTED and self.station is not None and self._out is None
                and self._deadline is None and not self._want_disc and not self._pending_write
                and not self._hold and not self.station.tx.pending())

    def reply_late(self) -> float:
        """How late by design the peer's reply to my last burst may come: it
        may hold it REPLY_HOLD_S if that burst said `drained` (not a DISC's
        reply). The engine's ReplySlot.late."""
        st = self.station
        return REPLY_HOLD_S if self.state == CONNECTED and st is not None and st.sent_drained else 0.0

    def next_event(self) -> float | None:
        """The earliest time poll() may do something (for an event loop)."""
        ts = [t for t in (self._due, self._deadline, self._build_at, self._wake_time()) if t is not None]
        if self.state in (CONNECTED, DISCONNECTING):
            ts.append(self._last_heard + LINK_LOST_S)
        return min(ts) if ts else None

    def on_tx_end(self, burst: B.TxBurst, now: float):
        """Arm the reply timer (only the caller retries, §6, and a callee's
        DISC), or the callee's wake."""
        if burst is self._nak:
            self._nak = None
            return
        self._tx_mode = burst.submode
        if (self.master and self.state in (CONNECTING, CONNECTED)) or self.state == DISCONNECTING:
            wait = REPLY_START_S
            if self.state == DISCONNECTING:
                ack = self._airtime(burst.submode, len(burst.slots), front=burst.front) or 0.0
                if self._tries == 0:
                    self._disc_from = now - ack
                self._disc_last = not self._disc_retry_fits(now, ack, burst)
                if not self._disc_last:
                    # DISC_ACK uses this DISC's mode and slot count. Even if its
                    # header is lost, a retry must not key over the whole reply.
                    # Before no retry, a missed header leaves nothing to decode.
                    wait += ack
            if (self.state == CONNECTED and self.station is not None
                    and (hold := self.policy.reply_hold(self.station, burst)) is not None):
                # a reply whose header I miss is still on air: don't poll over it
                wait = max(wait, hold)
            self._deadline = now + self.peer_turn() + wait
        elif not self.master:
            self._quiet_from = now
            self._wake_wait = (self.peer_turn() + REPLY_START_S + WAKE_GUARD_S
                               + self.rng.uniform(0, WAKE_JITTER_S * 2 ** self._wakes))

    def _disc_retry_fits(self, end: float, ack: float, burst: B.TxBurst) -> bool:
        """Whether another DISC try follows `burst`, which ended at `end`:
        tries left, and the retry's reply window ends within DISC_BUDGET_S of
        the first try (the reply to this one, `ack` s, waited out first). A
        retry after a robust try stays in its mode; else it takes the
        policy's connect_mode for its try."""
        if self._tries + 1 >= DISC_TRIES:
            return False
        mode = burst.submode if self.policy.robust(burst.submode) else self.policy.connect_mode(self.cap, self._tries + 1)
        nxt = self._airtime(mode, len(burst.slots), front=True) or 0.0  # (a session frame: its front kept)
        window = self.peer_turn() + REPLY_START_S
        return end + window + ack + nxt + window <= self._disc_from + DISC_BUDGET_S

    def expecting(self) -> list[str]:
        """The modes my peer's next burst likely comes in, while one is due
        (docs/arq.md §3a: the receiver's expected slot): my link's
        (link.Station.expected_modes), or a CONNECT_ACK in my CONNECT's."""
        if self.state == CONNECTING and self.station is None:
            return [self._tx_mode] if self._tx_mode else []
        if self.station is not None and self.state in (CONNECTED, DISCONNECTING):
            return self.station.expected_modes()
        return []

    def on_header(self, submode: str, n_cw: int, now: float):
        """A burst started arriving: wait for its end instead of timing out
        (caller), or hold a wake past it (callee)."""
        end = now + self._airtime(submode, n_cw, front=True, peer=True)  # (my peer's: with its front, the safe side)
        if self._deadline is not None:
            # a peer's ID burst (one codeword in the peer's connect mode) runs straight
            # into its reply, whose header must still be found (engine.ID_INTERVAL_S)
            is_id = n_cw == 1 and submode == self.policy.peer_connect_mode(self.cap)
            self._deadline = max(self._deadline, end + self.peer_turn() + (REPLY_START_S if is_id else 0.0))
        if not self.master:
            self._quiet_from = max(self._quiet_from, end)

    def on_cw(self, now: float):
        """A CW ID on air (data2g.cwid.CwSense): the peer's turn follows it on
        the same PTT, so a reply deadline waits REPLY_START_S past it (as for
        an ID frame, on_header), and a wake counts silence from it."""
        if self._deadline is not None:
            self._deadline = max(self._deadline, now + REPLY_START_S)
        if not self.master:
            self._quiet_from = max(self._quiet_from, now)

    def on_rx(self, rx: B.RxBurst, now: float):
        if self.station is not None:
            self.station.now = now
        ctl = self._session_frame(rx) or self._repeated_frame(rx, now)
        if ctl is not None:
            self._refine_measured(rx)
            self._on_session_frame(ctl, now)
            return
        st = self.station
        if st is None or self.state not in (CONNECTED, DISCONNECTING):
            return
        undrained, limbo = len(st.rx.out), st.tx.limbo is not None
        if not st.handle(rx):
            return  # not ours, or unreadable: stay silent (§3)
        if getattr(rx, "nod", False):
            self.policy.observe_nod(now)  # the engine measures every other burst (policy.observe)
        self._rx_mode = rx.submode
        if self._follow_start:  # the callee, connected in the robust mode: as the caller started (_robust_start)
            self._follow_start = False
            if self.policy.robust(rx.submode):
                st.esc_floor = L.MAX_ESCALATION
        self._heard(now)
        if st.state == L.FAILED:
            self._close(f"LINK_FAILED {st.fail_reason}")
            return
        st.settle_limbo()
        settled = limbo and st.tx.limbo is None
        if st.rx.out or st.last_rx_data or st.tx.pending():
            self._last_data = now  # data moving either way; a sender that hears no data is not idle
        if self._disc(now):
            return
        recovery = st.peer_reply_lost or st.peer_abandon or st.recovering
        answer_due = (len(st.rx.out) > undrained and st.peer_drained and not st.tx.pending()
                      and not self._pending_write and not recovery)  # REPLY_HOLD_S
        if self._hold and not (answer_due or settled or recovery):
            return  # another burst while I hold a reply (a duplicate decode, a late nod): the hold stands
        if st.sounding_due:  # FM: the answer waits for what the sounding says (the engine measures it: policy.sounded)
            from ..config import FS
            from . import probe

            self._build_at, self._hold = now + probe.n_samples() / FS, False
            return
        if not self.master:
            if settled or answer_due:
                self._build_at, self._hold = now + REPLY_HOLD_S, True  # poll() builds it; write() brings it forward
            else:
                self._build_at, self._hold = None, False
                self._queue(st.build(nod=True), now)  # a direct reply: where the peer looks for a nod
                st.answered()
            return
        # the caller: go on now, or after an idle backoff when neither side
        # has data. The idle poll is built when it goes, so data the host
        # writes meanwhile rides it (write() also brings it forward).
        # a burst while the idle poll waits is the callee's wake: answer it
        # at once even without data in it (its policy may have sent control only)
        woke = self._build_at is not None and not self._hold
        self._build_at, self._hold = None, False
        # the peer's reply was lost: it may hold data I never heard of. An
        # abandon re-sliced data the peer holds, maybe in a control-only
        # (escalated) burst: idling would leave it to wake me ~5 s later.
        # The same in a recovery (link.Station.recovering)
        busy = st.tx.pending() or st.last_rx_data or bool(self._pending_write) or woke or recovery
        if answer_due or (busy and settled):
            self._idle_wait = 0.0
            self._build_at, self._hold = now + REPLY_HOLD_S, True  # poll() builds it; write() brings it forward
        elif busy:
            self._idle_wait = 0.0
            self._queue(st.build(nod=True), now)  # a direct reply: where the peer looks for a nod
            st.answered()
        else:
            lo, hi = CHAT_KEEPALIVE_S if st.chat or st.peer_chat else KEEPALIVE_S
            if KEEPALIVE_DOUBLING:
                self._idle_wait = lo if not self._idle_wait else min(hi, 2 * self._idle_wait)
            else:
                self._idle_wait = self.rng.uniform(lo, hi)
            self._build_at = now + self._idle_wait

    @property
    def master(self) -> bool:
        """The caller: the station that retries (its link.Station's, once there is one)."""
        return self.station.master if self.station else self.state == CONNECTING

    # -- internals ---------------------------------------------------------------------

    def _queue(self, burst: B.TxBurst, when: float):
        self._out, self._due = burst, when

    def _refine_measured(self, rx: B.RxBurst):
        """Post-decode data-aided MER update before session-frame decisions (weak_path/build)."""
        if self.policy.measured is not None and hasattr(rx, "measure_data"):
            upd = rx.measure_data(self.policy.measured)
            if upd is not None:
                self.policy.update_measured(upd)

    def _heard(self, now: float):
        self._last_heard = now
        self._deadline = None
        self._quiet_from, self._wakes = now, 0

    def _disc(self, now: float) -> bool:
        """Queue a DISC if the host asked for one and all our data is acked."""
        if not self._want_disc or self.station.tx.pending():
            return False
        self._tries = 0
        self._disc_mode = self._session_mode()
        self._queue(self._disc_burst(), now)
        self.state = DISCONNECTING
        return True

    def _session_mode(self) -> str | None:
        """The robust control mode this session is running in, if it is: the
        mode of the peer's last burst my link took, else of my link's last
        burst (Station.last_sent: never a session frame), whichever is robust
        (policy.robust()). Before any link burst either way, the robust floor
        decides: at it (the caller's weak_path() at connect, or the callee
        following it), the policy's first connect retry's mode. None:
        session frames take the policy's connect_mode.

        A DISC goes in it, every try: in the cap's connect mode, a first
        DISC from a session at the robust floor went unanswered on weak
        paths and cost a 5.2 s timeout before the robust retry (13 of 28
        DISCs in 20 live sessions on AWGN -15/-16, hilat, poor and
        qrm-noise, only the last two answering it). The peer's last mode
        first: it got here, and on fast fading it is ROBUST_FAST, which a
        retry's connect_mode (ROBUST_CONNECT) would drop. The connect frames
        themselves decide nothing: a robust retry answered on a good path (a
        first CONNECT a scanning callee missed) starts at the bottom
        (_robust_start), and its first-turn DISC stays in the connect mode.
        The DISC_ACK answers in the DISC's mode (_session_burst)."""
        st = self.station
        sent = st.last_sent.submode if st.last_sent is not None else ""
        for mode in (self._rx_mode, sent):
            if mode and self.policy.robust(mode):
                return mode
        if not self._rx_mode and not sent and st.esc_floor >= L.MAX_ESCALATION:
            mode = self.policy.connect_mode(self.cap, 1)
            return mode if self.policy.robust(mode) else None
        return None

    def _wake_time(self) -> float | None:
        """Callee: when to break idle with queued data or a DISC, if it may.
        Only from idle: its last burst carried no data, so the caller's
        receive state is what this station last heard it ack and a fresh
        build is exact (link.Station.build). Not while a burst is queued."""
        st = self.station
        if (st is None or self.master or self.state != CONNECTED or self._out is not None
                or self._wakes >= (CHAT_WAKE_TRIES if st.chat or st.peer_chat else WAKE_TRIES)
                or st.last_sent is None):
            return None
        disc = self._want_disc and not st.tx.pending()
        if not self._wakes and not disc and (st.data_in_flight() or not st.tx.pending()):
            return None
        wait = self._wake_wait
        if disc and not self._wakes and st.peer_drained and not st.recovering:
            # the caller said its data ended and all of it is here, and my
            # last burst left it nothing to answer: it idles to a keepalive,
            # so the DISC goes after the guard alone, not the whole wake
            # wait (~5 s: LinBPQ ABORTs 3 s after DISCONNECT, #439). Only a
            # lost reply has the caller retry meanwhile: a collision then
            # costs a DISC try
            wait = WAKE_GUARD_S
        return max(self._quiet_from + wait, self._coalesce_until or float("-inf"))

    def _close(self, why: str, final: B.TxBurst | None = None, now: float = 0.0):
        """-> None. `final`: one last burst to send (a DISC_ACK)."""
        self._build_at, self._hold = None, False
        if self.state != CLOSED:
            self.events.append(f"DISCONNECTED {why}")
            if self.station is not None:
                self._log_stats("session", max(now, self._now), self._connected_at, {})
        self.state, self.close_reason = CLOSED, why
        self._out, self._due = (final, now) if final is not None else (None, None)
        if hasattr(self.policy, "front"):
            self.policy.front = self.policy.rx_front = True
        if hasattr(self.policy, "peer_const_env"):
            self.policy.peer_const_env = False
        if hasattr(self.policy, "single"):
            self.policy.single = False
        self._deadline = None
        return None

    def peer_turn(self) -> float:
        """The peer's turnaround, from the end of my burst to its reply keyed,
        that my reply timers allow: the t_turn it advertised, in a session;
        before one, mine (its CONNECT_ACK's isn't known yet). My own t_turn
        is what I advertise and my decode keeps to (engine._dd_budget)."""
        if self.state in (CONNECTED, DISCONNECTING) and self.peer_t_turn is not None:
            return self.peer_t_turn
        return self.t_turn

    def _connected(self, now: float):
        self.state = CONNECTED
        self._rx_mode, self._disc_mode = "", None
        self.station.now = now
        self._heard(now)
        self._last_data = self._connected_at = self._stats_since = now
        self._stats_prev = {}

    def _stats(self) -> dict:
        st = self.station
        return dict(st.stats, tx_bytes=st.tx.acked, rx_bytes=st.rx.reader.delivered,
                    tx_plain=st.tx.acked_plain, tx_wire=st.tx.acked_wire, rx_plain=st.rx.plain, rx_wire=st.rx.wire)

    def _log_stats(self, label: str, now: float, since: float, prev: dict):
        d = {k: v - prev.get(k, 0) for k, v in self._stats().items()}
        dt = max(now - since, 1e-9)
        cw = d.get("cw_new", 0) + d.get("cw_resend", 0)

        def ratio(k):  # uncompressed / compressed payload bytes
            return "%.2f" % (d[k + "_plain"] / d[k + "_wire"]) if d[k + "_wire"] else "-"
        log.info("%s %.0f s: tx %d B acked (%.0f bps, compression %s), rx %d B (%.0f bps, compression %s)"
                 " | data cw sent %d, %.0f%% resends | bursts heard %d, %d control lost | timeouts %d", label, dt,
                 d["tx_bytes"], 8 * d["tx_bytes"] / dt, ratio("tx"), d["rx_bytes"], 8 * d["rx_bytes"] / dt,
                 ratio("rx"), cw, 100 * d.get("cw_resend", 0) / max(cw, 1),
                 d.get("rx_ok", 0) + d.get("rx_lost", 0), d.get("rx_lost", 0), d.get("timeouts", 0))

    def _on_timeout(self, now: float):
        if self.state == CONNECTING and self._want_disc:
            self._close("CLIENT unconfirmed")  # the host gave up on the dial: no more tries
        elif self.state == CONNECTING:
            self._tries += 1
            tries = self._connect_limit()
            log.info("no answer to CONNECT %s, try %d of %d", self.peer, self._tries, tries)
            if self._tries >= tries:
                self._close("NO_ANSWER")
            else:
                self._queue(self._connect_burst(), now + self.rng.uniform(3.0, 5.0))
        elif self.state == DISCONNECTING:
            self._tries += 1
            log.info("no answer to DISC, try %d of %d", self._tries, DISC_TRIES)
            if self._tries >= DISC_TRIES or self._disc_last:
                if self._tries < DISC_TRIES:
                    log.info("no DISC retry: it would end past %.0f s from the first", DISC_BUDGET_S)
                self._close(f"{self._disc_why} unconfirmed")
            else:
                self._queue(self._disc_burst(), now)
        elif self.state == CONNECTED:
            if self._disc(now):
                # the host's DISCONNECT came while this burst (an idle poll)
                # was out: a DISC now, not poll retries until LINK_LOST (#439)
                return
            # an identical repeat only after a short burst: after a long one,
            # the lost reply is likelier and a poll recovers it for ~1 s
            # instead of the whole burst again (linksim: repeats of 12 s
            # bursts took 30% of the time on mpg)
            last = self.station.last_sent
            short = last is None or self._airtime(last.submode, len(last.slots), B.dup_ctl(last), last.front) <= REPEAT_MAX_S
            b = self.station.on_timeout(allow_repeat=short)
            if b is None:
                self._close(f"LINK_FAILED {self.station.fail_reason}")
            else:
                self._queue(b, now)

    def _airtime(self, submode: str, n_cw: int, dup: bool = False, front: bool | None = None, peer: bool = False) -> float | None:
        """policy.airtime (my link's bursts: policy.front), for a burst with or without the universal front
        (data2g.front; None: as policy.front): the front added or taken off, in a mode that can go without."""
        from .. import front as FR
        from ..config import FS
        from .modes import MODES, keeps_front

        airtime = self.policy.peer_airtime if peer else self.policy.airtime
        t = airtime(submode, n_cw, dup) if dup else airtime(submode, n_cw)
        if (t is None or front is None or not hasattr(self.policy, "front") or front == self.policy.front
                or not FR.ENABLED or submode not in MODES or keeps_front(MODES[submode])):
            return t  # (a policy without the flag: its own lengths)
        return t + (FR.ofdm_samples() if front else -FR.ofdm_samples()) / FS

    def band_search(self) -> bool:
        """In a session where I advertised CAP_NOFRONT: my receiver also runs its band searches (the peer's
        OFDM bursts may come without the front)."""
        return self.state in (CONNECTED, DISCONNECTING) and bool(self.local_caps() & F.CAP_NOFRONT)

    def local_caps(self) -> int:
        """This station's 16-bit capability bitmask for CONNECT / CONNECT_ACK."""
        from .. import front

        if self.caps is not None:
            return self.caps
        return ((F.CAP_NODS if (L.NOD and self.nods) else 0) | (F.CAP_NOFRONT if front.ENABLED and self.nofront else 0)
                | (F.CAP_SINGLE if singlecarrier.HF and self.single else 0))

    def local_req(self) -> int:
        """This station's 8-bit mandatory peer-constraint bitmask for CONNECT / CONNECT_ACK."""
        ce = F.REQ_TX_CONST_ENV if (self.tx_const_env and (F.SUPPORTED_REQ & F.REQ_TX_CONST_ENV)) else 0
        return self.req | ce

    # session frames: CONNECT uses the unified 20-byte COMPACT_CONNECT format
    # on all modes (key 0); CONNECT_ACK, CONNECT_NAK, DISC and DISC_ACK use a
    # control-only burst with T_SESS (key 0 for connect answers, session key for DISC).

    def _session_burst(self, direction: int, key: int, body: bytes, mode: str | None = None,
                       sub: int | None = None) -> B.TxBurst:
        """`mode`: an answer goes in the mode its frame came in (a caller that
        needed the robust connect mode hears its answer in it), unless this
        station may not send it: it is TX constant-envelope only and `mode` is
        OFDM, or `mode` is wider than its cap (a BW2300 caller's CONNECT at a
        BW500 station). Then it goes in its own connect mode (cross-mode
        CONNECT/CONNECT_ACK); otherwise the policy's, more robust on retries."""
        from .modes import CAP_HZ, MODES, is_cpm, width_hz

        is_connect = sub == F.CONNECT
        if mode in MODES and (width_hz(MODES[mode]) > CAP_HZ[self.cap]
                              or (self.local_req() & F.REQ_TX_CONST_ENV and not is_cpm(MODES[mode]))):
            mode = self.policy.connect_mode(self.cap, 0)
        mode = mode or self.policy.connect_mode(self.cap, self._tries,
                                                last=is_connect and self._tries == self._connect_limit() - 1)
        cpb = self.policy.ctl_payload_bytes(mode)
        if is_connect:
            slots = [B.Slot(B.COMPACT_CONNECT, 0, body + bytes(cpb - F.Connect.BYTES))]
        else:
            ctl = F.Control(F.Core(ftype=F.SESSION), {F.T_SESS: body}).pack(cpb)
            slots = [B.Slot(B.ctl_mask(direction, i, key), 0, p) for i, p in enumerate(ctl)]
        retry = f" try {self._tries + 1}" if (is_connect or body[0] == F.DISC) else ""
        log.info("TX %s %s x%d%s", _frame_desc(body, sub), mode, len(slots), retry)
        return B.TxBurst(mode, slots, 0, self.cap, connect_callee=self.peer if is_connect else "")

    def _connect_limit(self) -> int:
        return CONNECT_TRIES if self.connect_tries is None else self.connect_tries

    def _connect_burst(self) -> B.TxBurst:
        body = F.Connect(VERSION, self.call, self.peer, self._nonce, self.cap,
                         round(self.t_turn * 10), self.local_caps(), self.local_req()).pack()
        return self._session_burst(0, 0, body, sub=F.CONNECT)

    def _disc_burst(self) -> B.TxBurst:
        st = self.station
        return self._session_burst(st.direction, st.key, bytes([F.DISC]), self._disc_mode)

    def _session_frame(self, rx) -> dict | None:
        """Decode rx as a session frame addressed to this station, if it is one.
        What each state accepts:
          station exists   DISC / DISC_ACK from the peer under the session key
          CONNECTING       CONNECT_ACK / CONNECT_NAK, key 0
          any              CONNECT (unified 20 B under COMPACT_CONNECT): answered or refused
        A decode is memoised per slot (ModemRx), so each extra mask is a CRC check."""
        tries = []
        if self.station is not None:
            tries.append((self.station.peer, self.station.key))
        elif self.state == CONNECTING:
            tries.append((1, 0))
        if self.policy.ctl_payload_bytes(rx.submode) >= F.Connect.BYTES:
            p = rx.decode(0, B.COMPACT_CONNECT, 0, None)
            if p is not None:
                body = p[:F.Connect.BYTES]
                if why := _check_connect(body):
                    log.warning("RX malformed %s: dropped", why)
                    return None
                return {"key": 0, "sub": F.CONNECT, "body": body, "mode": rx.submode}
        for direction, key in tries:
            first = rx.decode(0, B.ctl_mask(direction, 0, key), 0, None)
            if first is None:
                continue
            core = F.Core.unpack(first)
            if core.ftype != F.SESSION:
                return None
            if core.n_ctl > rx.n_cw:
                log.warning("RX malformed session frame (%d control codewords in a burst of %d): dropped",
                            core.n_ctl, rx.n_cw)
                return None
            payloads = [first]
            for i in range(1, core.n_ctl):
                p = rx.decode(i, B.ctl_mask(direction, i, key), 0, None)
                if p is None:
                    return None
                payloads.append(p)
            try:
                body = F.Control.unpack(payloads).ext.get(F.T_SESS, b"")
            except ValueError as e:
                log.warning("RX malformed session frame (%s): dropped", e)
                return None
            if body and (why := _check_frame(body)):
                log.warning("RX malformed %s: dropped", why)
                return None
            return {"key": key, "sub": body[0], "body": body, "mode": rx.submode} if body else None
        return self._primed_frame(rx)

    def _robust_start(self, mode: str):
        """The connect frame that made this session came in a retry's mode
        (a robust one, policy.robust(), that is not the cap's connect mode: a
        policy may change mode among its retries, and by more than the try's
        number, which the callee does not know), so the cap's connect mode
        was not answered. If the path is why, the station starts at the top of the
        escalation floor: its control-only bursts in the robust mode from the
        first turn, the floor decaying as any does (link.FLOOR_DECAY_TURNS).
        Starting at the bottom, the caller's first bursts went in the OFDM
        fallback and reached the robust mode two timeouts (~15 s) later: 335
        unread OFDM bursts and 13% of the time of 160 sessions at -8 dB and
        under.

        One decision for the session, the caller's: from its reading of the
        CONNECT_ACK (policy.weak_path(): a first CONNECT lost to QRM or a
        scanning callee, on a good path, starts as any session does). The
        callee does not decide: it follows the mode of the caller's first
        burst (on_rx). Each side deciding from the frame it received, the two
        disagreed in 31 of about 450 retry-made sessions, four slower than
        either way and one failed. Nothing on the wire changes."""
        if mode == self.policy.connect_mode(self.cap, 0) or not self.policy.robust(mode):
            return
        if not self.station.master:
            if self.peer_req & F.REQ_TX_CONST_ENV:
                # a REQ_TX_CONST_ENV caller always connects in CPM regardless of path quality:
                # don't pin a linear callee to the robust floor on a strong path
                if self.policy.weak_path():
                    log.info("connected to const-env caller in %s on a weak path: starting at the robust floor", mode)
                    self.station.esc_floor = L.MAX_ESCALATION
            else:
                self._follow_start = True
        elif self.policy.weak_path():
            log.info("connected in %s on a weak path: starting at the robust floor", mode)
            self.station.esc_floor = L.MAX_ESCALATION
            self.policy.robust_started()

    def _primed_frame(self, rx) -> dict | None:
        """A connect frame that failed blind, retried primed (docs/arq.md §3a):
        the caller knows nearly all of its CONNECT_ACK (nonce, likely cap, t_turn
        and default caps/req=0), a listener a third of CONNECT (version, its own
        call, then default peer fields). Each still has to pass its CRC, score
        and validation."""
        if not (L.PRIME and hasattr(rx, "decode_known")):
            return None
        cpb = self.policy.ctl_payload_bytes(rx.submode)
        t10 = round(self.t_turn * 10)
        if self.state == CONNECTING and self.station is None:
            body = F.ConnectAck(self._nonce, self.cap, t10, F.DEFAULT_CAPS, 0).pack()
            t = F.Control(F.Core(ftype=F.SESSION), {F.T_SESS: body}).pack(cpb)
            if len(t) != 1:
                return None
            # Core (4) + T_SESS hdr (2) + subtype (1) + nonce (2) = 9 B known;
            # cap (1) + t_turn10 (1) + caps (2) + req (1) = 5 B unknown on hyp 2; trailing zero pad known
            known = b"\xff" * 9 + b"\0" * 5 + b"\xff" * (cpb - 14)
            for m in (b"\xff" * cpb, known):
                p = rx.decode_known(0, B.ctl_mask(1, 0, 0), t[0], m)
                if p is not None:
                    try:
                        body = F.Control.unpack([p]).ext.get(F.T_SESS, b"")
                    except ValueError:
                        body = b""
                    return self._primed_body(body, 0, rx)
            return None
        if self.state == LISTEN and cpb >= F.Connect.BYTES:
            t = F.Connect(VERSION, "", self.call, 0, self.cap, t10, F.DEFAULT_CAPS, 0).pack() + bytes(cpb - F.Connect.BYTES)
            for fields in ({"version", "callee", "cap", "t_turn10", "caps", "req"}, {"version", "callee"}):
                m = F.Connect.mask(fields) + b"\xff" * (cpb - F.Connect.BYTES)
                p = rx.decode_known(0, B.COMPACT_CONNECT, t, m)
                if p is not None:
                    return self._primed_body(p[:F.Connect.BYTES], 0, rx, sub=F.CONNECT)
        return None

    def _repeated_frame(self, rx, now: float) -> dict | None:
        """A one-codeword connect frame that failed blind and primed, combined
        with the failed ones before it (RxBurst.decode_repeat, docs/arq.md
        §3a): a CONNECT's retries are the same compact codeword (one nonce),
        and so are the CONNECT_ACKs that answer them. Ones more than
        REPEAT_GAP_S apart are not one CONNECT's."""
        if not (L.REPEAT and hasattr(rx, "decode_repeat")) or rx.n_cw != 1 or self.station is not None:
            return None
        if self.state == CONNECTING:
            mask = B.ctl_mask(1, 0, 0)
        elif self.state == LISTEN and self.policy.ctl_payload_bytes(rx.submode) >= F.Connect.BYTES:
            mask = B.COMPACT_CONNECT
        else:
            return None
        if now - self._repeat_at > REPEAT_GAP_S:
            rx.forget(L.REPEAT_SESSION_KEY)
        self._repeat_at = now
        p = rx.decode_repeat(0, mask, L.REPEAT_SESSION_KEY)
        if p is None:
            return None
        rx.forget(L.REPEAT_SESSION_KEY)
        if mask == B.COMPACT_CONNECT:
            return self._primed_body(p[:F.Connect.BYTES], 0, rx, "repeated", sub=F.CONNECT)
        try:
            body = F.Control.unpack([p]).ext.get(F.T_SESS, b"")
        except ValueError:
            body = b""
        return self._primed_body(body, 0, rx, "repeated")

    def _primed_body(self, body: bytes, key: int, rx, how: str = "primed", sub: int | None = None) -> dict | None:
        if sub == F.CONNECT:
            if why := _check_connect(body):
                log.info("RX %s session frame malformed (%s): dropped", how, why)
                return None
            log.info("RX %s %s", how, _frame_desc(body, F.CONNECT))
            return {"key": key, "sub": F.CONNECT, "body": body, "mode": rx.submode}
        if not body or (why := _check_frame(body)):
            log.info("RX %s session frame malformed (%s): dropped", how, why if body else "empty")
            return None
        log.info("RX %s %s", how, _frame_desc(body))
        return {"key": key, "sub": body[0], "body": body, "mode": rx.submode}

    def _on_session_frame(self, f: dict, now: float):
        body, key, sub = f["body"], f["key"], f["sub"]
        log.info("RX %s %s", _frame_desc(body, sub), f["mode"])
        if sub == F.CONNECT and len(body) >= F.Connect.BYTES and key == 0:
            c = F.Connect.unpack(body)
            caller, callee, nonce = c.caller, c.callee, c.nonce
            if callee != self.call.upper() and callee not in self.aliases:
                return
            if self.station is not None and not self.master and nonce == self._nonce:
                self._answer_mode = f["mode"]
                if self.station.peer_burst is None:
                    # no burst of the session heard yet: the caller starts on this ACK, in a retry's mode
                    # though mine answered the first try (it was lost), and I follow its first burst
                    self._robust_start(f["mode"])
                self._queue(self._accept_burst(), now)  # our ACK was lost: say it again
                return
            if (self.station is not None and not self.master and caller == self.peer
                    and self.state in (CONNECTED, DISCONNECTING)):
                # my caller dialed again: it gave up on our session (lost my
                # CONNECT_ACK and ran out of tries), so take the new one. Held
                # on air, the old one ignored it until link lost
                # (recordings/20261002-232711)
                self._close("PEER_RECONNECTED", now=now)
                self.state, self._want_disc, self._sent_disc_ack, self._tries = LISTEN, False, False, 0
                self.cap = self.own_cap  # not the old session's
            if self.state != LISTEN:
                busy = self.state in (CONNECTING, CONNECTED, DISCONNECTING)
                return self._refuse(c, f["mode"], NAK_BUSY if busy else NAK_NOT_LISTENING, now)
            if not (MIN_VERSION <= c.version <= MAX_VERSION):
                return self._refuse(c, f["mode"], NAK_VERSION, now, detail=(MIN_VERSION << 4) | MAX_VERSION)
            if bad_req := c.req & ~F.SUPPORTED_REQ:
                return self._refuse(c, f["mode"], NAK_CAPS, now, detail=bad_req)
            if self.accept_connect is not None and not self.accept_connect(caller, callee):
                return self._refuse(c, f["mode"], NAK_REFUSED, now)
            self.call = callee  # the call it dialed (the session key derives from it)
            self.peer, self._nonce, self.cap = caller, nonce, min(c.cap, self.cap)
            self.peer_t_turn = c.t_turn10 / 10
            self.peer_caps, self.peer_req = c.caps, c.req
            self.station = L.Station(1, self.policy, master=False, key=session_key(caller, self.call, nonce),
                                     cap=self.cap, max_misses=None, chat=self.chat,
                                     nod=self.nods, nod_peer=bool(c.caps & F.CAP_NODS),
                                     nofront_peer=bool(c.caps & F.CAP_NOFRONT),
                                     single=bool(self.local_caps() & c.caps & F.CAP_SINGLE))
            if hasattr(self.policy, "front"):  # (my link's OFDM bursts: data2g.front; the peer's to me)
                self.policy.front = not (c.caps & F.CAP_NOFRONT)
                self.policy.rx_front = not (self.local_caps() & F.CAP_NOFRONT)
            if hasattr(self.policy, "tx_const_env"):
                self.policy.tx_const_env = bool(self.local_req() & F.REQ_TX_CONST_ENV)
                self.policy.peer_const_env = bool(c.req & F.REQ_TX_CONST_ENV)
            if hasattr(self.policy, "single"):
                self.policy.single = bool(self.local_caps() & c.caps & F.CAP_SINGLE)
            self._follow_start = False
            self._robust_start(f["mode"])
            self._flush_writes()
            self._connected(now)
            self.events.append(f"CONNECTED {caller}")
            self._answer_mode = f["mode"]
            self._queue(self._accept_burst(), now)
        elif sub == F.CONNECT_ACK and self.state == CONNECTING and key == 0:
            a = F.ConnectAck.unpack(body)
            if a.nonce != self._nonce:
                return
            if bad_req := a.req & ~F.SUPPORTED_REQ:
                self._close(_nak_close_reason(NAK_CAPS, bad_req))
                return
            self.cap = min(a.cap, self.cap)
            self.peer_t_turn = a.t_turn10 / 10
            self.peer_caps, self.peer_req = a.caps, a.req
            self.station = L.Station(0, self.policy, master=True, key=session_key(self.call, self.peer, self._nonce),
                                     cap=self.cap, max_misses=None, chat=self.chat,
                                     nod=self.nods, nod_peer=bool(a.caps & F.CAP_NODS),
                                     nofront_peer=bool(a.caps & F.CAP_NOFRONT),
                                     single=bool(self.local_caps() & a.caps & F.CAP_SINGLE))
            if hasattr(self.policy, "front"):  # (my link's OFDM bursts: data2g.front; the peer's to me)
                self.policy.front = not (a.caps & F.CAP_NOFRONT)
                self.policy.rx_front = not (self.local_caps() & F.CAP_NOFRONT)
            if hasattr(self.policy, "tx_const_env"):
                self.policy.tx_const_env = bool(self.local_req() & F.REQ_TX_CONST_ENV)
                self.policy.peer_const_env = bool(a.req & F.REQ_TX_CONST_ENV)
            if hasattr(self.policy, "single"):
                self.policy.single = bool(self.local_caps() & a.caps & F.CAP_SINGLE)
            self._follow_start = False
            self._robust_start(f["mode"])
            self._flush_writes()
            self._connected(now)
            self.events.append(f"CONNECTED {self.peer}")
            if not self._disc(now):  # a dial the host gave up on, answered: DISC first
                self._queue(self.station.build(), now)
        elif sub == F.CONNECT_NAK and self.state == CONNECTING and key == 0:
            n = F.ConnectNak.unpack(body)
            if n.nonce == self._nonce:
                self._close(_nak_close_reason(n.reason, n.detail))
        elif sub == F.DISC and self.station is not None and key == self.station.key:
            # also when already closed: our DISC_ACK may have been lost
            self._heard(now)
            self._close("PEER",
                        final=self._session_burst(self.station.direction, key, bytes([F.DISC_ACK]), f["mode"]), now=now)
        elif sub == F.DISC_ACK and self.state == DISCONNECTING and key == self.station.key:
            self._close(self._disc_why)

    def _refuse(self, c: F.Connect, mode: str, reason: int, now: float, detail: int = 0):
        """A CONNECT_NAK for this CONNECT, unless a burst of the session's own
        is queued (that goes; the caller's next try is refused instead)."""
        log.info("refusing CONNECT from %s: %s", c.caller, _nak_close_reason(reason, detail))
        if self._out is None:
            self._nak = self._session_burst(1, 0, F.ConnectNak(c.nonce, reason, detail).pack(), mode)
            self._queue(self._nak, now)

    def _accept_burst(self) -> B.TxBurst:
        body = F.ConnectAck(self._nonce, self.cap, round(self.t_turn * 10), self.local_caps(), self.local_req()).pack()
        return self._session_burst(1, 0, body, self._answer_mode)

    def _flush_writes(self):
        if self._pending_write:
            self.station.write(bytes(self._pending_write))
            self._pending_write.clear()


FRAME_NAMES = {F.CONNECT: "CONNECT", F.CONNECT_ACK: "CONNECT_ACK", F.CONNECT_NAK: "CONNECT_NAK",
               F.DISC: "DISC", F.DISC_ACK: "DISC_ACK"}
FRAME_BYTES = {F.CONNECT_ACK: F.ConnectAck.BYTES, F.CONNECT_NAK: F.ConnectNak.BYTES,
               F.DISC: 1, F.DISC_ACK: 1}


def _check_connect(body: bytes) -> str | None:
    """What is wrong with a CRC-valid compact CONNECT payload, or None."""
    if len(body) < F.Connect.BYTES:
        return f"CONNECT of {len(body)} B"
    try:
        c = F.Connect.unpack(body)
    except ValueError as e:
        return f"CONNECT: {e}"
    if c.cap > 2:
        return f"CONNECT: cap code {c.cap}"
    if not c.caller or " " in c.caller:  # the host's CONNECTED line is split on spaces
        return f"CONNECT: caller {c.caller!r}"
    return None


def _check_frame(body: bytes) -> str | None:
    """What is wrong with a CRC-valid T_SESS frame body, or None. Only
    CONNECT_ACK, CONNECT_NAK, DISC and DISC_ACK ride in T_SESS (CONNECT uses
    COMPACT_CONNECT). A bad one is dropped as if it had not decoded."""
    name = FRAME_NAMES.get(body[0], f"session frame {body[0]}")
    need = FRAME_BYTES.get(body[0])
    if need is None:
        return "CONNECT in T_SESS" if body[0] == F.CONNECT else name
    if len(body) < need:
        return f"{name} of {len(body)} B"
    if body[0] == F.CONNECT_ACK and (cap := F.ConnectAck.unpack(body).cap) > 2:
        return f"{name}: cap code {cap}"
    return None


def _frame_desc(body: bytes, sub: int | None = None) -> str:
    if sub == F.CONNECT:
        out = "CONNECT"
        if len(body) >= F.Connect.BYTES:
            try:
                out += " {}>{}".format(*F.Connect.calls(body))
            except ValueError:
                pass
        return out
    return FRAME_NAMES.get(body[0], f"session frame {body[0]}")
