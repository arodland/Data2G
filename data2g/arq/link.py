"""ARQ link core (docs/arq.md §3-§6, §9a, §10): one station's data
transfer state for both directions, independent of the PHY.

Station.build() -> the next TxBurst; Station.handle(rx) takes a received
burst (burst.RxBurst); on_timeout() is the master's retry. The mode
choice comes from a Policy (declared here; policy.GearShifter on air).

Accounting rules, all from docs/arq.md §10 (the failure to design out is
two stations that hear each other fine and exchange bursts forever
because they disagree about state):

- Seqs are unbounded ints here; 7 bits on the wire, unwrapped against a
  known anchor (the receiver's cumulative, the sender's base).
- Every data codeword's CRC mask includes its direction, seq,
  compression and abandon epoch (burst.data_mask, the mask_id an
  RxBurst decodes under), so a slot mapped
  to the wrong seq, taken under the wrong T_COMP flag or from an older
  slicing fails its CRC: accounting errors can cost progress, never
  correctness.
- A control that passes its CRC but is malformed is dropped like one
  that failed (Station._check), before any state changes.
- The resend list is a pure function of one snapshot, the reply the
  sender acted on, which both sides hold (Station._snapshots).
- RVs and the new-codeword start seq are explicit (extensions).
- A burst whose control codewords do not all decode is discarded
  whole and not answered.
- Watchdog: turns with the peer's control decoded but no progress while
  this station has data outstanding lead to resync (abandon from the
  base, drop soft bits); resyncs without progress to FAILED.

Native: arq/link.hpp (Station, TxSide, RxSide).
"""

import logging
import os
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, field, replace

from . import frames as F
from . import nod as nodmod
# the PHY abstraction; named here too, for link's callers
from .burst import COMPACT_CONNECT, EPOCH_MOD, RxBurst, Slot, TxBurst, ctl_mask, data_mask, dup_ctl  # noqa: F401
from .frames import SEQ_MOD, WINDOW
from .modes import MODES, REC_EXT, decode as decode_rec, is_cpm, is_single, rec_code, rec_number

NO_PROGRESS_TURNS = 8
RESYNCS_BEFORE_FAIL = 3
REPEATS_BEFORE_SHRINK = 1
MAX_ESCALATION = 4
FLOOR_DECAY_TURNS = 4  # clean turns (no escalation) that lower the escalation floor by one
# primed retries of a failed control codeword at most (§3a), each one decode;
# DATA2G_PRIME_TRIES for studies
PRIME_TRIES = int(os.environ.get("DATA2G_PRIME_TRIES", "6"))
# extensions a short control codeword (CPM) sheds first when it can't hold
# everything, least useful first. None is state the peer must agree on, except
# T_REPLY (kept unconditionally across bursts, docs/arq.md §8a): shed, it says
# none first (Station._shed), and left out altogether the peer keeps its last
OPTIONAL_TLVS = (F.T_BUFFER, F.T_CHAT, F.T_REPLY, F.T_DUPCTL, F.T_PLACE)
LINK_LOST_MISSES = 12  # consecutive timeouts; the session layer adds its 90 s bound
# DATA2G_COMPRESS=0: send every codeword raw (for testing); compressed ones are still received
COMPRESS = os.environ.get("DATA2G_COMPRESS", "1") != "0"
# DATA2G_INLINE=0: never send a codeword in the control's padding (T_INLINE; for A/B runs); still received
INLINE = os.environ.get("DATA2G_INLINE", "1") != "0"
# DATA2G_PRIME=0: no primed retry of a peer control that failed blind (docs/arq.md §3a; for A/B runs)
PRIME = os.environ.get("DATA2G_PRIME", "1") != "0"
# DATA2G_REPEAT=0: a failed control is not combined with the failed ones before it (docs/arq.md §3a; for A/B runs)
REPEAT = os.environ.get("DATA2G_REPEAT", "1") != "0"
# DATA2G_NOD (default 1; 0 turns it off, for A/B): a CPM control-only reply
# whose content is in the codebook goes as a nod to a peer that advertised
# CAP_NODS in CONNECT/CONNECT_ACK (docs/arq.md §3b)
NOD = os.environ.get("DATA2G_NOD", "1") != "0"
# After a lost nod, full replies for 2^(n-1) of my bursts (n lost in a row), at most NOD_HOLD_MAX (#403)
NOD_HOLD_MAX = 8
_UNKNOWN = -1  # the reply recommendation the peer holds: not known to me
NOD_MODE = "fsk16r25-r1/3"  # the mode a nod's control is packed and named in (its grid's control codeword)
# soft-bit store keys of controls kept for that (RxBurst.decode_repeat): the link's, the session's connect frames
REPEAT_KEY, REPEAT_SESSION_KEY = ("rep", 1, 0), ("rep", 2, 0)
# predictor.CONSTS keys in Policy.measured, for stored HARQ reception quality (RxSide.harq)
MI_KEYS = ("mi_gray-qam4", "mi_gray-qam16", "mi_c64-snr18", "mi_c256-snr26")
# cap per-seq HARQ history at the watchdog's resync window (resync clears rx.harq; bounds growth when tx is idle)
HARQ_MAX_TX = NO_PROGRESS_TURNS
# core word fields, most significant first (frames.Core.pack): widths
CORE_BITS = (2, 2, 3, 3, 7, 1, 6, 6, 2)

ACTIVE, FAILED = "active", "failed"

log = logging.getLogger("data2g.link")


def unwrap(s7: int, anchor: int) -> int:
    """The absolute seq = s7 (mod SEQ_MOD) nearest `anchor`, in
    [anchor - SEQ_MOD/2, anchor + SEQ_MOD/2)."""
    d = (s7 - anchor) % SEQ_MOD
    if d >= SEQ_MOD // 2:
        d -= SEQ_MOD
    return anchor + d


# --- the policy ----------------------------------------------------------------------

class Policy:
    """Everything Station, Session and Engine ask of the mode choice:
    policy.GearShifter on air; tests and scripts/linksim.py subclass it with
    simpler ones. choose, payload_bytes and rv_cycle are required (Session
    also needs connect_mode and airtime); the rest default to having no
    opinion. Native: arq::Policy (link.hpp), whose has_*() say which
    defaults a policy keeps."""

    # -- link.Station

    def choose(self, station: "Station", escalation: int) -> tuple[str, int]:
        """-> (submode name, max codewords) for this station's next burst."""
        raise NotImplementedError

    def payload_bytes(self, submode: str) -> int:
        raise NotImplementedError

    def ctl_payload_bytes(self, submode: str) -> int:
        """A control codeword's payload (CPM carries control in a short one)."""
        return self.payload_bytes(submode)

    def max_ctl(self, submode: str) -> int:
        return F.MAX_CTL

    def rv_cycle(self, submode: str) -> int:
        """Distinct RVs the submode's code has (4 LDPC, 1 polar)."""
        raise NotImplementedError

    def recommend(self, station: "Station") -> tuple[int, int, int | None]:
        """-> (data mode, size hint, reply mode or None): what the peer
        should send me next (§8), as the core word's codes."""
        return 0, 1, None

    want_dup = False  # ask the peer to duplicate its next data burst's control (T_DUPCTL)

    def outcome(self, submode: str, decoded: int, sent: int, usable: bool | None = None):
        """After each received burst: its first-transmission codewords
        decoded of those sent, `usable`: its control decoded (the gear
        shifter's online correction)."""

    def update_measured(self, measured: dict):
        """Refine the last burst's measurements after decoding (data-aided MER)."""

    # for the log
    measured: dict | None = None  # the peer's last burst, as measured

    def mode_name(self, rec: int) -> str:
        """A recommendation code's mode."""
        return str(rec)

    def airtime(self, submode: str, n_cw: int, dup: bool = False) -> float | None:
        """A burst's seconds on air (`dup`: its control twice), as my link sends it (GearShifter.front: the
        universal front on OFDM bursts); None: unknown, left out of the log. Session needs it."""
        return None

    # -- session.Session

    def peer_airtime(self, submode: str, n_cw: int, dup: bool = False) -> float | None:
        """airtime of a burst of the peer's (FM: its data's band is not mine's)."""
        return self.airtime(submode, n_cw, dup)

    def connect_mode(self, cap: int, tries: int = 0, last: bool = False) -> str:
        """The mode of session frames at bandwidth cap `cap`, `tries` retries
        in; `last`, a CONNECT's last try."""
        raise NotImplementedError

    def peer_connect_mode(self, cap: int) -> str:
        """The peer's first-try connect / ID-frame mode at cap `cap`."""
        return self.connect_mode(cap)

    def weak_path(self) -> bool:
        """Session._robust_start, the caller's: whether the peer's last burst
        as measured (a CONNECT_ACK in a retry's robust mode) says the path is
        why the cap's connect mode was not answered. No opinion: it was not
        (as robust()'s: neither side of such a policy's session starts at
        the floor; True here with robust() False started the caller alone)."""
        return False

    def robust_started(self):
        """Session._robust_start, the caller's: the session starts at the
        robust floor (a policy may then ask for its first data cautiously)."""

    def robust(self, submode: str) -> bool:
        """Whether `submode` is a robust control mode (the callee follows a
        caller whose first burst comes in one)."""
        return False

    def reply_hold(self, station: "Station", burst: "TxBurst") -> float | None:
        """Seconds past t_turn to wait for a reply to `burst` (None:
        session.REPLY_START_S alone)."""
        return None

    def next_capacity(self, station: "Station") -> int | None:
        """Payload bytes the next data burst will carry (None: unknown; the
        session's write coalescing and the host's BUFFER)."""
        return None

    # -- engine.Engine

    def observe(self, measured: dict, submode: str, now: float):
        """The receiver's measurements of a peer burst."""

    def observe_nod(self, now: float):
        """A nod of the peer's heard (no measurements: docs/arq.md §3b)."""

    def observe_energy(self, snr_db: float, now: float):
        """A peer burst's in-band SNR from its power alone, heard or not."""

    def heard_start(self, whole: bool):
        """FM (arq.place): whether the start of the peer's burst was heard, or its header's copy alone."""

    def shorten(self, submode: str, max_cw: int, queued: int) -> tuple[str, int]:
        """choose's answer once more, for a burst of `queued` new bytes and no resends."""
        return submode, max_cw

    def sound_now(self, queued: int) -> bool:
        """FM (arq.place): whether my next burst has a sounding behind it, `queued` bytes waiting to go."""
        return False

    def place_request(self) -> tuple[bytes, bool] | None:
        """FM: T_PLACE for my next burst, and whether to repeat it though the peer has it."""
        return None

    def take_place(self, b: bytes):
        """FM: the peer's T_PLACE."""

    def place_for(self, submode: str):
        """FM: the place.Place my burst in `submode` goes in; None: an ordinary burst."""
        return None

    def sounded(self, analysis: dict):
        """FM: the peer's sounding, as probe.analyse measured it."""

    def expected_reply(self) -> tuple[str, float] | None:
        """The burst I asked the peer for last: its mode and seconds on air."""
        return None


# --- the two directions -----------------------------------------------------------

@dataclass
class Codeword:
    seq: int
    start: int  # stream offset of its first byte
    length: int
    submode: str
    payload: bytes
    heard: int = 0  # sends in bursts the peer is known to have decoded (sets the RV)
    comp: bool = False  # payload is deflate of the stream bytes (T_COMP)
    cstart: int = 0  # offset in the delivered stream (hist) where its bytes begin
    first_bn: int = -1  # my burst number that sent it new
    comp_known: bool = False  # the peer acted on first_bn: it holds the flag, resends omit it
    inlined: bool = False  # first_bn carried it in its control (T_INLINE): no soft bits held, a resend is RV 0


class TxSide:
    """This station's data going out."""

    def __init__(self):
        self.buf = bytearray()  # stream bytes from self.buf_off on
        self.buf_off = 0
        self.stream_end = 0  # next stream byte not yet in a codeword
        self.cws: dict[int, Codeword] = {}  # outstanding (sent, not acked)
        self.base = 0  # first unacked seq
        self.next = 0  # next new seq
        self.ack: tuple[int, frozenset] | None = None  # (cum, received) acted on
        self.acked = 0  # stream bytes acked (host bytes and their record length bytes)
        # acked payload bytes, as sent and uncompressed (a raw codeword's padding counts in both)
        self.acked_wire = self.acked_plain = 0
        # the stream as the peer will deliver it (raw codewords with their
        # padding): compression's history, from offset hist_off on
        self.hist = bytearray()
        self.hist_off = 0
        # stream offsets where records start, from the one buf_off falls in
        # (clean() cuts only there), and each one's host offset
        self.recs: list[int] = []
        self.rec_host: list[int] = []
        self.written = 0  # host bytes written: the next one's host offset
        self.mark = 0  # stream offset of the first byte written after the last clean()
        # clean(): host offsets [from, to) on air, not acked, and to's stream offset
        self.limbo: tuple[int, int, int] | None = None
        # the limbo settled, for the host: host offsets (from, split, to), delivered before split
        self.cleaned: tuple[int, int, int] | None = None

    def write(self, data: bytes):
        r = F.to_records(data)
        self.recs += range(self._end(), self._end() + len(r), 256)
        self.rec_host += range(self.written, self.written + len(data), 255)
        self.written += len(data)
        self.buf += r

    def pending(self) -> bool:
        return bool(self.cws) or self.unsent() > 0

    def unsent(self) -> int:
        """Stream bytes written but in no codeword yet."""
        return self.buf_off + len(self.buf) - self.stream_end

    def unacked(self) -> int:
        """Stream bytes the peer has not acked, sent or not (buf holds
        them from the first unacked codeword on)."""
        return len(self.buf)

    def on_ack(self, cum: int, received: frozenset) -> bool:
        """-> whether the base advanced. cum must lie in [base, next]."""
        if not self.base <= cum <= self.next:
            raise ProtocolError(f"peer cumulative {cum} outside [{self.base}, {self.next}]")
        advanced = cum > self.base
        for s in range(self.base, cum):
            if c := self.cws.pop(s, None):
                self.acked += c.length
                self.acked_wire += len(c.payload)
                self.acked_plain += c.length if c.comp else len(c.payload)
        self.base = cum
        self.ack = (cum, frozenset(s for s in received if cum < s < self.next))
        keep = min((c.start for c in self.cws.values()), default=self.stream_end)
        del self.buf[: keep - self.buf_off]
        self.buf_off = keep
        n = max(0, bisect_right(self.recs, keep) - 1)
        del self.recs[:n], self.rec_host[:n]
        keep = min((c.cstart for c in self.cws.values()), default=self.hist_off + len(self.hist)) - F.HIST
        if keep > self.hist_off:
            del self.hist[: keep - self.hist_off]
            self.hist_off = keep
        if self.limbo is not None and self._limbo_start(self.limbo[2]) == self.limbo[2]:
            self._settle(self.limbo[2])  # all of it acked
        return advanced

    def new_codeword(self, submode: str, pb: int, compress: bool, bn: int) -> Codeword:
        """The next `pb` bytes of stream as seq `next`, or (`compress`)
        more of it deflated into `pb` bytes when that carries more."""
        i = self.stream_end - self.buf_off
        n = min(pb, len(self.buf) - i)
        payload, comp = bytes(self.buf[i:i + n]) + bytes(pb - n), False
        if compress and (fit := F.deflate_fit(bytes(self.hist[-F.HIST:]), bytes(self.buf[i:i + 16 * pb]), pb)):
            n, z = fit
            payload, comp = z + bytes(pb - len(z)), True
        c = Codeword(self.next, self.stream_end, n, submode, payload, comp=comp,
                     cstart=self.hist_off + len(self.hist), first_bn=bn)
        self.hist += self.buf[i:i + n] if comp else payload
        self.cws[c.seq] = c
        self.next += 1
        self.stream_end += n
        return c

    def missing(self) -> list[int]:
        """Unacked seqs per the acted-on reply only, ascending (§4).
        None before any reply: there is no snapshot to map them by."""
        if self.ack is None:
            return []
        cum, received = self.ack
        return [s for s in range(cum, self.next) if s not in received]

    def abandon(self) -> int:
        """Re-slice from the base (§4 mode change, §10 resync). -> A.

        Forgets the acted-on reply: it describes the stream before the
        abandon, and resends mapped against it would disagree with the
        receiver's snapshot (caught by tests/test_arq.py: resends of the
        re-sliced codewords cited the pre-abandon reply). No resends until
        a reply to a post-abandon burst arrives, as before the first reply."""
        a = self.base
        lo = None if self.limbo is None else self._limbo_start(self.limbo[2])
        if a in self.cws:
            self.stream_end = self.cws[a].start
            del self.hist[self.cws[a].cstart - self.hist_off:]
        self.cws.clear()
        self.next = a
        self.ack = None
        if lo is not None:
            self._settle(lo)  # abandons are made against an exact ACK: nothing from the base on arrived
        return a

    def clean(self, upto: int | None = None) -> tuple[int, int, int, int] | None:
        """CLEANTXBUFFER: drop the bytes never on air, but finish a record
        begun on air (the peer would join the next to it); `upto`: only those
        before host offset upto. -> host offsets (dropped from, to, limbo
        from, to), or None (LATE: a byte at or past upto is on air or
        finishes a record that is). The limbo is on air, not acked: settled
        by the next ACK that covers it or the next abandon (Station abandons
        for it). Without one it is empty, at the drop."""
        cut = self._rec(self.stream_end)
        drop = self._hoff(cut)
        if upto is not None and upto < drop:
            return None
        drop_to = self.written if upto is None else min(upto, self.written)
        self._cut(cut, self._split(drop_to))
        if self.limbo is None and (lo := self._limbo_start(cut)) < cut:
            self.limbo = (self._hoff(lo), drop, cut)
        self.mark = cut
        lf, lt = self.limbo[:2] if self.limbo is not None else (drop, drop)
        return drop, drop_to, lf, lt

    def end_limbo(self) -> tuple[int, int, int] | None:
        """The session ended with the limbo unsettled. -> host offsets
        (from, split, to): delivered before split (records acked whole), the
        rest on air but unacked, fate unknown. None without a limbo."""
        if self.limbo is None:
            return None
        f, t, _ = self.limbo
        acked = self.cws[self.base].start if self.base in self.cws else self.stream_end
        self.limbo = None
        return f, max(f, self.rec_host[bisect_right(self.recs, acked) - 1]), t

    def queued(self, vara: bool = False) -> tuple[int, int]:
        """(unsent, unacked) host bytes, as unsent() and unacked() count stream
        bytes. `vara`: only those written after the last clean()."""
        lo = self.mark if vara else 0
        return self._host_from(max(self.stream_end, lo)), self._host_from(max(self.buf_off, lo))

    def _end(self) -> int:
        return self.buf_off + len(self.buf)

    def _host_from(self, x: int) -> int:
        """Host bytes from stream offset x to the end: the length bytes of records starting there left out."""
        return self._end() - x - (len(self.recs) - bisect_left(self.recs, x))

    def _rec(self, x: int) -> int:
        """The first record start at or after stream offset x (the stream's end if none)."""
        i = bisect_left(self.recs, x)
        return self.recs[i] if i < len(self.recs) else self._end()

    def _hoff(self, x: int) -> int:
        """The host offset of stream offset x, a record start or the stream's end."""
        i = bisect_left(self.recs, x)
        return self.rec_host[i] if i < len(self.recs) else self.written

    def _split(self, h: int) -> int:
        """The stream offset of host offset h, never on air: the record it
        falls in is split there (each part its own length byte)."""
        if h >= self.written:
            return self._end()
        i = bisect_right(self.rec_host, h) - 1
        if self.rec_host[i] == h:
            return self.recs[i]
        s, k = self.recs[i], h - self.rec_host[i]
        j = s - self.buf_off
        n = self.buf[j]
        self.buf[j:j + 1 + k] = bytes([k]) + self.buf[j + 1:j + 1 + k] + bytes([n - k])
        self.recs[i + 1:] = [s + 1 + k] + [r + 1 for r in self.recs[i + 1:]]
        self.rec_host.insert(i + 1, h)
        return s + 1 + k

    def _cut(self, lo: int, hi: int):
        """Delete whole records [lo, hi), all past stream_end (host offsets stay)."""
        del self.buf[lo - self.buf_off:hi - self.buf_off]
        i, j = bisect_left(self.recs, lo), bisect_left(self.recs, hi)
        self.recs[i:] = [r - (hi - lo) for r in self.recs[j:]]
        del self.rec_host[i:j]

    def _limbo_start(self, cut: int) -> int:
        """Where the unacked records before stream offset `cut` begin (cut: none)."""
        return min(self._rec(self.cws[self.base].start), cut) if self.base in self.cws else cut

    def _settle(self, lo: int):
        """The limbo from stream offset `lo` on never arrived: drop it."""
        f, t, cut = self.limbo
        split = self._hoff(lo) if lo < cut else t
        self._cut(lo, cut)
        self.mark -= cut - lo
        self.limbo, self.cleaned = None, (f, split, t)


class RxSide:
    """The peer's data coming in."""

    def __init__(self):
        self.cum = 0
        self.buf: dict[int, tuple[bytes, bool]] = {}  # held above cum: (payload, compressed)
        self.submode: str | None = None  # submode of buffered / HARQ codewords
        # undecoded seqs >= cum with soft bits stored: seq -> [(rv, (mi0, mi1, mi2, mi3)), ...]
        self.harq: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
        self.reader = F.RecordReader()
        self.out = bytearray()
        self.hist = b""  # the last HIST stream bytes delivered (compression's history)
        self.wire = self.plain = 0  # delivered payload bytes, as received and inflated
        # seqs flagged compressed by a control decoded here (its data slot may
        # have failed): a resend after the sender knows that omits the bit
        self.comp_seqs: set[int] = set()

    def accept(self, seq: int, payload: bytes, comp: bool = False) -> bool:
        """-> whether new bytes were delivered. `comp`: deflated (T_COMP),
        inflated in seq order, primed with the stream delivered before it."""
        if seq < self.cum or seq in self.buf or seq >= self.cum + WINDOW:
            return False
        self.harq.pop(seq, None)
        self.buf[seq] = (payload, comp)
        delivered = False
        while self.cum in self.buf:
            p, z = self.buf.pop(self.cum)
            self.harq.pop(self.cum, None)
            self.comp_seqs.discard(self.cum)
            self.wire += len(p)
            if z:
                try:
                    p = F.inflate(self.hist, p)
                except ValueError as e:
                    raise ProtocolError(f"seq {self.cum}: {e}") from None
            self.plain += len(p)
            self.hist = (self.hist + p)[-F.HIST:]
            self.out += self.reader.feed(p)
            self.cum += 1
            delivered = True
        if not self.buf and not self.harq:
            self.submode = None
        return delivered

    def abandon(self, a: int) -> list[int]:
        """Drop what was buffered at or above max(a, cum). -> dropped seqs."""
        lo = max(a, self.cum)
        gone = [s for s in self.buf if s >= lo]
        for s in gone:
            del self.buf[s]
        for s in [s for s in self.harq if s >= lo]:
            del self.harq[s]
        if not self.buf and not self.harq:
            self.submode = None
        self.comp_seqs = {s for s in self.comp_seqs if s < lo}
        return gone


class ProtocolError(Exception):
    pass


# --- one station ------------------------------------------------------------------

@dataclass
class Station:
    direction: int  # 0 caller, 1 callee: this station's data direction
    policy: Policy
    master: bool = False  # the caller: the only one that retries (§6)
    key: int = 0  # session key: every CRC mask includes it (§2)
    max_misses: int | None = LINK_LOST_MISSES  # None: the session's clock decides (90 s)
    cap: int = 2  # session bandwidth cap code (0: 500 Hz, 1: 1200, 2: none); for the policy
    single: bool = False  # CAP_SINGLE agreed: Core.recommend by the cap's own table (modes.SINGLE_TABLES)
    last_rx_data: bool = False  # the peer's last handled burst carried data slots
    peer_recommend: int | None = None  # the peer's recommendation for my next burst (§8)
    peer_size_hint: int = 1
    chat: bool = False  # my host's CHAT ON
    peer_chat: bool = False  # the peer's, from its last burst
    peer_queued: int = 0  # bytes the peer had queued at its last burst (T_BUFFER, chat only)
    # the reply hold (session.REPLY_HOLD_S) and its mirror: where the peer's queued data ended (the new data end
    # of its last burst with T_DRAINED; None once new data goes past it), and where mine did. The hold waits for
    # delivery to reach that end, whichever burst completes it (a resend says no T_DRAINED)
    _peer_drained_at: int | None = None
    _drained_at: int | None = None
    sent_drained: bool = False  # my latest built carried data toward my drained end: the peer may hold its reply
    peer_wants_dup: bool = False  # the peer asked for duplicated control (T_DUPCTL)
    peer_reply_lost: bool = False  # the peer's last burst said its previous reply was lost, or may have crossed mine
    peer_abandon: bool = False  # the peer's last burst carried T_ABANDON: it holds re-sliced data
    peer_reply_recommend: int | None = None  # ... for my control-only bursts
    now: float | None = None  # the caller's clock, set by session.Session (None: the shifter's fixed gap_s)
    tx_end: float | None = None  # build(): when the burst being built should end, for the shifter (_tx_end)
    tx: TxSide = field(default_factory=TxSide)
    stats: Counter = field(default_factory=Counter)  # for the log: cw_new, cw_comp, cw_resend, rx_ok, rx_lost, timeouts
    rx: RxSide = field(default_factory=RxSide)
    state: str = ACTIVE
    fail_reason: str = ""
    bursts_sent: int = 0
    last_sent: TxBurst | None = None
    peer_burst: int | None = None  # 3-bit seq of the last peer burst decoded
    reply_lost: bool = False
    misses: int = 0  # consecutive timeouts
    reply_escalation: int = 0  # consecutive peer repeats/polls: my replies are lost
    # the escalation the last recovery took: the next drop starts there
    # instead of climbing the whole ladder again (at MPP -8 each drop took
    # 4 polls until the session's clock ran out)
    esc_floor: int = 0
    _clean: int = 0  # clean turns since the floor last moved
    _sent_esc: int = 0  # the escalation my last built burst went at
    no_progress: int = 0
    resyncs: int = 0
    resync_due: bool = False
    _snapshots: dict = field(default_factory=dict)  # my burst number -> (cum, received) as conveyed
    _sent_seqs: dict = field(default_factory=dict)  # my burst number -> data seqs in it
    # peer burst seq whose ACK my tx side holds; starts at 7, which no peer
    # burst carries before one has been decoded (peers start at 0)
    _acted_on: int = F.BURST_MOD - 1
    # my bursts by absolute number: the latest built, and the latest the
    # peer acted on. -1: the virtual burst before the first (seq 7).
    _latest: int = -1
    _confirmed: int = -1
    _abandon: bytes | None = None  # my pending abandon TLV, until the peer applies it
    _abandon_bursts: set = field(default_factory=set)  # my burst seqs that carried it
    _abandon_epoch: int = 0
    _peer_epoch: int = 0  # the last peer abandon epoch applied
    _stale: bool = False  # the peer may have received more of my data than the last burst handled ACKs (§4)
    # primed reception (§3a): the peer's last control stream per kind (False:
    # control only, True: with data) and its header (submode, n_cw), the seq
    # its next new codeword takes, and whether my latest burst went again
    # identical (a repeat: the peer may set reply_lost)
    _peer_ctl: dict = field(default_factory=dict)
    _peer_last: tuple | None = None  # (its last control stream, its header)
    _peer_next: int | None = None
    _repeated: bool = False
    _asked_dup: bool = False  # my latest burst carried T_DUPCTL
    _asked: tuple = (None, None)  # my latest build's recommendations as the peer has them: its data mode, its reply modes
    _last_stream: bytes = b""  # the control stream _read_control read last
    _primed_ctl: bool = False  # ... and only a primed retry read it
    _answered: bool = False  # answered() since the last burst handled: a repeat of it means my reply was lost
    # nods (docs/arq.md §3b): on for this session (a session's station), and
    # their anchors: per burst of mine, what it said (cum, recommend, acted-on
    # seq, the end of its new data, the kept fields); per peer burst seq, the
    # same as decoded and which burst of mine it acted on
    nod: bool = False
    nod_peer: bool = False  # the peer hears nods (CAP_NODS in CONNECT/CONNECT_ACK): mine may go to it
    _nod_out: tuple | None = None  # my last nod, its fate not yet known: (my bn, the peer seq it answered)
    _nod_lost: int = 0  # my nods lost in a row
    _nod_hold: int = 0  # my first bn that may nod again after a lost one
    # the peer runs its band searches in this session (CAP_NOFRONT): my OFDM bursts go without the front
    nofront_peer: bool = False
    _sent_ctl: dict = field(default_factory=dict)  # my bn -> (cum, recommend, acted-on seq, new end | None, _kept)
    _peer_ctl_core: dict = field(default_factory=dict)  # seq -> (cum 7-bit, recommend, my bn acted on, new end | None)
    _rx_new_end: int | None = None  # the last peer burst's new data end (1 + its highest new seq)
    _place_said: dict = field(default_factory=dict)  # my bn -> the T_PLACE it carried
    sounding_due: bool = False  # the peer's burst just handled has a sounding behind it: measure it before I answer (policy.sounded)
    _rx_failed: list = field(default_factory=list)  # (seq, rv) data slots that failed in _take_data

    @property
    def peer(self) -> int:
        return 1 - self.direction

    def write(self, data: bytes):
        self.tx.write(data)

    def read(self) -> bytes:
        out = bytes(self.rx.out)
        self.rx.out.clear()
        return out

    # -- transmit ------------------------------------------------------------------

    def build(self, fresh: bool = True, nod: bool = False) -> TxBurst:
        """The next burst: control, resends, new codewords.

        `fresh`: built as the direct reply to a peer burst just handled,
        so the ACK it acts on is the peer's current receive state (a
        station's receive state changes only when it handles the other's
        bursts). Only a fresh burst may abandon, re-slice or change the
        data submode: a stale ACK's cumulative can lag what the peer has
        already delivered, and re-slicing from it would re-send delivered
        bytes under different codeword boundaries (caught by
        tests/test_arq.py as corrupted delivery). A non-fresh burst (the
        master after a timeout) is a control-only poll, in whatever mode
        escalation picks; its reply makes the next burst fresh.
        `nod`: the session sends it where the peer looks for a nod (a direct
        reply, or a poll at its slot): a control-only CPM burst whose content
        is in the codebook then goes as one (docs/arq.md §3b)."""
        if self._latest - self._confirmed >= F.BURST_MOD - 1 and self.last_sent is not None:
            # 7 of my bursts unconfirmed: one more new seq could alias an old
            # one in the peer's 3-bit acted-on. Repeat the latest instead.
            log.info("TX b%d repeat: 7 bursts unconfirmed", self._latest % F.BURST_MOD)
            self.stats["cw_resend"] += len(self._sent_seqs.get(self._latest, []))
            self._repeated = True
            return self.last_sent
        bn = self._latest + 1  # this burst's absolute number; wire seq bn mod 8
        escalation = self._sent_esc = self._escalation()
        submode, max_cw = self.policy.choose(self, escalation)
        if fresh and not escalation and not self.tx.cws:
            submode, max_cw = self.policy.shorten(submode, max_cw, self.new_available())
        if not self._data_allowed(fresh, submode):
            max_cw = 0  # control only
        missing = self.tx.missing() if fresh else []
        self.tx_end = self._tx_end(submode, max_cw, missing, fresh)
        rec, hint, reply = self.policy.recommend(self)  # what the peer should send me next (§8)
        ext, reply_same = self._control_tlvs(bn, reply)
        sounding = fresh and not escalation and self.policy.sound_now(self.new_available())
        if sounding:
            ext[F.T_SOUNDING] = b""
        core_rec = rec_code(rec, self.cap, self.single)
        if core_rec == REC_EXT:
            ext[F.T_REC_EXT] = bytes([rec]) if rec < 256 else rec.to_bytes(2, "big")
        core = F.Core(ftype=F.ARQ if fresh else F.PROBE, burst_seq=bn % F.BURST_MOD, acted_on=self._acted_on,
                      cum=self.rx.cum % SEQ_MOD, reply_lost=self.reply_lost, recommend=core_rec, size_hint=hint)
        self.reply_lost = False

        # control codewords: CPM carries control in a short codeword, one per burst
        cpb = self.policy.ctl_payload_bytes(submode)
        has_new = fresh and self.new_available() > 0
        k, has_new, bitmap, n_ctl, dup = self._fit(ext, core.cum, missing, has_new, max_cw, submode, fresh)
        # what this burst's ACK conveys, exactly (the snapshot must match it)
        if bitmap:
            ext[F.T_BITMAP] = bitmap
        conveyed = F.unpack_bitmap(bitmap, core.cum) if bitmap else set()
        conveyed = frozenset(unwrap(x, self.rx.cum) for x in conveyed)

        resend = missing[:k]
        cycle = self.policy.rv_cycle(submode)
        rvs = [self.tx.cws[x].heard % cycle for x in resend]
        room = max(0, max_cw - dup * n_ctl - len(resend)) if has_new else 0
        # a new codeword is compressed only when its T_COMP bit fits the
        # control's padding: compression never costs a control codeword
        spare = n_ctl * cpb - self._ctl_bytes(ext, k, has_new, 0)
        new = self._new_codewords(submode, room, k, spare, bn)
        core.k = len(resend)
        data = self._data_tlvs(resend, rvs, new)
        inline = None
        if INLINE and new and not self.new_available():
            # the last codeword of a write fits the control's padding: it goes
            # there, one codeword fewer on air (docs/arq.md §5a)
            c = new[-1]
            body = (bytes([c.seq % SEQ_MOD | c.comp << 7]) + c.payload.rstrip(b"\0")
                    + F.inline_check(data_mask(self.direction, c.seq, self.key, c.comp, self._abandon_epoch), c.payload))
            d = self._data_tlvs(resend, rvs, new[:-1]) | {F.T_INLINE: body}
            # hints and requests make room for it, as for resends in _fit
            # (CPM's 20 B control: a whole data codeword, 3-10 s, saved)
            e = dict(ext)
            while self._ctl_bytes(e | d, 0, False, 0) > n_ctl * cpb and self._shed(e):
                pass
            if len(body) < 256 and self._ctl_bytes(e | d, 0, False, 0) <= n_ctl * cpb:  # a TLV holds 255 B
                inline, data, ext = new.pop(), d, e
                inline.inlined = True
        ext.update(data)
        if dup == 2 and not (resend or new or inline):
            dup = 1  # nothing but control after all
        if dup == 2:
            core.ftype = F.ARQ_DUP
        if (new or inline) and not self.new_available() and self._fits_padding(ext, n_ctl, cpb):
            # my host's data ends here: the peer may hold its reply for its
            # host's answer (session.REPLY_HOLD_S). Only in the padding, like T_COMP
            ext[F.T_DRAINED] = b""
        if F.T_REPLY in ext:
            said = ext[F.T_REPLY][0] if ext[F.T_REPLY] else None
        elif reply_same:
            said = reply
        else:  # left out by shedding: the peer keeps its last
            said = _UNKNOWN
        # the reply mode the peer holds: shed, one of those I said since the
        # last burst it acted on (none: its own choice, not known here)
        replies = ([s for b in range(self._confirmed, bn) if (s := self._said(b)) not in (None, _UNKNOWN)]
                   if said == _UNKNOWN else [said])
        self._asked = (rec, *replies)
        ctl = F.Control(core, ext).pack(cpb)
        assert core.n_ctl <= n_ctl, (core.n_ctl, n_ctl)  # T_COMP stayed in the padding
        self._asked_dup = F.T_DUPCTL in ext

        burst = TxBurst(submode, self._slots(ctl, dup, resend, rvs, new), self.bursts_sent, self.cap,
                        front=not (self.nofront_peer and (m := MODES.get(submode)) is not None and not is_cpm(m)),
                        place=self.policy.place_for(submode), probe=sounding)
        if F.T_PLACE in ext:
            self._place_said[bn] = ext[F.T_PLACE]
            for old in [b for b in self._place_said if b < self._confirmed and any(b < c <= self._confirmed for c in self._place_said)]:
                del self._place_said[old]  # (the newest the peer acted on is what it has)
        news = [c.seq for c in new] + ([inline.seq] if inline else [])
        if news:
            self._drained_at = max(news) + 1 if F.T_DRAINED in ext else None
        self.sent_drained = self._drained_at is not None and bool(resend or news)
        if nod and fresh and not (resend or news) and dup == 1 and len(ctl) == 1:
            burst.nod = self._nod_of(bn, submode, core, said, ext)
        self._sent_ctl[bn] = (self.rx.cum, core.recommend, core.acted_on, max(news) + 1 if news else None,
                              self._kept(core, said, ext))
        self._record(bn, burst, conveyed, resend, new + [inline] * bool(inline))
        if burst.nod is not None:
            self._nod_out = (bn, self.peer_burst)
            self.stats["tx_nod"] += 1
            log.info("TX b%d nod %d: %s", bn % F.BURST_MOD, burst.nod[0], nodmod.CODEBOOK[burst.nod[0]])
        if log.isEnabledFor(logging.INFO):
            self._log_tx(bn, burst, fresh, core, ext, dup, resend, rvs, new, escalation, hint, reply, inline)
        return burst

    def _tx_end(self, submode: str, max_cw: int, missing: list[int], fresh: bool) -> float | None:
        """When the burst being built should end (None: no clock, or a
        policy without airtime). The shifter's gap input is the time from
        the peer burst it measured to the start of the one it predicts
        (scripts/session_data.py); that one follows this burst. Estimated
        before _fit: one control codeword (a control that spills into
        a second, ~0.5 s in a 4-byte ack mode, is missed), then resends and
        new codewords as queued, up to max_cw."""
        if self.now is None:
            return None
        n = 1
        if max_cw:
            new = -(-self.new_available() // self.policy.payload_bytes(submode)) if fresh else 0
            n += min(max_cw - 1, len(missing) + new)
        s = self.policy.airtime(submode, n)
        return None if s is None else self.now + s

    def _data_tlvs(self, resend: list[int], rvs: list[int], new: list[Codeword]) -> dict:
        """T_RV, T_NEW and T_COMP for these data slots."""
        d = {}
        if resend:
            d[F.T_RV] = F.pack_rv(rvs)
        if new:
            d[F.T_NEW] = bytes([new[0].seq % SEQ_MOD])
        if comp := F.pack_flags([self._comp_bit(x) for x in resend] + [c.comp for c in new]):
            d[F.T_COMP] = comp
        return d

    @property
    def recovering(self) -> bool:
        """In a recovery: my last burst went escalated (a poll), or the peer repeats one I
        answered (my reply was lost). The peer then holds its data back for my answer
        (its reply to a poll is control only): idling would leave it to wake me
        ~8 s later (on air 2026-11-15: 16-32 s per lost reply)."""
        return bool(self._sent_esc or self.reply_escalation)

    def _escalation(self) -> int:
        """My own timeouts (master), or the peer telling me my replies are
        lost (it repeats or polls: §6), climbing from the last recovery's floor."""
        raw = max(self.misses, self.reply_escalation)
        return min(max(raw, self.esc_floor + raw - 1), MAX_ESCALATION) if raw else 0

    def _data_allowed(self, fresh: bool, submode: str) -> bool:
        """Whether this burst may carry data codewords. Abandons the
        outstanding ones first when a resync is due or they are in another
        submode (§4)."""
        stale, self._stale = self._stale, False
        if not fresh:
            return False
        reslice = any(c.submode != submode for c in self.tx.cws.values())
        # CLEANTXBUFFER's limbo: the exact ACK says the rest never arrived (TxSide.abandon drops it)
        limbo = self.tx.limbo is not None
        if stale and (self.resync_due or reslice or limbo):
            # the peer's ACK may predate data of mine it has since received (a
            # repeat, or bursts that crossed), so this may not abandon (§4).
            # Control only until a reply to this one; the resync waits for it too.
            # `reply lost` has the caller answer at once: I hold data (§6)
            self.reply_lost = True
            return False
        if self.resync_due:
            self.resync_due = False
            self._start_abandon()
        elif reslice or limbo:
            self._start_abandon()  # a resend must keep its submode (§4)
        return True

    def settle_limbo(self):
        """Call after handle(): CLEANTXBUFFER's limbo settles against its ACK
        when that is exact (not `_stale`), so the host can report SETTLED
        before the reply is built; else the next fresh build settles it."""
        if self.tx.limbo is not None and not self._stale:
            self._start_abandon()

    def _start_abandon(self):
        """Abandon outstanding codewords at tx.base and bump the epoch (docs/arq.md §10):
        the peer drops its soft bits on any new epoch."""
        a = self.tx.abandon()
        self._drained_at = None  # re-sliced: a new end is said with the data
        self._abandon_epoch = (self._abandon_epoch + 1) % 256
        self._abandon = bytes([a % SEQ_MOD, self._abandon_epoch])
        self._abandon_bursts = set()

    def _said(self, bn: int) -> int | None:
        """The reply recommendation the peer holds once it has my burst bn (_kept): a mode
        code, None (virtual burst -1 before the first starts at None), or _UNKNOWN
        (T_REPLY shed; or a burst older than _sent_ctl retains)."""
        if bn == -1:
            return None
        c = self._sent_ctl.get(bn)
        return _UNKNOWN if c is None else c[4][1]

    def _reply_held(self, bn: int, reply: int | None) -> bool:
        """The peer holds `reply` whichever of my bursts before bn it has heard: the last
        it acted on left it so, and none since says otherwise."""
        return all(self._said(b) == reply for b in range(self._confirmed, bn))

    def _fits_padding(self, ext: dict, n_ctl: int, cpb: int) -> bool:
        """An empty flag TLV (2 B) fits the control's padding: it costs no codeword."""
        return self._ctl_bytes(ext, 0, False, 0) + 2 <= n_ctl * cpb

    def _shed(self, ext: dict) -> bool:
        """Drop the least useful optional TLV from `ext`, or cut T_REPLY's value
        (an empty T_REPLY: none, said, a byte less, rather than the peer keeping
        its last). -> whether anything went."""
        for t in OPTIONAL_TLVS:
            if t in ext:
                if t == F.T_REPLY and ext[t]:
                    ext[t] = b""
                else:
                    del ext[t]
                return True
        return False

    def _control_tlvs(self, bn: int, reply: int | None) -> tuple[dict, bool]:
        """The TLVs that do not depend on what data the burst carries, and whether
        T_REPLY was left out because the peer already holds it."""
        ext = {}
        if self._abandon is not None:
            # every burst carries it until the peer answers one that did: a
            # receiver that missed it would join old and new slicing
            ext[F.T_ABANDON] = self._abandon
            self._abandon_bursts.add(bn)
        reply_same = self._reply_held(bn, reply)
        if reply_same:
            pass  # the peer already holds it (docs/arq.md §8a)
        elif reply is not None:
            ext[F.T_REPLY] = bytes([reply])
        else:
            ext[F.T_REPLY] = b""  # none: said, or the peer would keep its last
        if self.chat:
            ext[F.T_CHAT] = b""
        if self.policy.want_dup:
            ext[F.T_DUPCTL] = b""  # the peer's next data burst: duplicate its control (ARQ_DUP)
        if (ask := self.policy.place_request()) is not None:
            place, again = ask
            had = max((b for b in self._place_said if b <= self._confirmed), default=None)
            if again or had is None or self._place_said[had] != place:
                ext[F.T_PLACE] = place
        if self.chat or self.peer_chat:
            # what I have queued, so the peer's CHAT objective plans for a file
            # rather than a chat line when there is one (informational only)
            queued = self.new_available()
            if queued > F.CHAT_LINE_BYTES:  # below it the peer plans for a line anyway
                ext[F.T_BUFFER] = min(queued, 65535).to_bytes(2, "big")
        return ext, reply_same

    def _fit(self, ext: dict, cum: int, missing: list[int], has_new: bool, max_cw: int, submode: str,
             fresh: bool) -> tuple[int, bool, bytes, int, int]:
        """Shrink the burst until control and resends fit: resends first,
        then optional TLVs (deleted from `ext`), the bitmap, new data.
        -> (resends k, has_new, bitmap, control codewords, dup factor)."""
        cpb = self.policy.ctl_payload_bytes(submode)
        max_ctl = self.policy.max_ctl(submode)
        bitmap = F.pack_bitmap({s % SEQ_MOD for s in self.rx.buf}, cum)
        k = min(len(missing), max(0, max_cw - 1))
        while True:
            e = dict(ext)
            if bitmap:
                e[F.T_BITMAP] = bitmap
            # a compressed resend's T_COMP bit, if the peer may lack it, is
            # mandatory: reserved like T_RV
            zk = max((j + 1 for j, x in enumerate(missing[:k]) if self._comp_bit(x)), default=0)
            n_ctl = self._ctl_size(e, cpb, k, has_new, zk)
            # the peer asked for duplicated control: data bursts only
            dup = 2 if (fresh and self.peer_wants_dup and (k or has_new)) else 1
            if n_ctl <= max_ctl and dup * n_ctl + k <= max(max_cw, dup * n_ctl):
                return k, has_new, bitmap, n_ctl, dup
            if k:
                k -= 1
            elif self._shed(ext):
                pass  # hints and requests: a later burst carries them
            elif bitmap:
                bitmap = b""  # costs extra resends, never wrong ones
            elif has_new:
                has_new = False
            else:
                raise ValueError(f"control does not fit {submode}")

    def _new_codewords(self, submode: str, room: int, k: int, spare: int, bn: int) -> list[Codeword]:
        """Up to `room` new codewords; `spare` control padding bytes decide compression."""
        pb = self.policy.payload_bytes(submode)
        new = []
        while len(new) < room and self.tx.next - self.tx.base < WINDOW and self.new_available() > 0:
            fits = COMPRESS and 2 + -(-(k + len(new) + 1) // 8) <= spare
            new.append(self.tx.new_codeword(submode, pb, fits, bn))
        return new

    def _slots(self, ctl: list[bytes], dup: int, resend: list[int], rvs: list[int], new: list[Codeword]) -> list[Slot]:
        slots = [Slot(ctl_mask(self.direction, i, self.key), rv, p) for i, p in enumerate(ctl) for rv in range(dup)]
        # every outstanding codeword was sliced in the current epoch (abandon clears them)
        ep = self._abandon_epoch
        slots += [Slot(data_mask(self.direction, x, self.key, self.tx.cws[x].comp, ep), rv, self.tx.cws[x].payload)
                  for x, rv in zip(resend, rvs)]
        slots += [Slot(data_mask(self.direction, c.seq, self.key, c.comp, ep), 0, c.payload) for c in new]
        return slots

    def _record(self, bn: int, burst: TxBurst, conveyed: frozenset, resend: list[int], new: list[Codeword]):
        """Remember what burst `bn` conveyed and carried, for the peer's ACK of it."""
        self._snapshots[bn] = (self.rx.cum, conveyed)
        self._sent_seqs[bn] = resend + [c.seq for c in new]
        self._latest = bn
        self._repeated = False
        for old in [b for b in self._snapshots if b < self._confirmed]:
            self._snapshots.pop(old, None)
            self._sent_seqs.pop(old, None)
        for old in [b for b in self._sent_ctl if b < min(self._confirmed, self._latest) - 1]:
            del self._sent_ctl[old]
        self.bursts_sent += 1
        self.last_sent = burst
        self.stats["cw_new"] += len(new)
        self.stats["cw_comp"] += sum(c.comp for c in new)
        self.stats["cw_resend"] += len(resend)

    # -- nods (docs/arq.md §3b) ------------------------------------------------------

    # kept or carried (T_DUPCTL)
    NOD_EXT = frozenset((F.T_REPLY, F.T_CHAT, F.T_DUPCTL))

    def _nod_of(self, bn: int, submode: str, core, said, ext: dict) -> tuple | None:
        """Control-only reply bn as a nod: (meaning, family key), or None
        when the peer does not hear nods or its content is not in the
        codebook against anchors the peer holds too. It acts on peer burst
        A, which acted on my burst R: R must be my previous burst (so bn =
        R + 1 is the peer's to expect); its cum is A's new data's end ("all",
        A carried new data) or R's ("unchanged"); its recommendation a step
        from R's; its kept fields R's."""
        if not (NOD and self.nod and self.nod_peer and submode in MODES and is_cpm(MODES[submode])
                and set(ext) <= self.NOD_EXT and not core.reply_lost and core.k == 0
                and core.recommend != REC_EXT and self._latest >= 0 and bn >= self._nod_hold):
            return None
        pa = self._peer_ctl_core.get(core.acted_on)
        if pa is None or pa[2] != self._latest:
            return None
        r_cum, r_rec, _, _, r_kept = self._sent_ctl[self._latest]
        ack = ("all" if pa[3] is not None and self.rx.cum == pa[3] else
               "unchanged" if self.rx.cum == r_cum else None)
        step = core.recommend - r_rec
        if (ack is None or step not in nodmod.REPLY_STEPS
                or _UNKNOWN in (said, r_kept[1])
                or self._kept(core, said, ext) != r_kept):  # the peer keeps R's
            return None
        dup = int(F.T_DUPCTL in ext)
        return nodmod.INDEX[(ack, step, dup)], (self.key, self.direction, bn % F.BURST_MOD, core.acted_on)

    def _nod_fate(self, seq: int, acted: int) -> None:
        """My last nod's fate, on the peer's next decoded burst (seq, acting
        on my burst `acted`): heard if it acts on the nod; lost if it acts on
        another of mine (a repeat, or a poll), unless I am the master and the
        callee's seq skips one. The callee only sends in answer, so a skip is
        a burst I never decoded, which answered the nod (the master's polls
        take new seqs unanswered, so the callee goes by acted-on alone). A
        lost one holds my nods for 2^(n-1) bursts (n lost in a row, at most
        NOD_HOLD_MAX); a heard one ends the run (#403)."""
        if self._nod_out is None:
            return
        (nb, answered), self._nod_out = self._nod_out, None
        if acted == nb or (self.master and (seq - answered) % F.BURST_MOD >= 2):
            self._nod_lost = 0
            self.stats["nod_heard"] += 1
            return
        self._nod_lost += 1
        hold = min(2 ** (self._nod_lost - 1), NOD_HOLD_MAX)
        self._nod_hold = self._latest + 1 + hold
        self.stats["nod_lost"] += 1
        log.info("nod b%d lost (%d in a row): full replies for %d bursts", nb % F.BURST_MOD, self._nod_lost, hold)

    @staticmethod
    def _kept(core, said, ext) -> tuple:
        """What a nod leaves as the peer has it from my last control (its
        size_hint, T_REPLY, T_CHAT: absolute, so a nod may only repeat them).
        `said`: the reply recommendation the peer holds after this control
        (T_REPLY's, the value kept, or _UNKNOWN, which no nod matches)."""
        return core.size_hint, said, F.T_CHAT in ext

    def nod_family(self) -> tuple | None:
        """The family key of the peer's nod I may hear next (a reply to my
        latest burst), or None. Listened for whether or not I told the peer."""
        mine = self._sent_ctl.get(self._latest)
        if not (NOD and self.nod) or self.peer_burst is None or mine is None:
            return None
        return self.key, self.peer, (mine[2] + 1) % F.BURST_MOD, self._latest % F.BURST_MOD

    def nod_payload(self, meaning: int) -> bytes | None:
        """A detected nod -> the control it stands for, as I know its
        anchors (kept fields: as the peer's last control said), or None if
        it means nothing here."""
        mine = self._sent_ctl.get(self._latest)
        r = self._peer_ctl_core.get(mine[2]) if mine is not None else None
        if not 0 <= meaning < nodmod.N_MEANINGS or r is None:
            return None
        ack, step, dup = nodmod.CODEBOOK[meaning]
        if ack == "all":
            if mine[3] is None:
                return None
            cum = mine[3] % SEQ_MOD
        else:
            cum = r[0]
        rec = r[1] + step
        if not 0 <= rec < REC_EXT or decode_rec(rec_number(rec, self.cap, self.single)) is None:
            return None
        core = F.Core(ftype=F.ARQ, burst_seq=(mine[2] + 1) % F.BURST_MOD, acted_on=self._latest % F.BURST_MOD,
                      cum=cum, reply_lost=False, k=0, recommend=rec, size_hint=self.peer_size_hint)
        ext = {F.T_DUPCTL: b""} if dup else {}
        if self.peer_reply_recommend is not None:
            ext[F.T_REPLY] = bytes([self.peer_reply_recommend])
        if self.peer_chat:
            ext[F.T_CHAT] = b""
        p = F.Control(core, ext).pack(self.policy.ctl_payload_bytes(NOD_MODE))
        return p[0] if len(p) == 1 else None

    def nod_rx(self, meaning: int) -> "nodmod.NodRx":
        """A detected nod as the received burst it stands for."""
        return nodmod.NodRx(NOD_MODE, ctl_mask(self.peer, 0, self.key), self.nod_payload(meaning))

    def _log_tx(self, bn, burst, fresh, core, ext, dup, resend, rvs, new, escalation, hint, reply, inline):
        kind = "data" if resend or new or inline else ("ack" if fresh else "poll")
        parts = [f"{kind} {self._burst_desc(burst.submode, len(burst.slots), dup == 2)}"]
        if resend:
            parts.append("resend " + " ".join(f"{x}/rv{rv}" for x, rv in zip(resend, rvs)))
        if new:
            parts.append(f"new {new[0].seq}" + (f"-{new[-1].seq}" if len(new) > 1 else "")
                         + f" {sum(c.length for c in new)} B"
                         + (f" ({sum(c.comp for c in new)} compressed)" if any(c.comp for c in new) else ""))
        if inline:
            parts.append(f"inline {inline.seq} {inline.length} B" + " compressed" * inline.comp)
        if self.tx.pending():
            parts.append(f"unacked {self.tx.next - self.tx.base}, queued {self.new_available()} B")
        parts.append(f"ack cum {self.rx.cum}" + (f" +{len(self.rx.buf)} held" if self.rx.buf else ""))
        parts.append(f"ask data {self._mode(self._recommended(core, ext))} size {hint}, reply {self._mode(reply)}")
        flags = [f"escalated {escalation}"] * bool(escalation) + [f"timeout {self.misses}"] * bool(self.misses)
        if F.T_ABANDON in ext:
            flags.append(f"abandon at {self.tx.base}")
        flags += ["dup ctl"] * (dup == 2) + ["reply lost"] * core.reply_lost
        log.info("TX b%d %s", bn % F.BURST_MOD, " | ".join(parts + flags))

    def _recommended(self, core, ext) -> int | None:
        """The mode number a control of this session recommends for data."""
        if core.recommend == REC_EXT:
            v = ext.get(F.T_REC_EXT, b"")
            return int.from_bytes(v, "big") if len(v) in (1, 2) else None
        return rec_number(core.recommend, self.cap, self.single)

    def _mode(self, rec: int | None) -> str:
        return "-" if rec is None else self.policy.mode_name(rec)

    def _burst_desc(self, submode: str, n_cw: int, dup: bool = False, peer: bool = False) -> str:
        t = (self.policy.peer_airtime if peer else self.policy.airtime)(submode, n_cw, dup)
        return f"{submode} x{n_cw}" + (f" {t:.1f}s" if t is not None else "")

    def _snr(self) -> str:
        m = self.policy.measured
        if not m or "snr_est" not in m:
            return ""
        mi = "/".join(f"{v:.2f}" for k, v in m.items() if k.startswith("mi_"))  # predictor.CONSTS' order
        mer = f", mer {m['mer_db']:.1f} dB" if "mer_db" in m and m["mer_db"] is not None else ""
        return (f" | snr {m['snr_est']:.1f} dB{mer}, spread {m.get('spread_est', 0.0):.2f} Hz,"
                f" delay {m.get('delay_est_ms', 0.0):.1f} ms" + (f", mi {mi}" if mi else "")
                + (f", energy {self.policy.energies[-1]:.1f} dB" if getattr(self.policy, "energies", None) else ""))

    def _refine_measured(self, rx: RxBurst):
        """Post-decode data-aided MER update (phy.ModemRx.measure_data), if supported."""
        if self.policy.measured is not None and hasattr(rx, "measure_data"):
            upd = rx.measure_data(self.policy.measured)
            if upd is not None:
                self.policy.update_measured(upd)

    def _note_harq(self, submode: str, has_data: bool):
        """Record post-refinement reception MIs for undecoded HARQ slots (issue #360)."""
        m = self.policy.measured
        mi = tuple(float(m[k]) for k in MI_KEYS) if self._rx_failed and m and all(k in m for k in MI_KEYS) else None
        if mi is not None:
            for seq, rv in self._rx_failed:
                if self.rx.cum <= seq < self.rx.cum + WINDOW and seq not in self.rx.buf:
                    txs = self.rx.harq.setdefault(seq, [])
                    txs.append((rv, mi))
                    del txs[:-HARQ_MAX_TX]
        self._rx_failed = []
        if has_data:
            self.rx.submode = submode if (self.rx.buf or self.rx.harq) else None

    def _comp_bit(self, seq: int) -> bool:
        c = self.tx.cws[seq]
        return c.comp and not c.comp_known

    @property
    def peer_drained(self) -> bool:
        """The peer's queued data has all been delivered here (its T_DRAINED end reached)."""
        return self._peer_drained_at is not None and self.rx.cum >= self._peer_drained_at

    def new_available(self) -> int:
        """Bytes my next new codewords can take (TxSide.unsent)."""
        return self.tx.unsent()

    def data_in_flight(self) -> bool:
        """My latest burst carried data codewords and the peer has not acted
        on it yet (its reply would say what arrived)."""
        return bool(self._sent_seqs.get(self._latest))

    @staticmethod
    def _ctl_bytes(ext, k, has_new, zk) -> int:
        """Control bytes with T_RV, T_NEW and a T_COMP covering the first
        `zk` data slots, as they will be packed."""
        e = dict(ext)
        if k:
            e[F.T_RV] = bytes(-(-2 * k // 8))
        if has_new:
            e[F.T_NEW] = b"\0"
        if zk:
            e[F.T_COMP] = bytes(-(-zk // 8))
        return 4 + sum(2 + len(v) for v in e.values())

    @classmethod
    def _ctl_size(cls, ext, pb, k, has_new, zk=0) -> int:
        return max(1, -(-cls._ctl_bytes(ext, k, has_new, zk) // pb))

    def on_timeout(self, allow_repeat: bool = True) -> TxBurst | None:
        """Master only: no decodable reply in time. -> what to send.
        `allow_repeat` False skips the identical repeat for a poll: after a
        long burst, a lost reply is the likelier loss and cheaper to recover
        by asking (the session decides, it knows airtimes)."""
        assert self.master
        self.misses += 1
        self.stats["timeouts"] += 1
        if self.max_misses is not None and self.misses > self.max_misses:
            self._fail("link lost")
            return None
        # a nod is not repeated: the peer looks for it in its reply slot alone
        if (allow_repeat and not self.esc_floor and self.misses <= REPEATS_BEFORE_SHRINK and self.last_sent is not None
                and self.last_sent.nod is None):
            log.info("TX b%d repeat: timeout %d", self._latest % F.BURST_MOD, self.misses)
            self.stats["cw_resend"] += len(self._sent_seqs.get(self._latest, []))
            self._repeated = True
            if not self.last_sent.front and is_single(MODES[self.last_sent.submode]):
                # its opening words may be what went unheard: their CFO, say, is looked for only near my last
                self.last_sent = replace(self.last_sent, front=True)
            return self.last_sent  # identical, same burst seq (§6 step 1)
        return self.build(fresh=False)

    # -- receive -------------------------------------------------------------------

    def handle(self, rx: RxBurst) -> bool:
        """Process a received burst. -> whether its control decoded (then
        this station must answer). Discards the burst otherwise."""
        self.stats["rx_ok" if (ok := self._handle(rx)) else "rx_lost"] += 1
        if not ok:
            self._refine_measured(rx)
            log.info("RX %s%s | control lost, discarded", self._burst_desc(rx.submode, rx.n_cw, peer=True), self._snr())
        return ok

    def _handle(self, rx: RxBurst) -> bool:
        got = self._read_control(rx)
        if not got:
            return False
        ctl, dup = got
        core, ext = ctl.core, ctl.ext
        reply_was = self.peer_reply_recommend
        was, repeat = self._note_peer(core, ext)
        before = (self.tx.base, self.tx.next, self.rx.cum)
        try:
            # never guess on a protocol error: a blind resync can corrupt
            acted, progress = self._take_ack(core, ext)
            # without T_REPLY: keep the previous reply recommendation (docs/arq.md §8a)
            if F.T_REPLY not in ext:
                self.peer_reply_recommend = reply_was
            abandoned = self._take_abandon(rx, ext)
            slots, n_dec, n_old, delivered = self._take_data(rx, core, ext, dup, acted)
        except ProtocolError as e:
            self._fail(f"protocol: {e}")
            return True
        if self._rx_new_end is not None:  # new data: its end is the peer's drained end if it said so
            self._peer_drained_at = self._rx_new_end if F.T_DRAINED in ext else None
        if len(ext.get(F.T_PLACE, b"")) >= 2:
            self.policy.take_place(ext[F.T_PLACE])
        self.sounding_due = F.T_SOUNDING in ext
        if self.sounding_due and hasattr(rx, "sounding"):  # (a simulated session's: all of it is there already)
            self.policy.sounded(rx.sounding)
            self.sounding_due = False
        self._nod_fate(core.burst_seq, acted)
        self._refine_measured(rx)
        self._note_harq(rx.submode, bool(slots) or F.T_INLINE in ext)
        if log.isEnabledFor(logging.INFO):
            self._log_rx(rx, core, dup, slots, n_dec, n_old, before, was, repeat, abandoned)
        self.reply_lost = repeat
        # a repeat, or built before data of mine that crossed it (issue #591)
        self._stale = repeat or any(self._sent_seqs.get(b) for b in range(acted + 1, self._latest + 1))
        self.peer_burst = core.burst_seq
        self._peer_ctl_core[core.burst_seq] = (core.cum, core.recommend, acted, self._rx_new_end)
        self._peer_ctl[bool(slots)] = self._last_stream
        self._peer_last = (self._last_stream, (rx.submode, rx.n_cw))
        self._answered = False
        self._watchdog(progress or delivered)
        return True

    def _read_control(self, rx: RxBurst) -> tuple[F.Control, int] | None:
        """The burst's control and its dup factor; falsy if lost or malformed.
        A control codeword that fails blind (alone, then as an ARQ_DUP pair)
        is retried primed with what I expect of it (§3a), then (the first
        one) combined with the failed ones of the bursts before it: a
        repeat's is the same codeword."""
        first = rx.decode(0, ctl_mask(self.peer, 0, self.key), 0, None)
        paired = primed = combined = False
        repeat = REPEAT and hasattr(rx, "decode_repeat")
        if first is None and rx.n_cw >= 2:
            # an ARQ_DUP burst's control pair, combined (a wrong guess just
            # fails the masked CRC)
            first = self._ctl_pair(rx, 0, 0)
            paired = first is not None
        hyps = None
        if first is None and PRIME and hasattr(rx, "decode_known"):
            hyps = self.expect(rx)
            first, pair = self._primed(rx, 0, 0, hyps)
            paired, primed = pair, first is not None
        if first is not None:
            if repeat:
                rx.forget(REPEAT_KEY)  # what failed before this burst is not its repeat
        elif repeat:
            # ponytail: codeword 0 only; a repeat's later control codewords would need their own keys
            first = rx.decode_repeat(0, ctl_mask(self.peer, 0, self.key), REPEAT_KEY)
            if first is not None:
                rx.forget(REPEAT_KEY)
                primed = combined = True  # as a primed one: checked against my state, not scored as usable
        if first is None:
            self.policy.outcome(rx.submode, 0, 0, usable=False)
            return None
        try:
            core = F.Core.unpack(first)
            dup = 2 if core.ftype == F.ARQ_DUP else 1
            if paired and dup == 1:
                return None  # combined as a pair, but not sent as one
            if dup * core.n_ctl > rx.n_cw:
                return self._malformed(f"{core.n_ctl} control codewords x{dup} in a burst of {rx.n_cw}")
            payloads = [first]
            for i in range(1, core.n_ctl):
                p = rx.decode(dup * i, ctl_mask(self.peer, i, self.key), 0, None)
                if p is None and dup == 2:
                    p = self._ctl_pair(rx, 2 * i, i)
                if p is None and PRIME and hasattr(rx, "decode_known"):
                    if hyps is None:
                        hyps = self.expect(rx)
                    # only hypotheses with this burst's layout and core
                    hs = [h for h in hyps if h[2] == (dup == 2) and h[0][:4] == bytes(
                        a & m | b & ~m & 255 for a, b, m in zip(first, h[0], h[1]))]
                    p, _ = self._primed(rx, dup * i, i, hs)
                    primed |= p is not None
                if p is None:
                    return None
                payloads.append(p)
            ctl = F.Control.unpack(payloads)
            self._last_stream = b"".join(payloads)
        except ValueError as e:
            return self._malformed(str(e))
        if why := self._check(ctl.core, ctl.ext, rx.n_cw - dup * ctl.core.n_ctl, self.policy.payload_bytes(rx.submode)):
            return self._malformed(why)
        nodded = getattr(rx, "nod", False)
        if primed or nodded:  # checked against my state, as a primed one: dropped, never a failure
            if why := self._implausible(ctl.core, ctl.ext):
                log.info("RX %s contradicts my state (%s): dropped", "nod" if nodded else "primed control", why)
                return None
            self.stats["rx_nod" if nodded else "rx_repeat" if combined else "rx_primed"] += 1
        self._primed_ctl = primed
        return ctl, dup

    def _primed(self, rx: RxBurst, slot: int, i: int, hyps: list) -> tuple[bytes | None, bool]:
        """Control codeword i (from `slot`) under each hypothesis in turn:
        -> (payload, decoded as a pair) or (None, False)."""
        cpb = self.policy.ctl_payload_bytes(rx.submode)
        for t, m, pair in hyps:
            if len(t) <= i * cpb:
                continue
            p = rx.decode_known(slot, ctl_mask(self.peer, i, self.key), t[i * cpb:(i + 1) * cpb],
                                m[i * cpb:(i + 1) * cpb], pair)
            if p is not None:
                return p, pair
        return None, False

    def _implausible(self, core, ext) -> str | None:
        """What a primed control (§3a) says that my state can't explain, or
        None. Checked before any state changes: a blind control saying so
        fails the session (ProtocolError), a primed one is only dropped."""
        if len([k for k in range(self._confirmed, self._latest + 1) if k % F.BURST_MOD == core.acted_on]) != 1:
            return f"acted-on {core.acted_on}"
        if not self.tx.base <= unwrap(core.cum, self.tx.base) <= self.tx.next:
            return f"cumulative {core.cum}"
        if F.T_ABANDON in ext and ext[F.T_ABANDON][1] != self._peer_epoch \
                and unwrap(ext[F.T_ABANDON][0], self.rx.cum) != self.rx.cum:
            return "abandon point"
        return None

    def expected_modes(self) -> list[str]:
        """The modes the peer's next burst likely comes in (§3a's expected
        slot): my latest burst's, and the two I recommended for its reply."""
        out = [self.last_sent.submode] if self.last_sent is not None else []
        out += [self.policy.mode_name(r) for r in self._asked if r is not None]
        return list(dict.fromkeys(out))

    def expect(self, rx: RxBurst) -> list[tuple[bytes, bytes, bool]]:
        """What I know of the control of `rx`, a burst from my peer (§3a):
        hypotheses (control stream template, mask of the bits known, decode
        as an ARQ_DUP pair), likeliest first, at most PRIME_TRIES. Each is a
        retry after the blind decode failed, and must pass the CRC: a wrong
        one only fails. A hypothesis pays only when nearly every bit is
        known (a CPM control's 10% point: 2-5 dB with 7 bits unknown, under
        1 dB with 50), so each is a whole control: my state, the header's
        layout, the peer's last control of that kind, and the few ways the
        reply can differ (what arrived of my data, what it resends)."""
        cpb = self.policy.ctl_payload_bytes(rx.submode)
        max_ctl = self.policy.max_ctl(rx.submode)
        ctl_slots = getattr(rx, "n_ctl_slots", 0)  # CPM: its header says how many (2: duplicated)
        out = []
        repeat = None
        if not self.master and self._peer_last is not None and self._peer_last[1] == (rx.submode, rx.n_cw):
            # the caller repeated the burst I answered: my reply was lost (§6). Second
            # (after the likeliest fresh one): a header like the last is mostly a fixed mode
            t = self._peer_last[0]
            repeat = (t, b"\xff" * len(t), F.Core.unpack(t).ftype == F.ARQ_DUP)
        if ctl_slots:
            kinds = [(rx.n_cw > ctl_slots, ctl_slots == 2)]
        else:
            kinds = [(False, False)] * (rx.n_cw <= max_ctl) + [(True, self._asked_dup)] * (rx.n_cw >= 2)
            kinds.sort(key=lambda k: k[0] != self.last_rx_data)  # the kind the peer sent last first
        for data, pair in kinds:
            base = list(self._variants(data, rx.n_cw, ctl_slots, pair))
            # then the same with T_DUPCTL the other way (the peer's outcome model
            # asks for it, or stops), then T_REPLY the other ways it can be sent
            dupctl = (F.T_DUPCTL, b"", b"")
            ways = (base + [(c, [t for t in e if t[0] != F.T_DUPCTL] if dupctl in e else e + [dupctl]) for c, e in base]
                    + self._reply_changes(base))
            if not self._peer_ctl:
                # first ARQ burst with neither T_REPLY nor T_DUPCTL (e.g. reply=None, want_dup=False)
                ways += [(c, [t for t in e if t[0] not in (F.T_REPLY, F.T_DUPCTL)]) for c, e in base]
            for core, ext in ways:
                # an OFDM control-only burst is its control: n_cw codewords, the
                # last ones maybe all padding (build reserves room for data it may not send)
                h = self._pack_hypothesis(core, ext, cpb, max_ctl, pair, rx.n_cw if not (ctl_slots or data) else 0)
                if h is None or h in out:
                    continue
                n_ctl = len(h[0]) // cpb
                dup = 2 if pair else 1
                if ctl_slots or (n_ctl == rx.n_cw if not data else dup * n_ctl < rx.n_cw):
                    out.append(h)
        if repeat is not None and repeat not in out:
            out.insert(min(1, len(out)), repeat)
        return out[:PRIME_TRIES]

    def _reply_changes(self, ways: list) -> list:
        """Each way with T_REPLY the other ways it can be: left out (unchanged),
        said (its value unknown), or none (empty, only when the peer currently
        holds a reply recommendation). After T_DUPCTL's ways."""
        forms = [None, (F.T_REPLY, b"\0", b"\xc0")]
        if self.peer_reply_recommend is not None:
            forms.append((F.T_REPLY, b"", b""))
        out = []
        for c, e in ways:
            rest = [t for t in e if t[0] != F.T_REPLY]
            have = next(((t, bool(v)) for t, v, _ in e if t == F.T_REPLY), None)
            for f in forms:
                if (f is None and have is None) or (f is not None and have == (f[0], bool(f[1]))):
                    continue  # the way itself
                out.append((c, rest + [f] * (f is not None)))
        return out

    def _variants(self, data: bool, n_cw: int, ctl_slots: int, pair: bool):
        """(core fields {name: (value, mask)}, TLVs [(type, value, value mask)])
        for each way I expect the peer's control of this kind to be, likeliest first."""
        base = self._peer_ctl.get(data) or self._peer_ctl.get(not data)
        pe = F.Control.unpack([base]).ext if base else {}
        # the peer's cumulative lies in [base, next]: the bits all of those agree on
        diff = 0
        for x in range(self.tx.base, self.tx.next + 1):
            diff |= (x ^ self.tx.next) % SEQ_MOD
        core = dict(
            # a caller's control-only burst may be a poll (PROBE: 2), a callee's never is
            ftype=(F.ARQ_DUP if pair else F.ARQ, 3 if (data or self.master) else 1),
            # one past the last I decoded, unless I missed some: a caller's
            # control-only burst may be a poll after its bursts I missed, and
            # the callee answers my timeout's repeat with a new reply
            burst_seq=(0 if self.peer_burst is None else (self.peer_burst + 1) % F.BURST_MOD,
                       0 if (self.misses or not (data or self.master)) else 7),
            # my latest burst, or (a caller's poll: my reply to it was lost) the one before
            acted_on=(self._latest % F.BURST_MOD,
                      7 if (data or self.master) else 7 & ~(self._latest ^ (self._latest - 1))),
            cum=(self.tx.next % SEQ_MOD, 127),
            # my latest went again, or its poll's answer holds an abandon back (_data_allowed)
            reply_lost=(0, 0 if self._repeated or (self.misses and not data) else 1),
            k=(0, 63),
            # the peer's recommendation for my next burst moves with every
            # measurement (and between OFDM and CPM near their crossover):
            # unknown, 6 bits (at code level 0.0-0.2 dB on a CPM control)
            recommend=(0, 0),
            size_hint=(self.peer_size_hint, 3 if base else 0))
        common = [(t, pe[t], b"\xff" * len(pe[t])) for t in (F.T_CHAT, F.T_DUPCTL) if t in pe]
        # T_REPLY is kept unconditionally across bursts (docs/arq.md §8a), so once
        # any peer control has been read (`base`), expect T_REPLY omitted (unchanged)
        # first; a changed or cleared T_REPLY comes from _reply_changes.
        common += [(t, pe[t], bytes(len(pe[t]))) for t in (F.T_BUFFER,) if t in pe]
        if not base:  # its first ARQ burst: the gear shifter's (T_REPLY, T_DUPCTL)
            common = [(F.T_REPLY, b"\0", b"\xc0"), (F.T_DUPCTL, b"", b"")]
        if not data:
            if self.tx.base == self.tx.next:
                yield core, common
                return
            gap = dict(core, cum=(self.tx.next % SEQ_MOD, 127 & ~diff))
            bitmap = (F.T_BITMAP, b"\0", b"\0")
            ways = [(core, common), (gap, common + [bitmap]), (gap, common)]
            if F.T_BITMAP in pe:
                ways.insert(0, ways.pop(1))
            yield from ways
            return
        # data: the peer resends what my latest burst's ACK reported missing
        nxt = max(self._peer_next or 0, self.rx.cum, max(self.rx.buf, default=-1) + 1)
        snap = self._snapshots.get(self._latest)
        missing = 0 if snap is None else len([s for s in range(snap[0], nxt) if s not in snap[1]])
        n_data = n_cw - (ctl_slots or (2 if pair else 1))
        extra = [(t, pe[t], b"\xff" * len(pe[t])) for t in (F.T_DRAINED,) if t in pe]
        seen = set()
        for k in (min(missing, n_data), min(missing + 1, n_data), 0):
            if k in seen:
                continue
            seen.add(k)
            ext = list(common) + extra
            if k:
                ext.append((F.T_RV, bytes(-(-2 * k // 8)), bytes(-(-2 * k // 8))))
            if n_data > k:
                ext.append((F.T_NEW, bytes([nxt % SEQ_MOD]), b"\xff" if self._peer_next is not None else b"\0"))
            yield dict(core, k=(k, 63)), ext

    @staticmethod
    def _pack_hypothesis(core: dict, ext: list, cpb: int, max_ctl: int, pair: bool, n_ctl: int = 0):
        """(stream template, known mask, pair), or None if it can't be a
        control (of `n_ctl` codewords if given)."""
        body, bmask = b"", b""
        for t, v, m in sorted(ext):
            body += bytes([t, len(v)]) + v
            bmask += b"\xff\xff" + m
        need = max(1, -(-(4 + len(body)) // cpb))
        n_ctl = n_ctl or need
        if not need <= n_ctl <= max_ctl:
            return None
        fields = dict(core, n_ctl=(n_ctl - 1, 3))
        v = m = 0
        for name, bits in zip(("ftype", "n_ctl", "burst_seq", "acted_on", "cum", "reply_lost", "k", "recommend",
                               "size_hint"), CORE_BITS):
            val, msk = fields[name]
            v, m = (v << bits) | (val & msk), (m << bits) | msk
        n = n_ctl * cpb
        t = (v.to_bytes(4, "big") + body).ljust(n, b"\0")
        mask = (m.to_bytes(4, "big") + bmask).ljust(n, b"\xff")  # the padding: known zero
        return t, mask, pair

    def _note_peer(self, core, ext) -> tuple[tuple, bool]:
        """Take the peer's requests and flags, and move my escalation.
        -> (its previous recommendation and size hint, whether this burst repeats one I answered)."""
        escalated = bool(self.misses or self.reply_escalation)
        self.misses = 0
        was = (self.peer_recommend, self.peer_size_hint)
        self.peer_recommend = self._recommended(core, ext)
        self.peer_size_hint = core.size_hint
        self.peer_reply_recommend = ext[F.T_REPLY][0] if F.T_REPLY in ext and ext[F.T_REPLY] else None
        self.peer_chat = F.T_CHAT in ext
        self.peer_wants_dup = F.T_DUPCTL in ext
        self.peer_reply_lost = core.reply_lost
        self.peer_abandon = F.T_ABANDON in ext
        self.peer_queued = int.from_bytes(ext[F.T_BUFFER], "big") if len(ext.get(F.T_BUFFER, b"")) == 2 else 0
        seen = self.peer_burst is not None and core.burst_seq == self.peer_burst
        repeat = seen and self._answered
        # a repeat or a poll means my last reply did not get through
        self.reply_escalation = self.reply_escalation + 1 if (repeat or core.ftype == F.PROBE) else 0
        if not self.reply_escalation:
            if escalated:
                # recovered: my last burst got through at this escalation
                self.esc_floor, self._clean = self._sent_esc, 0
            elif self.esc_floor:
                self._clean += 1
                if self._clean >= FLOOR_DECAY_TURNS:
                    self.esc_floor, self._clean = self.esc_floor - 1, 0
        return was, repeat

    def _take_ack(self, core, ext) -> tuple[int, bool]:
        """Their ACK of my data (their cum / bitmap), acted on in my next burst.
        -> (my burst it acted on, progress). Raises ProtocolError."""
        # which of my bursts the peer acted on: its 3-bit seq, resolved in
        # [confirmed, latest], at most 8 long (build keeps it so)
        acted = [k for k in range(self._confirmed, self._latest + 1) if k % F.BURST_MOD == core.acted_on]
        if len(acted) != 1:
            raise ProtocolError(f"acted-on {core.acted_on} outside my bursts {self._confirmed}..{self._latest}")
        acted = acted[0]
        self._confirmed = acted
        if self._abandon is not None and acted in self._abandon_bursts:
            self._abandon = None  # the peer has applied it
        cum = unwrap(core.cum, self.tx.base)
        received = F.unpack_bitmap(ext[F.T_BITMAP], core.cum) if F.T_BITMAP in ext else set()
        received = frozenset(unwrap(x, cum) for x in received)
        for bn in self._decoded_bursts(acted, cum, received):
            for x in self._sent_seqs.pop(bn, []):
                if c := self.tx.cws.get(x):
                    # the peer decoded that burst: it holds soft bits (none for one sent inline)
                    c.heard += not (c.inlined and c.first_bn == bn)
                    # and mapped its new slots by T_NEW: it holds their T_COMP bits
                    c.comp_known |= c.first_bn == bn
        # (settle_limbo can start one before any burst carries it: every ACK is from before it)
        if (self._abandon is not None and acted < min(self._abandon_bursts, default=self._latest + 1)
                and unwrap(core.cum, self.tx.base) > self.tx.base):
            # an ACK of a burst from before my pending abandon describes the
            # old slicing: past the abandon point it can't be mapped (a late
            # burst delivered old codewords there). Never guess (§4).
            raise ProtocolError(f"ACK of pre-abandon burst {acted % F.BURST_MOD} past the abandon at {self.tx.base}")
        progress = self.tx.on_ack(cum, received)
        self._acted_on = core.burst_seq
        return acted, progress

    def _decoded_bursts(self, acted: int, cum: int, received: frozenset) -> list[int]:
        """My bursts this ACK shows the peer decoded: the one it acted on, and
        any before it whose reply was lost (the peer then acts on my poll)
        that the ACK itself vouches for: a seq it newly reports received that
        no other burst up to `acted` carried. The peer mapped that burst's
        slots, so it holds soft bits for the ones that failed; uncounted,
        their resends went at RV 0 again (Chase where IR was to be had). A
        burst the ACK says nothing new of stays uncounted: RV 0 is always
        decodable alone."""
        had_cum, had = self.tx.ack or (self.tx.base, frozenset())
        fresh = lambda x: (x < cum or x in received) and not (x < had_cum or x in had)  # noqa: E731
        sent = {b: s for b, s in self._sent_seqs.items() if b <= acted}
        times = Counter(x for s in sent.values() for x in s)
        return [b for b, s in sent.items() if b == acted or any(times[x] == 1 and fresh(x) for x in s)]

    def _take_abandon(self, rx: RxBurst, ext) -> bool:
        """Apply the peer's abandon if it is a new one. -> whether it was. Raises ProtocolError."""
        if not (F.T_ABANDON in ext and ext[F.T_ABANDON][1] != self._peer_epoch):
            return False
        a = unwrap(ext[F.T_ABANDON][0], self.rx.cum)
        if a != self.rx.cum:
            raise ProtocolError(f"abandon at {a}, cumulative {self.rx.cum}")  # only sent against an exact ACK
        self._peer_epoch = ext[F.T_ABANDON][1]
        self.rx.abandon(a)
        self._peer_drained_at = None  # re-sliced: its end comes again with the data
        # every seq from a on is re-sliced: soft bits held for any of
        # them (the failed ones, not only the decoded ones) belong to
        # the old codewords (scripts/phy_session.py found them combined into new ones)
        self._forget_all(rx)
        return True

    def _take_data(self, rx: RxBurst, core, ext, dup: int, acted: int) -> tuple[list, int, int, bool]:
        """Decode and deliver their data slots.
        -> (slots, decoded, already had, progress). Raises ProtocolError."""
        n_ctl_slots = dup * core.n_ctl
        slots = self._map(core, ext, rx.n_cw - n_ctl_slots + core.n_ctl, acted)
        bits = F.unpack_flags(ext.get(F.T_COMP, b""), len(slots))
        # new slots' bits are kept (the sender omits them from resends once I
        # act on this burst); a resend's bit is sent whenever it is needed
        self.rx.comp_seqs |= {seq for (seq, _), z in zip(slots[core.k:], bits[core.k:])
                              if z and seq is not None and seq >= self.rx.cum}
        comp = [z or seq in self.rx.comp_seqs for (seq, _), z in zip(slots, bits)]
        self.last_rx_data = bool(slots)
        self._rx_failed = []
        if (slots or F.T_INLINE in ext) and self.rx.submode is not None and self.rx.submode != rx.submode:
            self.rx.harq.clear()
        progress = False
        n_ok = n_new = n_dec = n_old = 0
        for i, (seq, rv) in enumerate(slots, start=n_ctl_slots):
            if seq is None or seq < self.rx.cum:
                n_old += 1
                continue
            key = (self.peer, seq)
            p = rx.decode(i, data_mask(self.peer, seq, self.key, comp[i - n_ctl_slots], self._peer_epoch), rv, key)
            if i >= n_ctl_slots + core.k:
                n_new += 1
                n_ok += p is not None
            if p is not None:
                n_dec += 1
                rx.forget(key)
                progress |= self.rx.accept(seq, p, comp[i - n_ctl_slots])
            elif seq < self.rx.cum + WINDOW and seq not in self.rx.buf:
                self._rx_failed.append((seq, rv))
        news = [seq for seq, _ in slots[core.k:] if seq is not None]
        self._rx_new_end = news[-1] + 1 if news else None
        if news:
            self._peer_next = news[-1] + 1
        if (b := ext.get(F.T_INLINE)) is not None:
            self._peer_next = max(self._peer_next or 0, unwrap(b[0] & 0x7F, self.rx.cum) + 1)
            self.last_rx_data = True
            seq, z = unwrap(b[0] & 0x7F, self.rx.cum), bool(b[0] >> 7)
            p = b[1:-2].ljust(self.policy.payload_bytes(rx.submode), b"\0")
            # checked under its identity, as a data slot's CRC is (§2): seq, compression, slicing
            self._rx_new_end = max(self._rx_new_end or 0, seq + 1)
            if b[-2:] == F.inline_check(data_mask(self.peer, seq, self.key, z, self._peer_epoch), p):
                n_dec += seq >= self.rx.cum
                progress |= self.rx.accept(seq, p, z)
            else:
                log.info("RX inline seq %d: check failed, dropped", seq)
        # first transmissions only (resends gain from IR). A control only a primed
        # retry read is told to the policy as the blind decode saw it (§3a): its
        # outcome model and ladder learned blind control losses, and a mode whose
        # data fails while primed controls pass would otherwise never be left
        # a nod is neither a blind decode nor a loss of one: no turn for the policy
        self.policy.outcome(rx.submode, n_ok, n_new, usable=None if getattr(rx, "nod", False) else not self._primed_ctl)
        return slots, n_dec, n_old, progress

    def _log_rx(self, rx, core, dup, slots, n_dec, n_old, before, was, repeat, abandoned):
        base0, next0, cum0 = before
        kind = "data" if slots else ("poll" if core.ftype == F.PROBE else "ack")
        parts = [f"{kind} {self._burst_desc(rx.submode, rx.n_cw, dup == 2, peer=True)}" + self._snr()]
        if slots:
            parts.append(f"resend {core.k} + new {len(slots) - core.k}, decoded {n_dec}/{len(slots) - n_old}"
                         + (f", {n_old} already had" if n_old else "")
                         + f", cum {cum0}->{self.rx.cum}" + (f" +{len(self.rx.buf)} held" if self.rx.buf else ""))
        if self.tx.base != base0:
            parts.append(f"acked {base0}->{self.tx.base}")
        elif next0 > base0:
            parts.append(f"acked none of {base0}-{next0 - 1}")
        now = (self.peer_recommend, self.peer_size_hint)
        ask = f"wants data {self._mode(now[0])} size {now[1]}"
        if was[0] is not None and was != now:
            ask += f" (was {self._mode(was[0])} size {was[1]})"
        parts.append(ask + f", reply {self._mode(self.peer_reply_recommend)}")
        flags = (["repeat (my reply lost)"] * repeat + ["abandon"] * abandoned + ["dup ctl"] * (dup == 2)
                 + ["wants dup ctl"] * self.peer_wants_dup)
        log.info("RX b%d %s", core.burst_seq, " | ".join(parts + flags))

    @staticmethod
    def _check(core, ext, n_data, pb) -> str | None:
        """What is wrong with a CRC-valid control (a false CRC accept, a
        broken peer), or None. Checked before any state changes: a bad one
        is dropped like a failed control codeword, and the existing
        machinery (repeat, watchdog, bounded failure) recovers (§10)."""
        if core.k > n_data:
            return f"K {core.k} in {n_data} data slots"
        if len(ext.get(F.T_RV, b"")) < -(-2 * core.k // 8):
            return f"T_RV of {len(ext.get(F.T_RV, b''))} B for K {core.k}"
        if F.T_NEW in ext and not ext[F.T_NEW]:
            return "empty T_NEW"
        if F.T_ABANDON in ext and len(ext[F.T_ABANDON]) < 2:
            return f"T_ABANDON of {len(ext[F.T_ABANDON])} B"
        if F.T_INLINE in ext and not 3 <= len(ext[F.T_INLINE]) <= 3 + pb:
            return f"T_INLINE of {len(ext[F.T_INLINE])} B"
        if F.T_REC_EXT in ext and len(ext[F.T_REC_EXT]) not in (1, 2):
            return f"T_REC_EXT of {len(ext[F.T_REC_EXT])} B"
        return None

    def _malformed(self, why: str) -> bool:
        log.warning("RX malformed control (%s): dropped", why)
        return False

    def _ctl_pair(self, rx: RxBurst, slot: int, i: int) -> bytes | None:
        """Control codeword i from slots `slot` (RV 0) and `slot + 1` (RV 1),
        combined under a key used for nothing else and dropped after."""
        key = ("ctl", id(rx), i)
        mask = ctl_mask(self.peer, i, self.key)
        rx.decode(slot, mask, 0, key)
        p = rx.decode(slot + 1, mask, 1, key)
        rx.forget(key)
        return p

    def answered(self):
        """Call after sending the reply to the burst just handled."""
        self._answered = True

    def _map(self, core, ext, n_cw, acted) -> list[tuple[int | None, int]]:
        """(seq, rv) per data slot, from the snapshot of my burst the peer
        acted on (resends) and the `new` extension (new codewords)."""
        out = []
        snap = self._snapshots.get(acted)
        rvs = F.unpack_rv(ext.get(F.T_RV, b""), core.k)
        if core.k:
            if snap is None:
                out += [(None, 0)] * core.k
            else:
                cum, received = snap
                seqs, s = [], cum
                while len(seqs) < core.k:
                    if s not in received:
                        seqs.append(s)
                    s += 1
                out += list(zip(seqs, rvs))
        n_new = n_cw - core.n_ctl - core.k
        if n_new > 0:
            if F.T_NEW not in ext:
                out += [(None, 0)] * n_new
            else:
                start = unwrap(ext[F.T_NEW][0], self.rx.cum)
                out += [(start + j, 0) for j in range(n_new)]
        return out

    def _forget_all(self, rx: RxBurst):
        for s in range(self.rx.cum, self.rx.cum + WINDOW):
            rx.forget((self.peer, s))

    def _fail(self, why: str):
        log.warning("link failed: %s", why)
        self.state = FAILED
        self.fail_reason = why

    def _watchdog(self, progress: bool):
        if progress:
            self.no_progress = 0
            self.resyncs = 0
            self.resync_due = False  # a deferred resync is moot once data moves
            return
        if not self.tx.pending():
            return
        self.no_progress += 1
        if self.no_progress >= NO_PROGRESS_TURNS:
            self.no_progress = 0
            self.resyncs += 1
            if self.resyncs > RESYNCS_BEFORE_FAIL:
                self._fail("no progress")
            else:
                self.resync_due = True
                log.info("watchdog: %d turns without progress, resync %d of %d",
                         NO_PROGRESS_TURNS, self.resyncs, RESYNCS_BEFORE_FAIL)
