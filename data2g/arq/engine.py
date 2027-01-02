"""One station's live stack, clocked by audio samples.

`Engine.step(audio_in) -> (audio_out, ptt)` is called once per audio block
at FS: it feeds what was heard to the streaming receiver (receiver.Receiver),
hands headers and bursts to the ARQ session and the gear shifter, and
plays out whatever the session sends, half duplex. Its clock is the
sample count, so the same code runs behind a sound card (data2g/host.py)
or back to back with another Engine through a simulated channel, faster
than real time (tests/test_engine.py).

Recording (`record_dir`): every burst heard is saved as audio with what
the receiver made of it, and every burst sent as its slots, so a session
recorded at both ends can be replayed offline with exact knowledge of
what was on air (scripts/replay.py).

Native: arq/engine.hpp (the same step(); with `worker`, the session stage
on its own thread).
"""

import dataclasses
import json
import logging
import math
import random
import threading
import time
from pathlib import Path

import numpy as np

from .. import codes, config, cpm, cwid, front, hand, handcall, modem, neural, singlecarrier
from ..config import FS, LEADIN_SAMPLES, LEADOUT_SAMPLES, PROFILE, SPREAD_WINDOW, max_codewords
from ..kisslink import KissLink
from ..receiver import NoiseProfile, Receiver, ReplySlot
from . import burst as B
from . import frames as F
from . import link as LK
from . import nod as N
from . import phy as PHY
from . import ping as PG
from . import probe as PR
from . import session as S
from .modes import MODES, SINGLE, burst_seconds, is_cpm, is_movable, max_ctl, single_band
from .policy import (CONNECT, RATE_MARGIN_DEFAULT, RATE_MARGIN_MAX, RATE_MARGIN_MIN,
                     ROBUST_CONNECT, ROBUST_MODES, GearShifter)

log = logging.getLogger("data2g.engine")

# what a peer that hears my starts cut (arq.place.pack) has me add to the PTT delay each time it says so, and the most I go to
TX_DELAY_STEP_S, TX_DELAY_MAX_S = 0.1, 0.5
PATH_KEPT_S = 3600.0  # FM: what a sounding said of a peer's path serves another session this much later: radios get moved and turned up
MAX_BURST_S = 16.0  # longest burst accepted from a header (the shifter's largest is 12 s)
# ...raised per submode to hold one KISS frame this long, with a full control
# (4 codewords, each twice under DUP) and its framing (kisslink.framed_len, and
# the zero before a frame that starts a codeword, as the data's first does): a
# KISS burst grows to carry its first frame (kisslink.next_burst), past 16 s
# in n4, polar and the slowest n10 modes.
# Ack submodes carry no KISS data and keep the 16 s cap.
KISS_FRAME_BYTES = 256  # AX.25 PACLEN
EXPECT_REPLY_S = 0.5  # a reply's start past my burst's end (policy.REPLY_HOLD_MARGIN_S: 0.4-0.6 s measured)
# A timeout's window reading under this is no reply at all (the peer missed my
# burst), which the sim never measures: none. Missed replies read -9..-14 dB at
# MPP -8, empty windows -21..-36 (the clamp); training's lowest is -9.2.
MISSED_MIN_DB = -18.0
# _carrier_hold: something is on air when the last CARRIER_TAIL_S read at least
# CARRIER_Z (NoiseProfile.span_z), re-checked every CARRIER_STEP_S. AWGN, 3.5 s
# spans: noise alone at most 4.1 (750); 16/8-tone CPM at -11 dB all over 9; z
# falls with sqrt(span), so over 1 s ~0.53x that. The whole span since my burst
# held on a reply already over: 2400 MPG/MPP -5 dB lost 3-12%, with failures.
CARRIER_Z = 5.0
CARRIER_TAIL_S = 1.0
CARRIER_STEP_S = 0.25
# a measured burst's energy reading is at least its snr_est less this (_energy).
# Sessions read under snr_est - 3 in 0.3% of bursts (gs data, w and w48):
# right at snr_est (the floor binding in 8.5%), MPG +12 lost 4.1% (11/12
# seeds, 2026-10-21); here the floor is for receiver AGC, 20 dB under
ENERGY_FLOOR_DB = 3.0
# ID frames (docs/arq.md §7a): in a session, one goes ahead of this station's
# turn at least this often (FCC 97.119: every 10 minutes), and one more once
# the session is over: after its last burst (a DISC_ACK), else ID_GUARD_S
# after it closed, when the peer's own ID (after its DISC_ACK) has been heard
ID_INTERVAL_S = 600.0
# PENDING / CANCELPENDING (host --pending, docs/pending-header.md): a CONNECT
# header whose callee hash matches any registered call (self.call or aliases)
# while listening raises PENDING, before the body is read. Its burst then not
# connecting, or PENDING_SLACK_S past its end with no result, cancels it.
# Scanners hold a frequency on PENDING. ID, CQ, control bursts and non-matching
# CONNECTs do not raise it, so the default is "all".
# `fsk`: both robust modes, as connect_mode sends a retry in either.
PENDING_MODES = {"off": frozenset(), "fsk": frozenset(ROBUST_MODES), "ofdm": frozenset(CONNECT.values()),
                 "all": frozenset({*ROBUST_MODES, *CONNECT.values()})}
PENDING_SLACK_S = 3.0
ID_GUARD_S = S.REPLY_START_S
# after my DISC_ACK and ID, the peer still owes its ID: a call of mine would go
# over it, unheard (#438). It starts ID_GUARD_S past mine; its header is heard
# within REPLY_START_S of that.
PEER_ID_HOLD_S = ID_GUARD_S + S.REPLY_START_S
# ...once heard, this past the peer's ID frame (CwSense hears a CW ID after it in
# ~1 s, at most 2.2 s: 15-40 wpm, 0-20 dB, 15 seeds each) or CW ID (CwSense drops
# out in it, under 1.3 s but one at 2.1)
PEER_ID_TAIL_S = ID_GUARD_S
# a call of mine waits for an ID I owe (_id_first), which waits for a quiet
# channel; on one that stays busy, no longer than this past _hold (the peer's
# ID frame and CW ID: ~7 s at 20 wpm, under 15 at 15 wpm)
ID_WAIT_S = 20.0
# CW ID (docs/arq.md §7b), Engine.cw_id: "off", ID frames only; "add", a CW
# ID with each (ahead of a turn: CW, ID frame, burst; after a session: ID
# frame, CW); "only", a CW ID in their place. With it on, a transmission no
# CW ID covers (KISS, a CQ frame, a refused or unanswered call) plans one
# CW_PLAN_S after it, or after the last CW ID when that came under CW_GAP_S
# before it: never two within CW_PLAN_S. The planned ID goes at the next
# chance (ahead of a burst, or alone outside a session), held by BUSY until
# CW_FORCE_S past the plan's start.
CW_ID_MODES = ("off", "add", "only")
CW_PLAN_S = 540.0
CW_GAP_S = 300.0
CW_FORCE_S = 600.0
# Hand refs and rounds (docs/arq.md §9): heard bursts kept addressable, and
# how long an armed HAND LISTEN waits for the burst that anchors its window.
HAND_REFS_KEPT = 64
HAND_ARM_EXPIRE_S = 30.0
HAND_MIN_D_S = 1.0  # the smallest HAND LISTEN d: the window's head is uncollectable
# below hand.SEARCH_S, since rx is off until the anchor burst ends
# The last this many seconds heard (zeros while transmitting), so a HAND OVERHEAR may come late:
# a client hears the REF after the burst's decode, then decides. Covers a whole window (11.76 s)
# with room to spare; 1.9 MB of float64.
HAND_HISTORY_S = 30.0
HAND_CW_TAIL_S = 1.0  # CwSense is ignored while a Hand window is open and this long after:
# a Hand's steady tone near 1500 Hz can read as a CW ID at its edges (CwSense's 1 s history)


def ack_tag(ack: int) -> int:
    """A KISS ACKMODE ack's tag: the ids tnc.KissServer (and native's) hand
    the link carry it in their low 16 bits, big-endian. HAND LISTEN names its
    anchor burst by it."""
    return ack & 0xFFFF


class Recorder:
    """events.jsonl (one JSON object per line), rx_NNNNN.npz per burst
    heard, and audio_in.f16: everything the receiver was fed, float16 at
    FS, sample i at engine time i / FS (zeros while transmitting), so a
    burst the receiver missed can still be looked for offline."""

    def __init__(self, path: str | Path, call: str):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = open(self.dir / "events.jsonl", "a", buffering=1)
        self.audio_file = open(self.dir / "audio_in.f16", "ab")
        self.n = 0
        self.event("start", call=call, wall=time.time(), fs=FS)

    def audio(self, x: np.ndarray):
        self.audio_file.write(x.astype(np.float16).tobytes())

    def event(self, kind: str, **kw):
        self.log.write(json.dumps(dict(kind=kind, **kw), default=_jsonable) + "\n")

    def rx(self, t: float, audio: np.ndarray, header: dict, r: dict | None, meas: dict | None,
           noise: dict | None = None, early: bool = False) -> str:
        name = f"rx_{self.n:05d}.npz"
        self.n += 1
        np.savez_compressed(self.dir / name, audio=audio.astype(np.float32))
        self.event("rx", t=t, file=name, submode=header["spec"].name, n_cw=header["n_cw"],
                   score=header["score"], lost=r is None, meas=meas and {k: v for k, v in meas.items() if k != "movable"}, noise=noise, lock=lock_record(header, r, early))
        return name


def lock_kind(header: dict) -> str:
    """How a burst was locked: the preamble search, the header copy mid-burst, or its family's own way."""
    if header.get("family") in ("cpm", "single", "movable"):
        return header["family"]
    return "copy" if "copy" in header else "preamble"


def lock_record(header: dict, r: dict | None, early: bool) -> str | dict:
    """The recording's `lock` (native's Recorder): a burst received from the wrong lock reads as
    noise (2026-11-23, FM: two 256l bursts locked ~5 ms early). A received OFDM burst: the lock
    and where the receiver put it; otherwise the lock's kind alone."""
    if r is None or r.get("family") == "cpm" or "p0" not in r:
        return lock_kind(header)
    return dict(kind=lock_kind(header), score=float(header["score"]), start=int(header["start"]),
                cfo=float(header.get("cfo", 0.0)), early=early, rx_score=float(r["score"]),
                preamble=int(r["preamble_start"]), p0=int(r["p0"]), shift=int(r["shift"]),
                steps=float(r["steps"][-1]) if len(r["steps"]) else 0.0, slips=int(np.sum(r["slips"])),
                rx_cfo=float(r["cfo"]))


def _jsonable(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, bytes):
        return v.hex()
    return str(v)


def receive_accept(min_header_score: float = 0.0, single: bool = singlecarrier.DEFAULT_ON) -> modem.Accept:
    """The headers a station takes: MAX_BURST_S, or room for a
    KISS_FRAME_BYTES frame where that is longer."""
    from ..kisslink import framed_len

    # FM: only the bands its ARQ uses (frames.BANDS_CODE): no detector runs for w48
    names = [n for n, s in modem.SUBMODES.items() if s.sync_band in F.BANDS_CODE] if PROFILE == "fm" else None
    a = modem.Accept.of(names, MAX_BURST_S, min_header_score)
    out = []
    for n, cw in a.max_cw:
        s = modem.SUBMODES[n]
        if "ack" not in n:
            need = 2 * F.MAX_CTL + -(-(1 + framed_len(KISS_FRAME_BYTES, 1)) // codes.payload_bytes(s))
            cw = max(cw, min(need, max_codewords(s.sync_band)))
        out.append((n, cw))
    # (only the bands a session has modes in: a lock on a mode it cannot name would end it)
    return modem.Accept(tuple(out), a.min_score, single_s=MAX_BURST_S if singlecarrier.HF and single else 0.0,
                        single_bands=tuple(sorted({s.band for s in SINGLE.values()})), movable_s=MAX_BURST_S if PROFILE == "fm" else 0.0)


def _heard_span(h: dict, t: float, spec) -> tuple[float, float]:
    """(start s, seconds) of a heard header's transmission, `t` being now (its stream_end): from its head (a
    universal front's lock: data2g.front) or else its lead-in, for burst_seconds (a CPM burst's dup included). An
    OFDM burst heard without a front under the switch (a CAP_NOFRONT peer's) is the front's length shorter."""
    if "head" in h:
        start = t - (h["stream_end"] - h["head"]) / FS
    else:
        start = t - (h["stream_end"] - h["start"] + LEADIN_SAMPLES) / FS
    if spec is None:
        return start, 0.0
    if h.get("family") == "movable":  # (its mode's name says nothing of its length)
        return start, (h["end"] - h["start"] + LEADIN_SAMPLES) / FS
    secs = burst_seconds(spec, h["n_cw"], h.get("dup", False), h.get("front", True))
    if front.ENABLED and "head" not in h and not is_cpm(spec):
        secs -= front.ofdm_samples() / FS
    return start, secs


class Engine:
    def __init__(self, call: str, policy=None, ptt_delay_s: float = 0.1, record_dir=None, seed: int | None = None,
                 min_header_score: float = 0.0, kiss=None, stats_interval_s: float = 60.0):
        """`kiss`: a data2g.kisslink.KissLink to serve too (broadcast):
        its bursts are peeled off what's heard, and it sends when no ARQ
        session is under way and the channel is free."""
        self.call = call.upper()
        self.aliases = ()
        self.accept_connect = None  # Session.accept_connect, for every session (the host's ACCEPT)
        self.policy_factory = policy or GearShifter
        self.rng = random.Random(seed)
        self.accept = receive_accept(min_header_score)
        # FM has no CPM modes (plan Q2): no CPM lock search either
        self.receiver = Receiver(self.accept, cpm_grids=() if PROFILE == "fm" else tuple(cpm.GRIDS))
        self.receiver.calls = front.ENABLED  # (FM has no fronts, so no Hand calls)
        self.noise = NoiseProfile()  # the passband's noise between bursts (recorded with each burst heard)
        self.ptt_delay = int(ptt_delay_s * FS)
        # seconds from this engine's sample clock to RF for my own audio: keying, the TX lead, the
        # card's output latency, capture backlog. The native station measures it per burst; Hand
        # timing allows for it on both ends (issue #200).
        self.tx_latency_s = 0.0
        self.rec = Recorder(record_dir, self.call) if record_dir else None
        self.n = 0  # samples processed
        self._arrived = time.monotonic()  # when step's block came in (_dd_budget)
        self.tx = None  # [burst, audio, position]
        self.session = None
        # (session, until): one ABORT dropped, which answers its peer's DISC till then (_aborted_disc)
        self._aborted = None
        self.store = {}  # soft bits per codeword key, across bursts (phy.ModemRx)
        self._inc_rx = None  # (header start, its ModemRx): the burst being decoded as it arrives
        self.chat = False
        self._idle_close_s = None  # set_idle_close
        self.nofront = True  # set_nofront: Session.nofront (CAP_NOFRONT) for the next session
        self.single = singlecarrier.DEFAULT_ON  # set_single: Session.single (CAP_SINGLE) for the next session
        self.tx_const_env = False  # set_tx_const_env: Session.tx_const_env (REQ_TX_CONST_ENV) for the next session
        self.cap = 2  # set_cap
        self.rate_margin = RATE_MARGIN_DEFAULT  # set_rate_margin: GearShifter.rate_margin (issue #668)
        self._extra: list = []  # bursts outside any session (CQ frames), sent when the channel is free
        self._ping_replied: dict = {}  # caller -> time of our last ping reply (PG.REPLY_HOLDOFF_S)
        self._ping_sent: set = set()  # stations we pinged, until their reply
        self._paths: dict = {}  # peer -> (arq.place.Path, when last heard): _keep_path
        self._burst_end = 0  # the last burst whose header was heard: its end, in samples fed
        self._sounding = None  # the first sample of the peer's sounding (arq.place) still arriving behind its burst: my reply waits for it
        self._probes: list = []  # pings heard whose probe is still arriving: [from, to, report, first sample]
        self._fed = 0  # stream samples heard, this block's included (self.n's basis)
        self._hold_to = 0  # a head this version doesn't know asked for the channel until then (self.n's basis, #507)
        self._events: list[str] = []  # host notifications from outside the session (CQFRAME)
        self.kiss = kiss
        if kiss is not None:
            kiss.single = self.single  # (no port moved: the host may yet turn them on)
        self.receiver.sense = True  # data2g_on_air: BUSY (channel_busy) and the KISS hold (_kiss_burst)
        self.stats_interval_s = stats_interval_s
        self.kiss_rx: list[tuple[int, bytes, int]] = []  # (port, frame, cmd) heard for KISS clients
        # each burst's share of kiss_rx: (the index of its first frame, its submode), for take_kiss_bursts
        self.kiss_rx_modes: list[tuple[int, str]] = []
        self._tx_kiss = False  # the burst on air is not the session's: KISS, a Hand, an ID after a session
        self._carrier_for = None  # the burst end (_tx_end) a carrier hold was logged for
        self._kiss_busy = 0  # samples of unbroken BUSY a queued KISS burst has waited
        self._kiss_deferred = False  # the queued KISS burst has waited on BUSY
        self._kiss_slot = 0  # next p-persistence slot, samples
        self.id_interval_s = ID_INTERVAL_S
        self._id_for = None  # the session ID frames are being sent for
        self._id_due: float | None = None  # its next ID (None: closed, its last ID pending or sent)
        self._id_pending: list | None = None  # [session, earliest time]: its last ID, after it closed
        self._closing: B.TxBurst | None = None  # my DISC_ACK with my last ID after it: at its end, _peer_id_hold
        self._peer_id_hold = 0.0  # no call, CQ or KISS before this: the peer's last ID is due (PEER_ID_HOLD_S)
        self._hold = 0.0  # nothing new goes before this (the peer's last ID may follow its DISC_ACK)
        self.cw_id = "off"  # CW_ID_MODES
        self.pending = "all"  # PENDING_MODES' key
        self._pend: list | None = None  # PENDING raised: [deadline, its burst heard]
        self.cw_wpm = cwid.WPM
        self._hand_round = "full"  # hand_round's
        self._channel_estimator = neural.DEFAULT  # channel_estimator's
        self.cw = cwid.CwSense()  # a CW ID heard holds what would key over it (_cw_hold)
        self._cw_heard = False  # the last block's (logged once per ID)
        self._cw_until = 0.0  # nothing outside a session goes before this: ID_GUARD_S past a CW ID heard
        self._cw_at: float | None = None  # the planned CW ID (CW_PLAN_S)
        self._cw_last: float | None = None  # my last CW ID's start
        self._span = None  # the burst being heard: (start, end) engine time, its mode (energy inputs)
        self._tx_end = None  # when my last burst ended (a timeout's expected reply follows it)
        self.hand_refs: dict[int, tuple[float, float, float]] = {}  # heard burst id -> (end s, cfo Hz, snr dB)
        self._hand_ref_n = 0
        self._heard: list[tuple[str, float]] = []  # take_heard
        self._hand_tx = None  # a scheduled Hand (docs/arq.md §9): [first audio sample, audio, channel]
        self._hand_listen = None  # an armed or open Hand window: dict(d, tag, channels, armed, open, ...)
        self._hand_hold = 0.0  # no CQ/broadcast/CW starts before this (an open Hand window)
        self._call_hold = 0.0  # ... nor before this (a heard Hand call's window): HAND CANCEL leaves it
        self._call_span = None  # a Hand call arriving: its (start s, end s)
        self._test_acks = []  # tests: (port, ack) the burst on air carries, as KissLink.on_sent's (native: test_tx's)
        self._hand_out: list[str] = []  # REF/HAND lines for the host; the decoder thread appends (lock)
        self._hand_lock = threading.Lock()
        self._hist = np.zeros(int(HAND_HISTORY_S * FS))  # sample i at [i % len]: HAND_HISTORY_S's ring
        self._timeouts = 0  # the station's timeouts already reported as missed bursts
        self.slot = ReplySlot()  # where and how the peer's replies arrive (the receiver's expected slot, §3a)
        self._nod = None  # the nod search after my burst (_watch_nods): [(key, lo, hi), cfo, audio chunks, samples]
        self._new_session()

    # -- host side ---------------------------------------------------------------------
    # What data2g/host.py (and native core/host) drives: the session through
    # listen/connect/disconnect/abort, events() for its notifications, and
    # channel_busy, tx_submode and take_kiss_bursts for what it reports. The host
    # still reads the session itself for its state, call, cap and bytes.

    @property
    def now(self) -> float:
        return self.n / FS

    @property
    def channel_busy(self) -> bool:
        """The host's BUSY ON/OFF (receiver.Receiver.channel_busy, a stated hold,
        or a CW ID heard). Not the first two while we transmit: the receiver
        hears nothing then, and the channel is ours."""
        return (self.tx is None and (self.receiver.channel_busy or self._stated_hold)) or self._cw_heard

    @property
    def _stated_hold(self) -> bool:
        """A head heard whose mode or version we don't know asked for the channel
        until later than now (front.hold_s). Kept here, not in the receiver
        alone: that is reset after each burst of ours."""
        return self._fed < self._hold_to

    def _hear_unknown(self):
        """Take what such heads ask for: BUSY (channel_busy) and the KISS hold (_kiss_burst), nothing of a session's."""
        for u in self.receiver.take_unknown():
            h = u["header"]
            self._hold_to = max(self._hold_to, self._fed + u["left"])
            log.info("RX %shead of a mode we don't know (mode %d, version %d): %s", "200 Hz " if u["narrow"] else "",
                     h.mode, h.version, f"BUSY for {u['left'] / FS:.1f} s" if u["left"] else "no hold")

    @property
    def sense(self) -> bool:
        """Mid-burst Data2G BUSY sensing (Receiver.sense)."""
        return self.receiver.sense

    @sense.setter
    def sense(self, on: bool):
        self.receiver.sense = bool(on)
        if not on:
            self.receiver._present = self.receiver._blind = False

    @property
    def tx_submode(self) -> str | None:
        """The submode of the burst on air (the session's, when an ID rides with it), None if none."""
        return self.tx[0].submode if self.tx else None

    def take_kiss_rx(self) -> list[tuple[int, bytes, int]]:
        """(port, frame, cmd)s heard for KISS clients since the last call."""
        out, self.kiss_rx, self.kiss_rx_modes = self.kiss_rx, [], []
        return out

    def take_kiss_bursts(self) -> list[tuple[str, list[tuple[int, bytes, int]]]]:
        """take_kiss_rx's frames by the burst they came in: (the submode it
        was received in, its (port, frame, cmd)s), in order. Only bursts with
        a frame for a KISS port. The host's, for the KISS port's RXMODE ON
        clients (docs/broadcast.md §5)."""
        starts, frames = self.kiss_rx_modes, self.take_kiss_rx()
        ends = [i for i, _ in starts[1:]] + [len(frames)]
        return [(mode, frames[i:j]) for (i, mode), j in zip(starts, ends)]

    def set_accept_connect(self, f):
        """`f(caller, callee) -> bool` answers each incoming CONNECT (the
        host's ACCEPT), for the session now and every later one."""
        self.accept_connect = self.session.accept_connect = f

    @property
    def tx_samples(self) -> int:
        """The burst on air's length in samples (its audio, PTT delay included), 0 if none."""
        return len(self.tx[1]) if self.tx else 0

    def _new_session(self):
        if self.tx is not None:
            self._tx_kiss = True  # the old session's burst (its DISC_ACK): its end starts no reply timer of the new one's
        self.session = S.Session(self.call, self.policy_factory(), rng=random.Random(self.rng.random()),
                                 aliases=self.aliases, stats_interval_s=self.stats_interval_s,
                                 accept_connect=self.accept_connect)
        self.session.set_chat(self.chat)
        self.session.cap = self.session.own_cap = self.cap
        self.session.idle_close_s = self._idle_close_s
        self.session.nofront = self.nofront
        self.session.single = self.single
        self.session.tx_const_env = self.tx_const_env
        if hasattr(self.session.policy, "tx_const_env"):
            self.session.policy.tx_const_env = self.tx_const_env and bool(F.SUPPORTED_REQ & F.REQ_TX_CONST_ENV)
        if hasattr(self.session.policy, "rate_margin"):
            self.session.policy.rate_margin = self.rate_margin
        self.store = {}
        self.session_snr = None  # the last of its peer's bursts claimed: snr_est (host SN)
        self.peer_cfo = None  # ... its CFO, Hz (Receiver.words_cfo)

    def listen(self, on: bool = True):
        """Answer calls to this station (on), or stop (an idle session)."""
        if self.session.state in (S.CLOSED, S.LISTEN, S.IDLE):
            self._new_session()
            if on:
                self.session.listen()

    def set_call(self, call: str, *aliases: str):
        """Takes effect now if no session is under way, else for the next.
        `aliases`: more calls to answer connects to. ValueError for a call that won't pack."""
        for c in (call, *aliases):
            F.pack_call(c)
        self.call = call.upper()
        self.aliases = tuple(a.upper() for a in aliases)
        if self.session.state in (S.IDLE, S.LISTEN, S.CLOSED):
            listening = self.session.state == S.LISTEN
            self.listen(listening)

    def disconnect(self):
        """End the session gracefully: the peer is told, and what's queued still goes."""
        self.session.disconnect()

    def abort(self):
        """Drop the session and anything on air, at once (no DISC). One that
        had a link still answers its peer's DISC for LINK_LOST_S, by when
        the peer has given up anyway (_aborted_disc, #439)."""
        old = self.session
        self._aborted = None
        if old.station is not None:
            old.abort()
            self._aborted = (old, self.now + S.LINK_LOST_S)
        self.tx = None
        self._tx_kiss = False  # a Hand or KISS burst cut short: the next burst's end is the session's
        self._nod = self._inc_rx = self._span = self._sounding = None
        self.receiver.reset()
        self.cw.reset()
        self._new_session()

    def connect(self, peer: str, cap: int, tries: int | None = None):
        """`tries`: CONNECTs sent before giving up (None: session.CONNECT_TRIES)."""
        if self.session.state not in (S.IDLE, S.LISTEN, S.CLOSED):
            raise RuntimeError(f"session {self.session.state}")
        F.pack_call(peer)  # ValueError before any state changes
        self._new_session()
        self.session.connect_tries = tries
        self.session.connect(peer, cap, self.now)

    def set_cap(self, cap: int):
        """This station's bandwidth cap code (the host's BW500...: modes.CAP_HZ)
        for the calls it answers: a session gets the lower of it and the
        caller's. Not for the session under way; connect() takes its own."""
        self.cap = self.session.own_cap = cap
        if self.session.state in (S.IDLE, S.LISTEN, S.CLOSED):
            self.session.cap = cap

    def set_chat(self, on: bool):
        self.chat = on
        self.session.set_chat(on)

    def set_nofront(self, on: bool):
        """CAP_NOFRONT (Session.nofront: the peer may drop its in-session OFDM fronts, this station band-searches)
        from the next session; the idle one too (the host's "Drop fronts in sessions")."""
        self.nofront = on
        if self.session.station is None:
            self.session.nofront = on

    def set_single(self, on: bool):
        """The single-carrier modes (Session.single: CAP_SINGLE) from the next session; the idle one too. Heard from
        now on: another station's bursts in them hold BUSY and show their length, where off they are an unknown front."""
        self.single = on
        self.accept = self.receiver.accept = dataclasses.replace(
            self.accept, single_s=MAX_BURST_S if singlecarrier.HF and on else 0.0)
        if self.session.station is None:
            self.session.single = on
        if self.kiss is not None:
            self.kiss.set_single(on)

    def set_tx_const_env(self, on: bool):
        """REQ_TX_CONST_ENV (Session.tx_const_env: transmit constant-envelope CPM/FSK modes only, issue #211)
        from the next session; the idle one too (also governs CQ/ID frames while idle)."""
        self.tx_const_env = bool(on)
        if self.session.station is None:
            self.session.tx_const_env = self.tx_const_env
            if hasattr(self.session.policy, "tx_const_env"):
                self.session.policy.tx_const_env = self.tx_const_env and bool(F.SUPPORTED_REQ & F.REQ_TX_CONST_ENV)

    def set_rate_margin(self, margin: int):
        """GearShifter.rate_margin (issue #668): 0 off, 1 normal (default), 2 more.
        Applies immediately to this session and future sessions."""
        m = int(margin)
        if m < RATE_MARGIN_MIN or m > RATE_MARGIN_MAX:
            raise ValueError(f"rate_margin: {margin!r} not in {RATE_MARGIN_MIN}..{RATE_MARGIN_MAX}")
        self.rate_margin = m
        if hasattr(self.session.policy, "rate_margin"):
            self.session.policy.rate_margin = m

    def set_idle_close(self, s: float | None):
        """A connected session with no data this long, seconds, disconnects;
        this session and the next. None: session.IDLE_CLOSE_S."""
        self._idle_close_s = self.session.idle_close_s = s

    @property
    def idle_close_s(self) -> float:
        return S.IDLE_CLOSE_S if self._idle_close_s is None else self._idle_close_s

    @property
    def hand_round(self) -> str:
        """hand.ROUNDS' key: "full", or "cheap" (--hand-decoder cheap's grids)."""
        return self._hand_round

    @hand_round.setter
    def hand_round(self, v: str):
        if v not in hand.ROUNDS:
            raise ValueError(f"hand_round: {v!r} not in {sorted(hand.ROUNDS)}")
        self._hand_round = v

    @property
    def channel_estimator(self) -> str:
        """neural.SETTINGS': "off" (the LMMSE alone), "lite" or "full" (a net corrects its estimate)."""
        return self._channel_estimator

    @channel_estimator.setter
    def channel_estimator(self, v: str):
        if v not in neural.SETTINGS:
            raise ValueError(f"channel_estimator: {v!r} not in {neural.SETTINGS}")
        self._channel_estimator = v

    # -- Hand bursts (the D2G net's show of hands: data2g/hand.py, docs/arq.md §9) ----

    def hand_send(self, ref: int, tag: int, d_s: float, channel: int, payload: int, wide: bool = False):
        """Schedule a Hand: `payload`'s 63 bits in channel `channel` of its
        form's (hand.NARROW, or `wide`: hand.WIDE, HF only), on air
        `d_s` seconds after the end of heard burst `ref`, shifted by that
        burst's cfo so it lands in net control's channel map. ValueError:
        unknown ref, bad numbers, or one already waiting."""
        if ref not in self.hand_refs:
            raise ValueError(f"no ref {ref}")
        if self._hand_tx is not None:
            raise ValueError("a Hand is already waiting")
        self._overhear_end()  # my own Hand takes precedence over a bystander's window
        form = hand.form_for(wide)
        if not 0 <= channel < form.n_channels or not 0 <= tag <= 255:
            raise ValueError("bad channel or tag")
        if not 0 <= payload < 2 ** 64 or not 0 < d_s < HAND_ARM_EXPIRE_S:
            raise ValueError("bad payload or delay")
        if hand.FM and self.ptt_delay > hand.PTT_MAX_SAMPLES:
            raise ValueError("PTT delay over the slot's budget")  # my carrier would cover the slot before
        payload &= (1 << hand.PAYLOAD) - 1  # 16 hex digits, the top bit ignored (docs/arq.md §9)
        end, cfo, _ = self.hand_refs[ref]
        target = int(round((end + d_s - self.tx_latency_s) * FS)) - self.ptt_delay + hand.slot_offset(channel)
        if target < self.n:
            raise ValueError("the slot has passed")
        audio = np.concatenate([np.zeros(self.ptt_delay), PHY.tone_scale(hand.tx_audio(tag, payload, channel, cfo, form))])
        self._hand_tx = [target, audio, channel]

    def hand_listen(self, d_s: float, tag: int, ack: int, channels: list[int], wide: bool = False):
        """Arm a Hand window opening d_s seconds after the end of the burst
        carrying the KISS frame whose ACKMODE tag is `ack` (16 bits, the tag's
        two bytes big-endian): the client names the burst its call goes in,
        so a CQ, ID or session burst sent first can't move the window. Capture
        it +-hand.SEARCH_S, decode `channels` with the CRC seeded by `tag`, and
        report through take_hand_events (`wide`: hand.WIDE's channels). While a window is open no CQ,
        broadcast or CW ID of mine starts."""
        if not 0 <= tag <= 255 or not 0 <= ack <= 0xFFFF:
            raise ValueError("bad tag")
        if not HAND_MIN_D_S <= d_s < HAND_ARM_EXPIRE_S:
            raise ValueError("bad delay")
        form = hand.form_for(wide)
        if not channels or any(not 0 <= c < form.n_channels for c in channels):
            raise ValueError("bad channels")
        channels = list(dict.fromkeys(channels))  # listed twice: decoded once
        self._overhear_end()  # my own window takes precedence over a bystander's
        if self._hand_listen is not None:  # its round still owes a HAND END
            raise ValueError("a Hand window is already waiting")
        self._hand_listen = dict(d=int(round(d_s * FS)), tag=tag, ack=ack, channels=channels,
                                 form=form, armed=self.n, open=False, buf=[], first=0, next=0, lo=0, hi=0, anchor=0)

    def hand_call(self, d_s: float, tag: int, channels: int, client: int, form: str, cap: int = 0, wide: bool = False):
        """Queue a Hand call (data2g.handcall; `form`: one of its FORMS) and arm
        the window it opens: channels 0 to `channels` - 1 (`wide`: of
        hand.WIDE's, and the call says so), d_s seconds (to the
        nearest 0.5) after its own end. It goes ahead of queued KISS frames,
        when a broadcast burst could; HAND CALLED says it has keyed. One
        window at a time, as hand_listen. `cap`: the bandwidth code its TX
        filter is for. ValueError: FM (no fronts), bad numbers, my callsign
        not packable, or a window armed or open."""
        if not front.ENABLED:
            raise ValueError("no Hand calls on FM")
        if form not in handcall.FORMS:
            raise ValueError("bad form")
        payload = handcall.pack(self.call, tag, d_s, channels, client, wide)
        self._overhear_end()
        if self._hand_listen is not None:
            raise ValueError("a Hand window is already waiting")
        self._hand_listen = dict(d=int(handcall.unpack(payload).delay_s * FS), tag=tag, ack=None,
                                 channels=list(range(channels)), form=hand.form_for(wide), armed=self.n, open=False, buf=[], first=0, next=0,
                                 lo=0, hi=0, anchor=0, call=handcall.CallBurst(payload, form, cap))

    def _call_waiting(self):
        """hand_call's burst until its window opens, None without one."""
        hl = self._hand_listen
        return hl.get("call") if hl is not None and not hl["open"] else None

    def hand_overhear(self, ref: int, d_s: float, channels: list[int], wide: bool = False):
        """A bystander's Hand window (issue #210): d_s seconds after heard
        burst `ref` ends (decoded or LOST), where the answerers to it time
        theirs, decoded under any tag (`wide`: hand.WIDE's channels). Passive: it holds none of my bursts,
        and my own HAND SEND or LISTEN ends it (HAND END). Its Hand lines add
        the tag that passed. ValueError: unknown ref, bad numbers, its slot
        already past, or a window already waiting."""
        if ref not in self.hand_refs:
            raise ValueError(f"no ref {ref}")
        if not 0 < d_s < HAND_ARM_EXPIRE_S:
            raise ValueError("bad delay")
        form = hand.form_for(wide)
        if not channels or any(not 0 <= c < form.n_channels for c in channels):
            raise ValueError("bad channels")
        if self._hand_listen is not None:
            raise ValueError("a Hand window is already waiting")
        a, d = int(round(self.hand_refs[ref][0] * FS)), int(round(d_s * FS))
        old = max(0, self.n - len(self._hist))  # the oldest sample the ring still holds
        if old > a + d:  # the slot itself is older than the ring
            raise ValueError("the slot has passed")
        hl = self._hand_listen = dict(d=d, tag=None, ack=None, channels=list(dict.fromkeys(channels)), form=form,
                                      armed=self.n, open=True, passive=True, buf=[], first=0, next=0, anchor=a,
                                      lo=a + d - hand.SEARCH_SAMPLES,
                                      hi=a + d + hand.SEARCH_SAMPLES + hand.LEN_SAMPLES + hand.slot_offset(max(channels)))
        first, last = max(hl["lo"], old), min(self.n, hl["hi"])
        if first < last:  # late: what the window already holds comes from the ring
            idx = np.arange(first, last) % len(self._hist)
            hl.update(buf=[self._hist[idx]], first=first, next=self.n)
            if self.n >= hl["hi"]:  # all of it: decode now
                self._hand_close()

    def _overhear_end(self):
        if self._hand_listen is not None and self._hand_listen.get("passive"):
            self._hand_listen = None
            self._hand_event("HAND END")

    def hand_cancel(self):
        """Stop a waiting Hand and an armed or open window (docs/arq.md §9):
        a client that went must not leave its Hand and window holding the
        radio. A window that existed ends with HAND END. Idempotent."""
        self._hand_tx = None
        if self._hand_listen is not None:
            self._hand_listen = None
            self._hand_event("HAND END")
        self._hand_hold = 0.0

    def take_hand_events(self) -> list[str]:
        """REF and HAND lines since the last call (docs/arq.md §9): one REF
        per decoded burst, and a round's HAND lines (made on the decoder
        thread, hence the lock)."""
        with self._hand_lock:
            out, self._hand_out = self._hand_out, []
        return out

    def take_heard(self) -> list[tuple[str, float]]:
        """(submode, snr_est dB) of each burst decoded since the last call:
        the host's SN and BITRATE RX lines (docs/arq.md §9)."""
        out, self._heard = self._heard, []
        return out

    def _hand_event(self, line: str):
        with self._hand_lock:
            if len(self._hand_out) > 1000:  # a bare Engine with no host to drain it: don't grow
                self._hand_out.clear()
            self._hand_out.append(line)

    def _hand_collect(self, x: np.ndarray, k: int):
        """An open Hand window's audio, and an armed listen's expiry."""
        hl = self._hand_listen
        if hl is None:
            return
        if not hl["open"]:
            if self.n - hl["armed"] > HAND_ARM_EXPIRE_S * FS:
                self._hand_listen = None
                self._hand_event("HAND END EXPIRED")
            return
        if self.n + k > hl["lo"]:
            if not hl["buf"]:
                hl["first"] = hl["next"] = self.n
            if self.n > hl["next"]:  # blocks I spent transmitting: silence, so sample times stay true
                hl["buf"].append(np.zeros(min(self.n, hl["hi"]) - hl["next"]))
            if self.n <= hl["hi"]:  # a block past the window's end (a long gap) is not the window's
                hl["buf"].append(x)
            hl["next"] = self.n + k
        if self.n + k >= hl["hi"] and hl["buf"]:
            self._hand_close()

    def _hand_close(self):
        """The open window's capture is complete: its round goes to a decoder thread."""
        hl, self._hand_listen = self._hand_listen, None
        nominal = hl["anchor"] + hl["d"] - hl["first"]
        # first past lo: the window's head went uncaptured (my own burst
        # ran into it, or older than the ring) - the round reports how much
        short = f"HAND SHORT {int(round((hl['first'] - hl['lo']) * 1000 / FS))}" if hl["first"] > hl["lo"] else None
        threading.Thread(target=self._hand_decode,
                         args=(np.concatenate(hl["buf"]), hl["tag"], hl["channels"], nominal, short, hand.ROUNDS[self.hand_round], hl["form"]),
                         name="hand-decode", daemon=True).start()

    def _hand_decode(self, y: np.ndarray, tag: int | None, channels: list[int], nominal: int, short: str | None, rnd: dict,
                     form: hand.Form):
        """The round's decodes off the audio thread (~2.4 s of CPU for 40
        channels on a desktop): a line per Hand decoded (tag None, an
        overheard window: any tag, which the line adds), then HAND SHORT if
        the window's head was missed, then HAND END. A negative nominal: the
        slot lies before the capture, so no decodes (a search reaching past
        the capture's head reads zeros, as hand.bins pads). A decoder exception costs the round, not the station."""
        lines = []
        channels = [c for c in channels if nominal + hand.slot_offset(c) >= 0]
        if channels:
            try:
                res = hand.decode_window(y, tag, channels, nominal, rnd, form)
                lines = [f"HAND {r['c']} {r['payload']:016x} {r['snr']:.1f} {r['dt_ms']:.0f}"
                         + (f" {r['tag']}" if tag is None else "") for r in res]
            except Exception:
                log.exception("hand decode failed")
        for line in lines + ([short] if short is not None else []) + ["HAND END"]:
            self._hand_event(line)

    def _pending_match(self, ev: dict) -> bool:
        """Whether header event `ev` is a CONNECT addressed to one of our registered calls (docs/pending-header.md)."""
        ch = ev.get("connect_hash")
        if ch is None:
            return False
        name = ev["spec"].name
        if name not in PENDING_MODES[self.pending]:
            return False
        info = cpm.connect_header_for(name) if ev.get("family") == "cpm" else modem.connect_header_for(name)
        if info is None:
            return False
        bits = info[2]
        return any(config.connect_hash(c, bits) == ch for c in (self.call, *self.aliases))

    def _pending_resolve(self):
        """A PENDING whose burst has been read, or is overdue: CANCELPENDING
        unless it connected (CONNECTED says so)."""
        p = self._pend
        if p is not None and (p[1] or self.now > p[0]):
            self._pend = None
            if self.session.state != S.CONNECTED:
                self._events.append("CANCELPENDING")

    def events(self) -> list[str]:
        """Host notifications since the last call, oldest first, one line of
        space-separated words each (the host splits them; native Engine::events
        gives the same lines): "CONNECTED peer", "DISCONNECTED why" (why may
        be several words), "CQFRAME call cap" (cap: policy.CAP_HZ's key),
        "ID call key" (key: the session key, decimal)."""
        self._pending_resolve()
        ev, self.session.events[:] = self._events + list(self.session.events), []
        self._events = []
        return ev

    def send_cq(self, call: str, cap: int):
        """A CQ frame (VARA's CQFRAME): call and bandwidth, heard by anyone,
        no session. Not while one is under way."""
        if self.session.state not in (S.IDLE, S.LISTEN, S.CLOSED):
            raise RuntimeError(f"session {self.session.state}")
        self._extra.append(self._open_frame(cap, F.T_CQ, F.pack_cq(call, cap)))

    def send_ping(self, to: str, cap: int = 1):
        """FM: a ping to `to` (arq.ping): an identity burst and the sounding
        probe behind it, which measures both bandwidths (`cap` is accepted for
        the host's PING call [NARROW|WIDE]). Its reply comes back as PINGACK
        and PINGVERDICT events. Not while a session is under way."""
        if PROFILE != "fm" or cap not in (1, 2):
            raise ValueError("ping: FM only, cap 1 (NARROW) or 2 (WIDE)")
        if self.session.state not in (S.IDLE, S.LISTEN, S.CLOSED):
            raise RuntimeError(f"session {self.session.state}")
        F.pack_call(to)  # ValueError now, not at send
        self._ping_sent.add(to)
        self._extra.append(self._ping_burst(to, None))

    def _ping_burst(self, to: str, report: bytes | None) -> B.TxBurst:
        """A ping (or, with `report`, a reply): its identity burst at the top
        modes' level, the probe behind it."""
        pb = self.session.policy.payload_bytes(PG.PING_MODE)
        payloads = F.Control(F.Core(ftype=F.SESSION), {F.T_PING: PG.ping_body(self.call, to, report)}).pack(pb)
        return B.TxBurst(PG.PING_MODE, [B.Slot(B.ctl_mask(0, i, 0), 0, p) for i, p in enumerate(payloads)], 0, 1,
                         probe=True)

    def _ping(self, body: bytes, ev: dict | None):
        """A ping's identity burst heard: if it is to us, its probe follows from
        the burst's end; keep its place in the stream (_probe_check reads it
        from the history ring once it is all in)."""
        frm, to, report = PG.unpack_ping(body)
        if to not in (self.call, *self.aliases) or not ev or "end" not in ev["header"]:
            return
        # (not by the audio's length, which the receiver cuts short of this block's end: up to 50 ms out, and a strong signal's S/N read -2 to 22 dB)
        self._probes.append([frm, to, report, self._burst_end + LEADOUT_SAMPLES])

    def _keep_path(self, new: bool, t: float):
        """FM: a session's path (arq.place.Path) kept for the next one with that peer; `new`: this session is, and takes the last one's."""
        policy, peer = self.session.policy, self.session.peer
        if new and peer in self._paths and t - self._paths[peer][1] <= PATH_KEPT_S:
            policy.keep_path(self._paths[peer][0])
        if policy.path is not None and policy.path.sounded:
            self._paths[peer] = (policy.path, t)

    def _sounding_check(self):
        """The peer's sounding, once it is all in: to the shifter, before my answer is built."""
        n, first = PR.n_samples(), self._sounding
        if self._fed < first + n:
            return
        self._sounding = None
        if first >= self._fed - len(self._hist):
            self.session.policy.sounded(PR.analyse(self._hist[np.arange(first, first + n) % len(self._hist)]))
            log.info("RX sounding: %s", getattr(self.session.policy, "path", None))

    def _probe_check(self, t: float):
        """Probes now wholly heard: measure them; a ping: PING, and a reply when
        free (once per caller per REPLY_HOLDOFF_S); a reply to ours: PINGACK (how
        ours arrived there, and theirs here) and PINGVERDICT lines (probe.verdict)."""
        n = PR.n_samples()
        for p in [p for p in self._probes if self._fed >= p[3] + n]:
            self._probes.remove(p)
            frm, to, report, first = p
            if first < self._fed - len(self._hist):
                continue
            y = self._hist[np.arange(first, first + n) % len(self._hist)]
            m = PR.summary(PR.analyse(y), PG.level(y))
            if report is None:
                log.info("RX PING from %s: %s", frm, PR.fmt(m))
                self._events.append(f"PING {frm} {to} {PR.fmt(m)}")
                last = self._ping_replied.get(frm)
                if self.session.state in (S.IDLE, S.LISTEN, S.CLOSED) and (last is None or t - last >= PG.REPLY_HOLDOFF_S):
                    self._ping_replied[frm] = t
                    self._extra.append(self._ping_burst(frm, PR.pack_report(m)))
                continue
            far = PR.unpack_report(report)
            log.info("RX PINGACK from %s: far %s, near %s", frm, PR.fmt(far), PR.fmt(m))
            self._events.append(f"PINGACK {frm} far {PR.fmt(far)} near {PR.fmt(m)}")
            if frm in self._ping_sent:
                self._ping_sent.discard(frm)
                self._events += [f"PINGVERDICT {frm} {v}" for v in PR.verdict(far)]

    def _open_frame(self, cap: int, ext: int, body: bytes, more: tuple = ()) -> B.TxBurst:
        """A control-only burst anyone can read (frame type SESSION, mask 0),
        in the cap's connect mode. more: (extension, body)s, the first that leaves it one codeword goes too."""
        policy = self.session.policy
        mode = policy.connect_mode(cap)
        room = policy.ctl_payload_bytes(mode)
        payloads = F.Control(F.Core(ftype=F.SESSION), {ext: body}).pack(room)
        for e, b in more:
            both = F.Control(F.Core(ftype=F.SESSION), {ext: body, e: b}).pack(room)
            if len(both) == 1:
                payloads = both
                break
        return B.TxBurst(mode, [B.Slot(B.ctl_mask(0, i, 0), 0, p) for i, p in enumerate(payloads)], 0, cap)

    def _id_frame(self, s: S.Session) -> B.TxBurst:
        log.info("TX ID %s", s.call)
        side = s.station.direction
        return self._open_frame(s.cap, F.T_ID, F.pack_id(s.call, s.station.key),
                                ((F.T_ID_SIDE, F.pack_id_side(side, s.peer)), (F.T_ID_SIDE, F.pack_id_side(side))))

    def _id_check(self, t: float):
        """Track the session ID frames are owed for; once it closes, its last ID is pending."""
        s = self.session
        if s.station is None:
            return
        if s is not self._id_for:
            self._id_for, self._id_due = s, t + self.id_interval_s
        if s.state == S.CLOSED and self._id_due is not None:
            self._id_due = None
            self._id_pending = [s, t + ID_GUARD_S]
            self._hold = t + ID_GUARD_S

    def _id_first(self, t: float) -> bool:
        """An earlier session's ID is owed and my new session has a burst to
        send, which waits for it: whether the ID goes now, guard or not. An
        answer (CONNECT_ACK, CONNECT_NAK): yes, its caller has stopped sending
        and waits for it. My own CONNECT: only once ID_WAIT_S has passed."""
        due = self.session.next_event()
        return due is not None and t >= due and (self.session.state != S.CONNECTING or t >= self._hold + ID_WAIT_S)

    def _ids(self, s: S.Session, ahead: bool) -> list:
        """Session `s`'s ID as cw_id has it: an ID frame, a CW ID, or both
        (`ahead` of a turn: the CW first, so it opens the transmission)."""
        frame = [] if self.cw_id == "only" else [self._id_frame(s)]
        cw = [] if self.cw_id == "off" else [self._cw_burst(s.call)]
        return cw + frame if ahead else frame + cw

    def _cw_burst(self, call: str) -> cwid.CwBurst:
        log.info("TX CW ID %s", call)
        return cwid.CwBurst(cwid.id_text(call), self.cw_wpm)

    def _with_id(self, burst: B.TxBurst, t: float) -> tuple[list, B.TxBurst]:
        """A session's burst -> (the bursts to send back to back, the session's
        among them): an ID first when one is due, or the pending last ID after
        a closed session's final burst (its DISC_ACK; a CONNECT_NAK goes after
        it). A nod behind an ID
        would miss its slot (on air 2026-11-15: 3.1 s past the peer's burst,
        its window ended at 1.8): it goes as the control it stands for."""
        s = self.session
        if s.state == S.CLOSED and self._id_pending is not None:
            self._id_pending = None
            if burst is s._nak:  # not listening since: a refusal goes after the ID, as any answer
                return [*self._ids(s, True), burst], burst
            self._closing = burst
            return [burst, *self._ids(s, False)], burst
        if s is self._id_for and self._id_due is not None and t >= self._id_due:
            self._id_due = t + self.id_interval_s
            if burst.nod is not None:
                log.info("TX b%d: an ID goes ahead, so its nod goes as its control", burst.burst_seq % F.BURST_MOD)
                burst = dataclasses.replace(burst, nod=None)
            return [*self._ids(s, True), burst], burst
        return [burst], burst

    def _cw_ready(self, t: float) -> bool:
        return self.cw_id != "off" and self._cw_at is not None and t >= self._cw_at

    def _cw_ahead(self, bursts: list, t: float) -> list:
        """Outside a session: the planned CW ID ahead of `bursts` once due."""
        return [self._cw_burst(self.call), *bursts] if self._cw_ready(t) else bursts

    def _cw_due(self, t: float, ok: bool) -> bool:
        """The planned CW ID alone, outside a session: when `ok` (free, no
        BUSY), or regardless once CW_FORCE_S past the plan's start."""
        return (self._cw_ready(t) and self.session.state in (S.IDLE, S.LISTEN, S.CLOSED)
                and self._id_pending is None and (ok or t >= self._cw_at - CW_PLAN_S + CW_FORCE_S))

    def _cw_plan(self, bursts: list, lens: list[int], t: float):
        """CW_PLAN_S: a CW ID covers all before it, and plans the next one
        when bursts follow it; else the first burst no ID covers plans one."""
        if self.cw_id == "off":
            return
        start = t + self.ptt_delay / FS
        for b, n in zip(bursts, lens):
            if isinstance(b, cwid.CwBurst):
                self._cw_last, self._cw_at = start, None
            elif self._cw_at is None:
                fresh = self._cw_last is None or start - self._cw_last >= CW_GAP_S
                self._cw_at = (start if fresh else self._cw_last) + CW_PLAN_S
            start += n / FS

    def _cw_false_lock(self):
        """A suspect OFDM lock (Receiver.SUSPECT_SCORE: a header, or a header
        copy found from frame pilots) with a CW ID keyed through it (cwid.
        CwSense.hits_from) is dropped: a dash reads as a preamble (one
        carrier's tone for 8 repeats), and 1 in 64 headers pass their CRC.
        A clear header (a real burst; CwSense may read a narrow one near its
        floor as CW) is not."""
        p = getattr(self.receiver, "pending", None)  # (a test's stand-in receiver has none)
        if (p is not None and p.get("family") != "cpm"
                and p["score"] < Receiver.SUSPECT_SCORE and p["start"] <= self.cw.hits_from):
            log.info("RX %s header (score %.2f) under a CW ID: dropped", p["spec"].name, p["score"])
            self.receiver.drop()

    def _cw_hold(self, t: float):
        """A CW ID heard (cwid.CwSense) with no burst locked: what follows it
        on the same PTT is the peer's. Its session waits (Session.on_cw), and
        nothing else of mine goes before ID_GUARD_S past it."""
        if not self._cw_heard:
            log.info("CW ID heard: holding")
        self.session.on_cw(t)
        self._cw_until = t + ID_GUARD_S
        if t < self._peer_id_hold:  # the peer's last ID: past its word gaps, where CwSense drops out
            self._peer_id_hold = max(self._peer_id_hold, t + PEER_ID_TAIL_S)
        if self._id_pending is not None:
            self._id_pending[1] = max(self._id_pending[1], self._cw_until)

    # -- audio side --------------------------------------------------------------------

    def step(self, x: np.ndarray) -> tuple[np.ndarray, bool]:
        """One block heard (ignored while transmitting) -> the block to play
        (a burst's peak at 1.0), PTT. An unhandled exception drops the session
        and plays silence (as native Engine::process_safe)."""
        was = self.session.state
        end_n = self.n + len(x)
        try:
            return self._process(x)
        except AssertionError:
            raise
        except Exception as e:
            log.exception("session stage: %s: session dropped", e)
            self.n = end_n
            if was in (S.IDLE, S.LISTEN, S.CLOSED):
                self.session.station = None
            self.abort()
            if self._pend is not None:
                self._pend[1] = True
            if was == S.LISTEN:
                self.session.listen()
            elif was in (S.CONNECTING, S.CONNECTED, S.DISCONNECTING):
                self.session.state, self.session.close_reason = S.CLOSED, "ABORT"
                self._events.append("DISCONNECTED ABORT")
            return np.zeros(len(x)), False

    def _process(self, x: np.ndarray) -> tuple[np.ndarray, bool]:
        k = len(x)
        t = self.now + k / FS  # the block's end: when anything in it is known
        self._arrived = time.monotonic()  # the block's end, on the clock DD's budget runs on
        out = np.zeros(k)
        if self.rec:
            self.rec.audio(x if self.tx is None else np.zeros(k))
        idx = np.arange(self.n, self.n + k) % len(self._hist)
        self._hist[idx] = x if self.tx is None else 0.0
        self._fed = self.n + k
        if self.tx is None:
            self.noise.feed(x, self.now)
            cw = self.cw.feed(x)
            self._hear(x, t)
            self._hear_unknown()
            if self._probes:
                self._probe_check(t)
            if self._sounding is not None:
                self._sounding_check()
            self._hand_collect(x, k)
            self._cw_false_lock()
            hand_hold = max(self._hand_hold, self._call_hold)
            cw = cw and not (hand_hold and t < hand_hold + HAND_CW_TAIL_S)  # Hands, not an ID
            if cw:
                self._cw_hold(t)
            self._cw_heard = cw
            self._id_check(t)
            bursts = main = None
            # my own call (an answer, and a closed session's DISC_ACK, go)
            held = (t < self._hold or t < self._peer_id_hold) and self.session.state == S.CONNECTING
            # for anything outside a session; a waiting Hand holds them all, so none runs into its slot
            # (ponytail: up to HAND_ARM_EXPIRE_S of hold; from the slot minus the longest burst if that bites)
            hand_free = t >= hand_hold and self._hand_tx is None
            if t < self._call_hold:  # every station that heard the call holds to the same moment: p-persistent after it
                self._kiss_deferred = True
            free = (t >= self._hold and t >= self._cw_until and hand_free
                    and t >= self._peer_id_hold and self._id_pending is None)
            busy = self.receiver.busy or cw or self._sounding is not None
            if busy and self._id_pending is not None:
                # the peer's trailing ID runs past ID_GUARD_S: its CW after its ID frame
                # (cw_id "add"), which CwSense needs ~1 s to hear, so a gap opened there
                self._id_pending[1] = max(self._id_pending[1], t + ID_GUARD_S)
            if not busy and not held:  # a burst still arriving holds any reply (half duplex)
                # an ID owed for an earlier session ends that one's transmissions: nothing of a new session goes first
                owed = self._id_pending is not None and self._id_pending[0] is not self.session
                burst = None
                if not owed:
                    self._carrier_hold(t)
                    burst = self.session.poll(t)
                    self._missed_energy()
                    self._id_check(t)
                    free = free and self._id_pending is None  # poll closed the session: its ID goes first
                if burst is not None:
                    bursts, main = self._with_id(burst, t)
                elif self._aborted is not None and (ack := self._aborted[0].poll(t)) is not None:
                    # an aborted session's DISC_ACK, its ID after it
                    bursts, main = [ack, *self._ids(self._aborted[0], False)], ack
                    self._tx_kiss = True  # not the current session's: no reply timer
                elif self._id_pending is not None and ((t >= self._id_pending[1] and hand_free)
                                                       or (owed and self._id_first(t))):
                    bursts, self._id_pending = self._ids(self._id_pending[0], False), None
                    self._tx_kiss = True  # not the current session's: no reply timer
                elif self._extra and free:
                    main = self._extra.pop(0)
                    bursts = self._cw_ahead([main], t)
            call = self._call_waiting()
            if (bursts is None and (call is not None or self.kiss is not None) and free
                    and (self.session.state in (S.IDLE, S.LISTEN, S.CLOSED) or self.session.idle())):
                if call is not None:  # HAND CALL, ahead of the KISS queue
                    kb = [call] if self._clear(k, busy) else None
                    if kb:
                        log.info("TX hand call (%s)", call.form)
                        self._hand_event("HAND CALLED")
                else:
                    kb = self._kiss_burst(k, busy)  # KISS between ARQ sessions, or while one is idle
                bursts, main = (self._cw_ahead(kb, t), kb[-1]) if kb else (None, None)
                self._tx_kiss = bool(kb)
            else:
                self._kiss_busy = 0
            if bursts is None and self._cw_due(t, free and not busy and not held):
                bursts = [self._cw_burst(self.call)]
            if bursts is not None:
                self._start_tx(bursts, t, main or bursts[0])
            if self._hand_tx is not None and self.tx is None and self.n >= self._hand_tx[0]:
                # a scheduled Hand (docs/arq.md §9): its slot is due and the radio is
                # idle. The audio starts at the first block boundary past the slot:
                # <= 0.1 s late before the host's own PTT/output latencies, which
                # net control's +-0.6 s search and the reported dt cover.
                ht = self._hand_tx
                if self.n <= ht[0] + int(hand.LATE_S * FS):
                    self._hand_tx = None
                    log.info("TX hand %d", ht[2])
                    hb = hand.HandBurst()
                    self.tx = [hb, ht[1], 0]
                    self._tx_kiss = True  # nobody's session: no reply timer
                    # a Hand is covered by CW planning like any other transmission; _cw_plan's
                    # length convention is per-burst audio, the PTT delay prefix apart (_start_tx)
                    self._cw_plan([hb], [len(ht[1]) - self.ptt_delay], t)
                    self._hand_event(f"HAND SENT {ht[2]}")
                    if self.rec:
                        self.rec.event("hand_tx", t=self.now, channel=ht[2], seconds=len(ht[1]) / FS)
                else:
                    self._hand_tx = None
                    log.info("hand %d not sent: busy past the slot", ht[2])
                    self._hand_event(f"HAND DROPPED {ht[2]}")
        if self.tx is not None:
            burst, audio, pos = self.tx  # burst: the session's, when an ID rides with it
            n = min(k, len(audio) - pos)
            out[:n] = audio[pos:pos + n]
            self.tx[2] += n
            if self.tx[2] >= len(audio):
                self.tx = None
                self.receiver.reset()  # our own transmission was not heard
                self.cw.reset()
                self.noise.mark(self.now, self.now + n / FS + NoiseProfile.RECOVER_S)
                sent = (self.kiss.on_sent(burst) if self.kiss is not None else []) + self._test_acks  # a broadcast burst's frames are acked
                self._test_acks = []
                hl = self._hand_listen
                if hl is not None and not hl["open"] and (burst is hl.get("call") or any(
                        a is not None and ack_tag(a) == hl["ack"] for _, a in sent)):
                    # the burst carrying the listen's named frame, or its own Hand call, ended: its window opens
                    a = self.n + n + int(round(self.tx_latency_s * FS))  # its end on air (self.n advances at the step's end)
                    hl.update(open=True, buf=[], anchor=a,
                              lo=a + hl["d"] - hand.SEARCH_SAMPLES,
                              hi=a + hl["d"] + hand.SEARCH_SAMPLES + hand.LEN_SAMPLES + hand.slot_offset(max(hl["channels"])))
                    self._hand_hold = hl["hi"] / FS
                if burst is self._closing:
                    self._closing = None
                    self._peer_id_hold = self.now + n / FS + PEER_ID_HOLD_S
                if not self._tx_kiss:  # a Hand or broadcast burst is not the session's: no reply timer, no _tx_end
                    self._tx_end = self.now + n / FS  # the expected-reply/missed-burst accounting's
                    self.session.on_tx_end(burst, self.now + n / FS)
                    self.slot.late = self.session.reply_late()
                    self._expect_reply()
                    self._watch_nods()
                self._tx_kiss = False
        self.n += k
        return out, self.tx is not None

    def _expect_reply(self):
        """The receiver's expected slot for the peer's reply (docs/arq.md §3a):
        the CPM grids my session expects it in, where its replies have
        started (stream indices from the reset at my burst's end), its CFO."""
        from .modes import is_cpm

        w = self.slot.window(0.0)
        grids = list(dict.fromkeys(MODES[m].grid for m in self.session.expecting() if m in MODES and is_cpm(MODES[m])))
        if w is not None and grids and LK.PRIME:
            self.receiver.expect(grids, max(0, int(round(w[0] * FS))), int(round(w[1] * FS)), self.slot.cfo)

    def _watch_nods(self):
        """Where the peer may nod after my burst (docs/arq.md §3b): its reply
        in the expected slot, stream indices from my burst's end."""
        self._nod = None
        st, cfo, w = getattr(self.session, "station", None), self.slot.cfo, self.slot.nod_window(0.0)
        if st is None or cfo is None or w is None or self.session.state not in (S.CONNECTED, S.DISCONNECTING):
            return
        key = st.nod_family()
        if key is not None:
            self._nod = [(key, max(0, int(round(w[0] * FS))), int(round(w[1] * FS))), cfo, [], 0]

    def _nod_feed(self, x: np.ndarray, t: float):
        """Audio since my burst's end: once it holds the window, a nod there is the burst it stands for."""
        (key, lo, hi), cfo, chunks, n = self._nod
        chunks.append(x)
        self._nod[3] = n = n + len(x)
        if n < hi + N.span() + N.GRID.T:
            return
        self._nod = None
        st = getattr(self.session, "station", None)
        if st is None or self.session.state not in (S.CONNECTED, S.DISCONNECTING):
            return
        got = N.detect(np.concatenate(chunks), lo, hi, cfo, N.family(*key))
        if got is not None:
            log.info("RX nod %d: %s (score %.1f)", got[0], N.CODEBOOK[got[0]], got[2])
            self.session.on_rx(st.nod_rx(got[0]), t)

    def next_event(self) -> float | None:
        return self.session.next_event()

    def _dd_budget(self, end: float, t: float) -> float | None:
        """DD's seconds for a burst that ended at `end` (stream time; `t`: the
        block's end): DD_BUDGET_S, and in a session no further than my reply's
        latest start, my t_turn past `end` (what I advertise: the peer's
        reply timers allow it) less my PTT and TX latency and the time
        already spent since the block came in (receive, soft bits). It may be
        nothing. An infinite DD_BUDGET_S (paired studies) leaves DD
        unlimited."""
        cap = PHY.DD_BUDGET_S
        if cap is None or math.isinf(cap) or self.session.state in (S.IDLE, S.CLOSED):
            return cap
        left = (end - t) + self.session.t_turn - self.tx_latency_s - self.ptt_delay / FS
        return max(0.0, min(cap, left - (time.monotonic() - self._arrived)))

    def _hear(self, x: np.ndarray, t: float):
        if self._nod is not None:
            self._nod_feed(x, t)
        if front.ENABLED:  # (CAP_NOFRONT: the peer may drop its fronts)
            self.receiver.band_search = self.session.band_search()
            single = self.receiver.band_search and getattr(self.session.policy, "single", False)
            self.receiver.words_cfo = self.peer_cfo if single else None  # ... and its single-carrier ones
            self.receiver.words_band = single_band(self.session.cap)
        for kind, ev in self.receiver.feed(x):
            if "call" in (ev if kind == "header" else ev["header"]):
                self._hear_call(kind, ev, t)
                continue
            if kind == "header":
                self._burst_end = self._fed - ev["stream_end"] + ev["end"]
                self.session.on_header(ev["spec"].name, ev["n_cw"], t)
                # the burst's span: its lead-in (the header's start, stream_end
                # samples ago being now, t) to its end
                spec = MODES.get(ev["spec"].name)
                start, secs = _heard_span(ev, t, spec)
                self.noise.mark(start, start + (secs if spec else MAX_BURST_S))
                # the energy span from the burst behind an OFDM front (phy.peak_db's burst), to its end
                lead = front.ofdm_samples() / FS if "head" in ev and spec and not is_cpm(spec) else 0.0
                # (a movable band is not its mode's, whose energy these inputs are read in)
                self._span = (start + lead, start + secs, spec.name) if spec and ev.get("family") != "movable" else None
                self._pending_resolve()  # a superseded header's
                if self._pend is None and self.session.state == S.LISTEN and self._pending_match(ev):
                    self._pend = [start + secs + PENDING_SLACK_S, False]
                    self._events.append("PENDING")
                continue
            if kind == "partial":
                # decoding while the burst arrives (config.SPREAD_WINDOW): the
                # codeword groups complete so far, DD on this window's share of
                # the burst's budget; the "burst" event finishes the same ModemRx
                h = ev["header"]
                if self._inc_rx is None or self._inc_rx[0] != h["start"]:
                    self._inc_rx = (h["start"], PHY.burst_rx(ev["rx"], self.store, PHY.DD_BUDGET_S))
                n_f = h["n_cw"] * h["spec"].frames_per_cw
                self._inc_rx[1].advance(ev["rx"], PHY.DD_BUDGET_S * min(1.0, SPREAD_WINDOW / n_f))
                continue
            if self._pend is not None:
                self._pend[1] = True  # resolved once the session has read it (events)
            span, self._span = self._span, None
            r, h = neural.refine(ev["rx"], ev["audio"], self.channel_estimator), ev["header"]
            meas = PHY.measure(r) if r is not None else None
            # every burst heard is a Hand reference (docs/arq.md §9); one whose header was heard but
            # not its data (the bursts behind BUSY and BCAST * MISSED) is LOST, its snr from power alone
            end = span[1] if span else t
            cfo = (r if r is not None else h).get("cfo", 0.0)
            snr = meas["snr_est"] if meas else self._span_snr(*span) if span else None
            self._add_ref(end, cfo, snr, r is None)
            if meas:
                self._heard = [*self._heard[-999:], (h["spec"].name, snr)]  # take_heard (bounded: a bare Engine has no host)
            if span is not None and self.session.state in (S.CONNECTED, S.DISCONNECTING):
                # heard (decoded or not): the peer's, most likely
                self._energy(*span, t, floor_db=meas["snr_est"] if meas else None)
            if self.rec:
                early = self._inc_rx is not None and self._inc_rx[0] == h["start"]
                self.rec.rx(t, ev["audio"], h, r, meas, self.noise.snapshot(), early)
            if r is None:
                log.info("RX %s x%d: header heard (score %.2f), burst lost", h["spec"].name, h["n_cw"], h["score"])
                if self.kiss is not None and self.session.state in (S.IDLE, S.LISTEN, S.CLOSED):
                    # maybe an open port's: BCAST * MISSED
                    self.kiss.missed(h["spec"].name, h["n_cw"], self._span_snr(*span) if span else None)
                continue
            inc, self._inc_rx = self._inc_rx, None
            if inc is not None and inc[0] == h["start"]:
                rx = inc[1]
                rx.advance(r, self._dd_budget(end, t))  # the rest: the last groups, DD within the turn's budget
            else:
                rx = PHY.burst_rx(r, self.store, self._dd_budget(end, t))
            # in a session, its peer's bursts are the likely ones: the session
            # claims the burst before KISS tries its keys on it (two failed
            # decodes per ARQ burst: ~10% of a Pat exchange's CPU). Asked
            # with or without KISS: its decode comes first either way
            ours = self.session.claims(rx)
            cfo, station = r["turbo"].cfo if "turbo" in r else r["cfo"], self.session.station
            if ours:
                self.peer_cfo = cfo
            if not ours and self._aborted_disc(rx, t):
                continue
            if ours:
                self.session_snr = meas["snr_est"]
                # its start from my burst's end (the receiver was reset there): the expected slot learns
                if r.get("family") == "cpm":
                    self.slot.heard(h.get("head", h["start"]) / FS, r["cfo"])  # (head: a front's, data2g.front)
            if self.kiss is not None and not ours:
                frames = self.kiss.on_burst(r, rx)
                if frames is not None:  # a broadcast burst: not the session's
                    if frames:
                        self.kiss_rx_modes.append((len(self.kiss_rx), r["spec"].name))
                    self.kiss_rx += frames
                    continue
            if self._cq(rx, ev):
                continue
            if not ours and rx.converged(0) and self.session.foreign(rx):
                # a whole codeword under another key: its measurements and
                # its loss are not my peer's (the shifter stepped down on them)
                log.info("RX %s x%d: another station's", rx.submode, rx.n_cw)
                continue
            # the noise profile too (a model with its inputs reads it; recorded apart, with the rx event)
            self.session.policy.observe(dict(meas, noise=self.noise.snapshot()), r["spec"].name, t)
            if PROFILE == "fm" and r.get("family") != "movable":  # (that has no copy of its header: cut, it is lost)
                self.session.policy.heard_start("copy" not in h)
            self.session.on_rx(rx, t)
            st = self.session.station
            if st is not None and st.sounding_due:
                st.sounding_due = False
                self._sounding = self._burst_end + LEADOUT_SAMPLES
                self.noise.mark(end, end + PR.n_samples() / FS)
            if PROFILE == "fm" and st is not None and isinstance(self.session.policy, GearShifter):
                self._keep_path(st is not station, t)
            if self.session.station is not station:  # its CONNECT or CONNECT_ACK, under no session key: the next may have no front
                self.peer_cfo = cfo

    def _add_ref(self, end: float, cfo: float, snr: float | None, lost: bool) -> int:
        """A burst heard as a Hand reference, and its REF line; -> its id."""
        snr = float("nan") if snr is None else snr
        self._hand_ref_n += 1
        self.hand_refs[self._hand_ref_n] = (end, cfo, snr)
        if len(self.hand_refs) > HAND_REFS_KEPT:
            self.hand_refs.pop(min(self.hand_refs))
        self._hand_event(f"REF {self._hand_ref_n} {end:.2f} {cfo:.1f} {snr:.1f}" + (" LOST" if lost else ""))
        return self._hand_ref_n

    def _hear_call(self, kind: str, ev: dict, t: float):
        """A Hand call's header, then its burst: REF, then CALL id call tag d
        n client [WIDE], and nothing of mine outside a session (but a Hand) till the
        window it opens is over, HAND CANCEL or not. Its CRC failed, or no
        sender packs what it says: REF ... LOST."""
        if kind == "header":
            start = t - (ev["stream_end"] - ev["head"]) / FS
            self._call_span = (start, start + (ev["end"] - ev["head"]) / FS)
            self.noise.mark(*self._call_span)
            self._span = None
            self._pending_resolve()
            return
        if self._pend is not None:
            self._pend[1] = True
        h, got, (start, end) = ev["header"], ev["call"], self._call_span
        c = handcall.unpack(got["payload"]) if got is not None else None
        if c is not None:
            snr = got["snr_est"]
        else:
            g = handcall.GRID
            snr = self.noise.span_snr_db(self.noise.span_spectra(start, end), g.f0 - g.rate / 2,
                                         g.f0 + (g.m - 0.5) * g.rate)
        ref = self._add_ref(end, h["cfo"], snr, c is None)
        if self.rec:
            self.rec.event("hand_call", t=t, cfo=h["cfo"], score=h["score"], snr=snr,
                           payload=None if got is None else f"{got['payload']:016x}")
        if c is None:
            log.info("RX hand call: header heard (score %.2f), burst lost", h["score"])
            return
        log.info("RX hand call from %s: tag %d, %d%s channel(s) in %.1f s", c.call, c.tag, c.channels, " WIDE" * c.wide, c.delay_s)
        self._hand_event(f"CALL {ref} {c.call} {c.tag} {c.delay_s:.1f} {c.channels} {c.client}" + " WIDE" * c.wide)
        self._call_hold = max(self._call_hold, end + c.delay_s + hand.SEARCH_S + hand.LEN_S)

    def _aborted_disc(self, rx, t: float) -> bool:
        """`rx` is a DISC for the session ABORT dropped: its DISC_ACK is
        queued there (Session.answer_disc). Not once another session is
        under way, nor past its time."""
        if self._aborted is None:
            return False
        if t >= self._aborted[1]:
            self._aborted = None
            return False
        return self.session.state in (S.IDLE, S.LISTEN, S.CLOSED) and self._aborted[0].answer_disc(rx, t)

    def _energy(self, start: float, end: float, mode: str, t: float, min_db: float | None = None,
                floor_db: float | None = None):
        """The energy inputs (predictor.N_ENERGY): a peer burst's in-band SNR
        over start..end from power alone, against its peak (PHY.peak_db, at
        the cap it was most likely filtered for: _rx_cap), to the shifter.
        None under min_db. `floor_db`: the burst's pilot snr_est, measured: the
        reading is at least that less ENERGY_FLOOR_DB. Receiver AGC lifts the
        gaps' noise under a strong signal: on air (recordings/20261021-161109,
        20 dB snr_est) the gaps read 23 dB louder out of band than the bursts,
        the energy ~0 dB, and the shifter held w48-qpsk-r1/2. span_snr_db now
        scales its floor by the out-of-band fall under the burst (issue #257)."""
        snr = self._span_snr(start, end, mode)
        e = None if snr is None else snr + PHY.peak_db(mode, self._rx_cap())
        if e is not None and floor_db is not None:  # a reading floored, never one made up
            e = max(e, floor_db - ENERGY_FLOOR_DB)
        if e is not None and (min_db is None or e >= min_db):
            self.session.policy.observe_energy(e, t)

    def _span_snr(self, start: float, end: float, mode: str) -> float | None:
        """A burst's in-band SNR from power alone over start..end (dB,
        average power: snr_est's scale), or None without a noise floor."""
        from . import predictor as P

        lo, hi = P.band_span_hz(MODES[mode].band)
        return self.noise.span_snr_db(self.noise.span_spectra(start, end), lo, hi)

    def _rx_cap(self) -> int:
        """The bandwidth cap a heard burst's TX filter was most likely for: the
        session's (before a CONNECT is answered, my own), or between sessions
        the KISS link's."""
        if self.kiss is not None and self.session.state in (S.IDLE, S.LISTEN, S.CLOSED):
            return self.kiss.cap
        return self.session.cap

    def _carrier_hold(self, t: float):
        """A reply timeout due with no header heard: while the last
        CARRIER_TAIL_S read as something on air (CARRIER_Z, the energy alone),
        hold it, up to the end of the reply I asked for. A weak CPM data
        reply's header is missed, and policy.reply_hold covers only a
        control-only one."""
        s = self.session
        exp = s.policy.expected_reply()
        if s._deadline is None or t < s._deadline or self._tx_end is None or exp is None:
            return
        start = self._tx_end + EXPECT_REPLY_S
        until = start + exp[1] + s.peer_turn()  # the reply's end, as on_header waits for one heard
        if until <= t:
            return
        from . import predictor as P

        spectra = self.noise.span_spectra(max(start, t - CARRIER_TAIL_S), t)
        z = self.noise.span_z(spectra, *P.band_span_hz(MODES[exp[0]].band))
        if z is not None and z >= CARRIER_Z:
            if self._carrier_for != self._tx_end:
                self._carrier_for = self._tx_end
                log.info("no reply header, but energy on air: holding the timeout (up to %.1f s)", until - t)
            s._deadline = min(until, t + CARRIER_STEP_S)

    def _missed_energy(self):
        """A timeout (no reply heard): the energy where the reply should
        have been, the mode and size I asked for after my burst ended (the
        sim reports each sent burst's own span: scripts/phy_session.py)."""
        st, pol = self.session.station, self.session.policy
        n = st.stats.get("timeouts", 0) if st is not None else 0
        if n <= self._timeouts:
            self._timeouts = n
            return
        self._timeouts = n
        exp = pol.expected_reply()
        if self._tx_end is None or exp is None or is_movable(MODES[exp[0]]):
            return
        start = self._tx_end + EXPECT_REPLY_S
        self._energy(start, start + exp[1], exp[0], self.now, MISSED_MIN_DB)

    def _kiss_burst(self, k: int, busy: bool) -> list | None:
        """The queued KISS bursts if they may go now, back to back on one PTT
        (nothing is heard between them); just the next while a HAND LISTEN
        waits for its frame's burst to end (its window opens there). A burst that waited on BUSY
        is p-persistent after it: each slot (SLOTTIME) is taken with
        probability (P + 1) / 256, so stations that queued under the same
        burst don't all key up as it ends. One queued on a free channel (a
        reply) goes at once. BUSY (`busy`: a burst arriving or a CW ID) holds
        a burst, and so does a Data2G burst we hold no lock on
        (Receiver.data2g_on_air: one that began while we transmitted, or under
        another; holding only on a lock, two stations that each missed the
        other's start talked over each other), but not past busy_limit_s of it
        unbroken (a stuck BUSY). A stated hold (_stated_hold) holds it to its end:
        at most 120 s from a head that read. `k`: this block's samples."""
        link = self.kiss
        if not link.queue:
            self._kiss_busy, self._kiss_deferred = 0, False
            return None
        if not self._clear(k, busy):
            return None
        hl = self._hand_listen
        if hl is not None and not hl["open"]:
            b = link.next_burst()
            return [b] if b is not None else None
        return link.next_bursts()

    def _clear(self, k: int, busy: bool) -> bool:
        """_kiss_burst's channel access, for it and a Hand call: whether a burst that waits may go now."""
        link = self.kiss if self.kiss is not None else KissLink  # (no KISS: its defaults)
        if self._stated_hold:
            self._kiss_busy, self._kiss_deferred = 0, True
            return False
        if busy or self.receiver.data2g_on_air:
            self._kiss_busy += k
            self._kiss_deferred = True
            if self._kiss_busy < link.busy_limit_s * FS:
                return False
            log.warning("KISS: BUSY for %.0f s, sending anyway", self._kiss_busy / FS)
        else:
            self._kiss_busy = 0
            if self._kiss_deferred:
                if self.n < self._kiss_slot:
                    return False
                if self.rng.random() >= (link.persist + 1) / 256:
                    self._kiss_slot = self.n + int(link.slot_s * FS)
                    return False
        self._kiss_busy, self._kiss_deferred = 0, False
        return True

    def _cq(self, rx, ev: dict | None = None) -> bool:
        """A CQ frame (notified: CQFRAME call cap), an ID frame (ID call key)
        or, on FM, a ping (_ping)? Then nothing else to do."""
        first = rx.decode(0, B.ctl_mask(0, 0, 0), 0, None)
        if first is None:
            return False
        core = F.Core.unpack(first)
        if core.ftype != F.SESSION or core.n_ctl > rx.n_cw:
            return False
        payloads = [first] + [rx.decode(i, B.ctl_mask(0, i, 0), 0, None) for i in range(1, core.n_ctl)]
        if None in payloads:
            return False
        # a malformed one (docs/arq.md §4) is dropped as if it had not decoded
        try:
            ext = F.Control.unpack(payloads).ext
            if PROFILE == "fm" and F.T_PING in ext:
                self._ping(ext[F.T_PING], ev)
                return True
            if F.T_ID in ext:
                call, key = F.unpack_id(ext[F.T_ID])
                log.info("RX ID %s (session %04x)", call, key)
                if self._id_for is not None and self._id_due is None and key == self._id_for.station.key:
                    self._peer_id_hold = self.now + PEER_ID_TAIL_S  # the closed session's last (sooner, or later)
                self._events.append(f"ID {call} {key}")
                return True
            if F.T_CQ not in ext:
                return False
            call, cap = F.unpack_cq(ext[F.T_CQ])
            self._events.append(f"CQFRAME {call} {cap}")
            return True
        except ValueError as e:
            log.warning("RX malformed CQ/ID frame (%s): dropped", e)
            return False

    def _start_tx(self, bursts: list, t: float, main: B.TxBurst):
        """Bursts back to back on one PTT (an ID frame with a session's
        burst). `main`: the one the session is told has gone, when all have."""
        # envelope peak at full scale (PHY.full_scale: HF, the mode's level): the modem's audio peaks at 2-3,
        # and a sound card clips at 1 (the audio loopback found 64-QAM bursts
        # wrecked). The envelope, not the samples: w48's crests fall up to
        # 1.8 dB between 8 kHz samples, which went out over full scale (clipped
        # at 48 kHz) and above the PEP that the sim and PHY.peak_db assume.
        # A CW ID and a Hand call are built at that peak.
        if getattr(self.session.policy, "key_earlier", False):
            self.session.policy.key_earlier = False
            if self.ptt_delay < TX_DELAY_MAX_S * FS:
                self.ptt_delay = min(self.ptt_delay + int(TX_DELAY_STEP_S * FS), int(TX_DELAY_MAX_S * FS))
                log.info("the peer hears my bursts with their start cut: PTT delay now %.0f ms", 1000 * self.ptt_delay / FS)
        xs = [cwid.audio(b.text, b.wpm) if isinstance(b, cwid.CwBurst)
              else handcall.tx_audio(b.payload, b.form, b.cap) if isinstance(b, handcall.CallBurst)
              else PHY.tx_audio(b) for b in bursts]
        audio = np.concatenate([np.zeros(self.ptt_delay)] + [
            PHY.tone_scale(x) if isinstance(b, (cwid.CwBurst, handcall.CallBurst)) else PHY.full_scale(x, b)
            for b, x in zip(bursts, xs)])
        self._cw_plan(bursts, [len(x) for x in xs], t)
        self.tx = [main, audio, 0]
        if self.rec:
            # one event per burst, at its own start: the first's seconds include
            # the PTT delay, as a lone burst's always did (scripts/replay.py)
            for i, (b, x) in enumerate(zip(bursts, xs)):
                seconds = (len(x) + (self.ptt_delay if i == 0 else 0)) / FS
                place = getattr(b, "place", None)
                self.rec.event("tx", t=t, **({"place": str(place)} if place else {}), submode=b.submode, burst_seq=b.burst_seq,
                               slots=[dict(mask=list(s.mask_id), rv=s.rv, payload=s.payload) for s in b.slots],
                               seconds=seconds)
                t += seconds

