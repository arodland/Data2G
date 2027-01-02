"""The gear shifter (docs/arq.md §8): one per station.

As a receiver, from its measurements of the peer's last burst it predicts
P(a codeword decodes) for every submode inside the session's bandwidth cap
(data2g.arq.predictor), and recommends the mode and burst length that
maximize the expected goodput of the peer's next burst: delivered payload
over the whole turn's time. As a sender it follows the peer's
recommendation, except when escalating (its own timeouts, or the peer's
repeats and polls saying its replies are lost): then the robust mode.

The recommendation rides the core control word: 6 bits of submode (sync
band, index), 2 bits of burst length (an airtime class, SIZE_S).

GearShifter is also the link.Policy the engine runs, its plumbing methods
forwarding to modes and codes; native splits the two (GearShifter, which
reads a StationView, and GearPolicy). The env-driven study toggles are
grouped below the tuned constants; native has their defaults.
"""

import json
import math
import os
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .. import codes, config, modem, movable
from .. import cpm
from ..config import DEFAULT_SPREAD_HZ, PROFILE, data_path
# the bandwidth and recommendation-code helpers are modes'; named here too,
# where the shifter and its callers (and tests/native_subs/gear.py) find them
from .modes import (CAP_HZ, MODES, burst_seconds, ctl_payload_bytes, decode, encode, is_cpm, is_movable, max_ctl, min_cw,  # noqa: F401 (CAP_HZ, width_hz: re-exported as policy.CAP_HZ / policy.width_hz)
                    width_hz)
from . import frames as F
from . import modes as MD
from . import link as L
from . import predictor as P
from .session import LINK_LOST_S
from . import place as PL

plain = PL.plain  # (kisslink, host: where FM's codes go in a burst that no receiver asked for)

SIZE_S = (1.0, 3.0, 6.0, 12.05)  # size-hint airtime classes (s): 0 shortest (+0.05 s for scattered-pilot 12.016 s)
TURN_S = 1.3  # a turnaround's dead time (decode + PTT + audio), for goodput
TIMEOUT_S = 1.0 + 1.0 + 1.5  # t_turn + reply start margin + a poll: what a lost turn costs before recovery
# the predictor's training range for the previous burst's age (scripts/predictor_data.py).
# Older history is used as this old, not dropped: with no history the model
# gave w48-64l-r1/2 0.34-0.55 of usable bursts at MPG -6 (0.07 with it),
# and escalation's long gaps sent 12 s 64-ary bursts that all failed
PREV_MAX_S = 30.0
BIAS_STEP = 1.0  # online correction: logit step per unit of surprise (its bound: BIAS_MAX, below)
DUP_BELOW = 0.9  # predicted P(burst usable) under which control is duplicated
# Rate margin (issue #668): weight expected data goodput by pn ** rate_margin on
# 16QAM+ / single-carrier modes (bits_per_cu >= RATE_MARGIN_BITS), leaving QPSK
# and CPM floor modes untouched. 0: off, 1: normal (default), 2: more.
# Paired 12-seed x 300 s study (PEP 5): cuts RX decode CPU 42-94% at fading and
# threshold cells for ~0-7% bps on OFDM and ~0% on single-carrier.
RATE_MARGIN_DEFAULT = 1
RATE_MARGIN_MIN, RATE_MARGIN_MAX = 0, 2
RATE_MARGIN_BITS = 4
CPM_SIZE_SCALE = 4.0  # SIZE_S for a CPM burst: 4-48 s (fsk8r50: 1-6 data codewords)
# ... but at most this long: a missed header loses the whole burst and no soft
# bits (MPP -8: two 30 s fsk32r62 bursts missed outright; a 48 s one then
# helped run out the 90 s link-lost clock)
CPM_MAX_S = 24.0
# a lost data burst spends the session's link-lost clock (LINK_LOST_S);
# recovering takes polls of about T_RECOVER_S each, and a session that runs
# out costs LOST_LINK_COST_S of expected turn time (reconnect, redo)
T_RECOVER_S = TIMEOUT_S + 2 * 5.0  # a timeout, a robust poll and its reply
LOST_LINK_COST_S = 300.0
REPLY_HOLD_MARGIN_S = 0.5  # the reply's start past my burst's end (0.4-0.6 s measured) and decode lag
# A nod (docs/arq.md §3b) brings no measurements, so once the reply I ask for
# is one the peer nods in, nothing measured comes back to revisit it (issue
# #460: a CPM data burst measured before a 24 s burst of mine chose
# fsk32r62 nods for the rest of the session; an OFDM ack measured there kept
# ack-4f, 1.5 s a turn less). After NOD_PROBE_AFTER nods since the last
# measured burst, the reply I ask for is the cheapest non-CPM one; a nod
# heard after that (the probe brought no measurement) doubles the count.
NOD_PROBE_AFTER = 3
# The data ladder: after LADDER_AFTER bursts in a row lost in the data mode I
# recommended, data may only go in modes LADDER_STEP_DB more robust than it on
# every channel (MODE_THRESHOLDS); each further loss steps down from the mode
# that failed, each usable data burst climbs a step. Climbed off it, the next
# data burst lost re-enters at once (on air, AG7EW 2026-10-06: the climbs out
# went straight to modes that failed). On air
# (recordings/20261002-232711) every fsk16r25 poll decoded and 0 of 12 data
# bursts did, predicted 0.74-0.93: the model had never seen CPM polls measured
# on a bad channel, and the per-mode bias hopped to unpenalised neighbours.
# ponytail: thresholds from one ladder study, not learned; the retrain on this
# branch's sessions should make the ladder rare
# The CPM floor (a stopgap): when the median snr_est of the peer's last
# CPM_FLOOR_HIST bursts (snr), or the energy inputs' mean (energy), is under
# X dB, data goes in CPM modes only. On air (KC2G-AG7EW, 2026-10-06, snr_est
# -2..-9 on fading) every OFDM data mode the model rated 0.5-0.8 decoded 0 of
# 24 while the CPM polls got through 75%+. On by default at snr:-4: on n10pe
# gated with n10qf (runs/cpm_floor_pe.sh, 13 cells x 12 seeds) MPP -10/-8/-6
# +12.5/+7.2/+3.7%, no cell worse beyond its SE (MPG 0 -2.8% on 2 seeds, MPD
# -8 -2.0%); snr:-3 cost MPG -4 7.5%. (kind, X, S): "snr" also wants the
# median spread_est of those bursts at least S Hz (fast fading: on slow
# fading a fade holds the median down, and OFDM recovers). S = 1 since
# 2026-10-22, with the CNP shifter (runs/cpm_floor_cap.sh, 22 cells x 2 caps,
# confirmed on seeds 12-23): AWGN -10/-8 +82/+76% at 500 Hz, -8 +69% at
# 2400; MPG -8..-4 +20-35% and MPP -6 +29% at 500 Hz; MPD unchanged; MPP -10
# at 500 Hz -9% on both seed sets (2 of 25 bps). Off cost MPP -10 36% and MPD
# -10/-8 20% at 500 Hz; snr:-6/-8 no better than off.
# Off by default since 2026-12-14: the OFDM floor caught up, and a CPM burst
# counts as FLOOR_CPM_SPREAD_HZ, so the floor latched CPM on flat channels
# (the speed sweep's BW500 AWGN -5: fsk8r50-r1/2 403 B/min, 893 off). Off
# against snr:-4:1, installed r2s_lcb05, Python shifter, 12 x 600 s, PEP 5
# (runs/r3/floor*.sh): at 500 Hz, seeds 19000+ / 20000+, AWGN -11 +48/+54%,
# -9 +147/+129%, MPG -8..-4 +2..+12%; behind at MPD -8 -3.7/-5.3% and MPP
# -10 -0.8/-4.6%; at 2400 every cell within 1.5%. Speed sweep's BW500 MPP -5
# 362 -> 327 B/min. snr:-6:1 kept AWGN -9 but not -11; CPM bursts at their
# measured spread (floor on) +5.4% mean, MPP -8 -7.3%.
CPM_FLOOR_DEFAULT = None
CPM_FLOOR_HIST = 3
# What a CPM burst counts as in the floor's spread condition (floor_spreads).
# CPM's spread_est read 3.0 on every channel until 2026-11-18 (cpm.spread),
# so on CPM the condition always held, AWGN and MPG included: the floor's
# measured gains (AWGN -10/-8 +76-82% above) depend on that. Kept as it was;
# the model's inputs get the measured value.
FLOOR_CPM_SPREAD_HZ = 3.0
LADDER_AFTER = 2
LADDER_STEP_DB = 3.0
LINK_HIST = 8  # the link history's window: peer bursts I expected (predictor.N_LINK)
ENERGY_HIST = 4  # the energy inputs' window: the peer's last bursts (predictor.N_ENERGY)
# per mode, its 10% codeword failure SNR on awgn, mpg, mpp, mpd (codes_data/mode_thresholds.json)
_THRESHOLDS = json.load(open(data_path("mode_thresholds.json")))  # FM: its own, provisional (scripts/fm_threshold_table.py)
MODE_THRESHOLDS = {m: tuple(v) for m, v in _THRESHOLDS["modes"].items() if m in MODES}  # a mode not offered: no row
MODE_CHANNELS = tuple(_THRESHOLDS["channels"])  # native: tables::MODE_CHANNELS
# robust per cap. n10-ack-4f everywhere was tried (usable at -4 dB: MPP 95%
# vs ack-4f's 79%): the loss study got worse in every cell (MPP 0 dB 248 ->
# 187 bps), likely because polls are what the receiver measures, and a 500 Hz
# poll says little about the wide modes it recommends (2026-09-25)
FALLBACK = {0: "n10-ack-4f", 1: "ack-4f", 2: "ack-4f"}
CONNECT = {0: "n10-qpsk-r1/3", 1: "qpsk-r1/5", 2: "qpsk-r1/5"}  # >= 28 B payload, one control codeword
# escalation 2's mode: better than ack-4f on awgn and mpg, worse on mpp
# and mpd, so it alternates with the reply mode (1, 3)
# FM has no n4 and no CPM (plan Q2): its 500 Hz rungs stand in
ALT_POLL = "n10-ack-4f" if PROFILE == "fm" else "n4-ack-8f"
ROBUST_ESCALATION = 4  # from here on ROBUST_CONNECT (link caps escalation at 4)
ROBUST_CONNECT = "n10-qpsk-r1/5" if PROFILE == "fm" else "fsk16r25-r1/2"  # session-frame retries: 500 Hz, within every cap; CONNECT goes compact (20 B)
# In a session, the robust mode on fast fading (robust_mode()): the peer's last
# measured spread_est at least ROBUST_FAST_SPREAD_HZ. On 30 Hz / 7 ms fading
# fsk16r25 decodes nothing even at a genie lock (25 Hz tones), and its lock
# gets worse with SNR (#244), so polls in it stalled sessions longer the
# stronger the signal; fsk8r50-r1/3 (400 Hz, within every cap too) locked and
# decoded 100% there from -5 to +20 dB. Before a session nothing is measured:
# connect retries go in ROBUST_CONNECT first (ROBUST_CONNECT_TRIES of them,
# their soft bits adding), then in ROBUST_FAST (connect_mode).
# FM has no CPM modes: its robust mode stays ROBUST_CONNECT whatever the spread.
ROBUST_FAST = ROBUST_CONNECT if PROFILE == "fm" else "fsk8r50-r1/3"
ROBUST_FAST_SPREAD_HZ = 6.0
# A session whose connect was made by a retry in the robust mode starts at the
# robust floor (session._robust_start) only if the caller's reading of the
# CONNECT_ACK says the path is the reason (weak_path()): snr_est under
# ROBUST_START_SNR_DB or spread_est at least ROBUST_START_SPREAD_HZ. A first
# CONNECT can also be lost to QRM or a callee that was scanning, on a path the
# OFDM modes work on: started robust there, a session took 7-16 s longer (first
# CONNECT blanked, AWGN -4 to +20 dB and 2 ms / 1 Hz -2 and +2 dB, 16 seeds:
# +7.0 to +16.0 s; gated 0.0 to +1.8 s). On weak and fast paths the gate reads
# weak and the gain is kept (2 ms / 1 Hz -10 dB -42 s, 7 ms / 30 Hz 0 dB -17 s,
# both arms). Around -6 to -8 dB it starts robust where the OFDM ACK modes
# would have worked (AWGN -8 dB: +5.7 s).
ROBUST_START_SNR_DB = -6.0
ROBUST_START_SPREAD_HZ = 6.0
# The first data such a session's caller asks for (robust_started(), until a
# data burst of the peer's is usable): only in modes whose steady-channel
# threshold (MODE_THRESHOLDS' first column) is at most the measured snr_est
# plus this, and with the burst's control twice. Its one reading is the
# CONNECT_ACK's, and from it the model asked for fsk32r62-r1/2 (threshold
# -8 dB) at -13.8 dB. Started at the bottom of the floor that first request
# went unheard in the OFDM fallback; started robust it is heard, the burst it
# asks for is lost and so are half the fsk16r25 controls that would recover
# it. Live sessions (scripts/stream_session, 64 bytes each way, 180 s),
# completed and mean s (unfinished as 179.5), no robust start -> robust start
# -> with this: AWGN -15 dB (16 seeds) 14, 138.9 -> 5, 170.4 -> 13, 120.6;
# -14 dB (8) all, 118.6 -> 114.8 -> 88.4; -12 dB (8) all, 91.0 -> 87.3 ->
# 64.1. The bound without the second control: -15 dB 12, 140.1. The 2 ms and
# 7 ms / 1 Hz -8 dB cells and two carrier cells ran the same events; 7 ms /
# 10 Hz +1.5 s, 30 Hz -5 s by mean. Not tuned: 2 dB is the one value tried.
ROBUST_START_DATA_MARGIN_DB = 2.0
# Connect retries: three in ROBUST_CONNECT (fsk16r25-r1/2), then two in ROBUST_WIDE (fsk8w50-r1/2)
# ("RRRWW", scripts/wide_fsk_study.py). fsk8w50-r1/2 decodes where fsk16r25's 25 Hz bins stop
# (hilat-d -16 dB: 0.82 vs 0.20; 60 Hz / 7 ms -12 dB: 0.97 vs 0.00) while keeping 3 fsk16r25 retries
# for in-grid carrier resistance (awgn -16 carrier: 0.68). On FM all retries stay ROBUST_CONNECT.
ROBUST_WIDE = ROBUST_CONNECT if PROFILE == "fm" else "fsk8w50-r1/2"
ROBUST_CONNECT_TRIES = 3
ROBUST_CONNECTS = (ROBUST_CONNECT, ROBUST_CONNECT, ROBUST_CONNECT, ROBUST_WIDE, ROBUST_WIDE)
# ROBUST_CONNECT and ROBUST_FAST stay among ROBUST_MODES for in-session robust polls; ROBUST_WIDE for retries.
ROBUST_MODES = tuple(dict.fromkeys((ROBUST_CONNECT, ROBUST_FAST, ROBUST_WIDE)))  # one on FM
# Quantization step (dB) for predictor.harq_boost_db in recommend(): exact in
# binary float and <= 32 levels across 0..HARQ_MAX_BOOST_DB, bounding extra
# outcome-model evaluations inside turnaround on a full 63-codeword window.
HARQ_BOOST_STEP_DB = 0.25

# A single-carrier burst's readings are kept as this mode's, sent at the same peak, would be: one scale for the shifter's
# rules. The outcome model is told the band they came from (measured_band)
SINGLE_AS = "w48-16qam-r1/2"

# --- study toggles (Python only; native has the defaults) --------------------
# Set any and tests/native_subs/gear.py's GEAR_STUDY_ENV keeps the shifter in Python.

# The online correction bounded at 6, not 3: without LOGIT_OFFSETS v10 sent
# w48-qpsk-r1/3 in 78% of MPP 0 dB data bursts, 13% of its codewords
# decoding, for a whole session; at a predicted 0.99 a -3 bound still leaves
# 0.83. (That it learns from data codewords alone is outcome()'s `usable`.)
# On since v12; DATA2G_BIAS_FIX=0 is the old bound.
BIAS_FIX = os.environ.get("DATA2G_BIAS_FIX", "1") == "1"
# A burst too short or weak for a Doppler estimate reports
# config.DEFAULT_SPREAD_HZ (HF 2.0, what MPD measures), so on AWGN 20-50% of
# w-band readings looked like fast fading and every outcome model blended the
# two (P(usable) low on AWGN, high on fading). Such a reading takes the peer's
# last measured spread instead (none yet: as is); the installed model is
# trained on it. DATA2G_SPREAD_CARRY=0 (studies): off.
SPREAD_CARRY = os.environ.get("DATA2G_SPREAD_CARRY", "1") == "1"
# DATA2G_COND_OFFSETS="spread_min:snr_max:mode:logit;..." (studies): P(usable)
# logit offsets that apply only while the peer's median spread_est is at least
# spread_min and snr_est under snr_max (a model's error confined to a regime,
# e.g. QPSK overrated at the CPM floor's edge on fast fading).
COND_OFFSETS = [(float(a), float(b), m, float(o)) for a, b, m, o in
                (e.split(":") for e in os.environ.get("DATA2G_COND_OFFSETS", "").split(";") if e)]
# OFDM data (LDPC) modes' P(usable) logit shifted by FAST_OFDM_LOGIT while the
# peer's median spread_est is at least FAST_OFDM_SPREAD_HZ (#368): past it no
# OFDM codeword decodes (the #427 sessions, true 25+ Hz: 0 of 765), but the
# fast region's model rated w48-qpsk-r1/3 0.19 there, from too few rows at
# such readings, and lost hilat-d +20 -23%; with the rule -2..-6%
# (runs/r427/paired_route6_*). Keyed on the median, not the burst's own
# reading, which has a low tail at 20-30 Hz (baked into the model's targets on
# the burst's own reading it lost -14..-19%: #432). DATA2G_FAST_OFDM_LOGIT
# (studies): another logit, 0 for none.
FAST_OFDM_SPREAD_HZ = 20.0
FAST_OFDM_LOGIT = float(os.environ.get("DATA2G_FAST_OFDM_LOGIT", "-4.0"))
FAST_OFDM_MODES = frozenset(n for n, s in MODES.items() if not is_cpm(s) and s.code == "ldpc")
UNMEASURED_SPREAD_HZ = DEFAULT_SPREAD_HZ  # what the equalizer reports unmeasured (config, per profile)
BIAS_MAX = 6.0 if BIAS_FIX else 3.0
# The noise rule (recommend(): candidates whose band is noisier in the
# receiver's profile than the measured one predicted at a lower SNR), its
# tail weight: on by default (runs/noise_rule_study.sh: carriers +54..+209%,
# edge +8..+37%, clean and wandering-floor cells unchanged).
# DATA2G_NOISE_RULE: a weight, or '' / 'off' for none.
_NR = os.environ.get("DATA2G_NOISE_RULE")
NOISE_RULE = 1.0 if _NR is None else (None if _NR in ("", "off") else float(_NR))
# Credit staying in the peer's slice mode with the RV1+ combining gain of
# undecoded HARQ codewords (issue #360); DATA2G_HARQ_CREDIT=0 turns it off for A/B runs.
HARQ_CREDIT = os.environ.get("DATA2G_HARQ_CREDIT", "1") != "0"


def _env_cpm_floor():
    """DATA2G_CPM_FLOOR: unset, CPM_FLOOR_DEFAULT (off); "snr:X[:S]" or
    "energy:X[:S]" (S default 0); '' turns the floor off (None)."""
    v = os.environ.get("DATA2G_CPM_FLOOR")
    if v is None:
        return CPM_FLOOR_DEFAULT
    if not v:
        return None
    f = v.split(":")
    return f[0], float(f[1]), float(f[2]) if len(f) > 2 else 0.0


CPM_FLOOR = _env_cpm_floor()
# DATA2G_DROP_MODES: comma-separated modes nobody picks (a pruned ladder):
# not a candidate, not taken from a peer, not trained on
# (scripts/train_outcome.py). They still decode when received.
DROP = frozenset(filter(None, os.environ.get("DATA2G_DROP_MODES", "").split(",")))
assert DROP <= set(MODES), f"DATA2G_DROP_MODES: unknown {sorted(DROP - set(MODES))}"


# FM: data on the band, tilt and level the receiver asks for (arq.place, issue #677)
MOVE = PROFILE == "fm"
SOUND_BYTES = 6000  # queued: 2 s of sounding for at least 6 s on the baseline band
SOUND_AFTER = 2  # data bursts of the peer's with no sounding heard, after which I ask for one
CUTS = 2  # bursts in a row with their start cut: one may be a fade
MOVED_LOST = 2  # data bursts lost in a row after which the next one is asked for in an ordinary mode


def allowed(cap: int) -> list:
    """The modes the shifter may pick within cap `cap` (modes.allowed less DROP)."""
    return [s for s in MD.allowed(cap) if s.name not in DROP]


def pep_db(submode: str, cap: int = 0) -> float:
    """A burst's SNR at its peak over what measure() reads as its snr_est (dB). OFDM's reads from the pilots, which the
    clipper takes nothing from: over the unclipped power, so the peak is the clipper's (1.9 dB nearer than phy.peak_db
    has it on w48-qpsk-r1/2, 0.2 on w48-64l-r3/4). The others' is over the average power."""
    from .phy import peak_db

    s = MODES[submode]
    if is_cpm(s) or MD.is_single(s):
        return peak_db(submode, cap)
    return s.headroom + (config.tx_regrowth_db(submode, cap) or 0.0)


CTL_BYTES = 12  # a data burst's typical control: core 4, new 3, rv 3, a flag or two


def ctl_slots(spec) -> int:
    """Codewords a data burst's control takes in `spec`: one mostly, but 3 in
    a 4-byte reply mode (the shifter, counting one, recommended ack-4f for
    data at MPP -4 dB: 20+ turns of control-only bursts, no data)."""
    return min(max_ctl(spec), -(-CTL_BYTES // ctl_payload_bytes(spec)))


def slots_for(spec, seconds: float, data: bool = True, dup: bool = False, front: bool = True, place=None) -> int:
    """Slots (control included) a burst of `spec` gets within `seconds`:
    at least min_cw, and with `data` room for one data codeword after the
    control, duplicated (`dup`) or not; a CPM burst's duplicated control is on
    top; at most what its header can announce. `place`: where a moved one goes. CPM size classes are CPM_SIZE_SCALE times
    longer (a CPM data codeword is 3-10 s). `front`: as burst_seconds'."""
    if is_cpm(spec):
        seconds = min(seconds * CPM_SIZE_SCALE, CPM_MAX_S)
    n, lim = 1, MD.max_slots(spec)
    while n < lim and (PL.seconds(place, spec.name, n + 1) if is_movable(spec) else burst_seconds(spec, n + 1, front=front)) <= seconds:
        n += 1
    # both copies of a duplicated control, or they fill a short burst: 1 s of sc24-8-r1/2 is
    # two slots, and it went without its data until the peer asked for something else
    copies = 2 if dup and data and not is_cpm(spec) else 1
    n = max(n, min_cw(spec, data), copies * ctl_slots(spec) + data)
    if is_cpm(spec):
        n = min(n + (dup and data), 1 + dup + cpm.MAX_DATA)
    return n


def _rx_harq(rx) -> tuple:
    """Per missing seq above rx.cum (ascending, as TxSide.missing() resends them),
    its stored ((rv, mi4), ...) HARQ receptions, or () for an unheard gap."""
    if rx is None or not getattr(rx, "harq", None):
        return ()
    top = max(max(rx.buf, default=-1), max(rx.harq)) + 1
    return tuple(tuple(rx.harq.get(s, ())) for s in range(rx.cum, min(top, rx.cum + F.WINDOW)) if s not in rx.buf)


class StationView(NamedTuple):
    """What the shifter reads of its link.Station (native: arq::StationView).
    KISS, with no station, passes one of its own."""
    cap: int = 2
    pending: bool = True  # tx.pending()
    peer_recommend: int | None = None
    peer_reply_recommend: int | None = None
    peer_size_hint: int = 1
    peer_wants_dup: bool = False
    chat: bool = False  # station.chat or station.peer_chat
    peer_queued: int = 0
    held: int = 0  # codewords held beyond the cumulative ACK: len(rx.buf)
    misses: int = 0
    esc_floor: int = 0
    timeouts: int = 0  # stats["timeouts"] (link_features: Python only)
    last_rx_data: bool = True  # the peer's last burst carried data (expected_reply)
    tx_end: float | None = None  # when my burst being built should end (link.Station._tx_end; None: gap_s)
    rx_mode: str | None = None  # submode of buffered / HARQ codewords (rx.submode)
    harq: tuple = ()  # per missing seq above rx.cum, its stored ((rv, mi4), ...) receptions


def view(station) -> StationView:
    """A link.Station as the shifter reads it (a StationView as it is). An
    attribute it lacks takes the field's default, as in the binding's
    station(): tests hand the shifter stubs with only what one method reads."""
    if isinstance(station, StationView):
        return station
    try:  # a whole station (once per burst built: keep it cheap)
        return StationView(station.cap, station.tx.pending(), station.peer_recommend, station.peer_reply_recommend,
                           station.peer_size_hint, station.peer_wants_dup, bool(station.chat or station.peer_chat),
                           station.peer_queued, len(station.rx.buf), station.misses, station.esc_floor,
                           station.stats.get("timeouts", 0), station.last_rx_data, station.tx_end,
                           station.rx.submode, _rx_harq(station.rx))
    except AttributeError:
        pass

    def g(name, default):
        return getattr(station, name, default)

    tx, rx = g("tx", None), g("rx", None)
    return StationView(cap=g("cap", 2), pending=tx.pending() if tx is not None else True,
                       peer_recommend=g("peer_recommend", None), peer_reply_recommend=g("peer_reply_recommend", None),
                       peer_size_hint=g("peer_size_hint", 1), peer_wants_dup=g("peer_wants_dup", False),
                       chat=bool(g("chat", False) or g("peer_chat", False)), peer_queued=g("peer_queued", 0),
                       held=len(rx.buf) if rx is not None else 0, misses=g("misses", 0), esc_floor=g("esc_floor", 0),
                       timeouts=g("stats", {}).get("timeouts", 0), last_rx_data=g("last_rx_data", True),
                       tx_end=g("tx_end", None), rx_mode=getattr(rx, "submode", None) if rx is not None else None,
                       harq=_rx_harq(rx))


@dataclass
class GearShifter(L.Policy):
    # my link's OFDM bursts carry the universal front (data2g.front): False once my peer advertised CAP_NOFRONT
    # (the session sets it)
    front: bool = True
    # the peer's OFDM bursts to me carry it: False once I advertised CAP_NOFRONT (the session sets it; recommend()
    # sizes and predicts the peer's bursts by it, my reply by `front`: they differ when only one side drops)
    rx_front: bool = True
    gap_s: float = 2.5  # the gap input without a clock (StationView.tx_end None: KISS, tests)
    use_cpm: bool = True  # recommend CPM modes (only once the outcome model has learned them)
    # this station can only transmit constant-envelope (CPM/FSK) modes (issue #211, HF only)
    tx_const_env: bool = False
    # the connected peer advertised REQ_TX_CONST_ENV: recommend only CPM/FSK modes to it (HF only)
    peer_const_env: bool = False
    # data modes need P(usable) x P(codeword) at least this: the KISS TNC
    # sets it (no resends there; a lost codeword is a lost AX.25 frame and a
    # retry), the ARQ doesn't (IR resends recover codewords)
    min_success: float = 0.0  # expected time from the end of the peer's burst to its next
    # rate margin (issue #668): 0 off, 1 normal (default), 2 more; weights 16QAM+/SC data goodput by pn ** rate_margin
    rate_margin: int = RATE_MARGIN_DEFAULT
    measured: dict | None = None  # the peer's last burst, as measured
    measured_band: str = "w"
    measured_at: float = 0.0
    nod_run: int = 0  # nods heard since the last measured burst
    probe_next: int = NOD_PROBE_AFTER  # nod_run at which my reply asks for a measured (non-CPM) one
    heard: str | None = None  # the submode of the peer's last burst
    data_lost: int = 0  # bursts lost in a row in the data mode I recommended (LADDER_AFTER)
    ceiling: tuple | None = None  # the data ladder: per channel, the highest threshold data may have
    ladder_top: tuple | None = None  # the thresholds of the mode whose losses started it: climbed back there, it's off
    ladder_left: bool = False  # just climbed off the ladder: one data burst lost puts it back
    prev: tuple | None = None  # (measured, band, time) of the peer burst before the last
    bias: dict = field(default_factory=dict)  # online correction: logit shift per submode (codewords)
    bias_burst: dict = field(default_factory=dict)  # ... and of P(burst usable), outcome model only
    turns: list = field(default_factory=list)  # the last LINK_HIST expected peer bursts: "ok" | "lost" | "miss"
    timeouts_seen: int = 0  # station.stats["timeouts"] already counted as misses
    link_now: list | None = None  # link_features() at the last recommendation
    energies: list = field(default_factory=list)  # the peer's last ENERGY_HIST bursts' energy SNR, dB
    spreads: list = field(default_factory=list)  # the peer's last bursts' spread_est (predictor.GATE)
    n0_spreads: list = field(default_factory=list)  # the peer's last bursts' n0_spread_db (FM's regime input)
    floor_spreads: list = field(default_factory=list)  # as spreads, a CPM burst's FLOOR_CPM_SPREAD_HZ (cpm_floor)
    last_spread: float | None = None  # the peer's last measured (not defaulted) spread_est (SPREAD_CARRY)
    heard_spread: float | None = None  # the last burst's own spread_est; None: it reported unmeasured (weak_path)
    snrs: list = field(default_factory=list)  # the peer's last CPM_FLOOR_HIST bursts' snr_est (CPM_FLOOR)
    snrs_long: list = field(default_factory=list)  # the same, the last GATE_HIST (the gate's steadiness)
    want_dup: bool = False  # ask the peer to duplicate its next data burst's control (link: T_DUPCTL)
    predicted: dict = field(default_factory=dict)  # submode -> the P I last predicted for it
    # whether the peer's next burst should carry data (expected_reply): as its
    # last one did, set at each recommendation. It was never set, so a peer
    # with nothing to send (the IRS of a one-way transfer) was expected to
    # answer with a data burst in the data mode's band
    peer_had_data: bool = True
    # the session started at the robust floor and no data burst of the peer's has
    # been usable yet: ROBUST_START_DATA_MARGIN_DB bounds what I ask for (robust_started)
    start_bound: bool = False
    single: bool = False  # the peer and I both have the single-carrier modes (frames.CAP_SINGLE; the session sets it)
    log: list = field(default_factory=list)
    # FM's movable bands (MOVE): the path from my peer as I know it, what I ask of its data bursts, what it asks of mine
    path: object | None = None  # place.Path
    want: object | None = None  # place.Place
    fixed: object | None = None  # the peer's bursts go here whatever I want (kisslink)
    mine: object | None = None
    sound_asked: bool = False  # the peer wants a sounding
    sound_first: int = 0  # the peer's data bursts since there was no sounding of its path
    sounded_once: bool = False  # the peer has mine, from this session or an earlier one
    path_kept: bool = False  # path is from an earlier session with this peer, and no data have gone by it yet
    cut: int = 0  # the peer's bursts in a row read by their header copy alone: their starts were cut
    key_earlier: bool = False  # the peer says mine are

    # -- link.Policy plumbing (native: GearPolicy): forwards to modes and codes -------

    def payload_bytes(self, m):
        return codes.payload_bytes(MODES[m])

    def ctl_payload_bytes(self, m):
        return ctl_payload_bytes(MODES[m])

    def max_ctl(self, m):
        return max_ctl(MODES[m])

    def rv_cycle(self, m):
        return codes.rv_cycle(MODES[m])

    def connect_mode(self, cap, tries: int = 0, last: bool = False):
        """Session frames: the cap's connect mode first, then ROBUST_CONNECT
        (MPP -4 dB: qpsk-r1/5 bursts 38% usable, n4-qpsk-r1/3 91%; 9 of 12
        loss-study sessions there never connected in qpsk-r1/5) for
        ROBUST_CONNECT_TRIES retries, then ROBUST_FAST: on fast fading
        ROBUST_CONNECT's 25 Hz tones decode nothing, and nothing is measured
        yet to say so. `last`, the host's last try (RETRIES under the
        default): ROBUST_FAST too, once one ROBUST_CONNECT retry went ahead
        of it (RETRIES 1 keeps its one retry in ROBUST_CONNECT). A study's
        DATA2G_CONNECT_SEQ the same way: its letters in turn, the last one past
        its end and on the host's last try."""
        if self.tx_const_env and PROFILE != "fm":
            if last and tries >= 2:
                return ROBUST_CONNECTS[-1]
            return ROBUST_CONNECTS[min(tries, len(ROBUST_CONNECTS) - 1)]
        if tries == 0:
            return CONNECT[cap]
        if last and tries >= 2:
            return ROBUST_CONNECTS[-1]
        return ROBUST_CONNECTS[min(tries, len(ROBUST_CONNECTS)) - 1]

    def peer_connect_mode(self, cap: int) -> str:
        """The peer's connect / ID-frame mode at cap `cap` (ROBUST_CONNECT if peer advertised REQ_TX_CONST_ENV)."""
        if self.peer_const_env and PROFILE != "fm":
            return ROBUST_CONNECT
        return CONNECT[cap]

    def weak_path(self) -> bool:
        """The peer's last burst (the caller's CONNECT_ACK, in a retry's
        robust mode) read under ROBUST_START_SNR_DB, or its spread at least
        ROBUST_START_SPREAD_HZ, or not measured at all: the cap's connect
        mode would not have got through, and the session starts at the
        robust floor (session._robust_start). Else the first CONNECT was
        lost to something else and it starts as any does.

        The spread is that burst's own reading (heard_spread), not the one
        observe() carries into `measured` when a burst reports unmeasured
        (SPREAD_CARRY): the carried one is an earlier burst's, and while
        dialing that can be QRM (9 Hz carried into a +5 dB ACK started a
        good path robust). Unmeasured is not fast: the SNR decides."""
        m = self.measured
        fast = self.heard_spread is not None and self.heard_spread >= ROBUST_START_SPREAD_HZ
        return not (m is not None and m["snr_est"] >= ROBUST_START_SNR_DB and not fast)

    def robust(self, submode: str) -> bool:
        return submode in ROBUST_MODES

    def robust_started(self):
        """Session._robust_start, the caller's: the session starts at the
        robust floor. Until a data burst of the peer's is usable, recommend()
        asks for data within ROBUST_START_DATA_MARGIN_DB of the measured
        snr_est and for its control twice."""
        self.start_bound = True

    def robust_mode(self) -> str:
        """In a session, the robust control mode: ROBUST_FAST if the peer's
        last measured spread_est says fast fading, else ROBUST_CONNECT."""
        fast = self.last_spread is not None and self.last_spread >= ROBUST_FAST_SPREAD_HZ
        return ROBUST_FAST if fast else ROBUST_CONNECT

    def airtime(self, m, n_cw, dup=False):
        """`dup`: a CPM burst's control twice (the second copy is a short
        control codeword, not a data one: an x10 burst is 30.4 s, not 32.6). As my link sends it: the
        universal front on OFDM bursts unless self.front is off (a CAP_NOFRONT peer)."""
        if is_movable(MODES[m]):
            return PL.seconds(self.mine, m, n_cw)
        return burst_seconds(MODES[m], n_cw, dup, self.front)

    def peer_airtime(self, m, n_cw, dup=False):
        """A burst of my peer's: a moved one in the place its last was in or the one I ask for, the longer."""
        if is_movable(MODES[m]):
            return max(PL.seconds(p, m, n_cw) for p in (self.want, self.path and self.path.used))
        return self.airtime(m, n_cw, dup)

    def seconds(self, s, n_cw, dup=False, front=True):
        """The peer's burst, in the place I ask for if it is a moved one."""
        return PL.seconds(self.want, s.name, n_cw) if is_movable(s) else burst_seconds(s, n_cw, dup, front)

    # -- movable bands (FM; docs/fm-adaptive.md) ----------------------------------------

    def fading(self) -> bool:
        return bool(self.n0_spreads) and float(np.median(self.n0_spreads)) >= PL.FADING_SPREAD_DB

    def place_request(self) -> tuple[bytes, bool] | None:
        """T_PLACE for my next burst and whether it is to be said again though the peer has it; None: nothing to ask."""
        if not MOVE or self.path is None:
            return None
        sound = not self.path.sounded and self.sound_first >= SOUND_AFTER
        late = self.cut >= CUTS
        return PL.pack(self.want, sound, late, self.path.sounded), sound or late

    def heard_start(self, whole: bool):
        """An ordinary burst of the peer's was read from its start, or (not `whole`) by its header's copy alone."""
        self.cut = 0 if whole else self.cut + 1

    def sound_now(self, queued: int) -> bool:
        """Whether my next burst has a sounding behind it: the peer asked, or I have enough to send to be worth one, and have sent none."""
        now = MOVE and (self.sound_asked or not self.sounded_once and queued >= SOUND_BYTES)
        if now:
            self.sound_asked, self.sounded_once = False, True
        return now

    def take_place(self, b: bytes):
        """The peer's T_PLACE."""
        if not MOVE:
            return
        place, sound, late, known = PL.unpack(b)
        self.mine = place or self.mine
        self.sound_asked |= sound
        self.key_earlier |= late
        self.sounded_once |= known

    def keep_path(self, path):
        """place.Path of an earlier session with this peer, its S/N moved to what I hear now."""
        if self.path is not None:
            path.ordinary(self.path.snr_w())
        self.path, self.path_kept = path, path.sounded

    def place_for(self, submode: str):
        return self.mine if is_movable(MODES[submode]) else None

    def sounded(self, analysis: dict):
        """The peer's sounding, measured (probe.analyse)."""
        self.path, self.path_kept, self.sound_first = PL.Path.heard(analysis), False, 0

    def _observe_moved(self, measured: dict, submode: str) -> dict:
        """The path learns from a peer burst. -> the measurements as a w burst's, which the ordinary modes' predictions read."""
        if "movable" not in measured:
            if MODES[submode].band == "w":
                if self.path is None:
                    self.path = PL.Path.guess(float(measured["snr_est"]))
                else:
                    self.path.ordinary(float(measured["snr_est"]), not self.fading())
            return measured
        lay, snr = measured["movable"]
        self.path = self.path or PL.Path.guess(float(measured["snr_est"]))
        # its tilt and back-off are what I last asked for with that band
        place = next((p for p in (self.want, self.path.used) if p and (p.low, p.top, p.symbol) == (lay.low, lay.top, lay.symbol)),
                     PL.Place(lay.low, lay.top, lay.symbol))
        self.path.burst(place, snr, not self.fading() and measured["n0_spread_db"] < PL.FADING_SPREAD_DB)
        self.sound_first += not self.path.sounded
        w = self.path.snr_w()
        return {k: v for k, v in measured.items() if k != "movable"} | {"snr_est": w} | {
            f"mi_{c}": float(P.capacity(w - P.band_bw_db("w"), c)) for c in P.CONSTS}

    def mode_name(self, rec: int) -> str:
        return decode(rec) or f"?{rec}"

    # -- as a sender (native: GearShifter): my next burst, from the peer's advice -------

    def choose(self, station, escalation: int) -> tuple[str, int]:
        st = view(station)
        cap = st.cap
        # (strikes, a hold on modes that went unanswered, were removed: the
        # online bias routes around a mangled mode too, tests/test_engine.py,
        # and at -4 to 0 dB fading they held working modes: 12 seeds x 600 s,
        # 12-48% lower throughput with them)
        rec = st.peer_recommend if st.pending else st.peer_reply_recommend
        # escalation 1 and 3: the peer's reply mode; 2: ALT_POLL; 4 on, or
        # answering the peer's robust poll: control only in the connect
        # retry's mode (ack-4f polls went unanswered until the link was lost)
        # the floor there too (the last drop took it): my control-only bursts
        # as well, not only polls (MPP -8: the peer heard 4 of my 11
        # n4-ack-8f acks and 13 of 17 robust polls; its data waited on them)
        ce = self.tx_const_env and PROFILE != "fm"
        robust_floor = st.esc_floor >= ROBUST_ESCALATION and not st.pending
        if escalation and self.heard in ROBUST_MODES:  # the peer's robust poll: answered in its mode
            return self.heard, 1
        if escalation >= ROBUST_ESCALATION or robust_floor:
            return self.robust_mode(), 1
        if escalation == 2:
            return (self.robust_mode(), 1) if ce else (ALT_POLL, 2)
        if escalation:
            reply = decode(st.peer_reply_recommend) if st.peer_reply_recommend is not None else None
            if ce:
                return (reply if reply and MODES[reply] in allowed(cap) and is_cpm(MODES[reply])
                        else self.robust_mode()), 1
            return (reply if reply and MODES[reply] in allowed(cap) else FALLBACK[cap]), 2
        if rec is None:
            if st.esc_floor >= ROBUST_ESCALATION or ce:
                # nothing recommended yet and my floor is the robust mode (a session
                # that connected in it, session._robust_start), or TX is constant-envelope only
                return self.robust_mode(), 1
            return FALLBACK[cap], 2
        mode = decode(rec)
        if mode is None or MODES[mode] not in allowed(cap) or (ce and not is_cpm(MODES[mode])) or is_movable(MODES[mode]) and self.mine is None:
            return (self.robust_mode(), 1) if ce else (FALLBACK[cap], 2)
        return mode, slots_for(MODES[mode], SIZE_S[st.peer_size_hint], st.pending, st.peer_wants_dup, self.front, self.mine)

    def shorten(self, submode: str, max_cw: int, queued: int) -> tuple[str, int]:
        """choose's answer for a burst of `queued` new bytes and no resends."""
        if not is_movable(MODES[submode]) or not queued:
            return submode, max_cw
        n = ctl_slots(MODES[submode]) + -(-queued // self.payload_bytes(submode))
        return PL.short_step(self.mine, submode, n) if n < max_cw else submode, max_cw

    def next_capacity(self, station) -> int:
        """Payload bytes the next data burst will carry if it follows the
        peer's recommendation (no side effects: the host's BUFFER report)."""
        st = view(station)
        ce = self.tx_const_env and PROFILE != "fm"
        mode = decode(st.peer_recommend) if st.peer_recommend is not None else None
        if mode is None or MODES[mode] not in allowed(st.cap) or (ce and not is_cpm(MODES[mode])) or is_movable(MODES[mode]) and self.mine is None:
            mode = self.robust_mode() if ce else FALLBACK[st.cap]
        spec = MODES[mode]
        n = slots_for(spec, SIZE_S[st.peer_size_hint], front=self.front, place=self.mine)
        return (n - ctl_slots(spec)) * codes.payload_bytes(spec)

    def reply_hold(self, station, burst) -> float:
        """Seconds past t_turn to wait for a reply to `burst` before timing
        out: the longest control-only reply the peer may send (the reply
        mode I asked for; its ladder's if `burst` was a poll; the robust
        mode if `burst` was in it or my floor is there). At MPP -8 the
        master missed reply headers and polled into the replies 2 s in
        (8 times in 717 s). A data reply (up to CPM_MAX_S) is not covered."""
        st = view(station)
        pce = self.peer_const_env and PROFILE != "fm"
        fb = self.robust_mode() if pce else FALLBACK[st.cap]
        modes = [self.log[-1][2] if self.log else fb]
        if st.misses:
            modes += list(ROBUST_MODES) if pce else [FALLBACK[st.cap], ALT_POLL]
        if burst.submode in ROBUST_MODES or st.esc_floor >= ROBUST_ESCALATION:
            modes += ROBUST_MODES
        return max(burst_seconds(MODES[m], ctl_slots(MODES[m])) for m in modes) + REPLY_HOLD_MARGIN_S

    # -- as a receiver: the peer's next burst, from my measurements of its last -------

    def observe(self, measured: dict, submode: str, now: float):
        """The receiver's measurements of a peer burst (predictor inputs)."""
        if MD.is_single(MODES[submode]):
            down = pep_db(SINGLE_AS) - pep_db(submode)  # what SINGLE_AS, as strong at its peak, would read less
            measured = dict(P.shifted(measured, down), headroom=MODES[SINGLE_AS].headroom)
        if MOVE:
            measured = self._observe_moved(measured, submode)
        s = measured.get("spread_est")
        self.heard_spread = float(s) if s is not None and s != UNMEASURED_SPREAD_HZ else None
        if s is not None and s != UNMEASURED_SPREAD_HZ:
            self.last_spread = float(s)
        elif SPREAD_CARRY and s is not None and self.last_spread is not None:
            measured = dict(measured, spread_est=self.last_spread)
        if self.measured is not None:
            self.prev = (self.measured, self.measured_band, self.measured_at)
        self.measured, self.measured_band, self.measured_at = measured, "w" if is_movable(MODES[submode]) else MODES[submode].band, now
        self.heard = submode
        self.nod_run, self.probe_next = 0, NOD_PROBE_AFTER
        self.spreads = (self.spreads + [float(measured.get("spread_est", 0.0))])[-P.GATE_HIST:]
        # FM's regime input (predictor.fm_outcome): the median over the peer's
        # last bursts, as one steady burst on a fading path (or the reverse)
        # reads like the other regime (static p90 1.15 dB against the 0.7 split)
        self.n0_spreads = (self.n0_spreads + [float(measured.get("n0_spread_db", 0.0))])[-P.GATE_HIST:]
        self.measured = dict(self.measured, n0_spread_db=float(np.median(self.n0_spreads)))
        fs = FLOOR_CPM_SPREAD_HZ if is_cpm(MODES[submode]) else self.spreads[-1]
        self.floor_spreads = (self.floor_spreads + [fs])[-CPM_FLOOR_HIST:]
        self.snrs = (self.snrs + [float(measured["snr_est"])])[-CPM_FLOOR_HIST:]
        self.snrs_long = (self.snrs_long + [float(measured["snr_est"])])[-P.GATE_HIST:]

    def update_measured(self, measured: dict):
        """Replace the last burst's measurements in place after decoding (e.g.
        data-aided MER from phy.ModemRx.measure_data), keeping the rolling
        n0_spread_db median and noise profile already attached to self.measured."""
        if self.measured is None:
            return
        m = dict(self.measured)
        m.update(measured)
        m["n0_spread_db"] = self.measured.get("n0_spread_db", m.get("n0_spread_db", 0.0))
        if "noise" in self.measured and "noise" not in measured:
            m["noise"] = self.measured["noise"]
        self.measured = m
        if self.snrs:
            self.snrs[-1] = float(m["snr_est"])
        if self.snrs_long:
            self.snrs_long[-1] = float(m["snr_est"])

    def cpm_floor(self) -> bool:
        """CPM_FLOOR holds: data in CPM modes only."""
        if CPM_FLOOR is None:
            return False
        kind, x, spread = CPM_FLOOR
        if spread and (not self.floor_spreads or float(np.median(self.floor_spreads)) < spread):
            return False
        if kind == "snr":
            return bool(self.snrs) and float(np.median(self.snrs)) < x
        e = self.energy_features()
        return e is not None and e[0] < x

    def gate(self):
        """The gate's model (predictor.GATE) or the fast region's
        (predictor.FAST) if its conditions hold, else None (the installed one)."""
        if not self.spreads or self.measured is None:
            return None
        med, snr = float(np.median(self.spreads)), self.measured["snr_est"]
        if P.GATE is not None and med < P.GATE[1] and snr < P.GATE[2] and (
                len(P.GATE) < 4 or (len(self.snrs_long) == P.GATE_HIST and float(np.std(self.snrs_long)) < P.GATE[3])):
            return P.outcome_model(P.GATE[0])
        if P.FAST is not None and med >= P.FAST[1] and P.FAST[2] <= snr < P.FAST[3]:
            return P.outcome_model(P.FAST[0])
        return None

    def outcome(self, submode: str, decoded: int, sent: int, usable: bool | None = None):
        """Codeword outcomes of a peer burst against what I predicted for its
        mode: one burst tells little (a fade takes a whole burst), so the
        bias moves a step per burst. It learns what one burst's features
        cannot tell (held-out: slow fading over-predicted by 0.1-0.2, a
        steady channel under-predicted as much). Kept per submode.
        `usable`: its control decoded, with decoded/sent its data codewords
        alone (counted with them, the control made a 0/7 burst score 1/8);
        None (KISS: no control): any codeword decoded."""
        if usable is not None:
            self.turns = (self.turns + ["ok" if usable else "lost"])[-LINK_HIST:]
        if usable and sent:
            self.start_bound = self.path_kept = False
            self.data_lost, self.ladder_left = 0, False
            if self.ceiling is not None:  # climb a step
                self.ceiling = tuple(c + LADDER_STEP_DB for c in self.ceiling)
                if all(map(lambda c, t: c >= t, self.ceiling, self.ladder_top)):
                    self.ceiling = self.ladder_top = None
                    self.ladder_left = True
        elif usable is False and self.log and submode == self.log[-1][0]:
            self.data_lost += 1
            if self.data_lost >= LADDER_AFTER or self.ladder_left:  # step down from the mode that failed
                self.ladder_left = False
                down = tuple(t - LADDER_STEP_DB for t in MODE_THRESHOLDS[submode])
                if self.ceiling is None:
                    self.ceiling, self.ladder_top = down, MODE_THRESHOLDS[submode]
                else:
                    self.ceiling = tuple(map(min, down, self.ceiling))
        p = self.predicted.get(submode)
        if p is None or (sent == 0 and usable is None):
            return
        if usable is None:
            usable = decoded > 0
        pb, p = p
        self.bias_burst[submode] = float(np.clip(self.bias_burst.get(submode, 0.0) + BIAS_STEP * (usable - pb),
                                                 -BIAS_MAX, BIAS_MAX))
        if not usable or sent == 0:
            return
        # per mode: a family-wide bias let qpsk-r1/5's steady successes lift
        # qpsk-r1/3 over the eligibility floor, where it decoded 6%
        self.bias[submode] = float(np.clip(self.bias.get(submode, 0.0) + BIAS_STEP * (decoded / sent - p), -BIAS_MAX, BIAS_MAX))

    def observe_nod(self, now: float):
        """A nod of the peer's heard (docs/arq.md §3b): no measurements, so the
        gap input keeps running from the last measured burst, as in the
        training rows (scripts/session_data.py); the run of nods since it
        grows (NOD_PROBE_AFTER)."""
        if self.nod_run >= self.probe_next:
            self.probe_next *= 2  # I asked for a measured reply, and a nod came: the probe failed
        self.nod_run += 1

    def observe_energy(self, snr_db: float, now: float):
        """A peer burst's in-band SNR from its power alone (heard or not)."""
        if snr_db is None:
            return
        self.energies = (self.energies + [snr_db])[-ENERGY_HIST:]

    def expected_reply(self) -> tuple[str, float] | None:
        """The burst I asked the peer for last, its mode and length on air (s):
        data in the mode and size I recommended if it had data, else a
        control-only reply (the engine's energy reading for a missed one)."""
        if not self.log:
            return None
        data, hint, reply = self.log[-1]
        if self.peer_had_data:
            spec = MODES[data]
            return data, self.seconds(spec, slots_for(spec, SIZE_S[hint], place=self.want))
        spec = MODES[reply]
        return reply, burst_seconds(spec, ctl_slots(spec))

    def energy_features(self) -> list | None:
        """The energy inputs (predictor.N_ENERGY); None before any."""
        if not self.energies:
            return None
        mean = 10 * np.log10(np.mean(10 ** (np.array(self.energies) / 10)))
        return [float(mean), len(self.energies) / ENERGY_HIST, 1.0]

    def hist_features(self) -> list | None:
        """The history inputs (predictor.N_HIST); None before any burst."""
        if not self.spreads:
            return None
        return [float(np.median(self.spreads)), float(np.median(self.snrs)), len(self.spreads) / P.GATE_HIST, 1.0]

    def link_features(self, station) -> list | None:
        """The link history as the outcome model reads it (predictor.N_LINK):
        my timeouts since the last call count as missed peer bursts. None
        before any expected burst."""
        t = view(station).timeouts
        if t > self.timeouts_seen:
            self.turns = (self.turns + ["miss"] * (t - self.timeouts_seen))[-LINK_HIST:]
        self.timeouts_seen = t
        if not self.turns:
            return None
        n = len(self.turns)
        return [self.turns.count("lost") / n, self.turns.count("miss") / n, n / LINK_HIST, 1.0]

    def gap(self, st: StationView) -> float:
        """The outcome model's gap input: from the peer burst measured
        (observe's now) to the start of the one predicted, as
        scripts/session_data.py's rows have it (t0 - snap["t"]). That burst
        is the peer's reply to mine: past my burst's end by
        REPLY_HOLD_MARGIN_S (sims 0.45 s, on air 0.4-0.6 s). A timeout's
        poll or a held reply starts later than this."""
        return self.gap_s if st.tx_end is None else st.tx_end + REPLY_HOLD_MARGIN_S - self.measured_at

    def recommend(self, station) -> tuple[int, int, int]:
        """-> (data mode, size hint, reply mode) for the peer's next burst:
        the mode it should use if it sends data, and if it sends none."""
        st = view(station)
        pce = self.peer_const_env and PROFILE != "fm"
        fb = self.robust_mode() if pce else FALLBACK[st.cap]
        self.link_now = self.link_features(st)
        if self.measured is None:
            return encode(fb), 1, encode(fb)
        # only modes the outcome model has learned (a mode added since is
        # left out until a model trained with it ships)
        cands = [s for s in allowed(st.cap) if P.outcome_knows(s.name) and (self.single or not MD.is_single(s))
                 and (is_cpm(s) if pce else (not is_cpm(s) or self.use_cpm))]
        if MOVE:
            if self.path_kept and max(self.data_lost, st.misses) >= MOVED_LOST:  # not what it was: start again, and ask for a sounding
                self.path, self.path_kept, self.sound_first = PL.Path.guess(self.path.snr_w() + PL.W_OVER_DB), False, SOUND_AFTER
            self.want = self.path and (self.fixed or self.path.choose(self.fading(), movable.TOP_MOST[2 if st.cap == 2 else 1]))
            if self.want is None:
                cands = [s for s in cands if not is_movable(s)]
        m = dict(self.measured, link=self.link_now, energy=self.energy_features(), hist=self.hist_features())
        prev = None
        if self.prev is not None:
            prev = (self.prev[0], self.prev[1], min(self.measured_at - self.prev[2], PREV_MAX_S))
        gap = self.gap(st)

        # the outcome model (P from real decodes, scripts/train_outcome.py)
        # replaced the MI predictor's output corrections: at -4 dB AWGN on
        # the real modem, control losses 24% -> 3% of data bursts and 141 ->
        # 196 bps (scripts/loss_study.py). It ships with the package.
        gated = self.gate()
        cond = None
        if COND_OFFSETS and self.spreads:
            med = float(np.median(self.spreads))
            cond = {mo: o for a, b, mo, o in COND_OFFSETS if med >= a and self.measured["snr_est"] < b} or None
        fast_ofdm = bool(self.spreads) and float(np.median(self.spreads)) >= FAST_OFDM_SPREAD_HZ
        if P.outcome_model() is None:
            raise RuntimeError(f"no outcome model: {P.DATA / 'outcome_predictor.npz'} (scripts/train_outcome.py)")
        omemo = {}
        # DATA2G_NOISE_RULE=w (studies): each candidate predicted as if its SNR
        # were lower by predictor.noise_shift_db (its band's noise in the
        # receiver's profile against the measured band's; w: the weight of
        # its often-loud moments). Unset: off.
        shift = {}
        if NOISE_RULE is not None:
            shift = {s.band: P.noise_shift_db(m.get("noise"), self.measured_band, s.band, NOISE_RULE) for s in cands}
        # a single carrier can't leave out the interference an OFDM burst read the SNR beside (phy.uneven_db): edge cells
        # (interference.PRESETS) at 4 to 16 dB, 24 seeds x 600 s, +1.5 to +6%; mpg and mpp +10 without it ran the same to the bit
        for b, db in m.get("uneven", {}).items():
            shift[b] = max(shift.get(b, 0.0), db)

        def quantize_boost(b):
            return math.floor(b / HARQ_BOOST_STEP_DB + 0.5) * HARQ_BOOST_STEP_DB if b > 0.0 else 0.0

        def predicted(s, n_cw, boost_db=0.0):
            qb = quantize_boost(boost_db)
            if is_movable(s):
                if (s.name, qb) not in omemo:
                    omemo[s.name, qb] = (self.path.odds(s.name, self.want, self.fading(), qb),) * 2
                return omemo[s.name, qb]
            sh = shift.get(s.band, 0.0) - qb if qb > 0.0 else shift.get(s.band, 0.0)
            key = (round(burst_seconds(s, n_cw, front=self.rx_front), 2), sh)  # (the peer's burst, as I hear it)
            if key not in omemo:
                omemo[key] = P.predict_outcome(P.shifted(m, sh), self.measured_band, gap, key[0], cands, prev,
                                               gated, cond)
            return omemo[key][s.name]

        def logit_shift(q, b):
            q = float(np.clip(q, 1e-6, 1 - 1e-6))
            return float(1 / (1 + np.exp(-(np.log(q / (1 - q)) + b))))

        def q_burst(s, n_cw):
            """P(a burst of s, n_cw long, is usable: synced, header, control)."""
            off = FAST_OFDM_LOGIT if fast_ofdm and s.name in FAST_OFDM_MODES else 0.0
            return logit_shift(predicted(s, n_cw)[0], self.bias_burst.get(s.name, 0.0) + off)

        def q_cw(s, n_cw, boost_db=0.0):
            """P(one of its data codewords decodes | the burst is usable)."""
            return logit_shift(predicted(s, n_cw, boost_db)[1], self.bias.get(s.name, 0.0))

        best, best_v = None, -1.0
        # my reply to the peer: the cheapest in expectation. A lost reply costs
        # a timeout and a poll round trip on top of itself (linksim: fragile
        # 0.6 s replies after long data bursts made timeouts the shifter's
        # biggest loss on fading).
        reply, reply_c, reply_p = None, float("inf"), 0.0
        probe, probe_c, probe_p = None, float("inf"), 0.0  # the cheapest reply the peer can't nod in
        for s in cands:
            if is_movable(s):
                continue  # what carries no data goes where any radio passes it
            t = burst_seconds(s, 1, front=self.front)
            ok = q_burst(s, 1)  # sync, then its control codeword (reciprocal channel)
            c = t + (1 - ok) * (TIMEOUT_S + t) / max(ok, 1e-3)  # geometric retries
            if c < reply_c:
                reply, reply_c, reply_p = s.name, c, ok
            if not is_cpm(s) and c < probe_c:
                probe, probe_c, probe_p = s.name, c, ok
        if probe is not None and is_cpm(MODES[reply]) and self.nod_run >= self.probe_next:
            reply, reply_c, reply_p = probe, probe_c, probe_p  # a measured reply (NOD_PROBE_AFTER)
        # data: expected delivered payload per second of expected turn time,
        # losses priced as timeouts. Switching away from the mode the peer's
        # outstanding codewords use abandons them (link.py: a resend keeps its
        # submode): decoded codewords above my cumulative ACK are sent again
        # (priced against a switch), and undecoded HARQ codewords get their
        # RV1+ combining gain when staying in that mode (issue #360).
        cur = (st.rx_mode if HARQ_CREDIT and st.rx_mode in MODES else None) or (self.log[-1][0] if self.log else None)
        held = st.held * codes.payload_bytes(MODES[cur]) if cur else 0
        harq = st.harq if HARQ_CREDIT and (st.rx_mode is None or cur == st.rx_mode) else ()
        # CHAT ON: the least expected time to deliver what the peer has queued
        # (its T_BUFFER; a chat line at least). A file is then sent in full
        # bursts, a line in the fewest codewords (a VARA client with CHAT ON
        # sent a file 242 bytes per burst when this planned for 200 B always)
        chat = st.chat
        queued = max(F.CHAT_LINE_BYTES, st.peer_queued)  # a chat line at least
        if chat:
            best_v = -float("inf")
        data_cands = cands
        if self.ceiling is not None:
            data_cands = [s for s in cands if all(map(lambda t, c: t <= c, MODE_THRESHOLDS[s.name], self.ceiling))]
            # none that robust: the most robust there is (the lowest worst-case threshold)
            data_cands = data_cands or [min(cands, key=lambda s: max(MODE_THRESHOLDS[s.name]))]
        if MOVE and max(self.data_lost, st.misses) >= MOVED_LOST:
            data_cands = [s for s in data_cands if not is_movable(s)] or data_cands
        if self.cpm_floor():
            data_cands = [s for s in data_cands if is_cpm(s)] or [s for s in cands if is_cpm(s)] or data_cands
        if self.start_bound and cands:
            # a robust start's first data: within the margin of the one reading
            # there is; none that robust: the lowest steady-channel threshold
            lim = self.measured["snr_est"] + ROBUST_START_DATA_MARGIN_DB
            data_cands = ([s for s in data_cands if MODE_THRESHOLDS[s.name][0] <= lim]
                          or [min(cands, key=lambda s: MODE_THRESHOLDS[s.name][0])])
        cur_boosts = ()
        if not chat and cur and harq and any(s.name == cur for s in data_cands):
            s_cur = MODES[cur]
            ci = 0 if is_cpm(s_cur) else P.CONSTS.index(P.const_family(s_cur.constellation))
            cur_mi = (self.path.mi(self.want) if is_movable(s_cur) else P.shifted(m, shift.get(s_cur.band, 0.0)))[f"mi_{P.CONSTS[ci]}"]
            bmemo = {}
            max_data = max(max(0, slots_for(s_cur, target, front=self.rx_front, place=self.want) - ctl_slots(s_cur)) for target in SIZE_S)
            boosts = []
            for txs in harq[:max_data]:
                key_tx = tuple((rv, mi4[ci]) for rv, mi4 in txs)
                if key_tx not in bmemo:
                    bmemo[key_tx] = quantize_boost(P.harq_boost_db(s_cur, key_tx, cur_mi)) if key_tx else 0.0
                boosts.append(bmemo[key_tx])
            cur_boosts = tuple(boosts)
        for s in data_cands:
            pb, c = codes.payload_bytes(s), ctl_slots(s)
            for hint, target in enumerate(SIZE_S):
                n = slots_for(s, target, front=self.rx_front, place=self.want)
                if chat:
                    # CHAT ON: the least expected time to get a message across,
                    # every codeword of it (sizes are caps: take the smallest that fits)
                    k = -(-queued // pb)
                    if n < k + c and hint < len(SIZE_S) - 1:
                        continue
                    n = min(n, k + c)
                pn = q_cw(s, n)
                ok_ctl = q_burst(s, n)  # the burst survives sync and its control codeword
                apply_margin = self.rate_margin > 0 and not is_cpm(s) and s.bits_per_cu >= RATE_MARGIN_BITS
                # rate_margin (issue #668): weight each slot's expected decode by pn ** rate_margin
                # on 16QAM+ / single-carrier modes, using each HARQ resend's own boosted probability.
                w_p = (lambda p: p * (p ** self.rate_margin)) if apply_margin else (lambda p: p)
                bonus = 0.0
                eff_cw = w_p(pn) * (n - c)
                if not chat and s.name == cur and cur_boosts:
                    for b in cur_boosts[:max(0, n - c)]:
                        if b > 0.0:
                            pb_slot = q_cw(s, n, b)
                            bonus += max(0.0, pb_slot - pn)
                            eff_cw += max(0.0, w_p(pb_slot) - w_p(pn))
                if ok_ctl * (pn + bonus / max(n - c, 1)) < self.min_success:
                    continue
                # a CPM burst whose control is at risk goes with it twice (one
                # more slot, its short control codeword: choose(), slots_for)
                dup = is_cpm(s) and ok_ctl < DUP_BELOW
                tb = self.seconds(s, n + dup, dup, self.rx_front)
                t = tb + 2 * TURN_S + reply_c + (1 - ok_ctl) * TIMEOUT_S
                # lost, the burst leaves (LINK_LOST_S - tb) to recover in:
                # each try a poll and its reply, both at about my reply's P
                tries = max(0, int((LINK_LOST_S - tb - TIMEOUT_S) // T_RECOVER_S))
                t += (1 - ok_ctl) * (1 - reply_p ** 2) ** tries * LOST_LINK_COST_S
                if chat:
                    # every burst the message takes: one is retried until all
                    # of it arrives; past one, each codeword is resent (IR)
                    # until it does, so what a burst delivers is what counts
                    # (a client with CHAT ON sending a file: every codeword of
                    # an 18-codeword burst held 64-ary modes out at 20 dB,
                    # recordings/20261021-165549)
                    bursts = -(-k // max(n - c, 1))
                    ok = max(ok_ctl * (pn ** (n - c) if bursts == 1 else pn), 1e-3)
                    # ties (a line fits alike in several rates) go to the one
                    # carrying more, for whatever follows it
                    v = -t * bursts / ok + 1e-6 * (n - c) * pb
                else:
                    v = (ok_ctl * eff_cw * pb - (held if s.name != cur else 0)) / t
                if v > best_v:
                    best, best_v = (s.name, hint), v
                if chat:
                    break
        if best is None:
            best = (fb, 1)
        else:
            s = MODES[best[0]]
            nb = slots_for(s, SIZE_S[best[1]], front=self.rx_front, place=self.want)
            self.predicted = {s.name: (q_burst(s, nb), q_cw(s, nb))}
            # its control at risk: ask for it twice (one codeword of the burst;
            # at MPP -4 dB 73% of data bursts lost their control while 172 of
            # their data codewords decoded, scripts/loss_study.py)
            self.want_dup = self.predicted[s.name][0] < DUP_BELOW or self.start_bound
            if reply:
                self.predicted[reply] = (q_burst(MODES[reply], 1), q_cw(MODES[reply], 1))
        reply = reply or fb
        self.log.append((best[0], best[1], reply))
        self.peer_had_data = st.last_rx_data
        return encode(best[0]), best[1], encode(reply)
