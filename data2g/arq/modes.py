"""Every mode the ARQ can use: the frozen OFDM ladder (config.SUBMODES),
the constant-envelope CPM modes (data2g.cpm) and, where switched on, the
2400 Hz single-carrier ones (data2g.singlecarrier), with what differs by
family: burst length, control codeword, how a burst goes on air; the
bandwidth each occupies, and the recommendation code that names a mode
on air (the core word's 6-bit recommend, docs/arq.md §4, §8).
Native: arq/modes.hpp."""

from .. import codes, cpm, modem, movable, singlecarrier
from .. import front as _front
from ..config import PROFILE, SUBMODES, max_codewords
from .frames import BANDS_CODE, MAX_CTL

# Every mode compiled in (HF: those on a band with a recommendation code).
FM = PROFILE == "fm"
MODES = ({**SUBMODES, **cpm.SPECS} if FM else
         {**{n: s for n, s in SUBMODES.items() if s.sync_band in BANDS_CODE}, **cpm.SPECS})
# The single-carrier modes the ARQ knows (HF), between two stations that have them on (frames.CAP_SINGLE). Not the
# 2800 Hz ones: wider than any cap.
SINGLE = {n: s for n, s in singlecarrier.MODES.items() if s.band in ("s24", "s5")} if singlecarrier.HF else {}
MODES |= SINGLE


def is_cpm(spec) -> bool:
    return getattr(spec, "family", "ofdm") == "cpm"


def is_single(spec) -> bool:
    return getattr(spec, "family", "ofdm") == "single"


def keeps_front(spec) -> bool:
    """Its bursts have their front even toward a CAP_NOFRONT peer (HF)."""
    return is_cpm(spec) or is_single(spec) and spec.name not in singlecarrier.FRONTLESS


def max_slots(spec) -> int:
    """The codewords a header can announce."""
    if is_single(spec):
        return singlecarrier.MAX_CODEWORDS
    return 64 if is_cpm(spec) else max_codewords(spec.sync_band)


def is_movable(spec) -> bool:
    """One of FM's codes, whose data go on a band of the receiver's or the sender's choice (data2g.movable)."""
    return FM and spec.band == "fm"


# What the ARQ may choose and name on air. FM (plan M6, Q2): the movable bands' codes, and the bands with a
# code (frames.BANDS_CODE: w, n10), indices under 16 (n10's past 15
# take CPM's code on HF); no w48, no CPM: compiled, never chosen.
SELECTABLE = frozenset(n for n, s in MODES.items() if not is_cpm(s) and (is_movable(s) or s.sync_band in BANDS_CODE and s.index < 16)
                       ) if FM else frozenset(MODES)


def burst_seconds(spec, n_cw: int, dup: bool = False, front: bool = True, cap: int = 2) -> float:
    """On air, n_cw slots (control included; `dup`: a CPM burst's control twice). `front`: an OFDM burst
    carries the universal front (data2g.front), as it does but in a CAP_NOFRONT session. A movable one: on the band of cap `cap` that no receiver asked for
    (movable.plain); in a session, place.seconds."""
    if is_movable(spec):
        return movable.burst_seconds(movable.plain(cap, spec.name), n_cw)
    if is_cpm(spec):
        return cpm.burst_seconds(spec, n_cw, dup)
    if is_single(spec):
        return singlecarrier.burst_seconds(spec, n_cw, front or keeps_front(spec))
    s = modem.burst_seconds(spec, n_cw)
    return s if front or not _front.ENABLED else s - _front.ofdm_samples() / modem.FS


def ctl_spec(spec):
    """The codeword a burst of `spec` carries its control in."""
    return cpm.CTL[spec.grid] if is_cpm(spec) else spec


def ctl_payload_bytes(spec) -> int:
    return codes.payload_bytes(ctl_spec(spec))


def max_ctl(spec) -> int:
    """Control codewords a burst may carry: CPM's header can say only one
    (twice when duplicated)."""
    return 1 if is_cpm(spec) else MAX_CTL


def min_cw(spec, data: bool) -> int:
    """Fewest slots a data burst gets: a CPM codeword is long (one data
    codeword needs 5.5-15.5 s with its control), so size classes are floors."""
    return 2 if (data and is_cpm(spec)) else 1


# --- bandwidth --------------------------------------------------------------------

# bandwidth cap codes (a session's, KISS's) and their names (VARA HF: BW2300).
# FM: 500 Hz (the n10 floor), and how high a movable band may reach (movable.TOP_MOST), as VARA FM's NARROW / WIDE
CAP_HZ = {0: 500, 1: 2700, 2: 5350} if FM else {0: 500, 1: 1200, 2: 2400}
BW_NAME = {0: "500", 1: "NARROW", 2: "WIDE"} if FM else {0: "500", 1: "1200", 2: "2300"}
WIDTH_HZ = {"n4": 200, "n10": 500, "w": 1200, "w48": 2400, "fm": 2700, "s24": 2400, "s5": 500}


def single_band(cap: int) -> str:
    """singlecarrier.BANDS' that a session or port of this cap has: the widest that fits, and only that."""
    return "s24" if cap == 2 else "s5"


def width_hz(spec) -> float:
    return cpm.GRIDS[spec.band].bandwidth if is_cpm(spec) else WIDTH_HZ[spec.band]


def allowed(cap: int) -> list:
    """The modes within cap `cap`, MODES' order (policy.allowed: less the study's dropped ones)."""
    return [s for s in MODES.values() if width_hz(s) <= CAP_HZ[cap] and s.name in SELECTABLE
            and (not is_single(s) or s.band == single_band(cap))]


# --- the recommendation code ---------------------------------------------------------

REC_EXT = 63  # sentinel in Core.recommend: read the mode number from T_REC_EXT TLV

# Flat 0..62 recommendation table (docs/arq.md §4): 1.0's, and any session's without single carrier. Ordered on HF to
# maximize nods' +-2 step across the 500 Hz CPM floor, the wide CPM / OFDM crossover, and each band's data ladder, with
# polar and ACK-only modes at the top.
HF_RECOMMEND = (
    # 0..5: 500 Hz CPM floor (all caps; r1/3<->r1/2 = +-1, cross-grid same rate = +-2)
    "fsk8w50-r1/3", "fsk8w50-r1/2",
    "fsk16r25-r1/3", "fsk16r25-r1/2",
    "fsk8r50-r1/3", "fsk8r50-r1/2",
    # 6..8: 2300 Hz CPM (fsk8r50-r1/2 <-> fsk32r62-r1/2 = +-2; r1/2 <-> r2/3 = +-1)
    "fsk32r62-r1/3", "fsk32r62-r1/2", "fsk32r62-r2/3",
    # 9..19: w + low w48 interleaved by threshold (fsk32r62-r1/2 <-> qpsk-r1/5 = +-2;
    #        adjacent cap-1 (w) and cap-2 (w48) rungs are <= 2 steps apart)
    "qpsk-r1/5", "qpsk-r1/3", "w48-qpsk-r1/5", "qpsk-r1/2", "w48-qpsk-r1/3",
    "16qam-r1/3", "w48-qpsk-r1/2", "qpsk-r3/4", "w48-16qam-r1/3", "16qam-r1/2", "w48-qpsk-r2/3",
    # 20..29: high w48
    "w48-qpsk-r3/4", "w48-16qam-r1/2", "w48-16qam-r2/3", "w48-64l-r1/2",
    "w48-16qam-r3/4", "w48-64l-r7/12", "w48-16qam-r5/6", "w48-64l-r2/3",
    "w48-64l-r3/4", "w48-256l-r5/8",
    # 30..39: n10 (500 Hz OFDM, contiguous)
    "n10-qpsk-r1/5", "n10-qpsk-r1/3", "n10-qpsk-r1/2", "n10-16qam-r1/3",
    "n10-qpsk-r3/4", "n10-16qam-r1/2", "n10-16qam-r2/3", "n10-16qam-r3/4",
    "n10-64l-r3/4", "n10-256l-r3/4",
    # 40..44: n4 (200 Hz OFDM, contiguous)
    "n4-qpsk-r1/5", "n4-qpsk-r1/3", "n4-qpsk-r1/2", "n4-qpsk-r2/3", "n4-16qam-r1/3",
    # 45..52: polar & ACK-only (out of every data ladder)
    "polar-k96-f8", "polar-k96-f4", "polar-k192-f8",
    "ack-4f", "ack-1f", "n10-ack-4f", "n4-ack-8f", "n4-ack-2f",
)

FM_RECOMMEND = (
    # 0..7: n10 data
    "n10-qpsk-r1/5", "n10-qpsk-r1/3", "n10-qpsk-r1/2", "n10-16qam-r1/3",
    "n10-qpsk-r3/4", "n10-16qam-r1/2", "n10-16qam-r2/3", "n10-16qam-r3/4",
    # 8..13: w data
    "qpsk-r1/5", "qpsk-r1/3", "qpsk-r1/2", "16qam-r1/3", "qpsk-r3/4", "16qam-r1/2",
    # 14..27: the movable bands' codes
    "fm-qpsk-r21", "fm-qpsk-r41", "fm-qpsk-r60", "fm-16qam-r41",
    "fm-64l-r40", "fm-64l-r50", "fm-64l-r59", "fm-64l-r67", "fm-64l-r75", "fm-64l-r80",
    "fm-256l-r67", "fm-256l-r75", "fm-256l-r80", "fm-256l-r87",
    # 28..33: polar & ACK-only
    "polar-k96-f8", "polar-k96-f4", "polar-k192-f8",
    "ack-4f", "ack-1f", "n10-ack-4f",
)

# Mode numbers: what the program, T_REPLY, T_REC_EXT and a broadcast's reports name a mode by, in every session.
# RECOMMEND_TABLE's index, then single carrier from 64, sc24 and then sc5, each by rate, and the 256-point ones after (53..63 stay free: a broadcast report holds 6 bits).
SINGLE_IDS = {64 + i: n for i, n in enumerate((
    "sc24-4-r1/12", "sc24-4-r1/6", "sc24-4-r1/4", "sc24-4-r1/3", "sc24-4-r1/2", "sc24-8-r1/2",
    "sc24-8-r2/3", "sc24-16-r2/3", "sc24-16-r3/4", "sc24-32-r3/4", "sc24-64-r3/4", "sc24-64-r5/6",
    "sc5-4-r1/5", "sc5-4-r1/3", "sc5-4-r1/2", "sc5-8-r1/2", "sc5-8-r2/3",
    "sc5-16-r2/3", "sc5-16-r3/4", "sc5-32-r3/4", "sc5-64-r3/4", "sc5-64-r5/6",
    "sc24-256-r3/4", "sc24-256-r5/6", "sc5-256-r3/4", "sc5-256-r5/6"))}

RECOMMEND_TABLE = FM_RECOMMEND if FM else HF_RECOMMEND
_REC = dict(enumerate(RECOMMEND_TABLE)) | (SINGLE_IDS if SINGLE else {})  # number -> mode
_REC_BY_NAME = {name: i for i, name in _REC.items()}
assert REC_EXT not in _REC and len(_REC_BY_NAME) == len(_REC)
assert set(_REC_BY_NAME) == SELECTABLE, set(_REC_BY_NAME) ^ SELECTABLE

# Core.recommend's 6 bits: a mode number, as in 1.0, or in a session with CAP_SINGLE on both sides the index in its cap's
# table here (docs/arq.md §4). Fixed when the session starts: no state to disagree about. The order keeps nods' +-2 steps
# where replies are nods: 1.0's CPM floor, then the slow single-carrier modes (runs/rec_order/order.py: 97.7% of nod
# turns within a step, 97.9% at best). The rest as in 1.0, the fast single-carrier modes above w48. Left out, so in
# T_REC_EXT: ack-1f, n4-ack-8f, n4-ack-2f (replies: T_REPLY's; data went in an ACK-only mode in 3 of 255,000 bursts), and at 2400 Hz n4-16qam-r1/3 (200 Hz wide, never the best there).
# The narrower caps share one, with a code for every mode either has.
_NARROW = (*range(6), *range(76, 86), 88, 89, 9, 10, 12, 14, 16, 18, *range(30, 53))
SINGLE_TABLES = {0: _NARROW, 1: _NARROW, 2: (*range(9), *range(64, 69), *range(9, 30), *range(69, 76), 86, 87, *range(30, 44), *range(45, 49), 50)} if SINGLE else {}
assert all(len(t) <= REC_EXT and set(t) < set(_REC) and len(set(t)) == len(t) for t in SINGLE_TABLES.values())


def rec_code(rec: int, cap: int, single: bool) -> int:
    """Core.recommend for mode number `rec` in a session of cap `cap` (`single`: CAP_SINGLE agreed); REC_EXT: none has
    it, so T_REC_EXT says the number."""
    table = SINGLE_TABLES.get(cap) if single else None
    if table is None:
        return min(rec, REC_EXT)
    return table.index(rec) if rec in table else REC_EXT


def rec_number(code: int, cap: int, single: bool) -> int:
    """The mode number Core.recommend's `code` stands for there (rec_code's inverse; decode() is None if no mode's)."""
    table = SINGLE_TABLES.get(cap) if single else None
    return code if table is None else table[code] if code < len(table) else REC_EXT


def encode(submode: str) -> int:
    code = _REC_BY_NAME.get(submode)
    if code is None:
        if submode not in MODES:
            raise KeyError(submode)
        raise ValueError(f"{submode}: no recommendation code on {'FM' if FM else 'HF'}")
    return code


def decode(rec: int) -> str | None:
    return _REC.get(rec)
