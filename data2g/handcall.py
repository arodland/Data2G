"""Hand call: the burst that opens a show of hands (issue #504, docs/arq.md §9).

A floor head (data2g.front: FLOOR and the floor header) naming MODE_CALL, then
63 payload bits and a CRC-16 on c16r25's tones:

    [FLOOR 16][header 24][payload]                                NORMAL, FAST
    [FLOOR 16][header 24][payload 22][FLOOR_MID 16][header 24][payload 59]  DUP

Three forms, which the header tells apart (n_data is the payload's format, dup
the second head), so a listener needs no setting. 10% failure, dB in 2500 Hz,
awgn / mpg / mpp / mpd (scripts/handcall_study.py reach, streamed, 300 trials a
point, seeds 14000..14299; docs/hand-burst.md):

    FAST    162 coded bits  3.24 s  -13.9 / -5.5 /  -9.2 /  -9.5
    NORMAL  324             4.84 s  -15.4 / -6.3 / -11.4 / -12.4
    DUP     324             6.44 s  -15.9 / -9.6 / -13.5 / -13.3

The code is the Hand's: CRC-16 (0x1021) and a polar K=79, list decoded, over E
= 324 or the Hand's own 162. The head gives the timing and CFO, so nothing is
searched, and its known tones anchor the coherent metric (cpm.coh_metric).

Payload, 63 bits, most significant first:

    call 28 | tag 8 | delay 5 (0.5 s steps) | channels 6 | client 16

channels: 1 to 40 of today's Hand, or 40 + n for n (1 to 20) WIDE ones (#505).
call: a standard callsign as a number below STANDARD_CALLS, any other as
HASH_BASE plus the top 22 bits of its SHA-256 (Ragtime's packing of a Hand's
callsign, its docs/PROTOCOL.md "What a Hand says"). client is the client's
own. What no sender packs (a delay under DELAY_MIN_S, 0 or over 60 channels, a
call between the two ranges) is a false decode.

HF only: FM has no fronts. Older hosts read MODE_CALL as a reserved mode and
hold BUSY by energy. Native: native/core/hand/handcall (tests/test_handcall.py).
"""

import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import cpm, front, hand, polar
from .codes import POLAR_DESIGN_SNR_DB, POLAR_LIST
from .waveform import dsp

GRID = front.FLOOR_GRID
FORMS = {"FAST": (1, False), "NORMAL": (0, False), "DUP": (0, True)}  # the host's word -> (format, second head)
CODED = (324, 162)  # coded bits per format (front.CALL_SYMS' symbols hold them, zeros after)
CRC_SEED = 0xCA11
SPEC = cpm.CpmSpec("hand-call", GRID.name, -1, "polar", hand.K, CODED[0])  # what a lock names

DELAY_STEP_S, DELAY_MIN_S, DELAY_MAX_S = 0.5, 1.0, 15.5  # min: HAND LISTEN's (engine.HAND_MIN_D_S)
MAX_CHANNELS = 40
MAX_WIDE = 20  # WIDE channels, sent as MAX_CHANNELS + n
CLIENT_MAX = 0xFFFF
STANDARD_CALLS = 37 * 36 * 10 * 27 ** 3
HASH_BITS = 22
HASH_BASE = (1 << 28) - (1 << HASH_BITS)
_FIRST = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_SUFFIX = " ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# --- payload --------------------------------------------------------------------------------------------------------

def _standard(call: str) -> int | None:
    """A standard call's number: one or two letters or digits, a digit, one to three letters."""
    if not re.fullmatch(r"[A-Z0-9]{1,2}[0-9][A-Z]{1,3}", call, re.ASCII):
        return None
    s = (call if call[2].isdigit() else " " + call).ljust(6)
    n = (_FIRST.index(s[0]) * 36 + _FIRST.index(s[1]) - 1) * 10 + int(s[2])
    for c in s[3:]:
        n = n * 27 + _SUFFIX.index(c)
    return n


def pack_call(call: str) -> int:
    """A callsign -> its 28 bits. ValueError for an empty one or one with anything but A-Z, 0-9, / and -."""
    call = call.strip().upper()
    if not re.fullmatch(r"[A-Z0-9/-]+", call):
        raise ValueError(f"callsign {call!r}")
    if (n := _standard(call)) is not None:
        return n
    return HASH_BASE + (int.from_bytes(hashlib.sha256(call.encode("ascii")).digest()[:4], "big") >> (32 - HASH_BITS))


def unpack_call(n: int) -> str | None:
    """28 bits -> the callsign, "#" and the hash in hex for one that isn't standard, None for a number no call has."""
    if n >= HASH_BASE:
        return f"#{n - HASH_BASE:06x}"
    if n >= STANDARD_CALLS:
        return None
    v, s = n, ""
    for _ in range(3):
        v, d = divmod(v, 27)
        s = _SUFFIX[d] + s
    v, d = divmod(v, 10)
    call = (_FIRST[v // 36] + _FIRST[v % 36 + 1] + str(d) + s).strip()
    return call if _standard(call) == n else None  # (the one way of writing each call)


@dataclass(frozen=True)
class Call:
    call: str  # as unpack_call gives it
    tag: int
    delay_s: float
    channels: int
    client: int
    wide: bool = False  # `channels` are WIDE ones


def pack(call: str, tag: int, delay_s: float, channels: int, client: int, wide: bool = False) -> int:
    """-> the 63 bits; the delay to the nearest DELAY_STEP_S. ValueError for anything out of range."""
    if not 0 <= tag <= 255 or not 1 <= channels <= (MAX_WIDE if wide else MAX_CHANNELS) or not 0 <= client <= CLIENT_MAX:
        raise ValueError("bad tag, channels or client bits")
    if not DELAY_MIN_S <= delay_s <= DELAY_MAX_S:
        raise ValueError("bad delay")
    return (pack_call(call) << 35 | tag << 27 | round(delay_s / DELAY_STEP_S) << 22 | (channels + MAX_CHANNELS * wide) << 16 | client)


def unpack(p: int) -> Call | None:
    """63 bits -> the call, None if no sender packs them."""
    call, delay, channels = unpack_call(p >> 35), (p >> 22 & 31) * DELAY_STEP_S, p >> 16 & 63
    if call is None or delay < DELAY_MIN_S or not 1 <= channels <= MAX_CHANNELS + MAX_WIDE:
        return None
    wide = channels > MAX_CHANNELS
    return Call(call, p >> 27 & 255, delay, channels - MAX_CHANNELS * wide, p & 0xFFFF, wide)


# --- the burst ------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def code(fmt: int) -> polar.PolarCode:
    return polar.PolarCode(hand.K, CODED[fmt], design_snr_db=POLAR_DESIGN_SNR_DB)


@lru_cache(maxsize=None)
def decoder(fmt: int) -> polar.SCLDecoder:
    return polar.SCLDecoder(code(fmt), POLAR_LIST)


@lru_cache(maxsize=None)
def interleaver(fmt: int) -> np.ndarray:
    """Coded bit sent at each place (format 1: the Hand's). Native: generated/hand.cpp."""
    return np.random.default_rng(0).permutation(CODED[fmt])


def rows(fmt: int, dup: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the known symbols' rows, their tones, the payload's rows), from the burst's start."""
    h = front.FloorHeader(front.MODE_CALL, fmt, dup)
    kr, kt = np.arange(front.floor_head_samples() // GRID.T), front.floor_head_symbols(h)
    if dup:
        first, k = front.floor_copy_rows(GRID.name)
        kr = np.concatenate([kr, len(kr) + first + np.arange(k)])
        kt = np.concatenate([kt, front.floor_copy_symbols(h)])
    return kr, kt, np.setdiff1d(np.arange(len(kr) + front.CALL_SYMS[fmt]), kr)


def symbols(payload: int, form: str) -> np.ndarray:
    """The burst's tones."""
    fmt, dup = FORMS[form]
    bits = hand.payload_bits(payload)
    coded = code(fmt).encode(np.concatenate([bits, hand.crc16(bits, CRC_SEED)]))[0][interleaver(fmt)]
    kr, kt, dr = rows(fmt, dup)
    sym = np.empty(len(kr) + len(dr), int)
    sym[kr] = kt
    sym[dr] = cpm.to_tones(GRID, np.pad(coded, (0, len(dr) * GRID.bits - len(coded))))
    return sym


def tx_audio(payload: int, form: str, cap: int = 0) -> np.ndarray:
    """The burst for the sound card, filtered for bandwidth cap `cap` as c16r25's bursts are; envelope peak 1."""
    x = cpm.bandpass(GRID, cpm.tones(GRID, symbols(payload, form), cpm.tx_filter(GRID.name, cap).glide), cap,
                     by_input=True)
    return x / np.max(dsp.envelope(x))


@dataclass(eq=False)
class CallBurst:
    """A Hand call among the bursts one PTT sends (arq.engine): no slots, no session."""
    payload: int
    form: str
    cap: int = 0
    submode: str = SPEC.name
    slots: list = field(default_factory=list)
    burst_seq: int = 0


def receive(x: np.ndarray, lock: dict) -> dict | None:
    """front.floor_lock's lock on a call, the burst whole in x -> {"payload", "snr_est"}, or None (no list path
    passes the CRC)."""
    fmt, (kr, kt, dr) = lock["call"], rows(lock["call"], lock["dup"])
    n, s0 = len(kr) + len(dr), lock["start"] - front.floor_head_samples()
    E = cpm._energies(GRID, x, s0, n, lock["cfo"])
    M = cpm.tone_metric(GRID, E, "ctl")  # the payload's tones as the square law reads them, the known ones certain
    P = np.exp(M - M.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    P[kr] = 0.0
    P[kr, kt] = 1.0
    L = cpm.bit_llrs(GRID, cpm.coh_metric(cpm.bins(GRID, x, s0, n, lock["cfo"]), P, cpm.COH_W, cpm._n0(E))[dr])
    llr = np.empty((1, CODED[fmt]))
    llr[0, interleaver(fmt)] = L[:CODED[fmt]]
    for u in decoder(fmt).decode(llr)[0][0]:
        if (hand.crc16(u[:hand.PAYLOAD], CRC_SEED) == u[hand.PAYLOAD:]).all():
            return dict(payload=hand.payload_int(u[:hand.PAYLOAD]),
                        snr_est=float(cpm.measure(GRID, E[dr], len(dr))["snr_est"]))
    return None
