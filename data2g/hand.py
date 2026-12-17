"""Hand burst: the D2G net's show of hands (docs/hand-burst.md).

One 8-FSK continuous-phase burst per station, tone spacing 6.25 Hz
(Hand-50: if your rig works for FT8, it works for this), constant
envelope. 63 payload bits + CRC-16 seeded with the 8-bit request tag and
the channel (so a Hand can't answer another net's call, and a Hand sent in
the wrong channel fails rather than being credited to that channel's
owner), CRC-aided polar K=79 of E=162
(data2g.polar, as the ACK submode), a fixed interleaver (seed 0) over the
54 three-bit data symbols between two Welch Costas blocks:

    [sync 6][data 27][sync 6][data 27]   66 symbols, 10.56 s

Net control knows each Hand's slot and channel, so the decoder skips the
blind search: the sync blocks' tone shares over nominal +-0.6 s x +-5 Hz
(the response's timing margins: host latencies), the top 3 candidates each
nailed in on a T/16 x rate/16 grid before its soft bits (a quarter symbol
off costs ~0.7-1 dB at the threshold), polar list decoding, first CRC pass
wins (false decodes ~2.6e-4 per attempt measured, about 1% of 40-channel
rounds).

Channels: 40 at 60 Hz pitch centred on 1500 Hz, numbered from the centre
out (0 at 1470 Hz, 1 at 1530, 2 at 1410, ...), so a host's width keeps a
prefix of them (channels_within: 8 in 500 Hz) and a small net filled from 0
fits the narrowest filter. An answerer shifts its Hand by the cfo of net control's ref burst (HAND
SEND), which lands it in its channel as net control hears it; the +-5 Hz
search covers the rest. Ordering the channel map by SNR and leaving gaps
at jumps over 5 dB (the near-far rule) is the client's job.

FM (DATA2G_PROFILE=fm): stations that key together don't add on FM, the
receiver captures one of them, so there a channel is a time slot. Every
Hand is the same 8-FSK at 100 Bd (0.66 s, 1200-1900 Hz), channel c
starting c * SLOT_S after channel 0's slot; the CRC still binds the channel,
so a Hand that strays into a neighbour's slot fails there. slot() gives a
station's channel from its call and the round's tag, and clean_tags() the
tags under which a roster shares no slot (docs/hand-burst.md, "FM").

WIDE (HF, issue #505): the same bits, CRC and 10.56 s at 12.5 Hz spacing, for
Doppler spreads of 10 Hz and up, which 6.25 Hz tones can't survive: that
[sync 6][data 27] block four times, E = 324, in 20 channels at 120 Hz pitch (4
in 500 Hz). Better on ordinary fading too, 0.9 dB worse on noise alone. A round
is all one form; a Hand in the other form fails its CRC.

The host primitive over this: docs/arq.md §9 (HAND SEND, HAND LISTEN, the
REF and HAND lines), driven from arq.engine.Engine. Prototyped and
measured in scripts/hand_study.py (branch hand-burst-sim).

Native: native/core/hand (tests/test_native_hand.py checks parity; the
interleaver and Costas order are frozen by tools/gen_native_tables.py).
"""

import os
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np

from . import cpm, hfchannel, polar
from .codes import POLAR_DESIGN_SNR_DB, POLAR_LIST
from .config import FS, PROFILE
from .waveform import dsp

FM = PROFILE == "fm"
M, RATE = 8, 100.0 if FM else 6.25
PAYLOAD = 63  # payload bits
K = PAYLOAD + 16  # + CRC-16 (0x1021, register seeded with the request tag)
E = 162  # coded bits: rate 0.49, 54 symbols of 3 bits
SYNC = np.array(cpm.costas(M))  # Welch, order 6
BLOCK_DATA = 27  # data symbols after each sync block
BLOCK = len(SYNC) + BLOCK_DATA
N_SYM = 2 * BLOCK  # 66
LEN_S = N_SYM / RATE  # 10.56 s (FM: 0.66 s)

N_CHANNELS, PITCH, CENTER = (64, 0.0, 1550.0) if FM else (40, 60.0, 1500.0)  # HF: channel c -> CENTER -+ (30 + c // 2 * 60), even below


@dataclass(frozen=True)
class Form:
    """A Hand's waveform: `blocks` of [sync 6][data 27] at `rate` carrying
    `e` coded bits, and its channel map. Every form lasts LEN_S."""
    rate: float
    blocks: int
    e: int
    n_channels: int
    pitch: float
    exact: bool = False  # tones centred on channel_freq itself (else cpm.Grid's, moved to multiples of `rate`)

    @property
    def n_sym(self) -> int:
        return self.blocks * BLOCK

    @property
    def n_data(self) -> int:
        return self.e // 3

    @cached_property
    def sync_rows(self) -> np.ndarray:
        return (np.arange(self.blocks)[:, None] * BLOCK + np.arange(len(SYNC))).ravel()

    @cached_property
    def data_rows(self) -> np.ndarray:
        return np.setdiff1d(np.arange(self.n_sym), self.sync_rows)


NARROW = Form(RATE, 2, E, N_CHANNELS, PITCH)  # the Hand, and FM's
# The study (docs/hand-burst.md, "A wide Hand") chose it. `exact`: moved to multiples of 12.5 Hz, some neighbours'
# tones would be 12.5 Hz apart instead of the 20 it was measured with.
WIDE = Form(12.5, 4, 324, 20, 120.0, exact=True)  # HF only (form_for)
assert all(f.n_sym / f.rate == LEN_S and f.n_data == f.blocks * BLOCK_DATA for f in ((NARROW,) if FM else (NARROW, WIDE)))

SEARCH_S, SEARCH_HZ, TOP = (0.25, 0.0, 3) if FM else (0.6, 5.0, 3)
# FM's slot. SLOT_FIXED_MS of it is spoken for: the Hand, both neighbours SEARCH_S
# off, 40 ms of carrier after the audio. The rest is the next station's carrier
# coming up before its Hand (PTT_MAX_S). DATA2G_HAND_SLOT_MS lengthens the slot for
# slow radios; every station of a round must run the same. Unmeasured on air.
SLOT_FIXED_MS, SLOT_MS_MAX = 1200, 5000
SLOT_MS = int(os.environ.get("DATA2G_HAND_SLOT_MS", 1500)) if FM else 0
if FM and not SLOT_FIXED_MS <= SLOT_MS <= SLOT_MS_MAX:
    raise ValueError(f"DATA2G_HAND_SLOT_MS={SLOT_MS}: {SLOT_FIXED_MS} to {SLOT_MS_MAX}")
SLOT_S, PTT_MAX_S = (SLOT_MS / 1000, (SLOT_MS - SLOT_FIXED_MS) / 1000) if FM else (0.0, 0.0)
# A round's grids. ROUND_FULL ships. ROUND_CHEAP is what --hand-decoder cheap
# picks on a station that needs the round for about half the CPU: one fewer
# candidate (the third is a near-duplicate of the first two), a T/4 search
# step the nailing recovers, and no CFO refinement. Measured, the preset costs
# 0.2-0.4 dB: the two grids are free, the CFO refinement is what you pay for
# (docs/hand-burst.md).
ROUND_FULL = dict(top=TOP, step_div=8, nail_cfo=True)
ROUND_CHEAP = dict(top=2, step_div=4, nail_cfo=False)
ROUNDS = {"full": ROUND_FULL, "cheap": ROUND_CHEAP}
LATE_S = 0.2 if FM else 0.5  # a scheduled Hand this late past its slot still goes; later is dropped (busy)

SEARCH_SAMPLES = int(round(SEARCH_S * FS))
LEN_SAMPLES = int(round(LEN_S * FS))
WINDOW_SAMPLES = 2 * SEARCH_SAMPLES + LEN_SAMPLES  # net control's capture, +-0.6 s around the slot
SLOT_SAMPLES = FS * SLOT_MS // 1000
PTT_MAX_SAMPLES = FS * (SLOT_MS - SLOT_FIXED_MS) // 1000 if FM else 0
assert not FM or SLOT_FIXED_MS >= 1000 * (LEN_S + 2 * SEARCH_S)


def form_for(wide: bool) -> Form:
    """The round's form; ValueError for WIDE on FM."""
    if wide and FM:
        raise ValueError("no WIDE Hands on FM")
    return WIDE if wide else NARROW


def slot_offset(c: int) -> int:
    """Channel c's start after channel 0's, samples: its time slot on FM, 0 on HF."""
    return c * SLOT_SAMPLES


def slot(call: str, tag: int, m: int) -> int:
    """A station's channel in a round of m: FNV-1a of the tag byte and the
    call (as sent, SSID included, upper case), through murmur3's finalizer,
    mod m. Not a CRC: one is linear in the tag, so a pair that shared a slot
    under one tag would share it under all of them."""
    h = 0x811C9DC5
    for b in bytes([tag]) + call.strip().upper().encode("ascii"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    return (h ^ (h >> 16)) % m


def clean_tags(calls: list[str], m: int) -> list[int]:
    """The tags under which no two of `calls` share a slot in a round of m."""
    return [t for t in range(256) if len({slot(c, t, m) for c in calls}) == len(calls)]


def channel_freq(c: int, form: Form = NARROW) -> float:
    """Channel c's centre, from the centre out: even below 1500 Hz, odd above.
    FM: every channel's, its slots being in time."""
    if FM:
        return CENTER
    off = form.pitch / 2 + (c // 2) * form.pitch
    return CENTER + (off if c % 2 else -off)


def channels_within(width_hz: float, form: Form = NARROW) -> int:
    """How many channels (a prefix, 0 up) lie wholly within +-width_hz/2 of
    the centre: the Hand's 8 tones, M * rate wide, included. FM: all of them."""
    if FM:
        return N_CHANNELS
    return sum(abs(channel_freq(c, form) - CENTER) + M * form.rate / 2 <= width_hz / 2 for c in range(form.n_channels))


def crc_init(tag: int, c: int) -> int:
    """The CRC register's seed: the request tag in the high byte, the channel
    in the low one. A Hand authenticates its net and its channel without bits."""
    return (tag << 8) | c


def payload_bits(p: int) -> np.ndarray:
    """63 bits, most significant first."""
    p = int(p) & ((1 << PAYLOAD) - 1)
    return np.unpackbits(np.frombuffer(p.to_bytes(8, "big"), np.uint8))[1:]


def payload_int(bits: np.ndarray) -> int:
    return int.from_bytes(np.packbits(bits).tobytes(), "big") >> 1


def crc16(bits: np.ndarray, init: int) -> np.ndarray:
    """CRC-16/CCITT (0x1021) of a bit vector, register seeded with `init`
    (crc_init's)."""
    c = init
    for b in bits:
        fb = ((c >> 15) & 1) ^ int(b)
        c = ((c << 1) & 0xFFFF) ^ (0x1021 if fb else 0)
    return np.array([(c >> (15 - i)) & 1 for i in range(16)], np.uint8)


@lru_cache(maxsize=None)
def seed_terms(c: int) -> dict[bytes, int]:
    """Each tag's term in channel c's CRC, keyed back to its tag. The CRC is
    linear in its seed: crc16(bits, crc_init(t, c)) = crc16(bits, 0) ^
    crc16(zeros, crc_init(t, c)). So one CRC per list path, and a lookup,
    checks every tag (HAND OVERHEAR's any-tag decode). The map is one to one:
    shifting the register is invertible."""
    z = np.zeros(PAYLOAD, np.uint8)
    return {crc16(z, crc_init(t, c)).tobytes(): t for t in range(256)}


@lru_cache(maxsize=None)
def code(form: Form = NARROW) -> polar.PolarCode:
    return polar.PolarCode(K, form.e, design_snr_db=POLAR_DESIGN_SNR_DB)


@lru_cache(maxsize=None)
def interleaver(form: Form = NARROW) -> np.ndarray:
    return np.random.default_rng(0).permutation(form.e)


class _ExactGrid(cpm.Grid):
    @property
    def f0(self) -> float:
        return self.center - (self.m - 1) * self.rate / 2


@lru_cache(maxsize=None)
def grid(freq: float, form: Form = NARROW) -> cpm.Grid:
    return (_ExactGrid if form.exact else cpm.Grid)(f"hand{freq:g}", M, form.rate, center=freq)


class HandBurst:
    """Stand-in for a TxBurst in Engine.tx while a Hand is on air: the
    end-of-tx path reads .submode (the host's MODE line) and hands it to
    kiss.on_sent, whose equality test against its inflight never matches."""
    submode = "hand"


def modulate(tag: int, payload: np.ndarray, c: int, form: Form = NARROW) -> np.ndarray:
    """63 payload bits -> unit-RMS Hand audio in channel c."""
    g = grid(channel_freq(c, form), form)
    coded = code(form).encode(np.concatenate([payload, crc16(payload, crc_init(tag, c))]))[0]
    sym = np.empty(form.n_sym, int)
    sym[form.sync_rows] = np.tile(SYNC, form.blocks)
    sym[form.data_rows] = cpm.to_tones(g, coded[interleaver(form)])
    return cpm.tones(g, sym)


def tx_audio(tag: int, payload: int, channel: int, cfo: float, form: Form = NARROW) -> np.ndarray:
    """A Hand as it goes out: channel `channel`, shifted by the ref burst's
    cfo, envelope-normalised for the sound card (arq.engine._start_tx's rule)."""
    x = modulate(tag, payload_bits(payload), channel, form)
    if cfo and not FM:
        x = hfchannel.freq_shift(x, cfo)
    return x / np.max(dsp.envelope(x))


def mix(g: cpm.Grid, y: np.ndarray, cfo: float) -> np.ndarray:
    """The window mixed down once for a cfo: cpm._energies' own factor at
    absolute sample times, so its symbol bins are bit for bit what a slice of
    this gives (cpm._energies re-mixes the audio per candidate: 427 times a
    channel here, where 7 suffice)."""
    return y * np.exp(-2j * np.pi * (g.f0 + cfo) * (np.arange(len(y)) / FS))


def bins(z: np.ndarray, start: int, T: int, m: int, n_sym: int) -> np.ndarray:
    """(n_sym, m) tone energies of the symbols from `start`, out of a mixed
    window: cpm._energies' segment, zero-padded the same way past its ends."""
    seg = z[max(0, start):max(0, start + n_sym * T)]
    if start < 0:
        seg = np.concatenate([np.zeros(min(-start, n_sym * T), complex), seg])
    if len(seg) < n_sym * T:
        seg = np.pad(seg, (0, n_sym * T - len(seg)))
    return np.abs(np.fft.fft(seg.reshape(n_sym, T), axis=1)[:, :m]) ** 2


def sync_shares(z: np.ndarray, start: int, T: int, m: int, blocks: int) -> float:
    """The sync blocks' share of their own energy at `start`: the search's
    and the nailing's metric (a share, so a strong stretch of data can't
    outscore a sync block in a fade)."""
    s = 0.0
    for r0 in range(0, blocks * BLOCK, BLOCK):
        E_ = cpm._shares(bins(z, start + r0 * T, T, m, len(SYNC)))
        s += E_[np.arange(len(SYNC)), SYNC].sum()
    return s


def search(g: cpm.Grid, y: np.ndarray, nominal: int, rnd: dict = ROUND_FULL, form: Form = NARROW) -> list:
    """Top (start, cfo) candidates by the sync blocks' tone shares."""
    T = g.T
    cands = []
    for cfo in np.arange(-SEARCH_HZ, SEARCH_HZ + 1e-9, g.rate / 4):
        z = mix(g, y, cfo)
        for start in range(nominal - SEARCH_SAMPLES, nominal + SEARCH_SAMPLES + 1, T // rnd["step_div"]):
            cands.append((sync_shares(z, start, T, g.m, form.blocks), start, cfo))
    cands.sort(reverse=True)
    out = []
    for s, start, cfo in cands:  # distinct peaks: half a symbol or a quarter tone apart
        if all(abs(start - a) > T // 2 or abs(cfo - b) > g.rate / 4 + 1e-9 for a, b in out):
            out.append((start, cfo))
        if len(out) == rnd["top"]:
            break
    return out


def nail(g: cpm.Grid, y: np.ndarray, start: int, cfo: float, rnd: dict = ROUND_FULL, form: Form = NARROW):
    """A candidate -> (start, cfo, data-row energies) nailed in on T/16 x
    rate/16 steps: the search's T/8 step can land a quarter symbol off, and
    that leaks every symbol's energy across two bins: ~4 dB of the SNR
    reading, and the same leak in the soft bits, which is why nailing comes
    before the decode rather than after the CRC. Metric: the data rows'
    winning shares; the sync blocks' would do at 6 dB but picks the wrong
    quarter symbol at the -20 dB threshold (measured: 47% -> 48% decoded,
    where the data rows' give 58%). ROUND_CHEAP skips the rate/16 steps and
    nails on the search's own CFO grid."""
    T = g.T
    best = (start, cfo, None, -np.inf)
    dfs = (-g.rate / 16, 0.0, g.rate / 16) if rnd["nail_cfo"] else (0.0,)
    for df in dfs:
        z = mix(g, y, cfo + df)
        for dt in range(-(T // 2), T // 2 + 1, T // 16):
            En = bins(z, start + dt, T, g.m, form.n_sym)[form.data_rows]
            v = float(cpm._shares(En).max(axis=1).sum())
            if v > best[3]:
                best = (start + dt, cfo + df, En, v)
    return best[0], best[1], best[2]


def receive(g: cpm.Grid, y: np.ndarray, nominal: int, terms: dict[bytes, int], dec: polar.SCLDecoder,
            rnd: dict = ROUND_FULL, form: Form = NARROW):
    """The first candidate and list path whose CRC passes under one of the
    tags in `terms` (seed_terms', or a subset) -> (payload bits, snr_est dB,
    start sample, tag), or None.
    Candidates are nailed and decoded
    one at a time, as native/core/hand does: a Hand on the first candidate
    costs no further nails. The data-row energies serve twice: the soft bits,
    and the SNR (cpm.measure's scale: average power in 2500 Hz)."""
    llr = np.empty((1, form.e))
    for start, cfo in search(g, y, nominal, rnd, form):
        start, cfo, En = nail(g, y, start, cfo, rnd, form)
        llr[0, interleaver(form)] = cpm.llrs(g, En)
        bits, _ = dec.decode(llr)
        for u in bits[0]:
            tag = terms.get((crc16(u[:PAYLOAD], 0) ^ u[PAYLOAD:]).tobytes())
            if tag is not None:
                return u[:PAYLOAD], cpm.measure(g, En, form.n_data)["snr_est"], start, tag
    return None


def decode_window(y: np.ndarray, tag: int | None, channels: list[int], nominal: int, rnd: dict = ROUND_FULL,
                  form: Form = NARROW) -> list:
    """Net control's round, all of one `form`: decode every channel in the captured window.
    `nominal`: a Hand's expected start sample in y (its slot, as this host
    sent it); the search covers +-SEARCH_S of it. `tag` None: any tag
    (HAND OVERHEAR), 256 times the false passes. -> dicts with c, payload
    (63-bit int), snr (dB), dt_ms (start minus nominal), tag.

    ponytail: a full grid search per channel, ~2.4 s of CPU for 40 measured on
    a desktop (the window is mixed once per cfo, not once per candidate:
    cpm._energies re-mixes, mix()/bins() here don't). This is the reference
    the tests and studies run; a station runs native/core/hand, whose round
    is ~0.4 s on the same machine (docs/hand-burst.md, "As shipped")."""
    dec = polar.SCLDecoder(code(form), POLAR_LIST)
    out = []
    for c in channels:
        terms = seed_terms(c) if tag is None else {k: t for k, t in seed_terms(c).items() if t == tag}
        yc, at = y, nominal + slot_offset(c)
        if SLOT_SAMPLES:  # a slot's own stretch of the round's capture
            lo, hi = np.clip([at - SLOT_SAMPLES, at + 2 * SLOT_SAMPLES], 0, len(y))
            if hi <= lo:
                continue
            yc, at = y[lo:hi], at - lo
        got = receive(grid(channel_freq(c, form), form), yc, at, terms, dec, rnd, form)
        if got is not None:
            bits, snr, start, t = got
            out.append(dict(c=c, payload=payload_int(bits), snr=float(snr),
                            dt_ms=1000.0 * (start - at) / FS, tag=t))
    return out
