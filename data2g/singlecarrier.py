"""Single-carrier modes (issues #555 and #609, docs/single-carrier-study.md): the burst body, its transmitter and its
turbo receiver (native/core/singlecarrier is its port). modem.modulate, receiver.receive_any and
modem.decode_received know MODES, receiver.Receiver if its Accept.single_s asks for them, and the ARQ the 2400 Hz ones
(arq.modes.SINGLE, docs/arq.md §8), in a station that has them on (arq.engine.Engine.set_single) with a peer that has
them on too.

Why: at the top an OFDM burst spends a third of its air on prefix and pilots and 6-7 dB of the transmitter's
peak power on its envelope. A single carrier in 2800 Hz (2400) sends 2190 (1870) data symbols/s where w48 sends 1670 cells/s, 2-3.7
dB peak over average. What it loses, multipath, the receiver has to win back by iterating; that is what costs CPU.

On air, after a front of the band's own (BANDS: 2500 symbols/s in 2800 Hz or 2133 in 2400), symbols through a
root-raised-cosine pulse:

    word | header | word | ND data | word | ND data | ... | word        (the last data block is short)

`word` is NU known constant-modulus symbols. Data are the burst's codewords, their symbols dealt round-robin
(deal), so each sees the whole burst, twice over in a mode that sends it in two copies (repeat). The header (HDR
symbols: mode, codewords, version) is one of 2^HDR_BITS known sequences, sent again after COPY_AT blocks with its sign turned,
so that a search which missed the opening knows it for what it is (read_header). The envelope
is then clipped and filtered PASSES times.

Receiver (Rx): audio to complex baseband at two samples a symbol, then in turn
  - the channel (estimate): taps half a symbol apart, each a Gaussian process in time with the burst's Doppler
    spread and its own power, found by EM (sparse Bayesian learning: a delay with no path is pruned). From the known
    words first, then from every symbol as the decoder believes it;
  - the symbols (equalize): each block's LMMSE estimate through the time-varying channel, given what the last pass
    believed (interference cancelled softly). The words separate the blocks and make each a cyclic frame, for FFTs;
  - the bits (constellation demapping with the decoder's extrinsic LLRs, then LDPC),
until every codeword converges or the passes or the time run out. The first pass is made while the burst arrives (Turbo). The clipper's distortion counts as noise (rebuilding it from
the believed symbols and cancelling it gained nothing).
"""

import hashlib
import math
import os
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import fft, signal

from . import codes, config, constellation
from .config import FS

HF = config.PROFILE == "hf"  # FM has no single carrier
# Whether an Engine or Session has them on unless told (set_single; the apps tell it, on by default): off. Studies: DATA2G_SINGLE_CARRIER=1
DEFAULT_ON = HF and os.environ.get("DATA2G_SINGLE_CARRIER", "0") == "1"


OS = 2  # receiver samples a symbol
# The 2400 and 2800 Hz bands' lengths, Band's defaults
NU, ND = 32, 224  # known word, data block: symbols (s28: 102.4 ms a pair)
HDR = 96  # the header's QPSK symbols (s28: 38.4 ms)
COPY_AT = 8  # data blocks before the header's second copy (0.9 s on), in bursts that have more
SPAN = 24  # the pulse, symbols either side
CLIP_TAPS = 201  # as config.TX_FILTER_TAPS
SEG = 64  # receiver samples (32 symbols, 12.8 ms) the channel is constant over in its estimate

EARLY, LATE = 40, 56  # delays searched, receiver samples (s28: 0.2 ms) either side of the lock, which may be on the late
# path: -8..11.2 ms
LOOK = (40, 90)  # delays the header is looked for at, receiver samples before and after where the front says: -8..18 ms
RX_MARGIN_HZ = 200.0  # the receive filter past the band, either side
PAD = 80  # receiver samples Rx takes either side of its symbols

# The first look, as the burst arrives: at CHUNK data blocks (s28: 0.8 s) at a time, their channel from the words as many blocks
# before them to AHEAD blocks after
CHUNK, AHEAD = 8, 1
# A burst without its front (find_words): the CFOs looked at about the one given (s24's pair repeats every 16.7 Hz), Hz; receiver
# samples either side of the pair's best place that its other paths may be at, 5 ms; the least of pair_scores, two strongest paths together
PAIR_CFO_HZ, PAIR_NEAR, PAIR_MIN = (-8.0, -4.0, 0.0, 4.0, 8.0), (22, 23), 0.25
# ... where no CFO is given (a monitor, outside any session of its own): the CFOs it is looked for about, Hz, over front.REACH_HZ. A band's
# pair_cfo cover a whole turn of its pair, so only the word's own length limits the step: 12 Hz off costs it 0.7 dB (s5's, 18 ms)
WIDE_STEP_HZ = 24.0
WIDE_CFO_HZ = tuple(WIDE_STEP_HZ * k for k in range(-6, 7))


@dataclass(frozen=True)
class Band:
    """What a mode's symbols go out as, their layout, and what the receiver's lengths are in symbols of this rate."""

    name: str
    front: int  # its front.FAMILY pattern, one that 1.0 reserved: other stations hear an unknown front
    rolloff: float
    fc: float  # Hz
    up: int  # samples a symbol at FS: up / down
    down: int
    resample: tuple[int, int]  # FS -> OS samples a symbol
    # its lengths: the constants of these names say what each is
    nu: int = NU
    nd: int = ND
    hdr: int = HDR
    copy_at: int = COPY_AT
    span: int = SPAN
    word: tuple = ()  # the known word's phases, turns; (): WORD_PHASES
    clip_taps: int = CLIP_TAPS
    margin: float = RX_MARGIN_HZ
    seg: int = SEG
    early: int = EARLY
    late: int = LATE
    look: tuple[int, int] = LOOK
    pad: int = PAD
    chunk: int = CHUNK
    guard: int = 0  # Rx.equalize's frame: this much past a data block, symbols; 0: the word after it
    around: int = 6  # receiver samples past the first and last delay with energy that the channel's taps reach
    skirts: bool = False  # the noise is at least what the receive filter passes beside the band (Rx._skirts)
    hdr_cfo: tuple = (0.0,)  # Hz about the front's CFO that the header is read at

    pair_cfo: tuple = PAIR_CFO_HZ
    pair_near: tuple[int, int] = PAIR_NEAR
    pair_min: float = PAIR_MIN
    pair_whole: bool = False  # pair_scores: both words as one, their turn between them allowed for
    pair_hdr: float = 0.25  # the least of the header's score, the opening words' found
    pair_like: float = 0.5  # the least of the header's score against the words'
    pair_tries: int = 3  # places tried
    pair_wide: float = 2 * WIDE_STEP_HZ  # Hz from the best of WIDE_CFO_HZ that the CFO may be: s24's word scores alike over +-1 step

    @property
    def copy(self) -> int:
        """Symbols from the header's first copy's leading word to its second's."""
        return self.pair + self.copy_at * (self.nu + self.nd)

    @property
    def rate(self) -> float:
        """Symbols/s."""
        return FS * self.down / self.up

    @property
    def width(self) -> float:
        """Hz, all of it: the pulse ends there."""
        return self.rate * (1 + self.rolloff)

    @property
    def rx_cut(self) -> float:
        """Hz: the receive filter's half width."""
        return self.width / 2 + self.margin

    @property
    def density(self) -> float:
        """The noise the receive filter passes is white over 2 rx_cut, not over the sample rate the estimators take it
        to be white over: its density is this much more than its power says."""
        return OS * self.rate / (2 * self.rx_cut)

    @property
    def frame(self) -> int:
        """Symbols the equalizer takes a data block in."""
        return self.nd + (self.guard or self.nu)

    @property
    def pair(self) -> int:
        """Symbols from the opening word to its repeat. The later words are nu + nd apart, so no two of them pass for these."""
        return self.nu + self.hdr

    def samples(self, n: float) -> int:
        """n symbols at FS."""
        return round(n * self.up / self.down)


BANDS = {b.name: b for b in (
    Band("s28", 4, 0.12, 1525.0, 16, 5, (5, 8)),  # 2500 Bd, 125..2925 Hz: FCC's 2800 Hz, on w48's centre
    Band("s24", 5, 0.125, 1500.0, 15, 4, (8, 15)),  # 2133 Bd, 300..2700 Hz: what an SSB filter passes
)}
# 500 Hz (docs/single-carrier-500hz-study.md)
BANDS["s5"] = Band("s5", 6, 0.125, 1500.0, 18, 1, (1, 9),  # 444.4 Bd, 1250..1750 Hz
                   nu=8, nd=40, hdr=96, copy_at=11, span=16, clip_taps=961, margin=60.0, seg=16, early=12, late=16, look=(12, 20),
                   pad=48, chunk=11, guard=32, around=3, skirts=True, hdr_cfo=(-4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5),
                   pair_cfo=tuple(range(-6, 7)), pair_near=(5, 6), pair_min=0.4, pair_whole=True, pair_like=0.3, pair_tries=10, pair_hdr=0.3, pair_wide=WIDE_STEP_HZ,
                   word=(0.2816, 0.0332, 0.922, 0.1393, 0.2749, 0.1243, 0.4856, 0.8929))
BY_FRONT = {b.front: b for b in BANDS.values()}
assert all(b.up * b.resample[0] == OS * b.down * b.resample[1] for b in BANDS.values())
MODE_BITS, COUNT_BITS, VERSION_BITS = 5, 6, 2
HDR_BITS = MODE_BITS + COUNT_BITS + VERSION_BITS
VERSION = 0
PASSES = 12  # clip and filter


@dataclass(frozen=True)
class Spec:
    """A mode, with what codes, modem and the studies read of a config.SubmodeSpec."""

    index: int  # in the header
    name: str
    constellation: str  # learned through this clipper (scripts/single_carrier_constellation.py)
    k: int  # info bits a codeword, CRC included
    headroom: float  # clip threshold over the unclipped power, dB: learned with the points, 64-r5/6's swept (the study's end)
    # The clipper's filter regrows the envelope this far past the threshold, dB: the 10th percentile over bursts, as
    # config.tx_regrowth_db's (scripts/single_carrier_study.py levels)
    regrowth: float
    coded_bits: int = 3840  # w48-16qam's code length: its LDPC codes serve
    code: str = "ldpc"
    family: str = "single"
    band: str = "s28"  # BANDS; config.BANDS has none of them
    frames_per_cw: int = 0  # not in OFDM frames
    copies: int = 1  # of each codeword's bits in the burst

    @property
    def bits_per_cu(self) -> int:
        return constellation.bits_per_symbol(constellation.load(self.constellation))

    @property
    def sent_bits(self) -> int:
        """A codeword's bits on air."""
        return self.copies * self.coded_bits

    @property
    def air(self) -> Band:
        return BANDS[self.band]


MAX_CODEWORDS = 1 << COUNT_BITS
# Name, constellation, k, coded bits, headroom, regrowth in each band that has the mode, copies. The header's mode is the
# place here. A 2800 Hz mode is here if it beats all the narrower ones by 1 dB on some channel, averaged over the rates it
# is used at (docs/single-carrier-study.md).
_MODES = (
    ("4-r1/12", "gray-qam4", 480, 2880, -3.0, {"s24": 0.19}, 2),
    ("4-r1/6", "gray-qam4", 480, 2880, -3.0, {"s24": 0.19}),
    ("4-r1/4", "gray-qam4", 960, 3840, -3.0, {"s24": 0.19}),
    ("4-r1/3", "gray-qam4", 1280, 3840, -3.0, {"s24": 0.19}),
    ("4-r1/2", "gray-qam4", 1920, 3840, -3.0, {"s24": 0.19}),
    ("8-r1/2", "c8-psk", 1920, 3840, -1.5, {"s24": 0.18}),
    ("8-r2/3", "c8-psk", 2560, 3840, 0.0, {"s28": 0.1, "s24": 0.18}),
    ("16-r2/3", "c16-sc-r23", 2560, 3840, 1.0, {"s28": 0.08, "s24": 0.15}),
    ("16-r3/4", "c16-sc-r34", 2880, 3840, 1.5, {"s24": 0.14}),
    ("32-r3/4", "c32-sc-r34", 2880, 3840, 2.6, {"s28": 0.06, "s24": 0.12}),
    ("64-r3/4", "c64-sc-r34", 2880, 3840, 3.3, {"s24": 0.11}),
    ("64-r5/6", "c64-sc-r34", 3200, 3840, 4.0, {"s28": 0.04, "s24": 0.09}),
    ("256-r3/4", "c256-sc-r34", 2880, 3840, 4.5, {"s24": 0.08}),
    ("256-r5/6", "c256-sc-r56", 3200, 3840, 4.9, {"s24": 0.07}),
)
_MODES_500 = (
    ("4-r1/5", "gray-qam4", 200, 1000, -3.0, 0.27),
    ("4-r1/3", "gray-qam4", 336, 1000, -3.0, 0.27),
    ("4-r1/2", "gray-qam4", 496, 1000, -3.0, 0.27),
    ("8-r1/2", "c8-psk", 720, 1440, -1.5, 0.27),
    ("8-r2/3", "c8-psk", 1000, 1500, 0.0, 0.26),
    ("16-r2/3", "c16-sc-r23", 1336, 2000, 1.0, 0.23),
    ("16-r3/4", "c16-sc-r34", 1504, 2000, 1.5, 0.22),
    ("32-r3/4", "c32-sc-r34", 1880, 2500, 2.6, 0.2),
    ("64-r3/4", "c64-sc-r34", 2256, 3000, 3.3, 0.19),
    ("64-r5/6", "c64-sc-r34", 2504, 3000, 4.0, 0.19),
    ("256-r3/4", "c256-sc-r34", 2256, 3000, 4.5, 0.19),
    ("256-r5/6", "c256-sc-r56", 2504, 3000, 4.9, 0.16),
)
MODES = {s.name: s for band, prefix in (("s28", "sc28-"), ("s24", "sc24-"))
         for i, (name, points, k, n, headroom, regrowth, *copies) in enumerate(_MODES)
         if band in regrowth
         for s in [Spec(i, prefix + name, points, k, headroom, regrowth[band], n, band=band, copies=(copies or [1])[0])]}
MODES |= {"sc5-" + name: Spec(i, "sc5-" + name, points, k, headroom, regrowth, n, band="s5")
          for i, (name, points, k, n, headroom, regrowth) in enumerate(_MODES_500)}


@lru_cache(maxsize=None)
def header_words(hdr: int = HDR) -> np.ndarray:
    """(2^HDR_BITS, hdr) every header's symbols, by its value (header_value): a random linear code on the data's QPSK. Drawn from
    SHAKE-256, so it is the same everywhere."""
    seed = np.frombuffer(hashlib.shake_256(b"data2g single-carrier header").digest(HDR_BITS * hdr * 2 // 8), np.uint8)
    G = np.unpackbits(seed).reshape(HDR_BITS, 2 * hdr)
    bits = ((np.arange(1 << HDR_BITS)[:, None] >> np.arange(HDR_BITS)) & 1) @ G % 2
    return constellation.load("gray-qam4")[2 * bits[:, ::2] + bits[:, 1::2]]


def header_value(spec: Spec, n_cw: int) -> int:
    return (VERSION << MODE_BITS | spec.index) << COUNT_BITS | n_cw - 1


def header_of(v: int, band: str) -> tuple[Spec, int] | None:
    """A header's (mode, codewords); None: one this version does not send."""
    spec = _BY_INDEX.get((band, v >> COUNT_BITS))  # (the version is 0)
    return None if spec is None else (spec, (v & MAX_CODEWORDS - 1) + 1)


_BY_INDEX = {(s.band, s.index): s for s in MODES.values()}


def _rrc(t: np.ndarray, a: float, span: int = SPAN) -> np.ndarray:
    """Root-raised-cosine pulse at t symbols, unit energy, tapered to its ends."""
    t = np.asarray(t, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (np.sin(np.pi * t * (1 - a)) + 4 * a * t * np.cos(np.pi * t * (1 + a))) / (np.pi * t * (1 - (4 * a * t) ** 2))
    p = np.where(np.abs(t) < 1e-9, 1 - a + 4 * a / np.pi, p)
    edge = np.abs(np.abs(t) - 1 / (4 * a)) < 1e-9
    p = np.where(edge, a / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / 4 / a) + (1 - 2 / np.pi) * np.cos(np.pi / 4 / a)), p)
    return p * np.where(np.abs(t) <= span, np.cos(np.pi * t / (2 * (span + 1))), 0)


# The known word's phases, turns: one amplitude, aperiodic autocorrelation at most 1.15 of 32 off its peak (a
# Zadoff-Chu word's lobes, -13 dB, read as late paths), 1.8 dB peak through the pulse (scripts/single_carrier_word.py)
WORD_PHASES = (0.8466, 0.127, 0.6377, 0.9723, 0.383, 0.7873, 0.0739, 0.183, 0.2886, 0.7238, 0.9928, 0.0961, 0.2367, 0.3681,
               0.267, 0.4264, 0.2086, 0.8607, 0.9583, 0.9172, 0.9586, 0.684, 0.2326, 0.8209, 0.4169, 0.0415, 0.7181, 0.5362,
               0.418, 0.1988, 0.9362, 0.6876)


@lru_cache(maxsize=None)
def word(band: Band | None = None) -> np.ndarray:
    return np.exp(2j * np.pi * np.array(band and band.word or WORD_PHASES))


# --- layout ---------------------------------------------------------------------------

def layout(n_data: int, band: Band = BANDS["s24"]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(is_data (n_sym,) bool, starts of the data blocks, starts of the header's copies) for a burst of n_data data
    symbols. All that is neither data nor header is words."""
    NU, ND, HDR = band.nu, band.nd, band.hdr
    lens = [ND] * (n_data // ND) + ([n_data % ND] if n_data % ND else [])
    is_data, starts, heads = [np.zeros(2 * NU + HDR, bool)], [], [NU]
    at = 2 * NU + HDR
    for i, n in enumerate(lens):
        if i == band.copy_at:
            heads.append(at)
            is_data.append(np.zeros(HDR + NU, bool))
            at += HDR + NU
        starts.append(at)
        is_data += [np.ones(n, bool), np.zeros(NU, bool)]
        at += n + NU
    return np.concatenate(is_data), np.array(starts), np.array(heads)


def known_symbols(spec, n_cw: int) -> np.ndarray:
    """(n_sym,) the burst's words and headers, 0 where its data go."""
    band = spec.air
    is_data, _, heads = layout(n_data(spec, n_cw), band)
    a = np.zeros(len(is_data), complex)
    rest = ~is_data
    for h in heads:
        a[h : h + band.hdr] = header_words(band.hdr)[header_value(spec, n_cw)] * (1 if h == heads[0] else -1)
        rest[h : h + band.hdr] = False
    a[rest] = np.tile(word(band), rest.sum() // band.nu)
    return a


def n_data(spec, n_cw: int) -> int:
    return n_cw * spec.sent_bits // spec.bits_per_cu


def body_samples(spec, n_cw: int) -> int:
    """At FS, the pulse's tails included (they reach SPAN symbols past either end)."""
    return -(-(len(layout(n_data(spec, n_cw), spec.air)[0]) + 2 * spec.air.span) * spec.air.up // spec.air.down)


def deal(spec, n_cw: int) -> np.ndarray:
    """Which of the codewords' symbols, end to end, each data symbol of the burst is: round-robin (codes.spread)."""
    return np.arange(n_data(spec, n_cw)).reshape(n_cw, -1).T.reshape(-1)


def spread(bits: np.ndarray, spec) -> np.ndarray:
    """(n_cw, sent_bits) -> burst order."""
    return bits.reshape(-1, spec.bits_per_cu)[deal(spec, len(bits))].reshape(-1)


def despread(x: np.ndarray, spec, n_cw: int) -> np.ndarray:
    """spread's inverse, on bits or their LLRs."""
    out = np.empty((x.size // spec.bits_per_cu, spec.bits_per_cu), x.dtype)
    out[deal(spec, n_cw)] = x.reshape(out.shape)
    return out.reshape(n_cw, -1)


def repeat(coded: np.ndarray, copies: int) -> np.ndarray:
    """(n_cw, bits) -> (n_cw, copies * bits). spread lays a codeword's bits over the burst in order, so
    the copies are 1 / copies of it apart; each is a bit on from the last, to share its symbols otherwise."""
    return np.concatenate([np.roll(coded, i, 1) for i in range(copies)], 1)


def gather(sent: np.ndarray, copies: int) -> np.ndarray:
    """repeat's bits' LLRs -> each bit's, its copies' summed."""
    return sum(np.roll(c, -i, 1) for i, c in enumerate(np.split(sent, copies, 1)))


# --- transmit -------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _tx_pulse(band: Band) -> np.ndarray:
    return _rrc(np.arange(-band.span * band.up, band.span * band.up + 1) / band.up, band.rolloff, band.span)


@lru_cache(maxsize=None)
def _clip_fir(band: Band) -> np.ndarray:
    return signal.firwin(band.clip_taps, band.width / 2, fs=FS)


def shape(a: np.ndarray, headroom: float, band: Band, passes: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Symbols -> (the burst's complex envelope at FS, clipped; the same unclipped). Sample 0 is SPAN symbols
    before the first; unit symbols give unit power. The clip threshold is `headroom` dB over that power."""
    x0 = signal.upfirdn(_tx_pulse(band), a, band.up, band.down)
    x, top = x0, 10 ** (headroom / 20)
    for _ in range(PASSES if passes is None else passes):
        m = np.abs(x)
        if m.max() <= top:
            break
        x = signal.oaconvolve(x * np.minimum(1, top / np.maximum(m, 1e-9)), _clip_fir(band), mode="same")
    return x, x0


def symbols(bits: np.ndarray, spec) -> np.ndarray:
    """Coded bits in burst order -> the burst's symbols, words included."""
    n_cw = len(bits) // spec.sent_bits
    a = known_symbols(spec, n_cw)
    a[layout(n_data(spec, n_cw), spec.air)[0]] = constellation.modulate(bits, constellation.load(spec.constellation))
    return a


def body(bits: np.ndarray, spec) -> np.ndarray:
    """Coded bits in burst order -> real audio, unit power before the clipper."""
    x = shape(symbols(bits, spec), spec.headroom, spec.air)[0]
    y = np.sqrt(2) * np.real(x * np.exp(2j * np.pi * ((spec.air.fc * np.arange(len(x)) / FS) % 1)))
    return np.pad(y, (0, body_samples(spec, len(bits) // spec.sent_bits) - len(y)))


def modulate(payloads: list[bytes], spec: Spec, rvs=None) -> np.ndarray:
    """Codeword payloads -> modulate_coded's audio. rvs: modem.modulate's."""
    rvs = [0] * len(payloads) if rvs is None else rvs
    return modulate_coded(np.stack([codes.encode(spec, p, rv, index=i) for i, (p, rv) in enumerate(zip(payloads, rvs))]), spec)


def modulate_coded(coded: np.ndarray, spec: Spec, with_front: bool = True) -> np.ndarray:
    """(n_cw, coded_bits) -> the burst's audio, front (unless not with_front) and head included, in modem.modulate's
    units: its envelope reaches full_level."""
    from . import front

    if not 1 <= len(coded) <= MAX_CODEWORDS:
        raise ValueError(f"1..{MAX_CODEWORDS} codewords per burst, got {len(coded)}")
    tones = front.tones_ahead(front.OFDM_GRID, front.FAMILY[spec.air.front], full_level(spec))
    return np.concatenate([tones[: None if with_front else 0], body(spread(repeat(coded, spec.copies), spec), spec), np.zeros(config.LEADOUT_SAMPLES)])


def full_level(spec: Spec) -> float:
    """The envelope level that goes out at full scale (modem.full_level)."""
    from .waveform import dsp

    return dsp.clip_level(spec.headroom + spec.regrowth)


# The modes that go without their front in a session whose receiver allows it (arq.frames.CAP_NOFRONT): the opening words
# find them nearly as surely (docs/single-carrier-study.md, `scripts/single_carrier_frontless.py`). Not the two slowest of a band, which
# are used where the words miss 4 to 19% (scripts/single_carrier_combine.py).
FRONTLESS = frozenset(n for n, s in MODES.items() if s.index >= 2)


def burst_seconds(spec: Spec, n_cw: int, with_front: bool = True) -> float:
    from . import front

    return (front.ofdm_samples() * with_front + body_samples(spec, n_cw) + config.LEADOUT_SAMPLES) / FS


# --- receive --------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _rx_fir(band: Band) -> np.ndarray:
    return signal.firwin(1601, band.rx_cut, fs=FS * band.resample[0], window=("kaiser", 7.0))


def _resample(x: np.ndarray, band: Band) -> np.ndarray:
    return signal.resample_poly(x, *band.resample, window=_rx_fir(band))


@lru_cache(maxsize=None)
def _rx_pulse(band: Band) -> np.ndarray:
    return _rrc(np.arange(-band.span * OS, band.span * OS + 1) / OS, band.rolloff, band.span)


SPREADS = (0.15, 0.5, 1.2, 2.5, 5.0, 10.0)  # Hz, the Doppler spreads weighed against each other
CG_STEPS, CG_TOL = 12, 1e-5  # _fit's solver: steps at most, the squared error it stops at against the whole
WORD_EM, EM = 1, 2  # EM steps: from the words, from the symbols
BASIS_MIN, BASIS_RATE = 16, 6  # _basis: places in time at least, and more per Hz of spread and second
HDR_MIN = 0.12  # least share of the audio's energy in the header read
# ... that needs no second copy. One copy of noise or of OFDM data reached 0.23 (1290 looks), and 432 bursts at their modes'
# limits read right or not at all (runs/single-carrier/lock.py, seeds 830000)
HDR_SURE = 0.3
WORDS_MIN = 3.0  # Rx.words under it: nothing of the burst there. Those bursts: 0.1% under 3.1; noise: half under 1.8
PRUNE_DB = -38.0  # a tap this far under the strongest is dropped
SKIRT_HZ = (12.0, 15.0)  # Rx._skirts: kept clear of the band's edge and of the receive filter's
V_MIN = 1e-4  # a sure symbol's variance
N0_STEPS = (0.4, 0.63, 1, 1.6, 2.5)  # noise levels tried about the best of a coarse search


def _corr(dt: np.ndarray, spread: float) -> np.ndarray:
    """A path's correlation over dt s: Gaussian Doppler spectrum, spread = 2 sigma."""
    return np.exp(-2 * (np.pi * spread / 2 * dt) ** 2)


@lru_cache(maxsize=4096)
def _band_corr(on: tuple, band: Band) -> np.ndarray:
    """The pulse's correlation between taps `on` (receiver samples), 1 on its diagonal."""
    g = _rx_pulse(band)
    ac = np.correlate(g, g, "full") / np.sum(g * g)
    d = np.asarray(on)
    return ac[np.clip(d[:, None] - d, -2 * band.span, 2 * band.span) + len(g) - 1]


EQ_STEPS, EQ_TOL = 12, 0.003  # equalize: steps past the first at most; the error it stops at, a share of the estimates' own
V_FLOOR, EVEN_STEPS = 0.03, 4  # least variance used, a share of its block's mean; fixed-point steps
EQ_POLY, MARKS = 3, 8  # powers of time, places its channel is looked at


@lru_cache(maxsize=None)
def _frame_pulse(band: Band) -> np.ndarray:
    """The receive pulse's spectrum over a frame, centred on sample 0."""
    g = _rx_pulse(band)
    return np.fft.fft(np.roll(np.pad(g, (0, OS * band.frame - len(g))), -OS * band.span))


LINE_RATIO = 16.0  # a line: a bin this far over the mean round it. The burst's own are exponential: 1e-7 a bin
LINE_NEAR_HZ = 60.0  # what is round it, either side: the channel is flat over that at 5 ms of delay
LINE_S = 0.4  # the carrier is followed over this long, so about 5 Hz go with it: 0.2% of the burst's
LINES = 4  # at most
LINE_EDGE = 7  # receiver samples (OS a symbol) over which the search for them fades out at a known word


def without_lines(z: np.ndarray, rate: float, look: np.ndarray) -> np.ndarray:
    """z (complex, `rate` samples/s) less the steady carriers in it (LINES). Under a single carrier they are noise on every
    symbol; an OFDM burst loses the cells they hit. look: (len(z),) 1 where they are looked for, 0 at the known words. Those
    are the same every time, so a comb of steady lines themselves. Taken for carriers in 8 to 26% of strong sc5 bursts, one cost
    1% of the band, and 2 to 3% of sc5-64-r5/6 bursts lost every codeword."""
    n = len(z)
    N = fft.next_fast_len(n)
    i, near = np.arange(n), max(4, round(LINE_NEAR_HZ * N / rate))
    win = np.hanning(n + 2)[1:-1]
    hann = np.hanning(2 * round(LINE_S * rate / 2) + 3)[1:-1]
    for _ in range(LINES):
        p = np.abs(np.fft.fft(z * look * win, N)) ** 2
        around = lambda m: signal.oaconvolve(np.pad(p, m, "wrap"), np.ones(2 * m + 1), "valid")  # noqa: E731
        mean = (around(near) - around(3)) / (2 * near - 6)  # (3 bins either side: a Hann line's, and a slow fade's)
        k = int(np.argmax(p / np.maximum(mean, 1e-30)))
        if p[k] < LINE_RATIO * mean[k]:
            break
        a, b, c = np.log(np.maximum(p[[k - 1, k, (k + 1) % N]], 1e-30))
        tone = np.exp(2j * np.pi * (k + 0.5 * (a - c) / (a - 2 * b + c)) / N * i)  # between bins: a parabola through the logs
        there = signal.oaconvolve(z * tone.conj(), hann, "same") / signal.oaconvolve(np.ones(n), hann, "same")
        z = z - there * tone
    return z


class Rx:
    """One burst body. y: real audio; at: the (float) sample its first symbol is at; cfo: Hz. blocks: only its data blocks
    [first, last), and the words round them. like: the burst's Rxs so far, to look near the last one's spread and noise."""

    def __init__(self, y: np.ndarray, at: int, cfo: float, spec, n_cw: int, clip_var: float = 0.0, clip_gain: float = 1.0,
                 blocks: tuple[int, int] | None = None, like: list | None = None):
        self.spec, self.n_cw, self.band = spec, n_cw, spec.air
        up, down = self.band.resample
        self.pts = constellation.load(spec.constellation)
        self.m = constellation.bits_per_symbol(self.pts)
        self.is_data, self.starts, heads = layout(n_data(spec, n_cw), self.band)
        self.lens = np.array([np.argmin(self.is_data[k:]) for k in self.starts])
        self.word_at = np.sort(np.r_[0, heads + self.band.hdr, self.starts + self.lens])  # symbols
        b0, b1 = blocks or (0, len(self.starts))
        lo, hi = self.starts[b0] - self.band.nu if b0 else 0, self.starts[b1 - 1] + self.lens[b1 - 1] + self.band.nu
        self.syms, self.data = slice(lo, hi), slice(int(self.lens[:b0].sum()), int(self.lens[:b1].sum()))  # its place in the burst
        self.cut = lo > 0, hi < len(self.is_data)  # more of the burst on that side
        self.is_data, self.starts, self.lens = self.is_data[lo:hi], self.starts[b0:b1] - lo, self.lens[b0:b1]
        self.word_at = self.word_at[(self.word_at >= lo) & (self.word_at < hi)] - lo
        at += self.band.samples(int(lo))
        self.n_sym = len(self.is_data)
        self.clip_var = clip_var
        self.gain = clip_gain
        # receiver sample j is at (j - pad) / OS symbols after the first
        self.pad = self.band.pad
        lead = self.pad * down // up
        n = self.n_sym * OS + 2 * self.pad
        n_fs = n * down // up + 8
        a0 = at - lead
        seg = np.zeros(n_fs)
        lo = max(a0, 0)
        hi = max(lo, min(a0 + n_fs, len(y)))
        seg[lo - a0:hi - a0] = y[lo:hi]
        t = (np.arange(n_fs) - lead) / FS
        z = _resample(seg * np.exp(-2j * np.pi * (self.band.fc + cfo) * t) * np.sqrt(2), self.band)[:n]
        if not z.any():  # digital silence (a sound card's dropout): noise in its place, for the fits' sake
            z = np.exp(2j * np.pi * (0.6180339887 * np.arange(n) ** 2 % 1))
        z = without_lines(z, OS * self.band.rate, self._off_words(n))
        self.scale = np.sqrt(np.mean(np.abs(z) ** 2) * OS)
        self.r = (z / self.scale).astype(np.complex64)
        self.n = n
        self.beside = self._skirts() if self.band.skirts else 0.0
        self.t = (np.arange(n) - self.pad) / (OS * self.band.rate)
        self.cfo = cfo
        self.eq_steps = self.cg_steps = 0  # solver steps taken: equalize's over the blocks, _fit's
        self._words(like[-1] if like else None)

    @classmethod
    def after(cls, seen: list, *args, **kw) -> "Rx":
        """An Rx that takes the delays, their powers, the spread and the noise from others of the same burst: no estimate of
        the channel yet (reestimate makes it)."""
        rx = cls.__new__(cls)
        rx._words = lambda like: None
        rx.__init__(*args, **kw)
        lo, hi = min(s.lags[0] for s in seen), max(s.lags[-1] for s in seen)
        rx.lags, rx.gam = np.arange(lo, hi + 1), np.zeros(hi - lo + 1)
        for s in seen:
            rx.gam[s.lags - lo] += s.gam * (s.scale / rx.scale) ** 2 / len(seen)
        rx.n0 = float(np.mean([s.n0 * (s.scale / rx.scale) ** 2 for s in seen]))
        rx.spread = float(np.sort([s.spread for s in seen])[len(seen) // 2])
        return rx

    def _off_words(self, n: int) -> np.ndarray:
        """Per receiver sample of n: 1, and 0 at the known words, with soft edges (hard ones put lines beside the band)."""
        on = np.zeros(n)
        for k in self.word_at:
            on[self.pad + OS * k - OS // 2 : self.pad + OS * (k + self.band.nu) - OS // 2] = 1
        edge = np.hanning(LINE_EDGE + 2)[1:-1]
        return 1 - np.convolve(on, edge / edge.sum(), "same")

    def _skirts(self) -> float:
        """The noise beside the band, a receiver sample's variance (n0's units): the quieter side's, for a neighbour may be on
        the other. A receiver's own filter can only make it less. A short word has unknown symbols on nearly all its samples, so the words' fit
        says little of the noise and took it to be 10 to 20 dB too low."""
        win = np.hanning(self.n)
        p = np.abs(np.fft.fft(self.r * win)) ** 2 / np.sum(win**2)
        f = np.fft.fftfreq(self.n, 1 / (OS * self.band.rate))
        near, far = self.band.width / 2 + SKIRT_HZ[0], self.band.rx_cut - SKIRT_HZ[1]
        return float(min(np.mean(p[(side * f > near) & (side * f < far)]) for side in (-1, 1)))

    # --- the channel from the known words ---

    def _words(self, like=None):
        """Delays with energy, residual CFO, then the estimate from the words alone."""
        w = word(self.band)
        s = signal.upfirdn(_rx_pulse(self.band), w, OS)  # the word alone, from self.band.span symbols before it
        lags = np.arange(-self.band.early, self.band.late)
        c = np.empty((len(self.word_at), len(lags)), complex)
        for i, k in enumerate(self.word_at):
            j0 = self.pad + OS * (k - self.band.span)
            idx = j0 + lags[:, None] + np.arange(len(s))
            ok = (idx >= 0) & (idx < self.n)
            c[i] = np.where(ok, self.r[np.clip(idx, 0, self.n - 1)], 0) @ np.conj(s) / np.sum(np.abs(s) ** 2)
        d = np.sum(c[1:] * np.conj(c[:-1]), axis=1)
        gap = np.diff(self.word_at) / self.band.rate
        usual = np.median(gap)
        f = np.angle(np.sum(d[gap == usual])) / (2 * np.pi * usual)
        self.cfo += f
        self.r = (self.r * np.exp(-2j * np.pi * f * self.t)).astype(np.complex64)
        # A lag's power that is a path: over the noise, and over what the data either side of the word put there,
        # which grows with the lag's distance from the path they came by.
        p = np.mean(np.abs(c) ** 2, axis=0)
        self.words = float(p.max() / np.median(p))  # how far the best delay stands out: are the words there at all?
        far = np.minimum(np.abs(lags[:, None] - lags) / (OS * self.band.nu), 1) / self.band.nu
        q = np.where(p == p.max(), p, 0)
        for _ in range(4):
            floor = far @ q / OS + max(float(np.quantile(p - far @ q / OS, 0.2)), 0)
            q = np.where(p > np.maximum(floor * (1 + 5 / np.sqrt(len(c))), 0.01 * p.max()), p - floor, 0)
            if not q.any():
                q = np.where(p == p.max(), p, 0)
        on = np.flatnonzero(q)
        self.lags = lags[max(0, on[0] - self.band.around):on[-1] + 1 + self.band.around]
        gam = np.maximum(q[self.lags + self.band.early], 1e-3 * q.max())
        Y, S, leak = self._word_model()
        t = (self.word_at + self.band.nu / 2) / self.band.rate

        # the Doppler spread and the thermal noise that make the words likeliest
        def at(sp, n0):
            return self._fit(Y, S, 1 / (n0 + leak @ gam)[None], t, sp, gam, em=WORD_EM), sp, n0

        if like is None:
            best = max((at(1.2, 10 ** (-x / 10)) for x in (10, 15, 20, 25, 30, 35)), key=lambda f: f[0]["ev"])
            gam = best[0]["gam"] + 1e-3 * best[0]["gam"].max()
            best = max((at(sp, best[2]) for sp in SPREADS), key=lambda f: f[0]["ev"])
        else:  # the chunk before's, or next to it
            i, n0 = SPREADS.index(like.spread), like.n0 / self.band.density * (like.scale / self.scale) ** 2
            best = max((at(sp, n0) for sp in SPREADS[max(0, i - 1):i + 2]), key=lambda f: f[0]["ev"])
            gam = best[0]["gam"] + 1e-3 * best[0]["gam"].max()
        near = [at(best[1], best[2] * x) for x in N0_STEPS]
        i = max(range(len(near)), key=lambda i: near[i][0]["ev"])
        f, self.spread, self.n0 = near[i]
        # where the evidence peaks between those steps: for measure alone (a step is 2 dB)
        i = min(max(i, 1), len(near) - 2)
        lo, mid, hi = (near[i + d][0]["ev"] for d in (-1, 0, 1))
        off = (lo - hi) / (2 * (lo - 2 * mid + hi)) if lo - 2 * mid + hi < 0 else 0.0
        self.n0_read = near[i][2] * self.band.density * N0_STEPS[3] ** min(max(off, -1.5), 1.5)
        self.gam, self.n0 = f["gam"], max(self.n0 * self.band.density, self.beside)
        # carried to the burst's grid
        W = 1 / (self.n0 + self.band.density * leak @ self.gam)[None]
        f = self._fit(Y, S, W, t, self.spread, self.gam, 1, self._grid())
        self.h, self.mse, self.gam = f["h"], f["mse"], f["gam"]

    def _word_model(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The samples round each known word: (received (words, samples), what the word put there per lag (1,
        samples, lags), the energy of the unknown symbols either side there per lag (samples, lags))."""
        s, g2 = signal.upfirdn(_rx_pulse(self.band), word(self.band), OS), _rx_pulse(self.band) ** 2
        obs = np.arange(-4, OS * self.band.nu + 24)  # from the word's first symbol
        i = obs[:, None] - self.lags + OS * self.band.span
        S = np.where((i >= 0) & (i < len(s)), s[np.clip(i, 0, len(s) - 1)], 0)
        near = np.r_[-3 * self.band.span - self.band.late : 0, self.band.nu : self.band.nu + 3 * self.band.span + self.band.late]  # symbols whose pulses reach obs
        k = i[..., None] - OS * near
        leak = np.where((k >= 0) & (k < len(g2)), g2[np.clip(k, 0, len(g2) - 1)], 0).sum(-1)
        Y = np.stack([self.r[np.clip(self.pad + OS * k + obs, 0, self.n - 1)] for k in self.word_at])
        return Y, S[None], leak

    # --- the Gaussian-process fit ---

    def _basis(self, t: np.ndarray, spread: float, to: np.ndarray):
        """A Doppler process's eigenfunctions over the times t: (values at t, values at `to`, variances)."""
        # from the functions at no more places than the process needs, spread evenly
        n = min(len(t), BASIS_MIN + int(BASIS_RATE * spread * (t[-1] - t[0])))
        c = np.linspace(t[0], t[-1], n)
        lam, U = np.linalg.eigh(_corr(c[:, None] - c[None], spread))
        keep = lam > 1e-5 * lam[-1]
        lam, U = lam[keep], U[:, keep]
        k = np.sqrt(n / len(t))
        return tuple(_corr(q[:, None] - c[None], spread) @ U / lam * k for q in (t, to)) + (lam / k**2,)

    def _fit(self, Y, S, W, t, spread, gam, em=3, to=None):
        """Observations Y (segments, samples) = S (segments, or 1 if the same for all, samples, taps) h(t) + noise of
        variance 1 / W (a row a segment, or 1). -> the taps at `to` (default t) with their error, their powers `gam` after
        `em` EM steps, the log evidence.

        Unknowns: each tap's coefficients on the Doppler eigenfunctions. Those are orthogonal over t, so were every
        segment's S^H S the same the problem would be one (taps, taps) block, scaled by each eigenfunction's variance, and
        one eigendecomposition would solve it. For the words it is; for data that solution, at the mean S^H S,
        preconditions conjugate gradients (CG_STEPS). Variances and the evidence come from it alone."""
        to = t if to is None else to
        live = np.flatnonzero(gam > 10 ** (PRUNE_DB / 10) * gam.max())  # (gam only loses taps from here)
        S = S[..., live]
        Sw = (S.conj() * W[..., None]).swapaxes(1, 2)
        G = np.matmul(Sw, S)  # (segments or 1, taps, taps)
        b = np.matmul(Sw, Y[..., None])[..., 0]
        yy = float(np.sum(W * np.abs(Y) ** 2)) - float(np.sum(np.log(np.broadcast_to(W, Y.shape))))
        P, Pt, lam = self._basis(t, spread, to)
        n_t, gam, c = len(gam), gam[live], None
        for it in range(em + 1):
            on = np.flatnonzero(gam > 10 ** (PRUNE_DB / 10) * gam.max())
            root = np.sqrt(gam[on])
            Gs = G[:, on[:, None], on] * root[:, None] * root  # whitened by the prior, with sq
            sq = np.sqrt(lam)[:, None]
            mu, Q = np.linalg.eigh(Gs.mean(0))
            inv = 1 / (1 + lam[:, None] * np.maximum(mu, 0))  # (functions, eigenvectors)
            solve = lambda x: ((x @ Q.conj()) * inv) @ Q.T
            apply = lambda x: P.T @ np.matmul(Gs, (P @ (x * sq))[..., None])[..., 0] * sq + x
            rhs = (P.T @ b[:, on]) * root * sq
            x = solve(rhs) if c is None else c[:, on] / np.maximum(root * sq, 1e-30)  # from the last step's
            res = rhs - apply(x)
            z = solve(res)
            d, rz = z, np.vdot(res, z).real
            r0 = np.vdot(rhs, x).real
            for _ in range(CG_STEPS):
                if rz < CG_TOL * r0:
                    break
                self.cg_steps += 1
                q = apply(d)
                al = rz / np.vdot(d, q).real
                x, res = x + al * d, res - al * q
                z = solve(res)
                rz, old = np.vdot(res, z).real, rz
                d = z + rz / old * d
            c = np.zeros((len(lam), len(gam)), complex)
            c[:, on] = x * root * sq
            if it == em:
                break
            var = inv @ (np.abs(Q) ** 2).T * lam[:, None] * gam[on]
            new = np.zeros_like(gam)
            new[on] = np.mean((np.abs(c[:, on]) ** 2 + var) / lam[:, None], axis=0)
            gam = new
        ev = np.vdot(rhs, x).real + float(np.sum(np.log(inv))) - yy
        # what the taps' error does to the signal: taps half a symbol apart are not independent
        R = _band_corr(tuple(live[on]), self.band) * root[:, None] * root
        err = inv @ np.real(np.einsum("ae,ab,be->e", Q.conj(), R, Q, optimize=True)) * lam
        h = np.zeros((len(to), n_t), complex)
        h[:, live] = Pt @ c
        mse = (Pt**2) @ err + np.sum(gam) * np.maximum(1 - np.sum(Pt**2 * lam, 1), 0)
        out = np.zeros(n_t)
        out[live] = gam
        return dict(h=h, mse=mse, gam=out, ev=ev)

    def _grid(self) -> np.ndarray:
        return self.t[self.band.seg // 2::self.band.seg]

    def reestimate(self, a: np.ndarray, v: np.ndarray):
        """The channel from every symbol: believed values a, variances v (n_sym,)."""
        s = self._sent(a)
        more = [np.full(self.pad // OS, float(c)) for c in self.cut]  # what is on air past this part is unknown
        sv = signal.upfirdn(_rx_pulse(self.band) ** 2, np.r_[more[0], v, more[1]] * self.gain**2, OS)[OS * self.band.span:]
        sv = np.r_[sv, np.zeros(self.n)][:self.n]  # unknown energy per sample
        k = self.n // self.band.seg
        idx = np.arange(k * self.band.seg).reshape(k, self.band.seg)
        ii = idx[..., None] - self.lags
        S = np.where((ii >= 0) & (ii < self.n), s[np.clip(ii, 0, self.n - 1)], 0)
        Y = self.r[idx]
        kern = np.zeros(self.n)
        for l, g in zip(self.lags, self.gam):
            kern += g * np.roll(sv, l)
        W = (1 / (self.n0 + self.band.density * (kern + self.clip_var * self.gam.sum())))[idx].mean(1, keepdims=True)
        t = self.t[idx].mean(1)
        i = SPREADS.index(self.spread)
        cands = SPREADS[max(0, i - 1):i + 2]
        best = None
        for sp in cands:
            f = self._fit(Y, S, W, t, sp, self.gam, EM, self._grid())
            if best is None or f["ev"] > best["ev"] + 2:
                best, self.spread = f, sp
        self.h, self.mse, self.gam = best["h"], best["mse"], best["gam"]
        # thermal noise: what is left where the symbols are surest
        e = np.abs(self.r - self._through(s)) ** 2
        q = np.zeros(self.n)
        for l, g in zip(self.lags, self.gam):
            q += g * np.roll(sv, l)
        inb = slice(self.pad, self.n - self.pad)
        w = 1 / (self.n0 + self.band.density * q[inb]) ** 2
        n0 = self.band.density * (np.sum(w * (e[inb] - q[inb])) / np.sum(w) - self.clip_var * self.gam.sum())
        self.n0 = max(float(np.clip(n0, 0.25 * self.n0, 4 * self.n0)), self.beside)

    def _sent(self, a: np.ndarray) -> np.ndarray:
        """The burst as sent, at the receiver's rate and origin: symbols a through the pulse, at the
        gain the clipper leaves them."""
        a = np.where(self.is_data, a * self.gain, a)
        s = signal.upfirdn(_rx_pulse(self.band), a, OS)[OS * self.band.span - self.pad if OS * self.band.span > self.pad else 0:]
        off = self.pad - OS * self.band.span
        s = np.r_[np.zeros(max(off, 0)), s, np.zeros(self.n)][:self.n]
        return s

    def _h_at(self, j: np.ndarray) -> np.ndarray:
        """Taps at receiver samples j: linear between the grid's."""
        x = np.clip((j - self.band.seg // 2) / self.band.seg, 0, len(self.h) - 1.001)
        i = x.astype(int)
        f = (x - i)[:, None]
        return self.h[i] * (1 - f) + self.h[i + 1] * f

    def _through(self, s: np.ndarray) -> np.ndarray:
        H = self._h_at(np.arange(self.n))
        out = np.zeros(self.n, complex)
        for i in np.flatnonzero(self.gam > 0):
            l = self.lags[i]
            out += H[:, i] * np.roll(s, l)
        return out

    # --- symbols ---

    def equalize_dense(self, a: np.ndarray, v: np.ndarray, live: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Per data symbol, an estimate and its variance that leave out what was believed of that symbol itself
        (a, v: every symbol's mean and variance). Blocks not `live` are skipped: their a, as good as sure.
        Exact, by a matrix inverse per block: what equalize is held to."""
        e = self.r - self._through(self._sent(a))
        g = _rx_pulse(self.band)
        on = np.flatnonzero(self.gam > 0)
        lags = self.lags[on]
        xe, ve = [], []
        for i, (k, n) in enumerate(zip(self.starts, self.lens)):
            if live is not None and not live[i]:
                xe.append(a[k:k + n])
                ve.append(np.full(n, V_MIN))
                continue
            lo = self.pad + OS * k + lags[0] - 12
            hi = min(self.n, self.pad + OS * (k + n) + lags[-1] + 12)
            lo = max(lo, 0)
            j = np.arange(lo, hi)
            H = self._h_at(j)[:, on].astype(np.complex64)
            rel = j[:, None] - lags[None, :] - self.pad - OS * k + OS * self.band.span  # pulse index of symbol 0
            P = np.zeros((len(j), n), np.complex64)
            gp = np.pad(g, (OS * n, OS * n + len(j))).astype(np.float32)
            sh = np.lib.stride_tricks.sliding_window_view(gp, OS * (n - 1) + 1)[:, ::-OS]  # row q: g[q - 2 sym]
            base = rel - OS * (n - 1) + OS * n
            for q in range(len(on)):
                P += H[:, q:q + 1] * sh[np.clip(base[:, q], 0, len(sh) - 1)]
            noise = self.n0 + np.interp(self.t[j], self._grid(), self.mse)
            P *= np.float32(self.gain)
            Pw = P.conj().T / noise.astype(np.float32)
            vb = np.maximum(v[k:k + n], V_MIN)
            A = Pw @ P
            A[np.arange(n), np.arange(n)] += (1 / vb).astype(np.float32)
            Ai = np.linalg.inv(A)
            c = np.real(np.diag(Ai))
            c = np.minimum(c, vb * (1 - 1e-4))
            d = Ai @ (Pw @ e[lo:hi].astype(np.complex64))
            x = 1 / (1 / c - 1 / vb)
            xe.append(x * ((a[k:k + n] + d) / c - a[k:k + n] / vb))
            ve.append(x)
        return np.concatenate(xe), np.concatenate(ve) + self.clip_var

    def equalize(self, a: np.ndarray, v: np.ndarray, live: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """equalize_dense, nearly, by FFTs. A data block and the word after it are a cyclic frame of band.frame symbols, as the
        same word is ahead of it (band.guard: a longer frame, for a word too short to hold the pulse's tails and the echoes). Two shortcuts: no symbol is taken to be surer than V_FLOOR of its block's mean variance, and the solve is
        a few steps of conjugate gradients through the channel as it moves (a polynomial in time over the frame), started and
        preconditioned by the frame's mean channel, which FFTs invert."""
        live = np.ones(len(self.starts), bool) if live is None else live
        block = np.repeat(np.arange(len(self.lens)), self.lens)
        x, ve = a[self.is_data].copy(), np.full(int(self.lens.sum()), V_MIN)
        if not live.any():
            return x, ve + self.clip_var
        starts, lens, M = self.starts[live], self.lens[live], OS * self.band.frame
        on = np.flatnonzero(self.gam > 0)
        base = self.lags[on[0]] - (self.band.guard or 12)  # receiver samples from a block's first symbol to its frame's first sample
        k0 = self.pad + OS * starts + base
        j = np.clip(k0[:, None] + np.arange(M), 0, self.n - 1)
        inside = k0[:, None] + np.arange(M) == j
        y = np.where(inside, (self.r - self._through(self._sent(a)))[j], 0)
        w = 1 / (self.n0 + np.interp(self.t, self._grid(), self.mse)[j])
        # the taps at MARKS places in the frame, and as a polynomial in time
        at = np.linspace(0, M - 1, MARKS).round().astype(int)
        u = (np.arange(M) - (M - 1) / 2) / (M / 2)
        U = np.vander(u, EQ_POLY, increasing=True)
        h = np.stack([self._h_at(np.clip(k0 + q, 0, self.n - 1).astype(float))[:, on] for q in at], 1)
        tone = np.exp(-2j * np.pi * np.fft.fftfreq(M) * (self.lags[on] - base)[:, None]) * _frame_pulse(self.band) * self.gain
        Hm, H = h @ tone, np.linalg.pinv(U[at]) @ h @ tone  # (blocks, marks or powers, M)
        mask = np.arange(self.band.frame) < lens[:, None]

        def through(d):
            D = np.fft.fft(d, axis=-1)
            return (np.fft.ifft(H * np.concatenate([D, D], -1)[:, None], axis=-1) * U.T).sum(1)

        def back(z):  # its adjoint
            Z = (np.fft.fft(z[:, None] * U.T, axis=-1) * H.conj()).sum(1)
            return np.where(mask, np.fft.ifft(Z[:, :self.band.frame] + Z[:, self.band.frame:], axis=-1) / OS, 0)

        vb = np.ones((len(lens), self.band.frame))
        for i, (k, n) in enumerate(zip(starts, lens)):
            vb[i, :n] = np.maximum(v[k : k + n], max(V_MIN, V_FLOOR * float(np.mean(v[k : k + n]))))
        snr = np.abs(Hm) ** 2
        snr = (snr[..., :self.band.frame] + snr[..., self.band.frame:]) / OS * w[:, at][..., None]  # (blocks, marks, self.band.frame) per unit variance
        # The one precision `even` for all of a block's symbols that leaves them, on the mean, as sure as theirs do; own:
        # what the channel then says of a symbol, at each mark
        even = np.broadcast_to((lens / np.where(mask, vb, 0).sum(1))[:, None], snr.shape[:2])
        for _ in range(EVEN_STEPS):
            own = np.maximum(1 / (1 / (snr + even[..., None])).mean(-1) - even, 1e-9)
            left = np.where(mask[:, None], 1 / (1 / vb[:, None] + own[..., None]), 0).sum(-1) / lens[:, None]
            even = np.maximum(1 / left - own, 1e-9)
        own = -np.log(np.maximum(1 / (1 / (snr + even[..., None])).mean(-1) - even, 1e-9))
        pre = 1 / (snr + even[..., None]).mean(1)
        solve = lambda q: np.where(mask, np.fft.ifft(np.fft.fft(q, axis=-1) * pre, axis=-1), 0)
        dot = lambda p, q: np.sum(p.conj() * q, 1).real
        b = back(w * y)
        d = np.zeros_like(b)
        res, p, rz = b, None, None
        for step in range(EQ_STEPS + 1):
            z = solve(res)
            new = dot(res, z)
            p = z if p is None else z + (new / np.maximum(rz, 1e-30))[:, None] * p
            rz = new
            going = rz > EQ_TOL * lens  # (the error in the metric of the estimates' own)
            if not going.any():
                break
            self.eq_steps += int(going.sum())
            q = p / vb + back(w * through(p))
            al = (going * rz / np.maximum(dot(p, q), 1e-30))[:, None]
            d, res = d + al * p, res - al * q
        for i, k in enumerate(np.flatnonzero(live)):
            here = block == k
            e = np.exp(np.interp(np.arange(lens[i]), (at + base) / OS, own[i]))
            x[here] += d[i, : lens[i]] * (1 + e / vb[i, : lens[i]])
            ve[here] = e
        return x, ve + self.clip_var


def _logp(L: np.ndarray, m: int) -> np.ndarray:
    """Bit LLRs (n, m) -> log prior of each point (n, 2^m), unnormalised."""
    return -(np.logaddexp(0, -L).sum(1, keepdims=True)) - L @ constellation.label_bits(m).T


def demap(x, v, L, pts):
    """Symbol estimates x (variance v) and prior LLRs L (n, m) -> extrinsic LLRs, posterior mean and variance."""
    m = L.shape[1]
    d = -np.abs(x[:, None] - pts) ** 2 / v[:, None] + _logp(L, m)
    d -= d.max(1, keepdims=True)
    p = np.exp(d)
    lb = constellation.label_bits(m).astype(float)
    ext = np.log(np.maximum(p @ (1 - lb), 1e-30)) - np.log(np.maximum(p @ lb, 1e-30)) - L
    p /= p.sum(1, keepdims=True)
    mu = p @ pts
    return ext, mu, np.maximum(p @ np.abs(pts) ** 2 - np.abs(mu) ** 2, 0)


def moments(L, pts):
    p = _logp(L, L.shape[1])
    p = np.exp(p - p.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    mu = p @ pts
    return mu, np.maximum(p @ np.abs(pts) ** 2 - np.abs(mu) ** 2, 0)


TURBO = 10  # passes at most
EP_MIN = 0.25  # least precision (unit-power symbols) a symbol's own Gaussian must have to be used
LLR_CLIP, LLR_SURE = 30.0, 30.0  # limits on fed-back LLRs, a decoded codeword's
TRUST_EVERY = 4  # judged on one symbol in this many
TRUST = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])


def trust(x, v, L, pts, cw: np.ndarray, n_cw: int) -> np.ndarray:
    """The factor on each codeword's fed-back LLRs that makes its symbols' estimates x (variance v) likeliest. x left
    the feedback on its own symbol out, so it can judge it: a decoder that failed is surer than it is right. cw: each symbol's
    codeword."""
    m, some = L.shape[1], np.arange(len(x)) // MAX_CODEWORDS % TRUST_EVERY == 0  # (runs that no codeword misses)
    x, v, L, cw = x[some], v[some], L[some], cw[some]
    d = -np.abs(x[:, None] - pts) ** 2 / v[:, None]
    ev = [np.bincount(cw, np.log(np.maximum(np.exp(d + _logp(t * L, m)).sum(1), 1e-300)), n_cw) for t in TRUST]
    return TRUST[np.argmax(ev, 0)]


SECTION, MARGIN = 32, 4  # again's: data blocks at a time, and more of them either side for the channel's sake


class Turbo:
    """A burst's decoding, all that the receiver holds of it between passes: first() looks at its symbols as they arrive,
    soft() is what they say of the codewords, again() looks at them all once more with what the decoder made of that.
    r: receive's dict (or a Receiver's pending burst)."""

    def __init__(self, r: dict):
        self.spec, self.n_cw, self.cfo = r["spec"], r["n_cw"], r["cfo"]
        spec, n_cw, n = self.spec, self.n_cw, n_data(r["spec"], r["n_cw"])
        self.gain, self.clip_var = clipper(spec)
        is_data, self.starts, _ = layout(n, spec.air)
        self.ends = np.r_[self.starts[1:], len(is_data)]  # of the blocks, with the word after (and the header's copy)
        self.a = known_symbols(spec, n_cw)  # symbols: mean, variance
        self.v = np.where(is_data, 1.0, 0.0)
        self.ext = np.zeros((n, spec.bits_per_cu))  # LLRs from the channel, each symbol's own feedback left out
        self.x, self.var = np.zeros(n, complex), np.ones(n)  # the estimates they are from
        self.looked = 0  # data blocks first() has done
        self.dark_s = 0.0  # the latest of them in which the known words are not there, on air
        self.rx = None  # the latest chunk's
        self.seen, self.parts = [], []  # every chunk's; again's sections: (Rx, its blocks to look at)

    def first(self, y: np.ndarray, at: int, over: bool = True) -> None:
        """The first look at every chunk not looked at that audio y holds, the burst's first symbol at its sample `at`. over:
        there is no more to come."""
        while self.looked < len(self.starts):
            b0, b1 = self.looked, min(self.looked + self.spec.air.chunk, len(self.starts))
            blocks = max(0, b0 - self.spec.air.chunk), min(b1 + AHEAD, len(self.starts))
            if not over and len(y) < at + self.spec.air.samples(int(self.ends[blocks[1] - 1]) + 2 * self.spec.air.pad // OS):
                return
            rx = self.rx = Rx(y, at, self.cfo, self.spec, self.n_cw, self.clip_var, self.gain, blocks,
                             self.seen)
            self.seen.append(rx)
            self.cfo = rx.cfo
            live = np.arange(*blocks)
            self._look(rx, np.zeros((rx.data.stop - rx.data.start, rx.m)), (live >= b0) & (live < b1))
            self.looked = b1
            self.dark_s = self.dark_s + (b1 - b0) * (self.spec.air.nu + self.spec.air.nd) / self.spec.air.rate if rx.words < WORDS_MIN else 0.0

    def _look(self, rx: Rx, L: np.ndarray, live: np.ndarray) -> None:
        """What the blocks `live` of rx say of their bits, given the decoder's LLRs L."""
        a, v, on = self.a[rx.syms].copy(), self.v[rx.syms].copy(), rx.is_data
        x, var = rx.equalize(a, v, live)
        _, mu, pv = demap(x, var, L, rx.pts)
        # Expectation propagation, one step: the constellation's own word on each symbol, as a Gaussian prior for a
        # second look. Three steps did worse.
        q = 1 / np.maximum(pv, 1e-6) - 1 / var
        look = np.repeat(live, rx.lens)
        good = look & (q > EP_MIN)
        nv = np.where(good, 1 / np.where(good, q, 1), v[on])
        a[on] = np.where(good, nv * (mu / np.maximum(pv, 1e-6) - x / var), a[on])
        v[on] = np.maximum(nv, V_MIN)
        x, var = rx.equalize(a, v, live)
        i = np.arange(rx.data.start, rx.data.stop)[look]
        self.x[i], self.var[i], self.ext[i] = x[look], var[look], demap(x[look], var[look], L[look], rx.pts)[0]

    def soft(self) -> np.ndarray:
        """(n_cw, coded_bits) LLRs, as arq.phy.soft_bits has a burst's."""
        return gather(despread(self.ext, self.spec, self.n_cw), self.spec.copies)

    def again(self, y: np.ndarray, at: int, post: np.ndarray, ok: np.ndarray) -> None:
        """Another pass, in audio as first(). post: (n_cw, coded_bits) the decoder's posterior LLRs from soft() (0: not
        tried), or where ok a decoded codeword's bits, as LLR_SURE."""
        spec, copies, m = self.spec, self.spec.copies, self.spec.bits_per_cu
        n, pts, on = len(self.starts), self.rx.pts, layout(len(self.ext), spec.air)[0]
        if not self.parts:
            k = max(1, round(n / SECTION))
            for i in range(k):
                b0, b1 = n * i // k, n * (i + 1) // k
                blocks = max(0, b0 - MARGIN), min(n, b1 + MARGIN)
                live = (np.arange(*blocks) >= b0) & (np.arange(*blocks) < b1)
                near = self.seen[b0 // spec.air.chunk : -(-b1 // spec.air.chunk)] or self.seen
                self.parts.append((Rx.after(near, y, at, float(np.mean([s.cfo for s in near])), spec, self.n_cw,
                                            self.clip_var, self.gain, blocks), live))
        cw = deal(spec, self.n_cw) // (spec.sent_bits // spec.bits_per_cu)
        sent = repeat(post, copies)
        new = np.where(post.any(1)[:, None], sent - despread(self.ext, spec, self.n_cw), 0)
        L = np.clip(spread(new, spec).reshape(-1, m), -LLR_CLIP, LLR_CLIP)
        L *= trust(self.x, self.var, L, pts, cw, self.n_cw)[cw, None]
        known = ok[cw, None]
        L = np.where(known, spread(sent, spec).reshape(-1, m), L)
        # the channel from all that is known of each symbol, the next look from what the decoder adds to it
        self.a[on], self.v[on] = moments(np.where(known, L, np.clip(self.ext + L, -LLR_CLIP, LLR_CLIP)), pts)
        for rx, _ in self.parts:
            rx.reestimate(self.a[rx.syms], self.v[rx.syms])
        self.a[on], v = moments(L, pts)
        self.v[on] = np.maximum(v, V_MIN)
        for rx, live in self.parts:
            self._look(rx, L[rx.data], live)


def _against_headers(r: np.ndarray) -> np.ndarray:
    """r (delays, header symbols) @ header_words()^H, (delays, 2^HDR_BITS): the headers are a linear code, so each symbol's I and Q go
    in the bin of its generator column and one Walsh-Hadamard transform does them all."""
    I, Q = _header_columns(r.shape[1])
    x = np.zeros((len(r), 1 << HDR_BITS), np.complex64)
    np.add.at(x, (slice(None), I), r)
    np.add.at(x, (slice(None), Q), -1j * r)
    for b in range(HDR_BITS):
        x = x.reshape(len(r), -1, 2, 1 << b)
        x = np.concatenate([x[:, :, :1] + x[:, :, 1:], x[:, :, :1] - x[:, :, 1:]], 2)
    return x.reshape(len(r), -1) / -np.sqrt(np.float32(2))  # (gray-qam4: bit 0 is the negative side)


@lru_cache(maxsize=None)
def _header_columns(hdr: int = HDR) -> tuple[np.ndarray, np.ndarray]:
    """Which bits of a header's value each symbol's I and Q are the parity of, as masks."""
    one = header_words(hdr)[1 << np.arange(HDR_BITS)]
    return tuple((1 << np.arange(HDR_BITS)) @ (part > 0) for part in (one.real, one.imag))


@lru_cache(maxsize=None)
def _twice(band: str) -> np.ndarray:
    """Per header value: a burst that sends it a second time."""
    return np.array([(h := header_of(i, band)) is not None and len(layout(n_data(*h), h[0].air)[2]) > 1 for i in range(1 << HDR_BITS)])


def read_header(y: np.ndarray, at: int, cfo: float, band: Band, near: tuple[int, int] | None = None,
                copies: int = 2, least: float = HDR_MIN) -> tuple[Spec, int, int, float] | None:
    """The header of a burst whose first symbol is within `near` of sample `at` of audio y -> (mode, codewords, the first
    symbol's sample, score); None: none that this version sends. Every header there is competes: each one's
    correlation with the audio at every delay, |.|^2 summed over the delays with energy (no channel estimate needed),
    with its second copy's where it has one. copies: 1, only one is looked at, and it may be either: a second one, by its
    sign, gives the place its burst began, band.copy symbols before `at` (which may be before y)."""
    near = near or band.look
    NU, HDR = band.nu, band.hdr
    lags = np.arange(-near[0], near[1])

    def look(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The copy whose leading word starts at symbol k: (delays, headers) correlation as a first copy, as a second,
        (delays,) energy."""
        n = 2 * NU + HDR
        lead, m = near[0] // OS + band.span + 8, n + sum(near) // OS + 2 * band.span + 16
        a0 = at + band.samples(k - lead)
        part = np.zeros(band.samples(m))
        lo, hi = max(a0, 0), min(a0 + len(part), len(y))
        if hi <= lo:
            return (none := np.zeros((len(lags), 1 << HDR_BITS))), none, np.zeros(len(lags))  # (not in yet, or past the audio)
        part[lo - a0 : hi - a0] = y[lo:hi]
        z = _resample(part * np.exp(-2j * np.pi * (band.fc + cfo) * np.arange(len(part)) / FS), band)
        z = np.convolve(z, _rx_pulse(band), "same")  # matched
        idx = (lead * OS + lags)[:, None] + OS * np.arange(n)
        r = z[np.clip(idx, 0, len(z) - 1)].astype(np.complex64)
        c = (r[:, :NU] + r[:, NU + HDR :]) @ word(band).conj().astype(np.complex64)
        h = _against_headers(r[:, NU : NU + HDR])
        return np.abs(c[:, None] + h) ** 2 / n, np.abs(c[:, None] - h) ** 2 / n, np.sum(np.abs(r) ** 2, 1)

    c1, turned, e1 = look(0)
    has = _twice(band.name)
    score = _path_energy(c1) / np.mean(e1)
    if copies > 1:
        _, c2, e2 = look(band.copy)
        score = np.where(has, (score * np.mean(e1) + _path_energy(c2)) / (np.mean(e1) + np.mean(e2)), score)
    else:
        c2 = np.zeros_like(c1)
        second = np.where(has, _path_energy(turned) / np.mean(e1), 0.0)
        if second.max() > score.max():
            score, c1, at = second, turned, at - band.samples(band.copy)
    i = int(np.argmax(score))
    got = header_of(i, band.name)
    if got is None or score[i] < least:
        return None
    c = c1[:, i] + (c2[:, i] if has[i] else 0)
    return (*got, at + band.samples(int(lags[np.argmax(c)]) / OS), float(score[i]))


def _path_energy(c: np.ndarray) -> np.ndarray:
    """Per header: its strongest delay's energy and the strongest other's a symbol or more away."""
    i = np.argmax(c, 0)
    far = np.abs(np.arange(len(c))[:, None] - i) >= OS
    return np.max(c, 0) + np.max(c * far, 0)


def header_end(hit, copies: int) -> int:
    """The audio read_header takes for a burst behind front.Hit `hit`: to its first header, or to the second."""
    from . import front

    band = BY_FRONT[hit.index]
    n = band.nu + band.pair + (band.copy_at * (band.nu + band.nd) + band.pair if copies > 1 else 0)
    return hit.start + front.ofdm_samples() + band.samples(n + band.look[1] // OS + 3 * band.span + 16)


def _read_near(y: np.ndarray, at: int, cfo: float, band: Band, **kw) -> tuple[tuple | None, float]:
    """read_header at each of the band's hdr_cfo about cfo -> (the best, its CFO). A front's CFO is good to 3 Hz, and that turns a
    header of 0.2 s too far to add up in phase (the wider bands' are 60 ms at most: one CFO)."""
    tried = [(read_header(y, at, cfo + d, band, **kw), cfo + d) for d in band.hdr_cfo]
    return max((t for t in tried if t[0] is not None), key=lambda t: t[0][3], default=(None, cfo))


def lock(y: np.ndarray, hit, max_s: float) -> dict | None:
    """The burst behind a front.Hit of one of BY_FRONT, as receiver.Receiver holds one that is arriving: its mode and
    where in y it is, its start and end. None: no header there, or a burst of more than max_s."""
    from . import front

    band = BY_FRONT[hit.index]
    # A stream's scan can end on the front's rising edge and report that, its CFO Hz off (1% of the places a burst can
    # start in a search hop). All of the front is in by now: measured again, a tone either side.
    reach = front.OFDM_GRID.T
    near = [h for h in front.scan(y, max(0, hit.start - reach), hit.start + reach) if (h.kind, h.index) == (hit.kind, hit.index)]
    hit = max(near, key=lambda h: h.lam, default=hit)
    got, cfo = _read_near(y, hit.start + front.ofdm_samples() + band.samples(band.span), hit.cfo, band)
    return None if got is None else _lock(got, hit.start, cfo, max_s)


def _lock(header, start: int, cfo: float, max_s: float, **more) -> dict | None:
    """lock()'s dict of read_header's `header`."""
    spec, n_cw, at, score = header
    if burst_seconds(spec, n_cw) > max_s:
        return None
    return dict(family="single", spec=spec, n_cw=n_cw, band=spec.band, at=at, cfo=float(cfo), score=score, start=start, head=start,
                end=at + spec.air.samples(len(layout(n_data(spec, n_cw), spec.air)[0])), **more)


# --- a burst without its front: the opening word and its repeat, the header between ------------

# The least of the header's score, the opening words' found, is Band.pair_hdr. With 0.2 for s24's, an hour of noise gave no
# lock, one of OFDM bursts at 30 dB one of 0.21 (scripts/single_carrier_frontless.py). The header's against the words' is alike
# where it is one. Data between two words score about 0.4 of theirs, and a burst whose last data block is as long as a header
# ends in such a pair, which may be the stronger one: so others are tried (Band.pair_like, pair_tries).
PAIR_GLANCE = 0.12  # the header's score at the pair's own delay, without which a band of more than one CFO looks no further


def pair_scores(y: np.ndarray, cfo: float, band: Band) -> tuple[np.ndarray, np.ndarray]:
    """Per receiver sample of y as the opening word's first: (how alike the two places are along the word, 1: nothing else
    there, at the best of band.pair_cfo; that CFO). Not how much of both the words explain: the opening word alone, taken
    for its repeat after 60 ms of nothing, is half of that. (band.pair_whole: that share, for words too short to compare.)"""
    z = _resample(y * np.exp(-2j * np.pi * (band.fc + cfo) * np.arange(len(y)) / FS), band)
    z = np.convolve(z, _rx_pulse(band), "same")  # matched
    gap, n_w = band.pair * OS, band.nu * OS
    n = len(z) - gap - n_w
    if n <= 0:
        return np.zeros(0), np.zeros(0)
    up = np.r_[0, np.cumsum(np.abs(z) ** 2)] / OS
    e = up[n_w:] - up[:-n_w]
    e = e[:n] + e[gap:gap + n]
    w = np.zeros(n_w - OS + 1, complex)
    w[::OS] = word(band)
    c = np.correlate(z, w, "valid")
    a, b = c[:n], c[gap:gap + n]
    near = np.array(band.pair_cfo)
    turn = np.exp(-2j * np.pi * near[:, None] * band.pair / band.rate)
    s = 2 * np.real(a.conj() * b * turn)
    if band.pair_whole:
        s = (s + np.abs(a) ** 2 + np.abs(b) ** 2) / 2
    s = s / (band.nu * np.maximum(e, 1e-3 * e.max() + 1e-30))
    i = np.argmax(s, 0)
    return s[i, np.arange(n)], cfo + near[i]


def words_end(band: Band) -> int:
    """The audio that find_words takes past a start."""
    return band.samples(band.pair + band.nu + band.pair_near[1] // OS + 3 * band.span + 16)


def find_words(y: np.ndarray, lo: int, hi: int, cfo: float | None, band: Band, max_s: float) -> dict | None:
    """lock()'s dict of the burst whose audio starts in y[lo:hi], if there is one: found by its opening words, its CFO within
    band.pair_cfo of `cfo` (the peer's last; None: anywhere in WIDE_CFO_HZ). Or, its opening missed, whose second copy of them is there: it started band.copy
    symbols earlier, before y if that was not heard."""
    first = band.samples(band.span)  # the first symbol, past its audio's start
    a0 = max(0, lo + first - band.samples(2 * band.span))
    # each place at the CFO where it scores best. Of many, a neighbour may be that one: the header tells, so they are in reach too
    about = WIDE_CFO_HZ if cfo is None else (cfo,)
    reach = (band.pair_wide if cfo is None else max(band.pair_cfo)) + 1e-6
    each = [pair_scores(y[a0:hi + words_end(band)], c, band) for c in about]
    best = np.argmax([q[0] for q in each], 0)
    s, f = (np.choose(best, [q[k] for q in each]) for k in (0, 1))
    at = a0 + np.rint(np.arange(len(s)) / OS * band.up / band.down).astype(int)
    s = np.where((at >= lo + first) & (at < hi + first), s, 0)
    if not s.any():
        return None
    for _ in range(band.pair_tries):
        i = int(np.argmax(s))
        a = max(0, i - band.pair_near[0])
        near = s[a:i + band.pair_near[1]].copy()
        near[max(0, i - a - OS + 1):i - a + OS] = 0  # (another path is a symbol away at least)
        pair = float(s[i] + near.max(initial=0))
        if pair < band.pair_min:
            return None
        # (the pair looks the same a turn of its gap's away: a long gap has more than one CFO in reach)
        turn = band.rate / band.pair
        k = math.ceil(2 * reach / turn)
        cfos = [g for g in float(f[i]) + turn * np.arange(-k, k + 1) if abs(g - about[best[i]]) <= reach]
        if len(cfos) > 1 or band.pair_whole:
            look = [q[3] if q else 0.0 for q in (read_header(y, int(at[i]), g, band, (0, 1), copies=1, least=0.0) for g in cfos)]
            cfos = [g for g, q in zip(cfos, look) if q >= max(PAIR_GLANCE, max(look) / 2)]
        got, g = max(((q, g) for g in cfos if (q := read_header(y, int(at[i]), g, band, band.pair_near, copies=1))),
                     key=lambda q: q[0][3], default=(None, 0.0))
        if got is not None and got[3] >= max(band.pair_hdr, band.pair_like * pair) and got[0].name in FRONTLESS:
            return _lock(got, got[2] - first, g, max_s, front=False)
        s[a:i + band.pair_near[1]] = 0
    return None


def receive(y: np.ndarray, hit) -> dict | None:
    """As modem.receive's result, of a burst that y holds all of. Decoding is all still to do (decode, turbo)."""
    p = lock(y, hit, np.inf)
    return None if p is None else dict(p, audio=y, preamble_start=p["start"])


def turbo(r: dict) -> Turbo:
    """receive()'s result, or a Receiver's -> its decoding, every symbol looked at once."""
    if "turbo" not in r:
        r["turbo"] = Turbo(r)
    r["turbo"].first(r["audio"], r["at"])
    return r["turbo"]


DELAY_DB = -15.0  # a path this far under the strongest is not counted in the delay spread measured
MEASURE_BINS = 32  # frequencies across the band the channel is read at


def measure(r: dict) -> dict:
    """What a burst's first look says of the channel (arq.phy.measure): snr_est (dB in 2500 Hz, average power of the
    burst's body), spread_est (Hz, one of SPREADS), delay_est_ms (first to last path within DELAY_DB), and snr, linear,
    (times, frequencies) across the band: the signal over the noise and the channel estimate's error."""
    t = turbo(r)
    band, snr, psd, gam = r["spec"].air, [], [], {}
    fs = OS * band.rate
    f = (np.arange(MEASURE_BINS) + 0.5) / MEASURE_BINS * band.rate - band.rate / 2
    for rx in t.seen:
        power = max(1 / OS - rx.n0_read / band.density, 1e-3)  # of the signal: Rx.r's, less the noise that the filter passes
        H = np.abs(rx.h @ np.exp(-2j * np.pi * rx.lags[:, None] * f / fs)) ** 2
        g = OS * power / H.mean()
        snr.append(g * H / (rx.n0_read + g * rx.mse[:, None]))
        psd.append(power / rx.n0_read)
        for lag, g in zip(rx.lags, rx.gam / rx.gam.sum()):
            gam[lag] = gam.get(lag, 0.0) + g
    paths = [lag for lag, g in gam.items() if g > 10 ** (DELAY_DB / 10) * max(gam.values())]
    return dict(snr_est=float(10 * np.log10(np.mean(psd) * fs / config.SNR_REF_BW_HZ)),
                spread_est=float(np.median([rx.spread for rx in t.seen])),
                delay_est_ms=float((max(paths) - min(paths)) / fs * 1000), snr=np.concatenate(snr))


@lru_cache(maxsize=None)
def clipper(spec: Spec) -> tuple[float, float]:
    """What the clipper leaves of a symbol, at the matched filter: (gain, the variance of the rest over gain^2)."""
    band = spec.air
    a = constellation.load(spec.constellation)[np.random.default_rng(5).integers(0, 1 << spec.bits_per_cu, 6000)]
    z = signal.upfirdn(_tx_pulse(band), shape(a, spec.headroom, band)[0], band.down, band.up) * band.down / band.up
    z = z[2 * band.span : 2 * band.span + len(a)]
    g = np.vdot(a, z) / np.vdot(a, a)
    return float(np.abs(g)), float(np.mean(np.abs(z / g - a) ** 2))


def decode(r: dict, passes: int = TURBO, trace: list | None = None, budget_s: float | None = None) -> list[tuple[bytes, bool]]:
    """receive()'s result -> [(payload, CRC held)] per codeword. The first pass is always made, another only if one as long
    as the last fits in budget_s seconds from here, as the DD of an OFDM burst has (arq.phy.DD_BUDGET_S)."""
    until = None if budget_s is None else time.monotonic() + budget_s
    spec, n_cw = r["spec"], r["n_cw"]
    t = turbo(r)
    info, ok = np.zeros((n_cw, spec.k), np.uint8), np.zeros(n_cw, bool)
    post = np.zeros((n_cw, spec.coded_bits))
    for it in range(passes):
        began = time.monotonic()
        if it:
            t.again(r["audio"], r["at"], post, ok)
        soft = t.soft()
        for i in np.flatnonzero(~ok):
            info[i], ok[i], post[i] = codes.decode_posterior(spec, soft[i])
            if ok[i]:
                post[i] = LLR_SURE * (1 - 2.0 * codes.encode_info(spec, info[i : i + 1])[0])
        if trace is not None:
            trace.append(dict(x=t.x, var=t.var, ok=ok.copy(), n0=t.rx.n0, mse=float(t.rx.mse.mean()), spread=t.rx.spread))
        now = time.monotonic()
        if ok.all() or until is not None and now + (now - began) > until:
            break
    r["n0"], r["spread_hz"], r["cfo"] = t.rx.n0, t.rx.spread, t.rx.cfo  # (the front's CFO is good to 3 Hz)
    return codes.payloads(spec, info, ok)
