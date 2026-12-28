"""Single-carrier modes for the top of the ladder (issue #555): the burst body, its transmitter and its
turbo receiver. A prototype: Python only, off unless DATA2G_SINGLE_CARRIER=1. With it on, modem.modulate,
receiver.receive_any and modem.decode_received know MODES; the ARQ, its gear shifter and the app don't, so it is not for
a station.

Why: at the top an OFDM burst spends a third of its air on prefix and pilots and 6-7 dB of the transmitter's
peak power on its envelope. A single carrier in 2800 Hz sends 2190 data symbols/s where w48 sends 1670 cells/s, 2.7-4.5
dB peak over average. What it loses, multipath, the receiver has to win back by iterating; that is what costs CPU.

On air, after a front of the band's own (BANDS: 2500 symbols/s in 2800 Hz or 2133 in 2400), symbols through a
root-raised-cosine pulse:

    word | header | word | ND data | word | ND data | ... | word        (the last data block is short)

`word` is NU known constant-modulus symbols. Data are the burst's codewords, their symbols dealt round-robin
(codes.spread), so each sees the whole burst. The header (HDR symbols: mode, codewords, version) is one of 2^HDR_BITS
known sequences, sent again after COPY_AT blocks. The envelope is then clipped and filtered PASSES times.

Receiver (Rx): audio to complex baseband at two samples a symbol, then in turn
  - the channel (estimate): taps half a symbol apart, each a Gaussian process in time with the burst's Doppler
    spread and its own power, found by EM (sparse Bayesian learning: a delay with no path is pruned). From the known
    words first, then from every symbol as the decoder believes it;
  - the symbols (equalize): each block's LMMSE estimate through the time-varying channel, given what the last pass
    believed (interference cancelled softly). The words separate the blocks;
  - the bits (constellation demapping with the decoder's extrinsic LLRs, then LDPC),
until every codeword converges or the passes run out. The clipper's distortion counts as noise (rebuilding it from
the believed symbols and cancelling it gained nothing).
"""

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal

from . import codes, config, constellation
from .config import FS

ENABLED = config.PROFILE == "hf" and os.environ.get("DATA2G_SINGLE_CARRIER", "0") == "1"


@dataclass(frozen=True)
class Band:
    """What a mode's symbols go out as. Bands differ in nothing else: the same words, header and layout."""

    name: str
    front: int  # its front.FAMILY pattern, one that 1.0 reserved: other stations hear an unknown front
    rolloff: float
    fc: float  # Hz
    up: int  # samples a symbol at FS: up / down
    down: int
    resample: tuple[int, int]  # FS -> OS samples a symbol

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
        return self.width / 2 + RX_MARGIN_HZ

    @property
    def density(self) -> float:
        """The noise the receive filter passes is white over 2 rx_cut, not over the sample rate the estimators take it
        to be white over: its density is this much more than its power says."""
        return OS * self.rate / (2 * self.rx_cut)

    def samples(self, n: float) -> int:
        """n symbols at FS."""
        return round(n * self.up / self.down)


OS = 2  # receiver samples a symbol
RX_MARGIN_HZ = 200
BANDS = {b.name: b for b in (
    Band("s28", 4, 0.12, 1525.0, 16, 5, (5, 8)),  # 2500 Bd, 125..2925 Hz: FCC's 2800 Hz, on w48's centre
    Band("s24", 5, 0.125, 1500.0, 15, 4, (8, 15)),  # 2133 Bd, 300..2700 Hz: what an SSB filter passes
)}
BY_FRONT = {b.front: b for b in BANDS.values()}
assert all(b.up * b.resample[0] == OS * b.down * b.resample[1] for b in BANDS.values())
NU, ND = 32, 224  # known word, data block: symbols (s28: 102.4 ms a pair)
HDR = 96  # the header's QPSK symbols (s28: 38.4 ms)
MODE_BITS, COUNT_BITS, VERSION_BITS = 5, 6, 2
HDR_BITS = MODE_BITS + COUNT_BITS + VERSION_BITS
VERSION = 0
COPY_AT = 8  # data blocks before the header's second copy (0.9 s on), in bursts that have more
SPAN = 24  # the pulse, symbols either side
PASSES = 12  # clip and filter
CLIP_TAPS = 201  # as config.TX_FILTER_TAPS
SEG = 64  # receiver samples (32 symbols, 12.8 ms) the channel is constant over in its estimate


@dataclass(frozen=True)
class Spec:
    """A mode, with what codes, modem and the studies read of a config.SubmodeSpec."""

    index: int  # in the header
    name: str
    constellation: str  # learned through this clipper (scripts/single_carrier_constellation.py)
    k: int  # info bits a codeword, CRC included
    headroom: float  # clip threshold over the unclipped power, dB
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
    ("64-r5/6", "c64-sc-r34", 3200, 3840, 3.3, {"s28": 0.05, "s24": 0.1}),
)
MODES = {s.name: s for band, prefix in (("s28", "sc-"), ("s24", "sc24-"))
         for i, (name, points, k, n, headroom, regrowth, *copies) in enumerate(_MODES)
         if band in regrowth
         for s in [Spec(i, prefix + name, points, k, headroom, regrowth[band], n, band=band, copies=(copies or [1])[0])]}


@lru_cache(maxsize=None)
def header_words() -> np.ndarray:
    """(2^HDR_BITS, HDR) every header's symbols, by its value (header_value): a random linear code on QPSK. Drawn from
    SHAKE-256, so it is the same everywhere."""
    seed = np.frombuffer(hashlib.shake_256(b"data2g single-carrier header").digest(HDR_BITS * HDR * 2 // 8), np.uint8)
    G = np.unpackbits(seed).reshape(HDR_BITS, 2 * HDR)
    bits = ((np.arange(1 << HDR_BITS)[:, None] >> np.arange(HDR_BITS)) & 1) @ G % 2
    return ((1 - 2.0 * bits[:, ::2]) + 1j * (1 - 2.0 * bits[:, 1::2])) / np.sqrt(2)


def header_value(spec: Spec, n_cw: int) -> int:
    return (VERSION << MODE_BITS | spec.index) << COUNT_BITS | n_cw - 1


def header_of(v: int, band: str) -> tuple[Spec, int] | None:
    """A header's (mode, codewords); None: one this version does not send."""
    spec = _BY_INDEX.get((band, v >> COUNT_BITS))  # (the version is 0)
    return None if spec is None else (spec, (v & MAX_CODEWORDS - 1) + 1)


_BY_INDEX = {(s.band, s.index): s for s in MODES.values()}


def _rrc(t: np.ndarray, a: float) -> np.ndarray:
    """Root-raised-cosine pulse at t symbols, unit energy, tapered to its ends."""
    t = np.asarray(t, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (np.sin(np.pi * t * (1 - a)) + 4 * a * t * np.cos(np.pi * t * (1 + a))) / (np.pi * t * (1 - (4 * a * t) ** 2))
    p = np.where(np.abs(t) < 1e-9, 1 - a + 4 * a / np.pi, p)
    edge = np.abs(np.abs(t) - 1 / (4 * a)) < 1e-9
    p = np.where(edge, a / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / 4 / a) + (1 - 2 / np.pi) * np.cos(np.pi / 4 / a)), p)
    return p * np.where(np.abs(t) <= SPAN, np.cos(np.pi * t / (2 * (SPAN + 1))), 0)


# The known word's phases, turns: one amplitude, aperiodic autocorrelation at most 1.15 of 32 off its peak (a
# Zadoff-Chu word's lobes, -13 dB, read as late paths), 1.8 dB peak through the pulse (scripts/single_carrier_word.py)
WORD_PHASES = (0.8466, 0.127, 0.6377, 0.9723, 0.383, 0.7873, 0.0739, 0.183, 0.2886, 0.7238, 0.9928, 0.0961, 0.2367, 0.3681,
               0.267, 0.4264, 0.2086, 0.8607, 0.9583, 0.9172, 0.9586, 0.684, 0.2326, 0.8209, 0.4169, 0.0415, 0.7181, 0.5362,
               0.418, 0.1988, 0.9362, 0.6876)


@lru_cache(maxsize=None)
def word() -> np.ndarray:
    return np.exp(2j * np.pi * np.array(WORD_PHASES))


# --- layout ---------------------------------------------------------------------------

def layout(n_data: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(is_data (n_sym,) bool, starts of the data blocks, starts of the header's copies) for a burst of n_data data
    symbols. All that is neither data nor header is words."""
    lens = [ND] * (n_data // ND) + ([n_data % ND] if n_data % ND else [])
    is_data, starts, heads = [np.zeros(2 * NU + HDR, bool)], [], [NU]
    at = 2 * NU + HDR
    for i, n in enumerate(lens):
        if i == COPY_AT:
            heads.append(at)
            is_data.append(np.zeros(HDR + NU, bool))
            at += HDR + NU
        starts.append(at)
        is_data += [np.ones(n, bool), np.zeros(NU, bool)]
        at += n + NU
    return np.concatenate(is_data), np.array(starts), np.array(heads)


def known_symbols(spec, n_cw: int) -> np.ndarray:
    """(n_sym,) the burst's words and headers, 0 where its data go."""
    is_data, _, heads = layout(n_data(spec, n_cw))
    a = np.zeros(len(is_data), complex)
    rest = ~is_data
    for h in heads:
        a[h : h + HDR] = header_words()[header_value(spec, n_cw)]
        rest[h : h + HDR] = False
    a[rest] = np.tile(word(), rest.sum() // NU)
    return a


def n_data(spec, n_cw: int) -> int:
    return n_cw * spec.sent_bits // spec.bits_per_cu


def body_samples(spec, n_cw: int) -> int:
    """At FS, the pulse's tails included (they reach SPAN symbols past either end)."""
    return -(-(len(layout(n_data(spec, n_cw))[0]) + 2 * SPAN) * spec.air.up // spec.air.down)


def repeat(coded: np.ndarray, copies: int) -> np.ndarray:
    """(n_cw, bits) -> (n_cw, copies * bits). codes.spread lays a codeword's bits over the whole burst in order, so
    the copies are a 1 / copies of it apart; each is a bit on from the last, to share its symbols otherwise."""
    return np.concatenate([np.roll(coded, i, 1) for i in range(copies)], 1)


def gather(sent: np.ndarray, copies: int) -> np.ndarray:
    """repeat's bits' LLRs -> each bit's, its copies' summed."""
    return sum(np.roll(c, -i, 1) for i, c in enumerate(np.split(sent, copies, 1)))


# --- transmit -------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _tx_pulse(band: Band) -> np.ndarray:
    return _rrc(np.arange(-SPAN * band.up, SPAN * band.up + 1) / band.up, band.rolloff)


@lru_cache(maxsize=None)
def _clip_fir(band: Band) -> np.ndarray:
    return signal.firwin(CLIP_TAPS, band.width / 2, fs=FS)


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
    a[layout(n_data(spec, n_cw))[0]] = constellation.modulate(bits, constellation.load(spec.constellation))
    return a


def body(bits: np.ndarray, spec) -> np.ndarray:
    """Coded bits in burst order -> real audio, unit power before the clipper."""
    x = shape(symbols(bits, spec), spec.headroom, spec.air)[0]
    y = np.sqrt(2) * np.real(x * np.exp(2j * np.pi * ((spec.air.fc * np.arange(len(x)) / FS) % 1)))
    return np.pad(y, (0, body_samples(spec, len(bits) // spec.sent_bits) - len(y)))


def modulate(payloads: list[bytes], spec: Spec) -> np.ndarray:
    """Codeword payloads -> the burst's audio, front and head included, in modem.modulate's units: its envelope
    reaches full_level."""
    from . import front

    if not 1 <= len(payloads) <= MAX_CODEWORDS:
        raise ValueError(f"1..{MAX_CODEWORDS} codewords per burst, got {len(payloads)}")
    coded = np.stack([codes.encode(spec, p, index=i) for i, p in enumerate(payloads)])
    tones = front.tones_ahead(front.OFDM_GRID, front.FAMILY[spec.air.front], full_level(spec))
    return np.concatenate([tones, body(codes.spread(repeat(coded, spec.copies), spec.bits_per_cu), spec), np.zeros(config.LEADOUT_SAMPLES)])


def full_level(spec: Spec) -> float:
    """The envelope level that goes out at full scale (modem.full_level)."""
    from .waveform import dsp

    return dsp.clip_level(spec.headroom + spec.regrowth)


def burst_seconds(spec: Spec, n_cw: int) -> float:
    from . import front

    return (front.ofdm_samples() + body_samples(spec, n_cw) + config.LEADOUT_SAMPLES) / FS


# --- receive --------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _rx_fir(band: Band) -> np.ndarray:
    return signal.firwin(1601, band.rx_cut, fs=FS * band.resample[0], window=("kaiser", 7.0))


def _resample(x: np.ndarray, band: Band) -> np.ndarray:
    return signal.resample_poly(x, *band.resample, window=_rx_fir(band))


@lru_cache(maxsize=None)
def _rx_pulse(band: Band) -> np.ndarray:
    return _rrc(np.arange(-SPAN * OS, SPAN * OS + 1) / OS, band.rolloff)


EARLY, LATE = 40, 56  # delays searched, receiver samples (s28: 0.2 ms) either side of the lock, which may be on the late
# path: -8..11.2 ms
SPREADS = (0.15, 0.5, 1.2, 2.5, 5.0, 10.0)  # Hz, the Doppler spreads weighed against each other
CG_STEPS = 12
GENIE = None  # studies: the symbols as sent, for the channel's estimate
LOOK = (40, 90)  # delays the header is looked for at, receiver samples before and after where the front says: -8..18 ms
HDR_MIN = 0.12  # least share of the audio's energy in the header read
PRUNE_DB = -38.0  # a tap this far under the strongest is dropped
V_MIN = 1e-4  # a sure symbol's variance


def _corr(dt: np.ndarray, spread: float) -> np.ndarray:
    """A path's correlation over dt s: Gaussian Doppler spectrum, spread = 2 sigma."""
    return np.exp(-2 * (np.pi * spread / 2 * dt) ** 2)


@lru_cache(maxsize=4096)
def _band_corr(on: tuple, band: Band) -> np.ndarray:
    """The pulse's correlation between taps `on` (receiver samples), 1 on its diagonal."""
    g = _rx_pulse(band)
    ac = np.correlate(g, g, "full") / np.sum(g * g)
    d = np.asarray(on)
    return ac[np.clip(d[:, None] - d, -2 * SPAN, 2 * SPAN) + len(g) - 1]


class Rx:
    """One burst body. y: real audio; at: the (float) sample its first symbol is at; cfo: Hz."""

    def __init__(self, y: np.ndarray, at: int, cfo: float, spec, n_cw: int, clip_var: float = 0.0, clip_gain: float = 1.0):
        self.spec, self.n_cw, self.band = spec, n_cw, spec.air
        up, down = self.band.resample
        self.pts = constellation.load(spec.constellation)
        self.m = constellation.bits_per_symbol(self.pts)
        self.is_data, self.starts, heads = layout(n_data(spec, n_cw))
        self.n_sym = len(self.is_data)
        self.clip_var = clip_var
        self.gain = clip_gain
        self.lens = np.array([np.argmin(self.is_data[k:]) for k in self.starts])
        self.word_at = np.sort(np.r_[0, heads + HDR, self.starts + self.lens])  # symbols
        # receiver sample j is at (j - pad) / OS symbols after the first
        self.pad = 80
        lead = self.pad * down // up
        n = self.n_sym * OS + 2 * self.pad
        n_fs = n * down // up + 8
        a0 = at - lead
        seg = np.zeros(n_fs)
        lo, hi = max(a0, 0), min(a0 + n_fs, len(y))
        seg[lo - a0:hi - a0] = y[lo:hi]
        t = (np.arange(n_fs) - lead) / FS
        z = _resample(seg * np.exp(-2j * np.pi * (self.band.fc + cfo) * t) * np.sqrt(2), self.band)[:n]
        self.scale = np.sqrt(np.mean(np.abs(z) ** 2) * OS)
        self.r = (z / self.scale).astype(np.complex64)
        self.n = n
        self.t = (np.arange(n) - self.pad) / (OS * self.band.rate)
        self.cfo = cfo
        self._words()

    # --- the channel from the known words ---

    def _words(self):
        """Delays with energy, residual CFO, then the estimate from the words alone."""
        w = word()
        s = signal.upfirdn(_rx_pulse(self.band), w, OS)  # the word alone, from SPAN symbols before it
        lags = np.arange(-EARLY, LATE)
        c = np.empty((len(self.word_at), len(lags)), complex)
        for i, k in enumerate(self.word_at):
            j0 = self.pad + OS * (k - SPAN)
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
        far = np.minimum(np.abs(lags[:, None] - lags) / (OS * NU), 1) / NU
        q = np.where(p == p.max(), p, 0)
        for _ in range(4):
            floor = far @ q / OS + max(float(np.quantile(p - far @ q / OS, 0.2)), 0)
            q = np.where(p > np.maximum(floor * (1 + 5 / np.sqrt(len(c))), 0.01 * p.max()), p - floor, 0)
            if not q.any():
                q = np.where(p == p.max(), p, 0)
        on = np.flatnonzero(q)
        self.lags = lags[max(0, on[0] - 6):on[-1] + 7]
        gam = np.maximum(q[self.lags + EARLY], 1e-3 * q.max())
        Y, S, leak = self._word_model()
        t = (self.word_at + NU / 2) / self.band.rate

        # the Doppler spread and the thermal noise that make the words likeliest
        def at(sp, n0):
            return self._fit(Y, S, np.broadcast_to(1 / (n0 + leak @ gam), Y.shape), t, sp, gam, em=3), sp, n0

        best = max((at(1.2, 10 ** (-x / 10)) for x in (10, 15, 20, 25, 30, 35)), key=lambda f: f[0]["ev"])
        gam = best[0]["gam"] + 1e-3 * best[0]["gam"].max()
        best = max((at(sp, best[2]) for sp in SPREADS), key=lambda f: f[0]["ev"])
        best = max((at(best[1], best[2] * x) for x in (0.4, 0.63, 1, 1.6, 2.5)), key=lambda f: f[0]["ev"])
        f, self.spread, self.n0 = best
        self.gam, self.n0 = f["gam"], self.n0 * self.band.density
        # carried to the burst's grid
        W = np.broadcast_to(1 / (self.n0 + self.band.density * leak @ self.gam), Y.shape)
        f = self._fit(Y, S, W, t, self.spread, self.gam, 1, self._grid())
        self.h, self.mse, self.gam = f["h"], f["mse"], f["gam"]

    def _word_model(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The samples round each known word: (received (words, samples), what the word put there per lag (words,
        samples, lags), the energy of the unknown symbols either side there per lag (samples, lags))."""
        s, g2 = signal.upfirdn(_rx_pulse(self.band), word(), OS), _rx_pulse(self.band) ** 2
        obs = np.arange(-4, OS * NU + 24)  # from the word's first symbol
        i = obs[:, None] - self.lags + OS * SPAN
        S = np.where((i >= 0) & (i < len(s)), s[np.clip(i, 0, len(s) - 1)], 0)
        near = np.r_[-3 * SPAN - LATE : 0, NU : NU + 3 * SPAN + LATE]  # symbols whose pulses reach obs
        k = i[..., None] - OS * near
        leak = np.where((k >= 0) & (k < len(g2)), g2[np.clip(k, 0, len(g2) - 1)], 0).sum(-1)
        Y = np.stack([self.r[np.clip(self.pad + OS * k + obs, 0, self.n - 1)] for k in self.word_at])
        return Y, np.broadcast_to(S, (len(Y), *S.shape)), leak

    # --- the Gaussian-process fit ---

    def _basis(self, t: np.ndarray, spread: float, to: np.ndarray):
        """A Doppler process's eigenfunctions over the times t: (values at t, values at `to`, variances)."""
        lam, U = np.linalg.eigh(_corr(t[:, None] - t[None], spread))
        keep = lam > 1e-5 * lam[-1]
        lam, U = lam[keep], U[:, keep]
        return U, _corr(to[:, None] - t[None], spread) @ U / lam, lam

    def _fit(self, Y, S, W, t, spread, gam, em=3, to=None):
        """Observations Y (segments, samples) = S (segments, samples, taps) h(t) + noise of variance 1 / W. ->
        the taps at `to` (default t) with their error, their powers `gam` after `em` EM steps, the log evidence.

        Unknowns: each tap's coefficients on the Doppler eigenfunctions. Those are orthogonal over t, so the
        problem is nearly one (taps, taps) block per eigenfunction: exactly so for the words (one S), and for data the
        blocks precondition conjugate gradients (CG_STEPS). Variances and the evidence come from the blocks."""
        to = t if to is None else to
        Sw = S.conj() * W[..., None]
        G = np.matmul(Sw.swapaxes(1, 2), S)  # (segments, taps, taps)
        b = np.matmul(Sw.swapaxes(1, 2), Y[..., None])[..., 0]
        yy = float(np.sum(W * np.abs(Y) ** 2)) - float(np.sum(np.log(W)))
        P, Pt, lam = self._basis(t, spread, to)
        n_t = len(gam)
        for it in range(em + 1):
            on = np.flatnonzero(gam > 10 ** (PRUNE_DB / 10) * gam.max())
            L = len(on)
            Gs = G[:, on[:, None], on]
            sq = np.sqrt(lam[:, None] * gam[on])  # whitened by the prior: (r, L)
            blocks = np.tensordot((P**2).T, Gs, 1) * sq[:, :, None] * sq[:, None, :]
            blocks[:, np.arange(L), np.arange(L)] += 1
            inv = np.linalg.inv(blocks)
            rhs = (P.T @ b[:, on]) * sq

            def apply(x):
                return P.T @ np.matmul(Gs, (P @ (x * sq))[..., None])[..., 0] * sq + x

            x = np.matmul(inv, rhs[..., None])[..., 0]
            res = rhs - apply(x)
            z = np.matmul(inv, res[..., None])[..., 0]
            d, rz = z, np.vdot(res, z).real
            r0 = np.vdot(rhs, x).real
            for _ in range(CG_STEPS):
                if rz < 1e-7 * r0:
                    break
                q = apply(d)
                al = rz / np.vdot(d, q).real
                x, res = x + al * d, res - al * q
                z = np.matmul(inv, res[..., None])[..., 0]
                rz, old = np.vdot(res, z).real, rz
                d = z + rz / old * d
            c = x * sq
            var = np.real(np.einsum("jaa->ja", inv)) * sq**2
            if it == em:
                break
            gam = np.zeros_like(gam)
            gam[on] = np.mean((np.abs(c) ** 2 + var) / lam[:, None], axis=0)
        ev = np.vdot(rhs, x).real - float(np.sum(np.linalg.slogdet(blocks)[1])) - yy
        # what the taps' error does to the signal: taps half a symbol apart are not independent
        R = _band_corr(tuple(on), self.band)
        err = np.real(np.einsum("jab,ba->j", inv * sq[:, :, None] * sq[:, None, :], R, optimize=True))
        h = np.zeros((len(to), n_t), complex)
        h[:, on] = Pt @ c
        mse = (Pt**2) @ err + np.sum(gam) * np.maximum(1 - np.sum(Pt**2 * lam, 1), 0)
        return dict(h=h, mse=mse, gam=gam, ev=ev)

    def _grid(self) -> np.ndarray:
        return self.t[SEG // 2::SEG]

    def reestimate(self, a: np.ndarray, v: np.ndarray):
        """The channel from every symbol: believed values a, variances v (n_sym,)."""
        s = self._sent(a)
        sv = signal.upfirdn(_rx_pulse(self.band) ** 2, v * self.gain**2, OS)[OS * SPAN:]  # unknown energy per sample
        sv = np.r_[np.zeros(self.pad), sv, np.zeros(self.n)][:self.n]
        k = self.n // SEG
        idx = np.arange(k * SEG).reshape(k, SEG)
        ii = idx[..., None] - self.lags
        S = np.where((ii >= 0) & (ii < self.n), s[np.clip(ii, 0, self.n - 1)], 0)
        Y = self.r[idx]
        kern = np.zeros(self.n)
        for l, g in zip(self.lags, self.gam):
            kern += g * np.roll(sv, l)
        W = (1 / (self.n0 + self.band.density * (kern + self.clip_var * self.gam.sum())))[idx]
        t = self.t[idx].mean(1)
        i = SPREADS.index(self.spread)
        cands = SPREADS[max(0, i - 1):i + 2]
        best = None
        for sp in cands:
            f = self._fit(Y, S, W, t, sp, self.gam, 2, self._grid())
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
        self.n0 = float(np.clip(n0, 0.25 * self.n0, 4 * self.n0))

    def _sent(self, a: np.ndarray) -> np.ndarray:
        """The burst as sent, at the receiver's rate and origin: symbols a through the pulse, at the
        gain the clipper leaves them."""
        a = np.where(self.is_data, a * self.gain, a)
        s = signal.upfirdn(_rx_pulse(self.band), a, OS)[OS * SPAN - self.pad if OS * SPAN > self.pad else 0:]
        off = self.pad - OS * SPAN
        s = np.r_[np.zeros(max(off, 0)), s, np.zeros(self.n)][:self.n]
        return s

    def _h_at(self, j: np.ndarray) -> np.ndarray:
        """Taps at receiver samples j: linear between the grid's."""
        x = np.clip((j - SEG // 2) / SEG, 0, len(self.h) - 1.001)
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

    def equalize(self, a: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per data symbol, an estimate and its variance that leave out what was believed of that symbol itself
        (a, v: every symbol's mean and variance)."""
        e = self.r - self._through(self._sent(a))
        g = _rx_pulse(self.band)
        on = np.flatnonzero(self.gam > 0)
        lags = self.lags[on]
        xe, ve = [], []
        for k, n in zip(self.starts, self.lens):
            lo = self.pad + OS * k + lags[0] - 12
            hi = min(self.n, self.pad + OS * (k + n) + lags[-1] + 12)
            lo = max(lo, 0)
            j = np.arange(lo, hi)
            H = self._h_at(j)[:, on].astype(np.complex64)
            rel = j[:, None] - lags[None, :] - self.pad - OS * k + OS * SPAN  # pulse index of symbol 0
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
TRUST = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])


def trust(x, v, L, pts, n_cw: int) -> np.ndarray:
    """The factor on each codeword's fed-back LLRs that makes its symbols' estimates x (variance v) likeliest. x left
    the feedback on its own symbol out, so it can judge it: a decoder that failed is surer than it is right."""
    m = L.shape[1]
    d = -np.abs(x[:, None] - pts) ** 2 / v[:, None]
    cw = np.arange(len(x)) % n_cw  # codes.spread deals symbols round
    ev = [np.bincount(cw, np.log(np.maximum(np.exp(d + _logp(t * L, m)).sum(1), 1e-300)), n_cw) for t in TRUST]
    return TRUST[np.argmax(ev, 0)]


def turbo(rx: Rx, passes: int = TURBO, trace: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """-> (each codeword's decoded info bits, still scrambled (n_cw, k); converged (n_cw,))."""
    spec, m, pts, on = rx.spec, rx.m, rx.pts, rx.is_data
    a = known_symbols(spec, rx.n_cw)
    v = np.where(on, 1.0, 0.0)
    L = np.zeros((int(on.sum()), m))
    info, ok = np.zeros((rx.n_cw, spec.k), np.uint8), np.zeros(rx.n_cw, bool)
    sure = np.zeros((rx.n_cw, spec.coded_bits))
    if GENIE is not None:
        rx.reestimate(GENIE, np.zeros(rx.n_sym))
        rx.reestimate(GENIE, np.zeros(rx.n_sym))
    for it in range(passes):
        x, var = rx.equalize(a, v)
        _, mu, pv = demap(x, var, L, pts)
        # Expectation propagation, one step: the constellation's own word on each symbol, as a Gaussian prior for a
        # second look. Three steps did worse.
        q = 1 / np.maximum(pv, 1e-6) - 1 / var
        good = q > EP_MIN
        nv = np.where(good, 1 / np.where(good, q, 1), v[on])
        a[on] = np.where(good, nv * (mu / np.maximum(pv, 1e-6) - x / var), a[on])
        v[on] = np.maximum(nv, V_MIN)
        x, var = rx.equalize(a, v)
        ext = demap(x, var, L, pts)[0]
        soft = codes.despread(ext.reshape(-1), rx.n_cw, m)
        bits = gather(soft, spec.copies)
        post = np.empty_like(bits)
        for i in range(rx.n_cw):
            if not ok[i]:
                info[i], ok[i], post[i] = codes.decode_posterior(spec, bits[i])
                if ok[i]:
                    sure[i] = LLR_SURE * (1 - 2.0 * codes.encode_info(spec, info[i : i + 1])[0])
        if trace is not None:
            trace.append(dict(x=x, var=var, ok=ok.copy(), n0=rx.n0, mse=float(rx.mse.mean()), spread=rx.spread))
        if ok.all() or it == passes - 1:
            break
        L = np.clip(codes.spread(repeat(post, spec.copies) - soft, m).reshape(-1, m), -LLR_CLIP, LLR_CLIP)
        L *= trust(x, var, L, pts, rx.n_cw)[np.arange(len(L)) % rx.n_cw, None]
        known = codes.spread(repeat(np.where(ok[:, None], sure, 0), spec.copies), m).reshape(-1, m)
        L = np.where(known != 0, known, L)
        # the channel from all that is known of each symbol, the next look from what the decoder adds to it
        a[on], v[on] = moments(np.where(known != 0, known, np.clip(ext + L, -LLR_CLIP, LLR_CLIP)), pts)
        rx.reestimate(a, v)
        a[on], v[on] = moments(L, pts)
        v[on] = np.maximum(v[on], V_MIN)
    return info, ok


def read_header(y: np.ndarray, at: int, cfo: float, band: Band) -> tuple[Spec, int, int, float] | None:
    """The header of a burst whose first symbol is within LOOK of sample `at` of audio y -> (mode, codewords, the first
    symbol's sample, score); None: none that this version sends. Every header there is competes: each one's
    correlation with the audio at every delay, |.|^2 summed over the delays with energy (no channel estimate needed),
    with its second copy's where it has one."""
    lags = np.arange(-LOOK[0], LOOK[1])
    seq = np.concatenate([np.tile(word(), (1 << HDR_BITS, 1)), header_words(), np.tile(word(), (1 << HDR_BITS, 1))], 1)

    def look(k: int) -> tuple[np.ndarray, np.ndarray]:
        """The copy whose leading word starts at symbol k: (delays, headers) correlation, (delays,) energy."""
        n = seq.shape[1]
        lead, m = LOOK[0] // OS + SPAN + 8, n + (LOOK[0] + LOOK[1]) // OS + 2 * SPAN + 16
        a0 = at + band.samples(k - lead)
        part = np.zeros(band.samples(m))
        lo, hi = max(a0, 0), min(a0 + len(part), len(y))
        if hi <= lo:
            return np.zeros((len(lags), 1 << HDR_BITS)), np.ones(len(lags))
        part[lo - a0 : hi - a0] = y[lo:hi]
        z = _resample(part * np.exp(-2j * np.pi * (band.fc + cfo) * np.arange(len(part)) / FS), band)
        z = np.convolve(z, _rx_pulse(band), "same")  # matched
        idx = (lead * OS + lags)[:, None] + OS * np.arange(n)
        r = z[np.clip(idx, 0, len(z) - 1)].astype(np.complex64)
        return np.abs(r @ seq.conj().T.astype(np.complex64)) ** 2 / n, np.sum(np.abs(r) ** 2, 1)

    c1, e1 = look(0)
    c2, e2 = look(2 * NU + HDR + COPY_AT * (NU + ND) - NU)
    v = np.arange(1 << HDR_BITS)
    has = np.array([(h := header_of(int(i), band.name)) is not None and len(layout(n_data(*h))[2]) > 1 for i in v])
    score = _path_energy(c1) / np.mean(e1)
    score = np.where(has, (score * np.mean(e1) + _path_energy(c2)) / (np.mean(e1) + np.mean(e2)), score)
    i = int(np.argmax(score))
    got = header_of(i, band.name)
    if got is None or score[i] < HDR_MIN:
        return None
    c = c1[:, i] + (c2[:, i] if has[i] else 0)
    return (*got, at + band.samples(int(lags[np.argmax(c)]) / OS), float(score[i]))


def _path_energy(c: np.ndarray) -> np.ndarray:
    """Per header: its strongest delay's energy and the strongest other's a symbol or more away."""
    i = np.argmax(c, 0)
    far = np.abs(np.arange(len(c))[:, None] - i) >= OS
    return np.max(c, 0) + np.max(c * far, 0)


def receive(y: np.ndarray, hit) -> dict | None:
    """A burst behind a front.Hit of one of BY_FRONT -> as modem.receive's result: its mode, and where in y it is. Decoding is
    all still to do (decode)."""
    from . import front

    band = BY_FRONT[hit.index]
    got = read_header(y, hit.start + front.ofdm_samples() + band.samples(SPAN), hit.cfo, band)
    if got is None:
        return None
    spec, n_cw, at, score = got
    return dict(family="single", spec=spec, n_cw=n_cw, band=spec.band, audio=y, at=at, cfo=hit.cfo,
                preamble_start=hit.start, score=score)


@lru_cache(maxsize=None)
def clipper(spec: Spec) -> tuple[float, float]:
    """What the clipper leaves of a symbol, at the matched filter: (gain, the variance of the rest over gain^2)."""
    band = spec.air
    a = constellation.load(spec.constellation)[np.random.default_rng(5).integers(0, 1 << spec.bits_per_cu, 6000)]
    z = signal.upfirdn(_tx_pulse(band), shape(a, spec.headroom, band)[0], band.down, band.up) * band.down / band.up
    z = z[2 * SPAN : 2 * SPAN + len(a)]
    g = np.vdot(a, z) / np.vdot(a, a)
    return float(np.abs(g)), float(np.mean(np.abs(z / g - a) ** 2))


def decode(r: dict, passes: int = TURBO, trace: list | None = None) -> list[tuple[bytes, bool]]:
    """receive()'s result -> [(payload, CRC held)] per codeword."""
    spec, n_cw = r["spec"], r["n_cw"]
    gain, var = clipper(spec)
    rx = Rx(r["audio"], r["at"], r["cfo"], spec, n_cw, var, gain)
    info, ok = turbo(rx, passes, trace)
    r["n0"], r["spread_hz"], r["cfo"] = rx.n0, rx.spread, rx.cfo  # (the front's CFO is good to 3 Hz)
    return codes.payloads(spec, info, ok)
