"""Single carrier on FM's movable bands: is it worth building? (docs/fm-movable-sc-study.md)

"rrc", the waveform in question, is HF's (data2g.singlecarrier: a continuous root-raised-cosine pulse train, a known word between data blocks, its
turbo receiver) without the header, as movable's opening says all that one would. Its band comes from the movable band's edges (band_of): the carrier in
the middle, the symbol rate what the roll-off lets in. Codewords are interleaved over windows of about a second, as movable's. The receiver has the earlier
FM screen's changes (scripts/fm_single_carrier_study): noise by stretches (clicks), no Doppler looked for.

"rrc2" is the same signal with a receiver made for FM (read_fmrx): one channel for the burst, noise by frequency, a data block and its word one cyclic frame.

"ofdm" is movable as it is. "blocks" is a cross-check: movable's symbols, prefix and pilots, each data block the Fourier transform of its symbols (SC-FDMA's
waveform; a roll-off wraps the spectrum round).

An arm is NAME:ROLLOFF:PASSES:SYMBOL, NAME with "-same" for OFDM's own codes, else sc24's constellations and rates (FAMILY). For rrc and rrc2 SYMBOL is the
data block's length in symbols. All know where the section starts; clocks are up to PPM apart. Each may have any tilt and back-off.

    DATA2G_PROFILE=fm python tools/with_native.py --skip singlecarrier scripts/fm_movable_sc_study.py knees|tune|run|report ...
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import functools
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import signal

import data2g
from data2g import codes, config, constellation, fmchannel as F, movable as mv, singlecarrier as sc
from data2g.config import FS
from scripts import fm_single_carrier_study as Z

ROOT = Path(__file__).resolve().parent.parent
assert ROOT in Path(data2g.__file__).resolve().parents and config.PROFILE == "fm", data2g.__file__
OUT = ROOT / "runs" / "fm_movable_sc"
PAD, CP, SECONDS, WIDTH_HZ, PPM = FS // 4, mv.CP, 2.0, 15_000.0, 60.0
# sc24's ladder but its two slowest, and a faster top, as the OFDM ladder has
FAMILY = tuple(s for s in sc.MODES.values() if s.band == "s24" and s.k / s.sent_bits >= 0.24)
BAND = {"mic": (450, 3150), "mic-narrow": (450, 2750), "flat-4k": (300, 3700), "flat": (300, 5650)}
CLICK = 6  # symbols a block's error is averaged over
CLICK_OVER = 3.0
COLS = ("arm", "alpha", "passes", "symbol", "radio", "cond", "tilt", "back", "cnr", "trial", "code", "kbps", "read", "sent")


def bits_of(spec) -> int:
    return constellation.bits_per_symbol(constellation.load(spec.constellation))


def specs(arm: str) -> tuple:
    return FAMILY if arm in ("rrc", "rrc2", "blocks") else tuple(config.SUBMODES[c] for c in mv.CODES)


@functools.lru_cache(maxsize=None)
def pulse(nc: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """N symbols on nc carriers: (the bin of the block's N-point transform that each carrier has, its weight; unit power on the mean)."""
    k = np.arange(nc) - nc // 2
    a = nc / n - 1
    f = np.abs(k + (0.5 if nc % 2 == 0 else 0)) / n  # cycles a symbol
    w = np.where(f <= (1 - a) / 2, 1.0, np.cos(np.pi / 2 * np.clip((f - (1 - a) / 2) / max(a, 1e-9), 0, 1)))
    return k % n, w / np.sqrt(np.mean(w**2))


@functools.lru_cache(maxsize=None)
def frame(arm: str, alpha: float, symbol: str, lo: int, hi: int, spec) -> tuple:
    """(Layout, data rows, data cells a row, codewords, the cell of each of their cells, kbit/s with every cell in use). About SECONDS of it."""
    lay = mv.Layout(lo, hi, symbol, mv.CODES[0])
    size, every = mv.SYMBOLS[symbol]
    nc = len(lay.carriers)
    per = nc if arm == "ofdm" else int(round(nc / (1 + alpha)))
    n = 1 + int(round(SECONDS * FS / (size + CP) / every)) * every
    data = np.arange(n) % every != 0
    each = spec.coded_bits // bits_of(spec)
    n_cw = int(data.sum()) * per // each
    # the windows: whole codewords over about a second each, the cells dealt as movable.deal
    windows = max(1, round(n * (size + CP) / FS / mv.GROUP_S))
    at, out = 0, []
    for g in range(windows):
        m = (n_cw * (g + 1) // windows - n_cw * g // windows) * each
        s = round(mv.GOLDEN * m)
        while np.gcd(s, m) != 1:
            s += 1
        out.append(at + np.arange(m) * s % m)
        at += m
    kbps = int(data.sum()) * per * bits_of(spec) * spec.k / spec.coded_bits / (n * (size + CP) / FS) / 1000
    return lay, data, per, n_cw, np.concatenate(out), kbps


# --- the root-raised-cosine carrier -----------------------------------------------------------

BAUD_STEP = 50  # symbol rates are its multiples
WORD = 32  # symbols of a known word


@functools.lru_cache(maxsize=None)
def band_of(lo: int, hi: int, alpha: float, nd: int) -> sc.Band:
    """The single carrier that fills lo..hi Hz."""
    rate = int((hi - lo) / (1 + alpha) // BAUD_STEP) * BAUD_STEP
    g = np.gcd(FS, rate)
    up, down = FS // g, rate // g
    h = np.gcd(2 * down, up)
    b = sc.Band(f"{lo}-{hi}-{alpha:g}-{nd}", 0, alpha, (lo + hi) / 2, up, down, (2 * down // h, up // h), nu=WORD, nd=nd, hdr=0, copy_at=10**6,
                span=max(24, round(3 / alpha)), clip_taps=401, late=40, pad=max(80, 2 * round(3 / alpha) + 16))
    sc.BANDS[b.name] = b
    return b


def windowed_deal(spec, n_cw: int) -> np.ndarray:
    """singlecarrier.deal, round-robin over the codewords of each window."""
    if spec.air.hdr:
        return _deal(spec, n_cw)
    each = spec.sent_bits // spec.bits_per_cu
    b = spec.air
    windows = max(1, round(n_cw * each * (1 + b.nu / b.nd) / b.rate / mv.GROUP_S))
    ends = [n_cw * g // windows for g in range(windows + 1)]
    return np.concatenate([np.arange(p * each, q * each).reshape(-1, each).T.reshape(-1) for p, q in zip(ends, ends[1:]) if q > p])


_deal, sc.deal = sc.deal, windowed_deal


@functools.lru_cache(maxsize=None)
def rrc_frame(alpha, nd, lo, hi, spec):
    """(the mode on this band, codewords, kbit/s with whole blocks)."""
    b = band_of(lo, hi, alpha, nd)
    m = bits_of(spec)
    out = sc.Spec(0, "rrc-" + spec.name, spec.constellation, spec.k, 60.0, 0.0, spec.coded_bits, band=b.name)
    per_s = b.rate * nd / (nd + WORD) * m
    return out, int(SECONDS * per_s) // spec.coded_bits, per_s * spec.k / spec.coded_bits / 1000


def rrc_burst(alpha, nd, lo, hi, spec, tilt, seed):
    spec, n_cw, _ = rrc_frame(alpha, nd, lo, hi, spec)
    rng = np.random.default_rng([7, seed])
    sent = [rng.bytes(codes.payload_bytes(spec)) for _ in range(n_cw)]
    a = sc.symbols(sc.spread(np.stack([codes.encode(spec, p, 0, index=i) for i, p in enumerate(sent)]), spec), spec)
    z = sc.shape(a, 60.0, spec.air)[0]
    x = np.real(z * np.exp(2j * np.pi * spec.air.fc * np.arange(len(z)) / FS))
    if tilt:
        x = np.convolve(x, Z.tilt_fir(spec.air, tilt), "same")
    return sent, x / x.std()


def rrc_clock(y, at, spec, n_cw) -> float:
    """The clocks' offset, samples a sample: how the known words' phase turns along the burst."""
    b = spec.air
    z = sc._resample(y * np.exp(-2j * np.pi * b.fc * np.arange(len(y)) / FS), b)
    z = np.convolve(z, sc._rx_pulse(b), "same")
    is_data, starts, heads = sc.layout(sc.n_data(spec, n_cw), b)
    lens = np.array([np.argmin(is_data[k:]) for k in starts])
    k = np.r_[0, starts + lens]
    i0 = np.rint((at * b.down / b.up + k) * sc.OS).astype(int)
    w = sc.word(b).conj()
    lag = np.arange(-8, 9)
    c = (z[np.clip(i0[:, None, None] + lag[:, None] + sc.OS * np.arange(b.nu), 0, len(z) - 1)] * w).sum(-1)
    c = c[:, np.argmax(np.sum(np.abs(c) ** 2, 0))]
    f = np.arange(-200, 201, 2) * 1e-6 * b.fc  # Hz
    p = np.abs(np.exp(-2j * np.pi * f[:, None] * k / b.rate) @ c) ** 2
    i = int(np.clip(np.argmax(p), 1, len(p) - 2))
    u, v, q = p[i - 1 : i + 2]
    return float(f[i] + np.clip(0.5 * (u - q) / (u - 2 * v + q), -1, 1) * (f[1] - f[0]) if u - 2 * v + q < 0 else f[i]) / b.fc


def read_rrc(y, radio, spec, n_cw, passes, trace=None):
    b = spec.air
    if b.name not in Z.BANDS:
        Z.BANDS[b.name] = b
    y = Z.whiten(y, radio)
    at = PAD + b.samples(b.span) + Z.group_delay(radio, b)
    off = rrc_clock(y, at, spec, n_cw)
    # (played back at the sender's speed: the phase turns by -f for a receiver whose samples come too seldom)
    t = np.arange(len(y)) * (1 - off)
    y = np.interp(t * mv.FINE, np.arange(len(y) * mv.FINE), signal.resample_poly(y, mv.FINE, 1))
    log = []
    got = Z.receive(y, spec, n_cw, round(at / (1 - off)), True, passes, log)
    if trace is not None:
        trace.extend(int(q["ok"].sum()) for q in log)
    return got


# The same signal, a receiver for FM: one channel for the burst, noise by frequency. A data block and the word behind it are a cyclic frame, the
# word ahead being the same.

EARLY, LATE = 24, 48  # receiver samples the channel's taps reach either side of where the burst should be


def frames_deal(spec, nd, blocks, n_cw) -> np.ndarray:
    """Where in frames of nd + WORD symbols the codewords' go, windowed as movable.deal."""
    each, out, at = spec.coded_bits // bits_of(spec), [], 0
    windows = max(1, round(blocks * (nd + WORD) / spec.air.rate / mv.GROUP_S))
    for p in range(windows):
        m = (n_cw * (p + 1) // windows - n_cw * p // windows) * each
        q = round(mv.GOLDEN * m)
        while np.gcd(q, m) != 1:
            q += 1
        out.append(at + np.arange(m) * q % m)
        at += m
    i = np.concatenate(out)
    return i // nd * (nd + WORD) + i % nd


def fmrx_symbols(spec, seed=None):
    """(payloads, blocks, every frame's symbols end to end, deal) of a burst; the symbols no codeword needs are known."""
    nd, m = spec.air.nd, bits_of(spec)
    blocks = int(SECONDS * spec.air.rate) // (nd + WORD)
    n_cw = blocks * nd * m // spec.coded_bits
    a = filler(blocks * (nd + WORD)).reshape(blocks, -1)
    a[:, nd:] = sc.word(spec.air)
    a, at = a.ravel(), frames_deal(spec, nd, blocks, n_cw)
    if seed is None:
        return n_cw, blocks, a, at
    rng = np.random.default_rng([7, seed])
    sent = [rng.bytes(codes.payload_bytes(spec)) for _ in range(n_cw)]
    a[at] = constellation.modulate(np.concatenate([codes.encode(spec, p, 0, index=i) for i, p in enumerate(sent)]).astype(np.uint8), constellation.load(spec.constellation))
    return sent, blocks, a, at


def fmrx_burst(alpha, nd, lo, hi, spec, tilt, seed):
    spec = rrc_frame(alpha, nd, lo, hi, spec)[0]
    sent, _, a, _ = fmrx_symbols(spec, seed)
    z = sc.shape(np.r_[sc.word(spec.air), a], 60.0, spec.air)[0]
    x = np.real(z * np.exp(2j * np.pi * spec.air.fc * np.arange(len(z)) / FS))
    if tilt:
        x = np.convolve(x, Z.tilt_fir(spec.air, tilt), "same")
    return sent, x / x.std()


def read_fmrx(y, radio, spec, passes, trace=None):
    b = spec.air
    Z.BANDS.setdefault(b.name, b)
    n_cw, blocks, fill, deal = fmrx_symbols(spec)
    F_ = b.nd + b.nu
    word_at = np.arange(blocks + 1) * F_
    at = PAD + b.samples(b.span) + Z.group_delay(radio, b)

    def baseband(y, at):
        """Two samples a symbol, the first word's first symbol at sample EARLY + 2 span, or up to an audio sample late."""
        i0 = int(np.floor(at - (EARLY + 2 * b.span) * FS / (sc.OS * b.rate)))
        seg = np.pad(y, (max(0, -i0), 64))[max(i0, 0):]
        return sc._resample(seg * np.exp(-2j * np.pi * b.fc * (np.arange(len(seg)) + i0 - at) / FS) * np.sqrt(2), b)

    off = words_clock(baseband(y, at), b, word_at)
    y = np.interp(np.arange(len(y)) * (1 - off) * mv.FINE, np.arange(len(y) * mv.FINE), signal.resample_poly(y, mv.FINE, 1))
    z = baseband(y, at / (1 - off))
    first = EARLY + 2 * b.span
    z = np.pad(z, (0, max(0, first + sc.OS * (word_at[-1] + b.nu) + 2 * LATE + 4 * b.span - len(z))))
    # the word's answer, over all of them: the data round it are noise there, as much as their pulses reach
    s, g2 = signal.upfirdn(sc._rx_pulse(b), sc.word(b), sc.OS), sc._rx_pulse(b) ** 2
    obs, lags = np.arange(-8, sc.OS * b.nu + 24), np.arange(-EARLY, LATE)
    r = np.mean([z[first + sc.OS * k + obs] for k in word_at], 0)
    i = obs[:, None] - lags + sc.OS * b.span
    S = np.where((i >= 0) & (i < len(s)), s[np.clip(i, 0, len(s) - 1)], 0)
    near = np.r_[-3 * b.span - LATE : 0, b.nu : b.nu + 3 * b.span + LATE]
    k = i[..., None] - sc.OS * near
    leak = np.where((k >= 0) & (k < len(g2)), g2[np.clip(k, 0, len(g2) - 1)], 0).sum(-1)
    power = np.mean(np.abs(z[first : first + sc.OS * word_at[-1]]) ** 2) * sc.OS
    gam = np.full(len(lags), power / len(lags))
    for _ in range(12):  # sparse Bayesian: a tap's power is what it turns out to have
        W = 1 / ((0.02 * power + leak @ gam) / len(word_at))
        C = np.linalg.inv((S.conj().T * W) @ S + np.diag(1 / np.maximum(gam, 1e-9 * power)))
        h = C @ (S.conj().T @ (W * r))
        gam = np.abs(h) ** 2 + np.real(np.diag(C))
    # frames: from the first data symbol, less the word's tail that stands for the prefix
    back = EARLY // 2
    M, nc = sc.OS * F_, int(F_ * (1 + b.rolloff))
    Yf = np.stack([np.fft.fft(z[first + sc.OS * (b.nu + f * F_) - back :][:M]) for f in range(blocks)]) / np.sqrt(M)
    kc = np.arange(nc) - nc // 2
    Y = Yf[:, kc % M]
    _, pw = pulse(nc, F_)
    H = np.exp(-2j * np.pi * kc[:, None] * (lags + back) / M) @ h
    H = H * np.sqrt(np.mean(np.abs(Y) ** 2) / np.mean(np.abs(H * pw) ** 2))  # (its level to the data's)
    nk = np.maximum(mv._smooth(np.mean(np.abs(Y) ** 2, 0) - np.abs(H * pw) ** 2, 31), 0.01 * mv._smooth(np.abs(H * pw) ** 2, 31) + 1e-9)
    E = np.exp(-2j * np.pi * kc[:, None] * (lags + back) / M)
    G = (E.conj().T * pw**2) @ E
    fit = np.linalg.solve(G + 1e-3 * np.trace(G).real / len(G) * np.eye(len(G)), E.conj().T * pw**2)
    pulse_ = sc._rx_pulse(b)

    def linear(a, taps):
        x = signal.upfirdn(pulse_, np.r_[sc.word(b), a], sc.OS)
        x = np.convolve(np.pad(x, (EARLY, M)), np.pad(taps, 0))  # taps[0] is EARLY early
        o = 2 * EARLY + sc.OS * b.span  # of the first symbol, at no delay
        return np.stack([np.fft.fft(x[o + sc.OS * (b.nu + f * F_) - back :][:M]) for f in range(blocks)])[:, kc % M] / np.sqrt(M)

    probe = filler(blocks * F_).reshape(blocks, -1)
    probe[:, b.nd :] = sc.word(b)
    c = cells_of(probe, nc) * (E @ h)
    l = linear(probe.ravel(), h)
    size = np.vdot(c, l) / np.vdot(c, c)
    if os.environ.get("FM_SC_DEBUG"):
        print("cyclic model against the linear one", size, "leak dB", 10 * np.log10(np.mean(np.abs(l / size - c) ** 2) / np.mean(np.abs(c) ** 2)))
    return turbo(Y, np.zeros(Y.shape, complex), np.ones(blocks, bool), F_, fill, H, nk, np.ones(blocks), spec, n_cw, deal, passes, trace,
                 when=((np.arange(blocks) - blocks / 2) * F_ / b.rate, b.fc + kc * b.rate / F_), tidy=lambda q: E @ (fit @ q), leak=lambda a, q: linear(a, fit @ q) / size - cells_of(a.reshape(blocks, -1), nc) * q)


def words_clock(z, b, word_at) -> float:
    """rrc_clock on baseband audio already cut."""
    q = np.convolve(z, sc._rx_pulse(b), "same")
    lag = np.arange(-10, 11)
    i = EARLY + 2 * b.span + sc.OS * word_at[:, None, None] + lag[:, None] + sc.OS * np.arange(b.nu)
    c = (q[np.clip(i, 0, len(q) - 1)] * sc.word(b).conj()).sum(-1)
    c = c[:, np.argmax(np.sum(np.abs(c) ** 2, 0))]
    f = np.arange(-200, 201, 2) * 1e-6 * b.fc
    p = np.abs(np.exp(-2j * np.pi * f[:, None] * word_at / b.rate) @ c) ** 2
    i = int(np.clip(np.argmax(p), 1, len(p) - 2))
    u, v, w = p[i - 1 : i + 2]
    return float(f[i] + np.clip(0.5 * (u - w) / (u - 2 * v + w), -1, 1) * (f[1] - f[0]) if u - 2 * v + w < 0 else f[i]) / b.fc


# --- the cross-check: movable's symbols, spread ------------------------------------------------

def cells_of(s: np.ndarray, nc: int) -> np.ndarray:
    """(blocks, N) symbols -> (blocks, nc) cells."""
    b, w = pulse(nc, s.shape[1])
    return (np.fft.fft(s, axis=1) / np.sqrt(s.shape[1]))[:, b] * w


def burst(arm, alpha, symbol, lo, hi, spec, tilt, seed):
    """(payloads, audio at unit rms)."""
    if arm.startswith("rrc2"):
        return fmrx_burst(alpha, int(symbol), lo, hi, spec, tilt, seed)
    if arm.startswith("rrc"):
        return rrc_burst(alpha, int(symbol), lo, hi, spec, tilt, seed)
    lay, data, per, n_cw, deal, _ = frame(arm, alpha, symbol, lo, hi, spec)
    rng = np.random.default_rng([7, seed])
    sent = [rng.bytes(codes.payload_bytes(spec)) for _ in range(n_cw)]
    coded = np.concatenate([codes.encode(spec, p, 0, index=i) for i, p in enumerate(sent)]).astype(np.uint8)
    pts = constellation.load(spec.constellation)
    s = filler(int(data.sum()) * per)
    s[deal] = constellation.modulate(coded, pts)
    s = s.reshape(-1, per)
    X = np.tile(mv.pilot(lay), (len(data), 1))
    X[data] = s if arm == "ofdm" else cells_of(s, len(lay.carriers))
    size = mv.SYMBOLS[symbol][0]
    S = np.zeros((len(X), size // 2 + 1), complex)
    S[:, lay.carriers] = X * mv.tilt(lay, tilt)
    t = np.fft.irfft(S, size, axis=1)
    x = np.concatenate([t[:, -CP:], t], 1).ravel()
    return sent, x / x.std()


@functools.lru_cache(maxsize=None)
def _filler(n):
    return np.exp(2j * np.pi * np.random.default_rng(9).random(n))


def filler(n: int) -> np.ndarray:
    """What the cells past the last codeword carry: known."""
    return _filler(n).copy()


def resampled(y, lay, data, n):
    """The section's carriers, clocks' offset off (movable.soft's way)."""
    size = mv.SYMBOLS[lay.symbol][0]
    part = np.pad(y, (0, 64))[PAD - CP : PAD + n * (size + CP) + CP]
    off = mv._clock(mv._symbols(part[CP:], lay, n), lay, data)
    t = (CP + np.arange(n * (size + CP)) * (1 + off)) * mv.FINE
    return mv._symbols(np.interp(t, np.arange(len(part) * mv.FINE), signal.resample_poly(part, mv.FINE, 1)), lay, n)


def channel(Y, mean, var, w, g, h=None, first=False):
    """(h, noise by carrier, by block) from cells believed mean +- var, w of them in use (movable.soft's step)."""
    W = w / g[:, None]
    h = np.sum(W * Y * mean.conj(), 0) / np.maximum(np.sum(W * (np.abs(mean) ** 2 + var), 0), 1e-12)
    if first:
        h = mv._even(h)
    e = (np.abs(Y - h * mean) ** 2 + np.abs(h) ** 2 * var) * w
    used = np.maximum(w.sum(0), 1)
    nk = np.maximum(mv._smooth(np.sum(e / g[:, None], 0) / np.maximum(used - 1, 0.5), 15 if first else 9), 1e-20)
    on, g = w.sum(1) > 0, g.copy()
    g[on] = np.maximum(np.sum(e / nk, 1)[on] / w.sum(1)[on], 0.3)
    return h, nk, g


def read_ofdm(y, lay, data, spec, n_cw, deal):
    """Codewords read, [(payload, ok)]: movable.soft on this section."""
    n, nc, pts = len(data), len(lay.carriers), constellation.load(spec.constellation)
    Y = resampled(y, lay, data, n)
    mean, var = np.tile(mv.pilot(lay), (n, 1)), np.zeros((n, nc))
    fill = filler(int(data.sum()) * nc)
    mean[data] = fill.reshape(-1, nc)
    free = np.zeros(len(fill), bool)
    free[deal] = True
    w, g = np.ones((n, nc)), np.ones(n)
    w[data] = ~free.reshape(-1, nc)
    for it in range(mv.ROUNDS):
        h, nk, g = channel(Y, mean, var, w, g, first=it == 0)
        if it == 0:
            full = np.flatnonzero(~data)
            g = np.interp(np.arange(n), full, np.minimum(g[full], 30.0))
        gain = np.maximum(np.abs(h) ** 2, 1e-20)
        L, a, b = mv._demap((Y * h.conj() / gain)[data].ravel()[deal], np.maximum((nk * g[:, None] / gain)[data].ravel()[deal], 1e-6), pts)
        for whole, new in ((mean, a), (var, b)):
            block = whole[data].ravel()
            block[deal] = new
            whole[data] = block.reshape(-1, nc)
        w = np.ones(w.shape)
    return codes.decode_many(spec, L.reshape(n_cw, -1))


def read_sc(y, lay, data, per, spec, n_cw, deal, passes, trace=None):
    n, nc = len(data), len(lay.carriers)
    Y = resampled(y, lay, data, n)
    mean, w = np.tile(mv.pilot(lay), (n, 1)), np.ones((n, nc))
    w[data] = 0
    h, nk, g = channel(Y, mean, np.zeros((n, nc)), w, np.ones(n), first=True)
    full = np.flatnonzero(~data)
    g = np.interp(np.arange(n), full, np.minimum(g[full], 30.0))
    return turbo(Y, mean, data, per, filler(int(data.sum()) * per), h, nk, g, spec, n_cw, deal, passes, trace)


def turbo(Y, mean, data, per, fill, h, nk, g, spec, n_cw, deal, passes, trace=None, tidy=None, leak=None, when=None):
    """Blocks Y (blocks, carriers) of per symbols each (rows not data: known, as mean has them), from a first channel -> [(payload, ok)]. fill: every
    data block's symbols end to end, right where they are known; deal: where the codewords' are. tidy: h to what a channel can be; leak(symbols, h): what of the
    neighbours' pulses is in each block, that a cyclic one has not; when: (each block's time, each carrier's audio frequency), to set the clock again."""
    Y0 = Y
    n, nc, pts, m = len(data), Y.shape[1], constellation.load(spec.constellation), bits_of(spec)
    lb = 1 - 2.0 * constellation.label_bits(m)
    b, pw = pulse(nc, per)
    var, nd = np.zeros((n, nc)), int(data.sum())
    sm, sv = fill.copy(), np.zeros(len(fill))  # what the decoder believes of each symbol
    sm[deal], sv[deal] = 0, 1
    prior = np.zeros((len(deal), m))
    info, ok = np.zeros((n_cw, spec.k), np.uint8), np.zeros(n_cw, bool)
    post = np.zeros((n_cw, spec.coded_bits))

    def look(prior):
        """LMMSE, each block given sm and sv -> (LLRs without the prior, the symbols' means and variances with it)."""
        v = sv.reshape(nd, per).mean(1)[:, None]
        N = nk * g[data][:, None]
        hp = h * pw
        r = (Y[data] - h * cells_of(sm.reshape(nd, per), nc)) * hp.conj() / N
        q = np.zeros((nd, per))
        num = np.zeros((nd, per), complex)
        for i in range(nd):  # (carriers a roll-off apart add: the same bin)
            q[i] = np.bincount(b, np.abs(hp) ** 2 / N[i], per)
            num[i] = np.bincount(b, r[i].real, per) + 1j * np.bincount(b, r[i].imag, per)
        mu = np.mean(q / (1 + v * q), 1)[:, None]
        x = sm.reshape(nd, per) + np.fft.ifft(num / (1 + v * q), axis=1) * np.sqrt(per) / mu
        ev = np.maximum(1 / mu - v, 1e-6) * np.ones((nd, per))
        # clicks: where the errors run over what the block's should be
        d = np.min(np.abs(x[..., None] - pts) ** 2, -1).ravel()
        local = np.convolve(d, np.ones(CLICK) / CLICK, "same").reshape(nd, per)
        ev = ev + np.maximum(local - CLICK_OVER * np.median(d), 0)
        x, ev = x.ravel()[deal], ev.ravel()[deal]
        # with the prior, for the means; the LLRs of the bits from the same sums, the prior taken off
        D = -np.abs(x[:, None] - pts) ** 2 / ev[:, None] + 0.5 * prior @ lb.T
        p = np.exp(D - D.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        one = p @ constellation.label_bits(m).astype(float)
        L = np.log(np.maximum(1 - one, 1e-30)) - np.log(np.maximum(one, 1e-30)) - prior
        mu_ = p @ pts
        return np.clip(L, -40, 40), mu_, np.maximum(p @ np.abs(pts) ** 2 - np.abs(mu_) ** 2, 0)

    def learn(a, v):
        nonlocal h, nk, g, Y
        s, sb = fill.copy(), np.zeros(len(fill))
        s[deal], sb[deal] = a, v
        mean[data] = cells_of(s.reshape(nd, per), nc)
        var[data] = sb.reshape(nd, per).mean(1)[:, None] * pw**2
        if leak:
            Y = Y0 - leak(s, h)
        h, nk, g = channel(Y, mean, var, np.ones((n, nc)), g)
        if tidy:
            h = tidy(h)
            e = np.abs(Y - h * mean) ** 2 + np.abs(h) ** 2 * var
            nk = np.maximum(mv._smooth(np.sum(e / g[:, None], 0) / n, 9), 1e-20)

    for it in range(passes):
        L, a, v = look(prior)
        for _ in range(2 if it == 0 else 1):  # the channel from every symbol as the demapper believes it
            learn(a, v)
            L, a, v = look(prior)
            if when:
                C = Y * (h * mean).conj() / nk
                e = np.arange(-20, 20.1, 0.5) * 1e-6
                turn = lambda q: np.exp(-2j * np.pi * q * np.outer(*when))  # noqa: E731
                best_ = e[np.argmax([np.sum(C * turn(q)).real for q in e])]
                Y0 = Y0 * turn(best_)
                learn(a, v)
                L, a, v = look(prior)
        soft = L.reshape(n_cw, -1)
        for i in np.flatnonzero(~ok):
            info[i], ok[i], post[i] = codes.decode_posterior(spec, soft[i])
            if ok[i]:
                post[i] = 40 * (1 - 2.0 * codes.encode_info(spec, info[i : i + 1])[0])
        if trace is not None:
            trace.append(int(ok.sum()))
        if ok.all() or it == passes - 1:
            break
        P = np.clip(post.reshape(-1, m), -40, 40)
        prior = np.where(np.repeat(ok, spec.coded_bits // m)[:, None], P, np.clip(P - L, -40, 40))
        lp = 0.5 * P @ lb.T
        p = np.exp(lp - lp.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        e = p @ pts
        sm[deal], sv[deal] = e, np.maximum(p @ np.abs(pts) ** 2 - np.abs(e) ** 2, 1e-6)
        learn(e, sv[deal])
    return codes.payloads(spec, info, ok)


@functools.lru_cache(maxsize=None)
def drive(arm, alpha, symbol, radio, spec, tilt) -> float:
    """Hz rms: what 15 kHz occupied, 26 dB down, allows this waveform on this radio."""
    x = burst(arm, alpha, symbol, *BAND[radio], spec, tilt, 0)[1]
    return F.drive_for_bandwidth(x, radio, WIDTH_HZ, "db26")[0]


def widest(arm, alpha, symbol, radio, spec, tilt):
    """drive, by the constellation's size alone: one of its codes stands for all."""
    same = next(s for s in specs(arm) if bits_of(s) == bits_of(spec))
    return drive(arm, alpha, symbol, radio, same, tilt)


@functools.lru_cache(maxsize=None)
def delay(radio: str) -> int:
    from scripts.fm_format_study import delay as d

    return d(radio, *BAND[radio])


def trial(arm, alpha, passes, symbol, radio, cond, cnr, tilt, back, spec, t, trace=None) -> tuple[int, int, float]:
    """(codewords read, sent, kbit/s if all are)."""
    sent, x = burst(arm, alpha, symbol, *BAND[radio], spec, tilt, t)
    name, mhz = (cond.split("@") + ["146"])[:2]
    ch = F.FmChannel(name, radio, cnr, seed=t, duration_s=6.0, carrier_mhz=float(mhz), drive_dev_hz=widest(arm, alpha, symbol, radio, spec, tilt) * 10 ** (-back / 20),
                     ppm=float(np.random.default_rng(t).uniform(-PPM, PPM)))
    y = ch.apply(np.concatenate([np.zeros(PAD), x, np.zeros(PAD)]))
    if arm.startswith("rrc"):
        on, n_cw, kbps = rrc_frame(alpha, int(symbol), *BAND[radio], spec)
        got = read_fmrx(y, radio, on, passes, trace) if arm.startswith("rrc2") else read_rrc(y, radio, on, n_cw, passes, trace)
        return sum(ok and p == s for (p, ok), s in zip(got, sent)), len(sent), kbps
    lay, data, per, n_cw, deal, kbps = frame(arm, alpha, symbol, *BAND[radio], spec)
    y = np.roll(y, -delay(radio))
    got = read_ofdm(y, lay, data, spec, n_cw, deal) if arm == "ofdm" else read_sc(y, lay, data, per, spec, n_cw, deal, passes, trace)
    return sum(ok and p == s for (p, ok), s in zip(got, sent)), len(sent), kbps


def full(arm, alpha, symbol, radio, spec) -> float:
    return rrc_frame(alpha, int(symbol), *BAND[radio], spec)[2] if arm.startswith("rrc") else frame(arm, alpha, symbol, *BAND[radio], spec)[5]


def job(a):
    """One path: from the fastest code down, until one is read whole; those under it would be too."""
    arm, alpha, passes, symbol, radio, cond, tilt, back, cnrs, t = a
    rows, order = [], sorted(specs(arm), key=lambda s: -s.k / s.coded_bits * bits_of(s))
    lo = 0  # (more CNR: no slower than it was less 2)
    for cnr in sorted(cnrs, reverse=True):
        clean, first = False, None
        for i, s in enumerate(order):
            if i < lo:
                continue
            read, sent, kbps = trial(arm, alpha, passes, symbol, radio, cond, cnr, tilt, back, s, t) if not clean else (1, 1, full(arm, alpha, symbol, radio, s))
            rows.append((arm, alpha, passes, symbol, radio, cond, tilt, back, cnr, t, s.name, round(kbps, 3), read, sent))
            clean = clean or read == sent
            first = i if read and first is None else first
        if cond == "static" and first is not None:
            lo = max(lo, first - 2)
    return rows


def table(rows) -> dict:
    """{(arm.. cond, tilt, back): {cnr: {trial: {code: (kbps, share read)}}}}"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for r in rows:
        out[tuple(r[:8])][float(r[8])][int(r[9])][r[10]] = (float(r[11]), int(r[12]) / int(r[13]))
    return out


def best(at: dict) -> tuple[float, str]:
    """kbit/s of the code that carries most over these trials."""
    got = defaultdict(list)
    for q in at.values():
        for c, (k, p) in q.items():
            got[c].append(k * p)
    return max((sum(v) / len(at), c) for c, v in got.items())


def save(name, jobs, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    began = time.time()
    with (OUT / f"{name}.csv").open("w", newline="") as fh, ProcessPoolExecutor(workers) as ex:
        w = csv.writer(fh)
        w.writerow(COLS)
        for rows in ex.map(job, jobs):
            w.writerows(rows)
    print(f"{name}: {len(jobs)} jobs, {time.time() - began:.0f} s", flush=True)


def load(name):
    return [r for n in name.split(",") for r in list(csv.reader((OUT / f"{n}.csv").open()))[1:]]


CNRS = {"static": tuple(range(6, 25, 2)), "": tuple(range(8, 33, 6))}


def places(radio, backs) -> list:
    """Tilts and back-offs worth trying: a mic radio's limiter wants less level, a flat one's width is all there is."""
    return [(-3.0, b) for b in backs or ((0.0, 3.0, 5.0, 8.0, 11.0) if radio == "mic-narrow" else (0.0, 1.5, 3.0))] if F.RADIOS[radio].path == "mic" else [(0.0, 0.0), (3.0, 0.0)]


def arm_of(text: str) -> tuple:
    """"sc:0.125:3:slow" -> (arm, alpha, passes, symbol)"""
    q = text.split(":")
    return q[0], float(q[1]), int(q[2]), q[3]


def tune(a):
    jobs = [(*arm_of(m), r, c, tilt, back, CNRS.get(c.split("@")[0], CNRS[""]), t) for t in range(a.seed, a.seed + a.trials) for m in a.arms for r in a.radios
            for c in a.conditions for tilt, back in places(r, a.backs)]
    save(a.out, jobs, a.workers)


def picked(name) -> dict:
    """{(arm.. cond): {cnr: (kbit/s, tilt, back, code)}} the best there."""
    out = defaultdict(dict)
    for k, cnrs in table(load(name)).items():
        for cnr, at in cnrs.items():
            kbps, code = best(at)
            if kbps > out[k[:6]].get(cnr, (-1,))[0]:
                out[k[:6]][cnr] = kbps, float(k[6]), float(k[7]), code
    return out


def run(a):
    """Fresh seeds at what tune (--by) picked; the code is still each CNR's best."""
    jobs = [(k[0], float(k[1]), int(k[2]), k[3], k[4], k[5], tilt, back, (cnr,), t) for k, q in picked(a.by).items() for cnr, (_, tilt, back, _) in q.items()
            for t in range(a.seed, a.seed + a.trials)]
    save(a.out, jobs, a.workers)


def curve(rows) -> dict:
    """{(arm.. cond): (cnrs, kbit/s)} over whatever place each CNR had."""
    got = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for k, q in table(rows).items():
        for cnr, at in q.items():
            got[k[:6]][cnr].update(at)
    return {k: (sorted(q), [best(q[c]) for c in sorted(q)]) for k, q in got.items()}


def shift(c0, y0, c1, y1) -> float:
    """dB less CNR that (c1, y1) needs than (c0, y0), the mean over the rates both reach."""
    up = lambda y: np.maximum.accumulate(np.asarray(y) + 1e-6 * np.arange(len(y)))  # noqa: E731
    y0, y1 = up(y0), up(y1)
    r = np.linspace(max(y0[0], y1[0]), 0.98 * min(y0[-1], y1[-1]), 40)
    return float(np.mean(np.interp(r, y0, c0) - np.interp(r, y1, c1)))


def report(a):
    """kbit/s by CNR, and each arm against the first named."""
    got = {k: (c, [q[0] for q in v], [q[1] for q in v]) for k, (c, v) in (curve(load(a.out)) if not a.picks else {k: (sorted(q), [(q[c][0], q[c][3]) for c in sorted(q)])
           for k, q in picked(a.out).items()}).items()}
    for radio, cond in dict.fromkeys((k[4], k[5]) for k in got):
        here = {":".join(k[:4]): v for k, v in got.items() if k[4:] == (radio, cond)}
        base = next((m for m in a.arms or [] if m in here), next(iter(here)))
        cnrs = here[base][0]
        print(f"\n| {radio}, {cond} | " + " | ".join(f"{c:g}" for c in cnrs) + " | rate | dB |\n|---|" + "---:|" * (len(cnrs) + 2))
        for m, (c, y, _) in here.items():
            ratio = np.mean([q / p for p, q in zip(here[base][1], y) if p > 0.5]) if c == cnrs else np.nan
            print(f"| {m} | " + " | ".join(f"{v:.1f}" for v in y) + f" | {100 * (ratio - 1):+.0f}% | {shift(cnrs, here[base][1], c, y):+.1f} |")


def knee_job(a):
    (arm, alpha, passes, symbol), radio, cond, code, tilt, back, cnrs, t = a
    spec, out = config.SUBMODES[code], []
    for c in cnrs:
        began, trace = time.process_time(), []
        read, sent, _ = trial(arm, alpha, passes, symbol, radio, cond, c, tilt, back, spec, t, trace)
        out.append((":".join(map(str, a[0])), radio, cond, code, tilt, back, c, t, sent - read, sent, len(trace) or 1, round(time.process_time() - began, 3)))
    return out


def knees(a):
    """The same codes in both waveforms: 10% and 1% points, each at the best tilt and back-off of its own."""
    mid = {"mic": (5, 7, 10, 12, 15, 17), "mic-narrow": (7, 9, 13, 16, 19, 23), "flat-4k": (5, 7, 10, 12, 14, 16), "flat": (7, 10, 15, 17, 20, 22)}
    named = ("fm-16qam-r41", "fm-64l-r50", "fm-64l-r80", "fm-256l-r67", "fm-256l-r80", "fm-256l-r87")
    jobs = [(arm_of(m), r, c, code, tilt, back, tuple(range(x - 4, x + 4)), t) for t in range(a.seed, a.seed + a.trials) for m in a.arms for r in a.radios for c in a.conditions
            for code, x in zip(named, mid[r]) if a.codes is None or code in a.codes for tilt, back in places(r, a.backs)]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{a.out}.csv").open("w", newline="") as fh, ProcessPoolExecutor(a.workers) as ex:
        w = csv.writer(fh)
        w.writerow(("arm", "radio", "cond", "code", "tilt", "back", "cnr", "trial", "lost", "sent", "passes", "cpu"))
        for rows in ex.map(knee_job, jobs, chunksize=2):
            w.writerows(rows)
    knees_report(a)


def point(cnrs, fail, level):
    bad = [i for i, f in enumerate(fail) if f > level]
    if not bad:
        return float(cnrs[0]) - 0.5
    i = bad[-1]
    return np.inf if i == len(cnrs) - 1 else float(np.interp(level, [fail[i + 1], fail[i]], [cnrs[i + 1], cnrs[i]]))


def knees_report(a):
    got = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0.0, 0])))
    for r in load(a.out):
        c = got[r[1], r[2], r[3], r[0]][float(r[4]), float(r[5])][int(r[6])]
        for i, v in enumerate((int(r[8]), int(r[9]), int(r[10]), float(r[11]), 1)):
            c[i] += v
    arms = list(dict.fromkeys(k[3] for k in got))
    print("| radio | code | " + " | ".join(arms) + " | gain, dB |\n" + "|---" * (len(arms) + 3) + "|")
    for radio, cond, code in dict.fromkeys(k[:3] for k in got):
        cell, ten = [], []
        for m in arms:
            opts = []
            for place, q in got[radio, cond, code, m].items():
                cs = sorted(q)
                f = [q[c][0] / q[c][1] for c in cs]
                p10 = point(cs, f, 0.1)
                at = next((c for c in cs if c >= p10 + 1), cs[-1])
                opts.append((p10, point(cs, f, 0.01), place, q[at][2] / q[at][4], q[at][3] / q[at][4]))
            o = min(opts)
            ten.append(o[0])
            cell.append(f"{o[0]:.1f} / {o[1]:.1f} ({o[2][0]:+g}, {o[2][1]:g}; {o[3]:.1f})")
        print(f"| {radio}, {cond} | {code[3:]} | " + " | ".join(cell) + " | " + " / ".join(f"{ten[0] - v:+.1f}" for v in ten[1:]) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tune", "run", "report", "knees", "knees-report"])
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--radios", nargs="+", default=list(BAND))
    ap.add_argument("--conditions", nargs="+", default=["static"])
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--seed", type=int, default=81000)
    ap.add_argument("--codes", nargs="+")
    ap.add_argument("--backs", nargs="+", type=float)
    ap.add_argument("--by")
    ap.add_argument("--picks", action="store_true", help="a tune file, each CNR at its best place")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"tune": tune, "run": run, "report": report, "knees": knees, "knees-report": knees_report}[a.what](a)


if __name__ == "__main__":
    main()
