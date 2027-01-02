"""FM bursts whose data go on a band the receiver chose (issue #677, docs/fm-adaptive.md; FM protocol 7).
receiver.Receiver takes them if its Accept.movable_s asks for them, arq.phy.MovableRx decodes them and arq.place chooses. Native: movable/movable.hpp.

On air:

    w's preamble | w's header | w pilot | second word | data section

The opening stays on w's carriers (950..2100 Hz), which every radio passes. Its header is an ordinary w one whose submode is one of
HEADERS, numbers that no w mode has: they say that a second word follows, and the data's symbol. The codeword count is in its usual
place. The second word is made as a header is (ten bits, a CRC-6, w's header code, w's header_syms symbols): a code of CODES, a band of BANDS.

The data section is OFDM on its band's carriers: SYMBOLS has the samples a symbol and how far apart the pilot symbols are; the
first symbol is a pilot and so is the last. Codewords go in groups of about GROUP_S of air, so that a receiver can decode
the first ones before the burst's end; a group's cells run on from the last one's, and its codewords are dealt all over them (deal).
Cells that no codeword needs carry pilots.

The sender's tilt and level are the receiver's to ask for and nobody's to be told of: the pilots show them.

Receiver: the radios' audio response is fixed, so one channel estimate serves the burst, each symbol weighted by its own noise (an FM
click, a dropout). It is made from the pilots, evened over EVEN carriers, then ROUNDS - 1 times more from what the demapper believes of every cell. The
sample clocks' offset is fitted on the pilots and the audio resampled: 60 ppm turns 6 kHz by a third of a turn in a second. While a burst
arrives its groups are read one by one, each once the pilot behind it is in (ready): an offset takes two pilots to see.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal

from . import codes, config, constellation, modem
from .config import FS, NCP, NSYM, SUBMODES, M
from .waveform import dsp, ofdm
from .waveform.sync import SyncError

OPENING = "w"
LOWS = (300, 450, 600, 900)  # Hz
TOPS = (2000, 2400, 2750, 3150, 3700, 4300, 5000, 5650, 6400)
BANDS = tuple((lo, hi) for lo in LOWS for hi in TOPS)  # its place here is its number in the second word
# symbol name: (samples, symbols from one pilot to the next). 40 ms with few pilots carries 11 to 18% more on static paths, 20 ms is better
# on mobile ones at low CNR (scripts/fm_format_study.py, seeds 69000+)
SYMBOLS = {"fast": (320, 6), "slow": (640, 24)}
CP = NCP  # samples of prefix, either symbol: 2 ms
HEADERS = {13: "fast", 14: "slow"}  # the opening's header submode -> the data's symbol
# One ladder for every band, slowest first
CODES = tuple(n for n, s in sorted(SUBMODES.items(), key=lambda q: q[1].index) if s.band == "fm")
# The second word's last two codes, not sent yet: 1024 points at r.80 and r.87 of 4320 bits, worth up to 25% between clean radios
# (scripts/fm_dense_study.py). A burst that names one is a movable burst that this version cannot read.
RESERVED = ("1024-r80", "1024-r87")
assert config.PROFILE != "fm" or len(CODES) + len(RESERVED) == 16
GROUP_S = 1.0
GOLDEN = (math.sqrt(5) - 1) / 2
TILT_REF_HZ = 1000.0
ROUNDS = 4
EVEN = 9  # carriers the first channel estimate is averaged over: of 1, 3, 5 and 9 the best at the slowest code (0.5 to 1 dB) and level at the fastest
CLOCK_PPM, CLOCK_STEP_PPM = 200.0, 2.0  # offsets looked at: two sound cards were 100 to 300 ppm apart on air, most are under 100
FINE = 16  # the resampler's table: straight lines between samples this much closer are 50 dB down at 6 kHz
OPENING_HEADROOM_DB = 2.0  # as QPSK data are


@dataclass(frozen=True)
class Layout:
    """What a burst's two header words say of its data, the codeword count apart."""

    low: int
    top: int
    symbol: str  # of SYMBOLS
    code: str  # of CODES

    def __post_init__(self):
        if (self.low, self.top) not in BANDS or self.symbol not in SYMBOLS or self.code not in CODES:
            raise ValueError(f"no such layout: {self}")

    @property
    def spec(self) -> config.SubmodeSpec:
        return SUBMODES[self.code]

    @property
    def bits(self) -> int:
        """A cell."""
        return constellation.bits_per_symbol(constellation.load(self.spec.constellation))

    @property
    def carriers(self) -> np.ndarray:
        """Numbers on its symbol's grid, FS / samples Hz apart."""
        n = SYMBOLS[self.symbol][0]
        return np.arange(-(-self.low * n // FS), self.top * n // FS + 1)


TOP_MOST = {1: 3150, 2: 6400}  # Hz, by bandwidth cap code (arq.modes.CAP_HZ): NARROW, WIDE
PLAIN = {1: (450, 3150), 2: (300, 5650)}  # by the same, a burst's band when no receiver has asked: broadcasts, KISS, bulk


def plain(cap: int, code: str) -> Layout:
    return Layout(*PLAIN[2 if cap == 2 else 1], "fast", code)


@lru_cache(maxsize=None)
def shape(lay: Layout, n_cw: int) -> np.ndarray:
    """(symbols,) bool: True for data. The fewest that hold the codewords."""
    need = -(-n_cw * lay.spec.coded_bits // lay.bits)
    n_data, every = -(-need // len(lay.carriers)), SYMBOLS[lay.symbol][1]
    out = []
    while sum(out) < n_data:
        out.append(len(out) % every != 0)
    return np.array(out + [False])


def data_samples(lay: Layout, n_cw: int) -> int:
    return len(shape(lay, n_cw)) * (SYMBOLS[lay.symbol][0] + CP)


def opening_samples() -> int:
    """From the preamble's first sample to the data section's."""
    b = config.BANDS[OPENING]
    return b.preamble_samples + modem.header_samples(OPENING) + (1 + b.header_syms) * NSYM


def burst_seconds(lay: Layout, n_cw: int) -> float:
    return (config.LEADIN_SAMPLES + opening_samples() + data_samples(lay, n_cw) + config.LEADOUT_SAMPLES) / FS


def groups(lay: Layout, n_cw: int) -> list[int]:
    """Codewords up to each group's end."""
    size, every = SYMBOLS[lay.symbol]
    a_second = FS / (size + CP) * (1 - 1 / every) * len(lay.carriers)
    per = max(1, round(GROUP_S * a_second * lay.bits / lay.spec.coded_bits))
    return [per * g for g in range(1, max(1, n_cw // per))] + [n_cw]  # (what is left over joins the last)


@lru_cache(maxsize=64)
def deal(lay: Layout, n_cw: int) -> np.ndarray:
    """The data cell, counted along the section, of each of the codewords' cells in order. Within a group of N the i-th goes to cell i s mod N, s
    near the golden section of N: any run of them is spread evenly over the group's time, and falls on all its carriers."""
    each, out, at = lay.spec.coded_bits // lay.bits, [], 0
    for end in groups(lay, n_cw):
        n = end * each - at
        s = round(GOLDEN * n)
        while math.gcd(s, n) != 1:
            s += 1
        out.append(at + np.arange(n) * s % n)
        at += n
    return np.concatenate(out)


@lru_cache(maxsize=64)
def ready(lay: Layout, n_cw: int) -> tuple[tuple[int, int], ...]:
    """Per group: (codewords up to its end, symbols of the section that reading them takes: to the pilot behind their last cell)."""
    data, each = shape(lay, n_cw), lay.spec.coded_bits // lay.bits
    row, full = np.cumsum(data), np.flatnonzero(~data)
    out = []
    for end in groups(lay, n_cw):
        last = np.searchsorted(row, -(-end * each // len(lay.carriers)))  # the symbol of its last cell
        out.append((end, int(full[np.searchsorted(full, last)]) + 1))
    return tuple(out)


def pilot(lay: Layout) -> np.ndarray:
    """(carriers,) a pilot symbol: unit cells whose phases go as the square of their number, which keeps the peak low."""
    i = np.arange(len(lay.carriers))
    return np.exp(1j * np.pi * (i * i % (2 * len(i))) / len(i))


def second_word(lay: Layout) -> int:
    v = CODES.index(lay.code) << 6 | BANDS.index((lay.low, lay.top))
    return v << 6 | modem.crc6(v)


def _word_cells(word: int) -> np.ndarray:
    return constellation.modulate((modem._word_bits(word) @ modem.header_code(OPENING)) % 2, modem.QPSK).reshape(-1, config.BANDS[OPENING].nc)


@lru_cache(maxsize=None)
def _second_words() -> tuple[np.ndarray, np.ndarray]:
    """(every second word there is, RESERVED's too, their +-1 codewords)."""
    words = np.array([(c << 6 | b) << 6 | modem.crc6(c << 6 | b) for c in range(len(CODES) + len(RESERVED)) for b in range(len(BANDS))])
    return words, modem._signs(words, OPENING)


# --- transmit -------------------------------------------------------------------------

def tilt(lay: Layout, db_oct: float) -> np.ndarray:
    """(carriers,) amplitudes, unit power on the mean."""
    g = (lay.carriers * FS / SYMBOLS[lay.symbol][0] / TILT_REF_HZ) ** (db_oct / (20 * math.log10(2)))
    return g / np.sqrt(np.mean(g**2))


@lru_cache(maxsize=64)
def _opening(symbol: str, n_cw: int, word: int) -> np.ndarray:
    b = ofdm.band(OPENING)
    sub = next(i for i, s in HEADERS.items() if s == symbol)
    first = constellation.modulate(modem.header_bits(sub, n_cw, OPENING), modem.QPSK).reshape(-1, b.nc)
    x = np.concatenate([b.preamble_waveform(), b.modulate_symbols(np.concatenate([first, b.pilot[None], _word_cells(word)]))])
    return dsp.tx_condition(x, OPENING_HEADROOM_DB, bandpass=b.spec.tx_bandpass)


def cells(coded: np.ndarray, lay: Layout) -> np.ndarray:
    """(n_cw, coded_bits) -> (symbols, carriers), pilots included."""
    data, k = shape(lay, len(coded)), lay.carriers
    X = np.tile(pilot(lay), (len(data), 1))
    block = X[data].ravel()
    block[deal(lay, len(coded))] = constellation.modulate(coded.reshape(-1).astype(np.uint8), constellation.load(lay.spec.constellation))
    X[data] = block.reshape(-1, len(k))
    return X


def modulate(payloads: list[bytes], lay: Layout, rvs=None, tilt_db_oct: float = 0.0, level_db: float = 0.0) -> np.ndarray:
    """Codeword payloads -> modulate_coded's audio; rvs as modem.modulate's."""
    if not payloads:
        raise ValueError("a burst of no codewords")
    return modulate_coded(np.stack([codes.encode(lay.spec, p, rv, index=i) for i, (p, rv) in enumerate(zip(payloads, rvs or [0] * len(payloads)))]),
                          lay, tilt_db_oct, level_db)


def modulate_coded(coded: np.ndarray, lay: Layout, tilt_db_oct: float = 0.0, level_db: float = 0.0) -> np.ndarray:
    """(n_cw, coded_bits) -> audio. The opening is at unit rms, the data at level_db from that."""
    if not 1 <= len(coded) <= config.max_codewords(OPENING):
        raise ValueError(f"1..{config.max_codewords(OPENING)} codewords per burst, got {len(coded)}")
    n, k = SYMBOLS[lay.symbol][0], lay.carriers
    S = np.zeros((len(shape(lay, len(coded))), n // 2 + 1), complex)
    S[:, k] = cells(coded, lay) * tilt(lay, tilt_db_oct)
    s = np.fft.irfft(S, n, axis=1) * n / math.sqrt(2 * len(k)) * 10 ** (level_db / 20)
    return np.concatenate([np.zeros(config.LEADIN_SAMPLES), _opening(lay.symbol, len(coded), second_word(lay)),
                           np.concatenate([s[:, -CP:], s], 1).ravel(), np.zeros(config.LEADOUT_SAMPLES)])


# --- receive --------------------------------------------------------------------------

def _first_word(r: modem.HeaderRead) -> tuple[int, int, float, np.ndarray]:
    """What _read_header read, as one of HEADERS -> (submode, codewords, score, the channel over the opening)."""
    words, signs = _first_words()
    h = (r["h_pre"] + r["h_first"]) / 2
    soft = constellation.llr(r["y"], np.broadcast_to(h, r["y"].shape), np.ones(r["y"].shape), modem.QPSK)
    corr = signs @ soft.astype(np.float32)
    i = int(np.argmax(corr))
    v = int(words[i]) >> 6
    # the header's cells are known now: the channel from them too, for the second word
    seen = np.concatenate([r["y"] * _word_cells(int(words[i])).conj(), r["h_pre"][None], r["h_first"][None]])
    return v >> 6, (v & 63) + 1, float(corr[i] / (np.sqrt(np.sum(soft**2) * soft.size) + 1e-12)), seen.mean(0)


@lru_cache(maxsize=None)
def _first_words() -> tuple[np.ndarray, np.ndarray]:
    v = np.array([sub << 6 | n for sub in HEADERS for n in range(config.max_codewords(OPENING))])
    words = v << 6 | np.array([modem.crc6(int(q)) for q in v])
    return words, modem._signs(words, OPENING)


def find(x: np.ndarray, S: np.ndarray | None = None) -> dict | None:
    """The first burst of this kind in x, from its opening alone: spec and layout, n_cw, start (the preamble's first sample), at (the data
    section's), end, score (the weaker word's), in receiver.Receiver's terms (family "movable"). Of the places the preamble detector offers
    and a repeat or two either side, the one whose two words read best; an ordinary w header that reads better than the first word wins over it.
    S: a stream's detection statistic for x's starts (sync.StreamDetector). SyncError: none. None: there is one and it has not all arrived; its
    first word must keep others from reading its opening as an ordinary burst's. Or it is one of RESERVED's: "layout" is then None."""
    z = dsp.to_baseband(np.asarray(x, dtype=np.float64))
    b = ofdm.band(OPENING)
    acq = modem._sync.acquire(z, band=b, S=S)  # (SyncError: no preamble)
    words, signs = _second_words()
    best, coming = None, 0.0
    first_end = b.spec.preamble_samples + modem.header_samples(OPENING) + NSYM
    for start, _ in [(acq.preamble_start, acq.freq_offset)] + acq.alternatives:  # (an FM receiver's audio has no frequency offset: noise)
        for i in (0, -1, 1, -2, 2):
            at = start + i * M
            if not 0 <= at <= len(z) - first_end:
                continue
            r = modem._read_header(z, at, OPENING)
            sub, n_cw, score, h = _first_word(r)
            if score < modem.HEADER_MIN_SCORE[OPENING] or r["hdr"] is not None and r["score"] > score:
                continue
            if at > len(z) - opening_samples():
                coming = max(coming, score)
                continue
            t = r["p0"] + NSYM * (1 + np.arange(b.spec.header_syms)) + NCP
            y = np.array([b.demod_window(z, int(q), modem.HEADER_BACKOFF) for q in t])
            soft = constellation.llr(y, np.broadcast_to(h, y.shape), np.ones(y.shape), modem.QPSK)
            corr = signs @ soft.astype(np.float32)
            j = int(np.argmax(corr))
            score = min(score, float(corr[j] / (np.sqrt(np.sum(soft**2) * soft.size) + 1e-12)))
            if score >= modem.HEADER_MIN_SCORE[OPENING] and (best is None or score > best[0]):
                best = score, at, sub, n_cw, int(words[j]) >> 6
    if best is None or coming > best[0]:
        if coming:
            return None
        raise SyncError("no movable burst's header")
    score, start, sub, n_cw, v = best
    got = dict(family="movable", n_cw=n_cw, start=start, at=start + opening_samples(), score=score, band=OPENING, cfo=0.0)
    if v >> 6 >= len(CODES):
        return dict(got, layout=None, spec=None, end=got["at"])
    lay = Layout(*BANDS[v & 63], HEADERS[sub], CODES[v >> 6])
    return dict(got, layout=lay, spec=lay.spec, end=got["at"] + data_samples(lay, n_cw))


PILOTS_MIN = 0.45  # pilots_there over it: a pilot symbol, not noise (23 carriers of it: 0.4 in 1 of 100) nor data


def pilots_there(x: np.ndarray, got: dict) -> tuple[int, float]:
    """(pilot symbols of the section that x holds, how alike the newest's neighbouring carriers are with the pilot's phases off, 0..1)."""
    lay = got["layout"]
    size, full = SYMBOLS[lay.symbol][0], np.flatnonzero(~shape(lay, got["n_cw"]))
    at = got["at"] + full * (size + CP)
    at = at[(at >= 0) & (at + size + CP <= len(x))]
    if not len(at):
        return 0, 0.0
    H = np.fft.rfft(x[at[-1] + CP // 2 : at[-1] + CP // 2 + size])[lay.carriers] * pilot(lay).conj()
    d = H[1:] * H[:-1].conj()
    return len(at), float(np.abs(d.sum()) / max(np.abs(d).sum(), 1e-30))


def _symbols(x: np.ndarray, lay: Layout, n: int) -> np.ndarray:
    """(n, carriers) from audio that starts with the section; each window half a prefix early."""
    size = SYMBOLS[lay.symbol][0]
    return np.fft.rfft(x[: n * (size + CP)].reshape(n, size + CP)[:, CP // 2 : CP // 2 + size], axis=1)[:, lay.carriers]


def _clock(Y: np.ndarray, lay: Layout, data: np.ndarray) -> float:
    """The sample clocks' offset, samples a sample: the one that lines the pilots up best."""
    size = SYMBOLS[lay.symbol][0]
    H, t = Y[~data] * pilot(lay).conj(), np.flatnonzero(~data) * (size + CP)
    tried = np.arange(-CLOCK_PPM, CLOCK_PPM + 1, CLOCK_STEP_PPM) * 1e-6
    p = np.array([np.sum(np.abs((H * np.exp(2j * np.pi * q * np.outer(t, lay.carriers) / size)).sum(0)) ** 2) for q in tried])
    i = int(np.clip(np.argmax(p), 1, len(p) - 2))
    a, b, c = p[i - 1 : i + 2]
    # (never past the neighbours: a peak at the edge, of a burst cut short, has no top to fit)
    return float(tried[i] + (np.clip(0.5 * (a - c) / (a - 2 * b + c), -1, 1) * CLOCK_STEP_PPM * 1e-6 if a - 2 * b + c < 0 else 0.0))


def _smooth(v: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(np.pad(v, n // 2, mode="edge"), np.ones(n) / n, "valid")


def _even(h: np.ndarray) -> np.ndarray:
    """h averaged over EVEN carriers, the burst's delay (its phase's slope) taken out meanwhile."""
    turn = np.exp(1j * np.angle(np.sum(h[1:] * h[:-1].conj())) * np.arange(len(h)))
    return _smooth(h * turn.conj(), EVEN) * turn


def _demap(x: np.ndarray, v: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cells x of noise v -> their bits' LLRs, and each cell's mean and variance."""
    m = constellation.bits_per_symbol(pts)
    d = -np.abs(x[:, None] - pts) ** 2 / v[:, None]
    p = np.exp(d - d.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    one = p @ constellation.label_bits(m).astype(float)
    mean = p @ pts
    return np.log(np.maximum(1 - one, 1e-30)) - np.log(np.maximum(one, 1e-30)), mean, np.maximum(p @ np.abs(pts) ** 2 - np.abs(mean) ** 2, 0)


def soft(x: np.ndarray, got: dict, partial: bool = False) -> dict:
    """find's result -> that and llr (n_cw, coded_bits), snr (carriers,) each carrier's over noise and distortion, clock_ppm,
    symbol_noise (symbols,) each symbol's noise over the burst's, and ready, the codewords read. partial: x holds the burst only so far; the groups that are
    in are read, the other codewords' llr is 0. SyncError: not all in, or no group yet."""
    lay, n_cw = got["layout"], got["n_cw"]
    size, data, n_ready = SYMBOLS[lay.symbol][0], shape(lay, n_cw), n_cw
    if got["end"] > len(x):
        inside = [q for q in ready(lay, n_cw) if got["at"] + q[1] * (size + CP) <= len(x)] if partial else []
        if not inside:
            raise SyncError("burst runs past the buffer")
        n_ready, n = inside[-1]
        data = data[:n]
    n, k, pts = len(data), lay.carriers, constellation.load(lay.spec.constellation)
    margin = CP
    part = np.pad(np.asarray(x, float), (margin, margin))[got["at"] : got["at"] + n * (size + CP) + 2 * margin]  # the section and `margin` either side
    off = _clock(_symbols(part[margin:], lay, n), lay, data)
    t = (margin + np.arange(n * (size + CP)) * (1 + off)) * FINE
    Y = _symbols(np.interp(t, np.arange(len(part) * FINE), signal.resample_poly(part, FINE, 1)), lay, n)
    at = deal(lay, n_cw)
    here = at < int(data.sum()) * len(k)  # (of a partial burst; the next group's first cells among them, which the estimate can use)
    at = at[here]
    mean = np.tile(pilot(lay), (n, 1))  # what is believed of each cell; var: how far that may be out
    var = np.zeros(mean.shape)
    free = np.zeros(int(data.sum()) * len(k), bool)
    free[at] = True
    unknown = np.zeros(mean.shape, bool)
    unknown[data] = free.reshape(-1, len(k))
    w, g = (~unknown).astype(float), np.ones(n)  # cells in use; each symbol's noise over the burst's
    for it in range(ROUNDS):
        W = w / g[:, None]
        h = np.sum(W * Y * mean.conj(), 0) / np.maximum(np.sum(W * (np.abs(mean) ** 2 + var), 0), 1e-12)
        if it == 0:
            h = _even(h)
        e = (np.abs(Y - h * mean) ** 2 + np.abs(h) ** 2 * var) * w
        used = np.maximum(w.sum(0), 1)
        # (h was fitted to these cells: one fewer to divide by)
        nk = np.maximum(_smooth(np.sum(e / g[:, None], 0) / np.maximum(used - 1, 0.5), 15 if it == 0 else 9), 1e-20)
        on = w.sum(1) > 0
        g[on] = np.maximum(np.sum(e / nk, 1)[on] / w.sum(1)[on], 0.3)
        if it == 0:  # a few cells' worth says little of a symbol, and nothing of those with no pilot
            full = np.flatnonzero(~data)
            g = np.interp(np.arange(n), full, np.minimum(g[full], 30.0))
        gain = np.maximum(np.abs(h) ** 2, 1e-20)
        z, v = (Y * h.conj() / gain)[data].ravel()[at], (nk * g[:, None] / gain)[data].ravel()[at]
        L, a, b = _demap(z, np.maximum(v, 1e-6), pts)
        for whole, new in ((mean, a), (var, b)):
            block = whole[data].ravel()
            block[at] = new
            whole[data] = block.reshape(-1, len(k))
        w = np.ones(w.shape)
    llr = np.zeros((len(here), L.shape[1]))
    llr[here] = L
    llr = llr.reshape(n_cw, -1)
    llr[n_ready:] = 0
    return dict(got, llr=llr, ready=n_ready, snr=np.abs(h) ** 2 / nk, clock_ppm=off * 1e6, symbol_noise=g)


def receive(x: np.ndarray) -> dict:
    """The first such burst in x: soft's result and payloads, [(payload, CRC held)]. SyncError: none, not all of it there, or RESERVED's."""
    got = find(x)
    if got is None or got["layout"] is None:
        raise SyncError("a movable burst cut short" if got is None else "a movable burst in a code of a later version")
    r = soft(x, got)
    return dict(r, payloads=codes.decode_many(r["layout"].spec, r["llr"]))
