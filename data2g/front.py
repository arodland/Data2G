"""The universal front (#375, docs/universal-front.md): a short FSK pattern
ahead of every HF burst that tells a listener where a burst starts, roughly
at what CFO, and what kind it is, so idle listening scores a few templates
instead of every band's preamble and every CPM grid.

Every HF burst has one (ENABLED; native: front::enabled()). FM omits the
fronts: its bursts keep their own sync, as every burst had before the front.

Fronts (scripts/front_search.py, scripts/front_floor.py):
- FAMILY[0..7]: 16 symbols on 8 tones 50 Hz apart around 1500 Hz (0.32 s).
  FAMILY[i] names OFDM sync band FAMILY_BAND[i], then LIGHT_GRIDS' grids
  (FAMILY[3]: c32r62); the rest are reserved (a hit is "unknown
  waveform", no header read).
- FLOOR: c16r25's front, 16 symbols on its 16 tones 25 Hz apart (0.64 s),
  then the floor header (FLOOR_HDR_SYMS). FLOOR_MID, FLOOR reversed, starts
  a dup burst's second header copy.
- NARROW: the 200 Hz head (#508), 24 symbols on 7 of FLOOR_GRID's tones
  (0.96 s), then FloorHeader's word on 32 symbols of the same tones
  (1.28 s). Nothing sends it yet: every mode under it is reserved, for a
  later release's 200 Hz waveforms. A listener scans for it (scan's
  narrow=True, on the floor grid's rows) and reads it whole, as the floor
  head (narrow_head).

Detection (scan): per grid one coarse spectrogram (cpm.coarse_rows, shared
by every pattern on it), the share score over THRESHOLD, then the
pattern's tone LLRs summed over LAMBDA_THR (other modes' FSK data clears
the share score 116-146 times a second per pattern, scripts/front_false.py;
this second stage brings it within 4x of white noise), then cpm.detect's
fine stage. The floor fronts' two gates are loose (FLOOR_LAMBDA_THR): what
decides is their head read whole, front and header (read_floor_head).
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import config, cpm
from .config import FS

ENABLED = config.PROFILE == "hf"

REACH_HZ = 150.0  # the CFO search, as cpm.detect's
OFDM_GRID = cpm.Grid("f8r50", 8, 50.0)
FLOOR_GRID = cpm.GRIDS["c16r25"]
# scripts/front_search.py --family 8 (2026-11-28): no pattern matches itself at another placement, or another at
# any, on over 4 of 16 symbols within +-150 Hz
FAMILY = ((4, 5, 2, 7, 0, 3, 3, 4, 1, 1, 6, 0, 7, 5, 6, 2), (3, 2, 0, 1, 7, 0, 1, 4, 3, 5, 7, 5, 2, 6, 6, 4),
          (2, 0, 6, 4, 7, 2, 0, 6, 1, 3, 4, 5, 5, 7, 1, 3), (6, 4, 5, 0, 5, 7, 4, 1, 7, 1, 6, 2, 2, 3, 0, 3),
          (5, 2, 7, 4, 6, 6, 5, 4, 1, 0, 2, 0, 1, 3, 7, 3), (3, 1, 5, 6, 0, 7, 6, 2, 7, 2, 1, 5, 0, 4, 3, 4),
          (2, 6, 5, 3, 0, 3, 5, 6, 2, 1, 0, 7, 1, 4, 7, 4), (4, 6, 0, 1, 2, 6, 1, 5, 7, 3, 4, 7, 0, 5, 2, 3))
FAMILY_BAND = ("w", "n10", "w48")  # n4 syncs on n10, so it opens with n10's front
# Light grids: their bursts open with the next FAMILY patterns after FAMILY_BAND's and keep their own burst less
# its front block (header copies, mid block), not the floor head: c32r62's own sync and headers are 1.25 s
# against the head's 1.6 s; up to +17% on floor and severe loss-study cells (docs/universal-front.md section 8a).
LIGHT_GRIDS = ("c32r62",)
FAMILY_NAMES = FAMILY_BAND + LIGHT_GRIDS
FLOOR = tuple(int(t) for t in cpm.preamble_pattern(FLOOR_GRID))
FLOOR_MID = FLOOR[::-1]  # still Costas
# Share threshold: 0.0026 reads/s each on white noise (front_floor.hop_scores, 20000 s; the family's 8 within
# 0.1767-0.1792). Second stage: front_false.py, 2026-11-29.
# The floor fronts' gates only pick what is worth refining and reading (both together 0.23/s on noise, at most 0.3/s
# on other modes' data): FLOOR_LLR, on the front and the header together, is the lock's gate. At an LLR of 2 they
# passed 0.34/s and 1.4/s for 9% more of the locks this read gains.
THRESHOLD = {"ofdm": 0.178, "floor": 0.078, "mid": 0.078}
LAMBDA_THR, FLOOR_LAMBDA_THR = 10.0, 6.0
THRESHOLD["narrow"], NARROW_LAMBDA_THR = 0.068, 4.0  # the 200 Hz head's, as loose and for the same reason
# fit_floor_head's gates, 2026-12-15 (scripts/floor_lock_study.py). The lock's: 100 h of noise topped out at 25.7 and
# 80 h of other modes' signals at 22.6; noise's tail reaches 29 about once in 1000 h. Before the placement is
# refined, what is worth refine's 45 placements: 16 lost 7 of 15479 locks, 12 none.
FLOOR_LLR, COARSE_LLR = 29.0, 16.0
# ... and how far the best word must lead the next: the front alone can clear FLOOR_LLR, and with its header faded any
# word wins, 4% of them one this version sends (#518). 8 took such locks from 834 to 4 in 12000 fronts with nothing
# after them, for 47 of 15407 real locks (scripts/floor_lock_study.py).
FLOOR_MARGIN = 8.0
# Dup floor bursts carry the second header copy, and only they (no header bit: dup says so). On control-only
# bursts too it cost 12-18% at the floor in the loss study (docs/universal-front.md section 8a).

# A dup floor burst's mid front, samples from the head's start: about today's CPM SPACING_S (2.5 s), the head (12800
# samples) plus a multiple of 640, every grid's symbol (320, 160, 128) dividing it, so one offset holds on all grids
FLOOR_MID_AT = 12800 + 11 * 640  # 19840, 2.48 s

# The floor header: 12 bits + CRC-8 on FLOOR_HDR_SYMS of FLOOR_GRID's tones, a binary linear code read by ML over
# the 2^12 words whose CRC is right (read_floor_head). Read over all 2^20 and the CRC checked after, as it was to
# 2026-12, it met the random-codebook bound exactly (front_floor.py); polar SCL lost 0.5-1.5 dB.
# The generator is codes_data/floor_header_code.npy (floor_code), frozen with the 1.0 format (2026-12-09): changing
# it is an incompatible on-air change. It is a random one (symbol d_min 14), drawn as
# np.random.default_rng(FLOOR_CODE_SEED).integers(0, 2, (20, 96)) under numpy 2.5.3 and committed as a file because
# numpy does not promise that stream to later versions. scripts/floor_code_study.py searched binary and
# GF(16)-linear codes on the union bound and on d_min (up to 17) and found none ahead: within 0.05 dB at the 10%
# points and 0.08 dB at the 1% points, 8000 paired trials a point, where a 22-symbol control lost 0.28-0.51 dB.
FLOOR_HDR_SYMS = 24
HDR_K, HDR_CRC = 12, 8
CRC8_POLY, CRC8_INIT = 0x07, 0xFF
FLOOR_CODE_SEED = 375 + 20  # how the file was drawn; nothing reads it at run time
# The 200 Hz head (#508): tones NARROW_LO..NARROW_LO + NARROW_M - 1 of FLOOR_GRID (181 Hz holds 99% of its power).
# scripts/front200_search.py --no-runs --tones 7 --symbols 24: within +-150 Hz it matches itself at another placement
# on at most 4 of 24 symbols; FLOOR and FLOOR_MID, either way round, on at most 3 of 16.
NARROW_LO, NARROW_M = 4, 7
NARROW = (8, 7, 10, 8, 6, 4, 5, 10, 4, 10, 9, 5, 7, 5, 6, 8, 4, 5, 4, 9, 6, 7, 9, 6)
# On air the head is sent NARROW_OFFSET_HZ above those tones, half a bin, so that its 7 tones centre on 1487.5 Hz as
# the floor grid's 16 do. The scan's quarter-bin CFO steps hold that placement exactly, and their reach (-150 to
# +168.75 Hz) still covers +-150 Hz around it.
NARROW_OFFSET_HZ = FLOOR_GRID.rate / 2
# Its header: FloorHeader's 12 bits + CRC-8 on NARROW_HDR_SYMS symbols. Symbol j's tone is NARROW_LO + (the sum of
# the word's set bits' rows of narrow_code(), mod NARROW_M). The table is codes_data/narrow_header_code.npy,
# np.random.default_rng([508, 7, 32, 0]).integers(0, 7, (20, 32)) under numpy 2.5.3: the first draw, within 0.04 dB
# of a random codebook at the 10% points (scripts/front200_code.py). On-air format, as the floor's.
NARROW_HDR_SYMS = 32
# narrow_head's gates, as FLOOR_LLR and COARSE_LLR, and how far the best word must lead the next (scripts/
# front200_rx.py). FSK data on the head's own tones is what sets them, not noise (its top was 32 in 155 h): it scores
# up to 47, but by chance matches, a median 5 ahead of the next word where a real head of the same score is 17 ahead.
NARROW_LLR, NARROW_MARGIN, NARROW_COARSE_LLR = 36.0, 12.0, 16.0
FLOOR_MODES = tuple(cpm.SPECS)  # mode field 0..8; 14 is a Hand call, 15 CONNECT; the rest reserved
MODE_CONNECT = 15
# A Hand call (data2g.handcall, #504): no CPM mode's burst. n_data is its payload's format, CALL_SYMS[format] symbols
# on FLOOR_GRID (the rest reserved); dup its second head, where a dup floor burst's is.
MODE_CALL = 14  # no hold under it (hold_s)
CALL_SYMS = (81, 41)
# Under MODE_CONNECT the n_data field is (CONNECT_GRIDS index << 3) | the callee hash (cpm.CONNECT_HASH_BITS)
CONNECT_GRIDS = tuple(cpm.CONNECT_HEADER)
VERSION = 0  # the header's 2-bit version; 3 reserved as an escape
# The hold (#507): a header this version doesn't know says how long to stay off the channel, from its head's start, in
# its low HOLD_BITS (n_data, dup, reserved): HOLD_S[them]. On-air format, frozen with 1.0: log-spaced, 9% a step, up
# to a weak-signal exchange (about 70 s) with room.
HOLD_BITS = 6
HOLD_S = tuple(0.5 * 240.0 ** (i / 63) for i in range(1 << HOLD_BITS))  # 0.5 to 120 s
# A floor head states a hold only if its word leads the next by this (unknown_head): a front alone can score
# FLOOR_LLR, and a header that faded, or a pre-1.0 burst's behind the same front, then reads as any word. In 40 h of
# recordings such words led by 0 to 10, the heads really sent by 29 and more (scripts/hold_study.py).
HOLD_MARGIN = 12.0


def band_front(sync_band: str) -> int:
    """FAMILY index of an OFDM sync band's front."""
    return FAMILY_BAND.index("n10" if sync_band == "n4" else sync_band)


def tones_audio(g: cpm.Grid, sym, peak: float) -> np.ndarray:
    """Constant-envelope tones (cpm.tones) scaled to `peak` (tones_ahead sets it to a typical burst's peak)."""
    x = cpm.tones(g, np.asarray(sym))
    return x * (peak / np.sqrt(2))


def tones_ahead(g: cpm.Grid, sym, peak: float) -> np.ndarray:
    """A front's audio (tones_audio) to go ahead of a burst, its envelope peak `peak`: a typical burst's peak
    (modem.front_level, cpm.front_level), known before the burst is built (streaming TX, #412). Set by the envelope, not the sample peak: a front set at the sample
    peak rippled past it at its tone changes (n10-256l-r3/4: 0.7%)."""
    from .waveform import dsp

    a = tones_audio(g, sym, 1.0)
    return a * (peak / float(np.max(dsp.envelope(a))))


def ofdm_samples() -> int:
    return len(FAMILY[0]) * OFDM_GRID.T


def ofdm_lead() -> int:
    """Samples of modem.modulate's audio before its lead-in: the front on HF, 0 on FM (no fronts)."""
    return ofdm_samples() if ENABLED else 0


def cpm_lead(grid: str) -> int:
    """Samples of cpm.modulate's audio before a burst's own rows on `grid`: the floor head, a light grid's
    family front; 0 on FM (no fronts: a genie's start)."""
    if not ENABLED:
        return 0
    return ofdm_samples() if grid in LIGHT_GRIDS else floor_head_samples()


# --- the floor header ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FloorHeader:
    mode: int  # FLOOR_MODES index, MODE_CALL or MODE_CONNECT
    n_data: int  # 0..15 (MAX_DATA used); the callee hash under MODE_CONNECT, the format under MODE_CALL
    dup: bool
    version: int = VERSION
    reserved: int = 0

    def bits(self) -> np.ndarray:
        v = (self.version << 10) | (self.mode << 6) | (self.n_data << 2) | (int(self.dup) << 1) | self.reserved
        return ((v >> np.arange(HDR_K - 1, -1, -1)) & 1).astype(np.uint8)

    @classmethod
    def from_bits(cls, b: np.ndarray) -> "FloorHeader":
        v = int(b @ (1 << np.arange(HDR_K - 1, -1, -1)))
        return cls(mode=(v >> 6) & 15, n_data=(v >> 2) & 15, dup=bool((v >> 1) & 1), version=v >> 10, reserved=v & 1)


def crc8(bits: np.ndarray) -> np.ndarray:
    reg = CRC8_INIT
    for b in bits:
        fb = ((reg >> 7) & 1) ^ int(b)
        reg = ((reg << 1) & 0xFF) ^ (CRC8_POLY if fb else 0)
    return ((reg >> np.arange(7, -1, -1)) & 1).astype(np.uint8)


def floor_code() -> np.ndarray:
    """The floor header's generator, (HDR_K + HDR_CRC, FLOOR_HDR_SYMS * 4) uint8: row i is word bit i's codeword
    bits, MSB first, 4 a symbol."""
    G = np.load(config.data_path("floor_header_code.npy"))
    if G.shape != (HDR_K + HDR_CRC, FLOOR_HDR_SYMS * FLOOR_GRID.bits) or G.dtype != np.uint8:
        raise ValueError(f"floor_header_code.npy: {G.dtype} {G.shape}, not the floor header's generator")
    return G


def _value(h: FloorHeader) -> int:
    return int(h.bits() @ (1 << np.arange(HDR_K - 1, -1, -1)))


def _header(v: int) -> FloorHeader:
    return FloorHeader.from_bits(((v >> np.arange(HDR_K - 1, -1, -1)) & 1).astype(np.uint8))


def _word_bits() -> np.ndarray:
    """(2^HDR_K, HDR_K + HDR_CRC) uint8: every header's bits and CRC, by its 12 bits' value."""
    info = ((np.arange(1 << HDR_K)[:, None] >> np.arange(HDR_K - 1, -1, -1)) & 1).astype(np.uint8)
    return np.concatenate([info, np.stack([crc8(i) for i in info])], axis=1)


@lru_cache(maxsize=1)
def _words() -> np.ndarray:
    """(2^HDR_K, FLOOR_HDR_SYMS) int64: the tones (Gray, as cpm.to_tones) of every header, by its 12 bits' value."""
    b = FLOOR_GRID.bits
    cw = _word_bits() @ floor_code() & 1
    idx = cw.reshape(len(cw), FLOOR_HDR_SYMS, b) @ (1 << np.arange(b - 1, -1, -1))
    return idx ^ (idx >> 1)


_DUP = np.arange(1 << HDR_K) >> 1 & 1 == 1  # which of _words say dup


def floor_header_tones(h: FloorHeader) -> np.ndarray:
    return _words()[_value(h)]


def known(h: FloorHeader) -> bool:
    """A header this version sends: not a newer station's version, mode or length."""
    if h.version != VERSION or h.reserved:
        return False
    if h.mode == MODE_CONNECT:
        return h.n_data >> cpm.CONNECT_HASH_BITS < len(CONNECT_GRIDS)
    if h.mode == MODE_CALL:
        return h.n_data < len(CALL_SYMS)
    return h.mode < len(FLOOR_MODES) and h.n_data <= cpm.MAX_DATA


def hold_s(h: FloorHeader, narrow: bool = False) -> float | None:
    """The time a head asks for, seconds from its start: a mode this version doesn't know (under a 200 Hz head,
    `narrow`, every one), or any under versions 1 and 2. None: a known mode (a length or bit it doesn't know
    included), a Hand call, or version 3, which says nothing."""
    if h.version == VERSION:
        if not narrow and (h.mode < len(FLOOR_MODES) or h.mode in (MODE_CALL, MODE_CONNECT)):
            return None
    elif h.version == 3:
        return None
    return HOLD_S[_value(h) & ((1 << HOLD_BITS) - 1)]


def hold_header(mode: int, seconds: float, version: int = VERSION) -> FloorHeader:
    """The header whose hold is the shortest that covers `seconds` (nothing in 1.0 sends one)."""
    i = next(i for i, s in enumerate(HOLD_S) if s >= seconds)
    return _header((version << 10) | (mode << 6) | i)


def best_word(w: np.ndarray) -> tuple[FloorHeader | None, float, float]:
    """Every word's score (_words) -> the best one's header, None if it isn't known(), its score, and that less the
    next one's. All 4096 compete, so a header only a newer station sends wins over the known one nearest it, and reads as nothing."""
    i = int(w.argmax())
    h = _header(i)
    return (h if known(h) else None), float(w[i]), float(w[i] - np.partition(w, -2)[-2])


def _floor_scores(x: np.ndarray, s1: int | None, s2: int | None, cfo: float) -> np.ndarray:
    """read_floor_head's score of every word."""
    w = np.zeros(len(_words())) if s2 is None else np.where(_DUP, 0.0, -np.inf)
    for s, pat in ((s1, FLOOR), (s2, FLOOR_MID)):
        if s is not None:
            L = cpm.tone_llr(FLOOR_GRID, cpm._energies(FLOOR_GRID, x, s, len(pat) + FLOOR_HDR_SYMS, cfo))
            w += L[np.arange(len(pat)), pat].sum() + L[len(pat) + np.arange(FLOOR_HDR_SYMS), _words()].sum(axis=1)
    return w


def read_floor_head(x: np.ndarray, s1: int | None, s2: int | None, cfo: float) -> tuple[FloorHeader | None, float, float]:
    """The header of a floor head at s1, a dup burst's second copy at s2, or both -> best_word's, on the tone LLRs of
    each copy's front and header summed, 0 expected on noise; the score and the lead gated by the caller (FLOOR_LLR
    and FLOOR_MARGIN, PRIME_THR and PRIME_MARGIN). With s2, only words that say dup."""
    return best_word(_floor_scores(x, s1, s2, cfo))


def floor_header_for(spec, n_data: int, dup: bool, connect_hash: int | None = None) -> FloorHeader:
    if connect_hash is not None:
        assert 0 <= connect_hash < 1 << cpm.CONNECT_HASH_BITS
        return FloorHeader(MODE_CONNECT, (CONNECT_GRIDS.index(spec.grid) << cpm.CONNECT_HASH_BITS) | connect_hash, False)
    return FloorHeader(FLOOR_MODES.index(spec.name), n_data, dup)


def floor_head_symbols(h: FloorHeader) -> np.ndarray:
    """The head's tones on FLOOR_GRID: FLOOR, then the header."""
    return np.concatenate([FLOOR, floor_header_tones(h)])


def floor_copy_symbols(h: FloorHeader) -> np.ndarray:
    """A dup burst's second copy: FLOOR_MID, then the header again."""
    return np.concatenate([FLOOR_MID, floor_header_tones(h)])


def floor_head_samples() -> int:
    return (len(FLOOR) + FLOOR_HDR_SYMS) * FLOOR_GRID.T


def floor_copy_rows(grid: str) -> tuple[int, int]:
    """(first row, rows) of a dup burst's second copy in the burst's own rows (its symbols on `grid`, after the
    head): the copy is floor_head_samples() long, a whole number of rows on every grid (12800 samples: c16r25 and
    c8w50 40, c8r50 80, c32r62 100)."""
    g = cpm.GRIDS[grid]
    n = floor_head_samples()
    assert n % g.T == 0, grid
    first = FLOOR_MID_AT - n  # samples after the head
    assert first % g.T == 0, grid
    return first // g.T, n // g.T


# --- the 200 Hz head (#508) ------------------------------------------------------------------------------------------

def narrow_code() -> np.ndarray:
    """The 200 Hz header's table, (HDR_K + HDR_CRC, NARROW_HDR_SYMS) uint8 in 0..NARROW_M - 1: row i is what word
    bit i (MSB first) adds to each symbol."""
    A = np.load(config.data_path("narrow_header_code.npy"))
    if A.shape != (HDR_K + HDR_CRC, NARROW_HDR_SYMS) or A.dtype != np.uint8 or A.max() >= NARROW_M:
        raise ValueError(f"narrow_header_code.npy: {A.dtype} {A.shape}, not the 200 Hz header's table")
    return A


@lru_cache(maxsize=1)
def _narrow_words() -> np.ndarray:
    """_words for the 200 Hz header: (2^HDR_K, NARROW_HDR_SYMS) int64, the tones on FLOOR_GRID."""
    return NARROW_LO + _word_bits().astype(int) @ narrow_code() % NARROW_M


def narrow_header_tones(h: FloorHeader) -> np.ndarray:
    return _narrow_words()[_value(h)]


def narrow_head_symbols(h: FloorHeader) -> np.ndarray:
    """The 200 Hz head's tones on FLOOR_GRID: NARROW, then the header."""
    return np.concatenate([NARROW, narrow_header_tones(h)])


def narrow_head_audio(h: FloorHeader, peak: float) -> np.ndarray:
    """The 200 Hz head on air: narrow_head_symbols NARROW_OFFSET_HZ up, scaled as tones_audio."""
    return cpm.tones(FLOOR_GRID, narrow_head_symbols(h), offset_hz=NARROW_OFFSET_HZ) * (peak / np.sqrt(2))


def narrow_head_samples() -> int:
    return (len(NARROW) + NARROW_HDR_SYMS) * FLOOR_GRID.T


def read_narrow_head(x: np.ndarray, s: int, cfo: float) -> tuple[FloorHeader, float, float]:
    """read_floor_head for a 200 Hz head at s (cfo FLOOR_GRID's) -> (the best word's header, its score, its score
    less the next word's). No header under it is known() to this version, so any is returned."""
    n = len(NARROW)
    L = cpm.tone_llr(FLOOR_GRID, cpm._energies(FLOOR_GRID, x, s, n + NARROW_HDR_SYMS, cfo))
    w = L[np.arange(n), NARROW].sum() + L[n + np.arange(NARROW_HDR_SYMS), _narrow_words()].sum(axis=1)
    i = int(w.argmax())
    return _header(i), float(w[i]), float(w[i] - np.partition(w, -2)[-2])


def narrow_head(x: np.ndarray, hit) -> dict | None:
    """A NARROW hit (its cfo is FLOOR_GRID's) -> dict(header, head (its first sample), cfo (the sender's: less
    NARROW_OFFSET_HZ), score), or None: x doesn't hold the head whole, or it reads under NARROW_LLR or
    NARROW_MARGIN. Read at the
    placement given, then, over NARROW_COARSE_LLR, again where the word's 56 symbols fit best (fit_floor_head)."""
    s, f, n = hit.start, hit.cfo, narrow_head_samples()
    if s < 0 or s + n > len(x):
        return None
    h, sc, _ = read_narrow_head(x, s, f)
    if sc < NARROW_COARSE_LLR:
        return None
    s, f = refine(FLOOR_GRID, narrow_head_symbols(h), x, s, f)
    h, sc, m = read_narrow_head(x, s, f)
    return None if sc < NARROW_LLR or m < NARROW_MARGIN else dict(header=h, head=s, cfo=f - NARROW_OFFSET_HZ, score=sc)


# --- detection -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Hit:
    kind: str  # "ofdm" (FAMILY), "floor" (FLOOR), "mid" (FLOOR_MID), "narrow" (NARROW)
    index: int  # FAMILY index (ofdm), else 0
    start: int  # the front's first sample
    cfo: float  # Hz
    score: float  # share score
    lam: float  # second stage
    tried: bool = False  # a FLOOR hit whose own copy didn't read: a stream waits for the second (receiver._find_front)

    @property
    def band(self) -> str | None:
        """The OFDM sync band it names, None if reserved or not an OFDM front."""
        return FAMILY_BAND[self.index] if self.kind == "ofdm" and self.index < len(FAMILY_BAND) else None

    @property
    def light(self) -> str | None:
        """The LIGHT_GRIDS grid it names, if any."""
        i = self.index - len(FAMILY_BAND)
        return LIGHT_GRIDS[i] if self.kind == "ofdm" and 0 <= i < len(LIGHT_GRIDS) else None


def templates(narrow: bool = False):
    """(kind, index, grid, pattern) of every front that heads a burst; narrow: the 200 Hz head's instead."""
    if narrow:
        return [("narrow", 0, FLOOR_GRID, np.asarray(NARROW))]
    return ([("ofdm", i, OFDM_GRID, np.asarray(p)) for i, p in enumerate(FAMILY)]
            + [("floor", 0, FLOOR_GRID, np.asarray(FLOOR)), ("mid", 0, FLOOR_GRID, np.asarray(FLOOR_MID))])


def lam(g: cpm.Grid, pat: np.ndarray, x: np.ndarray, s0: int, cfo: float) -> float:
    """The second stage: the pattern's tone LLRs (cpm.tone_llr) summed over its rows at a placement."""
    E = cpm._energies(g, x, s0, len(pat), cfo)
    return float(cpm.tone_llr(g, E)[np.arange(len(pat)), pat].sum())


def refine(g: cpm.Grid, pat, x: np.ndarray, s0: int, cfo: float) -> tuple[int, float]:
    """cpm.detect's fine stage for known tones `pat` (a front, or a front and its header): T / 32, R / 16."""
    T, pat = g.T, np.asarray(pat)
    rows = np.arange(len(pat))
    cand = []
    for dt in range(-T // 8, T // 8 + 1, max(1, T // 32)):
        for df in np.arange(-0.125, 0.126, 0.0625) * g.rate:
            E = cpm._energies(g, x, s0 + dt, len(pat), cfo + df)
            cand.append((E[rows, pat].sum() / (E.sum() + 1e-30), s0 + dt, cfo + df))
    _, s, f = max(cand)
    return int(s), float(f)


def scan(x: np.ndarray, lo: int = 0, hi: int | None = None, narrow: bool = False) -> list[Hit]:
    """Every front whose start is in [lo, hi) (default: all of x) over both stages; per template the best within
    each front's length. One just past either end is left to the scan that holds it, and so are its edges inside:
    a stream's steps (SCAN_STEP) then report a front once, at its peak. An OFDM front is refined, a floor one at the
    coarse placement (T / 8 and R / 8 off at most). `x` must hold each front whole. narrow: the 200 Hz head's front instead of the others: it is longer, so
    a stream scans it further behind its newest sample (NARROW_TAIL)."""
    hi = len(x) if hi is None else hi
    out = []
    by_grid = {}
    for kind, i, g, pat in templates(narrow):
        by_grid.setdefault(g.name, (g, []))[1].append((kind, i, pat))
    for g, pats in by_grid.values():
        extra = int(np.ceil(REACH_HZ / g.rate))
        T = g.T
        a = max(0, lo - T)
        seg = x[a:min(len(x), hi + (max(len(p) for _, _, p in pats) + 1) * T)]
        rows = [(ph * T // 4, cpm.coarse_rows(g, seg[ph * T // 4:], extra)) for ph in range(4)]
        for kind, i, pat in pats:
            n = len(pat)
            cols = pat[:, None] + extra + np.arange(-extra, extra + 1)
            cands = []
            for off, E4 in rows:
                J = len(E4) - n + 1
                if J < 1:
                    continue
                for q in range(4):
                    S = E4[:, q][np.arange(n)[:, None] + np.arange(J)][np.arange(n)[:, None], :, cols].sum(axis=0) / n
                    best = S.max(axis=0)
                    for j in np.flatnonzero(best > THRESHOLD[kind]):
                        dk = int(np.argmax(S[:, j]))  # (starts from lo - T to hi + T)
                        cands.append((float(best[j]), a + off + j * T, (dk - extra + q / 4) * g.rate))
            cands.sort(reverse=True)
            taken = []
            for score, s0, f in cands:  # the best per front length, then the second stage
                if any(abs(s0 - t) < reach for t, reach in taken):
                    continue
                inside = lo <= s0 < hi
                taken.append((s0, n * T if inside else T))
                if not inside:
                    continue
                v = lam(g, pat, x, s0, f)
                if kind != "ofdm":  # its head's read decides and refines (floor_lock): noise makes many of these
                    if v > (NARROW_LAMBDA_THR if kind == "narrow" else FLOOR_LAMBDA_THR) * n / 16:
                        out.append(Hit(kind, i, s0, f, score, v))
                elif v > LAMBDA_THR * n / 16:
                    s, fr = refine(g, pat, x, s0, f)
                    out.append(Hit(kind, i, s, fr, score, v))
    return sorted(out, key=lambda h: h.start)


# --- floor locks ---------------------------------------------------------------------------------------------------

def fit_floor_head(x: np.ndarray, s0: int, cfo: float, own: bool, both: bool) -> tuple:
    """A floor head near s0 (its start, before x if only the copy is in) read by its own copy and / or (`both`) the
    second: at the placement given, then, over COARSE_LLR, again where the word's 40 symbols fit best (refine, on the
    copy that was hit: `own`, the first) -> (header or None, score, lead over the next word, start, cfo)."""
    def read(s, f):
        return read_floor_head(x, s if s >= 0 else None, s + FLOOR_MID_AT if both else None, f)

    h, sc, lead = read(s0, cfo)
    if h is None or sc < COARSE_LLR:
        return None, sc, lead, s0, cfo
    at = 0 if own else FLOOR_MID_AT
    s, f = refine(FLOOR_GRID, floor_head_symbols(h) if own else floor_copy_symbols(h), x, s0 + at, cfo)
    h, sc, lead = read(s - at, f)
    return h, sc, lead, s - at, f


def floor_lock(x: np.ndarray, hit: Hit, gate: float = FLOOR_LLR, margin: float = FLOOR_MARGIN,
               calls: bool = False) -> dict | None:
    """A FLOOR or FLOOR_MID hit -> cpm's lock dict for the burst it heads (cpm.receive reads it), or None (its
    head scores under `gate`, leads the next word by less than `margin`, or names a mode, length or version this one doesn't know: fit_floor_head). A FLOOR
    hit reads copy 1, else (x holding copy 2) both as a dup burst's; a mid hit both, or copy 2 alone if the head
    starts before x. `calls`: a Hand call locks too (handcall.SPEC, its format under "call"; handcall.receive
    reads it), else it locks nothing."""
    if hit.kind not in ("floor", "mid"):
        raise ValueError(hit.kind)
    own = hit.kind == "floor"
    both = not own  # the header read from copies 1 and 2 combined
    s0 = hit.start - (0 if own else FLOOR_MID_AT)
    s2 = s0 + FLOOR_MID_AT  # copy 2, if the burst has one
    have2 = s2 + floor_head_samples() <= len(x)
    if own and s0 < 0 or both and not have2:
        return None  # its head starts before x; its copy isn't whole
    h, sc, lead, start, f = fit_floor_head(x, s0, hit.cfo, own, both)
    if (h is None or sc < gate or lead < margin) and own and have2:
        h, sc, lead, start, f = fit_floor_head(x, s0, hit.cfo, own, True)
        both = True
    if h is None or sc < gate or lead < margin:
        return None
    s0 = start
    connect, call = h.mode == MODE_CONNECT, h.mode == MODE_CALL
    if call:
        if not calls:
            return None
        from . import handcall

        spec = handcall.SPEC
    elif connect:
        spec = cpm.SPECS[cpm.CONNECT_HEADER[CONNECT_GRIDS[h.n_data >> cpm.CONNECT_HASH_BITS]]]
    else:
        spec = cpm.SPECS[FLOOR_MODES[h.mode]]
    n_data, dup = (0, False) if connect else (0 if call else h.n_data, h.dup)
    start = s0 + floor_head_samples()
    gr = cpm.GRIDS[spec.grid]
    n_rows = (CALL_SYMS[h.n_data] + dup * floor_copy_rows(spec.grid)[1] if call
              else cpm.layout(spec.grid, cpm.stream_symbols(spec.grid, n_data, dup)).n)
    out = dict(spec=spec, n_data=n_data, dup=dup, start=int(start), cfo=float(f), score=hit.score,
               header_score=hit.lam, header_margin=0.0, end=int(start + n_rows * gr.T),
               header_end=int(s2 + floor_head_samples() if both else start), band=spec.grid,
               family="cpm", copies=2 if both else 1, head=int(s0))  # head: its transmission's start
    if connect:
        out["connect_hash"] = h.n_data & ((1 << cpm.CONNECT_HASH_BITS) - 1)
    if call:
        out["call"] = h.n_data
    return out


def unknown_head(x: np.ndarray, hit: Hit) -> dict | None:
    """A FLOOR hit whose head names a mode, length or version this one doesn't know -> narrow_head's dict, or None.
    Read by its own copy only (dup may mean anything there), gated and refined as floor_lock reads a known one, and
    the word HOLD_MARGIN ahead of the next."""
    s, f, n = hit.start, hit.cfo, floor_head_samples()
    if hit.kind != "floor" or s < 0 or s + n > len(x):
        return None
    w = _floor_scores(x, s, None, f)
    h = _header(int(w.argmax()))
    if known(h) or w.max() < COARSE_LLR:
        return None
    s, f = refine(FLOOR_GRID, floor_head_symbols(h), x, s, f)
    w = _floor_scores(x, s, None, f)
    h, sc = _header(int(w.argmax())), float(w.max())
    if known(h) or sc < FLOOR_LLR or sc - np.partition(w, -2)[-2] < HOLD_MARGIN:
        return None
    return dict(header=h, head=s, cfo=f, score=sc)


# Priming (the expected reply, receiver.Receiver.expect / cpm.prime_lock's role): in the expected window, the
# PRIME_TOP placements with the best FLOOR tone LLRs (starts T / 4 apart, CFO within R / 16 of the peer's), each
# one's head read whole (read_floor_head's sum), the best over PRIME_THR. PRIME_THR: over the largest such sum on
# noise and on other grids' data windows (scripts/front_prime_fa.py).
PRIME_TOP = 3
PRIME_CFO = (-1 / 16, 0.0, 1 / 16)
# 16000 windows of noise, 20000 of CPM data (2026-12-15): max 17.2 and 14.9. (20 until then, when the header was
# read over all 2^20 words: maxima of 19.6 and 16.4 in 12000 and 4000 of the same windows.)
PRIME_THR = 18.0
# FLOOR_MARGIN's: such locks from 556 to 32 of 12000, for 142 of 15924 real ones. 8 cost 489.
PRIME_MARGIN = 4.0


def prime_score(x: np.ndarray, lo: int, hi: int, cfo: float) -> tuple[float, Hit | None]:
    """(best primed score, its FLOOR hit) for a floor head starting in [lo, hi] at a CFO near `cfo`; (-inf, None)
    if no candidate's header is known() and a reply's: a Hand call is none. x must hold the head of a start at hi."""
    g, T = FLOOR_GRID, FLOOR_GRID.T
    nf, n = len(FLOOR), len(FLOOR) + FLOOR_HDR_SYMS
    cands = []
    for s0 in range(max(0, lo), min(hi, len(x) - n * T) + 1, T // 4):
        for df in PRIME_CFO:
            L = cpm.tone_llr(g, cpm._energies(g, x, s0, n, cfo + df * g.rate))
            cands.append((float(L[np.arange(nf), FLOOR].sum()), s0, cfo + df * g.rate, L))
    best = (-np.inf, None)
    for fl, s0, f, L in sorted(cands, key=lambda c: -c[0])[:PRIME_TOP]:
        h, sc, _ = best_word(fl + L[nf + np.arange(FLOOR_HDR_SYMS), _words()].sum(axis=1))
        if h is not None and h.mode != MODE_CALL and sc > best[0]:
            best = (sc, Hit("floor", 0, s0, f, 0.0, fl))
    return best


def prime_lock(x: np.ndarray, lo: int, hi: int, cfo: float) -> dict | None:
    """floor_lock's dict for a floor burst whose head starts in [lo, hi] near `cfo`, or None (under PRIME_THR)."""
    sc, hit = prime_score(x, lo, hi, cfo)
    if hit is None or sc < PRIME_THR:
        return None
    lock = floor_lock(x, hit, PRIME_THR, PRIME_MARGIN)
    return None if lock is None else dict(lock, primed=True)


def prime_need(grids) -> int:
    """Samples past an expected window's last start that prime_any reads."""
    n = floor_head_samples() if any(g not in LIGHT_GRIDS for g in grids) else 0
    for g in grids:
        if g in LIGHT_GRIDS:
            n = max(n, ofdm_samples() + cpm.hdr_span(g, 2))
    return n + FLOOR_GRID.T


def prime_any(x: np.ndarray, lo: int, hi: int, cfo: float, grids) -> dict | None:
    """The expected reply's primed lock over [lo, hi] (transmission starts) in any of `grids`: the floor head
    (prime_lock) for the floor grids, and for a LIGHT_GRIDS grid cpm.prime_lock over its own mid block and
    header copies after its front (a light front missed at mpg -12: c32r62 bursts 84 of 356, today 4 of 357)."""
    if any(g not in LIGHT_GRIDS for g in grids):
        lock = prime_lock(x, lo, hi, cfo)
        if lock is not None and lock["band"] in grids:
            return lock
    for g in grids:
        if g in LIGHT_GRIDS:
            n = ofdm_samples()
            lock = cpm.prime_lock(cpm.GRIDS[g], x, lo + n, hi + n, cfo)
            if lock is not None:
                return dict(lock, head=int(lock["start"] - n))
    return None


FRONT_TAIL = (len(FLOOR) + 1) * FLOOR_GRID.T  # a stream scans starts this far behind its newest sample
NARROW_TAIL = (len(NARROW) + 1) * FLOOR_GRID.T  # ... and the 200 Hz head's (FRONT_TAIL this long: OFDM 0.32 s later)


# A stream's scans end on multiples of this, samples: both grids' coarse placements (T / 4) are then the same in the two
# scans either side of an end, so that they agree on which of them holds a front.
SCAN_STEP = FLOOR_GRID.T // 4


def shifted(hit: Hit, by: int) -> Hit:
    from dataclasses import replace

    return replace(hit, start=hit.start + by)


def light_front(grid: str) -> tuple:
    return FAMILY[len(FAMILY_BAND) + LIGHT_GRIDS.index(grid)]


def light_lock(x: np.ndarray, hit: Hit, copies: int = 1) -> dict | None:
    """A LIGHT_GRIDS front's burst (it starts after the front): cpm's early lock from its first header copy, or
    with copies=2 (x holding the second) from both; None if the header doesn't read."""
    g = cpm.GRIDS[hit.light]
    s0 = ofdm_end(hit)
    if s0 + cpm.hdr_span(g.name, copies) > len(x):
        return None
    h, ok = cpm._lock_header(g, x, s0, hit.cfo, copies)
    if not ok:
        return None
    return dict(cpm._lock(g, s0, hit.cfo, hit.score, h, copies, connect_hash=h[6]), head=int(hit.start))


def ofdm_end(hit: Hit) -> int:
    """The sample after an OFDM front: where its burst (modem.modulate's audio, lead-in first) starts."""
    return hit.start + ofdm_samples()
