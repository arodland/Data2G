"""Nods (docs/arq.md §3b): a CPM control-only reply whose content is
one of a few likely states, sent as one of M keyed c16r25 tone sequences and
detected, not decoded, where its listener expects it: it says its meaning
without words.

The family (M sequences of L tones) is keyed by the session key, the
sender's direction, its burst number and the burst it acts on (both mod 8),
so a nod can only match the one turn it answers. Which of the M it is
carries the meaning (link.Station.nod_*: the codebook and its anchors).

scripts/sig_study.py round 2 (2026-11-12): L 64 (2.6 s), M 32, one CFO
point, the square law's 4 best rescored coherently: 10% points awgn -19.2,
mpg -11.4, mpp -16.2, mpd -16.3 dB (mean power in 2500 Hz) at 1e-6 false
accepts per slot; today's primed control-only reply (5.0 s) -14.7, -10.0,
-11.7, -11.8.
"""

from functools import lru_cache

import numpy as np

from .. import cpm

GRID = cpm.GRIDS["c16r25"]
L = 64  # tones
M = 32  # sequences in a family; meanings past N_MEANINGS are reserved (never sent: a detection of one is none)
N_MEANINGS = 20
TOPK = 4  # the square law's best, rescored coherently
# Acceptance (one slot, +-ReplySlot.TOL_S), on either of two scores, each
# with its own threshold and the runner-up under it: the coherent rescoring
# (THR) or the square law alone (SQ_THR). The coherent score fails on fast
# fading (hilat-d: the sent sequence ranked first by the square law in every
# trial, yet 10-37% rejected, #400). Thresholds: the exponential tail over the
# 90% point of 100000 noise slots' best (runs/sig2/noise_*.npy; max seen 31.2
# coherent, 15.5 square law), each at 0.5e-6 false accepts per slot so the
# pair holds 1e-6: coherent 38.29 (36.85 at 1e-6 before #400), square law
# 21.96. A wider window (ReplySlot.nod_window) searches more starts: thr() and
# sq_thr() add their tail's scale per e-fold of them over THR_POS (+-0.15 s).
THR = 38.44  # 37.0 at 1e-6, + TAIL ln 2
THR_POS = 8
TAIL = 2.08  # the coherent noise tail's scale (nats)
SQ_THR = 21.96
SQ_TAIL = 1.79  # the square law's noise tail's scale
MASK64 = (1 << 64) - 1


def _splitmix64(state: int) -> tuple[int, int]:
    """-> (next state, output): splitmix64, as native nod::family."""
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, z ^ (z >> 31)


@lru_cache(maxsize=256)
def family(key: int, direction: int, bn8: int, acted8: int) -> np.ndarray:
    """(M, L) the keyed family's tone sequences: splitmix64 seeded with
    the key and the turn, 16 tones (4 bits each, low first) per output."""
    state = 0x5167 << 48 | (key & 0xFFFFFFFF) << 16 | (direction & 1) << 8 | (bn8 & 7) << 4 | (acted8 & 7)
    out = np.empty(M * L, dtype=np.int64)
    for i in range(0, M * L, 16):
        state, z = _splitmix64(state)
        out[i:i + 16] = [(z >> (4 * j)) & 15 for j in range(16)]
    return out.reshape(M, L)


def waveform(seq: np.ndarray, cap: int = 2) -> np.ndarray:
    """A nod's sequence -> audio as a CPM burst's (tones, glide, the cap's TX filter, ramps)."""
    return cpm.bandpass(GRID, cpm.tones(GRID, seq, cpm.tx_filter(GRID.name, cap).glide), cap)


def seconds() -> float:
    return L / GRID.rate + 2 * cpm.RAMP_S


def span() -> int:
    """Samples a nod takes."""
    return L * GRID.T


def thr(n_pos: int) -> float:
    """The coherent score's threshold for a search over n_pos starts (each at 4 phases)."""
    return THR + TAIL * np.log(max(1.0, n_pos / THR_POS))


def sq_thr(n_pos: int) -> float:
    """The square-law score's threshold for a search over n_pos starts."""
    return SQ_THR + SQ_TAIL * np.log(max(1.0, n_pos / THR_POS))


def _accept(score: np.ndarray, t: float) -> int | None:
    """The one meaning over t with the runner-up under it, or None."""
    order = np.argsort(score)[::-1]
    if score[order[0]] < t or score[order[1]] >= t or order[0] >= N_MEANINGS:
        return None
    return int(order[0])


def detect(x: np.ndarray, lo: int, hi: int, cfo: float, fam: np.ndarray) -> tuple[int, int, float] | None:
    """A nod of `fam` starting in [lo, hi] (x's samples; x must hold
    hi + span()) at CFO cfo -> (meaning, start, score), or None. Accepted
    on the coherent score (over thr()) or the square law's (over sq_thr()),
    each with its runner-up under it and a used meaning; the score is the
    coherent one if it accepted, else the square law's. None too when the
    two accept different meanings."""
    sq, coh, where, n_pos = _scores(x, lo, hi, cfo, fam)
    c, q = _accept(coh, thr(n_pos)), _accept(sq, sq_thr(n_pos))
    if c is not None and q is not None and c != q:
        return None  # the two scores name different meanings
    k = c if c is not None else q
    if k is None:
        return None
    return k, int(where[k]), float(coh[k] if c is not None else sq[k])


def _scores(x: np.ndarray, lo: int, hi: int, cfo: float, fam: np.ndarray) -> tuple:
    """detect's search -> (square-law score (M,), coherent score (M,), -inf
    past the square law's TOPK, each sequence's best start (M,), n_pos)."""
    phases = range(0, GRID.T, GRID.T // 4)
    n_pos = max(0, (hi - lo) // GRID.T) + 1
    best = np.full(M, -np.inf)
    where = np.zeros(M, int)
    idx = np.arange(L)
    for p in phases:
        E = np.abs(cpm.bins(GRID, x, lo + p, n_pos + L, cfo)) ** 2
        T_ = cpm.tone_llr(GRID, E)
        for m in range(n_pos):
            s0 = lo + p + m * GRID.T
            if s0 > hi:
                continue
            sq = T_[(m + idx)[None, :], fam].sum(axis=1)
            up = sq > best
            best = np.where(up, sq, best)
            where[up] = s0
    coh = np.full(M, -np.inf)
    for k in np.argsort(best)[::-1][:TOPK]:
        Z = cpm.bins(GRID, x, int(where[k]), L, cfo)
        coh[k] = float(cpm._coh_run_llr(GRID, Z, fam[k], cpm._n0(np.abs(Z) ** 2)).sum())
    return best, coh, where, n_pos


# --- the codebook (docs/arq.md §3b) ---------------------------------------------------------
# a fresh control-only reply: ack all / unchanged x recommend step x T_DUPCTL
REPLY_STEPS = (0, 1, -1, 2, -2)
CODEBOOK = [(ack, step, dup) for ack in ("all", "unchanged") for step in REPLY_STEPS for dup in (0, 1)]
assert len(CODEBOOK) == N_MEANINGS and GRID.m == 16
INDEX = {m: i for i, m in enumerate(CODEBOOK)}


class NodRx:
    """A detected nod as a received control-only burst (burst.RxBurst):
    its control is the one the listener synthesized from the meaning
    (link.Station.nod_payload), or none. No primed or repeat decode."""

    nod = True

    def __init__(self, submode: str, mask_id: tuple, payload: bytes | None):
        self.submode, self.n_cw = submode, 1
        self._mask, self._payload = mask_id, payload

    def decode(self, slot: int, mask_id: tuple, rv: int, key) -> bytes | None:
        return self._payload if slot == 0 and mask_id == self._mask else None

    def converged(self, slot: int, pair: bool = False) -> bool:
        return False

    def raw(self, slot: int) -> list:
        return []

    def forget(self, key) -> None:
        pass


if __name__ == "__main__":  # a self-check: a clean nod detects, noise does not
    rng = np.random.default_rng(1)
    fam = family(1234, 1, 3, 5)
    x = np.concatenate([np.zeros(2000), waveform(fam[7]), np.zeros(2000)])
    x = x + rng.normal(0, 0.05, len(x))
    got = detect(x, 1800, 2200, 0.0, fam)
    assert got is not None and got[0] == 7, got
    assert detect(rng.normal(size=len(x)), 1800, 2200, 0.0, fam) is None
    print("ok", got)
