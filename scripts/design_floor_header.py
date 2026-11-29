"""Pick the universal front's floor header code (data2g.front, #375): a binary
linear code of 20 bits (12 info + CRC-8) onto 96 bits, Gray-mapped 4 bits a
tone onto 24 tones of c16r25's grid. Two words' noncoherent ML confusion
depends on how many tones differ, so the figure of merit is the symbol
weight (nonzero 4-bit groups) of each nonzero codeword: the largest minimum,
then the fewest words at it, then at the next weight. Exact: all 2^20 - 1
nonzero codewords every evaluation.

Hill climbing over single generator bits from the best of --draws random
generators, with restarts, for --seconds per worker. Writes the generator
as data2g/codes_data/floor_header_code.npy (uint8, (20, 96)) when --out is
given; front.py reads it in place of its seeded placeholder once committed.

    python -m scripts.design_floor_header --workers 8 --seconds 900 --out data2g/codes_data/floor_header_code.npy

Found (2026-11-29, 12 workers x 900 s): the placeholder (front.FLOOR_CODE_SEED)
is (14, -1, -9); the best found (16, -10, -449). On synthetic tone energies,
exhaustive ML, 3000 words a point, failure rate placeholder / searched: AWGN
Es/N0 3 dB 0.109 / 0.134, 4 dB 0.016 / 0.014, 5 dB 0.0007 / 0.001; Rayleigh
5 dB 0.033 / 0.031, 6 dB 0.005 / 0.005, 7 dB 0.001 / 0.0007. No gain where
the header works, so nothing was installed: d_min is not the figure that
matters here. A search would have to score the union bound at the floor's
Es/N0, not the minimum weight.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

K, N_SYM, B = 20, 24, 4


def nibbles(G: np.ndarray) -> np.ndarray:
    """(K, N_SYM * B) bits -> (K, N_SYM) uint8 4-bit groups, MSB first."""
    g = G.reshape(K, N_SYM, B)
    return (g * (1 << np.arange(B - 1, -1, -1))).sum(axis=2).astype(np.uint8)


def spectrum(G: np.ndarray) -> np.ndarray:
    """Symbol-weight distribution of the code's nonzero words: counts at weight 0..N_SYM."""
    nib = nibbles(G)
    vals = np.zeros((1, N_SYM), np.uint8)
    for i in range(K):
        vals = np.concatenate([vals, vals ^ nib[i]])
    return np.bincount((vals[1:] != 0).sum(axis=1), minlength=N_SYM + 1)


def score(sp: np.ndarray) -> tuple:
    """Larger is better: (d_min, -A(d_min), -A(d_min + 1))."""
    d = int(np.flatnonzero(sp)[0])
    return d, -int(sp[d]), -int(sp[d + 1]) if d + 1 <= N_SYM else 0


def climb(args):
    seed, seconds, draws = args
    rng = np.random.default_rng(seed)
    t_end = time.time() + seconds
    best = None
    while time.time() < t_end:
        G, s = None, None
        for _ in range(draws):
            g = rng.integers(0, 2, (K, N_SYM * B)).astype(np.uint8)
            sg = score(spectrum(g))
            if s is None or sg > s:
                G, s = g, sg
        stale = 0
        while stale < 300 and time.time() < t_end:
            i, j = rng.integers(K), rng.integers(N_SYM * B)
            G[i, j] ^= 1
            sg = score(spectrum(G))
            if sg >= s:
                stale = 0 if sg > s else stale + 1
                s = sg
            else:
                G[i, j] ^= 1
                stale += 1
        if best is None or s > best[0]:
            best = (s, G.copy())
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=900.0)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--out")
    a = ap.parse_args()
    from data2g import front

    base = np.random.default_rng(front.FLOOR_CODE_SEED).integers(0, 2, (K, N_SYM * B)).astype(np.uint8)
    print("placeholder (front.FLOOR_CODE_SEED):", score(spectrum(base)), flush=True)
    with Pool(a.workers) as p:
        res = sorted(p.map(climb, [(s, a.seconds, a.draws) for s in range(a.workers)]), key=lambda r: r[0])
    for s, _ in res:
        print("  worker best", s)
    s, G = res[-1]
    print("best:", s, "spectrum", spectrum(G)[:s[0] + 4].tolist(), flush=True)
    if a.out:
        np.save(a.out, G)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
