"""The universal front's two patterns (#375): a short one (16 symbols, OFDM
bursts) and a long one (32, floor bursts) on 8 tones 50 Hz apart, searched
together so that neither matches itself or the other at any other placement.

Two separate patterns, not a short one nested in a long one: a nested
short front would make every lock wait 0.32 s to see whether the rest
follows before it knows where the header is.

Cost, as scripts/c8r50_front_search.py's: the worst share of a template's
symbols matched (coincidences over its length) over every time shift and
whole-bin shift within +-150 Hz, for short on short and long on long ((0, 0)
excepted), short on long and long on short; ties by how many shifts reach
it, then the sum of squares. Each tone is used equally often. Simulated
annealing over swaps, random restarts.

    python -m scripts.front_search --workers 6 --seconds 120

`--family P`: P short patterns instead (2026-11-28: the front names the
OFDM band, one pattern per sync band plus reserved ones), every pattern
against itself ((0, 0) excepted) and every other at every placement.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import time
from multiprocessing import Pool

import numpy as np

from scripts.c8r50_front_search import _shift_counts  # +-3 bins at 50 Hz: this grid's reach too

M, SHORT, LONG = 8, 16, 32


def cost(a: np.ndarray, b: np.ndarray) -> tuple:
    c = np.concatenate([_shift_counts(a, a[None], True).ravel() / SHORT, _shift_counts(b, b[None], True).ravel() / LONG,
                        _shift_counts(a, b[None], False).ravel() / SHORT, _shift_counts(b, a[None], False).ravel() / LONG])
    worst = float(c.max())
    return round(worst, 4), int(np.isclose(c, worst).sum()), round(float((c ** 2).sum()), 4)


def family_cost(ps: list) -> tuple:
    n = len(ps[0])
    c = [_shift_counts(a, a[None], True).ravel() / n for a in ps]
    c += [_shift_counts(a, b[None], False).ravel() / n for i, a in enumerate(ps) for j, b in enumerate(ps) if i != j]
    c = np.concatenate(c)
    worst = float(c.max())
    return round(worst, 4), int(np.isclose(c, worst).sum()), round(float((c ** 2).sum()), 4)


def anneal_family(args):
    seed, seconds, P, n = args
    rng = np.random.default_rng(seed)
    best = None
    t_end = time.time() + seconds
    while time.time() < t_end:
        p = [rng.permutation(np.repeat(np.arange(M), n // M)) for _ in range(P)]
        c, temp = family_cost(p), 2.0
        for _ in range(3000):
            w = int(rng.integers(P))
            i, j = rng.integers(n, size=2)
            if p[w][i] == p[w][j]:
                continue
            q = [x.copy() for x in p]
            q[w][i], q[w][j] = q[w][j], q[w][i]
            cq = family_cost(q)
            d = (cq[0] - c[0]) * 2400 + (cq[1] - c[1]) + (cq[2] - c[2]) * 10
            if d <= 0 or rng.random() < np.exp(-d / temp):
                p, c = q, cq
            temp *= 0.999
            if best is None or c < best[0]:
                best = (c, [x.tolist() for x in p])
    return best


def anneal(args):
    seed, seconds = args
    rng = np.random.default_rng(seed)
    best = None
    t_end = time.time() + seconds
    while time.time() < t_end:
        p = [rng.permutation(np.repeat(np.arange(M), n // M)) for n in (SHORT, LONG)]
        c, temp = cost(*p), 2.0
        for _ in range(3000):
            w = int(rng.integers(2))
            i, j = rng.integers(len(p[w]), size=2)
            if p[w][i] == p[w][j]:
                continue
            q = [p[0].copy(), p[1].copy()]
            q[w][i], q[w][j] = q[w][j], q[w][i]
            cq = cost(*q)
            d = (cq[0] - c[0]) * 2400 + (cq[1] - c[1]) + (cq[2] - c[2]) * 10
            if d <= 0 or rng.random() < np.exp(-d / temp):
                p, c = q, cq
            temp *= 0.999
            if best is None or c < best[0]:
                best = (c, p[0].tolist(), p[1].tolist())
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--family", type=int, default=0)
    ap.add_argument("--length", type=int, default=SHORT, help="--family: symbols a pattern (each tone length / 8 times)")
    a = ap.parse_args()
    if a.family:
        with Pool(a.workers) as pool:
            res = sorted(pool.map(anneal_family, [(s, a.seconds, a.family, a.length) for s in range(a.workers)]))
        c, ps = res[0]
        print("best cost", c, "(all:", [r[0] for r in res], ")")
        for p in ps:
            print("  ", tuple(p))
        raise SystemExit
    with Pool(a.workers) as pool:
        res = sorted(pool.map(anneal, [(s, a.seconds) for s in range(a.workers)]))
    for c, s, l in res:
        print("cost", c, "\n  short", tuple(s), "\n  long ", tuple(l))
