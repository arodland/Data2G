"""A 200 Hz front on the floor grid (WS-200 study): 16 symbols on 8 of
c16r25's 16 tones (tones LO..LO+7, 25 Hz apart, 40 ms), so a listener scores
it on the floor grid's coarse spectrogram (front.scan's per-grid rows) as one
more template, with no FFT of its own.

Cost, as scripts/front_search.py's: the worst share of a template's symbols
matched (coincidences over its length) over every time shift and whole-bin
shift within +-150 Hz (+-6 bins at 25 Hz), for the candidate on itself
((0, 0) excepted), on FLOOR and FLOOR_MID, and FLOOR and FLOOR_MID on it;
ties by how many shifts reach it, then the sum of squares. Each of the 8
tones is used twice. Simulated annealing over swaps, random restarts.

    python -m scripts.front200_search --workers 4 --seconds 120
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import time
from multiprocessing import Pool

import numpy as np

from data2g import front

N, M8, LO = 16, 8, 4  # symbols; tones used; the lowest, as a FLOOR_GRID index (tones 4..11: the grid's middle)
# --tones 6: tones 5..10 (156 Hz holds 99% of the power, against 8 tones' 205 Hz: a 200 Hz segment with margin)
DK = int(np.ceil(front.REACH_HZ / front.FLOOR_GRID.rate))  # 6 whole-bin shifts each way
FLOOR = np.asarray(front.FLOOR)
FLOOR_MID = np.asarray(front.FLOOR_MID)


def shift_counts(tmpl: np.ndarray, seq: np.ndarray, skip_zero: bool) -> np.ndarray:
    """Per (dk, tau): coincidences tmpl[r] + dk == seq[r + tau] over the rows both cover."""
    n, L = len(tmpl), len(seq)
    taus = np.arange(-(n - 1), L)
    idx = np.arange(n)[:, None] + taus[None, :]
    ok = (idx >= 0) & (idx < L)
    got = seq[np.clip(idx, 0, L - 1)]
    out = np.stack([((got == (tmpl[:, None] + dk)) & ok).sum(axis=0) for dk in range(-DK, DK + 1)])
    if skip_zero:
        out[DK, n - 1] = 0
    return out


def scores(p: np.ndarray) -> dict:
    """name -> per-shift coincidence shares (the detector's mean share on a clean signal)."""
    return {"self": shift_counts(p, p, True) / N, "on_floor": shift_counts(p, FLOOR, False) / N,
            "on_mid": shift_counts(p, FLOOR_MID, False) / N, "floor_on": shift_counts(FLOOR, p, False) / len(FLOOR),
            "mid_on": shift_counts(FLOOR_MID, p, False) / len(FLOOR_MID)}


NO_RUNS = False  # --no-runs: no tone twice in a row (a repeat matches slow-symbol data: front200_study's ws625)


def cost(p: np.ndarray) -> tuple:
    if NO_RUNS and (p[1:] == p[:-1]).any():
        return 1.0, 0, 0.0
    c = np.concatenate([v.ravel() for v in scores(p).values()])
    worst = float(c.max())
    return round(worst, 4), int(np.isclose(c, worst).sum()), round(float((c ** 2).sum()), 4)


def anneal(args):
    global NO_RUNS, M8, LO, N
    seed, seconds, NO_RUNS, M8, LO, N = args
    rng = np.random.default_rng(seed)
    best = None
    t_end = time.time() + seconds
    while time.time() < t_end:
        p = rng.permutation(np.resize(np.arange(LO, LO + M8), N))  # each tone N // M8 or one more times
        c, temp = cost(p), 2.0
        for _ in range(4000):
            i, j = rng.integers(N, size=2)
            if p[i] == p[j]:
                continue
            q = p.copy()
            q[i], q[j] = q[j], q[i]
            cq = cost(q)
            d = (cq[0] - c[0]) * 2400 + (cq[1] - c[1]) + (cq[2] - c[2]) * 10
            if d <= 0 or rng.random() < np.exp(-d / temp):
                p, c = q, cq
            temp *= 0.999
            if best is None or c < best[0]:
                best = (c, p.tolist())
    return best


def main():
    global N
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--seed0", type=int, default=200_000)
    ap.add_argument("--no-runs", action="store_true", help="no tone twice in a row")
    ap.add_argument("--tones", type=int, default=M8, help="tones used, centred in the floor grid's 16")
    ap.add_argument("--symbols", type=int, default=N)
    a = ap.parse_args()
    with Pool(a.workers) as pool:
        res = pool.map(anneal, [(a.seed0 + k, a.seconds, a.no_runs, a.tones, (16 - a.tones) // 2, a.symbols)
                                for k in range(a.workers)])
    N = a.symbols
    res.sort()
    for c, p in res:
        print(c, tuple(p))
    c, p = res[0]
    print("\nbest:", tuple(p), "cost", c)
    for k, v in scores(np.asarray(p)).items():
        print(f"  {k:9s} worst share {v.max():.3f}")
    print("  FLOOR on itself (reference):", int(shift_counts(FLOOR, FLOOR, True).max()), "of", len(FLOOR))


if __name__ == "__main__":
    main()
