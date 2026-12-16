"""Universal front (#375): front.PRIME_THR. front.prime_score's best on
windows with no floor burst in them: white noise, and other grids' CPM data
(random tones at 0-20 dB). The window is receiver.ReplySlot's +-TOL_S.

    python -m scripts.front_prime_fa --windows 6000
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from data2g import cpm, front, hfchannel  # noqa: E402
from data2g.config import FS  # noqa: E402
from data2g.receiver import ReplySlot  # noqa: E402


def job(seed):
    rng = np.random.default_rng(seed)
    w = int(2 * ReplySlot.TOL_S * FS)
    n = w + front.floor_head_samples() + FS
    kind = ("noise", "c8r50", "c16r25", "c32r62", "c8w50")[seed % 5]
    if kind == "noise":
        x = rng.normal(size=n)
    else:
        g = cpm.GRIDS[kind]
        x = hfchannel.awgn(cpm.tones(g, rng.integers(0, g.m, n // g.T + 1))[:n], float(rng.uniform(0, 20)), seed=seed)
    return kind, front.prime_score(x, FS // 4, FS // 4 + w, float(rng.uniform(-40, 40)))[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=6000)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    with Pool(a.jobs) as p:
        res = p.map(job, range(375000, 375000 + a.windows), chunksize=20)
    for k in dict.fromkeys(r[0] for r in res):
        v = np.array([s for kk, s in res if kk == k and np.isfinite(s)])
        n = sum(1 for kk, _ in res if kk == k)
        print(f"{k:7s} {n} windows, {len(v)} with a known header: max {v.max() if len(v) else float('nan'):.1f}, "
              f"99th {np.percentile(v, 99) if len(v) else float('nan'):.1f}")
