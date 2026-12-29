"""How far a receiver change moves each mode's 10% failure point, in dB: ladder_study's trial on a fixed SNR grid
around mode_thresholds.json, the same seeds in both trees, both failure curves read at 10%.

    in each tree:  python tools/with_native.py --dd-budget inf scripts/ladder_shift.py run OUT.npz [--modes ...]
    then:          python scripts/ladder_shift.py compare OLD.npz NEW.npz

Finer than ladder_study's own search (0.25 dB steps, pass or fail), and with an error bar: a bootstrap over the
seeds, a trial's results at every SNR and in both trees drawn together. Positive: the new tree needs less SNR.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import data2g

sys.path.insert(0, str(Path(__file__).parent))
import ladder_study as L  # noqa: E402

from data2g.arq import policy  # noqa: E402
from data2g.arq.modes import MODES, is_cpm  # noqa: E402

FAIL = 0.1
# dB about the table's 10% point, and trials a point: an AWGN curve falls from 90% to 10% within 0.75 dB, a fading
# one takes 8 dB or more
GRID = {"awgn": (np.arange(-1.5, 0.51, 0.25), 300)}
FADING = (np.array([-1.5, -0.75, 0.0, 0.75]), 800)


def run(a):
    tree = Path(__file__).resolve().parent.parent
    assert Path(data2g.__file__).resolve().parent.parent == tree, data2g.__file__
    out = dict(np.load(a.out)) if os.path.exists(a.out) else {}
    with Pool(a.jobs) as pool:
        for name in a.modes or [m for m in MODES if not is_cpm(MODES[m]) and m in policy.MODE_THRESHOLDS]:
            for c in a.channels:
                key, (grid, n) = f"{name} {c}", GRID.get(c, FADING)
                t = policy.MODE_THRESHOLDS[name][L.CHANNELS.index(c)]
                if key in out or t is None or not np.isfinite(t):
                    continue
                jobs = [(name, c, t + d, a.seed + k) for d in grid for k in range(n)]
                out[key] = np.array(pool.map(L.trial, jobs, chunksize=20)).reshape(len(grid), n)
                out[f"{key} snr"] = t + grid
                print(key, (~out[key]).sum(axis=1), flush=True)
            np.savez(a.out, **out)


def crossing(snr, fails, n):
    """The SNR where the failure rate is FAIL: linear in log-odds between the grid points around it (or, past the
    grid's end, on its last two)."""
    p = np.minimum.accumulate((fails + 0.5) / (n + 1))
    y = np.log(p / (1 - p)) - np.log(FAIL / (1 - FAIL))
    i = int(np.clip(np.sum(y > 0) - 1, 0, len(y) - 2))
    return snr[i] + (snr[i + 1] - snr[i]) * y[i] / max(y[i] - y[i + 1], 1e-3)


def compare(a):
    A, B, rng = np.load(a.old), np.load(a.new), np.random.default_rng(0)
    by = {}
    print(f"{'mode':18s} {'chan':5s} {'old':>7s} {'new':>7s} {'gain dB':>8s} {'+-SE':>5s}")
    for key in sorted(k for k in A.files if not k.endswith(" snr") and k in B.files):
        snr, x, y = A[f"{key} snr"], ~A[key], ~B[key]
        n = x.shape[1]
        at = lambda f, i: crossing(snr, f[:, i].sum(axis=1), n)  # noqa: E731
        every = np.arange(n)
        old, new = at(x, every), at(y, every)
        se = np.std([at(x, i) - at(y, i) for i in rng.integers(0, n, (400, n))])
        name, c = key.rsplit(" ", 1)
        out = "" if snr[0] <= min(old, new) and max(old, new) <= snr[-1] else "  (off the grid)"
        print(f"{name:18s} {c:5s} {old:7.2f} {new:7.2f} {old - new:+8.2f} {se:5.2f}{out}")
        by.setdefault(((MODES[name].band), c), []).append((old - new, se))
    print("\nmean over a band's modes")
    for (band, c), v in sorted(by.items()):
        d, s = np.array(v).T
        print(f"{band:4s} {c:5s} {d.mean():+5.2f} dB +-{np.sqrt(np.sum(s**2)) / len(s):4.2f}  ({d.min():+.2f} to {d.max():+.2f}, {len(d)} modes)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--modes", nargs="+")
    r.add_argument("--channels", nargs="+", default=list(L.CHANNELS))
    r.add_argument("--jobs", type=int, default=8)
    r.add_argument("--seed", type=int, default=90000)
    c = sub.add_parser("compare")
    c.add_argument("old")
    c.add_argument("new")
    a = ap.parse_args()
    (run if a.cmd == "run" else compare)(a)


if __name__ == "__main__":
    main()
