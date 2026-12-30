"""Paired loss-study comparison: delivered_Bps per (cell, seed), arm b against arm a. python paired.py a.csv b.csv"""
import csv, sys
from collections import defaultdict
import numpy as np


def load(p):
    d = {}
    for r in csv.DictReader(open(p)):
        d[r["channel"], float(r["snr"]), r["seed"]] = float(r["delivered_Bps"])
    return d


a, b = load(sys.argv[1]), load(sys.argv[2])
by = defaultdict(list)
for k in a:
    if k in b:
        by[k[:2]].append((a[k], b[k]))
print(f"{'cell':14s} {'n':>3s} {'a bps':>7s} {'b bps':>7s} {'delta':>7s} {'SE':>5s}")
tot = []
for c, v in by.items():
    v = np.array(v) * 8
    d = v[:, 1] - v[:, 0]
    pct, se = 100 * d.mean() / v[:, 0].mean(), 100 * d.std(ddof=1) / np.sqrt(len(d)) / v[:, 0].mean()
    tot.append(pct)
    print(f"{c[0] + ':' + format(c[1], 'g'):14s} {len(d):3d} {v[:, 0].mean():7.1f} {v[:, 1].mean():7.1f} {pct:+6.1f}% {se:5.1f}")
print(f"mean of cells {np.mean(tot):+.1f}%")
