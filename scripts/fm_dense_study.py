"""Would 512 or 1024 points pay on FM's static paths? (docs/fm-adaptive.md)

data2g.movable's burst and receiver in 40 ms symbols, its f108 codes on denser grids: 1024 points (square, Gray) and 512 (a cross, labelled
so that neighbours mostly differ in one bit). The opening is not sent or looked for: the receiver is told where the data are. What decides
it is the radios' own noise and distortion, which no carrier strength mends, so the audio chain's noise (fmchannel.Radio.ceiling_db) is swept
with CNR, and every mode is also sent quieter.

Rate: codewords read over air time, best code of each size at the best level of the ones tried.

    DATA2G_PROFILE=fm python -m scripts.fm_dense_study [--trials 10] [--workers 14]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from data2g import codes, config, constellation, fmchannel as F, movable as mv, singlecarrier as sc
from data2g.config import FS

SECONDS = 2.0
LEVELS = {"flat": (0.0, -2.5), "mic": (-3.0, -6.0)}  # dB from the drive 15 kHz allows
TILT = {"flat": 3.0, "mic": -3.0}
WIDE = {"flat": (300, 5650), "mic": (300, 3150)}
CNRS, CEILINGS = (20, 24, 28, 32, 38), (30.0, 35.0, 40.0)
SIZES = {256: ("f108-256l-r75", "f108-256l-r80", "f108-256l-r87"), 512: (3240, 3456, 3776), 1024: (2896, 3240, 3456, 3776)}  # names, or info bits of 4320


def cross512() -> np.ndarray:
    """A 24 x 24 grid without its corners (4 x 4 each), unit power: a 32 x 16 Gray rectangle, its ends folded onto the top and bottom."""
    gray = lambda n: np.argsort([i ^ i >> 1 for i in range(n)])  # noqa: E731  label -> place
    i, q = np.meshgrid(2 * gray(32) - 31, 2 * gray(16) - 15, indexing="ij")
    i, q = i.ravel().astype(float), q.ravel().astype(float)
    out = np.abs(i) > 23
    a, b = i.copy(), q.copy()
    a[out], b[out] = np.sign(i[out]) * np.abs(q[out]), np.sign(q[out]) * (np.abs(i[out]) - 8)
    p = a + 1j * b
    assert len(set(p)) == 512
    return p / np.sqrt(np.mean(np.abs(p) ** 2))


@functools.cache
def register() -> dict:
    """{size: its codes' names}; the denser ones put among config's and movable's for this process."""
    sets, load = {"cross512": cross512()}, constellation.load
    constellation.load = lambda name: sets[name] if name in sets else load(name)
    base, out = config.SUBMODES["f108-256l-r75"], {}
    for size, rates in SIZES.items():
        out[size] = []
        for r in rates:
            if isinstance(r, str):
                out[size].append(r)
                continue
            name = f"{size}-r{100 * r / base.coded_bits:.0f}"
            # (a SubmodeSpec's code length goes with its constellation; this has f108's 256-point modes', whatever the points)
            config.SUBMODES[name] = sc.Spec(0, name, "cross512" if size == 512 else "gray-qam1024", r, 40.0, 0.0, base.coded_bits)
            out[size].append(name)
    mv.CODES = (*mv.CODES, *(n for ns in out.values() for n in ns if n not in mv.CODES))
    return out


def layout(radio, code):
    register()
    return mv.Layout(*WIDE[radio], "slow", code)


def n_codewords(lay):
    size, every = mv.SYMBOLS[lay.symbol]
    return int(SECONDS * FS / (size + mv.CP) * (1 - 1 / every) * len(lay.carriers) * lay.bits / lay.spec.coded_bits)


def section(radio, code, t):
    lay = layout(radio, code)
    rng = np.random.default_rng(8000 + t)
    sent = [rng.bytes(codes.payload_bytes(lay.spec)) for _ in range(n_codewords(lay))]
    x = mv.modulate(sent, lay, tilt_db_oct=TILT[radio])
    return lay, sent, x[config.LEADIN_SAMPLES + mv.opening_samples() : len(x) - config.LEADOUT_SAMPLES]


@functools.lru_cache(maxsize=None)
def drive(radio):
    return F.drive_for_bandwidth(section(radio, "f108-256l-r75", 0)[2], radio, 15_000.0, "db26")[0]


def job(args):
    radio, size, code, level, ceiling, cnr, t = args
    lay, sent, x = section(radio, code, t)
    pad, delay = FS // 4, 9 if radio == "mic" else 1
    d = drive(radio) * 10 ** (level / 20)
    # the chain's noise is set against a full-level burst's audio, so a quieter one is that much nearer to it
    ch = F.FmChannel("static", replace(F.RADIOS[radio], ceiling_db=ceiling + level), cnr, seed=t, duration_s=4.0, drive_dev_hz=d,
                     ppm=float(np.random.default_rng(t).uniform(-60, 60)))
    y = ch.apply(np.concatenate([np.zeros(pad), x, np.zeros(pad)]))
    at = pad + delay
    r = mv.soft(y, dict(layout=lay, n_cw=len(sent), at=at, end=at + len(x)))
    got = codes.decode_many(lay.spec, r["llr"])
    return args[:6], sum(ok and p == s for (p, ok), s in zip(got, sent)) * lay.spec.k / (len(x) / FS) / 1000, 10 * np.log10(len(r["snr"]) / np.sum(1 / r["snr"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    jobs = [(r, s, c, lv, ce, q, t) for r in WIDE for s, cs in register().items() for c in cs for lv in LEVELS[r] for ce in CEILINGS for q in CNRS
            for t in range(a.first, a.first + a.trials)]
    rate, snr = defaultdict(list), defaultdict(list)
    with ProcessPoolExecutor(a.workers) as ex:
        for k, v, s in ex.map(job, jobs, chunksize=8):
            rate[k].append(v)
            snr[k].append(s)
    for r in WIDE:
        print(f"\n{r}, {WIDE[r][0]} to {WIDE[r][1]} Hz: kbit/s (best code, level dB); last column the S/N across the band at CNR {CNRS[-1]}, 256 points")
        for ce in CEILINGS:
            for s, cs in register().items():
                line = []
                for q in CNRS:
                    v, c, lv = max((np.mean(rate[r, s, c, lv, ce, q]), c, lv) for c in cs for lv in LEVELS[r])
                    line.append(f"{v:5.1f} ({c.split('-r')[-1]}, {lv:+.0f})")
                top = max(np.mean(snr[r, s, c, lv, ce, CNRS[-1]]) for c in cs for lv in LEVELS[r])
                print(f"  chain S/N {ce:.0f} dB, {s:4} points: " + "  ".join(f"{q}: {v:16}" for q, v in zip(CNRS, line)) + f"  {top:4.1f} dB")


if __name__ == "__main__":
    main()
