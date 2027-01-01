"""FM data formats with movable bands: how long a symbol, how many pilots? (docs/fm-adaptive.md)

One OFDM data section on any band of a 16 kHz grid: symbols of M samples behind 2 ms of prefix, a pilot symbol every `every` and
at the end, each codeword's cells spread over the whole section, whose length is the same (SECONDS) for every format. Codes and
constellations are f108's, one set for all bands. The codewords are really decoded.

The receiver knows when the section starts (a narrow opening ahead of it would say), not the clocks' offset: that it fits on the
pilots, and resamples. An FM audio channel is the radios' fixed response, so one channel estimate serves the section, each symbol
weighted by its own noise (clicks, dropouts), refined three times on the demapper's beliefs.

Rate: codewords read over air time, the best code and constellation at each CNR, averaged over trials (the same path, noise and
clock offset for every format). The opening's air time is left out: the same for all.

    DATA2G_PROFILE=fm python -m scripts.fm_format_study symbols --radio mic --conditions static --out NAME
    DATA2G_PROFILE=fm python -m scripts.fm_format_study report --out NAME[,NAME]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import functools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import signal

import data2g
from data2g import codes, config, constellation, fmchannel as F, singlecarrier as sc
from data2g.config import FS

ROOT = Path(__file__).resolve().parent.parent
assert ROOT in Path(data2g.__file__).resolve().parents and config.PROFILE == "fm", data2g.__file__
OUT = ROOT / "runs" / "fm_format"
SECONDS, PAD, CP = 2.0, FS // 2, 32
# name: (samples a symbol, symbols from a pilot to the next)
NUMEROLOGIES = {"20ms/4": (320, 4), "20ms/6": (320, 6), "20ms/12": (320, 12), "40ms/6": (640, 6), "40ms/12": (640, 12),
                "40ms/24": (640, 24), "80ms/12": (1280, 12)}
CODES = ("f108-qpsk-r21", "f108-qpsk-r41", "f108-qpsk-r60", "f108-16qam-r41", "f108-64l-r40", "f108-64l-r50", "f108-64l-r67", "f108-64l-r80",
         "f108-256l-r67", "f108-256l-r75", "f108-256l-r80", "f108-256l-r87")
MIC_TILT, FLAT_TILT = -3.0, 3.0  # dB/octave (docs/fm-single-carrier-study.md)
MIC_SHARE = {2: 1.0, 4: 1.0, 6: 0.85, 8: 0.7}  # of the drive 15 kHz allows
WIDTH_HZ = 15_000.0
PPM = 60.0  # clock offsets: uniform within it


def bits_of(code: str) -> int:
    return constellation.bits_per_symbol(constellation.load(config.SUBMODES[code].constellation))


@functools.lru_cache(maxsize=None)
def grid(num: str, lo: float, hi: float):
    """(carrier numbers, data symbol mask, pilots (symbols, carriers))."""
    M, every = NUMEROLOGIES[num]
    k = np.arange(int(np.ceil(lo * M / FS)), int(hi * M / FS) + 1)
    n = int(SECONDS * FS) // (M + CP)
    data = np.arange(n) % every != 0
    data[-1] = False
    return k, data, np.exp(2j * np.pi * np.random.default_rng(11).random((n, len(k))))


def n_codewords(code: str, num: str, lo: float, hi: float) -> int:
    k, data, _ = grid(num, lo, hi)
    return int(data.sum()) * len(k) * bits_of(code) // config.SUBMODES[code].coded_bits


def full_rate(code: str, num: str, lo: float, hi: float) -> float:
    """kbit/s with every data cell in use: a section of whole codewords leaves up to 14% of them out, more or less by chance."""
    k, data, _ = grid(num, lo, hi)
    return int(data.sum()) * len(k) * bits_of(code) * config.SUBMODES[code].k / config.SUBMODES[code].coded_bits / SECONDS / 1000


@functools.lru_cache(maxsize=64)
def deal(n_cells: int, used: int) -> np.ndarray:
    """Cells of the section that carry bits, in codeword order: every codeword all over it."""
    return np.random.default_rng(12).permutation(n_cells)[:used]


def tilt(k: np.ndarray, M: int, db_oct: float) -> np.ndarray:
    g = (k * FS / M / 1000) ** (db_oct / (20 * np.log10(2)))
    return g / np.sqrt(np.mean(g**2))


def burst(code: str, num: str, lo: float, hi: float, db_oct: float, seed: int):
    """(payloads, cells sent (symbols, carriers), audio at unit rms)."""
    spec = config.SUBMODES[code]
    M = NUMEROLOGIES[num][0]
    k, data, X = grid(num, lo, hi)
    X = X.copy()
    n_cw, m, rng = n_codewords(code, num, lo, hi), bits_of(code), np.random.default_rng(1000 + seed)
    sent = [rng.bytes(codes.payload_bytes(spec)) for _ in range(n_cw)]
    coded = np.concatenate([codes.encode(spec, p, 0, index=i) for i, p in enumerate(sent)])
    coded = np.r_[coded, rng.integers(0, 2, -len(coded) % m)].astype(np.uint8)
    cells = constellation.modulate(coded, constellation.load(spec.constellation))
    block = X[data].ravel()  # (cells that no codeword needs carry the pilots' phases)
    block[deal(len(block), len(cells))] = cells
    X[data] = block.reshape(-1, len(k))
    S = np.zeros((len(X), M // 2 + 1), complex)
    S[:, k] = X * tilt(k, M, db_oct)
    s = np.fft.irfft(S, M, axis=1)
    x = np.concatenate([s[:, -CP:], s], 1).ravel()
    return sent, X, x / x.std()


def symbols(y: np.ndarray, at: float, num: str, k: np.ndarray, n: int) -> np.ndarray:
    M = NUMEROLOGIES[num][0]
    i = int(round(at))
    return np.fft.rfft(y[i:i + n * (M + CP)].reshape(n, M + CP)[:, CP // 2:CP // 2 + M], axis=1)[:, k]


def clock(Y: np.ndarray, X: np.ndarray, pil: np.ndarray, k: np.ndarray, M: int) -> float:
    """The clocks' offset, samples a sample: the one that lines the pilots up best."""
    H, t = Y[pil] * X[pil].conj(), np.flatnonzero(pil) * (M + CP)
    tried = np.arange(-1.5 * PPM, 1.5 * PPM + 1, 2.0) * 1e-6
    turn = np.exp(2j * np.pi * np.outer(tried, t)[..., None] * k / M)
    p = np.sum(np.abs((H * turn).sum(1)) ** 2, 1)
    i = int(np.clip(np.argmax(p), 1, len(p) - 2))
    a, b, c = p[i - 1:i + 2]
    return float(tried[i] + 0.5 * (a - c) / (a - 2 * b + c) * 2e-6) if a - 2 * b + c < 0 else float(tried[i])


def smooth(v: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(np.pad(v, n // 2, mode="edge"), np.ones(n) / n, "valid")


def receive(y: np.ndarray, code: str, num: str, lo: float, hi: float, trace: dict | None = None) -> list[tuple[bytes, bool]]:
    spec, M = config.SUBMODES[code], NUMEROLOGIES[num][0]
    pts, m = constellation.load(spec.constellation), bits_of(code)
    k, data, P = grid(num, lo, hi)
    n = len(data)
    off = clock(symbols(y, PAD, num, k, n), P, ~data, k, M)
    t = PAD + np.arange(n * (M + CP) + 64) * (1 + off)
    z = np.interp(t * 16, np.arange(len(y) * 16), signal.resample_poly(y, 16, 1))  # (straight lines between: -50 dB at 6 kHz)
    Y = symbols(z, 0, num, k, n)
    used = n_codewords(code, num, lo, hi) * spec.coded_bits
    at = deal(int(data.sum()) * len(k), -(-used // m))
    known = np.ones(Y[data].size, bool)
    known[at] = False  # cells no codeword needs: known
    mu, pv = np.where(data[:, None], 0, P), np.repeat(data[:, None] * 1.0, len(k), 1)
    block, bv = mu[data].ravel(), pv[data].ravel()
    block[known], bv[known] = P[data].ravel()[known], 0
    mu[data], pv[data] = block.reshape(-1, len(k)), bv.reshape(-1, len(k))
    g = np.ones(n)
    w = (pv == 0).astype(float)  # only the known cells at first
    for it in range(4):
        W = w / g[:, None]
        h = np.sum(W * Y * mu.conj(), 0) / np.maximum(np.sum(W * (np.abs(mu) ** 2 + pv), 0), 1e-12)
        e = (np.abs(Y - h * mu) ** 2 + np.abs(h) ** 2 * pv) * w
        # (a handful of pilots fitted one coefficient: that many less to divide by)
        lost = np.maximum(w.sum(0) - 1, 0.5) / np.maximum(w.sum(0), 1)
        nk = smooth(np.sum(e / g[:, None], 0) / np.maximum(w.sum(0), 1) / lost, 15 if it == 0 else 9)
        known_g = w.sum(1) > 0
        g[known_g] = np.maximum(np.sum(e / nk, 1)[known_g] / w.sum(1)[known_g], 0.3)
        if it == 0:
            g[:] = np.interp(np.arange(n), np.flatnonzero(~data), np.minimum(g[~data], 30))
        x = (Y / h)[data].ravel()
        v = (nk * g[:, None] / np.abs(h) ** 2)[data].ravel()
        L, a, b = sc.demap(x[at], np.maximum(v[at], 1e-6), np.zeros((len(at), m)), pts)
        block, bv = mu[data].ravel(), pv[data].ravel()
        block[at], bv[at] = a, b
        mu[data], pv[data] = block.reshape(-1, len(k)), bv.reshape(-1, len(k))
        w = np.ones_like(pv)
    if trace is not None:
        trace.update(f=k * FS / M, snr=np.abs(h) ** 2 / nk, clock=off * 1e6, g=g, llr=L)
    return codes.decode_many(spec, L.ravel()[:used].reshape(-1, spec.coded_bits))


@functools.lru_cache(maxsize=None)
def drive(code: str, num: str, radio: str, lo: float, hi: float) -> float:
    """Hz rms (1 kHz's): what 15 kHz occupied allows on this path, less the mic radio's back-off."""
    mic = F.RADIOS[radio].path == "mic"
    x = burst(code, num, lo, hi, MIC_TILT if mic else FLAT_TILT, 0)[2]
    return F.drive_for_bandwidth(x, radio, WIDTH_HZ, "db26")[0] * (MIC_SHARE[bits_of(code)] if mic else 1.0)


def trial(code, num, radio, cond, cnr, t, lo, hi) -> tuple[int, int]:
    """(codewords read, sent)."""
    name, mhz = (cond.split("@") + ["146"])[:2]
    sent, _, x = burst(code, num, lo, hi, MIC_TILT if F.RADIOS[radio].path == "mic" else FLAT_TILT, t)
    ch = F.FmChannel(name, radio, cnr, seed=t, duration_s=6.0, carrier_mhz=float(mhz), drive_dev_hz=drive(code, num, radio, lo, hi),
                     ppm=float(np.random.default_rng(t).uniform(-PPM, PPM)))
    y = ch.apply(np.concatenate([np.zeros(PAD), x, np.zeros(PAD)]))
    y = np.roll(y, -delay(radio, lo, hi))
    return sum(ok and p == s for (p, ok), s in zip(receive(y, code, num, lo, hi), sent)), len(sent)


@functools.lru_cache(maxsize=None)
def delay(radio: str, lo: float, hi: float) -> int:
    """The audio filters' group delay mid-band, samples (an opening would show it)."""
    r, x = F.RADIOS[radio], np.zeros(4096)
    x[1000] = 1.0
    Y = np.fft.rfft(F._band(F._band(x, r, FS), r, FS)) * np.exp(2j * np.pi * np.fft.rfftfreq(4096) * 1000)
    f = np.fft.rfftfreq(4096, 1 / FS)
    k = (f > lo + (hi - lo) / 5) & (f < hi - (hi - lo) / 5)
    return int(round(-np.polyfit(2 * np.pi * f[k] / FS, np.unwrap(np.angle(Y))[k], 1)[0]))


BAND = {"mic": (450.0, 3150.0), "flat": (300.0, 5650.0)}
COLS = ("num", "radio", "cond", "cnr", "trial", "code", "kbps", "read", "sent")


def job(args):
    """Codes from the fastest down, to the first that reads everything (a slower one can do no better)."""
    num, radio, cond, cnr, t = args
    rows = []
    for code in CODES[::-1]:
        got, n = trial(code, num, radio, cond, cnr, t, *BAND[radio])
        rows.append((num, radio, cond, cnr, t, code, round(got / n * full_rate(code, num, *BAND[radio]), 4), got, n))
        if got == n:
            break
    return rows


def run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, a.radio, c, q, t) for c in a.conditions for q in a.cnrs for t in range(a.seed, a.seed + a.trials) for n in a.nums]
    with (OUT / f"{a.out}.csv").open("w", newline="") as fh, ProcessPoolExecutor(a.workers) as ex:
        w = csv.writer(fh)
        w.writerow(COLS)
        for rows in ex.map(job, jobs, chunksize=2):
            w.writerows(rows)
    report(a)


def report(a):
    """The best code's mean rate at each CNR. A code not tried: a faster one read everything, and this one would too."""
    got = defaultdict(dict)
    for name in a.out.split(","):
        for r in csv.DictReader((OUT / f"{name}.csv").open()):
            got[r["radio"], r["cond"], float(r["cnr"]), r["num"]][r["code"], int(r["trial"])] = float(r["kbps"])
    for radio, cond in sorted({k[:2] for k in got}):
        cnrs = sorted({k[2] for k in got if k[:2] == (radio, cond)})
        nums = [n for n in NUMEROLOGIES if (radio, cond, cnrs[0], n) in got]
        print(f"\n{radio}, {cond}: kbit/s at the best code for the cell, by CNR")
        print(f"{'':9}" + "".join(f"{c:>7g}" for c in cnrs))
        for num in nums:
            line = []
            for c in cnrs:
                cell = got[radio, cond, c, num]
                trials = {t for _, t in cell}
                whole = {code: full_rate(code, num, *BAND[radio]) for code in CODES}
                line.append(max(np.mean([cell.get((code, t), whole[code]) for t in trials]) for code in CODES))
            print(f"{num:9}" + "".join(f"{v:7.2f}" for v in line))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["symbols", "report"])
    ap.add_argument("--radio", default="mic", choices=list(BAND))
    ap.add_argument("--nums", nargs="+", default=list(NUMEROLOGIES))
    ap.add_argument("--conditions", nargs="+", default=["static"])
    ap.add_argument("--cnrs", nargs="+", type=float, default=[3, 5, 7, 9, 12, 15, 20, 25])
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--seed", type=int, default=69000)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", default="symbols")
    a = ap.parse_args()
    dict(symbols=run, report=report)[a.what](a)


if __name__ == "__main__":
    main()
