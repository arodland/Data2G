"""The 200 Hz head's header code (#508): 20 bits (12 info + CRC-8) on 32
symbols of 7 tones (tones 4..10 of the floor grid), read by exhaustive ML.
scripts/front200_gate.py measured the head with a random codebook (2^20
words of 32 uniform symbols, seeded); this study looks for a real code that
matches it.

Codes (word index = the 20 bits, info then CRC, MSB first, as the floor
header's):
  rand     front200_gate's random codebook (np.random.default_rng([508, 7,
           32])): the bound, but 32 MB, and no structure a reader can use
  z7:S     binary-input, mod-7 map: tone_j = sum_i bit_i * A[i, j] mod 7,
           A a (20, 32) matrix drawn as default_rng([508, 7, 32, S])
           .integers(0, 7). 640 bytes. Two words differ at symbol j by
           sum over their differing bits of +-A[i, j] mod 7, uniform for a
           random A, so its distance profile is the random codebook's in
           expectation. A reader can walk all 2^20 words in Gray order, one
           row added or subtracted mod 7 a step: native's floor header walk
           with XOR replaced by a mod-7 add.
  pair5    binary linear (default_rng([508, 5, 80]), 20 x 80 bits), 5 bits
           a symbol pair onto 32 of the 49 tone pairs (the 32 with the
           largest sum of pairwise distances, greedy): the obvious binary
           mapping, which gives up log2(49) - 5 = 0.61 bits a pair
  ctl30    z7:0 with its last 2 symbols carrying nothing (tone 0): a
           control that must lose, so the study can see a small loss

Monte Carlo, paired: trial k draws the sent word, each symbol's fading, and
the noise on all 16 grid tones once per channel; every code sees the same
draws (a code only moves which tone carries the signal) at every Es/N0. The
read is the head's (front200_gate.header_stats): cpm.tone_metric over the
grid's 16 tones, tones 4..10 kept, ML over all 2^20 words. Channels: awgn;
ray (Rayleigh, independent per symbol); slow (Rayleigh, 1 Hz Gaussian Doppler
across the header's 1.28 s, as floor_code_study's). A failure is an ML word
that is not the sent one; undetected is a failure whose CRC passes.

Scoring: z7 and pair5 split the word into its high and low 10 bits, so every
word's score is one (1024 x q*S) @ (q*S x 1024) product: per symbol, a one-hot
of the high half's value times a table over the low half's. rand is a gather.

    python -m scripts.front200_code mc --trials 4000 --out runs/front200_code/mc.npz
    python -m scripts.front200_code report runs/front200_code/mc.npz

Found (2026-12-16, 4000 trials a point, seeds 508000..511999; Es/N0 per
symbol, dB; 10% / 1% points, log-linear between grid points):

  code    awgn          ray           slow
  rand    2.69 / 3.84   3.67 / 5.14   6.37 / 10.42
  z7:0    2.68 / 3.82   3.70 / 5.18   6.33 / 10.50
  z7:1    2.70 / 3.84   3.70 / 5.18   6.37 / 10.46
  z7:2    2.72 / 3.75   3.69 / 5.14   6.31 / 10.58
  z7:3    2.70 / 3.83   3.71 / 5.18   6.31 / 10.50
  pair5   2.71 / 3.80   3.78 / 5.26   6.46 / 10.74
  ctl30   2.88 / -      4.01 / 5.54   6.65 / 10.85

Every z7 draw matches the random codebook: 10% points within 0.04 dB, and
paired differences within about 2 SE at every point (the largest, z7:2 awgn
3.25 dB, +0.005 +- 0.0026). pair5 loses up to 0.11 dB (ray, slow), the
control 0.2-0.34 dB, so the study sees that size of loss. Undetected
failures (a wrong word passing CRC-8) are about 1/256 of failures in every
code. z7:0, the first draw, taken unselected; front200_gate's p7x24+z7 arm
checks it on the whole head.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from data2g import cpm, front  # noqa: E402
from scripts import front200_gate as GT  # noqa: E402

K = GT.K  # 20
HALF = K // 2
NH, M, LO = 32, 7, 4  # header symbols, tones, the lowest (p7x24+h32's)
NG = 16  # the floor grid's tones, all scored as the head's read does
SYM_RATE = front.FLOOR_GRID.rate
SEED0 = 508000
GRID = {"awgn": (1.0, 1.75, 2.5, 3.25, 4.0), "ray": (2.5, 3.5, 4.5, 5.5, 6.5), "slow": (3.0, 5.5, 8.0, 10.5, 13.0)}
SLOW_SPREAD_HZ = 1.0  # 2 sigma of the Gaussian Doppler spectrum, as floor_code_study's
CODES = ("rand", "z7:0", "z7:1", "z7:2", "z7:3", "pair5", "ctl30")


def z7_matrix(seed: int) -> np.ndarray:
    return GT.z7_matrix(seed, M, NH)


def _bits(n: int, k: int) -> np.ndarray:
    return ((np.arange(n)[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.int64)


def pair_map() -> np.ndarray:
    """(32, 2) tone pairs for 5-bit values: greedily the pair that adds the most Hamming distance to those taken."""
    allp = np.array([(a, b) for a in range(M) for b in range(M)])
    taken = [0]
    while len(taken) < 32:
        d = (allp[:, None, :] != allp[taken][None, :, :]).sum(axis=(1, 2)).astype(float)
        d[taken] = -1
        taken.append(int(np.argmax(d)))
    return allp[taken]


class Z7:
    """tones = bits @ A mod 7; halves: high bits' sum U, low bits' L, tone = (U + L) mod 7."""

    def __init__(self, A: np.ndarray, blank: int = 0):
        self.A = A.copy()
        if blank:
            self.A[:, -blank:] = 0
        hb = _bits(1 << HALF, HALF)
        self.U = (hb @ self.A[:HALF]) % M  # (1024, NH)
        self.L = (hb @ self.A[HALF:]) % M
        self.OH = np.zeros((1 << HALF, NH * M), np.float32)  # one-hot of U, per symbol
        self.OH[np.arange(1 << HALF)[:, None], np.arange(NH) * M + self.U] = 1

    def tones(self, word: int) -> np.ndarray:
        return (self.U[word >> HALF] + self.L[word & ((1 << HALF) - 1)]) % M

    def scores(self, metric: np.ndarray) -> np.ndarray:
        """(NH, M) metric -> (2^20,) every word's sum of its tones' metrics."""
        x = np.arange(M)
        T = metric[np.arange(NH)[:, None, None], (x[None, :, None] + self.L.T[:, None, :]) % M]  # (NH, M, 1024)
        return (self.OH @ T.reshape(NH * M, -1).astype(np.float32)).ravel()


class Pair5:
    """Binary linear, 5 bits a symbol pair onto pair_map()."""

    def __init__(self):
        self.G = np.random.default_rng([508, 5, 80]).integers(0, 2, (K, 80)).astype(np.int64)
        self.P = pair_map()
        hb = _bits(1 << HALF, HALF)
        w5 = 1 << np.arange(4, -1, -1)
        self.U = ((hb @ self.G[:HALF]) % 2).reshape(-1, NH // 2, 5) @ w5  # (1024, 16) 5-bit values
        self.L = ((hb @ self.G[HALF:]) % 2).reshape(-1, NH // 2, 5) @ w5
        self.OH = np.zeros((1 << HALF, NH // 2 * 32), np.float32)
        self.OH[np.arange(1 << HALF)[:, None], np.arange(NH // 2) * 32 + self.U] = 1

    def tones(self, word: int) -> np.ndarray:
        v = self.U[word >> HALF] ^ self.L[word & ((1 << HALF) - 1)]
        return self.P[v].ravel()

    def scores(self, metric: np.ndarray) -> np.ndarray:
        x = np.arange(32)
        v = x[None, :, None] ^ self.L.T[:, None, :]  # (16, 32, 1024)
        p = np.arange(NH // 2)[:, None, None]
        T = metric[2 * p, self.P[v, 0]] + metric[2 * p + 1, self.P[v, 1]]
        return (self.OH @ T.reshape(NH // 2 * 32, -1).astype(np.float32)).ravel()


class Rand:
    def __init__(self):
        self.book = GT.book("p7x24+h32")  # (2^20, NH) flat tone + M * symbol

    def tones(self, word: int) -> np.ndarray:
        return (self.book[word] - M * np.arange(NH)).astype(int)

    def scores(self, metric: np.ndarray) -> np.ndarray:
        flat = metric.astype(np.float32).ravel()
        out = np.empty(1 << K, np.float32)
        for c in range(0, 1 << K, GT.CHUNK):
            out[c:c + GT.CHUNK] = flat[self.book[c:c + GT.CHUNK]].sum(axis=1)
        return out


def make(name: str):
    if name == "rand":
        return Rand()
    if name == "pair5":
        return Pair5()
    if name == "ctl30":
        return Z7(z7_matrix(0), blank=2)
    if name.startswith("z7:"):
        return Z7(z7_matrix(int(name[3:])))
    raise ValueError(name)


def _fading(chan: str, rng) -> np.ndarray:
    if chan == "awgn":
        return np.ones(NH, complex)
    if chan == "ray":
        return (rng.standard_normal(NH) + 1j * rng.standard_normal(NH)) / np.sqrt(2)
    n = 256
    f = np.fft.fftfreq(n, 1 / SYM_RATE)
    shape = np.exp(-f ** 2 / (2 * (SLOW_SPREAD_HZ / 2) ** 2) / 2)
    h = np.fft.ifft((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * shape)
    return h[:NH] / np.sqrt(np.sum(shape ** 2) * 2 / n ** 2)


_C = {}


def _init(names):
    for n in names:
        _C[n] = make(n)


def mc_trial(k: int) -> np.ndarray:
    """(channel, Es/N0, code) uint8: 0 read right, 1 failed, 2 failed and the wrong word's CRC passed."""
    names = list(_C)
    ok = GT.crc_ok()
    out = np.zeros((len(GRID), max(len(v) for v in GRID.values()), len(names)), np.uint8)
    for ci, (chan, points) in enumerate(GRID.items()):
        rng = np.random.default_rng([SEED0 + k, ci])
        info = int(rng.integers(0, 1 << front.HDR_K))
        word = int(np.flatnonzero(ok[info << front.HDR_CRC:(info + 1) << front.HDR_CRC])[0]) + (info << front.HDR_CRC)
        h = _fading(chan, rng)
        own = (rng.standard_normal(NH) + 1j * rng.standard_normal(NH)) / np.sqrt(2)
        noise = rng.exponential(1.0, (NH, NG))  # |CN(0, 1)|^2 on every grid tone
        for pi, esn0 in enumerate(points):
            sent = np.abs(h * 10 ** (esn0 / 20) + own) ** 2
            for ni, name in enumerate(names):
                code = _C[name]
                t = code.tones(word) + LO
                E = noise.copy()
                E[np.arange(NH), t] = sent  # the sent tone's column only moves between codes
                s = code.scores(cpm.tone_metric(GT.G, E, "lock")[:, LO:LO + M])
                best = int(np.argmax(s))
                if best != word:
                    out[ci, pi, ni] = 2 if ok[best] else 1
    return out


def cmd_mc(a):
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.codes,)) as p:
        res = []
        for i, r in enumerate(p.imap(mc_trial, range(a.first, a.first + a.trials), chunksize=4)):
            res.append(r)
            if (i + 1) % 250 == 0:
                print(f"  {i + 1} trials, {time.time() - t0:.0f} s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, fail=np.stack(res), names=np.array(a.codes), first=a.first,
                        **{f"grid_{c}": np.array(v) for c, v in GRID.items()})
    print("wrote", a.out)
    report(a.out)


def crossing(x, p, target):
    lp = np.log(np.maximum(p, 1e-9))
    for i in range(len(x) - 1):
        if p[i] >= target > p[i + 1]:
            return x[i] + (x[i + 1] - x[i]) * (lp[i] - np.log(target)) / (lp[i] - lp[i + 1])
    return None


def report(path):
    d = np.load(path)
    fail, names = d["fail"], [str(n) for n in d["names"]]
    n = len(fail)
    print(f"{n} trials, seeds {SEED0 + int(d['first'])}..{SEED0 + int(d['first']) + n - 1}")
    ref = names.index("rand")
    for ci, chan in enumerate(GRID):
        x = d[f"grid_{chan}"]
        f = fail[:, ci, :len(x)] > 0
        print(f"\n{chan}: failure rate at Es/N0 {' / '.join(f'{v:g}' for v in x)} dB; [10% point, 1% point] dB")
        for ni, name in enumerate(names):
            p = f[:, :, ni].mean(axis=0)
            c = [crossing(x, p, t) for t in (0.1, 0.01)]
            und = (fail[:, ci, :len(x), ni] == 2).sum()
            print(f"  {name:6s} " + " / ".join(f"{v:.4f}" for v in p)
                  + "  [" + ", ".join("-" if v is None else f"{v:.2f}" for v in c) + f"]  undetected {und}")
        print("  paired difference from rand (code - rand), +-1 SE:")
        for ni, name in enumerate(names):
            if ni == ref:
                continue
            b = (f[:, :, ni] & ~f[:, :, ref]).sum(axis=0)
            c = (~f[:, :, ni] & f[:, :, ref]).sum(axis=0)
            se = np.sqrt(np.maximum(b + c - (b - c) ** 2 / n, 0)) / n
            print(f"  {name:6s} " + " / ".join(f"{(bi - c_) / n:+.4f}+-{s:.4f}" for bi, c_, s in zip(b, c, se)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mc")
    m.add_argument("--codes", nargs="+", default=list(CODES))
    m.add_argument("--trials", type=int, default=4000)
    m.add_argument("--first", type=int, default=0)
    m.add_argument("--workers", type=int, default=4)
    m.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("path")
    a = ap.parse_args()
    if a.cmd == "mc":
        cmd_mc(a)
    else:
        report(a.path)


if __name__ == "__main__":
    main()
