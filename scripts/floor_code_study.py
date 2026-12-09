"""Is the floor header's seeded random code (front.FLOOR_CODE_SEED) the one to freeze for 1.0?

scripts/design_floor_header.py searched on minimum symbol weight, found d_min 16 against the seed's 14, and no
gain in failure rate at 3000 words a point: "a search would have to score the union bound at the floor's Es/N0".
This study does that search, and judges every candidate by a paired Monte Carlo sized to see 0.1 dB.

The code: 20 bits (12 info + CRC-8) onto 24 tones of 16 (4 bits a tone), binary linear, read by exhaustive ML on
square-law tone energies (front.read_floor_header). Tones are orthogonal, so two words' confusion depends only on
how many tones differ, and the code is linear, so its symbol-weight spectrum A_d gives the union bound
sum_d A_d P2(d): P2 the pairwise error of square-law combining over d tones (Proakis, noncoherent orthogonal FSK
with diversity), AWGN and Rayleigh.

    search   hill climbing for --seconds per worker over a family and a figure, written as a (20, 96) generator:
               --family bin    any binary linear code; a move flips one generator bit
               --family gf16   GF(16)-linear [24, 5] codes (a subset: d_min up to 19 by the Griesmer bound, and
                               every word's 15 multiples share its weight); a move changes one GF(16) entry
               --figure ub     log union bound at UB_ESN0 (about the seed's 10% points), AWGN + Rayleigh
               --figure dmin   design_floor_header's (d_min, -A(d_min), -A(d_min + 1))
    mc       paired failure rates of --codes (name=path.npy; "seed" is the installed code) on synthetic tone
             energies. Trial k has one seed at every Es/N0 and in every arm: the sent word, each symbol's fading,
             the sent tone's noise and the 15 others' are the same draws for every code (a code only moves
             which tone carries the signal). Channels: awgn; ray (Rayleigh, independent per symbol); slow
             (Rayleigh, 1 Hz Gaussian Doppler spread across the header's 0.96 s). The read is
             cpm.tone_metric's, then ML over all 2^20 words (a Walsh-Hadamard transform, equal to
             read_floor_header's sum: test_floor_code_study). A failure is an ML word that is not the sent one;
             "undetected" is the part of those whose CRC passes (a wrong header accepted).
             The arm "ctl22" is a control that must lose: the seed's code with its last 2 symbols carrying
             nothing (a 22-symbol header).
    report   10% and 1% points (dB Es/N0, log-linear between grid points) and each code's paired difference
             from the seed at every point (McNemar standard error).

    python -m scripts.floor_code_study search --family bin --figure ub --out runs/floor_code/ub.npy
    python -m scripts.floor_code_study search --family gf16 --figure ub --out runs/floor_code/gf16.npy
    python -m scripts.floor_code_study search --family bin --figure dmin --out runs/floor_code/dmin.npy
    python -m scripts.floor_code_study mc --codes ub=runs/floor_code/ub.npy gf16=runs/floor_code/gf16.npy \\
        dmin=runs/floor_code/dmin.npy --trials 10000 --out runs/floor_code/mc.npz
    python -m scripts.floor_code_study report runs/floor_code/mc.npz

Found (2026-12-09, at 5d60677; searches 4 workers x 420 s each, 11000-13000 evaluations a worker; Monte Carlo
8000 trials a point, seeds 394000..401999): no code beats the seed's. Nothing to install.
- The union bound is flat. Log bound at the 10% points / 1% points (AWGN 4.1, Rayleigh 5.7 dB), and d_min:
  seed 4.9254 / -1.9752, 14; bin/ub 4.9243 / -1.9789, 16; gf16/ub 4.9238 / -1.9813, 17; bin/dmin 4.9247 /
  -1.9775, 16. The best is 0.2% of the bounded error rate under the seed: the bulk of the spectrum (weights
  21-24, which every code shares) sets it, not the few words at the bottom.
- Monte Carlo, [10% point, 1% point] dB Es/N0:
              awgn            ray             slow
    seed    [3.11, 4.19]   [4.12, 5.75]   [7.11, 11.64]
    ub      [3.09, 4.16]   [4.10, 5.77]   [7.06, 11.60]
    gf16    [3.11, 4.16]   [4.11, 5.69]   [7.09, 11.57]
    dmin    [3.10, 4.17]   [4.11, 5.77]   [7.09, 11.58]
    ctl22   [3.39, -]      [4.50, 6.17]   [7.62, 12.37]
  Every candidate is within 0.05 dB of the seed at the 10% points and 0.08 dB at the 1% points. Paired
  differences in failure rate from the seed, over all 13 points and 3 candidates: the largest is 1.9 SE
  (dmin, ray 5 dB, +0.0029 +- 0.0015, the seed ahead), 1.5 SE the other way (ub, awgn 2.5 dB, -0.0047 +-
  0.0031); what 39 comparisons of equal codes give. The control lost at every point where the seed fails at
  all, by 0.28-0.51 dB at the 10% points (awgn 3 dB +0.0570 +- 0.0031), so 0.1 dB would have shown.
- Undetected (a wrong word whose CRC passed), summed over a channel's points: 2-21 of 8000 x points for every
  code alike, about failures / 256.
- Not run: the candidates through the modem (scripts/front_floor.py). With nothing ahead on ideal energies
  there is no candidate to take there.
"""

from data2g import threads

threads.limit(1)

import argparse
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data2g import cpm, front

K = front.HDR_K + front.HDR_CRC  # 20
N_SYM, B, M = front.FLOOR_HDR_SYMS, front.FLOOR_GRID.bits, front.FLOOR_GRID.m  # 24, 4, 16
SYM_RATE = front.FLOOR_GRID.rate  # 25 symbols/s
# Es/N0 (dB) the search's union bound is taken at: about the seed's 10% failure points (design_floor_header's
# table: AWGN 3 dB 0.109; Rayleigh 5 dB 0.033 at about a factor 6 a dB)
UB_ESN0 = {"awgn": 3.0, "ray": 4.5}
GRID = {"awgn": (2.5, 3.0, 3.5, 4.0, 4.5), "ray": (4.0, 5.0, 6.0, 7.0), "slow": (6.0, 10.0, 14.0, 18.0)}
SLOW_SPREAD_HZ = 1.0  # 2 sigma of the Gaussian Doppler spectrum, as a Watterson path's
SEED0 = 394000  # trial k: SEED0 + k


def seed_code() -> np.ndarray:
    """The installed generator, as front._book builds it."""
    return np.random.default_rng(front.FLOOR_CODE_SEED).integers(0, 2, (K, N_SYM * B)).astype(np.uint8)


# --- the spectrum and the union bound ------------------------------------------------------------------------

_NIB = np.uint64(0x1111111111111111)


def _packed(G: np.ndarray) -> np.ndarray:
    """(K, 96) bits -> (K, 2) uint64: 12 symbols a word, 4 bits each."""
    g = G.reshape(K, 2, 48).astype(np.uint64)
    return (g << np.arange(47, -1, -1, dtype=np.uint64)).sum(axis=2, dtype=np.uint64)


def spectrum(G: np.ndarray) -> np.ndarray:
    """Symbol-weight distribution of all 2^K words (the zero word included): counts at weight 0..N_SYM."""
    p = _packed(G)
    halves = []
    for rows in (p[:K // 2], p[K // 2:]):
        v = np.zeros((1, 2), np.uint64)
        for r in rows:
            v = np.concatenate([v, v ^ r])
        halves.append(v)
    w = np.zeros((len(halves[0]), len(halves[1])), np.uint8)
    for c in range(2):
        x = halves[0][:, None, c] ^ halves[1][None, :, c]
        x |= (x >> np.uint64(1)) | (x >> np.uint64(2)) | (x >> np.uint64(3))
        w += np.bitwise_count(x & _NIB)
    return np.bincount(w.ravel(), minlength=N_SYM + 1)


def pep(chan: str, esn0_db: float) -> np.ndarray:
    """P2(d), d = 0..N_SYM: a wrong word d tones away outscores the sent one, square-law combining."""
    g = 10 ** (esn0_db / 10)
    out = np.zeros(N_SYM + 1)
    for d in range(1, N_SYM + 1):
        if chan == "ray":
            p = 1 / (2 + g)
            out[d] = p ** d * sum(math.comb(d - 1 + k, k) * (1 - p) ** k for k in range(d))
        else:
            x = d * g / 2
            s = sum(x ** n / math.factorial(n) * sum(math.comb(2 * d - 1, k) for k in range(d - n)) for n in range(d))
            out[d] = math.exp(-x) * s / 2 ** (2 * d - 1)
    return out


def log_ub(sp: np.ndarray, esn0: dict = UB_ESN0) -> float:
    """Sum over channels of log(union bound on the word error rate); smaller is better."""
    a = sp.astype(float)
    a[0] = 0
    return float(sum(np.log(a @ pep(c, e)) for c, e in esn0.items()))


def dmin_score(sp: np.ndarray) -> tuple:
    d = int(np.flatnonzero(sp[1:])[0]) + 1
    return d, -int(sp[d]), -int(sp[d + 1]) if d + 1 <= N_SYM else 0


# --- the search ----------------------------------------------------------------------------------------------

def _gf16_mul() -> np.ndarray:
    """GF(16) = GF(2)[x] / (x^4 + x + 1), elements as 4-bit polynomials."""
    t = np.zeros((16, 16), np.uint8)
    for a in range(16):
        for b in range(16):
            r, x = 0, a
            for i in range(4):
                if (b >> i) & 1:
                    r ^= x
                x = (x << 1) ^ (0x13 if x & 8 else 0)
            t[a, b] = r
    return t


GF16 = _gf16_mul()


def gf16_binary(g: np.ndarray) -> np.ndarray:
    """(5, N_SYM) GF(16) generator -> the (20, 96) binary one: rows x^i g_r, i = 0..3."""
    rows = np.stack([GF16[1 << i][g[r]] for r in range(len(g)) for i in range(4)])  # (20, 24) nibbles
    return ((rows[:, :, None] >> np.arange(B - 1, -1, -1)) & 1).astype(np.uint8).reshape(K, N_SYM * B)


def climb(args):
    seed, seconds, family, figure = args
    rng = np.random.default_rng(seed)
    pp = {c: pep(c, e) for c, e in UB_ESN0.items()}

    def value(G):  # larger is better
        sp = spectrum(G)
        if figure == "dmin":
            return dmin_score(sp)
        a = sp.astype(float)
        a[0] = 0
        return -float(sum(np.log(a @ p) for p in pp.values()))

    def draw():
        if family == "gf16":
            g = rng.integers(0, 16, (K // 4, N_SYM)).astype(np.uint8)
            return g, gf16_binary(g)
        G = rng.integers(0, 2, (K, N_SYM * B)).astype(np.uint8)
        return G, G

    t_end, best, n = time.time() + seconds, None, 0
    while time.time() < t_end:
        state, G = draw()
        s, stale = value(G), 0
        while stale < 400 and time.time() < t_end:
            i, j = rng.integers(state.shape[0]), rng.integers(state.shape[1])
            old = state[i, j]
            state[i, j] = (old + rng.integers(1, 16)) % 16 if family == "gf16" else old ^ 1
            G2 = gf16_binary(state) if family == "gf16" else state
            s2 = value(G2)
            n += 1
            if s2 >= s:
                stale = 0 if s2 > s else stale + 1
                s, G = s2, G2.copy()
            else:
                state[i, j] = old
                stale += 1
        if best is None or s > best[0]:
            best = (s, G.copy())
    return best + (n,)


def describe(name: str, G: np.ndarray) -> str:
    sp = spectrum(G)
    d = dmin_score(sp)
    rank = int(np.linalg.matrix_rank(G.astype(float)))  # a real-rank check is enough to flag a collapsed code
    return (f"{name}: d_min {d[0]} A {(-d[1], -d[2])}, log UB at 10% points {log_ub(sp):.4f}, "
            f"at 1% points {log_ub(sp, {'awgn': 4.1, 'ray': 5.7}):.4f}, real rank {rank}")


def cmd_search(a):
    print(describe("seed", seed_code()), flush=True)
    with Pool(a.workers) as p:
        res = p.map(climb, [(a.seed + s, a.seconds, a.family, a.figure) for s in range(a.workers)])
    for s, _, n in res:
        print(f"  worker best {s} ({n} evaluations)")
    s, G, _ = max(res, key=lambda r: r[0])
    print(describe(f"{a.family}/{a.figure}", G), flush=True)
    assert spectrum(G)[0] == 1, "the generator is rank deficient: two info words share a codeword"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, G)
    print("wrote", a.out)


# --- the Monte Carlo ----------------------------------------------------------------------------------------

_GRAY = np.array([i ^ (i >> 1) for i in range(M)])
_WALSH = np.array([[(-1) ** (x & w).bit_count() for w in range(M)] for x in range(M)], float) / M


class Code:
    def __init__(self, G: np.ndarray):
        self.G = G
        g = G.reshape(K, N_SYM, B)
        w = (np.arange(M)[:, None] >> np.arange(B - 1, -1, -1)) & 1
        par = np.einsum("rjb,wb->jwr", g, w) & 1  # (symbol, Walsh index, generator row)
        self.at = (par << np.arange(K - 1, -1, -1)).sum(axis=2).ravel()  # where each Walsh coefficient lands

    def tones(self, word: int) -> np.ndarray:
        bits = (word >> np.arange(K - 1, -1, -1)) & 1
        nib = (bits @ self.G % 2).reshape(N_SYM, B) @ (1 << np.arange(B - 1, -1, -1))
        return _GRAY[nib]

    def scores(self, metric: np.ndarray) -> np.ndarray:
        """Every word's sum of its tones' metrics, index = the 20-bit word: metric[arange, book].sum(1), as
        front.read_floor_header, by one Walsh-Hadamard transform. A symbol's metric as a function of its 4
        bits is a sum of 16 Walsh functions, and each is a character of the word's bits under the generator."""
        s = np.zeros(1 << K)
        np.add.at(s, self.at, (metric[:, _GRAY] @ _WALSH).ravel())
        s = (s.reshape(-1, M) @ (_WALSH * M)).ravel()  # the first 4 passes at once (numpy's short strides are slow)
        t = np.empty_like(s)
        h = M
        while h < len(s):
            a, b = s.reshape(-1, 2, h), t.reshape(-1, 2, h)
            np.add(a[:, 0], a[:, 1], out=b[:, 0])
            np.subtract(a[:, 0], a[:, 1], out=b[:, 1])
            s, t = t, s
            h *= 2
        return s


def control_code() -> np.ndarray:
    G = seed_code()
    G[:, -2 * B:] = 0
    return G


def _crc_ok(word: int) -> bool:
    w = ((word >> np.arange(K - 1, -1, -1)) & 1).astype(np.uint8)
    return bool((front.crc8(w[:front.HDR_K]) == w[front.HDR_K:]).all())


def _fading(chan: str, rng) -> np.ndarray:
    if chan == "awgn":
        return np.ones(N_SYM, complex)
    if chan == "ray":
        return (rng.standard_normal(N_SYM) + 1j * rng.standard_normal(N_SYM)) / np.sqrt(2)
    n = 256  # 10 s at the symbol rate: the header is its first 24 samples
    f = np.fft.fftfreq(n, 1 / SYM_RATE)
    shape = np.exp(-f ** 2 / (2 * (SLOW_SPREAD_HZ / 2) ** 2) / 2)  # amplitude: the PSD's square root
    h = np.fft.ifft((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * shape)
    return h[:N_SYM] / np.sqrt(np.sum(shape ** 2) * 2 / n ** 2)


_CODES = {}


def _init(codes):
    _CODES.update({name: Code(G) for name, G in codes.items()})


def mc_trial(k: int) -> np.ndarray:
    """(channel, Es/N0, code) uint8 for trial k: 0 read right, 1 failed, 2 failed and the wrong word's CRC passed."""
    names = list(_CODES)
    out = np.zeros((len(GRID), max(len(v) for v in GRID.values()), len(names)), np.uint8)
    for ci, (chan, points) in enumerate(GRID.items()):
        rng = np.random.default_rng([SEED0 + k, ci])
        info = rng.integers(0, 2, front.HDR_K).astype(np.uint8)
        bits = np.concatenate([info, front.crc8(info)])
        word = int(bits @ (1 << np.arange(K - 1, -1, -1)))
        h = _fading(chan, rng)
        own = (rng.standard_normal(N_SYM) + 1j * rng.standard_normal(N_SYM)) / np.sqrt(2)
        others = rng.exponential(1.0, (N_SYM, M - 1))  # |CN(0, 1)|^2 on the 15 tones not sent
        for pi, esn0 in enumerate(points):
            sent = np.abs(h * 10 ** (esn0 / 20) + own) ** 2
            for ni, name in enumerate(names):
                code = _CODES[name]
                tones = code.tones(word)
                E = np.empty((N_SYM, M))
                for j in range(N_SYM):  # the same draws for every code: only the sent tone's column moves
                    E[j] = np.insert(others[j], tones[j], sent[j])
                s = code.scores(cpm.tone_metric(front.FLOOR_GRID, E, "lock"))
                best = int(np.argmax(s))
                if best != word:
                    out[ci, pi, ni] = 2 if _crc_ok(best) else 1
    return out


def cmd_mc(a):
    codes = {"seed": seed_code(), "ctl22": control_code()}
    for item in a.codes:
        name, path = item.split("=", 1)
        codes[name] = np.load(path)
    for name, G in codes.items():
        print(describe(name, G), flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(codes,)) as p:
        res = []
        for i, r in enumerate(p.imap(mc_trial, range(a.first, a.first + a.trials), chunksize=8)):
            res.append(r)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1} trials, {time.time() - t0:.0f} s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, fail=np.stack(res), names=np.array(list(codes)), first=a.first,
                        **{f"grid_{c}": np.array(v) for c, v in GRID.items()})
    print("wrote", a.out)
    report(a.out)


def crossing(x, p, target):
    """The Es/N0 where the failure rate p (falling in x) passes target, log-linear between points; None outside."""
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
    ref = names.index("seed")
    for ci, chan in enumerate(GRID):
        x = d[f"grid_{chan}"]
        f = fail[:, ci, :len(x)] > 0  # (trial, point, code)
        print(f"\n{chan}: failure rate at Es/N0 {' / '.join(f'{v:g}' for v in x)} dB; [10% point, 1% point] dB")
        for ni, name in enumerate(names):
            p = f[:, :, ni].mean(axis=0)
            c = [crossing(x, p, t) for t in (0.1, 0.01)]
            und = (fail[:, ci, :len(x), ni] == 2).sum()
            print(f"  {name:6s} " + " / ".join(f"{v:.4f}" for v in p)
                  + "  [" + ", ".join("-" if v is None else f"{v:.2f}" for v in c) + f"]  undetected {und}")
        print("  paired difference from seed (code - seed), +-1 SE:")
        for ni, name in enumerate(names):
            if ni == ref:
                continue
            b = (f[:, :, ni] & ~f[:, :, ref]).sum(axis=0)
            c = (~f[:, :, ni] & f[:, :, ref]).sum(axis=0)
            se = np.sqrt(np.maximum(b + c - (b - c) ** 2 / n, 0)) / n
            print(f"  {name:6s} " + " / ".join(f"{(bi - ci_) / n:+.4f}+-{s:.4f}" for bi, ci_, s in zip(b, c, se)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--family", choices=("bin", "gf16"), default="bin")
    s.add_argument("--figure", choices=("ub", "dmin"), default="ub")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--seconds", type=float, default=600.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    m = sub.add_parser("mc")
    m.add_argument("--codes", nargs="*", default=[])
    m.add_argument("--trials", type=int, default=10000)
    m.add_argument("--first", type=int, default=0)
    m.add_argument("--workers", type=int, default=4)
    m.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("path")
    a = ap.parse_args()
    if a.cmd == "search":
        cmd_search(a)
    elif a.cmd == "mc":
        cmd_mc(a)
    else:
        report(a.path)


if __name__ == "__main__":
    main()
