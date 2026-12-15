"""A 200 Hz head on the floor grid (WS-200 study): can a front and header
that fit a 200 Hz band-plan segment be found as well as the floor head, at
the cost of one more template on the floor grid's spectrogram?

The 200 Hz head: P (scripts/front200_search.py: 16 symbols on c16r25's
tones 4..11, 25 Hz apart, 40 ms; no other placement of P on itself, FLOOR or
FLOOR_MID, or of those on P, matches over 3 of 16 symbols within +-150 Hz),
then a header of HDR8 symbols on the same 8 tones (3 bits a symbol). It is
scored as the floor head is: the floor grid's coarse rows (shares over all
16 + 2 * 6 bins, cpm.coarse_rows), so the scan's per-grid FFTs serve it.

Arms, on the same trials (trial k: the same seed, lead-in, CFO and fading in
every arm and at every SNR):
  c16+h24     the floor head as shipped: FLOOR, then 24 symbols of 16 tones
              (front_floor's c16 gate arm)
  p16+h32     P, then 32 symbols of the 8 tones (96 coded bits, as the floor
              header's)
  <arm>/bound the front over its gate threshold, placed and refined, then a
              random codebook of 2^20 words read by ML (front_floor.header_fail)
  <arm>/code  the same, then the floor header's own generator
              (front.floor_code: 20 bits on 96) read by exhaustive symbol-wise
              ML and CRC-8, Gray onto 16 tones (c16) or 8 (p16: 3 bits a symbol)
  <front>/thr the front alone over its gate threshold, placed
Gate thresholds: front_floor.gate_threshold at CRC-8 (false accepts 1e-5/s,
reads at most 2/s), from GATE_NOISE_S of white noise.

SNR: average power in 2500 Hz, CFO uniform +-50 Hz, 10 ppm, as front_floor.

    python -m scripts.front200_study --out runs/front200.csv

The false-hit and CPU parts: --kinds false, --kinds cpu. FRONT200_P=runs picks
the first 8-tone pattern (tones repeated in a row), the default the second.

Found (2026-12-15, master 57b05f5, 400 trials a point, seeds 375000..375399;
10% points, dB, average power in 2500 Hz, awgn / mpg / mpp / mpd):
- Gate thresholds (CRC-8, 0.00255 reads/s on 20000 s of noise): c16 0.0924,
  p16 0.0921, p6 0.0918, i.e. front.THRESHOLD["floor"] serves all three.
- c16+h24 (the floor head as shipped), code -15.6 / -8.4 / -12.1 / -12.8;
  bound the same within 0.1.
- p16+h32 (8 tones, the floor header's generator 3 bits a symbol), code
  -15.6 / -7.0 / -11.4 / -12.9 (no-runs pattern; the first pattern -15.6 /
  -6.9 / -11.4 / -13.0); the real code equals the bound, as on 16 tones.
- But 8 tones hold 99% of their power in 205 Hz (6 tones: 156 Hz; c16r25's
  16: 402 Hz), too wide for a 200 Hz segment with any frequency error. So
  p6: tones 5..10, scripts/front200_search.py --no-runs --tones 6 (still at
  most 3 of 16 at any other placement):
    p6+h40 (40 6-ary symbols, 2.24 s head) bound -15.6 / -7.3 / -11.5 / -13.1
    p6s+h32 (32 symbols, 1.92 s)           bound -15.7 / -6.9 / -10.8 / -12.9
- The second stage at LAMBDA_THR 10 lets in-band FSK through (reads/s at
  20 dB; white noise 0.000-0.002 for every template at L10):
    source       p16 L10 / L12 / L14 / L16      p6 L10 / L12 / L14 / L16
    own tones    0.096 / 0.019 / 0.003 / 0.001  0.473 / 0.143 / 0.034 / 0.006
    6.25 Hz grid 0.111 / 0.007 / 0.000 / 0.000  0.561 / 0.048 / 0.002 / 0.000
    c8r50 data   0.018 / 0.001 / 0      / 0      0.027 / 0.006 / 0     / 0
    c16 heads    0.006 / 0.001 / 0      / 0      0.012 / 0.002 / 0     / 0
  (the first p16 pattern, tones repeated in a row: 0.159 on both FSK
  sources at L10). FLOOR and FLOOR_MID stay at 0.000-0.003 on every source,
  p16 and p6 heads included: the new template costs the shipped ones
  nothing.
- What a higher second stage costs (code for p16, bound for p6):
    p16 L10 -15.5 / -6.9 / -10.9 / -12.6, L14 -15.0 / -6.5 / -10.1 / -11.8
    p6  L10 -15.6 / -7.3 / -11.2 / -12.7, L14 -15.1 / -6.5 / -10.1 / -11.7
- CPU (Python front.scan on noise, 4 s windows every 2 s): 0.0042 s per audio
  s shipped, 0.0044-0.0045 with one more floor-grid template of 16 symbols
  (p16; p6's is the same shape): +2-7%, no FFT of its own.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import csv
import time
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

import data2g
from data2g import cpm, front, hfchannel, interference
from data2g.config import FS
from scripts import front_floor as F

import os  # noqa: E402

# scripts/front200_search.py, seeds 200000..200003: RUNS (tones repeated in a row) first, then --no-runs (NO_RUNS)
P_RUNS = (10, 7, 9, 9, 6, 6, 4, 11, 4, 11, 5, 5, 7, 8, 10, 8)
P_NO_RUNS = (8, 11, 4, 8, 5, 11, 6, 10, 4, 6, 7, 5, 7, 9, 10, 9)
P200 = {"runs": P_RUNS, "noruns": P_NO_RUNS}[os.environ.get("FRONT200_P", "noruns")]  # read in every worker
# 6 tones (5..10; front200_search --no-runs --tones 6): 156 Hz holds 99% of the power (8 tones: 205 Hz)
P6 = (7, 6, 9, 8, 5, 7, 5, 8, 9, 7, 8, 10, 6, 5, 10, 6)
LAMS = (10.0, 12.0, 14.0, 16.0)  # second-stage thresholds counted (front.LAMBDA_THR 10 for the shipped fronts)
LO8 = 4
G16 = F.front_grid(16, 25.0)  # the floor grid's tones (f0 1300 Hz, as c16r25)
FRONTS = {"c16": np.asarray(front.FLOOR), "p16": np.asarray(P200), "p6": np.asarray(P6), "p6s": np.asarray(P6)}
HDR = {"c16": (24, 16), "p16": (32, 8), "p6": (40, 6), "p6s": (32, 6)}  # header symbols, tones used
LO = {"c16": 0, "p16": LO8, "p6": 5, "p6s": 5}  # the lowest tone used
POW2 = {16, 8}  # tones a binary code maps onto (the code arm); 6 tones: the bound only
K = front.HDR_K + front.HDR_CRC  # 20


def _gray(m):
    return np.array([i ^ (i >> 1) for i in range(m)], np.uint8)


@lru_cache(maxsize=2)
def book(m: int) -> np.ndarray:
    """(2^20, 96 / log2 m) tones: the floor header's generator, log2(m) bits a symbol, Gray (front._book's rule)."""
    b = int(np.log2(m))
    G = front.floor_code()
    words = ((np.arange(1 << K)[:, None] >> np.arange(K - 1, -1, -1)) & 1).astype(np.uint8)
    cw = np.zeros((1 << K, G.shape[1]), np.uint8)
    for i in range(K):
        cw ^= words[:, i:i + 1] * G[i]
    cw = cw.reshape(1 << K, -1, b)
    idx = np.zeros(cw.shape[:2], np.uint8)
    for j in range(b):
        idx = (idx << 1) | cw[:, :, j]
    return _gray(m)[idx]


def word_of(bits12: np.ndarray) -> int:
    w = np.concatenate([bits12, front.crc8(bits12)])
    return int(w @ (1 << np.arange(K - 1, -1, -1)))


def code_read(metric: np.ndarray, m: int) -> int | None:
    """(symbols, m) tone metrics -> the ML word if its CRC passes, else None."""
    bk = book(m)
    s = metric[np.arange(bk.shape[1]), bk].sum(axis=1)
    i = int(np.argmax(s))
    w = ((i >> np.arange(K - 1, -1, -1)) & 1).astype(np.uint8)
    return i if (front.crc8(w[:front.HDR_K]) == w[front.HDR_K:]).all() else None


def trial(args):
    name, thr, chan, snr, seed = args
    rng = np.random.default_rng(seed)
    lead = int(rng.uniform(0.3, 1.0) * FS)
    pat = FRONTS[name]
    nh, m = HDR[name]
    lo = LO[name]
    bits = rng.integers(0, 2, front.HDR_K).astype(np.uint8)
    w = word_of(bits)
    hdr = book(m)[w].astype(int) + lo if m in POW2 else rng.integers(lo, lo + m, nh)
    body = rng.integers(lo, lo + m, int(F.BODY_S * G16.rate))
    sym = np.concatenate([pat, hdr, body])
    y, cfo = F._channel(cpm.tones(G16, sym), lead, chan, snr, seed, rng)
    g, n = G16, len(pat)
    a0 = lead - g.T
    score, s0, f = F.front_detect(g, pat, y[a0:lead + (n + 1) * g.T])  # the true placement's score
    s0 += a0
    arms = [f"{name}+h{nh}/bound", f"{name}+h{nh}/code", f"{name}/thr"] + [f"{name}+h{nh}/code/L{t:g}" for t in LAMS]
    if m not in POW2:
        arms = [arms[0], arms[2]] + [f"{name}+h{nh}/bound/L{t:g}" for t in LAMS]
    if not (abs(s0 - lead) <= g.T // 2 and abs(f - cfo) <= g.rate / 2) or score < thr:
        return dict.fromkeys(arms, 0.0)
    s0, f = F.refine(g, pat, y, s0, f)
    E = cpm._energies(g, y, s0 + n * g.T, nh, f)
    p_bound = F.header_fail(E[:, lo:lo + m], hdr - lo, [K])[0]
    lam = front.lam(g, pat, y, s0, f)  # the second stage, at the refined placement
    if m not in POW2:  # the bound stands in for the code, gated as the code would be
        return {f"{name}+h{nh}/bound": 1.0 - p_bound, f"{name}/thr": 1.0,
                **{f"{name}+h{nh}/bound/L{t:g}": (1.0 - p_bound) * (lam > t) for t in LAMS}}
    metric = cpm.tone_metric(g, E, "lock")[:, lo:lo + m]
    ok = code_read(metric, m) == w
    return {arms[0]: 1.0 - p_bound, arms[1]: float(ok), arms[2]: 1.0,
            **{f"{name}+h{nh}/code/L{t:g}": float(ok and lam > t) for t in LAMS}}


def thresholds(pool, noise_s: int, names=None) -> dict:
    out = {}
    done = {}  # the same pattern's threshold once (p6, p6s)
    for name in names or FRONTS:
        pat = FRONTS[name]
        if tuple(pat) in done:
            out[name] = done[tuple(pat)]
            continue
        sc = np.concatenate([np.asarray(v) for v in pool.map(
            F.hop_scores, [((16, 25.0, len(pat)), tuple(pat), s) for s in range(noise_s // 10)], chunksize=10)])
        allowed = int(min(F.FALSE_PER_S * 2 ** front.HDR_CRC, F.READS_PER_S) * noise_s)
        s = np.sort(sc)[::-1]
        out[name] = done[tuple(pat)] = float(s[allowed])
        print(f"{name}: gate threshold {out[name]:.4f} ({allowed / noise_s:.4g} reads/s on {noise_s} s of noise; "
              f"front.THRESHOLD floor {front.THRESHOLD['floor']})", flush=True)
    return out


# --- false hits: reads per second of each template on things that are not its burst -----------------------------

TEMPLATES = {"floor": (front.FLOOR, front.THRESHOLD["floor"]), "mid": (front.FLOOR_MID, front.THRESHOLD["mid"])}


def reads(x: np.ndarray, tmpl: dict) -> dict:
    """template -> (hops over its share threshold, of them also over the second stage), front_false's rule."""
    out = {}
    extra = int(np.ceil(front.REACH_HZ / G16.rate))
    for name, (pat, thr) in tmpl.items():
        pat = np.asarray(pat)
        best = {}
        for off, q, S in F._coarse(G16, pat, x):
            for j in np.flatnonzero(S.max(axis=0) > thr):
                dk = int(np.argmax(S[:, j]))
                s0 = off + j * G16.T
                lam = front.lam(G16, pat, x, s0, (dk - extra + q / 4) * G16.rate)
                best[s0] = max(best.get(s0, -np.inf), lam)
        out[name] = (len(best), *(sum(v > t for v in best.values()) for t in LAMS))
    return out


def false_chunk(args):
    src, i, tmpl = args
    rng = np.random.default_rng([200, i, sum(map(ord, src))])
    n = 10 * FS
    if src == "noise":
        x = rng.normal(size=n)
    elif src in interference.PRESETS:
        x = rng.normal(size=n) + interference.Interference(interference.PRESETS[src], i, 100.0).render(0.0, n, 1.0)
    elif src.startswith("data:"):
        g = cpm.GRIDS[src[5:]]
        x = hfchannel.awgn(cpm.tones(g, rng.integers(0, g.m, n // g.T)), 20.0, seed=i)
    elif src == "ws200":  # the 8 tones' own random data (a WS-200 body stand-in on the same grid), 20 dB
        x = hfchannel.awgn(cpm.tones(G16, rng.integers(LO8, LO8 + 8, n // G16.T)), 20.0, seed=i)
    elif src == "ws150":  # random data on the 6 tones (5..10), 20 dB
        x = hfchannel.awgn(cpm.tones(G16, rng.integers(5, 11, n // G16.T)), 20.0, seed=i)
    elif src == "ws625":  # 16 tones 6.25 Hz apart, 160 ms (the WS-200 data grid), 20 dB
        g = cpm.Grid("w16r6", 16, 6.25)
        x = hfchannel.awgn(cpm.tones(g, rng.integers(0, 16, n // g.T)), 20.0, seed=i)
    elif src in ("heads:c16", "heads:p16", "heads:p6"):  # back-to-back heads with random headers, 20 dB: the other's reads
        name = src[6:]
        parts, tot = [], 0
        while tot < n:
            pat = FRONTS[name]
            nh, m = HDR[name]
            lo = LO[name]
            hdr = (book(m)[word_of(rng.integers(0, 2, front.HDR_K).astype(np.uint8))].astype(int) + lo
                   if m in POW2 else rng.integers(lo, lo + m, nh))
            sym = np.concatenate([pat, hdr, rng.integers(lo, lo + m, 50)])
            parts.append(cpm.tones(G16, sym))
            tot += len(parts[-1])
        x = hfchannel.awgn(np.concatenate(parts)[:n], 20.0, seed=i)
    else:
        raise ValueError(src)
    return reads(x, tmpl)


FALSE_SRCS = ["noise", "mid", "data:c16r25", "data:c8r50", "data:c8w50", "data:c32r62", "ws200", "ws625", "heads:c16",
              "heads:p16", "ws150", "heads:p6"]


def cpu_part(n_s: int = 60):
    """front.scan on noise, s per audio s, with and without P as a third floor-grid template (Python proxy)."""
    x = np.random.default_rng(1).normal(size=n_s * FS)
    base = front.templates

    def with_p():
        return base() + [("floor", 0, front.FLOOR_GRID, np.asarray(P200))]

    out = {}
    for label, fn in (("shipped", base), ("+p16", with_p), ("shipped again", base)):
        front.templates = fn
        t = time.process_time()
        for k in range(0, len(x) - 4 * FS, 2 * FS):  # 2 s hops, as a stream would scan
            front.scan(x[k:k + 4 * FS], 0, 2 * FS)
        out[label] = (time.process_time() - t) / n_s
    front.templates = base
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=375000)
    ap.add_argument("--channels", nargs="+", default=F.CHANNELS)
    ap.add_argument("--noise-s", type=int, default=20000)
    ap.add_argument("--false-s", type=int, default=1000, help="seconds per false-hit source")
    ap.add_argument("--kinds", nargs="+", default=["detect"])
    ap.add_argument("--thr", nargs="+", type=float, default=None,
                    help="gate thresholds in FRONTS' order (c16 p16 [p6 p6s]): skip the noise run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fronts", nargs="+", default=list(FRONTS))
    ap.add_argument("--sources", nargs="+", default=FALSE_SRCS)
    a = ap.parse_args()
    print("data2g:", data2g.__file__, flush=True)
    with Pool(a.jobs) as pool:
        if "cpu" in a.kinds:
            for k, v in cpu_part().items():
                print(f"cpu {k:14s} {v:.4f} s per audio s (front.scan, Python, noise)", flush=True)
        if "false" in a.kinds:
            srcs = a.sources
            thr = dict(zip(FRONTS, a.thr or ()))
            thr.update(thresholds(pool, a.noise_s, [n for n in ("p16", "p6") if n not in thr]))
            tmpl = dict(TEMPLATES, p16=(P200, thr["p16"]), p6=(P6, thr["p6"]))
            print(f"\nfalse hits, P {P200}: reads/s over the share threshold | and over each second-stage "
                  f"threshold {LAMS} ({a.false_s} s a source)")
            for src in srcs:
                res = pool.map(false_chunk, [(src, i, tmpl) for i in range(a.false_s // 10)], chunksize=4)
                tot = {k: np.sum([r[k] for r in res], axis=0) for k in tmpl}
                print(f"  {src:12s} " + "  ".join(
                    f"{k} {v[0] / a.false_s:6.2f} |" + " ".join(f"{u / a.false_s:.4f}" for u in v[1:])
                    for k, v in tot.items()), flush=True)
        if "detect" in a.kinds:
            thr = dict(zip(FRONTS, a.thr or ()))
            missing = [n for n in a.fronts if n not in thr]
            if missing:
                thr.update(thresholds(pool, a.noise_s, missing))
            print(f"P {P200}, P6 {P6}", flush=True)
            rates = {}
            f = open(a.out, "w", newline="") if a.out else None
            w = csv.writer(f) if f else None
            if w:
                w.writerow(["arm", "channel", "snr_db", "trials", "fails"])
            for name in a.fronts:
                for chan in a.channels:
                    for snr in range(-4, -25, -1):
                        res = pool.map(trial, [(name, thr[name], chan, snr, a.seed0 + k) for k in range(a.trials)],
                                       chunksize=8)
                        worst = 1.0
                        for arm in res[0]:
                            fails = sum(1.0 - r[arm] for r in res)
                            rates.setdefault((arm, chan), {})[snr] = fails / len(res)
                            worst = min(worst, fails / len(res))
                            if w:
                                w.writerow([arm, chan, snr, len(res), round(fails, 3)])
                        if f:
                            f.flush()
                        if worst >= F.STOP:
                            break
                    print(f"done {name} {chan}", flush=True)
            print(f"\n10% / 1% failure points, dB (average power in 2500 Hz), seeds {a.seed0}..{a.seed0 + a.trials - 1}")
            print(f"{'arm':16s}" + "".join(f"{c:>14s}" for c in a.channels))
            for arm in dict.fromkeys(k[0] for k in rates):
                row = f"{arm:16s}"
                for c in a.channels:
                    p10, p1 = F.crossing(rates[arm, c], 0.10), F.crossing(rates[arm, c], 0.01)
                    row += f"{'-' if p10 is None else f'{p10:.1f}':>8s}/{'-' if p1 is None else f'{p1:.1f}':>5s}"
                print(row)


if __name__ == "__main__":
    main()
