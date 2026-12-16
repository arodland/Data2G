"""How a 200 Hz head (#508) should accept a read: fewest false accepts on
in-band FSK data for the least sensitivity.

Every read is recorded with its statistics, and the acceptance rules are
applied afterwards to the same records:
  lf      the front's second stage (front.lam: its tone LLRs at the coarse
          placement, as front.scan scores it)
  lh      the decoded header's tone LLRs (cpm.tone_llr at the ML word's tones)
  margin  the ML word's metric over the runner-up's (read_floor_header's)
  crc     the ML word passes CRC-8
Rules (each also needs the CRC):
  lf>t        the second stage alone, t scaled by the front's length / 16
              (front.scan's LAMBDA_THR * n / 16)
  tot>T       lf over 10 (scaled), then lf + lh over T: the front and header's
              evidence together, as priming's PRIME_THR does
  mar>M       lf over 10 (scaled), then the header's ML margin over M

The header is a random codebook (2^20 words of HDR symbols, uniform over the
head's tones, seeded per arm), read by exhaustive ML on cpm.tone_metric: a
stand-in for a real code (on 16 and 8 tones the floor header's real code
matched the random-codebook bound). Word index = 12 info bits + CRC-8.

Arms (heads of 2.24 s, 56 symbols, on the floor grid's tones, 25 Hz, 40 ms):
  p6x16+h40   #508's: 16 symbols on tones 5..10, a 40-symbol header
  p6x24+h32   24 symbols on tones 5..10, a 32-symbol header
  p7x16+h40   16 symbols on tones 4..10 (7 tones), a 40-symbol header
  p7x24+h32   24 symbols on tones 4..10, a 32-symbol header

    python -m scripts.front200_gate --out runs/front200_gate
    python -m scripts.front200_gate --kinds false --arms p6x24+h32 p7x16+h40 p7x24+h32 \
        --sources own ws625 --seconds 4000 --i0 100000 \
        --thr 0.0918 0.0792 0.0920 0.0790 --out runs/front200_hold
    python -m scripts.front200_gate --kinds report --out runs/front200_gate --held runs/front200_hold

Results (2026-12-16; seeds 375000..375399, 400 trials per point; 10%
failure points in dB, mean power in 2500 Hz, AWGN / MPG / MPP / MPD; a
failure is a miss, a wrong header or a rejected read). Share thresholds
from 20000 s of noise: 0.0918, 0.0792, 0.0920, 0.0790. The target is
1e-5 false accepts/s (front.FALSE_PER_S) on every source: noise, mid,
data:c8r50, data:c16r25, heads:c16 (1000 s each), and own (data on the
head's own tones) and ws625 (WS-200's data grid) at 20 dB (3000 s each).
The binding sources are always own and ws625. Each arm's first setting
that meets the target:

  arm         no 2nd stage              best rule           with it                 cost
  p6x16+h40   -15.6/-7.9/-11.9/-13.0    lf>10 & tot>50      -15.0/-6.6/-10.9/-11.9  0.6/1.3/1.0/1.1
  p6x24+h32   -16.4/-7.8/-12.6/-14.0    lf>12 & tot>28      -15.5/-7.2/-11.1/-12.4  0.9/0.6/1.5/1.6
  p7x16+h40   -15.7/-8.0/-12.1/-13.3    lf>10 & tot>46      -15.3/-7.0/-11.2/-12.3  0.4/1.0/0.9/1.0
  p7x24+h32   -16.6/-8.3/-12.8/-14.1    lf>10 & tot>34      -16.1/-7.6/-11.9/-13.2  0.5/0.7/0.9/0.9

For comparison, the front gate alone (lf>t) needs t 18 / 13 / 16.5 / 12.5:
  p6x16 -14.0/-5.7/-8.9/-9.9, p7x24 -15.5/-7.2/-11.3/-12.6. The ML margin
  (mar) is worst everywhere, and on p6x16 no setting reaches the target.
  The total (front + header tone LLRs) beats a stricter front gate because
  it is read where the head carries the most evidence, the header, and
  costs nothing: lh is the ML word's own metric.
Held-out (fresh audio, --i0 100000, own and ws625 4000 s each): every
chosen setting stayed at or under ~1.2e-5/s (p7x24 lf>10 & tot>34: own
7.8e-6, ws625 4.9e-6), and no CRC pass came through. At the target these
are a handful of passing reads, so the rates are within a factor ~2.
At lf>10 alone, own reaches 1.8e-3 (p6x16), 6.7e-4 (p7x16), 1.6e-4 (p6x24)
and 5.9e-5 (p7x24): a 7th tone (1/7 random coincidence) and a longer front
both cut in-band FSK false reads, and together by 30x.

Conclusion: 7 tones, a 24-symbol front and a 32-symbol header (the same
2.24 s as #508's 6x16+h40), accepted on lf > 10*24/16 then lf + lh > 34.
It is 1.1/1.0/1.0/1.3 dB better than 6x16 under its own best rule, and
0.5-0.9 dB short of its unfiltered read. The header here is a random
codebook: a real 7-ary 32-symbol code still needs building and checking
against it, as the floor header's was.

The real code (2026-12-16): arm p7x24+z7, the same head with front200_code's
z7:0 header (tone_j = sum_i bit_i * z7_matrix(0)[i, j] mod 7), same seeds.
  no 2nd stage    -16.5/-8.4/-12.9/-14.2  (random codebook -16.6/-8.3/-12.8/-14.1)
  lf>10 & tot>34  -16.1/-7.8/-12.0/-13.2  (random codebook -16.1/-7.6/-11.9/-13.2)
False accepts at tot>34: own 5.2e-6, ws625 5.2e-6, every other source 0;
held-out (4000 s each) own 5.9e-6, ws625 5.9e-6; no CRC pass. The first
passing setting on its own reads was tot>32 (one grid step, within noise),
so #508's rule stands: lf > 10 * 24 / 16, then lf + lh > 34.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import csv
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import data2g
from data2g import cpm, front, hfchannel, interference
from data2g.config import FS
from scripts import front_floor as F

G = F.front_grid(16, 25.0)  # the floor grid's tones (f0 1300 Hz, as c16r25)
K = front.HDR_K + front.HDR_CRC  # 20
# scripts/front200_search.py --no-runs: (pattern, lowest tone, tones, header symbols)
ARMS = {
    "p6x16+h40": ((7, 6, 9, 8, 5, 7, 5, 8, 9, 7, 8, 10, 6, 5, 10, 6), 5, 6, 40),
    "p6x24+h32": ((9, 6, 8, 9, 8, 7, 10, 7, 10, 6, 8, 7, 5, 10, 5, 6, 7, 5, 10, 9, 5, 8, 6, 9), 5, 6, 32),
    "p7x16+h40": ((5, 8, 5, 4, 10, 6, 8, 7, 10, 5, 9, 4, 6, 7, 4, 9), 4, 7, 40),
    # front200_search --no-runs --tones 7 --symbols 24 --seconds 240: self 4/24, FLOOR and FLOOR_MID on it 3/16
    "p7x24+h32": ((8, 7, 10, 8, 6, 4, 5, 10, 4, 10, 9, 5, 7, 5, 6, 8, 4, 5, 4, 9, 6, 7, 9, 6), 4, 7, 32),
}
ARMS["p7x24+z7"] = ARMS["p7x24+h32"]  # the same head, header by z7_matrix(Z7_SEED) (front200_code.py)
Z7_SEED = {"p7x24+z7": 0}


def z7_matrix(seed: int, m: int = 7, nh: int = 32) -> np.ndarray:
    """The binary-input, mod-m header map (front200_code.py): tone_j = sum_i bit_i * A[i, j] mod m."""
    return np.random.default_rng([508, m, nh, seed]).integers(0, m, (K, nh)).astype(np.int64)
LF_MIN = 6.0  # reads recorded in full (header read) from this second-stage score, scaled by length / 16
CHUNK = 1 << 16


@lru_cache(maxsize=1)
def crc_ok() -> np.ndarray:
    """(2^20,) bool: word index i (12 info bits, then CRC-8) passes its CRC."""
    i = np.arange(1 << K)
    info = i >> front.HDR_CRC
    bits = ((info[:, None] >> np.arange(front.HDR_K - 1, -1, -1)) & 1).astype(np.uint8)
    reg = np.full(len(i), front.CRC8_INIT, np.int64)
    for b in bits.T:
        fb = ((reg >> 7) & 1) ^ b
        reg = ((reg << 1) & 0xFF) ^ np.where(fb == 1, front.CRC8_POLY, 0)
    return reg == (i & 0xFF)


@lru_cache(maxsize=1)
def book(arm: str) -> np.ndarray:
    """(2^20, nh) uint16 flat indices (tone + m * symbol) of the arm's codebook: random, or z7's."""
    _, _, m, nh = ARMS[arm]
    if arm in Z7_SEED:
        bits = ((np.arange(1 << K)[:, None] >> np.arange(K - 1, -1, -1)) & 1).astype(np.int16)
        b = ((bits @ z7_matrix(Z7_SEED[arm], m, nh).astype(np.int16)) % m).astype(np.uint16)
        return b + (m * np.arange(nh, dtype=np.uint16))[None]
    rng = np.random.default_rng([508, m, nh])
    b = rng.integers(0, m, (1 << K, nh), dtype=np.uint16)
    return b + (m * np.arange(nh, dtype=np.uint16))[None]


def ml_read(arm: str, metric: np.ndarray) -> tuple[int, float]:
    """(nh, m) tone metrics -> (ML word index, its score over the runner-up's)."""
    bk = book(arm)
    flat = metric.astype(np.float32).ravel()
    v1, v2, i1 = -np.inf, -np.inf, -1
    for c in range(0, 1 << K, CHUNK):
        s = flat[bk[c:c + CHUNK]].sum(axis=1)
        j = int(np.argmax(s))
        a = float(s[j])
        s[j] = -np.inf
        b = float(s.max())
        if a > v1:
            v1, v2, i1 = a, max(v1, b), c + j
        else:
            v2 = max(v2, a)
    return i1, v1 - v2


def header_stats(arm: str, x: np.ndarray, s0: int, f: float) -> tuple[int, float, float]:
    """At a refined placement: (ML word index, lh, margin)."""
    pat, lo, m, nh = ARMS[arm]
    n = len(pat)
    E = cpm._energies(G, x, s0 + n * G.T, nh, f)
    metric = cpm.tone_metric(G, E, "lock")[:, lo:lo + m]
    idx, margin = ml_read(arm, metric)
    tones = ((book(arm)[idx] - m * np.arange(nh)).astype(int)) + lo
    lh = float(cpm.tone_llr(G, E)[np.arange(nh), tones].sum())
    return idx, lh, margin


def trial(args):
    """One true head -> its record: found (placed, over the share threshold), lf, lh, margin, ok."""
    arm, thr, chan, snr, seed = args
    pat, lo, m, nh = ARMS[arm]
    pat = np.asarray(pat)
    n = len(pat)
    rng = np.random.default_rng(seed)
    lead = int(rng.uniform(0.3, 1.0) * FS)
    info = int(rng.integers(0, 1 << front.HDR_K))
    w = int(np.flatnonzero(crc_ok()[info << front.HDR_CRC:(info + 1) << front.HDR_CRC])[0]) + (info << front.HDR_CRC)
    hdr = (book(arm)[w] - m * np.arange(nh)).astype(int) + lo
    sym = np.concatenate([pat, hdr, rng.integers(lo, lo + m, int(F.BODY_S * G.rate))])
    y, cfo = F._channel(cpm.tones(G, sym), lead, chan, snr, seed, rng)
    a0 = lead - G.T
    score, s0, f = F.front_detect(G, pat, y[a0:lead + (n + 1) * G.T])
    s0 += a0
    if not (abs(s0 - lead) <= G.T // 2 and abs(f - cfo) <= G.rate / 2) or score < thr:
        return dict(found=0, lf=0.0, lh=0.0, margin=0.0, ok=0)
    lf = front.lam(G, pat, y, s0, f)
    s1, f1 = F.refine(G, pat, y, s0, f)
    idx, lh, margin = header_stats(arm, y, s1, f1)
    return dict(found=1, lf=lf, lh=lh, margin=margin, ok=int(idx == w))


# --- false reads ---------------------------------------------------------------------------------------------------

def source(src: str, i: int, arm: str) -> np.ndarray:
    pat, lo, m, nh = ARMS[arm]
    rng = np.random.default_rng([508, i, sum(map(ord, src))])
    n = 10 * FS
    if src == "noise":
        return rng.normal(size=n)
    if src in interference.PRESETS:
        return rng.normal(size=n) + interference.Interference(interference.PRESETS[src], i, 100.0).render(0.0, n, 1.0)
    if src == "own":  # random data on the head's own tones, 20 dB
        return hfchannel.awgn(cpm.tones(G, rng.integers(lo, lo + m, n // G.T)), 20.0, seed=i)
    if src == "ws625":  # 16 tones 6.25 Hz apart, 160 ms: WS-200's data grid, 20 dB
        g = cpm.Grid("w16r6", 16, 6.25)
        return hfchannel.awgn(cpm.tones(g, rng.integers(0, 16, n // g.T)), 20.0, seed=i)
    if src.startswith("data:"):
        g = cpm.GRIDS[src[5:]]
        return hfchannel.awgn(cpm.tones(g, rng.integers(0, g.m, n // g.T)), 20.0, seed=i)
    if src == "heads:c16":  # floor heads with random headers and data, 20 dB
        parts, tot = [], 0
        while tot < n:
            sym = np.concatenate([front.FLOOR, rng.integers(0, 16, 24 + 60)])
            parts.append(cpm.tones(G, sym))
            tot += len(parts[-1])
        return hfchannel.awgn(np.concatenate(parts)[:n], 20.0, seed=i)
    raise ValueError(src)


def false_chunk(args):
    """(arm, threshold, source, index) -> a record per read (per T / 4 hop over the share threshold, its best CFO's
    second stage; front_false's rule), header read when lf is over LF_MIN."""
    arm, thr, src, i = args
    pat, lo, m, nh = ARMS[arm]
    pat = np.asarray(pat)
    n = len(pat)
    x = source(src, i, arm)
    extra = int(np.ceil(front.REACH_HZ / G.rate))
    best = {}
    for off, q, S in F._coarse(G, pat, x):
        for j in np.flatnonzero(S.max(axis=0) > thr):
            dk = int(np.argmax(S[:, j]))
            s0 = off + j * G.T
            f = (dk - extra + q / 4) * G.rate
            lf = front.lam(G, pat, x, s0, f)
            if lf > best.get(s0, (-np.inf,))[0]:
                best[s0] = (lf, f)
    out = []
    for s0, (lf, f) in best.items():
        rec = dict(lf=lf, lh=np.nan, margin=np.nan, crc=0)
        if lf > LF_MIN * n / 16 and s0 + (n + nh) * G.T <= len(x):
            s1, f1 = F.refine(G, pat, x, s0, f)
            idx, lh, margin = header_stats(arm, x, s1, f1)
            rec.update(lh=lh, margin=margin, crc=int(crc_ok()[idx]))
        out.append(rec)
    return out


def thresholds(pool, noise_s: int, arms) -> dict:
    out = {}
    for arm in arms:
        pat = ARMS[arm][0]
        sc = np.concatenate([np.asarray(v) for v in pool.map(
            F.hop_scores, [((16, 25.0, len(pat)), tuple(pat), s) for s in range(noise_s // 10)], chunksize=10)])
        allowed = int(min(F.FALSE_PER_S * 2 ** front.HDR_CRC, F.READS_PER_S) * noise_s)
        out[arm] = float(np.sort(sc)[::-1][allowed])
        print(f"{arm}: share threshold {out[arm]:.4f}", flush=True)
    return out


FA_TARGET = F.FALSE_PER_S  # false accepts per second, per source (about one a day)
RULES = {"lf": np.arange(10.0, 20.01, 0.5), "tot": np.arange(10.0, 80.01, 2.0), "mar": np.arange(0.0, 40.01, 1.0)}


GATES = np.arange(10.0, 16.01, 1.0)  # front lambda gates (per 16 symbols) tried under "tot"


def passes(rule: str, t: float, n: int, lf, lh, margin, gate_at: float = 10.0):
    """The rule's verdict per read (CRC aside), front length n; gate_at is the front gate under tot and mar."""
    lf, lh, margin = (np.asarray(v, float) for v in (lf, lh, margin))
    gate = lf > gate_at * n / 16
    if rule == "lf":
        return lf > t * n / 16
    if rule == "tot":
        return gate & (np.nan_to_num(lf + lh, nan=-np.inf) > t)
    return gate & (np.nan_to_num(margin, nan=-np.inf) > t)


def report(prefix: str, arms, channels, held: str | None = None):
    import csv as _csv

    for arm in arms:
        n = len(ARMS[arm][0])
        fr = list(_csv.DictReader(open(f"{prefix}_{arm}_false.csv")))
        dr = list(_csv.DictReader(open(f"{prefix}_{arm}_detect.csv")))
        print(f"\n== {arm}: false accepts per second, estimated as reads passing / s x 2^-8 (CRC-8); "
              f"observed CRC passes in brackets")
        def columns(rows):
            return ({k: np.array([float(r[k]) for r in rows]) for k in ("lf", "lh", "margin", "crc")},
                    np.array([r["source"] for r in rows]), {r["source"]: int(r["seconds"]) for r in rows})

        col, src, secs = columns(fr)
        hold = columns(list(_csv.DictReader(open(f"{held}_{arm}_false.csv")))) if held else None
        det = {k: np.array([float(r[k]) for r in dr]) for k in ("snr_db", "found", "lf", "lh", "margin", "ok")}
        ch = np.array([r["channel"] for r in dr])

        def fa(rule, t, g=10.0, data=None):
            c, so, se = data or (col, src, secs)
            v = passes(rule, t, n, c["lf"], c["lh"], c["margin"], g)
            return {s: (v[so == s].sum() / se[s] / 256, int((v & (c["crc"] > 0))[so == s].sum())) for s in se}

        def held_note(rule, t, g=10.0):
            if not hold:
                return ""
            return "   held-out " + ", ".join(f"{k} {v[0]:.2g} [{v[1]}]" for k, v in fa(rule, t, g, hold).items())

        def sens(rule, t, g=10.0):
            v = det["found"].astype(bool) & (det["ok"] > 0) & passes(rule, t, n, det["lf"], det["lh"], det["margin"], g)
            out = []
            for c in channels:
                m = ch == c
                pts = {int(sn): 1.0 - v[m & (det["snr_db"] == sn)].mean() for sn in np.unique(det["snr_db"][m])}
                out.append(F.crossing(pts, 0.10))
            return out

        base = sens("lf", -1e9)  # found and read right, no second stage at all
        print(f"  no second stage: " + " / ".join("-" if b is None else f"{b:.1f}" for b in base))
        for rule, grid in RULES.items():
            chosen = None
            for t in grid:
                f = fa(rule, t)
                if max(v[0] for v in f.values()) <= FA_TARGET:
                    chosen = (t, f)
                    break
            if chosen is None:
                print(f"  {rule}: no setting reaches {FA_TARGET:g}/s on every source")
                continue
            t, f = chosen
            sv = sens(rule, t)
            worst = max(f, key=lambda k: f[k][0])
            print(f"  {rule}>{t:g}: " + " / ".join("-" if b is None else f"{b:.1f}" for b in sv)
                  + f"   worst source {worst} {f[worst][0]:.2g}/s [{f[worst][1]}]" + held_note(rule, t))
        print("  tot under a stricter front gate (gate: first total meeting the target):")
        for g in GATES:
            t = next((t for t in RULES["tot"] if max(v[0] for v in fa("tot", t, g).values()) <= FA_TARGET), None)
            if t is None:
                continue
            f = fa("tot", t, g)
            worst = max(f, key=lambda k: f[k][0])
            print(f"    lf>{g:g} & tot>{t:g}: " + " / ".join("-" if b is None else f"{b:.1f}" for b in sens("tot", t, g))
                  + f"   worst source {worst} {f[worst][0]:.2g}/s [{f[worst][1]}]" + held_note("tot", t, g))
        for rule, t in (("lf", 10.0), ("lf", 14.0)):
            f = fa(rule, t)
            print(f"  {rule}>{t:g} for reference: " + " / ".join("-" if b is None else f"{b:.1f}" for b in sens(rule, t))
                  + "   " + ", ".join(f"{k} {v[0]:.2g}" for k, v in f.items()))


SOURCES = {"noise": 1000, "own": 3000, "ws625": 3000, "data:c8r50": 1000, "data:c16r25": 1000, "mid": 1000,
           "heads:c16": 1000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=375000)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--channels", nargs="+", default=F.CHANNELS)
    ap.add_argument("--noise-s", type=int, default=20000)
    ap.add_argument("--thr", nargs="+", type=float, default=None, help="share thresholds in ARMS' order")
    ap.add_argument("--kinds", nargs="+", default=["false", "detect"], help="false, detect, report")
    ap.add_argument("--sources", nargs="+", default=list(SOURCES), help="false-read sources")
    ap.add_argument("--seconds", type=int, default=None, help="seconds per source (default: SOURCES')")
    ap.add_argument("--i0", type=int, default=0, help="first 10 s chunk index of the false sources (held-out audio)")
    ap.add_argument("--held", default=None, help="report: prefix of held-out false reads (--i0) to check settings on")
    ap.add_argument("--out", required=True, help="prefix: <out>_<arm>_false.csv, <out>_<arm>_detect.csv")
    a = ap.parse_args()
    print("data2g:", data2g.__file__, flush=True)
    if a.kinds == ["report"]:
        report(a.out, a.arms, a.channels, a.held)
        return
    with Pool(a.jobs) as pool:
        thr = dict(zip(ARMS, a.thr)) if a.thr else thresholds(pool, a.noise_s, a.arms)
        for arm in a.arms:
            if "false" in a.kinds:
                with open(f"{a.out}_{arm}_false.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["source", "seconds", "lf", "lh", "margin", "crc"])
                    for src in a.sources:
                        secs = a.seconds or SOURCES[src]
                        res = pool.map(false_chunk, [(arm, thr[arm], src, a.i0 + i) for i in range(secs // 10)],
                                       chunksize=2)
                        for r in (r for rs in res for r in rs):
                            w.writerow([src, secs, round(r["lf"], 3), r["lh"], r["margin"], r["crc"]])
                        f.flush()
                        print(f"false {arm} {src} done", flush=True)
            if "detect" in a.kinds:
                with open(f"{a.out}_{arm}_detect.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["channel", "snr_db", "seed", "found", "lf", "lh", "margin", "ok"])
                    for chan in a.channels:
                        for snr in range(-4, -25, -1):
                            res = pool.map(trial, [(arm, thr[arm], chan, snr, a.seed0 + k) for k in range(a.trials)],
                                           chunksize=4)
                            for k, r in enumerate(res):
                                w.writerow([chan, snr, a.seed0 + k, r["found"], round(r["lf"], 3), round(r["lh"], 3),
                                            round(r["margin"], 3), r["ok"]])
                            f.flush()
                            if sum(r["ok"] for r in res) <= (1 - F.STOP) * len(res):
                                break
                        print(f"detect {arm} {chan} done", flush=True)


if __name__ == "__main__":
    main()
