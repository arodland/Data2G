"""Universal front (#375): how often each front pattern clears its threshold
on things that are not its burst. Each such hop is a header read; its header
(CRC-6 and score floor on OFDM bands, CRC-8 on the floor's) decides whether
it becomes a false lock.

Patterns: front_ofdm.FAMILY (8 x 50 Hz, threshold FAM_THR, the per-pattern
2e-3 reads/s on white noise) and c16r25's front (front_cpm.NEW_THR, 0.0026
reads/s). Sources:
  noise        white noise
  <preset>     white noise plus interference.PRESETS[preset] (INR as the preset)
  data:<grid>  a CPM grid's data alone, random tones at 20 dB in 2500 Hz
  data:<band>  back-to-back OFDM bursts of one mode at 20 dB (preamble included)
  rec          recordings/*/audio_in.f16 (what stations heard on air), chunks
               spread over every file; it holds real c16r25 bursts, whose
               front is c16's own pattern, so c16 reads there are partly true
Reads are counted per T / 4 hop (front_floor.hop_scores' rule: pessimistic,
a burst's neighbouring hops count too).

Second stage (2026-11-29): FSK data on the front's own tones clears the share
score 130-370 times a second per pattern at 20 dB (a hard-decided row is a
share of 1 or 0, so 3 coincidences of 16 pass 0.178). Each candidate is also
scored by the tone LLR of its pattern (cpm.tone_llr summed over the rows, at
the coarse placement): data rows whose strong tone is another cost up to
-ln(LLR_EPS) each. A read is counted per LAMBDA threshold too
(<name>/L<t>); /L0 is the share score alone.

    python -m scripts.front_false --out runs/front_false.csv

Found (2026-11-29, 2000 s a synthetic source, 139725 s of recordings from
the main checkout's recordings/; reads/s, the most of FAMILY's 8 | c16, at
L0 (share score alone) / L8 / L10 / L12):
  noise        0.0025 / 0.0025 / 0.002 / 0.0005 | 0.003 / 0.001 / 0.001 / 0
  mid (FSK QRM) 42 / 0.008 / 0.002 / 0.0015 | 26 / 0.012 / 0.002 / 0.0005
  other presets <= 0.004 at L0 and L8
  data:c8r50   117 / 0.020 / 0.002 / 0 | 67 / 0.023 / 0.002 / 0
  data:c8w50   146 / 0.008 / 0.0005 / 0 | 82 / 0.012 / 0.0015 / 0
  data:c16r25  144 / 0.003 / 0 / 0 | 83 / 0.009 / 0 / 0
  data:c32r62  6.2 / 0.078 / 0.0095 / 0.001 | 6.7 / 0.032 / 0.0015 / 0
  data:n10     0.58 / 0.019 / 0.0015 / 0 | 0.28 / 0.004 / 0 / 0
  data:w, w48  0
  rec          1.8 / 0.0028 / 0.0008 / 0.0002 | 2.0 / 0.0082 / 0.0055 / 0.0044
                (c16's include real c16r25 fronts)
LAMBDA 10 (front_floor.LAMBDA_THR) holds every source within 4x of white
noise's rate.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import data2g
from data2g import codes, cpm, hfchannel, interference, modem
from data2g.config import FS, SUBMODES
from scripts import front_cpm, front_floor as F, front_ofdm

CHUNK_S = 10
LAMBDAS = (0, 8, 10, 12)  # second-stage thresholds counted (0: none)
PRESETS = [p for p in interference.PRESETS if p != "clean"]
DATA_GRIDS = ["c8r50", "c8w50", "c16r25", "c32r62"]
DATA_MODES = {"w": "qpsk-r1/2", "n10": "n10-qpsk-r1/2", "w48": "w48-16qam-r1/2"}
REC = Path(__file__).resolve().parents[1] / "recordings"  # --rec-dir: a worktree has none of its own


def patterns():
    """name -> (grid, pattern, threshold)"""
    out = {f"fam{i}": (F.front_grid(*F.U_GRID), np.asarray(p), front_ofdm.FAM_THR)
           for i, p in enumerate(front_ofdm.FAMILY)}
    m, rate, pat = F.GATE_FRONTS["c16"]
    out["c16"] = (F.front_grid(m, rate), np.asarray(pat), front_cpm.NEW_THR)
    return out


def reads(x: np.ndarray) -> dict:
    """pattern -> hops over its threshold in x"""
    out = {}
    for name, (g, pat, thr) in patterns().items():
        extra = int(np.ceil(F.REACH_HZ / g.rate))
        best = {}  # hop -> its best second-stage score over CFO
        for off, q, S in F._coarse(g, pat, x):
            for j in np.flatnonzero(S.max(axis=0) > thr):
                dk = int(np.argmax(S[:, j]))
                s0 = off + j * g.T
                E = cpm._energies(g, x, s0, len(pat), (dk - extra + q / 4) * g.rate)
                lam = float(cpm.tone_llr(g, E)[np.arange(len(pat)), pat].sum())
                best[s0] = max(best.get(s0, -np.inf), lam)
        for t in LAMBDAS:
            out[f"{name}/L{t}"] = sum(v > t for v in best.values()) if t else len(best)
    return out


def chunk(args):
    """(source, index) -> (seconds, reads)"""
    src, i = args
    rng = np.random.default_rng([375, i, hash(src) & 0xFFFF])
    n = CHUNK_S * FS
    if src == "noise":
        x = rng.normal(size=n)
    elif src in interference.PRESETS:
        x = rng.normal(size=n) + interference.Interference(interference.PRESETS[src], i, 10.0 * CHUNK_S).render(
            0.0, n, 1.0)
    elif src.startswith("data:") and src[5:] in cpm.GRIDS:
        g = cpm.GRIDS[src[5:]]
        x = hfchannel.awgn(cpm.tones(g, rng.integers(0, g.m, n // g.T)), 20.0, seed=i)
    elif src.startswith("data:"):
        spec = SUBMODES[DATA_MODES[src[5:]]]
        parts, tot = [], 0
        while tot < n:
            b = modem.modulate([rng.bytes(codes.payload_bytes(spec))], spec)
            parts.append(b)
            tot += len(b)
        x = hfchannel.awgn(np.concatenate(parts)[:n], 20.0, seed=i)
    else:  # rec: (file, offset in samples) packed in src
        path, off = src.split("@")
        x = np.fromfile(path, dtype=np.float16, count=n, offset=2 * int(off)).astype(np.float64)
        if len(x) < n // 2 or not np.any(x):
            return 0.0, {}
    return len(x) / FS, reads(x)


def rec_chunks(hours: float, rec: Path = REC) -> list:
    files = sorted(rec.glob("*/audio_in.f16"))
    if not files:
        raise SystemExit(f"no recordings under {rec}")
    sizes = [f.stat().st_size // 2 for f in files]
    total = sum(sizes) / FS
    take = min(1.0, hours * 3600 / total)
    out = []
    for f, n in zip(files, sizes):
        k = max(1, int(n / FS / CHUNK_S * take))
        for off in np.linspace(0, max(0, n - CHUNK_S * FS), k).astype(int):
            out.append(f"{f}@{off}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=2000.0, help="per synthetic source")
    ap.add_argument("--rec-hours", type=float, default=40.0)
    ap.add_argument("--rec-dir", type=Path, default=REC)
    ap.add_argument("--sources", nargs="+", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("data2g:", data2g.__file__, flush=True)
    names = [f"{n}/L{t}" for n in patterns() for t in LAMBDAS]
    srcs = a.sources or (["noise"] + PRESETS + [f"data:{g}" for g in DATA_GRIDS] + [f"data:{b}" for b in DATA_MODES]
                         + ["rec"])
    with Pool(a.jobs) as pool, open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "seconds"] + names)
        print("header reads/s; per pattern the second-stage thresholds " + " ".join(f"L{t}" for t in LAMBDAS)
              + " (L0: share score alone); fam* the most of the 8", flush=True)
        for src in srcs:
            jobs = ([(c, 0) for c in rec_chunks(a.rec_hours, a.rec_dir)] if src == "rec"
                    else [(src, i) for i in range(int(a.seconds // CHUNK_S))])
            res = pool.map(chunk, jobs, chunksize=4)
            secs = sum(s for s, _ in res)
            tot = {n: sum(r.get(n, 0) for _, r in res) for n in names}
            w.writerow([src, round(secs)] + [tot[n] for n in names])
            fh.flush()
            fam = [max(tot[f"fam{i}/L{t}"] for i in range(len(front_ofdm.FAMILY))) / secs for t in LAMBDAS]
            c16 = [tot[f"c16/L{t}"] / secs for t in LAMBDAS]
            print(f"{src:14s}{secs:9.0f}s  fam* " + " ".join(f"{v:9.4g}" for v in fam) + "   c16 "
                  + " ".join(f"{v:9.4g}" for v in c16), flush=True)


if __name__ == "__main__":
    main()
