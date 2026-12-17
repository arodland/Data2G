"""The 200 Hz head (#508) in the receiver as built: front.scan(narrow=True),
front.narrow_head and receiver.Receiver, and the gates it is read with.

detect  front200_gate.trial's head on its channels, seeds and header words
        (sent NARROW_OFFSET_HZ up), fed in 20 ms to a Receiver listening to
        everything. A failure is a Receiver whose narrow_head is not that
        header within half a symbol of its start.
sense   the same audio through reads(): the Receiver's scan, HOP starts at a
        time, with the gates opened. Each true read's share, lam, score where
        found, score refined and margin are written, so any gates can be
        applied after.
false   the same on 10 s chunks of front200_gate's and front_false's sources
        (data at 20 dB) and of recordings/ (rec, spread over every file). A
        read over the gates is a false accept: its word's CRC is right by
        construction. --i0 picks fresh audio.
report  per set of --gates, the 10% points on --sense's reads and the worst
        sources' false accepts/s on --out's.

reads() must scan in the Receiver's steps: a scan keeps the best share score
per front length within the span it is given, so one over a whole chunk sends
the second stage a quarter of the candidates a stream does.

    python tools/with_native.py scripts/front200_rx.py detect --out runs/front200_rx_detect.csv
    python -m scripts.front200_rx sense --seed0 377000 --trials 1000 --out runs/front200_rx_sense.csv
    python -m scripts.front200_rx false --i0 2000000 --scale 4 --sources own ws625 --out runs/front200_rx_false.csv
    python -m scripts.front200_rx report --out runs/front200_rx_false.csv --sense runs/front200_rx_sense.csv \\
        --gates 0.068,4,16,36,12 0.068,4,16,40,0

Found (2026-12-16; 10% points, dB, mean power in 2500 Hz, AWGN / MPG / MPP /
MPD). Receiver, native: -16.3 / -8.1 / -12.9 / -14.0 (400 trials, seeds
375000..375399), -16.3 / -8.0 / -12.8 / -14.2 (1000, 376000..376999). Read
over 2^20 words and the CRC checked after, as it was before #513's read, at
its own best gates: -16.3 / -8.0 / -12.4 / -13.7 and -16.3 / -8.0 / -12.1 /
-14.0.

Gates (score, margin), chosen on seeds 376000.. and --i0 1000000 (279360 s of
each in-band source), then confirmed on seeds 377000..377999 and --i0 2000000
(ws625 1105920 s, own 1117440 s, noise 279360 s; recordings 815094 s are the
same both times), the worst source and its count:
  (36, 12)  -16.34 / -7.96 / -12.52 / -14.16   ws625 4.5e-6/s (5)   taken
  (34, 12)  -16.39 / -8.11 / -12.58 / -14.24   ws625 7.2e-6/s (8)
  (32, 12)  -16.43 / -8.18 / -12.62 / -14.30   ws625 9.9e-6/s (11)
  (36, 10)  -16.42 / -8.04 / -12.71 / -14.27   ws625 8.1e-6/s (9)
  (40, 0)   -16.27 / -7.85 / -12.83 / -14.16   rec 8.6e-6/s (7)
Top scores: noise 32.3 in 155 h, ws625 41.5, own 40.9, recordings 47.3. A
false read of 34 or more leads the next word by a median 4 to 5, a true one
of 34 to 50 by 17 (its 10th percentile 8). The front's gates (0.068, 4) pass
0.14 candidates/s on noise, 0.82 on n10 data, and 0.009 and 0.042 are refined.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import data2g
from data2g import cpm, front, modem, receiver
from data2g.config import FS
from scripts import front200_gate as GT
from scripts import front_false as FF
from scripts import front_floor as F

FEED = FS // 50
CHUNK_S = 10
ARM = "p7x24+z7"
HOP = receiver.Receiver.HOP  # starts a Receiver scans at a time
SHARE_MIN, LAM_MIN, COARSE_MIN = 0.065, 4.0, 16.0  # the gates while reads are recorded
SECONDS = {"noise": 360000, "own": 360000, "ws625": 360000}  # (the binding sources); else --seconds


def head_audio(chan, snr, seed):
    """front200_gate.trial's head, NARROW_OFFSET_HZ up as it is sent -> (audio, header, its first sample, CFO)"""
    pat, lo, m, nh = GT.ARMS[ARM]
    G = GT.G
    rng = np.random.default_rng(seed)  # (trial's draws, in its order)
    lead = int(rng.uniform(0.3, 1.0) * FS)
    info = int(rng.integers(0, 1 << front.HDR_K))
    h = front.FloorHeader.from_bits(((info >> np.arange(front.HDR_K - 1, -1, -1)) & 1).astype(np.uint8))
    sym = np.concatenate([front.narrow_head_symbols(h), rng.integers(lo, lo + m, int(F.BODY_S * G.rate))])
    y, cfo = F._channel(cpm.tones(G, sym, offset_hz=front.NARROW_OFFSET_HZ), lead, chan, snr, seed, rng)
    return y, h, lead, cfo


def detect(args) -> int:
    """head_audio through a Receiver -> 1 if it reads the head."""
    y, h, lead, _ = head_audio(*args)
    G = GT.G
    rx = receiver.Receiver(modem.Accept.of(), cpm_grids=tuple(cpm.GRIDS))
    for i in range(0, len(y), FEED):
        rx.feed(y[i:i + FEED])
        r = rx.narrow_head
        if r is not None and r["header"] == h and abs(r["head"] - lead) <= G.T // 2:
            return 1
    return 0


def reads(x: np.ndarray) -> list[tuple]:
    """Every candidate of x as Receiver._find_narrow takes them, scanning HOP starts at a time, with the front's gates
    opened to SHARE_MIN and LAM_MIN: (share, lam, score where found, score refined (-1: under COARSE_MIN), its
    margin, header's value, start). As front.narrow_head reads them, but that it stops at its gates."""
    g, n = GT.G, front.narrow_head_samples()
    was = front.THRESHOLD["narrow"], front.NARROW_LAMBDA_THR
    front.THRESHOLD["narrow"], front.NARROW_LAMBDA_THR = SHARE_MIN, LAM_MIN
    out = []
    try:
        for lo in range(0, max(0, len(x) - n), HOP):
            a = max(0, lo - g.T)  # (a Receiver's buffer, cut to what this hop's scan reads)
            for h in front.scan(x[a:lo + HOP + front.NARROW_TAIL], lo - a, lo - a + HOP, narrow=True):
                s = a + h.start
                if s + n > len(x):
                    continue
                w, coarse, margin = front.read_narrow_head(x, s, h.cfo)
                fine = -1.0
                if coarse >= COARSE_MIN:
                    s, f = front.refine(g, front.narrow_head_symbols(w), x, s, h.cfo)
                    w, fine, margin = front.read_narrow_head(x, s, f)
                out.append((h.score, h.lam * 16 / len(front.NARROW), coarse, fine, margin, front._value(w), s))
    finally:
        front.THRESHOLD["narrow"], front.NARROW_LAMBDA_THR = was
    return out


def false(args) -> tuple[str, float, list]:
    """(source, chunk index) -> (source, seconds, [COLS])"""
    src, i = args
    if "@" in src:
        path, off = src.split("@")
        x = np.fromfile(path, dtype=np.float16, count=CHUNK_S * FS, offset=2 * int(off)).astype(np.float64)
        src = "rec"
        if len(x) < CHUNK_S * FS // 2 or not np.any(x):
            return src, 0.0, []
    elif src in ("noise", "own", "ws625", "heads:c16") or src[5:] in cpm.GRIDS or src in FF.PRESETS:
        x = GT.source(src, i, ARM)
    else:
        x = ofdm(src[5:], i)
    return src, max(0.0, (len(x) - front.narrow_head_samples()) / FS), [r[:5] for r in reads(x)]


def sense(args) -> list:
    """detect's audio -> [COLS] of the reads that are the sent header in its place."""
    y, h, lead, _ = head_audio(*args)
    return [r[:5] for r in reads(y) if r[5] == front._value(h) and abs(r[6] - lead) <= GT.G.T // 2]


def ofdm(band: str, i: int) -> np.ndarray:
    """front_false.chunk's back-to-back OFDM bursts, seeded without Python's salted hash."""
    from data2g import codes, hfchannel
    from data2g.config import SUBMODES

    rng = np.random.default_rng([508, i, sum(map(ord, band))])
    spec, n, parts, tot = SUBMODES[FF.DATA_MODES[band]], CHUNK_S * FS, [], 0
    while tot < n:
        parts.append(modem.modulate([rng.bytes(codes.payload_bytes(spec))], spec))
        tot += len(parts[-1])
    return hfchannel.awgn(np.concatenate(parts)[:n], 20.0, seed=i)


def cmd_detect(a, pool):
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["channel", "snr_db", "seed", "ok"])
        for chan in F.CHANNELS:
            pts = {}
            for snr in range(-4, -25, -1):
                res = pool.map(detect, [(chan, snr, a.seed0 + k) for k in range(a.trials)], chunksize=4)
                w.writerows([chan, snr, a.seed0 + k, r] for k, r in enumerate(res))
                f.flush()
                pts[snr] = 1 - sum(res) / len(res)
                if pts[snr] >= F.STOP:
                    break
            print(f"{chan}: 10% {F.crossing(pts, 0.10):.1f} dB; fail " + " ".join(f"{s}:{p:.3f}" for s, p in pts.items()),
                  flush=True)


COLS = ["share", "lam", "coarse", "fine", "margin"]


def cmd_false(a, pool):
    srcs = a.sources or (list(SECONDS) + FF.PRESETS + [f"data:{g}" for g in FF.DATA_GRIDS]
                         + [f"data:{b}" for b in FF.DATA_MODES] + ["heads:c16", "rec"])
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "seconds"] + COLS)
        for src in srcs:
            jobs = ([(c, 0) for c in FF.rec_chunks(a.rec_hours)] if src == "rec"
                    else [(src, a.i0 + i) for i in range(int(SECONDS.get(src, a.seconds) * a.scale) // CHUNK_S)])
            res = pool.map(false, jobs, chunksize=4)
            secs = round(sum(r[1] for r in res))
            rows = [r for q in res for r in q[2]]
            w.writerow([src, secs] + [""] * len(COLS))  # (the source's length, reads or none)
            w.writerows([src, secs, *(round(v, 4) for v in r)] for r in rows)
            f.flush()
            top = np.sort([r[3] for r in rows] or [-1.0])[-5:].round(1)
            print(f"{src:12s}{secs:9d} s  {len(rows) / secs:.3f} candidates/s, top scores {top}", flush=True)


def cmd_sense(a, pool):
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["channel", "snr_db", "seed"] + COLS)
        for chan in F.CHANNELS:
            for snr in range(-4, -25, -1):
                res = pool.map(sense, [(chan, snr, a.seed0 + k) for k in range(a.trials)], chunksize=4)
                for k, r in enumerate(res):
                    w.writerows([chan, snr, a.seed0 + k, *(round(v, 4) for v in q)] for q in r or [(-1.0,) * len(COLS)])
                f.flush()
                if sum(not r for r in res) >= F.STOP * len(res):
                    break
            print(f"{chan} done", flush=True)


def table(path):
    """A false run's CSV -> (source, (reads, 4) of COLS, {source: seconds})"""
    src, v, secs = [], [], {}
    for r in csv.reader(open(path)):
        if r[0] == "source":
            continue
        secs[r[0]] = int(r[1])
        if r[2]:
            src.append(r[0])
            v.append([float(q) for q in r[2:]])
    return np.array(src), np.array(v), secs


def passing(v, share, lam, coarse, gate, margin):
    return (v[:, 0] > share) & (v[:, 1] > lam) & (v[:, 2] >= coarse) & (v[:, 3] >= gate) & (v[:, 4] >= margin)


def cmd_report(a, _):
    """Per (share, lam, coarse, gate, margin) of --gates: the 10% points on --sense's heads, the candidates/s past the
    front's gates and refined, and the worst sources' false accepts/s (--out's reads)."""
    rows = list(csv.DictReader(open(a.sense)))
    key = np.array([(r["channel"], r["snr_db"], r["seed"]) for r in rows])
    v = np.array([[float(r[k]) for k in COLS] for r in rows])
    src, fv, secs = table(a.out)
    for gates in a.gates:
        g = tuple(float(q) for q in gates.split(","))
        ok = passing(v, *g)
        pts = []
        for c in F.CHANNELS:
            fail = {}
            for s in {k[1] for k in key[key[:, 0] == c]}:
                m = (key[:, 0] == c) & (key[:, 1] == s)
                fail[int(s)] = 1 - len(set(key[m & ok, 2])) / len(set(key[m, 2]))
            pts.append(f"{F.crossing(fail, 0.10):.2f}")
        fa = {s: int((passing(fv, *g) & (src == s)).sum()) for s in secs}
        worst = sorted(secs, key=lambda s: -fa[s] / secs[s])[:3]
        cand = (fv[:, 0] > g[0]) & (fv[:, 1] > g[1])
        per = {s: ((cand & (src == s)).sum() / n, (cand & (src == s) & (fv[:, 2] >= g[2])).sum() / n) for s, n in secs.items()}
        most = max(per, key=lambda s: per[s][0])
        print(f"{gates}: " + " / ".join(pts) + "; false " + ", ".join(f"{s} {fa[s] / secs[s]:.1e} ({fa[s]})" for s in worst)
              + f"; read, refined/s: noise {per['noise'][0]:.3f}, {per['noise'][1]:.4f}, {most} {per[most][0]:.3f}, {per[most][1]:.4f}",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("detect", "false", "sense", "report"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=375000)
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--seconds", type=int, default=3000, help="per source but SECONDS'")
    ap.add_argument("--scale", type=float, default=1.0, help="of every source's length but rec")
    ap.add_argument("--rec-hours", type=float, default=40.0)
    ap.add_argument("--i0", type=int, default=200000)
    ap.add_argument("--gates", nargs="+", help="report: share,lam,coarse,gate,margin ...")
    ap.add_argument("--sense", help="report: a sense run's reads")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("data2g:", data2g.__file__, "Receiver:", receiver.Receiver.__module__, flush=True)
    if a.cmd == "report":
        return cmd_report(a, None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    front._narrow_words()  # before the fork: shared pages
    with Pool(a.jobs) as pool:
        dict(detect=cmd_detect, false=cmd_false, sense=cmd_sense)[a.cmd](a, pool)


if __name__ == "__main__":
    main()
