r"""The 200 Hz head (#508) in the receiver as built: front.scan(narrow=True),
front.narrow_head and receiver.Receiver, against scripts/front200_gate.py's
study of the same head (arm p7x24+z7), and whether its two thresholds have
room (front.NARROW_LAMBDA_THR on the front, NARROW_THR on front + header).

detect  front200_gate.trial's head on its channels, seeds and header words
        (sent NARROW_OFFSET_HZ up), fed in 20 ms to a Receiver listening to
        everything. A failure is a Receiver whose narrow_head is not that
        header within half a symbol of its start.
sense   the same audio through reads(): the Receiver's scan, HOP starts at a
        time, the front gate opened to GATE_MIN and no total threshold. Each
        true read's lam and lh are written, so any pair can be applied after.
false   the same on 10 s chunks of front200_gate's and front_false's sources
        (data at 20 dB) and of recordings/ (rec, spread over every file).
        False accepts/s are estimated as reads/s x 2^-8 (CRC-8). --i0 picks
        fresh audio.
report  per front gate, the lowest total meeting F.FALSE_PER_S on --out's
        reads, its rate on --held's, and the 10% and 1% points on --sense's.

reads() must scan in the Receiver's steps: a scan keeps the best share score
per front length within the span it is given, so one over a whole chunk sends
the second stage a quarter of the candidates a stream does.

    python tools/with_native.py scripts/front200_rx.py detect --out runs/front200_rx_detect.csv
    python -m scripts.front200_rx sense --out runs/front200_rx_sense.csv
    python -m scripts.front200_rx false --out runs/front200_rx_sel.csv
    python -m scripts.front200_rx false --i0 300000 --out runs/front200_rx_held.csv \
        --sources noise own ws625 mid data:c8r50 data:c16r25 data:c32r62 heads:c16
    python -m scripts.front200_rx report --out runs/front200_rx_sel.csv --held runs/front200_rx_held.csv \
        --sense runs/front200_rx_sense.csv

Found (2026-12-16; 10% points, dB, mean power in 2500 Hz, AWGN / MPG / MPP /
MPD):
  Receiver (native), 400 trials, seeds 375000..375399  -16.0 / -7.6 / -12.1 / -13.1
  front200_gate's study, the same seeds                -16.1 / -7.8 / -12.0 / -13.2
  reads() against the Receiver at (10, 34), seed by seed: 1 of 26000 differ
Thresholds, (front gate, total): 10% points on fresh seeds 376000..376999
(1000 trials), the paired gain over (10, 34) with its bootstrap SE, and the
worst source's false accepts/s over three sets of audio (--i0 200000,
300000, 400000; recordings in the first), the target 1e-5:
  (10, 34)  -15.97 / -7.55 / -11.64 / -13.38                                  2.0e-7
  (10, 20)  0.04+-0.02 / 0.23+-0.08 / 0.04+-0.03 / 0.03+-0.01                 2.0e-6
  (9, 34)   0.14+-0.05 / 0.16+-0.07 / 0.30+-0.06 / 0.24+-0.04                 1.4e-6
  (8, 34)   0.21+-0.05 / 0.22+-0.09 / 0.42+-0.06 / 0.46+-0.06                 3.3e-6
  (8, 28)   0.30+-0.05 / 0.49+-0.10 / 0.47+-0.06 / 0.59+-0.05                 4.9e-6
  (7, 34)   0.25+-0.05 / 0.30+-0.09 / 0.66+-0.08 / 0.64+-0.06                 7.1e-6
  (7, 30)   0.34+-0.05 / 0.53+-0.11 / 0.71+-0.07 / 0.72+-0.05                 1.0e-5
The worst source is ws625 from gate 9 down. At gate 8 it costs 0.003 header
reads/s, noise 0.0006. Taken: (8, 28), NARROW_LAMBDA_THR and NARROW_THR. With
it the Receiver's 10% points are -16.3 / -8.0 / -12.4 / -13.7 on the first
seeds and -16.3 / -8.0 / -12.1 / -14.0 on the fresh ones.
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
from scripts.front200_code import Z7, z7_matrix

FEED = FS // 50
CHUNK_S = 10
ARM = "p7x24+z7"
HOP = receiver.Receiver.HOP  # starts a Receiver scans at a time
GATE_MIN = 5.0  # front.NARROW_LAMBDA_THR while reads are recorded
SECONDS = {"noise": 20000, "own": 20000, "ws625": 20000}  # (the binding sources); else --seconds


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


_Z7 = None


def reads(x: np.ndarray) -> list[tuple]:
    """Every read of x as Receiver._find_narrow takes them, scanning HOP starts at a time, with the second stage
    opened to GATE_MIN and no score threshold: (start, cfo, lam, lh, ML word index)."""
    global _Z7
    if _Z7 is None:
        _Z7 = Z7(z7_matrix(0))
    g, nf, nh = GT.G, len(front.NARROW), front.NARROW_HDR_SYMS
    was, front.NARROW_LAMBDA_THR = front.NARROW_LAMBDA_THR, GATE_MIN
    out = []
    try:
        last = len(x) - (nf + nh) * g.T
        for lo in range(0, max(0, last), HOP):
            a = max(0, lo - g.T)  # (a Receiver's buffer, cut to what this hop's scan reads)
            y = x[a:lo + HOP + front.NARROW_TAIL]
            for h in front.scan(y, lo - a, lo - a + HOP, narrow=True):
                s = a + h.start
                if not 0 <= s <= last:
                    continue
                E = cpm._energies(g, x, s + nf * g.T, nh, h.cfo)
                m = cpm.tone_metric(g, E, "lock")[:, front.NARROW_LO:front.NARROW_LO + front.NARROW_M]
                idx = int(np.argmax(_Z7.scores(m)))
                lh = float(cpm.tone_llr(g, E)[np.arange(nh), front._narrow_book()[idx]].sum())
                out.append((s, h.cfo, h.lam, lh, idx))
    finally:
        front.NARROW_LAMBDA_THR = was
    return out


def false(args) -> tuple[str, float, list]:
    """(source, chunk index) -> (source, seconds, [(lam, lh, CRC passed)])"""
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
    return src, len(x) / FS, [(lam, lh, int(GT.crc_ok()[w])) for _, _, lam, lh, w in reads(x)]


def sense(args) -> list:
    """detect's audio -> [(lam, lh)] of the reads that are the sent header in its place."""
    y, h, lead, _ = head_audio(*args)
    w = front._word(h)
    return [(lam, lh) for s, _, lam, lh, idx in reads(y) if idx == w and abs(s - lead) <= GT.G.T // 2]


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


def cmd_false(a, pool):
    srcs = a.sources or (list(SECONDS) + FF.PRESETS + [f"data:{g}" for g in FF.DATA_GRIDS]
                         + [f"data:{b}" for b in FF.DATA_MODES] + ["heads:c16", "rec"])
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "seconds", "lam", "lh", "crc"])
        for src in srcs:
            jobs = ([(c, 0) for c in FF.rec_chunks(a.rec_hours)] if src == "rec"
                    else [(src, a.i0 + i) for i in range(SECONDS.get(src, a.seconds) // CHUNK_S)])
            res = pool.map(false, jobs, chunksize=2)
            secs = round(sum(r[1] for r in res))
            w.writerow([src, secs, "", "", ""])  # (the source's length, reads or none)
            w.writerows([src, secs, round(lam, 3), round(lh, 3), c] for r in res for lam, lh, c in r[2])
            f.flush()
            print(f"{src:12s}{secs:9d} s  {sum(len(r[2]) for r in res):6d} reads over lam {GATE_MIN * 1.5:g}", flush=True)


def cmd_sense(a, pool):
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["channel", "snr_db", "seed", "lam", "lh"])
        for chan in F.CHANNELS:
            for snr in range(-4, -25, -1):
                res = pool.map(sense, [(chan, snr, a.seed0 + k) for k in range(a.trials)], chunksize=4)
                for k, r in enumerate(res):
                    w.writerows([chan, snr, a.seed0 + k, round(p, 3), round(q, 3)] for p, q in r or [(-1e9, 0.0)])
                f.flush()
                if sum(not r for r in res) >= F.STOP * len(res):
                    break
            print(f"{chan} done", flush=True)


def cmd_report(a, _):
    """Per front gate: the lowest total meeting F.FALSE_PER_S on every source of --out's reads, its rate on
    --held's, and the 10% points on --sense's heads; and the shipped pair."""
    def table(path):
        rows = list(csv.DictReader(open(path)))
        secs = {r["source"]: int(r["seconds"]) for r in rows}
        rows = [r for r in rows if r["lam"]]
        return (np.array([r["source"] for r in rows]), *(np.array([float(r[k]) for r in rows]) for k in ("lam", "lh", "crc")),
                secs)

    def rates(t, g, thr):
        src, lam, lh, crc, secs = t
        v = (lam > 1.5 * g) & (lam + lh > thr)
        return {s: (int((v & (src == s)).sum()) / n / 256, int((v & (src == s) & (crc > 0)).sum())) for s, n in secs.items()}

    rows = list(csv.DictReader(open(a.sense)))
    ch, snr, seed = (np.array([r[k] for r in rows]) for k in ("channel", "snr_db", "seed"))
    lam, lh = (np.array([float(r[k]) for r in rows]) for k in ("lam", "lh"))

    def points(g, thr, p=0.10):
        out = []
        v = (lam > 1.5 * g) & (lam + lh > thr)
        for c in F.CHANNELS:
            fail = {}
            for s in sorted({int(x) for x in snr[ch == c]}):
                m = (ch == c) & (snr == str(s))
                fail[s] = 1 - len(set(seed[m & v])) / len(set(seed[m]))
            out.append(F.crossing(fail, p))
        return " / ".join("-" if x is None else f"{x:.2f}" for x in out)

    sel, held = table(a.out), table(a.held) if a.held else None
    for name, t in (("selection", sel), ("held-out", held)):
        if t:
            print(f"{name}: reads/s past the front gate (each costs a header read): " + "; ".join(
                f"gate {g:g}: " + ", ".join(f"{s} {((t[0] == s) & (t[1] > 1.5 * g)).sum() / n:.2g}" for s, n in t[4].items()
                                             if s in ("noise", "own", "ws625", "rec")) for g in (10, 8, 6, 5)))
    for g in (10.0, 9.0, 8.0, 7.0, 6.0, 5.0):
        for thr in [t for t in (next((t for t in range(8, 81) if max(v[0] for v in rates(sel, g, t).values())
                                      <= F.FALSE_PER_S), None), front.NARROW_THR) if t is not None]:
            w = {n: max(rates(t, g, thr).items(), key=lambda kv: kv[1][0]) for n, t in (("sel", sel), ("held", held)) if t}
            print(f"gate {g:g} total {thr:g}: 10% {points(g, thr)}; 1% {points(g, thr, 0.01)}; " + "; ".join(
                f"{n} worst {k} {v[0]:.2g}/s [{v[1]}]" for n, (k, v) in w.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("detect", "false", "sense", "report"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=375000)
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--seconds", type=int, default=3000, help="per source but SECONDS'")
    ap.add_argument("--rec-hours", type=float, default=40.0)
    ap.add_argument("--i0", type=int, default=200000)
    ap.add_argument("--held", help="report: another false run's reads")
    ap.add_argument("--sense", help="report: a sense run's reads")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("data2g:", data2g.__file__, "Receiver:", receiver.Receiver.__module__, flush=True)
    if a.cmd == "report":
        return cmd_report(a, None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    GT.book(ARM), GT.crc_ok(), front._narrow_book()  # before the fork: shared pages
    with Pool(a.jobs) as pool:
        dict(detect=cmd_detect, false=cmd_false, sense=cmd_sense)[a.cmd](a, pool)


if __name__ == "__main__":
    main()
