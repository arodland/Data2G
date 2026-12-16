"""The 200 Hz head (#508) in the receiver as built: front.scan(narrow=True),
front.narrow_head and receiver.Receiver, against scripts/front200_gate.py's
study of the same head (arm p7x24+z7).

detect  front200_gate.trial's head on its channels, seeds and header words,
        fed in 20 ms to a Receiver listening to everything. A failure is a
        Receiver whose narrow_head is not that header within half a symbol
        of its start. The audio is the gate study's to the sample, so the
        two 10% points are paired.
false   10 s chunks of front200_gate's and front_false's sources (data at 20
        dB) through scan and the header read. A read is a hit whose score
        clears NARROW_THR whatever its CRC; false accepts/s are reads/s x
        2^-8, with the reads that did pass the CRC beside them (an estimate
        needs 256 times less audio than counting accepts). --i0 picks audio
        the threshold was not set on (the gate study's: 0.. and 100000..).
        rec: recordings/*/audio_in.f16, spread over every file.

    python tools/with_native.py scripts/front200_rx.py detect --out runs/front200_rx_detect.csv
    python tools/with_native.py scripts/front200_rx.py false --out runs/front200_rx_false.csv

Found (2026-12-16, native, 400 trials a point, seeds 375000..375399; 10%
points, dB, mean power in 2500 Hz, AWGN / MPG / MPP / MPD):
  Receiver              -16.0 / -7.6 / -12.1 / -13.3
  front200_gate's study -16.1 / -7.8 / -12.0 / -13.2
False: 2 reads in 139536 s of recordings (5.6e-8 false accepts/s), neither
passing its CRC, and none in any synthetic source: noise 20000 s, own 10000
s, ws625 9920 s, and 3000 s each of front_false's presets and CPM and OFDM
data and of heads:c16. Not a check that can't fail: a head inside 20 dB
in-band data reads through the same path, and front200_gate's count on 6000
s of the same own and ws625 chunks finds 15 and 3 reads. The gate study
scores every T / 4 hop; scan passes only the best share score per front
length to the second stage, and on in-band data (90 hops a second over the
share threshold) that is rarely the hop that would pass. So the study
overstates the receiver's false accepts, and NARROW_THR has room.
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
SECONDS = {"noise": 20000, "own": 10000, "ws625": 10000}  # (the binding sources); else --seconds


def detect(args) -> int:
    """front200_gate.trial's audio through a Receiver -> 1 if it reads the head."""
    chan, snr, seed = args
    pat, lo, m, nh = GT.ARMS[ARM]
    G = GT.G
    rng = np.random.default_rng(seed)  # (trial's draws, in its order)
    lead = int(rng.uniform(0.3, 1.0) * FS)
    info = int(rng.integers(0, 1 << front.HDR_K))
    h = front.FloorHeader.from_bits(((info >> np.arange(front.HDR_K - 1, -1, -1)) & 1).astype(np.uint8))
    sym = np.concatenate([front.narrow_head_symbols(h), rng.integers(lo, lo + m, int(F.BODY_S * G.rate))])
    y, cfo = F._channel(cpm.tones(G, sym), lead, chan, snr, seed, rng)
    rx = receiver.Receiver(modem.Accept.of(), cpm_grids=tuple(cpm.GRIDS))
    for i in range(0, len(y), FEED):
        rx.feed(y[i:i + FEED])
        r = rx.narrow_head
        if r is not None and r["header"] == h and abs(r["head"] - lead) <= G.T // 2:
            return 1
    return 0


def scan(x, **kw):
    """front.scan, the C++ one when tools/with_native.py put it on the path."""
    try:
        import data2g_native
    except ImportError:
        return front.scan(x, **kw)
    return [front.Hit(**h) for h in data2g_native.front.scan(np.asarray(x, float), **kw)]


def false(args) -> tuple[str, float, int, int]:
    """(source, chunk index) -> (source, seconds, reads over NARROW_THR, those passing the CRC)"""
    src, i = args
    if "@" in src:
        path, off = src.split("@")
        x = np.fromfile(path, dtype=np.float16, count=CHUNK_S * FS, offset=2 * int(off)).astype(np.float64)
        src = "rec"
        if len(x) < CHUNK_S * FS // 2 or not np.any(x):
            return src, 0.0, 0, 0
    elif src in ("noise", "own", "ws625", "heads:c16") or src[5:] in cpm.GRIDS or src in FF.PRESETS:
        x = GT.source(src, i, ARM)
    else:
        x = ofdm(src[5:], i)
    reads = passed = 0
    for h in scan(x, narrow=True):
        s = h.start + len(front.NARROW) * GT.G.T
        if h.start < 0 or s + front.NARROW_HDR_SYMS * GT.G.T > len(x):
            continue
        E = cpm._energies(GT.G, x, s, front.NARROW_HDR_SYMS, h.cfo)
        idx, _ = GT.ml_read(ARM, cpm.tone_metric(GT.G, E, "lock")[:, front.NARROW_LO:front.NARROW_LO + front.NARROW_M])
        L = cpm.tone_llr(GT.G, E)
        lh = float(L[np.arange(front.NARROW_HDR_SYMS), front._narrow_book()[idx]].sum())
        if h.lam + lh > front.NARROW_THR:
            reads += 1
            passed += bool(GT.crc_ok()[idx])
            assert (front.narrow_head(x, h) is not None) == bool(GT.crc_ok()[idx])
    return src, len(x) / FS, reads, passed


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
        w.writerow(["source", "seconds", "reads", "crc_passed"])
        for src in srcs:
            jobs = ([(c, 0) for c in FF.rec_chunks(a.rec_hours)] if src == "rec"
                    else [(src, a.i0 + i) for i in range(SECONDS.get(src, a.seconds) // CHUNK_S)])
            res = pool.map(false, jobs, chunksize=4)
            s, n, p = (sum(r[k] for r in res) for k in (1, 2, 3))
            w.writerow([src, round(s), n, p])
            f.flush()
            print(f"{src:12s}{s:9.0f} s  {n:5d} reads  {n / s / 256:.2g} false accepts/s  [{p} passed the CRC]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("detect", "false"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=375000)
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--seconds", type=int, default=3000, help="per source but SECONDS'")
    ap.add_argument("--rec-hours", type=float, default=40.0)
    ap.add_argument("--i0", type=int, default=200000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("data2g:", data2g.__file__, "Receiver:", receiver.Receiver.__module__, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    GT.book(ARM), GT.crc_ok(), front._narrow_book()  # before the fork: shared pages
    with Pool(a.jobs) as pool:
        (cmd_detect if a.cmd == "detect" else cmd_false)(a, pool)


if __name__ == "__main__":
    main()
