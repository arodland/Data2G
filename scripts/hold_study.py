"""How often a 1.0 station holds BUSY for a head that isn't there (#507), and for how long.

The Receiver as built, listening to everything, fed 0.1 s at a time; every head
of a mode or version it doesn't know counts (Receiver.take_unknown), and those
that state a hold (front.hold_s) are false holds.

false     minutes of noise, of FSK data on the floor grids' tones and on finer grids (20 dB), of the CPM grids' and
          OFDM bands' data, and recordings/ (rec, spread over every file). Holds an hour and the seconds they state.
misread   real floor bursts (control only, and dup with one data codeword) near their floor: how often the head is
          taken for one nobody knows, and how far the hold it then states runs past the burst's end.

    python tools/with_native.py scripts/hold_study.py false
    python tools/with_native.py scripts/hold_study.py misread

Found (2026-12-16, native):
- false: noise 100 h, none. own7 50 h, 1 (2 s); fsk16x6.25 50 h, 1 (6 s); own16, fsk64x6.25 and fsk32x12.5 50 h
  each, none. c16r25, c8r50, c32r62, c8w50, w, n10 and w48 data 5 h each, none. Recordings 298 h, 1 (19 s). All from
  the 200 Hz head; the floor head gave none.
- misread: 0 of 26400 bursts (200 a point).
- Without front.HOLD_MARGIN, 8 of the 18 floor heads read in 40 h of recordings were words nobody sent, 7 of them
  stating a hold: a real front with no readable header behind it. The margin costs 0.3 / 0.1 / 0.35 / 0.3 dB at the 10%
  points (awgn / mpg / mpp / mpd, 600 trials; -15.7 / -8.2 / -11.9 / -13.1 with it).
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

import data2g
from data2g import codes, cpm, front, hfchannel, modem, receiver
from data2g.arq import phy as PHY
from data2g.arq.burst import Slot, TxBurst, ctl_mask, data_mask
from data2g.config import FS, SUBMODES
from scripts import front_false as FF

SEED = 507000
MIN_S = 60
BLOCK = FS // 10
# random data: (tones, spacing Hz). own16 and own7 are the two heads' tones; the rest fill the floor grid's 400 Hz
FSK = {"own16": (16, 25.0), "own7": (7, 25.0), "fsk64x6.25": (64, 6.25), "fsk16x6.25": (16, 6.25), "fsk32x12.5": (32, 12.5)}
BANDS = {"w": "qpsk-r1/2", "n10": "n10-ack-4f", "w48": "w48-16qam-r1/2"}
HOURS = {"noise": 100.0, "own16": 50.0, "own7": 50.0, "fsk64x6.25": 50.0, "fsk16x6.25": 50.0, "fsk32x12.5": 50.0}


def audio(src: str, k: int) -> np.ndarray:
    rng = np.random.default_rng([SEED, k, sum(map(ord, src))])
    n = MIN_S * FS
    if src == "noise":
        return rng.normal(size=n)
    if "@" in src:
        path, off = src.split("@")
        return np.fromfile(path, dtype=np.float16, count=n, offset=2 * int(off)).astype(np.float64)
    if src in FSK:
        m, rate = FSK[src]
        T = round(FS / rate)
        f = 1487.5 + (rng.integers(0, m, n // T) - (m - 1) / 2) * rate
        x = np.cos(2 * np.pi * np.cumsum(np.repeat(f, T)) / FS) * np.sqrt(2)
    elif src in cpm.GRIDS:
        g = cpm.GRIDS[src]
        x = cpm.tones(g, rng.integers(0, g.m, n // g.T))
    else:  # an OFDM band's bursts without their fronts, back to back
        spec, parts = SUBMODES[BANDS[src]], []
        while sum(map(len, parts)) < n:
            parts.append(modem.modulate([rng.bytes(codes.payload_bytes(spec))], spec)[front.ofdm_lead():])
        x = np.concatenate(parts)[:n]
    return hfchannel.awgn(hfchannel.freq_shift(x / np.sqrt(np.mean(x ** 2)), float(rng.uniform(-50, 50))), 20.0, seed=k,
                          s_power=1.0)


def heads(x: np.ndarray) -> list[tuple]:
    """(header, narrow, seconds its hold still ran when read) of each head x's Receiver doesn't know"""
    rx = receiver.Receiver(modem.Accept.of(), cpm_grids=tuple(cpm.GRIDS))
    out = []
    for i in range(0, len(x) - BLOCK + 1, BLOCK):
        rx.feed(x[i:i + BLOCK])
        out += [(u["header"], u["narrow"], u["left"] / FS, (i + BLOCK) / FS) for u in rx.take_unknown()]
    return out


def false_job(a):
    src, k = a
    x = audio(src, k)
    return src.split("@")[0] if "@" not in src else "rec", len(x) / FS, heads(x)


def false(a):
    srcs = a.sources or [*HOURS, *cpm.GRIDS, *BANDS, "rec"]
    with Pool(a.jobs) as pool:
        for src in srcs:
            if src == "rec":
                # rec_chunks spaces 10 s chunks: one in six of them, each read for a minute
                jobs = [(c, 0) for c in FF.rec_chunks(a.rec_hours)[::6]]
            else:
                jobs = [(src, a.i0 + k) for k in range(round(HOURS.get(src, 5.0) * a.scale * 60))]
            res = pool.map(false_job, jobs, 4)
            secs = sum(r[1] for r in res)
            got = [h for r in res for h in r[2]]
            held = [(h, n, front.hold_s(h, n)) for h, n, _, _ in got]
            parts = []
            for n, name in ((False, "floor"), (True, "200 Hz")):
                v = [s for _, m, s in held if m == n and s is not None]
                parts.append(f"{name}: {len(v)} holds ({len(v) / secs:.1e}/s), {sum(v):.0f} s in all, longest {max(v, default=0):.0f} s")
            print(f"{src:11s}{secs / 3600:7.1f} h  " + "; ".join(parts) + f"; {len(got)} unknown heads", flush=True)


def misread_job(a):
    name, dup, chan, snr, k = a
    rng = np.random.default_rng([SEED, k])
    spec = cpm.SPECS[name]
    pay = lambda s: rng.bytes(codes.payload_bytes(s))  # noqa: E731
    ctl = pay(cpm.CTL[spec.grid])
    slots = [Slot(ctl_mask(0, 0, 5), rv, ctl) for rv in range(1 + dup)] + [Slot(data_mask(0, 1, 5), 0, pay(spec))] * dup
    x = PHY.tx_audio(TxBurst(name, slots, 1, 0))
    y = hfchannel.apply_channel(np.r_[np.zeros(FS), x / np.sqrt(np.mean(x ** 2)), np.zeros(2 * FS)], snr,
                                float(rng.uniform(-50, 50)), 10.0, None if chan == "awgn" else chan, seed=SEED + k)
    end = (FS + len(x)) / FS
    return (name, dup, chan), [at + left - end for h, n, left, at in heads(y) if front.hold_s(h, n) is not None]


def misread(a):
    snrs = {"awgn": range(-18, -9, 2), "mpg": range(-16, 1, 4), "mpp": range(-16, -5, 2), "mpd": range(-16, -5, 2)}
    jobs = [(name, dup, c, s, k) for name in ("fsk16r25-r1/2", "fsk8w50-r1/2", "fsk8r50-r1/3") for dup in (False, True)
            for c in snrs for s in snrs[c] for k in range(a.trials)]
    out, n = defaultdict(list), defaultdict(int)
    with Pool(a.jobs) as pool:
        for key, past in pool.imap_unordered(misread_job, jobs, 8):
            n[key] += 1
            out[key] += past
    for key in sorted(n):
        v = out[key]
        print(f"{key[0]:15s}{'dup ' if key[1] else 'one '}{key[2]:5s}{n[key]:6d} bursts, {len(v)} held by a misread head; "
              f"past the burst's end: {[round(p, 1) for p in sorted(v, reverse=True) if p > 0]}")
    tot = sum(len(v) for v in out.values())
    print(f"all: {tot} of {sum(n.values())}, {sum(p > 0 for v in out.values() for p in v)} past the burst's end")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("false", "misread"))
    ap.add_argument("--jobs", type=int, default=14)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--scale", type=float, default=1.0, help="of every source's hours but rec")
    ap.add_argument("--rec-hours", type=float, default=300.0)
    ap.add_argument("--i0", type=int, default=0)
    a = ap.parse_args()
    print("data2g:", data2g.__file__, "Receiver:", receiver.Receiver.__module__, flush=True)
    dict(false=false, misread=misread)[a.what](a)


if __name__ == "__main__":
    main()
