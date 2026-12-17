"""The gates of the floor head's read (front.fit_floor_head, FLOOR_LLR, COARSE_LLR, FLOOR_MARGIN, PRIME_MARGIN):
what noise and other modes' signals score, and what each gate loses of real heads.

    python -m scripts.floor_lock_study false --hours 100
    python -m scripts.floor_lock_study bursts
    python -m scripts.floor_lock_study fronts

`false`: minutes of noise, of a CPM grid's data rows alone, and of OFDM bursts
without their fronts (-5, 5 or 20 dB), every floor or mid front front.scan passes read
as front.floor_lock does. `bursts`: fsk16r25 bursts (single: control only; dup: the
control twice and one data codeword) through hfchannel, CFO +-50 Hz, 10 ppm, SNR
average power in 2500 Hz, seeds 94000.., the same at every SNR; how many lock, the
right header within T / 4 of the right place, per set of gates. `fronts` (#518): a floor
front, a mid front or both with only noise after them, -9 to 10 dB, as a burst whose
header faded; and the primed read, of those and of real heads.

Found (2026-12-15, seeds as here):
- false, 100 h of noise, 20 h of each other source:
  refined scores topped out at 25.7 (noise), 22.6 (OFDM), 22.2 (c32r62), 19.3
  (c8r50), 8.3 (c16r25). Read at the placement given, 29% of noise's candidates pass 12
  and 15% pass 14.
- bursts (150 a point, 18600, lock gate 27.5): 15479 lock at a coarse gate of 8 to 12,
  15478 at 14, 15472 at 16; with the lock gate at 29, 15379. The read before (to a2c6e4d: the front alone over a share of
  0.092 and an LLR of 10, then the best of the header code's 2^20 words had to pass its
  CRC-8) locked 14803 of the same.

Found (2026-12-16, #518), the best word's lead over the next, at a lock gate of 29 (bursts: a run of its own over
the same trials, right / wrong; fronts: of 12000 each, own / mid / both):
  lead 0   15407 / 7    834 / 400 / 873
  lead 4   15389 / 6    79 / 52 / 107
  lead 8   15360 / 6    4 / 0 / 9        FLOOR_MARGIN
  lead 12  15253 / 5    3 / 0 / 3
The header's own share of the score does as well (at least 10: 15380 / 6, 5 / 0 / 5). In the expected window (gate 18;
right of 18600 heads, and fronts alone of 12000): lead 0 15924 and 556, 4 15782 and 32 (PRIME_MARGIN), 8 15435 and 4.
"""

from data2g import threads

threads.limit(1)

import argparse  # noqa: E402
from collections import defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import data2g  # noqa: E402
from data2g import codes, cpm, front, hfchannel, modem  # noqa: E402
from data2g.arq import phy as PHY  # noqa: E402
from data2g.arq.burst import Slot, TxBurst, ctl_mask, data_mask  # noqa: E402
from data2g.config import FS, SUBMODES  # noqa: E402

SEED = 94000
T, HEAD = front.FLOOR_GRID.T, front.floor_head_samples()
LOW = 8.0  # the coarse gate the candidates are kept from
GATE_COARSE = front.COARSE_LLR  # the shipped one (reads() opens it)
CHANS = {"awgn": range(-20, -10), "mpg": range(-18, 2), "mps": range(-18, 0), "mpp": range(-18, -4)}
SOURCES = ("noise", "c16r25", "c8r50", "c32r62", "ofdm")
GATES = ((8, 27.5, 0), (12, 27.5, 0), (16, 27.5, 0), (16, 29.0, 0), (16, 31.0, 0), (16, 29.0, 4), (16, 29.0, 8), (16, 29.0, 12))
LONE_SNRS = (-9, -6, -3, 0, 5, 10)


def reads(x, hi, want=None, at=0):
    """(coarse score, refined score or -1, right, its lead over the next word) of every read floor_lock makes of the fronts starting in x[:hi]."""
    front.COARSE_LLR = LOW
    out = []
    for h in front.scan(x, 0, hi):
        own = h.kind == "floor"
        s0 = h.start - (0 if own else front.FLOOR_MID_AT)
        if h.kind == "ofdm" or own and s0 < 0:
            continue
        for both in (False, True) if own else (True,):
            if s0 + front.FLOOR_MID_AT * both + HEAD > len(x):
                continue
            s2 = s0 + front.FLOOR_MID_AT if both else None
            _, coarse, _ = front.read_floor_head(x, s0 if s0 >= 0 else None, s2, h.cfo)
            got, sc, lead, start, _ = front.fit_floor_head(x, s0, h.cfo, own, both)
            out.append((coarse, -1.0 if got is None else sc, got is not None and got == want and abs(start - at) <= T // 4,
                        lead))
    return out


def burst_trial(a):
    kind, chan, snr, k = a
    rng = np.random.default_rng([SEED, k])
    rnd = lambda s: rng.bytes(codes.payload_bytes(s))  # noqa: E731
    spec = cpm.SPECS["fsk16r25-r1/3" if kind == "dup" else "fsk16r25-r1/2"]
    ctl, dup = rnd(cpm.CTL[spec.grid]), kind == "dup"
    slots = [Slot(ctl_mask(0, 0, 5), rv, ctl) for rv in range(1 + dup)] + [Slot(data_mask(0, 1, 5), 0, rnd(spec))] * dup
    x = PHY.tx_audio(TxBurst(spec.name, slots, 1, 0))
    cfo, lead = float(rng.uniform(-50, 50)), FS // 2 + int(rng.integers(0, FS // 4))
    y = hfchannel.apply_channel(np.r_[np.zeros(lead), x / np.sqrt(np.mean(x ** 2)), np.zeros(FS)], snr, cfo, 10.0,
                                None if chan == "awgn" else chan, seed=SEED * 7 + 2 * k)
    return a, reads(y, lead + front.FLOOR_MID_AT + T, front.floor_header_for(spec, int(dup), dup), lead)


def bursts(a):
    jobs = [(kd, c, s, k) for kd in ("single", "dup") for c, snrs in CHANS.items() for s in snrs for k in range(a.trials)]
    with Pool(a.jobs) as pool:
        res = pool.map(burst_trial, jobs, 8)
    for coarse, gate, lead in GATES:
        n, wrong = defaultdict(int), 0
        for (kd, c, _, _), r in res:
            over = [q[2] for q in r if q[0] >= coarse and q[1] >= gate and q[3] >= lead]
            n[kd, c] += any(over)
            wrong += not all(over)
        print(f"coarse {coarse}, lock {gate}, lead {lead}: {sum(n.values())} of {len(jobs)} lock, {wrong} wrong", dict(n))


def front_trial(a):
    """-> (kind, [(score, lead, right)]): floor_lock's reads of a front with no header, or prime_lock's"""
    kind, chan, snr, k = a
    g, rng = front.FLOOR_GRID, np.random.default_rng([SEED, k, 518])
    if kind == "primed head":
        want = front.FloorHeader(int(rng.integers(0, 9)), int(rng.integers(0, 9)), False)
        cfo = float(rng.uniform(-50, 50))
        x = np.r_[np.zeros(FS), cpm.tones(g, np.r_[front.floor_head_symbols(want), rng.integers(0, 16, 30)]), np.zeros(FS)]
        y = hfchannel.apply_channel(x, snr, cfo, 10.0, None if chan == "awgn" else chan, seed=k)
    else:
        x, cfo, want = np.zeros(8 * FS), 0.0, None
        for at, pat, kinds in ((FS, front.FLOOR, ("own", "both", "primed front")), (FS + front.FLOOR_MID_AT, front.FLOOR_MID, ("mid", "both"))):
            if kind in kinds:
                tones = cpm.tones(g, np.asarray(pat))
                x[at:at + len(tones)] = tones
        y = hfchannel.awgn(x, snr, seed=k, s_power=1.0)
    if not kind.startswith("primed"):
        return kind, [(sc, lead, False) for coarse, sc, _, lead in reads(y, 5 * FS) if coarse >= GATE_COARSE]
    _, hit = front.prime_score(y, FS - 2400, FS + 2400, cfo + float(rng.uniform(-1.5, 1.5)))
    if hit is None:
        return kind, []
    got, sc, lead, start, _ = front.fit_floor_head(y, hit.start, hit.cfo, True, False)
    return kind, [] if got is None else [(sc, lead, got == want and abs(start - FS) <= T // 4)]


def fronts(a):
    jobs = [(kd, "awgn", s, k) for kd in ("own", "mid", "both", "primed front") for s in LONE_SNRS for k in range(a.trials * 10)]
    jobs += [("primed head", c, s, k) for c, snrs in CHANS.items() for s in snrs for k in range(a.trials)]
    with Pool(a.jobs) as pool:
        res = pool.map(front_trial, jobs, 16)
    for kd in ("own", "mid", "both", "primed front", "primed head"):
        r = [v for q, v in res if q == kd]
        gate = front.PRIME_THR if kd.startswith("primed") else front.FLOOR_LLR
        print(f"{kd}, {len(r)}: " + ", ".join(
            f"lead {m}: {sum(any(sc >= gate and lead >= m and (ok or kd != 'primed head') for sc, lead, ok in v) for v in r)}"
            for m in (0, 2, 4, 6, 8, 10, 12)), flush=True)


def false_trial(a):
    src, k = a
    rng = np.random.default_rng([SEED, k, 8])
    n = 60 * FS
    if src == "noise":
        return src, reads(rng.normal(size=n), n - HEAD - T)
    if src == "ofdm":
        xs = []
        while sum(map(len, xs)) < n:
            spec = SUBMODES[str(rng.choice(["ack-1f", "qpsk-r1/2", "n10-ack-4f", "n4-ack-2f"]))]
            xs.append(modem.modulate([rng.bytes(codes.payload_bytes(spec))], spec)[front.ofdm_lead():])
        y = np.concatenate(xs)[:n]
    else:
        g = cpm.GRIDS[src]
        y = cpm.tones(g, rng.integers(0, g.m, n // g.T))
    y = hfchannel.freq_shift(y / np.sqrt(np.mean(y ** 2)), float(rng.uniform(-50, 50)))
    return src, reads(hfchannel.awgn(y, float(rng.choice([-5, 5, 20])), seed=k, s_power=1.0), len(y) - HEAD - T)


def false(a):
    out, hours = defaultdict(list), {s: a.hours if s == "noise" else a.hours / 5 for s in SOURCES}
    with Pool(a.jobs) as pool:
        for s, r in pool.imap_unordered(false_trial, [(s, k) for s in SOURCES for k in range(int(hours[s] * 60))], 2):
            out[s] += r
    for s in SOURCES:
        r = np.array(out[s], float).reshape(-1, 4)
        print(f"{s}: {hours[s]:g} h, {len(r) / hours[s] / 3600:.3f} reads/s, {np.mean(r[:, 0] >= front.FLOOR_LLR / 2):.1%} "
              f"over half the gate as given; refined, the top {np.sort(r[:, 1])[-5:].round(1)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("bursts", "false", "fronts"))
    ap.add_argument("--trials", type=int, default=150)
    ap.add_argument("--hours", type=float, default=100)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    print(data2g.__file__, flush=True)
    dict(bursts=bursts, false=false, fronts=fronts)[a.what](a)


if __name__ == "__main__":
    main()
