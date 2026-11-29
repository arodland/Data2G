"""Universal front (#375), floor bursts end to end: c16r25's front and the
universal 12-bit header, then a CPM burst, against today's CPM lock.

The control-only burst of each grid is sent whole (its own front, header
copies and mid block still on air) behind the new head: c16r25's front
(16 symbols at 25 Hz) and a 24-symbol header on the same tones, 12 info bits
+ CRC-8 on front_floor's random linear code. Arms, on the same trials:
  own    today's lock (cpm.find, late lock, mid lock, as receiver.receive_any),
         then cpm.receive and the control codeword decoded
  genie  cpm.receive at the true start and CFO
  new    the head (searched before the burst only: c16r25's burst opens
         with the same front): front over front_floor's CRC-8 gate threshold (one false
         accept a day on noise), refined; the header read by exhaustive ML,
         its CRC and word right; then cpm.receive at the burst's start as the
         front places it (cpm.refine takes timing and CFO from there)
  newL   new behind front_floor's second stage (front_lambda > LAMBDA_THR)
Average-power SNR in 2500 Hz, CFO uniform +-50 Hz, 10 ppm.

    python -m scripts.front_cpm --out runs/front_cpm.csv

Found (2026-11-29, next at ee34886, 300 trials a point, seeds
375000..375299; 10% control-codeword failure points, dB, awgn / mpg / mpp /
mpd; own searches starts within 0.5 s of the burst's):
  c16r25  own -13.0 / -4.9 / -8.5 / -8.8, genie -13.0 / -5.3 / -8.7 / -8.9,
          new -12.9 / -4.3 / -8.4 / -8.8
  c8w50   own -14.0 / -6.5 / -8.8 / -8.8, genie -14.1 / -7.9 / -9.1 / -9.0,
          new -14.1 / -5.5 / -8.8 / -8.9
  c8r50   own -10.8 / -2.2 / -6.3 / -6.3, genie -10.8 / -2.2 / -6.6 / -6.3,
          new -10.9 / -2.3 / -6.5 / -6.3
new ties own within 0.3 dB but on mpg (c16r25 0.6, c8w50 1.0 dB behind):
one 1.6 s head fades as a whole, where today's two header copies 2.5 s apart
(and the mid block's lock) do not.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import csv
from multiprocessing import Pool

import numpy as np

import data2g
from data2g import codes, cpm, receiver
from data2g.config import FS
from scripts import front_floor as F

GRIDS = ["c16r25", "c8w50", "c8r50"]
CHANNELS = ["awgn", "mpg", "mpp", "mpd"]
SNRS = list(range(-2, -24, -2))
ARMS = ("own", "genie", "new", "newL")
HDR_SYMS, HDR_K, HDR_C = 24, 12, 8
NEW_THR = 0.092  # front_floor's c16 CRC-8 gate threshold (2026-11-28, 20000 s of noise: 0.0026 reads/s)


def trial(args):
    grid, chan, snr, seed = args
    g = cpm.GRIDS[grid]
    spec = cpm.grid_specs(grid)[0]
    ctl = cpm.CTL[grid]
    rng = np.random.default_rng(seed)
    payload = rng.bytes(codes.payload_bytes(ctl))
    burst = cpm.modulate(spec, [codes.encode(ctl, payload)], False)
    m, rate, pat = F.GATE_FRONTS["c16"]
    hg = F.front_grid(m, rate)
    info = rng.integers(0, 2, HDR_K).astype(np.uint8)
    word = np.concatenate([info, F.crc(info, HDR_C)])
    _, book = F._lin_tones(HDR_K + HDR_C, HDR_SYMS, m)
    hdr = book[int(word @ (1 << np.arange(HDR_K + HDR_C - 1, -1, -1)))]
    head = cpm.tones(hg, np.concatenate([pat, hdr]))
    lead = int(rng.uniform(0.3, 1.0) * FS)
    y, cfo = F._channel(np.concatenate([head, burst]), lead, chan, snr, seed, rng)
    start = lead + len(head)

    def ok(lock):
        try:
            r = cpm.receive(y, lock)
        except (IndexError, ValueError):
            return False
        got, good = codes.decode(ctl, r["soft"][0])
        return bool(good and got == payload)

    def lock_at(s, f):
        return dict(spec=spec, n_data=0, dup=False, start=int(s), cfo=float(f), band=grid)

    out = {"genie": ok(lock_at(start, cfo))}
    # starts within half a second of the burst's: the head before it holds c16r25's front too, which own would
    # otherwise lock (and fail on) for c16r25 bursts
    lo, hi = start - FS // 2, start + FS // 2
    span = start + receiver.search_span((), (grid,))
    lk = cpm.find(g, y[:span], wait=True, lo=lo, hi=hi)
    if lk is not None and lk.get("wait"):
        lk = cpm.late_lock(g, y, lk) if lk["header_end"] <= len(y) else None
    if lk is None:
        lk = cpm.find_mid(g, y[:start + cpm.hdr_span(grid, 2) + g.T], lo=lo, hi=hi)
    out["own"] = (lk is not None and lk["spec"] == spec and lk["n_data"] == 0 and not lk["dup"]
                  and abs(lk["start"] - start) <= g.T // 2 and ok(lk))
    # searched up to the burst: c16r25's own burst opens with the same front, which the new design would drop
    score, s0, f0 = F.front_detect(hg, np.asarray(pat), y[:start + hg.T])
    out["new"] = out["newL"] = False
    lam = F.front_lambda(hg, pat, y, s0, f0)
    if score >= NEW_THR:
        s0, f0 = F.refine(hg, np.asarray(pat), y, s0, f0)
        E = cpm._energies(hg, y, s0 + len(pat) * hg.T, HDR_SYMS, f0)
        best = int(np.argmax(cpm.tone_metric(hg, E, "lock")[np.arange(HDR_SYMS), book].sum(axis=1)))
        got = ((best >> np.arange(HDR_K + HDR_C - 1, -1, -1)) & 1).astype(np.uint8)
        if (F.crc(got[:HDR_K], HDR_C) == got[HDR_K:]).all() and (got[:HDR_K] == info).all():
            out["new"] = ok(lock_at(s0 + len(head), f0))
            out["newL"] = out["new"] and lam > F.LAMBDA_THR
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed0", type=int, default=375000)
    ap.add_argument("--grids", nargs="+", default=GRIDS)
    ap.add_argument("--channels", nargs="+", default=CHANNELS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("data2g:", data2g.__file__, flush=True)
    rates = {}
    with Pool(a.jobs) as pool, open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["grid", "channel", "snr_db", "arm", "trials", "fails"])
        for grid in a.grids:
            for chan in a.channels:
                for snr in SNRS:
                    res = pool.map(trial, [(grid, chan, snr, a.seed0 + k) for k in range(a.trials)], chunksize=4)
                    best = 1.0
                    for arm in ARMS:
                        fails = sum(not r[arm] for r in res)
                        w.writerow([grid, chan, snr, arm, len(res), fails])
                        rates.setdefault((grid, arm, chan), {})[snr] = fails / len(res)
                        best = min(best, fails / len(res))
                    fh.flush()
                    if best >= F.STOP:
                        break
                print(f"done {grid} {chan}", flush=True)
    print(f"\n10% control-codeword failure points, dB (average power in 2500 Hz), seeds {a.seed0}..{a.seed0 + a.trials - 1}")
    print(f"{'grid':10s}{'arm':7s}" + "".join(f"{c:>8s}" for c in a.channels))
    for grid in a.grids:
        for arm in ARMS:
            cells = [F.crossing(rates[grid, arm, c], 0.10) for c in a.channels]
            print(f"{grid:10s}{arm:7s}" + "".join("    none" if v is None else f"{v:8.1f}" for v in cells))


if __name__ == "__main__":
    main()
