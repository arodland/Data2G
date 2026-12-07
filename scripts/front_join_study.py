"""Floor bursts heard from partway through (#375, docs/universal-front.md section 9): the streaming
receiver.Receiver fed noise, then a floor burst from CUT seconds into it. Today a floor burst carried two header
copies 2.5 s apart and a mid block; under the universal front only its head (and a dup burst's mid front) does.
Per cell, the fraction of bursts locked (the right mode, header kept to its end) and whose control decoded.

Two arms, the same seeds: the front (HEAD) against today (061bd8f or earlier, with DATA2G_FRONT=0):

    python -m scripts.front_join_study --out runs/front_join_on.csv
    DATA2G_FRONT=0 python -m scripts.front_join_study --out runs/front_join_off.csv   (in a 061bd8f worktree)
    python -m scripts.front_join_study --compare runs/front_join_off.csv runs/front_join_on.csv
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import csv  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import data2g  # noqa: E402
from data2g import codes, cpm, front, hfchannel, receiver  # noqa: E402
from data2g.arq.engine import receive_accept  # noqa: E402
from data2g.config import FS  # noqa: E402

MODES = ("fsk16r25-r1/2", "fsk8w50-r1/2")
CUTS_S = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
CELLS = (("awgn", -8), ("mpp", -6))  # (channel, SNR dB in 2500 Hz, average power): a few dB over the floors' knees
N_DATA = 3
LEAD_S, TAIL_S, BLK = 3.0, 3.0, FS // 50


def job(args):
    name, dup, ch, snr, cut, seed = args
    rng = np.random.default_rng(seed)
    spec = cpm.SPECS[name]
    ctl = cpm.CTL[spec.grid]
    pl = rng.bytes(codes.payload_bytes(ctl))
    coded = [codes.encode(ctl, pl)] * (1 + dup) + [rng.integers(0, 2, spec.coded_bits).astype(np.uint8)
                                                   for _ in range(N_DATA)]
    x = cpm.modulate(spec, coded, dup)
    y = x if ch == "awgn" else hfchannel.fading(x, ch, seed=seed)
    y = hfchannel.freq_shift(y, float(rng.uniform(-40, 40)))
    k = int(cut * FS)
    heard = np.concatenate([np.zeros(int(LEAD_S * FS)), y[k:], np.zeros(int(TAIL_S * FS))])
    heard = hfchannel.awgn(heard, snr, seed=seed + 1, s_power=hfchannel.active_power(x))
    r = receiver.Receiver(receive_accept(), tuple(cpm.GRIDS), True)
    locked = got_ctl = False
    for i in range(0, len(heard) - BLK + 1, BLK):
        for kind, d in r.feed(heard[i:i + BLK]):
            if kind != "burst" or d["rx"] is None or d["header"]["spec"].name != name:
                continue
            locked = True
            soft = d["rx"]["soft"]
            got_ctl = got_ctl or any(codes.decode(ctl, soft[j]) == (pl, True) for j in range(min(1 + dup, len(soft))))
    return name, dup, ch, snr, cut, locked, got_ctl


def compare(off: str, on: str):
    rows = {}
    for arm, f in (("off", off), ("on", on)):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                rows.setdefault((r["mode"], r["dup"], r["channel"], r["snr_db"], r["cut_s"]), {})[arm] = r
    print("locked | control decoded, of trials: off -> on")
    for (m, dup, ch, snr, cut), arms in rows.items():
        if len(arms) < 2:
            continue
        o, n = arms["off"], arms["on"]
        t = int(o["trials"])
        print(f"  {m:14s} dup {dup:5s} {ch:4s} {int(snr):+3d} dB cut {float(cut):3.1f} s   "
              f"{int(o['locked']) / t:4.2f} -> {int(n['locked']) / t:4.2f} | {int(o['ctl']) / t:4.2f} -> {int(n['ctl']) / t:4.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--n", type=int, default=40, help="trials per cell")
    ap.add_argument("--seed0", type=int, default=377000)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2, metavar="CSV")
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    print("data2g:", data2g.__file__, "front:", front.ENABLED, flush=True)
    cells = [(m, dup, ch, snr, cut) for m in MODES for dup in (False, True) for ch, snr in CELLS for cut in CUTS_S]
    with Pool(a.jobs) as p:
        res = p.map(job, [(*c, a.seed0 + k) for c in cells for k in range(a.n)], chunksize=2)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mode", "dup", "channel", "snr_db", "cut_s", "trials", "locked", "ctl"])
        for c in cells:
            got = [r for r in res if r[:5] == c]
            w.writerow([*c, len(got), sum(r[5] for r in got), sum(r[6] for r in got)])
    print("done", flush=True)


if __name__ == "__main__":
    main()
