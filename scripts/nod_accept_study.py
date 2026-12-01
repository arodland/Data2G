"""#400: nods accepted on the coherent score alone (today) against either
score (coherent or square law, nod.SQ_THR). Both arms on the same audio.

    python -m scripts.nod_accept_study detect --out runs/nod_accept/detect.csv [--trials 200]
    python -m scripts.nod_accept_study noise --out runs/nod_accept/noise.csv [--n 5000]
    python -m scripts.nod_accept_study report runs/nod_accept/detect.csv

detect: a nod (nod.waveform) at the slot's centre + U(-0.1, 0.1) s and a
U(-50, 50) Hz offset, searched over ReplySlot.nod_window's +-0.6 s at the
offset + U(-1, 1) Hz, on hfchannel.apply_channel (SNR: mean power in 2500
Hz). Trial k uses seed 400000 + k at every SNR and in both arms. Today's arm
is nod.detect with THR 37.0 and no square-law acceptance.

noise: white noise slots over the same +-0.6 s search (seeds 410000+), each
arm's false accepts, and the best of each score (nod._scores) for the tails.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from data2g import hfchannel as H  # noqa: E402
from data2g.arq import nod  # noqa: E402
from data2g.config import FS  # noqa: E402

HALF_S = 0.6  # receiver.ReplySlot.NOD_HALF_S
JITTER_S = 0.10
CFO_ERR = 1.0  # Hz, the session CFO's error
OLD_THR = 37.0  # nod.THR before #400 (the coherent score alone at 1e-6 per slot)
SNRS = {"awgn": np.arange(-24, -14, 1.0), "mpg": np.arange(-16, -6, 1.0), "mpp": np.arange(-21, -11, 1.0),
        "mpd": np.arange(-21, -11, 1.0), "hilat-m": np.arange(-20, -4, 2.0), "hilat-d": np.arange(-20, 4, 2.0)}
PAD = int((HALF_S + 0.3) * FS)


def arms(y, lo, hi, cfo, fam):
    """-> (today's detect, #400's detect) on the same audio."""
    thr, sq = nod.THR, nod.SQ_THR
    try:
        nod.THR, nod.SQ_THR = OLD_THR, np.inf
        old = nod.detect(y, lo, hi, cfo, fam)
    finally:
        nod.THR, nod.SQ_THR = thr, sq
    return old, nod.detect(y, lo, hi, cfo, fam)


def detect_trial(args):
    chan, snr, trial = args
    rng = np.random.default_rng(400000 + trial)
    fam = nod.family(int(rng.integers(1 << 30)), int(rng.integers(2)), int(rng.integers(8)), int(rng.integers(8)))
    k = int(rng.integers(nod.N_MEANINGS))
    jit = int(rng.uniform(-JITTER_S, JITTER_S) * FS)
    off = float(rng.uniform(-50, 50))
    cfo = off + float(rng.uniform(-CFO_ERR, CFO_ERR))
    x = np.concatenate([np.zeros(PAD + jit), nod.waveform(fam[k]), np.zeros(PAD)])
    fade = None if chan == "awgn" else H.ITU_PRESETS.get(chan, chan)
    y = H.apply_channel(x, snr, freq_offset_hz=off, fading_preset=fade, seed=trial)
    lo, hi = PAD - int(HALF_S * FS), PAD + int(HALF_S * FS)
    return [(chan, snr, trial, a, int(g is not None and g[0] == k), int(g is not None and g[0] != k))
            for a, g in zip(("today", "either"), arms(y, lo, hi, cfo, fam))]


def noise_trial(seed):
    rng = np.random.default_rng(410000 + seed)
    fam = nod.family(int(rng.integers(1 << 30)), 0, 0, 0)
    y = rng.normal(size=2 * PAD + nod.span())
    lo, hi = PAD - int(HALF_S * FS), PAD + int(HALF_S * FS)
    old, new = arms(y, lo, hi, 0.0, fam)
    sq, coh = nod._scores(y, lo, hi, 0.0, fam)[:2]
    return seed, int(old is not None), int(new is not None), float(np.max(coh)), float(np.max(sq))


def x10(snr, fail):
    """The SNR where the failure rate crosses 10% (linear in dB), or nan."""
    for i in range(1, len(snr)):
        if fail[i - 1] > 0.1 >= fail[i]:
            return snr[i - 1] + (fail[i - 1] - 0.1) / (fail[i - 1] - fail[i]) * (snr[i] - snr[i - 1])
    return snr[0] if fail[0] <= 0.1 else float("nan")


def report(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    chans = list(dict.fromkeys(r["chan"] for r in rows))
    for chan in chans:
        cell = {}
        for r in rows:
            if r["chan"] == chan:
                c = cell.setdefault((r["arm"], float(r["snr"])), [0, 0, 0])
                c[0] += int(r["ok"]); c[1] += int(r["wrong"]); c[2] += 1
        snrs = sorted({s for _, s in cell})
        line = [f"{chan:8s}"]
        for arm in ("today", "either"):
            ok = np.array([cell[(arm, s)][0] / cell[(arm, s)][2] for s in snrs])
            line.append(f"{arm} 10% {x10(snrs, 1 - ok):6.1f} wrong {sum(cell[(arm, s)][1] for s in snrs)}")
        print("  ".join(line))
        print("   " + "  ".join(f"{s:+.0f}:{cell[('today', s)][0] / cell[('today', s)][2]:.2f}/"
                                f"{cell[('either', s)][0] / cell[('either', s)][2]:.2f}" for s in snrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("detect", "noise", "report"))
    ap.add_argument("path", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--chans", default=",".join(SNRS))
    a = ap.parse_args()
    if a.what == "report":
        return report(a.path)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.what == "detect":
        jobs, fn, head = ([(c, float(s), t) for c in a.chans.split(",") for s in SNRS[c] for t in range(a.trials)],
                          detect_trial, ("chan", "snr", "trial", "arm", "ok", "wrong"))
    else:
        jobs, fn, head = range(a.n), noise_trial, ("seed", "fa_today", "fa_either", "coh_best", "sq_best")
    with Pool(a.jobs) as pool, open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for i, rows in enumerate(pool.imap_unordered(fn, jobs, chunksize=4)):
            w.writerows(rows if a.what == "detect" else [rows])
            if i % 500 == 0:
                print(i, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
