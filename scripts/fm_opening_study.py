"""Does a movable burst's narrow opening reach as far as its data? (issue #677's first gate, docs/fm-adaptive.md)

Whole bursts through data2g.movable on fmchannel, open-squelch hiss before the carrier, clocks up to 100 ppm apart. Nothing is given
to the receiver. Counted apart: bursts not found (or read as another layout), and codewords lost of those found. f55's and f108's slowest
modes go beside them through modem.receive, same seeds, for the opening they have today. The receiver is the whole-burst one, not
receiver.Receiver.

    DATA2G_PROFILE=fm python -m scripts.fm_opening_study [--trials 40] [--workers 14]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from data2g import codes, config, fmchannel as F, modem, movable as mv
from data2g.config import FS
from data2g.waveform.sync import SyncError

HISS_S, KEY_S = 0.5, 0.2  # of no carrier; the carrier's lead on the burst
ARMS = {
    "mic": {"fast": mv.Layout(450, 2750, "fast", mv.CODES[0]), "slow": mv.Layout(450, 2750, "slow", mv.CODES[0]), "today": "f55-qpsk-r21"},
    "flat": {"fast": mv.Layout(300, 5650, "fast", mv.CODES[0]), "slow": mv.Layout(300, 5650, "slow", mv.CODES[0]),
             "slow 6400": mv.Layout(300, 6400, "slow", "f108-256l-r75"), "today": "f108-qpsk-r21"},
}
TILT = {"mic": -3.0, "flat": 3.0}
CONDS = {"static": (-4, -2, 0, 2, 4, 6), "flutter@440": (-4, -2, 0, 2, 4, 6), "mobile-rural": (0, 4, 8, 12, 16, 20)}
HIGH = {"static": (14, 16, 18, 20, 22, 26), "flutter@440": (14, 16, 18, 20, 22, 26), "mobile-rural": (14, 18, 22, 26, 30, 34)}


def burst(arm, radio, t):
    rng = np.random.default_rng(7000 + t)
    spec = config.SUBMODES[arm] if isinstance(arm, str) else arm.spec
    n = 3
    sent = [rng.bytes(codes.payload_bytes(spec)) for _ in range(n)]
    return sent, (modem.modulate(sent, spec, tx_path=radio) if isinstance(arm, str) else mv.modulate(sent, arm, tilt_db_oct=TILT[radio]))


@functools.lru_cache(maxsize=None)
def drive(arm, radio):
    x = burst(arm, radio, 0)[1]
    return F.drive_for_bandwidth(x[np.abs(x) > 0], radio, 15_000.0, "db26")[0]


def job(args):
    radio, name, cond, cnr, t = args
    arm = ARMS[radio][name]
    sent, x = burst(arm, radio, t)
    path, mhz = (cond.split("@") + ["146"])[:2]
    lead = int((HISS_S + KEY_S) * FS)
    ch = F.FmChannel(path, radio, cnr, seed=t, duration_s=8.0, carrier_mhz=float(mhz), drive_dev_hz=drive(arm, radio), keyup_s=HISS_S,
                     ppm=float(np.random.default_rng(t).uniform(-100, 100)))
    y = ch.apply(np.concatenate([np.zeros(lead), x, np.zeros(FS // 5)]))
    try:
        if isinstance(arm, str):
            b = modem.demodulate(y, bands=[config.SUBMODES[arm].band])
            if b.submode.name != arm or len(b.payloads) != len(sent):
                return args[:4], 1, 0
            return args[:4], 0, sum(not (ok and p == s) for p, ok, s in zip(b.payloads, b.crc_ok, sent))
        r = mv.receive(y)
    except SyncError:
        return args[:4], 1, 0
    if r["layout"] != arm or r["n_cw"] != len(sent):
        return args[:4], 1, 0
    return args[:4], 0, sum(not (ok and p == s) for (p, ok), s in zip(r["payloads"], sent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    jobs = [(r, n, c, q, t) for r, arms in ARMS.items() for n in arms for c in CONDS for q in (HIGH if "6400" in n else CONDS)[c] for t in range(a.first, a.first + a.trials)]
    miss, lost = defaultdict(list), defaultdict(list)
    with ProcessPoolExecutor(a.workers) as ex:
        for k, m, n in ex.map(job, jobs, chunksize=8):
            miss[k].append(m)
            if not m:
                lost[k].append(n / 3)
    print(f"{a.trials} bursts of 3 codewords a cell. Not found % / codewords lost of those found %, by CNR")
    for radio, arms in ARMS.items():
        for c in CONDS:
            print(f"\n{radio}, {c}")
            for n in arms:
                cn = (HIGH if "6400" in n else CONDS)[c]
                print(f"  {n:10}" + "  ".join(f"{q:>3}: {100 * np.mean(miss[radio, n, c, q]):3.0f}/{100 * np.mean(lost[radio, n, c, q] or [1]):3.0f}" for q in cn))


if __name__ == "__main__":
    main()
