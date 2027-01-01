"""Does a movable burst's narrow opening reach as far as its data? (issue #677's first gate, docs/fm-adaptive.md)

Whole bursts through data2g.movable on fmchannel, open-squelch hiss before the carrier, clocks up to 100 ppm apart. Nothing is given
to the receiver. Counted apart: bursts not found (or read as another layout), and codewords lost of those found. f55's and f108's slowest
modes go beside them through modem.receive, same seeds, for the opening they have today. --stream: through receiver.Receiver, 0.1 s at a
time after 2 s of hiss, listening for ordinary and movable bursts both, so today's have their header copy to be found by; "false" are locks
elsewhere. --cut: the carrier comes this much after the burst's start (a TX delay too short), at CNR 20.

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

from data2g import codes, config, fmchannel as F, modem, movable as mv, receiver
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


def stream_job(args):
    """(args, not found, codewords lost, false locks)"""
    radio, name, cond, cnr, t, cut = args
    arm = ARMS[radio][name]
    sent, x = burst(arm, radio, t)
    path, mhz = (cond.split("@") + ["146"])[:2]
    lead = 2 * FS
    keyed = lead / FS - KEY_S if cut is None else (lead + config.LEADIN_SAMPLES) / FS + cut
    ch = F.FmChannel(path, radio, cnr, seed=t, duration_s=10.0, carrier_mhz=float(mhz), drive_dev_hz=drive(arm, radio), keyup_s=keyed,
                     ppm=float(np.random.default_rng(t).uniform(-100, 100)))
    y = ch.apply(np.concatenate([np.zeros(lead), x, np.zeros(FS // 2)]))
    ordinary = modem.Accept.of([n for n, s in config.SUBMODES.items() if s.sync_band in ("w", "n10", "f55", "f108")])
    rx = receiver.Receiver(modem.Accept(ordinary.max_cw, movable_s=12.0))
    found, good, false = False, 0, 0
    for i in range(0, len(y), FS // 10):
        for kind, ev in rx.feed(y[i : i + FS // 10]):
            if kind != "burst":
                continue
            h = ev["header"]
            if abs(h["start"] - lead - config.LEADIN_SAMPLES) > FS // 50 or h.get("layout", h["spec"].name) != arm or h["n_cw"] != len(sent):
                false += 1
                continue
            found = True
            if ev["rx"] is not None:
                got = codes.decode_many(arm.spec, ev["rx"]["llr"]) if "layout" in h else list(zip(*(lambda b: (b.payloads, b.crc_ok))(modem.decode_received(ev["rx"]))))
                good = sum(ok and p == s for (p, ok), s in zip(got, sent))
    return args, not found, len(sent) - good, false


def stream(a):
    cuts = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
    jobs = [(r, n, c, q, t, None) for r in ARMS for n in ARMS[r] if "6400" not in n for c in CONDS for q in CONDS[c][1:] for t in range(a.first, a.first + a.trials)]
    if a.cut:
        jobs = [(r, n, "static", 20, t, c) for r in ARMS for n in ARMS[r] if "6400" not in n for c in cuts for t in range(a.first, a.first + a.trials)]
    miss, lost, false = defaultdict(list), defaultdict(list), defaultdict(int)
    with ProcessPoolExecutor(a.workers) as ex:
        for (r, n, c, q, _, cut), m, k, f in ex.map(stream_job, jobs, chunksize=4):
            key = r, c, n, q if cut is None else round(cut * 1000)
            miss[key].append(m)
            lost[key].append(k / 3)
            false[r, c, n] += f
    print(f"{a.trials} bursts of 3 codewords a cell, streamed. Not found % / codewords lost of all sent %, by " + ("ms of the start cut" if a.cut else "CNR"))
    for r, c, n in dict.fromkeys(k[:3] for k in miss):
        print(f"  {r:4} {c:12} {n:6}" + "  ".join(f"{k[3]:>3}: {100 * np.mean(miss[k]):3.0f}/{100 * np.mean(lost[k]):3.0f}" for k in miss if k[:3] == (r, c, n)) + f"   false {false[r, c, n]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--cut", action="store_true", help="with --stream")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    if a.stream:
        return stream(a)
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
