"""The Hand's two forms (hand.NARROW and hand.WIDE, #505) as shipped: their
reach, strong neighbours, false Hands and decode time.

    python tools/with_native.py scripts/hand_form_study.py alone --out runs/hand_forms.csv
    python tools/with_native.py scripts/hand_form_study.py crowd
    python tools/with_native.py scripts/hand_form_study.py false --trials 10000
    python tools/with_native.py scripts/hand_form_study.py time

hand.tx_audio through hfchannel into the C++ decoder a station runs. A Hand lands within
0.2 s and 3 Hz of its slot, 10 ppm, in a random channel of its form; SNR is
average power in 2500 Hz. Trial k has the same seed at every SNR and in both
forms. `crowd`: channel 4 between Hands 5 to 20 dB stronger in 2 and 6, each with
its own timing, offset and fading. `false`: channels of noise alone that gave a
Hand. `time`: a whole round (every channel, the Hands at 0 dB) on one thread.

Found: docs/hand-burst.md, "WIDE Hands".
"""

from data2g import threads

threads.limit(1)

import argparse  # noqa: E402
import csv  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import data2g_native  # noqa: E402  (with_native.py puts it on the path)
import numpy as np  # noqa: E402

import data2g  # noqa: E402
from data2g import hand, hfchannel  # noqa: E402
from data2g.config import FS  # noqa: E402

SEED, TAG = 505000, 90
FORMS = {"narrow": hand.NARROW, "wide": hand.WIDE}
CHANS = {"awgn": range(-23, -13), "mpg": range(-21, -5), "mpp": range(-21, -5), "mpd": range(-21, -5), "nvis-d": range(-21, -5),
         "lowlat-d": range(-19, 16), "hilat-m": range(-19, 16), "hilat-d": range(-15, 16)}
CROWD = {"mpp": range(-20, 7, 2), "hilat-m": range(-20, 7, 2)}


def decode(y: np.ndarray, channels: list[int], form) -> list:
    return data2g_native.hand.decode_window(y, TAG, channels, hand.SEARCH_SAMPLES, wide=form is hand.WIDE)


def arrive(form, payload: int, c: int, chan: str, rng, seed: int) -> np.ndarray:
    """One Hand as net control hears it, noiseless, unit power while on; the slot starts at hand.SEARCH_SAMPLES."""
    x = hand.tx_audio(TAG, payload, c, float(rng.uniform(-3, 3)), form)
    at = hand.SEARCH_SAMPLES + int(rng.integers(-FS // 5, FS // 5))
    y = np.zeros(hand.WINDOW_SAMPLES)
    y[at:at + len(x)] = x / np.sqrt(np.mean(x ** 2))
    return hfchannel.apply_channel(y, None, 0.0, 10.0, None if chan == "awgn" else hfchannel.ITU_PRESETS.get(chan, chan), seed=seed)[:len(y)]


def trial(a):
    name, chan, k, snrs, near = a
    form, rng = FORMS[name], np.random.default_rng([SEED, k])
    payload, c = int(rng.integers(0, 2 ** 63)), 4 if near is not None else int(rng.random() * form.n_channels)
    y = arrive(form, payload, c, chan, rng, SEED + 10 * k)
    for i, other in ((1, 2), (2, 6)) if near is not None else ():
        y = y + 10 ** (near / 20) * arrive(form, int(rng.integers(0, 2 ** 63)), other, chan, rng, SEED + 10 * k + i)
    w = np.random.default_rng([SEED, k, 1]).normal(0, np.sqrt(FS / 2 / 2500), len(y))  # 0 dB in 2500 Hz
    return name, chan, near, [int(all(r["payload"] != payload for r in decode(y + w * 10 ** (-s / 20), [c], form))) for s in snrs]


def crossing(p: dict, target: float) -> str:
    s = sorted(p)
    for lo, hi in reversed(list(zip(s, s[1:]))):
        if p[lo] >= target > p[hi]:
            return f"{lo + (hi - lo) * (p[lo] - target) / (p[lo] - p[hi]):.1f}"
    return f"never ({min(p.values()):.0%})"


def reach(a):
    chans = CHANS if a.what == "alone" else CROWD
    jobs = [(f, c, k, list(s), near) for near in ((None,) if a.what == "alone" else (5.0, 10.0, 15.0, 20.0))
            for c, s in chans.items() for f in FORMS for k in range(a.trials)]
    acc = defaultdict(list)
    with Pool(a.jobs) as pool:
        for f, c, near, out in pool.imap_unordered(trial, jobs, 4):
            acc[near, f, c].append(out)
    fail = {key: dict(zip(chans[key[2]], np.mean(v, axis=0))) for key, v in acc.items()}
    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(("near", "form", "channel", "snr", "trials", "fail"))
            w.writerows((*key, s, a.trials, p) for key, ps in sorted(fail.items(), key=str) for s, p in ps.items())
    print("10% failure, dB: " + " / ".join(chans))
    for near, f in dict.fromkeys(key[:2] for key in fail):
        print(f"  {f:7s}" + ("" if near is None else f" {near:+.0f} dB") + "  " + " / ".join(crossing(fail[near, f, c], 0.1) for c in chans))


def false_trial(a):
    name, k = a
    y = np.random.default_rng([SEED, k, 2]).normal(size=hand.WINDOW_SAMPLES)
    form = FORMS[name]
    return name, form.n_channels, len(decode(y, list(range(form.n_channels)), form))


def false(a):
    n, got = defaultdict(int), defaultdict(int)
    jobs = [(f, k) for f, form in FORMS.items() for k in range(a.trials // form.n_channels)]
    with Pool(a.jobs) as pool:
        for f, channels, hands in pool.imap_unordered(false_trial, jobs, 2):
            n[f] += channels
            got[f] += hands
    for f in FORMS:
        print(f"{f}: {got[f]} false Hands in {n[f]} empty channels")


def timing(_):
    for f, form in FORMS.items():
        rng = np.random.default_rng(SEED)
        y = sum(arrive(form, int(rng.integers(0, 2 ** 63)), c, "awgn", rng, c) for c in range(form.n_channels))
        y = y + rng.normal(0, np.sqrt(FS / 2 / 2500), len(y))
        noise = rng.normal(size=len(y))
        for what, x in (("all answer", y), ("none does", noise)):
            best = np.inf
            for _ in range(5):
                t = time.perf_counter()
                got = decode(x, list(range(form.n_channels)), form)
                best = min(best, time.perf_counter() - t)
            print(f"{f}: {form.n_channels} channels, {what}: {best * 1000:.0f} ms, {len(got)} Hands")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("alone", "crowd", "false", "time"))
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out")
    a = ap.parse_args()
    print(data2g.__file__, flush=True)
    dict(alone=reach, crowd=reach, false=false, time=timing)[a.what](a)


if __name__ == "__main__":
    main()
