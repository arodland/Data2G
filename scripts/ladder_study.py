"""The whole ladder (OFDM and CPM) on one footing: per mode and channel, the
SNR (2500 Hz, average power of the payload: an OFDM burst's universal front
is left out, as snr_est leaves it out) where the smallest ARQ data burst
(control + one data codeword) fails FAIL of the time, end to end through the receiver
the ARQ uses (head-only search, as the streaming receiver; the burst's
header right; both codewords decoded). CFO +-50 Hz, 10 ppm, random lead.

Trials use common random numbers: trial k has the same seed (payload,
lead, CFO, fading, noise shape) at every SNR, only the noise scaled, so
pass/fail is near monotone in SNR, and two receivers searched from the same
--seed are paired. With a fresh seed per SNR point, a search from another
start took another path through the noise: the same receiver re-measured
-1.6 to +1.2 dB apart on robust rungs (old README, header copy section).

    uv run python scripts/ladder_study.py --fail 0.1 --out runs/ladder_10pct.csv
    uv run python scripts/ladder_study.py --fail 0.01 --out runs/ladder_1pct.csv
"""

import os

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data2g import front, hfchannel
from data2g.arq import phy as PHY
from data2g.arq.modes import MODES, is_cpm, is_single
from data2g.config import FS
from data2g.receiver import receive_any
from data2g.waveform.dsp import active_power

sys.path.insert(0, str(Path(__file__).parent))
import outcome_data as O  # noqa: E402

CHANNELS = ("awgn", "mpg", "mpp", "mpd")
TRIALS = {0.1: 200, 0.01: 400}  # per SNR point: fail <= FAIL of these
# fading channels: this many times as many. An MPG trial is about one static fade, so 200 of them left a 10%
# point about +-1 dB from the fade draws alone (n10-qpsk-r3/4: 16 fails at 9.5 dB, 10 at 11 dB)
FADING_TRIALS = 4
# every trial's fade is drawn over this long (hfchannel.fading window_s), longer than any trial's audio (lead
# <= 1 s, a CPM data burst <= policy.CPM_MAX_S 24 s, 0.5 s tail), so the taps at a given time depend only on
# the seed: a change of burst length moves the burst within the same fade instead of redrawing it
FADING_WINDOW_S = 32.0
LEAD_S = (0.3, 1.0)  # the silence ahead of the burst, drawn per trial
# receive_any searches starts up to here. Past LEAD_S by more than the channel's delay (4 ms on MPD) and the front
# hit's placement error (up to 4 ms): with the limit at LEAD_S's top, a burst drawn in its last ~3 ms was found and
# thrown out, a failure at any SNR (6 of the 16 a 1% point allows on n4-qpsk-r1/5 MPD)
SEARCH_S = 1.1


def trial(args):
    name, chan, snr, seed = args
    rng = np.random.default_rng(seed)
    b = O.burst(name, 2, rng)
    lead = int(rng.uniform(*LEAD_S) * FS)
    tx = PHY.tx_audio(b)
    if is_single(MODES[name]):  # as below; its front is always there
        snr += 10 * np.log10(active_power(tx) / active_power(tx[front.ofdm_samples():]))
    elif not is_cpm(MODES[name]) and PHY.has_front(b):
        # SNR against the payload, as snr_est reads it, not the whole burst: the universal front (#375) sits
        # at the OFDM peak, so on this short burst it carried up to 3.2 dB of the active power (w48-256l-r5/8)
        # and moved every OFDM threshold up by its share with the payload's noise unchanged
        b.front = False
        snr += 10 * np.log10(active_power(tx) / active_power(PHY.tx_audio(b)))
        b.front = True
    x = np.concatenate([np.zeros(lead), tx, np.zeros(FS // 2)])
    y = hfchannel.apply_channel(x, snr_db=snr, freq_offset_hz=float(rng.uniform(-50, 50)), ppm=10,
                                fading_preset=None if chan == "awgn" else chan, seed=seed,
                                fading_window_s=FADING_WINDOW_S)
    try:
        r = receive_any(y, lead=int(SEARCH_S * FS))
    except Exception:  # noqa: BLE001 (a header read past the audio: a miss)
        return False
    if r is None or r["spec"].name != name or r["n_cw"] != 2:
        return False
    rx = PHY.ModemRx(r, {})
    return all(rx.decode(i, s.mask_id, 0, None) == s.payload for i, s in enumerate(b.slots))


def passes(pool, name, chan, snr, fail, seed0=0):
    n_max = TRIALS[fail] * (1 if chan == "awgn" else FADING_TRIALS)
    fails = n = 0
    while n < n_max:
        r = pool.map(trial, [(name, chan, snr, seed0 + n + j) for j in range(100)])
        n += 100
        fails += r.count(False)
        if fails > fail * n_max:
            return False
    return True


def threshold(pool, name, chan, fail, start, seed0=0):
    """Lowest passing SNR to 0.25 dB, searched from `start` in 3 dB steps."""
    ok = lambda snr: passes(pool, name, chan, snr, fail, seed0)  # noqa: E731
    hi = start
    while not ok(hi):
        hi += 3
        if hi > 40:
            return float("nan")
    lo = hi - 3
    while ok(lo):
        hi, lo = lo, lo - 3
        if lo < -30:
            return hi
    while hi - lo > 0.25:
        mid = (hi + lo) / 2
        hi, lo = (mid, lo) if ok(mid) else (hi, mid)
    return hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fail", type=float, choices=sorted(TRIALS), default=0.1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--channels", nargs="+", default=list(CHANNELS))
    ap.add_argument("--start", type=str, default=None, help="a previous run's csv: search from its thresholds")
    ap.add_argument("--seed", type=int, default=0, help="trial k's seed is seed + k at every SNR (paired runs share it)")
    a = ap.parse_args()
    prev = {(r["name"], c): float(r[c]) for r in csv.DictReader(open(a.start)) for c in CHANNELS
            if r.get(c) not in (None, "", "nan")} if a.start else {}
    done = {r["name"]: r for r in csv.DictReader(open(a.out))} if os.path.exists(a.out) else {}
    with Pool(a.jobs) as pool:
        for name in a.modes:
            if name in done:
                continue
            row = dict(name=name)
            for c in a.channels:
                start = prev.get((name, c), O.threshold(name, c) if O.threshold(name, c) < 90 else 0.0) - 2
                row[c] = threshold(pool, name, c, a.fail, round(start * 4) / 4, a.seed)
                print(name, c, row[c], flush=True)
            done[name] = row
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, ["name", *CHANNELS])
                w.writeheader()
                w.writerows(done.values())


if __name__ == "__main__":
    main()
