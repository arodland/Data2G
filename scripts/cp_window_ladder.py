"""cp_window_study.py's receive windows end to end: ladder_study's own trial (acquisition, header, control and data
codeword, DD), the same seeds in every arm. Counts failed bursts at each mode's 10% point + --snr, and what the
stock receiver does with 0.5 dB more.

    PYTHONPATH=. .venv/bin/python scripts/cp_window_ladder.py --modes w48-64l-r3/4 --trials 400

2026-12-25, on tx-ace-565 (bfe8f0c), seeds 50000-50399, DD unbudgeted, 5 modes (w48-qpsk-r1/2, w48-16qam-r3/4,
w48-64l-r3/4, n10-16qam-r1/2, n10-64l-r3/4), failed bursts:
  mpg + mpp, at the 10% points (4000 bursts): stock 360, stock with 0.5 dB more 279, mix 317 (fixed 47, broke 4)
  mpd (4 ms: no prefix to spare): the same burst for burst
  awgn, 0.75 dB under the 10% points, as dB (logit between stock and stock + 0.5):
    mix  0.36  0.40  0.68  0.18  0.24
"""

import cp_window_study as W  # first: it caps the threads

import argparse  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import ladder_study as L  # noqa: E402
import numpy as np  # noqa: E402

from data2g import equalizer, modem  # noqa: E402
from data2g.arq import phy, policy  # noqa: E402
from data2g.config import SUBMODES  # noqa: E402
from data2g.waveform import ofdm  # noqa: E402

ARMS = (("base", None, 0.0), ("base+0.5", None, 0.5), ("rx-mix", "mix", 0.0), ("rx-rc", "rc", 0.0))
_receive = modem.receive


def receive(*a, **k):
    """Each reception starts on the stock window; window_shift opens it once the support is known."""
    W._state.update(r=0, kind=_kind[0])
    try:
        return _receive(*a, **k)
    finally:
        W._state.update(r=0, kind=None)


_kind = [None]


def job(t):
    name, chan, snr, seed, kind = t
    _kind[0] = kind
    W._state.update(narrow=SUBMODES[name].band in ("n10", "n4"))
    return L.trial((name, chan, snr, seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", required=True)
    ap.add_argument("--channels", nargs="+", default=["awgn", "mpg", "mpp", "mpd"])
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=50000)
    ap.add_argument("--snr", type=float, default=0.0, help="dB added to the 10%% point")
    a = ap.parse_args()
    import native_subs

    native, why = native_subs.import_native()
    if native is None:
        sys.exit(why)
    native_subs.apply(native_subs.build(native, skip=set(native_subs.PROVIDERS) - {"base", "codes"}))
    ofdm.Band.demod_window, equalizer.window_shift, modem.receive = W.demod_window, W.window_shift, receive
    phy.DD_BUDGET_S = float("inf")
    with Pool(a.jobs) as pool:
        for m in a.modes:
            for c in a.channels:
                snr = policy.MODE_THRESHOLDS[m][W.CHANS.index(c)] + a.snr
                ok = {}
                for arm, kind, d in ARMS:
                    ok[arm] = np.array(pool.map(job, [(m, c, snr + d, a.seed + k, kind) for k in range(a.trials)], chunksize=4))
                b = ok["base"]
                print(f"{m} {c} {snr:g} dB, {a.trials} bursts: " + ", ".join(
                    f"{k} {np.sum(~v)}" + ("" if k == "base" else f" (fixed {np.sum(v & ~b)}, broke {np.sum(~v & b)})")
                    for k, v in ok.items()), flush=True)


if __name__ == "__main__":
    main()
