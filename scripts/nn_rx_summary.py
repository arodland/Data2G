"""Per channel, mode and arm: SNR (dB) where the decoded fraction first reaches 50% and 90% (linear interpolation
on the 1 dB grid; '-' = never), and codewords decoded over the whole grid. From nn_rx_decode's decode.pkl."""
import pickle
import sys

import numpy as np


def cross(snr, frac, level):
    for i in range(len(snr)):
        if frac[i] >= level:
            if i == 0:
                return snr[0]
            return snr[i - 1] + (level - frac[i - 1]) / (frac[i] - frac[i - 1]) * (snr[i] - snr[i - 1])
    return None


for d in sys.argv[1:]:
    z = pickle.load(open(f"{d}/decode.pkl", "rb"))
    tab, sent = z["tab"], z["sent"]
    for mode in sorted({k[0] for k in sent}):
        keys = sorted(k for k in sent if k[0] == mode)
        snr = np.array([k[1] for k in keys])
        arms = sorted({a for k in keys for a in tab.get(k, {})}, key=lambda s: (s != "lmmse", s != "lmmse+dd", s))
        cells = []
        for a in arms:
            got = np.array([tab.get(k, {}).get(a, 0) for k in keys])
            frac = got / np.array([sent[k] for k in keys])
            c50, c90 = cross(snr, frac, 0.5), cross(snr, frac, 0.9)
            f = lambda v: "   -" if v is None else f"{v:4.1f}"  # noqa: E731
            cells.append(f"{a} {f(c50)}/{f(c90)} {got.sum():5d}")
        print(f"{d.split('dec_')[-1]:10s} {mode.split('-')[1]:5s} | " + " | ".join(cells))
