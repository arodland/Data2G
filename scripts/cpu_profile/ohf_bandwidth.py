"""Occupied bandwidth of a recording of what a daemon sent (ohf_realtime.py with RT_KEEP=1: a_sent.s16, 8 kHz): 99% of the power, and
where the averaged spectrum (Welch, 3.9 Hz bins, Hann) is last within 26 dB of its peak.    python ohf_bandwidth.py <a_sent.s16> ..."""
import sys

import numpy as np
from scipy import signal

for f in sys.argv[1:]:
    x = np.fromfile(f, np.int16).astype(float)
    env = np.convolve(np.abs(x), np.ones(400) / 400, "same") > 100
    e = np.flatnonzero(np.diff(np.r_[0, env.astype(int), 0]))
    P = np.zeros(1025)
    for i, j in zip(e[::2], e[1::2]):
        if j - i > 8000:  # bursts, without their ramps
            fr, p = signal.welch(x[i + 600:j - 600], 8000, "hann", 2048)
            P += p * (j - i)
    c = np.cumsum(P) / P.sum()
    lo, hi = np.interp([0.005, 0.995], c, fr)
    on = fr[10 * np.log10(P / P.max() + 1e-30) > -26]
    print(f"{f}: 99% {hi - lo:.0f} Hz ({lo:.0f}..{hi:.0f}), -26 dB {on[-1] - on[0]:.0f} Hz ({on[0]:.0f}..{on[-1]:.0f})")
