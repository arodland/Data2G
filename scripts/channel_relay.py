"""A live simulated HF channel between two stations on pipe audio
(--audio-io pipe:IN,OUT), for the user's guide screenshots (docs/releasing.md).

Each direction is read as it arrives, faded on two paths (a Watterson
preset's Doppler and delay, data2g.hfchannel.FADING_PRESETS) and given
white noise, also between bursts so the waterfall shows a floor. The
paths' gains wander as a first-order Gauss-Markov process, not the
preset's Gaussian Doppler spectrum: close enough for a picture, not for
a study (use scripts/phy_session.py's ContinuousChannel there).

    mkfifo a_out a_in b_out b_in
    python -m scripts.channel_relay a_out b_in b_out a_in --snr 15 --fading mpg &
    data2g-gui --mycall W1AW --audio-io pipe:a_in,a_out ...
    data2g-web --mycall K2XYZ --audio-io pipe:b_in,b_out ...
"""

import argparse
import threading

import numpy as np
from scipy.signal import lfilter

from data2g.config import FS, SNR_REF_BW_HZ
from data2g.hfchannel import FADING_PRESETS

BLOCK = 256  # samples, PipeIo::PERIOD
HILBERT_TAPS = 127  # odd; flat to well under 1 dB over 200-3800 Hz at 8 kHz
# Hosts send at full-scale peak (1.0); an OFDM burst's average power is about
# 5 dB below that (DATA2G_PEP_REF_DB=5 in the studies). SNR is against it.
BURST_POWER = 10 ** (-5 / 10)
# The receive level a station would set: peaks well under full scale, so the
# level meter sits in the green and CLIP stays off through a fade's peaks.
RX_GAIN = 10 ** (-14 / 20)


def hilbert_fir(n=HILBERT_TAPS):
    k = np.arange(n) - n // 2
    h = np.where(k % 2, 2 / (np.pi * np.where(k == 0, 1, k)), 0.0)
    return h * np.hamming(n)


def relay(src, dst, snr_db, doppler_hz, delay_ms, seed):
    rng = np.random.default_rng(seed)
    h = hilbert_fir()
    zi = np.zeros(len(h) - 1)
    d_hilb = len(h) // 2
    d_path = int(round(delay_ms * 1e-3 * FS))
    hist = np.zeros(d_hilb + d_path, dtype=complex)  # analytic signal, delayed
    sigma = np.sqrt(BURST_POWER * (FS / 2) / SNR_REF_BW_HZ / 10 ** (snr_db / 10))
    a = np.exp(-2 * np.pi * doppler_hz * BLOCK / FS)  # gain correlation per block
    g = (rng.normal(size=2) + 1j * rng.normal(size=2)) / 2  # two paths, unit total power
    raw = np.zeros(BLOCK + d_hilb)
    with open(src, "rb", buffering=0) as fi, open(dst, "wb", buffering=0) as fo:
        while True:
            buf = b""
            while len(buf) < 4 * BLOCK:
                d = fi.read(4 * BLOCK - len(buf))
                if not d:
                    return
                buf += d
            x = np.frombuffer(buf, dtype=np.float32).astype(float)
            q, zi = lfilter(h, 1.0, x, zi=zi)  # Hilbert of x, d_hilb late
            raw = np.concatenate([raw[BLOCK:], x])
            an = np.concatenate([hist, raw[:BLOCK] + 1j * q])  # aligned analytic signal
            hist = an[-len(hist):]
            g_next = a * g + np.sqrt(1 - a * a) * (rng.normal(size=2) + 1j * rng.normal(size=2)) / 2
            ramp = np.linspace(0, 1, BLOCK, endpoint=False)
            g0, g1 = (g[i] + (g_next[i] - g[i]) * ramp for i in range(2))
            g = g_next
            path0 = an[d_path:d_path + BLOCK]
            path1 = an[:BLOCK]
            y = np.real(g0 * path0 + g1 * path1) + rng.normal(scale=sigma, size=BLOCK)
            fo.write(np.clip(RX_GAIN * y, -1, 1).astype(np.float32).tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a_out")
    ap.add_argument("b_in")
    ap.add_argument("b_out")
    ap.add_argument("a_in")
    ap.add_argument("--snr", type=float, default=15.0, help="dB in 2500 Hz, average power (default 15)")
    ap.add_argument("--fading", default="mpg", choices=sorted(FADING_PRESETS))
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    p = FADING_PRESETS[args.fading]
    ts = [threading.Thread(target=relay, args=(s, d, args.snr, p.doppler_hz, p.delay_ms, args.seed + i))
          for i, (s, d) in enumerate(((args.a_out, args.b_in), (args.b_out, args.a_in)))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


if __name__ == "__main__":
    main()
