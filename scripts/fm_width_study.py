"""How much faster would a wider FM audio band be inside the same RF width? (docs/fm-adaptive.md)

Gaussian OFDM cells at 50 Hz, 300 Hz to TOP, through fmchannel's flat radio at 48 kHz with its audio open to 10 kHz, a TX tilt, the
drive as much as WIDTH allows. Per carrier, signal over noise and distortion after one-tap equalizing; from that a rate: 2 dB
short of capacity, at most 8 or 10 bits a cell at rate 7/8, times the share of the air that f108's cells have. An estimate of what
a well-chosen ladder could reach, not of a mode: f108 itself is the check.

    DATA2G_PROFILE=fm python -m scripts.fm_width_study
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import signal

from data2g import fmchannel as F

FS, M, CP, LO_HZ = 48_000, 960, 96, 300.0
SHARE = 50 * 5 / 6 / 1.1  # data cells/s a carrier: one pilot in six, 2 ms of prefix on 20
GAP_DB, CODE = 2.0, 7 / 8
CNRS = (10, 15, 20, 25, 30, 40)
LIMITS = {"15 kHz, 26 dB down": ("db26", 15_000.0), "16 kHz, 99%": ("obw99", 16_000.0)}
RADIO = F.Radio(path="flat", audio_lo_hz=10.0, audio_hi_hz=10_000.0, peak_dev_hz=None)


def job(args):
    top, tilt, limit, if_hz = args
    rng = np.random.default_rng(6)
    k = np.arange(round(LO_HZ / 50), round(top / 50) + 1)
    n = 60
    X = (rng.normal(size=(n, len(k))) + 1j * rng.normal(size=(n, len(k)))) * (k / k[0]) ** (tilt / 6.02)
    S = np.zeros((n, M // 2 + 1), complex)
    S[:, k] = X
    s = np.fft.irfft(S, M)
    x = np.concatenate([s[:, -CP:], s], 1).ravel()
    x = np.r_[np.zeros(4800), x / x.std(), np.zeros(4800)]
    radio = F.Radio(**{**vars(RADIO), "if_bw_hz": if_hz})
    measure, hz = LIMITS[limit]
    drive, w = F.drive_for_bandwidth(x[np.abs(x) > 0], radio, hz, measure, fs=FS)
    out = []
    for cnr in CNRS:
        y = F.FmChannel("static", radio, cnr, seed=1, duration_s=3.0, drive_dev_hz=drive, fs=FS).apply(x)
        Y = np.fft.rfft(y[4800:4800 + n * (M + CP)].reshape(n, -1)[:, CP // 2:CP // 2 + M], axis=1)[:, k]
        h = (Y * X.conj()).sum(0) / (np.abs(X) ** 2).sum(0)
        snr = np.abs(h) ** 2 * (np.abs(X) ** 2).mean(0) / (np.abs(Y - h * X) ** 2).mean(0)
        b = np.log2(1 + snr / 10 ** (GAP_DB / 10))
        out.append([SHARE * np.minimum(b, c * CODE).sum() / 1000 for c in (8, 10)])
    return args, drive, w, out


def main():
    jobs = [(top, tilt, lim, i) for lim in LIMITS for i in (15_000.0, 20_000.0) for top in (3150, 4500, 5650, 7000, 8000, 9000) for tilt in (3.0, 6.0)]
    with ProcessPoolExecutor(14) as ex:
        rows = list(ex.map(job, jobs))
    print("kbit/s, up to 8 / 10 bits a cell, by CNR in 15 kHz")
    print(f"{'limit':20} {'IF kHz':>6} {'top Hz':>6} {'tilt':>4} {'drive':>5} {'26dB':>5} {'99%':>5}  " + " ".join(f"{c:>11}" for c in CNRS))
    for (top, tilt, lim, i), drive, w, out in rows:
        print(f"{lim:20} {i / 1000:6.0f} {top:6} {tilt:+4.0f} {drive:5.0f} {w['db26'] / 1000:5.1f} {w['obw99'] / 1000:5.1f}  " + " ".join(f"{a:5.1f}/{b:5.1f}" for a, b in out))


if __name__ == "__main__":
    main()
