"""Transmit pulse shaping (Yadav et al. 2019, "modified raised cosine power" pulse, MRCP) checked against
the paper's own numbers, then charged for what the paper leaves out.

    .venv/bin/python -m scripts.pulse_shape_study        (from the repo root)

paper: eq. 7's ICI at offset 0.1, in real dB and in 10 ln (which is what the paper's figures print).
time:  the pulse's length, and what is left if symbols still follow each other every T (the paper's rate).
papr:  99.9% per-symbol PAPR of w48 16-QAM, rectangular against shaped symbols.
taper: raised-cosine symbol edges (overlap-add, inside the cyclic prefix) through this branch's ACE and clipper.
"""

from data2g import threads

threads.limit(2)

import numpy as np  # noqa: E402

from data2g import constellation, modem  # noqa: E402
from data2g.config import FS, M, NCP, NSYM, SUBMODES  # noqa: E402
from data2g.waveform import dsp, ofdm  # noqa: E402

A, N_POW, ALPHA = 1.0, 2, 0.5  # the paper's a, n, alpha

PULSES = {  # P(f), f in carrier spacings (1/T): eqs. 3-6
    "rect": lambda f: np.sinc(f),
    "SP": lambda f: np.sinc(f) ** N_POW,
    "ISP": lambda f: np.exp(-A * f**2) * np.sinc(f) ** N_POW,
    "MRCP": lambda f: np.exp(-A * f**2) * (np.sinc(f) * np.cos(np.pi * ALPHA * f) / (1 + (2 * ALPHA * f) ** 2)) ** N_POW,
}


def ici(P, eps, n=64, m=0):
    k = np.arange(n)
    return float(np.sum(np.abs(P(k[k != m] - m + eps)) ** 2))


def time_pulse(P, os=32, span=16):
    """p(t) over `span` T at `os` samples per T, peak 1."""
    n = span * os
    if P is PULSES["rect"]:  # exactly: its spectrum falls too slowly to sample
        return (np.abs(np.arange(n) - n // 2 + 0.5) < os / 2).astype(float)
    p = np.fft.fftshift(np.fft.ifft(P(np.fft.fftfreq(n, 1 / os)))).real
    return p / p.max()


def paper():
    print("ICI at offset 0.1, 64 carriers (paper, fig. 6 text: MRCP -226.47, ISP -109.41, SP -95.36 'dB')")
    for name, P in PULSES.items():
        e, c = ici(P, 0.1), ici(P, 0.1, m=32)
        print(f"  {name:5s} edge carrier 10log10 {10*np.log10(e):7.2f} dB, 10ln {10*np.log(e):8.2f}, 20ln {20*np.log(e):8.2f}"
              f" | middle carrier SIR {10*np.log10(P(0.1)**2/c):6.2f} dB")


def timing():
    os = 32
    print("pulse length, and signal to inter-symbol interference with symbols every T (integrator over the pulse)")
    for name, P in PULSES.items():
        p = time_pulse(P, os)
        t = (np.arange(len(p)) - len(p) // 2) / os
        c = np.cumsum(p**2) / np.sum(p**2)
        width = t[np.searchsorted(c, 0.9995)] - t[np.searchsorted(c, 0.0005)]
        # neighbours s T away, every carrier, seen by carrier 0's correlator over the pulse's own length
        support = np.abs(t) <= width / 2
        isi = 0.0
        for s in range(-3, 4):
            if s:
                q = np.roll(p, s * os) * support
                isi += sum(np.abs(np.sum(q * np.exp(2j * np.pi * k * t))) ** 2 for k in range(-24, 24))
        own = np.abs(np.sum(p * support)) ** 2
        # peak-power-limited: the energy a pulse carries against a flat one of the same length
        fill = np.mean(p[support] ** 2)
        print(f"  {name:5s} 99.9% energy in {width:4.2f} T; SIR at rate 1/T {10*np.log10(own/max(isi, 1e-12 * own)):6.2f} dB; "
              f"mean/peak power of the pulse itself {10*np.log10(fill):5.2f} dB")


def papr(n_sym=20000):
    rng = np.random.default_rng(1)
    nc, os = 48, 256
    print(f"PAPR, {nc} carriers, {n_sym} isolated 16-QAM symbols, 99.9%")
    X = constellation.load("gray-qam16")[rng.integers(0, 16, (n_sym, nc))]
    for name, P in PULSES.items():
        p = time_pulse(P, os)
        t = (np.arange(len(p)) - len(p) // 2) / os
        c = np.cumsum(p**2) / np.sum(p**2)
        s = slice(np.searchsorted(c, 0.0005), np.searchsorted(c, 0.9995))
        x = np.concatenate([np.abs((Xb @ np.exp(2j * np.pi * np.outer(np.arange(nc) - nc / 2, t[s]))) * p[s]) ** 2
                            for Xb in np.array_split(X, 20)])
        r = 10 * np.log10(x.max(axis=1) / x.mean(axis=1))
        print(f"  {name:5s} {np.quantile(r, 0.999):5.2f} dB (median {np.median(r):.2f})")
    z = -np.log(1 - (1 - 1e-3) ** (1 / 64))
    print(f"  the paper's own eq. 14 at 64 carriers, 1e-3: {10*np.log10(z):.2f} dB (its fig. 9: 1.82 to 3.08 dB)")


def taper(n_sym=6000):
    print("symbol-edge taper through ACE + clip (w samples of the 32-sample prefix): SDR and burst peak")
    for mode in ("w48-16qam-r3/4", "w48-64l-r3/4"):
        spec = SUBMODES[mode]
        b = ofdm.band(spec.band)
        pts = constellation.load(spec.constellation)
        idx = np.random.default_rng(2).integers(0, len(pts), (n_sym, b.nc))
        X = pts[idx]
        Xc = modem.bb_ace_shape(X, constellation.ace_dirs(spec.constellation)[idx], b, spec.headroom,
                                constellation.bits_per_symbol(pts))
        for w in (0, 8, 16, 24):
            up = 0.5 - 0.5 * np.cos(np.pi * (np.arange(w) + 0.5) / w) if w else np.zeros(0)
            nn = np.arange(-NCP, M + w)
            E = np.exp(2j * np.pi * np.outer(nn, b.freqs) / FS)
            seg = np.real(Xc @ E.T)
            seg[:, :w] *= up
            seg[:, NSYM:] *= up[::-1]
            x = np.zeros(n_sym * NSYM + w)
            for i in range(n_sym):
                x[i * NSYM:i * NSYM + NSYM + w] += seg[i]
            y = dsp.tx_condition(x, spec.headroom, spec.ace, by_input=True, power_ref=0.5 * b.nc, bandpass=b.spec.tx_bandpass)
            z = dsp.to_baseband(y)
            Y = np.array([b.demod_window(z, i * NSYM + NCP, 0) for i in range(1, n_sym - 1)])
            Xo, D = X[1:-1], constellation.ace_dirs(spec.constellation)[idx[1:-1]]
            g = np.sum(np.conj(Xo) * Y, axis=0) / np.sum(np.abs(Xo) ** 2, axis=0)
            e = Y / g - Xo
            ee = Y / g - constellation.ace_project(Y / g, Xo, D)
            env = np.abs(dsp.analytic(y)) ** 2
            peaks = env[: len(env) // 23040 * 23040].reshape(-1, 23040).max(axis=1)  # per 2.9 s of audio
            p = lambda v: -10 * np.log10(np.mean(np.abs(v) ** 2))  # noqa: E731
            print(f"  {mode} w={w:2d}: SDR {p(e):5.2f} effSDR {p(ee):5.2f} dB, peak/mean {10*np.log10(peaks.mean()/env.mean()):5.2f} dB")


if __name__ == "__main__":
    paper()
    timing()
    papr()
    taper()
