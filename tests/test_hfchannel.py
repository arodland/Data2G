"""data2g.hfchannel: the fading simulator's Doppler spread."""

import numpy as np
import pytest
from scipy import signal

from data2g.config import FS
from data2g.hfchannel import FADING_PRESETS, _gaussian_taps, fading


@pytest.mark.parametrize("spread", [0.1, 1.0, 2.0])
def test_gaussian_taps_match_f1487_spread(spread):
    """F.1487 defines the frequency spread as 2 sigma of a Gaussian
    Doppler spectrum. The SSTVAE generator this replaced read 3.0 Hz
    at a 2 Hz setting."""
    g = _gaussian_taps(int(FS * 600 / spread), spread, np.random.default_rng(1))[::40]
    P = np.abs(np.fft.fft(g)) ** 2
    f = np.fft.fftfreq(len(g), 40 / FS)
    two_sigma = 2 * np.sqrt(np.sum(P * f**2) / np.sum(P))
    assert abs(two_sigma / spread - 1) < 0.05
    assert abs(np.mean(np.abs(g) ** 2) - 1) < 0.1  # unit power in expectation only


@pytest.mark.parametrize("name, doppler, delay_ms", [("mpa", 0.25, 2.0), ("mpl", 0.3, 3.5)])
def test_onair_presets_render(name, doppler, delay_ms):
    """The on-air presets, through fading() itself: the second path at the
    intended delay, and the fade at the intended Doppler (2 sigma)."""
    p = FADING_PRESETS[name]
    assert (p.doppler_hz, p.delay_ms) == (doppler, delay_ms)
    rng = np.random.default_rng(3)
    # delay: per-second cross-correlation power of white noise against its faded copy
    x = rng.normal(size=FS * 60)
    zx, zy = signal.hilbert(x), signal.hilbert(fading(x, name, seed=4))
    lags = np.arange(64)
    pw = [np.sum(np.abs((zy[k:] * np.conj(zx[:len(zx) - k]))[:FS * 59].reshape(59, FS).sum(1)) ** 2) for k in lags]
    assert set(np.argsort(pw)[-2:]) == {0, round(delay_ms * 1e-3 * FS)}
    # Doppler: a 1500 Hz tone's complex gain, its spectrum's 2 sigma
    t = np.arange(int(FS * 600 / doppler))
    g = (signal.hilbert(fading(np.cos(2 * np.pi * 1500 * t / FS), name, seed=5)) * np.exp(-2j * np.pi * 1500 * t / FS))[::40]
    P = np.abs(np.fft.fft(g)) ** 2
    f = np.fft.fftfreq(len(g), 40 / FS)
    m = np.abs(f) < 5  # the fade, not the Hilbert transform's edge leakage
    assert abs(2 * np.sqrt(np.sum((P * f**2)[m]) / np.sum(P[m])) / doppler - 1) < 0.1


def _ray_powers(x, y, lags):
    """Per-second cross-correlation power of x against its faded copy y at each lag."""
    zx, zy = signal.hilbert(x), signal.hilbert(y)
    n = len(x) // FS - 1
    return np.array([np.sum(np.abs((zy[k:] * np.conj(zx[:len(zx) - k]))[:FS * n].reshape(n, FS).sum(1)) ** 2)
                     for k in lags])


def test_four_ray_presets_render():
    """mpd4 through fading(): power at the four rays' delays (0, 0.5, 4, 4.5 ms), each X
    ray about 3 dB under its O ray, and through phy_session.ContinuousChannel the same rays."""
    import sys
    from pathlib import Path

    from data2g.hfchannel import RAY_PRESETS

    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import phy_session as PS

    rays = RAY_PRESETS["mpd4"].rays
    assert [r[0] for r in rays] == [0, 0.5, 4, 4.5]
    want = [round(r[0] * 1e-3 * FS) for r in rays]  # 0, 4, 32, 36 samples at HF's 8 kHz
    x = np.random.default_rng(3).normal(size=FS * 120)
    lags = np.arange(want[-1] + 12)
    ch = PS.ContinuousChannel("mpd4", 60.0, seed=6, horizon=130)
    pad = int(PS.PAD_S * FS)
    for y in (fading(x, "mpd4", seed=4), _derotate(ch.apply(x, 0.0)[pad:pad + len(x)], PS.CFO_HZ)):
        pw = _ray_powers(x, y, lags)
        assert set(np.argsort(pw)[-4:]) == set(want)
        o, xr = pw[want[::2]].sum(), pw[want[1::2]].sum()
        assert 1.2 < o / xr < 3.5  # 3 dB in expectation; ~240 fades each


def _derotate(y, cfo):
    """ContinuousChannel's CFO undone."""
    z = signal.hilbert(y) * np.exp(-2j * np.pi * cfo * np.arange(len(y)) / FS)
    return np.real(z)


@pytest.mark.parametrize("preset", ["mpg", "mpd"])
def test_fading_window_makes_the_fade_independent_of_length(preset):
    """With window_s, a longer signal gets the same taps at the same times, so a
    seeded study stays paired when a burst grows; without it the fade is redrawn."""
    x = np.random.default_rng(5).normal(size=3 * FS)  # unit power
    longer = np.concatenate([x, np.zeros(FS // 3)])
    mid = slice(FS // 2, -FS // 2)  # the analytic signal (an FFT over the whole input) differs near the ends

    def rms_diff(**k):
        return np.sqrt(np.mean((fading(longer, preset, seed=7, **k)[: len(x)] - fading(x, preset, seed=7, **k))[mid] ** 2))

    assert rms_diff(window_s=8.0) < 0.01  # measured 0.0015 (mpg)
    assert rms_diff() > 0.3  # measured 0.60 (mpg): redrawn
