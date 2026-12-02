"""waveform.dsp.analytic: the TX chain's blocked analytic signal (config.ANALYTIC_*)."""

import numpy as np
from scipy import signal

from data2g import config
from data2g.waveform import dsp


def _tx_like(n: int, seed: int = 1) -> np.ndarray:
    """Band-limited noise inside a TX bandpass, as tx_condition sees after its first filter."""
    x = np.random.default_rng(seed).standard_normal(n)
    return np.convolve(x, signal.firwin(config.TX_FILTER_TAPS, config.TX_BANDPASS, fs=config.FS, pass_zero=False), "same")


def test_short_is_scipy():
    x = _tx_like(config.ANALYTIC_MIN - 1)
    np.testing.assert_array_equal(dsp.analytic(x), signal.hilbert(x))


def test_long_close_to_scipy():
    x = _tx_like(10 * config.ANALYTIC_SEG + 123)
    z, ref = dsp.analytic(x), signal.hilbert(x)
    np.testing.assert_allclose(z.real, x, atol=1e-12)  # the real part is the signal
    err = np.mean(np.abs(z - ref) ** 2) / np.mean(np.abs(ref) ** 2)
    # measured -52 dB on this noise; through tx_audio the burst moves only -74..-90 dB (clipping reads peaks)
    assert 10 * np.log10(err) < -45


def test_blocks_are_local():
    """A sample's value depends only on input within its block and margin, so a burst can be built in pieces."""
    n, keep = 6 * config.ANALYTIC_SEG, config.ANALYTIC_SEG - 2 * config.ANALYTIC_MARGIN
    x = _tx_like(n)
    y = x.copy()
    y[4 * keep:] += 1.0  # change everything from block 4 on
    a, b = dsp.analytic(x), dsp.analytic(y)
    cut = 4 * keep - config.ANALYTIC_MARGIN  # blocks before 4 read up to here
    np.testing.assert_array_equal(a[:3 * keep], b[:3 * keep])
    assert not np.array_equal(a[cut:], b[cut:])
