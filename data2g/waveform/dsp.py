"""Sample-level DSP at the ends of the chain (native: core/waveform/dsp).

- to_baseband: real audio -> complex baseband, the first step of the OFDM
  receivers (modem, receiver's StreamDetector feed); cpm reads real audio.
- freq_correct: remove a CFO from baseband.
- tx_condition: envelope clip and filter, the last TX step (modem's OFDM
  bursts, cpm.bandpass).
- analytic: the TX side's analytic signal, in overlap-save blocks.
- limiter_gain: arq.phy.full_scale's smooth look-ahead limiter.
- papr_db: envelope peak-to-average, for tests and studies.
- envelope (TX: analytic's), active_power (exact): Python only, for the
  channel simulator (hfchannel's SNRs) and arq/phy.peak_db (frozen into
  generated tables).
"""

from math import gcd
from typing import Sequence

import numpy as np
from scipy import ndimage, signal

from ..config import (ANALYTIC_MARGIN, ANALYTIC_MIN, ANALYTIC_SEG, CLIP_OVERSHOOT, FS, FCENTER, TX_BANDPASS, TX_FILTER_TAPS,
                      TX_LIMITER_HALF, TX_LIMITER_TARGET)

# The heterodyne is exactly periodic: FCENTER/FS reduces to 3/16, so
# there are only 16 distinct phasors, and `n` never has to reach exp()
# at all.
#
# This is the same range-reduction argument as in ofdm.py but it matters
# far more here, because `n` runs over a whole recording rather than one
# symbol. Measured over an SSTVAE mode C transmission (760k samples), the old
# form reached |theta| = 895,000 rad -- where one ulp is 1.16e-10 --
# and accumulated 1.47e-10 rad of phase error, ~5000x the error in the
# OFDM matrices. Still nothing on air (1e-10 rad is 6e-9 degrees), but
# it was the largest numerical defect in the receiver and the one most
# exposed to differences between platforms' sin/cos.
#
# Derived from the config rather than hardcoded as 3/16, so a change to
# FCENTER or FS stays correct instead of silently producing a table for
# the wrong frequency.
_HET_G = gcd(FCENTER, FS)
_HET_PERIOD = FS // _HET_G  # 16
_HET_STEP = FCENTER // _HET_G  # 3
# k/period is exact for a power-of-two period, so these 16 values are as
# accurate as exp() can be.
_HET_TABLE = np.exp(-2j * np.pi * np.arange(_HET_PERIOD) / _HET_PERIOD)


def to_baseband(x: np.ndarray, n0: int = 0) -> np.ndarray:
    """Real passband -> complex baseband (pure heterodyne by FCENTER).

    Deliberately unfiltered: any FIR long enough to be selective smears
    beyond the 32-sample cyclic prefix and causes ISI, while the
    160-sample demod correlation already nulls the -f-FCENTER heterodyne
    image exactly (all image spacings are carrier-spacing multiples) and
    provides per-carrier noise selectivity. Sync filters its own copy.
    """
    n = np.arange(n0, n0 + len(x))  # `n0`: x's first sample's index in a stream, so chunks share one phase
    return x.astype(np.float64) * _HET_TABLE[(_HET_STEP * n) % _HET_PERIOD]


def wrap_cycles(cycles: np.ndarray) -> np.ndarray:
    """Fractional part of a phase expressed in cycles, in [0, 1).

    For arbitrary (non-integer) frequencies the product cannot be made
    exact the way the integer cases above can, but reducing it before it
    reaches exp() still removes the large-argument error entirely and
    leaves only the rounding already present in the product itself.
    """
    return cycles - np.floor(cycles)


def freq_correct(z: np.ndarray, f_hz: float) -> np.ndarray:
    n = np.arange(len(z))
    return z * np.exp(-2j * np.pi * wrap_cycles(f_hz * n / FS))


def tx_condition(
    x: np.ndarray,
    clip_headroom_db: float,
    overshoot: Sequence[float] = CLIP_OVERSHOOT,
    active: slice = slice(None),
    bandpass: tuple[float, float] = TX_BANDPASS,
    project=None,
    closing: Sequence[float] = (),
    by_input: bool = False,
    power_ref: float | None = None,
) -> np.ndarray:
    """Envelope clip-and-filter for PAPR (PEP) control.

    SSB transmitters are limited by envelope peak power, so clipping acts
    on the analytic-signal magnitude, not raw samples. Iterated because
    the bandpass regrows peaks after each clip. Returns unit-RMS floats.

    `overshoot` is one factor per pass -- its length *is* the pass count,
    so there is no separate `iterations` to disagree with it. A factor
    above 1 clips past the threshold on that pass so the next filter
    regrows back toward it rather than above it (CESSB's "more than
    clipping"), applied as `scale ** k` because the additive form
    inverts the envelope where this clipper bites hardest. The factors
    are SSTVAE's, measured there (its config.CLIP_OVERSHOOT): the pass
    count, not the overshoot, is most of the gain.

    `project`: active constellation extension (modem.ace_projector): after
    each pass, the data cells go back into their allowed regions; then the
    `closing` passes (overshoot per pass) clip and filter again, so the
    peak holds.

    Returns unit RMS (over `active`); with `by_input`, scaled by the input's
    RMS instead, so the clip threshold lands at sqrt(2) * 10^(headroom/20)
    whatever the burst (clip_level): HF's full_scale sets its gain from that
    before the burst is built (streaming TX, #412). The output then sits
    under unit RMS by what the clipper and filter remove (16qam-r1/2: 2.5 dB).
    `power_ref`: overrides the measured input active power (used by baseband
    ACE, #565, so the closing passes clip at the unshaped burst's threshold).
    """
    # Data2G: power (and the final level) over `active` only, so the
    # lead-in/out silence does not pull the threshold down. SSTVAE uses
    # the whole signal, which a 30-95 s transmission never notices and a
    # one-frame burst does (measured 11.1 dB SDR at 1 frame vs 13.0 at 60).
    power = float(power_ref) if power_ref is not None else float(np.mean(x[active] ** 2))
    if power == 0:
        return x
    # mean envelope power is 2x mean real power
    thresh = np.sqrt(2 * power) * 10 ** (clip_headroom_db / 20)
    taps = signal.firwin(TX_FILTER_TAPS, bandpass, fs=FS, pass_zero=False)
    for i, k in enumerate(list(overshoot) + list(closing) if project else overshoot):
        z = analytic(x)
        mag = np.abs(z)
        scale = np.minimum(1.0, thresh / np.maximum(mag, 1e-12))
        if k != 1.0:
            scale = scale**k
        x = np.real(z * scale)
        x = np.convolve(x, taps, mode="same")
        if project and i < len(overshoot):
            x = project(x)
    return x / np.sqrt(power if by_input else np.mean(x[active] ** 2))


def clip_level(clip_headroom_db: float) -> float:
    """tx_condition(by_input=True)'s clip threshold: an envelope level, in its output's units."""
    return float(np.sqrt(2) * 10 ** (clip_headroom_db / 20))


def analytic(x: np.ndarray) -> np.ndarray:
    """Real audio's analytic signal for the TX chain: scipy.signal.hilbert
    below ANALYTIC_MIN samples, else in overlap-save blocks (ANALYTIC_SEG)."""
    n = len(x)
    if n < ANALYTIC_MIN:
        return signal.hilbert(x)
    keep = ANALYTIC_SEG - 2 * ANALYTIC_MARGIN
    nb = -(-n // keep)
    p = np.zeros(nb * keep + 2 * ANALYTIC_MARGIN)
    p[ANALYTIC_MARGIN:ANALYTIC_MARGIN + n] = x
    idx = np.arange(nb)[:, None] * keep + np.arange(ANALYTIC_SEG)
    z = signal.hilbert(p[idx], axis=1)[:, ANALYTIC_MARGIN:ANALYTIC_MARGIN + keep]
    return z.reshape(-1)[:n]


def envelope(x: np.ndarray) -> np.ndarray:
    """Real passband audio's envelope as the TX chain sees it, |analytic(x)|."""
    return np.abs(analytic(x))


def limiter_gain(env: np.ndarray, half: int = TX_LIMITER_HALF, target: float = TX_LIMITER_TARGET) -> np.ndarray:
    """arq.phy.full_scale's limiter: a smooth gain that holds an envelope at `target`. The dip a sample
    needs, 1 - min(1, target / env), as a running max over +-2 `half`, then two +-`half` boxcars (edges
    held: scipy.ndimage's "nearest"). Each boxcar window lies inside the max's window at the sample, so
    the gain is never above what the sample needs. Where nothing is over the target: exactly 1."""
    d = 1.0 - np.minimum(1.0, target / np.maximum(env, 1e-12))
    d = ndimage.maximum_filter1d(d, 4 * half + 1, mode="nearest")
    d = ndimage.uniform_filter1d(d, 2 * half + 1, mode="nearest")
    d = ndimage.uniform_filter1d(d, 2 * half + 1, mode="nearest")
    return 1.0 - d


def active_power(x: np.ndarray) -> float:
    """Mean power over the active portion (envelope above 10% of the
    overall RMS), so lead-in/out silence doesn't skew it."""
    env = np.abs(signal.hilbert(x))  # exact: the channel simulator's SNRs
    active = env > 0.1 * np.sqrt(np.mean(x**2))
    return float(np.mean(x[active] ** 2) if active.any() else np.mean(x**2))


def papr_db(x: np.ndarray) -> float:
    """Envelope (PEP) peak-to-average power ratio in dB."""
    env2 = np.abs(signal.hilbert(x)) ** 2
    return 10 * np.log10(np.max(env2) / np.mean(env2))
