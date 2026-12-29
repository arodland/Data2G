"""NumPy HF channel simulator: AWGN, Watterson-style fading, frequency
offset, sample-clock error. Operates on real passband audio at FS.

SNR is signal power relative to the noise power falling in
`config.SNR_REF_BW_HZ`.

Simulation only, not on the live path and not ported to native.
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .waveform import dsp
from .config import FS, SNR_REF_BW_HZ


@dataclass(frozen=True)
class FadingPreset:
    name: str
    doppler_hz: float  # two-sided Doppler spread
    delay_ms: float  # second-path delay


FADING_PRESETS = {
    "mpg": FadingPreset("mpg", 0.1, 0.5),  # good
    "mpp": FadingPreset("mpp", 1.0, 2.0),  # poor (CCIR)
    "mpd": FadingPreset("mpd", 2.0, 4.0),  # disturbed
    # NOT a CCIR preset -- measured, 2026-08-28, from four consecutive
    # mode C receptions over a ~4000 km path (wav-samples/). The CCIR
    # three tie Doppler to delay spread, and that path does not: its
    # envelope decorrelation time was 0.86-4.03 s (Doppler 0.05-0.3 Hz
    # by the same estimator, centred ~0.15) while its frequency
    # selectivity matched mpp/mpd's ~2 ms. So it fades an order of
    # magnitude slower than mpp while being just as selective, a
    # combination none of the three can express -- mpg is slow but
    # nearly flat. Slow fading is the harder case for the interleaver,
    # since a fade that outlasts a frame damages latents in correlated
    # blocks rather than sprinkling them. Fade depth here runs
    # 6.4-7.0 dB against the measured 4.8-6.3, so it is if anything
    # slightly pessimistic.
    "mps": FadingPreset("mps", 0.15, 2.0),  # slow + selective (measured)
    # Also measured, Nov 2026: genie channel estimates (known transmitted
    # audio) of 1,508 decoded OFDM bursts between two volunteer nodes,
    # Doppler from the 255 of 1.5 s or longer. The Doppler estimator
    # reads low (0.07/0.16/0.35 Hz on these channels at 0.2/0.3/0.5 Hz
    # true), so the on-air 0.04/0.11/0.31 Hz (p10/50/90) is about
    # 0.15-0.4 Hz true, median 0.25. Two-path delay 0/1.7/3.2 ms (reads
    # ~1.7 for 2 ms, ~3.8 for 4); 13-17% of long bursts sat at 3 ms or
    # more under 1 Hz, where no other preset is. Between mps and mpp in
    # Doppler; survivorship-biased (faster fading decodes less often).
    "mpa": FadingPreset("mpa", 0.25, 2.0),  # on air, typical
    "mpl": FadingPreset("mpl", 0.3, 3.5),  # on air, long delay
}

# ITU-R F.1487 Annex 3 severe profiles (two equal paths, Gaussian Doppler,
# spread = 2 sigma). Kept apart from FADING_PRESETS so the sweeps and
# training mixes that iterate it don't pick them up; for now only
# phy_session.ContinuousChannel resolves them (loss_study cells).
ITU_PRESETS = {
    "nvis-d": FadingPreset("nvis-d", 1.0, 7.0),  # mid-latitude disturbed NVIS
    "lowlat-d": FadingPreset("lowlat-d", 10.0, 6.0),  # low latitude disturbed
    "hilat-m": FadingPreset("hilat-m", 10.0, 3.0),  # high latitude moderate
    "hilat-d": FadingPreset("hilat-d", 30.0, 7.0),  # high latitude disturbed
}


@dataclass(frozen=True)
class RayPreset:
    """Independent Rayleigh rays, each (delay ms, power dB, Gaussian Doppler spread Hz, Doppler shift Hz),
    total power normalized to 1."""
    name: str
    rays: tuple


def _four_ray(name: str, spread: float, mode_ms: float, ox_ms: float, shift: float) -> RayPreset:
    """Four-ray Watterson: two modes `mode_ms` apart, each an O ray and an X ray `ox_ms` later, 3 dB weaker
    and Doppler-shifted the other way (O +shift, X -shift). The O/X split is an assumption within what is
    reported (up to ~0.8 ms O-X group delay; Doppler split unquantified there): see RAY_PRESETS."""
    return RayPreset(name, tuple((m + x, p, spread, sh) for m in (0.0, mode_ms)
                                 for x, p, sh in ((0.0, 0.0, shift), (ox_ms, -3.0, -shift))))


# Four-ray (two path lengths, each with O and X magneto-ionic components) versions of mpa/mpp/mpd/nvis-d. The
# O/X parameters are assumptions, not measurements: O-X differential delay up to ~0.8 ms (ISIS II, Saskatchewan
# thesis; highly variable, NJIT transionospheric), here 0.25 ms on the mpa/mpp-like paths, 0.5 ms on mpd and
# 0.8 ms on NVIS; X 3 dB below O; opposite Doppler shifts of 0.05-0.25 Hz. Rays are delayed by whole samples
# (0.25 ms = 2). Kept apart from FADING_PRESETS, as ITU_PRESETS are.
RAY_PRESETS = {
    "mpa4": _four_ray("mpa4", 0.25, 2.0, 0.25, 0.05),
    "mpp4": _four_ray("mpp4", 1.0, 2.0, 0.25, 0.1),
    "mpd4": _four_ray("mpd4", 2.0, 4.0, 0.5, 0.25),
    "nvis4": _four_ray("nvis4", 1.0, 7.0, 0.8, 0.25),
}


def rays_fading(x: np.ndarray, preset: RayPreset, seed: int = 0, taps: str = "gaussian") -> np.ndarray:
    """fading() for a RayPreset: each ray its own tap, in the preset's order."""
    rng = np.random.default_rng(seed)
    z = _analytic(x)
    out = np.zeros_like(z)
    t = np.arange(len(z)) / FS
    tot = 0.0
    for d_ms, p_db, spread, shift in preset.rays:
        n = int(round(d_ms * 1e-3 * FS))
        g = _TAPS[taps](len(z), spread, rng) * np.exp(2j * np.pi * shift * t) * 10 ** (p_db / 20)
        out += np.concatenate([np.zeros(n, dtype=complex), z[: len(z) - n]]) * g
        tot += 10 ** (p_db / 10)
    return np.real(out / np.sqrt(tot))


def _analytic(x: np.ndarray) -> np.ndarray:
    return signal.hilbert(x)


def freq_shift(x: np.ndarray, df_hz: float) -> np.ndarray:
    # Phase reduced to one turn before exp(), for the reason in
    # dsp.wrap_cycles: over a whole transmission the unreduced argument
    # reaches tens of thousands of radians, where the result depends on
    # the platform's argument reduction rather than on the signal.
    n = np.arange(len(x))
    return np.real(_analytic(x) * np.exp(2j * np.pi * dsp.wrap_cycles(df_hz * n / FS)))


def sample_clock_offset(x: np.ndarray, ppm: float) -> np.ndarray:
    """Resample as if the far-end clock ran (1 + ppm*1e-6) fast.

    Band-limited (FFT) resampling. SSTVAE's np.interp version adds
    linear-interpolation distortion at ~-23 dB on this waveform, which
    its clipper (~12.7 dB SINR) happens to mask but a channel model
    must not have. The FFT form is circular; the lead-in/out silence
    absorbs the wrap.
    """
    return signal.resample(x, int(round(len(x) / (1 + ppm * 1e-6))))


def _butter_taps(n: int, doppler_hz: float, rng: np.random.Generator) -> np.ndarray:
    """SSTVAE's tap generator, kept for comparison with its numbers.

    Not the Watterson spectrum its label claims: measured, the 2 Hz
    setting has a 2-sigma spread of 3.0 Hz and a 99% bandwidth of 7.4 Hz
    (2nd-order Butterworth skirts), wider than the 6.9 Hz pilot rate.
    """
    lowrate = max(8 * doppler_hz, 1.0)
    n_low = int(np.ceil(n * lowrate / FS)) + 8
    g = rng.normal(size=n_low) + 1j * rng.normal(size=n_low)
    b, a = signal.butter(2, min(doppler_hz / (lowrate / 2), 0.99))
    g = signal.lfilter(b, a, g)
    g = g[4:]  # drop filter transient
    t_low = np.arange(len(g)) * (FS / lowrate)
    t = np.arange(n)
    tap = np.interp(t, t_low, g.real) + 1j * np.interp(t, t_low, g.imag)
    return tap / np.sqrt(np.mean(np.abs(tap) ** 2))


def _gaussian_taps(n: int, spread_hz: float, rng: np.random.Generator) -> np.ndarray:
    """Rayleigh tap with the ITU-R F.1487 Doppler spectrum: Gaussian,
    frequency spread = 2 sigma. Shaped in the frequency domain at a low
    rate (circular, so no transient), then linearly interpolated; at 64x
    oversampling the interpolation error is < -60 dB.

    Unit power in expectation, not per realization: normalizing each
    realization (as SSTVAE does) divides a slow fade out of a short
    burst, which then simulates as no fade at all.
    """
    lowrate = max(64 * spread_hz, 8.0)
    n_low = int(np.ceil(n * lowrate / FS)) + 2
    f = np.fft.fftfreq(n_low, 1 / lowrate)
    shape = np.exp(-(f**2) / (4 * (spread_hz / 2) ** 2))
    g = np.fft.ifft(np.fft.fft(rng.normal(size=n_low) + 1j * rng.normal(size=n_low)) * shape)
    g /= np.sqrt(2 * np.mean(shape**2))
    t_low = np.arange(n_low) * (FS / lowrate)
    t = np.arange(n)
    return np.interp(t, t_low, g.real) + 1j * np.interp(t, t_low, g.imag)


_TAPS = {"gaussian": _gaussian_taps, "butter": _butter_taps}


def fading(
    x: np.ndarray, preset: str | FadingPreset, seed: int = 0, taps: str = "gaussian", window_s: float = 0.0
) -> np.ndarray:
    """Two independent equal-power Rayleigh paths (Watterson model).
    `taps="butter"` reproduces SSTVAE's harsher simulator.

    window_s: draw the taps over at least this long, then use their start. The
    taps at time t then depend only on the seed and t, not on len(x): without
    it a burst 0.32 s longer (the universal front) redrew the whole fade, so a
    seeded study was not paired across a change of burst length (n10 MPG 10%
    points moved 2.75 dB, scripts/ladder_study.py). It also keeps a short
    burst's fade from being periodic over the burst (the shaping is circular)."""
    if isinstance(preset, str) and preset in RAY_PRESETS:
        preset = RAY_PRESETS[preset]
    if isinstance(preset, RayPreset):
        if window_s:
            raise ValueError("window_s: not for ray presets")
        return rays_fading(x, preset, seed, taps)
    p = FADING_PRESETS[preset] if isinstance(preset, str) else preset
    rng = np.random.default_rng(seed)
    z = _analytic(x)
    delay = int(round(p.delay_ms * 1e-3 * FS))
    n = max(len(z), int(window_s * FS))
    g1 = _TAPS[taps](n, p.doppler_hz, rng)[: len(z)]
    g2 = _TAPS[taps](n, p.doppler_hz, rng)[: len(z)]
    z2 = np.concatenate([np.zeros(delay, dtype=complex), z[: len(z) - delay]])
    return np.real((z * g1 + z2 * g2) / np.sqrt(2))


active_power = dsp.active_power  # its home is waveform.dsp; scripts import it from here


def awgn(x: np.ndarray, snr_db: float, seed: int = 0, s_power: float | None = None) -> np.ndarray:
    """Add white noise for the given SNR in a `SNR_REF_BW_HZ` bandwidth,
    against `s_power` (default: `x`'s own active power)."""
    rng = np.random.default_rng(seed)
    if s_power is None:
        s_power = active_power(x)
    # White noise over FS/2 Hz with total power sigma^2 puts
    # sigma^2 * SNR_REF_BW_HZ / (FS/2) into the reference bandwidth.
    sigma2 = s_power * (FS / 2) / SNR_REF_BW_HZ / 10 ** (snr_db / 10)
    return x + rng.normal(scale=np.sqrt(sigma2), size=len(x))


def clicks(x: np.ndarray, rate_hz: float, amp_db: float, seed: int = 0, s_power: float | None = None) -> np.ndarray:
    """Add impulsive noise: Poisson-timed clicks at `rate_hz`, each a white
    noise burst 0.1-2 ms long, `amp_db` over `s_power` (default: `x`'s
    active power)."""
    rng = np.random.default_rng(seed)
    if s_power is None:
        s_power = active_power(x)
    y = np.array(x, dtype=np.float64)
    a = np.sqrt(s_power * 10 ** (amp_db / 10))
    for t in np.cumsum(rng.exponential(FS / rate_hz, size=int(3 * rate_hz * len(x) / FS) + 8)):
        if t >= len(y):
            break
        n = int(rng.uniform(0.1e-3, 2e-3) * FS) + 1
        seg = y[int(t):int(t) + n]
        seg += rng.normal(scale=a, size=len(seg))
    return y


def zero_spans(x: np.ndarray, spans_s: list[tuple[float, float]]) -> np.ndarray:
    """Blank out time spans (seconds) — simulates lost/blocked frames."""
    y = x.copy()
    for a, b in spans_s:
        y[int(a * FS) : int(b * FS)] = 0.0
    return y


def apply_channel(
    x: np.ndarray,
    snr_db: float | None = None,
    freq_offset_hz: float = 0.0,
    ppm: float = 0.0,
    fading_preset: "str | FadingPreset | RayPreset | None" = None,
    spans: list[tuple[float, float]] | None = None,
    seed: int = 0,
    taps: str = "gaussian",
    fading_window_s: float = 0.0,
) -> np.ndarray:
    """fading_window_s: fading()'s window_s."""
    y = x.astype(np.float64)
    # SNR is against the transmitted power, i.e. the average received
    # power (the taps are unit power in expectation), not this burst's:
    # a burst that lands in a fade is a low-SNR burst.
    s_power = active_power(y)
    if ppm:
        y = sample_clock_offset(y, ppm)
    if freq_offset_hz:
        y = freq_shift(y, freq_offset_hz)
    if fading_preset:
        y = fading(y, fading_preset, seed=seed, taps=taps, window_s=fading_window_s)
    if spans:
        y = zero_spans(y, spans)
    if snr_db is not None:
        y = awgn(y, snr_db, seed=seed + 1, s_power=s_power)
    return y
