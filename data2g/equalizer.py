"""Pilot-based channel estimation for one burst, all pilots at once.

Replaces SSTVAE's per-frame Catmull-Rom interpolation. The whole burst
is buffered before decoding, so every estimate can use every pilot:

- `residual_cfo`: common phase rotation between consecutive pilots,
  summed over the burst. Fixes acquisition CFO errors of a few Hz that
  fading during the preamble (168 ms at 8 repeats) can cause.
- `delay_support`: which delays hold channel energy, from the burst-
  averaged power delay profile. Used to place the FFT window so every
  path lands inside the cyclic prefix, and as the frequency-correlation
  model below.
- `estimate`: 2-D LMMSE (Li/Cimini/Sollenberger robust form). Across
  carriers, a projection onto the delay support; in time, Wiener
  interpolation over the nearest pilots with a Gaussian (ITU-R F.1487)
  Doppler correlation whose spread is picked per burst from the pilots
  (filter_spread). Returns the per-cu estimate MSE so the demapper can
  discount it.

Native: native/core/equalizer. Parity: tests/test_native_equalizer.py;
under `pytest --native` every function here but _support_basis is
substituted (tests/native_subs/base.py's EQUALIZER_NATIVE, private
_doppler_corr included).
"""

from functools import lru_cache
from typing import TypedDict

import numpy as np

from .config import DEFAULT_SPREAD_HZ, FRAME_SAMPLES, FS, NC, NCP, PROFILE, SYMS_PER_FRAME
from .waveform import ofdm

FRAME_S = FRAME_SAMPLES / FS
BB_FREQS = ofdm.BASEBAND_FREQS.astype(np.float64)  # wide band's, Hz; functions take a band's `bb`

# Delay grid for the support search, in samples relative to the demod
# window's own reference. Covers every delay the CP could hold and some
# margin either side, since timing may be off by a path before placement.
_DELAYS = np.arange(-2 * NCP, 2 * NCP + 1)

# Time-interpolation window: this many pilots either side.
TIME_TAPS = 4
# The same for equalizer.refine, whose data rows are 6 times denser.
DD_TAPS = 2
# refine's time pass keeps the Doppler prior's eigenpairs over this much of the window's least observation
# variance: the reduced-rank form (exact at full rank) differs from the exact solve by ~1e-9 of the estimate's
# own mse (scripts/refine_lowrank_study.py) and costs ~a third
DD_LOWRANK_TOL = 1e-4
# Doppler spread assumed when the burst is too short to measure one.
# The Wiener filters' spread, picked per burst by leave-one-out pilot
# prediction (filter_spread): measure_spread's lag-1 estimate scatters low
# in 6-16 frame bursts (mpp, 6 frames: p10 0.34 Hz of 1), which over-
# smooths h and shrinks its mse (|y - h x|^2 / var 2.6, 16 in the worst
# tenth; 256l at threshold lost 1.3 bits/cu); scripts/llr_scale_sweep.py,
# 2026-10-13; spread_screen.py: mpp up to 2 dB at 10%, never -> passing at 1%).
# Too narrow costs far more than too wide, so the widest spread within
# LOO_TOL of the best error above the noise floor wins.
LOO_SPREAD = True
LOO_MIN_PILOTS = 8  # as measure_spread: with 6 (4-frame bursts) mpd lost 1.75 dB to never at 1%
LOO_TOL = 0.1
SPREAD_GRID = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0)
# Per-carrier noise for the demapper (narrowband interference: a carrier
# on one tone): per_carrier_noise, with this many samples' worth of prior.
PER_CARRIER_NOISE = True
NOISE_SHAPE_PRIOR = 8.0
# preamble_noise_k's samples per carrier: the differences between the
# default 8 repeats (config.PREAMBLE_REPEATS - 1). Fixed: a repeats
# override (DATA2G_PREAMBLE_REPEATS) does not reach it.
PREAMBLE_DIFFS = 7
# Carriers hit by a steady tone (hot_carriers) or its off-carrier sidelobes
# (noisy_carriers): left out of residual_cfo and modem.receive's coarse alias
# estimate (issue #330). On-carrier tones cancel in preamble_noise_k (integer
# cycles per M-sample repeat) so pilot power catches them; off-carrier tones
# leak across neighbours below HOT_CARRIER x median power, where preamble noise
# sees them at 5-160x median. preamble_noise_k averages 7 consecutive
# differences (correlated, effective shape ~4.7 rather than 7), so clean
# AWGN occasionally trips noisy_carriers (~0.38% on 10 carriers, ~0.76% on 48;
# #596); delay_support's _fill_zero_carriers keeps that harmless.
HOT_CARRIER = 8.0
HOT_PREAMBLE_NOISE = 4.0
# Per-carrier pilot innovation |h[p] - e^{j phi0} h[p-1]|^2 over HOT_INNOV x
# median catches weaker on-carrier tones at high SNR or on narrow bands (where
# pilot power stays under HOT_CARRIER x median, e.g. w48 at 18 dB or n10 at 8 dB)
# and mid-burst tones absent during the preamble. Gated on HOT_INNOV_MIN_PILOTS
# (4+ transitions) so short bursts (ack-1f) do not false-flag (0/500 clean bursts).
HOT_INNOV = 8.0
HOT_INNOV_MIN_PILOTS = 5


def hot_carriers(h_pilot: np.ndarray) -> np.ndarray:
    """Carriers whose mean pilot power is over HOT_CARRIER times the median
    carrier's: a steady tone on (or leaking strongly into) them."""
    if h_pilot.size == 0:
        return np.zeros(h_pilot.shape[1] if h_pilot.ndim == 2 else 0, dtype=bool)
    p = np.mean(np.abs(h_pilot) ** 2, axis=0)
    return p > HOT_CARRIER * float(np.median(p))


def noisy_carriers(n0_pre_k: np.ndarray) -> np.ndarray:
    """Carriers whose preamble noise (preamble_noise_k) is over
    HOT_PREAMBLE_NOISE times the median carrier's: an off-carrier steady tone
    and its coherent sidelobes."""
    arr = np.asarray(n0_pre_k)
    if arr.size == 0:
        return np.zeros(0, dtype=bool)
    return arr > HOT_PREAMBLE_NOISE * float(np.median(arr))


def residual_cfo(h_pilot: np.ndarray, exclude: np.ndarray | None = None) -> float:
    """Hz. Unambiguous within +-1/(2*FRAME_S) = +-3.47 Hz. Carriers hit by a
    steady tone (hot_carriers), flagged in `exclude` (noisy_carriers), or whose
    frame-to-frame innovation disagrees with the burst's rotation (HOT_INNOV)
    are left out; bit-identical to the plain sum when no carrier is flagged."""
    hot = hot_carriers(h_pilot)
    if exclude is not None and len(exclude) == h_pilot.shape[1]:
        hot = hot | np.asarray(exclude, dtype=bool)
    if hot.all():
        hot[:] = False
    prod = h_pilot[1:] * np.conj(h_pilot[:-1])
    d = np.sum(prod[:, ~hot] if hot.any() else prod)
    if len(h_pilot) >= HOT_INNOV_MIN_PILOTS and np.abs(d) > 0:
        ph = d / np.abs(d)
        innov = np.mean(np.abs(h_pilot[1:] - ph * h_pilot[:-1]) ** 2, axis=0)
        hot2 = hot | (innov > HOT_INNOV * float(np.median(innov)))
        if hot2.any() and not hot2.all() and not np.array_equal(hot2, hot):
            d = np.sum(prod[:, ~hot2])
    return float(np.angle(d) / (2 * np.pi * FRAME_S)) if np.abs(d) > 0 else 0.0


def delay_profile(h_pilot: np.ndarray, bb: np.ndarray = BB_FREQS) -> np.ndarray:
    """Burst-averaged power at each delay in _DELAYS (matched filter,
    Hann-tapered across carriers to keep sidelobes out of the support)."""
    nc = len(bb)
    w = np.hanning(nc + 2)[1:-1]
    steer = np.exp(-2j * np.pi * np.outer(bb, _DELAYS) / FS)
    g = (h_pilot * w) @ np.conj(steer)  # (F, D)
    return np.mean(np.abs(g) ** 2, axis=0)


def _fill_zero_carriers(h_pilot: np.ndarray, bb: np.ndarray) -> np.ndarray:
    """Fill all-zero carrier columns (e.g. hot/noisy tones zeroed by
    _sup_rows) by linear interpolation from their kept neighbours after
    derotating the dominant delay, so the Hann taper in delay_profile
    keeps its -31 dB sidelobes instead of leaking -12.3 dB on n10 (#596)."""
    kept = np.any(h_pilot != 0, axis=0)
    if kept.all() or not kept.any():
        return h_pilot
    d0 = int(_DELAYS[int(np.argmax(delay_profile(h_pilot, bb)))])
    rot = np.exp(2j * np.pi * bb * d0 / FS)
    hr = h_pilot * rot[None, :]
    idx_kept = np.flatnonzero(kept)
    idx_all = np.arange(len(bb))
    out = np.empty_like(hr)
    for r in range(hr.shape[0]):
        out[r] = (np.interp(idx_all, idx_kept, hr[r, idx_kept].real)
                  + 1j * np.interp(idx_all, idx_kept, hr[r, idx_kept].imag))
    return out * np.conj(rot)[None, :]


def delay_support(h_pilot: np.ndarray, floor_db: float = -15.0, bb: np.ndarray = BB_FREQS,
                  n0: float = np.inf) -> tuple[int, int]:
    """(first, last) delay in samples holding power within `floor_db` of
    the strongest, as local maxima of the profile (a lone path's
    mainlobe is ~10 samples wide and must not read as spread). Given the
    thermal noise `n0` (per carrier), a peak must also clear the profile's
    noise floor (n0 sum(w^2), w the profile's taper) by SUPPORT_NOISE_Z
    sigma within NCP + 4 samples of the strongest path (all paths that can
    share the cyclic prefix), and SUPPORT_NOISE_Z_FAR sigma beyond that so
    a noise peak at the edge of _DELAYS cannot pull window_shift outside
    the CP (#596): a bin's noise is gamma(n_p)/n_p over n_p pilots, its
    quantile by Wilson-Hilferty (within 0.6% of scipy's from 5 pilots at
    3.09 sigma, ~2% at 4.5)."""
    p = delay_profile(_fill_zero_carriers(h_pilot, bb), bb)
    i_max = int(np.argmax(p))
    thr_fl = float(p[i_max]) * 10 ** (floor_db / 10)
    thr_near = thr_far = thr_fl
    if np.isfinite(n0) and SUPPORT_NOISE_Z:
        c = 1 / (9 * len(h_pilot))
        w = np.hanning(len(bb) + 2)[1:-1]
        nw2 = n0 * float(np.sum(w**2))
        thr_near = max(thr_fl, nw2 * (1 - c + SUPPORT_NOISE_Z * np.sqrt(c)) ** 3)
        # n4's 4-carrier mainlobe is ~80 samples wide (wider than NCP+4), so two
        # 4 ms MPD paths separate to ~45-55 samples; keep thr_near there
        z_far = SUPPORT_NOISE_Z_FAR if len(bb) >= 8 else SUPPORT_NOISE_Z
        thr_far = max(thr_fl, nw2 * (1 - c + z_far * np.sqrt(c)) ** 3)
    peaks = [
        i for i in range(1, len(p) - 1)
        if p[i] >= (thr_near if abs(i - i_max) <= NCP + 4 else thr_far)
        and p[i] >= p[i - 1] and p[i] >= p[i + 1]
    ]
    if not peaks:
        peaks = [i_max]
    return int(_DELAYS[peaks[0]]), int(_DELAYS[peaks[-1]])


def window_shift(support: tuple[int, int]) -> int:
    """Samples to move the demod window later so every path in `support`
    lies inside the cyclic prefix, centred so timing drift has margin
    both ways.

    `support` is in apparent delay: what `delay_profile` reports, i.e. a
    path's delay past the window start. The window is interference-free
    for that path when its apparent delay a satisfies 0 <= a - s <= NCP
    after a shift s; the centre of the interval every path allows is
    s = (a_first + a_last - NCP) / 2. When the spread exceeds the CP no
    shift is clean, and the centre is still the least bad.
    """
    return int(round((support[0] + support[1] - NCP) / 2))


# window_fold's: prefix samples kept clear of the paths (the drift tracker's
# +-2 sample steps, the support's own error), and the delay a narrow band's
# support can't resolve (PADDED_SLACK's 16 samples), which may hide that much
# spread: without it n10-64l-r3/4 on mpp went from 5 failed codewords to 14
# (of 128, #580).
FOLD_GUARD = 4
FOLD_NARROW = 16
# ... nor does a narrow band fold above this SNR a carrier (dB): a second path
# it can't resolve, 2 ms off on mpp, is still inside the fold there, and its
# interference then outweighs the noise saved. n10 on mpp at the 10% points:
# 16qam gains 0.05-0.13 dB at 9-19 dB, 64l nothing at 23, and 256l lost
# 1.8 dB at 30 (scripts/ladder_shift.py, seeds 90000-90799, #580).
FOLD_NARROW_SNR_DB = 20.0


def window_fold(support: tuple[int, int], nc: int, snr: float = 0.0) -> int:
    """Samples of the cyclic prefix that no path in `support` reaches, for
    Band.demod_window to fold into the window `window_shift` centred (even;
    0 where the paths fill the prefix). HF only: FM's prefix is 2 ms, and
    the radios' filters ring into it. `nc`: the band's carriers; `snr`:
    a carrier's, as a power ratio."""
    if PROFILE != "hf" or (nc < NC and snr > 10 ** (FOLD_NARROW_SNR_DB / 10)):
        return 0
    spare = NCP - (support[1] - support[0]) - FOLD_GUARD - (FOLD_NARROW if nc < NC else 0)
    return max(0, spare // 2 * 2)


# delay_support's noise gate: at a per-carrier SNR near 0 dB the profile's
# noise floor is ~10 dB under a lone path, above the -15 dB floor, so noise
# peaks spread an AWGN support over the whole delay window (rank 20 of 24
# on w at -5.5 dB). The gate's quantile in sigmas (3.09: 0.999); 0: off.
# Raising it everywhere hid real 4 ms echoes on n10 MPD (-1.17 dB at 4.25),
# so SUPPORT_NOISE_Z_FAR applies only beyond NCP + 4 samples from the
# strongest path, where a false peak pulls window_shift outside the CP (#596).
SUPPORT_NOISE_Z = 3.09
SUPPORT_NOISE_Z_FAR = 4.5
SUPPORT_SLACK = 4  # taps of margin either side of the measured delay support; see freq_smooth
# The padded order support_slack may pick for a burst's data estimate: past
# a narrow band's delay resolution (16 samples on n10), so a second path the
# profile can't separate stays in the projection.
PADDED_SLACK = 20
# support_slack picks PADDED_SLACK when the pilots' energy in the dimensions
# it adds, per dimension, exceeds this many times the noise (1.5-3 alike;
# scripts/dfts_study.py, /sauto).
PADDED_GAIN = 2.0


@lru_cache(maxsize=256)
def _support_basis_0(bb_bytes: bytes, width: int) -> tuple:
    """(orthonormal basis of delays 0..width-1 across carriers, its rank,
    the uncapped rank): shift-invariant geometry, cached by (band, width)."""
    bb = np.frombuffer(bb_bytes)
    nc = len(bb)
    d = np.arange(width)
    B = np.exp(-2j * np.pi * np.outer(bb, d) / FS)
    U, s, _ = np.linalg.svd(B, full_matrices=False)
    r_full = int(np.sum(s > s[0] * 1e-2))
    r = min(r_full, nc - 2)
    U = np.ascontiguousarray(U[:, :r])
    U.setflags(write=False)
    return U, r, r_full


def _support_basis(bb_bytes: bytes, d0: int, d1: int, slack: int = SUPPORT_SLACK) -> tuple:
    """(orthonormal basis of the support's delays across the carriers, its
    rank, the uncapped rank): geometry only, factored as phase shift times
    _support_basis_0(bb, width) so the SVD is computed once per (band, width)."""
    width = d1 - d0 + 2 * slack + 1
    U0, r, r_full = _support_basis_0(bb_bytes, width)
    shift = d0 - slack
    if shift == 0:
        return U0, r, r_full
    bb = np.frombuffer(bb_bytes)
    U = np.ascontiguousarray(np.exp(-2j * np.pi * bb * shift / FS)[:, None] * U0)
    U.setflags(write=False)
    return U, r, r_full


_support_basis.cache_clear = _support_basis_0.cache_clear
_support_basis.cache_info = _support_basis_0.cache_info
_support_basis.__wrapped__ = _support_basis


def freq_smooth(h_pilot: np.ndarray, support: tuple[int, int], bb: np.ndarray = BB_FREQS,
                slack: int = SUPPORT_SLACK) -> tuple:
    """Project each pilot vector onto the delay support, `slack` taps
    wider each side (support_slack picks it for data). Returns the
    smoothed pilots, the per-carrier noise variance from the residual
    (inf where the support would take all but < 2 dimensions, i.e. narrow
    bands), the rank, and per carrier the fraction of its noise the
    residual keeps (1 - leverage).

    The rank is capped at nc - 2. That binds only on narrow bands (4
    carriers span 200 Hz, a 5 ms delay resolution, so any support takes
    all 4) and keeps some frequency smoothing there: a two-path channel is
    exactly rank 2 in frequency, and an uncapped projection on 4 carriers
    smooths nothing (measured, n4 polar on mpd: -7.5 dB capped, -6.25
    not). Noise then comes from the preamble instead (preamble_noise):
    the residual after a capped projection holds channel the cap left
    out (it cost n4 1 dB on mpp)."""
    nc = len(bb)
    d0, d1 = support
    # A mainlobe's worth of slack around the measured support. Narrow
    # bands can not resolve delay (a path's lobe is FS / bandwidth wide:
    # 16 samples on n10, 40 on n4), so a 2-4 ms two-path channel reads as
    # one delay and this projection loses the second path: signal power
    # reads ~20 dB low on n4 mpd at 20 dB (scripts/rx_audit.py). Padding
    # the support by one resolution cell fixed that and made decoding
    # WORSE on every narrow candidate, AWGN included (runs/
    # ladder_narrowpad.csv, 2026-09-24: +0.25-0.75 dB typical, n4 16-QAM
    # k1280 AWGN +2.5): the tight projection's noise averaging is worth
    # more than its bias at the SNRs these modes run at. support_slack
    # picks per burst between the two for the data estimate.
    U, r, r_full = _support_basis(np.asarray(bb, dtype=np.float64).tobytes(), int(d0), int(d1), int(slack))
    hs = (h_pilot @ np.conj(U)) @ U.T
    n0 = float(np.mean(np.abs(h_pilot - hs) ** 2) * nc / (nc - r)) if nc - r_full >= 2 else np.inf
    return hs, n0, r, 1 - np.sum(np.abs(U) ** 2, axis=1)


def support_slack(h_pilot: np.ndarray, support: tuple[int, int], bb: np.ndarray = BB_FREQS,
                  n0_pre: float = np.inf) -> int:
    """The burst's projection order: SUPPORT_SLACK, or PADDED_SLACK when the
    pilots hold more energy in the dimensions padding adds than its noise
    would cost there (Mallows' Cp between the two): per added dimension,
    the mean over pilots of the energy the padded projection keeps outside
    the tight one, against PADDED_GAIN x the thermal noise (the
    preamble's, else the tight projection's residual). Never a padded
    order the nc - 2 rank cap would cut.

    The tight order lost a 2 ms second path on n10 (10 carriers can't
    resolve it), which held its estimate to a median 16.5 dB SINR on mpp,
    noiseless (padded: 26.9), and every n10 mode above 16qam-r1/2 never
    reached its 10% point there; padding always cost low-SNR cells up to
    0.75 dB (freq_smooth). Chosen per burst it cost none of 56 cells and
    moved mpp's n10-16qam-r1/2 from 12.1 to 8.9 dB, r2/3 from never to
    12.7 (scripts/dfts_study.py, 2026-10-20)."""
    key = np.asarray(bb, dtype=np.float64).tobytes()
    Ut, rt, _ = _support_basis(key, int(support[0]), int(support[1]), SUPPORT_SLACK)
    Up, rp, rp_full = _support_basis(key, int(support[0]), int(support[1]), PADDED_SLACK)
    # capped at nc - 2, the padded subspace is nearly all of them, and which
    # dimensions the cap drops is arbitrary (near-equal singular values)
    if rp <= rt or rp_full > rp:
        return SUPPORT_SLACK
    hp = (h_pilot @ np.conj(Up)) @ Up.T
    extra = hp - (hp @ np.conj(Ut)) @ Ut.T
    n0 = n0_pre
    if not np.isfinite(n0):
        n0 = float(np.mean(np.abs(h_pilot - (h_pilot @ np.conj(Ut)) @ Ut.T) ** 2) * len(bb) / (len(bb) - rt))
    gained = float(np.sum(np.abs(extra) ** 2)) / len(h_pilot) / (rp - rt)
    return PADDED_SLACK if gained > PADDED_GAIN * n0 else SUPPORT_SLACK


def preamble_noise(h_repeats: np.ndarray) -> float:
    """Per-carrier noise variance from the preamble's repeats (one LS
    channel estimate each, 20 ms apart): half the mean squared change
    between neighbours. The channel's own change over 20 ms is ~18 dB
    down even at mpd's 2 Hz. Thermal noise only: the repeats are
    identical, so their clip distortion cancels. Used where the pilot
    residual has no room (narrow bands); estimating from the change
    between frame pilots instead counted fading as noise."""
    return float(np.mean(preamble_noise_k(h_repeats)))


def preamble_noise_k(h_repeats: np.ndarray) -> np.ndarray:
    """preamble_noise per carrier."""
    return np.mean(np.abs(np.diff(h_repeats, axis=0)) ** 2, axis=0) / 2


def per_carrier_noise(power_k: np.ndarray, samples: int) -> np.ndarray:
    """Noise variance per carrier from `power_k`, each carrier's noise
    estimate averaged over `samples` observations (a mean of `samples`
    exponentials in Gaussian noise). A carrier reading above the 99th
    percentile of that, against the median carrier, is interfered with:
    it gets its own estimate, shrunk by NOISE_SHAPE_PRIOR samples toward
    the band's. Every other carrier gets the band's level, the mean over
    the clean carriers, so on a clean channel this is the old band-wide
    estimate. (Letting every carrier keep its own reading when above the
    band cost AWGN: carriers high by chance went timid, n10 at -5 dB
    0.45 -> 0.43 decoded. Averaging the interferer into the band's level
    made every clean carrier timid: w48 QPSK with a tone 3 dB under the
    signal 0.50 -> 0.21.)"""
    from scipy.stats import gamma

    q = gamma.ppf(0.99, samples) / samples
    hot = power_k > float(np.median(power_k)) * samples / (samples - 1 / 3) * q
    if hot.all():
        hot[:] = False
    band = float(np.mean(power_k[~hot]))
    own = (samples * power_k + NOISE_SHAPE_PRIOR * band) / (samples + NOISE_SHAPE_PRIOR)
    return np.where(hot, np.maximum(own, band), band)


def _doppler_corr(dt: np.ndarray, spread_hz: float) -> np.ndarray:
    sigma = spread_hz / 2
    return np.exp(-2 * (np.pi * sigma * dt) ** 2)


def measure_spread(hs: np.ndarray, n0_s: float) -> float:
    """Doppler spread (2 sigma, Hz) from the lag-1-frame correlation of
    the smoothed pilots, noise-corrected. Default when unmeasurable."""
    if len(hs) < 8:
        return DEFAULT_SPREAD_HZ
    p = np.mean(np.abs(hs) ** 2) - n0_s
    if p <= 0:
        return DEFAULT_SPREAD_HZ
    rho = np.abs(np.mean(hs[1:] * np.conj(hs[:-1]))) / p
    rho = float(np.clip(rho, 1e-3, 0.9999))
    sigma = np.sqrt(-np.log(rho) / 2) / (np.pi * FRAME_S)
    return float(np.clip(2 * sigma, 0.02, 4.0))


def filter_spread(hs: np.ndarray, n0_s: float, measured: float) -> float:
    """The Doppler spread for the time Wiener filters: of SPREAD_GRID and
    `measured`, the widest whose Gaussian-process model predicts each
    smoothed pilot from the others within LOO_TOL of the best, counting
    only the error above the noise floor (closed-form leave-one-out
    residual, [K^-1 h]_i / [K^-1]_ii). `measured` below LOO_MIN_PILOTS or
    with LOO_SPREAD off."""
    n_p = len(hs)
    if not LOO_SPREAD or n_p < LOO_MIN_PILOTS:
        return measured
    p = max(float(np.mean(np.abs(hs) ** 2) - n0_s), 1e-12)
    dt = (np.arange(n_p)[:, None] - np.arange(n_p)[None, :]) * FRAME_S
    cand = np.array([*SPREAD_GRID, measured])
    err = np.empty(len(cand))
    for i, s in enumerate(cand):
        ki = np.linalg.inv(p * _doppler_corr(dt, s) + n0_s * np.eye(n_p))
        err[i] = np.mean(np.abs((ki @ hs) / np.diag(ki)[:, None]) ** 2)
    # the tolerance is on the error above the noise floor (n0_s): taken on
    # the whole error, at low SNR every spread was within it and the widest
    # won (mpp: 1.4 Hz of 1, costing the long QPSK r1/5 bursts)
    return float(cand[err <= err.min() + LOO_TOL * max(err.min() - n0_s, 0.0)].max())


class ChannelEstimate(TypedDict):
    """estimate()'s result, a plain dict (native equalizer::Estimate, whose
    rows are frame * 5 + symbol). modem.DataEstimate extends it."""

    h: np.ndarray  # (F, 5, nc) the channel at each data symbol
    mse: np.ndarray  # (F, 5, nc) its estimation error variance
    n0: float  # thermal noise variance per carrier
    n0_k: np.ndarray  # (nc,) the same per carrier
    n0_snr: float  # snr_est's: n0 without what repeats in every pilot (modem.snr_db)
    p_sig: float  # mean pilot power per carrier, noise removed
    spread_hz: float  # measured Doppler spread (reported)
    filter_spread_hz: float  # the one the time filters used (refine's too)
    slack: int  # the delay support's padding the projection used (support_slack; refine's too)


# snr_est's noise (snr_noise): the residual of a projection SNR_SLACK taps
# wider than the support, when that leaves SNR_MIN_DIMS residual dimensions.
SNR_SLACK = NCP
SNR_MIN_DIMS = 3


def snr_noise(h_pilot: np.ndarray, hs: np.ndarray, n0: float, r: int, support: tuple[int, int],
              bb: np.ndarray = BB_FREQS) -> float:
    """snr_est's noise (modem.snr_db; the demapper keeps n0). On air (two
    volunteer nodes, 1,508 genie-known bursts) the pilot residual held a part
    fixed over the burst, ~23 dB under the signal (sims ~33): it read
    snr_est 1-1.5 dB low above 10 dB, n4 2.5-4. Part of it is the radios'
    passband, delays the support misses: a projection a cyclic prefix
    (SNR_SLACK) wider either side drops it, when it leaves SNR_MIN_DIMS
    residual dimensions (with 2, nvis-d's wide supports read the noise ~1 dB
    high; the threshold is from sims). A band with no such room and 4
    carriers (n4) takes the residual's change over the burst instead (its
    per-carrier mean out: every pilot symbol is the same, so what repeats in
    all of them is not noise); that also drops the pilot symbol's own
    distortion, which the data see as noise (it over-read 0.6-0.9 dB above
    15 dB where the wide projection ran). Otherwise n0. `n0` and `r` are
    freq_smooth's for `hs`; n0 inf (no residual) returns inf."""
    if not np.isfinite(n0):
        return n0
    nc = len(bb)
    U, rw, rw_full = _support_basis(np.asarray(bb, dtype=np.float64).tobytes(), int(support[0]), int(support[1]), SNR_SLACK)
    if nc - rw_full >= SNR_MIN_DIMS:
        return float(np.mean(np.abs(h_pilot - (h_pilot @ np.conj(U)) @ U.T) ** 2) * nc / (nc - rw))
    if nc <= 4:
        n_p = len(h_pilot)
        dev = (h_pilot - hs) - np.mean(h_pilot - hs, axis=0)
        return float(np.mean(np.abs(dev) ** 2) * nc / (nc - r) * n_p / (n_p - 1))
    return n0


def estimate(h_pilot: np.ndarray, support: tuple[int, int], bb: np.ndarray = BB_FREQS,
             n0_pre: float = np.inf, n0_pre_k: np.ndarray | None = None) -> ChannelEstimate:
    """h_pilot (F+1, NC): LS estimates at every pilot, the closing one
    included; `n0_pre` a noise estimate from the preamble
    (preamble_noise). Returns h (F, 5, NC) at the data symbols, mse (F, 5, NC),
    n0 (thermal noise variance per carrier, in the same units), n0_k (the
    same per carrier: narrowband interference raises its carriers; from the
    pilot residual, or `n0_pre_k` (preamble_noise_k) where that has no room),
    signal power, the measured Doppler spread (spread_hz) and the one the
    time filter used (filter_spread_hz)."""
    n_p = len(h_pilot)
    n_f = n_p - 1
    nc = len(bb)
    slack = support_slack(h_pilot, support, bb, n0_pre)
    hs, n0, r, keep = freq_smooth(h_pilot, support, bb, slack)
    # The residual's when it has room (wide band: it includes the pilots'
    # own clip distortion, which the preamble's estimate cannot see:
    # identical repeats clip identically, so it cancels in their
    # difference; taking the smaller of the two cost the wide band 1.25 dB
    # on mpd). The preamble's otherwise.
    n0_k = None
    if np.isfinite(n0):
        # each carrier's residual keeps 1 - its leverage of the noise (the
        # band edges keep more): without this, AWGN read edge carriers as
        # noisier (n10 at -5 dB: 0.45 -> 0.38 decoded)
        n0_k = per_carrier_noise(np.mean(np.abs(h_pilot - hs) ** 2, axis=0) / np.maximum(keep, 1e-3), n_p)
    elif n0_pre_k is not None and len(n0_pre_k) == nc:
        n0_k = per_carrier_noise(n0_pre_k, PREAMBLE_DIFFS)
    n0_snr = snr_noise(h_pilot, hs, n0, r, support, bb)
    if not np.isfinite(n0):
        n0 = n0_snr = n0_pre
    if not np.isfinite(n0):
        raise ValueError("no noise estimate: pass n0_pre on a band this narrow")
    n0_s = n0 * r / nc  # noise left on a smoothed pilot
    spread = measure_spread(hs, n0_s)  # reported (a predictor input)
    fspread = filter_spread(hs, n0_s, spread)
    p_sig = max(float(np.mean(np.abs(hs) ** 2) - n0_s), 1e-12)

    t_p = np.arange(n_p) * FRAME_S
    offs = np.arange(1, SYMS_PER_FRAME) / SYMS_PER_FRAME * FRAME_S
    h = np.zeros((n_f, SYMS_PER_FRAME - 1, nc), dtype=np.complex128)
    mse = np.zeros((n_f, SYMS_PER_FRAME - 1, nc))
    for f in range(n_f):
        lo = max(0, min(f - TIME_TAPS + 1, n_p - 2 * TIME_TAPS))
        j = np.arange(lo, min(n_p, lo + 2 * TIME_TAPS))
        Rpp = p_sig * _doppler_corr(t_p[j, None] - t_p[None, j], fspread) + n0_s * np.eye(len(j))
        t = f * FRAME_S + offs
        Rdp = p_sig * _doppler_corr(t[:, None] - t_p[None, j], fspread)  # (5, J)
        W = np.linalg.solve(Rpp, Rdp.T).T  # (5, J)
        h[f] = W @ hs[j]
        mse[f] = np.maximum(p_sig - np.real(np.sum(W * np.conj(Rdp), axis=1)), 0)[:, None]
    if n0_k is None or not PER_CARRIER_NOISE:
        n0_k = np.full(nc, n0)
    return {"h": h, "mse": mse, "n0": n0, "n0_k": n0_k, "n0_snr": n0_snr, "p_sig": p_sig, "spread_hz": spread,
            "filter_spread_hz": fspread, "slack": slack}


def time_shift_phase(shift: np.ndarray, bb: np.ndarray = BB_FREQS) -> np.ndarray:
    """Per-carrier phasor that undoes a demod-window shift of `shift`
    samples (array, per frame): a window moved later by s multiplies
    carrier k by exp(+2j*pi*f_k*s/FS)."""
    return np.exp(-2j * np.pi * np.outer(shift, bb) / FS)



def refine(h_pilot: np.ndarray, t_pilot: np.ndarray, z: np.ndarray, w: np.ndarray, t_rows: np.ndarray,
           support: tuple[int, int], est: dict, bb: np.ndarray = BB_FREQS) -> tuple[np.ndarray, np.ndarray]:
    """Decision-directed re-estimate: the pilots plus data cells whose
    symbols are (softly) known, as extra pilots.

    h_pilot (P, NC): LS at the pilots, at times t_pilot. z (R, NC): LS at
    every data symbol row, frame by frame (times t_rows (F, S), R = F S),
    in the pilots' units; w (R, NC)
    its inverse noise variance, 0 where nothing is known. Pilot rows are
    smoothed as in `estimate`; data rows by LMMSE across carriers with
    the delay support as prior (a row may know only a comb of carriers:
    one codeword's), keeping each carrier's posterior variance. Then per
    carrier, every data row is Wiener-interpolated in time over the
    nearby pilot and data rows, each with its own noise. `est`:
    estimate()'s result for p_sig, filter_spread_hz, n0 and slack (the
    support's order, support_slack). Returns h and mse
    (F, S, NC), in the pilots' units."""
    nc = len(bb)
    slack = int(est.get("slack", SUPPORT_SLACK))
    U, r, _ = _support_basis(np.asarray(bb, dtype=np.float64).tobytes(), int(support[0]), int(support[1]), slack)
    p_sig, spread = est["p_sig"], est.get("filter_spread_hz", est["spread_hz"])
    hs_p = (h_pilot @ np.conj(U)) @ U.T
    d = np.arange(support[0] - slack, support[1] + slack + 1)
    B = np.exp(-2j * np.pi * np.outer(bb, d) / FS)
    Rf = p_sig / len(d) * (B @ B.conj().T)
    # data rows, batched by which carriers they know (after decoding: all)
    tr = t_rows.ravel()
    rows = np.flatnonzero(np.any(w > 0, axis=1))
    vals_d = np.zeros((len(rows), nc), dtype=np.complex128)
    var_d = np.zeros((len(rows), nc))
    known = w[rows] > 0
    pattern = np.packbits(known, axis=1)
    _, group = np.unique(pattern, axis=0, return_inverse=True)
    for gi in np.unique(group):
        sel = np.flatnonzero(group == gi)
        k = known[sel[0]]
        i_ = rows[sel]
        S = Rf[np.ix_(k, k)][None] + (1 / w[i_][:, k])[:, :, None] * np.eye(k.sum())
        G = np.linalg.solve(S, np.broadcast_to(Rf[k], (len(sel), k.sum(), nc))).conj().swapaxes(1, 2)  # (n, NC, K)
        vals_d[sel] = np.einsum("nck,nk->nc", G, z[i_][:, k])
        var_d[sel] = np.maximum(p_sig - np.real(np.sum(G * Rf[:, k].conj()[None], axis=2)), 1e-9 * p_sig)
    # one extra observation, uncorrelated with everything, pads the windows
    vals = np.concatenate([hs_p, vals_d, np.zeros((1, nc))])
    var = np.concatenate([np.full((len(hs_p), nc), est["n0"] * r / nc), var_d, np.full((1, nc), p_sig)])
    times = np.concatenate([t_pilot, tr[rows], [1e9]])
    # time: one window per frame (every obs within DD_TAPS frames of the
    # frame's middle), all its data rows at once; frames and carriers
    # stacked into one solve per chunk
    mid = t_rows.mean(axis=1)
    near = np.abs(times[None, :-1] - mid[:, None]) <= DD_TAPS * FRAME_S  # (F, O)
    J = int(near.sum(axis=1).max())
    idx = np.full((len(mid), J), len(times) - 1)
    for f, row in enumerate(near):
        o = np.flatnonzero(row)
        idx[f, : len(o)] = o
    F, S_ = t_rows.shape
    h = np.zeros((F, S_, nc), dtype=np.complex128)
    mse = np.zeros((F, S_, nc))
    exact = _time_lowrank(near, mid, times, vals, var, t_rows, p_sig, spread, h, mse)
    for c in range(0, len(exact), 16):
        fs = exact[c:c + 16]
        ix = idx[fs]
        tj = times[ix]  # (f, J)
        Rt = p_sig * _doppler_corr(tj[:, :, None] - tj[:, None, :], spread)
        Rpp = Rt[:, None] + var[ix].transpose(0, 2, 1)[..., None] * np.eye(J)  # (f, NC, J, J)
        Rdp = p_sig * _doppler_corr(t_rows[fs][:, :, None] - tj[:, None, :], spread)  # (f, S, J)
        W = np.linalg.solve(Rpp, np.broadcast_to(Rdp.swapaxes(1, 2)[:, None], (len(ix), nc, J, S_)))  # (f, NC, J, S)
        he = np.einsum("fcjs,fjc->fsc", W, vals[ix])
        me = np.maximum(p_sig - np.einsum("fcjs,fsj->fsc", W, Rdp), 0.0)
        for k, f in enumerate(fs):  # a low-rank frame's carriers whose M was not positive definite: NaN there
            bad = np.isnan(mse[f, 0]) if np.isnan(mse[f, 0]).any() else slice(None)
            h[f][:, bad] = he[k][:, bad]
            mse[f][:, bad] = me[k][:, bad]
    return h, mse


def _time_lowrank(near, mid, times, vals, var, t_rows, p_sig, spread, h, mse) -> list:
    """refine's time pass in its reduced-rank form, into h and mse; returns the frames left to the exact solve.

    One basis for every window: the eigenpairs (largest first) of the Doppler prior over the union of the
    windows' observation times less their frame's middle (keyed to 0.1 us). A window's observations take their
    rows U of it; h(t) = psi(t) g, g ~ N(0, diag(lam)), psi(t) = k(t, rel) U / lam. Per carrier, with
    M = diag(1 / lam) + U^T D^-1 U: h_s = psi_s M^-1 U^T D^-1 v, mse_s = p_sig - psi_s lam psi_s^T + psi_s M^-1 psi_s^T
    (Woodbury: exact at full rank). Kept: eigenvalues over DD_LOWRANK_TOL of the window's least observation
    variance; a window whose rank costs more than the exact solve, or with a carrier whose M is not numerically
    positive definite, is solved exactly (native equalizer::refine)."""
    F, S_ = t_rows.shape
    nc = vals.shape[1]
    key = {}
    rel = []
    obs_of, idx_of = [], []
    for f in range(F):
        o = np.flatnonzero(near[f])
        obs_of.append(o)
        ix = []
        for t in times[o] - mid[f]:
            x = t * 1e7
            k = int(np.sign(x) * np.floor(abs(x) + 0.5))  # llround
            if k not in key:
                key[k] = len(rel)
                rel.append(t)
            ix.append(key[k])
        idx_of.append(np.array(ix, dtype=int))
    rel = np.array(rel)
    js = len(rel)
    exact = []
    lam, U = np.zeros(0), np.zeros((0, 0))
    if js:
        lam, U = np.linalg.eigh(p_sig * _doppler_corr(rel[:, None] - rel[None, :], spread))
        order = np.argsort(-lam, kind="stable")
        lam, U = lam[order], U[:, order]
    for f in range(F):
        o, J = obs_of[f], len(obs_of[f])
        r = 0
        if J:
            r = int(np.sum(lam > DD_LOWRANK_TOL * var[o].min()))
            if J * r * r / 2 + r ** 3 / 6 + r * r * S_ >= J ** 3 / 6 + J * J * (S_ + 2) / 2:
                r = 0
        if not r:
            exact.append(f)
            continue
        ub = U[idx_of[f], :r]  # (J, r)
        psi = (p_sig * _doppler_corr(t_rows[f][:, None] - mid[f] - rel[None, :], spread)) @ U[:, :r] / lam[:r]  # (S, r)
        di = 1 / var[o]  # (J, NC)
        M = np.einsum("jk,jc,jl->ckl", ub, di, ub) + np.diag(1 / lam[:r])  # (NC, r, r)
        q = np.einsum("jk,jc->ck", ub, di * vals[o])  # (NC, r)
        ok = np.ones(nc, dtype=bool)
        try:
            np.linalg.cholesky(M)
        except np.linalg.LinAlgError:
            for c in range(nc):
                try:
                    np.linalg.cholesky(M[c])
                except np.linalg.LinAlgError:
                    ok[c] = False
        g = np.linalg.solve(M[ok], q[ok][:, :, None])[:, :, 0]  # (NC, r)
        Mi_psi = np.linalg.solve(M[ok], np.broadcast_to(psi.T, (ok.sum(), r, S_)))  # (NC, r, S)
        h[f][:, ok] = np.einsum("sk,ck->sc", psi, g)
        prior = np.einsum("sk,k,sk->s", psi, lam[:r], psi)
        mse[f][:, ok] = np.maximum(p_sig - prior[:, None] + np.einsum("sk,cks->sc", psi, Mi_psi), 0.0)
        if not ok.all():
            mse[f][:, ~ok] = np.nan
            exact.append(f)
    return exact
