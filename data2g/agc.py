"""Simulation only, not on the live path and not ported to native.

A receiver's AGC for the session studies (issues #257, #500), as post-1990
amateur rigs build it: a peak detector on the passband envelope (only what
gets through the receive filter develops AGC), a fast attack, an optional
hang, then a decay. Above the knee the gain falls dB for dB (less `slope`);
below it the gain is 1. The knee is a fixed input level on hardware rigs, so
against the band noise it lands anywhere from under the noise (a noisy site,
a preamp, or an SDR's threshold set at the noise, as their manuals say) to
~25 dB over it (a quiet site): IC-705 knee -92 dBm at 14 MHz against an SSB
MDS of -120 dBm; Orion ~3 uV over a 0.1 uV floor. Attack 1-2 ms (WDSP 1 ms;
Farson's Icom AGC notes ~2 ms, some with a ~1 ms look-ahead). Decay settings
FAST/MID/SLOW, e.g. Icom SSB 0.3 / 2 / 6 s, Yaesu FT-950 0.3 / 0.7 / 3 s;
hang on the K3, WDSP and Orion. Sources and the rig table: issue #500.

On air (two volunteer nodes, Nov 2026, ~2500 bursts) the out-of-band level
under a Data2G burst fell about as much as the burst's snr_est (-5..-7 dB at
5-10 dB, -9..-11 at 10-15, -13..-16 at 15-20, -18..-21 over 20), already in
the burst's first 0.1 s block, and came back over 1-3 s after it (one node a
smooth ~8 dB/s, the other a ~2 s hang then fast). Nothing before a burst. A
knee at or under the noise does that; tests/test_agc.py checks it.

Each call starts from idle: the AGC's state is not carried from one burst to
the next (a 0.3 s pad is all of the decay a burst's audio shows)."""

from dataclasses import dataclass

import numpy as np

from .config import FS

STEP = FS // 1000  # the detector's block: 1 ms
PASS_HZ = (300.0, 2700.0)  # the receive filter the detector sits behind (an SSB/data filter)
MAX_CUT_DB = 80.0  # the gain range (DSP rigs: 60 dB and more; Farson)


@dataclass(frozen=True)
class Spec:
    knee_db: float  # where the gain starts to fall: dB over the idle noise's power in PASS_HZ
    slope: float  # output dB per input dB above the knee (0: flat)
    attack_s: float
    decay_s: float  # the release's time constant, after any hang
    hang_s: float = 0.0  # the gain held after the level drops
    lookahead_s: float = 0.0  # DSP rigs delay the audio past the detector


def draw(rng: np.random.Generator, none_p: float = 0.2) -> Spec | None:
    """One station's AGC: none `none_p` of the time (no usage figures found:
    a guess). Knee -10..+3 dB over the noise 40% of the time, else +3..+25;
    slope 0-0.1; attack 1-3 ms, a 0-2 ms look-ahead 30% of the time; decay
    FAST 0.1-0.3 s 40%, MID 0.7-2 s 40%, SLOW 3-6 s 20%; hang 0.3-2 s 40% of
    the time. Ranges from manuals and reviews, weights inferred (#500)."""
    if rng.random() < none_p:
        return None
    knee = float(rng.uniform(-10, 3) if rng.random() < 0.5 else rng.uniform(3, 25))
    lo, hi = ((0.1, 0.3), (0.7, 2.0), (3.0, 6.0))[int(rng.choice(3, p=(0.4, 0.4, 0.2)))]
    look = float(rng.uniform(0, 0.002)) if rng.random() < 0.3 else 0.0
    hang = float(rng.uniform(0.3, 2.0)) if rng.random() < 0.4 else 0.0
    return Spec(knee, float(rng.uniform(0, 0.1)), float(rng.uniform(0.001, 0.003)), float(rng.uniform(lo, hi)),
                hang, look)


def describe(spec: Spec | None) -> str:
    if spec is None:
        return ""
    return (f"k{spec.knee_db:.1f}s{spec.slope:.2f}a{spec.attack_s * 1e3:.1f}d{spec.decay_s * 1e3:.0f}"
            f"h{spec.hang_s * 1e3:.0f}l{spec.lookahead_s * 1e3:.1f}")


def detector(y: np.ndarray) -> np.ndarray:
    """The peak envelope power in PASS_HZ per STEP block (as a real signal's power: a tone's is A^2 / 2)."""
    n = -(-len(y) // STEP)
    f = np.fft.fftfreq(len(y), 1 / FS)
    z = np.fft.fft(y)
    z[(f < PASS_HZ[0]) | (f > PASS_HZ[1])] = 0  # one-sided: half the analytic signal
    env = np.abs(np.fft.ifft(z)) ** 2 * 2  # a tone A cos(wt): |A/2|^2 x 2 = A^2 / 2; noise: its in-band power
    return np.pad(env, (0, n * STEP - len(y))).reshape(n, STEP).max(axis=1)


def gain(spec: Spec, y: np.ndarray, floor_power: float) -> np.ndarray:
    """The AGC's amplitude gain per sample of y. `floor_power`: the idle
    noise's power, white over FS/2 (phy_session.ContinuousChannel.sigma^2)."""
    det = detector(y)
    knee = floor_power * (PASS_HZ[1] - PASS_HZ[0]) / (FS / 2) * 10 ** (spec.knee_db / 10)
    k_att = 1 - np.exp(-STEP / (spec.attack_s * FS))
    k_dec = 1 - np.exp(-STEP / (spec.decay_s * FS))
    hang_n = round(spec.hang_s * FS / STEP)
    env = np.empty(len(det))
    e, held = float(det[0]), 0
    for i, v in enumerate(det.tolist()):
        if v >= e:
            e += k_att * (v - e)
            held = hang_n
        elif held > 0:
            held -= 1
        else:
            e += k_dec * (v - e)
        env[i] = e
    look = round(spec.lookahead_s * FS / STEP)
    if look:
        env = np.concatenate([env[look:], np.repeat(env[-1:], look)])
    over = np.maximum(10 * np.log10(np.maximum(env, 1e-30) / knee), 0.0)
    g_db = -np.minimum(over * (1 - spec.slope), MAX_CUT_DB)
    return np.repeat(10 ** (g_db / 20), STEP)[:len(y)]


def apply(spec: Spec | None, y: np.ndarray, floor_power: float) -> np.ndarray:
    """y through the AGC (unchanged without one)."""
    return y if spec is None else y * gain(spec, y, floor_power)
