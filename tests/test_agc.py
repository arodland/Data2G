"""data2g.agc, the simulated receiver AGC (#500): passband peak detector, fast
attack, hang, knee against the idle noise, and the volunteer nodes' behaviour."""

import numpy as np

from data2g import agc as AGC
from data2g.config import FS

SIGMA = 0.1  # white noise over FS/2
N_IN = SIGMA ** 2 * (AGC.PASS_HZ[1] - AGC.PASS_HZ[0]) / (FS / 2)  # its power in the passband


def stream(snr_db: float, f0: float = 1000.0, f1: float = 2000.0, seconds=(1.0, 4.0), total=6.0, seed=3):
    """White noise with band-limited noise `snr_db` over the noise in the passband from seconds[0] to seconds[1]."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, SIGMA, int(total * FS))
    a, b = (int(t * FS) for t in seconds)
    s = np.fft.rfft(rng.normal(size=b - a))
    f = np.fft.rfftfreq(b - a, 1 / FS)
    s[(f < f0) | (f >= f1)] = 0
    s = np.fft.irfft(s, b - a)
    x[a:b] += s * np.sqrt(N_IN * 10 ** (snr_db / 10) / np.mean(s ** 2))
    return x


def db(g):
    return 20 * np.log10(g)


def test_out_of_passband_develops_no_agc():
    x = stream(30.0, 3000.0, 3800.0)  # above PASS_HZ, under Nyquist
    g = db(AGC.gain(AGC.Spec(3.0, 0.0, 0.002, 0.3), x, SIGMA ** 2))
    # (the gated burst's switching edges splatter into the passband: medians, not the minimum)
    assert abs(np.median(g[int(1.5 * FS):int(3.5 * FS)]) - np.median(g[:int(0.9 * FS)])) < 1.0


def test_fast_attack_and_cut_follows_the_level():
    x = stream(20.0)
    g = db(AGC.gain(AGC.Spec(0.0, 0.0, 0.002, 0.3), x, SIGMA ** 2))
    settled = np.median(g[int(2 * FS):int(3.5 * FS)])
    assert -32 < settled < -20  # the burst's peaks, 20 dB over the noise's mean plus its crest
    assert abs(np.median(g[int(1.01 * FS):int(1.1 * FS)]) - settled) < 1.5  # within 10 ms


def test_hang_then_decay():
    x = stream(20.0, total=7.0)
    g = db(AGC.gain(AGC.Spec(5.0, 0.0, 0.002, 0.2, hang_s=1.0), x, SIGMA ** 2))
    cut, idle = np.median(g[int(3 * FS):int(4 * FS)]), np.median(g[int(0.2 * FS):int(0.9 * FS)])
    assert cut < idle - 15
    assert abs(np.median(g[int(4.1 * FS):int(4.6 * FS)]) - cut) < 2.0  # held (from the burst's last peak)
    mid = np.median(g[int(5.1 * FS):int(5.2 * FS)])
    assert cut + 3 < mid < idle - 3  # decaying, ~4.3 / decay_s dB/s
    assert abs(np.median(g[int(6.0 * FS):]) - idle) < 2.0  # back


def test_below_the_knee_gain_is_one():
    x = stream(5.0)
    assert db(AGC.gain(AGC.Spec(20.0, 0.0, 0.002, 0.3), x, SIGMA ** 2)).min() > -0.5


def test_volunteer_nodes_out_of_band_level_falls_by_the_snr():
    """Knee at the noise: the out-of-band noise under a burst falls about by
    its SNR, already in its first 0.1 s; nothing before it (agc docstring)."""
    for snr in (10.0, 20.0):
        x = stream(snr)
        g = db(AGC.gain(AGC.Spec(0.0, 0.05, 0.002, 2.0), x, SIGMA ** 2))
        idle = np.median(g[int(0.2 * FS):int(0.9 * FS)])
        first = np.median(g[int(1.0 * FS):int(1.1 * FS)]) - idle
        # 200 seeds, HF and FM: first + snr averages 2 to 3 dB and stays within -0.5 to 5.9
        assert -snr - 8 < first < -snr + 6, (snr, first)


def test_draw_ranges():
    rng = np.random.default_rng(0)
    specs = [AGC.draw(rng) for _ in range(2000)]
    on = [s for s in specs if s is not None]
    assert 0.15 < 1 - len(on) / len(specs) < 0.25
    assert all(-10 <= s.knee_db <= 25 and 0.001 <= s.attack_s <= 0.003 and 0.1 <= s.decay_s <= 6.0 for s in on)
    assert 0.3 < np.mean([s.hang_s > 0 for s in on]) < 0.5
