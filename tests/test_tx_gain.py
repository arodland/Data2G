"""HF TX gain (arq.phy.full_scale, #412): a burst's level fixed by its mode before it is built."""

import numpy as np
import pytest

from data2g import codes, config, front
from data2g.arq import phy
from data2g.arq.burst import Slot, TxBurst, ctl_mask, data_mask
from data2g.arq.modes import MODES, is_cpm
from data2g.waveform import dsp

pytestmark = pytest.mark.hf_only("FM sends one fixed scale")
MODE_NAMES = ["qpsk-r1/2", "w48-16qam-r1/2", "w48-256l-r5/8", "n10-16qam-r3/4", "fsk32r62-r1/2", "fsk16r25-r1/2"]


def burst(name, n, seed, cap=0):
    spec = MODES[name]
    rng = np.random.default_rng(seed)
    k = 2 if is_cpm(spec) else 1
    pay = lambda sp: bytes(rng.integers(0, 256, codes.payload_bytes(sp), dtype=np.uint8))  # noqa: E731
    return TxBurst(name, [Slot(ctl_mask(0, 0, 5), i, pay(phy.ctl_spec(spec))) for i in range(k)] +
                   [Slot(data_mask(0, i, 5), 0, pay(spec)) for i in range(n - k)], 0, cap)


@pytest.mark.parametrize("name", MODE_NAMES)
def test_full_scale_is_a_fixed_gain_under_full_scale(name):
    for seed, n in ((1, 3), (2, 6)):
        b = burst(name, n, seed)
        x = phy.tx_audio(b)
        y = phy.full_scale(x, b)
        env = dsp.envelope(y)
        assert env.max() <= 1.0 + 1e-9
        # one gain, the mode's, wherever the limiter left the burst alone (nearly everywhere)
        free = env < 0.999
        assert free.mean() > 0.99
        np.testing.assert_allclose(y[free], x[free] / phy.full_level(b), rtol=1e-12)
        # within the mode's measured regrowth of full scale (K's margin above the most seen)
        assert 20 * np.log10(env.max()) > -(config.tx_regrowth_db(name) + 0.5)


@pytest.mark.parametrize("name", ["qpsk-r1/2", "w48-256l-r5/8"])
def test_front_sits_at_a_typical_burst_peak(name):
    if not front.ENABLED:
        pytest.skip("no universal front")
    b = burst(name, 3, 1)
    y = phy.full_scale(phy.tx_audio(b), b)
    lead = front.ofdm_lead()
    want = 10 ** ((config.tx_front_db(name) - config.tx_regrowth_db(name)) / 20)
    env = dsp.envelope(y)  # the whole burst's, read inside the front (a slice's own edges ring)
    assert abs(np.max(env[200:lead - 400]) - want) < 0.01 * want


@pytest.mark.parametrize("name", ["qpsk-r1/2", "w48-256l-r5/8", "fsk32r62-r1/2"])
@pytest.mark.parametrize("over", [1.06, 1.5])
def test_the_limiter_keeps_samples_at_full_scale(name, over):
    """A burst whose peak is past full scale (past the measured regrowth) is limited: no sample past full scale,
    each over-level sample scaled to its envelope's full scale, the rest by the gain alone. The envelope of the
    result regrows by about half the excess (measured: 6% over 0.04-0.31 dB, 50% over 0.78-1.46 dB)."""
    b = burst(name, 3, 1)
    x = phy.tx_audio(b)
    x = x * over / np.max(dsp.envelope(x / phy.full_level(b)))  # its peak `over` times full scale
    y = phy.full_scale(x, b)
    raw = dsp.envelope(x / phy.full_level(b))
    assert np.abs(y).max() <= 1.0 + 1e-12 and (raw > 1.0).any()  # it had something to do
    over_at = raw > 1.0
    np.testing.assert_allclose(y[over_at], (x / phy.full_level(b))[over_at] / raw[over_at], rtol=1e-12)
    free = ~over_at
    np.testing.assert_allclose(y[free], x[free] / phy.full_level(b), rtol=1e-12)
    assert 20 * np.log10(dsp.envelope(y).max()) < 20 * np.log10(over)  # under the excess it took


def test_every_hf_mode_is_measured():
    for name, spec in MODES.items():
        for cap in (0, 1, 2) if is_cpm(spec) else (0,):
            assert config.tx_regrowth_db(name, cap) is not None, name
            assert config.tx_front_db(name, cap) <= config.tx_regrowth_db(name, cap)


def test_nod_and_no_burst_keep_their_own_peak():
    x = np.cos(np.arange(4000) * 0.3) * 2.5
    assert abs(np.max(dsp.envelope(phy.full_scale(x))) - 1.0) < 1e-9
    b = burst("qpsk-r1/2", 2, 1)
    b.level = 0.5  # an FM ping's level, here only to see the guard: its own peak
    x = phy.tx_audio(b)
    assert abs(np.max(dsp.envelope(phy.full_scale(x, b))) - 1.0) < 1e-9


def test_ace_modes_have_measured_gains_at_their_setting():
    """config.ace_gain covers every ACE mode at its production clip setting (so it streams), and only there."""
    from data2g import modem

    for name, spec in MODES.items():
        if is_cpm(spec) or not spec.ace:
            continue
        o = modem.ofdm.band(spec.band).spec.clip_overshoot
        g = config.ace_gain(name, spec.headroom, o, spec.ace)
        assert g is not None and g.shape == (len(o), modem.ofdm.band(spec.band).nc), name
        assert config.ace_gain(name, spec.headroom + 1, o, spec.ace) is None  # a clip study's setting: estimated
