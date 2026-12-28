"""HF TX gain (arq.phy.full_scale, #412): a burst's level fixed by its mode before it is built, and the
limiter (waveform.dsp.limiter_gain) that trims its peaks past it."""

import numpy as np
import pytest

from data2g import codes, config, front
from data2g.arq import phy
from data2g.arq.burst import Slot, TxBurst, ctl_mask, data_mask
from data2g.arq.modes import MODES, SINGLE, is_cpm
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
        assert env.max() <= 1.0 + 1e-9 and np.abs(y).max() <= 1.0
        # one gain, the mode's, wherever the limiter left the burst alone (most of it)
        g = dsp.limiter_gain(dsp.envelope(x / phy.full_level(b)))
        free = g == 1.0
        assert free.mean() > 0.9
        np.testing.assert_allclose(y[free], x[free] / phy.full_level(b), rtol=1e-12)
        # the mode's level is its least regrowth: the burst's peaks reach the limiter's target
        assert 20 * np.log10(env.max()) > 20 * np.log10(config.TX_LIMITER_TARGET) - 0.3


@pytest.mark.parametrize("name", ["qpsk-r1/2", "w48-256l-r5/8"])
def test_front_sits_at_a_typical_burst_peak_untrimmed(name):
    """A front goes at its level (a typical burst's peak) under full scale by full_level, which keeps it at or under
    the limiter's target, so the limiter leaves it alone."""
    if not front.ENABLED:
        pytest.skip("no universal front")
    from data2g import modem

    b = burst(name, 3, 1)
    assert phy.has_front(b)
    y = phy.full_scale(phy.tx_audio(b), b)
    lead = front.ofdm_lead()
    want = modem.front_level(MODES[name]) / phy.full_level(b)
    assert want <= config.TX_LIMITER_TARGET + 1e-12
    env = dsp.envelope(y)  # the whole burst's, read inside the front (a slice's own edges ring)
    assert abs(np.max(env[200:lead - 400]) - want) < 0.01 * want


def test_a_burst_without_its_front_goes_at_the_modes_level():
    b = burst("w48-256l-r5/8", 3, 1)
    b.front = False
    assert not phy.has_front(b)
    from data2g import modem

    assert phy.full_level(b) == modem.full_level(MODES["w48-256l-r5/8"])


@pytest.mark.parametrize("name", ["qpsk-r1/2", "w48-256l-r5/8", "fsk32r62-r1/2"])
@pytest.mark.parametrize("over", [1.06, 1.5])
def test_the_limiter_holds_the_envelope_at_full_scale(name, over):
    """A burst whose peak is past full scale is limited: a smooth gain never above what holds each sample's
    envelope at the target, so the result's envelope stays at full scale (the product regrows past the gain
    times the envelope by a few thousandths of a dB) and no sample passes it; away from the peaks, the gain
    alone."""
    b = burst(name, 3, 1)
    x = phy.tx_audio(b)
    x = x * over / np.max(dsp.envelope(x / phy.full_level(b)))  # its peak `over` times full scale
    y = phy.full_scale(x, b)
    raw = dsp.envelope(x / phy.full_level(b))
    g = dsp.limiter_gain(raw)
    assert (g < 1.0).any() and np.all(g * raw <= config.TX_LIMITER_TARGET * (1 + 1e-12))
    assert np.abs(y).max() <= 1.0 and dsp.envelope(y).max() <= 1.0 + 1e-9
    np.testing.assert_allclose(y, np.clip(x / phy.full_level(b) * g, -1.0, 1.0), rtol=1e-12)
    free = g == 1.0
    np.testing.assert_allclose(y[free], x[free] / phy.full_level(b), rtol=1e-12)


def test_limiter_gain_is_smooth_and_local():
    """dsp.limiter_gain: one sample over the target dips the gain over 4 half-widths either side and nowhere
    else, never above what that sample needs, and in steps far smaller than a hard limit's."""
    h = config.TX_LIMITER_HALF
    env = np.full(400, 0.5)
    env[200] = 2.0
    g = dsp.limiter_gain(env)
    assert g[200] <= config.TX_LIMITER_TARGET / 2.0 + 1e-15
    assert np.all(g[:200 - 4 * h] == 1.0) and np.all(g[200 + 4 * h + 1:] == 1.0)
    assert np.all(g[200 - 4 * h:200 + 4 * h + 1] < 1.0)
    assert np.max(np.abs(np.diff(g))) < 0.5 / h


def test_every_hf_mode_is_measured():
    for name, spec in MODES.items():
        if name in SINGLE:  # they go out at their own peak (phy.full_scale)
            continue
        for cap in (0, 1, 2) if is_cpm(spec) else (0,):
            assert config.tx_regrowth_db(name, cap) is not None, name
            assert config.tx_regrowth_db(name, cap) <= config.tx_front_db(name, cap)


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
        if is_cpm(spec) or name in SINGLE or not spec.ace:
            continue
        o = modem.ofdm.band(spec.band).spec.clip_overshoot
        g = config.ace_gain(name, spec.headroom, o, spec.ace)
        assert g is not None and g.shape == (len(o), modem.ofdm.band(spec.band).nc), name
        assert config.ace_gain(name, spec.headroom + 1, o, spec.ace) is None  # a clip study's setting: estimated
