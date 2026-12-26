"""The spare cyclic prefix folded into the demodulation window (#580): ofdm.Band.demod_window's `fold`,
equalizer.window_fold, and modem.receive's use of them."""

import numpy as np
import pytest

from data2g import codes, config, equalizer, hfchannel, modem
from data2g.config import DEMOD_BACKOFF, FS, M, NCP
from data2g.waveform import ofdm

hf_only = pytest.mark.skipif(config.PROFILE != "hf", reason="FM folds nothing")
START = 100


@pytest.mark.parametrize("name", ["w48", "n10"])
@pytest.mark.parametrize("fold", [2, 12, 28])
def test_carriers_stay_orthogonal(name, fold):
    b = ofdm.band(name)
    n = np.arange(START + 2 * M)
    for k in (0, b.nc // 2, b.nc - 1):
        z = np.exp(2j * np.pi * ((b.bb[k] * n) % FS) / FS)
        got = b.demod_window(z, START, DEMOD_BACKOFF, fold)
        np.testing.assert_allclose(got, b.demod_window(z, START, DEMOD_BACKOFF), atol=1e-9)
        assert np.abs(np.delete(got, k)).max() < 1e-9


def test_fold_cuts_noise_and_far_tones():
    b = ofdm.band("w48")
    power = {f: np.mean([np.abs(b.demod_window(z, START, 0, f)) ** 2
                         for z in np.random.default_rng(1).normal(size=(500, START + 2 * M)) + 0j]) for f in (0, 28)}
    want = ofdm.fold_noise(28)
    assert power[28] / power[0] == pytest.approx(want, rel=0.02)
    assert want < 1 - 0.4 * 28 / M  # HF: 0.35 dB
    tone = np.exp(2j * np.pi * (b.bb[0] - 325.0) * np.arange(START + 2 * M) / FS)
    far = [np.mean(np.abs(b.demod_window(tone, START, 0, f)[20:]) ** 2) for f in (0, 28)]
    assert far[1] < far[0] / 2


def test_fold_stays_inside_the_buffer():
    b = ofdm.band("w48")
    z = np.random.default_rng(2).normal(size=M + 20) + 0j
    for start in (3, 12):  # too little before, too little after
        np.testing.assert_array_equal(b.demod_window(z, start, 0, 20), b.demod_window(z, start, 0))


@hf_only
def test_window_fold_leaves_the_paths_alone():
    wide, narrow = config.NC, 10
    assert equalizer.window_fold((16, 16), wide) == NCP - equalizer.FOLD_GUARD
    assert equalizer.window_fold((16, 16), narrow) == NCP - equalizer.FOLD_GUARD - equalizer.FOLD_NARROW
    loud = 10 ** (equalizer.FOLD_NARROW_SNR_DB / 10)  # a path n10 can't resolve costs more than the noise saved
    assert equalizer.window_fold((16, 16), narrow, 2 * loud) == 0 < equalizer.window_fold((16, 16), narrow, loud / 2)
    assert equalizer.window_fold((16, 16), wide, 2 * loud) == NCP - equalizer.FOLD_GUARD
    assert equalizer.window_fold((0, NCP), wide) == 0  # mpd: the paths fill the prefix
    assert equalizer.window_fold((0, NCP + 24), wide) == 0
    for span in range(NCP + 1):
        fold = equalizer.window_fold((5, 5 + span), wide)
        assert fold % 2 == 0 and fold + span <= NCP


def test_fm_folds_nothing(monkeypatch):
    monkeypatch.setattr(equalizer, "PROFILE", "fm")
    if equalizer.window_fold.__module__ == "data2g.equalizer":
        assert equalizer.window_fold((16, 16), config.NC) == 0


@hf_only
@pytest.mark.parametrize("mode,chan,snr,want", [("w48-16qam-r3/4", None, 25, 28), ("n10-qpsk-r1/2", None, 6, 12),
                                                 ("n10-qpsk-r1/2", None, 25, 0), ("w48-qpsk-r1/2", "mpd", 25, 0)])
def test_receive_folds_what_the_support_leaves(mode, chan, snr, want):
    spec = config.SUBMODES[mode]
    rng = np.random.default_rng(5)
    pay = [rng.bytes(codes.payload_bytes(spec)) for _ in range(3)]
    x = np.concatenate([np.zeros(2000), modem.modulate(pay, mode), np.zeros(2000)])
    r = modem.receive(hfchannel.apply_channel(x, snr_db=snr, fading_preset=chan, seed=4))
    assert abs(r["fold"] - want) <= 2
    assert r["fold"] <= max(0, NCP - (r["support"][1] - r["support"][0]))
    # snr_est's noise is the unfolded window's, whatever this burst folded
    assert r["est"]["n0"] / r["est"]["n0_snr"] == pytest.approx(ofdm.fold_noise(r["fold"]), rel=1e-6)
    if chan is None:
        assert modem.decode_received(r).payloads == pay


@hf_only
def test_signal_power_is_read_through_the_fold():
    """The pilots' power less the noise's: with the unfolded window's noise taken off folded pilots, ack-4f at
    -9 dB read a third low, and lost 0.3 dB on awgn to the over-smoothed estimate."""
    p = []
    for seed in range(12):
        x = np.concatenate([np.zeros(2000), modem.modulate([bytes(4)] * 2, "ack-4f"), np.zeros(2000)])
        y = hfchannel.apply_channel(x, snr_db=-7, seed=seed)
        clean = modem.receive(hfchannel.apply_channel(x, snr_db=30, seed=seed))
        r = modem.receive(y)
        if r is not None and r["fold"] >= 20:
            p.append(r["est"]["p_sig"] / clean["est"]["p_sig"])
    assert len(p) >= 6
    assert np.median(p) == pytest.approx(1, abs=0.12)
