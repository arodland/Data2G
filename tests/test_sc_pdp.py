"""modem.SC_PDP: the scattered-pilot estimators' frequency prior weighted by the burst's delay profile."""

import numpy as np
import pytest

from data2g import codes, equalizer, hfchannel, modem
from data2g.arq import phy
from data2g.config import FS, SUBMODES
from data2g.waveform import ofdm


pytestmark = pytest.mark.hf_only("scattered pilots are HF only")


def test_pdp_weights_find_two_paths():
    """Two equal paths 24 samples apart: full weight at both, the floor halfway between."""
    bb = ofdm.band("w48").bb
    rng = np.random.default_rng(1)
    g = rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2))
    rows = g[:, :1] + g[:, 1:] * np.exp(-2j * np.pi * bb * 24 / FS)[None]
    w = modem._sc_pdp_weights(rows + 0.01 * rng.normal(size=rows.shape), bb, 1e-4)
    at = lambda d: w[d - equalizer._DELAYS[0]]  # noqa: E731
    assert at(0) > 0.3 and at(24) > 0.3
    assert at(12) <= 10 ** (modem.SC_PDP_FLOOR_DB / 10) * 2


@pytest.mark.python_only("SC_PDP is a Python study switch")
def test_pdp_prior_decodes_lowlat_d(monkeypatch):
    """lowlat-d (10 Hz, 6 ms) at 15 dB, w48 QPSK r1/2, DD off: the flat prior over 0-6 ms decodes 3 of 48
    codewords on these seeds, the delay-profile prior 24."""
    spec = SUBMODES["w48-qpsk-r1/2"]
    monkeypatch.setattr(phy, "DD", False)

    def decoded(seed):
        rng = np.random.default_rng(seed)
        sent = [rng.bytes(codes.payload_bytes(spec)) for _ in range(3)]
        x = np.concatenate([np.zeros(3000), modem.modulate(sent, spec), np.zeros(3000)])
        y = hfchannel.apply_channel(x, snr_db=15.0, freq_offset_hz=20.0, fading_preset=hfchannel.ITU_PRESETS["lowlat-d"],
                                    seed=seed)
        try:
            r = modem.receive(y, bands=["w48"])
        except modem.SyncError:
            return 0
        rx = phy.ModemRx(r, {})
        return sum(rx.decode(i, (0, 0, 0), 0, None) == p for i, p in enumerate(sent))

    got = {}
    for on in (False, True):
        monkeypatch.setattr(modem, "SC_PDP", on)
        got[on] = sum(decoded(2 * s) for s in range(16))
    assert got[False] <= 6 and got[True] >= 18
