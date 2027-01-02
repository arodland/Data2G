"""The FM gear shifter's predictor (arq.predictor.fm_outcome) and its regime
input (arq.phy.n0_spread_db): what they do, and native parity (FM profile)."""

import numpy as np
import pytest

from data2g import codes, config, fmchannel, modem
from data2g.arq import phy as PHY
from data2g.arq import predictor as P

pytestmark = pytest.mark.skipif(config.PROFILE != "fm", reason="FM profile only")


def test_steady_noise_uses_the_static_threshold_and_fading_the_mobile_one():
    name = "16qam-r1/2"
    static, _, mobile, _ = P._FM_THR[name]
    assert P.fm_outcome(static, name, "w", 0.0) == pytest.approx(0.9)
    assert P.fm_outcome(mobile, name, "w", 2.0) == pytest.approx(0.9)
    # steady: a steeper waterfall than fading's
    assert P.fm_outcome(static - 2, name, "w", 0.0) < 0.4 < 0.7 < P.fm_outcome(mobile - 2, name, "w", 2.0)


def test_a_reading_on_another_band_moves_by_the_band_offsets():
    name = "qpsk-r1/3"
    t, off = P._FM_THR[name][0], P.FM_BAND_OFFSET_DB
    assert P.fm_outcome(t - off["w"] + off["n10"], name, "n10") == pytest.approx(0.9)
    assert P.fm_outcome(t, name, "w") == pytest.approx(0.9)


def _received(cond="mobile-urban", seed=3):
    spec = config.SUBMODES["qpsk-r1/2"]
    rng = np.random.default_rng(seed)
    sent = [rng.bytes(codes.payload_bytes(spec)) for _ in range(24 // spec.frames_per_cw)]
    x = np.concatenate([np.zeros(config.FS // 2), modem.modulate(sent, spec), np.zeros(config.FS)])
    ch = fmchannel.FmChannel(cond, "mic", 22.0, seed=seed, duration_s=len(x) / config.FS + 1, drive_dev_hz=1460.0)
    return modem.receive(ch.apply(x))


def test_the_noise_spread_tells_a_fading_path_from_a_steady_one():
    assert PHY.measure(_received("static"))["n0_spread_db"] < 0.7 <= PHY.measure(_received())["n0_spread_db"]


def test_native_measure_and_predictor_match(native, pure):
    r = _received()
    want, got = PHY.measure(r), native.phy.measure(r)
    assert got["n0_spread_db"] == pytest.approx(want["n0_spread_db"], rel=1e-6, abs=1e-6)
    for snr in (0.0, 9.5, 17.25, 30.0):
        for spread in (0.0, 0.99, 1.0, 3.0):
            for band in ("w", "n10"):
                m = dict(want, snr_est=snr, n0_spread_db=spread)
                py = P.predict_outcome(m, band, 0.5, 3.0)
                nat = native.arq.predict_outcome(m, band, 0.5, 3.0, None)
                for k, v in py.items():
                    assert nat[k][0] == pytest.approx(v[0], rel=1e-9, abs=1e-12), (k, snr, spread, band)
