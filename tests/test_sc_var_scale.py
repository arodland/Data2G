"""modem.SC_VAR_SCALE: the soft bits' variance scaled down where the pilots' leave-one-out error is under
its prediction (10 Hz fading), left alone where it isn't, and the snr_est reading unchanged."""

import numpy as np
import pytest

from data2g import modem
from test_neural import heard

pytestmark = pytest.mark.hf_only("HF's scattered pilots")


def received(monkeypatch, on, *a):
    monkeypatch.setattr(modem, "SC_VAR_SCALE", on)
    return heard(*a)[2]["est"]


@pytest.mark.parametrize("chan, snr, scaled", [("hilat-m", 10, True), (None, 10, False)])
def test_scaled_where_the_pilots_say_so(monkeypatch, chan, snr, scaled):
    n = 0
    for seed in range(4):
        off, on = (received(monkeypatch, v, "w48-qpsk-r1/2", 3, chan, snr, seed) for v in (False, True))
        # (--native: one side in C++, the other in Python, so equal to the last digits)
        assert on["n0_snr"] == pytest.approx(off["n0_snr"], rel=1e-9)  # the readings as before
        assert np.allclose(on["h"], off["h"])  # the filter as before
        k = on["n0"] / off["n0"]
        assert k <= 1 + 1e-9 and np.allclose(on["mse"], off["mse"] * k) and on["clip_ratio"] == pytest.approx(off["clip_ratio"] * k)
        n += k < 0.95
    assert (n >= 3) if scaled else (n == 0)


def test_narrow_bands_left_alone(monkeypatch):
    off, on = (received(monkeypatch, v, "n10-qpsk-r1/2", 2, "hilat-m", 10, 1) for v in (False, True))
    assert on["n0"] == pytest.approx(off["n0"], rel=1e-9) and np.allclose(on["mse"], off["mse"])
