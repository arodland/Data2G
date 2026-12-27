"""native/core/neural against data2g.neural: the estimate, and ModemRx's second try without it."""

import numpy as np
import pytest

from data2g import modem, neural
from data2g.arq import phy as PHY
from test_neural import KEY, heard, reads

pytestmark = pytest.mark.hf_only("the nets are for HF's scattered pilots")


@pytest.mark.parametrize("setting", ["lite", "full"])
@pytest.mark.parametrize("mode, n_cw, chan, snr", [("w48-qpsk-r1/2", 3, "hilat-m", 8), ("16qam-r1/2", 2, "mpd", 12),
                                                   ("n10-qpsk-r1/2", 2, "hilat-m", 10), ("n4-qpsk-r1/2", 1, "mpp", 10),
                                                   ("w48-256l-r5/8", 1, "mpg", 28),
                                                   ("ack-1f", 2, "mpd", 10), ("n4-ack-2f", 2, "mpp", 12)])
def test_estimate_matches(native, reference, mode, n_cw, chan, snr, setting):
    for seed in range(5):
        try:
            _, y, r = heard(mode, n_cw, chan, snr, seed)
        except modem.SyncError:
            continue
        if r["spec"].name != mode:
            continue
        h, mse = reference(neural, "estimate")(r, y, setting)
        hn, mn = native.neural.estimate(r, y, setting)
        assert hn.shape == h.shape and np.abs(hn - h).max() < 1e-4 * np.sqrt(np.mean(np.abs(h) ** 2))
        assert np.abs(mn - mse).max() < 5e-3 * (mse + r["est"]["n0"]).min()
        return
    pytest.fail("no burst received")


def test_what_the_net_spoils_is_read_without_it(native):
    """ModemRx on a burst with "lmmse": soft bits that read nothing, plain, stored and raw. No DD:
    it would mend it by itself, from the pilots."""
    pl, y, r = heard("w48-qpsk-r1/2", 3, None, 10, 2)
    bad = neural.refine(r, y, "lite")
    bad["_soft"] = np.random.default_rng(0).normal(size=np.shape(bad["_soft"]))
    rx = native.phy.ModemRx(dict(bad), {}, None, False)
    assert reads(rx, pl) == [True] * 3 and rx.converged(1, False) and rx.raw(2)
    store = {}
    rx = native.phy.ModemRx(dict(bad), store, None, False)
    assert rx.decode(0, (KEY, 0, 0), 0, ("k",)) == pl[0] and not store
    alone = native.phy.ModemRx({k: v for k, v in bad.items() if k != "lmmse"}, {}, None, False)
    assert reads(alone, pl) == [False] * 3


def test_polar_raw_gives_candidates_with_and_without_the_net(native, reference):
    pl, y, r = heard("ack-1f", 3, None, 10, 2)
    bad = neural.refine(r, y, "lite")
    bad["_soft"] = np.random.default_rng(0).normal(size=np.shape(bad["_soft"]))
    rx, py = native.phy.ModemRx(dict(bad), {}, None, False), reference(PHY, "NeuralRx")(dict(bad), {})
    assert reads(rx, pl) == [True] * 3
    assert pl[1] in [p[:len(pl[1])] for p in rx.raw(1)] and rx.raw(1) == py.raw(1)


def test_the_two_read_the_same_codewords(native, reference):
    """Weak fast-fading bursts, a resend combined: C++ and Python, codeword by codeword (marginal ones may differ)."""
    n = same = read = 0
    for seed in range(12):
        stores = {}, {}
        for t in range(2):
            try:
                pl, y, r = heard("w48-qpsk-r1/2", 4, "hilat-m", 5, seed if t == 0 else seed + 100)
            except modem.SyncError:
                continue
            q = neural.refine(r, y, "lite")
            rx = [reference(PHY, "NeuralRx")(dict(q), stores[0]), native.phy.ModemRx(dict(q), stores[1], None, True)]
            for i in range(4):
                got = [x.decode(i, (KEY, 0, i), 0, ("k", t, i)) for x in rx]
                n, same, read = n + 1, same + (got[0] == got[1]), read + (got[0] == pl[i])
    assert 0 < read < n and same >= n - 2, (n, same, read)
