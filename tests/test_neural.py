"""data2g.neural: the neural channel estimator, and phy.NeuralRx's second try without it."""

from pathlib import Path

import numpy as np
import pytest

from data2g import codes, hfchannel, modem, neural
from data2g.arq import phy as PHY
from data2g.arq import session as S
from data2g.arq.engine import Engine
from data2g.arq.link import Slot, TxBurst
from data2g.config import SUBMODES
from test_engine import link

pytestmark = pytest.mark.hf_only("the nets are for HF's scattered pilots")
KEY = 7


def heard(mode, n_cw, chan, snr, seed):
    """(payloads, what receive() was given, its Received) for a burst over hfchannel's `chan`."""
    rng = np.random.default_rng(seed)
    pl = [rng.bytes(codes.payload_bytes(SUBMODES[mode])) for _ in range(n_cw)]
    b = TxBurst(mode, [Slot((KEY, 0, i), 0, p) for i, p in enumerate(pl)], 0, front=False)
    x = np.concatenate([np.zeros(2400), PHY.tx_audio(b), np.zeros(2400)])
    y = hfchannel.apply_channel(x, snr_db=snr, fading_preset=hfchannel.ITU_PRESETS.get(chan, chan), seed=seed)
    return pl, y, modem.receive(y)


def reads(rx, pl):
    return [rx.decode(i, (KEY, 0, i), 0, None) == p for i, p in enumerate(pl)]


@pytest.mark.parametrize("setting", ["lite", "full"])
def test_nets_compute_what_was_trained(setting):
    """Against PyTorch's output for the same weights (full precision there, half here)."""
    with np.load(Path(__file__).parent / "data" / "neural_golden.npz") as d:
        x, want = d[f"{setting}_in"].astype(np.float32), d[f"{setting}_out"]
    got = getattr(neural, f"net_{setting}")(x, neural.weights(setting))
    assert got.shape == want.shape and np.abs(got - want).max() < 5e-3 * np.abs(want).max()


def test_off_and_bursts_the_nets_do_not_cover_are_untouched():
    _, y, r = heard("w48-qpsk-r1/2", 2, None, 20, 1)
    assert neural.refine(r, y, "off") is r
    assert neural.refine(None, y, "lite") is None
    cpm = dict(family="cpm")
    assert neural.refine(cpm, y, "lite") is cpm
    part = dict(r, frames_in=r["frames_in"] - 1)
    assert neural.refine(part, y, "lite") is part
    assert type(PHY.burst_rx(r, {})) is not PHY.NeuralRx
    with pytest.raises(ValueError):
        neural.refine(r, y, "on")
    with pytest.raises(ValueError):
        Engine("W1AW").channel_estimator = "on"


def test_the_net_reads_the_samples_the_lmmse_read():
    """The same receive window, the prefix samples folded into it (equalizer.window_fold) included."""
    _, y, r = heard("w48-16qam-r1/3", 2, None, 20, 1)
    assert r["fold"] and r["kc"] is not None
    np.testing.assert_allclose(neural._sending_order(neural.grids(r, y)["y"], r), r["raw"][:, 1:], atol=1e-5)


@pytest.mark.parametrize("setting", ["lite", "full"])
def test_fast_fading_reads_more(setting):
    """10 Hz Doppler (ITU high latitude): codewords the LMMSE's estimate loses."""
    without = with_ = 0
    for seed in range(4):
        pl, y, r = heard("w48-16qam-r1/3", 8, "hilat-m", 10, seed)
        without += sum(reads(PHY.ModemRx(dict(r), {}), pl))
        with_ += sum(reads(PHY.burst_rx(neural.refine(r, y, setting), {}), pl))
    assert with_ >= without + 4, (without, with_)


def test_what_the_net_spoils_is_read_without_it(monkeypatch):
    monkeypatch.setattr(PHY, "DD", False)  # (DD would mend it by itself, from the pilots)
    pl, y, r = heard("w48-qpsk-r1/2", 3, None, 10, 2)
    bad = neural.refine(r, y, "lite")
    bad["_soft"] = np.random.default_rng(0).normal(size=bad["_soft"].shape)  # a net gone wrong
    rx = PHY.burst_rx(bad, {})
    assert reads(rx, pl) == [True] * 3
    assert reads(PHY.burst_rx(dict(bad), {}, 0.0), pl) == [False] * 3  # DD's time is up: no second try
    assert reads(PHY.ModemRx({k: v for k, v in bad.items() if k != "lmmse"}, {}), pl) == [False] * 3
    assert rx.decode(0, (KEY + 1, 0, 0), 0, None) is None  # still under its own mask alone


def test_polar_modes_are_covered_with_no_second_try():
    """Acks and broadcast controls: the net's soft bits alone, so a failed control gets no more CRC checks than before."""
    pl, y, r = heard("ack-1f", 3, None, 10, 2)
    q = neural.refine(r, y, "lite")
    assert "lmmse" in q and reads(PHY.burst_rx(q, {}), pl) == [True] * 3
    bad = dict(q, _soft=np.random.default_rng(0).normal(size=np.shape(q["_soft"])))
    rx = PHY.burst_rx(dict(bad), {})
    alone = PHY.ModemRx({k: v for k, v in bad.items() if k != "lmmse"}, {})
    assert reads(rx, pl) == [False] * 3 and rx.raw(1) == alone.raw(1)


@pytest.mark.parametrize("setting", ["lite", "full"])
@pytest.mark.parametrize("mode", ["ack-1f", "n10-ack-4f"])
def test_fast_fading_reads_more_acks(mode, setting):
    without = with_ = 0
    for seed in range(12):
        try:
            pl, y, r = heard(mode, 2, "lowlat-d", 3 if mode == "ack-1f" else 0, seed)
        except modem.SyncError:
            continue
        if r["spec"].name != mode or r["n_cw"] != 2:
            continue
        without += sum(reads(PHY.ModemRx(dict(r), {}), pl))
        with_ += sum(reads(PHY.burst_rx(neural.refine(r, y, setting), {}), pl))
    assert with_ >= without + 3, (without, with_)


def test_a_codeword_that_fails_both_ways_combines_with_its_resend():
    store, alone = {}, 0
    for seed in range(40):
        pl, y, r = heard("w48-qpsk-r1/2", 1, None, -0.5, seed)
        key = ("k", seed)
        if PHY.burst_rx(neural.refine(r, y, "lite"), store).decode(0, (KEY, 0, 0), 0, key) is not None:
            continue
        assert set(store) == {key}  # one buffer, the net's
        b = TxBurst("w48-qpsk-r1/2", [Slot((KEY, 0, 0), 1, pl[0])], 0, front=False)
        x = np.concatenate([np.zeros(2400), PHY.tx_audio(b), np.zeros(2400)])
        y2 = hfchannel.apply_channel(x, snr_db=-0.5, seed=seed + 100)
        r2 = neural.refine(modem.receive(y2), y2, "lite")
        alone = PHY.burst_rx(r2, {}).decode(0, (KEY, 0, 0), 1, ("other",))
        assert alone is None
        assert PHY.burst_rx(r2, store).decode(0, (KEY, 0, 0), 1, key) == pl[0]
        return
    pytest.fail("no first try failed")


def test_a_session_with_the_net_at_both_ends(monkeypatch):
    used = []
    real = neural.estimate
    monkeypatch.setattr(neural, "estimate", lambda r, y, s: used.append(s) or real(r, y, s))
    a, b = Engine("W1AW", seed=1), Engine("K2XYZ", seed=2)
    a.channel_estimator, b.channel_estimator = "lite", "full"
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 14, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    up = np.random.default_rng(3).bytes(3000)
    a.session.write(up)
    got = bytearray()

    def done():
        got.extend(b.session.read())
        return len(got) >= len(up)

    assert link(a, b, 14, 120, done, seed=1) and bytes(got) == up
    if type(b).__module__ == "data2g.arq.engine":  # (the C++ engine calls its own)
        assert "full" in used
