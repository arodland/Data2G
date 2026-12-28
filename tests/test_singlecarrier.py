"""data2g.singlecarrier: the prototype single-carrier modes (issue #555), end to end behind their switch."""

import numpy as np
import pytest

from data2g import codes, config, hfchannel, modem
from data2g import singlecarrier as sc
from data2g.config import FS
from data2g.receiver import receive_any
from data2g.waveform import dsp

pytestmark = pytest.mark.python_only("single-carrier modes: a prototype, not ported")


def _clear():
    modem._valid_words.cache_clear()
    modem._valid_signs.cache_clear()


@pytest.fixture
def switched_on(monkeypatch):
    monkeypatch.setattr(sc, "ENABLED", True)
    _clear()  # both cache the header's valid words
    yield
    monkeypatch.undo()
    _clear()


def _burst(name, n, seed=0):
    rng = np.random.default_rng(seed)
    payloads = [rng.bytes(codes.payload_bytes(sc.MODES[name])) for _ in range(n)]
    return payloads, modem.modulate(payloads, name)


def _heard(x, spec, pep_db, fading=None, cfo=17.0, seed=0):
    y = np.concatenate([np.zeros(FS // 2), x / sc.full_level(spec), np.zeros(FS // 2)])
    y = hfchannel.apply_channel(y, snr_db=None, freq_offset_hz=cfo, ppm=10, fading_preset=fading, seed=seed)
    return y + np.random.default_rng(seed + 1).normal(scale=np.sqrt(0.25 * FS / 2500 / 10 ** (pep_db / 10)), size=len(y))


@pytest.mark.parametrize("name", sc.MODES)
def test_every_mode_reads_back_through_front_and_header(switched_on, name):
    payloads, x = _burst(name, 3)
    assert len(x) == round(sc.burst_seconds(sc.MODES[name], 3) * FS)
    r = receive_any(_heard(x, sc.MODES[name], 30), lead=FS)
    assert (r["spec"].name, r["n_cw"]) == (name, 3) and abs(r["cfo"] - 17) < 1
    got = modem.decode_received(r)
    assert got.payloads == payloads and all(got.crc_ok)


def test_the_equalizer_wins_back_equal_fading_paths(switched_on):
    """Two equal paths 2 ms apart, 1 Hz of Doppler (MPP): notches 500 Hz apart, moving. The first pass alone leaves
    codewords undecoded; the iterations read them."""
    spec = sc.MODES["sc-64-r3/4"]
    payloads, x = _burst(spec.name, 8, seed=1)
    r = receive_any(_heard(x, spec, 25, "mpp", seed=3), lead=FS)
    trace = []
    assert sc.decode(r, trace=trace) == [(p, True) for p in payloads]
    assert len(trace) > 1 and not trace[0]["ok"].all()


def test_occupied_bandwidth_and_peak(switched_on):
    """2800 Hz (FCC 97.307(f)): what is outside is 26 dB under the mean power, here by a wide margin."""
    for spec in sc.MODES.values():
        _, x = _burst(spec.name, 8)
        P = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / FS)
        assert P[np.abs(f - sc.FC) > 1400].sum() / P.sum() < 1e-5
        body = x[-sc.body_samples(spec, 8) :]
        peak = np.max(dsp.envelope(body)) ** 2 / 2 / np.mean(body**2)
        assert 10 * np.log10(peak) < spec.headroom + 1.5


def test_off_by_default_the_header_word_is_not_valid():
    assert not sc.ENABLED
    words = {modem._split(int(w) >> 6, sc.HEADER[0])[0] for w in modem._valid_words(sc.HEADER[0])}
    assert sc.HEADER[1] not in words
    assert sc.HEADER not in config.BY_INDEX
    with pytest.raises(KeyError):
        modem.modulate([b""], "sc-64-r3/4")


def test_header_count_round_trip():
    for spec in sc.MODES.values():
        for n in (1, sc.MAX_CODEWORDS):
            assert sc.header_of(spec.index * sc.MAX_CODEWORDS + n) == (spec, n)


def test_trust_discounts_a_decoder_that_is_surer_than_it_is_right():
    from data2g import constellation

    rng = np.random.default_rng(0)
    pts = constellation.gray_qam(4)
    n, var = 4000, 0.05
    bits = rng.integers(0, 2, (n, 4))
    x = constellation.modulate(bits.reshape(-1), pts)
    x = x + np.sqrt(var / 2) * (rng.normal(size=n) + 1j * rng.normal(size=n))
    wrong = rng.random((n, 4)) < 0.25
    llr = 8.0 * (1 - 2.0 * (bits ^ wrong))  # says 8, is worth log(3) = 1.1
    right = 8.0 * (1 - 2.0 * bits)
    v = np.full(n, var)
    assert np.all(sc.trust(x, v, llr, pts, 2) <= 0.2)
    assert np.all(sc.trust(x, v, right, pts, 2) == 1.0)
