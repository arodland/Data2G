"""data2g.singlecarrier: the prototype single-carrier modes (issue #555), end to end behind their switch."""

import os

import numpy as np
import pytest

from data2g import codes, front, hfchannel, modem
from data2g import singlecarrier as sc
from data2g.config import FS, PROFILE
from data2g.receiver import receive_any
from data2g.waveform import dsp

pytestmark = [pytest.mark.python_only("single-carrier modes: a prototype, not ported"),
              pytest.mark.skipif(PROFILE != "hf", reason="HF only: FM has no universal front")]


@pytest.fixture
def switched_on(monkeypatch):
    monkeypatch.setattr(sc, "ENABLED", True)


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
    assert (r["spec"].name, r["n_cw"]) == (name, 3)
    got = modem.decode_received(r)
    assert got.payloads == payloads and all(got.crc_ok) and abs(got.freq_offset - 17) < 0.5


def test_the_equalizer_wins_back_equal_fading_paths(switched_on):
    """Two equal paths 2 ms apart, 1 Hz of Doppler (MPP): notches 500 Hz apart, moving. The first pass alone leaves
    codewords undecoded; the iterations read them."""
    spec = sc.MODES["sc28-64-r5/6"]
    payloads, x = _burst(spec.name, 8, seed=1)
    r = receive_any(_heard(x, spec, 28, "mpp", seed=3), lead=FS)
    trace = []
    assert sc.decode(r, trace=trace) == [(p, True) for p in payloads]
    assert len(trace) > 1 and not trace[0]["ok"].all()


def test_occupied_bandwidth_and_peak(switched_on):
    """2800 Hz (FCC 97.307(f)) and 2400: what is outside is 26 dB under the mean power, here by a wide margin."""
    assert [round(b.width) for b in sc.BANDS.values()] == [2800, 2400]
    for spec in sc.MODES.values():
        _, x = _burst(spec.name, 8)
        P = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / FS)
        assert P[np.abs(f - spec.air.fc) > spec.air.width / 2].sum() / P.sum() < 1e-5
        body = x[-sc.body_samples(spec, 8) :]
        peak = np.max(dsp.envelope(body)) ** 2 / 2 / np.mean(body**2)
        assert 10 * np.log10(peak) < max(spec.headroom + 1.5, 2.5)


def test_off_by_default_a_station_hears_an_unknown_front(monkeypatch):
    assert sc.ENABLED == (os.environ.get("DATA2G_SINGLE_CARRIER") == "1")
    monkeypatch.setattr(sc, "ENABLED", False)
    assert min(sc.BY_FRONT) >= len(front.FAMILY_NAMES)  # reserved: no other burst opens with it
    with pytest.raises(KeyError):
        modem.modulate([b""], "sc28-64-r5/6")
    monkeypatch.setattr(sc, "ENABLED", True)
    x = _heard(_burst("sc28-16-r2/3", 2)[1], sc.MODES["sc28-16-r2/3"], 30)
    monkeypatch.setattr(sc, "ENABLED", False)
    assert receive_any(x, lead=FS) is None


def test_header_round_trip():
    seen = set()
    for spec in sc.MODES.values():
        for n in (1, 17, sc.MAX_CODEWORDS):
            v = sc.header_value(spec, n)
            assert sc.header_of(v, spec.band) == (spec, n)
            seen.add((spec.band, v))
    assert len(seen) == 3 * len(sc.MODES)
    assert sc.header_of(1 << sc.MODE_BITS + sc.COUNT_BITS, "s28") is None  # another version's


def test_header_copy_carries_a_burst_whose_first_faded(switched_on):
    spec = sc.MODES["sc28-16-r2/3"]
    payloads, x = _burst(spec.name, 8)
    y = _heard(x, spec, 25)
    start = FS // 2 + front.ofdm_samples()
    y[start : start + spec.air.samples(sc.SPAN + 2 * sc.NU + sc.HDR)] *= 0.03
    got = sc.read_header(y, start + spec.air.samples(sc.SPAN), 17.0, spec.air)
    assert got is not None and got[:2] == (spec, 8)


def test_no_header_in_noise(switched_on):
    y = np.random.default_rng(0).normal(size=4 * FS)
    assert all(sc.read_header(y, FS + 997 * i, 0.0, b) is None for b in sc.BANDS.values() for i in range(8))


def test_copies_combine_and_share_no_symbol():
    bits = np.arange(12).reshape(2, 6)
    sent = sc.repeat(bits, 2)
    assert (sc.gather(sent, 2) == 2 * bits).all()
    first, second = ({frozenset(p) for p in half.reshape(-1, 2).tolist()} for half in np.split(sent[0], 2))
    assert not first & second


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
    assert np.all(sc.trust(x, v, llr, pts, np.arange(len(x)) % 2, 2) <= 0.2)
    assert np.all(sc.trust(x, v, right, pts, np.arange(len(x)) % 2, 2) == 1.0)


def test_air_script_reads_its_own_bursts(switched_on):
    from scripts import single_carrier_air as air

    for n, mode in ((300, "sc24-8-r2/3"), (301, "w48-16qam-r1/2")):
        x = np.concatenate([np.zeros(FS), air.audio(n, mode), np.zeros(FS)])
        [(t, r)] = air.listen(x + np.random.default_rng(n).normal(scale=0.01, size=len(x)))
        assert abs(t - 1) < 0.01 and (r["mode"], r["n"], r["good"]) == (mode, n, r["sent"])


@pytest.mark.parametrize("tuned, swap", [(0.0, False), (1500.0, True)])
def test_air_script_reads_iq(switched_on, tmp_path, tuned, swap):
    """12 kHz I/Q, a station on the other sideband 10 dB up."""
    from scipy import signal
    from scipy.io import wavfile

    from scripts import single_carrier_air as air

    x = np.concatenate([np.zeros(FS), air.audio(7, "sc28-16-r2/3"), np.zeros(FS)])
    z = signal.hilbert(signal.resample_poly(x, 3, 2))
    t = np.arange(len(z)) / 12000
    rng = np.random.default_rng(0)
    lower = np.conj(signal.hilbert(signal.lfilter(*signal.butter(4, (500, 2500), "band", fs=12000), rng.normal(size=len(z)))))
    z = 0.1 * (z + 3 * lower) * np.exp(-2j * np.pi * tuned * t)
    iq = np.stack([z.imag, z.real] if swap else [z.real, z.imag], 1)
    wavfile.write(tmp_path / "iq.wav", 12000, np.clip(iq * 32767, -32768, 32767).astype(np.int16))
    y, fs = air.read_iq(tmp_path / "iq.wav", tuned, swap)
    [(_, r)] = air.listen(air.to_fs(y, fs))
    assert (r["mode"], r["n"], r["good"]) == ("sc28-16-r2/3", 7, r["sent"])


def test_windows(switched_on, monkeypatch):
    """Codewords dealt over windows: every symbol sent once, one window is codes.spread, and a burst reads."""
    spec = sc.MODES["sc24-16-r2/3"]
    bits = np.random.default_rng(0).integers(0, 2, (6, spec.sent_bits))
    assert np.array_equal(sc.spread(bits, spec), codes.spread(bits, spec.bits_per_cu))
    monkeypatch.setattr(sc, "WINDOW_S", 1.0)
    assert list(sc.windows(spec, 6)) == [2, 2, 2]
    assert np.array_equal(sc.despread(sc.spread(bits, spec), spec, 6), bits)
    owner = sc.deal(spec, 6)[1]
    assert [int(np.flatnonzero(owner == i)[-1]) for i in (0, 2, 5)] == [1918, 3838, 5759]
    payloads, x = _burst(spec.name, 6)
    r = receive_any(_heard(x, spec, 24, "mpp"), lead=FS)
    assert [p for p, ok in sc.decode(r) if ok] == payloads


def test_stream_reads_windows_as_they_arrive(switched_on, monkeypatch):
    """Each window is read from audio up to its own end: the same burst cut off there gives the same codewords."""
    monkeypatch.setattr(sc, "WINDOW_S", 1.0)
    spec = sc.MODES["sc24-16-r2/3"]
    payloads, x = _burst(spec.name, 6)
    y = _heard(x, spec, 24, "mpp")
    times = []
    r = receive_any(y, lead=FS)
    assert [p for p, ok in sc.stream(r, times=times) if ok] == payloads
    assert [n for *_, n in times] == [2, 4, 6]  # read in turn, nothing left for the end
    y[r["at"] + int((times[0][0] + 0.03) * FS) :] = 0
    assert [p for p, ok in sc.stream(r) if ok][:2] == payloads[:2]


def test_fft_equalizer_is_the_dense_one_nearly(switched_on, monkeypatch):
    """On a burst's first look, through a fading path: the same symbols to 3% of their error's power."""
    spec = sc.MODES["sc24-64-r3/4"]
    _, x = _burst(spec.name, 6)
    r = receive_any(_heard(x, spec, 28, "mpp"), lead=FS)
    gain, var = sc.clipper(spec)
    rx = sc.Rx(r["audio"], r["at"], r["cfo"], spec, 6, var, gain)
    a, v = sc.known_symbols(spec, 6), rx.is_data.astype(float)
    (x0, v0), (x1, v1) = rx.equalize_dense(a, v), rx.equalize(a, v)
    assert np.mean(np.abs(x1 - x0) ** 2) < 0.03 * np.mean(v0)
    assert np.mean(v1) == pytest.approx(np.mean(v0), rel=0.1)


def test_header_transform_is_the_correlation():
    r = np.random.default_rng(0).normal(size=(3, sc.HDR, 2)) @ [1, 1j]
    assert np.allclose(sc._against_headers(r), r @ sc.header_words().conj().T, atol=1e-4)


def test_budget_stops_the_passes(switched_on):
    spec = sc.MODES["sc24-64-r3/4"]
    _, x = _burst(spec.name, 4)
    r = receive_any(_heard(x, spec, 14, "mpp"), lead=FS)  # hopeless: every pass it may have
    for budget, passes in ((0, 1), (None, 3)):
        trace = []
        sc.decode(dict(r), 3, trace, budget)
        assert len(trace) == passes
