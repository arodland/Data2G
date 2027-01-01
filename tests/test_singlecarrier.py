"""data2g.singlecarrier: the prototype single-carrier modes (issue #555), end to end behind their switch."""

import dataclasses
import itertools
import os

import numpy as np
import pytest

from data2g import codes, constellation, front, hfchannel, modem
from data2g import singlecarrier as sc
from data2g.config import FS, PROFILE
from data2g.arq import phy
from data2g.receiver import Receiver, receive_any
from data2g.waveform import dsp

pytestmark = pytest.mark.skipif(PROFILE != "hf", reason="HF only: FM has no universal front")


def _burst(name, n, seed=0):
    rng = np.random.default_rng(seed)
    payloads = [rng.bytes(codes.payload_bytes(sc.MODES.get(name) or modem.SUBMODES[name])) for _ in range(n)]
    return payloads, modem.modulate(payloads, name)


def _heard(x, spec, pep_db, fading=None, cfo=17.0, seed=0):
    y = np.concatenate([np.zeros(FS // 2), x / sc.full_level(spec), np.zeros(FS // 2)])
    y = hfchannel.apply_channel(y, snr_db=None, freq_offset_hz=cfo, ppm=10, fading_preset=fading, seed=seed)
    return y + np.random.default_rng(seed + 1).normal(scale=np.sqrt(0.25 * FS / 2500 / 10 ** (pep_db / 10)), size=len(y))


@pytest.mark.parametrize("name", sc.MODES)
def test_every_mode_reads_back_through_front_and_header(name):
    payloads, x = _burst(name, 3)
    assert len(x) == round(sc.burst_seconds(sc.MODES[name], 3) * FS)
    r = receive_any(_heard(x, sc.MODES[name], 30), lead=FS)
    assert (r["spec"].name, r["n_cw"]) == (name, 3)
    got = modem.decode_received(r)
    assert got.payloads == payloads and all(got.crc_ok) and abs(got.freq_offset - 17) < 0.5


def test_the_equalizer_wins_back_equal_fading_paths():
    """Two equal paths 2 ms apart, 1 Hz of Doppler (MPP): notches 500 Hz apart, moving. The first pass alone leaves
    codewords undecoded; the iterations read them."""
    spec = sc.MODES["sc28-64-r5/6"]
    payloads, x = _burst(spec.name, 8, seed=1)
    r = receive_any(_heard(x, spec, 28, "mpp", seed=3), lead=FS)
    trace = []
    assert sc.decode(r, trace=trace) == [(p, True) for p in payloads]
    assert len(trace) > 1 and not trace[0]["ok"].all()


def test_steady_carriers_are_taken_out(monkeypatch, request):
    """One 20 dB under full scale, and a second: noise on every symbol of 64-QAM, or nothing once they are followed."""
    sent, x = _burst("sc24-64-r3/4", 4)
    y = _heard(x, sc.MODES["sc24-64-r3/4"], 28)
    y += 0.1 * sum(np.sin(2 * np.pi * f * np.arange(len(y)) / FS) for f in (1043.3, 1810.7))

    def good():
        return [p for p, ok in sc.decode(receive_any(y, lead=FS)) if ok]

    assert good() == sent
    if not request.config.getoption("--native"):  # (the C++ has its own LINES)
        monkeypatch.setattr(sc, "LINES", 0)
        assert good() == []


def test_occupied_bandwidth_and_peak():
    """2800 Hz (FCC 97.307(f)) and 2400: what is outside is 26 dB under the mean power, here by a wide margin."""
    assert [round(b.width) for b in sc.BANDS.values()] == [2800, 2400, 500]
    for spec in sc.MODES.values():
        _, x = _burst(spec.name, 8)
        if spec.band == "s5":  # (its front, n10's too, has 1e-4 past 500 Hz)
            x = x[front.ofdm_samples() :]
        P = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / FS)
        assert P[np.abs(f - spec.air.fc) > spec.air.width / 2].sum() / P.sum() < 1e-5
        body = x[-sc.body_samples(spec, 8) :]
        peak = np.max(dsp.envelope(body)) ** 2 / 2 / np.mean(body**2)
        assert 10 * np.log10(peak) < max(spec.headroom + 1.5, 2.5)


def test_no_other_burst_opens_with_its_front():
    assert min(sc.BY_FRONT) >= len(front.FAMILY_NAMES)


def test_header_round_trip():
    seen = set()
    for spec in sc.MODES.values():
        for n in (1, 17, sc.MAX_CODEWORDS):
            v = sc.header_value(spec, n)
            assert sc.header_of(v, spec.band) == (spec, n)
            seen.add((spec.band, v))
    assert len(seen) == 3 * len(sc.MODES)
    assert sc.header_of(1 << sc.MODE_BITS + sc.COUNT_BITS, "s28") is None  # another version's


def test_header_copy_carries_a_burst_whose_first_faded():
    spec = sc.MODES["sc28-16-r2/3"]
    payloads, x = _burst(spec.name, 8)
    y = _heard(x, spec, 25)
    start = FS // 2 + front.ofdm_samples()
    y[start : start + spec.air.samples(sc.SPAN + 2 * sc.NU + sc.HDR)] *= 0.03
    got = sc.read_header(y, start + spec.air.samples(sc.SPAN), 17.0, spec.air)
    assert got is not None and got[:2] == (spec, 8)


@pytest.mark.parametrize("heard_from", [0.0, 0.3, 1.0])
def test_a_missed_opening_is_found_by_its_second_copy(heard_from):
    """Without its front, and heard from the opening or later on (s): the receiver has just stopped transmitting, so the burst may
    have started before its audio does."""
    spec = sc.MODES["sc24-8-r2/3"]
    payloads, x = _burst(spec.name, 12)
    cut = front.ofdm_samples()
    y = _heard(x, spec, 30)[FS // 2 + cut + int(heard_from * FS):]
    rx = Receiver(dataclasses.replace(modem.Accept.of(), single_s=16.0))
    rx.words_cfo = 17.0
    got = [e for i in range(0, len(y), 800) for e in rx.feed(y[i:i + 800])]
    assert [k for k, _ in got if k != "partial"] == ["header", "burst"]
    head = got[0][1]
    assert head["spec"] is spec and head["n_cw"] == 12 and abs(head["start"] + int(heard_from * FS)) < 40
    decoded = modem.decode_received(got[-1][1]["rx"]).payloads
    assert sum(a == b for a, b in zip(decoded, payloads)) == 12


@pytest.mark.parametrize("name, cfo", [("sc24-8-r2/3", -141.0), ("sc24-4-r1/2", 61.0), ("sc5-8-r2/3", 133.0), ("sc5-4-r1/2", -35.0)])
def test_a_monitor_finds_a_burst_of_either_band_at_any_cfo(name, cfo):
    """Outside a session of its own (Receiver.words_wide): no front, and nothing known of who sends."""
    spec = sc.MODES[name]
    payloads, x = _burst(name, 2)
    x = hfchannel.apply_channel(np.pad(x[front.ofdm_samples():], (FS, FS)), snr_db=18.0, freq_offset_hz=cfo, seed=5)
    heard = {}
    for wide in (False, True):
        rx = Receiver(dataclasses.replace(modem.Accept.of(), single_s=16.0, single_bands=("s24", "s5")))
        rx.words_wide = wide
        heard[wide] = [e for i in range(0, len(x), 800) for k, e in rx.feed(x[i:i + 800]) if k == "burst"]
    assert not heard[False] and len(heard[True]) == 1
    head = heard[True][0]["header"]
    assert head["spec"] is spec and head["n_cw"] == 2 and abs(head["cfo"] - cfo) < 4
    assert sc.decode(heard[True][0]["rx"]) == [(p, True) for p in payloads]


def test_a_second_copy_is_not_a_first():
    """Told apart by its sign, wherever it is looked for."""
    spec, n_cw = sc.MODES["sc24-16-r3/4"], 14
    y = _heard(_burst(spec.name, n_cw)[1], spec, 30)
    first = FS // 2 + front.ofdm_samples() + spec.air.samples(sc.SPAN)
    for at in (first, first + spec.air.samples(spec.air.copy)):
        got = sc.read_header(y, at, 17.0, spec.air, sc.PAIR_NEAR, copies=1)
        assert got[:2] == (spec, n_cw) and abs(got[2] - first) < 8


def test_no_header_in_noise():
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


def test_air_script_reads_its_own_bursts():
    from scripts import single_carrier_air as air

    for n, mode in ((300, "sc24-8-r2/3"), (301, "w48-16qam-r1/2")):
        x = np.concatenate([np.zeros(FS), air.audio(n, mode), np.zeros(FS)])
        [(t, r)] = air.listen(x + np.random.default_rng(n).normal(scale=0.01, size=len(x)))
        assert abs(t - 1) < 0.01 and (r["mode"], r["n"], r["good"]) == (mode, n, r["sent"])


@pytest.mark.parametrize("tuned, swap", [(0.0, False), (1500.0, True)])
def test_air_script_reads_iq(tmp_path, tuned, swap):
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


def _stream(y, chunk=800, **k):
    """Audio through receiver.Receiver, `chunk` samples a feed: (its events, samples fed at each)."""
    rx = Receiver(dataclasses.replace(modem.Accept.of(), single_s=16.0), **k)
    return [(kind, ev, at + chunk) for at in range(0, len(y), chunk) for kind, ev in rx.feed(y[at : at + chunk])], rx


def test_a_receiver_reads_a_burst_as_it_arrives():
    """The same soft bits as from the whole burst at once; all but the last chunks looked at before its end."""
    spec = sc.MODES["sc24-16-r2/3"]
    payloads, x = _burst(spec.name, 16)
    y = _heard(x, spec, 24, "mpp")
    [(_, h, heard), (kind, ev, done)], _ = _stream(y)
    assert kind == "burst" and (h["spec"], h["n_cw"]) == (spec, 16)
    assert heard < 1.5 * FS  # the header's first copy was enough (the second ends at 1.9 s)
    assert done - FS / 2 - len(x) < 0.15 * FS
    whole = receive_any(y, lead=FS)
    assert np.allclose(ev["rx"]["turbo"].soft(), sc.turbo(whole).soft())
    assert modem.decode_received(ev["rx"]).payloads == payloads
    # the first look needs no audio past its chunk
    held = sc.Turbo(whole)
    held.first(y[: whole["at"] + int(4.0 * FS)], whole["at"], over=False)
    assert held.looked == 24  # of the 33 blocks in 4 s


@pytest.mark.parametrize("off", [568, 584, 592, 600])
def test_a_scan_that_ends_on_the_front(off):
    """The search hop that ends on a front's rising edge found it there, 6 Hz off, and the burst was lost."""
    payloads, x = _burst("sc24-16-r2/3", 3)
    y = np.concatenate([np.zeros(FS + off), x / sc.full_level(sc.MODES["sc24-16-r2/3"]), np.zeros(FS // 2)])
    [(_, h, _), (_, ev, _)], _ = _stream(y + np.random.default_rng(off).normal(scale=0.02, size=len(y)), 1000)
    assert abs(h["cfo"]) < 1 and abs(h["start"] - FS - off) < 8
    assert modem.decode_received(ev["rx"]).payloads == payloads


def test_a_burst_that_stops_is_let_go():
    spec = sc.MODES["sc24-16-r2/3"]
    _, x = _burst(spec.name, 28)
    y = np.concatenate([_heard(x, spec, 24)[: 3 * FS], np.random.default_rng(3).normal(scale=0.05, size=9 * FS)])
    events, rx = _stream(y)
    assert [(k, k == "burst" and e["rx"] is None) for k, e, _ in events] == [("header", False), ("burst", True)]
    assert not rx.busy and events[1][2] < 10 * FS  # (its header says 14 s)


def test_bursts_back_to_back_and_an_ofdm_one_after():
    parts = [_burst("sc24-8-r2/3", 3), _burst("sc28-16-r2/3", 5, 1), _burst("w48-16qam-r1/2", 3, 2)]
    y = np.concatenate([np.zeros(FS // 2)] + [x / np.max(np.abs(x)) for _, x in parts] + [np.zeros(FS // 2)])
    events, _ = _stream(y + np.random.default_rng(0).normal(scale=0.01, size=len(y)))
    assert [modem.decode_received(e["rx"]).payloads for k, e, _ in events if k == "burst"] == [p for p, _ in parts]


def test_a_station_that_does_not_ask_hears_none():
    y = _heard(_burst("sc24-8-r2/3", 3)[1], sc.MODES["sc24-8-r2/3"], 30)
    rx = Receiver(modem.Accept.of())
    assert rx.feed(y) == []


def test_modem_rx_reads_what_decode_reads():
    """The link's view of a burst: a slot at a time, each under its CRC mask, the passes run as slots fail."""
    spec = sc.MODES["sc28-64-r5/6"]
    payloads, x = _burst(spec.name, 8, seed=1)
    r = receive_any(_heard(x, spec, 28, "mpp", seed=3), lead=FS)
    rx = phy.ModemRx(dict(r), {})
    assert [rx.raw(i) for i in range(8)] == [[p] for p in payloads]
    assert 0 < rx._passes < sc.TURBO
    late = phy.ModemRx(dict(r), {}, dd_budget=0.0)
    assert sum(bool(late.raw(i)) for i in range(8)) < 8 and late._passes == 0


@pytest.mark.python_only("the clock is Python's; native/tests/test_singlecarrier.cpp has the C++ one")
def test_a_first_pass_far_too_slow_is_given_up(monkeypatch):
    spec = sc.MODES["sc28-64-r5/6"]
    payloads, x = _burst(spec.name, 8, seed=1)
    r = receive_any(_heard(x, spec, 28, "mpp", seed=3), lead=FS)
    clock = itertools.count()  # a second a look
    monkeypatch.setattr(phy.time, "monotonic", lambda: float(next(clock)))
    rx = phy.ModemRx(dict(r), {}, dd_budget=1.5)
    monkeypatch.setattr(sc.Turbo, "again", lambda *a: pytest.fail("the pass went on"))
    got = [rx.raw(i) for i in range(8)]
    assert rx._passes == 0 and all(g in ([], [p]) for g, p in zip(got, payloads)) and any(g == [] for g in got)


def test_resends_combine():
    """Two receptions of the same codewords, neither of which reads: another redundancy version, in other slots, the
    second time."""
    spec, rng = sc.MODES["sc24-16-r3/4"], np.random.default_rng(5)
    payloads = [rng.bytes(codes.payload_bytes(spec)) for _ in range(6)]
    masks = [(7, 0, seq) for seq in range(6)]
    store, got = {}, []
    for rv, order in ((0, range(6)), (1, (3, 4, 5, 0, 1, 2))):
        coded = np.stack([codes.encode(spec, payloads[i], rv, phy.mask_value(masks[i]), slot) for slot, i in enumerate(order)])
        x = sc.modulate_coded(coded, spec)
        r = receive_any(_heard(x, spec, 9.0, seed=rv), lead=FS)
        assert (r["spec"], r["n_cw"]) == (spec, 6)
        rx = phy.ModemRx(r, store)
        got.append([rx.decode(slot, masks[i], rv, masks[i]) == payloads[i] for slot, i in enumerate(order)])
    assert not any(got[0]) and all(got[1])


def test_fft_equalizer_is_the_dense_one_nearly(monkeypatch):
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


def test_header_is_on_the_datas_qpsk():
    qpsk = constellation.load("gray-qam4")
    assert np.allclose(sc.header_words()[0], qpsk[0])  # value 0 codes to zeros
    spec = sc.MODES["sc5-4-r1/2"]
    n = next(n for n in range(1, 65) if len(sc.layout(sc.n_data(spec, n), spec.air)[2]) > 1)
    a, (h1, h2) = sc.known_symbols(spec, n), sc.layout(sc.n_data(spec, n), spec.air)[2]
    want = sc.header_words()[sc.header_value(spec, n)]
    assert np.allclose(a[h1:h1 + sc.HDR], want) and np.allclose(a[h2:h2 + sc.HDR], -want)


def test_header_transform_is_the_correlation():
    r = np.random.default_rng(0).normal(size=(3, sc.HDR, 2)) @ [1, 1j]
    assert np.allclose(sc._against_headers(r), r @ sc.header_words().conj().T, atol=1e-4)


def test_budget_stops_the_passes():
    spec = sc.MODES["sc24-64-r3/4"]
    _, x = _burst(spec.name, 4)
    r = receive_any(_heard(x, spec, 14, "mpp"), lead=FS)  # hopeless: every pass it may have
    for budget, passes in ((0, 1), (None, 3)):
        trace = []
        sc.decode(dict(r), 3, trace, budget)
        assert len(trace) == passes


def test_a_sound_card_dropout_costs_only_its_own_stretch():
    """Digital silence over a whole chunk raised in Rx._fit: there was nothing to fit."""
    spec = sc.MODES["sc24-16-r3/4"]
    x = sc.modulate([bytes(codes.payload_bytes(spec))] * 20, spec)
    y, at = np.r_[x, np.zeros(FS)], front.ofdm_samples() + spec.air.samples(sc.SPAN)
    y += np.random.default_rng(0).normal(scale=0.01, size=len(y))
    for a, b in ((0, None), (3 * FS, 6 * FS)):
        z = y.copy()
        z[a:b] = 0
        r = dict(spec=spec, n_cw=20, cfo=0.0, audio=z, at=at)
        assert len(sc.decode(r, passes=2)) == 20 and np.isfinite(r["turbo"].soft()).all()
