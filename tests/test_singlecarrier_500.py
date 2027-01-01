"""The 500 Hz modes, sc5-* (docs/single-carrier-500hz-study.md): what is theirs alone; the rest is test_singlecarrier.py's."""

import dataclasses

import numpy as np
import pytest

from data2g import codes, front, hfchannel, modem
from data2g import singlecarrier as sc
from data2g.arq import phy as PHY
from data2g.config import FS, PROFILE
from data2g.receiver import Receiver, receive_any

pytestmark = pytest.mark.skipif(PROFILE != "hf", reason="HF only: FM has no universal front")
MODES = {n: s for n, s in sc.MODES.items() if s.band == "s5"}


def _burst(name, n, pep_db, fading=None, cfo=17.0, seed=0, bare=False):
    """(payloads, audio 1 s in): a burst at full scale through a path into noise."""
    spec, rng = sc.MODES[name], np.random.default_rng(seed)
    payloads = [rng.bytes(codes.payload_bytes(spec)) for _ in range(n)]
    x = modem.modulate(payloads, name) / sc.full_level(spec)
    if bare:
        x[: front.ofdm_samples()] = 0
    y = hfchannel.apply_channel(np.pad(x, (FS, FS // 2)), snr_db=None, freq_offset_hz=cfo, ppm=10, fading_preset=fading, seed=seed)
    return payloads, y + rng.normal(scale=np.sqrt(0.25 * FS / 2500 / 10 ** (pep_db / 10)), size=len(y))


@pytest.mark.parametrize("name", MODES)
def test_every_mode_reads_back(name):
    payloads, y = _burst(name, 3, 28)
    r = receive_any(y, lead=2 * FS)
    assert (r["spec"].name, r["n_cw"]) == (name, 3)
    assert sc.decode(r) == [(p, True) for p in payloads] and abs(r["cfo"] - 17) < 0.5


@pytest.mark.parametrize("name", ["sc5-4-r1/3", "sc5-16-r2/3"])
@pytest.mark.parametrize("fading", [None, "mpg"])
def test_snr_read_is_the_paths(name, fading):
    """Its short words' fit took the noise for 2 to 8 dB less than it was: read beside the band too."""
    got = [PHY.measure(receive_any(_burst(name, 3, pep, fading, seed=3)[1], lead=2 * FS))["snr_est"] for pep in (17, 27)]
    wide = [PHY.measure(receive_any(_burst("sc24-16-r2/3", 12, pep, fading, seed=3)[1], lead=2 * FS))["snr_est"] for pep in (17, 27)]
    assert np.abs(np.array(got) - wide).max() < 2


def test_width():
    for spec in MODES.values():
        x = modem.modulate(_burst(spec.name, 4, 30)[0], spec.name)[front.ofdm_samples() :]
        p, f = np.abs(np.fft.rfft(x)) ** 2, np.fft.rfftfreq(len(x), 1 / FS)
        assert spec.air.width == 500 and p[np.abs(f - 1500) > 250].sum() < 1e-4 * p.sum()


@pytest.mark.python_only("the C++ has the frame compiled in")
def test_a_short_word_needs_the_longer_frame(monkeypatch):
    """Two equal paths 2 ms apart. With the word alone for a guard, as the wide bands have it, most is lost."""
    payloads, y = _burst("sc5-16-r3/4", 4, 24, "mpp", seed=2)
    r = receive_any(y, lead=2 * FS)
    assert sc.decode(dict(r)) == [(p, True) for p in payloads]
    monkeypatch.setitem(sc.BANDS, "s5", dataclasses.replace(sc.BANDS["s5"], guard=0))
    assert sum(ok for _, ok in sc.decode(r)) < 4


def test_the_header_is_read_where_the_fronts_cfo_is_off():
    _, y = _burst("sc5-4-r1/3", 1, 6, cfo=3.0)
    at, band = FS + front.ofdm_samples() + sc.BANDS["s5"].samples(sc.BANDS["s5"].span), sc.BANDS["s5"]
    alone, (found, cfo) = sc.read_header(y, at, 0.0, band), sc._read_near(y, at, 0.0, band)
    assert found[:2] == (sc.MODES["sc5-4-r1/3"], 1) and abs(cfo - 3) < 1
    assert alone is None or alone[3] < 0.6 * found[3]


@pytest.mark.parametrize("bare", [False, True])
def test_streamed(bare):
    """With its front, or by its opening words near the peer's CFO; the same codewords as from the whole."""
    payloads, y = _burst("sc5-8-r2/3", 3, 16, "mpp", seed=4, bare=bare)
    a = modem.Accept.of()
    rx = Receiver(modem.Accept(a.max_cw, a.min_score, single_s=16.0))
    rx.words_band, rx.words_cfo = "s5", 15.0 if bare else None
    got = [ev for at in range(0, len(y), 800) for k, ev in rx.feed(y[at : at + 800]) if k == "burst"]
    assert len(got) == 1 and (got[0]["header"].get("front") is False) == bare
    assert sc.decode(got[0]["rx"]) == [(p, True) for p in payloads]


def test_no_words_in_noise():
    y = np.random.default_rng(0).normal(size=20 * FS)
    band = sc.BANDS["s5"]
    assert all(sc.find_words(y, lo, lo + 2000, 0.0, band, 60.0) is None for lo in range(0, 18 * FS, 2000))


@pytest.mark.parametrize("heard_from", [0.0, 0.3, 1.2])
def test_a_missed_opening_is_found_by_its_second_copy(heard_from):
    """As the wide bands' (test_singlecarrier.py). The words are 16 symbols of 112 here: only the sign tells the copies apart."""
    payloads, y = _burst("sc5-8-r2/3", 5, 24, seed=5, bare=True)
    cut = FS + front.ofdm_samples() + int(heard_from * FS)
    a = modem.Accept.of()
    rx = Receiver(modem.Accept(a.max_cw, a.min_score, single_s=16.0))
    rx.words_band, rx.words_cfo = "s5", 15.0
    got = [ev for at in range(cut, len(y), 800) for k, ev in rx.feed(y[at : at + 800]) if k == "burst"]
    assert len(got) == 1 and abs(got[0]["header"]["start"] + int(heard_from * FS)) < 80
    assert sum(ok for _, ok in sc.decode(got[0]["rx"])) == 5


@pytest.mark.parametrize("seed", [128, 136, 146])
def test_the_known_words_are_not_taken_for_carriers(seed):
    """Data whose known words, the same every 48 symbols, showed as a steady carrier: taken out, it cost every codeword."""
    payloads, y = _burst("sc5-64-r5/6", 2, 30, seed=seed)
    assert sc.decode(receive_any(y, lead=2 * FS)) == [(p, True) for p in payloads]


def test_a_carrier_is_still_taken_out(reference):
    """At a known word's own repeat rate too, where the search must not take the words for it."""
    band, rng = sc.BANDS["s5"], np.random.default_rng(3)
    rate, look = sc.OS * band.rate, np.ones(2400)
    look[(np.arange(2400) // sc.OS) % (band.nu + band.nd) < band.nu] = 0.0
    t = np.arange(2400) / rate
    for f in (70.3, 3 * band.rate / (band.nu + band.nd)):
        z = (rng.normal(size=2400) + 1j * rng.normal(size=2400)) / np.sqrt(2)
        tone = 0.5 * np.exp(2j * np.pi * f * t)
        left = reference(sc, "without_lines")(z + tone, rate, look) - z
        assert np.mean(np.abs(left) ** 2) < 0.1 * np.mean(np.abs(tone) ** 2)
