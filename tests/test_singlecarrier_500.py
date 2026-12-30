"""The 500 Hz study's modes (data2g.singlecarrier STUDY, docs/single-carrier-500hz-study.md), behind DATA2G_SC500. The switch is read
at import, so the tests that need it run in a pytest of their own (test_with_the_switch_on)."""

import dataclasses
import os
import subprocess
import sys

import numpy as np
import pytest

from data2g import codes, front, hfchannel, modem
from data2g import singlecarrier as sc
from data2g.config import FS, PROFILE
from data2g.receiver import Receiver, receive_any

pytestmark = pytest.mark.skipif(PROFILE != "hf", reason="HF only: FM has no universal front")
on = pytest.mark.skipif(not sc.STUDY, reason="DATA2G_SC500 is off")


@pytest.mark.skipif(bool(sc.STUDY), reason="DATA2G_SC500 is on")
def test_off_there_are_none():
    assert set(sc.BANDS) == {"s24", "s28"} and 6 not in sc.BY_FRONT and all(m.startswith(("sc24", "sc28")) for m in sc.MODES)
    b = sc.BANDS["s24"]
    assert (b.nu, b.nd, b.hdr, b.frame, b.guard, b.hdr_cfo, b.skirts) == (sc.NU, sc.ND, sc.HDR, sc.NU + sc.ND, 0, (0.0,), False)


@pytest.mark.skipif(bool(sc.STUDY), reason="DATA2G_SC500 is on")
def test_with_the_switch_on(request):
    native = ["--native"] if request.config.getoption("--native") else []
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *native, __file__], env=os.environ | {"DATA2G_SC500": "1"},
                       capture_output=True, text=True)
    assert r.returncode == 0 and " passed" in r.stdout, r.stdout[-3000:] + r.stderr[-1000:]


def _burst(name, n, pep_db, fading=None, cfo=17.0, seed=0, bare=False):
    """(payloads, audio 1 s in): a burst at full scale through a path into noise."""
    spec, rng = sc.MODES[name], np.random.default_rng(seed)
    payloads = [rng.bytes(codes.payload_bytes(spec)) for _ in range(n)]
    x = modem.modulate(payloads, name) / sc.full_level(spec)
    if bare:
        x[: front.ofdm_samples()] = 0
    y = hfchannel.apply_channel(np.pad(x, (FS, FS // 2)), snr_db=None, freq_offset_hz=cfo, ppm=10, fading_preset=fading, seed=seed)
    return payloads, y + rng.normal(scale=np.sqrt(0.25 * FS / 2500 / 10 ** (pep_db / 10)), size=len(y))


@on
@pytest.mark.parametrize("name", sc.STUDY)
def test_every_mode_reads_back(name):
    payloads, y = _burst(name, 3, 28)
    r = receive_any(y, lead=2 * FS)
    assert (r["spec"].name, r["n_cw"]) == (name, 3)
    assert sc.decode(r) == [(p, True) for p in payloads] and abs(r["cfo"] - 17) < 0.5


@on
def test_width():
    for spec in sc.STUDY.values():
        x = modem.modulate(_burst(spec.name, 4, 30)[0], spec.name)[front.ofdm_samples() :]
        p, f = np.abs(np.fft.rfft(x)) ** 2, np.fft.rfftfreq(len(x), 1 / FS)
        assert spec.air.width == 500 and p[np.abs(f - 1500) > 250].sum() < 1e-4 * p.sum()


@on
def test_a_short_word_needs_the_longer_frame(monkeypatch):
    """Two equal paths 2 ms apart. With the word alone for a guard, as the wide bands have it, most is lost."""
    payloads, y = _burst("sc5-16-r3/4", 4, 24, "mpp", seed=2)
    r = receive_any(y, lead=2 * FS)
    assert sc.decode(dict(r)) == [(p, True) for p in payloads]
    monkeypatch.setitem(sc.BANDS, "s5", dataclasses.replace(sc.BANDS["s5"], guard=0))
    assert sum(ok for _, ok in sc.decode(r)) < 4


@on
def test_the_header_is_read_where_the_fronts_cfo_is_off():
    _, y = _burst("sc5-4-r1/3", 1, 6, cfo=3.0)
    at, band = FS + front.ofdm_samples() + sc.BANDS["s5"].samples(sc.BANDS["s5"].span), sc.BANDS["s5"]
    alone, (found, cfo) = sc.read_header(y, at, 0.0, band), sc._read_near(y, at, 0.0, band)
    assert found[:2] == (sc.MODES["sc5-4-r1/3"], 1) and abs(cfo - 3) < 1
    assert alone is None or alone[3] < 0.6 * found[3]


@on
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


@on
def test_no_words_in_noise():
    y = np.random.default_rng(0).normal(size=20 * FS)
    band = sc.BANDS["s5"]
    assert all(sc.find_words(y, lo, lo + 2000, 0.0, band, 60.0) is None for lo in range(0, 18 * FS, 2000))


@on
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
