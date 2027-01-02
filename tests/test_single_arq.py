"""The ARQ with the single-carrier modes (modes.SINGLE) on in every station, which DATA2G_SINGLE_CARRIER=1 makes the
default as data2g loads: without it these tests run in a pytest of their own."""

import itertools
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from data2g import config
from data2g import singlecarrier as sc
from data2g.arq import modes as MD
from data2g.arq import phy as PHY
from data2g.arq import policy as G
from data2g.arq import predictor as P
from data2g.receiver import receive_any
from data2g.arq.burst import Slot, TxBurst, ctl_mask, data_mask

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

if config.PROFILE == "fm":
    pytest.skip("HF only", allow_module_level=True)


def test_switched_on(request):
    if sc.DEFAULT_ON:
        return
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-n", "0", __file__]
                       + ["--native"] * bool(request.config.getoption("--native")),
                       env=dict(os.environ, DATA2G_SINGLE_CARRIER="1"), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]


@pytest.fixture(autouse=True)
def _needs_the_modes(request):
    if not sc.DEFAULT_ON and request.function is not test_switched_on:
        pytest.skip("in test_switched_on's own pytest")



def _reading(snr, spread=0.15, delay=0.5):
    return dict(snr_est=snr, spread_est=spread, delay_est_ms=delay, headroom=0.0, frames=16, n0_spread_db=0.0,
                **{f"mi_{c}": float(P.capacity(snr, c)) for c in P.CONSTS})


def _single(reading, heard="ack-4f", **view):
    sh = G.GearShifter(single=True)
    sh.observe(reading, heard, 0.0)
    sh.observe_energy(reading["snr_est"], 0.0)  # (as the engine does)
    data, hint, reply = sh.recommend(G.StationView(**view))
    return sh, G.decode(data), hint, G.decode(reply)


def test_the_model_asks_for_single_carrier():
    # With rate_margin=1 (default), sc24-256-r5/6 kicks in at ~35 dB instead of 33 dB
    modes = [_single(_reading(snr), heard="sc24-4-r1/2")[1] for snr in range(5, 38, 4)]
    assert all(MD.is_single(MD.MODES[m]) for m in modes)
    assert [MD.MODES[m].index for m in modes] == sorted(MD.MODES[m].index for m in modes) and modes[-1] == "sc24-256-r5/6"


def test_the_model_leaves_it_out():
    good = _reading(12)
    # a w48 burst through hilat-m at 19 dB, measured (session_data_sc2_loss.csv): 10 Hz of Doppler
    fast = dict(good, snr_est=9.1, spread_est=10.0, delay_est_ms=3.0, headroom=1.0, frames=80,
                **{f"mi_{c}": v for c, v in zip(P.CONSTS, (0.594, 0.325, 0.208, 0.153))})
    assert not MD.is_single(MD.MODES[_single(fast, heard="w48-16qam-r1/3")[1]])
    for cap in (0, 1):  # a narrower session has only its own band's
        mode = MD.MODES[_single(good, heard="w48-16qam-r1/3", cap=cap)[1]]
        assert mode in MD.allowed(cap) and (mode.band == "s5" or not MD.is_single(mode))
    assert MD.MODES[_single(good, heard="n10-16qam-r1/2", cap=0)[1]].band == "s5"
    sh = G.GearShifter()  # a peer without the modes
    sh.observe(good, "ack-4f", 0.0)
    assert not MD.is_single(MD.MODES[G.decode(sh.recommend(G.StationView())[0])])


def test_single_reading_is_the_same_signal_in_ofdm():
    """The same burst at the same peak reads the same PEP SNR whichever family it was heard in."""
    sh = G.GearShifter(single=True)
    sh.observe(_reading(10.0), "sc24-16-r2/3", 0.0)
    assert sh.measured_band == "s24"  # (what the outcome model is told)
    assert sh.measured["snr_est"] + G.pep_db(G.SINGLE_AS) == pytest.approx(10.0 + G.pep_db("sc24-16-r2/3"), abs=0.01)


def test_single_codes():
    assert all(MD.decode(MD.encode(m)) == m for m in MD.MODES)
    assert MD.encode("sc24-4-r1/12") > MD.REC_EXT and MD.decode(MD.REC_EXT) is None
    for cap in MD.CAP_HZ:  # without CAP_SINGLE on both sides: 1.0's codes
        assert all(MD.rec_code(i, cap, False) == i == MD.rec_number(i, cap, False) for i in range(len(MD.RECOMMEND_TABLE)))
    # with it, every mode data is sent in has a code of its own, but a 200 Hz one at 2400 Hz; the CPM floor's are 1.0's
    for cap in MD.CAP_HZ:
        names = [s.name for s in MD.allowed(cap)]
        no_code = {n for n in names if MD.rec_code(MD.encode(n), cap, True) == MD.REC_EXT}
        assert no_code == ({"ack-1f", "n4-ack-2f", "n4-ack-8f", "n4-16qam-r1/3"} if cap == 2 else set())
        assert all(MD.rec_code(i, cap, True) == i for i in range(9 if cap == 2 else 6))
        assert all(MD.rec_number(MD.rec_code(MD.encode(n), cap, True), cap, True) == MD.encode(n) for n in names if n not in no_code)
        assert {n[:4].rstrip("-") for n in names if MD.is_single(MD.MODES[n])} == {"sc24" if cap == 2 else "sc5"}


@pytest.mark.parametrize("cap", [0, 1, 2])
@pytest.mark.parametrize("single", [False, True])
def test_every_mode_reaches_the_peer_as_itself(cap, single):
    """Core.recommend, or T_REC_EXT: whatever the session's table, the peer reads the mode that was meant."""
    from test_arq import FakeRx

    from data2g.arq import link as L

    class Asks(G.GearShifter):
        rec = 0

        def recommend(self, station):
            return self.rec, 1, None

    pb = Asks()
    a = L.Station(0, Asks(), master=True, cap=cap, single=single)
    b = L.Station(1, pb, cap=cap, single=single)
    for m in MD.allowed(cap):
        if MD.is_single(m) and not single:
            continue
        pb.rec = MD.encode(m.name)
        for tx, rx in ((a, b), (b, a)):
            burst = tx.build()
            assert rx.handle(FakeRx(burst, random.Random(0), 0.0, {}, dict(mismatch=0)))
        assert MD.decode(a.peer_recommend) == m.name


class LossyPhy:
    """linksim.run's: whole bursts and single codewords lost at random, readings of a path that comes and goes."""

    def __init__(self, seed, p_burst, p_cw):
        self.rng, self.p_burst, self.p_cw = random.Random(seed), p_burst, p_cw

    def send(self, burst, t0):
        from test_arq import FakeRx

        spec, n = MD.MODES[burst.submode], len(burst.slots)
        end = t0 + MD.burst_seconds(spec, n)
        if self.rng.random() < self.p_burst:
            return end, None, None, None
        steady = self.rng.random() < 0.8
        r = _reading(self.rng.uniform(-4, 26), *((0.15, 0.5) if steady else (1.2, 2.5)))
        return (end, (t0 + 0.7, burst.submode, n),
                lambda store, stats, rng: FakeRx(burst, self.rng, self.p_cw, store, dict(mismatch=0)), r)


@pytest.mark.parametrize("seed", range(6))
def test_sessions_deliver_through_losses(seed):
    """Both ways at once, the mode changing with every reading; linksim.run checks what is delivered, byte for byte."""
    import linksim as L

    used = {}
    for i, (p_burst, p_cw) in enumerate(((0, 0), (0.1, 0.1))):
        r = L.run(G.GearShifter(), G.GearShifter(), None, [("a", 30000, None, 0), ("b", 10000, None, 0)],
                  seed=seed, horizon=4000.0, phy=LossyPhy(seed + 100 * i, p_burst, p_cw))
        assert r["complete"], r["reason"]
        used |= r["modes"]
    assert any(MD.is_single(MD.MODES[m]) for m in used)


def test_the_slowest_modes_carry_a_session(monkeypatch):
    import linksim as L

    recommend, turn = G.GearShifter.recommend, itertools.count()

    def slowest(self, station):
        data, hint, reply = recommend(self, station)
        return (MD.encode(("sc24-4-r1/12", "sc24-4-r1/6")[next(turn) // 2 % 2]) if self.single else data), hint, reply

    monkeypatch.setattr(G.GearShifter, "recommend", slowest)
    r = L.run(G.GearShifter(), G.GearShifter(), None, [("a", 8000, None, 0)], seed=1, horizon=2000.0, phy=LossyPhy(1, 0, 0.1))
    assert r["complete"] and {"sc24-4-r1/12", "sc24-4-r1/6"} <= set(r["modes"])


@pytest.mark.parametrize("caps", [None, 0])
def test_only_a_peer_that_has_the_modes_is_asked_for_them(caps, monkeypatch):
    import linksim as L
    from data2g.arq import session as S

    init = S.Session.__init__

    def without(self, call, *a, **k):
        init(self, call, *a, **k)
        if call == "K2XYZ" and caps is not None:
            self.caps = caps

    monkeypatch.setattr(S.Session, "__init__", without)
    a, b = G.GearShifter(), G.GearShifter()
    seen = []

    class Watch(LossyPhy):
        def send(self, burst, t0):
            seen.append((a.single, b.single))
            return super().send(burst, t0)

    r = L.run(a, b, None, [("a", 20000, None, 0)], seed=3, horizon=2000.0, phy=Watch(3, 0, 0))
    assert r["complete"] and any(m.startswith("sc24") for m in r["modes"]) == (caps is None)
    assert seen[-1] == ((True, True) if caps is None else (False, False))


@pytest.mark.parametrize("name,preset,pep", [("sc24-4-r1/6", None, 4), ("sc24-4-r1/3", None, 6), ("sc24-16-r2/3", "mpg", 22), ("sc24-8-r1/2", "mpp", 20)])
def test_on_air_and_back(name, preset, pep):
    """A burst as the engine sends it: at full scale, its codewords decoded, the path read for what it is."""
    from data2g import codes, hfchannel

    spec, rng = MD.MODES[name], np.random.default_rng(4)
    burst = TxBurst(name, [Slot(ctl_mask(0, 0, 5) if i == 0 else data_mask(0, i, 5), 0, rng.bytes(codes.payload_bytes(spec)))
                           for i in range(6)], 0, 2)
    assert PHY.has_front(burst)
    bare = TxBurst(name, burst.slots, 0, 2, front=False)  # toward a CAP_NOFRONT peer
    assert PHY.has_front(bare) == MD.keeps_front(spec) == (spec.index < 2)
    for b in (burst, bare):
        assert len(PHY.tx_audio(b)) == pytest.approx(MD.burst_seconds(spec, 6, front=b.front) * config.FS, abs=1)
    x = PHY.full_scale(PHY.tx_audio(burst), burst)
    assert len(x) == pytest.approx(MD.burst_seconds(spec, 6) * config.FS, abs=1) and 0.97 < np.max(np.abs(x)) <= 1
    y = hfchannel.apply_channel(np.pad(x, 4000), snr_db=None, fading_preset=preset, seed=4)
    y = y + rng.normal(scale=np.sqrt(0.25 * config.FS / config.SNR_REF_BW_HZ / 10 ** (pep / 10)), size=len(y))
    r = receive_any(y, lead=8000)
    rx = PHY.ModemRx(r, {})
    assert [rx.decode(i, s.mask_id, 0, None) for i, s in enumerate(burst.slots)] == [s.payload for s in burst.slots]
    m = PHY.measure(r)
    assert set(m) >= {"snr_est", "spread_est", "delay_est_ms", "headroom", "frames", *(f"mi_{c}" for c in P.CONSTS)}
    assert m["spread_est"] <= 4.0  # (at most 1 Hz)
    if preset is None:
        assert m["snr_est"] + G.pep_db(name) == pytest.approx(pep, abs=1.5)


def _ofdm_through(intf):
    from data2g import codes, interference

    name = "w48-16qam-r1/2"
    rng, spec = np.random.default_rng(2), MD.MODES[name]
    burst = TxBurst(name, [Slot(ctl_mask(0, 0, 5) if i == 0 else data_mask(0, i, 5), 0, rng.bytes(codes.payload_bytes(spec)))
                           for i in range(6)], 0, 2)
    x = np.pad(PHY.full_scale(PHY.tx_audio(burst), burst), 4000)
    sigma = np.sqrt(0.25 * config.FS / config.SNR_REF_BW_HZ / 10 ** 1.7)  # 17 dB at the peak
    y = x + rng.normal(scale=sigma, size=len(x)) + interference.Interference(
        interference.Spec(qrm=(interference.Qrm(*intf),)), 1, 60.0).render(0.0, len(x), sigma)
    return PHY.measure(receive_any(y, lead=8000))


def test_interference_ofdm_reads_beside():
    """400 Hz of noise 20 dB over the floor at the band's edge: OFDM's SNR is the other carriers', a single carrier's the lot's."""
    clean, edge, tone = (_ofdm_through(q) for q in (("noise", 2400, 400, -60, 60, 1.0), ("noise", 2400, 400, 20, 60, 1.0),
                                                    ("carrier", 800, 50, 25, 60, 1.0)))
    assert "uneven" not in clean and "uneven" not in tone  # (a steady carrier is taken out: singlecarrier.without_lines)
    assert edge["snr_est"] == pytest.approx(clean["snr_est"], abs=2)
    assert edge["uneven"].keys() == {"s24"}  # (sc5 is clear of it)
    assert edge["uneven"]["s24"] == pytest.approx(10 * np.log10(1 + 100 * 400 / 2400), abs=2.5)
    asked = []
    for m in (edge, {k: v for k, v in edge.items() if k != "uneven"}):
        sh = G.GearShifter(use_cpm=True)
        sh.single = True
        sh.observe(m, "w48-16qam-r1/2", 0.0)
        asked.append(MD.decode(sh.recommend(G.StationView(cap=2))[0]))
    assert MD.is_single(MD.MODES[asked[1]]) and G.MODE_THRESHOLDS[asked[0]][0] < G.MODE_THRESHOLDS[asked[1]][0]


@pytest.mark.parametrize("nofront", [True, False])
def test_engines_stream_a_transfer(tmp_path, monkeypatch, nofront):
    """Two stations sample by sample (engine, streaming receiver, the turnaround's decode budget), the bursts toward b
    without their fronts if it says so."""
    import json

    from data2g.arq import session as S
    from data2g.arq.engine import Engine
    from test_engine import link

    a, b = Engine("W1AW", record_dir=tmp_path / "a", seed=1), Engine("K2XYZ", record_dir=tmp_path / "b", seed=2)
    a.set_nofront(nofront), b.set_nofront(nofront)
    sent = []
    tx_audio = PHY.tx_audio
    for m in MD.MODES:  # each mode's peak is measured once, on a burst of its own: not one of those sent
        G.pep_db(m)
    monkeypatch.setattr(PHY, "tx_audio", lambda burst, *x, **k: (sent.append((burst.submode, PHY.has_front(burst))), tx_audio(burst, *x, **k))[1])
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 12, 30, lambda: a.session.state == b.session.state == S.CONNECTED, seed=1)
    data, got, back = np.random.default_rng(3).bytes(12000), bytearray(), bytearray()
    a.session.write(data)
    b.session.write(data[:3000])  # (a, the caller, has heard no session burst before the first of these)

    def done():
        got.extend(b.session.read())
        back.extend(a.session.read())
        return len(got) >= len(data) and len(back) >= 3000

    assert link(a, b, 12, 90, done, seed=2) and bytes(got) == data
    assert bytes(back) == data[:3000] and a.session.station.stats.get("timeouts", 0) == 0
    heard = [json.loads(line) for line in open(tmp_path / "b" / "events.jsonl") if '"kind": "rx"' in line]
    single = [e for e in heard if e["submode"].startswith("sc24")]
    assert {f for m, f in sent if m.startswith("sc24")} == {not nofront}
    assert single and not any(e["lost"] for e in single) and {e["lock"] if isinstance(e["lock"], str) else e["lock"]["kind"] for e in single} == {"single"}


@pytest.mark.parametrize("mode", ["sc28-16-r2/3", "sc24-16-r2/3"])
def test_a_station_takes_only_the_bands_its_sessions_know(mode, caplog, request):
    """A lock on a 2800 Hz mode, true or false, used to end the session: nothing there can name it."""
    from data2g import codes, modem
    from data2g.arq.engine import Engine

    spec, rng = sc.MODES[mode], np.random.default_rng(0)
    x = modem.modulate([rng.bytes(codes.payload_bytes(spec)) for _ in range(4)], mode) / sc.full_level(spec) / 2
    y = np.pad(x, (config.FS, config.FS)) + rng.normal(size=len(x) + 2 * config.FS) * 0.005
    e, heard = Engine("W1AW"), []
    e.listen()
    on_header = e.session.on_header
    e.session.on_header = lambda name, n_cw, t: (heard.append(name), on_header(name, n_cw, t))
    for i in range(0, len(y) - 159, 160):
        e.step(y[i:i + 160])
    assert "session dropped" not in caplog.text and e.session.state == "listen"
    if not request.config.getoption("--native"):  # (the C++ engine calls its own session)
        assert heard == ([mode] if mode in MD.MODES else [])
