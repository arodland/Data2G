"""Two live stacks (data2g.arq.engine) back to back through a noisy channel,
on the sample clock: connect, data both ways, disconnect."""

import numpy as np
import pytest

from data2g import front
from data2g.arq import frames as F
from data2g.arq import phy as PHY
from data2g.arq import session as S
from data2g.arq.engine import Engine
from data2g.arq.modes import BW_NAME
from data2g.arq.policy import ROBUST_MODES
from data2g.config import FM_TX_PEAK, FS, PROFILE, SNR_REF_BW_HZ

NARROW_BCAST = "n10-qpsk-r1/3" if PROFILE == "fm" else "n4-qpsk-r1/3"  # a 500 Hz broadcast mode (FM has no n4)

BLOCK = FS // 10


def link(a: Engine, b: Engine, snr_db: float, seconds: float, until, seed=0):
    """Step both engines, each hearing the other's last block plus noise
    (SNR against a unit-power burst), until `until()` or `seconds` pass."""
    rng = np.random.default_rng(seed)
    sigma = np.sqrt((FS / 2) / SNR_REF_BW_HZ / 10 ** (snr_db / 10))
    a_out = b_out = np.zeros(BLOCK)
    # HF: an Engine plays bursts at peak 1.0, ~unit RMS again (peak/RMS ~2.2 after the clipper);
    # FM: at one fixed scale, unit RMS over config.FM_TX_PEAK (phy.full_scale)
    g = 2.2 if PROFILE == "hf" else FM_TX_PEAK
    for _ in range(int(seconds * FS / BLOCK)):
        a_out, _ = a.step(g * b_out + rng.normal(0, sigma, BLOCK))
        b_out, _ = b.step(g * a_out + rng.normal(0, sigma, BLOCK))
        if until():
            return True
    return False


def test_connect_exchange_disconnect(tmp_path):
    a, b = Engine("W1AW", seed=1, record_dir=tmp_path / "a"), Engine("K2XYZ", seed=2)
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 12, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    rng = np.random.default_rng(3)
    # raw and deflated (T_COMP) codewords both, over the real PHY
    up = rng.bytes(1500) + (b"CQ CQ de W1AW QTH FN31 RST 599 GM OM 73 " * 60)[:2000]
    down = rng.bytes(400)
    a.session.write(up)
    b.session.write(down)
    got_a, got_b = bytearray(), bytearray()

    def done():
        got_a.extend(a.session.read())
        got_b.extend(b.session.read())
        return len(got_b) >= len(up) and len(got_a) >= len(down)
    assert link(a, b, 12, 240, done, seed=1)
    assert bytes(got_b) == up and bytes(got_a) == down
    assert 0 < a.session.station.stats["cw_comp"] < a.session.station.stats["cw_new"]
    a.session.disconnect()
    assert link(a, b, 12, 60, lambda: a.session.state == S.CLOSED and b.session.state == S.CLOSED, seed=2)
    ev_a, ev_b = a.events(), b.events()
    assert ev_a[0] == "CONNECTED K2XYZ" and ev_b[:2] == ["PENDING", "CONNECTED W1AW"]
    assert ev_a[-1].startswith("DISCONNECTED") and ev_b[-1].startswith("DISCONNECTED")
    log = (tmp_path / "a" / "events.jsonl").read_text()
    assert '"kind": "tx"' in log and '"kind": "rx"' in log and list((tmp_path / "a").glob("rx_*.npz"))


@pytest.mark.hf_only("CAP_SINGLE: FM has no single carrier")
def test_set_single_from_the_next_session():
    """Engine.set_single (the host's "Single-carrier modes"): both stations must have it on, a change waits for the next
    session, and off, the station's receiver takes no such burst."""
    a, b = Engine("W1AW", seed=1), Engine("K2XYZ", seed=2)
    for e in (a, b):  # (whatever DATA2G_SINGLE_CARRIER says)
        e.set_single(False)
    assert not a.session.single and not a.session.local_caps() & F.CAP_SINGLE
    a.set_single(True)
    assert a.session.single and a.session.local_caps() & F.CAP_SINGLE
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 12, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    assert not a.session.policy.single and not b.session.policy.single  # b has it off
    b.set_single(True)
    assert not b.session.single


@pytest.mark.hf_only("CAP_NOFRONT: the universal front is HF's (data2g.front)")
def test_set_nofront_from_the_next_session():
    """Engine.set_nofront (the host's "Drop fronts in sessions"; native's Engine::set_nofront): the idle session
    and the next ones, never one in progress. Off, the station leaves CAP_NOFRONT out: its peer keeps every front
    toward it and it skips the band search, while the peer, which still advertises it, gets frontless bursts."""
    a, b = Engine("W1AW", seed=1), Engine("K2XYZ", seed=2)
    assert a.session.nofront and a.session.local_caps() & F.CAP_NOFRONT
    a.set_nofront(False)
    assert not a.session.nofront and not a.session.local_caps() & F.CAP_NOFRONT
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 12, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    assert not a.session.band_search() and b.session.band_search()
    assert a.session.station.nofront_peer and not b.session.station.nofront_peer
    # the shifter's two sides: my bursts (front) and the peer's to me (rx_front, which recommend() sizes)
    pa, pb = a.session.policy, b.session.policy
    assert (pa.front, pa.rx_front) == (False, True) and (pb.front, pb.rx_front) == (True, False)
    a.set_nofront(True)
    assert a.nofront and not a.session.nofront  # on mid-session: from the next one


@pytest.mark.hf_only("CAP_NOFRONT: the universal front is HF's (data2g.front)")
@pytest.mark.python_only("watches phy.tx_audio, which the native engine does not call")
def test_fronts_kept_toward_a_peer_that_can_do_without(monkeypatch):
    """CAP_NOFRONT lets a sender drop its fronts, it does not have to: one that keeps them loses only their airtime."""
    a, b = Engine("W1AW", seed=31), Engine("K2XYZ", seed=32)
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 12, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    assert a.session.station.nofront_peer and b.session.band_search()
    a.session.station.nofront_peer, a.session.policy.front = False, True  # (b still advertises it)
    sent, tx_audio = [], PHY.tx_audio
    monkeypatch.setattr(PHY, "tx_audio", lambda burst, *k, **kw: (sent.append(PHY.has_front(burst)), tx_audio(burst, *k, **kw))[1])
    data, got = bytes(range(256)) * 40, bytearray()
    a.session.write(data)
    assert link(a, b, 12, 120, lambda: got.extend(b.session.read()) or len(got) >= len(data), seed=5)
    assert bytes(got) == data and True in sent and False in sent  # a's have it, b's do not
    assert a.session.station.stats.get("timeouts", 0) == 0


def test_id_frames_during_and_after_a_session(tmp_path):
    """ID frames (mask 0): each station's goes ahead of its own turn when due
    and once more after the session, and the peer hears every one without
    the session minding (data still flows, nothing times out)."""
    a, b = Engine("W1AW", seed=21, record_dir=tmp_path / "a"), Engine("K2XYZ", seed=22)
    a.id_interval_s = b.id_interval_s = 3.0
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 12, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    key = a.session.station.key
    up, down = bytes(range(256)) * 40, bytes(range(255, -1, -1)) * 20
    a.session.write(up)
    b.session.write(down)
    got_a, got_b, ev_a, ev_b = bytearray(), bytearray(), [], []

    def done():
        got_a.extend(a.session.read())
        got_b.extend(b.session.read())
        ev_a.extend(a.events())
        ev_b.extend(b.events())
        return len(got_b) >= len(up) and len(got_a) >= len(down)
    assert link(a, b, 12, 240, done, seed=3)
    assert bytes(got_b) == up and bytes(got_a) == down
    assert f"ID W1AW {key}" in ev_b and f"ID K2XYZ {key}" in ev_a
    assert a.session.station.stats.get("timeouts", 0) == 0
    a.session.disconnect()
    assert link(a, b, 12, 60, lambda: a.session.state == S.CLOSED and b.session.state == S.CLOSED, seed=4)
    ev_a.extend(a.events())
    ev_b.extend(b.events())
    n_a, n_b = ev_a.count(f"ID K2XYZ {key}"), ev_b.count(f"ID W1AW {key}")

    def last_ids():  # B's after its DISC_ACK, A's ID_GUARD_S after it closed
        ev_a.extend(a.events())
        ev_b.extend(b.events())
        return ev_a.count(f"ID K2XYZ {key}") > n_a and ev_b.count(f"ID W1AW {key}") > n_b
    assert link(a, b, 12, 30, last_ids, seed=5)
    # an ID ahead of a turn is recorded as its own burst, the turn starting where it ends
    import json

    tx = [e for e in map(json.loads, open(tmp_path / "a" / "events.jsonl")) if e["kind"] == "tx"]
    is_id = lambda e: bytes.fromhex(e["slots"][0]["payload"])[4:5] == bytes([F.T_ID])  # noqa: E731 (first TLV's type)
    pairs = [(p, q) for p, q in zip(tx, tx[1:]) if is_id(p) and q["slots"][0]["mask"][0]]
    assert pairs and all(abs(q["t"] - (p["t"] + p["seconds"])) < 1e-9 for p, q in pairs)
    # and says it is the caller's, with the station it is with
    ids = [F.Control.unpack([bytes.fromhex(s["payload"]) for s in e["slots"]]).ext for e in tx if is_id(e)]
    assert all(F.unpack_id_side(ext[F.T_ID_SIDE]) == (0, "K2XYZ") for ext in ids)


@pytest.mark.python_only("the C++ engine's frame builder isn't bound; test_native_engine.py compares what it sends")
@pytest.mark.parametrize("cap", [0, 1, 2])
@pytest.mark.parametrize("const_env", [False, pytest.param(True, marks=pytest.mark.skipif(PROFILE == "fm", reason="no CPM on FM"))])
def test_an_id_frame_stays_one_codeword(cap, const_env):
    """With its side and the other station, or where that is too long (FSK) its side alone; the longest calls there are."""
    from types import SimpleNamespace

    e = Engine("W1AW", seed=1)
    e.session.policy.tx_const_env = const_env
    call, peer = "WA1WWW-15", "WB2XYZ-15"
    b = e._id_frame(SimpleNamespace(call=call, cap=cap, peer=peer, station=SimpleNamespace(key=0x17E1, direction=1)))
    assert len(b.slots) == 1
    ext = F.Control.unpack([b.slots[0].payload]).ext
    assert F.unpack_id(ext[F.T_ID]) == (call, 0x17E1)
    assert F.unpack_id_side(ext[F.T_ID_SIDE]) == (1, "" if const_env else peer)


def _tx_spans(path) -> list:
    """A recorded station's bursts: (start, end, submode, is an ID frame)."""
    import json

    return [(e["t"], e["t"] + e["seconds"], e["submode"],
             bool(e["slots"]) and bytes.fromhex(e["slots"][0]["payload"])[4:5] == bytes([F.T_ID]))
            for e in map(json.loads, open(path / "events.jsonl")) if e["kind"] == "tx"]


@pytest.mark.parametrize("who, wait_s, cw", [
    ("a", 0.0, "off"),  # A's old ID went over the CONNECT_ACK
    ("b", 0.0, "off"),  # ...in the new session, over B's first burst
    ("b", 2.0, "off"),  # ...over B's CONNECT, heard too late
    ("b", 3.0, "off"),  # B's CONNECT over A's ID
    ("b", 0.0, "add"),  # B's CONNECT over the CW after A's ID frame
    ("c", 0.0, "off"),  # a third station, which can't know that A owes an ID
    pytest.param("c", 0.0, "only", marks=pytest.mark.hf_only(
        "FM locks on a CW ID's dash now and then, and misses the CONNECT_ACK after it")),
])
def test_a_call_right_after_a_session_and_its_last_id(tmp_path, who, wait_s, cw):
    """#438: A disconnects from B, then one of them (or C, which heard none of
    it) calls `wait_s` after B's last burst (A: at once). A's last ID goes
    before anything else of A's and nobody keys over anyone: the first
    CONNECT is answered."""
    e = {k: Engine(call, seed=40 + i, record_dir=tmp_path / k)
         for i, (k, call) in enumerate({"a": "W1AW", "b": "K2XYZ", "c": "N3ABC"}.items())}
    a, b = e["a"], e["b"]
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 20, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    for x in e.values():
        x.cw_id = cw  # (after the connect: no CW ID planned by it)
    a.session.disconnect()
    assert link(a, b, 20, 60, lambda: a.session.state == S.CLOSED and b.session.state == S.CLOSED, seed=1)
    closed = a.now
    if who == "a":
        a.connect("K2XYZ", 2)
    else:
        a.listen()
    assert link(a, b, 20, 20, lambda: b.tx_samples == 0, seed=2)  # its ID is out
    if who == "a":
        b.listen()
    else:
        link(a, b, 20, wait_s, lambda: False, seed=3)
        rng = np.random.default_rng(6)
        while who == "c" and e["c"].now < a.now:
            e["c"].step(rng.normal(0, 0.1, BLOCK))
        e[who].connect("W1AW", 2)
    caller, other = e[who], b if who == "a" else a
    peer = e["c"] if who == "c" else b
    assert link(a, peer, 20, 60, lambda: caller.session.state == S.CONNECTED and other.session.state == S.CONNECTED, seed=4)
    link(a, peer, 20, 8, lambda: False, seed=5)
    spans = {k: [s for s in _tx_spans(tmp_path / k) if s[1] > closed] for k in e}
    for x in spans["a"]:
        for y in spans["b"] + spans["c"]:
            assert min(x[1], y[1]) - max(x[0], y[0]) < 0.15, (x, y)  # (event t: a block late)
    first = spans["a"][0]
    assert first[2] == "cw" if cw == "only" else first[3]  # A's last ID, before anything else
    assert sum(s[3] or s[2] == "cw" for s in spans["a"]) == (2 if cw == "add" else 1)
    assert not [s for s in spans[who] if s[2] in ROBUST_MODES]  # no second try


def _connected_pair(tmp_path, **kw):
    """A and B in a session, C idle; `kw`: A's."""
    a, b, c = (Engine(call, seed=40 + i, record_dir=tmp_path / call, **(kw if call == "W1AW" else {}))
               for i, call in enumerate(("W1AW", "K2XYZ", "N3ABC")))
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 20, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    return a, b, c


def _catch_up(e: Engine, t: float):
    rng = np.random.default_rng(6)
    while e.now < t:
        e.step(rng.normal(0, 0.1, BLOCK))


@pytest.mark.parametrize("cw, heard", [("add", True), ("only", True), ("off", False)])
def test_a_call_made_under_the_closing_burst_keeps_its_first_try(tmp_path, cw, heard):
    """B's host sees DISCONNECTED, and calls, while B's DISC_ACK and ID are on
    air. Their end armed the new session's reply timer, which ran out while the
    CONNECT was held for A's ID: the first one sent was the second try, in FSK."""
    a, b, c = _connected_pair(tmp_path)
    a.cw_id = b.cw_id = cw
    a.session.disconnect()
    assert link(a, b, 20, 60, lambda: b.session.state == S.CLOSED, seed=1)
    assert b.tx_samples
    t0 = b.now
    b.connect("W1AW" if heard else "N3ABC", 2)
    if not heard:
        _catch_up(c, b.now)
        c.listen()
    peer, listening = a if heard else c, []

    def done():
        if heard and not listening and a.session.state == S.CLOSED:
            a.listen()
            listening.append(True)
        return b.session.state == S.CONNECTED and peer.session.state == S.CONNECTED
    assert link(peer, b, 20, 60, done, seed=2)
    sent = [s for s in _tx_spans(tmp_path / "K2XYZ") if s[0] > t0 + 1]
    assert not [s for s in sent if s[2] in ROBUST_MODES]


@pytest.mark.python_only("sets ID_GUARD_S, a constant in the C++")
def test_an_answer_due_inside_the_guard_brings_the_id_forward(tmp_path, monkeypatch):
    """A CONNECT heard within ID_GUARD_S of a session's end (lengthened here,
    to outlast it by far): the ID goes at once, and the answer after it."""
    from data2g.arq import engine as E

    a, b, c = _connected_pair(tmp_path)
    monkeypatch.setattr(E, "ID_GUARD_S", 8.0)
    a.session.disconnect()
    assert link(a, b, 20, 60, lambda: a.session.state == S.CLOSED, seed=1)
    a.listen()
    closed = a.now
    _catch_up(c, a.now)
    c.connect("W1AW", 2)
    assert link(a, c, 20, 30, lambda: a.session.state == S.CONNECTED, seed=2)
    heard = a.now
    assert link(a, c, 20, 30, lambda: c.session.state == S.CONNECTED, seed=3)
    first = next(s for s in _tx_spans(tmp_path / "W1AW") if s[0] > closed)
    assert first[3] and first[0] < heard + 0.5
    assert not [s for s in _tx_spans(tmp_path / "N3ABC") if s[2] in ROBUST_MODES]


def test_a_refusal_goes_after_the_last_id(tmp_path):
    """A CONNECT to a station that owes its ID and no longer listens."""
    a, b, c = _connected_pair(tmp_path)
    a.session.disconnect()
    assert link(a, b, 20, 60, lambda: a.session.state == S.CLOSED, seed=1)
    closed = a.now
    _catch_up(c, a.now)
    c.connect("W1AW", 2)
    assert link(a, c, 20, 30, lambda: c.session.state == S.CLOSED, seed=2)
    assert "DISCONNECTED NOT_LISTENING" in c.events()
    sent = [s for s in _tx_spans(tmp_path / "W1AW") if s[0] > closed]
    assert [s[3] for s in sent] == [True, False]


def test_kiss_waits_for_the_id_of_a_session_that_times_out(tmp_path):
    """A DISC never answered: the poll that gives up on the session doesn't
    let a queued KISS frame out ahead of its last ID."""
    from data2g.kisslink import KissLink

    a, b, c = _connected_pair(tmp_path, kiss=KissLink(persist=255, slot_s=0.1))
    link(a, b, 20, 12, lambda: False, seed=3)  # the first turns, so it ends on an unanswered DISC, well after A's last burst
    a.session.disconnect()
    a.kiss.enqueue(b"queued as the session ends")
    _catch_up(c, a.now)
    assert link(a, c, 20, 120, lambda: a.session.state == S.CLOSED, seed=1)
    assert any("unconfirmed" in ev for ev in a.events())
    closed = a.now
    link(a, c, 20, 12, lambda: False, seed=2)
    sent = [s for s in _tx_spans(tmp_path / "W1AW") if s[0] > closed - 0.15]
    assert [s[3] for s in sent] == [True, False]


def test_dd_budget_is_what_the_turnaround_leaves(monkeypatch, pure):
    """In a session DD stops at my reply's latest start: my own t_turn (the
    one I advertise; the peer's, 3.0 here, is for my reply timers) past the
    burst's end, less PTT, TX latency and time since the block came in;
    DD_BUDGET_S caps it, and alone applies outside a session. (Python's;
    native's is test_engine.cpp's turnaround_budget.)"""
    from data2g.arq import engine as EN
    monkeypatch.setattr(PHY, "DD_BUDGET_S", 5.0)
    e = EN.Engine("W1AW", ptt_delay_s=0.1)
    assert e._dd_budget(10.0, 10.3) == 5.0  # idle
    e.session.state, e.session.t_turn, e.session.peer_t_turn, e.tx_latency_s = S.CONNECTED, 2.0, 3.0, 0.2
    monkeypatch.setattr("time.monotonic", lambda: e._arrived + 0.05)
    assert e._dd_budget(10.0, 10.3) == pytest.approx(2.0 - 0.3 - 0.2 - 0.1 - 0.05)
    assert e._dd_budget(10.0, 12.0) == 0.0
    monkeypatch.setattr(PHY, "DD_BUDGET_S", 0.5)
    assert e._dd_budget(10.0, 10.3) == 0.5
    monkeypatch.setattr(PHY, "DD_BUDGET_S", float("inf"))
    assert e._dd_budget(10.0, 12.0) == float("inf")  # paired studies: no wall-clock limit


def test_tx_samples_is_the_burst_on_air_with_its_ptt_delay():
    """tx_samples and ptt_delay (speedtest.py's airtime count; the C++ Engine
    exposes them instead of copying tx's audio out): idle 0; once a burst
    starts, its modulated audio plus the PTT delay."""
    a = Engine("W1AW", seed=1)
    assert a.tx_samples == 0 and a.ptt_delay == int(0.1 * FS)
    a.connect("K2XYZ", 2)
    for _ in range(10):
        a.step(np.zeros(BLOCK))
        if a.tx_samples:
            break
    assert a.tx_samples == a.ptt_delay + len(PHY.tx_audio(a.tx[0]))


def test_a_nod_behind_an_id_goes_as_its_control():
    """An ID due ahead of a turn that is a nod: the nod would start past its
    slot (on air 2026-11-15: 3.1 s past the peer's burst, its window ended at
    1.8), so the turn goes as the control it stands for."""
    from data2g.arq import burst as B

    a, b = Engine("W1AW", seed=31), Engine("K2XYZ", seed=32)
    if not hasattr(a, "_with_id"):
        pytest.skip("the Python engine's internals (native Engine::with_id is private)")
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 12, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    st = a.session.station
    ctl = B.Slot(B.ctl_mask(st.direction, 0, st.key), 0, bytes(8))
    nod = B.TxBurst("fsk16r25-r1/3", [ctl], 5, cap=2, nod=(0, (st.key, st.direction, 5, 4)))
    a._id_for, a._id_due = a.session, 1e9
    bursts, main = a._with_id(nod, 0.0)
    assert bursts == [nod] and main is nod  # no ID due: the nod as built
    a._id_due = 0.0
    bursts, main = a._with_id(nod, 0.0)
    assert bursts[-1] is main and main.nod is None and main.slots == nod.slots and len(bursts) > 1
    assert nod.nod is not None  # the session's burst itself is untouched


def test_malformed_cq_and_id_frames_are_dropped():
    """A CRC-valid CQ or ID frame that can't be read (callsign codes past the
    alphabet, a short body, a CQ's cap code above 2, which the host has no
    name for, a CQ's callsign that is empty or has a space in it, which the
    host's CQFRAME line can't carry) is dropped, not raised out of the
    receiver; a good ID frame is notified, a name with a space and all."""
    from data2g.arq import link as L
    from data2g.arq.policy import GearShifter

    mode = GearShifter().connect_mode(2)
    pb = GearShifter().payload_bytes(mode)

    def heard(ext, body):
        e = Engine("W1AW", seed=31)
        slots = [L.Slot(L.ctl_mask(0, i, 0), 0, p)
                 for i, p in enumerate(F.Control(F.Core(ftype=F.SESSION), {ext: body}).pack(pb))]
        x = np.concatenate([np.zeros(FS // 2), PHY.tx_audio(L.TxBurst(mode, slots, 0)), np.zeros(2 * FS)])
        for i in range(0, len(x) - BLOCK + 1, BLOCK):
            e.step(x[i:i + BLOCK])
        return e.events()

    bad_call = b"\xff" * 8  # code 63 everywhere: past the 39-character alphabet
    for ext, body in ((F.T_ID, bad_call + b"\x00\x01"), (F.T_ID, b"\x01"), (F.T_CQ, bad_call + b"\x02"),
                      (F.T_CQ, b"\x01"), (F.T_CQ, F.pack_cq("K2XYZ", 3)), (F.T_CQ, F.pack_cq("K2XYZ", 255)),
                      (F.T_CQ, F.pack_cq("", 2)), (F.T_CQ, F.pack_cq("K2 XYZ", 2))):
        assert heard(ext, body) == [], (ext, body)
    assert heard(F.T_ID, F.pack_call("VARA KISS") + b"\x12\x34") == ["ID VARA KISS 4660"]


@pytest.mark.parametrize("data2g", [False, True])
def test_disconnect_while_dialing_frees_the_modem_after_one_try(data2g):
    """#215: DISCONNECT with the CONNECT on air answers OK at once, keys no
    second CONNECT, and DISCONNECTED follows within the try's reply window
    (BPQ32 sends ABORT 30 s after its DISCONNECT)."""
    from data2g.host import Host

    a = Host(Engine("NOCALL", seed=4))
    if data2g:
        a.command("DATA2G ON")
    a.command("CONNECT W1AW K2XYZ")  # nobody answers
    rng = np.random.default_rng(0)
    keyed, was, n = 0, False, 0

    def step():
        nonlocal keyed, was, n
        a.engine.step(rng.normal(0, 0.01, BLOCK))
        on = bool(a.engine.tx)
        keyed += on and not was
        was, n = on, n + 1
        a.after_step(on)

    while not was and n < 100:
        step()
    assert was  # the CONNECT is on air
    a.out_cmd.clear()
    a.command("DISCONNECT")
    assert a.out_cmd == ["OK"]
    start = n
    while not any(c.startswith("DISCONNECTED") for c in a.out_cmd) and n - start < 600:
        step()
    events = [c for c in a.out_cmd if not c.startswith("PTT ")]
    assert events == ["OK", "DISCONNECTED CLIENT unconfirmed" if data2g else "DISCONNECTED"], a.out_cmd
    assert keyed == 1 and (n - start) * BLOCK / FS < 15
    for _ in range(300):  # 30 s more: nothing else keys
        step()
    assert keyed == 1 and a.engine.session.state == S.CLOSED


@pytest.mark.parametrize("lines", [("BW500", "LISTEN ON"), ("LISTEN ON", "BW500")])
def test_a_called_stations_bw_caps_the_session(tmp_path, lines):
    """A BW500 station called at BW2300: nothing it sends is wider than 500 Hz,
    its CONNECT_ACK (the CONNECT came in a wider mode) included, and the caller
    follows once it has read that."""
    import json

    from data2g.arq.modes import MODES, width_hz
    from data2g.host import Host

    a = Host(Engine("NOCALL", seed=4, record_dir=tmp_path / "a"))
    b = Host(Engine("NOCALL", seed=5, record_dir=tmp_path / "b"))
    for line in ("MYCALL K2XYZ", *lines):
        b.command(line)
    a.command("BW2300")
    a.command("CONNECT W1AW K2XYZ")
    a.data_in(b"hello from W1AW" * 20)
    b.data_in(b"hello from K2XYZ" * 20)

    def done():
        a.after_step(bool(a.engine.tx))
        b.after_step(bool(b.engine.tx))
        return len(b.out_data) == 300 and len(a.out_data) == 320
    assert link(a.engine, b.engine, 20, 180, done, seed=3)
    assert "CONNECTED W1AW K2XYZ 500" in a.out_cmd and "CONNECTED W1AW K2XYZ 500" in b.out_cmd
    sent = {side: [MODES[json.loads(line)["submode"]] for line in open(tmp_path / side / "events.jsonl")
                   if '"kind": "tx"' in line] for side in "ab"}
    assert width_hz(sent["a"][0]) > 500  # its CONNECT: it can't know yet
    assert len(sent["b"]) > 1 and all(width_hz(m) <= 500 for m in sent["a"][1:] + sent["b"])


def test_set_cap_is_for_the_next_call():
    """Engine.set_cap: an idle or listening session takes it at once, one under
    way keeps its own, and a call placed with another cap leaves it as it was."""
    e = Engine("W1AW", seed=1)
    e.listen()
    e.set_cap(0)
    assert e.session.state == S.LISTEN and e.session.cap == 0
    e.connect("K2XYZ", 2)
    assert e.session.cap == 2
    e.set_cap(1)
    assert e.session.cap == 2
    e.abort()
    e.listen()
    assert e.session.cap == 1


def test_vara_commands_drive_a_session(tmp_path):
    import json

    from data2g.arq.modes import MODES, width_hz
    from data2g.host import Host

    a = Host(Engine("NOCALL", seed=4, record_dir=tmp_path / "a"))
    b = Host(Engine("NOCALL", seed=5, record_dir=tmp_path / "b"))
    for line in ("MYCALL K2XYZ", "LISTEN ON", "BW500"):
        b.command(line)
    a.command("SN")  # no session burst heard yet
    a.command("BW500")
    a.command("CONNECT W1AW K2XYZ")
    assert a.out_cmd == ["WRONG", "OK", "OK"] and b.out_cmd == ["OK", "REGISTERED K2XYZ", "OK", "OK"]

    def pump():
        a.after_step(bool(a.engine.tx))
        b.after_step(bool(b.engine.tx))
        return "CONNECTED W1AW K2XYZ 500" in a.out_cmd and "CONNECTED W1AW K2XYZ 500" in b.out_cmd
    assert link(a.engine, b.engine, 12, 60, pump, seed=3)
    assert a.engine.session.cap == 0  # BW500: narrow modes only
    a.data_in(b"hello from W1AW")

    def got():
        pump()
        return bytes(b.out_data) == b"hello from W1AW"
    assert link(a.engine, b.engine, 12, 120, got, seed=4)
    b.command("SN")  # the last of W1AW's bursts: link()'s 12 dB adjusted for full_scale's envelope peak (HF g=2.2)
    last_tx = [json.loads(line)["submode"] for line in open(tmp_path / "a" / "events.jsonl") if '"kind": "tx"' in line][-1]
    expected_snr = 12 + (20 * np.log10(2.2) - (PHY.peak_db(last_tx, 0) + 10 * np.log10(2)) if PROFILE == "hf" else 0.0)
    assert b.out_cmd[-1].startswith("SN ") and abs(float(b.out_cmd[-1].split()[1]) - expected_snr) < 3
    a.command("DATA2G ON")  # DISCONNECTED says why
    b.command("DATA2G ON")
    a.command("DISCONNECT")

    def closed():
        pump()
        return "DISCONNECTED CLIENT" in a.out_cmd and "DISCONNECTED PEER" in b.out_cmd
    assert link(a.engine, b.engine, 12, 60, closed, seed=5)
    assert b.engine.session.state == S.LISTEN  # listening again
    a.command("NONSENSE")
    assert a.out_cmd[-1] == "WRONG"
    # BW500 on air: every burst either station sent was 500 Hz or narrower
    sent = [json.loads(line)["submode"] for side in "ab" for line in open(tmp_path / side / "events.jsonl")
            if '"kind": "tx"' in line]
    assert sent and all(width_hz(MODES[m]) <= 500 for m in sent), sent


def test_a_mode_the_link_mangles_does_not_stall_the_session(monkeypatch):
    """The audio loopback's livelock: 64/256-QAM bursts clipped to death on
    the way out (their headers still heard), everything else fine, a clean
    30 dB link the shifter would put 64-QAM on. The online bias must route around
    it and the data must still arrive."""
    from data2g.arq import phy as PHY
    from data2g.config import SUBMODES

    tx = PHY.tx_audio

    def mangled(burst):
        x = tx(burst)
        if burst.submode in SUBMODES and SUBMODES[burst.submode].constellation[:3] in ("c64", "c25"):
            x = np.clip(x, -0.3, 0.3) / 0.3
        return x
    monkeypatch.setattr(PHY, "tx_audio", mangled)
    a, b = Engine("W1AW", seed=6), Engine("K2XYZ", seed=7)
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 30, 60, lambda: a.session.state == S.CONNECTED)
    up = np.random.default_rng(8).bytes(4000)
    a.session.write(up)
    got = bytearray()
    assert link(a, b, 30, 300, lambda: got.extend(b.session.read()) or len(got) >= len(up), seed=9)
    assert bytes(got) == up


def test_data_from_the_client_is_always_answered_with_buffer():
    """Pat's VARA driver adds each write to a local count that only a BUFFER
    line resets, and blocks while it exceeds 7x the next write: every data
    write must get a BUFFER line back, even when the value is unchanged."""
    from data2g.host import Host

    h = Host(Engine("W1AW", seed=1))
    h.engine.session.write = lambda data: None  # taken whole by the next burst: BUFFER stays 0
    h.after_step(False)
    h.out_cmd.clear()
    for _ in range(3):
        h.data_in(b"F> BC\r")
        h.after_step(False)
        assert any(line.startswith("BUFFER") for line in h.out_cmd)
        h.out_cmd.clear()


def test_buffer_credit_caps_or_disables_the_next_burst_allowance():
    from types import SimpleNamespace

    from data2g.arq import link as L
    from data2g.host import Host

    # 400 of the 1000 bytes sent and not yet acked: VARA counts them. With a
    # credit, only unsent bytes past it count, and 1 stands for the rest
    # until they're acked (Pat's Flush waits for 0; its writes never block)
    # CHAT ON and DATA2G ON: no credit either, the client watches BUFFER for its ACKs
    for credit, chat, d2g, expect in ((None, False, False, 1), (100, False, False, 500), (0, False, False, 1000),
                                      (None, True, False, 1000), (None, False, True, 1000)):
        h = Host(Engine("W1AW", seed=1), credit)
        h.engine.session.chat = chat
        h.command(f"DATA2G {'ON' if d2g else 'OFF'}")
        st = SimpleNamespace(tx=L.TxSide(), read=lambda: b"")
        st.tx.buf, st.tx.stream_end = bytearray(1000), 400
        h.engine.session.station = st
        h.engine.session.policy.next_capacity = lambda station: 5000
        h.after_step(False)
        assert f"BUFFER {expect}" in h.out_cmd
        h.out_cmd.clear()
        h.engine.n += int(31 * FS)  # unchanged, but repeated: Pat times out after a minute without one
        h.after_step(False)
        assert f"BUFFER {expect}" in h.out_cmd


# "arrives" on FM: 16 dB. FM's predictor moves a reading across bands by
# offsets measured on the FM channel (discriminator noise: an n10 burst reads
# 3.9 dB under f55's, predictor.FM_BAND_OFFSET_DB); on this flat AWGN audio
# they read alike, so the first f55 burst after an n10 connect is 3.9 dB
# optimistic and did not arrive at 12. tests/test_fm_session.py runs the FM channel.
@pytest.mark.parametrize("data2g", [False, True])
@pytest.mark.parametrize("snr", [12 if PROFILE == "hf" else 16, 6])
def test_cleantxbuffer_mid_burst(data2g, snr):
    """CLEANTXBUFFER while the first data burst is on air: it arrives (12
    dB) or doesn't (6). VARA's replies and BUFFER 0 at once for a VARA
    client, which gets a prefix of the data. DATA2G ON: LATE for an offset
    already on air, then a clean that keeps the last 1000 bytes; the offsets
    dropped and in limbo, how the limbo settled, and the peer gets exactly
    the bytes before the split and the kept tail."""
    from data2g.host import Host

    a, b = Host(Engine("NOCALL", seed=4)), Host(Engine("NOCALL", seed=5))
    for line in ("MYCALL K2XYZ", "LISTEN ON"):
        b.command(line)
    a.command("CLEANTXBUFFER")
    assert a.out_cmd[-1] == "CLEANTXBUFFER BUFFEREMPTY"
    idle = Host(Engine("NOCALL", seed=6))
    idle.data_in(b"x")
    idle.command("CLEANTXBUFFER")
    assert idle.out_cmd[-1] == "CLEANTXBUFFER FAILED "  # no session
    if data2g:
        a.command("DATA2G ON")
    a.command("CONNECT W1AW K2XYZ")
    got = bytearray()

    def pump():
        a.after_step(bool(a.engine.tx))
        b.after_step(bool(b.engine.tx))
        got.extend(b.out_data)
        b.out_data.clear()
    assert link(a.engine, b.engine, 12, 60, lambda: pump() or a.engine.session.state == S.CONNECTED, seed=1)
    up = np.random.default_rng(2).bytes(20000)
    a.data_in(up)
    st = a.engine.session.station
    assert link(a.engine, b.engine, 12, 60, lambda: pump() or (bool(a.engine.tx) and st.tx.next > 0), seed=2)
    a.out_cmd.clear()
    a.command("CLEANTXBUFFER 0")  # DATA2G: only before offset 0, but the first bytes are on air
    assert a.out_cmd[-1] == ("CLEANTXBUFFER LATE" if data2g else "WRONG")
    a.command("CLEANTXBUFFER 19000" if data2g else "CLEANTXBUFFER")  # DATA2G: the last 1000 bytes stay
    reply = a.out_cmd[-1].split()
    assert reply[:2] == ["CLEANTXBUFFER", "OK"] and len(reply) == (6 if data2g else 2)
    a.after_step(bool(a.engine.tx))
    buffer = [x for x in a.out_cmd if x.startswith("BUFFER")]
    if not data2g:
        assert buffer == ["BUFFER 0"]  # all gone, as VARA has it
    else:
        assert buffer and int(buffer[0].split()[1]) > 0  # the limbo, until settled
    assert link(a.engine, b.engine, snr, 120,
                lambda: pump() or (not st.tx.pending() and st.tx.limbo is None and not a.engine.tx), seed=3)
    pump()
    assert a.engine.session.state == S.CONNECTED
    if not data2g:
        assert bytes(got) == up[:len(got)] and bool(got) == (snr > 6)
    settled = [x.split() for x in a.out_cmd if x.startswith("CLEANTXBUFFER SETTLED")]
    if data2g:
        drop_from, drop_to, lf, lt = map(int, reply[2:])
        assert drop_to == 19000 and lf < lt == drop_from
        assert len(settled) == 1 and len(settled[0]) == 5
        f, split, t = map(int, settled[0][2:])
        assert (f, t) == (lf, lt) and split == (lt if snr > 6 else lf) and bytes(got) == up[:split] + up[19000:]
    else:
        assert not settled


def test_an_aborted_session_still_answers_its_peers_disc():
    """#439: the callee's host ABORTs (LinBPQ, 3 s after an unanswered
    DISCONNECT) before its DISC went. The caller's DISC still gets a
    DISC_ACK under the dropped session's key, so the caller closes in one
    exchange (CLIENT, not CLIENT unconfirmed after all its tries), and the
    callee listens on: a new call is answered as before."""
    a, b = Engine("W1AW", seed=1), Engine("K2XYZ", seed=2)
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 12, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    b.abort()
    b.listen()
    b.events()
    a.session.disconnect()
    assert link(a, b, 12, 60, lambda: a.session.state == S.CLOSED, seed=1)
    assert a.session.close_reason == "CLIENT"
    assert b.session.state == S.LISTEN and not b.events()
    a.connect("K2XYZ", 2)
    assert link(a, b, 12, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED, seed=2)


def test_cleantxbuffer_then_abort():
    """DATA2G ON: a session aborted with the limbo unsettled reports it
    first, its fate unknown (nothing acked yet), then BUFFER the bytes
    never acked, the limbo's among them."""
    from data2g.host import Host

    a, b = Host(Engine("NOCALL", seed=4)), Host(Engine("NOCALL", seed=5))
    for line in ("MYCALL K2XYZ", "LISTEN ON"):
        b.command(line)
    a.command("DATA2G ON")
    a.command("CONNECT W1AW K2XYZ")

    def pump():
        a.after_step(bool(a.engine.tx))
        b.after_step(bool(b.engine.tx))
    assert link(a.engine, b.engine, 12, 60, lambda: pump() or a.engine.session.state == S.CONNECTED, seed=1)
    a.data_in(np.random.default_rng(2).bytes(20000))
    st = a.engine.session.station
    assert link(a.engine, b.engine, 12, 60, lambda: pump() or (bool(a.engine.tx) and st.tx.next > 0), seed=2)
    a.out_cmd.clear()
    a.command("CLEANTXBUFFER")
    lf, lt = map(int, a.out_cmd[-1].split()[4:])
    assert lf < lt
    a.command("ABORT")
    left = int(a.out_cmd[2].split()[1])  # #492: what never got acked, not 0
    assert a.out_cmd[1:] == [f"CLEANTXBUFFER SETTLED {lf} {lf} {lt} UNKNOWN", f"BUFFER {left}", "DISCONNECTED ABORT", "OK"]
    assert left >= lt - lf
    a.after_step(False)
    assert not any("SETTLED" in x or "BUFFER" in x for x in a.out_cmd[5:])


@pytest.mark.parametrize("data2g", [False, True])
def test_data2g_drops_data_before_connected(data2g):
    """VARA queues data written while the call is placed; DATA2G ON drops it:
    the queue is empty at CONNECTED, where a Data2G client's offsets start."""
    from data2g.host import Host

    a, b = Host(Engine("NOCALL", seed=4)), Host(Engine("NOCALL", seed=5))
    for line in ("MYCALL K2XYZ", "LISTEN ON"):
        b.command(line)
    a.command(f"DATA2G {'ON' if data2g else 'OFF'}")
    a.command("CONNECT W1AW K2XYZ")
    a.data_in(b"early ")
    got = bytearray()

    def pump():
        a.after_step(bool(a.engine.tx))
        b.after_step(bool(b.engine.tx))
        got.extend(b.out_data)
        b.out_data.clear()
    assert link(a.engine, b.engine, 12, 60, lambda: pump() or any(x.startswith("CONNECTED") for x in a.out_cmd),
                seed=1)
    a.data_in(b"late")
    assert link(a.engine, b.engine, 12, 60, lambda: pump() or got.endswith(b"late"), seed=2)
    assert bytes(got) == (b"late" if data2g else b"early late")


@pytest.mark.parametrize("cleaner", ["caller", "callee"])
def test_a_write_after_settled_goes_at_once(cleaner):
    """CLEANTXBUFFER mid-transfer, then a message written as SETTLED
    arrives: the settled station holds its next burst for it
    (REPLY_HOLD_S), so it arrives in ~2 s, in the next burst, rather than
    the one after (~5 s without the hold)."""
    from data2g.host import Host

    a, b = Host(Engine("NOCALL", seed=4)), Host(Engine("NOCALL", seed=5))
    for line in ("MYCALL K2XYZ", "LISTEN ON"):
        b.command(line)
    a.command("CONNECT W1AW K2XYZ")
    h, peer = (a, b) if cleaner == "caller" else (b, a)
    h.command("DATA2G ON")
    got, t = bytearray(), {}

    def pump():
        a.after_step(bool(a.engine.tx))
        b.after_step(bool(b.engine.tx))
        got.extend(peer.out_data)
        peer.out_data.clear()
        if "write" in t and "got" not in t and got.endswith(b"urgent"):
            t["got"] = h.engine.now
        if "write" not in t and any(x.startswith("CLEANTXBUFFER SETTLED") for x in h.out_cmd):
            h.data_in(b"urgent")
            t["write"] = h.engine.now
    assert link(a.engine, b.engine, 12, 60, lambda: pump() or a.engine.session.state == S.CONNECTED, seed=1)
    if cleaner == "callee":  # the caller's connect burst: the callee hears it and answers
        assert link(a.engine, b.engine, 12, 60, lambda: pump() or b.engine.session.state == S.CONNECTED, seed=1)
    h.data_in(np.random.default_rng(2).bytes(20000))
    st = h.engine.session.station
    assert link(a.engine, b.engine, 12, 60, lambda: pump() or (bool(h.engine.tx) and st.tx.next > 0), seed=2)
    h.command("CLEANTXBUFFER")
    assert link(a.engine, b.engine, 12, 120, lambda: pump() or got.endswith(b"urgent"), seed=3)
    assert t["got"] - t["write"] < 3.0, t


def test_cqframe_is_heard_without_a_session():
    """VARA's CQFRAME: sent outside any session, heard by a listening and by
    an idle station alike, notified as CQFRAME call bw, no connection made;
    at 500 Hz it goes out in a narrow mode."""
    from data2g.config import SUBMODES
    from data2g.host import Host

    a, b = Host(Engine("NOCALL", seed=11)), Host(Engine("NOCALL", seed=12))
    b.command("LISTEN ON")
    a.command("CQFRAME W1AW 500")
    assert a.out_cmd == ["OK"] and SUBMODES[a.engine._extra[0].submode].band in ("n10", "n4")

    def heard():
        a.after_step(bool(a.engine.tx))
        b.after_step(bool(b.engine.tx))
        return "CQFRAME W1AW 500" in b.out_cmd
    assert link(a.engine, b.engine, 12, 30, heard, seed=13)
    assert b.engine.session.state == S.LISTEN and a.engine.session.state == S.IDLE
    a.command("CQFRAME W1AW 9999")
    assert a.out_cmd[-1] == "WRONG"


def test_chat_on_sends_a_file_in_full_fast_bursts_and_a_line_short(tmp_path):
    """CHAT ON planned every burst for a 200-byte chat line, so a file went
    out 2 codewords at a time in the slowest mode that fit a line (a VARA
    client at BW500). With the sender's queue reported (T_BUFFER), a file
    goes in full bursts at the best rate, and a line stays short."""
    import json

    from data2g.arq.modes import MODES

    def run(nbytes, d):
        a, b = Engine("W1AW", seed=21, record_dir=d / "a"), Engine("K2XYZ", seed=22)
        for e in (a, b):
            e.set_chat(True)
        b.listen()
        a.connect("K2XYZ", 0)
        assert link(a, b, 30, 60, lambda: a.session.state == S.CONNECTED)
        a.session.write(np.random.default_rng(23).bytes(nbytes))
        got = bytearray()
        assert link(a, b, 30, 400, lambda: got.extend(b.session.read()) or len(got) >= nbytes, seed=24)
        return [(e["submode"], len(e["slots"])) for e in map(json.loads, open(d / "a" / "events.jsonl"))
                if e["kind"] == "tx" and any(s["mask"][2] < 128 for s in e["slots"])]

    file_bursts = run(3000, tmp_path / "file")
    assert max(n for _, n in file_bursts) > 3, file_bursts
    assert any(MODES[m].k / MODES[m].coded_bits > 0.5 for m, _ in file_bursts), file_bursts
    line_bursts = run(150, tmp_path / "line")
    assert all(n <= 3 for _, n in line_bursts), line_bursts


def test_mycall_with_several_calls_answers_each():
    """VARA clients send MYCALL with several calls (VarAC: 'MYCALL KC2G
    KC2G-T'); a connect to any of them is answered, as the call dialed."""
    from data2g.host import Host

    a, b = Host(Engine("NOCALL", seed=31)), Host(Engine("NOCALL", seed=32))
    for line in ("MYCALL KC2G KC2G-T", "LISTEN CQ", "LISTEN ON", "IGNOREKISSDCD ON"):
        b.command(line)
    assert b.out_cmd == ["OK", "REGISTERED KC2G", "REGISTERED KC2G-T"] + ["OK"] * 3
    a.command("CONNECT W1AW KC2G-T")

    def up():
        a.after_step(bool(a.engine.tx))
        b.after_step(bool(b.engine.tx))
        want = f"CONNECTED W1AW KC2G-T {BW_NAME[2]}"  # HF 2300, FM WIDE
        return want in b.out_cmd and want in a.out_cmd
    assert link(a.engine, b.engine, 20, 60, up, seed=33)


def test_iamalive_every_60_seconds():
    from data2g.host import ALIVE_S, Host

    h = Host(Engine("W1AW", seed=41))
    for _ in range(int(2.5 * ALIVE_S * FS / BLOCK)):
        h.engine.step(np.zeros(BLOCK))
        h.after_step(False)
    assert h.out_cmd.count("IAMALIVE") == 2


def test_losing_the_command_client_ends_its_session():
    """The command client owns the session: when its TCP connection drops,
    the session is disconnected gracefully (the peer hears DISC) and the
    station stops listening."""
    from data2g.host import Host

    a, b = Host(Engine("W1AW", seed=51)), Host(Engine("K2XYZ", seed=52))
    b.command("LISTEN ON")
    a.command("CONNECT W1AW K2XYZ")

    def pump(cond):
        def f():
            a.after_step(bool(a.engine.tx))
            b.after_step(bool(b.engine.tx))
            return cond()
        return f
    assert link(a.engine, b.engine, 20, 60, pump(lambda: b.engine.session.state == S.CONNECTED))
    b.client_gone()  # the callee's client crashed
    assert link(a.engine, b.engine, 20, 60, pump(lambda: "DISCONNECTED" in a.out_cmd
                                                 and b.engine.session.state in (S.IDLE, S.CLOSED)), seed=53)
    assert not b.listening and b.engine.session.state != S.LISTEN


@pytest.mark.hf_only("CPM modes: FM has none (plan Q2)")
def test_a_session_in_cpm_modes():
    """Both directions forced onto a CPM mode (control in its short
    codeword, data up to 8 codewords, duplicated control when asked): the
    Receiver's Costas path, tx/rx dispatch and the link's one-control-
    codeword fit, end to end on audio."""
    from data2g.arq import policy as G

    class CpmOnly(G.GearShifter):
        def choose(self, station, escalation):
            if escalation:
                return super().choose(station, escalation)
            m = "fsk32r62-r1/2"
            return m, G.slots_for(G.MODES[m], 12.0, station.tx.pending(), station.peer_wants_dup)

    a, b = Engine("W1AW", policy=CpmOnly, seed=11), Engine("K2XYZ", policy=CpmOnly, seed=12)
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 10, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    up = np.random.default_rng(13).bytes(500)
    a.session.write(up)
    got = bytearray()
    sent = []
    tx = a.session.station.build

    def build(*args, **kw):
        burst = tx(*args, **kw)
        sent.append(burst.submode)
        return burst
    a.session.station.build = build
    assert link(a, b, 10, 240, lambda: got.extend(b.session.read()) or len(got) >= len(up), seed=14)
    assert bytes(got) == up
    assert sent.count("fsk32r62-r1/2") >= 2, sent


def test_kiss_bursts_carry_the_mode_they_were_received_in():
    """take_kiss_bursts (issue #454): each burst's frames with the submode it
    was received in, in order, for the KISS port's RXMODE clients. A burst's
    frames stay together under one mode, on every port its group is open on;
    a burst with no frame for a port here (another group's) isn't one; and
    take_kiss_rx still hands out the same frames flat."""
    import sys
    from pathlib import Path

    from data2g.kisslink import BROADCAST, KissLink

    sys.path.insert(0, str(Path(__file__).parent))
    from test_kiss import frame

    a = Engine("W1AW", seed=21, kiss=KissLink())
    b = Engine("K2XYZ", seed=22, kiss=KissLink())
    chat = a.kiss.open("CHAT")
    other = a.kiss.open("OTHER")  # not open on b
    b1, b2 = b.kiss.open("CHAT"), b.kiss.open("CHAT")  # opened twice: both ports get its frames
    assert b.take_kiss_bursts() == []
    f1, f2, f3, f4 = (frame("APRS", "W1AW", 0x03, b"!%d" % i) for i in range(4))
    a.kiss.enqueue(f1)  # port 0, its default mode
    assert link(a, b, 12, 30, lambda: (0, f1, 0) in b.kiss_rx)
    a.kiss.enqueue(f2, other)
    a.kiss.set_mode(chat, NARROW_BCAST)
    a.kiss.enqueue(f3, chat)  # two frames, one burst
    a.kiss.enqueue(f4, chat)
    assert link(a, b, 12, 60, lambda: (b2, f4, 0) in b.kiss_rx, seed=1)
    flat = list(b.kiss_rx)
    assert b.take_kiss_bursts() == [(BROADCAST[2], [(0, f1, 0)]),
                                    (NARROW_BCAST, [(b1, f3, 0), (b1, f4, 0), (b2, f3, 0), (b2, f4, 0)])]
    assert flat == [(0, f1, 0), (b1, f3, 0), (b1, f4, 0), (b2, f3, 0), (b2, f4, 0)]
    assert b.take_kiss_bursts() == [] and b.take_kiss_rx() == []  # taken
    a.kiss.enqueue(f1)
    assert link(a, b, 12, 30, lambda: (0, f1, 0) in b.kiss_rx, seed=2)
    assert b.take_kiss_rx() == [(0, f1, 0)] and b.take_kiss_bursts() == []  # either take empties both


def test_kiss_and_vara_personalities_share_one_engine():
    """One engine serves both: a KISS frame crosses; an ARQ session still
    connects and delivers; a KISS frame queued during it waits for the
    session to end (ARQ first; KISS only between sessions)."""
    import sys
    from pathlib import Path

    from data2g.kisslink import KissLink

    sys.path.insert(0, str(Path(__file__).parent))
    from test_kiss import frame

    a = Engine("W1AW", seed=21, kiss=KissLink())
    b = Engine("K2XYZ", seed=22, kiss=KissLink())
    ui = frame("APRS", "W1AW", 0x03, b"!beacon")
    a.kiss.enqueue(ui)
    assert link(a, b, 12, 30, lambda: (0, ui, 0) in b.kiss_rx)
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 12, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    late = frame("K2XYZ", "W1AW", 0x03, b"queued during the session")
    a.kiss.enqueue(late)
    up = np.random.default_rng(23).bytes(300)
    a.session.write(up)
    got = bytearray()
    assert link(a, b, 12, 120, lambda: got.extend(b.session.read()) or len(got) >= len(up), seed=1)
    assert bytes(got) == up and (0, late, 0) not in b.kiss_rx  # held while the session runs
    assert link(a, b, 12, 90, lambda: (0, late, 0) in b.kiss_rx, seed=2)  # then idle: it goes
    assert a.session.state == b.session.state == S.CONNECTED
    more = np.random.default_rng(24).bytes(100)  # the session survived the broadcast burst
    a.session.write(more)
    got.clear()
    assert link(a, b, 12, 120, lambda: got.extend(b.session.read()) or len(got) >= len(more), seed=3)
    assert bytes(got) == more
    a.session.disconnect()
    assert link(a, b, 12, 90, lambda: a.session.state == S.CLOSED, seed=4)


class _Busy:
    """A receiver whose BUSY is set by hand."""

    def __init__(self, until: float):
        self.until, self.t = until, 0.0

    @property
    def busy(self):
        return self.t < self.until

    channel_busy = data2g_on_air = busy

    def feed(self, x):
        self.t += len(x) / FS
        return []

    def reset(self):
        pass

    def take_unknown(self):
        return []


def _first_tx(e: Engine, seconds: float) -> float | None:
    for i in range(int(seconds * FS / BLOCK)):
        if e.step(np.zeros(BLOCK))[1]:
            return (i + 1) * BLOCK / FS
    return None


def test_kiss_waits_out_busy_but_not_a_stuck_one():
    from data2g.kisslink import KissLink

    e = Engine("W1AW", seed=1, kiss=KissLink(busy_limit_s=5.0))
    e.receiver = _Busy(until=1e9)
    e.kiss.enqueue(b"frame")
    assert 5.0 <= _first_tx(e, 8) <= 5.2


def test_queued_kiss_bursts_go_on_one_ptt():
    """Nothing is heard between queued KISS bursts, so they go back to back
    on one key-up; every frame's ack once the last has gone."""
    from data2g.kisslink import KissLink

    e = Engine("W1AW", seed=1, kiss=KissLink())
    n = e.kiss.open("APRS")  # another port: a burst of its own
    e.kiss.enqueue(b"one", 0, ack=b"\x00\x01")
    e.kiss.enqueue(b"two", n, ack=b"\x00\x02")
    keyed = [e.step(np.zeros(BLOCK))[1] for _ in range(int(60 * FS / BLOCK))]
    first = keyed.index(True)
    assert all(keyed[first:first + keyed[first:].index(False)]) and not any(keyed[first + keyed[first:].index(False):])
    assert not e.kiss.queue and e.kiss.take_acks() == [(0, b"\x00\x01"), (n, b"\x00\x02")]


def test_kiss_stations_queued_under_one_burst_do_not_all_collide():
    """Both queue under the same burst: p-persistence spreads them over
    1 s slots (longer than our 0.44-0.79 s to sense a burst). A reply on a
    free channel goes at once."""
    from data2g.kisslink import KissLink

    def starts(seed, persist):
        out = []
        for s in (seed, seed + 1000):
            e = Engine("W1AW", seed=s, kiss=KissLink(persist=persist))
            e.receiver = _Busy(until=2.0)
            e.kiss.enqueue(b"frame")
            out.append(_first_tx(e, 60))
        return out

    hit = [abs(a - b) < 0.8 for a, b in (starts(k, 63) for k in range(40))]
    assert sum(hit) < 0.3 * len(hit)  # (P + 1) / 256 = 1/4: 1/7 expected
    assert all(abs(a - b) < 0.8 for a, b in (starts(k, 255) for k in range(5)))
    e = Engine("W1AW", seed=1, kiss=KissLink())
    e.receiver = _Busy(until=0.0)
    e.kiss.enqueue(b"reply")
    assert _first_tx(e, 1) == BLOCK / FS


def test_bcast_commands_and_statuses():
    """BCAST OPEN / MODE / CLOSE and MODES on the command port; broadcast
    statuses only once the client has used BCAST (VARA clients never see
    them); a client gone takes its ports with it."""
    from data2g.host import Host
    from data2g.kisslink import BROADCAST, KissLink

    h = Host(Engine("W1AW", seed=41, kiss=KissLink()))
    link = h.engine.kiss
    link.missed("qpsk-r1/5", 3)
    h.after_step(False)
    assert not any(c.startswith("BCAST") for c in h.out_cmd)  # not asked for: not sent
    h.out_cmd.clear()
    for line, want in (("BCAST OPEN APRS", "BCAST PORT 1"), ("BCAST OPEN my chat FROM w1aw", "BCAST PORT 2"),
                       (f"BCAST MODE 1 {NARROW_BCAST}", "OK"), ("BCAST MODE 2 AUTO qpsk-r1/5", "OK"),
                       ("BCAST MODE 1 no-such-mode", "WRONG"), ("BCAST MODE 9 qpsk-r1/5", "WRONG"),
                       ("BCAST MODE 1 FAST qpsk-r1/5", "WRONG"), ("BCAST MODE 0 DUP AUTO qpsk-r1/5", "OK"),
                       ("BCAST MODE 0 DUP DUP qpsk-r1/5", "WRONG"), ("BCAST CLOSE 0", "WRONG"),
                       ("BCAST OPEN bad_name", "WRONG"), ("BCAST", "WRONG")):
        h.command(line)
        assert h.out_cmd.pop() == want, line
    assert (link.ports[1].group, link.ports[1].mode, link.ports[1].auto) == ("APRS", NARROW_BCAST, False)
    assert (link.ports[2].group, link.ports[2].from_call, link.ports[2].auto) == ("MY CHAT", "W1AW", True)
    assert (link.ports[0].auto, link.ports[0].dup, link.ports[1].dup, link.ports[2].dup) == (True, True, False, False)
    link.enqueue(b"queued", 1)
    h.command("BCAST CLOSE 1")
    link.missed("qpsk-r1/5", 3)
    link.missed("qpsk-r1/5", 3, -4.3)
    h.after_step(False)
    assert "OK" in h.out_cmd and "BCAST 1 DROPPED 1" in h.out_cmd and "BCAST * MISSED qpsk-r1/5 3" in h.out_cmd
    assert "BCAST * MISSED qpsk-r1/5 3 -4.3" in h.out_cmd
    h.out_cmd.clear()
    h.command("MODES")
    assert h.out_cmd[-1] == "OK" and len(h.out_cmd) > 10
    name, hz, nb, n_cw, t1, tmax = h.out_cmd[0].split()[1:]
    assert float(t1) < float(tmax) and int(n_cw) >= 1
    from data2g.arq.engine import receive_accept  # max codewords: what a receiver takes, not the header's 64

    rx = dict(receive_accept().max_cw)
    lines = {ln.split()[1]: int(ln.split()[4]) for ln in h.out_cmd[:-1] if ln.startswith("MODE ")}
    # qpsk-r1/5 (46 B): a 256-byte frame (259 B framed) and 4 control codewords sent twice
    assert all(lines[n] == rx[n] for n in lines if n in rx) and lines["qpsk-r1/5"] == 8 + 6
    # then CHANNELS and a THRESHOLD per mode, same order, as mode_thresholds.json has them (99: "-")
    from data2g.arq.policy import MODE_CHANNELS, MODE_THRESHOLDS

    assert h.out_cmd[len(lines)] == "CHANNELS " + " ".join(MODE_CHANNELS) and len(h.out_cmd) == 2 * len(lines) + 2
    thr = [ln.split() for ln in h.out_cmd[len(lines) + 1:-1]]
    assert [t[:2] for t in thr] == [["THRESHOLD", n] for n in lines]
    assert all(tuple(99.0 if v == "-" else float(v) for v in t[2:]) == MODE_THRESHOLDS[t[1]] for t in thr)
    if any(99.0 in MODE_THRESHOLDS[t[1]] for t in thr):  # the 99 mapping is exercised (FM's fitted table has none)
        assert "-" in {v for t in thr for v in t[2:]}
    if PROFILE == "hf":  # the single-carrier modes are listed only while the station has them on
        listed = {}
        for on in (True, False):
            h.engine.set_single(on)
            h.out_cmd.clear()
            h.command("MODES")
            listed[on] = [ln.split()[1] for ln in h.out_cmd if ln.startswith("MODE ")]
            assert [ln.split()[1] for ln in h.out_cmd if ln.startswith("THRESHOLD ")] == listed[on]
        assert [n for n in listed[True] if not n.startswith("sc24")] == listed[False] != listed[True]
        # nor taken for a port while they are off, by either way to set one
        want = {True: ("OK", "sc24-16-r3/4"), False: ("WRONG", BROADCAST[2])}
        for on in (True, False, True):
            h.engine.set_single(on)  # off: the port left in one goes to the robust mode
            assert link.ports[0].mode == BROADCAST[2]
            h.out_cmd.clear()
            h.command("BCAST MODE 0 sc24-16-r3/4")
            assert (h.out_cmd[-1], link.ports[0].mode) == want[on]
            link.set_mode(0, BROADCAST[2])
            link.command(6, b"MODE sc24-16-r3/4")
            assert link.ports[0].mode == want[on][1]
            h.engine.set_single(False)
            assert link.ports[0].mode == BROADCAST[2]
        kept = KissLink(broadcast="sc24-16-r3/4")  # --broadcast-mode: an Engine starts with them off, then the host's setting
        Engine("W1AW", kiss=kept).set_single(True)
        assert kept.broadcast == kept.ports[0].mode == "sc24-16-r3/4"
    h.client_gone()
    assert list(link.ports) == [0] and (link.ports[0].mode, link.ports[0].auto, link.ports[0].dup) == (BROADCAST[2],
                                                                                                       False, False)
    link.missed("qpsk-r1/5", 3)
    h.out_cmd.clear()
    h.after_step(False)
    assert not any(c.startswith("BCAST") for c in h.out_cmd)


def test_a_station_not_listening_refuses_a_connect_at_once():
    a, b = Engine("W1AW", seed=61), Engine("K2XYZ", seed=62)
    a.connect("K2XYZ", 2)
    t0 = a.now
    assert link(a, b, 20, 60, lambda: a.session.state == S.CLOSED)
    assert a.session.close_reason == "NOT_LISTENING"
    assert a.now - t0 < 10  # the first try's answer: no retries
    assert b.session.state == S.IDLE


def test_a_station_in_a_session_refuses_a_third_and_keeps_its_session():
    a, b, c = Engine("W1AW", seed=63), Engine("K2XYZ", seed=64), Engine("N0CALL", seed=65)
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 20, 60, lambda: a.session.state == S.CONNECTED == b.session.state)
    c.connect("K2XYZ", 2)
    rng = np.random.default_rng(66)
    sigma = np.sqrt((FS / 2) / SNR_REF_BW_HZ / 10 ** 2)
    outs = [np.zeros(BLOCK)] * 3
    for _ in range(int(60 * FS / BLOCK)):  # three on one channel
        outs = [e.step(2.2 * sum(o for j, o in enumerate(outs) if j != i) + rng.normal(0, sigma, BLOCK))[0]
                for i, e in enumerate((a, b, c))]
        if c.session.state == S.CLOSED:
            break
    assert c.session.close_reason == "BUSY"
    assert a.session.state == S.CONNECTED == b.session.state
    a.session.write(b"still here")
    assert link(a, b, 20, 120, lambda: b.session.read() == b"still here", seed=67)


def _accepting(b, inbox):
    """b's Host with serve()'s ACCEPT plumbing: its _Dialer, the "dialed" inbox items handled as serve() does."""
    from data2g.host import _Dialer

    b.dial = dialer = _Dialer(inbox)

    def step():
        while not inbox.empty():
            _, (c, d) = inbox.get()
            if c is dialer.sock:
                b.data_in(d) if d else b.engine.session.disconnect()
        b.after_step(bool(b.engine.tx))
        if dialer.sock is not None:
            dialer.send(bytes(b.out_data))
            b.out_data.clear()
            if b.engine.session.state not in (S.CONNECTED, S.DISCONNECTING):
                dialer.close()
    return dialer, step


def test_accept_puts_a_session_on_its_own_connection():
    import queue
    import socket

    from data2g.host import Host

    srv = socket.create_server(("127.0.0.1", 0))
    a, b = Host(Engine("W1AW", seed=71)), Host(Engine("K2XYZ", seed=72))
    b.command(f"ACCEPT :{srv.getsockname()[1]}")
    assert b.out_cmd == ["OK"] and b.engine.session.state == S.LISTEN
    dialer, b_step = _accepting(b, queue.Queue())
    a.command("CONNECT W1AW K2XYZ")

    def pump(cond):
        def f():
            a.after_step(bool(a.engine.tx))
            b_step()
            return cond()
        return f
    assert link(a.engine, b.engine, 20, 60, pump(lambda: f"CONNECTED W1AW K2XYZ {BW_NAME[2]}" in a.out_cmd))
    conn, _ = srv.accept()  # made when the CONNECT was answered
    conn.settimeout(0.01)
    a.data_in(b"to the server")
    got = bytearray()

    def server_got():
        try:
            got.extend(conn.recv(100))
        except TimeoutError:
            pass
        return got == b"to the server"
    assert link(a.engine, b.engine, 20, 120, pump(server_got), seed=73)
    assert not b.out_data  # nothing went to the data port
    conn.sendall(b"from the server")
    assert link(a.engine, b.engine, 20, 120, pump(lambda: bytes(a.out_data) == b"from the server"), seed=74)
    conn.close()  # the server hangs up: the session ends
    assert link(a.engine, b.engine, 20, 60, pump(lambda: "DISCONNECTED" in a.out_cmd and dialer.sock is None),
                seed=75)
    assert b.engine.session.state == S.LISTEN  # still accepting
    srv.close()


def test_accept_refuses_a_connect_it_cannot_route():
    import queue
    import socket

    from data2g.host import Host

    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.close()  # nothing there
    a, b = Host(Engine("W1AW", seed=76)), Host(Engine("K2XYZ", seed=77))
    for bad in ("ACCEPT", "ACCEPT 8301", "ACCEPT :x", "ACCEPT :0", "ACCEPT :70000"):
        b.command(bad)
    assert b.out_cmd == ["WRONG"] * 5
    b.out_cmd.clear()
    b.command("ACCEPT :8400", "192.0.2.7")  # the default host: where the command came from
    assert b.accept_addr == ("192.0.2.7", 8400)
    b.command("ACCEPT 10.0.0.1:8400", "192.0.2.7")
    assert b.accept_addr == ("10.0.0.1", 8400)
    b.command(f"ACCEPT 127.0.0.1:{port}")
    _, b_step = _accepting(b, queue.Queue())
    a.command("CONNECT W1AW K2XYZ")

    def pump():
        a.after_step(bool(a.engine.tx))
        b_step()
        return a.engine.session.state == S.CLOSED
    assert link(a.engine, b.engine, 20, 60, pump)
    assert a.engine.session.close_reason == "REFUSED"
    assert "DISCONNECTED" in a.out_cmd and not any(x.startswith("CONNECTED") for x in a.out_cmd + b.out_cmd)


def test_a_reply_whose_header_is_missed_is_not_polled_over(caplog):
    """The master's receiver misses every header (a weak CPM reply's): the
    energy on air holds its timeout until the data reply it asked for ends
    (Engine._carrier_hold), and a window of noise alone does not."""
    import logging

    a, b = Engine("W1AW", seed=21), Engine("K2XYZ", seed=22)
    b.listen()
    # the noise floor: a quiet channel heard first, long enough that a 12 s reply
    # (20 codewords since protocol 15) does not become the floor before it ends
    link(a, b, 10, 16, lambda: False, seed=20)
    a.connect("K2XYZ", 2)
    assert link(a, b, 10, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    b.session.write(np.random.default_rng(23).bytes(20000))
    got = bytearray()
    assert link(a, b, 10, 120, lambda: got.extend(a.session.read()) or (len(got) > 0 and b.tx is not None), seed=24)
    if a.receiver is None:
        pytest.skip("the C++ engine's receiver can't be made deaf (span_z parity: test_noise_profile)")
    a.receiver.feed = lambda x: []  # deaf to headers; the noise profile still hears the audio
    rng = np.random.default_rng(25)
    sigma = np.sqrt((FS / 2) / SNR_REF_BW_HZ / 10 ** (10 / 10))
    a_out = b_out = np.zeros(BLOCK)
    a_on = b_off = None  # a's first key-up, and the end of b's reply (on air as a went deaf)
    with caplog.at_level(logging.INFO, logger="data2g.engine"):
        while a_on is None:
            a_out, a_ptt = a.step(2.2 * b_out + rng.normal(0, sigma, BLOCK))
            b_out, b_ptt = b.step(2.2 * a_out + rng.normal(0, sigma, BLOCK))
            a_on = a.now if a_ptt else None
            b_off = b_off or (None if b_ptt else b.now)
    assert "holding the timeout" in caplog.text
    assert b_off is not None and a_on > b_off
    caplog.clear()
    with caplog.at_level(logging.INFO):  # the peer is gone: noise only
        for _ in range(int(30 * FS / BLOCK)):
            a.step(rng.normal(0, sigma, BLOCK))
    assert "timeout" in caplog.text
    assert "holding the timeout" not in caplog.text


def test_timeout_sets_the_idle_close():
    from data2g.host import Host

    a, b = Host(Engine("W1AW", seed=71)), Host(Engine("K2XYZ", seed=72))
    for line in ("LISTEN ON", "DATA2G ON"):
        b.command(line)
    for line in ("TIMEOUT", "DATA2G ON", "TIMEOUT", "TIMEOUT 0", "TIMEOUT -5", "TIMEOUT inf", "TIMEOUT x",
                 "TIMEOUT 20", "TIMEOUT"):
        a.command(line)
    assert a.out_cmd == ["WRONG", "OK", "TIMEOUT 300.0"] + ["WRONG"] * 4 + ["OK", "TIMEOUT 20.0"]
    a.command("CONNECT W1AW K2XYZ")

    def pump(until):
        def f():
            a.after_step(bool(a.engine.tx))
            b.after_step(bool(b.engine.tx))
            return until()
        return f
    assert link(a.engine, b.engine, 12, 30, pump(lambda: a.engine.session.state == S.CONNECTED), seed=1)
    t0 = a.engine.now
    assert link(a.engine, b.engine, 12, 60, pump(lambda: "DISCONNECTED IDLE" in a.out_cmd), seed=2)
    assert a.engine.now - t0 < 40  # 20 s, then the DISC exchange
    assert "DISCONNECTED PEER" in b.out_cmd
    a.client_gone()
    a.command("DATA2G ON")
    a.command("TIMEOUT")
    assert a.out_cmd[-1] == "TIMEOUT 300.0"  # the default again: the setting was the client's


def test_retries_sets_this_clients_connect_retries():
    from data2g.host import Host

    a, b = Host(Engine("W1AW", seed=75)), Host(Engine("K2XYZ", seed=76))  # b: not listening, never answers
    for line in ("RETRIES", "RETRIES -1", "RETRIES 21", "RETRIES x", "RETRIES 1.0", "RETRIES 001", "RETRIES"):
        a.command(line)
    assert a.out_cmd == ["RETRIES 5"] + ["WRONG"] * 4 + ["OK", "RETRIES 1"]
    a.command("CONNECT W1AW N0CALL")

    def gave_up():
        a.after_step(bool(a.engine.tx))
        return a.engine.session.state == S.CLOSED
    assert link(a.engine, b.engine, 20, 60, gave_up)
    assert a.engine.session.close_reason == "NO_ANSWER" and a.engine.session._tries == 2  # the first and one retry
    a.client_gone()
    a.command("RETRIES")
    assert a.out_cmd[-1] == "RETRIES 5"  # the default again: the setting was the client's


def test_the_shifter_hears_each_peer_bursts_energy():
    """The engine reads each peer burst's in-band energy (predictor.N_ENERGY)
    and hands it to its session's shifter. Under --native the C++ Engine
    calls the Python-side shifter through the bindings' policy bridge, which
    once forwarded observe but not observe_energy or expected_reply: native
    speed sweeps then ran without energy inputs and picked slower modes
    (2300 MPP 15 dB: 13459 B/min against Python's 17508)."""
    a, b = Engine("W1AW", seed=21), Engine("K2XYZ", seed=22)
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 20, 60, lambda: a.session.state == S.CONNECTED == b.session.state)
    a.session.write(np.random.default_rng(23).bytes(3000))
    link(a, b, 20, 40, lambda: False, seed=24)
    assert a.session.policy.energy_features() is not None
    assert b.session.policy.energy_features() is not None


@pytest.mark.hf_only("nods answer on CPM grids FM does not listen on (no CPM, plan Q2)")
def test_nods_on_audio(monkeypatch):
    """A CPM session's control-only replies go as nods (docs/arq.md §3b)
    once the expected slot is learned, and the caller's engine finds them
    in that slot: the data still arrives whole. Each nod heard reaches the
    policy (observe_nod: no measurements, issue #460)."""
    from data2g.arq import link as LK
    from data2g.arq import policy as G

    monkeypatch.setattr(LK, "NOD", True)

    class CpmOnly(G.GearShifter):
        def choose(self, station, escalation):
            if escalation:
                return super().choose(station, escalation)
            m = "fsk16r25-r1/2"
            return m, G.slots_for(G.MODES[m], 12.0, station.tx.pending(), station.peer_wants_dup)

        def recommend(self, station):  # the data goes in fsk16r25 whatever is recommended: one steady mode, so
            data, size, reply = super().recommend(station)  # that the reply's step fits a nod under any model
            self.rec0 = getattr(self, "rec0", data)
            return self.rec0, size, reply

        def observe_nod(self, now):
            self.nods_seen = getattr(self, "nods_seen", 0) + 1
            super().observe_nod(now)

    a, b = Engine("W1AW", policy=CpmOnly, seed=11), Engine("K2XYZ", policy=CpmOnly, seed=12)
    b.listen()
    a.connect("K2XYZ", 2)
    assert link(a, b, 10, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    up = np.random.default_rng(13).bytes(300)
    a.session.write(up)
    got = bytearray()
    assert link(a, b, 10, 400, lambda: got.extend(b.session.read()) or len(got) >= len(up), seed=14)
    assert bytes(got) == up
    sent, heard = b.session.station.stats["tx_nod"], a.session.station.stats["rx_nod"]
    assert sent >= 2 and heard >= sent - 1, (sent, heard)
    assert getattr(a.session.policy, "nods_seen", 0) == heard


@pytest.mark.hf_only("FM's ROBUST_FAST is its ROBUST_CONNECT")
def test_pending_on_a_robust_fast_connect_retry():
    """A CONNECT's retries go in ROBUST_CONNECT (fsk16r25-r1/2) and ROBUST_FAST
    (fsk8w50-r1/2), carrying a 3-bit callee hash in the CPM header. With
    pending="fsk", a listening station whose call matches raises PENDING on both
    retries (here accept_connect refuses so both tries are heard and cancelled)."""
    a, b = Engine("W1AW", seed=81), Engine("K2XYZ", seed=82)
    b.pending = "fsk"
    b.set_accept_connect(lambda *_: False)  # refuse after decode, or just drop replies: test with a matching hash
    # Find a callsign that collides with K2XYZ on the 3-bit CPM hash (so b raises PENDING on CPM tries)
    # without matching K2XYZ's actual call (so b never answers and a sends all 3 tries: OFDM, fsk16r25, fsk8w50).
    from data2g.config import connect_hash

    target_h3 = connect_hash("K2XYZ", 3)
    other = next(f"N{i}CALL" for i in range(1, 50)
                 if connect_hash(f"N{i}CALL", 3) == target_h3 and connect_hash(f"N{i}CALL", 6) != connect_hash("K2XYZ", 6))
    b.listen()
    seen = []

    def drain():
        seen.extend(e for e in b.events() if e in ("PENDING", "CANCELPENDING"))
        return len(seen) >= 4
    a.connect(other, 2, tries=3)
    assert link(a, b, 20, 120, drain, seed=83)
    assert seen == ["PENDING", "CANCELPENDING"] * 2, seen


def test_pending_on_a_connect_header_then_connected_or_cancelled():
    """PENDING (docs/pending-header.md): raised on a CONNECT header whose callee
    hash matches a registered call (MYCALL or alias) while listening, before its
    body is read; CONNECTED follows if it connects, CANCELPENDING on a hash
    collision or failed body. Default "all" covers both OFDM and robust retries;
    non-matching CONNECTs and CQ frames raise nothing."""
    from data2g.config import connect_hash

    a, b = Engine("W1AW", seed=71), Engine("K2XYZ", seed=72)
    b.set_call("K2XYZ", "K2XYZ-10")
    b.listen()
    seen = []

    def drain():
        seen.extend(e for e in b.events() if e in ("PENDING", "CANCELPENDING") or e.startswith("CONNECTED"))
        return False

    # Non-matching callee (different hash on both 6-bit OFDM and 3-bit CPM): no PENDING on any try
    other = next(f"N{i}CALL" for i in range(1, 50)
                 if connect_hash(f"N{i}CALL", 6) not in (connect_hash("K2XYZ", 6), connect_hash("K2XYZ-10", 6))
                 and connect_hash(f"N{i}CALL", 3) not in (connect_hash("K2XYZ", 3), connect_hash("K2XYZ-10", 3)))
    a.connect(other, 2, tries=2)
    assert link(a, b, 20, 25, drain, seed=73) is False and seen == [], seen
    a.abort()
    b.events()

    # CQ frame in the same connect mode: not a CONNECT header -> no PENDING
    a.send_cq("W1AW", 2)
    assert link(a, b, 20, 6, drain, seed=75) is False and seen == [], seen
    b.events()

    # Matching alias on default "all", first try (OFDM): PENDING, then CONNECTED and no cancel
    a.connect("K2XYZ-10", 2)
    assert link(a, b, 20, 60, lambda: drain() or b.session.state == S.CONNECTED, seed=74)
    drain()
    assert seen == ["PENDING", "CONNECTED W1AW"], seen


def _unknown_head(seconds: float, narrow: bool, version: int = 0, snr: float = -8.0, tail: float = 4.0):
    """Noise with a head of a mode nobody knows 2 s in and nothing after it: its burst faded out, or a gap -> (audio,
    when the hold it states ends)."""
    from data2g import hfchannel

    h = front.hold_header(9, seconds, version)
    x = front.narrow_head_audio(h, 1.0) if narrow else front.tones_audio(front.FLOOR_GRID, front.floor_head_symbols(h), 1.0)
    end = 2.0 + front.hold_s(h, narrow)
    y = np.concatenate([np.zeros(2 * FS), x])
    return hfchannel.awgn(np.pad(y, (0, int((end + tail) * FS) - len(y))), snr, seed=5, s_power=1.0), end


@pytest.mark.skipif(not front.ENABLED, reason="FM has no fronts")
@pytest.mark.parametrize("narrow", [False, True])
def test_an_unknown_heads_hold_keeps_busy_to_its_stated_end(narrow):
    """#507: BUSY from when the head is read until the time it states, with nothing on air to keep it, and no longer;
    no header, burst or session event."""
    y, end = _unknown_head(8.0, narrow)
    e = Engine("W1AW", seed=1)
    busy = []
    for i in range(0, len(y) - BLOCK + 1, BLOCK):
        e.step(y[i:i + BLOCK])
        busy.append(e.channel_busy)
    t = (np.arange(len(busy)) + 1) * BLOCK / FS
    read = 2.0 + 2.24 + 0.5  # the head is in and read (sensing may light BUSY on the head itself before)
    assert all(b for b, at in zip(busy, t) if read < at < end - 0.1)
    assert not any(b for b, at in zip(busy, t) if at < 2.0 or at > end + 0.1)
    assert e.events() == []


@pytest.mark.skipif(not front.ENABLED, reason="FM has no fronts")
def test_a_head_that_states_no_hold_holds_nothing():
    """Version 3 says nothing to this version: energy BUSY only, and there is none once the head is over."""
    from data2g import hfchannel

    h = front.FloorHeader(9, 15, True, version=3)
    x = front.tones_audio(front.FLOOR_GRID, front.floor_head_symbols(h), 1.0)
    y = hfchannel.awgn(np.concatenate([np.zeros(2 * FS), x, np.zeros(8 * FS)]), -8.0, seed=5, s_power=1.0)
    e = Engine("W1AW", seed=1)
    for i in range(0, len(y) - BLOCK + 1, BLOCK):
        e.step(y[i:i + BLOCK])
        assert not e.channel_busy or i < 7 * FS  # (sensing has the head in its window till then)


@pytest.mark.skipif(not front.ENABLED, reason="FM has no fronts")
def test_kiss_waits_out_a_stated_hold_past_the_busy_limit():
    """The limit is for a BUSY that may be stuck; a hold a head states ends by itself."""
    from data2g.kisslink import KissLink

    y, end = _unknown_head(12.0, True)
    e = Engine("W1AW", seed=1, kiss=KissLink(busy_limit_s=3.0, persist=255, slot_s=0.1))
    tx = None
    for i in range(0, len(y) - BLOCK + 1, BLOCK):
        if i == 6 * FS:
            e.kiss.enqueue(b"frame")
        if e.step(y[i:i + BLOCK])[1] and tx is None:
            tx = i / FS
    assert tx is not None and end - 0.1 <= tx <= end + 0.5


@pytest.mark.skipif(not front.ENABLED, reason="FM has no fronts")
def test_a_stated_hold_outlasts_our_own_burst_and_does_not_stop_a_call():
    """A session's bursts go under a hold (#507: BUSY only), and the hold is still there after them, though the
    receiver was reset; BUSY is off while we transmit."""
    y, end = _unknown_head(30.0, True)
    e = Engine("W1AW", seed=1)
    seen = []
    for i in range(0, len(y) - BLOCK + 1, BLOCK):
        if i == 6 * FS:
            assert e.channel_busy
            e.connect("K2XYZ", 2, tries=1)
        ptt = e.step(y[i:i + BLOCK])[1]
        seen.append((i / FS, ptt, e.channel_busy))
    on = [t for t, ptt, _ in seen if ptt]
    assert on and on[0] < 8.0
    last = max(t for t in on if t < end)
    assert last < end - 2.0  # (the call is over before the hold is)
    assert all(busy for t, ptt, busy in seen if last + 0.3 < t < end - 0.2)
    assert not any(busy for t, ptt, busy in seen if t > end + 0.1)


def test_kiss_waits_for_a_data2g_burst_joined_partway():
    """A KISS station whose own transmission covers another burst's start
    (no header heard) holds its next queued KISS burst while data2g_on_air
    sees the rest of the burst, and sends once it finishes; BUSY stays off
    while transmitting."""
    from data2g import codes, hfchannel, modem
    from data2g.arq.policy import slots_for
    from data2g.kisslink import KissLink

    k = KissLink(persist=255, slot_s=0.1)
    k.set_mode(0, "qpsk-r1/2")
    e = Engine("W1AW", seed=81, kiss=k)
    spec = modem.SUBMODES["qpsk-r1/2"]
    rng = np.random.default_rng(82)
    other = modem.modulate([rng.bytes(codes.payload_bytes(spec)) for _ in range(slots_for(spec, 12.0))], spec)
    # 7 s of the other burst's middle (no preamble/header/copy), followed by noise
    mid = other[3 * FS:10 * FS]
    y = hfchannel.awgn(np.concatenate([np.zeros(2 * FS), mid, np.zeros(8 * FS)]), 6.0,
                       seed=83, s_power=hfchannel.active_power(mid))
    blk = FS // 10
    tx_at = None
    saw_busy = False
    for i in range(0, len(y), blk):
        if i == 5 * FS:  # queue while the other burst is midway on air
            k.enqueue(b"hello")
        _, ptt = e.step(y[i:i + blk])
        if ptt:
            assert not e.channel_busy, "BUSY must stay off while transmitting"
            if tx_at is None:
                tx_at = i / FS
        elif 4.5 <= i / FS <= 8.5 and e.channel_busy:
            saw_busy = True
    assert saw_busy, "BUSY should light on a Data2G burst joined partway"
    assert tx_at is not None and tx_at >= 9.0, f"KISS keyed over the burst at {tx_at} s"


def test_kiss_waits_after_its_own_burst_for_one_begun_under_it():
    """Another station's burst begins while we transmit a KISS burst: the
    receiver, reset at our TX end, can't read it for SENSE_BLIND_S, so
    the KISS hold is held over that gap. A frame queued as our burst ends
    waits for the other burst to finish."""
    from data2g import codes, hfchannel, modem
    from data2g.arq.policy import slots_for
    from data2g.kisslink import KissLink

    k = KissLink(persist=255, slot_s=0.1)
    k.set_mode(0, "qpsk-r1/2")
    e = Engine("W1AW", seed=91, kiss=k)
    spec = modem.SUBMODES["qpsk-r1/2"]
    rng = np.random.default_rng(92)
    other = modem.modulate([rng.bytes(codes.payload_bytes(spec)) for _ in range(slots_for(spec, 12.0))], spec)
    mid = other[2 * FS:11 * FS]  # 9 s of the other burst, under ours from 0.5 s
    y = hfchannel.awgn(np.concatenate([np.zeros(FS // 2), mid, np.zeros(6 * FS)]), 6.0,
                       seed=93, s_power=hfchannel.active_power(mid))
    blk = FS // 10
    k.enqueue(b"first")
    keyed, ended, second = [], None, None
    for i in range(0, len(y), blk):
        _, ptt = e.step(y[i:i + blk])
        t = (i + blk) / FS
        if ptt:
            keyed.append(t)
            if ended is not None and second is None:
                second = t
        elif keyed and ended is None:
            ended = t
            k.enqueue(b"second")  # queued as our burst ends: nothing deferred it
    assert keyed and ended is not None and ended < 7.0, (keyed[:1], ended)
    assert second is None or second >= 9.5, f"KISS keyed over the other burst at {second} s"


@pytest.mark.skipif(PROFILE != "hf", reason="CPM is HF only")
@pytest.mark.parametrize("dup", [False, True])
def test_heard_span_covers_a_cpm_burst(dup):
    """A CPM burst's heard span is its audio's length, a dup burst's second control included (Hand timing)."""
    from data2g import codes, cpm
    from data2g.arq.engine import _heard_span
    from data2g.arq.modes import MODES

    spec = cpm.SPECS["fsk16r25-r1/2"]
    ctl = cpm.CTL[spec.grid]
    rng = np.random.default_rng(7)
    coded = [codes.encode(ctl, rng.bytes(codes.payload_bytes(ctl)))] * (1 + dup)
    coded.append(codes.encode(spec, rng.bytes(codes.payload_bytes(spec))))
    x = cpm.modulate(spec, coded, dup)
    h = {"head": 0, "stream_end": len(x), "n_cw": len(coded), "dup": dup}
    start, secs = _heard_span(h, len(x) / FS, MODES[spec.name])
    assert abs(start) < 1e-9 and abs(secs - len(x) / FS) <= 2 * cpm.RAMP_S + 1e-9


def peer_disc_transcript(Engine, Host, data2g):
    """The peer DISCONNECTs while a still has most of 20 kB queued (#492):
    a's command lines, per step, until it has closed, then one more write."""
    a, b = Host(Engine("NOCALL", seed=4)), Host(Engine("NOCALL", seed=5))
    for line in ("MYCALL K2XYZ", "LISTEN ON"):
        b.command(line)
    for line in ("LISTEN ON", "DATA2G " + ("ON" if data2g else "OFF"), "CONNECT W1AW K2XYZ"):
        a.command(line)  # listening: the engine replaces the closed session with an empty one
    out = []

    def pump():
        a.after_step(bool(a.engine.tx))
        b.after_step(bool(b.engine.tx))
        out.append(list(a.out_cmd))
        a.out_cmd.clear()
    assert link(a.engine, b.engine, 12, 60, lambda: pump() or a.engine.session.state == S.CONNECTED, seed=1)
    a.data_in(np.random.default_rng(2).bytes(20000))
    b.command("DISCONNECT")
    assert link(a.engine, b.engine, 12, 120, lambda: pump() or any(x.startswith("DISCONNECTED") for x in out[-1]),
                seed=2)
    from data2g.host import BUFFER_REPEAT_S

    for _ in range(int(1.2 * BUFFER_REPEAT_S * FS / BLOCK)):  # no repeat, no BUFFER 0
        a.engine.step(np.zeros(BLOCK))
        pump()
    a.data_in(b"F> BC\r")  # a write releases the hold: answered from the new session
    pump()
    return out


@pytest.mark.parametrize("data2g", [False, True])
def test_unacked_bytes_at_close_are_the_last_buffer(data2g):
    """#492: the session closes with bytes the peer never acked. The last
    BUFFER line counts them (VARA's plain figure, credit or not), not the
    next, empty session's 0, and it stays until the client writes again."""
    from data2g.host import Host

    out = peer_disc_transcript(Engine, Host, data2g)
    flat = [x for lines in out[:-1] for x in lines]
    end = max(i for i, x in enumerate(flat) if x.startswith("DISCONNECTED"))
    bufs = [int(x.split()[1]) for x in flat[:end] if x.startswith("BUFFER ")]
    assert 0 < bufs[-1] <= 20000
    assert not any(x.startswith("BUFFER ") for x in flat[end:])
    # DATA2G ON drops a write before CONNECTED
    assert [x for x in out[-1] if x.startswith("BUFFER ")] == ["BUFFER 0" if data2g else "BUFFER 6"]
