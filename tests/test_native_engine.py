"""The C++ Engine (pure C++: GearPolicy, C++ random draws, its own TX
audio) against the Python Engine through test_engine's simulated channel,
both directions, a VARA session and KISS: the port plan's Phase 2 exit. And
the recorder's files, read the way the analysis scripts read them."""

import json

import numpy as np
import pytest

from data2g import config, kisslink
from data2g.arq import engine as E
from data2g.arq import frames as F
from data2g.arq import phy as PHY
from data2g.arq import session as S
from test_engine import link
from test_kiss import frame


def _pair(native, reference, cpp_calls, tmp_path, **kw):
    cpp = native.engine.Engine("W1AW", seed=1, record_dir=str(tmp_path / "cpp"), **kw.get("cpp", {}))
    py = reference(E, "Engine")("K2XYZ", seed=2, record_dir=tmp_path / "py", **kw.get("py", {}))
    return (cpp, py) if cpp_calls else (py, cpp)


@pytest.mark.parametrize("cpp_calls", [True, False], ids=["cpp-calls-python", "python-calls-cpp"])
def test_a_session_between_cpp_and_python_engines(native, reference, cpp_calls, tmp_path):
    a, b = _pair(native, reference, cpp_calls, tmp_path)
    b.listen()
    a.connect(b.call, 2)
    assert link(a, b, 12, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    rng = np.random.default_rng(3)
    up = rng.bytes(1500) + (b"CQ CQ de W1AW QTH FN31 RST 599 GM OM 73 " * 40)[:1500]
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
    a.session.disconnect()
    assert link(a, b, 12, 60, lambda: a.session.state == S.CLOSED and b.session.state == S.CLOSED, seed=2)
    ev_a, ev_b = a.events(), b.events()
    assert ev_a[0] == f"CONNECTED {b.call}" and ev_a[-1].startswith("DISCONNECTED"), ev_a
    assert ev_b[:2] == ["PENDING", f"CONNECTED {a.call}"] and ev_b[-1].startswith("DISCONNECTED"), ev_b
    _same_records(tmp_path)


def _same_records(d):
    """The C++ recording has the Python one's files, kinds and fields."""
    keys = {}
    for side in ("cpp", "py"):
        ev = [json.loads(line) for line in open(d / side / "events.jsonl")]
        keys[side] = {e["kind"]: set(e) for e in ev}
        rx = [e for e in ev if e["kind"] == "rx"]
        assert rx and all(e["meas"] is None or set(e["meas"]) >= {"snr_est", "mi_gray-qam4"} for e in rx)
        assert all(e["noise"] is None or len(e["noise"]["noise_db"]) == 5 for e in rx)
        for e in rx:
            audio = np.load(d / side / e["file"])["audio"]
            assert audio.dtype == np.float32 and audio.ndim == 1 and len(audio)
        tx = [e for e in ev if e["kind"] == "tx"]
        assert tx and all(len(s["mask"]) == 3 and bytes.fromhex(s["payload"]) for e in tx for s in e["slots"])
        f16 = np.fromfile(d / side / "audio_in.f16", dtype=np.float16)
        assert len(f16) % (E.FS // 10) == 0 and np.isfinite(f16).all()
    assert keys["cpp"] == keys["py"]


@pytest.mark.parametrize("cpp_calls", [True, False], ids=["cpp-calls-python", "python-calls-cpp"])
def test_id_frames_between_cpp_and_python_engines(native, reference, cpp_calls, tmp_path):
    """ID frames (docs/arq.md §7a) each way: ahead of a turn when due, and
    once more after the session, heard by the other implementation."""
    a, b = _pair(native, reference, cpp_calls, tmp_path)
    a.id_interval_s = b.id_interval_s = 3.0
    b.listen()
    a.connect(b.call, 2)
    assert link(a, b, 12, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    key = a.session.station.key
    up, down = bytes(range(256)) * 40, bytes(range(255, -1, -1)) * 20
    a.session.write(up)
    b.session.write(down)
    got_a, got_b, ev_a, ev_b = bytearray(), bytearray(), [], []

    def poll():
        got_a.extend(a.session.read())
        got_b.extend(b.session.read())
        ev_a.extend(a.events())
        ev_b.extend(b.events())
    assert link(a, b, 12, 240, lambda: poll() or (len(got_b) >= len(up) and len(got_a) >= len(down)), seed=3)
    assert bytes(got_b) == up and bytes(got_a) == down
    assert f"ID {a.call} {key}" in ev_b and f"ID {b.call} {key}" in ev_a
    a.session.disconnect()
    assert link(a, b, 12, 60, lambda: poll() or (a.session.state == S.CLOSED and b.session.state == S.CLOSED), seed=4)
    n_a, n_b = ev_a.count(f"ID {b.call} {key}"), ev_b.count(f"ID {a.call} {key}")
    assert link(a, b, 12, 30, lambda: poll() or (ev_a.count(f"ID {b.call} {key}") > n_a
                                                 and ev_b.count(f"ID {a.call} {key}") > n_b), seed=5)
    _same_records(tmp_path)
    # each says which side it is and who the other is, the same from both implementations
    said = set()
    for e in (json.loads(line) for f in tmp_path.rglob("events.jsonl") for line in open(f)):
        if e["kind"] == "tx" and e["slots"] and bytes.fromhex(e["slots"][0]["payload"])[4:5] == bytes([F.T_ID]):
            assert len(e["slots"]) == 1
            ext = F.Control.unpack([bytes.fromhex(e["slots"][0]["payload"])]).ext
            said.add((F.unpack_id(ext[F.T_ID])[0], *F.unpack_id_side(ext[F.T_ID_SIDE])))
    assert said == {(a.call, 0, b.call), (b.call, 1, a.call)}


def test_kiss_between_cpp_and_python_engines(native, reference):
    cpp = native.engine.Engine("W1AW", seed=3, kiss=native.kisslink.KissLink())
    py = reference(E, "Engine")("K2XYZ", seed=4, kiss=kisslink.KissLink())
    heard = []
    to_py, to_cpp = frame("APRS", "W1AW", 0x03, b"!from C++"), frame("APRS", "K2XYZ", 0x03, b"!from Python")
    cpp.kiss.enqueue(to_py)
    cpp.kiss.enqueue(b"vara cmd1 from C++", cmd=1)
    assert link(cpp, py, 12, 30, lambda: (0, to_py, 0) in py.kiss_rx and (0, b"vara cmd1 from C++", 1) in py.kiss_rx)
    py.kiss.enqueue(to_cpp)
    py.kiss.enqueue(b"vara cmd2 from Python", cmd=2)
    assert link(cpp, py, 12, 30, lambda: heard.extend(cpp.take_kiss_rx())
                or ((0, to_cpp, 0) in heard and (0, b"vara cmd2 from Python", 2) in heard), seed=1)


def test_broadcast_groups_between_cpp_and_python_engines(native, reference):
    """A group with FROM each way (the wire format: group+from TLV, group-key
    masks): frames on the opened port, HEARD with the sender, the ack after."""
    cpp = native.engine.Engine("W1AW", seed=5, kiss=native.kisslink.KissLink())
    py = reference(E, "Engine")("K2XYZ", seed=6, kiss=kisslink.KissLink())
    nc, np_ = cpp.kiss.open("CHAT", "W1AW"), py.kiss.open("chat", "k2xyz")
    cpp.kiss.enqueue(b"hello from C++", nc, ack="tag-c")
    assert link(cpp, py, 12, 30, lambda: (np_, b"hello from C++", 0) in py.kiss_rx)
    assert any(e.startswith(f"BCAST {np_} HEARD W1AW ") for e in py.kiss.take_events()) and cpp.kiss.take_acks() == [(nc, "tag-c")]
    heard = []
    py.kiss.enqueue(b"hello from Python", np_, ack="tag-p")
    assert link(cpp, py, 12, 30, lambda: heard.extend(cpp.take_kiss_rx()) or (nc, b"hello from Python", 0) in heard, seed=1)
    assert any(e.startswith(f"BCAST {nc} HEARD K2XYZ ") for e in cpp.kiss.take_events()) and py.kiss.take_acks() == [(np_, "tag-p")]


def test_receive_accept_matches_python(native):
    assert native.engine.receive_accept() == E.receive_accept().max_cw


def test_float16_and_json_numbers_as_numpy_and_json_write_them(native):
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 10000), rng.normal(0, 1e-5, 1000), [0.0, -0.0, 65504.0, 65519.9, 65520.0,
                        1e6, -1e6, 2.0 ** -24, 2.0 ** -25, 1 + 2.0 ** -11, 1 + 3 * 2.0 ** -11, np.inf, -np.inf]])
    with np.errstate(over="ignore"):  # 1e6 to inf, as meant
        want = x.astype(np.float16).view(np.uint16)
    assert np.array_equal(native.engine.to_f16(x), want)
    for v in (0.0, 1.0, 60.0, -2.5, 1e-5, 0.0001, 123456.789, 1e16, 1.5e300, 1 / 3, float("nan"), float("inf")):
        assert native.engine.json_num(v) == json.dumps(v)


def test_worker_mode_steps_and_stops_without_the_gil(native):
    """Worker mode (real time only, so no session here: test_engine.cpp
    holds one): steps release the GIL, and deleting the engine joins its
    worker."""
    e = native.engine.Engine("W1AW", seed=5, worker=True)
    rng = np.random.default_rng(6)
    for _ in range(30):
        out, ptt = e.step(rng.normal(0, 0.1, E.FS // 10))
        assert len(out) == E.FS // 10 and not ptt
    with pytest.raises(ValueError):
        e.receiver = object()
    del e
    with pytest.raises(ValueError):
        native.engine.Engine("W1AW", policy=lambda: None, worker=True)


@pytest.mark.parametrize("cpp_calls", [True, False], ids=["python-nods-to-cpp", "cpp-nods-to-python"])
@pytest.mark.hf_only("nods are CPM, which FM does not listen for (plan Q2)")
def test_nods_between_cpp_and_python_engines(native, reference, cpp_calls, tmp_path):
    """A CPM session between the two engines: the callee's control-only
    replies go as nods (docs/arq.md §3b) and the caller's engine finds them,
    whichever implementation is on each side."""
    from data2g.arq import policy as G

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

    a, b = _pair(native, reference, cpp_calls, tmp_path, cpp=dict(policy=CpmOnly), py=dict(policy=CpmOnly))
    b.listen()
    a.connect(b.call, 2)
    assert link(a, b, 10, 60, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED)
    up = np.random.default_rng(13).bytes(300)
    a.session.write(up)
    got = bytearray()
    assert link(a, b, 10, 400, lambda: got.extend(b.session.read()) or len(got) >= len(up), seed=14)
    assert bytes(got) == up
    sent, heard = b.session.station.stats["tx_nod"], a.session.station.stats["rx_nod"]
    assert sent >= 2 and heard >= sent - 1, (sent, heard)


@pytest.mark.skipif(not config.SPREAD_WINDOW, reason="decoding while the burst arrives is FM's (config.SPREAD_WINDOW)")
@pytest.mark.parametrize("cpp", [False, True], ids=["python", "cpp"])
def test_abort_mid_burst_drops_its_half_decoded_codewords(native, reference, cpp):
    """Header starts count from the receiver's reset, so a burst after abort() can start where the one it cut
    short did: it must not go on with that one's decoder."""
    engine, link_ = (native.engine.Engine, native.kisslink.KissLink) if cpp else (reference(E, "Engine"), kisslink.KissLink)
    rx = engine("K2XYZ", seed=2, kiss=link_())
    block, pad = E.FS // 10, np.zeros(E.FS // 2)
    want = [bytes([65 + i]) * 200 for i in range(2)]
    ys = []
    for text in want:
        tx = kisslink.KissLink()
        tx.enqueue(frame("APRS", "W1AW", 0x03, text), 0)
        ys.append(np.concatenate([pad, PHY.tx_audio(tx.next_burst()), pad, pad]))
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, max(map(len, ys)))
    for i in range(0, int(len(ys[0]) * 0.7) // block * block, block):
        rx.step((ys[0] + noise[:len(ys[0])])[i:i + block])
    rx.abort()
    for i in range(0, len(ys[1]) // block * block, block):
        rx.step((ys[1] + noise[:len(ys[1])])[i:i + block])
    assert [f for _, f, _ in rx.take_kiss_rx()] == [frame("APRS", "W1AW", 0x03, want[1])]
