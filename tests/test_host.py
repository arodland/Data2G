"""data2g.host's TCP ports and audio loop, with a fake sound card and no PTT."""

import socket
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from data2g import audio, host


class FakeStream:
    def __init__(self, rate, channels):
        self.rate, self.channels = rate, channels

    def write(self, data):
        assert len(data) % (4 * self.channels) == 0

    def get_output_latency(self):
        return 0.0

    def close(self):
        pass


class FakePA:
    """A stereo sound card (the host opens stereo where it can)."""

    def get_default_input_device_info(self):
        return {"maxInputChannels": 2, "maxOutputChannels": 0}

    def get_default_output_device_info(self):
        return {"maxInputChannels": 0, "maxOutputChannels": 2}

    def open(self, rate, channels, stream_callback=None, input=False, **kw):
        if stream_callback:  # record noise / play what the host queues, in real time
            rng = np.random.default_rng(0)

            def card():
                while True:
                    x = rng.normal(0, 0.01, 1024 * channels).astype(np.float32).tobytes() if input else None
                    stream_callback(x, 1024, None, 0)
                    time.sleep(1024 / rate)
            threading.Thread(target=card, daemon=True).start()
        return FakeStream(rate, channels)


def _connect(port, tries=50):
    for _ in range(tries):
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=5)
        except OSError:
            time.sleep(0.1)
    return socket.create_connection(("127.0.0.1", port), timeout=5)


def test_commands_over_tcp(tmp_path):
    a = SimpleNamespace(mycall="W1AW", host="127.0.0.1", command_port=18310, sample_rate=48000, output_volume=0.0,
                        rigctld_host="localhost", rigctld_port=0, ptt_on_delay_ms=100, ptt_off_delay_ms=0, tx_lead_ms=100,
                        min_header_score=0.0, record_dir=tmp_path, input_device=None, output_device=None,
                        buffer_credit=-1, vara=True, kiss=True, kiss_port=18320, kiss_address="127.0.0.1",
                        kiss_bw=2400, broadcast_mode=None, kiss_busy_limit=60.0, stats_interval=60.0)
    stop = threading.Event()
    th = threading.Thread(target=host.serve, args=(a, FakePA(), stop), daemon=True)
    th.start()
    c, d = _connect(18310), _connect(18311)  # the data port binds after the command port
    c.sendall(b"VERSION\rMYCALL K2XYZ\rLISTEN ON\rBW500\rFOO\r")
    got = b""
    deadline = time.time() + 20
    while got.count(b"\r") < 6 and time.time() < deadline:
        got += c.recv(4096)
    stop.set()
    th.join(timeout=20)
    c.close()
    d.close()
    assert got.split(b"\r")[:6] == [f"VERSION {host.VERSION}".encode(), b"OK", b"REGISTERED K2XYZ", b"OK", b"OK",
                                     b"WRONG"]
    assert (tmp_path / "events.jsonl").exists()


def test_broadcast_port_and_ackmode_over_tcp(tmp_path):
    """A group opened on the command port, a frame sent on its KISS port with
    ACKMODE: the tag comes back on the KISS port once the burst has gone."""
    from data2g import tnc

    a = SimpleNamespace(mycall="W1AW", host="127.0.0.1", command_port=18330, sample_rate=48000, output_volume=0.0,
                        rigctld_host="localhost", rigctld_port=0, ptt_on_delay_ms=100, ptt_off_delay_ms=0, tx_lead_ms=100,
                        min_header_score=0.0, record_dir=tmp_path, input_device=None, output_device=None,
                        buffer_credit=-1, kiss_port=18340, kiss_address="127.0.0.1",
                        kiss_bw=2400, broadcast_mode=None, kiss_busy_limit=60.0, stats_interval=60.0)
    stop = threading.Event()
    th = threading.Thread(target=host.serve, args=(a, FakePA(), stop), daemon=True)
    th.start()
    c, k = _connect(18330), _connect(18340)
    try:
        c.sendall(b"BCAST OPEN APRS\r")
        got = b""
        deadline = time.time() + 20
        while b"\r" not in got and time.time() < deadline:
            got += c.recv(4096)
        assert got.split(b"\r")[0] == b"BCAST PORT 1"
        k.sendall(tnc.kiss_encode(b"\x12\x34" + b"!beacon", 1, tnc.ACKMODE))
        dec, frames = tnc.KissDecoder(), []
        k.settimeout(1.0)
        while not frames and time.time() < deadline + 20:
            try:
                frames += dec.feed(k.recv(4096))
            except socket.timeout:
                pass
        assert frames == [(1 << 4 | tnc.ACKMODE, b"\x12\x34")]
    finally:
        stop.set()
        th.join(timeout=20)
        c.close()
        k.close()


def test_capture_keeps_every_sample():
    """Input queued by the callback while the loop is busy comes out whole, in order, left channel."""
    class PA:
        def open(self, stream_callback, **kw):
            self.cb = stream_callback
            return FakeStream(48000, 2)

    pa = PA()
    cap = audio.Capture(pa, 2, 48000, None)
    ramp = np.arange(10_000, dtype=np.float32)
    for i in range(0, len(ramp), 512):  # the loop stalled: 10k frames arrive before any read
        pa.cb(np.repeat(ramp[i:i + 512], 2).tobytes(), 512, None, 2 if i == 0 else 0)
    stop = threading.Event()
    got = np.concatenate([cap.read(4800, stop), cap.read(4800, stop)])
    assert np.array_equal(got, ramp[:9600])
    assert cap.overflows == 1
    stop.set()
    assert cap.read(4800, stop) is None  # 400 frames left: not a block, and stopping


def test_bad_callsigns_are_wrong_not_fatal():
    from data2g.arq.engine import Engine

    h = host.Host(Engine("W1AW", seed=1))
    h.command("CONNECT W1AW SOMETHINGLONG")
    h.command("MYCALL BAD!CALL")
    h.command("MYCALL W1AW BAD!CALL")  # all or nothing: no REGISTERED
    assert h.out_cmd == ["WRONG", "WRONG", "WRONG"]
    assert h.engine.call == "W1AW" and h.engine.session.state == "idle"


def test_empty_kiss_frame_is_not_queued():
    from data2g.kisslink import KissLink

    k = KissLink()
    k.enqueue(b"")
    assert not k.queue


def test_command_port_takes_several_clients():
    got, closed = [], []
    p = host._Port(("127.0.0.1", 0), lambda line, cid: got.append((line, cid)), True, on_close=lambda: closed.append(1), multi=True)
    port = p.srv.getsockname()[1]
    a, b = (socket.create_connection(("127.0.0.1", port)) for _ in range(2))
    for c in (a, b):
        c.settimeout(2)
    deadline = time.time() + 2
    while len(p.clients) < 2 and time.time() < deadline:
        time.sleep(0.01)
    a.sendall(b"YO\r")
    b.sendall(b"HI\r")
    while len(got) < 2 and time.time() < deadline:
        time.sleep(0.01)
    assert sorted(line for line, _ in got) == ["HI", "YO"]
    who = dict(got)  # line -> client id
    p.send(b"PTT ON\r")  # news: everyone
    assert a.recv(9) == b"PTT ON\r" and b.recv(9) == b"PTT ON\r"
    p.send(b"OK\r", to=who["HI"])  # a reply: only the client that asked (b sent HI)
    assert b.recv(9) == b"OK\r"
    a.settimeout(0.3)
    try:
        a.recv(9)
        raise AssertionError("a got b's reply")
    except TimeoutError:
        pass
    a.settimeout(2)
    b.close()
    time.sleep(0.2)
    assert not closed  # one client left: the session stays
    p.send(b"X\r")
    assert a.recv(9) == b"X\r"
    a.close()
    deadline = time.time() + 2
    while not closed and time.time() < deadline:
        time.sleep(0.01)
    assert closed == [1]  # the last one gone
    p.close()


def test_data_port_new_client_replaces_old():
    p = host._Port(("127.0.0.1", 0), lambda d, cid: None, False)
    port = p.srv.getsockname()[1]
    a = socket.create_connection(("127.0.0.1", port))
    time.sleep(0.1)
    b = socket.create_connection(("127.0.0.1", port))
    a.settimeout(2)
    assert a.recv(9) == b""  # closed by the host
    time.sleep(0.1)
    assert len(p.clients) == 1
    b.close()
    p.close()


def test_command_reply_goes_to_the_asker_news_to_all():
    from data2g.arq.engine import Engine

    sent = []
    port = SimpleNamespace(send=lambda data, to=None: sent.append((data, to)))
    h = host.Host(Engine("W1AW", seed=1))
    h.out_cmd.append("PTT ON")  # pending news
    host._send_cmd(port, h)
    h.command("ABORT")
    host._send_cmd(port, h, 7)
    assert sent == [(b"PTT ON\r", None), (b"DISCONNECTED\r", None), (b"OK\r", 7)]
    assert not h.out_cmd


def test_txpower_gets_and_sets_the_output_volume():
    from data2g.arq.engine import Engine

    h = host.Host(Engine("W1AW", seed=1))
    h.command("TXPOWER")  # Data2G only
    h.command("DATA2G ON")
    h.command("TXPOWER")
    h.command("TXPOWER -1.2")
    h.command("TXPOWER")
    for bad in ("-60.1", "0.1", "abc", "nan", "1 2"):
        h.command("TXPOWER " + bad)
    h.command("TXPOWER")
    assert h.out_cmd == ["WRONG", "OK", "TXPOWER 0.0", "OK", "TXPOWER -1.2"] + ["WRONG"] * 5 + ["TXPOWER -1.2"]
    assert h.output_volume == -1.2


def test_tune_answers_the_output_volume():
    """VARA's TUNE ? (VarAC asks at start, #484): the drive level, here the
    output volume to the nearest dB. TUNE OFF is OK; TUNE -X, which would
    start a tune tone, stays WRONG."""
    from data2g.arq.engine import Engine

    h = host.Host(Engine("W1AW", seed=1))
    h.command("TUNE ?")
    h.output_volume = -7.4
    h.command("TUNE ?")
    h.output_volume = -7.5
    h.command("tune ?")
    h.command("TUNE off")
    for bad in ("TUNE", "TUNE -10", "TUNE ON", "TUNE ? ?"):
        h.command(bad)
    assert h.out_cmd == ["TUNE 0", "TUNE -7", "TUNE -7", "OK"] + ["WRONG"] * 4


def test_a_vara_client_gets_sn_and_bitrate_unasked():
    """#484: VARA sends SN by itself, ahead of the line a burst brings, and
    BITRATE at each keydown; VarAC builds its reports, its ping and its speed
    display on them. A client that gets REF lines (DATA2G ON, or a HAND
    command) gets neither: the same figure is in its REF."""
    import re

    from data2g.arq import session as S
    from data2g.arq.engine import Engine
    from test_engine import link

    a, b = host.Host(Engine("NOCALL", seed=4)), host.Host(Engine("NOCALL", seed=5))
    for line in ("MYCALL K2XYZ", "LISTEN ON", "BW500"):
        b.command(line)
    a.command("BW500")
    a.command("CQFRAME W1AW 500")

    def pump(until):
        def f():
            a.after_step(bool(a.engine.tx))
            b.after_step(bool(b.engine.tx))
            return until()
        return f

    def sn_before(lines, what):
        i = lines.index(what)
        assert re.fullmatch(r"SN -?[0-9]+\.[0-9]", lines[i - 1]), lines[max(0, i - 2):i + 1]

    assert link(a.engine, b.engine, 12, 30, pump(lambda: "CQFRAME W1AW 500" in b.out_cmd), seed=1)
    sn_before(b.out_cmd, "CQFRAME W1AW 500")
    a.command("CONNECT W1AW K2XYZ")
    assert link(a.engine, b.engine, 12, 60, pump(lambda: a.engine.session.state == S.CONNECTED
                                                 and b.engine.session.state == S.CONNECTED), seed=2)
    sn_before(b.out_cmd, "CONNECTED W1AW K2XYZ 500")
    sn_before(a.out_cmd, "CONNECTED W1AW K2XYZ 500")
    # each keydown in a data mode: its level and bit/s, in VARA's layout
    rates = [x for x in a.out_cmd if x.startswith("BITRATE") and x.endswith("TX")]
    assert rates and all(re.fullmatch(r"BITRATE \([0-9]+\) [ 0-9]{2}[0-9]+ bps TX", x) for x in rates), rates
    level, bps = host.bitrates()[a.out_cmd[a.out_cmd.index(rates[0]) - 1].split()[1]]  # the MODE line before it
    assert rates[0] == f"BITRATE ({level}) {bps:3d} bps TX"
    # ... and the same line, RX, for the CQ as B decoded it, ahead of its SN
    assert b.out_cmd[b.out_cmd.index("CQFRAME W1AW 500") - 2] == rates[0].replace("TX", "RX")
    assert not any(x.startswith("REF") for x in a.out_cmd + b.out_cmd)
    # a client that knows Data2G: REF lines, and no SN or BITRATE
    for h, line in ((a, "DATA2G ON"), (b, "HAND CANCEL")):
        h.command(line)
        h.out_cmd.clear()
    a.data_in(b"x" * 300)
    b.data_in(b"y" * 300)
    assert link(a.engine, b.engine, 12, 120, pump(lambda: len(a.out_data) >= 300 and len(b.out_data) >= 300), seed=3)
    for h in (a, b):
        assert any(x.startswith("REF ") for x in h.out_cmd)
        assert not any(x.startswith(("SN ", "BITRATE")) for x in h.out_cmd), h.out_cmd


def test_bitrates_rank_the_data_modes():
    """BITRATE's table: every data mode once, levels 1..n by bit/s, no ACK-only mode."""
    t = host.bitrates()
    by_level = sorted(t.values())
    assert [lv for lv, _ in by_level] == list(range(1, len(t) + 1))
    assert [bps for _, bps in by_level] == sorted(bps for _, bps in by_level) and by_level[0][1] > 0
    assert not any("ack-" in name for name in t) and "n10-qpsk-r1/3" in t


def test_cwid_sets_the_cw_id_with_data2g_on():
    """CWID OFF|ON|ONLY [wpm] (docs/arq.md §7b): a VARA client's CWID is
    accepted and ignored (the operator's --cw-id stands); DATA2G ON sets it."""
    from data2g.arq.engine import Engine

    e = Engine("W1AW", seed=1)
    h = host.Host(e)
    h.command("CWID ON")
    assert h.out_cmd == ["OK"] and e.cw_id == "off"
    h.command("DATA2G ON")
    for line in ("CWID ONLY 25", "CWID ON 60", "CWID ON x", "CWID MAYBE", "CWID ON"):
        h.command(line)
    assert h.out_cmd[2:] == ["OK", "WRONG", "WRONG", "WRONG", "OK"]
    assert (e.cw_id, e.cw_wpm) == ("add", 25.0)


@pytest.mark.drops_session
def test_session_stage_exception_notifies_disconnected_and_keeps_listening():
    """#583: an unhandled exception in the session stage drops the active dial
    or session with DISCONNECTED, clears DATA2G's connected state, and leaves a
    LISTEN ON / ACCEPT host listening for the next CONNECT."""
    import numpy as np

    from data2g.arq import session as S
    from data2g.arq.engine import Engine
    from test_engine import BLOCK, link

    def boom():
        raise RuntimeError("boom")

    # 1. Drop while dialing (not listening -> CLOSED; listening -> LISTEN)
    for listen_first in (False, True):
        e = Engine("W1AW", seed=1)
        h = host.Host(e)
        if listen_first:
            h.command("LISTEN ON")
        h.command("CONNECT W1AW K2XYZ")
        h.out_cmd.clear()
        # Let the initial CONNECT burst finish transmitting so poll/carrier_hold runs next
        for _ in range(100):
            _, ptt = e.step(np.zeros(BLOCK))
            h.after_step(ptt)
            if not ptt and e.session._deadline is not None:
                break
        h.out_cmd.clear()
        e.session.policy.expected_reply = boom
        _, ptt = e.step(np.zeros(BLOCK))
        h.after_step(ptt)
        assert not ptt and "DISCONNECTED" in h.out_cmd
        assert e.session.state == (S.LISTEN if listen_first else S.CLOSED)

    # 2. Drop while LISTENing (ACCEPT callback throws on first try, succeeds on retry)
    a, b = host.Host(Engine("NOCALL", seed=11)), host.Host(Engine("NOCALL", seed=12))
    attempts = 0

    def dial_once(_addr):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("dial boom")
        return True

    b.dial = dial_once
    for line in ("MYCALL K2XYZ", "ACCEPT :8400", "DATA2G ON"):
        b.command(line)
    b.out_cmd.clear()
    a.command("CONNECT W1AW K2XYZ")

    def pump(until):
        def f():
            a.after_step(bool(a.engine.tx))
            b.after_step(bool(b.engine.tx))
            return until()
        return f

    assert link(a.engine, b.engine, 12, 60,
                pump(lambda: a.engine.session.state == S.CONNECTED and b.engine.session.state == S.CONNECTED), seed=1)
    assert attempts == 2
    # First try raised PENDING on header, then threw -> CANCELPENDING, no DISCONNECTED, stayed in LISTEN for try 2
    assert "CANCELPENDING" in b.out_cmd
    assert not any(x.startswith("DISCONNECTED") for x in b.out_cmd)
    assert any(x.startswith("CONNECTED W1AW K2XYZ") for x in b.out_cmd)

    # 3. Drop while CONNECTED on a LISTEN ON + DATA2G ON host: emits DISCONNECTED ABORT, clears _up, re-arms LISTEN
    b.command("LISTEN ON")
    b.out_cmd.clear()
    # Wait until neither engine is mid-TX so the next step runs carrier_hold on b
    for _ in range(100):
        if not a.engine.tx and not b.engine.tx:
            break
        _, pa = a.engine.step(np.zeros(BLOCK))
        a.after_step(pa)
        _, pb = b.engine.step(np.zeros(BLOCK))
        b.after_step(pb)
    b.data_in(b"x" * 5000)
    b.after_step(False)
    assert "BUFFER 5000" in b.out_cmd
    b.out_cmd.clear()
    b.engine.session.policy.expected_reply = boom
    _, pb = b.engine.step(np.zeros(BLOCK))
    b.after_step(pb)
    assert "DISCONNECTED ABORT" in b.out_cmd
    assert b.engine.session.state == S.LISTEN
    for _ in range(3):  # the unacked count stands, as after ABORT: no BUFFER 0, as if it had gone (#492)
        b.after_step(b.engine.step(np.zeros(BLOCK))[1])
    assert not any(x.startswith("BUFFER") for x in b.out_cmd)
    # DATA2G ON drops writes before CONNECTED: verifies _up was cleared
    b.data_in(b"before reconnect")
    assert b.engine.session.queued_bytes()[1] == 0

    # A fresh caller connects to b without sending LISTEN ON again
    c = host.Host(Engine("NOCALL", seed=13))
    c.command("CONNECT N3ABC K2XYZ")
    b.out_cmd.clear()
    assert link(c.engine, b.engine, 12, 60,
                lambda: (c.after_step(bool(c.engine.tx)), b.after_step(bool(b.engine.tx)),
                         c.engine.session.state == S.CONNECTED and b.engine.session.state == S.CONNECTED)[2], seed=2)
    assert any(x.startswith("CONNECTED N3ABC K2XYZ") for x in b.out_cmd)
