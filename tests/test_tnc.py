"""The TNC's links: KISS byte framing and rigctld PTT."""

from data2g import tnc


def test_kiss_roundtrip_with_escapes_across_reads():
    frames = [bytes([0xC0, 0xDB, 0xDC, 0xDD, 1, 2]), b"hello", bytes([0xDB, 0xDC])]
    wire = b"".join(tnc.kiss_encode(f) for f in frames)
    dec, got = tnc.KissDecoder(), []
    for i in range(0, len(wire), 3):  # frames split across reads
        got += dec.feed(wire[i : i + 3])
    assert got == [(0, f) for f in frames]


def test_kiss_decoder_discards_a_frame_that_never_ends():
    dec = tnc.KissDecoder()
    assert dec.feed(b"\x00" + b"a" * (1 << 17)) == []  # no FEND: junk, not buffered forever
    assert dec.feed(b"zz\xc0\x00hi\xc0") == [(0, b"hi")]  # the next frame is read normally


def _fake_rigctld():
    """A rigctld stand-in on a free port: answers RPRT 0, records commands."""
    import socket
    import threading

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    got = []

    def serve():
        while True:
            try:
                c, _ = srv.accept()
            except OSError:
                return
            with c:
                while data := c.recv(64):
                    got.append(data)
                    c.sendall(b"RPRT 0\n")

    threading.Thread(target=serve, daemon=True).start()
    return srv, got


def test_exit_unkeys_only_a_radio_we_keyed(caplog):
    import socket
    import time

    # never connected: no attempt, no wait, no warning
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed = s.getsockname()[1]
    rig, t = tnc.Rigctld("127.0.0.1", closed), time.monotonic()
    rig.release()
    assert time.monotonic() - t < 0.5 and not caplog.records

    # connected, never keyed: no PTT off
    srv, got = _fake_rigctld()
    rig = tnc.Rigctld("127.0.0.1", srv.getsockname()[1])
    rig.ptt(False)  # an unkey while running (connects, never keys)
    got.clear()
    rig.release()
    assert got == [] and not rig.keyed

    # keyed once: PTT off at exit
    rig = tnc.Rigctld("127.0.0.1", srv.getsockname()[1])
    rig.ptt(True)
    rig.release()
    time.sleep(0.2)
    assert got[-1] == b"T 0\n"
    srv.close()


def test_vara_send_commands_are_data():
    """VARA's KISS sends frames with command 1 or 2 (issue #283); standard
    TXDELAY and P carry one byte and stay commands."""
    assert tnc.is_data(0x00, b"") and tnc.is_data(0x30, b"x")
    assert tnc.is_data(0x01, b"ab") and tnc.is_data(0x12, b"ab")
    assert not tnc.is_data(0x01, b"\x32") and not tnc.is_data(0x02, b"\x3f")
    assert not tnc.is_data(0x03, b"ab") and not tnc.is_data(0x06, b"MODE x")


def test_kiss_server_preserves_command_nibble():
    """KissServer forwards the data frame's command nibble to on_packet and
    encodes broadcast() with the command nibble it is given (#283)."""
    import socket
    import threading
    import time

    packets, cmds = [], []
    srv = tnc.KissServer(("127.0.0.1", 0), lambda port, f, ack, cmd: packets.append((port, f, ack is not None, cmd)),
                         lambda cmd, p, port: cmds.append((cmd, p, port)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with socket.create_connection(srv.server_address, timeout=2) as c:
            c.settimeout(2)
            c.sendall(tnc.kiss_encode(b"std", 0, 0)
                      + tnc.kiss_encode(b"vara7", 0, 1)
                      + tnc.kiss_encode(b"beacon", 2, 2)
                      + tnc.kiss_encode(b"\x12\x34acked", 1, tnc.ACKMODE)
                      + tnc.kiss_encode(b"\x3f", 0, 2))  # 1-byte P command, not data
            deadline = time.monotonic() + 2
            while (len(packets) < 4 or len(cmds) < 1) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert packets == [(0, b"std", False, 0), (0, b"vara7", False, 1),
                               (2, b"beacon", False, 2), (1, b"acked", True, 0)]
            assert cmds == [(2, b"\x3f", 0)]
            srv.broadcast(b"rx0", 0, 0)
            srv.broadcast(b"rx1", 0, 1)
            srv.broadcast(b"rx2", 2, 2)
            dec, got = tnc.KissDecoder(), []
            while len(got) < 3:
                got += dec.feed(c.recv(4096))
            assert got == [(0x00, b"rx0"), (0x01, b"rx1"), (0x22, b"rx2")]
    finally:
        srv.shutdown()
        srv.close_clients()
        srv.server_close()


def test_kiss_rxmode_frames_go_only_to_clients_that_asked():
    """SETHARDWARE "RXMODE ON" (issue #454, docs/broadcast.md §5): that client
    gets a SETHARDWARE frame, subcommand 0x12, "RXMODE mode", ahead of the
    burst's frames, after its REF frame if it asked for those too. A client
    that never asked gets byte for byte what it did before; RXMODE OFF and
    the connection dropping both stop them."""
    import socket
    import threading
    import time

    for p, want in ((b"RXMODE ON\r", True), (b"rxmode off\0", False), (b"MODE qpsk-r1/2", None), (b"REFS ON", None),
                    (b"RXMODE ON X", None), (b"RXMODE", None), (b"RXMODE\x1fON", None)):
        assert tnc.rxmode_command(p) is want, p
    assert tnc.refs_command(b"RXMODE ON") is None
    srv = tnc.KissServer(("127.0.0.1", 0), lambda *a: None)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def readn(s, fend):
        """fend FEND-delimited bytes of frames, as they arrived (as test_hand's)."""
        buf, end = b"", time.monotonic() + 5
        while buf.count(0xC0) < fend or not buf.endswith(b"\xc0"):
            assert time.monotonic() < end, buf
            buf += s.recv(4096)
        return buf

    def wait_until(f):
        end = time.monotonic() + 5
        while not f():
            assert time.monotonic() < end
            time.sleep(0.01)

    try:
        a, b = (socket.create_connection(srv.server_address, timeout=5) for _ in range(2))
        a.sendall(b"\xc0\x06RXMODE ON\xc0")  # the documented command, byte for byte
        wait_until(lambda: len(srv.rxmodes) == 1 and len(srv.clients) == 2)
        srv.send_rxmode("qpsk-r1/5")
        srv.broadcast(b"one", 1)
        srv.broadcast(b"two", 2)
        assert readn(a, 6) == b"\xc0\x06\x12RXMODE qpsk-r1/5\xc0" + b"\xc0\x10one\xc0" + b"\xc0\x20two\xc0"
        assert readn(b, 4) == b"\xc0\x10one\xc0" + b"\xc0\x20two\xc0"  # nothing new for the client that never asked
        a.sendall(b"\xc0\x06REFS ON\xc0")  # both: REF, then RXMODE, then the frames
        wait_until(lambda: len(srv.refs) == 1)
        srv.send_ref("REF 2 4.10 -1.5 11.2")
        srv.send_rxmode("n10-qpsk-r1/5")
        srv.broadcast(b"three")
        assert readn(a, 6) == b"\xc0\x06\x11REF 2 4.10 -1.5 11.2\xc0" + b"\xc0\x06\x12RXMODE n10-qpsk-r1/5\xc0" + b"\xc0\x00three\xc0"
        assert readn(b, 2) == b"\xc0\x00three\xc0"
        a.sendall(b"\xc0\x06RXMODE OFF\xc0")  # off again, on the same connection; REFS stays
        b.sendall(b"\xc0\x06RXMODE ON\xc0")
        wait_until(lambda: srv.rxmodes == {next(c for c in srv.clients if c.getpeername() == b.getsockname())})
        srv.send_ref("REF 3 5.00 2.0 10.0")
        srv.send_rxmode("qpsk-r1/2")
        srv.broadcast(b"four")
        assert readn(a, 4) == b"\xc0\x06\x11REF 3 5.00 2.0 10.0\xc0" + b"\xc0\x00four\xc0"
        assert readn(b, 4) == b"\xc0\x06\x12RXMODE qpsk-r1/2\xc0" + b"\xc0\x00four\xc0"
        b.close()  # leaving drops the socket from rxmodes
        wait_until(lambda: len(srv.clients) == 1 and not srv.rxmodes)
        srv.send_rxmode("qpsk-r1/2")
        srv.broadcast(b"five")
        assert readn(a, 2) == b"\xc0\x00five\xc0"
    finally:
        srv.shutdown()
        srv.close_clients()
        srv.server_close()


def test_kiss_rxfrom_frames_go_only_to_clients_that_asked():
    """SETHARDWARE "RXFROM ON" (docs/broadcast.md §5): that client gets subcommand 0x13, "RXFROM call"
    ("RXFROM" alone if the control was lost), on the group's port, ahead of the burst's frames. A client that
    never asked gets what it did before; the connection dropping stops them."""
    import socket
    import threading
    import time

    for p, want in ((b"RXFROM ON\r", True), (b"rxfrom off\0", False), (b"RXMODE ON", None), (b"RXFROM", None),
                    (b"RXFROM ON X", None)):
        assert tnc.rxfrom_command(p) is want, p
    assert tnc.rxmode_command(b"RXFROM ON") is None
    srv = tnc.KissServer(("127.0.0.1", 0), lambda *a: None)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def readn(s, fend):
        buf, end = b"", time.monotonic() + 5
        while buf.count(0xC0) < fend or not buf.endswith(b"\xc0"):
            assert time.monotonic() < end, buf
            buf += s.recv(4096)
        return buf

    def wait_until(f):
        end = time.monotonic() + 5
        while not f():
            assert time.monotonic() < end
            time.sleep(0.01)

    try:
        a, b = (socket.create_connection(srv.server_address, timeout=5) for _ in range(2))
        a.sendall(b"\xc0\x06RXFROM ON\xc0")  # the documented command, byte for byte
        wait_until(lambda: len(srv.rxfroms) == 1 and len(srv.clients) == 2)
        srv.send_from("W1AW/MM", 1)
        srv.broadcast(b"one", 1)
        srv.send_from("", 1)
        srv.broadcast(b"two", 1)
        assert readn(a, 8) == (b"\xc0\x16\x13RXFROM W1AW/MM\xc0" + b"\xc0\x10one\xc0"
                               + b"\xc0\x16\x13RXFROM\xc0" + b"\xc0\x10two\xc0")
        assert readn(b, 4) == b"\xc0\x10one\xc0" + b"\xc0\x10two\xc0"  # nothing new for the client that never asked
        a.close()
        wait_until(lambda: not srv.rxfroms)
    finally:
        srv.shutdown()
        srv.close_clients()
        srv.server_close()
