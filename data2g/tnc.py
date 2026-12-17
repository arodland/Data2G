"""The TNC's links to other programs: the KISS byte codec and its TCP
server (after xssfox/freedvtnc2), and PTT through rigctld ("T 1" / "T 0").
data2g-host (data2g.host) serves them; what the KISS frames carry over the
air is data2g.kisslink's.

Native: native/core/tnc/tnc.hpp (the KISS codec); the server and PTT are
the app's (native/app/tcp_servers.hpp, core/rig/).
"""

import logging
import socket
import socketserver
import threading

log = logging.getLogger("data2g.tnc")

# --- KISS -------------------------------------------------------------------

FEND, FESC, TFEND, TFESC = 0xC0, 0xDB, 0xDC, 0xDD
DATA, ACKMODE = 0x00, 0x0C  # KISS commands (low nibble; the port is the high one)
SETHARDWARE = 0x06
# Data2G's extensions ride SETHARDWARE with a subcommand byte first (docs/broadcast.md §5;
# 0x20-0x7E is the text range, MODE, REFS and RXMODE): REF, host to app, a heard burst's
# reference; RXMODE, host to app, the mode of the burst whose frames follow.
SUB_REF = 0x11
SUB_RXMODE = 0x12
SUB_RXFROM = 0x13  # host to app: "RXFROM [call]", the sender of the burst whose frames follow, on its group's port (§5)


def is_data(cmd: int, payload: bytes) -> bool:
    """A frame to send: command 0, or VARA's 1 (AX.25 with 7-character
    calls, VarAC's broadcasts) and 2 (unformatted: beacons, pings). Standard
    KISS's 1 (TXDELAY) and 2 (P) carry exactly one byte, so a longer payload
    is VARA's (issue #283)."""
    return cmd & 0x0F == DATA or (cmd & 0x0F in (1, 2) and len(payload) > 1)


def _on_off(payload: bytes, word: str) -> bool | None:
    """SETHARDWARE "`word` ON" / "`word` OFF" -> True / False; None for
    anything else. The payload splits on NUL/HT/LF/CR/space only, so the
    0x1c-0x1f file separators poison a token instead of separating it;
    tokens are upper-cased; exactly two count."""
    words = [w.upper() for w in payload.translate(bytes.maketrans(b"\0\t\n\r ", b"     ")).decode("ascii", "replace").split(" ") if w]
    return {(word, "ON"): True, (word, "OFF"): False}.get(tuple(words))


def refs_command(payload: bytes) -> bool | None:
    """SETHARDWARE "REFS ON" / "REFS OFF" (per connection: this client gets
    REF frames) -> True / False; None for anything else (_on_off)."""
    return _on_off(payload, "REFS")


def rxmode_command(payload: bytes) -> bool | None:
    """SETHARDWARE "RXMODE ON" / "RXMODE OFF" (per connection: this client
    gets RXMODE frames, docs/broadcast.md §5) -> True / False; None for
    anything else (_on_off)."""
    return _on_off(payload, "RXMODE")


def rxfrom_command(payload: bytes) -> bool | None:
    """SETHARDWARE "RXFROM ON" / "RXFROM OFF" (per connection: this client
    gets RXFROM frames, docs/broadcast.md §5) -> True / False; None for
    anything else (_on_off)."""
    return _on_off(payload, "RXFROM")


def kiss_encode(data: bytes, port: int = 0, cmd: int = DATA) -> bytes:
    """A KISS frame: a data frame (command 0) for `data` on `port` by default."""
    body = bytes([port << 4 | cmd]) + data
    body = body.replace(bytes([FESC]), bytes([FESC, TFESC])).replace(bytes([FEND]), bytes([FESC, TFEND]))
    return bytes([FEND]) + body + bytes([FEND])


KISS_MAX_FRAME = 1 << 16  # a longer frame is junk (a client that never sends FEND)


class KissDecoder:
    """Bytes in, whole frames (command byte, data) out, across reads."""

    def __init__(self):
        self.buf, self.esc, self.skip = bytearray(), False, False

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        out = []
        for b in data:
            if b == FEND:
                if self.buf and not self.skip:
                    out.append((self.buf[0], bytes(self.buf[1:])))
                self.buf, self.esc, self.skip = bytearray(), False, False
            elif self.skip:
                pass
            elif len(self.buf) >= KISS_MAX_FRAME:  # no FEND in sight: discard to the next one
                self.buf, self.skip = bytearray(), True
            elif self.esc:
                self.buf.append({TFEND: FEND, TFESC: FESC}.get(b, b))
                self.esc = False
            elif b == FESC:
                self.esc = True
            else:
                self.buf.append(b)
        return out


# --- PTT --------------------------------------------------------------------

class Rigctld:
    """PTT through a rigctld TCP connection; port 0 disables it."""

    def __init__(self, host: str, port: int):
        self.addr, self.sock = (host, port), None
        self.keyed = False  # a PTT on reached a connected rigctld

    def ptt(self, on: bool) -> bool:
        """True if rigctld took it (or there is no rigctld); False: try again later."""
        if not self.addr[1]:
            return True
        for _ in range(2):  # one reconnect
            try:
                if self.sock is None:
                    self.sock = socket.create_connection(self.addr, timeout=2)
                self.sock.sendall(b"T 1\n" if on else b"T 0\n")
                self.keyed |= on
                reply = self.sock.recv(64)
                if not reply:  # rigctld closed on us
                    raise ConnectionError("connection closed")
                if not reply.startswith(b"RPRT 0"):
                    log.warning("rigctld answered %r to PTT %s", reply, "on" if on else "off")
                return True
            except OSError as e:
                log.warning("rigctld %s:%d: %s", *self.addr, e)
                self.close()
        log.error("PTT %s failed", "on" if on else "off")
        return False

    def release(self):
        """At exit: PTT off only if we keyed the radio. Never connected, or
        never keyed: not ours to touch, so no attempt, no wait, no warning."""
        if self.keyed:
            self.ptt(False)
        self.close()

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None


# --- KISS server ------------------------------------------------------------

class KissServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, on_packet, on_command=None):
        """`on_packet(port, frame, ack, cmd)`: a data frame (`cmd` its low
        nibble: 0, or VARA's 1 / 2), or an ACKMODE one (`ack` an id for
        send_ack, its low 16 bits the tag big-endian, as native's:
        engine.ack_tag, `cmd` 0; else `ack` is None). `on_command(cmd,
        payload, port)`: KISS commands other than those."""
        self.clients, self.lock, self.on_packet, self.on_command = set(), threading.Lock(), on_packet, on_command
        self.refs = set()  # clients that sent REFS ON
        self.rxmodes = set()  # clients that sent RXMODE ON
        self.rxfroms = set()  # clients that sent RXFROM ON
        self.acks, self._n_acks = {}, 0  # ACKMODE id -> (client, tag)
        super().__init__(addr, _KissHandler)

    def broadcast(self, data: bytes, port: int = 0, cmd: int = DATA):
        """A frame heard on `port` with command nibble `cmd`, to every client."""
        frame = kiss_encode(data, port, cmd)
        with self.lock:
            for c in list(self.clients):
                try:
                    c.sendall(frame)
                except OSError:
                    self.clients.discard(c)

    def send_ref(self, line: str):
        """A heard burst's REF line (docs/arq.md §9), to the clients that asked,
        ahead of that burst's frames (call it before their broadcast())."""
        self._send_sub(self.refs, SUB_REF, line)

    def send_rxmode(self, mode: str):
        """The submode a burst was received in, as "RXMODE mode" to the
        clients that asked (docs/broadcast.md §5): the frames broadcast()
        next, until the next call, are that burst's."""
        self._send_sub(self.rxmodes, SUB_RXMODE, f"RXMODE {mode}")

    def send_from(self, call: str, port: int):
        """The sender of a heard burst on its group's `port`, as "RXFROM call"
        ("RXFROM" alone if its control was lost) to the clients that asked
        (RXFROM ON, docs/broadcast.md §5), ahead of that burst's frames."""
        self._send_sub(self.rxfroms, SUB_RXFROM, f"RXFROM {call}".rstrip(), port)

    def _send_sub(self, asked: set, sub: int, text: str, port: int = 0):
        """A SETHARDWARE subcommand frame (port 0 unless said) to the clients in `asked`."""
        frame = kiss_encode(bytes([sub]) + text.encode("ascii"), port, SETHARDWARE)
        with self.lock:
            for c in list(asked & self.clients):
                try:
                    c.sendall(frame)
                except OSError:
                    self.clients.discard(c)

    def send_ack(self, ack: int, port: int):
        """An ACKMODE frame went out: its tag back to the client that sent it."""
        with self.lock:
            client, tag = self.acks.pop(ack, (None, None))
            if client in self.clients:
                try:
                    client.sendall(kiss_encode(tag, port, ACKMODE))
                except OSError:
                    self.clients.discard(client)

    def close_clients(self):
        with self.lock:
            for c in self.clients:
                try:
                    c.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


class _KissHandler(socketserver.BaseRequestHandler):
    def handle(self):
        srv, peer = self.server, "%s:%d" % self.client_address[:2]
        with srv.lock:
            srv.clients.add(self.request)
        log.info("KISS client %s connected", peer)
        dec = KissDecoder()
        try:
            while data := self.request.recv(4096):
                for cmd, payload in dec.feed(data):
                    if is_data(cmd, payload):
                        srv.on_packet(cmd >> 4, payload, None, cmd & 0x0F)
                    elif cmd & 0x0F == ACKMODE and len(payload) >= 2:  # [tag, 2][frame]: ack it once sent
                        with srv.lock:
                            srv._n_acks += 1
                            ack = srv._n_acks << 16 | int.from_bytes(payload[:2], "big")
                            srv.acks[ack] = (self.request, payload[:2])
                        srv.on_packet(cmd >> 4, payload[2:], ack, DATA)
                    elif cmd & 0x0F == SETHARDWARE and (on := refs_command(payload)) is not None:
                        with srv.lock:
                            (srv.refs.add if on else srv.refs.discard)(self.request)
                        log.info("KISS client %s: REFS %s", peer, "ON" if on else "OFF")
                    elif cmd & 0x0F == SETHARDWARE and (on := rxmode_command(payload)) is not None:
                        with srv.lock:
                            (srv.rxmodes.add if on else srv.rxmodes.discard)(self.request)
                        log.info("KISS client %s: RXMODE %s", peer, "ON" if on else "OFF")
                    elif cmd & 0x0F == SETHARDWARE and (on := rxfrom_command(payload)) is not None:
                        with srv.lock:
                            (srv.rxfroms.add if on else srv.rxfroms.discard)(self.request)
                        log.info("KISS client %s: RXFROM %s", peer, "ON" if on else "OFF")
                    elif srv.on_command is not None:
                        srv.on_command(cmd & 0x0F, payload, cmd >> 4)
        except OSError:
            pass
        finally:
            with srv.lock:
                srv.clients.discard(self.request)
                srv.refs.discard(self.request)
                srv.rxmodes.discard(self.request)
                srv.rxfroms.discard(self.request)
                srv.acks = {k: v for k, v in srv.acks.items() if v[0] is not self.request}
            log.info("KISS client %s disconnected", peer)

