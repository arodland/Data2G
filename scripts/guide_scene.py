"""The user's guide screenshot scene (docs/releasing.md): W1AW receiving a
file from K2XYZ over a simulated channel, kept going until interrupted.

K2XYZ is a data2g-host; W1AW is whichever front end is given (data2g-gui or
data2g-web), with its own settings file. Audio runs on named pipes through
scripts/channel_relay.py. Both act as VARA clients would: W1AW listens,
K2XYZ connects and sends docs/user-guide.md over and over.

    python -m scripts.guide_scene DIR -- native/build/data2g-gui --config DIR/w1aw.conf

The front-end command gets --mycall W1AW --audio-io pipe:... --no-rig added.
Take the screenshots once the log shows data arriving; Ctrl+C stops it all.
"""

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
K_PORT, K_KISS = 8310, 8110  # K2XYZ's; W1AW keeps the defaults the pictures show
W_PORT = 8300


def vara(port, proc, seconds=60):
    deadline = time.monotonic() + seconds
    while True:
        try:
            cmd = socket.create_connection(("127.0.0.1", port), timeout=1)
            return cmd, socket.create_connection(("127.0.0.1", port + 1), timeout=1)
        except OSError:
            if proc.poll() is not None or time.monotonic() > deadline:
                sys.exit(f"nothing listening on {port}")
            time.sleep(0.5)


def wait_for(sock, word, seconds):
    sock.settimeout(1)
    buf, deadline = b"", time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            buf += sock.recv(4096)
        except socket.timeout:
            continue
        if word in buf:
            return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path, help="for the pipes, K2XYZ's settings and the logs")
    ap.add_argument("--snr", default="15")
    ap.add_argument("--fading", default="mpg")
    ap.add_argument("front", nargs=argparse.REMAINDER, help="-- then W1AW's front-end command")
    args = ap.parse_args()
    front = args.front[1:] if args.front[:1] == ["--"] else args.front
    d = args.dir
    d.mkdir(parents=True, exist_ok=True)
    for p in ("a_in", "a_out", "b_in", "b_out"):
        if not (d / p).exists():
            os.mkfifo(d / p)
    procs = [
        subprocess.Popen([sys.executable, "-m", "scripts.channel_relay", *(str(d / p) for p in
                          ("a_out", "b_in", "b_out", "a_in")), "--snr", args.snr, "--fading", args.fading],
                         cwd=ROOT),
        subprocess.Popen([str(ROOT / "native/build/data2g-host"), "--config", str(d / "k2xyz.conf"),
                          "--mycall", "K2XYZ", "--command-port", str(K_PORT), "--kiss-port", str(K_KISS),
                          "--audio-io", f"pipe:{d / 'b_in'},{d / 'b_out'}", "--no-rig"],
                         stdout=subprocess.DEVNULL, stderr=open(d / "k2xyz.log", "w")),
        # relative pipe names, so the status bar reads "audio pipe:a_in,a_out"
        subprocess.Popen([*front, "--mycall", "W1AW", "--audio-io", "pipe:a_in,a_out", "--no-rig"],
                         cwd=d, stdout=subprocess.DEVNULL, stderr=open(d / "w1aw.log", "w")),
    ]
    try:
        w, _ = vara(W_PORT, procs[2])
        w.sendall(b"MYCALL W1AW\rLISTEN ON\r")
        k, kd = vara(K_PORT, procs[1])
        k.sendall(b"MYCALL K2XYZ\rLISTEN ON\r")
        text = (ROOT / "docs/user-guide.md").read_bytes()
        while True:
            k.sendall(b"CONNECT K2XYZ W1AW\r")
            if not wait_for(k, b"CONNECTED K2XYZ", 120):
                print("no connect; retrying", flush=True)
                continue
            print("connected; sending", flush=True)
            while True:
                kd.sendall(text)
                if not wait_for(k, b"BUFFER 0", 1800):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        for p in reversed(procs):
            p.send_signal(signal.SIGINT)
        for p in procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
