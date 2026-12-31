"""ARDOP2 HF over seeds `--seed`, `--seed` + 1, ... until 5 transfers complete
or 10 fail, reported as speedtrials.py reports ours (trials.py). Real time.

    python scripts/cpu_profile/ardoptrials.py <channel> <snr_db> --tnc <.../bin/ardop2-tnc> [--bytes 20000] [--bw 2400] [--seed 0]

Two headless TNCs, a -> b, on noise.py's noise and channel.py's fading. Each
run is a bubblewrap sandbox with its own PipeWire (null sinks only), network
and processes: no /dev/snd and no way to the user's audio server, so a TNC
that falls back to "the default device" can only find ours. Runs may go side
by side, and nothing outlives one.

Timed as raw.py times VARA: from handing the TNC the whole message until the
far end has it all. A run with a sound card fault, or in which the caller
transmitted nothing, stops the trials: the harness's failure.
<out>/<channel>_<snr>dB_<bw>_<bytes>B/seed<n>/ keeps the logs; levels.json is
what was on the air: each station's peak, and the noise against it.

Deliberate: DRIVELEVEL 100 (full scale), BURSTCALL (Burst from the start, no
legacy ARDOP 1 phase), CWID off, ARQBW <bw>MAX at both ends.
NOISE_PEAK: as noise.py (1.0), the peak the SNR refers to.
"""
import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

import channel
import noise
import trials

W = Path(__file__).resolve().parent
ROOT = W.parent.parent
FS = 48000
CALLS = {"a": "W1AW", "b": "K2XYZ"}
PORTS = {"a": 8515, "b": 8615}
QUANTUM = 1024  # PipeWire's, samples: ARDOP2 captures into 1920 and loses audio all the time at 2048; at the default 256 a busy machine without real-time priority misses cycles, holes in the audio
REC_MS, PLAY_MS, PRIME_MS = 60, 350, 120  # wire()'s buffers, and the silence ahead that is its margin (without it a block went missing after 88 s)
XRUNS = 40  # of any node: a run with more is made again
RX_PAD_DB = float(os.environ.get("RX_PAD_DB", 20))  # a receiver's level control: at -5 dB the noise peaks at 8 x full scale
# noise.py's RMS at 0 dB and peak 1.0, all of its band (3 kHz of it is the SNR's): sqrt(0.5 / 3000 * int |LP|^2 df)
NOISE_RMS = float(np.sqrt(0.5 / 3000 * FS / 2 * np.sum(noise.LP**2)))


def sandbox(tnc: Path, out: Path, env: dict) -> list[str]:
    cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/run", "--tmpfs", "/tmp",
           "--tmpfs", str(Path.home() / ".config"), "--tmpfs", str(Path.home() / ".local/state"),
           "--ro-bind", str(ROOT), str(ROOT), "--ro-bind", str(tnc.parent.parent), str(tnc.parent.parent),
           "--bind", str(out), str(out), "--unshare-pid", "--unshare-net", "--unshare-ipc", "--die-with-parent",
           "--new-session", "--clearenv"]
    for k, v in env.items():
        cmd += ["--setenv", k, v]
    return cmd


# --- inside the sandbox ---------------------------------------------------------------------------------------------

class Tnc:
    """One station's host: commands, their answers, and the data received."""

    def __init__(self, k, tnc, playback, capture, out):
        self.k, self.lines, self.got = k, [], bytearray()
        data = out / f"tnc_{k}"
        data.mkdir()
        self.p = subprocess.Popen([tnc, "--port", str(PORTS[k]), "--audio-backend", "pulseaudio", "--playback", playback,
                                   "--capture", capture, "--decode-threads", "1", "--data-dir", str(data),
                                   "--log", str(data / "tnc.log")], stdout=open(data / "stdout", "w"), stderr=subprocess.STDOUT)
        self.cmd, self.data = (self._dial(PORTS[k] + i) for i in (0, 1))
        self.t0 = time.monotonic()
        threading.Thread(target=self._commands, daemon=True).start()
        threading.Thread(target=self._data, daemon=True).start()

    @staticmethod
    def _dial(port):
        for _ in range(100):
            try:
                return socket.create_connection(("127.0.0.1", port))
            except ConnectionRefusedError:
                time.sleep(0.1)
        raise SystemExit("HARNESS the TNC opened no port")

    def _commands(self):
        buf = b""
        while chunk := self.cmd.recv(65536):
            *done, buf = (buf + chunk).split(b"\r")
            self.lines += [(time.monotonic(), x.decode(errors="replace")) for x in done if x]

    def _data(self):
        buf = b""
        while chunk := self.data.recv(65536):
            buf += chunk
            while len(buf) >= 2 and len(buf) >= (n := 2 + int.from_bytes(buf[:2], "big")):
                if buf[2:5] == b"ARQ":
                    self.got += buf[5:n]
                buf = buf[n:]

    def send(self, line):
        self.cmd.sendall(line.encode() + b"\r")

    def write(self, payload):
        for i in range(0, len(payload), 1024):
            b = payload[i:i + 1024]
            self.data.sendall(len(b).to_bytes(2, "big") + b)

    def heard(self, prefix, since=0.0):
        return any(t >= since and x.startswith(prefix) for t, x in list(self.lines))


class D2g(Tnc):
    """data2g-host behind its VARA ports: the control, our modem in the same harness."""

    def __init__(self, k, host, playback, capture, out):
        self.k, self.lines, self.got = k, [], bytearray()
        data = out / f"tnc_{k}"
        data.mkdir()
        # (the native host puts monitors last in its list, so a remap of each is an ordinary source)
        self.p = subprocess.Popen([host, "--config", str(data / "none.conf"), "--mycall", CALLS[k], "--command-port", str(PORTS[k]), "--kiss-port", str(PORTS[k] + 20),
                                   "--input-device", f"{k}_mic", "--output-device", playback, "--no-rig", "--no-log", "--record-dir", str(data / "rec")],
                                  stdout=open(data / "stdout", "w"), stderr=subprocess.STDOUT)
        self.cmd, self.data = (self._dial(PORTS[k] + i) for i in (0, 1))
        self.t0 = time.monotonic()
        threading.Thread(target=self._commands, daemon=True).start()
        threading.Thread(target=self._data, daemon=True).start()

    def _data(self):
        while chunk := self.data.recv(65536):
            self.got += chunk

    def write(self, payload):
        self.data.sendall(payload)


def wait(cond, limit):
    end = time.monotonic() + limit
    while not cond():
        if time.monotonic() > end:
            return False
        time.sleep(0.05)
    return True


def meter(sink, res, stop, keep=None):
    """Peak and RMS of what is played into a sink, by 0.1 s: res gets (peak, mean square) rows. keep: the audio too, there (float32)."""
    f = open(keep, "wb") if keep else None
    p = subprocess.Popen(["pacat", "--record", f"--device={sink}.monitor", "--format=float32le", f"--rate={FS}", "--channels=1"],
                         stdout=subprocess.PIPE)
    while not stop.is_set() and (b := p.stdout.read(FS // 10 * 4)):
        x = np.frombuffer(b, np.float32)
        if f:
            f.write(b)
        res.append((float(np.abs(x).max()), float(np.mean(x.astype(float)**2))))


def inside(a):
    out = Path(a.out)
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    os.makedirs(os.environ["XDG_RUNTIME_DIR"], mode=0o700, exist_ok=True)
    bus = subprocess.run(["dbus-daemon", "--session", "--fork", "--print-address"], capture_output=True, text=True, check=True)
    os.environ["DBUS_SESSION_BUS_ADDRESS"] = env["DBUS_SESSION_BUS_ADDRESS"] = bus.stdout.strip()
    conf = Path.home() / ".config/pipewire"  # (the sandbox's own, empty)
    for d, body in (("pipewire.conf.d", f"context.properties = {{ default.clock.min-quantum = {QUANTUM} default.clock.quantum = {QUANTUM} }}"),
                    ("pipewire-pulse.conf.d", f"pulse.properties = {{ pulse.min.req = {QUANTUM}/{FS} pulse.min.quantum = {QUANTUM}/{FS} }}")):
        (conf / d).mkdir(parents=True)
        (conf / d / "quantum.conf").write_text(body)
    for name in ("pipewire", "wireplumber", "pipewire-pulse"):
        subprocess.Popen([name], stdout=open(out / f"{name}.log", "w"), stderr=subprocess.STDOUT)
    quiet = dict(capture_output=True, text=True)
    if not wait(lambda: subprocess.run(["pactl", "info"], **quiet).returncode == 0, 15):
        raise SystemExit("HARNESS no audio server in the sandbox")
    # a plays into a_tx, b hears b_rx: the channel between them, the noise into the receivers' sinks
    for s in ("a_tx", "b_tx", "a_rx", "b_rx"):
        subprocess.run(["pactl", "load-module", "module-null-sink", f"sink_name={s}", f"sink_properties=device.description={s}",
                        f"rate={FS}", "channels=1", "format=float32le"], check=True, **quiet)
    for s in ("a_rx", "b_rx"):  # both hear their sink's monitor through the pad
        subprocess.run(["pactl", "set-source-volume", f"{s}.monitor", f"-{RX_PAD_DB:g}dB"], check=True, **quiet)
    sinks = [x.split("\t")[1] for x in subprocess.run(["pactl", "list", "short", "sinks"], **quiet).stdout.splitlines()]
    if sorted(sinks) != ["a_rx", "a_tx", "b_rx", "b_tx"]:
        raise SystemExit(f"HARNESS sinks that are not ours: {sinks}")
    for i, (src, dst) in enumerate((("a_tx", "b_rx"), ("b_tx", "a_rx"))):
        prog = [str(W / "ardoptrials.py"), "--wire", a.channel, str(2 * a.seed + 11 + i), src, dst]
        subprocess.Popen([sys.executable, *prog], env=env, stdout=open(out / f"channel_{src}.log", "w"), stderr=subprocess.STDOUT)
    subprocess.Popen([sys.executable, str(W / "noise.py"), str(a.seed), str(out / "snr.log")],
                     env=dict(env, NOISE_SNR=str(a.snr), NOISE_SINKS="b_rx,a_rx"), stdout=open(out / "noise.log", "w"), stderr=subprocess.STDOUT)
    stop, seen = threading.Event(), {s: [] for s in sinks}
    for s in sinks:
        threading.Thread(target=meter, args=(s, seen[s], stop, out / f"{s}.f32" if a.record else None), daemon=True).start()
    # one stream that never starts (several servers coming up at once) is a run without its noise, or its receiver
    if not wait(lambda: all(len(seen[s]) > 5 for s in sinks) and all(seen[s][-1][0] > 0 for s in ("a_rx", "b_rx")), 20):
        raise SystemExit("HARNESS a stream did not start")
    want = NOISE_RMS * float(os.environ["NOISE_PEAK"]) * 10 ** (-(a.snr + RX_PAD_DB) / 20)
    ours = a.modem == "data2g"
    if ours:
        for k in "ab":
            subprocess.run(["pactl", "load-module", "module-remap-source", f"master={k}_rx.monitor", f"source_name={k}_mic",
                            f"source_properties=device.description={k}_mic"], check=True, **quiet)
    st = {k: (D2g if ours else Tnc)(k, a.tnc, f"{k}_tx", f"Monitor of {k}_rx", out) for k in "ab"}
    for k, t in st.items():
        for c in ((f"MYCALL {CALLS[k]}", "BW500" if a.bw == "500" else "BW2300", *(["LISTEN ON"] if k == "b" else [])) if ours else ("INITIALIZE", "VERSION", "PROTOCOLMODE ARQ", f"MYCALL {CALLS[k]}", f"ARQBW {a.bw}MAX", "DRIVELEVEL 100", "CWID FALSE",
                  "ARQTIMEOUT 600", "BUSYBLOCK FALSE", f"LISTEN {'TRUE' if k == 'b' else 'FALSE'}", "CODEC TRUE", "ARQBW", "DRIVELEVEL")):
            t.send(c)
            time.sleep(0.05)
    time.sleep(3)

    def finish(phase, **r):
        top = subprocess.run(["pw-top", "-b", "-n", "2"], **quiet).stdout  # its ERR column: xruns of each node since it began
        (out / "pw-top.txt").write_text(top)
        errs = [int(f[8]) for f in (x.split() for x in top.splitlines()) if len(f) > 9 and f[1].isdigit() and f[8].isdigit()]
        stop.set()
        lv = {}
        for k in "ab":
            x = np.array(seen[f"{k}_tx"])
            on = x[x[:, 0] > 0.01] if len(x) else x
            if not len(on):
                on = np.zeros((1, 2))
            lv[k] = dict(on_air_s=len(on) / 10, peak=float(on[:, 0].max()),
                         peak_median=float(np.median(on[:, 0])),
                         peaks=sorted({round(float(v), 2) for v in on[:, 0]})[-12:],
                         rms=float(np.sqrt(np.mean(on[:, 1]))))
        for s in ("a_rx", "b_rx"):
            x = np.array(seen[s])[10:30]  # before anyone calls: the noise alone, 0..3300 Hz (4500 stopband)
            lv[s] = dict(noise_rms=float(np.sqrt(np.mean(x[:, 1]))) if len(x) else 0.0,
                         gaps=int(np.sum(np.array(seen[s])[10:, 1] < 0.7 * want**2)), blocks=len(seen[s]), peak=float(np.array(seen[s])[:, 0].max()))
        for k, t in st.items():
            (out / f"host_{k}.txt").write_text("".join(f"{x - t.t0:8.2f} {line}\n" for x, line in list(t.lines)))
        [p.terminate() for p in taps]
        time.sleep(0.5)
        r["slips"] = {k: slips(out / f"{k}_tx.s16", out / f"{o}_rx.s16") for k, o in ("ab", "ba")}
        for f in out.glob("*.s16"):
            f.unlink()
        # a modem's own capture running over: the hop past our last tap
        r["overruns"] = (out / "pipewire-pulse.log").read_text(errors="replace").count("] overrun")
        r = dict(r, phase=phase, levels=lv, xruns=max(errs, default=-1), cpu_s=sum(os.times()[:4]) + cpu())
        (out / "result.json").write_text(json.dumps(r))
        print(json.dumps(r))
        os.killpg(0, signal.SIGKILL)  # the sandbox's pid 1 goes with us: everything in it ends

    def cpu():
        """CPU seconds of everything in the sandbox but this process."""
        n = 0.0
        for d in Path("/proc").glob("[0-9]*"):
            try:
                if int(d.name) != os.getpid():
                    n += sum(map(int, (d / "stat").read_text().rsplit(")", 1)[1].split()[11:13])) / os.sysconf("SC_CLK_TCK")
            except OSError:
                pass
        return n

    for s in ("a_rx", "b_rx"):
        have = np.sqrt(np.mean([m for _, m in seen[s][-20:]]))
        if not 0.95 < have / want < 1.05:
            raise SystemExit(f"HARNESS noise in {s}: rms {have:.4g} for {want:.4g}")
    faults = [x for t in st.values() for _, x in t.lines if x.startswith("FAULT")]
    streams = subprocess.run("pactl list sink-inputs; pactl list source-outputs", shell=True, **quiet).stdout
    (out / "streams.txt").write_text(streams)
    if faults or streams.count("Sink Input #") != 6 or streams.count("Source Output #") != (10 if ours else 8):  # channel and noise, 2 each, the TNCs; meters 4, channel 2, TNCs 2
        raise SystemExit(f"HARNESS {faults or 'streams missing'}")
    taps = [subprocess.Popen(["pacat", "--record", f"--device={s}.monitor", "--format=s16le", "--rate=8000", "--channels=1", "--latency-msec=500", str(out / f"{s}.s16")])
            for s in sinks]
    call = f"CONNECT {CALLS['a']} {CALLS['b']}" if ours else f"BURSTCALL {CALLS['b']} 30"
    t_call = time.monotonic()
    st["a"].send(call)
    up = lambda: st["a"].heard("CONNECTED", t_call) and st["b"].heard("CONNECTED", t_call)  # noqa: E731
    calls = 1
    while not wait(lambda: up() or st["a"].heard("DISCONNECTED", t_call), 600) or not up():  # a call given up is placed again
        if time.monotonic() - t_call > 600:
            finish("connect", t=time.monotonic() - t_call)
        time.sleep(3)
        st["a"].lines = [(t, x) for t, x in st["a"].lines if not x.startswith("DISCONNECTED")]
        st["a"].send(call)
        calls += 1
    t_connect = time.monotonic() - t_call
    payload = np.random.default_rng(a.seed + 1000).bytes(a.bytes)
    buffered = lambda k, since: [int(x.split()[1]) for t, x in list(st[k].lines) if t >= since and x.startswith("BUFFER ")]  # noqa: E731
    if a.warm:  # speedtest.py's: a few bytes each way, acknowledged, before the clock starts
        t0 = time.monotonic()
        for k in "ab":
            st[k].write(bytes(a.warm))
        if not wait(lambda: all(len(t.got) >= a.warm and buffered(k, t0)[-1:] == [0] for k, t in st.items()), 600):
            finish("exchange", t=time.monotonic() - t0)
    st["b"].got.clear()
    t0 = time.monotonic()
    st["a"].write(payload)
    gone = lambda: any(t.heard("DISCONNECTED", t0) for t in st.values())  # noqa: E731
    done = wait(lambda: len(st["b"].got) >= a.bytes or gone(), a.timeout)
    dt = time.monotonic() - t0
    got = bytes(st["b"].got)
    if len(got) >= a.bytes:
        ok = got == payload
        # speedtest.py's clock: until the sender knows it all arrived, its own BUFFER 0 after a count above 0
        acked = wait(lambda: buffered("a", t0)[-1:] == [0], 60) and time.monotonic() - t0
        finish("done" if ok else "corrupt", seconds=dt, seconds_acked=acked, bps=8 * a.bytes / dt, bpm=60 * a.bytes / dt, t_connect=t_connect, calls=calls, t=dt)
    finish("dropped" if done else "bulk", t=dt, delivered=len(got), exact=payload.startswith(got), t_connect=t_connect, calls=calls)


def wire(spec, seed, src, dst):
    """The sender's sink into the receiver's, through channel.py's fading, with more buffer than its own main() gives pacat."""
    rec = subprocess.Popen(["pacat", "--record", f"--device={src}.monitor", "--format=float32le", f"--rate={FS}", "--channels=1",
                            f"--latency-msec={REC_MS}"], stdout=subprocess.PIPE)
    play = subprocess.Popen(["pacat", "--playback", f"--device={dst}", "--format=float32le", f"--rate={FS}", "--channels=1",
                             f"--latency-msec={PLAY_MS}"], stdin=subprocess.PIPE)
    fade = None
    if spec != "awgn":
        dop, dly = map(float, spec.split(":")) if ":" in spec else (channel.FADING_PRESETS[spec].doppler_hz, channel.FADING_PRESETS[spec].delay_ms)
        fade = channel.Fader(dop, dly, int(seed))
    play.stdin.write(bytes(FS * PRIME_MS // 1000 * 4))
    while b := rec.stdout.read(channel.BLK * 4):
        play.stdin.write(fade(np.frombuffer(b, np.float32).astype(float)).astype(np.float32).tobytes() if fade else b)
        play.stdin.flush()


def slips(sent, heard):
    """What a station sent and what reached the other's microphone (8 kHz int16 files): the delay between them by 0.5 s of
    transmission. -> (half seconds judged, [(s, ms)] where it moved over 5 ms and stayed: an audio block dropped or repeated
    (a fading path's echoes are 2 ms apart), delay in ms, seconds of [holes]: silences of 5 to 300 ms inside a transmission)."""
    x, y = (np.fromfile(f, np.int16).astype(np.float32) for f in (sent, heard))
    n, d = 4000, []
    for i in range(0, len(x) - n, n):
        seg = x[i:i + n]
        if np.mean(np.abs(seg) > 100) < 0.5:
            continue
        lo = max(0, i - 8000)
        c = np.abs(noise.signal.fftconvolve(y[lo:i + n + 16000], seg[::-1], "valid"))
        if len(c) >= 10 and c.max() >= 6 * np.median(c):  # else a half second faded or drowned
            d.append((i / 8000, (int(np.argmax(c)) + lo - i) / 8))
    # not a lone wild peak, the ends included: ARDOP2's call repeats its tones, and matches itself 381 ms off
    d = [v for j, v in enumerate(d) if min((abs(v[1] - u[1]) for u in d[max(0, j - 1):j] + d[j + 1:j + 2]), default=99) <= 5]
    moved = [(t, round(b - a, 1)) for (_, a), (t, b) in zip(d, d[1:]) if abs(b - a) > 5]
    still = np.diff(np.flatnonzero(np.abs(x) > 60))
    at = np.flatnonzero(np.abs(x) > 60)[:-1][(still > 40) & (still < 2400)]
    return len(d), moved, float(np.median([b for _, b in d])) if d else None, [round(float(t) / 8000, 2) for t in at]


# --- outside --------------------------------------------------------------------------------------------------------

def main():
    if sys.argv[1:2] == ["--wire"]:
        return wire(*sys.argv[2:6])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("channel", help="awgn | mpg | mpp | mpd | mps | doppler_hz:delay_ms")
    ap.add_argument("snr", type=float, help="dB, PEP over noise in 3000 Hz")
    ap.add_argument("--tnc", required=True)
    ap.add_argument("--bytes", type=int, default=20000)
    ap.add_argument("--bw", choices=["500", "1000", "2000", "2400"], default="2400")
    ap.add_argument("--seed", type=int, default=0, help="first seed")
    ap.add_argument("--wins", type=int, default=trials.WINS, help="stop after this many completed (an interim point)")
    ap.add_argument("--timeout", type=float, default=1800.0, help="one transfer's limit, s")
    ap.add_argument("--out", default="runs/ardoptrials")
    ap.add_argument("--modem", choices=["ardop2", "data2g"], default="ardop2", help="data2g: --tnc is a data2g-host (the control)")
    ap.add_argument("--warm", type=int, default=0, help="bytes each way before the clock starts, as speedtest.py's 32")
    ap.add_argument("--record", action="store_true", help="keep every sink's audio, <seed>/<sink>.f32 (48 kHz)")
    ap.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.inside:
        return inside(a)
    tnc = Path(a.tnc).resolve()
    base = Path(a.out).resolve() / f"{a.channel}_{a.snr:g}dB_{a.bw}_{a.bytes}B"

    def trial(seed):
        out = base / f"seed{seed}"
        if (out / "result.json").exists():  # a finished run is not repeated: a stopped or short sweep goes on
            return json.loads((out / "result.json").read_text())
        env = dict(PATH="/usr/bin", HOME=str(Path.home()), XDG_RUNTIME_DIR="/tmp/xdg", LANG="C.UTF-8", LD_LIBRARY_PATH=str(tnc.parent.parent / "lib"),
                   NOISE_PEAK=os.environ.get("NOISE_PEAK", "1.0"), RX_PAD_DB=str(RX_PAD_DB), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        for turn in range(5):  # a start whose audio is not right is made again
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True)
            p = subprocess.run([*sandbox(tnc, out, env), sys.executable, str(W / "ardoptrials.py"), a.channel, str(a.snr), "--tnc", str(tnc), "--bytes",
                                str(a.bytes), "--bw", a.bw, "--seed", str(seed), "--timeout", str(a.timeout), "--out", str(out), "--inside", "--modem", a.modem, "--warm", str(a.warm),
                                *(["--record"] if a.record else [])],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=a.timeout + 900)
            if (out / "result.json").exists():
                r = json.loads((out / "result.json").read_text())
                bad = {k: v[1] for k, v in r["slips"].items() if v[1]}  # (a hole may be the waveform's own: logged, not judged)
                if not bad and r["xruns"] <= XRUNS and not r["overruns"]:
                    break
                print(f"seed {seed}: again, the audio slipped: {bad}, xruns {r['xruns']}, overruns {r['overruns']}, {r['phase']} {r.get('bpm', 0):.0f} B/min", file=sys.stderr, flush=True)
                if turn < 4:  # kept: our audio path's fault, whatever the modem made of it
                    shutil.move(out, base / f"slipped_seed{seed}_{turn}")
            else:
                print(f"seed {seed}: again: {p.stderr.strip()[-200:]}", file=sys.stderr, flush=True)
        try:
            r = json.loads((out / "result.json").read_text())
        except FileNotFoundError:
            print(f"seed {seed}: the harness failed, not ARDOP:\n{(p.stdout + p.stderr)[-1500:]}", file=sys.stderr)
            sys.exit(2)
        if r["levels"]["a"]["peak"] < 0.05:
            print(f"seed {seed}: nothing was transmitted", file=sys.stderr)
            sys.exit(2)
        return r

    trials.run(trial, a.seed, f"{a.modem} {a.channel} {a.snr:g} dB, {a.bytes} B, {a.bw}MAX", wins=a.wins)


if __name__ == "__main__":
    main()
