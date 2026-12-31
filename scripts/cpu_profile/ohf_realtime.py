"""open-hf-2800's own daemon, two of them in real time over noise.py's noise and channel.py's fading: a check of
ohf_trials.py, which runs its link engines in simulated time. Same points, sizes, seed rule and 3600 s limit.

    python scripts/cpu_profile/ohf_realtime.py <channel> <snr_db> --daemon <.../release/ohf-modemd> [--bytes 20000] [--seed 0]

ardoptrials.py's sandbox (own PipeWire with null sinks only, own network, own HOME: no way to the user's audio, settings or
the internet) and its checks. The daemon is unpatched, on its defaults but for: its CW station ID off (as ohf_trials.py
and ours), a dial frequency given. A sends the file the way its GUI does, when A reports CONNECTED.

Two clocks, both from that hand-over: `seconds` until B's file is complete with its SHA-256 right (what ohf_trials.py
times), `seconds_tx` until A has it all acked (what speedtest.py times). <out>/<channel>_<snr>dB_<bytes>B/seed<n>/ keeps
result.json, each station's events, the daemons' logs, and air.npz: every sink's peak and mean square by 0.1 s.
NOISE_PEAK: the peak the SNR refers to: what the daemon sends, -1.5 dBFS at its default TX gain of 0.5."""
import argparse
import base64
import hashlib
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

import ardoptrials as A
import channel
import trials

W = Path(__file__).resolve().parent
FS = A.FS
PEAK = 10 ** (-1.5 / 20) * 0.5
LIMIT_S = 3600.0
FILE_STREAM = 2
PAD = 10 ** (-A.RX_PAD_DB / 20)  # the receivers' level, on signal and noise alike: at -5 dB the noise would peak at 3 x full scale (a source's volume does not stay set)
SLIP_COST = float(os.environ.get("RT_SLIP_COST", 0.02))  # of a run's time: more, and it is run again
QUANTUM = int(os.environ.get("RT_QUANTUM", 1024))  # the sandbox's audio graph, samples: the daemon buffers 80 ms of capture
REC_MS, PLAY_MS, PRIME_MS = (int(x) for x in os.environ.get("RT_WIRE_MS", "60,350,120").split(","))  # PRIME_MS: silence ahead, the margin


def cbor_text(s):
    b = s.encode()
    return (bytes([0x60 + len(b)]) if len(b) < 24 else bytes([0x78, len(b)])) + b


def packed(name, raw):
    """Its file stream: length of the CBOR map {name, size, sha256}, the map, the file (pack_file_bytes_payload)."""
    meta = b"\xa3" + cbor_text("name") + cbor_text(name) + cbor_text("size") + b"\x1a" + len(raw).to_bytes(4, "big") \
        + cbor_text("sha256") + cbor_text(hashlib.sha256(raw).hexdigest())
    return len(meta).to_bytes(4, "big") + meta + raw


def check(a, out, quiet):
    """The path without a modem: known noise-like audio both ways for a.check seconds, its delay at each microphone by 0.25 s.
    A delay that moves is a slip: audio lost or repeated."""
    rng = np.random.default_rng(1)
    x = {k: (0.2 * A.noise.signal.lfilter(A.noise.LP, 1.0, rng.normal(size=int(FS * a.check)))).astype(np.float32) for k in "ab"}
    rec, res = {}, {}
    for k in "ab":
        rec[k] = subprocess.Popen(["pacat", "--record", f"--device={k}_mic", "--format=float32le", f"--rate={FS}", "--channels=1", "--latency-msec=500", str(out / f"{k}.f32")])
    time.sleep(1)
    t0 = time.monotonic()
    ps = [subprocess.Popen(["pacat", "--playback", f"--device={k}_tx", "--format=float32le", f"--rate={FS}", "--channels=1", "--latency-msec=500"], stdin=subprocess.PIPE) for k in "ab"]
    ts = [threading.Thread(target=p.communicate, args=(x[k].tobytes(),)) for p, k in zip(ps, "ab")]
    [t.start() for t in ts], [t.join() for t in ts]
    time.sleep(3)
    (out / "pw-top.txt").write_text(subprocess.run(["pw-top", "-b", "-n", "2"], **quiet).stdout)
    [p.terminate() for p in rec.values()]
    time.sleep(0.5)
    n = FS // 4
    for tx, rx in (("a", "b"), ("b", "a")):
        y, d, last = np.fromfile(out / f"{rx}.f32", np.float32), [], None
        for i in range(0, len(x[tx]) - n, n):
            lo, hi = (0, min(len(y), 8 * FS)) if last is None else (max(0, i + last - FS // 2), i + last + n + FS // 2)
            seg = y[lo:hi]
            if len(seg) < 2 * n:
                break
            c = A.noise.signal.fftconvolve(seg, x[tx][i:i + n][::-1], "valid")
            last = int(np.argmax(np.abs(c))) + lo - i
            d.append(last)
        s = np.diff(d)
        res[tx + rx] = dict(windows=len(d), slips=int(np.sum(np.abs(s) > 2)), at_s_ms=[(round((j + 1) / 4, 1), round(float(s[j]) / 48, 1)) for j in np.flatnonzero(np.abs(s) > 2)][:30])
        os.remove(out / f"{rx}.f32")
    errs = [f"{ln.split()[-1]}:{ln.split()[8]}" for ln in (out / "pw-top.txt").read_text().splitlines() if len(ln.split()) > 9 and ln.split()[0] == "R" and ln.split()[8].isdigit() and ln.split()[8] != "0"]
    (out / "result.json").write_text(json.dumps(dict(res, xruns=errs)))
    os.killpg(0, signal.SIGKILL)


def slips(out):
    """The run's own audio, sent and at the other's microphone (8 kHz): where the delay between them moved, by 0.5 s of burst.
    Over 5 ms: a fading path's two echoes are up to 2 ms apart, a slip is an audio buffer. -> {way: (windows, [(s, ms)])}, delay ms"""
    res, delay = {}, {}
    for tx, rx in (("a", "b"), ("b", "a")):
        x, y = (np.fromfile(out / f, np.int16).astype(np.float32) for f in (f"{tx}_sent.s16", f"{rx}_mic.s16"))
        n, seen_ = 4000, []
        for i in range(0, len(x) - n, n):
            seg = x[i:i + n]
            if np.mean(np.abs(seg) > 100) < 0.5:  # no burst through most of it
                continue
            lo = max(0, i - 8000)
            c = np.abs(A.noise.signal.fftconvolve(y[lo:i + n + 16000], seg[::-1], "valid"))
            if len(c) < 10 or c.max() < 6 * np.median(c):
                continue  # a faded or drowned half second
            d = (int(np.argmax(c)) + lo - i) / 8
            seen_.append((i / 8000, d))
        seen_ = [v for j, v in enumerate(seen_) if j in (0, len(seen_) - 1) or min(abs(v[1] - seen_[j - 1][1]), abs(v[1] - seen_[j + 1][1])) <= 5]  # a lone wild peak
        d = [v for _, v in seen_]  # a slip stays; a repeated pattern matched at the wrong place comes back
        moved = [(seen_[j][0], round(d[j] - d[j - 1], 1)) for j in range(1, len(d))
                 if 5 < abs(d[j] - d[j - 1]) < 300 and abs(np.median(d[j:j + 9]) - np.median(d[max(0, j - 9):j])) > 5]
        res[tx + rx], delay[tx + rx] = (len(seen_), moved), float(np.median([d for _, d in seen_])) if seen_ else None
    return res, delay


class Station:
    """One daemon and its JSON-lines API."""

    def __init__(self, k, daemon, port, out, extra):
        d = out / f"ohf_{k}"
        (d / "home").mkdir(parents=True)
        self.k, self.dir, self.events = k, d, []
        self.p = subprocess.Popen([daemon, "--callsign", A.CALLS[k], "--audio-out", f"pipewire:{k}_tx", "--audio-in", f"pipewire:{k}_mic",
                                   "--freq-hz", "14105000", "--no-cw-id", "--api-port", str(port), "--telemetry-port", str(port + 1),
                                   "--rx-dir", str(d / "inbox"), "--log-dir", str(d / "log"), *extra],
                                  env=dict(os.environ, HOME=str(d / "home")), cwd=d, stdout=open(d / "stdout", "w"), stderr=subprocess.STDOUT)
        for _ in range(150):
            try:
                self.s = socket.create_connection(("127.0.0.1", port))
                break
            except ConnectionRefusedError:
                time.sleep(0.1)
        else:
            raise SystemExit("HARNESS the daemon opened no port")
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.s.makefile("rb"):
            e = json.loads(line)
            if e.get("event") != "OHFD_WATERFALL_ROW":
                self.events.append((time.monotonic(), e))

    def send(self, **req):
        self.s.sendall(json.dumps(req).encode() + b"\n")

    def first(self, event, since=0.0, **want):
        return next(((t, e) for t, e in list(self.events) if t >= since and e.get("event") == event and all(e.get(k) == v for k, v in want.items())), None)


def wire(spec, seed, src, dst):
    """One sender's sink into the other's receiver, through channel.py's fading, with more buffer than its own main() gives
    pacat: at 20 and 40 ms, on a busy machine, bursts came out with a slip in the middle (path check: --check)."""
    rec = subprocess.Popen(["pacat", "--record", f"--device={src}.monitor", "--format=float32le", f"--rate={FS}", "--channels=1",
                            f"--latency-msec={REC_MS}"], stdout=subprocess.PIPE)
    play = subprocess.Popen(["pacat", "--playback", f"--device={dst}", "--format=float32le", f"--rate={FS}", "--channels=1",
                             f"--latency-msec={PLAY_MS}"], stdin=subprocess.PIPE)
    fade = lambda x: x  # noqa: E731
    if spec != "awgn":
        dop, dly = map(float, spec.split(":")) if ":" in spec else (channel.FADING_PRESETS[spec].doppler_hz, channel.FADING_PRESETS[spec].delay_ms)
        f = channel.Fader(dop, dly, int(seed))
        fade = lambda x: f(x.astype(np.float64)).astype(np.float32)  # noqa: E731
    play.stdin.write(bytes(FS * PRIME_MS // 1000 * 4))  # pipewire-pulse starts at once whatever latency is asked for
    while b := rec.stdout.read(channel.BLK * 4):
        play.stdin.write((np.float32(PAD) * fade(np.frombuffer(b, np.float32))).tobytes())
        play.stdin.flush()


def inside(a):
    out = Path(a.out)
    conf = Path.home() / ".config/pipewire/pipewire.conf.d"  # the sandbox's own, empty
    conf.mkdir(parents=True)
    (conf / "quantum.conf").write_text(f"context.properties = {{ default.clock.quantum = {QUANTUM} default.clock.min-quantum = {QUANTUM} default.clock.max-quantum = 8192 }}\n")
    env = dict(os.environ, PYTHONPATH=str(A.ROOT))
    os.makedirs(os.environ["XDG_RUNTIME_DIR"], mode=0o700, exist_ok=True)
    bus = subprocess.run(["dbus-daemon", "--session", "--fork", "--print-address"], capture_output=True, text=True, check=True)
    os.environ["DBUS_SESSION_BUS_ADDRESS"] = env["DBUS_SESSION_BUS_ADDRESS"] = bus.stdout.strip()
    for name in ("pipewire", "wireplumber", "pipewire-pulse"):
        subprocess.Popen([name], stdout=open(out / f"{name}.log", "w"), stderr=subprocess.STDOUT)
    quiet = dict(capture_output=True, text=True)
    if not A.wait(lambda: subprocess.run(["pactl", "info"], **quiet).returncode == 0, 15):
        raise SystemExit("HARNESS no audio server in the sandbox")
    names = ["a_rx", "a_tx", "b_rx", "b_tx"]
    for s in names:
        subprocess.run(["pactl", "load-module", "module-null-sink", f"sink_name={s}", f"sink_properties=device.description={s}",
                        f"rate={FS}", "channels=1", "format=float32le"], check=True, **quiet)
    for k in "ab":  # the daemon takes no sink monitors: a source of its own
        subprocess.run(["pactl", "load-module", "module-remap-source", f"master={k}_rx.monitor", f"source_name={k}_mic",
                        f"source_properties=device.description={k}_mic"], check=True, **quiet)
    sinks = [x.split("\t")[1] for x in subprocess.run(["pactl", "list", "short", "sinks"], **quiet).stdout.splitlines()]
    if sorted(sinks) != names:
        raise SystemExit(f"HARNESS sinks that are not ours: {sinks}")
    for i, (src, dst) in enumerate((("a_tx", "b_rx"), ("b_tx", "a_rx"))):
        subprocess.Popen([sys.executable, str(W / "ohf_realtime.py"), "--wire", a.channel, str(3 * a.seed + 11 + i), src, dst], env=env, stdout=open(out / f"channel_{src}.log", "w"), stderr=subprocess.STDOUT)
    subprocess.Popen([sys.executable, str(W / "noise.py"), str(a.seed), str(out / "snr.log")],
                     env=dict(env, NOISE_PEAK=str(PAD * float(os.environ["NOISE_PEAK"])), NOISE_SNR=str(a.snr), NOISE_SINKS="b_rx,a_rx"), stdout=open(out / "noise.log", "w"), stderr=subprocess.STDOUT)
    stop, seen, began = threading.Event(), {s: [] for s in sinks}, time.monotonic()
    for s in sinks:
        threading.Thread(target=A.meter, args=(s, seen[s], stop), daemon=True).start()
    if not A.wait(lambda: all(len(seen[s]) > 5 for s in sinks) and all(seen[s][-1][0] > 0 for s in ("a_rx", "b_rx")), 20):
        raise SystemExit("HARNESS a stream did not start")
    if a.check:
        return check(a, out, quiet)
    taps = [subprocess.Popen(["pacat", "--record", f"--device={dev}", "--format=s16le", "--rate=8000", "--channels=1", "--latency-msec=500", str(out / f)])
            for k in "ab" for dev, f in ((f"{k}_tx.monitor", f"{k}_sent.s16"), (f"{k}_mic", f"{k}_mic.s16"))]
    peak = float(os.environ["NOISE_PEAK"])
    want = A.NOISE_RMS * peak * PAD * 10 ** (-a.snr / 20)
    st = {}
    for i, k in enumerate("ab"):
        st[k] = Station(k, a.daemon, 7350 + 10 * i, out, ["--narrow-only"] if a.narrow else [])
        time.sleep(1)
    time.sleep(12)  # their busy detector learns the noise

    def on_air(k):
        x = np.array(seen[f"{k}_tx"] or [(0.0, 0.0)])
        return x[:, 0] > 0.02 * peak

    def finish(phase, **r):
        (out / "pw-top.txt").write_text(subprocess.run(["pw-top", "-b", "-n", "2"], **quiet).stdout)
        stop.set()
        np.savez_compressed(out / "air.npz", **{s: np.array(v, np.float32) for s, v in seen.items()})
        lv = {}
        for k in "ab":
            x = np.array(seen[f"{k}_tx"] or [(0.0, 0.0)])
            on = on_air(k)
            edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
            bursts = [x[i:j, 0].max() for i, j in zip(edges[::2], edges[1::2])] or [0.0]
            lv[k] = dict(on_air_s=on.sum() / 10, bursts=len(edges) // 2, peak=float(max(bursts)), burst_peak_median=float(np.median(bursts)))
        for s in ("a_rx", "b_rx"):
            x = np.array(seen[s])[10:]
            lv[s] = dict(noise_rms_ratio=float(np.sqrt(np.mean(x[:60, 1])) / want), gaps=int(np.sum(x[:, 1] < 0.7 * want**2)), blocks=len(x))
        for k, t in st.items():
            (out / f"events_{k}.jsonl").write_text("".join(json.dumps(dict(e, t=round(x - began, 3), data_b64=None) if "data_b64" in e else dict(e, t=round(x - began, 3))) + "\n"
                                                           for x, e in list(t.events)))
        [p.terminate() for p in taps]
        time.sleep(0.5)
        r["slips"], r["path_delay_ms"] = slips(out)
        for f in out.glob("*.s16"):
            if os.environ.get("RT_KEEP") != "1":
                f.unlink()
        r = dict(r, phase=phase, levels=lv, cpu_s=cpu(), wall_s=time.monotonic() - began)
        (out / "result.json").write_text(json.dumps(r))
        os.killpg(0, signal.SIGKILL)  # the sandbox's pid 1 goes with us: everything in it ends

    def cpu():
        n = {}
        for d in Path("/proc").glob("[0-9]*"):
            try:
                name, rest = (d / "stat").read_text().split("(", 1)[1].rsplit(")", 1)
                n[name] = round(n.get(name, 0.0) + sum(map(int, rest.split()[11:13])) / os.sysconf("SC_CLK_TCK"), 1)
            except OSError:
                pass
        return n

    for s in ("a_rx", "b_rx"):
        have = np.sqrt(np.mean([m for _, m in seen[s][-50:]]))
        if not 0.98 < have / want < 1.02:
            raise SystemExit(f"HARNESS noise in {s}: rms {have:.4g} for {want:.4g}")
    (out / "streams.txt").write_text(subprocess.run("pactl list sink-inputs; pactl list source-outputs; pactl list short sources", shell=True, **quiet).stdout)
    for k, t in st.items():  # both ends of each daemon attached to its own node, and nothing else
        links = subprocess.run(["pw-link", "-l"], **quiet).stdout
        if t.p.poll() is not None or f"{k}_tx:playback" not in links or f"{k}_mic" not in links:
            raise SystemExit(f"HARNESS station {k} is not on its devices")
    (out / "links.txt").write_text(links)
    raw = np.random.default_rng(a.seed + 1000).bytes(a.bytes)
    t_call = time.monotonic()
    st["a"].send(cmd="CONNECT", peer=A.CALLS["b"])
    idle = lambda since: st["a"].first("STATE", since, state="IDLE")  # noqa: E731
    if not A.wait(lambda: st["a"].first("STATE", t_call, state="CONNECTED") or idle(t_call), LIMIT_S) or not st["a"].first("STATE", t_call, state="CONNECTED"):
        finish("connect", t=time.monotonic() - t_call)
    t0 = time.monotonic()
    st["a"].send(cmd="STREAM_OPEN", stream_id=FILE_STREAM, name="file")
    st["a"].send(cmd="STREAM_DATA", stream_id=FILE_STREAM, data_b64=base64.b64encode(packed("bench.bin", raw)).decode(), fin=True)
    got = lambda: st["b"].first("FILE_RX", t0, phase="complete")  # noqa: E731
    A.wait(lambda: got() or st["b"].first("FILE_RX", t0, phase="error") or idle(t0), a.limit - (t0 - t_call))
    base = dict(t_connect=t0 - t_call)
    if done := got():
        A.wait(lambda: st["a"].first("STREAM_TX_DONE", t0) or idle(t0), 120)
        tx = st["a"].first("STREAM_TX_DONE", t0)
        dt = done[0] - t0
        file = Path(done[1]["path"])
        file = file if file.is_absolute() else st["b"].dir / file
        ok = done[1]["sha_ok"] and file.read_bytes() == raw
        finish("done" if ok else "corrupt", seconds=dt, bps=8 * a.bytes / dt, bpm=60 * a.bytes / dt, seconds_tx=tx and tx[0] - t0, t=done[0] - t_call, **base)
    rx = [e["bytes_rx"] for _, e in st["b"].events if e.get("event") == "FILE_RX" and e.get("bytes_rx")]
    dt = time.monotonic() - t0
    finish("dropped" if idle(t0) else "bulk", t=time.monotonic() - t_call, delivered=max(rx, default=0), bpm=60 * max(rx, default=0) / dt, **base)


def main():
    if sys.argv[1:2] == ["--wire"]:
        return wire(*sys.argv[2:6])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("channel", help="awgn | mpg | mpp | mpd | mps | doppler_hz:delay_ms")
    ap.add_argument("snr", type=float, help="dB, PEP over noise in 3000 Hz")
    ap.add_argument("--daemon", required=True)
    ap.add_argument("--bytes", type=int, default=20000)
    ap.add_argument("--narrow", action="store_true", help="its 500 Hz sessions")
    ap.add_argument("--seed", type=int, default=0, help="first seed")
    ap.add_argument("--check", type=int, default=0, metavar="S", help="no modem: audio slips on the path in S seconds")
    ap.add_argument("--one", action="store_true", help="only that seed")
    ap.add_argument("--limit", type=float, default=LIMIT_S, help="from the call, s")
    ap.add_argument("--out", default="runs/ohf-rt")
    ap.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.inside:
        return inside(a)
    daemon = Path(a.daemon).resolve()
    base = Path(a.out).resolve() / f"{a.channel}_{a.snr:g}dB_{a.bytes}B{'_narrow' if a.narrow else ''}"

    def trial(seed):
        out = base / f"seed{seed}"
        if (out / "result.json").exists():
            return json.loads((out / "result.json").read_text())
        env = dict(PATH="/usr/bin", HOME=str(Path.home()), XDG_RUNTIME_DIR="/tmp/xdg", LANG="C.UTF-8", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   RT_QUANTUM=str(QUANTUM), RT_KEEP=os.environ.get("RT_KEEP", "0"), RT_WIRE_MS=f"{REC_MS},{PLAY_MS},{PRIME_MS}", NOISE_PEAK=os.environ.get("NOISE_PEAK", str(PEAK)), RX_PAD_DB=str(A.RX_PAD_DB))
        for _ in range(5):  # a start whose audio is not right is made again
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True)
            p = subprocess.run([*A.sandbox(daemon, out, env), sys.executable, str(W / "ohf_realtime.py"), a.channel, str(a.snr), "--daemon", str(daemon),
                                "--bytes", str(a.bytes), "--seed", str(seed), "--limit", str(a.limit), "--out", str(out), "--inside", "--check", str(a.check), *(["--narrow"] if a.narrow else [])],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=a.limit + 400)
            if (out / "result.json").exists():
                r = json.loads((out / "result.json").read_text())
                bad = {k: v[1] for k, v in r.get("slips", {}).items() if v[1]}
                cost = 12 * sum(map(len, bad.values())) / max(1, r.get("wall_s", 1))  # a slip breaks one burst: that and its repeat
                if cost < SLIP_COST or not bad or _ == 4:
                    break
                shutil.move(out, base / f"slipped_seed{seed}_{_}")  # kept: our audio path's fault, whatever the result was
                print(f"seed {seed}: the audio slipped, run again: {bad}", file=sys.stderr)
            elif "HARNESS" not in p.stderr:
                break
            else:
                print(p.stderr.strip().splitlines()[-1], file=sys.stderr)
        try:
            r = json.loads((out / "result.json").read_text())
        except FileNotFoundError:
            print(f"seed {seed}: the harness failed, not open-hf-2800:\n{(p.stdout + p.stderr)[-1500:]}", file=sys.stderr)
            sys.exit(2)
        if a.check:
            return r
        if r["phase"] == "corrupt" or r["levels"]["a"]["peak"] < 0.5 * PEAK:
            print(f"seed {seed}: {r}", file=sys.stderr)
            sys.exit(2)
        return r

    if a.one or a.check:
        return print(json.dumps(trial(a.seed), indent=1))
    trials.run(trial, a.seed, f"open-hf-2800 in real time, {a.channel} {a.snr:g} dB, {a.bytes} B")


if __name__ == "__main__":
    main()
