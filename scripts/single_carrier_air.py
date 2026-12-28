"""The single-carrier modes on the air (#555): one WAV to transmit, and what a recording of it read.

make: a CW ID, then rounds of numbered bursts, about 4 s each, every single-carrier mode with w48's among them, all at
the same peak. Each round is sent at the next of --levels, so that a short path too strong to fail anything still finds
where each mode stops. An ID opens a round where 10 minutes would pass without one, and closes the file.
decode: every front in a recording, its burst read (whole, not streamed) and checked against what was sent.

    python -m scripts.single_carrier_air make seq.wav --call W1AW
    python -m scripts.single_carrier_air decode rec.wav
    python -m scripts.single_carrier_air decode iq.wav --iq     # stereo I/Q, the receiver tuned to the USB dial frequency

A 2.4 kHz SSB filter passes the sc24 modes; the sc28 ones want 125-2925 Hz. Turn the compressor, equalizer and noise
reduction off at both ends and the receiver's AGC slow or off, and set the drive so that ALC does not move."""

import argparse
import os
from contextlib import nullcontext
from multiprocessing import Pool

os.environ["DATA2G_SINGLE_CARRIER"] = "1"  # before data2g loads

from scripts import single_carrier_study as study  # noqa: E402  (caps numpy's threads: first)

import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402
from scipy.io import wavfile  # noqa: E402

from data2g import codes, cwid, front, modem, singlecarrier  # noqa: E402
from data2g.arq import phy  # noqa: E402
from data2g.config import FS  # noqa: E402
from scripts.sounding import GAP_S, ID_EVERY_S, PTT_S, read_wav, to_fs  # noqa: E402

RATE = 48000
W48 = ("w48-qpsk-r1/3", "w48-qpsk-r1/2", "w48-16qam-r1/2", "w48-16qam-r2/3", "w48-64l-r7/12", "w48-64l-r2/3",
       "w48-64l-r3/4", "w48-256l-r5/8")
IQ_HZ, IQ_TAPS = (50.0, 3400.0), 1023  # Hz kept of an I/Q recording
HEAD_S, CHUNK_S = 0.5, 20.0  # audio kept ahead of a front; scanned at a time
MAGIC = 0xD3  # a payload's first byte, then the burst's number and the slot


def rate(mode: str) -> float:
    n = study.codewords(mode)
    return n * 8 * codes.payload_bytes(study.spec_of(mode)) / study.seconds(mode, n)


def order() -> list[str]:
    """One round: slowest first, so that modes of a like rate share a fade."""
    return sorted([*singlecarrier.MODES, *W48], key=rate)


def payload(n: int, slot: int, size: int) -> bytes:
    return bytes([MAGIC, n >> 8, n & 255, slot]) + np.random.default_rng((MAGIC, n, slot)).bytes(size - 4)


def audio(n: int, mode: str) -> np.ndarray:
    size = codes.payload_bytes(study.spec_of(mode))
    return study.on_air(modem.modulate([payload(n, i, size) for i in range(study.codewords(mode))], mode), mode)


def sequence(call: str, levels: list[float]) -> np.ndarray:
    gap, ident = np.zeros(int(GAP_S * FS)), cwid.audio(cwid.id_text(call))
    out, t, id_t, n = [ident, gap], len(ident) + len(gap), 0, 0
    for level in levels:
        bursts = []
        for mode in order():
            bursts += [np.zeros(int(PTT_S * FS)), 10 ** (level / 20) * audio(n, mode), gap]
            n += 1
        length = sum(map(len, bursts))
        if t + length + 2 * len(ident) > id_t + ID_EVERY_S * FS:
            out += [ident, gap]
            id_t, t = t, t + len(ident) + len(gap)
        out += bursts
        t += length
    return np.concatenate([*out, cwid.audio(cwid.id_text(call) + " SK")])


def read(y: np.ndarray, hit) -> dict | None:
    """The burst behind a front: its mode, codewords sent and right, the burst's number (None: no codeword right)."""
    a = max(0, hit.start - int(HEAD_S * FS))
    part = y[a : hit.start + int((study.SECONDS + 2) * FS)]
    hit = front.Hit(hit.kind, hit.index, hit.start - a, hit.cfo, hit.score, hit.lam)
    if hit.index in singlecarrier.BY_FRONT:
        r = singlecarrier.receive(part, hit)
    else:
        try:
            r = modem.receive_front(part, front.ofdm_end(hit), hit.cfo, hit.band)
        except modem.SyncError:
            r = None
    if r is None:
        return None
    if r.get("family") == "single":
        sent = [p for p, ok in singlecarrier.decode(r) if ok]
    else:  # as a station decodes it, decision-directed refinement included
        rx = phy.ModemRx(r, {})
        sent = [p for i in range(r["n_cw"]) if (p := rx.decode(i, (0, 0, 0), 0, None)) is not None]
    good = [p for p in sent if p[0] == MAGIC and p == payload(p[1] << 8 | p[2], p[3], len(p))]
    noise = np.mean(part[: hit.start - int(0.1 * FS)] ** 2) if hit.start > 0.2 * FS else np.nan
    level = np.mean(part[hit.start : hit.start + front.ofdm_samples()] ** 2)  # the front: at full peak, in any mode
    return dict(mode=r["spec"].name, sent=r["n_cw"], good=len(good), cfo=r["cfo"], spread=r.get("spread_hz"),
                n=good[0][1] << 8 | good[0][2] if good else None, over=10 * np.log10(max(level / noise - 1, 1e-3)))


def scan(job) -> list[tuple[int, dict]]:
    """[(sample, read's result)] of every OFDM-band or single-carrier front that starts in [lo, hi) of y."""
    y, lo, hi, at = job
    out, last = [], -FS
    for hit in sorted(front.scan(y, lo, hi), key=lambda h: h.start):
        if hit.kind != "ofdm" or hit.index not in singlecarrier.BY_FRONT and hit.band is None or hit.start < last:
            continue
        r = read(y, hit)
        if r is not None:
            last = hit.start + int(0.9 * study.seconds(r["mode"], r["sent"]) * FS)
            out.append((at + hit.start, r))
    return out


def listen(y: np.ndarray, jobs: int = 1):
    """(second, read's result) of every burst in y."""
    step, head, tail = int(CHUNK_S * FS), int(HEAD_S * FS), int((study.SECONDS + 3) * FS)
    chunks = []
    for lo in range(0, len(y), step):
        a = max(0, lo - head)
        part = y[a : lo + step + tail]
        chunks.append((part, lo - a, min(len(part), lo - a + step), a))
    last = -1.0
    with Pool(jobs) if jobs > 1 else nullcontext() as pool:
        for found in (pool.imap if pool else map)(scan, chunks):
            for at, r in found:
                if at / FS > last:  # (a burst's data can pass for a front in the next chunk)
                    last = at / FS + 0.9 * study.seconds(r["mode"], r["sent"])
                    yield at / FS, r


def read_iq(path, tuned: float = 0.0, swap: bool = False) -> tuple[np.ndarray, int]:
    """A stereo I/Q recording -> (the audio a USB receiver at the transmitter's dial frequency gives, sample rate).
    tuned: how far above that dial frequency the recording's centre is, Hz; swap: Q is the left channel."""
    fs, x = wavfile.read(path)
    if x.ndim != 2 or x.shape[1] != 2:
        raise SystemExit(f"{path}: not stereo, so not I/Q")
    if np.issubdtype(x.dtype, np.integer):
        x = x / -float(np.iinfo(x.dtype).min)
    z = (x[:, 1] + 1j * x[:, 0]) if swap else (x[:, 0] + 1j * x[:, 1])
    z = z * np.exp(2j * np.pi * tuned * np.arange(len(z)) / fs)
    half = (IQ_HZ[1] - IQ_HZ[0]) / 2  # the upper sideband alone, before the real part folds the lower one onto it
    h = signal.firwin(IQ_TAPS, half, fs=fs) * np.exp(2j * np.pi * sum(IQ_HZ) / 2 * (np.arange(IQ_TAPS) - IQ_TAPS // 2) / fs)
    return np.real(signal.oaconvolve(z, h, mode="same")), fs


def make(a) -> None:
    x = sequence(a.call, a.levels)
    x = signal.resample_poly(x, RATE // FS, 1)
    wavfile.write(a.wav, RATE, np.round(x * 32767 * 0.99 / np.abs(x).max()).astype(np.int16))
    print(f"{a.wav}: {len(x) / RATE / 60:.1f} min, {len(a.levels)} rounds of {len(order())} bursts, levels {a.levels} dB")


def decode(a) -> None:
    x, fs = read_iq(a.wav, a.tuned, a.swap) if a.iq else read_wav(a.wav)
    names, got = order(), {}
    print("  time  mode            codewords  front over noise   CFO  spread")
    for t, r in listen(to_fs(x, fs), a.jobs):
        lvl = None if r["n"] is None else r["n"] // len(names)
        got.setdefault((r["mode"], lvl), []).append(r)
        spread = "" if r["spread"] is None else f"{r['spread']:6.2f}"
        print(f"{t:6.1f}  {r['mode']:15s} {r['good']:3d} / {r['sent']:<3d}  {r['over']:10.1f} dB   {r['cfo']:6.1f}  {spread}", flush=True)
    rounds = sorted({k[1] for k in got if k[1] is not None})
    print("\nNet bps read, by round (- : no codeword; a burst with none read cannot say its round)\n" + " " * 24
          + "".join(f"{'round ' + str(k + 1):>10s}" for k in rounds))
    for m in names:
        cells = [got.get((m, k)) for k in rounds]
        print(f"{m:15s} {rate(m):6.0f}  " + "".join(f"{rate(m) * c[0]['good'] / c[0]['sent']:10.0f}" if c else f"{'-':>10s}" for c in cells))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("make")
    s.add_argument("wav")
    s.add_argument("--call", required=True)
    s.add_argument("--levels", type=float, nargs="+", default=[0, -10, -20], help="each round's level, dB under full scale")
    s = sub.add_parser("decode")
    s.add_argument("wav")
    s.add_argument("--jobs", type=int, default=4)
    s.add_argument("--iq", action="store_true", help="a stereo I/Q recording")
    s.add_argument("--tuned", type=float, default=0.0, help="--iq: its centre, Hz above the transmitter's USB dial frequency")
    s.add_argument("--swap", action="store_true", help="--iq: Q is the left channel (nothing is heard without this)")
    a = p.parse_args()
    dict(make=make, decode=decode)[a.cmd](a)
