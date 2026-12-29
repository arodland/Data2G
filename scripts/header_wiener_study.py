"""Headers read (right submode and codeword count) with modem.HEADER_WIENER off and on, paired: the same burst
audio both ways. Offline modem.receive, not the streaming receiver. Channels: hfchannel presets, ITU severe
ones and the four-ray RAY_PRESETS.

    python -m scripts.header_wiener_study --bursts 60 --workers 12
    python -m scripts.header_wiener_study --bursts 400 --snrs -8 -6 -4 -2 --channels awgn mpp mpd mpd4 --seed0 80000000
"""

import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from data2g import codes, hfchannel, modem  # noqa: E402
from data2g.config import SUBMODES  # noqa: E402

CHANNELS = ("awgn", "mpp", "mpd", "hilat-m", "lowlat-d", "hilat-d", "mpd4", "nvis4")
MODES = ("w48-qpsk-r1/2", "qpsk-r1/2", "n10-qpsk-r1/2")
SNRS = (-6, -3, 0, 3, 6, 10, 15, 20, 25)
PAD = 3000


def header_read(mode: str, ch: str, snr: float, seed: int) -> bool:
    """One 2-codeword burst through `ch` at `snr` (CFO +-60 Hz, clock +-30 ppm): its header read right."""
    spec = SUBMODES[mode]
    rng = np.random.default_rng(seed)
    sent = [rng.bytes(codes.payload_bytes(spec)) for _ in range(2)]
    x = np.concatenate([np.zeros(PAD), modem.modulate(sent, spec), np.zeros(PAD)])
    preset = None if ch == "awgn" else (hfchannel.RAY_PRESETS.get(ch) or
                                         {**hfchannel.FADING_PRESETS, **hfchannel.ITU_PRESETS}[ch])
    y = hfchannel.apply_channel(x, snr_db=snr, freq_offset_hz=float(rng.uniform(-60, 60)),
                                ppm=float(rng.uniform(-30, 30)), fading_preset=preset, seed=seed)
    try:
        r = modem.receive(y, bands=[spec.sync_band])
    except modem.SyncError:
        return False
    return r["spec"].name == spec.name and r["n_cw"] == 2


def false_headers(seed: int, tone: bool) -> list:
    """A 3 s window of white noise (and a steady carrier 10 dB over it in 50 Hz, at a random frequency, when
    `tone`): headers accepted from it, HEADER_WIENER off and on."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=3 * 8000)
    if tone:
        x += np.sqrt(2 * 50 / 4000 * 10) * np.cos(2 * np.pi * rng.uniform(250, 2350) * np.arange(len(x)) / 8000
                                                     + rng.uniform(0, 2 * np.pi))
    out = []
    for on in (False, True):
        modem.HEADER_WIENER = on
        try:
            modem.receive(x)
            out.append(True)
        except modem.SyncError:
            out.append(False)
    return out


def _false(job):
    return false_headers(*job)


def one(job):
    out = []
    for on in (False, True):
        modem.HEADER_WIENER = on
        out.append(header_read(*job))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bursts", type=int, default=60)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed0", type=int, default=70_000_000)
    ap.add_argument("--channels", nargs="+", default=list(CHANNELS))
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--snrs", type=int, nargs="+", default=list(SNRS))
    ap.add_argument("--noise", type=int, default=0, help="instead: this many noise windows (and as many with a tone)")
    a = ap.parse_args()
    if a.noise:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for tone in (False, True):
                res = pool.map(_false, [(a.seed0 + i, tone) for i in range(a.noise)], chunksize=8)
                print(f"{'noise + tone' if tone else 'noise'}: headers accepted of {a.noise} windows, off "
                      f"{sum(r[0] for r in res)}, on {sum(r[1] for r in res)}", flush=True)
        return
    jobs = []
    for ci, ch in enumerate(a.channels):
        for mode in a.modes:
            for si, snr in enumerate(a.snrs):
                for i in range(a.bursts):  # the same seed (fading, noise) in every mode
                    jobs.append((mode, ch, float(snr), a.seed0 + 2 * (ci * 100_000 + si * 1000 + i)))
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        res = pool.map(one, jobs, chunksize=4)
    lost = {}
    for (mode, ch, snr, _), (off, on) in zip(jobs, res):
        t = lost.setdefault((ch, mode, snr), [0, 0])
        t[0] += not off
        t[1] += not on
    print(f"headers lost of {a.bursts} per cell, HEADER_WIENER off > on")
    for ch in a.channels:
        for mode in a.modes:
            print(f"{ch:9s} {mode:14s} " + " ".join(
                f"{s:>3d}:{lost[(ch, mode, float(s))][0]:>3d}>{lost[(ch, mode, float(s))][1]:<3d}" for s in a.snrs),
                flush=True)


if __name__ == "__main__":
    main()
