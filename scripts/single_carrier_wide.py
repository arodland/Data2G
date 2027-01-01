"""What a monitor's search for single-carrier bursts without their fronts costs (receiver.Receiver.words_wide: no CFO known, both
bands), on the C++ core (tools/build_native.sh): bursts missed against a search told the CFO, and false locks.

    python -m scripts.single_carrier_wide miss [--n 200]
    python -m scripts.single_carrier_wide false [--hours 5]
"""

if __name__ == "__main__":
    from data2g import threads

    threads.limit(1)

import argparse
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import data2g
from data2g import codes, config, cpm, front, hfchannel, modem
from data2g import singlecarrier as sc
from data2g.arq import policy
from data2g.arq.engine import receive_accept
from data2g.config import FS

ROOT = Path(__file__).resolve().parent.parent
assert Path(data2g.__file__).is_relative_to(ROOT)
sys.path.insert(0, str(ROOT / "native/build/python"))
import data2g_native as native  # noqa: E402

MISS_SEED, FALSE_SEED = 1_010_000, 1_020_000
HOP = 2000  # receiver.Receiver's
CHUNK_S = 300.0
CHANNELS = ("awgn", "mpg", "mpp", "mpd")
MODES = ("sc24-4-r1/4", "sc24-4-r1/2", "sc24-8-r2/3", "sc24-32-r3/4", "sc5-4-r1/2", "sc5-8-r2/3", "sc5-16-r3/4", "sc5-64-r3/4")


def miss_one(job):
    """One codeword at the mode's 10% point, CFO within +-REACH_HZ: found near its CFO, found by the wide search, taken for another by that."""
    mode, chan, seed = job
    spec, band, rng = sc.MODES[mode], sc.MODES[mode].air, np.random.default_rng(seed)
    x = sc.modulate([rng.bytes(codes.payload_bytes(spec))], spec)[front.ofdm_samples():] / sc.full_level(spec)
    lead, cfo = int(rng.integers(3000, 5000)), float(rng.uniform(-front.REACH_HZ, front.REACH_HZ))
    y = hfchannel.apply_channel(np.pad(x, (lead, 4000)), snr_db=None, freq_offset_hz=cfo,
                                fading_preset=None if chan == "awgn" else chan, seed=seed)
    pep = policy.pep_db(mode) + policy.MODE_THRESHOLDS[mode][CHANNELS.index(chan)]
    y = y + rng.normal(scale=np.sqrt(0.25 * FS / config.SNR_REF_BW_HZ / 10 ** (pep / 10)), size=len(y))
    want, out = lead + band.samples(band.span), []
    for about in (cfo + float(rng.normal(0, 2)), None):
        got = None
        for lo in range(0, min(len(y), lead + band.samples(band.copy)) + HOP, HOP):  # as a stream searches, past the header's second copy
            got = got or native.singlecarrier.find_words(y[: lo + HOP + sc.words_end(band)], lo, lo + HOP, about, band.front, 60.0)
        out.append(got is not None and got[:2] == (mode, 1) and abs(got[4] - want) < 0.008 * FS)
    return mode, chan, *out, got is not None and not out[1]


def miss(a, pool):
    cells = defaultdict(list)
    for mode, chan, *r in pool.imap_unordered(miss_one, [(m, c, MISS_SEED + i) for m in MODES for c in CHANNELS for i in range(a.n)], chunksize=8):
        cells[mode, chan].append(r)
    print(f"missed % of {a.n} at the 10% point, CFO known / not; taken for something else\n| Mode |", " | ".join(CHANNELS), "|")
    for m in MODES:
        v = [np.array(cells[m, c]) for c in CHANNELS]
        print(f"| {m} |", " | ".join(f"{100 - 100 * q[:, 0].mean():.1f} / {100 - 100 * q[:, 1].mean():.1f}; {q[:, 2].sum()}" for q in v), "|")


def false_one(job):
    """kind: noise; ofdm (w, w48 and n10 bursts without fronts, each through its own fade at 5 to 30 dB PEP), heard as a monitor
    hears them; unknown: the same, never looked for, as another modem's signals are."""
    kind, seed = job
    rng = np.random.default_rng(seed)
    y = rng.normal(size=int(CHUNK_S * FS)) * 0.1
    names = [m for m, s in modem.SUBMODES.items() if s.sync_band in ("w", "w48", "n10")]
    at = 0
    while kind != "noise" and at < len(y):
        m = names[rng.integers(len(names))]
        x = modem.modulate([rng.bytes(codes.payload_bytes(modem.SUBMODES[m])) for _ in range(int(rng.integers(1, 9)))], m)[front.ofdm_samples():]
        x = hfchannel.apply_channel(x / modem.full_level(modem.SUBMODES[m]), snr_db=None, fading_preset=[None, "mpg", "mpp", "mpd"][rng.integers(4)],
                                    freq_offset_hz=float(rng.uniform(-50, 50)), seed=int(rng.integers(1 << 30)))[:len(y) - at]
        y[at:at + len(x)] += x * 0.1 / np.sqrt(0.25 * FS / config.SNR_REF_BW_HZ / 10 ** (rng.uniform(5, 30) / 10))
        at += len(x) + int(rng.integers(0, FS))
    rx = native.receiver.Receiver(receive_accept(single=True), list(cpm.GRIDS))
    rx.words_wide, rx.band_search = True, kind != "unknown"
    locks, heard, t = [], Counter(), time.process_time()
    for i in range(0, len(y), FS // 10):
        for what, ev in rx.feed(y[i:i + FS // 10]):
            if what == "header":
                heard[ev.get("family", "ofdm")] += 1
                if ev.get("family") == "single":
                    locks.append((ev["spec"], ev["n_cw"], round(ev["score"], 2), "words" if ev.get("front") is False else "front"))
    return kind, locks, heard, time.process_time() - t


def false(a, pool):
    n = round(a.hours * 3600 / CHUNK_S)
    locks, heard, cpu = defaultdict(list), defaultdict(Counter), Counter()
    kinds = ("noise", "ofdm", "unknown")
    for k, got, h, t in pool.imap_unordered(false_one, [(k, FALSE_SEED + i) for i in range(n) for k in kinds]):
        locks[k] += got
        heard[k] += h
        cpu[k] += t
    for k in kinds:
        print(f"{k}: {len(locks[k])} single-carrier locks in {n * CHUNK_S / 3600:.1f} h {locks[k][:12]}; headers {dict(heard[k])}; "
              f"{100 * cpu[k] / (n * CHUNK_S):.1f}% of a core")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("miss", "false"))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--hours", type=float, default=5.0)
    p.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    with Pool(a.jobs) as pool:
        globals()[a.cmd](a, pool)
