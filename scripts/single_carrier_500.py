"""The 500 Hz single-carrier modes' go/no-go (docs/single-carrier-500hz-study.md): the measurement, once the design was frozen, on
seeds nothing was tuned on. Trials are single_carrier_study's (PEP SNR, the same path and noise for every mode at a seed).

    export DATA2G_SC500=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python tools/with_native.py --dd-budget inf scripts/single_carrier_500.py grid OUT.json --count 5     # sc5, n10 and the floor
    ... grid OUT.json --count 1 [--bare]                                         # one codeword; without their fronts
    ... grid OUT.json --count 5 --impair pa                                      # a station's faults: MPP, fewer fades
    python -m scripts.single_carrier_500 table OUT.json [BARE.json]              # 10% points, the pairs' gaps and their error
    python -m scripts.single_carrier_500 false --hours 1                         # false locks, streamed
"""

from data2g import threads

threads.limit(1)

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import single_carrier_study as S  # noqa: E402
from data2g import codes, front, modem  # noqa: E402
from data2g import singlecarrier as sc  # noqa: E402
from data2g.config import FS  # noqa: E402

CHANNELS = ("awgn", "mpg", "mpp", "mpd", "nvis-d")
FADES = {"awgn": 100, "mpg": 200, "mpp": 200, "mpd": 200, "nvis-d": 100}
SEED = {5: 990000, 1: 991000}  # by codewords a burst
FAULT_SEED, FAULT_FADES = 992000, 64
FALSE_SEED = 993000
# where a mode's loss is 10%, dB PEP, from the screen: the grid is 1 dB steps about it (SPAN). None: not reached by 28 dB there
NEAR = {
    "sc5-4-r1/5": (-7, -1, -5, -4, -3), "sc5-4-r1/3": (-6, 1, -3, -3, -2), "sc5-4-r1/2": (-5, 2, -1, -1, 0),
    "sc5-8-r1/2": (-1, 5, 2, 2, 3), "sc5-8-r2/3": (1, 8, 5, 5, 6), "sc5-16-r2/3": (5, 12, 9, 10, 10),
    "sc5-16-r3/4": (6, 15, 11, 12, 12), "sc5-32-r3/4": (10, 19, 15, 16, 17), "sc5-64-r3/4": (13, 23, 19, 20, 21),
    "sc5-64-r5/6": (17, 27, 22, 24, 25),
    "n10-qpsk-r1/5": (-7, -1, -3, -2, -1), "n10-qpsk-r1/3": (-5, 1, -2, 0, 2), "n10-qpsk-r1/2": (-2, 4, 2, 2, 8),
    "n10-qpsk-r3/4": (1, 10, 7, 8, 19), "n10-16qam-r1/2": (3, 11, 8, 9, None), "n10-16qam-r2/3": (7, 14, 11, 13, None),
    "n10-16qam-r3/4": (9, 16, 14, 16, None), "n10-64l-r3/4": (15, 23, 21, 25, None), "n10-256l-r3/4": (21, 29, 30, None, None),
    "n4-qpsk-r1/3": (-8, -2, -4, -2, 0), "fsk8r50-r1/2": (-10, -5, -8, -7, -6),
}
SPAN = {"awgn": (-2, 4), "mpg": (-6, 9), "mpp": (-4, 6), "mpd": (-4, 6), "nvis-d": (-4, 8)}
PAIRS = (("sc5-4-r1/3", "n10-qpsk-r1/3"), ("sc5-4-r1/2", "n10-qpsk-r1/2"), ("sc5-8-r1/2", "n10-qpsk-r3/4"),
         ("sc5-8-r2/3", "n10-16qam-r1/2"), ("sc5-16-r2/3", "n10-16qam-r2/3"), ("sc5-16-r3/4", "n10-16qam-r3/4"))
OUTER = (("sc5-4-r1/5", "n10-qpsk-r1/5"), ("sc5-64-r3/4", "n10-64l-r3/4"), ("sc5-64-r5/6", "n10-256l-r3/4"))


def grid(a) -> None:
    a.seconds, a.band = S.SECONDS, ""
    S.setup(a)
    seeds, channels, jobs = SEED[a.count], CHANNELS, []
    modes = [m for m in NEAR if a.count > 1 or m.startswith(("sc5", "n10"))]
    if a.bare:
        modes = [m for m in modes if m in sc.FRONTLESS or m.startswith("n10")]
    if a.impair:
        seeds, channels = FAULT_SEED, ("mpp",)
        modes = [m for p in PAIRS + OUTER[1:] for m in p] + ["sc5-32-r3/4"]
    for m in modes:
        for c in channels:
            near = NEAR[m][CHANNELS.index(c)]
            lo, hi = SPAN[c]
            hi += 1 if a.count == 1 else 4 if a.impair else 0
            for snr in ([24, 28] if near is None else range(near + lo, min(near + hi, 34) + 1)):
                n = min(FADES[c], FAULT_FADES) if a.impair else FADES[c]
                jobs += [(m, c, float(snr), seeds + i, "lite", a.impair) for i in range(n)]
    np.random.default_rng(0).shuffle(jobs)  # (each cell's cost spread over the run)
    jobs = [(str(m), str(c), float(s), int(k), str(e), str(i)) for m, c, s, k, e, i in jobs]
    got, t0 = defaultdict(dict), time.time()
    with Pool(a.jobs, S.setup, (a,)) as pool:
        for i, (key, good) in enumerate(pool.imap_unordered(_one, jobs, chunksize=8)):
            got["|".join(key[:3])][int(key[3])] = good
            if i % 5000 == 0:
                print(f"{i} of {len(jobs)}, {time.time() - t0:.0f} s", flush=True)
    out = {}
    for k, v in got.items():
        m = k.split("|")[0]
        n = S.codewords(m) - S.is_fsk(m)
        sec = S.seconds(m, S.codewords(m)) - (a.bare and front.ofdm_samples() / FS)
        out[k] = dict(got=[v[s] for s in sorted(v)], n=n, bits=8 * codes.payload_bytes(S.spec_of(m)), sec=sec)
    json.dump(out, open(a.out, "w"))


def _one(job):
    return (job[0], job[1], f"{job[2]:g}", job[3]), S.trial(job)[0]


def curves(f) -> dict:
    d = defaultdict(dict)
    for k, v in json.load(open(f)).items():
        m, c, s = k.split("|")
        d[m, c][float(s)] = v
    return d


def point(cell: dict, pick=None, target: float = 0.1) -> float:
    s = sorted(cell)
    g = [np.asarray(cell[x]["got"], float) for x in s]
    return S.crossing(s, [1 - float(np.mean(x if pick is None else x[pick])) / cell[s[0]]["n"] for x in g], target)


def table(a) -> None:
    d = curves(a.files[0])
    other = curves(a.files[1]) if len(a.files) > 1 else d  # (n10's arm, if another)
    channels = [c for c in CHANNELS if any(k[1] == c for k in d)]
    print("10% points, dB PEP (<=: at 10% or under at the lowest tried)\nmode | bps | " + " | ".join(channels))
    for m in sorted({k[0] for k in d}, key=lambda m: rate(d, m)):
        print(f"{m} | {rate(d, m):.0f} | " + " | ".join(_show(d.get((m, c))) for c in channels))
    if other is not d:
        for m in sorted({k[0] for k in other if k[0].startswith("n10")}, key=lambda m: rate(other, m)):
            print(f"{m} (second file) | {rate(other, m):.0f} | " + " | ".join(_show(other.get((m, c))) for c in channels))
    rng = np.random.default_rng(0)
    print("\ndB that sc5 needs less than n10 at 10% loss (bootstrap standard error over the fades, paired)")
    for name, pairs in (("", PAIRS), ("outside the limits", OUTER)):
        print(name)
        for c in channels:
            n = len(next(iter(d[k] for k in d if k[1] == c)).popitem()[1]["got"])
            picks = [None] + [rng.integers(0, n, n) for _ in range(300)]
            on = [p for p in pairs if (p[0], c) in d and (p[1], c) in other]
            g = np.array([[point(other[q, c], k) - point(d[p, c], k) for p, q in on] for k in picks])
            if len(on):
                print(f"{c}: " + ", ".join(f"{p[0]} {x:+.1f}" for p, x in zip(on, g[0])) + f" | mean {np.mean(g[0]):+.2f} +- {np.nanstd(g[1:].mean(1)):.2f}")


def rate(d, m: str) -> float:
    v = next(iter(next(d[k] for k in d if k[0] == m).values()))
    return v["bits"] * v["n"] / v["sec"]


def _show(cell) -> str:
    if not cell:
        return ""
    x = point(cell)
    return "-" if np.isnan(x) else f"{'<=' if x == min(cell) else ''}{x:.1f}"


# --- false locks ----------------------------------------------------------------------

FEED = 800
CHUNK_S = 300.0


def audio(kind: str, seed: int) -> np.ndarray:
    """CHUNK_S of noise at 0.1, or with bursts end to end, most with a gap, no fronts, each through its own fade at 5 to 30 dB PEP."""
    from data2g import hfchannel

    rng = np.random.default_rng(seed)
    y = rng.normal(size=int(CHUNK_S * FS)) * 0.1
    names = [m for m in NEAR if m.startswith("n10")] if kind == "n10" else sorted(sc.FRONTLESS & set(sc.STUDY))
    at = 0
    while kind != "noise" and at < len(y):
        m = names[rng.integers(len(names))]
        x = S.on_air(modem.modulate([rng.bytes(codes.payload_bytes(S.spec_of(m))) for _ in range(int(rng.integers(1, 9)))], m), m)
        cut = front.ofdm_samples() + (kind == "sc5") * sc.BANDS["s5"].samples(2 * sc.BANDS["s5"].span + 2 * sc.BANDS["s5"].nu + sc.BANDS["s5"].hdr)
        fade = [None, "mpg", "mpp", "mpd"][rng.integers(4)]
        x = hfchannel.apply_channel(x[cut:], snr_db=None, fading_preset=fade, freq_offset_hz=float(rng.normal(0, 3)), seed=int(rng.integers(1 << 30)))
        x = x[:len(y) - at]
        y[at:at + len(x)] += x * 0.1 * np.sqrt(2 * 2500 / (FS / 2)) * 10 ** (rng.uniform(5, 30) / 20)
        at += len(x) + int(rng.integers(0, FS))
    return y


def false_one(job):
    """kind: noise, n10 (its bursts, which this receiver does not look for: every one is data to the word search), n10-session (it does,
    as in a session), sc5 (the modes' own data, their openings cut off)."""
    from data2g.receiver import Receiver

    kind, seed = job
    accept = modem.Accept.of()
    rx = Receiver(modem.Accept(accept.max_cw, accept.min_score, single_s=16.0))
    rx.words_band, rx.words_cfo, rx.band_search = "s5", 0.0, kind == "n10-session"
    y, locks, heard, t = audio(kind.split("-")[0], seed), [], Counter(), time.process_time()
    for at in range(0, len(y), FEED):
        for what, ev in rx.feed(y[at:at + FEED]):
            if what == "header":
                heard[ev.get("family", "ofdm")] += 1
                if ev.get("family") == "single":
                    locks.append((ev["spec"].name, ev["n_cw"], round(ev["score"], 2), "words" if ev.get("front") is False else "front"))
    return kind, locks, heard, time.process_time() - t


def false(a) -> None:
    n = int(round(a.hours * 3600 / CHUNK_S))
    locks, heard, cpu = defaultdict(list), defaultdict(Counter), Counter()
    with Pool(a.jobs) as pool:
        for k, got, h, t in pool.imap_unordered(false_one, [(k, FALSE_SEED + i) for k in a.kinds.split(",") for i in range(n)]):
            locks[k] += got
            heard[k] += h
            cpu[k] += t
    for k in heard | {k: 0 for k in a.kinds.split(",")}:
        print(f"{k}: {len(locks[k])} false locks in {n * CHUNK_S / 3600:.2f} h {locks[k][:12]}; all headers {dict(heard[k])}; "
              f"{cpu[k] / (n * CHUNK_S):.2f} CPU s a second")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("grid")
    s.add_argument("out")
    s.add_argument("--count", type=int, default=5, choices=list(SEED))
    s.add_argument("--bare", action="store_true")
    s.add_argument("--impair", default="")
    s.add_argument("--jobs", type=int, default=14)
    s = sub.add_parser("table")
    s.add_argument("files", nargs="+")
    s = sub.add_parser("false")
    s.add_argument("--hours", type=float, default=1.0)
    s.add_argument("--kinds", default="noise,n10,n10-session,sc5")
    s.add_argument("--jobs", type=int, default=14)
    a = p.parse_args()
    assert sc.STUDY, "DATA2G_SC500=1"
    dict(grid=grid, table=table, false=false)[a.cmd](a)
