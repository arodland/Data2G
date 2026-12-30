"""Single-carrier bursts found without their front (docs/single-carrier-study.md, #609): the opening word, its repeat
NU + HDR symbols on, and the header between, against the front's lock on the same burst, fade and noise.

    python -m scripts.single_carrier_frontless sweep out.csv [--seeds 860000:200] [--channels ...] [--snr ...]
    python -m scripts.single_carrier_frontless false [--hours 1]      # false locks on noise, OFDM and single-carrier data
    python -m scripts.single_carrier_frontless table out.csv
"""

if __name__ == "__main__":
    from data2g import threads

    threads.limit(1)

import argparse
import csv
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

os.environ.setdefault("DATA2G_SINGLE_CARRIER", "1")
from data2g import codes, config, front, hfchannel, modem  # noqa: E402
from data2g import singlecarrier as sc  # noqa: E402
from data2g.config import FS  # noqa: E402

BAND = sc.BANDS["s24"]
HOP = 2000  # receiver.Receiver's: a search hop's starts


def trial(job) -> list:
    mode, n_cw, chan, snr, seed = job
    spec, rng = sc.MODES[mode], np.random.default_rng(seed)
    x = sc.modulate([rng.bytes(codes.payload_bytes(spec)) for _ in range(n_cw)], spec) / sc.full_level(spec)
    nf = front.ofdm_samples()
    lead = int(rng.integers(3000, 5000))
    true_cfo = float(rng.uniform(-60, 60))
    bare = x.copy()
    bare[:nf] = 0
    noise = rng.normal(scale=np.sqrt(0.25 * FS / config.SNR_REF_BW_HZ / 10 ** (snr / 10)), size=len(x) + lead + 4000)
    out = []
    for sent in (x, bare):  # (the fades are drawn from the seed: both see the same)
        y = hfchannel.apply_channel(np.pad(sent, (lead, 4000)), snr_db=None, freq_offset_hz=true_cfo,
                                    fading_preset=None if chan == "awgn" else hfchannel.ITU_PRESETS.get(chan, chan), seed=seed)
        out.append(y[:len(noise)] + noise[:len(y)])
    want = lead + nf + BAND.samples(sc.SPAN)
    right = lambda g: int(g is not None and g[0].name == mode and g[1] == n_cw and abs(g[2] - want) < 0.008 * FS)  # noqa: E731
    hits = [h for h in front.scan(out[0], 0, lead + nf) if h.kind == "ofdm" and h.index == BAND.front]
    a = None
    if hits:
        lk = sc.lock(out[0], max(hits, key=lambda h: h.lam), np.inf)
        a = None if lk is None else (lk["spec"], lk["n_cw"], lk["at"], lk["score"])
    w, y = None, out[1]
    prior = true_cfo + float(rng.normal(0, 2))  # the peer's last CFO: 2 Hz off
    for lo in range(0, lead + nf + BAND.samples(BAND.copy) + HOP, HOP):  # as a stream searches, past the header's second copy
        w = w or sc.find_words(y[: lo + HOP + sc.words_end(BAND)], lo, lo + HOP, prior, BAND, np.inf)
    words = (w["spec"], w["n_cw"], w["at"], w["score"]) if w else None
    return [mode, n_cw, chan, snr, seed, right(a), right(words), int(words is not None and not right(words))]


COLS = "mode n_cw channel snr seed front words wrong".split()


def sweep(a):
    s0, n = map(int, a.seeds.split(":"))
    from data2g.arq import policy

    # "+0": dB over the mode's own 10% point there (nvis-d: mpd's), PEP
    limit = lambda m, c: policy.pep_db(m) + policy.MODE_THRESHOLDS[m][("awgn", "mpg", "mpp", "mpd").index("mpd" if c == "nvis-d" else c)]  # noqa: E731
    jobs = [(m, int(n_cw), c, float(s) + (limit(m, c) if s[0] == "+" else 0), k) for m in a.modes.split(",") for n_cw in a.codewords.split(",") for c in a.channels.split(",") for s in a.snr.split(",")
            for k in range(s0, s0 + n)]
    with Pool(a.jobs) as pool, open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in pool.imap_unordered(trial, jobs, chunksize=8):
            w.writerow(r)


def table(a):
    g = defaultdict(list)
    for r in csv.DictReader(open(a.out)):
        g[r["mode"], int(r["n_cw"]), r["channel"], float(r["snr"])].append([int(r[k]) for k in ("front", "words", "wrong")])
    print("missed %, with the front / by the words; locks on something else")
    for k in sorted(g):
        v = np.array(g[k])
        print(f"{k[0]:14s} x{k[1]:<3d}{k[2]:8s} {k[3]:5g} dB  {100 * (1 - v[:, 0].mean()):5.1f} / {100 * (1 - v[:, 1].mean()):5.1f}   {v[:, 2].sum()}")


def false_one(job) -> list:
    kind, seed, seconds = job
    rng = np.random.default_rng(seed)
    y = rng.normal(size=int(seconds * FS)) * 0.1
    if kind != "noise":  # bursts end to end at 30 dB, in a flat channel
        at = 0
        names = [m for m in (sc.MODES if kind == "single" else modem.SUBMODES)
                 if (m.startswith("sc24") if kind == "single" else modem.SUBMODES[m].sync_band in ("w", "w48", "n10"))]
        while at < len(y):
            m = names[rng.integers(len(names))]
            s = sc.MODES.get(m) or modem.SUBMODES[m]
            x = modem.modulate([rng.bytes(codes.payload_bytes(s)) for _ in range(int(rng.integers(2, 12)))], s if m in sc.MODES else m)
            if kind == "single":  # what follows its own header: a burst already past
                x = x[front.ofdm_samples() + BAND.samples(sc.SPAN + 2 * sc.NU + sc.HDR + 8):]
            x = x[:len(y) - at]
            y[at:at + len(x)] += 3 * x / np.std(x)
            at += len(x) + int(rng.integers(0, 4000))
    got = [sc.find_words(y[: lo + HOP + sc.words_end(BAND)][max(0, lo - HOP):], min(lo, HOP), min(lo, HOP) + HOP, 0.0, BAND, np.inf)
           for lo in range(0, len(y) - 8000, HOP)]
    return kind, len(got), [(g["spec"].name, g["n_cw"], round(g["score"], 2)) for g in got if g]


def false(a):
    """Locks, by find_words' own gates, where no burst starts."""
    jobs = [(k, 870000 + i, 60.0) for k in a.kinds.split(",") for i in range(int(a.hours * 60))]
    n, locks = defaultdict(int), defaultdict(list)
    with Pool(a.jobs) as pool:
        for k, hops, got in pool.imap_unordered(false_one, jobs):
            n[k] += hops
            locks[k] += got
    for k in n:
        print(f"{k}: {len(locks[k])} locks in {n[k] * HOP / FS / 3600:.2f} h", locks[k][:8], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("out")
    s.add_argument("--modes", default="sc24-4-r1/12")
    s.add_argument("--channels", default="awgn,mpg,mpp,mpd,nvis-d")
    s.add_argument("--snr", default="-8,-6,-4,-2,0,3,6")
    s.add_argument("--seeds", default="860000:200")
    s.add_argument("--jobs", type=int, default=14)
    s.add_argument("--codewords", default="1")
    t = sub.add_parser("table")
    t.add_argument("out")
    f = sub.add_parser("false")
    f.add_argument("--hours", type=float, default=0.25)
    f.add_argument("--kinds", default="noise,ofdm,single")
    f.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    sys.exit(globals()[a.cmd](a))
