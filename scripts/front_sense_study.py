"""data2g_on_air on bursts joined partway, through the streaming Receiver (sense on): today against the universal
front's energy-gated sensing (#375, receiver.Receiver.SENSE_GATE_DB). Per cell, the fraction of the burst's
time, after PRESENCE_S of it, that data2g_on_air holds; and on noise alone, the fraction it holds after
SENSE_BLIND_S. The arm was DATA2G_FRONT (run once each, the same seeds); the switch is gone (#375, after
061bd8f): check out 061bd8f or earlier for the off arm.

    python -m scripts.front_sense_study --jobs 12 --out runs/front_sense_on.json
    DATA2G_FRONT=0 python -m scripts.front_sense_study --jobs 12 --out runs/front_sense_off.json   (061bd8f or earlier)
    python -m scripts.front_sense_study --compare runs/front_sense_off.json runs/front_sense_on.json
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import json  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from data2g import codes, cpm, front, hfchannel, modem, receiver  # noqa: E402
from data2g.arq.policy import slots_for  # noqa: E402
from data2g.config import FS  # noqa: E402

KINDS = {"w": "qpsk-r1/2", "w48": "w48-qpsk-r1/2", "n10": "n10-qpsk-r1/2", "c16r25": "c16r25"}
SNRS = (-12, -9, -6, -3, 0, 6)
CHANNELS = ("awgn", "mpp", "nvis-d", "hilat-m")
CUT_S, BURST_S, LEAD_S, TAIL_S = 3.0, 7.0, 8.0, 4.0  # joined CUT_S in; BURST_S of it heard; noise around


def burst(kind, rng):
    if kind in cpm.GRIDS:
        g = cpm.GRIDS[kind]
        return cpm.bandpass(g, cpm.tones(g, rng.integers(0, g.m, int((CUT_S + BURST_S) * g.baud) + 1)))
    spec = modem.SUBMODES[KINDS[kind]]
    return modem.modulate([rng.bytes(codes.payload_bytes(spec)) for _ in range(slots_for(spec, 14.0))], spec)


def trial(args):
    kind, ch, snr, seed = args
    rng = np.random.default_rng(seed)
    if kind is None:  # noise alone
        y = np.random.default_rng(seed + 10_000).normal(size=int((LEAD_S + BURST_S + TAIL_S) * FS))
        lo, hi = int(receiver.Receiver.SENSE_BLIND_S * FS), len(y)
    else:
        x = burst(kind, rng)[int(CUT_S * FS):int((CUT_S + BURST_S) * FS)]
        y = np.concatenate([np.zeros(int(LEAD_S * FS)), x, np.zeros(int(TAIL_S * FS))])
        if ch != "awgn":
            y = hfchannel.fading(y, hfchannel.ITU_PRESETS.get(ch, ch), seed=seed)  # (CCIR or ITU F.1487)
        y = hfchannel.awgn(y, snr, seed=seed + 1, s_power=hfchannel.active_power(x))
        lo = int((LEAD_S + receiver.Receiver.PRESENCE_S) * FS)
        hi = int((LEAD_S + BURST_S) * FS)
    grids = tuple(cpm.GRIDS)
    rx = receiver.Receiver(modem.Accept.of(None, 16.0), cpm_grids=grids)
    rx.sense = True
    on = []
    for i in range(0, len(y), FS // 10):
        rx.feed(y[i:i + FS // 10])
        t = i + FS // 10
        if lo <= t <= hi:
            on.append(bool(rx.data2g_on_air))
    return dict(kind=kind, ch=ch, snr=snr, seed=seed, frac=float(np.mean(on)) if on else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=375)
    ap.add_argument("--noise", type=int, default=20, help="noise-only trials")
    ap.add_argument("--out", default="runs/front_sense.json")
    ap.add_argument("--compare", nargs=2, metavar="JSON")
    a = ap.parse_args()
    if a.compare:
        A, B = (json.load(open(p)) for p in a.compare)
        key = lambda r: (r["kind"], r["ch"], r["snr"])  # noqa: E731
        cells = sorted({key(r) for r in A if r["kind"]})
        print("cell                      A     B   (fraction of the burst time data2g_on_air holds)")
        for c in cells:
            fa = np.mean([r["frac"] for r in A if key(r) == c])
            fb = np.mean([r["frac"] for r in B if key(r) == c])
            print(f"{c[0]:7s} {c[1]:5s} {c[2]:+4d} dB  {fa:5.2f} {fb:5.2f}")
        na = np.mean([r["frac"] for r in A if not r["kind"]])
        nb = np.mean([r["frac"] for r in B if not r["kind"]])
        print(f"noise alone               {na:5.3f} {nb:5.3f}")
        return
    jobs = [(k, ch, snr, a.seed0 + s) for k in KINDS for ch in CHANNELS for snr in SNRS for s in range(a.seeds)]
    jobs += [(None, "awgn", 0, a.seed0 + s) for s in range(a.noise)]
    with Pool(a.jobs) as p:
        rows = p.map(trial, jobs, chunksize=1)
    print(f"front {front.ENABLED}: {len(rows)} trials")
    json.dump(rows, open(a.out, "w"))


if __name__ == "__main__":
    main()
