"""cpm.fast_spread (#427): spread_est on CPM past what the energies resolve, from receive's complex bins Z,
against the reading without Z (SPREAD_MAX_HZ there) on the same audio. Genie lock, a burst of control and
N_DATA data codewords, two equal Rayleigh paths (hfchannel), PEP-free SNR (awgn against the burst's power).
Per cell: the new reading's median and 10/90% points, and the share of bursts whose reading changed.

    python -m scripts.cpm_fast_spread --seeds 60 --jobs 12
"""
from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from data2g import codes, cpm, front, hfchannel  # noqa: E402

MODES = ["fsk32r62-r2/3", "fsk8r50-r1/3", "fsk16r25-r1/2"]
CHANNELS = [("awgn", None, 0.0), ("0.5 Hz / 2 ms", 0.5, 2.0), ("2 Hz / 4 ms", 2.0, 4.0), ("5 Hz / 7 ms", 5.0, 7.0),
            ("10 Hz / 7 ms", 10.0, 7.0), ("15 Hz / 7 ms", 15.0, 7.0), ("20 Hz / 7 ms", 20.0, 7.0),
            ("30 Hz / 7 ms", 30.0, 7.0), ("45 Hz / 7 ms", 45.0, 7.0)]
SNRS = [-10.0, 0.0, 10.0, 20.0]
N_DATA = 2


def one(args):
    mode, ch, snr, seed = args
    name, dop, delay = ch
    spec = cpm.SPECS[mode]
    g, ctl = cpm.GRIDS[spec.grid], cpm.CTL[spec.grid]
    rng = np.random.default_rng([seed, MODES.index(mode), CHANNELS.index(ch), int(snr) + 100])
    coded = [codes.encode(ctl, rng.bytes(codes.payload_bytes(ctl)), index=0)]
    coded += [codes.encode(spec, rng.bytes(codes.payload_bytes(spec)), index=i + 1) for i in range(N_DATA)]
    x = np.concatenate([np.zeros(2000), cpm.modulate(spec, coded, False), np.zeros(2000)])
    p = hfchannel.active_power(x)
    if dop is not None:
        x = hfchannel.fading(x, hfchannel.FadingPreset("p", dop, delay), seed=seed)
    y = hfchannel.awgn(x, snr, seed=seed + 1, s_power=p)
    lock = dict(spec=spec, n_data=N_DATA, dup=False, start=2000 + front.cpm_lead(g.name), cfo=0.0, band=g.name)
    r = cpm.receive(y, lock)
    old = float(cpm.measure(g, r["E"], len(r["E"]))["spread_est"])
    new = float(cpm.measure(g, r["E"], len(r["E"]), r.get("Z"))["spread_est"])
    return mode, name, snr, old, new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--modes", nargs="+", default=MODES)
    a = ap.parse_args()
    jobs = [(m, c, s, k) for m in a.modes for c in CHANNELS for s in SNRS for k in range(a.seeds)]
    with Pool(a.jobs) as pool:
        out = pool.map(one, jobs, chunksize=4)
    for m in a.modes:
        print(m)
        for c in CHANNELS:
            cells = []
            for s in SNRS:
                v = [(o, n) for mm, cc, ss, o, n in out if mm == m and cc == c[0] and ss == s]
                o, n = np.array(v).T
                cells.append(f"{s:+3.0f} dB {np.median(n):4.1f} [{np.quantile(n, .1):4.1f},{np.quantile(n, .9):4.1f}]"
                             f" old {np.median(o):4.1f} chg {np.mean(o != n):.2f}")
            print(f"  {c[0]:14s} " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
