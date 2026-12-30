"""What becomes of a single-carrier burst whose opening the search without a front misses, by what its header's second copy looks
like (singlecarrier.HEAD2): the same payload, path and noise in each arm, searched hop by hop to the burst's end as a stream is.

    DATA2G_SC500=1 python -m scripts.single_carrier_copy OUT.csv [--seeds 994000:100] [--what plain,cut] [--bands s24,s5]
    python -m scripts.single_carrier_copy --table OUT.csv

plain: the burst as sent. cut: its first 0.3 s never heard (the receiving station still turning round).
SNRs are dB PEP about the mode's own 10% point there. Columns: how the lock ended (right: from the opening, second: taken to
start at the second copy, back: from the second copy to the right start, other, none) and codewords decoded.
"""

from data2g import threads

threads.limit(1)

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from data2g import codes, config, front, hfchannel, modem  # noqa: E402
from data2g import singlecarrier as sc  # noqa: E402
from data2g.config import FS  # noqa: E402

HOP = 2000  # receiver.Receiver's
ARMS = (0, 1, 2)
# mode: codewords (3 to 5 s), and its 10% points on awgn, mpg, mpp, mpd, dB PEP: sc5 docs/single-carrier-500hz-study.md, sc24 the
# ARQ's thresholds (arq.policy.MODE_THRESHOLDS) + peak
MODES = {"sc5-4-r1/2": (5, (-4.4, 3.2, -1.6, -1.6)), "sc5-8-r2/3": (5, (1.5, 10.0, 5.3, 5.3)), "sc5-16-r3/4": (5, (6.4, 16.2, 11.1, 11.5)),
         "sc24-4-r1/2": (8, None), "sc24-8-r2/3": (12, None), "sc24-16-r3/4": (14, None)}
CHANNELS = ("awgn", "mpg", "mpp", "mpd")


def trial(job) -> list:
    mode, chan, off, what, seed = job
    spec, (n_cw, near) = sc.MODES[mode], MODES[mode]
    band = spec.air
    if near is None:
        from data2g.arq import policy

        near = [t + policy.pep_db(mode) for t in (*policy.MODE_THRESHOLDS[mode], policy.MODE_THRESHOLDS[mode][-1])][:4]
    snr = near[CHANNELS.index(chan)] + off
    rows = []
    for arm in ARMS:
        sc.HEAD2 = arm
        rng = np.random.default_rng(seed)
        data = [rng.bytes(codes.payload_bytes(spec)) for _ in range(n_cw)]
        x = sc.modulate(data, spec) / sc.full_level(spec)
        nf, lead = front.ofdm_samples(), int(rng.integers(3000, 5000))
        x[:nf + (int(0.3 * FS) if what == "cut" else 0)] = 0
        cfo = float(rng.uniform(-60, 60))
        noise = rng.normal(scale=np.sqrt(0.25 * FS / config.SNR_REF_BW_HZ / 10 ** (snr / 10)), size=len(x) + lead + 4000)
        prior = cfo + float(rng.normal(0, 2))
        y = hfchannel.apply_channel(np.pad(x, (lead, 4000)), snr_db=None, freq_offset_hz=cfo,
                                    fading_preset=None if chan == "awgn" else chan, seed=seed)
        y = y[:len(noise)] + noise[:len(y)]
        want = lead + nf + band.samples(band.span)
        w, lo = None, 0
        while w is None and lo < len(y) - HOP:
            w = sc.find_words(y[:lo + HOP + sc.words_end(band)], lo, lo + HOP, prior, band, np.inf)
            lo += HOP
        how, ok = "none", 0
        if w:
            second = band.samples(band.nu + band.hdr + band.copy_at * (band.nu + band.nd))
            same = w["spec"].name == mode and w["n_cw"] == n_cw
            miss = w["at"] - want
            how = ("other" if not same else ("back" if lo > want + second - HOP else "right") if abs(miss) < 0.008 * FS
                   else "second" if abs(miss - second) < 0.008 * FS else "other")
            if how == "back":  # (from "second" nothing decodes: its codewords are looked for a second late)
                b = modem.decode_received(dict(w, audio=y, preamble_start=w["start"]))
                ok = sum(p in data for p in b.payloads if p is not None)
            elif how == "right":
                ok = -1  # (the same in every arm: not decoded)
        rows.append([mode, chan, off, what, seed, arm, how, ok, n_cw])
    return rows


COLS = "mode channel off what seed arm how ok n".split()


def table(path) -> None:
    g = defaultdict(list)
    for r in csv.DictReader(open(path)):
        g[r["mode"][:4].rstrip("-"), r["what"], float(r["off"]), int(r["arm"])].append(r)
    print("band what dB arm | bursts | " + " | ".join(("right", "second", "back", "other", "none")) + " | codewords decoded of the bursts not locked at the opening")
    for k in sorted(g):
        v, n = g[k], Counter(r["how"] for r in g[k])
        late = [r for r in v if r["how"] != "right"]
        print(*k, "|", len(v), "|", " | ".join(str(n[h]) for h in ("right", "second", "back", "other", "none")), "|",
              f"{sum(max(0, int(r['ok'])) for r in late)} of {sum(int(r['n']) for r in late)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--table", action="store_true")
    p.add_argument("--seeds", default="994000:100")
    p.add_argument("--what", default="plain,cut")
    p.add_argument("--bands", default="s24,s5")
    p.add_argument("--channels", default=",".join(CHANNELS))
    p.add_argument("--off", default="-3,0,4")
    p.add_argument("--jobs", type=int, default=14)
    a = p.parse_args()
    if a.table:
        sys.exit(table(a.out))
    s0, n = map(int, a.seeds.split(":"))
    jobs = [(m, c, float(o), w, k) for m in MODES if sc.MODES[m].band in a.bands.split(",") for c in a.channels.split(",")
            for o in a.off.split(",") for w in a.what.split(",") for k in range(s0, s0 + n)]
    np.random.default_rng(0).shuffle(jobs)
    jobs = [(str(m), str(c), float(o), str(w), int(k)) for m, c, o, w, k in jobs]
    with Pool(a.jobs) as pool, open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for rows in pool.imap_unordered(trial, jobs):
            w.writerows(rows)
    table(a.out)
