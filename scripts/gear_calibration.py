"""Does a path read the same through each kind of burst? One path, one moment, one peak power, a burst of each of MODES: what
the gear shifter takes from it (snr_est at the burst's peak, spread_est, delay_est_ms, the MI features) and what it would then
ask for. A reading that depends on the mode sent makes the shifter change gear because the gear changed.

    DATA2G_PEP_REF_DB=5 .venv/bin/python tools/with_native.py --skip gear scripts/gear_calibration.py --out runs/gear/cal.csv
    .venv/bin/python scripts/gear_calibration.py table runs/gear/cal.csv
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import csv
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data2g import codes
from data2g import interference as INTF
from data2g.arq import phy as PHY
from data2g.arq import policy as G
from data2g.arq import predictor as P
from data2g.arq.burst import Slot, TxBurst, ctl_mask, data_mask
from data2g.arq.modes import MODES

sys.path.insert(0, str(Path(__file__).parent))
import phy_session as PS  # noqa: E402

SENT = ("w48-16qam-r1/2", "w48-qpsk-r1/2", "w48-64l-r2/3", "qpsk-r1/3", "ack-4f", "n10-16qam-r1/2", "sc24-4-r1/6", "sc24-4-r1/2",
        "sc24-16-r2/3", "sc24-64-r3/4", "sc5-4-r1/3", "sc5-16-r2/3", "fsk32r62-r1/2", "fsk16r25-r1/2")
REF = SENT[0]  # what the others are compared with
SECONDS = 4.0
MEAS = ["snr_est", "spread_est", "delay_est_ms"] + [f"mi_{c}" for c in P.CONSTS]
CELLS = ",".join([f"{c}:{s}" for c in ("awgn", "mpg", "mpp", "mpd", "nvis-d") for s in (-6, 0, 6, 12, 18, 24)]
                 + [f"{c}:{s}:{i}" for c in ("awgn", "mpp") for s in (6, 18) for i in ("carriers", "edge", "mid", "imp")])


def one(args):
    chan, snr, intf, seed = args
    spec = INTF.PRESETS[intf or "clean"]
    ch = PS.ContinuousChannel(chan, snr, seed, 60.0, interference=(spec, spec))
    phy, t0, rows = PS.RealPhy(ch), 5.0 + seed % 20, []
    phy.noise.feed(1, t0)
    for name in SENT:
        s = MODES[name]
        rng = np.random.default_rng(seed)
        n = 1 if name == "ack-4f" else G.slots_for(s, SECONDS / (G.CPM_SIZE_SCALE if G.is_cpm(s) else 1))
        pay = lambda i: rng.bytes(codes.payload_bytes(PHY.ctl_spec(s) if i == 0 else s))  # noqa: E731
        b = TxBurst(name, [Slot(ctl_mask(0, 0, 5) if i == 0 else data_mask(0, i, 5), 0, pay(i)) for i in range(n)], 0, 2)
        ch.rng = np.random.default_rng([seed, 1])  # every mode's noise starts alike
        r = phy.hear(PHY.tx_audio(b), t0, 1)
        row = dict(channel=chan + (f"/{intf}" if intf else ""), snr=snr, seed=seed, mode=name)
        if r is not None and r["spec"].name == name:
            m = dict(PHY.measure(r), noise=phy.noise.profile[1].snapshot())
            sh = G.GearShifter(use_cpm=True)
            sh.single = True
            e = phy.burst_energy_db(b, m["snr_est"])
            sh.observe(m, name, t0)
            sh.observe_energy(e, t0)
            rec, hint, reply = sh.recommend(G.StationView(cap=2))
            row.update({k: round(float(sh.measured[k]), 4) for k in MEAS}, energy=round(e, 2),
                       pep=round(m["snr_est"] + G.pep_db(name), 2), rec=G.decode(rec), hint=hint, reply=G.decode(reply))
        rows.append(row)
    sent = {}  # what each reading asked for, sent a turnaround later over the same path: once per (mode, size)
    for row in rows:
        if "rec" in row:
            k = row["rec"], row["hint"]
            row["bps"] = sent[k] = sent[k] if k in sent else round(tried(phy, *k, t0 + SECONDS + 2 * G.TURN_S, seed), 1)
    return rows


def tried(phy, name, hint, t0, seed):
    """Payload bit/s over the turn for a first transmission of `name`, its size as asked: 0 if its control is lost."""
    s, rng = MODES[name], np.random.default_rng([seed, 2])
    n = G.slots_for(s, G.SIZE_S[hint])
    b = TxBurst(name, [Slot(ctl_mask(0, 0, 5) if i == 0 else data_mask(0, i, 5), 0,
                            rng.bytes(codes.payload_bytes(PHY.ctl_spec(s) if i == 0 else s))) for i in range(n)], 0, 2)
    phy.ch.rng = np.random.default_rng([seed, 3])
    x = PHY.tx_audio(b)
    r = phy.hear(x, t0, 1)
    if r is None or r["spec"].name != name or r["n_cw"] != n:
        return 0.0
    rx = PHY.ModemRx(r, {})
    ok = [rx.decode(i, q.mask_id, 0, None) == q.payload for i, q in enumerate(b.slots)]
    return ok[0] * sum(ok[1:]) * 8 * codes.payload_bytes(s) / (len(x) / PS.FS + 2 * G.TURN_S + 1.0)  # (1 s: a reply)


def table(path):
    """Per cell and mode: median difference from REF's reading of the same path, and how often what is asked for differs."""
    got = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r["pep"]:
            got[r["channel"], float(r["snr"]), r["seed"]][r["mode"]] = r
    cells = defaultdict(list)
    for (c, s, _), by in got.items():
        cells[c, s].append(by)
    for (c, s), runs in sorted(cells.items()):
        print(f"\n{c} {s:+.0f} (PEP {s + 5:+.0f})  mode: n | reads PEP | less REF: PEP dB, sd | mi16 | mi256 | energy | spread (REF) | delay (REF) | asks REF's mode, family")
        for m in SENT:
            v = [(b[m], b.get(REF)) for b in runs if m in b]
            if len(v) < 5:
                continue
            p = [(a, b) for a, b in v if b]
            d = lambda k: np.array([float(a[k]) - float(b[k]) for a, b in p]) if p else np.array([np.nan])  # noqa: E731
            med = lambda k, i: np.median([float(x[i][k]) for x in p]) if p else np.nan  # noqa: E731
            same = np.mean([a["rec"] == b["rec"] for a, b in p]) if p else np.nan
            fam = np.mean([MODES[a["rec"]].band == MODES[b["rec"]].band for a, b in p]) if p else np.nan
            print(f"  {m:15s} {len(v):3d} | {np.median([float(a['pep']) for a, _ in v]):6.1f} | {np.median(d('pep')):+5.2f} {np.std(d('pep')):4.2f} | "
                  f"{np.median(d('mi_gray-qam16')):+.3f} | {np.median(d('mi_c256-snr26')):+.3f} | {np.median(d('energy')):+5.2f} | {med('spread_est', 0):5.2f} ({med('spread_est', 1):.2f}) | "
                  f"{med('delay_est_ms', 0):4.1f} ({med('delay_est_ms', 1):.1f}) | {same:4.0%} {fam:4.0%}")


def rates(path):
    """Per cell, what the choice made from each mode's reading delivered (bit/s, REF's reading's in the first column, the others
    less it in %), over the paths every mode was heard on."""
    got, sent = defaultdict(dict), {}
    for r in csv.DictReader(open(path)):
        sent[r["mode"]] = None
        if r["pep"]:
            got[r["channel"], float(r["snr"]), r["seed"]][r["mode"]] = float(r["bps"])
    sent = list(sent)
    full = {k: v for k, v in got.items() if len(v) == len(sent)}
    cells = sorted({k[:2] for k in full})
    print(f"{'cell':18s}{'n':>4s} {'best':>6s} " + " ".join(f"{m.replace('-r', '/')[:9]:>9s}" for m in sent))
    tot = []
    for c in cells:
        v = np.array([[by[m] for m in sent] for k, by in full.items() if k[:2] == c])
        rel = (v - v[:, :1]) / max(v[:, 0].mean(), 1)
        tot.append(rel.mean(0))
        print(f"{c[0] + format(c[1], '+.0f'):18s}{len(v):4d} {v.max(1).mean():6.0f} {v[:, 0].mean():9.0f} " + " ".join(
            f"{100 * a:+4.0f}+-{100 * b:<3.0f}" for a, b in zip(rel.mean(0)[1:], rel.std(0)[1:] / np.sqrt(len(v)))))
    print("mean over cells, %: " + "  ".join(f"{m} {100 * x:+.1f}" for m, x in zip(sent, np.mean(tot, 0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default=CELLS, help="channel:snr[:interference],...")
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=14)
    ap.add_argument("--sent", default="", help="the modes to read the path through, comma-separated (default SENT)")
    a = ap.parse_args()
    if PS.PEP_REF_DB is None:
        ap.error("set DATA2G_PEP_REF_DB=5")
    global SENT
    SENT = tuple(a.sent.split(",")) if a.sent else SENT
    jobs = [(c, float(s), "".join(i), k) for c, s, *i in (x.split(":") for x in a.cells.split(","))
            for k in range(a.seed0, a.seed0 + a.seeds)]
    for m in SENT:
        G.pep_db(m)
    with Pool(a.jobs) as pool, open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, ["channel", "snr", "seed", "mode", "pep", *MEAS, "energy", "rec", "hint", "reply", "bps"])
        w.writeheader()
        for rows in pool.imap_unordered(one, jobs):
            w.writerows(rows)
            f.flush()


if __name__ == "__main__":
    {"table": table, "rates": rates}[sys.argv[1]](sys.argv[2]) if sys.argv[1:2] in (["table"], ["rates"]) else main()
