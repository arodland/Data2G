"""FM sessions on movable bands against today's ladder before protocol 7 (f55 and f108), paired seeds: whole ARQ sessions on the real modem, bulk,
scripts/fm_session_study.py's 26 cells or radio pairs drawn at random. The "today" arm runs only at commit 1b03835, which has both ladders; its rows
(runs/fm_moved/*-today.csv) serve any later "moved" arm on the same seeds (--only moved).

Today's arm is told what it cannot know: the radio's path and NARROW or WIDE, right for the pair. The moved arm is told nothing: WIDE asked for. In
the 26 cells both radios are alike; --pairs draws them apart, each with its own corners (fm_band_study's), and the operator's level up to 6 dB low or 2
high. Today's then gets the best of its set-ups for the sender, tried on the same seed.

    python scripts/fm_moved_study.py cells --seeds 6 | pairs --pairs 40
"""

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["DATA2G_PROFILE"] = "fm"

import argparse
import csv
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
OUT = ROOT / "runs" / "fm_moved"
HORIZON = 120.0
ODDS: list = []
COLS = ("arm", "tx", "rx", "cond", "cnr", "seed", "setup", "bps", "bursts", "lost", "timeouts")


def session(tx, rx, cond, cnr, seed, path, cap, level_db=0.0, phase=0.0):
    import linksim as L
    import phy_session as PS

    import data2g
    from data2g import modem

    assert ROOT in Path(data2g.__file__).resolve().parents
    assert path == "mic" and cap or hasattr(modem, "TX_PATH"), "the today arm: at commit 1b03835"
    modem.TX_PATH = path
    name, mhz = (cond.split("@") + ["146"])[:2]
    at = (lambda t: 6.0 + 24.0 * abs(1.0 - 2.0 * ((max(t, 0.0) / HORIZON + phase) % 1.0))) if cnr == "ramp" else float(cnr)  # 30 dB to 6 and back
    ch = PS.FmSessionChannel(name, tx, at, seed=seed, horizon=HORIZON, carrier_mhz=float(mhz), rx_radio=rx, level_db=level_db)
    from data2g.arq.policy import GearShifter

    was = GearShifter.outcome

    def outcome(self, submode, decoded, sent, usable=None):  # predicted against read, for the odds' calibration
        if (p := self.predicted.get(submode)) and submode.startswith("fm-") and sent:
            ODDS.append((submode, round(p[1], 3), decoded, sent, int(self.fading())))
        return was(self, submode, decoded, sent, usable)

    GearShifter.outcome = outcome
    try:
        r = L.run(L.make_policy("shift"), L.make_policy("shift"), None, [("a", 10_000_000, None, 0.0)], seed=seed, horizon=HORIZON, phy=PS.RealPhy(ch), cap=cap)
    finally:
        GearShifter.outcome = was
    return round(8 * r["delivered"] / HORIZON), r["bursts"], r["lost_sync"], r["timeouts"]


def cell(args):
    arm, radio, cond, cnr, seed = args
    moved = arm == "moved"
    got = session(radio, radio, cond, cnr, seed, "mic" if moved else radio, 2 if moved or radio == "flat" else 1, phase=float(np.random.default_rng(seed).random()))
    if os.environ.get("FM_MOVED_ODDS"):
        with open(OUT / f"odds-{arm}-{os.getpid()}.csv", "a") as fh:
            fh.writelines(",".join(map(str, (radio, cond, cnr, *q))) + "\n" for q in ODDS)
    ODDS.clear()
    return (arm, radio, radio, cond, cnr, seed, "", *got)


def pair(args):
    import fm_adapt_study as A
    from data2g import fmchannel as F

    arm, seed = args
    rng = np.random.default_rng([677, seed])
    names = [str(rng.choice(A.RADIOS)) for _ in range(2)]
    tx, rx = (replace(F.RADIOS[n], audio_lo_hz=rng.uniform(200, 550) if n.startswith("mic") else 10.0,
                      audio_hi_hz=rng.uniform(2500, 3400) if n.startswith("mic") else rng.uniform(3800, 7000)) for n in names)
    cond, cnr, level = str(rng.choice(A.CONDS)), round(float(rng.uniform(10, 32)), 1), round(float(rng.uniform(-6, 2)), 1)
    setups = [("mic", 2)] if arm == "moved" else [("mic", 1), ("flat", 1), ("flat", 2)]
    got = max((session(tx, rx, cond, cnr, 30_000 + seed, *s, level_db=level), f"{s[0]}/{s[1]}") for s in setups)
    return (arm, *names, cond, cnr, seed, got[1], *got[0])


def arm(a):
    import fm_session_study as S

    jobs = ([(a.arm, r, c, q, s) for r, c, q in S.scenarios() if not a.conds or c in a.conds for s in range(a.first, a.first + a.seeds)] if a.what == "cells" else
            [(a.arm, s) for s in range(a.first, a.first + a.pairs)])
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{a.out}-{a.arm}.csv").open("w", newline="") as fh, ProcessPoolExecutor(a.workers) as ex:
        w = csv.writer(fh)
        w.writerow(COLS)
        for row in ex.map(cell if a.what == "cells" else pair, jobs):
            w.writerow(row)
            fh.flush()


def report(a):
    got = {}
    for n in ("today", "moved"):
        for r in csv.DictReader((OUT / f"{a.out}-{n}.csv").open()):
            key = (r["tx"], r["rx"], r["cond"], r["cnr"]) if a.what == "cells" else (r["seed"],)
            got.setdefault(key, {}).setdefault(n, {})[r["seed"]] = r
    both = lambda q: np.array([[float(q["today"][s]["bps"]), float(q["moved"][s]["bps"])] for s in q["today"] if s in q.get("moved", {})])  # noqa: E731
    if a.what == "cells":
        print("| radio | path | CNR | today, bps | moved | change | +-SE | lost sync, timeouts: today / moved |\n|---|---|---|---:|---:|---:|---:|---|")
        logs = []
        for k, q in got.items():
            v = both(q)
            d = v[:, 1] - v[:, 0]
            t = [[sum(int(r[c]) for r in q[n].values()) for c in ("lost", "timeouts")] for n in ("today", "moved")]
            logs.append(v[:, 1].mean() / max(v[:, 0].mean(), 1))
            print(f"| {k[0]} | {k[2]} | {k[3]} | {v[:, 0].mean():.0f} | {v[:, 1].mean():.0f} | {100 * (logs[-1] - 1):+.0f}% | {100 * d.std(ddof=1) / len(d) ** 0.5 / max(v[:, 0].mean(), 1):.0f}% | {t[0][0]}, {t[0][1]} / {t[1][0]}, {t[1][1]} |")
        print(f"\nmean change over {len(logs)} cells {100 * (np.mean(logs) - 1):+.1f}%; worst {100 * (min(logs) - 1):+.0f}%")
        return
    rows = [(q["today"], q["moved"]) for q in got.values() if "moved" in q]
    rows = [(next(iter(x.values())), next(iter(y.values()))) for x, y in rows]
    for name, pick in (("all", lambda r: True), ("both flat", lambda r: r["tx"].startswith("flat") and r["rx"].startswith("flat")),
                       ("a mic radio somewhere", lambda r: r["tx"].startswith("mic") or r["rx"].startswith("mic")), ("static", lambda r: r["cond"] == "static"),
                       ("flutter", lambda r: r["cond"] == "flutter"), ("mobile", lambda r: r["cond"] == "mobile-rural"), ("CNR under 16", lambda r: float(r["cnr"]) < 16)):
        v = np.array([(float(x["bps"]), float(y["bps"])) for x, y in rows if pick(x)])
        if len(v):
            d = v[:, 1] - v[:, 0]
            print(f"{name:22} n {len(v):3}: today's best {v[:, 0].mean():6.0f}, moved {v[:, 1].mean():6.0f} ({100 * d.mean() / v[:, 0].mean():+.0f} +- {100 * d.std() / len(v) ** 0.5 / v[:, 0].mean():.0f}%), "
                  f"under 90% of today's {np.mean(v[:, 1] < 0.9 * v[:, 0]):.2f}")
    for x, y in sorted(rows, key=lambda q: float(q[1]["bps"]) - float(q[0]["bps"]))[:8]:
        print(f"  {x['tx']}>{x['rx']} {x['cond']} {x['cnr']} seed {x['seed']}: today {x['bps']} ({x['setup']}), moved {y['bps']}, lost {y['lost']}, timeouts {y['timeouts']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cells", "pairs"])
    ap.add_argument("--arm", choices=["today", "moved"])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--pairs", type=int, default=40)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--only", choices=["today", "moved"], help="this arm again, the other's rows as they are")
    ap.add_argument("--conds", nargs="+", default=[])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    a.out = a.out or a.what
    if a.arm:
        return arm(a)
    if not a.report:
        for n in [a.only] if a.only else ("today", "moved"):  # a process each: the switch is read at import
            env = {**os.environ, "DATA2G_MOVABLE": "1" if n == "moved" else "0"}
            subprocess.run([sys.executable, __file__, a.what, "--arm", n, "--out", a.out, "--seeds", str(a.seeds), "--pairs", str(a.pairs), "--first", str(a.first), "--workers", str(a.workers), *(["--conds", *a.conds] if a.conds else [])],
                           env=env, check=True)
    report(a)


if __name__ == "__main__":
    main()
