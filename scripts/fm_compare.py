"""One tree's FM modem and sessions, for a paired comparison of two trees (#587).

    python scripts/fm_compare.py run --tree DIR --what session|phase|chat|winlink|stream|hold --out x.csv \
        [--seeds N] [--seed0 S] [--workers W] [--python] [--only TEXT]
    python scripts/fm_compare.py report base.csv new.csv

The same driver runs every arm: data2g, its native FM module (DIR/native/build-fm,
built with DATA2G_PROFILE=fm tools/build_native.sh) and the study modules it uses
all come from DIR (asserted), and only this file is shared. DD is unbudgeted.

    session  scripts/fm_session_study.py's scenarios: bulk, 120 s, delivered bps
    phase    session's CNR ramp, started up to PHASE_S early or late by seed: the plain ramp runs on one clock in
             every seed, so a change of turn length moves every seed's decisions the same way
    chat     linksim's chat workload, CHAT ON: seconds a message takes (900 s for one never delivered)
    winlink  linksim's winlink workload: the same
    stream   single bursts through receiver.Receiver as the engine sets it up, 20 ms blocks after 1.8 s
             of open-squelch hiss: codewords lost (10% points in dB of CNR in the report)
    hold     the same receiver on idle FM audio: headers found and seconds BUSY

A trial's seed fixes its payload and channel in every arm.
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# stream: mode, radio, codewords (about 1-2 s; f55's 11 and f108's 12 share factors with their 55 and 108
# carriers, which is where #475 changes the layout), and the 10% CNR its CNR grid sits around
BURSTS = [("n10-qpsk-r1/5", "mic", 1, 0), ("n10-ack-4f", "mic", 1, 0), ("polar-k96-f8", "mic", 1, 1),
          ("qpsk-r1/2", "mic", 4, 4), ("f55-qpsk-r40", "mic", 5, 4), ("f55-64l-r67", "mic", 11, 9),
          ("f55-64l-r67", "flat", 11, 8), ("f108-qpsk-r41", "flat", 12, 4), ("f108-64l-r67", "flat", 12, 13),
          ("f108-256l-r80", "flat", 12, 21)]
CONDS = ("static", "flutter@440", "mobile-rural")
STEPS = {"static": (-4, -3, -2, -1, 0, 1, 2, 3), "flutter@440": (-3, -1, 0, 1, 2, 3, 5, 8),
         "mobile-rural": (-2, 1, 4, 7, 10, 14, 18, 24)}
CHAT_CELLS = [("mic", "static", 14), ("mic", "static", 28), ("flat", "static", 16), ("flat", "static", 32),
              ("mic", "mobile-rural", 20), ("flat", "mobile-rural", 24)]
CHAT_HORIZON_S = 900.0
HOLD = ("fm-mic", "fm-flat", "fm-mic-idle8", "fm-flat-idle8", "fm-mic-idle5", "fm-flat-idle5")
HOLD_S = 120.0
M_RADIOS = ("mic", "flat")
PHASE_S = 10.0  # about one long burst
KEYS = {"phase": ("radio", "condition", "cnr"), "session": ("radio", "condition", "cnr"), "chat": ("radio", "condition", "cnr"),
        "winlink": ("radio", "condition", "cnr"), "stream": ("mode", "radio", "condition", "cnr"), "hold": ("source",)}


def session(cell, seed):
    import fm_session_study as M

    r = M.one((*cell, seed))
    return {k: r[k] for k in ("bps", "bursts", "lost_sync", "timeouts")}


def phase(cell, seed):
    import fm_session_study as M

    plain, dt = M.ramp, float(np.random.default_rng(seed).uniform(-PHASE_S, PHASE_S))
    M.ramp = lambda t: plain(abs(t + dt))
    try:
        return session(cell, seed)
    finally:
        M.ramp = plain


def messages(workload, policy, cell, seed):
    import random

    import linksim as L
    import phy_session as PS

    from data2g import modem

    radio, cond, cnr = cell
    modem.TX_PATH = radio
    c, mhz = (cond.split("@") + ["146"])[:2]
    ch = PS.FmSessionChannel(c, radio, float(cnr), seed=seed, horizon=CHAT_HORIZON_S, carrier_mhz=float(mhz))
    steps = L.WORKLOADS[workload](random.Random(seed + 7))
    res = L.run(L.make_policy(policy), L.make_policy(policy), None, steps, seed=seed, horizon=CHAT_HORIZON_S,
                phy=PS.RealPhy(ch), cap=1 if radio == "mic" else 2, cs_s=L.CS_S)
    lat = [CHAT_HORIZON_S if d is None or w is None else d - w for w, d in zip(res["t_write"], res["t_done"])]
    return {"latency": round(float(np.mean(lat)), 3), "undelivered": sum(d is None for d in res["t_done"]),
            "messages": len(lat), "timeouts": res["timeouts"]}


def receiver():
    from data2g.arq.engine import receive_accept
    from data2g.receiver import Receiver

    return Receiver(receive_accept(), cpm_grids=())  # as engine.Engine on FM


def stream(cell, seed):
    import fm_ladder_study as L

    from data2g import config, constellation, fmchannel, modem
    from data2g.config import FS

    mode, radio, cond, cnr = cell
    n_cw = next(n for m, r, n, _ in BURSTS if (m, r) == (mode, radio))
    spec = config.SUBMODES[mode]
    os.environ["FM_BURST_FRAMES"] = str(n_cw * spec.frames_per_cw)
    sent, x = L.burst(spec, seed, radio)
    x = x[FS // 2:-(FS // 2)]
    bits = constellation.bits_per_symbol(constellation.load(spec.constellation))
    drive = L.STATION_DRIVE[radio] * (config.FM_MIC_GAIN[bits] if radio == "mic" else 1.0)
    c, mhz = (cond.split("@") + ["146"])[:2]
    lead = 2 * FS
    ch = fmchannel.FmChannel(c, radio, cnr, seed=seed, duration_s=len(x) / FS + 6, carrier_mhz=float(mhz),
                             drive_dev_hz=drive)
    ch.keyup_s = lead / FS - 0.2
    y = ch.apply(np.concatenate([np.zeros(lead), x, np.zeros(FS)]))
    rx, blk = receiver(), FS // 50
    best = found = false = 0
    for i in range(0, len(y) - blk + 1, blk):
        for kind, ev in rx.feed(y[i:i + blk]):
            if kind != "burst":
                continue
            if abs(ev["header"]["start"] - lead) > FS // 10:
                false += 1
                continue
            if ev["rx"] is None:
                continue
            found = 1
            try:
                b = modem.decode_received(ev["rx"])
            except modem.SyncError:
                continue
            best = max(best, sum(p == s and k for p, s, k in zip(b.payloads, sent, b.crc_ok)))
    return {"lost": len(sent) - best, "n": len(sent), "nosync": 1 - found, "false": false}


def hold(cell, seed):
    import mf_detect_study as D

    from data2g.config import FS

    y = D.noise_audio(cell[0], seed, HOLD_S)
    rx, blk = receiver(), FS // 50
    heads = busy = 0
    for i in range(0, len(y) - blk + 1, blk):
        heads += sum(k == "header" for k, _ in rx.feed(y[i:i + blk]))
        busy += rx.channel_busy
    return {"headers": heads, "busy_s": round(busy * blk / FS, 2), "seconds": HOLD_S}


def cells(what):
    if what == "session":
        import fm_session_study as M

        return M.scenarios()
    if what == "phase":
        return [(r, "static", "ramp") for r in M_RADIOS]
    if what in ("chat", "winlink"):
        return CHAT_CELLS
    if what == "hold":
        return [(s,) for s in HOLD]
    return [(m, r, c, k + d) for m, r, _, k in BURSTS for c in CONDS for d in STEPS[c]]


def job(args):
    what, cell, seed = args
    f = {"session": session, "phase": phase, "stream": stream, "hold": hold, "chat": lambda c, s: messages("chat", "chat", c, s),
         "winlink": lambda c, s: messages("winlink", "shift", c, s)}[what]
    return dict(zip(KEYS[what], cell)) | {"seed": seed} | f(cell, seed)


def run(a):
    tree = a.tree.resolve()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "DATA2G_THREADS"):
        os.environ[v] = "1"
    os.environ["DATA2G_PROFILE"] = "fm"
    calib = json.loads(a.predictor.read_text()) if a.predictor else None
    if calib is not None:
        # any gear study switch keeps the shifter in Python, whose constants can be set: C++ compiles its own in.
        # 1 is the switch's default, so nothing else changes
        os.environ["DATA2G_HARQ_CREDIT"] = "1"
        os.environ["DATA2G_FM_MER_OFFSET"] = str(calib["FM_MER_OFFSET_DB"])  # read once, by Python and C++
    here = Path(__file__).resolve().parent
    sys.path[:] = [str(tree), str(tree / "tests"), str(tree / "scripts")] + [p for p in sys.path if p != str(here)]
    import data2g
    from data2g.arq import phy

    assert Path(data2g.__file__).resolve().is_relative_to(tree), data2g.__file__
    phy.DD_BUDGET_S = float("inf")
    if calib is not None:
        from data2g.arq import predictor

        predictor._FM_THR = json.loads(Path(calib.pop("thresholds")).read_text())["modes"]
        for k, v in calib.items():
            assert hasattr(predictor, k), k
            setattr(predictor, k, v)
    if not a.python:
        import native_subs

        native, why = native_subs.import_native()
        assert native is not None and Path(native.__file__).resolve().is_relative_to(tree), why or native.__file__
        native_subs.apply(native_subs.build(native))
    jobs = [(a.what, c, s) for s in range(a.seed0, a.seed0 + a.seeds) for c in cells(a.what)
            if a.only in "|".join(map(str, c))]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fh, ProcessPoolExecutor(a.workers) as ex:
        w = None
        for row in ex.map(job, jobs):
            if w is None:
                w = csv.DictWriter(fh, list(row))
                w.writeheader()
            w.writerow(row)
            fh.flush()
    print(f"{a.what} {tree.name}: {len(jobs)} rows", flush=True)


def load(p):
    with p.open() as fh:
        return list(csv.DictReader(fh))


def report(a):
    A, B = load(a.base), load(a.new)
    val = next(c for c in ("bps", "latency", "lost", "busy_s") if c in A[0])
    what = {"bps": "session", "latency": "chat", "lost": "stream", "busy_s": "hold"}[val]
    if what == "hold":
        for s in dict.fromkeys(r["source"] for r in A):
            print(f"{s:16}", " | ".join(f"headers {sum(int(r['headers']) for r in X if r['source'] == s)}, busy "
                                        f"{sum(float(r['busy_s']) for r in X if r['source'] == s):.1f} s of "
                                        f"{sum(float(r['seconds']) for r in X if r['source'] == s):.0f}" for X in (A, B)))
        return
    rng = np.random.default_rng(0)
    if what == "stream":
        # each trial's failure rate integrated over the CNR grid: two shifted curves differ by the shift
        def areas(X):
            d = defaultdict(dict)
            for r in X:
                d[r["mode"], r["radio"], r["condition"], int(r["seed"])][float(r["cnr"])] = int(r["lost"]) / int(r["n"])
            return {k: np.trapezoid([v[c] for c in sorted(v)], sorted(v)) for k, v in d.items()}

        aa, bb = areas(A), areas(B)
        print("dB of CNR, new against base (positive: worse) +- SE; codewords lost; not acquired; false bursts")
        for c in dict.fromkeys(k[:3] for k in aa):
            d = np.array([bb[k] - aa[k] for k in aa if k[:3] == c])
            tot = [[sum(int(r[f]) for r in X if (r["mode"], r["radio"], r["condition"]) == c)
                    for f in ("lost", "nosync", "false")] for X in (A, B)]
            print(f"{c[0]:16}{c[1]:5}{c[2]:13} {d.mean():+.2f} +- {d.std(ddof=1) / len(d) ** .5:.2f}   "
                  f"lost {tot[0][0]} -> {tot[1][0]}, nosync {tot[0][1]} -> {tot[1][1]}, false {tot[0][2]} -> {tot[1][2]}")
        return
    ka = {(r["radio"], r["condition"], r["cnr"], int(r["seed"])): float(r[val]) for r in A}
    kb = {(r["radio"], r["condition"], r["cnr"], int(r["seed"])): float(r[val]) for r in B}
    assert ka.keys() == kb.keys()
    logs = []
    print(f"{val}: base, new, difference +- SE, higher/lower seeds")
    for c in dict.fromkeys(k[:3] for k in ka):
        s = [k for k in ka if k[:3] == c]
        x, y = np.array([ka[k] for k in s]), np.array([kb[k] for k in s])
        d = y - x
        logs.append(y.mean() / x.mean() - 1)
        print(f"{c[0]:5}{c[1]:13}{c[2]:>5} {x.mean():9.1f} {y.mean():9.1f} {d.mean():+8.1f} +- {d.std(ddof=1) / len(d) ** .5:6.1f} "
              f"({logs[-1]:+6.1%})  {int((d > 0).sum())}/{int((d < 0).sum())}")
    print(f"mean over cells {np.mean(logs):+.1%}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tree", type=Path, required=True)
    r.add_argument("--what", choices=KEYS, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--seeds", type=int, default=12)
    r.add_argument("--seed0", type=int, default=58700)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--python", action="store_true", help="no native substitution")
    r.add_argument("--predictor", type=Path, help="JSON: thresholds (a mode_thresholds.json), FM_MER_OFFSET_DB and any "
                   "other arq.predictor FM_* constant to run with, the shifter in Python")
    r.add_argument("--only", default="", help="cells whose fields, joined by |, contain this")
    p = sub.add_parser("report")
    p.add_argument("base", type=Path)
    p.add_argument("new", type=Path)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
