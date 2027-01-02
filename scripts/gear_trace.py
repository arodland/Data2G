"""What the gear shifter leaves on the table: whole sessions (scripts/phy_session.py), then, at the moment of every data burst,
each of CANDS through the same fading and interference. Per cell, the bit/s over the turns (first transmissions only) of
  chose     what the shifter asked for
  static    the one mode that would have been best over the whole session
  last      the mode that was best a turn ago
  best      the best of each turn: nobody can know it
so `static` and `last` over `chose` is what a better shifter could have had.

    DATA2G_PEP_REF_DB=5 DATA2G_SINGLE_CARRIER=1 .venv/bin/python tools/with_native.py scripts/gear_trace.py --out runs/gear/trace.jsonl
    .venv/bin/python scripts/gear_trace.py report runs/gear/trace.jsonl
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data2g import codes
from data2g import interference as INTF
from data2g.arq import phy as PHY
from data2g.arq import policy as G
from data2g.arq.burst import Slot, TxBurst, ctl_mask, data_mask
from data2g.arq.modes import MODES

sys.path.insert(0, str(Path(__file__).parent))
import linksim as L  # noqa: E402
import loss_study as LS  # noqa: E402
import phy_session as PS  # noqa: E402

CANDS = ("fsk16r25-r1/2", "fsk32r62-r1/2", "n10-qpsk-r1/3", "sc5-16-r2/3", "qpsk-r1/3", "sc24-4-r1/6", "sc24-4-r1/3", "sc24-4-r1/2",
         "sc24-8-r1/2", "sc24-8-r2/3", "sc24-16-r2/3", "sc24-32-r3/4", "sc24-64-r3/4", "sc24-64-r5/6", "sc24-256-r3/4")
REPLY_S = 1.0
CELLS = "mpg:0,mpg:8,mpg:16,awgn:10:slow,mpp:10:slow,mpp:10,mpg:10:edge,mpg:10:mid,mpg:10:carriers,mpg:10:imp"


class TracePhy(LS.AuditPhy):
    """AuditPhy, noting what the receiving shifter knew and expected of each data burst."""

    def __init__(self, ch, pols):
        super().__init__(ch, [], {})
        self.pols, self.trace = pols, []

    def send(self, burst, t0):
        rx, n = self.pols[1 - (burst.slots[0].mask_id[1] & 1)], len(self.rows)
        k = burst.submode
        knew = dict(t=round(t0, 2), mode=k, n=len(burst.slots), pred=list(rx.predicted.get(k, ())), heard=rx.heard,
                    bias=[rx.bias_burst.get(k, 0.0), rx.bias.get(k, 0.0)],
                    asked=rx.log[-1][0] if rx.log else None,
                    snr=None if rx.measured is None else rx.measured["snr_est"])
        res = super().send(burst, t0)
        if len(self.rows) > n:
            r = self.rows[-1]
            self.trace.append(dict(knew, kind=r["kind"], who=burst.slots[0].mask_id[1] & 1, outcome=r["outcome"], sent=r["data_sent"],
                                   ok=r["data_ok"], dup=r.get("dup", 0), snr_now=r.get("snr_est")))
        return res


def bps(phy, name, t0, seed, n=None):
    """Payload bit/s over the turn of a first transmission of `name` at t0, n slots or the longest class."""
    s, rng = MODES[name], np.random.default_rng([seed, 2])
    n = n or G.slots_for(s, G.SIZE_S[-1])
    b = TxBurst(name, [Slot(ctl_mask(0, 0, 5) if i == 0 else data_mask(0, i, 5), 0,
                            rng.bytes(codes.payload_bytes(PHY.ctl_spec(s) if i == 0 else s))) for i in range(n)], 0, 2)
    phy.ch.rng = np.random.default_rng([seed, int(t0 * 100)])
    x = PHY.tx_audio(b)
    r = PS.RealPhy.hear(phy, x, t0, 1)
    if r is None or r["spec"].name != name or r["n_cw"] != n:
        return 0.0
    rx = PHY.ModemRx(r, {})
    ok = [rx.decode(i, q.mask_id, 0, None) == q.payload for i, q in enumerate(b.slots)]
    return round(float(ok[0] * sum(ok[1:]) * 8 * codes.payload_bytes(s) / (len(x) / PS.FS + 2 * G.TURN_S + REPLY_S)), 1)


def one(args):
    chan, snr, intf, seed, horizon, oracle = args
    spec = INTF.PRESETS.get(intf or "clean", INTF.Spec())
    wander = dict(wander_db=LS.SLOW_DB, wander_tau=LS.SLOW_TAU_S, wander_shared=True) if intf == "slow" else {}
    ch = PS.ContinuousChannel(chan, snr, seed, horizon + 20, interference=(spec, spec), **wander)
    pols = [L.make_policy("shift+cpm") for _ in range(2)]
    phy = TracePhy(ch, pols)
    steps = [("a", *st[1:]) for st in L.WORKLOADS["bulk"](random.Random(seed + 7))]
    res = L.run(*pols, None, steps, seed=seed, horizon=horizon, phy=phy, cap=2)
    for r in phy.trace if oracle else ():
        if r["kind"] == "data" and r["who"] == 0:
            r["could"] = {m: bps(phy, m, r["t"], seed) for m in CANDS}
            r["could"][r["mode"]] = bps(phy, r["mode"], r["t"], seed, r["n"])
    return dict(cell=f"{chan}{snr:+.0f}" + (f"/{intf}" if intf else ""), seed=seed, bps=res["delivered"] * 8 / horizon,
                timeouts=res["timeouts"] if "timeouts" in res else None, trace=phy.trace)


def report(path):
    cells = defaultdict(list)
    for s in map(json.loads, open(path)):
        cells[s["cell"]].append(s)
    print(f"{'cell':18s}{'n':>3s}{'session':>8s} |{'chose':>6s}{'static':>7s}{'last':>6s}{'best':>6s} | lost bursts, cw decoded of usable, switches/turn, "
          "up/down family changes | chosen")
    for c, ss in cells.items():
        v, lost, cw, sw, fam, modes = [], [], [], [], [], Counter()
        for s in ss:
            d = [r for r in s["trace"] if r["kind"] == "data" and r["who"] == 0]
            if len(d) < 4:
                continue
            m = [r["mode"] for r in d]
            modes.update(m)
            sw.append(np.mean([a != b for a, b in zip(m, m[1:])]))
            fam.append(np.mean([MODES[a].band != MODES[b].band for a, b in zip(m, m[1:])]))
            lost.append(np.mean([r["outcome"] != "ok" for r in d]))
            u = [r for r in d if r["outcome"] == "ok" and r["sent"]]
            cw.append(sum(r["ok"] for r in u) / max(sum(r["sent"] for r in u), 1))
            if "could" in d[0]:
                t = np.array([[r["could"][k] for k in CANDS] for r in d])
                own = np.array([r["could"][r["mode"]] for r in d])
                v.append((own[1:].mean(), t[1:].mean(0).max(), t[np.arange(1, len(t)), t[:-1].argmax(1)].mean(), np.maximum(t.max(1), own)[1:].mean()))
        w = np.mean(v, 0) if v else [np.nan] * 4
        print(f"{c:18s}{len(ss):3d}{np.mean([s['bps'] for s in ss]):8.0f} |" + "".join(f"{x:{k}.0f}" for x, k in zip(w, (6, 7, 6, 6))) +
              f" | {np.mean(lost):4.0%} {np.mean(cw):5.0%} {np.mean(sw):5.2f} {np.mean(fam):5.2f} | " +
              " ".join(f"{k}:{n}" for k, n in modes.most_common(7)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default=CELLS)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=70000)
    ap.add_argument("--horizon", type=float, default=300.0)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--no-oracle", action="store_true")
    a = ap.parse_args()
    if PS.PEP_REF_DB is None:
        ap.error("set DATA2G_PEP_REF_DB=5")
    jobs = [(c, float(s), "".join(i), k, a.horizon, not a.no_oracle) for k in range(a.seed0, a.seed0 + a.seeds)
            for c, s, *i in (x.split(":") for x in a.cells.split(","))]
    with Pool(a.jobs) as pool, open(a.out, "w") as f:
        for s in pool.imap_unordered(one, jobs):
            f.write(json.dumps(s, default=float) + "\n")
            f.flush()


if __name__ == "__main__":
    report(sys.argv[2]) if sys.argv[1:2] == ["report"] else main()
