"""Training bursts for the channel families the neural estimators lacked (scripts/nn_ladder.py found them), in
nn_rx_data's format: python -m scripts.nn_mix_data --family late --out runs/mix/late0 --bursts 30000 --seed0 50000000

- late: a main path and 1-4 weak echoes (12-30 dB down, 0.3-4.5 ms after it, each its own spread and a small shift),
  on strong signals (12-35 dB) and every w/w48 LDPC mode: the on-air 160 m paths (nn_interpret_maps' delay profiles).
- widefast: w/w48 modes, 2-3 paths, 3-15 Hz (round 3: the wideband fast fading round 2 gave a little back on).
- narrow: n10 and n4 modes on two-path Watterson channels with fast fading (2-15 Hz, 0-6 ms), SNR 0-25 dB.
"""

import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

from scripts import nn_ladder as L  # (caps the threads, and gives nn_rx_data the path-list channel)

import numpy as np

from data2g.config import SUBMODES
from scripts import nn_rx_data as D


def modes(bands):
    return [k for k, s in SUBMODES.items() if getattr(s, "band", None) in bands and s.code == "ldpc"]


def draw_late(rng, ms) -> D.Draw:
    n = int(rng.integers(1, 5))
    paths = [[0.0, 0.0, float(np.exp(rng.uniform(np.log(0.05), np.log(3.0)))), 0.0]]
    for _ in range(n):
        paths.append([float(rng.uniform(0.3, 4.5)), float(rng.uniform(-30, -12)),
                      float(np.exp(rng.uniform(np.log(0.05), np.log(3.0)))), float(rng.uniform(-0.5, 0.5))])
    mode = str(rng.choice(ms))
    return D.Draw(mode=mode, n_cw=D.n_cw_draw(rng, mode), snr=float(rng.uniform(12, 35)), doppler=max(q[2] for q in paths),
                  delay=max(q[0] for q in paths), cfo=float(rng.uniform(-60, 60)), ppm=0.0, taps="gaussian", paths=9,
                  rays="P:" + json.dumps(paths))


def draw_narrow(rng, ms) -> D.Draw:
    sp, dl = float(np.exp(rng.uniform(np.log(2.0), np.log(15.0)))), float(rng.uniform(0, 6))
    paths = [[0.0, 0.0, sp, 0.0], [dl, float(rng.uniform(-6, 0)), sp, 0.0]]
    mode = str(rng.choice(ms))
    return D.Draw(mode=mode, n_cw=D.n_cw_draw(rng, mode), snr=float(rng.uniform(0, 25)), doppler=sp, delay=dl,
                  cfo=float(rng.uniform(-60, 60)), ppm=0.0, taps="gaussian", paths=9, rays="P:" + json.dumps(paths))


def draw_widefast(rng, ms) -> D.Draw:
    """w/w48 modes on 2-3 path channels with fast fading (3-15 Hz), delays to 7.5 ms: the cells the round-2 fine-tune
    gave a little back on (lowlat-d, nvis-d, hilat-m)."""
    sp = float(np.exp(rng.uniform(np.log(3.0), np.log(15.0))))
    n = int(rng.integers(2, 4))
    dl = sorted(float(v) for v in rng.uniform(0.3, 7.5, n - 1))
    paths = [[0.0, 0.0, sp, 0.0]] + [[d, float(rng.uniform(-8, 0)), sp * float(np.exp(rng.uniform(-0.4, 0.4))),
                                      float(rng.uniform(-1, 1))] for d in dl]
    mode = str(rng.choice(ms))
    return D.Draw(mode=mode, n_cw=D.n_cw_draw(rng, mode), snr=float(rng.uniform(0, 25)), doppler=sp, delay=dl[-1],
                  cfo=float(rng.uniform(-60, 60)), ppm=0.0, taps="gaussian", paths=9, rays="P:" + json.dumps(paths))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("late", "narrow", "widefast", "cell"), required=True)
    ap.add_argument("--cell", help="--family cell: nn_ladder's cell of this name, seeds varying (judging sets)")
    ap.add_argument("--genie", action="store_true", help="keep the true channel (nn_rx_train's validation needs it)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bursts", type=int, default=1000)
    ap.add_argument("--seed0", type=int, default=50_000_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-secs", type=float, default=12.0, help="as nn_rx_data --max-secs (the long-burst sets used 12)")
    a = ap.parse_args()
    D.MAX_SECS = a.max_secs
    ms = modes(("n10", "n4") if a.family == "narrow" else ("w", "w48"))
    fn = {"late": draw_late, "narrow": draw_narrow, "widefast": draw_widefast, "cell": lambda rng, ms: L.draw(a.cell, int(rng.integers(1, 5)))}[a.family]
    jobs = [(fn(np.random.default_rng([a.seed0 + i, 7]), ms), (a.seed0 + i) * 2) for i in range(a.bursts)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers, initializer=D._init, initargs=(a.max_secs, not a.genie)) as pool:
        res = pool.map(D.one, jobs, chunksize=4)
    for r in res:  # (as nn_rx_data: what nn_rx_train reads)
        for k in ("y_clean", "xd", "x_clean"):
            r.pop(k, None)
    with open(out / "bursts.pkl", "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    ok = sum(not r["sync_fail"] for r in res)
    print(f"{out}: {ok}/{len(res)} received; max replay err {max(r.get('replay_err', 0) for r in res):.2e}")


if __name__ == "__main__":
    main()
