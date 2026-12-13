"""Where a retrain's simulation is best spent (#487): the goodput the ensemble's pick is expected to give up,
per loss-study cell.

Each session row's conditions are put to every member of a label-trained ensemble (scripts/cnp_outcome.py
--labels). The pick is the mode and size the members' mean prefers; its regret under one member is what that
member thinks its own best choice would have delivered beyond the pick, averaged over the members. High-regret
cells are where the members disagree about something that costs throughput, so where new rows can change the
pick. On the next -> front round (36 cells) regret ranked the size of the judge's move at Spearman +0.49
(p 0.002), the sign not at all; plain disagreement about the pick did not rank it (-0.13).

Goodput here is simplified: 8 * payload * data codewords * P(usable) * P(codeword) over burst + TURN_S +
(1 - P(usable)) * TIMEOUT_S. No HARQ credit, online bias, duplicated control or IR. A receiver change is not
visible to it (the members agree on the stale answer): that is scripts/retrain_triage.py's part.

    PYTHONPATH=. .venv/bin/python -m scripts.retrain_regret --members l1.npz,...,l12.npz \\
        --data session_a.csv,... --cells mpd:0,mpp:-6,hilat-d:20
"""

if __name__ == "__main__":
    from data2g import threads

    threads.limit(4)

import argparse
import sys
from collections import defaultdict

import numpy as np

CELL_DB = 2.0  # a row belongs to the nearest cell of its kind within this of the session's SNR
ROWS = 1500  # rows sampled per cell (seed 0)


def regret(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """value (members, rows, choices): each member's goodput for each choice (not allowed: negative).
    -> per row: the mean pick's regret averaged over the members, and their mean best goodput."""
    pick = value.mean(0).argmax(1)
    best = value.max(2)
    got = np.take_along_axis(value, np.broadcast_to(pick[None, :, None], (*value.shape[:2], 1)), 2)[..., 0]
    return (best - got).mean(0), best.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", required=True, help="comma-separated label-trained CNPs")
    ap.add_argument("--data", required=True, help="comma-separated session CSVs")
    ap.add_argument("--cells", required=True, help="channel:snr,... (scripts/loss_study.py's)")
    a = ap.parse_args()
    argv, sys.argv = sys.argv, sys.argv[:1]  # (cnp_outcome reads no arguments here)
    import torch

    from data2g import codes
    from data2g.arq import policy as G
    from scripts import cnp_outcome as C
    from scripts import train_outcome as T
    sys.argv = argv

    cells = defaultdict(list)
    for c in a.cells.split(","):
        k, s = c.split(":")[:2]
        cells[k].append(float(s))
    x, *_, rows, _ = T.load(a.data, energy=True)
    by = defaultdict(list)
    for i, r in enumerate(rows):
        near = min(cells.get(r["kind"], []), key=lambda t: abs(t - float(r["snr"])), default=None)
        if near is not None and abs(near - float(r["snr"])) <= CELL_DB:
            by[r["kind"], near].append(i)
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(v, min(len(v), ROWS), replace=False) for v in by.values()])
    cell = [c for c, v in by.items() for _ in range(min(len(v), ROWS))]
    xe = np.delete(x, C.SECS_COL, axis=1)[idx]
    n_m, n_s = len(T.MODES), len(G.SIZE_S)
    ncw = np.array([[G.slots_for(G.MODES[m], s) for s in G.SIZE_S] for m in T.MODES])
    secs = np.array([[G.burst_seconds(G.MODES[m], n) for n in nn] for m, nn in zip(T.MODES, ncw)])
    pay = np.array([[codes.payload_bytes(G.MODES[m]) * max(n - G.ctl_slots(G.MODES[m]), 0) for n in nn]
                    for m, nn in zip(T.MODES, ncw)])
    caps = {int(rows[i]["cap"]) for i in idx}
    ok = {c: np.array([m in {s.name for s in G.allowed(c)} for m in T.MODES]) for c in caps}
    allow = np.array([ok[int(rows[i]["cap"])] for i in idx])
    lsecs = torch.tensor(np.log2(secs), dtype=torch.float32)
    value = []
    for path in a.members.split(","):
        m = dict(np.load(path))
        assert [str(q) for q in m["modes"]] == list(T.MODES), path
        net = C.CNP(xe.shape[1], m["desc"].shape[1], m["p_mean"], m["p_std"])
        net.load_state_dict({q[2:]: torch.tensor(v) for q, v in m.items() if q.startswith("p_")})
        d = torch.tensor((m["desc"] - m["dmean"]) / m["dstd"], dtype=torch.float32)
        p = np.zeros((len(xe), n_m, n_s, 2), np.float32)
        with torch.no_grad():
            for i in range(0, len(xe), 2048):
                xb = torch.tensor(xe[i:i + 2048], dtype=torch.float32)
                z = net.enc((xb - net.mean) / net.std)[:, None].expand(-1, n_m, -1)
                for j in range(n_s):
                    q = torch.cat([z, d[None].expand(len(xb), -1, -1), lsecs[None, :, j, None].expand(len(xb), -1, 1)], -1)
                    p[i:i + 2048, :, j] = torch.sigmoid(net.head(q)).numpy()
        pu, pc = p[..., 0], p[..., 1]
        v = 8 * pay * pu * pc / (secs + G.TURN_S + (1 - pu) * G.TIMEOUT_S)
        value.append(np.where(allow[:, :, None], v, -1.0).reshape(len(xe), -1))
    reg, best = regret(np.array(value))
    cell = np.array([f"{k}:{s:g}" for k, s in cell])
    print(f"{'cell':14s} {'rows':>5s} {'best bps':>8s} {'regret':>7s} {'regret %':>8s}")
    tab = sorted(((100 * reg[cell == c].mean() / best[cell == c].mean(), c) for c in set(cell)), reverse=True)
    for pct, c in tab:
        s = cell == c
        print(f"{c:14s} {s.sum():5d} {best[s].mean():8.0f} {reg[s].mean():7.1f} {pct:8.2f}")
    missing = [f"{k}:{s:g}" for k, v in cells.items() for s in v if (k, s) not in by]
    if missing:
        print("no rows:", ",".join(missing))


if __name__ == "__main__":
    main()
