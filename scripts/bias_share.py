"""Should what one mode's bursts teach the shifter's online bias move other modes' too? Session rows (scripts/session_data.py)
replayed in order: the installed model's logit for each data burst, a bias per mode learned as policy.GearShifter.outcome does
it, its surprise shared with other modes by a kernel, and the log loss of the next burst's prediction. Only data bursts: all one
station's (the bulk sender's), so one shifter's biases.

It predicts better and delivers no more (2027-01-01). Share 0.6 over 4 dB took 1.5% off the loss in interfered sessions, 0.2% in
the others; what the distance of the thresholds leaves (band, waveform, which is the faster) added nothing. In the shifter, 18
cells x 12 seeds x 600 s with the installed model: +0.4% on average, no cell up past 2 SE, awgn +8 with a wandering SNR -1.4 +- 0.7%.

    .venv/bin/python -m scripts.bias_share runs/outcome-data/session_data_s6a.csv,...
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import csv
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from data2g.arq import policy as G
from data2g.arq import predictor as P
from data2g.arq.modes import MODES, is_cpm, is_single

from . import train_outcome as T

CAP = 6.0
NEVER_DB = 40.0  # a threshold the ladder never reached, as a number (scripts/cnp_outcome.py's)
TH = {m: np.minimum(v, NEVER_DB) for m, v in G.MODE_THRESHOLDS.items()}
WAVE = {m: "cpm" if is_cpm(MODES[m]) else "sc" if is_single(MODES[m]) else "ofdm" for m in T.MODES}


def logits(x, mode):
    """The installed model's two logits for each row's own mode."""
    mdl = P.outcome_model()
    out = []
    for i in range(0, len(x), 4000):
        xs, ms = x[i:i + 4000], mode[i:i + 4000]
        secs = xs[:, mdl.secs_col].astype(np.float32)
        h = ((np.delete(xs, mdl.secs_col, axis=1) - mdl.p["mean"]) / mdl.p["std"]).astype(np.float32)
        for k in (0, 2, 4):
            h = np.tanh(h @ mdl.p[f"enc.{k}.weight"].T + mdl.p[f"enc.{k}.bias"])
        q = np.concatenate([h, mdl.desc[ms].astype(np.float32), secs[:, None]], -1)
        for k in (0, 2, 4):
            q = q @ mdl.p[f"head.{k}.weight"].T + mdl.p[f"head.{k}.bias"]
            q = np.tanh(q) if k < 4 else q
        out.append(q)
    return np.concatenate(out).astype(float)


def read(path):
    """-> sessions, each [(mode, usable, sent, ok, logit_burst, logit_cw, explored, kind, t)] in order."""
    x, mode, bok, ds, dk, rows, _ = T.load(path, energy=True)
    assert tuple(P.outcome_model().modes) == tuple(T.MODES)
    keep = ds > 0
    idx = np.flatnonzero(keep)
    z = logits(x[idx], mode[idx])
    ses = defaultdict(list)
    for j, i in enumerate(idx):
        r = rows[i]
        ses[path, r["seed"]].append((T.MODES[mode[i]], bok[i], ds[i], dk[i], z[j, 0], z[j, 1], r["explored"] == "1",
                                     r["kind"] + ("/i" if r["intf"] else "")))
    return list(ses.values())


def kernel(a, b, share, width, cross):
    """How much of a's surprise b takes: 1 itself, else `share` falling off with the difference of their thresholds (dB, over
    `width`; the mean over the four channels), times `cross` between waveforms."""
    if a == b:
        return 1.0
    if a not in TH or b not in TH:
        return 0.0
    return share * np.exp(-np.mean(np.abs(TH[a] - TH[b])) / width) * (1 if WAVE[a] == WAVE[b] else cross)


sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))  # noqa: E731


def replay(ses, arms, chunk=250):
    """-> (arms, rows, 2): each data burst's loss, of its usability and of its codewords (0 where it was not usable), rows in
    the sessions' order; and (rows,): whether its mode had been sent before in the session."""
    names = sorted({r[0] for s in ses for r in s})
    K = np.array([[[kernel(a, b, *arm[1:]) for b in names] for a in names] for arm in arms], np.float32)
    step = np.array([a[0] for a in arms], np.float32)[:, None]
    ix = {m: i for i, m in enumerate(names)}
    out, seen = [], []
    for c in range(0, len(ses), chunk):
        part = ses[c:c + chunk]
        L, S = max(map(len, part)), len(part)
        m, v, on = np.zeros((L, S), int), np.zeros((5, L, S), np.float32), np.zeros((L, S), bool)
        for j, s in enumerate(part):
            m[:len(s), j], on[:len(s), j] = [ix[r[0]] for r in s], True
            v[:, :len(s), j] = np.array([r[1:6] for r in s]).T
        u, n, k, zb, zc = v
        f = k / np.maximum(n, 1)
        bb, bc = (np.zeros((len(arms), S, len(names)), np.float32) for _ in range(2))
        was, loss, sn, js = np.zeros((S, len(names)), bool), np.zeros((len(arms), L, S, 2), np.float32), np.zeros((L, S), bool), np.arange(S)
        for t in range(L):
            i = m[t]
            p, q = sig(zb[t] + bb[:, js, i]), sig(zc[t] + bc[:, js, i])
            loss[:, t, :, 0] = -np.log(np.clip(np.where(u[t] > 0, p, 1 - p), 1e-6, 1))
            loss[:, t, :, 1] = -(f[t] * np.log(np.maximum(q, 1e-6)) + (1 - f[t]) * np.log(np.maximum(1 - q, 1e-6))) * u[t]
            sn[t], was[js, i] = was[js, i], was[js, i] | on[t]
            g = K[:, i]  # (arms, S, modes)
            bb = np.clip(bb + g * (step * (u[t] - p) * on[t])[..., None], -CAP, CAP)
            bc = np.clip(bc + g * (step * (f[t] - q) * on[t] * u[t])[..., None], -CAP, CAP)
        for j, s in enumerate(part):
            out.append(loss[:, :len(s), j])
            seen.append(sn[:len(s), j])
    return np.concatenate(out, 1), np.concatenate(seen)


def sessions(paths):
    with Pool(min(12, len(paths))) as pool:
        return [s for part in pool.map(read, paths) for s in part]


def report(ses, arms, titles=None):
    loss, seen = replay(ses, arms)
    at = np.r_[0, np.cumsum([len(s) for s in ses])[:-1]]
    ex = np.array([r[6] for s in ses for r in s])
    tot = loss.sum(-1)
    print("step share width cross | loss a burst: usable, codewords | less today's (1 0 1 0), +-se over sessions | explored bursts | mode not sent before")
    base = tot[arms.index((1, 0, 1, 0))]
    for a, r, l in zip(arms, tot, loss):
        d = np.add.reduceat(r - base, at)
        print("%4.1f %4.2f %4.1f %4.1f | %.4f %.4f | %+.4f +- %.4f | %+.4f | %+.4f" % (
            *a, *l.mean(0), d.sum() / len(r), d.std() * np.sqrt(len(d)) / len(r), (r - base)[ex].mean(), (r - base)[~seen].mean()))
    return loss, seen


def main():
    ses = sessions(sys.argv[1].split(","))
    print(len(ses), "sessions", sum(map(len, ses)), "data bursts")
    arms = [(0, 0, 1, 0), (1, 0, 1, 0), (0.5, 0, 1, 0), (1.5, 0, 1, 0)] + [
        (1.0, sh, w, c) for sh in (0.3, 0.6, 1.0) for w in (1.5, 3, 8) for c in (0, 1)]
    report(ses, arms)


if __name__ == "__main__":
    main()
