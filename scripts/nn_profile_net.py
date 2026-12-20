"""A small per-burst net that only says where the echoes are (study code): from the scattered pilots' products by carrier
distance (nn_ladder.profile's statistic) to the delay profile, for the classical LMMSE (nn_ladder.echo's filter) to use.
Its cost is one small MLP per burst; the filter's is the LMMSE's. w48 only.

    python -m scripts.nn_profile_net gen --out runs/pnet/train --bursts 30000 --seed0 53000000
    python -m scripts.nn_profile_net train --data runs/pnet/train --out runs/pnet/net.pt
    python -m scripts.nn_profile_net judge --net runs/pnet/net.pt --seeds 40

Target: the profile that best fits the true channel's own carrier correlation (from nn_ladder.truth's a), on the same
delay grid as echo()'s: TAU samples from the receiver's first path.
"""

import argparse
import json
import pickle
from multiprocessing import Pool

from scripts import nn_ladder as L  # (caps the threads: first)

import numpy as np

from data2g import modem
from data2g.config import CLIP, FS, NCP
from data2g.waveform import ofdm
from scripts import nn_mix_data as X
from scripts import nn_rx_data as D

TAU = np.arange(-8, NCP + 25)  # samples from the receiver's first path: echo()'s window, room for a long echo
NC = 48


def stats(o_sym, o_k, o_val, w_k, spread):
    """profile()'s products by carrier distance, normalized: (2 NC - 1,) complex, c[0] = 1."""
    num, den = np.zeros(NC, complex), np.zeros(NC)
    for i in range(len(o_sym)):
        j = np.flatnonzero((np.abs(o_sym - o_sym[i]) <= L.S) & (o_k <= o_k[i]))
        j = j[j != i]
        w = L.equalizer._doppler_corr((o_sym[i] - o_sym[j]) * L.TSYM, spread) * w_k[o_k[i]] * w_k[o_k[j]]
        np.add.at(num, o_k[i] - o_k[j], w * o_val[i] * o_val[j].conj())
        np.add.at(den, o_k[i] - o_k[j], w * np.abs(w))
    c = num / np.maximum(den, 1e-12)
    return c / max(abs(c[0]), 1e-12)


def nnls_profile(c, bb):
    """Non-negative powers on TAU (from 0) fitting c (by carrier distance 0..NC-1)."""
    from scipy.optimize import nnls

    E = np.exp(-2j * np.pi * np.outer(np.arange(NC) * (bb[1] - bb[0]), TAU) / FS)
    q, _ = nnls(np.concatenate([E.real, E.imag]), np.concatenate([c.real, c.imag]))
    return q / max(q.sum(), 1e-12)


def inputs(r, args):
    """(features, the profile from nnls on them, receiver's first path) of a burst."""
    spec, b = r["spec"], ofdm.band(r["spec"].band)
    o_sym, o_k, o_kind, o_val = args[:4]
    gain = modem.ClipConsts(*(spec.clip or CLIP[spec.band])).gain
    raw, sc = o_val * gain, o_kind == 0
    pk = np.bincount(o_k[sc], np.abs(raw[sc]) ** 2, NC) / np.maximum(np.bincount(o_k[sc], minlength=NC), 1)
    hot = np.where(pk / np.median(pk) > 3.0, pk / np.median(pk), 1.0)
    first = r["support"][0]
    sp = float(r["est"]["filter_spread_hz"])
    # the products, rotated so the receiver's first path sits at delay 0
    c = stats(o_sym[sc], o_k[sc], raw[sc], 1 / hot, sp) * np.exp(2j * np.pi * np.arange(NC) * (b.bb[1] - b.bb[0]) * first / FS)
    e = r["est"]
    snr = 10 * np.log10(max(float(e["p_sig"]) / max(float(e["n0"]), 1e-12), 1e-3))
    f = np.concatenate([c.real, c.imag, [snr / 20, np.log(sp)]]).astype(np.float32)
    return f, nnls_profile(c, b.bb), first


def target(a, first, bb):
    """The true channel's profile on TAU: its carrier correlation fitted as nnls_profile fits the pilots'."""
    c = np.array([np.mean(np.sum(a[:, k:] * a[:, :NC - k].conj(), 0)) for k in range(NC)])
    c = c / max(abs(c[0]), 1e-12) * np.exp(2j * np.pi * np.arange(NC) * (bb[1] - bb[0]) * first / FS)
    return nnls_profile(c, bb)


def draw_mix(rng):
    """Training channels: nn_rx_data's random draw (two-path, general multipath, four-ray), and nn_mix_data's late echoes."""
    w48 = X.modes(("w48",))
    u = rng.random()
    if u < 0.35:
        return X.draw_late(rng, w48)
    d = (D.random_draw_general if u < 0.7 else D.random_draw)(rng, w48)
    return d


def gen_one(a):
    d, seed = a
    if d.paths not in (2, 9):  # (truth() needs the path list: nn_ladder's channel)
        p = [[0.0, 0.0, d.doppler, 0.0], [d.delay, 0.0, d.doppler, 0.0]] if d.doppler else [[0.0, 0.0, 0.0, 0.0]]
        d = D.Draw(**{**d.__dict__, "paths": 9, "rays": "P:" + json.dumps(p), "taps": "gaussian"})
    elif d.paths == 2:
        p = [[0.0, 0.0, d.doppler, 0.0], [d.delay, 0.0, d.doppler, 0.0]] if d.doppler else [[0.0, 0.0, 0.0, 0.0]]
        d = D.Draw(**{**d.__dict__, "paths": 9, "rays": "P:" + json.dumps(p)})
    g = D.one((d, seed))
    if g["sync_fail"]:
        return None
    spec, sent, _, _, r = D.burst(d, seed)
    g.update(r=r, shift=d.cfo - r["cfo"])
    _, _, a, _ = L.truth(g, d.rays, seed, len(r["_audio"]), r["p0"])
    _, args = L.receive(r["_audio"], r)
    f, q_nnls, first = inputs(r, args)
    return f, target(a, first, ofdm.band(spec.band).bb), q_nnls


def gen(a):
    jobs = [(draw_mix(np.random.default_rng([a.seed0 + i, 7])), (a.seed0 + i) * 2) for i in range(a.bursts)]
    with Pool(a.workers) as pool:
        res = [x for x in pool.imap_unordered(gen_one, jobs, chunksize=8) if x is not None]
    import os
    os.makedirs(a.out, exist_ok=True)
    np.savez(f"{a.out}/set.npz", f=np.stack([x[0] for x in res]), q=np.stack([x[1] for x in res]), nnls=np.stack([x[2] for x in res]))
    print(f"{a.out}: {len(res)} bursts")


def model(n_in, hidden=256):
    import torch.nn as nn

    return nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, len(TAU)))


def train(a):
    import torch

    torch.manual_seed(0)
    torch.set_num_threads(4)
    z = np.load(f"{a.data}/set.npz")
    f, q, qn = (torch.tensor(z[k]) for k in ("f", "q", "nnls"))
    n = len(f)
    va = torch.arange(n) % 10 == 0
    net = model(f.shape[1])
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    kl = lambda p, logq: (p * (torch.log(p + 1e-6) - logq)).sum(1).mean()  # noqa: E731
    for ep in range(a.epochs):
        perm = torch.randperm(n)[~va[torch.randperm(n)]] if False else torch.nonzero(~va)[:, 0][torch.randperm(int((~va).sum()))]
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]
            loss = kl(q[j].float(), torch.log_softmax(net(f[j]), 1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % 10 == 9 or ep == a.epochs - 1:
            with torch.no_grad():
                print(f"ep {ep} val KL net {kl(q[va].float(), torch.log_softmax(net(f[va]), 1)):.4f}, nnls "
                      f"{kl(q[va].float(), torch.log(qn[va].float() * 0.99 + 0.01 / len(TAU))):.4f}", flush=True)
    torch.save(dict(state=net.state_dict(), n_in=f.shape[1]), a.out)


def predicted(net, f):
    import torch

    with torch.no_grad():
        return torch.softmax(net(torch.tensor(f)[None]), 1)[0].numpy()


NET = None


def judge_one(a):
    import torch

    global NET
    cell, seed, path = a
    if NET is None:
        ck = torch.load(path, weights_only=False)
        NET = model(ck["n_in"])
        NET.load_state_dict(ck["state"])
        NET.eval()
    got = L.arms(cell, seed, only=True)
    if got is None:
        return cell, seed, None
    g, out = got
    r = out["off"]
    b = ofdm.band(r["spec"].band)
    _, args = L.receive(g["audio"], r)
    f, q_nnls, first = inputs(r, args)
    q_net = predicted(NET, f)
    _, _, a_true, _ = L.truth(g, cell, seed, len(g["audio"]), r["p0"])
    q_true = target(a_true, first, b.bb)
    for name, q in (("nnls", q_nnls), ("net", q_net), ("true", q_true)):
        q = q + L.ECHO_FLOOR / len(TAU)
        prof = np.exp(-2j * np.pi * np.outer(TAU + first, b.bb) / FS) * np.sqrt(q)[:, None]
        out[f"echo {name}"] = L.echo(r, args, a=prof * np.sqrt(np.mean(np.abs(g["y"]) ** 2)))
    return cell, seed, L.scores(g, out)


def judge(a):
    cells = [c for c in L.CELLS if L.CELLS[c][2].startswith("w48")]
    jobs = [(c, a.seed0 + s, a.net) for s in range(a.seeds) for c in cells]
    with Pool(a.workers) as pool:
        res = [(c, s, r, 0) for c, s, r in pool.imap_unordered(judge_one, jobs)]
    pickle.dump(res, open(a.net.replace(".pt", "_judge.pkl"), "wb"))
    L.table(res, ["off", "echo nnls", "echo net", "echo true", "lite", "full"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--out", required=True)
    g.add_argument("--bursts", type=int, default=30000)
    g.add_argument("--seed0", type=int, default=53_000_000)
    g.add_argument("--workers", type=int, default=18)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=60)
    j = sub.add_parser("judge")
    j.add_argument("--net", required=True)
    j.add_argument("--seeds", type=int, default=40)
    j.add_argument("--seed0", type=int, default=32_000_000)
    j.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    {"gen": gen, "train": train, "judge": judge}[a.cmd](a)


if __name__ == "__main__":
    main()
