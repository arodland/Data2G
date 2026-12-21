"""One burst a case, seen inside (study code, with scripts/nn_interpret.py): channel maps of each arm and its errors,
and the arms' effective filters: how the estimate at a cell moves with each received cell, as a response over delay
and Doppler (what the filter lets through of a path at that delay and shift; 1 is all of it).

The nets' derivative is the total one: through their own inputs and through the LMMSE's estimate that they are given,
its weights, and the burst's scale and error figures, held still. Needs torch (CPU).

    python -m scripts.nn_interpret_maps --out runs/maps.pkl [--sounding REC.wav CALL BURST]
"""

import argparse
import os
import pickle

from scripts import nn_interpret as I  # (caps the threads: first)

import numpy as np
import torch
import torch.nn.functional as F

from data2g import codes, constellation, modem, neural
from data2g.config import CLIP, FS, SUBMODES
from data2g.waveform import ofdm

S, TSYM = I.S, I.TSYM
CASES = ("hilat-m", "lowlat-d", "mpd", "mpp", "mpp carrier", "awgn")
TAU, NU = np.arange(-24, 73, 1.0), np.arange(-24, 24.5, 1.0)  # samples from the first path, Hz


def linear(args, fn, gain, n_obs) -> np.ndarray:
    """The receiver's final estimator call as a matrix: (frames * S * nc, observations)."""
    a = list(args)
    cols = []
    for j in range(n_obs):
        a[3] = np.zeros(n_obs, complex)
        a[3][j] = 1
        cols.append(fn(*a)[0].reshape(-1))
    return np.stack(cols, 1) * gain


def conv(x, w, name, d=(1, 1)):
    k = torch.tensor(w[name + ".weight"], dtype=torch.float64).permute(3, 2, 0, 1)
    p = (k.shape[2] // 2 * d[0], k.shape[3] // 2 * d[1])
    return F.conv2d(x, k, torch.tensor(w[name + ".bias"], dtype=torch.float64), padding=p, dilation=d)


def net(f, setting):
    """data2g.neural's nets in torch, (rows, carriers, features) -> (rows, carriers, 3)."""
    w, x = neural.weights(setting), f.permute(2, 0, 1)[None]
    if setting == "full":
        x = conv(x, w, "inp")
        for i in range(sum(k.endswith("c1.bias") for k in w)):
            y = x
            for n in "12":
                q = f"blocks.{i}.n{n}"
                y = F.group_norm(y, neural.GROUPS, torch.tensor(w[q + ".weight"], dtype=torch.float64),
                                 torch.tensor(w[q + ".bias"], dtype=torch.float64), 1e-5)
                y = conv(F.gelu(y), w, f"blocks.{i}.c{n}")
            x = x + y
        return conv(x, w, "out")[0].permute(1, 2, 0)
    R, K = f.shape[:2]
    x = F.pixel_unshuffle(F.pad(x, (0, -K % 2, 0, -R % 2)), 2)
    x = conv(x, w, "inp")
    for i, d in enumerate(neural.DILATION):
        if f"p.{i}.0.bias" in w:
            m, n = x.mean(3), x.shape[2]
            c = torch.cat([torch.zeros_like(m[..., :1]), m.cumsum(2)], 2)
            a, b = (torch.arange(n) - neural.CONTEXT).clamp(min=0), (torch.arange(n) + neural.CONTEXT + 1).clamp(max=n)
            m = ((c[..., b] - c[..., a]) / (b - a))[..., None]
            x = x + conv(F.relu(conv(m, w, f"p.{i}.0")), w, f"p.{i}.2")
        x = x + conv(F.relu(conv(F.relu(x), w, f"a.{i}", d)), w, f"b.{i}")
    return F.pixel_shuffle(conv(x, w, "out"), 2)[0, :, :R, :K].permute(1, 2, 0)


def limited(z):
    return z * (neural.LIMIT / z.abs().clamp(min=neural.LIMIT))


def responses(g, r, audio, setting, M, obs, x, targets):
    """Weights (targets, rows, carriers) of the channel estimate on each cell's own y / x. M: linear()'s, or None for
    the LMMSE alone (setting "off")."""
    G = neural.grids(r, audio)
    T, nc = G["y"].shape
    y = torch.tensor(G["y"].astype(complex), requires_grad=True)
    o_sym, o_k, scale = obs
    ls = y / torch.tensor(np.where(x == 0, 1, x))
    frames = [f for f in range((T - 1) // S) if f != r["kc"]]
    use = np.flatnonzero((o_sym >= 0) & (o_sym == np.round(o_sym)))
    v = ls[o_sym[use].astype(int), o_k[use]] * torch.tensor(scale[use])
    h_flat = torch.tensor(M[:, use]) @ v
    h0 = G["h"].astype(complex).copy()
    part = torch.zeros((T, nc), dtype=torch.complex128)
    rows = torch.tensor(np.concatenate([f * S + np.arange(S) for f in frames]))
    part = part.index_put((rows,), h_flat.reshape(-1, nc))
    dat = torch.tensor(G["kind"] == 0)
    h = torch.where(dat, torch.tensor(h0) + part - part.detach(), torch.zeros_like(part))  # (value the receiver's)
    if setting == "off":
        out = h
    else:
        f0, s = neural.features({k: v_ for k, v_ in G.items()}, float(r["est"]["n0"]))
        pil = torch.tensor(G["kind"] == 1)
        ll = torch.where(pil, ls, torch.zeros_like(ls))
        z = [limited(v_ * s) for v_ in (y, ll, h)]
        f = torch.stack([q for c in z for q in (c.real, c.imag)], -1)
        f = torch.cat([f, torch.tensor(f0[..., 6:], dtype=torch.float64)], -1)
        if setting == "lite":
            pts = torch.tensor(constellation.load(r["spec"].constellation).astype(complex))
            var = torch.tensor((G["var"] + G["mse"]).astype(float)).clamp(min=1e-9)
            p = torch.softmax(-(y[..., None] - h[..., None] * pts).abs() ** 2 / var[..., None], -1)
            xp = torch.tensor(G["x"].astype(complex))
            m = torch.where(dat, (p * pts).sum(-1), xp)
            e = torch.where(dat, (p * pts.abs() ** 2).sum(-1), xp.abs() ** 2)
            pull = limited((m.conj() * y - e * h) * s)
            f = torch.cat([f, torch.stack([pull.real, pull.imag, e, m.abs() ** 2 / e.clamp(min=1e-6)], -1)], -1)
        o = net(f, setting)
        out = h + torch.complex(o[..., 0], o[..., 1]) / s
        want = neural.estimate(r, audio, setting)[0]
        got = neural._sending_order(out.detach().numpy(), r)
        assert np.abs(got - want).max() < 2e-2 * np.abs(want).max(), (setting, np.abs(got - want).max(), np.abs(want).max())
    W = np.zeros((len(targets), T, nc), complex)
    for i, (t, k) in enumerate(targets):
        a, = torch.autograd.grad(out[t, k].real, y, retain_graph=True)
        b, = torch.autograd.grad(out[t, k].imag, y, retain_graph=True)
        a, b = a.numpy(), b.numpy()  # grad of a real L by complex y: dL/dRe + i dL/dIm
        W[i] = 0.5 * ((a.real + b.imag) + 1j * (b.real - a.imag)) * x
    return W


def to_delay_doppler(W, targets, bb, d0):
    """What the filter passes of a path `TAU` samples after d0, shifted by NU Hz: complex, averaged over targets."""
    T = W.shape[1]
    out = np.zeros((len(NU), len(TAU)), complex)
    mag = np.zeros(out.shape)
    for w, (t, k) in zip(W, targets):
        e_t = np.exp(2j * np.pi * np.outer(NU, (np.arange(T) - t) * TSYM))
        e_k = np.exp(-2j * np.pi * np.outer(bb - bb[k], TAU + d0) / FS)
        r = e_t @ w @ e_k
        out += r
        mag += np.abs(r) ** 2
    return np.sqrt(mag / len(targets))


def targets_of(kind, n, rng):
    t = [(a, b) for a, b in zip(*np.nonzero(kind == 0)) if 14 <= a < len(kind) - 14 and 4 <= b < kind.shape[1] - 4]
    return [t[i] for i in rng.choice(len(t), n, replace=False)]


def inside(g, r, audio, x, d0, n=24):
    """arm -> (response over delay and Doppler, share of the weights' power on data cells, reach)."""
    with I.told(lambda a, f: f(*a)) as t:
        q = modem.receive(audio, bands=[r["spec"].sync_band])
    args, fn = t.last
    spec, b = r["spec"], ofdm.band(r["spec"].band)
    gain = modem.ClipConsts(*(spec.clip or CLIP[spec.band])).gain
    o_sym, o_k, o_kind, o_val = args[:4]
    M = linear(args, fn, gain, len(o_val))
    frames = args[4]
    h = (M @ o_val).reshape(len(frames), S * b.nc)
    h = np.stack([h[j][modem.sc_frame_cells(b.nc, int(f))[2]].reshape(S - 1, b.nc) for j, f in enumerate(frames)])
    assert np.allclose(h, q["est"]["h"]) and np.allclose(h, r["est"]["h"]), "the captured filter is not the receiver's"
    G = neural.grids(r, audio)
    scale = np.zeros(len(o_val), complex)
    for j in np.flatnonzero((o_sym >= 0) & (o_sym == np.round(o_sym))):
        scale[j] = o_val[j] / (G["y"][int(o_sym[j]), o_k[j]] / G["x"][int(o_sym[j]), o_k[j]])
    tg = targets_of(g["kind"], n, np.random.default_rng(0))
    out = {}
    for arm in ("off", "lite", "full"):
        W = responses(g, r, audio, arm, M, (o_sym, o_k, scale), x, tg)
        p = np.abs(W) ** 2
        lag = np.zeros(29)
        for w, (a, _) in zip(p, tg):
            for i in range(-14, 15):
                lag[i + 14] += w[a + i].sum()
        out[arm] = dict(resp=to_delay_doppler(W, tg, b.bb, d0), data=float(p[:, g["kind"] == 0].sum() / p.sum()), lag=lag / lag.sum())
    return out


def natural(v, r, kind):
    """est["h"]-shaped values back on the (symbol, carrier) grid, NaN elsewhere."""
    nc = kind.shape[1]
    out = np.full(kind.shape, np.nan, np.asarray(v).dtype if np.iscomplexobj(v) else float)
    for j, f in enumerate(f for f in range(len(r["hp"]) - 1) if f != r["kc"]):
        out[f * S:(f + 1) * S].reshape(-1)[modem.sc_frame_cells(nc, f)[2]] = np.asarray(v)[j].reshape(-1)
    return out


def views(g, r, arms):
    return {k: dict(h=natural(a["est"]["h"], r, g["kind"]), mse=natural(np.broadcast_to(a["est"]["mse"], a["est"]["h"].shape), r, g["kind"]),
                    var=natural(modem.noise_var(a["est"]["h"], a["est"]) + a["est"]["mse"], r, g["kind"])) for k, a in arms.items()}


def simulated(cell, seed):
    g, arms = I.arms(I.draw(cell), seed)
    r, x = g["r"], np.where(g["kind"] == 1, g["x"], g["xd"])
    res = I.scores(g, arms)
    return dict(name=cell, seed=seed, h=g["h"], kind=g["kind"], views=views(g, r, arms), scores=res,
                inside=inside(g, r, g["audio"], x, g["d0"]), delay=I.CELLS[cell][1] * FS / 1000, doppler=I.CELLS[cell][0],
                shift=g["shift"], mode=r["spec"].name, snr=I.CELLS[cell][2])


def sounding(wav, call, number):
    """A burst of a recorded sounding; the reference is its own cells with every symbol known, smoothed."""
    from scripts import sounding as Z

    got = []
    real = Z.Receiver.feed

    def feed(self, x):
        out = real(self, x)
        got.extend(ev for k, ev in out if k == "burst")
        return out
    Z.Receiver.feed = feed
    _, bursts = Z.sequence(call, 0)
    heard = Z.listen(Z.to_fs(*Z.read_wav(wav)))
    for ev in heard:
        Z.decode_slots(ev)
    Z.match(heard, bursts)
    i = [e["n"] for e in heard].index(number)
    ev, b = got[i], bursts[number]
    r, audio = ev["rx"], ev["audio"]
    spec = r["spec"]
    clean = b["audio"] + np.random.default_rng(0).normal(0, 1e-4, len(b["audio"]))
    rc = modem.receive(clean, known=dict(start=Z.front.ofdm_lead() + Z.LEADIN_SAMPLES, cfo=0.0, spec=spec, n_cw=r["n_cw"]))
    G = neural.grids(r, audio)
    kind, nc = G["kind"], G["kind"].shape[1]
    z, pts = modem.data_symbols(rc["raw"]) / rc["est"]["h"], constellation.load(spec.constellation)  # the points sent
    X = np.nan_to_num(natural(pts[np.abs(z[..., None] - pts).argmin(-1)], r, kind))
    x = np.where(kind == 1, G["x"], X)
    est, (rows, ks) = r["est"], np.nonzero(kind == 0)
    v = G["y"][rows, ks] / x[rows, ks]
    n0 = float(np.mean(modem.noise_var(est["h"], est)))
    sup, sp = r["support"], max(float(est["filter_spread_hz"]), 0.5)
    tau = np.arange(sup[0] - 24, sup[0] + 80)  # far wider than the receiver's window: the reference must not share it
    bb = ofdm.band(spec.band).bb
    box = np.exp(-2j * np.pi * np.outer(tau, bb) / FS) * np.sqrt(np.mean(np.abs(v) ** 2) / len(tau))
    frames = [f for f in range((len(kind) - 1) // S) if f != r["kc"]]
    h, mse = I.exact(rows, ks, v, n0 / np.abs(x[rows, ks]) ** 2, frames, box, sp, 0.0, nc, kind == 0, 2)
    ref = np.full(kind.shape, np.nan, complex)
    for j, f in enumerate(frames):
        ref[f * S:(f + 1) * S] = h[j].reshape(S, nc)
    # power by delay from every known cell: each symbol's carriers to the delay domain, noise taken off by neighbouring
    # symbols' product (the channel is the same a symbol later; the noise is not)
    grid = np.where(kind == 0, G["y"] / np.where(kind == 0, x, 1), np.where(kind == 1, G["y"] / np.where(kind == 1, G["x"], 1), 0))
    win = np.hanning(nc + 2)[1:-1]
    tt = np.arange(-60, 100)
    dd = (grid * win) @ np.exp(2j * np.pi * np.outer(bb, tt) / FS) / win.sum()
    ok = [i for i in range(len(kind) - 1) if (kind[i] != 2).all() and (kind[i + 1] != 2).all()]
    late = np.mean([dd[i + 1] * dd[i].conj() for i in ok], 0).real
    arms = {"off": r, **{k: neural.refine(r, audio, k) for k in ("lite", "full")}}
    g = dict(kind=kind, r=r, h=ref)
    sent = [s.payload for s in b["tx"].slots]
    bits = np.stack([codes.encode(spec, s.payload, 0, I_mask(s.mask_id), index=i) for i, s in enumerate(b["tx"].slots)])
    pw, order = np.nanmean(np.abs(ref) ** 2), lambda a: neural._sending_order(a, r)
    sc = {}
    for k, a in arms.items():
        soft = modem.burst_soft(a)
        from data2g.arq import phy
        rx = phy.ModemRx({q: z for q, z in a.items() if q != "lmmse"}, {}, 0.0)
        ok = sum(rx.decode(i, s.mask_id, 0, None) == p for i, (s, p) in enumerate(zip(b["tx"].slots, sent)))
        sc[k] = dict(err=float(np.nanmean(np.abs(a["est"]["h"] - order(ref)) ** 2) / pw), bmi=float(I.bmi(soft.ravel(), bits.ravel())), cw=ok, n=len(sent))
    return dict(name="on air", seed=number, h=ref, kind=kind, views=views(g, r, arms), scores=sc, ref_err=float(mse.mean() / pw),
                inside=inside(g, r, audio, x, 0.0), delay=None, support=sup, pdp=(tt, late), doppler=float(est["filter_spread_hz"]), shift=0.0,
                mode=spec.name, snr=float(modem.snr_db(est, r["band"])))


def I_mask(m):
    from data2g.arq import phy
    return phy.mask_value(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", default="runs/interp.pkl", help="nn_interpret's: each case's burst is the one whose gain is the median")
    ap.add_argument("--sounding", nargs=3, default=None, metavar=("WAV", "CALL", "BURSTS"))
    ap.add_argument("--cases", nargs="+", default=CASES, help="cells to (re)compute; with an existing --out, its other entries are kept")
    a = ap.parse_args()
    torch.set_num_threads(4)
    stats = pickle.load(open(a.stats, "rb"))
    out = [q for q in pickle.load(open(a.out, "rb")) if q["name"] not in a.cases] if a.cases != CASES and os.path.exists(a.out) else []
    for c in a.cases:
        rs = sorted(((10 * np.log10(r["off"]["err"] / r["full"]["err"]), s) for q, s, r, _ in stats if q == c and r))
        out.append(simulated(c, rs[len(rs) // 2][1]))
        q = out[-1]
        print(c, q["seed"], {k: (round(10 * np.log10(v["err"]), 1), v["cw"]) for k, v in q["scores"].items() if isinstance(v, dict)},
              {k: f"data {v['data']:.2f}" for k, v in q["inside"].items()}, flush=True)
    if a.sounding:
        for n in a.sounding[2].split(","):
            q = sounding(a.sounding[0], a.sounding[1], int(n))
            out.append(q)
            print("on air", n, q["mode"], "support", q["support"], "spread", q["doppler"], "snr", round(q["snr"], 1), q["scores"], f"ref {10 * np.log10(q['ref_err']):.1f}", {k: round(v["data"], 2) for k, v in q["inside"].items()})
    pickle.dump(out, open(a.out, "wb"))


if __name__ == "__main__":
    main()
