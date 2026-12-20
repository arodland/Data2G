"""What the neural channel estimators do (study code): each burst read with the receiver's LMMSE, the two nets, and
LMMSEs told the simulated channel's true statistics, against the true channel.

Arms:
- off: the receiver as it is; lite, full: data2g.neural.
- settings: the receiver's own filters, with the true Doppler spread and delay window in place of its choice.
- exact: the LMMSE with the channel's exact covariance (each path's delay, power and Doppler) and noise. The simulated channel
  is a Gaussian process, so no estimator that sees only the pilots has a lower mean squared error. An estimator under
  it is using the data cells (or this burst's own luck: compare means).
- box: exact, but the paths' places unknown: equal power at every delay between the first and the last.
- profile: exact's algebra with nothing it couldn't know: the receiver's spread, window and noise, and a delay profile
  fitted to the burst's own pilots.
- known: exact, with every other data cell's symbol known too (leave one out): the floor.
- X_h: X's channel with the LMMSE's variance; X_var: the LMMSE's channel with X's variance.

SNR is average power in 2500 Hz. Run from the worktree's root:

    python -m scripts.nn_interpret --out runs/interp.pkl --seeds 24 --workers 16
"""

import argparse
import pickle
import time
from multiprocessing import Pool

from data2g import threads

threads.limit(1)

import numpy as np  # noqa: E402

from data2g import codes, equalizer, hfchannel, modem, neural  # noqa: E402
from data2g.config import CLIP, FS, NCP, NSYM, SUBMODES, SYMS_PER_FRAME  # noqa: E402
from data2g.waveform import ofdm  # noqa: E402
from scripts import nn_rx_data as D  # noqa: E402
from scripts.eq_floor import bmi  # noqa: E402

S, TSYM = SYMS_PER_FRAME, NSYM / FS
ESTIMATORS = {k: getattr(modem, k) for k in ("_sc_slepian", "_sc_separable", "_sc_joint")}
REACH = 6  # frames either side `exact` observes; `known` sees 2
# (channel, Doppler spread Hz, delay ms, SNR dB, mode, steady carrier dB over the noise in 50 Hz)
CELLS = {
    "hilat-m": (10.0, 3.0, 10, "w48-qpsk-r1/2", 0), "lowlat-d": (10.0, 6.0, 15, "w48-qpsk-r1/2", 0),
    "nvis-d": (1.0, 7.0, 10, "w48-qpsk-r1/2", 0), "mpd": (2.0, 4.0, 10, "w48-16qam-r1/2", 0),
    "mpp": (1.0, 2.0, 10, "w48-16qam-r1/2", 0), "mpg": (0.1, 0.5, 5, "w48-qpsk-r1/2", 0),
    "awgn": (0.0, 0.0, 3, "w48-qpsk-r1/2", 0), "mpp carrier": (1.0, 2.0, 10, "w48-16qam-r1/2", 25),
    "hilat-m 500 Hz": (10.0, 3.0, 10, "n10-qpsk-r1/2", 0),
}


def draw(cell, n_cw=3, **kw) -> D.Draw:
    dop, delay, snr, mode, tone = CELLS[cell]
    return D.Draw(**{**dict(mode=mode, n_cw=n_cw, snr=snr, doppler=dop, delay=delay, cfo=7.3, ppm=0.0, taps="gaussian",
                            paths=2, tone_db=float(tone)), **kw})


def truth(g, d, seed, n_audio, p0):
    """The channel at every cell from the simulator's own path gains: G (rows, paths), each path's gain averaged over
    the symbol's window, and a (paths, carriers), fitted to the noiseless burst's data cells, which takes in the path's
    delay, the TX filter and clipper's gain, and what the window loses of a late echo. Leakage from other carriers
    and symbols is noise, as it is to a receiver. -> (h, G, a, the fit's residual over the signal)."""
    rng = np.random.default_rng(seed)  # hfchannel.fading's draw
    n, M, T = n_audio, NSYM - NCP, len(g["y"])
    taps = [hfchannel._TAPS[d.taps](n, d.doppler, rng) for _ in range(2)] if d.doppler else [np.ones(n)]
    rot = np.exp(2j * np.pi * g["shift"] * np.arange(n) / FS)
    cum = [np.concatenate([[0], np.cumsum(t * rot)]) for t in taps]
    dat = g["kind"] == 0
    best = None
    for at in range(p0 - 2 * NSYM, p0 + 2 * NSYM, 8):  # the first window's start: the fit finds it
        w = at + np.arange(T) * NSYM
        if w[0] < 0 or w[-1] + M > n:
            continue
        G = np.stack([(c[w + M] - c[w]) / M for c in cum], 1)
        a, miss = np.empty((len(cum), dat.shape[1]), complex), 0.0
        for k in range(dat.shape[1]):
            m = dat[:, k]
            B = G[m] * g["xd"][m, k][:, None]
            a[:, k] = np.linalg.lstsq(B, g["y_clean"][m, k], rcond=None)[0]
            miss += np.sum(np.abs(g["y_clean"][m, k] - B @ a[:, k]) ** 2)
        if best is None or miss < best[0]:
            best = miss, G, a
        if not d.doppler:
            break
    miss, G, a = best
    return G @ a, G, a, float(miss / np.sum(np.abs(g["y_clean"][dat]) ** 2))


def exact(o_sym, o_k, o_val, noise, frames, a, spread, shift, nc, known=None, reach=REACH):
    """The LMMSE at every cell of `frames` (on-air frames) from the observations within `reach` frames, with the
    channel's covariance: sum over paths of a[p, k] conj(a[p, k']) times the Gaussian Doppler's correlation. `known`:
    (T, nc), these cells' symbols are observations too, and each is left out of its own estimate. -> h, mse."""
    cs, ck = np.divmod(np.arange(S * nc), nc)
    time_ = lambda dt: equalizer._doppler_corr(dt, spread) * np.exp(2j * np.pi * shift * dt)  # noqa: E731
    Rk = a.T @ a.conj()
    h, mse, cache = np.empty((len(frames), S * nc), complex), np.empty((len(frames), S * nc)), {}
    order = np.argsort(o_sym, kind="stable")
    o_sym, o_k, o_val, noise = o_sym[order], o_k[order], o_val[order], noise[order]
    for i, f in enumerate(frames):
        lo, hi = np.searchsorted(o_sym, [(f - reach) * S, (f + reach + 1) * S])
        rel, k, v, ns = o_sym[lo:hi] - f * S, o_k[lo:hi], o_val[lo:hi], noise[lo:hi]
        key = (rel.tobytes(), k.tobytes(), ns.tobytes())
        if key not in cache:
            A = time_((rel[:, None] - rel) * TSYM) * Rk[np.ix_(k, k)]
            A[np.diag_indices_from(A)] += ns
            B = time_((cs[:, None] - rel) * TSYM) * Rk[np.ix_(ck, k)]
            W = np.linalg.solve(A, B.conj().T).conj().T
            cache[key] = W, np.maximum(np.real(Rk[ck, ck] - np.sum(W * B.conj(), 1)), 1e-12)
        W, m = cache[key]
        h[i], mse[i] = W @ v, m
        if known is not None:
            at = {(int(s), int(c)): j for j, (s, c) in enumerate(zip(rel, k)) if 0 <= s < S and s == int(s)}
            c = np.array([q for q in range(S * nc) if known[f * S + q // nc, q % nc]])
            own = np.array([at[q // nc, q % nc] for q in c])
            w = np.minimum(np.real(W[c, own]), 0.9999)
            h[i][c], mse[i][c] = (h[i][c] - w * v[own]) / (1 - w), m[c] / (1 - w)
    return h, mse


def profile(o_sym, o_k, o_val, sup, spread, bb, shift=0.0) -> np.ndarray:
    """Delay profile from the pilots alone, as exact()'s `a` (delays, carriers): the observations' products by carrier
    distance, for pairs close in time (the Doppler correlation's weight), fitted by non-negative powers at each delay of
    the receiver's window."""
    from scipy.optimize import nnls

    nc, tau = len(bb), np.arange(sup[0] - 4, sup[1] + 5)
    num, den = np.zeros(nc, complex), np.zeros(nc)
    for i in range(len(o_sym)):
        j = np.flatnonzero((np.abs(o_sym - o_sym[i]) <= S) & (o_k <= o_k[i]))
        j = j[j != i]
        w = equalizer._doppler_corr((o_sym[i] - o_sym[j]) * TSYM, spread)
        np.add.at(num, o_k[i] - o_k[j], w * o_val[i] * o_val[j].conj())
        np.add.at(den, o_k[i] - o_k[j], w**2)
    c, w = num / np.maximum(den, 1e-9), np.sqrt(den)
    E = np.exp(-2j * np.pi * np.outer(np.arange(nc) * (bb[1] - bb[0]), tau) / FS)
    q, _ = nnls(np.concatenate([(E * w[:, None]).real, (E * w[:, None]).imag]), np.concatenate([(c * w).real, (c * w).imag]))
    on = q > 1e-3 * q.max()
    return np.exp(-2j * np.pi * np.outer(tau[on], bb) / FS) * np.sqrt(q[on])[:, None]


class told:
    """receive() with every scattered-pilot estimator replaced by fn(args..., original); .last: the final call's."""
    def __init__(self, fn):
        self.fn, self.last = fn, None

    def __enter__(self):
        for name, orig in ESTIMATORS.items():
            def f(*a, _prep=None, _orig=orig):
                self.last = a, _orig
                return self.fn(a, _orig)
            setattr(modem, name, f)
        return self

    def __exit__(self, *_):
        for name, orig in ESTIMATORS.items():
            setattr(modem, name, orig)


def first_delay(h, delay, nc_bb) -> float:
    """Where the channel's first path sits in the receiver's window, samples: the two-path fit's best."""
    def miss(d):
        B = np.exp(-2j * np.pi * np.outer(nc_bb, [d] if not delay else [d, d + delay]) / FS)
        return np.linalg.norm(h.T - B @ np.linalg.lstsq(B, h.T, rcond=None)[0])
    d = np.arange(-60, 60.1, 0.5)
    return float(d[int(np.argmin([miss(v) for v in d]))])


def arms(cell_draw, seed):
    """(the burst: nn_rx_data.one's fields and "r", arm -> Received with its estimate), or None if not received."""
    d = cell_draw
    g = D.one((d, seed))
    if g["sync_fail"]:
        return None
    spec, sent, _, _, r = D.burst(d, seed)
    b, audio = ofdm.band(spec.band), r["_audio"]
    nc, delay = b.nc, int(round(d.delay * 1e-3 * FS))
    g.update(r=r, sent=sent, shift=d.cfo - r["cfo"], audio=audio)
    g["h"], G, a, g["fit"] = truth(g, d, seed, len(audio), r["p0"])
    g["d0"] = d0 = first_delay(g["h"], delay, b.bb)
    out = {"off": r}
    for k in ("lite", "full"):
        out[k] = neural.refine(r, audio, k)
    sup = (int(np.floor(d0)), int(np.ceil(d0)) + delay)

    def own_filter(q, orig):
        fast = d.doppler > modem.SC_SEP_HZ or sup[1] - sup[0] <= 52
        fn = ESTIMATORS["_sc_joint" if nc < 24 else "_sc_slepian" if fast else "_sc_separable"]
        return fn(*q[:6], sup, max(d.doppler, 0.1), *q[8:])
    with told(own_filter) as t:
        out["settings"] = modem.receive(audio, bands=[spec.sync_band])
    o_sym, o_k, o_kind, o_val, frames = t.last[0][:5]
    g["obs"] = t.last[0]
    x = np.where(g["kind"] == 1, g["x"], g["xd"])
    miss = np.abs(g["y"] - g["h"] * x) ** 2 * (g["kind"] != 2)
    nv = miss.sum(0) / (g["kind"] != 2).sum(0)  # each carrier's noise, carriers and leakage included
    gain = modem.ClipConsts(*(spec.clip or CLIP[spec.band])).gain
    # the pilots' gain over the data's (the clipper's, and whole pilot symbols' own), from the noiseless burst
    hp, yc, whole = g["h"] * g["x"], g["y_clean"], (g["kind"] == 1).all(1)
    pg = np.ones(3, complex)
    for q, m in enumerate(((g["kind"] == 1) & ~whole[:, None], (g["kind"] == 1) & whole[:, None])):
        pg[q] = np.vdot(hp[m], yc[m]) / np.vdot(hp[m], hp[m])
    j = np.flatnonzero((o_kind == 1) & (o_sym == np.round(o_sym)) & (o_sym >= 0) & (o_sym < len(g["y"])))
    j = j[whole[o_sym[j].astype(int)]]  # (receive() has scaled the whole symbols by a gain of its own)
    at = o_sym[j].astype(int), o_k[j]
    pg[1] /= np.vdot(o_val[j] * gain, g["y"][at] / g["x"][at]) / np.vdot(o_val[j] * gain, o_val[j] * gain)
    g["pilot_gain"] = pg[:2]
    o_val, pn = o_val / pg[o_kind], np.where(o_kind > 0, gain, 1) ** 2 / np.abs(pg[o_kind]) ** 2
    first = (o_sym, o_k, o_val * gain, pn * nv[o_k] / np.where(o_kind == 2, modem.REF_REPEATS, 1))
    rows, ks = np.nonzero(g["kind"] == 0)
    more = (rows, ks, g["y"][rows, ks] / x[rows, ks], nv[ks] / np.abs(x[rows, ks]) ** 2)
    both = [np.concatenate(v) for v in zip(first, more)]
    # the true Doppler and delay range, the paths unknown: equal power at every delay in it, as the receiver assumes
    tau = np.arange(sup[0] - 1, sup[1] + 2)
    box = np.exp(-2j * np.pi * np.outer(tau, b.bb) / FS) * np.sqrt(np.sum(np.abs(a) ** 2, 0).mean() / len(tau))
    true_n = np.broadcast_to(nv, g["y"].shape)
    for k, obs, kn, reach, a_ in (("exact", first, None, REACH, a), ("known", both, g["kind"] == 0, 2, a),
                                  ("box", first, None, REACH, box)):
        h, mse = exact(*obs, frames, a_, d.doppler, g["shift"], nc, kn, reach)
        pick = lambda v: np.stack([v[j][modem.sc_frame_cells(nc, int(f))[2]].reshape(S - 1, nc)  # noqa: E731
                                   for j, f in enumerate(frames)])
        out[k] = dict(r, est=dict(r["est"], h=pick(h), mse=pick(mse), clip_ratio=0.0,
                                        n0_k=neural._sending_order(true_n, r)))
    # no truth in this one: the receiver's support, Doppler spread and noise, and the profile from its own pilots
    ev, sp = r["est"], float(r["est"]["filter_spread_hz"])
    n_r = float(np.mean(modem.noise_var(ev["h"], ev)))
    raw = t.last[0][3] * gain
    i0 = o_kind == 0
    g["profile"] = profile(o_sym[i0], o_k[i0], raw[i0], r["support"], sp, b.bb)
    h, mse = exact(o_sym, o_k, raw, n_r * np.where(o_kind > 0, gain**2, 1) / np.where(o_kind == 2, modem.REF_REPEATS, 1),
                   frames, g["profile"], sp, 0.0, nc)
    out["profile"] = dict(r, est=dict(ev, h=pick(h), mse=pick(mse)))
    for k, a in out.items():
        same = a["p0"] == r["p0"] and a["cfo"] == r["cfo"] and a["shift"] == r["shift"]
        assert same, f"{k}: another lock"
    return g, out


def scores(g, out) -> dict:
    """arm -> channel error (over the channel's power), what it predicted, BMI, codewords read (no DD), and by predicted
    noise decile the actual over the predicted."""
    r = g["r"]
    spec = r["spec"]
    bits = np.stack([codes.encode(spec, p, index=i) for i, p in enumerate(g["sent"])])
    order = lambda a: neural._sending_order(a, r)  # noqa: E731
    ht, xd, y = order(g["h"]), order(g["xd"]), modem.data_symbols(r["raw"])
    off = r["est"]
    tot = lambda e: modem.noise_var(e["h"], e) + e["mse"]  # noqa: E731
    arms_ = {k: a["est"] for k, a in out.items()}
    for k in ("lite", "full"):
        if k in arms_:
            e = arms_[k]
            for name, h, v in ((k + "_h", e["h"], tot(off)), (k + "_var", off["h"], tot(e))):
                arms_[name] = dict(off, h=h, mse=np.maximum(v - modem.noise_var(h, off), 0))
    res = {}
    for k, e in arms_.items():
        rr = dict(r, est=e)
        soft, v = modem.burst_soft(rr), tot(e)
        miss = np.abs(y - e["h"] * xd) ** 2
        q = np.argsort(v, axis=None)
        dec = [(float(v.flat[i].mean()), float(miss.flat[i].mean())) for i in np.array_split(q, 10)]
        res[k] = dict(err=float(np.mean(np.abs(e["h"] - ht) ** 2) / np.mean(np.abs(ht) ** 2)),
                      said=float(np.mean(e["mse"]) / np.mean(np.abs(ht) ** 2)), bmi=float(bmi(soft.ravel(), bits.ravel())),
                      cw=sum(c and p == s for (p, c), s in zip(codes.decode_many(spec, soft), g["sent"])),
                      n=len(g["sent"]), dec=dec)
    res["pilot_gain"] = np.abs(g["pilot_gain"])
    res["fit"] = g["fit"]
    res["spread"] = float(off["filter_spread_hz"])
    return res


def job(a):
    cell, seed = a
    t = time.time()
    got = arms(draw(cell), seed)
    return cell, seed, None if got is None else scores(*got), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--seed0", type=int, default=31_000_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cells", nargs="+", default=list(CELLS))
    a = ap.parse_args()
    assert "nn-interpret" in modem.__file__, modem.__file__
    jobs = [(c, a.seed0 + s) for s in range(a.seeds) for c in a.cells]
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(job, jobs))
    with open(a.out, "wb") as f:
        pickle.dump(res, f)
    table(res)


def table(res):
    keys = ["off", "settings", "box", "profile", "lite", "full", "exact", "known", "lite_h", "lite_var", "full_h", "full_var"]
    print(f"{'cell':15s}  n  " + " ".join(f"{k:>14s}" for k in keys) + "   (error dB / BMI / codewords)")
    for c in CELLS:  # the reference filters must be as good as they say, or they are no reference
        v = [10 * np.log10(r["exact"]["err"] / r["exact"]["said"]) for q, _, r, _ in res if q == c and r]
        if v:
            print(f"check {c:15s} exact: actual over predicted error, median {np.median(v):+.1f} dB, worst {max(v):+.1f}")
    for c in CELLS:
        rs = [r for q, _, r, _ in res if q == c and r]
        if rs:
            print(f"{c:15s} {len(rs):2d}  " + " ".join(
                f"{10 * np.log10(np.mean([r[k]['err'] for r in rs])):5.1f} {np.mean([r[k]['bmi'] for r in rs]):.3f} "
                f"{100 * sum(r[k]['cw'] for r in rs) / sum(r[k]['n'] for r in rs):3.0f}" for k in keys))


if __name__ == "__main__":
    main()
