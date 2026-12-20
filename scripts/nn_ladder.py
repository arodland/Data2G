"""Classical fixes to the scattered-pilot LMMSE, one at a time and together, beside the neural estimators (study code;
scripts/nn_interpret.py explains the method). Channels are lists of Rayleigh paths, so the truth and the best possible
filter are known for any of them, including families the nets never trained on.

Arms:
- off, lite, full: today's receiver and the nets.
- leak: off, its confidence widened by the leakage between carriers that Doppler causes (the window's fraction lost,
  equalizer._doppler_corr's spectrum), which the receiver's noise estimate does not include.
- window: off with its filters' delay window opened to the guard interval (NCP samples past the window's start).
- reach: off with the filters' reach at its most (SC_FRAMES either side) at any Doppler spread.
- echo: the receiver's observations, spread and noise, through an LMMSE whose delay prior is the burst's own echo
  profile (profile()), over a window from the first path to the guard interval's end.
- classic: echo on the reach receiver, with leak.
- exact: the LMMSE with the true paths and noise: the best any pilots-only estimator can do.

SNR is average power in 2500 Hz. Tuning cells (TUNE) pick the echo profile's floor; the rest judge.

    python -m scripts.nn_ladder --out runs/ladder.pkl --seeds 40 --workers 18
"""

import argparse
import pickle
import time
from multiprocessing import Pool

from scripts import nn_interpret as I  # (caps the threads: first)

import numpy as np

from data2g import codes, equalizer, hfchannel, modem, neural
from data2g.config import CLIP, FS, NCP, NSYM
from data2g.waveform import ofdm
from scripts import nn_rx_data as D

S, TSYM, M = I.S, I.TSYM, NSYM - NCP
# name -> (paths: (delay ms, power dB, Doppler spread Hz, Doppler shift Hz), SNR dB, mode, steady carrier dB in 50 Hz)
CELLS = {
    "hilat-m": (((0, 0, 10, 0), (3, 0, 10, 0)), 10, "w48-qpsk-r1/2", 0),
    "lowlat-d": (((0, 0, 10, 0), (6, 0, 10, 0)), 15, "w48-qpsk-r1/2", 0),
    "mpd": (((0, 0, 2, 0), (4, 0, 2, 0)), 10, "w48-16qam-r1/2", 0),
    "mpp": (((0, 0, 1, 0), (2, 0, 1, 0)), 10, "w48-16qam-r1/2", 0),
    "awgn": (((0, 0, 0, 0),), 3, "w48-qpsk-r1/2", 0),
    "mpp carrier": (((0, 0, 1, 0), (2, 0, 1, 0)), 10, "w48-16qam-r1/2", 25),
    "hilat-m 500 Hz": (((0, 0, 10, 0), (3, 0, 10, 0)), 10, "n10-qpsk-r1/2", 0),
    # families no net trained on
    "late echoes": (((0, 0, 0.3, 0), (1.5, -18, 0.3, 0.1), (2.5, -22, 0.3, -0.1), (3.5, -26, 0.3, 0)), 22, "w48-64l-r7/12", 0),
    "late echoes 16qam": (((0, 0, 0.3, 0), (1.5, -18, 0.3, 0.1), (2.5, -22, 0.3, -0.1), (3.5, -26, 0.3, 0)), 14, "w48-16qam-r1/2", 0),
    "smear": (tuple((b + s, -3 * j, 1.0, 0) for b in (0, 4) for j, s in enumerate((0, 0.25, 0.5))), 12, "w48-16qam-r1/2", 0),
    "three paths": (((0, 0, 2, 0), (2, -3, 1, 1), (5, -8, 4, -1)), 10, "w48-qpsk-r1/2", 0),
    "three fast": (((0, 0, 8, 0), (1.5, -4, 8, 2), (4, -8, 12, -2)), 12, "w48-qpsk-r1/2", 0),
    "mpp 4 dB": (((0, 0, 1, 0), (2, 0, 1, 0)), 4, "w48-qpsk-r1/2", 0),
    "hilat-m 5 dB": (((0, 0, 10, 0), (3, 0, 10, 0)), 5, "w48-qpsk-r1/5", 0),
    "late echoes 8 dB": (((0, 0, 0.3, 0), (1.5, -18, 0.3, 0.1), (2.5, -22, 0.3, -0.1), (3.5, -26, 0.3, 0)), 8, "w48-qpsk-r1/2", 0),
    "late echoes 500 Hz": (((0, 0, 0.3, 0), (1.5, -18, 0.3, 0.1), (2.5, -22, 0.3, -0.1), (3.5, -26, 0.3, 0)), 20, "n10-16qam-r1/2", 0),
}
TUNE = ("hilat-m", "mpd", "mpp", "awgn", "mpp 4 dB")  # the echo profile's floor is chosen on these
ECHO_FLOOR = 0.01  # the echo profile's floor: this share of its power spread evenly over its window (tuned: --floors)


def draw(cell, n_cw=3) -> D.Draw:
    paths, snr, mode, tone = CELLS[cell]
    return D.Draw(mode=mode, n_cw=n_cw, snr=snr, doppler=max(p[2] for p in paths), delay=max(p[0] for p in paths), cfo=7.3,
                  ppm=0.0, taps="gaussian", paths=9, tone_db=float(tone), rays=cell)


def taps(cell, seed, n) -> list:
    """Each path's (delay samples, complex gain per sample), power included, deterministic in seed."""
    rng = np.random.default_rng([seed, 11])
    out = []
    p = paths_of(cell)
    total = sum(10 ** (q[1] / 10) for q in p)
    for d_ms, p_db, sp, sh in p:
        g = hfchannel._gaussian_taps(n, sp, rng) if sp else np.ones(n, complex)
        out.append((int(round(d_ms * 1e-3 * FS)), g * np.exp(2j * np.pi * sh * np.arange(n) / FS) * np.sqrt(10 ** (p_db / 10) / total)))
    return out


def paths_of(name):
    """CELLS' paths for a cell's name, or a draw's own: "P:" and JSON [[delay ms, power dB, spread Hz, shift Hz], ...]."""
    import json

    return [tuple(q) for q in json.loads(name[2:])] if name.startswith("P:") else CELLS[name][0]


def channel(x, d, seed, noise):
    """nn_rx_data._channel for paths=9: CELLS[d.rays]'s paths, then the CFO, then the noise."""
    y = x.astype(np.float64)
    s_power = hfchannel.active_power(y)
    z = hfchannel._analytic(y)
    out = np.zeros_like(z)
    for dl, g in taps(d.rays, seed, len(z)):
        out += np.concatenate([np.zeros(dl, complex), z[:len(z) - dl]]) * g
    y = hfchannel.freq_shift(np.real(out), d.cfo)
    return hfchannel.awgn(y, d.snr, seed=seed + 1, s_power=s_power) if noise else y


_real_channel = D._channel
D._channel = lambda x, d, seed, noise: channel(x, d, seed, noise) if d.paths == 9 else _real_channel(x, d, seed, noise)


def truth(g, cell, seed, n_audio, p0):
    """nn_interpret.truth for any paths: G (rows, paths) each path's gain over the symbol's window, CFO error included;
    a (paths, carriers) fitted to the noiseless burst's data cells. -> (h, G, a, residual over signal, window start)."""
    tp = taps(cell, seed, n_audio)
    rot = np.exp(2j * np.pi * g["shift"] * np.arange(n_audio) / FS)
    cum = [np.concatenate([[0], np.cumsum(t * rot)]) for _, t in tp]
    T, dat = len(g["y"]), g["kind"] == 0
    best = None
    for at in range(p0 - 2 * NSYM, p0 + 2 * NSYM, 8):
        w = at + np.arange(T) * NSYM
        if w[0] < 0 or w[-1] + M > n_audio:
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
    miss, G, a = best
    return G @ a, G, a, float(miss / np.sum(np.abs(g["y_clean"][dat]) ** 2))


def exact(o_sym, o_k, o_val, noise, frames, a, spreads, shifts, nc, reach=I.REACH):
    """nn_interpret.exact with each path's own spread and shift: R = sum over paths of a_p a_p^H rho_p(dt)."""
    cs, ck = np.divmod(np.arange(S * nc), nc)
    rk = [np.outer(ap, ap.conj()) for ap in a]
    rho = lambda dt: [equalizer._doppler_corr(dt, sp) * np.exp(2j * np.pi * sh * dt) for sp, sh in zip(spreads, shifts)]  # noqa: E731
    h, mse, cache = np.empty((len(frames), S * nc), complex), np.empty((len(frames), S * nc)), {}
    order = np.argsort(o_sym, kind="stable")
    o_sym, o_k, o_val, noise = o_sym[order], o_k[order], o_val[order], noise[order]
    for i, f in enumerate(frames):
        lo, hi = np.searchsorted(o_sym, [(f - reach) * S, (f + reach + 1) * S])
        rel, k, v, ns = o_sym[lo:hi] - f * S, o_k[lo:hi], o_val[lo:hi], noise[lo:hi]
        key = (rel.tobytes(), k.tobytes(), ns.tobytes())
        if key not in cache:
            A = sum(q * r[np.ix_(k, k)] for q, r in zip(rho((rel[:, None] - rel) * TSYM), rk))
            A[np.diag_indices_from(A)] += ns
            B = sum(q * r[np.ix_(ck, k)] for q, r in zip(rho((cs[:, None] - rel) * TSYM), rk))
            W = np.linalg.solve(A, B.conj().T).conj().T
            prior = np.real(sum(r[ck, ck] for r in rk))
            cache[key] = W, np.maximum(prior - np.real(np.sum(W * B.conj(), 1)), 1e-12)
        W, m = cache[key]
        h[i], mse[i] = W @ v, m
    return h, mse


def leak(spread) -> float:
    """The share of a cell's power that Doppler spreads onto the other carriers: 1 - the mean correlation of the gain
    across the useful window."""
    dt = (np.arange(M)[:, None] - np.arange(M)) / FS
    return float(1 - np.mean(equalizer._doppler_corr(dt, spread)))


def with_leak(r):
    e = r["est"]
    return dict(r, est=dict(e, mse=e["mse"] + leak(float(e["filter_spread_hz"])) * np.abs(e["h"]) ** 2))


def receive(audio, r, window=False, reach=False, noise=None):
    """The burst received again with the filters changed: window opened to the guard interval, reach at its most.
    -> (Received, the final estimator call's arguments)."""
    saved = modem.SC_JOINT_REACH2_HZ, modem.SC_FRAMES
    if reach:
        modem.SC_JOINT_REACH2_HZ = np.inf

    def fn(a, f):
        a = list(a)
        if window:
            a[6] = (a[6][0], max(a[6][1], a[6][0] + NCP))
        if noise is not None:  # the filters' noise ratios scaled by this
            a[8], a[9] = a[8] * noise, a[9] * noise
        return f(*a)
    try:
        with I.told(fn) as t:
            q = modem.receive(audio, bands=[r["spec"].sync_band])
    finally:
        modem.SC_JOINT_REACH2_HZ, modem.SC_FRAMES = saved
    if noise is not None:
        e = q["est"]
        q = dict(q, est=dict(e, n0=e["n0"] * noise, n0_snr=e["n0_snr"] * noise, n0_k=np.asarray(e["n0_k"]) * noise))
    return q, t.last[0]


def profile(o_sym, o_k, o_val, w_k, tau, spread, bb, floor=None):
    """The echo profile from the observations alone (scattered pilots): their products by carrier distance, for pairs
    close in time (weighted by the Doppler correlation and each carrier's weight w_k: a carrier holding interference
    counts less), fitted by non-negative powers at the delays `tau`, plus `floor` of the total spread evenly (a misread
    profile then degrades toward the flat prior). -> exact()'s `a` (delays, carriers)."""
    from scipy.optimize import nnls

    floor = ECHO_FLOOR if floor is None else floor
    nc = len(bb)
    num, den = np.zeros(nc, complex), np.zeros(nc)
    for i in range(len(o_sym)):
        j = np.flatnonzero((np.abs(o_sym - o_sym[i]) <= S) & (o_k <= o_k[i]))
        j = j[j != i]
        w = equalizer._doppler_corr((o_sym[i] - o_sym[j]) * TSYM, spread) * w_k[o_k[i]] * w_k[o_k[j]]
        np.add.at(num, o_k[i] - o_k[j], w * o_val[i] * o_val[j].conj())
        np.add.at(den, o_k[i] - o_k[j], w * np.abs(w))
    c, wt = num / np.maximum(den, 1e-12), np.sqrt(np.maximum(den, 0))
    E = np.exp(-2j * np.pi * np.outer(np.arange(nc) * (bb[1] - bb[0]), tau) / FS)
    q, _ = nnls(np.concatenate([(E * wt[:, None]).real, (E * wt[:, None]).imag]), np.concatenate([(c * wt).real, (c * wt).imag]))
    q = q + floor * max(q.sum(), 1e-12) / len(tau)
    return np.exp(-2j * np.pi * np.outer(tau, bb) / FS) * np.sqrt(q)[:, None]


def again(h, mse, tau, bb, floor=None) -> np.ndarray:
    """A sharper echo profile from a first pass's estimate (frames, S * nc): each symbol's carriers to delay (Hann
    taper), the power less what the estimate's own error puts there, averaged; plus the floor. -> exact()'s `a`."""
    floor = ECHO_FLOOR if floor is None else floor
    nc = len(bb)
    w = np.hanning(nc + 2)[1:-1]
    E = np.exp(2j * np.pi * np.outer(bb, tau) / FS) * w[:, None] / w.sum()
    hs = h.reshape(-1, nc)
    q = np.mean(np.abs(hs @ E) ** 2, 0) - np.mean(mse) * np.sum(w**2) / w.sum() ** 2
    q = np.maximum(q, 0) + floor * max(q.clip(0).sum(), 1e-12) / len(tau)
    return np.exp(-2j * np.pi * np.outer(tau, bb) / FS) * np.sqrt(q)[:, None]


ECHO_PASSES = 1  # echo(): passes; a second, from the first pass's estimate (again()), lost 0.3-1.5 dB on mpp, three fast, lowlat-d


def echo(r, args, floor=None, a=None, spread=None, passes=None):
    """The receiver's observations through an LMMSE with the burst's own echo profile as its delay prior."""
    spec, b = r["spec"], ofdm.band(r["spec"].band)
    nc = b.nc
    o_sym, o_k, o_kind, o_val, frames = args[:5]
    gain = modem.ClipConsts(*(spec.clip or CLIP[spec.band])).gain
    e = r["est"]
    n_r = float(np.mean(modem.noise_var(e["h"], e)))
    raw = o_val * gain
    sc = o_kind == 0
    pk = np.bincount(o_k[sc], np.abs(raw[sc]) ** 2, nc) / np.maximum(np.bincount(o_k[sc], minlength=nc), 1)
    hot = np.maximum(pk / np.median(pk), 1.0)
    hot = np.where(hot > 3.0, hot, 1.0)  # a carrier at 3x the median's power holds interference
    first, last = r["support"]
    tau = np.arange(first - 8, max(last, first + NCP) + 9)
    sp = float(e["filter_spread_hz"]) if spread is None else spread
    a = a if a is not None else profile(o_sym[sc], o_k[sc], raw[sc], 1 / hot, tau, sp, b.bb, floor)
    noise = n_r * np.where(o_kind > 0, gain**2, 1) / np.where(o_kind == 2, modem.REF_REPEATS, 1)
    noise = noise + np.where(o_kind > 0, 0.0, (hot[o_k] - 1) * float(np.median(pk)))  # (interference: on the scattered ones)
    for i in range(ECHO_PASSES if passes is None else passes):
        if i:
            a = again(h, mse, tau, b.bb, floor)
        h, mse = exact(o_sym, o_k, raw, noise, frames, a, [sp] * len(a), [0.0] * len(a), nc)
    pick = lambda v: np.stack([v[j][modem.sc_frame_cells(nc, int(f))[2]].reshape(S - 1, nc) for j, f in enumerate(frames)])  # noqa: E731
    return dict(r, est=dict(e, h=pick(h), mse=pick(mse)))


def classical(r, audio, floor=None) -> dict:
    """arm -> Received for the classical arms (no truth needed: also for recordings)."""
    out = {"leak": with_leak(r), "ported": ported(r, audio)}
    out["window"], _ = receive(audio, r, window=True)
    out["reach"], args = receive(audio, r, reach=True)
    _, base = receive(audio, r)
    out["echo"] = echo(r, base, floor)
    out["classic"] = with_leak(echo(out["reach"], args, floor))
    return out


def arms(cell, seed, floors=(), only=None, noises=(), wides=()):
    d = draw(cell)
    g = D.one((d, seed))
    if g["sync_fail"]:
        return None
    spec, sent, _, _, r = D.burst(d, seed)
    audio, nc = r["_audio"], ofdm.band(spec.band).nc
    g.update(r=r, sent=sent, shift=d.cfo - r["cfo"], audio=audio)
    g["h"], G, a, g["fit"] = truth(g, cell, seed, len(audio), r["p0"])
    out = {"off": r, "lite": neural.refine(r, audio, "lite"), "full": neural.refine(r, audio, "full")}
    for db in wides:
        out[f"wide{db:g}"] = wide(r, audio, db)
    for nz in noises:
        out[f"ported{nz:g}"] = ported(r, audio, nz)
    if only:
        return g, out
    out.update(classical(r, audio))
    x = np.where(g["kind"] == 1, g["x"], g["xd"])
    nv0 = float(np.mean(np.abs(g["y"] - g["h"] * x)[g["kind"] != 2] ** 2))
    k = nv0 / float(np.mean(modem.noise_var(r["est"]["h"], r["est"])))
    g["noise_ratio"] = 1 / k
    out["true noise"], tn = receive(audio, r, noise=k)  # (oracle: the receiver told the true noise level)
    out["echo, true noise"] = echo(out["true noise"], tn)
    _, base = receive(audio, r)
    for fl in floors:
        out[f"echo{fl:g}"] = echo(r, base, fl)
    o_sym, o_k, o_kind, o_val, frames = base[:5]
    gain = modem.ClipConsts(*(spec.clip or CLIP[spec.band])).gain
    x = np.where(g["kind"] == 1, g["x"], g["xd"])
    miss = np.abs(g["y"] - g["h"] * x) ** 2 * (g["kind"] != 2)
    nv = miss.sum(0) / (g["kind"] != 2).sum(0)
    raw = o_val * gain
    noise = nv[o_k] * np.where(o_kind > 0, gain**2, 1) / np.where(o_kind == 2, modem.REF_REPEATS, 1)
    p = paths_of(cell)
    j = np.flatnonzero((o_kind == 1) & (o_sym >= 0) & (o_sym == np.round(o_sym)) & (o_sym < len(g["y"])))
    j = j[(g["kind"][o_sym[j].astype(int)] == 1).all(1)]
    at = o_sym[j].astype(int), o_k[j]
    hp, yc = g["h"] * g["x"], g["y_clean"]
    m = (g["kind"] == 1) & ~(g["kind"] == 1).all(1)[:, None]
    pg = np.array([np.vdot(hp[m], yc[m]) / np.vdot(hp[m], hp[m]), 1, 1], complex)
    pg[1] = pg[0] * 0 + (np.vdot(hp[at], yc[at]) / np.vdot(hp[at], hp[at])) / (np.vdot(raw[j], g["y"][at] / g["x"][at]) / np.vdot(raw[j], raw[j]))
    pg[2] = 1
    h, mse = exact(o_sym, o_k, raw / pg[o_kind], noise / np.abs(pg[o_kind]) ** 2, frames, a, [q[2] for q in p],
                   [q[3] + g["shift"] for q in p], nc)
    pick = lambda v: np.stack([v[i][modem.sc_frame_cells(nc, int(f))[2]].reshape(S - 1, nc) for i, f in enumerate(frames)])  # noqa: E731
    out["exact"] = dict(r, est=dict(r["est"], h=pick(h), mse=pick(mse), clip_ratio=0.0,
                                    n0_k=neural._sending_order(np.broadcast_to(nv, g["y"].shape), r)))
    for k, q in out.items():
        assert q["p0"] == r["p0"] and q["cfo"] == r["cfo"], f"{k}: another lock"
    return g, out


def scores(g, out) -> dict:
    r = g["r"]
    spec = r["spec"]
    bits = np.stack([codes.encode(spec, p, index=i) for i, p in enumerate(g["sent"])])
    ht = neural._sending_order(g["h"], r)
    res = {"fit": g["fit"], "noise_ratio": g.get("noise_ratio", 1.0)}
    for k, a in out.items():
        e = a["est"]
        soft = modem.burst_soft(dict(r, est=e))
        res[k] = dict(err=float(np.mean(np.abs(e["h"] - ht) ** 2) / np.mean(np.abs(ht) ** 2)), bmi=float(I.bmi(soft.ravel(), bits.ravel())),
                      cw=sum(c and p == s for (p, c), s in zip(codes.decode_many(spec, soft), g["sent"])), n=len(g["sent"]))
    return res


def job(a):
    cell, seed, floors, only, noises, wides = a
    t = time.time()
    got = arms(cell, seed, floors, only, noises, wides)
    return cell, seed, None if got is None else scores(*got), time.time() - t


KEYS = ["off", "window", "echo", "ported", "true noise", "echo, true noise", "lite", "full", "exact"]


def table(res, keys=KEYS):
    print(f"{'cell':19s}  n  " + " ".join(f"{k:>14s}" for k in keys) + "   (error dB / BMI / codewords %)")
    for c in CELLS:
        rs = [r for q, _, r, _ in res if q == c and r]
        if rs:
            print(f"{c + (' *' if c in TUNE else ''):19s} {len(rs):2d}  " + " ".join(
                f"{10 * np.log10(np.mean([r[k]['err'] for r in rs])):5.1f} {np.mean([r[k]['bmi'] for r in rs]):.3f} "
                f"{100 * sum(r[k]['cw'] for r in rs) / sum(r[k]['n'] for r in rs):3.0f}" for k in keys))
    print("* tuning cells")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=32_000_000)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--cells", nargs="+", default=list(CELLS))
    ap.add_argument("--floors", nargs="*", type=float, default=[], help="extra echo arms at these floors")
    ap.add_argument("--noises", nargs="*", type=float, default=[], help="ported arms at these SC_ECHO_NOISE")
    ap.add_argument("--wides", nargs="*", type=float, default=[], help="arms with SC_WIDE_DB at these")
    ap.add_argument("--only", action="store_true", help="off, the nets and the ported arms only")
    a = ap.parse_args()
    assert "nn-interpret" in modem.__file__, modem.__file__
    jobs = [(c, a.seed0 + s, tuple(a.floors), a.only, tuple(a.noises), tuple(a.wides)) for s in range(a.seeds) for c in a.cells]
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(job, jobs))
    with open(a.out, "wb") as f:
        pickle.dump(res, f)
    table(res, (["off", "lite", "full"] if a.only else KEYS) + [f"echo{fl:g}" for fl in a.floors]
          + [f"ported{nz:g}" for nz in a.noises] + [f"wide{db:g}" for db in a.wides])
    for c in CELLS:
        v = [10 * np.log10(r["fit"]) for q, _, r, _ in res if q == c and r]
        n = [10 * np.log10(r["noise_ratio"]) for q, _, r, _ in res if q == c and r]
        if v and not any("ported" in k for k in res[0][2] or {}):
            print(f"{c:19s} truth fit residual {np.median(v):.1f} dB; receiver's noise over the true {np.median(n):+.1f} dB")


def wide(r, audio, db):
    """modem's DATA2G_SC_WIDE_DB at `db` (switched on for this call)."""
    modem.SC_WIDE_DB = db
    try:
        return modem.receive(audio, bands=[r["spec"].sync_band])
    finally:
        modem.SC_WIDE_DB = None


def ported(r, audio, noise=None):
    """modem's DATA2G_SC_ECHO, the receiver's own filters with the echo profile (switched on for this call)."""
    saved = modem.SC_ECHO_NOISE
    modem.SC_ECHO = True
    if noise is not None:
        modem.SC_ECHO_NOISE = noise
    try:
        q = modem.receive(audio, bands=[r["spec"].sync_band])
    finally:
        modem.SC_ECHO, modem.SC_ECHO_NOISE = False, saved
        modem._SC_PDP_W = None
    return q


if __name__ == "__main__":
    main()

