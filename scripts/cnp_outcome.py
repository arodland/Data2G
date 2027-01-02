"""A conditional-neural-process outcome model: an encoder of the measured
conditions, run once, and a query head that takes each mode's descriptor
(what the mode is, and its measured ladder thresholds) and the burst's
length. A mode added or tweaked needs only its descriptor row.

Trained by distillation from a teacher outcome model (default the installed
one): every mode's P(burst usable) and P(codeword | usable) on every row's
inputs, at that row's burst length. `--hold` modes are left out of training
entirely: their held-out fit says whether the descriptors carry a new mode
without a retrain.

    python -m scripts.cnp_outcome <csvs> --hold n10-16qam-r2/3,w48-64l-r2/3 --out runs/cnp.npz
"""

from . import session_data as SD  # noqa: I001 (first: it sets the thread caps before numpy loads)

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from data2g import codes, constellation, cpm
from data2g.arq import policy as G
from data2g.arq import predictor as P
from data2g.arq.modes import SINGLE
from data2g.config import BANDS, SUBMODES

from . import train_outcome as T

NEVER_DB = 40.0  # a threshold the ladder never reached, as a number
LEGACY_CPM_SPREAD_HZ = 3.0  # what CPM's spread_est read on every channel before cpm.spread (abdbef3)


def spread_cols() -> tuple[int, int]:
    """outcome_inputs' columns for log(0.05 + spread_est) of the measured burst and of prev."""
    m = dict({k: 0.0 for k in T.MEAS}, frames=16.0)
    a, b = 0.123, 4.567  # spreads whose logs no other input takes here
    x = P.outcome_inputs(dict(m, spread_est=a), "w", 0.0, 1.0, (dict(m, spread_est=b), "w", 0.0), T.BANDS, energy=True)
    (c,), (cp,) = np.flatnonzero(np.isclose(x, np.log(0.05 + a))), np.flatnonzero(np.isclose(x, np.log(0.05 + b)))
    return int(c), int(cp)


def legacy_cpm_spread(x: np.ndarray, rows: list) -> np.ndarray:
    """x as it read before cpm.spread: every CPM-measured spread_est (the
    burst's own, prev's) LEGACY_CPM_SPREAD_HZ, what a teacher trained then saw."""
    c, cp = spread_cols()
    x = x.copy()
    v = np.log(0.05 + LEGACY_CPM_SPREAD_HZ)
    x[[r["band"] not in BANDS for r in rows], c] = v
    x[[bool(r["prev_band"]) and r["prev_band"] not in BANDS for r in rows], cp] = v
    return x


def descriptor(name: str, bands=None) -> list:
    """What the query head knows of a mode."""
    s = SD.MODES[name]
    th = G.MODE_THRESHOLDS[name]
    d = [min(t, NEVER_DB) / 10 for t in th] + [float(t >= 90) for t in th]
    is_cpm = name in cpm.SPECS
    if is_cpm:
        g = cpm.GRIDS[s.grid]
        tones, rate = g.m, g.baud
        bits, nc = np.log2(tones), 0.0
        band = s.grid
    elif name in SINGLE:  # nc: that of the OFDM band as wide; copies: a lower rate
        bits, nc, tones, rate, band = s.bits_per_cu, BANDS[{"s24": "w48", "s5": "n10"}[s.band]].nc, 0, 0.0, s.band
    else:
        bits, nc = constellation.bits_per_symbol(constellation.load(s.constellation)), BANDS[s.band].nc
        tones, rate, band = 0, 0.0, s.band
    d += [s.k / getattr(s, "sent_bits", s.coded_bits), bits / 8, np.log2(codes.payload_bytes(s)), s.frames_per_cw / 16, nc / 48, float(is_cpm),
          np.log2(1 + tones) / 6, rate / 100, float("ack" in name or "polar" in name)]
    d += [float(band == b) for b in (T.BANDS if bands is None else bands)]
    return d


class CNP(torch.nn.Module):
    def __init__(self, n_in, n_desc, mean, std, enc=512, z=256, head=256, outs=2):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        self.enc = torch.nn.Sequential(torch.nn.Linear(n_in, enc), torch.nn.Tanh(), torch.nn.Linear(enc, enc),
                                       torch.nn.Tanh(), torch.nn.Linear(enc, z), torch.nn.Tanh())
        self.head = torch.nn.Sequential(torch.nn.Linear(z + n_desc + 1, head), torch.nn.Tanh(),
                                        torch.nn.Linear(head, head), torch.nn.Tanh(), torch.nn.Linear(head, outs))

    def forward(self, x, secs, desc):
        """x (B, n_in) without the burst length, secs (B,) log2 seconds, desc (M, n_desc) -> (B, M, outs): logits, and with outs 4 their
        deviations before the softplus (predictor.OutcomeCNP.stats)."""
        z = self.enc((x - self.mean) / self.std)
        B, M = len(x), len(desc)
        q = torch.cat([z[:, None].expand(B, M, -1), desc[None].expand(B, M, -1), secs[:, None, None].expand(B, M, 1)], -1)
        return self.head(q)


def _secs_col(bands=T.BANDS) -> int:
    """outcome_inputs' log2(seconds) column (after gap); shifts if BANDS grows."""
    m = dict({k: 0.0 for k in T.MEAS}, frames=16.0)
    x = P.outcome_inputs(m, bands[0], 0.123, 7.654, None, bands, energy=True)
    (c,) = np.flatnonzero(np.isclose(x, np.log2(7.654)))
    return int(c)


SECS_COL = _secs_col()  # outcome_inputs' log2(seconds) column (after gap); the encoder gets the rest


def _split_u(seeds: np.ndarray) -> np.ndarray:
    """A fixed pseudo-random number in [0, 1) per session seed (Knuth's multiplicative hash)."""
    return (seeds.astype(np.uint64) * np.uint64(2654435761) % np.uint64(2 ** 32)) / 2 ** 32


GAP_SNR_DB, GAP_ROWS, GAP_FULL = 2.0, 30, 0.1


def gap_weights(rows, mode, bok, p, trn, k: float) -> np.ndarray:
    """Per row, 1 to 1 + k: how far off the predictions p of a burst's usability are in its group, the rows of its mode,
    channel and SNR (bins of GAP_SNR_DB) with GAP_ROWS or more in training. Past two standard errors, GAP_FULL off weighs
    fully. Without it a gap the rows do cover can stay: they are few among 1.4M, and a burst's codewords, up to 64
    terms of the loss, drown its one of usability. (#609's round 3: 8 of 12 members kept their start; 420 sessions at an
    edge read 62% where 21% worked.)"""
    # (a "random" channel goes by its Doppler spread, in octaves)
    chan = lambda r: r.get("kind") if r.get("kind") != "random" else f"2^{np.floor(np.log2(float(r['doppler'])))} Hz"  # noqa: E731
    key = [(m, chan(r), np.floor(float(r.get("snr") or 99) / GAP_SNR_DB)) for m, r in zip(mode, rows)]
    ids = {g: i for i, g in enumerate(dict.fromkeys(key))}
    g = np.array([ids[q] for q in key])
    tot = lambda v: np.bincount(g[trn], v[trn], len(ids))  # noqa: E731
    n = tot(np.ones(len(g)))
    y, q = tot(bok) / np.maximum(n, 1), tot(p) / np.maximum(n, 1)
    over = np.abs(q - y) - 2 * np.sqrt(q * (1 - q) / np.maximum(n, 1))
    w = np.where(n >= GAP_ROWS, 1 + k * np.clip(over / GAP_FULL, 0, 1), 1.0)
    names = list(ids)
    for i in np.argsort(-(w - 1) * n)[:12]:
        print(f"  gap: {T.MODES[names[i][0]]} {names[i][1]} {names[i][2] * GAP_SNR_DB:g} dB: {int(n[i])} rows, "
              f"{q[i]:.2f} for {y[i]:.2f}, weight {w[i]:.1f}")
    print(f"gap weights: {np.mean(w[g] > 1):.1%} of rows over 1, mean {w[g].mean():.2f}", flush=True)
    return w[g]


def train_labels(a):
    """The CNP on the outcomes themselves: each row queries the mode it tried
    (train_outcome's loss: the burst's usability, its codewords binomial),
    early stopping on held-out sessions.

    --init: a member continued from its predecessor on old plus new rows (#487): its weights and
    normalization, --lr, and the predecessor itself is the first candidate for the best validation loss, so
    the result is never worse than it there. The split is then by each session's seed alone
    (_split_u), so a session held out now stays held out in every later round; the first round from a
    member trained with the drawn split still validates on some sessions that member trained on."""
    x, mode, bok, dsent, dok, rows, bmask = T.load(a.data, energy=True)
    assert np.allclose(x[:200, SECS_COL], [np.log2(float(r["cand_seconds"])) for r in rows[:200]])
    secs = x[:, SECS_COL].copy()
    xe = np.delete(x, SECS_COL, axis=1)
    desc = np.array([descriptor(m) for m in T.MODES], dtype=np.float64)
    dmean, dstd = desc.mean(0), desc.std(0) + 1e-6
    hold = [m for m in a.hold.split(",") if m]
    seeds = np.array([int(r["seed"]) for r in rows])
    us = np.unique(seeds)
    te = np.isin(seeds, np.random.default_rng(0).choice(us, len(us) // 5, replace=False))
    rest = np.setdiff1d(us, seeds[te])
    va = np.isin(seeds, np.random.default_rng(1).choice(rest, len(rest) // 8, replace=False))
    if a.init:
        u = _split_u(seeds)
        te, va = u < 0.2, (u >= 0.2) & (u < 0.3)
    trn = ~te & ~va & ~np.isin(mode, [T.MODES.index(m) for m in hold])
    mean, std = xe[trn].mean(0), xe[trn].std(0) + 1e-6
    init = None
    if a.init:
        init = dict(np.load(a.init))
        assert str(init["kind"]) == "cnp" and [str(m) for m in init["modes"]] == list(T.MODES), a.init
        dmean, dstd, mean, std = init["dmean"], init["dstd"], init["p_mean"], init["p_std"]
    dev = torch.device(a.device)
    Tt = lambda v, dt=torch.float32: torch.tensor(v, dtype=dt, device=dev)  # noqa: E731
    D = Tt((desc - dmean) / dstd)
    torch.manual_seed(a.seed)
    net = CNP(xe.shape[1], desc.shape[1], mean, std, a.enc, a.z, a.head, 4 if a.sigma else 2).to(dev)
    if init is not None:
        sd = {k[2:]: torch.tensor(v) for k, v in init.items() if k.startswith("p_")}
        if a.sigma and len(sd["head.4.bias"]) == 2:  # its logits for the means; the deviations from SIGMA_START everywhere
            sd["head.4.weight"] = torch.cat([sd["head.4.weight"], torch.zeros_like(sd["head.4.weight"])])
            sd["head.4.bias"] = torch.cat([sd["head.4.bias"], torch.full((2,), float(np.log(np.expm1(SIGMA_START))))])
        net.load_state_dict(sd)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-4)

    def loss(sel_t):
        X, S, M, B, DS, DO, W = sel_t
        z = net.head(torch.cat([net.enc((X - net.mean) / net.std), D[M], S[:, None]], -1))
        lb = torch.nn.functional.binary_cross_entropy_with_logits(z[:, 0], B, weight=W)
        w = B * (DS > 0)
        lc = -(w * (DO * torch.nn.functional.logsigmoid(z[:, 1]) + (DS - DO) * torch.nn.functional.logsigmoid(-z[:, 1]))).mean()
        return lb + lc

    @torch.no_grad()
    def mean_loss(sel_t, n=65536):  # in parts: a large mix's held-out rows don't fit the memory share in one go
        size = len(sel_t[0])
        return sum(loss([t[i:i + n] for t in sel_t]).item() * min(n, size - i) for i in range(0, size, n)) / size

    weight = np.ones(len(mode))
    if a.gap_weight:
        assert init is not None, "--gap-weight: the gaps are --init's"
        with torch.no_grad():
            p = np.concatenate([torch.sigmoid(net.head(torch.cat(
                [net.enc((Tt(xe[i:i + 65536]) - net.mean) / net.std), D[Tt(mode[i:i + 65536], torch.long)],
                 Tt(secs[i:i + 65536])[:, None]], -1))[:, 0]).cpu().numpy() for i in range(0, len(mode), 65536)])
        weight = gap_weights(rows, mode, bok, p, trn, a.gap_weight)
    pack = lambda s: [Tt(xe[s]), Tt(secs[s]), Tt(mode[s], torch.long), Tt(bok[s]), Tt(dsent[s]), Tt(dok[s]), Tt(weight[s])]  # noqa: E731
    tr, vl, ts = pack(trn), pack(va), pack(te)
    best, state = float("inf"), None
    if init is not None:
        best, state = mean_loss(vl), {k: t.clone() for k, t in net.state_dict().items()}
        print(f"start validation {best:.4f}", flush=True)
    for ep in range(a.epochs):
        perm = torch.randperm(len(tr[0]), device=dev)
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            l = loss([t[b] for t in tr])
            opt.zero_grad()
            l.backward()
            opt.step()
        v = mean_loss(vl)
        if v < best:
            best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
        if ep % 10 == 0:
            print(f"epoch {ep:3d} train {l.item():.4f} validation {v:.4f} (best {best:.4f})", flush=True)
    net.load_state_dict(state)
    print(f"best validation {best:.4f}; held-out test {mean_loss(ts):.4f}")
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    np.savez(a.out, kind=np.array("cnp"), modes=np.array(T.MODES), bands=np.array(T.BANDS), desc=desc, dmean=dmean,
             dstd=dstd, secs_col=np.array(SECS_COL), energy_inputs=np.array(True), hold=np.array(hold),
             **{f"p_{k}": v for k, v in sd.items()})


def redescribe(src: str, out: str, add=()):
    """`src`'s CNP with every mode's descriptor row recomputed (descriptor:
    MODE_THRESHOLDS as they are now), weights and normalization kept: a
    mode's re-measured ladder reaches the model without a retrain. `add`:
    modes the model has no row for, appended with theirs (zero-shot: the
    head never saw them; a stopgap until a retrain, e.g. fsk32r62-r2/3,
    whose rate is past any CPM mode's it trained on)."""
    d = dict(np.load(src))
    assert str(d["kind"]) == "cnp", src
    modes = [str(m) for m in d["modes"]]
    bands = tuple(str(b) for b in d["bands"])
    new = np.array([descriptor(m, bands) for m in modes], dtype=d["desc"].dtype)
    print("changed:", [m for m, a, b in zip(modes, new, d["desc"]) if not np.array_equal(a, b)])
    add = [m for m in add if m not in modes]
    if add:
        new = np.concatenate([new, np.array([descriptor(m, bands) for m in add], dtype=new.dtype)])
        d["modes"] = np.array(modes + add)
        print("added:", add)
    np.savez(out, **dict(d, desc=new))


TEACHER_THREADS = 10  # of 12 members over 1.3M rows: 36 min on one, 3.4x faster on ten (a desktop's cores)


def extend(src: str, out: str, modes: bool):
    """`src`'s CNP with an input and a descriptor column for each single-carrier band it lacks, and with `modes` the
    rows of the single-carrier modes it lacks. The new weights are another band's (w48's for s24, s24's for s5), so nothing it
    says of the old modes changes and a burst heard in the new band reads as one heard in the other: where training starts from
    (--init)."""
    def one(d: dict, band: str, like: str) -> dict:
        bands = [str(b) for b in d["bands"]]
        assert str(d["kind"]) == "cnp" and band not in bands
        nb, col = len(bands), bands.index(like)
        # inputs: the band one-hot's place, from two inputs that differ in it alone
        m = dict({k: 0.0 for k in T.MEAS}, frames=16.0)
        at = np.flatnonzero(P.outcome_inputs(m, like, 0.0, 1.0, (m, "", 0.0), bands, energy=True)
                            != P.outcome_inputs(m, "", 0.0, 1.0, (m, "", 0.0), bands, energy=True))
        at = int(at[0]) - col
        d = dict(d)

        def grow(weight, mean, std, col, new):
            w = d[weight]
            d[weight] = np.insert(w, new, w[:, col] / d[std][col], axis=1).astype(np.float32)
            d[mean], d[std] = np.insert(d[mean], new, 0.0), np.insert(d[std], new, 1.0)

        assert int(d["secs_col"]) > at + nb
        grow("p_enc.0.weight", "p_mean", "p_std", at + col, at + nb)
        d["secs_col"] = np.array(int(d["secs_col"]) + 1)
        z, nd = d["p_enc.4.weight"].shape[0], d["desc"].shape[1]
        w = d["p_head.0.weight"]
        d["p_head.0.weight"] = np.insert(w, z + nd, w[:, z + nd - nb + col] / d["dstd"][nd - nb + col], axis=1).astype(np.float32)
        d["dmean"], d["dstd"] = np.append(d["dmean"], 0.0), np.append(d["dstd"], 1.0)
        d["desc"], d["bands"] = np.insert(d["desc"], nd, 0.0, axis=1), np.array([*bands, band])
        return d

    d = dict(np.load(src))
    for band, like in (("s24", "w48"), ("s5", "s24")):
        if band not in d["bands"]:
            d = one(d, band, like)
    more = [m for m in SINGLE if modes and m not in d["modes"]]
    if more:
        d["desc"] = np.concatenate([d["desc"], [descriptor(m, [str(b) for b in d["bands"]]) for m in more]])
        d["modes"] = np.array([*map(str, d["modes"]), *more])
        order = [list(d["modes"]).index(m) for m in T.MODES]  # (training wants them in this order)
        d["desc"], d["modes"] = d["desc"][order], d["modes"][order]
    np.savez(out, **d)


SIGMA_START = 0.3  # a deviation head's first answer
SIGMA_K = 2.0  # the bounds it is taught to get right: mean - k * deviation, k up to this
SIGMA_LOG = 0.01  # the weight of the deviations' own logs, for where P is 0 or 1 whatever k


def sigma_loss(out: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """--sigma's: the cross-entropy of the mean's P and of the lower bound's at a k drawn for each row, and a little of the log
    deviations' squared error. out, want: (B, M, 4), want's deviations as they are, out's before the softplus."""
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    sd = torch.nn.functional.softplus(out[..., 2:])
    k = SIGMA_K * torch.rand(len(out), 1, 1, device=out.device)
    logs = (sd + 1e-3).log() - (want[..., 2:] + 1e-3).log()
    return (bce(out[..., :2], want[..., :2].sigmoid()) + bce(out[..., :2] - k * sd, (want[..., :2] - k * want[..., 2:]).sigmoid())
            + SIGMA_LOG * logs.square().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?")
    ap.add_argument("--redescribe", metavar="NPZ", help="rewrite NPZ's descriptors (no training) into --out")
    ap.add_argument("--add", default="", help="--redescribe: modes to append a descriptor row for (zero-shot)")
    ap.add_argument("--extend", metavar="NPZ", help="NPZ with the single-carrier bands (extend), and the modes with --add single, into --out")
    ap.add_argument("--teacher", default=str(P.DATA / "outcome_predictor.npz"))
    ap.add_argument("--teacher-cpm", default="", help="the CPM modes' targets from this model instead")
    ap.add_argument("--teacher-polar", action="store_true",
                    help="--teacher-cpm also for the OFDM polar and ACK modes (polar controls are primed: docs/arq.md §3a)")
    ap.add_argument("--cpm-below", type=float, default=None,
                    help="--teacher-cpm only on rows whose snr_est is under this (ramped over 2 dB below it)")
    ap.add_argument("--legacy-cpm-spread", action="store_true",
                    help="the teachers see each row's CPM-measured spreads as 3.0 (legacy_cpm_spread)")
    ap.add_argument("--teacher-fast", default="",
                    help="every mode's targets from this model on rows measured as fast (--fast-ramp), on the rows' own inputs")
    ap.add_argument("--fast-ramp", default="4:6", help="LO:HI Hz of the row's spread_est: --teacher-fast from 0 at LO to 1 at HI")
    ap.add_argument("--fast-snr-min", type=float, default=None,
                    help="--teacher-fast only where the row's snr_est is at least this (ramped over 2 dB below): "
                         "under -10 dB slow fading can read SPREAD_MAX_HZ on CPM")
    ap.add_argument("--only-band", default="", help="the teacher's targets only on rows this band read, or read the burst before "
                    "(predictor.BANDS' names, s24, s5); --init's own on the rest, which so stays as it was")
    ap.add_argument("--rest", default="", help="--only-band: this model's targets on the rest, not --init's")
    ap.add_argument("--sigma", action="store_true", help="the teachers are ensembles: learn their mean and their members' "
                    "deviation apart (predictor.QUERY_LCB is taken at the query, DATA2G_OUTCOME_LCB not here)")
    ap.add_argument("--init",default="", help="start from this CNP's weights (--labels: see train_labels)")
    ap.add_argument("--lr", type=float, default=1e-3, help="learning rate (distillation, --labels)")
    ap.add_argument("--hold", default="", help="modes left out of training (zero-shot test)")
    ap.add_argument("--cond", default="", help="policy.COND_OFFSETS' spec, applied to the teacher's targets")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--enc", type=int, default=512)
    ap.add_argument("--z", type=int, default=256)
    ap.add_argument("--head", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--labels", action="store_true", help="train on the rows' outcomes (the tried mode's), not a teacher")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gap-weight", type=float, default=0.0, help="--labels --init: weigh the burst's usability up to 1 + "
                    "this in the groups of rows where --init misses it (gap_weights)")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.device.startswith("cuda"):  # the GPU is shared with the desktop
        torch.cuda.set_per_process_memory_fraction(0.12 if a.labels else 0.25)  # (--labels: three at a time)
    if a.redescribe:
        return redescribe(a.redescribe, a.out, [m for m in a.add.split(",") if m])
    if a.extend:
        return extend(a.extend, a.out, a.add == "single")
    if a.labels:
        return train_labels(a)
    x, *_, rows, _ = T.load(a.data, energy=True)
    teach = P.outcome_model(a.teacher)
    assert tuple(teach.modes) == T.MODES
    x_t = legacy_cpm_spread(x, rows) if a.legacy_cpm_spread else x  # what the teachers see
    if a.legacy_cpm_spread:
        print(f"legacy CPM spread: {np.mean(np.any(x_t != x, axis=1)):.1%} of rows changed for the teachers")
    def ask(model, x):
        """Its logits (DATA2G_OUTCOME_LCB applies), or --sigma, its means and deviations side by side. TEACHER_THREADS at
        once, each with its own BLAS threads (OPENBLAS_NUM_THREADS=1)."""
        f = (lambda v: np.concatenate(model.stats(v), -1).astype(np.float32)) if a.sigma else model
        with ThreadPoolExecutor(TEACHER_THREADS) as ex:
            return np.concatenate(list(ex.map(f, (x[i:i + 4096] for i in range(0, len(x), 4096)))))

    assert not (a.sigma and (a.teacher_cpm or a.teacher_fast or a.cond or a.hold)), "--sigma: not with these"
    z_t = ask(teach, x_t)
    n = len(T.MODES)
    if a.teacher_cpm:  # the CPM modes' columns from another teacher; the rest stay the main teacher's
        tc = P.outcome_model(a.teacher_cpm)
        assert tuple(tc.modes) == T.MODES
        zc = np.concatenate([tc(x_t[i:i + 4096]) for i in range(0, len(x), 4096)])
        cols = [k for k, m in enumerate(T.MODES) if m not in SUBMODES or (a.teacher_polar and ("ack" in m or "polar" in m))]
        cols += [n + k for k in cols]
        if a.cpm_below is not None:  # only where the row's snr_est is under it (a 2 dB ramp up to it)
            snr_est = np.array([float(r["snr_est"]) for r in rows])
            w = np.clip((a.cpm_below - snr_est) / 2, 0, 1)[:, None]
            z_t[:, cols] = w * zc[:, cols] + (1 - w) * z_t[:, cols]
            print(f"CPM teacher weight: mean {w.mean():.3f}, full on {np.mean(w == 1):.1%} of rows")
        else:
            z_t[:, cols] = zc[:, cols]
        print(f"CPM columns from {a.teacher_cpm}: {[T.MODES[k] for k in cols[:len(cols) // 2]]}")
    if a.teacher_fast:  # every column, where the row's own spread_est says fast (the teacher on the real inputs)
        tf = P.outcome_model(a.teacher_fast)
        assert tuple(tf.modes) == T.MODES
        zf = np.concatenate([tf(x[i:i + 4096]) for i in range(0, len(x), 4096)])
        lo, hi = (float(v) for v in a.fast_ramp.split(":"))
        spread = np.array([float(r["spread_est"]) for r in rows])
        w = np.clip((spread - lo) / (hi - lo), 0, 1)[:, None]
        if a.fast_snr_min is not None:
            snr_est = np.array([float(r["snr_est"]) for r in rows])
            w = w * np.clip((snr_est - a.fast_snr_min + 2) / 2, 0, 1)[:, None]
        z_t = w * zf + (1 - w) * z_t
        print(f"fast teacher {a.teacher_fast}: weight mean {w.mean():.3f}, full on {np.mean(w == 1):.1%} of rows")
    if a.only_band:
        other = np.array([a.only_band not in (r["band"], r["prev_band"]) for r in rows])
        z_t[other] = ask(P.outcome_model(a.rest or a.init), x[other])
        print(f"{a.only_band}: the teacher's on {1 - other.mean():.1%} of rows")
    if a.cond:  # the shifter's conditional offsets (policy.COND_OFFSETS), on each row's own spread_est
        spread = np.array([float(r["spread_est"]) for r in rows])
        snr_est = np.array([float(r["snr_est"]) for r in rows])
        for e in a.cond.split(";"):
            lo, hi, m, off = e.split(":")
            sel = (spread >= float(lo)) & (snr_est < float(hi))
            z_t[sel, T.MODES.index(m)] += float(off)
            print(f"cond {e}: {sel.mean():.1%} of rows")
    assert np.allclose(x[:200, SECS_COL], [np.log2(float(r["cand_seconds"])) for r in rows[:200]])
    secs = x[:, SECS_COL].copy()
    xe = np.delete(x, SECS_COL, axis=1)
    hold = [m for m in a.hold.split(",") if m]
    keep = np.array([m not in hold for m in T.MODES])
    desc = np.array([descriptor(m) for m in T.MODES], dtype=np.float64)
    dmean, dstd = desc.mean(0), desc.std(0) + 1e-6
    seeds = np.array([int(r["seed"]) for r in rows])
    us = np.unique(seeds)
    te = np.isin(seeds, np.random.default_rng(0).choice(us, len(us) // 5, replace=False))
    trn = ~te
    mean, std = xe[trn].mean(0), xe[trn].std(0) + 1e-6
    init = None
    if a.init:  # start from a CNP: its weights, input and descriptor normalization (descriptors as they are now)
        init = dict(np.load(a.init))
        assert str(init["kind"]) == "cnp" and [str(m) for m in init["modes"]] == list(T.MODES), a.init
        dmean, dstd = init["dmean"], init["dstd"]
        mean, std = init["p_mean"], init["p_std"]
    descn = (desc - dmean) / dstd
    dev = torch.device(a.device)
    Tt = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)  # noqa: E731
    X, S = Tt(xe[trn]), Tt(secs[trn])
    # targets (B, M, 2): P(usable), P(codeword) per mode
    if a.sigma:  # the targets themselves, (B, M, 4): both logits' means, both deviations
        Yk = Tt(np.stack(np.split(z_t[trn], 4, -1), -1))
    else:
        Yk = Tt(np.stack([1 / (1 + np.exp(-z_t[trn, :n])), 1 / (1 + np.exp(-z_t[trn, n:]))], -1)[:, keep])
    Dk = Tt(descn[keep])
    torch.manual_seed(1)
    net = CNP(xe.shape[1], desc.shape[1], mean, std, a.enc, a.z, a.head, 4 if a.sigma else 2).to(dev)
    if init is not None:
        sd = {k[2:]: torch.tensor(v) for k, v in init.items() if k.startswith("p_")}
        if a.sigma and len(sd["head.4.bias"]) == 2:  # its logits for the means; the deviations from SIGMA_START everywhere
            sd["head.4.weight"] = torch.cat([sd["head.4.weight"], torch.zeros_like(sd["head.4.weight"])])
            sd["head.4.bias"] = torch.cat([sd["head.4.bias"], torch.full((2,), float(np.log(np.expm1(SIGMA_START))))])
        net.load_state_dict(sd)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    for ep in range(a.epochs):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            out = net(X[b], S[b], Dk)
            loss = sigma_loss(out, Yk[b]) if a.sigma else torch.nn.functional.binary_cross_entropy_with_logits(out, Yk[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"epoch {ep:3d} loss {loss.item():.4f}", flush=True)
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    np.savez(a.out, kind=np.array("cnp"), modes=np.array(T.MODES), bands=np.array(T.BANDS), desc=desc, dmean=dmean,
             dstd=dstd, secs_col=np.array(SECS_COL), energy_inputs=np.array(True), hold=np.array(hold),
             **{f"p_{k}": v for k, v in sd.items()})
    with torch.no_grad():  # (in small pieces: 4096 rows at once ran past the memory cap above, before the model was saved)
        xt, st, dt = xe[te], secs[te], Tt(descn)
        zs = torch.cat([net(Tt(xt[i:i + 512]), Tt(st[i:i + 512]), dt).cpu() for i in range(0, len(xt), 512)]).numpy()
    if a.sigma:
        sd_t, sd_s = z_t[te, 2 * n:], np.logaddexp(0, zs[..., 2:])
        sd_s = np.concatenate([sd_s[..., 0], sd_s[..., 1]], -1)
        mu_s = np.concatenate([zs[..., 0], zs[..., 1]], -1)
        edge = np.abs(z_t[te, :2 * n]) < 3  # where P is in 0.05..0.95, and a deviation moves it
        ls, lt = np.log(sd_s[edge]), np.log(sd_t[edge])
        print(f"deviations where P is 0.05..0.95: median {np.exp(np.median(lt)):.3f}, R2 of their log {1 - np.var(ls - lt) / np.var(lt):.3f}")
        for k in (0, 0.5, 1, 2):
            d = np.abs(1 / (1 + np.exp(k * sd_s - mu_s)) - 1 / (1 + np.exp(k * sd_t - z_t[te, :2 * n])))
            print(f"  at k {k}: mean |dP| {d.mean():.4f}, {d[edge].mean():.4f} there")
        z_t, zs = z_t[:, :2 * n] - P.QUERY_LCB * z_t[:, 2 * n:], np.stack(np.split(mu_s - P.QUERY_LCB * sd_s, 2, -1), -1)
    pt = 1 / (1 + np.exp(-z_t[te]))
    ps = 1 / (1 + np.exp(-zs))
    pj_t, pj_s = pt[:, :n] * pt[:, n:], ps[..., 0] * ps[..., 1]
    err = np.abs(pj_s - pj_t).mean(0)
    print(f"held-out rows: mean |dP(codeword)| against the teacher, trained modes {err[keep].mean():.4f}")
    ofdm = np.array([m in SUBMODES for m in T.MODES])
    print(f"  OFDM modes {err[keep & ofdm].mean():.4f} (max {err[keep & ofdm].max():.4f}), CPM {err[~ofdm].mean():.4f}")
    for m in hold:
        k = T.MODES.index(m)
        print(f"  held-out mode {m:16s} {err[k]:.4f}  (teacher mean P {pj_t[:, k].mean():.3f}, cnp {pj_s[:, k].mean():.3f})")
    worst = np.argsort(err)[::-1][:5]
    print("  worst trained:", ", ".join(f"{T.MODES[k]} {err[k]:.4f}" for k in worst if keep[k]))


if __name__ == "__main__":
    main()
