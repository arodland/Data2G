"""Neural channel estimator / receiver on nn_rx_data grids (GPU study, not the live path).

Two heads on one dilated 2-D ResNet over the burst's (symbol, carrier) grid:
- "ce": a correction to the LMMSE h and a log-variance per cell, through the exact demapper
  (constellation.llr in torch). Stays a channel estimator: it could feed DD and the HARQ buffers.
- "rx": the bits' LLRs directly (Sionna/DeepRx neural receiver).
Both train on BCE against the coded bits, i.e. they maximize BMI (scripts/eq_floor.py's metric).

    python -m scripts.nn_rx_train train --data runs/nnrx/train --head ce --out runs/nnrx/ce.pt
    python -m scripts.nn_rx_train eval --model runs/nnrx/ce.pt --data runs/nnrx/val_mpd ...
"""

import argparse
import os
import pickle
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data2g import constellation
from data2g.config import SUBMODES

DEV = os.environ.get("NNRX_DEV", "cuda")
MODES = ("w48-qpsk-r1/2", "w48-16qam-r1/2")
M_MAX = 4
N_IN = 14


FIELDS = ("y", "h", "kind", "x", "bits", "h_l", "mse_l", "var_l")


def load(paths, genie=True):
    """(genie False: without the true channel, a fifth less memory.) Buckets {(mode, T): dict of stacked numpy arrays} from one or more nn_rx_data dirs, a file at a time (the
    pickles are tens of GB; fields training doesn't use are dropped)."""
    parts = defaultdict(list)
    for p in paths:
        with open(f"{p}/bursts.pkl", "rb") as fh:
            rs = pickle.load(fh)
        by = defaultdict(list)
        for r in rs:
            if not r["sync_fail"]:
                by[(r["draw"]["mode"], r["y"].shape[0])].append(r)
        del rs
        for k, group in by.items():
            b = {f: np.stack([r[f] for r in group]) for f in FIELDS if genie or f != "h"}
            b["n0"] = np.array([r["n0"] for r in group], dtype=np.float32)
            b["clip"] = np.array([r["clip_ratio"] for r in group], dtype=np.float32)
            b["draw"] = [r["draw"] for r in group]
            b["seed"] = [r["seed"] for r in group]
            parts[k].append(b)
        del by
    out = {}
    for k, bs in parts.items():
        out[k] = {f: (sum((b[f] for b in bs), []) if f in ("draw", "seed") else np.concatenate([b[f] for b in bs]))
                  for f in bs[0]}
    return out


def to_dev(b, idx, rows=slice(None)):
    """Bursts `idx` of bucket b on the device (`rows`: those rows of each)."""
    t = {}
    b = {k: v[:, rows] if k in FIELDS else v for k, v in b.items()}  # (views: indexed below)
    for f in ("y", "h", "x", "h_l"):
        if f not in b:  # (training: load(genie=False))
            continue
        t[f] = torch.from_numpy(b[f][idx]).to(DEV)
    for f in ("mse_l", "var_l", "n0", "clip"):
        t[f] = torch.from_numpy(b[f][idx]).to(DEV).float()
    t["kind"] = torch.from_numpy(b["kind"][idx]).to(DEV).long()
    t["bits"] = torch.from_numpy(b["bits"][idx]).to(DEV).float()
    return t


def features(t, pilot_only=False, pos=True, robust=False):
    """(B, N_IN, T, nc) inputs, everything scaled by the burst's pilot power. `pilot_only`: the data cells'
    y hidden (ablation: what the net gets from them, as DD does)."""
    y, kind, x, h_l = t["y"], t["kind"], t["x"], t["h_l"]
    if pilot_only:
        y = torch.where(kind == 0, torch.zeros_like(y), y)
    pil, dat = (kind == 1).float(), (kind == 0).float()
    ls = torch.where(kind == 1, y / torch.where(kind == 1, x, torch.ones_like(x)), torch.zeros_like(y))
    p = (ls.abs() ** 2 * pil).sum((1, 2)) / pil.sum((1, 2))
    if robust:  # the median carrier's pilot power, and amplitudes limited: a tone on a few carriers neither
        # rescales the burst nor fills the group norms' statistics
        n_k = pil.sum(1)
        p_k = (ls.abs() ** 2 * pil).sum(1) / n_k.clamp_min(1)
        p = torch.where(n_k > 0, p_k, p[:, None]).median(1).values
    s = p.clamp_min(1e-12).rsqrt()[:, None, None]
    ys, lss, hls = y * s, ls * s, h_l * s
    if robust:
        ys, lss, hls = (z * (4.0 / z.abs().clamp_min(4.0)) for z in (ys, lss, hls))
    s2 = s**2
    n0 = (t["n0"][:, None, None] * s2).clamp_min(1e-6)
    lmse = torch.log((t["mse_l"] * s2).clamp_min(1e-6)) * dat
    lvar = torch.log((t["var_l"] * s2).clamp_min(1e-6)) * dat
    T, K = y.shape[1:]
    tpos = torch.linspace(-1, 1, T, device=y.device)[None, :, None].expand_as(ls.real)
    kpos = torch.linspace(-1, 1, K, device=y.device)[None, None, :].expand_as(ls.real)
    feats = [ys.real, ys.imag, lss.real, lss.imag, hls.real, hls.imag, lmse, lvar, pil, dat,
             (kind == 2).float(), torch.log(n0).expand_as(ls.real)] + ([tpos, kpos] if pos else [])
    return torch.stack(feats, 1).float(), s


@torch.no_grad()
def soft_features(t, s, mode):
    """(B, 4, T, nc): what each cell says about the channel given today's estimate, so a small net needn't learn the
    constellation. With m = E[x | y, h_l] and e = E|x|^2 (a pilot's are known): m* y - e h_l, the pull on h (a
    decision-directed step before its smoothing), e, its weight, and |m|^2 / e, how sure the symbol is."""
    y, h = t["y"], t["h_l"]
    pts, _ = points(mode)
    m, e = torch.zeros_like(y), torch.zeros_like(y.real)
    dat, known = t["kind"] == 0, t["kind"] == 1
    yd, hd, v = y[dat], h[dat], (t["var_l"] + t["mse_l"])[dat].clamp_min(1e-9)
    p = torch.softmax(-(yd[:, None] - hd[:, None] * pts).abs() ** 2 / v[:, None], -1)
    m[dat], e[dat] = (p * pts).sum(-1), (p * pts.abs() ** 2).sum(-1)
    m[known], e[known] = t["x"][known].to(m.dtype), t["x"][known].abs().float() ** 2
    g = (m.conj() * y - e * h) * s
    g = g * (4.0 / g.abs().clamp_min(4.0))  # (limited as features' robust inputs)
    return torch.stack([g.real, g.imag, e, m.abs() ** 2 / e.clamp_min(1e-6)], 1).float()


class Block(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)
        self.c1 = nn.Conv2d(c, c, 3, padding=dil, dilation=dil)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.gelu(self.n2(self.c1(F.gelu(self.n1(x))))))


class Net(nn.Module):
    def __init__(self, head, c=64, dils=((1, 1),) * 10, pilot_only=False, pos=True, robust=False):
        super().__init__()
        self.head, self.pilot_only, self.pos, self.robust = head, pilot_only, pos, robust
        self.inp = nn.Conv2d(N_IN if pos else N_IN - 2, c, 3, padding=1)
        self.blocks = nn.Sequential(*[Block(c, d) for d in dils])
        n_out = 3 if head == "ce" else M_MAX * len(MODES)
        self.out = nn.Conv2d(c, n_out, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, f):
        return self.out(self.blocks(self.inp(f)))


class Conv(nn.Conv2d):
    """nn.Conv2d, a dilated full 3x3 done as a plain one on each of the d0 x d1 interleaved grids (the same result):
    MIOpen's own dilated kernel takes 30x the plain one's time (runs/prof.py, 2026-12-18)."""

    def forward(self, x):
        d0, d1 = self.dilation
        if (d0, d1) == (1, 1) or self.groups > 1:
            return super().forward(x)
        b, c, r, k = x.shape
        x = F.pad(x, (0, -k % d1, 0, -r % d0))
        rr, kk = x.shape[2] // d0, x.shape[3] // d1
        x = x.view(b, c, rr, d0, kk, d1).permute(0, 3, 5, 1, 2, 4).reshape(b * d0 * d1, c, rr, kk)
        x = F.conv2d(x, self.weight, self.bias, padding=1)
        x = x.view(b, d0, d1, -1, rr, kk).permute(0, 3, 4, 1, 5, 2).reshape(b, -1, rr * d0, kk * d1)
        return x[:, :, :r, :k]


class Student(nn.Module):
    """A small "ce" net with no normalization (Net's group norm averages over the whole burst, so its output depends
    on the burst's length and it can't run on part of one) and ReLU. `sep`: separable convolutions with that kernel
    (0: full 3x3). Each block starts as the identity (its last layer zero). `ctx`, how it sees past its layers'
    reach (the burst's spread, delays and noise): "" not at all; "gn" group norms, as Net; "pool" the whole burst's
    mean features, "win" their mean over WIN rows either side and every carrier (fixed reach: a part of a burst gives
    the same result), added back through a layer before the first and the middle block. `dil`: each block's first
    layer spread by DIL, so six blocks of 3x3 see the whole band (27 carriers either side; 13 without).
    `patch`: (rows, carriers) folded into the channels, so 2 x 2 gives twice the channels for the same arithmetic."""

    WIN = 24  # rows: 4 frames
    DIL = ((1, 1), (1, 4), (2, 8), (1, 2), (4, 4), (1, 1))  # (rows, carriers), cycled over the blocks

    def __init__(self, c, blocks, sep=0, ctx="", dil=False, soft=False, patch=(1, 1)):
        super().__init__()
        self.head, self.pilot_only, self.pos, self.robust = "ce", False, False, True
        self.shape, self.ctx = (c, blocks, sep, ctx, dil, soft, patch), ctx
        self.soft = soft  # takes soft_features too
        self.n = nn.ModuleList(nn.GroupNorm(8, c) for _ in range(2 * blocks)) if ctx == "gn" else None
        self.p = nn.ModuleDict({str(i): nn.Sequential(nn.Conv2d(c, c, 1), nn.ReLU(), nn.Conv2d(c, c, 1))
                                for i in sorted({0, blocks // 2})}) if ctx in ("pool", "win") else {}

        def conv(d=(1, 1)):
            k = sep or 3
            m = Conv(c, c, k, padding=(k // 2 * d[0], k // 2 * d[1]), dilation=d, groups=c if sep else 1)
            return nn.Sequential(m, nn.Conv2d(c, c, 1)) if sep else m
        self.patch, n_p = patch, patch[0] * patch[1]
        self.win = self.WIN // patch[0]
        self.inp = nn.Conv2d((N_IN - 2 + 4 * soft) * n_p, c, 3, padding=1)
        self.a = nn.ModuleList(conv(self.DIL[i % len(self.DIL)] if dil else (1, 1)) for i in range(blocks))
        self.b = nn.ModuleList(conv() for _ in range(blocks))
        self.out = nn.Conv2d(c, 3 * n_p, 1)
        for m in [*self.b, self.out]:
            last = m[-1] if sep and m is not self.out else m
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, x):
        (pr, pk), (n, _, rows, cols) = self.patch, x.shape
        x = F.pad(x, (0, -cols % pk, 0, -rows % pr))
        r, k = x.shape[2] // pr, x.shape[3] // pk
        x = x.view(n, -1, r, pr, k, pk).permute(0, 1, 3, 5, 2, 4).reshape(n, -1, r, k)
        x = self.inp(x)
        for i, (a, b) in enumerate(zip(self.a, self.b)):
            if str(i) in self.p:
                m = x.mean(3, keepdim=True)
                m = m.mean(2, keepdim=True) if self.ctx == "pool" else F.avg_pool2d(
                    m, (2 * self.win + 1, 1), 1, (self.win, 0), count_include_pad=False)
                x = x + self.p[str(i)](m)
            if self.n is None:
                x = x + b(F.relu(a(F.relu(x))))
            else:
                x = x + b(F.relu(self.n[2 * i + 1](a(F.relu(self.n[2 * i](x))))))
        x = self.out(x).view(n, 3, pr, pk, r, k).permute(0, 1, 4, 2, 5, 3).reshape(n, 3, r * pr, k * pk)
        return x[:, :, :rows, :cols]


class TwoPass(nn.Module):
    """Two Students in turn: the second starts from the first's estimate in place of the LMMSE's, so from better
    guesses at the symbols (10 Hz fading, where the LMMSE's are poor)."""

    def __init__(self, first, second):
        super().__init__()
        self.head, self.shape = "ce", ("two", first, second)
        self.first, self.second = Student(*first), Student(*second)


def student(*shape):
    return TwoPass(*shape[1:]) if shape[0] == "two" else Student(*shape)


_PTS = {}


def points(mode):
    if mode not in _PTS:
        pts = constellation.load(SUBMODES[mode].constellation)
        m = int(np.log2(len(pts)))
        _PTS[mode] = (torch.tensor(pts, dtype=torch.complex64, device=DEV),
                      torch.tensor(constellation.label_bits(m), dtype=torch.float32, device=DEV))
    return _PTS[mode]


def llr_exact(y, h, var, mode):
    """(..., m) log P0/P1, as constellation.llr."""
    pts, lab = points(mode)
    d = -(y[..., None] - h[..., None] * pts).abs() ** 2 / var[..., None]
    # per bit over each half's indices: a (..., m, 2^m) masked copy was 1.26 GB a batch on 256l
    return torch.stack([torch.logsumexp(d[..., lab[:, i] == 0], -1) - torch.logsumexp(d[..., lab[:, i] == 1], -1)
                        for i in range(lab.shape[1])], -1)


def inputs(net, t, mode):
    """(what `net` takes for batch t of one mode, the scale s)."""
    f, s = features(t, net.pilot_only, net.pos, net.robust)
    return (torch.cat([f, soft_features(t, s, mode)], 1) if getattr(net, "soft", False) else f), s


def estimate(net, t, mode, passes=None):
    """A "ce" net's (h, variance, scale s), the first two in the burst's scaled units (h / s, variance / s^2 are the
    receiver's). `passes`, a list: gets each pass's (h, variance)."""
    if isinstance(net, TwoPass):
        h, v, s = estimate(net.first, t, mode, passes)
        z = s * s
        t = dict(t, h_l=(h / s).detach(), var_l=(v / z).detach(), mse_l=torch.zeros_like(v))
        net = net.second
    f, s = inputs(net, t, mode)
    o = net(f)
    h = t["h_l"] * s + torch.complex(o[:, 0], o[:, 1])
    v = ((t["var_l"] + t["mse_l"]) * s**2 * torch.exp(o[:, 2].clamp(-8, 8))).clamp_min(1e-9)
    if passes is not None:
        passes.append((h, v))
    return h, v, s


def run(net, t, mode, arm):
    """(B, T, nc, m) LLRs on every cell (only data cells mean anything)."""
    if arm == "lmmse":
        return llr_exact(t["y"], t["h_l"], (t["var_l"] + t["mse_l"]).clamp_min(1e-9), mode)
    if arm == "genie":
        h = t["h"]
        return llr_exact(t["y"], h, t["n0"][:, None, None] + t["clip"][:, None, None] * h.abs() ** 2, mode)
    if net.head == "ce":
        h, v, s = estimate(net, t, mode)
        return llr_exact(t["y"] * s, h, v, mode)
    f, s = inputs(net, t, mode)
    o = net(f)
    m = SUBMODES[mode].bits_per_cu
    i = MODES.index(mode)
    return o[:, i * M_MAX:i * M_MAX + m].permute(0, 2, 3, 1)


def bce(llr, t):
    """Mean over data bits of log2(1 + exp(-(1-2b) L)), in bits."""
    dat = (t["kind"] == 0)[..., None].float()
    z = (1 - 2 * t["bits"]) * llr
    return (F.softplus(-z) * dat).sum() / (dat.sum() * llr.shape[-1]) / np.log(2)


def bmi_burst(llr, t):
    """Per-burst BMI with the best single LLR scale (eq_floor.bmi)."""
    dat = (t["kind"] == 0)[..., None].float()
    z = (1 - 2 * t["bits"]) * llr
    n = dat.sum((1, 2, 3)) * llr.shape[-1]
    best = None
    for a in np.geomspace(0.05, 20, 49):
        v = 1 - (F.softplus(-a * z) * dat).sum((1, 2, 3)) / n / np.log(2)
        best = v if best is None else torch.maximum(best, v)
    return best


def batches(data, bs, rng, shuffle=True, crop=0):
    """(bucket, burst indices) batches of about bs x 100 rows (`crop`: counting only that many rows of each burst)."""
    items = []
    for k, b in data.items():
        n = len(b["n0"])
        idx = rng.permutation(n) if shuffle else np.arange(n)
        step = max(1, bs * 100 // min(b["y"].shape[1], crop or 10**9))
        items += [(k, idx[i:i + step]) for i in range(0, n, step)]
    if shuffle:
        rng.shuffle(items)
    return items


def train(a):
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("NN_VRAM_FRACTION", "0.45")))  # of the desktop's 16 GB: 8 at most in all
    data = load(a.data, genie=False)
    val = load(a.val) if a.val else None
    net = Net(a.head, c=a.width, pilot_only=a.pilot_only, pos=not a.no_pos, robust=a.robust).to(DEV)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=DEV)["state"])
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params, "
          f"{sum(len(b['n0']) for b in data.values())} bursts", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    steps = a.epochs * len(batches(data, a.bs, rng))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    for ep in range(a.epochs):
        net.train()
        t0, tot, n = time.time(), 0.0, 0
        for (mode, _), idx in batches(data, a.bs, rng):
            t = to_dev(data[(mode, _)], idx)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.head == "rx"):
                llr = run(net, t, mode, "nn")
            loss = bce(llr.float(), t)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            n += 1
        msg = f"ep {ep} loss {tot / n:.4f} {time.time() - t0:.0f}s"
        if val:
            r = evaluate(net, val)
            msg += " | " + " ".join(f"{k}: nn {v['nn']:.4f} lmmse {v['lmmse']:.4f}" for k, v in r.items())
        print(msg, flush=True)
        torch.save(dict(state=net.state_dict(), head=a.head, width=a.width, pilot_only=a.pilot_only, pos=not a.no_pos,
                        robust=a.robust), a.out)


@torch.no_grad()
def evaluate(net, data, arms=("nn", "lmmse")):
    """{mode: {arm: mean per-burst BMI}}."""
    if net is not None:
        net.eval()
    acc = defaultdict(lambda: defaultdict(list))
    for (mode, T), idx in batches(data, 64, None, shuffle=False):
        t = to_dev(data[(mode, T)], idx)
        for arm in arms:
            acc[mode][arm].append(bmi_burst(run(net, t, mode, arm).float(), t).cpu().numpy())
    return {m: {arm: float(np.mean(np.concatenate(v))) for arm, v in d.items()} for m, d in acc.items()}


def load_net(ck):
    if "student" in ck:
        net = student(*ck["student"]).to(DEV)
        net.load_state_dict(ck["state"])
        return net
    net = Net(ck["head"], c=ck["width"], pilot_only=ck.get("pilot_only", False), pos=ck.get("pos", True),
              robust=ck.get("robust", False)).to(DEV)
    net.load_state_dict(ck["state"])
    return net


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--val", nargs="*", default=None)
    t.add_argument("--head", choices=("ce", "rx"), default="ce")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--bs", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--width", type=int, default=64)
    t.add_argument("--pilot-only", action="store_true")
    t.add_argument("--robust", action="store_true", help="tone-robust input scaling (features)")
    t.add_argument("--init", help="a checkpoint to continue from")
    t.add_argument("--no-pos", action="store_true", help="no position features (bursts longer than trained)")
    e = sub.add_parser("eval")
    e.add_argument("--model", nargs="*", default=[])
    e.add_argument("--data", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        nets = []
        for p in a.model:
            ck = torch.load(p, map_location=DEV)
            net = load_net(ck)
            nets.append((p, net))
        for d in a.data:
            data = load([d])
            base = evaluate(None, data, arms=("lmmse", "genie"))
            line = {m: dict(v) for m, v in base.items()}
            for p, net in nets:
                for m, v in evaluate(net, data, arms=("nn",)).items():
                    line[m][p.split("/")[-1]] = v["nn"]
            for m, v in line.items():
                print(d, m, " ".join(f"{k} {x:.4f}" for k, x in v.items()), flush=True)


if __name__ == "__main__":
    main()
