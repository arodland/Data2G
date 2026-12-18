"""Students of nn_rx_train's teacher (docs/neural-estimator-plan.md phase 2), all trained at once on the same batches:
each size distilled (the true bits, the teacher's bit probabilities, its h and variance) and from scratch (the true
bits alone), so distilled against scratch is paired to the batch.

    python -m scripts.nn_rx_distill --teacher runs/nnrx/t2.pt --data ... --val runs/nnrx/dec_mpd ... --out runs/nnrx/s2
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from scripts import nn_rx_train as T

SIZES = {"f32x10": (32, 10, 0), "f32x6": (32, 6, 0), "f24x6": (24, 6, 0), "f16x6": (16, 6, 0), "s32x6": (32, 6, 5),
         "s24x4": (24, 4, 5), **{f"f24x6-{c}": (24, 6, 0, c) for c in ("gn", "pool", "win")},
         "f24x6-gn-d": (24, 6, 0, "gn", True), "f24x6-win-d": (24, 6, 0, "win", True),
         "s32x6-win-d": (32, 6, 5, "win", True), "s48x6-win-d": (48, 6, 5, "win", True),
         "f64x10-gn": (64, 10, 0, "gn")}  # (the last: the teacher's own shape, to judge the schedule by)
W_SOFT, W_EST = 0.5, 0.05  # the teacher's bits' share of the bit loss; the weight of matching its h and variance


def estimate(net, t, f, s):
    """The net's (h, var) in the burst's scaled units (nn_rx_train.run's "ce" head)."""
    o = net(f)
    h = t["h_l"] * s + torch.complex(o[:, 0], o[:, 1])
    return h, ((t["var_l"] + t["mse_l"]) * s**2 * torch.exp(o[:, 2].clamp(-8, 8))).clamp_min(1e-9)


def soft_bce(llr, t, want):
    """Cross-entropy of LLRs log P0/P1 against the teacher's, in bits, over the data cells."""
    dat = (t["kind"] == 0)[..., None].float()
    p1 = torch.sigmoid(-want)
    return ((F.softplus(-llr) * (1 - p1) + F.softplus(llr) * p1) * dat).sum() / (dat.sum() * llr.shape[-1]) / np.log(2)


def est_loss(h, v, ht, vt, t):
    """KL of the teacher's Gaussian for h from the student's, per data cell (capped: deep fades' ratios run away)."""
    dat = (t["kind"] == 0).float()
    k = torch.log(v / vt) + (vt + (h - ht).abs() ** 2) / v - 1
    return (k.clamp_max(20) * dat).sum() / dat.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", nargs="+", default=list(SIZES)[:6], choices=list(SIZES))
    ap.add_argument("--kinds", nargs="+", default=["distil", "scratch"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    teacher = T.load_net(torch.load(a.teacher, map_location=T.DEV)).eval()
    data = T.load(a.data, genie=False)
    val = {v.rstrip("/").split("/")[-1]: T.load([v], genie=False) for v in a.val}
    rng = np.random.default_rng(1)
    steps = a.epochs * len(T.batches(data, a.bs, rng))
    st = {}
    for size in a.sizes:
        for kind in a.kinds:
            torch.manual_seed(0)  # (the pair starts from the same weights)
            net = T.Student(*SIZES[size]).to(T.DEV)
            opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
            st[f"{size}-{kind}"] = [net, opt, torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05), 0.0]
    print(f"{sum(len(b['n0']) for b in data.values())} bursts, {steps} steps, {len(st)} students", flush=True)

    def score():
        """{set: {net: mean over modes of BMI}}"""
        out = {}
        for v, d in val.items():
            base = T.evaluate(teacher, d)
            row = {k: float(np.mean([m[k] for m in base.values()])) for k in ("lmmse", "nn")}
            for n, (net, *_) in st.items():
                row[n] = float(np.mean([m["nn"] for m in T.evaluate(net, d, arms=("nn",)).values()]))
                net.train()
            out[v] = row
        return out

    for ep in range(a.epochs):
        t0, n = time.time(), 0
        for x in st.values():
            x[3] = 0.0
        for key, idx in T.batches(data, a.bs, rng):
            t = T.to_dev(data[key], idx)
            f, s = T.features(t, pos=False, robust=True)
            with torch.no_grad():
                ft = f if teacher.robust and not teacher.pos else T.features(t, teacher.pilot_only, teacher.pos, teacher.robust)[0]
                st_ = s if teacher.robust else T.features(t, teacher.pilot_only, teacher.pos, teacher.robust)[1]
                ht, vt = estimate(teacher, t, ft, st_)
                ht, vt = ht / st_ * s, vt / st_**2 * s**2
                want = T.llr_exact(t["y"] * s, ht, vt, key[0])
            for name, x in st.items():
                h, v = estimate(x[0], t, f, s)
                llr = T.llr_exact(t["y"] * s, h, v, key[0])
                loss = hard = T.bce(llr, t)
                if name.endswith("distil"):
                    loss = (1 - W_SOFT) * hard + W_SOFT * soft_bce(llr, t, want) + W_EST * est_loss(h, v, ht, vt, t)
                x[1].zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(x[0].parameters(), 1.0)
                x[1].step()
                x[2].step()
                x[3] += hard.detach()
            n += 1
            if n % 1000 == 0:
                print(f"   step {n} {time.time() - t0:.0f}s", flush=True)
        print(f"ep {ep} {time.time() - t0:.0f}s  bits loss: " + " ".join(f"{k} {float(x[3]) / n:.4f}" for k, x in st.items()), flush=True)
        for name, x in st.items():
            torch.save(dict(state=x[0].state_dict(), student=x[0].shape), f"{a.out}_{name}.pt")
        r = score()
        for v, row in r.items():
            gain = row["nn"] - row["lmmse"]
            print(f"   {v:16s} lmmse {row['lmmse']:.4f} teacher {row['nn']:.4f} | share of its gain: " + " ".join(
                f"{k} {(row[k] - row['lmmse']) / gain:5.0%}" for k in st), flush=True)


if __name__ == "__main__":
    main()
