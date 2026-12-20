"""Students of nn_rx_train's teacher (docs/neural-estimator-plan.md phase 2), all trained at once on the same batches:
each size distilled (the true bits, the teacher's bit probabilities, its h and variance) and from scratch (the true
bits alone), so distilled against scratch is paired to the batch.

    python -m scripts.nn_rx_distill --teacher runs/nnrx/t2.pt --data ... --val runs/nnrx/dec_mpd ... --out runs/nnrx/s2
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from scripts import nn_rx_train as T

SIZES = {"f32x10": (32, 10, 0), "f32x6": (32, 6, 0), "f24x6": (24, 6, 0), "f16x6": (16, 6, 0), "s32x6": (32, 6, 5),
         "s24x4": (24, 4, 5), **{f"f24x6-{c}": (24, 6, 0, c) for c in ("gn", "pool", "win")},
         "f24x6-gn-d": (24, 6, 0, "gn", True), "f24x6-win-d": (24, 6, 0, "win", True),
         "s32x6-win-d": (32, 6, 5, "win", True), "s48x6-win-d": (48, 6, 5, "win", True),
         "f64x10-gn": (64, 10, 0, "gn"),
         **{f"{n}-s": (*v, True) for n, v in {
             "f16x6-win-d": (16, 6, 0, "win", True), "f24x6-win-d": (24, 6, 0, "win", True),
             "f24x6-gn-d": (24, 6, 0, "gn", True), "s32x6-win-d": (32, 6, 5, "win", True),
             "f64x10-gn": (64, 10, 0, "gn", False), "f64x10-win-d": (64, 10, 0, "win", True)}.items()},
         **{f"p{r}{k}-f{c}x{n}": (c, n, 0, "win", True, True, (r, k))
            for r, k, c, n in ((2, 2, 48, 6), (2, 2, 32, 6), (1, 2, 32, 6), (2, 2, 40, 8), (2, 2, 64, 6), (2, 2, 48, 10))},
         "p22-f48x6-gn": (48, 6, 0, "gn", True, True, (2, 2))}  # (the last: the teacher's own shape, to judge the schedule by)
SIZES |= {f"2x-{a}": ("two", SIZES[a], SIZES[a]) for a in ("p22-f32x6", "p22-f48x6", "f16x6-win-d-s")}
# (the teacher's bits' share of the bit loss, the weight of matching its h and variance) by kind of student, at the
# start and after FADE of the run ("scratch": no teacher at all)
KINDS = {"distil": ((0.5, 0.05),) * 2, "est": ((0.5, 1.0),) * 2, "est10": ((0.5, 10.0),) * 2,
         "fade": ((0.5, 10.0), (0.0, 0.0)), "fadeest": ((0.5, 10.0), (0.5, 0.0)), "soft": ((0.5, 0.0),) * 2, "scratch": ((0.0, 0.0),) * 2}
FADE = (0.2, 0.6)  # linear between these parts of the run: gone while the learning rate is still worth having


def weights(kind, at):
    """The kind's two weights `at` (0-1) through the run."""
    u = min(max((at - FADE[0]) / (FADE[1] - FADE[0]), 0.0), 1.0)
    return [(1 - u) * a + u * b for a, b in zip(*KINDS[kind])]


# The exact demapper runs on this many of a batch's data cells, drawn at random (an unbiased loss): on all ~150k it
# took longer than a student's own forward and backward from 64 points up (75 ms against ~30 on 256l)
BIT_CELLS = 16384


def soft_bce(llr, p1):
    """Cross-entropy of LLRs log P0/P1 against P(1) = p1 (the sent bits, or the teacher's), in bits."""
    return (F.softplus(-llr) * (1 - p1) + F.softplus(llr) * p1).mean() / np.log(2)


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
    ap.add_argument("--kinds", nargs="+", default=["distil", "scratch"],
                    choices=list(KINDS))
    ap.add_argument("--crop", type=int, default=0, help="train on random windows of this many rows: more channels a batch")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=0, help="stop after this many (a smoke run; the schedule's length too)")
    ap.add_argument("--init", help="start each size from {this}{size}-fadeest.pt (with --kinds soft: fadeest continued)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--init-file", help="start the one size from this checkpoint (a fine-tune)")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("NN_VRAM_FRACTION", "0.45")))  # of the desktop's 16 GB: 8 at most in all
    teacher = T.load_net(torch.load(a.teacher, map_location=T.DEV)).eval()
    data = T.load(a.data, genie=False)
    val = {v.rstrip("/").split("/")[-1]: T.load([v], genie=False) for v in a.val}
    rng = np.random.default_rng(1)
    per_epoch = len(T.batches(data, a.bs, rng, crop=a.crop))
    steps = a.steps or a.epochs * per_epoch
    a.epochs, done = -(-steps // per_epoch), 0
    st = {}
    for size in a.sizes:
        for kind in a.kinds:
            torch.manual_seed(0)  # (the pair starts from the same weights)
            net = T.student(*SIZES[size]).to(T.DEV)
            if a.init_file:
                net.load_state_dict(torch.load(a.init_file, map_location=T.DEV)["state"])
            elif a.init:
                net.load_state_dict(torch.load(f"{a.init}{size}-fadeest.pt", map_location=T.DEV)["state"])
            opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
            st[f"{size}-{kind}"] = [net, opt, torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05), 0.0, 0.0]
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

    state, first = f"{a.out}_state.pt", 0  # a killed run started again with the same command goes on from its last epoch
    if os.path.exists(state):
        ck = torch.load(state, map_location=T.DEV, weights_only=False)
        for name, (net, opt, sched) in ck["st"].items():
            st[name][0].load_state_dict(net), st[name][1].load_state_dict(opt), st[name][2].load_state_dict(sched)
        first, done, rng.bit_generator.state = ck["ep"] + 1, ck["done"], ck["rng"]
        print(f"resumed at epoch {first}, step {done}", flush=True)
    for ep in range(first, a.epochs):
        t0, n = time.time(), 0
        for x in st.values():
            x[3] = x[4] = 0.0
        for key, idx in T.batches(data, a.bs, rng, crop=a.crop):
            r0 = int(rng.integers(max(1, key[1] - a.crop + 1))) if a.crop else 0
            t = T.to_dev(data[key], idx, slice(r0, r0 + a.crop) if a.crop else slice(None))
            with torch.no_grad():
                ht, vt, s = T.estimate(teacher, t, key[0])
                cells = (t["kind"].reshape(-1) == 0).nonzero()[:, 0]
                cells = cells[torch.randint(len(cells), (BIT_CELLS,), device=cells.device)]
                at = lambda z: z.reshape(-1)[cells]  # noqa: E731
                ys, bits = at(t["y"] * s), t["bits"].reshape(-1, t["bits"].shape[-1])[cells]
                want = torch.sigmoid(-T.llr_exact(ys, at(ht), at(vt), key[0]))
            for name, x in st.items():
                passes, loss = [], 0.0
                T.estimate(x[0], t, key[0], passes)  # (every student scales a burst as the "robust" teacher does)
                for h, v in passes:
                    llr = T.llr_exact(ys, at(h), at(v), key[0])
                    hard = soft_bce(llr, bits)
                    w_soft, w_est = weights(name.rsplit("-", 1)[1], done / steps)
                    loss = loss + (1 - w_soft) * hard
                    if w_soft:
                        loss = loss + w_soft * soft_bce(llr, want)
                    if w_est:
                        est = est_loss(h, v, ht, vt, t)
                        loss, x[4] = loss + w_est * est, x[4] + est.detach()
                x[1].zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(x[0].parameters(), 1.0)
                x[1].step()
                x[2].step()
                x[3] += hard.detach()
            n, done = n + 1, done + 1
            if done == 100:
                print(f"   peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GB, step 100 at {time.time() - t0:.0f}s", flush=True)
            if done % 1000 == 0:
                print(f"   step {done} {time.time() - t0:.0f}s", flush=True)
            if done >= steps:
                break
        print(f"ep {ep} step {done} {time.time() - t0:.0f}s  bits loss: " + " ".join(f"{k} {float(x[3]) / n:.4f}" for k, x in st.items())
              + "  est loss: " + " ".join(f"{float(x[4]) / n:.4f}" for x in st.values()), flush=True)
        for name, x in st.items():
            torch.save(dict(state=x[0].state_dict(), student=x[0].shape), f"{a.out}_{name}.pt")
        torch.save(dict(ep=ep, done=done, rng=rng.bit_generator.state,
                        st={k: [z.state_dict() for z in x[:3]] for k, x in st.items()}), state + ".tmp")
        os.replace(state + ".tmp", state)
        r = score()
        for v, row in r.items():
            gain = row["nn"] - row["lmmse"]
            print(f"   {v:16s} lmmse {row['lmmse']:.4f} teacher {row['nn']:.4f} | share of its gain: " + " ".join(
                f"{k} {(row[k] - row['lmmse']) / gain:5.0%}" for k in st), flush=True)


if __name__ == "__main__":
    main()
