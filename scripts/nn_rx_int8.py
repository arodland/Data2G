"""What int8 costs a student: its burst BMI with per-channel int8 weights and per-tensor activations of 8 or 16 bits,
ranges calibrated on training data (as LiteRT and ONNX Runtime quantize statically), simulated in floating point.

    python -m scripts.nn_rx_int8 --models runs/nnrx/k14_X.pt --cal runs/nnrx/impn runs/nnrx/... --val runs/nnrx/dec_mpd ...
"""

import argparse

import numpy as np
import torch
import torch.nn as nn

from scripts import nn_rx_train as T


def quantize(net, bits):
    """Round each convolution's weights, and its input and output to `bits` over the range seen while calibrating.
    Returns the switch: {"cal": True} records ranges, False applies them."""
    sw = {"cal": True}

    def fake(x, r):
        lo, hi = min(r[0], 0.0), max(r[1], 0.0)
        step = (hi - lo) / (2**bits - 1)
        return (torch.round((x.clamp(lo, hi) - lo) / step) * step + lo) if step > 0 else x

    def seen(x, r):
        r[0], r[1] = min(r[0], x.min().item()), max(r[1], x.max().item())

    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            w = m.weight.data
            s = w.abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-12) / 127
            m.weight.data = torch.round(w / s) * s
            i, o = [0.0, 0.0], [0.0, 0.0]
            m.register_forward_pre_hook(lambda _, a, i=i: seen(a[0], i) if sw["cal"] else (fake(a[0], i),))
            m.register_forward_hook(lambda _, a, y, o=o: seen(y, o) if sw["cal"] else fake(y, o))
    return sw


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--cal", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    a = ap.parse_args()
    cal = T.load(a.cal, genie=False)
    val = {v.rstrip("/").split("/")[-1]: T.load([v], genie=False) for v in a.val}
    mean = lambda r, arm: float(np.mean([m[arm] for m in r.values()]))  # noqa: E731
    for f in a.models:
        nets = {"float": T.load_net(torch.load(f, map_location=T.DEV)).eval()}
        for bits in (16, 8):
            net = nets[f"w8a{bits}"] = T.load_net(torch.load(f, map_location=T.DEV)).eval()
            sw = quantize(net, bits)
            for (mode, _), idx in T.batches(cal, 32, None, shuffle=False):
                T.estimate(net, T.to_dev(cal[(mode, _)], idx[:8]), mode)
            sw["cal"] = False
        print(f.split("/")[-1])
        for v, d in val.items():
            lm = mean(T.evaluate(nets["float"], d, arms=("lmmse",)), "lmmse")
            print(f"  {v:16s} lmmse {lm:.4f}  " + "  ".join(
                f"{k} {mean(T.evaluate(n, d, arms=('nn',)), 'nn') - lm:+.4f}" for k, n in nets.items()), flush=True)


if __name__ == "__main__":
    main()
