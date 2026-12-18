"""Codewords decoded per arm on an nn_rx_data validation set: the real LDPC path (arq.phy.ModemRx, the
loss study's decode) with the receiver's estimate, DD on or off, the genie channel, or the nets'.

    python -m scripts.nn_rx_decode infer --models runs/nnrx/ce1.pt runs/nnrx/rx1.pt --data runs/nnrx/val_mpd
    python -m scripts.nn_rx_decode decode --data runs/nnrx/val_mpd --workers 12

infer (GPU) writes <data>/nn.pkl: per burst seed, natural-grid outputs. decode (CPU) regenerates each burst
from its seed (nn_rx_data.burst is deterministic) and prints codewords decoded / sent per SNR and arm.
"""

import argparse
import os
import pickle
import sys
from collections import defaultdict


def infer(a):
    import numpy as np
    import torch

    from scripts import nn_rx_train as T

    nets = []
    for p in a.models:
        ck = torch.load(p, map_location=T.DEV)
        net = T.load_net(ck)
        net.eval()
        nets.append((p.split("/")[-1].removesuffix(".pt"), net))
    for d in a.data:
        data = T.load([d])
        out = defaultdict(dict)
        with torch.no_grad():
            for (mode, Tn), idx in T.batches(data, 64, None, shuffle=False):
                b = data[(mode, Tn)]
                t = T.to_dev(b, idx)
                seeds = [b["seed"][i] for i in idx]
                for name, net in nets:
                    f, s = T.features(t, net.pilot_only, net.pos, net.robust)
                    o = net(f)
                    if net.head == "ce":
                        h = (t["h_l"] * s + torch.complex(o[:, 0], o[:, 1])) / s
                        var = (t["var_l"] + t["mse_l"]) * torch.exp(o[:, 2])
                        for k, sd in enumerate(seeds):
                            out[sd][name] = ("ce", h[k].cpu().numpy(), var[k].cpu().numpy())
                    else:
                        llr = T.run(net, t, mode, "nn").float()
                        for k, sd in enumerate(seeds):
                            out[sd][name] = ("rx", llr[k].cpu().numpy())
        with open(f"{d}/nn.pkl", "wb") as fh:
            pickle.dump(dict(out), fh)
        print(d, len(out), "bursts", flush=True)


def _nat2send(grid, r):
    """A natural (T, nc, ...) grid's data cells in receive()'s sending order, (n_f, 5, nc, ...)."""
    import numpy as np

    from data2g import modem
    from data2g.config import SYMS_PER_FRAME

    nc = grid.shape[1]
    norm = [f for f in range(len(r["hp"]) - 1) if f != r["kc"]]
    out = []
    for f in norm:
        Dc = modem.sc_frame_cells(nc, f)[2]
        g = grid[f * SYMS_PER_FRAME:(f + 1) * SYMS_PER_FRAME].reshape(SYMS_PER_FRAME * nc, *grid.shape[2:])
        out.append(g[Dc].reshape(SYMS_PER_FRAME - 1, nc, *grid.shape[2:]))
    return np.stack(out)


def _decode_one(job):
    import numpy as np

    from data2g import codes, modem
    from data2g.arq import phy
    from scripts.nn_rx_data import Draw, burst

    draw, seed, h_true, nn = job
    spec, sent, _, _, r = burst(Draw(**draw), seed)
    if r is None:
        return draw, None

    def count(rr, dd):
        phy.DD = dd
        rx = phy.ModemRx(rr, {})
        return sum(rx.decode(i, (0, 0, 0), 0, None) == p for i, p in enumerate(sent))

    def with_est(h, mse):
        rr = dict(r)
        rr.pop("_soft", None)
        rr["est"] = dict(r["est"], h=h, mse=np.maximum(mse, 0.0))
        return rr

    res = {"lmmse": count(dict(r), False), "lmmse+dd": count(dict(r), True)}
    if os.environ.get("NNRX_GENIE_SPREAD") == "1" and draw["doppler"] > 0:
        # the LMMSE's LOO spread pick restricted to the channel's true Doppler spread (genie statistics)
        keep = modem.SC_SPREADS_SLOW, modem.SC_SPREADS
        modem.SC_SPREADS_SLOW, modem.SC_SPREADS = (), (draw["doppler"],)
        try:
            rg = burst(Draw(**draw), seed)[4]
        finally:
            modem.SC_SPREADS_SLOW, modem.SC_SPREADS = keep
        res["gspread"] = 0 if rg is None else count(rg, False)
        res["gspread+dd"] = 0 if rg is None else count(dict(rg), True)
    res["genie"] = count(with_est(_nat2send(h_true, r), np.zeros(r["est"]["mse"].shape)), False)
    if os.environ.get("NNRX_PDP") == "1":
        modem.SC_PDP = True
        try:
            rp = burst(Draw(**draw), seed)[4]
        finally:
            modem.SC_PDP = False
        res["pdp"] = 0 if rp is None else count(rp, False)
        res["pdp+dd"] = 0 if rp is None else count(dict(rp), True)
    for name, o in (nn or {}).items():
        if o[0] == "ce":
            h = _nat2send(o[1], r)
            mse = _nat2send(o[2], r) - modem.noise_var(h, r["est"])
            res[name] = count(with_est(h, mse), False)
            res[name + "+dd"] = count(with_est(h, mse), True)
        else:
            llr = _nat2send(o[1], r)[..., :spec.bits_per_cu].reshape(-1)
            rr = dict(r)
            rr["_soft"] = np.asarray(codes.despread(llr, r["n_cw"], spec.bits_per_cu, codes.spread_group(spec),
                                                    codes.spread_cells(spec)))
            res[name] = count(rr, False)
    return draw, res


def decode(a):
    import numpy as np
    from multiprocessing import Pool

    for d in a.data:
        with open(f"{d}/bursts.pkl", "rb") as fh:
            rs = pickle.load(fh)
        nn = {}
        if os.path.exists(f"{d}/nn.pkl"):
            with open(f"{d}/nn.pkl", "rb") as fh:
                nn = pickle.load(fh)
        jobs = [(r["draw"], r["seed"], r.get("h"), nn.get(r["seed"])) for r in rs]
        with Pool(a.workers) as pool:
            out = pool.map(_decode_one, jobs, chunksize=2)
        tab = defaultdict(lambda: defaultdict(int))
        sent = defaultdict(int)
        for draw, res in out:
            key = (draw["mode"], draw["snr"])
            sent[key] += draw["n_cw"]
            for arm, v in (res or {}).items():
                tab[key][arm] += v
        arms = sorted({arm for v in tab.values() for arm in v}, key=lambda s: (s != "lmmse", s != "lmmse+dd", s))
        print(f"\n{d}: codewords decoded / sent (sync failures count as lost)")
        print(f"{'mode':16s} {'snr':>4s} {'sent':>5s} " + " ".join(f"{x:>10s}" for x in arms))
        for key in sorted(sent):
            print(f"{key[0]:16s} {key[1]:4.0f} {sent[key]:5d} " + " ".join(f"{tab[key][x]:10d}" for x in arms),
                  flush=True)
        with open(f"{d}/decode.pkl", "wb") as fh:
            pickle.dump(dict(tab=dict((k, dict(v)) for k, v in tab.items()), sent=dict(sent)), fh)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer")
    i.add_argument("--models", nargs="+", required=True)
    i.add_argument("--data", nargs="+", required=True)
    d = sub.add_parser("decode")
    d.add_argument("--data", nargs="+", required=True)
    d.add_argument("--workers", type=int, default=12)
    d.add_argument("--genie-spread", action="store_true")
    d.add_argument("--pdp", action="store_true", help="also modem.SC_PDP on")
    a = ap.parse_args()
    if a.cmd == "infer":
        infer(a)
    else:
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(v, "1")
        if "numpy" in sys.modules:
            raise SystemExit("numpy imported before the thread caps")
        if a.pdp:
            os.environ["NNRX_PDP"] = "1"
        if a.genie_spread:
            os.environ["NNRX_GENIE_SPREAD"] = "1"  # pool workers are forkserver children
        decode(a)


if __name__ == "__main__":
    main()
