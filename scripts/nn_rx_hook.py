"""The neural channel estimator inside a loss study (study only): DATA2G_RX_HOOK=scripts.nn_rx_hook:wrap and
NNRX_MODEL=<checkpoint> make phy_session's receive_any replace the LMMSE estimate of every w/w48 LDPC burst with
the net's (CPU, one thread), before ModemRx decodes it; DD still re-estimates from the receiver's own LMMSE.

    DATA2G_RX_HOOK=scripts.nn_rx_hook:wrap NNRX_MODEL=runs/nnrx/ceL.pt python -m scripts.loss_study ...
"""

import os

import numpy as np

from data2g import modem
from data2g.config import SUBMODES, SYMS_PER_FRAME
from data2g.waveform import ofdm

_NET = None
BANDS = tuple(os.environ.get("NNRX_BANDS", "w w48").split())  # (n10 and n4 from the teacher trained on them on)
MODES = {k for k, s in SUBMODES.items() if getattr(s, "band", None) in BANDS and s.code == "ldpc"}


def natural(r, y_audio) -> np.ndarray:
    """nn_rx_data.natural (that module caps threads on import, which a loss-study worker can't take)."""
    from data2g.waveform.dsp import freq_correct, to_baseband

    spec, kc = r["spec"], r["kc"]
    n_air = len(r["hp"]) - 1
    z = freq_correct(to_baseband(y_audio), r["cfo"])
    raw, hp, _, _ = modem._demod_frames(z, r["p0"], n_air, r["shift"], r["phi_ref"], r["steps"], band=spec.band,
                                        slips_in=r["slips"], pil=modem._sc_pil(spec.band, n_air, kc), close_at=kc)
    b = ofdm.band(spec.band)
    return np.concatenate([raw.reshape(-1, b.nc), (hp[-1] * b.pilot)[None]])


def grid_inputs(r, y) -> dict:
    """nn_rx_data.one's grid fields a net reads (no genie, no bits), from receive()'s r and its audio y."""
    spec, kc = r["spec"], r["kc"]
    b = ofdm.band(spec.band)
    nc = b.nc
    n_air = len(r["hp"]) - 1
    T = n_air * SYMS_PER_FRAME + 1
    kind = np.zeros((T, nc), dtype=np.int8)
    xk = np.zeros((T, nc), dtype=np.complex64)
    h_l = np.zeros((T, nc), dtype=np.complex64)
    mse_l = np.zeros((T, nc), dtype=np.float32)
    v_l = np.zeros((T, nc), dtype=np.float32)
    est = r["est"]
    var_l = np.broadcast_to(modem.noise_var(est["h"], est), est["h"].shape)
    for j, f in enumerate(fa for fa in range(n_air) if fa != kc):
        P, PK, Dc = modem.sc_frame_cells(nc, f)
        sl = slice(f * SYMS_PER_FRAME, (f + 1) * SYMS_PER_FRAME)
        g = np.zeros(SYMS_PER_FRAME * nc, dtype=np.int8)
        g[P] = 1
        kind[sl] = g.reshape(SYMS_PER_FRAME, nc)
        xf = np.zeros(SYMS_PER_FRAME * nc, dtype=np.complex64)
        xf[P] = b.pilot[PK]
        xk[sl] = xf.reshape(SYMS_PER_FRAME, nc)
        for arr, src in ((h_l, est["h"][j]), (mse_l, est["mse"][j]), (v_l, var_l[j])):
            a = arr[sl].reshape(-1)
            a[Dc] = src.reshape(-1)
            arr[sl] = a.reshape(SYMS_PER_FRAME, nc)
    if kc is not None:
        kind[kc * SYMS_PER_FRAME:(kc + 1) * SYMS_PER_FRAME] = 2
        kind[kc * SYMS_PER_FRAME] = kind[kc * SYMS_PER_FRAME + SYMS_PER_FRAME - 1] = 1
        xk[kc * SYMS_PER_FRAME] = modem.copy_open(b)
        xk[kc * SYMS_PER_FRAME + SYMS_PER_FRAME - 1] = modem.copy_close(b)
    kind[-1] = 1
    xk[-1] = b.pilot
    return dict(y=natural(r, y).astype(np.complex64), kind=kind, x=xk, h_l=h_l, mse_l=mse_l, var_l=v_l,
                n0=np.float32(est["n0"]), clip=np.float32(est["clip_ratio"]))


def _net():
    global _NET
    if _NET is None:
        import torch

        from scripts import nn_rx_train as T

        torch.set_num_threads(1)
        T.DEV = "cpu"
        _NET = T.load_net(torch.load(os.environ["NNRX_MODEL"], map_location="cpu"))
        _NET.eval()
    return _NET


def apply(r, y):
    """r with its estimate from the net (in place of the LMMSE's); r unchanged if not a w/w48 LDPC burst."""
    if r is None or r.get("family") == "cpm" or r["spec"].name not in MODES or "sc" not in r:
        return r
    if os.environ.get("NNRX_TONE_GUARD") == "1" and np.ptp(r["est"]["n0_k"]) > 0:
        # a steady tone flagged (per-carrier noise): unseen in training, awgn 10 dB with two +25 dB carriers
        # delivered 28% less with the net. Off by default: it also fires on 48 of 75 clean mpp bursts
        return r
    import torch

    from scripts import nn_rx_train as T
    from scripts.nn_rx_decode import _nat2send

    g = grid_inputs(r, y)
    t = {k: torch.from_numpy(np.asarray(v)[None]) for k, v in g.items()}
    for k in ("mse_l", "var_l", "n0", "clip"):
        t[k] = t[k].float()
    t["kind"] = t["kind"].long()
    net = _net()
    with torch.no_grad():
        h, var, s = T.estimate(net, t, r["spec"].name)
        h, var = (h / s)[0].numpy(), (var / s**2)[0].numpy()
    hs = _nat2send(h.astype(np.complex128), r)
    mse = np.maximum(_nat2send(var.astype(np.float64), r) - modem.noise_var(hs, r["est"]), 0.0)
    out = dict(r)
    out.pop("_soft", None)
    out["est"] = dict(r["est"], h=hs, mse=mse)
    # What the gear shifter measures (phy.measure, data_mer), NNRX_MEASURE; the decoder gets the net's soft bits
    # in all four. Two +25 dB carriers on awgn 10 dB: every codeword decoded with "net", but the shifter, calibrated
    # to the LMMSE's estimate, ran a rate lower (-28% delivered); "lmmse" fixes that and gives up most of the gain
    # on 10 Hz fading, where the shifter must see the better estimate to use it (lowlat-d 20 dB +18% for +83%).
    #   guard (default): "lmmse" on a burst with a tone flagged (per-carrier noise), else "min"
    #   min: the net's channel, no cell's error over the LMMSE's (the lower of two noisy errors reads high: a small
    #     student delivered 1.5% less on mpd 10 dB, 24 seeds, level with "lmmse" or "net")
    #   gnet: "lmmse" on a burst with a tone flagged, else "net"
    how = os.environ.get("NNRX_MEASURE", "guard")
    tone = np.ptp(r["est"]["n0_k"]) > 0
    if how == "net" or (how == "gnet" and not tone):
        return out
    soft = modem.burst_soft(out)
    if how in ("lmmse", "gnet") or (how == "guard" and tone):
        return dict(r, _soft=soft)
    return dict(r, _soft=soft, est=dict(out["est"], mse=np.minimum(mse, r["est"]["mse"])))


def wrap(receive_any):
    def hooked(y, *a, **kw):
        return apply(receive_any(y, *a, **kw), y)
    return hooked
