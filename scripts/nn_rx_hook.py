"""The neural channel estimator inside a loss study (study only): DATA2G_RX_HOOK=scripts.nn_rx_hook:wrap and
NNRX_MODEL=<checkpoint> make phy_session's receive_any replace the LMMSE estimate of every w/w48 LDPC burst with
the net's (CPU, one thread), before ModemRx decodes it; DD still re-estimates from the receiver's own LMMSE.

    DATA2G_RX_HOOK=scripts.nn_rx_hook:wrap NNRX_MODEL=runs/nnrx/ceL.pt python -m scripts.loss_study ...
"""

import os

import numpy as np

from data2g import modem
from data2g.arq import phy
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
    if HARQ:
        out["_fb"] = r = {k: v for k, v in r.items() if k != "_soft"}  # today's, for FallbackRx
    # What the gear shifter measures (phy.measure, data_mer), NNRX_MEASURE; the decoder gets the net's soft bits
    # in all four. Two +25 dB carriers on awgn 10 dB: every codeword decoded with "net", but the shifter, calibrated
    # to the LMMSE's estimate, ran a rate lower (-28% delivered); "lmmse" fixes that and gives up most of the gain
    # on 10 Hz fading, where the shifter must see the better estimate to use it (lowlat-d 20 dB +18% for +83%).
    #   guard (default): "lmmse" on a burst with a tone flagged (per-carrier noise), else "min"
    #   min: the net's channel, no cell's error over the LMMSE's (the lower of two noisy errors reads high: a small
    #     student delivered 1.5% less on mpd 10 dB, 24 seeds, level with "lmmse" or "net")
    #   gnet: "lmmse" on a burst with a tone flagged, else "net"
    #   cell: the LMMSE's on the cells of carriers flagged as interfered with, the net's on the rest (today's reading
    #     leaves a single carrier's interference out, est["n0"] for every cell; the net puts it in its variance)
    #   cellcap: cell, and on a burst with a carrier flagged no other cell's error over the LMMSE's either (the net marks
    #     down a hit carrier's neighbours: awgn with two +25 dB carriers still delivered 2-4% less with "cell")
    how = os.environ.get("NNRX_MEASURE", "guard")
    tone = np.ptp(r["est"]["n0_k"]) > 0
    if how == "net" or (how == "gnet" and not tone):
        return out
    soft = modem.burst_soft(out)
    if how in ("cell", "cellcap"):
        if how == "cellcap" and tone:
            mse = np.minimum(mse, r["est"]["mse"])
        hot = np.broadcast_to(r["est"]["n0_k"], hs.shape) > 1.0001 * r["est"]["n0"]
        return dict(out, _soft=soft, est=dict(r["est"], h=np.where(hot, r["est"]["h"], hs),
                                              mse=np.where(hot, r["est"]["mse"], mse)))
    if how in ("lmmse", "gnet") or (how == "guard" and tone):
        return dict(out, _soft=soft, est=r["est"])
    return dict(out, _soft=soft, est=dict(out["est"], mse=np.minimum(mse, r["est"]["mse"])))


HARQ = os.environ.get("NNRX_HARQ", "")  # "": no fallback
NET_DD = os.environ.get("NNRX_DD", "1") == "1"
phy_ModemRx = phy.ModemRx


class FallbackRx(phy.ModemRx):
    """A burst with the net's estimate, each codeword that fails decoded again from the LMMSE's as today (DD
    included): the CRC decides, so nothing today's receiver reads is lost. Whole bursts only (no advance()).

    NNRX_HARQ, the soft bits a codeword that failed both ways keeps for its resend:
      both: each estimate's, in buffers of their own (the LMMSE's side is then exactly today's receiver)
      net, lmmse: one buffer, that estimate's; both decodes combine with it
    NNRX_DD=0: no DD on the net's estimate."""

    def __init__(self, r, store, dd_budget=None):
        super().__init__(r, store, dd_budget)
        self._today, self._learned, self._budget = None, [], dd_budget

    def _fb(self):
        if self._today is None and "_fb" in self.r:
            own = self.store.setdefault("lmmse", {}) if HARQ == "both" else {}
            self._today = phy_ModemRx(self.r["_fb"], own, self._budget)
            for a in self._learned:
                self._today._learn(*a)
        return self._today

    def _dd(self, spec):
        return super()._dd(spec) and (NET_DD or "_fb" not in self.r)

    def _learn(self, *a):
        super()._learn(*a)
        self._learned.append(a)
        if self._today is not None:
            self._today._learn(*a)

    def decode(self, slot, mask_id, rv, key):
        before = self.store.get(key)
        got = super().decode(slot, mask_id, rv, key)
        if got is not None or slot >= self.n_cw or self._fb() is None:
            return got
        if key is not None and HARQ != "both":
            self._today.store = {} if before is None else {key: before}
        got = self._today.decode(slot, mask_id, rv, key)
        if got is not None:
            super()._learn(slot, self._spec(slot), got, rv, phy.mask_value(mask_id))
        elif key is not None and HARQ == "lmmse":
            self.store[key] = self._today.store[key]
        return got

    def forget(self, key):
        super().forget(key)
        self.store.get("lmmse", {}).pop(key, None)


def _either(name):
    def f(self, *a, **kw):
        got = getattr(phy_ModemRx, name)(self, *a, **kw)
        return got if got or self._fb() is None else getattr(self._today, name)(*a, **kw)
    return f


for _n in ("raw", "converged", "raw_pair", "decode_pair", "decode_known"):
    setattr(FallbackRx, _n, _either(_n))


def wrap(receive_any):
    if HARQ:
        phy.ModemRx = FallbackRx

    def hooked(y, *a, **kw):
        return apply(receive_any(y, *a, **kw), y)
    return hooked
