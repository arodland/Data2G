"""The neural channel estimator (issue #543): a small convolutional net that corrects the LMMSE's channel estimate of
an HF scattered-pilot burst, cell by cell, from the pilots, the data cells and the estimate itself. The codes, the soft
demapper and the gear shifter stay as they are: refine() replaces est["h"] and est["mse"] and nothing else.

    off   the LMMSE's estimate alone
    lite  48 channels x 6 blocks on 2 x 2 cells, 287k weights: 0.2 s for a 12 s burst on a CM4 (native kernel, 2 threads)
    full  64 channels x 10 blocks, 748k weights: for desktops (2 s there)

Both were trained on simulated bursts (Watterson 0-12 Hz, two to four paths, interference, AGC, receiver filters) with
the true bits as the target, lite with full's estimate as well. docs/neural-estimator-plan.md has the measurements.

Grids are natural order: (symbols on air, carriers), the burst's closing pilot last. Layers are (rows, carriers,
channels), weights (rows, carriers, in, out).
"""

import os
from functools import lru_cache

import numpy as np

from . import constellation, modem
from .config import SC_BANDS, SUBMODES, SYMS_PER_FRAME, data_path
from .waveform import dsp, ofdm

SETTINGS = ("off", "lite", "full")
DEFAULT = os.environ.get("DATA2G_CHANNEL_ESTIMATOR", "off")  # studies; a station's is its Engine's
# The gear shifter's reading on a burst with a steady carrier on it (guarded()): provisional, until the outcome model
# has been trained on the net's own readings. 0: those, as they are.
GUARD = os.environ.get("DATA2G_NEURAL_GUARD", "1") == "1"
MODES = {n for n, s in SUBMODES.items() if getattr(s, "band", None) in SC_BANDS and s.code == "ldpc"}

# lite's shape (scripts/nn_rx_train.py Student, on the nn-rx-study branch)
DILATION = ((1, 1), (1, 4), (2, 8), (1, 2), (4, 4), (1, 1))  # each block's first layer, (rows, carriers)
PATCH = 2  # cells a side folded into the channels
CONTEXT = 12  # patch rows either side in a context layer's mean (4 frames)
GROUPS = 8  # full's group norms
LIMIT = 4.0  # inputs' largest amplitude, in the median carrier's: a tone must not swamp the layers
LOG_VAR = 8.0  # the variance's correction at most, nepers


@lru_cache(2)
def weights(setting: str) -> dict[str, np.ndarray]:
    with np.load(data_path(f"neural_{setting}.npz")) as d:
        return {k: d[k].astype(np.float32) for k in d.files}


def _limited(z: np.ndarray) -> np.ndarray:
    return z * (LIMIT / np.maximum(np.abs(z), LIMIT))


def grids(r: modem.Received, audio: np.ndarray) -> dict[str, np.ndarray]:
    """A received burst on its natural grid: the cells `y`, what each is (`kind`: 0 data, 1 pilot, 2 header copy), the
    pilots `x`, and the LMMSE's `h`, error `mse` and noise `var` at the data cells. `audio`: what receive() was given."""
    spec, kc, est = r["spec"], r["kc"], r["est"]
    b, nc, n_air = ofdm.band(spec.band), ofdm.band(spec.band).nc, len(r["hp"]) - 1
    z = dsp.freq_correct(dsp.to_baseband(audio), r["cfo"])
    raw, hp, _, _ = modem._demod_frames(z, r["p0"], n_air, r["shift"], r["phi_ref"], r["steps"], band=spec.band,
                                        slips_in=r["slips"], pil=modem._sc_pil(spec.band, n_air, kc), close_at=kc)
    shape = (n_air * SYMS_PER_FRAME + 1, nc)
    g = dict(y=np.concatenate([raw.reshape(-1, nc), (hp[-1] * b.pilot)[None]]).astype(np.complex64),
             kind=np.zeros(shape, np.int8), x=np.zeros(shape, np.complex64), h=np.zeros(shape, np.complex64),
             mse=np.zeros(shape, np.float32), var=np.zeros(shape, np.float32))
    noise = np.broadcast_to(modem.noise_var(est["h"], est), est["h"].shape)
    for j, f in enumerate(f for f in range(n_air) if f != kc):
        P, PK, D = modem.sc_frame_cells(nc, f)
        cells = {k: a[f * SYMS_PER_FRAME:(f + 1) * SYMS_PER_FRAME].reshape(-1) for k, a in g.items()}  # views
        cells["kind"][P], cells["x"][P] = 1, b.pilot[PK]
        for k, src in (("h", est["h"]), ("mse", est["mse"]), ("var", noise)):
            cells[k][D] = src[j].reshape(-1)
    if kc is not None:
        a, e = kc * SYMS_PER_FRAME, (kc + 1) * SYMS_PER_FRAME
        g["kind"][a:e] = 2
        g["kind"][a] = g["kind"][e - 1] = 1
        g["x"][a], g["x"][e - 1] = modem.copy_open(b), modem.copy_close(b)
    g["kind"][-1], g["x"][-1] = 1, b.pilot
    return g


def _sending_order(grid: np.ndarray, r: modem.Received) -> np.ndarray:
    """A natural grid's data cells as est["h"] has them: (data frames, 5, carriers)."""
    nc = grid.shape[1]
    return np.stack([grid[f * SYMS_PER_FRAME:(f + 1) * SYMS_PER_FRAME].reshape(-1)[modem.sc_frame_cells(nc, f)[2]]
                     .reshape(SYMS_PER_FRAME - 1, nc) for f in range(len(r["hp"]) - 1) if f != r["kc"]])


def features(g: dict, n0: float) -> tuple[np.ndarray, float]:
    """(rows, carriers, 12) inputs, and the scale they are in: the median carrier's pilot amplitude is 1."""
    pil, dat = g["kind"] == 1, g["kind"] == 0
    ls = np.where(pil, g["y"] / np.where(pil, g["x"], 1), 0)
    n_k, p_k = pil.sum(0), (np.abs(ls) ** 2).sum(0)
    p_k = np.where(n_k > 0, p_k / np.maximum(n_k, 1), p_k.sum() / n_k.sum())
    s = float(1 / np.sqrt(max(np.sort(p_k)[(len(p_k) - 1) // 2], 1e-12)))
    ys, lss, hs = (_limited(z * s) for z in (g["y"], ls, g["h"]))
    log = lambda v: np.log(np.maximum(v * s**2, 1e-6))  # noqa: E731
    f = np.stack([ys.real, ys.imag, lss.real, lss.imag, hs.real, hs.imag, log(g["mse"]) * dat, log(g["var"]) * dat,
                  pil, dat, g["kind"] == 2, np.full(pil.shape, log(n0))], -1)
    return f.astype(np.float32), s


def soft_features(g: dict, s: float, points: np.ndarray) -> np.ndarray:
    """(rows, carriers, 4): what each cell says about the channel given the LMMSE's estimate, so a small net needn't
    learn the constellation. With m = E[x | y, h] and e = E|x|^2 (a pilot's are known): m* y - e h, the pull on h (a
    decision-directed step before its smoothing), e, its weight, and |m|^2 / e, how sure the symbol is."""
    dat, pil = g["kind"] == 0, g["kind"] == 1
    y, h, m, e = g["y"], g["h"], np.zeros_like(g["y"]), np.zeros(g["y"].shape, np.float32)
    pts = points.astype(np.complex64)
    d = np.abs(y[dat][:, None] - h[dat][:, None] * pts) ** 2 / np.maximum((g["var"] + g["mse"])[dat], 1e-9)[:, None]
    p = np.exp(d.min(1, keepdims=True) - d)
    p /= p.sum(1, keepdims=True)
    m[dat], e[dat] = p @ pts, p @ (np.abs(pts) ** 2)
    m[pil], e[pil] = g["x"][pil], np.abs(g["x"][pil]) ** 2
    pull = _limited((np.conj(m) * y - e * h) * s)
    return np.stack([pull.real, pull.imag, e, np.abs(m) ** 2 / np.maximum(e, 1e-6)], -1).astype(np.float32)


def _conv(x: np.ndarray, w: dict, name: str, dilation: tuple[int, int] = (1, 1)) -> np.ndarray:
    """A convolution, zeros past the edges."""
    k, b = w[name + ".weight"], w[name + ".bias"]
    n, (dr, dk), (rows, cols, _) = len(k), dilation, x.shape
    if n > 1:
        p = np.pad(x, ((dr, dr), (dk, dk), (0, 0)))
        x = np.concatenate([p[i * dr:i * dr + rows, j * dk:j * dk + cols] for i in range(n) for j in range(n)], -1)
    return x @ k.reshape(-1, k.shape[-1]) + b


def _norm(x: np.ndarray, w: dict, name: str) -> np.ndarray:
    """Group norm over the burst."""
    z = x.reshape(*x.shape[:2], GROUPS, -1)
    z = (z - z.mean((0, 1, 3), keepdims=True)) / np.sqrt(z.var((0, 1, 3), keepdims=True) + 1e-5)
    return z.reshape(x.shape) * w[name + ".weight"] + w[name + ".bias"]


def _gelu(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf

    return 0.5 * x * (1 + erf(x / np.float32(np.sqrt(2))))


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0)


def net_full(f: np.ndarray, w: dict) -> np.ndarray:
    x = _conv(f, w, "inp")
    for i in range(sum(k.endswith("c1.bias") for k in w)):
        b = f"blocks.{i}."
        x = x + _conv(_gelu(_norm(_conv(_gelu(_norm(x, w, b + "n1")), w, b + "c1"), w, b + "n2")), w, b + "c2")
    return _conv(x, w, "out")


def _context(x: np.ndarray, w: dict, name: str) -> np.ndarray:
    """The mean over the carriers and CONTEXT rows either side (those there are), through two layers: how the net
    knows the burst's spread, delays and noise past its layers' reach. The reach is fixed, so part of a burst gives
    the same result as the whole."""
    rows = len(x)
    c = np.concatenate([np.zeros((1, x.shape[2]), x.dtype), np.cumsum(x.mean(1), 0, dtype=np.float64)])
    a, b = np.maximum(np.arange(rows) - CONTEXT, 0), np.minimum(np.arange(rows) + CONTEXT + 1, rows)
    m = ((c[b] - c[a]) / (b - a)[:, None]).astype(np.float32)[:, None]
    return _conv(_relu(_conv(m, w, name + ".0")), w, name + ".2")


def net_lite(f: np.ndarray, w: dict) -> np.ndarray:
    rows, cols, n_in = f.shape
    f = np.pad(f, ((0, -rows % PATCH), (0, -cols % PATCH), (0, 0)))
    r, k = f.shape[0] // PATCH, f.shape[1] // PATCH
    x = f.reshape(r, PATCH, k, PATCH, n_in).transpose(0, 2, 4, 1, 3).reshape(r, k, -1)
    x = _conv(x, w, "inp")
    for i, d in enumerate(DILATION):
        if f"p.{i}.0.bias" in w:
            x = x + _context(x, w, f"p.{i}")
        x = x + _conv(_relu(_conv(_relu(x), w, f"a.{i}", d)), w, f"b.{i}")
    x = _conv(x, w, "out").reshape(r, k, 3, PATCH, PATCH).transpose(0, 3, 1, 4, 2)
    return x.reshape(r * PATCH, k * PATCH, 3)[:rows, :cols]


def estimate(r: modem.Received, audio: np.ndarray, setting: str) -> tuple[np.ndarray, np.ndarray]:
    """The net's (h, mse) for a burst, as est["h"] and est["mse"]."""
    est, g = r["est"], grids(r, audio)
    f, s = features(g, float(est["n0"]))
    if setting == "lite":
        f = np.concatenate([f, soft_features(g, s, constellation.load(r["spec"].constellation))], -1)
    o = (net_lite if setting == "lite" else net_full)(f, weights(setting))
    h = _sending_order(g["h"] + (o[..., 0] + 1j * o[..., 1]) / s, r).astype(np.complex128)
    var = np.maximum((g["var"] + g["mse"]) * np.exp(np.clip(o[..., 2], -LOG_VAR, LOG_VAR)), 1e-9 / s**2)
    return h, np.maximum(_sending_order(var, r) - modem.noise_var(h, est), 0.0).astype(np.float64)


def guarded(est: dict, h: np.ndarray, mse: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(h, mse) for the gear shifter. It is calibrated to readings that leave a single carrier's interference out
    (phy.measure: est["n0"] for every cell); the net puts it in its error, 8x the noise against the LMMSE's 0.02x. So
    on a burst with such a carrier (est["n0_k"]): the LMMSE's on its cells, and no other cell's error over the LMMSE's.
    Without: two +25 dB carriers on awgn 10 and 20 dB delivered 12-24% less, every codeword decoded."""
    hot = np.broadcast_to(est["n0_k"], h.shape) > 1.0001 * est["n0"]
    if not hot.any():
        return h, mse
    return np.where(hot, est["h"], h), np.where(hot, est["mse"], np.minimum(mse, est["mse"]))


def refine(r: modem.Received | None, audio: np.ndarray, setting: str) -> modem.Received | None:
    """A whole burst with the net's estimate, for phy.measure and phy.burst_rx: its soft bits in "_soft", the burst as
    it was in "lmmse" (a codeword the net's soft bits don't decode is tried on those). `audio`: what receive() was
    given. `r` itself if `setting` is off or the nets don't cover the burst (CPM, polar, FM, a partial one)."""
    if setting not in SETTINGS:
        raise ValueError(f"channel estimator {setting!r}: one of {', '.join(SETTINGS)}")
    if setting == "off" or r is None or r.get("family") == "cpm" or "sc" not in r or r["spec"].name not in MODES:
        return r
    if r["frames_in"] < r["n_cw"] * r["spec"].frames_per_cw:
        return r
    h, mse = estimate(r, audio, setting)
    out = dict(r, est=dict(r["est"], h=h, mse=mse), lmmse={k: v for k, v in r.items() if k != "_soft"})
    out["_soft"] = modem.burst_soft(out)
    if GUARD:
        h, mse = guarded(r["est"], h, mse)
        out["est"] = dict(r["est"], h=h, mse=mse)
    return out
