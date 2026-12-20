"""Burst grids for the neural-receiver study (scripts/nn_rx_train.py).

Each burst goes through the real TX, an HF channel, and the real
modem.receive (acquisition, header, scattered-pilot LMMSE). The burst is
then demodulated again with the receiver's own timing and CFO into the
natural (symbol, carrier) grid, beside:

- the all-pilot twin through the same seeded channel without noise
  (eq_floor's genie): the true channel at every cell, scaled per carrier
  by a fit on a noiseless copy of the real burst (TX bandpass and clip gain);
- the receiver's LMMSE estimate and its mse, scattered back to the grid;
- the coded bits of every data cell.

Rows: the burst's frames on air (header-copy frame included) then the
closing pilot symbol. kind: 0 data, 1 pilot (x known), 2 ignored (the
copy frame's header symbols). Python only, study code.

    python -m scripts.nn_rx_data --out runs/nnrx/train --bursts 20000 --workers 10 --seed0 0
    python -m scripts.nn_rx_data --out runs/nnrx/val_mpd --bursts 400 --fixed mpd --snr 0 5 10 --seed0 900000
"""

import argparse
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from data2g import threads

threads.limit(1)

import numpy as np  # noqa: E402

from data2g import codes, constellation, hfchannel, modem  # noqa: E402
from data2g.config import (  # noqa: E402
    LEADIN_SAMPLES, LEADOUT_SAMPLES, NSYM, SUBMODES, SYMS_PER_FRAME, BANDS,
)
from data2g.waveform import ofdm  # noqa: E402
from data2g.waveform.dsp import freq_correct, to_baseband  # noqa: E402

PAD = 3000  # samples of silence either side, as eq_floor
MODES = ("w48-qpsk-r1/2", "w48-16qam-r1/2")


@dataclass(frozen=True)
class Draw:
    mode: str
    n_cw: int
    snr: float
    doppler: float  # Hz, 0 = AWGN
    delay: float  # ms
    cfo: float  # Hz
    ppm: float
    taps: str
    paths: int  # 2 Watterson equal power; 3 unequal three-path; 0 general_paths; 4 diffuse (out of distribution)
    tone_db: float = 0.0  # a steady carrier this far over the noise in 50 Hz (0: none)
    tones: bool = False  # random_tones: 1-3 carriers, steady or keyed (training breadth)
    impair: bool = False  # impaired(): QRM, carriers, AGC, receiver filter, TX overdrive (training breadth)
    rays: str = ""  # an hfchannel.RAY_PRESETS name (four-ray), or "random" (random_four_ray); "" none


def random_draw_general(rng, modes) -> Draw:
    """random_draw's ranges, general_paths channels (paths=0), delay to 9 ms, taps gaussian or butter."""
    d = random_draw(rng, modes)
    if d.doppler == 0:
        return d
    four = rng.random() < 1 / 3  # a third four-ray (random_four_ray), the rest general_paths
    return Draw(**{**asdict(d), "paths": 0, "delay": float(rng.uniform(0.3, 9.0)),
                   "taps": "butter" if rng.random() < 0.3 else "gaussian", "rays": "random" if four else ""})


LEAN = False  # --lean
MAX_SECS = 0.0  # --max-secs: codeword counts log-uniform up to bursts this long (0: 1-4 codewords)


def n_cw_draw(rng, mode) -> int:
    if not MAX_SECS:
        return int(rng.integers(1, 5))
    from data2g.config import FRAME_SAMPLES, FS
    top = max(1, int(MAX_SECS * FS / FRAME_SAMPLES) // SUBMODES[mode].frames_per_cw)
    return int(np.clip(np.round(np.exp(rng.uniform(0, np.log(top)))), 1, top))


def random_draw(rng, modes) -> Draw:
    """The training distribution: 2-path Watterson, Gaussian Doppler log-uniform 0.05-12 Hz, delay 0-7.5 ms,
    10% AWGN, SNR -6..30 dB, CFO +-60 Hz, clock +-30 ppm."""
    awgn = rng.random() < 0.1
    mode = str(rng.choice(modes))
    return Draw(
        mode=mode, n_cw=n_cw_draw(rng, mode), snr=float(rng.uniform(-6, 30)),
        doppler=0.0 if awgn else float(np.exp(rng.uniform(np.log(0.05), np.log(12.0)))),
        delay=0.0 if awgn else float(rng.uniform(0, 7.5)),
        cfo=float(rng.uniform(-60, 60)), ppm=float(rng.uniform(-30, 30)), taps="gaussian", paths=2)


def three_path(x, d: Draw, seed: int) -> np.ndarray:
    """Out-of-distribution channel: three Rayleigh paths at 0, delay/2, delay ms, powers 0, -3, -8 dB, each
    with its own Doppler spread (1, 0.5, 2 x d.doppler) and a +-1 Hz Doppler shift on the later two."""
    rng = np.random.default_rng(seed)
    z = hfchannel._analytic(x)
    out = np.zeros_like(z)
    for i, (dl, p_db, sp, sh) in enumerate([(0, 0, 1.0, 0.0), (d.delay / 2, -3, 0.5, 1.0), (d.delay, -8, 2.0, -1.0)]):
        n = int(round(dl * 1e-3 * hfchannel.FS))
        g = hfchannel._TAPS[d.taps](len(z), d.doppler * sp, rng)
        g = g * np.exp(2j * np.pi * sh * np.arange(len(z)) / hfchannel.FS) * 10 ** (p_db / 20)
        out += np.concatenate([np.zeros(n, dtype=complex), z[: len(z) - n]]) * g
    return np.real(out / np.sqrt(1 + 10**-0.3 + 10**-0.8))


def general_paths(x, d: Draw, seed: int) -> np.ndarray:
    """Training breadth (paths=0): 2-3 Rayleigh paths, the first at 0 ms, the last at d.delay, any middle one
    between; powers 0 to -10 dB; each path's spread d.doppler x 0.5..2 and a Doppler shift within +-2 Hz."""
    rng = np.random.default_rng([seed, 3])
    n_p = int(rng.integers(2, 4))
    delays = [0.0] + sorted(rng.uniform(0, d.delay, n_p - 2)) + [d.delay]
    p_db = np.concatenate([[0.0], rng.uniform(-10, 0, n_p - 1)])
    z = hfchannel._analytic(x)
    out = np.zeros_like(z)
    for dl, pd in zip(delays, p_db):
        n = int(round(dl * 1e-3 * hfchannel.FS))
        g = hfchannel._TAPS[d.taps](len(z), d.doppler * float(np.exp(rng.uniform(np.log(0.5), np.log(2)))), rng)
        g = g * np.exp(2j * np.pi * rng.uniform(-2, 2) * np.arange(len(z)) / hfchannel.FS) * 10 ** (pd / 20)
        out += np.concatenate([np.zeros(n, dtype=complex), z[: len(z) - n]]) * g
    return np.real(out / np.sqrt(np.sum(10 ** (p_db / 10))))


def diffuse(x, d: Draw, seed: int) -> np.ndarray:
    """Out of distribution: two equal-power modes at 0 and d.delay ms, each three independently fading sub-taps
    0.25 ms apart (a mode's own 0.5 ms delay spread)."""
    rng = np.random.default_rng([seed, 4])
    z = hfchannel._analytic(x)
    out = np.zeros_like(z)
    for base in (0.0, d.delay):
        for sub in (0.0, 0.25, 0.5):
            n = int(round((base + sub) * 1e-3 * hfchannel.FS))
            out += np.concatenate([np.zeros(n, dtype=complex), z[: len(z) - n]]) * hfchannel._TAPS[d.taps](
                len(z), d.doppler, rng)
    return np.real(out / np.sqrt(6))


def tone(y, d: Draw, seed: int, s_power: float) -> np.ndarray:
    """A steady carrier at a random frequency in 250-2350 Hz, d.tone_db over the noise in 50 Hz."""
    rng = np.random.default_rng([seed, 5])
    n_psd = s_power / 10 ** (d.snr / 10) / hfchannel.SNR_REF_BW_HZ
    a = np.sqrt(2 * n_psd * 50 * 10 ** (d.tone_db / 10))
    t = np.arange(len(y)) / hfchannel.FS
    return y + a * np.cos(2 * np.pi * rng.uniform(250, 2350) * t + rng.uniform(0, 2 * np.pi))


def random_tones(y, d: Draw, seed: int, s_power: float) -> np.ndarray:
    """1-3 carriers at random frequencies in 250-2700 Hz, each 5-35 dB over the noise in 50 Hz; half steady, half
    starting or stopping once inside the audio."""
    rng = np.random.default_rng([seed, 8])
    n_psd = s_power / 10 ** (d.snr / 10) / hfchannel.SNR_REF_BW_HZ
    t = np.arange(len(y)) / hfchannel.FS
    for _ in range(int(rng.integers(1, 4))):
        a = np.sqrt(2 * n_psd * 50 * 10 ** (rng.uniform(5, 35) / 10))
        w = a * np.cos(2 * np.pi * rng.uniform(250, 2700) * t + rng.uniform(0, 2 * np.pi))
        if rng.random() < 0.5:
            on = np.arange(len(y)) >= rng.integers(len(y))
            w = w * (on if rng.random() < 0.5 else ~on)
        y = y + w
    return y


def overdrive(x, rng) -> np.ndarray:
    """A transmitter driven past linear: tanh at 1-3x the burst's peak, the peak kept."""
    k = rng.uniform(1.0, 3.0) / np.max(np.abs(x))
    return np.tanh(k * x) * np.max(np.abs(x)) / np.tanh(k * np.max(np.abs(x)))


def impaired(x, d: Draw, seed: int) -> np.ndarray:
    """channel() with what a station's receiver adds, each drawn on its own: TX overdrive 15%; the outcome model's
    QRM and impulse mix (interference.draw) 50%; random_tones 25%; a receiver filter 100-350 to 2350-2900 Hz 40%; an
    AGC by agc.draw (its 20% without one)."""
    from scipy import signal as sps

    from data2g import agc as AGC
    from data2g import interference as INTF

    rng = np.random.default_rng([seed, 9])
    if rng.random() < 0.15:
        x = overdrive(x, rng)
    s_power = hfchannel.active_power(x.astype(np.float64))
    y = _channel(x, d, seed, True)
    sigma = float(np.sqrt(s_power * (hfchannel.FS / 2) / hfchannel.SNR_REF_BW_HZ / 10 ** (d.snr / 10)))
    if rng.random() < 0.5:
        y = y + INTF.Interference(INTF.draw(rng), seed, 60.0).render(float(rng.uniform(0, 30)), len(y), sigma)
    if rng.random() < 0.25:
        y = random_tones(y, d, seed, s_power)
    if rng.random() < 0.4:
        taps = sps.firwin(161, (rng.uniform(100, 350), rng.uniform(2350, 2900)), pass_zero=False, fs=hfchannel.FS)
        y = np.convolve(y, taps, mode="same")
    return AGC.apply(AGC.draw(rng), y, sigma**2)


def channel(x, d: Draw, seed: int, noise: bool) -> np.ndarray:
    if noise and d.impair:
        return impaired(x, d, seed)
    y = _channel(x, d, seed, noise)
    if noise and d.tones:
        y = random_tones(y, d, seed, hfchannel.active_power(x.astype(np.float64)))
    if noise and d.tone_db:
        y = tone(y, d, seed, hfchannel.active_power(x.astype(np.float64)))
    return y


def random_four_ray(d: Draw, seed: int) -> "hfchannel.RayPreset":
    """Training breadth: hfchannel._four_ray with d's spread and mode delay, an O/X split of 0.05-1 ms, the X ray
    0-6 dB under the O, and Doppler shifts of +-0-0.5 Hz (independent per mode)."""
    rng = np.random.default_rng([seed, 6])
    rays = []
    for m in (0.0, d.delay):
        ox, px, sh = rng.uniform(0.05, 1.0), rng.uniform(-6, 0), rng.uniform(0, 0.5)
        rays += [(m, 0.0, d.doppler, sh), (m + ox, px, d.doppler, -sh)]
    return hfchannel.RayPreset("random", tuple(rays))


def _channel(x, d: Draw, seed: int, noise: bool) -> np.ndarray:
    if d.rays:
        preset = random_four_ray(d, seed) if d.rays == "random" else hfchannel.RAY_PRESETS[d.rays]
        return hfchannel.apply_channel(x, snr_db=d.snr if noise else None, freq_offset_hz=d.cfo, ppm=d.ppm,
                                       fading_preset=preset, seed=seed, taps=d.taps)
    if d.paths in (0, 3, 4):
        y = x.astype(np.float64)
        s_power = hfchannel.active_power(y)
        y = hfchannel.sample_clock_offset(y, d.ppm)
        y = hfchannel.freq_shift(y, d.cfo)
        y = {3: three_path, 0: general_paths, 4: diffuse}[d.paths](y, d, seed)
        return hfchannel.awgn(y, d.snr, seed=seed + 1, s_power=s_power) if noise else y
    preset = hfchannel.FadingPreset("x", d.doppler, d.delay) if d.doppler > 0 else None
    return hfchannel.apply_channel(x, snr_db=d.snr if noise else None, freq_offset_hz=d.cfo, ppm=d.ppm,
                                   fading_preset=preset, seed=seed, taps=d.taps)


def pilot_twin(x_len: int, n_air: int, spec, lead: int) -> np.ndarray:
    """eq_floor._pilot_only_twin: the burst's layout with every symbol a pilot, `lead` samples (modulate's
    universal front) later than PAD."""
    b, sb = ofdm.band(spec.band), ofdm.band(spec.sync_band)
    syms = np.tile(b.pilot, (n_air * SYMS_PER_FRAME + 1, 1))
    hdr = np.tile(sb.pilot, (modem.header_samples(spec.sync_band) // NSYM, 1))
    body = np.concatenate([np.zeros(LEADIN_SAMPLES), sb.preamble_waveform(), sb.modulate_symbols(hdr),
                           b.modulate_symbols(syms), np.zeros(LEADOUT_SAMPLES)])
    return np.concatenate([np.zeros(PAD + lead), body, np.zeros(x_len - PAD - lead - len(body))])


def natural(r, y_audio) -> np.ndarray:
    """(n_air * 6 + 1, nc) the burst's grid, demodulated with r's timing and CFO."""
    spec, kc = r["spec"], r["kc"]
    n_air = len(r["hp"]) - 1
    z = freq_correct(to_baseband(y_audio), r["cfo"])
    pil = modem._sc_pil(spec.band, n_air, kc)
    raw, hp, _, _ = modem._demod_frames(z, r["p0"], n_air, r["shift"], r["phi_ref"], r["steps"], band=spec.band,
                                        slips_in=r["slips"], pil=pil, close_at=kc)
    b = ofdm.band(spec.band)
    return np.concatenate([raw.reshape(-1, b.nc), (hp[-1] * b.pilot)[None]])


def burst(d: Draw, seed: int):
    """(spec, sent payloads, clean TX audio, front length, Received or None): deterministic in (d, seed)."""
    spec = SUBMODES[d.mode]
    rng = np.random.default_rng(seed)
    sent = [rng.bytes(codes.payload_bytes(spec)) for _ in range(d.n_cw)]
    xm = modem.modulate(sent, spec)
    n_air = modem.frames_on_air(spec, d.n_cw)
    body = (LEADIN_SAMPLES + BANDS[spec.sync_band].preamble_samples + modem.header_samples(spec.sync_band)
            + (n_air * SYMS_PER_FRAME + 1) * NSYM + LEADOUT_SAMPLES)
    lead = len(xm) - body  # modulate's universal front, ahead of the burst
    x = np.concatenate([np.zeros(PAD), xm, np.zeros(PAD)])
    audio = channel(x, d, seed, True)
    try:
        r = modem.receive(audio, bands=[spec.sync_band])
    except modem.SyncError:
        return spec, sent, x, lead, None
    r["_audio"] = audio
    if r["spec"].name != spec.name or r["n_cw"] != d.n_cw:
        return spec, sent, x, lead, None
    return spec, sent, x, lead, r


def one(args) -> dict | None:
    d, seed = args
    spec, sent, x, lead, r = burst(d, seed)
    b = ofdm.band(spec.band)
    nc = b.nc
    n_air = modem.frames_on_air(spec, d.n_cw)
    if r is None:
        return dict(draw=asdict(d), seed=seed, sync_fail=True)
    kc, n_f = r["kc"], len(r["raw"])
    assert n_air == len(r["hp"]) - 1
    y = natural(r, r["_audio"])
    if LEAN:  # training reads no genie: a stand-in, and 2 of the 4 channel passes saved
        y_clean = ht = np.ones_like(y)
    else:
        y_clean = natural(r, channel(x, d, seed, False))
        ht = natural(r, channel(pilot_twin(len(x), n_air, spec, lead), d, seed, False)) / b.pilot

    T = n_air * SYMS_PER_FRAME + 1
    kind = np.zeros((T, nc), dtype=np.int8)
    xk = np.zeros((T, nc), dtype=np.complex64)
    bits_send = codes.spread(np.stack([codes.encode(spec, p, index=i) for i, p in enumerate(sent)]),
                             spec.bits_per_cu, nc=codes.spread_cells(spec))
    m = spec.bits_per_cu
    bits_send = bits_send.reshape(n_f, SYMS_PER_FRAME - 1, nc, m)
    bits = np.zeros((T, nc, m), dtype=np.uint8)
    h_l = np.zeros((T, nc), dtype=np.complex64)
    mse_l = np.zeros((T, nc), dtype=np.float32)
    est = r["est"]
    var_l = np.broadcast_to(modem.noise_var(est["h"], est), est["h"].shape)
    v_l = np.zeros((T, nc), dtype=np.float32)
    data_raw = modem.data_symbols(r["raw"])
    norm = [f for f in range(n_air) if f != kc]
    check = 0.0
    for j, f in enumerate(norm):
        P, PK, Dc = modem.sc_frame_cells(nc, f)
        g = np.zeros(SYMS_PER_FRAME * nc, dtype=np.int8)
        g[P] = 1
        kind[f * SYMS_PER_FRAME:(f + 1) * SYMS_PER_FRAME] = g.reshape(SYMS_PER_FRAME, nc)
        xf = np.zeros(SYMS_PER_FRAME * nc, dtype=np.complex64)
        xf[P] = b.pilot[PK]
        xk[f * SYMS_PER_FRAME:(f + 1) * SYMS_PER_FRAME] = xf.reshape(SYMS_PER_FRAME, nc)
        sl = slice(f * SYMS_PER_FRAME, (f + 1) * SYMS_PER_FRAME)
        for arr, src in ((bits, bits_send[j].reshape(-1, m)), (h_l, est["h"][j].reshape(-1)),
                         (mse_l, est["mse"][j].reshape(-1)), (v_l, var_l[j].reshape(-1))):
            a = arr[sl].reshape(SYMS_PER_FRAME * nc, *arr.shape[2:])
            a[Dc] = src
            arr[sl] = a.reshape(arr[sl].shape)
        yf = y[sl].reshape(-1)
        check = max(check, float(np.max(np.abs(yf[Dc] - data_raw[j].reshape(-1)))))
    if kc is not None:
        sl = slice(kc * SYMS_PER_FRAME, (kc + 1) * SYMS_PER_FRAME)
        kind[sl] = 2
        kind[kc * SYMS_PER_FRAME] = kind[kc * SYMS_PER_FRAME + SYMS_PER_FRAME - 1] = 1
        xk[kc * SYMS_PER_FRAME] = modem.copy_open(b)
        xk[kc * SYMS_PER_FRAME + SYMS_PER_FRAME - 1] = modem.copy_close(b)
    kind[-1] = 1
    xk[-1] = b.pilot
    # per-carrier gain twin -> real burst, from the noiseless copy's pilot cells
    pm = kind == 1
    ls = np.where(pm, y_clean / np.where(pm, xk, 1), 0)
    gain = np.sum(ls * np.conj(ht) * pm, axis=0) / np.sum(np.abs(ht) ** 2 * pm, axis=0)
    # data cells clip with gain g while ACE modes restore their pilots: fit the data cells' own gain on the
    # noiseless copy against the sent points
    pts = constellation.load(spec.constellation)
    lab = constellation.label_bits(m)
    idx = np.zeros((T, nc), dtype=int)
    for i in range(m):
        idx = idx * 2 + bits[..., i]
    lut = np.empty(2**m, dtype=int)
    lut[[int("".join(map(str, row)), 2) for row in lab.astype(int)]] = np.arange(2**m)
    xd = np.where(kind == 0, pts[lut[idx]], 0)
    dm = kind == 0
    hx = ht * xd
    g_d = np.sum(y_clean * np.conj(hx) * dm, axis=0) / np.maximum(np.sum(np.abs(hx) ** 2 * dm, axis=0), 1e-30)
    ht = np.where(dm, ht * g_d, ht * gain)
    return dict(draw=asdict(d), seed=seed, sync_fail=False, y=y.astype(np.complex64), y_clean=y_clean.astype(np.complex64),
                h=ht.astype(np.complex64), kind=kind, x=xk, xd=xd.astype(np.complex64), bits=bits, h_l=h_l, mse_l=mse_l, var_l=v_l,
                n0=float(est["n0"]), clip_ratio=float(est["clip_ratio"]), cfo_err=float(r["cfo"] - d.cfo),
                replay_err=check)


def _init(max_secs, lean=False):
    global MAX_SECS, LEAN
    MAX_SECS, LEAN = max_secs, lean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bursts", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--fixed", default=None, help="a preset name (or 'awgn'): fixed channel, --snr cells")
    ap.add_argument("--snr", type=float, nargs="+", default=[0, 5, 10, 15, 20])
    ap.add_argument("--taps", default="gaussian")
    ap.add_argument("--paths", type=int, default=2)
    ap.add_argument("--n-cw", type=int, default=4)
    ap.add_argument("--general", action="store_true", help="random draws from random_draw_general")
    ap.add_argument("--tone-db", type=float, default=0.0)
    ap.add_argument("--impair", action="store_true", help="impaired() on every burst")
    ap.add_argument("--tones", action="store_true", help="random_tones on every random draw")
    ap.add_argument("--max-secs", type=float, default=0.0)
    ap.add_argument("--mix", action="store_true", help="half random_draw, half random_draw_general")
    ap.add_argument("--lean", action="store_true", help="keep only what nn_rx_train reads")
    a = ap.parse_args()
    global MAX_SECS
    MAX_SECS = a.max_secs
    if a.modes in (["all"], ["narrow"]):  # every LDPC data mode of w and w48, or of n10 and n4
        want = ("w", "w48") if a.modes == ["all"] else ("n10", "n4")
        a.modes = [k for k, sp in SUBMODES.items() if getattr(sp, "band", None) in want and sp.code == "ldpc"]
    jobs = []
    for i in range(a.bursts):
        seed = a.seed0 + i
        rng = np.random.default_rng([seed, 7])
        if a.fixed is None:
            gen = a.general or (a.mix and rng.random() < 0.5)
            d = (random_draw_general if gen else random_draw)(rng, a.modes)
            if a.impair:
                d = Draw(**{**asdict(d), "impair": True})
            if a.tones:
                d = Draw(**{**asdict(d), "tones": True})
        else:
            p = {**hfchannel.FADING_PRESETS, **hfchannel.ITU_PRESETS}.get(a.fixed)
            ray = hfchannel.RAY_PRESETS.get(a.fixed)
            if ray is not None:  # spread and mode delay recorded from its rays, for the genie-spread arm
                p = hfchannel.FadingPreset(a.fixed, ray.rays[0][2], ray.rays[2][0])
            if p is None and a.fixed != "awgn":
                raise SystemExit(f"unknown channel {a.fixed}")
            d = Draw(mode=a.modes[i % len(a.modes)], n_cw=a.n_cw, snr=a.snr[(i // len(a.modes)) % len(a.snr)],
                     doppler=p.doppler_hz if p else 0.0, delay=p.delay_ms if p else 0.0,
                     cfo=float(rng.uniform(-60, 60)), ppm=float(rng.uniform(-30, 30)), taps=a.taps, paths=a.paths,
                     tone_db=a.tone_db, impair=a.impair, rays=a.fixed if a.fixed in hfchannel.RAY_PRESETS else "")
        jobs.append((d, seed * 2))  # channel uses seed and seed + 1
    from multiprocessing import Pool
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers, initializer=_init, initargs=(a.max_secs, a.lean)) as pool:
        res = pool.map(one, jobs, chunksize=4)
    if a.lean:
        for r in res:
            for k in ("y_clean", "xd", "x_clean"):
                r.pop(k, None)
    import pickle
    with open(out / "bursts.pkl", "wb") as fh:
        pickle.dump(res, fh, protocol=5)
    ok = [r for r in res if not r["sync_fail"]]
    print(f"{len(ok)}/{len(res)} received; max replay err {max((r['replay_err'] for r in ok), default=0):.2e}",
          flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
