"""Symbol windowing that leaves the wire format alone, measured through the real modem.

    PYTHONPATH=. .venv/bin/python scripts/cp_window_study.py --bursts 96 --jobs 8 [--modes ...] [--channels ...]

rx-*: the receiver's Nyquist window (Muschallik 1996, reference 4 of Yadav et al. 2019). The useful window
      grows by r samples into the cyclic prefix that the measured delay support leaves free, and the r extra
      samples fold back onto their copies M later: "flat" halves both (least noise), "rc" cross-fades them
      (lower sidelobes), "mix" is their mean. r = NCP - support span - GUARD, none where the paths fill the prefix.
tx-W: the sender's symbol edges cross-faded over W samples, inside the prefix of the symbol after.

Every arm gets the same payloads, fades and noise. Shift: the arm's mutual information per bit (of the soft
bits, one scale fitted per arm so calibration does not count) read off the base arm's own MI-against-SNR curve,
so it is dB of SNR at equal average power; +- is over bursts (jackknife). cw: failed codewords.
"""

import os
import sys
from pathlib import Path

from data2g import threads

threads.limit(1)

import argparse  # noqa: E402
import functools  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
import data2g  # noqa: E402

assert Path(data2g.__file__).resolve().parent.parent == ROOT, data2g.__file__

from data2g import codes, equalizer, hfchannel, modem  # noqa: E402
from data2g.config import DEMOD_BACKOFF, FS, M, NCP, NSYM, SUBMODES  # noqa: E402
from data2g.waveform import dsp, ofdm  # noqa: E402

# n10 and n4 can't tell two paths closer than this apart (equalizer.PADDED_SLACK's comment), so their support may
# hide that much spread: without it n10-64l-r3/4 on mpp went from 5 failed codewords to 83 (flat), 14 (mix)
NARROW_BLUR = 16
GUARD = 4  # samples of the prefix kept free: timing drift (+-2 a step) and the delay support's own error
ARMS = ["base", "rx-flat", "rx-mix", "rx-rc", "tx-8", "tx-16", "tx-8+rx-flat"]
CHANS = ("awgn", "mpg", "mpp", "mpd")
STEPS = (-1.0, 0.0, 1.0)  # dB: the base arm's curve around the cell's SNR

_state = dict(kind=None, r=0, taper=0, used=0, narrow=False)
_demod, _mod, _shift = ofdm.Band.demod_window, ofdm.Band.modulate_symbols, equalizer.window_shift


@functools.lru_cache(maxsize=None)
def _weights(kind: str, r: int) -> np.ndarray:
    """The window's rising edge: the weight of each early copy (its late one gets 1 - it)."""
    rc = 0.5 - 0.5 * np.cos(np.pi * (np.arange(r) + 0.5) / r)
    return {"flat": np.full(r, 0.5), "rc": rc, "mix": 0.25 + 0.5 * rc}[kind]


def demod_window(self, z, start, backoff=0):
    r = _state["r"] // 2 * 2
    s = start - backoff
    if backoff != DEMOD_BACKOFF or not r or s < r // 2 or s + M + r // 2 > len(z):
        return _demod(self, z, start, backoff)
    a = s - r // 2
    w = z[s:s + M].copy()
    early, late = z[a:a + r], z[a + M:a + M + r]  # the same r samples of the symbol, M apart
    f = late + (early - late) * _weights(_state["kind"], r)
    w[M - r // 2:], w[:r // 2] = f[:r // 2], f[r // 2:]
    return (2.0 / M) * (self.demod @ w)


def window_shift(support):
    if _state["kind"]:
        blur = NARROW_BLUR if _state["narrow"] else 0
        _state["r"] = int(np.clip(NCP - (support[1] - support[0]) - GUARD - blur, 0, NCP))
        _state["used"] = _state["r"] // 2 * 2
    return _shift(support)


def modulate_symbols(self, symbols):
    w = _state["taper"]
    if not w:
        return _mod(self, symbols)
    n = len(symbols)
    seg = np.real(symbols @ np.concatenate([self.mod, self.mod[NCP:NCP + w]]).T)  # w samples of cyclic suffix
    up = 0.5 - 0.5 * np.cos(np.pi * (np.arange(w) + 0.5) / w)
    x = seg[:, :NSYM].copy()
    x[1:, :w] = x[1:, :w] * up + seg[:-1, NSYM:] * up[::-1]
    return x.reshape(-1)


def check():
    """The folded windows leave the carriers orthogonal, cut noise by what they should and, rc, a far tone."""
    b, n = ofdm.band("w48"), np.arange(M + 100)
    noise = np.random.default_rng(0).normal(size=(400, M + 100)) + 0j
    got = {}
    for kind in (None, "flat", "rc"):
        _state.update(kind=kind, r=24)
        if kind is None:
            _state["r"] = 0
        dm = lambda z: demod_window(b, z, 50 + DEMOD_BACKOFF, DEMOD_BACKOFF)  # noqa: E731
        y = np.abs(dm(np.exp(2j * np.pi * b.bb[7] * n / FS))) / 2
        assert abs(y[7] - 1) < 1e-9 and np.delete(y, 7).max() < 1e-9, kind
        far = np.abs(dm(np.exp(2j * np.pi * (b.bb[0] - 325.0) * n / FS)))[20:]
        got[kind] = np.mean([np.abs(dm(z)) ** 2 for z in noise]), np.mean(far**2)
    _state.update(kind=None, r=0)
    db = {k: (10 * np.log10(got[None][0] / v[0]), 10 * np.log10(got[None][1] / v[1])) for k, v in got.items()}
    print("window self-check, r = 24: noise cut, far-tone cut (dB): " + ", ".join(f"{k} {v[0]:.2f} {v[1]:.1f}" for k, v in db.items() if k))
    assert abs(db["flat"][0] - 0.34) < 0.05 and db["rc"][1] > 10


def burst(args):
    mode, chan, snr, seed, tone = args
    spec = SUBMODES[mode]
    rng = np.random.default_rng(seed)
    n_cw = max(2, 12 // spec.frames_per_cw)
    pay = [rng.bytes(codes.payload_bytes(spec)) for _ in range(n_cw)]
    bits = np.stack([codes.encode(spec, p, 0, index=i) for i, p in enumerate(pay)])
    lead, cfo, tf = int(rng.uniform(0.3, 0.5) * FS), rng.uniform(-20, 20), rng.uniform(400, 2600)
    out = {}
    for arm in ARMS:
        parts = arm.split("+")
        _state.update(kind=None, r=0, used=0, taper=next((int(p[3:]) for p in parts if p[:3] == "tx-"), 0))
        burst_bits = codes.spread(bits, spec.bits_per_cu, codes.spread_group(spec), codes.spread_cells(spec))
        y = modem.modulate_bits(burst_bits, spec)
        env = np.abs(dsp.analytic(y)) ** 2
        peak = 10 * np.log10(env.max() / (2 * dsp.active_power(y)))
        x = np.concatenate([np.zeros(lead), y, np.zeros(FS // 4)])
        kind = next((p[3:] for p in parts if p[:3] == "rx-"), None)
        for d in STEPS if arm == "base" else (0.0,):
            # echo: no fading, a second path 3.5 ms late and 17 dB down, under delay_support's -15 dB floor
            xc = x + 10 ** (-17 / 20) * np.roll(x, 28) if chan == "echo" else x
            z = hfchannel.apply_channel(xc, snr_db=snr + d, freq_offset_hz=cfo, ppm=10, seed=seed, fading_window_s=8.0,
                                        fading_preset=None if chan in ("awgn", "echo") else hfchannel.ITU_PRESETS.get(chan, chan))
            if tone is not None:
                z = z + np.sqrt(2 * dsp.active_power(y) * 10 ** (tone / 10)) * np.cos(2 * np.pi * tf * np.arange(len(z)) / FS)
            _state.update(kind=kind, r=0, narrow=spec.band in ("n10", "n4"))
            try:
                r = modem.receive(z, known=dict(start=_start(x, lead, spec), cfo=cfo, spec=spec, n_cw=n_cw))
            except Exception as e:  # noqa: BLE001 (counted and printed: no arm may lose bursts quietly)
                out[arm, d] = (None, n_cw, peak, 0, repr(e))
                continue
            soft = modem.burst_soft(r)
            _state["r"] = 0
            fails = sum(p != q[0] for p, q in zip(pay, codes.decode_many(spec, soft)))
            v = soft * (1.0 - 2.0 * bits)  # (bits are uint8)
            out[arm, d] = (v if v.mean() > 0 else -v, fails, peak, _state["used"], None)
    s = np.geomspace(0.3, 2, 12)
    curve = lambda v: np.zeros(12) if v is None else np.array([1 - np.mean(np.logaddexp(0, -k * v)) / np.log(2) for k in s])  # noqa: E731
    return {k: (curve(v[0]), *v[1:]) for k, v in out.items()}, n_cw


def _start(x, lead, spec):
    from data2g.config import LEADIN_SAMPLES

    return lead + LEADIN_SAMPLES


def shift_db(res, arm, keep):
    pick = lambda a, d: np.mean([res[i][0][a, d][0] for i in keep], axis=0).max()  # noqa: E731
    base = [pick("base", d) for d in STEPS]
    v = pick(arm, 0.0)
    assert 0 < v < 1 and 0 < base[0] < base[1] < base[2] < 1, (v, base)
    p = np.polyfit(np.array(base) - base[1], STEPS, 2)  # SNR as a function of MI
    return float(np.polyval(p, v - base[1]) - np.polyval(p, 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["w48-qpsk-r1/2", "w48-16qam-r3/4", "w48-64l-r3/4"])
    ap.add_argument("--channels", nargs="+", default=["awgn", "mpg", "mpp", "mpd"])
    ap.add_argument("--bursts", type=int, default=96)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tone", type=float, default=None, help="a steady tone in or by the band, dB over the signal")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--snr", type=float, default=0.0, help="dB added to each mode's 10%% point")
    a = ap.parse_args()
    ARMS[:] = ["base"] + [k for k in a.arms if k != "base"]

    import native_subs
    from data2g.arq import policy as gear

    native, why = native_subs.import_native()
    if native is None:
        sys.exit(f"data2g_native: {why}")
    # the decoder only: the receive chain under test stays Python
    native_subs.apply(native_subs.build(native, skip=set(native_subs.PROVIDERS) - {"base", "codes"}))
    ofdm.Band.demod_window, ofdm.Band.modulate_symbols = demod_window, modulate_symbols
    equalizer.window_shift = window_shift

    check()
    with Pool(a.jobs) as pool:
        for mode in a.modes:
            for chan in a.channels:
                col = CHANS.index(chan if chan in CHANS else "awgn" if chan == "echo" else "mpd")
                snr = gear.MODE_THRESHOLDS[mode][col] + a.snr  # the mode's 10% point
                res = pool.map(burst, [(mode, chan, snr, a.seed + k, a.tone) for k in range(a.bursts)], chunksize=1)
                n = len(res)
                cw = sum(r[1] for r in res)
                lost = sum(v[4] is not None for r in res for v in r[0].values())
                print(f"{mode} {chan} at {snr:g} dB{'' if a.tone is None else f', tone {a.tone:+g} dB'}, {cw} cw"
                      + (f", RECEIVE FAILED {lost} times" if lost else ""), flush=True)
                for arm in ARMS:
                    d = shift_db(res, arm, range(n))
                    blocks = np.array_split(np.arange(n), 12)
                    j = np.array([shift_db(res, arm, np.setdiff1d(np.arange(n), b)) for b in blocks])
                    se = np.sqrt((len(j) - 1) / len(j) * np.sum((j - j.mean()) ** 2))
                    pk = np.mean([r[0][arm, 0.0][2] for r in res])
                    used = np.mean([r[0][arm, 0.0][3] for r in res])
                    fails = sum(r[0][arm, 0.0][1] for r in res)
                    print(f"  {arm:13s} {d:+5.2f} +-{se:4.2f} dB  peak {pk:5.2f} dB  r {used:4.1f}  cw failed {fails}", flush=True)


if __name__ == "__main__":
    main()
