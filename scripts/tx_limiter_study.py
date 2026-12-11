"""arq.phy.full_scale's limiter: the hard per-sample envelope limit (each sample times min(1, 1 / its
envelope)) at the mode's worst regrowth (config.tx_regrowth_db), against a smooth look-ahead gain at a
lower regrowth percentile. Per mode, over bursts of random size (as scripts/tx_regrowth.py):

- avg: mean power over the active samples at full-scale peak, dB, relative to the hard arm;
- peak: the output's envelope peak (exact hilbert), dB over full scale;
- oob: in the worst 64 ms frame, power outside the TX bandpass widened by --guard Hz either side, dB
  under that frame's in-band power;
- dist: what the limiters changed (output minus the unlimited burst at the same gain), dB under it.

The margin's percentile comes from --train seeds, the arms are scored on --seeds fresh ones.

    uv run python scripts/tx_limiter_study.py --modes w48-64l-r2/3 w48-256l-r5/8
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import dataclasses  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
from scipy import ndimage, signal  # noqa: E402

from data2g import config, cpm, modem  # noqa: E402
from data2g.arq import engine, phy  # noqa: E402
from data2g.arq.modes import MODES, burst_seconds, is_cpm  # noqa: E402
from data2g.waveform import dsp  # noqa: E402

from tx_regrowth import MAX_S, _burst  # noqa: E402

PERCENTILES = (100, 50, 25, 10, 0)
HALF_WIDTHS = (8, 16)  # samples at 8 kHz: 1, 2 ms
ABS_DB = (1.0, 0.5, 0.0)  # fixed margins over the clip level, dB


def smooth_gain(env: np.ndarray, h: int) -> np.ndarray:
    """A gain <= min(1, 1 / env) everywhere: the running min over +-2h, then two +-h boxcars."""
    r = np.minimum(1.0, 1.0 / np.maximum(env, 1e-12))
    m = ndimage.minimum_filter1d(r, 4 * h + 1, mode="nearest")
    g = ndimage.uniform_filter1d(m, 2 * h + 1, mode="nearest")
    return ndimage.uniform_filter1d(g, 2 * h + 1, mode="nearest")


def hard(y: np.ndarray) -> np.ndarray:
    return y * np.minimum(1.0, 1.0 / np.maximum(dsp.envelope(y), 1e-12))


def bursts(name: str, seeds, top: int, with_front: bool):
    spec = MODES[name]
    k = 2 if is_cpm(spec) else 1
    for seed in seeds:
        rng = np.random.default_rng([seed, 0])
        n = int(rng.integers(k + 1, top + 1)) if top > k else k
        yield phy.tx_audio(dataclasses.replace(_burst(name, spec, n, 0, rng), front=with_front))


def score(y: np.ndarray, ref: np.ndarray, bp, guard: float) -> tuple[float, float, float, float]:
    """(avg dB, peak dB over full scale, worst frame's out-of-band dB under its in-band, distortion dB):
    distortion: y - ref (the same burst at the same gain, unlimited) under ref's power."""
    env = np.abs(signal.hilbert(y))
    active = env > 0.1 * np.sqrt(np.mean(y ** 2))
    avg = 10 * np.log10(np.mean(y[active] ** 2))
    f, _, p = signal.spectrogram(y, fs=config.FS, nperseg=512, noverlap=256)
    inb = (f >= bp[0] - guard) & (f <= bp[1] + guard)
    live = p[inb].sum(0) > 1e-3 * p[inb].sum(0).max()
    oob = 10 * np.log10(np.max(p[~inb][:, live].sum(0) / p[inb][:, live].sum(0)))
    dist = 10 * np.log10(max(np.sum((y - ref)[active] ** 2), 1e-30) / np.sum(ref[active] ** 2))
    return avg, 20 * np.log10(np.max(env)), oob, dist


def run(job):
    name, top, train, seeds, guard, with_front = job
    spec = MODES[name]
    level = dsp.clip_level(cpm.GRIDS[spec.grid].clip_db if is_cpm(spec) else spec.headroom)
    if is_cpm(spec):
        raise SystemExit(f"{name}: OFDM modes only (a CPM burst's filter is its cap's, cpm.TX_FILTERS)")
    bp = modem.BANDS[spec.sync_band].tx_bandpass
    grow = [20 * np.log10(np.max(dsp.envelope(x)) / level) for x in bursts(name, range(1000, 1000 + train), top, with_front)]
    k_hard = config.tx_regrowth_db(name)
    arms = {"hard": (k_hard, None)}
    for q in PERCENTILES:
        arms[f"p{q}/hard"] = (float(np.percentile(grow, q)), None)
        for h in HALF_WIDTHS:
            arms[f"p{q}/h{h}"] = (float(np.percentile(grow, q)), h)
    for kdb in ABS_DB:
        arms[f"k{kdb:g}/h{HALF_WIDTHS[-1]}"] = (kdb, HALF_WIDTHS[-1])
    res = {a: [] for a in arms}
    for x in bursts(name, range(seeds), top, with_front):
        for a, (kdb, h) in arms.items():
            ref = x / (level * 10 ** (kdb / 20))
            y = ref if h is None else ref * smooth_gain(dsp.envelope(ref), h)
            res[a].append(score(hard(y), ref, bp, guard))
    return name, k_hard, grow, {a: np.array(v) for a, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--train", type=int, default=40)
    ap.add_argument("--guard", type=float, default=100.0, help="Hz past the TX bandpass counted in-band")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--front", action="store_true", help="bursts with the universal front (default: none, as in session)")
    a = ap.parse_args()
    accept = dict(engine.receive_accept().max_cw)
    jobs = []
    for name in a.modes:
        spec = MODES[name]
        top = 2 + cpm.MAX_DATA if is_cpm(spec) else accept[name]
        while top > 1 and burst_seconds(spec, top, is_cpm(spec)) > MAX_S:
            top -= 1
        jobs.append((name, top, a.train, a.seeds, a.guard, a.front))
    with ProcessPoolExecutor(a.workers) as ex:
        for name, k_hard, grow, res in ex.map(run, jobs):
            print(f"\n{name}: hard K {k_hard:.2f} dB; train regrowth "
                  + " ".join(f"p{q} {np.percentile(grow, q):.2f}" for q in PERCENTILES))
            base = res["hard"][:, 0]
            print(f"  {'arm':12} {'avg vs hard':>12} {'(min..max)':>16} {'peak max':>9} {'oob worst':>9} {'dist mean':>9} {'dist max':>8}")
            for arm, v in res.items():
                d = v[:, 0] - base
                print(f"  {arm:12} {np.mean(d):+12.3f} {f'({d.min():+.2f}..{d.max():+.2f})':>16} "
                      f"{v[:, 1].max():+9.3f} {v[:, 2].max():+9.2f} {v[:, 3].mean():+9.2f} {v[:, 3].max():+8.2f}", flush=True)


if __name__ == "__main__":
    main()
