"""Can a receiver choose the sender's band, tilt and level from one sounding, told nothing of the radios? (docs/fm-adaptive.md)

Radio pairs drawn at random as in fm_adapt_study, here with other low and high corners too. The operator has set one level, right for
the baseline band within LEVEL_DB; the modem may lower it, never raise it. The deviation is not known to anyone.

OFFSETS: how much quieter than the baseline each band and tilt goes, so that none is wider on the air than the baseline is: the
quieter of what a mic's and a flat transmitter need, since the modem is not told which it has.

The receiver (choose) has the probe's tones and staircase (arq.probe): signal and noise a tone, distortion a level. From those, the S/N of
every carrier in any format, and the rate of the best code it would carry. It names the best.

Judged by what a burst in that format then gets: each carrier's true S/N and distortion, the best code for it. Against the three set-ups
there are today, the best of them taken for each pair (an operator who never gets it wrong), and the best format of all.

    DATA2G_PROFILE=fm python -m scripts.fm_band_study [--pairs 60] [--workers 14]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

import data2g
from data2g import config, constellation, fmchannel as F, singlecarrier as sc
from data2g.arq import probe as PR
from data2g.config import FS
from scripts import fm_adapt_study as A, fm_format_study as S

assert Path(__file__).resolve().parent.parent in Path(data2g.__file__).resolve().parents and config.PROFILE == "fm"

LOWS, TOPS = (300, 450, 600, 900), (2000, 2400, 2750, 3150, 3700, 4300, 5000, 5650, 6400)
TILTS = (-3.0, 0.0, 3.0)
BACKOFFS = (0.0, 1.5, 3.0, 5.0, 8.0)  # dB
BASE = (450, 3150, 0.0)  # band and tilt
LEVEL_DB = (-8.0, 2.0)
NUM = "40ms/12"
PROBE_LEVEL = 0.55  # of a unit-rms burst's (ping.tx_level)
MARGIN_DB = 1.0
SYMS = 24


def formats():
    return [(lo, hi, t) for lo in LOWS for hi in TOPS for t in TILTS]


@functools.lru_cache(maxsize=None)
def noise_burst(lo, hi, t):
    """(cells, audio of unit rms): SYMS symbols of Gaussian cells."""
    M = S.NUMEROLOGIES[NUM][0]
    k = np.arange(int(np.ceil(lo * M / FS)), int(hi * M / FS) + 1)
    rng = np.random.default_rng(5)
    X = (rng.normal(size=(SYMS, len(k))) + 1j * rng.normal(size=(SYMS, len(k)))) / np.sqrt(2)
    s = np.zeros((SYMS, M // 2 + 1), complex)
    s[:, k] = X * S.tilt(k, M, t)
    s = np.fft.irfft(s, M, axis=1)
    x = np.concatenate([s[:, -S.CP:], s], 1).ravel()
    return k, X, x / x.std()


def _offset(f):
    return [F.drive_for_bandwidth(noise_burst(*f)[2], r, S.WIDTH_HZ, "db26")[0] for r in ("mic", "flat")]


def offsets(ex) -> dict:
    """(lo, hi, tilt) -> dB against the baseline (0 at most), and each radio's own."""
    fs = formats()
    d = np.array(list(ex.map(_offset, fs)))
    db = 20 * np.log10(d / d[fs.index(BASE)])
    return {f: (min(0.0, float(v.min())), *map(float, v)) for f, v in zip(fs, db)}


@functools.lru_cache(maxsize=None)
def tables():
    """S/N grid, dB, and for each constellation its mutual information a bit, 0..1."""
    db, rng, out = np.arange(-6.0, 42.0, 1.0), np.random.default_rng(4), {}
    for code in S.CODES:
        name, m = config.SUBMODES[code].constellation, S.bits_of(code)
        if name in out:
            continue
        pts, n = constellation.load(name), 3000
        b = rng.integers(0, 2, (n, m))
        x, z, mi = constellation.modulate(b.ravel().astype(np.uint8), pts), (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2), []
        for q in db:
            v = 10 ** (-q / 10)
            L = sc.demap(x + np.sqrt(v) * z, np.full(n, v), np.zeros((n, m)), pts)[0]
            mi.append(1 - np.mean(np.logaddexp(0, -(1 - 2.0 * b) * L)) / np.log(2))
        out[name] = np.array(mi)
    return db, out


def rate(snr: np.ndarray, back: float = 0.0) -> float:
    """kbit/s of the best code over carriers with these S/N, `back` dB in hand: a code wants its rate and 0.04 of information."""
    db, mi = tables()
    q, best = 10 * np.log10(np.maximum(snr, 1e-6)) - back, 0.0
    M, every = S.NUMEROLOGIES[NUM]
    for code in S.CODES:
        s = config.SUBMODES[code]
        if np.mean(np.interp(q, db, mi[s.constellation])) >= s.k / s.coded_bits + 0.04:
            best = max(best, len(snr) * S.bits_of(code) * s.k / s.coded_bits * FS / (M + S.CP) * (1 - 1 / every) / 1000)
    return best


def reach(snr: np.ndarray, back: float) -> float:
    """rate() without its steps, for ranking formats: a code of any rate from 0.2 to 0.875. kbit/s."""
    db, mi = tables()
    q = 10 * np.log10(np.maximum(snr, 1e-6)) - back
    M, every = S.NUMEROLOGIES[NUM]
    best = 0.0
    for name, c in mi.items():
        r = min(float(np.mean(np.interp(q, db, c))) - 0.04, 0.875)
        best = max(best, r * constellation.bits_per_symbol(constellation.load(name)) if r >= 0.2 else 0.0)
    return best * len(snr) * FS / (M + S.CP) * (1 - 1 / every) / 1000


def choose(a: dict, off: dict, worse: float = 1.0, only=None, roof: float = np.inf):
    """(the rate expected, the format, the back-off) to ask for, from probe.analyse's result. worse: a factor on the distortion the
    staircase showed, learned since (settle); only: just this (format, back-off); roof: tops under this."""
    f, sd = PR.tone_hz(), a["sound"]
    sent = np.abs(np.fft.rfft(PR._period(PR.TONES)))[PR.TONES] ** 2 * (PROBE_LEVEL * 10 ** (PR.SOUND_DB / 20)) ** 2
    ok = sd["sig"] > 4 * sd["noise"] / PR.SOUND_MEAS
    gain = np.where(ok, sd["sig"], 1e-12) / sent  # received over sent power, a tone
    # a tone not heard at SOUND_DB may be in the staircase, 12 dB louder
    st, mine = a["steps"][PR.REF], np.isin(PR.TONES, PR.stair_tones())
    loud = np.abs(np.fft.rfft(PR._stair_period("mic")))[PR.stair_tones()] ** 2 * PROBE_LEVEL**2
    gain[mine] = np.where(ok[mine], gain[mine], np.where(st["sig"] > 4 * st["noise"] / PR.MEAS, st["sig"] / loud, 1e-12 / loud))
    noise = sd["noise"]
    levels, dist = [], []  # distortion over signal at each drive
    for g, s in zip(PR.STEPS_DB[:-1], a["steps"]):
        levels.append(g + 20 * np.log10(PROBE_LEVEL))
        dist.append(max(np.mean(s["hole"]) - np.mean(s["noise"]), 0.0) * len(s["sig"]) / max(s["sig"].sum(), 1e-30))
    o = np.argsort(levels)
    levels, dist = np.array(levels)[o], np.maximum(np.array(dist)[o], 1e-5) * worse
    M = S.NUMEROLOGIES[NUM][0]
    best = (0.0, BASE, 0.0)
    for fm, (o_db, *_) in off.items():
        if fm[1] >= roof or only and fm != only[0]:
            continue
        k = np.arange(int(np.ceil(fm[0] * M / FS)), int(fm[1] * M / FS) + 1)
        hz = k * FS / M
        g = 10 ** np.interp(hz, f, np.log10(gain))
        nz = np.interp(hz, f, noise) * PR.PERIOD / M * (M / PR.PERIOD) ** 2  # a bin of an M-point transform
        p = S.tilt(k, M, fm[2]) ** 2
        p = p / p.sum() * M**2 / 2  # |rfft|^2 of a unit-rms burst's carriers
        for b in (only[1],) if only else BACKOFFS:
            lv = o_db - b
            d = 10 ** np.interp(lv, levels, np.log10(dist))
            r = reach(1 / (nz / (p * g * 10 ** (lv / 10)) + d), MARGIN_DB)
            if r > best[0] * 1.005:
                best = (r, fm, b)
    return best


TRIES = 4  # data bursts
MISSED = 0.9  # of the rate promised: under it, no band with as high a top is tried again


def settle(a: dict, off: dict, burst) -> tuple:
    """choose, then what the data bursts themselves say: burst(format, back-off) -> its carriers' S/N. One that carries less than the
    sounding promised has more distortion than the staircase's band had (a mic radio's limiter, its pre-emphasis lifting a higher
    top): that much more is expected of every format, and the choice is made again. -> (first choice, the best of those sent)."""
    worse, sent, roof = 1.0, {}, np.inf
    for _ in range(TRIES):
        exp, fm, b = choose(a, off, worse, roof=roof)
        if (fm, b) in sent:
            break
        sent[fm, b] = got = reach(burst(fm, b), MARGIN_DB)
        if got < MISSED * exp and fm[1] > BASE[1]:
            roof = fm[1]
        lo, hi = 1.0, 1000.0
        if choose(a, off, lo, (fm, b))[0] > 1.03 * got:
            for _ in range(12):
                mid = np.sqrt(lo * hi)
                lo, hi = (lo, mid) if choose(a, off, mid, (fm, b))[0] < got else (mid, hi)
            worse = max(worse, lo)
    return next(iter(sent)), max(sent, key=sent.get), len(sent)


def true_rate(*a) -> float:
    return rate(true_snr(*a))


def true_snr(ch, fm, gain_db, burst) -> np.ndarray:
    k, X, x = noise_burst(*fm)
    M = S.NUMEROLOGIES[NUM][0]
    y = ch.apply(np.concatenate([np.zeros(1600), x * 10 ** (gain_db / 20), np.zeros(1600)]), burst=burst)
    best = None, -1.0
    for at in (1600, 1606, 1612):  # wherever the filters' delay puts it
        Y = S.symbols(y, at, NUM, k, SYMS)
        h = (Y * X.conj()).sum(0) / (np.abs(X) ** 2).sum(0)
        s = np.abs(h) ** 2 * np.mean(np.abs(X) ** 2, 0) / (np.mean(np.abs(Y - h * X) ** 2, 0) * SYMS / (SYMS - 1))
        best = max(best, (s, reach(s, 0.0)), key=lambda q: q[1])
    return best[0]


def job(args):
    seed, off, whole = args
    rng = np.random.default_rng([690, seed])
    tx, rx = (str(rng.choice(A.RADIOS)) for _ in range(2))
    vary = lambda n: replace(F.RADIOS[n], audio_lo_hz=rng.uniform(200, 550) if n.startswith("mic") else 10.0,  # noqa: E731
                             audio_hi_hz=rng.uniform(2500, 3400) if n.startswith("mic") else rng.uniform(3800, 7000))
    TX, RX = vary(tx), replace(vary(rx), if_bw_hz=11_000.0 if rx == "mic-narrow" else rng.uniform(13_000, 17_000))
    cnr, err = rng.uniform(8, 32), rng.uniform(*LEVEL_DB)
    ch = A.Link("static", TX, cnr, seed=seed, duration_s=6.0)
    # the operator's level: the baseline 15 kHz wide, or a 12.5 kHz radio at half that
    hz0 = F.drive_for_bandwidth(noise_burst(*BASE)[2], "mic" if tx.startswith("mic") else "flat", S.WIDTH_HZ, "db26")[0] * (0.5 if tx == "mic-narrow" else 1)
    ch.rx_radio, ch.hz = RX, hz0 * 10 ** (err / 20)
    y = ch.apply(PR.waveform("mic", PROBE_LEVEL))
    first, (fm, b), tries = settle(PR.analyse(y), off, lambda f, q: true_snr(ch, f, off[f][0] - q, 2))
    got = true_rate(ch, fm, off[fm][0] - b, 1)
    # today's set-ups: f55 as a mic radio sends it, f55 and f108 as a flat one does, the mic's back-off the best of its two
    today = {"f55 mic": max(true_rate(ch, BASE, -q, 1) for q in (0.0, 3.1, 5.2)), "f55 flat": true_rate(ch, (450, 3150, 3.0), 0.0, 1),
             "f108 flat": true_rate(ch, (300, 5650, 3.0), 0.0, 1)}
    top = max(true_rate(ch, f, off[f][0] - q, 1) for f in off for q in BACKOFFS) if whole else float("nan")
    return dict(tx=tx, rx=rx, cnr=cnr, err=err, fm=fm, back=b, first=true_rate(ch, first[0], off[first[0]][0] - first[1], 1), tries=tries, got=got, today=today, top=top, base=true_rate(ch, BASE, 0.0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=60)
    ap.add_argument("--first", type=int, default=0, help="the first pair's seed")
    ap.add_argument("--whole", type=int, default=0, help="pairs tried in every format too")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--write", action="store_true", help="the offsets into data2g/codes_data/fm/movable_offsets.json, and no more")
    a = ap.parse_args()
    if a.write:
        from data2g import movable as mv

        with ProcessPoolExecutor(a.workers) as ex:
            off = offsets(ex)
        rows = [[round(off[lo, hi, t][0], 2) for t in TILTS] for lo, hi in mv.BANDS]
        (Path(data2g.__file__).parent / "codes_data" / "fm" / "movable_offsets.json").write_text(json.dumps(
            {"note": "scripts/fm_band_study.py --write: dB a movable band's data go under a unit-rms 450..3150 Hz burst, so that no band is wider on the air "
                     "than that one, on a mic or a flat transmitter; a row per movable.BANDS, a column per tilt", "tilts": TILTS, "db": rows}, indent=0) + "\n")
        return
    tables()
    with ProcessPoolExecutor(a.workers) as ex:
        off = offsets(ex)
        print("offsets, dB against the baseline: mic / flat transmitter (the lower is used)")
        for t in TILTS:
            for lo in (300, 900):
                print(f"  tilt {t:+.0f} from {lo}: " + "  ".join(f"{hi}: {off[lo, hi, t][1]:+.1f}/{off[lo, hi, t][2]:+.1f}" for hi in TOPS))
        rows = list(ex.map(job, [(s, off, s < a.first + a.whole) for s in range(a.first, a.first + a.pairs)]))
    wide = lambda r: r["tx"].startswith("flat") and r["rx"].startswith("flat")  # noqa: E731
    print(f"\n{a.pairs} pairs: kbit/s, mean (rate of the best code for the S/N there was)")
    print(f"{'pairs':34} {'n':>4} {'baseline':>8} {'today, best':>11} {'1st choice':>10} {'settled':>7} {'settled < 95% of today':>22} {'of the best there is':>20}")
    for name, pick in (("both flat", wide), ("a mic radio at one end or both", lambda r: not wide(r)), ("  CNR 8-16", lambda r: r["cnr"] < 16),
                       ("  CNR 16-32", lambda r: r["cnr"] >= 16), ("all", lambda r: True)):
        q = [r for r in rows if pick(r)]
        best = np.array([max(r["today"].values()) for r in q])
        got = np.array([r["got"] for r in q])
        w = [r for r in q if r["top"] == r["top"]]
        tops = f"{np.mean([r['got'] for r in w]):.1f} of {np.mean([r['top'] for r in w]):.1f}" if w else ""
        print(f"{name:34} {len(q):4} {np.mean([r['base'] for r in q]):8.1f} {best.mean():11.1f} {np.mean([r['first'] for r in q]):10.1f} {got.mean():7.1f} {np.mean(got < 0.95 * best):22.2f} {tops:>20}")
    print(f"data bursts to settle: {np.mean([r['tries'] for r in rows]):.1f}")
    print("\nworst against today's best:")
    for r in sorted(rows, key=lambda r: r["got"] / max(max(r["today"].values()), 0.1))[:6]:
        print(f"  {r['tx']}>{r['rx']} CNR {r['cnr']:.0f} level {r['err']:+.0f}: {r['fm']} back {r['back']} first {r['first']:.1f} got {r['got']:.1f}; today " + ", ".join(f"{k} {v:.1f}" for k, v in r["today"].items()))


if __name__ == "__main__":
    main()
