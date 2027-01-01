"""Do single-carrier modes have a place on FM? A screen against f55 and f108 (docs/fm-single-carrier-study.md).

The single-carrier body and turbo receiver of data2g.singlecarrier in FM's two widths, its mode's codeword, code rate and
bits a symbol those of the OFDM mode it is held against, so both send the same payload in the same width and about the same
time (2100 data symbols/s in 2700 Hz where f55 has 2083 cells/s), and the answer is a shift in dB of CNR.

What the limit on FM is differs from HF, so the transmitter is chosen again (`shape`): `tilt` dB/octave over the band, the
clip applied to what the radio's modulator sees (behind a mic input's pre-emphasis), at `clip` dB over its rms, and the
drive a share of what 15 kHz occupied (26 dB down) allows.

The single carrier is given its timing and mode; the OFDM burst is found (bursts not found are counted apart). A burst is
about 1.06 s, one of f55's interleaving windows. Trial t has the same payloads, path and noise seed in every arm.

    DATA2G_PROFILE=fm python -m scripts.fm_single_carrier_study shapes --radio mic   # SNR after equalizing, by shape
    DATA2G_PROFILE=fm python -m scripts.fm_single_carrier_study loss --radio mic --out NAME
    DATA2G_PROFILE=fm python -m scripts.fm_single_carrier_study report --out NAME
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import contextlib
import csv
import functools
import inspect
import textwrap
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import signal

import data2g
from data2g import codes, config, constellation, fmchannel as F, modem, singlecarrier as sc
from data2g.arq import phy
from data2g.config import FS

ROOT = Path(__file__).resolve().parent.parent
assert ROOT in Path(data2g.__file__).resolve().parents and config.PROFILE == "fm", data2g.__file__
OUT = ROOT / "runs" / "fm_sc"
WIDTH_HZ = 15_000.0
FRAMES = 8  # an OFDM burst's: one interleaving window
PAD = FS // 2

# FM's radios put no echo past 2 ms, and their filters' responses are short: less delay to search than HF's
BANDS = {
    "f55": sc.Band("f55", 0, 0.125, 1800.0, 20, 3, (3, 10), clip_taps=401, late=40),  # 2400 Bd, 450..3150 Hz
    "f108": sc.Band("f108", 0, 0.125, 2975.0, 10, 3, (3, 5), clip_taps=401, late=40),  # 4800 Bd, 275..5675 Hz
}
sc.BANDS.update(BANDS)
SETS = {4: "c16-sc-r34", 6: "c64-sc-r34", 8: "c256-sc-r56"}  # learned for the single carrier on HF
MODES = {"f55": ("f55-qpsk-r60", "f55-16qam-r47", "f55-64l-r50", "f55-64l-r75", "f55-64l-r83", "f55-256l-r67", "f55-256l-r80", "f55-256l-r88"),
         "f108": ("f108-qpsk-r60", "f108-16qam-r41", "f108-64l-r59", "f108-64l-r80", "f108-256l-r75", "f108-256l-r87")}


def single(name: str) -> sc.Spec:
    """The single-carrier twin of an OFDM mode."""
    o = config.SUBMODES[name]
    m = constellation.bits_per_symbol(constellation.load(o.constellation))
    return sc.Spec(0, "sc-" + name, SETS.get(m, o.constellation), o.k, 40.0, 0.0, codes_bits(o), band=o.band)


def codes_bits(o) -> int:
    return o.coded_bits


def n_codewords(name: str) -> int:
    return max(1, FRAMES // config.SUBMODES[name].frames_per_cw)


# --- what the single carrier sends ---------------------------------------------------------

def tilt_fir(band: sc.Band, db_oct: float) -> np.ndarray:
    """The TX filter: the band, its power db_oct an octave steeper."""
    lo, hi = band.fc - band.width / 2, band.fc + band.width / 2
    f = np.linspace(0, FS / 2, 1025)
    g = (np.clip(f, lo, hi) / np.sqrt(lo * hi)) ** (db_oct / (20 * np.log10(2)))
    g[(f < lo - 60) | (f > hi + 60)] = 0
    return signal.firwin2(513, f, g, fs=FS)


def shape(a: np.ndarray, band: sc.Band, radio: str, tilt: float, clip: float | None) -> np.ndarray:
    """Symbols -> audio, unit rms. The clip is on the real signal at the radio's modulator, filtered three times."""
    r = F.RADIOS[radio]
    z = sc.shape(a, 60.0, band)[0]
    x = np.real(z * np.exp(2j * np.pi * band.fc * np.arange(len(z)) / FS))
    n = len(x)
    h, inband = tilt_fir(band, tilt), tilt_fir(band, 0.0)
    x = np.convolve(x, h, "same")
    if clip is not None:
        emp = (lambda q, inv: signal.lfilter(*F._emphasis(FS, r.emphasis_us, inverse=inv), q)) if r.path == "mic" else lambda q, inv: q
        for _ in range(3):
            u = emp(x, False)
            c = np.sqrt(np.mean(u**2)) * 10 ** (clip / 20)
            x = np.convolve(emp(np.clip(u, -c, c), True), inband, "same")[:n]
    return x / np.sqrt(np.mean(x**2))


@functools.lru_cache(maxsize=None)
def width_drive(name: str, radio: str, tilt: float, clip: float | None) -> float:
    spec = single(name)
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, n_codewords(name) * spec.coded_bits)
    return F.drive_for_bandwidth(shape(sc.symbols(bits, spec), spec.air, radio, tilt, clip), radio, WIDTH_HZ, "db26")[0]


def whiten(y: np.ndarray, radio: str) -> np.ndarray:
    """A discriminator's noise rises 6 dB an octave, and sc.Rx takes noise to be white: de-emphasis, if the radio has not."""
    return y if F.RADIOS[radio].path == "mic" else signal.lfilter(*F._emphasis(FS, 750.0, inverse=True), y)


# --- the receiver, with noise that comes in clicks ---------------------------------------------

CLICK = 6  # symbols the error is averaged over
CLICK_OVER = 3.0  # an error this far over the burst's median is a click's


def _with_clicks():
    """sc.Rx.equalize with a noise of its own per receiver sample (self.click) on top."""
    src = textwrap.dedent(inspect.getsource(sc.Rx.equalize))
    was = "w = 1 / (self.n0 + np.interp(self.t, self._grid(), self.mse)[j])"
    assert src.count(was) == 1
    ns = dict(vars(sc))
    exec(src.replace(was, "w = 1 / (self.n0 + (np.interp(self.t, self._grid(), self.mse) + self.click)[j])"), ns)
    return ns["equalize"]


class ClickTurbo(sc.Turbo):
    """sc.Turbo whose second look at each block knows where the first one's errors were large (an FM click, a dropout)."""

    def _look(self, rx, L, live):
        if "click" not in vars(rx):
            rx.click = np.zeros(rx.n)
            a, v, on = self.a[rx.syms].copy(), self.v[rx.syms].copy(), rx.is_data
            x, var = rx.equalize(a, v, np.ones_like(live))
            e = np.min(np.abs(x[:, None] - rx.pts) ** 2, 1)
            err = np.zeros(rx.n_sym)
            err[on] = e
            w = np.ones(CLICK)
            local = np.convolve(err, w, "same") / np.maximum(np.convolve(on.astype(float), w, "same"), 1)
            over = np.maximum(local - CLICK_OVER * np.median(local[on]), 0) * np.sum(rx.gam)
            rx.click = np.interp(np.arange(rx.n), rx.pad + sc.OS * np.arange(rx.n_sym), over)
        super()._look(rx, L, live)


def receive(y: np.ndarray, spec: sc.Spec, n_cw: int, at: int, clicks: bool, passes: int, trace: list | None = None):
    r = dict(family="single", spec=spec, n_cw=n_cw, band=spec.band, at=at, cfo=0.0, audio=y, preamble_start=0)
    r["turbo"] = (ClickTurbo if clicks else sc.Turbo)(r)
    return sc.decode(r, passes, trace)


if not getattr(sc.Rx, "_fm", False):
    sc.Rx.equalize, sc.Rx._fm, sc.Rx.click = _with_clicks(), True, 0.0
    # what this study's transmitter loses is fitted by the receiver as noise, not known to it beforehand
    sc.clipper = lambda spec: (1.0, 0.0)
    # FM audio has no Doppler (an RF one comes out as clicks). Left to find one, the receiver took a static burst in 24 to have 2.5 Hz
    # and lost it at any CNR. (Runs st_* and fa_* were made before this.)
    sc.SPREADS = (0.15,)


# --- bursts ----------------------------------------------------------------------------------------

def path_of(cond: str) -> tuple[str, float]:
    name, mhz = (cond.split("@") + ["146"])[:2]
    return name, float(mhz)


def through(x: np.ndarray, cond: str, radio: str, cnr: float, drive: float, t: int) -> np.ndarray:
    """x with PAD either side, its carrier on all through."""
    name, mhz = path_of(cond)
    ch = F.FmChannel(name, radio, cnr, seed=t, duration_s=6.0, carrier_mhz=mhz, drive_dev_hz=drive)
    return ch.apply(np.concatenate([np.zeros(PAD), x, np.zeros(PAD)]))


def payloads(spec, n: int, t: int) -> list[bytes]:
    rng = np.random.default_rng(1000 + t)
    return [rng.bytes(codes.payload_bytes(spec)) for _ in range(n)]


def sc_burst(name: str, radio: str, t: int, tilt: float, clip: float | None):
    spec, n = single(name), n_codewords(name)
    sent = payloads(spec, n, t)
    coded = np.stack([codes.encode(spec, p, 0, index=i) for i, p in enumerate(sent)])
    a = sc.symbols(sc.spread(coded, spec), spec)
    return spec, sent, a, shape(a, spec.air, radio, tilt, clip)


def group_delay(radio: str, band: sc.Band) -> int:
    """The radios' audio filters' delay at the carrier, samples."""
    r, x = F.RADIOS[radio], np.zeros(4096)
    x[1000] = 1.0
    y = F._band(F._band(x, r, FS), r, FS)
    Y = np.fft.rfft(y) * np.exp(2j * np.pi * np.fft.rfftfreq(4096) * 1000)
    f = np.fft.rfftfreq(4096, 1 / FS)
    k = np.abs(f - band.fc) < band.width / 3
    return int(round(-np.polyfit(2 * np.pi * f[k] / FS, np.unwrap(np.angle(Y))[k], 1)[0]))


def sc_trial(name, radio, cond, cnr, t, tilt, clip, share, clicks, passes, trace=None):
    spec, sent, a, x = sc_burst(name, radio, t, tilt, clip)
    y = whiten(through(x, cond, radio, cnr, share * width_drive(name, radio, tilt, clip), t), radio)
    at = PAD + spec.air.samples(spec.air.span) + group_delay(radio, spec.air)
    got = receive(y, spec, len(sent), at, clicks, passes, trace)
    return sum(not (ok and p == s) for (p, ok), s in zip(got, sent)), a


@contextlib.contextmanager
def ofdm_as(name: str, best: bool):
    """The mode as it ships, or at its best here: the single carrier's constellations, unclipped from 16-QAM up on either
    radio, and a receiver that knows it (what ships expects its headroom's clipping noise on a flat radio too)."""
    was, consts, cond = config.SUBMODES[name], config.clip_consts, modem.dsp.tx_condition
    m = constellation.bits_per_symbol(constellation.load(was.constellation))
    if best and m >= 4:
        new = replace(was, constellation=SETS[m])
        config.SUBMODES[name] = config.BY_INDEX[was.sync_band, was.index] = new
        config.clip_consts = lambda *a, **k: config.ClipConsts({1: 1.0}, 1.0, 0.0)
        modem.dsp.tx_condition = lambda x, h, *a, **k: cond(x, 40.0, *a, **k)
    try:
        yield config.SUBMODES[name]
    finally:
        config.SUBMODES[name] = config.BY_INDEX[was.sync_band, was.index] = was
        config.clip_consts, modem.dsp.tx_condition = consts, cond


def ofdm_burst(name: str, radio: str, t: int, tilt: float, best: bool):
    """tilt: dB/octave on top of what ships (flat: +3, mic: 0)."""
    with ofdm_as(name, best) as spec:
        sent = payloads(spec, n_codewords(name), t)
        x = modem.modulate(sent, spec, tx_path=F.RADIOS[radio].path)
    return sent, np.convolve(x, tilt_fir(BANDS[spec.band], tilt), "same") * (np.abs(x) > 0) if tilt else x


@functools.lru_cache(maxsize=None)
def ofdm_drive(name: str, radio: str, tilt: float, share: float | None, best: bool) -> float:
    """share: of the drive 15 kHz allows; None: what ships."""
    spec = config.SUBMODES[name]
    x = ofdm_burst(name, radio, 0, tilt, best)[1]
    if share is None:
        bits = constellation.bits_per_symbol(constellation.load(spec.constellation))
        share = config.FM_MIC_GAIN[bits] if F.RADIOS[radio].path == "mic" else 1.0
    return F.drive_for_bandwidth(x[np.abs(x) > 0], radio, WIDTH_HZ, "db26")[0] * share


def ofdm_trial(name, radio, cond, cnr, t, tilt=0.0, share=None, best=False):
    """(codewords lost, 1 if the burst was not found), decision-directed passes included, as in the ARQ."""
    sent, x = ofdm_burst(name, radio, t, tilt, best)
    y = through(x, cond, radio, cnr, ofdm_drive(name, radio, tilt, share, best), t)
    with ofdm_as(name, best) as spec:
        try:
            r = modem.receive(y)
        except modem.SyncError:
            return len(sent), 1
        if r["spec"].name != name or r["n_cw"] != len(sent):
            return len(sent), 1
        rx = phy.ModemRx(r, {}, None)
        return sum(codes.check(spec, *rx._decoded(i, spec), 0) != p for i, p in enumerate(sent)), 0


# --- the runs -----------------------------------------------------------------------------------------

def shape_job(args):
    """SNR of the equalized symbols against the sent ones, first pass, mean of 3 bursts, dB at each CNR."""
    name, radio, tilt, clip, share, cnrs = args
    out = []
    for cnr in cnrs:
        mse = []
        for t in range(3):
            trace = []
            _, a = sc_trial(name, radio, "static", cnr, t, tilt, clip, share, False, 1, trace)
            on = sc.layout(sc.n_data(single(name), n_codewords(name)), single(name).air)[0]
            mse.append(np.mean(np.abs(trace[0]["x"] - a[on]) ** 2))
        out.append(-10 * np.log10(np.mean(mse)))
    return name, radio, tilt, clip, share, width_drive(name, radio, tilt, clip), out


def shapes(a):
    name = a.modes[0] if a.modes else "f55-256l-r80"
    mic = F.RADIOS[a.radio].path == "mic"
    cnrs = (10, 14, 18, 24, 32)
    jobs = [(name, a.radio, tilt, clip, share, cnrs) for tilt in ((0.0, -3.0, -6.0) if mic else (0.0, 3.0, 6.0))
            for clip in (None, 3.0, 4.5, 6.0, 8.0) for share in ((1.0, 0.85, 0.7, 0.55) if mic else (1.0,))]
    print(f"{name} twin on {a.radio}: equalized SNR, dB, at CNR {cnrs}")
    with ProcessPoolExecutor(a.workers) as ex:
        for _, _, tilt, clip, share, drive, out in ex.map(shape_job, jobs):
            print(f"  tilt {tilt:+.0f} clip {clip or '-':>4} drive {share:.2f} x {drive:5.0f}: " + " ".join(f"{v:5.1f}" for v in out), flush=True)


ARMS = ("ofdm", "ofdm-best", "sc", "sc-click", "sc-1pass")
# 10% loss on a static path, dB CNR, mic and flat (the FM plan's ladder measurement): the grid's middle
KNEES = {"f55-qpsk-r60": (4, 3.25), "f55-16qam-r47": (5.25, 4.5), "f55-64l-r50": (7, 6.25), "f55-64l-r75": (9.75, 8.25),
         "f55-64l-r83": (11.25, 9.25), "f55-256l-r67": (14.25, 10), "f55-256l-r80": (19.25, 13.25), "f55-256l-r88": (27.25, 15.75),
         "f108-qpsk-r60": (None, 5.5), "f108-16qam-r41": (None, 6.5), "f108-64l-r59": (None, 11.5), "f108-64l-r80": (None, 15.75),
         "f108-256l-r75": (None, 19.75), "f108-256l-r87": (None, 23.75)}
AROUND = {"static": range(-5, 5), "flutter": range(-5, 6), "": range(-6, 31, 3)}  # dB from it; "": paths that fade
COLS = ("mode", "radio", "cond", "cnr", "trial", "arm", "lost", "unfound", "n")


def best_tx(name: str, radio: str) -> tuple[float, float]:
    """(tilt, share of the drive) for "ofdm-best", as swept on a mic radio (omic_*, 8 trials)."""
    m = constellation.bits_per_symbol(constellation.load(config.SUBMODES[name].constellation))
    return (-3.0, {6: 0.85, 8: 0.7}[m]) if F.RADIOS[radio].path == "mic" and m >= 6 else (0.0, 1.0)


def loss_job(args):
    name, radio, cond, t, cnrs, tx, otx, passes, arms = args
    rows = []
    mid = round(KNEES[name][F.RADIOS[radio].path == "flat"])
    cnrs = cnrs or [mid + d for d in AROUND.get(path_of(cond)[0], AROUND[""])]
    for cnr in cnrs:
        n = n_codewords(name)
        for arm in arms:
            if arm.startswith("ofdm"):
                got = ofdm_trial(name, radio, cond, cnr, t, *((*(best_tx(name, radio) if otx[1] is None else otx), True) if arm == "ofdm-best" else ()))
            else:
                got = sc_trial(name, radio, cond, cnr, t, *tx, arm == "sc-click", 1 if arm == "sc-1pass" else passes)[0], 0
            rows.append((name, radio, cond, cnr, t, arm, *got, n))
    return rows


def loss(a):
    OUT.mkdir(parents=True, exist_ok=True)
    modes = a.modes or MODES[a.band]
    jobs = [(m, a.radio, c, t, a.cnrs, (a.tilt, a.clip, a.share), (a.otilt, a.oshare), a.passes, a.arms) for m in modes for c in a.conditions
            for t in range(a.seed, a.seed + a.trials)]
    with (OUT / f"{a.out}.csv").open("w", newline="") as fh, ProcessPoolExecutor(a.workers) as ex:
        w = csv.writer(fh)
        w.writerow(COLS)
        for rows in ex.map(loss_job, jobs):
            w.writerows(rows)
            fh.flush()
    report(a)


def knee(cnrs, fail, level):
    bad = [i for i, f in enumerate(fail) if f > level]
    if not bad:
        return f"<={cnrs[0]:g}"
    i = bad[-1]
    return f">{cnrs[-1]:g}" if i == len(cnrs) - 1 else f"{np.interp(level, [fail[i + 1], fail[i]], [cnrs[i + 1], cnrs[i]]):.1f}"


def report(a):
    """Gains are against "ofdm-best", in dB: the loss integrated over the CNR grid, paired. "found": a burst that it did not find
    counts as lost by the single carrier too, whose timing was given."""
    cell, missed = defaultdict(lambda: defaultdict(dict)), defaultdict(dict)
    for name in a.out.split(","):
        with (OUT / f"{name}.csv").open() as fh:
            for r in csv.DictReader(fh):
                k, at = (r["mode"], r["radio"], r["cond"]), (int(r["trial"]), float(r["cnr"]))
                cell[k][r["arm"]][at] = int(r["lost"]) / int(r["n"])
                if r["arm"] == "ofdm-best":
                    missed[k][at] = int(r["unfound"])
    rng = np.random.default_rng(0)
    print("| mode | radio | path | " + " | ".join(ARMS) + " | sc gain | found | sc-click gain | found |")
    print("|---" * (len(ARMS) + 7) + "|")
    for k, arms in cell.items():
        ts, cs = (sorted({q[i] for q in arms["ofdm"]}) for i in (0, 1))
        g = {m: np.array([[d[t, c] for c in cs] for t in ts]) for m, d in arms.items()}
        miss = np.array([[missed[k][t, c] for c in cs] for t in ts])
        knees = [f"{knee(cs, g[m].mean(0), .1)} / {knee(cs, g[m].mean(0), .01)}" if m in g else "" for m in ARMS]
        gains = []
        for m in ("sc", "sc-click"):
            for loss in (g[m], np.maximum(g[m], miss)) if m in g else ():
                d = np.trapezoid(g["ofdm-best"] - loss, cs, axis=1)
                gains.append(f"{d.mean():+.2f} +- {np.std([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]):.2f}")
        print(f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(knees + gains) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["shapes", "loss", "report"])
    ap.add_argument("--radio", default="mic", choices=list(F.RADIOS))
    ap.add_argument("--band", default="f55", choices=list(BANDS))
    ap.add_argument("--modes", nargs="+")
    ap.add_argument("--conditions", nargs="+", default=["static"])
    ap.add_argument("--cnrs", nargs="+", type=float)
    ap.add_argument("--tilt", type=float, default=0.0)
    ap.add_argument("--clip", type=float)
    ap.add_argument("--share", type=float, default=1.0)
    ap.add_argument("--otilt", type=float, default=0.0)
    ap.add_argument("--oshare", type=float)
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=67200)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", default="loss")
    a = ap.parse_args()
    dict(shapes=shapes, loss=loss, report=report)[a.what](a)


if __name__ == "__main__":
    main()
