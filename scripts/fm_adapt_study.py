"""Can one sounding (arq.probe) set an FM transmitter up without being told its radio? (docs/fm-adaptive.md)

Radio pairs drawn at random, the two ends independent: TX mic, mic-narrow, flat or flat-4k, RX the same, the sound card's
level off by up to +-LEVEL_DB from the right one, the IF filter 11 to 18 kHz, the receiver's audio gain unknown. The sender
knows none of it: it sends the untilted probe at its present level, behind a stretch of no carrier. The receiver works out

  the deviation of each tone, in Hz: with no carrier and the squelch open, a discriminator's output is noise whose density in
    Hz^2/Hz the IF filter's width alone sets (ref(), for 15 kHz). Tone over hiss at the same frequency is then the deviation,
    whatever the receive path's response and gain are;
  the transmit path: how that rises with frequency (a mic input's pre-emphasis: 6 dB an octave);
  the level: what the sender has to add to deviate as its path's modes should (TARGET);
  the bandwidth: where the tones' S/N ends (probe.summary).

With a closed squelch there is no hiss. Then the path comes from the tones' S/N instead: a discriminator's noise under a
carrier goes as f^2 and through the same receive path, so S/N times f^2 is the transmitter's response; the level from the
staircase (probe.best_step), as a ping has it today.

    DATA2G_PROFILE=fm python -m scripts.fm_adapt_study [--pairs 400] [--workers 14]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import signal

import data2g
from data2g import codes, config, fmchannel as F, modem
from data2g.arq import ping as PG, policy, probe as PR
from data2g.config import FS

assert Path(__file__).resolve().parent.parent in Path(data2g.__file__).resolve().parents and config.PROFILE == "fm"

RADIOS = ("mic", "mic-narrow", "flat", "flat-4k")
CONDS = ("static", "flutter", "mobile-rural")
# Hz rms (1 kHz's) of a unit-rms f55 burst, as the ladder was measured (fm_ladder_study.STATION_DRIVE); a 12.5 kHz radio: half
TARGET = {"mic": 1460.0, "mic-narrow": 730.0, "flat": 2350.0, "flat-4k": 2350.0}
LEVEL_DB = 10.0
HISS_S = 1.0
FIT_HZ = (600.0, 2700.0)  # what every path passes
HEARD = 4.0  # a tone counts if its power is this much over its own error (noise over the periods averaged)
ENOUGH = 0.6  # of the tones in FIT_HZ; fewer: no answer (sound again, or louder)
TOP_HZ, TOP_DB = (4600.0, 5400.0), 6.0  # WIDE: neither radio passes this this much worse than FIT_HZ foretells
MIC_SLOPE = 3.0  # dB an octave: a transmit path that rises more is a mic's


class Link(F.FmChannel):
    """A channel whose two radios differ. hz: deviation (at 1 kHz) of audio at 1.0; out in the same units."""

    rx_radio = "mic"
    hz = 1000.0

    def apply(self, x, t0=0.0, burst=0):
        was, rx = F.rx_audio, F.RADIOS[self.rx_radio] if isinstance(self.rx_radio, str) else self.rx_radio
        self.drive_dev_hz = self.hz * float(np.sqrt(np.mean(x[np.abs(x) > 0] ** 2)))
        F.rx_audio = lambda z, r, *a: was(z, rx, *a)
        try:
            return super().apply(x, t0, burst)
        finally:
            F.rx_audio = was


def psd(y: np.ndarray) -> np.ndarray:
    """Power per period and bin, as probe._periods has the tones'."""
    n = len(y) // PR.PERIOD
    return np.mean(np.abs(np.fft.rfft(y[: n * PR.PERIOD].reshape(n, -1) * np.hanning(PR.PERIOD), axis=1)) ** 2, 0) / np.mean(np.hanning(PR.PERIOD) ** 2)


@functools.lru_cache(maxsize=None)
def ref() -> np.ndarray:
    """The hiss of a 15 kHz IF filter, Hz^2 per period and bin, before any audio filter."""
    wide = F.Radio(path="flat", audio_lo_hz=1.0, audio_hi_hz=7190.0, ceiling_db=None, peak_dev_hz=None)
    rng = np.random.default_rng(1)
    z = rng.normal(size=F.rf_rate() * 20) + 1j * rng.normal(size=F.rf_rate() * 20)
    return psd(F.rx_audio(z, wide, FS, F.rf_rate(), 1.0))


def slope(f: np.ndarray, p: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """(dB an octave, dB at 1 kHz) of powers p at f where w, by least squares, the worst tenth left out."""
    db, o = 10 * np.log10(np.maximum(p, 1e-30)), np.log2(f / 1000)
    for _ in range(2):
        a, b = np.polyfit(o[w], db[w], 1)
        e = np.abs(db - a * o - b)
        w = w & (e <= np.quantile(e[w], 0.9))
    return float(a), float(b)


def falls(f: np.ndarray, p: np.ndarray, line: tuple[float, float]) -> float:
    """How far p's mean over TOP_HZ is under the line, dB."""
    w = (f >= TOP_HZ[0]) & (f <= TOP_HZ[1])
    return float(np.mean(line[0] * np.log2(f[w] / 1000) + line[1]) - 10 * np.log10(np.mean(np.maximum(p[w], 1e-30))))


def read(y: np.ndarray, hiss: np.ndarray | None, level: float) -> dict:
    """The receiver's side: audio from the probe's start, and of no carrier (None: squelched)."""
    a = PR.analyse(y)
    m = PR.summary(a, PG.level(y))
    f, sig, noise = PR.tone_hz(), a["sound"]["sig"], a["sound"]["noise"]
    fit = (f >= FIT_HZ[0]) & (f <= FIT_HZ[1])
    heard = fit & (sig > HEARD * noise / PR.SOUND_MEAS)
    sent = np.abs(np.fft.rfft(PR._period(PR.TONES) * 10 ** (PR.SOUND_DB / 20) * level))[PR.TONES] ** 2
    out = dict(wide_sn=m["hi_hz"] >= PR.WIDE_HZ, step=PR.best_step(m), answers=heard.sum() >= ENOUGH * fit.sum())
    if not out["answers"]:
        return out
    # the response by S/N: the noise under a carrier is f^2 through the same receive path
    out["slope_sn"] = slope(f, sig / np.maximum(noise, 1e-30) * f**2 / sent, heard)[0]
    if hiss is not None:
        h = psd(hiss)
        dev = sig / h[PR.TONES] * ref()[PR.TONES] / sent  # Hz^2
        line = slope(f, dev, heard)
        b = PR._bins * PR.BIN_HZ
        own = h[PR._bins] / ref()[PR._bins]  # the receive path's response: no carrier and no peer needed
        flat = slope(b, own, (b >= FIT_HZ[0]) & (b <= FIT_HZ[1]))
        out |= dict(slope=line[0], hz=10 ** (line[1] / 20), wide=falls(f, dev, line) < TOP_DB and falls(b, own, flat) < TOP_DB, rx_slope=flat[0])
    return out


# --- the same from an ordinary burst: its channel estimate in the tones' place --------------------------

@functools.lru_cache(maxsize=None)
def connect_burst(level: float = 1.0) -> tuple[str, np.ndarray, np.ndarray]:
    """(mode, one codeword's burst in the mode a NARROW session's CONNECT goes in, on the mic path's settings; |h|^2 per carrier with
    nothing between)."""
    mode = policy.GearShifter().connect_mode(1)
    spec = config.SUBMODES[mode]
    x = modem.modulate([bytes(range(codes.payload_bytes(spec)))], spec, tx_path="mic")
    est = modem.receive(np.pad(x, FS // 2))["est"]
    return mode, x, power(est)


def power(est: dict) -> np.ndarray:
    h = np.abs(np.asarray(est["h"])) ** 2
    return h.reshape(-1, h.shape[-1]).mean(0)


def read_burst(y: np.ndarray, hiss: np.ndarray) -> dict:
    mode, _, clean = connect_burst()
    try:
        r = modem.receive(y)
    except modem.SyncError:
        return dict(answers=False)
    if r["spec"].name != mode:
        return dict(answers=False)
    b = modem.BANDS[config.SUBMODES[mode].band]
    f = config.CARRIER0 + modem.RS * (b.k0 + np.arange(b.nc))
    k = np.round(f / PR.BIN_HZ).astype(int)
    line = slope(f, power(r["est"]) / clean * ref()[k] / psd(hiss)[k], (f >= FIT_HZ[0]) & (f <= FIT_HZ[1]))
    return dict(answers=True, slope=line[0], hz=10 ** (line[1] / 20))


def job(seed: int) -> dict:
    rng = np.random.default_rng([670, seed])
    tx, rx, cond = (str(rng.choice(c)) for c in (RADIOS, RADIOS, CONDS))
    off, cnr = rng.uniform(-LEVEL_DB, LEVEL_DB), rng.uniform(8, 32)
    r = replace(F.RADIOS[rx], if_bw_hz=rng.uniform(11_000, 18_000))
    level = PG.tx_level("mic")
    x = PR.waveform("mic", level)[int(PR.GAP_S * FS):]
    lead = int(HISS_S * FS)
    ch = Link(cond, tx, cnr, seed=seed, duration_s=6.0)
    ch.rx_radio, ch.hz = r, TARGET[tx] * 10 ** (off / 20)
    ch.keyup_s = HISS_S
    y = ch.apply(np.concatenate([np.zeros(lead + int(PR.GAP_S * FS)), x])) * 10 ** (rng.uniform(-20, 0) / 20)
    got = read(y[lead:], y[: lead - 400], level)
    x = connect_burst()[1]
    y = ch.apply(np.concatenate([np.zeros(lead + FS // 5), x, np.zeros(FS // 5)]), burst=1)
    got |= {"burst_" + k: v for k, v in read_burst(y[lead:], y[: lead - 400]).items()}
    return dict(got, tx=tx, rx=rx, cond=cond, off=off, cnr=cnr, true_hz=ch.hz, if_hz=r.if_bw_hz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    ref(), connect_burst()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, range(a.pairs), chunksize=4))
    mic = lambda r: r["tx"].startswith("mic")
    pct = lambda v: " / ".join(f"{q:+.1f}" for q in np.percentile(v, (1, 50, 99)))
    print(f"{a.pairs} pairs, CNR 8-32 dB, level off by up to {LEVEL_DB:.0f} dB")
    print("\nno answer, by CNR: " + ", ".join(f"{lo}-{lo + 6} dB {np.mean([not r['answers'] for r in rows if lo <= r['cnr'] < lo + 6]):.3f}" for lo in (8, 14, 20, 26)))
    told = [r for r in rows if r["answers"]]
    for c in CONDS:
        q = [r for r in told if r["cond"] == c]
        print(f"\n{c}, {len(q)} answers. Wrong transmit path: by the hiss {np.mean([(r['slope'] > MIC_SLOPE) != mic(r) for r in q]):.3f}, "
              f"by S/N x f^2 {np.mean([(r['slope_sn'] > MIC_SLOPE) != mic(r) for r in q]):.3f}")
        print("  transmit   | dB/octave, 1 / 50 / 99% | level error, dB: by the hiss | after one staircase step")
        for t in RADIOS:
            v = [r for r in q if r["tx"] == t]
            print(f"  {t:10} | {pct([r['slope'] for r in v]):22} | {pct([20 * np.log10(r['hz'] / r['true_hz']) for r in v]):22} | "
                  f"{pct([r['off'] + PG_LEVEL_DB[t] + r['step'] for r in v])}")
    can = lambda r: r["tx"] == "flat" and r["rx"] == "flat"
    for key, name in (("wide", "the two responses"), ("wide_sn", "the tones' S/N, as a ping")):
        print(f"\nWIDE by {name}: {sum(r[key] for r in told if can(r))} of the {sum(map(can, told))} pairs that carry it, "
              f"{sum(r[key] for r in told if not can(r))} of the {sum(not can(r) for r in told)} that do not")
    print(f"\nFrom the CONNECT burst alone ({connect_burst()[0]}), {sum(r['burst_answers'] for r in rows)} of {len(rows)} heard:")
    for c in CONDS:
        q = [r for r in rows if r["burst_answers"] and r["cond"] == c]
        print(f"  {c}: wrong transmit path {np.mean([(r['burst_slope'] > MIC_SLOPE) != mic(r) for r in q]):.3f}")
        for t in RADIOS:
            v = [r for r in q if r["tx"] == t]
            print(f"    {t:10} | {pct([r['burst_slope'] for r in v]):22} dB/octave | level error {pct([20 * np.log10(r['burst_hz'] / r['true_hz']) for r in v])} dB")
    err = [20 * np.log10(r["hz"] / r["true_hz"]) for r in told]
    print("\nlevel error against the IF filter's width: " + ", ".join(
        f"{lo / 1000:.0f}-{lo / 1000 + 1.75:.1f} kHz {np.mean([e for e, r in zip(err, told) if lo <= r['if_hz'] < lo + 1750]):+.2f}" for lo in (11000, 12750, 14500, 16250)))


# where the staircase's reference sits against each path's own top modes
PG_LEVEL_DB = {t: 0.0 if t.startswith("mic") else 20 * np.log10(PG.tx_level("mic")) for t in RADIOS}

if __name__ == "__main__":
    main()
