"""Single-carrier modes (data2g.singlecarrier) against the OFDM and FSK modes, PEP-fair and end to end (issue #555; results:
docs/single-carrier-study.md).

Every arm sends bursts as long as fit in SECONDS (FSK_SECONDS for FSK), scaled for the sound card as a station would (arq.phy.full_scale:
the envelope's top at full scale), through the same fade, CFO and clock error per seed, into white noise set
against full scale. So "SNR" is PEP over the noise in 2500 Hz, the displayed scale. Reception is whole:
receiver.receive_any finds the front, reads the header, and the burst decodes. Net rate counts every byte in a
codeword that decoded over the burst's air, front to lead-out.

    DATA2G_SINGLE_CARRIER=1 tools/with_native.py --dd-budget inf scripts/single_carrier_study.py sweep OUT.json \
        --modes sc24-64-r5/6,w48-64l-r3/4 --channels mpp,mpd --snr 32,30,28 --seeds 700022:40 --jobs 12
    python scripts/single_carrier_study.py table SC.json OFDM.json     # best net rate per SNR; PEP dB at 10% and 1% loss

--estimator needs a checkout with the neural channel estimator (data2g.neural); the script runs there too, w48 only.
The 500 Hz modes (sc5-*, docs/single-carrier-500hz-study.md): DATA2G_SC500=1. --bare: no fronts, as in a session (n10 by its band
search, sc5 by find_words near a CFO 2 Hz (SD) off). --count: so many codewords a burst whatever --seconds. --band nd=48,hdr=48: a trial
layout.

--impair adds one fault of a real station or band (one per file). Seeds: S:N is N of them from S. Run SNRs high to low: a mode is dropped on a channel once almost nothing decodes."""

from data2g import threads

threads.limit(1)

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy import signal

from data2g import codes, config, cpm, front, hfchannel, modem
from data2g.config import FS
from data2g.receiver import receive_any
from data2g.waveform import dsp

try:
    from data2g import singlecarrier
except ImportError:
    singlecarrier = None
try:
    from data2g import neural
except ImportError:
    neural = None

SECONDS = 4.0
COUNT = 0  # --count
BARE = False  # --bare
FSK_SECONDS = 10.0  # the FSK modes', whose codewords last seconds (the ARQ allows them policy.CPM_MAX_S, 24 s)
HOPELESS = 0.05  # of codewords: a mode under it on a channel is not tried at lower SNRs
HOP = 2000  # receiver.Receiver's
LEAD_S = (0.3, 1.0)  # silence ahead of the burst, uniform
CFO_HZ, PPM = 50.0, 10.0
SNR_BW_HZ = 2500
RAPP_P = 2.2  # a solid-state amplifier's knee (issue #554)
SSB_HZ, SSB_TAPS = (300, 2700), 201
TONE_DB, TONE_HZ = -20.0, (600.0, 2400.0)  # `tone`: a steady carrier under full scale's PEP, somewhere in the band
CW_WPM = 20
SSB500_HZ, SSB500_TAPS = (1250, 1750), 801  # `filter500`: a 500 Hz receive filter, 6 dB down there
TONE500_HZ = (1300.0, 1700.0)  # `tone500`, `cw500`: tone and cw in the 500 Hz band
PRIOR_HZ = 2.0  # --bare: how far off the peer's last CFO is, SD
CLOCK_PPM = 50.0  # `clock`: two sound cards' worst ordinary difference
CHANNELS = {"awgn": None}


def spec_of(mode: str):
    return singlecarrier.MODES[mode] if singlecarrier and mode in singlecarrier.MODES else {**config.SUBMODES, **cpm.SPECS}[mode]


def is_sc(mode: str) -> bool:
    return bool(singlecarrier) and mode in singlecarrier.MODES


def is_fsk(mode: str) -> bool:
    return mode.startswith("fsk")


def fsk_burst(mode: str, n: int, rng):
    import outcome_data

    return outcome_data.burst(mode, n, rng)


def seconds(mode: str, n: int) -> float:
    if is_fsk(mode):
        return cpm.burst_seconds(cpm.SPECS[mode], n)
    return (singlecarrier if is_sc(mode) else modem).burst_seconds(spec_of(mode), n)


def codewords(mode: str) -> int:
    if COUNT:
        return COUNT + is_fsk(mode)
    top = singlecarrier.MAX_CODEWORDS if is_sc(mode) else config.MAX_CODEWORDS
    if is_fsk(mode):  # its control codeword counts as one
        return max(n for n in range(2, cpm.MAX_DATA + 2) if n == 2 or seconds(mode, n) <= FSK_SECONDS)
    return max(n for n in range(1, top + 1) if n == 1 or seconds(mode, n) <= SECONDS)


def on_air(x: np.ndarray, mode: str) -> np.ndarray:
    y = x / (singlecarrier if is_sc(mode) else modem).full_level(spec_of(mode))
    return np.clip(y * dsp.limiter_gain(dsp.envelope(y)), -1, 1)


def impair_tx(x: np.ndarray, how: str) -> np.ndarray:
    """What a station does to a full-scale burst: `pa` compresses it (a Rapp amplifier, its saturation at full scale:
    1.4 dB down there); `filter` is a 2.4 kHz SSB filter, 6 dB down at 300 and 2700 Hz."""
    if how == "pa":
        env = dsp.envelope(x)
        return x / (1 + env ** (2 * RAPP_P)) ** (1 / (2 * RAPP_P))
    if how == "filter":
        return signal.oaconvolve(x, signal.firwin(SSB_TAPS, SSB_HZ, fs=FS, pass_zero=False), mode="same")
    return x


def trial(job) -> tuple[int, float]:
    """-> (codewords decoded, seconds of decoding)."""
    mode, channel, snr, seed, estimator, how = job
    spec, n = spec_of(mode), codewords(mode)
    sent = np.random.default_rng(seed)
    if is_fsk(mode):
        from data2g.arq import phy

        b = fsk_burst(mode, n, sent)
        audio = phy.full_scale(phy.tx_audio(b), b)
    else:
        payloads = [sent.bytes(codes.payload_bytes(spec)) for _ in range(n)]
        audio = on_air(modem.modulate(payloads, mode), mode)
    path = np.random.default_rng((seed, 1))  # the same path for every mode
    lead, cfo = int(path.uniform(*LEAD_S) * FS), float(path.uniform(-CFO_HZ, CFO_HZ))
    if BARE:
        audio = np.r_[np.zeros(front.ofdm_samples()), audio[front.ofdm_samples():]]  # (its place kept: the same fade)
    x = np.concatenate([np.zeros(lead), impair_tx(audio, how), np.zeros(FS // 2)])
    y = hfchannel.apply_channel(x, snr_db=None, freq_offset_hz=cfo, ppm=CLOCK_PPM if how == "clock" else PPM, seed=seed, fading_window_s=32,
                                fading_preset=CHANNELS.get(channel, hfchannel.ITU_PRESETS.get(channel, channel)))
    noise = 0.5 * 10 ** (-snr / 10) * (FS / 2) / SNR_BW_HZ  # a full-scale sine's power is 0.5
    y = y + np.random.default_rng((seed, 2)).normal(scale=np.sqrt(noise), size=len(y))
    if how == "filter500":
        y = signal.oaconvolve(y, signal.firwin(SSB500_TAPS, SSB500_HZ, fs=FS, pass_zero=False), mode="same")
    if how.startswith(("tone", "cw")):
        key = 1.0
        if how.startswith("cw"):  # dits and dahs at random, CW_WPM, 5 ms edges
            dit = int(1.2 / CW_WPM * FS)
            key = np.concatenate([np.r_[np.ones(dit * k), np.zeros(dit)] for k in path.choice([1, 3], len(y) // dit)])[:len(y)]
            key = signal.oaconvolve(key, np.hanning(FS // 100) / np.hanning(FS // 100).sum(), "same")
        y = y + key * 10 ** (TONE_DB / 20) * np.sin(2 * np.pi * path.uniform(*(TONE500_HZ if how.endswith("500") else TONE_HZ)) * np.arange(len(y)) / FS)
    try:
        last = int((LEAD_S[1] + 0.1) * FS)
        if BARE and is_sc(mode):
            r = find_bare(y, last + front.ofdm_samples(), cfo + np.random.default_rng((seed, 3)).normal(0, PRIOR_HZ), spec.air)
        else:
            r = receive_any(y, lead=last + BARE * front.ofdm_samples(), **(dict(band_search=True) if BARE else {}))
    except modem.SyncError:
        r = None
    if r is None or (r["spec"].name, r["n_cw"]) != (mode, n):
        return 0, 0.0
    t = time.process_time()
    if is_sc(mode):
        got = singlecarrier.decode(r)
        good = sum(g == (p, True) for g, p in zip(got, payloads))
    elif is_fsk(mode):  # in data codewords: the control's bytes count too
        rx = phy.ModemRx(r, {})
        good = sum(len(s.payload) for i, s in enumerate(b.slots) if rx.decode(i, s.mask_id, 0, None) == s.payload)
        good /= codes.payload_bytes(spec)
    else:
        from data2g.arq import phy

        if estimator:
            r = neural.refine(r, y, estimator)
        rx = (phy.burst_rx if hasattr(phy, "burst_rx") else phy.ModemRx)(r, {})
        good = sum(rx.decode(i, (0, 0, 0), 0, None) == p for i, p in enumerate(payloads))
    return good, time.process_time() - t


def find_bare(y: np.ndarray, last: int, cfo: float, band) -> dict | None:
    """A single-carrier burst without its front, a search hop's starts at a time as receiver.Receiver looks."""
    for lo in range(0, last, HOP):
        w = singlecarrier.find_words(y[:lo + HOP + singlecarrier.words_end(band)], lo, lo + HOP, cfo, band, np.inf)
        if w is not None:
            return dict(w, audio=y, preamble_start=w["start"])
    return None


def setup(a) -> None:
    """The arguments every worker needs."""
    global SECONDS, COUNT, BARE
    SECONDS, COUNT, BARE = a.seconds, a.count, a.bare
    if a.band:
        import dataclasses

        change = {k: type(getattr(singlecarrier.BANDS["s5"], k))(json.loads(v)) for k, v in (kv.split("=") for kv in a.band.split(";"))}
        b = singlecarrier.BANDS["s5"] = dataclasses.replace(singlecarrier.BANDS["s5"], **change)
        singlecarrier.BY_FRONT[b.front] = b


def sweep(a) -> None:
    setup(a)
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    s0, n = map(int, a.seeds.split(":"))
    live = {(m, c) for m in a.modes.split(",") for c in a.channels.split(",")}
    with Pool(a.jobs, setup, (a,)) as pool:
        for snr in map(float, a.snr.split(",")):
            cells = [(m, c) for m, c in sorted(live) if f"{m}|{c}|{snr:g}|{s0}" not in out]
            jobs = [(m, c, snr, s0 + i, a.estimator, a.impair) for m, c in cells for i in range(n)]
            it = pool.imap(trial, jobs)
            for m, c in cells:
                got = [next(it) for _ in range(n)]
                cw = codewords(m)
                n_cw = cw
                if is_fsk(m):
                    slots = fsk_burst(m, cw, np.random.default_rng(0)).slots
                    n_cw = sum(len(s.payload) for s in slots) / codes.payload_bytes(spec_of(m))
                out[f"{m}|{c}|{snr:g}|{s0}"] = dict(
                    got=[g for g, _ in got], n=n_cw, bits=8 * codes.payload_bytes(spec_of(m)), sec=seconds(m, cw),
                    cpu=float(np.mean([t for _, t in got])))
                if sum(g for g, _ in got) < HOPELESS * n_cw * n:
                    live.discard((m, c))
            json.dump(out, open(a.out, "w"))
            print(f"{snr:g} dB: {len(cells)} cells, {time.strftime('%H:%M:%S')}", flush=True)


def levels(_) -> None:
    """Spec.regrowth: the 10th percentile over 30 bursts of 6 codewords."""
    rng = np.random.default_rng(7)
    for m, spec in singlecarrier.MODES.items():
        bits = [singlecarrier.spread(rng.integers(0, 2, (6, spec.sent_bits)), spec) for _ in range(30)]
        top = [np.max(dsp.envelope(singlecarrier.body(b, spec))) for b in bits]
        print(f"{m:12s} {20 * np.log10(np.quantile(top, 0.1) / dsp.clip_level(spec.headroom)):.2f} dB")


def crossing(snrs, loss, target: float) -> float:
    """The lowest SNR from which the loss stays at or under target, interpolated in log loss; nan: never."""
    out = float("nan")
    for i in range(len(snrs) - 1, -1, -1):
        if loss[i] > target:
            if i + 1 < len(snrs):
                lo, hi = np.log(max(loss[i], 1e-3)), np.log(max(loss[i + 1], 1e-3))
                out = snrs[i] + (snrs[i + 1] - snrs[i]) * (lo - np.log(target)) / max(lo - hi, 1e-9)
            return out
        out = snrs[i]
    return out


def table(a) -> None:
    files = [json.load(open(f)) for f in a.files]
    cells = [{}, {}]
    for f in files:
        for key, v in f.items():
            m, c, snr, _ = key.split("|")
            d = cells[not m.startswith("sc")].setdefault(c, {}).setdefault(m, {}).setdefault(float(snr), [0, 0, v])
            d[0] += sum(v["got"])
            d[1] += v["n"] * len(v["got"])
    rate = lambda d: d[0] / d[1] * d[2]["n"] * d[2]["bits"] / d[2]["sec"]
    for c in {**cells[0], **cells[1]}:
        print(f"\n{c}\n  PEP dB | best single carrier           | best other")
        for snr in sorted({s for arm in cells for m in arm.get(c, {}).values() for s in m}):
            row = []
            for arm in cells:
                best = max(((rate(d[snr]), m) for m, d in arm.get(c, {}).items() if snr in d), default=(0, "-"))
                row.append(f"{best[0]:5.0f} bps {best[1]:16s}")
            print(f"  {snr:6g} | " + " | ".join(row))
        for arm in cells:
            for m, d in sorted(arm.get(c, {}).items(), key=lambda kv: kv[1][max(kv[1])][2]["bits"] * kv[1][max(kv[1])][2]["n"]):
                s = sorted(d)
                loss = [1 - d[x][0] / d[x][1] for x in s]
                print(f"  {m:16s} {max(rate(d[x]) for x in s):5.0f} bps  10% {crossing(s, loss, .1):5.1f}  1% {crossing(s, loss, .01):5.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("out")
    s.add_argument("--modes", required=True)
    s.add_argument("--channels", default="awgn,mpg,mpp,mpd")
    s.add_argument("--snr", default="34,32,30,28,26,24,22,20,18")
    s.add_argument("--seeds", default="700022:40")
    s.add_argument("--estimator", default="", help="w48's neural channel estimator: lite or full")
    s.add_argument("--impair", default="", choices=["", "pa", "filter", "tone", "cw", "clock", "filter500", "tone500", "cw500"], help="impair_tx, TONE_DB, CLOCK_PPM")
    s.add_argument("--seconds", type=float, default=SECONDS, help="longest burst (not FSK's)")
    s.add_argument("--count", type=int, default=0, help="codewords a burst")
    s.add_argument("--bare", action="store_true", help="bursts without their front")
    s.add_argument("--band", default="", help="k=v;k=v: singlecarrier.Band fields of the 500 Hz band (JSON values)")
    s.add_argument("--jobs", type=int, default=8)
    t = sub.add_parser("table")
    t.add_argument("files", nargs="+")
    sub.add_parser("levels")
    a = p.parse_args()
    dict(sweep=sweep, table=table, levels=levels)[a.cmd](a)
