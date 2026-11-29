"""Universal front screen (#375): can one short FSK front in the 500 Hz core
find every burst as well as today's per-band and per-grid acquisition?

Offline screen, not the streamed gate: it sizes the front (tones, symbol
rate, length) before anything is built into receiver.Receiver.

Arms, on the same trials (trial k: the same seed, lead-in, CFO and fading
at every SNR and in every arm):
  ofdm:<band>   today's acquisition + header, receiver.receive_any on a
                one-codeword burst (scripts/sync_floor.py's BURST)
  cpm:<grid>    today's front + header lock (find, late lock, mid lock, as
                receive_any) on a control-only burst
  <front>/rank  a candidate front, then 0.5 s of random tones on its grid:
                its true placement is the best score in the buffer (timing
                within T / 2, CFO within R / 2). No threshold: what a header
                gate behind it could at best accept.
  <front>/thr   rank, and the score over the front's highest on NOISE_S
                seconds of noise: the front alone as the detector.
A front's detector is cpm.detect's coarse stage (mean energy share on the
pattern, T / 4 hops, quarter-bin CFO steps, whole-bin shifts to +-150 Hz).

SNR: average power in 2500 Hz of each arm's own signal, CFO uniform +-50 Hz,
10 ppm. Not PEP-fair as it stands: a front is constant envelope, so at equal
PEP it sits an OFDM band's peak_db (printed) above that band's body.
Fail rates: 10% points are the result; 1% points on TRIALS trials are coarse.

    python -m scripts.front_floor --out runs/front_floor.csv

Found (2026-11-28, next at ee34886, 400 trials a point, seeds 375000..375399;
10% points, dB, awgn / mpg / mpp / mpd):
- today: ofdm:w -8.2 / -3.5 / -4.0 / -2.7, ofdm:n10 -10.5 / -4.0 / -5.5 / -4.2,
  ofdm:w48 -6.9 / -2.3 / -3.7 / -3.0; cpm:c16r25 -16.1 / -8.6 / -12.2 / -12.6,
  cpm:c8r50 -14.3 / -6.6 / -11.2 / -11.3.
- 8 tones at 50 Hz, /thr: x8 (0.16 s) -9.9 / -2.0 / -3.8 / -2.6; x16 (0.32 s)
  -12.3 / -5.2 / -8.1 / -8.6; x24 -13.0 / -6.7 / -10.1 / -10.3; x32 (0.64 s)
  -14.2 / -7.8 / -11.1 / -11.9; x48 (0.96 s) -14.9 / -7.4 / -12.6 / -13.2.
  /rank is 0.4-1.7 dB lower.
- 16 tones at 25 Hz, /thr: x8 (0.32 s) -12.6 / -6.4 / -8.1 / -7.7; x16
  (0.64 s, c16r25's own front) -15.0 / -8.5 / -12.2 / -13.1, within 1.1 dB
  of cpm:c16r25's whole lock: the bare detector here is a fair stand-in.
- 4 tones at 100 Hz lost at equal length (x16 0.16 s -8.4 / -2.1 / -2.4 /
  -1.6, x32 -10.7 / -4.2 / -6.4 / -5.6): dropped from FRONTS.
- So a 0.32 s front beats every OFDM band's acquisition by 1.2-5.9 dB before
  the 3.0-4.3 dB PEP credit; 0.16 s (today's preamble length) ties w and
  w48 and trails n10 by 0.6-2 dB before that credit. Matching the CPM floor
  takes 0.64 s, what c16r25 spends now. The front arms have no header stage;
  the ofdm and cpm arms do.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import csv
from multiprocessing import Pool

import numpy as np

import data2g
from data2g import codes, config, cpm, hfchannel, modem, receiver
from data2g.config import FS, LEADIN_SAMPLES, NCP, SUBMODES

REACH_HZ = 150.0
NOISE_S = 600  # a front's /thr threshold: its highest score on this much noise
BODY_S = 0.5  # random tones after a front (a header and data stand-in)
CHANNELS = ["awgn", "mpg", "mpp", "mpd"]
SNRS = list(range(10, -25, -2))  # high to low; an arm stops once every outcome fails STOP of its trials
STOP = 0.9
OFDM_BURST = {"w": "ack-1f", "n10": "n10-ack-4f", "w48": "w48-qpsk-r1/2"}
CPM_GRIDS = ["c16r25", "c8r50"]
# candidate fronts: (tones, tone spacing Hz = symbol rate, symbols); every one within 400 Hz of tones
FRONTS = [(8, 50.0, 8), (8, 50.0, 16), (8, 50.0, 24), (8, 50.0, 32), (8, 50.0, 48), (16, 25.0, 8), (16, 25.0, 16)]
DRAWS = 1000  # ponytail: best of random draws; anneal (c8r50_front_search) once a length is chosen


def front_name(m, rate, n):
    return f"f{m}r{rate:g}x{n}"


def front_grid(m, rate):
    return cpm.Grid(f"f{m}r{rate:g}", m, rate)


def pattern(m, rate, n) -> tuple:
    """n tones used evenly; the fewest coincidences with itself at any other
    time shift and whole-bin shift the detector searches, over DRAWS draws.
    c16r25's own Costas front for (16, 25, 16): a check against cpm:c16r25."""
    if (m, rate, n) == (16, 25.0, 16):
        return tuple(int(t) for t in cpm.preamble_pattern(cpm.GRIDS["c16r25"]))
    rng = np.random.default_rng(375)
    extra = int(np.ceil(REACH_HZ / rate))
    base = np.resize(np.arange(m), n) if n >= m else None  # fewer symbols than tones: n distinct tones, drawn across all m
    best = None
    for _ in range(DRAWS):
        p = rng.permutation(base) if base is not None else rng.permutation(m)[:n]
        worst = max(int((p[tau:] == p[:n - tau] + dk).sum())
                    for tau in range(1, n) for dk in range(-extra, extra + 1))
        if best is None or worst < best[0]:
            best = (worst, tuple(int(t) for t in p))
    return best[1]


def front_detect(g, pat, x):
    """-> (score, start sample, cfo Hz): cpm.detect's coarse stage for a bare pattern."""
    T, n = g.T, len(pat)
    extra = int(np.ceil(REACH_HZ / g.rate))
    pat = np.asarray(pat)
    cols = pat[:, None] + extra + np.arange(-extra, extra + 1)
    best = (-1.0, 0, 0.0)
    for ph in range(4):
        off = ph * T // 4
        E4 = cpm.coarse_rows(g, x[off:], extra)
        J = len(E4) - n + 1
        if J < 1:
            continue
        for q in range(4):
            Er = E4[:, q][np.arange(n)[:, None] + np.arange(J)]
            S = Er[np.arange(n)[:, None], :, cols].sum(axis=0)
            k = int(np.argmax(S))
            if S.flat[k] / n > best[0]:
                dk, j = divmod(k, J)
                best = (float(S.flat[k]) / n, off + j * T, (dk - extra + q / 4) * g.rate)
    return best


def noise_max(args):
    (m, rate, n), pat, seed = args
    x = np.random.default_rng(10_000_000 + seed).normal(size=10 * FS)
    return front_detect(front_grid(m, rate), pat, x)[0]


def _channel(x, lead, chan, snr, seed, rng):
    cfo = float(rng.uniform(-50, 50))
    x = np.concatenate([np.zeros(lead), x, np.zeros(FS // 2)])
    y = hfchannel.apply_channel(x, snr_db=snr, freq_offset_hz=cfo, ppm=10,
                                fading_preset=None if chan == "awgn" else chan, seed=seed)
    return y, cfo


def trial(args):
    """-> {arm: ok}"""
    kind, key, extra_args, chan, snr, seed = args
    rng = np.random.default_rng(seed)
    lead = int(rng.uniform(0.3, 1.0) * FS)
    if kind == "ofdm":
        spec = SUBMODES[OFDM_BURST[key]]
        x = modem.modulate([rng.bytes(codes.payload_bytes(spec))], spec)
        y, _ = _channel(x, lead, chan, snr, seed, rng)
        r = receiver.receive_any(y, lead=FS + LEADIN_SAMPLES, cpm_grids=())
        ok = (r is not None and r["spec"] == spec and r["n_cw"] == 1
              and abs(r["preamble_start"] - (lead + LEADIN_SAMPLES)) <= 2 * NCP)
        return {f"ofdm:{key}": ok}
    if kind == "cpm":
        g = cpm.GRIDS[key]
        x = cpm.modulate(cpm.grid_specs(key)[0], [rng.integers(0, 2, cpm.CTL_N)], False)  # control only
        y, _ = _channel(x, lead, chan, snr, seed, rng)
        head = FS + receiver.search_span((), (key,))
        lock = cpm.find(g, y[:head], wait=True)
        if lock is not None and lock.get("wait"):
            lock = cpm.late_lock(g, y, lock) if lock["header_end"] <= len(y) else None
        if lock is None:
            lock = cpm.find_mid(g, y[:FS + cpm.hdr_span(key, 2) + g.T])
        ok = lock is not None and lock["n_data"] == 0 and not lock["dup"] and abs(lock["start"] - lead) <= g.T // 2
        return {f"cpm:{key}": ok}
    (m, rate, n), (pat, thr) = key, extra_args
    g = front_grid(m, rate)
    sym = np.concatenate([pat, rng.integers(0, m, int(BODY_S * rate))])
    y, cfo = _channel(cpm.tones(g, sym), lead, chan, snr, seed, rng)
    score, s0, f = front_detect(g, pat, y)
    rank = abs(s0 - lead) <= g.T // 2 and abs(f - cfo) <= rate / 2
    name = front_name(m, rate, n)
    return {f"{name}/rank": rank, f"{name}/thr": rank and score > thr}


def crossing(points: dict, target: float):
    """Lowest SNR from which the fail rate stays <= target, interpolated; None if never."""
    snrs = sorted(points)
    lo = None
    for s in reversed(snrs):
        if points[s] > target:
            lo = s
            break
    if lo is None:
        return float(snrs[0])  # passed at every SNR tried: at or below the lowest
    hi = [s for s in snrs if s > lo]
    if not hi:
        return None
    hi = hi[0]
    return lo + (hi - lo) * (points[lo] - target) / (points[lo] - points[hi])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=375000)
    ap.add_argument("--channels", nargs="+", default=CHANNELS)
    ap.add_argument("--kinds", nargs="+", default=["front", "ofdm", "cpm"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("data2g:", data2g.__file__, flush=True)

    sets = []
    with Pool(a.jobs) as pool:
        if "front" in a.kinds:
            for fr in FRONTS:
                pat = pattern(*fr)
                thr = max(pool.map(noise_max, [(fr, pat, s) for s in range(NOISE_S // 10)]))
                g = front_grid(fr[0], fr[1])
                print(f"{front_name(*fr)}: {len(pat) * g.T / FS:.2f} s, {fr[0] * fr[1]:.0f} Hz of tones, "
                      f"noise max {thr:.3f} ({NOISE_S} s), pattern {pat}", flush=True)
                sets.append(("front", fr, (pat, thr)))
        sets += [("ofdm", b, None) for b in OFDM_BURST if "ofdm" in a.kinds]
        sets += [("cpm", g, None) for g in CPM_GRIDS if "cpm" in a.kinds]
        for b in OFDM_BURST:
            band = config.BANDS[SUBMODES[OFDM_BURST[b]].band]
            print(f"ofdm:{b}: preamble {band.preamble_samples / FS:.3f} s, "
                  f"peak_db {config.clip_peak_db(b, band.clip_headroom_db):.1f}", flush=True)
        rates = {}  # (arm, chan) -> {snr: fail rate}
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["arm", "channel", "snr_db", "trials", "fails"])
            for kind, key, ex in sets:
                for chan in a.channels:
                    for snr in SNRS:
                        res = pool.map(trial, [(kind, key, ex, chan, snr, a.seed0 + k) for k in range(a.trials)],
                                       chunksize=8)
                        worst = 1.0
                        for arm in res[0]:
                            fails = sum(not r[arm] for r in res)
                            w.writerow([arm, chan, snr, len(res), fails])
                            rates.setdefault((arm, chan), {})[snr] = fails / len(res)
                            worst = min(worst, fails / len(res))
                        f.flush()
                        if worst >= STOP:
                            break
                    print(f"done {kind} {key} {chan}", flush=True)
    print(f"\nfail-rate crossings, dB (average power in 2500 Hz), seeds {a.seed0}..{a.seed0 + a.trials - 1}")
    print(f"{'arm':20s}" + "".join(f"{c + ' 10%':>10s}{c + ' 1%':>9s}" for c in a.channels))
    for arm in dict.fromkeys(k[0] for k in rates):
        row = f"{arm:20s}"
        for c in a.channels:
            p10, p1 = crossing(rates[arm, c], 0.10), crossing(rates[arm, c], 0.01)
            row += f"{'  none' if p10 is None else f'{p10:10.1f}':>10s}{'  none' if p1 is None else f'{p1:9.1f}':>9s}"
        print(row)


if __name__ == "__main__":
    main()
