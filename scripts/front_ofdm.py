"""Universal front (#375): do OFDM bursts decode from the front's timing and
CFO, with no acquisition of their own?

The burst is sent whole (its preamble and header still on air) behind the
short front (scripts/front_floor.U_FRONT[16], scaled to the burst's average
power: PEP-unfair to the front by the burst's peak_db). Arms, on the same
trials (trial k: the same seed at every SNR and in every arm):
  own    receiver.receive_any (today's preamble and header), then decode
  genie  modem.receive(known=) at the true start and CFO, then decode
  front  modem.receive(known=) at the front's start and CFO (front_floor's
         detector over the whole buffer, its gate threshold, refined), then
         decode
  pre    front, then the burst's own preamble refines timing and CFO at the
         front's estimate (sync._refine: no search), then decode: the
         front's noncoherent CFO is 90% within 3 Hz at -7 dB, and n10 and n4
         lose 1-2 dB to that alone (2026-11-28)
  fam    option 2 of #375 (2026-11-28): the front is one of FAMILY's
         patterns, which names the sync band; the receiver scores all of
         them, takes the best over FAM_THR, refines on the band's preamble
         (as pre), reads the band's own header (modem._read_header, its
         CRC-6 and score floor) and decodes. Fails on a wrong pattern or a
         wrong header. Sent with FAMILY's pattern, not U_FRONT's, so the
         other arms see it too.
  famL   fam behind front_floor's second stage (front_lambda > LAMBDA_THR at
         the coarse placement)
A trial succeeds when the first codeword decodes (its CRC passes and the
payload is the one sent). genie - front is what the front's timing and CFO
cost the receiver; own - front leaves acquisition and header out of `own`
too, so it is not the gain of the change. Average-power SNR in 2500 Hz of
the whole transmission, CFO uniform +-50 Hz, 10 ppm.

    python -m scripts.front_ofdm --out runs/front_ofdm.csv

Found (2026-11-28, next at ee34886, 300 trials a point, seeds 375000..375299;
10% points, dB, awgn / mpg / mpp / mpd):
  n10-ack-4f  own -8.9 / -2.6 / -3.0 / -2.7, genie -9.2 / -2.5 / -4.5 / -3.7,
              front -6.9 / -1.6 / -2.4 / -2.0, pre -9.0 / -2.5 / -4.1 / -3.3
  n4-ack-2f   own -4.4 / 3.2 / 5.9 / 3.7, genie -4.5 / 3.1 / 6.1 / 3.7,
              front -3.1 / 4.0 / 6.0 / 4.9, pre -4.4 / 3.2 / 5.9 / 3.8
  ack-1f      own -4.1 / 1.7 / 1.0 / 1.5, genie -4.1 / 1.5 / 0.9 / 1.2,
              front -4.1 / 1.5 / 1.0 / 1.2, pre -4.1 / 1.7 / 0.9 / 1.5
  qpsk-r1/2 and w48-16qam-r1/2: all arms within 0.1 dB (front run only).
The front's timing is enough (n10 at -7 dB AWGN: front timing with the true
CFO decodes 99.3%, the front's CFO with the true timing 91%). Its CFO is
noise-limited, not grid-limited (an R / 128 grid: 90% within 3.0 Hz, against
3.5), and coherent estimates over the front's known phase fail on mpd (two
paths). With the preamble kept for fine CFO and timing (pre), n10 and n4 are
within 0.4 dB of genie and n10 beats today's acquisition by 0.6-1.1 dB on
mpp and mpd. Fewer preamble repeats (DATA2G_PREAMBLE_REPEATS, both ends; n10
fail rates at -9 awgn / -4 mpp / -3 mpd): 8 0.057 / 0.090 / 0.077, 4 0.060 /
0.103 / 0.107, 2 0.330 / 0.233 / 0.217.
Rerun with FAMILY's fronts and the fam arm (same seeds; the other arms moved
<= 0.6 dB with the pattern): fam ack-1f -4.1 / 1.7 / 0.9 / 1.5, n10-ack-4f
-8.7 / -2.6 / -3.2 / -2.9, n4-ack-2f -4.4 / 3.2 / 5.9 / 3.8, qpsk-r1/2 -0.2 /
6.1 / 4.3 / 4.6, w48-16qam-r1/2 7.8 awgn (no fading point under 12 dB in any
arm). Within 0.3 dB of own everywhere: the band's own header now binds n10
on mpp and mpd (pre, with no header read, -4.0 / -3.2).
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import csv
from multiprocessing import Pool

import numpy as np

import data2g
from data2g import codes, cpm, modem, receiver
from data2g.waveform import dsp, ofdm
from data2g.waveform import sync as _sync
from data2g.config import FS, LEADIN_SAMPLES, NCP, SUBMODES
from scripts import front_floor as F

MODES = ["ack-1f", "n10-ack-4f", "n4-ack-2f", "qpsk-r1/2", "w48-16qam-r1/2"]
CHANNELS = ["awgn", "mpg", "mpp", "mpd"]
SNRS = list(range(12, -15, -2))
ARMS = ("own", "genie", "front", "pre", "fam", "famL")
# the front family (scripts/front_search.py --family 8, 2026-11-28): 16 symbols on 8 tones 50 Hz apart, no pattern
# matching itself (other placements) or another (any) on over 4 of 16 symbols; FAMILY[i] names FAMILY_BAND[i],
# the rest are reserved
FAMILY = [(4, 5, 2, 7, 0, 3, 3, 4, 1, 1, 6, 0, 7, 5, 6, 2), (3, 2, 0, 1, 7, 0, 1, 4, 3, 5, 7, 5, 2, 6, 6, 4),
          (2, 0, 6, 4, 7, 2, 0, 6, 1, 3, 4, 5, 5, 7, 1, 3), (6, 4, 5, 0, 5, 7, 4, 1, 7, 1, 6, 2, 2, 3, 0, 3),
          (5, 2, 7, 4, 6, 6, 5, 4, 1, 0, 2, 0, 1, 3, 7, 3), (3, 1, 5, 6, 0, 7, 6, 2, 7, 2, 1, 5, 0, 4, 3, 4),
          (2, 6, 5, 3, 0, 3, 5, 6, 2, 1, 0, 7, 1, 4, 7, 4), (4, 6, 0, 1, 2, 6, 1, 5, 7, 3, 4, 7, 0, 5, 2, 3)]
FAMILY_BAND = ("w", "n10", "w48")
# per pattern, 2e-3 header reads/s on noise (front_floor.hop_scores, 20000 s each: 0.1767-0.1792); n10's header
# passes noise 15 of 3000 reads (w 3, w48 0), so about 1e-5 false accepts/s
FAM_THR = 0.178
GATE_THR = 0.177  # front_floor's u16 CRC-8 gate threshold (2026-11-28, 20000 s of noise)


def trial(args):
    mode, chan, snr, seed = args
    spec = SUBMODES[mode]
    rng = np.random.default_rng(seed)
    payload = rng.bytes(codes.payload_bytes(spec))
    burst = modem.modulate([payload], spec)
    g = F.front_grid(*F.U_GRID)
    pat = np.asarray(FAMILY[FAMILY_BAND.index(spec.sync_band)])
    front = cpm.tones(g, pat)
    front *= np.sqrt(np.mean(burst ** 2) / np.mean(front ** 2))
    lead = int(rng.uniform(0.3, 1.0) * FS)
    y, cfo = F._channel(np.concatenate([front, burst]), lead, chan, snr, seed, rng)
    start = lead + len(front) + LEADIN_SAMPLES  # the burst's preamble

    def ok(r):
        b = modem.decode_received(r)
        return bool(b.crc_ok[0] and b.payloads[0] == payload)

    out = {}
    try:
        r = receiver.receive_any(y, lead=FS + len(front) + LEADIN_SAMPLES, cpm_grids=())
        out["own"] = r is not None and r["spec"] == spec and abs(r["preamble_start"] - start) <= 2 * NCP and ok(r)
    except modem.SyncError:
        out["own"] = False
    gate = False
    for arm in ("genie", "front", "pre", "fam"):
        s, f = start, cfo
        if arm == "front":
            score, s0, f0 = F.front_detect(g, pat, y)
            if score < GATE_THR:
                out[arm] = False
                continue
            s0, f0 = F.refine(g, pat, y, s0, f0)
            s, f = s0 + len(pat) * g.T + LEADIN_SAMPLES, f0
            out["#dt"], out["#df"] = s - start, f - cfo
            front_est = (s, f)
        if arm == "fam":
            best = max((F.front_detect(g, np.asarray(p), y) + (i,) for i, p in enumerate(FAMILY)), key=lambda b: b[0])
            score, s0, f0, i = best
            gate = F.front_lambda(g, FAMILY[i], y, s0, f0) > F.LAMBDA_THR
            if score < FAM_THR or i >= len(FAMILY_BAND) or FAMILY_BAND[i] != spec.sync_band:
                out[arm] = False
                continue
            s0, f0 = F.refine(g, np.asarray(FAMILY[i]), y, s0, f0)
            z = dsp.to_baseband(y)
            s, f = _sync._refine(z, ofdm.band(spec.sync_band), s0 + len(pat) * g.T + LEADIN_SAMPLES, f0)
            if modem._read_header(dsp.freq_correct(z, f), s, spec.sync_band)["hdr"] != (spec, 1):
                out[arm] = False
                continue
        if arm == "pre":
            if not out["front"] and "#dt" not in out:
                out[arm] = False
                continue
            s, f = _sync._refine(dsp.to_baseband(y), ofdm.band(spec.sync_band), *front_est)
        try:
            out[arm] = ok(modem.receive(y, known=dict(start=int(s), cfo=float(f), spec=spec, n_cw=1)))
        except modem.SyncError:
            out[arm] = False
    out["famL"] = out["fam"] and gate
    return mode, chan, snr, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed0", type=int, default=375000)
    ap.add_argument("--modes", nargs="+", default=MODES)
    ap.add_argument("--channels", nargs="+", default=CHANNELS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("data2g:", data2g.__file__, flush=True)
    rates = {}
    with Pool(a.jobs) as pool, open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mode", "channel", "snr_db", "arm", "trials", "fails"])
        for mode in a.modes:
            for chan in a.channels:
                for snr in SNRS:
                    res = [r[3] for r in pool.map(trial, [(mode, chan, snr, a.seed0 + k) for k in range(a.trials)],
                                                  chunksize=4)]
                    best = 1.0
                    for arm in ARMS:
                        fails = sum(not r[arm] for r in res)
                        w.writerow([mode, chan, snr, arm, len(res), fails])
                        rates.setdefault((mode, arm, chan), {})[snr] = fails / len(res)
                        best = min(best, fails / len(res))
                    fh.flush()
                    if best >= F.STOP:
                        break
                print(f"done {mode} {chan}", flush=True)
    print(f"\n10% first-codeword failure points, dB (average power in 2500 Hz), seeds {a.seed0}..{a.seed0 + a.trials - 1}")
    print(f"{'mode':16s}{'arm':7s}" + "".join(f"{c:>8s}" for c in a.channels))
    for mode in a.modes:
        for arm in ARMS:
            cells = [F.crossing(rates[mode, arm, c], 0.10) for c in a.channels]
            print(f"{mode:16s}{arm:7s}" + "".join("    none" if v is None else f"{v:8.1f}" for v in cells))


if __name__ == "__main__":
    main()
