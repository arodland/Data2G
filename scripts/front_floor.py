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
  u16+h<N>/k<K>, u32+h<N>/k<K>   the universal front (scripts/front_search.py's
                short or long pattern), then a header of N symbols on the same
                tones carrying K bits, then random tones: the front over its
                noise threshold and placed (as /thr), timing and CFO refined
                (cpm.detect's fine stage), and the header read right. The
                header is a random codebook read by maximum likelihood over
                all 2^K words on square-law tone energies, its failure
                probability computed per trial (header_fail), not sampled:
                the best a K-bit header of that length does, no code chosen
                yet. A trial's failure is that probability (fractional).
                #dt, #df: the refined timing and CFO errors of found fronts.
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
- front + header (u16 / u32: scripts/front_search.py's patterns), same day
  and seeds:
    u16+h8/k12 (0.48 s) -10.5 / -3.8 / -4.5 / -3.8, k16 -9.3 / -2.1 / -2.1 / -1.5
    u16+h12 (0.56 s) k12 -11.8 / -4.9 / -5.9 / -6.3, k16 -10.8 / -4.3 / -5.0 /
      -5.2, k20 -10.3 / -3.2 / -3.9 / -4.0, k24 -9.6 / -2.1 / -2.4 / -2.4
    u16+h16 (0.64 s) k20 -11.0 / -4.1 / -5.7 / -5.7, k24 -10.5 / -3.5 / -5.0 / -4.7
    u32+h24 (1.12 s) k12 -13.7 / -6.3 / -9.7 / -10.4, k20 -12.6 / -5.4 / -8.4 / -9.2
    u32+h48 (1.60 s) k12..k24 -14.0 / -6.4 / -10.1 / -11.3: the front's own
      threshold binds (u32 /thr -14.2 on AWGN).
  So u16 + 12 symbols carries 20 bits at n10's floor (within -0.2..+1.6 dB,
  before the PEP credit) and ahead of w and w48 on AWGN and MPD. For floor
  bursts u32 behind a hard noise threshold is 2 dB short of cpm:c16r25
  whatever the header; /rank (x32 -15.1 / -9.5 / -12.2 / -13.0, x48 -16.5 /
  -9.5 / -14.3 / -14.9) says a front taken at a lower score and gated by its
  header, as cpm.find does, can close that. Not shown end to end yet.
  1% points on mpg: u16+h12/k20 6.0 against n10 2.0, w 1.4 (4 fails of 400:
  coarse; a 0.56 s, 400 Hz head fades as a whole).
- refined timing and CFO of found fronts, 95th percentile: u16 at -6 dB
  9 samples / 3.8 Hz (awgn), 13 / 4.6 (mpg), 19 / 4.1 (mpp), 35 / 5.3 (mpd,
  whose paths are 32 samples apart); at +10 dB 5 / 1.6, 7 / 1.8, 13 / 2.0,
  27 / 2.3. Inside the equalizer's 2 NCP re-timing reach; whether the pilots
  absorb 2-5 Hz with no OFDM preamble is untested.
- airtime today: ack-1f 0.640 s (preamble 0.168, header 0.120), n10-ack-4f
  1.096 (0.168, 0.288), w48-qpsk-r1/2 one codeword 1.072 (0.168, 0.120);
  c16r25 control-only 4.96 s (sync 0.88, headers 0.48), c8r50 3.60 (0.72, 0.48).
- gated (the gate arm, same seeds): front threshold set so that its header
  reads on noise times 2^-C stay under FALSE_PER_S (1e-5/s, about one false
  accept a day): CRC-8 thresholds u16 0.177, u32 0.141, c16 0.092, all at
  0.0026 reads/s. C = 8 beat 12 and 16 in every cell: a lower threshold
  buys less than 4 more bits cost. With CRC-8, K info bits:
    u16+h12 (0.56 s) k8 -10.8 / -4.2 / -5.8 / -5.9, k12 -10.3 / -3.2 / -4.4 / -4.4
    u16+h20 (0.72 s) k12 -12.1 / -4.2 / -7.0 / -7.6, k20 -10.8 / -3.3 / -6.1 / -6.3
    u32+h32 (1.28 s) k12 -14.0 / -5.3 / -9.5 / -10.5
    c16+h24 (1.60 s) k12 -15.3 / -8.2 / -12.0 / -12.6, k20 -14.6 / -7.6 / -11.2 / -12.1
  So floor bursts want c16r25's 16 tones at 25 Hz, not 8 at 50 (about 1 dB
  at equal length): c16+h24 with 12 bits is within 0.0-0.8 dB of
  cpm:c16r25's lock, whose 5-bit header is two time-spread copies. Every 8
  header bits cost 0.4-1.5 dB, so the universal header must stay near 12
  info bits plus CRC-8; the rest of the extensibility fields need to live
  elsewhere. The header is a bound (random codebook, ML); a real code and
  decoder fit for a Pi will lose some of it.
- real codes (the code arm, same seeds; CRC widened by log2 L so list
  decoding keeps the gate's false-accept rate):
    c16+h24, 12 bits: a random linear code read by exhaustive symbol-wise ML
      over 2^20 words -15.3 / -8.4 / -12.0 / -12.6, the bound exactly;
      polar SCL L8 -14.3 / -6.9 / -10.8 / -12.1, L32 -14.4 / -7.2 / -10.9 /
      -12.0 (BICM on 16 tones: 0.5-1.5 dB).
    u16+h20, 20 bits: polar L32 -10.3 / -2.6 / -5.4 / -5.8, L8 -10.2 / -2.4 /
      -4.8 / -5.3, SC -9.9 / -2.0 / -3.9 / -4.0; bound -10.8 / -3.3 / -6.1 /
      -6.3. u16+h20 at 12 bits, polar L8 -10.7 / -3.3 / -6.4 / -6.5.
  Against the lowest OFDM mode thresholds (mode_thresholds.json, 10%
  codeword failure, average power): n10 -9.8 / -2.3 / -4.1 / -3.1, n4 -10.6
  AWGN. The 20-bit L32 header clears n10 by 0.3-2.7 dB and is 0.3 dB short
  of n4-ack-8f on AWGN, before the front's ~3 dB PEP credit.
- header time diversity (the div arm, 2026-11-29, same seeds), floor head
  with a second header copy behind a mid front D s after the head's start:
    D 2.5  one -15.1 / -8.4 / -11.2 / -12.2, comb -15.3 / -9.0 / -12.1 / -12.4,
           any -16.3 / -10.5 / -14.3 / -14.8
    D 5    one -15.1 / -7.7 / -11.8 / -12.3, comb -15.4 / -8.5 / -12.2 / -12.6,
           any -16.3 / -12.0 / -14.5 / -14.6
  Combining copies behind one front gains 0.2-0.9 dB; a second front to
  find them by gains 1.2-4.3 dB more. any at 2.5 s is ahead of today's
  c16r25 lock (cpm:c16r25 above) by 0.2 / 1.9 / 2.1 / 2.2 dB, for 40 more
  symbols (1.6 s) on air.
  Shorter mid fronts (rerun, same seeds; share thresholds at the head's
  noise read rate: 16 0.091, 8 0.124, 6 0.141): any with 8 symbols -15.6 /
  -8.7 / -13.1 / -13.4, with 6 -15.4 / -8.8 / -12.8 / -13.2, against 16's
  -16.3 / -10.6 / -14.4 / -14.8. The mid front has to stand alone, so it
  keeps the head front's length. (one differs by up to 0.4 dB between sets:
  the waveform's length changes the fading draw.)
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import csv
from functools import lru_cache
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
# the universal front (scripts/front_search.py, 2026-11-28: no other placement of either on itself or the other
# matches over 3 of 16 symbols), 8 tones 50 Hz apart
U_GRID = (8, 50.0)
U_FRONT = {16: (3, 4, 0, 2, 3, 7, 6, 0, 7, 2, 4, 1, 5, 5, 1, 6),
           32: (2, 7, 2, 5, 3, 0, 0, 5, 4, 6, 4, 2, 6, 6, 5, 4, 1, 7, 7, 1, 0, 6, 7, 5, 2, 4, 0, 3, 1, 3, 1, 3)}
HEADERS = [(16, 8), (16, 12), (16, 16), (32, 16), (32, 24), (32, 32), (32, 48)]  # (front symbols, header symbols)
HDR_BITS = (12, 16, 20, 24)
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


def _coarse(g, pat, x):
    """cpm.detect's coarse stage for a bare pattern: yields (first sample, CFO
    fraction q / 4, scores (whole-bin shift, start) T apart) per timing phase."""
    T, n = g.T, len(pat)
    extra = int(np.ceil(REACH_HZ / g.rate))
    pat = np.asarray(pat)
    cols = pat[:, None] + extra + np.arange(-extra, extra + 1)
    for ph in range(4):
        off = ph * T // 4
        E4 = cpm.coarse_rows(g, x[off:], extra)
        J = len(E4) - n + 1
        if J < 1:
            continue
        for q in range(4):
            Er = E4[:, q][np.arange(n)[:, None] + np.arange(J)]
            yield off, q, Er[np.arange(n)[:, None], :, cols].sum(axis=0) / n


def front_detect(g, pat, x):
    """-> (score, start sample, cfo Hz): the best placement."""
    extra = int(np.ceil(REACH_HZ / g.rate))
    best = (-1.0, 0, 0.0)
    for off, q, S in _coarse(g, pat, x):
        k = int(np.argmax(S))
        if S.flat[k] > best[0]:
            dk, j = divmod(k, S.shape[1])
            best = (float(S.flat[k]), off + j * g.T, (dk - extra + q / 4) * g.rate)
    return best


GATE_FLOOR = 1.1  # hop scores kept from noise: over this times a noise bin's mean share (under every gate threshold)
GATE_NOISE_S = 20000  # noise per front for the gate thresholds
FALSE_PER_S = 1e-5  # a gated arm's false accepts on noise: about one a day
READS_PER_S = 2.0  # and its header reads, whatever the CRC (CPU)
GATE_K, GATE_C = (4, 8, 12, 16, 20), (8, 12, 16)  # header info bits, CRC bits
# gated fronts: name -> (tones, spacing Hz, pattern); c16 is c16r25's own front (0.64 s, 40 ms symbols)
GATE_FRONTS = {"u16": (*U_GRID, U_FRONT[16]), "u32": (*U_GRID, U_FRONT[32]),
               "c16": (16, 25.0, tuple(int(t) for t in cpm.preamble_pattern(cpm.GRIDS["c16r25"])))}
# (front, header symbols on the front's tones)
GATE_HEADERS = [("u16", 12), ("u16", 16), ("u16", 20), ("u32", 24), ("u32", 32), ("u32", 48), ("c16", 12), ("c16", 16),
                ("c16", 24)]


# the code arm: a real header code behind the gated front, CRC-aided polar (data2g.polar) with SCL list L, bit LLRs
# from cpm's square-law tone metric (BICM, Gray). The receiver takes the first list path whose CRC passes, so a
# list of L tries L CRCs: C = 8 + log2(L) keeps noise's false accepts at the gate's CRC-8 rate (its threshold).
# L = 0: a random binary linear code (seeded, systematic-free) read by exhaustive symbol-wise ML over all 2^(k+8)
# words, then CRC-8: the floor's candidate, whose 16-ary tones BICM serves worst.
# (front, header symbols, info bits, list size)
CODE_SETS = [("c16", 24, 12, 0), ("c16", 24, 12, 8), ("c16", 24, 12, 32), ("u16", 12, 12, 1), ("u16", 12, 12, 8), ("u16", 16, 12, 8), ("u16", 16, 20, 8), ("u16", 20, 12, 8),
             ("u16", 20, 20, 1), ("u16", 20, 20, 8), ("u16", 20, 20, 32)]
CRC_POLY = {8: 0x07, 9: 0x119, 10: 0x233, 11: 0x385, 13: 0x1CF5}  # x^c implicit; CRC-8 0x07, CRC-10 0x233, CRC-11 0x385


def crc(bits: np.ndarray, c: int) -> np.ndarray:
    """(..., n) bits -> (..., c) CRC bits, MSB first, register starting at all ones."""
    reg = np.full(bits.shape[:-1], (1 << c) - 1, np.int64)
    for i in range(bits.shape[-1]):
        fb = ((reg >> (c - 1)) & 1) ^ bits[..., i]
        reg = ((reg << 1) & ((1 << c) - 1)) ^ (fb * CRC_POLY[c])
    return ((reg[..., None] >> np.arange(c - 1, -1, -1)) & 1).astype(np.uint8)


@lru_cache(maxsize=2)
def _lin_tones(k: int, nh: int, m: int) -> tuple:
    """A random linear code of k info bits on nh m-ary symbols: (generator (k, nh * bits), every word's tones
    (2^k, nh) uint8, Gray as cpm.to_tones)."""
    b = int(np.log2(m))
    G = np.random.default_rng(375 + k).integers(0, 2, (k, nh * b)).astype(np.uint8)
    words = ((np.arange(1 << k)[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.uint8)
    cw = np.zeros((1 << k, nh * b), np.uint8)
    for i in range(k):  # words @ G mod 2, without a 2^k x k x n int temp
        cw ^= words[:, i:i + 1] * G[i]
    cw = cw.reshape(1 << k, nh, b)
    idx = np.zeros((1 << k, nh), np.uint8)
    for j in range(b):  # MSB first, in uint8 (a matmul's int64 temp was 0.8 GB at k 20)
        idx = (idx << 1) | cw[:, :, j]
    return G, np.array([i ^ (i >> 1) for i in range(m)], np.uint8)[idx]


def code_trial(key, thr, chan, snr, seed):
    from data2g import codes, polar

    name, nh, k, L = key
    c = 8 + int(np.log2(L)) if L else 8
    m, rate, pat = GATE_FRONTS[name]
    g = front_grid(m, rate)
    rng = np.random.default_rng(seed)
    lead = int(rng.uniform(0.3, 1.0) * FS)
    info = rng.integers(0, 2, k).astype(np.uint8)
    word = np.concatenate([info, crc(info, c)])
    if L:
        pc = polar.PolarCode(k + c, nh * g.bits, design_snr_db=codes.POLAR_DESIGN_SNR_DB)
        hdr = cpm.to_tones(g, pc.encode(word)[0])
    else:
        _, book = _lin_tones(k + c, nh, m)
        hdr = book[int(word @ (1 << np.arange(k + c - 1, -1, -1)))]
    sym = np.concatenate([pat, hdr, rng.integers(0, m, int(BODY_S * rate))])
    y, cfo = _channel(cpm.tones(g, sym), lead, chan, snr, seed, rng)
    a0 = lead - g.T
    score, s0, f = front_detect(g, np.asarray(pat), y[a0:lead + (len(pat) + 1) * g.T])
    s0 += a0
    arm = f"{name}+h{nh}/k{k}/" + (f"polarL{L}c{c}" if L else f"linMLc{c}")
    if not (abs(s0 - lead) <= g.T // 2 and abs(f - cfo) <= rate / 2 and score >= thr[8]):
        return {arm: False}
    s0, f = refine(g, np.asarray(pat), y, s0, f)
    E = cpm._energies(g, y, s0 + len(pat) * g.T, nh, f)
    if not L:
        _, book = _lin_tones(k + c, nh, m)
        metric = cpm.tone_metric(g, E, "lock")
        best = int(np.argmax(metric[np.arange(nh), book].sum(axis=1)))
        got = ((best >> np.arange(k + c - 1, -1, -1)) & 1).astype(np.uint8)
        return {arm: bool((crc(got[:k], c) == got[k:]).all() and (got[:k] == info).all())}
    llr = cpm.bit_llrs(g, cpm.tone_metric(g, E, "lock"))
    cand, _ = polar.SCLDecoder(pc, L).decode(llr[None])
    ok = (crc(cand[0, :, :k], c) == cand[0, :, k:]).all(axis=1)
    return {arm: bool(ok.any() and (cand[0, int(np.argmax(ok)), :k] == info).all())}


# the div arm (2026-11-29): the floor head's header in two copies, the second D seconds after the head's start
# behind a mid front (c16r25's front reversed, still Costas), as today's CPM bursts carry two header copies 2.5 s
# apart; front_cpm found one 1.6 s head 0.6-1.0 dB behind today's lock on mpg. c16, 24 header symbols, 12 bits +
# CRC-8 on _lin_tones's code; each front over the c16 gate threshold and LAMBDA_THR.
#   one   the head front and copy 1 alone
#   comb  the head front; copy 1, else copies 1 and 2 combined (log-likelihoods added)
#   any   comb, else the mid front and both copies combined (the head front missed)
# (D seconds, mid front symbols): a shorter mid front is the reversed front's first symbols (a run of a Costas array
# is one), its share threshold at the head's noise read rate (0.0026/s, hop_scores) and LAMBDA_THR scaled by length
DIV_SETS = [(2.5, 16), (5.0, 16), (2.5, 8), (2.5, 6)]


def mid_pattern(n: int) -> np.ndarray:
    return np.asarray(GATE_FRONTS["c16"][2])[::-1][:n]


def div_trial(key, thr, chan, snr, seed):
    """thr: (head front threshold, mid front threshold)"""
    D, n_m = key
    thr, thr_mid = thr
    k, c, nh = 12, 8, 24
    m, rate, pat = GATE_FRONTS["c16"]
    pat = np.asarray(pat)
    mid = mid_pattern(n_m)
    g = front_grid(m, rate)
    rng = np.random.default_rng(seed)
    lead = int(rng.uniform(0.3, 1.0) * FS)
    info = rng.integers(0, 2, k).astype(np.uint8)
    word = np.concatenate([info, crc(info, c)])
    _, book = _lin_tones(k + c, nh, m)
    hdr = book[int(word @ (1 << np.arange(k + c - 1, -1, -1)))]
    n_mid = int(round(D * rate))  # the mid front's first row
    fill = n_mid - len(pat) - nh
    sym = np.concatenate([pat, hdr, rng.integers(0, m, fill), mid, hdr, rng.integers(0, m, int(BODY_S * rate))])
    y, cfo = _channel(cpm.tones(g, sym), lead, chan, snr, seed, rng)
    T = g.T

    def found(p, at, t):
        a0 = at - T
        sc, s0, f = front_detect(g, p, y[a0:at + (len(p) + 1) * T])
        s0 += a0
        ok = (abs(s0 - at) <= T // 2 and abs(f - cfo) <= rate / 2 and sc >= t
              and front_lambda(g, p, y, s0, f) > LAMBDA_THR * len(p) / 16)
        return (refine(g, p, y, s0, f) if ok else None)

    def metric(s, f, row):
        return cpm.tone_metric(g, cpm._energies(g, y, s + row * T, nh, f), "lock")[np.arange(nh), book].sum(axis=1)

    def right(score):
        best = int(np.argmax(score))
        got = ((best >> np.arange(k + c - 1, -1, -1)) & 1).astype(np.uint8)
        return bool((crc(got[:k], c) == got[k:]).all() and (got[:k] == info).all())

    head, midf = found(pat, lead, thr), found(mid, lead + n_mid * T, thr_mid)
    name = f"div{D:g}m{n_m}"
    out = {f"{name}/one": False, f"{name}/comb": False, f"{name}/any": False}
    if head is not None:
        s, f = head
        m1 = metric(s, f, len(pat))
        out[f"{name}/one"] = right(m1)
        out[f"{name}/comb"] = out[f"{name}/one"] or right(m1 + metric(s, f, n_mid + len(mid)))
    out[f"{name}/any"] = out[f"{name}/comb"]
    if not out[f"{name}/any"] and midf is not None:
        s, f = midf
        out[f"{name}/any"] = right(metric(s, f, len(mid)) + metric(s, f, len(mid) - n_mid))
    return out


def hop_scores(args):
    """10 s of noise -> every T / 4 hop's best score (over CFO) over the floor:
    each one is a header read a gated receiver makes."""
    (m, rate, n), pat, seed = args
    g = front_grid(m, rate)
    x = np.random.default_rng(20_000_000 + seed).normal(size=10 * FS)
    floor = GATE_FLOOR / (m + 2 * int(np.ceil(REACH_HZ / rate)))
    per = {}
    for off, q, S in _coarse(g, pat, x):
        h = S.max(axis=0)
        for j in np.flatnonzero(h > floor):
            per[off + j * g.T] = max(per.get(off + j * g.T, 0.0), h[j])
    return list(per.values())


def gate_threshold(scores: np.ndarray, c: int) -> float:
    """The lowest threshold whose hop rate on noise times 2^-c stays within
    FALSE_PER_S, and whose hop rate within READS_PER_S."""
    allowed = int(min(FALSE_PER_S * 2 ** c, READS_PER_S) * GATE_NOISE_S)
    s = np.sort(scores)[::-1]
    if allowed >= len(s):
        raise ValueError(f"GATE_FLOOR {GATE_FLOOR} too high for c={c}: {len(s)} hops over it, {allowed} allowed")
    return float(s[allowed])


LAMBDA_THR = 10.0  # second stage (scripts/front_false.py, 2026-11-29): FSK data clears the share score, not this


def front_lambda(g, pat, x, s0, cfo) -> float:
    """The second-stage score at a placement: the pattern's tone LLRs (cpm.tone_llr) summed over its rows."""
    E = cpm._energies(g, x, s0, len(pat), cfo)
    return float(cpm.tone_llr(g, E)[np.arange(len(pat)), np.asarray(pat)].sum())


def refine(g, pat, x, s0, cfo):
    """cpm.detect's fine stage: timing to T / 32, CFO to R / 16."""
    T, rows = g.T, np.arange(len(pat))
    cand = []
    for dt in range(-T // 8, T // 8 + 1, max(1, T // 32)):
        for df in np.arange(-0.125, 0.126, 0.0625) * g.rate:
            E = cpm._energies(g, x, s0 + dt, len(pat), cfo + df)
            cand.append((E[rows, pat].sum() / E.sum(), s0 + dt, cfo + df))
    return max(cand)[1:]


HDR_Q = 256  # header_fail's metric grid: steps per symbol


def header_fail(E: np.ndarray, tones: np.ndarray, bits) -> list:
    """P(a maximum-likelihood read of a random codebook of 2^k words is wrong)
    for k in bits, given the header's tone energies E (symbols, m) and the
    tones sent: a word's metric is the sum of its tones' energies, so a wrong
    word's is a sum of independent uniform draws, one per symbol; its
    distribution is the convolution of the symbols' (on a grid of HDR_Q steps
    a symbol, rounded up: pessimistic), and all 2^k - 1 must fall under the
    true word's."""
    q = np.ceil(E / E.max() * (HDR_Q - 1)).astype(int)
    pmf = np.ones(1)
    for row in q:
        pmf = np.convolve(pmf, np.bincount(row, minlength=HDR_Q) / len(row))
    true = int(q[np.arange(len(q)), tones].sum())
    p = float(pmf[true:].sum())  # a tie is a failure
    return [float(-np.expm1((2 ** k - 1) * np.log1p(-p))) for k in bits]  # 1 - (1 - p)^(2^k - 1), exact for tiny p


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
    if kind == "hdr":
        (n, nh), (pat, thr) = key, extra_args
        m, rate = U_GRID
        g = front_grid(m, rate)
        pat = np.asarray(pat)
        hdr = rng.integers(0, m, nh)
        sym = np.concatenate([pat, hdr, rng.integers(0, m, int(BODY_S * rate))])
        y, cfo = _channel(cpm.tones(g, sym), lead, chan, snr, seed, rng)
        score, s0, f = front_detect(g, pat, y)
        arms = [f"u{n}+h{nh}/k{k}" for k in HDR_BITS]
        if not (abs(s0 - lead) <= g.T // 2 and abs(f - cfo) <= rate / 2 and score > thr):
            return dict.fromkeys(arms, 0.0)
        s0, f = refine(g, pat, y, s0, f)
        fail = header_fail(cpm._energies(g, y, s0 + n * g.T, nh, f), hdr, HDR_BITS)
        return {**{a: 1.0 - p for a, p in zip(arms, fail)}, "#dt": s0 - lead, "#df": f - cfo}
    if kind == "code":
        return code_trial(key, extra_args, chan, snr, seed)
    if kind == "div":
        return div_trial(key, extra_args, chan, snr, seed)
    if kind == "gate":
        (name, nh), thr = key, extra_args  # thr: {c: threshold}
        m, rate, pat = GATE_FRONTS[name]
        n = len(pat)
        g = front_grid(m, rate)
        pat = np.asarray(pat)
        hdr = rng.integers(0, m, nh)
        sym = np.concatenate([pat, hdr, rng.integers(0, m, int(BODY_S * rate))])
        y, cfo = _channel(cpm.tones(g, sym), lead, chan, snr, seed, rng)
        a0 = lead - g.T
        score, s0, f = front_detect(g, pat, y[a0:lead + (n + 1) * g.T])  # the true placement's score
        s0 += a0
        arms = {f"{name}+h{nh}/k{k}c{c}": (k, c) for k in GATE_K for c in GATE_C}
        if not (abs(s0 - lead) <= g.T // 2 and abs(f - cfo) <= rate / 2):
            return dict.fromkeys(arms, 0.0)
        s0, f = refine(g, pat, y, s0, f)
        E = cpm._energies(g, y, s0 + n * g.T, nh, f)
        tot = sorted({k + c for k, c in arms.values()})
        fail = dict(zip(tot, header_fail(E, hdr, tot)))
        return {a: (score >= thr[c]) * (1.0 - fail[k + c]) for a, (k, c) in arms.items()}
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
    ap.add_argument("--kinds", nargs="+", default=["front", "hdr", "ofdm", "cpm"])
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
        if "hdr" in a.kinds:
            thr = {}
            for n, pat in U_FRONT.items():
                thr[n] = max(pool.map(noise_max, [((*U_GRID, n), pat, s) for s in range(NOISE_S // 10)]))
                print(f"u{n}: {n / U_GRID[1]:.2f} s, noise max {thr[n]:.3f} ({NOISE_S} s)", flush=True)
            sets += [("hdr", h, (U_FRONT[h[0]], thr[h[0]])) for h in HEADERS]
        if {"gate", "code", "div"} & set(a.kinds):
            gthr = {}
            used = [f for f, _ in GATE_HEADERS] * ("gate" in a.kinds) + [c[0] for c in CODE_SETS] * ("code" in a.kinds) + ["c16"] * ("div" in a.kinds)
            for name in dict.fromkeys(used):
                m, rate, pat = GATE_FRONTS[name]
                sc = np.concatenate([np.asarray(v) for v in pool.map(
                    hop_scores, [((m, rate, len(pat)), pat, s) for s in range(GATE_NOISE_S // 10)], chunksize=20)])
                gthr[name] = {c: gate_threshold(sc, c) for c in GATE_C}
                print(f"{name} gate thresholds (false accept {FALSE_PER_S:g}/s, at most {READS_PER_S:g} reads/s; "
                      f"{GATE_NOISE_S} s noise): " + ", ".join(
                          f"c{c} {t:.3f} ({(sc > t).sum() / GATE_NOISE_S:.3g} reads/s)" for c, t in gthr[name].items()),
                      flush=True)
            if "gate" in a.kinds:
                sets += [("gate", h, gthr[h[0]]) for h in GATE_HEADERS]
            if "code" in a.kinds:
                sets += [("code", c, gthr[c[0]]) for c in CODE_SETS]
            if "div" in a.kinds:
                m16, r16, _ = GATE_FRONTS["c16"]
                for d in DIV_SETS:
                    mp = mid_pattern(d[1])
                    sc = np.concatenate([np.asarray(v) for v in pool.map(
                        hop_scores, [((m16, r16, len(mp)), mp, s) for s in range(GATE_NOISE_S // 10)], chunksize=20)])
                    t_mid = float(np.sort(sc)[::-1][int(FALSE_PER_S * 2 ** 8 * GATE_NOISE_S)])
                    print(f"mid front {d[1]} symbols: threshold {t_mid:.3f}", flush=True)
                    sets.append(("div", d, (gthr["c16"][8], t_mid)))
        sets += [("ofdm", b, None) for b in OFDM_BURST if "ofdm" in a.kinds]
        sets += [("cpm", g, None) for g in CPM_GRIDS if "cpm" in a.kinds]
        for b in OFDM_BURST:
            band = config.BANDS[SUBMODES[OFDM_BURST[b]].band]
            print(f"ofdm:{b}: preamble {band.preamble_samples / FS:.3f} s, "
                  f"peak_db {config.clip_peak_db(b, band.clip_headroom_db):.1f}", flush=True)
        rates = {}  # (arm, chan) -> {snr: fail rate}
        diag = {}  # (set, chan, snr) -> (#dt, #df) of found fronts
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["arm", "channel", "snr_db", "trials", "fails"])
            for kind, key, ex in sets:
                for chan in a.channels:
                    for snr in SNRS:
                        res = pool.map(trial, [(kind, key, ex, chan, snr, a.seed0 + k) for k in range(a.trials)],
                                       chunksize=8)
                        worst = 1.0
                        if kind == "hdr":
                            diag[key, chan, snr] = np.array([(r["#dt"], r["#df"]) for r in res if "#dt" in r])
                        for arm in [k for k in res[0] if not k.startswith("#")]:
                            fails = sum(1.0 - float(r[arm]) for r in res)
                            w.writerow([arm, chan, snr, len(res), round(fails, 3)])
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


    if diag:
        print("\nrefined front errors, found fronts: 95th percentile |timing| samples (8 kHz), |CFO| Hz")
        for (key, chan, snr), d in diag.items():
            if key[1] == min(h[1] for h in HEADERS if h[0] == key[0]) and len(d) >= 40 and snr % 4 == 2:
                print(f"u{key[0]} {chan:5s} {snr:4d} dB: {np.percentile(abs(d[:, 0]), 95):5.1f}  "
                      f"{np.percentile(abs(d[:, 1]), 95):5.1f}  ({len(d)} found)")


if __name__ == "__main__":
    main()
