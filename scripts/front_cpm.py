"""Universal front (#375), floor bursts end to end: c16r25's front and the
universal 12-bit header, then a CPM burst, against today's CPM lock.

The control-only burst of each grid is sent whole (its own front, header
copies and mid block still on air) behind the new head: c16r25's front
(16 symbols at 25 Hz) and a 24-symbol header on the same tones, 12 info bits
+ CRC-8 on front_floor's random linear code. Arms, on the same trials:
  own    today's lock (cpm.find, late lock, mid lock, as receiver.receive_any),
         then cpm.receive and the control codeword decoded
  genie  cpm.receive at the true start and CFO
  new    the head (searched before the burst only: c16r25's burst opens
         with the same front): front over front_floor's CRC-8 gate threshold (one false
         accept a day on noise), refined; the header read by exhaustive ML,
         its CRC and word right; then cpm.receive at the burst's start as the
         front places it (cpm.refine takes timing and CFO from there)
  newL   new behind front_floor's second stage (front_lambda > LAMBDA_THR)
  newM   newL, else the burst's mid block and both header copies (cpm.find_mid,
         as own's fallback): a floor burst that keeps today's mid block
Average-power SNR in 2500 Hz, CFO uniform +-50 Hz, 10 ppm.

    python -m scripts.front_cpm --out runs/front_cpm.csv
    python -m scripts.front_cpm --rep --grids c16r25 c8w50 --out runs/front_cpm_rep.csv

--rep (2026-11-29): the replacement itself. The burst loses its own front,
header copies and mid block; the head goes first and the second header copy
(behind a mid front, MID_SYMS of c16r25's front reversed) sits MID_AT_S after
the head's start, on the c16 grid inside the burst's rows (grids whose symbol
is c16r25's 320 samples only: c16r25, c8w50). Grid segments are generated
apart (cpm.tones, unfiltered; a ramp at each joint). cpm.layout is swapped
for the replacement's while the receiver reads it (no sync or header rows:
cpm.refine sees data rows only, starting from the head's refined timing and
CFO over its 40 known symbols). Arms, own on today's burst alone:
  own    as above
  rep1   the head's front and header copy 1 alone
  rep    rep1, else copy 1 + copy 2 combined behind the head front, else the
         mid front and both copies (front_floor's div arm, `any`)

Found (2026-11-29, next at ee34886, 300 trials a point, seeds
375000..375299; 10% control-codeword failure points, dB, awgn / mpg / mpp /
mpd; own searches starts within 0.5 s of the burst's):
  c16r25  own -13.0 / -4.9 / -8.5 / -8.8, genie -13.0 / -5.3 / -8.7 / -8.9,
          new -12.9 / -4.3 / -8.4 / -8.8
  c8w50   own -14.0 / -6.5 / -8.8 / -8.8, genie -14.1 / -7.9 / -9.1 / -9.0,
          new -14.1 / -5.5 / -8.8 / -8.9
  c8r50   own -10.8 / -2.2 / -6.3 / -6.3, genie -10.8 / -2.2 / -6.6 / -6.3,
          new -10.9 / -2.3 / -6.5 / -6.3
new ties own within 0.3 dB but on mpg (c16r25 0.6, c8w50 1.0 dB behind):
one 1.6 s head fades as a whole, where today's two header copies 2.5 s apart
(and the mid block's lock) do not.
--rep (same seeds; own here on its own channel draw: mpg moves ~1 dB between
draws at 300 trials):
  c16r25  own -12.9 / -5.8 / -8.7 / -8.6, rep1 -12.7 / -5.1 / -8.9 / -8.7,
          rep -12.7 / -6.0 / -9.0 / -8.8
  c8w50   own -14.1 / -5.7 / -8.9 / -9.0, rep1 -13.9 / -5.4 / -9.0 / -9.0,
          rep -13.9 / -6.9 / -9.2 / -9.1
--rep --dup (the control at RV 0 and 1, decoded as a pair):
  c16r25  own -14.3 / -8.9 / -11.1 / -12.1, rep1 -14.2 / -6.8 / -12.1 / -12.1,
          rep -14.2 / -9.2 / -12.5 / -12.4
  c8w50   own -14.3 / -7.3 / -12.0 / -12.1, rep1 -14.3 / -7.2 / -11.4 / -12.2,
          rep -14.3 / -10.3 / -12.7 / -12.5
With one control the control binds and the second copy buys 0.1-1.5 dB for
1.6 s; with dup the lock binds and it buys 2.4-3.1 dB on mpg (0.3-1.3
elsewhere), ahead of today's dup by 0.3-3.0 dB on mpg. Head alone is about
today's airtime (1.6 s of sync and header against 1.36-1.84) and floor
(within 0.3 dB but mpg). So: head alone by default, the second copy with
dup.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import csv
from multiprocessing import Pool

import numpy as np

import data2g
from data2g import codes, cpm, receiver
from data2g.config import FS
from scripts import front_floor as F

GRIDS = ["c16r25", "c8w50", "c8r50"]
CHANNELS = ["awgn", "mpg", "mpp", "mpd"]
SNRS = list(range(-2, -24, -2))
ARMS = ("own", "genie", "new", "newL", "newM")
HDR_SYMS, HDR_K, HDR_C = 24, 12, 8
NEW_THR = 0.092  # front_floor's c16 CRC-8 gate threshold (2026-11-28, 20000 s of noise: 0.0026 reads/s)
MID_THR = NEW_THR  # the 16-symbol mid front's (front_floor's div run: the same pattern reversed)


MID_AT_S, MID_SYMS = 2.5, 16
REP_ARMS = ("own", "rep1", "rep")


def _rep_layout(grid: str, n_sym: int, r2: int, n2: int) -> "cpm.Layout":
    """The replacement's rows: the stream's n_sym symbols with n2 rows of the second copy at r2."""
    rows = np.arange(n_sym + n2)
    data = rows[(rows < r2) | (rows >= r2 + n2)]
    e = np.array([], int)
    return cpm.Layout(n_sym + n2, e, e, (e, e), data, 0)


DUP = False  # --dup: the control twice (RV 0 and 1, ARQ_DUP), decoded as a pair (ModemRx.decode_pair), else slot 0


def rep_trial(args):
    from data2g.arq import phy as PHY
    from data2g.arq.link import ctl_mask

    grid, chan, snr, seed = args
    g = cpm.GRIDS[grid]
    spec = cpm.grid_specs(grid)[0]
    ctl = cpm.CTL[grid]
    mask_id = ctl_mask(0, 0, 5)
    m, rate, pat = F.GATE_FRONTS["c16"]
    hg = F.front_grid(m, rate)
    assert g.T == hg.T, "the second copy rides the burst's rows"
    rng = np.random.default_rng(seed)
    payload = rng.bytes(codes.payload_bytes(ctl))
    coded = codes.encode(ctl, payload)
    if DUP:
        coded = [codes.encode(ctl, payload, rv, PHY.mask_value(mask_id), i) for i, rv in enumerate((0, 1))]
    info = rng.integers(0, 2, HDR_K).astype(np.uint8)
    word = np.concatenate([info, F.crc(info, HDR_C)])
    _, book = F._lin_tones(HDR_K + HDR_C, HDR_SYMS, m)
    hdr = book[int(word @ (1 << np.arange(HDR_K + HDR_C - 1, -1, -1)))]
    mid = F.mid_pattern(MID_SYMS)
    n_head = len(pat) + HDR_SYMS
    r2 = int(round(MID_AT_S * hg.baud)) - n_head  # the mid front's row in the burst
    copy2 = np.concatenate([mid, hdr])
    stream = np.concatenate([cpm.to_tones(g, c) for c in (coded if DUP else [coded])])
    lead = int(rng.uniform(0.3, 1.0) * FS)
    # own: today's burst alone, through the same channel draw
    y0, cfo0 = F._channel(cpm.modulate(spec, coded if DUP else [coded], DUP), lead, chan, snr, seed, np.random.default_rng(seed + 1))
    lo, hi = lead - FS // 2, lead + FS // 2
    lk = cpm.find(g, y0[:lead + receiver.search_span((), (grid,))], wait=True, lo=lo, hi=hi)
    if lk is not None and lk.get("wait"):
        lk = cpm.late_lock(g, y0, lk) if lk["header_end"] <= len(y0) else None
    if lk is None:
        lk = cpm.find_mid(g, y0[:lead + cpm.hdr_span(grid, 2) + g.T], lo=lo, hi=hi)

    def ok(y, lock):
        try:
            r = cpm.receive(y, lock)
        except (IndexError, ValueError):
            return False
        if DUP:
            rx = PHY.ModemRx(r, {})
            return rx.decode_pair(0, mask_id) == payload or rx.decode(0, mask_id, 0, None) == payload
        got, good = codes.decode(ctl, r["soft"][0])
        return bool(good and got == payload)

    out = {"own": (lk is not None and lk["spec"] == spec and lk["n_data"] == 0 and lk["dup"] == DUP
                   and abs(lk["start"] - lead) <= g.T // 2 and ok(y0, lk))}
    # rep: head, burst rows with the second copy inside
    parts = [cpm.tones(hg, np.concatenate([pat, hdr])), cpm.tones(g, stream[:r2]), cpm.tones(hg, copy2),
             cpm.tones(g, stream[r2:])]
    y, cfo = F._channel(np.concatenate(parts), lead, chan, snr, seed, np.random.default_rng(seed + 1))
    T = g.T
    start = lead + n_head * T  # the burst's row 0
    lay = _rep_layout(grid, len(stream), r2, len(copy2))

    def found(p, at, t, lam):
        a0 = max(0, at - T)
        sc, s0, f = F.front_detect(hg, p, y[a0:at + (len(p) + 1) * T])
        s0 += a0
        if abs(s0 - at) > T // 2 or sc < t or F.front_lambda(hg, p, y, s0, f) <= lam:
            return None
        return F.refine(hg, p, y, s0, f)

    def metric(s, f, row):
        return cpm.tone_metric(hg, cpm._energies(hg, y, s + row * T, HDR_SYMS, f), "lock")[np.arange(HDR_SYMS), book].sum(1)

    def read(score):
        b = int(np.argmax(score))
        got = ((b >> np.arange(HDR_K + HDR_C - 1, -1, -1)) & 1).astype(np.uint8)
        return bool((F.crc(got[:HDR_K], HDR_C) == got[HDR_K:]).all() and (got[:HDR_K] == info).all())

    def decode_at(s_head, f):
        # the head's 40 known symbols refine timing and CFO, then the burst under the replacement's layout
        s_head, f = F.refine(hg, np.concatenate([pat, hdr]), y, s_head, f)
        saved = cpm.layout
        cpm.layout = lambda gr, n: lay
        try:
            return ok(y, dict(spec=spec, n_data=0, dup=DUP, start=int(s_head + n_head * T), cfo=float(f), band=grid))
        finally:
            cpm.layout = saved

    out["rep1"] = out["rep"] = False
    head = found(np.asarray(pat), lead, NEW_THR, F.LAMBDA_THR)
    s_mid_true = start + r2 * T
    if head is not None:
        s, f = head
        m1 = metric(s, f, len(pat))
        if read(m1):
            out["rep1"] = out["rep"] = decode_at(s, f)
        elif read(m1 + metric(s, f, n_head + r2 + len(mid))):
            out["rep"] = decode_at(s, f)
    if not out["rep"]:
        mf = found(mid, s_mid_true, MID_THR, F.LAMBDA_THR * len(mid) / 16)
        if mf is not None:
            s, f = mf
            s_head = s - (n_head + r2) * T
            if read(metric(s, f, len(mid)) + metric(s_head, f, len(pat))):
                out["rep"] = decode_at(s_head, f)
    return out


def trial(args):
    grid, chan, snr, seed = args
    g = cpm.GRIDS[grid]
    spec = cpm.grid_specs(grid)[0]
    ctl = cpm.CTL[grid]
    rng = np.random.default_rng(seed)
    payload = rng.bytes(codes.payload_bytes(ctl))
    burst = cpm.modulate(spec, [codes.encode(ctl, payload)], False)
    m, rate, pat = F.GATE_FRONTS["c16"]
    hg = F.front_grid(m, rate)
    info = rng.integers(0, 2, HDR_K).astype(np.uint8)
    word = np.concatenate([info, F.crc(info, HDR_C)])
    _, book = F._lin_tones(HDR_K + HDR_C, HDR_SYMS, m)
    hdr = book[int(word @ (1 << np.arange(HDR_K + HDR_C - 1, -1, -1)))]
    head = cpm.tones(hg, np.concatenate([pat, hdr]))
    lead = int(rng.uniform(0.3, 1.0) * FS)
    y, cfo = F._channel(np.concatenate([head, burst]), lead, chan, snr, seed, rng)
    start = lead + len(head)

    def ok(lock):
        try:
            r = cpm.receive(y, lock)
        except (IndexError, ValueError):
            return False
        got, good = codes.decode(ctl, r["soft"][0])
        return bool(good and got == payload)

    def lock_at(s, f):
        return dict(spec=spec, n_data=0, dup=False, start=int(s), cfo=float(f), band=grid)

    out = {"genie": ok(lock_at(start, cfo))}
    # starts within half a second of the burst's: the head before it holds c16r25's front too, which own would
    # otherwise lock (and fail on) for c16r25 bursts
    lo, hi = start - FS // 2, start + FS // 2
    span = start + receiver.search_span((), (grid,))
    lk = cpm.find(g, y[:span], wait=True, lo=lo, hi=hi)
    if lk is not None and lk.get("wait"):
        lk = cpm.late_lock(g, y, lk) if lk["header_end"] <= len(y) else None
    if lk is None:
        lk = cpm.find_mid(g, y[:start + cpm.hdr_span(grid, 2) + g.T], lo=lo, hi=hi)
    mid = cpm.find_mid(g, y[:start + cpm.hdr_span(grid, 2) + g.T], lo=lo, hi=hi)
    out["#mid"] = (mid is not None and mid["spec"] == spec and mid["n_data"] == 0 and not mid["dup"]
                   and abs(mid["start"] - start) <= g.T // 2 and ok(mid))
    out["own"] = (lk is not None and lk["spec"] == spec and lk["n_data"] == 0 and not lk["dup"]
                  and abs(lk["start"] - start) <= g.T // 2 and ok(lk))
    # searched up to the burst: c16r25's own burst opens with the same front, which the new design would drop
    score, s0, f0 = F.front_detect(hg, np.asarray(pat), y[:start + hg.T])
    out["new"] = out["newL"] = False
    lam = F.front_lambda(hg, pat, y, s0, f0)
    if score >= NEW_THR:
        s0, f0 = F.refine(hg, np.asarray(pat), y, s0, f0)
        E = cpm._energies(hg, y, s0 + len(pat) * hg.T, HDR_SYMS, f0)
        best = int(np.argmax(cpm.tone_metric(hg, E, "lock")[np.arange(HDR_SYMS), book].sum(axis=1)))
        got = ((best >> np.arange(HDR_K + HDR_C - 1, -1, -1)) & 1).astype(np.uint8)
        if (F.crc(got[:HDR_K], HDR_C) == got[HDR_K:]).all() and (got[:HDR_K] == info).all():
            out["new"] = ok(lock_at(s0 + len(head), f0))
            out["newL"] = out["new"] and lam > F.LAMBDA_THR
    mid_ok = out.pop("#mid")
    out["newM"] = out["newL"] or mid_ok
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed0", type=int, default=375000)
    ap.add_argument("--grids", nargs="+", default=GRIDS)
    ap.add_argument("--channels", nargs="+", default=CHANNELS)
    ap.add_argument("--rep", action="store_true", help="the replacement (rep_trial)")
    ap.add_argument("--dup", action="store_true", help="with --rep: duplicated controls")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("data2g:", data2g.__file__, flush=True)
    global DUP
    DUP = a.dup
    arms, fn = (REP_ARMS, rep_trial) if a.rep else (ARMS, trial)
    rates = {}
    with Pool(a.jobs) as pool, open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["grid", "channel", "snr_db", "arm", "trials", "fails"])
        for grid in a.grids:
            for chan in a.channels:
                for snr in SNRS:
                    res = pool.map(fn, [(grid, chan, snr, a.seed0 + k) for k in range(a.trials)], chunksize=4)
                    best = 1.0
                    for arm in arms:
                        fails = sum(not r[arm] for r in res)
                        w.writerow([grid, chan, snr, arm, len(res), fails])
                        rates.setdefault((grid, arm, chan), {})[snr] = fails / len(res)
                        best = min(best, fails / len(res))
                    fh.flush()
                    if best >= F.STOP:
                        break
                print(f"done {grid} {chan}", flush=True)
    print(f"\n10% control-codeword failure points, dB (average power in 2500 Hz), seeds {a.seed0}..{a.seed0 + a.trials - 1}")
    print(f"{'grid':10s}{'arm':7s}" + "".join(f"{c:>8s}" for c in a.channels))
    for grid in a.grids:
        for arm in arms:
            cells = [F.crossing(rates[grid, arm, c], 0.10) for c in a.channels]
            print(f"{grid:10s}{arm:7s}" + "".join("    none" if v is None else f"{v:8.1f}" for v in cells))


if __name__ == "__main__":
    main()
