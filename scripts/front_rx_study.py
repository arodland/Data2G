"""Universal front (#375) through the streaming receiver: the Python
receiver.Receiver with the front against without, run as two processes on the same seeds. The without arm
was DATA2G_FRONT=0, gone with the switch (#375, after 061bd8f): check out 061bd8f or earlier to run it.

  hold   false locks: seconds the receiver stays BUSY with nothing on air,
         and headers raised, per source (scripts/false_lock_study.py's,
         plus CPM data on air without its head, interference presets on
         noise, noise alone); each source then 20 s of noise
  valid  real bursts, every channel, SNR from +4 down: received (the true
         header raised and kept to the burst's end) and its first codeword
         (OFDM) or control (CPM) decoded. Bursts are sent as each arm's
         transmitter sends them, so the front arm's carry fronts

    python -m scripts.front_rx_study hold --out runs/front_rx_hold_on.csv
    DATA2G_FRONT=0 python -m scripts.front_rx_study hold --out runs/front_rx_hold_off.csv   (061bd8f or earlier)
    (valid likewise; then `compare OFF.csv ON.csv`)

Found (2026-11-29, next + front-impl, Python receivers, 12 workers):
- hold (48 sources a kind, seeds 375000+): with the front 0 headers and
  0.0 s busy for every kind; without, data 36 headers / 5.7 s, cpmdata 10 /
  9.0, cw 2 / 3.4, hand 10 / 10.0, mid 8 / 3.7, carriers 1 / 3.0, imp and
  noise 0 / 0.
- valid, OFDM (100 trials a cell; noise against the burst without its front):
  decoded 10% points off -> on within 0.4 dB everywhere, except ack-1f mpp
  -0.3 -> -1.6, n4-ack-2f mpg 4.0 -> 0.5, and mpd for n10-ack-4f (3.0 ->
  -3.7) and n4-ack-2f (none -> 1.8), where today's streaming receiver loses
  bursts that its offline search reads (worth its own look).
  w48 had looked 1.3-1.5 dB worse with noise against front + burst: the front's
  energy in the reference (0.32 dB on a 1 s w48 burst), not a loss.
- valid, floor (100 a cell; mpg 300): received and decoded within 0.6 dB on
  awgn, mpp, mpd (some cells ahead by up to 1.5 received); on mpg behind:
  fsk16r25-r1/2 received -9.3 -> -7.5, decoded -5.6 -> -4.5; fsk8w50-r1/2
  received -9.0 -> -6.8, decoded -7.4 -> -5.6. A single-control floor burst
  has one head; today's has two header copies 2.5 s apart and a mid block.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import csv  # noqa: E402
import os  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import data2g  # noqa: E402
from data2g import codes, cpm, cwid, front, hfchannel, interference, modem, receiver  # noqa: E402
from data2g.arq.engine import receive_accept  # noqa: E402
from data2g.arq.policy import slots_for  # noqa: E402
from data2g.config import BANDS, FS, LEADIN_SAMPLES, SUBMODES  # noqa: E402
from data2g.modem import header_samples  # noqa: E402

BLK = FS // 50
GAP_S = 20.0
CALLS = ["W1AW", "K2XYZ", "VK2ABC/P", "G4ABC", "JA1XYZ", "N0CALL"]
HOLD_KINDS = ("data", "cpmdata", "cw", "hand", "mid", "carriers", "imp", "noise")
VALID_MODES = ("ack-1f", "n10-ack-4f", "n4-ack-2f", "qpsk-r1/2", "w48-qpsk-r1/2",
               "fsk16r25-r1/2", "fsk8w50-r1/2", "fsk32r62-r1/2")
CHANNELS = ("awgn", "mpg", "mpp", "mpd")
SNRS = tuple(range(4, -19, -2))
# DATA2G_PEP_REF_DB (valid): SNR against each burst's envelope peak, as phy_session's, so a constant-envelope
# floor burst and its head read alike; unset, against the burst's average power (its OFDM front left out)
PEP_REF_DB = float(os.environ["DATA2G_PEP_REF_DB"]) if os.environ.get("DATA2G_PEP_REF_DB") else None
# hfchannel.apply_channel's order (clock, CFO, fading, noise), with the noise's reference given


def rx():
    return receiver.Receiver(receive_accept(), tuple(cpm.GRIDS), True)


def source(kind: str, rng) -> tuple[np.ndarray, float]:
    """A false-lock source (unit-ish level) and its SNR (None: added as interference on unit noise)."""
    if kind == "data":  # OFDM data whose preamble and header were missed
        names = [n for n in SUBMODES if "ack" not in n and not n.startswith("polar")]
        s = SUBMODES[names[rng.integers(len(names))]]
        x = modem.modulate_bits(codes.spread(np.stack([codes.encode(s, rng.bytes(codes.payload_bytes(s)), index=i)
                                                       for i in range(slots_for(s, 12.0))]), s.bits_per_cu,
                                          nc=codes.spread_cells(s)), s)
        return x[LEADIN_SAMPLES + BANDS[s.sync_band].preamble_samples + header_samples(s.sync_band):], 10.0
    if kind == "cpmdata":  # a CPM burst's data rows alone: random tones on its grid, 12 s
        g = cpm.GRIDS[list(cpm.GRIDS)[rng.integers(len(cpm.GRIDS))]]
        return cpm.tones(g, rng.integers(0, g.m, int(12 * g.baud))), float(rng.choice([5.0, 20.0]))
    if kind == "cw":
        return cwid.audio(cwid.id_text(CALLS[rng.integers(len(CALLS))]), (15, 20, 30)[rng.integers(3)]), \
            float(rng.choice([0.0, 10.0]))
    if kind == "hand":
        freq = float(rng.choice([1470.0, 1530.0]))
        g = cpm.Grid(f"hand{freq:g}", 8, 6.25, center=freq)
        return cpm.tones(g, rng.integers(0, 8, 66)), float(rng.choice([5.0, 20.0]))
    if kind in interference.PRESETS:
        n = 12 * FS
        return interference.Interference(interference.PRESETS[kind], int(rng.integers(1 << 30)), 12.0).render(
            0.0, n, 1.0), None
    return np.zeros(12 * FS), None  # noise alone


def hold_job(args):
    kind, seed, n = args
    rng = np.random.default_rng(seed)
    r = rx()
    busy_off = heads = 0
    for _ in range(n):
        x, snr = source(kind, rng)
        y = np.concatenate([np.zeros(FS), x, np.zeros(int(GAP_S * FS))])
        nseed = int(rng.integers(1 << 30))
        if snr is None:
            y = y + np.random.default_rng(nseed).normal(size=len(y))
        else:
            y = hfchannel.awgn(y, snr, seed=nseed, s_power=hfchannel.active_power(x))
        sig_end = FS + len(x)
        for i in range(0, len(y) - BLK + 1, BLK):
            heads += sum(k == "header" for k, _ in r.feed(y[i:i + BLK]))
            if i >= sig_end and r.busy:
                busy_off += BLK / FS
    return kind, n, busy_off, heads


def valid_job(args):
    name, ch, snr, seed = args
    rng = np.random.default_rng(seed)
    if name in cpm.SPECS:
        spec = cpm.SPECS[name]
        ctl = cpm.CTL[spec.grid]
        pl = rng.bytes(codes.payload_bytes(ctl))
        x = cpm.modulate(spec, [codes.encode(ctl, pl)], False)
    else:
        spec = SUBMODES[name]
        pls = [rng.bytes(codes.payload_bytes(spec)) for _ in range(min(4, slots_for(spec, 6.0)))]
        x = modem.modulate(pls, spec)
    lead = FS + int(rng.integers(0, FS // 2))
    y = np.concatenate([np.zeros(lead), x, np.zeros(2 * FS)])
    # noise against the burst's own power, the OFDM front left out: the front goes at the burst's peak, so on air
    # (equal PEP) it leaves the burst's SNR alone, while its energy in an average-power reference cost w48 0.3 dB
    # and its header 15 points at -8 (2026-11-29). A floor head replaces the burst's own sync: kept in.
    bare = x[front.ofdm_samples():] if front.ENABLED and name not in cpm.SPECS else x
    y = hfchannel.freq_shift(hfchannel.sample_clock_offset(y, 10), float(rng.uniform(-40, 40)))
    if ch != "awgn":  # the CCIR presets, or the ITU F.1487 severe ones (hilat-m/-d, lowlat-d, nvis-d)
        y = hfchannel.fading(y, hfchannel.ITU_PRESETS.get(ch, ch), seed=seed)
    s_power = hfchannel.active_power(bare)
    if PEP_REF_DB is not None:  # noise against the burst's envelope peak (the front's, at the burst's, included)
        s_power = float(np.max(np.abs(hfchannel._analytic(x)) ** 2)) / 2 / 10 ** (PEP_REF_DB / 10)
    y = hfchannel.awgn(y, snr, seed=seed + 1, s_power=s_power)
    r = rx()
    got = dec = False
    for i in range(0, len(y) - BLK + 1, BLK):
        for k, d in r.feed(y[i:i + BLK]):
            h = d["header"] if k == "burst" else None
            # (a lock's start: the preamble, or a floor burst's first row after its 1.6 s head under the front)
            if h is None or d["rx"] is None or h["spec"].name != name or not -FS < h["start"] - lead < 2 * FS:
                continue
            got = True
            try:
                if name in cpm.SPECS:
                    dec = dec or codes.decode(ctl, d["rx"]["soft"][0]) == (pl, True)
                else:
                    b = modem.decode_received(d["rx"])
                    dec = dec or bool(b.crc_ok[0] and b.payloads[0] == pls[0])
            except (modem.SyncError, IndexError, ValueError):
                pass
    return name, ch, snr, got, dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("hold", "valid", "compare"))
    ap.add_argument("files", nargs="*", help="compare: OFF.csv ON.csv")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--n", type=int, default=4, help="hold: sources per job; valid: trials per cell")
    ap.add_argument("--seed0", type=int, default=375000)
    ap.add_argument("--modes", nargs="+")
    ap.add_argument("--channels", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.what == "compare":
        return compare(*a.files)
    print("data2g:", data2g.__file__, "front:", front.ENABLED, flush=True)
    with Pool(a.jobs) as p, open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        if a.what == "hold":
            w.writerow(["kind", "sources", "busy_off_s", "headers"])
            res = p.map(hold_job, [(k, a.seed0 + 100 * i + j, a.n) for j, k in enumerate(HOLD_KINDS)
                                   for i in range(a.jobs)])
            for k in HOLD_KINDS:
                rows = [r for r in res if r[0] == k]
                n, b, h = sum(r[1] for r in rows), sum(r[2] for r in rows), sum(r[3] for r in rows)
                w.writerow([k, n, round(b, 2), h])
                print(f"  {k:9s} {n:4d} sources: busy with nothing on air {b:7.1f} s, {h} headers", flush=True)
        else:
            w.writerow(["mode", "channel", "snr_db", "trials", "received", "decoded"])
            cells = [(m, c, s) for m in (a.modes or VALID_MODES) for c in (a.channels or CHANNELS) for s in SNRS]
            res = p.map(valid_job, [(m, c, s, a.seed0 + k) for m, c, s in cells for k in range(a.n)], chunksize=4)
            for m, c, s in cells:
                rows = [r for r in res if r[:3] == (m, c, s)]
                w.writerow([m, c, s, len(rows), sum(r[3] for r in rows), sum(r[4] for r in rows)])
            print("done", flush=True)


def _crossing(pts: dict, target: float):
    snrs = sorted(pts)
    bad = [s for s in snrs if pts[s] > target]
    if not bad:
        return float(snrs[0])
    lo = max(bad)
    hi = [s for s in snrs if s > lo]
    if not hi:
        return None
    hi = hi[0]
    return lo + (hi - lo) * (pts[lo] - target) / (pts[lo] - pts[hi])


def compare(off: str, on: str):
    rows = {}
    for arm, f in (("off", off), ("on", on)):
        for r in csv.DictReader(open(f)):
            rows.setdefault((r["mode"], r["channel"]), {}).setdefault(arm, {})[int(r["snr_db"])] = r
    print("10% points, dB (average power in 2500 Hz): received | decoded, off -> on")
    for (m, c), arms in rows.items():
        out = []
        for what in ("received", "decoded"):
            v = [_crossing({s: 1 - int(r[what]) / int(r["trials"]) for s, r in arms[x].items()}, 0.1)
                 for x in ("off", "on")]
            out.append(" -> ".join("none" if t is None else f"{t:5.1f}" for t in v))
        print(f"  {m:16s} {c:5s} {out[0]:>16s} | {out[1]:>16s}")


if __name__ == "__main__":
    main()
