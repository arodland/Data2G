"""Does modem._sc_padded (#374, #381) win the scattered-pilot bursts whose second path the band cannot separate,
and lose none elsewhere? Fixed-mode bursts through hfchannel, receive_any and the ARQ decoder, one JSON file of
per-burst records a cell and arm, so two arms pair seed by seed (the seed is the trial index).

  --cells   a list in scripts/data/sc_padded/ (or a path): lines of `mode chan ncw snr`. chan is awgn, a preset
            name or hz:ms (two equal paths, Doppler spread and delay); +tF adds a steady tone at F Hz, TONE_INR_DB
            over the floor in TONE_REF_HZ. The SNRs sit at each cell's knee at ee34886, before #381; three w48
            awgn cells of more.txt decode nothing since the universal front (#378), with or without the check.
  --arm     padded: the receiver as it is.
            tight: _sc_padded answers SUPPORT_SLACK, the receiver before #381.
            uncapped: _sc_padded with `gained` measured on a padded basis the nc - 2 rank cap has not cut
            (uncapped_sc_padded below), the question #381's review asked.
            tight and uncapped patch the Python reference, so they refuse to run under tools/with_native.py.
  --compare REF ARM: per cell, bursts decoded by each, the paired wins and losses and the bursts whose order
            differs, from the records.

    python -m scripts.sc_padded_study --cells weak --arm tight
    python -m scripts.sc_padded_study --cells weak
    python -m scripts.sc_padded_study --cells weak --compare tight padded

Found, 200 bursts a cell, seeds 0-199, bursts decoded, tight -> padded, both from this script on 8eb4bd4, #381's
head (tight there is 1617909, the tree before it, burst for burst on the 39,000 bursts run on both):
  weak       2,708 -> 3,196: 488 won, none lost (16qam-r1/2 at 0.5 Hz, 1.5 ms: 149 -> 200). Seeds 200-399: 3,200
             padded (1617909: 2,690).
  clean      6,944 -> 6,948: 4 won, none lost.
  more       2,929 -> 3,190: 261 won, none lost.
  tone       491 -> 500; tone_high 2,476 -> 2,512; none lost.
  control    16,244 -> 16,252: 8 won (qpsk-r1/5 and polar-k96-f8 on 0.5 Hz, 1.5 ms), none lost.
  The weak and tone cells are the same burst for burst on master at a959aa6 (both arms), and on the native core
  (tools/with_native.py, #381 merged with c6fb88f) but for the failed codewords of two failed bursts.
  uncapped   against padded on weak, tone, tone_high and more, both seed sets (24,800 bursts, 2,461 of them padded):
             142 keep SUPPORT_SLACK instead, all on w at a support of width 0 (tight rank 4, padded 6 of 7). 11 of
             them then fail, 6 on 16qam-r1/2 at 0.5 Hz, 1.5 ms under a tone at 1500 Hz; 109 decode either way, 22
             fail either way, and no burst is won. The dimension the cap drops holds noise and no path (its
             singular value is 34 dB under the first), so on a strong second path the uncapped statistic is 2/3 of
             the capped one: the same test at a threshold up to 1.5 x higher (an instrumented _sc_padded on these
             bursts: all 142 had a capped statistic within 1.35 x the threshold). w48's cut orders (wide supports,
             padded 14 of 15 or 16) padded under neither rule on the 669 such bursts of these lists and clean, so
             there the cap is untested, not shown harmless.
"""
from data2g import threads

threads.limit(1)

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from data2g import equalizer, hfchannel, modem  # noqa: E402
from data2g.arq import phy as PHY  # noqa: E402
from data2g.config import FS  # noqa: E402
from data2g.receiver import receive_any  # noqa: E402
from scripts import outcome_data as O  # noqa: E402

LISTS = Path(__file__).parent / "data" / "sc_padded"
ARMS = ("padded", "tight", "uncapped")
LEAD_S = (0.3, 1.0)  # silence before the burst, drawn per seed
TAIL_S = 0.5  # silence after it
CFO_HZ = 50.0  # the offset is drawn within +/- this
PPM = 10.0  # sample-clock error
RX_LEAD_S = 1.0  # receive_any's lead: where the burst may start
TONE_INR_DB = 25.0  # a +tF tone over the floor in TONE_REF_HZ: interference.PRESETS["carriers"]' level
TONE_REF_HZ = 50.0
TONE_PHASE = 0.3  # rad at the first sample
CHUNK = 2  # bursts a pool task


def uncapped_sc_padded(ls, norm, nc, bb, support, n0):
    """modem._sc_padded, but `gained` on the padded delays' whole column space on the comb's carriers
    (_support_basis's r_full, not its rank capped at nc - 2), per dimension it adds to the tight one. `left`
    stays as _sc_padded has it."""
    K, _, per = modem._sc_intra_spec(nc)
    d0, d1 = int(support[0]), int(support[1])
    pad = min(modem.SC_PADDED_SLACK, (52 - (d1 - d0)) // 2)  # as _sc_padded
    if pad <= equalizer.SUPPORT_SLACK or len(ls) < modem.SC_PADDED_MIN_FRAMES:
        return equalizer.SUPPORT_SLACK
    gained, left, n = 0.0, 0.0, 0
    for c in range(per):
        y = ls[norm % per == c].reshape(-1, nc // K)
        bbc = np.ascontiguousarray(bb[c::K], dtype=np.float64)
        Ut, rt, _ = equalizer._support_basis(bbc.tobytes(), d0, d1, equalizer.SUPPORT_SLACK)
        Up, rp, rf = equalizer._support_basis(bbc.tobytes(), d0, d1, pad)
        if len(y) and rp > rt:
            delays = np.arange(d0 - pad, d1 + pad + 1)
            Uf = np.linalg.svd(np.exp(-2j * np.pi * np.outer(bbc, delays) / FS), full_matrices=False)[0][:, :rf]
            yf = (y @ np.conj(Uf)) @ Uf.T
            gained += float(np.sum(np.abs(yf - (yf @ np.conj(Ut)) @ Ut.T) ** 2)) / (rf - rt)
            left += float(np.sum(np.abs(y - (y @ np.conj(Up)) @ Up.T) ** 2)) / (nc // K - rp)
            n += len(y)
    return pad if n and gained > equalizer.PADDED_GAIN * max(n * n0, left) else equalizer.SUPPORT_SLACK


def setup(arm):
    if arm == "tight":
        modem._sc_padded = lambda *a, **k: equalizer.SUPPORT_SLACK
    elif arm == "uncapped":
        modem._sc_padded = uncapped_sc_padded


def preset(chan):
    chan = chan.split("+")[0]
    if chan == "awgn":
        return None
    if ":" in chan:
        hz, ms = chan.split(":")
        return hfchannel.FadingPreset("two-path", float(hz), float(ms))
    return hfchannel.FADING_PRESETS.get(chan) or hfchannel.ITU_PRESETS[chan]


def one(arg):
    mode, chan, ncw, snr, seed = arg
    rng = np.random.default_rng(seed)
    b = O.burst(mode, ncw, rng)
    lead = int(rng.uniform(*LEAD_S) * FS)
    cfo = float(rng.uniform(-CFO_HZ, CFO_HZ))
    x = np.concatenate([np.zeros(lead), PHY.tx_audio(b), np.zeros(int(TAIL_S * FS))])
    y = hfchannel.apply_channel(x, snr_db=snr, freq_offset_hz=cfo, ppm=PPM, fading_preset=preset(chan), seed=seed)
    for t in chan.split("+")[1:]:
        sigma2 = hfchannel.active_power(x) * (FS / 2) / hfchannel.SNR_REF_BW_HZ / 10 ** (snr / 10)
        amp = np.sqrt(2 * sigma2 * TONE_REF_HZ / (FS / 2) * 10 ** (TONE_INR_DB / 10))
        y = y + amp * np.cos(2 * np.pi * float(t[1:]) * np.arange(len(y)) / FS + TONE_PHASE)
    try:
        r = receive_any(y, lead=int(RX_LEAD_S * FS))
    except modem.SyncError:
        r = None
    if r is None:
        return {"seed": seed, "res": "miss"}
    if r["spec"].name != mode or r["n_cw"] != ncw:
        return {"seed": seed, "res": "header"}
    rx = PHY.ModemRx(r, {})
    bad = sum(rx.decode(i, s.mask_id, 0, None) != s.payload for i, s in enumerate(b.slots))
    return {"seed": seed, "res": "cw" if bad else "ok", "bad": int(bad),
            "sup": [int(r["support"][0]), int(r["support"][1])], "slack": int(r["est"].get("slack", -1))}


def read_cells(name):
    f = Path(name) if Path(name).exists() else LISTS / f"{name}.txt"
    cells = []
    for ln in f.read_text().splitlines():
        ln = ln.split("#")[0].split()
        if ln:
            cells.append((ln[0], ln[1], int(ln[2]), float(ln[3])))
    return cells


def record(out, tag, cell, seed0):
    mode, chan, ncw, snr = cell
    name = f"{mode.replace('/', '_')}__{chan.replace(':', '-').replace('+', '_')}__n{ncw}__{snr:g}"
    return Path(out) / f"{tag}__{name}__s{seed0}.json"


def run(a, cells):
    if a.arm != "padded" and getattr(sys.modules.get("native_subs"), "originals", None):
        sys.exit(f"--arm {a.arm} patches modem._sc_padded, which the native receive does not call")
    tag = a.tag or a.arm
    todo = [c for c in cells if not record(a.out, tag, c, a.seed0).exists()]
    print(f"{tag} (arm {a.arm}) seeds {a.seed0}+: {len(todo)} of {len(cells)} cells to run; {modem.__file__}", flush=True)
    tasks = [(*c, s) for c in todo for s in range(a.seed0, a.seed0 + a.trials)]
    t0 = time.time()
    with Pool(a.jobs, initializer=setup, initargs=(a.arm,)) as pool:
        it = pool.imap(one, tasks, chunksize=CHUNK)
        for c in todo:
            out = [next(it) for _ in range(a.trials)]
            record(a.out, tag, c, a.seed0).write_text(json.dumps(out))
            w0 = [o for o in out if "sup" in o and o["sup"][0] == o["sup"][1]]
            print(f"{c[0]} {c[1]} ncw {c[2]} {c[3]:g} dB: {sum(o['res'] == 'ok' for o in out)} of {len(out)}; "
                  f"support of width 0 on {len(w0)} ({sum(o['res'] != 'ok' for o in w0)} failed)  [{time.time() - t0:.0f} s]",
                  flush=True)


def compare(a, cells):
    ref, arm = a.compare
    print(f"seeds {a.seed0}+ | cell | {ref}: decoded (support of width 0, of which failed) "
          f"| {arm}: decoded (won, lost; order differs)")
    tot = [0, 0, 0, 0, 0]
    for c in cells:
        fr, fx = record(a.out, ref, c, a.seed0), record(a.out, arm, c, a.seed0)
        if not (fr.exists() and fx.exists()):
            continue
        r = {o["seed"]: o for o in json.loads(fr.read_text())}
        x = {o["seed"]: o for o in json.loads(fx.read_text())}
        w0 = [s for s, o in r.items() if "sup" in o and o["sup"][0] == o["sup"][1]]
        won = sum(x[s]["res"] == "ok" and r[s]["res"] != "ok" for s in r)
        lost = sum(x[s]["res"] != "ok" and r[s]["res"] == "ok" for s in r)
        order = sum("slack" in x[s] and "slack" in r[s] and x[s]["slack"] != r[s]["slack"] for s in r)
        ok_r, ok_x = (sum(o["res"] == "ok" for o in d.values()) for d in (r, x))
        print(f"{c[0]} {c[1]} ncw {c[2]} {c[3]:g} dB | {ok_r:3d} ({len(w0):3d}, {sum(r[s]['res'] != 'ok' for s in w0):3d}) "
              f"| {ok_x:3d} (+{won}, -{lost}; {order})")
        for i, v in enumerate((ok_r, ok_x, won, lost, order)):
            tot[i] += v
    print(f"total: {ref} {tot[0]}, {arm} {tot[1]} (+{tot[2]}, -{tot[3]}; order differs on {tot[4]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--arm", choices=ARMS, default="padded")
    ap.add_argument("--tag", help="the records' name (default: the arm)")
    ap.add_argument("--compare", nargs=2, metavar=("REF", "ARM"))
    ap.add_argument("--out", default="runs/sc_padded")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    cells = read_cells(a.cells)
    if a.compare:
        compare(a, cells)
        return
    Path(a.out).mkdir(parents=True, exist_ok=True)
    run(a, cells)


if __name__ == "__main__":
    main()
