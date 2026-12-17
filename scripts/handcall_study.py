"""The Hand call (data2g.handcall, #504) as shipped: its reach through the
streaming receiver, against the record burst it replaces, and its false calls.

    python tools/with_native.py scripts/handcall_study.py reach --out runs/handcall_reach.csv
    python tools/with_native.py scripts/handcall_study.py reach --severe --out runs/handcall_severe.csv
    python tools/with_native.py scripts/handcall_study.py false --hours 100

`reach`: each form (handcall.FORMS) after 2 s of noise through receiver.Receiver
fed 0.1 s at a time, as tx_audio sends it (500 Hz filter). A trial fails unless
the payload comes back. `rec`, `rec-dup`: an fsk16r25-r1/3 burst of a control
codeword (sent twice, `-dup`) and one data codeword, random payloads, offline
(receiver.receive_any): both decoded. Trial k has the same seed, CFO (+-50 Hz)
and start at every SNR and in every arm, 10 ppm; SNR is average power in 2500 Hz.
`--severe`: hfchannel.ITU_PRESETS instead, and `hand`, the answer: one Hand in
channel 0, landing within 0.2 s and 3 Hz of its slot (hand.decode_window).

`false`: hours of white noise, and of fsk16r25 / fsk8r50 / fsk8w50 / fsk32r62
bursts back to back at 10 dB, through the same receiver: call headers read,
payloads whose CRC passed, and those handcall.unpack took.

Found (2026-12-16, with front.read_floor_head, native): reach in docs/hand-burst.md
("Hand calls"); false, seeds 504000+, 100 h of noise and 102 h of bursts: no call
header read at all (nor in 400 h and 406 h with the read before it).
"""

from data2g import threads

threads.limit(1)

import argparse  # noqa: E402
import csv  # noqa: E402
from collections import defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import data2g  # noqa: E402
from data2g import codes, cpm, hand, handcall, hfchannel, modem, receiver  # noqa: E402
from data2g.arq import phy as PHY  # noqa: E402
from data2g.arq.burst import Slot, TxBurst, ctl_mask, data_mask  # noqa: E402
from data2g.config import FS  # noqa: E402

SEED = 14000  # #504's offline study's, 300 trials
CHANS = {"awgn": range(-20, -7), "mpg": range(-17, 5), "mpp": range(-18, 0), "mpd": range(-18, 0)}
SEVERE = {c: range(-18, 16) for c in hfchannel.ITU_PRESETS}
REC = "fsk16r25-r1/3"
BLOCK = FS // 10
LEAD = 2 * FS


def stream(y: np.ndarray, rcv=None):
    rcv = rcv or receiver.Receiver(modem.Accept.of(None), cpm_grids=tuple(cpm.GRIDS))
    rcv.calls = True
    for i in range(0, len(y), BLOCK):
        yield from rcv.feed(y[i:i + BLOCK])


def rand(spec, rng) -> bytes:
    return bytes(rng.integers(0, 256, codes.payload_bytes(spec), dtype=np.uint8))


def record(mode: str, dup: bool, rng) -> TxBurst:
    spec = cpm.SPECS[mode]
    ctl = rand(cpm.CTL[spec.grid], rng)
    return TxBurst(mode, [Slot(ctl_mask(0, 0, 5), rv, ctl) for rv in range(1 + dup)]
                   + [Slot(data_mask(0, 1, 5), 0, rand(spec, rng))], 1, 0)


def trial(a):
    chan, snr, k = a
    rng = np.random.default_rng(SEED + k)
    cfo, lead = float(rng.uniform(-50, 50)), LEAD + int(rng.integers(0, 320))

    fading = hfchannel.ITU_PRESETS.get(chan, None if chan == "awgn" else chan)

    def rx(x, cfo=cfo, lead=lead):
        x = np.concatenate([np.zeros(lead), x / np.sqrt(np.mean(x ** 2)), np.zeros(FS)])
        return hfchannel.apply_channel(x, snr, cfo, 10.0, fading, seed=SEED * 7 + 2 * k)

    payload = int(rng.integers(0, 2 ** 63))
    out = {}
    for form in handcall.FORMS:
        got = [e["call"] for kind, e in stream(rx(handcall.tx_audio(payload, form))) if kind == "burst" and "call" in e["header"]]
        out[form + "-head"] = int(bool(got))
        out[form] = int(any(c is not None and c["payload"] == payload for c in got))
    for dup in (False, True):
        b = record(REC, dup, rng)
        r = receiver.receive_any(rx(PHY.tx_audio(b)), lead=LEAD + FS // 2, cpm_grids=("c16r25",))
        ok = False
        if r is not None and r["spec"].name == REC and r["n_cw"] == 2 + dup:
            m = PHY.ModemRx(r, {}, float("inf"))
            ctl = b.slots[0]
            ok = (m.decode(1 + dup, b.slots[-1].mask_id, 0, None) == b.slots[-1].payload
                  and (m.decode(0, ctl.mask_id, 0, None) == ctl.payload
                       or dup and m.decode_pair(0, ctl.mask_id) == ctl.payload))
        out["rec" + "-dup" * dup] = int(bool(ok))
    if chan in SEVERE:
        y = rx(hand.tx_audio(90, payload, 0, 0.0), float(rng.uniform(-3, 3)), FS + int(rng.integers(-FS // 5, FS // 5)))
        out["hand"] = int(any(d["payload"] == payload for d in hand.decode_window(y, 90, [0], FS)))
    return chan, snr, out


def crossing(p: dict, target: float) -> float:
    s = sorted(p)
    for lo, hi in reversed(list(zip(s, s[1:]))):
        if p[lo] >= target > p[hi]:
            return lo + (p[lo] - target) / (p[lo] - p[hi])
    return float("nan")  # never, or failing less than that at the lowest SNR


def reach(a):
    acc, chans = defaultdict(list), SEVERE if a.severe else CHANS
    jobs = [(c, s, k) for c, snrs in chans.items() for s in snrs for k in range(a.trials)]
    with Pool(a.jobs) as pool:
        for c, s, out in pool.imap_unordered(trial, jobs, 4):
            for arm, v in out.items():
                acc[arm, c, s].append(v)
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("arm", "channel", "snr", "trials", "fail"))
            w.writerows((*key, len(v), 1 - np.mean(v)) for key, v in sorted(acc.items()))
    for target in (0.5, 0.1):
        print(f"{target:.0%} failure, dB: {' / '.join(chans)}")
        for arm in sorted({key[0] for key in acc}):
            print(f"  {arm:12s}", " / ".join(f"{crossing({s: 1 - np.mean(acc[arm, c, s]) for s in snrs}, target):.1f}"
                                             for c, snrs in chans.items()))
    print("least failure at any SNR:")
    for arm in sorted({key[0] for key in acc}):
        print(f"  {arm:12s}", " / ".join(f"{min(1 - np.mean(acc[arm, c, s]) for s in snrs):.2f}" for c, snrs in chans.items()))


def false_source(a):
    kind, seconds, seed = a
    rng = np.random.default_rng(seed)
    n = np.zeros(4, int)  # seconds, headers, CRC passes, calls
    rcv = receiver.Receiver(modem.Accept.of(None), cpm_grids=tuple(cpm.GRIDS))
    while n[0] < seconds:
        if kind == "noise":
            y = np.zeros(60 * FS)
        else:
            xs = [PHY.tx_audio(record(str(rng.choice([m for m in cpm.SPECS])), bool(rng.integers(2)), rng)) for _ in range(4)]
            y = np.concatenate(xs)
        y = hfchannel.awgn(y, 10.0, seed=int(rng.integers(2 ** 31)), s_power=1.0)
        for k, e in stream(y, rcv):
            if k == "burst" and "call" in e["header"]:
                n[1] += 1
                if e["call"] is not None:
                    n[2] += 1
                    n[3] += handcall.unpack(e["call"]["payload"]) is not None
        n[0] += len(y) // FS
    return kind, n


def false(a):
    per = 1800
    jobs = [(kind, per, 504000 + i) for kind in ("noise", "bursts") for i in range(int(a.hours * 3600 / per))]
    tot = defaultdict(lambda: np.zeros(4, int))
    with Pool(a.jobs) as pool:
        for kind, n in pool.imap_unordered(false_source, jobs):
            tot[kind] += n
    for kind, n in tot.items():
        print(f"{kind}: {n[0] / 3600:.1f} h, {n[1]} call headers, {n[2]} CRC passes, {n[3]} calls")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("reach", "false"))
    ap.add_argument("--severe", action="store_true", help="reach: the ITU severe presets")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--hours", type=float, default=100.0)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out")
    a = ap.parse_args()
    print(data2g.__file__, flush=True)
    dict(reach=reach, false=false)[a.what](a)


if __name__ == "__main__":
    main()
