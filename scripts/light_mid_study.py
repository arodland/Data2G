"""The c32r62 mid-block lock (#598, receiver.Receiver._find_light_mid) through the native streaming Receiver, sense on
as the ARQ engine sets it. An arm is a tree and its native build: run it from each (master 086bab1 has no mid-block
lock); the same seeds give every arm the same audio.

  valid  real fsk32r62 bursts after PRE_S of noise, at --snr: missed (no header, or
         another's), lost (missed, or a codeword not decoded), and of those locked, how many by the mid block
  false  streams with no c32r62 burst in them (noise, OFDM bursts, the other CPM grids', carriers and CW): c32r62
         locks, and the real bursts received

    python -m scripts.light_mid_study valid --channel mpg --mode fsk32r62-r1/3
    python -m scripts.light_mid_study false --kind ofdm
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, "native/build/python")
import data2g_native as N  # noqa: E402

from data2g import codes, cpm, cwid, front, hfchannel  # noqa: E402
from data2g.arq import phy as PHY  # noqa: E402
from data2g.arq.burst import Slot, TxBurst, ctl_mask, data_mask  # noqa: E402
from data2g.arq.engine import receive_accept  # noqa: E402
from data2g.arq.modes import MODES, ctl_spec, is_cpm  # noqa: E402
from data2g.config import FS  # noqa: E402

PRE_S = 12.0  # noise ahead of a burst: the sense gate's floor needs 5 s
FEED = FS // 50  # the sound card's 20 ms
STREAM_S = 300.0  # a false stream


def burst(mode, n_data, dup, rng):
    s, pl = MODES[mode], lambda sp: rng.bytes(codes.payload_bytes(sp))
    if not is_cpm(s):
        return TxBurst(mode, [Slot(data_mask(1, i, 7), 0, pl(s)) for i in range(n_data)], 0, 2)
    c = Slot(ctl_mask(1, 0, 7), 0, pl(ctl_spec(s)))
    k = 1 + dup
    slots = [c, Slot(c.mask_id, 1, c.payload)][:k] + [Slot(data_mask(1, i, 7), 0, pl(s)) for i in range(k, k + n_data)]
    return TxBurst(mode, slots, 0, 2)


def events(y):
    r = N.receiver.Receiver(receive_accept(), list(cpm.GRIDS), True)
    r.sense = True
    out = []
    for i in range(0, len(y), FEED):
        out += r.feed(y[i:i + FEED])
    return out


def valid(a):
    mode, channel, snr, n_data, dup, seed = a
    rng = np.random.default_rng(seed)
    b = burst(mode, n_data, dup, rng)
    lead = int((PRE_S + rng.uniform(0, 0.5)) * FS)
    tx = PHY.tx_audio(b)
    y = hfchannel.apply_channel(np.concatenate([np.zeros(lead), tx, np.zeros(2 * FS)]), snr_db=snr, ppm=10, seed=seed,
                                freq_offset_hz=float(rng.uniform(-50, 50)), fading_window_s=32.0,
                                fading_preset=None if channel == "awgn" else channel)
    at = lead + front.ofdm_samples()
    for kind, e in events(y):
        h = e if kind == "header" else e["header"]
        if kind != "burst" or h.get("family") != "cpm" or str(getattr(h["spec"], "name", h["spec"])) != mode:
            continue
        if h["n_data"] != n_data or abs(h["start"] - at) > 128:
            continue
        r = dict(e["rx"])
        r["spec"] = MODES[mode]
        rx = PHY.ModemRx(r, {})
        ok = all(rx.decode(i, s.mask_id, s.rv, None) == s.payload for i, s in enumerate(b.slots)
                 if not (dup and i == 1))  # (the control's second copy combines into slot 0's decode)
        return (0 if ok else 1), h["copies"] == 2
    return 2, False


def false(a):
    kind, seed = a
    rng = np.random.default_rng(seed)
    x, t, sent = np.zeros(int(STREAM_S * FS)), int(PRE_S * FS), []
    names = [m for m, s in MODES.items() if is_cpm(s) == (kind == "cpm") and getattr(s, "grid", "") not in front.LIGHT_GRIDS]
    while kind != "noise" and t < len(x) - 40 * FS:
        if kind == "qrm":  # a carrier, or CW, anywhere in the passband
            if rng.random() < 0.5:
                y = np.sin(2 * np.pi * rng.uniform(400, 2600) * np.arange(int(rng.uniform(1, 12) * FS)) / FS)
            else:
                y = cwid.audio("K2XYZ/P DE W1AW", freq=float(rng.uniform(500, 2400)))
        else:
            m = names[rng.integers(len(names))]
            y = PHY.tx_audio(burst(m, int(rng.integers(1, 9)), bool(is_cpm(MODES[m]) and rng.random() < 0.5), rng))
            sent.append((m, t))
        y = y[:len(x) - t]
        x[t:t + len(y)] += y / np.sqrt(np.mean(y ** 2))
        t += len(y) + int(rng.uniform(0.3, 5) * FS)
    snr = float(rng.choice([-10, -4, 2, 8, 20]))
    chan = [None, "mpg", "mpp", "mpd"][rng.integers(4)]
    if kind == "noise":
        y = rng.normal(0, 0.1, len(x))
    else:
        y = hfchannel.apply_channel(x, snr_db=snr, ppm=10, seed=seed, freq_offset_hz=float(rng.uniform(-50, 50)),
                                    fading_window_s=STREAM_S, fading_preset=chan)
    bad = got = 0
    for k, e in events(y):
        if k != "header":
            continue
        m = str(getattr(e["spec"], "name", e["spec"]))
        bad += "32r62" in m
        got += any(m == n and abs((e.get("head") or e["start"]) - s) < FS for n, s in sent)
    return bad, got, len(sent)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("valid", "false"))
    ap.add_argument("--channel", default="mpg")
    ap.add_argument("--mode", default="fsk32r62-r1/3")
    ap.add_argument("--snr", type=float, nargs="+", default=[0.0], help="average-power SNR, dB in 2500 Hz")
    ap.add_argument("--n-data", type=int, default=1)
    ap.add_argument("--dup", action="store_true")
    ap.add_argument("--kind", default="noise", choices=("noise", "ofdm", "cpm", "qrm"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    with Pool(a.jobs, initializer=N.set_threads, initargs=(1,)) as p:  # (else each worker starts its own pool)
        if a.what == "false":
            r = np.array(p.map(false, [(a.kind, a.seed0 + k) for k in range(a.n)], chunksize=1))
            print(f"{a.kind}: {a.n * STREAM_S / 3600:.1f} h, c32r62 locks {r[:, 0].sum()}, "
                  f"bursts headed {r[:, 1].sum()} of {r[:, 2].sum()}", flush=True)
            return
        for snr in a.snr:
            r = np.array(p.map(valid, [(a.mode, a.channel, snr, a.n_data, a.dup, a.seed0 + k) for k in range(a.n)], chunksize=4))
            print(f"{a.mode} {a.channel} {snr:+.1f} dB x{a.n_data}{' dup' if a.dup else ''}: missed "
                  f"{np.sum(r[:, 0] == 2)} lost {np.sum(r[:, 0] > 0)} of {a.n}, both copies {int(r[:, 1].sum())}", flush=True)


if __name__ == "__main__":
    main()
