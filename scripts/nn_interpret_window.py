"""Does a wider delay window give the LMMSE what the nets have? Recorded soundings' LDPC bursts, heard ones only, read
(no DD) by the receiver, by the receiver with its filters' window opened to the guard interval (NCP samples past the
window's start), and by the nets. Study code.

    python -m scripts.nn_interpret_window CALL:REC.wav ...
"""

import sys
from multiprocessing import Pool

from scripts import nn_interpret as I  # (caps the threads: first)

import numpy as np

from data2g import codes, modem, neural
from data2g.arq import phy
from data2g.config import NCP


def opened(audio, r):
    """The burst received again, the filters' window at least (start, start + NCP)."""
    with I.told(lambda a, f: f(*a[:6], (a[6][0], max(a[6][1], a[6][0] + NCP)), *a[7:])):
        q = modem.receive(audio, bands=[r["spec"].sync_band])
    return q


def one(job):
    call, wav = job
    from scripts import sounding as Z

    got, real = [], Z.Receiver.feed

    def feed(self, x):
        out = real(self, x)
        got.extend(ev for k, ev in out if k == "burst")
        return out
    Z.Receiver.feed = feed
    _, bursts = Z.sequence(call, 0)
    heard = Z.listen(Z.to_fs(*Z.read_wav(wav)))
    for ev in heard:
        Z.decode_slots(ev)
    Z.match(heard, bursts)
    rows = []
    for e, ev in zip(heard, got):
        r = ev["rx"]
        if e["n"] is None or r is None or "sc" not in r or r["spec"].name not in neural.MODES:
            continue
        tx = bursts[e["n"]]["tx"]
        bits = np.stack([codes.encode(r["spec"], s.payload, 0, phy.mask_value(s.mask_id), index=i) for i, s in enumerate(tx.slots)])
        if len(tx.slots) != r["n_cw"]:
            continue
        from scripts import nn_ladder as L
        _, base = L.receive(ev["audio"], r)
        arms = {"off": r, "window": opened(ev["audio"], r), "wide10": L.wide(r, ev["audio"], 10.0), "wide15": L.wide(r, ev["audio"], 15.0), "wide20": L.wide(r, ev["audio"], 20.0), "lite": neural.refine(r, ev["audio"], "lite"),
                "full": neural.refine(r, ev["audio"], "full")}
        row = dict(n=e["n"], mode=r["spec"].name, support=r["support"], snr=float(modem.snr_db(r["est"], r["band"])), sent=r["n_cw"])
        for k, a in arms.items():
            soft = modem.burst_soft(a)
            rx = phy.ModemRx({q: z for q, z in a.items() if q not in ("lmmse", "_soft")}, {}, 0.0)
            row[k] = (float(I.bmi(soft.ravel(), bits.ravel())), sum(rx.decode(i, s.mask_id, 0, None) == s.payload for i, s in enumerate(tx.slots)))
        rows.append(row)
    return wav, rows


if __name__ == "__main__":
    with Pool(min(12, len(sys.argv) - 1)) as p:
        tot = {k: [0, 0.0] for k in ("off", "window", "wide10", "wide15", "wide20", "lite", "full")}
        n = 0
        for wav, rows in p.imap(one, [a.split(":", 1) for a in sys.argv[1:]], chunksize=1):
            print(wav.split("/")[-1][:60], len(rows), "bursts of", sum(r["sent"] for r in rows), "codewords;", " ".join(
                f"{k} {sum(r[k][1] for r in rows)} ({np.mean([r[k][0] for r in rows] or [0]):.4f})" for k in tot), flush=True)
            for k in tot:
                tot[k][0] += sum(r[k][1] for r in rows)
                tot[k][1] += sum(r[k][0] for r in rows)
            n += len(rows)
            for r in rows:
                if r["window"][1] < r["off"][1]:
                    print("   window lost", r)
        print("total", n, "bursts", {k: (v[0], round(v[1] / max(n, 1), 4)) for k, v in tot.items()})
