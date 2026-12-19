"""FallbackRx (nn_rx_hook) against today's receiver, codeword by codeword, on weak bursts sent twice (the resend over a
fresh channel, combined): with NNRX_HARQ=both it must read every codeword today's receiver reads.

    NNRX_MODEL=runs/nnrx/k16_p22-f48x6-soft.pt python -m scripts.nn_rx_fallback_check --bursts 60 --workers 4
"""
import argparse
import os

from data2g import threads

threads.limit(1)
from collections import Counter  # noqa: E402
from multiprocessing import Pool  # noqa: E402

from data2g import modem  # noqa: E402
from data2g.config import SUBMODES  # noqa: E402
from scripts import nn_rx_hook as H  # noqa: E402
from scripts.nn_rx_data import Draw, burst, channel  # noqa: E402

CELLS = [("w48-qpsk-r1/2", 1.0, 1.0, 2.0), ("w48-16qam-r1/2", 7.0, 1.0, 2.0), ("w48-qpsk-r1/2", 6.0, 10.0, 3.0),
         ("n10-qpsk-r1/2", 4.0, 10.0, 3.0), ("w48-16qam-r1/3", 6.0, 2.0, 4.0)]  # mode, SNR, Doppler, delay
ARMS = [("today", None, True), ("net", "", True), ("both", "both", True), ("both, net without DD", "both", False),
        ("net's", "net", False), ("today's", "lmmse", False)]


def receive(y, mode):
    try:
        return modem.receive(y, bands=[SUBMODES[mode].sync_band])
    except modem.SyncError:
        return None


def one(i):
    mode, snr, dop, delay = CELLS[i % len(CELLS)]
    d = Draw(mode, 4, snr, dop, delay, 10.0, 5.0, "gaussian", 2)
    _, sent, x, _, _ = burst(d, 880000 + 2 * i)
    heard = [(y, receive(y, mode)) for y in (channel(x, d, 880000 + 2 * i + 1000 * k, True) for k in (0, 1))]
    out = {}
    for name, H.HARQ, H.NET_DD in ARMS:
        store, got = {}, set()
        for k, (y, r) in enumerate(heard):
            if r is None or r["spec"].name != mode or r["n_cw"] != 4:
                continue
            r = {a: b for a, b in r.items() if a != "_soft"}
            rx = (H.FallbackRx if H.HARQ else H.phy_ModemRx)(r if name == "today" else H.apply(r, y), store)
            for s, p in enumerate(sent):
                if (s, 0) in got or (s, 1) in got:
                    continue
                q = rx.decode(s, (0, 0, 0), 0, ("k", s))
                assert q is None or q == p, (name, i, s)
                if q is not None:
                    got.add((s, k))
                    rx.forget(("k", s))
        assert name == "today" or H.HARQ != "both" or {s for s, _ in got} >= {s for s, _ in out["today"]}, (name, i)
        out[name] = got
    return mode, snr, dop, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bursts", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.environ.setdefault("NNRX_MEASURE", "gnet")
    with Pool(a.workers) as pool:
        res = pool.map(one, range(a.bursts), chunksize=1)
    for k in sorted({r[:3] for r in res}):
        rows = [r[3] for r in res if r[:3] == k]
        c = {n: Counter(t for o in rows for _, t in o[n]) for n, *_ in ARMS}
        print(k, f"{4 * len(rows)} codewords, read at once + after a resend:", ", ".join(f"{n} {v[0]}+{v[1]}" for n, v in c.items()))
        if not 0 < sum(c["today"].values()) < 4 * len(rows) and k[2] < 5:
            raise SystemExit(f"{k}: nothing to compare, today's receiver reads {sum(c['today'].values())}")
    print("no codeword read today was lost with both buffers")


if __name__ == "__main__":
    main()
