"""Receiver arms on over-the-air soundings (scripts/sounding.py recordings): the same audio through the streaming
receiver per arm, headers heard and codewords decoded against the sequence's known payloads, and for w/w48 LDPC
bursts the soft bits' BMI (no DD) against the transmitted bits, which moves where a codeword count can't.

Arms: base; hw (modem.HEADER_WIENER); pdp (modem.SC_PDP); nn (nn_rx_hook's net, NNRX_MODEL), nn+hw.

    NNRX_MODEL=runs/nnrx/ceL.pt python -m scripts.sounding_arms <folder with */runs_*.csv> --out runs/snd.pkl
"""

import argparse
import csv
import os
import pickle
import subprocess
import tempfile
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

LISTENS = {"base": {}, "hw": {"HEADER_WIENER": True}, "pdp": {"SC_PDP": True}}


def _keep_audio(fn):
    """receive with the audio its result's sample positions refer to, for the net's own demodulation."""
    def f(x, *a, **kw):
        r = fn(x, *a, **kw)
        if isinstance(r, dict) and "_audio" not in r:
            r["_audio"] = x
        return r
    f._keeps = True
    return f


def bmi_of(r, tx) -> float | None:
    """BMI of r's estimate (no DD) against the burst's transmitted coded bits."""
    from data2g import codes, modem
    from data2g.arq import phy
    from scripts.eq_floor import bmi

    spec = r["spec"]
    if r["n_cw"] != len(tx.slots):
        return None
    bits = np.stack([codes.encode(spec, s.payload, 0, phy.mask_value(s.mask_id), index=i) for i, s in enumerate(tx.slots)])
    soft = r["_soft"] if "_soft" in r else modem.burst_soft(r)  # (the net's: nn_rx_hook)
    return float(bmi(np.asarray(soft).reshape(-1), bits.reshape(-1)))


def one(job):
    flac, bands, call, limit, arm = job
    from data2g import modem
    from data2g.arq.modes import MODES, is_cpm
    from scripts import nn_rx_hook as H
    from scripts import sounding as S
    from scripts.nn_rx_decode import _nat2send

    for name in ("receive", "receive_front"):
        if not getattr(getattr(modem, name), "_keeps", False):
            setattr(modem, name, _keep_audio(getattr(modem, name)))
    for k in ("HEADER_WIENER", "SC_PDP"):
        setattr(modem, k, LISTENS[arm].get(k, False))
    modes = [m for m in MODES if S.family(MODES[m]) in bands or getattr(MODES[m], "grid", None) in bands]
    _, bursts = S.sequence(call, 0, 2, modes)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        wav = f"{td}/rec.wav"
        subprocess.run(["flac", "-d", "-s", "-o", wav, "--", flac], check=True)
        x0, fs0 = S.read_wav(wav)
    heard = S.listen(S.to_fs(x0, fs0))
    for ev in heard:
        S.decode_slots(ev)
    S.match(heard, bursts)
    rows = {b["n"]: dict(mode=b["submode"], family=b["family"], sent=b["n_cw"]) for b in bursts if b["n"] < limit}
    for ev in heard:
        n = ev["n"]
        if n is None or n not in rows:
            continue
        want = [s.payload for s in bursts[n]["tx"].slots]
        ok = lambda e: sum(g == w for g, w in zip(e["payloads"], want))  # noqa: E731
        rows[n].update(heard=True, ok=ok(ev))
        r = ev["r"]
        if r is None or is_cpm(MODES[ev["submode"]]) or ev["submode"] not in H.MODES or "_audio" not in r:
            continue
        rows[n]["bmi"] = bmi_of(r, bursts[n]["tx"])
        rows[n]["snr"] = float(modem.snr_db(r["est"], r["band"]))
        rows[n]["spread"] = float(r["est"]["filter_spread_hz"])
        rows[n]["support"] = int(r["support"][1] - r["support"][0])
        if arm == "pdp":
            continue
        rows[n]["replay"] = float(np.max(np.abs(_nat2send(H.grid_inputs(r, r["_audio"])["y"], r)
                                                - modem.data_symbols(r["raw"]))) / np.mean(np.abs(r["raw"])))
        rn = H.apply(r, r["_audio"])
        e2 = dict(ev, r=rn)
        S.decode_slots(e2)
        rows[n].update(nn_ok=ok(e2), nn_bmi=bmi_of(rn, bursts[n]["tx"]))
    return Path(flac).name, arm, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--call", default="OE1EKG")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--first", type=int, default=0, help="only this many recordings")
    a = ap.parse_args()
    jobs = []
    for t in sorted(Path(a.folder).glob("*/runs_*.csv")):
        for row in csv.DictReader(open(t), delimiter=";"):
            bands = row["sequence"].split("--bands ")[1].split(" (")[0].split()
            got, sent = map(int, row["bursts_counted"].split("/"))
            # "41/62": corrupted from burst 41 on; "45/48": three bursts past the recording's end (lost anyway)
            limit = got if "corrupted" in row["notes"] else sent
            jobs.append((str(t.parent / row["file"]), bands, a.call, limit))
    jobs = jobs[:a.first] if a.first else jobs
    with Pool(a.workers, maxtasksperchild=4) as pool:
        res = pool.map(one, [(*j, arm) for j in jobs for arm in LISTENS], chunksize=1)
    with open(a.out, "wb") as fh:
        pickle.dump(res, fh)
    for arm in LISTENS:
        rs = [r for _, k, rows in res if k == arm for r in rows.values()]
        line = f"{arm}: heard {sum(r.get('heard', False) for r in rs)}, codewords {sum(r.get('ok', 0) for r in rs)}"
        if arm != "pdp":
            line += f", with the net {sum(r.get('nn_ok', r.get('ok', 0)) for r in rs)}"
            line += f"; worst replay error {max((r.get('replay', 0) for r in rs), default=0):.1e}"
        print(line + f" of {sum(r['sent'] for r in rs)} sent", flush=True)


if __name__ == "__main__":
    main()
