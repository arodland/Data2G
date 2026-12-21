"""runs/interp.pkl and runs/maps.pkl (nn_interpret, nn_interpret_maps) -> a page: python -m scripts.nn_interpret_page"""
import base64
import json
import pickle

from scripts import nn_interpret as I

import numpy as np

from data2g import modem
from data2g.waveform import ofdm
from data2g.config import FS, NSYM, SYMS_PER_FRAME as S


def alias_hz(mode):
    """Doppler shift a band's pilots cannot tell from 0 Hz: one over the common spacing of each carrier's pilots in time."""
    nc = ofdm.band(mode.split("-")[0]).nc
    t = {k: [] for k in range(nc)}
    for f in range(24):
        P, PK, _ = modem.sc_frame_cells(nc, f)
        for p, k in zip(P, PK):
            t[int(k)].append(f * S + int(p) // nc)
    return FS / NSYM / int(np.gcd.reduce(np.concatenate([np.diff(sorted(v)) for v in t.values()])))

ARMS = ["off", "settings", "box", "profile", "lite", "full", "exact", "known"]
# recorded soundings, scripts/nn_interpret_window.py: codewords read without DD of those sent in heard bursts
AIR = [["160 m, strongest", 185, 124, 143, 133, 135], ["160 m, A", 185, 80, 80, 81, 79], ["160 m, B", 174, 53, 53, 58, 55],
       ["80 m", 103, 45, 48, 48, 47], ["160 m, C", 169, 22, 23, 25, 25], ["40 m, Iceland", 145, 21, 18, 22, 22],
       ["160 m, D", 135, 16, 16, 18, 17], ["160 m, E", 75, 9, 10, 10, 10]]


def img(a, lo, hi):
    q = np.where(np.isnan(a), 255, np.clip((a - lo) / (hi - lo), 0, 1) * 254).astype(np.uint8)
    return dict(w=a.shape[1], h=a.shape[0], d=base64.b64encode(q.tobytes()).decode())


def main():
    stats = pickle.load(open("runs/interp.pkl", "rb"))
    out = dict(cases=[], table=[], air=AIR)
    mean = {}
    for c in I.CELLS:
        rs = [r for q, _, r, _ in stats if q == c and r]
        mean[c] = {k: [100 * float(np.mean([r[k]["err"] for r in rs])), float(np.mean([r[k]["bmi"] for r in rs])),
                       100 * sum(r[k]["cw"] for r in rs) / sum(r[k]["n"] for r in rs)] for k in [*ARMS, "lite_h", "full_h"]}
        dop, delay, snr, mode, _ = I.CELLS[c]
        out["table"].append(dict(name=c, n=len(rs), doppler=dop, delay=delay, snr=snr, mode=mode, m=mean[c]))
    for q in pickle.load(open("runs/maps.pkl", "rb")):
        if q["name"] == "on air" and q["seed"] != 92:
            continue
        pw = np.nanmean(np.abs(q["h"]) ** 2)
        db = lambda a: 10 * np.log10(a / pw + 1e-9)  # noqa: E731
        case = dict(name=q["name"], mode=q["mode"], alias=round(alias_hz(q["mode"]), 2), snr=round(q["snr"], 1), doppler=q["doppler"],
                    delay=None if q["delay"] is None else q["delay"] / 8, truth=img(db(np.abs(q["h"]) ** 2).T[::-1], -20, 8),
                    err={k: img(db(np.abs(v["h"] - q["h"]) ** 2).T[::-1], -30, 3) for k, v in q["views"].items()
                         if k in ("off", "lite", "full", "exact")},
                    resp={k: img(v["resp"][::-1], 0, 1) for k, v in q["inside"].items()},
                    data={k: round(100 * v["data"]) for k, v in q["inside"].items()},
                    burst={k: [round(100 * v["err"], 2), v["cw"], v["n"]] for k, v in q["scores"].items() if isinstance(v, dict)})
        if "pdp" in q:
            t, p = q["pdp"]
            at = t[int(np.argmax(p))]
            case["pdp"] = [[round((a - at) / 8, 3), round(float(10 * np.log10(max(v / p.max(), 1e-4))), 1)] for a, v in zip(t, p) if -24 <= a - at <= 64]
            case["window"] = [(q["support"][0] - 4 - int(at)) / 8, (q["support"][1] + 4 - int(at)) / 8]
        out["cases"].append(case)
    out["cases"].sort(key=lambda c: c["name"] == "on air")  # stable: simulated cells first, recordings last
    page = open("scripts/nn_interpret_page.html").read()
    assert page.count("/*DATA*/null") == 1
    open("runs/page/index.html", "w").write(page.replace("/*DATA*/null", json.dumps(out, separators=(",", ":"))))


if __name__ == "__main__":
    main()
