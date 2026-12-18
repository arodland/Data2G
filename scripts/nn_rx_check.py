"""BMI of LMMSE vs genie soft bits on a nn_rx_data set (sanity for the generator)."""
import pickle, sys
import numpy as np
from data2g import constellation
from data2g.config import SUBMODES
from scripts.eq_floor import bmi

res = [r for r in pickle.load(open(sys.argv[1], "rb")) if not r["sync_fail"]]
for mode in sorted({r["draw"]["mode"] for r in res}):
    pts = constellation.load(SUBMODES[mode].constellation)
    bl, bg = [], []
    for r in (r for r in res if r["draw"]["mode"] == mode):
        d = r["kind"] == 0
        bits = r["bits"][d].reshape(-1)
        y = r["y"][d]
        soft = constellation.llr(y, r["h_l"][d], r["var_l"][d] + r["mse_l"][d], pts)
        h = r["h"][d]
        sg = constellation.llr(y, h, r["n0"] + r["clip_ratio"] * np.abs(h) ** 2, pts)
        bl.append(bmi(soft, bits)); bg.append(bmi(sg, bits))
    print(mode, len(bl), f"lmmse {np.mean(bl):.4f} genie {np.mean(bg):.4f}")
