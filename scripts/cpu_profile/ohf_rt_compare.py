"""Real time (ohf_realtime.py) against simulated time (ohf_trials.py), per point.

    python scripts/cpu_profile/ohf_rt_compare.py <real-time out dir> <simulated out dir>

For each run: B/min by both clocks, the turnarounds on the air (one station's audio ending to the other's starting, from
air.npz, 0.1 s steps), noise dropouts. For each point: the middle 3 of 5 of both, their ratio, and each side's spread."""
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np


def turns(f, peak=0.42):
    z = np.load(f)
    n = min(len(z["a_tx"]), len(z["b_tx"]))
    a, b = (z[k][:n, 0] > 0.02 * peak for k in ("a_tx", "b_tx"))
    out = {"ab": [], "ba": [], "aa": []}
    last = None  # (station, when it stopped)
    for i in range(1, n):
        for k, x in (("a", a), ("b", b)):
            if x[i] and not x[i - 1] and last:
                out.setdefault(last[0] + k, []).append((i - last[1]) / 10 + 0.1)  # a 0.1 s block with any audio is "on": both edges eat into the gap
            if x[i - 1] and not x[i]:
                last = (k, i)
    return {k: (round(float(np.median(v)), 2), round(float(np.mean(v)), 2), len(v)) for k, v in out.items() if v}


def main():
    real, sim = Path(sys.argv[1]), Path(sys.argv[2])
    mid = lambda v: st.mean(sorted(v)[1:-1]) if len(v) == 5 else st.mean(v)  # noqa: E731
    for d in sorted(real.glob("*dB_*B*")):
        chan, snr = re.match(r"(\w+?)_(-?\d+)dB", d.name).groups()
        rs = {int(f.parent.name[4:]): json.loads(f.read_text()) for f in d.glob("seed*/result.json")}
        ss = {int(f.stem.split("_s")[1]): json.loads(f.read_text())[0] for f in sim.glob(f"{chan}_{snr}_s*.json")}
        for s, r in sorted(rs.items()):
            tx = r.get("seconds_tx")
            print(f"  {d.name} seed {s}: {r['phase']} {r.get('bpm', 0):.0f} B/min" + (f" ({60 * int(re.search(r'(\d+)B', d.name)[1]) / tx:.0f} to A's last ACK, +{tx - r['seconds']:.1f} s)" if tx else "")
                  + f", connect {r.get('t_connect', 0):.1f} s, turns {turns(d / f'seed{s}' / 'air.npz')}, bursts {r['levels']['a']['bursts']}, noise {r['levels']['b_rx']['noise_rms_ratio']:.3f}, gaps {r['levels']['a_rx']['gaps']}+{r['levels']['b_rx']['gaps']} of {r['levels']['a_rx']['blocks']}, slips {r.get('slips')}, path {r.get('path_delay_ms')}")
        rv, sv = [r["bpm"] for r in rs.values() if r["phase"] == "done"], [s["actual_goodput_bps"] * 7.5 for s in ss.values() if s["completed"]]
        if rv and sv:
            print(f"{chan} {snr}: real {mid(rv):.0f} ({min(rv):.0f}..{max(rv):.0f}, {len(rv)}/{len(rs)}), simulated {mid(sv):.0f} ({min(sv):.0f}..{max(sv):.0f}, {len(sv)}/{len(ss)}), real/simulated {mid(rv) / mid(sv):.3f}")
        else:
            print(f"{chan} {snr}: real {len(rv)}/{len(rs)} completed, simulated {len(sv)}/{len(ss)}")


if __name__ == "__main__":
    main()
