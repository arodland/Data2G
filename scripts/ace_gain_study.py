"""The ACE gain table (config.ace_gain, scripts/ace_gain.py) against the per-burst estimate it replaces:
ace_study.py's PEP-fair measure at each ACE mode's production clip setting, both arms. Per arm: the clip
constants (PAPR, peak, SDR, gain) and the 1% codeword-failure threshold on AWGN and MPD.

    PYTHONPATH=scripts uv run --no-sync python -m scripts.ace_gain_study --out runs/ace_gain_study.csv
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import csv  # noqa: E402
import time  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import torch  # noqa: E402
from clip_constants import measure  # noqa: E402
from thresholds import Sim, threshold  # noqa: E402

import numpy as np  # noqa: E402

from data2g import codes, config  # noqa: E402
from data2g.arq import phy  # noqa: E402
from data2g.arq.burst import Slot, TxBurst, ctl_mask, data_mask  # noqa: E402
from data2g.config import CLIP_OVERSHOOT, SUBMODES  # noqa: E402
from data2g.waveform import dsp  # noqa: E402

BURST_FRAMES = 16  # ace_study.py's
PEAK_BURSTS = 40


def mean_peak_db(spec) -> float:
    """Mean envelope peak over active RMS (dB) of PEAK_BURSTS production bursts (phy.tx_audio, this arm's ACE
    gain): clip_constants.measure's synthetic spec has no table, so its own PAPR is the same in both arms."""
    n_cw = max(1, BURST_FRAMES // spec.frames_per_cw)
    out = []
    for seed in range(PEAK_BURSTS):
        rng = np.random.default_rng(seed)
        pay = lambda: bytes(rng.integers(0, 256, codes.payload_bytes(spec), dtype=np.uint8))  # noqa: E731
        x = phy.tx_audio(TxBurst(spec.name, [Slot(ctl_mask(0, 0, 5), 0, pay())] +
                                 [Slot(data_mask(0, i, 5), 0, pay()) for i in range(n_cw - 1)], 0, front=False))
        out.append(10 * np.log10(np.max(dsp.envelope(x)) ** 2 / 2 / dsp.active_power(x)))
    return float(np.mean(out))


def job(args):
    """ace_study.job at the mode's production setting (its own headroom and closing), one arm."""
    name, arm, channels, starts = args
    torch.set_num_threads(1)
    if arm == "estimate":
        config._ACE_GAIN.clear()  # every pass estimates its gain from its own burst, as before the table
    spec = SUBMODES[name]
    hr = spec.headroom
    c = measure(spec.band, hr, CLIP_OVERSHOOT, "cpu", const=spec.constellation, ace=spec.ace)
    (g1, _, _, _), (g8, sdr, papr, peak) = c[1], c[8]
    n_cw = max(1, BURST_FRAMES // spec.frames_per_cw)
    peak_np = mean_peak_db(spec)
    sim = Sim(spec, "cpu", n_cw, batch=max(8, 256 // n_cw), clip_setting=(hr, CLIP_OVERSHOOT, spec.ace),
              clip_consts=({1: g1}, g8, 10 ** (-sdr / 10)))
    rows = []
    for chan in channels:
        t0 = time.time()
        thr = threshold(sim, chan, round(starts[chan] * 4) / 4, verbose=False)
        rows.append([spec.band, hr, f"{name}/{arm}", chan, thr, f"{papr:.2f}", f"{peak:.2f}", f"{sdr:.2f}", f"{g8:.3f}",
                     f"{g1:.3f}", f"{peak_np:.3f}", f"{time.time() - t0:.0f}"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs="+", default=[n for n, s in SUBMODES.items() if s.ace])
    ap.add_argument("--channels", nargs="+", default=["awgn", "mpd"])
    ap.add_argument("--ladder", default="runs/ladder_10pct.csv")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    p10 = {r["name"]: r for r in csv.DictReader(open(a.ladder))}
    todo = []
    for name in a.names:
        starts = {c: (float(p10[name][c]) if p10[name][c] not in ("", "nan") else 23.5) + 1.5 for c in a.channels}
        for arm in ("table", "estimate"):
            todo.append((name, arm, a.channels, starts))
    with open(a.out, "w", newline="") as f, Pool(a.jobs) as pool:
        w = csv.writer(f)
        w.writerow(["band", "headroom", "submode", "channel", "threshold_db", "papr_db", "peak_db", "sdr_db", "gain",
                    "gain_1f", "peak_burst_db", "secs"])
        for rows in pool.imap_unordered(job, todo):
            w.writerows(rows)
            f.flush()
            for r in rows:
                print(" ".join(map(str, r)), flush=True)


if __name__ == "__main__":
    main()
