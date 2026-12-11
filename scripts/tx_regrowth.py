"""config.tx_regrowth_db: per HF mode and bandwidth cap, how far the TX filter regrows a burst's
envelope past its clip threshold (waveform.dsp.clip_level), the --pct percentile over --seeds bursts of
random size (10: one short burst's low peak doesn't set it), rounded down; and config.tx_front_db, the
median, where a front goes (its burst's typical peak,
as the front was set from the burst's own peak before). arq.phy.full_scale sends the regrowth's level
at full scale, so the gain is known before the burst is built (streaming TX, #412), and its limiter
(waveform.dsp.limiter_gain) trims the peaks past it: at the 10th percentile rather than the most, w48
gains 0.5-0.75 dB of average power at equal PEP for distortion under -54 dB
(scripts/tx_limiter_study.py). MODES only: a mode without an entry (the dormant wide-bin toolbox
grids') goes out at its own envelope peak.

    uv run python scripts/tx_regrowth.py --write data2g/codes_data/tx_regrowth.json

Bursts are up to MAX_S on air (the shifter plans up to 12 s). Rerun whenever the clipper, TX filters
or a mode changes; tools/gen_native_tables.py exports the table.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

from data2g import codes, config, cpm, front  # noqa: E402
from data2g.arq import engine, phy  # noqa: E402
from data2g.arq.burst import Slot, TxBurst, ctl_mask, data_mask  # noqa: E402
from data2g.arq.modes import MODES, burst_seconds, is_cpm  # noqa: E402
from data2g.waveform import dsp  # noqa: E402

MAX_S = 20.0  # longest burst measured, on air
CAPS = (0, 1, 2)


def _burst(name: str, spec, n_cw: int, cap: int, rng) -> TxBurst:
    k = 2 if is_cpm(spec) else 1  # a CPM burst's control twice (ARQ_DUP), an OFDM burst's once
    pay = lambda sp: bytes(rng.integers(0, 256, codes.payload_bytes(sp), dtype=np.uint8))  # noqa: E731
    slots = [Slot(ctl_mask(0, 0, 5), i, pay(phy.ctl_spec(spec))) for i in range(k)]
    slots += [Slot(data_mask(0, i, 5), 0, pay(spec)) for i in range(n_cw - k)]
    return TxBurst(name, slots, 0, cap)


def measure(job) -> tuple:
    """(mode, cap, [peak over clip level, dB, per seed])."""
    name, cap, seeds, top = job
    config._TX_REGROWTH[name] = config._TX_FRONT[name] = [0.0] * len(CAPS)  # fronts at the clip level: never the max
    spec = MODES[name]
    level = dsp.clip_level(cpm.GRIDS[spec.grid].clip_db if is_cpm(spec) else spec.headroom)
    k = 2 if is_cpm(spec) else 1
    out = []
    for seed in range(seeds):
        rng = np.random.default_rng([seed, cap])
        n = int(rng.integers(k + 1, top + 1)) if top > k else k
        x = phy.tx_audio(_burst(name, spec, n, cap, rng))
        out.append(float(20 * np.log10(np.max(dsp.envelope(x)) / level)))
    return name, cap, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pct", type=float, default=10.0, help="percentile of the regrowths sent at full scale")
    ap.add_argument("--modes", nargs="*", help="default: every HF mode")
    ap.add_argument("--write", help="JSON path (codes_data/tx_regrowth.json)")
    a = ap.parse_args()
    if config.PROFILE != "hf":
        raise SystemExit("HF only: FM sends one fixed scale (phy.full_scale)")
    accept = dict(engine.receive_accept().max_cw)
    jobs = []
    for name in a.modes or MODES:
        spec = MODES[name]
        if is_cpm(spec):
            top = 2 + cpm.MAX_DATA
        elif name in accept:
            top = accept[name]
        else:
            continue  # no burst of it is accepted (it can't fit MAX_BURST_S)
        while top > 1 and burst_seconds(spec, top, is_cpm(spec)) > MAX_S:
            top -= 1
        for cap in CAPS if is_cpm(spec) else (0,):
            jobs.append((name, cap, a.seeds, top))
    table: dict = {}
    fronts: dict = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for name, cap, r in ex.map(measure, jobs):
            k = float(np.floor(np.percentile(r, a.pct) * 100) / 100)
            med = float(np.round(np.median(r), 2))
            table.setdefault(name, [None] * len(CAPS))[cap] = k
            fronts.setdefault(name, [None] * len(CAPS))[cap] = med
            print(f"{name:22} cap {cap}: min {min(r):+.3f} median {np.median(r):+.3f} max {max(r):+.3f} dB -> {k:.2f}",
                  flush=True)
    for t in (table, fronts):  # OFDM has no cap filter: the one value for every cap
        for name, ks in t.items():
            t[name] = [ks[0] if v is None else v for v in ks]
    if a.write:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        meta = dict(script="scripts/tx_regrowth.py", seeds=a.seeds, pct=a.pct, max_s=MAX_S, commit=commit,
                    front=front.ENABLED)
        with open(a.write, "w") as f:
            json.dump({"meta": meta, "regrowth_db": table, "front_db": fronts}, f, indent=1, sort_keys=True)
            f.write("\n")
        print("wrote", a.write)


if __name__ == "__main__":
    main()
