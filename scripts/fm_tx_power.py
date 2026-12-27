"""config.fm_tx_gain's table: per FM mode and TX path, a burst's power after the clipper, the TX filter
and (flat) the tilt, over the power before them, as a + c / seconds (the burst's active length: the
preamble and header lose less to the clipper than the data). modem.modulate_bits divides by its square
root, so the level is known before the burst is built (streaming TX, #589). Bursts of 1 codeword up to
MAX_S on air, --seeds random payloads a length; least squares over the lengths' means.

    DATA2G_PROFILE=fm uv run python -m scripts.fm_tx_power --write data2g/codes_data/fm/tx_power.json
    DATA2G_PROFILE=fm uv run python -m scripts.fm_tx_power --check    # the installed table's level error

Rerun whenever the clipper, the TX filters, the tilt or a mode changes; tools/gen_native_tables.py
exports the table.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

from data2g import codes, config, constellation, modem  # noqa: E402
from data2g.arq.modes import MODES, SELECTABLE, burst_seconds  # noqa: E402

MAX_S = 20.0  # longest burst measured, on air
LENGTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)


def measure(job) -> tuple:
    """(mode, path, codewords, active seconds, [power per seed]): power over the wanted level's."""
    name, path, n, seeds, seed0, raw = job
    spec = MODES[name]
    if raw:  # without the table: the clipper's input scale
        config._FM_TX_POWER[name] = {p: (1.0, 0.0) for p in modem.TX_PATHS}
    want = config.FM_MIC_GAIN[constellation.bits_per_symbol(constellation.load(spec.constellation))] if path == "mic" else 1.0
    out = []
    for seed in range(seed0, seed0 + seeds):
        rng = np.random.default_rng([seed, n])
        x = modem.modulate([rng.bytes(codes.payload_bytes(spec)) for _ in range(n)], spec, tx_path=path)
        x = x[modem.LEADIN_SAMPLES:len(x) - modem.LEADOUT_SAMPLES]
        out.append(float(np.mean(x**2)) / want**2)
    return name, path, n, len(x) / config.FS, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true", help="measure the installed table's bursts instead of fitting one")
    ap.add_argument("--write", help="JSON path (codes_data/fm/tx_power.json)")
    a = ap.parse_args()
    if config.PROFILE != "fm":
        raise SystemExit("FM only: DATA2G_PROFILE=fm (HF: scripts/tx_regrowth.py)")
    names = [m for m in MODES if m in SELECTABLE]
    jobs = [(m, p, n, a.seeds, a.seed0, not a.check) for m in names for p in modem.TX_PATHS for n in LENGTHS
            if n <= modem.max_codewords(MODES[m].sync_band) and (n == 1 or burst_seconds(MODES[m], n) <= MAX_S)]
    got: dict = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for name, path, _, seconds, r in ex.map(measure, jobs, chunksize=4):
            got.setdefault(name, {}).setdefault(path, []).append((seconds, r))
    table, worst = {}, 0.0
    for name in names:
        for path, rows in got[name].items():
            t = np.array([s for s, _ in rows])
            if a.check:
                p = np.ones(len(t))
            else:
                k, *_ = np.linalg.lstsq(np.stack([np.ones(len(t)), 1 / t], 1), np.array([np.mean(r) for _, r in rows]), rcond=None)
                table.setdefault(name, {})[path] = [round(float(v), 5) for v in k]
                p = k[0] + k[1] / t
            err = np.concatenate([10 * np.log10(np.array(r) / q) for (_, r), q in zip(rows, p)])
            worst = max(worst, float(np.abs(err).max()))
            print(f"{name:16} {path:4} " + ("" if a.check else f"{k[0]:.4f} {k[1]:+.4f}/s  ") +
                  f"level error {err.min():+.3f}..{err.max():+.3f} dB", flush=True)
    print(f"largest level error {worst:.3f} dB")
    if a.write and not a.check:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        meta = dict(script="scripts/fm_tx_power.py", seeds=a.seeds, seed0=a.seed0, max_s=MAX_S, commit=commit)
        with open(a.write, "w") as f:
            json.dump({"meta": meta, "power": table}, f, indent=1)
            f.write("\n")
        print("wrote", a.write)


if __name__ == "__main__":
    main()
