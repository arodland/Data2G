"""config.FM_TX_POWER: per band and clip headroom that FM's ordinary bursts use, their power after the clipper and the TX filter against their
length, fitted over every mode and burst length (issue #589). Run again when a mode, the clipper or the TX filter changes.

    DATA2G_PROFILE=fm python -m scripts.fm_tx_power [--check]    # --check: the installed table's errors
"""

from data2g import threads

threads.limit(1)

import argparse  # noqa: E402

import numpy as np  # noqa: E402

from data2g import codes, config, modem  # noqa: E402
from data2g.arq.modes import MODES, SELECTABLE, burst_seconds, is_movable  # noqa: E402

LENGTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    got: dict = {}
    for name in sorted(SELECTABLE):
        s = MODES[name]
        if is_movable(s):
            continue
        key = s.band, float(s.headroom)
        if not a.check:
            config.FM_TX_POWER[key] = (1.0, 0.0)
        for n in LENGTHS:
            if n > modem.max_codewords(s.sync_band) or n > 1 and burst_seconds(s, n) > 13:
                continue
            for seed in range(a.seeds):
                rng = np.random.default_rng([seed, n])
                x = modem.modulate([rng.bytes(codes.payload_bytes(s)) for _ in range(n)], s)
                x = x[modem.LEADIN_SAMPLES:len(x) - modem.LEADOUT_SAMPLES]
                got.setdefault(key, []).append((len(x) / config.FS, float(np.mean(x**2))))
    for key, rows in got.items():
        t, p = np.array(rows).T
        k = (1.0, 0.0) if a.check else np.linalg.lstsq(np.stack([np.ones(len(t)), 1 / t], 1), p, rcond=None)[0]
        err = 10 * np.log10(p / (k[0] + k[1] / t))
        print(f"{key}: ({k[0]:.5f}, {k[1]:.5f}), off by {err.min():+.3f}..{err.max():+.3f} dB over {len(t)} bursts")


if __name__ == "__main__":
    main()
