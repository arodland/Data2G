"""config.ACE_BB_GAIN: baseband ACE's clip gain per projection pass (modem.bb_ace_shape, #565), one scalar
per (bits a symbol, headroom): the least-squares gain of the clipped cells on the sent points, over random
w48 data symbols (no pilots). Each pass is measured with the table's gains in the passes before it.

    uv run python scripts/ace_bb_gain.py            # each entry beside the table's, and the largest difference

Changing the table changes the transmitted waveform: re-measure clip_constants.json and tx_regrowth.json,
re-freeze the format and regenerate the native tables with it.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import numpy as np  # noqa: E402

from data2g import config, constellation  # noqa: E402
from data2g.modem import bb_ace_shape  # noqa: E402
from data2g.waveform import ofdm  # noqa: E402

# one set per bits a symbol: the 64-point ones differ by up to 0.008
CONSTS = {4: "gray-qam16", 6: "c64-w48-r34", 8: "c256-w48-r58"}
SYMBOLS = 20000


def gains(m: int, headroom: float, seed: int = 0) -> list[float]:
    b = ofdm.band("w48")
    pts, dirs = constellation.load(CONSTS[m]), constellation.ace_dirs(CONSTS[m])
    i = np.random.default_rng(seed).integers(0, len(pts), (SYMBOLS, b.nc))
    X, out, project = pts[i], [], constellation.ace_project

    def recording(got, want, d):
        out.append(float(np.vdot(X, got).real / np.vdot(X, X).real))
        return project(got, want, d)

    constellation.ace_project = recording
    try:
        bb_ace_shape(X, dirs[i], b, headroom, m)
    finally:
        constellation.ace_project = project
    return out


def main():
    worst = 0.0
    for (m, h), table in config.ACE_BB_GAIN.items():
        g = gains(m, h)
        worst = max(worst, max(abs(u - v) for u, v in zip(g, table, strict=True)))
        print(f"({m}, {h}): measured {tuple(round(v, 4) for v in g)}  table {table}", flush=True)
    print(f"largest difference {worst:.4f}")


if __name__ == "__main__":
    main()
