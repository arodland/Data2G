"""config.ace_gain: ACE's clip gain per mode, projection pass and carrier (modem.ace_projector), the
mean of the per-burst estimate over --seeds long bursts (8+ frames, up to MAX_S on air). With it each
symbol's projection reads only that symbol, so ACE bursts stream (streaming TX, #412).

Measured in --rounds rounds: a pass's estimate depends on the gain the passes before it used, so each
round measures with the previous round's table in use.

    uv run python scripts/ace_gain.py --write data2g/codes_data/ace_gain.json

Rerun whenever the clipper, the ACE setting of a mode or its constellation changes.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import textwrap  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

from data2g import codes, config, modem  # noqa: E402
from data2g.arq import engine, phy  # noqa: E402
from data2g.arq.burst import Slot, TxBurst, ctl_mask, data_mask  # noqa: E402
from data2g.arq.modes import MODES, burst_seconds  # noqa: E402

MAX_S = 20.0
MIN_FRAMES = 8  # a long burst: short ones estimate from few cells and clip a little differently (header share)
REC: list = []


def _recording_projector():
    """modem.ace_projector, recording each pass's per-burst estimate whatever gain it uses."""
    src = textwrap.dedent(inspect.getsource(modem.ace_projector))
    line = "        calls[0] += 1\n"
    assert line in src
    src = src.replace(line, line + "        REC.append(np.sum(X.conj() * got, axis=0).real / np.sum(np.abs(X) ** 2, axis=0))\n")
    ns = dict(vars(modem))
    ns["REC"] = REC
    exec(src, ns)
    return ns["ace_projector"]


def measure(job) -> tuple:
    """(mode, [per pass: mean gain per carrier])."""
    name, seeds, lo, hi, table = job
    config._ACE_GAIN.clear()
    config._ACE_GAIN.update(table)
    modem.ace_projector = _recording_projector()
    spec = MODES[name]
    sums: list = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(lo, hi + 1))
        pay = lambda: bytes(rng.integers(0, 256, codes.payload_bytes(spec), dtype=np.uint8))  # noqa: E731
        REC.clear()
        phy.tx_audio(TxBurst(name, [Slot(ctl_mask(0, 0, 5), 0, pay())] +
                             [Slot(data_mask(0, i, 5), 0, pay()) for i in range(n - 1)], 0))
        if not sums:
            sums = [np.zeros_like(g) for g in REC]
        for s, g in zip(sums, REC):
            s += g
    return name, [(s / seeds).tolist() for s in sums]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--write", help="JSON path (codes_data/ace_gain.json)")
    a = ap.parse_args()
    if config.PROFILE != "hf":
        raise SystemExit("HF only")
    accept = dict(engine.receive_accept().max_cw)
    names = [n for n, s in MODES.items() if getattr(s, "ace", ()) and n in accept]
    jobs = []
    for name in names:
        spec = MODES[name]
        lo = -(-MIN_FRAMES // spec.frames_per_cw)
        hi = accept[name]
        while hi > lo and burst_seconds(spec, hi) > MAX_S:
            hi -= 1
        jobs.append((name, lo, hi))
    table: dict = {}
    for r in range(a.rounds):
        with ProcessPoolExecutor(a.workers) as ex:
            got = list(ex.map(measure, [(n, a.seeds, lo, hi, table) for n, lo, hi in jobs]))
        new = {}
        for name, g in got:
            spec = MODES[name]
            new[name] = dict(headroom=float(spec.headroom), overshoot=[float(v) for v in modem.ofdm.band(spec.band).spec.clip_overshoot],
                             closing=[float(v) for v in spec.ace], g=[[round(v, 6) for v in p] for p in g])
            if name in table:
                d = max(abs(u - v) for p, q in zip(g, table[name]["g"]) for u, v in zip(p, q))
                print(f"round {r} {name}: largest change from the last round {d:.5f}", flush=True)
            else:
                print(f"round {r} {name}: passes {len(g)}, gain {min(min(p) for p in g):.3f}..{max(max(p) for p in g):.3f}",
                      flush=True)
        table = new
    if a.write:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        meta = dict(script="scripts/ace_gain.py", seeds=a.seeds, rounds=a.rounds, min_frames=MIN_FRAMES, max_s=MAX_S,
                    commit=commit)
        with open(a.write, "w") as f:
            json.dump({"meta": meta, "gain": table}, f, indent=1, sort_keys=True)
            f.write("\n")
        print("wrote", a.write)


if __name__ == "__main__":
    main()
