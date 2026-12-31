"""open-hf-2800 (another HF modem) at the speed sweep's 2300 points, for docs/speedtests: its own bench's two real link
engines in virtual time, over the sweep's channels, sizes, latency and time limit, by trials.py's seed rule.

    git clone <open-hf-2800> ohf && cd ohf && git checkout fe174cd && git apply <Data2G>/scripts/cpu_profile/ohf_bench.patch
    cd native && cargo build --release --locked -p ohf-bench --bin ohf-scorecard
    OHF_REAL_RX=1 python scripts/cpu_profile/ohf_trials.py ohf/native/target/release/ohf-scorecard runs/ohf-speed/real [jobs] [regex on "chan snr"]

The patch is against its source (MIT License, Copyright (c) 2026 Jason Milldrum, NT7S), whose lines it quotes. It adds the 30 points and --seed to its bench, and:
  OHF_REAL_RX=1  each burst is sent as the modem's own 48 kHz audio with its absolute peak at full scale (speedtest.py's
                 rule; its bench uses the 99.9% peak, ~1 dB kinder), and its streaming detector has to find it in noise
                 (its bench hands the receiver the burst cut out).
  OHF_NARROW=1   its 500 Hz sessions, at the 2300 points.
  OHF_BW=500     its 500 Hz sessions, at the 500 points and their message sizes (this script's setting).
  OHF_PAPR=1     each burst's peak-to-average and detections on stderr.
Unlike speedtest.py: Watterson fading by its own generator (same paths, delays and spreads, other draws); the clock
stops when the receiver holds the file (ours: when the sender has it all acked); no noise is heard between bursts, and no
listen-before-transmit. One JSON scorecard per run (kept: a
stopped sweep resumes), then a report per point as speed_sweep.sh names them, ending in make_charts.py's lists. A point
none of whose first 5 seeds completes stops there (trials.py: 10); it is listed with the mean rate so far of the runs
that connected and reached the limit, as [snr, B/min, 0, note]."""
import contextlib
import io
import json
import os
import re
import statistics
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trials  # noqa: E402

BIN, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
JOBS = int(sys.argv[3]) if len(sys.argv) > 3 else 4
FILTER = sys.argv[4] if len(sys.argv) > 4 else "."
LIMIT_S, HOPELESS = 3600.0, 5
BW = os.environ.get("OHF_BW", "2300")
POINTS = [(c, s) for s in range(-5, 41, 5) for c in ("awgn", "mpg", "mpp") if re.search(FILTER, f"{c} {s}")]


def one(chan, snr, seed):
    f = OUT / f"{chan}_{snr}_s{seed}.json"
    if not f.exists():
        tmp = f.with_suffix(".partial")
        subprocess.run([BIN, "sim", f"--scenario=data2g_{BW}_{chan}_{snr}db", f"--seed={seed}", "--json-out", tmp], check=True,
                       stdout=subprocess.DEVNULL, env=dict(os.environ, RAYON_NUM_THREADS="1"))
        os.replace(tmp, f)
    r = json.loads(f.read_text())[0]
    assert r["sha256_ok"] or not r["completed"]
    if r["completed"]:
        bps = r["actual_goodput_bps"]
        return dict(phase="done", seconds=r["transfer_time_sec"], bps=bps, bpm=bps * 60 / 8)
    return dict(phase="bulk" if r["connected"] else "connect", t=r["total_qso_time_sec"], bpm=r["actual_goodput_bps"] * 60 / 8)


def need(res):
    """Seeds trials.py's rule is certain to reach, given what is done."""
    won = sum(r["phase"] == "done" for r in res)
    lost = len(res) - won
    return len(res) + max(0, min(trials.WINS - won, (trials.LOSSES if won else HOPELESS) - lost))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    got, started, running = {p: {} for p in POINTS}, dict.fromkeys(POINTS, 0), {}
    with ThreadPoolExecutor(JOBS) as pool:
        def submit(p):
            while started[p] < need(got[p].values()):
                running[pool.submit(one, *p, started[p])] = (p, started[p])
                started[p] += 1

        for p in POINTS:
            submit(p)
        while running:
            for f in wait(running, return_when=FIRST_COMPLETED)[0]:
                p, seed = running.pop(f)
                got[p][seed] = f.result()
                submit(p)
    lists = {}
    for (chan, snr), res in got.items():
        won = any(r["phase"] == "done" for r in res.values())
        trials.LOSSES = 10 if won else HOPELESS
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):  # nothing completed
            trials.run(res.__getitem__, 0, f"open-hf-2800 {chan} {snr} dB")
        (OUT / f"{'2400' if BW == '2300' else BW}_{chan}_{snr}dB.txt").write_text(buf.getvalue())
        print(buf.getvalue().splitlines()[-1 if not won else -2])
        n = sum(r["phase"] == "done" for r in res.values())
        if won:
            v = round(float(re.search(r"= (\d+) B/min[^=]*$", buf.getvalue().strip())[1]))
            lists.setdefault(chan, []).insert(0, [snr, v] if n == len(res) else [snr, v, n, f"{n} of {len(res)} transfers completed"])
        elif ran := [r["bpm"] for r in res.values() if r["phase"] == "bulk" and r["t"] >= LIMIT_S]:
            lists.setdefault(chan, []).insert(0, [snr, round(statistics.mean(ran)), 0, f"no transfer of {len(res)} completed in 3600 s; the rate of the {len(ran)} still going"])
    for chan, pts in lists.items():
        print(f"{chan.upper()}: {json.dumps(pts)}")


if __name__ == "__main__":
    main()
