"""Render the speed-test comparison charts and tables in this directory.

Writes one SVG per channel and bandwidth, plus the Markdown pages that embed
them. No dependencies beyond the standard library:

    python docs/speedtests/make_charts.py
"""

import math
from pathlib import Path

OUT = Path(__file__).resolve().parent

# B/min (the pages and charts show bits per second), mean of the middle 3 of 5
# seeds. Points are [snr, value] or [snr, value, seeds, note]; fewer than 5
# seeds marks an interim point, drawn hollow and left off the line. 0 seeds: no
# transfer finished in the hour, the rate of those cut off then.
#
# data2g: speedtrials.py (simulated) with the paper's message sizes.
# ohf: open-hf-2800, ohf_trials.py (its own bench, simulated).
# ardop: ARDOP2, ardoptrials.py (through our channel model in real time).
# paper / pactor: the IONOS SIM paper, sim-mar-2021.xlsx (WGN / MPG 2 / MPP 2).
BW2300 = {
    "AWGN": {
        "data2g": [[40, 75503], [35, 73477], [30, 68168], [25, 64450], [20, 47285], [15, 33201], [10, 21332], [5, 15721], [0, 5657], [-5, 1336]],
        "ohf": [[40, 59673], [35, 59004], [30, 58288], [25, 39429], [20, 31122], [15, 19828], [10, 9099], [5, 3806], [0, 1881], [-5, 128, 0]],
        "ardop": [[40, 73909], [35, 74107], [30, 65253], [25, 53164], [20, 45618], [15, 34308], [10, 24114], [5, 11235], [0, 4156], [-5, 1442]],
        "paper": [[40, 46227], [35, 46055], [30, 46208], [25, 37490], [20, 23511], [15, 11446], [10, 5456], [5, 2331], [0, 1158], [-5, 514]],
        "pactor": [[40, 40326], [35, 40162], [30, 40336], [25, 40286], [20, 40249], [15, 24261], [10, 15872], [5, 3994], [0, 1635], [-5, 621]],
    },
    "MPG": {
        "data2g": [[40, 74628], [35, 65067], [30, 51764], [25, 44454], [20, 31592], [15, 21226], [10, 14571], [5, 6711], [0, 2743], [-5, 765]],
        "ohf": [[40, 40284], [35, 34728], [30, 32585], [25, 27045], [20, 17528], [15, 10223], [10, 5920], [5, 1548], [0, 153, 0]],
        "ardop": [[40, 64718], [35, 55285], [30, 48498], [25, 39340], [20, 28646], [15, 19682], [10, 12509], [5, 6376], [0, 3490], [-5, 1002]],
        "paper": [[40, 31158], [35, 31284], [30, 28972], [25, 19282], [20, 11745], [15, 6829], [10, 3060], [5, 1482], [0, 839], [-5, 214]],
        "pactor": [[40, 39762], [35, 40375], [30, 37572], [25, 28527], [20, 21421], [15, 15653], [10, 7565], [5, 2232], [0, 1361], [-5, 455]],
    },
    "MPP": {
        "data2g": [[40, 75028], [35, 63218], [30, 54574], [25, 49869], [20, 34889], [15, 27434], [10, 16266], [5, 9596], [0, 3733], [-5, 817]],
        "ohf": [[40, 48733], [35, 36933], [30, 34880], [25, 30185], [20, 18638], [15, 8638], [10, 6566], [5, 1762], [0, 167, 0], [-5, 84, 0]],
        "ardop": [[40, 52411], [35, 50029], [30, 48448], [25, 43249], [20, 32159], [15, 21861], [10, 13568], [5, 6969], [0, 3424], [-5, 896]],
        "paper": [[40, 19711], [35, 21031], [30, 17911], [25, 17694], [20, 10945], [15, 7215], [10, 3672], [5, 1421], [0, 988], [-5, 326]],
        "pactor": [[40, 38515], [35, 35766], [30, 34175], [25, 24062], [20, 22078], [15, 15161], [10, 10134], [5, 2762], [0, 1121], [-5, 431]],
    },
}

BW500 = {
    "AWGN": {
        "data2g": [[40, 13250], [35, 13269], [30, 13230], [25, 13165], [20, 11819], [15, 8585], [10, 7099], [5, 4943], [0, 2682], [-5, 1628]],
        "ohf": [[40, 7717], [35, 7717], [30, 7717], [25, 7717], [20, 7717], [15, 4958], [10, 3696], [5, 2181], [0, 784], [-5, 308]],
        "ardop": [[40, 14238], [35, 14271], [30, 14266], [25, 12701], [20, 11000], [15, 9378], [10, 6578], [5, 4753], [0, 3104], [-5, 1113]],
        "paper": [[40, 10377], [35, 10388], [30, 10402], [25, 10322], [20, 7853], [15, 5897], [10, 3199], [5, 1183], [0, 462], [-5, 211]],
        "pactor": [[40, 4060], [35, 4052], [30, 4074], [25, 4163], [20, 4183], [15, 4049], [10, 2372], [5, 2362], [0, 1161], [-5, 541]],
    },
    "MPG": {
        "data2g": [[40, 13281], [35, 13028], [30, 11845], [25, 10406], [20, 7869], [15, 5630], [10, 4315], [5, 2680], [0, 1369], [-5, 372]],
        "ohf": [[40, 7135], [35, 7045], [30, 6855], [25, 6174], [20, 4900], [15, 3967], [10, 2480], [5, 1225], [0, 422], [-5, 104, 0]],
        "ardop": [[40, 13459], [35, 12298], [30, 11341], [25, 9386], [20, 6958], [15, 5491], [10, 3963], [5, 2533], [0, 1186], [-5, 628]],
        "paper": [[40, 7640], [35, 7344], [30, 6955], [25, 5443], [20, 4749], [15, 2389], [10, 1382], [5, 526], [0, 193], [-5, 84]],
        "pactor": [[40, 3416], [35, 3450], [30, 3544], [25, 3283], [20, 2691], [15, 2480], [10, 1731], [5, 1353], [0, 726], [-5, 355]],
    },
    "MPP": {
        "data2g": [[40, 13201], [35, 13233], [30, 12433], [25, 11327], [20, 8800], [15, 7170], [10, 5076], [5, 3541], [0, 1828], [-5, 943]],
        "ohf": [[40, 5012], [35, 5013], [30, 4896], [25, 4560], [20, 4366], [15, 3390], [10, 2231], [5, 1372], [0, 751], [-5, 160]],
        "ardop": [[40, 11587], [35, 11309], [30, 10910], [25, 10151], [20, 8606], [15, 6437], [10, 5205], [5, 3256], [0, 1582], [-5, 560]],
        "paper": [[40, 6269], [35, 5883], [30, 5072], [25, 4897], [20, 4336], [15, 2590], [10, 1601], [5, 839], [0, 312], [-5, 104]],
        "pactor": [[40, 1031], [35, 1037], [30, 2028], [25, 1825], [20, 1497], [15, 1432], [10, 1282], [5, 894], [0, 672], [-5, 250]],
    },
}

# The versions tested, as the legends and pages name them.
DATA2G = "Data2G 1.1.0-dev"
OHF = "open-hf-2800 0.7.1-beta.2"
ARDOP = "ARDOP2 2.0.0-ft626"

ORANGE, BLUE, GREEN, PLUM, BROWN = "#eb6834", "#2a78d6", "#1baf7a", "#9c2f7f", "#8a5a00"  # apart for color-blind eyes too
SNRS = [40, 35, 30, 25, 20, 15, 10, 5, 0, -5]

W, H = 760, 468
ML, MR, MT, MB = 52, 24, 40, 88
X0, X1 = -5, 40


def norm(p):
    s, v, *rest = p
    n = rest[0] if rest else 5
    note = rest[1] if len(rest) > 1 else None
    return s, round(v * 8 / 60), n, note


def fmt(v):
    if v >= 1000:
        return f"{v / 1000:g}k"
    return str(v)


def svg_chart(title, series, y0, y1, yticks):
    """series: [(label, color, dashed, points)]"""
    lx = lambda s: ML + (s - X0) / (X1 - X0) * (W - ML - MR)
    ly = lambda v: H - MB - (math.log10(v) - math.log10(y0)) / (math.log10(y1) - math.log10(y0)) * (H - MT - MB)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#fcfcfb"/>',
        f'<text x="{ML}" y="22" font-size="15" font-weight="600" fill="#0b0b0b">{title}</text>',
        f'<text x="{W - MR}" y="22" font-size="12" fill="#898781" text-anchor="end">bits per second, log scale</text>',
    ]
    for v in yticks:
        y = ly(v)
        out.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e1e0d9"/>')
        out.append(f'<text x="{ML - 6}" y="{y + 4:.1f}" font-size="11" fill="#898781" text-anchor="end">{fmt(v)}</text>')
    for s in range(X0, X1 + 1, 5):
        x = lx(s)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{MT}" y2="{H - MB}" stroke="#e1e0d9" stroke-dasharray="2 3"/>')
        out.append(f'<text x="{x:.1f}" y="{H - MB + 16}" font-size="11" fill="#898781" text-anchor="middle">{s}</text>')
    out.append(f'<line x1="{ML}" x2="{W - MR}" y1="{H - MB}" y2="{H - MB}" stroke="#c3c2b7"/>')
    out.append(f'<text x="{(ML + W - MR) / 2:.1f}" y="{H - MB + 34}" font-size="11" fill="#898781" text-anchor="middle">SNR, dB (PEP over noise in 3 kHz)</text>')

    for label, color, dashed, pts in series:
        pts = sorted((norm(p) for p in pts), key=lambda p: p[0])
        full = [p for p in pts if p[2] >= 5]
        d = "".join(f'{"L" if i else "M"}{lx(s):.1f},{ly(v):.1f}' for i, (s, v, _, _) in enumerate(full))
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"{dash}/>')
        for s, v, n, _ in pts:
            if n < 5:
                out.append(f'<circle cx="{lx(s):.1f}" cy="{ly(v):.1f}" r="4" fill="#fcfcfb" stroke="{color}" stroke-width="2"/>')
            else:
                out.append(f'<circle cx="{lx(s):.1f}" cy="{ly(v):.1f}" r="4" fill="{color}" stroke="#fcfcfb" stroke-width="2"/>')

    # legend rows centred under the axis title, 3 names a row: a line-and-dot swatch, then the label
    sw, gap, pad = 28, 6, 24
    for i in range(0, len(series), 3):
        row = series[i:i + 3]
        widths = [sw + gap + len(label) * 6 for label, *_ in row]
        x = (ML + W - MR - sum(widths) - pad * (len(row) - 1)) / 2
        y = H - 32 + 18 * (i // 3)
        for (label, color, dashed, _), w in zip(row, widths):
            dash = ' stroke-dasharray="5 4"' if dashed else ""
            out.append(f'<line x1="{x:.1f}" x2="{x + sw:.1f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2" stroke-linecap="round"{dash}/>')
            out.append(f'<circle cx="{x + sw / 2:.1f}" cy="{y}" r="4" fill="{color}" stroke="#fcfcfb" stroke-width="2"/>')
            out.append(f'<text x="{x + sw + gap:.1f}" y="{y + 4}" font-size="11" font-weight="600" fill="#52514e">{label}</text>')
            x += w + pad
    out.append("</svg>")
    return "\n".join(out) + "\n"


def table_md(d, series):
    rows = ["| SNR | " + " | ".join(label for label, *_ in series) + " |", "|---:|" + "---:|" * len(series)]
    for snr in SNRS:
        cells = []
        for *_, pts in series:
            pt = next((norm(p) for p in pts if p[0] == snr), None)
            cells.append("–" if pt is None else f"{pt[1]:,}" + (f" ({pt[2]})" if pt[2] < 5 else ""))
        rows.append(f"| {snr} dB | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def sections(data, prefix, title, pactor, vara, y0, y1, yticks):
    """Each channel's chart and table; writes the charts."""
    out = []
    for chan, d in data.items():
        series = [(label, color, dashed, d[key]) for label, color, dashed, key in (
            (DATA2G, ORANGE, False, "data2g"), (OHF, PLUM, False, "ohf"), (ARDOP, BROWN, False, "ardop"),
            (vara, BLUE, True, "paper"), (pactor, GREEN, True, "pactor")) if key in d]
        name = f"{prefix}-{chan.lower()}.svg"
        (OUT / name).write_text(svg_chart(f"{chan} — {title}", series, y0, y1, yticks))
        out.append(f"## {chan}\n\n![{chan}: throughput of each modem against SNR]({name})\n\n{table_md(d, series)}\n")
    return "\n".join(out)


HOW_TO_READ = """Payload throughput in bits per second against SNR (PEP over noise in 3 kHz),
mean of the middle 3 of 5 seeds. Whole transfers: turnarounds, resends and
start-up count.

- Solid lines are ours, dashed lines the IONOS SIM paper's.
- Hollow points average fewer than 5 good seeds and are left off the line. The
  tables give the count in brackets. (0): no transfer finished within the hour,
  and the figure is the rate of those cut off then.
- The y axis is log scale: a horizontal gap between two lines is the same number
  of dB at any rate.
- AWGN is additive white Gaussian noise (the paper's WGN). MPG and MPP are CCIR
  "good" and "poor" multipath, simulated with 2 rays (the paper's MPG 2 and
  MPP 2)."""

OURS = """is our speed test, simulated: the same channel model
  (`noise.py`, `channel.py`), the host's turnaround latency and the apps'
  default settings (single-carrier modes on, channel estimator `lite`). Swept
  at bb0385a."""


def page_2300():
    body = sections(BW2300, "bw2300", "wide modes", "PACTOR 4 (paper)", "VARA HF 2300 4.0 (paper)", 10, 10000,
                    [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000])
    return f"""# Speed tests, wide: Data2G at 2400 Hz

<!-- Generated by make_charts.py; edit the data there and re-run. -->

{HOW_TO_READ}

## The modems

- **{DATA2G}** at its 2400 Hz cap
  {OURS}
- **{OHF}** (about 2760 Hz wide, commit fe174cd)
  ran on its own simulator
  (`ohf_trials.py`): two of its link engines with its app's defaults, on the
  same channels, SNRs, message sizes, latency and one-hour limit. These
  figures are slightly kind to it: its daemon in real time was 2 to 4% slower
  on AWGN from 5 dB up, and 10% slower to 1% faster on fading (20 points where
  transfers finished, 5 seeds each). Most of that is a longer turnaround
  (`ohf_realtime.py`).
- **{ARDOP}** (field-test.626, HF) at its 2400 Hz setting ran in real time:
  two of its TNCs through the same channel model (`ardoptrials.py`), full drive,
  bursts from the start. Data2G's own host gave its simulated figures on that
  path, within 1.3% on AWGN and 5% on fading (8 points, 3 seeds).
- **VARA HF 2300** 4.0 and **PACTOR 4** (SCS DR-7800) are the IONOS SIM paper's
  figures, from the March 2021 spreadsheet.

{body}
## Notes

- Message sizes are the paper's for each point (205,451 B at high SNR, down to
  9,732 B), so every curve includes the same start-up share. Data2G completed
  every transfer.
- open-hf-2800's clock stops when the receiver has the file, Data2G's when the
  sender has the last acknowledgement. Its fading has the same delays and
  spreads but other draws.
- open-hf-2800 is held in its wide mode. At 0 dB and below on MPG and MPP its
  500 Hz mode carries more.
- ARDOP2's clock stops when the data has arrived, about 2 s before the last
  acknowledgement.
- Measured at −26 dB, ARDOP2 occupies 2620 to 3140 Hz, open-hf-2800 about
  2740 Hz and Data2G 2340 Hz.
- SNR is set by the audio's peak. A transmitter's envelope peak is higher: by
  1.3 dB (fastest modes) to 3.5 dB (slowest) for ARDOP2, 0.3 to 0.4 dB for
  Data2G. At equal PEP, ARDOP2's curve would move right by about 1 dB at the
  top and 3 dB at the bottom.
"""


def page_500():
    body = sections(BW500, "bw500", "500 Hz modes", "PACTOR 2 (paper)", "VARA HF 500 4.0 (paper)", 10, 2000,
                    [10, 20, 50, 100, 200, 500, 1000, 2000])
    return f"""# Speed tests, narrow: 500 Hz

<!-- Generated by make_charts.py; edit the data there and re-run. -->

{HOW_TO_READ}

## The modems

- **{DATA2G}** at its 500 Hz cap (BW500)
  {OURS}
- **{OHF}** in its 500 Hz mode, simulated as on the
  [wide page](vara-2300.md#the-modems). This mode was not checked in real time.
- **{ARDOP}** (field-test.626, HF) at its 500 Hz setting ran in real time:
  two of its TNCs through the same channel model (`ardoptrials.py`), full drive,
  bursts from the start. Data2G's own host gave its simulated figures on that
  path, within 1.3% on AWGN and 5% on fading (8 points, 3 seeds).
- **VARA HF 500** 4.0 and **PACTOR 2** are the IONOS SIM paper's figures, from
  the March 2021 spreadsheet, HF 500 sheet.

{body}
## Notes

- Message sizes are the paper's VARA 500 sizes for each point (137,007 B at
  high SNR, down to 8,640 B), so Data2G and VARA include the same start-up
  share. PACTOR 2 used smaller files in the paper (69,311 B on WGN, 19,451 B
  on fading, down to 8,654 B), which costs it some rate to start-up.
- Measured at −26 dB, ARDOP2 occupies 680 to 960 Hz, open-hf-2800 about 470 Hz
  and Data2G 500 to 600 Hz. By 99% of the
  power, ARDOP2's fast modes take 458 Hz and its slow ones 575 to 655.
"""


INDEX = """# Speed tests

Data2G's throughput against other HF modems on the channel models of the
IONOS SIM paper, from 40 dB down to −5 dB SNR:

- **AWGN**: additive white Gaussian noise (the paper's WGN).
- **MPG**: CCIR "good" multipath, simulated with 2 rays (the paper's MPG 2).
- **MPP**: CCIR "poor" multipath, simulated with 2 rays (the paper's MPP 2).

## Results

- [Wide: Data2G at 2400 Hz, open-hf-2800, ARDOP2, VARA HF 2300 and PACTOR 4](vara-2300.md)
- [Narrow: Data2G at 500 Hz, open-hf-2800, ARDOP2, VARA HF 500 and PACTOR 2](vara-500.md)

The charts and tables are generated by [`make_charts.py`](make_charts.py).

## Re-running the sweep

Re-sweep before a release with significant modem or ARQ changes, and commit
the new values with the release.

1. Freeze the commit being released in a worktree of its own (a sweep runs
   for hours; the checkout must not change under it):

       git fetch origin
       git worktree add --detach .claude/worktrees/speed-<sha> origin/master
       cd .claude/worktrees/speed-<sha>

2. Build the C++ core there (the sweep runs native, as every published one
   since the native port):

       tools/build_native.sh

3. Run all 60 points of `scripts/cpu_profile/paper_points.txt` with the
   apps' defaults, single-carrier modes on and channel estimator `lite` (the
   scripts' own defaults are both off). Each point: seeds from 0 until 5
   transfers complete or 10 fail; ~1.1 GB a job:

       CHANNEL_ESTIMATOR=lite SINGLE_CARRIER=1 JOBS=12 scripts/cpu_profile/speed_sweep.sh . runs/speedtrials

   The reports are named `..._lite_sc.txt`. Without the two settings, or with
   one, the same folder gets `....txt`, `..._sc.txt` or `..._lite.txt`.
   It finds the main checkout's `.venv` when the worktree has none. A point
   with a finished report is skipped, so a stopped sweep resumes. `NATIVE=0`
   runs the Python reference instead (much slower; not what is published).
   Both stations drop the universal front in session (CAP_NOFRONT, the
   host's default); `DROP_FRONTS=0` keeps every front (reports
   `..._fronts.txt`), and `speedtest.py --no-drop-fronts` for one transfer.

4. Compare with the published values; `--arrays` prints the new `data2g`
   lists for `make_charts.py`:

       python docs/speedtests/compare.py runs/speedtrials --suffix _lite_sc --arrays

   To attribute a change, sweep with a setting off too and compare within the
   folder: `--suffix _lite_sc --against _lite` is single carrier's part,
   `--suffix _lite --against ""` the estimator's.

   Seeds are fixed, so a point whose code path did not change repeats to the
   byte. Points marked `<--` moved 5% or more, or had a failed transfer:
   say in the commit which change moved them.

5. Paste the arrays into `make_charts.py` (they are B/min; the pages show
   bits per second), set the version and commit it names, run it, and commit the
   charts and pages with the commit swept and the notable changes in the message.
"""


if __name__ == "__main__":
    (OUT / "vara-2300.md").write_text(page_2300())
    (OUT / "vara-500.md").write_text(page_500())
    (OUT / "README.md").write_text(INDEX)
