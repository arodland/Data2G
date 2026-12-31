"""The submode map (HTML): every HF mode on one raw-bps axis, by band, then modulation.

    uv run python -m scripts.submode_map --out <page.html> [--csv <ladder_study's 10% csv>]

Rows: the four bands (the FSK modes count as their nearest: fsk8r50 and fsk16r25 at 500,
fsk32r62 at 2400). Within a band, one lane per modulation: a bar over its bps range and a
dot per code rate, labeled with its rate (above) and AWGN 10% point (below); the rest is
on hover and in the table. A band's single-carrier modes share one lane, its bar in a
segment per constellation. Modes outside a code-rate family (polar acks and short-block
polar, all QPSK) sit in their band's QPSK lane, drawn as diamonds and labeled by name.

SNR is at equal peak power (PEP), as hosts send and the app displays: the ladder's
average-power threshold plus arq.phy.peak_db.

Frontier: on a channel, a mode is beaten when another mode of its band's session
(arq.modes.allowed: a 2400 Hz one has sc24, not sc5) that is no wider is at least as fast
and at least as robust there (10% threshold), better in one. It is worked out twice, with
the single-carrier modes and without, and the page's switch goes between the two:
  front    on the frontier on AWGN too
  niche    only on some fading channel: a ring
  standby  beaten on every channel, but only by way of single carrier: small
  beaten   beaten on every channel without it: hollow
  unused   a single-carrier mode where there is none: its lane is dimmed
A mode with a role (reply, connect, short blocks) is there for that, so never standby or beaten.
"""

import argparse
import csv
import html
import json
import math
import os
import re
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).parent))
import ladder_page as L

import data2g
from data2g.arq import modes as M
from data2g.arq.modes import MODES
from data2g.arq.phy import peak_db

CH = L.CH
BANDS = {200: 0, 500: 0, 1200: 1, 2400: 2}  # Hz -> the narrowest session cap that has its modes
SC = "Single carrier"
# lane order inside a band, top to bottom
MODS = ("8-FSK wide", "16-FSK", "8-FSK", "32-FSK", SC, "QPSK", "QAM16", "QAM64", "QAM256")
MOD_VAR = {"QPSK": "qpsk", "8-PSK": "p8", "QAM16": "q16", "QAM32": "q32", "QAM64": "q64", "QAM256": "q256",
           "8-FSK": "f8", "8-FSK wide": "f8", "16-FSK": "f16", "32-FSK": "f32"}

# geometry (SVG user units)
LO, HI = 20, 13000
W, X0, X1 = 1700, 180, 1672
LANE_H, SC_CAPTION = 40, 14  # a lane; a single-carrier one's row of constellation names above it
PAD, GAP, TOP = 4, 6, 26


def band(s) -> int:
    w = L.width(s)
    return min(BANDS, key=lambda b: abs(b - w))


def points(m, s) -> str:
    """The constellation, MOD_VAR's name for it."""
    return "8-FSK wide" if m.startswith("fsk8w") else L.const_name(s).split(" ")[0]


def x_of(bps: float) -> float:
    return X0 + (math.log10(bps) - math.log10(LO)) / (math.log10(HI) - math.log10(LO)) * (X1 - X0)


def snr_txt(v) -> str:
    if v is None or math.isnan(v):
        return "\u2014"
    return f"{round(v, 1) + 0.0:.1f}".replace("-", "\u2212")


def load(path=None) -> dict:
    """mode -> channel -> 10% point, dB average power (nan: never reached). path: ladder_study's csv; None: the shipped ones."""
    if path:
        with open(path) as f:
            return {r["name"]: {c: (float(r[c]) if r.get(c) else math.nan) for c in CH} for r in csv.DictReader(f)}
    t = json.loads((Path(data2g.__file__).parent / "codes_data/mode_thresholds.json").read_text())
    return {m: {c: math.nan if v >= 99 else v for c, v in zip(t["channels"], vs)} for m, vs in t["modes"].items() if m in MODES}


def beaten(th: dict, single: bool) -> dict:
    """(mode, channel) -> the fastest mode that beats it there in its band's session, or None: on the frontier.
    single: with the single-carrier modes; without, they are not in the result."""
    t = {m: {c: math.inf if math.isnan(v) else v for c, v in th[m].items()} for m in th}
    bps = {m: L.bps(MODES[m]) for m in th}
    out = {}
    for m in th:
        if M.is_single(MODES[m]) and not single:
            continue
        rivals = [s.name for s in M.allowed(BANDS[band(MODES[m])]) if s.name in th and s.name != m
                  and M.width_hz(s) <= M.width_hz(MODES[m]) and (single or not M.is_single(s))]
        for c in CH:
            by = [o for o in rivals if bps[o] >= bps[m] and t[o][c] <= t[m][c] and (bps[o] > bps[m] or t[o][c] < t[m][c])]
            out[(m, c)] = max(by, key=lambda o: bps[o]) if by else None
    return out


def role(m: str) -> str:
    return ", ".join(L.ROLES.get(m, []) + (["short blocks"] if m.startswith("polar-") else []))


def standing(m: str, on: dict, off: dict) -> dict:
    """{"on" / "off": {"is": the module docstring's word, "front": channels, "beat": channel -> by what, or None}}"""
    out = {}
    for k, by in (("off", off), ("on", on)):
        if (m, CH[0]) not in by:
            out[k] = {"is": "unused", "front": [], "beat": None}
            continue
        front = [c for c in CH if by[(m, c)] is None]
        w = "front" if "awgn" in front or not front and role(m) else "niche" if front else "beaten"
        if k == "on" and w == "beaten" and out["off"]["is"] != "beaten":
            w = "standby"
        out[k] = {"is": w, "front": front, "beat": None if front else {c: by[(m, c)] for c in CH}}
    return out


def short(m: str) -> str:
    return m.replace("n4-", "").replace("n10-", "").replace("polar-", "")


def spread(items, gap=3.0):
    """Label centers (it["lx"]) as near their dots as they go without
    overlapping: overlapping runs merge and center on their dots' mean."""
    runs = []  # [items, left edge]
    for it in items:
        runs.append([[it], it["x"] - it["w"] / 2])
        while len(runs) > 1:
            (a, la), (b, lb) = runs[-2], runs[-1]
            if la + sum(i["w"] for i in a) + gap * (len(a) - 1) + gap <= lb:
                break
            m = a + b
            offs, o = [], 0.0
            for i in m:
                offs.append(o + i["w"] / 2)
                o += i["w"] + gap
            runs[-2:] = [[m, sum(i["x"] - f for i, f in zip(m, offs)) / len(m)]]
    for its, left in runs:
        for it in its:
            it["lx"] = left + it["w"] / 2
            left += it["w"] + gap


def lanes_of(modes, b):
    lanes = [(ln, sorted((d for d in modes if d["band"] == b and d["lane"] == ln), key=lambda d: d["bps"])) for ln in MODS]
    return [(ln, ds) for ln, ds in lanes if ds]


def spine(ds, cy) -> str:
    """A lane's bar over its data modes, a segment per constellation; dotted out to its polar ones."""
    v = MOD_VAR[ds[0]["mod"]]
    xs, data = [d["x"] for d in ds], [d for d in ds if not d["polar"]]
    out = "".join(f'<line class="specline" style="stroke:var(--{v})" x1="{a:.1f}" x2="{b:.1f}" y1="{cy}" y2="{cy}"/>'
                  for a, b in ((min(xs), data[0]["x"]), (data[-1]["x"], max(xs))) if a < b)
    for md in dict.fromkeys(d["mod"] for d in data):
        seg = [d["x"] for d in data if d["mod"] == md]
        out += (f'<line class="bar c" style="stroke:var(--{MOD_VAR[md]})" x1="{seg[0]:.1f}" x2="{seg[-1]:.1f}" y1="{cy}" y2="{cy}"/>')
        if ds[0]["lane"] == SC:
            out += f'<text class="cap" x="{(seg[0] + seg[-1]) / 2:.1f}" y="{cy - 24}">{md}</text>'
    return out


def marker(d, cy, r=5) -> str:
    x, k = d["x"], r + 2
    dot = (f'<path class="dot" d="M{x:.1f} {cy - k}l{k} {k}l-{k} {k}l-{k} -{k}z"/>' if d["polar"] else
           f'<circle class="dot" cx="{x:.1f}" cy="{cy}" r="{r}"/>')
    return (f'<rect class="hit" x="{x - 16:.1f}" y="{cy - 16}" width="32" height="32"/>'
            f'<circle class="fadering" cx="{x:.1f}" cy="{cy}" r="{r + 3.5}"/>{dot}')


def classes(d) -> str:
    return f'on-{d["on"]["is"]} off-{d["off"]["is"]}'


def lanes_svg(modes):
    """(svg parts, height)"""
    svg, y = [], TOP
    for b in BANDS:
        lanes = lanes_of(modes, b)
        top = y
        y += PAD
        rows = []
        for ln, ds in lanes:
            y += SC_CAPTION * (ln == SC)
            rows.append((ln, ds, y + LANE_H / 2))
            y += LANE_H
        y += PAD
        svg.append(f'<rect class="bandbg" x="6" y="{top}" width="{W - 12}" height="{y - top}" rx="7"/>')
        svg.append(f'<text class="bandname c" x="18" y="{rows[0][2] + 5}">{b} Hz</text>'
                   f'<text class="bandsub" x="18" y="{rows[0][2] + 19}">{sum(len(ds) for _, ds in lanes)} modes</text>')
        for i, (ln, ds, cy) in enumerate(rows):
            if i:
                sep = cy - LANE_H / 2 - SC_CAPTION * (ln == SC)
                svg.append(f'<line class="lanesep" x1="88" x2="{W - 18}" y1="{sep}" y2="{sep}"/>')
            svg.append(f'<g class="{"sclane" if ln == SC else "lane"}">')
            if ln == SC:
                prefix = ds[0]["name"].split("-")[0]
                svg.append(f'<text class="modname c" x="88" y="{cy + 1}">{SC}</text><text class="modnote" x="88" y="{cy + 15}">{prefix}-</text>')
            else:
                svg.append(f'<rect x="88" y="{cy - 5}" width="10" height="10" rx="5" style="fill:var(--{MOD_VAR[ln]})"/>'
                           f'<text class="modname c" x="104" y="{cy + 4}">{ln}</text>')
            svg.append(spine(ds, cy))
            tops = [{"x": d["x"], "t": short(d["name"]) if d["polar"] else d["rate"]} for d in ds]
            bots = [{"x": d["x"], "t": snr_txt(d["th"]["awgn"])} for d in ds]
            for row in (tops, bots):
                for it in row:
                    it["w"] = 6.1 * len(it["t"])
                spread(row, 4.0)
            for d, tp, bt in zip(ds, tops, bots):
                x = d["x"]
                g = [(f'<g class="mk {classes(d)}" style="--c:var(--{MOD_VAR[d["mod"]]})" tabindex="0" '
                     f'data-m="{html.escape(d["name"])}">'), marker(d, cy)]
                for it, ty, cls, ly0, ly1 in ((tp, cy - 11, "l-rate", cy - 8, cy - 9), (bt, cy + 19, "l-snr", cy + 8, cy + 10)):
                    if abs(it["lx"] - x) > 2:
                        g.append(f'<path class="leader" d="M{x:.1f} {ly0}L{it["lx"]:.1f} {ly1}"/>')
                    g.append(f'<text class="lbl c {cls}" x="{it["lx"]:.1f}" y="{ty}">{html.escape(it["t"])}</text>')
                svg.append("".join(g) + "</g>")
            svg.append("</g>")
        y += GAP
    return svg, y - GAP + 6


def modes_of(avg: dict) -> list:
    """avg: load()'s. A dict a mode, its thresholds at equal peak power."""
    peak = {m: peak_db(m, BANDS[band(MODES[m])]) for m in avg}
    th = {m: {c: v + peak[m] for c, v in avg[m].items()} for m in avg}
    on, off = beaten(th, True), beaten(th, False)
    out = []
    for m, s in MODES.items():
        if m not in th:
            continue
        nom, single, bps = re.search(r"-r(\d+/\d+)$", m), M.is_single(s), L.bps(s)
        out.append({"name": m, "band": band(s), "hz": L.width(s), "lane": SC if single else points(m, s), "mod": points(m, s),
                    "polar": s.code == "polar", "bps": bps, "x": x_of(bps),
                    "rate": nom.group(1) if nom and s.code != "polar" else L.rate(s)[0],
                    "th": th[m], "peak": peak[m], "role": role(m), **standing(m, on, off)})
    return out


WORD = {"front": "frontier", "niche": "frontier, fading only", "standby": "standby", "beaten": "beaten", "unused": "not used"}


def word(d, k) -> str:
    return f'kept for {d["role"]}' if d[k]["is"] == "front" and d[k]["beat"] else WORD[d[k]["is"]]


def build(avg: dict) -> str:
    modes = modes_of(avg)
    svg, H = lanes_svg(modes)
    grid, ticks = [], []
    for v in (dec * k for dec in (10, 100, 1000, 10000) for k in range(1, 10)):
        if not LO <= v <= HI:
            continue
        x, major = x_of(v), str(v)[0] in "125"
        grid.append(f'<line class="{"grid" if major else "gridminor"}" x1="{x:.1f}" x2="{x:.1f}" y1="24" y2="{H - 6}"/>')
        if major:
            ticks.append(f'<text class="tick" x="{x:.1f}" y="16">{f"{v // 1000}k" if v >= 1000 else v}</text>')
    axis = f'<text class="axtitle" x="{X0 - 14}" y="16" text-anchor="end">bps</text>'
    doc = (f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Data2G submodes by band and '
           f'modulation against raw bits per second">{"".join(grid + svg + ticks)}{axis}</svg>')

    keep = ("band", "mod", "lane", "polar", "bps", "rate", "hz", "peak", "role", "on", "off")
    data = {d["name"]: {k: d[k] for k in keep} | {"th": {c: None if math.isnan(v) else v for c, v in d["th"].items()}} for d in modes}
    rows = []
    for d in sorted(modes, key=lambda d: (d["band"], MODS.index(d["lane"]), d["bps"])):
        cost = {c: d["th"][c] - d["th"]["awgn"] for c in CH[1:]}
        cells = f'<td>{snr_txt(d["th"]["awgn"])}</td>' + "".join(
            f'<td>{snr_txt(d["th"][c])}<span class="rk">{"" if math.isnan(cost[c]) else f"{cost[c]:+.1f}"}</span></td>' for c in CH[1:])
        what = d["mod"] + (", single carrier" if d["lane"] == SC else ", polar" if d["polar"] else "")
        rows.append(f'<tr class="{classes(d)}"><td class="nm">{html.escape(d["name"])}</td><td>{d["band"]}</td><td class="tl">{what}</td>'
                    f'<td>{d["rate"]}</td><td>{d["bps"]:.0f}</td><td>{d["peak"]:.1f}</td>{cells}'
                    f'<td class="tl">{word(d, "on")}</td><td class="tl">{word(d, "off")}</td></tr>')
    return (TEMPLATE.replace("{SVG}", doc).replace("{DATA}", json.dumps(data)).replace("{ROWS}", "\n".join(rows))
            .replace("{N}", str(len(modes))))


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Data2G Submode Map, 1.1</title>
<meta name="claude:search" content="A strip chart of every HF submode in the Data2G 1.1 modem, grouped by bandwidth and modulation on a log bits-per-second axis. A switch shows the map with and without the single-carrier modes: small dots are OFDM modes that stand by while single carrier is on. Each dot is a code rate labelled with the peak-power SNR where 10% of bursts fail on AWGN. Hovering shows fading channels and what beats a mode; a table lists all {N}.">
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap">
<style>
/* layout: one wide strip chart, four band panels stacked, a lane per modulation; scrolls sideways on narrow screens */
:root{--ground:#F4F6F5;--paper:#FCFCFB;--band:#F1F4F3;--ink:#1C2428;--muted:#5D6A70;--faint:#9AA6AA;--rule:#DCE2E1;--grid:#E4E8E7;--gridminor:#EEF1F0;
--qpsk:#2a78d6;--q16:#1baf7a;--q64:#6250d6;--q256:#e87ba4;--f8:#eb6834;--f16:#eda100;--f32:#e34948;--p8:#b5532a;--q32:#b0419b;--fade:#008300;--fadeink:#006300;
--sans:"Instrument Sans",system-ui,-apple-system,"Segoe UI",sans-serif;--mono:"IBM Plex Mono",ui-monospace,"SFMono-Regular",Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--ground:#111618;--paper:#171D20;--band:#1B2225;--ink:#E2E8EA;--muted:#93A1A7;--faint:#5E6B70;--rule:#283236;--grid:#263034;--gridminor:#1F282B;
--qpsk:#3987e5;--q16:#199e70;--q64:#9085e9;--q256:#d55181;--f8:#d95926;--f16:#c98500;--f32:#e66767;--p8:#d0703f;--q32:#cf55a5;--fade:#0ca30c;--fadeink:#3fc23f}}
:root[data-theme="dark"]{color-scheme:dark;--ground:#111618;--paper:#171D20;--band:#1B2225;--ink:#E2E8EA;--muted:#93A1A7;--faint:#5E6B70;--rule:#283236;--grid:#263034;--gridminor:#1F282B;
--qpsk:#3987e5;--q16:#199e70;--q64:#9085e9;--q256:#d55181;--f8:#d95926;--f16:#c98500;--f32:#e66767;--p8:#d0703f;--q32:#cf55a5;--fade:#0ca30c;--fadeink:#3fc23f}
body{background:var(--ground);color:var(--ink);font-family:var(--sans);font-size:15px;line-height:1.5}
main{max-width:1760px;margin:0 auto;padding-block:32px 48px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1{font-size:26px;font-weight:600;margin:0 0 6px;text-wrap:balance;letter-spacing:-0.01em}
.lede{color:var(--muted);margin:0 0 18px;max-width:80ch}
.key{display:flex;flex-wrap:wrap;gap:10px 22px;align-items:center;color:var(--muted);font-size:13px;margin:0 0 14px}
.key>span{display:inline-flex;align-items:center;gap:7px}
.sw{width:11px;height:11px;border-radius:50%;display:inline-block}
.sw.dia{border-radius:2px;transform:rotate(45deg);width:9px;height:9px}
.hollow{width:11px;height:11px;border-radius:50%;border:2px solid var(--muted);display:inline-block;box-sizing:border-box}
.ring{width:15px;height:15px;border-radius:50%;border:2px dashed var(--fade);display:inline-block;box-sizing:border-box}
.stack{display:inline-grid;font-family:var(--mono);font-size:10.5px;line-height:1.15;text-align:center;border-left:1px solid var(--rule);padding-left:8px}
.stack b{font-weight:600;color:var(--ink)}
.wrap{overflow-x:auto;background:var(--paper);border:1px solid var(--rule);border-radius:8px;position:relative}
svg{display:block}
svg text{font-family:var(--mono)}
.grid{stroke:var(--grid);stroke-width:1}.gridminor{stroke:var(--gridminor);stroke-width:1}
.tick{fill:var(--muted);font-size:11px;text-anchor:middle}
.axtitle{fill:var(--faint);font-size:11px;font-family:var(--sans)!important;letter-spacing:.06em;text-transform:uppercase}
.bandbg{fill:var(--band);fill-opacity:.72}
.bandname{fill:var(--ink);font-family:var(--sans)!important;font-size:19px;font-weight:700;letter-spacing:-.01em}
.bandsub{fill:var(--faint);font-size:11px}
.lanesep{stroke:var(--rule);stroke-width:1;stroke-dasharray:2 4}
.modname{fill:var(--ink);font-family:var(--sans)!important;font-size:13.5px;font-weight:600}
.modnote{fill:var(--faint);font-family:var(--sans)!important;font-size:11px}
.bar{stroke-width:9;stroke-linecap:round;stroke-opacity:.28}
.specline{stroke-width:1.5;stroke-dasharray:1 5;stroke-linecap:round}
.dot{stroke:var(--paper);stroke-width:2}
.fadering{fill:none;stroke:var(--fade);stroke-width:2;stroke-dasharray:3.2 2.4}
.hit{fill:transparent}
.lbl{font-size:10.5px;text-anchor:middle;fill:var(--muted)}
.l-rate{fill:var(--ink);font-weight:600}
.l-snr{fill:var(--faint)}
.leader{stroke:var(--faint);stroke-width:1;fill:none}
.mk{cursor:default;outline:none}
.mk:hover .dot,.mk:focus-visible .dot{stroke:var(--ink)}
.mk:focus-visible .hit{stroke:var(--ink);stroke-width:1;stroke-dasharray:2 2}
.svgwrap:has(.mk:hover) .mk:not(:hover) .dot{opacity:.55}
#tip{position:absolute;pointer-events:none;background:var(--paper);border:1px solid var(--rule);border-radius:6px;box-shadow:0 6px 18px rgba(0,0,0,.14);padding:9px 11px;font-size:12.5px;min-width:220px;z-index:5}
#tip h3{margin:0 0 2px;font-family:var(--mono);font-size:13px;font-weight:600}
#tip .sub{color:var(--muted);margin-bottom:6px}
#tip table{border-collapse:collapse;width:100%;font-family:var(--mono);font-size:12px;font-variant-numeric:tabular-nums}
#tip td{padding:1px 6px 1px 0;text-align:right}#tip td:first-child{text-align:left;color:var(--muted);font-family:var(--sans)}
#tip tr.hl td{color:var(--fadeink);font-weight:600}
#tip .fadenote{margin-top:6px;color:var(--fadeink);font-size:12px}
.bandname.c{font-size:15px}.modname.c{font-size:12.5px}.bar.c{stroke-width:7}.lbl.c{font-size:10px}.lbl.c.l-snr{fill:var(--muted)}
main.c{padding-block:16px 32px}main.c h1{font-size:21px;margin:0 0 2px}main.c .lede{font-size:13.5px;margin:0 0 8px;max-width:none}main.c .key{font-size:12.5px;margin:0 0 8px}
#tip th{font-family:var(--sans);font-weight:600;font-size:10.5px;color:var(--faint);text-align:right;padding:0 6px 2px 0;text-transform:uppercase;letter-spacing:.05em}
.notes{color:var(--muted);font-size:13px;margin-top:16px;max-width:84ch;display:grid;gap:6px}
.notes p{margin:0}
details{margin-top:22px}
summary{cursor:pointer;font-weight:600;font-size:14px}
.twrap{overflow-x:auto;background:var(--paper);border:1px solid var(--rule);border-radius:8px;margin-top:10px}
.twrap table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
.twrap th,.twrap td{padding:5px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}
.twrap th{font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);background:var(--band)}
.twrap td{font-family:var(--mono);font-size:12.5px}
.twrap td.p1{color:var(--muted)}
.twrap td.nm,.twrap td.tl,.twrap th.tl{text-align:left}
.twrap td.tl{font-family:var(--sans)}
.rk{color:var(--faint);font-size:10.5px;margin-left:6px;display:inline-block;min-width:2ch}
@media (prefers-reduced-motion:no-preference){.dot{transition:opacity .12s}}
/* a mode's standing, for each position of the switch: classes on-X / off-X (X: front, niche, standby, beaten, unused) */
.mk .fadering{display:none}
[data-sc=on] .on-niche .fadering,[data-sc=off] .off-niche .fadering{display:inline}
[data-sc=on] .on-beaten .dot,[data-sc=off] .off-beaten .dot{fill:var(--paper);stroke:var(--c)}
.dot{fill:var(--c);transform-box:fill-box;transform-origin:center}
[data-sc=on] .on-standby .dot{transform:scale(.62);opacity:.75}
[data-sc=on] .on-standby .l-snr,[data-sc=on] .on-standby .leader{visibility:hidden}
[data-sc=on] .on-standby .l-rate,[data-sc=on] .on-beaten .l-rate,[data-sc=off] .off-beaten .l-rate{fill:var(--faint);font-weight:400}
[data-sc=on] .on-standby:is(:hover,:focus-visible) .l-snr{visibility:visible}
[data-sc=off] .sclane{opacity:.28}
.cap{fill:var(--muted);font-family:var(--sans)!important;font-size:11px;font-weight:600;text-anchor:middle}
.sw.small{width:7px;height:7px;opacity:.75}
.switch{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;margin:0 0 10px;font-size:13.5px}
.switch>b{font-weight:600}
.switch div{display:inline-flex;border:1px solid var(--rule);border-radius:8px;overflow:hidden;background:var(--paper)}
.switch button{font:inherit;color:var(--muted);background:none;border:0;padding:9px 14px;min-height:40px;cursor:pointer}
.switch button+button{border-left:1px solid var(--rule)}
.switch button[aria-pressed=true]{background:var(--ink);color:var(--paper);font-weight:600}
.switch button:focus-visible{outline:2px solid var(--qpsk);outline-offset:-3px}
.switch output{color:var(--muted)}
[data-sc=on] tr.on-niche td.nm,[data-sc=off] tr.off-niche td.nm{color:var(--fadeink);font-weight:600}
[data-sc=on] tr:is(.on-standby,.on-beaten) td,[data-sc=off] tr:is(.off-unused,.off-beaten) td{color:var(--muted)}
</style></head><body>
<main class="c" data-sc="on">
<h1>Data2G Submode Map, 1.1</h1>
<p class="lede">All {N} HF submodes by band and modulation on one raw-bps axis. Each dot is a code rate: rate above, the AWGN SNR where 10% of bursts fail below. SNR is at peak power (PEP), as the app shows it. Hover a dot for its bps and all four channels.</p>
<div class="switch"><b>Single carrier</b>
<div><button type="button" id="sc-on" aria-pressed="true">On at both stations</button><button type="button" id="sc-off" aria-pressed="false">Off at either</button></div>
<output id="count"></output></div>
<div class="key">
<span><span class="sw" style="background:var(--muted)"></span>Best somewhere, or there for a role</span>
<span><span class="ring"></span>Best only on fading channels</span>
<span><span class="sw small" style="background:var(--muted)"></span>Standby: single carrier beats it, used when that is off</span>
<span><span class="hollow"></span>Beaten on every channel, either way</span>
<span><span class="sw dia" style="background:var(--qpsk)"></span>Polar-coded (acks, short blocks), labeled by name</span>
<span class="stack"><b>3/4</b><span>&#9679;</span><span>AWGN dB</span></span>
</div>
<div class="wrap svgwrap" id="chart">{SVG}<div id="tip" hidden></div></div>
<div class="notes">
<p>Single carrier: the sc5 and sc24 modes send one fast stream of symbols in place of many slow carriers. A session uses them when both stations have them on, as they are by default. A station may be running 1.0, which lacks them, or have them off to save CPU: then the session uses the OFDM modes, as the switch shows. A 2400 Hz session uses sc24, a 500 or 1200 Hz one sc5. The FSK modes are used either way.</p>
<p>SNR: peak envelope power over noise in 2500 Hz, since a transmitter is limited by its peaks. The 1.0 map used average power, so its numbers are lower by each mode's peak over average: about 0.2 to 0.5 dB for FSK, 1.5 to 5 dB for single carrier, 2.5 to 8 dB for OFDM. The table and the hover box give each mode's.</p>
<p>Thresholds: data2g/codes_data/mode_thresholds.json (scripts/ladder_study.py, seed 0, native; 200 trials a point on AWGN, 800 on fading channels). The smallest ARQ data burst (a control codeword plus one data codeword) through the receiver the ARQ uses, its front found but the front's power not counted. MPG, MPP and MPD are ITU-R F.1487 channels: 0.1/0.5, 1/2 and 2/4 Hz Doppler / ms delay. These are simulations.</p>
<p>Frontier: on each channel, a mode is beaten when another mode that its band's session can use, no wider, is at least as fast and at least as robust there, and better in one. Modes with a role (replies, connects, short blocks) are there for that, so they are never marked beaten. This compares bursts, not CPU, and the gear shifter can still choose a mode marked standby.</p>
<p>Raw bps is payload rate without CRC or burst overhead. The FSK modes sit with their nearest band (32-FSK, 2300 Hz wide, at 2400 Hz). Constellations of 32 points and up are learned, not square, and so is single carrier's 16.</p>
</div>
<details><summary>Table view</summary>
<div class="twrap"><table>
<thead><tr><th class="tl">Mode</th><th>Hz</th><th class="tl">Modulation</th><th>Rate</th><th>bps</th><th>Peak/avg dB</th><th>AWGN</th><th>MPG · vs AWGN</th><th>MPP · vs AWGN</th><th>MPD · vs AWGN</th><th class="tl">Single carrier on</th><th class="tl">Single carrier off</th></tr></thead>
<tbody>
{ROWS}
</tbody></table></div>
</details>
</main>
<script>
const D={DATA};
const CHS=["awgn","mpg","mpp","mpd"];
const main=document.querySelector("main"),wrap=document.getElementById("chart"),tip=document.getElementById("tip");
const f=v=>v==null?"\\u2014":v.toFixed(1).replace("-","\\u2212")+" dB";
function show(g){
  const m=g.dataset.m,d=D[m],s=d[main.dataset.sc],sc=d.lane==="Single carrier";
  const cost=c=>c==="awgn"||d.th[c]==null||d.th.awgn==null?"":(d.th[c]-d.th.awgn>=0?"+":"\\u2212")+Math.abs(d.th[c]-d.th.awgn).toFixed(1);
  const rows=CHS.map(c=>`<tr class="${s.is==="niche"&&s.front.includes(c)?"hl":""}"><td>${c.toUpperCase()}</td><td>${f(d.th[c])}</td><td>${cost(c)}</td><td>${s.front.includes(c)?"\\u25CF":"\\u2013"}</td></tr>`).join("");
  const by=s.beat?[...new Set(Object.values(s.beat))]:[];
  const beat=by.length===1?`every channel by ${by[0]}`:s.beat?"every channel: "+CHS.map(c=>`${c.toUpperCase()} by ${s.beat[c]}`).join(", "):"";
  const note={front:s.beat?`Beaten on ${beat}; there for its role`:"",niche:`On the frontier on ${s.front.map(c=>c.toUpperCase()).join(", ")}, not on AWGN`,
    standby:`Standby: used when single carrier is off. Beaten on ${beat}`,beaten:`Beaten on ${beat}`,unused:"Not used: single carrier is off at one station"}[s.is];
  tip.innerHTML=`<h3>${m}</h3><div class="sub">${d.hz} Hz · ${d.mod}${sc?", single carrier":d.polar?" (polar code)":""} · rate ${d.rate} · ${Math.round(d.bps)} bps${d.role?" · "+d.role:""}</div>`+
    `<table><tr><th></th><th>10% point, PEP</th><th>vs AWGN</th><th>frontier</th></tr>${rows}</table>`+
    `<div class="sub" style="margin:6px 0 0">Average power: ${d.peak.toFixed(1)} dB lower</div>`+
    (note?`<div class="${s.is==="niche"?"fadenote":"sub"}" style="margin:4px 0 0;max-width:300px">${note}</div>`:"");
  tip.hidden=false;
  const r=g.getBoundingClientRect(),w=wrap.getBoundingClientRect();
  let x=r.left-w.left+wrap.scrollLeft+r.width/2+14,y=r.top-w.top+r.height/2-20;
  const tw=tip.offsetWidth;
  if(x+tw>wrap.scrollLeft+wrap.clientWidth-8)x=r.left-w.left+wrap.scrollLeft-tw-4;
  const th=tip.offsetHeight;  // the wrap clips: past its bottom, the box goes above the dot
  if(y+th>wrap.clientHeight-4)y=r.top-w.top-th-4;
  tip.style.left=Math.max(4,x)+"px";tip.style.top=Math.max(4,y)+"px";
}
function sc(v){
  main.dataset.sc=v;tip.hidden=true;
  for(const k of["on","off"])document.getElementById("sc-"+k).setAttribute("aria-pressed",k===v);
  const n=w=>Object.values(D).filter(d=>d[v].is===w).length;
  document.getElementById("count").textContent=v==="on"?`${n("standby")} OFDM modes stand by`:`${n("unused")} single-carrier modes are not used`;
}
for(const k of["on","off"])document.getElementById("sc-"+k).addEventListener("click",()=>sc(k));
sc("on");
document.querySelectorAll(".mk").forEach(g=>{
  g.addEventListener("mouseenter",()=>show(g));g.addEventListener("focus",()=>show(g));
  g.addEventListener("mouseleave",()=>tip.hidden=true);g.addEventListener("blur",()=>tip.hidden=true);
});
</script>
</body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="ladder_study's 10%% csv (default: the shipped thresholds)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).write_text(build(load(a.csv)))


if __name__ == "__main__":
    main()
