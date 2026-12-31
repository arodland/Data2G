"""ardop_collect.py <ardop_sweep.sh's out dir>: make_charts.py's arrays (the middle 3 of 5; fewer: all of them, with the count), and a table of what failed."""
import json,re,sys,statistics as st
from collections import defaultdict
from pathlib import Path
D=Path(sys.argv[1]); got=defaultdict(dict); note=[]; peaks=defaultdict(list); t=0
for d in sorted(D.glob("*_*dB_*B")):
    ch,snr,bw=re.match(r"(\w+?)_(-?\d+)dB_(\d+)_",d.name).groups()
    rs=[json.loads(p.read_text()) for p in sorted(d.glob("seed*/result.json"),key=lambda p:int(p.parent.name[4:]))]
    ok=sorted(r["bpm"] for r in rs if r["phase"]=="done"); bad=[r for r in rs if r["phase"]!="done"]; t+=sum(r["t"] for r in rs)
    use=ok[1:-1] if len(ok)==5 else ok
    if use: got[bw,ch][int(snr)]=(round(st.mean(use)),len(ok),len(rs))
    peaks[bw,int(snr)]+=[r["levels"]["a"]["peak"] for r in rs]
    note.append(f"{bw} {ch:4} {snr:>3}: {len(ok)}/{len(rs)} done"+(f"  spread {ok[0]:.0f}..{ok[-1]:.0f}" if ok else "")+("  failed: "+", ".join(f"{r['phase']} {r.get('delivered','')} B at {r['t']:.0f} s exact={r.get('exact')}" for r in bad) if bad else ""))
for bw in ("2400","500"):
    print(f"--- {bw}")
    for ch in ("awgn","mpg","mpp"):
        L=[]
        for s in sorted(got[bw,ch],reverse=True):
            v,n,m=got[bw,ch][s]; L.append(f"[{s}, {v}]" if n==m==5 else f'[{s}, {v}, {n}, "{n} of {m} transfers completed"]')
        print(f'"{ch.upper()}": "ardop": [{", ".join(L)}],')
print("\n".join(note)); print("peaks by snr:",{k:round(max(v),3) for k,v in sorted(peaks.items())}); print(f"{t/3600:.1f} h of transfers")
G=[(sum(r["levels"][s]["gaps"] for s in ("a_rx","b_rx")),sum(r["levels"][s]["blocks"] for s in ("a_rx","b_rx")),str(p.parent)) for p in D.glob("*/*/result.json") for r in [json.loads(p.read_text())] if "gaps" in r["levels"]["a_rx"]]
print(f"noise dropouts: {sum(g for g,_,_ in G)} of {sum(b for _,b,_ in G)} blocks of 0.1 s; worst",sorted(G,reverse=True)[:4])
E=[(sum(int(x.split()[8]) for x in p.read_text().splitlines() if len(x.split())>9 and x.split()[8].isdigit() and x.split()[1].isdigit()),str(p.parent)) for p in D.glob("*/*/pw-top.txt")]
print("xruns: worst",sorted(E,reverse=True)[:5])
