"""Chat latency, arm b against arm a (chat.sh's json): per cell the mean over seeds of each session's mean latency, a
message never delivered counted as the horizon's 600 s. python chat_paired.py a.json b.json"""
import json, sys
from collections import defaultdict
import numpy as np

a, b = ({(c, s, k): np.mean([600.0 if x is None else x for x in lat]) for c, s, k, lat, *_ in json.load(open(p)) if lat}
        for p in sys.argv[1:3])
by = defaultdict(list)
for k in a:
    if k in b:
        by[k[:2]].append((a[k], b[k]))
for (c, s), v in by.items():
    v = np.array(v); d = v[:, 1] - v[:, 0]
    print(f"{c}:{s:g}".ljust(12), f"{len(v):3d} seeds  {v[:, 0].mean():6.2f} -> {v[:, 1].mean():6.2f} s  {d.mean():+6.2f} (SE {d.std(ddof=1) / len(d) ** .5:.2f})")
