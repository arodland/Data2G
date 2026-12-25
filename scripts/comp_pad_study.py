"""What the zero padding of raw codewords costs in compression's history (docs/arq.md §9a):
two real link.Stations over a lossless fake PHY, one fixed mode, every message drained before
the next is written (the most padding a session can hold), once with the padding in the
history (link.HIST_PAD, as shipped) and once without, on the same messages.

    .venv/bin/python -m scripts.comp_pad_study CORPUS_DIR   # from the repo root

CORPUS_DIR: irc*.json (common-pile/ubuntu_irc_filtered) and enron*.json (SetFit/enron_spam, test
split), as the Hugging Face datasets-server's /rows returns them.
"""

import gzip
import json
import random
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import linksim  # noqa: E402

from data2g.arq import frames as F  # noqa: E402
from data2g.arq import link as L  # noqa: E402
from data2g.arq.modes import MODES, burst_seconds  # noqa: E402

assert Path(L.__file__).is_relative_to(ROOT), L.__file__
SEEDS = range(1000, 1400)
N_CW = 10  # slots a burst may take
STUDY_MODES = ("fsk16r25-r1/2", "n10-qpsk-r1/3", "qpsk-r1/2", "qpsk-r3/4", "n10-256l-r3/4", "w48-16qam-r5/6")


def rows(d, pat):
    return [r["row"] for f in sorted(Path(d).glob(pat)) for r in json.loads(f.read_text())["rows"]]


def corpora(d):
    irc = [ln for r in rows(d, "irc*.json")
           for ln in re.findall(r"^\[\d\d:\d\d\] <[^>]+> (.+)$", r["text"], re.M)]
    mail = [r["message"] for r in rows(d, "enron*.json") if r["label"] == 0 and len(r["message"] or "") >= 200]
    return [(x + "\r\n").encode() for x in irc], [x.encode()[:8000] for x in mail]


def scenarios(rng, irc, mail):
    """name -> (messages exchanged first, uncounted; messages counted); a writes the even ones, b the odd."""
    i = rng.randrange(len(irc) - 200)
    chat = irc[i:i + 100]
    m = rng.sample(mail, 6)
    binary = Path("/bin/true").read_bytes()
    j = rng.randrange(len(binary) - 3000)
    return {
        "bulk text, one write": ([], [b"\r\n".join(m), b""]),
        "chat": ([], chat),
        "mail, one at a time": ([], [x for k in m for x in (k, b"")]),
        "mail after chat": (chat, [m[0], b""]),
        "chat and mail mixed": ([], [x for n, k in enumerate(m) for x in (*chat[12 * n:12 * n + 12], k, b"")]),
        "gzipped mail after chat": (chat, [gzip.compress(m[0], mtime=0), b""]),
        "ELF piece after chat": (chat, [binary[j:j + 3000], b""]),
    }


class Rx:
    def __init__(self, burst):
        self.burst, self.submode, self.n_cw = burst, burst.submode, len(burst.slots)

    def decode(self, i, mask_id, rv, key):
        s = self.burst.slots[i]
        assert (mask_id, rv) == (s.mask_id, s.rv)
        return s.payload

    def forget(self, key):
        pass


def session(mode, first, counted):
    st = [L.Station(d, linksim.FixedPolicy(mode, N_CW), master=d == 0) for d in (0, 1)]
    c, turn = Counter(), 0

    def go(count):
        nonlocal turn
        tx, rx = st[turn], st[1 - turn]
        n0 = tx.tx.next
        burst = tx.build()
        if turn == 1:
            tx.answered()
        assert rx.handle(Rx(burst))
        new = tx.tx.next - n0  # lossless: every data codeword is new, in a slot or inlined
        if count and new:
            slots = sum(s.mask_id[2] < F.SEQ_MOD for s in burst.slots)
            c["slots"] += slots
            c["inl"] += new - slots
            c["air_ms"] += round(1e3 * burst_seconds(MODES[mode], len(burst.slots)))
        turn = 1 - turn

    for count, msgs in ((False, first), (True, counted)):
        for n, msg in enumerate(msgs):
            if not msg:
                continue
            w = n % 2
            while turn != w:
                go(count)
            st[w].write(msg)
            got = bytearray()
            while st[w].tx.pending():
                go(count)
                got += st[1 - w].read()
            assert bytes(got) == msg
    return c


def job(a):
    d, seed, mode = a
    irc, mail = corpora(d)
    out = {}
    for name, (first, counted) in scenarios(random.Random(seed), irc, mail).items():
        r = []
        for L.HIST_PAD in (True, False):
            r.append(session(mode, first, counted))
        out[name] = r
    return mode, out


def main():
    d = sys.argv[1]
    tot = {}
    with Pool(12) as p:
        for mode, out in p.imap_unordered(job, [(d, s, m) for m in STUDY_MODES for s in SEEDS]):
            for name, (x, y) in out.items():
                tot.setdefault((name, mode), []).append((x, y))
    print(f"{len(SEEDS)} seeds; padding in the history -> left out; airtime: bursts carrying data")
    for name in dict.fromkeys(k[0] for k in tot):
        print(f"\n{name}\n{'':17s}{'B/cw':>5s}{'data slots':>16s}{'':8s}{'inlined':>12s}{'airtime s':>18s}{'':8s} seeds better/worse")
        for mode in STUDY_MODES:
            r = tot[name, mode]
            s = [[sum(q[i][k] for q in r) for i in (0, 1)] for k in ("slots", "inl", "air_ms")]
            pc = [100 * (b / a - 1) if a else 0.0 for a, b in s]
            dn = [q[1]["air_ms"] - q[0]["air_ms"] for q in r]
            print(f"{mode:17s}{linksim.codes.payload_bytes(MODES[mode]):5d}{s[0][0]:8d}{s[0][1]:8d} {pc[0]:+6.2f}%"
                  f"{s[1][0]:6d}{s[1][1]:6d}{s[2][0] / 1e3:9.0f}{s[2][1] / 1e3:9.0f} {pc[2]:+6.2f}%"
                  f"   {sum(x < 0 for x in dn)}/{sum(x > 0 for x in dn)}")


if __name__ == "__main__":
    main()
