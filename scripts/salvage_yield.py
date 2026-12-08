"""What a data burst whose control was lost still held (#362): real-modem ARQ
sessions (scripts/loss_study.py's cells), with every data burst the
receiving Station discarded for its control audited against what was sent.
Nothing is salvaged: the sessions run as master does. Per discarded burst:

  hits       data slots that converged alone to the codeword sent (what a
             salvage could verify), of them those the receiver still lacked
  mapping    whether the receiver's own state names the burst's slot-to-seq
             mapping (link.Station.expect's three K, or any snapshot and K)
  follow-up  what its sender sent next (the identical repeat, a poll, ...)
             and whether that control was read
  repeat     with the repeat's control read: the slots the first copy
             adds, as a kept codeword or combined with the repeat's soft bits

Truth comes from the sender's burst, so every count is an upper bound on
what a receiver could verify. Run the Station in Python (the audit reads it):

    DATA2G_PEP_REF_DB=5 python tools/with_native.py --skip arq --dd-budget inf \\
        scripts/salvage_yield.py --out runs/salvage_yield.jsonl --policy shift+cpm
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import copy
import json
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from data2g import codes
from data2g.arq import frames as F
from data2g.arq import link as LK
from data2g.arq import phy as PHY
from data2g.arq.modes import MODES

sys.path.insert(0, str(Path(__file__).parent))
import linksim as L  # noqa: E402
import phy_session as G  # noqa: E402

CELLS = [("mpp", -14.0), ("mpp", -12.0), ("mpp", -10.0), ("mpp", -8.0), ("mpd", -13.0), ("mpd", -10.0),
         ("mpg", -10.0), ("mpg", -6.0)]  # PR #365's fresh-seed confirmation cells


def _handle(self, rx, _orig=LK.Station.handle):
    """Station.handle, with the audit told what the receiver held before the
    burst and whether its control was read."""
    audit = getattr(rx, "_audit", None)
    before = audit and audit.before(self)
    ok = _orig(self, rx)
    if audit:
        audit.after(self, ok, before)
    return ok


LK.Station.handle = _handle


def is_data(burst) -> bool:
    """A session's ARQ burst with data slots (not a connect frame, a poll or an ACK)."""
    return burst.slots[0].mask_id[0] != 0 and any(s.mask_id[2] < F.SEQ_MOD for s in burst.slots)


def mappings(st, n_data: int) -> tuple[set, set]:
    """The slot-to-seq mappings of a data burst of `n_data` data slots that
    the receiver `st` can name without its control: (those of Station.expect's
    three K on its latest snapshot, those of any snapshot it holds and any K).
    New codewords start where expect() puts them."""
    nxt = max(st._peer_next or 0, st.rx.cum, max(st.rx.buf, default=-1) + 1)

    def missing(snap):
        return [] if snap is None else [s for s in range(snap[0], nxt) if s not in snap[1]]

    def maps(snap, ks):
        m = missing(snap)
        return {tuple(m[:k] + list(range(nxt, nxt + n_data - k))) for k in ks if k <= min(len(m), n_data)}

    latest = st._snapshots.get(st._latest)
    n = len(missing(latest))
    narrow = maps(latest, {min(n, n_data), min(n + 1, n_data), 0})
    wide = set(narrow)
    for snap in st._snapshots.values():
        wide |= maps(snap, range(n_data + 1))
    return narrow, wide


class Audit:
    """One received burst's audit: `phy` is the YieldPhy, `burst` what was sent, `r` what was received."""

    def __init__(self, phy, burst, r, store, row):
        self.phy, self.burst, self.r, self.store, self.row = phy, burst, r, store, row

    def before(self, st) -> dict:
        return dict(cum=st.rx.cum, buf=set(st.rx.buf), epoch=st._peer_epoch, maps=None)

    def after(self, st, ok: bool, before: dict):
        phy, burst, row = self.phy, self.burst, self.row
        row["ctl_read"] = ok
        sender = burst.slots[0].mask_id[1] & 1
        prev = phy.open.get(sender)
        if prev is not None and prev.get("follow_burst") is burst and "follow_read" not in prev["row"]:
            prev["row"]["follow_read"] = ok
            if ok and prev["burst"] is burst:
                self._repeat(st, prev)
        if ok or not is_data(burst):
            return
        # a data burst discarded for its control
        spec = MODES[burst.submode]
        arx = PHY.ModemRx(self.r, {})
        slots = []
        for i, s in enumerate(burst.slots):
            if s.mask_id[2] >= F.SEQ_MOD:
                continue
            seq = LK.unwrap(s.mask_id[2], before["cum"])
            conv = bool(arx.converged(i))
            hit = conv and s.payload in arx.raw(i)  # converged to the codeword sent: its CRC checks under its mask
            fresh = before["cum"] <= seq < before["cum"] + F.WINDOW and seq not in before["buf"]
            slots.append(dict(slot=i, seq=seq, rv=s.rv, comp=bool(s.mask_id[1] & 2), conv=conv, hit=hit, fresh=fresh,
                              epoch_ok=(s.mask_id[1] >> 2) == before["epoch"] % LK.EPOCH_MOD))
        narrow, wide = mappings(st, len(slots))
        true_map = tuple(s["seq"] for s in slots)
        row.update(event=True, crc=codes.crc_bits(spec), payload=codes.payload_bytes(spec), slots=slots,
                   map_expect=true_map in narrow, map_any=true_map in wide, n_maps=len(wide))
        phy.open[sender] = dict(row=row, burst=burst, r=self.r, slots=slots)

    def _repeat(self, st, prev: dict):
        """The identical repeat of a discarded burst, its control read and its
        data taken: what the first copy adds, per slot the receiver still lacks."""
        key_store = self.store
        out = []
        for s in prev["slots"]:
            seq = s["seq"]
            if seq < st.rx.cum or seq in st.rx.buf:
                continue  # the repeat alone (with what was stored before) delivered it
            slot = self.burst.slots[s["slot"]]
            got = "kept" if s["hit"] else None
            if got is None:
                # the receiver's soft bits for this seq (the repeat's included), plus the first copy's
                key = (st.peer, seq)
                try:
                    store = {key: copy.deepcopy(key_store[key])} if key in key_store else {}
                    if PHY.ModemRx(prev["r"], store).decode(s["slot"], slot.mask_id, slot.rv, key) == slot.payload:
                        got = "combined"
                except Exception as e:  # counted and shown: a combine the audit could not try
                    got = f"error {type(e).__name__}: {e}"[:80]
            out.append(dict(seq=seq, rv=s["rv"], got=got))
        prev["row"]["repeat_adds"] = out


class YieldPhy(G.RealPhy):
    def __init__(self, ch, rows, tag):
        super().__init__(ch)
        self.rows, self.tag = rows, tag
        self.open = {}  # sender -> its latest data burst discarded for its control, awaiting its follow-up

    def send(self, burst, t0):
        x = PHY.tx_audio(burst)
        end = t0 + len(x) / G.FS
        sender = burst.slots[0].mask_id[1] & 1
        core = F.Core.unpack(burst.slots[0].payload)
        data = is_data(burst)
        row = dict(self.tag, t=round(t0, 2), sender=sender, submode=burst.submode, n_cw=len(burst.slots), data=data,
                   air_s=round(end - t0, 2))
        self.rows.append(row)
        prev = self.open.get(sender)
        if prev is not None and "follow" not in prev["row"]:  # the sender's next burst after a discarded one
            prev["row"]["follow"] = ("repeat" if burst is prev["burst"] else "poll" if core.ftype == F.PROBE
                                     else "data" if data else "ctl")
            prev["follow_burst"] = burst
        rx_station = self.listen(burst, t0, end)
        r = self.hear(x, t0, rx_station)
        noise = self.heard_noise(rx_station, r, t0, end)
        got = self.nod_heard(rx_station, t0, end)
        if got is not None:
            row["heard"] = "nod"
            return got
        if burst.nod is not None or r is None:
            row["heard"] = "missed"
            return end, None, None, None
        row["heard"] = "ok" if r["spec"].name == burst.submode and r["n_cw"] == len(burst.slots) else "header"

        def make_rx(store, stats, rng):
            rx = PHY.ModemRx(r, store)
            if row["heard"] == "ok":
                rx._audit = Audit(self, burst, r, store, row)
            return rx
        return end, (G.header_time(r, t0), r["spec"].name, r["n_cw"]), make_rx, dict(PHY.measure(r), noise=noise)


def one(args):
    chan, snr, seed, horizon, policy, cap, writer = args
    rows = []
    ch = G.ContinuousChannel(chan, snr, seed, horizon)
    tag = dict(channel=chan, snr=snr, seed=seed)
    steps = [(writer, *st[1:]) for st in L.WORKLOADS["bulk"](random.Random(seed + 7))]
    res = L.run(L.make_policy(policy), L.make_policy(policy), None, steps,
                seed=seed, horizon=horizon, phy=YieldPhy(ch, rows, tag), cap=cap)
    rows.append(dict(tag, run=True, delivered=res["delivered"], horizon=horizon, timeouts=res["timeouts"]))
    return rows


def summarize(path):
    cells = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        cells[(r["channel"], r["snr"])].append(r)
    tot = defaultdict(int)
    for k in sorted(cells):
        rs = cells[k]
        runs = [r for r in rs if r.get("run")]
        data = [r for r in rs if r.get("data")]
        read = [r for r in data if r.get("ctl_read")]
        ev = [r for r in rs if r.get("event")]
        delivered = sum(r["delivered"] for r in runs)
        c = defaultdict(int)
        for e in ev:
            fresh = [s for s in e["slots"] if s["fresh"] and s["epoch_ok"]]
            hits = [s for s in fresh if s["hit"]]
            n, b = len(hits), len(hits) * e["payload"]
            c["slots"] += len(e["slots"])
            c["fresh"] += len(fresh)
            c["conv"] += sum(s["conv"] for s in e["slots"])
            c["stray"] += sum(s["conv"] and not s["hit"] for s in e["slots"])
            c["one_slot"] += len(e["slots"]) == 1
            c["ev_hit"] += n > 0
            c["B_all"] += b  # PR #365's scan, at its best
            c["B_crc32"] += b * (e["crc"] == 32)
            c["B_pair"] += b * (e["crc"] == 32 or n >= 2)
            c["B_pair_expect"] += b * (e["map_expect"] and (e["crc"] == 32 or n >= 2))
            c["B_pair_any"] += b * (e["map_any"] and (e["crc"] == 32 or n >= 2))
            c["map_expect"] += e["map_expect"]
            c["map_any"] += e["map_any"]
            c["n_maps"] += e["n_maps"]
            follow = e.get("follow", "none")
            c["f_" + follow] += 1
            c["f_" + follow + "_read"] += bool(e.get("follow_read"))
            c["B_f_" + follow] += b
            if follow == "repeat" and e.get("follow_read"):
                adds = e.get("repeat_adds", [])
                c["B_rep_hits"] += b
                c["B_rep_kept"] += sum(a["got"] == "kept" for a in adds) * e["payload"]
                c["B_rep_comb"] += sum(a["got"] == "combined" for a in adds) * e["payload"]
                c["rep_err"] += sum(str(a["got"]).startswith("error") for a in adds)
                c["rep_lack"] += len(adds)
        for kk, v in c.items():
            tot[kk] += v
        tot["delivered"] += delivered
        tot["events"] += len(ev)
        tot["data"] += len(data)
        _print(f"{k[0]} {k[1]:+.0f} dB ({len(runs)} seeds, {delivered * 8 / max(sum(r['horizon'] for r in runs), 1):.0f} bps)",
               c, delivered, len(ev), len(data), len(read))
    if len(cells) > 1:
        _print("all cells", tot, tot["delivered"], tot["events"], tot["data"], None)


def _print(title, c, delivered, n_ev, n_data, n_read):
    pct = lambda b: f"{100 * b / max(delivered, 1):.2f}%"  # noqa: E731
    print(f"\n== {title}: {n_data} data bursts heard or not"
          + (f", {n_read} controls read" if n_read is not None else "") + f", {n_ev} discarded for their control")
    if not n_ev:
        return
    print(f"  slots {c['slots']} ({c['one_slot']} bursts of one data slot), still lacked {c['fresh']}, "
          f"converged {c['conv']} ({c['stray']} to another codeword); bursts with a hit {c['ev_hit']}")
    print(f"  mapping named by expect() {c['map_expect']}/{n_ev}, by any snapshot and K {c['map_any']}/{n_ev} "
          f"(mean {c['n_maps'] / n_ev:.1f} candidates)")
    print(f"  hit bytes, of delivered: all {pct(c['B_all'])} | CRC-32 only {pct(c['B_crc32'])} | "
          f"32-bit rule {pct(c['B_pair'])} (mapping from expect {pct(c['B_pair_expect'])}, any {pct(c['B_pair_any'])})")
    print("  follow-up: " + "  ".join(f"{f} {c['f_' + f]} (read {c['f_' + f + '_read']}, hits {pct(c['B_f_' + f])})"
                                     for f in ("repeat", "poll", "data", "ctl", "none") if c["f_" + f]))
    print(f"  repeat read: hits {pct(c['B_rep_hits'])}, of them still lacked after it {pct(c['B_rep_kept'])}; "
          f"combining adds {pct(c['B_rep_comb'])} ({c['rep_lack']} slots lacked, {c['rep_err']} audit errors)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/salvage_yield.jsonl")
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--horizon", type=float, default=600.0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--cap", type=int, default=2, choices=(0, 1, 2), help="bandwidth cap code (modes.CAP_HZ)")
    ap.add_argument("--policy", default="shift+cpm")
    ap.add_argument("--cells", default=None, help="channel:snr,... (default CELLS)")
    ap.add_argument("--callee-sends", action="store_true", help="the callee sends the bulk data (default the caller)")
    a = ap.parse_args()
    if G.PEP_REF_DB is None:
        ap.error("DATA2G_PEP_REF_DB is unset: set it (5: noise against each burst's peak)")
    if LK.Station.handle is not _handle:
        ap.error("link.Station is substituted: run tools/with_native.py with --skip arq")
    cells = [(f[0], float(f[1])) for f in (x.split(":") for x in a.cells.split(","))] if a.cells else CELLS
    jobs = [(c, s, seed, a.horizon, a.policy, a.cap, "b" if a.callee_sends else "a") for c, s in cells
            for seed in range(a.seed0, a.seed0 + a.seeds)]
    with Pool(a.jobs) as pool, open(a.out, "w") as f:
        for rows in pool.imap_unordered(one, jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
    summarize(a.out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        summarize(sys.argv[2])
    else:
        main()
