"""Per-codeword blind PTS: N scrambler seeds a codeword, the sender picks the
combination whose burst clips least, the receiver tries every seed against
the CRC. How much PEP does it buy on top of baseband ACE (#565)?

The receiver decodes once whatever N is: the code is linear, so a codeword
sent under any seed is a codeword, and only the CRC check is repeated.

The freedom is log2(N) bits a codeword over all the symbols it spans, the
same bits per OFDM symbol at any burst length. `--stage bound` turns that
into a limit no search can beat: with K candidate bursts, each distributed
as an unselected one, KL(selected || unselected) <= log K, so the mean clip
noise a symbol is at least its minimum over tilted distributions at that KL.

  bound   clip noise saved at that limit, and as clip headroom at equal noise (n10: the limit is no
          clipping at all, printed as hundreds of dB)
  search  what greedy descent and exhaustive search get of it, and their cost
  decode  codeword failures through the blind receiver, saved per job
  report  the decode jobs' PEP-fair 10% points, against N=1

    uv run --no-sync python -m scripts.blind_pts_study --stage bound
    uv run --no-sync python tools/with_native.py scripts/blind_pts_study.py --stage decode --mode w48-64l-r3/4 \\
        --n 4 --drop 0.5 --out runs/pts   # one job per (mode, N, headroom), side by side; then:
    uv run --no-sync python -m scripts.blind_pts_study --stage report --out runs/pts
"""

from data2g import threads  # noqa: E402

threads.limit(4)

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch

from data2g import codes, constellation, modem
from data2g.channel_torch import CHANNELS, BurstChannel, _analytic
from data2g.config import (DATA_SYMS_PER_FRAME, LEADIN_SAMPLES, LEADOUT_SAMPLES, M, SUBMODES, SYMS_PER_FRAME, ClipConsts)
from data2g.waveform import ofdm

MODES = ("w48-16qam-r1/2", "w48-16qam-r5/6", "w48-64l-r3/4", "w48-256l-r5/8", "n10-256l-r3/4")
# average-power SNRs around each mode's 10% point
GRID = {
    "w48-16qam-r1/2": {"awgn": np.arange(6.5, 9.6, 0.5), "mpd": np.arange(9, 17.1, 1.0)},
    "w48-16qam-r5/6": {"awgn": np.arange(10.5, 14.1, 0.5), "mpd": np.arange(17, 27.1, 1.0)},
    "w48-64l-r3/4": {"awgn": np.arange(14.5, 18.6, 0.5), "mpg": np.arange(18, 28.1, 1.0)},
    "w48-256l-r5/8": {"awgn": np.arange(16, 20.6, 0.5), "mpg": np.arange(19, 29.1, 1.0)},
    "n10-256l-r3/4": {"awgn": np.arange(11, 15.1, 0.5), "mpg": np.arange(20, 30.1, 1.0)},
}


def layout(ch: BurstChannel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cell, owner, pilot) on the (symbol, carrier) grid of a burst's data frames: the index of each data
    cell in burst order (-1: a pilot), the codeword that owns it, and the pilots' values."""
    spec, nc, n_f = ch.spec, ch.nc, ch.n_f
    m = constellation.bits_per_symbol(constellation.load(spec.constellation))
    n_cw = n_f // spec.frames_per_cw
    lab = np.repeat(np.arange(n_cw)[:, None], spec.coded_bits, axis=1)
    own = codes.spread(lab, m, nc=codes.spread_cells(spec))[::m]
    if not ch.sc:
        cell = np.arange(n_f * DATA_SYMS_PER_FRAME * nc).reshape(-1, nc)
        return cell, own[cell], np.zeros(cell.shape, complex)
    cell, pil = np.full((n_f, SYMS_PER_FRAME * nc), -1), np.zeros((n_f, SYMS_PER_FRAME * nc), complex)
    for i, f in enumerate(f for f in range(ch.n_air) if f != ch.kc):
        P, PK, Dc = modem.sc_frame_cells(nc, f)
        pil[i, P] = ch.band.pilot[PK]
        cell[i, Dc] = i * len(Dc) + np.arange(len(Dc))
    cell, pil = cell.reshape(-1, nc), pil.reshape(-1, nc)
    return cell, np.where(cell >= 0, own[cell], -1), pil


def grids(cand: np.ndarray, lay, dev) -> torch.Tensor:
    """(B, N, cells) data points, all codewords under seed v -> (B, N, S, nc) with the pilots in."""
    cell, _, pil = lay
    return torch.tensor(np.where(cell >= 0, cand[..., cell], pil), dtype=torch.complex64, device=dev)


def cost(w: torch.Tensor, A: float) -> torch.Tensor:
    """Energy the clipper would take out, summed over (symbols, samples)."""
    return (w.abs() - A).clamp_min(0).square().sum(dim=(-1, -2))


def greedy(X: torch.Tensor, owner: torch.Tensor, mod: torch.Tensor, A: float, n_cw: int, sweeps: int = 8,
           start: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Coordinate descent, one codeword's seed at a time -> (seeds (B, n_cw), cost (B,), sweeps used)."""
    B = X.shape[0]
    b = torch.arange(B, device=X.device)
    v = torch.zeros(B, n_cw, dtype=torch.long, device=X.device) if start is None else start.clone()
    own = owner.clamp_min(0)
    cur = X.gather(1, v[:, own][:, None])[:, 0]
    w = cur @ mod.T
    for s in range(sweeps):
        old = v.clone()
        for j in range(n_cw):
            d = torch.where(owner == j, X - cur[:, None], 0)
            cw = w[:, None] + d @ mod.T
            k = cost(cw, A).argmin(dim=1)
            v[:, j], w, cur = k, cw[b, k], cur + d[b, k]
        if torch.equal(old, v):
            break
    return v, cost(w, A), s + 1


def greedy_ace(X: torch.Tensor, D: torch.Tensor, owner: torch.Tensor, mod: torch.Tensor, A: float, g: float,
               n_cw: int, sweeps: int = 8) -> torch.Tensor:
    """greedy, scored by what one ACE pass leaves: the clipped cells' error outside each point's cone, on the
    pilots and every carrier (out-of-band noise, which the TX filter takes, not counted). D: X's cones."""
    B = X.shape[0]
    b = torch.arange(B, device=X.device)
    v = torch.zeros(B, n_cw, dtype=torch.long, device=X.device)
    cur, cd = X[:, 0], D[:, 0]
    for _ in range(sweeps):
        old = v.clone()
        for j in range(n_cw):
            x = torch.where(owner == j, X, cur[:, None])
            d = torch.where((owner == j)[..., None], D, cd[:, None])
            w = x @ mod.T
            y = (w * (A / w.abs().clamp_min(1e-9)).clamp(max=1.0)) @ mod.conj() / len(mod)
            k = (y - constellation.ace_project(y, g * x, d)).abs().square().sum(dim=(-1, -2)).argmin(dim=1)
            v[:, j], cur, cd = k, x[b, k], d[b, k]
        if torch.equal(old, v):
            break
    return v


def exhaustive(X, owner, mod, A, n_cw):
    N, own = X.shape[1], owner.clamp_min(0)
    parts = [torch.where(owner == j, X, 0) @ mod.T for j in range(n_cw)]
    pil = torch.where(owner < 0, X[:, 0], 0) @ mod.T
    best = torch.full((len(X),), torch.inf, device=X.device)
    vb = torch.zeros(len(X), n_cw, dtype=torch.long, device=X.device)
    for v in itertools.product(range(N), repeat=n_cw):
        c = cost(pil + sum(p[:, k] for p, k in zip(parts, v)), A)
        up = c < best
        best, vb[up] = torch.where(up, c, best), torch.tensor(v, device=X.device)
    return vb, best, 0


def clip_level(nc: int, headroom: float) -> float:
    return float(np.sqrt(nc) * 10 ** (headroom / 20))


def tilted(c: np.ndarray, bits: float) -> float:
    """min E_q[c] over q with KL(q || empirical c) <= bits, by bisection on the tilt."""
    def at(lam):
        lw = -lam * (c - c.min())
        q = np.exp(lw - lw.max())
        q /= q.sum()
        return float(q @ c), float((q * np.log2(np.maximum(q * len(c), 1e-300))).sum())
    lo, hi = 0.0, 1.0 / c.mean()
    while at(hi)[1] < bits and hi < 1e9 / c.mean():
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if at(mid)[1] < bits else (lo, mid)
    return at(lo)[0]


def stage_bound():
    rng = np.random.default_rng(0)
    print("clip noise saved (dB) and headroom saved at equal clip noise (dB), at the information limit")
    for name in MODES:
        spec = SUBMODES[name]
        b, pts = ofdm.band(spec.band), constellation.load(spec.constellation)
        w = np.abs(rng.choice(pts, (100000, b.nc)) @ b.demod.conj())
        syms = DATA_SYMS_PER_FRAME * spec.frames_per_cw
        hs = np.arange(-4, spec.headroom + 0.01, 0.1)
        e = lambda h: np.square(np.maximum(w - clip_level(b.nc, h), 0)).sum(axis=1)  # noqa: E731
        base = e(spec.headroom)
        for bits, what in [(np.log2(n) / syms, f"N={n}") for n in (4, 16, 256)] + [(4.0, "#572 slm16/s")]:
            c = tilted(base, bits)
            lim = np.array([tilted(e(h), bits) for h in hs[::5]])
            h_eq = np.interp(-base.mean(), -lim, hs[::5])
            print(f"  {name:15s} h={spec.headroom:g} {what:13s} {bits:5.3f} b/sym  noise {10 * np.log10(c / base.mean()):6.2f}"
                  f"  headroom {h_eq - spec.headroom:+.2f}", flush=True)


def random_bursts(ch, lay, N, B, rng):
    pts = constellation.load(ch.spec.constellation)
    return grids(rng.choice(pts, (B, N, ch.n_f * DATA_SYMS_PER_FRAME * ch.nc)), lay, ch.device)


def stage_search(dev, name, B):
    spec = SUBMODES[name]
    rng, syms = np.random.default_rng(1), DATA_SYMS_PER_FRAME * spec.frames_per_cw
    b, pts = ofdm.band(spec.band), constellation.load(spec.constellation)
    mod, A = torch.tensor(b.demod.conj().T, dtype=torch.complex64, device=dev), clip_level(b.nc, spec.headroom)
    # the limit from this layout's own symbols (pilots in): long unselected bursts
    for n_cw, N in ((1, 4), (2, 4), (5, 4), (16, 4), (50, 4), (1, 16), (2, 16), (16, 16), (50, 16), (2, 256)):
        ch = BurstChannel(spec, n_cw * spec.frames_per_cw, device=dev)
        lay = layout(ch)
        own = torch.tensor(lay[1], device=dev)
        base, got, multi, exh, t, sw = [], [], [], [], 0.0, 0
        pool = np.concatenate([(torch.relu((random_bursts(ch, lay, 1, 64, rng)[:, 0] @ mod.T).abs() - A) ** 2).sum(-1)
                               .cpu().numpy() for _ in range(max(1, 400 // len(own)))])
        # per symbol position (pilot count differs), pooled: the KL limit with the mean over positions
        for _ in range(B):
            X = random_bursts(ch, lay, N, 8 if N < 256 else 2, rng)
            base.append(cost(X[:, 0] @ mod.T, A).cpu().numpy())
            t0 = time.time()
            v, c, s = greedy(X, own, mod, A, n_cw)
            c = c.cpu().numpy()
            t, sw = t + time.time() - t0, sw + s
            got.append(c)
            best = c
            for _r in range(7):
                st = torch.randint(0, N, v.shape, device=dev)
                best = np.minimum(best, greedy(X, own, mod, A, n_cw, start=st)[1].cpu().numpy())
            multi.append(best)
            if N ** n_cw <= 1024:
                exh.append(exhaustive(X, own, mod, A, n_cw)[1].cpu().numpy())
        m = np.mean(base)
        db = lambda a: 10 * np.log10(np.mean(a) / m)  # noqa: E731
        lim = tilted(pool.reshape(-1), np.log2(N) / syms * n_cw * syms / len(own))
        print(f"{name} n_cw={n_cw:2d} N={N:3d}: greedy {db(got):6.2f} dB  best of 8 {db(multi):6.2f}  exhaustive "
              f"{db(exh) if exh else np.nan:6.2f}  limit {10 * np.log10(lim / pool.mean()):6.2f}   sweeps {sw / B:.1f}  "
              f"candidates {sw / B * n_cw * N:.0f}", flush=True)


def seeds(slot: int, v: np.ndarray) -> np.ndarray:
    """Seed v's PN9 state at a burst position: position's own XOR v's (PN9 is linear in its state)."""
    return codes.scramble_seed(slot) ^ (v * 0x9D & 0x1FF)


def blind(spec, info: np.ndarray, slot: int, N: int) -> list[bytes]:
    """Decoded info bits -> the payloads whose CRC checks under one of the N seeds."""
    n_crc, nb, out = codes.crc_bits(spec), codes.payload_bytes(spec), []
    for s in seeds(slot, np.arange(N)):
        d = np.packbits((info ^ codes.scrambler(spec.k, int(s)))[: 8 * nb + n_crc]).tobytes()
        if codes._with_crc(d[:nb], n_crc, 0) == d:
            out.append(d[:nb])
    return out


def pick(ch, lay, X, headroom, mod, ace):
    n_cw, own, A = ch.n_f // ch.spec.frames_per_cw, torch.tensor(lay[1], device=X.device), clip_level(ch.nc, headroom)
    if not ace:
        return greedy(X, own, mod, A, n_cw)[0]
    pts = torch.tensor(constellation.load(ch.spec.constellation), dtype=X.dtype, device=X.device)
    dirs = torch.tensor(constellation.ace_dirs(ch.spec.constellation), dtype=X.dtype, device=X.device) if ch.ace \
        else torch.zeros(len(pts), 2, dtype=X.dtype, device=X.device)
    w = X[:, 0] @ mod.T
    y = (w * (A / w.abs().clamp_min(1e-9)).clamp(max=1.0)) @ mod.conj() / len(mod)
    g = float((X[:, 0].conj() * y).real.sum() / X[:, 0].abs().square().sum())
    vs = []
    for x in X.split(5):
        near = torch.stack([(x - p).abs() for p in pts], dim=-1).argmin(dim=-1)
        vs.append(greedy_ace(x, dirs[near] * (own >= 0)[..., None], own, mod, A, g, n_cw))
    return torch.cat(vs)


def sent(ch, lay, X, N, headroom, mod, ace=False):
    """Pick seeds for candidate grids X, transmit -> (audio, data points sent, seeds)."""
    cell, own, _ = lay
    own_t = torch.tensor(own, device=X.device)
    n_cw = ch.n_f // ch.spec.frames_per_cw
    v = pick(ch, lay, X, headroom, mod, ace) if N > 1 else \
        torch.zeros(len(X), n_cw, dtype=torch.long, device=X.device)
    G = X.gather(1, v[:, own_t.clamp_min(0)][:, None])[:, 0].cpu().numpy()
    data = np.empty((len(X), ch.n_f * DATA_SYMS_PER_FRAME * ch.nc), complex)
    data[:, cell[cell >= 0]] = G[:, cell >= 0]
    data = data.reshape(len(X), ch.n_f, DATA_SYMS_PER_FRAME, ch.nc)
    return ch.transmit(torch.tensor(data, dtype=ch.cdtype, device=ch.device)), data, v.cpu().numpy()


def channel_for(spec, n_f, headroom, dev, consts=({}, 1.0, 0.0)):
    return BurstChannel(spec, n_f, device=dev, dtype=torch.float64, clip_consts=consts,
                        clip_setting=(headroom, ofdm.band(spec.band).spec.clip_overshoot, spec.ace))


def calibrate(spec, n_f, N, headroom, dev, mod, ace=False):
    """scripts/clip_constants.py's gain and SDR, with the selection in."""
    sc, modem.SC_BANDS = modem.SC_BANDS, ()
    try:
        ch = channel_for(spec, n_f, headroom, dev)
        lay = layout(ch)
        tx, x, _ = sent(ch, lay, random_bursts(ch, lay, N, 64, np.random.default_rng(101)), N, headroom, mod, ace)
        raw, h, _ = ch.receive(tx, CHANNELS["awgn"])
    finally:
        modem.SC_BANDS = sc
    raw, r = raw.cpu().numpy(), h.cpu().numpy() * x
    g = abs(np.vdot(r, raw) / np.vdot(r, r))
    return ClipConsts({1: g}, g, float(np.mean(np.abs(raw - g * r) ** 2) / np.mean(np.abs(g * r) ** 2)))


def point(snrs, fail, target=0.1):
    """SNR where the failure rate (snr, burst) -> crosses `target`, linear in log rate."""
    p = np.log(np.maximum(fail.mean(axis=1), 1e-4))
    for k in range(len(p) - 1):
        if p[k] >= np.log(target) > p[k + 1]:
            return snrs[k] + (p[k] - np.log(target)) / (p[k] - p[k + 1]) * (snrs[k + 1] - snrs[k])
    return np.nan


def stage_decode(dev, name, B, n_f, Ns, drops, out, ace):
    spec = SUBMODES[name]
    pts = constellation.load(spec.constellation)
    m, n_cw = constellation.bits_per_symbol(pts), n_f // spec.frames_per_cw
    mod = torch.tensor(ofdm.band(spec.band).demod.conj().T, dtype=torch.complex64, device=dev)
    rng = np.random.default_rng(777)
    pay = [[rng.bytes(codes.payload_bytes(spec)) for _ in range(n_cw)] for _ in range(B)]
    for N in Ns:
        for hr in [spec.headroom - d for d in drops if spec.headroom - d > -4]:
            info = np.stack([[[codes.info_bits(spec, p, 0, j) ^ codes.scrambler(spec.k, codes.scramble_seed(j))
                               ^ codes.scrambler(spec.k, int(s)) for j, p in enumerate(pb)
                               for s in [seeds(j, np.array(v))]] for v in range(N)] for pb in pay])
            bits = codes.encode_info(spec, info.reshape(-1, spec.k)).reshape(B * N, n_cw, -1)
            idx = codes.spread(bits, m, nc=codes.spread_cells(spec)).reshape(B * N, -1, m) @ (1 << np.arange(m)[::-1])
            ch = channel_for(spec, n_f, hr, dev, calibrate(spec, n_f, N, hr, dev, mod, ace))
            lay = layout(ch)
            X = grids(pts[idx].reshape(B, N, -1), lay, dev)
            tx = torch.cat([sent(ch, lay, x, N, hr, mod, ace)[0] for x in X.split(20)])
            env2 = _analytic(tx[:, LEADIN_SAMPLES:tx.shape[1] - LEADOUT_SAMPLES]).abs().square()
            peak = float(10 * torch.log10(env2.amax(1).mean() / env2.mean()))
            res = dict(mode=name, ace=ace, N=N, h=hr, peak=peak, sdr=-10 * np.log10(ch.clip_consts[2]))
            for cname, snrs in GRID[name].items():
                fail = np.zeros((len(snrs), B))
                for a, snr in enumerate(snrs):
                    g = torch.Generator(device=dev).manual_seed(9001)
                    for i in range(0, B, 50):
                        y = ch.channel(tx[i:i + 50], CHANNELS[cname], float(snr), g)
                        raw, h, var = ch.receive(y, CHANNELS[cname])
                        soft = constellation.llr(*(q.cpu().numpy().ravel() for q in (raw, h, var)), pts)
                        un = codes.despread(soft.reshape(len(raw), -1), n_cw, m, nc=codes.spread_cells(spec))
                        got, ok = codes.decode_llrs(spec, un.reshape(-1, un.shape[-1]))
                        for r in range(len(got)):
                            q, j = divmod(r, n_cw)
                            hits = blind(spec, got[r].astype(np.uint8), j, N) if ok[r] else []
                            assert len(hits) <= 1, "two seeds pass one CRC"
                            fail[a, i + q] += (hits != [pay[i + q][j]]) / n_cw
                res["fail_" + cname] = fail
            np.savez(out / f"{name.replace('/', '_')}_N{N}_h{hr:g}{'_ace' * ace}.npz", **res)
            print(f"{name} N={N} h={hr:g} done", flush=True)


def stage_report(out):
    """Every saved job against its mode's N=1 job at the mode's own headroom, paired by burst."""
    runs = [dict(np.load(f)) for f in out.glob("*.npz")]
    for name in MODES:
        rows = sorted((r for r in runs if r["mode"] == name), key=lambda r: (r["N"], bool(r.get("ace")), -r["h"]))
        ref = {}
        for r in rows:
            peak = float(r["peak"])
            line = f"{name:15s} N={int(r['N']):3d} {'ace ' if r.get('ace') else 'clip'} h={float(r['h']):4.1f} peak {peak:5.2f} SDR {float(r['sdr']):5.2f}"
            for cname, snrs in GRID[name].items():
                fail = r["fail_" + cname]
                B = fail.shape[1]
                th = point(snrs, fail) + peak
                bt = np.array([point(snrs, fail[:, q]) for q in np.random.default_rng(5).integers(0, B, (400, B))]) + peak
                ref.setdefault(cname, (th, bt))
                line += f" | {cname} {th:5.2f} ({th - ref[cname][0]:+.2f} +-{np.nanstd(bt - ref[cname][1]):.2f})"
            print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("bound", "search", "decode", "report"), default="bound")
    ap.add_argument("--mode", default="w48-64l-r3/4")
    ap.add_argument("--bursts", type=int, default=200, help="decode: bursts a point; search: batches of 8")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--n", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--drop", type=float, nargs="+", default=[0, 0.5, 1, 2], help="headrooms tried, dB under the mode's")
    ap.add_argument("--ace", action="store_true", help="decode: pick by what ACE leaves, not by clipped energy")
    ap.add_argument("--out", type=Path, default=Path("runs/pts"))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.device != "cpu":
        torch.cuda.set_per_process_memory_fraction(0.25)
    with torch.no_grad():
        if a.stage == "bound":
            stage_bound()
        elif a.stage == "search":
            stage_search(a.device, a.mode, a.bursts)
        elif a.stage == "report":
            stage_report(a.out)
        else:
            a.out.mkdir(parents=True, exist_ok=True)
            stage_decode(a.device, a.mode, a.bursts, a.frames, a.n, a.drop, a.out, a.ace)


if __name__ == "__main__":
    main()
