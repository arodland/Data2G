"""Genie-aided SLM (Selected Mapping) PAPR-reduction study with scattered pilots
and optional per-symbol baseband Voronoi ACE (issue #572, stacked on #565).

Stage 1 (`--stage 1`): SDR / effSDR / PAPR(99.99%) / peak_db sweep across modes,
candidate counts C in {1, 4, 16, 64}, per-symbol vs per-frame selection, and
clip headrooms.
Stage 2 (`--stage 2`): Real PEP-fair 10% BLER threshold sweep (AWGN, MPD, MPG)
with paired seeds and real LDPC decoding, reporting avg-power threshold + peak_db.

    uv run --no-sync python scripts/slm_ace_study.py --stage 1
    uv run --no-sync python tools/with_native.py scripts/slm_ace_study.py --stage 2 --bursts 200
"""

from data2g import threads  # noqa: E402

threads.limit(4)

import argparse
import time

import numpy as np
import torch

from data2g import codes, config, constellation, modem
from data2g.channel_torch import CHANNELS, BurstChannel, _analytic
from data2g.channel_torch import llr as torch_llr
from data2g.config import DATA_SYMS_PER_FRAME, LEADIN_SAMPLES, LEADOUT_SAMPLES, M, NSYM, SUBMODES, SYMS_PER_FRAME
from data2g.waveform import ofdm

N_F = 8  # 8 frames per burst (clip_constants length)


def slm_select_torch(X0: torch.Tensor, is_data: torch.Tensor | None, mod_bb: torch.Tensor,
                     pats: torch.Tensor, per: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Select lowest-peak baseband complex envelope candidate per symbol or per frame.
    X0: (B, n_sym, nc) complex (data + scattered pilots if sc, else data only).
    is_data: (n_sym, nc) bool mask of data cells (pilots stay unrotated), or None (all data).
    mod_bb: (M, nc) complex IFFT matrix exp(+2j*pi*bb*n/FS).
    pats: (C, nc) complex unit-magnitude phase patterns (pats[0] == 1).
    per: "symbol" or "frame".
    Returns (X_sel, chosen_pats_per_cell) of shape (B, n_sym, nc).
    """
    C = pats.shape[0]
    if C == 1:
        return X0, torch.ones_like(X0)
    B, n_sym, nc = X0.shape
    X_sel = torch.empty_like(X0)
    P_sel = torch.empty_like(X0)
    step = max(1, 64 // max(1, C // 8))
    if is_data is not None:
        cand_pats = torch.where(is_data[None, :, :], pats[:, None, :],
                                torch.ones(1, 1, 1, dtype=pats.dtype, device=pats.device))
        for i in range(0, B, step):
            xb = X0[i:i + step]
            cand = xb[:, None, :, :] * cand_pats[None, :, :, :]
            peaks = torch.einsum("bcjn,mn->bcjm", cand, mod_bb).abs().amax(dim=-1)
            if per == "symbol":
                k = peaks.argmin(dim=1)
            else:
                spf = SYMS_PER_FRAME
                kf = peaks.reshape(len(xb), C, n_sym // spf, spf).amax(dim=-1).argmin(dim=1)
                k = kf.repeat_interleave(spf, dim=1)
            idx = k[:, None, :, None].expand(-1, 1, -1, nc)
            X_sel[i:i + step] = cand.gather(1, idx)[:, 0]
            P_sel[i:i + step] = cand_pats[None].expand(len(xb), -1, -1, -1).gather(1, idx)[:, 0]
        return X_sel, P_sel
    for i in range(0, B, step):
        xb = X0[i:i + step]
        cand = xb[:, None, :, :] * pats[None, :, None, :]
        peaks = torch.einsum("bcjn,mn->bcjm", cand, mod_bb).abs().amax(dim=-1)
        if per == "symbol":
            k = peaks.argmin(dim=1)
        else:
            spf = DATA_SYMS_PER_FRAME
            kf = peaks.reshape(len(xb), C, n_sym // spf, spf).amax(dim=-1).argmin(dim=1)
            k = kf.repeat_interleave(spf, dim=1)
        idx = k[:, None, :, None].expand(-1, 1, -1, nc)
        X_sel[i:i + step] = cand.gather(1, idx)[:, 0]
        P_sel[i:i + step] = pats[k]
    return X_sel, P_sel


def _bb_ace_torch(X_sel: torch.Tensor, D0: torch.Tensor, ch: BurstChannel,
                  mod_bb: torch.Tensor, demod_bb: torch.Tensor) -> torch.Tensor:
    """3-pass per-symbol complex baseband ACE on SLM-selected symbols."""
    m = constellation.bits_per_symbol(constellation.load(ch.spec.constellation))
    A = float(np.sqrt(ch.nc) * 10.0 ** (ch.headroom / 20.0))
    ace_bb_gain = getattr(config, "ace_bb_gain", None)
    gs = ace_bb_gain(m, ch.headroom) if ace_bb_gain is not None else None
    Xc = X_sel.clone()
    for i, k in enumerate(ch.overshoot):
        xc = torch.einsum("bjc,mc->bjm", Xc, mod_bb)
        mag = xc.abs()
        over = mag > A
        if not over.any():
            break
        scale = torch.where(over, A / mag.clamp_min(1e-12), torch.ones_like(mag))
        if k != 1.0:
            scale = scale ** k
        Yc = torch.einsum("bjm,cm->bjc", xc * scale, demod_bb)
        g = gs[i] if (gs is not None and i < len(gs)) else (
            (X_sel.conj() * Yc).real.sum() / X_sel.abs().pow(2).sum().clamp_min(1e-30)).item()
        Xc = constellation.ace_project(Yc, g * X_sel, D0)
    return Xc


def _tx_cond(ch: BurstChannel, x: torch.Tensor, use_ace: bool) -> torch.Tensor:
    if use_ace and hasattr(config, "ace_bb_gain"):
        return ch.tx_condition(x, power_ref=0.5 * ch.nc, use_bb_ace=True)
    return ch.tx_condition(x)


def transmit_slm(ch: BurstChannel, data: torch.Tensor, C: int, per: str, pats: torch.Tensor,
                 use_ace: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Transmit `data` (B, n_f, 5, nc) with SLM (C candidates, per symbol/frame)
    and optional baseband Voronoi ACE. Returns (tx_audio, rot_per_data_cell)."""
    b = data.shape[0]
    frames = [f for f in range(ch.n_air) if f != ch.kc]
    mod_bb = torch.tensor(ch.band.demod.conj().T, dtype=ch.cdtype, device=ch.device)
    demod_bb = torch.tensor(ch.band.demod / M, dtype=ch.cdtype, device=ch.device)
    if ch.sc:
        pilot = torch.tensor(ch.band.pilot, dtype=ch.cdtype, device=ch.device)
        X6 = torch.zeros(b, ch.n_f, SYMS_PER_FRAME * ch.nc, dtype=ch.cdtype, device=ch.device)
        is_data6 = torch.zeros(ch.n_f, SYMS_PER_FRAME * ch.nc, dtype=torch.bool, device=ch.device)
        df = data.reshape(b, ch.n_f, -1)
        for i, f in enumerate(frames):
            P, PK, Dc = modem.sc_frame_cells(ch.nc, f)
            X6[:, i, P] = pilot[PK]
            X6[:, i, Dc] = df[:, i]
            is_data6[i, Dc] = True
        X0 = X6.reshape(b, -1, ch.nc)
        X_sel, P_sel = slm_select_torch(X0, is_data6.reshape(-1, ch.nc), mod_bb, pats, per)
        P6 = P_sel.reshape(b, ch.n_f, -1)
        rot_d = torch.stack([P6[:, i, modem.sc_frame_cells(ch.nc, f)[2]].reshape(b, DATA_SYMS_PER_FRAME, ch.nc)
                             for i, f in enumerate(frames)], dim=1)
        if use_ace:
            sent_d = data.reshape(b, -1, ch.nc)
            dirs_d = torch.cat([ch.dirs[(s[..., None] - ch.points).abs().argmin(dim=-1)]
                                for s in sent_d.split(32)]) * rot_d.reshape(b, -1, ch.nc, 1)
            D6 = torch.zeros(b, ch.n_f, SYMS_PER_FRAME * ch.nc, 2, dtype=ch.cdtype, device=ch.device)
            dr = dirs_d.reshape(b, ch.n_f, -1, 2)
            for i, f in enumerate(frames):
                _, _, Dc = modem.sc_frame_cells(ch.nc, f)
                D6[:, i, Dc] = dr[:, i]
            Xc = _bb_ace_torch(X_sel, D6.reshape(b, -1, ch.nc, 2), ch, mod_bb, demod_bb)
        else:
            Xc = X_sel
        x = ch.base.expand(b, -1).clone()
        j = torch.tensor([f * SYMS_PER_FRAME + s for f in frames for s in range(SYMS_PER_FRAME)], device=ch.device)
        full = ch.frames0 + j[:, None] * NSYM + torch.arange(NSYM, device=ch.device)[None]
        x[:, full] = torch.einsum("bjc,nc->bjn", Xc, ch.mod).real
        return _tx_cond(ch, x, use_ace), rot_d

    X0 = data.reshape(b, -1, ch.nc)
    X_sel, P_sel = slm_select_torch(X0, None, mod_bb, pats, per)
    rot_d = P_sel.reshape(b, ch.n_f, DATA_SYMS_PER_FRAME, ch.nc)
    if use_ace:
        dirs_d = torch.cat([ch.dirs[(s[..., None] - ch.points).abs().argmin(dim=-1)]
                            for s in X0.split(32)]) * P_sel[..., None]
        Xc = _bb_ace_torch(X_sel, dirs_d, ch, mod_bb, demod_bb)
    else:
        Xc = X_sel
    syms = torch.zeros(b, ch.n_air, SYMS_PER_FRAME, ch.nc, dtype=ch.cdtype, device=ch.device)
    syms[:, frames, 1:] = Xc.reshape(b, ch.n_f, DATA_SYMS_PER_FRAME, ch.nc)
    wav = torch.einsum("bfsc,nc->bfsn", syms, ch.mod).real.reshape(b, -1)
    x = ch.base.expand(b, -1).clone()
    x[:, ch.frames0:ch.frames0 + wav.shape[1]] += wav
    return _tx_cond(ch, x, use_ace), rot_d


def make_patterns(C: int, nc: int, alphabet: str, device, cdtype) -> torch.Tensor:
    rng = np.random.default_rng(12345)
    phases = rng.choice([1.0, -1.0, 1j, -1j] if alphabet == "qpsk" else [1.0, -1.0], size=(C, nc))
    phases[0] = 1.0
    return torch.tensor(phases, dtype=cdtype, device=device)


def stage1(device: str, bursts: int):
    modes = ["w48-qpsk-r1/2", "w48-16qam-r1/2", "w48-64l-r3/4", "w48-256l-r5/8", "n10-256l-r3/4"]
    configs = [("base", 1, "symbol"), ("slm4/s", 4, "symbol"), ("slm16/s", 16, "symbol"),
               ("slm64/s", 64, "symbol"), ("slm16/f", 16, "frame"), ("slm64/f", 64, "frame")]
    print(f"Stage 1: SLM SDR/effSDR/PAPR on {device}, B={bursts} bursts (QPSK phases)\n", flush=True)
    for mname in modes:
        spec = SUBMODES[mname]
        pts = constellation.load(spec.constellation)
        m = constellation.bits_per_symbol(pts)
        dirs_tbl = constellation.ace_dirs(spec.constellation)
        b = ofdm.band(spec.band)
        n_f = max(N_F, spec.frames_per_cw)
        if n_f % spec.frames_per_cw:
            n_f = ((n_f // spec.frames_per_cw) + 1) * spec.frames_per_cw
        rng = np.random.default_rng(42)
        bits = rng.integers(0, 2, bursts * n_f * DATA_SYMS_PER_FRAME * b.nc * m)
        idx = bits.reshape(-1, m) @ (1 << np.arange(m - 1, -1, -1))
        x_np = pts[idx].reshape(bursts, n_f, DATA_SYMS_PER_FRAME, b.nc)
        d_np = dirs_tbl[idx].reshape(bursts, n_f, DATA_SYMS_PER_FRAME, b.nc, 2)
        x_t = torch.tensor(x_np, dtype=torch.complex128, device=device)
        use_ace = bool(spec.ace)
        hrs = sorted({max(0.0, spec.headroom - 2.0), max(0.0, spec.headroom - 1.0), spec.headroom})
        print(f"=== {mname} (band={spec.band}, nc={b.nc}, h0={spec.headroom:g}, ace={use_ace}) ===", flush=True)
        print(f"  {'cfg':8s} {'h':>3s} | {'SDR':>6s} {'effSDR':>7s} {'PAPR99':>6s} {'peak':>6s} | {'dPeak':>6s} {'dEff':>6s}",
              flush=True)
        base_ref = None
        for cfg_name, C, per in configs:
            pats = make_patterns(C, b.nc, "qpsk", device, torch.complex128)
            for hr in hrs:
                if C == 1 and hr != spec.headroom:
                    continue
                ch = BurstChannel(spec, n_f, device=device, dtype=torch.float64,
                                  clip_setting=(hr, b.spec.clip_overshoot, spec.ace if use_ace else ()),
                                  clip_consts=({}, 1.0, 0.0))
                with torch.no_grad():
                    tx, rot_d = transmit_slm(ch, x_t, C, per, pats, use_ace)
                    raw, h, _ = ch.receive(tx, CHANNELS["awgn"])
                raw_d = (raw * rot_d.conj()).cpu().numpy()
                h_np = h.cpu().numpy()
                g = np.vdot(h_np * x_np, raw_d) / np.vdot(h_np * x_np, h_np * x_np)
                e = raw_d - g * h_np * x_np
                sdr = 10 * np.log10(np.mean(np.abs(g * h_np * x_np) ** 2) / np.mean(np.abs(e) ** 2))
                z_eq = raw_d / (g * h_np)
                e_eff = z_eq - constellation.ace_project(z_eq, x_np, d_np)
                eff_sdr = 10 * np.log10(np.mean(np.abs(x_np) ** 2) / max(np.mean(np.abs(e_eff) ** 2), 1e-30))
                env2 = _analytic(tx[:, LEADIN_SAMPLES:tx.shape[1] - LEADOUT_SAMPLES]).abs().pow(2).cpu().numpy()
                papr = 10 * np.log10(np.quantile(env2, 0.9999) / env2.mean())
                peak = 10 * np.log10(env2.max(axis=1).mean() / env2.mean())
                if base_ref is None:
                    base_ref = (eff_sdr, peak)
                print(f"  {cfg_name:8s} {hr:3.0f} | {sdr:6.2f} {eff_sdr:7.2f} {papr:6.2f} {peak:6.2f} | "
                      f"{peak - base_ref[1]:+6.2f} {eff_sdr - base_ref[0]:+6.2f}", flush=True)


def eval_config(spec, C: int, per: str, hr: float, channels: list[str], snr_grid: dict[str, list[float]],
                n_bursts: int, device: str) -> dict:
    pts = constellation.load(spec.constellation)
    m = constellation.bits_per_symbol(pts)
    b = ofdm.band(spec.band)
    use_ace = bool(spec.ace)
    n_f = max(spec.frames_per_cw, 4)
    if n_f % spec.frames_per_cw:
        n_f = ((n_f // spec.frames_per_cw) + 1) * spec.frames_per_cw
    n_cw = n_f // spec.frames_per_cw
    pats = make_patterns(C, b.nc, "qpsk", device, torch.complex128)
    pts_t = torch.tensor(pts, dtype=torch.complex128, device=device)

    saved_sc = modem.SC_BANDS
    modem.SC_BANDS = ()
    nf_cal = max(n_f, 8) if max(n_f, 8) % spec.frames_per_cw == 0 else n_f
    ch_cal = BurstChannel(spec, nf_cal, device=device, dtype=torch.float64,
                          clip_setting=(hr, b.spec.clip_overshoot, spec.ace if use_ace else ()),
                          clip_consts=({}, 1.0, 0.0))
    bits_cal = np.random.default_rng(101).integers(0, 2, 128 * nf_cal * DATA_SYMS_PER_FRAME * b.nc * m)
    idx_cal = bits_cal.reshape(-1, m) @ (1 << np.arange(m - 1, -1, -1))
    x_cal = pts[idx_cal].reshape(128, nf_cal, DATA_SYMS_PER_FRAME, b.nc)
    with torch.no_grad():
        tx_cal, rot_cal = transmit_slm(ch_cal, torch.tensor(x_cal, dtype=torch.complex128, device=device),
                                       C, per, pats, use_ace)
        raw_cal, h_cal, _ = ch_cal.receive(tx_cal, CHANNELS["awgn"])
        raw_d = (raw_cal * rot_cal.conj()).cpu().numpy()
        h_np = h_cal.cpu().numpy()
        g_cal = abs(np.vdot(h_np * x_cal, raw_d) / np.vdot(h_np * x_cal, h_np * x_cal))
        e_cal = raw_d - g_cal * h_np * x_cal
        sdr_db = float(10 * np.log10(np.mean(np.abs(g_cal * h_np * x_cal) ** 2) / np.mean(np.abs(e_cal) ** 2)))
    modem.SC_BANDS = saved_sc

    rng = np.random.default_rng(777)
    n_pay = codes.payload_bytes(spec)
    payloads = [[bytes(rng.integers(0, 256, n_pay, dtype=np.uint8)) for _ in range(n_cw)] for _ in range(n_bursts)]
    bits_all = np.stack([codes.spread(np.stack([codes.encode(spec, p, 0) for p in pb]), m, nc=codes.spread_cells(spec))
                         for pb in payloads])
    idx_all = bits_all.reshape(n_bursts, -1, m) @ (1 << np.arange(m - 1, -1, -1))
    x_all = pts[idx_all].reshape(n_bursts, n_f, DATA_SYMS_PER_FRAME, b.nc)

    clip_c = config.ClipConsts({1: g_cal}, g_cal, 10.0 ** (-sdr_db / 10.0))
    ch = BurstChannel(spec, n_f, device=device, dtype=torch.float64,
                      clip_setting=(hr, b.spec.clip_overshoot, spec.ace if use_ace else ()),
                      clip_consts=clip_c)
    tx_chunks, rot_chunks = [], []
    with torch.no_grad():
        for i in range(0, n_bursts, 100):
            tx_i, rot_i = transmit_slm(ch, torch.tensor(x_all[i:i + 100], dtype=torch.complex128, device=device),
                                       C, per, pats, use_ace)
            tx_chunks.append(tx_i)
            rot_chunks.append(rot_i)
    tx_all, rot_all = torch.cat(tx_chunks, dim=0), torch.cat(rot_chunks, dim=0)
    with torch.no_grad():
        env2 = _analytic(tx_all[:, LEADIN_SAMPLES:tx_all.shape[1] - LEADOUT_SAMPLES]).abs().pow(2).cpu().numpy()
        peak_act = float(10 * np.log10(env2.max(axis=1).mean() / env2.mean()))

    res = {"peak_db": peak_act, "sdr_db": sdr_db, "gain": g_cal}
    for ch_name in channels:
        ch_spec, snrs, blers = CHANNELS[ch_name], snr_grid[ch_name], []
        for snr in snrs:
            g_gen = torch.Generator(device=device).manual_seed(9001)
            fail, tot = 0, 0
            for i in range(0, n_bursts, 100):
                with torch.no_grad():
                    y = ch.channel(tx_all[i:i + 100], ch_spec, snr, g_gen)
                    raw, h, var = ch.receive(y, ch_spec)
                    llrs = torch_llr(raw * rot_all[i:i + 100].conj(), h, var, pts_t).cpu().numpy()
                llrs = llrs.reshape(llrs.shape[0], -1)
                for j in range(len(llrs)):
                    un = codes.despread(llrs[j], n_cw, m, nc=codes.spread_cells(spec))
                    for cwi in range(n_cw):
                        tot += 1
                        if codes.decode(spec, un[cwi])[0] != payloads[i + j][cwi]:
                            fail += 1
            blers.append(fail / tot)
        thr = np.nan
        for k in range(len(snrs) - 1):
            if blers[k] >= 0.10 >= blers[k + 1]:
                t = (0.10 - blers[k]) / (blers[k + 1] - blers[k]) if blers[k + 1] != blers[k] else 0.0
                thr = snrs[k] + t * (snrs[k + 1] - snrs[k])
                break
        res[ch_name] = (thr, thr + peak_act if not np.isnan(thr) else np.nan, blers)
    return res


def stage2(device: str, bursts: int):
    cases = [
        ("w48-256l-r5/8", {"awgn": [17, 18, 19, 20, 21, 22, 23], "mpg": [20, 22, 24, 26, 28, 30]},
         [("base", 1, "symbol", 6.0), ("slm16/s", 16, "symbol", 4.0), ("slm16/s", 16, "symbol", 5.0),
          ("slm64/s", 64, "symbol", 4.0), ("slm64/s", 64, "symbol", 5.0),
          ("slm64/f", 64, "frame", 5.0), ("slm64/f", 64, "frame", 6.0)]),
        ("w48-64l-r3/4", {"awgn": [13, 14, 15, 16, 17, 18], "mpg": [17, 19, 21, 23, 25, 27]},
         [("base", 1, "symbol", 4.0), ("slm16/s", 16, "symbol", 2.0), ("slm16/s", 16, "symbol", 3.0),
          ("slm64/s", 64, "symbol", 2.0), ("slm64/s", 64, "symbol", 3.0),
          ("slm64/f", 64, "frame", 3.0), ("slm64/f", 64, "frame", 4.0)]),
        ("w48-16qam-r5/6", {"awgn": [10, 11, 12, 13, 14, 15], "mpd": [16, 18, 20, 22, 24, 26]},
         [("base", 1, "symbol", 4.0), ("slm16/s", 16, "symbol", 2.0), ("slm16/s", 16, "symbol", 3.0),
          ("slm64/s", 64, "symbol", 2.0), ("slm64/s", 64, "symbol", 3.0),
          ("slm64/f", 64, "frame", 3.0), ("slm64/f", 64, "frame", 4.0)]),
        ("w48-16qam-r1/2", {"awgn": [5, 6, 7, 8, 9], "mpd": [8, 10, 12, 14, 16]},
         [("base", 1, "symbol", 0.0), ("slm16/s", 16, "symbol", 0.0),
          ("slm64/s", 64, "symbol", 0.0), ("slm64/f", 64, "frame", 0.0)]),
        ("n10-256l-r3/4", {"awgn": [17, 18, 19, 20, 21, 22, 23], "mpg": [20, 22, 24, 26, 28, 30]},
         [("base", 1, "symbol", 8.0), ("slm16/s", 16, "symbol", 5.0), ("slm16/s", 16, "symbol", 6.0),
          ("slm64/s", 64, "symbol", 5.0), ("slm64/s", 64, "symbol", 6.0),
          ("slm64/f", 64, "frame", 6.0), ("slm64/f", 64, "frame", 7.0)]),
    ]
    for mname, snr_grid, cfgs in cases:
        spec = SUBMODES[mname]
        chs = list(snr_grid.keys())
        print(f"\n=== {mname} (ace={bool(spec.ace)}, B={bursts}) ===", flush=True)
        print(f"  {'cfg':8s} {'h':>3s} {'peak':>5s} {'SDR':>5s} | " + " | ".join(
            f"{c}: avg / PEP (dPEP)" for c in chs), flush=True)
        base_pep = {}
        for cname, C, per, hr in cfgs:
            r = eval_config(spec, C, per, hr, chs, snr_grid, bursts, device)
            if cname == "base":
                base_pep = {c: r[c][1] for c in chs}
            parts = [f"{r[c][0]:5.2f} / {r[c][1]:5.2f} ({r[c][1] - base_pep[c]:+5.2f})" for c in chs]
            print(f"  {cname:8s} {hr:3.0f} {r['peak_db']:5.2f} {r['sdr_db']:5.2f} | " + " | ".join(parts), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=(1, 2), default=2)
    ap.add_argument("--bursts", type=int, default=200)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()
    if a.stage == 1:
        stage1(a.device, a.bursts)
    else:
        stage2(a.device, a.bursts)
    print(f"\nTotal wall time: {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
