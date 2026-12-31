"""Constellations for the single-carrier modes (data2g.singlecarrier.MODES), learned through their own clipper: points
and labels start from a classical set and climb the bit-metric rate (BICM mutual information) after clip and filter,
noise at a fixed PEP SNR, and the matched filter. The points are in units of the clip threshold, so the headroom is
learned with them: it is printed, and goes in the mode's Spec. Needs torch; a minute or two each on a GPU.

    python scripts/single_carrier_constellation.py 4 13.2 data2g/constellations/c16-sc-r34.npy

2026-12-27, bits a symbol at the PEP SNR trained for, best classical set (its best headroom) -> learned:
16 points at 13.2 dB 3.08 -> 3.14; 32 at 16.3 dB 3.79 (2 rings of 16) -> 3.90; 64 at 19.2 dB 4.58 -> 4.69. That is
0.25-0.5 dB."""

import argparse
import math

import numpy as np
import torch

from data2g import constellation
from data2g import singlecarrier as sc

N, OS, BATCH = 2048, 4, 12
CLIP_ITERS = 8
LEARN_RATE = 0.004
AIR = sc.BANDS["s28"]
GPU_SHARE = 0.3  # of its memory, at most
PEP_QUANTILE = 0.9995  # the envelope level that goes out at full scale
SNR_BW_HZ = 2500
LIMIT_DB = {2: 0.5, 3: 1.0, 4: 2.0, 5: 2.5, 6: 3.5, 8: 4.0}  # the starting set's best headroom


def classical(m: int) -> np.ndarray:
    if m % 2 == 0:
        return constellation.gray_qam(m)
    if m == 3:
        return np.exp(2j * np.pi * (np.array([_ungray(i) for i in range(8)]) + 0.5) / 8)
    ring = np.array([1.0, 1.7])  # 2 rings of 2^(m-1) phases, Gray labelled
    phases = 1 << (m - 1)
    p = np.array([ring[i >> (m - 1)] * np.exp(2j * np.pi * (_ungray(i & (phases - 1)) + 0.5) / phases) for i in range(1 << m)])
    return p / np.sqrt(np.mean(np.abs(p) ** 2))


def _ungray(g: int) -> int:
    b = 0
    while g:
        b ^= g
        g >>= 1
    return b


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bits", type=int)
    p.add_argument("pep_db", type=float)
    p.add_argument("out")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--start", help="start from this set's points and labels (constellation.load), not the classical one")
    a = p.parse_args()
    dev, m = "cuda" if torch.cuda.is_available() else "cpu", a.bits
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(GPU_SHARE)
    f = np.abs(np.fft.fftfreq(N * OS, 1 / (OS * AIR.rate)))
    lo, hi = (1 - AIR.rolloff) * AIR.rate / 2, AIR.width / 2
    pulse = torch.tensor(np.cos(np.pi / 2 * np.clip((f - lo) / (hi - lo), 0, 1)), device=dev, dtype=torch.float32)
    band = torch.tensor(f <= hi, device=dev, dtype=torch.float32)
    labels = torch.tensor(constellation.label_bits(m).astype(np.float32), device=dev)
    # the carrier's power at full scale is that of its envelope, 1, here where the audio's is 1/2
    noise = math.sqrt(10 ** (-a.pep_db / 10) * OS * AIR.rate / SNR_BW_HZ)

    def rate(pts):
        idx = torch.randint(1 << m, (BATCH, N), device=dev)
        x = torch.fft.ifft(torch.fft.fft(pts[idx]).repeat(1, OS) * pulse) * OS
        for _ in range(CLIP_ITERS):
            x = torch.fft.ifft(torch.fft.fft(x * torch.clamp(1 / x.abs().clamp_min(1e-6), max=1)) * band)
        top = torch.quantile(x.abs().reshape(-1), PEP_QUANTILE)
        y = x / top + noise * torch.randn_like(x)
        z = torch.fft.ifft((torch.fft.fft(y) * pulse).reshape(BATCH, OS, N).sum(1))
        ref = pts / top
        z = z / ((z * ref[idx].conj()).mean() / ref[idx].abs().pow(2).mean())
        d = -(z[..., None] - ref).abs() ** 2 / (z - ref[idx]).abs().pow(2).mean()
        e = (d - d.amax(-1, keepdim=True)).exp()
        llr = torch.log((e @ (1 - labels)).clamp_min(1e-30)) - torch.log((e @ labels).clamp_min(1e-30))
        return m - torch.nn.functional.softplus(-(1 - 2 * labels[idx]) * llr).sum(-1).mean() / math.log(2)

    torch.manual_seed(1)
    p0 = (constellation.load(a.start) if a.start else classical(m)) / 10 ** (LIMIT_DB[m] / 20)
    q = torch.tensor(np.stack([p0.real, p0.imag], -1), device=dev, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        print(f"start {float(rate(torch.view_as_complex(q))):.3f} bits a symbol")
    opt = torch.optim.Adam([q], lr=LEARN_RATE)
    slow = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    for _ in range(a.steps):
        opt.zero_grad()
        (-rate(torch.view_as_complex(q))).backward()
        opt.step()
        slow.step()
    with torch.no_grad():
        got = torch.view_as_complex(q)
        print(f"learned {float(rate(got)):.3f}, headroom {float(-10 * torch.log10(got.abs().pow(2).mean())):.2f} dB")
    pts = got.detach().cpu().numpy().astype(np.complex128)
    pts -= pts.mean()
    np.save(a.out, pts / np.sqrt(np.mean(np.abs(pts) ** 2)))


if __name__ == "__main__":
    main()
