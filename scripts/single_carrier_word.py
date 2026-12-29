"""The single-carrier modes' known word (data2g.singlecarrier.WORD_PHASES): NU constant-modulus symbols whose
aperiodic autocorrelation sidelobes and envelope peak through the pulse are low together. Gradient descent from
random starts; prints the best word's worst sidelobe (of NU), its peak and its phases in turns. Needs torch.

    python scripts/single_carrier_word.py          # 2026-12-27: sidelobe 1.15 of 32, peak 1.8 dB"""

import numpy as np
import torch

from data2g import singlecarrier as sc

STARTS, STEPS, OS = 2000, 3000, 4
PEAK_WEIGHT = 3.0


def main() -> None:
    torch.manual_seed(1)
    n = sc.NU
    ph = (torch.rand(STARTS, n) * 2 * np.pi).requires_grad_()
    g = torch.tensor(sc._rrc(np.arange(-sc.SPAN * OS, sc.SPAN * OS + 1) / OS, sc.BANDS["s28"].rolloff), dtype=torch.float32)
    pulses = torch.stack([torch.nn.functional.pad(g, (OS * i, OS * (n - 1 - i))) for i in range(n)]).to(torch.complex64)

    def look():
        a = torch.exp(1j * ph)
        side = torch.fft.ifft(torch.fft.fft(a, 2 * n).abs() ** 2)[:, 1:n].abs()
        return side, (a @ pulses)[:, sc.SPAN * OS : -sc.SPAN * OS].abs()

    opt = torch.optim.Adam([ph], lr=0.05)
    for _ in range(STEPS):
        side, x = look()
        loss = (side**4).sum(1) ** 0.25 + PEAK_WEIGHT * (x**16).mean(1) ** (1 / 16)
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    side, x = look()
    worst, peak = side.max(1)[0], 20 * torch.log10(x.max(1)[0])
    b = int((worst + peak).argmin())
    print(f"sidelobe {float(worst[b]):.2f} of {n}, peak {float(peak[b]):.2f} dB")
    print([round(float(v) % 1, 4) for v in ph[b].detach() / (2 * np.pi)])


if __name__ == "__main__":
    main()
