"""The runtime comparison's nets (docs/neural-estimator-plan.md phase 2): random weights, no normalization, ReLU,
each as .onnx, .tflite (float and int8) and a flat .bin for bench.cpp. Run in its own environment (torch,
litert-torch, onnx, onnxruntime, ai-edge-quantizer), not the project's.

    python scripts/nnrt/make_models.py OUT
"""
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

T, K, N_IN, N_OUT = 499, 48, 16, 3  # a 12 s w48 burst
if os.environ.get("PATCH") == "22":  # 2 x 2 cells folded into the channels (bench.cpp: -DPATCH22)
    T, K, N_IN, N_OUT = 250, 24, 64, 12
NETS = {"f64x10": (64, 10, 0), "f32x10": (32, 10, 0), "f32x6": (32, 6, 0), "f24x6": (24, 6, 0), "f16x6": (16, 6, 0),
        "s32x6": (32, 6, 5), "s24x4": (24, 4, 5), "f16x6d": (16, 6, 0, True), "f24x6d": (24, 6, 0, True),
        "s32x6d": (32, 6, 5, True), "p48x6d": (48, 6, 0, True), "p32x6d": (32, 6, 0, True),
        "p64x6d": (64, 6, 0, True), "p48x10d": (48, 10, 0, True)}  # channels, blocks, separable kernel (0: full 3x3), dilated (nn_rx_train.Student.DIL)
DIL = ((1, 1), (1, 4), (2, 8), (1, 2), (4, 4), (1, 1))


def conv(c, sep, d=(1, 1)):
    k = sep or 3
    m = nn.Conv2d(c, c, k, padding=(k // 2 * d[0], k // 2 * d[1]), dilation=d, groups=c if sep else 1)
    return nn.Sequential(m, nn.Conv2d(c, c, 1)) if sep else m


class Block(nn.Module):
    def __init__(self, c, sep, d):
        super().__init__()
        self.a, self.b = conv(c, sep, d), conv(c, sep)

    def forward(self, x):
        return x + self.b(torch.relu(self.a(torch.relu(x))))


class Net(nn.Module):
    def __init__(self, c, n, sep, dil=False):
        super().__init__()
        self.i, self.m, self.o = nn.Conv2d(N_IN, c, 3, padding=1), nn.Sequential(
            *[Block(c, sep, DIL[i % 6] if dil else (1, 1)) for i in range(n)]), \
            nn.Conv2d(c, N_OUT, 1)
        for p in self.parameters():
            if p.dim() == 4:
                nn.init.normal_(p, std=0.5 / p[0].numel() ** 0.5)

    def forward(self, x):
        return self.o(self.m(self.i(x)))


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    x = torch.randn(1, N_IN, T, K)
    np.save(out / "x.npy", x.numpy())
    import litert_torch
    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static

    class Cal(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"x": torch.randn(1, N_IN, T, K).numpy()} for _ in range(2)])

        def get_next(self):
            return next(self.it, None)

    for name in sys.argv[2:] or NETS:
        c, n, sep, *dil = NETS[name]
        net = Net(c, n, sep, *dil).eval()
        with torch.no_grad():
            np.save(out / f"{name}.y.npy", net(x).numpy())
        torch.onnx.export(net, (x,), out / f"{name}.onnx", input_names=["x"], output_names=["y"], dynamo=False)
        quantize_static(str(out / f"{name}.onnx"), str(out / f"{name}.i8.onnx"), Cal(), per_channel=True,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
        last = litert_torch.to_channel_last_io(net, args=[0], outputs=[0])
        xl = x.permute(0, 2, 3, 1)
        litert_torch.convert(last.eval(), (xl,)).export(str(out / f"{name}.tflite"))
        try:
            from ai_edge_quantizer import quantizer, recipe
            q = quantizer.Quantizer(str(out / f"{name}.tflite"))
            q.load_quantization_recipe(recipe.static_wi8_ai8())
            key = next(iter(q.get_signature_list() if hasattr(q, "get_signature_list") else ["serving_default"]), "serving_default")
            cal = q.calibrate({key: [{"args_0": torch.randn(1, T, K, N_IN).numpy()} for _ in range(2)]})
            (out / f"{name}.i8.tflite").unlink(missing_ok=True)
            q.quantize(cal).export_model(str(out / f"{name}.i8.tflite"))
        except Exception as e:
            print(name, "int8 tflite failed:", repr(e)[:300])
        with open(out / f"{name}.bin", "wb") as f:  # per conv: groups, out, in/groups, k + 256 d0 + 65536 d1, weights OIHW, bias
            cs = [m for m in net.modules() if isinstance(m, nn.Conv2d)]
            f.write(struct.pack("<4i", c, n, sep, len(cs)))
            for m in cs:
                w = m.weight.detach().numpy().astype("<f4")
                f.write(struct.pack("<4i", m.groups, *w.shape[:2], w.shape[2] + 256 * m.dilation[0] + 65536 * m.dilation[1]) + w.tobytes() + m.bias.detach().numpy().astype("<f4").tobytes())
        print(name, sum(p.numel() for p in net.parameters()), flush=True)


if __name__ == "__main__":
    main()
