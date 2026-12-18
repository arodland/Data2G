"""LiteRT and ONNX Runtime on make_models.py's nets: p50 and worst ms, start-up, and the output's error against
PyTorch's. python bench.py THREADS REPS DIR NET..."""
import sys
import time

import numpy as np

th, reps, d, nets = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4:]
x = np.load(f"{d}/x.npy")


def timed(tag, n, start, run):
    y = run()
    ms = []
    for _ in range(reps):
        t = time.perf_counter()
        run()
        ms.append((time.perf_counter() - t) * 1e3)
    w = np.load(f"{d}/{n}.y.npy")
    print(f"{tag} {n} t{th} p50 {np.median(ms):.1f} max {max(ms):.1f} ms err {np.abs(y - w).max() / np.abs(w).max():.1e} start {start * 1e3:.0f} ms",
          flush=True)


for n in nets:
    for kind, suf in (("float", ""), ("int8", ".i8")):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = th, 1
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        t = time.perf_counter()
        s = ort.InferenceSession(f"{d}/{n}{suf}.onnx", o, providers=["CPUExecutionProvider"])
        timed(f"ort {kind}", n, time.perf_counter() - t, lambda: s.run(None, {"x": x})[0])
        from ai_edge_litert.interpreter import Interpreter
        t = time.perf_counter()
        i = Interpreter(f"{d}/{n}{suf}.tflite", num_threads=th)
        i.allocate_tensors()
        t = time.perf_counter() - t
        a, b = i.get_input_details()[0], i.get_output_details()[0]
        xl = x.transpose(0, 2, 3, 1)
        if a["dtype"] == np.int8:
            q, z = a["quantization"]
            xl = np.clip(np.round(xl / q + z), -128, 127).astype(np.int8)

        def run():
            i.set_tensor(a["index"], xl)
            i.invoke()
            y = i.get_tensor(b["index"])
            if b["dtype"] == np.int8:
                q, z = b["quantization"]
                y = (y.astype(np.float32) - z) * q
            return y.transpose(0, 3, 1, 2)
        timed(f"litert {kind}", n, t, run)
