#!/usr/bin/env python3
"""ORT baseline for tiny-voca (model.onnx, 64-token pinned input).

Usage: python3 scripts/tinyvoca_bench.py [model.onnx]
Durations input matches the lele example's: tokens [1, 64] i64.
"""
import sys
import time

import numpy as np
import onnxruntime as ort

MODEL = sys.argv[1] if len(sys.argv) > 1 else "models/tiny-voca/onnx/model.onnx"

so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
sess = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
names = [i.name for i in sess.get_inputs()]
print("inputs:", [(i.name, i.shape, i.type) for i in sess.get_inputs()])

tokens = np.zeros((1, 64), dtype=np.int64)
tokens[0, :7] = [1, 31, 43, 35, 62, 6, 2]
stress = np.zeros((1, 64), dtype=np.int64)
stress[0, 4] = 1

feed = {}
for i, n in enumerate(names):
    inp = sess.get_inputs()[i]
    t = inp.type
    if "token" in n or "phon" in n:
        feed[n] = tokens
    elif "stress" in n:
        feed[n] = stress
    elif "voice" in n:
        feed[n] = np.array([0], dtype=np.int64)
    elif "speed" in n:
        feed[n] = np.array([1.0], dtype=np.float32)
    elif "pitch" in n and "range" in n:
        feed[n] = np.array([1.0], dtype=np.float32)
    elif "pitch" in n:
        feed[n] = np.array([0.0], dtype=np.float32)
    else:
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        dt = {"tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(float)": np.float32}.get(t, np.float32)
        feed[n] = np.zeros(shape, dtype=dt)

# warmup
sess.run(None, feed)
runs = []
for _ in range(10):
    t = time.perf_counter()
    out = sess.run(None, feed)
    runs.append(time.perf_counter() - t)
avg = sum(runs[2:]) / len(runs[2:])
audio_samples = np.prod(out[0].shape)
audio_s = audio_samples / 24000.0
print(f"Steady inference avg: {avg*1000:.2f} ms for {audio_s:.3f}s audio -> RTF {avg/audio_s:.4f}")
