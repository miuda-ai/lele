# Truncate the int8 encoder at node K (single f32 output) and save the ORT
# reference for that truncated graph. Usage:
#   python3 bisect_step.py trunc <K>      # writes /tmp/trunc.onnx + /tmp/ort-trunc.bin
#   python3 bisect_step.py cmp            # compares /tmp/lele-trunc.bin vs /tmp/ort-trunc.bin
import sys

import numpy as np
import onnx
import onnxruntime as ort

SRC = "/tmp/zip-models2/encoder-epoch-99-avg-1.int8.onnx"


def quantized_linear_end_nodes(g):
    """Node indices of f32 outputs that lele's code actually computes: the
    bias Add ending a quantized-linear chain (or the Mul itself when there is
    no bias Add), and the f32 MatMul outputs."""
    idxs = []
    nodes = g.node
    for i, n in enumerate(nodes):
        if n.op_type == "MatMul":
            idxs.append(i)
        elif n.op_type == "Cast" and i + 1 < len(nodes) and nodes[i + 1].op_type == "Mul":
            mul = nodes[i + 1]
            if (
                i + 2 < len(nodes)
                and nodes[i + 2].op_type == "Add"
                and mul.output[0] in nodes[i + 2].input
            ):
                idxs.append(i + 2)
            else:
                idxs.append(i + 1)
    return idxs


def truncate(k):
    m = onnx.load(SRC, load_external_data=False)
    g = m.graph
    while len(g.output):
        g.output.pop()
    out = g.node[k].output[0]
    vi = onnx.ValueInfoProto()
    vi.name = out
    g.output.append(vi)
    onnx.save(m, "/tmp/trunc.onnx")
    return out


def ort_ref():
    golden = np.fromfile("/tmp/zipformer-golden/0.f32", dtype=np.float32).reshape(-1, 80)
    x = golden[:39][None].astype(np.float32)
    sess = ort.InferenceSession("/tmp/trunc.onnx")
    feed = {}
    for i in sess.get_inputs():
        dims = [d if isinstance(d, int) else 1 for d in i.shape]
        feed[i.name] = x if i.name == "x" else np.zeros(dims, dtype=np.int64 if "len" in i.name else np.float32)
    outs = sess.run(None, feed)
    np.concatenate([o.flatten().astype(np.float32) for o in outs]).tofile("/tmp/ort-trunc.bin")
    return outs[0].size


def cmp():
    a = np.fromfile("/tmp/ort-trunc.bin", dtype=np.float32)
    b = np.fromfile("/tmp/lele-trunc.bin", dtype=np.float32)
    if a.size != b.size:
        print(f"CMP size mismatch ort={a.size} lele={b.size}")
        return
    d = np.abs(a - b)
    verdict = "MATCH" if d.max() < 1e-2 else "DIVERGES"
    print(f"CMP {verdict} maxdiff={d.max():.5g} n={a.size} mean_ort={a.mean():.4g} mean_lele={b.mean():.4g}")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "trunc":
        k = int(sys.argv[2])
        m = onnx.load(SRC, load_external_data=False)
        cands = quantized_linear_end_nodes(m.graph)
        out = truncate(k)
        n = ort_ref()
        print(f"truncated at node {k} output {out!r}; ort floats {n}; candidates {len(cands)}")
    else:
        cmp()
