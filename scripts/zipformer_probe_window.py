# Replicate the Rust KaldiFbank pipeline in numpy and find which window /
# framing variant matches knf's golden features exactly.
import numpy as np

sr = 16000
N, hop = 400, 160
nfft = 512

import wave

def load_wav(path):
    with wave.open(path, "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0

pcm = load_wav("/tmp/zip-models/1.wav")
golden = np.fromfile("/tmp/zipformer-golden/1.f32", dtype=np.float32)
G = golden.reshape(-1, 80)

def hz_to_mel(f):
    return 1127.0 * np.log(1.0 + f / 700.0)

mel_min, mel_max = hz_to_mel(20.0), hz_to_mel(7600.0)
delta = (mel_max - mel_min) / 81.0
bin_hz = sr / nfft
mel_weights = []
for k in range(80):
    f1, f2, f3 = mel_min + k * delta, mel_min + (k + 1) * delta, mel_min + (k + 2) * delta
    w = np.zeros(nfft // 2 + 1)
    for j in range(len(w)):
        mel = hz_to_mel(j * bin_hz)
        if f1 < mel < f2:
            w[j] = (mel - f1) / (f2 - f1)
        elif f2 <= mel < f3:
            w[j] = (f3 - mel) / (f3 - f2)
    mel_weights.append(w)

n = len(pcm)
frames = (n + hop // 2) // hop

def reflect(m, length):
    if length <= 1:
        return 0
    while m < 0 or m >= length:
        if m < 0:
            m = -m
        else:
            m = 2 * (length - 1) - m
    return m

def fbank_variant(window_a_denom, window_exp=0.85, reflect_edge_repeat=False):
    i = np.arange(N)
    a = 2 * np.pi / window_a_denom
    win = (0.5 - 0.5 * np.cos(a * i)) ** window_exp
    out = np.zeros((frames, 80))
    for t in range(frames):
        start = t * hop + hop // 2 - N // 2
        idx = np.arange(start, start + N)
        if reflect_edge_repeat:
            m = np.clip(idx, 0, n - 1)
        else:
            m = np.array([reflect(int(x), n) for x in idx])
        f = pcm[m].astype(np.float64)
        f = f - f.mean()
        for j in range(N - 1, 0, -1):
            f[j] -= 0.97 * f[j - 1]
        f = f * win
        spec = np.fft.rfft(f, nfft)
        power = np.abs(spec) ** 2
        for k, w in enumerate(mel_weights):
            e = (w * power).sum()
            out[t, k] = np.log(max(e, np.finfo(np.float32).eps))
    return out

for label, kwargs in [
    ("a=2pi/(N-1) exp0.85 reflect", dict(window_a_denom=N - 1)),
    ("a=2pi/N     exp0.85 reflect", dict(window_a_denom=N)),
    ("a=2pi/(N-1) exp1.0  reflect", dict(window_a_denom=N - 1, window_exp=1.0)),
    ("a=2pi/(N-1) exp0.85 repeat", dict(window_a_denom=N - 1, reflect_edge_repeat=True)),
]:
    F = fbank_variant(**kwargs)
    d = np.abs(F - G)
    print(f"{label}: max={d.max():.6f} mean={d.mean():.6f}")
