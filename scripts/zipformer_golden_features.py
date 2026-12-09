# Dump golden zipformer fbank features + sherpa-onnx reference transcripts.
# Run on the mac mini. Features follow sherpa-onnx's FeatureExtractorConfig
# defaults exactly (features.h): povey window, snip_edges=false, dither=0,
# remove_dc_offset, preemph=0.97, round_to_power_of_two, low=20 high=-400.
import json
import struct
import sys
import wave

import numpy as np
import kaldi_native_fbank as knf

WAVS = [
    "/tmp/zip-models/0.wav",
    "/tmp/zip-models/1.wav",
    "/tmp/zip-models/46.wav",
]
OUT = "/tmp/zipformer-golden"


def fbank(samples, sr=16000):
    fo = knf.FbankOptions()
    fo.frame_opts.samp_freq = sr
    fo.frame_opts.frame_shift_ms = 10.0
    fo.frame_opts.frame_length_ms = 25.0
    fo.frame_opts.dither = 0.0
    fo.frame_opts.preemph_coeff = 0.97
    fo.frame_opts.remove_dc_offset = True
    fo.frame_opts.window_type = "povey"
    fo.frame_opts.round_to_power_of_two = True
    fo.frame_opts.snip_edges = False
    fo.mel_opts.num_bins = 80
    fo.mel_opts.low_freq = 20.0
    fo.mel_opts.high_freq = -400.0
    fbank = knf.OnlineFbank(fo)
    fbank.accept_waveform(sr, samples.tolist())
    fbank.input_finished()
    n = fbank.num_frames_ready
    feats = np.stack([np.array(fbank.get_frame(i), dtype=np.float32) for i in range(n)])
    return feats


def load_wav(path):
    """16-bit PCM wav -> float32 samples in [-1, 1] and the sample rate."""
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, path
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0, sr


def main():
    for wav in WAVS:
        samples, sr = load_wav(wav)
        if sr != 16000:
            print(f"skip {wav}: sr={sr}")
            continue
        feats = fbank(samples, sr)
        name = wav.rsplit("/", 1)[-1].replace(".wav", "")
        feats.tofile(f"{OUT}/{name}.f32")
        with open(f"{OUT}/{name}.shape", "w") as f:
            f.write(f"{feats.shape[0]} {feats.shape[1]}\n")
        print(name, feats.shape, "mean", float(feats.mean()), "min", float(feats.min()), "max", float(feats.max()))
    print("features done")


if __name__ == "__main__":
    main()
