# Reference transcripts from sherpa-onnx itself, for the zipformer comparison.
import sys

import numpy as np
import wave

import sherpa_onnx


def load_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, path
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm, sr


def run_streaming(models_dir, wavs, int8=False):
    suffix = ".int8" if int8 else ""
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=f"{models_dir}/tokens.txt",
        encoder=f"{models_dir}/encoder-epoch-99-avg-1{suffix}.onnx",
        decoder=f"{models_dir}/decoder-epoch-99-avg-1{suffix}.onnx",
        joiner=f"{models_dir}/joiner-epoch-99-avg-1{suffix}.onnx",
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
    )
    for wav in wavs:
        pcm, sr = load_wav(wav)
        s = recognizer.create_stream()
        s.accept_waveform(sr, pcm)
        tail_paddings = np.zeros(int(sr * 0.66), dtype=np.float32)
        s.accept_waveform(sr, tail_paddings)
        s.input_finished()
        while recognizer.is_ready(s):
            recognizer.decode_stream(s)
        text = (
            s.result.text
            if hasattr(s, "result")
            else recognizer.get_result(s)
        )
        print(f"[streaming{' int8' if int8 else ''}] {wav}: {text}")


def run_ctc(models_dir, wavs):
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        tokens=f"{models_dir}/tokens.txt",
        encoder=f"{models_dir}/model.onnx",
        decoding_method="greedy_search",
    )
    for wav in wavs:
        pcm, sr = load_wav(wav)
        s = recognizer.create_stream()
        s.accept_waveform(sr, pcm)
        recognizer.decode_stream(s)
        text = (
            s.result.text
            if hasattr(s, "result")
            else recognizer.get_result(s)
        )
        print(f"[ctc] {wav}: {text}")


if __name__ == "__main__":
    what = sys.argv[1]
    dir = sys.argv[2]
    wavs = sys.argv[3:]
    int8 = "-8" in what
    if what.startswith("stream"):
        run_streaming(dir, wavs, int8)
    else:
        run_ctc(dir, wavs)
