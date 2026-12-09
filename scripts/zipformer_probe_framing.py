# Diagnose knf framing: strip all nonlinear steps and probe with ramp /
# impulse signals so the raw frame energies reveal exactly which samples land
# in each frame, and how out-of-range samples reflect.
import kaldi_native_fbank as knf
import numpy as np


def raw_frames(samples, sr=16000, **over):
    fo = knf.FbankOptions()
    fo.frame_opts.samp_freq = sr
    fo.frame_opts.frame_shift_ms = 10.0
    fo.frame_opts.frame_length_ms = 25.0
    fo.frame_opts.dither = 0.0
    fo.frame_opts.preemph_coeff = 0.0
    fo.frame_opts.remove_dc_offset = False
    fo.frame_opts.window_type = "rectangular"
    fo.frame_opts.round_to_power_of_two = False
    fo.frame_opts.snip_edges = False
    fo.mel_opts.num_bins = 80
    fo.mel_opts.low_freq = 20.0
    fo.mel_opts.high_freq = -400.0
    for k, v in over.items():
        setattr(fo.frame_opts, k, v)
    fbank = knf.OnlineFbank(fo)
    fbank.accept_waveform(sr, samples.tolist())
    fbank.input_finished()
    n = fbank.num_frames_ready
    return np.stack([np.array(fbank.get_frame(i), dtype=np.float64) for i in range(n)])


n = 1600
ramp = np.arange(n, dtype=np.float32) * 1.0

print("== default snip_edges=False, frame_length 400 shift 160, rect, no log ==")
feats = raw_frames(ramp)
print("num frames:", feats.shape)
# with use_log off and mel: mel energies. Sum of ALL mel bins ~= weighted sum
# of power spectrum -- not exactly sum(x^2). Use a probe instead: impulse.
# Simpler decisive probe: constant signal x[n]=c -> every mel bin energy
# proportional to window sum^2 ... rectangular mel weights differ per bin.
# Use frame_total = sum over bins of mel energies as position signature.

total = feats.sum(axis=1)
np.set_printoptions(precision=3, suppress=True)
print("sum(mel energies) per frame:", total[:12])

# candidate window starts
def frame_energy_ramp(start, length=400):
    idx = np.arange(start, start + length)
    # reflect into [0, n)
    m = idx.copy()
    m = np.where(m < 0, -m, m)
    m = np.where(m >= n, 2 * (n - 1) - m, m)
    return (m.astype(np.float64) ** 2).sum()

starts_noclamp = [i * 160 - 120 for i in range(feats.shape[0])]
starts_clamp = [max(0, i * 160 - 120) for i in range(feats.shape[0])]
print("no-clamp energies:", [round(frame_energy_ramp(s) / 1e6, 3) for s in starts_noclamp[:6]])
print("clamp energies:   ", [round(frame_energy_ramp(s) / 1e6, 3) for s in starts_clamp[:6]])
print("observed / C0:", total[:6] / total[0])
print("no-clamp / C1:", np.array([frame_energy_ramp(s) for s in starts_noclamp[:6]]) / frame_energy_ramp(starts_noclamp[0]))
print("clamp / C1:   ", np.array([frame_energy_ramp(s) for s in starts_clamp[:6]]) / frame_energy_ramp(starts_clamp[0]))
