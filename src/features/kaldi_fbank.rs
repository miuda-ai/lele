//! Kaldi-style fbank features, as used by sherpa-onnx / k2 zipformer models.
//!
//! Matches the defaults of sherpa-onnx's `FeatureExtractorConfig`:
//! 25 ms frames (povey window, rounded to a 512-point FFT), 10 ms shift,
//! frames centered with `snip_edges=false` and the wave edges reflected,
//! per-frame DC removal and pre-emphasis, an 80-bin mel filterbank over
//! 20 Hz – (Nyquist − 400 Hz) whose weights are piecewise linear in the mel
//! domain, and `log(max(x, FLT_EPSILON))`. Unlike the SenseVoice frontend,
//! samples stay in [-1, 1]: nothing scales them by 32768.

use crate::features::fft::Complex;
use crate::features::RealFft;
use crate::tensor::TensorView;
#[cfg(nightly_build)]
use std::simd::{prelude::*, Simd};

#[derive(Debug, Clone)]
pub struct KaldiFbankConfig {
    pub sample_rate: usize,
    pub n_mels: usize,
    pub frame_length_ms: f32,
    pub frame_shift_ms: f32,
    pub low_freq: f32,
    /// Negative values are subtracted from the Nyquist frequency, as in
    /// sherpa-onnx: `-400.0` means `sample_rate / 2 - 400`.
    pub high_freq: f32,
}

impl Default for KaldiFbankConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            n_mels: 80,
            frame_length_ms: 25.0,
            frame_shift_ms: 10.0,
            low_freq: 20.0,
            high_freq: -400.0,
        }
    }
}

/// Kaldi's mel scale: `1127 ln(1 + f / 700)`.
fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

/// First sample of frame `frame` with `snip_edges=false`: the frame is
/// centered on the middle of its shift interval.
fn first_sample_of_frame(frame: usize, window_len: usize, shift: usize) -> isize {
    let midpoint = frame as isize * shift as isize + shift as isize / 2;
    midpoint - window_len as isize / 2
}

/// Index `m` reflected into `[0, len)` about both edges, as knf's
/// `ExtractWindow` does, with the edge sample repeated: `-1 → 0`,
/// `-2 → 1`, `len → len - 1`, `len + 1 → len - 2`.
fn reflect_index(mut m: isize, len: isize) -> usize {
    if len <= 1 {
        return 0;
    }
    // A reflection off one edge can in principle reach the other, so loop.
    while m < 0 || m >= len {
        if m < 0 {
            m = -m - 1;
        } else {
            m = 2 * len - 1 - m;
        }
    }
    m as usize
}

/// The number of frames of `n` samples with `snip_edges=false`.
pub fn num_frames(n: usize, shift: usize) -> usize {
    (n + shift / 2) / shift
}

pub struct KaldiFbank {
    config: KaldiFbankConfig,
    window_len: usize,
    shift: usize,
    window: Vec<f32>,
    fft: RealFft,
    fft_len: usize,
    mel: Vec<(usize, Vec<f32>)>,
}

impl KaldiFbank {
    pub fn new(config: KaldiFbankConfig) -> Self {
        let frame_len =
            (config.sample_rate as f32 * config.frame_length_ms / 1000.0).round() as usize;
        let shift = (config.sample_rate as f32 * config.frame_shift_ms / 1000.0).round() as usize;
        // `round_to_power_of_two`, as in sherpa-onnx: 400 samples pad to 512.
        let fft_len = frame_len.next_power_of_two();
        let window: Vec<f32> = (0..frame_len)
            .map(|i| {
                let a = 2.0 * std::f32::consts::PI / (frame_len - 1) as f32;
                (0.5 - 0.5 * (a * i as f32).cos()).powf(0.85)
            })
            .collect();
        let fft = RealFft::new(fft_len);
        let mel = kaldi_mel_bank(
            config.sample_rate as f32,
            fft_len,
            config.n_mels,
            config.low_freq,
            config.high_freq,
        );
        Self {
            config,
            window_len: frame_len,
            shift,
            window,
            fft,
            fft_len,
            mel,
        }
    }

    pub fn config(&self) -> &KaldiFbankConfig {
        &self.config
    }

    pub fn window_len(&self) -> usize {
        self.window_len
    }

    pub fn shift(&self) -> usize {
        self.shift
    }

    /// The fbank of `pcm` (samples in [-1, 1]), as `[num_frames, n_mels]`.
    pub fn compute(&self, pcm: &[f32]) -> TensorView<'static> {
        let frames = num_frames(pcm.len(), self.shift);
        let n_mels = self.config.n_mels;
        let mut out = vec![0.0f32; frames * n_mels];
        if frames == 0 {
            return TensorView::from_owned(out, vec![0, n_mels]);
        }

        let n = pcm.len() as isize;
        let mut frame_buf = vec![0.0f32; self.fft_len];
        let mut spectrum = vec![Complex::default(); self.fft_len];
        let mut scratch = vec![Complex::default(); self.fft.scratch_len()];
        let mut power = vec![0.0f32; self.fft_len / 2 + 1];

        for (i, mel_out) in out.chunks_exact_mut(n_mels).enumerate() {
            let start = first_sample_of_frame(i, self.window_len, self.shift);
            let frame = &mut frame_buf[..self.window_len];

            // 1. Fill the frame, reflecting samples that fall off a wave edge.
            for (j, slot) in frame.iter_mut().enumerate() {
                let s = start + j as isize;
                *slot = if s >= 0 && s < n {
                    pcm[s as usize]
                } else {
                    pcm[reflect_index(s, n)]
                };
            }
            // 2. Remove the DC offset.
            let mean = frame.iter().sum::<f32>() / self.window_len as f32;
            for x in frame.iter_mut() {
                *x -= mean;
            }
            // 3. Pre-emphasize, in place and sequentially like kaldi: every
            //    sample subtracts the coefficient times the original one
            //    before it (kaldi's `Preemphasize` walks backwards, so the
            //    previous sample is still the original one).
            for j in (1..self.window_len).rev() {
                frame[j] -= 0.97 * frame[j - 1];
            }
            // 4. The povey window.
            apply_povey(&mut frame_buf[..self.window_len], &self.window);

            // 5. FFT and power spectrum.
            self.fft
                .process_with_scratch(&frame_buf, &mut spectrum, &mut scratch);
            for (p, c) in power.iter_mut().zip(&spectrum) {
                *p = c.re * c.re + c.im * c.im;
            }
            // 6. Mel filterbank and log.
            for (k, (start_bin, weights)) in self.mel.iter().enumerate() {
                let mut e = 0.0f32;
                for (w, &p) in weights.iter().zip(&power[*start_bin..]) {
                    e += w * p;
                }
                mel_out[k] = e.max(f32::EPSILON).ln();
            }
        }
        TensorView::from_owned(out, vec![frames, n_mels])
    }
}

/// Applies `window` to `frame` in place, via portable SIMD where available.
/// The window is loaded with `Simd::from_slice`, which does not care about
/// alignment: pairing stays by index even though `frame`'s aligned body and
/// `window`'s start rarely share a 32-byte boundary.
fn apply_povey(frame: &mut [f32], window: &[f32]) {
    #[cfg(nightly_build)]
    {
        let (prefix, chunks, suffix) = frame.as_simd_mut::<8>();
        let offset = prefix.len();
        for (x, w) in prefix.iter_mut().zip(&window[..offset]) {
            *x *= w;
        }
        for (i, x) in chunks.iter_mut().enumerate() {
            *x *= Simd::from_slice(&window[offset + i * 8..]);
        }
        let done = offset + chunks.len() * 8;
        for (x, w) in suffix.iter_mut().zip(&window[done..]) {
            *x *= w;
        }
    }
    #[cfg(not(nightly_build))]
    for (x, w) in frame.iter_mut().zip(window) {
        *x *= w;
    }
}

/// Kaldi's mel filterbank: `n_mels` triangles over bins `0..window_size/2` of
/// a DFT of length `window_size`, with weights piecewise linear in the mel
/// domain between successive centers `mel_low + k * mel_delta`. The bins
/// span 0 Hz to just under the Nyquist frequency of `sample_rate`.
pub fn kaldi_mel_bank(
    sample_rate: f32,
    window_size: usize,
    n_mels: usize,
    low_freq: f32,
    high_freq: f32,
) -> Vec<(usize, Vec<f32>)> {
    let high = if high_freq > 0.0 {
        high_freq
    } else {
        sample_rate / 2.0 + high_freq
    };
    let mel_low = hz_to_mel(low_freq);
    let mel_high = hz_to_mel(high);
    let mel_delta = (mel_high - mel_low) / (n_mels + 1) as f32;
    let bin_hz = sample_rate / window_size as f32;
    let n_bins = window_size / 2 + 1;

    let mut bank = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let (f1, f2, f3) = (
            mel_low + m as f32 * mel_delta,
            mel_low + (m + 1) as f32 * mel_delta,
            mel_low + (m + 2) as f32 * mel_delta,
        );
        let mut weights = vec![0.0f32; n_bins];
        let mut first = n_bins;
        let mut last = 0;
        for (j, w) in weights.iter_mut().enumerate() {
            let mel = hz_to_mel(j as f32 * bin_hz);
            let v = if mel > f1 && mel < f2 {
                (mel - f1) / (f2 - f1)
            } else if mel >= f2 && mel < f3 {
                (f3 - mel) / (f3 - f2)
            } else {
                0.0
            };
            *w = v;
            if v != 0.0 {
                first = first.min(j);
                last = j;
            }
        }
        if first <= last {
            bank.push((first, weights[first..=last].to_vec()));
        } else {
            bank.push((0, vec![]));
        }
    }
    bank
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn povey_window_matches_formula() {
        let f = KaldiFbank::new(KaldiFbankConfig::default());
        assert_eq!(f.window_len, 400);
        assert_eq!(f.fft_len, 512);
        assert_eq!(f.shift, 160);
        let a = 2.0 * std::f32::consts::PI / 399.0;
        for i in [0, 1, 100, 200, 399] {
            let want = (0.5 - 0.5 * (a * i as f32).cos()).powf(0.85);
            assert_eq!(f.window[i].to_bits(), want.to_bits(), "i={i}");
        }
    }

    #[test]
    fn num_frames_matches_kaldi() {
        // (n + shift/2) / shift, integer division.
        for (n, want) in [(0, 0), (159, 1), (160, 1), (240, 2), (400, 3), (16001, 100)] {
            assert_eq!(num_frames(n, 160), want, "n={n}");
        }
    }

    #[test]
    fn reflect_index_folds_into_range() {
        for (m, len, want) in [
            (-1, 10, 0usize),
            (-2, 10, 1),
            (-5, 10, 4),
            (10, 10, 9),
            (11, 10, 8),
            (5, 10, 5),
            (-1, 1, 0),
        ] {
            assert_eq!(reflect_index(m, len), want, "m={m} len={len}");
        }
    }

    /// The mel bank as a dense matrix, for a direct comparison.
    fn mel_bank_dense(fe: &KaldiFbank) -> Vec<f32> {
        let n_bins = fe.fft_len / 2 + 1;
        let mut dense = vec![0.0f32; fe.config.n_mels * n_bins];
        for (k, (start, weights)) in fe.mel.iter().enumerate() {
            dense[k * n_bins + start..k * n_bins + start + weights.len()].copy_from_slice(weights);
        }
        dense
    }

    #[test]
    fn matches_kaldi_native_fbank_golden() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/zipformer");
        for name in ["0", "1", "46"] {
            let shape = std::fs::read_to_string(format!("{dir}/{name}.shape")).unwrap();
            let (t, d) = shape.split_once(' ').unwrap();
            let (t, d) = (t.trim().parse::<usize>().unwrap(), d.trim().parse::<usize>().unwrap());
            let golden_bytes = std::fs::read(format!("{dir}/{name}.f32")).unwrap();
            let golden: Vec<f32> = golden_bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            assert_eq!(golden.len(), t * d, "{name}");

            // The wav itself.
            let wav = std::fs::read(format!("{dir}/{name}.wav")).unwrap();
            let wav = &wav[44..]; // 16-bit PCM header
            let pcm: Vec<f32> = wav
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                .collect();
            let got = KaldiFbank::new(KaldiFbankConfig::default()).compute(&pcm);
            assert_eq!(got.size(0), t, "{name}: frame count");
            assert_eq!(got.size(1), d, "{name}");

            let mut max_diff = 0.0f32;
            let mut arg = (0usize, 0usize);
            for (idx, (g, w)) in got.data.iter().zip(&golden).enumerate() {
                let diff = (g - w).abs();
                if diff > max_diff {
                    max_diff = diff;
                    arg = (idx / d, idx % d);
                }
            }
            let frames = got.size(0);
            let mut bad_frames = 0usize;
            let mut mid_frames = 0usize;
            let (mut loud_ok, mut loud_bad) = (0usize, 0usize);
            let mut loud_max = 0.0f32;
            for f in 0..frames {
                let md = (0..d)
                    .map(|k| (got.data[f * d + k] - golden[f * d + k]).abs())
                    .fold(0.0f32, f32::max);
                // Split by signal level: bins well above the log floor must
                // match tightly; near the floor (`log(eps)` ≈ -15.94) the two
                // FFTs' rounding dominates and only a loose bound holds.
                for k in 0..d {
                    let g = golden[f * d + k];
                    let diff = (got.data[f * d + k] - g).abs();
                    if g > -13.0 {
                        loud_max = loud_max.max(diff);
                        if diff > 1e-3 {
                            loud_bad += 1;
                        } else {
                            loud_ok += 1;
                        }
                    }
                }
                if md > 1.0 {
                    bad_frames += 1;
                } else if md > 0.01 {
                    mid_frames += 1;
                }
            }
            println!(
                "{name}: frames={frames} bad(>1.0)={bad_frames} mid(>0.01)={mid_frames}; loud(g>-13): ok={loud_ok} bad(>1e-3)={loud_bad} max={loud_max}; max_diff={max_diff} at (frame,bin)={arg:?}"
            );
            assert!(
                loud_bad == 0 && loud_max < 1e-3,
                "{name}: loud-bin mismatches {loud_bad} (max {loud_max}); total max {max_diff}"
            );
            assert!(
                max_diff < 5e-3,
                "{name}: max abs diff {max_diff}"
            );
        }
    }

    /// The frontend against a naive per-frame scalar reference.
    #[test]
    fn compute_matches_scalar_reference() {
        let fe = KaldiFbank::new(KaldiFbankConfig::default());
        let n = 2400;
        let pcm: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / 16000.0;
                0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.01 * ((i * 7919 % 1000) as f32 / 1000.0 - 0.5)
            })
            .collect();
        let got = fe.compute(&pcm).data.into_owned();
        let frames = num_frames(n, fe.shift);
        assert_eq!(got.len(), frames * 80);

        let dense = mel_bank_dense(&fe);
        for i in 0..frames {
            let start = first_sample_of_frame(i, fe.window_len, fe.shift);
            let mut frame = vec![0.0f32; fe.window_len];
            for (j, slot) in frame.iter_mut().enumerate() {
                let s = start + j as isize;
                *slot = if s >= 0 && s < n as isize {
                    pcm[s as usize]
                } else {
                    pcm[reflect_index(s, n as isize)]
                };
            }
            let mean = frame.iter().sum::<f32>() / fe.window_len as f32;
            for x in frame.iter_mut() {
                *x -= mean;
            }
            // 3. Pre-emphasize, in place like kaldi: every sample subtracts
            //    the coefficient times the original one before it (kaldi's
            //    `Preemphasize` walks backwards, so the previous sample is
            //    still the original one).
            for j in (1..frame.len()).rev() {
                frame[j] -= 0.97 * frame[j - 1];
            }
            for (x, w) in frame.iter_mut().zip(&fe.window) {
                *x *= w;
            }
            let mut buf = vec![0.0f32; fe.fft_len];
            buf[..fe.window_len].copy_from_slice(&frame);
            let mut spectrum = vec![Complex::default(); fe.fft_len];
            let fft = RealFft::new(fe.fft_len);
            let mut scratch = vec![Complex::default(); fft.scratch_len()];
            fft.process_with_scratch(&buf, &mut spectrum, &mut scratch);
            for k in 0..80 {
                let mut e = 0.0f32;
                for b in 0..fe.fft_len / 2 + 1 {
                    let c = spectrum[b];
                    e += dense[k * (fe.fft_len / 2 + 1) + b] * (c.re * c.re + c.im * c.im);
                }
                let want = e.max(f32::EPSILON).ln();
                assert!(
                    (got[i * 80 + k] - want).abs() < 1e-4,
                    "frame {i} mel {k}: {} vs {want}",
                    got[i * 80 + k]
                );
            }
        }
    }

    /// The SIMD window multiply equals the scalar one bit for bit, on sizes
    /// whose SIMD head and tail are both non-empty.
    #[test]
    fn window_multiply_matches_scalar() {
        let window: Vec<f32> = (0..400)
            .map(|i| {
                let a = 2.0 * std::f32::consts::PI / 399.0;
                (0.5 - 0.5 * (a * i as f32).cos()).powf(0.85)
            })
            .collect();
        for n in [7, 8, 9, 15, 16, 17, 395, 400] {
            let mut frame: Vec<f32> = (0..n).map(|i| (i as f32 * 0.0137).sin()).collect();
            let mut frame_ref = frame.clone();
            apply_povey(&mut frame, &window[..n]);
            for (x, w) in frame_ref.iter_mut().zip(&window[..n]) {
                *x *= w;
            }
            for (g, w) in frame.iter().zip(&frame_ref) {
                assert_eq!(g.to_bits(), w.to_bits(), "n={n}");
            }
        }
    }
}


