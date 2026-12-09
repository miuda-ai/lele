//! Seeded sampling: gumbel-argmax over temperature/top-k processed logits,
//! from a counter-based hash of (seed, frame, group, token) — deterministic
//! across backends and batch sizes.

const K_SEED: u32 = 0x9E3779B1;
const K_STEP: u32 = 0x85EBCA77;
const K_GROUP: u32 = 0xC2B2AE3D;
const K_TOK: u32 = 0x27D4EB2F;

fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EBCA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2AE35);
    h ^= h >> 16;
    h
}

fn hash_uniform(seed: u32, frame: u32, group: u32, n_tok: usize) -> Vec<f32> {
    let base = seed
        .wrapping_mul(K_SEED)
        .wrapping_add(frame.wrapping_mul(K_STEP))
        .wrapping_add(group.wrapping_mul(K_GROUP));
    let h0 = fmix32(base);
    let mut out = Vec::with_capacity(n_tok);
    for i in 0..n_tok {
        let h = fmix32(fmix32(h0 ^ ((i as u32).wrapping_mul(K_TOK)))).wrapping_add(0x6A09E667);
        let h = fmix32(h);
        out.push(((h >> 8) as f32 + 0.5) / (1u64 << 24) as f32);
    }
    out
}

pub fn gumbel_for(x: &[f32], seed: u32, frame: u32, group: u32) -> Vec<f32> {
    hash_uniform(seed, frame, group, x.len())
        .into_iter()
        .map(|u| -(1.0 / u.max(1e-12)).ln())
        .collect()
}

fn top_k_mask(x: &mut [f32], k: usize) {
    if k == 0 || k >= x.len() {
        return;
    }
    let mut sorted = x.to_vec();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let kth = sorted[k - 1];
    for v in x.iter_mut() {
        if *v < kth {
            *v = f32::NEG_INFINITY;
        }
    }
}

pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub min_new_frames: usize,
    pub sub_temperature: f32,
    pub sub_top_k: usize,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.5,
            top_k: 50,
            repetition_penalty: 1.05,
            min_new_frames: 2,
            sub_temperature: 0.5,
            sub_top_k: 50,
        }
    }
}

pub fn sample(x: &[f32], seed: u32, frame: u32, group: u32) -> usize {
    let u = gumbel_for(x, seed, frame, group);
    let mut best = 0usize;
    let mut best_y = f32::NEG_INFINITY;
    for (i, (&xi, &ui)) in x.iter().zip(&u).enumerate() {
        let y = xi - ui.max(1e-12).ln();
        if y > best_y {
            best_y = y;
            best = i;
        }
    }
    best
}

/// Processed code0 logits: repetition penalty, EOS gating, control-id
/// suppression, temperature, top-k.
pub fn first_code(
    logits: &[f32],
    seen: &[bool],
    frame: usize,
    s: &Sampling,
    eos: usize,
    suppressed: (usize, usize),
) -> Vec<f32> {
    let mut x = logits.to_vec();
    if s.repetition_penalty != 1.0 {
        for (i, used) in seen.iter().enumerate() {
            if *used && x[i] < 0.0 {
                x[i] *= s.repetition_penalty;
            } else if *used {
                x[i] /= s.repetition_penalty;
            }
        }
    }
    let keep = if frame >= s.min_new_frames { x[eos] } else { f32::NEG_INFINITY };
    let (lo, hi) = suppressed;
    for v in x.iter_mut().take(hi).skip(lo) {
        *v = f32::NEG_INFINITY;
    }
    x[eos] = keep;
    for v in x.iter_mut() {
        *v /= s.temperature;
    }
    top_k_mask(&mut x, s.top_k);
    x
}

pub fn residual_code(logits: &[f32], s: &Sampling) -> usize {
    let mut x: Vec<f32> = logits.iter().map(|&v| v / s.sub_temperature).collect();
    top_k_mask(&mut x, s.sub_top_k);
    let mut best = 0usize;
    let mut best_y = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > best_y {
            best_y = v;
            best = i;
        }
    }
    best
}
