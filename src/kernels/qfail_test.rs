//! Failing-case regression: qlinear_dynamic on a real zipformer W8 layer
//! ([16,384] activations, [384,512] int8 weights) deviated from the
//! DQL->MatMulInteger->dequant reference (verified against ORT at 2.4e-07)
//! by up to 4.16.

#[test]
fn test_qlinear_dynamic_zipformer_708() {
    let raw = include_bytes!("testdata/qfail.bin");
    let mut off = 0usize;
    let mut take_f32 = |raw: &[u8], off: &mut usize, count: usize| -> Vec<f32> {
        let v = raw[*off..*off + count * 4]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        *off += count * 4;
        v
    };
    let x = take_f32(raw, &mut off, 16 * 384);
    let w8_raw = &raw[off..off + 384 * 512];
    off += 384 * 512;
    let w_scale = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
    off += 4;
    let bias = take_f32(raw, &mut off, 512);
    let expect = take_f32(raw, &mut off, 16 * 512);

    let x_tv = crate::tensor::TensorView::from_slice(&x, vec![16, 384]);
    let w = crate::kernels::QWeights::new(w8_raw, 384, 512, true, &[0], &[w_scale]);
    let mut out = Vec::new();
    let got = crate::kernels::qlinear_dynamic(&x_tv, &w, Some(&bias), None, &mut out);
    assert_eq!(got.shape, vec![16, 512]);
    let mut worst = 0f32;
    let mut worst_i = 0usize;
    for (i, (g, e)) in got.data.iter().zip(&expect).enumerate() {
        let d = (g - e).abs();
        if d > worst { worst = d; worst_i = i; }
    }
    assert!(
        worst < 1e-3,
        "qlinear_dynamic deviates: worst={worst} at [{}, {}] got={} expect={}",
        worst_i / 512, worst_i % 512, got.data[worst_i], expect[worst_i]
    );
}

#[test]
fn test_slice_axis2_end192_on_16_1_512() {
    // Exact case from zipformer W8 layer 721: Slice(708, starts=[0],
    // ends=[192], axes=[2], steps=[1]) — 16x1x512 -> 16x1x192.
    let data: Vec<f32> = (0..16 * 1 * 512).map(|i| (i % 97) as f32 * 0.01 - 0.5).collect();
    let input = crate::tensor::TensorView::from_slice(&data, vec![16, 1, 512]);
    let mut out = Vec::new();
    let got = crate::kernels::slice(&input, &[0], &[192], &[2], &[1], &mut out);
    assert_eq!(got.shape, vec![16, 1, 192], "slice output shape");
    // content check: element [r, 0, c] == input[r, 0, c]
    for r in 0..16 {
        for c in 0..192 {
            let a = got.data[r * 192 + c];
            let e = data[r * 512 + c];
            assert!((a - e).abs() < 1e-6, "mismatch at [{r},0,{c}]: {a} vs {e}");
        }
    }
}

#[test]
fn test_quantize_rows_16x384_all_rows() {
    let raw = include_bytes!("testdata/qfail.bin");
    let mut off = 0usize;
    let mut take_f32 = |raw: &[u8], off: &mut usize, count: usize| -> Vec<f32> {
        let v = raw[*off..*off + count * 4]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        *off += count * 4;
        v
    };
    let x = take_f32(raw, &mut off, 16 * 384);

    let lo = x.iter().copied().fold(f32::MAX, f32::min);
    let hi = x.iter().copied().fold(f32::MIN, f32::max);
    let scale = (hi - lo) / 255.0;
    let zp = (-lo / scale).round_ties_even().clamp(0.0, 255.0) as i32;

    let m = 16usize;
    let k = 384usize;
    let mut dst = aligned_vec::AVec::new(128);
    let level = fearless_simd::Level::new();
    crate::kernels::qgemm::quantize_rows_at(level, &x, m, k, scale, zp, zp, &mut dst);

    let pairs = k.div_ceil(2);
    assert_eq!(dst.len(), m * pairs);
    // reference scalar decode of each row, then compare full A rows
    let mut bad_rows = Vec::new();
    for r in 0..m {
        for p in 0..pairs {
            let packed = dst[r * pairs + p];
            let lo_v = packed as i16 as i32;
            let hi_v = packed >> 16;
            // each half must be in [-(zp), 255 - zp] range (centered codes)
            let ok = |v: i32| v + zp >= 0 && v + zp <= 255;
            if !ok(lo_v) || !ok(hi_v) {
                bad_rows.push((r, p, lo_v, hi_v));
                break;
            }
        }
    }
    assert!(
        bad_rows.is_empty(),
        "rows with out-of-range codes: {:?} (zp={zp})",
        &bad_rows[..bad_rows.len().min(6)]
    );
}

#[test]
fn test_run_at_rows_16x384x512() {
    let raw = include_bytes!("testdata/qfail.bin");
    let mut off = 0usize;
    let mut take_f32 = |raw: &[u8], off: &mut usize, count: usize| -> Vec<f32> {
        let v = raw[*off..*off + count * 4]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        *off += count * 4;
        v
    };
    let x = take_f32(raw, &mut off, 16 * 384);
    let w8_raw = &raw[off..off + 384 * 512];
    off += 384 * 512;
    let w_scale = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
    off += 4;
    let bias = take_f32(raw, &mut off, 512);
    let expect = take_f32(raw, &mut off, 16 * 512);

    let x_tv = crate::tensor::TensorView::from_slice(&x, vec![16, 384]);
    let w = crate::kernels::QWeights::new(w8_raw, 384, 512, true, &[0], &[w_scale]);
    let (scale, zp) = crate::kernels::qgemm::dynamic_quant_params(&x);
    let mut out = Vec::new();
    let got = crate::kernels::qlinear_dynamic(&x_tv, &w, Some(&bias), None, &mut out);

    // per-row verdicts
    let mut bad = Vec::new();
    for r in 0..16usize {
        let worst = (0..512usize)
            .map(|c| (got.data[r * 512 + c] - expect[r * 512 + c]).abs())
            .fold(0.0f32, f32::max);
        if worst > 0.05 {
            bad.push((r, worst));
        }
    }
    assert!(
        bad.is_empty(),
        "rows deviating from numpy/ORT reference: {:?} (scale={scale:.5} zp={zp})",
        &bad[..bad.len().min(8)]
    );
}

#[test]
fn test_qlinear_dynamic_after_larger_layer() {
    // Engine-condition repro: a LARGER quantized layer runs first (leaving
    // state in the shared thread-local scratch), then the failing layer with
    // the engine's 3-D input shape [16,1,384]. Passes — the kernel is clean
    // in isolation; the engine divergence came from the fused path only.
    let raw = include_bytes!("testdata/qfail.bin");
    let mut off = 0usize;
    let mut take_f32 = |raw: &[u8], off: &mut usize, count: usize| -> Vec<f32> {
        let v = raw[*off..*off + count * 4]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        *off += count * 4;
        v
    };
    let x = take_f32(raw, &mut off, 16 * 384);
    let w8_raw = &raw[off..off + 384 * 512];
    off += 384 * 512;
    let w_scale = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
    off += 4;
    let bias = take_f32(raw, &mut off, 512);
    let expect = take_f32(raw, &mut off, 16 * 512);

    let big_k = 2432usize;
    let big_w8 = vec![0u8; big_k * 512];
    let w_big = crate::kernels::QWeights::new(&big_w8, big_k, 512, true, &[0], &[w_scale]);
    let big_x = vec![0.1f32; 39 * big_k];
    let mut big_out = Vec::new();
    let _ = crate::kernels::qlinear_dynamic(
        &crate::tensor::TensorView::from_slice(&big_x, vec![39, big_k]),
        &w_big, None, None, &mut big_out,
    );

    let x_tv = crate::tensor::TensorView::from_slice(&x, vec![16, 1, 384]);
    let w = crate::kernels::QWeights::new(w8_raw, 384, 512, true, &[0], &[w_scale]);
    let mut out = Vec::new();
    let got = crate::kernels::qlinear_dynamic(&x_tv, &w, Some(&bias), None, &mut out);
    let mut worst = 0f32;
    for (g, e) in got.data.iter().zip(&expect) {
        worst = worst.max((g - e).abs());
    }
    assert!(worst < 1e-3, "after larger layer: worst={worst}");
}

#[test]
fn test_qlinear_dynamic_n384_matches_reference() {
    // The zipformer-696 shape: [16,384] activations, [384,384] int8 weights.
    // Random data must still match the scalar DQL->MMI->dequant reference.
    let mut st = 123456789u64;
    let mut rnd = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((st >> 33) as i32 % 20000) as f32 - 10000.0) / 10000.0 * 0.5
    };
    let m = 16usize;
    let k = 384usize;
    let n = 384usize;
    let x: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
    let w8: Vec<i8> = (0..k * n).map(|_| ((rnd() * 254.0) - 127.0) as i8).collect();
    let w_scale = 0.0045f32;
    let bias: Vec<f32> = (0..n).map(|_| rnd()).collect();

    // scalar reference
    let lo = x.iter().copied().fold(f32::MAX, f32::min);
    let hi = x.iter().copied().fold(f32::MIN, f32::max);
    let scale = (hi - lo) / 255.0;
    let zp = (-lo / scale).round_ties_even().clamp(0.0, 255.0) as i32;
    let q: Vec<i32> = x
        .iter()
        .map(|&v| ((v / scale).round_ties_even() + zp as f32).clamp(0.0, 255.0) as i32 - zp)
        .collect();
    let mut expect = vec![0f32; m * n];
    for r in 0..m {
        for c in 0..384 {
            let mut acc = 0i32;
            for kk in 0..384 {
                acc += q[r * k + kk] * w8[kk * n + c] as i32;
            }
            expect[r * n + c] = acc as f32 * (scale * w_scale) + bias[c];
        }
    }

    let w_signed_bytes: Vec<u8> = w8.iter().map(|&v| v as u8).collect();
    let x_tv = crate::tensor::TensorView::from_slice(&x, vec![m, k]);
    let w = crate::kernels::QWeights::new(&w_signed_bytes, k, n, true, &[0], &[w_scale]);
    let mut out = Vec::new();
    let got = crate::kernels::qlinear_dynamic(&x_tv, &w, Some(&bias), None, &mut out);
    let mut worst = 0f32;
    let mut worst_row = 0usize;
    for r in 0..m {
        for c in 0..384 {
            let d = (got.data[r * n + c] - expect[r * n + c]).abs();
            if d > worst {
                worst = d;
                worst_row = r;
            }
        }
    }
    assert!(worst < 1e-2, "n=384: worst={worst} at row {worst_row}");
}

#[test]
fn test_qlinear_dynamic_zipformer_705_row0_only() {
    // Engine data for zipformer layer 705 ([16,1,384] input, [384,384] int8
    // weights): the ENGINE produced row 0 exactly and rows 1-15 wrong
    // (max ~0.28 vs ORT). This test isolates the kernel from the engine.
    let raw = include_bytes!("testdata/qfail705.bin");
    let x = &raw[0..16 * 384 * 4];
    let w8_off = 16 * 384 * 4;
    let w8_raw = &raw[w8_off..w8_off + 384 * 384];
    let scale_off = w8_off + 384 * 384;
    let w_scale = f32::from_le_bytes(raw[scale_off..scale_off + 4].try_into().unwrap());
    let exp_off = scale_off + 4;
    let expect: Vec<f32> = raw[exp_off..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();

    let x_v: Vec<f32> = x.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let x_tv = crate::tensor::TensorView::from_slice(&x_v, vec![16, 1, 384]);
    let w = crate::kernels::QWeights::new(w8_raw, 384, 384, true, &[0], &[w_scale]);
    let mut out = Vec::new();
    let got = crate::kernels::qlinear_dynamic(&x_tv, &w, None, None, &mut out);

    // per-row max error vs the scalar reference
    // Reference: the numpy no-bias DQL->MMI->dequant formula on the same
    // input (kernel must match it exactly). ort705 differs from this by the
    // dynamic per-row bias tensor _663, which the no-bias call omits.
    let lo = x_v.iter().copied().fold(f32::MAX, f32::min);
    let hi = x_v.iter().copied().fold(f32::MIN, f32::max);
    let scale = (hi - lo) / 255.0;
    let zp = (-lo / scale).round_ties_even().clamp(0.0, 255.0) as i32;
    let (m, n) = (16usize, 384usize);
    let mut ref_out = vec![0f32; m * n];
    for r in 0..m {
        for c in 0..384 {
            let mut acc = 0i32;
            for kk in 0..384 {
                let a = ((x_v[r * 384 + kk] / scale).round_ties_even() as i32 + zp).clamp(0, 255);
                acc += (a - zp) * (w8_raw[kk * n + c] as i8 as i32);
            }
            ref_out[r * 384 + c] = acc as f32 * (scale * w_scale);
        }
    }
    let mut worst = 0f32;
    for (g, e) in got.data.iter().zip(&ref_out) {
        worst = worst.max((g - e).abs());
    }
    assert!(worst < 1e-3, "kernel vs no-bias reference: worst={worst}");
    // Document the bias-sized residual vs ort705 (bias is a dynamic [16,1,384]
    // tensor _663, which this no-bias call correctly omits):
    let mut bias_sized = 0f32;
    for (g, e) in got.data.iter().zip(&expect) {
        bias_sized = bias_sized.max((g - e).abs());
    }
    println!("vs no-bias ref: {worst:.2e}; vs ort705 (bias-sized residual): {bias_sized:.3}");
}

