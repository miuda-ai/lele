//! The VNNI layout of [`crate::kernels::qgemm`]: `vpdpbusd` multiplies four `u8` by four
//! `i8` and adds them, exactly, into an `i32` lane, 64 products per 512-bit instruction:
//! four times the products of the 16-bit pairs and with no separate add. `fearless_simd`'s
//! AVX-512 level is the Ice Lake set, which includes VNNI, so weights are packed this way
//! whenever that level is detected (at run time, so statically built binaries get it too).
//! On other levels the instruction is emulated; that only runs in tests.
//!
//! A stays as its `u8` codes `q`, four depths to an `i32`. B is shifted into `i8`:
//! `b' = b - s`, with `s` 0 for `i8` codes and 128 for `u8` ones. The product the model
//! wants comes back exactly in the epilogue:
//!
//! ```text
//! sum (q - za)(b - zb) = sum q b' + (s - zb) * sum q - za * sum (b - zb)
//! ```
//!
//! with the row sums of `q` taken while quantizing A and the column terms when packing B.
//! So any zero points work, `u8` weights' included. Products are at most 255 * 128 and
//! summed in `i32`, which holds for depths up to 60 000.
//!
//! Tiles are 6 rows by 64 columns (24 accumulators, 4 vectors of B, the broadcast); a whole
//! panel's depth is one block, read from L2 (the previous AVX-512 kernel measured 420-610
//! GOP/s on an Ice Lake Xeon this way).

use aligned_vec::AVec;
use crate::kernels::bias_act::Act;
use crate::kernels::qgemm::{AlignedI32, Epilogue, Requant};
use fearless_simd::{Level, Simd, f32x16, i32x16};
use fearless_simd_macros::simd;

/// Rows of C per register tile.
const MR: usize = 6;
/// Columns of C per register tile and per panel of B: four vectors of 16 `i32` sums.
pub(crate) const NR: usize = 64;

/// B packed for `vpdpbusd`.
pub(crate) struct QuadWeights {
    /// Quads of depths: `k` rounded up to a multiple of 4, quartered.
    pub quads: usize,
    /// Panels of `NR` columns, each `quads` rows of `NR` quads of `i8` (`b - s`, the
    /// shallowest depth in the low byte); zero past `k` and `n`.
    pub data: AlignedI32,
    /// `s - zb` and `sum_k (b - zb)` of each column, zero past `n` to a whole panel.
    pub row_sum_factor: Vec<i32>,
    pub col_sums: Vec<i32>,
    /// Some `s - zb` is not zero. (Usually all are: `i8` weights have zero point 0, and
    /// `u8` ones mostly 128.)
    pub row_term: bool,
}

/// `code(i)` is element `i` of the row-major `k x n` codes (`i8` or `u8` values); `shift`
/// is `s` above, which must bring every code into `i8`.
pub(crate) fn pack(k: usize, n: usize, code: impl Fn(usize) -> i32, shift: i32, zero_point: impl Fn(usize) -> i32) -> QuadWeights {
    let quads = k.div_ceil(4);
    let panels = n.div_ceil(NR);
    let mut data = AlignedI32::zeroed(panels * quads * NR);
    let mut row_sum_factor = vec![0; panels * NR];
    let mut col_sums = vec![0; panels * NR];
    for kk in 0..k {
        for j in 0..n {
            let c = code(kk * n + j);
            let b = c - shift;
            assert!((-128..=127).contains(&b), "code {c} does not shift into i8 by {shift}");
            let slot = &mut data[((j / NR) * quads + kk / 4) * NR + j % NR];
            *slot |= ((b as i8 as u8) as i32) << (8 * (kk % 4));
            col_sums[j] += c - zero_point(j);
        }
    }
    for (j, f) in row_sum_factor[..n].iter_mut().enumerate() {
        *f = shift - zero_point(j);
    }
    let row_term = row_sum_factor.iter().any(|&f| f != 0);
    QuadWeights { quads, data, row_sum_factor, col_sums, row_term }
}

/// Rows of A for this layout: `m` rows of `quads` quads of `u8` codes
/// (`clamp(round_ties_even(x / scale) + zero_point, 0, 255)`), and the sum of each row.
/// Whether the CPU has AVX_VNNI (256-bit `vpdpbusd`, Alder Lake+): lets the
/// AVX-2 level use the real VNNI instruction instead of the emulation.
pub(crate) fn avxvnni_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| std::is_x86_feature_detected!("avxvnni"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

pub(crate) fn quantize_rows(
    level: Level,
    src: &[f32],
    m: usize,
    k: usize,
    scale: f32,
    zero_point: i32,
    dst: &mut AVec<i32>,
    row_sums: &mut AVec<i32>,
) {
    assert!(src.len() >= m * k);
    // SAFETY: every quad and sum is written, so the buffers are not filled first.
    unsafe {
        crate::kernels::utils::ensure_scratch(dst, m * k.div_ceil(4));
        crate::kernels::utils::ensure_scratch(row_sums, m);
    }
    if std::env::var("LELE_DUMP_A708").is_ok() && m == 16 && k == 384 {
        eprintln!("[vnni-q] m=16 k=384 scale={scale:.9e} zp={zero_point}");
    }
    crate::kernels::simd::simd_call!(level, quantize_rows_simd(src, m, k, scale, zero_point, dst, row_sums));
    // Layer-parity dump: the zipformer-708 signature (m=16, k=384), first call.
    if std::env::var("LELE_DUMP_A708").is_ok()
        && m == 16
        && k == 384
        && (scale - 0.0033563754986971617).abs() < 1e-7
        && zero_point == 143
        && !std::path::Path::new("/tmp/opencode/zip_A_lele.bin").exists()
    {
        let mut b = Vec::new();
        b.extend_from_slice(&(scale as f64).to_le_bytes());
        b.extend_from_slice(&(zero_point as i64).to_le_bytes());
        for v in dst.iter() {
            b.extend_from_slice(&v.to_le_bytes());
        }
        let _ = std::fs::write("/tmp/opencode/zip_A_lele.bin", &b);
        for r in 0..m {
            let row: f64 = {
                // row r occupies k quads? dst layout: m * k/4 quads, each quad = 4 codes
                let base = r * (k / 4) * 4;
                dst[base..base + k].iter().map(|&v| {
                    let q = v; // quads packed 4x i8/i32? sum raw quads
                    q as f64
                }).sum()
            };
            let _ = row;
        }
        eprintln!("[dumpA-vnni] wrote {} i32 (scale={scale} zp={zero_point})", dst.len());
    }
}

#[simd]
fn quantize_rows_simd<S: Simd>(
    simd: S,
    src: &[f32],
    m: usize,
    k: usize,
    scale: f32,
    zero_point: i32,
    dst: &mut [i32],
    row_sums: &mut [i32],
) {
    use fearless_simd::prelude::*;
    let quads = k.div_ceil(4);
    let code = |x: f32| {
        let q = (x / scale).round_ties_even().clamp(i32::MIN as f32, i32::MAX as f32) as i32;
        q.saturating_add(zero_point).clamp(0, 255)
    };
    let sv = f32x16::splat(simd, scale);
    let zv = i32x16::splat(simd, zero_point);
    let (lo, hi) = (i32x16::splat(simd, 0), i32x16::splat(simd, 255));
    let vcode = |x: &[f32]| {
        let q = simd.cvt_i32_f32x16((f32x16::from_slice(simd, x) / sv).round_ties_even()) + zv;
        simd.min_i32x16(simd.max_i32x16(q, lo), hi)
    };
    // Codes to bytes, in order, by two truncating narrows (they fit).
    let bytes = |q: [i32x16<S>; 4]| -> i32x16<S> {
        simd.narrow_i16x32(simd.narrow_i32x16(q[0], q[1]), simd.narrow_i32x16(q[2], q[3])).bitcast()
    };
    let zero = i32x16::splat(simd, 0);
    for r in 0..m {
        let row = &src[r * k..][..k];
        let out = &mut dst[r * quads..][..quads];
        let mut sum = zero;
        // `off` is the quads of `out` written so far: 16 per 64 depths, 4 per 16.
        let mut off = 0;
        let (sixty_fours, mut rest) = row.as_chunks::<64>();
        for (x, o) in sixty_fours.iter().zip(out.as_chunks_mut::<16>().0) {
            let q: [i32x16<S>; 4] = core::array::from_fn(|v| vcode(&x[16 * v..][..16]));
            sum = sum + q[0] + q[1] + q[2] + q[3];
            bytes(q).store_slice(o);
        }
        off += sixty_fours.len() * 16;
        let (sixteens, tail) = rest.as_chunks::<16>();
        rest = tail;
        for (x, o) in sixteens.iter().zip(out[off..].as_chunks_mut::<4>().0) {
            let q = vcode(x);
            sum = sum + q;
            o.copy_from_slice(&bytes([q, zero, zero, zero]).as_slice()[..4]);
        }
        off += sixteens.len() * 4;
        let mut total: i32 = sum.as_slice().iter().sum();
        for (i, o) in out[off..].iter_mut().enumerate() {
            *o = 0;
            for t in 0..4 {
                if let Some(&x) = rest.get(4 * i + t) {
                    let q = code(x);
                    total += q;
                    *o |= q << (8 * t);
                }
            }
        }
        row_sums[r] = total;
    }
}

/// `C = epilogue(A * B)`, A from [`quantize_rows`] (`lda` quads apart) with zero point
/// `za`, B packed by [`pack`] with column scales `col_scale` (`n` padded to a whole panel).
pub(crate) fn qgemm(
    level: Level,
    a: &[i32],
    row_sums: &[i32],
    m: usize,
    lda: usize,
    za: i32,
    w: &QuadWeights,
    n: usize,
    col_scale: &[f32],
    e: &Epilogue,
    c: &mut [f32],
) {
    assert!(lda >= w.quads && a.len() >= m.saturating_sub(1) * lda + w.quads && row_sums.len() >= m);
    assert!(c.len() >= m * n && col_scale.len() >= n.div_ceil(NR) * NR);
    assert!(e.bias.is_none_or(|b| b.len() >= n));
    crate::kernels::simd::simd_call!(level, qgemm_simd(a, row_sums, m, lda, za, w, n, col_scale, e, c));
    // Acts other than the fused `Relu` run in place on the result.
    if let Some(act) = e.act {
        if !matches!(act, Act::Relu) {
            crate::kernels::bias_act::act_inplace_at(level, act, c);
        }
    }
}

#[simd]
fn qgemm_simd<S: Simd>(
    simd: S,
    a: &[i32],
    row_sums: &[i32],
    m: usize,
    lda: usize,
    za: i32,
    w: &QuadWeights,
    n: usize,
    col_scale: &[f32],
    e: &Epilogue,
    c: &mut [f32],
) {
    let kq = w.quads;
    for jp in 0..n.div_ceil(NR) {
        let j = jp * NR;
        let width = NR.min(n - j);
        // The panel's column terms, once rather than in every tile: with shallow layers
        // (depth 312) building them per tile cost several percent.
        let scale: [f32; NR] = core::array::from_fn(|v| e.scale * col_scale[j + v]);
        let col_term: [i32; NR] = core::array::from_fn(|v| za.wrapping_mul(w.col_sums[j + v]));
        let bias: [f32; NR] = core::array::from_fn(|v| e.bias.map_or(0.0, |b| if v < width { b[j + v] } else { 0.0 }));
        let t = Tile {
            kq,
            lda,
            width,
            ldc: n,
            scale: &scale,
            col_term: &col_term,
            row_sum_factor: w.row_term.then(|| w.row_sum_factor[j..][..NR].try_into().unwrap()),
            bias: &bias,
            requant: e.requant,
            relu: matches!(e.act, Some(Act::Relu)),
        };
        let b = &w.data[jp * kq * NR..][..kq * NR];
        let mut ir = 0;
        while ir < m {
            let (a, sums, c) = (&a[ir * lda..], &row_sums[ir..], &mut c[ir * n + j..]);
            match MR.min(m - ir) {
                6 => tile6(simd, &t, a, sums, b, c),
                5 => tile5(simd, &t, a, sums, b, c),
                4 => tile4(simd, &t, a, sums, b, c),
                3 => tile3(simd, &t, a, sums, b, c),
                2 => tile2(simd, &t, a, sums, b, c),
                _ => tile1(simd, &t, a, sums, b, c),
            }
            ir += MR;
        }
    }
}

/// What a tile does, besides its operands.
struct Tile<'a> {
    /// Quads of depths.
    kq: usize,
    /// Quads between the rows of A.
    lda: usize,
    /// Columns of C written (the panel is zero-padded past them).
    width: usize,
    ldc: usize,
    /// Per column: the scale of C, `za * sum_k (b - zb)`, `s - zb` (unless all are zero),
    /// and the bias (zero if none).
    scale: &'a [f32; NR],
    col_term: &'a [i32; NR],
    row_sum_factor: Option<&'a [i32; NR]>,
    bias: &'a [f32; NR],
    /// The `u8` grid the products snap onto before the bias, if any.
    requant: Option<Requant>,
    relu: bool,
}

/// `tileR(simd, t, a, row_sums, b, c)`: `R` rows of C from the rows of A in place and a
/// panel of B, `t.kq` rows of `NR` quads.
macro_rules! tile_fn {
    ($name:ident, $r:literal) => {
        #[simd]
        #[inline(never)]
        fn $name<S: Simd>(simd: S, t: &Tile, a: &[i32], row_sums: &[i32], b: &[i32], c: &mut [f32]) {
            use fearless_simd::prelude::*;
            const R: usize = $r;
            let a_rows: [&[i32]; R] = core::array::from_fn(|r| &a[r * t.lda..][..t.kq]);
            let mut acc = [[i32x16::splat(simd, 0); 4]; R];
            for (q, row) in b.as_chunks::<NR>().0[..t.kq].iter().enumerate() {
                let bv: [i32x16<S>; 4] = core::array::from_fn(|v| i32x16::from_slice(simd, &row[16 * v..][..16]));
                for r in 0..R {
                    let av = i32x16::splat(simd, a_rows[r][q]);
                    for v in 0..4 {
                        acc[r][v] = dpbusd(simd, acc[r][v], av, bv[v]);
                    }
                }
            }
            finish(simd, t, &row_sums[..R], acc, c);
        }
    };
}

tile_fn!(tile6, 6);
tile_fn!(tile5, 5);
tile_fn!(tile4, 4);
tile_fn!(tile3, 3);
tile_fn!(tile2, 2);
tile_fn!(tile1, 1);

/// Corrects `R` rows of sums for the zero points, applies the epilogue and writes them to
/// C, the first `t.width` columns.
#[inline(always)]
fn finish<S: Simd, const R: usize>(simd: S, t: &Tile, row_sums: &[i32], acc: [[i32x16<S>; 4]; R], c: &mut [f32]) {
    use fearless_simd::prelude::*;
    let vecs = |s: &[f32]| -> [f32x16<S>; 4] { core::array::from_fn(|v| f32x16::from_slice(simd, &s[16 * v..][..16])) };
    let ivecs = |s: &[i32]| -> [i32x16<S>; 4] { core::array::from_fn(|v| i32x16::from_slice(simd, &s[16 * v..][..16])) };
    let (scale, col_term, bias) = (vecs(t.scale), ivecs(t.col_term), vecs(t.bias));
    let factor = t.row_sum_factor.map(|f| ivecs(f));
    let zero = f32x16::splat(simd, 0.0);
    for r in 0..R {
        let rs = i32x16::splat(simd, row_sums[r]);
        let vals: [f32x16<S>; 4] = core::array::from_fn(|v| {
            let mut sum = acc[r][v] - col_term[v];
            if let Some(f) = &factor {
                sum = sum + simd.mul_i32x16(rs, f[v]);
            }
            let x = simd.cvt_f32_i32x16(sum) * scale[v];
            let x = if let Some(r) = t.requant {
                let z = f32x16::splat(simd, r.zero_point as f32);
                let step = f32x16::splat(simd, r.scale);
                let q = (x / step).round_ties_even() + z;
                ((q.max(f32x16::splat(simd, 0.0))).min(f32x16::splat(simd, 255.0)) - z) * step
            } else {
                x
            };
            let x = x + bias[v];
            if t.relu { x.max(zero) } else { x }
        });
        let row = &mut c[r * t.ldc..][..t.width];
        if t.width == NR {
            for v in 0..4 {
                vals[v].store_slice(&mut row[16 * v..][..16]);
            }
        } else {
            let mut flat = [0.0f32; NR];
            for v in 0..4 {
                vals[v].store_slice(&mut flat[16 * v..][..16]);
            }
            row.copy_from_slice(&flat[..t.width]);
        }
    }
}

/// `acc[i] + sum_t a.byte[4i + t] * b.byte[4i + t]`, `a` unsigned and `b` signed: VNNI's
/// `vpdpbusd`, emulated off the AVX-512 level (which only tests run).
#[inline(always)]
fn dpbusd<S: Simd>(simd: S, acc: i32x16<S>, a: i32x16<S>, b: i32x16<S>) -> i32x16<S> {
    match simd.level() {
        #[cfg(target_arch = "x86_64")]
        Level::Avx512(_) => {
            use core::arch::x86_64::{__m512i, _mm512_dpbusd_epi32};
            use fearless_simd::SimdInto;
            let (acc, a, b): (__m512i, __m512i, __m512i) = (acc.into(), a.into(), b.into());
            // SAFETY: fearless_simd's AVX-512 level requires AVX512-VNNI.
            unsafe { _mm512_dpbusd_epi32(acc, a, b) }.simd_into(simd)
        }
        #[allow(unreachable_patterns)]
        _ => {
            use fearless_simd::prelude::*;
            let (acc, a, b) = (acc.as_slice(), a.as_slice(), b.as_slice());
            let out: [i32; 16] = core::array::from_fn(|i| {
                let (x, y) = (a[i].to_le_bytes(), b[i].to_le_bytes());
                acc[i].wrapping_add((0..4).map(|t| x[t] as i32 * y[t] as i8 as i32).sum())
            });
            i32x16::from_slice(simd, &out)
        }
    }
}

/// Per-panel epilogue constants of the asm kernel, precomputed once per panel
/// (the tile path builds the same terms per tile in [`Tile`]).
#[cfg(target_arch = "x86_64")]
struct PanelTerms {
    /// `za * col_sums`, per column.
    col_term: [core::arch::x86_64::__m256i; 8],
    /// `s - zb`, per column (only applied when `row_term`).
    factor: [core::arch::x86_64::__m256i; 8],
    /// `e.scale * col_scale`, per column, as `f32`.
    scale: [core::arch::x86_64::__m256i; 8],
    /// The bias, or zeros, as `f32` (always added, like [`finish`]).
    bias: [core::arch::x86_64::__m256i; 8],
    row_term: bool,
    relu: bool,
    /// Columns of the panel that are real (the last one can be partial).
    width: usize,
}

#[cfg(target_arch = "x86_64")]
impl PanelTerms {
    /// # Safety
    /// `w.col_sums`/`w.row_sum_factor`/`col_scale` are padded to whole panels
    /// (`jp + 1` panels exist); `bias` is either `None` or holds `n` values.
    unsafe fn new(
        jp: usize,
        width: usize,
        za: i32,
        w: &QuadWeights,
        col_scale: &[f32],
        e: &Epilogue,
    ) -> Self {
        use core::arch::x86_64::{
            __m256i, _mm256_castps_si256, _mm256_loadu_si256, _mm256_mul_ps,
            _mm256_mullo_epi32, _mm256_set1_epi32, _mm256_set1_ps,
        };
        let j0 = jp * NR;
        let load_i = |s: &[i32], v: usize| _mm256_loadu_si256(s[j0 + 8 * v..].as_ptr().cast());
        let load_f = |s: &[f32], v: usize| {
            core::arch::x86_64::_mm256_loadu_ps(s[j0 + 8 * v..].as_ptr())
        };
        let za = _mm256_set1_epi32(za);
        let col_term = core::array::from_fn(|v| _mm256_mullo_epi32(za, load_i(&w.col_sums, v)));
        let factor = core::array::from_fn(|v| load_i(&w.row_sum_factor, v));
        // Per-column scales, lane for lane: `e.scale * col_scale[j]` is what
        // `finish` computes per column, so the products are bit-identical.
        let scale: [__m256i; 8] = core::array::from_fn(|v| {
            _mm256_castps_si256(_mm256_mul_ps(_mm256_set1_ps(e.scale), load_f(col_scale, v)))
        });
        // The tile path pads the bias with zeros to a whole panel; so does this.
        let mut flat = [0.0f32; NR];
        if let Some(b) = e.bias {
            flat[..width].copy_from_slice(&b[j0..][..width]);
        }
        let bias: [__m256i; 8] = core::array::from_fn(|v| {
            // `flat` is panel-local: no `j0` offset here (unlike the padded
            // per-model columns above).
            _mm256_castps_si256(core::arch::x86_64::_mm256_loadu_ps(flat[8 * v..].as_ptr()))
        });
        Self {
            col_term,
            factor,
            scale,
            bias,
            row_term: w.row_term,
            relu: matches!(e.act, Some(Act::Relu)),
            width,
        }
    }
}

/// One row of A (`kq` quads) against one panel of B, with [`finish`]'s epilogue
/// fused: the accumulators never leave the ymm registers between the `vpdpbusd`
/// loop and the vector epilogue. `vpdpbusd` must be written as `asm!` with the
/// `{vex}` decoration: rustc resolves `_mm256_dpbusd_epi32` to the `avx512vnni`
/// definition and LLVM's assembler picks the EVEX form by default — either
/// SIGILLs on AVX_VNNI-only CPUs (Alder Lake+), which have only the VEX form.
///
/// # Safety
/// `avxvnni` must be available; `a_row` covers `kq` `i32`, `b_panel` `kq * 64`;
/// `c_row` covers `t.width` `f32` (a full panel writes all 64).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "avxvnni")]
unsafe fn vnni_row(
    a_row: *const i32,
    b_panel: *const i32,
    c_row: *mut f32,
    kq: usize,
    rs: i32,
    t: &PanelTerms,
) {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_add_ps, _mm256_castps_si256, _mm256_castsi256_ps,
        _mm256_cvtepi32_ps, _mm256_loadu_si256, _mm256_max_ps, _mm256_mullo_epi32,
        _mm256_mul_ps, _mm256_set1_epi32, _mm256_setzero_si256, _mm256_storeu_ps,
        _mm256_sub_epi32,
    };
    let mut acc: [__m256i; 8] = core::array::from_fn(|_| _mm256_setzero_si256());
    for q in 0..kq {
        let av: __m256i;
        // SAFETY: reads `a_row[q]`, which covers `kq` quads.
        core::arch::asm!(
            "vpbroadcastd {av}, dword ptr [{a} + {q}*4]",
            av = out(ymm_reg) av,
            a = in(reg) a_row,
            q = in(reg) q,
            options(nostack, nomem),
        );
        let bp = b_panel.add(q * 64);
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) =
            (acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]);
        // SAFETY: reads the panel's quad row `q` (64 `i32` at `bp`).
        core::arch::asm!(
            "{{vex}} vpdpbusd {a0}, {av}, ymmword ptr [{bp} + 0]",
            "{{vex}} vpdpbusd {a1}, {av}, ymmword ptr [{bp} + 32]",
            "{{vex}} vpdpbusd {a2}, {av}, ymmword ptr [{bp} + 64]",
            "{{vex}} vpdpbusd {a3}, {av}, ymmword ptr [{bp} + 96]",
            "{{vex}} vpdpbusd {a4}, {av}, ymmword ptr [{bp} + 128]",
            "{{vex}} vpdpbusd {a5}, {av}, ymmword ptr [{bp} + 160]",
            "{{vex}} vpdpbusd {a6}, {av}, ymmword ptr [{bp} + 192]",
            "{{vex}} vpdpbusd {a7}, {av}, ymmword ptr [{bp} + 224]",
            a0 = inlateout(ymm_reg) a0,
            a1 = inlateout(ymm_reg) a1,
            a2 = inlateout(ymm_reg) a2,
            a3 = inlateout(ymm_reg) a3,
            a4 = inlateout(ymm_reg) a4,
            a5 = inlateout(ymm_reg) a5,
            a6 = inlateout(ymm_reg) a6,
            a7 = inlateout(ymm_reg) a7,
            av = in(ymm_reg) av,
            bp = in(reg) bp,
            options(nostack, readonly),
        );
        (acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]) =
            (a0, a1, a2, a3, a4, a5, a6, a7);
    }
    // [`finish`]'s arithmetic, lane for lane: the same wrapping i32 terms and
    // the same f32 conversion, so the results are bit-identical to the tile path.
    let rsv = _mm256_set1_epi32(rs);
    let zero = _mm256_setzero_si256();
    for v in 0..8 {
        let mut sum = _mm256_sub_epi32(acc[v], t.col_term[v]);
        if t.row_term {
            sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(rsv, t.factor[v]));
        }
        let mut x = _mm256_mul_ps(_mm256_cvtepi32_ps(sum), _mm256_castsi256_ps(t.scale[v]));
        x = _mm256_add_ps(x, _mm256_castsi256_ps(t.bias[v]));
        if t.relu {
            x = _mm256_max_ps(x, _mm256_castsi256_ps(zero));
        }
        if t.width == NR {
            _mm256_storeu_ps(c_row.add(8 * v), x);
        } else {
            // The panel's tail: the vector result goes through the stack, and
            // only the real columns reach `c_row`.
            let mut flat = [0.0f32; 8];
            _mm256_storeu_ps(flat.as_mut_ptr(), x);
            let lo = t.width.min(8 * (v + 1)).saturating_sub(8 * v);
            c_row.add(8 * v).copy_from_nonoverlapping(flat.as_ptr(), lo);
        }
    }
}

/// `qgemm` on an AVX_VNNI CPU (256-bit `vpdpbusd` without AVX-512): one fused
/// kernel per row and panel, bit-identical to the tile path (the same wrapping
/// `i32` terms and f32 ops as [`finish`]). Any `m` and `n`; B's zero padding past
/// `k` and `n` makes the panel's extra lanes zero. Returns false when the CPU
/// lacks the instruction (the caller falls back to [`qgemm`], which emulates it).
pub(crate) fn vnni_asm_qgemm(
    a: &[i32],
    row_sums: &[i32],
    m: usize,
    lda: usize,
    za: i32,
    w: &QuadWeights,
    n: usize,
    col_scale: &[f32],
    e: &Epilogue,
    c: &mut [f32],
) -> bool {
    // The asm epilogue only handles the plain and `Relu` forms; a requant snap
    // or another act falls back to the tile engine, which applies them exactly.
    if e.requant.is_some() || e.act.is_some_and(|a| !matches!(a, Act::Relu)) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !avxvnni_available() || !std::is_x86_feature_detected!("avx2") {
            return false;
        }
        assert!(lda >= w.quads && a.len() >= m.saturating_sub(1) * lda + w.quads);
        assert!(row_sums.len() >= m && c.len() >= m * n && col_scale.len() >= n.div_ceil(NR) * NR);
        assert!(e.bias.is_none_or(|b| b.len() >= n));
        // SAFETY: the features are detected and the asserts above cover every
        // access: `a`'s `m` rows of `lda` quads, the panels of `w.data`, `m * n`
        // of `c`, and the padded `col_scale`/`col_sums`/`row_sum_factor`.
        unsafe {
            // Single-threaded: rows are independent and every element's depth
            // summation keeps its order.
            crate::kernels::enable_ftz();
            let panels = n.div_ceil(NR);
            let terms: Vec<PanelTerms> = (0..panels)
                .map(|jp| {
                    let j0 = jp * NR;
                    PanelTerms::new(jp, NR.min(n - j0), za, w, col_scale, e)
                })
                .collect();
            for r in 0..m {
                let a_row = a[r * lda..].as_ptr();
                for jp in 0..panels {
                    vnni_row(
                        a_row,
                        w.data[jp * w.quads * NR..].as_ptr(),
                        c[r * n + jp * NR..].as_mut_ptr(),
                        w.quads,
                        row_sums[r],
                        &terms[jp],
                    );
                }
            }
        }
        return true;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (a, row_sums, m, lda, za, w, n, col_scale, e, c);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::qgemm::{Layout, QWeights};
    use crate::kernels::test_util::{Rng, assert_same_bits, levels};

    /// The asm kernel against the tile path, which emulates `vpdpbusd` off the AVX-512
    /// level: the same quantized A, the same weights, bit-identical C. Unlike `run_at`
    /// (which would dispatch to the kernel itself on this CPU) this calls both paths
    /// directly, so a wrong lane or correction term fails here with a small shape.
    #[test]
    fn test_vnni_asm_kernel_matches_the_tile_path() {
        let mut rng = Rng::new(23);
        // Full and partial panels, depths across quad boundaries, the empty depth.
        let sizes = [
            (1, 1, 64), (1, 2, 1), (2, 3, 63), (3, 7, 65), (5, 64, 128), (4, 63, 96),
            (6, 384, 100), (16, 96, 192), (13, 9, 130), (17, 0, 9), (8, 1100, 64),
        ];
        if !avxvnni_available() {
            // Nothing to compare against: the tile emulation still runs below.
            return;
        }
        for level in levels() {
            for &(m, k, n) in &sizes {
                for case in 0..4 {
                    let signed = case % 2 == 0;
                    let per_col = case >= 2;
                    let raw: Vec<u8> = (0..k * n).map(|_| rng.f32(0.0, 256.0) as u8).collect();
                    let zp: Vec<i32> = (0..if per_col { n } else { 1 })
                        .map(|_| match case {
                            0 => 0,
                            _ if signed => rng.f32(-20.0, 20.0) as i32,
                            _ => rng.f32(0.0, 256.0) as i32,
                        })
                        .collect();
                    let ws: Vec<f32> =
                        (0..if per_col { n } else { 1 }).map(|_| rng.f32(0.001, 0.1)).collect();
                    let w = QWeights::with_layout(Layout::Quads, &raw, k, n, signed, &zp, &ws);
                    let q = w.packed_quads();
                    let x = rng.vec(m * k, -3.0, 3.0);
                    let (sa, za) = (rng.f32(0.01, 0.05), rng.f32(0.0, 256.0) as i32);
                    let bias = rng.vec(n, -1.0, 1.0);
                    let relu = case == 1;
                    let e = Epilogue {
                        scale: sa,
                        requant: None,
                        bias: (case != 3).then_some(&bias[..]),
                        act: relu.then_some(Act::Relu),
                    };

                    let (mut a, mut sums) = (AVec::new(128), AVec::new(128));
                    quantize_rows(level, &x, m, k, sa, za, &mut a, &mut sums);
                    let quads = k.div_ceil(4);
                    let (mut got, mut want) = (vec![f32::NAN; m * n], vec![f32::NAN; m * n]);
                    let asm = vnni_asm_qgemm(&a, &sums, m, quads, za, q, n, &w.padded_scales(), &e, &mut got);
                    if e.requant.is_some() || e.act.is_some_and(|x| !matches!(x, Act::Relu)) {
                        // The asm epilogue refuses these; the tile engine below is
                        // the one under test for them.
                        assert!(!asm, "{level:?} {m}x{k}x{n} case {case}: the kernel should refuse requant/act epilogues");
                    } else {
                        assert!(
                            asm,
                            "{level:?} {m}x{k}x{n} case {case}: the kernel refused"
                        );
                    }
                    qgemm(level, &a, &sums, m, quads, za, q, n, &w.padded_scales(), &e, &mut want);
                    assert_same_bits(&got, &want, &format!("{level:?} {m}x{k}x{n} case {case}"));
                }
            }
        }
    }

}
