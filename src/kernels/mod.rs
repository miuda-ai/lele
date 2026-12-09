#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub(crate) mod accelerate;
pub mod activations;
/// Denormals are the smallest `f32`s (below ~1.2e-38) and show up naturally in
/// long-tail data like softmax probabilities. On x86 a multiply-add with a
/// denormal operand takes a microcode assist, which costs ~100 cycles: the same
/// GEMM runs 100x+ slower. ARM evaluates them in hardware, so this is an x86-only
/// cliff. Every BLAS and ONNX Runtime flushes them; `FTZ` (results) and `DAZ`
/// (operands) in `MXCSR` do the same here.
///
/// `MXCSR` is per-thread, so the flag is checked once per thread. The numerical
/// effect is confined to values below the normal `f32` range, which are zeroed;
/// set `LELE_FLUSH_DENORMALS=0` to keep them.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn enable_flush_denormals() {
    use std::cell::Cell;
    use std::sync::OnceLock;

    static WANTED: OnceLock<bool> = OnceLock::new();
    let wanted = *WANTED.get_or_init(|| {
        std::env::var_os("LELE_FLUSH_DENORMALS").is_none_or(|v| v != "0")
    });
    if !wanted {
        return;
    }

    thread_local! {
        static DONE: Cell<bool> = const { Cell::new(false) };
    }
    DONE.with(|done| {
        if !done.get() {
            use core::arch::x86_64::{_mm_getcsr, _mm_setcsr};
            // SAFETY: reading and writing MXCSR needs no memory safety.
            unsafe { _mm_setcsr(_mm_getcsr() | (1 << 15) | (1 << 6)) };
            done.set(true);
        }
    });
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub fn enable_flush_denormals() {}
pub(crate) mod bias_act;
pub(crate) mod binary;
pub mod conv1d;
pub(crate) mod conv1d_direct;
pub mod conv2d;
pub mod conv_integer;
pub mod fft;
pub mod gemm;
pub mod manipulation;
pub mod math;
pub mod matmul;
pub(crate) mod matmul_dot;
pub(crate) mod matmul_nn;
pub mod norm;
pub mod pooling;
pub mod qgemm;
pub(crate) mod qgemm_dot;
pub(crate) mod qgemm_vnni;
pub mod qmatmul_i8;
pub mod quantization;
pub mod rnn;
pub mod shape;
pub(crate) mod simd;
pub(crate) mod simd_math;
#[cfg(test)]
pub(crate) mod test_util;
pub mod timing;
pub mod utils;
pub(crate) mod window2d;
pub use bias_act::{Act, act_inplace, activated};
pub use conv_integer::{ConvWeights, conv_integer, conv_integer_packed};
pub use conv1d::{conv1d, conv1d_pointwise};
pub use conv1d::conv1d_fused;
pub use conv2d::{
    conv_transpose, conv2d, conv2d_fused, gather_elements, max_pool2d, resize_nearest,
    topk,
};
pub use gemm::{
    PackedF16, WeightElem, gemm, linear_swiglu, matmul, matmul_act, matmul_fused_add,
    matmul_fused_add_act, weight_only_matmul,
};
pub use matmul::Codes;
pub use manipulation::*;
pub use manipulation::{split, where_op};
pub use math::*;
pub use math::{
    cos, cumsum, einsum_bs_d_bsd, exp, expand, greater_or_equal, hard_sigmoid, leaky_relu, less,
    logical_and, logical_or, logical_xor, min_max, neg, range, sin, tile,
};
pub use norm::*;
pub use pooling::*;
pub use pooling::{average_pool2d, global_average_pool};
pub use qgemm::{
    QWeights, Requant, mat_mul_integer_qweights, qlinear_dynamic, qlinear_static, qmatmul_acts,
};
pub use qmatmul_i8::{prepare_quantized_weights, qmatmul_i8};
pub use quantization::*;
pub use rnn::*;
pub use shape::*;

#[cfg(test)]
mod qfail_test;

/// x86: flush denormal results to zero and treat denormal inputs as zero
/// (MXCSR's FTZ + DAZ flags). Codecs and attention blocks produce denormals
/// (SiLU underflows to them on large negative inputs), and every scalar/SIMD
/// op that touches one takes the microcode assist - a 35x GEMM slowdown in
/// the moss audio codec. Audio engines universally run denormals-are-zero;
/// the values sit below -300 dBFS, and aarch64 NEON (this crate's other
/// target) flushes them by default, so this makes x86 match arm.
///
/// Idempotent; the generated models call it once from `new`.
#[cfg(target_arch = "x86_64")]
pub fn enable_ftz() {
    // MXCSR is per-thread: every thread that runs kernels sets it explicitly,
    // so this sets the flags on every calling thread - cheap (one CSR write),
    // idempotent, and required for the parallel GEMM workers.
    unsafe {
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        // FTZ (bit 15) | DAZ (bit 6)
        _mm_setcsr(_mm_getcsr() | 0x8040);
    }
}

/// aarch64 NEON flushes denormals by default: nothing to do.
#[cfg(not(target_arch = "x86_64"))]
pub fn enable_ftz() {}
