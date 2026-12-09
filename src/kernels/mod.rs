pub mod activations;
#[cfg(target_arch = "x86_64")]
pub mod avx;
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
#[cfg(target_arch = "aarch64")]
pub mod neon;
pub mod norm;
pub mod pooling;
pub mod qgemm;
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
pub use conv1d::conv1d;
pub use conv1d::conv1d_fused;
pub use conv2d::{
    conv_transpose, conv2d, conv2d_fused, conv2d_silu, gather_elements, max_pool2d,
    print_conv_stats, reset_conv_stats, resize_nearest, topk,
};
pub use conv_integer::{ConvWeights, conv_integer, conv_integer_packed};
pub use gemm::{gemm, matmul, matmul_fused_add};
pub use manipulation::*;
pub use manipulation::{split, where_op};
pub use math::*;
pub use math::{cos, cumsum, einsum_bs_d_bsd, exp, expand, greater_or_equal, hard_sigmoid, less, leaky_relu, logical_and, logical_or, logical_xor, min_max, neg, range, sin, tile};
pub use norm::*;
pub use pooling::*;
pub use pooling::{average_pool2d, global_average_pool};
pub use qgemm::{QWeights, mat_mul_integer_qweights, qlinear_dynamic, qlinear_static};
pub use qmatmul_i8::{QuantizedWeights, prepare_quantized_weights, qmatmul_i8};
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
    // MXCSR is per-thread: worker threads (rayon) start with denormals enabled,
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
