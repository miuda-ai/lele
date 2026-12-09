use crate::kernels::binary::{self, Op};
use crate::kernels::simd::simd_call;
use crate::kernels::simd_math as vm;
use crate::kernels::utils;
use crate::tensor::TensorView;
use fearless_simd::{Level, Simd};
use fearless_simd_macros::simd;
use std::borrow::Cow;

/// Runs the elementwise kernel `kernel` over `input`.
///
/// An input shorter than a vector goes through a zero-padded copy rather than
/// a scalar loop, so that every element sees the same arithmetic whatever the
/// length: a fused kernel has to match the chain it replaces bit for bit at
/// every size.
fn unary<'a>(
    input: &TensorView<'_>,
    out: &'a mut Vec<f32>,
    kernel: impl Fn(Level, &[f32], &mut [f32]),
) -> TensorView<'a> {
    const LANES: usize = 16;
    let n = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, n) };
    if n >= LANES {
        kernel(Level::new(), &input.data, out);
    } else {
        let (mut padded, mut padded_out) = ([0.0f32; LANES], [0.0f32; LANES]);
        padded[..n].copy_from_slice(&input.data);
        kernel(Level::new(), &padded, &mut padded_out);
        out.copy_from_slice(&padded_out[..n]);
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: Cow::Owned(input.shape.to_vec()),
    }
}

// These stream memory but spend a long polynomial on every element, so AVX-512
// might pay off for them; until measured on a CPU that has it they run at
// AVX2, like the norms (see `simd_call!`).

fn sigmoid_into(level: Level, src: &[f32], out: &mut [f32]) {
    simd_call!(level, max = Avx2, sigmoid_simd(src, out))
}

#[simd]
fn sigmoid_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32]) {
    vm::map!(simd, src, out, vm::sigmoid)
}

fn sin_into(level: Level, src: &[f32], out: &mut [f32]) {
    simd_call!(level, max = Avx2, sin_simd(src, out))
}

#[simd]
fn sin_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32]) {
    vm::map!(simd, src, out, vm::sin)
}

fn cos_into(level: Level, src: &[f32], out: &mut [f32]) {
    simd_call!(level, max = Avx2, cos_simd(src, out))
}

#[simd]
fn cos_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32]) {
    vm::map!(simd, src, out, vm::cos)
}

fn silu_into(level: Level, src: &[f32], out: &mut [f32]) {
    simd_call!(level, max = Avx2, silu_simd(src, out))
}

#[simd]
fn silu_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32]) {
    vm::map!(simd, src, out, vm::silu)
}

fn swish_shift_into(level: Level, src: &[f32], shift: f32, out: &mut [f32]) {
    simd_call!(level, max = Avx2, swish_shift_simd(src, shift, out))
}

#[simd]
fn swish_shift_simd<S: Simd>(simd: S, src: &[f32], shift: f32, out: &mut [f32]) {
    vm::map!(simd, src, out, vm::swish_shift, shift)
}

fn tanh_into(level: Level, src: &[f32], out: &mut [f32]) {
    simd_call!(level, max = Avx2, tanh_simd(src, out))
}

#[simd]
fn tanh_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32]) {
    vm::map!(simd, src, out, vm::tanh)
}

fn erf_into(level: Level, src: &[f32], out: &mut [f32]) {
    simd_call!(level, max = Avx2, erf_simd(src, out))
}

#[simd]
fn erf_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32]) {
    vm::map!(simd, src, out, vm::erf)
}

fn gelu_erf_into(level: Level, src: &[f32], out: &mut [f32]) {
    simd_call!(level, max = Avx2, gelu_erf_simd(src, out))
}

#[simd]
fn gelu_erf_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32]) {
    vm::map!(simd, src, out, vm::gelu_erf)
}

fn gelu_into(level: Level, src: &[f32], out: &mut [f32]) {
    simd_call!(level, max = Avx2, gelu_simd(src, out))
}

#[simd]
fn gelu_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32]) {
    vm::map!(simd, src, out, vm::gelu)
}

fn fast_gelu_into(level: Level, src: &[f32], out: &mut [f32]) {
    simd_call!(level, max = Avx2, fast_gelu_simd(src, out))
}

#[simd]
fn fast_gelu_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32]) {
    vm::map!(simd, src, out, vm::fast_gelu)
}

fn exp_into(level: Level, src: &[f32], out: &mut [f32]) {
    simd_call!(level, max = Avx2, exp_simd(src, out))
}

#[simd]
fn exp_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32]) {
    vm::map!(simd, src, out, vm::exp_saturating)
}

// Pure streaming kernels with almost no arithmetic: these are the ones that
// lose to a 512-bit access split across cache lines, so the cap matters most.

fn relu_into(level: Level, src: &[f32], out: &mut [f32]) {
    simd_call!(level, max = Avx2, relu_simd(src, out))
}

#[simd]
fn relu_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32]) {
    vm::map!(simd, src, out, vm::relu)
}

fn leaky_relu_into(level: Level, src: &[f32], out: &mut [f32], alpha: f32) {
    simd_call!(level, max = Avx2, leaky_relu_simd(src, out, alpha))
}

#[simd]
fn leaky_relu_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32], alpha: f32) {
    use fearless_simd::prelude::*;
    let alpha = fearless_simd::f32x16::splat(simd, alpha);
    vm::map!(simd, src, out, vm::leaky_relu, alpha)
}

fn elu_into(level: Level, src: &[f32], out: &mut [f32], alpha: f32) {
    simd_call!(level, max = Avx2, elu_simd(src, out, alpha))
}

#[simd]
fn elu_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32], alpha: f32) {
    use fearless_simd::prelude::*;
    let alpha = fearless_simd::f32x16::splat(simd, alpha);
    vm::map!(simd, src, out, vm::elu, alpha)
}

fn sqrt_into(level: Level, src: &[f32], out: &mut [f32]) {
    simd_call!(level, max = Avx2, sqrt_simd(src, out))
}

#[simd]
fn sqrt_simd<S: Simd>(simd: S, src: &[f32], out: &mut [f32]) {
    vm::map!(simd, src, out, vm::sqrt)
}

pub trait ElementOps: Copy + PartialOrd + PartialEq + std::fmt::Debug + Sized + 'static {
    fn constant_min() -> Self;
    fn constant_max() -> Self;
    fn pow(self, exp: Self) -> Self;
    fn clamp_val(self, min: Self, max: Self) -> Self;
    fn as_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
}

impl ElementOps for f32 {
    fn constant_min() -> Self {
        f32::NEG_INFINITY
    }
    fn constant_max() -> Self {
        f32::INFINITY
    }
    fn pow(self, exp: Self) -> Self {
        self.powf(exp)
    }
    fn clamp_val(self, min: Self, max: Self) -> Self {
        self.clamp(min, max)
    }
    fn as_f32(self) -> f32 {
        self
    }
    fn from_f32(v: f32) -> Self {
        v
    }
}

impl ElementOps for i64 {
    fn constant_min() -> Self {
        i64::MIN
    }
    fn constant_max() -> Self {
        i64::MAX
    }
    fn pow(self, exp: Self) -> Self {
        if exp < 0 { 0 } else { self.pow(exp as u32) }
    }
    fn clamp_val(self, min: Self, max: Self) -> Self {
        self.clamp(min, max)
    }
    fn as_f32(self) -> f32 {
        self as f32
    }
    fn from_f32(v: f32) -> Self {
        v as i64
    }
}

pub fn min_max<'b, 'a>(input: &TensorView<'b>, _output: &'a mut Vec<f32>) -> (f32, f32) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &val in input.data.iter() {
        if val < min {
            min = val;
        }
        if val > max {
            max = val;
        }
    }
    (min, max)
}
fn broadcast_binary_op<'b, 'a, T, F>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    output_buf: &'a mut Vec<T>,
    op: F,
) -> TensorView<'a, T>
where
    T: Clone + Copy + std::fmt::Debug,
    F: Fn(T, T) -> T,
{
    crate::kernels::enable_flush_denormals();
    let out_shape = utils::broadcast_shapes(&a.shape, &b.shape).unwrap_or_else(|| {
        panic!(
            "Shapes not broadcastable: a={:?} b={:?}",
            &*a.shape, &*b.shape
        )
    });
    let numel = out_shape.iter().product::<usize>();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(output_buf, numel) };
    let dims = out_shape.len();
    let o_slice = output_buf.as_mut_slice();

    // Fast path: scalar broadcast
    if a.data.len() == 1 {
        let val_a = a.data[0];
        for i in 0..numel {
            o_slice[i] = op(val_a, b.data[i]);
        }
        return TensorView {
            data: Cow::Borrowed(output_buf),
            shape: Cow::Owned(out_shape),
        };
    }
    if b.data.len() == 1 {
        let val_b = b.data[0];
        for i in 0..numel {
            o_slice[i] = op(a.data[i], val_b);
        }
        return TensorView {
            data: Cow::Borrowed(output_buf),
            shape: Cow::Owned(out_shape),
        };
    }

    // Fast path: same shape — no broadcasting needed, direct elementwise
    if a.data.len() == numel && b.data.len() == numel {
        let a_slice = &a.data;
        let b_slice = &b.data;
        for i in 0..numel {
            unsafe {
                *o_slice.get_unchecked_mut(i) =
                    op(*a_slice.get_unchecked(i), *b_slice.get_unchecked(i));
            }
        }
        return TensorView {
            data: Cow::Borrowed(output_buf),
            shape: Cow::Owned(out_shape),
        };
    }

    // Fast path: row-broadcast b (e.g. [M,N] + [1,N] or [M,N] + [N])
    if dims >= 2 && b.data.len() == out_shape[dims - 1] {
        let n = out_shape[dims - 1];
        let rows = numel / n;
        let a_slice = &a.data;
        let b_slice = &b.data;
        if a.data.len() == numel {
            for r in 0..rows {
                let base = r * n;
                for c in 0..n {
                    unsafe {
                        *o_slice.get_unchecked_mut(base + c) =
                            op(*a_slice.get_unchecked(base + c), *b_slice.get_unchecked(c));
                    }
                }
            }
            return TensorView {
                data: Cow::Borrowed(output_buf),
                shape: Cow::Owned(out_shape),
            };
        }
    }

    // Fast path: row-broadcast a (e.g. [1,N] + [M,N])
    if dims >= 2 && a.data.len() == out_shape[dims - 1] {
        let n = out_shape[dims - 1];
        let rows = numel / n;
        let a_slice = &a.data;
        let b_slice = &b.data;
        if b.data.len() == numel {
            for r in 0..rows {
                let base = r * n;
                for c in 0..n {
                    unsafe {
                        *o_slice.get_unchecked_mut(base + c) =
                            op(*a_slice.get_unchecked(c), *b_slice.get_unchecked(base + c));
                    }
                }
            }
            return TensorView {
                data: Cow::Borrowed(output_buf),
                shape: Cow::Owned(out_shape),
            };
        }
    }

    // Fast path: channel-wise broadcast for NCHW tensors.
    // Handles [1,C,H,W] op [1,C,1,1] and [1,C,H,W] op [C] (per-channel scale/bias).
    // This covers the dominant case after INT8 conv: scaled_output op channel_bias.
    if dims == 4 && out_shape[0] == 1 {
        let c = out_shape[1];
        let hw = out_shape[2] * out_shape[3];
        // Case A: a is full [1,C,H,W], b is [1,C,1,1] or [C,1,1] or [C]
        if a.data.len() == numel && (b.data.len() == c) {
            let a_slice = &a.data;
            let b_slice = &b.data;
            for ch in 0..c {
                let bv = b_slice[ch];
                let base = ch * hw;
                for i in 0..hw {
                    unsafe {
                        *o_slice.get_unchecked_mut(base + i) =
                            op(*a_slice.get_unchecked(base + i), bv);
                    }
                }
            }
            return TensorView {
                data: Cow::Borrowed(output_buf),
                shape: Cow::Owned(out_shape),
            };
        }
        // Case B: b is full [1,C,H,W], a is [1,C,1,1] or [C]
        if b.data.len() == numel && (a.data.len() == c) {
            let a_slice = &a.data;
            let b_slice = &b.data;
            for ch in 0..c {
                let av = a_slice[ch];
                let base = ch * hw;
                for i in 0..hw {
                    unsafe {
                        *o_slice.get_unchecked_mut(base + i) =
                            op(av, *b_slice.get_unchecked(base + i));
                    }
                }
            }
            return TensorView {
                data: Cow::Borrowed(output_buf),
                shape: Cow::Owned(out_shape),
            };
        }
    }

    // Fast path: 2D outer-product broadcast [1,N] op [M,1] or [M,1] op [1,N] → [*,M,N]
    // Common in attention mask computation (e.g. range subtraction)
    if dims >= 2 {
        let rows = out_shape[dims - 2];
        let cols = out_shape[dims - 1];
        let leading = numel / (rows * cols);
        let a_last = a.shape[a.shape.len() - 1];
        let a_prev = if a.shape.len() >= 2 {
            a.shape[a.shape.len() - 2]
        } else {
            1
        };
        let b_last = b.shape[b.shape.len() - 1];
        let b_prev = if b.shape.len() >= 2 {
            b.shape[b.shape.len() - 2]
        } else {
            1
        };
        // a is [1,N] (a_prev==1, a_last==cols), b is [M,1] (b_prev==rows, b_last==1).
        // Only when they have no leading dimensions: the loops below index a by
        // column and b by row alone.
        if a_prev == 1
            && a_last == cols
            && b_prev == rows
            && b_last == 1
            && cols > 1
            && rows > 1
            && a.data.len() == cols
            && b.data.len() == rows
        {
            let a_slice = &a.data;
            let b_slice = &b.data;
            for l in 0..leading {
                let lbase = l * rows * cols;
                for r in 0..rows {
                    let bv = b_slice[r];
                    let base = lbase + r * cols;
                    for c in 0..cols {
                        unsafe {
                            *o_slice.get_unchecked_mut(base + c) =
                                op(*a_slice.get_unchecked(c), bv);
                        }
                    }
                }
            }
            return TensorView {
                data: Cow::Borrowed(output_buf),
                shape: Cow::Owned(out_shape),
            };
        }
        // a is [M,1] (a_prev==rows, a_last==1), b is [1,N] (b_prev==1, b_last==cols)
        if a_prev == rows
            && a_last == 1
            && b_prev == 1
            && b_last == cols
            && cols > 1
            && rows > 1
            && a.data.len() == rows
            && b.data.len() == cols
        {
            let a_slice = &a.data;
            let b_slice = &b.data;
            for l in 0..leading {
                let lbase = l * rows * cols;
                for r in 0..rows {
                    let av = a_slice[r];
                    let base = lbase + r * cols;
                    for c in 0..cols {
                        unsafe {
                            *o_slice.get_unchecked_mut(base + c) =
                                op(av, *b_slice.get_unchecked(c));
                        }
                    }
                }
            }
            return TensorView {
                data: Cow::Borrowed(output_buf),
                shape: Cow::Owned(out_shape),
            };
        }
    }

    // General broadcast: coordinate-based indexing
    let mk_strides = |shape: &[usize], target_dims: usize| -> Vec<usize> {
        let mut strides = vec![0; target_dims];
        let mut curr = 1;
        let offset = target_dims - shape.len();
        for i in (0..shape.len()).rev() {
            if shape[i] != 1 {
                strides[offset + i] = curr;
            }
            curr *= shape[i];
        }
        strides
    };
    let a_strides = mk_strides(&a.shape, dims);
    let b_strides = mk_strides(&b.shape, dims);
    let mut coords = vec![0; dims];
    let mut off_a = 0;
    let mut off_b = 0;
    let o_slice = output_buf.as_mut_slice();
    for j in 0..numel {
        unsafe {
            *o_slice.get_unchecked_mut(j) =
                op(*a.data.get_unchecked(off_a), *b.data.get_unchecked(off_b));
        }
        for i in (0..dims).rev() {
            coords[i] += 1;
            if coords[i] < out_shape[i] {
                off_a += a_strides[i];
                off_b += b_strides[i];
                break;
            } else {
                off_a -= (coords[i] - 1) * a_strides[i];
                off_b -= (coords[i] - 1) * b_strides[i];
                coords[i] = 0;
            }
        }
    }
    TensorView {
        data: Cow::Borrowed(output_buf),
        shape: Cow::Owned(out_shape),
    }
}

fn broadcast_binary_op_to<'b, 'a, T, U, F>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    output_buf: &'a mut Vec<U>,
    op: F,
) -> TensorView<'a, U>
where
    T: Clone + Copy + std::fmt::Debug,
    U: Clone + Copy + std::fmt::Debug,
    F: Fn(T, T) -> U,
{
    let out_shape = utils::broadcast_shapes(&a.shape, &b.shape).unwrap_or_else(|| {
        panic!(
            "Shapes not broadcastable: a={:?} b={:?}",
            &*a.shape, &*b.shape
        )
    });
    let numel = out_shape.iter().product::<usize>();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(output_buf, numel) };
    let dims = out_shape.len();
    if a.data.len() == 1 {
        let val_a = a.data[0];
        let b_slice = &b.data;
        let o_slice = output_buf.as_mut_slice();
        for i in 0..numel {
            o_slice[i] = op(val_a, b_slice[i]);
        }
        return TensorView {
            data: Cow::Borrowed(output_buf),
            shape: Cow::Owned(out_shape),
        };
    }
    if b.data.len() == 1 {
        let val_b = b.data[0];
        let a_slice = &a.data;
        let o_slice = output_buf.as_mut_slice();
        for i in 0..numel {
            o_slice[i] = op(a_slice[i], val_b);
        }
        return TensorView {
            data: Cow::Borrowed(output_buf),
            shape: Cow::Owned(out_shape),
        };
    }
    let mk_strides = |shape: &[usize], target_dims: usize| -> Vec<usize> {
        let mut strides = vec![0; target_dims];
        let mut curr = 1;
        let offset = target_dims - shape.len();
        for i in (0..shape.len()).rev() {
            if shape[i] != 1 {
                strides[offset + i] = curr;
            }
            curr *= shape[i];
        }
        strides
    };
    let a_strides = mk_strides(&a.shape, dims);
    let b_strides = mk_strides(&b.shape, dims);
    let mut coords = vec![0; dims];
    let mut off_a = 0;
    let mut off_b = 0;
    let o_slice = output_buf.as_mut_slice();
    for j in 0..numel {
        unsafe {
            *o_slice.get_unchecked_mut(j) =
                op(*a.data.get_unchecked(off_a), *b.data.get_unchecked(off_b));
        }
        for d in (0..dims).rev() {
            coords[d] += 1;
            // The strides of broadcast axes, and of axes an input lacks, are 0.
            if coords[d] < out_shape[d] {
                off_a += a_strides[d];
                off_b += b_strides[d];
                break;
            } else {
                coords[d] = 0;
                off_a -= a_strides[d] * (out_shape[d] - 1);
                off_b -= b_strides[d] * (out_shape[d] - 1);
            }
        }
    }
    TensorView {
        data: Cow::Borrowed(output_buf),
        shape: Cow::Owned(out_shape),
    }
}

pub fn add_timed<
    'b,
    'a,
    T: Clone + Copy + std::ops::Add<Output = T> + std::fmt::Debug + 'static,
>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let _t0 = if crate::kernels::timing::TIMING_ENABLED {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let r = add(a, b, out);
    if crate::kernels::timing::TIMING_ENABLED {
        crate::kernels::timing::OTHER_NS.fetch_add(
            _t0.unwrap().elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    r
}
pub fn add<'b, 'a, T: Clone + Copy + std::ops::Add<Output = T> + std::fmt::Debug + 'static>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let _t0 = if crate::kernels::timing::TIMING_ENABLED {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let result = add_inner(a, b, out);
    if crate::kernels::timing::TIMING_ENABLED {
        crate::kernels::timing::ADD_NS.fetch_add(
            _t0.unwrap().elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    result
}
fn add_inner<'b, 'a, T: Clone + Copy + std::ops::Add<Output = T> + std::fmt::Debug + 'static>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    if let Some(shape) = binary::try_f32(Op::Add, a, b, out) {
        return TensorView {
            data: Cow::Borrowed(out),
            shape: Cow::Owned(shape),
        };
    }
    if a.data.len() == b.data.len() && a.shape == b.shape {
        let len = a.data.len();
        // SAFETY: every element is written below before any is read.
        unsafe { utils::ensure_capacity(out, len) };
        let a_slice = &a.data;
        let b_slice = &b.data;
        let o_slice = out.as_mut_slice();
        for i in 0..len {
            unsafe {
                *o_slice.get_unchecked_mut(i) =
                    *a_slice.get_unchecked(i) + *b_slice.get_unchecked(i);
            }
        }
        return TensorView {
            data: Cow::Borrowed(out),
            shape: std::borrow::Cow::Owned(a.shape.to_vec()),
        };
    }
    broadcast_binary_op(a, b, out, |x, y| x + y)
}

pub fn mul<'b, 'a, T: Clone + Copy + std::ops::Mul<Output = T> + std::fmt::Debug + 'static>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let _t0 = if crate::kernels::timing::TIMING_ENABLED {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let r = mul_inner(a, b, out);
    if crate::kernels::timing::TIMING_ENABLED {
        crate::kernels::timing::MUL_NS.fetch_add(
            _t0.unwrap().elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    r
}
fn mul_inner<'b, 'a, T: Clone + Copy + std::ops::Mul<Output = T> + std::fmt::Debug + 'static>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    if let Some(shape) = binary::try_f32(Op::Mul, a, b, out) {
        return TensorView {
            data: Cow::Borrowed(out),
            shape: Cow::Owned(shape),
        };
    }
    if a.data.len() == b.data.len() && a.shape == b.shape {
        let len = a.data.len();
        // SAFETY: every element is written below before any is read.
        unsafe { utils::ensure_capacity(out, len) };
        let a_slice = &a.data;
        let b_slice = &b.data;
        let o_slice = out.as_mut_slice();
        for i in 0..len {
            unsafe {
                *o_slice.get_unchecked_mut(i) =
                    *a_slice.get_unchecked(i) * *b_slice.get_unchecked(i);
            }
        }
        return TensorView {
            data: Cow::Borrowed(out),
            shape: std::borrow::Cow::Owned(a.shape.to_vec()),
        };
    }
    broadcast_binary_op(a, b, out, |x, y| x * y)
}

pub fn sub<'b, 'a, T: Clone + Copy + std::ops::Sub<Output = T> + std::fmt::Debug + 'static>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    if let Some(shape) = binary::try_f32(Op::Sub, a, b, out) {
        return TensorView {
            data: Cow::Borrowed(out),
            shape: Cow::Owned(shape),
        };
    }
    if a.data.len() == b.data.len() && a.shape == b.shape {
        let len = a.data.len();
        // SAFETY: every element is written below before any is read.
        unsafe { utils::ensure_capacity(out, len) };
        let a_slice = &a.data;
        let b_slice = &b.data;
        let o_slice = out.as_mut_slice();
        for i in 0..len {
            unsafe {
                *o_slice.get_unchecked_mut(i) =
                    *a_slice.get_unchecked(i) - *b_slice.get_unchecked(i);
            }
        }
        return TensorView {
            data: Cow::Borrowed(out),
            shape: std::borrow::Cow::Owned(a.shape.to_vec()),
        };
    }
    let _r = broadcast_binary_op(a, b, out, |x, y| x - y);
    _r
}
pub fn reciprocal<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    let numel = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    for i in 0..numel {
        out[i] = 1.0 / input.data[i];
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: Cow::Owned(input.shape.to_vec()),
    }
}

/// Standard GELU activation: x * 0.5 * (1 + erf(x / sqrt(2)))
/// GELU evaluated in the exact operation order of the ONNX
/// `Div -> Erf -> Add -> Mul -> Mul` subgraph the compiler fuses:
/// `x * (0.5 * (1 + erf(x / sqrt(2))))`.
///
/// [`gelu`] is the same function with the division folded into a multiply and
/// the multiplies reassociated, which costs a fraction of an ulp. Fusing a
/// graph must not change results, so the compiler emits this instead.
pub fn gelu_erf<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, gelu_erf_into)
}

pub fn gelu<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, gelu_into)
}

/// Fast GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
/// This is faster than standard GELU and commonly used in GPT-2/BERT.
pub fn fast_gelu<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, fast_gelu_into)
}

pub fn erf<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, erf_into)
}

pub fn softplus<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    let numel = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    for i in 0..numel {
        let x = input.data[i];
        out[i] = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: Cow::Owned(input.shape.to_vec()),
    }
}
pub fn hard_sigmoid<'b, 'a>(
    input: &TensorView<'b>,
    alpha: f32,
    beta: f32,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    let numel = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    let i_slice = &input.data;
    let o_slice = out.as_mut_slice();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let alpha_v = vdupq_n_f32(alpha);
        let beta_v = vdupq_n_f32(beta);
        let zero_v = vdupq_n_f32(0.0);
        let one_v = vdupq_n_f32(1.0);
        let mut i = 0;
        while i + 4 <= numel {
            let x = vld1q_f32(i_slice.as_ptr().add(i));
            let mut r = vfmaq_f32(beta_v, alpha_v, x);
            r = vmaxq_f32(r, zero_v);
            r = vminq_f32(r, one_v);
            vst1q_f32(o_slice.as_mut_ptr().add(i), r);
            i += 4;
        }
        while i < numel {
            o_slice[i] = (alpha * i_slice[i] + beta).clamp(0.0, 1.0);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..numel {
        o_slice[i] = (alpha * i_slice[i] + beta).clamp(0.0, 1.0);
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: Cow::Owned(input.shape.to_vec()),
    }
}
pub fn tanh_kernel<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, tanh_into)
}

pub fn div<'b, 'a, T: Clone + Copy + std::ops::Div<Output = T> + std::fmt::Debug + 'static>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    if let Some(shape) = binary::try_f32(Op::Div, a, b, out) {
        return TensorView {
            data: Cow::Borrowed(out),
            shape: Cow::Owned(shape),
        };
    }
    if a.data.len() == b.data.len() && a.shape == b.shape {
        let len = a.data.len();
        // SAFETY: every element is written below before any is read.
        unsafe { utils::ensure_capacity(out, len) };
        let a_slice = &a.data;
        let b_slice = &b.data;
        let o_slice = out.as_mut_slice();
        for i in 0..len {
            unsafe {
                *o_slice.get_unchecked_mut(i) =
                    *a_slice.get_unchecked(i) / *b_slice.get_unchecked(i);
            }
        }
        return TensorView {
            data: Cow::Borrowed(out),
            shape: std::borrow::Cow::Owned(a.shape.to_vec()),
        };
    }
    let _r = broadcast_binary_op(a, b, out, |x, y| x / y);
    _r
}

/// `a / b` rounded toward zero: ONNX integer division carried out on
/// integer-valued f32 tensors.
pub fn div_trunc<'b, 'a>(
    a: &TensorView<'b>,
    b: &TensorView<'b>,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    broadcast_binary_op(a, b, out, |x, y| (x / y).trunc())
}

/// Modulo operation: a % b (floating point)
pub fn mod_f32<'b, 'a, T: ElementOps>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b>,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    let len = a.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, len) };
    let b_scalar = b.data.len() == 1;
    let o_slice = out.as_mut_slice();
    let b_slice = &b.data;
    for i in 0..len {
        let ai = a.data[i].as_f32();
        let bi = if b_scalar { b_slice[0] } else { b_slice[i] };
        if bi == 0.0 {
            o_slice[i] = 0.0;
        } else {
            o_slice[i] = ai - bi * (ai / bi).floor();
        }
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: std::borrow::Cow::Owned(a.shape.to_vec()),
    }
}
/// Mod of integers, which takes the sign of the divisor (the result of `fmod = 0`);
/// a zero divisor gives 0.
pub fn mod_i64<'b, 'a>(
    a: &TensorView<'b, i64>,
    b: &TensorView<'b, i64>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    broadcast_binary_op_to(a, b, out, |x, y| {
        if y == 0 {
            return 0;
        }
        let r = x.wrapping_rem(y);
        if r != 0 && (r < 0) != (y < 0) {
            r + y
        } else {
            r
        }
    })
}
pub fn equal<'b, 'a>(
    a: &TensorView<'b>,
    b: &TensorView<'b>,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    broadcast_binary_op(a, b, out, |x, y| if x == y { 1.0 } else { 0.0 })
}

pub fn equal_i64<'b, 'a, T: ElementOps>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    equal_i64_impl(&a.data, &a.shape, &b.data, &b.shape, out)
}

pub fn equal_i64_f32_r<'a, 'b>(
    a: &TensorView<'b, f32>,
    b: &TensorView<'b, f32>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    let a_as_i64: Vec<i64> = a.data.iter().map(|&v| v as i64).collect();
    let b_as_i64: Vec<i64> = b.data.iter().map(|&v| v as i64).collect();
    equal_i64_impl(&a_as_i64, &a.shape, &b_as_i64, &b.shape, out)
}

pub fn equal_i64_f32_r_i64<'a, 'b>(
    a: &TensorView<'b, i64>,
    b: &TensorView<'b, f32>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    let b_as_i64: Vec<i64> = b.data.iter().map(|&v| v as i64).collect();
    equal_i64_impl(&a.data, &a.shape, &b_as_i64, &b.shape, out)
}

pub fn equal_i64_f32_lhs<'a, 'b>(
    a: &TensorView<'b, f32>,
    b: &TensorView<'b, i64>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    let a_as_i64: Vec<i64> = a.data.iter().map(|&v| v as i64).collect();
    equal_i64_impl(&a_as_i64, &a.shape, &b.data, &b.shape, out)
}

fn equal_i64_impl<'a, T: PartialEq + Copy + std::fmt::Debug>(
    a_data: &[T],
    a_shape: &[usize],
    b_data: &[T],
    b_shape: &[usize],
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    let out_shape = utils::broadcast_shapes(a_shape, b_shape)
        .unwrap_or_else(|| panic!("Shapes not broadcastable: a={:?} b={:?}", a_shape, b_shape));
    let numel = out_shape.iter().product::<usize>();
    let eq = |x: T, y: T| (x == y) as i64;
    // Each fast path reads operands that hold one value or the whole output.
    let (a_len, b_len) = (a_data.len(), b_data.len());
    if !(a_len == numel || a_len == 1) || !(b_len == numel || b_len == 1) {
        let a = TensorView::from_slice(a_data, a_shape.to_vec());
        let b = TensorView::from_slice(b_data, b_shape.to_vec());
        return broadcast_binary_op_to(&a, &b, out, eq);
    }
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    for (i, o) in out.iter_mut().enumerate() {
        *o = eq(a_data[if a_len == 1 { 0 } else { i }], b_data[if b_len == 1 { 0 } else { i }]);
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: Cow::Owned(out_shape),
    }
}

pub fn sigmoid<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    let _t0 = if crate::kernels::timing::TIMING_ENABLED {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let _res = sigmoid_impl(input, out);
    if crate::kernels::timing::TIMING_ENABLED {
        crate::kernels::timing::SIGMOID_NS.fetch_add(
            _t0.unwrap().elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    _res
}
fn sigmoid_impl<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, sigmoid_into)
}

/// Swish with a folded shift: `x * sigmoid(x - shift)`, zipformer's
/// activation, in a single pass.
pub fn swish_shift<'b, 'a>(
    input: &TensorView<'b>,
    shift: f32,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    unary(input, out, |level, src, out| swish_shift_into(level, src, shift, out))
}

/// SiLU activation: x * sigmoid(x), combined in a single pass
pub fn silu<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    let _t0 = if crate::kernels::timing::TIMING_ENABLED {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let r = silu_inner(input, out);
    if crate::kernels::timing::TIMING_ENABLED {
        crate::kernels::timing::SILU_NS.fetch_add(
            _t0.unwrap().elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    r
}
/// SiLU activation: x * sigmoid(x), combined in a single pass
fn silu_inner<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, silu_into)
}

/// [`silu`] of `src` into `out`, of the same length, element for element as
/// `silu` computes it.
pub(crate) fn silu_slice(src: &[f32], out: &mut [f32]) {
    const LANES: usize = 16;
    if src.len() >= LANES {
        silu_into(Level::new(), src, out);
    } else {
        let (mut padded, mut padded_out) = ([0.0f32; LANES], [0.0f32; LANES]);
        padded[..src.len()].copy_from_slice(src);
        silu_into(Level::new(), &padded, &mut padded_out);
        out.copy_from_slice(&padded_out[..src.len()]);
    }
}

pub fn relu<'a, 'b>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, relu_into)
}

pub fn leaky_relu<'a, 'b>(
    input: &TensorView<'b>,
    alpha: f32,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    unary(input, out, |level, src, out| {
        leaky_relu_into(level, src, out, alpha)
    })
}

pub fn elu<'a, 'b>(input: &TensorView<'b>, alpha: f32, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, |level, src, out| {
        elu_into(level, src, out, alpha)
    })
}

/// IsNaN: 1 where the element is NaN, else 0.
pub fn is_nan<'a>(input: &TensorView<'_>, out: &'a mut Vec<i64>) -> TensorView<'a, i64> {
    let len = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, len) };
    for (o, x) in out.iter_mut().zip(input.data.iter()) {
        *o = x.is_nan() as i64;
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: Cow::Owned(input.shape.to_vec()),
    }
}

pub fn sqrt<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, sqrt_into)
}

pub fn round<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    let len = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, len) };
    let in_slice = &input.data;
    let out_slice = out.as_mut_slice();
    for i in 0..len {
        unsafe {
            *out_slice.get_unchecked_mut(i) = in_slice.get_unchecked(i).round();
        }
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: std::borrow::Cow::Owned(input.shape.to_vec()),
    }
}

pub fn floor<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    let len = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, len) };
    let in_slice = &input.data;
    let out_slice = out.as_mut_slice();
    for i in 0..len {
        unsafe {
            *out_slice.get_unchecked_mut(i) = in_slice.get_unchecked(i).floor();
        }
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: std::borrow::Cow::Owned(input.shape.to_vec()),
    }
}


/// Element-wise absolute value.
pub fn abs<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    let len = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, len) };
    let in_slice = &input.data;
    let out_slice = out.as_mut_slice();
    for i in 0..len {
        unsafe {
            *out_slice.get_unchecked_mut(i) = in_slice.get_unchecked(i).abs();
        }
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: std::borrow::Cow::Owned(input.shape.to_vec()),
    }
}

pub fn ceil<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    let len = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, len) };
    let in_slice = &input.data;
    let out_slice = out.as_mut_slice();
    for i in 0..len {
        unsafe {
            *out_slice.get_unchecked_mut(i) = in_slice.get_unchecked(i).ceil();
        }
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: std::borrow::Cow::Owned(input.shape.to_vec()),
    }
}

pub fn pow<'b, 'a, T: ElementOps>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    if b.data.len() == 1 {
        let exp_val = b.data.first().unwrap().as_f32();
        let len = a.data.len();
        // SAFETY: every element is written below before any is read.
        unsafe { utils::ensure_capacity(out, len) };
        let a_slice = &a.data;
        let o_slice = out.as_mut_slice();
        if exp_val == 3.0 {
            for i in 0..len {
                unsafe {
                    let x = a_slice.get_unchecked(i).as_f32();
                    *o_slice.get_unchecked_mut(i) = T::from_f32(x * x * x);
                }
            }
        } else if exp_val == 2.0 {
            for i in 0..len {
                unsafe {
                    let x = a_slice.get_unchecked(i).as_f32();
                    *o_slice.get_unchecked_mut(i) = T::from_f32(x * x);
                }
            }
        } else {
            let exp_t = *b.data.first().unwrap();
            for i in 0..len {
                unsafe {
                    *o_slice.get_unchecked_mut(i) = a_slice.get_unchecked(i).pow(exp_t);
                }
            }
        }
        return TensorView {
            data: Cow::Borrowed(out),
            shape: std::borrow::Cow::Owned(a.shape.to_vec()),
        };
    }
    if a.data.len() == b.data.len() && a.shape == b.shape {
        let len = a.data.len();
        // SAFETY: every element is written below before any is read.
        unsafe { utils::ensure_capacity(out, len) };
        let a_slice = &a.data;
        let b_slice = &b.data;
        let o_slice = out.as_mut_slice();
        for i in 0..len {
            unsafe {
                *o_slice.get_unchecked_mut(i) =
                    a_slice.get_unchecked(i).pow(*b_slice.get_unchecked(i));
            }
        }
        return TensorView {
            data: Cow::Borrowed(out),
            shape: std::borrow::Cow::Owned(a.shape.to_vec()),
        };
    }
    broadcast_binary_op(a, b, out, |x, y| x.pow(y))
}
pub fn not<'b, 'a, T: ElementOps>(
    input: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let len = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, len) };
    let i_slice = &input.data;
    let o_slice = out.as_mut_slice();
    let zero = T::from_f32(0.0);
    let one = T::from_f32(1.0);
    for i in 0..len {
        let x = unsafe { *i_slice.get_unchecked(i) };
        unsafe { *o_slice.get_unchecked_mut(i) = if x == zero { one } else { zero } };
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: std::borrow::Cow::Owned(input.shape.to_vec()),
    }
}
/// The [outer, reduced, inner] sizes of `shape` with `axes` (sorted, without
/// duplicates) reduced, if the axes are adjacent and none is empty. Then each
/// output sums `reduced` elements `inner` apart, which the reductions add up
/// without computing a multi-dimensional index per element.
fn adjacent_axes(shape: &[usize], axes: &[usize]) -> Option<(usize, usize, usize)> {
    let (&first, &last) = (axes.first()?, axes.last()?);
    let reduced: usize = shape[first..=last].iter().product();
    (last - first + 1 == axes.len() && reduced > 0).then(|| {
        let outer = shape[..first].iter().product();
        (outer, reduced, shape[last + 1..].iter().product())
    })
}

/// `shape` with `axes` removed, or set to 1 with `keepdims`.
fn reduced_shape(shape: &[usize], axes: &[usize], keepdims: bool) -> Vec<usize> {
    let mut out = Vec::with_capacity(shape.len());
    for (d, &n) in shape.iter().enumerate() {
        if !axes.contains(&d) {
            out.push(n);
        } else if keepdims {
            out.push(1);
        }
    }
    out
}

/// The sum of `run`, in the order the reductions add a contiguous run.
fn sum_run<T: Copy + std::ops::AddAssign>(run: &[T], zero: T) -> T {
    // Eight independent accumulators: f32 addition is not associative, so a
    // single one would keep the loop serial on the add latency.
    let mut acc = [zero; 8];
    let (chunks, rest) = run.as_chunks::<8>();
    for c in chunks {
        for (a, &v) in acc.iter_mut().zip(c) {
            *a += v;
        }
    }
    let [mut s, mut s1, mut s2, mut s3, s4, s5, s6, s7] = acc;
    s += s4;
    s1 += s5;
    s2 += s6;
    s3 += s7;
    s += s1;
    s2 += s3;
    s += s2;
    for &v in rest {
        s += v;
    }
    s
}

/// SimAM attention over the planes of the last `axes` axes of `input`:
/// `x * sigmoid(d / ((Σd / n + lambda) * scale) + shift)` with `d = (x - mean)²`
/// and `n` a scalar (models pass the plane size less one). Each step rounds as
/// the `ReduceMean`, `Sub`, `Pow`, `ReduceSum`, `Div`, `Add`, `Mul`, `Div`,
/// `Add`, `Sigmoid` and `Mul` it replaces do, so the result is theirs bit for
/// bit, in one pass over each plane where they take eleven over the tensor.
pub fn simam<'a>(
    input: &TensorView<'_>,
    n: &TensorView<'_>,
    axes: usize,
    lambda: f32,
    scale: f32,
    shift: f32,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    let rank = input.shape.len();
    assert!((1..=rank).contains(&axes), "simam: {axes} axes of a rank-{rank} input");
    let [n] = n.data[..] else {
        panic!("simam: n of {} elements", n.data.len())
    };
    let plane: usize = input.shape[rank - axes..].iter().product();
    let len = input.data.len();
    // SAFETY: every plane is written below before any is read.
    unsafe { utils::ensure_capacity(out, len) };
    if plane > 0 {
        let inv_plane = 1.0f32 / plane as f32;
        let level = Level::new();
        for (x, o) in input.data.chunks_exact(plane).zip(out.chunks_exact_mut(plane)) {
            let mean = sum_run(x, 0.0) * inv_plane;
            for (o, &x) in o.iter_mut().zip(x) {
                let d = x - mean;
                *o = d * d;
            }
            let denom = (sum_run(o, 0.0) / n + lambda) * scale;
            simd_call!(level, max = Avx2, simam_plane_simd(x, o, denom, shift));
        }
    }
    TensorView {
        data: Cow::Borrowed(&out[..len]),
        shape: Cow::Owned(input.shape.to_vec()),
    }
}

/// `d = x * sigmoid(d / denom + shift)` over a plane.
#[simd]
fn simam_plane_simd<S: Simd>(simd: S, x: &[f32], d: &mut [f32], denom: f32, shift: f32) {
    use fearless_simd::{f32x16, prelude::*};
    let (denom, shift) = (f32x16::splat(simd, denom), f32x16::splat(simd, shift));
    // (A macro, not a closure: a closure would not get the target features.)
    macro_rules! gate {
        ($x:expr, $d:expr) => {{
            let e = f32x16::load_array_ref(simd, $d) / denom + shift;
            (f32x16::load_array_ref(simd, $x) * vm::sigmoid(e)).store_array($d);
        }};
    }
    let (xs, x_tail) = x.as_chunks::<16>();
    let (ds, d_tail) = d.as_chunks_mut::<16>();
    for (x, d) in xs.iter().zip(ds) {
        gate!(x, d);
    }
    if !x_tail.is_empty() {
        let (mut x, mut d) = ([0.0; 16], [0.0; 16]);
        x[..x_tail.len()].copy_from_slice(x_tail);
        d[..x_tail.len()].copy_from_slice(d_tail);
        gate!(&x, &mut d);
        d_tail.copy_from_slice(&d[..x_tail.len()]);
    }
}

/// Snake activation, `x + beta * sin(alpha * x)^2`, with `alpha` and `beta` of
/// one element per channel (the second to last axis of `input`) or a single
/// one. Each step rounds as the `Mul`, `Sin`, `Pow`, `Mul` and `Add` it
/// replaces do, so the result is theirs bit for bit, in one pass where they
/// take five.
pub fn snake<'a>(
    input: &TensorView<'_>,
    alpha: &TensorView<'_>,
    beta: &TensorView<'_>,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    let rank = input.shape.len();
    let width = input.shape.last().copied().unwrap_or(1);
    let channels = if rank >= 2 { input.shape[rank - 2] } else { 1 };
    for (name, p) in [("alpha", alpha), ("beta", beta)] {
        assert!(
            p.data.len() == 1 || p.data.len() == channels,
            "snake: {} {name} for {channels} channels",
            p.data.len()
        );
    }
    let len = input.data.len();
    // SAFETY: every row is written below before any is read.
    unsafe { utils::ensure_capacity(out, len) };
    if width > 0 {
        let level = Level::new();
        let rows = input.data.chunks_exact(width).zip(out.chunks_exact_mut(width));
        for (r, (x, o)) in rows.enumerate() {
            let at = |p: &TensorView<'_>| p.data[if p.data.len() == 1 { 0 } else { r % channels }];
            simd_call!(level, max = Avx2, snake_row_simd(x, o, at(alpha), at(beta)));
        }
    }
    TensorView {
        data: Cow::Borrowed(&out[..len]),
        shape: Cow::Owned(input.shape.to_vec()),
    }
}

/// `out = x + beta * sin(alpha * x)^2` over a row.
#[simd]
fn snake_row_simd<S: Simd>(simd: S, x: &[f32], out: &mut [f32], alpha: f32, beta: f32) {
    use fearless_simd::{f32x16, prelude::*};
    let (a, b) = (f32x16::splat(simd, alpha), f32x16::splat(simd, beta));
    // (A macro, not a closure: a closure would not get the target features.)
    macro_rules! snake {
        ($x:expr, $o:expr) => {{
            let x = f32x16::load_array_ref(simd, $x);
            let s = vm::sin(x * a);
            (x + b * (s * s)).store_array($o);
        }};
    }
    let (xs, x_tail) = x.as_chunks::<16>();
    let (os, o_tail) = out.as_chunks_mut::<16>();
    for (x, o) in xs.iter().zip(os) {
        snake!(x, o);
    }
    if !x_tail.is_empty() {
        let (mut x, mut o) = ([0.0; 16], [0.0; 16]);
        x[..x_tail.len()].copy_from_slice(x_tail);
        snake!(&x, &mut o);
        o_tail.copy_from_slice(&o[..x_tail.len()]);
    }
}

/// Writes the sums of `data` (as [outer, reduced, inner]) over its middle axis
/// to `out` (as [outer, inner]).
fn sum_adjacent<T: Copy + std::ops::AddAssign>(
    data: &[T],
    (outer, reduced, inner): (usize, usize, usize),
    zero: T,
    out: &mut [T],
) {
    let out = &mut out[..outer * inner];
    if inner == 1 {
        for (dst, run) in out.iter_mut().zip(data.chunks_exact(reduced)) {
            *dst = sum_run(run, zero);
        }
    } else {
        for (dst, block) in out.chunks_exact_mut(inner).zip(data.chunks_exact(reduced * inner)) {
            dst.fill(zero);
            for row in block.chunks_exact(inner) {
                for (d, &v) in dst.iter_mut().zip(row) {
                    *d += v;
                }
            }
        }
    }
}

pub fn reduce_mean<'b, 'a>(
    input: &TensorView<'b>,
    axes: &[i64],
    keepdims: bool,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    let dims = input.dim();

    let mut resolved_axes: Vec<usize> = axes
        .iter()
        .map(|&x| {
            if x < 0 {
                (dims as i64 + x) as usize
            } else {
                x as usize
            }
        })
        .collect();
    resolved_axes.sort();
    resolved_axes.dedup();

    if let Some(sizes) = adjacent_axes(&input.shape, &resolved_axes) {
        let scale = 1.0f32 / sizes.1 as f32;
        let out_shape = reduced_shape(&input.shape, &resolved_axes, keepdims);
        // SAFETY: `sum_adjacent` writes every element before any is read.
        unsafe { utils::ensure_capacity(out, sizes.0 * sizes.2) };
        sum_adjacent(&input.data, sizes, 0.0, out);
        for x in out.iter_mut() {
            *x *= scale;
        }
        return TensorView {
            data: Cow::Borrowed(out),
            shape: Cow::Owned(out_shape),
        };
    }

    let mut out_shape = Vec::new();
    let mut reduce_mask = vec![false; dims];
    for &ax in &resolved_axes {
        reduce_mask[ax] = true;
    }
    for i in 0..dims {
        if !reduce_mask[i] {
            out_shape.push(input.shape[i]);
        } else if keepdims {
            out_shape.push(1);
        }
    }
    let out_numel = out_shape.iter().product::<usize>();
    if out.len() != out_numel {
        out.resize(out_numel, 0.0);
    }
    out.fill(0.0);
    let real_out_strides = utils::compute_strides(&out_shape);
    let mut input_to_out_strides = vec![0; dims];
    let mut out_dim_idx = 0;
    for i in 0..dims {
        if reduce_mask[i] {
            input_to_out_strides[i] = 0;
            if keepdims {
                out_dim_idx += 1;
            }
        } else {
            input_to_out_strides[i] = real_out_strides[out_dim_idx];
            out_dim_idx += 1;
        }
    }
    let mut coords = vec![0; dims];
    let total_elems = input.data.len();
    let i_slice = &input.data;
    let o_slice = out.as_mut_slice();
    for i in 0..total_elems {
        let val = unsafe { *i_slice.get_unchecked(i) };
        let mut out_off = 0;
        for d in 0..dims {
            out_off += coords[d] * input_to_out_strides[d];
        }
        unsafe {
            *o_slice.get_unchecked_mut(out_off) += val;
        }
        for d in (0..dims).rev() {
            coords[d] += 1;
            if coords[d] < input.shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    let mut count = 1;
    for &ax in &resolved_axes {
        count *= input.shape[ax];
    }
    let scale = 1.0 / count as f32;
    for x in out.iter_mut() {
        *x *= scale;
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: Cow::Owned(out_shape),
    }
}
pub fn reduce_sum<'b, 'a, T: ElementOps + std::ops::AddAssign>(
    input: &TensorView<'b, T>,
    axes: &[i64],
    keepdims: bool,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let dims = input.dim();
    let mut resolved_axes: Vec<usize> = axes
        .iter()
        .map(|&x| {
            if x < 0 {
                (dims as i64 + x) as usize
            } else {
                x as usize
            }
        })
        .collect();
    resolved_axes.sort();
    resolved_axes.dedup();
    let zero = T::from_f32(0.0);
    if let Some(sizes) = adjacent_axes(&input.shape, &resolved_axes) {
        let out_shape = reduced_shape(&input.shape, &resolved_axes, keepdims);
        // SAFETY: `sum_adjacent` writes every element before any is read.
        unsafe { utils::ensure_capacity(out, sizes.0 * sizes.2) };
        sum_adjacent(&input.data, sizes, zero, out);
        return TensorView {
            data: Cow::Borrowed(out),
            shape: Cow::Owned(out_shape),
        };
    }
    let mut out_shape = Vec::new();
    let mut reduce_mask = vec![false; dims];
    for &ax in &resolved_axes {
        reduce_mask[ax] = true;
    }
    for i in 0..dims {
        if !reduce_mask[i] {
            out_shape.push(input.shape[i]);
        } else if keepdims {
            out_shape.push(1);
        }
    }
    let out_numel = out_shape.iter().product::<usize>();
    if out.len() != out_numel {
        out.resize(out_numel, T::from_f32(0.0));
    }
    for v in out.iter_mut() {
        *v = zero;
    }
    let real_out_strides = utils::compute_strides(&out_shape);
    let mut input_to_out_strides = vec![0; dims];
    let mut out_dim_idx = 0;
    for i in 0..dims {
        if reduce_mask[i] {
            input_to_out_strides[i] = 0;
            if keepdims {
                out_dim_idx += 1;
            }
        } else {
            input_to_out_strides[i] = real_out_strides[out_dim_idx];
            out_dim_idx += 1;
        }
    }
    let mut coords = vec![0; dims];
    let total_elems = input.data.len();
    let i_slice = &input.data;
    let o_slice = out.as_mut_slice();
    for i in 0..total_elems {
        let val = unsafe { *i_slice.get_unchecked(i) };
        let mut out_off = 0;
        for d in 0..dims {
            out_off += coords[d] * input_to_out_strides[d];
        }
        unsafe {
            *o_slice.get_unchecked_mut(out_off) += val;
        }
        for d in (0..dims).rev() {
            coords[d] += 1;
            if coords[d] < input.shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: Cow::Owned(out_shape),
    }
}

pub fn reduce_prod<'b, 'a, T: ElementOps + std::ops::MulAssign>(
    input: &TensorView<'b, T>,
    axes: &[i64],
    keepdims: bool,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let dims = input.dim();
    let mut resolved_axes: Vec<usize> = axes
        .iter()
        .map(|&x| {
            if x < 0 {
                (dims as i64 + x) as usize
            } else {
                x as usize
            }
        })
        .collect();
    resolved_axes.sort();
    resolved_axes.dedup();
    // No axes means reduce everything, per the ONNX default.
    if resolved_axes.is_empty() {
        resolved_axes = (0..dims).collect();
    }
    let mut out_shape = Vec::new();
    let mut reduce_mask = vec![false; dims];
    for &ax in &resolved_axes {
        if ax >= dims {
            panic!(
                "ReduceProd: axis {} out of range for a rank-{} input",
                ax, dims
            );
        }
        reduce_mask[ax] = true;
    }
    for i in 0..dims {
        if !reduce_mask[i] {
            out_shape.push(input.shape[i]);
        } else if keepdims {
            out_shape.push(1);
        }
    }
    let out_numel = out_shape.iter().product::<usize>();
    let one = T::from_f32(1.0);
    out.clear();
    out.resize(out_numel, one);

    let real_out_strides = utils::compute_strides(&out_shape);
    let mut input_to_out_strides = vec![0; dims];
    let mut out_dim_idx = 0;
    for i in 0..dims {
        if reduce_mask[i] {
            input_to_out_strides[i] = 0;
            if keepdims {
                out_dim_idx += 1;
            }
        } else {
            input_to_out_strides[i] = real_out_strides[out_dim_idx];
            out_dim_idx += 1;
        }
    }
    let mut coords = vec![0; dims];
    for i in 0..input.data.len() {
        let val = unsafe { *input.data.get_unchecked(i) };
        let mut out_off = 0;
        for d in 0..dims {
            out_off += coords[d] * input_to_out_strides[d];
        }
        unsafe {
            *out.get_unchecked_mut(out_off) *= val;
        }
        for d in (0..dims).rev() {
            coords[d] += 1;
            if coords[d] < input.shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: Cow::Owned(out_shape),
    }
}

pub fn reduce_max<'b, 'a, T>(
    input: &TensorView<'b, T>,
    axes: &[i64],
    keepdims: bool,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T>
where
    T: ElementOps,
{
    let dims = input.dim();
    let mut resolved_axes: Vec<usize> = axes
        .iter()
        .map(|&x| {
            if x < 0 {
                (dims as i64 + x) as usize
            } else {
                x as usize
            }
        })
        .collect();
    resolved_axes.sort();
    resolved_axes.dedup();
    let mut out_shape = Vec::new();
    let mut reduce_mask = vec![false; dims];
    for &ax in &resolved_axes {
        reduce_mask[ax] = true;
    }
    for i in 0..dims {
        if !reduce_mask[i] {
            out_shape.push(input.shape[i]);
        } else if keepdims {
            out_shape.push(1);
        }
    }
    let out_numel = out_shape.iter().product::<usize>();
    if out.len() != out_numel {
        out.resize(out_numel, T::constant_min());
    }
    out.fill(T::constant_min());
    // Fast path: the reduced axes are consecutive, so the input is `[outer, reduced,
    // inner]` and each output the maximum of `reduced` elements `inner` apart; taken
    // row by row of `inner` elements, or along a run when `inner` is 1.
    if let (Some(&first), Some(&last)) = (resolved_axes.first(), resolved_axes.last())
        && last - first + 1 == resolved_axes.len()
    {
        let reduced: usize = input.shape[first..=last].iter().product();
        let inner: usize = input.shape[last + 1..].iter().product();
        let data = &input.data[..];
        for (o, out_block) in out[..out_numel].chunks_mut(inner.max(1)).enumerate() {
            let block = &data[o * reduced * inner..][..reduced * inner];
            if inner == 1 {
                let m = &mut out_block[0];
                for &v in block {
                    if v > *m {
                        *m = v;
                    }
                }
            } else {
                for row in block.chunks_exact(inner) {
                    for (m, &v) in out_block.iter_mut().zip(row) {
                        if v > *m {
                            *m = v;
                        }
                    }
                }
            }
        }
        return TensorView {
            data: Cow::Borrowed(out),
            shape: Cow::Owned(out_shape),
        };
    }
    let real_out_strides = utils::compute_strides(&out_shape);
    let mut input_to_out_strides = vec![0; dims];
    let mut out_dim_idx = 0;
    for i in 0..dims {
        if reduce_mask[i] {
            input_to_out_strides[i] = 0;
            if keepdims {
                out_dim_idx += 1;
            }
        } else {
            input_to_out_strides[i] = real_out_strides[out_dim_idx];
            out_dim_idx += 1;
        }
    }
    let mut coords = vec![0; dims];
    let total_elems = input.data.len();
    let i_slice = &input.data;
    let o_slice = out.as_mut_slice();
    for i in 0..total_elems {
        let val = unsafe { *i_slice.get_unchecked(i) };
        let mut out_off = 0;
        for d in 0..dims {
            out_off += coords[d] * input_to_out_strides[d];
        }
        unsafe {
            let p = o_slice.get_unchecked_mut(out_off);
            if val > *p {
                *p = val;
            }
        }
        for d in (0..dims).rev() {
            coords[d] += 1;
            if coords[d] < input.shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: Cow::Owned(out_shape),
    }
}

pub fn reduce_l2<'b, 'a>(
    input: &TensorView<'b>,
    axes: &[i64],
    keepdims: bool,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    let dims = input.dim();
    let mut resolved_axes: Vec<usize> = axes
        .iter()
        .map(|&x| {
            if x < 0 {
                (dims as i64 + x) as usize
            } else {
                x as usize
            }
        })
        .collect();
    resolved_axes.sort();
    resolved_axes.dedup();

    if resolved_axes.len() == 1 && resolved_axes[0] == dims - 1 && input.shape[dims - 1] == 2 {
        let n = input.data.len() / 2;
        // SAFETY: every element is written below before any is read.
        unsafe { utils::ensure_capacity(out, n) };
        let mut out_shape = Vec::new();
        for i in 0..dims {
            if i != dims - 1 {
                out_shape.push(input.shape[i]);
            } else if keepdims {
                out_shape.push(1);
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && n >= 8 {
                unsafe {
                    use std::arch::x86_64::*;
                    let src = input.data.as_ptr();
                    let dst = out.as_mut_ptr();
                    let mut i: usize = 0;
                    while i + 8 <= n {
                        let base = i * 2;
                        // Process 4+4 complex pairs using 128-bit ops to avoid 256-bit lane issues
                        let v0 = _mm_loadu_ps(src.add(base));
                        let v1 = _mm_loadu_ps(src.add(base + 4));
                        let re0 = _mm_shuffle_ps(v0, v1, 0x88);
                        let im0 = _mm_shuffle_ps(v0, v1, 0xDD);
                        let res0 =
                            _mm_sqrt_ps(_mm_add_ps(_mm_mul_ps(re0, re0), _mm_mul_ps(im0, im0)));

                        let v2 = _mm_loadu_ps(src.add(base + 8));
                        let v3 = _mm_loadu_ps(src.add(base + 12));
                        let re1 = _mm_shuffle_ps(v2, v3, 0x88);
                        let im1 = _mm_shuffle_ps(v2, v3, 0xDD);
                        let res1 =
                            _mm_sqrt_ps(_mm_add_ps(_mm_mul_ps(re1, re1), _mm_mul_ps(im1, im1)));

                        _mm_storeu_ps(dst.add(i), res0);
                        _mm_storeu_ps(dst.add(i + 4), res1);
                        i += 8;
                    }
                    while i < n {
                        let base = i * 2;
                        let re = *src.add(base);
                        let im = *src.add(base + 1);
                        *dst.add(i) = re.hypot(im);
                        i += 1;
                    }
                }
                return TensorView {
                    data: Cow::Borrowed(out),
                    shape: Cow::Owned(out_shape),
                };
            }
        }
        let src = &input.data;
        for i in 0..n {
            let re = src[i * 2];
            let im = src[i * 2 + 1];
            out[i] = re.hypot(im);
        }
        return TensorView {
            data: Cow::Borrowed(out),
            shape: Cow::Owned(out_shape),
        };
    }

    let mut out_shape = Vec::new();
    let mut reduce_mask = vec![false; dims];
    for &ax in &resolved_axes {
        reduce_mask[ax] = true;
    }
    for i in 0..dims {
        if !reduce_mask[i] {
            out_shape.push(input.shape[i]);
        } else if keepdims {
            out_shape.push(1);
        }
    }
    let out_numel = out_shape.iter().product::<usize>();
    if out.len() != out_numel {
        out.resize(out_numel, 0.0);
    }
    out.fill(0.0);
    // Fast path: the reduced axes are consecutive, so the input is `[outer, reduced,
    // inner]` and each output the norm of `reduced` elements `inner` apart; squares
    // summed row by row of `inner` elements, or along a run when `inner` is 1.
    if let (Some(&first), Some(&last)) = (resolved_axes.first(), resolved_axes.last())
        && last - first + 1 == resolved_axes.len()
    {
        let reduced: usize = input.shape[first..=last].iter().product();
        let inner: usize = input.shape[last + 1..].iter().product();
        let data = &input.data[..];
        for (o, out_block) in out[..out_numel].chunks_mut(inner.max(1)).enumerate() {
            let block = &data[o * reduced * inner..][..reduced * inner];
            if inner == 1 {
                out_block[0] = sum_squares(block).sqrt();
            } else {
                for row in block.chunks_exact(inner) {
                    for (s, &v) in out_block.iter_mut().zip(row) {
                        *s += v * v;
                    }
                }
                for s in out_block.iter_mut() {
                    *s = s.sqrt();
                }
            }
        }
        return TensorView {
            data: Cow::Borrowed(out),
            shape: Cow::Owned(out_shape),
        };
    }
    let real_out_strides = utils::compute_strides(&out_shape);
    let mut input_to_out_strides = vec![0; dims];
    let mut out_dim_idx = 0;
    for i in 0..dims {
        if reduce_mask[i] {
            input_to_out_strides[i] = 0;
            if keepdims {
                out_dim_idx += 1;
            }
        } else {
            input_to_out_strides[i] = real_out_strides[out_dim_idx];
            out_dim_idx += 1;
        }
    }
    let mut coords = vec![0; dims];
    let total_elems = input.data.len();
    let i_slice = &input.data;
    let o_slice = out.as_mut_slice();
    for i in 0..total_elems {
        let val = unsafe { *i_slice.get_unchecked(i) };
        let mut out_off = 0;
        for d in 0..dims {
            out_off += coords[d] * input_to_out_strides[d];
        }
        unsafe {
            *o_slice.get_unchecked_mut(out_off) += val * val;
        }
        for d in (0..dims).rev() {
            coords[d] += 1;
            if coords[d] < input.shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    for v in o_slice.iter_mut() {
        *v = v.sqrt();
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: Cow::Owned(out_shape),
    }
}

/// The sum of the squares of `run`, in eight independent accumulators (f32 addition is
/// not associative, so a single one would keep the loop serial on the add latency).
pub(crate) fn sum_squares(run: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (chunks, rest) = run.as_chunks::<8>();
    for c in chunks {
        for (a, &v) in acc.iter_mut().zip(c) {
            *a += v * v;
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for &v in rest {
        s += v * v;
    }
    s
}

pub fn max<'b, 'a>(
    a: &TensorView<'b>,
    b: &TensorView<'b>,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    if a.shape == b.shape {
        let len = a.data.len();
        // SAFETY: every element is written below before any is read.
        unsafe { utils::ensure_capacity(out, len) };
        let out_slice = out.as_mut_slice();
        for i in 0..len {
            out_slice[i] = a.data[i].max(b.data[i]);
        }
        TensorView::from_slice(out, a.shape.to_vec())
    } else {
        // Broadcast
        let a_strides = utils::compute_strides(&a.shape);
        let b_strides = utils::compute_strides(&b.shape);
        let out_shape = utils::broadcast_shapes(&a.shape, &b.shape).unwrap_or_else(|| {
            panic!(
                "max: cannot broadcast shapes {:?} and {:?}",
                a.shape, b.shape
            )
        });
        // Both inputs can be broadcast, so the output can be larger than either.
        let len = out_shape.iter().product();
        // SAFETY: every element is written below before any is read.
        unsafe { utils::ensure_capacity(out, len) };
        let out_slice = out.as_mut_slice();
        let ndim = out_shape.len();
        let mut coords = vec![0usize; ndim];
        for o in &mut out_slice[..len] {
            let mut a_idx = 0;
            let mut b_idx = 0;
            for (d, &coord) in coords.iter().enumerate() {
                let a_dim = if d + a.shape.len() >= ndim {
                    d + a.shape.len() - ndim
                } else {
                    usize::MAX
                };
                let b_dim = if d + b.shape.len() >= ndim {
                    d + b.shape.len() - ndim
                } else {
                    usize::MAX
                };
                if a_dim != usize::MAX && a.shape[a_dim] > 1 {
                    a_idx += coord * a_strides[a_dim];
                }
                if b_dim != usize::MAX && b.shape[b_dim] > 1 {
                    b_idx += coord * b_strides[b_dim];
                }
            }
            let a_val = if a_idx < a.data.len() {
                a.data[a_idx]
            } else {
                f32::NEG_INFINITY
            };
            let b_val = if b_idx < b.data.len() {
                b.data[b_idx]
            } else {
                f32::NEG_INFINITY
            };
            *o = a_val.max(b_val);
            for d in (0..ndim).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        TensorView::from_slice(out, out_shape)
    }
}

/// Element-wise minimum of two tensors, broadcast like `max`.
pub fn min<'b, 'a>(
    a: &TensorView<'b>,
    b: &TensorView<'b>,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    let len = a.data.len().max(b.data.len());
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, len) };
    unsafe {
        out.set_len(len);
    }
    let out_slice = out.as_mut_slice();
    if a.shape == b.shape {
        for i in 0..len {
            out_slice[i] = a.data[i].min(b.data[i]);
        }
        TensorView::from_slice(out, a.shape.to_vec())
    } else {
        // Broadcast
        let a_strides = utils::compute_strides(&a.shape);
        let b_strides = utils::compute_strides(&b.shape);
        let out_shape = utils::broadcast_shapes(&a.shape, &b.shape).unwrap_or_else(|| {
            panic!("min: cannot broadcast shapes {:?} and {:?}", a.shape, b.shape)
        });
        let _out_strides = utils::compute_strides(&out_shape);
        let ndim = out_shape.len();
        let mut coords = vec![0usize; ndim];
        for i in 0..len {
            let mut a_idx = 0;
            let mut b_idx = 0;
            for d in 0..ndim {
                let a_dim = if d + a.shape.len() >= ndim {
                    d + a.shape.len() - ndim
                } else {
                    usize::MAX
                };
                let b_dim = if d + b.shape.len() >= ndim {
                    d + b.shape.len() - ndim
                } else {
                    usize::MAX
                };
                if a_dim != usize::MAX && a.shape[a_dim] > 1 {
                    a_idx += coords[d] * a_strides[a_dim];
                }
                if b_dim != usize::MAX && b.shape[b_dim] > 1 {
                    b_idx += coords[d] * b_strides[b_dim];
                }
            }
            let a_val = if a_idx < a.data.len() { a.data[a_idx] } else { f32::NEG_INFINITY };
            let b_val = if b_idx < b.data.len() { b.data[b_idx] } else { f32::NEG_INFINITY };
            out_slice[i] = a_val.max(b_val);
            for d in (0..ndim).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        TensorView::from_slice(out, out_shape)
    }
}

pub fn clip<'b, 'a, T: ElementOps, U: ElementOps, V: ElementOps>(
    input: &TensorView<'b, T>,
    min: Option<&TensorView<U>>,
    max: Option<&TensorView<U>>,
    out: &'a mut Vec<V>,
) -> TensorView<'a, V> {
    let min_val = min
        .and_then(|t| t.data.first().cloned())
        .map(|v| T::from_f32(v.as_f32()))
        .unwrap_or(T::constant_min());
    let max_val = max
        .and_then(|t| t.data.first().cloned())
        .map(|v| T::from_f32(v.as_f32()))
        .unwrap_or(T::constant_max());
    let numel = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    for i in 0..numel {
        let val = input.data[i].clamp_val(min_val, max_val);
        out[i] = V::from_f32(val.as_f32());
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: Cow::Owned(input.shape.to_vec()),
    }
}
pub fn prelu<'b, 'a>(
    input: &TensorView<'b>,
    slope: &TensorView<'b>,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    if slope.data.len() == 1 {
        let s = slope.data[0];
        let numel = input.data.len();
        // SAFETY: every element is written below before any is read.
        unsafe { utils::ensure_capacity(out, numel) };
        for i in 0..numel {
            let x = input.data[i];
            out[i] = if x < 0.0 { x * s } else { x };
        }
        return TensorView {
            data: Cow::Borrowed(out),
            shape: Cow::Owned(input.shape.to_vec()),
        };
    }
    broadcast_binary_op(input, slope, out, |x, s| if x < 0.0 { x * s } else { x })
}

pub fn range<'a>(
    start: &TensorView,
    limit: &TensorView,
    delta: &TensorView,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    let start_val = start.data.first().copied().unwrap_or(0.0);
    let limit_val = limit.data.first().copied().unwrap_or(0.0);
    let delta_val = delta.data.first().copied().unwrap_or(1.0);
    let n = if delta_val != 0.0 {
        ((limit_val - start_val) / delta_val).ceil().max(0.0) as usize
    } else {
        0
    };
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, n) };
    let out_slice = out.as_mut_slice();
    for (i, o) in out_slice[..n].iter_mut().enumerate() {
        *o = start_val + (i as f32) * delta_val;
    }
    TensorView::from_slice(out, vec![n])
}
pub fn range_i64<'a>(
    start: &TensorView<'_, i64>,
    limit: &TensorView<'_, i64>,
    delta: &TensorView<'_, i64>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    let start_val = start.data.first().copied().unwrap_or(0);
    let limit_val = limit.data.first().copied().unwrap_or(0);
    let delta_val = delta.data.first().copied().unwrap_or(1);
    let n = if delta_val != 0 {
        let diff = (limit_val - start_val) as f64;
        let step = delta_val as f64;
        let n = (diff / step).ceil();
        if n > 0.0 { n as usize } else { 0 }
    } else {
        0
    };
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, n) };
    let out_slice = out.as_mut_slice();
    for (i, o) in out_slice[..n].iter_mut().enumerate() {
        *o = start_val + (i as i64) * delta_val;
    }
    TensorView::from_slice(out, vec![n])
}
pub fn sin<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, sin_into)
}
pub fn cos<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, cos_into)
}
pub fn exp<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    unary(input, out, exp_into)
}
pub fn log<'b, 'a>(input: &TensorView<'b>, out: &'a mut Vec<f32>) -> TensorView<'a> {
    let numel = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    let out_slice = out.as_mut_slice();
    for i in 0..numel {
        out_slice[i] = input.data[i].ln();
    }
    TensorView::from_slice(out, input.shape.to_vec())
}
pub fn neg<'b, 'a, T: ElementOps>(
    input: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let numel = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    let out_slice = out.as_mut_slice();
    for i in 0..numel {
        out_slice[i] = T::from_f32(-input.data[i].as_f32());
    }
    TensorView::from_slice(out, input.shape.to_vec())
}
pub fn less<'b, 'a, T: ElementOps>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    broadcast_binary_op_to(a, b, out, |x, y| if x < y { 1 } else { 0 })
}
pub fn less_i64<'b, 'a, T: ElementOps>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    broadcast_binary_op_to(a, b, out, |x, y| if x < y { 1 } else { 0 })
}
pub fn less_or_equal<'b, 'a, T: ElementOps>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    broadcast_binary_op_to(a, b, out, |x, y| if x <= y { 1 } else { 0 })
}
pub fn less_or_equal_i64<'b, 'a, T: ElementOps>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    broadcast_binary_op_to(a, b, out, |x, y| if x <= y { 1 } else { 0 })
}
pub fn greater_or_equal<'b, 'a, T: ElementOps>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    broadcast_binary_op_to(a, b, out, |x, y| if x >= y { 1 } else { 0 })
}
pub fn greater_or_equal_i64<'b, 'a, T: ElementOps>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    broadcast_binary_op_to(a, b, out, |x, y| if x >= y { 1 } else { 0 })
}
pub fn logical_and<'b, 'a, T: ElementOps>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let zero = T::from_f32(0.0);
    let one = T::from_f32(1.0);
    broadcast_binary_op(
        a,
        b,
        out,
        move |x, y| if x != zero && y != zero { one } else { zero },
    )
}
pub fn logical_or<'b, 'a, T: ElementOps>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let zero = T::from_f32(0.0);
    let one = T::from_f32(1.0);
    broadcast_binary_op(
        a,
        b,
        out,
        move |x, y| if x != zero || y != zero { one } else { zero },
    )
}
pub fn logical_xor<'b, 'a, T: ElementOps>(
    a: &TensorView<'b, T>,
    b: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let zero = T::from_f32(0.0);
    let one = T::from_f32(1.0);
    broadcast_binary_op(a, b, out, move |x, y| {
        if (x != zero) != (y != zero) {
            one
        } else {
            zero
        }
    })
}
pub fn cumsum<'b, 'a, T>(
    input: &TensorView<'b, T>,
    axis: i64,
    exclusive: bool,
    reverse: bool,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T>
where
    T: ElementOps + std::ops::AddAssign,
{
    let dims = input.shape.len();
    let ax = if axis < 0 {
        (dims as i64 + axis) as usize
    } else {
        axis as usize
    };
    let numel = input.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    let o_slice = out.as_mut_slice();
    let i_slice = &input.data;
    let ax_dim = input.shape[ax];

    // Compute strides (row-major)
    let mut strides = vec![1usize; dims];
    for d in (0..dims - 1).rev() {
        strides[d] = strides[d + 1] * input.shape[d + 1];
    }
    let ax_stride = strides[ax];

    // Number of "lines" to scan along axis
    let outer: usize = input.shape[..ax].iter().product();
    let inner: usize = input.shape[ax + 1..].iter().product();

    for o in 0..outer {
        for i in 0..inner {
            let base = o * (ax_dim * ax_stride) + i;
            if reverse {
                let mut acc = T::from_f32(0.0);
                for j in (0..ax_dim).rev() {
                    let idx = base + j * ax_stride;
                    if exclusive {
                        o_slice[idx] = acc;
                        acc += i_slice[idx];
                    } else {
                        acc += i_slice[idx];
                        o_slice[idx] = acc;
                    }
                }
            } else {
                let mut acc = T::from_f32(0.0);
                for j in 0..ax_dim {
                    let idx = base + j * ax_stride;
                    if exclusive {
                        o_slice[idx] = acc;
                        acc += i_slice[idx];
                    } else {
                        acc += i_slice[idx];
                        o_slice[idx] = acc;
                    }
                }
            }
        }
    }
    TensorView::from_slice(out, input.shape.to_vec())
}
/// Einsum with equation "bs,d->bsd": outer product producing [b,s,d] from [b,s] and [d].
pub fn einsum_bs_d_bsd<'b, 'a>(
    a: &TensorView<'b>,
    b: &TensorView<'b>,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    // a: [bs_shape...] flattened, b: [d]
    let d_len = b.data.len();
    let bs_len = a.data.len();
    let numel = bs_len * d_len;
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    let o_slice = out.as_mut_slice();
    let mut idx = 0;
    for i in 0..bs_len {
        let av = a.data[i];
        for j in 0..d_len {
            o_slice[idx] = av * b.data[j];
            idx += 1;
        }
    }
    let mut out_shape = a.shape.to_vec();
    out_shape.push(d_len);
    TensorView::from_slice(out, out_shape)
}
pub fn expand<'b, 'a, T: Clone + Copy + std::fmt::Debug>(
    input: &TensorView<'b, T>,
    shape: &[i64],
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let target_shape_vec: Vec<usize> = shape.iter().map(|&x| x as usize).collect();
    let input_shape = &input.shape;
    let ndim_in = input_shape.len();
    let ndim_target = target_shape_vec.len();
    let ndim_out = std::cmp::max(ndim_in, ndim_target);
    let mut out_shape = vec![0; ndim_out];
    for i in 0..ndim_out {
        let offset_in = ndim_out - ndim_in;
        let dim_in = if i >= offset_in {
            input_shape[i - offset_in]
        } else {
            1
        };
        let offset_target = ndim_out - ndim_target;
        let dim_target = if i >= offset_target {
            let raw = target_shape_vec[i - offset_target];
            // ONNX convention: 0 means "use the input dimension size"
            if raw == 0 { dim_in } else { raw }
        } else {
            1
        };
        if dim_in == dim_target {
            out_shape[i] = dim_in;
        } else if dim_in == 1 {
            out_shape[i] = dim_target;
        } else if dim_target == 1 {
            out_shape[i] = dim_in;
        } else {
            panic!(
                "Expand: incompatible dimensions at dim index {} (from left): in={} target={}. Full shapes: in={:?} target={:?}",
                i, dim_in, dim_target, input_shape, target_shape_vec
            );
        }
    }
    let numel: usize = out_shape.iter().product();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    let input_strides = utils::compute_strides(input_shape);
    // Broadcast dimensions (missing or of size 1) don't advance the input.
    let offset_in = ndim_out - ndim_in;
    let virtual_strides: Vec<usize> = (0..ndim_out)
        .map(|i| match i.checked_sub(offset_in) {
            Some(idx_in) if input_shape[idx_in] != 1 => input_strides[idx_in],
            _ => 0,
        })
        .collect();
    let out_slice = out.as_mut_slice();
    let mut coords = vec![0; ndim_out];
    for o in &mut out_slice[..numel] {
        let in_idx: usize = coords
            .iter()
            .zip(&virtual_strides)
            .map(|(c, s)| c * s)
            .sum();
        *o = input.data[in_idx];
        for d in (0..ndim_out).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    TensorView::from_slice(out, out_shape)
}
pub fn tile<'b, 'a, T: Clone + Copy + std::fmt::Debug>(
    input: &TensorView<'b, T>,
    repeats: &[i64],
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let repeats_vec: Vec<usize> = repeats.iter().map(|&x| x as usize).collect();
    let ndim = input.shape.len();
    assert_eq!(
        repeats_vec.len(),
        ndim,
        "Tile: repeats length must match input rank"
    );
    let out_shape: Vec<usize> = input
        .shape
        .iter()
        .zip(&repeats_vec)
        .map(|(&dim, &rep)| dim * rep)
        .collect();
    let numel = out_shape.iter().product();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    let out_slice = out.as_mut_slice();
    let input_strides = utils::compute_strides(&input.shape);
    let mut coords = vec![0; ndim];
    for o in &mut out_slice[..numel] {
        let in_idx: usize = coords
            .iter()
            .zip(&*input.shape)
            .zip(&input_strides)
            .map(|((&c, &dim), &stride)| (c % dim) * stride)
            .sum();
        *o = input.data[in_idx];
        for d in (0..ndim).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    TensorView::from_slice(out, out_shape)
}

/// Short-Time Fourier Transform.
///
/// Input: 1D signal of shape [signal_length]
/// n_fft: FFT size
/// hop_length: hop size between frames
/// win_length: window length (must be <= n_fft)
/// Returns: complex STFT output as f32 pairs [real, imag] with shape
///   [num_frames, n_fft/2+1, 2] (freq_bins x 2 for real/imag)
pub fn stft<'b, 'a>(
    input: &TensorView<'b>,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    window: Option<&TensorView<'b>>,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    let signal_len = input.data.len();
    if signal_len == 0 {
        out.clear();
        return TensorView::from_slice(out, vec![0, 0, n_fft / 2 + 1, 2]);
    }

    let num_frames = if signal_len < win_length {
        1
    } else {
        (signal_len - win_length) / hop_length + 1
    };
    let n_freqs = n_fft / 2 + 1;

    let window_data: Vec<f32> = if let Some(w) = window {
        w.data.iter().copied().collect()
    } else {
        (0..win_length)
            .map(|i| {
                0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / win_length as f32).cos())
            })
            .collect()
    };

    let fft = crate::kernels::fft::Rfft::new(n_fft);
    let mut scratch = vec![0.0f32; fft.scratch_len()];
    let mut frame_data = vec![0.0f32; n_fft];
    let mut freq_re = vec![0.0f32; n_freqs];
    let mut freq_im = vec![0.0f32; n_freqs];
    out.resize(num_frames * n_freqs * 2, 0.0);

    for frame in 0..num_frames {
        let start = frame * hop_length;
        for i in 0..n_fft {
            if i < win_length && start + i < signal_len {
                frame_data[i] = input.data[start + i] * window_data[i];
            } else {
                frame_data[i] = 0.0;
            }
        }
        fft.forward(&frame_data, &mut scratch, &mut freq_re, &mut freq_im);
        for freq in 0..n_freqs {
            let out_idx = (frame * n_freqs + freq) * 2;
            out[out_idx] = freq_re[freq];
            out[out_idx + 1] = freq_im[freq];
        }
    }

    let batch: usize = input.shape[..input.shape.len().saturating_sub(1)]
        .iter()
        .product();
    let mut stft_shape = vec![batch, num_frames, n_freqs, 2];
    if input.dim() <= 1 {
        stft_shape = vec![num_frames, n_freqs, 2];
    }
    TensorView::from_slice(out, stft_shape)
}

pub fn stft_power_spectrum<'b, 'a>(
    input: &TensorView<'b>,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    window: Option<&TensorView<'b>>,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    let signal_len = input.data.len();
    if signal_len == 0 {
        out.clear();
        return TensorView::from_slice(out, vec![0, 0, n_fft / 2 + 1]);
    }

    let num_frames = if signal_len < win_length {
        1
    } else {
        (signal_len - win_length) / hop_length + 1
    };
    let n_freqs = n_fft / 2 + 1;

    let window_data: Vec<f32> = if let Some(w) = window {
        w.data.iter().copied().collect()
    } else {
        (0..win_length)
            .map(|i| {
                0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / win_length as f32).cos())
            })
            .collect()
    };

    let fft = crate::kernels::fft::Rfft::new(n_fft);
    let mut scratch = vec![0.0f32; fft.scratch_len()];
    let mut frame_data = vec![0.0f32; n_fft];
    let mut freq_re = vec![0.0f32; n_freqs];
    let mut freq_im = vec![0.0f32; n_freqs];
    out.resize(num_frames * n_freqs, 0.0);

    for frame in 0..num_frames {
        let start = frame * hop_length;
        for i in 0..n_fft {
            if i < win_length && start + i < signal_len {
                frame_data[i] = input.data[start + i] * window_data[i];
            } else {
                frame_data[i] = 0.0;
            }
        }
        fft.forward(&frame_data, &mut scratch, &mut freq_re, &mut freq_im);
        let base = frame * n_freqs;
        for freq in 0..n_freqs {
            let re = freq_re[freq];
            let im = freq_im[freq];
            out[base + freq] = re * re + im * im;
        }
    }

    let batch: usize = input.shape[..input.shape.len().saturating_sub(1)]
        .iter()
        .product();
    let mut stft_shape = vec![batch, num_frames, n_freqs];
    if input.dim() <= 1 {
        stft_shape = vec![num_frames, n_freqs];
    }
    TensorView::from_slice(out, stft_shape)
}

/// Rotary position embedding of the first `rot` values along the last axis of
/// `x`, the others passed through: `r * cos + rotate_half(r) * sin` for those
/// values `r`, `rotate_half(r) = concat(-r[h..], r[..h])` with `h = rot / 2`.
/// `cos` and `sin` hold `rot` values along their last axis, as many as they
/// are multiplied with, and broadcast over the other axes of `x`.
///
/// Each value is its product with `cos` plus its partner's, negated in the
/// first half, with `sin`, which is how exporters write the rotation (two
/// `Slice`s, `Neg`, `Concat`, two `Mul`s and `Add`), so the result is theirs bit
/// for bit.
pub fn rope<'a>(
    x: &TensorView<'_>,
    cos: &TensorView<'_>,
    sin: &TensorView<'_>,
    rot: usize,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    let rank = x.shape.len();
    let d = *x.shape.last().expect("rope: x is a scalar");
    assert!(
        rot % 2 == 0 && rot <= d,
        "rope: cannot rotate {rot} of {d} values"
    );
    assert_eq!(cos.shape, sin.shape, "rope: cos and sin differ in shape");
    let table = &cos.shape[..];
    assert!(
        table.last() == Some(&rot) && table.len() <= rank,
        "rope: tables of shape {table:?} for {rot} values of x {:?}",
        &x.shape[..]
    );
    // The table row each row of `x` reads: the row axes of the tables
    // right-aligned to those of `x`, those of size 1 broadcast.
    let rows_shape = &x.shape[..rank - 1];
    let table_rows = &table[..table.len() - 1];
    let skipped = rows_shape.len() - table_rows.len();
    let mut strides = vec![0; rows_shape.len()];
    let mut stride = 1;
    for (k, &n) in table_rows.iter().enumerate().rev() {
        let axis = skipped + k;
        assert!(
            n == 1 || n == rows_shape[axis],
            "rope: tables of shape {table:?} do not broadcast to x {:?}",
            &x.shape[..]
        );
        if n != 1 {
            strides[axis] = stride;
        }
        stride *= n;
    }
    let numel = x.data.len();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    let h = rot / 2;
    if d > 0 {
        let rows = x.data.chunks_exact(d).zip(out[..numel].chunks_exact_mut(d));
        for (r, (x, o)) in rows.enumerate() {
            let (mut rest, mut t) = (r, 0);
            for (&n, &s) in rows_shape.iter().zip(&strides).rev() {
                t += rest % n * s;
                rest /= n;
            }
            let (c, s) = (&cos.data[t * rot..][..rot], &sin.data[t * rot..][..rot]);
            rotate_halves(x, o, c.split_at(h), s.split_at(h));
            o[rot..].copy_from_slice(&x[rot..]);
        }
    }
    TensorView::from_slice(&out[..numel], x.shape.to_vec())
}

/// Rotates the first `2h` values of `x` into `o`, `h` being as long as the
/// tables of each half: `x[i] * cos + -x[i + h] * sin` in the first half,
/// `x[i] * cos + x[i - h] * sin` in the second.
#[inline]
fn rotate_halves(x: &[f32], o: &mut [f32], (c0, c1): (&[f32], &[f32]), (s0, s1): (&[f32], &[f32])) {
    let h = c0.len();
    let (x0, x1) = (&x[..h], &x[h..2 * h]);
    let (o0, o1) = o[..2 * h].split_at_mut(h);
    for i in 0..h {
        o0[i] = x0[i] * c0[i] + -x1[i] * s0[i];
        o1[i] = x1[i] * c1[i] + x0[i] * s1[i];
    }
}

/// ONNX `RotaryEmbedding`: each head of `x`, `[batch, heads, seq, head]` or
/// `[batch, seq, hidden]` with `num_heads` heads (0: heads as wide as the
/// rotation), has its first `2h` values rotated by the row of `cos` and
/// `sin`, `h` wide, for its position, and the rest passed through. Without
/// `positions` the tables are `[batch, seq, h]`, or `[seq, h]`; with them
/// `[positions, h]`, read at `positions[batch, seq]`, or at the first
/// position plus the sequence index if there is one (`com.microsoft`'s
/// offset).
///
/// The halves rotate as [`rope`] does; `interleaved` pairs each even value
/// with the odd one after it instead. `rot`, the model's
/// `rotary_embedding_dim`, must be 0 or `2h`.
#[allow(clippy::too_many_arguments)]
pub fn rotary_embedding<'a>(
    x: &TensorView<'_>,
    cos: &TensorView<'_>,
    sin: &TensorView<'_>,
    positions: Option<&TensorView<'_, i64>>,
    interleaved: bool,
    num_heads: usize,
    rot: usize,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    assert_eq!(
        cos.shape, sin.shape,
        "rotary_embedding: cos and sin differ in shape"
    );
    let h = *cos.shape.last().expect("rotary_embedding: cos is a scalar");
    assert!(
        rot == 0 || rot == 2 * h,
        "rotary_embedding: rotary_embedding_dim {rot} with caches {h} wide"
    );
    // Batch, heads, sequence and head size, and the strides of the heads and
    // the positions in `x`.
    let (batch, heads, seq, head, head_stride, seq_stride) = match x.shape[..] {
        [b, n, s, d] => (b, n, s, d, s * d, d),
        [b, s, hidden] => {
            let n = if num_heads > 0 {
                num_heads
            } else {
                hidden / (2 * h).max(1)
            };
            assert!(
                n > 0 && hidden % n == 0,
                "rotary_embedding: {hidden} values in {n} heads"
            );
            (b, n, s, hidden / n, hidden / n, hidden)
        }
        _ => panic!("rotary_embedding: x of shape {:?}", &x.shape[..]),
    };
    assert!(
        2 * h <= head,
        "rotary_embedding: caches {h} wide for heads of {head}"
    );
    // The table row of position `s` of batch `b`.
    let rows = cos.data.len() / h.max(1);
    let row = |b: usize, s: usize| -> usize {
        let r = match positions {
            Some(p) if p.data.len() == 1 => p.data[0] + s as i64,
            Some(p) => p.data[b * seq + s],
            None if cos.shape.len() == 3 => (b * seq + s) as i64,
            None => s as i64,
        };
        assert!(
            (0..rows as i64).contains(&r),
            "rotary_embedding: position {r} of {rows}"
        );
        r as usize
    };
    let numel = x.data.len();
    assert_eq!(numel, batch * heads * seq * head);
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, numel) };
    let o_all = &mut out[..numel];
    for b in 0..batch {
        for s in 0..seq {
            let r = row(b, s);
            let (c, sn) = (&cos.data[r * h..][..h], &sin.data[r * h..][..h]);
            for n in 0..heads {
                let at = b * heads * seq * head + n * head_stride + s * seq_stride;
                let (x, o) = (&x.data[at..at + head], &mut o_all[at..at + head]);
                if interleaved {
                    for i in 0..h {
                        let (re, im) = (x[2 * i], x[2 * i + 1]);
                        o[2 * i] = re * c[i] + -im * sn[i];
                        o[2 * i + 1] = im * c[i] + re * sn[i];
                    }
                } else {
                    rotate_halves(x, o, (c, c), (sn, sn));
                }
                o[2 * h..].copy_from_slice(&x[2 * h..]);
            }
        }
    }
    TensorView::from_slice(o_all, x.shape.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::test_util::assert_close;
    use crate::tensor::TensorView;

    /// Values in `[-8, 8)` from a fixed seed.
    fn lcg_values(seed: &mut u32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (*seed >> 8) as f32 / (1 << 20) as f32 - 8.0
            })
            .collect()
    }

    /// `rotary_embedding` against `rope` given the tables it reads, full
    /// width, a row per batch and position: of heads first and of heads in
    /// the hidden values, rotating 4 of 8 values per head, at given positions
    /// and from an offset; and interleaved, against `rope` of the even values
    /// followed by the odd ones.
    #[test]
    fn test_rotary_embedding_matches_rope() {
        let mut seed = 0x9e37_79b9u32;
        let (b, n, s, d, h) = (2, 3, 5, 8, 2);
        let x = lcg_values(&mut seed, b * n * s * d);
        let (cos, sin) = (lcg_values(&mut seed, 16 * h), lcg_values(&mut seed, 16 * h));
        let cache = |t: &[f32]| TensorView::from_slice(t, vec![16, h]).into_owned();
        let (cos_cache, sin_cache) = (cache(&cos), cache(&sin));
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        // The full-width table rows of `positions`, `[b, s, 2h]`.
        let full = |t: &[f32], positions: &[usize]| -> Vec<f32> {
            positions
                .iter()
                .flat_map(|&p| t[p * h..][..h].iter().chain(&t[p * h..][..h]).copied())
                .collect()
        };
        let given: Vec<i64> = (0..(b * s) as i64).map(|i| (i * 7) % 16).collect();
        let offset = [3i64];
        for positions in [&given[..], &offset[..]] {
            let at: Vec<usize> = (0..b * s)
                .map(|i| match positions {
                    [o] => (o + (i % s) as i64) as usize,
                    p => p[i] as usize,
                })
                .collect();
            let pos = TensorView::from_slice(positions, vec![positions.len()]);
            let (cf, sf) = (full(&cos, &at), full(&sin, &at));
            for heads_first in [true, false] {
                // `[b, n, s, d]` with tables `[b, 1, s, 2h]`, or `[b, s, n * d]`
                // seen as `[b, s, n, d]` with tables `[b, s, 1, 2h]`.
                let (x_shape, rope_shape, table_shape) = if heads_first {
                    (vec![b, n, s, d], vec![b, n, s, d], vec![b, 1, s, 2 * h])
                } else {
                    (vec![b, s, n * d], vec![b, s, n, d], vec![b, s, 1, 2 * h])
                };
                let mut out = Vec::new();
                let got = rotary_embedding(
                    &TensorView::from_slice(&x, x_shape.clone()),
                    &cos_cache,
                    &sin_cache,
                    Some(&pos),
                    false,
                    if heads_first { 0 } else { n },
                    2 * h,
                    &mut out,
                );
                assert_eq!(got.shape.to_vec(), x_shape);
                let mut want = Vec::new();
                let want = rope(
                    &TensorView::from_slice(&x, rope_shape),
                    &TensorView::from_slice(&cf, table_shape.clone()),
                    &TensorView::from_slice(&sf, table_shape),
                    2 * h,
                    &mut want,
                );
                assert_eq!(
                    bits(&got.data),
                    bits(&want.data),
                    "heads first {heads_first}"
                );
            }
        }

        // Interleaved: each head's first 2h values are pairs.
        let deinterleave = |v: &[f32]| -> Vec<f32> {
            v.chunks_exact(d)
                .flat_map(|head| {
                    let pairs = &head[..2 * h];
                    let even = pairs.iter().step_by(2);
                    let odd = pairs.iter().skip(1).step_by(2);
                    even.chain(odd)
                        .chain(&head[2 * h..])
                        .copied()
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let pos = TensorView::from_slice(&given, vec![b, s]);
        let at: Vec<usize> = given.iter().map(|&p| p as usize).collect();
        let (cf, sf) = (full(&cos, &at), full(&sin, &at));
        let mut out = Vec::new();
        let x_view = TensorView::from_slice(&x, vec![b, n, s, d]);
        let got = rotary_embedding(
            &x_view,
            &cos_cache,
            &sin_cache,
            Some(&pos),
            true,
            0,
            0,
            &mut out,
        );
        let xd = deinterleave(&x);
        let mut want = Vec::new();
        let tables = |t: &[f32]| TensorView::from_slice(t, vec![b, 1, s, 2 * h]).into_owned();
        let want = rope(
            &TensorView::from_slice(&xd, vec![b, n, s, d]),
            &tables(&cf),
            &tables(&sf),
            2 * h,
            &mut want,
        );
        assert_eq!(
            bits(&deinterleave(&got.data)),
            bits(&want.data),
            "interleaved"
        );
    }

    /// `rope` against the chain exporters write, for T-one's shapes (32 of 48
    /// values rotated, a table row per position broadcast over the heads),
    /// and for a whole row rotated by tables of lower rank.
    #[test]
    fn test_rope_matches_the_rotation_chain_bit_for_bit() {
        use crate::kernels::manipulation::{concat, slice};
        let mut seed = 0x2545_f491u32;
        let mut values = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 8) as f32 / (1 << 20) as f32 - 8.0
                })
                .collect()
        };
        for (x_shape, table_shape) in [
            (vec![10, 1, 8, 48], vec![10, 1, 1, 32]),
            (vec![2, 3, 8], vec![3, 8]),
            (vec![2, 3, 8], vec![8]),
        ] {
            let (d, rot) = (
                x_shape[x_shape.len() - 1],
                table_shape[table_shape.len() - 1],
            );
            let (h, end) = (rot as i64 / 2, i64::MAX);
            let x_data = values(x_shape.iter().product());
            let table_len = table_shape.iter().product();
            let (cos_data, sin_data) = (values(table_len), values(table_len));
            let x = TensorView::from_slice(&x_data, x_shape.clone());
            let cos = TensorView::from_slice(&cos_data, table_shape.clone());
            let sin = TensorView::from_slice(&sin_data, table_shape.clone());

            let mut b = vec![Vec::new(); 9];
            let [r, lo, hi, n, rotated, a, c, sum, want] = &mut b[..] else {
                unreachable!()
            };
            let r = slice(&x, &[0], &[rot as i64], &[-1], &[1], r);
            let lo = slice(&r, &[0], &[h], &[-1], &[1], lo);
            let hi = slice(&r, &[h], &[end], &[-1], &[1], hi);
            let n = neg(&hi, n);
            let rotated = concat(&[&n, &lo], -1, rotated);
            let a = mul(&r, &cos, a);
            let c = mul(&rotated, &sin, c);
            let sum = add(&a, &c, sum);
            let want = if rot < d {
                let mut kept = Vec::new();
                let kept = slice(&x, &[rot as i64], &[end], &[-1], &[1], &mut kept);
                concat(&[&sum, &kept], -1, want).data.to_vec()
            } else {
                sum.data.to_vec()
            };

            let mut out = Vec::new();
            let got = rope(&x, &cos, &sin, rot, &mut out);
            assert_eq!(got.shape.to_vec(), x_shape);
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&got.data),
                bits(&want),
                "x {x_shape:?}, tables {table_shape:?}"
            );
        }
    }

    #[test]
    fn test_mod_i64_takes_the_sign_of_the_divisor() {
        let a = TensorView::from_slice(&[7i64, -7, 7, -7, 0, 5], vec![2, 3]);
        let b = TensorView::from_slice(&[3i64, 3, -3], vec![3]);
        let mut out = Vec::new();
        let r = mod_i64(&a, &b, &mut out);
        assert_eq!(r.shape.to_vec(), [2, 3]);
        // 7 mod 3 = 1, -7 mod 3 = 2, 7 mod -3 = -2; -7 mod 3 = 2, 0 mod 3 = 0, 5 mod -3 = -1.
        assert_eq!(r.data.to_vec(), [1, 2, -2, 2, 0, -1]);
        let zero = TensorView::from_slice(&[0i64], vec![1]);
        assert_eq!(mod_i64(&a, &zero, &mut out).data.to_vec(), [0; 6]);
    }

    /// Comparisons broadcast shapes of different ranks from the right: a causal mask is
    /// a column against a row.
    #[test]
    fn test_comparison_broadcasts_inputs_of_different_ranks() {
        let col = TensorView::from_slice(&[0i64, 1, 2, 3], vec![4, 1]);
        let row = TensorView::from_slice(&[0i64, 1, 2, 3], vec![4]);
        let mut out = Vec::new();
        let upper = less_i64(&col, &row, &mut out);
        assert_eq!(upper.shape.to_vec(), [4, 4]);
        let want: Vec<i64> = (0..16).map(|k| (k / 4 < k % 4) as i64).collect();
        assert_eq!(upper.data.to_vec(), want);
        // A row against a stack of columns: the row lies along the last axis, each
        // column along the one before it.
        let stack = TensorView::from_slice(&[0i64, 5, 1, 6, 2, 7], vec![2, 3, 1]);
        let row = TensorView::from_slice(&[1i64, 4], vec![2]);
        let got = less_i64(&stack, &row, &mut out);
        assert_eq!(got.shape.to_vec(), [2, 3, 2]);
        assert_eq!(got.data.to_vec(), [1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]);
    }

    /// Every set of axes of a `[2, 3, 4, 5]` tensor (consecutive ones take the fast
    /// path), with and without kept dimensions, against a reference.
    #[test]
    fn test_reduce_max_matches_reference_on_every_axis_set() {
        let shape = [2usize, 3, 4, 5];
        let n: usize = shape.iter().product();
        // Distinct values in a scrambled order, some negative.
        let data: Vec<f32> = (0..n).map(|i| ((i * 37) % n) as f32 - 50.0).collect();
        let t = TensorView::from_slice(&data, shape.to_vec());
        for mask in 1u32..16 {
            let axes: Vec<i64> = (0..4).filter(|d| mask & (1 << d) != 0).collect();
            for keepdims in [false, true] {
                let mut out = Vec::new();
                let got = reduce_max(&t, &axes, keepdims, &mut out);
                // Reference: the max over all input indices that agree on the kept axes.
                let kept: Vec<usize> = (0..4).filter(|&d| mask & (1 << d) == 0).collect();
                let out_n: usize = kept.iter().map(|&d| shape[d]).product();
                let mut want = vec![f32::NEG_INFINITY; out_n];
                for (i, &v) in data.iter().enumerate() {
                    let idx = [i / 60, i / 20 % 3, i / 5 % 4, i % 5];
                    let o = kept.iter().fold(0, |o, &d| o * shape[d] + idx[d]);
                    want[o] = want[o].max(v);
                }
                assert_eq!(got.data.as_ref(), &want[..], "axes {axes:?} keepdims {keepdims}");
                let want_shape: Vec<usize> = (0..4)
                    .filter_map(|d| match (mask & (1 << d) != 0, keepdims) {
                        (false, _) => Some(shape[d]),
                        (true, true) => Some(1),
                        (true, false) => None,
                    })
                    .collect();
                assert_eq!(got.shape.as_ref(), &want_shape[..], "axes {axes:?}");
            }
        }
    }

    /// `equal_i64` broadcasting both operands (`[1, 6]` against `[6, 1]`, which used
    /// to index past them), and one against a scalar or a whole.
    #[test]
    fn test_equal_i64_broadcasts_both_operands() {
        let (row, col): (Vec<i64>, Vec<i64>) = ((0..6).collect(), (0..6).map(|i| 5 - i).collect());
        let r = TensorView::from_slice(&row, vec![1, 6]);
        let c = TensorView::from_slice(&col, vec![6, 1]);
        let mut out = Vec::new();
        let got = equal_i64(&r, &c, &mut out);
        assert_eq!(got.shape.as_ref(), &[6, 6]);
        for (k, &v) in got.data.iter().enumerate() {
            let (i, j) = (k / 6, k % 6);
            assert_eq!(v, (row[j] == col[i]) as i64, "at {i},{j}");
        }
        let three = [3i64];
        let s = TensorView::from_slice(&three, vec![]);
        let mut out = Vec::new();
        let got = equal_i64(&r, &s, &mut out);
        assert_eq!(got.data.as_ref(), &[0, 0, 0, 1, 0, 0]);
        let mut out = Vec::new();
        let got = equal_i64(&r, &r, &mut out);
        assert_eq!(got.data.as_ref(), &[1; 6]);
    }

    /// Every set of axes of a `[2, 3, 4, 11]` tensor (consecutive ones take the fast
    /// path; a last axis of 11 sums one chunk of eight and a remainder), with and
    /// without kept dimensions, against a reference in f64.
    #[test]
    fn test_reduce_l2_matches_reference_on_every_axis_set() {
        let shape = [2usize, 3, 4, 11];
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|i| ((i * 37) % n) as f32 / 10.0 - 13.0).collect();
        let t = TensorView::from_slice(&data, shape.to_vec());
        for mask in 1u32..16 {
            let axes: Vec<i64> = (0..4).filter(|d| mask & (1 << d) != 0).collect();
            for keepdims in [false, true] {
                let mut out = Vec::new();
                let got = reduce_l2(&t, &axes, keepdims, &mut out);
                let kept: Vec<usize> = (0..4).filter(|&d| mask & (1 << d) == 0).collect();
                let out_n: usize = kept.iter().map(|&d| shape[d]).product();
                let mut want = vec![0.0f64; out_n];
                for (i, &v) in data.iter().enumerate() {
                    let idx = [i / 132, i / 44 % 3, i / 11 % 4, i % 11];
                    let o = kept.iter().fold(0, |o, &d| o * shape[d] + idx[d]);
                    want[o] += v as f64 * v as f64;
                }
                let want: Vec<f64> = want.iter().map(|s| s.sqrt()).collect();
                let what = format!("axes {axes:?} keepdims {keepdims}");
                assert_close(&got.data, &want, 1e-6, &what);
                let want_shape: Vec<usize> = (0..4)
                    .filter_map(|d| match (mask & (1 << d) != 0, keepdims) {
                        (false, _) => Some(shape[d]),
                        (true, true) => Some(1),
                        (true, false) => None,
                    })
                    .collect();
                assert_eq!(got.shape.as_ref(), &want_shape[..], "{what}");
            }
        }
    }

    #[test]
    fn test_tile_repeats_every_axis() {
        let t = TensorView::from_owned(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let mut out = Vec::new();
        let res = tile(&t, &[2, 2], &mut out);
        assert_eq!(res.shape.as_ref(), &[4, 4]);
        #[rustfmt::skip]
        let expected = [
            1.0, 2.0, 1.0, 2.0,
            3.0, 4.0, 3.0, 4.0,
            1.0, 2.0, 1.0, 2.0,
            3.0, 4.0, 3.0, 4.0,
        ];
        assert_eq!(res.data.as_ref(), &expected);
    }

    #[test]
    fn test_expand_broadcasts_size_one_and_missing_axes() {
        let t = TensorView::from_owned(vec![1.0, 2.0, 3.0], vec![3, 1]);
        let mut out = Vec::new();
        let res = expand(&t, &[2, 1, 2], &mut out);
        assert_eq!(res.shape.as_ref(), &[2, 3, 2]);
        let half = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
        assert_eq!(res.data.as_ref(), &[half, half].concat()[..]);
    }

    #[test]
    fn test_max_broadcasts_both_inputs() {
        let a = TensorView::from_owned(vec![1.0, 5.0], vec![2, 1]);
        let b = TensorView::from_owned(vec![2.0, 3.0, 4.0], vec![3]);
        let mut out = Vec::new();
        let res = max(&a, &b, &mut out);
        assert_eq!(res.shape.as_ref(), &[2, 3]);
        assert_eq!(res.data.as_ref(), &[2.0, 3.0, 4.0, 5.0, 5.0, 5.0]);
    }

    #[test]
    fn test_range() {
        let scalar = |v: f32| TensorView::from_owned(vec![v], vec![]);
        let mut out = Vec::new();
        let res = range(&scalar(1.0), &scalar(2.0), &scalar(0.25), &mut out);
        assert_eq!(res.data.as_ref(), &[1.0, 1.25, 1.5, 1.75]);

        let scalar = |v: i64| TensorView::from_owned(vec![v], vec![]);
        let mut out = Vec::new();
        let res = range_i64(&scalar(10), &scalar(0), &scalar(-3), &mut out);
        assert_eq!(res.data.as_ref(), &[10, 7, 4, 1]);
    }

    #[test]
    fn test_expand() {
        let input_data = vec![1.0, 2.0, 3.0];
        let shape_data = [1, 2, 3];
        let input = TensorView::from_slice(&input_data, vec![1, 1, 3]);
        let mut out = Vec::new();
        let res = expand(&input, &shape_data, &mut out);
        assert_eq!(res.shape, vec![1, 2, 3]);
        assert_eq!(res.data, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    }
    #[test]
    fn test_add_broadcast() {
        let a_data = vec![10.0, 20.0, 30.0];
        let a = TensorView::from_slice(&a_data, vec![1, 3]);
        let b_data = vec![1.0, 2.0];
        let b = TensorView::from_slice(&b_data, vec![2, 1]);
        let mut out = Vec::new();
        let res = add(&a, &b, &mut out);
        assert_eq!(res.shape, vec![2, 3]);
        assert_eq!(res.data, vec![11.0, 21.0, 31.0, 12.0, 22.0, 32.0]);
    }
    #[test]
    fn test_add_sub_mul_div_match_broadcast_reference() {
        use crate::kernels::test_util::{
            BINARY_OPS, assert_same_bits, binary_inputs, binary_shapes, broadcast_reference,
        };
        for (a_shape, b_shape) in &binary_shapes() {
            let (a, b) = binary_inputs(a_shape, b_shape);
            let (ta, tb) = (
                TensorView::from_slice(&a, a_shape.clone()),
                TensorView::from_slice(&b, b_shape.clone()),
            );
            for (name, op) in BINARY_OPS {
                let (want_shape, want) = broadcast_reference(&a, a_shape, &b, b_shape, op);
                let mut out = Vec::new();
                let got = match name {
                    "add" => add(&ta, &tb, &mut out),
                    "sub" => sub(&ta, &tb, &mut out),
                    "mul" => mul(&ta, &tb, &mut out),
                    _ => div(&ta, &tb, &mut out),
                };
                let what = format!("{name} {a_shape:?} {b_shape:?}");
                assert_eq!(got.shape.to_vec(), want_shape, "{what}: shape");
                assert_same_bits(&got.data, &want, &what);
            }
        }
    }

    #[test]
    fn test_min_max() {
        let data = vec![1.0, -5.0, 10.0, 3.0];
        let t = TensorView::from_slice(&data, vec![4]);
        let mut buf = Vec::new();
        let (min_val, max_val) = min_max(&t, &mut buf);
        assert_eq!(min_val, -5.0);
        assert_eq!(max_val, 10.0);
    }

    #[test]
    fn test_div_trunc_rounds_toward_zero() {
        let a = TensorView::from_slice(&[8399.0, 80.0, 79.0, -7.0, 0.0], vec![5]);
        let b = TensorView::from_slice(&[80.0], vec![]);
        let mut out = Vec::new();
        let res = div_trunc(&a, &b, &mut out);
        assert_eq!(res.data.as_ref(), &[104.0, 1.0, 0.0, -0.0, 0.0]);
    }

    #[test]
    fn test_mod_f32_same_shape() {
        let a = TensorView::from_slice(&[9.0, 13.0, 7.0, 0.0, 25.0], vec![5]);
        let b = TensorView::from_slice(&[5.0, 5.0, 3.0, 2.0, 10.0], vec![5]);
        let mut out = Vec::new();
        let res = mod_f32(&a, &b, &mut out);
        assert_eq!(res.data.as_ref(), &[4.0, 3.0, 1.0, 0.0, 5.0]);
    }

    #[test]
    fn test_mod_f32_scalar_broadcast() {
        // b is a scalar (1 element), should broadcast to all elements of a
        let a = TensorView::from_slice(&[3.0, 9.0, 13.0, 18.0, 23.0], vec![5]);
        let b = TensorView::from_slice(&[5.0], vec![]);
        let mut out = Vec::new();
        let res = mod_f32(&a, &b, &mut out);
        assert_eq!(res.data.as_ref(), &[3.0, 4.0, 3.0, 3.0, 3.0]);
    }

    #[test]
    fn test_mod_f32_scalar_broadcast_2d() {
        let a = TensorView::from_slice(&[3.0, 9.0, 13.0, 18.0], vec![2, 2]);
        let b = TensorView::from_slice(&[5.0], vec![]);
        let mut out = Vec::new();
        let res = mod_f32(&a, &b, &mut out);
        assert_eq!(res.shape.as_ref(), &[2, 2]);
        assert_eq!(res.data.as_ref(), &[3.0, 4.0, 3.0, 3.0]);
    }

    #[test]
    fn test_mod_f32_division_by_zero() {
        let a = TensorView::from_slice(&[5.0, 10.0], vec![2]);
        let b = TensorView::from_slice(&[0.0], vec![]);
        let mut out = Vec::new();
        let res = mod_f32(&a, &b, &mut out);
        assert_eq!(res.data.as_ref(), &[0.0, 0.0]);
    }

    #[test]
    fn test_leaky_relu_default_alpha() {
        // ONNX LeakyReLU: f(x) = x if x >= 0, else alpha * x. Default alpha = 0.01
        let data = vec![-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0];
        let input = TensorView::from_slice(&data, vec![data.len()]);
        let mut out = Vec::new();
        let res = leaky_relu(&input, 0.01, &mut out);
        let expected: Vec<f32> = data
            .iter()
            .map(|&x| if x >= 0.0 { x } else { 0.01 * x })
            .collect();
        assert_eq!(res.shape, vec![data.len()]);
        for (a, b) in res.data.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "got {} expected {}", a, b);
        }
    }

    #[test]
    fn test_leaky_relu_custom_alpha() {
        let data = vec![-4.0, -2.0, 0.0, 2.0, 4.0];
        let input = TensorView::from_slice(&data, vec![5]);
        let mut out = Vec::new();
        let res = leaky_relu(&input, 0.2, &mut out);
        let expected = vec![-0.8, -0.4, 0.0, 2.0, 4.0];
        for (a, b) in res.data.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "got {} expected {}", a, b);
        }
    }

    #[test]
    fn test_leaky_relu_2d() {
        let data = vec![-3.0, 1.0, 2.0, -5.0, 0.0, -1.0, 4.0, -2.0];
        let input = TensorView::from_slice(&data, vec![2, 4]);
        let mut out = Vec::new();
        let res = leaky_relu(&input, 0.1, &mut out);
        let expected: Vec<f32> = data
            .iter()
            .map(|&x| if x >= 0.0 { x } else { 0.1 * x })
            .collect();
        assert_eq!(res.shape, vec![2, 4]);
        for (a, b) in res.data.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "got {} expected {}", a, b);
        }
    }

    fn apply(
        f: impl for<'a, 'b> Fn(&TensorView<'b>, &'a mut Vec<f32>) -> TensorView<'a>,
        x: &[f32],
    ) -> Vec<f32> {
        let input = TensorView::from_slice(x, vec![x.len()]);
        let mut out = Vec::new();
        f(&input, &mut out).data.into_owned()
    }

    fn sigmoid_ref(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu_ref(x: f64) -> f64 {
        x * sigmoid_ref(x)
    }

    /// Each activation against its f64 definition, at every awkward length
    /// (so main loops, vector tails and short rows all run) and from an
    /// unaligned start.
    fn check_activation(
        name: &str,
        f: impl for<'a, 'b> Fn(&TensorView<'b>, &'a mut Vec<f32>) -> TensorView<'a> + Copy,
        want: fn(f64) -> f64,
        tol: f64,
    ) {
        check_activation_in(name, f, want, tol, -12.0, 12.0)
    }

    fn check_activation_in(
        name: &str,
        f: impl for<'a, 'b> Fn(&TensorView<'b>, &'a mut Vec<f32>) -> TensorView<'a> + Copy,
        want: fn(f64) -> f64,
        tol: f64,
        lo: f32,
        hi: f32,
    ) {
        use crate::kernels::test_util::{AWKWARD_LENS, Rng, assert_close};
        let mut rng = Rng::new(11);
        for &n in AWKWARD_LENS {
            let x = rng.vec(n + 1, lo, hi);
            for x in [&x[..n], &x[1..]] {
                let want: Vec<f64> = x.iter().map(|&v| want(v as f64)).collect();
                assert_close(&apply(f, x), &want, tol, &format!("{name} n={}", x.len()));
            }
        }
    }

    #[test]
    fn test_sigmoid_matches_reference_at_every_length() {
        check_activation("sigmoid", sigmoid, sigmoid_ref, 1e-6);
    }

    #[test]
    fn test_tanh_matches_reference_at_every_length() {
        check_activation("tanh", tanh_kernel, f64::tanh, 1e-6);
    }

    #[test]
    fn test_silu_matches_reference_at_every_length() {
        check_activation("silu", silu, silu_ref, 1e-6);
    }

    #[test]
    fn test_erf_matches_reference_at_every_length() {
        check_activation("erf", erf, libm::erf, 1e-6);
    }

    #[test]
    fn test_gelu_erf_matches_reference_at_every_length() {
        check_activation(
            "gelu_erf",
            gelu_erf,
            |x| 0.5 * x * (1.0 + libm::erf(x * std::f64::consts::FRAC_1_SQRT_2)),
            2e-6,
        );
    }

    #[test]
    fn test_activation_kernels_match_reference_at_every_level() {
        use crate::kernels::test_util::{AWKWARD_LENS, Rng, assert_close, levels};
        type Kernel = fn(Level, &[f32], &mut [f32]);
        let kernels: [(&str, Kernel, fn(f64) -> f64, f64); 7] = [
            (
                "gelu",
                gelu_into,
                |x| 0.5 * x * (1.0 + libm::erf(x * std::f64::consts::FRAC_1_SQRT_2)),
                2e-6,
            ),
            (
                "fast_gelu",
                fast_gelu_into,
                |x| {
                    let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
                    0.5 * x * (1.0 + inner.tanh())
                },
                2e-6,
            ),
            ("sigmoid", sigmoid_into, sigmoid_ref, 1e-6),
            ("tanh", tanh_into, f64::tanh, 1e-6),
            ("silu", silu_into, silu_ref, 1e-6),
            ("erf", erf_into, libm::erf, 1e-6),
            (
                "gelu_erf",
                gelu_erf_into,
                |x| 0.5 * x * (1.0 + libm::erf(x * std::f64::consts::FRAC_1_SQRT_2)),
                2e-6,
            ),
        ];
        for level in levels() {
            let mut rng = Rng::new(12);
            for &n in AWKWARD_LENS.iter().filter(|&&n| n >= 16) {
                let x = rng.vec(n, -12.0, 12.0);
                for (name, kernel, want, tol) in kernels {
                    let mut out = vec![0.0; n];
                    kernel(level, &x, &mut out);
                    let want: Vec<f64> = x.iter().map(|&v| want(v as f64)).collect();
                    assert_close(&out, &want, tol, &format!("{name} {level:?} n={n}"));
                }
            }
        }
    }

    #[test]
    fn test_gelu_matches_reference_at_every_length() {
        check_activation(
            "gelu",
            gelu,
            |x| 0.5 * x * (1.0 + libm::erf(x * std::f64::consts::FRAC_1_SQRT_2)),
            2e-6,
        );
    }

    #[test]
    fn test_fast_gelu_matches_reference_at_every_length() {
        check_activation_in(
            "fast_gelu",
            fast_gelu,
            |x| {
                let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
                0.5 * x * (1.0 + inner.tanh())
            },
            2e-6,
            -6.0,
            6.0,
        );
    }

    #[test]
    fn test_exp_is_accurate_and_saturates() {
        use crate::kernels::test_util::{AWKWARD_LENS, Rng};
        let mut rng = Rng::new(13);
        for &n in AWKWARD_LENS {
            let x = rng.vec(n, -80.0, 80.0);
            for (&x, &got) in x.iter().zip(&apply(exp, &x)) {
                let want = (x as f64).exp();
                let err = ((got as f64 - want) / want).abs();
                assert!(
                    err < 2e-6,
                    "exp({x}) = {got}, want {want}, relative error {err:.2e}"
                );
            }
        }
        let got = apply(exp, &[100.0, 1000.0, -200.0, -1000.0, 0.0]);
        assert!(
            got[0] == f32::INFINITY && got[1] == f32::INFINITY,
            "overflow: {got:?}"
        );
        assert!(
            got[2] < 1e-30 && got[3] < 1e-30 && got[2] >= 0.0,
            "underflow: {got:?}"
        );
        assert_eq!(got[4], 1.0);
    }

    #[test]
    fn test_sqrt_is_exact_at_every_length() {
        use crate::kernels::test_util::{AWKWARD_LENS, Rng};
        let mut rng = Rng::new(14);
        for &n in AWKWARD_LENS {
            let x = rng.vec(n, 0.0, 100.0);
            for (&x, &got) in x.iter().zip(&apply(sqrt, &x)) {
                assert_eq!(got, x.sqrt(), "sqrt({x}) n={n}");
            }
        }
    }

    #[test]
    fn test_leaky_relu_matches_reference_at_every_length() {
        use crate::kernels::test_util::{AWKWARD_LENS, Rng};
        let mut rng = Rng::new(15);
        for &n in AWKWARD_LENS {
            let x = rng.vec(n + 1, -12.0, 12.0);
            for x in [&x[..n], &x[1..]] {
                let got = apply(|i, o| leaky_relu(i, 0.1, o), x);
                for (&x, &got) in x.iter().zip(&got) {
                    assert_eq!(
                        got,
                        if x >= 0.0 { x } else { 0.1 * x },
                        "leaky_relu({x}) n={n}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_relu_matches_reference_at_every_length() {
        check_activation("relu", relu, |x| x.max(0.0), 0.0);
    }

    #[test]
    fn test_activations_saturate_without_overflow() {
        // Far past where exp overflows or underflows in f32.
        let x = [
            -1000.0, -100.0, -88.0, -20.0, 20.0, 88.0, 100.0, 1000.0, 0.0, -0.5, 0.5, 1.0, 2.0,
            3.0, 4.0, 5.0, 6.0,
        ];
        for (name, got, want) in [
            (
                "sigmoid",
                apply(sigmoid, &x),
                x.map(|v| sigmoid_ref(v as f64)),
            ),
            ("tanh", apply(tanh_kernel, &x), x.map(|v| (v as f64).tanh())),
            ("silu", apply(silu, &x), x.map(|v| silu_ref(v as f64))),
            (
                "fast_gelu",
                apply(fast_gelu, &x),
                x.map(|v| {
                    let v = v as f64;
                    0.5 * v
                        * (1.0
                            + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v))
                                .tanh())
                }),
            ),
        ] {
            for ((&g, &w), &v) in got.iter().zip(&want).zip(&x) {
                assert!(g.is_finite(), "{name}({v}) = {g}");
                assert!(
                    (g as f64 - w).abs() <= 1e-6 * w.abs().max(1.0),
                    "{name}({v}) = {g}, want {w}"
                );
            }
        }
    }

    #[test]
    fn test_leaky_relu_large_aligned() {
        // Size multiple of 4 to exercise the NEON SIMD loop fully
        let data: Vec<f32> = (0..1024)
            .map(|i| ((i as f32 % 20.0) - 10.0) * 0.3)
            .collect();
        let input = TensorView::from_slice(&data, vec![data.len()]);
        let mut out = Vec::new();
        let alpha = 0.01f32;
        let res = leaky_relu(&input, alpha, &mut out);
        let expected: Vec<f32> = data
            .iter()
            .map(|&x| if x >= 0.0 { x } else { alpha * x })
            .collect();
        for (a, b) in res.data.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "mismatch: got {} expected {}", a, b);
        }
    }

    /// `snake` is the chain it replaces, bit for bit, over rows around the vector
    /// width, with per-channel and single parameters, and inputs down to
    /// subnormals.
    #[test]
    fn test_snake_is_the_unfused_chain() {
        use crate::kernels::test_util::{AWKWARD_LENS, Rng, assert_same_bits};
        let mut rng = Rng::new(14);
        let channels = 3;
        for &w in AWKWARD_LENS {
            let shape = vec![2, channels, w];
            let mut data = rng.vec(2 * channels * w, -4.0, 4.0);
            for (i, x) in data.iter_mut().enumerate().step_by(5) {
                *x = [0.0, -1e-40, 3e-20, 1e-5, f32::MIN_POSITIVE][i % 5] * (*x).signum();
            }
            let x = TensorView::from_slice(&data, shape.clone());
            let per_channel = [rng.vec(channels, 0.1, 3.0), rng.vec(channels, 0.2, 2.0)];
            for [alpha, beta] in [per_channel.clone(), [vec![0.7], vec![1.3]]] {
                let a = TensorView::from_slice(&alpha, vec![1, alpha.len(), 1]);
                let b = TensorView::from_slice(&beta, vec![1, beta.len(), 1]);
                let two = 2.0f32;
                let two = TensorView::from_slice(std::slice::from_ref(&two), vec![]);
                let mut bufs: [Vec<f32>; 5] = Default::default();
                let [b0, b1, b2, b3, b4] = &mut bufs;
                let scaled = mul(&x, &a, b0);
                let s = sin(&scaled, b1);
                let squared = pow(&s, &two, b2);
                let t = mul(&b, &squared, b3);
                let want = add(&x, &t, b4);
                let mut out = vec![5.0; 7];
                let got = snake(&x, &a, &b, &mut out);
                assert_eq!(got.shape, want.shape);
                let what = format!("width {w}, {} alphas", alpha.len());
                assert_same_bits(&got.data, &want.data, &what);
            }
        }
    }

    /// `simam` is the chain it replaces, bit for bit, over planes of one and two
    /// axes around the vector widths.
    #[test]
    fn test_simam_is_the_unfused_chain() {
        use crate::kernels::test_util::{AWKWARD_LENS, Rng, assert_same_bits};
        let mut rng = Rng::new(13);
        let (lambda, scale, shift) = (1e-4, 4.0, 0.5);
        for &w in AWKWARD_LENS {
            for (shape, axes) in [(vec![2, 3, w], 1), (vec![1, 2, 3, w], 2)] {
                let data = rng.vec(shape.iter().product(), -3.0, 3.0);
                let x = TensorView::from_slice(&data, shape.clone());
                let reduced: Vec<i64> = (shape.len() - axes..shape.len()).map(|a| a as i64).collect();
                let plane: usize = shape[shape.len() - axes..].iter().product();
                let n_val = plane as f32 - 1.0;
                let n = TensorView::from_slice(std::slice::from_ref(&n_val), vec![]);
                fn scalar(v: &f32) -> TensorView<'_> {
                    TensorView::from_slice(std::slice::from_ref(v), vec![])
                }
                let mut bufs: [Vec<f32>; 11] = Default::default();
                let [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10] = &mut bufs;
                let mean = reduce_mean(&x, &reduced, true, b0);
                let centered = sub(&x, &mean, b1);
                let d = pow(&centered, &scalar(&2.0), b2);
                let sum = reduce_sum(&d, &reduced, true, b3);
                let var = div(&sum, &n, b4);
                let biased = add(&var, &scalar(&lambda), b5);
                let denom = mul(&biased, &scalar(&scale), b6);
                let energy = div(&d, &denom, b7);
                let shifted = add(&energy, &scalar(&shift), b8);
                let gate = sigmoid(&shifted, b9);
                let want = mul(&x, &gate, b10);
                let mut out = vec![7.0; 3];
                let got = simam(&x, &n, axes, lambda, scale, shift, &mut out);
                assert_eq!(got.shape, want.shape);
                assert_same_bits(&got.data, &want.data, &format!("shape {shape:?} axes {axes}"));
            }
        }
    }
}

/// Fills a tensor with the same shape as `input` using normally distributed
/// samples `mean + scale * z`, drawn from a deterministic xorshift64* stream
/// (seed 0 is remapped to a fixed non-zero state). ONNX `RandomNormalLike`.
pub fn random_normal_like<'b, 'a>(
    input: &TensorView<'b>,
    mean: f32,
    scale: f32,
    seed: u64,
    out: &'a mut Vec<f32>,
) -> TensorView<'a> {
    let shape = input.shape.to_vec();
    let n: usize = shape.iter().product();
    // SAFETY: every element is written below before any is read.
    unsafe { utils::ensure_capacity(out, n) };
    let out_slice = out.as_mut_slice();
    let mut state = if seed == 0 { 0x9E3779B97F4A7C15 } else { seed };
    let mut next_u64 = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545F4914F6CDD1D)
    };
    let mut uniform = || {
        // (0, 1]: enough mantissa bits for a clean Box-Muller input.
        ((next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    };
    let mut i = 0;
    while i < n {
        let u1 = uniform();
        let u2 = uniform();
        let r = (-2.0 * u1.ln()).sqrt() * scale as f64;
        let theta = 2.0 * std::f64::consts::PI * u2;
        let z0 = (r * theta.cos()) as f32 + mean;
        if i < n {
            out_slice[i] = z0;
            i += 1;
        }
        if i < n {
            out_slice[i] = (r * theta.sin()) as f32 + mean;
            i += 1;
        }
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: std::borrow::Cow::Owned(shape),
    }
}
