// Allow unsafe operations in unsafe functions without explicit unsafe blocks
#![allow(unsafe_op_in_unsafe_fn)]

use crate::kernels::utils;
use crate::tensor::TensorView;
use std::borrow::Cow;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Transpose a 4x4 matrix of f32 using NEON intrinsics
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose_4x4_f32_neon(
    row0: float32x4_t,
    row1: float32x4_t,
    row2: float32x4_t,
    row3: float32x4_t,
) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
    // Step 1: vtrnq transposes adjacent pairs
    // t0.0 = [r0[0],r1[0],r0[2],r1[2]], t0.1 = [r0[1],r1[1],r0[3],r1[3]]
    let t0 = vtrnq_f32(row0, row1);
    // t1.0 = [r2[0],r3[0],r2[2],r3[2]], t1.1 = [r2[1],r3[1],r2[3],r3[3]]
    let t1 = vtrnq_f32(row2, row3);

    // Step 2: Combine low/high halves to get transposed columns
    let col0 = vcombine_f32(vget_low_f32(t0.0), vget_low_f32(t1.0));
    let col1 = vcombine_f32(vget_low_f32(t0.1), vget_low_f32(t1.1));
    let col2 = vcombine_f32(vget_high_f32(t0.0), vget_high_f32(t1.0));
    let col3 = vcombine_f32(vget_high_f32(t0.1), vget_high_f32(t1.1));

    (col0, col1, col2, col3)
}

/// Transpose an 8×8 block of f32 using AVX2 intrinsics.
/// Reads from 8 source rows (each row has stride `src_stride`),
/// writes to 8 destination rows (each row has stride `dst_stride`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_8x8_f32_avx2(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
) {
    // Load 8 rows
    let r0 = _mm256_loadu_ps(src);
    let r1 = _mm256_loadu_ps(src.add(src_stride));
    let r2 = _mm256_loadu_ps(src.add(src_stride * 2));
    let r3 = _mm256_loadu_ps(src.add(src_stride * 3));
    let r4 = _mm256_loadu_ps(src.add(src_stride * 4));
    let r5 = _mm256_loadu_ps(src.add(src_stride * 5));
    let r6 = _mm256_loadu_ps(src.add(src_stride * 6));
    let r7 = _mm256_loadu_ps(src.add(src_stride * 7));

    // Stage 1: interleave 32-bit floats
    let t0 = _mm256_unpacklo_ps(r0, r1);
    let t1 = _mm256_unpackhi_ps(r0, r1);
    let t2 = _mm256_unpacklo_ps(r2, r3);
    let t3 = _mm256_unpackhi_ps(r2, r3);
    let t4 = _mm256_unpacklo_ps(r4, r5);
    let t5 = _mm256_unpackhi_ps(r4, r5);
    let t6 = _mm256_unpacklo_ps(r6, r7);
    let t7 = _mm256_unpackhi_ps(r6, r7);

    // Stage 2: interleave 64-bit groups
    let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
    let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
    let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
    let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
    let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

    // Stage 3: swap 128-bit halves
    _mm256_storeu_ps(dst, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst.add(dst_stride), _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(
        dst.add(dst_stride * 2),
        _mm256_permute2f128_ps(s2, s6, 0x20),
    );
    _mm256_storeu_ps(
        dst.add(dst_stride * 3),
        _mm256_permute2f128_ps(s3, s7, 0x20),
    );
    _mm256_storeu_ps(
        dst.add(dst_stride * 4),
        _mm256_permute2f128_ps(s0, s4, 0x31),
    );
    _mm256_storeu_ps(
        dst.add(dst_stride * 5),
        _mm256_permute2f128_ps(s1, s5, 0x31),
    );
    _mm256_storeu_ps(
        dst.add(dst_stride * 6),
        _mm256_permute2f128_ps(s2, s6, 0x31),
    );
    _mm256_storeu_ps(
        dst.add(dst_stride * 7),
        _mm256_permute2f128_ps(s3, s7, 0x31),
    );
}

pub fn concat<'b, 'a, T: Clone + Copy + std::fmt::Debug>(
    inputs: &[&TensorView<'b, T>],
    axis: i64,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let _t0 = if crate::kernels::timing::TIMING_ENABLED {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let result = concat_impl(inputs, axis, out);
    if crate::kernels::timing::TIMING_ENABLED {
        let ns = _t0.unwrap().elapsed().as_nanos() as u64;
        crate::kernels::timing::CONCAT_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }
    result
}

fn concat_impl<'b, 'a, T: Clone + Copy + std::fmt::Debug>(
    inputs: &[&TensorView<'b, T>],
    axis: i64,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    if inputs.is_empty() {
        return TensorView::empty();
    }
    // Find first non-empty input to establish rank and base out_shape
    let mut first_non_empty = None;
    for (i, inp) in inputs.iter().enumerate() {
        if !inp.data.is_empty() {
            first_non_empty = Some((i, inp));
            break;
        }
    }

    let (_, first_inp) = match first_non_empty {
        Some(x) => x,
        None => return TensorView::empty(),
    };

    let ndim = first_inp.dim();
    let axis = if axis < 0 {
        (ndim as i64 + axis) as usize
    } else {
        axis as usize
    };

    // Calculate final shape and validate
    let mut out_shape = first_inp.shape.to_vec();
    out_shape[axis] = 0;

    for inp in inputs {
        if inp.data.is_empty() {
            continue;
        }
        assert_eq!(inp.dim(), ndim, "Concat: ranks mismatch");
        for d in 0..ndim {
            if d != axis {
                assert_eq!(inp.shape[d], out_shape[d], "Concat: inner dim mismatch");
            }
        }
        out_shape[axis] += inp.shape[axis];
    }

    let out_numel = out_shape.iter().product::<usize>();
    utils::ensure_capacity(out, out_numel);
    unsafe {
        out.set_len(out_numel);
    }
    if out_numel == 0 {
        return TensorView::from_slice(out, out_shape);
    }

    let outer_dim: usize = out_shape.iter().take(axis).product();
    let inner_dim: usize = out_shape.iter().skip(axis + 1).product();
    let out_ptr = out.as_mut_ptr();
    let mut current_out_offset = 0;

    // Direct copy without allocating offset vectors
    for outer_i in 0..outer_dim {
        for inp in inputs {
            if inp.data.is_empty() {
                continue;
            }
            let axis_len = inp.shape[axis];
            let copy_len = axis_len * inner_dim;
            let src_offset = outer_i * copy_len;
            let inp_ptr = inp.data.as_ptr();

            unsafe {
                std::ptr::copy_nonoverlapping(
                    inp_ptr.add(src_offset),
                    out_ptr.add(current_out_offset),
                    copy_len,
                );
            }
            current_out_offset += copy_len;
        }
    }
    TensorView::from_slice(out, out_shape)
}
pub fn slice<'b, 'a, T: Clone + Copy + std::fmt::Debug>(
    input: &TensorView<'b, T>,
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    // Fast path: simple contiguous slice along first dimension
    // This handles the most common case: slicing rows of a 2D tensor
    if !axes.is_empty() && axes.len() == 1 && steps.is_empty() {
        let axis = if axes[0] < 0 {
            (input.dim() as i64 + axes[0]) as usize
        } else {
            axes[0] as usize
        };

        if axis == 0 && starts.len() == 1 && ends.len() == 1 {
            let dim_size = input.shape[0] as i64;
            let start = if starts[0] < 0 {
                (starts[0] + dim_size).max(0) as usize
            } else {
                starts[0].min(dim_size).max(0) as usize
            };
            let end = if ends[0] < 0 {
                (ends[0] + dim_size).max(0) as usize
            } else if ends[0] > 2_000_000_000 {
                dim_size as usize
            } else {
                ends[0].min(dim_size).max(0) as usize
            };

            if end > start {
                let stride: usize = input.shape[1..].iter().product();
                let start_offset = start * stride;
                let end_offset = end * stride;

                utils::ensure_capacity(out, end_offset - start_offset);
                out.copy_from_slice(&input.data[start_offset..end_offset]);

                let mut out_shape = input.shape.to_vec();
                out_shape[0] = end - start;
                return TensorView::from_slice(out, out_shape);
            }
        }
    }

    // Standard path: complex multi-dimensional slicing
    let ndim = input.dim();
    let num_ops = starts.len();
    let mut actual_starts = vec![0isize; ndim];
    let mut actual_ends = vec![0isize; ndim];
    let mut actual_steps = vec![1isize; ndim];
    for i in 0..ndim {
        actual_starts[i] = 0;
        actual_ends[i] = input.shape[i] as isize;
        actual_steps[i] = 1;
    }
    for i in 0..num_ops {
        let axis = if axes.is_empty() {
            i
        } else {
            let ax = axes[i];
            if ax < 0 {
                (ndim as i64 + ax) as usize
            } else {
                ax as usize
            }
        };
        let dim_size = input.shape[axis] as isize;
        let step = if i < steps.len() {
            steps[i] as isize
        } else {
            1
        };
        // Handle sentinel values (i64::MIN, i64::MAX) on the original i64
        // before casting to isize. On wasm32 (isize = 32-bit), casting
        // directly would truncate and break sentinel detection.
        let start_i64 = starts[i];
        let end_i64 = ends[i];

        // Detect sentinels BEFORE clamping. ONNX uses i64::MAX to mean
        // "to the end" (positive step) and i64::MIN to mean "to the
        // very beginning" (negative step).
        let end_is_max_sentinel = end_i64 > i64::MAX / 2;
        let end_is_min_sentinel = end_i64 < i64::MIN / 2;

        let start = if start_i64 > dim_size as i64 {
            dim_size
        } else if start_i64 < -(dim_size as i64) {
            -dim_size
        } else {
            start_i64 as isize
        };
        let end = if end_is_max_sentinel {
            dim_size
        } else if end_is_min_sentinel {
            -dim_size
        } else if end_i64 > dim_size as i64 {
            dim_size
        } else if end_i64 < -(dim_size as i64) {
            -dim_size
        } else {
            end_i64 as isize
        };
        let norm_start = if start < 0 { start + dim_size } else { start };
        let norm_end = if end_is_max_sentinel {
            if step > 0 { dim_size } else { -1 }
        } else if end_is_min_sentinel {
            if step > 0 { 0 } else { -1 }
        } else if end < 0 {
            end + dim_size
        } else {
            end
        };
        let (s, e) = if step > 0 {
            (
                norm_start.max(0).min(dim_size),
                norm_end.max(0).min(dim_size),
            )
        } else {
            (
                norm_start.max(0).min(dim_size - 1),
                norm_end.max(-1).min(dim_size - 1),
            )
        };
        actual_starts[axis] = s;
        actual_ends[axis] = e;
        actual_steps[axis] = step;
    }
    let mut out_shape = vec![0; ndim];
    for i in 0..ndim {
        let start = actual_starts[i];
        let end = actual_ends[i];
        let step = actual_steps[i];
        let count = if step > 0 {
            if start >= end {
                0
            } else {
                (end - start + step - 1) / step
            }
        } else {
            if start <= end {
                0
            } else {
                (start - end + (-step) - 1) / (-step)
            }
        };
        out_shape[i] = count as usize;
    }
    let out_numel = out_shape.iter().product::<usize>();
    utils::ensure_capacity(out, out_numel);

    let in_strides = utils::compute_strides(&input.shape);
    let mut coords = vec![0; ndim];
    let out_slice = out.as_mut_slice();
    for i in 0..out_numel {
        let mut in_off = 0isize;
        for d in 0..ndim {
            let in_idx = actual_starts[d] + (coords[d] as isize) * actual_steps[d];
            in_off += in_idx * (in_strides[d] as isize);
        }
        out_slice[i] = input.data[in_off as usize];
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
pub fn pad<'b, 'a, T: Clone + Copy + std::fmt::Debug>(
    input: &TensorView<'b, T>,
    pads: &[i64],
    constant_value: Option<&TensorView<'b, T>>,
    mode: &str,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    // Safely convert i64 → usize, clamping negatives to 0
    let raw_p: Vec<usize> = pads
        .iter()
        .map(|&x| if x < 0 { 0usize } else { x as usize })
        .collect();
    let rank = input.shape.len();
    // If pads is shorter than rank*2, it covers fewer dims.
    // ONNX pads layout: [begin_0..begin_n, end_0..end_n].
    // Zero-pad for the leading (batch/channel) dimensions.
    let p = if raw_p.len() < rank * 2 {
        let half = raw_p.len() / 2;
        let missing = rank - half;
        let mut full = vec![0usize; rank * 2];
        // Copy begins into positions [missing..rank]
        for i in 0..half {
            full[missing + i] = raw_p[i];
        }
        // Copy ends into positions [rank+missing..rank*2]
        for i in 0..half {
            full[rank + missing + i] = raw_p[half + i];
        }
        full
    } else {
        raw_p
    };
    let mut new_shape = input.shape.to_vec();
    for i in 0..rank {
        new_shape[i] += p[i] + p[i + rank];
    }
    let total = new_shape.iter().product::<usize>();
    utils::ensure_capacity(out, total);
    unsafe {
        out.set_len(total);
    }
    // For constant mode: use provided constant_value or default to 0 (per ONNX spec)
    let fill_val: T = if let Some(cv) = constant_value {
        if !cv.data.is_empty() {
            cv.data[0]
        } else {
            // ONNX default constant value is 0
            unsafe { std::mem::zeroed() }
        }
    } else {
        // ONNX default constant value is 0
        unsafe { std::mem::zeroed() }
    };

    // First copy input data into correct position, then handle padding
    out.fill(fill_val);
    // Copy input data into the center
    if rank == 1 {
        let start = p[0];
        out[start..start + input.shape[0]].copy_from_slice(&input.data);
    } else if rank == 2 {
        for i in 0..input.shape[0] {
            let dst_row = i + p[0];
            let dst_start = dst_row * new_shape[1] + p[1];
            let src_start = i * input.shape[1];
            out[dst_start..dst_start + input.shape[1]]
                .copy_from_slice(&input.data[src_start..src_start + input.shape[1]]);
        }
    } else if rank == 3 {
        for i in 0..input.shape[0] {
            for j in 0..input.shape[1] {
                let dst_row = i + p[0];
                let dst_col = j + p[1];
                let dst_start = (dst_row * new_shape[1] + dst_col) * new_shape[2] + p[2];
                let src_start = (i * input.shape[1] + j) * input.shape[2];
                let copy_len = input.shape[2];
                out[dst_start..dst_start + copy_len]
                    .copy_from_slice(&input.data[src_start..src_start + copy_len]);
            }
        }
    } else if rank == 4 {
        for n in 0..input.shape[0] {
            for c in 0..input.shape[1] {
                for h in 0..input.shape[2] {
                    let dst_n = n + p[0];
                    let dst_c = c + p[1];
                    let dst_h = h + p[2];
                    let dst_start = (((dst_n * new_shape[1] + dst_c) * new_shape[2] + dst_h)
                        * new_shape[3])
                        + p[3];
                    let src_start =
                        ((n * input.shape[1] + c) * input.shape[2] + h) * input.shape[3];
                    let copy_len = input.shape[3];
                    out[dst_start..dst_start + copy_len]
                        .copy_from_slice(&input.data[src_start..src_start + copy_len]);
                }
            }
        }
    } else {
        panic!("Pad: Rank {} not fully implemented", rank);
    }
    // For edge mode, replicate edge values into padding regions
    if mode == "edge" {
        pad_edge_inplace(out, &input.shape, &new_shape, &p, rank);
    } else if mode == "reflect" {
        pad_reflect_inplace(out, &input.shape, &new_shape, &p, rank);
    }
    TensorView::from_slice(out, new_shape)
}

/// Fill padding regions with edge (nearest) values for "edge" mode.
/// `out` already has the input data copied into the center region.
fn pad_edge_inplace<T: Clone + Copy>(
    out: &mut [T],
    input_shape: &[usize],
    new_shape: &[usize],
    p: &[usize],
    rank: usize,
) {
    // General n-dimensional edge padding via coordinate mapping
    let total: usize = new_shape.iter().product();
    let strides = utils::compute_strides(new_shape);

    // For each output element, clamp coordinates to the input range
    // to find the nearest edge value
    let mut coords = vec![0usize; rank];
    for idx in 0..total {
        // Check if this position is in the center (already filled)
        let mut in_center = true;
        for d in 0..rank {
            if coords[d] < p[d] || coords[d] >= p[d] + input_shape[d] {
                in_center = false;
                break;
            }
        }
        if !in_center {
            // Clamp coordinates to input region and read that value
            let mut src_idx = 0;
            for d in 0..rank {
                let clamped = if coords[d] < p[d] {
                    p[d]
                } else if coords[d] >= p[d] + input_shape[d] {
                    p[d] + input_shape[d] - 1
                } else {
                    coords[d]
                };
                src_idx += clamped * strides[d];
            }
            out[idx] = out[src_idx];
        }
        // Advance coordinates
        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < new_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
}

fn pad_reflect_inplace<T: Clone + Copy>(
    out: &mut [T],
    input_shape: &[usize],
    new_shape: &[usize],
    p: &[usize],
    rank: usize,
) {
    let total: usize = new_shape.iter().product();
    let strides = utils::compute_strides(new_shape);
    let mut coords = vec![0usize; rank];
    for idx in 0..total {
        let mut in_center = true;
        for d in 0..rank {
            if coords[d] < p[d] || coords[d] >= p[d] + input_shape[d] {
                in_center = false;
                break;
            }
        }
        if !in_center {
            let mut src_idx = 0;
            for d in 0..rank {
                let c = coords[d];
                let pad_begin = p[d];
                let pad_end = p[d] + input_shape[d];
                let reflected = if c < pad_begin {
                    pad_begin + (pad_begin - c)
                } else if c >= pad_end {
                    let past = c - pad_end;
                    pad_end - 1 - past
                } else {
                    c
                };
                src_idx += reflected * strides[d];
            }
            out[idx] = out[src_idx];
        }
        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < new_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
}

pub fn gather<'b, 'a, T, I>(
    data: &TensorView<'b, T>,
    indices: &TensorView<'b, I>,
    axis: i64,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T>
where
    T: Copy + std::fmt::Debug,
    I: crate::kernels::utils::AsI64 + Copy + std::fmt::Debug,
{
    let axis = if axis < 0 {
        (data.dim() as i64 + axis) as usize
    } else {
        axis as usize
    };
    let mut out_shape = Vec::new();
    for i in 0..axis {
        out_shape.push(data.shape[i]);
    }
    out_shape.extend_from_slice(&indices.shape);
    for i in (axis + 1)..data.dim() {
        out_shape.push(data.shape[i]);
    }
    let out_numel = out_shape.iter().product::<usize>();
    utils::ensure_capacity(out, out_numel);
    unsafe {
        out.set_len(out_numel);
    }
    let outer_dim: usize = data.shape[..axis].iter().product();
    let axis_dim = data.shape[axis];
    let inner_dim: usize = data.shape[axis + 1..].iter().product();
    let indices_len = indices.data.len();
    let mut out_idx = 0;

    for o in 0..outer_dim {
        for idx_i in 0..indices_len {
            unsafe {
                let mut idx_val = indices.data[idx_i].as_i64();
                if idx_val < 0 {
                    idx_val += axis_dim as i64;
                }
                let idx_val = idx_val as usize;
                let src_offset = o * axis_dim * inner_dim + idx_val * inner_dim;
                for k in 0..inner_dim {
                    *out.as_mut_ptr().add(out_idx + k) = data.data[src_offset + k];
                }
                out_idx += inner_dim;
            }
        }
    }
    TensorView::from_slice(out, out_shape)
}
pub fn cast<'a>(input: &TensorView<'a>, _to: i64) -> TensorView<'a> {
    input.clone()
}
pub fn transpose<'b, 'a, T: Clone + Copy + std::fmt::Debug + 'static>(
    input: &TensorView<'b, T>,
    perm: &[i64],
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let result = transpose_inner(input, perm, out);
    result
}
fn transpose_inner<'b, 'a, T: Clone + Copy + std::fmt::Debug + 'static>(
    input: &TensorView<'b, T>,
    perm: &[i64],
    out: &'a mut Vec<T>,
) -> TensorView<'a, T> {
    let ndim = input.dim();
    let mut perm_vec: Vec<usize> = if perm.is_empty() {
        (0..ndim).rev().collect()
    } else {
        let mut p: Vec<usize> = perm.iter().map(|&x| x as usize).collect();
        while p.len() < ndim {
            let next = p.len();
            p.push(next);
        }
        p
    };
    perm_vec.truncate(ndim);

    let input_shape = input.shape.to_vec();
    let input_data: &[T] = input.data.as_ref();

    let mut out_shape = vec![0; ndim];
    for (i, &p) in perm_vec.iter().enumerate() {
        if p >= input_shape.len() {
            eprintln!(
                "DEBUG transpose: perm={:?} input_shape={:?} ndim={}",
                perm_vec, input_shape, ndim
            );
            panic!(
                "transpose: perm[{}]={} but input has {} dims (shape={:?})",
                i,
                p,
                input_shape.len(),
                input_shape
            );
        }
        out_shape[i] = input_shape[p];
    }
    let out_numel = input.data.len();
    utils::ensure_capacity(out, out_numel);
    unsafe {
        out.set_len(out_numel);
    }

    // Fast path: perm [0,2,1,3] for 4D tensors — copy contiguous blocks
    // [B, A, C, D] -> [B, C, A, D] — inner dim D is contiguous
    if ndim == 4 && perm_vec == [0, 2, 1, 3] {
        let (b, a, c, d) = (
            input_shape[0],
            input_shape[1],
            input_shape[2],
            input_shape[3],
        );
        let out_slice = out.as_mut_slice();
        for bi in 0..b {
            for ci in 0..c {
                for ai in 0..a {
                    let src_off = ((bi * a + ai) * c + ci) * d;
                    let dst_off = ((bi * c + ci) * a + ai) * d;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            input_data.as_ptr().add(src_off),
                            out_slice.as_mut_ptr().add(dst_off),
                            d,
                        );
                    }
                }
            }
        }
        return TensorView::from_slice(out, out_shape);
    }

    // Fast path: perm [0,2,3,1] for 4D tensors
    // [B, A, C, D] -> [B, C, D, A]
    if ndim == 4 && perm_vec == [0, 2, 3, 1] {
        let (b, a, c, d) = (
            input_shape[0],
            input_shape[1],
            input_shape[2],
            input_shape[3],
        );

        // Fast NEON path for f32: 4×4 block transpose on (A, C*D) matrix within each batch
        #[cfg(target_arch = "aarch64")]
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            let cd = c * d;
            let in_ptr = input_data.as_ptr() as *const f32;
            let out_ptr = out.as_mut_ptr() as *mut f32;
            let a4 = a / 4 * 4;
            let cd4 = cd / 4 * 4;

            for bi in 0..b {
                let base_in = bi * a * cd;
                let base_out = bi * cd * a;
                unsafe {
                    // 4×4 block transpose core
                    for ai in (0..a4).step_by(4) {
                        for cdi in (0..cd4).step_by(4) {
                            let r0 = vld1q_f32(in_ptr.add(base_in + ai * cd + cdi));
                            let r1 = vld1q_f32(in_ptr.add(base_in + (ai + 1) * cd + cdi));
                            let r2 = vld1q_f32(in_ptr.add(base_in + (ai + 2) * cd + cdi));
                            let r3 = vld1q_f32(in_ptr.add(base_in + (ai + 3) * cd + cdi));
                            let (t0, t1, t2, t3) = transpose_4x4_f32_neon(r0, r1, r2, r3);
                            vst1q_f32(out_ptr.add(base_out + cdi * a + ai), t0);
                            vst1q_f32(out_ptr.add(base_out + (cdi + 1) * a + ai), t1);
                            vst1q_f32(out_ptr.add(base_out + (cdi + 2) * a + ai), t2);
                            vst1q_f32(out_ptr.add(base_out + (cdi + 3) * a + ai), t3);
                        }
                        // Remainder columns
                        for cdi in cd4..cd {
                            for ai2 in ai..ai + 4 {
                                *out_ptr.add(base_out + cdi * a + ai2) =
                                    *in_ptr.add(base_in + ai2 * cd + cdi);
                            }
                        }
                    }
                    // Remainder rows
                    for ai in a4..a {
                        for cdi in 0..cd {
                            *out_ptr.add(base_out + cdi * a + ai) =
                                *in_ptr.add(base_in + ai * cd + cdi);
                        }
                    }
                }
            }
            return TensorView::from_slice(out, out_shape);
        }

        // AVX2 path for f32: 8×8 block transpose on (A, C*D) matrix
        #[cfg(target_arch = "x86_64")]
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            let cd = c * d;
            let in_ptr = input_data.as_ptr() as *const f32;
            let out_ptr = out.as_mut_ptr() as *mut f32;
            let a8 = a / 8 * 8;
            let cd8 = cd / 8 * 8;

            for bi in 0..b {
                let base_in = bi * a * cd;
                let base_out = bi * cd * a;
                unsafe {
                    for ai in (0..a8).step_by(8) {
                        for cdi in (0..cd8).step_by(8) {
                            transpose_8x8_f32_avx2(
                                in_ptr.add(base_in + ai * cd + cdi),
                                cd,
                                out_ptr.add(base_out + cdi * a + ai),
                                a,
                            );
                        }
                        for cdi in cd8..cd {
                            for ai2 in ai..ai + 8 {
                                *out_ptr.add(base_out + cdi * a + ai2) =
                                    *in_ptr.add(base_in + ai2 * cd + cdi);
                            }
                        }
                    }
                    for ai in a8..a {
                        for cdi in 0..cd {
                            *out_ptr.add(base_out + cdi * a + ai) =
                                *in_ptr.add(base_in + ai * cd + cdi);
                        }
                    }
                }
            }
            return TensorView::from_slice(out, out_shape);
        }

        // Scalar fallback
        let out_slice = out.as_mut_slice();
        for bi in 0..b {
            for ai in 0..a {
                for ci in 0..c {
                    for di in 0..d {
                        let src_off = ((bi * a + ai) * c + ci) * d + di;
                        let dst_off = ((bi * c + ci) * d + di) * a + ai;
                        unsafe {
                            *out_slice.get_unchecked_mut(dst_off) =
                                *input_data.get_unchecked(src_off);
                        }
                    }
                }
            }
        }
        return TensorView::from_slice(out, out_shape);
    }

    // Fast path: perm [0,2,1] for 3D tensors — 2D transpose within each batch
    // [B, R, C] -> [B, C, R]
    if ndim == 3 && perm_vec == [0, 2, 1] {
        let (b, r, c) = (input_shape[0], input_shape[1], input_shape[2]);

        // Fast NEON path for f32: 4×4 block transpose within each batch
        #[cfg(target_arch = "aarch64")]
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            let in_ptr = input_data.as_ptr() as *const f32;
            let out_ptr = out.as_mut_ptr() as *mut f32;
            let r4 = r / 4 * 4;
            let c4 = c / 4 * 4;

            for bi in 0..b {
                let base_in = bi * r * c;
                let base_out = bi * c * r;
                unsafe {
                    for ri in (0..r4).step_by(4) {
                        for ci in (0..c4).step_by(4) {
                            let r0 = vld1q_f32(in_ptr.add(base_in + ri * c + ci));
                            let r1 = vld1q_f32(in_ptr.add(base_in + (ri + 1) * c + ci));
                            let r2 = vld1q_f32(in_ptr.add(base_in + (ri + 2) * c + ci));
                            let r3 = vld1q_f32(in_ptr.add(base_in + (ri + 3) * c + ci));
                            let (t0, t1, t2, t3) = transpose_4x4_f32_neon(r0, r1, r2, r3);
                            vst1q_f32(out_ptr.add(base_out + ci * r + ri), t0);
                            vst1q_f32(out_ptr.add(base_out + (ci + 1) * r + ri), t1);
                            vst1q_f32(out_ptr.add(base_out + (ci + 2) * r + ri), t2);
                            vst1q_f32(out_ptr.add(base_out + (ci + 3) * r + ri), t3);
                        }
                        // Remainder columns
                        for ci in c4..c {
                            for ri2 in ri..ri + 4 {
                                *out_ptr.add(base_out + ci * r + ri2) =
                                    *in_ptr.add(base_in + ri2 * c + ci);
                            }
                        }
                    }
                    // Remainder rows
                    for ri in r4..r {
                        for ci in 0..c {
                            *out_ptr.add(base_out + ci * r + ri) =
                                *in_ptr.add(base_in + ri * c + ci);
                        }
                    }
                }
            }
            return TensorView::from_slice(out, out_shape);
        }

        // Fast AVX2 path for f32: 8×8 block transpose within each batch
        #[cfg(target_arch = "x86_64")]
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            let in_ptr = input_data.as_ptr() as *const f32;
            let out_ptr = out.as_mut_ptr() as *mut f32;
            let r8 = r / 8 * 8;
            let c8 = c / 8 * 8;

            for bi in 0..b {
                let base_in = bi * r * c;
                let base_out = bi * c * r;
                unsafe {
                    for ri in (0..r8).step_by(8) {
                        for ci in (0..c8).step_by(8) {
                            transpose_8x8_f32_avx2(
                                in_ptr.add(base_in + ri * c + ci),
                                c,
                                out_ptr.add(base_out + ci * r + ri),
                                r,
                            );
                        }
                        // Remainder columns (< 8)
                        for ci in c8..c {
                            for ri2 in ri..ri + 8 {
                                *out_ptr.add(base_out + ci * r + ri2) =
                                    *in_ptr.add(base_in + ri2 * c + ci);
                            }
                        }
                    }
                    // Remainder rows (< 8)
                    for ri in r8..r {
                        for ci in 0..c {
                            *out_ptr.add(base_out + ci * r + ri) =
                                *in_ptr.add(base_in + ri * c + ci);
                        }
                    }
                }
            }
            return TensorView::from_slice(out, out_shape);
        }

        // Scalar fallback for non-SIMD or non-f32
        let out_slice = out.as_mut_slice();
        for bi in 0..b {
            let base_in = bi * r * c;
            let base_out = bi * c * r;
            for ri in 0..r {
                for ci in 0..c {
                    unsafe {
                        *out_slice.get_unchecked_mut(base_out + ci * r + ri) =
                            *input_data.get_unchecked(base_in + ri * c + ci);
                    }
                }
            }
        }
        return TensorView::from_slice(out, out_shape);
    }

    // Fast path: perm [1, 0] for 2D tensors — simple matrix transpose
    if ndim == 2 && perm_vec == [1, 0] {
        let (r, c) = (input_shape[0], input_shape[1]);
        let out_slice = out.as_mut_slice();

        #[cfg(target_arch = "aarch64")]
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            // NEON-optimized 4x4 block transpose for f32
            let r4 = r / 4 * 4;
            let c4 = c / 4 * 4;
            let in_ptr = input_data.as_ptr() as *const f32;
            let out_ptr = out_slice.as_mut_ptr() as *mut f32;

            unsafe {
                for ri in (0..r4).step_by(4) {
                    for ci in (0..c4).step_by(4) {
                        // Load 4x4 block
                        let row0 = vld1q_f32(in_ptr.add(ri * c + ci));
                        let row1 = vld1q_f32(in_ptr.add((ri + 1) * c + ci));
                        let row2 = vld1q_f32(in_ptr.add((ri + 2) * c + ci));
                        let row3 = vld1q_f32(in_ptr.add((ri + 3) * c + ci));

                        // Transpose 4x4
                        let (t0, t1, t2, t3) = transpose_4x4_f32_neon(row0, row1, row2, row3);

                        // Store transposed (note: output is [c, r] so stride is r)
                        vst1q_f32(out_ptr.add(ci * r + ri), t0);
                        vst1q_f32(out_ptr.add((ci + 1) * r + ri), t1);
                        vst1q_f32(out_ptr.add((ci + 2) * r + ri), t2);
                        vst1q_f32(out_ptr.add((ci + 3) * r + ri), t3);
                    }

                    // Handle remaining columns
                    for ci in c4..c {
                        for ri2 in ri..ri + 4 {
                            *out_slice.get_unchecked_mut(ci * r + ri2) =
                                *input_data.get_unchecked(ri2 * c + ci);
                        }
                    }
                }

                // Handle remaining rows
                for ri in r4..r {
                    for ci in 0..c {
                        *out_slice.get_unchecked_mut(ci * r + ri) =
                            *input_data.get_unchecked(ri * c + ci);
                    }
                }
            }
            return TensorView::from_slice(out, out_shape);
        }

        // AVX2-optimized 8×8 block transpose for f32
        #[cfg(target_arch = "x86_64")]
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            let r8 = r / 8 * 8;
            let c8 = c / 8 * 8;
            let in_ptr = input_data.as_ptr() as *const f32;
            let out_ptr = out_slice.as_mut_ptr() as *mut f32;

            unsafe {
                for ri in (0..r8).step_by(8) {
                    for ci in (0..c8).step_by(8) {
                        transpose_8x8_f32_avx2(
                            in_ptr.add(ri * c + ci),
                            c,
                            out_ptr.add(ci * r + ri),
                            r,
                        );
                    }
                    // Remainder columns
                    for ci in c8..c {
                        for ri2 in ri..ri + 8 {
                            *out_slice.get_unchecked_mut(ci * r + ri2) =
                                *input_data.get_unchecked(ri2 * c + ci);
                        }
                    }
                }
                // Remainder rows
                for ri in r8..r {
                    for ci in 0..c {
                        *out_slice.get_unchecked_mut(ci * r + ri) =
                            *input_data.get_unchecked(ri * c + ci);
                    }
                }
            }
            return TensorView::from_slice(out, out_shape);
        }

        // Non-SIMD fallback (generic)
        for ri in 0..r {
            for ci in 0..c {
                unsafe {
                    *out_slice.get_unchecked_mut(ci * r + ri) =
                        *input_data.get_unchecked(ri * c + ci);
                }
            }
        }
        return TensorView::from_slice(out, out_shape);
    }

    // Generic fallback
    let in_strides = utils::compute_strides(&input_shape);
    let mut virtual_strides = vec![0; ndim];
    for i in 0..ndim {
        if perm_vec[i] >= in_strides.len() {
            panic!(
                "transpose: perm[{}]={} but input has {} dims (shape={:?})",
                i,
                perm_vec[i],
                in_strides.len(),
                input_shape
            );
        }
        virtual_strides[i] = in_strides[perm_vec[i]];
    }
    let mut coords = vec![0; ndim];
    let out_slice = out.as_mut_slice();
    let mut in_off = 0;
    for i in 0..out_numel {
        unsafe {
            *out_slice.get_unchecked_mut(i) = *input_data.get_unchecked(in_off);
        }
        for d in (0..ndim).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                in_off += virtual_strides[d];
                break;
            } else {
                in_off -= (coords[d] - 1) * virtual_strides[d];
                coords[d] = 0;
            }
        }
    }
    TensorView::from_slice(out, out_shape)
}
pub fn to_i64_vec<T: crate::kernels::utils::AsI64 + Copy + std::fmt::Debug>(
    input: &TensorView<T>,
) -> Vec<i64> {
    let mut out = Vec::with_capacity(input.data.len());
    for &val in input.data.iter() {
        out.push(val.as_i64());
    }
    out
}
pub fn split<'a, T: Clone + Copy + std::fmt::Debug>(
    input: &TensorView<'_, T>,
    axis: i64,
    splits: &[i64],
    outputs: &'a mut [Vec<T>],
) -> Vec<TensorView<'a, T>> {
    let ndim = input.dim();
    let axis = if axis < 0 {
        (ndim as i64 + axis) as usize
    } else {
        axis as usize
    };
    assert!(axis < ndim, "Split: axis out of bounds (axis={}, ndim={}, shape={:?})", axis, ndim, &*input.shape);
    let num_splits = splits.len();
    assert_eq!(
        outputs.len(),
        num_splits,
        "Split: output buffers count mismatch"
    );
    let total: i64 = splits.iter().sum();
    assert_eq!(
        total, input.shape[axis] as i64,
        "Split: splits sum mismatch"
    );
    let outer_dim: usize = input.shape[..axis].iter().product();
    let inner_dim: usize = input.shape[axis + 1..].iter().product();
    let mut results = Vec::with_capacity(num_splits);
    let mut axis_offset = 0;
    for (i, &split_size) in splits.iter().enumerate() {
        let split_size = split_size as usize;
        let mut out_shape = input.shape.to_vec();
        out_shape[axis] = split_size;
        let out_numel = out_shape.iter().product::<usize>();
        utils::ensure_capacity(&mut outputs[i], out_numel);
        for outer_idx in 0..outer_dim {
            let src_offset = outer_idx * input.shape[axis] * inner_dim + axis_offset * inner_dim;
            let dst_offset = outer_idx * split_size * inner_dim;
            let copy_len = split_size * inner_dim;
            let out_slice = &mut outputs[i][dst_offset..dst_offset + copy_len];
            out_slice.copy_from_slice(&input.data[src_offset..src_offset + copy_len]);
        }
        axis_offset += split_size;
    }
    for (i, &split_size) in splits.iter().enumerate() {
        let mut out_shape = input.shape.to_vec();
        out_shape[axis] = split_size as usize;
        results.push(TensorView::from_slice(&outputs[i], out_shape));
    }
    results
}

/// Split a tensor into multiple owned tensors along an axis.
/// This is a convenience function that returns owned TensorViews directly,
/// avoiding the need for cloning when using the output buffers pattern.
///
/// # Arguments
/// * `input` - Input tensor to split
/// * `axis` - Axis along which to split (negative values index from the end)
/// * `splits` - Sizes of each split output
///
/// # Returns
/// Vector of owned TensorViews, one for each split
pub fn split_owned<T: Clone + Copy + std::fmt::Debug>(
    input: &TensorView<'_, T>,
    axis: i64,
    splits: &[i64],
) -> Vec<TensorView<'static, T>> {
    let _t0 = if crate::kernels::timing::TIMING_ENABLED {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let ndim = input.dim();
    let axis = if axis < 0 {
        (ndim as i64 + axis) as usize
    } else {
        axis as usize
    };
    assert!(axis < ndim, "Split: axis out of bounds (axis={}, ndim={}, shape={:?})", axis, ndim, &*input.shape);

    let num_splits = splits.len();
    // An all-zero `splits` (no `split` input or attribute in the graph) means
    // ONNX's default: divide the axis evenly among the outputs, the first
    // `axis_len % num_splits` ones getting an extra element.
    let splits: Vec<i64> = if num_splits > 0 && splits.iter().all(|&s| s == 0) {
        let axis_len = input.shape[axis] as i64;
        let base = axis_len / num_splits as i64;
        let extra = axis_len % num_splits as i64;
        (0..num_splits)
            .map(|i| base + if (i as i64) < extra { 1 } else { 0 })
            .collect()
    } else {
        splits.to_vec()
    };
    let total: i64 = splits.iter().sum();
    assert_eq!(
        total, input.shape[axis] as i64,
        "Split: splits sum mismatch"
    );

    let outer_dim: usize = input.shape[..axis].iter().product();
    let inner_dim: usize = input.shape[axis + 1..].iter().product();

    let mut results = Vec::with_capacity(num_splits);
    let mut axis_offset = 0;

    for &split_size in splits.iter() {
        let split_size = split_size as usize;
        let mut out_shape = input.shape.to_vec();
        out_shape[axis] = split_size;
        let out_numel = out_shape.iter().product::<usize>();

        // Allocate owned buffer for this split
        let mut buffer = Vec::with_capacity(out_numel);
        unsafe {
            buffer.set_len(out_numel);
        }

        // Copy data from input to this split's buffer
        for outer_idx in 0..outer_dim {
            let src_offset = outer_idx * input.shape[axis] * inner_dim + axis_offset * inner_dim;
            let dst_offset = outer_idx * split_size * inner_dim;
            let copy_len = split_size * inner_dim;
            buffer[dst_offset..dst_offset + copy_len]
                .copy_from_slice(&input.data[src_offset..src_offset + copy_len]);
        }

        // Create owned TensorView
        results.push(TensorView::from_owned(buffer, out_shape));
        axis_offset += split_size;
    }
    if crate::kernels::timing::TIMING_ENABLED {
        let ns = _t0.unwrap().elapsed().as_nanos() as u64;
        crate::kernels::timing::SPLIT_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }
    results
}
/// Element-wise minimum / integer division of two i64 tensors. Same shape
/// takes the direct path; anything else broadcasts scalars and trailing
/// indices, which covers the duration arithmetic of tiny-voca.
fn i64_binary<'b, 'a>(
    a: &TensorView<'b, i64>,
    b: &TensorView<'b, i64>,
    out: &'a mut Vec<i64>,
    op: fn(i64, i64) -> i64,
) -> TensorView<'a, i64> {
    let len = a.data.len().max(b.data.len());
    utils::ensure_capacity(out, len);
    unsafe {
        out.set_len(len);
    }
    let pick =
        |x: &TensorView<'b, i64>, i: usize| -> i64 {
            if x.data.len() == 1 {
                x.data[0]
            } else {
                x.data[i.min(x.data.len() - 1)]
            }
        };
    let out_slice = out.as_mut_slice();
    for i in 0..len {
        out_slice[i] = op(pick(a, i), pick(b, i));
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: std::borrow::Cow::Owned(a.shape.to_vec()),
    }
}

pub fn min_i64<'b, 'a>(
    a: &TensorView<'b, i64>,
    b: &TensorView<'b, i64>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64> {
    i64_binary(a, b, out, |x, y| x.min(y))
}

/// Integer division where the dividend's codes may arrive as f32 (lele's
/// TopK stores indices in f32 buffers); the divisor is i64.
pub fn div_i64<'b, 'a, C>(
    a: &TensorView<'b, C>,
    b: &TensorView<'b, i64>,
    out: &'a mut Vec<i64>,
) -> TensorView<'a, i64>
where
    C: Clone + Copy + std::fmt::Debug + crate::kernels::utils::AsI64,
{
    let len = a.data.len().max(b.data.len());
    utils::ensure_capacity(out, len);
    unsafe {
        out.set_len(len);
    }
    let pick_a =
        |x: &TensorView<'b, C>, i: usize| -> i64 { x.data[i.min(x.data.len() - 1)].as_i64() };
    let pick_b =
        |x: &TensorView<'b, i64>, i: usize| -> i64 { x.data[i.min(x.data.len() - 1)] };
    let out_slice = out.as_mut_slice();
    for i in 0..len {
        out_slice[i] = pick_a(a, i) / pick_b(b, i);
    }
    TensorView {
        data: Cow::Borrowed(out),
        shape: std::borrow::Cow::Owned(a.shape.to_vec()),
    }
}

pub fn where_op<'b, 'a, T, C>(
    condition: &TensorView<'b, C>,
    x: &TensorView<'b, T>,
    y: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T>
where
    T: Clone + Copy + std::fmt::Debug,
    C: Clone + Copy + std::fmt::Debug + crate::kernels::utils::AsI64,
{
    let result = where_op_inner(condition, x, y, out);
    result
}
fn where_op_inner<'b, 'a, T, C>(
    condition: &TensorView<'b, C>,
    x: &TensorView<'b, T>,
    y: &TensorView<'b, T>,
    out: &'a mut Vec<T>,
) -> TensorView<'a, T>
where
    T: Clone + Copy + std::fmt::Debug,
    C: Clone + Copy + std::fmt::Debug + crate::kernels::utils::AsI64,
{
    let cond_data = &condition.data;
    let x_data = &x.data;
    let y_data = &y.data;

    // Fast path: all same shape — direct elementwise, no coordinates
    if condition.shape == x.shape && x.shape == y.shape {
        let numel = cond_data.len();
        utils::ensure_capacity(out, numel);
        unsafe {
            out.set_len(numel);
        }
        let o = out.as_mut_slice();
        for i in 0..numel {
            unsafe {
                *o.get_unchecked_mut(i) = if cond_data.get_unchecked(i).as_i64() != 0 {
                    *x_data.get_unchecked(i)
                } else {
                    *y_data.get_unchecked(i)
                };
            }
        }
        return TensorView::from_slice(out, condition.shape.to_vec());
    }

    let out_shape = utils::broadcast_shapes(&condition.shape, &x.shape)
        .and_then(|s| utils::broadcast_shapes(&s, &y.shape))
        .unwrap_or_else(|| condition.shape.to_vec());
    let out_numel: usize = out_shape.iter().product();
    let dims = out_shape.len();
    utils::ensure_capacity(out, out_numel);
    unsafe {
        out.set_len(out_numel);
    }
    let o = out.as_mut_slice();

    // Fast path: both x and y are scalars — just fill based on condition
    // This is the attention mask pattern: where(mask, 0.0, -inf)
    if x.data.len() == 1 && y.data.len() == 1 {
        let x_val = x.data[0];
        let y_val = y.data[0];
        let cond_numel = cond_data.len();
        if cond_numel == out_numel {
            for i in 0..out_numel {
                unsafe {
                    *o.get_unchecked_mut(i) = if cond_data.get_unchecked(i).as_i64() != 0 {
                        x_val
                    } else {
                        y_val
                    };
                }
            }
        } else if cond_numel > 0 && out_numel % cond_numel == 0 {
            let repeat = out_numel / cond_numel;
            for r in 0..repeat {
                let base = r * cond_numel;
                for i in 0..cond_numel {
                    unsafe {
                        *o.get_unchecked_mut(base + i) =
                            if cond_data.get_unchecked(i).as_i64() != 0 {
                                x_val
                            } else {
                                y_val
                            };
                    }
                }
            }
        }
        return TensorView::from_slice(out, out_shape);
    }

    // Fast path: scalar x, condition broadcasts, y is full-sized
    // This is the attention mask pattern: where(mask, -inf, attention_scores)
    if x.data.len() == 1 && y.data.len() == out_numel {
        let x_val = x.data[0];
        let cond_numel = cond_data.len();

        if cond_numel == 1 {
            if cond_data[0].as_i64() != 0 {
                for v in o.iter_mut() {
                    *v = x_val;
                }
            } else {
                o.copy_from_slice(y_data);
            }
        } else {
            // Condition repeats over leading dims
            let repeat = out_numel / cond_numel;
            // Copy y first, then overwrite where condition is true
            o.copy_from_slice(y_data);
            for r in 0..repeat {
                let base = r * cond_numel;
                for i in 0..cond_numel {
                    unsafe {
                        if cond_data.get_unchecked(i).as_i64() != 0 {
                            *o.get_unchecked_mut(base + i) = x_val;
                        }
                    }
                }
            }
        }
        return TensorView::from_slice(out, out_shape);
    }

    if x.data.len() == out_numel && y.data.len() == out_numel {
        // Condition broadcasts, x and y are full — use stride-based cond index
        let cond_numel = cond_data.len();
        if cond_numel == 1 {
            // Scalar condition
            if cond_data[0].as_i64() != 0 {
                o.copy_from_slice(x_data);
            } else {
                o.copy_from_slice(y_data);
            }
        } else {
            // Condition is smaller, repeats over leading dims
            // E.g. cond=[T,T], out=[B,H,T,T]
            let repeat = out_numel / cond_numel;
            for r in 0..repeat {
                let base = r * cond_numel;
                for i in 0..cond_numel {
                    unsafe {
                        let idx = base + i;
                        *o.get_unchecked_mut(idx) = if cond_data.get_unchecked(i).as_i64() != 0 {
                            *x_data.get_unchecked(idx)
                        } else {
                            *y_data.get_unchecked(idx)
                        };
                    }
                }
            }
        }
        return TensorView::from_slice(out, out_shape);
    }

    // General broadcast: use coordinate-based indexing (slowest path)

    let mk_strides = |shape: &[usize]| -> Vec<usize> {
        let mut strides = vec![0; dims];
        let mut curr = 1;
        let offset = dims - shape.len();
        for i in (0..shape.len()).rev() {
            if shape[i] != 1 {
                strides[offset + i] = curr;
            }
            curr *= shape[i];
        }
        strides
    };
    let cs = mk_strides(&condition.shape);
    let xs = mk_strides(&x.shape);
    let ys = mk_strides(&y.shape);
    let mut coords = vec![0usize; dims];
    let mut off_c = 0usize;
    let mut off_x = 0usize;
    let mut off_y = 0usize;
    for j in 0..out_numel {
        unsafe {
            *o.get_unchecked_mut(j) = if cond_data.get_unchecked(off_c).as_i64() != 0 {
                *x_data.get_unchecked(off_x)
            } else {
                *y_data.get_unchecked(off_y)
            };
        }
        for d in (0..dims).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                off_c += cs[d];
                off_x += xs[d];
                off_y += ys[d];
                break;
            } else {
                off_c -= (coords[d] - 1) * cs[d];
                off_x -= (coords[d] - 1) * xs[d];
                off_y -= (coords[d] - 1) * ys[d];
                coords[d] = 0;
            }
        }
    }
    TensorView::from_slice(out, out_shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::TensorView;
    #[test]
    fn test_concat() {
        let d1 = vec![1.0, 2.0, 3.0, 4.0];
        let t1 = TensorView::from_slice(&d1, vec![2, 2]);
        let d2 = vec![5.0, 6.0];
        let t2 = TensorView::from_slice(&d2, vec![2, 1]);
        let mut out = Vec::new();
        let res = concat(&[&t1, &t2], 1, &mut out);
        assert_eq!(res.shape, vec![2, 3]);
        assert_eq!(res.data, vec![1.0, 2.0, 5.0, 3.0, 4.0, 6.0]);
    }
}
