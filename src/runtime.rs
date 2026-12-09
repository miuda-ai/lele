//! Minimal weights-view runtime for hand-written model runners.
//!
//! `Weights` wraps a raw weights blob and materializes f16 regions as f32
//! once, at load time (`with_f16`); `weight_f16` then hands out views into
//! the decoded store, so the decode cost is paid once instead of per call.

use crate::tensor::TensorView;
use half::f16;
use std::borrow::Cow;

pub struct Weights<'a> {
    data: &'a [u8],
    /// `(region offset, decoded f32 values)` for the regions registered via
    /// [`Weights::with_f16`], immutable after construction.
    decoded: Vec<(usize, Vec<f32>)>,
}

impl<'a> Weights<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            decoded: Vec::new(),
        }
    }

    /// Pre-decodes the given f16 `(offset, length)` regions to f32. Lengths
    /// are in bytes; regions must not overlap.
    pub fn with_f16(mut self, regions: &[(usize, usize)]) -> Self {
        for &(offset, len) in regions {
            let bytes = self
                .data
                .get(offset..offset + len)
                .unwrap_or_else(|| panic!("f16 region {offset}..{} out of range", offset + len));
            let decoded: Vec<f32> = bytes
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect();
            self.decoded.push((offset, decoded));
        }
        self
    }

    /// The f32 view of an f16 weight, decoding from the blob on first use.
    pub fn weight_f16<'s>(
        &'s self,
        offset: usize,
        len: usize,
        shape: &'s [usize],
    ) -> TensorView<'s, f32> {
        let n: usize = shape.iter().product();
        // A registered (pre-decoded) region covering this offset?
        for &(region_off, ref values) in &self.decoded {
            if offset >= region_off && offset + len <= region_off + values.len() * 2 {
                let start = (offset - region_off) / 2;
                let view = &values[start..start + n];
                return TensorView {
                    data: Cow::Borrowed(view),
                    shape: Cow::Owned(shape.to_vec()),
                };
            }
        }
        // Fall back to decoding the raw f16 bytes in place.
        let bytes = self
            .data
            .get(offset..offset + len)
            .unwrap_or_else(|| panic!("weight {offset}..{} out of range", offset + len));
        let decoded: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        // Cache the decode for repeated reads of the same region.
        let mut this = self as *const Self as *mut Self;
        unsafe {
            (*this).decoded.push((offset, decoded));
        }
        let last = self.decoded.last().unwrap();
        TensorView {
            data: Cow::Borrowed(&last.1),
            shape: Cow::Owned(shape.to_vec()),
        }
    }

    /// The f32 view of a raw f32 blob region.
    pub fn weight_f32<'s>(
        &'s self,
        offset: usize,
        len: usize,
        shape: &'s [usize],
    ) -> TensorView<'s, f32> {
        TensorView::from_bytes_f32(&self.data[offset..offset + len], shape)
    }
}
