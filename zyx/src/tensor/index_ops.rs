// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

use crate::{
    RT, Tensor, ZyxError,
    dtype::DType,
    shape::{Dim, into_axis},
    tensor::Axis,
};
use std::ops::{Mul, Range, RangeFrom, RangeFull, RangeInclusive, RangeTo};

/// Panics on indexing, with a helpful message directing to `.slice(...)`.
impl<I> std::ops::Index<I> for Tensor {
    type Output = Tensor;

    fn index(&self, _index: I) -> &Self::Output {
        panic!(
            "Tensor does not support indexing with `[]` because rust only allows indexing on referece types. \
             Use `.slice(...)` instead, which supports ranges, integers, and tuples. \
             Example: tensor.slice((0..3, -1))"
        );
    }
}

impl Tensor {
    /// Slice the tensor using integers, ranges, or tuples of each.
    /// Negative indices wrap to the end; omitted dimensions are preserved.
    /// Returns a new view tensor of the selected region.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let x = Tensor::randn([3, 4, 5], DType::F32)?;
    /// let a = x.slice(0)?;
    /// let b = x.slice((.., .., -1))?;
    /// # Ok::<(), zyx::ZyxError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if an index is out of bounds, a range is empty,
    /// or the index count exceeds the tensor rank.
    pub fn slice(&self, index: impl IntoIndex) -> Result<Tensor, ZyxError> {
        let shape = self.resolve_shape();
        let rank = shape.len();

        let mut squeeze_axes: Vec<Axis> = Vec::new();
        let index = index.into_index();
        let padding_len = index.len();

        if rank < padding_len {
            return Err(ZyxError::shape_error(format!("Slice with {padding_len} indices, but tensor has rank {rank}").into()));
        }

        //let padding = std::iter::repeat_n((0, 0), rank - padding_len);
        //print!("shape={shape:?}");

        let padding = index
            .zip(shape)
            .enumerate()
            .map(|(axis, (dim_index, dim_size))| match dim_index {
                DimIndex::Range { start, end } => {
                    let s = if start < 0 { (start + dim_size).max(0) } else { start };
                    let s = s.min(dim_size);
                    let e = if end > dim_size {
                        dim_size
                    } else if end < 0 {
                        (end + dim_size).max(0)
                    } else {
                        end
                    };
                    let e = e.min(dim_size).max(0);
                    if e < s {
                        return Err(ZyxError::shape_error(
                            format!("Slice range end {e} is less than start {s} for dimension {axis}").into(),
                        ));
                    }
                    Ok((-s, -(dim_size - e)))
                }
                DimIndex::Index(i) => {
                    squeeze_axes.push(axis as i32);
                    let i = if i < 0 { i + dim_size } else { i };
                    if i < 0 || i >= dim_size {
                        return Err(ZyxError::shape_error(
                            format!("Index {i} out of bounds for dimension {axis} of size {dim_size}").into(),
                        ));
                    }
                    Ok((-i, -(dim_size - i - 1)))
                }
                DimIndex::RangeFull => Ok((0i64, 0i64)),
                DimIndex::RangeFrom { start } => {
                    let s = if start < 0 { (start + dim_size).max(0) } else { start };
                    let s = s.min(dim_size);
                    Ok((-s, 0i64))
                }
                DimIndex::RangeTo { end } => {
                    let e = if end > dim_size {
                        dim_size
                    } else if end < 0 {
                        (end + dim_size).max(0)
                    } else {
                        end
                    };
                    let e = e.min(dim_size).max(0);
                    Ok((0i64, -(dim_size - e)))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;

        //let padding_vec: Vec<(i32, i32)> = padding.into_iter().collect();
        //println!("padding={padding_vec:?}");

        let mut result = self.pad_zeros(padding)?;
        if !squeeze_axes.is_empty() || rank == 0 {
            result = result.squeeze(squeeze_axes);
        }

        Ok(result)
    }

    /// Same as [`Tensor::slice`], but the indices are applied from the last
    /// dimensions instead of the first.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let x = Tensor::randn([3, 4, 5], DType::F32)?;
    /// let y = x.rslice((.., .., -1))?;
    /// # Ok::<(), zyx::ZyxError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the index is invalid for the tensor shape.
    #[allow(clippy::missing_panics_doc)]
    pub fn rslice(&self, index: impl IntoIndex) -> Result<Tensor, ZyxError> {
        let shape = self.resolve_shape();
        let rank = shape.len();
        //print!("shape={shape:?}");

        let mut squeeze_axes: Vec<Axis> = Vec::new();
        let index = index.into_index();
        let padding_len = index.len();

        if padding_len > rank {
            return Err(ZyxError::shape_error(format!("Index length {padding_len} > rank {rank}").into()));
        }

        let padding = index
            .zip(shape.into_iter().rev())
            .enumerate()
            .map(|(axis, (dim_index, dim_size))| match dim_index {
                DimIndex::Range { start, end } => {
                    let s = if start < 0 { (start + dim_size).max(0) } else { start };
                    let s = s.min(dim_size);
                    let e = if end > dim_size {
                        dim_size
                    } else if end < 0 {
                        (end + dim_size).max(0)
                    } else {
                        end
                    };
                    let e = e.min(dim_size).max(0);
                    if e < s {
                        return Err(ZyxError::shape_error(
                            format!("Slice range end {e} is less than start {s} for dimension {axis}").into(),
                        ));
                    }
                    Ok((-s, -(dim_size - e)))
                }
                DimIndex::Index(i) => {
                    squeeze_axes.push(axis as i32);
                    let i = if i < 0 { i + dim_size } else { i };
                    if i < 0 || i >= dim_size {
                        return Err(ZyxError::shape_error(
                            format!("Index {i} out of bounds for dimension {axis} of size {dim_size}").into(),
                        ));
                    }
                    Ok((-i, -(dim_size - i - 1)))
                }
                DimIndex::RangeFull => Ok((0i64, 0i64)),
                DimIndex::RangeFrom { start } => {
                    let s = if start < 0 { (start + dim_size).max(0) } else { start };
                    let s = s.min(dim_size);
                    Ok((-s, 0i64))
                }
                DimIndex::RangeTo { end } => {
                    let e = if end > dim_size {
                        dim_size
                    } else if end < 0 {
                        (end + dim_size).max(0)
                    } else {
                        end
                    };
                    let e = e.min(dim_size).max(0);
                    Ok((0i64, -(dim_size - e)))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;

        let padding = padding.into_iter().chain(std::iter::repeat_n((0i64, 0i64), rank - padding_len));

        let mut padding_vec: Vec<(i64, i64)> = padding.into_iter().collect();
        padding_vec.reverse();
        //println!("padding={padding_vec:?}");

        let mut result = self.pad_zeros(padding_vec)?;
        if !squeeze_axes.is_empty() || rank == 0 {
            result = result.squeeze(squeeze_axes);
        }

        Ok(result)
    }

    /// Returns a 1-D tensor of the diagonal elements of the last two
    /// dimensions (e.g. `[i, i]` of a 2-D `[n, n]` matrix).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let arr = Tensor::from(vec![1, 2, 3, 4, 5, 6, 7, 8, 9]).reshape([3, 3])?;
    /// assert_eq!(arr.diagonal(), [1, 5, 9]);
    /// # Ok::<(), zyx::ZyxError>(())
    /// ```
    #[allow(clippy::missing_panics_doc)]
    #[must_use]
    pub fn diagonal(&self) -> Tensor {
        let n = *self.resolve_shape().last().expect("Shape in invalid state. Internal bug.");
        self.flatten(..)
            .unwrap()
            .rpad_zeros([(0i64, n)])
            .unwrap()
            .reshape([n, n + 1])
            .unwrap()
            .slice((.., 0))
            .unwrap()
            .flatten(..)
            .unwrap()
    }

    /// Extract a contiguous window along `axis`: from index `start` for
    /// `length` elements, padding the omitted region with zeros. `start` and
    /// `length` must be I64 (IDX_T) tensors or integers.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let x = Tensor::from([[1, 2, 3], [4, 5, 6], [7, 8, 9]]);
    /// assert_eq!(x.narrow(0, 0i64, 2i64)?, [[1, 2, 3], [4, 5, 6]]);
    /// assert_eq!(x.narrow(1, 1i64, 2i64)?, [[2, 3], [5, 6], [8, 9]]);
    /// # Ok::<(), zyx::ZyxError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if `start`/`length` are not I64, if `start + length`
    /// exceeds the dim size, or if the bounds cannot be resolved.
    #[allow(clippy::missing_panics_doc)]
    pub fn narrow(&self, axis: Axis, start: impl Into<Tensor>, length: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let rank = self.rank();
        let axis = into_axis(axis, rank as u32)?;
        let start = start.into();
        let length = length.into();
        // Shape inputs must be IDX_T (I64). Other dtypes would get silently
        // cast inside the kernel IR, hiding the caller mistake until it
        // surfaces far away from the cause (e.g. in gws resolution).
        for (what, tid_dtype) in [("start", start.dtype()), ("length", length.dtype())] {
            if tid_dtype != DType::I64 {
                return Err(ZyxError::shape_error(
                    format!("narrow: {what} must be I64 (IDX_T), got {tid_dtype:?} — cast the tensor to I64 at creation").into(),
                ));
            }
        }
        let mut rt = RT.lock();
        // Bounds check when every value resolves now (constants and bound
        // variables). Unresolvable symbolics skip this and defer to realize
        // time, where values bind and ranges validate before launch.
        let dim = rt.shape(self.id).get(axis as usize).copied().and_then(|d| rt.resolve_symbolic(d));
        let st = rt.resolve_symbolic(start.id);
        let ln = rt.resolve_symbolic(length.id);
        if let (Some(dim), Some(st), Some(ln)) = (dim, st, ln) {
            match (dim.as_dim(), st.as_dim(), ln.as_dim()) {
                (Some(dim), Some(st), Some(ln)) => {
                    if st.checked_add(ln).is_none_or(|end| end > dim) {
                        return Err(ZyxError::shape_error(
                            format!("narrow: out of bounds: start {st} + length {ln} exceeds dim {dim} on axis {axis}").into(),
                        ));
                    }
                }
                _ => {
                    return Err(ZyxError::shape_error(
                        format!("narrow: negative bound: dim {dim:?}, start {st:?}, length {ln:?} on axis {axis}").into(),
                    ));
                }
            }
        }
        let id = rt.narrow(self.id, axis, start.id, length.id);
        Ok(Tensor { id })
    }

    /// Gather elements along `axis` using integer `indices`. Negative indices
    /// wrap to the end; out-of-bounds indices read 0. The result has the
    /// shape of `indices`.
    ///
    /// The op is fully optimized by the zyx passes: the one-hot/reduce form it
    /// is initially expressed in is folded into a pure index lookup, so no
    /// one-hot tensor is materialized. Use it for row lookups freely, in eager
    /// mode and inside a `Tape`/`FrozenTape`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let x = Tensor::from(vec![1.0f32; 4]);
    /// let y = x.gather(0, Tensor::from(vec![2i32, 0, 3, 1]))?;
    /// # Ok::<(), zyx::ZyxError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the ranks differ or a non-gather dim of `self`
    /// is smaller than the corresponding dim of `indices`.
    pub fn gather(&self, axis: Axis, indices: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let indices = indices.into();

        let shape = self.resolve_shape();
        let index_shape = indices.resolve_shape();
        let dim = into_axis(axis, shape.len() as u32)? as usize;

        if shape.len() != index_shape.len() {
            return Err(ZyxError::shape_error(
                format!("self.rank({}) != indices.rank({})", shape.len(), index_shape.len()).into(),
            ));
        }

        for (d, (&s, &i)) in shape.iter().zip(index_shape.iter()).enumerate() {
            if d != dim && s < i {
                return Err(ZyxError::shape_error(
                    format!("Shape mismatch at dimension {d}: self.shape[{d}] = {s} < indices.shape[{d}] = {i}").into(),
                ));
            }
        }

        let dim_size = shape[dim];

        let is_negative = indices.cmplt(0)?.cast(indices.dtype());
        let indices = indices + is_negative * dim_size;

        // Follow tinygrad's gather: shrink the non-gather dims to the index
        // shape, transpose the source axis to the end, and select with the
        // one-hot mask before summing that axis.
        let dims: Vec<(Dim, Dim)> = index_shape
            .iter()
            .enumerate()
            .map(|(d, &i)| {
                if d == dim {
                    (Dim::from(0), dim_size)
                } else {
                    (Dim::from(0), i)
                }
            })
            .collect();
        let x = self.shrink(dims)?.unsqueeze(-1)?.transpose(-1, dim as i32)?;
        let one_hot = indices.unsqueeze(-1)?.one_hot_along_dim(dim_size, -1)?;
        let zero = Tensor::from(0).cast(self.dtype());
        one_hot.select(&x, zero)?.sum_dtype([-1], self.dtype())
    }

    /// Copy values from `src` into a copy of `self` along `axis` per `indices`
    /// (torch `scatter` with `reduce=None` semantics). Negative indices wrap
    /// to the end. If several index entries map to the same output position,
    /// the last one in `indices` order wins.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let x = Tensor::zeros([4], DType::F32);
    /// let y = x.scatter(0, Tensor::from(vec![1i32, 1]), Tensor::from(vec![5.0f32, 2.0]))?;
    /// assert_eq!(y.to_vec::<f32>().unwrap(), vec![0.0, 2.0, 0.0, 0.0]);
    /// # Ok::<(), zyx::ZyxError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the `indices`/`src` shapes mismatch, or a
    /// non-scatter dim of `self` is smaller than the corresponding dim.
    pub fn scatter(&self, axis: Axis, indices: impl Into<Tensor>, src: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let indices = indices.into();
        let src = src.into();
        let shape = self.resolve_shape();
        let index_shape = indices.resolve_shape();
        let dim = into_axis(axis, shape.len() as u32)? as usize;
        let dim_size = shape[dim];

        if shape.len() != index_shape.len() {
            return Err(ZyxError::shape_error(
                format!("self.rank({}) != indices.rank({})", shape.len(), index_shape.len()).into(),
            ));
        }

        if index_shape != src.resolve_shape() {
            return Err(ZyxError::shape_error(
                format!("indices shape {:?} != src shape {:?}", index_shape, src.resolve_shape()).into(),
            ));
        }

        for (d, (&s, &i)) in shape.iter().zip(index_shape.iter()).enumerate() {
            if d != dim && s < i {
                return Err(ZyxError::shape_error(
                    format!("Shape mismatch at dimension {d}: self.shape[{d}] = {s} < indices.shape[{d}] = {i}").into(),
                ));
            }
        }

        // No index entries: nothing is replaced.
        if index_shape[dim] == 0 {
            return Ok(self.clone());
        }

        let is_negative = indices.cmplt(0)?.cast(indices.dtype());
        let indices = indices + is_negative.mul(dim_size as i32);

        let mask = indices.unsqueeze(-1)?.one_hot_along_dim(dim_size, -1)?;
        let values = mask.clone().mul(&src.unsqueeze(-1)?);

        let mask = mask.transpose(-1, dim as i32)?;
        let values = values.transpose(-1, dim as i32)?;

        let rank = self.rank() as usize;
        let mut padding = Vec::new();
        for d in (0..=rank).rev() {
            if d == dim || d == rank {
                padding.push((0i64, 0i64));
            } else {
                padding.push((0i64, (shape[d] - index_shape[d])));
            }
        }
        let mask = mask.rpad_zeros(padding.clone())?;
        let values = values.rpad_zeros(padding)?;

        // Last index entry wins: fold the trailing index axis front to back,
        // keeping the later value wherever its mask bit is set. The running
        // OR is `a + b - a * b`, exact for 0/1 in integer arithmetic.
        let ones = vec![1i32; index_shape[dim] as usize];
        let mut masks = mask.split(ones.clone(), -1)?.into_iter();
        let mut vals = values.split(ones, -1)?.into_iter();
        let mut acc_m = masks.next().expect("scatter split produced no mask entries").cast(DType::I32);
        let mut acc_v = vals.next().expect("scatter split produced no value entries");
        for (m, v) in masks.zip(vals) {
            acc_v = m.select(v, acc_v)?;
            let m32 = m.cast(DType::I32);
            acc_m = acc_m.clone() + m32.clone() - acc_m * m32;
        }
        let acc_m = acc_m.squeeze([-1]);
        let acc_v = acc_v.squeeze([-1]).cast(self.dtype());
        // acc_m is 0/1 integer: nonzero test makes the bool select cond.
        acc_m.ne(0)?.select(acc_v, self.clone())
    }

    /// Add values from `src` into a copy of `self` along `axis` per `indices`;
    /// indices mapping to the same output position are summed. Negative
    /// indices wrap to the end.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let x = Tensor::zeros([4], DType::F32);
    /// let y = x.scatter_add(0, Tensor::from(vec![1i32, 1]), Tensor::from(vec![5.0f32, 2.0]))?;
    /// assert_eq!(y.to_vec::<f32>().unwrap(), vec![0.0, 7.0, 0.0, 0.0]);
    /// # Ok::<(), zyx::ZyxError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the `indices`/`src` shapes mismatch, or a
    /// non-scatter dim of `self` is smaller than the corresponding dim.
    pub fn scatter_add(&self, axis: Axis, indices: impl Into<Tensor>, src: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let indices = indices.into();
        let src = src.into();
        let shape = self.resolve_shape();
        let index_shape = indices.resolve_shape();
        let dim = into_axis(axis, shape.len() as u32)? as usize;
        let dim_size = shape[dim];

        if shape.len() != index_shape.len() {
            return Err(ZyxError::shape_error(
                format!("self.rank({}) != indices.rank({})", shape.len(), index_shape.len()).into(),
            ));
        }

        if index_shape != src.resolve_shape() {
            return Err(ZyxError::shape_error(
                format!("indices shape {:?} != src shape {:?}", index_shape, src.resolve_shape()).into(),
            ));
        }

        for (d, (&s, &i)) in shape.iter().zip(index_shape.iter()).enumerate() {
            if d != dim && s < i {
                return Err(ZyxError::shape_error(
                    format!("Shape mismatch at dimension {d}: self.shape[{d}] = {s} < indices.shape[{d}] = {i}").into(),
                ));
            }
        }

        let is_negative = indices.cmplt(0)?.cast(indices.dtype());
        let indices = indices + is_negative.mul(dim_size as i32);

        let one_hot = indices.unsqueeze(-1)?.one_hot_along_dim(dim_size, -1)?;

        let contrib = one_hot.mul(&src.unsqueeze(-1)?);

        let contrib = contrib.transpose(-1, dim as i32)?;

        let rank = self.rank() as usize;
        let mut padding = Vec::new();
        for d in (0..=rank).rev() {
            if d == dim || d == rank {
                padding.push((0i64, 0i64));
            } else {
                padding.push((0i64, (shape[d] - index_shape[d])));
            }
        }
        let contrib = contrib.rpad_zeros(padding)?;

        let result = contrib.sum_dtype([-1], self.dtype())? + self;

        Ok(result)
    }

    /// Multiply values from `src` into a copy of `self` along `axis` per
    /// `indices`; indices mapping to the same output position multiply
    /// repeatedly, positions no index entry maps to keep `self`. Negative
    /// indices wrap to the end.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let x = Tensor::ones([4], DType::F32);
    /// let y = x.scatter_mul(0, Tensor::from(vec![1i32, 1]), Tensor::from(vec![5.0f32, 2.0]))?;
    /// assert_eq!(y.to_vec::<f32>().unwrap(), vec![1.0, 10.0, 1.0, 1.0]);
    /// # Ok::<(), zyx::ZyxError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the `indices`/`src` shapes mismatch, or a
    /// non-scatter dim of `self` is smaller than the corresponding dim.
    pub fn scatter_mul(&self, axis: Axis, indices: impl Into<Tensor>, src: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let indices = indices.into();
        let src = src.into();
        let shape = self.resolve_shape();
        let index_shape = indices.resolve_shape();
        let dim = into_axis(axis, shape.len() as u32)? as usize;
        let dim_size = shape[dim];

        if shape.len() != index_shape.len() {
            return Err(ZyxError::shape_error(
                format!("self.rank({}) != indices.rank({})", shape.len(), index_shape.len()).into(),
            ));
        }

        if index_shape != src.resolve_shape() {
            return Err(ZyxError::shape_error(
                format!("indices shape {:?} != src shape {:?}", index_shape, src.resolve_shape()).into(),
            ));
        }

        for (d, (&s, &i)) in shape.iter().zip(index_shape.iter()).enumerate() {
            if d != dim && s < i {
                return Err(ZyxError::shape_error(
                    format!("Shape mismatch at dimension {d}: self.shape[{d}] = {s} < indices.shape[{d}] = {i}").into(),
                ));
            }
        }

        let is_negative = indices.cmplt(0)?.cast(indices.dtype());
        let indices = indices + is_negative.mul(dim_size as i32);

        let mask = indices.unsqueeze(-1)?.one_hot_along_dim(dim_size, -1)?;

        let src_exp = src.unsqueeze(-1)?;
        let src_shape = src_exp.resolve_shape();
        let values = mask.select(src_exp, Tensor::ones(src_shape, src.dtype()))?;

        let values = values.transpose(-1, dim as i32)?;

        let rank = self.rank() as usize;
        let mut padding = Vec::new();
        for d in (0..=rank).rev() {
            if d == dim || d == rank {
                padding.push((0i64, 0i64));
            } else {
                padding.push((0i64, (shape[d] - index_shape[d])));
            }
        }
        // Pad with the multiplicative identity: zero padding would zero the
        // product. `pad` takes dims in forward order, `rpad_zeros` in reverse.
        let fwd: Vec<(i64, i64)> = padding.into_iter().rev().collect();
        let one = Tensor::from(1i32).cast(src.dtype());
        let values = values.pad(fwd, one)?;

        let result = values.prod_dtype([-1], self.dtype())? * self.clone();

        Ok(result)
    }

    /// Select rows along `dim` at the rows named by `index` (a 1-D integer
    /// tensor). The result has `self`'s shape with `dim` replaced by the number
    /// of indices.
    ///
    /// Fully optimized: delegates to [`Tensor::gather`], whose one-hot/reduce
    /// form the passes fold into a pure index lookup. Use it for embedding /
    /// table lookups freely, in eager mode and inside a `Tape`/`FrozenTape`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let x = Tensor::from(vec![1i32; 6]);
    /// let y = x.index_select(0, Tensor::from(vec![1i32, 3, 5]))?;
    /// # Ok::<(), zyx::ZyxError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if `dim` is out of range or `index` is not 1-D.
    pub fn index_select(&self, dim: Axis, index: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let index = index.into();
        let mut shape = self.resolve_shape();
        let rank = shape.len();
        let dim = into_axis(dim, rank as u32)? as usize;

        shape[dim] = index.resolve_shape()[0];
        let mut view_shape: Vec<Dim> = vec![1; rank];
        view_shape[dim] = index.resolve_shape()[0];
        let index_expanded = index.reshape(view_shape)?.expand(shape)?;

        self.gather(dim as Axis, index_expanded)
    }
}

/// Dim index
#[derive(Clone, Debug)]
pub enum DimIndex {
    /// Single index
    Index(i64),
    /// Range
    Range { start: i64, end: i64 },
    /// Range from
    RangeFrom { start: i64 },
    /// Range to
    RangeTo { end: i64 },
    /// Range full
    RangeFull,
}

/// Into index
pub trait IntoIndex {
    fn into_index(self) -> impl ExactSizeIterator<Item = DimIndex> + DoubleEndedIterator;
}

impl From<i64> for DimIndex {
    fn from(val: i64) -> DimIndex {
        DimIndex::Index(val)
    }
}

impl From<i32> for DimIndex {
    fn from(val: i32) -> DimIndex {
        DimIndex::Index(i64::from(val))
    }
}

impl From<usize> for DimIndex {
    fn from(val: usize) -> DimIndex {
        DimIndex::Index(val as i64)
    }
}

impl From<u64> for DimIndex {
    fn from(val: u64) -> DimIndex {
        DimIndex::Index(val as i64)
    }
}

impl From<Range<i64>> for DimIndex {
    fn from(val: Range<i64>) -> DimIndex {
        DimIndex::Range { start: val.start, end: val.end }
    }
}

impl From<Range<i32>> for DimIndex {
    fn from(val: Range<i32>) -> DimIndex {
        DimIndex::Range { start: i64::from(val.start), end: i64::from(val.end) }
    }
}

impl From<Range<usize>> for DimIndex {
    fn from(val: Range<usize>) -> DimIndex {
        DimIndex::Range { start: val.start as i64, end: val.end as i64 }
    }
}

impl From<Range<u64>> for DimIndex {
    fn from(val: Range<u64>) -> DimIndex {
        DimIndex::Range { start: val.start as i64, end: val.end as i64 }
    }
}

impl From<RangeInclusive<i64>> for DimIndex {
    fn from(val: RangeInclusive<i64>) -> DimIndex {
        DimIndex::Range { start: *val.start(), end: val.end() + 1 }
    }
}

impl From<RangeInclusive<i32>> for DimIndex {
    fn from(val: RangeInclusive<i32>) -> DimIndex {
        DimIndex::Range { start: i64::from(*val.start()), end: i64::from(*val.end()) + 1 }
    }
}

impl From<RangeInclusive<usize>> for DimIndex {
    fn from(val: RangeInclusive<usize>) -> DimIndex {
        DimIndex::Range { start: *val.start() as i64, end: *val.end() as i64 + 1 }
    }
}

impl From<RangeInclusive<u64>> for DimIndex {
    fn from(val: RangeInclusive<u64>) -> DimIndex {
        DimIndex::Range { start: *val.start() as i64, end: *val.end() as i64 + 1 }
    }
}

impl From<RangeFrom<i64>> for DimIndex {
    fn from(val: RangeFrom<i64>) -> DimIndex {
        DimIndex::RangeFrom { start: val.start }
    }
}

impl From<RangeFrom<i32>> for DimIndex {
    fn from(val: RangeFrom<i32>) -> DimIndex {
        DimIndex::RangeFrom { start: i64::from(val.start) }
    }
}

impl From<RangeFrom<usize>> for DimIndex {
    fn from(val: RangeFrom<usize>) -> DimIndex {
        DimIndex::RangeFrom { start: val.start as i64 }
    }
}

impl From<RangeFrom<u64>> for DimIndex {
    fn from(val: RangeFrom<u64>) -> DimIndex {
        DimIndex::RangeFrom { start: val.start as i64 }
    }
}

impl From<RangeTo<i64>> for DimIndex {
    fn from(val: RangeTo<i64>) -> DimIndex {
        DimIndex::RangeTo { end: val.end }
    }
}

impl From<RangeTo<i32>> for DimIndex {
    fn from(val: RangeTo<i32>) -> DimIndex {
        DimIndex::RangeTo { end: i64::from(val.end) }
    }
}

impl From<RangeTo<usize>> for DimIndex {
    fn from(val: RangeTo<usize>) -> DimIndex {
        DimIndex::RangeTo { end: val.end as i64 }
    }
}

impl From<RangeTo<u64>> for DimIndex {
    fn from(val: RangeTo<u64>) -> DimIndex {
        DimIndex::RangeTo { end: val.end as i64 }
    }
}

impl From<Range<Tensor>> for DimIndex {
    fn from(val: Range<Tensor>) -> DimIndex {
        DimIndex::Range { start: val.start.item::<i64>(), end: val.end.item::<i64>() }
    }
}

impl From<RangeInclusive<Tensor>> for DimIndex {
    fn from(val: RangeInclusive<Tensor>) -> DimIndex {
        DimIndex::Range { start: val.start().item::<i64>(), end: val.end().item::<i64>() + 1 }
    }
}

impl From<RangeFrom<Tensor>> for DimIndex {
    fn from(val: RangeFrom<Tensor>) -> DimIndex {
        DimIndex::RangeFrom { start: val.start.item::<i64>() }
    }
}

impl From<RangeTo<Tensor>> for DimIndex {
    fn from(val: RangeTo<Tensor>) -> DimIndex {
        DimIndex::RangeTo { end: val.end.item::<i64>() }
    }
}

impl From<RangeFull> for DimIndex {
    fn from(_val: RangeFull) -> DimIndex {
        DimIndex::RangeFull
    }
}

impl<I: Into<DimIndex>> IntoIndex for I {
    fn into_index(self) -> impl ExactSizeIterator<Item = DimIndex> + DoubleEndedIterator {
        std::iter::once(self.into())
    }
}

impl<I: Into<DimIndex>, const N: usize> IntoIndex for [I; N] {
    fn into_index(self) -> impl ExactSizeIterator<Item = DimIndex> + DoubleEndedIterator {
        self.into_iter().map(Into::into)
    }
}

impl<I: Into<DimIndex> + Clone> IntoIndex for &[I] {
    fn into_index(self) -> impl ExactSizeIterator<Item = DimIndex> + DoubleEndedIterator {
        self.iter().map(|e| e.clone().into())
    }
}

impl<I: Into<DimIndex>> IntoIndex for Vec<I> {
    fn into_index(self) -> impl ExactSizeIterator<Item = DimIndex> + DoubleEndedIterator {
        self.into_iter().map(Into::into)
    }
}

impl<I0: Into<DimIndex>, I1: Into<DimIndex>> IntoIndex for (I0, I1) {
    fn into_index(self) -> impl ExactSizeIterator<Item = DimIndex> + DoubleEndedIterator {
        [self.0.into(), self.1.into()].into_iter()
    }
}

impl<I0: Into<DimIndex>, I1: Into<DimIndex>, I2: Into<DimIndex>> IntoIndex for (I0, I1, I2) {
    fn into_index(self) -> impl ExactSizeIterator<Item = DimIndex> + DoubleEndedIterator {
        [self.0.into(), self.1.into(), self.2.into()].into_iter()
    }
}

impl<I0: Into<DimIndex>, I1: Into<DimIndex>, I2: Into<DimIndex>, I3: Into<DimIndex>> IntoIndex for (I0, I1, I2, I3) {
    fn into_index(self) -> impl ExactSizeIterator<Item = DimIndex> + DoubleEndedIterator {
        [self.0.into(), self.1.into(), self.2.into(), self.3.into()].into_iter()
    }
}

impl<I0: Into<DimIndex>, I1: Into<DimIndex>, I2: Into<DimIndex>, I3: Into<DimIndex>, I4: Into<DimIndex>> IntoIndex
    for (I0, I1, I2, I3, I4)
{
    fn into_index(self) -> impl ExactSizeIterator<Item = DimIndex> + DoubleEndedIterator {
        [self.0.into(), self.1.into(), self.2.into(), self.3.into(), self.4.into()].into_iter()
    }
}

impl<I0: Into<DimIndex>, I1: Into<DimIndex>, I2: Into<DimIndex>, I3: Into<DimIndex>, I4: Into<DimIndex>, I5: Into<DimIndex>>
    IntoIndex for (I0, I1, I2, I3, I4, I5)
{
    fn into_index(self) -> impl ExactSizeIterator<Item = DimIndex> + DoubleEndedIterator {
        [
            self.0.into(),
            self.1.into(),
            self.2.into(),
            self.3.into(),
            self.4.into(),
            self.5.into(),
        ]
        .into_iter()
    }
}

impl<
    I0: Into<DimIndex>,
    I1: Into<DimIndex>,
    I2: Into<DimIndex>,
    I3: Into<DimIndex>,
    I4: Into<DimIndex>,
    I5: Into<DimIndex>,
    I6: Into<DimIndex>,
> IntoIndex for (I0, I1, I2, I3, I4, I5, I6)
{
    fn into_index(self) -> impl ExactSizeIterator<Item = DimIndex> + DoubleEndedIterator {
        [
            self.0.into(),
            self.1.into(),
            self.2.into(),
            self.3.into(),
            self.4.into(),
            self.5.into(),
            self.6.into(),
        ]
        .into_iter()
    }
}

impl<
    I0: Into<DimIndex>,
    I1: Into<DimIndex>,
    I2: Into<DimIndex>,
    I3: Into<DimIndex>,
    I4: Into<DimIndex>,
    I5: Into<DimIndex>,
    I6: Into<DimIndex>,
    I7: Into<DimIndex>,
> IntoIndex for (I0, I1, I2, I3, I4, I5, I6, I7)
{
    fn into_index(self) -> impl ExactSizeIterator<Item = DimIndex> + DoubleEndedIterator {
        [
            self.0.into(),
            self.1.into(),
            self.2.into(),
            self.3.into(),
            self.4.into(),
            self.5.into(),
            self.6.into(),
            self.7.into(),
        ]
        .into_iter()
    }
}
