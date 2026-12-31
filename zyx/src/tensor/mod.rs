// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Tensor
//!
//! Tensors are at the core of all machine learning.

#![allow(clippy::fallible_impl_from)]

use crate::backend::DTypeCapability;
use crate::dtype::{Constant, DType};
use crate::error::ZyxError;
use crate::kernel::{BOp, IDX_T, Op, OpId, UOp};
use crate::runtime::ResolvedDim;
use crate::scalar::{Float, Scalar};
use crate::scalar::{bf16, f8e4m3, f8e5m2, f16};
use crate::shape::{Dim, UAxis, into_axes, into_axis};
use crate::slab::SlabId;
use crate::{DebugMask, RT};
use std::fmt::{Debug, Display};
use std::iter::{once, repeat_n};
use std::ops::{Bound, Mul, Neg, Not, Range, RangeBounds};
use std::path::Path;

#[cfg(feature = "py")]
pub use index_ops::DimIndex;
pub use reduce_ops::Reduction;
mod binary_ops;

mod dequantize;

mod elementwise;
mod index_ops;
mod reduce_ops;

/// Signed axis, when we need negative axes for indexing, reduces and so on...
pub type Axis = i32;

/// Device selector and handle. Re-exported from the backend: `Copy`, names the
/// backend plus the hardware ordinal, resolves to a process-wide global device.
/// The device's memory pool is always derived from the device, never the reverse.
pub use crate::backend::Dev;

/// A tensor represents a multi-dimensional array of values. This is the primary data structure in the library.
///
/// The `Tensor` struct contains an internal identifier (`id`) that uniquely identifies each tensor.
/// Thus tensor is only 4 bytes, but it is reference counted, so it is not Copy. Clones are cheap, but require
/// locking a mutex.
///
/// ## Initialization
///
/// Tensors are initialized using [`Tensor::from`].
/// This works for initialization from arrays, vectors or scalars. Arrays can be nested.
///
/// For initialization from various random distributions, check respective associated methods.
#[cfg_attr(feature = "py", pyo3::pyclass(from_py_object))]
pub struct Tensor {
    pub(super) id: OpId,
}

impl Tensor {
    pub(crate) fn from_id(id: OpId) -> Self {
        Tensor { id }
    }
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        RT.lock().retain(self.id);
        Tensor { id: self.id }
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        let mut rt = match RT.try_lock() {
            Ok(rt) => rt,
            Err(_poisoned) => return, // poisoned.into_inner(),
        };
        rt.release(self.id);
    }
}

impl crate::Module for Tensor {
    fn iter(&self) -> impl Iterator<Item = &Tensor> {
        once(self)
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = &mut Tensor> {
        once(self)
    }

    fn iter_tensors(&self) -> impl Iterator<Item = (String, &Tensor)> {
        once((format!("{}", self.id), self))
    }

    fn iter_tensors_mut(&mut self) -> impl Iterator<Item = (String, &mut Tensor)> {
        once((format!("{}", self.id), self))
    }
}

// Trait to zip tuples of iterators
trait TupleZip: Sized {
    type Item;
    type IntoIter: Iterator<Item = Self::Item>;

    fn zip(self) -> Self::IntoIter;
}

// Implementation for 2-tuples
impl<IA, IB, T> TupleZip for (IA, IB)
where
    IA: IntoIterator<Item = T>,
    IB: IntoIterator<Item = T>,
    T: Copy,
{
    type Item = (T, T);
    type IntoIter = std::iter::Zip<IA::IntoIter, IB::IntoIter>;

    fn zip(self) -> Self::IntoIter {
        self.0.into_iter().zip(self.1)
    }
}

// Implementation for 3-tuples
impl<IA, IB, IC, T> TupleZip for (IA, IB, IC)
where
    IA: IntoIterator<Item = T>,
    IB: IntoIterator<Item = T>,
    IC: IntoIterator<Item = T>,
    T: Copy,
{
    type Item = (T, T, T);
    type IntoIter =
        std::iter::Map<std::iter::Zip<std::iter::Zip<IA::IntoIter, IB::IntoIter>, IC::IntoIter>, fn(((T, T), T)) -> (T, T, T)>;

    fn zip(self) -> Self::IntoIter {
        self.0.into_iter().zip(self.1).zip(self.2).map(|((a, b), c)| (a, b, c))
    }
}

// Implementation for 4-tuples
impl<IA, IB, IC, ID, T> TupleZip for (IA, IB, IC, ID)
where
    IA: IntoIterator<Item = T>,
    IB: IntoIterator<Item = T>,
    IC: IntoIterator<Item = T>,
    ID: IntoIterator<Item = T>,
    T: Copy,
{
    type Item = (T, T, T, T);
    type IntoIter = std::iter::Map<
        std::iter::Zip<std::iter::Zip<std::iter::Zip<IA::IntoIter, IB::IntoIter>, IC::IntoIter>, ID::IntoIter>,
        fn((((T, T), T), T)) -> (T, T, T, T),
    >;

    fn zip(self) -> Self::IntoIter {
        self.0.into_iter().zip(self.1).zip(self.2).zip(self.3).map(|(((a, b), c), d)| (a, b, c, d))
    }
}

impl Tensor {
    /// Return the shape of the tensor as concrete dimensions.
    ///
    /// A host-side read only: static dims come from the IR and dynamic (symbolic)
    /// dims resolve through their variables' current values. Never touches
    /// device execution. For per-dim symbolic tensors use [`Tensor::shape`].
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([[1.0f32, 2.0], [3.0, 4.0]]);
    /// let dims = t.resolve_shape();
    /// assert_eq!(dims.len(), 2);
    /// assert_eq!(dims[0], 2);
    /// ```
    #[must_use]
    pub fn resolve_shape(&self) -> Vec<Dim> {
        RT.lock().resolve_shape(self.id)
    }

    /// Symbolic shape of this tensor: one scalar IDX_T [`Tensor`] per
    /// dimension. Static dims are constant tensors, dynamic ones are
    /// variable-backed expressions. Use this to CONSTRUCT shapes (reshape,
    /// expand, broadcast); use [`Tensor::resolve_shape`] only to DECIDE
    /// (checks, display).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([[1.0f32, 2.0], [3.0, 4.0]]);
    /// let dims = t.shape();
    /// assert_eq!(dims.len(), 2);
    /// assert_eq!(dims[0].item::<i64>(), 2);
    /// ```
    #[must_use]
    pub fn shape(&self) -> Vec<Tensor> {
        let mut rt = RT.lock();
        let tids = rt.shape(self.id);
        // `Runtime::shape` mints a fresh `Symbolic` slab node (rc = 1) per dim,
        // all sharing the tensor's interned shape expression. The source's
        // shape is an `ExprId`, not a tensor edge, so these nodes have no other
        // owner: the returned handles are it. Retaining here leaked one node
        // per dimension per `shape()` call (nothing ever released the extra
        // reference), which grew the tensor slab — and every O(slab) pass —
        // without bound in a training loop.
        tids.into_iter().map(|tid| Tensor { id: tid }).collect()
    }

    /// Return whether this tensor's data is currently materialized on a
    /// device.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1.0f32]);
    /// let realized = t.is_realized();
    /// ```
    #[must_use]
    pub fn is_realized(&self) -> bool {
        let rt = RT.lock();
        let (op, graph) = match &rt.ops[self.id].op {
            Op::Tensor { op, graph } => (*op, *graph),
            other => panic!("tensor handle {} is not an Op::Tensor cell: {other:?}", self.id),
        };
        if graph.is_null() {
            return match &rt.ops[op].op {
                Op::Placement { .. } => true,
                _ => rt.resolve_op_const(op).is_some(),
            };
        }
        rt.graphs.get(graph).is_some_and(|g| matches!(g.inputs.get(&op), Some(crate::graph::Leaf::Data(_))))
    }

    /// Return the device's capability for the given dtype.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let cap = Tensor::dtype_capability(DType::F32);
    /// ```
    #[must_use]
    pub fn dtype_capability(dtype: DType) -> DTypeCapability {
        RT.lock().supports_dtype(dtype)
    }

    /// Return the first N dimensions of this tensor as scalar IDX_T dim
    /// tensors.
    ///
    /// Each entry is backed by the IR node computing that dimension: a
    /// constant for static dims, a runtime variable for dynamic ones. Use
    /// `.item()` for a concrete integer; pass the tensor directly to stay
    /// symbolic.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([[2, 3, 2], [4, 5, 1]]);
    /// let [d1, d2] = t.dims().unwrap();
    /// assert_eq!(d1.item::<i64>(), 2);
    /// assert_eq!(d2.item::<i64>(), 3);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a `ShapeError` when N exceeds the number of dimensions.
    #[allow(clippy::missing_panics_doc)]
    pub fn dims<const N: usize>(&self) -> Result<[Tensor; N], ZyxError> {
        let symbolic = self.shape();
        let rank = symbolic.len();
        if N > rank {
            Err(ZyxError::shape_error(format!("Requested {N} dims, but tensor only has rank of {}", rank).into()))
        } else {
            Ok(std::array::from_fn(|i| symbolic[i].clone()))
        }
    }

    /// Return the last N dimensions of this tensor as scalar IDX_T dim tensors.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([[2, 3, 2], [4, 5, 1]]);
    /// let [d2] = t.rdims().unwrap();
    /// assert_eq!(d2.item::<i64>(), 3);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a `ShapeError` when N exceeds the number of dimensions.
    pub fn rdims<const N: usize>(&self) -> Result<[Tensor; N], ZyxError> {
        let shape = self.shape();

        if N > shape.len() {
            return Err(ZyxError::shape_error(format!("Requested {N} dims, but tensor only has rank of {}", shape.len()).into()));
        }

        let mut res: [Option<Tensor>; N] = std::array::from_fn(|_| None);
        for (i, d) in shape[shape.len() - N..].iter().enumerate() {
            res[i] = Some(d.clone());
        }
        Ok(res.map(|d| d.unwrap()))
    }

    /// Return the total number of elements as a scalar tensor.
    ///
    /// Fully symbolic: built by multiplying this tensor's dim tensors, so a
    /// dynamic shape yields an expression, not a concrete number. Use
    /// [`Tensor::item`] for a concrete integer.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([[2, 3, 2], [4, 5, 1]]);
    /// assert_eq!(t.numel().item::<i32>(), 6);
    /// ```
    #[must_use]
    pub fn numel(&self) -> Tensor {
        let dims = self.shape();
        if dims.is_empty() {
            let id = RT.lock().new_constant_tensor(Constant::new(1u8));
            return Tensor { id };
        }
        let mut iter = dims.into_iter();
        let mut n = iter.next().expect("dims is non-empty");
        for d in iter {
            let id = RT.lock().binary(n.id, d.id, BOp::Mul).expect("numel: failed to build symbolic mul chain");
            n = Tensor { id };
        }
        n
    }

    /// Return the number of dimensions (rank) of the tensor.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([[2, 3], [4, 1]]);
    /// assert_eq!(t.rank(), 2);
    /// ```
    #[must_use]
    pub fn rank(&self) -> Dim {
        // Cheap: shape-id arity only, no dim folding (resolve_shape cascades
        // symbolic evaluation just to count axes).
        RT.lock().tensor_rank(self.id)
    }

    /// Return the data type of the tensor.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::from([1.0f32]);
    /// assert_eq!(t.dtype(), DType::F32);
    /// ```
    #[must_use]
    pub fn dtype(&self) -> DType {
        RT.lock().dtype(self.id)
    }

    /// Return the device on which the tensor lives.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1.0f32]);
    /// let dev = t.device();
    /// ```
    #[must_use]
    pub fn device(&self) -> Dev {
        RT.lock().device(self.id)
    }

    /// Return whether zyx is currently in training mode.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let training = Tensor::training();
    /// ```
    #[must_use]
    pub fn training() -> bool {
        RT.lock().training
    }

    /// Set the training mode.
    pub fn set_training(training: bool) {
        RT.lock().training = training;
    }

    /// Return whether implicit casting is enabled.
    ///
    /// Implicit casts are enabled by default.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let casts = Tensor::implicit_casts();
    /// ```
    #[must_use]
    pub fn implicit_casts() -> bool {
        RT.lock().implicit_casts
    }

    /// Set implicit casting.
    pub fn set_implicit_casts(implicit_casts: bool) {
        RT.lock().implicit_casts = implicit_casts;
    }

    /// Create a dynamic scalar tensor from a scalar value, not baked into the
    /// kernel.
    ///
    /// The value is bound per launch through backend variable slots (and
    /// excluded from program cache keys), but it is still a concrete value
    /// host-side: dim expressions over variables always fold. See `Op::Const`
    /// and `Op::Variable` for the op-level distinction.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let v = Tensor::variable(3.14f32);
    /// ```
    pub fn variable(x: impl Scalar) -> Tensor {
        let id = RT.lock().new_variable_tensor(x);
        Tensor { id }
    }

    /// Extract the scalar value from a scalar tensor.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from(2.5f32);
    /// assert_eq!(t.item::<f32>(), 2.5);
    /// ```
    #[allow(clippy::missing_panics_doc)]
    pub fn item<T: Scalar>(&self) -> T {
        let mut rt = RT.lock();
        let mut data = [T::zero(); 1];
        rt.load(self.id, &mut data).unwrap();
        data[0]
    }

    /// Copy the tensor's data to the host as a `Vec<T>`.
    ///
    /// Dtype-strict: returns a `DTypeError` if the tensor's dtype is not
    /// `T` (cast explicitly with [`Tensor::cast`] first for conversion).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1.0f32, 2.0, 3.0]);
    /// let v: Vec<f32> = t.to_vec().unwrap();
    /// assert_eq!(v, vec![1.0, 2.0, 3.0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a `DTypeError` when the tensor dtype is not `T`.
    pub fn to_vec<T: Scalar>(&self) -> Result<Vec<T>, ZyxError> {
        let numel = self.numel().item::<Dim>() as usize;
        let mut data = vec![T::zero(); numel];
        RT.lock().load(self.id, &mut data)?;
        Ok(data)
    }

    /// Assign the value of `src` to this tensor in-place via a StoreView.
    ///
    /// A StoreView is added to `src`'s kernel writing into this tensor's
    /// buffer; materialization happens when `src`'s kernel is released. If
    /// this tensor has no buffer yet (a lazily computed value), the assign is
    /// initialization instead of a write: the tensor's value becomes `src`.
    ///
    /// # Errors
    ///
    /// Returns a `DTypeError` if dtypes differ or a `ShapeError` if shapes
    /// differ.
    pub fn assign(self, src: impl Into<Tensor>) -> Result<(), ZyxError> {
        let src = src.into();
        RT.lock().assign(self.id, src.id)
    }

    /// Detach the tensor from the backpropagation graph.
    ///
    /// Returns a new tensor with the same data, cut from the graph:
    /// gradients flowing into the detached tensor do not propagate back
    /// to this tensor's producers, so the graph does not grow each
    /// iteration of a recurrent loop. Forward values are identical (the
    /// kernelizer erases the cut). Lazy: no realization.
    ///
    /// # Example
    ///
    /// ```rust no_run
    /// # use zyx::{Tensor, DType};
    /// let mut x = Tensor::randn([8, 8], DType::F32)?;
    /// let z = Tensor::randn([8], DType::F32)?;
    /// for _ in 0..100 {
    ///     x = x.detach()? + &z;
    /// }
    /// # Ok::<(), zyx::ZyxError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is not a graph tensor (eager,
    /// leaf, pending or symbolic tensors have no graph to detach from).
    pub fn detach(self) -> Result<Tensor, ZyxError> {
        let id = RT.lock().detach(self.id)?;
        Ok(Tensor { id })
    }

    /// Create a debug guard that raises the debug mask within a block.
    ///
    /// When the guard is dropped, the mask is reset to the global state set
    /// by the `ZYX_DEBUG` env variable.
    #[must_use]
    pub fn with_debug(debug: DebugMask) -> DebugGuard {
        let guard = DebugGuard { debug: crate::debug_mask() };
        crate::set_debug_mask(debug);
        guard
    }

    /// Manually set the seed for the random number generator.
    ///
    /// Only available when the `rand` feature is enabled.
    pub fn manual_seed(seed: u64) {
        RT.lock().manual_seed(seed);
    }

    /// Create a tensor with the given shape filled with uniform random values
    /// in [0, 1) for float dtypes, or in [0, integer max] for integer dtypes.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::rand([2, 3], DType::F32).unwrap();
    /// assert_eq!(t.dtype(), DType::F32);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a device error if the device cannot allocate memory for the
    /// tensor.
    #[allow(clippy::missing_panics_doc, reason = "all panics are checked ahead")]
    pub fn rand(shape: impl IntoIterator<Item = impl Into<Tensor>>, dtype: DType) -> Result<Tensor, ZyxError> {
        let tensors = Self::cast_to_shape(shape);
        #[cfg(debug_assertions)]
        {
            let rt = RT.lock();
            for t in &tensors {
                debug_assert_eq!(rt.dtype(t.id), DType::I64, "rand shape dim must have dtype IDX_T (i64)");
            }
        }
        let shape = if tensors.is_empty() {
            None
        } else {
            Some(Tensor::stack(&tensors)?)
        };
        {
            let mut rt = RT.lock();
            let n: Dim = match &shape {
                Some(s) => {
                    let expr = if rt.cell_is_symbolic(s.id) {
                        match &rt.ops[s.id].op {
                            Op::Tensor { op, graph } => (*op, *graph),
                            other => panic!("tensor handle {} is not an Op::Tensor cell: {other:?}", s.id),
                        }
                        .0
                    } else {
                        panic!("rand: shape tid {} is not symbolic", s.id)
                    };
                    rt.resolve_symbolic_dims(expr).into_iter().product()
                }
                None => 1,
            };
            let shape_id = match &shape {
                Some(s) => s.id,
                None => OpId::NULL,
            };
            if dtype.is_float() {
                // TODO later use threefry
                match dtype {
                    DType::BF16 => {
                        let data: Vec<bf16> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::F16 => {
                        let data: Vec<f16> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::F32 => {
                        let data: Vec<f32> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::F64 => {
                        let data: Vec<f64> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::F8E4M3 => {
                        let data: Vec<f8e4m3> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::F8E5M2 => {
                        let data: Vec<f8e5m2> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::U8
                    | DType::U16
                    | DType::U32
                    | DType::U64
                    | DType::I8
                    | DType::I16
                    | DType::I32
                    | DType::I64
                    | DType::Bool => panic!(),
                }
            } else {
                match dtype {
                    DType::U8 => {
                        let data: Vec<u8> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::U16 => {
                        let data: Vec<u16> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::U32 => {
                        let data: Vec<u32> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::U64 => {
                        let data: Vec<u64> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::I8 => {
                        let data: Vec<i8> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::I16 => {
                        let data: Vec<i16> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::I32 => {
                        let data: Vec<i32> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::I64 => {
                        let data: Vec<i64> = (0..n).map(|_| rt.rng.rand()).collect();
                        Ok(Tensor { id: rt.new_host_tensor(shape_id, data.into())? })
                    }
                    DType::Bool => Err(ZyxError::dtype_error("Uniform is not supported for bool".into())),
                    DType::BF16 | DType::F16 | DType::F32 | DType::F64 | DType::F8E4M3 | DType::F8E5M2 => {
                        unreachable!()
                    }
                }
            }
        }
    }

    // Initializers
    /// Create a tensor of the given shape sampled from a standard normal
    /// distribution.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::randn([2, 3], DType::F32).unwrap();
    /// assert_eq!(t.dtype(), DType::F32);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a device error if the device cannot allocate memory for the
    /// tensor.
    pub fn randn(shape: impl IntoIterator<Item = impl Into<Tensor>>, dtype: DType) -> Result<Tensor, ZyxError> {
        // https://en.wikipedia.org/wiki/Box%E2%80%93Muller_transform
        let dims = Self::cast_to_shape(shape);
        #[cfg(debug_assertions)]
        {
            let rt = RT.lock();
            for t in &dims {
                debug_assert_eq!(rt.dtype(t.id), DType::I64, "randn shape dim must have dtype IDX_T (i64)");
            }
        }
        let mut nshape = Vec::with_capacity(dims.len() + 1);
        nshape.push(Tensor::from(2));
        nshape.extend(dims);
        let src = Tensor::rand(nshape, DType::F32)?;
        let x1 = src.slice(0)?.mul(2f32 * std::f32::consts::PI).cos();
        let x2 = (1f32 - src.slice(1)?).ln().mul(-2f32).sqrt();
        Ok((x1 * x2).cast(dtype))
    }

    /// Sample from the multinomial distribution specified by this tensor.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::from([0.5f32, 0.5]);
    /// let s = t.multinomial(10, true).unwrap();
    /// assert_eq!(s.dtype(), DType::I32);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a device error if the device cannot allocate memory.
    #[allow(clippy::missing_panics_doc, reason = "TODO disallow panicking")]
    pub fn multinomial(&self, num_samples: Dim, replacement: bool) -> Result<Tensor, ZyxError> {
        let sh = self.resolve_shape();
        let rank = sh.len();
        debug_assert!((1..=2).contains(&rank) && num_samples > 0, "rank={rank} must be 1 or 2");
        debug_assert!(replacement || num_samples == 1, "no replacement only supports num_samples = 1");
        let weight = if rank == 1 { self.unsqueeze(0)? } else { self.clone() };
        let cw = weight.cumsum(1)?.cast(DType::F32);
        let cdf = &cw / cw.slice((.., -1))?.unsqueeze(1)?;
        let cdf_sh = cdf.resolve_shape();
        let unif_samples = Tensor::rand([num_samples, cdf_sh[0], 1], DType::F32)?;
        // Inversion sampling (tinygrad): count the cdf entries the uniform
        // sample exceeds. The mask is bool, and bool reduce is rejected, so
        // cast to I32 first — the counts are identical to summing bools.
        let indices = unif_samples
            .expand([num_samples, cdf_sh[0], cdf_sh[1]])?
            .cmplt(cdf)?
            .not()
            .cast(DType::I32)
            .sum([2])?
            .permute([1, 0])?;
        Ok((if rank == 1 { indices.squeeze([0]) } else { indices }).cast(DType::I32))
    }

    /// Create a tensor of the given shape sampled from a uniform distribution
    /// over the range, cast to `T`. The range start must be less than the end.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::uniform([4, 4], 0.0f32..1.0).unwrap();
    /// assert_eq!(t.dtype(), DType::F32);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a device error if the device cannot allocate memory.
    pub fn uniform<T: Scalar>(
        shape: impl IntoIterator<Item = impl Into<Tensor>>,
        range: impl core::ops::RangeBounds<T>,
    ) -> Result<Tensor, ZyxError> {
        use core::ops::Bound;
        let low: f32 = match range.start_bound() {
            Bound::Included(value) | Bound::Excluded(value) => value.cast(),
            Bound::Unbounded => f32::min_value(),
        };
        let high: f32 = match range.end_bound() {
            Bound::Included(value) | Bound::Excluded(value) => value.cast(),
            Bound::Unbounded => f32::max_value(),
        };
        Ok((Tensor::rand(shape, DType::F32)? * high.sub(low) + low).cast(T::dtype()))
    }

    /// Create a tensor of the given shape of discrete uniform integers in the
    /// range [low, high).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::randint([4, 4], 0..10).unwrap();
    /// assert_eq!(t.dtype(), DType::I32);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a device error if the device cannot allocate memory.
    pub fn randint<T: Scalar>(
        shape: impl IntoIterator<Item = impl Into<Tensor>>,
        range: impl core::ops::RangeBounds<T> + Clone,
    ) -> Result<Tensor, ZyxError> {
        let dims = Self::cast_to_shape(shape);
        #[cfg(debug_assertions)]
        {
            let rt = RT.lock();
            for t in &dims {
                debug_assert_eq!(rt.dtype(t.id), DType::I64, "randint shape dim must have dtype IDX_T (i64)");
            }
        }
        let shape = Tensor::stack(&dims)?;
        let mut rt = RT.lock();
        let shape_expr = if rt.cell_is_symbolic(shape.id) {
            match &rt.ops[shape.id].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {} is not an Op::Tensor cell: {other:?}", shape.id),
            }
            .0
        } else {
            panic!("randint: shape tid {} is not symbolic", shape.id)
        };
        let n: Dim = rt.resolve_symbolic_dims(shape_expr).into_iter().product();
        let data: Vec<T> = (0..n).map(|_| rt.rng.range(range.clone())).collect();
        Ok(Tensor { id: rt.new_host_tensor(shape.id, data.into())? })
    }

    /// Create a tensor of the given shape sampled from the Kaiming uniform
    /// distribution, parameterized by `a`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::kaiming_uniform([4, 4], 0.01f32).unwrap();
    /// assert_eq!(t.dtype(), DType::F32);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a device error if the device cannot allocate memory.
    #[allow(clippy::missing_panics_doc)]
    pub fn kaiming_uniform<T: Float>(shape: impl IntoIterator<Item = impl Into<Tensor>>, a: T) -> Result<Tensor, ZyxError> {
        let dims: Vec<Tensor> = shape.into_iter().map(Into::into).collect();
        // Stack outside the RT lock — Tensor::stack locks internally.
        let shape_st = Tensor::stack(&dims).ok();
        let resolved: Vec<Dim> = {
            let rt = RT.lock();
            shape_st
                .as_ref()
                .map(|s| {
                    let expr = if rt.cell_is_symbolic(s.id) {
                        match &rt.ops[s.id].op {
                            Op::Tensor { op, graph } => (*op, *graph),
                            other => panic!("tensor handle {} is not an Op::Tensor cell: {other:?}", s.id),
                        }
                        .0
                    } else {
                        panic!("kaiming_uniform: shape tid {} is not symbolic", s.id)
                    };
                    rt.resolve_symbolic_dims(expr)
                })
                .unwrap_or_default()
        };
        let n = T::from_i64(resolved.iter().skip(1).product::<Dim>());
        let one = T::one();
        let x = Scalar::add(one, Scalar::mul(a, a));
        let two = Scalar::add(one, one);
        let three = Scalar::add(two, one);
        let x = Scalar::div(two, x).sqrt();
        let bound = Scalar::mul(three.sqrt(), Scalar::div(x, n));
        Tensor::uniform(dims, bound.neg()..bound)
    }

    /// Create a tensor of the given shape sampled from the Glorot uniform
    /// distribution in the given dtype.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::glorot_uniform([4, 4], DType::F32).unwrap();
    /// assert_eq!(t.dtype(), DType::F32);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a device error if the device cannot allocate memory.
    #[allow(clippy::cast_precision_loss)]
    pub fn glorot_uniform(shape: impl IntoIterator<Item = impl Into<Tensor>>, dtype: DType) -> Result<Tensor, ZyxError> {
        let dims: Vec<Tensor> = shape.into_iter().map(Into::into).collect();
        // Stack outside the RT lock — Tensor::stack locks internally.
        let shape_st = Tensor::stack(&dims).ok();
        let c = {
            let rt = RT.lock();
            let resolved: Vec<Dim> = shape_st
                .as_ref()
                .map(|s| {
                    let expr = if rt.cell_is_symbolic(s.id) {
                        match &rt.ops[s.id].op {
                            Op::Tensor { op, graph } => (*op, *graph),
                            other => panic!("tensor handle {} is not an Op::Tensor cell: {other:?}", s.id),
                        }
                        .0
                    } else {
                        panic!("glorot_uniform: shape tid {} is not symbolic", s.id)
                    };
                    rt.resolve_symbolic_dims(expr)
                })
                .unwrap_or_default();
            6. / (resolved[0] + resolved.iter().skip(1).product::<Dim>()) as f32
        };
        let mut x = Tensor::uniform(dims, -1f32..1f32)?;
        x = x * c.pow(0.5);
        Ok(x.cast(dtype))
    }

    /// Create a tensor of the given shape filled with zeros in the given dtype.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::zeros([2, 2], DType::F32);
    /// assert_eq!(t.to_vec::<f32>().unwrap(), vec![0.0f32, 0.0, 0.0, 0.0]);
    /// ```
    #[must_use]
    pub fn zeros(shape: impl IntoIterator<Item = impl Into<Tensor>>, dtype: DType) -> Tensor {
        let dims = Self::cast_to_shape(shape);
        #[cfg(debug_assertions)]
        {
            let rt = RT.lock();
            for t in &dims {
                debug_assert_eq!(rt.dtype(t.id), DType::I64, "zeros shape dim must have dtype IDX_T (i64)");
            }
        }
        let shape = if dims.is_empty() {
            None
        } else {
            Some(Tensor::stack(&dims).unwrap())
        };
        let id = {
            let mut rt = RT.lock();
            let shape_id = shape.as_ref().map(|s| s.id).unwrap_or(OpId::NULL);
            rt.new_full(shape_id, dtype.zero_constant())
        };
        Tensor { id }
    }

    /// Create a tensor filled with zeros with the same shape and dtype as
    /// `input`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1.0f32, 2.0]);
    /// let z = Tensor::zeros_like(t);
    /// assert_eq!(z.to_vec::<f32>().unwrap(), vec![0.0f32, 0.0]);
    /// ```
    #[must_use]
    pub fn zeros_like(input: impl Into<Tensor>) -> Tensor {
        let input = input.into();
        Tensor::zeros(input.resolve_shape(), input.dtype())
    }

    /// Create a tensor of the given shape filled with ones in the given dtype.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::ones([2], DType::F32);
    /// assert_eq!(t.to_vec::<f32>().unwrap(), vec![1.0f32, 1.0]);
    /// ```
    #[must_use]
    pub fn ones(shape: impl IntoIterator<Item = impl Into<Tensor>>, dtype: DType) -> Tensor {
        let dims = Self::cast_to_shape(shape);
        #[cfg(debug_assertions)]
        {
            let rt = RT.lock();
            for t in &dims {
                debug_assert_eq!(rt.dtype(t.id), DType::I64, "ones shape dim must have dtype IDX_T (i64)");
            }
        }
        let shape = if dims.is_empty() {
            None
        } else {
            Some(Tensor::stack(&dims).unwrap())
        };
        let id = {
            let mut rt = RT.lock();
            let shape_id = shape.as_ref().map(|s| s.id).unwrap_or(OpId::NULL);
            rt.new_full(shape_id, dtype.one_constant())
        };
        Tensor { id }
    }

    /// Create a tensor filled with ones with the same shape and dtype as
    /// `input`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1.0f32, 2.0]);
    /// let o = Tensor::ones_like(t);
    /// assert_eq!(o.to_vec::<f32>().unwrap(), vec![1.0f32, 1.0]);
    /// ```
    #[must_use]
    pub fn ones_like(input: impl Into<Tensor>) -> Tensor {
        let input = input.into();
        Tensor::ones(input.resolve_shape(), input.dtype())
    }

    /// Create a tensor of the given shape filled with `value`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::full([2], 3.14f32);
    /// assert_eq!(t.to_vec::<f32>().unwrap(), vec![3.14f32, 3.14]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a device error if the device cannot allocate memory.
    #[allow(clippy::missing_panics_doc)]
    pub fn full(shape: impl IntoIterator<Item = impl Into<Tensor>>, value: impl Scalar) -> Tensor {
        let dims = Self::cast_to_shape(shape);
        #[cfg(debug_assertions)]
        {
            let rt = RT.lock();
            for t in &dims {
                debug_assert_eq!(rt.dtype(t.id), DType::I64, "full shape dim must have dtype IDX_T (i64)");
            }
        }
        let shape = if dims.is_empty() {
            None
        } else {
            Some(Tensor::stack(&dims).unwrap())
        };
        let id = {
            let mut rt = RT.lock();
            let shape_id = shape.as_ref().map(|s| s.id).unwrap_or(OpId::NULL);
            rt.new_full(shape_id, Constant::new(value))
        };
        Tensor { id }
    }

    /// Create a square tensor with ones on the main diagonal and zeros
    /// elsewhere, in the given dtype.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::eye(3, DType::F32);
    /// assert_eq!(t.to_vec::<f32>().unwrap(),
    ///     vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    /// ```
    #[allow(clippy::missing_panics_doc)]
    #[must_use]
    pub fn eye(n: Dim, dtype: DType) -> Tensor {
        Tensor::ones(vec![n, 1], dtype)
            .pad_zeros([(0i64, 0i64), (0i64, n)])
            .unwrap()
            .reshape([n + 1, n])
            .unwrap()
            .slice((..-1, ..))
            .unwrap()
    }

    /// Create a tensor of range values from `start` up to (but not including)
    /// `stop`, incrementing by `step`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::arange(0f32, 5.0, 1.0).unwrap();
    /// assert_eq!(t.to_vec::<f32>().unwrap(), vec![0.0f32, 1.0, 2.0, 3.0, 4.0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a device error if the device cannot allocate memory.
    #[allow(clippy::missing_panics_doc)]
    pub fn arange<T: Scalar>(start: T, stop: T, step: T) -> Result<Tensor, ZyxError> {
        // if (stop-start)/step <= 0: return Tensor([], dtype=dtype, **kwargs)
        // return (Tensor.full((math.ceil((stop-start)/step),), step, dtype=dtype, **kwargs)._cumsum() + (start - step)).cast(dtype)
        //println!("Arange {start:?}, {stop:?}, {step:?}");
        let n: i64 = stop.sub(start).div(step).cast();
        let x = Tensor::full([Dim::try_from(n).unwrap()], step);
        let x = x.cumsum(0)?;
        Ok(x + start - step)
    }

    /// Create a tensor from a flat vector and the given shape.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2]).unwrap();
    /// assert_eq!(t.to_vec::<f32>().unwrap(), vec![1.0f32, 2.0, 3.0, 4.0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an allocation or backend initialization error.
    pub fn from_vec<T: Scalar>(data: Vec<T>, shape: impl IntoIterator<Item = impl Into<Tensor>>) -> Result<Tensor, ZyxError> {
        // Shape/dim tensors must be IDX_T (i64), like every other
        // shape-taking constructor: an `i32` literal dim otherwise reaches
        // the kernel as an i32 group length and a pass dividing it by an
        // IDX_T factor builds a mixed-dtype binary.
        let dims = Self::cast_to_shape(shape);
        let shape = Tensor::stack(&dims)?;
        let id = RT.lock().new_host_tensor(shape.id, data.into_boxed_slice())?;
        Ok(Tensor { id })
    }

    // unary
    /// Cast the tensor to a new dtype.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::from([1.0f32]);
    /// let u = t.cast(DType::F64);
    /// assert_eq!(u.to_vec::<f64>().unwrap(), vec![1.0f64]);
    /// ```
    #[must_use]
    pub fn cast(&self, dtype: DType) -> Tensor {
        let id = RT.lock().cast(self.id, dtype);
        Tensor { id }
    }

    /// Reinterpret the tensor's raw bits as `dtype` without a value conversion.
    ///
    /// The current dtype and `dtype` must have equal bit widths; interpreting
    /// to `Bool` is rejected since arbitrary bit patterns are not valid `bool`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::from([1.0f32]);
    /// let u = t.bitcast(DType::U32).unwrap();
    /// assert_eq!(u.to_vec::<u32>().unwrap(), vec![0x3f800000u32]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a `DTypeError` when bit widths differ or `dtype` is `Bool`, or
    /// a device error on allocation failure.
    #[allow(clippy::missing_panics_doc)]
    pub fn bitcast(&self, dtype: DType) -> Result<Tensor, ZyxError> {
        if self.dtype().bit_size() != dtype.bit_size() {
            return Err(ZyxError::dtype_error(
                format!(
                    "bitcast requires equal bit widths: {} ({} bits) -> {} ({} bits)",
                    self.dtype(),
                    self.dtype().bit_size(),
                    dtype,
                    dtype.bit_size()
                )
                .into(),
            ));
        }
        if dtype == DType::Bool {
            return Err(ZyxError::dtype_error(
                "bitcast to Bool is not allowed, arbitrary bits are not valid bool values.".into(),
            ));
        }
        let id = RT.lock().bitcast(self.id, dtype);
        Ok(Tensor { id })
    }

    /// Apply dropout to the tensor with the given probability.
    ///
    /// During training, elements are randomly zeroed with the given
    /// probability; in inference the input is returned scaled by 1/(1-p).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1.0f32, 2.0]);
    /// let d = t.dropout(0.5f32);
    /// ```
    #[allow(clippy::missing_panics_doc)]
    #[must_use]
    pub fn dropout<P: Scalar + Float>(&self, probability: P) -> Tensor {
        if Tensor::training() {
            Tensor::from(probability).cmplt(Tensor::rand(self.resolve_shape(), P::dtype()).unwrap()).unwrap() * self.clone()
        } else {
            self / P::one().sub(probability)
        }
    }

    /// Linearly interpolate between this tensor and `target` by a `weight`.
    ///
    /// Computes `input * (1 - weight) + target * weight`, returning a tensor
    /// with the same dtype as the input.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let input = Tensor::from([1.0f32, 2.0, 3.0]);
    /// let target = Tensor::from([2.0, 4.0, 6.0]);
    /// let r = input.interpolate(&target, 0.5);
    /// assert_eq!(r.to_vec::<f32>().unwrap(), vec![1.5f32, 3.0, 4.5]);
    /// ```
    #[must_use]
    pub fn interpolate(&self, target: &Tensor, weight: f32) -> Tensor {
        let input = self.float_cast().unwrap();
        let target = target.float_cast().unwrap();
        let original_dtype = self.dtype();

        // Linear interpolation: input * (1 - weight) + target * weight
        let result = &input * (1.0 - weight) + &target * weight;

        result.cast(original_dtype)
    }

    /// Compute the Smooth L1 loss between this tensor and `target`.
    ///
    /// Combines L1 and L2 loss: `0.5 * (x - y)^2` when `|x - y| <= 1`, otherwise
    /// `|x - y| - 0.5`. Returns the same dtype as the input.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, Reduction};
    /// let p = Tensor::from([1.0f32, 2.0, 3.0]);
    /// let t = Tensor::from([1.5, 2.5, 2.8]);
    /// let loss = p.smooth_l1_loss(&t, Reduction::Sum);
    /// assert!((loss.item::<f32>() - 0.27).abs() < 1e-4);
    /// ```
    #[must_use]
    pub fn smooth_l1_loss(&self, target: &Tensor, reduction: Reduction) -> Tensor {
        let input = self.float_cast().unwrap();
        let target = target.float_cast().unwrap();
        let original_dtype = self.dtype();

        let diff = &input - &target;
        let abs_diff = diff.abs();
        let mask = abs_diff.cmplt(1.0f32).unwrap();

        // Quadratic region: 0.5 * (x - y)²
        let quadratic_loss = 0.5f32 * &diff * &diff;

        // Linear region: |x - y| - 0.5
        let linear_loss = abs_diff - 0.5f32;

        // Combine based on the mask
        let loss = mask.clone() * quadratic_loss + mask.not() * linear_loss;

        // Reduce over all elements like the other losses
        let reduced = match reduction {
            Reduction::Mean => loss.mean_all(),
            Reduction::Sum => loss.sum_all(),
            Reduction::NoReduction => loss,
            _ => todo!("smooth_l1_loss with this reduction"),
        };

        reduced.cast(original_dtype)
    }

    /// Compute the Huber loss between this tensor and `target` with threshold
    /// `delta`.
    ///
    /// `0.5 * (x - y)^2` when `|x - y| <= delta`, otherwise
    /// `delta * |x - y| - 0.5 * delta^2`. Returns the same dtype as the input.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, Reduction};
    /// let p = Tensor::from([1.0f32, 2.0, 3.0]);
    /// let t = Tensor::from([1.5, 2.5, 2.8]);
    /// let loss = p.huber_loss(&t, 1.0f32, Reduction::Sum);
    /// assert!((loss.item::<f32>() - 0.27).abs() < 1e-4);
    /// ```
    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn huber_loss(&self, target: &Tensor, delta: impl Scalar, reduction: Reduction) -> Tensor {
        let input = self.float_cast().unwrap();
        let target = target.float_cast().unwrap();
        let original_dtype = self.dtype();

        // PyTorch huber loss formula:
        // huber_loss(x, y) = {
        //     0.5 * (x - y)²,                  if |x - y| ≤ δ
        //     δ * |x - y| - 0.5 * δ²,          otherwise
        // }

        let diff = input - target;
        let abs_diff = diff.abs();

        // Cast delta to the same dtype as input to follow PyTorch behavior
        let delta_tensor = Tensor::from(delta).float_cast().unwrap().cast(original_dtype);

        // Create mask for quadratic region (|diff| ≤ delta)
        let quadratic_mask = abs_diff.cmplt(delta_tensor.clone()).unwrap();

        // Quadratic loss: 0.5 * diff²
        let quadratic_loss = 0.5f32 * diff.clone() * diff;

        // Linear loss: delta * |diff| - 0.5 * delta²
        let linear_loss = delta_tensor.clone() * abs_diff - 0.5f32 * delta_tensor.clone() * delta_tensor;

        // Combine: use quadratic_loss where |diff| ≤ delta, linear_loss otherwise
        let result = quadratic_mask.clone() * quadratic_loss + quadratic_mask.not() * linear_loss;

        // Reduce over all elements like the other losses
        let reduced = match reduction {
            Reduction::Mean => result.mean_all(),
            Reduction::Sum => result.sum_all(),
            Reduction::NoReduction => result,
            _ => todo!("huber_loss with this reduction"),
        };

        reduced.cast(original_dtype)
    }

    // movement
    /// Expand this tensor to the given shape by broadcasting singleton
    /// dimensions.
    ///
    /// A dimension of `1` in `self` is broadcast to any target size; matching
    /// non-1 dimensions must be equal. Returns a view with the target shape.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::zeros([2, 3], DType::F32);
    /// assert_eq!(t.expand([4, 2, 3]).unwrap().shape(), [4, 2, 3]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if `self` cannot be expanded into the shape.
    pub fn expand<D: Into<Tensor>>(&self, shape: impl IntoIterator<Item = D>) -> Result<Tensor, ZyxError> {
        let mut tensors = Self::cast_to_shape(shape);
        // Shape/dim tensors must be IDX_T (i64) after normalization.
        let mut invalid = false;
        let mut infer_indices = Vec::new();
        {
            let rt = RT.lock();
            for (i, t) in tensors.iter().enumerate() {
                debug_assert_eq!(rt.dtype(t.id), DType::I64, "expand dim tensor must have dtype IDX_T (i64)");
                // Resolve -1 (keep dim) user-side: runtime knows nothing of sentinels.
                // Torch semantics: -1 leaves the aligned dimension unchanged; the
                // target shape may add leading dimensions (target rank >= input rank).
                let v = rt.resolve_symbolic(t.id).and_then(|c| match c.cast(DType::I64) {
                    crate::dtype::Constant::I64(b) => Some(i64::from_le_bytes(b)),
                    _ => None,
                });
                match v {
                    Some(-1) => infer_indices.push(i),
                    Some(v) if v < -1 => invalid = true,
                    _ => {}
                }
            }
        }
        if invalid {
            return Err(ZyxError::shape_error("Expanded dimensions must be >= -1.".into()));
        }
        if !infer_indices.is_empty() {
            let own_dims = self.shape();
            let prepend = tensors.len() as i64 - own_dims.len() as i64;
            if prepend < 0 {
                return Err(ZyxError::shape_error(
                    format!("Can't expand a tensor of rank {} into a tensor of rank {}", own_dims.len(), tensors.len()).into(),
                ));
            }
            for i in infer_indices {
                let axis = i as i64 - prepend;
                if axis < 0 {
                    return Err(ZyxError::shape_error("The size -1 is invalid for an added dimension in expand.".into()));
                }
                tensors[i] = own_dims[axis as usize].clone();
            }
        }
        let shape = Tensor::stack(&tensors)?;
        let id = RT.lock().expand(self.id, shape.id)?;
        Ok(Tensor { id })
    }

    /// Expand the tensor along `axis` to the new size `dim`.
    ///
    /// Replaces the given axis with `dim`, broadcasting a singleton dimension.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([[2.0f32], [3.0]]);
    /// let t2 = t.expand_axis(1, 5).unwrap();
    /// assert_eq!(t2.shape(), [2, 5]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the axis is out of bounds.
    pub fn expand_axis(&self, axis: Axis, dim: Dim) -> Result<Tensor, ZyxError> {
        let rank = self.rank() as usize;
        let axis = into_axis(axis, rank as u32)? as usize;
        let mut dims = self.shape();
        // Only the NEW dim is a fresh constant — the user passed it concretely.
        // All other dims stay symbolic so variable-backed dims survive.
        dims[axis] = Tensor::from(dim);
        let shape = Tensor::stack(&dims)?;
        let id = RT.lock().expand(self.id, shape.id)?;
        Ok(Tensor { id })
    }

    /// Permute the axes of this tensor according to `axes`.
    ///
    /// The axes must be a permutation of the original axes.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::rand([3, 4], DType::I64).unwrap();
    /// let p = t.permute([1, 0]).unwrap();
    /// assert_eq!(p.shape(), [4, 3]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the axes do not match the tensor's rank.
    pub fn permute(&self, axes: impl IntoIterator<Item = Axis>) -> Result<Tensor, ZyxError> {
        let rank = self.rank();
        let axes = into_axes(axes, rank as u32)?;
        if rank != axes.len() as i64 {
            return Err(ZyxError::shape_error(
                format!("Axes has rank {}, but tensor has rank {}. It must be the same for permute.", axes.len(), rank).into(),
            ));
        }
        let id = RT.lock().permute(self.id, axes);
        Ok(Tensor { id })
    }

    /// Flip the tensor along the given axes, reversing the order of elements.
    ///
    /// Works the same as `torch.flip`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1i32, 2, 3]);
    /// let flipped = t.flip([0]).unwrap();
    /// assert_eq!(flipped.to_vec::<i32>().unwrap(), vec![3i32, 2, 1]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the axes list is empty or an axis is out of range.
    pub fn flip(&self, axes: impl IntoIterator<Item = Axis>) -> Result<Tensor, ZyxError> {
        let rank = self.rank();
        let mut axes: Vec<UAxis> = axes.into_iter().map(|a| into_axis(a, rank as u32)).collect::<Result<_, _>>()?;
        if axes.is_empty() {
            return Err(ZyxError::shape_error(format!("Axes must not be empty for a tensor of rank {rank}").into()));
        }
        axes.sort_unstable();
        axes.dedup();
        let id = RT.lock().flip(self.id, axes)?;
        Ok(Tensor { id })
    }

    /// Pad a single axis with zeros: `lp` zeros on the left, up to total
    /// length `len` (right padding is `len - lp - orig_len`). `lp` and `len`
    /// are scalar tensors.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::zeros([2, 3], DType::F32);
    /// let p = t.pad_zeros_axis(0, Tensor::from(1i64), Tensor::from(6i64)).unwrap();
    /// assert_eq!(p.shape(), [6, 3]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the axis is out of range or the padding is invalid.
    #[track_caller]
    pub fn pad_zeros_axis(&self, axis: UAxis, lp: impl Into<Tensor>, len: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let lp = lp.into().cast(IDX_T);
        let len = len.into().cast(IDX_T);
        let mut rt = RT.lock();
        debug_assert_eq!(rt.dtype(lp.id), DType::I64, "pad_zeros_axis lp must have dtype IDX_T (i64)");
        debug_assert_eq!(rt.dtype(len.id), DType::I64, "pad_zeros_axis len must have dtype IDX_T (i64)");
        let id = rt.pad_zeros(self.id, axis, lp.id, len.id);
        Ok(Tensor { id })
    }

    /// Applies `(lp, len)` zero padding to a single axis, validating against this tensor's shape.
    fn pad_axis(&self, axis: UAxis, l: impl Into<Tensor>, r: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let l = l.into();
        let r = r.into();
        let shape = self.resolve_shape();
        let orig = shape[axis as usize];
        let l_it: Dim = l.item();
        let r_it: Dim = r.item();
        let removed = (if l_it < 0i64 { -l_it } else { 0 }) + (if r_it < 0 { -r_it } else { 0 });
        if orig + l_it + r_it < 0 || removed >= orig {
            return Err(ZyxError::shape_error(format!("Invalid padding left={l}, right={r} on dimension size {orig}").into()));
        }
        if l_it == 0 && r_it == 0 {
            return Ok(self.clone());
        }
        let len = Tensor::from(orig + l_it + r_it);
        self.pad_zeros_axis(axis, l, len)
    }

    /// Pad this tensor with zeros using per-dimension `(left, right)` padding
    /// tuples (missing higher dims are front-padded).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1i32, 2, 3]);
    /// let p = t.pad_zeros([(1, 2)]).unwrap();
    /// assert_eq!(p.to_vec::<i32>().unwrap(), vec![0i32, 1, 2, 3, 0, 0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the padding exceeds the tensor's rank or is
    /// invalid.
    #[allow(clippy::missing_panics_doc)]
    #[track_caller]
    pub fn pad_zeros(
        &self,
        padding: impl IntoIterator<Item = (impl Into<Tensor>, impl Into<Tensor>)>,
    ) -> Result<Tensor, ZyxError> {
        let rank = self.rank() as usize;
        let mut cur = self.clone();
        for (axis, (l, r)) in padding.into_iter().enumerate() {
            if axis >= rank {
                return Err(ZyxError::shape_error(format!("Padding dimension {axis} exceeds the tensor's rank {rank}").into()));
            }
            cur = cur.pad_axis(axis as UAxis, l, r)?;
        }
        Ok(cur)
    }

    /// Pad this tensor with zeros using per-dimension `(left, right)` padding
    /// tuples, applied in reverse order (last dim first).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1i32, 2, 3]);
    /// let p = t.rpad_zeros([(1, 2)]).unwrap();
    /// assert_eq!(p.to_vec::<i32>().unwrap(), vec![0i32, 1, 2, 3, 0, 0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the padding exceeds the tensor's rank or is
    /// invalid.
    #[allow(clippy::missing_panics_doc)]
    #[track_caller]
    pub fn rpad_zeros(
        &self,
        padding: impl IntoIterator<Item = (impl Into<Tensor>, impl Into<Tensor>)>,
    ) -> Result<Tensor, ZyxError> {
        let mut padding: Vec<(Tensor, Tensor)> = padding.into_iter().map(|(l, r)| (l.into(), r.into())).collect();
        let rank = self.rank() as usize;

        if padding.len() > rank {
            return Err(ZyxError::shape_error(
                format!("Padding with {} dimensions, but tensor only has rank {rank}", padding.len()).into(),
            ));
        }

        padding.extend(std::iter::repeat_n((Tensor::from(0i64), Tensor::from(0i64)), rank - padding.len()));
        padding.reverse();

        let mut cur = self.clone();
        for (i, (l, r)) in padding.into_iter().enumerate() {
            cur = cur.pad_axis(i as UAxis, l, r)?;
        }
        Ok(cur)
    }

    /// Pad this tensor by a constant value, given per-dimension `(left,
    /// right)` padding tuples (negative values crop).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let x = Tensor::from([[2i32, 3], [4, 1]]);
    /// let z = x.pad([(0, 0), (1, 2)], 0i32).unwrap();
    /// assert_eq!(z.to_vec::<i32>().unwrap(),
    ///     vec![0i32, 2, 3, 0, 0, 0, 4, 1, 0, 0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the padding is invalid.
    #[allow(clippy::missing_panics_doc)]
    pub fn pad(
        &self,
        padding: impl IntoIterator<Item = (impl Into<Tensor>, impl Into<Tensor>)>,
        value: impl Into<Tensor>,
    ) -> Result<Tensor, ZyxError> {
        let dtype = self.dtype();
        let value: Tensor = value.into();
        let padding: Vec<(Tensor, Tensor)> = padding.into_iter().map(|(l, r)| (l.into(), r.into())).collect();
        // The padded shape and the validity check are concrete, so the amounts
        // are resolved here; the padding tensors are passed on as they came in.
        let dims: Vec<(Dim, Dim)> = padding.iter().map(|(l, r)| (l.item(), r.item())).collect();
        let mut sh = self.resolve_shape();
        if value.dtype() != dtype {
            return Err(ZyxError::dtype_error(
                format!("Cannot pad tensor with dtype {} with value of dtype {}", dtype, value.dtype()).into(),
            ));
        }
        if !dims.len() <= sh.len() && dims.iter().zip(sh.iter().rev()).all(|(&(lp, rp), &d)| if lp < 0 { Dim::try_from(-lp).unwrap() <= d } else { true } && if rp < 0 { Dim::try_from(-rp).unwrap() <= d } else { true }) {
            return Err(ZyxError::shape_error(format!("Cannot pad tensor with shape {sh:?} with padding {dims:?}").into()));
        }
        let t0 = self.pad_zeros(padding.iter().map(|(l, r)| (l.clone(), r.clone())))?;
        // 0/1 validity mask: bool (select requires a bool cond; the old
        // arithmetic where_ accepted any dtype by casting).
        let ones = Tensor::ones(sh.clone(), DType::Bool);
        crate::shape::pad(&mut sh, &dims);
        let zeros = Tensor::zeros(sh, dtype);
        Ok(t0 + ones.pad_zeros(padding)?.select(zeros, value)?)
    }

    /// Collects a shape iterator into `Tensor`s, casting each to `IDX_T`.
    fn cast_to_shape(shape: impl IntoIterator<Item = impl Into<Tensor>>) -> Vec<Tensor> {
        shape.into_iter().map(|x| x.into().cast(IDX_T)).collect()
    }

    /// Reshape this tensor to the given shape while preserving its total
    /// number of elements.
    ///
    /// A single `-1` in the shape infers that dimension automatically. All
    /// other dimensions must be >= 1 and the total element count must match.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1i32, 2, 3, 4]);
    /// let r = t.reshape([2, 2]).unwrap();
    /// assert_eq!(r.to_vec::<i32>().unwrap(), vec![1, 2, 3, 4]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the new shape is incompatible.
    pub fn reshape<D: Into<Tensor>>(&self, shape: impl IntoIterator<Item = D>) -> Result<Tensor, ZyxError> {
        let mut tensors = Self::cast_to_shape(shape);
        // Shape/dim tensors must be IDX_T (i64) after normalization.
        let mut infer_idx = None;
        let mut infer_count = 0usize;
        let mut has_negative = false;
        let mut has_zero = false;
        {
            let rt = RT.lock();
            for (i, t) in tensors.iter().enumerate() {
                debug_assert_eq!(rt.dtype(t.id), DType::I64, "reshape dim tensor must have dtype IDX_T (i64)");
                // Resolve -1 (infer) user-side: runtime knows nothing of sentinels.
                let v = rt.resolve_symbolic(t.id).and_then(|c| match c.cast(DType::I64) {
                    crate::dtype::Constant::I64(b) => Some(i64::from_le_bytes(b)),
                    _ => None,
                });
                match v {
                    Some(-1) => {
                        infer_idx = Some(i);
                        infer_count += 1;
                    }
                    Some(v) if v < -1 => has_negative = true,
                    Some(0) => has_zero = true,
                    _ => {}
                }
            }
        }
        if infer_count > 1 {
            return Err(ZyxError::shape_error("Can only infer one dimension (-1).".into()));
        }
        if has_negative {
            return Err(ZyxError::shape_error("Reshape dimensions must be >= -1.".into()));
        }
        // 0 is reserved as the internal inferred-dim marker; users infer with -1.
        if has_zero {
            return Err(ZyxError::shape_error("Reshape dimensions must be nonzero; use -1 to infer a dimension.".into()));
        }
        if let Some(infer) = infer_idx {
            // Symbolic inference: build `numel / product(others)` as a dim-op
            // expression over the input's dim tensors, so no concrete value is
            // ever needed at construction time (a symbolic seq dim stays
            // symbolic). Const inputs still fold later during resolution.
            let own_dims = self.shape();
            if own_dims.is_empty() {
                return Err(ZyxError::shape_error("Cannot infer dimension (-1): tensor has rank zero.".into()));
            }
            let mut numel: Option<Tensor> = None;
            for d in &own_dims {
                numel = Some(match numel {
                    None => d.clone(),
                    Some(acc) => &acc * d,
                });
            }
            let numel = numel.expect("reshape: own_dims is non-empty");
            // `reshape([-1])` has no other dims: inferred is just numel.
            let mut divisor: Option<Tensor> = None;
            for (i, t) in tensors.iter().enumerate() {
                if i != infer {
                    // Dim arithmetic is IDX_T; normalize user-provided int widths.
                    let term = t.clone().cast(DType::I64);
                    divisor = Some(match divisor {
                        None => term,
                        Some(acc) => &acc * &term,
                    });
                }
            }
            let inferred = match divisor {
                Some(divisor) => &numel / &divisor,
                None => numel,
            };
            tensors[infer] = inferred;
        }
        let shape = Tensor::stack(&tensors)?;
        let id = RT.lock().reshape(self.id, shape.id)?;
        Ok(Tensor { id })
    }

    /// Transpose (swap) the last two dimensions of this tensor.
    ///
    /// A rank-1 tensor is reshaped to shape `[n, 1]`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([[1.0f32, 2.0], [3.0, 4.0]]);
    /// assert_eq!(t.t().shape(), &[2, 2]);
    /// ```
    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn t(&self) -> Tensor {
        let rank = self.rank();
        if rank == 1 {
            let n = self.numel();
            return self.reshape([n, Tensor::from(1)]).unwrap();
        }
        let mut axes: Vec<Axis> = (0..Axis::try_from(rank).unwrap()).collect();
        axes.swap((rank - 1) as usize, (rank - 2) as usize);
        self.permute(axes).unwrap()
    }

    /// Transpose the two dimensions `dim0` and `dim1` of this tensor.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([[[1i32, 2]], [[3, 4]]]);
    /// let tr = t.transpose(0, -1).unwrap();
    /// assert_eq!(tr.to_vec::<i32>().unwrap(), vec![1, 3, 2, 4]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if an axis is out of range.
    #[allow(clippy::missing_panics_doc)]
    pub fn transpose(&self, dim0: Axis, dim1: Axis) -> Result<Tensor, ZyxError> {
        let rank = self.rank();
        if (dim0 < 0 && Dim::from(-dim0) > rank) || (dim0 >= 0 && Dim::from(dim0) >= rank) {
            return Err(ZyxError::shape_error(
                format!("Cannot transpose dimensions {dim0} and {dim1}, {dim0} is greater than rank {rank}").into(),
            ));
        }
        if (dim1 < 0 && Dim::from(-dim1) > rank) || (dim1 >= 0 && Dim::from(dim1) >= rank) {
            return Err(ZyxError::shape_error(
                format!("Cannot transpose dimensions {dim0} and {dim1}, {dim1} is greater than rank {rank}").into(),
            ));
        }
        let a = into_axis(dim0, rank as UAxis)?;
        let b = into_axis(dim1, rank as UAxis)?;
        if a == b {
            return Ok(self.clone());
        }
        let mut axes: Vec<Axis> = (0..Axis::try_from(rank).unwrap()).collect();
        axes.swap(a as usize, b as usize);
        self.permute(axes)
    }

    // reduce
    /// Compute the log-softmax of this tensor along the given axes.
    ///
    /// First subtracts the max along the axes (for numerical stability), then
    /// computes `m - ln(sum(exp(m)))`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let x = Tensor::from([2.0f32, 3.0, 4.0]);
    /// let v = x.ln_softmax([]).unwrap().to_vec::<f32>().unwrap();
    /// assert!((v[1] - -1.4076).abs() < 1e-4);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the axes are invalid.
    #[allow(clippy::missing_panics_doc)]
    pub fn ln_softmax(&self, axes: impl IntoIterator<Item = Axis>) -> Result<Tensor, ZyxError> {
        let axes: Vec<_> = axes.into_iter().collect();
        let m = self - self.max_keepdim(axes.clone())?;
        Ok(&m - m.exp().sum_keepdim(axes)?.ln())
    }

    /// Compute the softmax of this tensor along the given axes.
    ///
    /// Divides by the sum of `exp(x)` along the axes, shifted by the max for
    /// numerical stability.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1.0f32, 2.0, 3.0]);
    /// let v = t.softmax([]).unwrap().to_vec::<f32>().unwrap();
    /// assert!((v[0] - 0.09003).abs() < 1e-4);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the axes are invalid.
    pub fn softmax(&self, axes: impl IntoIterator<Item = Axis>) -> Result<Tensor, ZyxError> {
        let axes: Vec<_> = axes.into_iter().collect();
        let e = (self - self.max_keepdim(axes.clone())?).exp();
        Ok(&e / e.sum_keepdim(axes)?)
    }

    // binary
    /// Compute the dot product (matmul) of this tensor and `rhs`.
    ///
    /// Contracts the last dimension of `self` with the first dimension of `rhs`.
    /// A 1-D operand contracts directly with no movement nodes, so
    /// vector-vector gives a scalar.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([[1.0f32, 2.0], [3.0, 4.0]]);
    /// let b = Tensor::from([[5.0f32, 6.0], [7.0, 8.0]]);
    /// let c = a.dot(b).unwrap();
    /// assert_eq!(c.to_vec::<f32>().unwrap(), vec![19.0f32, 22.0, 43.0, 50.0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the inputs are scalars or the last/first
    /// dimensions do not match.
    pub fn dot(&self, rhs: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let rhs = rhs.into();
        let xres = self.resolve_shape();
        let yres = rhs.resolve_shape();
        let xrank = xres.len();
        let yrank = yres.len();
        if xrank == 0 || yrank == 0 {
            return Err(ZyxError::ShapeError("Cannot dot scalars, inputs must be at least 1-D".into()));
        }
        // Validate before building any graph nodes: a mismatch fails here,
        // leaving no dead transpose/reshape nodes behind. A 1-D rhs contracts
        // its last dim, otherwise the second-to-last.
        let contracted = if yrank == 1 { yres[yrank - 1] } else { yres[yrank - 2] };
        if xres[xrank - 1] != contracted {
            return Err(ZyxError::ShapeError(format!("Cannot dot tensors with shapes {xres:?} and {yres:?}").into()));
        }
        if xrank == 1 || yrank == 1 {
            // vector path: broadcast multiply + contract, no movement nodes.
            // A rank-1 lhs contracts the rhs's second-to-last dim (columns),
            // so a rank-2+ rhs is transposed first; a rank-1 rhs contracts
            // its last dim and needs no transpose.
            if xrank == 1 && yrank > 1 {
                return (self.clone() * rhs.t()).sum([-1]);
            }
            return (self.clone() * rhs).sum([-1]);
        }
        let y = rhs.t();
        // The computation's reshapes compose the inputs' dim tensors so
        // symbolic dims stay symbolic (no recompile per value).
        // Post-transpose values are index remaps of the pre-transpose
        // resolve (t swaps the last two axes): rank >= 2 on both sides here
        // so `yrank - 2` cannot underflow.
        let xsh = self.shape();
        let ysh = rhs.shape();
        let k_dim = xsh[xrank - 1].clone();
        let yk_dim = ysh[yrank - 2].clone();
        let n_dim = ysh[yrank - 1].clone();
        let one = Tensor::from(1i64);
        let left_side = self.reshape(xsh.into_iter().take(xrank - 1).chain([one.clone(), k_dim]))?;
        let right_side = y.reshape(ysh.into_iter().take(yrank - 2).chain([one, n_dim, yk_dim]))?;
        (left_side * right_side).sum([-1])
    }

    /// Compute the matmul of this tensor and `rhs`, accumulating the
    /// contraction in dtype `acc_dtype`. The output keeps the inputs'
    /// least-upper dtype.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let a = Tensor::from([[1.0f32, 2.0], [3.0, 4.0]]);
    /// let b = Tensor::from([[5.0f32, 6.0], [7.0, 8.0]]);
    /// let c = a.dot_dtype(b, DType::F32).unwrap();
    /// assert_eq!(c.to_vec::<f32>().unwrap(), vec![19.0f32, 22.0, 43.0, 50.0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensors have incompatible shapes.
    pub fn dot_dtype(&self, rhs: impl Into<Tensor>, acc_dtype: DType) -> Result<Tensor, ZyxError> {
        let rhs = rhs.into();
        let out_dtype = self.dtype().least_upper_dtype(rhs.dtype());
        self.dot_dtype_output(rhs, acc_dtype, out_dtype)
    }

    /// Compute the matmul of this tensor and `rhs`, accumulating the
    /// contraction in `acc_dtype` and producing `out_dtype`.
    ///
    /// Unlike [`Self::dot_dtype`], the output dtype is the caller's, not the
    /// inputs' least-upper type: `f16` operands with `F32` accumulation and
    /// `F32` output keep the `f32` accumulator instead of rounding it to `f16`
    /// on the store. That is what `ggml_mul_mat` does (`ggml.c:3349`: `f16`
    /// operands, `f32` accumulator, `f32` result), so a llama-style model can
    /// match it exactly while still feeding the tensor cores `f16`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let a = Tensor::from([[1.0f32, 2.0], [3.0, 4.0]]).cast(DType::F16);
    /// let b = Tensor::from([[5.0f32, 6.0], [7.0, 8.0]]).cast(DType::F16);
    /// let c = a.dot_dtype_output(b, DType::F32, DType::F32).unwrap();
    /// assert_eq!(c.dtype(), DType::F32);
    /// assert_eq!(c.to_vec::<f32>().unwrap(), vec![19.0f32, 22.0, 43.0, 50.0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensors have incompatible shapes.
    pub fn dot_dtype_output(&self, rhs: impl Into<Tensor>, acc_dtype: DType, out_dtype: DType) -> Result<Tensor, ZyxError> {
        let rhs = rhs.into();
        let xres = self.resolve_shape();
        let yres = rhs.resolve_shape();
        let xrank = xres.len();
        let yrank = yres.len();
        if xrank == 0 || yrank == 0 {
            return Err(ZyxError::ShapeError("Cannot dot scalars, inputs must be at least 1-D".into()));
        }
        // Validate before building any graph nodes: a mismatch fails here,
        // leaving no dead transpose/reshape nodes behind. A 1-D rhs contracts
        // its last dim, otherwise the second-to-last.
        let contracted = if yrank == 1 { yres[yrank - 1] } else { yres[yrank - 2] };
        if xres[xrank - 1] != contracted {
            return Err(ZyxError::ShapeError(format!("Cannot dot tensors with shapes {xres:?} and {yres:?}").into()));
        }
        if xrank == 1 || yrank == 1 {
            // vector path: broadcast multiply + contract, no movement nodes.
            // A rank-1 lhs contracts the rhs's second-to-last dim (columns),
            // so a rank-2+ rhs is transposed first; a rank-1 rhs contracts
            // its last dim and needs no transpose.
            if xrank == 1 && yrank > 1 {
                return Ok((self.clone() * rhs.t()).sum_dtype([-1], acc_dtype)?.cast(out_dtype));
            }
            return Ok((self.clone() * rhs).sum_dtype([-1], acc_dtype)?.cast(out_dtype));
        }
        let y = rhs.t();
        // The computation's reshapes compose the inputs' dim tensors so
        // symbolic dims stay symbolic (no recompile per value).
        // Post-transpose values are index remaps of the pre-transpose
        // resolve (t swaps the last two axes): rank >= 2 on both sides here
        // so `yrank - 2` cannot underflow.
        let xsh = self.shape();
        let ysh = rhs.shape();
        let k_dim = xsh[xrank - 1].clone();
        let yk_dim = ysh[yrank - 2].clone();
        let n_dim = ysh[yrank - 1].clone();
        let one = Tensor::from(1i64);
        let left_side = self.reshape(xsh.into_iter().take(xrank - 1).chain([one.clone(), k_dim]))?;
        let right_side = y.reshape(ysh.into_iter().take(yrank - 2).chain([one, n_dim, yk_dim]))?;
        Ok((left_side * right_side).sum_dtype([-1], acc_dtype)?.cast(out_dtype))
    }

    /// Compute the matrix multiplication of this tensor and `rhs` (alias of
    /// `dot`).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([[1.0f32, 2.0], [3.0, 4.0]]);
    /// let b = Tensor::from([[5.0f32, 6.0], [7.0, 8.0]]);
    /// assert_eq!(a.matmul(b).unwrap().to_vec::<f32>().unwrap(),
    ///     vec![19.0f32, 22.0, 43.0, 50.0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensors have incompatible shapes.
    pub fn matmul(&self, rhs: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        self.dot(rhs)
    }

    /// Element-wise raise `self` to the power `exponent`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([1.0f32, 2.0]);
    /// assert_eq!(a.pow(2.0).unwrap().to_vec::<f32>().unwrap(),
    ///     vec![1.0f32, 4.0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the shapes are not broadcastable.
    pub fn pow(&self, exponent: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        //Ok((self.log2() * exponent).exp2())
        let (x, y) = Tensor::broadcast(self.clone(), exponent)?;
        let id = RT.lock().binary(x.id, y.id, BOp::Pow)?;
        Ok(Tensor { id })
    }

    /// Element-wise logical AND of `self` and `rhs`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([true, true, false]);
    /// let b = Tensor::from([true, false, true]);
    /// assert_eq!(a.logical_and(b).unwrap().to_vec::<bool>().unwrap(),
    ///     vec![true, false, false]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the shapes are not broadcastable.
    pub fn logical_and(&self, rhs: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let (x, y) = Tensor::broadcast(self.clone(), rhs)?;
        let id = RT.lock().binary(x.id, y.id, BOp::And)?;
        Ok(Tensor { id })
    }

    /// Element-wise logical OR of `self` and `rhs`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([true, true, false]);
    /// let b = Tensor::from([true, false, true]);
    /// assert_eq!(a.logical_or(b).unwrap().to_vec::<bool>().unwrap(),
    ///     vec![true, true, true]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the shapes are not broadcastable.
    pub fn logical_or(&self, rhs: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let (x, y) = Tensor::broadcast(self.clone(), rhs)?;
        let id = RT.lock().binary(x.id, y.id, BOp::Or)?;
        Ok(Tensor { id })
    }

    /// Element-wise equality of `self` and `rhs` (boolean mask of `self == rhs`).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([1i32, 2, 3]);
    /// let b = Tensor::from([1i32, 9, 3]);
    /// assert_eq!(a.equal(b).unwrap().to_vec::<bool>().unwrap(),
    ///     vec![true, false, true]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the shapes are not broadcastable.
    pub fn equal(&self, rhs: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let (x, y) = Tensor::broadcast(self.clone(), rhs)?;
        let id = RT.lock().binary(x.id, y.id, BOp::Eq)?;
        let x = Tensor { id };
        Ok(x)
    }

    /// Element-wise inequality of `self` and `rhs` (boolean mask of
    /// `self != rhs`).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([1i32, 2, 3]);
    /// let b = Tensor::from([1i32, 9, 3]);
    /// assert_eq!(a.ne(b).unwrap().to_vec::<bool>().unwrap(),
    ///     vec![false, true, false]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the shapes are not broadcastable.
    pub fn ne(&self, rhs: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let (x, y) = Tensor::broadcast(self.clone(), rhs)?;
        let id = RT.lock().binary(x.id, y.id, BOp::NotEq)?;
        let x = Tensor { id };
        Ok(x)
    }

    /// Boolean mask of elements of `self` that are nonzero.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([0i32, 5, -1]);
    /// assert_eq!(a.nonzero().to_vec::<bool>().unwrap(),
    ///     vec![false, true, true]);
    /// ```
    #[allow(clippy::missing_panics_doc)]
    #[must_use]
    pub fn nonzero(&self) -> Tensor {
        let y = Tensor::from(0).cast(self.dtype()).expand(self.resolve_shape()).unwrap();
        let id = RT.lock().binary(self.id, y.id, BOp::NotEq).unwrap();
        Tensor { id }
    }

    // ternary
    /// Ternary select: element-wise `self ? if_true : if_false` (using `self`
    /// as the boolean condition).
    ///
    /// # Note
    ///
    /// Exact and branchless: the winning arm's bits are copied, never
    /// multiplied, so `±inf` on the dead side stays dead (unlike arithmetic
    /// masking `cond * x + (1 - cond) * y`, which yields `NaN` on `0 * ±inf`).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let cond = Tensor::from([true, false]);
    /// let a = cond.select(Tensor::from([1i32, 2]), Tensor::from([3, 4])).unwrap();
    /// assert_eq!(a.to_vec::<i32>().unwrap(), vec![1, 4]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a dtype error if `self` is not bool, and a shape error if the
    /// tensors have non broadcastable shapes. The arms unify dtype and shape
    /// through broadcast; the cond keeps its bool dtype and is only
    /// shape-expanded.
    #[allow(clippy::missing_panics_doc)]
    pub fn select(&self, if_true: impl Into<Tensor>, if_false: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let if_true = if_true.into();
        let if_false = if_false.into();
        // The arms unify dtype and shape together; the bool cond keeps its
        // dtype and is only shape-expanded below (broadcasting a bool cond
        // through Tensor::broadcast would cast it away).
        let (if_true, if_false) = Tensor::broadcast(if_true, if_false)?;
        let (cond, if_true, if_false) = if self.rank() == 0 {
            // Scalar conds pass through; RT broadcasts them implicitly.
            (self.clone(), if_true, if_false)
        } else {
            // Full three-way broadcast (torch.where semantics: the result
            // follows the common shape, whichever side is bigger). Shape
            // only, never dtypes: the bool cond joins the broadcast
            // without being cast away.
            let (target, expand_cond, expand_arms) = Self::broadcast_shape(self, &if_true)?;
            let cond = if expand_cond {
                self.expand(target.iter())?
            } else {
                self.clone()
            };
            let (if_true, if_false) = if expand_arms {
                (if_true.expand(target.iter())?, if_false.expand(target.iter())?)
            } else {
                (if_true, if_false)
            };
            (cond, if_true, if_false)
        };
        // Bind plain ids first: a live RT guard must never overlap a
        // Tensor drop, and the temporaries drop at fall-out of scope.
        let (cid, tid, fid) = (cond.id, if_true.id, if_false.id);
        let nid = RT.lock().select(cid, tid, fid)?;
        Ok(Tensor { id: nid })
    }

    // loss functions
    /// Cross-entropy loss between this tensor (logits) and `target`.
    ///
    /// `target` may be class indices or one-hot; the class axis is inferred
    /// (0 for 1D inputs, 1 for 2D+). `reduction` selects `Mean` (scalar),
    /// `Sum` (scalar), or `None` (per-sample).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, Reduction};
    /// let logits = Tensor::from([[1.0f32, 2.0, 0.0]]);
    /// let loss = logits.cross_entropy(Tensor::from([1i32]), Reduction::Mean).unwrap();
    /// assert!((loss.item::<f32>() - 0.4076).abs() < 1e-3);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if `self` and `target` are incompatible.
    pub fn cross_entropy(&self, target: impl Into<Tensor>, reduction: Reduction) -> Result<Tensor, ZyxError> {
        let target = target.into();
        let classes_dim = if self.rank() <= 1 { 0 } else { 1 };
        let target = if self.resolve_shape() != target.resolve_shape() {
            target.unsqueeze(classes_dim)?.one_hot_along_dim(self.resolve_shape()[classes_dim as usize], classes_dim)?
        } else {
            target
        };
        let ln_softmax = self.ln_softmax([classes_dim])?;
        let per_sample = (-ln_softmax * target).sum([classes_dim])?;
        match reduction {
            Reduction::Mean => Ok(per_sample.mean_all()),
            Reduction::Sum => Ok(per_sample.sum_all()),
            Reduction::NoReduction => Ok(per_sample),
            _ => Err(ZyxError::ParseError("invalid reduction for cross_entropy, expected Mean, Sum, or None".into())),
        }
    }

    /// Negative log-likelihood loss between this tensor (log-probabilities)
    /// and `target` class indices, with optional `weight` and
    /// `ignore_index`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, Reduction};
    /// let logits = Tensor::from([[2.0f32, 1.0, 0.0]]);
    /// let loss = logits.nll_loss(
    ///     Tensor::from([1i32]), None, None, Reduction::Mean,
    /// ).unwrap();
    /// assert!((loss.item::<f32>() + 1.0).abs() < 1e-3);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the shapes are incompatible.
    #[allow(clippy::missing_panics_doc)]
    pub fn nll_loss(
        &self,
        target: impl Into<Tensor>,
        weight: Option<Tensor>,
        ignore_index: Option<i64>,
        reduction: Reduction,
    ) -> Result<Tensor, ZyxError> {
        let target = target.into();
        let classes_dim: Axis = if self.rank() <= 1 { 0 } else { 1 };
        let _n_classes = self.resolve_shape()[classes_dim as usize];

        let weight = match weight {
            Some(w) => w.gather(0, target.flatten(..)?)?.reshape(target.resolve_shape())?,
            None => Tensor::ones(target.resolve_shape(), self.dtype()),
        };

        let masked_weight = match ignore_index {
            Some(idx) => weight * target.ne(Tensor::from(idx))?,
            None => weight,
        };

        let idx = target.unsqueeze(classes_dim)?;
        let gathered = self.gather(classes_dim, idx)?;
        let gathered = gathered.squeeze([classes_dim]);
        let nll = (-gathered) * masked_weight.clone();

        match reduction {
            Reduction::Mean => Ok(nll.sum_all() / masked_weight.sum_all()),
            Reduction::Sum => Ok(nll.sum_all()),
            Reduction::NoReduction => Ok(nll),
            _ => Err(ZyxError::ParseError("invalid reduction for nll_loss".into())),
        }
    }

    /// CTC (Connectionist Temporal Classification) loss between this tensor
    /// (log-probabilities, shape `[T, C]`) and `targets` (class indices, shape
    /// `[L]`), using the forward-backward algorithm in log space. `blank` is
    /// the blank label index.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType, Reduction};
    /// let logp = Tensor::zeros([2, 2], DType::F32);
    /// let l = logp.ctc_loss(Tensor::from([0i32, 1]), 0, Reduction::Mean).unwrap();
    /// assert!(l.item::<f32>().is_finite());
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the input shapes or dtypes are incompatible.
    #[allow(clippy::missing_panics_doc)]
    pub fn ctc_loss(&self, targets: impl Into<Tensor>, blank: i64, reduction: Reduction) -> Result<Tensor, ZyxError> {
        let target = targets.into();
        let shape = self.resolve_shape();
        let t_dim = shape[0];
        let l_dim = target.resolve_shape()[0];
        let n_ext: usize = (2 * l_dim + 1).try_into().unwrap();
        let dtype = self.dtype();
        let neg_inf: f32 = -1e30;

        // Build extended labels: [blank, t0, blank, t1, ..., blank, tL-1, blank]
        let target_vals: Vec<i32> = target.cast(DType::I32).try_into()?;
        let mut ext_vals: Vec<i32> = Vec::with_capacity(n_ext);
        ext_vals.push(blank as i32);
        for &t in &target_vals {
            ext_vals.push(t);
            ext_vals.push(blank as i32);
        }
        let ext_labels = Tensor::from_vec(ext_vals, [n_ext as i64])?;

        // Gather extended log-probs: [T, 2L+1]
        let ext_labels_exp = ext_labels.expand([t_dim, n_ext as i64])?;
        let lp = self.gather(1, ext_labels_exp)?;

        // log_add helper: max(a,b) + ln(1 + exp(min(a,b) - max(a,b)))
        let log_add = |a: &Tensor, b: &Tensor| -> Tensor {
            let max_val = a.maximum(b).unwrap();
            let min_val = a.minimum(b).unwrap();
            max_val.clone() + ((min_val - &max_val).exp() + 1).ln()
        };

        let neg_inf_tensor = Tensor::full([n_ext as i64], neg_inf).cast(dtype);
        let neg_inf_val = Tensor::from(neg_inf).cast(dtype);

        // Initialize alpha[0]: [-inf, ..., -inf] with first two set.
        // The mask is bool (select requires a bool cond).
        let lp0 = lp.clone().slice(0..1)?.squeeze([0]);
        let init_vals: Vec<bool> = (0..n_ext).map(|i| i <= 1).collect();
        let init_mask = Tensor::from(init_vals);
        let alpha0 = init_mask.select(&lp0, &neg_inf_tensor)?;
        let mut alpha = vec![alpha0];

        // Skip mask: positions s >= 2 where ext_labels[s-2] != ext_labels[s]
        let labels_prev = ext_labels.clone().slice(0..((n_ext - 2) as i64))?;
        let labels_curr = ext_labels.clone().slice(2..(n_ext as i64))?;
        let skip_inner = labels_prev.ne(&labels_curr)?;
        let skip_mask = if n_ext >= 3 {
            let zeros_pad = Tensor::zeros([2], DType::Bool);
            let cat_tensors: Vec<&Tensor> = vec![&zeros_pad, &skip_inner];
            Tensor::cat(cat_tensors, 0)?
        } else {
            skip_inner
        };

        // Forward pass
        for t in 1..t_dim as usize {
            let alpha_prev = alpha.last().unwrap().clone();
            let lpt = lp.clone().slice((t as i64)..(t as i64 + 1))?.squeeze([0]);

            // Shift right by 1: pad with -inf on left
            let padded1 = alpha_prev.clone().pad([(1, 0)], neg_inf_val.clone())?;
            let shifted1 = padded1.slice(0..(n_ext as i64))?;

            // base = log_add(alpha_prev, shifted1) + lpt
            let base = log_add(&alpha_prev, &shifted1) + &lpt;

            // Shift right by 2: pad with -inf on left
            let padded2 = alpha_prev.clone().pad([(2, 0)], neg_inf_val.clone())?;
            let shifted2 = padded2.slice(0..(n_ext as i64))?;

            // skip = log_add(base, shifted2)
            let skip_val = log_add(&base, &shifted2);

            // alpha_t = select(skip_mask, skip_val, base)
            let alpha_t = skip_mask.clone().select(&skip_val, &base)?;
            alpha.push(alpha_t);
        }

        // Loss = -log_add(alpha[T-1, n_ext-2], alpha[T-1, n_ext-1])
        let last = alpha.last().unwrap();
        let last_two = last.slice((n_ext as i64 - 2)..(n_ext as i64))?;
        let a1 = last_two.clone().slice(0..1)?.squeeze([0]);
        let a2 = last_two.slice(1..2)?.squeeze([0]);
        let log_sum = log_add(&a1, &a2);

        match reduction {
            Reduction::Mean | Reduction::Sum => Ok(-log_sum),
            Reduction::NoReduction => Err(ZyxError::ParseError("CTC loss with 'NoReduction' reduction is not supported".into())),
            _ => Err(ZyxError::ParseError("invalid reduction for ctc_loss".into())),
        }
    }

    /// Triplet margin loss over `(anchor, positive, negative)` samples using the
    /// p-norm distance:
    ///
    /// `loss = max(d(anchor, positive) - d(anchor, negative) + margin, 0)`
    ///
    /// `self` is the anchor. Inputs are 2D `[N, D]` tensors.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, Reduction};
    /// let anchor = Tensor::from([[0.0f32, 0.0]]);
    /// let pos = Tensor::from([[0.1f32, 0.1]]);
    /// let neg = Tensor::from([[1.0f32, 1.0]]);
    /// let l = anchor.triplet_margin_loss(&pos, &neg, 0.5, 2, 1e-6, false, Reduction::Mean).unwrap();
    /// assert!((l.item::<f32>() - 0.0).abs() < 1e-3);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensors have incompatible shapes.
    #[allow(clippy::missing_panics_doc)]
    pub fn triplet_margin_loss(
        &self,
        positive: &Tensor,
        negative: &Tensor,
        margin: f32,
        p: i32,
        eps: f32,
        swap: bool,
        reduction: Reduction,
    ) -> Result<Tensor, ZyxError> {
        let anchor = self;
        let dtype = anchor.dtype();

        // Helper: p-norm distance along axis 1
        let dist = |a: &Tensor, b: &Tensor| -> Result<Tensor, ZyxError> {
            let diff = a - b;
            let abs_diff = diff.abs();
            let pow_p = abs_diff.pow(Tensor::from(p as f32))?;
            let sum_p = pow_p.sum([1])?;
            let eps_t = Tensor::from(eps).cast(dtype);
            let sum_p_eps = sum_p + eps_t;
            sum_p_eps.pow(Tensor::from(1.0 / p as f32))
        };

        let dist_pos = dist(anchor, positive)?;
        let dist_neg = dist(anchor, negative)?;

        let dist_pos_final = if swap {
            let dist_pn = dist(positive, negative)?;
            dist_pos.maximum(&dist_pn)?
        } else {
            dist_pos
        };

        let loss = (dist_pos_final - &dist_neg + Tensor::from(margin)).relu();

        match reduction {
            Reduction::Mean => Ok(loss.mean_all()),
            Reduction::Sum => Ok(loss.sum_all()),
            Reduction::NoReduction => Ok(loss),
            _ => Err(ZyxError::ParseError("invalid reduction for triplet_margin_loss".into())),
        }
    }

    /// Shrink the tensor, cropping it to the per-dimension `(start, end)`
    /// ranges in `dims`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1i32, 2, 3, 4, 5, 6]);
    /// let s = t.shrink([(2, 5)]).unwrap();
    /// assert_eq!(s.to_vec::<i32>().unwrap(), vec![3, 4, 5]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the ranges are invalid.
    pub fn shrink<I>(&self, dims: I) -> Result<Tensor, ZyxError>
    where
        I: IntoIterator<Item = (Dim, Dim)>,
        I::IntoIter: DoubleEndedIterator,
    {
        self.rpad_zeros(self.resolve_shape().into_iter().rev().zip(dims.into_iter().rev()).map(|(d, (s, e))| (-s, -(d - e))))
    }

    /// Convert `self` (class indices) into a one-hot tensor with `num_classes`
    /// columns, appending the dimension along the last axis. If `num_classes`
    /// is `0`, it is inferred from the max index in `self` (plus one).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([0i32, 2, 1]);
    /// assert_eq!(t.one_hot(3).to_vec::<i32>().unwrap(),
    ///     vec![1, 0, 0, 0, 0, 1, 0, 1, 0]);
    /// ```
    #[allow(clippy::missing_panics_doc)]
    #[must_use]
    pub fn one_hot(&self, num_classes: Dim) -> Tensor {
        let mut num_classes = num_classes;
        if num_classes == 0 {
            num_classes = (self.max_all() + 1).item::<i64>();
        }

        let dtype = self.dtype();
        self.unsqueeze(-1)
            .unwrap()
            .one_hot_along_dim(num_classes, -1)
            .unwrap()
            .select(Tensor::ones([1], dtype), Tensor::zeros([1], dtype))
            .unwrap()
    }

    /// Convert `self` (class indices) into a one-hot tensor along `dim`, with
    /// `num_classes` positions. The one-hot axis must already exist in `self`
    /// (callers append it first, e.g. via `unsqueeze(-1)`); the comparison
    /// broadcasts `arange` over the remaining axes.
    ///
    /// # Errors
    ///
    /// Returns a dtype error if `self` is not an integer tensor.
    pub(crate) fn one_hot_along_dim(&self, num_classes: Dim, dim: Axis) -> Result<Tensor, ZyxError> {
        if !self.dtype().is_int() {
            return Err(ZyxError::dtype_error(
                format!("_one_hot_along_dim expects integer index tensor, got {:?}", self.dtype()).into(),
            ));
        }

        let rank = self.rank();
        let dim = if dim < 0 { rank as Axis + dim } else { dim };
        let offset = rank as Axis - dim - 1;

        let dt = if num_classes > i32::MAX as i64 {
            DType::I64
        } else {
            DType::I32
        };

        let arange = Tensor::arange(0, num_classes, 1)?.cast(dt);

        // Reshape to [num_classes, 1, 1, ..., 1] with `offset` ones
        let mut new_shape: Vec<Dim> = vec![num_classes];
        new_shape.extend(vec![1; offset as usize]);
        let arange = arange.reshape(new_shape)?;

        // Broadcast and compare
        self.equal(&arange)
    }

    /// Element-wise L1 (absolute difference) loss between `self` and `target`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, Reduction};
    /// let a = Tensor::from([1.0f32, 2.0, 3.0]);
    /// let b = Tensor::from([2.0f32, 3.0, 4.0]);
    /// assert_eq!(a.l1_loss(b, Reduction::NoReduction).to_vec::<f32>().unwrap(), vec![1.0f32, 1.0, 1.0]);
    /// ```
    #[must_use]
    pub fn l1_loss(&self, target: impl Into<Tensor>, reduction: Reduction) -> Tensor {
        let loss = (self - target).abs();
        match reduction {
            Reduction::Mean => loss.mean_all(),
            Reduction::Sum => loss.sum_all(),
            Reduction::NoReduction => loss,
            _ => todo!("l1_loss with this reduction"),
        }
    }

    /// Mean squared error loss between `self` and `target` (scalar mean of
    /// squared differences).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([2.0f32, 3.0]);
    /// let b = Tensor::from([4.0f32, 5.0]);
    /// assert!((a.mse_loss(b).unwrap().item::<f32>() - 4.0).abs() < 1e-6);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensors have non broadcastable shapes.
    #[track_caller]
    pub fn mse_loss(&self, target: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let (x, y) = Tensor::broadcast(self, target)?;
        let id = RT.lock().binary(x.id, y.id, BOp::Sub)?;
        let x = Tensor { id };
        Ok((x.clone() * x).mean_all())
    }

    /// Binary cross-entropy loss between `self` (clamped to `[eps, 1-eps]`)
    /// and `target`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let x = Tensor::from([0.9f32, 0.1]);
    /// let t = Tensor::from([1.0f32, 0.0]);
    /// let l = x.bce_loss(t, 1e-6).unwrap();
    /// assert!((l.item::<f32>() - 0.1054).abs() < 1e-3);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensors are not broadcastable.
    #[track_caller]
    pub fn bce_loss(&self, target: impl Into<Tensor>, eps: f32) -> Result<Tensor, ZyxError> {
        let target: Tensor = target.into();
        let x: Tensor = self.clamp(eps, 1.0 - eps)?;
        let temp: Tensor = 1 - &x;
        let loss: Tensor = -(&target * x.ln() + (1 - &target) * temp.ln());
        Ok(loss.mean_all())
    }

    /// Cosine similarity between `self` and `rhs` (dot product over the
    /// product of Euclidean norms), with `eps` guarding against zero norms.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, Reduction};
    /// let a = Tensor::from([1.0f32, 2.0, 3.0]);
    /// let b = Tensor::from([4.0f32, 5.0, 6.0]);
    /// let s = a.cosine_similarity(b, Tensor::from([1e-9f32]), Reduction::Sum).unwrap();
    /// assert!((s.item::<f32>() - 0.9747).abs() < 1e-4);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensors are not broadcastable, or a
    /// parse error if `reduction` is not `Sum` or `Mean`.
    pub fn cosine_similarity(
        &self,
        rhs: impl Into<Tensor>,
        eps: impl Into<Tensor>,
        reduction: Reduction,
    ) -> Result<Tensor, ZyxError> {
        let rhs: Tensor = rhs.into();
        let eps: Tensor = eps.into();
        let axes: Vec<Axis> = (0..self.rank() as Axis).collect();
        match reduction {
            Reduction::Sum | Reduction::Mean => {
                let dot = (self * &rhs).sum(axes.clone())?;
                let nx = (self * self).sum(axes.clone())?.sqrt();
                let ny = (&rhs * &rhs).sum(axes)?.sqrt();
                let denom = nx * ny;
                let denom = denom.cmplt(eps.clone())?.select(eps, denom)?;
                Ok(dot / denom)
            }
            _ => Err(ZyxError::ParseError("invalid reduction for cosine_similarity, expected Sum or Mean".into())),
        }
    }

    // misc
    /// Flatten the tensor, joining the range of `axes` into a single dimension.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([[1i32, 2], [3, 4]]);
    /// assert_eq!(t.flatten(0..1).unwrap().shape(), [2, 2]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the axis range is invalid.
    pub fn flatten(&self, axes: impl RangeBounds<Axis>) -> Result<Tensor, ZyxError> {
        let rank = self.rank();
        let start_dim = into_axis(
            match axes.start_bound() {
                Bound::Included(dim) => *dim,
                Bound::Excluded(dim) => *dim + 1,
                Bound::Unbounded => 0,
            },
            rank as UAxis,
        )?;
        let end_dim = into_axis(
            match axes.end_bound() {
                Bound::Included(dim) => *dim,
                Bound::Excluded(dim) => *dim - 1,
                Bound::Unbounded => -1,
            },
            rank as UAxis,
        )? + 1;
        // The joined dim is a SYMBOLIC product (mul chain over the dim
        // expression tensors) so a variable-backed seq dim stays symbolic.
        let symbolic = self.shape();
        let mut dim_iter = symbolic[start_dim as usize..end_dim as usize].iter();
        let mut dim = match dim_iter.next() {
            Some(d) => d.clone(),
            None => Tensor::from(1),
        };
        for d in dim_iter {
            let id = RT.lock().binary(dim.id, d.id, BOp::Mul).expect("flatten: failed to build symbolic mul chain");
            dim = Tensor { id };
        }
        let new_shape: Vec<Tensor> = symbolic[..start_dim as usize]
            .iter()
            .cloned()
            .chain(std::iter::once(dim))
            .chain(symbolic[end_dim as usize..].to_vec())
            .collect();
        self.reshape(new_shape)
    }

    /// Concatenate a list of tensors along `axis`.
    ///
    /// All input tensors must have matching shapes except along `axis`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([[1i32, 2], [3, 4]]);
    /// let b = Tensor::from([[5, 6], [7, 8]]);
    /// let c = Tensor::cat([&a, &b], 0).unwrap();
    /// assert_eq!(c.to_vec::<i32>().unwrap(),
    ///     vec![1, 2, 3, 4, 5, 6, 7, 8]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensors cannot be concatenated along the
    /// axis.
    #[track_caller]
    pub fn cat<'a>(tensors: impl IntoIterator<Item = &'a Tensor>, axis: Axis) -> Result<Tensor, ZyxError> {
        let tensors: Vec<&Tensor> = tensors.into_iter().collect();
        if tensors.len() < 2 {
            return Err(ZyxError::shape_error("Cat requires two or more tensors.".into()));
        }
        let shape = tensors[0].resolve_shape();
        let rank = shape.len();
        let dim: usize = (if axis < 0 {
            axis + Axis::try_from(rank).unwrap()
        } else {
            axis
        })
        .try_into()
        .unwrap();
        // Dimension check (user side — resolve, concrete comparison)
        for tensor in &tensors {
            for (i, (d1, d2)) in shape.iter().zip(tensor.resolve_shape().iter()).enumerate() {
                if i != dim && *d1 != *d2 {
                    return Err(ZyxError::shape_error("Cannot concatenate these tensors.".into()));
                }
            }
        }
        // Fast path, matching tinygrad: when every input has the same width
        // along `dim`, concatenation is a stack on a new axis followed by
        // merging that axis with `dim`. One `Stack` node and one store instead
        // of one full-width zero-padded tensor per input summed together, so
        // the fused kernel stays proportional to the graph rather than to
        // (inputs x output width).
        if tensors.iter().all(|t| t.resolve_shape()[dim] == shape[dim]) {
            let stacked = Tensor::stack_axis(tensors.iter().copied(), dim as Axis)?;
            return stacked.flatten(dim as Axis..=dim as Axis + 1);
        }
        // Computation stays SYMBOLIC: the output cat-dim is the sum of the
        // inputs' dim tensors, and each input's offset is a prefix sum of the
        // same expressions — no resolved lengths are baked anywhere. Each
        // input is zero-padded along `axis` to the total length, then the
        // padded views are summed.
        let dim_t = |t: &Tensor| -> Tensor { t.shape()[dim].clone() };
        let mut total = Tensor::from(0i64);
        for t in &tensors {
            total = total + dim_t(t);
        }
        let mut lp = Tensor::from(0i64);
        let mut res: Option<Tensor> = None;
        for tensor in &tensors {
            let padded = tensor.pad_zeros_axis(dim as UAxis, lp.clone(), total.clone())?;
            res = Some(match res {
                Some(r) => r + padded,
                None => padded,
            });
            lp = lp + dim_t(tensor);
        }
        Ok(res.unwrap())
    }

    /// Remove size-1 dimensions from `self`, optionally restricted to `axes`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::zeros([1i64, 3, 1], DType::F32);
    /// assert_eq!(t.squeeze([0, 2]).shape(), [3]);
    /// ```
    #[allow(clippy::missing_panics_doc)]
    #[must_use]
    pub fn squeeze(&self, axes: impl IntoIterator<Item = Axis>) -> Tensor {
        // The drop decision needs concrete values (`d != 1` must hold to
        // remove an axis), but the KEPT dims must be propagated SYMBOLICALLY
        // from the dim-expression tensors — rebuilding them from resolved
        // `Dim`s would bake variable-backed dims into fresh constants,
        // cutting downstream consumers off the shared variable handle
        // (they would replay a const instead of the variable arg).
        let resolved = self.resolve_shape();
        let symbolic = self.shape();
        let mut naxes = Vec::new();
        for axis in axes.into_iter().take(resolved.len()) {
            if let Ok(axis) = into_axis(axis, resolved.len() as UAxis) {
                naxes.push(axis as usize);
            }
        }
        let mut new_shape = Vec::new();
        for (a, &d) in resolved.iter().enumerate() {
            if d != 1 || !naxes.contains(&a) {
                new_shape.push(symbolic[a].clone());
            }
        }
        if new_shape.is_empty() {
            new_shape = vec![Tensor::from(1)];
        }
        self.reshape(new_shape).unwrap()
    }

    /// Insert a new size-1 dimension at position `dim` (negative counts from
    /// the end).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::zeros([2i64, 3], DType::I8);
    /// assert_eq!(t.unsqueeze(1).unwrap().shape(), [2, 1, 3]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if `dim` is out of range.
    #[allow(clippy::missing_panics_doc)]
    pub fn unsqueeze(&self, dim: Axis) -> Result<Tensor, ZyxError> {
        let rank = self.rank() as usize;
        // Dims stay SYMBOLIC — only fresh 1 constants are inserted.
        let symbolic = self.shape();
        if dim < 0 {
            if -dim > (rank + 1) as Axis {
                return Err(ZyxError::shape_error(format!("Unsqueeze dim {dim} is not possible on rank {rank} tensor.").into()));
            }
            let pos = usize::try_from(-dim).unwrap();
            let pos = rank - pos + 1;
            let new_shape: Vec<Tensor> =
                symbolic[..pos].iter().cloned().chain(std::iter::once(Tensor::from(1))).chain(symbolic[pos..].to_vec()).collect();
            self.reshape(new_shape)
        } else {
            let pos = usize::try_from(dim).unwrap();
            if pos > rank {
                return Err(ZyxError::shape_error(format!("Unsqueeze dim {dim} is not possible on rank {rank} tensor.").into()));
            }
            let new_shape: Vec<Tensor> =
                symbolic[..pos].iter().cloned().chain(std::iter::once(Tensor::from(1))).chain(symbolic[pos..].to_vec()).collect();
            self.reshape(new_shape)
        }
    }

    /// Index of the maximum element (flattened, 1D).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1i32, 5, 3]);
    /// assert_eq!(t.argmax().item::<i32>(), 1);
    /// ```
    #[allow(clippy::missing_panics_doc)]
    #[must_use]
    pub fn argmax(&self) -> Tensor {
        self.flatten(..).unwrap().argmax_impl(0, false).unwrap()
    }

    /// Index of the maximum element along `axis` (shape with that axis removed).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([[1i32, 5], [3, 9]]);
    /// let a = t.argmax_axis(1).unwrap();
    /// assert_eq!(a.to_vec::<i32>().unwrap(), vec![1, 1]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the axis is out of bounds.
    pub fn argmax_axis(&self, axis: Axis) -> Result<Tensor, ZyxError> {
        let rank = self.rank();
        let _ = into_axis(axis, rank as UAxis)?;
        self.argmax_impl(axis, false)
    }

    /// Sort the tensor along `axis`, returning sorted values and indices.
    ///
    /// Uses bitonic sort (same algorithm as tinygrad).
    ///
    /// # Errors
    ///
    /// Returns a shape error if the axis is out of bounds.
    pub fn sort(&self, axis: Axis, descending: bool) -> Result<(Tensor, Tensor), ZyxError> {
        let rank = self.rank();
        let uaxis = into_axis(axis, rank as UAxis)?;
        let shape = self.resolve_shape();
        let orig_len = shape[uaxis as usize];

        if orig_len <= 1 {
            let indices = Tensor::zeros(self.resolve_shape(), DType::I32);
            return Ok((self.clone(), indices));
        }

        // Pad to power of 2
        let n_stages = ((orig_len - 1) as u32).ilog2() + 1;
        let padded_len = 1i64 << n_stages;
        let pad_amount = padded_len - orig_len;

        let pad_value = if descending {
            match self.dtype() {
                DType::F32 => Tensor::from(f32::NEG_INFINITY),
                _ => Tensor::from(i32::MIN),
            }
        } else {
            match self.dtype() {
                DType::F32 => Tensor::from(f32::INFINITY),
                _ => Tensor::from(i32::MAX),
            }
        };

        // Pad along the axis
        let mut pad_iter = Vec::new();
        for i in 0..rank {
            if i as usize == uaxis as usize {
                pad_iter.push((Tensor::from(0i64), Tensor::from(pad_amount)));
            } else {
                pad_iter.push((Tensor::from(0i64), Tensor::from(0i64)));
            }
        }
        let x = self.pad(pad_iter, pad_value)?;

        // Reshape to (2,)*n_stages along the sort dimension
        let mut unflatten_shape = Vec::new();
        for i in 0..rank {
            if i as usize == uaxis as usize {
                unflatten_shape.resize(unflatten_shape.len() + n_stages as usize, 2i64);
            } else {
                unflatten_shape.push(shape[i as usize]);
            }
        }
        let mut x = x.reshape(unflatten_shape)?;

        // Bitonic sort stages (tinygrad's bitonic network)
        for stage in 1..=n_stages {
            if stage != n_stages {
                // Flip the green box so its arrows point the same way as blue.
                let crossover_dim = uaxis + n_stages - stage - 1;
                let splits = x.split([1, 1], crossover_dim as isize)?;
                let (blue_box, green_box) = (splits[0].clone(), splits[1].clone());
                let flip_count = stage + (rank as UAxis - uaxis);
                let flip_axes: Vec<Axis> = (1..=flip_count).map(|i| -(i as Axis)).collect();
                let green_flipped = green_box.flip(flip_axes)?;
                x = Tensor::cat(&[blue_box, green_flipped], crossover_dim as Axis)?.contiguous()?;
            }

            // Substages: compare and swap
            for substage in (0..stage).rev() {
                let partner_dim = uaxis + n_stages - substage - 1;
                let splits = x.split([1, 1], partner_dim as isize)?;
                let x_top = splits[0].clone();
                let x_bottom = splits[1].clone();

                let x_larger = x_top.maximum(x_bottom.clone())?;
                let x_smaller = x_top.minimum(x_bottom)?;

                if descending {
                    x = Tensor::cat(&[x_larger, x_smaller], partner_dim as Axis)?.contiguous()?;
                } else {
                    x = Tensor::cat(&[x_smaller, x_larger], partner_dim as Axis)?.contiguous()?;
                }
            }

            if stage != n_stages {
                // Flip wires back to undo the crossover.
                let crossover_dim = uaxis + n_stages - stage - 1;
                let splits = x.split([1, 1], crossover_dim as isize)?;
                let (blue_box, flipped_green_box) = (splits[0].clone(), splits[1].clone());
                let flip_count = stage + (rank as UAxis - uaxis);
                let flip_axes: Vec<Axis> = (1..=flip_count).map(|i| -(i as Axis)).collect();
                let green_unflipped = flipped_green_box.flip(flip_axes)?;
                x = Tensor::cat(&[blue_box, green_unflipped], crossover_dim as Axis)?;
            }
        }

        // Flatten back and shrink to original size
        let mut flatten_shape = Vec::new();
        for i in 0..rank {
            if i as usize == uaxis as usize {
                flatten_shape.push(padded_len);
            } else {
                flatten_shape.push(shape[i as usize]);
            }
        }
        let x = x.reshape(flatten_shape)?;

        // Shrink to original size by taking the first orig_len elements along the axis
        let x = x.narrow(uaxis as Axis, Tensor::from(0i64), Tensor::from(orig_len))?;

        // Compute indices for sorted values (following tinygrad's approach)
        // Create triangular mask: _tri(orig_len, orig_len, 1).logical_not()
        let mask = Tensor::tri(orig_len, orig_len, 1, DType::Bool).not();

        // Reshape mask: (None, None) + (1,)*(ndim-dim-1)
        let mut mask_shape = vec![orig_len, orig_len];
        let extra_dims = (rank as usize).saturating_sub(uaxis as usize + 1);
        mask_shape.extend(std::iter::repeat_n(1, extra_dims));
        let mask = mask.reshape(mask_shape)?;

        // Compute counts function: (mask & t.unsqueeze(dim).eq(t.unsqueeze(dim+1))).sum(dim+1)
        let compute_counts = |t: &Tensor| -> Result<Tensor, ZyxError> {
            let t1 = t.unsqueeze(uaxis as Axis)?;
            let t2 = t.unsqueeze((uaxis + 1) as Axis)?;
            let eq = t1.equal(t2)?;
            let and = mask.logical_and(eq)?;
            and.cast(DType::I64).sum([(uaxis + 1) as Axis])
        };

        let count_orig = compute_counts(self)?;
        let count_sorted = compute_counts(&x)?;

        // cond = self.unsqueeze(dim+1).eq(x.unsqueeze(dim)) & count_orig.unsqueeze(dim+1).eq(count_sorted.unsqueeze(dim))
        let self_unsqueezed = self.unsqueeze((uaxis + 1) as Axis)?;
        let x_unsqueezed = x.unsqueeze(uaxis as Axis)?;
        let cond1 = self_unsqueezed.equal(x_unsqueezed)?;

        let count_orig_unsqueezed = count_orig.unsqueeze((uaxis + 1) as Axis)?;
        let count_sorted_unsqueezed = count_sorted.unsqueeze(uaxis as Axis)?;
        let cond2 = count_orig_unsqueezed.equal(count_sorted_unsqueezed)?;

        let cond = cond1.logical_and(cond2)?;

        // idx = self.arange(orig_len).reshape(tuple(orig_len if i == dim else 1 for i in range(x.ndim)))
        let mut idx_shape = vec![1i64; rank as usize];
        idx_shape[uaxis as usize] = orig_len;
        let idx = Tensor::arange(0i64, orig_len, 1i64)?.reshape(idx_shape)?;

        // idx = (cond * idx.unsqueeze(dim+1)).sum(dim)
        let idx_unsqueezed = idx.unsqueeze((uaxis + 1) as Axis)?;
        let cond_cast = cond.cast(DType::I64);
        let idx = (cond_cast * idx_unsqueezed).sum([uaxis as Axis])?;

        Ok((x, idx.cast(DType::I32)))
    }

    /// Return the top-k values and indices along `axis`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([[1i32, 5], [3, 9]]);
    /// let (values, indices) = t.topk(1, 1).unwrap();
    /// assert_eq!(values.to_vec::<i32>().unwrap(), vec![5, 9]);
    /// assert_eq!(indices.to_vec::<i32>().unwrap(), vec![1, 1]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the axis is out of bounds or k is invalid.
    pub fn topk(&self, k: i64, axis: Axis) -> Result<(Tensor, Tensor), ZyxError> {
        let rank = self.rank();
        let uaxis = into_axis(axis, rank as UAxis)?;
        let shape = self.resolve_shape();
        let dim_size = shape[uaxis as usize];

        if k < 1 || k > dim_size {
            return Err(ZyxError::shape_error(format!("topk: k must be between 1 and {dim_size}, got {k}").into()));
        }

        // Sort in descending order
        let (sorted_values, sorted_indices) = self.sort(axis, true)?;

        // Take the first k elements along the axis
        let values = sorted_values.narrow(uaxis as Axis, Tensor::from(0i64), Tensor::from(k))?;
        let indices = sorted_indices.narrow(uaxis as Axis, Tensor::from(0i64), Tensor::from(k))?;

        Ok((values, indices))
    }

    /// Argmax
    fn argmax_impl(&self, axis: Axis, keepdim: bool) -> Result<Tensor, ZyxError> {
        // max values along the axis
        let max_vals = self.max_keepdim([axis])?;

        // mask where values equal the max
        let mask = self.equal(max_vals)?;

        // correct axis
        let shape = self.resolve_shape();
        let uaxis = into_axis(axis, shape.len() as UAxis)?;

        // create a range tensor [0, 1, 2, ...] along the axis
        let range = Tensor::arange(0, shape[uaxis as usize] as i32, 1)?;
        let mut reshape_shape = vec![1; shape.len()];
        reshape_shape[uaxis as usize] = shape[uaxis as usize];
        let reshaped_range = range.reshape(reshape_shape)?;

        // mask * range -> positions of max values. Non-max positions carry
        // N (larger than any valid index) so min selects the FIRST maximum,
        // matching torch/numpy first-wins tie-breaking (max would pick last).
        let n = shape[uaxis as usize] as i32;
        let m = mask.cast(DType::I32);
        let idx = m.clone() * reshaped_range + (Tensor::from(1i32) - m) * n;

        // min along axis gives argmax
        let res = if keepdim { idx.min_keepdim([axis])? } else { idx.min([axis])? };

        Ok(res.cast(DType::I32))
    }

    /// Stack the input tensors along a new `dim` axis (each gets a size-1 dim
    /// at `dim`).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([[1i32, 2], [3, 4]]);
    /// let b = Tensor::from([[5, 6], [7, 8]]);
    /// let c = Tensor::stack_axis([&a, &b], 0).unwrap();
    /// assert_eq!(c.to_vec::<i32>().unwrap().len(), 8);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensors have mismatching shapes.
    ///
    /// # See also
    ///
    /// [`unsqueeze`](Tensor::unsqueeze), [`cat`](Tensor::cat)
    #[allow(clippy::missing_panics_doc)]
    pub fn stack_axis<'a>(tensors: impl IntoIterator<Item = &'a Tensor>, dim: Axis) -> Result<Tensor, ZyxError> {
        let tensors: Vec<Tensor> = tensors.into_iter().cloned().collect();
        let ret = Tensor::stack(&tensors)?;
        let rank = ret.rank();
        let dim = into_axis(dim, rank as UAxis)?;
        if dim == 0 {
            Ok(ret)
        } else {
            let axes: Vec<Axis> = (1..=dim as Axis).chain(0..1).chain((dim as Axis + 1)..rank as Axis).collect();
            ret.permute(axes)
        }
    }

    /// Stack the given (identically-shaped) tensors along a new leading axis.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([1i32, 2, 3]);
    /// let b = Tensor::from([4, 5, 6]);
    /// let c = Tensor::stack(&[a.clone(), b]).unwrap();
    /// assert_eq!(c.to_vec::<i32>().unwrap().len(), 6);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensors have mismatching shapes.
    pub fn stack(tensors: &[Tensor]) -> Result<Tensor, ZyxError> {
        if tensors.is_empty() {
            return Err(ZyxError::shape_error("stack: empty".into()));
        }
        if tensors.len() == 1 {
            let id = RT.lock().stack(std::slice::from_ref(&tensors[0].id))?;
            return Ok(Tensor { id });
        }
        let ids: Vec<OpId> = tensors.iter().map(|x| x.id).collect();
        let mut rt = RT.lock();
        let first_shape = rt.resolve_shape(ids[0]);
        for &id in &ids {
            let shape = rt.resolve_shape(id);
            if shape != first_shape {
                return Err(ZyxError::shape_error(
                    format!("stack: all shapes must match, got {first_shape:?} and {shape:?}").into(),
                ));
            }
        }
        let id = rt.stack(&ids)?;
        Ok(Tensor { id })
    }

    /// Split `self` into sub-tensors of the given `sizes` along `axis`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1i32, 2, 3, 4, 5, 6]);
    /// let parts = t.split([2, 3, 1], 0).unwrap();
    /// assert_eq!(parts.len(), 3);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if `sizes` do not sum to the axis length.
    #[allow(clippy::missing_panics_doc)]
    pub fn split(&self, sizes: impl IntoIterator<Item = impl Into<Tensor>>, axis: isize) -> Result<Vec<Tensor>, ZyxError> {
        // assert all_int(self.shape), f"does not support symbolic shape {self.shape}"
        // dim = self._resolve_dim(dim)
        // if isinstance(sizes, int): sizes = [min(sizes, self.shape[dim]-i) for i in range(0, max(1, self.shape[dim]), max(1, sizes))]
        // assert sum(sizes) == self.shape[dim], f"expect sizes to sum exactly to {self.shape[dim]}, but got {sum(sizes)}"
        // return tuple(self[sl] for sl in [tuple([slice(None)]*dim + [slice(sum(sizes[:i]), sum(sizes[:i + 1]))]) for i in range(len(sizes))])
        let sizes: Vec<Dim> = sizes.into_iter().map(|s| s.into().item::<i64>()).collect();
        let shape = self.resolve_shape();
        let rank = shape.len();
        let dim: usize = usize::try_from(if axis < 0 {
            axis + isize::try_from(rank).unwrap()
        } else {
            axis
        })
        .unwrap();
        if sizes.iter().sum::<Dim>() != shape[dim] {
            return Err(ZyxError::shape_error(
                format!(
                    "Sizes must sum exactly to {}, but got {:?}, which sums to {}",
                    shape[dim],
                    sizes,
                    sizes.iter().sum::<Dim>()
                )
                .into(),
            ));
        }

        let mut res = Vec::new();
        let mut acc_size: i64 = 0;
        for size in sizes {
            let mut index = Vec::new();
            for &d in shape.iter().take(dim) {
                index.push(0..d);
            }
            index.push(acc_size..acc_size + size);
            //println!("Index {index:?}");
            res.push(self.slice(index)?);
            acc_size += size;
        }
        Ok(res)
    }

    /// Replace elements of `self` with `value` where `mask` is true.
    ///
    /// # Note
    ///
    /// Delegates to [`Tensor::select`], whose ternary kernel moves the winning
    /// arm's bits (`cmov`) instead of multiplying them: `±inf` on the dead
    /// side stays dead, so a `-inf` fill is exact.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([1i32, 2, 3]);
    /// let m = Tensor::from([false, true, false]);
    /// assert_eq!(a.masked_fill(m, 0i32).unwrap().to_vec::<i32>().unwrap(),
    ///     vec![1, 0, 3]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if `self` and `mask` are not broadcastable.
    pub fn masked_fill(&self, mask: impl Into<Tensor>, value: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        mask.into().select(value, self.clone())
    }

    /// Triangular mask: `arange(r).unsqueeze(-1) + diagonal <= arange(c)`.
    /// Returns a boolean tensor of shape `[r, c]` where elements on and below
    /// the diagonal are `true`.
    #[must_use]
    #[track_caller]
    fn tri(r: impl Into<Tensor>, c: impl Into<Tensor>, diagonal: impl Into<Tensor>, _dtype: DType) -> Tensor {
        let r = r.into();
        let c = c.into();
        let diagonal = diagonal.into();
        // Create row indices [r, 1] and column indices [1, c]
        let row = Tensor::arange(0i64, r.clone().item::<Dim>(), 1i64).unwrap().unsqueeze(-1).unwrap();
        let col = Tensor::arange(0i64, c.clone().item::<Dim>(), 1i64).unwrap();
        // Return (row + diagonal) <= col as boolean, matching tinygrad's _tri
        (row + diagonal).cmple(col).unwrap()
    }

    /// Upper-triangular part of `self` (elements on/above `diagonal` kept, rest
    /// zeroed).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([[1i32, 2, 3], [4, 5, 6]]);
    /// let u = a.triu(0).unwrap().to_vec::<i32>().unwrap();
    /// assert_eq!(u, vec![1, 2, 3, 0, 5, 6]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensor rank is less than 2.
    pub fn triu(&self, diagonal: i64) -> Result<Tensor, ZyxError> {
        //return Tensor._tri(self.shape[-2], self.shape[-1], diagonal=diagonal, device=self.device, dtype=dtypes.bool).where(self, self.zeros_like())
        let [r, c] = self.rdims::<2>()?;
        Tensor::tri(r.item::<Dim>(), c.item::<Dim>(), diagonal, DType::Bool).select(self, Tensor::zeros_like(self))
    }

    /// Lower-triangular part of `self` (elements on/below `diagonal` kept, rest
    /// zeroed).
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let a = Tensor::from([[1i32, 2, 3], [4, 5, 6]]);
    /// let l = a.tril(0).unwrap().to_vec::<i32>().unwrap();
    /// assert_eq!(l, vec![1, 0, 0, 4, 5, 0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensor rank is less than 2.
    pub fn tril(&self, diagonal: i64) -> Result<Tensor, ZyxError> {
        //return Tensor._tri(self.shape[-2], self.shape[-1], diagonal=diagonal+1, device=self.device, dtype=dtypes.bool).where(self.zeros_like(), self)
        let [r, c] = self.rdims::<2>()?;
        Tensor::tri(r.item::<Dim>(), c.item::<Dim>(), diagonal + 1, DType::Bool).select(Tensor::zeros_like(self), self)
    }

    /// Strided pooling over the last two dimensions using the given
    /// `kernel_size`, `stride`, and `dilation`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let x = Tensor::from([[1.0f32, 2.0, 3.0, 4.0],
    ///                        [5.0, 6.0, 7.0, 8.0],
    ///                        [9.0, 10.0, 11.0, 12.0],
    ///                        [13.0, 14.0, 15.0, 16.0]]);
    /// let p = x.pool([2, 2], [2, 2], [1, 1]).unwrap();
    /// assert_eq!(p.to_vec::<f32>().unwrap().len(), 16);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the pooling parameters are incompatible.
    #[allow(clippy::missing_panics_doc)]
    pub fn pool(
        &self,
        kernel_size: impl IntoIterator<Item = impl Into<Tensor>>,
        stride: impl IntoIterator<Item = impl Into<Tensor>>,
        dilation: impl IntoIterator<Item = impl Into<Tensor>>,
    ) -> Result<Tensor, ZyxError> {
        // What a complex function ...
        let k_: Vec<Dim> = kernel_size.into_iter().map(|s| s.into().item::<i64>()).collect();
        let stride: Vec<Dim> = stride.into_iter().map(|s| s.into().item::<i64>()).collect();
        let dilation: Vec<Dim> = dilation.into_iter().map(|s| s.into().item::<i64>()).collect();

        let shape = self.resolve_shape();
        let rank = shape.len();

        let s_: Vec<Dim> = if stride.len() == 1 {
            vec![stride[0]; k_.len()]
        } else {
            stride
        };
        let d_: Vec<Dim> = if dilation.len() == 1 {
            vec![dilation[0]; k_.len()]
        } else {
            dilation
        };
        let i_ = &shape[rank - k_.len()..];
        let o_: Vec<Dim> =
            (i_, d_.iter(), k_.iter(), s_.iter()).zip().map(|(i, d, k, s)| (*i - *d * (*k - 1) + *s - 1) / *s).collect();
        //println!("s_ {s_:?}, d_ {d_:?}, i_ {i_:?} o_ {o_:?}");
        let repeats: Vec<Dim> = repeat_n(1, rank - k_.len())
            .chain(
                k_.iter().copied().zip(i_.iter().copied()).zip(d_.iter().copied()).map(|((k, i), d)| (k * (i + d) + i - 1) / i),
            )
            .collect();
        //println!("repeats {repeats:?}");
        let pad_b: Vec<Range<i64>> = shape[..rank - k_.len()].iter().map(|&d| 0..d).collect();
        let sh_b: Vec<Dim> = shape[..rank - k_.len()].into();
        let mut xup = self.repeat(repeats)?;

        // dilation
        //println!("{xup:?} before padding");
        let padding: Vec<Range<i64>> = pad_b
            .iter()
            .cloned()
            .chain(k_.iter().copied().zip(i_.iter().copied()).zip(d_.iter().copied()).map(|((k, i), d)| 0..(k * (i + d))))
            .collect();
        //println!("Padding {padding:?}");
        xup = xup.slice(padding)?;
        //println!("{xup} padded");
        let sh: Vec<Dim> = sh_b
            .iter()
            .copied()
            .chain(k_.iter().copied().zip(i_.iter().copied()).zip(d_.iter().copied()).flat_map(|((k, i), d)| [k, i + d]))
            .collect();
        //println!("Reshape {sh:?}");
        xup = xup.reshape(sh)?;

        // stride
        // padding = noop_ + flatten(((0,k), (0,o*s)) for k,o,s in zip(k_, o_, s_))
        // xup = xup.shrink(padding)
        let padding: Vec<Range<i64>> = pad_b
            .iter()
            .cloned()
            .chain(
                k_.iter().copied().zip(o_.iter().copied()).zip(s_.iter().copied()).flat_map(|((k, o), s)| [(0..k), (0..(o * s))]),
            )
            .collect();
        xup = xup.slice(padding)?;
        // sh = noop_ + flatten((k,o,s) for k,o,s in zip(k_, o_, s_))
        // xup = xup.reshape(sh)
        let sh: Vec<Dim> = sh_b
            .iter()
            .copied()
            .chain(k_.iter().copied().zip(o_.iter().copied()).zip(s_.iter().copied()).flat_map(|((k, o), s)| [k, o, s]))
            .collect();
        xup = xup.reshape(sh)?;
        // padding = noop_ + flatten(((0,k), (0,o), (0,1)) for k,o in zip(k_, o_))
        // xup = xup.shrink(padding)
        let padding: Vec<Range<i64>> = pad_b
            .iter()
            .cloned()
            .chain(k_.iter().copied().zip(o_.iter().copied()).flat_map(|(k, o)| [(0..k), (0..o), (0..1)]))
            .collect();
        xup = xup.slice(padding)?;
        // sh = noop_ + flatten((k,o) for k,o in zip(k_, o_))
        // xup = xup.reshape(sh)
        let sh: Vec<Dim> =
            sh_b.iter().copied().chain(k_.iter().copied().zip(o_.iter().copied()).flat_map(Into::<[Dim; 2]>::into)).collect();
        xup = xup.reshape(sh)?;

        // xup.permute(*range(len(noop_)), *[len(noop_)+i*2+1 for i in range(len(i_))], *[len(noop_)+i*2 for i in range(len(i_))])
        let axes: Vec<Axis> = (0..rank - k_.len())
            .chain((0..i_.len()).map(|i| rank - k_.len() + i * 2 + 1))
            .chain((0..i_.len()).map(|i| rank - k_.len() + i * 2))
            .map(|i| Axis::try_from(i).unwrap())
            .collect();
        xup = xup.permute(axes)?;

        Ok(xup)
    }

    /// Perform an N-dimensional convolution over `self`.
    ///
    /// `weight` has shape `[out_channels, in_channels / groups, ...]`;
    /// `stride`, `dilation`, and `padding` are given per spatial dimension.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let t = Tensor::arange(0, 9, 1).unwrap()
    ///     .reshape([1, 1, 3, 3]).unwrap();
    /// let w = Tensor::ones([1, 1, 2, 2], DType::F32);
    /// let out = t.conv(&w, None, 1, [1, 1], [1, 1], [0, 0]).unwrap();
    /// assert_eq!(out.shape(), [1, 1, 2, 2]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensor shapes are incompatible for
    /// convolution.
    #[allow(clippy::missing_panics_doc)]
    pub fn conv(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        groups: u64,
        stride: impl IntoIterator<Item = impl Into<Tensor>>,
        dilation: impl IntoIterator<Item = impl Into<Tensor>>,
        padding: impl IntoIterator<Item = impl Into<Tensor>>,
    ) -> Result<Tensor, ZyxError> {
        fn resolve_pool_pads(padding: &[Dim], dims: usize) -> Result<Vec<i64>, ZyxError> {
            // tinygrad `_resolve_pool_pads`: a scalar padding (a single-element sequence here)
            // is uniform, a 2*dims sequence is used as given, and a dims sequence is
            // duplicated per element and reversed.
            if padding.len() == 1 {
                return Ok(vec![padding[0]; 2 * dims]);
            }
            if padding.len() != dims && padding.len() != 2 * dims {
                return Err(ZyxError::shape_error(
                    format!("Padding must be a single value or a sequence of length {dims} or {}, but got {padding:?} with dims {dims}.", 2 * dims)
                        .into(),
                ));
            }
            if padding.len() == 2 * dims {
                return Ok(padding.to_vec());
            }
            let mut npadding: Vec<i64> = padding.iter().flat_map(|&p| [p, p]).collect();
            npadding.reverse();
            Ok(npadding)
        }

        let [bs, cin_] = self.resolve_shape()[..2] else {
            return Err(ZyxError::shape_error(format!("conv requires self rank >= 2, but rank = {}", self.rank()).into()));
        };
        let wsh = weight.resolve_shape();
        let [cout, cin] = wsh[..2] else {
            return Err(ZyxError::shape_error(format!("conv requires weight rank >= 2, but rank = {}", weight.rank()).into()));
        };
        if let Some(bias) = bias
            && bias.resolve_shape().iter().product::<Dim>() != cout
        {
            return Err(ZyxError::shape_error(
                format!("Bias length {} does not match output channels {}", bias.resolve_shape().iter().product::<Dim>(), cout)
                    .into(),
            ));
        }

        let hw = wsh[2..].to_vec();

        let stride: Vec<Dim> = stride.into_iter().map(|s| s.into().item::<i64>()).collect();
        let dilation: Vec<Dim> = dilation.into_iter().map(|s| s.into().item::<i64>()).collect();
        /*if stride.len() != hw.len() || dilation.len() != hw.len() {
            return Err(ZyxError::shape_error("Stride/dilation length must match kernel spatial dimensions".into()));
        }*/

        let padding_dim: Vec<Dim> = padding.into_iter().map(|s| s.into().item::<i64>()).collect();
        let padding_: Vec<i64> = resolve_pool_pads(&padding_dim, hw.len())?;

        if (groups as Dim * cin != cin_) || (self.rank() as usize != wsh.len()) {
            return Err(ZyxError::shape_error(
                format!(
                    "Input Tensor shape {:?} does not match the shape of the weights {:?}. ({} vs. {cin_})",
                    self.resolve_shape(),
                    wsh,
                    groups as Dim * cin
                )
                .into(),
            ));
        }

        // winograd conv 3 kernel f(4x4,3x3) see: http://arxiv.org/abs/1509.09308
        if !hw.is_empty() && hw.iter().all(|&k| k == 3) && stride.iter().all(|&s| s == 1) && dilation.iter().all(|&d| d == 1) {
            return self.conv_winograd(weight, bias, groups, &padding_);
        }

        let x = self.rpad_zeros(padding_.chunks(2).map(|x| (x[0], x[1]))).unwrap().pool(hw.clone(), stride, dilation).unwrap();
        let rcout = cout / groups as Dim;
        let xsh = x.resolve_shape();
        let oyx = &xsh[2..xsh.len() - hw.len()];

        let shape: Vec<Dim> = [bs, groups as Dim, cin, 1].iter().chain(oyx).chain(&hw).copied().collect();
        let x = x.reshape(shape).unwrap();
        let shape: Vec<Dim> = [bs, groups as Dim, cin, rcout].iter().chain(oyx).chain(&hw).copied().collect();
        let x = x.expand(shape).unwrap();
        let mut axes = vec![0, 1, 3];
        for i in 0..oyx.len() {
            axes.push(4 + i);
        }
        axes.push(2);
        for i in 0..hw.len() {
            axes.push(4 + oyx.len() + i);
        }
        let x = x.permute(axes.iter().map(|&a| Axis::try_from(a).unwrap())).unwrap();

        let shape: Vec<Dim> =
            [1, groups as Dim, rcout].iter().chain(&vec![1; oyx.len()]).chain(&[cin]).chain(&hw).copied().collect();
        let weight = weight.reshape(shape).unwrap();
        let mut axes: Vec<Axis> = Vec::new();
        for i in 0..=oyx.len() {
            axes.push(-1 - Axis::try_from(i).unwrap());
        }
        let shape: Vec<Dim> = [bs, cout].iter().chain(oyx).copied().collect();
        let mut ret = (x * weight).sum_keepdim(axes).unwrap().reshape(shape).unwrap();

        if let Some(bias) = bias {
            let shape: Vec<Dim> =
                once(1).chain([bias.resolve_shape().iter().product::<Dim>()]).chain(repeat_n(1, hw.len())).collect();
            ret = ret + bias.reshape(shape).unwrap();
        }

        Ok(ret)
    }

    /// Winograd F(4x4,3x3) convolution, applied along every spatial axis.
    /// Ported from tinygrad's `_conv2d_winograd` (`tinygrad/mixin/op.py`).
    ///
    /// `padding_` is the flattened per-axis padding from `resolve_pool_pads`,
    /// in the last-axis-first order the direct path feeds to [`Tensor::rpad_zeros`].
    fn conv_winograd(&self, weight: &Tensor, bias: Option<&Tensor>, groups: u64, padding_: &[i64]) -> Result<Tensor, ZyxError> {
        let wsh = weight.resolve_shape();
        let [cout, cin] = wsh[..2] else {
            return Err(ZyxError::shape_error(format!("conv requires weight rank >= 2, but rank = {}", weight.rank()).into()));
        };
        let hw = &wsh[2..];
        let dims = hw.len();
        let [bs, _cin_] = self.resolve_shape()[..2] else {
            return Err(ZyxError::shape_error(format!("conv requires self rank >= 2, but rank = {}", self.rank()).into()));
        };
        let rcout = cout / groups as Dim;
        let spatial: Vec<Dim> = self.resolve_shape()[2..].to_vec();

        // F(4x4,3x3) winograd tiles: 6x6 input tile, 4x4 output tile
        let (hwi, hwo) = (6i64, 4i64);
        let winograd_g: Vec<Vec<f32>> = vec![
            vec![1. / 4., 0., 0.],
            vec![-1. / 6., -1. / 6., -1. / 6.],
            vec![-1. / 6., 1. / 6., -1. / 6.],
            vec![1. / 24., 1. / 12., 1. / 6.],
            vec![1. / 24., -1. / 12., 1. / 6.],
            vec![0., 0., 1.],
        ];
        let winograd_bt: Vec<Vec<f32>> = vec![
            vec![4., 0., -5., 0., 1., 0.],
            vec![0., -4., -4., 1., 1., 0.],
            vec![0., 4., -4., -1., 1., 0.],
            vec![0., -2., -1., 2., 1., 0.],
            vec![0., 2., -1., -2., 1., 0.],
            vec![0., 4., 0., -5., 0., 1.],
        ];
        let winograd_at: Vec<Vec<f32>> = vec![
            vec![1., 1., 1., 1., 1., 0.],
            vec![0., 1., -1., 2., -2., 0.],
            vec![0., 1., 1., 4., 4., 0.],
            vec![0., 1., -1., 8., -8., 1.],
        ];

        // output spatial dims at stride 1
        let oyx: Vec<Dim> = {
            let padded = self.rpad_zeros(padding_.chunks(2).map(|p| (p[0], p[1])))?;
            let pooled = padded.pool(hw.to_vec(), vec![1i64; dims], vec![1i64; dims])?;
            let sh = pooled.resolve_shape();
            sh[2..sh.len() - dims].to_vec()
        };

        // round the (last-axis-first) padding up to whole 4x4 output tiles
        let pads: Vec<(i64, i64)> = padding_
            .chunks(2)
            .rev()
            .zip(spatial.iter())
            .map(|(p, &s)| (p[0], p[1] + (-(s + p[0] + p[1] - 2)).rem_euclid(hwo)))
            .collect();
        let mut d = self.rpad_zeros(pads.iter().rev().copied())?;
        d = d.pool(vec![hwi; dims], vec![hwo; dims], vec![1i64; dims])?;
        // move the tiled spatial axes to the front: (HWI, bs, cin, tyx)
        let rank = d.rank() as usize;
        let axes: Vec<Axis> = (rank - dims..rank).chain(0..rank - dims).map(|a| a as Axis).collect();
        d = d.permute(axes)?;
        let tyx: Vec<Dim> = d.resolve_shape()[rank - dims..].to_vec();

        // move the kernel axes to the front: (HW, cout, cin)
        let wrank = weight.rank() as usize;
        let g = weight.permute((wrank - dims..wrank).chain(0..wrank - dims).map(|a| a as Axis))?;

        // 6x6 winograd tiles: GgGt, BtdB. contiguous so the transforms are materialized once
        let mut gshape: Vec<Dim> = vec![hwi; dims];
        gshape.extend([1, groups as Dim, rcout, cin]);
        gshape.extend(repeat_n(1i64, dims));
        let gfactors = g.apply_winograd_matrix(&winograd_g, dims)?.contiguous()?.reshape(gshape)?;
        let mut dshape: Vec<Dim> = vec![hwi; dims];
        dshape.extend([bs, groups as Dim, 1, cin]);
        dshape.extend(tyx.iter().copied());
        let dfactors = d.apply_winograd_matrix(&winograd_bt, dims)?.contiguous()?.reshape(dshape)?;

        // matmul; sum across cin: (HWI, bs, groups, rcout, tyx); then HWI -> HWO: (HWO, bs, groups, rcout, tyx)
        // tinygrad passes `dtype=None` here (`_conv2d_winograd`), so `sum`
        // accumulates in `sum_acc_dtype` (f32 for f16/bf16) and rounds once
        // back to the element dtype. Naming the element dtype instead would
        // accumulate every term in f16.
        let mut ret = (gfactors * dfactors).sum([-1 - dims as Axis])?;
        ret = ret.apply_winograd_matrix(&winograd_at, dims)?;

        // interleave tyx and HWO: (bs, groups, rcout, oy, HO, ox, WO)
        let rank = ret.rank() as usize;
        let mut axes: Vec<Axis> = (dims..rank - dims).map(|a| a as Axis).collect();
        for i in 0..dims {
            axes.push((rank - dims + i) as Axis);
            axes.push(i as Axis);
        }
        // merge groups and rcout, tyx and HWO: (bs, cout, *yx), shrink to final
        let mut shape: Vec<Dim> = vec![bs, cout];
        shape.extend(tyx.iter().map(|t| t * hwo));
        let ret = ret.permute(axes)?.reshape(shape)?;
        let ret = ret.shrink(
            ret.resolve_shape()
                .iter()
                .enumerate()
                .map(|(i, &d)| if i < 2 { (0, d) } else { (0, oyx[i - 2]) })
                .collect::<Vec<_>>(),
        )?;

        let ret = match bias {
            Some(bias) => {
                let shape: Vec<Dim> = once(1).chain([cout]).chain(repeat_n(1, dims)).collect();
                ret + bias.reshape(shape)?
            }
            None => ret,
        };
        ret.contiguous()
    }

    /// Apply the separable winograd matrix `mat` along each of the first
    /// `dims` axes: the transform is `kron(mat, ..., mat) @ self`. Column `k`
    /// of `mat` is a stacked-const vector that folds into the arithmetic, so
    /// no constant is materialized.
    fn apply_winograd_matrix(&self, mat: &[Vec<f32>], dims: usize) -> Result<Tensor, ZyxError> {
        let dtype = self.dtype();
        let mut ret = self.clone();
        for dim in 0..dims {
            ret = ret.transpose(0, dim as Axis)?;
            let n_out = mat.len();
            let n_in = mat.first().map_or(0, Vec::len);
            let mut acc: Option<Tensor> = None;
            for k in 0..n_in {
                let mut shape: Vec<Dim> = vec![n_out as Dim];
                shape.extend(repeat_n(1i64, ret.rank() as usize - 1));
                let c = Tensor::from_vec(mat.iter().map(|row| row[k]).collect::<Vec<f32>>(), shape)?.cast(dtype);
                let term = &c * ret.slice(k as i64)?;
                acc = Some(match acc {
                    None => term,
                    Some(a) => a + term,
                });
            }
            ret = acc.ok_or_else(|| ZyxError::shape_error("sum over empty winograd matrix".into()))?;
            ret = ret.transpose(0, dim as Axis)?;
        }
        Ok(ret)
    }

    // TODO we also need these two functions for pooling
    /*def _resolve_pool_pads(self, padding:int|Sequence[int], dims:int) -> Sequence[int]:
      if not isinstance(padding, int) and not (len(padding) == 2*dims or len(padding) == dims):
        raise ValueError(f"Padding must be an int or a sequence of length {dims} or {2*dims}, but got {padding=} for {self.shape=} with {dims=}.")
      return [padding]*2*dims if isinstance(padding, int) else (padding if len(padding) == 2*dims else [p for p in padding for _ in range(2)][::-1])

    def _apply_ceil_mode(self, pads:Sequence[int], k_:tuple[sint, ...], s_:int|tuple[int, ...], d_:int|tuple[int, ...]) -> list[int]:
      (d_,s_), i_ = (make_tuple(x, len(k_)) for x in (d_,s_)), self.shape[-len(k_):]
      pads, grouped_pads = list(pads), _flat_to_grouped(pads)
      # https://arxiv.org/pdf/1603.07285 section 5.1, relationship 15.
      o_ = [ceildiv(i+pB+pA - (d*(k-1)+1), s) + 1 for i,d,k,s,(pB,pA) in zip(i_,d_,k_,s_,grouped_pads)]
      for dim,(o,i,s,k,d,(pB,pA)) in enumerate(zip(o_,i_,s_,k_,d_,grouped_pads)):
        # we have to do additional padding before `_pool` so that `o_` in `_pool` is calculated correctly
        # `s*(o-1) + (d*(k-1)+1) - (i+pB+pA)` -> last_sliding_window_start + full_kernel_size - padded_input_shape
        # we decrease padding in the case that a sliding window starts in the end padded region, thereby decreasing `o_` in `_pool`
        # `smax(s*(o-1) - (pB+i-1), 0)` -> last_sliding_window_start - (pad_before + input_size - zero_offset)
        pads[-1-dim*2] += s*(o-1) + (d*(k-1)+1) - (i+pB+pA) - smax(s*(o-1) - (pB+i-1), 0)
      return pads*/

    /// Max pooling over the last two dimensions with the given `kernel_size`,
    /// `stride`, `dilation`, and `padding`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let x = Tensor::from([[1.0f32, 2.0, 3.0, 4.0],
    ///                        [5.0, 6.0, 7.0, 8.0],
    ///                        [9.0, 10.0, 11.0, 12.0],
    ///                        [13.0, 14.0, 15.0, 16.0]]);
    /// let p = x.max_pool([2, 2], [2, 2], [1, 1], [(0, 0), (0, 0)], false, false).unwrap();
    /// assert_eq!(p.to_vec::<f32>().unwrap(), vec![6.0, 8.0, 14.0, 16.0]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the kernel size, stride, or padding is invalid.
    pub fn max_pool(
        &self,
        kernel_size: impl IntoIterator<Item = impl Into<Tensor>>,
        stride: impl IntoIterator<Item = impl Into<Tensor>>,
        dilation: impl IntoIterator<Item = impl Into<Tensor>>,
        padding: impl IntoIterator<Item = (i64, i64)>,
        ceil_mode: bool,
        return_indices: bool,
    ) -> Result<Tensor, ZyxError> {
        let kernel_size: Vec<Dim> = kernel_size.into_iter().map(|s| s.into().item::<i64>()).collect();
        let axis: Vec<Axis> = (-(kernel_size.len() as Axis)..0).collect();

        let padding: Vec<(i64, i64)> = padding.into_iter().collect();

        if ceil_mode {
            todo!("ceil mode is not implemented yet")
        }
        //if ceil_mode: pads = self._apply_ceil_mode(pads, k_, stride if stride is not None else k_, dilation)
        // TODO

        let dtype = self.dtype();
        let value: Tensor = Tensor { id: RT.lock().new_constant_tensor(dtype.min_constant()) };
        let pooled = self.pad(padding, value)?.pool(kernel_size, stride, dilation)?;

        if !return_indices {
            return pooled.max(axis);
        }

        //spatial_sz = int(math.prod(spatial_shape := self.shape[-len(k_):]))
        //idx = Tensor.arange(spatial_sz,0,-1, requires_grad=False, device=self.device).reshape(spatial_shape)
        //m = pooled == pooled.max(axis, keepdim=True)
        //idx = m * idx.pad(pads, value=dtypes.min(idx.dtype))._pool(k_, stride if stride is not None else k_, dilation)
        //return pooled.max(axis), spatial_sz - idx.max(axis)

        todo!()
    }

    /// Repeat `self` along each dimension by the counts in `repeats`. If `repeats`
    /// is shorter than the rank, it is padded with ones at the front.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from(vec![1i32, 2, 3]);
    /// assert_eq!(t.repeat([2]).unwrap().to_vec::<i32>().unwrap(), vec![1, 2, 3, 1, 2, 3]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if the tensor has zero dimensions.
    #[allow(clippy::missing_panics_doc)]
    pub fn repeat(&self, repeats: impl IntoIterator<Item = impl Into<Tensor>>) -> Result<Tensor, ZyxError> {
        let repeats: Vec<Dim> = repeats.into_iter().map(|s| s.into().item::<i64>()).collect();
        let shape = self.resolve_shape();
        let rank = shape.len();
        if repeats.len() < rank {
            return Err(ZyxError::shape_error("Repeats must be greater or equal to rank of the tensor.".into()));
        }
        let leading = repeats.len() - rank;
        let mut x = self.reshape(repeat_n(1i64, leading).chain(shape.iter().copied()).flat_map(|d| [1i64, d])).unwrap();
        x = x
            .expand(
                repeats.iter().copied().zip(repeat_n(1, leading).chain(shape.iter().copied())).flat_map(Into::<[Dim; 2]>::into),
            )
            .unwrap();
        x = x
            .reshape(repeats.iter().copied().zip(repeat_n(1, leading).chain(shape.iter().copied())).map(|(r, d)| r * d))
            .unwrap();
        Ok(x)
    }

    /// Apply Rotary Positional Encoding (`RoPE`) using the provided cosine and
    /// sine frequency tensors.
    ///
    /// Rotates by halves: for `x = [x1, x2]` and frequencies `(c, s)` it
    /// returns `[x1*c - x2*s, x1*s + x2*c]`. Note the argument order: the
    /// **cosine** table comes first.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let x = Tensor::ones([2, 8], DType::F32);
    /// // Identity rotation: cos = 1, sin = 0.
    /// let cos = Tensor::ones([2, 4], DType::F32);
    /// let sin = Tensor::zeros([2, 4], DType::F32);
    /// let r = x.rope(cos, sin).unwrap();
    /// assert_eq!(r.shape(), [1, 1, 2, 8]);
    /// let v: Vec<f32> = r.try_into().unwrap();
    /// assert_eq!(v, vec![1.0f32; 16]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape or dtype error if the tensors are incompatible.
    pub fn rope(&self, cosine_frequencies: impl Into<Tensor>, sine_frequencies: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let cos_freqs: Tensor = cosine_frequencies.into();
        let sin_freqs: Tensor = sine_frequencies.into();
        if !RT.lock().implicit_casts {
            let dtype = self.dtype();
            let sdtype = sin_freqs.dtype();
            let cdtype = cos_freqs.dtype();
            if dtype != sdtype || dtype != cdtype {
                return Err(ZyxError::dtype_error(
                    format!(
                        "ROPE all inputs must have the same dtype self dtype {dtype}, sin_freqs {sdtype}, cos_freqs {cdtype}"
                    )
                    .into(),
                ));
            }
        }

        let sh = self.resolve_shape();
        //println!("shape={sh:?}");
        //println!("sin_freqs={:?}", sin_freqs.shape());
        //println!("cos_freqs={:?}", cos_freqs.shape());
        if sh.len() < 2 {
            return Err(ZyxError::shape_error(format!("RoPE requires input >= 2d, but current input is {}d", sh.len()).into()));
        }

        let sh_dims = self.shape();
        let seq_t = sh_dims[sh_dims.len() - 2].clone();
        let embed_t = sh_dims[sh_dims.len() - 1].clone();
        // User-side validation resolves (always resolvable); the computation
        // below composes dim tensors so symbolic dims stay symbolic.
        let sh = self.resolve_shape();
        let seq_len = sh[sh.len() - 2];
        let embed_dim = sh[sh.len() - 1];

        //let axes = 0..sh.len() as SAxis - 2;
        //println!("Squeeze axes: {axes:?}");

        if sin_freqs.resolve_shape() != [seq_len, embed_dim / 2] || cos_freqs.resolve_shape() != [seq_len, embed_dim / 2] {
            return Err(ZyxError::dtype_error(
                format!(
                    "sin_freqs and cos_freqs must have shape [seq_len, embed_dim / 2] after squeezing. \
                 However, after squeezing, sin_freqs has shape {:?} and cos_freqs has shape {:?}. \
                 Expected shapes: [{seq_len}, {}]",
                    sin_freqs.resolve_shape(),
                    cos_freqs.resolve_shape(),
                    embed_dim / 2
                )
                .into(),
            ));
        }

        // half as a dim expression; the half-slices narrow with dim-tensor
        // bounds so a symbolic embed/seq dim never gets baked.
        let half_t = embed_t / Tensor::from(2i64);
        let sin_freqs = sin_freqs.reshape([Tensor::from(1i64), Tensor::from(1i64), seq_t.clone(), half_t.clone()]).unwrap();
        let cos_freqs = cos_freqs.reshape([Tensor::from(1i64), Tensor::from(1i64), seq_t, half_t.clone()]).unwrap();

        let a = self.narrow(-1, Tensor::from(0i64), half_t.clone())?;
        let b = -self.narrow(-1, half_t.clone(), half_t)?;
        let ro = a.clone() * sin_freqs.clone() - b.clone() * cos_freqs.clone();
        let co = a * cos_freqs + b * sin_freqs;
        let r = Tensor::cat([&co, &ro], -1).unwrap(); // Concatenate along the last dimension

        Ok(r)
    }

    /// Scaled dot-product attention: `softmax(q @ k.T * scale) @ v`.
    ///
    /// The `qk_dtype`, `pv_dtype`, and `acc_dtype` parameters control the input and accumulation dtypes
    /// for the two matmuls, allowing different precision levels for performance or numerical stability.
    /// The output dtype is `self.dtype()`.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::{Tensor, DType};
    /// let q = Tensor::randn([1, 4, 8], DType::F32).unwrap();
    /// let k = Tensor::randn([1, 4, 8], DType::F32).unwrap();
    /// let v = Tensor::randn([1, 4, 8], DType::F32).unwrap();
    /// let out = q.attention(&k, &v, None, 0.0, DType::F32, DType::F32, DType::F32).unwrap();
    /// assert_eq!(out.shape(), [1, 4, 8]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a shape error if `q`, `k`, `v` are incompatible.
    pub fn attention(
        &self,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        dropout_p: f32,
        qk_dtype: DType,
        pv_dtype: DType,
        acc_dtype: DType,
    ) -> Result<Tensor, ZyxError> {
        // Use symbolic shape to get head_dim without resolving concrete values.
        let head_dim = self.shape().last().cloned().unwrap_or(Tensor::from(1i64));
        let scale = Tensor::from(1.0f32) / head_dim.cast(DType::F32).sqrt();

        // First matmul: q @ k.T with dtype control
        let attn = self.cast(qk_dtype).dot_dtype_output(k.t().cast(qk_dtype), acc_dtype, acc_dtype)? * scale;

        let attn = if let Some(m) = mask { attn + m } else { attn };

        let probs = attn.softmax([-1])?;
        let probs = if dropout_p > 0.0 { probs.dropout(dropout_p) } else { probs };

        // Second matmul: probs @ v with dtype control
        probs.cast(pv_dtype).dot_dtype_output(v.cast(pv_dtype), acc_dtype, self.dtype())
    }

    /// Create new tensor from file on disk.
    pub(crate) fn from_path(shape: Vec<Dim>, dtype: DType, path: impl AsRef<Path>, offset: u64) -> Result<Tensor, ZyxError> {
        let shape_st = if shape.is_empty() {
            None
        } else {
            Some(Tensor::stack(&shape.iter().map(|&d| Tensor::from(d)).collect::<Vec<_>>())?)
        };
        let id = {
            let mut rt = RT.lock();
            let shape_id = shape_st.as_ref().map(|s| s.id).unwrap_or(OpId::NULL);
            rt.new_disk_tensor(shape_id, dtype, path.as_ref(), offset)?
        };
        Ok(Tensor { id })
    }

    /// All tensor elements as a contiguous little-endian byte vector in row-major
    /// (C) order.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1i16, -2]);
    /// assert_eq!(t.to_le_bytes().unwrap(), [1, 0, 254, 255]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a realization error if `self` cannot be evaluated to concrete data.
    pub fn to_le_bytes(&self) -> Result<Vec<u8>, ZyxError> {
        Ok(match self.dtype() {
            DType::BF16 => {
                let data: Vec<bf16> = self.clone().try_into()?;
                data.into_iter().flat_map(bf16::to_le_bytes).collect()
            }
            DType::F16 => {
                let data: Vec<f16> = self.clone().try_into()?;
                data.into_iter().flat_map(f16::to_le_bytes).collect()
            }
            DType::F32 => {
                let data: Vec<f32> = self.clone().try_into()?;
                data.into_iter().flat_map(f32::to_le_bytes).collect()
            }
            DType::F64 => {
                let data: Vec<f64> = self.clone().try_into()?;
                data.into_iter().flat_map(f64::to_le_bytes).collect()
            }
            DType::F8E4M3 => {
                let data: Vec<f8e4m3> = self.clone().try_into()?;
                data.into_iter().flat_map(f8e4m3::to_le_bytes).collect()
            }
            DType::F8E5M2 => {
                let data: Vec<f8e5m2> = self.clone().try_into()?;
                data.into_iter().flat_map(f8e5m2::to_le_bytes).collect()
            }
            DType::U8 => {
                let data: Vec<u8> = self.clone().try_into()?;
                data.into_iter().flat_map(u8::to_le_bytes).collect()
            }
            DType::U16 => {
                let data: Vec<u16> = self.clone().try_into()?;
                data.into_iter().flat_map(u16::to_le_bytes).collect()
            }
            DType::U32 => {
                let data: Vec<u32> = self.clone().try_into()?;
                data.into_iter().flat_map(u32::to_le_bytes).collect()
            }
            DType::U64 => {
                let data: Vec<u64> = self.clone().try_into()?;
                data.into_iter().flat_map(u64::to_le_bytes).collect()
            }
            DType::I8 => {
                let data: Vec<i8> = self.clone().try_into()?;
                data.into_iter().flat_map(i8::to_le_bytes).collect()
            }
            DType::I16 => {
                let data: Vec<i16> = self.clone().try_into()?;
                data.into_iter().flat_map(i16::to_le_bytes).collect()
            }
            DType::I32 => {
                let data: Vec<i32> = self.clone().try_into()?;
                data.into_iter().flat_map(i32::to_le_bytes).collect()
            }
            DType::I64 => {
                let data: Vec<i64> = self.clone().try_into()?;
                data.into_iter().flat_map(i64::to_le_bytes).collect()
            }
            DType::Bool => {
                let data: Vec<bool> = self.clone().try_into()?;
                #[allow(clippy::transmute_undefined_repr)]
                unsafe {
                    std::mem::transmute::<Vec<bool>, Vec<u8>>(data)
                }
            }
        })
    }

    // Load tensor from `le_bytes` in row major order
    /*fn from_le_bytes(bytes: &[u8]) -> Result<Tensor, ZyxError> {
        let _ = bytes;
        todo!()
    }*/

    /// Move this tensor to the specified device, inserting a cross-device copy
    /// node in the graph.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// use zyx::Dev;
    /// let t = Tensor::from([1i32]);
    /// let t2 = t.to(Dev::C).unwrap();
    /// assert_eq!(t2.device(), t.device());
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the device copy cannot be performed.
    pub fn to(&self, device: crate::Dev) -> Result<Tensor, ZyxError> {
        let id = RT.lock().move_to_device(self.id, device)?;
        Ok(Tensor { id })
    }

    /// Materialize the tensor into its own contiguous buffer, guaranteed.
    ///
    /// This is a guaranteed kernel-fusion break: the value is materialized into
    /// its own buffer and downstream ops never fuse with the producer kernel.
    /// Use it when you deliberately want to force materialization / end
    /// fusion at a point (for example before an activation that the optimizer
    /// must not absorb into the projection). It works in eager mode and inside
    /// a `Tape`/`FrozenTape` graph alike.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use zyx::Tensor;
    /// let t = Tensor::from([1i32, 2, 3]).contiguous().unwrap();
    /// assert_eq!(t.to_vec::<i32>().unwrap(), vec![1, 2, 3]);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor cannot be made contiguous.
    pub fn contiguous(&self) -> Result<Tensor, ZyxError> {
        let id = RT.lock().contiguous(self.id)?;
        Ok(Tensor { id })
    }
}

#[cfg_attr(feature = "py", pyo3::pyclass)]
pub struct DebugGuard {
    debug: DebugMask,
}

impl Drop for DebugGuard {
    fn drop(&mut self) {
        crate::set_debug_mask(self.debug);
    }
}

impl Tensor {
    /// If self is not float, then cast it to float
    #[track_caller]
    fn float_cast(&self) -> Result<Tensor, ZyxError> {
        let dtype = self.dtype();
        if !dtype.is_float() {
            if RT.lock().implicit_casts {
                return Ok(match (dtype.bit_size() / 8) as usize {
                    2 => self.cast(DType::F16),
                    4 => self.cast(DType::F32),
                    8 => self.cast(DType::F64),
                    _ => panic!(),
                });
            }
            return Err(ZyxError::dtype_error(format!("Called function that only supports float on a tensor that is of dtype = {dtype} while implitic casts were disabled.").into()));
        }
        Ok(self.clone())
    }

    /// Braodcasts to synchronize shapes and casts to synchronize dtypss
    /// This does both automatic expand AND automatic casting between dtypes.
    // TODO Broadcasting can be disable by changing a setting in the backend.
    #[track_caller]
    fn broadcast(x: impl Into<Tensor>, y: impl Into<Tensor>) -> Result<(Tensor, Tensor), ZyxError> {
        let mut x = x.into();
        let mut y = y.into();
        /*assert_eq!(
            graph.dtype(xid),
            graph.dtype(yid),
            "{op} parameters {xid} and {yid} have different dtypes: {} and {}",
            graph.dtype(xid),
            graph.dtype(yid)
        );*/
        // Now we just do implicit conversions. Not exactly rust style, but it's convenient.
        // We can later add option for backend to disable these implicit conversions.
        let x_dtype = x.dtype();
        let y_dtype = y.dtype();
        if x_dtype != y_dtype {
            let x_shape = x.resolve_shape();
            let y_shape = y.resolve_shape();
            // Only a rank-0 tensor (shape []) is a scalar; it is cast to the other
            // operand's dtype rather than upcasting the tensor. A shape-[1] tensor
            // is a normal 1-D tensor and participates in implicit autocast.
            // Exception: Bool never absorbs the other dtype. A scalar cast down
            // to Bool loses its value irreversibly (1.0 and -1.0 both become
            // `true`), so bool-involved pairs always promote through
            // least_upper_dtype (torch/tinygrad semantics), whatever the shapes.
            let x_scalar = x_shape.is_empty();
            let y_scalar = y_shape.is_empty();
            let bool_pair = x_dtype == DType::Bool || y_dtype == DType::Bool;
            if RT.lock().implicit_casts && (bool_pair || (!x_scalar && !y_scalar)) {
                let common_dtype = x_dtype.least_upper_dtype(y_dtype);
                if x_dtype != common_dtype {
                    x = x.cast(common_dtype);
                }
                if y_dtype != common_dtype {
                    y = y.cast(common_dtype);
                }
            } else if x_scalar && !y_scalar {
                x = x.cast(y_dtype);
            } else if !x_scalar && y_scalar {
                y = y.cast(x_dtype);
            } else if x_scalar && y_scalar {
                // Two scalars promote torch-style, always: with no shape
                // to prefer, least_upper_dtype picks the result dtype.
                let common_dtype = x_dtype.least_upper_dtype(y_dtype);
                if x_dtype != common_dtype {
                    x = x.cast(common_dtype);
                }
                if y_dtype != common_dtype {
                    y = y.cast(common_dtype);
                }
            } else {
                return Err(ZyxError::dtype_error(
                    format!("Implicit casting disabled, binary inputs have different dtypes: {x_dtype} and {y_dtype}").into(),
                ));
            }
        }

        // Shape half shared with select (which must not cast a bool cond):
        // target shape plus per-side expand flags.
        let (eshape, expand_x, expand_y) = Self::broadcast_shape(&x, &y)?;
        if expand_x {
            x = x.expand(eshape.iter())?;
        }
        if expand_y {
            y = y.expand(eshape.iter())?;
        }
        Ok((x, y))
    }

    /// Shared shape-broadcast core: compatibility-checked folded shapes,
    /// symbolic-safe target dim tensors, per-side expand flags. Pure shape
    /// logic, never touches dtypes (so bool masks can join a broadcast
    /// without being cast away). Used by [`Tensor::broadcast`] and
    /// [`Tensor::select`].
    #[track_caller]
    fn broadcast_shape(x: &Tensor, y: &Tensor) -> Result<(Vec<Tensor>, bool, bool), ZyxError> {
        let x_shape = x.resolve_shape();
        let y_shape = y.resolve_shape();
        if x_shape == y_shape {
            return Ok((Vec::new(), false, false));
        }
        for (&x, &y) in x_shape.iter().rev().zip(y_shape.iter().rev()) {
            if x != y && x != 1 && y != 1 {
                return Err(ZyxError::shape_error(
                    format!("Tensor shapes can not be broadcasted: {x_shape:?} and {y_shape:?}").into(),
                ));
            }
        }

        // The target shape is built from the operands' dim resolution —
        // `resolve_dims(..., true)` classifies every axis as
        // - Static(1) vs anything -> the other side's dim tensor
        // - Static vs Static -> max (equality checked above)
        // - Symbolic vs Symbolic -> the left side's dim tensor (folded values
        //   are already proven compatible above; a variable is const-backed,
        //   never unknown, so differing expressions are not an error)
        // - Symbolic vs Static(n != 1) -> the symbolic side's dim tensor
        //   (folded values already agree; the check defers nothing)
        let (rdx, rdy) = {
            let rt = RT.lock();
            (rt.resolve_dims(x.id, true), rt.resolve_dims(y.id, true))
        };
        let sdx = x.shape();
        let sdy = y.shape();
        // Right-align the shorter rank with Static(1).
        let rank = rdx.len().max(rdy.len());
        let rdim = |side: &[ResolvedDim], i: usize| {
            side.get(side.len().wrapping_sub(rank).wrapping_add(i)).copied().unwrap_or(ResolvedDim::Static(1))
        };
        fn dtensor(side: &[Tensor], i: usize, rank: usize) -> Option<&Tensor> {
            let offset = rank - side.len();
            if i < offset { None } else { Some(&side[i - offset]) }
        }
        let mut eshape_rdim: Vec<ResolvedDim> = Vec::new();
        let mut eshape_sym: Vec<Tensor> = Vec::new();
        for i in 0..rank {
            let (a, b) = (rdim(&rdx, i), rdim(&rdy, i));
            let target = match (a, b) {
                (ResolvedDim::Static(1), _) => match dtensor(&sdy, i, rank) {
                    Some(t) => t.clone(),
                    // Both sides are broadcast padding (both resolved 1).
                    None => Tensor::from(1),
                },
                (_, ResolvedDim::Static(1)) => match dtensor(&sdx, i, rank) {
                    Some(t) => t.clone(),
                    None => Tensor::from(1),
                },
                (ResolvedDim::Static(av), ResolvedDim::Static(bv)) => {
                    // Both static and non-1: equal (checked above); take the
                    // larger one's dim tensor (same const either way).
                    if av >= bv {
                        dtensor(&sdx, i, rank).expect("static dim has a dim tensor").clone()
                    } else {
                        dtensor(&sdy, i, rank).expect("static dim has a dim tensor").clone()
                    }
                }
                (ResolvedDim::Symbolic(_), ResolvedDim::Symbolic(_)) => {
                    // Different dim expressions with equal folded values
                    // (compatibility proven by the concrete check above).
                    // Propagate the left side's dim tensor.
                    dtensor(&sdx, i, rank).expect("symbolic dim has a dim tensor").clone()
                }
                (ResolvedDim::Symbolic(_), ResolvedDim::Static(_)) => {
                    // Symbolic vs static (non-1): folded values already agree
                    // (checked above). The symbolic side provides the target
                    // dim, keeping the shape symbolic downstream.
                    dtensor(&sdx, i, rank).expect("symbolic dim has a dim tensor").clone()
                }
                (ResolvedDim::Static(_), ResolvedDim::Symbolic(_)) => {
                    dtensor(&sdy, i, rank).expect("symbolic dim has a dim tensor").clone()
                }
            };
            eshape_sym.push(target);
            eshape_rdim.push(match (a, b) {
                (ResolvedDim::Static(av), ResolvedDim::Static(bv)) => ResolvedDim::Static(std::cmp::max(av, bv)),
                (ResolvedDim::Symbolic(t), _) | (_, ResolvedDim::Symbolic(t)) => ResolvedDim::Symbolic(t),
            });
        }
        //println!("Second broadcast operand {y}");
        //println!("{x_shape:?}, {eshape:?}");
        //println!("After reshape second broadcast operand {y}");
        // Expand only axes that actually differ from the operand's own dims.
        let needs_expand = |op: &[ResolvedDim]| -> bool {
            op.len() != rank
                || op.iter().enumerate().any(|(i, d)| {
                    let e = eshape_rdim[rank - op.len() + i];
                    !matches!((d, &e), (ResolvedDim::Static(a), ResolvedDim::Static(b)) if a == b)
                        && !matches!((d, &e), (ResolvedDim::Symbolic(a), ResolvedDim::Symbolic(b)) if a == b)
                })
        };
        Ok((eshape_sym, needs_expand(&rdx), needs_expand(&rdy)))
    }

    /// Tensor id
    #[must_use]
    pub const fn id(&self) -> OpId {
        self.id
    }
}

impl TryFrom<Tensor> for bf16 {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [bf16::ZERO];
        RT.lock().load(value.id, &mut data)?;
        Ok(data[0])
    }
}

impl TryFrom<Tensor> for f16 {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [f16::ZERO];
        RT.lock().load(value.id, &mut data)?;
        Ok(data[0])
    }
}

impl TryFrom<Tensor> for f32 {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [0.];
        RT.lock().load(value.id, &mut data)?;
        Ok(data[0])
    }
}

impl TryFrom<Tensor> for f64 {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [0.];
        RT.lock().load(value.id, &mut data)?;
        Ok(data[0])
    }
}

impl TryFrom<Tensor> for u8 {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [0];
        RT.lock().load(value.id, &mut data)?;
        Ok(data[0])
    }
}

impl TryFrom<Tensor> for u32 {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [0];
        RT.lock().load(value.id, &mut data)?;
        Ok(data[0])
    }
}

impl TryFrom<Tensor> for i8 {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [0];
        RT.lock().load(value.id, &mut data)?;
        Ok(data[0])
    }
}

impl TryFrom<Tensor> for i16 {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [0];
        RT.lock().load(value.id, &mut data)?;
        Ok(data[0])
    }
}

impl TryFrom<Tensor> for i32 {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [0];
        RT.lock().load(value.id, &mut data)?;
        Ok(data[0])
    }
}

impl TryFrom<Tensor> for i64 {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [0];
        RT.lock().load(value.id, &mut data)?;
        Ok(data[0])
    }
}

impl TryFrom<Tensor> for bool {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [false];
        RT.lock().load(value.id, &mut data)?;
        Ok(data[0])
    }
}

impl<T: Scalar> TryFrom<Tensor> for Vec<T> {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let numel = value.numel().item::<Dim>() as usize;
        let bytes = numel
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| ZyxError::AllocationError("allocation size overflow".into()))?;
        let max_free = RT.lock().free_memory();
        if bytes as Dim > max_free {
            return Err(ZyxError::AllocationError(
                format!("cannot allocate Vec with {numel} elements ({bytes} bytes), max free memory is {max_free} bytes").into(),
            ));
        }
        let mut data = vec![T::zero(); numel];
        RT.lock().load(value.id, &mut data)?;
        Ok(data)
    }
}

impl<T: Scalar, const D0: usize> TryFrom<Tensor> for [T; D0] {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [T::zero(); D0];
        RT.lock().load(value.id, &mut data)?;
        Ok(data)
    }
}

impl<T: Scalar, const D0: usize, const D1: usize> TryFrom<Tensor> for [[T; D1]; D0] {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [[T::zero(); D1]; D0];
        RT.lock().load(value.id, data.as_flattened_mut())?;
        Ok(data)
    }
}

impl<T: Scalar, const D0: usize, const D1: usize, const D2: usize> TryFrom<Tensor> for [[[T; D2]; D1]; D0] {
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [[[T::zero(); D2]; D1]; D0];
        RT.lock().load(value.id, data.as_flattened_mut().as_flattened_mut())?;
        Ok(data)
    }
}

impl<T: Scalar, const D0: usize, const D1: usize, const D2: usize, const D3: usize> TryFrom<Tensor>
    for [[[[T; D3]; D2]; D1]; D0]
{
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [[[[T::zero(); D3]; D2]; D1]; D0];
        RT.lock().load(value.id, data.as_flattened_mut().as_flattened_mut().as_flattened_mut())?;
        Ok(data)
    }
}

impl<T: Scalar, const D0: usize, const D1: usize, const D2: usize, const D3: usize, const D4: usize> TryFrom<Tensor>
    for [[[[[T; D4]; D3]; D2]; D1]; D0]
{
    type Error = ZyxError;
    fn try_from(value: Tensor) -> Result<Self, Self::Error> {
        let mut data = [[[[[T::zero(); D4]; D3]; D2]; D1]; D0];
        RT.lock().load(value.id, data.as_flattened_mut().as_flattened_mut().as_flattened_mut().as_flattened_mut())?;
        Ok(data)
    }
}

impl Debug for Tensor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_fmt(format_args!("{self}"))
        //f.write_fmt(format_args!("Tensor {{ id = {:?} }}", self.id))
    }
}

impl Display for Tensor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // TODO don't print the whole tensor if it is too big
        let precision = f.precision().unwrap_or(3);
        let x = self.clone();
        let res = match self.dtype() {
            DType::BF16 => {
                let data: Result<Vec<bf16>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), precision, f.width()),
                    Err(e) => format!("f16 tensor failed to realize {e:?}"),
                }
            }
            DType::F16 => {
                let data: Result<Vec<f16>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), precision, f.width()),
                    Err(e) => format!("f16 tensor failed to realize {e:?}"),
                }
            }
            DType::F32 => {
                let data: Result<Vec<f32>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), precision, f.width()),
                    Err(e) => format!("f32 tensor failed to realize {e:?}"),
                }
            }
            DType::F64 => {
                let data: Result<Vec<f64>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), precision, f.width()),
                    Err(e) => format!("f64 tensor failed to realize {e:?}"),
                }
            }
            DType::F8E4M3 => {
                let data: Result<Vec<f8e4m3>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), precision, f.width()),
                    Err(e) => format!("f8e4m3 tensor failed to realize {e:?}"),
                }
            }
            DType::F8E5M2 => {
                let data: Result<Vec<f8e5m2>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), precision, f.width()),
                    Err(e) => format!("f8e5m2 tensor failed to realize {e:?}"),
                }
            }
            DType::U8 => {
                let data: Result<Vec<u8>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), 0, f.width()),
                    Err(e) => format!("u8 tensor failed to realize {e:?}"),
                }
            }
            DType::U16 => {
                let data: Result<Vec<u16>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), 0, f.width()),
                    Err(e) => format!("u16 tensor failed to realize {e:?}"),
                }
            }
            DType::U32 => {
                let data: Result<Vec<u32>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), 0, f.width()),
                    Err(e) => format!("u32 tensor failed to realize {e:?}"),
                }
            }
            DType::U64 => {
                let data: Result<Vec<u64>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), 0, f.width()),
                    Err(e) => format!("u64 tensor failed to realize {e:?}"),
                }
            }
            DType::I8 => {
                let data: Result<Vec<i8>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), 0, f.width()),
                    Err(e) => format!("i32 tensor failed to realize {e:?}"),
                }
            }
            DType::I16 => {
                let data: Result<Vec<i16>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), 0, f.width()),
                    Err(e) => format!("i32 tensor failed to realize {e:?}"),
                }
            }
            DType::I32 => {
                let data: Result<Vec<i32>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), 0, f.width()),
                    Err(e) => format!("i32 tensor failed to realize {e:?}"),
                }
            }
            DType::I64 => {
                let data: Result<Vec<i64>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), 0, f.width()),
                    Err(e) => format!("i32 tensor failed to realize {e:?}"),
                }
            }
            DType::Bool => {
                let data: Result<Vec<bool>, _> = x.try_into();
                match data {
                    Ok(data) => tensor_to_string(&data, &self.resolve_shape(), 5, f.width()),
                    Err(e) => format!("i32 tensor failed to realize {e:?}"),
                }
            }
        };
        f.write_fmt(format_args!("{res}\ntensor {} {:?}", self.dtype(), self.resolve_shape()))
    }
}

fn tensor_to_string<T: core::fmt::Display>(data: &[T], shape: &[Dim], precision: usize, width: Option<usize>) -> String {
    use core::fmt::Write;
    let n: Dim = shape.iter().product();
    let rank = shape.len();
    let mut res = String::new();
    if data.is_empty() {
        return "[]".into();
    }
    // get maximal width of single value
    let w = width.unwrap_or_else(|| data.iter().map(|x| format!("{x:>.precision$}").len()).max().unwrap_or(0));
    // Rank-0 (scalar): just the value, no brackets.
    if rank == 0 {
        let _ = write!(res, "{:>w$.precision$}", data[0]);
        return res;
    }
    let d0 = shape[rank - 1];
    for (i, x) in data.iter().enumerate() {
        {
            let mut var: Dim = 1;
            let mut r = rank;
            while r > 0 {
                if (i as Dim) % (n / var) == 0 {
                    res += &(" ".repeat(rank - r) + "[".repeat(r - 1).as_str());
                    break;
                }
                var *= shape[rank - r];
                r -= 1;
            }
        }
        let _ = write!(res, "{x:>w$.precision$}");
        if !((i as Dim + 1) % d0 == 0) {
            res += "  ";
        }
        {
            let mut var: Dim = 1;
            let mut r = rank;
            while r > 0 {
                if (i as Dim + 1) % (n / var) == 0 {
                    res += &"]".repeat(r - 1);
                    break;
                }
                var *= shape[rank - r];
                r -= 1;
            }
        }
        if ((i as Dim + 1) % d0 == 0) && i as Dim != n - 1 {
            res += "\n";
        }
    }
    res
}

impl From<&Tensor> for Tensor {
    fn from(value: &Tensor) -> Self {
        value.clone()
    }
}

impl<T: Scalar> From<T> for Tensor {
    fn from(value: T) -> Self {
        let mut rt = RT.lock();
        let id = rt.new_host_tensor(OpId::NULL, Box::new([value])).unwrap();
        Tensor { id }
    }
}

impl<T: Scalar, const D0: usize> From<[T; D0]> for Tensor {
    fn from(data: [T; D0]) -> Self {
        let shape = Tensor::stack(&[Tensor::from(D0 as Dim)]).unwrap();
        Tensor { id: RT.lock().new_host_tensor(shape.id, Box::from(data)).unwrap() }
    }
}

impl<T: Scalar> From<Vec<T>> for Tensor {
    fn from(data: Vec<T>) -> Self {
        let len = data.len() as Dim;
        let shape = Tensor::stack(&[Tensor::from(len)]).unwrap();
        Tensor { id: RT.lock().new_host_tensor(shape.id, data.into_boxed_slice()).unwrap() }
    }
}

impl<T: Scalar + Clone> From<&[T]> for Tensor {
    fn from(data: &[T]) -> Self {
        let len = data.len() as Dim;
        let shape = Tensor::stack(&[Tensor::from(len)]).unwrap();
        Tensor { id: RT.lock().new_host_tensor(shape.id, Box::from(data)).unwrap() }
    }
}

impl<T: Scalar + Clone> From<Vec<Vec<T>>> for Tensor {
    fn from(data: Vec<Vec<T>>) -> Self {
        let rows = data.len() as Dim;
        let cols = data.first().map_or(0, Vec::len) as Dim;
        let flat: Vec<T> = data.into_iter().flatten().collect();
        let shape = Tensor::stack(&[Tensor::from(rows), Tensor::from(cols)]).unwrap();
        Tensor { id: RT.lock().new_host_tensor(shape.id, flat.into_boxed_slice()).unwrap() }
    }
}

impl<T: Scalar + Clone> From<Vec<Vec<Vec<T>>>> for Tensor {
    fn from(data: Vec<Vec<Vec<T>>>) -> Self {
        let depth = data.len() as Dim;
        let rows = data.first().map_or(0, Vec::len) as Dim;
        let cols = data.first().and_then(|v| v.first()).map_or(0, Vec::len) as Dim;
        let flat: Vec<T> = data.into_iter().flatten().flatten().collect();
        let shape = Tensor::stack(&[Tensor::from(depth), Tensor::from(rows), Tensor::from(cols)]).unwrap();
        Tensor { id: RT.lock().new_host_tensor(shape.id, flat.into_boxed_slice()).unwrap() }
    }
}

impl<T: Scalar, const D0: usize, const D1: usize> From<[[T; D1]; D0]> for Tensor {
    fn from(data: [[T; D1]; D0]) -> Self {
        let data = unsafe { core::slice::from_raw_parts(data[0].as_ptr(), D0 * D1) };
        let data = Box::from(data);
        let shape = Tensor::stack(&[Tensor::from(D0 as Dim), Tensor::from(D1 as Dim)]).unwrap();
        Tensor { id: RT.lock().new_host_tensor(shape.id, data).unwrap() }
    }
}

impl<T: Scalar, const D0: usize, const D1: usize, const D2: usize> From<[[[T; D2]; D1]; D0]> for Tensor {
    fn from(data: [[[T; D2]; D1]; D0]) -> Self {
        let data = unsafe { core::slice::from_raw_parts(data[0][0].as_ptr(), D0 * D1 * D2) };
        let shape = Tensor::stack(&[Tensor::from(D0 as Dim), Tensor::from(D1 as Dim), Tensor::from(D2 as Dim)]).unwrap();
        Tensor { id: RT.lock().new_host_tensor(shape.id, Box::from(data)).unwrap() }
    }
}

impl<T: Scalar, const D0: usize, const D1: usize, const D2: usize, const D3: usize> From<[[[[T; D3]; D2]; D1]; D0]> for Tensor {
    fn from(data: [[[[T; D3]; D2]; D1]; D0]) -> Self {
        let data = unsafe { core::slice::from_raw_parts(data[0][0][0].as_ptr(), D0 * D1 * D2 * D3) };
        let shape = Tensor::stack(&[
            Tensor::from(D0 as Dim),
            Tensor::from(D1 as Dim),
            Tensor::from(D2 as Dim),
            Tensor::from(D3 as Dim),
        ])
        .unwrap();
        Tensor { id: RT.lock().new_host_tensor(shape.id, Box::from(data)).unwrap() }
    }
}

impl PartialEq<f32> for Tensor {
    fn eq(&self, other: &f32) -> bool {
        let data: f32 = self.clone().try_into().unwrap();
        Scalar::is_equal(data, *other)
    }
}

impl PartialEq<f64> for Tensor {
    fn eq(&self, other: &f64) -> bool {
        let data: f64 = self.clone().try_into().unwrap();
        Scalar::is_equal(data, *other)
    }
}

impl PartialEq<i32> for Tensor {
    fn eq(&self, other: &i32) -> bool {
        let data: i32 = self.clone().try_into().unwrap();
        Scalar::is_equal(data, *other)
    }
}

impl<T: Scalar> PartialEq<Vec<T>> for Tensor {
    fn eq(&self, other: &Vec<T>) -> bool {
        if self.resolve_shape() != [other.len() as Dim] {
            return false;
        }
        match self.clone().try_into() {
            Ok(data) => {
                let data: Vec<T> = data;
                for (x, y) in data.into_iter().zip(other) {
                    if !Scalar::is_equal(x, *y) {
                        return false;
                    }
                }
                true
            }
            Err(e) => {
                panic!("{e}");
            }
        }
    }
}

impl<T: Scalar> PartialEq<Vec<Vec<T>>> for Tensor {
    fn eq(&self, other: &Vec<Vec<T>>) -> bool {
        if self.resolve_shape() != [other.len() as Dim, other[0].len() as Dim] {
            return false;
        }
        match self.clone().try_into() {
            Ok(data) => {
                let data: Vec<T> = data;
                for (x, y) in data.into_iter().zip(other.iter().flatten()) {
                    if !Scalar::is_equal(x, *y) {
                        return false;
                    }
                }
                true
            }
            Err(e) => {
                panic!("{e}");
            }
        }
    }
}

impl<T: Scalar> PartialEq<Vec<Vec<Vec<T>>>> for Tensor {
    fn eq(&self, other: &Vec<Vec<Vec<T>>>) -> bool {
        if self.resolve_shape() != [other.len() as Dim, other[0].len() as Dim, other[0][0].len() as Dim] {
            return false;
        }
        match self.clone().try_into() {
            Ok(data) => {
                let data: Vec<T> = data;
                for (x, y) in data.into_iter().zip(other.iter().flatten().flatten()) {
                    if !Scalar::is_equal(x, *y) {
                        return false;
                    }
                }
                true
            }
            Err(e) => {
                panic!("{e}");
            }
        }
    }
}

impl<T: Scalar, const D0: usize> PartialEq<[T; D0]> for Tensor {
    fn eq(&self, other: &[T; D0]) -> bool {
        if self.resolve_shape() != [D0 as Dim] {
            return false;
        }
        match self.clone().try_into() {
            Ok(data) => {
                let data: [T; D0] = data;
                for (x, y) in data.into_iter().zip(other) {
                    if !Scalar::is_equal(x, *y) {
                        return false;
                    }
                }
                true
            }
            Err(e) => {
                panic!("{e}");
            }
        }
    }
}

impl<T: Scalar, const D0: usize, const D1: usize> PartialEq<[[T; D1]; D0]> for Tensor {
    fn eq(&self, other: &[[T; D1]; D0]) -> bool {
        if self.resolve_shape() != [D0 as Dim, D1 as Dim] {
            return false;
        }
        match self.clone().try_into() {
            Ok(data) => {
                let data: [[T; D1]; D0] = data;
                for (x, y) in data.into_iter().flatten().zip(other.iter().flatten()) {
                    if !Scalar::is_equal(x, *y) {
                        return false;
                    }
                }
                true
            }
            Err(e) => {
                panic!("{e}");
            }
        }
    }
}

impl<T: Scalar, const D0: usize, const D1: usize, const D2: usize> PartialEq<[[[T; D2]; D1]; D0]> for Tensor {
    fn eq(&self, other: &[[[T; D2]; D1]; D0]) -> bool {
        if self.resolve_shape() != [D0 as Dim, D1 as Dim, D2 as Dim] {
            return false;
        }
        match self.clone().try_into() {
            Ok(data) => {
                let data: [[[T; D2]; D1]; D0] = data;
                for (x, y) in data.into_iter().flatten().flatten().zip(other.iter().flatten().flatten()) {
                    if !Scalar::is_equal(x, *y) {
                        return false;
                    }
                }
                true
            }
            Err(e) => {
                panic!("{e}");
            }
        }
    }
}

impl<T: Scalar, const D0: usize, const D1: usize, const D2: usize, const D3: usize> PartialEq<[[[[T; D3]; D2]; D1]; D0]>
    for Tensor
{
    fn eq(&self, other: &[[[[T; D3]; D2]; D1]; D0]) -> bool {
        if self.resolve_shape() != [D0 as Dim, D1 as Dim, D2 as Dim, D3 as Dim] {
            return false;
        }
        match self.clone().try_into() {
            Ok(data) => {
                let data: [[[[T; D3]; D2]; D1]; D0] = data;
                for (x, y) in data.into_iter().flatten().flatten().flatten().zip(other.iter().flatten().flatten().flatten()) {
                    if !Scalar::is_equal(x, *y) {
                        return false;
                    }
                }
                true
            }
            Err(e) => {
                panic!("{e}");
            }
        }
    }
}

impl<T: Scalar, const D0: usize, const D1: usize, const D2: usize, const D3: usize, const D4: usize>
    PartialEq<[[[[[T; D4]; D3]; D2]; D1]; D0]> for Tensor
{
    fn eq(&self, other: &[[[[[T; D4]; D3]; D2]; D1]; D0]) -> bool {
        if self.resolve_shape() != [D0 as Dim, D1 as Dim, D2 as Dim, D3 as Dim, D4 as Dim] {
            return false;
        }
        match self.clone().try_into() {
            Ok(data) => {
                let data: [[[[[T; D4]; D3]; D2]; D1]; D0] = data;
                for (x, y) in data
                    .into_iter()
                    .flatten()
                    .flatten()
                    .flatten()
                    .flatten()
                    .zip(other.iter().flatten().flatten().flatten().flatten())
                {
                    if !Scalar::is_equal(x, *y) {
                        return false;
                    }
                }
                true
            }
            Err(e) => {
                panic!("{e}");
            }
        }
    }
}

impl Neg for Tensor {
    type Output = Tensor;
    fn neg(self) -> Self::Output {
        Tensor { id: RT.lock().unary(self.id, UOp::Neg) }
    }
}

impl Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Self::Output {
        Tensor { id: RT.lock().unary(self.id, UOp::Neg) }
    }
}

impl Not for Tensor {
    type Output = Tensor;
    fn not(self) -> Self::Output {
        self.equal(0).unwrap()
    }
}

impl Not for &Tensor {
    type Output = Tensor;
    fn not(self) -> Self::Output {
        self.equal(0).unwrap()
    }
}
