// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Custom kernel compilation for GPU-specific operations.
//!
//! This module provides support for custom kernel compilation,
//! allowing backends to generate and execute custom kernels
//! for operations not covered by the standard kernel IR.
//!
//! Custom kernels are typically used for:
//!
//! - GPU-specific operations (e.g., WMMA, tensor cores)
//! - Specialized kernels with unique memory access patterns
//! - Backend-specific optimizations
//!
//! The custom kernel system allows backends to compile kernels
//! to their native instruction set and cache them for repeated use.

use std::ops::{Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive};
use std::sync::Arc;

use crate::backend::{Cmd, CmdQueue, DeviceInfo, GwsDim, LaunchArg, Placement, PlanDim, ProgramId, Shard};
use crate::dtype::Constant;
use crate::error::BackendError;
use crate::graph::OpNode;
use crate::kernel::{
    BOp, GPUOp, IDX_T, Kernel, LdMatrixDims, LdMatrixNum, LdMatrixTrans, LdMatrixType, MMADType, MMADims, MMALayout, MemScope,
    Op, OpId, PTXOp, ParamKind, RangeKind, SourceBlock, UOp, ops::TileDim,
};
use crate::runtime::{Runtime, TensorData};
use crate::shape::UAxis;
use crate::slab::Slab;
use crate::symbolic::{Expr, ExprId};
use crate::tensor::TensorId;
use crate::types::TinyVec;
use crate::{DType, Tensor, ZyxError, bf16, f16, shape::Dim};
use crate::{Dev, Map, Scalar, Set};

/// A compiled kernel ready for repeated execution.
///
/// Dropping a `CompiledKernel` does **not** release the device program:
/// the program registry is intentionally append-only (programs leak, bounded
/// by kernel-hash deduplication), so `ProgramId`s held by egraph nodes and
/// execution plans stay valid for the process lifetime. Releasing a program
/// whose id is still referenced elsewhere could silently launch a *different*
/// program after slab id reuse.
#[derive(Debug)]
pub struct CompiledKernel {
    program: ProgramId,
    inputs: Vec<DType>,
    outputs: Vec<DType>,
    /// Compile-time perf estimate (flops, global bytes read, global bytes
    /// written) from `Kernel::flop_mem_rw`. `Some` only when the dev debug
    /// bit was set at compile; eager launches with `Some` use timed launch.
    perf: Option<(u64, u64, u64)>,
}

impl Kernel {
    /// Create a new custom kernel targeting a specific device.
    ///
    /// Two approaches for inputs:
    /// - **Manual gidx**: `param(dtype, shape)` + manual global index computation
    /// - **LoadView**: `push_back(Op::LoadView(...))` — `compile()` adds thread indices.
    ///
    /// # Example
    ///
    /// ```rust
    /// use zyx::kernel::{Kernel, Dev, ParamKind};
    /// use zyx::DType;
    ///
    /// let mut kernel = Kernel::new(Dev::Auto);
    /// let n = 4;
    /// let inp = kernel.param(DType::F32);
    /// let len = kernel.const_idx(n);
    /// let gidx = kernel.group_range(0, len);
    /// let loaded = kernel.load(inp, gidx);
    /// let doubled = kernel.add(loaded, loaded);
    /// let out = kernel.param_mut(DType::F32);
    /// kernel.store(out, doubled, gidx);
    /// ```
    pub fn new(dev: Dev) -> Self {
        // Auto is a late-bound placeholder: the device (and its info) is
        // resolved at compile time (see compile); concrete devices bind now.
        // An unavailable device binds None and fails at compile() with an
        // error (never a panic), so callers can skip gracefully.
        let dev_info = if dev == Dev::Auto { None } else { dev.info().ok() };
        Self { ops: Slab::new(), head: OpId::NULL, tail: OpId::NULL, dev, dev_info, param_bounds: Vec::new() }
    }

    /// Compile the kernel. Consumes `self`.
    ///
    /// Runs movement-op unfolding and [`Kernel::verify`] before compilation.
    ///
    /// # Panics
    ///
    /// If the kernel IR is invalid (see [`Kernel::verify`]).
    ///
    /// # Errors
    ///
    /// If device initialization or compilation fails.
    ///
    /// # Example
    ///
    /// Build a simple element-wise doubling kernel using [`Dev::Auto`] to
    /// let the runtime pick the first available device:
    ///
    /// ```rust
    /// use zyx::kernel::{Kernel, Dev, ParamKind};
    /// use zyx::{DType, Tensor, ZyxError};
    ///
    /// let mut kernel = Kernel::new(Dev::Auto);
    /// let n = 4;
    /// let inp = kernel.param(DType::F32);
    /// let out = kernel.param_mut(DType::F32);
    /// let len = kernel.const_idx(n);
    /// let gidx = kernel.group_range(0, len);
    /// let loaded = kernel.load(inp, gidx);
    /// let doubled = kernel.add(loaded, loaded);
    /// kernel.store(out, doubled, gidx);
    ///
    /// let compiled = kernel.compile()?;
    /// let x = Tensor::from([1.0f32, 2.0, 3.0, 4.0]).to(compiled.device())?;
    /// let result = compiled.forward(&[&x], vec![[n]])?;
    /// let data: Vec<f32> = result.into_iter().next().unwrap().try_into()?;
    /// assert_eq!(data, vec![2.0, 4.0, 6.0, 8.0]);
    /// # Ok::<_, ZyxError>(())
    /// ```
    pub fn compile(mut self) -> Result<CompiledKernel, ZyxError> {
        self.linearize();
        // After linearization the parameter shapes are no longer meaningful
        // (the same clear happens inside `linearize` for kernels it processes);
        // clear them here too so kernels that skip linearization (already
        // lowered by hand) don't require shape consts to be ordered before the
        // params that reference them.
        for node in self.ops.values_mut() {
            if let Op::Param { shape, .. } = &mut node.op {
                *shape = OpId::NULL;
            }
        }

        // Scheduling, constant folding and DCE belong to the device epilogue:
        // it runs them (folding, CSE and DCE end `devectorize`) on every path
        // that reaches a backend, so doing them here as well would hand the
        // two paths different orders for the same kernel.
        self.verify();

        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut op_id = self.head;
        while !op_id.is_null() {
            if let Op::Param { dtype, kind, .. } = self.ops[op_id].op {
                match kind {
                    ParamKind::Variable | ParamKind::Global => inputs.push(dtype),
                    ParamKind::GlobalMut => outputs.push(dtype),
                }
            }
            op_id = self.next_op(op_id);
        }

        if outputs.is_empty() {
            return Err(ZyxError::BackendError(BackendError {
                status: crate::error::ErrorStatus::KernelCompilation,
                context: "Kernel must have at least one output.".to_string().into(),
            }));
        }

        // Get shapes and dtypes for inputs and outputs

        let device_id = if self.dev == Dev::Auto {
            // Resolve Auto to the fastest available device (highest
            // free_compute, same ranking pick_device uses).
            let mut ranked: Vec<(Dev, u128)> = Vec::new();
            for dev in Dev::all() {
                ranked.push((dev, dev.free_compute()?));
            }
            ranked.sort_unstable_by_key(|&(_, compute)| compute);
            ranked.reverse();
            ranked.into_iter().next().map(|(dev, _)| dev).ok_or(ZyxError::NoBackendAvailable)?
        } else {
            self.dev
        };
        // Bind the resolved device so codegen can read dev_info
        // (placeholders carry None until bound here).
        self.dev = device_id;
        self.dev_info = Some(device_id.info()?);
        if crate::debug_mask().ir() {
            self.debug();
        }
        // TT lowering runs here (custom kernels bypass the autotune
        // epilogue); other backends no-op inside.
        self.device_epilogue()?;
        let debug_asm = crate::debug_mask().asm();
        let program_id = device_id.compile(&self, debug_asm)?;
        // Dev debug bit: record the compile-time perf estimate so eager
        // launches can time themselves with `launch_timed`.
        let perf = crate::debug_mask().dev().then(|| self.flop_mem_rw());
        let program = crate::backend::ProgramId { dev: device_id, program_id };
        Ok(CompiledKernel { program, inputs, outputs, perf })
    }

    /// Append a hand-written backend source block (e.g. a custom compute
    /// section). The kernel keeps its existing ops: `render` passes a
    /// kernel that already holds a `Source` through untouched, and
    /// `compile` launches from the embedded source plus the kernel's
    /// meta ops. Returns the new op id.
    pub fn source(&mut self, src: &str) -> OpId {
        self.push_back(Op::Source(SourceBlock(src.into())))
    }

    /// Append a hand-written backend source block together with the launch
    /// descriptor the backend reads for it: the kernel's `Param` kinds in head
    /// order, the grid, and the block size.
    ///
    /// A kernel that holds a `Source` is rendered exactly as written — `render`
    /// never re-lowers it and the device epilogue is skipped — so it must
    /// already carry the descriptor, which the backends take from the first
    /// four ops. They are inserted ahead of the kernel's own `Param` ops.
    pub fn push_source(&mut self, src: &str, grid: [u32; 3], lws: [u32; 3]) -> OpId {
        let mut kinds: Vec<ParamKind> = Vec::new();
        let mut op_id = self.head;
        while !op_id.is_null() {
            if let Op::Param { kind, .. } = self.ops[op_id].op {
                kinds.push(kind);
            }
            op_id = self.next_op(op_id);
        }
        let mut gws = [
            GwsDim::Const(Dim::from(1u32)),
            GwsDim::Const(Dim::from(1u32)),
            GwsDim::Const(Dim::from(1u32)),
        ];
        for (slot, g) in gws.iter_mut().zip(grid) {
            *slot = GwsDim::Const(Dim::from(g));
        }
        // Inserted one at a time ahead of the head, so the last one inserted
        // (the param kinds) ends up first: the descriptor's own order.
        let mut source = OpId::NULL;
        for op in [
            Op::Source(SourceBlock(src.into())),
            Op::GPU(Box::new(GPUOp::LocalWorkSize(lws))),
            Op::GPU(Box::new(GPUOp::Grid(gws))),
            Op::GPU(Box::new(GPUOp::Params(kinds.into_boxed_slice()))),
        ] {
            let at = self.insert_before(self.head, op);
            if matches!(self.ops[at].op, Op::Source(_)) {
                source = at;
            }
        }
        source
    }

    /// Append a GPU local work size (work-items per work-group / threads
    /// per block, x/y/z). Launch configuration only: no value, no
    /// operands. Returns the new op id.
    pub fn local_work_size(&mut self, size: [u32; 3]) -> OpId {
        self.push_back(Op::GPU(Box::new(GPUOp::LocalWorkSize(size))))
    }

    /// Permute tensor axes.
    pub fn permute(&mut self, x: OpId, axes: &[UAxis]) -> OpId {
        let axes = TinyVec::new(axes);
        self.push_back(Op::Permute { x, axes })
    }

    /// Reshape tensor. `shape` is the (pre-built) output shape op: a single
    /// const for rank-1, or a `stack` of per-dimension ops otherwise.
    pub fn reshape(&mut self, x: OpId, shape: OpId) -> OpId {
        self.push_back(Op::Reshape { x, shape })
    }

    /// Expand tensor (adds singleton dims). `shape` is the pre-built output
    /// shape op (const for rank-1, or a `stack` of per-dimension ops).
    pub fn expand(&mut self, x: OpId, shape: OpId) -> OpId {
        self.push_back(Op::Expand { x, shape })
    }

    /// Pad axis `axis` with `lp` zeros on the left, to total length `len`
    /// (right padding is `len - lp - orig_len`).
    pub fn pad(&mut self, x: OpId, axis: UAxis, lp: impl IntoOp, len: impl IntoOp) -> OpId {
        let lp = lp.into_op(self);
        let len = len.into_op(self);
        self.push_back(Op::Pad { x, axis, lp, len })
    }

    /// Narrow axis `axis` to `len` elements starting at `start`.
    pub fn narrow(&mut self, x: OpId, axis: UAxis, start: impl IntoOp, len: impl IntoOp) -> OpId {
        let start = start.into_op(self);
        let len = len.into_op(self);
        self.push_back(Op::Narrow { x, axis, start, len })
    }

    /// Flip tensor axes.
    pub fn flip(&mut self, x: OpId, axes: &[UAxis]) -> OpId {
        debug_assert!(!axes.is_empty(), "flip: axes must not be empty");
        let axes = TinyVec::new(axes);
        self.push_back(Op::Flip { x, axes })
    }

    /// Sum over the last dimension (given by `reduce_axis`).
    pub fn reduce_sum(&mut self, x: OpId, reduce_axis: impl IntoOp) -> OpId {
        let reduce_axis = reduce_axis.into_op(self);
        self.push_back(Op::Reduce { x, rop: BOp::Add, reduce_axis })
    }

    /// Max over the last dimension (given by `reduce_axis`).
    pub fn reduce_max(&mut self, x: OpId, reduce_axis: impl IntoOp) -> OpId {
        let reduce_axis = reduce_axis.into_op(self);
        self.push_back(Op::Reduce { x, rop: BOp::Max, reduce_axis })
    }

    /// Product over the last dimension (given by `reduce_axis`).
    pub fn reduce_prod(&mut self, x: OpId, reduce_axis: impl IntoOp) -> OpId {
        let reduce_axis = reduce_axis.into_op(self);
        self.push_back(Op::Reduce { x, rop: BOp::Mul, reduce_axis })
    }

    /// Constant data value (uses natural dtype).
    /// For index constants, use [`Kernel::const_idx`].
    pub fn const_val<T: Scalar>(&mut self, val: T) -> OpId {
        self.push_back(Op::Const(Constant::new(val)))
    }

    /// Constant index value (normalized to index type).
    /// For data constants, use [`Kernel::const_val`].
    pub fn const_idx<T: Scalar>(&mut self, val: T) -> OpId {
        self.push_back(Op::Const(Constant::idx(val)))
    }

    /// Create multiple constant indices.
    pub fn const_idxs<const N: usize, T: Scalar>(&mut self, vals: [T; N]) -> [OpId; N] {
        core::array::from_fn(|i| self.const_idx(vals[i]))
    }

    /// Create a kernel input param (global memory read-only argument).
    /// The param id is one past the highest existing param id: distinct
    /// nodes stay distinct (callers wanting shared identity pass an
    /// explicit id via the replay paths instead of minting here).
    pub fn param(&mut self, dtype: DType) -> OpId {
        let mut id = 0;
        for (_, op) in self.iter_unordered() {
            if let Op::Param { id: pid, .. } = op {
                id = core::cmp::max(id, *pid);
            }
        }
        self.push_back(Op::Param { dtype, kind: ParamKind::Global, shape: OpId::NULL, id: id + 1, bounds: 0 })
    }

    /// Create a kernel input param with a shape descriptor.
    pub fn param_shape(&mut self, dtype: DType, shape: OpId) -> OpId {
        let mut id = 0;
        for (_, op) in self.iter_unordered() {
            if let Op::Param { id: pid, .. } = op {
                id = core::cmp::max(id, *pid);
            }
        }
        self.push_back(Op::Param { dtype, kind: ParamKind::Global, shape, id: id + 1, bounds: 0 })
    }

    /// Create a kernel output param (global memory mutable argument).
    pub fn param_mut(&mut self, dtype: DType) -> OpId {
        let mut id = 0;
        for (_, op) in self.iter_unordered() {
            if let Op::Param { id: pid, .. } = op {
                id = core::cmp::max(id, *pid);
            }
        }
        self.push_back(Op::Param { dtype, kind: ParamKind::GlobalMut, shape: OpId::NULL, id: id + 1, bounds: 0 })
    }

    /// Create a kernel mutable output param with a shape descriptor.
    pub fn param_mut_shape(&mut self, dtype: DType, shape: OpId) -> OpId {
        let mut id = 0;
        for (_, op) in self.iter_unordered() {
            if let Op::Param { id: pid, .. } = op {
                id = core::cmp::max(id, *pid);
            }
        }
        self.push_back(Op::Param { dtype, kind: ParamKind::GlobalMut, shape, id: id + 1, bounds: 0 })
    }

    /// Create a scalar variable param (its value lives in the backend pools' variable slots).
    pub fn variable(&mut self, dtype: DType) -> OpId {
        let mut id = 0;
        for (_, op) in self.iter_unordered() {
            if let Op::Param { id: pid, .. } = op {
                id = core::cmp::max(id, *pid);
            }
        }
        self.push_back(Op::Param { dtype, kind: ParamKind::Variable, shape: OpId::NULL, id: id + 1, bounds: 0 })
    }

    /// Create multiple scalar variable params (see [`Kernel::variable`]).
    pub fn variables<const N: usize>(&mut self, dtypes: [DType; N]) -> [OpId; N] {
        dtypes.map(|dtype| self.variable(dtype))
    }

    /// Create multiple kernel input params (see [`Kernel::param`]).
    pub fn params<const N: usize>(&mut self, dtypes: [DType; N]) -> [OpId; N] {
        dtypes.map(|dtype| self.param(dtype))
    }

    /// Build a shape op from dimension values.
    ///
    /// A negative dim (`-1`) marks a dynamic/symbolic dimension and becomes a
    /// scalar `Param { kind: Variable }` of `IDX_T`; any nonnegative dim
    /// becomes a const index. Returns `OpId::NULL` for rank-0, the single dim op for rank-1,
    /// or a `Stack` for higher ranks.
    pub fn add_shape(&mut self, shape: &[Dim]) -> OpId {
        let dim_ops: Vec<OpId> = shape.iter().map(|&d| if d < 0 { self.variable(IDX_T) } else { self.const_idx(d) }).collect();
        match dim_ops.len() {
            0 => OpId::NULL,
            1 => dim_ops[0],
            _ => self.stack(&dim_ops),
        }
    }

    /// Create a storage (kernel-internal memory). The `len` must resolve to
    /// a constant (the buffer size is baked into the IR).
    pub fn storage(&mut self, dtype: DType, scope: MemScope, len: impl IntoOp) -> OpId {
        let len_op = len.into_op(self);
        let len =
            self.resolve_const(len_op).and_then(crate::dtype::Constant::as_dim).expect("storage: len must resolve to a constant");
        self.push_back(Op::Storage { dtype, scope, len, id: 0 })
    }

    /// Create a zero-initialized `MemScope::Register` storage of `len` elements.
    ///
    /// Returns the storage id. A register storage is a register file, not an
    /// array: its elements are lanes of this thread, so the zero-init is one
    /// lane-indexed store that `devectorize` unfolds into one store per slot.
    /// A loop would leave a runtime index into a register file, which no
    /// backend can address.
    pub fn zeros(&mut self, dtype: DType, len: impl IntoOp) -> OpId {
        let acc = self.storage(dtype, MemScope::Register, len);
        let len = match self.ops[acc].op {
            Op::Storage { len, .. } => len,
            _ => unreachable!("zeros: storage op expected"),
        };
        let zero = self.push_back(Op::Const(dtype.zero_constant()));
        // The lane axis is the next free one, so the store covers exactly the
        // storage's slots.
        let mut axis = 0u32;
        for (_, op) in self.iter_unordered() {
            if let Op::Unroll { axis: a, .. } = op {
                axis = Ord::max(axis, a + 1);
            }
        }
        let lanes = u16::try_from(len).expect("zeros: register storage wider than an unroll lane");
        let lane = self.push_back(Op::Unroll { axis, len: lanes });
        self.store(acc, zero, lane);
        acc
    }

    /// Create a `MemScope::Circular` storage of `ntiles` standard 32 x 32
    /// tiles (`ntiles * 1024` elements).
    pub fn circular_storage(&mut self, dtype: DType, ntiles: i64) -> OpId {
        self.storage(dtype, MemScope::Circular, ntiles * 1024)
    }

    /// Group (block) index.
    pub fn group_range(&mut self, axis: u32, len: impl IntoOp) -> OpId {
        let len = len.into_op(self);
        self.push_back(Op::Range { axis, kind: RangeKind::Group(len) })
    }

    /// Group (block) indices, one per axis in order (see [`Kernel::group_range`]).
    pub fn group_ranges<const N: usize>(&mut self, lens: [impl IntoOp; N]) -> [OpId; N] {
        core::array::from_fn(|axis| self.group_range(axis as u32, lens[axis]))
    }

    /// Local thread indices, one per axis in order (see [`Kernel::local_range`]).
    pub fn local_ranges<const N: usize>(&mut self, lens: [u32; N]) -> [OpId; N] {
        core::array::from_fn(|axis| self.local_range(axis as u32, lens[axis]))
    }

    /// Local thread index.
    pub fn local_range(&mut self, axis: u32, len: u32) -> OpId {
        self.push_back(Op::Range { axis, kind: RangeKind::Local(len) })
    }

    /// Unfold lane: `len` parallel copies on `axis`, a *value* dimension
    /// rather than a thread or loop. Every op that consumes the lane is
    /// expanded per lane by `devectorize` (or kept as a vector width where the
    /// access is contiguous), so a kernel written with lanes is the parallel
    /// structure and the unfolded scalar form comes from the epilogue.
    ///
    /// `axis` picks which value dimension the lane occupies: lanes that compose
    /// (a vector width and a step count, say) must sit on different axes, or
    /// their shapes fail to broadcast.
    pub fn unroll(&mut self, axis: u32, len: u16) -> OpId {
        self.push_back(Op::Unroll { axis, len })
    }

    /// Warp lane index derived from a local thread range.
    ///
    /// Local axis 0 is the hardware warp: its value is the lane id within the
    /// warp (`0..warp_size`, warp size from the device info), so the range
    /// itself is the lane id. The range must be on axis 0 and have length
    /// `warp_size`; this method only validates that and returns it.
    pub fn warp(&mut self, local_id: OpId) -> OpId {
        let (axis, len) = match &self.ops[local_id].op {
            Op::Range { axis, kind: RangeKind::Local(len), .. } => (*axis, *len),
            _ => panic!("warp: local_id must reference a local range op"),
        };
        let warp_size = u32::from(self.device_info().warp_size);
        assert!(
            axis == 0 && len == warp_size,
            "warp: the lane is local axis 0 with length {warp_size}, got axis {axis} length {len}"
        );
        local_id
    }

    /// Load from `src` at `index` (scalar shape: one element).
    pub fn load(&mut self, src: OpId, index: impl IntoOp) -> OpId {
        let index = index.into_op(self);
        self.load_op(src, index, &[])
    }

    /// Load a vector of `size` elements from `src` at `index`.
    pub fn load_vector(&mut self, src: OpId, index: impl IntoOp, size: u16) -> OpId {
        let index = index.into_op(self);
        self.load_op(src, index, &[Dim::from(size)])
    }

    /// Load an `x` × `y` contiguous tile from `src` at `index` (strides
    /// implied by the reverse-product rule).
    pub fn load_tile(&mut self, src: OpId, index: impl IntoOp, x: u16, y: u16) -> OpId {
        let index = index.into_op(self);
        self.load_block(src, index, &[Dim::from(x), Dim::from(y)])
    }

    /// Load a shape-`block` contiguous tile from `src` at `index`.
    fn load_block(&mut self, src: OpId, index: OpId, block: &[Dim]) -> OpId {
        self.load_op(src, index, block)
    }

    /// Load a standard 32 x 32 circular tile from `src` at `index`.
    pub fn load_cb(&mut self, src: OpId, index: impl IntoOp) -> OpId {
        debug_assert!(
            matches!(self.ops[src].op, Op::Storage { scope: MemScope::Circular, .. }),
            "load_circular: src {src} is not a Circular storage"
        );
        self.load_tile(src, index, 32, 32)
    }

    /// Load a standard 32 x 32 tile from a `MemScope::Register` acc
    /// storage at `index` (SSA threading, no traffic).
    pub fn load_register_tile(&mut self, src: OpId, index: impl IntoOp) -> OpId {
        debug_assert!(
            matches!(self.ops[src].op, Op::Storage { scope: MemScope::Register, .. }),
            "load_register_tile: src {src} is not a Register storage"
        );
        self.load_tile(src, index, 32, 32)
    }

    /// Load a standard 32 x 32 tile from a DRAM (`Global`/`GlobalMut`)
    /// param at `index`.
    pub fn load_global_tile(&mut self, src: OpId, index: impl IntoOp) -> OpId {
        debug_assert!(
            matches!(self.ops[src].op, Op::Param { kind: ParamKind::Global, .. } | Op::Param { kind: ParamKind::GlobalMut, .. }),
            "load_global_tile: src {src} is not a DRAM param"
        );
        self.load_tile(src, index, 32, 32)
    }

    fn load_op(&mut self, src: OpId, index: OpId, block: &[Dim]) -> OpId {
        debug_assert!(
            matches!(self.ops[src].op, Op::Param { .. } | Op::Storage { .. }),
            "load_op: src {src} must be a Param or Storage (access base)"
        );
        let src_idx = self.lane_tree(index, block);
        self.push_back(Op::Load { src, src_idx })
    }

    /// Builds the lane index over `base` for a contiguous `block`
    /// access: `base` for scalars, `base + Unroll{axis: 0, len}` for
    /// vectors (lanes are adjacent, stride 1 implied), and
    /// `base + Σ Unroll{axis: i, len: len_i} * stride_i` (row-major
    /// consecutive strides) for tiles.
    pub(crate) fn lane_tree(&mut self, base: OpId, block: &[Dim]) -> OpId {
        let mut idx = base;
        let n = block.len();
        for (i, &len) in block.iter().enumerate() {
            let lanes =
                self.push_back(Op::Unroll { axis: i as u32, len: u16::try_from(len).expect("block lane count overflows u16") });
            let term = if i == n - 1 {
                lanes
            } else {
                let mut stride = 1 as Dim;
                for &l in &block[i + 1..] {
                    stride *= l;
                }
                let stride_op =
                    self.push_back(Op::Const(Constant::new(u16::try_from(stride).expect("block stride overflows u16"))));
                self.push_back(Op::Binary { x: lanes, y: stride_op, bop: BOp::Mul })
            };
            idx = self.push_back(Op::Binary { x: idx, y: term, bop: BOp::Add });
        }
        idx
    }

    /// Store `x` to `dst` at `index` (scalar shape: one element).
    pub fn store(&mut self, dst: OpId, x: OpId, index: impl IntoOp) {
        let index = index.into_op(self);
        self.store_op(dst, x, index, &[])
    }

    /// Whole-view store: `x` is written through `dst` with no explicit
    /// destination index. The linearizer unfolds `dst` (a shaped view) into
    /// its base param and index.
    pub fn store_plain(&mut self, dst: OpId, x: OpId) -> OpId {
        self.push_back(Op::Store { dst, dst_idx: OpId::NULL, src: x })
    }

    /// Store a vector of `size` elements to `dst` at `index`.
    pub fn store_vector(&mut self, dst: OpId, x: OpId, index: impl IntoOp, size: u16) {
        let index = index.into_op(self);
        self.store_op(dst, x, index, &[Dim::from(size)])
    }

    /// Store an `x` × `y` contiguous tile to `dst` at `index` (strides
    /// implied by the reverse-product rule).
    pub fn store_tile(&mut self, dst: OpId, x: OpId, index: impl IntoOp, x_size: u16, y_size: u16) {
        let index = index.into_op(self);
        self.store_block(dst, x, index, &[Dim::from(x_size), Dim::from(y_size)])
    }

    /// Store a shape-`block` contiguous tile to `dst` at `index`.
    fn store_block(&mut self, dst: OpId, x: OpId, index: OpId, block: &[Dim]) {
        self.store_op(dst, x, index, block)
    }

    /// Store a standard 32 x 32 circular tile `x` to `dst` at `index`.
    pub fn store_cb(&mut self, dst: OpId, x: OpId, index: impl IntoOp) {
        debug_assert!(
            matches!(self.ops[dst].op, Op::Storage { scope: MemScope::Circular, .. }),
            "store_circular: dst {dst} is not a Circular storage"
        );
        self.store_tile(dst, x, index, 32, 32)
    }

    /// Store a standard 32 x 32 tile `x` to a `MemScope::Register` acc
    /// storage at `index` (SSA threading, no traffic).
    pub fn store_register_tile(&mut self, dst: OpId, x: OpId, index: impl IntoOp) {
        debug_assert!(
            matches!(self.ops[dst].op, Op::Storage { scope: MemScope::Register, .. }),
            "store_register_tile: dst {dst} is not a Register storage"
        );
        self.store_tile(dst, x, index, 32, 32)
    }

    /// Store a standard 32 x 32 tile `x` to a DRAM (`GlobalMut`) param
    /// at `index`.
    pub fn store_global_tile(&mut self, dst: OpId, x: OpId, index: impl IntoOp) {
        debug_assert!(
            matches!(self.ops[dst].op, Op::Param { kind: ParamKind::GlobalMut, .. }),
            "store_global_tile: dst {dst} is not a GlobalMut param"
        );
        self.store_tile(dst, x, index, 32, 32)
    }

    /// Copy a standard 32 x 32 tile from a DRAM param into a
    /// `MemScope::Circular` storage (reader publish). Both ends are
    /// elementwise: `src_idx` addresses DRAM elements, `dst_idx` CB
    /// elements (tile k lives at element offset k*1024). DRAM↔CB
    /// traffic is a `Copy`, never load+store: the native reader emits one
    /// data-mover entry for it, and a circular load feeding a store is a
    /// lowering bug.
    pub fn load_global_to_cb(&mut self, src: OpId, src_idx: impl IntoOp, dst: OpId, dst_idx: impl IntoOp) -> OpId {
        debug_assert!(
            matches!(self.ops[src].op, Op::Param { kind: ParamKind::Global, .. } | Op::Param { kind: ParamKind::GlobalMut, .. }),
            "copy_global_to_circular: src {src} is not a DRAM param"
        );
        debug_assert!(
            matches!(self.ops[dst].op, Op::Storage { scope: MemScope::Circular, .. }),
            "copy_global_to_circular: dst {dst} is not a Circular storage"
        );
        let src_idx = src_idx.into_op(self);
        let src_idx = self.lane_tree(src_idx, &[32, 32]);
        let dst_idx = dst_idx.into_op(self);
        let dst_idx = self.lane_tree(dst_idx, &[32, 32]);
        self.push_back(Op::Copy { src, src_idx, dst, dst_idx })
    }

    /// Copy a standard 32 x 32 tile from a `MemScope::Circular`
    /// storage into a DRAM (`GlobalMut`) param (writer drain).
    /// Both ends are elementwise: `src_idx` addresses CB elements,
    /// `dst_idx` DRAM elements. Same
    /// `Copy`-only traffic rule as
    /// [`Kernel::load_global_to_cb`].
    pub fn store_cb_to_global(&mut self, src: OpId, src_idx: impl IntoOp, dst: OpId, dst_idx: impl IntoOp) -> OpId {
        debug_assert!(
            matches!(self.ops[src].op, Op::Storage { scope: MemScope::Circular, .. }),
            "copy_circular_to_global: src {src} is not a Circular storage"
        );
        debug_assert!(
            matches!(self.ops[dst].op, Op::Param { kind: ParamKind::GlobalMut, .. }),
            "copy_circular_to_global: dst {dst} is not a GlobalMut param"
        );
        let src_idx = src_idx.into_op(self);
        let src_idx = self.lane_tree(src_idx, &[32, 32]);
        let dst_idx = dst_idx.into_op(self);
        let dst_idx = self.lane_tree(dst_idx, &[32, 32]);
        self.push_back(Op::Copy { src, src_idx, dst, dst_idx })
    }

    /// Copy a vector of `size` elements from a DRAM param into a
    /// `MemScope::Circular` storage (reader publish). `src_idx`
    /// addresses DRAM elements, `dst_idx` CB elements. Same `Copy`-only
    /// traffic rule as [`Kernel::load_global_to_cb`].
    pub fn load_global_to_cb_vector(
        &mut self,
        src: OpId,
        src_idx: impl IntoOp,
        dst: OpId,
        dst_idx: impl IntoOp,
        size: u16,
    ) -> OpId {
        debug_assert!(
            matches!(self.ops[src].op, Op::Param { kind: ParamKind::Global, .. } | Op::Param { kind: ParamKind::GlobalMut, .. }),
            "load_global_to_cb_vector: src {src} is not a DRAM param"
        );
        debug_assert!(
            matches!(self.ops[dst].op, Op::Storage { scope: MemScope::Circular, .. }),
            "load_global_to_cb_vector: dst {dst} is not a Circular storage"
        );
        let src_idx = src_idx.into_op(self);
        let src_idx = self.lane_tree(src_idx, &[Dim::from(size)]);
        let dst_idx = dst_idx.into_op(self);
        let dst_idx = self.lane_tree(dst_idx, &[Dim::from(size)]);
        self.push_back(Op::Copy { src, src_idx, dst, dst_idx })
    }

    /// Copy a single scalar from a DRAM param into a
    /// `MemScope::Circular` storage (reader publish). `src_idx`
    /// addresses the DRAM element, `dst_idx` the CB element. Same
    /// `Copy`-only traffic rule as [`Kernel::load_global_to_cb`].
    /// Direct small NOC read, no index checks (CUDA-style — dynamic
    /// shapes make them impossible): correct iff the runtime addresses
    /// are 64-byte congruent.
    pub fn load_global_to_cb_scalar(&mut self, src: OpId, src_idx: impl IntoOp, dst: OpId, dst_idx: impl IntoOp) -> OpId {
        debug_assert!(
            matches!(self.ops[src].op, Op::Param { kind: ParamKind::Global, .. } | Op::Param { kind: ParamKind::GlobalMut, .. }),
            "load_global_to_cb_scalar: src {src} is not a DRAM param"
        );
        debug_assert!(
            matches!(self.ops[dst].op, Op::Storage { scope: MemScope::Circular, .. }),
            "load_global_to_cb_scalar: dst {dst} is not a Circular storage"
        );
        let src_idx = src_idx.into_op(self);
        let dst_idx = dst_idx.into_op(self);
        // Scalar copy: no lane tree, both indices stay as-is.
        self.push_back(Op::Copy { src, src_idx, dst, dst_idx })
    }

    /// Copy a vector of `size` elements from a `MemScope::Circular`
    /// storage into a DRAM (`GlobalMut`) param (writer drain).
    /// `src_idx` addresses CB elements, `dst_idx` DRAM elements.
    /// Same `Copy`-only traffic rule as
    /// [`Kernel::load_global_to_cb`].
    pub fn store_cb_to_global_vector(
        &mut self,
        src: OpId,
        src_idx: impl IntoOp,
        dst: OpId,
        dst_idx: impl IntoOp,
        size: u16,
    ) -> OpId {
        debug_assert!(
            matches!(self.ops[src].op, Op::Storage { scope: MemScope::Circular, .. }),
            "store_cb_to_global_vector: src {src} is not a Circular storage"
        );
        debug_assert!(
            matches!(self.ops[dst].op, Op::Param { kind: ParamKind::GlobalMut, .. }),
            "store_cb_to_global_vector: dst {dst} is not a GlobalMut param"
        );
        let src_idx = src_idx.into_op(self);
        let src_idx = self.lane_tree(src_idx, &[Dim::from(size)]);
        let dst_idx = dst_idx.into_op(self);
        let dst_idx = self.lane_tree(dst_idx, &[Dim::from(size)]);
        self.push_back(Op::Copy { src, src_idx, dst, dst_idx })
    }

    /// Copy a standard 32 x 32 tile between two `MemScope::Circular`
    /// storages (CB-to-CB movement). Both ends are elementwise:
    /// `src_idx`/`dst_idx` address CB elements (tile k lives at
    /// element offset k*1024). Same `Copy`-only traffic rule as
    /// [`Kernel::load_global_to_cb`]; the native plan carries the
    /// read-side handoff.
    pub fn copy_circular_to_circular(&mut self, src: OpId, src_idx: impl IntoOp, dst: OpId, dst_idx: impl IntoOp) -> OpId {
        debug_assert!(
            matches!(self.ops[src].op, Op::Storage { scope: MemScope::Circular, .. }),
            "copy_circular_to_circular: src {src} is not a Circular storage"
        );
        debug_assert!(
            matches!(self.ops[dst].op, Op::Storage { scope: MemScope::Circular, .. }),
            "copy_circular_to_circular: dst {dst} is not a Circular storage"
        );
        let src_idx = src_idx.into_op(self);
        let src_idx = self.lane_tree(src_idx, &[32, 32]);
        let dst_idx = dst_idx.into_op(self);
        let dst_idx = self.lane_tree(dst_idx, &[32, 32]);
        self.push_back(Op::Copy { src, src_idx, dst, dst_idx })
    }

    fn store_op(&mut self, dst: OpId, x: OpId, index: OpId, block: &[Dim]) {
        debug_assert!(
            matches!(self.ops[dst].op, Op::Param { .. } | Op::Storage { .. }),
            "store_op: dst {dst} must be a Param or Storage (access base)"
        );
        let dst_idx = self.lane_tree(index, block);
        self.push_back(Op::Store { dst, dst_idx, src: x });
    }

    /// Emit a loop over `len`, call `f` to build the body (the closure
    /// receives the kernel and the loop variable), then close the loop.
    pub fn loop_over(&mut self, len: impl IntoOp, f: impl FnOnce(&mut Kernel, OpId)) {
        let len = len.into_op(self);
        let lv = self.push_back(Op::Loop { len });
        f(self, lv);
        self.push_back(Op::EndLoop);
    }

    /// Emit a partition loop whose length is bound later, by the body: the
    /// first [`Kernel::mma`] inside derives `len = shape[K] / chunk` from
    /// its bind and patches the `Op::Loop` in place (the IR is the state).
    /// Panics after the body if no bind ever touched the loop.
    pub fn loop_partition(&mut self, f: impl FnOnce(&mut Kernel, OpId)) {
        let lv = self.push_back(Op::Loop { len: OpId::NULL });
        f(self, lv);
        if matches!(self.ops[lv].op, Op::Loop { len } if len.is_null()) {
            panic!("loop_partition: loop length never bound (no mma used this loop's variable)");
        }
        self.push_back(Op::EndLoop);
    }

    pub(crate) fn unary(&mut self, x: OpId, uop: UOp) -> OpId {
        self.push_back(Op::Unary { x, uop })
    }

    /// `-x`
    pub fn neg(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::Neg)
    }

    /// `~x`
    pub fn bit_not(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::BitNot)
    }

    /// `!x` (logical not)
    pub fn not(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::Not)
    }

    /// `e^x = exp2(x * log2(e))`. Emits `exp2` directly; every backend
    /// supports it, so no per-backend conversion pass is needed.
    pub fn exp(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let dtype = self.dtype(x);
        let log2_e = self.const_val(std::f64::consts::LOG2_E);
        let log2_e = self.cast(log2_e, dtype);
        let mul = self.binary(x, log2_e, BOp::Mul);
        self.unary(mul, UOp::Exp2)
    }

    /// `2^x`
    pub fn exp2(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::Exp2)
    }

    /// Dequant Q4_K nibble: `((input >> (intra*4)) & 15) * scale - offset` as F16.
    /// Returns Vector(8) F16 — one dequantized value per nibble in the u32.
    pub fn dequant_q4_k(&mut self, input: OpId, scale: OpId, offset: OpId) -> OpId {
        let fifteen = self.const_val(15u32);
        let mut outs = Vec::with_capacity(8);
        for intra in 0..8u32 {
            let shift = self.const_idx(intra * 4);
            let shift_u32 = self.cast(shift, DType::U32);
            let shifted = self.binary(input, shift_u32, BOp::BitShiftRight);
            let nibble = self.binary(shifted, fifteen, BOp::BitAnd);
            let nibble_f16 = self.cast(nibble, DType::F16);
            let scaled = self.mul(nibble_f16, scale);
            let v = self.sub(scaled, offset);
            outs.push(v);
        }
        self.stack(&outs)
    }

    /// Dequant Q8_1 int8: cast each of 8 bytes to F16, `* scale + offset` as F16.
    /// Returns Vector(8) F16 — one dequantized value per byte in the u32.
    pub fn dequant_q8_1(&mut self, input: OpId, scale: OpId, offset: OpId) -> OpId {
        let eight = self.const_idx(8u32);
        let ff = self.const_val(0xFFu32);
        let mut outs = Vec::with_capacity(8);
        for byte in 0..8u32 {
            let shift = self.const_idx(byte * 8);
            let shift_u32 = self.cast(shift, DType::U32);
            let shifted = self.binary(input, shift_u32, BOp::BitShiftRight);
            let byte_u32 = self.binary(shifted, ff, BOp::BitAnd);
            let byte_i64 = self.cast(byte_u32, DType::I64);
            let signed = self.sub(byte_i64, eight);
            let signed_f16 = self.cast(signed, DType::F16);
            let scaled = self.mad(signed_f16, scale, offset);
            outs.push(scaled);
        }
        self.stack(&outs)
    }

    /// `ln(x) = log2(x) * ln(2)`
    pub fn ln(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let l = self.log2(x);
        let dtype = self.dtype(x);
        let ln2 = self.const_val(core::f32::consts::LN_2);
        let ln2 = self.cast(ln2, dtype);
        self.mul(l, ln2)
    }

    /// `log2(x)`
    pub fn log2(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::Log2)
    }

    /// `1/x`
    pub fn reciprocal(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::Reciprocal)
    }

    /// `sqrt(x)`
    pub fn sqrt(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::Sqrt)
    }

    /// `1/sqrt(x)`
    pub fn rsqrt(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::Rsqrt)
    }

    /// `sin(x)`
    pub fn sin(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::Sin)
    }

    /// `cos(x)`
    pub fn cos(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::Cos)
    }

    /// `floor(x)`
    pub fn floor(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::Floor)
    }

    /// `trunc(x)`
    pub fn trunc(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::Trunc)
    }

    /// `|x|`
    pub fn abs(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        self.unary(x, UOp::Abs)
    }

    /// `1 / (1 + exp(-x))`.
    pub fn sigmoid(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let nx = self.neg(x);
        let e = self.exp(nx);
        let dtype = self.dtype(x);
        let one = self.const_val(1.0f32);
        let one = self.cast(one, dtype);
        // Tile first: `Kernel::shape` follows the `x` side, so a
        // const-first add would poison the chain to scalar shape and
        // fail `verify` at the tile store (`a + b == b + a` bit-exact).
        let den = self.add(e, one);
        self.reciprocal(den)
    }

    /// `x * sigmoid(x)`.
    pub fn silu(&mut self, x: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let s = self.sigmoid(x);
        self.mul(x, s)
    }

    /// `softplus(x) = log(1 + exp(x))` with the overflow guard: returns `x`
    /// directly above `threshold` (HF default 20.0).
    pub fn softplus(&mut self, x: impl IntoOp, threshold: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let threshold = threshold.into_op(self);
        let big = self.cmpge(x, threshold);
        let e = self.exp(x);
        let dtype = self.dtype(x);
        let one = self.const_val(1.0f32);
        let one = self.cast(one, dtype);
        let sp_in = self.add(one, e);
        let small = self.ln(sp_in);
        self.select(big, x, small)
    }

    pub(crate) fn binary(&mut self, x: OpId, y: OpId, bop: BOp) -> OpId {
        self.push_back(Op::Binary { x, y, bop })
    }

    /// `x + y`
    pub fn add(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::Add)
    }

    /// `x - y`
    pub fn sub(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::Sub)
    }

    /// `x * y`
    pub fn mul(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::Mul)
    }

    /// `x / y`
    pub fn div(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::Div)
    }

    /// `x^y`
    pub fn pow(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::Pow)
    }

    /// `x % y`
    pub fn mod_(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::Mod)
    }

    /// `x and y`
    pub fn and(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::And)
    }

    /// `x < y`
    pub fn cmplt(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::Cmplt)
    }

    /// `x > y`
    pub fn cmpgt(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::Cmpgt)
    }

    /// `x >= y`
    pub fn cmpge(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::Cmpge)
    }

    /// `max(x, y)`
    pub fn max(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::Max)
    }

    /// `x | y`
    pub fn or_(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::Or)
    }

    /// `x & y`
    pub fn and_(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::And)
    }

    /// `x ^ y`
    pub fn bit_xor(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::BitXor)
    }

    /// `x | y`
    pub fn bit_or(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::BitOr)
    }

    /// `x & y`
    pub fn bit_and(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::BitAnd)
    }

    /// `x << y`
    pub fn bit_shift_left(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::BitShiftLeft)
    }

    /// `x >> y`
    pub fn bit_shift_right(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::BitShiftRight)
    }

    /// `x != y`
    pub fn not_eq(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::NotEq)
    }

    /// `x == y`
    pub fn equal(&mut self, x: impl IntoOp, y: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        self.binary(x, y, BOp::Eq)
    }

    /// Warp matrix multiply-accumulate.
    pub fn wmma(&mut self, dims: MMADims, layout: MMALayout, dtype: MMADType, a: OpId, b: OpId, c: OpId) -> OpId {
        self.push_back(Op::Wmma { dims, layout, dtype, a, b, c })
    }

    /// Warp-level `ldmatrix`: load `num` 8x8 `.b16` matrices from local storage
    /// `src` at element index `addr` into the fragment layout `mma.sync`
    /// expects, one 32-bit word per matrix per lane. A PTX instruction, so it
    /// is CUDA-only by construction.
    pub fn ldmatrix(
        &mut self,
        dims: LdMatrixDims,
        num: LdMatrixNum,
        transposed: LdMatrixTrans,
        dtype: LdMatrixType,
        src: OpId,
        addr: impl IntoOp,
    ) -> OpId {
        let addr = addr.into_op(self);
        self.push_back(Op::PTX(Box::new(PTXOp::VLdMatrix { dims, num, trans: transposed, dtype, src, addr })))
    }

    /// Hardware tile matmul: `x @ y` over 32x32 tiles, result in a DST
    /// slot filled by render. `x`/`y` are circular (`load_circular`)
    /// tiles. The op programs the unpacker itself and cannot consume
    /// DST registers.
    pub fn matmul_tile(&mut self, _x: OpId, _y: OpId) -> OpId {
        todo!("matmul_tile builder pending redesign")
    }

    /// Hardware tile transpose. `x` is a circular (`load_circular`)
    /// tile: the op programs the unpacker itself and cannot consume a
    /// DST register.
    pub fn transpose_tile(&mut self, x: OpId) -> OpId {
        debug_assert!(
            matches!(self.ops[x].op, Op::Load { src, .. } if matches!(self.ops[src].op, Op::Storage { scope: MemScope::Circular, .. })),
            "transpose_tile: x {x} is not a load_circular tile"
        );
        todo!("transpose_tile builder pending redesign")
    }

    /// Hardware tile reduce: pure SSA over input tile `x` with `rop`,
    /// returning the reduced tile. On TT (`reduce_tile`) the result
    /// tile carries the values in its first row, rest zeros (packer
    /// masks). Scaling, when needed, is a separate mul over the result,
    /// lowered with its scaler CB by `tt_dataflow_select`. `x` is any rank-2
    /// (tile-shaped) value;
    /// CB attachment is the transport passes' job, never the builder's.
    pub fn reduce_tile(&mut self, x: OpId, _rop: BOp, _kind: TileDim) -> OpId {
        debug_assert!(self.shape(x).len() == 2, "reduce_tile: x {x} is not a tile value");
        todo!("reduce_tile builder pending redesign")
    }

    /// `prmt.b32 d, a, b, c`: byte permute. Each nibble of `c` picks one of
    /// the eight bytes of `{a, b}` for one byte of the result.
    pub fn prmt(&mut self, a: OpId, b: OpId, c: OpId) -> OpId {
        self.push_back(Op::PTX(Box::new(PTXOp::Prmt { a, b, c })))
    }

    /// `dp4a.s32.s32 d, a, b, c`: the four signed bytes of `a` times the four
    /// signed bytes of `b`, summed with `c` in 32 bits.
    pub fn dp4a(&mut self, a: OpId, b: OpId, c: OpId) -> OpId {
        self.push_back(Op::PTX(Box::new(PTXOp::Dp4a { a, b, c })))
    }

    /// Warp-wide xor-butterfly sum reduction over `x` (all 32 lanes of the
    /// warp must participate; every lane ends with the sum): five
    /// `shfl.sync.bfly.b32` exchanges, mask 16 down to 1.
    pub fn warp_reduce(&mut self, mut x: OpId) -> OpId {
        for m in [16u32, 8, 4, 2, 1] {
            let mask = self.const_val(m);
            let sh = self.push_back(Op::PTX(Box::new(PTXOp::ShflXor { value: x, mask })));
            x = self.add(x, sh);
        }
        x
    }

    /// Vectorize ops into a single value.
    pub fn stack(&mut self, ops: &[OpId]) -> OpId {
        self.push_back(Op::Stack { ops: ops.into() })
    }

    /// Extract one element from a vectorized value.
    pub fn index(&mut self, vec: OpId, idx: usize) -> OpId {
        self.push_back(Op::Index { vec, idx })
    }

    /// Extract all elements from a vectorized value.
    pub fn unstack<const N: usize>(&mut self, vec: OpId) -> [OpId; N] {
        core::array::from_fn(|i| self.index(vec, i))
    }

    /// Local thread barrier.
    /// Thread barrier (synchronization point).
    pub fn barrier(&mut self) {
        self.push_back(Op::Barrier);
    }

    /// Conditional block as a closure (`condition` must be boolean).
    /// A conditional is a loop with a boolean length (0-or-1 trip),
    /// closed by `EndLoop` like any other loop.
    pub fn if_over(&mut self, condition: impl IntoOp, f: impl FnOnce(&mut Kernel)) {
        let len = condition.into_op(self);
        self.push_back(Op::Loop { len });
        f(self);
        self.push_back(Op::EndLoop);
    }

    /// Cast to a different dtype.
    pub fn cast(&mut self, x: impl IntoOp, dtype: DType) -> OpId {
        let x = x.into_op(self);
        self.push_back(Op::Cast { x, dtype })
    }

    /// Branchless select: `cond ? if_true : if_false` as a single
    /// [`Op::Select`] node. `cond` must be bool; `if_true` and `if_false`
    /// must share a dtype. Unlike the old arithmetic decomposition
    /// (`a*sel + b*(1-sel)`) this never multiplies by zero, so `±inf` on
    /// the dead side stays dead. Fusion of `Select` into surrounding
    /// kernels is later work (kernelizer `todo!()`).
    pub fn select(&mut self, cond: impl IntoOp, if_true: impl IntoOp, if_false: impl IntoOp) -> OpId {
        let cond = cond.into_op(self);
        let if_true = if_true.into_op(self);
        let if_false = if_false.into_op(self);
        //debug_assert_eq!(self.dtype(cond), DType::Bool, "select: cond must be bool");
        //debug_assert_eq!(self.dtype(if_false), self.dtype(if_true), "select: arms must share a dtype");
        self.push_back(Op::Select { cond, if_true, if_false })
    }

    /// Bitcast to a different dtype: reinterprets the raw bits of `x` without
    /// a value conversion. Requires equal bit widths of `x`'s dtype and
    /// `dtype` (`debug_assert`s it; the user-facing check lives in
    /// `Tensor::bitcast`).
    pub fn bitcast(&mut self, x: impl IntoOp, dtype: DType) -> OpId {
        let x = x.into_op(self);
        debug_assert_eq!(self.dtype(x).bit_size(), dtype.bit_size(), "bitcast requires equal bit widths");
        self.push_back(Op::Bitcast { x, dtype })
    }

    /// `x * y + z`
    pub fn mad(&mut self, x: impl IntoOp, y: impl IntoOp, z: impl IntoOp) -> OpId {
        let x = x.into_op(self);
        let y = y.into_op(self);
        let z = z.into_op(self);
        let x = self.mul(x, y);
        self.add(x, z)
    }
}

impl Kernel {
    /// Returns the DeviceInfo of the device this kernel is bound to.
    pub fn device_info(&self) -> Arc<DeviceInfo> {
        self.dev_info.clone().expect("kernel has no bound device")
    }
}

impl CompiledKernel {
    /// Returns the DeviceInfo for the device this kernel was compiled on.
    ///
    /// # Errors
    ///
    /// If the device is unavailable (backend disabled or init failed).
    pub fn device_info(&self) -> Result<Arc<DeviceInfo>, ZyxError> {
        self.program.dev.info()
    }

    /// Returns the device this kernel was compiled for.
    #[must_use]
    pub fn device(&self) -> Dev {
        self.program.dev
    }

    /// Execute the compiled kernel with new input tensors.
    ///
    /// Routing mirrors every other op: if **any** input is a graph tensor of
    /// the current tape, the kernel is appended to the egraph as a
    /// `Node::Custom` and the outputs are returned lazily (mixed graph/eager
    /// inputs promote the eager ones); with all-eager inputs the kernel
    /// launches directly. The node references the device program, which is
    /// never released (append-only registry) — a dropped `CompiledKernel`
    /// leaves it valid.
    pub fn forward(
        &self,
        inputs: &[&Tensor],
        shapes: Vec<impl IntoIterator<Item = impl Into<Tensor>>>,
    ) -> Result<Vec<Tensor>, ZyxError> {
        debug_assert_eq!(inputs.len(), self.inputs.len());
        debug_assert_eq!(shapes.len(), self.outputs.len());
        let shape_tensors: Vec<Vec<Tensor>> = shapes.into_iter().map(|s| s.into_iter().map(|t| t.into()).collect()).collect();
        // Handles must stay alive until the locked body is done: an inline
        // temporary (e.g. `Tensor::from(1024i64)` as a shape dim) drops at the
        // end of the expression and its slab entry is freed with it.
        let shape_tids: Vec<Vec<TensorId>> = shape_tensors.iter().map(|s| s.iter().map(|t| t.id).collect()).collect();
        let shape_tids: Vec<&[TensorId]> = shape_tids.iter().map(|s| s.as_slice()).collect();
        let ids = crate::RT.lock().forward(
            self.program,
            &inputs.iter().map(|t| t.id).collect::<Vec<_>>(),
            &self.outputs,
            &shape_tids,
            self.perf,
        )?;
        Ok(ids.into_iter().map(Tensor::from_id).collect())
    }

    /// Execute the compiled kernel with new input tensors, taking the
    /// single output. Shorthand for [`CompiledKernel::forward`] for
    /// kernels with exactly one output: the `debug_assert_eq!` inside
    /// `forward` fires in debug builds when the kernel does not have
    /// exactly one output, so misuse panics instead of silently
    /// dropping outputs.
    pub fn forward1(&self, inputs: &[&Tensor], shape: impl IntoIterator<Item = impl Into<Tensor>>) -> Result<Tensor, ZyxError> {
        Ok(self.forward(inputs, vec![shape])?.remove(0))
    }
}

impl Runtime {
    /// Launches a compiled custom kernel: routes by operands (graph path
    /// promotes inputs into the egraph and emits a `Node::Custom`; eager path
    /// materializes inputs, binds launch args, and launches), returning one
    /// tensor per kernel output.
    ///
    /// `inputs[i]` binds to kernel param `i`; `shapes[i]` is output i's
    /// shape expression (dim tensor ids, possibly empty for a scalar output).
    /// `program` is the compiled kernel's program id; `output_dtypes` its
    /// per-output dtypes. `perf` is the compile-time estimate (flops, global
    /// bytes read, global bytes written); `Some` selects timed launch.
    pub(crate) fn forward(
        &mut self,
        program: ProgramId,
        inputs: &[TensorId],
        output_dtypes: &[DType],
        shapes: &[&[TensorId]],
        perf: Option<(u64, u64, u64)>,
    ) -> Result<Vec<TensorId>, ZyxError> {
        // Routing mirrors `Runtime::stack`: the graph path runs iff any
        // operand is a graph tensor of the current tape; otherwise the
        // kernel launches eagerly.
        let any_graph = inputs.iter().any(|&input| self.is_graph(input));
        if any_graph {
            let graph_id = inputs
                .iter()
                .find(|&&input| self.is_graph(input))
                .map(|&input| match self.tensors[input] {
                    TensorData::Graph { graph_id, .. }
                    | TensorData::GraphLeaf { graph_id, .. }
                    | TensorData::Promoted { graph_id, .. } => graph_id,
                    TensorData::Eager { .. }
                    | TensorData::Leaf { .. }
                    | TensorData::PendingLeaf { .. }
                    | TensorData::Symbolic { .. } => {
                        unreachable!("forward: non-graph input {input} passed graph routing: {:?}", self.tensors[input])
                    }
                })
                .unwrap();
            self.assert_graph_alive(graph_id);

            // Materialized eager inputs must live in the program's memory
            // pool (they are read as buffers at launch). Unmaterialized eager
            // kernels have no device yet; cross-device placement for them and
            // for graph inputs is resolved at compile time by
            // `Graph::add_memory_ops`.
            let prog_pool = program.dev.pool();
            for &input in inputs {
                if self.is_graph(input) {
                    continue;
                }
                let Some(buffer) = self.leaf_buffer(input) else { continue };
                let [Shard { pool, .. }] = &buffer.shards[..] else {
                    todo!("multi-shard custom kernel input check")
                };
                if *pool != prog_pool {
                    return Err(ZyxError::BackendError(BackendError {
                        status: crate::error::ErrorStatus::IncorrectKernelArg,
                        context: format!("custom kernel input tensor {input} lives on pool {pool:?}, but the kernel is compiled for device {:?}, whose pool is {prog_pool:?}", program.dev)
                            .into(),
                    }));
                }
            }

            // Promote eager inputs into the graph and resolve every input to
            // a class (mirrors `Runtime::binary` / `stack`'s graph arm).
            let mut input_classes = Vec::with_capacity(inputs.len());
            for &input in inputs {
                let is_pure_const = match self.tensors[input] {
                    TensorData::Symbolic { expr, .. } => matches!(self.exprs[expr], Expr::Constant { .. }),
                    _ => false,
                };
                if !self.is_graph(input) && !is_pure_const {
                    self.promote_to_graph(input, graph_id)?;
                }
                input_classes.push(match self.tensors[input] {
                    TensorData::Graph { class_id, .. }
                    | TensorData::GraphLeaf { class_id, .. }
                    | TensorData::Promoted { class_id, .. } => class_id,
                    TensorData::Symbolic { expr, .. } => match self.exprs[expr].clone() {
                        Expr::Constant { value } => self.push_const(graph_id, value),
                        ref e => todo!("forward: promote symbolic scalar tid {input} ({e:?}) into a graph"),
                    },
                    TensorData::Eager { .. } | TensorData::Leaf { .. } | TensorData::PendingLeaf { .. } => {
                        todo!("forward: promote symbolic scalar tid {input} ({:?}) into a graph", self.tensors[input])
                    }
                });
            }

            // Per output: the shape expression. `Runtime::stack` routes by
            // the dims themselves — all-slab dims (constants, variables, dim
            // arithmetic) build a slab shape expression; graph dims promote
            // and stack in the egraph. The kernel-node shape CLASS comes from
            // the same call: a graph stack tensor already IS classes; a slab
            // expression replays into the graph.
            let mut shape_classes = Vec::with_capacity(shapes.len());
            let mut shape_ids = Vec::with_capacity(shapes.len());
            for shape in shapes.iter() {
                if shape.is_empty() {
                    shape_classes.push(OpId::NULL);
                    shape_ids.push(ExprId::SCALAR);
                    continue;
                }
                let sid = self.stack(shape)?;
                let shape_class = match self.tensors[sid] {
                    TensorData::Graph { class_id, .. } | TensorData::GraphLeaf { class_id, .. } => class_id,
                    TensorData::Symbolic { .. } => self.replay_symbolic_into_graph(graph_id, sid),
                    TensorData::Eager { .. }
                    | TensorData::Leaf { .. }
                    | TensorData::PendingLeaf { .. }
                    | TensorData::Promoted { .. } => {
                        todo!("forward: output shape dim tid {sid} is neither slab nor graph ({:?})", self.tensors[sid])
                    }
                };
                // The slab shape lives in the append-only expr slab: store
                // the ExprId, release the transient stack handle.
                let shape_expr = match self.tensors[sid] {
                    TensorData::Graph { shape_id, .. } | TensorData::GraphLeaf { shape_id, .. } => shape_id,
                    TensorData::Symbolic { expr, .. } => expr,
                    TensorData::Eager { .. }
                    | TensorData::Leaf { .. }
                    | TensorData::PendingLeaf { .. }
                    | TensorData::Promoted { .. } => {
                        todo!("forward: output shape dim tid {sid} is neither slab nor graph ({:?})", self.tensors[sid])
                    }
                };
                if !matches!(self.tensors[sid], TensorData::Graph { .. } | TensorData::GraphLeaf { .. }) {
                    self.release(sid);
                }
                shape_classes.push(shape_class);
                shape_ids.push(shape_expr);
            }

            // One `Custom` node (the kernel) plus one `Node::Index` per
            // output: the kernel node is self-headed, and each output class is
            // headed by its Index accessor (`vec` = the kernel node, `idx` =
            // output position) — the graph mirror of egglog's
            // one-constructor-row + accessor-primitive shape. The outputs
            // descriptor is patched to the Index classes after they exist;
            // hashcons is bypassed for the Custom node because it references
            // classes that only exist once it does.
            let node = Op::Kernel(Box::new(super::ops::CustomKernel {
                inputs: input_classes.into(),
                outputs: Box::new([]),
                program_id: program,
                time: 10,
            }));
            let nid = self.graphs[graph_id].ops.push(OpNode { op: node, class_of: OpId::NULL, next_in_class: OpId::NULL });
            self.graphs[graph_id].ops[nid].class_of = nid;

            let mut out_cids = Vec::with_capacity(shapes.len());
            for (i, _) in shape_classes.iter().enumerate() {
                let idx_node = Op::Index { vec: nid, idx: i };
                let idx_id = self.graphs[graph_id].ops.push(OpNode {
                    op: idx_node.clone(),
                    class_of: OpId::NULL,
                    next_in_class: OpId::NULL,
                });
                self.graphs[graph_id].ops[idx_id].class_of = idx_id;
                self.graphs[graph_id].hashcons.insert(idx_node, idx_id);
                out_cids.push(idx_id);
            }

            // Patch the Custom node's outputs descriptor to the Index classes.
            let outputs: Vec<(OpId, OpId, DType)> = out_cids
                .iter()
                .copied()
                .zip(shape_classes.iter().copied())
                .zip(output_dtypes.iter().copied())
                .map(|((cid, shape), dtype)| (cid, shape, dtype))
                .collect();
            match &mut self.graphs[graph_id].ops[nid].op {
                Op::Kernel(inner) => {
                    inner.outputs = outputs.into();
                }
                n => unreachable!("patching outputs of non-Custom node {n:?}"),
            }

            // Output tensors: lazy graph tensors backed by the output classes.
            let mut tensors = Vec::with_capacity(out_cids.len());
            for ((cid, shape_id), dtype) in out_cids.into_iter().zip(shape_ids).zip(output_dtypes.iter().copied()) {
                self.graphs[graph_id].ref_count += 1;
                let id = self.tensors.push(TensorData::Graph { class_id: cid, graph_id, shape_id, dtype, rc: 1 });
                tensors.push(id);
            }
            return Ok(tensors);
        }

        // Eager launch: materialize inputs, then resolve the shape args.
        // `Runtime::stack` builds each shape expression (routing by the dims
        // themselves) and `resolve_symbolic_dims` evaluates it — variables
        // read their slots, exprs fold; every variable is resolvable.
        // Scalar inputs (Constant/Variable tensors and const expressions)
        // resolve to a `Constant` here and are passed as `LaunchArg::Variable`
        // (mirroring the graph path's `class_vars` binding in plan.rs) — they
        // are kernel params, never buffers.
        // NOTE: all async — allocate is pool bump, launch is stream enqueue, sync is deferred to to_vec/item.
        let device_id = program.dev;
        let pool_id = device_id.pool();
        // One-off launch queue: one slot per kernel param in positional
        // order (inputs, then outputs — the order the old eager `args`
        // vec used). Buffers ride in the boundary map, scalars in `vars`;
        // replay allocates the outputs from their (all-`Const`) specs.
        let mut args: Vec<OpId> = Vec::with_capacity(inputs.len() + output_dtypes.len());
        let mut boundary = Map::default();
        let mut vars = Map::default();
        for (i, &input) in inputs.iter().enumerate() {
            let slot = OpId::from(i);
            if let Some(value) = self.resolve_symbolic(input) {
                vars.insert(slot, value);
            } else {
                if self.leaf_buffer(input).is_none() {
                    self.add_store(input)?;
                }
                let buffer = self.leaf_buffer(input).unwrap();
                let [Shard { pool: found, .. }] = &buffer.shards[..] else {
                    todo!("multi-shard custom kernel input")
                };
                if *found != pool_id {
                    return Err(ZyxError::BackendError(BackendError {
                        status: crate::error::ErrorStatus::IncorrectKernelArg,
                        context: format!("custom kernel input tensor {input} lives on pool {found:?}, but the kernel is compiled for device {device_id:?}, whose pool is {pool_id:?}")
                            .into(),
                    }));
                }
                boundary.insert(slot, Arc::clone(&buffer));
            }
            args.push(slot);
        }
        debug_assert!(inputs.iter().all(|&input| self.leaf_buffer(input).is_some() || self.resolve_symbolic(input).is_some()));

        let mut dims: Vec<Vec<Dim>> = Vec::with_capacity(shapes.len());
        for shape in shapes.iter() {
            if shape.is_empty() {
                dims.push(Vec::new());
                continue;
            }
            let sid = self.stack(shape)?;
            let shape_expr = match self.tensors[sid] {
                TensorData::Symbolic { expr, .. } => expr,
                ref t => panic!("forward: shape tid {sid} is not symbolic: {t:?}"),
            };
            dims.push(self.resolve_symbolic_dims(shape_expr));
            self.release(sid);
        }
        let shapes = dims;

        let mut outputs = Vec::with_capacity(shapes.len());
        for (j, (dtype, shape)) in output_dtypes.iter().zip(shapes.iter()).enumerate() {
            let slot = OpId::from(inputs.len() + j);
            outputs.push((slot, *dtype, shape.iter().map(|&d| PlanDim::Const(d)).collect::<Vec<_>>()));
            args.push(slot);
        }

        let _launch_t = std::time::Instant::now();
        // Perf estimate present (set at compile under the dev debug bit):
        // synchronous timed launch outside the queue, then the perf line.
        // No estimate means the normal queue path below.
        let out = if let Some((flop, read, write)) = perf {
            // Dev-debug path: allocate the outputs here (the queue would
            // do it on the normal path) and launch directly.
            let empty_vars = Map::default();
            for (slot, dtype, dims) in &outputs {
                let bytes = dims.iter().map(|d| d.eval(&empty_vars)).product::<Dim>() * Dim::from(dtype.bit_size() / 8);
                let buf = pool_id.allocate(bytes)?;
                boundary.insert(
                    *slot,
                    Arc::new(Placement { shards: vec![Shard { pool: pool_id, chunk: buf, offset: 0, len: bytes as usize }] }),
                );
            }
            let mut launch_args: Vec<LaunchArg> = Vec::with_capacity(args.len());
            for &slot in &args {
                if let Some(buf) = boundary.get(&slot) {
                    let [shard] = &buf.shards[..] else {
                        todo!("multi-shard slot in custom launch")
                    };
                    launch_args.push(LaunchArg::Buffer { chunk: shard.chunk, offset: shard.offset, len: shard.len });
                } else if let Some(&value) = vars.get(&slot) {
                    launch_args.push(LaunchArg::Variable(value));
                } else {
                    panic!("forward: launch slot {slot:?} is neither placed nor bound");
                }
            }
            let nanos = device_id.launch_timed(program.program_id, &launch_args)?;
            println!("{}", crate::get_perf(flop, read, write, nanos));
            boundary
        } else {
            let mut queue = CmdQueue::new();
            queue.push(Cmd::Launch { program, args, outputs });
            let mut out_set = Set::default();
            for j in 0..shapes.len() {
                out_set.insert(OpId::from(inputs.len() + j));
            }
            let plan = queue.schedule(&out_set);
            #[cfg(feature = "viz")]
            for (program, lane) in plan.lanes() {
                self.viz.record_lane(program, lane);
            }
            plan.replay(boundary, &vars)?
        };
        /*eprintln!(
            "[forward async] launch enqueue {}us total {}us (async, no sync)",
            _launch_t.elapsed().as_micros(),
            _fwd_start.elapsed().as_micros()
        );*/

        // Put to tensors. Each output becomes a **Leaf**: the launched buffer
        // is its backing store (set in buffer_map), no kernel is created.
        // Consumers mint their own load kernels (Runtime::new_kernel_from_leaf), so no
        // NULL op ids ever leak into eager ops built on the result.
        let mut tensors = Vec::new();
        for (j, (dtype, shape)) in output_dtypes.iter().copied().zip(shapes).enumerate() {
            let buffer_id = out[&OpId::from(inputs.len() + j)].clone();
            // Build the slab-side shape expression (constant dims) for the
            // new tensor before pushing it.
            let dim_tids: Vec<TensorId> =
                shape.iter().map(|&d| self.new_constant_tensor(crate::dtype::Constant::idx(d))).collect();
            let shape_id = if dim_tids.is_empty() {
                ExprId::SCALAR
            } else {
                let stacked = self.stack(&dim_tids).expect("custom kernel output: failed to build shape stack");
                let expr = match self.tensors[stacked] {
                    TensorData::Symbolic { expr, .. } => expr,
                    ref t => panic!("custom kernel output: shape tid {stacked} is not symbolic: {t:?}"),
                };
                self.release(stacked);
                expr
            };
            let id = self.tensors.push(TensorData::Leaf { shape_id, dtype, buffer: buffer_id, rc: 1 });
            tensors.push(id);
        }

        Ok(tensors)
    }
}

/// Partition view: a pure view over a global tensor — source, iteration
/// shape and strides (row-major unless given explicitly). A builder-side
/// handle that emits no IR; tile geometry is bound at use sites ([`Kernel::mma`]),
/// never here.
pub struct Partition {
    /// Global tensor (param) the view reads from / writes to.
    src: OpId,
    /// Iteration shape, row-major. Fully symbolic: every dim is an op
    /// (const or `Param { Variable }`), so shapes are runtime values.
    shape: Vec<OpId>,
    /// Per-axis strides in elements. Derived row-major from `shape`
    /// unless given explicitly ([`Kernel::partition_strided`]).
    strides: Vec<OpId>,
    /// Element dtype.
    dtype: DType,
}

/// Accumulator handle: a per-warp register tile born at [`Kernel::acc`]
/// (its creation is a bind site — an accumulator has no source tensor to
/// defer against, so the tile size lives here; it is also what sizes
/// shared-memory tiles once those exist), filled by [`Kernel::mma`] and
/// written out by [`Kernel::store_partition`].
///
/// The tile is LOGICAL: the kernel author states the output tile they want
/// (e.g. `[128, 8]`); [`Kernel::acc`] splits it into as many hardware
/// fragment accumulators as the device's mma shape requires (CUDA SM 7.5:
/// m16n8k8 → one 16x8 fragment per 16 rows). [`Kernel::mma`] and
/// [`Kernel::store_partition`] iterate the fragments internally — the
/// fragment geometry never reaches the call site.
pub struct Acc {
    /// Accumulator dtype.
    dtype: DType,
    /// Fragment grid width (logical cols / fragment cols); fragments are
    /// stored row-major, so the grid height is `frags.len() / frag_cols`.
    frag_cols: usize,
    /// Per-fragment per-lane register storages (each holds
    /// `frag_m * frag_n / warp_size` elements).
    frags: Vec<OpId>,
}

impl Kernel {
    /// View a global tensor in registers: `src` plus a fully symbolic
    /// iteration `shape`. Strides are derived row-major. Emits no IR.
    pub fn partition<const N: usize>(&mut self, src: OpId, shape: [impl IntoOp; N]) -> Partition {
        let mut shape_ops = Vec::with_capacity(N);
        for d in shape {
            shape_ops.push(d.into_op(self));
        }
        let mut strides = Vec::with_capacity(N);
        for axis in 0..N {
            strides.push(self.row_major_stride(&shape_ops, axis));
        }
        Partition { src, shape: shape_ops, strides, dtype: self.dtype(src) }
    }

    /// Partition with explicit strides (e.g. transposed or offset views).
    pub fn partition_strided<const N: usize>(
        &mut self,
        src: OpId,
        shape: [impl IntoOp; N],
        strides: [impl IntoOp; N],
    ) -> Partition {
        let mut shape_ops = Vec::with_capacity(N);
        for d in shape {
            shape_ops.push(d.into_op(self));
        }
        let mut stride_ops = Vec::with_capacity(N);
        for s in strides {
            stride_ops.push(s.into_op(self));
        }
        debug_assert!(shape_ops.iter().all(|&d| !d.is_null()), "partition: shape dims must be bound ops");
        debug_assert!(stride_ops.iter().all(|&s| !s.is_null()), "partition: strides must be bound ops");
        Partition { src, shape: shape_ops, strides: stride_ops, dtype: self.dtype(src) }
    }

    /// Create a logical accumulator: a zero-initialized per-lane register
    /// tile over `tile`, split into device-native mma fragments (see
    /// `Kernel::mma_frag_dims`). The tile must be a whole multiple of the
    /// fragment shape.
    pub fn acc<const N: usize>(&mut self, tile: [impl IntoOp; N], dtype: DType) -> Acc {
        let mut tile_ops = Vec::with_capacity(N);
        for d in tile {
            tile_ops.push(d.into_op(self));
        }
        let dims: Vec<Dim> = tile_ops
            .iter()
            .map(|&d| {
                self.resolve_const(d)
                    .and_then(crate::dtype::Constant::as_dim)
                    .expect("acc: tile dim must resolve to a constant (const or variable op)")
            })
            .collect();
        debug_assert_eq!(dims.len(), 2, "acc: tile must be rank 2 [m, n]");
        debug_assert_eq!(dtype, DType::F32, "acc: f32 accumulator");
        let info = self.device_info();
        let (fm, fn_) = Self::mma_frag_dims(&info, dtype);
        debug_assert!(
            dims[0] > 0 && dims[0] % fm == 0 && dims[1] > 0 && dims[1] % fn_ == 0,
            "acc: logical tile {:?} must be a whole multiple of the fragment shape {:?} (masking is a \
             global-params concern, not an acc one)",
            dims,
            [fm, fn_]
        );
        let frag_rows = (dims[0] / fm) as usize;
        let frag_cols = (dims[1] / fn_) as usize;
        let mut frags = Vec::with_capacity(frag_rows * frag_cols);
        for _ in 0..frag_rows * frag_cols {
            frags.push(self.zeros(dtype, fm * fn_ / 32));
        }
        Acc { dtype, frag_cols, frags }
    }

    /// The device-native mma fragment shape `(m, n)` for an f32 accumulator
    /// with f16 inputs. Fixed per device for now: CUDA SM >= 7.0 uses the
    /// common m16n8k8 shape; everything else is `todo!()` until per-device
    /// branches land (e.g. Tenstorrent's 32x32).
    fn mma_frag_dims(info: &DeviceInfo, _dtype: DType) -> (Dim, Dim) {
        if info.cc[0] >= 7 {
            (16, 8)
        } else {
            todo!("mma: no fragment shape for device cc {:?} (f32 acc, f16 inputs)", info.cc)
        }
    }

    /// Find the innermost open warp lane by walking back from the tail.
    ///
    /// Local axis 0 is the hardware warp; its range is the lane id. The IR is
    /// the state: `k.local_range(0, warp_size)` is emitted once, up front;
    /// every partition method finds it here. No plumbing.
    fn open_warp(&self) -> OpId {
        let mut op_id = self.tail;
        while !op_id.is_null() {
            if let Op::Range { axis, kind: RangeKind::Local(len), .. } = self.ops[op_id].op
                && axis == 0
            {
                let warp_size = u32::from(self.device_info().warp_size);
                assert_eq!(
                    len, warp_size,
                    "partition: local axis 0 is the warp lane and must have length {warp_size}, got {len}"
                );
                return op_id;
            }
            op_id = self.prev_op(op_id);
        }
        panic!("partition: no local axis 0 (the warp lane) behind this point — emit k.local_range(0, warp_size) first");
    }

    /// `idx * stride`, collapsing to `idx` when the stride resolves to 1
    /// (row-major innermost axis), so fragment addressing stays tight even
    /// though the compile pipeline does not run algebraic simplification.
    fn stride_mul(&mut self, idx: OpId, stride: OpId) -> OpId {
        match self.resolve_const(stride).and_then(crate::dtype::Constant::as_dim) {
            Some(1) => idx,
            _ => self.mul(idx, stride),
        }
    }

    /// Find the innermost OPEN loop by walking back from the tail.
    ///
    /// The IR is the state: ops inside a loop body always sit after their
    /// `Op::Loop`, so the nearest `Op::Loop` behind the tail *is* the open
    /// loop's variable — closed loops (their `Op::EndLoop` already emitted)
    /// are skipped via nesting depth. No builder-side mutable state needed.
    fn open_loop_var(&self) -> OpId {
        let mut depth = 0usize;
        let mut op_id = self.tail;
        while !op_id.is_null() {
            match self.ops[op_id].op {
                Op::EndLoop => depth += 1,
                Op::Loop { .. } => {
                    if depth == 0 {
                        return op_id;
                    }
                    depth -= 1;
                }
                _ => {}
            }
            op_id = self.prev_op(op_id);
        }
        panic!("partition auto indexing: no open loop (call inside loop_partition)");
    }

    /// Row-major stride op for `axis` of a tensor with dims `shape`.
    fn row_major_stride(&mut self, shape: &[OpId], axis: usize) -> OpId {
        let mut stride = self.const_idx(1u32);
        for &dim in &shape[axis + 1..] {
            stride = self.mul(stride, dim);
        }
        stride
    }

    /// Warp matrix multiply-accumulate with fully automatic indexing AND
    /// fully automatic fragment scheduling.
    ///
    /// The TILE form: `a` and `b` are exactly the tiles this call consumes
    /// (e.g. shared-memory register views), so all origins are zero and the
    /// K base is 0 — no coords. The A/B views' K extent is processed in
    /// `frag_k` (8)-wide rounds. See [`Kernel::mma_at`] for the general
    /// form and `Kernel::mma_frag_dims` for the fragment shape.
    pub fn mma(&mut self, acc: &Acc, a: &Partition, b: &Partition) {
        let c0 = self.const_idx(0u32);
        let coords = vec![c0; a.shape.len() + b.shape.len() - 1];
        self.mma_coords(acc, a, b, &coords, false);
    }

    /// Warp matrix multiply-accumulate over a chunk of views that are
    /// LARGER than one call's tile (e.g. global-memory views): `coords`
    /// select the chunk, assigned positionally: `rank(a) - 1` coords for
    /// `a`'s non-K axes (in axis order), then `rank(b) - 1` for `b`'s, and
    /// the LAST coord is the K base of both views. Two modes: if the last
    /// coord is the open loop variable, the call derives and patches the
    /// open loop's length (`shape[K] / frag_k`) and emits one fragment per
    /// iteration (K base = `loop_var * frag_k`) — the view's K extent is
    /// then the loop chunk. Otherwise the last coord is a fixed K base op
    /// and the view's whole K extent is processed per call (it must resolve
    /// to a multiple of `frag_k`) — the k-splitting is internal. The coords
    /// live in the A/B views' own coordinate spaces; output coords for
    /// [`Kernel::store_partition`] are passed there independently.
    pub fn mma_at<const N: usize>(&mut self, acc: &Acc, a: &Partition, b: &Partition, coords: [impl IntoOp; N]) {
        let mut coord_ops: Vec<OpId> = Vec::with_capacity(N);
        for c in coords {
            coord_ops.push(c.into_op(self));
        }
        self.mma_coords(acc, a, b, &coord_ops, true);
    }

    /// Shared mma body: `allow_loop_mode` gates the loop-patched K mode
    /// (only meaningful when coords address into a bigger view).
    fn mma_coords(&mut self, acc: &Acc, a: &Partition, b: &Partition, coords: &[OpId], allow_loop_mode: bool) {
        debug_assert_eq!(acc.dtype, DType::F32, "mma: f32 accumulator");
        debug_assert_eq!(a.dtype, b.dtype, "mma: a/b dtype mismatch");
        debug_assert_eq!(a.dtype, DType::F16, "mma: f16 inputs");
        debug_assert_eq!(a.shape.len(), 2, "mma: a must be rank 2");
        debug_assert_eq!(b.shape.len(), 2, "mma: b must be rank 2");
        debug_assert_eq!(
            coords.len(),
            a.shape.len() + b.shape.len() - 1,
            "mma: coords must be [a non-K coords..., b non-K coords..., K base]"
        );

        let frag_k: Dim = 8; // m16n8k8
        let dims = MMADims::m16n8k8;

        // Two modes: loop-patched (last coord is the open loop variable,
        // K base = loop_var * frag_k, one fragment per iteration) or fixed
        // K base (last coord is any op; the view's whole K extent is
        // processed in frag_k-wide rounds).
        let mut lv = OpId::NULL;
        let loop_mode = allow_loop_mode && {
            lv = self.open_loop_var();
            coords[coords.len() - 1] == lv
        };
        let rounds: Dim = if loop_mode {
            // Bind the loop length on first use: K chunk is `frag_k`. The
            // const and the div are inserted BEFORE the loop so the bound is
            // loop-invariant in the linear order.
            if matches!(self.ops[lv].op, Op::Loop { len } if len.is_null()) {
                let frag_k_op = self.insert_before(lv, Op::Const(crate::dtype::Constant::idx(frag_k as u32)));
                let a_k = a.shape[1];
                let len = self.insert_before(lv, Op::Binary { x: a_k, y: frag_k_op, bop: BOp::Div });
                self.ops[lv].op = Op::Loop { len };
            }
            1
        } else {
            let k_extent = self
                .resolve_const(a.shape[1])
                .and_then(crate::dtype::Constant::as_dim)
                .expect("mma: fixed mode requires the view's K extent to resolve (it is the whole per-call chunk)");
            debug_assert!(
                k_extent > 0 && k_extent % frag_k == 0,
                "mma: K extent {k_extent} must be a multiple of frag_k {frag_k}"
            );
            k_extent / frag_k
        };

        let lane = self.open_warp();
        let [c1, c2, c4, c8] = self.const_idxs([1u32, 2, 4, 8]);
        // Fixed m16n8 lane geometry: gid = lane/4, tig = lane%4.
        let gid = self.div(lane, c4);
        let tig = self.mod_(lane, c4);
        let tig2 = self.mul(tig, c2);
        let k_base = if loop_mode {
            self.mul(lv, c8)
        } else {
            coords[coords.len() - 1]
        };

        for fi in 0..acc.frags.len() {
            let frag_row = (fi / acc.frag_cols) as Dim;
            let frag_col = (fi % acc.frag_cols) as Dim;
            // Fragment position within the logical tile.
            let frag_row_op = if frag_row == 0 {
                coords[0]
            } else {
                let off = self.const_idx((frag_row * 16) as u32);
                self.add(coords[0], off)
            };
            let frag_col_op = if frag_col == 0 {
                coords[1]
            } else {
                let off = self.const_idx((frag_col * 8) as u32);
                self.add(coords[1], off)
            };

            // A fragment: rows {r + gid, r + 8 + gid}, k cols {k0 + 2*tig, +1}.
            // Register order: each 2-col pair holds (row, col0), (row, col1),
            // (row_hi, col0), (row_hi, col1).
            let a_row = self.add(frag_row_op, gid);
            let a_row_hi = self.add(a_row, c8);
            let b_row = self.add(frag_col_op, gid);

            for r in 0..rounds {
                let k0 = if r == 0 {
                    k_base
                } else {
                    let off = self.const_idx((8 * r) as u32);
                    self.add(k_base, off)
                };
                let a_col = self.add(k0, tig2);
                let a_col_p1 = self.add(a_col, c1);
                let a_cols = [a_col, a_col_p1];

                let mut a_elems = Vec::new();
                for row in [a_row, a_row_hi] {
                    for col in a_cols {
                        let c = self.stride_mul(col, a.strides[1]);
                        let idx = self.mad(row, a.strides[0], c);
                        a_elems.push(self.load(a.src, idx));
                    }
                }
                let a_frag = self.stack(&a_elems);

                // B fragment: rows {n + gid}, the same shared k cols (consecutive K).
                let mut b_elems = Vec::new();
                for col in a_cols {
                    let bc = self.stride_mul(col, b.strides[1]);
                    let idx = self.mad(b_row, b.strides[0], bc);
                    b_elems.push(self.load(b.src, idx));
                }
                let b_frag = self.stack(&b_elems);

                let idx0 = self.const_idx(0u32);
                let acc_old = self.load_vector(acc.frags[fi], idx0, 4);
                let acc_new = self.wmma(dims, MMALayout::row_col, MMADType::f16_f16_f16_f32, a_frag, b_frag, acc_old);
                self.store_vector(acc.frags[fi], acc_new, idx0, 4);
            }
        }
    }

    /// Store a logical accumulator to a global output view with fully
    /// automatic indexing: the fragments are iterated internally (row-major,
    /// matching [`Kernel::acc`]), each lane scatters its C-fragment values
    /// to their global positions (mma.sync C mapping: rows {r + gid + 8*b},
    /// cols {c + 2*tig, + 1}, one 2-col pair per 8-row block `b`, offset by
    /// the fragment's position in the logical tile). `coords` are the
    /// logical output tile's position in `c`'s own coordinate space (global
    /// for a gmem view) — mma's fragment coords live in the A/B views'
    /// spaces and are independent of these. The lane id is found via
    /// `open_warp`.
    pub fn store_partition<const N: usize>(&mut self, c: &Partition, acc: &Acc, coords: [impl IntoOp; N]) {
        let mut coord_ops: Vec<OpId> = Vec::with_capacity(N);
        for coord in coords {
            coord_ops.push(coord.into_op(self));
        }
        let coords: &[OpId] = &coord_ops;
        debug_assert_eq!(acc.dtype, DType::F32, "store_partition: f32 accumulator");
        debug_assert_eq!(c.shape.len(), 2, "store_partition: output must be rank 2");
        debug_assert_eq!(coords.len(), 2, "store_partition: one coord per output axis");

        let lane = self.open_warp();
        let [c2, c4] = self.const_idxs([2u32, 4]);
        let gid = self.div(lane, c4);
        let tig = self.mod_(lane, c4);

        let row = self.add(coords[0], gid);
        let col = self.mad(tig, c2, coords[1]);
        let idx0 = self.const_idx(0u32);
        let col0 = self.stride_mul(col, c.strides[1]);
        for fi in 0..acc.frags.len() {
            let frag_row = (fi / acc.frag_cols) as Dim;
            let frag_col = (fi % acc.frag_cols) as Dim;
            let acc_final = self.load_vector(acc.frags[fi], idx0, 4);
            let mut elems = Vec::new();
            for i in 0..4usize {
                elems.push(self.index(acc_final, i));
            }
            // Fragment offset within the logical tile.
            let row_f = if frag_row == 0 {
                row
            } else {
                let off = self.const_idx((16 * frag_row) as u32);
                self.add(row, off)
            };
            let col_f0 = if frag_col == 0 {
                col0
            } else {
                let off = self.const_idx((8 * frag_col) as u32);
                let off_strided = self.mul(off, c.strides[1]);
                let col_f = self.add(col, off_strided);
                self.stride_mul(col_f, c.strides[1])
            };
            // Each 16x8 fragment contributes two 8-row blocks of one 2-element
            // pair per lane.
            for b in 0..2 {
                let o = if b == 0 {
                    self.mad(row_f, c.strides[0], col_f0)
                } else {
                    let rb = self.const_idx((8 * b) as u32);
                    let row_b = self.add(row_f, rb);
                    self.mad(row_b, c.strides[0], col_f0)
                };
                let o_p1 = self.add(o, c.strides[1]);
                self.store(c.src, elems[2 * b], o);
                self.store(c.src, elems[2 * b + 1], o_p1);
            }
        }
    }
}

/// Scalar/op argument for builder calls: an already-bound op, or ANY scalar
/// constant written inline (`[128, 16]` vs `[c128, c16]`, `kernel.add(x, 1)`).
/// Constants become `Op::Const` index ops (normalized to `IDX_T`); floats are
/// accepted but every consumer of index math asserts its dims/tiles resolve to
/// integer `IDX_T` constants.
pub trait IntoOp: Copy {
    /// Convert to a bound op (constants become index `Op::Const` ops).
    fn into_op(self, kernel: &mut Kernel) -> OpId;
}

impl IntoOp for OpId {
    fn into_op(self, _kernel: &mut Kernel) -> OpId {
        self
    }
}

/// Integer scalars (Dim = i64).
impl IntoOp for Dim {
    fn into_op(self, kernel: &mut Kernel) -> OpId {
        kernel.const_idx(self)
    }
}

impl IntoOp for bool {
    fn into_op(self, kernel: &mut Kernel) -> OpId {
        kernel.const_idx(self as u32)
    }
}

/// 32-bit integer scalars (normalized to index type, like `Dim`).
impl IntoOp for i32 {
    fn into_op(self, kernel: &mut Kernel) -> OpId {
        kernel.const_idx(self)
    }
}

macro_rules! impl_into_op_float {
    ($($t:ty),*) => {$(
        impl IntoOp for $t {
            fn into_op(self, kernel: &mut Kernel) -> OpId {
                kernel.const_val(self)
            }
        }
    )*}
}
impl_into_op_float!(f16, bf16, f32, f64);

/// Shared-memory tile: a `MemScope::Local` buffer of `depth` generations of
/// `total(tile)` elements, cut from the global view `view_shape`. Created by
/// `view_global_local`; staged by [`Kernel::load_global_local`], one
/// element per call. The tile is viewed in registers via
/// `view_local_register`.
/// `load_global_local` writes generation `k_coord % depth`, so `depth = 1` is
/// classic single buffering and `depth = 2` is double buffering — the
/// surrounding barrier structure (explicit, user-written) is identical.
/// Generic over the view/tile rank `N`.
pub struct LocalPartition<const N: usize> {
    /// Global source the tiles are cut from.
    src: OpId,
    /// Element dtype.
    dtype: DType,
    /// Global view iteration shape — the view of the global tensor the
    /// tiles are cut from; staging strides derive row-major from it.
    view_shape: [OpId; N],
    /// Tile geometry as bound ops (one generation).
    tile: [OpId; N],
    /// Bank-conflict padding: elements added to the LAST axis's smem row
    /// stride (0 = packed).
    pad: Dim,
    /// Elements per generation, padded: `total(tile) + pad * rows(tile)`.
    gen_total: Dim,
    /// `MemScope::Local` storage of `depth * gen_total` elements.
    storage: OpId,
    /// Buffering depth (generations).
    depth: u32,
}

impl Kernel {
    /// View a global tensor as tiles in shared memory: raw global source +
    /// the view shape of the global tensor + the tile geometry + a
    /// bank-conflict padding + buffering depth. `pad` elements are added to
    /// the LAST axis's smem row stride (0 = packed row-major), so rows of a
    /// 16-element f16 tile stagger their bank phase; it must resolve to a
    /// constant (the smem buffer needs a compile-time size). Emits the
    /// `MemScope::Local` storage of `depth * gen_total(tile, pad)` elements;
    /// staging is performed by [`Kernel::load_global_local`], one element
    /// per call. The rank `N` is carried by the returned
    /// [`LocalPartition<N>`].
    pub fn partition_local<const N: usize>(
        &mut self,
        src: OpId,
        view_shape: [impl IntoOp; N],
        tile: [impl IntoOp; N],
        pad: impl IntoOp,
        depth: u32,
    ) -> LocalPartition<N> {
        debug_assert!(N > 0, "view_global_local: rank must be non-zero");
        debug_assert!(depth >= 1, "view_global_local: depth must be >= 1");
        let view_shape: [OpId; N] = view_shape.map(|s| s.into_op(self));
        let tile: [OpId; N] = tile.map(|s| s.into_op(self));
        let pad_op = pad.into_op(self);
        let tile_dims: Vec<Dim> = tile
            .iter()
            .map(|&d| {
                self.resolve_const(d)
                    .and_then(crate::dtype::Constant::as_dim)
                    .expect("view_global_local: tile dim must resolve to a constant (the smem buffer needs a compile-time size)")
            })
            .collect();
        let pad: Dim = self
            .resolve_const(pad_op)
            .and_then(crate::dtype::Constant::as_dim)
            .expect("view_global_local: pad must resolve to a constant (the smem buffer needs a compile-time size)");
        let tile_total: Dim = tile_dims.iter().product();
        debug_assert!(tile_total > 0, "view_global_local: tile must be non-empty");
        // Padded generation size: every row block of `tile[last]` elements
        // grows by `pad`; rank-1 tiles have no row structure to pad.
        let rows: Dim = if N > 1 { tile_dims[..N - 1].iter().product() } else { 0 };
        let gen_total: Dim = tile_total + pad * rows;
        let storage = self.storage(self.dtype(src), MemScope::Local, gen_total * depth as Dim);
        LocalPartition { src, dtype: self.dtype(src), view_shape, tile, pad, gen_total, storage, depth }
    }

    /// Load ONE element global → local of a [`LocalPartition`] tile — the
    /// fully generic primitive. Emits a single gmem load + smem store:
    ///
    /// - gmem address = `Σ origins[a] * (tile[a] * view_stride[a]) + Σ coord[a] * view_stride[a]`
    /// - smem address = `Σ coord[a] * padded_stride[a] + (origins[last] % depth) * gen_total`
    ///
    /// where `coord[a] = (id / tile_stride[a]) % tile[a]` is derived
    /// INTERNALLY from the flat row-major element index `id` — the caller
    /// never writes index arithmetic. `origins` are per-axis tile origins in
    /// TILE units (raw index ops — group ids, loop variables, anything).
    /// Coverage of the tile is user responsibility (thread-cooperative
    /// mappings like `id = la * threads + tid` are exactly how papers write
    /// it). Returns `()` — view the staged tile with
    /// `view_local_register`.
    pub fn load_global_local<const N: usize>(&mut self, shared: &LocalPartition<N>, origins: [impl IntoOp; N], id: impl IntoOp) {
        debug_assert!(N > 0, "load_global_local: rank must be non-zero");
        let origins: [OpId; N] = origins.map(|o| o.into_op(self));
        let id = id.into_op(self);

        // Generation offset: tile lands in buffer `origins[last] % depth`
        // (single buffering: offset 0).
        let smem_base = if shared.depth > 1 {
            let cdepth = self.const_idx(shared.depth);
            let generation = self.mod_(origins[N - 1], cdepth);
            let cgen = self.const_idx(shared.gen_total);
            self.mul(generation, cgen)
        } else {
            self.const_idx(0u32)
        };

        // Decompose the flat element index through the row-major tile
        // strides: coord_a = (id / tile_stride[a]) % tile[a]. Axis 0 needs
        // no modulo (id < tile_total by the coverage contract).
        let mut coords: Vec<OpId> = Vec::with_capacity(N);
        for a in 0..N {
            let t_stride = self.row_major_stride(&shared.tile, a);
            let coord = if a == 0 {
                self.div(id, t_stride)
            } else {
                let q = self.div(id, t_stride);
                self.mod_(q, shared.tile[a])
            };
            coords.push(coord);
        }

        // Per-axis stride arithmetic for gmem, accumulated row-major. The
        // smem side needs no recomposition: the coords are `id`'s row-major
        // decomposition, so the flat `id` IS the smem address within the
        // generation.
        let mut g_idx: Option<OpId> = None;
        for a in 0..N {
            let v_stride = self.row_major_stride(&shared.view_shape, a);
            // gmem: (origins[a] * tile[a] + coord[a]) * view_stride[a]
            let o = self.mul(origins[a], shared.tile[a]);
            let o = self.add(o, coords[a]);
            g_idx = Some(match g_idx {
                Some(g) => self.mad(o, v_stride, g),
                None => self.mul(o, v_stride),
            });
        }
        let v = self.load(shared.src, g_idx.unwrap());
        // smem address: Σ coord[a] * padded_stride[a]. Last axis stride 1,
        // axis N-2 stride = tile[N-1] + pad, outer axes multiply by tile[a+1].
        let mut s_idx = self.add(smem_base, coords[N - 1]);
        if N > 1 {
            let cpad = self.const_idx(shared.pad);
            let mut stride = self.add(shared.tile[N - 1], cpad);
            s_idx = self.mad(coords[N - 2], stride, s_idx);
            for a in (0..N - 2).rev() {
                stride = self.mul(stride, shared.tile[a + 1]);
                s_idx = self.mad(coords[a], stride, s_idx);
            }
        }
        self.store(shared.storage, v, s_idx);
    }

    /// Stage the whole tile of a [`LocalPartition`] cooperatively across all
    /// threads of the block: creates the flat staging loop (`tile_total /
    /// threads` iterations), derives the thread id from the open local
    /// ranges (`tid = Σ lid[a] · stride[a]`, CUDA's own linearization, both
    /// axes participating) and calls [`Kernel::load_global_local`] for each
    /// element. The tile size must be a multiple of the thread count.
    /// Barriers are user-written: stage, then `barrier()`, consume, then
    /// `barrier()` before the next stage may overwrite.
    pub fn stage_global_local<const N: usize>(&mut self, shared: &LocalPartition<N>, origins: [impl IntoOp; N]) {
        debug_assert!(N > 0, "stage_global_local: rank must be non-zero");
        let origins: [OpId; N] = origins.map(|o| o.into_op(self));
        let lids = self.open_local_ids();
        debug_assert!(!lids.is_empty(), "stage_global_local: no open local ranges — call k.local_range(..) before staging");

        // Tile size in elements (packed decomposition; smem padding is
        // handled inside load_global_local).
        let tile_total: Dim = shared
            .tile
            .iter()
            .map(|&d| {
                self.resolve_const(d)
                    .and_then(crate::dtype::Constant::as_dim)
                    .expect("stage_global_local: tile dim must resolve to a constant")
            })
            .product();
        // Threads = product of the open local range lengths (axis 0 fastest).
        let lens: Vec<Dim> = lids
            .iter()
            .map(|&id| match self.ops[id].op {
                Op::Range { kind: RangeKind::Local(len), .. } => len as Dim,
                _ => unreachable!("open_local_ids returned a non-local-range op"),
            })
            .collect();
        let threads: Dim = lens.iter().product();
        debug_assert!(
            tile_total % threads == 0,
            "stage_global_local: tile size {tile_total} must be a multiple of the thread count {threads}"
        );

        // tid = Σ lid[a] * stride[a] — emitted once, before the loop.
        let mut tid = lids[0];
        let mut stride: Dim = lens[0];
        for (a, lid) in lids.iter().enumerate().skip(1) {
            let cstride = self.const_idx(stride as u32);
            tid = self.mad(*lid, cstride, tid);
            stride *= lens[a];
        }

        let cthreads = self.const_idx(threads as u32);
        let trip = tile_total / threads;
        let ctrip = self.const_idx(trip as u32);
        self.loop_over(ctrip, |kernel, la| {
            let id = kernel.mad(la, cthreads, tid);
            kernel.load_global_local(shared, origins, id);
        });
    }

    /// Stage a tile with a fused transformation: load from global, apply `f` to
    /// each element, store to shared memory. Same cooperative staging as
    /// [`Kernel::stage_global_local`] but the transformation runs on the raw
    /// loaded value before storing. Works for any quantization scheme — pass
    /// the appropriate dequant closure.
    ///
    /// `f` receives the raw loaded value and returns the transformed value to
    /// store to smem.
    pub fn stage_global_local_fused<const N: usize, F>(&mut self, shared: &LocalPartition<N>, origins: [impl IntoOp; N], f: F)
    where
        F: Fn(&mut Kernel, OpId) -> OpId,
    {
        debug_assert!(N > 0, "stage_global_local_fused: rank must be non-zero");
        let origins: [OpId; N] = origins.map(|o| o.into_op(self));
        let lids = self.open_local_ids();
        debug_assert!(!lids.is_empty(), "stage_global_local_fused: no open local ranges");

        let tile_total: Dim = shared
            .tile
            .iter()
            .map(|&d| {
                self.resolve_const(d)
                    .and_then(crate::dtype::Constant::as_dim)
                    .expect("stage_global_local_fused: tile dim must resolve to a constant")
            })
            .product();
        let lens: Vec<Dim> = lids
            .iter()
            .map(|&id| match self.ops[id].op {
                Op::Range { kind: RangeKind::Local(len), .. } => len as Dim,
                _ => unreachable!(),
            })
            .collect();
        let threads: Dim = lens.iter().product();
        debug_assert!(tile_total % threads == 0, "tile size must be multiple of thread count");

        let mut tid = lids[0];
        let mut stride: Dim = lens[0];
        for (a, lid) in lids.iter().enumerate().skip(1) {
            let cstride = self.const_idx(stride as u32);
            tid = self.mad(*lid, cstride, tid);
            stride *= lens[a];
        }

        let cthreads = self.const_idx(threads as u32);
        let trip = tile_total / threads;
        let ctrip = self.const_idx(trip as u32);

        self.loop_over(ctrip, |kernel, la| {
            let id = kernel.mad(la, cthreads, tid);

            // Inlined load_global_local with transformation fused in
            let mut coords: Vec<OpId> = Vec::with_capacity(N);
            for a in 0..N {
                let t_stride = kernel.row_major_stride(&shared.tile, a);
                let coord = if a == 0 {
                    kernel.div(id, t_stride)
                } else {
                    let q = kernel.div(id, t_stride);
                    kernel.mod_(q, shared.tile[a])
                };
                coords.push(coord);
            }

            let mut g_idx: Option<OpId> = None;
            for a in 0..N {
                let v_stride = kernel.row_major_stride(&shared.view_shape, a);
                let o = kernel.mul(origins[a], shared.tile[a]);
                let o = kernel.add(o, coords[a]);
                g_idx = Some(match g_idx {
                    Some(g) => kernel.mad(o, v_stride, g),
                    None => kernel.mul(o, v_stride),
                });
            }
            let v = kernel.load(shared.src, g_idx.unwrap());

            // Apply transformation
            let v_transformed = f(kernel, v);

            // Compute smem address and store
            let smem_base = if shared.depth > 1 {
                let cdepth = kernel.const_idx(shared.depth);
                let generation = kernel.mod_(origins[N - 1], cdepth);
                let cgen = kernel.const_idx(shared.gen_total);
                kernel.mul(generation, cgen)
            } else {
                kernel.const_idx(0u32)
            };

            let mut s_idx = kernel.add(smem_base, coords[N - 1]);
            if N > 1 {
                let cpad = kernel.const_idx(shared.pad);
                let mut stride = kernel.add(shared.tile[N - 1], cpad);
                s_idx = kernel.mad(coords[N - 2], stride, s_idx);
                for a in (0..N - 2).rev() {
                    stride = kernel.mul(stride, shared.tile[a + 1]);
                    s_idx = kernel.mad(coords[a], stride, s_idx);
                }
            }
            let shape = kernel.shape(v_transformed);
            match shape.as_slice() {
                [n] => {
                    kernel.store_op(shared.storage, v_transformed, s_idx, &[*n]);
                }
                [] => {
                    kernel.store(shared.storage, v_transformed, s_idx);
                }
                [_, _] => {
                    kernel.store(shared.storage, v_transformed, s_idx);
                }
                _ => todo!("custom store: rank {} values unsupported", shape.len()),
            }
        });
    }

    /// The open local ranges (thread axes), axis 0 first, walking back from
    /// the tail. Closed loops are skipped via nesting depth, like
    /// `open_loop_var`; a local range declared inside a closed loop is
    /// ignored.
    fn open_local_ids(&self) -> Vec<OpId> {
        let mut depth = 0usize;
        let mut lids = Vec::new();
        let mut op_id = self.tail;
        while !op_id.is_null() {
            match self.ops[op_id].op {
                Op::EndLoop => depth += 1,
                Op::Loop { .. } => {
                    depth = depth.saturating_sub(1);
                }
                Op::Range { kind: RangeKind::Local(_), .. } if depth == 0 => lids.push(op_id),
                _ => {}
            }
            op_id = self.prev_op(op_id);
        }
        lids.reverse();
        lids
    }

    /// View the smem tile of a [`LocalPartition`] in registers: row-major
    /// strides over the tile (with the `pad`-padded last-axis row stride),
    /// src = the smem storage. Emits no IR beyond the stride ops. Call it
    /// AFTER the staging loop + barrier, so the stride ops live in the same
    /// scope as their consumers (e.g. `mma`).
    pub fn partition_register<const N: usize>(&mut self, shared: &LocalPartition<N>) -> Partition {
        debug_assert!(N > 0, "view_local_register: rank must be non-zero");
        let mut strides = vec![self.const_idx(1u32); N];
        if N > 1 {
            let cpad = self.const_idx(shared.pad);
            strides[N - 2] = self.add(shared.tile[N - 1], cpad);
            for a in (0..N - 2).rev() {
                strides[a] = self.mul(strides[a + 1], shared.tile[a + 1]);
            }
        }
        Partition { src: shared.storage, shape: shared.tile.to_vec(), strides, dtype: shared.dtype }
    }

    /// RoPE rotate on 32×32 tiles: `y = x*cos + (x @ trans)*sin`.
    ///
    /// `x`, `cos`, `sin`, `trans` are 2-D `Partition`s (row-major). `x`
    /// is `[M,D]`, `cos`/`sin` `[S,rot_dim]` with `H` broadcast `row%S`,
    /// `trans` `[D,D]` (when `rot_dim==D`) else `[rot_dim,rot_dim]` unused in
    /// partial case. `rot_dim` dims rotate (`half=rot_dim/2`), rest pass through.
    pub fn rope_rotate_tile(
        &mut self,
        x: &Partition,
        cos: &Partition,
        sin: &Partition,
        trans: &Partition,
        out: &Partition,
        rot_dim: i64,
    ) {
        debug_assert_eq!(x.shape.len(), 2, "rope_rotate_tile: x must be rank 2");
        debug_assert_eq!(cos.shape.len(), 2, "rope_rotate_tile: cos must be rank 2");
        debug_assert_eq!(sin.shape.len(), 2, "rope_rotate_tile: sin must be rank 2");
        debug_assert_eq!(trans.shape.len(), 2, "rope_rotate_tile: trans must be rank 2");
        debug_assert_eq!(out.shape.len(), 2, "rope_rotate_tile: out must be rank 2");
        debug_assert!(rot_dim > 0 && rot_dim % 2 == 0, "rope_rotate_tile: rot_dim must be positive even");
        let tile_m: i64 = self
            .resolve_const(x.shape[0])
            .and_then(crate::dtype::Constant::as_dim)
            .expect("rope_rotate_tile: tile dim must resolve");
        let tile_n: i64 = self
            .resolve_const(x.shape[1])
            .and_then(crate::dtype::Constant::as_dim)
            .expect("rope_rotate_tile: tile dim must resolve");
        debug_assert!(rot_dim <= tile_n, "rope_rotate_tile: rot_dim must be <= D");
        let info = self.device_info();
        // Reusable: tile -> wmma -> vector -> scalar, based on dims and device caps.
        // Tile/wmma only handle full D rotation (rot_dim==D) with 32×32 / 16×8 and f16 inputs (mma).
        let tile_ok = rot_dim == tile_n
            && !info.tile_sizes.is_empty()
            && tile_m % 32 == 0
            && tile_n % 32 == 0
            && info.tile_sizes.iter().any(|[tx, ty]| *tx == 32 && *ty == 32);
        let wmma_ok =
            rot_dim == tile_n && x.dtype == DType::F16 && !info.mma_variants.is_empty() && tile_m % 16 == 0 && tile_n % 8 == 0;
        let vec_ok = !info.supported_vec_lens.is_empty();
        if tile_ok {
            // Tile path (TT 32×32): one CB tile, matmul_tile for rotate_half
            let idx0 = self.const_idx(0);
            let x_tile = self.load_tile(x.src, idx0, 32, 32);
            let cos_tile = self.load_tile(cos.src, idx0, 32, 32);
            let sin_tile = self.load_tile(sin.src, idx0, 32, 32);
            let trans_tile = self.load_tile(trans.src, idx0, 32, 32);
            // Pure (non-accumulating) matmul: seed the explicit acc with zeros.
            let rot = self.matmul_tile(x_tile, trans_tile);
            let y1 = self.mul(x_tile, cos_tile);
            let y2 = self.mul(rot, sin_tile);
            let y = self.add(y1, y2);
            self.store_tile(out.src, y, idx0, 32, 32);
        } else if wmma_ok {
            // Tensor-core path (CUDA 16×8 fragments): e.g. 32×32 -> 2×4, 16×16 -> 1×2, etc.
            let acc_rot = self.acc([tile_m, tile_n], x.dtype);
            self.mma(&acc_rot, x, trans);
            let tmp = self.storage(x.dtype, MemScope::Register, tile_m * tile_n);
            let tmp_part = Partition {
                src: tmp,
                shape: vec![self.const_idx(tile_m), self.const_idx(tile_n)],
                strides: vec![self.const_idx(tile_n), self.const_idx(1)],
                dtype: x.dtype,
            };
            let zero = self.const_idx(0);
            self.store_partition(&tmp_part, &acc_rot, [zero, zero]);
            let cos_m: i64 = self.resolve_const(cos.shape[0]).and_then(crate::dtype::Constant::as_dim).expect("rope cos dim");
            let c_m = self.const_idx(tile_m);
            let c_n = self.const_idx(tile_n);
            let c_rot = self.const_idx(rot_dim);
            let c_s = self.const_idx(cos_m);
            let c_zero = self.const_idx(0);
            let lane = self.open_warp();
            self.loop_over(c_m, |kernel, row| {
                let col = lane;
                let valid = kernel.cmplt(col, c_n);
                let is_rot = kernel.cmplt(col, c_rot);
                let idx = kernel.mad(row, c_n, col);
                let x_val = kernel.load(x.src, idx);
                let s = kernel.mod_(row, c_s);
                let safe_col = kernel.select(is_rot, col, c_zero);
                let cos_idx = kernel.mad(s, c_rot, safe_col);
                let cos_val = kernel.load(cos.src, cos_idx);
                let sin_val = kernel.load(sin.src, cos_idx);
                let rot_val = kernel.load(tmp, idx);
                let y1 = kernel.mul(x_val, cos_val);
                let y2 = kernel.mul(rot_val, sin_val);
                let rot_y = kernel.add(y1, y2);
                let y = kernel.select(is_rot, rot_y, x_val);
                let zero = kernel.push_back(crate::kernel::Op::Const(x.dtype.zero_constant()));
                let y = kernel.select(valid, y, zero);
                kernel.store(out.src, y, idx);
            });
        } else if vec_ok {
            // Vector path: use supported_vec_lens[0] as width, any M×D, first rot_dim rotate.
            let vec_len = info.supported_vec_lens[0] as i64;
            let cos_m: i64 = self.resolve_const(cos.shape[0]).and_then(crate::dtype::Constant::as_dim).expect("rope cos dim");
            let c_m = self.const_idx(tile_m);
            let c_n = self.const_idx(tile_n);
            let c_rot = self.const_idx(rot_dim);
            let c_half = self.const_idx(rot_dim / 2);
            let c_s = self.const_idx(cos_m);
            let c_zero = self.const_idx(0);
            let lane = self.open_warp();
            self.loop_over(c_m, |kernel, row| {
                let col = lane;
                let valid = kernel.cmplt(col, c_n);
                let is_rot = kernel.cmplt(col, c_rot);
                let idx = kernel.mad(row, c_n, col);
                let x_val = kernel.load(x.src, idx);
                let s = kernel.mod_(row, c_s);
                let safe_col = kernel.select(is_rot, col, c_zero);
                let cos_idx = kernel.mad(s, c_rot, safe_col);
                let cos_val = kernel.load(cos.src, cos_idx);
                let sin_val = kernel.load(sin.src, cos_idx);
                let is_first = kernel.cmplt(col, c_half);
                let col_plus = kernel.add(col, c_half);
                let col_minus = kernel.sub(col, c_half);
                let rot_col = kernel.select(is_first, col_plus, col_minus);
                let safe_rot = kernel.select(is_rot, rot_col, c_zero);
                let rot_idx = kernel.mad(row, c_n, safe_rot);
                let x_rot_raw = kernel.load(x.src, rot_idx);
                let neg = kernel.neg(x_rot_raw);
                let x_rot = kernel.select(is_first, neg, x_rot_raw);
                let y1 = kernel.mul(x_val, cos_val);
                let y2 = kernel.mul(x_rot, sin_val);
                let rot_y = kernel.add(y1, y2);
                let y = kernel.select(is_rot, rot_y, x_val);
                let zero = kernel.push_back(crate::kernel::Op::Const(x.dtype.zero_constant()));
                let y = kernel.select(valid, y, zero);
                let _ = vec_len;
                kernel.store(out.src, y, idx);
            });
        } else {
            // Scalar fallback: any M×D with H broadcast, first rot_dim rotate.
            let cos_m: i64 = self.resolve_const(cos.shape[0]).and_then(crate::dtype::Constant::as_dim).expect("rope cos dim");
            let c_m = self.const_idx(tile_m);
            let c_n = self.const_idx(tile_n);
            let c_rot = self.const_idx(rot_dim);
            let c_half = self.const_idx(rot_dim / 2);
            let c_s = self.const_idx(cos_m);
            let c_zero = self.const_idx(0);
            let lane = self.open_warp();
            self.loop_over(c_m, |kernel, row| {
                let col = lane;
                let valid = kernel.cmplt(col, c_n);
                let is_rot = kernel.cmplt(col, c_rot);
                let idx = kernel.mad(row, c_n, col);
                let x_val = kernel.load(x.src, idx);
                let s = kernel.mod_(row, c_s);
                let safe_col = kernel.select(is_rot, col, c_zero);
                let cos_idx = kernel.mad(s, c_rot, safe_col);
                let cos_val = kernel.load(cos.src, cos_idx);
                let sin_val = kernel.load(sin.src, cos_idx);
                let is_first = kernel.cmplt(col, c_half);
                let col_plus = kernel.add(col, c_half);
                let col_minus = kernel.sub(col, c_half);
                let rot_col = kernel.select(is_first, col_plus, col_minus);
                let safe_rot = kernel.select(is_rot, rot_col, c_zero);
                let rot_idx = kernel.mad(row, c_n, safe_rot);
                let x_rot_raw = kernel.load(x.src, rot_idx);
                let neg = kernel.neg(x_rot_raw);
                let x_rot = kernel.select(is_first, neg, x_rot_raw);
                let y1 = kernel.mul(x_val, cos_val);
                let y2 = kernel.mul(x_rot, sin_val);
                let rot_y = kernel.add(y1, y2);
                let y = kernel.select(is_rot, rot_y, x_val);
                let zero = kernel.push_back(crate::kernel::Op::Const(x.dtype.zero_constant()));
                let y = kernel.select(valid, y, zero);
                kernel.store(out.src, y, idx);
            });
        }
    }
}

/// View over a tensor: source, iteration shape, strides, offset, and an
/// optional validity mask.
///
/// The mask holds one `[lo, hi)` valid interval per axis in view coordinates;
/// `None` means fully valid. Only [`Kernel::pad_view`] introduces invalid
/// coords (padded regions); the other view ops preserve or transform the
/// intervals. Intervals are authoritative only for coords within `[0, dim)` —
/// consumers iterate within the shape. [`Kernel::load_view`] and
/// [`Kernel::store_view`] build their predicates from these intervals; plain
/// [`Kernel::index`] ignores them.
pub struct View {
    x: OpId,
    shape: Vec<OpId>,
    strides: Vec<OpId>,
    offset: OpId,
    mask: Option<Vec<(OpId, OpId)>>,
}

impl Kernel {
    /// View `x` with the given iteration `shape`.
    ///
    /// Strides derive row-major from `shape`, offset is const 0. Emits the
    /// stride/index const ops only; the view itself is a builder-side handle.
    pub fn view(&mut self, x: OpId, shape: &[impl IntoOp]) -> View {
        let shape_ops: Vec<OpId> = shape.iter().copied().map(|d| d.into_op(self)).collect();
        debug_assert!(shape_ops.iter().all(|&d| !d.is_null()), "view: shape dims must be bound ops");
        let mut strides = Vec::with_capacity(shape_ops.len());
        for axis in 0..shape_ops.len() {
            strides.push(self.row_major_stride(&shape_ops, axis));
        }
        let offset = self.const_idx(0u32);
        View { x, shape: shape_ops, strides, offset, mask: None }
    }

    /// Add offset
    pub fn offset_view(&mut self, view: &View, offset: impl IntoOp) -> View {
        let offset = offset.into_op(self);
        let offset = self.add(view.offset, offset);
        View { x: view.x, shape: view.shape.clone(), strides: view.strides.clone(), offset, mask: view.mask.clone() }
    }

    /// Reshape a view: new row-major strides over `shape`, offset unchanged.
    ///
    /// The input must be contiguous with the same element count. Both are
    /// enforced when they resolve to constants (fully concrete shapes); with
    /// symbolic dims the caller guarantees them.
    pub fn reshape_view(&mut self, view: &View, shape: &[impl IntoOp]) -> View {
        assert!(view.mask.is_none(), "reshape_view: cannot reshape a masked (padded) view");
        let new_shape: Vec<OpId> = shape.iter().copied().map(|d| d.into_op(self)).collect();
        debug_assert!(new_shape.iter().all(|&d| !d.is_null()), "reshape_view: shape dims must be bound ops");
        let old_dims: Option<Vec<Dim>> = view.shape.iter().map(|&d| self.resolve_const(d).and_then(Constant::as_dim)).collect();
        let new_dims: Option<Vec<Dim>> = new_shape.iter().map(|&d| self.resolve_const(d).and_then(Constant::as_dim)).collect();
        if let (Some(old), Some(new)) = (old_dims, new_dims) {
            let old_total: Dim = old.iter().product();
            let new_total: Dim = new.iter().product();
            assert!(old_total == new_total, "reshape_view: element count mismatch {old_total} != {new_total}");
            let strides: Option<Vec<Dim>> =
                view.strides.iter().map(|&s| self.resolve_const(s).and_then(Constant::as_dim)).collect();
            if let Some(strides) = strides {
                for axis in 0..old.len() {
                    let expected: Dim = old[axis + 1..].iter().product();
                    assert!(
                        strides[axis] == expected,
                        "reshape_view: input is not contiguous (axis {axis} stride {} != row-major {expected})",
                        strides[axis]
                    );
                }
            }
        }
        let mut strides = Vec::with_capacity(new_shape.len());
        for axis in 0..new_shape.len() {
            strides.push(self.row_major_stride(&new_shape, axis));
        }
        View { x: view.x, shape: new_shape, strides, offset: view.offset, mask: view.mask.clone() }
    }

    /// Expand a view (broadcast): same rank; each axis either keeps its dim
    /// (the same op, or a provably equal value) or grows a dim resolving to 1.
    /// Grown axes get stride 0. Offset unchanged.
    pub fn expand_view(&mut self, view: &View, shape: &[impl IntoOp]) -> View {
        let new_shape: Vec<OpId> = shape.iter().copied().map(|d| d.into_op(self)).collect();
        assert!(new_shape.len() == view.shape.len(), "expand_view: rank mismatch {} != {}", new_shape.len(), view.shape.len());
        debug_assert!(new_shape.iter().all(|&d| !d.is_null()), "expand_view: shape dims must be bound ops");
        let zero = self.const_idx(0u32);
        let mut new_strides = Vec::with_capacity(new_shape.len());
        let mut new_mask: Option<Vec<(OpId, OpId)>> = view.mask.clone();
        for (axis, ((&old_d, &old_s), &new_d)) in view.shape.iter().zip(view.strides.iter()).zip(new_shape.iter()).enumerate() {
            if new_d == old_d {
                new_strides.push(old_s);
                continue;
            }
            let old_dim = self.resolve_const(old_d).and_then(Constant::as_dim);
            let new_dim = self.resolve_const(new_d).and_then(Constant::as_dim);
            match (old_dim, new_dim) {
                (Some(o), Some(n)) if o == n => new_strides.push(old_s),
                (Some(1), _) => {
                    new_strides.push(zero);
                    // Every new coord reads the single base element (stride
                    // 0), so the grown axis is fully valid iff coord 0 is.
                    if let Some(mask) = new_mask.as_mut() {
                        let (lo, hi) = mask[axis];
                        let lo_ok = self.resolve_const(lo).and_then(Constant::as_dim).is_some_and(|l| l <= 0);
                        let hi_ok = self.resolve_const(hi).and_then(Constant::as_dim).is_some_and(|h| h >= 1);
                        assert!(
                            lo_ok && hi_ok,
                            "expand_view: cannot broadcast a masked axis whose base element is not provably valid"
                        );
                        mask[axis] = (zero, new_d);
                    }
                }
                (Some(o), _) => panic!("expand_view: axis dim {o} is neither kept nor 1 (cannot broadcast)"),
                (None, _) => panic!("expand_view: grown axis dim is symbolic and differs from the source op"),
            }
        }
        View { x: view.x, shape: new_shape, strides: new_strides, offset: view.offset, mask: new_mask }
    }

    /// Permute view axes: reorders shape/strides by `axes`, offset unchanged.
    pub fn permute_view(&mut self, view: &View, axes: &[UAxis]) -> View {
        let rank = view.shape.len();
        assert!(axes.len() == rank, "permute_view: axes len {} != rank {rank}", axes.len());
        let mut seen = vec![false; rank];
        for &a in axes {
            assert!(a < rank as u32, "permute_view: axis {a} out of range for rank {rank}");
            assert!(!seen[a as usize], "permute_view: duplicate axis {a}");
            seen[a as usize] = true;
        }
        let shape = axes.iter().map(|&a| view.shape[a as usize]).collect();
        let strides = axes.iter().map(|&a| view.strides[a as usize]).collect();
        let mask = view.mask.as_ref().map(|m| axes.iter().map(|&a| m[a as usize]).collect());
        View { x: view.x, shape, strides, offset: view.offset, mask }
    }

    /// Pad a view (torch `functional.pad` convention): `padding` holds
    /// `(left, right)` pairs starting from the LAST axis backwards —
    /// `[left_last, right_last, left_next, right_next, ...]`. Length must be
    /// even with at most one pair per axis; leading axes without a pair stay
    /// unchanged. Padded axes grow (`dim + left + right`, strides unchanged)
    /// and the offset shifts back by `left * stride` per padded axis. Padded
    /// regions lie outside the source; consumers mask them.
    pub fn pad_view(&mut self, view: &View, padding: &[impl IntoOp]) -> View {
        let rank = view.shape.len();
        assert!(padding.len().is_multiple_of(2), "pad_view: padding len {} must be even (left/right pairs)", padding.len());
        let pairs = padding.len() / 2;
        assert!(pairs <= rank, "pad_view: {} pairs for rank {rank}", pairs);
        let pads: Vec<OpId> = padding.iter().copied().map(|p| p.into_op(self)).collect();
        let mut new_shape = view.shape.clone();
        let mut offset = view.offset;
        let mut mask = view.mask.clone();
        for k in 0..pairs {
            let axis = rank - 1 - k;
            let left = pads[2 * k];
            let right = pads[2 * k + 1];
            let l = self.resolve_const(left).and_then(Constant::as_dim);
            let r = self.resolve_const(right).and_then(Constant::as_dim);
            if let (Some(l), Some(r)) = (l, r) {
                assert!(l >= 0 && r >= 0, "pad_view: negative pad ({l}, {r}) on axis {axis}");
            }
            // All-zero pads change nothing: shape, offset, and mask stay as-is.
            if l == Some(0) && r == Some(0) {
                continue;
            }
            let grown = self.add(new_shape[axis], left);
            new_shape[axis] = self.add(grown, right);
            // Zero left pads leave the offset alone, keeping the IR tight.
            if l != Some(0) {
                let shift = self.mul(left, view.strides[axis]);
                offset = self.sub(offset, shift);
            }
            // The padded axis is valid over the old data window shifted into
            // the new coordinates; untouched axes keep full `[0, dim)` windows.
            let m = mask.get_or_insert_with(|| {
                let c0 = self.const_idx(0u32);
                view.shape.iter().map(|&d| (c0, d)).collect()
            });
            if l != Some(0) {
                let (lo, hi) = m[axis];
                m[axis] = (self.add(lo, left), self.add(hi, left));
            }
        }
        View { x: view.x, shape: new_shape, strides: view.strides.clone(), offset, mask }
    }

    /// Flat index into a view: `offset + Σ coord[i] * stride[i]`.
    /// `coords` covers every axis exactly once, in axis order.
    /// Private addressing primitive behind [`Kernel::load_view`] and
    /// [`Kernel::store_view`]; ignores the view's mask.
    fn flat_index<const N: usize>(&mut self, view: &View, coords: [impl IntoOp; N]) -> OpId {
        assert!(N == view.shape.len(), "flat_index: {} coords for rank {}", N, view.shape.len());
        let coords: [OpId; N] = coords.map(|c| c.into_op(self));
        let mut idx = view.offset;
        for (c, &s) in coords.into_iter().zip(view.strides.iter()) {
            // Zero coords contribute nothing; skipping keeps the IR tight.
            if self.resolve_const(c).and_then(Constant::as_dim) == Some(0) {
                continue;
            }
            idx = self.mad(c, s, idx);
        }
        idx
    }

    /// Load one element through a view: clamp coords into their valid
    /// windows, `index`, load, then predicate with the mask — masked-off
    /// coords read the source dtype's zero. The clamp keeps the issued load
    /// in-bounds (a `select` alone would not: the OOB load would
    /// still execute). Unmasked views emit a plain load.
    pub fn load_view<const N: usize>(&mut self, view: &View, coords: [impl IntoOp; N]) -> OpId {
        let coords: [OpId; N] = coords.map(|c| c.into_op(self));
        let Some(mask) = &view.mask else {
            let idx = self.flat_index(view, coords);
            return self.load(view.x, idx);
        };
        // Clamp into `[lo, hi - 1]` per axis (`min` via negated `max`);
        // the predicate below runs on the ORIGINAL coords.
        let one = self.const_idx(1u32);
        let mut clamped = coords;
        for (cc, (lo, hi)) in clamped.iter_mut().zip(mask.iter().copied()) {
            let a = self.max(*cc, lo);
            let hi_m1 = self.sub(hi, one);
            let na = self.neg(a);
            let nhi = self.neg(hi_m1);
            let m = self.max(na, nhi);
            *cc = self.neg(m);
        }
        let idx = self.flat_index(view, clamped);
        let v = self.load(view.x, idx);
        let mut pred: Option<OpId> = None;
        for (c, (lo, hi)) in coords.into_iter().zip(mask.iter().copied()) {
            let lo_t = self.cmpge(c, lo);
            let hi_t = self.cmplt(c, hi);
            let term = self.and(lo_t, hi_t);
            pred = Some(match pred {
                Some(p) => self.and(p, term),
                None => term,
            });
        }
        let pred = pred.expect("load_view: masked view with no axes");
        let dtype = self.dtype(view.x);
        let zero = self.push_back(Op::Const(dtype.zero_constant()));
        self.select(pred, v, zero)
    }

    /// Store one element through a view: `index` the coords, then guard with
    /// the mask — masked-off coords skip the store. Unmasked views emit a
    /// plain store.
    pub fn store_view<const N: usize>(&mut self, view: &View, x: impl IntoOp, coords: [impl IntoOp; N]) {
        let x = x.into_op(self);
        let coords: [OpId; N] = coords.map(|c| c.into_op(self));
        let idx = self.flat_index(view, coords);
        let Some(mask) = &view.mask else {
            self.store(view.x, x, idx);
            return;
        };
        let mut pred: Option<OpId> = None;
        for (c, (lo, hi)) in coords.into_iter().zip(mask.iter().copied()) {
            let lo_t = self.cmpge(c, lo);
            let hi_t = self.cmplt(c, hi);
            let term = self.and(lo_t, hi_t);
            pred = Some(match pred {
                Some(p) => self.and(p, term),
                None => term,
            });
        }
        let pred = pred.expect("store_view: masked view with no axes");
        self.if_over(pred, |kernel| {
            kernel.store(view.x, x, idx);
        });
    }

    /// Slice a view with index specs (`..`, `a..b`, `a..`, `..b`, `a..=b`,
    /// `..=b` per axis): a single spec covers axis 0, a tuple covers the
    /// leading axes (up to 4), the rest stay untouched. Each covered axis
    /// becomes `len = end - start` with `offset += start * stride`, strides
    /// unchanged. Bounds are checked when they resolve to constants (empty
    /// slices rejected); symbolic bounds skip the checks.
    pub fn slice_view(&mut self, view: &View, indices: impl IntoIndex) -> View {
        let rank = view.shape.len();
        let axes = indices.into_index(self, &view.shape);
        assert!(!axes.is_empty(), "slice_view: no indices given");
        assert!(axes.len() <= rank, "slice_view: {} indices for rank {rank}", axes.len());
        let mut new_shape = view.shape.clone();
        let mut offset = view.offset;
        let mut mask = view.mask.clone();
        for (axis, (start, end)) in axes.into_iter().enumerate() {
            let s = self.resolve_const(start).and_then(Constant::as_dim);
            let e = self.resolve_const(end).and_then(Constant::as_dim);
            let d = self.resolve_const(view.shape[axis]).and_then(Constant::as_dim);
            if let Some(s) = s {
                assert!(s >= 0, "slice_view: negative start {s} on axis {axis}");
            }
            if let (Some(s), Some(e)) = (s, e) {
                assert!(e > s, "slice_view: empty slice [{s}, {e}) on axis {axis}");
            }
            if let (Some(e), Some(d)) = (e, d) {
                assert!(e <= d, "slice_view: end {e} past dim {d} on axis {axis}");
            }
            new_shape[axis] = self.sub(end, start);
            // Zero starts leave offset and mask alone, keeping the IR tight.
            if s != Some(0) {
                let shift = self.mul(start, view.strides[axis]);
                offset = self.add(offset, shift);
                if let Some(m) = mask.as_mut() {
                    let (lo, hi) = m[axis];
                    m[axis] = (self.sub(lo, start), self.sub(hi, start));
                }
            }
        }
        View { x: view.x, shape: new_shape, strides: view.strides.clone(), offset, mask }
    }
}

/// Per-axis slice spec for [`Kernel::slice_view`]: `..`, `a..b`, `a..`,
/// `..b`, `a..=b`, `..=b`. Bounds accept anything [`IntoOp`] (bound ops,
/// `i64`/`i32` consts); negative const bounds count from the end of the axis.
pub trait IntoSliceAxis {
    /// Bind to `(start, end-exclusive)` ops normalized against `dim`.
    fn into_axis(self, kernel: &mut Kernel, dim: OpId) -> (OpId, OpId);

    /// Normalize one bound: `None` is the axis edge (0 for start, `dim` for
    /// end, plus 1 for inclusive ends); negative const bounds fold against
    /// `dim`; everything else passes through untouched.
    fn norm_bound(kernel: &mut Kernel, dim: OpId, bound: Option<OpId>, is_start: bool, inclusive: bool) -> OpId {
        let Some(b) = bound else {
            if is_start {
                return kernel.const_idx(0u32);
            }
            if inclusive {
                let one = kernel.const_idx(1u32);
                return kernel.add(dim, one);
            }
            return dim;
        };
        let b = match kernel.resolve_const(b).and_then(Constant::as_dim) {
            Some(v) if v < 0 => kernel.add(dim, b),
            _ => b,
        };
        if !is_start && inclusive {
            let one = kernel.const_idx(1u32);
            kernel.add(b, one)
        } else {
            b
        }
    }
}

impl IntoSliceAxis for RangeFull {
    fn into_axis(self, kernel: &mut Kernel, dim: OpId) -> (OpId, OpId) {
        (Self::norm_bound(kernel, dim, None, true, false), Self::norm_bound(kernel, dim, None, false, false))
    }
}

impl<T: IntoOp> IntoSliceAxis for Range<T> {
    fn into_axis(self, kernel: &mut Kernel, dim: OpId) -> (OpId, OpId) {
        let s = self.start.into_op(kernel);
        let e = self.end.into_op(kernel);
        (Self::norm_bound(kernel, dim, Some(s), true, false), Self::norm_bound(kernel, dim, Some(e), false, false))
    }
}

impl<T: IntoOp> IntoSliceAxis for RangeFrom<T> {
    fn into_axis(self, kernel: &mut Kernel, dim: OpId) -> (OpId, OpId) {
        let s = self.start.into_op(kernel);
        (Self::norm_bound(kernel, dim, Some(s), true, false), Self::norm_bound(kernel, dim, None, false, false))
    }
}

impl<T: IntoOp> IntoSliceAxis for RangeTo<T> {
    fn into_axis(self, kernel: &mut Kernel, dim: OpId) -> (OpId, OpId) {
        let e = self.end.into_op(kernel);
        (Self::norm_bound(kernel, dim, None, true, false), Self::norm_bound(kernel, dim, Some(e), false, false))
    }
}

impl<T: IntoOp> IntoSliceAxis for RangeInclusive<T> {
    fn into_axis(self, kernel: &mut Kernel, dim: OpId) -> (OpId, OpId) {
        let (s, e) = self.into_inner();
        let s = s.into_op(kernel);
        let e = e.into_op(kernel);
        (Self::norm_bound(kernel, dim, Some(s), true, false), Self::norm_bound(kernel, dim, Some(e), false, true))
    }
}

impl<T: IntoOp> IntoSliceAxis for RangeToInclusive<T> {
    fn into_axis(self, kernel: &mut Kernel, dim: OpId) -> (OpId, OpId) {
        let e = self.end.into_op(kernel);
        (Self::norm_bound(kernel, dim, None, true, false), Self::norm_bound(kernel, dim, Some(e), false, true))
    }
}

/// Slice indices for [`Kernel::slice_view`]: a single axis spec (applies to
/// axis 0) or a tuple of up to 4 specs (applies to the leading axes, the rest
/// untouched).
pub trait IntoIndex {
    /// Normalize to one `(start, end-exclusive)` pair per covered axis.
    fn into_index(self, kernel: &mut Kernel, dims: &[OpId]) -> Vec<(OpId, OpId)>;
}

impl<S: IntoSliceAxis> IntoIndex for S {
    fn into_index(self, kernel: &mut Kernel, dims: &[OpId]) -> Vec<(OpId, OpId)> {
        let dim = dims.first().copied().expect("slice_view: no axes to slice");
        vec![self.into_axis(kernel, dim)]
    }
}

macro_rules! impl_into_index_tuple {
    ($($($t:ident),+);+) => {$(
        impl<$($t: IntoSliceAxis),+> IntoIndex for ($($t,)+) {
            fn into_index(self, kernel: &mut Kernel, dims: &[OpId]) -> Vec<(OpId, OpId)> {
                #[allow(non_snake_case)]
                let ($($t,)+) = self;
                let mut i = 0;
                let mut out = Vec::new();
                $(
                    let dim = dims.get(i).copied().expect("slice_view: more indices than axes");
                    out.push($t.into_axis(kernel, dim));
                    i += 1;
                )+
                let _ = i;
                out
            }
        }
    )+};
}
impl_into_index_tuple!(A; A, B; A, B, C; A, B, C, D);
