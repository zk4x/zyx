// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use nanoserde::{DeBin, DeBinErr, SerBin};

use crate::backend::{Dev, GwsDim, Placement, ProgramId};
use crate::dtype::Constant;
use crate::graph::GraphId;
use crate::kernel::MemScope;
use crate::shape::{Dim, UAxis};
use crate::slab::SlabId;
use crate::types::TinyVec;
use crate::{DType, Map};

/// Kernel parameter kind
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum ParamKind {
    /// Single scalar variable
    Variable,
    /// Global read only buffer
    Global,
    /// Global read-write buffer
    GlobalMut,
}

/// Program source block: an opaque chunk of backend source text carried
/// through the IR (e.g. a hand-written kernel body). Boxed `str` (16 bytes)
/// keeps `Op` within its 24-byte budget; `String` (24 bytes inline) does not,
/// and `TinyString` caps at 255 bytes. `SerBin` is manual — `nanoserde` has
/// no `SerBin for str` — and serialize-only, matching `Op` (no `DeBin`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SourceBlock(pub Box<str>);

impl SourceBlock {
    /// Source text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl SerBin for SourceBlock {
    fn ser_bin(&self, output: &mut Vec<u8>) {
        self.as_str().len().ser_bin(output);
        output.extend_from_slice(self.as_str().as_bytes());
    }
}

impl DeBin for SourceBlock {
    fn de_bin(offset: &mut usize, bytes: &[u8]) -> Result<Self, DeBinErr> {
        let len: usize = DeBin::de_bin(offset, bytes)?;
        let end = *offset + len;
        let Some(text) = bytes.get(*offset..end) else {
            return Err(DeBinErr::new(*offset, len, bytes.len()));
        };
        let Ok(text) = std::str::from_utf8(text) else {
            return Err(DeBinErr::new(*offset, len, bytes.len()));
        };
        *offset = end;
        Ok(SourceBlock(text.into()))
    }
}

#[derive(Debug, Clone)]
/// Kernel IR op: one node of the op list, walked `head` → `next_op`.
/// Pre-linearization ops are pure DAG views/reduces; post-linearization
/// they are linear SSA over `Param`/`Storage` escape hatches (see
/// [`Op::Param`], [`Op::Storage`]).
pub enum Op {
    // ops that exist in both
    /// A compile-time constant scalar.
    Const(Constant),
    /// A launch-bound variable: same layout and stored default value as
    /// [`Op::Const`], but excluded from constant folding and bound from a
    /// `ParamKind::Variable` graph input.
    Variable(Constant),
    /// A kernel parameter — one of the arguments passed to the compiled GPU
    /// kernel at launch.
    ///
    /// Pre-linearization the kernel is a pure DAG and Params are its leaves.
    /// Post-linearization the kernel is a linear SSA construct; Params remain
    /// as leaves and — together with [`Op::Storage`] — act as the SSA escape
    /// hatches: the mutable stuff values are read from and written to.
    /// Linearize only nulls a Param's `shape` field, so buffer sizes must be
    /// resolved BEFORE linearization (see `Kernel::alloc_buffers`).
    ///
    /// - [`ParamKind::Variable`] — a single scalar argument (e.g. a dynamic
    ///   dim), passed by value.
    /// - [`ParamKind::Global`] / [`ParamKind::GlobalMut`] — a read-only /
    ///   read-write buffer argument, passed by pointer.
    ///
    /// # Null operands
    ///
    /// Data operands (`x`, `y`, ...) of any op can never be null — only shape
    /// operands may be, where null means scalar shape (rank 0). A null data
    /// operand is always a bug.
    Param {
        /// Buffer element dtype.
        dtype: DType,
        /// How the kernel receives it (buffer pointer or scalar value).
        kind: ParamKind,
        /// Buffer shape (null means scalar shape, rank 0).
        shape: OpId,
        /// Buffer identity for egraph hashconsing: two params name the same
        /// buffer iff their `id`s agree. Kernel passes ignore it (params are
        /// bound positionally there); it is compared by `Eq` and included
        /// in `Hash` (canonicalized to head-order ordinals first, so
        /// program caches keep sharing across buffers).
        id: u32,
        /// Declared value range of a scalar variable param (inclusive), the
        /// kernel-side counterpart of tinygrad's `ParamArg.vmin_vmax`: an
        /// index into `Kernel::param_bounds`, `0` meaning "no range".
        ///
        /// It is set where the variable is *created* from a shape dimension —
        /// a dimension is a length, so `[0, i64::MAX]` — and stays `0` for a
        /// bare `Kernel::variable`, which promises nothing. The table is
        /// part of `Eq`/`Hash`: the passes prove things from it
        /// (`compute_bounds`), so two kernels that differ here must not share
        /// a compiled artifact. The *value* an extent takes at launch is not
        /// in it — one kernel serves every value of the range.
        ///
        /// An index, not the pair: [`Op`] is pinned at 24 bytes.
        bounds: u32,
    },
    /// Cast `x` to `dtype` (value conversion; bit-preserving form is
    /// [`Op::Bitcast`]).
    Cast {
        /// Value to convert.
        x: OpId,
        /// Target dtype.
        dtype: DType,
    },
    /// Bitcast: reinterprets the raw bits of `x` as `dtype` without a value
    /// conversion. Requires equal bit widths of `x`'s dtype and `dtype`
    /// (`debug_assert` in `Kernel::bitcast`).
    Bitcast {
        /// Value whose bits to reinterpret.
        x: OpId,
        /// Target dtype (same bit width as `x`'s dtype).
        dtype: DType,
    },
    /// Elementwise unary op over `x`.
    Unary {
        /// Operand.
        x: OpId,
        /// The unary op.
        uop: UOp,
    },
    // For binary ops, next of x is y, then next of y is the binary op
    /// Elementwise binary op over `x` and `y`.
    Binary {
        /// Left operand.
        x: OpId,
        /// Right operand.
        y: OpId,
        /// The binary op.
        bop: BOp,
    },
    /// Branchless select: `cond ? if_true : if_false`. `cond` must be bool;
    /// result dtype and shape are `if_true`'s (`if_false` must match).
    /// Unlike the arithmetic `where` decomposition (`sel*a + (1-sel)*b`)
    /// this never multiplies by zero, so `±inf` on the dead side stays dead.
    /// Fusion handling is a later task: until then the kernelizer leaves
    /// this op alone (`todo!()`).
    Select {
        /// Boolean condition.
        cond: OpId,
        /// Value where `cond` is true.
        if_true: OpId,
        /// Value where `cond` is false.
        if_false: OpId,
    },
    // Vectorization, YAY!
    /// Vectorization: pack `ops` into one vector value.
    Stack {
        /// Members, in order.
        ops: Box<[OpId]>,
    },
    /// Select a single value from a vector.
    Index {
        /// The vector.
        vec: OpId,
        /// Position to select.
        idx: usize,
    }, // select a single value from a vector

    // ops that only exist after unfolding views and reduces
    /// Memory internal to the kernel — NOT a launch argument. Used for
    /// accumulators, shared/local memory, Tenstorrent circular buffers,
    /// arrays of values in registers, etc.
    ///
    /// Storage ops only exist post-linearization: in the linear SSA construct
    /// they — together with [`Op::Param`] — are the escape hatches, the
    /// mutable stuff that values are written to and read back from across the
    /// linear order. A `MemScope::Variable` storage holds a single scalar.
    Storage {
        /// Element dtype.
        dtype: DType,
        /// Memory scope (register file, circular buffer, global, ...).
        scope: MemScope,
        /// Element count.
        len: Dim,
        /// Allocation index: which object of this scope and size the storage
        /// is. `0` until the register allocator runs, so the storage is then
        /// only "a request for an allocation of this shape" — equal to every
        /// other request of the same `(dtype, scope, len)`, exactly as if the
        /// field did not exist. The allocator assigns the ids that fit the
        /// device's capacity (one per DST tile on Tenstorrent, one per
        /// coloured register on CUDA, ...) and, from then on, `id` is part of
        /// the storage's identity: `Eq`/`Hash` separate it from every other
        /// allocation, so post-allocation CSE cannot merge two registers.
        /// Backends that expose their file (Tenstorrent) read it directly as
        /// the physical slot; backends that hide it never look at it.
        id: u32,
    },
    /// Store an SSA value through an addressed location: `dst` is a
    /// [`Op::Param`] or [`Op::Storage`], `dst_idx` is arbitrary index
    /// arithmetic into it. Hard rule: Store is SSA→memory (never
    /// memory→memory within a kernel — that is [`Op::Copy`]). Effect-only:
    /// produces no SSA value, is a DCE root, is never CSE'd or
    /// LICM-hoisted.
    Store {
        /// Destination base ([`Op::Param`] or [`Op::Storage`]).
        dst: OpId,
        /// Index arithmetic into `dst`. Its shape is the access shape:
        /// a scalar index stores one element, an index over a lane
        /// vector stores a vector, an index over two distinct axes
        /// stores a tile.
        dst_idx: OpId,
        /// SSA value to store. Its shape must equal `dst_idx`'s.
        src: OpId,
    },
    /// Load an addressed location into an SSA value. Hard rule: Load is
    /// memory→SSA (the location stays in memory-space; only the value
    /// enters SSA).
    Load {
        /// Source base ([`Op::Param`] or [`Op::Storage`]).
        src: OpId,
        /// Index arithmetic into `src`. Its shape is the value shape:
        /// a scalar index loads one element, an index over a lane
        /// vector loads a vector, an index over two distinct axes
        /// loads a tile.
        src_idx: OpId,
    },
    /// Copy between addressed locations: moves the value at `src` to `dst`.
    /// Hard rule: both bases are [`Op::Param`]/[`Op::Storage`]s
    /// (post-linearize only), never SSA values. Effect-only
    /// like [`Op::Store`]: produces no SSA value, is a DCE root, is never
    /// CSE'd or LICM-hoisted. General: any backend may lower it (TT tile
    /// moves, CUDA DRAM-to-shared staging, ...).
    Copy {
        /// Source base ([`Op::Param`] or [`Op::Storage`]).
        src: OpId,
        /// Index arithmetic into `src`. Its shape is the access shape;
        /// must equal `dst_idx`'s.
        src_idx: OpId,
        /// Destination base ([`Op::Param`] or [`Op::Storage`]).
        dst: OpId,
        /// Index arithmetic into `dst`.
        dst_idx: OpId,
    },
    /// Unroll lane vector: the lane constants `0..len` as a single
    /// post-linearize value, tagged with the axis it was split from.
    /// Produced only by `split`; devectorized into a `Stack` of consts
    /// right before codegen. Shapes the ops it flows through: a binary
    /// of a scalar with an unroll is a vector, unrolls of two different
    /// axes in one expression form a tile.
    Dim {
        /// The `Op::Range`/`Op::Loop` axis this lane vector was split from.
        axis: u32,
        /// Number of lanes: the vector holds values `0..len`.
        len: OpId,
    },
    // Like loop, but for dimensions always executed in parallel
    /// A dimension always executed in parallel (never a trip-counted loop).
    Range {
        /// Axis index.
        axis: u32,
        /// What the range iterates (group grid, fixed span, ...).
        kind: RangeKind,
    },
    // Control flow: a counted loop, or a conditional when `len` is a
    // boolean (0-or-1 trip). Closed by `EndLoop` in both cases; use
    // `loop_over` / `if_over` to build them.
    /// Counted loop over `len` trips (a 0-or-1-trip conditional when
    /// `len` is boolean). Closed by [`Op::EndLoop`].
    Loop {
        /// Trip count, or the branch condition.
        len: OpId,
    },
    /// Closes the innermost open [`Op::Loop`].
    EndLoop,
    /// Ordering barrier: an operand-free effect and DCE root that pins
    /// program order across it.
    Barrier,
    // fused matmul, a, b, c are fragments, each is a vector, c is accumulator, returns new accumulated vector d
    /// Fused matmul on fragments: `d = a @ b + c`, returning the new
    /// accumulated vector `d`.
    Wmma {
        /// Fragment geometry.
        dims: MMADims,
        /// Fragment layout.
        layout: MMALayout,
        /// Fragment element dtype.
        dtype: MMADType,
        /// Left fragment.
        a: OpId,
        /// Right fragment.
        b: OpId,
        /// Accumulator fragment.
        c: OpId,
    },
    // ops that exist before linearize and linearize converts them into these ops: index, loop and load
    /// Reshape to a new shape.
    Reshape {
        /// Input.
        x: OpId,
        /// New shape.
        shape: OpId,
    },
    /// Expand dimensions.
    Expand {
        /// Input.
        x: OpId,
        /// New shape.
        shape: OpId,
    },
    /// Permute axes.
    Permute {
        /// Input.
        x: OpId,
        /// Axis order.
        axes: TinyVec<UAxis>,
    },
    /// Flip axes
    Flip {
        /// Input.
        x: OpId,
        /// Axes to flip.
        axes: TinyVec<UAxis>,
    },
    /// Pad axis
    /// Pad with `lp` zeros on the left, to total axis length `len`. Right padding is `len - lp - orig_len`.
    Pad {
        /// Input.
        x: OpId,
        /// Axis to pad.
        axis: UAxis,
        /// Left pad width (zeros).
        lp: OpId,
        /// Total axis length after padding.
        len: OpId,
    },
    /// Slice axis
    Narrow {
        /// Input.
        x: OpId,
        /// Axis to slice.
        axis: UAxis,
        /// Slice start.
        start: OpId,
        /// Slice length.
        len: OpId,
    },
    /// Reduce `x` with `rop`, reducing away the named lanes: if
    /// `reduce_axis` is an `Op::Unroll`, its axis slot is zeroed,
    /// otherwise the last dim drops.
    Reduce {
        /// Input.
        x: OpId,
        /// Reduce op.
        rop: BOp,
        /// Axis expression naming the reduced lanes (see above).
        reduce_axis: OpId,
    },
    // Graph-only ops (former `Node` variants). They never appear in ordered
    // kernels: every kernel-side match arms them with `todo!()`.
    // NOTE: there is no `Assign` variant: graph assigns lower to a
    // whole-view `Op::Store` (bare `Param` dst, null bytes — `linearize`
    // it later).
    /// Ordering edge: `x` may not run before `dep` completes.
    After {
        /// Gated op.
        x: OpId,
        /// Prerequisite.
        dep: OpId,
    },
    /// Move `x` to `device`. `time` is measured launch timing, ignored by
    /// `Eq`/`Hash` (mirrors the former `Node::ToDevice`).
    ToDevice {
        /// Value to move.
        x: OpId,
        /// Target device.
        device: Dev,
        /// Measured launch timing (ignored by `Eq`/`Hash`).
        time: u64,
    },
    /// A placed buffer leaf: the concrete backing store, dtype and shape of
    /// a realized tensor. Excluded from `ops_hash`; its lifetime is tracked
    /// by `Runtime::rcs` and live graphs/tensors retain it.
    Placement {
        /// Backing store. Shared by reshaped/copied views of one buffer.
        data: Arc<Placement>,
        /// Buffer element dtype.
        dtype: DType,
        /// Buffer shape (null means scalar shape, rank 0).
        shape: OpId,
    },
    /// A tensor handle cell. Not hashconsed and never an operand of a value
    /// op: it is the mutable shared state behind `Tensor(OpId)`. `op` is the
    /// current value (placement leaf, symbolic op, or graph class) and
    /// `graph` is the owning graph, or `GraphId::NULL` for a non-graph tensor.
    Tensor {
        /// Current value op.
        op: OpId,
        /// Owning graph, or `GraphId::NULL`.
        graph: GraphId,
    },
    /// Fusion-break hint: forces `x` to materialize as a separate kernel
    /// output. The kernelizer never fuses through it.
    Contiguous {
        /// Value to materialize.
        x: OpId,
    },
    /// Autograd-break hint: value identity forward (`Detach(x) == x`), but
    /// the gradient does not propagate through it. The kernelizer erases it
    /// (remaps to `x`), so it never reaches ordered kernels.
    Detach {
        /// Value to detach from the backpropagation graph.
        x: OpId,
    },

    /// Program source block
    Source(SourceBlock),
    /// A compiled kernel boundary: `info` is the owning program and measured
    /// timing. Both `inputs` and `outputs` are `OpId`s of `Stack` ops holding
    /// the input/output classes — the lists are shared nodes, not per-kernel
    /// `Box` allocations. `info` is boxed so `Op` keeps its 24-byte budget.
    /// Timing is ignored by `Eq`/`Hash` (mirrors the former `Node::Kernel`).
    Program {
        /// Input classes (`Stack` op).
        inputs: OpId,
        /// Output classes (`Stack` op).
        outputs: OpId,
        /// Owning program and measured timing.
        info: Box<(ProgramId, u64)>,
    },
    /// A custom (user-built) kernel boundary, boxed to keep `Op` within
    /// its 24-byte budget. `outputs` triples are `(class, shape, dtype)`.
    /// `time` is measured timing, ignored by `Eq`/`Hash` (mirrors the
    /// former `Node::Custom`, which also never compares equal).
    Kernel(Box<CustomKernel>),

    // Backend specific extensions
    /// TT
    TT(TTOp),
    /// GPU ops shared by all GPU backends (CUDA, HIP, OpenCL, Vulkan, ...):
    /// launch descriptors plus subgroup operations. Boxed so `Op` keeps its
    /// 24-byte budget (mirrors `Op::Kernel`).
    GPU(Box<GPUOp>),
    /// SPIR-V payload for Vulkan: compiled word stream plus
    /// SPIR-V-specific annotations. Pure value: equal contents compare
    /// equal so CSE shares them. Void leaf, no operands. Boxed so `Op`
    /// keeps its 24-byte budget (mirrors `Op::GPU`).
    Spirv(Box<SpirvOp>),
    /// PTX payload for CUDA: assembled PTX bytes emitted directly at
    /// render (the default path), bypassing NVRTC at compile. Pure value:
    /// equal contents compare equal so CSE shares them. Void leaf, no
    /// operands. Boxed so `Op` keeps its 24-byte budget (mirrors
    /// `Op::Spirv`).
    PTX(Box<PTXOp>),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// GPU op shared by all GPU backends: launch descriptors and subgroup
/// operations. Lives inside [`Op::GPU`].
pub enum GPUOp {
    /// Local work size: work-items per work-group (OpenCL/Vulkan) /
    /// threads per block (CUDA/HIP), x/y/z. Concrete by codegen time;
    /// validated against device limits at launch.
    LocalWorkSize([u32; 3]),
    /// Global work size: one owned group-length expression per axis.
    /// GPUs are always 3D (missing axes are `Const(1)`); more than three
    /// group axes is a render-time error. Lowered once at render from the
    /// `Group` ranges; the launcher evaluates each against the launch args.
    Grid([GwsDim; 3]),
    /// Head-order `ParamKind` per kernel param (reads vs writes split
    /// and arity check at launch). Boxed to keep `Op` in budget.
    Params(Box<[ParamKind]>),
    /// Subgroup shuffle: every lane reads the 32-bit word held by the lane
    /// `lane` names. Lowers to PTX `shfl.sync.idx.b32`, OpenCL
    /// `sub_group_shuffle`, SPIR-V `OpGroupNonUniformShuffle`.
    Shuffle {
        /// The word to move; one 32-bit value (or two packed f16 halves).
        value: OpId,
        /// Source lane, per destination lane.
        lane: OpId,
    },
    /// Subgroup xor shuffle: every lane reads the 32-bit word held by the
    /// lane whose index is its own exclusive-or'ed with `mask`. Lowers to
    /// PTX `shfl.sync.bfly.b32`, OpenCL `sub_group_shuffle_xor`, SPIR-V
    /// `OpGroupNonUniformShuffleXor`.
    ShuffleXor {
        /// The word to move; one 32-bit value.
        value: OpId,
        /// Lane xor mask, one bit (`16`, `8`, ... `1`).
        mask: OpId,
    },
    /// Subgroup barrier: the lanes of the issuing subgroup wait for each
    /// other and their shared-memory writes become visible to the subgroup.
    /// Lowers to PTX `bar.warp.sync 0xffffffff`, OpenCL
    /// `sub_group_barrier(CLK_LOCAL_MEM_FENCE)`, SPIR-V `OpControlBarrier`.
    SubgroupSync,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// SPIR-V backend meta op: compiled module plus SPIR-V-specific
/// annotations. Lives inside [`Op::Spirv`].
pub enum SpirvOp {
    /// Compiled SPIR-V word stream. Boxed to keep `Op` in budget.
    WordBytes(Box<[u32]>),
    /// Precomputed push-constant block size in bytes (Vulkan): laid out
    /// from the `Variable` params' dtypes at render, when the full kernel
    /// is still available. Zero means no variables.
    PushConstants(u32),
}

/// `ldmatrix` instance shape: `m8n8` is the only one the ISA defines.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum LdMatrixDims {
    /// 8x8 matrix of 16-bit elements.
    m8n8,
}

impl LdMatrixDims {
    /// The PTX mnemonic's shape field.
    pub const fn name(self) -> &'static str {
        match self {
            LdMatrixDims::m8n8 => "m8n8",
        }
    }
}

/// `ldmatrix`'s `.num`: how many 8x8 matrices one instruction loads, and
/// therefore how many 32-bit destination registers it writes per lane.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum LdMatrixNum {
    /// `.x1`: one matrix, one word.
    X1,
    /// `.x2`: two matrices, two words.
    X2,
    /// `.x4`: four matrices, four words.
    X4,
}

impl LdMatrixNum {
    /// Destination registers per lane: one 32-bit word per 8x8 matrix.
    pub const fn words(self) -> u8 {
        match self {
            LdMatrixNum::X1 => 1,
            LdMatrixNum::X2 => 2,
            LdMatrixNum::X4 => 4,
        }
    }

    /// The PTX mnemonic's `.num` field.
    pub const fn name(self) -> &'static str {
        match self {
            LdMatrixNum::X1 => "x1",
            LdMatrixNum::X2 => "x2",
            LdMatrixNum::X4 => "x4",
        }
    }

    /// The `.num` that loads `words` 32-bit destination words per lane.
    pub const fn from_words(words: u8) -> LdMatrixNum {
        match words {
            1 => LdMatrixNum::X1,
            2 => LdMatrixNum::X2,
            4 => LdMatrixNum::X4,
            _ => panic!("ldmatrix: .num is one, two or four words"),
        }
    }
}

/// `ldmatrix`'s `.type`: the element width the instruction moves. `.b16` is
/// the only type the instruction has; an int8 tile is that same bit pattern.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum LdMatrixType {
    /// 16-bit elements.
    b16,
}

impl LdMatrixType {
    /// The PTX mnemonic's `.type` field.
    pub const fn name(self) -> &'static str {
        match self {
            LdMatrixType::b16 => "b16",
        }
    }
}

/// `ldmatrix`'s optional `.trans`: whether the fragment is loaded in the
/// transposed element order.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum LdMatrixTrans {
    /// The tile's own row order.
    off,
    /// Transposed element order (`.trans`).
    trans,
}

impl LdMatrixTrans {
    /// The PTX mnemonic's optional `.trans` field (empty when not set).
    pub const fn name(self) -> &'static str {
        match self {
            LdMatrixTrans::off => "",
            LdMatrixTrans::trans => ".trans",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// PTX backend meta op: assembled PTX bytes. Lives inside [`Op::PTX`].
pub enum PTXOp {
    /// Assembled PTX assembly bytes, as handed to the driver (same shape
    /// as NVRTC output). Boxed to keep `Op` in budget.
    Bytes(Box<[u8]>),
    /// Warp-level `ldmatrix.sync.aligned.<dims>.<num>.<type>` load: `num`
    /// 8x8 tiles from shared memory into the fragment registers, i.e. `num`
    /// 32-bit words per lane — the instruction's own destination list.
    /// Non-portable by construction: it is a PTX instruction family, like
    /// the tensor-core op it feeds.
    VLdMatrix {
        /// Instruction shape (`m8n8`).
        dims: LdMatrixDims,
        /// Matrices per instruction (`.x1`, `.x2`, `.x4`).
        num: LdMatrixNum,
        /// Element order (`.trans` or not).
        trans: LdMatrixTrans,
        /// Moved element width (`.b16`).
        dtype: LdMatrixType,
        /// Shared-memory storage the tile is read from.
        src: OpId,
        /// Element index of the tile base inside `src`.
        addr: OpId,
    },
    /// The hardware instruction: one iteration of the loop that `VLdMatrix`
    /// describes, with the address already a *generic 64-bit address* value
    /// in the IR (the window base, the `<<1` and every offset are ordinary
    /// ops). Emitted by the device lowering, never by `tensorize`.
    LdMatrix {
        /// Instruction shape (`m8n8`).
        dims: LdMatrixDims,
        /// Matrices per instruction (`.x1`, `.x2`, `.x4`).
        num: LdMatrixNum,
        /// Element order (`.trans` or not).
        trans: LdMatrixTrans,
        /// Moved element width (`.b16`).
        dtype: LdMatrixType,
        /// Generic 64-bit address of the tile base (`U64`).
        addr: OpId,
    },
    /// `prmt.b32 d, a, b, c`: byte permute. The four selector nibbles in `c`
    /// pick one of the eight bytes of `{a, b}` for each of `d`'s bytes, so a
    /// nibble table in a register expands packed 2-bit codes into bytes.
    Prmt {
        /// Low source word (bytes 0..4).
        a: OpId,
        /// High source word (bytes 4..8).
        b: OpId,
        /// Byte selectors, four nibbles.
        c: OpId,
    },
    /// `dp4a.s32.s32 d, a, b, c`: the four signed bytes of `a` times the
    /// four signed bytes of `b`, summed into `c` in 32 bits —
    /// `d = c + Σ_{i<4} sext(a.b[i]) * sext(b.b[i])`. The exact integer dot
    /// a 2-bit-code chunk needs, and the instruction the reference decode
    /// kernel issues eight times per 32-element group.
    Dp4a {
        /// First word: four signed int8.
        a: OpId,
        /// Second word: four signed int8.
        b: OpId,
        /// Accumulator (`U32` bit pattern of the signed sum).
        c: OpId,
    },
    /// `cvta.shared.u64 %rd, %rs`: a shared-window byte offset as a generic
    /// 64-bit address, because `ldmatrix` takes a generic address. `addr` is
    /// the `Op::Cast` of the offset to `U64`, so this op is exactly the one
    /// instruction.
    CvtaShared {
        /// Shared-window byte offset, widened to `U64`.
        addr: OpId,
    },
    /// `mov.u32 %r, __ldN`: the shared-window byte offset of storage `buf`.
    /// One per storage: every access into it is this base plus ordinary
    /// `Op::Binary` arithmetic.
    SharedBase {
        /// The `MemScope::Local` storage.
        buf: OpId,
    },
    /// `ld.shared.<width> [addr]`: a shared load at a shared-window byte
    /// offset, with the width and dtype of the storage `buf`.
    LdShared {
        /// The `MemScope::Local` storage.
        buf: OpId,
        /// Shared-window byte offset (`U32`).
        addr: OpId,
    },
    /// `st.shared.<width> [addr], ...`: a shared store at a shared-window
    /// byte offset, of the value's own dtype and access width.
    StShared {
        /// The `MemScope::Local` storage.
        buf: OpId,
        /// Shared-window byte offset (`U32`).
        addr: OpId,
        /// Stored value.
        src: OpId,
    },
    /// `cvt.rni.<dtype>.<xtype> d, a`: round to nearest even and convert in
    /// one PTX instruction. Represents `round_neven(x)` followed by an integer
    /// cast, avoiding a separate `cvt.rni.f32.f32` before the integer convert.
    CvtRni {
        /// Float source value.
        x: OpId,
        /// Integer destination dtype (`s8`, `s32`, ...).
        dtype: DType,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// One page of the Tenstorrent reader list ([`TTOp::DmRead`]).
pub struct TTDmRead {
    /// Global head-order param ordinal (the launch arg index).
    pub param: u32,
    /// L1 byte address this page lands at.
    pub l1: u32,
    /// Bytes this page moves.
    pub len: u32,
    /// Byte offset of the page inside the param's buffer for every grid point,
    /// in launch order (`axis0 * extent1 + axis1`). The list is staged per
    /// core, so the address is arbitrary per grid point, never a stride.
    pub offsets: Box<[u32]>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// One page of the Tenstorrent writer list ([`TTOp::DmWrite`]).
pub struct TTDmWrite {
    /// Global head-order param ordinal (the launch arg index).
    pub param: u32,
    /// L1 byte address this page is read from.
    pub l1: u32,
    /// Bytes this page moves.
    pub len: u32,
    /// Byte offset of the page inside the param's buffer for every grid point,
    /// in launch order (`axis0 * extent1 + axis1`).
    pub offsets: Box<[u32]>,
    /// Writer-side narrowing: the L1 tile is FP32 and the param is 16-bit, so
    /// the host write-back converts (`TT_NARROW_*`).
    pub narrow: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// One tile-slot read of the reader list, in either shape the mover knows:
/// transposed ([`TTOp::DmReadTransposed`]) or with column 0 copied across
/// ([`TTOp::DmReadBroadcastCol`]). Both are `dm::op::READ_TRANSPOSED` /
/// `READ_BROADCAST_COL`: exactly one tile slot, so no length, and the
/// transpose scratch slot is the mover's, not the kernel's.
pub struct TTDmTileRead {
    /// Global head-order param ordinal (the launch arg index).
    pub param: u32,
    /// L1 byte address the shaped tile lands at.
    pub dst: u32,
    /// Byte offset of the tile inside the param's buffer for every grid point,
    /// in launch order (`axis0 * extent1 + axis1`).
    pub offsets: Box<[u32]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
/// One padding fill of a reader/writer list ([`TTOp::DmFill`]): every datum
/// of the tile slot at `dst` outside the first `bounds & 0xff` rows and
/// `bounds >> 8` columns takes `value` (each bound of `0` means 32).
pub struct TTDmFill {
    /// Datum written outside the bounds.
    pub value: u32,
    /// Packed bounds, as `dm::fill::param` packs them.
    pub bounds: u32,
    /// L1 byte address of the tile slot.
    pub dst: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
/// One L1-to-L1 word copy of a list ([`TTOp::DmCopyWords`]):
/// `count` aligned words from `src` to `dst`, `src_stride`/`dst_stride`
/// bytes apart. The mover does no arithmetic: this is a bit-preserving
/// move inside the data arena.
pub struct TTDmCopyWords {
    /// L1 byte address copied from.
    pub src: u32,
    /// L1 byte address copied to.
    pub dst: u32,
    /// Words copied.
    pub count: u32,
    /// Byte stride between source words.
    pub src_stride: u32,
    /// Byte stride between destination words.
    pub dst_stride: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
/// One indexed gather of a list ([`TTOp::DmIndexPick`]): B selects one datum
/// per row using resident I32 indices. All three slots are L1 addresses; the
/// source holds a 32-column chunk beginning at column `first`.
pub struct TTDmIndexPick {
    /// L1 byte address of the I32 indices.
    pub indices: u32,
    /// L1 byte address of the source tile.
    pub source: u32,
    /// L1 byte address of the gathered tile.
    pub output: u32,
    /// Indices outside `0..bound` report a domain error before any access.
    pub bound: u32,
    /// First source column of the chunk.
    pub first: u32,
    /// Rows gathered.
    pub rows: u32,
    /// Bytes per gathered datum.
    pub datum_bytes: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
/// The list entry that runs the tile's roles ([`TTOp::DmKernel`]): the mover
/// waits for every move before it, points each role at its program image,
/// bumps the generation, and waits for the acknowledgement. Zero `at`/`len`
/// means "run what the host staged".
pub struct TTDmKernel {
    /// Generation counter the roles acknowledge.
    pub generation: u32,
    /// Program address per role (T0, T1, T2); zero means staged.
    pub at: [u32; 3],
    /// Program length in words per role (T0, T1, T2).
    pub len: [u32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
/// One row-level SFPU load ([`TTOp::SfpLoad`]): the `Dst` datum at address `at`
/// of the Register tile `slot` goes into lane register `reg`. `at` is the
/// address inside the tile, so codegen packs `slot.id * rows + at`; `fmt` is
/// the `Dst` format code (`tt_isa::sfpu::mod0_fmt`).
pub struct TTSfpLoad {
    /// Register tile read from.
    pub slot: OpId,
    /// `Dst` address inside the tile.
    pub at: u16,
    /// Lane register written (`L0..L15`; only `L0..L7` are writable).
    pub reg: u8,
    /// `Dst` format code (`mod0_fmt::FP32`, `INT32`, ...).
    pub fmt: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
/// One row-level SFPU store ([`TTOp::SfpStore`]): lane register `reg` goes to
/// the `Dst` address `at` of the Register tile `slot`. See [`TTSfpLoad`].
pub struct TTSfpStore {
    /// Register tile written to.
    pub slot: OpId,
    /// `Dst` address inside the tile.
    pub at: u16,
    /// Lane register read.
    pub reg: u8,
    /// `Dst` format code.
    pub fmt: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// One role's program ([`TTOp::Math`]): the instruction words codegen encoded,
/// plus the block repeats the role runner pushes. A loop entry is
/// `[start, len, count]`: push `words[start..start + len]` `count` times. This
/// is how a row loop body longer than the 32-word hardware replay buffer is
/// stored — one copy of the body in the program instead of 32 unrolled ones.
pub struct TTRoleProgram {
    /// The program's instruction words, in push order.
    pub words: Box<[u32]>,
    /// Block repeats over `words`, at most `mailbox::loops::MAX`.
    pub loops: Box<[[u32; 3]]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
/// One lane-register immediate ([`TTOp::SfpConst`]): `reg = bits`, in every
/// enabled lane. One `SFPLOADI` when the low half is zero, two otherwise.
pub struct TTSfpConst {
    /// Lane register written.
    pub reg: u8,
    /// The F32 bits (or the raw bits, for an integer-form program).
    pub bits: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
/// One non-addressing SFPU instruction ([`TTOp::Sfp`]): the ISA form named by
/// its opcode, with the operand fields in the ISA's own order (high bits
/// first, as `InstructionDef::fields` lists them) and zero padding. Every
/// SFPU field is at most 16 bits wide (the widest is `Imm16`), so `u16`
/// holds every field value.
pub struct TTSfpInsn {
    /// ISA opcode (`tt_isa::isa::InstructionDef::opcode`).
    pub op: u8,
    /// Field values, in `fields()` order.
    pub args: [u16; 5],
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// Tenstorrent backend op: the DRAM boundary stream, run-level compute
/// programs, and section markers. Lives inside [`Op::TT`].
///
/// These are the native operations the backend emits. tt-metal's
/// circular-buffer sync (`reserve_back`/`push_back`/`wait_front`/`pop_front`)
/// and DST locks (`tile_regs_*`) are not Tensix instructions, so they do not
/// exist here: the native builders carry their own semaphores and slots.
pub enum TTOp {
    /// TT section split: end of the reader section. Operand-free
    /// effect: a DCE root, never CSE'd or LICM-hoisted, program-ordered
    /// by scheduling. Inserted by lowering, never by render — section
    /// assignment is a placement decision. `tt_verify` enforces exactly
    /// one `EndReader` followed by one `EndCompute`, and rejects
    /// `Op::Barrier` in any kernel containing TT ops.
    EndReader,
    /// TT section split: end of the compute section. Same effect rules
    /// as [`TTOp::EndReader`].
    EndCompute,
    /// Rendered tensix grid: one owned group-length expression per
    /// axis, fixed 2D (missing axes are `Const(1)`); more than two
    /// group axes is a render-time error. Lowered once at render from
    /// the `Group` ranges; the launcher evaluates each against the
    /// launch args. Operand-free effect like [`TTOp::EndReader`].
    /// Boxed to keep `Op` in budget.
    TensixGrid(Box<[GwsDim; 2]>),
    /// One DRAM page of the reader list: `len` bytes from the buffer of param
    /// `param` (at the byte offset its per-grid-point table names, for the
    /// launch's grid point) into L1 at `l1`. Codegen emits one per 4 KB page,
    /// so the entry count — the stream's shape — is fixed at compile time; the
    /// launch only substitutes the chunk address and the grid point. Effect
    /// only: a DCE root, never deduplicated. Boxed to keep `Op` in budget.
    DmRead(Box<TTDmRead>),
    /// One DRAM page of the writer list (L1 -> DRAM). See [`TTOp::DmRead`]; the
    /// direction is the variant, never a launch-time choice.
    DmWrite(Box<TTDmWrite>),
    /// One transposed tile read of the reader list: the mover lands the tile
    /// slot in its scratch slot and writes the transpose to `dst`. Boxed to
    /// keep `Op` in budget.
    DmReadTransposed(Box<TTDmTileRead>),
    /// One broadcast tile read of the reader list: as [`TTOp::DmReadTransposed`],
    /// but every column of the tile takes the value of column 0.
    DmReadBroadcastCol(Box<TTDmTileRead>),
    /// One padding fill of a list: see `TTDmFill`. Boxed to keep `Op` in
    /// budget.
    DmFill(Box<TTDmFill>),
    /// One L1-to-L1 word copy of a list: see `TTDmCopyWords`. Boxed to keep
    /// `Op` in budget.
    DmCopyWords(Box<TTDmCopyWords>),
    /// One indexed gather of a list: see `TTDmIndexPick`. Boxed to keep `Op`
    /// in budget.
    DmIndexPick(Box<TTDmIndexPick>),
    /// The list entry that runs the three role programs: see `TTDmKernel`.
    /// Boxed to keep `Op` in budget.
    DmKernel(Box<TTDmKernel>),
    /// Wait for every move before it in the list to complete: the boundary
    /// between entries that reuse each other's L1 slots.
    DmWait,
    /// One row-level SFPU load: see [`TTSfpLoad`]. Boxed to keep `Op` in
    /// budget.
    SfpLoad(Box<TTSfpLoad>),
    /// One row-level SFPU store: see [`TTSfpStore`]. Boxed to keep `Op` in
    /// budget.
    SfpStore(Box<TTSfpStore>),
    /// One lane-register immediate: see [`TTSfpConst`]. Boxed to keep `Op` in
    /// budget.
    SfpConst(Box<TTSfpConst>),
    /// One non-addressing SFPU instruction: see [`TTSfpInsn`].
    Sfp(TTSfpInsn),
    /// Back-pressure before a `Post`: hold `before` and B1 until `sem`'s
    /// counter is below its maximum (`SEMWAIT` C1). A counting hand-off on a
    /// 4-bit counter would otherwise wrap when one role runs more than fifteen
    /// epochs ahead of the other; this is the producer's half of the bound.
    WaitBelowMax {
        /// Semaphore the wait is on.
        sem: u8,
        /// The producer role the wait holds back.
        before: u8,
        /// The role that runs the `SEMWAIT`.
        role: u8,
    },
    /// One recorded row loop (`REPLAY`): the next `len` instruction words of
    /// this role run once while being recorded, then `count - 1` more times.
    /// The body's last `Dst` access steps by two rows per iteration through
    /// the row address modifier, so the body is written for row group 0 and
    /// replayed for the rest. `len` is a **word** count (a 32-bit `SFPLOADI`
    /// constant is two words) and must fit the replay buffer; `count` is 32
    /// for a 64-row tile. Operand-free: the body follows this marker.
    Replay {
        /// Body length in instruction words, including two-word constants.
        len: u16,
        /// How many times the body runs (the recording run included).
        count: u16,
    },
    /// The compute core's T0 program: raw instruction words in emission
    /// order, already encoded by codegen, plus the block repeats the runner
    /// pushes (`mailbox::loops`) — a loop over tiles is one copy of the body
    /// and a table entry, like [`TTOp::Math`]'s. The launch pushes them into
    /// the role's program slot; nothing decodes them. Boxed to keep `Op` in
    /// budget.
    Unpack(Box<TTRoleProgram>),
    /// The compute core's T1 program: its instruction words plus the block
    /// repeats the runner pushes (`mailbox::loops`, at most
    /// `loops::MAX` entries of `[start, len, count]` word ranges). Codegen
    /// emits a row loop longer than the replay buffer this way: the body
    /// appears once and the runner repeats it, so a fused body of any length
    /// costs one copy in the program. Boxed to keep `Op` in budget.
    Math(Box<TTRoleProgram>),
    /// The compute core's T2 program. See [`TTOp::Unpack`].
    Pack(Box<TTRoleProgram>),
    /// The reader's program on RISCV B: RV32IM words, emitted by codegen,
    /// ending in a return. The loop is a branch in the code; the address is
    /// computed from the loop at run time. Boxed to keep `Op` in budget.
    Reader(Box<TTRoleProgram>),
    /// The writer's program on RISCV NC: see [`TTOp::Reader`].
    Writer(Box<TTRoleProgram>),
    /// CB sync, producer side: open `n` back slots of `cb` for writing. Placed
    /// by `tt_sync_cbs`; effect-only, like [`TTOp::EndReader`].
    ReserveBack {
        /// Circular buffer.
        cb: OpId,
        /// Slots to open.
        n: u8,
    },
    /// CB sync, producer side: publish `n` written slots.
    PushBack {
        /// Circular buffer.
        cb: OpId,
        /// Slots to publish.
        n: u8,
    },
    /// CB sync, consumer side: block until `n` front slots hold data.
    WaitFront {
        /// Circular buffer.
        cb: OpId,
        /// Slots to wait for.
        n: u8,
    },
    /// CB sync, consumer side: release `n` consumed slots.
    PopFront {
        /// Circular buffer.
        cb: OpId,
        /// Slots to release.
        n: u8,
    },
    /// TT copy: DRAM<->CB traffic, CB->DRAM drain, and the CB->DST
    /// unpack. Both indices are lane-invariant bases (unrolls stripped
    /// at lowering); the size carries the transfer, never the index
    /// shape. A Register `dst` is the unpack destination; `dst_idx` is
    /// unused there. Effect-only like [`Op::Copy`]: a DCE root, never
    /// CSE'd.
    Copy {
        /// Source buffer (DRAM param or Circular storage).
        src: OpId,
        /// Source base index (unroll-free).
        src_idx: OpId,
        /// Destination buffer (Circular storage or DRAM param).
        dst: OpId,
        /// Destination base index (unroll-free).
        dst_idx: OpId,
        /// Transfer size in bytes.
        bytes: u32,
    },
    /// `UNPACR`: unpacker `unit` (0 = SrcA, 1 = SrcB) moves `count` datums of
    /// the tile image at `src` (a Circular storage) into its `Src` bank,
    /// starting at the face the preceding [`TTOp::Setadczw`] selected. The
    /// base address is `src`'s L1 placement, so the operand stays symbolic.
    /// Effect-only: a DCE root, never deduplicated.
    Unpacr {
        /// Source circular buffer (the tile image in L1).
        src: OpId,
        /// Unpacker: 0 = SrcA (SEC0), 1 = SrcB (SEC1).
        unit: u8,
        /// Datums to unpack (`count - 1` in the instruction's ADC).
        count: u32,
        /// `FlipSrc`: hand the bank to the Matrix Unit when the operand is
        /// complete (`Banks::unpack_a`/`unpack_b` set it; a partial fill does
        /// not).
        flip: bool,
    },
    /// `SETADCZW`: select face `face` of the source tile for unpacker `unit`.
    Setadczw {
        /// Unpacker: 0 = SrcA, 1 = SrcB.
        unit: u8,
        /// Face index within the tile image.
        face: u32,
    },
    /// `SETADCX`: the datum range `first..first + count` unpacker `unit`
    /// walks, set once per tile rather than before every unpack.
    Setadcx {
        /// Unpacker: 0 = SrcA, 1 = SrcB.
        unit: u8,
        /// First datum (a multiple of four).
        first: u32,
        /// Datums in the run.
        count: u32,
    },
    /// `SETRWC`: point the `Dst` accumulator at `dst`'s row. `Setrwc` is also
    /// where the operand rows and the fidelity phase are set; zyx only ever
    /// moves the accumulator, so the rest stays at its prelude value.
    Setrwc {
        /// Accumulator (Register) storage.
        dst: OpId,
    },
    /// `ZEROACC`: the Matrix Unit's accumulator clear. `mode` 3 is `CLR_ALL`
    /// (every `Dst` row) — the fused-kernel hazard the notes track.
    Zeroacc {
        /// Zero mode.
        mode: u8,
        /// Row count for the ranged modes.
        imm10: u32,
    },
    /// `MVMUL`: one Matrix Unit multiply of `SrcA` by `SrcB` into `Dst` row
    /// `dst_row` of the current `SETRWC` base, advancing by `addr_mod`
    /// (fidelity phase, half, group, fi — see `crate::codegen::tenstorrent::matmul::MATH_AM_*`).
    Mvmul {
        /// `Dst` row within the accumulator base.
        dst_row: u32,
        /// Address modifier.
        addr_mod: u8,
        /// Hand `SrcA` back after the multiply (`Banks::mvmul_release_a`).
        flip_a: bool,
        /// Hand `SrcB` back after the multiply (`Banks::mvmul_release_b`).
        flip_b: bool,
        /// `BroadcastSrcBRow`: every lane reads `SrcB` row 0 (row broadcast).
        broadcast_b: bool,
    },
    /// `SETC16`: one `ThreadConfig` field. This is how the matmul's address
    /// modifiers, fidelity phase, and `ALU_ACC_CTRL` bits reach the math
    /// thread; `field` is the metalium `thread::*` field id.
    Setc16 {
        /// `ThreadConfig` field address (`tt_isa::cfg::thread::*`).
        field: u32,
        /// Value to write.
        value: u16,
    },
    /// `SETC16`-family word write for the `Config` fields that are not
    /// `ThreadConfigField`s (`alu::*`, `thcon::*`): the whole word `addr`
    /// staged to `value` (`ConfigWords::seed`, then the `WRCFG` program).
    /// The caller computes the word, so the IR stays raw.
    Setcfg {
        /// `Config` word address (`field.addr32()`).
        addr: u32,
        /// The complete word value.
        value: u32,
    },
    /// `SEMPOST`: post `sem` (index `0..8`) once `role`'s unit has drained,
    /// like `tt_isa::sync::post_after`. `role` names the stream the words join
    /// (0 = T0 unpack, 1 = T1 math, 2 = T2 pack): a semaphore op sits between
    /// the two roles it hands work between, so the stream cannot be inferred
    /// from the ops around it.
    Post {
        /// Semaphore index.
        sem: u8,
        /// Stream: 0 = T0, 1 = T1, 2 = T2.
        role: u8,
    },
    /// `SEMWAIT` + `SEMGET`: take `sem` — wait for it, then zero it —
    /// holding the `before` blocks until it was posted (`sync::take`).
    Wait {
        /// Semaphore index.
        sem: u8,
        /// `tt_isa::backend::Before` mask.
        before: u8,
        /// Stream: 0 = T0, 1 = T1, 2 = T2.
        role: u8,
    },
    /// Semaphore initial state for this run. Not an instruction: `compile`
    /// folds it into the program's semaphore init list (the concurrent
    /// schedule's), which is why it carries the value the role protocol
    /// expects.
    Semset {
        /// Semaphore index, `0..8`.
        sem: u8,
        /// Value the semaphore starts at.
        value: u8,
    },
    /// Lowered elementwise SFPU op. `kind` is the metalium opcode
    /// (`crate::codegen::tenstorrent::kind` or `crate::codegen::tenstorrent::sfpu::ops::kind_sfpu`), so one
    /// variant covers the whole elementwise op surface: adding an op is a
    /// table entry in lowering, not a new variant or a new match arm.
    /// `a` is the first DST input, `b` the second (`OpId::NULL` for a
    /// unary op), and `slot` the DST result. Effect-only: a DCE root,
    /// pinned by LICM, never deduplicated.
    Sfpu {
        /// Metalium elementwise opcode.
        kind: u32,
        /// First (Register) input.
        a: OpId,
        /// Second (Register) input, or `OpId::NULL` for a unary op.
        b: OpId,
        /// Result (Register) storage.
        slot: OpId,
    },
}

/// Boxed payload of [`Op::Kernel`]: a custom kernel boundary's inputs,
/// output `(class, shape, dtype)` triples, owning program, and measured
/// timing. Boxed so `Op` keeps its 24-byte budget.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CustomKernel {
    pub inputs: Box<[OpId]>,
    pub outputs: Box<[(OpId, OpId, DType)]>,
    pub program_id: ProgramId,
    pub time: u64,
}

impl Op {
    /// The [`GPUOp`] payload if this is an [`Op::GPU`] descriptor op.
    /// Backends decode rendered kernels positionally with this (`if let`
    /// rather than a 37-arm match: every non-GPU variant is `None` by
    /// construction, and a future variant is `None` too).
    pub fn as_gpu(&self) -> Option<&GPUOp> {
        if let Op::GPU(g) = self { Some(g) } else { None }
    }

    /// Position of the variant in declaration order. Used to keep the manual
    /// `Ord` identical to the previously derived one (existing variants keep
    /// declaration order; the graph-only variants are appended last).
    fn disc(&self) -> u8 {
        match self {
            Op::Const(_) => 0,
            Op::Param { .. } => 1,
            Op::Cast { .. } => 2,
            Op::Bitcast { .. } => 3,
            Op::Unary { .. } => 4,
            Op::Binary { .. } => 5,
            Op::Stack { .. } => 6,
            Op::Storage { .. } => 7,
            Op::Store { .. } => 8,
            Op::Load { .. } => 9,
            Op::Copy { .. } => 13,
            Op::Range { .. } => 10,
            Op::Loop { .. } => 11,
            Op::EndLoop => 12,
            Op::Index { .. } => 16,
            Op::Barrier => 17,
            Op::Wmma { .. } => 18,
            Op::TT(_) => 19,
            Op::Source { .. } => 20,
            Op::Reduce { .. } => 25,
            Op::After { .. } => 26,
            Op::ToDevice { .. } => 27,
            Op::Contiguous { .. } => 28,
            Op::Program { .. } => 29,
            Op::Kernel(_) => 30,
            Op::Reshape { .. } => 31,
            Op::Expand { .. } => 32,
            Op::Permute { .. } => 33,
            Op::Flip { .. } => 34,
            Op::Pad { .. } => 35,
            Op::Narrow { .. } => 36,
            Op::GPU(_) => 37,
            Op::Spirv(_) => 38,
            Op::PTX(_) => 39,
            // Appended past every existing discriminant: inserting an
            // in-declaration-order number would reorder existing variants.
            Op::Dim { .. } => 41,
            Op::Select { .. } => 42,
            Op::Detach { .. } => 43,
            Op::Placement { .. } => 44,
            Op::Tensor { .. } => 45,
            Op::Variable(_) => 46,
        }
    }
}

impl PartialEq for Op {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Op::Const(a), Op::Const(b)) => a == b,
            (Op::Variable(a), Op::Variable(b)) => a == b,
            (
                Op::Param { dtype: ad, kind: ak, shape: as_, id: ac, bounds: ab },
                Op::Param { dtype: bd, kind: bk, shape: bs, id: bc, bounds: bb },
            ) => ad == bd && ak == bk && as_ == bs && ac == bc && ab == bb,
            (Op::Cast { x: a, dtype: ad }, Op::Cast { x: b, dtype: bd }) => a == b && ad == bd,
            (Op::Bitcast { x: a, dtype: ad }, Op::Bitcast { x: b, dtype: bd }) => a == b && ad == bd,
            (Op::Unary { x: a, uop: au }, Op::Unary { x: b, uop: bu }) => a == b && au == bu,
            (Op::Binary { x: a, y: ay, bop: ab }, Op::Binary { x: b, y: by, bop: bb }) => a == b && ay == by && ab == bb,
            (Op::Select { cond: a, if_true: at, if_false: af }, Op::Select { cond: b, if_true: bt, if_false: bf }) => {
                a == b && at == bt && af == bf
            }
            (Op::Stack { ops: a }, Op::Stack { ops: b }) => a == b,
            (Op::Storage { dtype: ad, scope: as_, len: al, id: ai }, Op::Storage { dtype: bd, scope: bs, len: bl, id: bi }) => {
                ad == bd && as_ == bs && al == bl && ai == bi
            }
            (Op::Store { dst: ad, dst_idx: adi, src: as_, .. }, Op::Store { dst: bd, dst_idx: bdi, src: bs, .. }) => {
                ad == bd && adi == bdi && as_ == bs
            }
            (Op::Load { src: a, src_idx: ai, .. }, Op::Load { src: b, src_idx: bi, .. }) => a == b && ai == bi,
            (
                Op::Copy { src: as_, src_idx: asi, dst: ad, dst_idx: adi, .. },
                Op::Copy { src: bs, src_idx: bsi, dst: bd, dst_idx: bdi, .. },
            ) => as_ == bs && asi == bsi && ad == bd && adi == bdi,
            (Op::Range { axis: aa, kind: ak }, Op::Range { axis: ba, kind: bk }) => aa == ba && ak == bk,
            (Op::Loop { len: a }, Op::Loop { len: b }) => a == b,
            (Op::EndLoop, Op::EndLoop) => true,
            (Op::Index { vec: a, idx: ai }, Op::Index { vec: b, idx: bi }) => a == b && ai == bi,
            (Op::Barrier, Op::Barrier) => true,
            (
                Op::Wmma { dims: ad, layout: al, dtype: at, a, b: ab, c: ac },
                Op::Wmma { dims: bd, layout: bl, dtype: bt, a: ba, b: bb, c: bc },
            ) => ad == bd && al == bl && at == bt && a == ba && ab == bb && ac == bc,
            (Op::TT(a), Op::TT(b)) => a == b,
            (Op::GPU(a), Op::GPU(b)) => a == b,
            (Op::Spirv(a), Op::Spirv(b)) => a == b,
            (Op::PTX(a), Op::PTX(b)) => a == b,
            (Op::Reduce { x: a, rop: ar, reduce_axis: aa }, Op::Reduce { x: b, rop: br, reduce_axis: ba }) => {
                a == b && ar == br && aa == ba
            }
            // Graph-only ops mirror the former `Node` equality: `After` never
            // merges; `time` is ignored on the boundary ops.
            (Op::After { .. }, Op::After { .. }) => false,
            (Op::ToDevice { x: a, device: ad, .. }, Op::ToDevice { x: b, device: bd, .. }) => a == b && ad == bd,
            (Op::Contiguous { x: a }, Op::Contiguous { x: b }) => a == b,
            (Op::Detach { x: a }, Op::Detach { x: b }) => a == b,
            (Op::Program { inputs: ai, outputs: ao, info: a }, Op::Program { inputs: bi, outputs: bo, info: b }) => {
                ai == bi && ao == bo && a.0 == b.0
            }
            (Op::Kernel(_), Op::Kernel(_)) => false,
            (Op::Reshape { x: a, shape: as_ }, Op::Reshape { x: b, shape: bs }) => a == b && as_ == bs,
            (Op::Expand { x: a, shape: as_ }, Op::Expand { x: b, shape: bs }) => a == b && as_ == bs,
            (Op::Permute { x: a, axes: aa }, Op::Permute { x: b, axes: ba }) => a == b && aa.as_slice() == ba.as_slice(),
            (Op::Flip { x: a, axes: aa }, Op::Flip { x: b, axes: ba }) => a == b && aa.as_slice() == ba.as_slice(),
            (Op::Pad { x: a, axis: aa, lp: al, len: alen }, Op::Pad { x: b, axis: ba, lp: bl, len: blen }) => {
                a == b && aa == ba && al == bl && alen == blen
            }
            (Op::Narrow { x: a, axis: aa, start: as_, len: al }, Op::Narrow { x: b, axis: ba, start: bs, len: bl }) => {
                a == b && aa == ba && as_ == bs && al == bl
            }
            (Op::Dim { axis: aa, len: al }, Op::Dim { axis: ba, len: bl }) => aa == ba && al == bl,
            (Op::Placement { data: ad, dtype: at, shape: as_ }, Op::Placement { data: bd, dtype: bt, shape: bs }) => {
                Arc::ptr_eq(ad, bd) && at == bt && as_ == bs
            }
            (Op::Tensor { op: ao, graph: ag }, Op::Tensor { op: bo, graph: bg }) => ao == bo && ag == bg,
            // Different variants are never equal (Hash carries no
            // discriminant, so cross-variant collisions land here).
            _ => false,
        }
    }
}

impl Eq for Op {}

impl Hash for Op {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.disc().hash(state);
        match self {
            Op::Const(c) | Op::Variable(c) => c.hash(state),
            // `id` is included: it is canonicalized to head-order
            // ordinals before any cache lookup, so structurally
            // identical kernels hash identically and share programs.
            // `Eq` compares it too, which gives CSE same-id dedup.
            Op::Param { dtype, kind, shape, id, bounds } => {
                dtype.hash(state);
                kind.hash(state);
                shape.hash(state);
                id.hash(state);
                bounds.hash(state);
            }
            Op::Cast { x, dtype } => {
                x.hash(state);
                dtype.hash(state);
            }
            Op::Bitcast { x, dtype } => {
                x.hash(state);
                dtype.hash(state);
            }
            Op::Unary { x, uop } => {
                x.hash(state);
                uop.hash(state);
            }
            Op::Binary { x, y, bop } => {
                x.hash(state);
                y.hash(state);
                bop.hash(state);
            }
            Op::Select { cond, if_true, if_false } => {
                cond.hash(state);
                if_true.hash(state);
                if_false.hash(state);
            }
            Op::Stack { ops } => ops.hash(state),
            Op::Storage { dtype, scope, len, id } => {
                dtype.hash(state);
                scope.hash(state);
                len.hash(state);
                // `id` is `0` until the allocator runs, so hashing it keeps
                // the pre-allocation identity ("a request of this shape") and
                // separates two registers after allocation.
                id.hash(state);
            }
            Op::Store { dst, dst_idx, src } => {
                dst.hash(state);
                dst_idx.hash(state);
                src.hash(state);
            }
            Op::Load { src, src_idx } => {
                src.hash(state);
                src_idx.hash(state);
            }
            Op::Copy { src, src_idx, dst, dst_idx } => {
                src.hash(state);
                src_idx.hash(state);
                dst.hash(state);
                dst_idx.hash(state);
            }
            Op::Range { axis, kind } => {
                axis.hash(state);
                kind.hash(state);
            }
            Op::Loop { len } => len.hash(state),
            Op::EndLoop | Op::Barrier => {}
            Op::Index { vec, idx } => {
                vec.hash(state);
                idx.hash(state);
            }
            Op::Wmma { dims, layout, dtype, a, b, c } => {
                dims.hash(state);
                layout.hash(state);
                dtype.hash(state);
                a.hash(state);
                b.hash(state);
                c.hash(state);
            }
            Op::TT(t) => t.hash(state),
            Op::GPU(g) => g.hash(state),
            Op::Spirv(s) => s.hash(state),
            Op::PTX(p) => p.hash(state),
            Op::Reduce { x, rop, reduce_axis } => {
                x.hash(state);
                rop.hash(state);
                reduce_axis.hash(state);
            }
            Op::After { x, dep } => {
                x.hash(state);
                dep.hash(state);
            }
            Op::ToDevice { x, device, .. } => {
                x.hash(state);
                device.hash(state);
            }
            Op::Placement { data, dtype, shape } => {
                (Arc::as_ptr(data) as usize).hash(state);
                dtype.hash(state);
                shape.hash(state);
            }
            Op::Tensor { op, graph } => {
                op.hash(state);
                graph.hash(state);
            }
            Op::Contiguous { x } => x.hash(state),
            Op::Detach { x } => x.hash(state),
            Op::Dim { axis, len } => {
                axis.hash(state);
                len.hash(state);
            }
            Op::Program { inputs, outputs, info } => {
                inputs.hash(state);
                outputs.hash(state);
                info.0.hash(state);
            }
            Op::Kernel(c) => {
                c.inputs.hash(state);
                c.outputs.hash(state);
                c.program_id.hash(state);
            }
            Op::Reshape { x, shape } => {
                x.hash(state);
                shape.hash(state);
            }
            Op::Expand { x, shape } => {
                x.hash(state);
                shape.hash(state);
            }
            Op::Permute { x, axes } => {
                x.hash(state);
                axes.as_slice().hash(state);
            }
            Op::Flip { x, axes } => {
                x.hash(state);
                axes.as_slice().hash(state);
            }
            Op::Pad { x, axis, lp, len } => {
                x.hash(state);
                axis.hash(state);
                lp.hash(state);
                len.hash(state);
            }
            Op::Narrow { x, axis, start, len } => {
                x.hash(state);
                axis.hash(state);
                start.hash(state);
                len.hash(state);
            }
            Op::Source(src) => {
                src.hash(state);
            }
        }
    }
}

impl PartialOrd for Op {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Op {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (Op::Const(a), Op::Const(b)) => a.cmp(b),
            (Op::Variable(a), Op::Variable(b)) => a.cmp(b),
            (
                Op::Param { dtype: ad, kind: ak, shape: as_, id: ac, bounds: ab },
                Op::Param { dtype: bd, kind: bk, shape: bs, id: bc, bounds: bb },
            ) => (ad, ak, as_, ac, ab).cmp(&(bd, bk, bs, bc, bb)),
            (Op::Cast { x: a, dtype: ad }, Op::Cast { x: b, dtype: bd }) => (a, ad).cmp(&(b, bd)),
            (Op::Bitcast { x: a, dtype: ad }, Op::Bitcast { x: b, dtype: bd }) => (a, ad).cmp(&(b, bd)),
            (Op::Unary { x: a, uop: au }, Op::Unary { x: b, uop: bu }) => (a, au).cmp(&(b, bu)),
            (Op::Binary { x: a, y: ay, bop: ab }, Op::Binary { x: b, y: by, bop: bb }) => (a, ay, ab).cmp(&(b, by, bb)),
            (Op::Select { cond: a, if_true: at, if_false: af }, Op::Select { cond: b, if_true: bt, if_false: bf }) => {
                (a, at, af).cmp(&(b, bt, bf))
            }
            (Op::Stack { ops: a }, Op::Stack { ops: b }) => a.cmp(b),
            (Op::Storage { dtype: ad, scope: as_, len: al, id: ai }, Op::Storage { dtype: bd, scope: bs, len: bl, id: bi }) => {
                (ad, as_, al, ai).cmp(&(bd, bs, bl, bi))
            }
            (Op::Store { dst: ad, dst_idx: adi, src: as_ }, Op::Store { dst: bd, dst_idx: bdi, src: bs }) => {
                (ad, adi, as_).cmp(&(bd, bdi, bs))
            }
            (Op::Load { src: a, src_idx: ai }, Op::Load { src: b, src_idx: bi }) => (a, ai).cmp(&(b, bi)),
            (
                Op::Copy { src: as_, src_idx: asi, dst: ad, dst_idx: adi },
                Op::Copy { src: bs, src_idx: bsi, dst: bd, dst_idx: bdi },
            ) => (as_, asi, ad, adi).cmp(&(bs, bsi, bd, bdi)),
            (Op::Range { axis: aa, kind: ak }, Op::Range { axis: ba, kind: bk }) => (aa, ak).cmp(&(ba, bk)),
            (Op::Loop { len: a }, Op::Loop { len: b }) => a.cmp(b),
            (Op::EndLoop, Op::EndLoop) | (Op::Barrier, Op::Barrier) => std::cmp::Ordering::Equal,
            (Op::Index { vec: a, idx: ai }, Op::Index { vec: b, idx: bi }) => (a, ai).cmp(&(b, bi)),
            (
                Op::Wmma { dims: ad, layout: al, dtype: at, a, b: ab, c: ac },
                Op::Wmma { dims: bd, layout: bl, dtype: bt, a: ba, b: bb, c: bc },
            ) => (ad, al, at, a, ab, ac).cmp(&(bd, bl, bt, ba, bb, bc)),
            (Op::TT(a), Op::TT(b)) => a.cmp(b),
            (Op::Reduce { x: a, rop: ar, reduce_axis: aa }, Op::Reduce { x: b, rop: br, reduce_axis: ba }) => {
                (a, ar, aa).cmp(&(b, br, ba))
            }
            // `Ord` ignores exactly what `Eq` ignores, so `Eq`-equal values
            // always compare `Equal`. `After`/`Custom` never compare equal,
            // so any two same-discriminant values order `Equal`.
            (Op::After { .. }, Op::After { .. }) => std::cmp::Ordering::Equal,
            (Op::ToDevice { x: a, device: ad, .. }, Op::ToDevice { x: b, device: bd, .. }) => (a, ad).cmp(&(b, bd)),
            (Op::Contiguous { x: a }, Op::Contiguous { x: b }) => a.cmp(b),
            (Op::Detach { x: a }, Op::Detach { x: b }) => a.cmp(b),
            (Op::Program { inputs: ai, outputs: ao, info: a }, Op::Program { inputs: bi, outputs: bo, info: b }) => {
                (ai, ao, a.0).cmp(&(bi, bo, b.0))
            }
            (Op::Kernel(_), Op::Kernel(_)) => std::cmp::Ordering::Equal,
            (Op::Reshape { x: a, shape: as_ }, Op::Reshape { x: b, shape: bs }) => (a, as_).cmp(&(b, bs)),
            (Op::Expand { x: a, shape: as_ }, Op::Expand { x: b, shape: bs }) => (a, as_).cmp(&(b, bs)),
            (Op::Permute { x: a, axes: aa }, Op::Permute { x: b, axes: ba }) => (a, aa.as_slice()).cmp(&(b, ba.as_slice())),
            (Op::Flip { x: a, axes: aa }, Op::Flip { x: b, axes: ba }) => (a, aa.as_slice()).cmp(&(b, ba.as_slice())),
            (Op::Pad { x: a, axis: aa, lp: al, len: alen }, Op::Pad { x: b, axis: ba, lp: bl, len: blen }) => {
                (a, aa, al, alen).cmp(&(b, ba, bl, blen))
            }
            (Op::Narrow { x: a, axis: aa, start: as_, len: al }, Op::Narrow { x: b, axis: ba, start: bs, len: bl }) => {
                (a, aa, as_, al).cmp(&(b, ba, bs, bl))
            }
            (Op::Placement { data: ad, dtype: at, shape: as_ }, Op::Placement { data: bd, dtype: bt, shape: bs }) => {
                (Arc::as_ptr(ad) as usize, at, as_).cmp(&(Arc::as_ptr(bd) as usize, bt, bs))
            }
            (Op::Tensor { op: ao, graph: ag }, Op::Tensor { op: bo, graph: bg }) => (ao, ag).cmp(&(bo, bg)),
            // Only different-variant pairs reach here: order by discriminant.
            (a, b) => a.disc().cmp(&b.disc()),
        }
    }
}

/// Which dimension a tile reduce collapses within each 32x32
/// tile (broadcast replication is [`Op::Expand`] now).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum TileDim {
    /// Reduce over rows: one value per row, carried in the result
    /// tile's first column.
    Row,
    /// Reduce over columns: one value per column, carried in the
    /// result tile's first row.
    Col,
    /// Whole tile to/from a single scalar.
    Scalar,
}

/// Scope of index. Index is like loop, but purely parallel acess
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum RangeKind {
    /// Group scope. Represents blocks in cuda, cores in CPU and tenstorrent.
    Group(OpId),
    /// Local scope. Represents cuda threads. Local axis 0 is the hardware
    /// warp (consecutive thread ids within a warp): its length is
    /// `DeviceInfo::warp_size` whenever lane semantics are used. There is no
    /// separate warp kind — the lane id is the axis-0 local value.
    Local(u32),
}

impl std::fmt::Display for RangeKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RangeKind::Group(x) => f.write_fmt(format_args!("group_r{x}")),
            RangeKind::Local(x) => f.write_fmt(format_args!("local_{x}")),
        }
    }
}

/// Unary operations for element-wise kernel transformations.
///
/// These operations are applied to a single input tensor.
///
/// # Variants
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Clone, Copy, Hash, SerBin, DeBin)]
pub enum UOp {
    /// Negation: -x
    Neg,
    /// Logical NOT: !x
    Not,
    /// Bitwise NOT: ~x
    BitNot,
    /// Exponential with base 2: 2^x
    Exp2,
    /// Logarithm with base 2: log2(x)
    Log2,
    /// Reciprocal: 1/x
    Reciprocal,
    /// Square root: sqrt(x)
    Sqrt,
    /// Reciprocal square root: 1/sqrt(x)
    Rsqrt,
    /// Sine: sin(x)
    Sin,
    /// Cosine: cos(x)
    Cos,
    /// Floor: floor(x)
    Floor,
    /// Truncate toward zero: trunc(x)
    Trunc,
    /// Absolute value: |x|
    Abs,
    /// Round to nearest integer, ties to even: `rint(x)` (PTX `cvt.rni`)
    RoundNEven,
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Clone, Copy, Hash, SerBin, DeBin)]
/// Binary operations for element-wise or reduction kernel operations.
///
/// These operations take two input tensors and produce an output.
///
/// # Variants
pub enum BOp {
    /// Addition: x + y
    Add,
    /// Subtraction: x - y
    Sub,
    /// Multiplication: x * y
    Mul,
    /// Division: x / y
    Div,
    /// Power: x^y
    Pow,
    /// Modulo: x % y
    Mod,
    /// Compare less than: x < y
    Cmplt,
    /// Compare greater than: x > y
    Cmpgt,
    /// Compare greater than or equal: x >= y
    Cmpge,
    /// Compare less than or equal: x <= y
    Cmple,
    /// Maximum: max(x, y)
    Max,
    /// Bitwise OR: x | y
    Or,
    /// Bitwise AND: x & y
    And,
    /// Bitwise XOR: x ^ y
    BitXor,
    /// Bitwise OR: x | y
    BitOr,
    /// Bitwise AND: x & y
    BitAnd,
    /// Left shift: x << y
    BitShiftLeft,
    /// Right shift: x >> y
    BitShiftRight,
    /// Not equal: x != y
    NotEq,
    /// Equal: x == y
    Eq,
}

impl BOp {
    /// Returns true if the binary operation is associative:
    /// `(a op b) op c == a op (b op c)`.
    pub const fn is_associative(self) -> bool {
        use BOp::{Add, And, BitAnd, BitOr, BitShiftLeft, BitShiftRight, BitXor, Max, Mul, Or};
        matches!(self, Add | Mul | And | Or | BitXor | BitAnd | BitOr | BitShiftLeft | BitShiftRight | Max)
    }

    /// Returns true if the binary operation is commutative:
    /// `a op b == b op a`.
    pub const fn is_commutative(self) -> bool {
        use BOp::{Add, And, BitAnd, BitOr, BitXor, Max, Mul, Or};
        matches!(self, Add | Mul | And | Or | BitXor | BitAnd | BitOr | Max)
    }

    /// Returns true if the operation produces a boolean result.
    pub const fn returns_bool(self) -> bool {
        use BOp::{And, Cmpge, Cmpgt, Cmple, Cmplt, Eq, NotEq, Or};
        matches!(self, Cmpgt | Cmpge | Cmple | Cmplt | NotEq | Eq | And | Or)
    }
}

/// Matrix multiply dimensions for tensor core operations.
///
/// Represents the shape (m, n, k) for matrix multiplication.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum MMADims {
    /// 8x8 with k=16
    m8n8k16,
    /// 16x8 with k=8
    m16n8k8,
    /// 16x8 with k=16
    m16n8k16,
    /// 32x8 with k=16 (int8)
    m32n8k16,
    /// 8x32 with k=16 (int8)
    m8n32k16,
    /// 8x8 with k=32 (int4)
    m8n8k32,
    /// 8x8 with k=128 (b1)
    m8n8k128,
}

impl MMADims {
    /// Decompose MMAD dimensions into m, n, k components.
    pub const fn decompose_mnk(self) -> (u64, u64, u64) {
        match self {
            MMADims::m8n8k16 => (8, 8, 16),
            MMADims::m16n8k8 => (16, 8, 8),
            MMADims::m16n8k16 => (16, 8, 16),
            MMADims::m32n8k16 => (32, 8, 16),
            MMADims::m8n32k16 => (8, 32, 16),
            MMADims::m8n8k32 => (8, 8, 32),
            MMADims::m8n8k128 => (8, 8, 128),
        }
    }
}

/// Memory layout for tensor core matrix operands.
///
/// Describes how matrix data is stored in memory.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum MMALayout {
    /// Row-major for A, column-major for B — the only layout `mma.sync` accepts
    row_col,
}

/// Data type for matrix multiply operations.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum MMADType {
    /// FP16 input with FP32 accumulator
    f16_f16_f16_f32,
    /// FP16 input with FP16 accumulator
    f16_f16_f16_f16,
    /// 8 bit signed integer input with 32 bit signed integer accumulator
    s8_s8_s32_s32,
    /// 4 bit signed integer input with 32 bit signed integer accumulator
    s4_s4_s32_s32,
    /// 1 bit input with 32 bit signed integer accumulator, XOR + popc reduction
    b1_b1_s32_xor_popc,
    /// 1 bit input with 32 bit signed integer accumulator, AND + popc reduction
    b1_b1_s32_and_popc,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub struct OpLinked {
    pub prev: OpId,
    pub next: OpId, // Use Vec<OpId> instead for egraph
    pub op: Op,
}

const _: () = assert!(core::mem::size_of::<Op>() == 24);
const _: () = assert!(core::mem::size_of::<OpLinked>() == 32);

/// Operation ID for kernel operations.
///
/// This is a unique identifier for each operation in the kernel IR.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub struct OpId(pub(crate) u32);

impl OpId {
    /// NULL
    pub const NULL: Self = Self(u32::MAX);

    /// Check if this OpId is null.
    pub const fn is_null(self) -> bool {
        self.0 == u32::MAX
    }
}

impl std::fmt::Display for OpId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.0, f)
    }
}

impl From<usize> for OpId {
    fn from(value: usize) -> Self {
        OpId(value as u32)
    }
}

impl From<OpId> for usize {
    fn from(value: OpId) -> usize {
        value.0 as usize
    }
}

impl SlabId for OpId {
    const ZERO: Self = Self(0);
    const NULL: Self = Self(u32::MAX);

    fn inc(&mut self) {
        self.0 += 1;
    }
}

/// Non-allocating iterator over an op's param slots: the op and the index of
/// the next slot, nothing else.
pub(crate) struct Params<'a> {
    op: &'a Op,
    idx: usize,
}

impl Iterator for Params<'_> {
    type Item = OpId;

    fn next(&mut self) -> Option<OpId> {
        let param = self.op.param_at(self.idx)?;
        self.idx += 1;
        Some(param)
    }
}

/// Mutable counterpart of [`Params`].
/// Mutable counterpart of [`Params`], allocation-free by being an enum over
/// the fixed-shape standard iterators: each arm splits the `&mut Op` once
/// into disjoint fields, so no slot is ever borrowable twice.
pub(crate) enum ParamsMut<'a> {
    Empty,
    One(OnceMut<'a>),
    Two(TwoMut<'a>),
    Three(ThreeMut<'a>),
    Four(FourMut<'a>),
    Slice(std::slice::IterMut<'a, OpId>),
}

pub(crate) type OnceMut<'a> = std::iter::Once<&'a mut OpId>;
pub(crate) type TwoMut<'a> = std::iter::Chain<OnceMut<'a>, OnceMut<'a>>;
pub(crate) type ThreeMut<'a> = std::iter::Chain<TwoMut<'a>, OnceMut<'a>>;
pub(crate) type FourMut<'a> = std::iter::Chain<ThreeMut<'a>, OnceMut<'a>>;

impl<'a> Iterator for ParamsMut<'a> {
    type Item = &'a mut OpId;

    fn next(&mut self) -> Option<&'a mut OpId> {
        match self {
            ParamsMut::Empty => None,
            ParamsMut::One(it) => it.next(),
            ParamsMut::Two(it) => it.next(),
            ParamsMut::Three(it) => it.next(),
            ParamsMut::Four(it) => it.next(),
            ParamsMut::Slice(it) => it.next(),
        }
    }
}

impl Op {
    /// Non-allocating iterator over an op's param slots.
    ///
    /// It holds only the op and the current index; [`Op::param_at`] resolves
    /// the slot. The previous form built a `Vec<OpId>` per op, so every
    /// full-kernel walk — and `remap`, which walks the kernel — paid an
    /// allocator round-trip per op, which the profile showed as ~15% of a
    /// prefill tune in malloc/free.
    pub(crate) fn parameters(&self) -> Params<'_> {
        Params { op: self, idx: 0 }
    }

    /// Mutable counterpart of [`Op::parameters`].
    pub(crate) fn parameters_mut(&mut self) -> ParamsMut<'_> {
        match self {
            Op::Const { .. }
            | Op::Variable(_)
            | Op::Storage { .. }
            | Op::EndLoop
            | Op::Barrier
            | Op::Source(_)
            | Op::Spirv(_)
            | Op::Kernel(_)
            | Op::Program { .. } => ParamsMut::Empty,
            Op::Dim { len, .. } => ParamsMut::One(std::iter::once(len)),
            Op::Placement { shape, .. } => ParamsMut::One(std::iter::once(shape)),
            Op::Tensor { .. } => ParamsMut::Empty,
            Op::GPU(g) => match g.as_mut() {
                GPUOp::LocalWorkSize(_) | GPUOp::Grid(_) | GPUOp::Params(_) | GPUOp::SubgroupSync => ParamsMut::Empty,
                GPUOp::Shuffle { value, lane } => ParamsMut::Two(std::iter::once(value).chain(std::iter::once(lane))),
                GPUOp::ShuffleXor { value, mask } => ParamsMut::Two(std::iter::once(value).chain(std::iter::once(mask))),
            },
            Op::Param { shape, .. } => {
                // Shape is null after linearize
                if shape.is_null() {
                    ParamsMut::Empty
                } else {
                    ParamsMut::One(std::iter::once(shape))
                }
            }
            Op::Range { kind, .. } => match kind {
                RangeKind::Group(len) => ParamsMut::One(std::iter::once(len)),
                RangeKind::Local(_) => ParamsMut::Empty,
            },
            Op::Loop { len, .. } => ParamsMut::One(std::iter::once(len)),
            Op::Reshape { x, shape, .. } | Op::Expand { x, shape } => {
                if shape.is_null() {
                    ParamsMut::One(std::iter::once(x))
                } else {
                    ParamsMut::Two(std::iter::once(x).chain(std::iter::once(shape)))
                }
            }
            Op::Permute { x, .. } | Op::Flip { x, .. } => ParamsMut::One(std::iter::once(x)),
            Op::Pad { x, lp, len, .. } => {
                ParamsMut::Three(std::iter::once(x).chain(std::iter::once(lp)).chain(std::iter::once(len)))
            }
            Op::Narrow { x, start, len, .. } => {
                ParamsMut::Three(std::iter::once(x).chain(std::iter::once(start)).chain(std::iter::once(len)))
            }
            Op::Reduce { x, reduce_axis, .. } => ParamsMut::Two(std::iter::once(x).chain(std::iter::once(reduce_axis))),
            Op::Store { dst, dst_idx, src } => {
                if dst_idx.is_null() {
                    ParamsMut::Two(std::iter::once(dst).chain(std::iter::once(src)))
                } else {
                    ParamsMut::Three(std::iter::once(dst).chain(std::iter::once(dst_idx)).chain(std::iter::once(src)))
                }
            }
            Op::Copy { src, src_idx, dst, dst_idx } => ParamsMut::Four(
                std::iter::once(src).chain(std::iter::once(src_idx)).chain(std::iter::once(dst)).chain(std::iter::once(dst_idx)),
            ),
            Op::Cast { x, .. } | Op::Bitcast { x, .. } | Op::Unary { x, .. } => ParamsMut::One(std::iter::once(x)),
            Op::Binary { x, y, .. } => ParamsMut::Two(std::iter::once(x).chain(std::iter::once(y))),
            Op::Select { cond, if_true, if_false } => {
                ParamsMut::Three(std::iter::once(cond).chain(std::iter::once(if_true)).chain(std::iter::once(if_false)))
            }
            Op::Load { src, src_idx } => ParamsMut::Two(std::iter::once(src).chain(std::iter::once(src_idx))),
            Op::Stack { ops } => ParamsMut::Slice(ops.iter_mut()),
            Op::Index { vec, .. } => ParamsMut::One(std::iter::once(vec)),
            Op::Wmma { a, b, c, .. } => ParamsMut::Three(std::iter::once(a).chain(std::iter::once(b)).chain(std::iter::once(c))),
            Op::After { x, dep } => ParamsMut::Two(std::iter::once(x).chain(std::iter::once(dep))),
            Op::ToDevice { x, .. } | Op::Contiguous { x } | Op::Detach { x } => ParamsMut::One(std::iter::once(x)),
            Op::TT(TTOp::Copy { src, src_idx, dst, dst_idx, .. }) => ParamsMut::Four(
                std::iter::once(src).chain(std::iter::once(src_idx)).chain(std::iter::once(dst)).chain(std::iter::once(dst_idx)),
            ),
            Op::TT(TTOp::Unpacr { src, .. }) => ParamsMut::One(std::iter::once(src)),
            Op::TT(TTOp::ReserveBack { cb, .. })
            | Op::TT(TTOp::PushBack { cb, .. })
            | Op::TT(TTOp::WaitFront { cb, .. })
            | Op::TT(TTOp::PopFront { cb, .. }) => ParamsMut::One(std::iter::once(cb)),
            Op::TT(TTOp::Setrwc { dst }) => ParamsMut::One(std::iter::once(dst)),
            Op::TT(TTOp::SfpLoad(load)) => ParamsMut::One(std::iter::once(&mut load.slot)),
            Op::TT(TTOp::SfpStore(store)) => ParamsMut::One(std::iter::once(&mut store.slot)),
            Op::TT(TTOp::Sfpu { a, b, slot, .. }) => {
                if b.is_null() {
                    ParamsMut::Two(std::iter::once(a).chain(std::iter::once(slot)))
                } else {
                    ParamsMut::Three(std::iter::once(a).chain(std::iter::once(b)).chain(std::iter::once(slot)))
                }
            }
            Op::PTX(p) => match p.as_mut() {
                PTXOp::Bytes(_) => ParamsMut::Empty,
                PTXOp::VLdMatrix { src, addr, .. } => ParamsMut::Two(std::iter::once(src).chain(std::iter::once(addr))),
                PTXOp::CvtRni { x, .. } => ParamsMut::One(std::iter::once(x)),
                PTXOp::Prmt { a, b, c } => {
                    ParamsMut::Three(std::iter::once(a).chain(std::iter::once(b)).chain(std::iter::once(c)))
                }
                PTXOp::Dp4a { a, b, c } => {
                    ParamsMut::Three(std::iter::once(a).chain(std::iter::once(b)).chain(std::iter::once(c)))
                }
                // The hardware form names an address, not a storage; the
                // shared accesses name the storage and the address.
                PTXOp::LdMatrix { addr, .. } | PTXOp::CvtaShared { addr } | PTXOp::SharedBase { buf: addr } => {
                    ParamsMut::One(std::iter::once(addr))
                }
                PTXOp::LdShared { buf, addr } => ParamsMut::Two(std::iter::once(buf).chain(std::iter::once(addr))),
                PTXOp::StShared { buf, addr, src } => {
                    ParamsMut::Three(std::iter::once(buf).chain(std::iter::once(addr)).chain(std::iter::once(src)))
                }
            },
            Op::TT(TTOp::EndReader)
            | Op::TT(TTOp::EndCompute)
            | Op::TT(TTOp::TensixGrid(_))
            | Op::TT(TTOp::Unpack(_))
            | Op::TT(TTOp::Math(_))
            | Op::TT(TTOp::Pack(_))
            | Op::TT(TTOp::Reader(_))
            | Op::TT(TTOp::Writer(_))
            | Op::TT(TTOp::Setadczw { .. })
            | Op::TT(TTOp::Setadcx { .. })
            | Op::TT(TTOp::Zeroacc { .. })
            | Op::TT(TTOp::Mvmul { .. })
            | Op::TT(TTOp::Setc16 { .. })
            | Op::TT(TTOp::Setcfg { .. })
            | Op::TT(TTOp::Post { .. })
            | Op::TT(TTOp::Wait { .. })
            | Op::TT(TTOp::WaitBelowMax { .. })
            | Op::TT(TTOp::DmRead(_))
            | Op::TT(TTOp::DmWrite(_))
            | Op::TT(TTOp::DmReadTransposed(_))
            | Op::TT(TTOp::DmReadBroadcastCol(_))
            | Op::TT(TTOp::DmFill(_))
            | Op::TT(TTOp::DmCopyWords(_))
            | Op::TT(TTOp::DmIndexPick(_))
            | Op::TT(TTOp::DmKernel(_))
            | Op::TT(TTOp::DmWait)
            | Op::TT(TTOp::SfpConst(_))
            | Op::TT(TTOp::Sfp(_))
            | Op::TT(TTOp::Replay { .. })
            | Op::TT(TTOp::Semset { .. }) => ParamsMut::Empty,
        }
    }

    /// The `i`-th param slot, or `None` past the end.
    ///
    /// Null slots are not exposed (a `Param`'s shape after linearize, a
    /// `Store`'s index for a whole-view store), exactly as the allocated-list
    /// version skipped them.
    #[allow(clippy::match_same_arms)]
    fn param_at(&self, i: usize) -> Option<OpId> {
        match self {
            Op::Const { .. }
            | Op::Variable(_)
            | Op::Storage { .. }
            | Op::EndLoop
            | Op::Barrier
            | Op::Source(_)
            | Op::Spirv(_)
            | Op::Kernel(_)
            | Op::Program { .. } => None,
            Op::Dim { len, .. } => [*len].get(i).copied(),
            Op::Placement { shape, .. } => [*shape].get(i).copied(),
            Op::Tensor { .. } => None,
            Op::GPU(g) => match g.as_ref() {
                GPUOp::LocalWorkSize(_) | GPUOp::Grid(_) | GPUOp::Params(_) | GPUOp::SubgroupSync => None,
                GPUOp::Shuffle { value, lane } => [*value, *lane].get(i).copied(),
                GPUOp::ShuffleXor { value, mask } => [*value, *mask].get(i).copied(),
            },
            Op::Param { shape, .. } => {
                // Shape is null after linearize
                if shape.is_null() { None } else { [*shape].get(i).copied() }
            }
            Op::Range { kind, .. } => match kind {
                RangeKind::Group(len) => [*len].get(i).copied(),
                RangeKind::Local(_) => None,
            },
            Op::Loop { len, .. } => [*len].get(i).copied(),
            Op::Reshape { x, shape, .. } | Op::Expand { x, shape } => {
                // Null shape = scalar (see `shape_class`): no shape operand.
                if shape.is_null() {
                    [*x].get(i).copied()
                } else {
                    [*x, *shape].get(i).copied()
                }
            }
            Op::Permute { x, .. } | Op::Flip { x, .. } => [*x].get(i).copied(),
            Op::Pad { x, lp, len, .. } => [*x, *lp, *len].get(i).copied(),
            Op::Narrow { x, start, len, .. } => [*x, *start, *len].get(i).copied(),
            Op::Reduce { x, reduce_axis, .. } => [*x, *reduce_axis].get(i).copied(),
            // dst/src are NEVER null (whole-view stores spell the bare Param);
            // only dst_idx can be null.
            Op::Store { dst, dst_idx, src } => {
                if dst_idx.is_null() {
                    [*dst, *src].get(i).copied()
                } else {
                    [*dst, *dst_idx, *src].get(i).copied()
                }
            }
            Op::Copy { src, src_idx, dst, dst_idx } => [*src, *src_idx, *dst, *dst_idx].get(i).copied(),
            Op::Cast { x, .. } | Op::Bitcast { x, .. } | Op::Unary { x, .. } => [*x].get(i).copied(),
            Op::Binary { x, y, .. } => [*x, *y].get(i).copied(),
            Op::Select { cond, if_true, if_false } => [*cond, *if_true, *if_false].get(i).copied(),
            Op::Load { src, src_idx } => [*src, *src_idx].get(i).copied(),
            Op::Stack { ops } => ops.get(i).copied(),
            Op::Index { vec, .. } => [*vec].get(i).copied(),
            Op::Wmma { a, b, c, .. } => [*a, *b, *c].get(i).copied(),
            Op::After { x, dep } => [*x, *dep].get(i).copied(),
            Op::ToDevice { x, .. } | Op::Contiguous { x } | Op::Detach { x } => [*x].get(i).copied(),
            Op::TT(TTOp::Copy { src, src_idx, dst, dst_idx, .. }) => [*src, *src_idx, *dst, *dst_idx].get(i).copied(),
            Op::TT(TTOp::Unpacr { src, .. }) => [*src].get(i).copied(),
            Op::TT(TTOp::ReserveBack { cb, .. })
            | Op::TT(TTOp::PushBack { cb, .. })
            | Op::TT(TTOp::WaitFront { cb, .. })
            | Op::TT(TTOp::PopFront { cb, .. }) => [*cb].get(i).copied(),
            Op::TT(TTOp::Setrwc { dst }) => [*dst].get(i).copied(),
            Op::TT(TTOp::SfpLoad(load)) => [load.slot].get(i).copied(),
            Op::TT(TTOp::SfpStore(store)) => [store.slot].get(i).copied(),
            Op::TT(TTOp::Sfpu { a, b, slot, .. }) => {
                if b.is_null() {
                    [*a, *slot].get(i).copied()
                } else {
                    [*a, *b, *slot].get(i).copied()
                }
            }
            Op::PTX(p) => match p.as_ref() {
                PTXOp::Bytes(_) => None,
                PTXOp::VLdMatrix { src, addr, .. } => [*src, *addr].get(i).copied(),
                PTXOp::CvtRni { x, .. } => [*x].get(i).copied(),
                PTXOp::Prmt { a, b, c } => [*a, *b, *c].get(i).copied(),
                PTXOp::Dp4a { a, b, c } => [*a, *b, *c].get(i).copied(),
                PTXOp::LdMatrix { addr, .. } | PTXOp::CvtaShared { addr } | PTXOp::SharedBase { buf: addr } => {
                    [*addr].get(i).copied()
                }
                PTXOp::LdShared { buf, addr } => [*buf, *addr].get(i).copied(),
                PTXOp::StShared { buf, addr, src } => [*buf, *addr, *src].get(i).copied(),
            },
            Op::TT(TTOp::EndReader)
            | Op::TT(TTOp::EndCompute)
            | Op::TT(TTOp::TensixGrid(_))
            | Op::TT(TTOp::Unpack(_))
            | Op::TT(TTOp::Math(_))
            | Op::TT(TTOp::Pack(_))
            | Op::TT(TTOp::Reader(_))
            | Op::TT(TTOp::Writer(_))
            | Op::TT(TTOp::Setadczw { .. })
            | Op::TT(TTOp::Setadcx { .. })
            | Op::TT(TTOp::Zeroacc { .. })
            | Op::TT(TTOp::Mvmul { .. })
            | Op::TT(TTOp::Setc16 { .. })
            | Op::TT(TTOp::Setcfg { .. })
            | Op::TT(TTOp::Post { .. })
            | Op::TT(TTOp::Wait { .. })
            | Op::TT(TTOp::WaitBelowMax { .. })
            | Op::TT(TTOp::DmRead(_))
            | Op::TT(TTOp::DmWrite(_))
            | Op::TT(TTOp::DmReadTransposed(_))
            | Op::TT(TTOp::DmReadBroadcastCol(_))
            | Op::TT(TTOp::DmFill(_))
            | Op::TT(TTOp::DmCopyWords(_))
            | Op::TT(TTOp::DmIndexPick(_))
            | Op::TT(TTOp::DmKernel(_))
            | Op::TT(TTOp::DmWait)
            | Op::TT(TTOp::SfpConst(_))
            | Op::TT(TTOp::Sfp(_))
            | Op::TT(TTOp::Replay { .. })
            | Op::TT(TTOp::Semset { .. }) => None,
        }
    }

    /// Check if this operation is a constant.
    pub(crate) const fn is_const(&self) -> bool {
        matches!(self, Op::Cast { .. })
    }

    /// Check if this operation is a load.
    pub(crate) const fn is_load(&self) -> bool {
        matches!(self, Op::Load { .. })
    }

    /// Reads or writes memory, or orders other operations.
    ///
    /// Such an op is never loop-invariant (the memory it sees is whatever the
    /// loop wrote) and is never dead merely because its result is unused. It
    /// is a property of what the op touches, not of which op family it belongs
    /// to: a lowered shared load, a `ldmatrix` and a plain `Load` are all
    /// effects, while a shared window base, a `cvta` and a lane shuffle are
    /// pure values.
    pub(crate) fn is_effect(&self) -> bool {
        if matches!(self, Op::Load { .. } | Op::Store { .. } | Op::Copy { .. } | Op::Barrier | Op::TT(_)) {
            return true;
        }
        matches!(
            self,
            Op::GPU(g) if matches!(g.as_ref(), GPUOp::SubgroupSync)
        ) || matches!(
            self,
            Op::PTX(p)
                if matches!(
                    p.as_ref(),
                    PTXOp::Bytes(_)
                        | PTXOp::VLdMatrix { .. }
                        | PTXOp::LdMatrix { .. }
                        | PTXOp::LdShared { .. }
                        | PTXOp::StShared { .. }
                )
        )
    }

    /// Remap parameter IDs according to a mapping.
    pub(crate) fn remap_params(&mut self, remapping: &Map<OpId, OpId>) {
        for param in self.parameters_mut() {
            if let Some(remapped_id) = remapping.get(param) {
                *param = *remapped_id;
            }
        }
    }
}

impl std::fmt::Display for MemScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MemScope::Global => "global",
            MemScope::Local => "local",
            MemScope::Register => "reg",
            MemScope::Circular => "cb",
        })
    }
}

impl std::fmt::Display for ParamKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ParamKind::Variable => "var",
            ParamKind::Global => "global",
            ParamKind::GlobalMut => "global mut",
        })
    }
}

// ---------------------------------------------------------------------------
// Binary IR format
//
// `Op` and the backend payloads contain `Box<[T]>` fields. nanoserde has no
// `DeBin for [T]`, and its `SerBin for [T]` writes the elements without a
// length, so these payloads carry manual impls that prefix every slice with
// its element count. The encoding is ours: the tag is the variant's
// declaration index, so variants may be appended but never reordered or
// removed (that would reinterpret every stored kernel).
// ---------------------------------------------------------------------------

fn bad_tag(tag: u8, offset: usize) -> DeBinErr {
    // nanoserde 0.2.1 exposes a single error variant (`Length`): put the
    // offending tag in `actual_length` so the offset and byte survive in the
    // message.
    DeBinErr::new(offset, 1, tag as usize)
}

fn ser_slice<T: SerBin>(items: &[T], out: &mut Vec<u8>) {
    items.len().ser_bin(out);
    for item in items {
        item.ser_bin(out);
    }
}

fn de_slice<T: DeBin>(offset: &mut usize, bytes: &[u8]) -> Result<Box<[T]>, DeBinErr> {
    let len: usize = DeBin::de_bin(offset, bytes)?;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(T::de_bin(offset, bytes)?);
    }
    Ok(out.into_boxed_slice())
}

impl SerBin for GPUOp {
    fn ser_bin(&self, out: &mut Vec<u8>) {
        match self {
            GPUOp::LocalWorkSize(size) => {
                0u8.ser_bin(out);
                size.ser_bin(out);
            }
            GPUOp::Grid(grid) => {
                1u8.ser_bin(out);
                grid.ser_bin(out);
            }
            GPUOp::Params(params) => {
                2u8.ser_bin(out);
                ser_slice(params, out);
            }
            GPUOp::Shuffle { value, lane } => {
                3u8.ser_bin(out);
                value.ser_bin(out);
                lane.ser_bin(out);
            }
            GPUOp::ShuffleXor { value, mask } => {
                4u8.ser_bin(out);
                value.ser_bin(out);
                mask.ser_bin(out);
            }
            GPUOp::SubgroupSync => 5u8.ser_bin(out),
        }
    }
}

impl DeBin for GPUOp {
    fn de_bin(offset: &mut usize, bytes: &[u8]) -> Result<Self, DeBinErr> {
        let tag: u8 = DeBin::de_bin(offset, bytes)?;
        let op = match tag {
            0 => GPUOp::LocalWorkSize(DeBin::de_bin(offset, bytes)?),
            1 => GPUOp::Grid(DeBin::de_bin(offset, bytes)?),
            2 => GPUOp::Params(de_slice(offset, bytes)?),
            3 => GPUOp::Shuffle { value: DeBin::de_bin(offset, bytes)?, lane: DeBin::de_bin(offset, bytes)? },
            4 => GPUOp::ShuffleXor { value: DeBin::de_bin(offset, bytes)?, mask: DeBin::de_bin(offset, bytes)? },
            5 => GPUOp::SubgroupSync,
            _ => return Err(bad_tag(tag, *offset)),
        };
        Ok(op)
    }
}

impl SerBin for SpirvOp {
    fn ser_bin(&self, out: &mut Vec<u8>) {
        match self {
            SpirvOp::WordBytes(words) => {
                0u8.ser_bin(out);
                ser_slice(words, out);
            }
            SpirvOp::PushConstants(bytes) => {
                1u8.ser_bin(out);
                bytes.ser_bin(out);
            }
        }
    }
}

impl DeBin for SpirvOp {
    fn de_bin(offset: &mut usize, bytes: &[u8]) -> Result<Self, DeBinErr> {
        let tag: u8 = DeBin::de_bin(offset, bytes)?;
        let op = match tag {
            0 => SpirvOp::WordBytes(de_slice(offset, bytes)?),
            1 => SpirvOp::PushConstants(DeBin::de_bin(offset, bytes)?),
            _ => return Err(bad_tag(tag, *offset)),
        };
        Ok(op)
    }
}

impl SerBin for PTXOp {
    fn ser_bin(&self, out: &mut Vec<u8>) {
        match self {
            PTXOp::Bytes(bytes) => {
                0u8.ser_bin(out);
                ser_slice(bytes, out);
            }
            PTXOp::VLdMatrix { dims, num, trans, dtype, src, addr } => {
                1u8.ser_bin(out);
                dims.ser_bin(out);
                num.ser_bin(out);
                trans.ser_bin(out);
                dtype.ser_bin(out);
                src.ser_bin(out);
                addr.ser_bin(out);
            }
            PTXOp::LdMatrix { dims, num, trans, dtype, addr } => {
                4u8.ser_bin(out);
                dims.ser_bin(out);
                num.ser_bin(out);
                trans.ser_bin(out);
                dtype.ser_bin(out);
                addr.ser_bin(out);
            }
            PTXOp::CvtaShared { addr } => {
                5u8.ser_bin(out);
                addr.ser_bin(out);
            }
            PTXOp::SharedBase { buf } => {
                6u8.ser_bin(out);
                buf.ser_bin(out);
            }
            PTXOp::LdShared { buf, addr } => {
                7u8.ser_bin(out);
                buf.ser_bin(out);
                addr.ser_bin(out);
            }
            PTXOp::StShared { buf, addr, src } => {
                8u8.ser_bin(out);
                buf.ser_bin(out);
                addr.ser_bin(out);
                src.ser_bin(out);
            }
            PTXOp::Prmt { a, b, c } => {
                9u8.ser_bin(out);
                a.ser_bin(out);
                b.ser_bin(out);
                c.ser_bin(out);
            }
            PTXOp::Dp4a { a, b, c } => {
                11u8.ser_bin(out);
                a.ser_bin(out);
                b.ser_bin(out);
                c.ser_bin(out);
            }
            PTXOp::CvtRni { x, dtype } => {
                12u8.ser_bin(out);
                x.ser_bin(out);
                dtype.ser_bin(out);
            }
        }
    }
}

impl DeBin for PTXOp {
    fn de_bin(offset: &mut usize, bytes: &[u8]) -> Result<Self, DeBinErr> {
        let tag: u8 = DeBin::de_bin(offset, bytes)?;
        let op = match tag {
            0 => PTXOp::Bytes(de_slice(offset, bytes)?),
            1 => PTXOp::VLdMatrix {
                dims: DeBin::de_bin(offset, bytes)?,
                num: DeBin::de_bin(offset, bytes)?,
                trans: DeBin::de_bin(offset, bytes)?,
                dtype: DeBin::de_bin(offset, bytes)?,
                src: DeBin::de_bin(offset, bytes)?,
                addr: DeBin::de_bin(offset, bytes)?,
            },
            4 => PTXOp::LdMatrix {
                dims: DeBin::de_bin(offset, bytes)?,
                num: DeBin::de_bin(offset, bytes)?,
                trans: DeBin::de_bin(offset, bytes)?,
                dtype: DeBin::de_bin(offset, bytes)?,
                addr: DeBin::de_bin(offset, bytes)?,
            },
            5 => PTXOp::CvtaShared { addr: DeBin::de_bin(offset, bytes)? },
            6 => PTXOp::SharedBase { buf: DeBin::de_bin(offset, bytes)? },
            7 => PTXOp::LdShared { buf: DeBin::de_bin(offset, bytes)?, addr: DeBin::de_bin(offset, bytes)? },
            8 => PTXOp::StShared {
                buf: DeBin::de_bin(offset, bytes)?,
                addr: DeBin::de_bin(offset, bytes)?,
                src: DeBin::de_bin(offset, bytes)?,
            },
            9 => PTXOp::Prmt {
                a: DeBin::de_bin(offset, bytes)?,
                b: DeBin::de_bin(offset, bytes)?,
                c: DeBin::de_bin(offset, bytes)?,
            },
            11 => PTXOp::Dp4a {
                a: DeBin::de_bin(offset, bytes)?,
                b: DeBin::de_bin(offset, bytes)?,
                c: DeBin::de_bin(offset, bytes)?,
            },
            12 => PTXOp::CvtRni { x: DeBin::de_bin(offset, bytes)?, dtype: DeBin::de_bin(offset, bytes)? },
            _ => return Err(bad_tag(tag, *offset)),
        };
        Ok(op)
    }
}

impl SerBin for TTRoleProgram {
    fn ser_bin(&self, out: &mut Vec<u8>) {
        ser_slice(&self.words, out);
        ser_slice(&self.loops, out);
    }
}

impl DeBin for TTRoleProgram {
    fn de_bin(offset: &mut usize, bytes: &[u8]) -> Result<Self, DeBinErr> {
        let words = de_slice(offset, bytes)?;
        let loops = de_slice(offset, bytes)?;
        Ok(TTRoleProgram { words, loops })
    }
}

impl SerBin for TTDmRead {
    fn ser_bin(&self, out: &mut Vec<u8>) {
        self.param.ser_bin(out);
        self.l1.ser_bin(out);
        self.len.ser_bin(out);
        ser_slice(&self.offsets, out);
    }
}

impl DeBin for TTDmRead {
    fn de_bin(offset: &mut usize, bytes: &[u8]) -> Result<Self, DeBinErr> {
        let param = DeBin::de_bin(offset, bytes)?;
        let l1 = DeBin::de_bin(offset, bytes)?;
        let len = DeBin::de_bin(offset, bytes)?;
        let offsets = de_slice(offset, bytes)?;
        Ok(TTDmRead { param, l1, len, offsets })
    }
}

impl SerBin for TTDmWrite {
    fn ser_bin(&self, out: &mut Vec<u8>) {
        self.param.ser_bin(out);
        self.l1.ser_bin(out);
        self.len.ser_bin(out);
        ser_slice(&self.offsets, out);
        self.narrow.ser_bin(out);
    }
}

impl DeBin for TTDmWrite {
    fn de_bin(offset: &mut usize, bytes: &[u8]) -> Result<Self, DeBinErr> {
        let param = DeBin::de_bin(offset, bytes)?;
        let l1 = DeBin::de_bin(offset, bytes)?;
        let len = DeBin::de_bin(offset, bytes)?;
        let offsets = de_slice(offset, bytes)?;
        let narrow = DeBin::de_bin(offset, bytes)?;
        Ok(TTDmWrite { param, l1, len, offsets, narrow })
    }
}

impl SerBin for TTDmTileRead {
    fn ser_bin(&self, out: &mut Vec<u8>) {
        self.param.ser_bin(out);
        self.dst.ser_bin(out);
        ser_slice(&self.offsets, out);
    }
}

impl DeBin for TTDmTileRead {
    fn de_bin(offset: &mut usize, bytes: &[u8]) -> Result<Self, DeBinErr> {
        let param = DeBin::de_bin(offset, bytes)?;
        let dst = DeBin::de_bin(offset, bytes)?;
        let offsets = de_slice(offset, bytes)?;
        Ok(TTDmTileRead { param, dst, offsets })
    }
}

impl SerBin for CustomKernel {
    fn ser_bin(&self, out: &mut Vec<u8>) {
        ser_slice(&self.inputs, out);
        ser_slice(&self.outputs, out);
        self.program_id.ser_bin(out);
        self.time.ser_bin(out);
    }
}

impl DeBin for CustomKernel {
    fn de_bin(offset: &mut usize, bytes: &[u8]) -> Result<Self, DeBinErr> {
        let inputs = de_slice(offset, bytes)?;
        let outputs = de_slice(offset, bytes)?;
        let program_id = DeBin::de_bin(offset, bytes)?;
        let time = DeBin::de_bin(offset, bytes)?;
        Ok(CustomKernel { inputs, outputs, program_id, time })
    }
}

impl SerBin for Op {
    fn ser_bin(&self, out: &mut Vec<u8>) {
        match self {
            Op::Const(c) => {
                0u8.ser_bin(out);
                c.ser_bin(out);
            }
            Op::Param { dtype, kind, shape, id, bounds } => {
                1u8.ser_bin(out);
                dtype.ser_bin(out);
                kind.ser_bin(out);
                shape.ser_bin(out);
                id.ser_bin(out);
                bounds.ser_bin(out);
            }
            Op::Cast { x, dtype } => {
                2u8.ser_bin(out);
                x.ser_bin(out);
                dtype.ser_bin(out);
            }
            Op::Bitcast { x, dtype } => {
                3u8.ser_bin(out);
                x.ser_bin(out);
                dtype.ser_bin(out);
            }
            Op::Unary { x, uop } => {
                4u8.ser_bin(out);
                x.ser_bin(out);
                uop.ser_bin(out);
            }
            Op::Binary { x, y, bop } => {
                5u8.ser_bin(out);
                x.ser_bin(out);
                y.ser_bin(out);
                bop.ser_bin(out);
            }
            Op::Select { cond, if_true, if_false } => {
                6u8.ser_bin(out);
                cond.ser_bin(out);
                if_true.ser_bin(out);
                if_false.ser_bin(out);
            }
            Op::Stack { ops } => {
                7u8.ser_bin(out);
                ser_slice(ops, out);
            }
            Op::Index { vec, idx } => {
                8u8.ser_bin(out);
                vec.ser_bin(out);
                idx.ser_bin(out);
            }
            Op::Storage { dtype, scope, len, id } => {
                9u8.ser_bin(out);
                dtype.ser_bin(out);
                scope.ser_bin(out);
                len.ser_bin(out);
                id.ser_bin(out);
            }
            Op::Store { dst, dst_idx, src } => {
                10u8.ser_bin(out);
                dst.ser_bin(out);
                dst_idx.ser_bin(out);
                src.ser_bin(out);
            }
            Op::Load { src, src_idx } => {
                11u8.ser_bin(out);
                src.ser_bin(out);
                src_idx.ser_bin(out);
            }
            Op::Copy { src, src_idx, dst, dst_idx } => {
                12u8.ser_bin(out);
                src.ser_bin(out);
                src_idx.ser_bin(out);
                dst.ser_bin(out);
                dst_idx.ser_bin(out);
            }
            Op::Range { axis, kind } => {
                13u8.ser_bin(out);
                axis.ser_bin(out);
                kind.ser_bin(out);
            }
            Op::Loop { len } => {
                14u8.ser_bin(out);
                len.ser_bin(out);
            }
            Op::EndLoop => 15u8.ser_bin(out),
            Op::Barrier => 16u8.ser_bin(out),
            Op::Wmma { dims, layout, dtype, a, b, c } => {
                17u8.ser_bin(out);
                dims.ser_bin(out);
                layout.ser_bin(out);
                dtype.ser_bin(out);
                a.ser_bin(out);
                b.ser_bin(out);
                c.ser_bin(out);
            }
            Op::Reshape { x, shape } => {
                19u8.ser_bin(out);
                x.ser_bin(out);
                shape.ser_bin(out);
            }
            Op::Expand { x, shape } => {
                20u8.ser_bin(out);
                x.ser_bin(out);
                shape.ser_bin(out);
            }
            Op::Permute { x, axes } => {
                21u8.ser_bin(out);
                x.ser_bin(out);
                axes.ser_bin(out);
            }
            Op::Flip { x, axes } => {
                22u8.ser_bin(out);
                x.ser_bin(out);
                axes.ser_bin(out);
            }
            Op::Pad { x, axis, lp, len } => {
                23u8.ser_bin(out);
                x.ser_bin(out);
                axis.ser_bin(out);
                lp.ser_bin(out);
                len.ser_bin(out);
            }
            Op::Narrow { x, axis, start, len } => {
                24u8.ser_bin(out);
                x.ser_bin(out);
                axis.ser_bin(out);
                start.ser_bin(out);
                len.ser_bin(out);
            }
            Op::Reduce { x, rop, reduce_axis } => {
                25u8.ser_bin(out);
                x.ser_bin(out);
                rop.ser_bin(out);
                reduce_axis.ser_bin(out);
            }
            Op::After { x, dep } => {
                26u8.ser_bin(out);
                x.ser_bin(out);
                dep.ser_bin(out);
            }
            Op::ToDevice { x, device, time } => {
                27u8.ser_bin(out);
                x.ser_bin(out);
                device.ser_bin(out);
                time.ser_bin(out);
            }
            Op::Contiguous { x } => {
                28u8.ser_bin(out);
                x.ser_bin(out);
            }
            Op::Detach { x } => {
                29u8.ser_bin(out);
                x.ser_bin(out);
            }
            Op::Placement { .. } | Op::Tensor { .. } => todo!("runtime-only op is not serialized"),
            Op::Variable(v) => {
                39u8.ser_bin(out);
                v.ser_bin(out);
            }
            Op::Dim { axis, len } => {
                38u8.ser_bin(out);
                axis.ser_bin(out);
                len.ser_bin(out);
            }
            Op::Source(src) => {
                31u8.ser_bin(out);
                src.ser_bin(out);
            }
            Op::Program { inputs, outputs, info } => {
                32u8.ser_bin(out);
                inputs.ser_bin(out);
                outputs.ser_bin(out);
                info.ser_bin(out);
            }
            Op::Kernel(kernel) => {
                33u8.ser_bin(out);
                kernel.ser_bin(out);
            }
            Op::TT(tt) => {
                34u8.ser_bin(out);
                tt.ser_bin(out);
            }
            Op::GPU(gpu) => {
                35u8.ser_bin(out);
                gpu.ser_bin(out);
            }
            Op::Spirv(spirv) => {
                36u8.ser_bin(out);
                spirv.ser_bin(out);
            }
            Op::PTX(ptx) => {
                37u8.ser_bin(out);
                ptx.ser_bin(out);
            }
        }
    }
}

impl DeBin for Op {
    fn de_bin(offset: &mut usize, bytes: &[u8]) -> Result<Self, DeBinErr> {
        let tag: u8 = DeBin::de_bin(offset, bytes)?;
        let op = match tag {
            0 => Op::Const(DeBin::de_bin(offset, bytes)?),
            1 => Op::Param {
                dtype: DeBin::de_bin(offset, bytes)?,
                kind: DeBin::de_bin(offset, bytes)?,
                shape: DeBin::de_bin(offset, bytes)?,
                id: DeBin::de_bin(offset, bytes)?,
                bounds: DeBin::de_bin(offset, bytes)?,
            },
            2 => Op::Cast { x: DeBin::de_bin(offset, bytes)?, dtype: DeBin::de_bin(offset, bytes)? },
            3 => Op::Bitcast { x: DeBin::de_bin(offset, bytes)?, dtype: DeBin::de_bin(offset, bytes)? },
            4 => Op::Unary { x: DeBin::de_bin(offset, bytes)?, uop: DeBin::de_bin(offset, bytes)? },
            5 => Op::Binary {
                x: DeBin::de_bin(offset, bytes)?,
                y: DeBin::de_bin(offset, bytes)?,
                bop: DeBin::de_bin(offset, bytes)?,
            },
            6 => Op::Select {
                cond: DeBin::de_bin(offset, bytes)?,
                if_true: DeBin::de_bin(offset, bytes)?,
                if_false: DeBin::de_bin(offset, bytes)?,
            },
            7 => Op::Stack { ops: de_slice(offset, bytes)? },
            8 => Op::Index { vec: DeBin::de_bin(offset, bytes)?, idx: DeBin::de_bin(offset, bytes)? },
            9 => Op::Storage {
                dtype: DeBin::de_bin(offset, bytes)?,
                scope: DeBin::de_bin(offset, bytes)?,
                len: DeBin::de_bin(offset, bytes)?,
                id: DeBin::de_bin(offset, bytes)?,
            },
            10 => Op::Store {
                dst: DeBin::de_bin(offset, bytes)?,
                dst_idx: DeBin::de_bin(offset, bytes)?,
                src: DeBin::de_bin(offset, bytes)?,
            },
            11 => Op::Load { src: DeBin::de_bin(offset, bytes)?, src_idx: DeBin::de_bin(offset, bytes)? },
            12 => Op::Copy {
                src: DeBin::de_bin(offset, bytes)?,
                src_idx: DeBin::de_bin(offset, bytes)?,
                dst: DeBin::de_bin(offset, bytes)?,
                dst_idx: DeBin::de_bin(offset, bytes)?,
            },
            13 => Op::Range { axis: DeBin::de_bin(offset, bytes)?, kind: DeBin::de_bin(offset, bytes)? },
            14 => Op::Loop { len: DeBin::de_bin(offset, bytes)? },
            15 => Op::EndLoop,
            16 => Op::Barrier,
            17 => Op::Wmma {
                dims: DeBin::de_bin(offset, bytes)?,
                layout: DeBin::de_bin(offset, bytes)?,
                dtype: DeBin::de_bin(offset, bytes)?,
                a: DeBin::de_bin(offset, bytes)?,
                b: DeBin::de_bin(offset, bytes)?,
                c: DeBin::de_bin(offset, bytes)?,
            },
            19 => Op::Reshape { x: DeBin::de_bin(offset, bytes)?, shape: DeBin::de_bin(offset, bytes)? },
            20 => Op::Expand { x: DeBin::de_bin(offset, bytes)?, shape: DeBin::de_bin(offset, bytes)? },
            21 => Op::Permute { x: DeBin::de_bin(offset, bytes)?, axes: DeBin::de_bin(offset, bytes)? },
            22 => Op::Flip { x: DeBin::de_bin(offset, bytes)?, axes: DeBin::de_bin(offset, bytes)? },
            23 => Op::Pad {
                x: DeBin::de_bin(offset, bytes)?,
                axis: DeBin::de_bin(offset, bytes)?,
                lp: DeBin::de_bin(offset, bytes)?,
                len: DeBin::de_bin(offset, bytes)?,
            },
            24 => Op::Narrow {
                x: DeBin::de_bin(offset, bytes)?,
                axis: DeBin::de_bin(offset, bytes)?,
                start: DeBin::de_bin(offset, bytes)?,
                len: DeBin::de_bin(offset, bytes)?,
            },
            25 => Op::Reduce {
                x: DeBin::de_bin(offset, bytes)?,
                rop: DeBin::de_bin(offset, bytes)?,
                reduce_axis: DeBin::de_bin(offset, bytes)?,
            },
            26 => Op::After { x: DeBin::de_bin(offset, bytes)?, dep: DeBin::de_bin(offset, bytes)? },
            27 => Op::ToDevice {
                x: DeBin::de_bin(offset, bytes)?,
                device: DeBin::de_bin(offset, bytes)?,
                time: DeBin::de_bin(offset, bytes)?,
            },
            28 => Op::Contiguous { x: DeBin::de_bin(offset, bytes)? },
            29 => Op::Detach { x: DeBin::de_bin(offset, bytes)? },
            31 => Op::Source(DeBin::de_bin(offset, bytes)?),
            32 => Op::Program {
                inputs: DeBin::de_bin(offset, bytes)?,
                outputs: DeBin::de_bin(offset, bytes)?,
                info: DeBin::de_bin(offset, bytes)?,
            },
            33 => Op::Kernel(DeBin::de_bin(offset, bytes)?),
            34 => Op::TT(DeBin::de_bin(offset, bytes)?),
            35 => Op::GPU(DeBin::de_bin(offset, bytes)?),
            36 => Op::Spirv(DeBin::de_bin(offset, bytes)?),
            37 => Op::PTX(DeBin::de_bin(offset, bytes)?),
            38 => Op::Dim { axis: DeBin::de_bin(offset, bytes)?, len: DeBin::de_bin(offset, bytes)? },
            39 => Op::Variable(DeBin::de_bin(offset, bytes)?),
            _ => return Err(bad_tag(tag, *offset)),
        };
        Ok(op)
    }
}

impl SerBin for TTOp {
    fn ser_bin(&self, out: &mut Vec<u8>) {
        match self {
            TTOp::EndReader => 0u8.ser_bin(out),
            TTOp::EndCompute => 1u8.ser_bin(out),
            TTOp::TensixGrid(grid) => {
                2u8.ser_bin(out);
                (**grid).ser_bin(out);
            }
            TTOp::DmRead(read) => {
                3u8.ser_bin(out);
                read.ser_bin(out);
            }
            TTOp::DmWrite(write) => {
                4u8.ser_bin(out);
                write.ser_bin(out);
            }
            TTOp::DmReadTransposed(read) => {
                5u8.ser_bin(out);
                read.ser_bin(out);
            }
            TTOp::DmReadBroadcastCol(read) => {
                6u8.ser_bin(out);
                read.ser_bin(out);
            }
            TTOp::DmFill(fill) => {
                7u8.ser_bin(out);
                fill.ser_bin(out);
            }
            TTOp::DmCopyWords(copy) => {
                8u8.ser_bin(out);
                copy.ser_bin(out);
            }
            TTOp::DmIndexPick(pick) => {
                9u8.ser_bin(out);
                pick.ser_bin(out);
            }
            TTOp::DmKernel(kernel) => {
                10u8.ser_bin(out);
                kernel.ser_bin(out);
            }
            TTOp::DmWait => 11u8.ser_bin(out),
            TTOp::SfpLoad(load) => {
                12u8.ser_bin(out);
                load.ser_bin(out);
            }
            TTOp::SfpStore(store) => {
                13u8.ser_bin(out);
                store.ser_bin(out);
            }
            TTOp::SfpConst(k) => {
                14u8.ser_bin(out);
                k.ser_bin(out);
            }
            TTOp::Sfp(insn) => {
                15u8.ser_bin(out);
                insn.ser_bin(out);
            }
            TTOp::WaitBelowMax { sem, before, role } => {
                16u8.ser_bin(out);
                sem.ser_bin(out);
                before.ser_bin(out);
                role.ser_bin(out);
            }
            TTOp::Replay { len, count } => {
                17u8.ser_bin(out);
                len.ser_bin(out);
                count.ser_bin(out);
            }
            TTOp::Unpack(words) => {
                18u8.ser_bin(out);
                words.ser_bin(out);
            }
            TTOp::Math(program) => {
                19u8.ser_bin(out);
                program.ser_bin(out);
            }
            TTOp::Pack(words) => {
                20u8.ser_bin(out);
                words.ser_bin(out);
            }
            TTOp::Copy { src, src_idx, dst, dst_idx, bytes } => {
                21u8.ser_bin(out);
                src.ser_bin(out);
                src_idx.ser_bin(out);
                dst.ser_bin(out);
                dst_idx.ser_bin(out);
                bytes.ser_bin(out);
            }
            TTOp::Unpacr { src, unit, count, flip } => {
                22u8.ser_bin(out);
                src.ser_bin(out);
                unit.ser_bin(out);
                count.ser_bin(out);
                flip.ser_bin(out);
            }
            TTOp::Setadczw { unit, face } => {
                23u8.ser_bin(out);
                unit.ser_bin(out);
                face.ser_bin(out);
            }
            TTOp::Setadcx { unit, first, count } => {
                24u8.ser_bin(out);
                unit.ser_bin(out);
                first.ser_bin(out);
                count.ser_bin(out);
            }
            TTOp::Setrwc { dst } => {
                25u8.ser_bin(out);
                dst.ser_bin(out);
            }
            TTOp::Zeroacc { mode, imm10 } => {
                26u8.ser_bin(out);
                mode.ser_bin(out);
                imm10.ser_bin(out);
            }
            TTOp::Mvmul { dst_row, addr_mod, flip_a, flip_b, broadcast_b } => {
                27u8.ser_bin(out);
                dst_row.ser_bin(out);
                addr_mod.ser_bin(out);
                flip_a.ser_bin(out);
                flip_b.ser_bin(out);
                broadcast_b.ser_bin(out);
            }
            TTOp::Setc16 { field, value } => {
                28u8.ser_bin(out);
                field.ser_bin(out);
                value.ser_bin(out);
            }
            TTOp::Setcfg { addr, value } => {
                29u8.ser_bin(out);
                addr.ser_bin(out);
                value.ser_bin(out);
            }
            TTOp::Post { sem, role } => {
                30u8.ser_bin(out);
                sem.ser_bin(out);
                role.ser_bin(out);
            }
            TTOp::Wait { sem, before, role } => {
                31u8.ser_bin(out);
                sem.ser_bin(out);
                before.ser_bin(out);
                role.ser_bin(out);
            }
            TTOp::Semset { sem, value } => {
                32u8.ser_bin(out);
                sem.ser_bin(out);
                value.ser_bin(out);
            }
            TTOp::Sfpu { kind, a, b, slot } => {
                33u8.ser_bin(out);
                kind.ser_bin(out);
                a.ser_bin(out);
                b.ser_bin(out);
                slot.ser_bin(out);
            }
            TTOp::Reader(program) => {
                34u8.ser_bin(out);
                program.ser_bin(out);
            }
            TTOp::Writer(program) => {
                35u8.ser_bin(out);
                program.ser_bin(out);
            }
            TTOp::ReserveBack { cb, n } => {
                36u8.ser_bin(out);
                cb.ser_bin(out);
                n.ser_bin(out);
            }
            TTOp::PushBack { cb, n } => {
                37u8.ser_bin(out);
                cb.ser_bin(out);
                n.ser_bin(out);
            }
            TTOp::WaitFront { cb, n } => {
                38u8.ser_bin(out);
                cb.ser_bin(out);
                n.ser_bin(out);
            }
            TTOp::PopFront { cb, n } => {
                39u8.ser_bin(out);
                cb.ser_bin(out);
                n.ser_bin(out);
            }
        }
    }
}

impl DeBin for TTOp {
    fn de_bin(offset: &mut usize, bytes: &[u8]) -> Result<Self, DeBinErr> {
        let tag: u8 = DeBin::de_bin(offset, bytes)?;
        let op = match tag {
            0 => TTOp::EndReader,
            1 => TTOp::EndCompute,
            2 => {
                let grid: [GwsDim; 2] = DeBin::de_bin(offset, bytes)?;
                TTOp::TensixGrid(Box::new(grid))
            }
            3 => TTOp::DmRead(DeBin::de_bin(offset, bytes)?),
            4 => TTOp::DmWrite(DeBin::de_bin(offset, bytes)?),
            5 => TTOp::DmReadTransposed(DeBin::de_bin(offset, bytes)?),
            6 => TTOp::DmReadBroadcastCol(DeBin::de_bin(offset, bytes)?),
            7 => TTOp::DmFill(DeBin::de_bin(offset, bytes)?),
            8 => TTOp::DmCopyWords(DeBin::de_bin(offset, bytes)?),
            9 => TTOp::DmIndexPick(DeBin::de_bin(offset, bytes)?),
            10 => TTOp::DmKernel(DeBin::de_bin(offset, bytes)?),
            11 => TTOp::DmWait,
            12 => TTOp::SfpLoad(DeBin::de_bin(offset, bytes)?),
            13 => TTOp::SfpStore(DeBin::de_bin(offset, bytes)?),
            14 => TTOp::SfpConst(DeBin::de_bin(offset, bytes)?),
            15 => TTOp::Sfp(DeBin::de_bin(offset, bytes)?),
            16 => TTOp::WaitBelowMax {
                sem: DeBin::de_bin(offset, bytes)?,
                before: DeBin::de_bin(offset, bytes)?,
                role: DeBin::de_bin(offset, bytes)?,
            },
            17 => TTOp::Replay { len: DeBin::de_bin(offset, bytes)?, count: DeBin::de_bin(offset, bytes)? },
            18 => TTOp::Unpack(DeBin::de_bin(offset, bytes)?),
            19 => TTOp::Math(DeBin::de_bin(offset, bytes)?),
            20 => TTOp::Pack(DeBin::de_bin(offset, bytes)?),
            21 => TTOp::Copy {
                src: DeBin::de_bin(offset, bytes)?,
                src_idx: DeBin::de_bin(offset, bytes)?,
                dst: DeBin::de_bin(offset, bytes)?,
                dst_idx: DeBin::de_bin(offset, bytes)?,
                bytes: DeBin::de_bin(offset, bytes)?,
            },
            22 => TTOp::Unpacr {
                src: DeBin::de_bin(offset, bytes)?,
                unit: DeBin::de_bin(offset, bytes)?,
                count: DeBin::de_bin(offset, bytes)?,
                flip: DeBin::de_bin(offset, bytes)?,
            },
            23 => TTOp::Setadczw { unit: DeBin::de_bin(offset, bytes)?, face: DeBin::de_bin(offset, bytes)? },
            24 => TTOp::Setadcx {
                unit: DeBin::de_bin(offset, bytes)?,
                first: DeBin::de_bin(offset, bytes)?,
                count: DeBin::de_bin(offset, bytes)?,
            },
            25 => TTOp::Setrwc { dst: DeBin::de_bin(offset, bytes)? },
            26 => TTOp::Zeroacc { mode: DeBin::de_bin(offset, bytes)?, imm10: DeBin::de_bin(offset, bytes)? },
            27 => TTOp::Mvmul {
                dst_row: DeBin::de_bin(offset, bytes)?,
                addr_mod: DeBin::de_bin(offset, bytes)?,
                flip_a: DeBin::de_bin(offset, bytes)?,
                flip_b: DeBin::de_bin(offset, bytes)?,
                broadcast_b: DeBin::de_bin(offset, bytes)?,
            },
            28 => TTOp::Setc16 { field: DeBin::de_bin(offset, bytes)?, value: DeBin::de_bin(offset, bytes)? },
            29 => TTOp::Setcfg { addr: DeBin::de_bin(offset, bytes)?, value: DeBin::de_bin(offset, bytes)? },
            30 => TTOp::Post { sem: DeBin::de_bin(offset, bytes)?, role: DeBin::de_bin(offset, bytes)? },
            31 => TTOp::Wait {
                sem: DeBin::de_bin(offset, bytes)?,
                before: DeBin::de_bin(offset, bytes)?,
                role: DeBin::de_bin(offset, bytes)?,
            },
            32 => TTOp::Semset { sem: DeBin::de_bin(offset, bytes)?, value: DeBin::de_bin(offset, bytes)? },
            33 => TTOp::Sfpu {
                kind: DeBin::de_bin(offset, bytes)?,
                a: DeBin::de_bin(offset, bytes)?,
                b: DeBin::de_bin(offset, bytes)?,
                slot: DeBin::de_bin(offset, bytes)?,
            },
            34 => TTOp::Reader(DeBin::de_bin(offset, bytes)?),
            35 => TTOp::Writer(DeBin::de_bin(offset, bytes)?),
            36 => TTOp::ReserveBack { cb: DeBin::de_bin(offset, bytes)?, n: DeBin::de_bin(offset, bytes)? },
            37 => TTOp::PushBack { cb: DeBin::de_bin(offset, bytes)?, n: DeBin::de_bin(offset, bytes)? },
            38 => TTOp::WaitFront { cb: DeBin::de_bin(offset, bytes)?, n: DeBin::de_bin(offset, bytes)? },
            39 => TTOp::PopFront { cb: DeBin::de_bin(offset, bytes)?, n: DeBin::de_bin(offset, bytes)? },
            _ => return Err(bad_tag(tag, *offset)),
        };
        Ok(op)
    }
}
