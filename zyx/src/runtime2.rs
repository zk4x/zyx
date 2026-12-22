use std::sync::Arc;

use crate::{
    DType, Map,
    backend::{DeviceProgramId, Placement, Plan, ProgramId},
    kernel::{Kernel, Op, OpId},
    rng::Rng,
    runtime::KernelId,
    slab::{Slab, SlabId},
    tensor::TensorId,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphId(pub u16);

impl From<usize> for GraphId {
    fn from(v: usize) -> Self {
        Self(v as u16)
    }
}
impl From<GraphId> for usize {
    fn from(v: GraphId) -> Self {
        v.0 as usize
    }
}

impl SlabId for GraphId {
    const ZERO: Self = Self(0);
    const NULL: Self = Self(u16::MAX);
    fn inc(&mut self) {
        self.0 += 1;
    }
}

#[derive(Debug)]
pub(crate) struct OpNode {
    pub(crate) op: Op,
    pub(crate) class_of: OpId,
    /// Next node of the same e-class (intrusive chain), or `OpId::NULL` if
    /// this is the last variant. Chains preserve insertion order: a class's
    /// first node is its oldest, and later variants (e.g. lowered Kernel
    /// twins) are appended at the tail.
    pub(crate) next_in_class: OpId,
}

pub(crate) enum Leaf {
    Symbolic(OpId),
    Data(Arc<Placement>),
}

enum GraphKind {
    Eager,
    Tape,
}

pub struct Graph {
    kind: GraphKind,
    /// Number of live user `Tensor` handles pointing at this graph.
    pub(crate) rc: u32,
    pub(crate) ops: Vec<OpId>,
    pub(crate) inputs: Map<OpId, Leaf>,
    pub(crate) max_input_id: u32,
    pub(crate) outputs: Vec<OpId>,
}

pub struct Runtime {
    tensors: Slab<TensorId, TensorKind>,
    pub ops_hash: Map<Op, OpId>,
    pub ops: Slab<OpId, OpNode>,
    pub graphs: Slab<GraphId, Graph>,
    pub kernels: Slab<KernelId, Kernel>,
    kernel_map: Map<Kernel, KernelId>,
    programs: Map<KernelId, DeviceProgramId>,
    timings: Map<ProgramId, u64>,
    pub plan_cache: Map<u64, Plan>,
    pub rng: Rng,
    pub implicit_casts: bool,
    pub training: bool,
    #[cfg(feature = "viz")]
    pub viz: Viz,
}

pub struct Tensor(TensorId);

enum TensorKind {
    Symbolic {
        rc: u32,
        op: OpId,
    },
    Op {
        rc: u32,
        graph: GraphId,
        op: OpId,
    },
    Leaf {
        rc: u32,
        data: Arc<Placement>,
        dtype: DType,
        shape: OpId,
    },
}
