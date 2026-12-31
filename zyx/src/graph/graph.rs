// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0
//! Graph arena types shared by the runtime and the e-graph compiler.

use std::sync::Arc;

use crate::{
    Map, Set,
    backend::Placement,
    kernel::{Op, OpId},
    slab::SlabId,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphId(pub u16);

impl From<usize> for GraphId {
    fn from(v: usize) -> Self {
        Self(v as u16)
    }
}
impl From<GraphId> for usize {
    fn from(v: GraphId) -> usize {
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

#[derive(Clone)]
pub(crate) enum Leaf {
    Symbolic(OpId),
    Data(Arc<Placement>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GraphKind {
    Eager,
    Tape,
    Dead,
}

pub struct Graph {
    pub(crate) kind: GraphKind,
    /// Number of live user `Tensor` handles pointing at this graph.
    pub(crate) rc: u32,
    pub(crate) ops: Vec<OpId>,
    pub(crate) inputs: Map<OpId, Leaf>,
    /// Placement node retaining each `Leaf::Data` input binding.
    pub(crate) placement_ids: Map<OpId, OpId>,
    pub(crate) max_input_id: u32,
    pub(crate) outputs: Vec<OpId>,
    /// Tensor cells currently owned by this graph.
    pub(crate) cells: Set<OpId>,
}

impl Graph {
    pub fn new(kind: GraphKind) -> Self {
        Self {
            kind,
            rc: 0,
            ops: Vec::new(),
            inputs: Map::default(),
            placement_ids: Map::default(),
            max_input_id: 0,
            outputs: Vec::new(),
            cells: Set::default(),
        }
    }
}
