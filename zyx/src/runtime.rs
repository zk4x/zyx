// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0
//! Runtime built on a single globally hashconsed op arena and graph kinds.

use std::collections::BTreeSet;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::path::Path;
use std::sync::Arc;

use crate::{
    DType, DTypeCapability, Map, Set, ZyxError,
    backend::{Cmd, CmdQueue, Dev, DeviceProgramId, LaunchArg, Placement, Plan, Pool, ProgramId, Shard},
    dtype::Constant,
    graph::{Graph, GraphId, GraphKind, JitKernelId, Kernelizer, Leaf, OpNode},
    kernel::{BOp, IDX_T, Kernel, Op, OpId, ParamKind, UOp},
    rng::Rng,
    scalar::{Scalar, bf16, f8e4m3, f8e5m2, f16},
    shape::{Dim, UAxis},
    slab::{Slab, SlabId},
};

#[cfg(feature = "viz")]
use crate::viz::Viz;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResolvedDim {
    Static(Dim),
    Symbolic(OpId),
}

pub struct Runtime {
    pub ops_hash: Map<Op, OpId>,
    pub ops: Slab<OpId, OpNode>,
    /// Owner counts for the two resource-bearing non-hashconsed node kinds:
    /// `Op::Placement` (graphs, tensor cells, plans) and `Op::Tensor` (user
    /// handles sharing the mutable cell).
    pub rcs: Map<OpId, u32>,
    pub graphs: Slab<GraphId, Graph>,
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

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Eq, Ord, Hash)]
pub struct KernelId(u16);

impl From<usize> for KernelId {
    fn from(value: usize) -> Self {
        KernelId(value as u16)
    }
}
impl From<KernelId> for usize {
    fn from(value: KernelId) -> usize {
        value.0 as usize
    }
}
impl SlabId for KernelId {
    const ZERO: Self = Self(0);
    const NULL: Self = Self(u16::MAX);
    fn inc(&mut self) {
        self.0 += 1;
    }
}

impl Runtime {
    pub const fn new() -> Self {
        Runtime {
            ops_hash: Map::with_hasher(BuildHasherDefault::new()),
            ops: Slab::new(),
            rcs: Map::with_hasher(BuildHasherDefault::new()),
            graphs: Slab::new(),
            kernel_map: Map::with_hasher(BuildHasherDefault::new()),
            programs: Map::with_hasher(BuildHasherDefault::new()),
            timings: Map::with_hasher(BuildHasherDefault::new()),
            plan_cache: Map::with_hasher(BuildHasherDefault::new()),
            rng: Rng::seed_from_u64(42069),
            implicit_casts: true,
            training: false,
            #[cfg(feature = "viz")]
            viz: Viz::new(),
        }
    }

    // ── resource-bearing op nodes ───────────────────────────────────────

    fn push_placement(&mut self, data: Arc<Placement>, dtype: DType, shape: OpId) -> OpId {
        let id =
            self.ops.push(OpNode { op: Op::Placement { data, dtype, shape }, class_of: OpId::NULL, next_in_class: OpId::NULL });
        self.rcs.insert(id, 0);
        id
    }

    pub(crate) fn push_tensor_cell(&mut self, op: OpId, graph: GraphId) -> OpId {
        let id = self.ops.push(OpNode { op: Op::Tensor { op, graph }, class_of: OpId::NULL, next_in_class: OpId::NULL });
        self.rcs.insert(id, 1);
        id
    }

    pub(crate) fn new_placement_tensor(&mut self, data: Arc<Placement>, dtype: DType, shape: OpId) -> OpId {
        let pid = self.push_placement(data, dtype, shape);
        self.placement_retain(pid);
        self.push_tensor_cell(pid, GraphId::NULL)
    }

    pub(crate) fn placement_retain(&mut self, pid: OpId) {
        debug_assert!(matches!(self.ops[pid].op, Op::Placement { .. }));
        *self.rcs.get_mut(&pid).expect("placement has no rc entry") += 1;
    }

    pub(crate) fn placement_release(&mut self, pid: OpId) {
        let rc = self.rcs.get_mut(&pid).expect("placement has no rc entry");
        debug_assert!(*rc > 0);
        *rc -= 1;
        if *rc == 0 {
            self.rcs.remove(&pid);
            debug_assert!(matches!(self.ops[pid].op, Op::Placement { .. }));
            self.ops.remove(pid);
        }
    }

    pub(crate) fn cell_parts(&self, tid: OpId) -> (OpId, GraphId) {
        match &self.ops[tid].op {
            Op::Tensor { op, graph } => (*op, *graph),
            other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
        }
    }

    pub(crate) fn set_cell(&mut self, tid: OpId, op: OpId, graph: GraphId) {
        match &mut self.ops[tid].op {
            Op::Tensor { op: o, graph: g } => {
                *o = op;
                *g = graph;
            }
            other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
        }
    }

    pub(crate) fn cell_is_symbolic(&self, tid: OpId) -> bool {
        let (op, graph) = self.cell_parts(tid);
        graph.is_null() && !matches!(self.ops[op].op, Op::Placement { .. })
    }

    // ── scalar/symbolic op queries ──────────────────────────────────────

    /// A variable is a same-dtype cast of its constant value.
    pub(crate) fn is_variable_op(&self, op: OpId) -> bool {
        matches!(
            &self.ops[op].op,
            Op::Cast { x, dtype } if matches!(&self.ops[*x].op, Op::Const(v) if *dtype == v.dtype())
        )
    }

    /// Post-order walk of a symbolic op tree. `Index` over a `Stack` is
    /// transparent: the selected element is the node's only child.
    pub(crate) fn symbolic_postorder(&self, roots: &[OpId]) -> Result<Vec<OpId>, OpId> {
        let mut seen: Set<OpId> = Set::default();
        let mut order = Vec::new();
        for &root in roots {
            if root.is_null() {
                continue;
            }
            let mut stack = vec![(root, false)];
            while let Some((id, done)) = stack.pop() {
                if id.is_null() {
                    continue;
                }
                if done {
                    order.push(id);
                    continue;
                }
                if !seen.insert(id) {
                    continue;
                }
                stack.push((id, true));
                match &self.ops[id].op {
                    Op::Const(_) | Op::Param { .. } => {}
                    Op::Cast { x, .. } | Op::Bitcast { x, .. } | Op::Unary { x, .. } => stack.push((*x, false)),
                    Op::Binary { x, y, .. } => {
                        stack.push((*y, false));
                        stack.push((*x, false));
                    }
                    Op::Select { cond, if_true, if_false } => {
                        stack.push((*if_false, false));
                        stack.push((*if_true, false));
                        stack.push((*cond, false));
                    }
                    Op::Stack { ops } => {
                        for &o in ops.iter().rev() {
                            stack.push((o, false));
                        }
                    }
                    Op::Index { vec, idx } => match &self.ops[*vec].op {
                        Op::Stack { ops } => stack.push((ops[*idx], false)),
                        _ => return Err(id),
                    },
                    _ => return Err(id),
                }
            }
        }
        Ok(order)
    }

    /// Host value of a scalar op tree, with `Param` classes bound to their
    /// symbolic arena expressions through `leaves`.
    pub(crate) fn eval_symbolic_op(&self, root: OpId, leaves: &Map<OpId, OpId>) -> Option<Constant> {
        if root.is_null() {
            return None;
        }
        match &self.ops[root].op {
            Op::Const(v) => return Some(*v),
            Op::Param { .. } => {
                let leaf = *leaves.get(&root)?;
                return self.eval_symbolic_op(leaf, leaves);
            }
            _ => {}
        }
        if leaves.is_empty() {
            return self.resolve_op_const(root);
        }
        let order = self.symbolic_postorder(&[root]).ok()?;
        let mut values: Map<OpId, Constant> = Map::default();
        for &id in &order {
            let value = match &self.ops[id].op {
                Op::Const(v) => *v,
                Op::Param { .. } => {
                    let leaf = *leaves.get(&id)?;
                    self.eval_symbolic_op(leaf, leaves)?
                }
                Op::Cast { x, dtype } => values[x].cast(*dtype),
                Op::Bitcast { x, dtype } => values[x].bitcast(*dtype),
                Op::Unary { x, uop } => values[x].unary(*uop),
                Op::Binary { x, y, bop } => {
                    let (a, b) = (values[x], values[y]);
                    let dt = a.dtype().least_upper_dtype(b.dtype());
                    Constant::binary(a.cast(dt), b.cast(dt), *bop)
                }
                Op::Select { cond, if_true, if_false } => match values[cond] {
                    Constant::Bool(b) => {
                        if b {
                            values[if_true]
                        } else {
                            values[if_false]
                        }
                    }
                    Constant::U8(v) => {
                        if v != 0 {
                            values[if_true]
                        } else {
                            values[if_false]
                        }
                    }
                    Constant::I32(v) => {
                        if v != 0 {
                            values[if_true]
                        } else {
                            values[if_false]
                        }
                    }
                    Constant::I64(v) => {
                        if i64::from_le_bytes(v) != 0 {
                            values[if_true]
                        } else {
                            values[if_false]
                        }
                    }
                    c => panic!("select condition is not bool: {c:?}"),
                },
                Op::Index { vec, idx } => match &self.ops[*vec].op {
                    Op::Stack { ops } => values[&ops[*idx]],
                    _ => unreachable!(),
                },
                Op::Stack { .. } => return None,
                _ => unreachable!("non-scalar node in constant evaluation"),
            };
            values.insert(id, value);
        }
        values.get(&root).copied()
    }

    /// Evaluate several symbolic op roots in one shared postorder pass,
    /// substituting `Param` classes through their symbolic leaf expressions.
    pub(crate) fn eval_symbolic_ops(&self, roots: &[OpId], leaves: &Map<OpId, OpId>) -> Option<Map<OpId, Constant>> {
        let mut out: Map<OpId, Constant> = Map::default();
        out.reserve(roots.len());
        if roots.is_empty() {
            return Some(out);
        }
        if leaves.is_empty() {
            for &root in roots {
                out.insert(root, self.resolve_op_const(root)?);
            }
            return Some(out);
        }
        let mut seen: Set<OpId> = Set::default();
        let mut order: Vec<OpId> = Vec::new();
        for &root in roots {
            if root.is_null() {
                continue;
            }
            let mut stack = vec![(root, false)];
            while let Some((id, done)) = stack.pop() {
                if id.is_null() {
                    continue;
                }
                if done {
                    order.push(id);
                    continue;
                }
                if !seen.insert(id) {
                    continue;
                }
                stack.push((id, true));
                match &self.ops[id].op {
                    Op::Const(_) => {}
                    Op::Param { .. } => {
                        let leaf = *leaves.get(&id)?;
                        stack.push((leaf, false));
                    }
                    Op::Cast { x, .. } | Op::Bitcast { x, .. } | Op::Unary { x, .. } => stack.push((*x, false)),
                    Op::Binary { x, y, .. } => {
                        stack.push((*y, false));
                        stack.push((*x, false));
                    }
                    Op::Select { cond, if_true, if_false } => {
                        stack.push((*if_false, false));
                        stack.push((*if_true, false));
                        stack.push((*cond, false));
                    }
                    Op::Stack { ops } => {
                        for &o in ops.iter().rev() {
                            stack.push((o, false));
                        }
                    }
                    Op::Index { vec, idx } => match &self.ops[*vec].op {
                        Op::Stack { ops } => stack.push((ops[*idx], false)),
                        _ => return None,
                    },
                    _ => return None,
                }
            }
        }
        let mut values: Map<OpId, Constant> = Map::default();
        values.reserve(order.len());
        for &id in &order {
            let value = match &self.ops[id].op {
                Op::Const(v) => *v,
                Op::Param { .. } => {
                    let leaf = *leaves.get(&id)?;
                    *values.get(&leaf)?
                }
                Op::Cast { x, dtype } => values[x].cast(*dtype),
                Op::Bitcast { x, dtype } => values[x].bitcast(*dtype),
                Op::Unary { x, uop } => values[x].unary(*uop),
                Op::Binary { x, y, bop } => {
                    let (a, b) = (values[x], values[y]);
                    let dt = a.dtype().least_upper_dtype(b.dtype());
                    Constant::binary(a.cast(dt), b.cast(dt), *bop)
                }
                Op::Select { cond, if_true, if_false } => match values[cond] {
                    Constant::Bool(b) => {
                        if b {
                            values[if_true]
                        } else {
                            values[if_false]
                        }
                    }
                    Constant::U8(v) => {
                        if v != 0 {
                            values[if_true]
                        } else {
                            values[if_false]
                        }
                    }
                    Constant::I32(v) => {
                        if v != 0 {
                            values[if_true]
                        } else {
                            values[if_false]
                        }
                    }
                    Constant::I64(v) => {
                        if i64::from_le_bytes(v) != 0 {
                            values[if_true]
                        } else {
                            values[if_false]
                        }
                    }
                    c => panic!("select condition is not bool: {c:?}"),
                },
                Op::Index { vec, idx } => match &self.ops[*vec].op {
                    Op::Stack { ops } => values[&ops[*idx]],
                    _ => unreachable!(),
                },
                Op::Stack { .. } => continue,
                _ => unreachable!("non-scalar node in constant evaluation"),
            };
            values.insert(id, value);
        }
        for &root in roots {
            if root.is_null() {
                continue;
            }
            out.insert(root, *values.get(&root)?);
        }
        Some(out)
    }

    /// Host value of a scalar op tree, if every leaf is a constant.
    pub(crate) fn resolve_op_const(&self, root: OpId) -> Option<Constant> {
        if root.is_null() {
            return None;
        }
        match &self.ops[root].op {
            Op::Const(v) => Some(*v),
            Op::Cast { x, dtype } => Some(self.resolve_op_const(*x)?.cast(*dtype)),
            Op::Bitcast { x, dtype } => Some(self.resolve_op_const(*x)?.bitcast(*dtype)),
            Op::Unary { x, uop } => Some(self.resolve_op_const(*x)?.unary(*uop)),
            Op::Binary { x, y, bop } => {
                let (a, b) = (self.resolve_op_const(*x)?, self.resolve_op_const(*y)?);
                let dt = a.dtype().least_upper_dtype(b.dtype());
                Some(Constant::binary(a.cast(dt), b.cast(dt), *bop))
            }
            Op::Select { cond, if_true, if_false } => {
                let take_true = match self.resolve_op_const(*cond)? {
                    Constant::Bool(b) => b,
                    Constant::U8(v) => v != 0,
                    Constant::I32(v) => v != 0,
                    Constant::I64(v) => i64::from_le_bytes(v) != 0,
                    c => panic!("select condition is not bool: {c:?}"),
                };
                self.resolve_op_const(if take_true { *if_true } else { *if_false })
            }
            Op::Index { vec, idx } => match &self.ops[*vec].op {
                Op::Stack { ops } => self.resolve_op_const(ops[*idx]),
                _ => None,
            },
            Op::Stack { .. } | Op::Param { .. } => None,
            _ => None,
        }
    }

    pub(crate) fn push_const_global(&mut self, value: Constant) -> OpId {
        self.push_op(Op::Const(value))
    }

    pub(crate) fn push_graph_op(&mut self, gid: GraphId, op: Op) -> OpId {
        let cid = self.push_op(op);
        if self.graphs.contains_id(gid) && !self.graphs[gid].ops.contains(&cid) {
            self.graphs[gid].ops.push(cid);
        }
        cid
    }

    pub(crate) fn resolve_symbolic(&self, x: OpId) -> Option<Constant> {
        if x.is_null() || !self.ops.contains_id(x) {
            return None;
        }
        let (op, graph) = self.cell_parts(x);
        if graph.is_null() && !matches!(self.ops[op].op, Op::Placement { .. }) {
            self.resolve_op_const(op)
        } else {
            None
        }
    }

    pub(crate) fn shape_class_global(&mut self, dims: Vec<OpId>) -> OpId {
        match dims.len() {
            0 => OpId::NULL,
            1 => dims[0],
            _ => self.push_op(Op::Stack { ops: dims.into_boxed_slice() }),
        }
    }

    pub(crate) fn tensor_shape_exprs(&self, x: OpId) -> Vec<OpId> {
        if x.is_null() {
            return Vec::new();
        }
        let (op, graph) = self.cell_parts(x);
        if !graph.is_null() {
            return self.class_shape(op);
        }
        match &self.ops[op].op {
            Op::Placement { shape, .. } => self.class_dims(*shape),
            Op::Stack { .. } => self.class_dims(op),
            _ => Vec::new(),
        }
    }

    pub(crate) fn resolve_symbolic_dims(&self, shape: OpId) -> Vec<Dim> {
        self.class_dims(shape)
            .into_iter()
            .map(|d| {
                self.resolve_op_const(d)
                    .and_then(|c| c.as_dim())
                    .unwrap_or_else(|| panic!("dim class {d:?} does not resolve to an integer"))
            })
            .collect()
    }

    pub(crate) fn resolve_shape(&self, x: OpId) -> Vec<Dim> {
        let dims = self.tensor_shape_exprs(x);
        let mut leaves: Map<OpId, OpId> = Map::default();
        if !x.is_null() && self.ops.contains_id(x) {
            let (_, graph) = self.cell_parts(x);
            if !graph.is_null() && self.graphs.contains_id(graph) {
                for (&cid, leaf) in &self.graphs[graph].inputs {
                    if let Leaf::Symbolic(op) = leaf {
                        leaves.insert(cid, *op);
                    }
                }
            }
        }
        dims.into_iter()
            .map(|d| {
                self.eval_symbolic_op(d, &leaves)
                    .and_then(|c| c.as_dim())
                    .unwrap_or_else(|| panic!("dim class {d:?} does not resolve to an integer"))
            })
            .collect()
    }

    fn op_has_variable(&self, root: OpId) -> bool {
        if root.is_null() {
            return false;
        }
        match &self.ops[root].op {
            Op::Const(_) => return false,
            Op::Cast { x, .. } if matches!(self.ops[*x].op, Op::Const(_)) => return true,
            _ => {}
        }
        self.symbolic_postorder(&[root]).is_ok_and(|order| order.iter().any(|&id| self.is_variable_op(id)))
    }

    fn preceded_by_reduce(&self, root: OpId) -> bool {
        let mut params = vec![root];
        let mut found = false;
        let mut seen: Set<OpId> = Set::default();
        while let Some(param) = params.pop() {
            if !seen.insert(param) {
                continue;
            }
            if let Op::Reduce { x, .. } = self.ops[param].op {
                params.clear();
                params.push(x);
                found = true;
                break;
            }
            params.extend(self.ops[param].op.parameters());
        }
        if !found {
            return false;
        }
        seen.clear();
        while let Some(param) = params.pop() {
            if !seen.insert(param) {
                continue;
            }
            if matches!(self.ops[param].op, Op::Param { .. } | Op::Reduce { .. }) {
                return true;
            }
            params.extend(self.ops[param].op.parameters());
        }
        false
    }

    fn preceded_by_compute(&self, root: OpId) -> bool {
        let mut params = vec![root];
        let mut seen: Set<OpId> = Set::default();
        let (mut has_compute, mut has_param) = (false, false);
        while let Some(param) = params.pop() {
            if !seen.insert(param) {
                continue;
            }
            match &self.ops[param].op {
                Op::Binary { .. } | Op::Unary { .. } => {
                    has_compute = true;
                    params.extend(self.ops[param].op.parameters());
                }
                Op::Param { .. } => has_param = true,
                Op::Const(_) => {}
                Op::Reshape { x, .. }
                | Op::Expand { x, .. }
                | Op::Narrow { x, .. }
                | Op::Pad { x, .. }
                | Op::Permute { x, .. }
                | Op::Flip { x, .. } => params.push(*x),
                Op::Reduce { x, .. } => {
                    has_compute = true;
                    params.push(*x);
                }
                _ => params.extend(self.ops[param].op.parameters()),
            }
        }
        has_compute && has_param
    }

    fn graph_has_live_after(&self, gid: GraphId) -> bool {
        self.graphs[gid].outputs.iter().any(|&op| self.is_after(op))
    }

    fn eager_duplicate_or_store(&mut self, x: OpId, force_store: bool) -> Result<(), ZyxError> {
        let (op, graph) = self.cell_parts(x);
        if !graph.is_null() {
            if self.graphs[graph].kind == GraphKind::Eager
                && (force_store || self.graph_has_live_after(graph) || self.preceded_by_reduce(op))
            {
                self.realize(&[x])?;
            }
        }
        Ok(())
    }

    pub(crate) fn resolve_shape_without_variables(&self, x: OpId) -> Vec<ResolvedDim> {
        let dims = self.tensor_shape_exprs(x);
        let mut leaves: Map<OpId, OpId> = Map::default();
        if !x.is_null() && self.ops.contains_id(x) {
            let (_, graph) = self.cell_parts(x);
            if !graph.is_null() && self.graphs.contains_id(graph) {
                for (&cid, leaf) in &self.graphs[graph].inputs {
                    if let Leaf::Symbolic(op) = leaf {
                        leaves.insert(cid, *op);
                    }
                }
            }
        }
        dims.into_iter()
            .map(|d| {
                if matches!(&self.ops[d].op, Op::Const(_)) {
                    return ResolvedDim::Static(
                        self.resolve_op_const(d)
                            .and_then(|c| c.as_dim())
                            .unwrap_or_else(|| panic!("dim class {d:?} does not resolve")),
                    );
                }
                if self.is_variable_op(d) {
                    return ResolvedDim::Symbolic(d);
                }
                let direct_param = matches!(&self.ops[d].op, Op::Param { .. });
                let symbolic = if direct_param {
                    leaves.get(&d).is_some_and(|op| self.op_has_variable(*op) || self.resolve_op_const(*op).is_none())
                } else {
                    let order = self
                        .symbolic_postorder(&[d])
                        .unwrap_or_else(|id| panic!("non-symbolic op in shape expression: {:?}", self.ops[id].op));
                    order.iter().any(|&id| self.is_variable_op(id))
                        || order.iter().any(|&id| {
                            matches!(&self.ops[id].op, Op::Param { .. })
                                && leaves
                                    .get(&id)
                                    .is_some_and(|op| self.op_has_variable(*op) || self.resolve_op_const(*op).is_none())
                        })
                };
                if symbolic {
                    ResolvedDim::Symbolic(d)
                } else {
                    ResolvedDim::Static(
                        self.eval_symbolic_op(d, &leaves)
                            .and_then(|c| c.as_dim())
                            .unwrap_or_else(|| panic!("dim class {d:?} does not resolve")),
                    )
                }
            })
            .collect()
    }

    /// Per-dim scalar tensors for a tensor's shape.
    pub fn shape(&mut self, x: OpId) -> Vec<OpId> {
        let (op, graph) = self.cell_parts(x);
        let dims = if !graph.is_null() && self.graphs.contains_id(graph) {
            let inputs = std::mem::take(&mut self.graphs[graph].inputs);
            let mut dims = self.class_shape(op);
            for d in &mut dims {
                *d = self.export_symbolic_op(&inputs, *d);
            }
            self.graphs[graph].inputs = inputs;
            dims
        } else {
            self.tensor_shape_exprs(x)
        };
        dims.into_iter().map(|op| self.push_tensor_cell(op, GraphId::NULL)).collect()
    }

    pub fn tensor_rank(&self, x: OpId) -> Dim {
        let (op, graph) = self.cell_parts(x);
        if !graph.is_null() {
            return self.class_rank(op) as Dim;
        }
        match &self.ops[op].op {
            Op::Placement { shape, .. } => {
                if shape.is_null() {
                    0
                } else {
                    match &self.ops[*shape].op {
                        Op::Stack { ops } => ops.len() as Dim,
                        _ => 1,
                    }
                }
            }
            Op::Stack { ops } => ops.len() as Dim,
            _ => 0,
        }
    }

    // ── basic tensor queries ─────────────────────────────────────────────

    pub fn dtype(&self, x: OpId) -> DType {
        let (op, graph) = self.cell_parts(x);
        if !graph.is_null() {
            return self.class_dtype(op);
        }
        match &self.ops[op].op {
            Op::Placement { dtype, .. } => *dtype,
            _ => self.class_dtype(op),
        }
    }

    pub(crate) fn leaf_placement(&self, x: OpId) -> Option<OpId> {
        if x.is_null() || !self.ops.contains_id(x) {
            return None;
        }
        let (op, graph) = self.cell_parts(x);
        (graph.is_null() && matches!(self.ops[op].op, Op::Placement { .. })).then_some(op)
    }

    pub(crate) fn placement_data(&self, pid: OpId) -> Arc<Placement> {
        match &self.ops[pid].op {
            Op::Placement { data, .. } => Arc::clone(data),
            other => panic!("placement node {pid:?} is not Op::Placement: {other:?}"),
        }
    }

    pub(crate) fn leaf_buffer(&self, x: OpId) -> Option<Arc<Placement>> {
        self.leaf_placement(x).map(|pid| self.placement_data(pid))
    }

    pub fn is_realized(&self, x: OpId) -> bool {
        let (op, graph) = self.cell_parts(x);
        if graph.is_null() {
            return match &self.ops[op].op {
                Op::Placement { .. } => true,
                _ => self.resolve_op_const(op).is_some(),
            };
        }
        self.graphs.get(graph).is_some_and(|g| matches!(g.inputs.get(&op), Some(Leaf::Data(_))))
    }

    pub fn is_graph(&self, x: OpId) -> bool {
        !self.cell_parts(x).1.is_null()
    }

    pub fn supports_dtype(&mut self, dtype: DType) -> DTypeCapability {
        let mut caps = DTypeCapability::none();
        for dev in Dev::all() {
            let Ok(info) = dev.info() else { continue };
            caps = caps.include(info.supports_dtype(dtype));
        }
        caps
    }

    pub fn device(&self, x: OpId) -> Dev {
        if let Some(buf) = self.leaf_buffer(x) {
            let [Shard { pool, .. }] = &buf.shards[..] else {
                todo!("multi-shard tensor device")
            };
            return match *pool {
                Pool::Host => Dev::Host,
                Pool::Disk => Dev::Auto,
                pool => Dev::all().into_iter().find(|d| d.pool() == pool).unwrap_or(Dev::Auto),
            };
        }
        Dev::Auto
    }

    // ── handle lifetime ──────────────────────────────────────────────────

    pub fn retain(&mut self, x: OpId) {
        if x.is_null() || !self.ops.contains_id(x) {
            return;
        }
        let (_, graph) = self.cell_parts(x);
        *self.rcs.get_mut(&x).expect("tensor cell has no rc entry") += 1;
        if !graph.is_null() && self.graphs.contains_id(graph) {
            self.graphs[graph].rc += 1;
        }
    }

    pub fn release(&mut self, x: OpId) {
        if x.is_null() || !self.ops.contains_id(x) {
            return;
        }
        let (op, graph) = self.cell_parts(x);
        let rc = {
            let rc = self.rcs.get_mut(&x).expect("tensor cell has no rc entry");
            debug_assert!(*rc > 0);
            *rc -= 1;
            *rc
        };
        if rc != 0 {
            if !graph.is_null() && self.graphs.contains_id(graph) {
                self.graphs[graph].rc = self.graphs[graph].rc.saturating_sub(1);
            }
            return;
        }
        self.rcs.remove(&x);
        self.ops.remove(x);
        if !graph.is_null() {
            if self.graphs.contains_id(graph) {
                if let Some(pos) = self.graphs[graph].outputs.iter().position(|&o| o == op) {
                    self.graphs[graph].outputs.remove(pos);
                }
                self.graph_rc_dec(graph);
            }
        } else if matches!(self.ops[op].op, Op::Placement { .. }) {
            self.placement_release(op);
        }
    }

    fn release_graph_inputs(&mut self, gid: GraphId) {
        let pids: Vec<OpId> = self.graphs[gid].placement_ids.values().copied().collect();
        self.graphs[gid].inputs.clear();
        self.graphs[gid].placement_ids.clear();
        for pid in pids {
            self.placement_release(pid);
        }
    }

    fn graph_rc_dec(&mut self, gid: GraphId) {
        if !self.graphs.contains_id(gid) {
            return;
        }
        self.graphs[gid].rc = self.graphs[gid].rc.saturating_sub(1);
        let (rc, kind) = (self.graphs[gid].rc, self.graphs[gid].kind);
        if rc == 0 {
            if kind == GraphKind::Eager {
                self.clear_eager_graph(gid);
            } else if kind == GraphKind::Dead {
                // Keep a tombstone so GraphId is never reused while its
                // Param classes may still be referenced in the global arena.
                self.graphs[gid].ops.clear();
                self.release_graph_inputs(gid);
                self.graphs[gid].outputs.clear();
            } else if kind == GraphKind::Tape {
                self.graphs[gid].kind = GraphKind::Dead;
                self.release_graph_inputs(gid);
            }
        }
    }

    fn clear_eager_graph(&mut self, gid: GraphId) {
        if !self.graphs.contains_id(gid) || self.graphs[gid].kind != GraphKind::Eager {
            return;
        }
        self.graphs[gid].ops.clear();
        self.release_graph_inputs(gid);
        self.graphs[gid].outputs.clear();
    }

    // ── graphs and inputs ────────────────────────────────────────────────

    pub(crate) fn new_graph(&mut self, kind: GraphKind) -> GraphId {
        self.graphs.push(Graph::new(kind))
    }

    pub(crate) fn new_graph_tape(&mut self) -> GraphId {
        let gid = self.new_graph(GraphKind::Tape);
        // One scope reference keeps the tape alive even after all user
        // handles to its inputs are dropped.
        self.graphs[gid].rc = 1;
        gid
    }

    pub fn assert_graph_alive(&self, graph_id: GraphId) {
        assert!(!graph_id.is_null(), "tape scope has ended (tensor belongs to a dead tape scope)");
        assert!(
            self.graphs.contains_id(graph_id) && self.graphs[graph_id].kind != GraphKind::Dead,
            "tape scope has ended (tensor belongs to a dead tape scope)"
        );
    }

    fn eager_graph(&mut self) -> GraphId {
        let mut live = None;
        for (gid, g) in self.graphs.iter() {
            if g.kind == GraphKind::Eager {
                if g.rc == 0 {
                    return gid;
                }
                if live.is_none() {
                    live = Some(gid);
                }
            }
        }
        live.unwrap_or_else(|| self.new_graph(GraphKind::Eager))
    }

    fn graph_input(&mut self, gid: GraphId, leaf: Leaf, dtype: DType, shape: OpId) -> OpId {
        let local = self.graphs[gid].max_input_id;
        self.graphs[gid].max_input_id += 1;
        let id = local.wrapping_shl(16) | u32::from(gid.0);
        let kind = if matches!(leaf, Leaf::Symbolic(_)) && dtype == IDX_T && shape.is_null() {
            ParamKind::Variable
        } else {
            ParamKind::Global
        };
        let op = Op::Param { dtype, kind, shape, id, bounds: 0 };
        let cid = self.push_op(op);
        self.graphs[gid].inputs.insert(cid, leaf);
        self.push_graph_op(gid, self.ops[cid].op.clone());
        cid
    }

    fn bind_data_input(&mut self, gid: GraphId, placement: OpId, data: Arc<Placement>, dtype: DType, shape: OpId) -> OpId {
        let existing = self.graphs[gid].inputs.iter().find_map(|(&cid, leaf)| match leaf {
            Leaf::Data(buf) if Arc::ptr_eq(buf, &data) && self.class_dtype(cid) == dtype => {
                if matches!(&self.ops[cid].op, Op::Param { shape: s, .. } if *s == shape)
                    || self.class_shape(cid) == self.class_dims(shape)
                {
                    Some(cid)
                } else {
                    None
                }
            }
            _ => None,
        });
        if let Some(cid) = existing {
            return cid;
        }
        let cid = self.graph_input(gid, Leaf::Data(data), dtype, shape);
        self.graphs[gid].placement_ids.insert(cid, placement);
        self.placement_retain(placement);
        cid
    }

    /// Replay a symbolic op tree into graph `gid`. Variable leaves become
    /// graph inputs bound to the variable op (with their host value kept in
    /// `Leaf::Symbolic`).
    fn import_symbolic_op(&mut self, gid: GraphId, root: OpId) -> OpId {
        if root.is_null() {
            return OpId::NULL;
        }
        if self.is_variable_op(root) {
            let dtype = self.class_dtype(root);
            if let Some((&cid, _)) = self.graphs[gid].inputs.iter().find(|(_, l)| matches!(l, Leaf::Symbolic(o) if *o == root)) {
                return cid;
            }
            return self.graph_input(gid, Leaf::Symbolic(root), dtype, OpId::NULL);
        }
        match &self.ops[root].op {
            Op::Const(v) => {
                let v = *v;
                return self.push_graph_op(gid, Op::Const(v));
            }
            Op::Param { dtype, .. } => {
                let dtype = *dtype;
                if let Some((&cid, _)) =
                    self.graphs[gid].inputs.iter().find(|(_, l)| matches!(l, Leaf::Symbolic(o) if *o == root))
                {
                    return cid;
                }
                return self.graph_input(gid, Leaf::Symbolic(root), dtype, OpId::NULL);
            }
            _ => {}
        }
        let const_stack_len = match &self.ops[root].op {
            Op::Stack { ops } if ops.iter().all(|&o| matches!(self.ops[o].op, Op::Const(_))) => Some(ops.len()),
            _ => None,
        };
        if let Some(len) = const_stack_len {
            let mut mapped = Vec::with_capacity(len);
            for i in 0..len {
                let o = match &self.ops[root].op {
                    Op::Stack { ops } => ops[i],
                    _ => unreachable!(),
                };
                let Op::Const(v) = self.ops[o].op else { unreachable!() };
                mapped.push(self.push_graph_op(gid, Op::Const(v)));
            }
            return self.push_graph_op(gid, Op::Stack { ops: mapped.into_boxed_slice() });
        }
        let order = match self.symbolic_postorder(&[root]) {
            Ok(order) => order,
            Err(id) => panic!("non-symbolic op in shape expression: {:?}", self.ops[id].op),
        };
        let mut memo: Map<OpId, OpId> = Map::default();
        for id in order {
            let mapped = if self.is_variable_op(id) {
                let dtype = self.class_dtype(id);
                if let Some((&cid, _)) = self.graphs[gid].inputs.iter().find(|(_, l)| matches!(l, Leaf::Symbolic(o) if *o == id))
                {
                    cid
                } else {
                    let shape = OpId::NULL;
                    self.graph_input(gid, Leaf::Symbolic(id), dtype, shape)
                }
            } else {
                match self.ops[id].op.clone() {
                    Op::Const(v) => self.push_graph_op(gid, Op::Const(v)),
                    Op::Param { dtype, .. } => {
                        if let Some((&cid, _)) =
                            self.graphs[gid].inputs.iter().find(|(_, l)| matches!(l, Leaf::Symbolic(o) if *o == id))
                        {
                            cid
                        } else {
                            self.graph_input(gid, Leaf::Symbolic(id), dtype, OpId::NULL)
                        }
                    }
                    Op::Cast { x, dtype } => {
                        let a = memo[&x];
                        self.push_graph_op(gid, Op::Cast { x: a, dtype })
                    }
                    Op::Bitcast { x, dtype } => {
                        let a = memo[&x];
                        self.push_graph_op(gid, Op::Bitcast { x: a, dtype })
                    }
                    Op::Unary { x, uop } => {
                        let a = memo[&x];
                        self.push_graph_op(gid, Op::Unary { x: a, uop })
                    }
                    Op::Binary { x, y, bop } => {
                        let (a, b) = (memo[&x], memo[&y]);
                        self.push_graph_op(gid, Op::Binary { x: a, y: b, bop })
                    }
                    Op::Select { cond, if_true, if_false } => {
                        let (c, t, f) = (memo[&cond], memo[&if_true], memo[&if_false]);
                        self.push_graph_op(gid, Op::Select { cond: c, if_true: t, if_false: f })
                    }
                    Op::Stack { ops } => {
                        let os: Box<[OpId]> = ops.iter().map(|o| memo[o]).collect();
                        self.push_graph_op(gid, Op::Stack { ops: os })
                    }
                    Op::Index { vec, idx } => match &self.ops[vec].op {
                        Op::Stack { ops } => memo[&ops[idx]],
                        _ => unreachable!(),
                    },
                    other => unreachable!("import_symbolic_op: {other:?}"),
                }
            };
            memo.insert(id, mapped);
        }
        memo[&root]
    }

    /// Replay a graph class expression as an arena symbolic op, substituting
    /// each bound `Param` class with its symbolic input expression.
    pub(crate) fn export_symbolic_op(&mut self, inputs: &Map<OpId, Leaf>, root: OpId) -> OpId {
        if root.is_null() {
            return OpId::NULL;
        }
        match &self.ops[root].op {
            Op::Const(v) => {
                let v = *v;
                return self.push_op(Op::Const(v));
            }
            Op::Param { .. } => {
                return match inputs.get(&root) {
                    Some(Leaf::Symbolic(op)) => *op,
                    Some(Leaf::Data(_)) => panic!("dimension param {root:?} is bound to data"),
                    None => panic!("dimension param {root:?} has no symbolic input binding"),
                };
            }
            _ => {}
        }
        let order =
            self.symbolic_postorder(&[root]).unwrap_or_else(|id| panic!("non-symbolic op in class shape: {:?}", self.ops[id].op));
        let mut memo: Map<OpId, OpId> = Map::default();
        for id in order {
            let mapped = match self.ops[id].op.clone() {
                Op::Const(v) => self.push_op(Op::Const(v)),
                Op::Param { .. } => match inputs.get(&id) {
                    Some(Leaf::Symbolic(op)) => *op,
                    Some(Leaf::Data(_)) => panic!("dimension param {id:?} is bound to data"),
                    None => panic!("dimension param {id:?} has no symbolic input binding"),
                },
                Op::Cast { x, dtype } => {
                    let x = memo[&x];
                    self.push_op(Op::Cast { x, dtype })
                }
                Op::Bitcast { x, dtype } => {
                    let x = memo[&x];
                    self.push_op(Op::Bitcast { x, dtype })
                }
                Op::Unary { x, uop } => {
                    let x = memo[&x];
                    self.push_op(Op::Unary { x, uop })
                }
                Op::Binary { x, y, bop } => {
                    let (x, y) = (memo[&x], memo[&y]);
                    self.push_op(Op::Binary { x, y, bop })
                }
                Op::Select { cond, if_true, if_false } => {
                    let (cond, if_true, if_false) = (memo[&cond], memo[&if_true], memo[&if_false]);
                    self.push_op(Op::Select { cond, if_true, if_false })
                }
                Op::Stack { ops } => {
                    let ops: Box<[OpId]> = ops.iter().map(|o| memo[o]).collect();
                    self.push_op(Op::Stack { ops })
                }
                Op::Index { vec, idx } => match &self.ops[vec].op {
                    Op::Stack { ops } => memo[&ops[idx]],
                    _ => unreachable!(),
                },
                other => unreachable!("export_symbolic_op: {other:?}"),
            };
            memo.insert(id, mapped);
        }
        memo[&root]
    }

    fn import_shape(&mut self, gid: GraphId, shape: OpId) -> OpId {
        if shape.is_null() {
            OpId::NULL
        } else {
            self.import_symbolic_op(gid, shape)
        }
    }

    fn merge_graph(&mut self, dst: GraphId, src: GraphId) {
        if dst == src {
            return;
        }
        let src_kind = self.graphs[src].kind;
        assert!(src_kind != GraphKind::Dead, "tape scope has ended (tensor belongs to a dead tape scope)");
        if src_kind == GraphKind::Tape && self.graphs[dst].kind == GraphKind::Tape {
            panic!("tensor belongs to a different tape scope");
        }
        let n = self.graphs[src].ops.len();
        for i in 0..n {
            let cid = self.graphs[src].ops[i];
            // Compiled backend kernels are artifacts of the graph that
            // compiled them: when an eager graph is merged into a tape, the
            // tape must fuse its own kernels for the structural classes, not
            // inherit the eager graph's already-compiled Program outputs.
            if matches!(self.ops[cid].op, Op::Program { .. }) {
                continue;
            }
            if !self.graphs[dst].ops.contains(&cid) {
                self.graphs[dst].ops.push(cid);
            }
        }
        // Merging an eager graph into a tape copies its ops/inputs without
        // re-homing the eager tensors: they remain usable on their own graph,
        // while the tape sees the same globally hashconsed classes.
        if src_kind == GraphKind::Eager && self.graphs[dst].kind == GraphKind::Tape {
            let src_inputs = std::mem::take(&mut self.graphs[src].inputs);
            let src_pids = self.graphs[src].placement_ids.clone();
            for (cid, leaf) in &src_inputs {
                if !self.graphs[dst].inputs.contains_key(cid) {
                    self.graphs[dst].inputs.insert(*cid, leaf.clone());
                    if let Some(&pid) = src_pids.get(cid) {
                        self.graphs[dst].placement_ids.insert(*cid, pid);
                        self.placement_retain(pid);
                    }
                }
            }
            self.graphs[src].inputs = src_inputs;
            return;
        }
        let src_inputs = std::mem::take(&mut self.graphs[src].inputs);
        let mut src_pids = std::mem::take(&mut self.graphs[src].placement_ids);
        for (cid, leaf) in src_inputs {
            if !self.graphs[dst].inputs.contains_key(&cid) {
                self.graphs[dst].inputs.insert(cid, leaf);
                if let Some(pid) = src_pids.remove(&cid) {
                    self.graphs[dst].placement_ids.insert(cid, pid);
                }
            } else if let Some(pid) = src_pids.remove(&cid) {
                self.placement_release(pid);
            }
        }
        for (_, pid) in src_pids {
            self.placement_release(pid);
        }
        let src_outputs = std::mem::take(&mut self.graphs[src].outputs);
        self.graphs[dst].outputs.extend(src_outputs);
        let moved_cells: Vec<(OpId, u32)> = self
            .ops
            .iter()
            .filter_map(|(id, node)| match node.op {
                Op::Tensor { graph, .. } if graph == src => Some((id, *self.rcs.get(&id).expect("cell rc missing"))),
                _ => None,
            })
            .collect();
        let mut moved_handles = 0u32;
        for (cid, rc) in moved_cells {
            if let Op::Tensor { graph, .. } = &mut self.ops[cid].op {
                *graph = dst;
            }
            moved_handles += rc;
        }
        if self.graphs.contains_id(dst) {
            self.graphs[dst].rc += moved_handles;
        }
        if self.graphs.contains_id(src) {
            self.graphs[src].rc = self.graphs[src].rc.saturating_sub(moved_handles);
            if src_kind == GraphKind::Eager && self.graphs[src].rc == 0 {
                self.clear_eager_graph(src);
            }
        }
    }

    /// Attach a tensor to a tape graph as a graph tensor (input binding).
    pub(crate) fn attach_to_graph(&mut self, tid: OpId, gid: GraphId) -> Result<OpId, ZyxError> {
        self.assert_graph_alive(gid);
        let (op, graph) = self.cell_parts(tid);
        if !graph.is_null() {
            if graph == gid {
                return Ok(op);
            }
            if self.graphs[graph].kind == GraphKind::Tape {
                panic!("tensor belongs to a different tape scope");
            }
            self.realize(&[tid])?;
            return self.attach_to_graph(tid, gid);
        }
        let rc = *self.rcs.get(&tid).expect("tensor cell has no rc entry");
        if matches!(self.ops[op].op, Op::Placement { .. }) {
            let (data, dtype, shape) = match &self.ops[op].op {
                Op::Placement { data, dtype, shape } => (Arc::clone(data), *dtype, *shape),
                _ => unreachable!(),
            };
            let existing = self.graphs[gid].inputs.iter().find_map(|(&cid, leaf)| match leaf {
                Leaf::Data(buf)
                    if Arc::ptr_eq(buf, &data)
                        && matches!(&self.ops[cid].op, Op::Param { dtype: d, shape: s, .. } if *d == dtype && *s == shape) =>
                {
                    Some(cid)
                }
                _ => None,
            });
            let cid = if let Some(cid) = existing {
                cid
            } else {
                let shape_cls = self.import_shape(gid, shape);
                self.bind_data_input(gid, op, data, dtype, shape_cls)
            };
            self.set_cell(tid, cid, gid);
            self.placement_release(op);
            self.graphs[gid].rc += rc;
            self.graphs[gid].outputs.push(cid);
            return Ok(cid);
        }
        let cid = self.import_symbolic_op(gid, op);
        self.set_cell(tid, cid, gid);
        self.graphs[gid].rc += rc;
        self.graphs[gid].outputs.push(cid);
        Ok(cid)
    }

    pub(crate) fn operand_class(&mut self, gid: GraphId, x: OpId) -> Result<OpId, ZyxError> {
        let (op, graph) = self.cell_parts(x);
        if !graph.is_null() {
            self.assert_graph_alive(graph);
            if graph == gid {
                return Ok(op);
            }
            self.merge_graph(gid, graph);
            return Ok(op);
        }
        if matches!(self.ops[op].op, Op::Placement { .. }) {
            let (data, dtype, shape) = match &self.ops[op].op {
                Op::Placement { data, dtype, shape } => (Arc::clone(data), *dtype, *shape),
                _ => unreachable!(),
            };
            let existing = self.graphs[gid].inputs.iter().find_map(|(&cid, leaf)| match leaf {
                Leaf::Data(buf)
                    if Arc::ptr_eq(buf, &data)
                        && matches!(&self.ops[cid].op, Op::Param { dtype: d, shape: s, .. } if *d == dtype && *s == shape) =>
                {
                    Some(cid)
                }
                _ => None,
            });
            if let Some(cid) = existing {
                return Ok(cid);
            }
            let shape_cls = self.import_shape(gid, shape);
            return Ok(self.bind_data_input(gid, op, data, dtype, shape_cls));
        }
        Ok(self.import_symbolic_op(gid, op))
    }

    fn target_graph(&mut self, xs: &[OpId]) -> GraphId {
        let mut tape = None;
        let mut other = None;
        for &x in xs {
            let (_, graph) = self.cell_parts(x);
            if !graph.is_null() {
                self.assert_graph_alive(graph);
                match self.graphs[graph].kind {
                    GraphKind::Tape => {
                        if let Some(t) = tape {
                            assert_eq!(t, graph, "tensor belongs to a different tape scope");
                        }
                        tape = Some(graph);
                    }
                    GraphKind::Eager | GraphKind::Dead => {
                        if other.is_none() {
                            other = Some(graph);
                        }
                    }
                }
            }
        }
        tape.or(other).unwrap_or_else(|| self.eager_graph())
    }

    /// Push an elementwise binary node, expanding scalar operands first.
    pub(crate) fn push_binary_node(&mut self, gid: GraphId, x: OpId, y: OpId, bop: BOp) -> OpId {
        let (rx, ry) = (self.class_rank(x), self.class_rank(y));
        let (x, y) = match (rx, ry) {
            (_, 0) if rx > 0 => {
                let shape = self.shape_class_global(self.class_shape(x));
                let y = self.push_graph_op(gid, Op::Expand { x: y, shape });
                (x, y)
            }
            (0, _) if ry > 0 => {
                let shape = self.shape_class_global(self.class_shape(y));
                let x = self.push_graph_op(gid, Op::Expand { x, shape });
                (x, y)
            }
            _ => (x, y),
        };
        self.push_graph_op(gid, Op::Binary { x, y, bop })
    }

    pub(crate) fn new_graph_tensor(&mut self, gid: GraphId, op: OpId) -> OpId {
        self.graphs[gid].rc += 1;
        self.graphs[gid].outputs.push(op);
        self.push_tensor_cell(op, gid)
    }

    fn finish_op(&mut self, gid: GraphId, op: OpId) -> OpId {
        self.new_graph_tensor(gid, op)
    }

    fn tensor_op(&mut self, x: OpId) -> Result<(GraphId, OpId), ZyxError> {
        let (op, graph) = self.cell_parts(x);
        if graph.is_null() && !matches!(self.ops[op].op, Op::Placement { .. }) {
            let gid = self.eager_graph();
            let cid = self.import_symbolic_op(gid, op);
            return Ok((gid, cid));
        }
        let gid = self.target_graph(&[x]);
        let cid = self.operand_class(gid, x)?;
        Ok((gid, cid))
    }

    // ── leaf constructors ────────────────────────────────────────────────
    pub fn new_constant_tensor(&mut self, value: Constant) -> OpId {
        let op = self.push_op(Op::Const(value));
        self.push_tensor_cell(op, GraphId::NULL)
    }

    pub fn new_variable_tensor<T: Scalar>(&mut self, x: T) -> OpId {
        let value = Constant::new(x);
        let c = self.push_op(Op::Const(value));
        let op = self.push_op(Op::Cast { x: c, dtype: value.dtype() });
        self.push_tensor_cell(op, GraphId::NULL)
    }

    pub fn new_full(&mut self, shape: OpId, value: Constant) -> OpId {
        let x = self.new_constant_tensor(value);
        if shape.is_null() {
            return x;
        }
        let expanded = self.expand(x, shape).unwrap();
        self.release(x);
        expanded
    }

    #[allow(clippy::boxed_local)]
    pub fn new_host_tensor<T: Scalar>(&mut self, shape: OpId, data: Box<[T]>) -> Result<OpId, ZyxError> {
        if data.len() == 1 && shape.is_null() {
            return Ok(self.new_constant_tensor(Constant::new(data[0])));
        }
        let dtype = T::dtype();
        let bytes = (data.len() * dtype.bit_size() as usize).div_ceil(8);
        let alloc_bytes = bytes + dtype.bit_size() as usize / 8;
        let buf_id = Pool::Host.allocate(alloc_bytes as Dim)?;
        let buffer = Arc::new(Placement { shards: vec![Shard { pool: Pool::Host, chunk: buf_id, offset: 0, len: bytes }] });
        {
            let dst = Pool::Host.buffer_ptr_mut(buf_id);
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), dst, bytes);
                std::ptr::write_bytes(dst.add(bytes), 0, alloc_bytes - bytes);
            }
        }
        let shape_id = self.shape_class_global(self.tensor_shape_exprs(shape));
        Ok(self.new_placement_tensor(buffer, dtype, shape_id))
    }

    pub fn new_disk_tensor(&mut self, shape: OpId, dtype: DType, path: &Path, offset_bytes: u64) -> Result<OpId, ZyxError> {
        let shape_id = self.shape_class_global(self.tensor_shape_exprs(shape));
        let resolved = self.resolve_symbolic_dims(shape_id);
        let bytes: Dim = ((resolved.iter().product::<Dim>() * dtype.bit_size() as Dim) + 7) / 8;
        let buffer = Arc::new(Placement {
            shards: vec![Shard {
                pool: Pool::Disk,
                chunk: Pool::Disk.disk_buffer_from_path(bytes, path, offset_bytes),
                offset: 0,
                len: bytes as usize,
            }],
        });
        Ok(self.new_placement_tensor(buffer, dtype, shape_id))
    }

    pub(crate) fn new_eager_tensor_from_parts(&mut self, shape: OpId, dtype: DType, data: Arc<Placement>) -> OpId {
        self.new_placement_tensor(data, dtype, shape)
    }

    // ── tensor operations ────────────────────────────────────────────────

    pub fn unary(&mut self, x: OpId, uop: UOp) -> OpId {
        if self.cell_is_symbolic(x) {
            let op = self.cell_parts(x).0;
            let o = self.push_op(Op::Unary { x: op, uop });
            return self.push_tensor_cell(o, GraphId::NULL);
        }
        let (gid, a) = self.tensor_op(x).unwrap();
        let o = self.push_graph_op(gid, Op::Unary { x: a, uop });
        self.finish_op(gid, o)
    }

    pub fn binary(&mut self, x: OpId, y: OpId, bop: BOp) -> Result<OpId, ZyxError> {
        if self.cell_is_symbolic(x) && self.cell_is_symbolic(y) {
            let (a, b) = (self.cell_parts(x).0, self.cell_parts(y).0);
            let o = self.push_op(Op::Binary { x: a, y: b, bop });
            return Ok(self.push_tensor_cell(o, GraphId::NULL));
        }
        for tid in [x, y] {
            let (_, graph) = self.cell_parts(tid);
            if !graph.is_null() && self.graphs[graph].kind == GraphKind::Eager && self.graph_has_live_after(graph) {
                self.realize(&[tid])?;
            }
        }
        let gid = self.target_graph(&[x, y]);
        let a = self.operand_class(gid, x)?;
        let b = self.operand_class(gid, y)?;
        let o = self.push_binary_node(gid, a, b, bop);
        Ok(self.finish_op(gid, o))
    }

    pub fn select(&mut self, cond: OpId, if_true: OpId, if_false: OpId) -> Result<OpId, ZyxError> {
        if self.cell_is_symbolic(cond) && self.cell_is_symbolic(if_true) && self.cell_is_symbolic(if_false) {
            let (c, t, f) = (self.cell_parts(cond).0, self.cell_parts(if_true).0, self.cell_parts(if_false).0);
            let o = self.push_op(Op::Select { cond: c, if_true: t, if_false: f });
            return Ok(self.push_tensor_cell(o, GraphId::NULL));
        }
        for tid in [cond, if_true, if_false] {
            let (_, graph) = self.cell_parts(tid);
            if !graph.is_null() && self.graphs[graph].kind == GraphKind::Eager && self.graph_has_live_after(graph) {
                self.realize(&[tid])?;
            }
        }
        let gid = self.target_graph(&[cond, if_true, if_false]);
        let c = self.operand_class(gid, cond)?;
        let t = self.operand_class(gid, if_true)?;
        let f = self.operand_class(gid, if_false)?;
        let o = self.push_graph_op(gid, Op::Select { cond: c, if_true: t, if_false: f });
        Ok(self.finish_op(gid, o))
    }

    pub fn cast(&mut self, x: OpId, dtype: DType) -> OpId {
        if self.dtype(x) == dtype {
            self.retain(x);
            return x;
        }
        if self.cell_is_symbolic(x) {
            let op = self.cell_parts(x).0;
            let o = match self.resolve_op_const(op) {
                Some(c) => {
                    let value = c.cast(dtype);
                    self.push_op(Op::Const(value))
                }
                None => self.push_op(Op::Cast { x: op, dtype }),
            };
            return self.push_tensor_cell(o, GraphId::NULL);
        }
        let (gid, a) = self.tensor_op(x).unwrap();
        let o = self.push_graph_op(gid, Op::Cast { x: a, dtype });
        self.finish_op(gid, o)
    }

    pub fn bitcast(&mut self, x: OpId, dtype: DType) -> OpId {
        if self.cell_is_symbolic(x) {
            let op = self.cell_parts(x).0;
            let o = self.push_op(Op::Bitcast { x: op, dtype });
            return self.push_tensor_cell(o, GraphId::NULL);
        }
        let (gid, a) = self.tensor_op(x).unwrap();
        let o = self.push_graph_op(gid, Op::Bitcast { x: a, dtype });
        self.finish_op(gid, o)
    }

    pub fn move_to_device(&mut self, x: OpId, device: Dev) -> Result<OpId, ZyxError> {
        let (_target, graph) = self.cell_parts(x);
        if !graph.is_null() && self.graphs[graph].kind == GraphKind::Eager {
            self.realize(&[x])?;
        }
        let (target, graph) = self.cell_parts(x);
        if graph.is_null() && !matches!(self.ops[target].op, Op::Placement { .. }) {
            self.retain(x);
            return Ok(x);
        }
        if !graph.is_null() {
            self.assert_graph_alive(graph);
            let o = self.push_graph_op(graph, Op::ToDevice { x: target, device, time: 0 });
            return Ok(self.finish_op(graph, o));
        }
        let (data, dtype, shape) = match &self.ops[target].op {
            Op::Placement { data, dtype, shape } => (Arc::clone(data), *dtype, *shape),
            other => panic!("move_to_device: non-leaf target {other:?}"),
        };
        if device.is_tt_layout() && !self.device(x).is_tt_layout() {
            let h = self.move_to_device(x, Dev::Host)?;
            let shape_dims = self.resolve_shape(h);
            let h_dtype = self.dtype(h);
            let buf = self.leaf_buffer(h).expect("to_device: host-staged tensor has no buffer");
            let placed = device.tilize(self, &buf, &shape_dims, dtype)?;
            self.release(h);
            return Ok(self.new_placement_tensor(placed, h_dtype, shape));
        }
        let dst_pool = device.pool();
        let [src_shard] = &data.shards[..] else {
            todo!("multi-shard to_device")
        };
        if src_shard.pool == dst_pool {
            self.retain(x);
            return Ok(x);
        }
        if let Some(src_dev) = src_shard.pool.tt_layout_device() {
            let shape_dims = self.resolve_shape(x);
            let placed = src_dev.untilize(self, &data, &shape_dims, dtype, dst_pool)?;
            return Ok(self.new_placement_tensor(placed, dtype, shape));
        }
        let bytes = src_shard.len as Dim;
        let chunk = dst_pool.allocate(bytes)?;
        let placed = Arc::new(Placement { shards: vec![Shard { pool: dst_pool, chunk, offset: 0, len: bytes as usize }] });
        crate::backend::copy_to_placement(&data, &placed, bytes)?;
        Ok(self.new_placement_tensor(placed, dtype, shape))
    }

    pub fn contiguous(&mut self, x: OpId) -> Result<OpId, ZyxError> {
        let (op, graph) = self.cell_parts(x);
        if graph.is_null() {
            return Ok({
                self.retain(x);
                x
            });
        }
        if self.graphs[graph].kind == GraphKind::Tape {
            let o = self.push_graph_op(graph, Op::Contiguous { x: op });
            Ok(self.finish_op(graph, o))
        } else {
            self.realize(&[x])?;
            self.retain(x);
            Ok(x)
        }
    }

    pub fn detach(&mut self, x: OpId) -> Result<OpId, ZyxError> {
        let (op, graph) = self.cell_parts(x);
        if graph.is_null() {
            return Err(ZyxError::DetachError(format!("detach on non-graph tensor {x}").into()));
        }
        let o = self.push_graph_op(graph, Op::Detach { x: op });
        Ok(self.finish_op(graph, o))
    }

    pub fn reduce_last_axis(&mut self, x: OpId, rop: BOp) -> Result<OpId, ZyxError> {
        self.eager_duplicate_or_store(x, false)?;
        let (gid, a) = self.tensor_op(x)?;
        let dims = self.class_shape(a);
        let reduce_axis = *dims.last().expect("reduce_last_axis of scalar");
        let o = self.push_graph_op(gid, Op::Reduce { x: a, rop, reduce_axis });
        Ok(self.finish_op(gid, o))
    }

    pub(crate) fn dim_op(&self, x: OpId) -> OpId {
        if self.cell_is_symbolic(x) {
            self.cell_parts(x).0
        } else {
            panic!("shape argument must be symbolic")
        }
    }

    pub fn reshape(&mut self, x: OpId, shape_id: OpId) -> Result<OpId, ZyxError> {
        let shape_op = self.shape_class_global(self.tensor_shape_exprs(shape_id));
        if self.resolve_shape(x) == self.resolve_symbolic_dims(shape_op) {
            self.retain(x);
            return Ok(x);
        }
        let (target, graph) = self.cell_parts(x);
        if graph.is_null()
            && let Op::Placement { data, dtype, .. } = &self.ops[target].op
        {
            let (data, dtype) = (Arc::clone(data), *dtype);
            return Ok(self.new_placement_tensor(data, dtype, shape_op));
        }
        self.eager_duplicate_or_store(x, false)?;
        let (gid, a) = self.tensor_op(x)?;
        let shape = self.import_shape(gid, shape_op);
        let o = self.push_graph_op(gid, Op::Reshape { x: a, shape });
        Ok(self.finish_op(gid, o))
    }

    pub fn expand(&mut self, x: OpId, shape_id: OpId) -> Result<OpId, ZyxError> {
        let shape_op = self.shape_class_global(self.tensor_shape_exprs(shape_id));
        let (op, graph) = self.cell_parts(x);
        let force_store = !graph.is_null() && self.graphs[graph].kind == GraphKind::Eager && self.preceded_by_compute(op);
        self.eager_duplicate_or_store(x, force_store)?;
        let (gid, a) = self.tensor_op(x)?;
        let shape = self.import_shape(gid, shape_op);
        let o = self.push_graph_op(gid, Op::Expand { x: a, shape });
        Ok(self.finish_op(gid, o))
    }

    pub fn permute(&mut self, x: OpId, axes: Vec<UAxis>) -> OpId {
        let rank = self.tensor_rank(x);
        if axes.iter().copied().eq(0..rank as UAxis) {
            self.retain(x);
            return x;
        }
        self.eager_duplicate_or_store(x, false).unwrap();
        let (gid, a) = self.tensor_op(x).unwrap();
        let o = self.push_graph_op(gid, Op::Permute { x: a, axes: crate::types::TinyVec::new(&axes) });
        self.finish_op(gid, o)
    }

    pub fn pad_zeros(&mut self, x: OpId, axis: UAxis, lp: OpId, len: OpId) -> OpId {
        let lp_op = self.dim_op(lp);
        let len_op = self.dim_op(len);
        let len_const = self
            .resolve_op_const(len_op)
            .and_then(|c| c.as_dim())
            .expect("pad_zeros: eager-arm len bound must be a resolvable scalar");
        let grows = len_const > self.resolve_shape(x)[axis as usize];
        let (op, graph) = self.cell_parts(x);
        let force_store =
            grows && !graph.is_null() && self.graphs[graph].kind == GraphKind::Eager && self.preceded_by_compute(op);
        self.eager_duplicate_or_store(x, force_store).unwrap();
        let (gid, a) = self.tensor_op(x).unwrap();
        let lp = self.import_symbolic_op(gid, lp_op);
        let len = self.import_symbolic_op(gid, len_op);
        let o = self.push_graph_op(gid, Op::Pad { x: a, axis, lp, len });
        self.finish_op(gid, o)
    }

    pub fn narrow(&mut self, x: OpId, axis: UAxis, start: OpId, len: OpId) -> OpId {
        self.eager_duplicate_or_store(x, false).unwrap();
        let (gid, a) = self.tensor_op(x).unwrap();
        let start_op = self.dim_op(start);
        let len_op = self.dim_op(len);
        let start = self.import_symbolic_op(gid, start_op);
        let len = self.import_symbolic_op(gid, len_op);
        let o = self.push_graph_op(gid, Op::Narrow { x: a, axis, start, len });
        self.finish_op(gid, o)
    }

    pub fn flip(&mut self, x: OpId, axes: Vec<UAxis>) -> Result<OpId, ZyxError> {
        self.eager_duplicate_or_store(x, false)?;
        let (gid, a) = self.tensor_op(x)?;
        let o = self.push_graph_op(gid, Op::Flip { x: a, axes: crate::types::TinyVec::new(&axes) });
        Ok(self.finish_op(gid, o))
    }

    pub(super) fn stack(&mut self, tensors: &[OpId]) -> Result<OpId, ZyxError> {
        if tensors.is_empty() {
            return Err(ZyxError::shape_error("stack of empty tensor list".into()));
        }
        if tensors.iter().all(|&t| self.cell_is_symbolic(t)) {
            let ops: Box<[OpId]> = tensors.iter().map(|&t| self.dim_op(t)).collect();
            let o = self.push_op(Op::Stack { ops });
            return Ok(self.push_tensor_cell(o, GraphId::NULL));
        }
        for &t in tensors {
            self.eager_duplicate_or_store(t, false)?;
        }
        let gid = self.target_graph(tensors);
        let mut ops = Vec::with_capacity(tensors.len());
        for &t in tensors {
            ops.push(self.operand_class(gid, t)?);
        }
        let _ = self.push_op(Op::Const(Constant::idx(ops.len() as i64)));
        let o = self.push_graph_op(gid, Op::Stack { ops: ops.into_boxed_slice() });
        Ok(self.finish_op(gid, o))
    }

    fn view_base(&self, mut op: OpId) -> OpId {
        loop {
            match &self.ops[op].op {
                Op::Reshape { x, .. }
                | Op::Permute { x, .. }
                | Op::Pad { x, .. }
                | Op::Expand { x, .. }
                | Op::Flip { x, .. }
                | Op::Narrow { x, .. } => op = *x,
                _ => return op,
            }
        }
    }

    pub fn assign(&mut self, dst: OpId, src: OpId) -> Result<(), ZyxError> {
        if dst == src {
            return Err(ZyxError::shape_error(format!("assign: src and dst are the same tensor {dst}").into()));
        }
        let dst_dtype = self.dtype(dst);
        let src_dtype = self.dtype(src);
        if dst_dtype != src_dtype {
            return Err(ZyxError::DTypeError(format!("assign dtype mismatch: dst={dst_dtype}, src={src_dtype}").into()));
        }
        let dst_shape = self.resolve_shape(dst);
        let src_shape = self.resolve_shape(src);
        if dst_shape != src_shape {
            return Err(ZyxError::shape_error(format!("assign shape mismatch: dst={dst_shape:?}, src={src_shape:?}").into()));
        }
        let (op, graph) = self.cell_parts(dst);
        if !graph.is_null() {
            self.assert_graph_alive(graph);
            let src_op = self.attach_to_graph(src, graph)?;
            let base = self.view_base(op);
            let has_base = matches!(self.ops[base].op, Op::Param { .. } | Op::After { .. });
            if !has_base {
                if self.graphs[graph].kind == GraphKind::Eager {
                    return Err(ZyxError::shape_error(
                        "assign: dst view has no materialized base; call `.contiguous()` on the base first".into(),
                    ));
                }
                self.set_cell(dst, src_op, graph);
                return Ok(());
            }
            let store = self.push_graph_op(graph, Op::Store { dst: op, dst_idx: OpId::NULL, src: src_op });
            let after = self.push_graph_op(graph, Op::After { x: base, dep: store });
            let affected: Vec<OpId> = self
                .ops
                .iter()
                .filter_map(|(tid, node)| match node.op {
                    Op::Tensor { graph: g, op: o } if g == graph && o == base => Some(tid),
                    _ => None,
                })
                .collect();
            for tid in affected {
                self.set_cell(tid, after, graph);
            }
            let dst_new = if op == base {
                after
            } else {
                self.replay_view_over(op, base, after)
            };
            self.set_cell(dst, dst_new, graph);
            if self.graphs[graph].kind == GraphKind::Eager {
                self.realize(&[dst])?;
            }
            return Ok(());
        }
        if let Some(dst_pid) = self.leaf_placement(dst) {
            let data = self.placement_data(dst_pid);
            let (_, src_graph) = self.cell_parts(src);
            if !src_graph.is_null() {
                self.assert_graph_alive(src_graph);
                if self.graphs[src_graph].kind == GraphKind::Tape {
                    panic!("assign: src belongs to an active tape scope");
                }
                self.realize(&[src])?;
            }
            if let Some(src_buf) = self.leaf_buffer(src) {
                let elems: Dim = dst_shape.iter().product();
                let bytes = elems * dst_dtype.bit_size() as Dim / 8;
                crate::backend::copy_to_placement(&src_buf, &data, bytes)?;
                return Ok(());
            }
            if let Some(value) = self.resolve_symbolic(src) {
                if dst_shape.is_empty() {
                    let vb = value.cast(dst_dtype).to_le_bytes();
                    let tmp_id = Pool::Host.allocate(vb.len() as Dim)?;
                    {
                        let dstp = Pool::Host.buffer_ptr_mut(tmp_id);
                        unsafe { std::ptr::copy_nonoverlapping(vb.as_ptr(), dstp, vb.len()) };
                    }
                    let tmp =
                        Arc::new(Placement { shards: vec![Shard { pool: Pool::Host, chunk: tmp_id, offset: 0, len: vb.len() }] });
                    crate::backend::copy_to_placement(&tmp, &data, vb.len() as Dim)?;
                    return Ok(());
                }
                return Err(ZyxError::shape_error("assign: cannot assign scalar symbolic to non-scalar dst".into()));
            }
            // Fall back to an eager graph store into the leaf buffer.
            let gid = self.eager_graph();
            let dst_shape_op = self.shape_class_global(self.tensor_shape_exprs(dst));
            let dst_op = self.bind_data_input(gid, dst_pid, data, dst_dtype, dst_shape_op);
            let src_op = self.operand_class(gid, src)?;
            let store = self.push_graph_op(gid, Op::Store { dst: dst_op, dst_idx: OpId::NULL, src: src_op });
            let after = self.push_graph_op(gid, Op::After { x: dst_op, dep: store });
            let tmp = self.finish_op(gid, after);
            self.realize(&[tmp])?;
            self.release(tmp);
            return Ok(());
        }
        Err(ZyxError::shape_error("cannot assign to a symbolic tensor".into()))
    }

    /// Realize the given tensors, converting graph rows to buffer leaves or
    /// symbolic values. This is the single realization entry point.
    pub fn realize(&mut self, tids: &[OpId]) -> Result<(), ZyxError> {
        let mut seen_gids: Vec<GraphId> = Vec::new();
        for &first in tids {
            if first.is_null() || !self.ops.contains_id(first) {
                continue;
            }
            let (_, gid) = self.cell_parts(first);
            if gid.is_null() {
                continue;
            }
            self.assert_graph_alive(gid);
            if tids.len() > 1 {
                if seen_gids.contains(&gid) {
                    continue;
                }
                seen_gids.push(gid);
            }
            let mut output_set: BTreeSet<OpId> = BTreeSet::new();
            for &tid in tids {
                if tid.is_null() || !self.ops.contains_id(tid) {
                    continue;
                }
                let (op, graph) = self.cell_parts(tid);
                if graph != gid {
                    continue;
                }
                if let Some(leaf) = self.graphs[gid].inputs.get(&op).cloned() {
                    self.restore_input_row(tid, gid, op, leaf);
                    continue;
                }
                output_set.insert(op);
            }
            // Any live After row in this graph is a side-effecting assign
            // target and must be realized with the requested outputs.
            let has_after = self.graphs[gid].ops.iter().any(|&op| self.is_after(op));
            let after_rows: Vec<(OpId, OpId)> = if has_after {
                self.ops
                    .iter()
                    .filter_map(|(tid, node)| match node.op {
                        Op::Tensor { graph, op } if graph == gid && !tids.contains(&tid) && self.is_after(op) => Some((tid, op)),
                        _ => None,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            for &(_, op) in &after_rows {
                output_set.insert(op);
            }
            if output_set.is_empty() {
                self.maybe_finish_eager(gid);
                continue;
            }
            let key = self.plan_cache_key(gid, &output_set);
            if !self.plan_cache.contains_key(&key) {
                let plan = self.compile_graph(gid, &output_set)?;
                self.plan_cache.insert(key, plan);
            }
            let out = {
                let plan = self.plan_cache.get(&key).expect("plan just inserted");
                plan.replay(self, &Map::default())?
            };
            let graph_inputs = std::mem::take(&mut self.graphs[gid].inputs);
            for &tid in tids.iter().chain(after_rows.iter().map(|(tid, _)| tid)) {
                if tid.is_null() || !self.ops.contains_id(tid) {
                    continue;
                }
                let (op, graph) = self.cell_parts(tid);
                if graph != gid {
                    continue;
                }
                let Some(buf) = out.get(&op) else { continue };
                let rc = *self.rcs.get(&tid).expect("tensor cell has no rc entry");
                let dtype = self.class_dtype(op);
                let mut dims = self.class_shape(op);
                for d in &mut dims {
                    *d = self.export_symbolic_op(&graph_inputs, *d);
                }
                let shape = self.shape_class_global(dims);
                let pid = self.push_placement(Arc::clone(buf), dtype, shape);
                self.placement_retain(pid);
                self.set_cell(tid, pid, GraphId::NULL);
                if let Some(pos) = self.graphs[gid].outputs.iter().position(|&o| o == op) {
                    self.graphs[gid].outputs.remove(pos);
                }
                for _ in 0..rc {
                    self.graph_rc_dec(gid);
                }
            }
            if self.graphs.contains_id(gid) && self.graphs[gid].rc > 0 {
                self.graphs[gid].inputs = graph_inputs;
            }
            self.maybe_finish_eager(gid);
        }
        Ok(())
    }

    fn restore_input_row(&mut self, tid: OpId, gid: GraphId, op: OpId, leaf: Leaf) {
        if tid.is_null() || !self.ops.contains_id(tid) {
            return;
        }
        let (_, graph) = self.cell_parts(tid);
        if graph != gid {
            return;
        }
        let rc = *self.rcs.get(&tid).expect("tensor cell has no rc entry");
        match leaf {
            Leaf::Data(_) => {
                let pid = *self.graphs[gid].placement_ids.get(&op).expect("data input has no placement op");
                self.placement_retain(pid);
                self.set_cell(tid, pid, GraphId::NULL);
            }
            Leaf::Symbolic(sop) => {
                self.set_cell(tid, sop, GraphId::NULL);
            }
        }
        if let Some(pos) = self.graphs[gid].outputs.iter().position(|&o| o == op) {
            self.graphs[gid].outputs.remove(pos);
        }
        for _ in 0..rc {
            self.graph_rc_dec(gid);
        }
    }

    fn maybe_finish_eager(&mut self, gid: GraphId) {
        if self.graphs.contains_id(gid) && self.graphs[gid].kind == GraphKind::Eager && self.graphs[gid].rc == 0 {
            self.clear_eager_graph(gid);
        }
    }

    /// Finish a tape scope after realize/drop: deaden the graph, restore
    /// input tensor rows to their leaf/symbolic form and drop the scope ref.
    pub(crate) fn finish_tape(&mut self, gid: GraphId) {
        if !self.graphs.contains_id(gid) {
            return;
        }
        let tids: Vec<OpId> = self
            .ops
            .iter()
            .filter_map(|(tid, node)| match node.op {
                Op::Tensor { graph, .. } if graph == gid => Some(tid),
                _ => None,
            })
            .collect();
        for tid in tids {
            let (op, graph) = self.cell_parts(tid);
            if graph != gid {
                continue;
            }
            let mut base = op;
            while let Op::After { x, .. } = &self.ops[base].op {
                base = *x;
            }
            let Some(leaf) = self.graphs[gid].inputs.get(&base).cloned() else {
                continue;
            };
            self.restore_input_row(tid, gid, base, leaf);
        }
        if !self.graphs.contains_id(gid) {
            return;
        }
        self.graphs[gid].kind = GraphKind::Dead;
        self.graph_rc_dec(gid);
    }

    pub fn load<T: Scalar>(&mut self, x: OpId, data: &mut [T]) -> Result<(), ZyxError> {
        if let Some(c) = self.resolve_symbolic(x) {
            let vb = c.cast(T::dtype()).to_le_bytes();
            let bytes = (data.len() * T::bit_size() as usize).div_ceil(8);
            let out = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), bytes) };
            out[..vb.len().min(bytes)].copy_from_slice(&vb[..vb.len().min(bytes)]);
            return Ok(());
        }
        self.realize(&[x])?;
        let buf = self.leaf_buffer(x).expect("realized tensor has no buffer");
        let bytes = (data.len() * T::bit_size() as usize).div_ceil(8);
        let out = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), bytes) };
        let [Shard { pool, chunk, .. }] = &buf.shards[..] else {
            todo!("multi-shard load")
        };
        pool.pool_to_host(*chunk, out)?;
        Ok(())
    }

    pub fn free_memory(&mut self) -> Dim {
        Dev::all().iter().map(|d| d.pool().free_bytes()).max().unwrap_or(0)
    }

    pub fn manual_seed(&mut self, seed: u64) {
        self.rng = Rng::seed_from_u64(seed);
    }

    // ── plan cache, compilation and autotune ─────────────────────────────

    pub(crate) fn plan_cache_key(&self, gid: GraphId, outputs: &BTreeSet<OpId>) -> u64 {
        let graph = &self.graphs[gid];
        let mut h = std::collections::hash_map::DefaultHasher::new();
        gid.hash(&mut h);
        for &o in outputs {
            o.hash(&mut h);
        }
        for (&cid, leaf) in &graph.inputs {
            cid.hash(&mut h);
            match leaf {
                Leaf::Data(buf) => buf.shards.hash(&mut h),
                Leaf::Symbolic(op) => op.hash(&mut h),
            }
        }
        for &cid in graph.ops.iter().chain(outputs.iter().filter(|o| !graph.ops.contains(*o))) {
            cid.hash(&mut h);
            for nid in self.class_nodes(cid) {
                if matches!(self.ops[nid].op, Op::Program { .. }) {
                    continue;
                }
                self.ops[nid].op.hash(&mut h);
            }
        }
        h.finish()
    }

    pub(crate) fn resolve_symbolic_class(&self, gid: GraphId, root: OpId) -> Option<Constant> {
        let mut leaves: Map<OpId, OpId> = Map::default();
        for (&cid, leaf) in &self.graphs[gid].inputs {
            if let Leaf::Symbolic(op) = leaf {
                leaves.insert(cid, *op);
            }
        }
        self.eval_symbolic_op(root, &leaves)
    }

    fn class_numel(&self, gid: GraphId, class: OpId) -> Dim {
        let mut len: Dim = 1;
        for d in self.class_shape(class) {
            let v = self
                .resolve_symbolic_class(gid, d)
                .unwrap_or_else(|| panic!("buffer dim {d:?} does not resolve"))
                .as_dim()
                .unwrap_or_else(|| panic!("buffer dim {d:?} is not an integer"));
            len = len.checked_mul(v).unwrap();
        }
        len
    }

    pub(crate) fn compile_graph(&mut self, gid: GraphId, output_set: &BTreeSet<OpId>) -> Result<Plan, ZyxError> {
        debug_assert!(self.graphs.contains_id(gid));

        if crate::debug_mask().egraph() {
            self.debug();
        }

        let mut kz = Kernelizer::new(self, gid);
        kz.lower_custom_kernels();
        let graph_ops = kz.graphs[gid].ops.clone();

        let mut pool_kernel_outputs: Map<Pool, Set<OpId>> = Map::default();
        let mut memory_outputs: Set<OpId> = Set::default();
        for &cid in &graph_ops {
            if kz.ops[cid].class_of != cid {
                continue;
            }
            for nid in kz.graph_class_nodes(gid, cid) {
                match &kz.ops[nid].op {
                    Op::Program { info, inputs, .. } => {
                        pool_kernel_outputs.entry(info.0.dev.pool()).or_default().insert(cid);
                        if !inputs.is_null()
                            && let Op::Stack { ops } = &kz.ops[*inputs].op
                        {
                            for &p in ops {
                                if kz.graph_class_nodes(gid, p).any(|n| matches!(&kz.ops[n].op, Op::ToDevice { .. })) {
                                    memory_outputs.insert(p);
                                }
                            }
                        }
                    }
                    Op::ToDevice { .. } => {
                        memory_outputs.insert(cid);
                    }
                    _ => {}
                }
            }
        }
        let mut all_kernel_outputs: Set<OpId> = pool_kernel_outputs.values().flatten().copied().collect();
        all_kernel_outputs.extend(memory_outputs.iter().copied());
        kz.fill_gaps(&all_kernel_outputs, output_set);
        for active_outputs in pool_kernel_outputs.values() {
            let mut active = active_outputs.clone();
            active.extend(memory_outputs.iter().copied());
            kz.fill_gaps(&active, output_set);
        }
        kz.fuse_softmax();
        kz.fuse_attention();
        kz.fuse_rmsnorm();
        kz.fuse_quantize();

        let kids: Vec<JitKernelId> = kz.jit_kernels.iter().map(|(kid, _)| kid).collect();
        for kid in kids.iter().copied() {
            let keys: Vec<OpId> = {
                let ek = &kz.jit_kernels[kid];
                let mut keys = Vec::new();
                let mut li = 0usize;
                let mut p = ek.kernel.head;
                while !p.is_null() {
                    if let Op::Param { kind, .. } = ek.kernel.ops[p].op {
                        match kind {
                            ParamKind::Variable | ParamKind::Global => {
                                if kind == ParamKind::Global {
                                    keys.push(ek.loads[li]);
                                }
                                li += 1;
                            }
                            ParamKind::GlobalMut => {}
                        }
                    }
                    p = ek.kernel.next_op(p);
                }
                keys
            };
            let ek = &mut kz.jit_kernels[kid];
            ek.kernel.dedup_params(&mut ek.loads, &keys);
        }
        let kernel_count = kids.len() as u64;
        let device_ids = Dev::all();
        let mut progress_bar = crate::progress::ProgressBar::new(kernel_count * device_ids.len() as u64);
        for kid in kids {
            let ek = kz.jit_kernels[kid].clone();
            let output_classes: Vec<OpId> = if ek.stores.is_empty() {
                ek.outputs.clone()
            } else {
                ek.stores.clone()
            };
            if output_classes.is_empty() {
                continue;
            }
            let mut arg_template: Vec<LaunchArg> = Vec::new();
            let mut ro_specs: Vec<(DType, Dim, OpId)> = Vec::new();
            let mut mut_specs: Vec<(DType, Dim, OpId)> = Vec::new();
            {
                let mut li = 0usize;
                let mut si = 0usize;
                let mut p = ek.kernel.head;
                while !p.is_null() {
                    match ek.kernel.ops[p].op {
                        Op::Param { kind: ParamKind::Variable, .. } => {
                            let v = kz
                                .resolve_symbolic_class(kz.graph_id, ek.loads[li])
                                .unwrap_or_else(|| panic!("variable load {:?} does not resolve", ek.loads[li]));
                            li += 1;
                            arg_template.push(LaunchArg::Variable(v));
                        }
                        Op::Param { kind: ParamKind::Global, dtype, .. } => {
                            let cid = ek.loads[li];
                            let len = kz.class_numel(kz.graph_id, cid);
                            li += 1;
                            ro_specs.push((dtype, len, cid));
                        }
                        Op::Param { kind: ParamKind::GlobalMut, dtype, .. } => {
                            let cid = ek.stores[si];
                            let len = kz.class_numel(kz.graph_id, cid);
                            si += 1;
                            mut_specs.push((dtype, len, cid));
                        }
                        _ => {}
                    }
                    p = ek.kernel.next_op(p);
                }
            }
            let required_caps = ek.kernel.required_capabilities();
            let mut tuned = false;
            for &dev_id in &device_ids {
                let Ok(info) = dev_id.info() else { continue };
                if !required_caps.iter().all(|(dt, caps)| info.supports_dtype(*dt).contains(*caps)) {
                    continue;
                }
                let mut kernel = ek.kernel.clone();
                kernel.dev = dev_id;
                kernel.dev_info = Some(info);
                progress_bar.inc(1, &format!("autotune {} on dev={dev_id:?}", kernel.name()));
                let pool_id = dev_id.pool();
                let bytes_alloc = |dtype: DType, len: Dim, cid: OpId| -> Dim {
                    if pool_id.is_tt_layout() {
                        let shape = kz.class_shape(cid);
                        let mut dims: Vec<Dim> = Vec::with_capacity(shape.len());
                        for &d in &shape {
                            let v =
                                kz.resolve_symbolic_class(kz.graph_id, d).expect("tt param buffer: dim class does not resolve");
                            dims.push(v.as_dim().expect("tt param buffer: dim is not a length"));
                        }
                        let (rows, cols) = match dims.as_slice() {
                            [.., r, c] => (*r, *c),
                            [c] => (*c, 1),
                            [] => (1, 1),
                        };
                        let outer: Dim = if dims.len() >= 2 {
                            dims[..dims.len() - 2].iter().product()
                        } else {
                            1
                        };
                        let pr = ((rows + 31) / 32) * 32;
                        let pc = ((cols + 31) / 32) * 32;
                        let el = Dim::from(dtype.bit_size() / 8);
                        (outer * pr * pc) / 1024 * 1024 * el
                    } else {
                        (dtype.bit_size() as Dim * (len + 1)) / 8
                    }
                };
                let mut full_args: Vec<LaunchArg> = Vec::with_capacity(arg_template.len() + ro_specs.len());
                let mut mut_bytes: Vec<Dim> = Vec::with_capacity(mut_specs.len());
                let mut fresh: Vec<Arc<Placement>> = Vec::new();
                let mut fits = true;
                {
                    let mut vi = 0usize;
                    let mut ri = 0usize;
                    let mut mi = 0usize;
                    let mut p = kernel.head;
                    while !p.is_null() {
                        if let Op::Param { kind, dtype, .. } = kernel.ops[p].op {
                            match kind {
                                ParamKind::Variable => {
                                    full_args.push(arg_template[vi].clone());
                                    vi += 1;
                                }
                                ParamKind::Global => {
                                    let (_dt, len, cid) = ro_specs[ri];
                                    ri += 1;
                                    let bytes = bytes_alloc(dtype, len, cid);
                                    let needed = if pool_id == Pool::Host { bytes * 2 } else { bytes };
                                    if pool_id.free_bytes() < needed || (pool_id != Pool::Host && Pool::Host.free_bytes() < bytes)
                                    {
                                        fits = false;
                                        break;
                                    }
                                    // Pre-fill timing inputs with dtype ONE, like
                                    // eager inputs; uninitialised data can make a
                                    // data-dependent index kernel read out of bounds.
                                    let elem: Vec<u8> = match dtype {
                                        DType::BF16 => bf16::ONE.to_le_bytes().to_vec(),
                                        DType::F16 => f16::ONE.to_le_bytes().to_vec(),
                                        DType::F32 => 1f32.to_le_bytes().to_vec(),
                                        DType::F64 => 1f64.to_le_bytes().to_vec(),
                                        DType::U8 | DType::I8 | DType::Bool => vec![1],
                                        DType::F8E4M3 => vec![f8e4m3::ONE.to_bits()],
                                        DType::F8E5M2 => vec![f8e5m2::ONE.to_bits()],
                                        DType::U16 | DType::I16 => 1u16.to_le_bytes().to_vec(),
                                        DType::U32 | DType::I32 => 1u32.to_le_bytes().to_vec(),
                                        DType::U64 | DType::I64 => 1i64.to_le_bytes().to_vec(),
                                    };
                                    let one_len = elem.len();
                                    let fill_bytes = bytes as usize;
                                    let host_chunk = Pool::Host.allocate(fill_bytes as Dim)?;
                                    {
                                        let dst = Pool::Host.buffer_ptr_mut(host_chunk);
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(elem.as_ptr(), dst, one_len);
                                            let mut filled = one_len;
                                            while filled < fill_bytes {
                                                let chunk = filled.min(fill_bytes - filled);
                                                std::ptr::copy_nonoverlapping(dst, dst.add(filled), chunk);
                                                filled += chunk;
                                            }
                                        }
                                    }
                                    let host_placed = Arc::new(Placement {
                                        shards: vec![Shard { pool: Pool::Host, chunk: host_chunk, offset: 0, len: fill_bytes }],
                                    });
                                    let placed = if pool_id == Pool::Host {
                                        let placed = host_placed;
                                        fresh.push(Arc::clone(&placed));
                                        placed
                                    } else {
                                        let chunk = pool_id.allocate(bytes)?;
                                        let placed = Arc::new(Placement {
                                            shards: vec![Shard { pool: pool_id, chunk, offset: 0, len: fill_bytes }],
                                        });
                                        crate::backend::copy_to_placement(&host_placed, &placed, bytes)?;
                                        fresh.push(Arc::clone(&placed));
                                        placed
                                    };
                                    let [shard] = &placed.shards[..] else { unreachable!() };
                                    full_args.push(LaunchArg::Buffer {
                                        chunk: shard.chunk,
                                        offset: shard.offset,
                                        len: shard.len,
                                    });
                                }
                                ParamKind::GlobalMut => {
                                    let (_dt, len, cid) = mut_specs[mi];
                                    mi += 1;
                                    mut_bytes.push(bytes_alloc(dtype, len, cid));
                                }
                            }
                        }
                        p = kernel.next_op(p);
                    }
                }
                if !fits {
                    continue;
                }
                let mut needed_mut: Dim = 0;
                for &bytes in &mut_bytes {
                    needed_mut += bytes;
                }
                if pool_id.free_bytes() < needed_mut {
                    continue;
                }
                let (dev_prog, timing) = kz.rt.get_or_autotune(kernel, &full_args, &mut_bytes)?;
                drop(fresh);
                let prog = ProgramId { dev: dev_id, program_id: dev_prog };
                let inputs = if ek.loads.is_empty() {
                    OpId::NULL
                } else {
                    kz.push_op(Op::Stack { ops: ek.loads.clone().into_boxed_slice() })
                };
                let outputs = if ek.stores.is_empty() {
                    OpId::NULL
                } else {
                    kz.push_op(Op::Stack { ops: ek.stores.clone().into_boxed_slice() })
                };
                for &class_of in &output_classes {
                    kz.rt.mint_node(gid, Op::Program { inputs, outputs, info: Box::new((prog, timing)) }, class_of);
                }
                tuned = true;
            }
            if !tuned {
                return Err(ZyxError::AllocationError(
                    format!("autotune: no device has enough memory for kernel {}", ek.kernel.name()).into(),
                ));
            }
        }
        kz.verify(gid);

        let mut leaf_buffers: Map<OpId, Arc<Placement>> = Map::default();
        let mut leaf_pools: Map<OpId, Pool> = Map::default();
        for (&cid, leaf) in &kz.graphs[gid].inputs {
            if let Leaf::Data(buf) = leaf {
                let [shard] = &buf.shards[..] else { todo!("multi-shard leaf") };
                leaf_pools.insert(cid, shard.pool);
                leaf_buffers.insert(cid, Arc::clone(buf));
            }
        }
        let relevant_classes: Set<OpId> = graph_ops.iter().chain(output_set.iter()).copied().collect();
        let mut transfer_classes: Set<OpId> = kz.graphs[gid].inputs.keys().copied().collect();
        for &cid in &relevant_classes {
            for nid in kz.graph_class_nodes(gid, cid) {
                match &kz.ops[nid].op {
                    Op::Program { inputs, outputs, .. } => {
                        for &stack in [inputs, outputs].iter() {
                            if !stack.is_null()
                                && let Op::Stack { ops } = &kz.ops[*stack].op
                            {
                                transfer_classes.extend(ops.iter().copied());
                            }
                        }
                    }
                    Op::ToDevice { x, .. } => {
                        transfer_classes.insert(*x);
                        transfer_classes.insert(kz.ops[nid].class_of);
                    }
                    _ => {}
                }
            }
        }
        let mut class_bytes: Map<OpId, Dim> = Map::default();
        for cid in transfer_classes {
            let dtype = kz.class_dtype(cid);
            let elems = kz.class_numel(gid, cid);
            class_bytes.insert(cid, (elems * dtype.bit_size() as Dim + 7) / 8);
        }

        let nodes = kz.extract(gid, output_set, &leaf_pools, &class_bytes);
        let nodes = kz.add_memory_ops(&leaf_buffers, &nodes, &class_bytes);

        if crate::debug_mask().egraph() {
            let mut kernels = 0usize;
            let mut transfers = 0usize;
            for &nid in &nodes {
                match &kz.ops[nid].op {
                    Op::Program { .. } => kernels += 1,
                    Op::ToDevice { .. } => transfers += 1,
                    _ => {}
                }
            }
            let line = "─".repeat(60);
            println!("\n{line}");
            println!("  Picked Nodes: {kernels} kernels launched, {transfers} ToDevice");
            println!("{line}");
            for &nid in &nodes {
                match &kz.ops[nid].op {
                    Op::Program { inputs, outputs, info } => {
                        let (prog, time) = &**info;
                        println!("  Kernel {nid:?}: dev={:?} time={time} inputs={inputs:?} outputs={outputs:?}", prog.dev);
                    }
                    Op::ToDevice { x, device, time } => {
                        println!("  ToDevice {nid:?}: x={x:?} dev={device:?} time={time}");
                    }
                    other => println!("  Other {nid:?}: {other:?}"),
                }
            }
            println!("{line}\n");
        }

        let mut aliases: Vec<(OpId, OpId, DType, Vec<OpId>)> = Vec::new();
        for &cid in &relevant_classes {
            for nid in kz.graph_class_nodes(gid, cid) {
                if let Op::After { x, .. } = &kz.ops[nid].op
                    && (output_set.contains(&kz.ops[nid].class_of) || graph_ops.contains(&kz.ops[nid].class_of))
                {
                    let base = kz.base_leaf(*x);
                    aliases.push((nid, base, kz.class_dtype(nid), kz.class_shape(nid)));
                }
            }
        }

        let mut store_pool: Map<OpId, Pool> = Map::default();
        for &nid in &nodes {
            if let Op::Program { outputs, ref info, .. } = kz.ops[nid].op
                && !outputs.is_null()
                && let Op::Stack { ops } = &kz.ops[outputs].op
            {
                for &oc in ops {
                    store_pool.insert(oc, info.0.dev.pool());
                }
            }
        }
        let mut queue = CmdQueue::new();
        let mut leaf_copy: Map<OpId, OpId> = Map::default();
        for &(class, to, ref dtype, ref dims) in &aliases {
            match store_pool.get(&class) {
                Some(pool) if leaf_pools.get(&to).copied().is_some_and(|p| p != *pool) => {
                    let owner = *leaf_copy.entry(to).or_insert_with(|| {
                        queue.push(Cmd::Copy { src: to, dst: class, dst_pool: *pool, dst_dtype: *dtype, dst_dims: dims.clone() });
                        class
                    });
                    if owner != class {
                        queue.push(Cmd::Alias { class, to: owner });
                    }
                }
                _ => queue.push(Cmd::Alias { class, to }),
            }
        }
        let mut emitted: Set<OpId> = Set::default();
        for &nid in &nodes {
            match kz.ops[nid].op.clone() {
                Op::Program { inputs, outputs, ref info, .. } => {
                    let inputs: Vec<OpId> = if inputs.is_null() {
                        Vec::new()
                    } else {
                        let Op::Stack { ops } = kz.ops[inputs].op.clone() else {
                            unreachable!()
                        };
                        ops.into_vec()
                    };
                    let outputs: Vec<OpId> = if outputs.is_null() {
                        Vec::new()
                    } else {
                        let Op::Stack { ops } = kz.ops[outputs].op.clone() else {
                            unreachable!()
                        };
                        ops.into_vec()
                    };
                    let mut args: Vec<OpId> = inputs;
                    let mut specs = Vec::new();
                    for &oc in outputs.iter() {
                        args.push(oc);
                        if emitted.insert(oc) {
                            specs.push((oc, kz.class_dtype(oc), kz.class_shape(oc)));
                        }
                    }
                    queue.push(Cmd::Launch { program: info.0, args, outputs: specs });
                }
                Op::ToDevice { x, device, .. } => {
                    let pool = device.pool();
                    let class_of = kz.ops[nid].class_of;
                    let dtype = kz.class_dtype(class_of);
                    let dims = kz.class_shape(class_of);
                    queue.push(Cmd::Copy { src: x, dst: class_of, dst_pool: pool, dst_dtype: dtype, dst_dims: dims });
                }
                _ => unreachable!(),
            }
        }
        let outputs_set: Set<OpId> = output_set.iter().copied().collect();
        let mut schedule_outputs = outputs_set.clone();
        for &(class, to, _, _) in &aliases {
            if kz.graphs[gid].inputs.contains_key(&to) && store_pool.get(&class).is_some_and(|p| leaf_pools.get(&to) != Some(p)) {
                schedule_outputs.insert(class);
            }
        }
        let mut plan = queue.schedule(&schedule_outputs);
        plan.set_inputs(kz.graphs[gid].inputs.clone());
        Ok(plan)
    }

    pub fn get_or_autotune(
        &mut self,
        kernel: Kernel,
        buffers: &[LaunchArg],
        mut_lens: &[Dim],
    ) -> Result<(DeviceProgramId, u64), ZyxError> {
        let mut kernel = kernel;
        {
            let mut raw_to_ordinal: Map<u32, u32> = Map::default();
            let mut next_ordinal: u32 = 1;
            let mut next_unknown: u32 = u32::MAX;
            let mut op_id = kernel.head;
            while !op_id.is_null() {
                if let Op::Param { id, .. } = &mut kernel.ops[op_id].op {
                    if *id == 0 {
                        *id = next_unknown;
                        next_unknown -= 1;
                    } else if let Some(&ordinal) = raw_to_ordinal.get(id) {
                        *id = ordinal;
                    } else {
                        raw_to_ordinal.insert(*id, next_ordinal);
                        *id = next_ordinal;
                        next_ordinal += 1;
                    }
                }
                op_id = kernel.next_op(op_id);
            }
        }
        let kernel_id = if let Some(&cached_kid) = self.kernel_map.get(&kernel) {
            if let Some(&program_id) = self.programs.get(&cached_kid) {
                let pid = ProgramId { dev: kernel.dev, program_id };
                let timing = self.timings.get(&pid).copied().unwrap_or(10_000_000_000);
                return Ok((program_id, timing));
            }
            cached_kid
        } else {
            let kernel_id =
                KernelId::from(self.kernel_map.values().copied().max().map_or(0, |id| usize::from(id).checked_add(1).unwrap()));
            self.kernel_map.insert(kernel.clone(), kernel_id);
            kernel_id
        };
        if crate::debug_mask().sched() {
            kernel.debug();
        }

        let device_id = kernel.dev;
        let tuned_hash = kernel.get_hash();
        if !crate::debug_mask().no_search()
            && let Some((mut winner, timing)) = load_tuned_kernel(tuned_hash, device_id, kernel.dev_info.as_deref())
        {
            let attention_like = winner
                .iter_unordered()
                .any(|(_, op)| matches!(op, Op::GPU(g) if matches!(g.as_ref(), crate::kernel::GPUOp::ShuffleXor { .. })))
                && winner.iter_unordered().any(|(_, op)| matches!(op, Op::Unary { uop: crate::kernel::UOp::Exp2, .. }));
            if attention_like && winner.unroll_small_loops(8) {
                winner.loop_invariant_code_motion();
                winner.constant_folding();
                winner.common_subexpression_elimination();
                winner.dead_code_elimination();
                winner.instruction_schedule();
                winner.verify();
            }
            if crate::debug_mask().ir() {
                winner.debug();
            }
            if crate::debug_mask().dev() {
                let (flop, read, write) = winner.flop_mem_rw();
                println!("{}", crate::get_perf(flop, read, write, timing));
            }
            let program_id = device_id.compile(&winner, crate::debug_mask().asm())?;
            self.programs.insert(kernel_id, program_id);
            self.timings.insert(ProgramId { dev: device_id, program_id }, timing);
            return Ok((program_id, timing));
        }
        kernel.kernel_prologue_passes();
        let pool = device_id.pool();
        let mut tuning: Vec<LaunchArg> = Vec::with_capacity(buffers.len() + mut_lens.len());
        tuning.extend_from_slice(buffers);
        let mut scratch: Vec<Arc<Placement>> = Vec::with_capacity(mut_lens.len());
        for &len in mut_lens {
            let chunk = pool.allocate(len)?;
            scratch.push(Arc::new(Placement { shards: vec![Shard { pool, chunk, offset: 0, len: len as usize }] }));
            tuning.push(LaunchArg::Buffer { chunk, offset: 0, len: len as usize });
        }
        let beam_search = crate::backend::autotune_config();
        let (winner, timing) = if crate::debug_mask().no_search() {
            let (_w, program_id, timing) = crate::kernel::autotune::NoSearch.run_with_launch_args(kernel, &tuning)?;
            self.programs.insert(kernel_id, program_id);
            self.timings.insert(ProgramId { dev: device_id, program_id }, timing);
            drop(scratch);
            return Ok((program_id, timing));
        } else {
            beam_search.run_with_launch_args(
                [kernel],
                &tuning,
                &Kernel::default_optimizations(),
                Kernel::default_epilogue,
                Kernel::base_cost,
            )?
        };
        if crate::debug_mask().ir() {
            winner.debug();
        }
        let program_id = device_id.compile(&winner, crate::debug_mask().asm())?;
        self.programs.insert(kernel_id, program_id);
        self.timings.insert(ProgramId { dev: device_id, program_id }, timing);
        store_tuned_kernel(tuned_hash, &winner, timing);
        Ok((program_id, timing))
    }
}

fn kernel_cache_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("XDG_CONFIG_HOME")
        .and_then(|p| {
            let p = std::path::PathBuf::from(p);
            if p.is_absolute() { Some(p) } else { None }
        })
        .or_else(|| std::env::home_dir().map(|h| h.join(".config")))
        .map(|p| p.join("zyx/cache/kernel"))
}

fn load_tuned_kernel(hash: u64, dev: Dev, info: Option<&crate::backend::DeviceInfo>) -> Option<(Kernel, u64)> {
    use nanoserde::DeBin;
    if crate::cache_refresh() {
        return None;
    }
    let path = kernel_cache_dir()?.join(format!("{hash:016x}.bin"));
    let bytes = std::fs::read(path).ok()?;
    let mut offset = 0usize;
    let entries: Vec<(crate::kernel::autotune::BeamSearch, Kernel, u64)> = Vec::de_bin(&mut offset, &bytes).ok()?;
    let config = crate::backend::autotune_config();
    if !entries.iter().any(|(c, k, _)| *c == config && k.dev_info.as_deref() == info) {
        return None;
    }
    let (_, mut kernel, timing) =
        entries.into_iter().filter(|(_, k, _)| k.dev_info.as_deref() == info).min_by_key(|(_, _, timing)| *timing)?;
    kernel.dev = dev;
    Some((kernel, timing))
}

fn store_tuned_kernel(hash: u64, kernel: &Kernel, timing: u64) {
    use nanoserde::{DeBin, SerBin};
    let Some(dir) = kernel_cache_dir() else { return };
    let path = dir.join(format!("{hash:016x}.bin"));
    let mut entries: Vec<(crate::kernel::autotune::BeamSearch, Kernel, u64)> = if crate::cache_refresh() {
        Vec::new()
    } else {
        std::fs::read(&path)
            .ok()
            .and_then(|bytes| {
                let mut offset = 0usize;
                Vec::de_bin(&mut offset, &bytes).ok()
            })
            .unwrap_or_default()
    };
    let config = crate::backend::autotune_config();
    let info = kernel.dev_info.clone();
    entries.retain(|(c, k, _)| !(*c == config && k.dev_info == info));
    let mut kernel = kernel.clone();
    kernel.dev = Dev::Auto;
    entries.push((config, kernel, timing));
    let mut bytes = Vec::new();
    entries.ser_bin(&mut bytes);
    let _ = std::fs::create_dir_all(&dir);
    let tmp = dir.join(format!(".{hash:016x}.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, &bytes).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}
