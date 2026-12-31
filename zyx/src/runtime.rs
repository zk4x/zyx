// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0
//! Runtime built on a single globally hashconsed op arena and graph kinds.

use std::collections::BTreeSet;
use std::hash::BuildHasherDefault;
use std::path::Path;
use std::sync::Arc;

use crate::{
    DType, DTypeCapability, Map, Set, ZyxError,
    backend::{Dev, Placement, Plan, Pool, Shard},
    compiler::Compiler,
    dtype::Constant,
    graph::{Graph, GraphId, GraphKind, Leaf, OpNode},
    kernel::{BOp, IDX_T, Op, OpId, ParamKind, UOp},
    rng::Rng,
    scalar::Scalar,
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

/// Realization policy applied before emitting a tensor op.
#[derive(Clone, Copy)]
enum OpFlush {
    None,
    After,
    Store { force: bool },
}

pub struct Runtime {
    pub ops_hash: Map<Op, OpId>,
    pub ops: Slab<OpId, OpNode>,
    /// Owner counts for the two resource-bearing non-hashconsed node kinds:
    /// `Op::Placement` (graphs, tensor cells, plans) and `Op::Tensor` (user
    /// handles sharing the mutable cell).
    pub rcs: Map<OpId, u32>,
    pub graphs: Slab<GraphId, Graph>,
    pub(crate) compiler: Compiler,
    pub rng: Rng,
    pub implicit_casts: bool,
    pub training: bool,
    #[cfg(feature = "viz")]
    pub viz: Viz,
}

impl Runtime {
    pub const fn new() -> Self {
        Runtime {
            ops_hash: Map::with_hasher(BuildHasherDefault::new()),
            ops: Slab::new(),
            rcs: Map::with_hasher(BuildHasherDefault::new()),
            graphs: Slab::new(),
            compiler: Compiler::new(),
            rng: Rng::seed_from_u64(42069),
            implicit_casts: true,
            training: false,
            #[cfg(feature = "viz")]
            viz: Viz::new(),
        }
    }

    // ── resource-bearing op nodes ───────────────────────────────────────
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

    pub(crate) fn cell_is_symbolic(&self, tid: OpId) -> bool {
        let (op, graph) = {
            let tid = tid;
            match self.ops[tid].op {
                Op::Tensor { op, graph } => (op, graph),
                ref other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        graph.is_null() && !matches!(self.ops[op].op, Op::Placement { .. })
    }

    // ── scalar/symbolic op queries ──────────────────────────────────────

    /// A launch-bound variable symbol.
    pub(crate) fn is_variable_op(&self, op: OpId) -> bool {
        matches!(&self.ops[op].op, Op::Variable(_))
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
                    Op::Const(_) | Op::Variable(_) | Op::Param { .. } => {}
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
        self.eval_symbolic_ops(&[root], leaves)?.get(&root).copied()
    }

    /// Evaluate symbolic op roots in one shared postorder pass, substituting
    /// `Param` classes through their symbolic leaf expressions.
    pub(crate) fn eval_symbolic_ops(&self, roots: &[OpId], leaves: &Map<OpId, OpId>) -> Option<Map<OpId, Constant>> {
        let mut out: Map<OpId, Constant> = Map::default();
        out.reserve(roots.len());
        if roots.is_empty() {
            return Some(out);
        }
        let mut values: Map<OpId, Constant> = Map::default();
        let mut seen: Set<OpId> = Set::default();
        let mut stack: Vec<(OpId, bool)> = roots.iter().map(|&root| (root, false)).collect();
        while let Some((id, done)) = stack.pop() {
            if id.is_null() {
                continue;
            }
            if !done {
                if !seen.insert(id) {
                    continue;
                }
                stack.push((id, true));
                match &self.ops[id].op {
                    Op::Const(_) | Op::Variable(_) => {}
                    Op::Param { .. } => stack.push((*leaves.get(&id)?, false)),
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
                    Op::Index { vec, idx } => match &self.ops[*vec].op {
                        Op::Stack { ops } => stack.push((ops[*idx], false)),
                        _ => return None,
                    },
                    _ => return None,
                }
                continue;
            }
            let value = match &self.ops[id].op {
                Op::Const(v) | Op::Variable(v) => *v,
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
                Op::Select { cond, if_true, if_false } => {
                    let take_true = match values[cond] {
                        Constant::Bool(b) => b,
                        Constant::U8(v) => v != 0,
                        Constant::I32(v) => v != 0,
                        Constant::I64(v) => i64::from_le_bytes(v) != 0,
                        c => panic!("select condition is not bool: {c:?}"),
                    };
                    if take_true { values[if_true] } else { values[if_false] }
                }
                Op::Index { vec, idx } => match &self.ops[*vec].op {
                    Op::Stack { ops } => values[&ops[*idx]],
                    _ => unreachable!(),
                },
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
        self.eval_symbolic_ops(&[root], &Map::default())?.get(&root).copied()
    }

    pub(crate) fn push_graph_op(&mut self, gid: GraphId, op: Op) -> OpId {
        let cid = self.push_op(op);
        if self.graphs.contains_id(gid) && !self.graphs[gid].ops.contains(&cid) {
            self.graphs[gid].ops.push(cid);
        }
        cid
    }

    /// Resolve operands for one tensor op: symbolic scalars stay in the arena,
    /// everything else is bound into the target graph after applying the
    /// scope's realization policy. Operand cells are rewritten in place.
    fn lower_ops(&mut self, xs: &mut [OpId], allow_symbolic: bool, flush: OpFlush) -> Result<GraphId, ZyxError> {
        if allow_symbolic && xs.iter().all(|&x| self.cell_is_symbolic(x)) {
            for x in xs.iter_mut() {
                *x = self.dim_op(*x);
            }
            return Ok(GraphId::NULL);
        }
        for &x in xs.iter() {
            match flush {
                OpFlush::None => {}
                OpFlush::After => {
                    let (_, graph) = {
                        let this = &self;
                        let tid = x;
                        match &this.ops[tid].op {
                            Op::Tensor { op, graph } => (*op, *graph),
                            other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
                        }
                    };
                    if !graph.is_null()
                        && self.graphs[graph].kind == GraphKind::Eager
                        && self.graphs[graph].outputs.iter().any(|&op| self.is_after(op))
                    {
                        self.realize(&[x])?;
                    }
                }
                OpFlush::Store { force } => self.eager_duplicate_or_store(x, force)?,
            }
        }
        let gid = self.target_graph(xs);
        for x in xs.iter_mut() {
            *x = self.operand_class(gid, *x)?;
        }
        Ok(gid)
    }

    /// Single emission point for tensor ops. Symbolic operands emit into the
    /// global arena; graph operands emit a graph class and wrap it in a cell.
    fn emit_op<const N: usize>(
        &mut self,
        mut xs: [OpId; N],
        allow_symbolic: bool,
        flush: OpFlush,
        build: impl FnOnce(&mut Runtime, GraphId, [OpId; N]) -> Op,
    ) -> Result<OpId, ZyxError> {
        let gid = self.lower_ops(&mut xs, allow_symbolic, flush)?;
        let op = build(self, gid, xs);
        let o = if gid.is_null() { self.push_op(op) } else { self.push_graph_op(gid, op) };
        Ok(self.new_graph_tensor(gid, o))
    }

    pub(crate) fn resolve_symbolic(&self, x: OpId) -> Option<Constant> {
        if x.is_null() || !self.ops.contains_id(x) {
            return None;
        }
        let (op, graph) = {
            let tid = x;
            match &self.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        (graph.is_null() && !matches!(self.ops[op].op, Op::Placement { .. })).then(|| self.resolve_op_const(op)).flatten()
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
        let (op, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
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

    fn symbolic_leaves(&self, graph: GraphId) -> Map<OpId, OpId> {
        let mut leaves = Map::default();
        for (&cid, leaf) in &self.graphs[graph].inputs {
            if let Leaf::Symbolic(op) = leaf {
                leaves.insert(cid, *op);
            }
        }
        leaves
    }

    pub(crate) fn resolve_dims(&self, x: OpId, keep_variables: bool) -> Vec<ResolvedDim> {
        let dims = self.tensor_shape_exprs(x);
        let graph = if x.is_null() || !self.ops.contains_id(x) {
            GraphId::NULL
        } else {
            let (_, graph) = {
                let this = &self;
                let tid = x;
                match &this.ops[tid].op {
                    Op::Tensor { op, graph } => (*op, *graph),
                    other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
                }
            };
            graph
        };
        let leaves = if !graph.is_null() && self.graphs.contains_id(graph) {
            self.symbolic_leaves(graph)
        } else {
            Map::default()
        };
        dims.into_iter()
            .map(|d| {
                if !keep_variables {
                    return ResolvedDim::Static(
                        self.eval_symbolic_op(d, &leaves)
                            .and_then(|c| c.as_dim())
                            .unwrap_or_else(|| panic!("dim class {d:?} does not resolve to an integer")),
                    );
                }
                let order = self
                    .symbolic_postorder(&[d])
                    .unwrap_or_else(|id| panic!("non-symbolic op in shape expression: {:?}", self.ops[id].op));
                let symbolic = order.iter().any(|&id| {
                    self.is_variable_op(id)
                        || matches!(&self.ops[id].op, Op::Param { .. })
                            && leaves
                                .get(&id)
                                .is_some_and(|op| self.op_has_variable(*op) || self.resolve_op_const(*op).is_none())
                });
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

    pub(crate) fn resolve_shape(&self, x: OpId) -> Vec<Dim> {
        self.resolve_dims(x, false)
            .into_iter()
            .map(|r| match r {
                ResolvedDim::Static(d) => d,
                ResolvedDim::Symbolic(d) => panic!("dim class {d:?} does not resolve to an integer"),
            })
            .collect()
    }

    fn op_has_variable(&self, root: OpId) -> bool {
        if root.is_null() {
            return false;
        }
        self.symbolic_postorder(&[root]).is_ok_and(|order| order.iter().any(|&id| self.is_variable_op(id)))
    }

    fn preceded_by_reduce(&self, root: OpId) -> bool {
        let mut params = vec![root];
        let mut seen: Set<OpId> = Set::default();
        let input = loop {
            let Some(param) = params.pop() else { return false };
            if !seen.insert(param) {
                continue;
            }
            if let Op::Reduce { x, .. } = self.ops[param].op {
                params.clear();
                break x;
            }
            params.extend(self.ops[param].op.parameters());
        };
        seen.clear();
        params.push(input);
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

    fn eager_duplicate_or_store(&mut self, x: OpId, force_store: bool) -> Result<(), ZyxError> {
        let (op, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        if !graph.is_null()
            && self.graphs[graph].kind == GraphKind::Eager
            && (force_store
                || self.graphs[graph].outputs.iter().any(|&op| self.is_after(op))
                || self.preceded_by_reduce(op))
        {
            self.realize(&[x])?;
        }
        Ok(())
    }

    /// Per-dim scalar tensors for a tensor's shape.
    pub fn shape(&mut self, x: OpId) -> Vec<OpId> {
        let (op, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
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
        dims.into_iter().map(|op| self.new_graph_tensor(GraphId::NULL, op)).collect()
    }

    pub fn tensor_rank(&self, x: OpId) -> Dim {
        let (op, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        if !graph.is_null() {
            return self.class_rank(op) as Dim;
        }
        match &self.ops[op].op {
            Op::Placement { shape, .. } => self.class_dims(*shape).len() as Dim,
            Op::Stack { ops } => ops.len() as Dim,
            _ => 0,
        }
    }

    // ── basic tensor queries ─────────────────────────────────────────────

    pub fn dtype(&self, x: OpId) -> DType {
        let (op, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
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
        let (op, graph) = {
            let tid = x;
            match self.ops[tid].op {
                Op::Tensor { op, graph } => (op, graph),
                ref other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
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
        let (_, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        *self.rcs.get_mut(&x).expect("tensor cell has no rc entry") += 1;
        if !graph.is_null() && self.graphs.contains_id(graph) {
            self.graphs[graph].rc += 1;
        }
    }

    pub fn release(&mut self, x: OpId) {
        if x.is_null() || !self.ops.contains_id(x) {
            return;
        }
        let (op, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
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
                self.graphs[graph].cells.remove(&x);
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
            if kind == GraphKind::Tape {
                self.graphs[gid].kind = GraphKind::Dead;
                self.release_graph_inputs(gid);
            } else {
                // Keep a tombstone so GraphId is never reused while its
                // Param classes may still be referenced in the global arena.
                self.graphs[gid].ops.clear();
                self.release_graph_inputs(gid);
                self.graphs[gid].outputs.clear();
            }
        }
    }

    // ── graphs and inputs ────────────────────────────────────────────────

    pub(crate) fn new_graph_tape(&mut self) -> GraphId {
        let gid = self.graphs.push(Graph::new(GraphKind::Tape));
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
        live.unwrap_or_else(|| self.graphs.push(Graph::new(GraphKind::Eager)))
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
        let cid = self.push_graph_op(gid, Op::Param { dtype, kind, shape, id, bounds: 0 });
        self.graphs[gid].inputs.insert(cid, leaf);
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

    fn data_input_class(&mut self, gid: GraphId, pid: OpId) -> OpId {
        let (data, dtype, shape) = match &self.ops[pid].op {
            Op::Placement { data, dtype, shape } => (Arc::clone(data), *dtype, *shape),
            other => panic!("placement node {pid:?} is not Op::Placement: {other:?}"),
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
            return cid;
        }
        let shape_cls = self.import_shape(gid, shape);
        self.bind_data_input(gid, pid, data, dtype, shape_cls)
    }

    /// Replay a symbolic op tree into graph `gid`. Variable leaves become
    /// Replay a symbolic op tree into a graph (`gid = Some`) or back into the
    /// arena (`inputs = Some`). Graph-side symbolic leaves become graph input
    /// bindings; arena-side `Param` leaves resolve through `inputs`.
    fn remap_symbolic_op(
        &mut self,
        root: OpId,
        gid: Option<GraphId>,
        inputs: Option<&Map<OpId, Leaf>>,
    ) -> OpId {
        if root.is_null() {
            return OpId::NULL;
        }
        let order = match self.symbolic_postorder(&[root]) {
            Ok(order) => order,
            Err(id) => {
                let what = if gid.is_some() { "shape expression" } else { "class shape" };
                panic!("non-symbolic op in {what}: {:?}", self.ops[id].op);
            }
        };
        let mut memo: Map<OpId, OpId> = Map::default();
        for id in order {
            let mapped = match self.ops[id].op.clone() {
                Op::Variable(_) | Op::Param { .. } if gid.is_some() => {
                    let gid = gid.unwrap();
                    let dtype = self.class_dtype(id);
                    let existing = self.graphs[gid]
                        .inputs
                        .iter()
                        .find_map(|(&cid, leaf)| matches!(leaf, Leaf::Symbolic(o) if *o == id).then_some(cid));
                    match existing {
                        Some(cid) => cid,
                        None => self.graph_input(gid, Leaf::Symbolic(id), dtype, OpId::NULL),
                    }
                }
                Op::Param { .. } => match inputs.expect("export symbolic inputs").get(&id) {
                    Some(Leaf::Symbolic(op)) => *op,
                    Some(Leaf::Data(_)) => panic!("dimension param {id:?} is bound to data"),
                    None => panic!("dimension param {id:?} has no symbolic input binding"),
                },
                Op::Index { vec, idx } => match &self.ops[vec].op {
                    Op::Stack { ops } => memo[&ops[idx]],
                    _ => unreachable!(),
                },
                node => {
                    let op = match node {
                        Op::Const(v) => Op::Const(v),
                        Op::Variable(v) => Op::Variable(v),
                        Op::Cast { x, dtype } => Op::Cast { x: memo[&x], dtype },
                        Op::Bitcast { x, dtype } => Op::Bitcast { x: memo[&x], dtype },
                        Op::Unary { x, uop } => Op::Unary { x: memo[&x], uop },
                        Op::Binary { x, y, bop } => Op::Binary { x: memo[&x], y: memo[&y], bop },
                        Op::Select { cond, if_true, if_false } => {
                            Op::Select { cond: memo[&cond], if_true: memo[&if_true], if_false: memo[&if_false] }
                        }
                        Op::Stack { ops } => Op::Stack { ops: ops.iter().map(|o| memo[o]).collect() },
                        other => unreachable!("remap_symbolic_op: {other:?}"),
                    };
                    if let Some(gid) = gid {
                        self.push_graph_op(gid, op)
                    } else {
                        self.push_op(op)
                    }
                }
            };
            memo.insert(id, mapped);
        }
        memo[&root]
    }

    /// Replay a symbolic op tree into graph `gid`. Symbolic leaves become
    /// graph inputs bound through `Leaf::Symbolic`.
    fn import_symbolic_op(&mut self, gid: GraphId, root: OpId) -> OpId {
        self.remap_symbolic_op(root, Some(gid), None)
    }

    /// Replay a graph class expression as an arena symbolic op, substituting
    /// each bound `Param` class with its symbolic input expression.
    pub(crate) fn export_symbolic_op(&mut self, inputs: &Map<OpId, Leaf>, root: OpId) -> OpId {
        self.remap_symbolic_op(root, None, Some(inputs))
    }

    pub(crate) fn import_shape(&mut self, gid: GraphId, shape: OpId) -> OpId {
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
            let src_inputs: Vec<(OpId, Leaf)> =
                self.graphs[src].inputs.iter().map(|(&cid, leaf)| (cid, leaf.clone())).collect();
            for (cid, leaf) in src_inputs {
                if self.graphs[dst].inputs.contains_key(&cid) {
                    continue;
                }
                self.graphs[dst].inputs.insert(cid, leaf);
                if let Some(&pid) = self.graphs[src].placement_ids.get(&cid) {
                    self.graphs[dst].placement_ids.insert(cid, pid);
                    self.placement_retain(pid);
                }
            }
            return;
        }
        let src_inputs = std::mem::take(&mut self.graphs[src].inputs);
        let mut src_pids = std::mem::take(&mut self.graphs[src].placement_ids);
        for (cid, leaf) in src_inputs {
            let pid = src_pids.remove(&cid);
            if self.graphs[dst].inputs.contains_key(&cid) {
                if let Some(pid) = pid {
                    self.placement_release(pid);
                }
            } else {
                self.graphs[dst].inputs.insert(cid, leaf);
                if let Some(pid) = pid {
                    self.graphs[dst].placement_ids.insert(cid, pid);
                }
            }
        }
        for (_, pid) in src_pids {
            self.placement_release(pid);
        }
        let src_outputs = std::mem::take(&mut self.graphs[src].outputs);
        self.graphs[dst].outputs.extend(src_outputs);
        let moved_cells = std::mem::take(&mut self.graphs[src].cells);
        let mut moved_handles = 0u32;
        for cid in moved_cells {
            if let Op::Tensor { graph, .. } = &mut self.ops[cid].op {
                *graph = dst;
            }
            moved_handles += *self.rcs.get(&cid).expect("cell rc missing");
            self.graphs[dst].cells.insert(cid);
        }
        if self.graphs.contains_id(dst) {
            self.graphs[dst].rc += moved_handles;
        }
        if self.graphs.contains_id(src) {
            self.graphs[src].rc = self.graphs[src].rc.saturating_sub(moved_handles);
            if src_kind == GraphKind::Eager {
                self.maybe_finish_eager(src);
            }
        }
    }

    /// Attach a tensor to a tape graph as a graph tensor (input binding).
    pub(crate) fn attach_to_graph(&mut self, tid: OpId, gid: GraphId) -> Result<OpId, ZyxError> {
        self.assert_graph_alive(gid);
        let (op, graph) = {
            let this = &self;
            let tid = tid;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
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
        let (cid, old_placement) = if matches!(self.ops[op].op, Op::Placement { .. }) {
            (self.data_input_class(gid, op), Some(op))
        } else {
            (self.import_symbolic_op(gid, op), None)
        };
        match &mut self.ops[tid].op {
            Op::Tensor { op: o, graph: g } => {
                *o = cid;
                *g = gid;
            }
            other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
        }
        if let Some(pid) = old_placement {
            self.placement_release(pid);
        }
        self.graphs[gid].rc += rc;
        self.graphs[gid].outputs.push(cid);
        self.graphs[gid].cells.insert(tid);
        Ok(cid)
    }

    pub(crate) fn operand_class(&mut self, gid: GraphId, x: OpId) -> Result<OpId, ZyxError> {
        let (op, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        if !graph.is_null() {
            self.assert_graph_alive(graph);
            if graph == gid {
                return Ok(op);
            }
            self.merge_graph(gid, graph);
            return Ok(op);
        }
        if matches!(self.ops[op].op, Op::Placement { .. }) {
            return Ok(self.data_input_class(gid, op));
        }
        Ok(self.import_symbolic_op(gid, op))
    }

    fn target_graph(&mut self, xs: &[OpId]) -> GraphId {
        let mut tape = None;
        let mut other = None;
        for &x in xs {
            let (_, graph) = {
                let this = &self;
                let tid = x;
                match &this.ops[tid].op {
                    Op::Tensor { op, graph } => (*op, *graph),
                    other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
                }
            };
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
        if !gid.is_null() {
            self.graphs[gid].rc += 1;
            self.graphs[gid].outputs.push(op);
        }
        let id = self.ops.push(OpNode { op: Op::Tensor { op, graph: gid }, class_of: OpId::NULL, next_in_class: OpId::NULL });
        self.rcs.insert(id, 1);
        if !gid.is_null() {
            self.graphs[gid].cells.insert(id);
        }
        id
    }

    // ── leaf constructors ────────────────────────────────────────────────
    pub fn new_constant_tensor(&mut self, value: Constant) -> OpId {
        let op = self.push_op(Op::Const(value));
        self.new_graph_tensor(GraphId::NULL, op)
    }

    pub fn new_variable_tensor<T: Scalar>(&mut self, x: T) -> OpId {
        let op = self.push_op(Op::Variable(Constant::new(x)));
        self.new_graph_tensor(GraphId::NULL, op)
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
        Ok(self.new_eager_tensor_from_parts(shape_id, dtype, buffer))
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
        Ok(self.new_eager_tensor_from_parts(shape_id, dtype, buffer))
    }

    pub(crate) fn new_eager_tensor_from_parts(&mut self, shape: OpId, dtype: DType, data: Arc<Placement>) -> OpId {
        let pid = self.ops.push(OpNode {
            op: Op::Placement { data, dtype, shape },
            class_of: OpId::NULL,
            next_in_class: OpId::NULL,
        });
        self.rcs.insert(pid, 0);
        self.placement_retain(pid);
        self.new_graph_tensor(GraphId::NULL, pid)
    }

    // ── tensor operations ────────────────────────────────────────────────

    pub fn unary(&mut self, x: OpId, uop: UOp) -> OpId {
        self.emit_op([x], true, OpFlush::None, |_, _, [x]| Op::Unary { x, uop }).unwrap()
    }

    pub fn binary(&mut self, x: OpId, y: OpId, bop: BOp) -> Result<OpId, ZyxError> {
        self.emit_op([x, y], true, OpFlush::After, |rt, gid, [x, y]| {
            let (x, y) = if gid.is_null() {
                (x, y)
            } else {
                match (rt.class_rank(x), rt.class_rank(y)) {
                    (rx, 0) if rx > 0 => {
                        let shape = rt.shape_class_global(rt.class_shape(x));
                        (x, rt.push_graph_op(gid, Op::Expand { x: y, shape }))
                    }
                    (0, ry) if ry > 0 => {
                        let shape = rt.shape_class_global(rt.class_shape(y));
                        (rt.push_graph_op(gid, Op::Expand { x, shape }), y)
                    }
                    _ => (x, y),
                }
            };
            Op::Binary { x, y, bop }
        })
    }

    pub fn select(&mut self, cond: OpId, if_true: OpId, if_false: OpId) -> Result<OpId, ZyxError> {
        self.emit_op([cond, if_true, if_false], true, OpFlush::After, |_, _, [cond, if_true, if_false]| {
            Op::Select { cond, if_true, if_false }
        })
    }

    pub fn cast(&mut self, x: OpId, dtype: DType) -> OpId {
        if self.dtype(x) == dtype {
            self.retain(x);
            return x;
        }
        self.emit_op([x], true, OpFlush::None, |rt, gid, [x]| {
            if gid.is_null() && !rt.op_has_variable(x) {
                if let Some(c) = rt.resolve_op_const(x) {
                    return Op::Const(c.cast(dtype));
                }
            }
            Op::Cast { x, dtype }
        })
        .unwrap()
    }

    pub fn bitcast(&mut self, x: OpId, dtype: DType) -> OpId {
        self.emit_op([x], true, OpFlush::None, |_, _, [x]| Op::Bitcast { x, dtype }).unwrap()
    }

    pub fn move_to_device(&mut self, x: OpId, device: Dev) -> Result<OpId, ZyxError> {
        let (target, graph) = loop {
            let (target, graph) = {
                let this = &self;
                let tid = x;
                match &this.ops[tid].op {
                    Op::Tensor { op, graph } => (*op, *graph),
                    other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
                }
            };
            if !graph.is_null() && self.graphs[graph].kind == GraphKind::Eager {
                self.realize(&[x])?;
                continue;
            }
            break (target, graph);
        };
        if graph.is_null() && !matches!(self.ops[target].op, Op::Placement { .. }) {
            self.retain(x);
            return Ok(x);
        }
        if !graph.is_null() {
            self.assert_graph_alive(graph);
            let o = self.push_graph_op(graph, Op::ToDevice { x: target, device, time: 0 });
            return Ok(self.new_graph_tensor(graph, o));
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
            return Ok(self.new_eager_tensor_from_parts(shape, h_dtype, placed));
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
            return Ok(self.new_eager_tensor_from_parts(shape, dtype, placed));
        }
        let bytes = src_shard.len as Dim;
        let chunk = dst_pool.allocate(bytes)?;
        let placed = Arc::new(Placement { shards: vec![Shard { pool: dst_pool, chunk, offset: 0, len: bytes as usize }] });
        crate::backend::copy_to_placement(&data, &placed, bytes)?;
        Ok(self.new_eager_tensor_from_parts(shape, dtype, placed))
    }

    pub fn contiguous(&mut self, x: OpId) -> Result<OpId, ZyxError> {
        let (op, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        if graph.is_null() {
            return Ok({
                self.retain(x);
                x
            });
        }
        if self.graphs[graph].kind == GraphKind::Tape {
            let o = self.push_graph_op(graph, Op::Contiguous { x: op });
            Ok(self.new_graph_tensor(graph, o))
        } else {
            self.realize(&[x])?;
            self.retain(x);
            Ok(x)
        }
    }

    pub fn detach(&mut self, x: OpId) -> Result<OpId, ZyxError> {
        let (op, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        if graph.is_null() {
            return Err(ZyxError::DetachError(format!("detach on non-graph tensor {x}").into()));
        }
        let o = self.push_graph_op(graph, Op::Detach { x: op });
        Ok(self.new_graph_tensor(graph, o))
    }

    pub fn reduce_last_axis(&mut self, x: OpId, rop: BOp) -> Result<OpId, ZyxError> {
        self.emit_op([x], false, OpFlush::Store { force: false }, |rt, _, [x]| {
            let reduce_axis = *rt.class_shape(x).last().expect("reduce_last_axis of scalar");
            Op::Reduce { x, rop, reduce_axis }
        })
    }

    pub(crate) fn dim_op(&self, x: OpId) -> OpId {
        let (op, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        if graph.is_null() && !matches!(self.ops[op].op, Op::Placement { .. }) {
            op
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
        let (target, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        if graph.is_null()
            && let Op::Placement { data, dtype, .. } = &self.ops[target].op
        {
            let (data, dtype) = (Arc::clone(data), *dtype);
            return Ok(self.new_eager_tensor_from_parts(shape_op, dtype, data));
        }
        self.emit_op([x], false, OpFlush::Store { force: false }, |rt, gid, [x]| {
            let shape = rt.import_shape(gid, shape_op);
            Op::Reshape { x, shape }
        })
    }

    pub fn expand(&mut self, x: OpId, shape_id: OpId) -> Result<OpId, ZyxError> {
        let shape_op = self.shape_class_global(self.tensor_shape_exprs(shape_id));
        let (op, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        let force_store = !graph.is_null() && self.graphs[graph].kind == GraphKind::Eager && self.preceded_by_compute(op);
        self.emit_op([x], false, OpFlush::Store { force: force_store }, |rt, gid, [x]| {
            let shape = rt.import_shape(gid, shape_op);
            Op::Expand { x, shape }
        })
    }

    pub fn permute(&mut self, x: OpId, axes: Vec<UAxis>) -> OpId {
        let rank = self.tensor_rank(x);
        if axes.iter().copied().eq(0..rank as UAxis) {
            self.retain(x);
            return x;
        }
        let axes = crate::types::TinyVec::new(&axes);
        self.emit_op([x], false, OpFlush::Store { force: false }, |_, _, [x]| Op::Permute { x, axes }).unwrap()
    }

    pub fn pad_zeros(&mut self, x: OpId, axis: UAxis, lp: OpId, len: OpId) -> OpId {
        let lp_op = self.dim_op(lp);
        let len_op = self.dim_op(len);
        let len_const = self
            .resolve_op_const(len_op)
            .and_then(|c| c.as_dim())
            .expect("pad_zeros: eager-arm len bound must be a resolvable scalar");
        let grows = len_const > self.resolve_shape(x)[axis as usize];
        let (op, graph) = {
            let this = &self;
            let tid = x;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        let force_store =
            grows && !graph.is_null() && self.graphs[graph].kind == GraphKind::Eager && self.preceded_by_compute(op);
        self.emit_op([x], false, OpFlush::Store { force: force_store }, |rt, gid, [x]| {
            let lp = rt.import_symbolic_op(gid, lp_op);
            let len = rt.import_symbolic_op(gid, len_op);
            Op::Pad { x, axis, lp, len }
        })
        .unwrap()
    }

    pub fn narrow(&mut self, x: OpId, axis: UAxis, start: OpId, len: OpId) -> OpId {
        self.emit_op([x], false, OpFlush::Store { force: false }, |rt, gid, [x]| {
            let start_op = rt.dim_op(start);
            let len_op = rt.dim_op(len);
            let start = rt.import_symbolic_op(gid, start_op);
            let len = rt.import_symbolic_op(gid, len_op);
            Op::Narrow { x, axis, start, len }
        })
        .unwrap()
    }

    pub fn flip(&mut self, x: OpId, axes: Vec<UAxis>) -> Result<OpId, ZyxError> {
        let axes = crate::types::TinyVec::new(&axes);
        self.emit_op([x], false, OpFlush::Store { force: false }, |_, _, [x]| Op::Flip { x, axes })
    }

    pub(super) fn stack(&mut self, tensors: &[OpId]) -> Result<OpId, ZyxError> {
        if tensors.is_empty() {
            return Err(ZyxError::shape_error("stack of empty tensor list".into()));
        }
        let mut ops = tensors.to_vec();
        let gid = self.lower_ops(&mut ops, true, OpFlush::Store { force: false })?;
        if !gid.is_null() {
            // Marker distinguishing a tensor stack from a shape stack in class rank.
            let _ = self.push_op(Op::Const(Constant::idx(ops.len() as i64)));
        }
        let op = Op::Stack { ops: ops.into_boxed_slice() };
        let o = if gid.is_null() { self.push_op(op) } else { self.push_graph_op(gid, op) };
        Ok(self.new_graph_tensor(gid, o))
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
        let (op, graph) = {
            let this = &self;
            let tid = dst;
            match &this.ops[tid].op {
                Op::Tensor { op, graph } => (*op, *graph),
                other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
            }
        };
        if !graph.is_null() {
            self.assert_graph_alive(graph);
            let src_op = self.attach_to_graph(src, graph)?;
            let base = self.view_base(op);
            let has_base = matches!(self.ops[base].op, Op::Param { .. } | Op::After { .. });
            if !has_base && self.graphs[graph].kind == GraphKind::Eager {
                return Err(ZyxError::shape_error(
                    "assign: dst view has no materialized base; call `.contiguous()` on the base first".into(),
                ));
            }
            let mut updates: Vec<(OpId, OpId)> = Vec::new();
            if !has_base {
                updates.push((dst, src_op));
            } else {
                let store = self.push_graph_op(graph, Op::Store { dst: op, dst_idx: OpId::NULL, src: src_op });
                let after = self.push_graph_op(graph, Op::After { x: base, dep: store });
                updates.extend(self.graphs[graph].cells.iter().copied().filter_map(|tid| {
                    matches!(self.ops[tid].op, Op::Tensor { graph: g, op: o } if g == graph && o == base)
                        .then_some((tid, after))
                }));
                let dst_new = if op == base { after } else { self.replay_view_over(op, base, after) };
                updates.push((dst, dst_new));
            }
            for (tid, new_op) in updates {
                match &mut self.ops[tid].op {
                    Op::Tensor { op, graph: g } => {
                        *op = new_op;
                        *g = graph;
                    }
                    other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
                }
            }
            if has_base && self.graphs[graph].kind == GraphKind::Eager {
                self.realize(&[dst])?;
            }
            return Ok(());
        }
        if matches!(self.ops[op].op, Op::Placement { .. }) {
            let data = self.placement_data(op);
            let (_, src_graph) = {
                let this = &self;
                let tid = src;
                match &this.ops[tid].op {
                    Op::Tensor { op, graph } => (*op, *graph),
                    other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
                }
            };
            if !src_graph.is_null() {
                self.assert_graph_alive(src_graph);
                if self.graphs[src_graph].kind == GraphKind::Tape {
                    panic!("assign: src belongs to an active tape scope");
                }
                self.realize(&[src])?;
            }
            let (src_buf, bytes) = if let Some(src_buf) = self.leaf_buffer(src) {
                let elems: Dim = dst_shape.iter().product();
                (src_buf, elems * dst_dtype.bit_size() as Dim / 8)
            } else if let Some(value) = self.resolve_symbolic(src) {
                if !dst_shape.is_empty() {
                    return Err(ZyxError::shape_error("assign: cannot assign scalar symbolic to non-scalar dst".into()));
                }
                let vb = value.cast(dst_dtype).to_le_bytes();
                let tmp_id = Pool::Host.allocate(vb.len() as Dim)?;
                {
                    let dstp = Pool::Host.buffer_ptr_mut(tmp_id);
                    unsafe { std::ptr::copy_nonoverlapping(vb.as_ptr(), dstp, vb.len()) };
                }
                let tmp =
                    Arc::new(Placement { shards: vec![Shard { pool: Pool::Host, chunk: tmp_id, offset: 0, len: vb.len() }] });
                (tmp, vb.len() as Dim)
            } else {
                // Fall back to an eager graph store into the leaf buffer.
                let gid = self.eager_graph();
                let dst_shape_op = self.shape_class_global(self.tensor_shape_exprs(dst));
                let dst_op = self.bind_data_input(gid, op, data, dst_dtype, dst_shape_op);
                let src_op = self.operand_class(gid, src)?;
                let store = self.push_graph_op(gid, Op::Store { dst: dst_op, dst_idx: OpId::NULL, src: src_op });
                let after = self.push_graph_op(gid, Op::After { x: dst_op, dep: store });
                let tmp = self.new_graph_tensor(gid, after);
                self.realize(&[tmp])?;
                self.release(tmp);
                return Ok(());
            };
            crate::backend::copy_to_placement(&src_buf, &data, bytes)?;
            return Ok(());
        }
        Err(ZyxError::shape_error("cannot assign to a symbolic tensor".into()))
    }

    /// Realize the given tensors, converting graph rows to buffer leaves or
    /// symbolic values. This is the single realization entry point.
    pub fn realize(&mut self, tids: &[OpId]) -> Result<(), ZyxError> {
        let cells: Vec<(OpId, OpId, GraphId)> = tids
            .iter()
            .filter_map(|&tid| {
                if tid.is_null() || !self.ops.contains_id(tid) {
                    return None;
                }
                let Op::Tensor { op, graph } = &self.ops[tid].op else {
                    panic!("tensor handle {tid:?} is not an Op::Tensor cell")
                };
                Some((tid, *op, *graph))
            })
            .collect();
        let mut gids: Vec<GraphId> = Vec::new();
        for &(_, _, graph) in &cells {
            if !graph.is_null() && !gids.contains(&graph) {
                gids.push(graph);
            }
        }
        for gid in gids {
            self.assert_graph_alive(gid);
            let mut output_set: BTreeSet<OpId> = BTreeSet::new();
            let mut outputs: Vec<(OpId, OpId)> = Vec::new();
            for &(tid, op, graph) in &cells {
                if graph != gid {
                    continue;
                }
                if let Some(leaf) = self.graphs[gid].inputs.get(&op).cloned() {
                    self.restore_input_row(tid, gid, op, leaf);
                    continue;
                }
                output_set.insert(op);
                outputs.push((tid, op));
            }
            // Any live After row in this graph is a side-effecting assign
            // target and must be realized with the requested outputs.
            let has_after = self.graphs[gid].ops.iter().any(|&op| self.is_after(op));
            if has_after {
                let after_tids: Vec<OpId> =
                    self.graphs[gid].cells.iter().copied().filter(|&tid| !tids.contains(&tid)).collect();
                for tid in after_tids {
                    let Op::Tensor { op, graph } = self.ops[tid].op else {
                        panic!("tensor handle {tid:?} is not an Op::Tensor cell")
                    };
                    if graph == gid && self.is_after(op) {
                        output_set.insert(op);
                        outputs.push((tid, op));
                    }
                }
            }
            if output_set.is_empty() {
                self.maybe_finish_eager(gid);
                continue;
            }
            let key = self.compiler.plan_cache_key(self, gid, &output_set);
            if !self.compiler.plan_cache.contains_key(&key) {
                let plan = self.compile_graph(gid, &output_set)?;
                self.compiler.plan_cache.insert(key, plan);
            }
            let out = {
                let plan = self.compiler.plan_cache.get(&key).expect("plan just inserted");
                plan.replay(self, &Map::default())?
            };
            let graph_inputs = std::mem::take(&mut self.graphs[gid].inputs);
            for (tid, op) in outputs {
                let Some(buf) = out.get(&op) else { continue };
                let dtype = self.class_dtype(op);
                let mut dims = self.class_shape(op);
                for d in &mut dims {
                    *d = self.export_symbolic_op(&graph_inputs, *d);
                }
                let shape = self.shape_class_global(dims);
                let pid = self.ops.push(OpNode {
                    op: Op::Placement { data: Arc::clone(buf), dtype, shape },
                    class_of: OpId::NULL,
                    next_in_class: OpId::NULL,
                });
                self.rcs.insert(pid, 0);
                self.placement_retain(pid);
                self.leave_graph_cell(tid, gid, op, pid);
            }
            if self.graphs.contains_id(gid) && self.graphs[gid].rc > 0 {
                self.graphs[gid].inputs = graph_inputs;
            }
            self.maybe_finish_eager(gid);
        }
        Ok(())
    }

    /// Move a graph-owned tensor cell back to a standalone leaf, dropping one
    /// output entry and every graph handle reference held by the cell.
    fn leave_graph_cell(&mut self, tid: OpId, gid: GraphId, op: OpId, new_op: OpId) {
        let rc = *self.rcs.get(&tid).expect("tensor cell has no rc entry");
        self.graphs[gid].cells.remove(&tid);
        match &mut self.ops[tid].op {
            Op::Tensor { op: o, graph: g } => {
                *o = new_op;
                *g = GraphId::NULL;
            }
            other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
        }
        if let Some(pos) = self.graphs[gid].outputs.iter().position(|&o| o == op) {
            self.graphs[gid].outputs.remove(pos);
        }
        for _ in 0..rc {
            self.graph_rc_dec(gid);
        }
    }

    fn restore_input_row(&mut self, tid: OpId, gid: GraphId, op: OpId, leaf: Leaf) {
        match leaf {
            Leaf::Data(_) => {
                let pid = *self.graphs[gid].placement_ids.get(&op).expect("data input has no placement op");
                self.placement_retain(pid);
                self.leave_graph_cell(tid, gid, op, pid);
            }
            Leaf::Symbolic(sop) => self.leave_graph_cell(tid, gid, op, sop),
        }
    }

    fn maybe_finish_eager(&mut self, gid: GraphId) {
        if self.graphs.contains_id(gid) && self.graphs[gid].kind == GraphKind::Eager && self.graphs[gid].rc == 0 {
            self.graph_rc_dec(gid);
        }
    }

    /// Finish a tape scope after realize/drop: deaden the graph, restore
    /// input tensor rows to their leaf/symbolic form and drop the scope ref.
    pub(crate) fn finish_tape(&mut self, gid: GraphId) {
        if !self.graphs.contains_id(gid) {
            return;
        }
        let tids: Vec<OpId> = self.graphs[gid].cells.iter().copied().collect();
        for tid in tids {
            let (op, graph) = {
                let this = &self;
                let tid = tid;
                match &this.ops[tid].op {
                    Op::Tensor { op, graph } => (*op, *graph),
                    other => panic!("tensor handle {tid:?} is not an Op::Tensor cell: {other:?}"),
                }
            };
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
        let bytes = (data.len() * T::bit_size() as usize).div_ceil(8);
        let out = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), bytes) };
        if let Some(c) = self.resolve_symbolic(x) {
            let vb = c.cast(T::dtype()).to_le_bytes();
            out[..vb.len().min(bytes)].copy_from_slice(&vb[..vb.len().min(bytes)]);
            return Ok(());
        }
        self.realize(&[x])?;
        let buf = self.leaf_buffer(x).expect("realized tensor has no buffer");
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

    pub(crate) fn resolve_symbolic_class(&self, gid: GraphId, root: OpId) -> Option<Constant> {
        let leaves = self.symbolic_leaves(gid);
        self.eval_symbolic_op(root, &leaves)
    }

    pub(crate) fn compile_graph(&mut self, gid: GraphId, output_set: &BTreeSet<OpId>) -> Result<Plan, ZyxError> {
        let mut compiler = std::mem::replace(&mut self.compiler, Compiler::new());
        let result = compiler.compile_graph(self, gid, output_set);
        self.compiler = compiler;
        result
    }

}
