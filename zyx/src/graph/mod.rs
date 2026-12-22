// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0
//! E-graph for tensor operation equivalence and optimization.
//!
//! The graph supports rewrites that produce equivalent forms of a computation:
//! - **CSE** (common subexpression elimination) via hashconsing
//! - **Algebraic rewrites** like transpose fusion: `transpose(A) @ transpose(B)` ↔ `(B @ A).transpose()`
//! - **Layout rewrites**: a matmul can be realized as transposed or un-transposed,
//!   with the transpose either fused into the kernel or materialized as a separate
//!   pre-processing step
//! - **Shape rewrites**: reshape and padding can be fused into adjacent ops or
//!   split out as separate nodes
//!
//! Each equivalence class (`EClass`) holds all equivalent node forms. A cost
//! model selects the cheapest extraction for kernel compilation.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::{
    DType, Map, Set, ZyxError,
    backend::{Cmd, CmdQueue, Dev, LaunchArg, Placement, Plan, PlanDim, Pool, ProgramId, Shard},
    dtype::Constant,
    kernel::{BOp, IDX_T, Kernel, Op, OpId, ParamKind},
    runtime::{KernelId, Runtime, TensorData},
    scalar::{bf16, f8e4m3, f8e5m2, f16},
    shape::{Dim, UAxis},
    slab::{Slab, SlabId},
    symbolic::{Expr, ExprId},
    tensor::TensorId,
};

mod autograd;
mod kernelizer;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JitKernelId(pub u32);

impl From<usize> for JitKernelId {
    fn from(v: usize) -> Self {
        Self(v as u32)
    }
}
impl From<JitKernelId> for usize {
    fn from(v: JitKernelId) -> usize {
        v.0 as usize
    }
}
impl SlabId for JitKernelId {
    const ZERO: Self = Self(0);
    const NULL: Self = Self(u32::MAX);
    fn inc(&mut self) {
        self.0 += 1;
    }
}

/// A jit kernel under construction by the kernelizer.
///
/// # Field contracts
///
/// - `kernel`: the kernel IR. All `Param` params — global buffer params and
///   scalar `Param { kind: Variable }` dim params alike — sit in flat head
///   order, and launch-time args bind **positionally** over exactly that
///   sequence (see the gws section of AGENTS.md). No param may be inserted,
///   removed, or reordered after ops referencing it exist: that would silently
///   re-bind every arg.
/// - `loads`: every class this kernel reads, aligned to the kernel's
///   **non-store** `Param` params (`Global` buffers and scalar
///   `Param { kind: Variable }` dim params) in head order — each entry
///   corresponds to exactly one such param: a global buffer class
///   (`Op::Param` with data dtype) for a `Global` param, or a dim-variable
///   class (`Op::Param { dtype: IDX_T, shape: NULL }`) for a `Variable`
///   param. **A `GlobalMut` store target must NOT appear here**: an in-place
///   assign turns dst from a load into a pure store; its buffer slot is
///   carried by `stores` instead. Invariant
///   `loads.len() == number of Global+Variable params` is asserted at
///   extraction. Never shuffle; consumers (exec plan, tape) map entries to
///   pooled values via `buffer_map` / `variable_map` keyed by the originating
///   tensor id resolved through `leaf_map`.
/// - `outputs`: classes whose value this kernel produces; one slot per rc so
///   multi-consumer reloads work.
/// - `stores`: classes written to storage.
///
/// Known pending fix: `assign` handling assumed `loads[0]` was the destination
/// buffer — with variables now also present in `loads`, it must trace the
/// actual buffer class instead of assuming position 0.
#[derive(Debug, Clone)]
pub struct JitKernelData {
    pub(crate) kernel: Kernel,
    pub(crate) outputs: Vec<OpId>,
    pub(crate) loads: Vec<OpId>,
    pub(crate) stores: Vec<OpId>,
}

#[derive(Debug)]
pub struct Graph {
    pub(crate) hashcons: Map<Op, OpId>,
    pub(crate) ops: Slab<OpId, OpNode>,
    pub(crate) jit_kernels: Slab<JitKernelId, JitKernelData>,
    pub(crate) leaf_classes: Vec<OpId>,
    pub(crate) leaf_map: Map<OpId, TensorId>,
    // Number of alive graph tensors (TensorState::Graph) referencing this graph.
    // Incremented at every graph-tensor birth, decremented when a tensor dies
    // (release), is eagerified, or is dropped.
    pub(crate) ref_count: u64,
    // Tape scope has ended (Tape::drop ran); no new ops may use this graph.
    // The graph is removed from the slab only when dead && ref_count == 0, which
    // guarantees no stale tensor ever observes a reused GraphId.
    pub(crate) dead: bool,
    /// Allocator for [`Op::Param`] `cons_id`s.
    pub(crate) max_cons_id: u32,
}

impl Graph {
    /// Cleanup - when graph is no longer needed, but cannot be dropped yet, so it's marked dead
    pub fn mark_dead(&mut self) {
        self.dead = true;
        self.hashcons = Map::default();
        self.ops = Slab::new();
        self.jit_kernels = Slab::new();
        self.leaf_map = Map::default();
    }

    pub fn new() -> Self {
        Self {
            hashcons: Map::default(),
            ops: Slab::new(),
            jit_kernels: Slab::new(),
            leaf_map: Map::default(),
            leaf_classes: Vec::new(),
            ref_count: 0,
            dead: false,
            max_cons_id: 0,
        }
    }

    pub fn push_op(&mut self, op: Op) -> OpId {
        if let Some(&nid) = self.hashcons.get(&op) {
            return self.ops[nid].class_of;
        }
        let nid = self.ops.push(OpNode { op: op.clone(), class_of: OpId::NULL, next_in_class: OpId::NULL });
        self.ops[nid].class_of = nid;
        self.hashcons.insert(op, nid);
        nid
    }

    /// Iterates a class's variant nodes in insertion order (oldest first) by
    /// walking the intrusive `next_in_class` chain.
    pub(crate) fn class_nodes(&self, cid: OpId) -> impl Iterator<Item = OpId> + '_ {
        let mut cur = cid;
        std::iter::from_fn(move || {
            if cur.is_null() {
                return None;
            }
            let nid = cur;
            cur = self.ops[cur].next_in_class;
            Some(nid)
        })
    }

    /// Appends a variant node to a class's intrusive chain (insertion order).
    pub(crate) fn class_push(&mut self, cid: OpId, nid: OpId) {
        debug_assert_eq!(self.ops[nid].next_in_class, OpId::NULL);
        let mut cur = cid;
        while !self.ops[cur].next_in_class.is_null() {
            cur = self.ops[cur].next_in_class;
        }
        self.ops[cur].next_in_class = nid;
    }

    /// Mints `node` as a new variant of `class_of`: pushes it into the nodes
    /// slab, registers it in the hashcons map and appends it to the class's
    /// intrusive chain.
    ///
    /// A node joins exactly one class (its `class_of`); additional outputs of
    /// multi-output nodes are referenced through the node's own fields, never
    /// through extra chain membership.
    pub(crate) fn mint_node(&mut self, node: Op, class_of: OpId) -> OpId {
        let nid = self.ops.push(OpNode { op: node.clone(), class_of, next_in_class: OpId::NULL });
        self.hashcons.insert(node, nid);
        self.class_push(class_of, nid);
        nid
    }

    pub fn is_leaf(&self, class_id: OpId) -> bool {
        self.class_nodes(class_id).any(|nid| matches!(&self.ops[nid].op, Op::Param { .. }))
    }

    /// Walks back through single-input movement nodes until reaching dst's base
    /// leaf class (a key of `leaf_map`). Used to find which leaf buffer an
    /// `After` class's store aliases.
    pub(crate) fn base_leaf(&self, mut c: OpId) -> OpId {
        loop {
            if self.leaf_map.contains_key(&c) {
                return c;
            }
            let mut next = None;
            for nid in self.class_nodes(c) {
                match &self.ops[nid].op {
                    Op::Reshape { x, .. }
                    | Op::Expand { x, .. }
                    | Op::Permute { x, .. }
                    | Op::Flip { x, .. }
                    | Op::Pad { x, .. }
                    | Op::Narrow { x, .. }
                    | Op::ToDevice { x, .. }
                    | Op::After { x, .. } => next = Some(*x),
                    _ => {}
                }
            }
            c = next.unwrap_or_else(|| panic!("assign dst class {c:?} must be a realized leaf or a movement chain over one"));
        }
    }

    /// Whether `class_id` is the output of an in-place `assign` — a class whose
    /// value lives in (aliases) dst's realized leaf buffer.
    pub fn is_after(&self, class_id: OpId) -> bool {
        self.class_nodes(class_id).any(|nid| matches!(&self.ops[nid].op, Op::After { .. }))
    }

    /// Rebuild `view`'s movement chain over `new_base` instead of `base`.
    ///
    /// `view` must be a single-input movement chain bottoming at `base` — the
    /// exact shape an assign target may take (`has_base` walks the same set).
    /// An in-place assign uses this to give the view the post-store value
    /// without a second `After`: `Narrow(After(base, store))`, the shape
    /// tinygrad builds with `t.uop.substitute({ib: target.after(store)})`.
    pub(crate) fn replay_view_over(&mut self, view: OpId, base: OpId, new_base: OpId) -> OpId {
        let mut chain: Vec<Op> = Vec::new();
        let mut cur = view;
        while cur != base {
            let op = self.ops[cur].op.clone();
            let next = match &op {
                Op::Reshape { x, .. }
                | Op::Permute { x, .. }
                | Op::Pad { x, .. }
                | Op::Expand { x, .. }
                | Op::Flip { x, .. }
                | Op::Narrow { x, .. } => *x,
                ref op => panic!("assign: view class {cur:?} is not a movement op: {op:?}"),
            };
            chain.push(op);
            cur = next;
        }
        let mut out = new_base;
        while let Some(mut op) = chain.pop() {
            match &mut op {
                Op::Reshape { x, .. }
                | Op::Permute { x, .. }
                | Op::Pad { x, .. }
                | Op::Expand { x, .. }
                | Op::Flip { x, .. }
                | Op::Narrow { x, .. } => *x = out,
                _ => unreachable!(),
            }
            out = self.push_op(op);
        }
        out
    }

    pub fn push_to_device(&mut self, x: OpId, device: Dev, time: u64) -> OpId {
        let node = Op::ToDevice { x, device, time };
        if let Some(&nid) = self.hashcons.get(&node) {
            if let Op::ToDevice { time: node_time, .. } = &mut self.ops[nid].op {
                *node_time = time;
            }
            return self.ops[nid].class_of;
        }
        let nid = self.ops.push(OpNode { op: node.clone(), class_of: OpId::NULL, next_in_class: OpId::NULL });
        self.ops[nid].class_of = nid;
        self.hashcons.insert(node, nid);
        nid
    }

    /// Topologically sorts the classes reachable from `outputs` (consumers
    /// first, the returned vector is reversed into dependency order).
    ///
    /// With `WITHOUT_KERNELS`, [`Op::Program`] nodes are ignored when
    /// collecting dependencies and the walk stops at the classes in `inputs`
    /// (a boundary input contributes only its non-boundary kernel inputs).
    /// Used when iterating the structural graph — e.g. fusing remaining ops
    /// into kernels — where kernel nodes would add spurious input
    /// dependencies between classes and boundary classes must not be walked
    /// through into other regions. When `allowed` is `Some`, the walk never
    /// leaves that set.
    ///
    /// # Why boundary shape classes are absent from the order
    ///
    /// Because `deps` prunes a boundary class's `parameters`, a boundary
    /// leaf's shape stack never enters the returned order — by design, not by
    /// accident: shapes are purely symbolic metadata, never values flowing
    /// between kernels ("a shape dimension is a result of a kernel" was
    /// abandoned). Load kernels re-materialize their shapes themselves via
    /// `replay_symbolic_into_kernel`, exactly as the eager path does with
    /// `Runtime::replay_symbolic_into_kernel`. Consequently a missing shape
    /// class here must NOT be treated as a lost dependency; conversely, if a
    /// load kernel ever needs to consume a *computed* dim class, that is an
    /// invariant violation and panics inside replay rather than being fed
    /// through this sort.
    pub fn topo_sort_classes<const WITHOUT_KERNELS: bool>(
        &self,
        inputs: &Set<OpId>,
        outputs: &BTreeSet<OpId>,
        allowed: Option<&Set<OpId>>,
    ) -> Vec<OpId> {
        // Dead classes (unconsumed, not an output) are harmless: traversal
        // never reaches them, so they neither appear in `rcs` nor stall
        // anything. What must NEVER happen is a *reachable* class failing
        // to emit — that would mean its consumers' token accounting is
        // broken and everything depending on it silently drops out of the
        // order. Checked only in the global sort: region-restricted walks
        // legitimately cannot see consumers outside their boundary.
        let mut rcs: Map<OpId, u32> = Map::default();
        let mut stack: Vec<OpId> = outputs.iter().copied().collect();
        while let Some(cid) = stack.pop() {
            rcs.entry(cid).and_modify(|rc| *rc += 1).or_insert_with(|| {
                let deps = self.deps::<WITHOUT_KERNELS>(inputs, cid);
                stack.extend(deps.into_iter().filter(|d| allowed.is_none_or(|a| a.contains(d))));
                1
            });
        }

        let mut order = Vec::new();
        let mut internal_rcs: Map<OpId, u32> = Map::default();
        let mut stack: Vec<OpId> = outputs.iter().copied().collect();
        while let Some(cid) = stack.pop() {
            if let Some(&rc) = rcs.get(&cid) {
                let visited = internal_rcs.entry(cid).and_modify(|c| *c += 1).or_insert(1);
                if rc == *visited {
                    order.push(cid);
                    let deps = self.deps::<WITHOUT_KERNELS>(inputs, cid);
                    stack.extend(deps.into_iter().filter(|d| allowed.is_none_or(|a| a.contains(d))));
                }
            }
        }
        if cfg!(debug_assertions) && !WITHOUT_KERNELS && allowed.is_none() {
            for (cid, &rc) in rcs.iter() {
                let visited = internal_rcs.get(cid).copied().unwrap_or(0);
                if visited == rc {
                    continue;
                }
                let mut report = String::new();
                let mut frontier = vec![*cid];
                let mut seen: Set<OpId> = Set::default();
                while let Some(c) = frontier.pop() {
                    if !seen.insert(c) {
                        continue;
                    }
                    let v = internal_rcs.get(&c).copied().unwrap_or(0);
                    let r = rcs.get(&c).copied().unwrap_or(0);
                    let types: Vec<String> = self
                        .class_nodes(c)
                        .map(|n| format!("{:?}", self.ops[n].op))
                        .map(|s| s.split(" OpId").next().unwrap_or(&s).to_string())
                        .collect();
                    report.push_str(&format!("\n  {c:?} rc={r} visited={v} types={types:?}"));
                    let mut parents: Set<OpId> = Set::default();
                    for (_, nd) in self.ops.iter() {
                        if nd.op.parameters().any(|q| q == c) && rcs.contains_key(&nd.class_of) {
                            parents.insert(nd.class_of);
                        }
                    }
                    for p in parents {
                        let pv = internal_rcs.get(&p).copied().unwrap_or(0);
                        let pr = rcs.get(&p).copied().unwrap_or(0);
                        report.push_str(&format!(" <- {p:?}(rc={pr},visited={pv})"));
                        if pv != pr && !seen.contains(&p) {
                            frontier.push(p);
                        }
                    }
                }
                panic!(
                    "topo sort: reachable class {cid:?} did not emit (visited {visited} of rc {rc}) — token accounting broken. Chain:{report}"
                );
            }
        }
        order.reverse();
        order
    }

    /// Verifies that the class dependency graph under the extraction view
    /// ([`Self::extract_deps`]) is acyclic. A cycle means some kernel stores a
    /// value whose structural descendants are consumed by earlier kernels —
    /// no valid execution order exists.
    ///
    /// # Panics
    ///
    /// Panics with the offending dependency chain if a cycle is found, or if
    /// the walk exceeds 10 000 steps.
    pub(crate) fn verify(&self) {
        // Iterative colored DFS: 1 = on stack (gray), 2 = done (black).
        let mut color: Map<OpId, u8> = Map::default();
        let mut parent: Map<OpId, OpId> = Map::default();
        for root in self.ops.iter().filter(|(id, nd)| nd.class_of == *id).map(|(id, _)| id) {
            let mut steps = 0;
            let mut stack = vec![(root, false)];
            while let Some((cid, processed)) = stack.pop() {
                steps += 1;
                if steps > 10_000 {
                    panic!("graph::verify did not finish in 10000 steps");
                }
                if processed {
                    color.insert(cid, 2);
                    continue;
                }
                match color.get(&cid).copied() {
                    Some(2) => continue,
                    // 1 = gray: the class is on the current DFS path — cycle.
                    Some(1) | Some(_) => {
                        let mut chain = vec![cid];
                        let mut cur = cid;
                        while let Some(&p) = parent.get(&cur) {
                            chain.push(p);
                            cur = p;
                            if cur == cid || chain.len() > 100 {
                                break;
                            }
                        }
                        panic!("graph::verify: dependency cycle through classes {chain:?}");
                    }
                    None => {}
                }
                color.insert(cid, 1);
                stack.push((cid, true));
                for d in self.extract_deps(cid) {
                    if !d.is_null() && color.get(&d) != Some(&2) {
                        parent.insert(d, cid);
                        stack.push((d, false));
                    }
                }
            }
        }
    }

    /// Dependencies of class `cid` for [`Self::topo_sort_classes`].
    ///
    /// With `WITHOUT_KERNELS`, [`Op::Program`] nodes are ignored and a
    /// boundary class (in `inputs`) contributes only its non-boundary kernel
    /// inputs; otherwise every op's [`Op::parameters`] is used.
    fn deps<const WITHOUT_KERNELS: bool>(&self, inputs: &Set<OpId>, cid: OpId) -> Vec<OpId> {
        let mut deps = Vec::new();
        for nid in self.class_nodes(cid) {
            match self.ops[nid].op {
                Op::Program { inputs: kin, .. } => {
                    if WITHOUT_KERNELS && !inputs.contains(&cid) {
                        continue;
                    }
                    let Op::Stack { ref ops } = self.ops[kin].op else {
                        unreachable!()
                    };
                    for p in ops.iter() {
                        // A fused in-place self-update reads the buffer it
                        // writes, so the kernel is its own producer. That edge
                        // is not a dependency (it would be a cycle).
                        if *p != cid && !deps.contains(p) && !(WITHOUT_KERNELS && inputs.contains(p)) {
                            deps.push(*p);
                        }
                    }
                }
                Op::Kernel(ref inner) => {
                    if WITHOUT_KERNELS && !inputs.contains(&cid) {
                        continue;
                    }
                    for p in inner.inputs.iter() {
                        if *p != cid && !deps.contains(p) && !(WITHOUT_KERNELS && inputs.contains(p)) {
                            deps.push(*p);
                        }
                    }
                }
                ref node => {
                    if WITHOUT_KERNELS && inputs.contains(&cid) {
                        continue;
                    }
                    for p in node.parameters() {
                        if !deps.contains(&p) {
                            deps.push(p);
                        }
                    }
                }
            }
        }
        deps
    }

    /// Dependencies of class `cid` under the **extraction** view: once a
    /// class is produced by a jit kernel (or [`Op::ToDevice`]), its
    /// scheduling dependencies are exactly those producers' inputs. The
    /// e-graph keeps competing derivations on the class, and following them
    /// alongside kernel inputs creates false cycles (a kernel may recompute
    /// a value whose structural path runs through another kernel's stores).
    ///
    /// [`Op::After`] edges and in-place stores are kept regardless: they
    /// encode store *ordering* between in-place writes, not an alternative
    /// derivation.
    ///
    /// Used by [`Self::topo_sort_for_extract`] and [`Self::verify`].
    fn extract_deps(&self, cid: OpId) -> Vec<OpId> {
        let mut kdeps: Vec<OpId> = Vec::new();
        for nid in self.class_nodes(cid) {
            match self.ops[nid].op {
                Op::Program { inputs, .. } => {
                    let Op::Stack { ref ops } = self.ops[inputs].op else {
                        unreachable!()
                    };
                    for p in ops.iter() {
                        // Fused in-place self-update: the kernel reads the buffer
                        // it writes, so its own class is an input. Skip that
                        // self-edge (a cycle, not a dependency).
                        if *p != cid && !kdeps.contains(p) {
                            kdeps.push(*p);
                        }
                    }
                }
                Op::ToDevice { x, .. } if !kdeps.contains(&x) => {
                    kdeps.push(x);
                }
                _ => {}
            }
        }
        if kdeps.is_empty() {
            return self.deps::<false>(&Set::default(), cid);
        }
        for nid in self.class_nodes(cid) {
            if let Op::After { x, dep } = &self.ops[nid].op {
                for p in [x, dep] {
                    if !kdeps.contains(p) {
                        kdeps.push(*p);
                    }
                }
            }
            if let Op::Store { dst, dst_idx, src } = &self.ops[nid].op {
                for p in [dst, dst_idx, src] {
                    if !p.is_null() && !kdeps.contains(p) {
                        kdeps.push(*p);
                    }
                }
            }
        }
        kdeps
    }

    /// Topological order of classes for [`Self::extract`]: like
    /// [`Self::topo_sort_classes`] but using the extraction view
    /// ([`Self::extract_deps`]) for dependencies.
    fn topo_sort_for_extract(&self, outputs: &BTreeSet<OpId>) -> Vec<OpId> {
        let mut rcs: Map<OpId, u32> = Map::default();
        let mut stack: Vec<OpId> = outputs.iter().copied().collect();
        while let Some(cid) = stack.pop() {
            rcs.entry(cid).and_modify(|rc| *rc += 1).or_insert_with(|| {
                stack.extend(self.extract_deps(cid));
                1
            });
        }

        let mut order = Vec::new();
        let mut internal_rcs: Map<OpId, u32> = Map::default();
        let mut stack: Vec<OpId> = outputs.iter().copied().collect();
        while let Some(cid) = stack.pop() {
            if let Some(&rc) = rcs.get(&cid) {
                let visited = internal_rcs.entry(cid).and_modify(|c| *c += 1).or_insert(1);
                if rc == *visited {
                    order.push(cid);
                    stack.extend(self.extract_deps(cid));
                }
            }
        }
        if cfg!(debug_assertions) {
            for (cid, &rc) in rcs.iter() {
                let visited = internal_rcs.get(cid).copied().unwrap_or(0);
                assert_eq!(visited, rc, "extraction topo: reachable class {cid:?} did not emit (visited {visited} of rc {rc})");
            }
        }
        order.reverse();
        order
    }

    pub fn debug(&self) {
        let line = "─".repeat(60);
        println!("\n{}", line);
        println!("  E-Graph");
        println!("{}", line);
        for cid in self.ops.iter().filter(|(id, nd)| nd.class_of == *id).map(|(id, _)| id) {
            // A Custom node's self-headed class holds no value (each output
            // lives in its own Index-accessor class) — shape/dtype of the
            // constructor row itself is a category error that fails loudly
            // in shape()/dtype(), so print the output descriptors instead.
            if let Op::Kernel(inner) = &self.ops[cid].op {
                let outs: Vec<String> =
                    inner.outputs.iter().map(|(c, s, d)| format!("{c:?}: shape={:?} dtype={d:?}", self.dims(*s))).collect();
                println!("Class {:?} Custom outputs=[{}]", cid, outs.join(", "));
            } else {
                let shape_str = format!("{:?}", self.shape(cid));
                let dtype_str = format!("{:?}", self.dtype(cid));
                println!("Class {:?} shape={} dtype={}", cid, shape_str, dtype_str);
            }
            for nid in self.class_nodes(cid) {
                let inputs: Vec<OpId> = self.ops[nid].op.parameters().collect();
                let name = match self.ops[nid].op {
                    Op::Reduce { rop, .. } => format!("Reduce {:?}", rop),
                    Op::Binary { bop, .. } => format!("Binary {:?}", bop),
                    Op::Select { .. } => "Select".into(),
                    Op::Store { .. } => "Store".into(),
                    Op::After { .. } => "After".into(),
                    Op::Unary { uop, .. } => format!("Unary {:?}", uop),
                    Op::Cast { dtype, .. } => format!("Cast {:?}", dtype),
                    Op::Bitcast { dtype, .. } => format!("Bitcast {:?}", dtype),
                    Op::Program { .. } => "Kernel".to_string(),
                    Op::Kernel { .. } => "Custom".to_string(),
                    Op::Reshape { .. } => "Reshape".into(),
                    Op::Expand { .. } => "Expand".into(),
                    Op::Permute { .. } => "Permute".into(),
                    Op::Flip { .. } => "Flip".into(),
                    Op::Pad { .. } => "Pad".into(),
                    Op::Narrow { .. } => "Narrow".into(),
                    Op::Stack { ref ops } => format!("Stack {:?}", ops),
                    Op::Index { vec, idx } => format!("Index {vec:?}[{idx}]"),
                    Op::ToDevice { device, time, .. } => format!("ToDevice {:?} time={}", device, time),
                    Op::Contiguous { .. } => "Contiguous".into(),
                    Op::Detach { .. } => "Detach".into(),
                    Op::Const(v) => format!("Const {:?}", v),
                    Op::Param { dtype, .. } => format!("Param {:?}", dtype),
                    _ => todo!(),
                };
                println!("  {name} {nid:?}: inputs={inputs:?}");
            }
        }
        println!("{}\n", line);
    }

    /// After extraction, inserts [`Op::ToDevice`] transfers on the extracted
    /// path wherever a chosen kernel consumes a class placed on a different
    /// device, and returns the repaired node list in topological order.
    ///
    /// Only the extracted producer/consumer pairs are considered: a class may
    /// hold kernels on several devices (every fusion is autotuned on all of
    /// them), and no transfer is needed when extraction chose the same-device
    /// producer. A transfer is added only on a real mismatch between the
    /// consumer kernel's device and the placement of its input on the
    /// extracted path (chosen kernel output, chosen transfer output, or
    /// realized leaf buffer). User-inserted [`Op::ToDevice`] nodes are kept
    /// as-is and reused through hashconsing.
    pub fn add_memory_ops(
        &mut self,
        buffer_map: &Map<TensorId, Arc<Placement>>,
        chosen: &[OpId],
        class_bytes: &Map<OpId, Dim>,
    ) -> Vec<OpId> {
        // Pool each class lives in on the extracted path. Chosen kernel
        // outputs live in their kernel's pool, chosen transfers in their
        // target pool, realized leaves in their buffer pool. Variable leaves
        // have no buffer and no placement — they bind at launch.
        let mut pool_of: Map<OpId, Pool> = Map::default();
        for (&cid, &tid) in &self.leaf_map {
            if let Some(buf) = buffer_map.get(&tid) {
                let [Shard { pool, .. }] = &buf.shards[..] else {
                    todo!("multi-shard leaf in add_memory_ops")
                };
                pool_of.insert(cid, *pool);
            }
        }

        let mut repaired: Vec<OpId> = Vec::with_capacity(chosen.len());
        let mut emitted: Set<OpId> = Set::default();
        for &nid in chosen {
            let (device_id, inputs, class_of) = match &self.ops[nid].op {
                Op::Program { info, inputs, .. } => {
                    debug_assert_ne!(info.0.dev, Dev::Auto);
                    (info.0.dev, *inputs, self.ops[nid].class_of)
                }
                Op::ToDevice { x, device, .. } => {
                    // Pool is always derived from the device, never the reverse.
                    let dst_pool = device.pool();
                    let time = pool_of.get(&x).copied().filter(|&src| src != dst_pool).map_or(0, |src| {
                        let bytes = *class_bytes.get(&x).expect("add_memory_ops: ToDevice input has no byte size");
                        crate::backend::copy_cost(src, dst_pool, bytes)
                    });
                    if let Op::ToDevice { time: node_time, .. } = &mut self.ops[nid].op {
                        *node_time = time;
                    }
                    pool_of.insert(self.ops[nid].class_of, dst_pool);
                    if emitted.insert(nid) {
                        repaired.push(nid);
                    }
                    continue;
                }
                _ => unreachable!("add_memory_ops runs on extracted nodes, which are only Kernel/ToDevice"),
            };
            let dev_pool = device_id.pool();
            if let Op::Program { outputs, .. } = self.ops[nid].op {
                let Op::Stack { ref ops } = self.ops[outputs].op else {
                    unreachable!()
                };
                for &oc in ops {
                    pool_of.insert(oc, dev_pool);
                }
            }
            let Op::Stack { ref ops } = self.ops[inputs].op else {
                unreachable!("add_memory_ops: kernel inputs must be a Stack class, got {:?}", self.ops[inputs].op)
            };
            let inputs: Vec<OpId> = ops.to_vec();
            let mut new_inputs: Option<Vec<OpId>> = None;
            for (i, &input_cid) in inputs.iter().enumerate() {
                if pool_of.get(&input_cid) == Some(&dev_pool) {
                    continue;
                }
                if !pool_of.contains_key(&input_cid) {
                    // No buffer on the extracted path (variable leaf bound at
                    // launch) — nothing to transfer.
                    continue;
                }
                let src_pool = *pool_of.get(&input_cid).expect("add_memory_ops: placed input has no pool");
                let bytes = *class_bytes.get(&input_cid).expect("add_memory_ops: kernel input has no byte size");
                let time = crate::backend::copy_cost(src_pool, dev_pool, bytes);
                let to_cid = self.push_to_device(input_cid, device_id, time);
                if to_cid != class_of {
                    let tnode = Op::ToDevice { x: input_cid, device: device_id, time };
                    let tnid = *self.hashcons.get(&tnode).expect("push_to_device just inserted the transfer");
                    pool_of.insert(to_cid, dev_pool);
                    if emitted.insert(tnid) {
                        repaired.push(tnid);
                    }
                    let new_inputs = new_inputs.get_or_insert_with(|| inputs.clone());
                    new_inputs[i] = to_cid;
                }
            }
            if let Some(new_inputs) = new_inputs {
                let stack = self.push_op(Op::Stack { ops: new_inputs.into_boxed_slice() });
                if let Op::Program { inputs: node_inputs, .. } = &mut self.ops[nid].op {
                    *node_inputs = stack;
                }
            }
            if emitted.insert(nid) {
                repaired.push(nid);
            }
        }
        repaired
    }

    /// Hash of the graph structure (hashcons), output classes, and the shape
    /// and dtype of every class. Deterministic across equivalent graphs — used
    /// as a cache key for compiled plans.
    ///
    /// Shape and dtype must be part of the key: two graphs with the same node
    /// structure but different shapes/dtypes (e.g. an `f32[10]` sin vs an
    /// `f32[3]` sin) would otherwise share a plan with wrong allocation sizes.
    #[must_use]
    pub fn cache_key(&self, outputs: &BTreeSet<OpId>) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();

        for (node, &id) in &self.hashcons {
            id.hash(&mut hasher);
            node.hash(&mut hasher);
        }

        for &cid in outputs {
            cid.hash(&mut hasher);
        }

        hasher.finish()
    }

    /// Returns the set of Kernel/ToDevice nodes forming the cheapest valid computation from leaves
    /// to all outputs.
    ///
    /// # Cost model
    ///
    /// Only [`Op::Program`] and [`Op::ToDevice`] carry real costs (execution time in nanoseconds).
    /// All other node types (Expand, Reshape, Cast, Binary, Unary, etc.) are structural/fusing
    /// artifacts — they represent intermediate graph transformations that must be fused into kernels
    /// by [`Self::kernelize`] before extraction.
    ///
    /// # Invariant
    ///
    /// A path composed exclusively of [`Op::Program`] and [`Op::ToDevice`] nodes must exist
    /// from leaves (the only realized classes) to every output class. Without this path the output
    /// cannot be computed, because non-Kernel/ToDevice nodes have no associated runtime cost.
    ///
    /// Dead graph regions (classes with no kernel path) are harmless as long as they don't appear
    /// on output computation paths. [`Self::kernelize`] is responsible for ensuring every output
    /// class satisfies this invariant by fusing enough nodes into kernels.
    ///
    /// # Panics
    ///
    /// Panics if any output class lacks a producer path through Kernel or ToDevice nodes.
    #[must_use]
    pub fn extract(&self, outputs: &BTreeSet<OpId>, leaf_pools: &Map<OpId, Pool>, class_bytes: &Map<OpId, Dim>) -> Vec<OpId> {
        let order = self.topo_sort_for_extract(outputs);

        let n = self.ops.ids().count();
        let is_leaf: Vec<bool> = (0..n)
            .map(|i| {
                let cid = OpId(i as u32);
                self.class_nodes(cid).any(|nid| matches!(&self.ops[nid].op, Op::Param { .. }))
            })
            .collect();

        // Candidate producer nodes per class: Kernel and ToDevice nodes. Multiple
        // kernels may produce the same class (different fusions compete in
        // extraction); a leaf class is already realized and never needs one.
        #[derive(Clone, Copy)]
        struct Cand {
            nid: OpId,
        }
        let mut cands: Vec<Vec<Cand>> = vec![Vec::new(); n];
        let nn = n;
        let mut node_in: Vec<Vec<OpId>> = vec![Vec::new(); nn];
        let mut node_out: Vec<Vec<OpId>> = vec![Vec::new(); nn];
        let mut node_time: Vec<u64> = vec![0; nn];
        let mut node_pool: Vec<Option<Pool>> = vec![None; nn];
        for &cid in &order {
            for nid in self.class_nodes(cid) {
                let (time, pool, inputs, outputs) = match &self.ops[nid].op {
                    Op::Program { inputs, outputs, info, .. } => {
                        let time = info.1;
                        let Op::Stack { ref ops } = self.ops[*inputs].op else {
                            unreachable!("extract: kernel inputs must be a Stack class, got {:?}", self.ops[*inputs].op)
                        };
                        let ins = ops.to_vec();
                        let Op::Stack { ref ops } = self.ops[*outputs].op else {
                            unreachable!("extract: kernel outputs must be a Stack class, got {:?}", self.ops[*outputs].op)
                        };
                        (time, Some(info.0.dev.pool()), ins, ops.to_vec())
                    }
                    Op::ToDevice { x, device, .. } => {
                        let outputs = vec![self.ops[nid].class_of];
                        (0, Some(device.pool()), vec![*x], outputs)
                    }
                    _ => continue,
                };
                node_time[nid.0 as usize] = time;
                node_pool[nid.0 as usize] = pool;
                node_in[nid.0 as usize] = inputs.clone();
                node_out[nid.0 as usize] = outputs.clone();
                cands[cid.0 as usize].push(Cand { nid });
            }
        }

        // After classes alias their base leaf buffer; their value comes from the
        // assign writing in-place over the previous version of that buffer.
        // Needing an After class forces its whole assign chain to run (every
        // earlier After plus the assign classes) — otherwise the in-place store
        // kernels of chained assigns get dropped. Mirrors the backward walk below.
        let mut after_chain: Vec<Vec<OpId>> = vec![Vec::new(); n];
        for &cid in &order {
            let mut chain = Vec::new();
            let mut cur = cid;
            while let Some(nid2) = self.class_nodes(cur).find(|&nid| matches!(&self.ops[nid].op, Op::After { .. })) {
                let Op::After { x, dep } = &self.ops[nid2].op else {
                    unreachable!()
                };
                chain.push(*x);
                chain.push(*dep);
                if *x == cur {
                    break;
                }
                cur = *x;
            }
            after_chain[cid.0 as usize] = chain;
        }

        struct Ctx<'a> {
            outputs: &'a BTreeSet<OpId>,
            order: &'a [OpId],
            cands: &'a [Vec<Cand>],
            node_in: &'a [Vec<OpId>],
            node_out: &'a [Vec<OpId>],
            after_chain: &'a [Vec<OpId>],
            is_leaf: &'a [bool],
        }

        impl Ctx<'_> {
            /// The classes that still must be produced (`pending`, in topological
            /// order) and the classes already produced, derived from `selected`.
            fn pending_and_produced(&self, selected: &Set<OpId>) -> (Vec<OpId>, Set<OpId>) {
                let mut produced: Set<OpId> = Set::default();
                let mut requested: Set<OpId> = self.outputs.iter().copied().collect();
                for &nid in selected {
                    for &o in &self.node_out[nid.0 as usize] {
                        produced.insert(o);
                    }
                    for &i in &self.node_in[nid.0 as usize] {
                        requested.insert(i);
                    }
                }
                loop {
                    let mut add: Vec<OpId> = Vec::new();
                    for &c in &requested {
                        for &r in &self.after_chain[c.0 as usize] {
                            if !requested.contains(&r) {
                                add.push(r);
                            }
                        }
                    }
                    if add.is_empty() {
                        break;
                    }
                    for r in add {
                        requested.insert(r);
                    }
                }
                let mut pending = Vec::new();
                for &c in self.order {
                    if !produced.contains(&c)
                        && requested.contains(&c)
                        && !self.is_leaf[c.0 as usize]
                        && !self.cands[c.0 as usize].is_empty()
                    {
                        pending.push(c);
                    }
                }
                (pending, produced)
            }

        }

        let ctx = Ctx {
            outputs,
            order: &order,
            cands: &cands,
            node_in: &node_in,
            node_out: &node_out,
            after_chain: &after_chain,
            is_leaf: &is_leaf,
        };

        // Exact reverse-topological DP. State carries, for every unprocessed
        // class that is already required, the set of consumer target pools
        // that need it (one bit per pool); leaf classes are folded as soon as
        // their last possible consumer is processed. When a producer is
        // chosen, every required output pays its pending transfers once per
        // target pool and every input is marked required on the producer's
        // pool. This is exact: two histories reaching the same state have the
        // same future costs, so only the cheaper one survives.
        let winning = {
            const NEED_BIT: u64 = 1 << 63;
            type DpState = Vec<(OpId, u64)>;

            fn dp_get(s: &DpState, id: OpId) -> Option<u64> {
                s.binary_search_by_key(&id.0, |&(k, _)| k.0).ok().map(|i| s[i].1)
            }
            fn dp_put(s: &mut DpState, id: OpId, val: u64) {
                if val == 0 {
                    if let Ok(i) = s.binary_search_by_key(&id.0, |&(k, _)| k.0) {
                        s.remove(i);
                    }
                    return;
                }
                match s.binary_search_by_key(&id.0, |&(k, _)| k.0) {
                    Ok(i) => s[i].1 = val,
                    Err(i) => s.insert(i, (id, val)),
                }
            }
            fn dp_remove(s: &mut DpState, id: OpId) {
                if let Ok(i) = s.binary_search_by_key(&id.0, |&(k, _)| k.0) {
                    s.remove(i);
                }
            }
            fn mark_needed(st: &mut DpState, x: OpId, bit: u64, is_leaf: &[bool], after_deps: &[Vec<OpId>]) {
                if !is_leaf[x.0 as usize] {
                    let old = dp_get(st, x).unwrap_or(NEED_BIT);
                    dp_put(st, x, (old | NEED_BIT) | bit);
                }
                for &r in &after_deps[x.0 as usize] {
                    if r == x || is_leaf[r.0 as usize] {
                        continue;
                    }
                    let old = dp_get(st, r).unwrap_or(NEED_BIT);
                    dp_put(st, r, old | NEED_BIT);
                }
            }
            fn drop_expired(st: &mut DpState, is_leaf: &[bool], last_leaf_pos: &[usize], t: usize) {
                st.retain(|&(id, val)| {
                    if is_leaf[id.0 as usize] {
                        last_leaf_pos[id.0 as usize] > t && val != 0
                    } else {
                        val & NEED_BIT != 0
                    }
                });
            }

            // Transitive closure of the After-side-effect requests per class.
            let mut after_deps: Vec<Vec<OpId>> = vec![Vec::new(); n];
            for &cid in &order {
                let mut seen: Set<OpId> = Set::default();
                let mut stack: Vec<OpId> = after_chain[cid.0 as usize].clone();
                while let Some(x) = stack.pop() {
                    if x.is_null() || !seen.insert(x) {
                        continue;
                    }
                    if !after_chain[x.0 as usize].is_empty() {
                        stack.extend(after_chain[x.0 as usize].iter().copied());
                    }
                }
                after_deps[cid.0 as usize] = seen.into_iter().collect();
            }

            // Pool ids and cached transfer cost per (class, from pool, to pool).
            let mut pools: Vec<Pool> = Vec::new();
            let mut pool_ids: Map<Pool, usize> = Map::default();
            for &p in leaf_pools.values() {
                if !pool_ids.contains_key(&p) {
                    pool_ids.insert(p, pools.len());
                    pools.push(p);
                }
            }
            for p in node_pool.iter().flatten() {
                if !pool_ids.contains_key(p) {
                    pool_ids.insert(*p, pools.len());
                    pools.push(*p);
                }
            }
            let npools = pools.len();
            let mut leaf_pool_idx: Vec<Option<usize>> = vec![None; n];
            for (&cid, &p) in leaf_pools {
                leaf_pool_idx[cid.0 as usize] = Some(pool_ids[&p]);
            }
            let node_pool_idx: Vec<Option<usize>> = node_pool.iter().map(|p| p.map(|p| pool_ids[&p])).collect();
            let mut tcost: Vec<Vec<u128>> = vec![vec![0u128; npools * npools]; n];
            for (&cid, &bytes) in class_bytes {
                let idx = cid.0 as usize;
                if idx >= n {
                    continue;
                }
                for a in 0..npools {
                    for b in 0..npools {
                        if a != b {
                            tcost[idx][a * npools + b] = u128::from(crate::backend::copy_cost(pools[a], pools[b], bytes));
                        }
                    }
                }
            }
            // Reverse topological order: consumers and outputs first, their
            // dependencies later. That is when a class's producer choice is
            // made, after every consumer has already registered its target
            // pool on the class.
            let dp_order: Vec<OpId> = order.iter().rev().copied().collect();
            // Last reverse-order position at which a leaf can still be consumed.
            let mut last_leaf_pos: Vec<usize> = vec![0; n];
            for (t, &cid) in dp_order.iter().enumerate() {
                for cand in &cands[cid.0 as usize] {
                    for &i in &node_in[cand.nid.0 as usize] {
                        if is_leaf[i.0 as usize] && t > last_leaf_pos[i.0 as usize] {
                            last_leaf_pos[i.0 as usize] = t;
                        }
                    }
                }
            }

            let mut initial: DpState = Vec::new();
            for &oc in outputs {
                mark_needed(&mut initial, oc, 0, &is_leaf, &after_deps);
            }

            struct LayerEntry {
                state: DpState,
                cost: u128,
                parent: usize,
                chosen: Option<OpId>,
            }
            let mut layers: Vec<Vec<LayerEntry>> = Vec::new();
            layers.push(vec![LayerEntry { state: initial, cost: 0, parent: 0, chosen: None }]);

            for (t, &c) in dp_order.iter().enumerate() {
                let prev = &layers[t];
                let mut next: Vec<LayerEntry> = Vec::new();
                let mut next_index: Map<DpState, usize> = Map::default();
                let c_leaf = is_leaf[c.0 as usize];
                let cands_c = &cands[c.0 as usize];
                for (pi, entry) in prev.iter().enumerate() {
                    let need_c = !c_leaf && dp_get(&entry.state, c).is_some_and(|v| v & NEED_BIT != 0);
                    if need_c && !cands_c.is_empty() {
                        for cand in cands_c {
                            let nid = cand.nid;
                            let outputs_of = &node_out[nid.0 as usize];
                            if !outputs_of.contains(&c) {
                                continue;
                            }
                            let Some(p_idx) = node_pool_idx[nid.0 as usize] else {
                                continue;
                            };
                            let mut st = entry.state.clone();
                            let mut add = u128::from(node_time[nid.0 as usize]);
                            for &d in outputs_of {
                                if let Some(val) = dp_get(&st, d)
                                    && val & NEED_BIT != 0
                                {
                                    let mask = val & !NEED_BIT;
                                    let row = &tcost[d.0 as usize];
                                    for q in 0..npools {
                                        if q != p_idx && (mask >> q) & 1 != 0 {
                                            add = add.saturating_add(row[p_idx * npools + q]);
                                        }
                                    }
                                    dp_remove(&mut st, d);
                                }
                            }
                            dp_remove(&mut st, c);
                            let mut seen_inputs: Set<OpId> = Set::default();
                            for &i in &node_in[nid.0 as usize] {
                                if !seen_inputs.insert(i) || outputs_of.contains(&i) {
                                    continue;
                                }
                                if is_leaf[i.0 as usize] {
                                    mark_needed(&mut st, i, 0, &is_leaf, &after_deps);
                                    if let Some(p_i) = leaf_pool_idx[i.0 as usize]
                                        && p_i != p_idx
                                    {
                                        let old_mask = dp_get(&st, i).unwrap_or(0);
                                        let bit = 1u64 << p_idx;
                                        if old_mask & bit == 0 {
                                            add = add.saturating_add(tcost[i.0 as usize][p_i * npools + p_idx]);
                                            if last_leaf_pos[i.0 as usize] > t {
                                                dp_put(&mut st, i, old_mask | bit);
                                            }
                                        }
                                    }
                                } else {
                                    mark_needed(&mut st, i, 1u64 << p_idx, &is_leaf, &after_deps);
                                }
                            }
                            drop_expired(&mut st, &is_leaf, &last_leaf_pos, t);
                            let new_cost = entry.cost.saturating_add(add);
                            match next_index.get(&st) {
                                Some(&idx) => {
                                    if new_cost < next[idx].cost {
                                        next[idx].cost = new_cost;
                                        next[idx].parent = pi;
                                        next[idx].chosen = Some(nid);
                                    }
                                }
                                None => {
                                    next_index.insert(st.clone(), next.len());
                                    next.push(LayerEntry { state: st, cost: new_cost, parent: pi, chosen: Some(nid) });
                                }
                            }
                        }
                    } else {
                        let mut st = entry.state.clone();
                        if need_c {
                            // A requested class with no Kernel/ToDevice candidate
                            // is structural (Store/After side effect); it needs
                            // no producer selection here.
                            dp_remove(&mut st, c);
                        }
                        drop_expired(&mut st, &is_leaf, &last_leaf_pos, t);
                        match next_index.get(&st) {
                            Some(&idx) => {
                                if entry.cost < next[idx].cost {
                                    next[idx].cost = entry.cost;
                                    next[idx].parent = pi;
                                    next[idx].chosen = None;
                                }
                            }
                            None => {
                                next_index.insert(st.clone(), next.len());
                                next.push(LayerEntry { state: st, cost: entry.cost, parent: pi, chosen: None });
                            }
                        }
                    }
                }
                layers.push(next);
            }

            let last = layers.last().expect("DP layers non-empty");
            let mut best_idx: Option<usize> = None;
            for (i, e) in last.iter().enumerate() {
                if e.state.is_empty() && best_idx.is_none_or(|b| e.cost < last[b].cost) {
                    best_idx = Some(i);
                }
            }
            let Some(mut idx) = best_idx else {
                let sample: Vec<String> = last
                    .iter()
                    .take(4)
                    .map(|e| {
                        let items: Vec<String> = e
                            .state
                            .iter()
                            .map(|&(id, v)| {
                                let kind = if is_leaf[id.0 as usize] { "leaf" } else { "need" };
                                let op = match &self.ops[id].op {
                                    Op::Program { .. } => "Program",
                                    Op::ToDevice { .. } => "ToDevice",
                                    Op::Param { .. } => "Param",
                                    Op::Store { .. } => "Store",
                                    Op::After { .. } => "After",
                                    _ => "other",
                                };
                                format!("{id:?}:{kind}:{op}:mask={:#x}", v & !NEED_BIT)
                            })
                            .collect();
                        format!("cost {} state {items:?}", e.cost)
                    })
                    .collect();
                panic!("extract: no valid plan (no empty final DP state, {} states): {sample:?}", last.len());
            };
            let mut win: Set<OpId> = Set::default();
            for t in (0..dp_order.len()).rev() {
                let e = &layers[t + 1][idx];
                if let Some(nid) = e.chosen {
                    win.insert(nid);
                }
                idx = e.parent;
            }
            win
        };

        // Output classes must have a producer path through Kernel/ToDevice
        // nodes. Leaves are already realized and need none.
        let (_, produced) = ctx.pending_and_produced(&winning);
        for &ocid in outputs {
            if !is_leaf[ocid.0 as usize] && !produced.contains(&ocid) {
                panic!("class {ocid:?} has no valid producer path through Kernel or ToDevice nodes");
            }
        }

        // Producer of each class in the winning plan (multi-output kernels
        // produce several classes at once).
        let mut producer: Vec<Option<OpId>> = vec![None; n];
        for &nid in &winning {
            for &oc in &node_out[nid.0 as usize] {
                producer[oc.0 as usize] = Some(nid);
            }
        }

        // Mark every class needed to compute the outputs by walking backward from
        // the outputs through the selected producers. The winning plan's selected
        // set is already closed under its producers, so this is a no-op on the
        // pure kernel graph — it exists to (a) thread the After/assign chains
        // below and (b) emit the producers in class-topological order.
        let mut needed: Vec<bool> = vec![false; n];
        let mut stack: Vec<OpId> = outputs.iter().copied().collect();
        loop {
            while let Some(cid) = stack.pop() {
                if !needed[cid.0 as usize] {
                    needed[cid.0 as usize] = true;
                    if let Some(nid) = producer[cid.0 as usize] {
                        match &self.ops[nid].op {
                            Op::Program { inputs, .. } => {
                                let Op::Stack { ref ops } = self.ops[*inputs].op else {
                                    unreachable!("extract: kernel inputs must be a Stack class, got {:?}", self.ops[*inputs].op)
                                };
                                stack.extend(ops.iter().copied())
                            }
                            Op::ToDevice { x, .. } => stack.push(*x),
                            _ => {}
                        }
                    }
                    // After classes alias their base leaf buffer, and their
                    // value comes from dep (the assign) writing over x's
                    // version of that buffer. If the post-assign value is
                    // needed, the assign that wrote it and every earlier
                    // After in the chain are needed too — otherwise extract
                    // drops the in-place store kernels of chained assigns.
                    if let Some(nid2) = self.class_nodes(cid).find(|&nid| matches!(&self.ops[nid].op, Op::After { .. }))
                        && let Op::After { x, dep } = &self.ops[nid2].op
                    {
                        stack.push(*x);
                        stack.push(*dep);
                    }
                }
            }
            // In-place assigns write into the realized buffer of their dst's base
            // leaf class, so the store kernel is a side effect on that buffer
            // rather than a producer on the read path — nothing consumes the
            // assign class, so the backward walk above never reaches it. Run the
            // store whenever the buffer it writes is needed.
            let mut add: Vec<OpId> = Vec::new();
            for &cid in &order {
                if !needed[cid.0 as usize]
                    && self
                        .class_nodes(cid)
                        .any(|nid| matches!(&self.ops[nid].op, Op::Store { dst, .. } if needed[self.base_leaf(*dst).0 as usize]))
                {
                    add.push(cid);
                }
            }
            if add.is_empty() {
                break;
            }
            for &cid in &add {
                needed[cid.0 as usize] = true;
            }
            stack.extend(add);
        }

        // Node-topological emission order. Class order alone misorders
        // multi-output kernels on either side: a consumer's latest output
        // can precede its producer's latest output while still following
        // the shared class, launching consumers before producers. Kahn
        // over producer->consumer edges; ties break by latest-output
        // position for a stable order. (The node graph is acyclic: a node
        // cycle would need a class cycle, which the topo order forbids.)
        let mut latest: Map<OpId, usize> = Map::default();
        for (pos, &cid) in order.iter().enumerate() {
            if !needed[cid.0 as usize] {
                continue;
            }
            if let Some(nid) = producer[cid.0 as usize] {
                latest.entry(nid).and_modify(|p| *p = (*p).max(pos)).or_insert(pos);
            }
        }
        let mut dep_count: Map<OpId, usize> = Map::default();
        let mut dependents: Map<OpId, Vec<OpId>> = Map::default();
        for &nid in latest.keys() {
            dep_count.insert(nid, 0);
        }
        for &nid in latest.keys() {
            for &i in &node_in[nid.0 as usize] {
                if let Some(pnid) = producer[i.0 as usize]
                    && pnid != nid
                    && latest.contains_key(&pnid)
                {
                    dependents.entry(pnid).or_default().push(nid);
                    *dep_count.get_mut(&nid).expect("kahn: node missing dep count") += 1;
                }
            }
        }
        let mut ready: Vec<OpId> = dep_count.iter().filter_map(|(&nid, &c)| (c == 0).then_some(nid)).collect();
        ready.sort_by_key(|nid| latest[nid]);
        let mut result = Vec::with_capacity(ready.len());
        while let Some(nid) = ready.first().copied() {
            ready.remove(0);
            result.push(nid);
            if let Some(ds) = dependents.remove(&nid) {
                for d in ds {
                    let c = dep_count.get_mut(&d).expect("kahn: dependent missing dep count");
                    *c -= 1;
                    if *c == 0 {
                        let at = ready.iter().position(|&r| latest[&r] > latest[&d]).unwrap_or(ready.len());
                        ready.insert(at, d);
                    }
                }
            }
        }
        assert_eq!(result.len(), latest.len(), "extract: kernel dependency cycle — {dep_count:?}");
        result
    }

    pub fn rank(&self, class: OpId) -> UAxis {
        self.shape(class).len() as UAxis
    }

    /// Shape of a class as dim classes:
    /// each element is a class evaluating to a dimension value — a `Const`
    /// for static dims or a symbolic dim leaf otherwise. Empty vec for
    /// scalars.
    pub fn shape(&self, class: OpId) -> Vec<OpId> {
        if class.is_null() {
            // NULL class = scalar shape (see `shape_class`): no dims.
            // Centralized here so callers never match null themselves.
            return Vec::new();
        }
        match &self.ops[class].op {
            Op::Const(_) => Vec::new(),
            Op::Select { cond, if_true, if_false } => {
                // Scalars broadcast implicitly (same rule as `Binary`):
                // the result takes the shape of the non-scalar operand.
                // The cond participates last — a lane-varying mask over
                // scalar arms yields the cond's shape, exactly as the
                // kernel IR's `shape_ids` already computes it. Omitting it
                // reported rank 0 for a vector result, so replay allocated
                // one element and the kernel wrote the whole vector past
                // it. Only when all three are scalars is the result rank 0.
                let st = self.shape(*if_true);
                if !st.is_empty() {
                    return st;
                }
                let sf = self.shape(*if_false);
                if !sf.is_empty() { sf } else { self.shape(*cond) }
            }
            Op::Stack { ops } => {
                // Shape-descriptor stacks (scalar dims) have no tensor shape.
                // A data stack's shape is the actual tensor shape, [len] ++
                // element shape (scalar elements still add the rank). The
                // leading dim class is interned by the constructor (egraph
                // consts are never removed), so it is resolved by value here;
                // absent (foreign stacks) keeps today's [].
                if let Some(&e) = ops.iter().find(|&&e| !self.shape(e).is_empty())
                    && let Some(&nid) = self.hashcons.get(&Op::Const(Constant::idx(ops.len() as i64)))
                {
                    let mut s = self.shape(e);
                    s.insert(0, self.ops[nid].class_of);
                    return s;
                }
                Vec::new()
            }
            Op::Index { vec, idx } => match &self.ops[*vec].op {
                Op::Stack { ops } => self.shape(ops[*idx]),
                // Projection of a multi-output kernel: the shape metadata of
                // output `idx` lives in the Custom node's descriptor.
                Op::Kernel(inner) => self.dims(inner.outputs[*idx].1),
                n => panic!("Index vec must be a Stack or Custom class, got {n:?}"),
            },
            Op::Param { shape, .. } => self.dims(*shape),
            Op::Expand { shape, .. } | Op::Reshape { shape, .. } => self.dims(*shape),
            Op::Permute { x, axes } => {
                let s = self.shape(*x);
                axes.iter().map(|&a| s[a as usize]).collect()
            }
            Op::Pad { x, axis, len, .. } => {
                let mut s = self.shape(*x);
                s[*axis as usize] = *len;
                s
            }
            Op::Narrow { x, axis, len, .. } => {
                let mut s = self.shape(*x);
                s[*axis as usize] = *len;
                s
            }
            Op::Flip { x, .. }
            | Op::Cast { x, .. }
            | Op::Bitcast { x, .. }
            | Op::Unary { x, .. }
            | Op::After { x, .. }
            | Op::ToDevice { x, .. }
            | Op::Contiguous { x } => self.shape(*x),
            // Detach is value identity: same shape as its input.
            Op::Detach { x } => self.shape(*x),
            // Scalars broadcast implicitly (see `push_binary_node`): the
            // result takes the shape of the non-scalar operand. Both scalars
            // → rank 0.
            Op::Binary { x, y, .. } => {
                let sx = self.shape(*x);
                if !sx.is_empty() { sx } else { self.shape(*y) }
            }
            Op::Reduce { x, reduce_axis, .. } => {
                let mut s = self.shape(*x);
                debug_assert!(
                    reduce_axis.is_null() || *s.last().expect("Reduce of scalar") == *reduce_axis,
                    "Reduce axis must be trailing"
                );
                s.pop().expect("Reduce of scalar");
                s
            }
            Op::Store { dst, .. } => self.shape(*dst),
            Op::Program { outputs, .. } => {
                let Op::Stack { ref ops } = self.ops[*outputs].op else {
                    unreachable!("shape: kernel outputs must be a Stack class, got {:?}", self.ops[*outputs].op)
                };
                self.shape(ops[0])
            }
            // A Custom node is a member of every one of its output classes, so
            // the queried class selects the matching output's shape metadata.
            Op::Kernel(inner) => {
                let (_, shape, _) =
                    inner.outputs.iter().find(|(c, _, _)| *c == class).expect("Custom node queried outside its output classes");
                self.dims(*shape)
            }
            Op::Source(_)
            | Op::GPU(_)
            | Op::Spirv(_)
            | Op::PTX(_)
            | Op::Storage { .. }
            | Op::Load { .. }
            | Op::Copy { .. }
            | Op::Range { .. }
            | Op::Loop { .. }
            | Op::EndLoop
            | Op::Barrier
            | Op::Wmma { .. }
            | Op::TT { .. }
            | Op::Unroll { .. } => unreachable!("shape: kernel-internal op never appears in graph classes"),
        }
    }

    /// Interpret a shape class: `NULL` is `[]`, a `Stack` of dim classes is
    /// its ops, anything else is a single bare dim class (rank-1 convention).
    pub fn dims(&self, shape: OpId) -> Vec<OpId> {
        if shape.is_null() {
            return Vec::new();
        }
        match &self.ops[shape].op {
            Op::Stack { ops } => ops.to_vec(),
            _ => vec![shape],
        }
    }

    /// Replay a symbolic shape expression (egraph classes) into kernel IR.
    ///
    /// Graph-side counterpart of [`Runtime::replay_symbolic_into_kernel`]
    /// (slab → kernel) — see its doc for the shared contract. Differences
    /// forced by living on the egraph:
    ///
    /// - Operands are `ClassId`s, never TensorIds. TensorIds must not appear
    ///   inside the egraph or anything derived from it (graph hashing, replay,
    ///   plan caching all depend on this).
    /// - Dim variables are `Op::Param { dtype: IDX_T, shape: NULL }` classes;
    ///   each distinct class becomes exactly one `Param { kind: Variable }`
    ///   param plus one entry in `jit_kernels[kid].loads` (registered at mint
    ///   time so param order == load order and positional binding holds).
    /// - `dims` is the already-decomposed list of top-level dim classes (the
    ///   result of [`Graph::dims`]). Each is replayed as a full expression;
    ///   dedupe of shared subexpressions happens within this call via the
    ///   class map. Note this decomposition loses no structure: a dim
    ///   expression is always a scalar tree, only the outermost Stack layer is
    ///   flattened here, which re-emerges as a single `Op::Stack`.
    ///
    /// Panics loudly on any node outside the symbolic closed set — in
    /// particular on computed dims (`Reduce` results feeding shapes). Shapes
    /// are purely symbolic; a shape dimension may never be produced by a
    /// kernel.
    pub(crate) fn replay_symbolic_into_kernel(&mut self, kid: JitKernelId, dims: &[OpId]) -> OpId {
        // Post-order flatten: every class lands after its operands, so one
        // flat pass emits with operands already mapped.
        fn flatten(graph: &Graph, cid: OpId, order: &mut Vec<OpId>) {
            debug_assert!(graph.class_nodes(cid).count() == 1, "symbolic dim class must have exactly one node");
            let node = &graph.ops[cid].op;
            match node {
                Op::Const(_) | Op::Param { .. } => (),
                Op::Cast { x, .. } | Op::Unary { x, .. } => flatten(graph, *x, order),
                Op::Binary { x, y, .. } => {
                    flatten(graph, *x, order);
                    flatten(graph, *y, order);
                }
                Op::Stack { ops } => {
                    for op in ops.iter() {
                        flatten(graph, *op, order);
                    }
                }
                n => panic!(
                    "shape expression contains non-symbolic node {:?}; shapes are purely symbolic and must never be computed by kernels",
                    n
                ),
            }
            order.push(cid);
        }

        let mut class_map: Map<OpId, OpId> = Map::default();
        let mut dim_ops: Vec<OpId> = Vec::with_capacity(dims.len());
        for &cid in dims {
            if cid.is_null() {
                continue;
            }
            let mut order = Vec::new();
            flatten(self, cid, &mut order);
            let mut root = OpId::NULL;
            for c in order {
                if let Some(&mapped) = class_map.get(&c) {
                    root = mapped;
                    continue;
                }
                debug_assert!(self.class_nodes(c).count() == 1, "symbolic dim class must have exactly one node");
                let node = self.ops[c].op.clone();
                let op_id = match node {
                    Op::Const(value) => self.jit_kernels[kid].kernel.push_back(Op::Const(value)),
                    Op::Param { dtype, shape, id: cons_id, .. } => {
                        debug_assert!(shape.is_null(), "dim-variable leaf must be scalar, got shape {:?}", shape);
                        debug_assert!(dtype == IDX_T, "dim-variable leaf must be {:?}-typed, got {:?}", IDX_T, dtype);
                        let op_id = self.jit_kernels[kid].kernel.variable(IDX_T);
                        // Param identity: the replayed node names the graph
                        // class, so the same variable replayed twice compares
                        // equal. Raw id 0 is reserved for unidentified params.
                        if let Op::Param { id, .. } = &mut self.jit_kernels[kid].kernel.ops[op_id].op {
                            *id = cons_id + 1;
                        }
                        // A dimension replayed from a shape is a length: it is
                        // non-negative, and it has no upper bound the kernel may
                        // rely on — the launch value stays a kernel argument, so
                        // one compiled kernel serves every length. This is the
                        // only place a scalar variable gets a declared range; a
                        // bare `Kernel::variable` keeps none.
                        self.jit_kernels[kid].kernel.set_param_bounds(op_id, (0, Dim::MAX));
                        self.jit_kernels[kid].loads.push(c);
                        op_id
                    }
                    Op::Cast { x, dtype } => {
                        let a = class_map[&x];
                        self.jit_kernels[kid].kernel.cast(a, dtype)
                    }
                    Op::Unary { x, uop } => {
                        let a = class_map[&x];
                        self.jit_kernels[kid].kernel.unary(a, uop)
                    }
                    Op::Binary { x, y, bop } => {
                        let (a, b) = (class_map[&x], class_map[&y]);
                        self.jit_kernels[kid].kernel.binary(a, b, bop)
                    }
                    n => unreachable!("flatten rejected non-symbolic data {n:?}"),
                };
                class_map.insert(c, op_id);
                root = op_id;
            }
            dim_ops.push(root);
        }

        match dim_ops.len() {
            0 => OpId::NULL,
            1 => *dim_ops.last().unwrap(),
            _ => self.jit_kernels[kid].kernel.stack(&dim_ops),
        }
    }

    /// Replays a shape-descriptor class (a `Reshape`/`Expand` shape, a `Pad`
    /// `lp`/`len` bound, a `Narrow` `start`/`len` bound) directly into kernel
    /// `kid` and returns the root op of the replayed expression.
    ///
    /// Shape descriptors are pure symbolic metadata: the kernelizer never
    /// materializes kernels for them — each consumer replays the expression
    /// on demand (the graph-side mirror of eager's
    /// `Runtime::replay_symbolic_into_kernel`). A `Stack` class replays as a
    /// stack of its dim elements; any other class replays as a single dim
    /// expression. Read-only over the egraph: no graph or kernel mutation
    /// beyond emitting the expression's ops into `kid`.
    pub(crate) fn replay_shape_into_kernel(&mut self, kid: JitKernelId, shape: OpId) -> OpId {
        if shape.is_null() {
            return OpId::NULL;
        }
        match &self.ops[shape].op {
            Op::Stack { ops } => {
                let ops: Vec<OpId> = ops.to_vec();
                self.replay_symbolic_into_kernel(kid, &ops)
            }
            _ => self.replay_symbolic_into_kernel(kid, &[shape]),
        }
    }

    pub fn dtype(&self, class: OpId) -> DType {
        match &self.ops[class].op {
            Op::Const(c) => c.dtype(),
            Op::Index { vec, idx } => match &self.ops[*vec].op {
                Op::Stack { ops } => self.dtype(ops[*idx]),
                // Projection of a multi-output kernel: the dtype of output
                // `idx` lives in the Custom node's descriptor.
                Op::Kernel(inner) => inner.outputs[*idx].2,
                n => panic!("Index vec must be a Stack or Custom class, got {n:?}"),
            },
            Op::Param { dtype, .. } => *dtype,
            Op::Cast { dtype, .. } => *dtype,
            Op::Bitcast { dtype, .. } => *dtype,
            Op::Store { dst, .. } => self.dtype(*dst),
            Op::Program { outputs, .. } => {
                let Op::Stack { ref ops } = self.ops[*outputs].op else {
                    unreachable!("dtype: kernel outputs must be a Stack class, got {:?}", self.ops[*outputs].op)
                };
                self.dtype(ops[0])
            }
            Op::Kernel(inner) => {
                let (_, _, dtype) =
                    inner.outputs.iter().find(|(c, ..)| *c == class).expect("Custom node queried outside its output classes");
                *dtype
            }
            Op::Stack { ops } => self.dtype(ops[0]),
            Op::Expand { x, .. }
            | Op::Permute { x, .. }
            | Op::Reshape { x, .. }
            | Op::Pad { x, .. }
            | Op::Flip { x, .. }
            | Op::Narrow { x, .. }
            | Op::Reduce { x, .. }
            | Op::Unary { x, .. }
            | Op::After { x, .. }
            | Op::ToDevice { x, .. }
            | Op::Contiguous { x } => self.dtype(*x),
            // Comparison and logical binaries yield Bool, never the
            // operand dtype: materializing such a class (e.g. a select
            // cond split into its own kernel) through an operand-typed
            // buffer silently retypes it and breaks every consumer.
            Op::Binary { x, y: _, bop } => {
                if bop.returns_bool() {
                    DType::Bool
                } else {
                    self.dtype(*x)
                }
            }
            // Detach is value identity: same dtype as its input.
            Op::Detach { x } => self.dtype(*x),
            Op::Select { if_true, .. } => self.dtype(*if_true),
            Op::Storage { .. }
            | Op::Source(_)
            | Op::GPU(_)
            | Op::Spirv(_)
            | Op::PTX(_)
            | Op::Load { .. }
            | Op::Copy { .. }
            | Op::Range { .. }
            | Op::Loop { .. }
            | Op::EndLoop
            | Op::Barrier
            | Op::Wmma { .. }
            | Op::TT { .. }
            | Op::Unroll { .. } => unreachable!("dtype: kernel-internal op never appears in graph classes"),
        }
    }

    /// Tries to resolve the value of a scalar class by walking its const
    /// expression: `Const` leaves evaluated through `Cast`, `Unary` and
    /// `Binary` nodes (iteratively, no recursion). Returns `None` if the
    /// class is not a scalar, the walk exceeds its step budget, or any leaf
    /// is not a `Const`.
    pub(crate) fn resolve_const(&self, class: OpId) -> Option<Constant> {
        // Postorder of the const-expression subgraph reachable through
        // `Cast`, `Unary` and `Binary`; non-const leaves abort. A node joins
        // `order` only after every operand it reads is already there, so
        // evaluating `order` forward never reaches a missing operand — even
        // when a node is shared between operands visited at different times
        // (`add(d, mul(d, c))`), which a reversed preorder gets wrong.
        let mut visited: Set<OpId> = Set::default();
        let mut order: Vec<OpId> = Vec::new();
        // `(node, expanded)`: a not-yet-expanded node pushes its operands
        // plus its own marker; the marker appends the node after them.
        let mut stack = vec![(class, false)];
        // Two stack entries per node (operand visit + marker), so keep the
        // node budget the same as the single-entry walk had.
        for _ in 0..20_000 {
            let Some((node_id, expanded)) = stack.pop() else { break };
            if expanded {
                order.push(node_id);
                continue;
            }
            if !visited.insert(node_id) {
                continue;
            }
            stack.push((node_id, true));
            match &self.ops[node_id].op {
                Op::Cast { x, .. } => stack.push((*x, false)),
                Op::Bitcast { x, .. } => stack.push((*x, false)),
                Op::Unary { x, .. } => stack.push((*x, false)),
                Op::Binary { x, y, .. } => {
                    stack.push((*y, false));
                    stack.push((*x, false));
                }
                Op::Index { vec, idx } => match &self.ops[*vec].op {
                    Op::Stack { ops } => stack.push((ops[*idx], false)),
                    _ => return None,
                },
                Op::Const(_) => {}
                // Every other variant is a non-scalar / dynamic leaf: not
                // resolvable to a constant. Select is not const-foldable.
                Op::Param { .. }
                | Op::Select { .. }
                | Op::Expand { .. }
                | Op::Permute { .. }
                | Op::Reshape { .. }
                | Op::Pad { .. }
                | Op::Flip { .. }
                | Op::Narrow { .. }
                | Op::Stack { .. }
                | Op::Reduce { .. }
                | Op::Storage { .. }
                | Op::Load { .. }
                | Op::Copy { .. }
                | Op::Store { .. }
                | Op::Range { .. }
                | Op::Loop { .. }
                | Op::EndLoop
                | Op::Barrier
                | Op::Wmma { .. }
                | Op::TT(_)
                | Op::Unroll { .. }
                | Op::After { .. }
                | Op::ToDevice { .. }
                | Op::Contiguous { .. }
                | Op::Source(_)
                | Op::GPU(_)
                | Op::Spirv(_)
                | Op::PTX(_)
                | Op::Program { .. }
                | Op::Kernel { .. } => return None,
                // Detach is value identity, not const-foldable.
                Op::Detach { .. } => return None,
            }
        }
        if !stack.is_empty() {
            panic!("resolve_const did not finish in its step budget");
        }
        // `order` is a postorder: every operand precedes its consumer.
        let mut values: Map<OpId, Constant> = Map::default();
        for &node_id in order.iter() {
            let value = match &self.ops[node_id].op {
                Op::Const(value) => *value,
                Op::Cast { x, dtype } => values[x].cast(*dtype),
                Op::Bitcast { x, dtype } => values[x].bitcast(*dtype),
                Op::Unary { x, uop } => values[x].unary(*uop),
                Op::Index { vec, idx } => match &self.ops[*vec].op {
                    Op::Stack { ops } => values[&ops[*idx]],
                    n => unreachable!("Index vec must be a Stack class, got {n:?}"),
                },
                Op::Binary { x, y, bop } => Constant::binary(values[x], values[y], *bop),
                _ => unreachable!("non-expression node in const walk"),
            };
            values.insert(node_id, value);
        }
        Some(values[&class])
    }
}

impl Runtime {
    pub fn promote_to_graph(&mut self, tid: TensorId, graph_id: GraphId) -> Result<OpId, ZyxError> {
        let (class_id, gid) = match self.tensors[tid] {
            TensorData::Graph { class_id, graph_id, .. }
            | TensorData::Promoted { class_id, graph_id, .. }
            | TensorData::GraphLeaf { class_id, graph_id, .. } => (class_id, graph_id),
            _ => (OpId::NULL, GraphId::NULL),
        };
        if !class_id.is_null() {
            if !self.graphs[gid].dead {
                if graph_id == gid {
                    return Ok(class_id);
                } else {
                    panic!("tensor belongs to a different tape scope");
                }
            }
            // Graph is dead: the tensor reverts to eager (its kernel_id is still
            // valid since we never mutated the eager kernel). Clear the graph
            // affiliation before promoting it into a new scope. Its pending
            // store is gone because promotion materializes pending stores.
            match &mut self.tensors[tid] {
                TensorData::Promoted { kernel_id, op_id, shape_id, rc, dtype, .. } => {
                    let (kernel_id, op_id, shape_id, rc, dtype) = (*kernel_id, *op_id, *shape_id, *rc, *dtype);
                    self.tensors[tid] = TensorData::Eager { kernel_id, op_id, shape_id, dtype, rc };
                }
                ref t => panic!("promote_to_graph: dead-graph tensor {tid} has no eager side to revert to: {t:?}"),
            }
            self.graphs[gid].ref_count -= 1;
            if self.graphs[gid].dead && self.graphs[gid].ref_count == 0 {
                self.remove_dead_graph(gid);
            }
        }

        // A **Leaf** is a buffer-backed value with no kernel. It promotes as a
        // pure leaf: its shape class is replayed from the slab-side shape
        // expression, the class binds to the tid via `leaf_map` (the plan
        // reads its buffer), and the tensor becomes `TensorData::GraphLeaf` —
        // affiliated with the graph (ref_count + rc incremented), so
        // `Tape::drop`'s visit loop handles it; the buffer stays on the
        // variant (a graph leaf is a leaf) and the drop/eagerify arms revert
        // buffer-backed graph tensors back to `Leaf` (the value is preserved,
        // not tombstoned).
        if matches!(self.tensors[tid], TensorData::Leaf { .. }) {
            let (shape_id, dtype, rc) = match self.tensors[tid] {
                TensorData::Leaf { shape_id, dtype, rc, .. } => (shape_id, dtype, rc),
                ref t => unreachable!("{t:?}"),
            };
            let buffer = self.leaf_buffer(tid).expect("promote_to_graph: Leaf {tid} has no buffer (pending store not realized)");
            debug_assert!(
                self.leaf_buffer(tid).is_some(),
                "promote_to_graph: Leaf {tid} has no buffer (pending store not realized)"
            );
            let shape_class = if shape_id.is_scalar() {
                OpId::NULL
            } else {
                // replay_symbolic_into_graph takes a TensorId handle: mint a
                // transient Symbolic handle for the shape expression and
                // release it after the replay (the slab expr is append-only;
                // only the handle has a refcount).
                let shape_tid = self.tensors.push(TensorData::Symbolic { expr: shape_id, rc: 1 });
                let shape_class = self.replay_symbolic_into_graph(graph_id, shape_tid);
                self.release(shape_tid);
                shape_class
            };
            let (_, class_id) = self.push_leaf_node(graph_id, dtype, shape_class);
            self.graphs[graph_id].leaf_map.insert(class_id, tid);
            self.retain(tid);
            self.graphs[graph_id].leaf_classes.push(class_id);
            self.graphs[graph_id].ref_count += 1;
            self.tensors[tid] = TensorData::GraphLeaf { class_id, graph_id, shape_id, dtype, rc: rc + 1, buffer };
            return Ok(class_id);
        }

        // Pure-slab symbolic tensors (dim expressions: constants, variables,
        // dim arithmetic, shape stacks) have no eager kernel. They promote by
        // replaying the slab expression into the egraph
        // (`replay_symbolic_into_graph`): constants become Const classes,
        // variables become IDX_T leaf inputs (registered in `leaf_map` by the
        // replay itself), and arithmetic replays as graph nodes. No buffer is
        // involved. NOTE: a tape dropped without `realize` cannot revert
        // these to their slab state — the drop arm panics loudly for them.
        if matches!(self.tensors[tid], TensorData::Symbolic { .. }) {
            let (expr, dtype, rc) = match self.tensors[tid] {
                TensorData::Symbolic { expr, rc, .. } => (expr, self.dtype(tid), rc),
                ref t => unreachable!("{t:?}"),
            };
            // Rank: dim exprs are scalars; shape stacks are rank-1 with one
            // dim per element. A bare const is a valid 1d shape expression.
            let rank = match &self.exprs[expr] {
                Expr::Stack { exprs } => exprs.len(),
                Expr::Stack2 { .. } => 2,
                Expr::Stack3 { .. } => 3,
                Expr::Stack4 { .. } => 4,
                Expr::Stack5 { .. } => 5,
                _ => 0,
            };
            let class_id = self.replay_symbolic_into_graph(graph_id, tid);
            let shape_id = if rank == 0 {
                ExprId::SCALAR
            } else {
                let stacked = self.new_constant_tensor(Constant::idx(rank as i64));
                let shape_expr = match self.tensors[stacked] {
                    TensorData::Symbolic { expr, .. } => expr,
                    ref t => panic!("promote_to_graph: shape tid {stacked} is not symbolic: {t:?}"),
                };
                self.release(stacked);
                shape_expr
            };
            self.graphs[graph_id].ref_count += 1;
            self.tensors[tid] = TensorData::Graph { class_id, graph_id, shape_id, dtype, rc: rc + 1 };
            return Ok(class_id);
        }

        let (kernel_id, my_op_id) = match self.tensors[tid] {
            TensorData::Eager { kernel_id, op_id, .. } | TensorData::Promoted { kernel_id, op_id, .. } => (kernel_id, op_id),
            // A NULL-ids Graph variant is the tombstone left by `Tape::drop`
            // for a graph tensor that still had a user handle when its tape
            // died without `realize`. Its value was never computed and cannot
            // be recomputed (the graph is gone), so it can never be promoted
            // into a new tape. This is intended behaviour, not a bug.
            TensorData::Graph { class_id: OpId::NULL, .. } => panic!(
                "tensor {tid} is bound to a tape that was dropped without `Tape::realize`: its \
                 graph is gone, the value was never computed and cannot be recomputed, so the \
                 tensor is permanently invalid.\n\
                 This is a caller mistake, not a zyx bug: a tape must be realized before it is \
                 dropped or consumed.\n\
                 How to fix: end every tape scope with `tape.realize(outputs)?` (the training-loop \
                 pattern: tape.gradient → optim.update → tape.realize(params)), and do not keep \
                 using tensors traced by a tape after it is gone — rebuild the computation inside \
                 a fresh tape instead."
            ),
            ref t => panic!("promote_to_graph: tensor {tid} has no eager kernel: {t:?}"),
        };
        debug_assert!(
            self.kernels[kernel_id].outputs.contains(&tid),
            "promote_to_graph: tensor {tid} kernel {kernel_id:?} not in outputs"
        );

        // Already realized eager tensors promote to the graph as leaves directly.
        // Their buffer is read by the plan as an input; the value is preserved and
        // not recomputed. The eager kernel is left untouched (rc/outputs already
        // count the handles), so the tensor reverts to eager when the graph dies.
        if self.leaf_buffer(tid).is_some() {
            let dtype = self.dtype(tid);
            // Build the leaf's symbolic shape class from the eager kernel's
            // own Param shape stack: const dims become Const classes, dynamic
            // dims (`Param { kind: Variable }`) become symbolic dim leaves.
            let shape_op = match self.kernels[kernel_id].kernel.ops[my_op_id].op {
                Op::Param { shape, .. } => shape,
                ref op => unreachable!("promote_to_graph: realized tensor op {op:?} is not a Param"),
            };
            let dim_entries: Vec<OpId> = if shape_op.is_null() {
                Vec::new()
            } else {
                match &self.kernels[kernel_id].kernel.ops[shape_op].op {
                    Op::Stack { ops } => ops.as_ref().to_vec(),
                    _ => vec![shape_op],
                }
            };
            // `loads` is parallel to the kernel's Global|Variable Params in
            // head order (see `Kernel::duplicate_subkernel`); map each such
            // Param op to its load index so shape-stack variable dims can be
            // resolved to their tensors.
            let loads = self.kernels[kernel_id].loads.clone();
            let mut load_of_param: Map<OpId, usize> = Map::default();
            let mut load_idx = 0;
            let mut p = self.kernels[kernel_id].kernel.head;
            while !p.is_null() {
                if let Op::Param { kind: ParamKind::Global | ParamKind::Variable, .. } = self.kernels[kernel_id].kernel.ops[p].op
                {
                    load_of_param.insert(p, load_idx);
                    load_idx += 1;
                }
                p = self.kernels[kernel_id].kernel.next_op(p);
            }
            let mut dim_classes = Vec::with_capacity(dim_entries.len());
            for entry in dim_entries {
                dim_classes.push(match self.kernels[kernel_id].kernel.ops[entry].op {
                    Op::Const(c) => self.push_const(graph_id, c),
                    Op::Param { kind: ParamKind::Variable, .. } => {
                        // A variable dim is an input, not structure: register
                        // its leaf so the plan binds it via the tensors slab
                        // and value changes never force recompilation.
                        let var_tid = loads[load_of_param[&entry]];
                        debug_assert!(
                            matches!(self.tensors[var_tid], TensorData::Symbolic { expr, .. } if matches!(self.exprs[expr], Expr::Variable { .. })),
                            "promote_to_graph: dim variable {var_tid} is not a symbolic variable"
                        );
                        // Same tensor promoted twice names the same variable:
                        // reuse its class so downstream identity (kernel
                        // param ids, shape algebra) sees one variable, not
                        // two. Each use still registers its own edge below.
                        let existing = self.graphs[graph_id]
                            .leaf_map
                            .iter()
                            .find_map(|(&c, &t)| (t == var_tid).then_some(c));
                        let dim_cid = if let Some(c) = existing {
                            c
                        } else {
                            let (_, dim_cid) = self.push_leaf_node(graph_id, IDX_T, OpId::NULL);
                            self.graphs[graph_id].leaf_map.insert(dim_cid, var_tid);
                            dim_cid
                        };
                        self.retain(var_tid);
                        self.graphs[graph_id].leaf_classes.push(dim_cid);
                        self.graphs[graph_id].ref_count += 1;
                        dim_cid
                    }
                    ref op => unreachable!("promote_to_graph: dim op {op:?} in param shape stack"),
                });
            }
            let shape_class = match dim_classes.len() {
                0 => OpId::NULL,
                1 => dim_classes[0],
                _ => self.push_op(graph_id, Op::Stack { ops: dim_classes.into_boxed_slice() }),
            };
            let (_, class_id) = self.push_leaf_node(graph_id, dtype, shape_class);
            self.graphs[graph_id].leaf_map.insert(class_id, tid);
            self.retain(tid);
            self.graphs[graph_id].leaf_classes.push(class_id);
            self.graphs[graph_id].ref_count += 1;
            match &mut self.tensors[tid] {
                TensorData::Graph { class_id: c, .. } | TensorData::Promoted { class_id: c, .. } => *c = class_id,
                TensorData::Eager { .. } => {
                    let (kernel_id, op_id, shape_id, rc, dtype) = match self.tensors[tid] {
                        TensorData::Eager { kernel_id, op_id, shape_id, rc, dtype } => (kernel_id, op_id, shape_id, rc, dtype),
                        ref t => unreachable!("{t:?}"),
                    };
                    self.tensors[tid] = TensorData::Promoted { kernel_id, op_id, class_id, graph_id, shape_id, dtype, rc };
                }
                ref t => panic!("promote_to_graph: cannot attach tensor {tid} to the graph: {t:?}"),
            }
            return Ok(class_id);
        }

        debug_assert!(self.kernels[kernel_id].outputs.contains(&tid));

        let relevant = {
            let kernel = &self.kernels[kernel_id].kernel;
            let mut relevant: Set<OpId> = Set::default();
            let mut stack = vec![my_op_id];
            while let Some(oid) = stack.pop() {
                if !relevant.insert(oid) {
                    continue;
                }
                match &kernel.ops[oid].op {
                    Op::Storage { .. } | Op::Const(_) => {}
                    Op::Param { shape, .. } => {
                        // The Param's shape stack is part of its structure:
                        // dim expressions feeding it must be replayed too.
                        if !shape.is_null() {
                            stack.push(*shape);
                        }
                    }
                    Op::Unary { x, .. } => stack.push(*x),
                    Op::Binary { x, y, .. } => {
                        stack.push(*x);
                        stack.push(*y);
                    }
                    Op::Select { cond, if_true, if_false } => {
                        stack.push(*cond);
                        stack.push(*if_true);
                        stack.push(*if_false);
                    }
                    // Detach is value identity: replay its input.
                    Op::Detach { x } => stack.push(*x),
                    Op::Cast { x, .. } => stack.push(*x),
                    Op::Bitcast { x, .. } => stack.push(*x),
                    Op::Reduce { x, .. } => stack.push(*x),
                    Op::Reshape { x, shape } | Op::Expand { x, shape } => {
                        stack.push(*x);
                        stack.push(*shape);
                    }
                    Op::Pad { x, lp, len, .. } => {
                        stack.push(*x);
                        stack.push(*lp);
                        stack.push(*len);
                    }
                    Op::Narrow { x, start, len, .. } => {
                        stack.push(*x);
                        stack.push(*start);
                        stack.push(*len);
                    }
                    Op::Permute { x, .. } | Op::Flip { x, .. } => {
                        stack.push(*x);
                    }
                    Op::Stack { ops } => stack.extend(ops.iter().copied()),
                    Op::Store { dst, dst_idx, src } => {
                        stack.push(*dst);
                        if !dst_idx.is_null() {
                            stack.push(*dst_idx);
                        }
                        stack.push(*src);
                    }
                    Op::EndLoop
                    | Op::Barrier
                    | Op::Range { .. }
                    | Op::Loop { .. }
                    | Op::Load { .. }
                    | Op::Copy { .. }
                    | Op::Index { .. }
                    | Op::Wmma { .. }
                    | Op::TT { .. }
                    | Op::After { .. }
                    | Op::ToDevice { .. }
                    | Op::Contiguous { .. }
                    | Op::Source(_)
                    | Op::GPU(_)
                    | Op::Spirv(_)
                    | Op::PTX(_)
                    | Op::Program { .. }
                    | Op::Kernel(_) => {
                        unreachable!("promote_to_graph: eager kernel op {oid:?}")
                    }
                    Op::Unroll { .. } => {
                        unreachable!("promote_to_graph: unroll is post-linearize only, eager kernel op {oid:?}")
                    }
                }
            }
            relevant
        };

        let loads = self.kernels[kernel_id].loads.clone();
        // Map each Global|Variable Param op to its index in `loads` (parallel
        // lists in head order, see `Kernel::duplicate_subkernel`) so shape-stack
        // variable dims resolve to their tensors.
        let mut load_of_param: Map<OpId, usize> = Map::default();
        let mut load_idx = 0;
        let mut p = self.kernels[kernel_id].kernel.head;
        while !p.is_null() {
            if let Op::Param { kind: ParamKind::Global | ParamKind::Variable, .. } = self.kernels[kernel_id].kernel.ops[p].op {
                load_of_param.insert(p, load_idx);
                load_idx += 1;
            }
            p = self.kernels[kernel_id].kernel.next_op(p);
        }
        let mut op_to_class: Map<OpId, OpId> = Map::default();
        let mut op_id = self.kernels[kernel_id].kernel.head;
        while !op_id.is_null() {
            if relevant.contains(&op_id) {
                let class_id = match self.kernels[kernel_id].kernel.ops[op_id].op {
                    Op::Param { shape, dtype, .. } => {
                        let load_tid = loads[load_of_param[&op_id]];
                        if self.leaf_buffer(load_tid).is_none() {
                            // Loads without a buffer are pending: the producer
                            // is recorded on the tensor. A `Variable` scalar
                            // has no buffer and no producer — its value comes
                            // from the variable slots at launch; it is
                            // registered as a leaf below.
                            let pending = match &self.tensors[load_tid] {
                                TensorData::PendingLeaf { depends_on, .. } => *depends_on,
                                TensorData::Eager { .. }
                                | TensorData::Graph { .. }
                                | TensorData::Promoted { .. }
                                | TensorData::Symbolic { .. } => KernelId::NULL,
                                ref t => panic!("promote_to_graph: load tid {load_tid} is not a kernel tensor: {t:?}"),
                            };
                            if !pending.is_null() {
                                let outputs: Vec<TensorId> = self.kernels[pending].outputs.iter().copied().collect();
                                for &otid in &outputs {
                                    self.add_store(otid)?;
                                }
                            }
                        }

                        let load_is_leaf = match &self.tensors[load_tid] {
                            TensorData::Graph { class_id: c, graph_id: g, .. }
                            | TensorData::GraphLeaf { class_id: c, graph_id: g, .. }
                            | TensorData::Promoted { class_id: c, graph_id: g, .. } => {
                                !c.is_null() && *g == graph_id && !self.graphs[graph_id].dead
                            }
                            // A scalar variable stays `Symbolic` after
                            // promoting (its value binds at launch), so a
                            // second promotion of the same tid must reuse
                            // the leaf class bound in `leaf_map` instead of
                            // minting a duplicate variable leaf.
                            TensorData::Symbolic { .. } => self.graphs[graph_id].leaf_map.values().any(|&t| t == load_tid),
                            _ => false,
                        };
                        if load_is_leaf {
                            // load_tid is already a leaf of this graph: reuse its class.
                            match &self.tensors[load_tid] {
                                TensorData::Graph { class_id: c, .. }
                                | TensorData::GraphLeaf { class_id: c, .. }
                                | TensorData::Promoted { class_id: c, .. } => *c,
                                TensorData::Symbolic { .. } => self.graphs[graph_id]
                                    .leaf_map
                                    .iter()
                                    .find_map(|(&c, &t)| (t == load_tid).then_some(c))
                                    .expect("promote_to_graph: symbolic load bound in leaf_map"),
                                ref t => unreachable!("{t:?}"),
                            }
                        } else {
                            // Create load_tid's leaf, with the symbolic shape
                            // class built from this Param's own shape stack
                            // (const dims → Const classes, dynamic dims →
                            // symbolic dim leaves).
                            let dim_entries: Vec<OpId> = if shape.is_null() {
                                Vec::new()
                            } else {
                                match &self.kernels[kernel_id].kernel.ops[shape].op {
                                    Op::Stack { ops } => ops.as_ref().to_vec(),
                                    _ => vec![shape],
                                }
                            };
                            let mut dim_classes = Vec::with_capacity(dim_entries.len());
                            for entry in dim_entries {
                                dim_classes.push(match self.kernels[kernel_id].kernel.ops[entry].op {
                                    Op::Const(c) => self.push_const(graph_id, c),
                                    Op::Param { kind: ParamKind::Variable, .. } => {
                                        // A variable dim is an input, not structure: register
                                        // its leaf so the plan binds it via the tensors slab
                                        // and value changes never force recompilation.
                                        let var_tid = loads[load_of_param[&entry]];
                                        debug_assert!(
                                            matches!(self.tensors[var_tid], TensorData::Symbolic { expr, .. } if matches!(self.exprs[expr], Expr::Variable { .. })),
                                            "promote_to_graph: dim variable {var_tid} is not a symbolic variable"
                                        );
                                        // Same tensor promoted twice names the same
                                        // variable: reuse its class (see above).
                                        let existing = self.graphs[graph_id]
                                            .leaf_map
                                            .iter()
                                            .find_map(|(&c, &t)| (t == var_tid).then_some(c));
                                        let dim_cid = if let Some(c) = existing {
                                            c
                                        } else {
                                            let (_, dim_cid) = self.push_leaf_node(graph_id, IDX_T, OpId::NULL);
                                            self.graphs[graph_id].leaf_map.insert(dim_cid, var_tid);
                                            dim_cid
                                        };
                                        self.retain(var_tid);
                                        self.graphs[graph_id].leaf_classes.push(dim_cid);
                                        self.graphs[graph_id].ref_count += 1;
                                        dim_cid
                                    }
                                    // Computed dim expressions (rope half, mean
                                    // divisor, ...) are parameters of the Param
                                    // op, so the replay above already mapped
                                    // them to graph classes — just reuse.
                                    Op::Binary { .. } | Op::Unary { .. } | Op::Cast { .. } | Op::Stack { .. } => {
                                        op_to_class[&entry]
                                    }
                                    Op::Bitcast { .. } => {
                                        unreachable!("promote_to_graph: bitcast in param shape stack")
                                    }
                                    Op::Param { kind: ParamKind::Global, .. } | Op::Param { kind: ParamKind::GlobalMut, .. } => {
                                        unreachable!("promote_to_graph: buffer param as dim in param shape stack")
                                    }
                                    Op::Storage { .. }
                                    | Op::EndLoop
                                    | Op::Barrier
                                    | Op::Range { .. }
                                    | Op::Loop { .. }
                                    | Op::Reshape { .. }
                                    | Op::Expand { .. }
                                    | Op::Permute { .. }
                                    | Op::Flip { .. }
                                    | Op::Pad { .. }
                                    | Op::Narrow { .. }
                                    | Op::Reduce { .. }
                                    | Op::Store { .. }
                                    | Op::Load { .. }
                                    | Op::Copy { .. }
                                    | Op::Index { .. }
                                    | Op::Wmma { .. }
                                    | Op::TT { .. }
                                    | Op::After { .. }
                                    | Op::ToDevice { .. }
                                    | Op::Contiguous { .. }
                                    | Op::Select { .. }
                                    | Op::Source(_)
                                    | Op::GPU(_)
                                    | Op::Spirv(_)
                                    | Op::PTX(_)
                                    | Op::Program { .. }
                                    | Op::Kernel(_) => {
                                        unreachable!("promote_to_graph: dim op {entry:?} in param shape stack")
                                    }
                                    Op::Detach { .. } => {
                                        unreachable!("promote_to_graph: detach in param shape stack {entry:?}")
                                    }
                                    Op::Unroll { .. } => {
                                        unreachable!("promote_to_graph: unroll in param shape stack, dim op {entry:?}")
                                    }

                                });
                            }
                            let shape_class = match dim_classes.len() {
                                0 => OpId::NULL,
                                1 => dim_classes[0],
                                _ => self.push_op(graph_id, Op::Stack { ops: dim_classes.into_boxed_slice() }),
                            };
                            let (_, class_id) = self.push_leaf_node(graph_id, dtype, shape_class);
                            self.graphs[graph_id].leaf_map.insert(class_id, load_tid);
                            self.retain(load_tid);
                            self.graphs[graph_id].leaf_classes.push(class_id);
                            self.graphs[graph_id].ref_count += 1;
                            match &mut self.tensors[load_tid] {
                                TensorData::Graph { class_id: c, .. } | TensorData::Promoted { class_id: c, .. } => *c = class_id,
                                TensorData::Eager { .. } => {
                                    // A disowned load (user handle gone, not in
                                    // its producer's `outputs`) has no eager
                                    // future: after the tape dies nobody can use
                                    // it eagerly, so drop the eager side and
                                    // make it a pure graph leaf. Its buffer (the
                                    // Param branch just materialized it) stays
                                    // alive through the leaf edge and is freed
                                    // by its death path.
                                    let (kernel_id, op_id, shape_id, rc, dtype) = match self.tensors[load_tid] {
                                        TensorData::Eager { kernel_id, op_id, shape_id, rc, dtype } => {
                                            (kernel_id, op_id, shape_id, rc, dtype)
                                        }
                                        ref t => unreachable!("{t:?}"),
                                    };
                                    if self.kernels[kernel_id].outputs.contains(&load_tid) {
                                        self.tensors[load_tid] =
                                            TensorData::Promoted { kernel_id, op_id, class_id, graph_id, shape_id, dtype, rc };
                                    } else {
                                        self.tensors[load_tid] = TensorData::Graph { class_id, graph_id, shape_id, dtype, rc };
                                    }
                                }
                                TensorData::Symbolic { expr, .. } => {
                                    let expr = *expr;
                                    if !matches!(self.exprs[expr], Expr::Variable { .. }) {
                                        panic!(
                                            "promote_to_graph: symbolic load {load_tid} is not a variable: {:?}",
                                            self.exprs[expr]
                                        );
                                    }
                                    // A scalar variable stays `Symbolic`: its
                                    // value is bound at launch — `leaf_map`
                                    // binds the leaf class to this tid,
                                    // nothing else to attach.
                                }
                                TensorData::Leaf { shape_id, dtype, rc, buffer, .. } => {
                                    // A Leaf load becomes a **GraphLeaf**:
                                    // affiliated (ref_count + this rc edge),
                                    // buffer carried on the variant (a graph
                                    // leaf is a leaf), class bound via
                                    // `leaf_map`. Its death path decrements
                                    // the affiliation — so a Leaf dropped
                                    // before the tape still keeps the
                                    // inventory consistent.
                                    let (shape_id, dtype, rc, buffer) = (*shape_id, *dtype, *rc, buffer.clone());
                                    self.tensors[load_tid] =
                                        TensorData::GraphLeaf { class_id, graph_id, shape_id, dtype, rc, buffer };
                                }
                                ref t => panic!("promote_to_graph: cannot attach load tensor {load_tid} to the graph: {t:?}"),
                            }
                            class_id
                        }
                    }
                    Op::Const(x) => self.push_const(graph_id, x),
                    Op::Unary { x, uop } => {
                        let x_class = op_to_class[&x];

                        self.push_op(graph_id, Op::Unary { x: x_class, uop })
                    }
                    Op::Binary { x, y, bop } => {
                        let x_class = op_to_class[&x];
                        let y_class = op_to_class[&y];
                        self.push_binary_node(graph_id, x_class, y_class, bop)
                    }
                    Op::Cast { x, dtype } => {
                        let x_class = op_to_class[&x];

                        self.push_op(graph_id, Op::Cast { x: x_class, dtype })
                    }
                    Op::Bitcast { x, dtype } => {
                        let x_class = op_to_class[&x];

                        self.push_op(graph_id, Op::Bitcast { x: x_class, dtype })
                    }
                    Op::Stack { ref ops } => {
                        let ops: Box<[OpId]> = ops.iter().map(|o| op_to_class[o]).collect();

                        self.push_op(graph_id, Op::Stack { ops })
                    }
                    Op::Select { cond, if_true, if_false } => {
                        // Arms are already broadcast upstream
                        // (Tensor::broadcast); the bool cond joins as a mask.
                        let cond_class = op_to_class[&cond];
                        let if_true_class = op_to_class[&if_true];
                        let if_false_class = op_to_class[&if_false];

                        self.push_op(graph_id, Op::Select { cond: cond_class, if_true: if_true_class, if_false: if_false_class })
                    }
                    Op::Reduce { x, rop, reduce_axis } => {
                        let x_class = op_to_class[&x];
                        let reduce_axis = if reduce_axis.is_null() {
                            *self.graphs[graph_id].shape(x_class).last().expect("Reduce of scalar")
                        } else {
                            op_to_class[&reduce_axis]
                        };

                        self.push_op(graph_id, Op::Reduce { x: x_class, rop, reduce_axis })
                    }
                    Op::Reshape { x, shape } => {
                        let x_class = op_to_class[&x];
                        let shape = op_to_class[&shape];

                        self.push_op(graph_id, Op::Reshape { x: x_class, shape })
                    }
                    Op::Expand { x, shape } => {
                        let x_class = op_to_class[&x];
                        let shape = op_to_class[&shape];

                        self.push_op(graph_id, Op::Expand { x: x_class, shape })
                    }
                    Op::Permute { x, ref axes } => {
                        let x_class = op_to_class[&x];
                        let in_shape = self.graphs[graph_id].shape(x_class);
                        debug_assert_eq!(
                            axes.len(),
                            in_shape.len(),
                            "Permute: axes length {} != input rank {} (shape {:?})",
                            axes.len(),
                            in_shape.len(),
                            in_shape
                        );
                        /*debug_assert_eq!(
                            shape.len(),
                            in_shape.len(),
                            "Permute: output shape rank {} != input rank {} (shape {:?})",
                            shape.len(),
                            in_shape.len(),
                            in_shape
                        );*/
                        let axes = axes.clone();

                        self.push_op(graph_id, Op::Permute { x: x_class, axes })
                    }
                    Op::Pad { x, axis, lp, len } => {
                        let x_class = op_to_class[&x];
                        let lp = op_to_class[&lp];
                        let len = op_to_class[&len];

                        self.push_op(graph_id, Op::Pad { x: x_class, axis, lp, len })
                    }
                    Op::Narrow { x, axis, start, len } => {
                        let x_class = op_to_class[&x];
                        let start = op_to_class[&start];
                        let len = op_to_class[&len];

                        self.push_op(graph_id, Op::Narrow { x: x_class, axis, start, len })
                    }
                    Op::Flip { x, ref axes } => {
                        let x_class = op_to_class[&x];
                        let in_shape = self.graphs[graph_id].shape(x_class);
                        debug_assert!(
                            !axes.is_empty(),
                            "Flip: axes must not be empty (rank {} shape {:?})",
                            in_shape.len(),
                            in_shape
                        );
                        let axes = axes.clone();

                        self.push_op(graph_id, Op::Flip { x: x_class, axes })
                    }
                    _ => unreachable!(),
                };
                op_to_class.insert(op_id, class_id);
            }

            op_id = self.kernels[kernel_id].kernel.next_op(op_id);
        }

        let class_id = op_to_class[&my_op_id];
        self.graphs[graph_id].ref_count += 1;
        match &mut self.tensors[tid] {
            TensorData::Graph { class_id: c, .. } | TensorData::Promoted { class_id: c, .. } => *c = class_id,
            TensorData::Eager { .. } => {
                let (kernel_id, op_id, shape_id, rc, dtype) = match self.tensors[tid] {
                    TensorData::Eager { kernel_id, op_id, shape_id, rc, dtype } => (kernel_id, op_id, shape_id, rc, dtype),
                    ref t => unreachable!("{t:?}"),
                };
                self.tensors[tid] = TensorData::Promoted { kernel_id, op_id, class_id, graph_id, shape_id, dtype, rc };
            }
            ref t => panic!("promote_to_graph: cannot attach tensor {tid} to the graph: {t:?}"),
        }
        Ok(class_id)
    }

    /// Fold a symbolic dim-expression class of a graph to a `Constant`,
    /// mirroring [`Kernel::resolve_const`] over graph nodes: `Const` folds
    /// directly; a dim-variable `Leaf` resolves through `leaf_map` into the
    /// tensors slab (variables always carry concrete values, so this never
    /// invents any); `Cast`/`Unary`/`Binary` fold bottom-up with the same
    /// dtype rules. Iterative postorder with dedup, so shared subexpressions
    /// evaluate before every parent referencing them. Anything outside the
    /// symbolic closed set (kernels, movement, data ops, shapes) is not a
    /// scalar dim and resolves to `None`.
    pub(crate) fn resolve_symbolic_class(&self, graph_id: GraphId, cid: OpId) -> Option<Constant> {
        let graph = &self.graphs[graph_id];
        if cid.is_null() {
            return None;
        }
        let mut seen: Set<OpId> = Set::default();
        let mut order: Vec<OpId> = Vec::new();
        let mut stack = vec![(cid, false)];
        for _ in 0..10_000 {
            let Some((id, emit)) = stack.pop() else { break };
            if id.is_null() {
                continue;
            }
            if emit {
                order.push(id);
                continue;
            }
            if !seen.insert(id) {
                continue;
            }
            stack.push((id, true));
            match &graph.ops[id].op {
                Op::Cast { x, .. } | Op::Unary { x, .. } => stack.push((*x, false)),
                Op::Binary { x, y, .. } => {
                    stack.push((*x, false));
                    stack.push((*y, false));
                }
                Op::Index { vec, idx } => {
                    if let Op::Stack { ops } = &graph.ops[*vec].op {
                        stack.push((ops[*idx], false));
                    }
                }
                _ => {}
            }
        }
        if !stack.is_empty() {
            panic!("resolve_symbolic_class did not finish in 10000 steps");
        }

        let mut values: Map<OpId, Option<Constant>> = Map::default();
        for &id in &order {
            let v = match &graph.ops[id].op {
                Op::Const(value) => Some(*value),
                Op::Param { .. } => {
                    let tid = graph.leaf_map.get(&id)?;
                    self.resolve_symbolic(*tid)
                }
                Op::Index { vec, idx } => match &graph.ops[*vec].op {
                    Op::Stack { ops } => values.get(&ops[*idx]).copied().flatten(),
                    _ => None,
                },
                Op::Cast { x, dtype } => values.get(x).copied().flatten().map(|v| v.cast(*dtype)),
                Op::Unary { x, uop } => values.get(x).copied().flatten().map(|v| v.unary(*uop)),
                Op::Binary { x, y, bop } => {
                    values.get(x).copied().flatten().zip(values.get(y).copied().flatten()).map(|(a, b)| {
                        let dt = a.dtype().least_upper_dtype(b.dtype());
                        Constant::binary(a.cast(dt), b.cast(dt), *bop)
                    })
                }
                _ => None,
            };
            values.insert(id, v);
        }
        values[&cid]
    }

    pub fn autotune_jit_kernels(&mut self, graph_id: GraphId) -> Result<(), ZyxError> {
        println!("Autotuning");
        let device_ids: Vec<Dev> = Dev::all();

        // Args bind positionally over `loads` then `stores`, so a duplicated
        // or unread input param would still cost a slot. A class id is the
        // graph's buffer identity here (replay binds one placement per class),
        // so identical input classes merge; a `Variable` load is skipped on
        // both sides.
        let kids: Vec<JitKernelId> = self.graphs[graph_id].jit_kernels.iter().map(|(kid, _)| kid).collect();
        for kid in kids {
            let keys: Vec<OpId> = {
                let ek = &self.graphs[graph_id].jit_kernels[kid];
                let mut keys = Vec::with_capacity(ek.loads.len());
                let mut li = 0usize;
                let mut p = ek.kernel.head;
                while !p.is_null() {
                    if let Op::Param { kind, .. } = ek.kernel.ops[p].op {
                        if kind == ParamKind::Global {
                            keys.push(ek.loads[li]);
                        }
                        li += 1;
                    }
                    p = ek.kernel.next_op(p);
                }
                keys
            };
            let JitKernelData { kernel, loads, .. } = &mut self.graphs[graph_id].jit_kernels[kid];
            kernel.dedup_params(loads, &keys);
        }

        let jit_kernels: *const Slab<JitKernelId, JitKernelData> = &self.graphs[graph_id].jit_kernels;
        let jit_kernels: &Slab<JitKernelId, JitKernelData> = unsafe { &*jit_kernels };
        let total = jit_kernels.len().0 as i64 * device_ids.len() as i64;
        let mut progress_bar = crate::progress::ProgressBar::new(total as u64);
        for ek in jit_kernels.values() {
            let class_of = ek.stores.first().copied().unwrap();

            // Timing launch args, bound positionally: read-only params
            // (`Global` buffers and scalar `Variable` dims) in head order,
            // then `GlobalMut` stores in head order. Every variable carries
            // its actual runtime value — variables are never unknown, so
            // nothing is substituted. Buffer lengths resolve from true
            // graph shapes (never const-folded, never substituted).
            // `ek.loads` parallels the non-store params and `ek.stores`
            // the mut params; both invariants are asserted below.
            // `args` holds only Variable values in Param order (no
            // placeholders: buffer slots are bound per-device below).
            let mut args: Vec<LaunchArg> = Vec::new();
            let mut ro_lens: Vec<Dim> = Vec::new();
            let mut mut_lens: Vec<Dim> = Vec::new();
            // True length in elements of a buffer class. Scalar (empty
            // shape) holds one element.
            let resolve_len = |cid: OpId| -> Dim {
                let mut len: Dim = 1;
                for &d in &self.graphs[graph_id].shape(cid) {
                    let v = match self.resolve_symbolic_class(graph_id, d) {
                        Some(v) => v,
                        None => unreachable!("buffer dim class {d:?} does not resolve to a value"),
                    };
                    let dv = match v.as_dim() {
                        Some(dv) => dv,
                        None => unreachable!("buffer dim class {d:?} is not a non-negative integer: {v:?}"),
                    };
                    len = match len.checked_mul(dv) {
                        Some(len) => len,
                        None => unreachable!("buffer dim product overflows"),
                    };
                }
                len
            };
            {
                let mut load_idx = 0usize;
                let mut store_idx = 0usize;
                let mut p = ek.kernel.head;
                while !p.is_null() {
                    match ek.kernel.ops[p].op {
                        Op::Param { kind: ParamKind::Variable, .. } => {
                            let value = match self.resolve_symbolic_class(graph_id, ek.loads[load_idx]) {
                                Some(v) => v,
                                None => unreachable!("dim variable class {:?} does not resolve to a value", ek.loads[load_idx]),
                            };
                            load_idx += 1;
                            args.push(LaunchArg::Variable(value));
                        }
                        Op::Param { kind: ParamKind::Global, .. } => {
                            ro_lens.push(resolve_len(ek.loads[load_idx]));
                            load_idx += 1;
                        }
                        Op::Param { kind: ParamKind::GlobalMut, .. } => {
                            mut_lens.push(resolve_len(ek.stores[store_idx]));
                            store_idx += 1;
                        }
                        _ => {}
                    }
                    p = ek.kernel.next_op(p);
                }
                debug_assert_eq!(load_idx, ek.loads.len(), "loads must parallel Global|Variable params");
                debug_assert_eq!(store_idx, ek.stores.len(), "stores must parallel GlobalMut params");
            }

            let required_caps = ek.kernel.required_capabilities();
            let capable_devices: Vec<Dev> = device_ids
                .iter()
                .copied()
                .filter(|&dev_id| {
                    !dev_id.aot_only()
                        && dev_id
                            .info()
                            .is_ok_and(|info| required_caps.iter().all(|(dt, caps)| info.supports_dtype(*dt).contains(*caps)))
                })
                .collect();
            let mut tuned = false;
            for &dev_id in &capable_devices {
                let mut kernel = ek.kernel.clone();
                kernel.dev = dev_id;
                kernel.dev_info = Some(dev_id.info()?);
                progress_bar.inc(1, &format!("autotune {} on dev={dev_id:?}", kernel.name()));
                // Allocate fresh timing buffers in this device's pool for
                // every NULL slot, pre-filled with ones like eager inputs.
                let pool_id = dev_id.pool();
                let mut full_args: Vec<LaunchArg> = Vec::with_capacity(args.len());
                // Byte length per GlobalMut store param. The search allocates
                // its own timing target from it (`get_or_autotune`), so nobody
                // here allocates or aliases a store destination.
                let mut mut_bytes: Vec<Dim> = Vec::with_capacity(mut_lens.len());
                let mut fresh: Vec<Arc<Placement>> = Vec::new();
                let mut fits = true;
                {
                    let (mut vi, mut rli, mut mli) = (0usize, 0usize, 0usize);
                    let mut p = kernel.head;
                    while !p.is_null() {
                        if let Op::Param { kind, dtype, .. } = kernel.ops[p].op {
                            match kind {
                                ParamKind::Variable => {
                                    full_args.push(args[vi].clone());
                                    vi += 1;
                                }
                                ParamKind::Global | ParamKind::GlobalMut => {
                                    let (len, is_mut, _cid) = if kind == ParamKind::GlobalMut {
                                        let len = mut_lens[mli];
                                        let _cid = ek.stores[mli];
                                        mli += 1;
                                        (len, true, _cid)
                                    } else {
                                        let len = ro_lens[rli];
                                        let _cid = ek.loads[rli];
                                        rli += 1;
                                        (len, false, _cid)
                                    };
                                    // A TT param buffer is *physical*: whole 32x32
                                    // tile pages, row/column padded, exactly what
                                    // `tilize_transfer` and `materialize` allocate.
                                    // A rank-1 value is a tile column (element `i` is
                                    // row `i`, lane 0). A timing buffer with only the
                                    // logical element count leaves the reader's
                                    // whole-tile move running past the chunk.
                                    let bytes_alloc = if pool_id.is_tt_layout() {
                                        let shape = self.graphs[graph_id].shape(_cid);
                                        let mut dims: Vec<Dim> = Vec::with_capacity(shape.len());
                                        for &d in &shape {
                                            let v = self
                                                .resolve_symbolic_class(graph_id, d)
                                                .expect("tt param buffer: dim class does not resolve");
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
                                    };
                                    if !is_mut {
                                        // Skip devices whose pool cannot hold
                                        // the destination timing buffer (and
                                        // the host staging copy) instead of
                                        // failing the whole plan.
                                        let alloc_bytes = bytes_alloc + 8;
                                        let needed = if pool_id == Pool::Host { alloc_bytes * 2 } else { alloc_bytes };
                                        if pool_id.free_bytes() < needed
                                            || (pool_id != Pool::Host && Pool::Host.free_bytes() < alloc_bytes)
                                        {
                                            fits = false;
                                            break;
                                        }
                                        // Fill with dtype ONE, element by
                                        // element, directly into a HOST-POOL
                                        // staging buffer — never a Vec (tensors
                                        // can be tens of GB). Doubling fill:
                                        // write the pattern, then repeatedly
                                        // copy the filled prefix over itself.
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
                                        let fill_bytes = bytes_alloc as usize;
                                        let host_buf = Pool::Host.allocate(fill_bytes as Dim)?;
                                        {
                                            let dst = Pool::Host.buffer_ptr_mut(host_buf);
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
                                        // Upload through a one-copy queue: slot 0 is
                                        // the host staging placement, slot 1
                                        // the destination, allocated by replay
                                        // from dtype and element count.
                                        let mut queue = CmdQueue::new();
                                        queue.push(Cmd::Copy {
                                            src: OpId::from(0),
                                            dst: OpId::from(1),
                                            dst_pool: pool_id,
                                            dst_dtype: dtype,
                                            dst_dims: vec![PlanDim::Const(bytes_alloc / Dim::from(dtype.bit_size() / 8))],
                                        });
                                        let mut boundary = Map::default();
                                        boundary.insert(
                                            OpId::from(0),
                                            Arc::new(Placement {
                                                shards: vec![Shard {
                                                    pool: Pool::Host,
                                                    chunk: host_buf,
                                                    offset: 0,
                                                    len: fill_bytes,
                                                }],
                                            }),
                                        );
                                        let out = {
                                            let mut outputs = Set::default();
                                            outputs.insert(OpId::from(1));
                                            let plan = queue.schedule(&outputs);
                                            #[cfg(feature = "viz")]
                                            for (program, lane) in plan.lanes() {
                                                self.viz.record_lane(program, lane);
                                            }
                                            plan.replay(boundary, &Map::default())?
                                        };
                                        // No manual release: the boundary Arc
                                        // in `out` frees the staging chunk on
                                        // drop (Placement Drop semantics).
                                        let placed = Arc::clone(&out[&OpId::from(1)]);
                                        fresh.push(Arc::clone(&placed));
                                        let [shard] = &placed.shards[..] else {
                                            todo!("multi-shard staging upload in graph launch")
                                        };
                                        let arg = LaunchArg::Buffer { chunk: shard.chunk, offset: shard.offset, len: shard.len };
                                        full_args.push(arg);
                                    } else {
                                        // The search allocates the timing target
                                        // from this byte length; nothing here
                                        // allocates or aliases a store buffer.
                                        mut_bytes.push(bytes_alloc);
                                    }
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
                    needed_mut += bytes + 8;
                }
                if pool_id.free_bytes() < needed_mut {
                    continue;
                }
                let (dev_prog, timing) = self.get_or_autotune(kernel, &full_args, &mut_bytes)?;
                // Dropping the fresh placements returns every timing buffer
                // to its pool's free list (last-owner Drop).
                drop(fresh);
                let prog = ProgramId { dev: dev_id, program_id: dev_prog };

                let g = &mut self.graphs[graph_id];
                let inputs = g.push_op(Op::Stack { ops: ek.loads.clone().into() });
                let outputs = g.push_op(Op::Stack { ops: ek.stores.clone().into() });
                g.mint_node(Op::Program { inputs, outputs, info: Box::new((prog, timing)) }, class_of);
                tuned = true;
            }
            if !tuned {
                return Err(ZyxError::AllocationError(
                    format!("autotune: no device has enough memory for kernel {}", ek.kernel.name()).into(),
                ));
            }
        }

        if cfg!(debug_assertions) {
            let mut seen: Set<OpId> = Set::default();
            for cid in self.graphs[graph_id].ops.iter().filter(|(id, nd)| nd.class_of == *id).map(|(id, _)| id) {
                for nid in self.graphs[graph_id].class_nodes(cid) {
                    if !seen.insert(nid) {
                        continue;
                    }
                    if let Op::Program { info, .. } = &self.graphs[graph_id].ops[nid].op {
                        debug_assert!(info.1 > 0, "Kernel node {nid:?} has zero cost after autotune");
                    }
                }
            }
        }

        Ok(())
    }

    pub(crate) fn debug_assert_pre_realize(&self, graph_id: GraphId) {
        if cfg!(debug_assertions) {
            // I2: all leaves realized. A leaf is either a directly-promoted
            // realized tensor (Graph state) or the load tensor of a promoted
            // kernel (Eager state) — both carry a buffer.
            for &tid in self.graphs[graph_id].leaf_map.values() {
                debug_assert!(
                    self.leaf_buffer(tid).is_some()
                        | matches!(self.tensors[tid], TensorData::Symbolic { expr, .. } if matches!(self.exprs[expr], Expr::Variable { .. })),
                    "leaf {tid} not realized"
                );
                let affiliated = match self.tensors[tid] {
                    TensorData::Graph { graph_id: g, .. }
                    | TensorData::Promoted { graph_id: g, .. }
                    | TensorData::GraphLeaf { graph_id: g, .. } => g == graph_id,
                    // A variable leaf is a shared input: it carries no graph
                    // affiliation in its TensorData — nothing to check.
                    TensorData::Symbolic { .. } => continue,
                    ref t => panic!("leaf {tid} is not a graph tensor: {t:?}"),
                };
                debug_assert!(affiliated, "leaf {tid} belongs to another graph");
            }
            // I2: no non-leaf graph tensor is realized — except in-place assign
            // targets, whose value lives in the (realized) leaf buffer they alias.
            for (tid, td) in self.tensors.iter() {
                let (affiliated, class_id) = match td {
                    TensorData::Graph { class_id: c, graph_id: g, .. }
                    | TensorData::Promoted { class_id: c, graph_id: g, .. } => (*g == graph_id, *c),
                    _ => continue,
                };
                if affiliated && !self.graphs[graph_id].is_leaf(class_id) && !self.graphs[graph_id].is_after(class_id) {
                    debug_assert!(self.leaf_buffer(tid).is_none(), "non-leaf graph tensor {tid} realized before realize");
                }
            }
        }
    }

    /// Compiles the graph into a backend [`Plan`]: kernelizes the structural
    /// nodes, autotunes the fused kernels, extracts the cheapest kernel path,
    /// lowers it to a [`CmdQueue`], and schedules the resulting plan.
    pub(crate) fn compile_graph(&mut self, graph_id: GraphId, output_set: &BTreeSet<OpId>) -> Result<Plan, ZyxError> {
        debug_assert!(self.graphs.contains_id(graph_id));
        self.debug_assert_pre_realize(graph_id);

        if crate::debug_mask().egraph() {
            self.graphs[graph_id].debug();
        }

        for cid in self.graphs[graph_id].ops.iter().filter(|(id, nd)| nd.class_of == *id).map(|(id, _)| id) {
            let has_leaf =
                self.graphs[graph_id].class_nodes(cid).any(|nid| matches!(&self.graphs[graph_id].ops[nid].op, Op::Param { .. }));
            if has_leaf {
                let &tid = self.graphs[graph_id].leaf_map.get(&cid).expect("class {cid:?} has Leaf node but not in leaf_map");
                assert!(
                    self.leaf_buffer(tid).is_some()
                        || matches!(self.tensors[tid], TensorData::Symbolic { expr, .. } if matches!(self.exprs[expr], Expr::Variable { .. })),
                    "leaf class {cid:?} tid {tid:?} neither in buffer_map nor a variable"
                );
            } else {
                assert!(!self.graphs[graph_id].leaf_map.contains_key(&cid), "class {cid:?} has no Leaf node but is in leaf_map");
            }
        }

        // Lower user custom kernels into Kernel twins so the pool grouping and
        // gap filling below see them alongside the autotuned kernels.
        self.graphs[graph_id].lower_custom_kernels();

        // Program (custom-kernel) output classes, grouped by the memory pool
        // they run in.
        let mut pool_kernel_outputs: Map<Pool, Set<OpId>> = Map::default();
        for cid in self.graphs[graph_id].ops.iter().filter(|(id, nd)| nd.class_of == *id).map(|(id, _)| id) {
            for nid in self.graphs[graph_id].class_nodes(cid) {
                if let Op::Program { info, .. } = &self.graphs[graph_id].ops[nid].op {
                    let pool = info.0.dev.pool();
                    pool_kernel_outputs.entry(pool).or_default().insert(cid);
                }
            }
        }

        // Pass 1: fill every gap between all program kernels, ignoring devices.
        let all_kernel_outputs: Set<OpId> = pool_kernel_outputs.values().flatten().copied().collect();
        self.graphs[graph_id].fill_gaps(&all_kernel_outputs, output_set);

        // Pass 2: for each memory pool, fill the gaps between only that pool's
        // kernels — other pools' kernels are ignored, giving single-pool paths.
        for active_outputs in pool_kernel_outputs.values() {
            self.graphs[graph_id].fill_gaps(active_outputs, output_set);
        }

        // Autotunes custom zyx kernels for all devices and adds kernel nodes for all of them
        self.autotune_jit_kernels(graph_id)?;
        self.graphs[graph_id].verify();

        // Leaf pools at compile time — cross-pool aliases copy through the
        // kernel pool, so leaves must stay put across replays. Extraction
        // needs them, together with each value's byte size, to charge the
        // measured/modeled transfer cost of a producer on another pool.
        let buffer_map: Map<TensorId, Arc<Placement>> =
            self.graphs[graph_id].leaf_map.values().filter_map(|&tid| self.leaf_buffer(tid).map(|buf| (tid, buf))).collect();
        let mut leaf_pools: Map<OpId, Pool> = Map::default();
        for (&cid, &tid) in &self.graphs[graph_id].leaf_map {
            // Variable leaves have no buffer and no pool — they bind per
            // replay from the tensors slab, so no pool invariant applies.
            if let Some(buf) = self.leaf_buffer(tid) {
                let [Shard { pool, .. }] = &buf.shards[..] else {
                    todo!("multi-shard leaf in compile-time leaf pools")
                };
                leaf_pools.insert(cid, *pool);
            }
        }
        let mut transfer_classes: Set<OpId> = self.graphs[graph_id].leaf_map.keys().copied().collect();
        for (nid, nd) in self.graphs[graph_id].ops.iter() {
            match &nd.op {
                Op::Program { inputs, outputs, .. } => {
                    for &stack in [inputs, outputs].iter() {
                        if let Op::Stack { ops } = &self.graphs[graph_id].ops[*stack].op {
                            transfer_classes.extend(ops.iter().copied());
                        }
                    }
                }
                Op::ToDevice { x, .. } => {
                    transfer_classes.insert(*x);
                    transfer_classes.insert(nid);
                }
                _ => {}
            }
        }
        let mut class_bytes: Map<OpId, Dim> = Map::default();
        for cid in transfer_classes {
            let dtype = self.graphs[graph_id].dtype(cid);
            let shape = self.graphs[graph_id].shape(cid);
            let mut elems: Dim = 1;
            for d in shape {
                let value = self
                    .resolve_symbolic_class(graph_id, d)
                    .unwrap_or_else(|| panic!("transfer size: dim class {d:?} of class {cid:?} does not resolve"))
                    .as_dim()
                    .unwrap_or_else(|| panic!("transfer size: dim class {d:?} of class {cid:?} is not an integer"));
                elems = elems.checked_mul(value).unwrap_or_else(|| panic!("transfer size: shape of class {cid:?} overflows"));
            }
            let bytes = elems
                .checked_mul(Dim::from(dtype.bit_size()))
                .map(|bits| (bits + 7) / 8)
                .unwrap_or_else(|| panic!("transfer size: byte size of class {cid:?} overflows"));
            class_bytes.insert(cid, bytes);
        }

        let nodes = self.graphs[graph_id].extract(output_set, &leaf_pools, &class_bytes);

        // Transfers between the extracted producer/consumer pairs that live
        // on different devices. Only the extracted path is considered: a
        // class holding kernels on several devices needs no transfer when
        // extraction chose the same-device producer.
        let nodes = self.graphs[graph_id].add_memory_ops(&buffer_map, &nodes, &class_bytes);

        // Inputs extraction had to move: a one-shot tape cannot know the caller
        // will reuse this tensor, so it pays the copy on every execution. Tell
        // the caller once (per source placement/pool pair) to move it outside
        // the graph instead — that is the only place the reuse is visible.
        // Realized leaves only: kernel outputs were planned here, not supplied.
        let mut moved_inputs: Vec<(usize, TensorId, Pool, Pool)> = Vec::new();
        for &nid in &nodes {
            let Op::ToDevice { x, device, .. } = &self.graphs[graph_id].ops[nid].op else {
                continue;
            };
            let Some(&tid) = self.graphs[graph_id].leaf_map.get(x) else {
                continue;
            };
            let Some(buf) = self.leaf_buffer(tid) else {
                continue;
            };
            let [Shard { pool: src, .. }] = &buf.shards[..] else {
                continue;
            };
            moved_inputs.push((Arc::as_ptr(&buf) as usize, tid, *src, device.pool()));
        }
        for (placement, tid, src, dst) in moved_inputs {
            self.warn_input_copy(placement, tid, src, dst);
        }

        // Lower the extracted nodes to a command queue: kernels become
        // launches (outputs sized symbolically for replay), transfers become
        // copies, After outputs alias their base leaf buffer. Replay
        // allocates every unbound def and resolves aliases through the
        // boundary — no allocation or liveness decisions are made here.
        fn dim_expr(graph: &Graph, dim: OpId) -> PlanDim {
            match graph.ops[dim].op {
                Op::Const(c) => PlanDim::Const(
                    c.as_integer().unwrap_or_else(|| panic!("dim class {dim:?} is not an integer constant: {c:?}")),
                ),
                Op::Param { .. } => PlanDim::Leaf(dim),
                Op::Binary { x, y, bop } => {
                    PlanDim::Binary { x: Box::new(dim_expr(graph, x)), y: Box::new(dim_expr(graph, y)), bop }
                }
                Op::Cast { x, dtype } => PlanDim::Cast { x: Box::new(dim_expr(graph, x)), dtype },
                ref op => unreachable!("alloc dim class {dim:?} must be a dim over Const/leaf leaves, got {op:?}"),
            }
        }
        fn alloc_spec(graph: &Graph, class: OpId) -> (DType, Vec<PlanDim>) {
            let dtype = graph.dtype(class);
            let dims = graph.shape(class).iter().map(|&d| dim_expr(graph, d)).collect();
            (dtype, dims)
        }
        let graph = &self.graphs[graph_id];

        // After output classes alias the buffer of x's base leaf class: the
        // assign writes the new buffer version in-place into that leaf
        // buffer, so an After class shares the leaf's buffer. A cross-pool
        // leaf needs one kernel-pool copy of itself shared by every alias
        // of that leaf — chained assigns must write the same physical
        // buffer or the intermediate writes are lost.
        let mut aliases: Vec<(OpId, OpId, DType, Vec<PlanDim>)> = Vec::new();
        for (cid, nd) in graph.ops.iter().filter(|(id, nd)| nd.class_of == *id) {
            if let Op::After { x, .. } = nd.op {
                let base = graph.base_leaf(x);
                let (dtype, dims) = alloc_spec(graph, cid);
                aliases.push((cid, base, dtype, dims));
            }
        }

        // Pool of the kernel that stores each alias class.
        let mut store_pool: Map<OpId, Pool> = Map::default();
        for &nid in &nodes {
            if let Op::Program { outputs, ref info, .. } = graph.ops[nid].op {
                let Op::Stack { ops: outputs } = &graph.ops[outputs].op else {
                    unreachable!()
                };
                let pool = info.0.dev.pool();
                for &oc in outputs {
                    store_pool.insert(oc, pool);
                }
            }
        }

        let mut queue = CmdQueue::new();
        let mut leaf_copy: Map<OpId, OpId> = Map::default();
        for &(class, to, dtype, ref dims) in &aliases {
            match store_pool.get(&class) {
                Some(pool) if leaf_pools[&to] != *pool => {
                    let owner = *leaf_copy.entry(to).or_insert_with(|| {
                        queue.push(Cmd::Copy { src: to, dst: class, dst_pool: *pool, dst_dtype: dtype, dst_dims: dims.clone() });
                        class
                    });
                    if owner != class {
                        queue.push(Cmd::Alias { class, to: owner });
                    }
                }
                _ => queue.push(Cmd::Alias { class, to }),
            }
        }

        // One launch per kernel node (args in head order: loads then
        // stores), one copy per transfer. A repeated output class keeps a
        // single allocation spec — replay resolves the duplicate def to the
        // first placement, mirroring the old single-buffer behavior.
        let mut emitted: Set<OpId> = Set::default();
        for &nid in &nodes {
            match graph.ops[nid].op {
                Op::Program { inputs, outputs, ref info, .. } => {
                    let Op::Stack { ops: inputs } = &graph.ops[inputs].op else {
                        unreachable!()
                    };
                    let Op::Stack { ops: outputs } = &graph.ops[outputs].op else {
                        unreachable!()
                    };
                    let mut args: Vec<OpId> = inputs.to_vec();
                    let mut specs = Vec::new();
                    for &oc in outputs {
                        args.push(oc);
                        if emitted.insert(oc) {
                            let (dtype, dims) = alloc_spec(graph, oc);
                            specs.push((oc, dtype, dims));
                        }
                    }
                    queue.push(Cmd::Launch { program: info.0, args, outputs: specs });
                }
                Op::ToDevice { x, device, .. } => {
                    // Pool is always derived from the device, never the reverse.
                    let pool = device.pool();
                    let class_of = graph.ops[nid].class_of;
                    let (dtype, dims) = alloc_spec(graph, class_of);
                    queue.push(Cmd::Copy { src: x, dst: class_of, dst_pool: pool, dst_dtype: dtype, dst_dims: dims });
                }
                _ => unreachable!(),
            }
        }

        #[cfg(feature = "viz")]
        self.viz.snapshot(&self.graphs[graph_id], &queue.cmds);
        let plan = queue.schedule(&output_set.iter().copied().collect());
        #[cfg(feature = "viz")]
        for (program, lane) in plan.lanes() {
            self.viz.record_lane(program, lane);
        }
        Ok(plan)
    }

    pub fn eagerify(&mut self, tid: TensorId, new_buffer: Option<Arc<Placement>>) {
        // `None` = demote-only (no realization buffer); `Some` = the plan
        // computed this class into the placement.
        // Snapshot the replacement (borrows end here); the slot is assigned below.
        let (graph_id, next) = match &self.tensors[tid] {
            TensorData::Promoted { kernel_id, op_id, graph_id, shape_id, rc, dtype, .. } => {
                // Unrealized promoted tensor: the eager producer kernel was
                // never mutated, so just demote in place.
                (
                    *graph_id,
                    TensorData::Eager { kernel_id: *kernel_id, op_id: *op_id, shape_id: *shape_id, dtype: *dtype, rc: *rc },
                )
            }
            // Realized graph output: the plan computed this class into
            // `new_buffer` — leave the graph as a buffer-backed Leaf
            // (normal plan execution; no special launch). Only reached
            // from realize's output loop, which always passes a placement —
            // drop never eagerifies Graph tensors.
            TensorData::Graph { graph_id, shape_id, dtype, rc, .. } => {
                let Some(new_buffer) = new_buffer else {
                    panic!("eagerify: realized graph tensor {tid} given no buffer");
                };
                (*graph_id, TensorData::Leaf { shape_id: *shape_id, dtype: *dtype, buffer: new_buffer, rc: *rc })
            }
            TensorData::GraphLeaf { graph_id, shape_id, dtype, rc, .. } => {
                let Some(new_buffer) = new_buffer else {
                    panic!("eagerify: realized graph-leaf tensor {tid} given no buffer");
                };
                // Realized: re-point at the realization's placement. No
                // producer to detach from (GraphLeaf carries no kernel_id).
                // The overwritten placement drops with the slot: its final
                // clone runs `Placement::drop`. When both are the SAME
                // placement (an assign's After class aliases the base leaf's
                // buffer), the count never hits zero — nothing is released.
                (*graph_id, TensorData::Leaf { shape_id: *shape_id, dtype: *dtype, buffer: new_buffer, rc: *rc })
            }
            // Already-realized leaves carry no graph affiliation and eagerify
            // is only called on graph tensors: reaching them is a bug.
            TensorData::Leaf { .. } | TensorData::PendingLeaf { .. } => {
                unreachable!("eagerify: {tid} is already a realized leaf")
            }
            // Already eager or a pure-slab value: nothing to do.
            TensorData::Eager { .. } | TensorData::Symbolic { .. } => return,
        };
        self.tensors[tid] = next;

        self.graphs[graph_id].ref_count -= 1;
    }

    pub fn assert_graph_alive(&self, graph_id: GraphId) {
        assert!(!graph_id.is_null(), "tape scope has ended (tensor belongs to a dead tape scope)");
        assert!(!self.graphs[graph_id].dead, "tape scope has ended (tensor belongs to a dead tape scope");
    }

    /// Pushes a constant node into the graph and returns its class.
    ///
    /// Consts hashcons by value: pushing an equal constant twice returns the
    /// same class (see [`Op::Const`] for why that is sound).
    pub fn push_const(&mut self, graph_id: GraphId, value: Constant) -> OpId {
        self.push_op(graph_id, Op::Const(value))
    }

    pub fn push_leaf_node(&mut self, graph_id: GraphId, dtype: DType, shape: OpId) -> (OpId, OpId) {
        // Fresh cons_id: leaves hashcons but never merge (each buffer keeps
        // its own class).
        let cons_id = self.graphs[graph_id].max_cons_id;
        self.graphs[graph_id].max_cons_id += 1;
        let node = Op::Param { dtype, kind: ParamKind::Global, shape, id: cons_id, bounds: 0 };
        let g = &mut self.graphs[graph_id];
        let nid = g.ops.push(OpNode { op: node.clone(), class_of: OpId::NULL, next_in_class: OpId::NULL });
        let cid = nid;
        g.ops[nid].class_of = cid;
        g.hashcons.insert(node, nid);
        (nid, cid)
    }

    // TODO delete this method
    /// Numeric shape of a class for the runtime's `shapes` cache: static dim
    pub fn push_op(&mut self, graph_id: GraphId, op: Op) -> OpId {
        self.graphs[graph_id].push_op(op)
    }

    pub fn push_binary_node(&mut self, graph_id: GraphId, x: OpId, y: OpId, bop: BOp) -> OpId {
        // With symbolic shapes we can only check rank — dim classes may differ
        // yet resolve equal (e.g. dims built from user tensors). Numeric
        // broadcastability is validated upstream by Tensor::broadcast.
        let (rx, ry) = (self.graphs[graph_id].rank(x), self.graphs[graph_id].rank(y));
        debug_assert!(
            rx == ry || rx == 0 || ry == 0,
            "binary operand ranks must match (scalars broadcast implicitly): {rx} vs {ry}"
        );
        // Scalars broadcast implicitly — make the expand an explicit graph node
        let (x, y) = match (rx, ry) {
            (_, 0) if rx > 0 => {
                let shape = self.shape_class(graph_id, self.graphs[graph_id].shape(x));
                let y = self.push_op(graph_id, Op::Expand { x: y, shape });
                (x, y)
            }
            (0, _) if ry > 0 => {
                let shape = self.shape_class(graph_id, self.graphs[graph_id].shape(y));
                let x = self.push_op(graph_id, Op::Expand { x, shape });
                (x, y)
            }
            _ => (x, y),
        };
        // After scalar broadcasting the two operands must already have the same
        // shape: any non-scalar broadcasting is performed upstream by
        // `Tensor::broadcast` (and the eager binary path must call it before
        // reaching here). `Node::Binary` in the kernelizer does NOT broadcast.
        // Shapes are symbolic `Vec<ClassId>`; compare their *concrete* dims
        // (unresolved/dynamic dims are `-1` and skipped) so that two operands
        // with the same concrete shape but distinct dim classes still compare
        // equal.
        let concrete = |s: &[OpId]| -> Vec<Dim> {
            s.iter().map(|&d| self.graphs[graph_id].resolve_const(d).and_then(Constant::as_dim).unwrap_or(-1)).collect()
        };
        let sx = self.graphs[graph_id].shape(x);
        let sy = self.graphs[graph_id].shape(y);
        debug_assert_eq!(
            concrete(&sx),
            concrete(&sy),
            "binary operands must be broadcast to equal shapes before Node::Binary (broadcasting is performed upstream); got {sx:?} vs {sy:?}"
        );
        self.push_op(graph_id, Op::Binary { x, y, bop })
    }
}
