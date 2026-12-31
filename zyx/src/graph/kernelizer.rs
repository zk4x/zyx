// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0
use std::collections::BTreeSet;
use std::ops::{Deref, DerefMut};

use crate::{
    Map, Set,
    graph::GraphId,
    kernel::{Dev, IDX_T, Kernel, Op, OpId, ParamKind},
    runtime::Runtime,
    shape::Dim,
    slab::{Slab, SlabId},
};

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

/// One kernel produced by the kernelizer: its kernel IR plus the graph
/// classes it loads, outputs and stores.
#[derive(Debug, Clone)]
pub struct JitKernelData {
    pub(crate) kernel: Kernel,
    pub(crate) outputs: Vec<OpId>,
    pub(crate) loads: Vec<OpId>,
    pub(crate) stores: Vec<OpId>,
}

/// Per-compile scratch state of the kernelizer.
///
/// Holds the JIT kernels under construction and the graph being compiled.
/// `Deref`/`DerefMut` expose the runtime's global op arena and queries, so the
/// kernelizer reads the shared e-graph while owning only its scratch slab.
pub(crate) struct Kernelizer<'a> {
    pub(crate) rt: &'a mut Runtime,
    pub(crate) graph_id: GraphId,
    pub(crate) jit_kernels: Slab<JitKernelId, JitKernelData>,
}

impl<'a> Kernelizer<'a> {
    pub(crate) fn new(rt: &'a mut Runtime, graph_id: GraphId) -> Self {
        Self { rt, graph_id, jit_kernels: Slab::new() }
    }
}

impl Deref for Kernelizer<'_> {
    type Target = Runtime;
    fn deref(&self) -> &Runtime {
        self.rt
    }
}

impl DerefMut for Kernelizer<'_> {
    fn deref_mut(&mut self) -> &mut Runtime {
        self.rt
    }
}

impl Kernelizer<'_> {
    /// Fuses remaining non-Kernel nodes into kernels so every output has an all-Kernel path to leaves.
    ///
    /// The zyx graph is very granular — a single matmul produces dozens of structural nodes (Expand,
    /// Reduce, Permute, Cast, etc.). Materializing each as a separate kernel is impossible (e.g.,
    /// Expand to 2048×2048×2048 would OOM). [`Self::kernelize`] uses eager fusion to batch structural
    /// nodes into larger kernels, ensuring the [`extract`](Runtime::extract) invariant holds:
    ///
    /// > A path composed exclusively of [`Op::Program`] and [`Op::ToDevice`] nodes must exist
    /// > from leaves (realized classes) to every output.
    ///
    /// Not every class needs a kernel — only those that lie on output computation paths. Dead graph
    /// regions without kernels are harmless. After this function returns, all classes that *are* on
    /// output paths must be covered by a kernel.
    ///
    /// # Inputs
    ///
    /// Classes in `inputs` are treated as realized boundary values — the kernelizer
    /// never fuses *into* them, it only loads them (exactly like [`Op::Param`]s).
    /// For the whole graph these are the leaf classes; for a subregion (the gap
    /// between two kernels) they are the region's boundary inputs.
    /// Shape-NULL leaves (scalar variables) are the one exception: like all
    /// symbolic expressions they are never materialized — consumers replay
    /// them on demand (see invariant 3).
    ///
    /// # Allowed set
    ///
    /// If `Some`, traversal is restricted to classes in `allowed` — classes outside
    /// it are never fused, even if they feed an output. [`Self::fill_gaps`] uses this to
    /// kernelize each connected structural region in isolation; `None` allows the
    /// whole graph (leaf classes are always excluded via `inputs`).
    ///
    /// # Reference Counts (rcs)
    ///
    /// Before processing, each class's reference count is computed: `rcs[cid]` is the number of
    /// times `cid` appears as an **operand** of another graph node — descriptor
    /// fields (`Reshape`/`Expand` shape, `Pad` lp/len, `Narrow` start/len,
    /// `Leaf` shape) included — **plus** 1 for each user-requested output
    /// class. The output classes are "consumed" by extraction — a terminal
    /// output has rcs = 1 rather than 0.
    ///
    /// When a class is produced (its operation is added to a kernel), the producer pushes exactly
    /// `rcs[cid]` copies of `cid` into the kernel's `outputs` list — one copy per consumer.
    /// Each consumer later calls [`remove_first_output`] to remove one copy, and decrements
    /// `rcs[cid]` by 1. When all copies are consumed (`rcs[cid] == 0` and `outputs` contains no
    /// more instances of `cid`), the class no longer holds the kernel open.
    /// Symbolic classes are the exception on both sides: their producers push
    /// nothing (they have no kernel) and their consumers only decrement inline
    /// (see invariant 3).
    ///
    /// # Storage and Load Kernels
    ///
    /// [`Self::add_store`] stores a class's value into a kernel's `stores` list. On store:
    /// - All instances of the class are removed from the kernel's `outputs` (via `retain`).
    /// - If `rcs[cid] > 0` after the store (remaining consumers exist), a new **load kernel**
    ///   is created with `rcs[cid]` copies of `cid` in its `outputs`. This load kernel provides
    ///   the class's value for all remaining consumers via a reload from storage.
    /// - The class is removed from `visited`. If a load kernel was created, the class is
    ///   re-inserted into `visited` pointing to the load kernel.
    ///
    /// # Invariants (maintained at all times)
    ///
    /// 1. **Output count**: For each class `cid`, the total number of occurrences across all
    ///    kernels' `outputs` lists equals `rcs[cid]`. A class appears in at most one kernel.
    /// 2. **Visited residency**: Every class with `rcs[cid] > 0` that has been produced must have
    ///    exactly one entry in `visited` mapping it to the kernel where its computation lives.
    ///    [`Self::add_store`] removes the entry and restores it via a load kernel if consumers remain.
    /// 3. **Symbolic expressions are replayed, never materialized.** Scalar
    ///    symbolic expressions (consts, dim variables, computed dim
    ///    expressions) never enter `visited`/`jit_kernels` from their own
    ///    arms — a class missing from `visited` is replayed into the
    ///    consumer's kernel on demand via [`Self::replay_shape_into_kernel`]
    ///    (the mirror of `Runtime::binary`'s slab passthrough). Every edge is
    ///    decremented exactly once: by `consume` (data operands) or an inline
    ///    decrement (replayed/skipped operands, movement descriptors, leaf
    ///    shapes). Movement ops on a scalar operand build a fresh kernel,
    ///    replay the operand into it and apply the movement on the replayed
    ///    op; a scalar final output is materialized the same way before
    ///    `add_store`. Replay panics on a non-symbolic node, so a
    ///    missing-from-visited class that is not symbolic fails loudly, never
    ///    silently.
    /// 4. **Eager parity**: The narrow/assign/contiguous arms in this kernelizer mirror
    ///    `Runtime::narrow`/`assign`/`contiguous` exactly. The narrow arm requires the input
    ///    kernel to have empty `outputs` after the input is consumed (mirroring `Runtime::narrow`'s
    ///    "input into narrow must have empty outputs" check); the assign arm replays dst's
    ///    movement chain into src's kernel and uses an in-place store, then re-points dst's
    ///    remaining consumers at a fresh load kernel (the same contract `add_store` uses for
    ///    every other stored class).
    pub fn kernelize(&mut self, inputs: &Set<OpId>, outputs: &BTreeSet<OpId>, allowed: Option<&Set<OpId>>) {
        // A class can't be both a boundary input and a region output — that
        // would make a fused kernel load and store the same class.
        if cfg!(debug_assertions) {
            for cid in inputs {
                debug_assert!(
                    !outputs.contains(cid),
                    "class {cid:?} is both a kernelize input and output: inputs={inputs:?} outputs={outputs:?}"
                );
            }
        }

        let order = self.topo_sort_classes::<true>(self.graph_id, inputs, outputs, allowed);

        let mut rcs: Map<OpId, u32> = Map::default();
        // User-requested outputs are consumers too — extraction needs a producer path for them.
        for &cid in outputs {
            *rcs.entry(cid).or_default() += 1;
        }
        // Count consumers in reverse topological order: a node only contributes
        // edges when the node itself is actually consumed (rc > 0). Pure shape
        // scaffolding (a Stack/Mul used only as a descriptor of dead metadata)
        // has rc == 0, is skipped in the main loop, and must not leave its own
        // scalar operands with dangling counts.
        for &cid in order.iter().rev() {
            if rcs.get(&cid).copied().unwrap_or(0) == 0 {
                continue;
            }
            // Boundary inputs are loaded, not fused — their structural nodes
            // (e.g., the matmul form of a kernel output) must not count
            // children that live outside this region.
            if inputs.contains(&cid) {
                continue;
            }
            for nid in self.graph_class_nodes(self.graph_id, cid) {
                // Kernel nodes minted by the kernelizer are never consumed
                // here — kernelize only processes structural nodes. The same
                // holds for user custom kernels (`Node::Custom` and its
                // lowered `Node::Kernel` twin): their inputs are materialized
                // via `kernel_inputs` in `fill_gaps`, not via reference
                // counting here.
                if matches!(&self.ops[nid].op, Op::Program { .. } | Op::Kernel { .. }) {
                    continue;
                }
                // Everything counts — data operands and descriptor fields
                // (Reshape/Expand shape, Pad lp/len, Narrow start/len, Leaf
                // shape) alike. Symbolic classes never materialize; their
                // consumers replay them on demand and decrement inline.
                let data_slots: Vec<OpId> = match self.ops[nid].op {
                    Op::Const { .. } => vec![],
                    Op::Param { shape, .. } => {
                        if shape.is_null() {
                            vec![]
                        } else {
                            vec![shape]
                        }
                    }
                    Op::Reshape { x, shape } | Op::Expand { x, shape } => vec![x, shape],
                    Op::Permute { x, .. } | Op::Flip { x, .. } => vec![x],
                    Op::Pad { x, lp, len, .. } => vec![x, lp, len],
                    Op::Narrow { x, start, len, .. } => vec![x, start, len],
                    Op::Stack { ref ops } => ops.to_vec(),
                    Op::Reduce { x, .. } | Op::Cast { x, .. } | Op::Bitcast { x, .. } | Op::Unary { x, .. } => {
                        vec![x]
                    }
                    Op::Binary { x, y, .. } => vec![x, y],
                    Op::Store { dst, dst_idx, src } => {
                        // Whole-view stores have a null idx.
                        if dst_idx.is_null() {
                            vec![dst, src]
                        } else {
                            vec![dst, dst_idx, src]
                        }
                    }
                    Op::After { x, dep } => vec![x, dep],
                    Op::ToDevice { x, .. } | Op::Contiguous { x, .. } => vec![x],
                    // Detach is value identity: the input is a data edge.
                    Op::Detach { x } => vec![x],
                    // For Index over a Stack the vec edge is shape metadata
                    // (a dim the consumer consumes). For Index over a
                    // multi-output kernel (Custom) the vec edge is the
                    // producer, not data — the Index class itself is the
                    // producer boundary and must not pull the kernel class
                    // into the reference-count walk.
                    Op::Index { vec, .. } => {
                        if matches!(&self.ops[vec].op, Op::Stack { .. }) {
                            vec![vec]
                        } else {
                            vec![]
                        }
                    }
                    Op::Kernel(ref inner) => inner.inputs.to_vec(),
                    Op::Select { cond, if_true, if_false } => vec![cond, if_true, if_false],
                    _ => todo!(),
                };
                for child in data_slots {
                    // NULL = absent (scalar shape): never a materialization
                    // edge. Guarded once here so no op arm matches null.
                    if child.is_null() {
                        continue;
                    }
                    *rcs.entry(child).or_default() += 1;
                }
            }
        }

        let mut visited: Map<OpId, (JitKernelId, OpId)> = Map::default();

        for (i, &cid) in order.iter().enumerate() {
            debug_assert!(!visited.contains_key(&cid), "class {cid:?} already visited");

            // A class with no data consumers is never kernelized: either pure
            // scaffolding (shape metadata, replayed into consumers by value)
            // or a variable leaf (a scalar bound per exec from the tensors
            // slab via Plan input bindings — never materialized, no buffer, no load
            // kernel). A class with rcs is materialized even if it also
            // appears inside shape descriptors — consts hashcons by value, so
            // one class can serve both roles; its shape uses replay
            // independently of its materialization.
            if !rcs.contains_key(&cid) {
                continue;
            }

            let nid = cid;

            if inputs.contains(&cid) {
                // Boundary input: load the class from storage, same as a leaf.
                // A shape-NULL leaf is a scalar variable — replayed on demand
                // by its consumers, never materialized.
                if matches!(&self.ops[nid].op, Op::Param { kind: ParamKind::Variable, .. }) {
                    continue;
                }
                let (kid, op_id) = self.new_load_kernel(cid, rcs[&cid]);
                visited.insert(cid, (kid, op_id));
            } else {
                match self.ops[nid].op {
                    Op::Param { shape, kind, .. } => {
                        if kind == ParamKind::Variable {
                            // Scalar dim variable: replayed on demand by its
                            // consumers, never materialized.
                        } else {
                            let (kid, op_id) = self.new_load_kernel(cid, rcs[&cid]);
                            // The leaf's shape edge is consumed here: the
                            // shape class is replayed into this load kernel
                            // (inside new_load_kernel), never visited.
                            // Scalar data leaves have no shape edge.
                            if !shape.is_null() {
                                *rcs.get_mut(&shape).unwrap() -= 1;
                            }
                            visited.insert(cid, (kid, op_id));
                        }
                    }
                    Op::Const { .. } => {
                        // Scalars are never materialized: consumers replay
                        // the expression on demand (missing from visited
                        // ⇒ replay).
                    }
                    Op::Index { vec, .. } => match &self.ops[vec].op {
                        // Dim selection over a Stack of scalars: replayed on
                        // demand by consumers, never materialized.
                        Op::Stack { .. } => {}
                        // Output selection of a multi-output kernel: the
                        // Custom kernel stored this buffer — consumers load
                        // it like any kernel output.
                        Op::Kernel { .. } | Op::Program { .. } => {
                            let (kid, op_id) = self.new_load_kernel(cid, rcs[&cid]);
                            visited.insert(cid, (kid, op_id));
                        }
                        n => unreachable!("Index vec must be a Stack, Custom or Kernel class, got {n:?}"),
                    },
                    Op::Stack { ref ops } => {
                        // Copy the element list out of the node so the shared
                        // borrow of self.nodes ends before we mutate kernels.
                        let ops: Vec<OpId> = ops.to_vec();
                        // Symbolic elements never enter visited: record their
                        // status before any consumption mutates visited.
                        let sym: Vec<bool> = ops.iter().map(|&e| !visited.contains_key(&e)).collect();
                        if sym.iter().all(|&s| s) {
                            // Pure scalar stack: replayed on demand by
                            // consumers; only the operand edges are consumed.
                            for (&e, &s) in ops.iter().zip(sym.iter()) {
                                debug_assert!(s);
                                *rcs.get_mut(&e).unwrap() -= 1;
                            }
                        } else {
                            // Isolate every materialized input like the other movement
                            // ops: duplicate_or_store_class returns a single-output,
                            // store-free kernel, so the fused stack kernel holds only
                            // the result. Merging raw input kernels would leave live
                            // inputs ([2x3]) next to the result ([2x2x3]) as sibling
                            // outputs — one kernel, two grids, which linearize
                            // cannot grid (eager parity: runtime::stack duplicates
                            // every input for the same reason).
                            let s0 = {
                                let (&first, _) =
                                    ops.iter().zip(sym.iter()).find(|(_, s)| !**s).expect("stack: no materialized element");
                                self.class_shape(first)
                            };
                            if cfg!(debug_assertions) {
                                let folded = |shape: &[OpId]| -> Vec<Dim> {
                                    shape
                                        .iter()
                                        .map(|&d| {
                                            self.resolve_symbolic_class(self.graph_id, d)
                                                .and_then(|c| c.as_dim())
                                                .expect("stack input shape dim does not fold")
                                        })
                                        .collect()
                                };
                                let s0_folded = folded(&s0);
                                for (&e, &s) in ops.iter().zip(sym.iter()) {
                                    if !s {
                                        let se = self.class_shape(e);
                                        debug_assert_eq!(
                                            folded(&se),
                                            s0_folded,
                                            "Stack inputs must have identical shapes: {s0:?} ({s0_folded:?}) vs {se:?} ({:?})",
                                            folded(&se)
                                        );
                                    }
                                }
                            }
                            let mut op_ids: Vec<Option<OpId>> = Vec::with_capacity(ops.len());
                            let mut keep_kid: Option<JitKernelId> = None;
                            for (&elem, &s) in ops.iter().zip(sym.iter()) {
                                if s {
                                    // Scalar elements replay into the result
                                    // kernel below, preserving order.
                                    op_ids.push(None);
                                    continue;
                                }
                                let (kid, op_id) = visited[&elem];
                                let (kid, op_id) = self.duplicate_or_store_class(elem, kid, op_id, &mut visited, &rcs, false);
                                // Route the merge repointing through the duplicate
                                // home; merge_kernels repoints every visited entry
                                // of the merged kernel onto the destination. The
                                // class still owns this edge (consumed below), so
                                // recording its current home cannot trip the
                                // zero-rc invariant.
                                visited.insert(elem, (kid, op_id));
                                match keep_kid {
                                    Some(dst) if dst != kid => {
                                        self.merge_kernels(kid, dst, &mut visited);
                                    }
                                    None => keep_kid = Some(kid),
                                    _ => {}
                                }
                                op_ids.push(Some(visited[&elem].1));
                            }
                            let keep_kid = keep_kid.expect("stack: no materialized element");
                            for (&elem, &s) in ops.iter().zip(sym.iter()) {
                                if !s {
                                    self.consume(elem, keep_kid, &mut visited, &mut rcs);
                                }
                            }
                            let mut elts: Vec<OpId> = Vec::with_capacity(ops.len());
                            for (slot, (&elem, &s)) in op_ids.into_iter().zip(ops.iter().zip(sym.iter())) {
                                match slot {
                                    Some(op) => elts.push(op),
                                    None => {
                                        debug_assert!(s);
                                        *rcs.get_mut(&elem).unwrap() -= 1;
                                        elts.push(self.replay_shape_into_kernel(keep_kid, elem));
                                    }
                                }
                            }
                            let result_op = self.jit_kernels[keep_kid].kernel.stack(&elts);
                            self.push_outputs(keep_kid, cid, rcs[&cid]);
                            visited.insert(cid, (keep_kid, result_op));
                        }
                    }
                    Op::Unary { x, uop } => {
                        if !visited.contains_key(&x) {
                            // Scalar operand: the result is scalar and is
                            // replayed on demand; only the edge is consumed.
                            *rcs.get_mut(&x).unwrap() -= 1;
                        } else {
                            let (kid, op_id) = visited[&x];
                            self.consume(x, kid, &mut visited, &mut rcs);
                            let result_op = self.jit_kernels[kid].kernel.unary(op_id, uop);
                            self.push_outputs(kid, cid, rcs[&cid]);
                            visited.insert(cid, (kid, result_op));
                        }
                    }
                    Op::Cast { x, dtype } => {
                        if !visited.contains_key(&x) {
                            // Scalar operand: the result is scalar and is
                            // replayed on demand; only the edge is consumed.
                            *rcs.get_mut(&x).unwrap() -= 1;
                        } else {
                            let (kid, op_id) = visited[&x];
                            self.consume(x, kid, &mut visited, &mut rcs);
                            let result_op = self.jit_kernels[kid].kernel.cast(op_id, dtype);
                            self.push_outputs(kid, cid, rcs[&cid]);
                            visited.insert(cid, (kid, result_op));
                        }
                    }
                    Op::Bitcast { x, dtype } => {
                        if !visited.contains_key(&x) {
                            // Scalar operand: the result is scalar and is
                            // replayed on demand; only the edge is consumed.
                            *rcs.get_mut(&x).unwrap() -= 1;
                        } else {
                            let (kid, op_id) = visited[&x];
                            self.consume(x, kid, &mut visited, &mut rcs);
                            let result_op = self.jit_kernels[kid].kernel.bitcast(op_id, dtype);
                            self.push_outputs(kid, cid, rcs[&cid]);
                            visited.insert(cid, (kid, result_op));
                        }
                    }
                    Op::Binary { x, y, bop } => {
                        // NOTE: `Node::Binary` does NOT broadcast. Broadcasting is
                        // performed upstream by `Tensor::broadcast` / `Graph::push_binary_node`,
                        // so by the time a binary node reaches the kernelizer its
                        // two operands already have the same (broadcast-compatible)
                        // shape. The kernelizer must never attempt to broadcast here.
                        let x_missing = !visited.contains_key(&x);
                        let y_missing = !visited.contains_key(&y);
                        if x_missing && y_missing {
                            // Both operands scalar: the result is scalar and
                            // is replayed on demand; only the edges are
                            // consumed.
                            *rcs.get_mut(&x).unwrap() -= 1;
                            *rcs.get_mut(&y).unwrap() -= 1;
                        } else {
                            let (mut kid, mut op_id, mut kidy, mut op_idy);
                            if x_missing {
                                (kidy, op_idy) = visited[&y];
                                *rcs.get_mut(&x).unwrap() -= 1;
                                kid = kidy;
                                op_id = self.replay_shape_into_kernel(kidy, x);
                            } else if y_missing {
                                (kid, op_id) = visited[&x];
                                *rcs.get_mut(&y).unwrap() -= 1;
                                op_idy = self.replay_shape_into_kernel(kid, y);
                            } else {
                                (kid, op_id) = visited[&x];
                                (kidy, op_idy) = visited[&y];

                                if kid != kidy {
                                    // Two kernels whose inputs disagree on dynamism can
                                    // never merge: one kernel runs on ONE global work
                                    // grid, and a static grid length cannot drive a
                                    // dynamic computation (or vice versa). Materialize
                                    // the STATIC side; `add_store` returns a fresh load
                                    // kernel which becomes the merge destination, so the
                                    // result (whose broadcast shape is the dynamic one)
                                    // stays inside the dynamic kernel.
                                    // Kernel-level dynamism, straight from the kernel
                                    // IR: a kernel is dynamic if ANY param's shape has
                                    // an unresolved (zero) dim.
                                    match (
                                        self.jit_kernels[kid].kernel.shape(op_id).contains(&0),
                                        self.jit_kernels[kidy].kernel.shape(op_idy).contains(&0),
                                    ) {
                                        (false, true) => {
                                            (kid, op_id) = self.add_store(x, kid, op_id, &mut visited, &rcs);
                                        }
                                        (true, false) => {
                                            (kidy, op_idy) = self.add_store(y, kidy, op_idy, &mut visited, &rcs);
                                        }
                                        (_, _) => {
                                            // Both operands share the same dynamism, so they
                                            // must already be broadcast-compatible (broadcasting
                                            // is performed upstream by `Tensor::broadcast` /
                                            // `Graph::push_binary_node`); the kernelizer's
                                            // `Node::Binary` does NOT broadcast — except that
                                            // scalars broadcast implicitly in kernel IR.
                                            // Provably-equal rule (mirrors `Runtime::binary`):
                                            // per dim, the same resolved constant, or either
                                            // dim is -1 (symbolic — resolution failed, cannot
                                            // disprove), or either side is scalar (implicit
                                            // broadcast).
                                            let sx = self.jit_kernels[kid].kernel.shape(op_id);
                                            let sy = self.jit_kernels[kidy].kernel.shape(op_idy);
                                            let compatible = sx.is_empty()
                                                || sy.is_empty()
                                                || (sx.len() == sy.len()
                                                    && sx.iter().zip(sy.iter()).all(|(&a, &b)| a == b || a < 0 || b < 0));
                                            debug_assert!(
                                                compatible,
                                                "binary operands {sx:?} vs {sy:?} are not broadcast-compatible"
                                            );
                                        }
                                    }

                                    let kid_stores = self.jit_kernels[kid].kernel.contains_stores();
                                    let kidy_stores = self.jit_kernels[kidy].kernel.contains_stores();
                                    match (kid_stores, kidy_stores) {
                                        (true, true) => {
                                            (kid, op_id) = self.add_store(x, kid, op_id, &mut visited, &rcs);
                                            (kidy, _) = self.add_store(y, kidy, op_idy, &mut visited, &rcs);
                                        }
                                        (true, false) => (kid, op_id) = self.add_store(x, kid, op_id, &mut visited, &rcs),
                                        (false, true) => (kidy, _) = self.add_store(y, kidy, op_idy, &mut visited, &rcs),
                                        (false, false) => {}
                                    }

                                    // One reduce tree per kernel (tinygrad's
                                    // `recursive_group`: "max one reduceop per
                                    // kernel"). Two reduce kernels may merge only
                                    // when one of them is an arange chain — a
                                    // reduce over constants (tinygrad's
                                    // FUSE_ARANGE) — because that tree folds
                                    // into arithmetic and never reaches
                                    // `linearize` as a loop. Otherwise the merged
                                    // kernel would hold two independent loop
                                    // trees, which `linearize` cannot scope as
                                    // sibling regions.
                                    let arange = |k: &Kernel| {
                                        k.iter_unordered()
                                            .any(|(id, op)| matches!(op, Op::Reduce { .. }) && !k.is_preceded_by_reduce(id))
                                    };
                                    if self.jit_kernels[kid].kernel.is_reduce()
                                        && self.jit_kernels[kidy].kernel.is_reduce()
                                        && !arange(&self.jit_kernels[kid].kernel)
                                        && !arange(&self.jit_kernels[kidy].kernel)
                                    {
                                        (kidy, op_idy) = self.add_store(y, kidy, op_idy, &mut visited, &rcs);
                                    }

                                    // The reduce kernel must be the merge
                                    // DESTINATION (commit 7786c15): a reduce's
                                    // output grid is smaller than its input's,
                                    // so pulling plain compute ops into it is
                                    // safe, while merging a reduce into a plain
                                    // compute kernel corrupts the gws. If the
                                    // SOURCE kernel reduces and the destination
                                    // does not, swap the two slots so
                                    // `merge_kernels` below pulls the
                                    // non-reduce side into the reduce kernel.
                                    // Operand order is preserved: both op ids are
                                    // re-read from `visited` after the merge.
                                    if self.jit_kernels[kidy].kernel.is_reduce() && !self.jit_kernels[kid].kernel.is_reduce() {
                                        std::mem::swap(&mut kid, &mut kidy);
                                        std::mem::swap(&mut op_id, &mut op_idy);
                                    }

                                    self.merge_kernels(kidy, kid, &mut visited);
                                    (kid, op_idy) = visited[&y];
                                    op_id = visited[&x].1;
                                }
                            }

                            if !x_missing {
                                self.consume(x, kid, &mut visited, &mut rcs);
                            }
                            if !y_missing {
                                self.consume(y, kid, &mut visited, &mut rcs);
                            }
                            let result_op = self.jit_kernels[kid].kernel.binary(op_id, op_idy, bop);
                            self.push_outputs(kid, cid, rcs[&cid]);
                            visited.insert(cid, (kid, result_op));
                        }
                    }
                    Op::Reduce { x, rop, .. } => {
                        // Last axis is already trailing: single reduce, no permute.
                        let (kid, op_id) = match visited.get(&x) {
                            Some(&kv) => kv,
                            None => todo!("reduce_last of symbolic scalar operand {x:?}"),
                        };
                        // One reduce tree per kernel (tinygrad's `recursive_group`:
                        // "max one reduceop per kernel"). Two shapes continue the
                        // tree that is already here: a direct chain (the operand
                        // is the tree's own reduce result, as in the successive
                        // trailing-axis reduces of a multi-axis reduction), and an
                        // arange chain (a reduce over constants, tinygrad's
                        // FUSE_ARANGE, whose value the consumer folds back into
                        // arithmetic). Any other reduce is a second tree — two
                        // matmul reductions added together, or a reduce over
                        // another reduce's elementwise output as in softmax or a
                        // batchnorm's mean/variance pair — and is materialised so
                        // it starts its own kernel instead of nesting a sibling
                        // loop tree that `linearize` would have to scope as
                        // independent regions.
                        let direct = matches!(self.jit_kernels[kid].kernel.at(op_id), Op::Reduce { .. });
                        let arange = self.jit_kernels[kid].kernel.iter_unordered().any(|(id, op)| {
                            matches!(op, Op::Reduce { .. }) && !self.jit_kernels[kid].kernel.is_preceded_by_reduce(id)
                        });
                        let split = !direct && !arange && self.jit_kernels[kid].kernel.is_reduce();
                        let (kid, mut op_id) = self.duplicate_or_store_class(x, kid, op_id, &mut visited, &rcs, split);
                        let kernel = &mut self.jit_kernels[kid].kernel;
                        let dims = kernel.shape_ids(op_id);
                        debug_assert!(!dims.is_empty(), "reduce_last of scalar");
                        let reduce_axis = *dims.last().unwrap();
                        op_id = kernel.push_back(Op::Reduce { x: op_id, rop, reduce_axis });
                        self.consume(x, kid, &mut visited, &mut rcs);
                        self.push_outputs(kid, cid, rcs[&cid]);
                        visited.insert(cid, (kid, op_id));
                    }
                    Op::After { x, dep } => {
                        // dep (the assign) wrote the new value in-place into x's
                        // base leaf buffer; cid aliases that buffer. Consume dep
                        // and keep its store so extract sees the assign kernel as
                        // cid's producer (this also orders any reader of cid after
                        // the in-place write).
                        let (dep_kid, _) = match visited.get(&dep) {
                            Some(&kv) => kv,
                            None => todo!("After with symbolic dep {dep:?}"),
                        };
                        self.consume(dep, dep_kid, &mut visited, &mut rcs);

                        // Structurally the After consumes x; the assign kernel now
                        // owns the in-place store, so x's output slot is dropped.
                        let (kid, _) = match visited.get(&x) {
                            Some(&kv) => kv,
                            None => todo!("After with symbolic x {x:?}"),
                        };
                        self.consume(x, kid, &mut visited, &mut rcs);
                        if self.jit_kernels[kid].outputs.is_empty() && self.jit_kernels[kid].stores.is_empty() {
                            self.jit_kernels.remove(kid);
                        }

                        // Re-expose the post-assign buffer via a fresh load kernel
                        // instead of aliasing x's op into dep's kernel (which
                        // breaks across chained Afters).
                        self.jit_kernels[dep_kid].stores.retain(|&z| z != x);
                        self.jit_kernels[dep_kid].stores.push(cid);
                        let (new_kid, new_op) = self.new_load_kernel(cid, rcs[&cid]);
                        visited.insert(cid, (new_kid, new_op));
                    }
                    Op::Store { dst, src, .. } => {
                        let (kid, src_op) = match visited.get(&src) {
                            Some(&kv) => kv,
                            None => todo!("assign with symbolic src {src:?}"),
                        };
                        let (dst_kid, dst_op) = match visited.get(&dst) {
                            Some(&kv) => kv,
                            None => todo!("assign with symbolic dst {dst:?}"),
                        };

                        // An assign whose src reads the destination buffer fuses
                        // into the SAME kernel: `p = p - lr*g` is one elementwise
                        // pass in every framework, and splitting it costs an extra
                        // launch plus a full temp buffer per parameter. The store
                        // writes through a `GlobalMut` alias of the buffer the
                        // kernel already loads (two params, one buffer — the same
                        // shape as the eager bare-Leaf assign path).
                        //
                        // Only sound while every use of the dst value in this
                        // kernel keeps the element index: the write of element i
                        // must not clobber a read of element j. Unary/Binary/Cast/
                        // Bitcast/Select map index-for-index; a movement, expand or
                        // reduce on the dst chain does not, so those stay rejected
                        // (`todo!`) until the WAR split exists.

                        // Value op standing in for the assign's own class for
                        // later consumers: the stored value in the fused path,
                        // the last replayed dst op otherwise (unchanged). Both
                        // branches below assign it before either read.
                        let value_op;
                        if kid == dst_kid {
                            assert!(
                                self.jit_kernels[kid].stores.is_empty(),
                                "assign: fused self-update kernel {kid:?} already stores"
                            );
                            let (dtype, shape, id) = match self.jit_kernels[kid].kernel.ops[dst_op].op {
                                Op::Param { dtype, kind: ParamKind::Global, shape, id, .. } => (dtype, shape, id),
                                ref op => {
                                    todo!("assign: fused self-update needs dst to be a plain buffer load, got {op:?}")
                                }
                            };
                            // Every op reachable from dst must be index-preserving.
                            // The kernel is SSA in order, so one forward pass
                            // closes over transitive uses.
                            let mut derived: Vec<OpId> = vec![dst_op];
                            let mut p = self.jit_kernels[kid].kernel.head;
                            while !p.is_null() {
                                let uses_dst = self.jit_kernels[kid].kernel.ops[p].op.parameters().any(|q| derived.contains(&q));
                                if uses_dst {
                                    match self.jit_kernels[kid].kernel.ops[p].op {
                                        Op::Unary { .. }
                                        | Op::Binary { .. }
                                        | Op::Cast { .. }
                                        | Op::Bitcast { .. }
                                        | Op::Select { .. } => derived.push(p),
                                        ref op => todo!("assign: in-place self-update through {op:?} reads a different element"),
                                    }
                                }
                                p = self.jit_kernels[kid].kernel.next_op(p);
                            }
                            let mut_param = self.jit_kernels[kid].kernel.push_back(Op::Param {
                                dtype,
                                kind: ParamKind::GlobalMut,
                                shape,
                                id,
                                bounds: 0,
                            });
                            self.jit_kernels[kid].kernel.push_back(Op::Store {
                                dst: mut_param,
                                dst_idx: OpId::NULL,
                                src: src_op,
                            });
                            self.jit_kernels[kid].stores.push(dst);
                            value_op = src_op;
                        } else {
                            // The destination's address lives in `dst_kid`, but only
                            // as the backward slice of `dst_op`: a movement chain
                            // over one buffer param plus the scalar arithmetic that
                            // feeds its shape/index operands. The kernel around that
                            // slice may carry other classes' work and its own stores
                            // (a merged compute kernel), and none of it names the
                            // address being written — so the store depends on the
                            // slice, never on the kernel's contents.
                            let dst_kernel = self.jit_kernels[dst_kid].kernel.clone();
                            let dst_loads = self.jit_kernels[dst_kid].loads.clone();
                            let is_var_class =
                                |g: &Self, c: OpId| matches!(&g.ops[c].op, Op::Param { kind: ParamKind::Variable, .. });

                            // Backtrace to dst's base param: the op the store writes
                            // through, whatever else the slice computes around it.
                            let mut dst_param = dst_op;
                            for _ in 0..100 {
                                match dst_kernel.ops[dst_param].op {
                                    Op::Reshape { x, .. }
                                    | Op::Expand { x, .. }
                                    | Op::Permute { x, .. }
                                    | Op::Flip { x, .. }
                                    | Op::Pad { x, .. }
                                    | Op::Narrow { x, .. } => dst_param = x,
                                    Op::Storage { .. } => break,
                                    _ => {}
                                }
                            }

                            // The slice: every op `dst_op` transitively depends on.
                            let mut slice: Set<OpId> = Set::default();
                            let mut pending = vec![dst_op];
                            while let Some(op_id) = pending.pop() {
                                if !slice.insert(op_id) {
                                    continue;
                                }
                                pending.extend(dst_kernel.ops[op_id].op.parameters().filter(|p| !p.is_null()));
                            }

                            // `loads` is positionally aligned with the kernel's
                            // params, so the base buffer is the load at dst_param's
                            // ordinal. Every other param the view depends on is a
                            // scalar dim variable.
                            let mut ordinal = 0usize;
                            let mut base_ordinal = None;
                            let mut q = dst_kernel.head;
                            while !q.is_null() {
                                if matches!(dst_kernel.ops[q].op, Op::Param { .. }) {
                                    if q == dst_param {
                                        base_ordinal = Some(ordinal);
                                    }
                                    ordinal += 1;
                                }
                                q = dst_kernel.next_op(q);
                            }
                            let base_ordinal = base_ordinal
                                .unwrap_or_else(|| todo!("assign: dst op {dst_op:?} is not a view over a buffer param"));
                            let dst_leaf = dst_loads[base_ordinal];
                            assert!(
                                !self.jit_kernels[kid].loads.contains(&dst_leaf),
                                "assign: src kernel loads dst tensor, not allowed to avoid data races"
                            );
                            // The assign's dst is normally consumed only by the
                            // assign itself. An After node re-exposes the post-assign
                            // version of dst, so each `After { x: dst, .. }` is a
                            // legitimate extra consumer.
                            let n_after_dst: usize = order
                                .iter()
                                .map(|&c| {
                                    self.graph_class_nodes(self.graph_id, c)
                                        .filter(|&nid| matches!(&self.ops[nid].op, Op::After { x, .. } if *x == dst))
                                        .count()
                                })
                                .sum();
                            let expected_rcs = 1 + n_after_dst + outputs.contains(&dst) as usize;
                            assert_eq!(
                                rcs[&dst], expected_rcs as u32,
                                "assign: dst class {dst:?} must be consumed only by the assign and its After(s) \
                             (rcs={}, expected {expected_rcs})",
                                rcs[&dst]
                            );

                            // Replay the slice into src's kernel. The replayed base
                            // param becomes the mutable (GlobalMut) store target; the
                            // last replayed move yields dst's final position. Every
                            // replayed param keeps its load class, aligned in param
                            // order (positional args law).
                            let mut op_map: Map<OpId, OpId> = Map::default();
                            // NULL maps to itself: shape operands of scalar
                            // movement ops (Reshape/Expand to scalar) pass
                            // through instead of panicking on lookup.
                            op_map.insert(OpId::NULL, OpId::NULL);
                            let mut new_def_loads: Vec<OpId> = Vec::new();
                            let mut ordinal = 0usize;
                            let mut op_id = dst_kernel.head;
                            while !op_id.is_null() {
                                let is_param = matches!(dst_kernel.ops[op_id].op, Op::Param { .. });
                                let this_ordinal = ordinal;
                                if is_param {
                                    ordinal += 1;
                                }
                                if !slice.contains(&op_id) {
                                    op_id = dst_kernel.next_op(op_id);
                                    continue;
                                }
                                match dst_kernel.ops[op_id].op {
                                    Op::Const(value) => {
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Const(value));
                                        op_map.insert(op_id, id);
                                    }
                                    Op::Param { dtype, mut kind, shape, id, bounds } => {
                                        if op_id == dst_param {
                                            kind = ParamKind::GlobalMut;
                                        }
                                        assert!(
                                            matches!(kind, ParamKind::GlobalMut | ParamKind::Variable),
                                            "assign: unexpected param kind {kind:?} in dst movement kernel"
                                        );
                                        // Only the params this slice replays feed the
                                        // store's address, and each must be a scalar dim
                                        // variable. The kernel's other params belong to
                                        // classes that never name the address written (a
                                        // merged compute kernel), so they are not the
                                        // assign's concern.
                                        if op_id != dst_param {
                                            assert!(
                                                is_var_class(self, dst_loads[this_ordinal]),
                                                "assign: dst slice param {op_id:?} load class {:?} is neither the base buffer nor a dim variable",
                                                dst_loads[this_ordinal]
                                            );
                                        }
                                        // The shape descriptor is an OpId into the
                                        // dst kernel; ops are re-pushed into the
                                        // merged kernel with new IDs, so it must be
                                        // remapped like the movement refs (the shape
                                        // stack ops precede the param in head
                                        // order, so the mapping always exists).
                                        // Occupied ids already identify the source
                                        // variable (graph cons_id + 1), so preserve
                                        // them: shifting again would collide with
                                        // another variable's id in the merged kernel.
                                        let shape = if shape.is_null() { shape } else { op_map[&shape] };
                                        let id =
                                            self.jit_kernels[kid].kernel.push_back(Op::Param { dtype, kind, shape, id, bounds });
                                        // Assign turns dst's base from a load into a
                                        // PURE STORE: it must NOT register in loads —
                                        // its buffer slot comes via `stores` instead.
                                        if kind == ParamKind::Variable {
                                            new_def_loads.push(dst_loads[this_ordinal]);
                                        }
                                        op_map.insert(op_id, id);
                                    }
                                    Op::Reshape { x, shape } => {
                                        let x = op_map.get(&x).copied().unwrap_or(op_map[&dst_param]);
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Reshape { x, shape: op_map[&shape] });
                                        op_map.insert(op_id, id);
                                    }
                                    Op::Expand { x, shape } => {
                                        let x = op_map.get(&x).copied().unwrap_or(op_map[&dst_param]);
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Expand { x, shape: op_map[&shape] });
                                        op_map.insert(op_id, id);
                                    }
                                    Op::Permute { x, ref axes } => {
                                        let x = op_map.get(&x).copied().unwrap_or(op_map[&dst_param]);
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Permute { x, axes: axes.clone() });
                                        op_map.insert(op_id, id);
                                    }
                                    Op::Flip { x, ref axes } => {
                                        let x = op_map.get(&x).copied().unwrap_or(op_map[&dst_param]);
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Flip { x, axes: axes.clone() });
                                        op_map.insert(op_id, id);
                                    }
                                    Op::Pad { x, axis, lp, len } => {
                                        let x = op_map.get(&x).copied().unwrap_or(op_map[&dst_param]);
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Pad {
                                            x,
                                            axis,
                                            lp: op_map[&lp],
                                            len: op_map[&len],
                                        });
                                        op_map.insert(op_id, id);
                                    }
                                    Op::Narrow { x, axis, start, len } => {
                                        let x = op_map.get(&x).copied().unwrap_or(op_map[&dst_param]);
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Narrow {
                                            x,
                                            axis,
                                            start: op_map[&start],
                                            len: op_map[&len],
                                        });
                                        op_map.insert(op_id, id);
                                    }
                                    Op::Stack { ref ops } => {
                                        let mapped: Box<[OpId]> = ops.iter().map(|&o| op_map[&o]).collect();
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Stack { ops: mapped });
                                        op_map.insert(op_id, id);
                                    }
                                    // Scalar arithmetic in the slice computes *where*
                                    // the store lands (a dynamic narrow's start/length,
                                    // a padded region's bounds), not what it stores.
                                    // Replaying it keeps the address exact; only the
                                    // scalar value ops are allowed, a value op on a
                                    // tensor shape would be a different element.
                                    Op::Unary { x, uop } => {
                                        assert!(
                                            dst_kernel.shape(op_id).is_empty(),
                                            "assign: dst view has non-scalar Unary {uop:?}"
                                        );
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Unary { x: op_map[&x], uop });
                                        op_map.insert(op_id, id);
                                    }
                                    Op::Binary { x, y, bop } => {
                                        assert!(
                                            dst_kernel.shape(op_id).is_empty(),
                                            "assign: dst view has non-scalar Binary {bop:?}"
                                        );
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Binary {
                                            x: op_map[&x],
                                            y: op_map[&y],
                                            bop,
                                        });
                                        op_map.insert(op_id, id);
                                    }
                                    Op::Cast { x, dtype } => {
                                        assert!(
                                            dst_kernel.shape(op_id).is_empty(),
                                            "assign: dst view has non-scalar Cast {dtype:?}"
                                        );
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Cast { x: op_map[&x], dtype });
                                        op_map.insert(op_id, id);
                                    }
                                    Op::Bitcast { x, dtype } => {
                                        assert!(
                                            dst_kernel.shape(op_id).is_empty(),
                                            "assign: dst view has non-scalar Bitcast {dtype:?}"
                                        );
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Bitcast { x: op_map[&x], dtype });
                                        op_map.insert(op_id, id);
                                    }
                                    Op::Select { cond, if_true, if_false } => {
                                        assert!(dst_kernel.shape(op_id).is_empty(), "assign: dst view has non-scalar Select");
                                        let id = self.jit_kernels[kid].kernel.push_back(Op::Select {
                                            cond: op_map[&cond],
                                            if_true: op_map[&if_true],
                                            if_false: op_map[&if_false],
                                        });
                                        op_map.insert(op_id, id);
                                    }
                                    _ => {
                                        unreachable!("assign: dst view depends on non-address op {:?}", dst_kernel.ops[op_id].op)
                                    }
                                }
                                op_id = dst_kernel.next_op(op_id);
                            }
                            value_op = op_id;

                            // Drop the destination's kernel only when it is exactly
                            // the view replayed above: then `dst` is dead (the store
                            // consumed it), nothing else lives there, and the classes
                            // bound to it move with the replay. A kernel that also
                            // carries other classes' work or stores of its own stays —
                            // the store never depended on it, and removing it would
                            // take live work down with it.
                            let mut kernel_ops = 0usize;
                            let mut q = dst_kernel.head;
                            while !q.is_null() {
                                kernel_ops += 1;
                                q = dst_kernel.next_op(q);
                            }
                            let only_dst_outputs = self.jit_kernels[dst_kid].outputs.iter().all(|&c| c == dst);
                            if slice.len() == kernel_ops && only_dst_outputs && self.jit_kernels[dst_kid].stores.is_empty() {
                                // Classes still living in the removed dst kernel (e.g.
                                // shape consts merged into the movement chain) move to
                                // the replayed kernel: remap visited and carry their
                                // outstanding output entries over, keeping rc balanced.
                                let removed = unsafe { self.jit_kernels.remove_and_return(dst_kid) };
                                debug_assert!(removed.stores.is_empty());
                                for (&vclass, (vkid, vop)) in visited.iter_mut() {
                                    if *vkid == dst_kid && vclass != dst {
                                        let Some(&new_op) = op_map.get(vop) else {
                                            todo!(
                                                "assign: class {vclass:?} lives in dst view kernel {dst_kid:?} but was not replayed"
                                            )
                                        };
                                        let count = removed.outputs.iter().filter(|&&c| c == vclass).count() as u32;
                                        self.jit_kernels[kid].outputs.extend(std::iter::repeat_n(vclass, count as usize));
                                        *vkid = kid;
                                        *vop = new_op;
                                    }
                                }
                            } else {
                                // The dst kernel keeps its own work; only the
                                // pre-assign view output is gone.
                                self.jit_kernels[dst_kid].outputs.retain(|&c| c != dst);
                                assert!(
                                    !self.jit_kernels[dst_kid].outputs.is_empty() || !self.jit_kernels[dst_kid].stores.is_empty(),
                                    "assign: dst kernel {dst_kid:?} holds no work besides the dst view, but was not removable"
                                );
                            }

                            let dst_op = op_map.get(&dst_op).copied().unwrap_or(op_map[&dst_param]);
                            self.jit_kernels[kid].kernel.push_back(Op::Store { dst: dst_op, dst_idx: OpId::NULL, src: src_op });
                            self.jit_kernels[kid].stores.push(dst_leaf);
                            // Register every replayed param's load class in param
                            // order (variables and the GlobalMut base buffer alike)
                            // — positional args law.
                            self.jit_kernels[kid].loads.extend(new_def_loads);
                        }

                        self.consume(src, kid, &mut visited, &mut rcs);
                        // The store consumes dst once. When dst lives in this
                        // kernel (fused self-update) one output entry must go too,
                        // or the kernel's output count and rcs diverge.
                        remove_first_output(&mut self.jit_kernels, kid, dst);
                        *rcs.get_mut(&dst).unwrap() -= 1;
                        if rcs[&dst] > 0 {
                            let (new_kid, new_op) = self.new_load_kernel(dst, rcs[&dst]);
                            // Fused self-update: the remaining consumers (Afters)
                            // now read through this fresh loader, so dst's leftover
                            // output slots in the storing kernel move with them —
                            // left behind, they would outlive rcs and trip the
                            // output/rcs invariant.
                            self.jit_kernels[kid].outputs.retain(|&c| c != dst);
                            visited.insert(dst, (new_kid, new_op));
                        } else {
                            visited.remove(&dst);
                        }

                        // `src`'s remaining output slots are already registered
                        // in `kid` (its producer pushed one per consumer edge,
                        // and `consume` above removed the store's own). Pushing
                        // them again here would leave more output entries than
                        // `rcs[src]` and break invariant 1.
                        if rcs[&src] > 0 {
                            visited.insert(src, (kid, value_op));
                        }

                        self.push_outputs(kid, cid, rcs[&cid]);
                        if rcs[&cid] > 0 {
                            visited.insert(cid, (kid, value_op));
                        }

                        /*println!("\ncid={cid:?} src={src:?} dst={dst:?}, n_kernels={:?}", self.jit_kernels.len());
                        println!("outputs={:?}", self.jit_kernels[kid].outputs);
                        println!("loads={:?}", self.jit_kernels[kid].loads);
                        println!("stores={:?}", self.jit_kernels[kid].stores);
                        self.jit_kernels[kid].kernel.debug();*/
                    }
                    Op::Expand { x, shape } => {
                        // Dtypes are fully static: every dim of the result
                        // must be integer-typed.
                        if cfg!(debug_assertions) {
                            for dim in self.class_shape(cid) {
                                let dt = self.class_dtype(dim);
                                debug_assert!(dt.is_int(), "Expand {cid:?} has non-integer dim dtype {dt:?}");
                            }
                        }
                        let (kid, op_id) = if !visited.contains_key(&x) {
                            // Scalar x: fresh kernel, replay the expression
                            // into it and apply the movement on the replayed op.
                            *rcs.get_mut(&x).unwrap() -= 1;
                            let kid = self.jit_kernels.push(JitKernelData {
                                kernel: Kernel::new(Dev::Auto),
                                outputs: Vec::new(),
                                loads: Vec::new(),
                                stores: Vec::new(),
                            });
                            let op = self.replay_shape_into_kernel(kid, x);
                            (kid, op)
                        } else {
                            let (mut kid, mut op_id) = visited[&x];
                            // The expanded operand is the consumer's reduce
                            // axis, so a pointwise producer is evaluated once
                            // per reduction step — inline it instead of paying
                            // a launch and a global round-trip. A producer that
                            // already contains a `Reduce` is still
                            // materialised: two reduces in one kernel share one
                            // storage-register accumulator, and the second one
                            // would recompute the first inside its own loop.
                            let force_store = self.jit_kernels[kid].kernel.is_preceded_by_reduce(op_id);
                            (kid, op_id) = self.duplicate_or_store_class(x, kid, op_id, &mut visited, &rcs, force_store);
                            self.consume(x, kid, &mut visited, &mut rcs);
                            (kid, op_id)
                        };
                        // The shape descriptor is pure metadata — replay its
                        // symbolic expression directly into this kernel.
                        let sop = self.replay_shape_into_kernel(kid, shape);
                        // Null shape was never counted (see the rc walk):
                        // nothing to decrement.
                        if !shape.is_null() {
                            *rcs.get_mut(&shape).unwrap() -= 1;
                        }
                        let result_op = self.jit_kernels[kid].kernel.push_back(Op::Expand { x: op_id, shape: sop });
                        self.push_outputs(kid, cid, *rcs.get(&cid).unwrap());
                        visited.insert(cid, (kid, result_op));
                    }
                    Op::Permute { x, ref axes } => {
                        let axes = axes.clone();
                        let (kid, op_id) = if !visited.contains_key(&x) {
                            // Scalar x: fresh kernel, replay the expression
                            // into it and apply the movement on the replayed op.
                            *rcs.get_mut(&x).unwrap() -= 1;
                            let kid = self.jit_kernels.push(JitKernelData {
                                kernel: Kernel::new(Dev::Auto),
                                outputs: Vec::new(),
                                loads: Vec::new(),
                                stores: Vec::new(),
                            });
                            let op = self.replay_shape_into_kernel(kid, x);
                            (kid, op)
                        } else {
                            let (mut kid, mut op_id) = visited[&x];
                            let force_store = false;
                            (kid, op_id) = self.duplicate_or_store_class(x, kid, op_id, &mut visited, &rcs, force_store);
                            self.consume(x, kid, &mut visited, &mut rcs);
                            (kid, op_id)
                        };
                        let result_op = self.jit_kernels[kid].kernel.push_back(Op::Permute { x: op_id, axes });
                        self.push_outputs(kid, cid, *rcs.get(&cid).unwrap());
                        visited.insert(cid, (kid, result_op));
                    }
                    Op::Reshape { x, shape } => {
                        // Dtypes are fully static: every dim of the result
                        // must be integer-typed.
                        if cfg!(debug_assertions) {
                            for dim in self.class_shape(cid) {
                                let dt = self.class_dtype(dim);
                                debug_assert!(dt.is_int(), "Reshape {cid:?} has non-integer dim dtype {dt:?}");
                            }
                        }
                        let (kid, op_id) = if !visited.contains_key(&x) {
                            // Scalar x: fresh kernel, replay the expression
                            // into it and apply the movement on the replayed op.
                            *rcs.get_mut(&x).unwrap() -= 1;
                            let kid = self.jit_kernels.push(JitKernelData {
                                kernel: Kernel::new(Dev::Auto),
                                outputs: Vec::new(),
                                loads: Vec::new(),
                                stores: Vec::new(),
                            });
                            let op = self.replay_shape_into_kernel(kid, x);
                            (kid, op)
                        } else {
                            let (mut kid, mut op_id) = visited[&x];
                            let force_store = false;
                            (kid, op_id) = self.duplicate_or_store_class(x, kid, op_id, &mut visited, &rcs, force_store);
                            self.consume(x, kid, &mut visited, &mut rcs);
                            (kid, op_id)
                        };
                        // The shape descriptor is pure metadata — replay its
                        // symbolic expression directly into this kernel.
                        let sop = self.replay_shape_into_kernel(kid, shape);
                        // Null shape was never counted (see the rc walk):
                        // nothing to decrement.
                        if !shape.is_null() {
                            *rcs.get_mut(&shape).unwrap() -= 1;
                        }
                        let result_op = self.jit_kernels[kid].kernel.push_back(Op::Reshape { x: op_id, shape: sop });
                        self.push_outputs(kid, cid, *rcs.get(&cid).unwrap());
                        visited.insert(cid, (kid, result_op));
                    }
                    Op::Pad { x, axis, lp, len } => {
                        let (kid, op_id) = if !visited.contains_key(&x) {
                            // Scalar x: fresh kernel, replay the expression
                            // into it and apply the movement on the replayed op.
                            *rcs.get_mut(&x).unwrap() -= 1;
                            let kid = self.jit_kernels.push(JitKernelData {
                                kernel: Kernel::new(Dev::Auto),
                                outputs: Vec::new(),
                                loads: Vec::new(),
                                stores: Vec::new(),
                            });
                            let op = self.replay_shape_into_kernel(kid, x);
                            (kid, op)
                        } else {
                            let (mut kid, mut op_id) = visited[&x];
                            let force_store = false;
                            (kid, op_id) = self.duplicate_or_store_class(x, kid, op_id, &mut visited, &rcs, force_store);
                            self.consume(x, kid, &mut visited, &mut rcs);
                            (kid, op_id)
                        };
                        // Bounds are pure metadata — replay their symbolic
                        // expressions directly into this kernel.
                        let lp_op = self.replay_shape_into_kernel(kid, lp);
                        let len_op = self.replay_shape_into_kernel(kid, len);
                        *rcs.get_mut(&lp).unwrap() -= 1;
                        *rcs.get_mut(&len).unwrap() -= 1;
                        let result_op =
                            self.jit_kernels[kid].kernel.push_back(Op::Pad { x: op_id, axis, lp: lp_op, len: len_op });
                        self.push_outputs(kid, cid, *rcs.get(&cid).unwrap());
                        visited.insert(cid, (kid, result_op));
                    }
                    Op::Narrow { x, axis, start, len } => {
                        let (kid, op_id) = if !visited.contains_key(&x) {
                            // Scalar x: fresh kernel, replay the expression
                            // into it and apply the movement on the replayed op.
                            *rcs.get_mut(&x).unwrap() -= 1;
                            let kid = self.jit_kernels.push(JitKernelData {
                                kernel: Kernel::new(Dev::Auto),
                                outputs: Vec::new(),
                                loads: Vec::new(),
                                stores: Vec::new(),
                            });
                            let op = self.replay_shape_into_kernel(kid, x);
                            (kid, op)
                        } else {
                            let (mut kid, mut op_id) = visited[&x];
                            let force_store = false;
                            (kid, op_id) = self.duplicate_or_store_class(x, kid, op_id, &mut visited, &rcs, force_store);
                            self.consume(x, kid, &mut visited, &mut rcs);
                            (kid, op_id)
                        };
                        // Bounds are pure metadata — replay their symbolic
                        // expressions directly into this kernel.
                        let start_op = self.replay_shape_into_kernel(kid, start);
                        let len_op = self.replay_shape_into_kernel(kid, len);
                        *rcs.get_mut(&start).unwrap() -= 1;
                        *rcs.get_mut(&len).unwrap() -= 1;
                        // Eager parity: `runtime::narrow` requires the input to
                        // sit alone in a store-free kernel before the bound
                        // kernels merge ("input into narrow must have empty
                        // outputs"). `duplicate_or_store_class` + `consume`
                        // guarantee exactly that here.
                        debug_assert!(
                            self.jit_kernels[kid].outputs.is_empty(),
                            "narrow: input kernel must have empty outputs before the narrow merges (eager parity)"
                        );
                        let result_op =
                            self.jit_kernels[kid].kernel.push_back(Op::Narrow { x: op_id, axis, start: start_op, len: len_op });
                        self.push_outputs(kid, cid, *rcs.get(&cid).unwrap());
                        visited.insert(cid, (kid, result_op));
                    }
                    Op::Flip { x, ref axes } => {
                        let axes = axes.clone();
                        let (kid, op_id) = if !visited.contains_key(&x) {
                            // Scalar x: fresh kernel, replay the expression
                            // into it and apply the movement on the replayed op.
                            *rcs.get_mut(&x).unwrap() -= 1;
                            let kid = self.jit_kernels.push(JitKernelData {
                                kernel: Kernel::new(Dev::Auto),
                                outputs: Vec::new(),
                                loads: Vec::new(),
                                stores: Vec::new(),
                            });
                            let op = self.replay_shape_into_kernel(kid, x);
                            (kid, op)
                        } else {
                            let (mut kid, mut op_id) = visited[&x];
                            let force_store = false;
                            (kid, op_id) = self.duplicate_or_store_class(x, kid, op_id, &mut visited, &rcs, force_store);
                            self.consume(x, kid, &mut visited, &mut rcs);
                            (kid, op_id)
                        };
                        let result_op = self.jit_kernels[kid].kernel.push_back(Op::Flip { x: op_id, axes });
                        self.push_outputs(kid, cid, *rcs.get(&cid).unwrap());
                        visited.insert(cid, (kid, result_op));
                    }
                    Op::ToDevice { x, .. } => {
                        let (kid, op_id) = match visited.get(&x) {
                            Some(&kv) => kv,
                            None => todo!("ToDevice of symbolic scalar {x:?}"),
                        };
                        self.consume(x, kid, &mut visited, &mut rcs);
                        let (kid, op_id) = self.add_store(x, kid, op_id, &mut visited, &rcs);
                        visited.insert(cid, (kid, op_id));
                    }
                    Op::Contiguous { x } => {
                        let (kid, op_id) = match visited.get(&x) {
                            Some(&kv) => kv,
                            None => todo!("Contiguous of symbolic scalar {x:?}"),
                        };
                        self.consume(x, kid, &mut visited, &mut rcs);
                        // Cast-shim semantics (mirrors eager runtime::contiguous):
                        // a same-dtype Cast (value identity) becomes the stored
                        // class's own op, so `cid` gets a distinct op and its own
                        // backing buffer instead of aliasing x's load op.
                        let dtype = self.class_dtype(cid);
                        let cast_op = self.jit_kernels[kid].kernel.cast(op_id, dtype);
                        let rc = rcs.get(&cid).copied().unwrap_or_else(|| panic!("contiguous: class {cid:?} has no rc entry"));
                        self.jit_kernels[kid].outputs.extend(std::iter::repeat_n(cid, rc as usize));
                        let (kid, op_id) = self.add_store(cid, kid, cast_op, &mut visited, &rcs);
                        visited.insert(cid, (kid, op_id));
                    }
                    Op::Detach { x } => {
                        // Pure alias, no new op and no store: `cid` names
                        // `x`'s kernel op. The detach edge consumes `x` once
                        // (per-edge accounting, like every other arm); `cid`
                        // gets its own output slots so downstream consumes
                        // and final stores track the detached class, while
                        // value identity means both classes read the same op.
                        let (kid, op_id) = match visited.get(&x) {
                            Some(&kv) => kv,
                            None => todo!("Detach of symbolic scalar {x:?}"),
                        };
                        self.consume(x, kid, &mut visited, &mut rcs);
                        let rc = rcs.get(&cid).copied().unwrap_or_else(|| panic!("detach: class {cid:?} has no rc entry"));
                        self.push_outputs(kid, cid, rc);
                        visited.insert(cid, (kid, op_id));
                    }
                    Op::Program { .. } => {}
                    // Lowered by `lower_custom_kernels` before kernelize runs:
                    // the `Node::Kernel` twin carries the producer edge, and the
                    // Custom class is always a region input (its output class is
                    // an active kernel output), so it is loaded, never fused.
                    Op::Kernel { .. } => {}
                    // Select fusion mirrors Binary three ways. Like Binary,
                    // broadcasting is performed upstream (`Tensor::select`),
                    // so by the time a select node reaches the kernelizer
                    // its operands are already broadcast-compatible; the
                    // kernelizer never broadcasts here — scalars replay
                    // implicitly in kernel IR.
                    Op::Select { cond, if_true, if_false } => {
                        let c_missing = !visited.contains_key(&cond);
                        let t_missing = !visited.contains_key(&if_true);
                        let f_missing = !visited.contains_key(&if_false);
                        if c_missing && t_missing && f_missing {
                            // All operands scalar: the result is scalar and
                            // is replayed on demand; only the edges are
                            // consumed.
                            *rcs.get_mut(&cond).unwrap() -= 1;
                            *rcs.get_mut(&if_true).unwrap() -= 1;
                            *rcs.get_mut(&if_false).unwrap() -= 1;
                        } else {
                            // Present operands in cond, if_true, if_false
                            // order; the first owns the destination kernel
                            // (Binary's first-operand-wins for x).
                            let present: Vec<OpId> =
                                [cond, if_true, if_false].into_iter().filter(|c| visited.contains_key(c)).collect();
                            let owner = present[0];
                            let mut kid = visited[&owner].0;
                            // Merge every other present operand's kernel
                            // into the destination, one pair at a time, with
                            // Binary's rules verbatim (dynamism, stores,
                            // reduce-wins-destination).
                            for &scid in present[1..].iter() {
                                let (mut skid, mut sop) = visited[&scid];
                                if skid == kid {
                                    continue;
                                }
                                let mut dop = visited[&owner].1;
                                // Same dynamism rule as Binary: a static grid
                                // length cannot drive a dynamic computation
                                // (or vice versa) — materialize the static
                                // side; `add_store` returns a fresh load
                                // kernel which becomes the merge destination.
                                match (
                                    self.jit_kernels[kid].kernel.shape(dop).contains(&0),
                                    self.jit_kernels[skid].kernel.shape(sop).contains(&0),
                                ) {
                                    (false, true) => {
                                        (kid, dop) = self.add_store(owner, kid, dop, &mut visited, &rcs);
                                    }
                                    (true, false) => {
                                        (skid, sop) = self.add_store(scid, skid, sop, &mut visited, &rcs);
                                    }
                                    (_, _) => {
                                        // Same dynamism: operands must already
                                        // be broadcast-compatible (upstream
                                        // `Tensor::select`); scalars broadcast
                                        // implicitly in kernel IR.
                                        // Provably-equal rule (mirrors
                                        // `Runtime::binary` and the Binary
                                        // arm): per dim, the same resolved
                                        // constant, or either dim is -1
                                        // (symbolic), or either side scalar.
                                        let sx = self.jit_kernels[kid].kernel.shape(dop);
                                        let sy = self.jit_kernels[skid].kernel.shape(sop);
                                        let compatible = sx.is_empty()
                                            || sy.is_empty()
                                            || (sx.len() == sy.len()
                                                && sx.iter().zip(sy.iter()).all(|(&a, &b)| a == b || a < 0 || b < 0));
                                        debug_assert!(
                                            compatible,
                                            "select operands {sx:?} vs {sy:?} are not broadcast-compatible"
                                        );
                                    }
                                }

                                let kid_stores = self.jit_kernels[kid].kernel.contains_stores();
                                let skid_stores = self.jit_kernels[skid].kernel.contains_stores();
                                match (kid_stores, skid_stores) {
                                    (true, true) => {
                                        (kid, dop) = self.add_store(owner, kid, dop, &mut visited, &rcs);
                                        (skid, _) = self.add_store(scid, skid, sop, &mut visited, &rcs);
                                    }
                                    (true, false) => (kid, dop) = self.add_store(owner, kid, dop, &mut visited, &rcs),
                                    (false, true) => (skid, _) = self.add_store(scid, skid, sop, &mut visited, &rcs),
                                    (false, false) => {}
                                }

                                // Same reduce rules as Binary (commit 7786c15
                                // and the one-tree-per-kernel rule): two reduce
                                // kernels may merge only when one of them is an
                                // arange chain, whose tree folds into arithmetic.
                                // Otherwise materialise one side; then the reduce
                                // kernel must be the merge destination — pulling
                                // plain compute ops into it is safe, the reverse
                                // corrupts the gws.
                                let arange = |k: &Kernel| {
                                    k.iter_unordered()
                                        .any(|(id, op)| matches!(op, Op::Reduce { .. }) && !k.is_preceded_by_reduce(id))
                                };
                                if self.jit_kernels[kid].kernel.is_reduce()
                                    && self.jit_kernels[skid].kernel.is_reduce()
                                    && !arange(&self.jit_kernels[kid].kernel)
                                    && !arange(&self.jit_kernels[skid].kernel)
                                {
                                    (skid, _) = self.add_store(scid, skid, sop, &mut visited, &rcs);
                                }
                                if self.jit_kernels[skid].kernel.is_reduce() && !self.jit_kernels[kid].kernel.is_reduce() {
                                    std::mem::swap(&mut kid, &mut skid);
                                    std::mem::swap(&mut dop, &mut sop);
                                }

                                self.merge_kernels(skid, kid, &mut visited);
                            }
                            // A mid-sequence destination switch (an `add_store`
                            // above returning a fresh load kernel) can strand
                            // an already-merged operand in the old kernel.
                            // Re-home strays the Binary way: store the value,
                            // merge its (rule-free, store-free) load kernel
                            // into the destination — the same post-store merge
                            // Binary performs after its own `add_store`s.
                            for &pcid in present.iter() {
                                if visited[&pcid].0 != kid {
                                    let (skid, sop) = visited[&pcid];
                                    let (lkid, _) = self.add_store(pcid, skid, sop, &mut visited, &rcs);
                                    self.merge_kernels(lkid, kid, &mut visited);
                                }
                            }
                            // Scalar operands replay into the settled
                            // destination kernel; their edges are consumed
                            // inline like Binary's missing side.
                            let mut ops = [OpId::NULL; 3];
                            for (i, &ocid) in [cond, if_true, if_false].iter().enumerate() {
                                ops[i] = if visited.contains_key(&ocid) {
                                    visited[&ocid].1
                                } else {
                                    *rcs.get_mut(&ocid).unwrap() -= 1;
                                    self.replay_shape_into_kernel(kid, ocid)
                                };
                            }
                            for &pcid in present.iter() {
                                self.consume(pcid, kid, &mut visited, &mut rcs);
                            }
                            let result_op = self.jit_kernels[kid].kernel.select(ops[0], ops[1], ops[2]);
                            self.push_outputs(kid, cid, rcs[&cid]);
                            visited.insert(cid, (kid, result_op));
                        }
                    }
                    _ => todo!(),
                }
            }

            // Program kernel classes (a custom kernel's output) are computed by
            // a backend kernel, not by this fused kernel. Materialize the class
            // into storage and hand off to a fresh load kernel, so downstream
            // ops (e.g. relu) start from the stored class instead of fusing
            // into this kernel.
            if !inputs.contains(&cid)
                && self.graph_class_nodes(self.graph_id, cid).any(|nid| matches!(&self.ops[nid].op, Op::Program { .. }))
            {
                let (kid, op_id) = visited[&cid];
                let _ = self.add_store(cid, kid, op_id, &mut visited, &rcs);
            }

            // Post-processing: store if final output
            if outputs.contains(&cid) {
                if let std::collections::hash_map::Entry::Vacant(e) = visited.entry(cid) {
                    // Symbolic scalar output (e.g. a materialized const):
                    // give it a real buffer via the same fresh-kernel replay
                    // the movement arms use, then store normally.
                    let kid = self.jit_kernels.push(JitKernelData {
                        kernel: Kernel::new(Dev::Auto),
                        outputs: Vec::new(),
                        loads: Vec::new(),
                        stores: Vec::new(),
                    });
                    let op = self.replay_shape_into_kernel(kid, cid);
                    self.push_outputs(kid, cid, 1);
                    e.insert((kid, op));
                }
                let (mut kid, op_id) = visited[&cid];
                // Assign classes are in-place aliases of dst's (leaf) buffer; the
                // kernelizer already recorded the in-place store, so do not add a
                // fresh-buffer store. Kernel classes are already materialized
                // into storage by the backend kernel — storing the load kernel
                // again would produce a self-copying kernel.
                if !self
                    .graph_class_nodes(self.graph_id, cid)
                    .any(|nid| matches!(&self.ops[nid].op, Op::After { .. } | Op::Program { .. }))
                {
                    (kid, _) = self.add_store(cid, kid, op_id, &mut visited, &rcs);
                }
                *rcs.get_mut(&cid).unwrap() -= 1;
                remove_first_output(&mut self.jit_kernels, kid, cid);
                if rcs[&cid] == 0 {
                    visited.remove(&cid);
                }
                if self.jit_kernels[kid].outputs.is_empty() && self.jit_kernels[kid].stores.is_empty() {
                    self.jit_kernels.remove(kid);
                }
            }

            if cfg!(debug_assertions) {
                for (kid, kernel) in self.jit_kernels.iter() {
                    // A class may appear in both `loads` and `stores` only for the
                    // fused in-place self-update (`p = p - lr*g`): the kernel reads
                    // the buffer it writes through a Global load plus a GlobalMut
                    // alias of the same buffer. Any overlap must come with that
                    // store target; unrelated classes stay disjoint.
                    if kernel.loads.iter().any(|c| kernel.stores.contains(c)) {
                        let has_mut =
                            kernel.kernel.ops.values().any(|n| matches!(n.op, Op::Param { kind: ParamKind::GlobalMut, .. }));
                        debug_assert!(
                            has_mut,
                            "kernel {kid:?} loads and stores the same class without a GlobalMut store target: loads={:?} stores={:?}",
                            kernel.loads, kernel.stores,
                        );
                    }
                }
            }

            if cfg!(debug_assertions) {
                for ek in self.jit_kernels.values() {
                    let mut counts: Map<OpId, u32> = Map::default();
                    for &ocid in &ek.outputs {
                        *counts.entry(ocid).or_default() += 1;
                    }
                    if !counts.is_empty() && counts.iter().any(|(c, &n)| *rcs.get(c).unwrap() != n) {
                        for (c, n) in counts.iter() {
                            println!("class={c:?}, rcs={}, n={n}", rcs[c]);
                        }
                        ek.kernel.debug();
                        panic!("output != rcs");
                    }
                }
                for c in &order[..=i] {
                    if let Some(&rc) = rcs.get(c)
                        && rc == 0
                        && visited.contains_key(c)
                    {
                        panic!("class={c:?} with rcs=0 in visited");
                    }
                }
            }
        }

        if cfg!(debug_assertions) {
            for (c, &r) in rcs.iter() {
                if r != 0 {
                    eprintln!("leaked rc: class={c:?} rc={r} op={:?}", self.ops[*c].op);
                }
            }
            if rcs.values().any(|&r| r != 0) {
                self.debug();
            }
            debug_assert!(rcs.values().all(|&r| r == 0), "all rcs must be zero");
            debug_assert!(visited.is_empty(), "visited must be empty");
            for kid in self.jit_kernels.ids().collect::<Vec<_>>() {
                let kernel = &self.jit_kernels[kid];
                // Fully-consumed pure value kernels (e.g. private const
                // kernels) are dead: nothing references them.
                if kernel.outputs.is_empty() && kernel.loads.is_empty() && kernel.stores.is_empty() {
                    self.jit_kernels.remove(kid);
                    continue;
                }
                debug_assert!(kernel.outputs.is_empty());
                if kernel.stores.is_empty() {
                    eprintln!("DEBUG kernel {kid:?} without stores: outputs={:?} loads={:?}", kernel.outputs, kernel.loads);
                    kernel.kernel.debug();
                    panic!("encountered kernel without stores");
                }
                // A kernel must never load a class it also stores — that would
                // create a self-referential producer path and break extract.
                for load in &kernel.loads {
                    debug_assert!(
                        !kernel.stores.contains(load),
                        "kernel {kid:?} loads and stores class {load:?}: loads={:?} stores={:?}",
                        kernel.loads,
                        kernel.stores,
                    );
                }
                // Invariant: `loads` is parallel to the Global/Variable Param
                // ops in head order (duplicate_subkernel and launch both rely on
                // this).
                let mut n_params = 0;
                let mut oid = kernel.kernel.head;
                for _ in 0..10_000 {
                    if oid.is_null() {
                        break;
                    }
                    if matches!(kernel.kernel.at(oid), Op::Param { kind: ParamKind::Global | ParamKind::Variable, .. }) {
                        n_params += 1;
                    }
                    oid = kernel.kernel.next_op(oid);
                }
                assert!(!oid.is_null() || true);
                if n_params != kernel.loads.len() {
                    panic!(
                        "DEBUG kernelize invariant broken: kernel {kid:?} has {n_params} Global/Variable params but {} loads entries. stores={:?} outputs={:?}",
                        kernel.loads.len(),
                        kernel.stores,
                        kernel.outputs,
                    );
                }
                // Every load class must be produced (stored) by some kernel, or
                // be a graph input / leaf.
                for load in &kernel.loads {
                    let stored = self.jit_kernels.values().any(|k| k.stores.contains(load));
                    let in_outputs = self.jit_kernels.values().any(|k| k.outputs.contains(load));
                    let is_input =
                        inputs.contains(load) || matches!(self.ops[*load].op, Op::Param { .. } | Op::Variable(_));
                    if !stored && !is_input {
                        panic!(
                            "DEBUG kernelize: load class {load:?} (node {:?}) of kernel {kid:?} is not stored anywhere (in_outputs={in_outputs}) and is not an input",
                            self.ops[*load].op
                        );
                    }
                }
            }
        }

        /*for kernel in self.jit_kernels.values() {
            println!("loads={:?}", kernel.loads);
            println!("stores={:?}", kernel.stores);
            kernel.kernel.debug();
        }
        panic!();*/

        self.verify(self.graph_id);
    }

    /// Creates a fresh **load kernel** for class `cid` that re-exposes its stored value to
    /// `rc` remaining consumers.
    ///
    /// The load kernel holds a single `Param(Global)` (its only load) whose shape is replayed
    /// symbolically from the egraph (see [`Self::replay_symbolic_into_kernel`]). Its `outputs`
    /// list contains exactly `rc` copies of `cid` — one per remaining consumer; each
    /// `consume(cid, kid, ...)` will pop one. This is the canonical "class was stored, point
    /// remaining consumers at a fresh loader" contract used by [`Self::add_store`] and the assign
    /// arm's post-in-place-store handling — the inverse of placement, so consumers never
    /// re-enter a kernel whose `outputs` no longer contains the class.
    fn new_load_kernel(&mut self, cid: OpId, rc: u32) -> (JitKernelId, OpId) {
        let kid = self.jit_kernels.push(JitKernelData {
            kernel: Kernel::new(Dev::Auto),
            outputs: Vec::new(),
            loads: Vec::new(),
            stores: Vec::new(),
        });
        // Shapes are purely symbolic metadata: they are replayed directly from
        // the egraph into this kernel via `replay_symbolic_into_kernel` — the
        // graph-side mirror of eager's `Runtime::replay_symbolic_into_kernel`.
        // Variables register in `loads` at mint time inside the replay, before
        // the buffer param below, so param order == loads order and the
        // positional args law holds. No constant folding, no anonymous
        // variables, no fallbacks.
        let dims = self.class_shape(cid);
        let shape = self.replay_symbolic_into_kernel(kid, &dims);
        let dtype = self.class_dtype(cid);
        let op_id =
            self.jit_kernels[kid].kernel.push_back(Op::Param { dtype, kind: ParamKind::Global, shape, id: cid.0 + 1, bounds: 0 });
        let data = &mut self.jit_kernels[kid];
        data.outputs = vec![cid; rc as usize];
        data.loads.push(cid);
        (kid, op_id)
    }

    #[must_use]
    fn add_store(
        &mut self,
        cid: OpId,
        kid: JitKernelId,
        op_id: OpId,
        visited: &mut Map<OpId, (JitKernelId, OpId)>,
        rcs: &Map<OpId, u32>,
    ) -> (JitKernelId, OpId) {
        //println!("add store cid={cid:?} kid={kid:?} op_id={op_id:?} rc={}", rcs.get(&cid).unwrap());
        //println!("outputs={:?}", self.ekernels[kid].outputs);

        // If the kernel already consumes `cid` as a plain load and stores
        // nothing, there is nothing to materialize. Mirror zyx2: strip this
        // class's output slots and re-point `cid` at a fresh loader so the
        // consumer boundary is preserved (prevents over-fusion) without
        // abandoning the old loader.
        if self.jit_kernels[kid].loads.contains(&cid) && !self.jit_kernels[kid].kernel.contains_stores() {
            self.jit_kernels[kid].outputs.retain(|&x| x != cid);
            if let Some(rc) = rcs.get(&cid).copied()
                && rc > 0
            {
                let (new_kid, new_op) = self.new_load_kernel(cid, rc);
                visited.insert(cid, (new_kid, new_op));
                // The old loader is now an empty husk (no stores, output
                // stripped) — drop it so it doesn't trip the no-stores assert.
                if self.jit_kernels[kid].outputs.is_empty() {
                    self.jit_kernels.remove(kid);
                }
                return (new_kid, new_op);
            } else {
                return (kid, op_id);
            }
        }

        if !self.jit_kernels[kid].loads.contains(&cid) {
            let dtype = self.class_dtype(cid);
            let kernel = &mut self.jit_kernels[kid].kernel;
            let shape = kernel.stack_shape_dims(op_id);
            let dst = kernel.push_back(Op::Param { dtype, kind: ParamKind::GlobalMut, shape, id: cid.0 + 1, bounds: 0 });
            kernel.push_back(Op::Store { dst, dst_idx: OpId::NULL, src: op_id });
            self.jit_kernels[kid].stores.push(cid);
            visited.remove(&cid);
        }

        // Remove all occurences of x
        let outputs = &mut self.jit_kernels[kid].outputs;
        debug_assert_eq!(rcs[&cid], outputs.iter().filter(|&&x| x == cid).count() as u32);
        outputs.retain(|&x| x != cid);

        if let Some(rc) = rcs.get(&cid).copied()
            && rc > 0
        {
            let (new_kid, new_op) = self.new_load_kernel(cid, rc);
            visited.insert(cid, (new_kid, new_op));
            (new_kid, new_op)
        } else {
            (kid, op_id)
        }
    }

    fn merge_kernels(&mut self, src: JitKernelId, dst: JitKernelId, visited: &mut Map<OpId, (JitKernelId, OpId)>) {
        let JitKernelData { kernel: src_kernel, outputs, loads, stores } = unsafe { self.jit_kernels.remove_and_return(src) };

        {
            let dst_data = &mut self.jit_kernels[dst];
            dst_data.outputs.extend(outputs);
            dst_data.loads.extend(loads);
            dst_data.stores.extend(stores);
        }

        let mut op_map: Map<OpId, OpId> = Map::default();
        let mut i = src_kernel.head;
        while !i.is_null() {
            let mut op = src_kernel.ops[i].op.clone();
            for param in op.parameters_mut() {
                if !param.is_null()
                    && let Some(&new_param) = op_map.get(param)
                {
                    *param = new_param;
                }
            }
            let new_id = self.jit_kernels[dst].kernel.push_back(op);
            op_map.insert(i, new_id);
            i = src_kernel.ops[i].next;
        }

        for (kid, op_id) in visited.values_mut() {
            if *kid == src {
                *kid = dst;
                if let Some(&new_op) = op_map.get(op_id) {
                    *op_id = new_op;
                }
            }
        }
    }

    /// This is called by functions that HAVE TO have only 1 output, because they are movement or reduce.
    /// Movement or reduce change the view of the load, that's why they require that the load is duplicated.
    ///
    /// # Duplication semantics (kernelizer vs runtime)
    ///
    /// Kernelizer ops DO consume class edges (`rcs`, `visited`, `outputs`);
    /// runtime ops never consume — they only create new tensors. Both split
    /// paths end in [`Kernel::duplicate_subkernel`], which is a **pure
    /// duplication**: the original kernel keeps ALL of its ops and loads.
    ///
    /// - Kernelizer (this method, non-store branch): the child's `outputs`
    ///   occurrence leaves the original kernel (`remove_first_output`) and
    ///   is pushed onto the fresh kernel, where the caller's `consume`
    ///   immediately removes it — the same observable accounting as a move,
    ///   but the original kernel still computes the child for its remaining
    ///   consumers (the fresh kernel recomputes the chain). If this was the
    ///   child's last edge, the original no longer lists it and
    ///   [`Kernel::remove_unused_chain`] prunes the orphaned chain.
    /// - Runtime (`Runtime::duplicate_or_store`): the fresh kernel's
    ///   `outputs` stays empty, the output registration stays with the
    ///   original kernel, and no refcount changes hands — only the shared
    ///   input loads gain one reference each.
    #[allow(clippy::too_many_arguments)] // graph kernel API, arguments are structural parameters
    fn duplicate_or_store_class(
        &mut self,
        child: OpId,
        mut kid: JitKernelId,
        mut op_id: OpId,
        visited: &mut Map<OpId, (JitKernelId, OpId)>,
        rcs: &Map<OpId, u32>,
        force_store: bool,
    ) -> (JitKernelId, OpId) {
        // if kernel has stores, store child and create fresh load kernel
        let force_store = force_store || self.jit_kernels[kid].kernel.contains_stores();

        // if kernel has multiple outputs, duplicate the kernel
        //println!("n_outputs={}", self.ekernels[kid].outputs.len());
        let log = std::env::var("ZYX_KERN_TRACE").is_ok();
        if log {
            eprintln!(
                "DOS child={child:?} kid={kid:?} n_out={} force_store={force_store} preced_red={} node={:?}",
                self.jit_kernels[kid].outputs.len(),
                self.jit_kernels[kid].kernel.is_preceded_by_reduce(op_id),
                self.ops[self.graph_class_nodes(self.graph_id, child).last().unwrap()].op
            );
        }
        if self.jit_kernels[kid].outputs.len() > 1 || force_store {
            if force_store || self.jit_kernels[kid].kernel.is_preceded_by_reduce(op_id) {
                (kid, op_id) = self.add_store(child, kid, op_id, visited, rcs);

                // After storing, the new kernel can have more than one output. If it does, we have to split into another kernel
                debug_assert!(self.jit_kernels[kid].outputs.iter().all(|&x| x == child));
                if self.jit_kernels[kid].outputs.len() > 1 {
                    // Remove from the original kernel
                    remove_first_output(&mut self.jit_kernels, kid, child);
                    // Create another kernel with just one output
                    (kid, op_id) = self.new_load_kernel(child, 1);
                }
            } else {
                remove_first_output(&mut self.jit_kernels, kid, child);
                let loads = self.jit_kernels[kid].loads.clone();
                let (new_kernel, new_op_id, new_loads) = self.jit_kernels[kid].kernel.duplicate_subkernel(op_id, &loads);

                debug_assert_eq!(self.jit_kernels[kid].outputs.iter().filter(|&&x| x == child).count(), rcs[&child] as usize - 1);

                // If this was the child's last edge, the original kernel no
                // longer lists it: its producing chain is orphaned there and
                // is pruned (keep_alive = the remaining outputs' ops).
                if !self.jit_kernels[kid].outputs.contains(&child) {
                    let out_op_ids: Vec<OpId> = self.jit_kernels[kid].outputs.iter().map(|&cid| visited[&cid].1).collect();
                    let new_loads_old = self.jit_kernels[kid].kernel.remove_unused_chain(op_id, &out_op_ids, &loads);
                    self.jit_kernels[kid].loads = new_loads_old;
                }

                let new_kid = self.jit_kernels.push(JitKernelData {
                    kernel: new_kernel,
                    outputs: vec![child],
                    loads: new_loads,
                    stores: Vec::new(),
                });
                op_id = new_op_id;
                kid = new_kid;
            }
        }

        debug_assert_eq!(self.jit_kernels[kid].outputs.len(), 1);

        (kid, op_id)
    }

    fn consume(&mut self, cid: OpId, kid: JitKernelId, visited: &mut Map<OpId, (JitKernelId, OpId)>, rcs: &mut Map<OpId, u32>) {
        *rcs.get_mut(&cid).unwrap() -= 1;
        remove_first_output(&mut self.jit_kernels, kid, cid);
        if *rcs.get(&cid).unwrap() == 0 {
            visited.remove(&cid);
        }
    }

    fn push_outputs(&mut self, kid: JitKernelId, cid: OpId, n: u32) {
        self.jit_kernels[kid].outputs.extend(std::iter::repeat_n(cid, n as usize));
    }

    /// Lowers user custom kernels (`Node::Custom`) into producer `Node::Kernel`
    /// twins so every downstream consumer — pool grouping, gap filling,
    /// extraction, plan launch — treats them like any backend kernel.
    ///
    /// The twin carries the same program, inputs and output classes with a
    /// fixed `time = 10`, so extraction always prefers it over autotuned
    /// fusion variants. The Custom node itself stays in each output class as
    /// the structural anchor: `Graph::shape`/`Graph::dtype` resolve the
    /// per-output metadata through it, and extraction skips it (only
    /// Kernel/ToDevice nodes are producer candidates).
    ///
    /// Must run before the kernel-output pool grouping in `compile_graph`.
    pub fn lower_custom_kernels(&mut self) {
        let node_ids: Vec<OpId> = self.graphs[self.graph_id].ops.clone();
        for nid in node_ids {
            if let Op::Kernel(ref inner) = self.ops[nid].op {
                let class_of = inner.outputs[0].0;
                let info = Box::new((inner.program_id, inner.time));
                let ops: Box<[OpId]> = inner.outputs.iter().map(|x| x.0).collect();
                let inputs = if inner.inputs.is_empty() {
                    OpId::NULL
                } else {
                    self.push_op(Op::Stack { ops: inner.inputs.clone() })
                };
                let outputs = if ops.is_empty() {
                    OpId::NULL
                } else {
                    self.push_op(Op::Stack { ops })
                };
                // The twin joins the FIRST output class (the Index accessor
                // heading it), mirroring backend kernel twins whose
                // `class_of` is the output class — downstream discovery of
                // the twin's inputs walks `class_nodes(output_class)`.
                let gid = self.graph_id;
                self.mint_node(gid, Op::Program { inputs, outputs, info }, class_of);
            };
        }
    }

    /// Fills the gaps between compiled kernels with fused kernels.
    ///
    /// The classes in `active_outputs` are outputs of compiled kernels that are
    /// in play for this pass. Together with the leaf classes they form producer
    /// boundaries: the kernelizer never fuses into them, it only loads them.
    /// Everything else on output paths decomposes into connected structural
    /// regions, each bounded by producer boundaries on the input side and by
    /// kernel inputs / final outputs on the output side. Each region is
    /// kernelized independently, so the gaps between compiled kernels get filled
    /// while each kernel keeps its own subgraph.
    pub fn fill_gaps(&mut self, active_outputs: &Set<OpId>, outputs: &BTreeSet<OpId>) {
        let mut producer_boundaries: Set<OpId> = self.graphs[self.graph_id].inputs.keys().copied().collect();
        producer_boundaries.extend(active_outputs.iter().copied());

        // Classes consumed by active kernels or memory transfers — region
        // outputs that must be stored so the backend kernel/copy can read them.
        let mut kernel_inputs: Set<OpId> = Set::default();
        for &cid in active_outputs {
            for nid in self.graph_class_nodes(self.graph_id, cid) {
                match &self.ops[nid].op {
                    Op::Program { inputs: kin, .. } => {
                        if !kin.is_null() {
                            let Op::Stack { ref ops } = self.ops[*kin].op else {
                                unreachable!()
                            };
                            kernel_inputs.extend(ops.iter().copied());
                        }
                    }
                    Op::ToDevice { x, .. } => {
                        kernel_inputs.insert(*x);
                    }
                    _ => {}
                }
            }
        }

        let order = self.topo_sort_classes::<true>(self.graph_id, &producer_boundaries, outputs, None);

        // Union-find the structural classes into connected regions.
        let structural: Vec<OpId> = order.iter().copied().filter(|&c| !producer_boundaries.contains(&c)).collect();
        let idx: Map<OpId, usize> = structural.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let mut parent: Vec<usize> = (0..structural.len()).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for (i, &cid) in structural.iter().enumerate() {
            for nid in self.graph_class_nodes(self.graph_id, cid) {
                for p in self.ops[nid].op.parameters() {
                    if let Some(&j) = idx.get(&p) {
                        let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                        parent[a.max(b)] = a.min(b);
                    }
                }
            }
        }
        let mut regions: Map<usize, Vec<OpId>> = Map::default();
        for (i, &cid) in structural.iter().enumerate() {
            regions.entry(find(&mut parent, i)).or_default().push(cid);
        }

        // Region id per structural class.
        let region_of: Map<OpId, usize> = structural.iter().map(|&c| (c, find(&mut parent, idx[&c]))).collect();
        // A class consumed by a node in a *different* region must be stored —
        // the consumer region loads it through a global param ("a shape
        // dimension is a result of a kernel now and loaded into a new one").
        let mut cross_region_outputs: Map<usize, BTreeSet<OpId>> = Map::default();
        for (i, &cid) in structural.iter().enumerate() {
            for nid in self.graph_class_nodes(self.graph_id, cid) {
                for p in self.ops[nid].op.parameters() {
                    if producer_boundaries.contains(&p) {
                        continue;
                    }
                    if let Some(&pr) = region_of.get(&p)
                        && pr != find(&mut parent, i)
                    {
                        cross_region_outputs.entry(pr).or_default().insert(p);
                    }
                }
            }
        }

        for (root, region_classes) in regions.iter_mut() {
            let region: Set<OpId> = region_classes.iter().copied().collect();

            let mut region_inputs: Set<OpId> = Set::default();
            for &cid in &region {
                for nid in self.graph_class_nodes(self.graph_id, cid) {
                    for p in self.ops[nid].op.parameters() {
                        if producer_boundaries.contains(&p) {
                            region_inputs.insert(p);
                        }
                    }
                }
            }

            let mut region_outputs: BTreeSet<OpId> = BTreeSet::new();
            for &cid in &region {
                if outputs.contains(&cid) || kernel_inputs.contains(&cid) {
                    region_outputs.insert(cid);
                }
            }
            if let Some(extra) = cross_region_outputs.remove(root) {
                region_outputs.extend(extra);
            }

            if region_outputs.is_empty() {
                continue;
            }
            let region_allowed: Set<OpId> = region.union(&region_inputs).copied().collect();
            self.kernelize(&region_inputs, &region_outputs, Some(&region_allowed));
        }
    }
}

impl Kernelizer<'_> {
    /// Push a class into the global arena and register it in the compiled graph.
    pub(super) fn push_op(&mut self, op: Op) -> OpId {
        self.rt.push_graph_op(self.graph_id, op)
    }

    pub(super) fn replay_symbolic_into_kernel(&mut self, kid: JitKernelId, dims: &[OpId]) -> OpId {
        let order = match self.symbolic_postorder(dims) {
            Ok(order) => order,
            Err(id) => panic!(
                "shape expression contains non-symbolic node {:?}; shapes are purely symbolic and must never be computed by kernels",
                self.ops[id].op
            ),
        };
        let mut class_map: Map<OpId, OpId> = Map::default();
        for c in order {
            let node = self.ops[c].op.clone();
            let op_id = match node {
                Op::Const(value) => self.jit_kernels[kid].kernel.push_back(Op::Const(value)),
                Op::Variable(value) => {
                    let dtype = value.dtype();
                    let op_id = self.jit_kernels[kid].kernel.variable(dtype);
                    if dtype == IDX_T {
                        self.jit_kernels[kid].kernel.set_param_bounds(op_id, (0, crate::shape::Dim::MAX));
                    }
                    self.jit_kernels[kid].loads.push(c);
                    op_id
                }
                Op::Param { dtype, shape, id: cons_id, .. } => {
                    debug_assert!(shape.is_null(), "dim-variable leaf must be scalar, got shape {:?}", shape);
                    debug_assert!(dtype == IDX_T, "dim-variable leaf must be {:?}-typed, got {:?}", IDX_T, dtype);
                    let op_id = self.jit_kernels[kid].kernel.variable(IDX_T);
                    if let Op::Param { id, .. } = &mut self.jit_kernels[kid].kernel.ops[op_id].op {
                        *id = cons_id + 1;
                    }
                    self.jit_kernels[kid].kernel.set_param_bounds(op_id, (0, crate::shape::Dim::MAX));
                    self.jit_kernels[kid].loads.push(c);
                    op_id
                }
                Op::Cast { x, dtype } => {
                    let a = class_map[&x];
                    self.jit_kernels[kid].kernel.cast(a, dtype)
                }
                Op::Bitcast { x, dtype } => {
                    let a = class_map[&x];
                    self.jit_kernels[kid].kernel.bitcast(a, dtype)
                }
                Op::Unary { x, uop } => {
                    let a = class_map[&x];
                    self.jit_kernels[kid].kernel.unary(a, uop)
                }
                Op::Binary { x, y, bop } => {
                    let (a, b) = (class_map[&x], class_map[&y]);
                    self.jit_kernels[kid].kernel.binary(a, b, bop)
                }
                Op::Select { cond, if_true, if_false } => {
                    let (c, t, f) = (class_map[&cond], class_map[&if_true], class_map[&if_false]);
                    self.jit_kernels[kid].kernel.select(c, t, f)
                }
                Op::Stack { ops } => {
                    let elts: Vec<OpId> = ops.iter().map(|o| class_map[o]).collect();
                    self.jit_kernels[kid].kernel.stack(&elts)
                }
                Op::Index { vec, idx } => match &self.ops[vec].op {
                    Op::Stack { ops } => {
                        let selected = ops[idx];
                        let mapped = class_map[&selected];
                        class_map.insert(c, mapped);
                        continue;
                    }
                    _ => unreachable!("symbolic Index vector must be a Stack"),
                },
                n => unreachable!("symbolic_postorder rejected non-symbolic data {n:?}"),
            };
            class_map.insert(c, op_id);
        }
        let dim_ops: Vec<OpId> = dims.iter().filter(|id| !id.is_null()).map(|id| class_map[id]).collect();
        match dim_ops.len() {
            0 => OpId::NULL,
            1 => dim_ops[0],
            _ => self.jit_kernels[kid].kernel.stack(&dim_ops),
        }
    }

    pub(super) fn replay_shape_into_kernel(&mut self, kid: JitKernelId, shape: OpId) -> OpId {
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
}

fn remove_first_output(kernels: &mut Slab<JitKernelId, JitKernelData>, kid: JitKernelId, cid: OpId) -> bool {
    match kernels[kid].outputs.iter().position(|&x| x == cid) {
        Some(pos) => {
            kernels[kid].outputs.remove(pos);
            true
        }
        None => false,
    }
}
