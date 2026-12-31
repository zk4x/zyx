// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0
//! Global e-graph arena: ported from the per-graph e-graph onto the runtime's
//! single hashconsed op arena.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::{
    DType, Map, Set,
    backend::{Dev, Placement, Pool, Shard},
    dtype::Constant,
    kernel::{Op, OpId},
    runtime::Runtime,
    shape::Dim,
};

mod attention;
mod autograd;
#[allow(clippy::module_inception)]
mod graph;
mod kernelizer;
mod quantize;
mod softmax;

pub(crate) use graph::{Graph, GraphId, GraphKind, Leaf, OpNode};
pub(crate) use kernelizer::{JitKernelId, Kernelizer};

impl Runtime {
    /// Global hashcons: equal ops share one class id (the first node's id).
    pub fn push_op(&mut self, op: Op) -> OpId {
        assert!(!matches!(op, Op::Placement { .. } | Op::Tensor { .. }), "runtime-only resource op must not enter ops_hash");
        if let Some(&nid) = self.ops_hash.get(&op) {
            return self.ops[nid].class_of;
        }
        let nid = self.ops.push(OpNode { op: op.clone(), class_of: OpId::NULL, next_in_class: OpId::NULL });
        self.ops[nid].class_of = nid;
        self.ops_hash.insert(op, nid);
        nid
    }

    /// Iterates a class's variant nodes in insertion order (oldest first).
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

    /// Graph-owned variant nodes of a class. Backend `Program` nodes are
    /// compilation artifacts of one graph, so a Program variant is only
    /// visible to the graph that minted it (listed in `Graph::ops`).
    pub(crate) fn graph_class_nodes(&self, gid: GraphId, cid: OpId) -> impl Iterator<Item = OpId> + '_ {
        let graph_ops = &self.graphs[gid].ops;
        self.class_nodes(cid).filter(move |&nid| !matches!(self.ops[nid].op, Op::Program { .. }) || graph_ops.contains(&nid))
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

    /// Mints `node` as a new variant of `class_of` owned by graph `gid`.
    pub(crate) fn mint_node(&mut self, gid: GraphId, node: Op, class_of: OpId) -> OpId {
        let nid = self.ops.push(OpNode { op: node.clone(), class_of, next_in_class: OpId::NULL });
        self.ops_hash.insert(node, nid);
        self.class_push(class_of, nid);
        self.graphs[gid].ops.push(nid);
        nid
    }

    pub fn is_leaf(&self, class_id: OpId) -> bool {
        self.class_nodes(class_id).any(|nid| matches!(&self.ops[nid].op, Op::Param { .. }))
    }

    pub(crate) fn base_leaf(&self, mut c: OpId) -> OpId {
        loop {
            if self.is_leaf(c) {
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

    pub fn is_after(&self, class_id: OpId) -> bool {
        self.class_nodes(class_id).any(|nid| matches!(&self.ops[nid].op, Op::After { .. }))
    }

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
        if let Some(&nid) = self.ops_hash.get(&node) {
            if let Op::ToDevice { time: node_time, .. } = &mut self.ops[nid].op {
                *node_time = time;
            }
            return self.ops[nid].class_of;
        }
        let nid = self.ops.push(OpNode { op: node.clone(), class_of: OpId::NULL, next_in_class: OpId::NULL });
        self.ops[nid].class_of = nid;
        self.ops_hash.insert(node, nid);
        nid
    }

    /// Topologically sorts the classes reachable from `outputs`.
    pub fn topo_sort_classes<const WITHOUT_KERNELS: bool>(
        &self,
        gid: GraphId,
        inputs: &Set<OpId>,
        outputs: &BTreeSet<OpId>,
        allowed: Option<&Set<OpId>>,
    ) -> Vec<OpId> {
        let mut rcs: Map<OpId, u32> = Map::default();
        let mut stack: Vec<OpId> = outputs.iter().copied().collect();
        while let Some(cid) = stack.pop() {
            rcs.entry(cid).and_modify(|rc| *rc += 1).or_insert_with(|| {
                let deps = self.deps::<WITHOUT_KERNELS>(gid, inputs, cid);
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
                    let deps = self.deps::<WITHOUT_KERNELS>(gid, inputs, cid);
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
                        .graph_class_nodes(gid, c)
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

    pub(crate) fn verify(&self, gid: GraphId) {
        let mut color: Map<OpId, u8> = Map::default();
        let mut parent: Map<OpId, OpId> = Map::default();
        for root in self.graphs[gid].ops.iter().copied() {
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
                for d in self.extract_deps(gid, cid) {
                    if !d.is_null() && color.get(&d) != Some(&2) {
                        parent.insert(d, cid);
                        stack.push((d, false));
                    }
                }
            }
        }
    }

    fn deps<const WITHOUT_KERNELS: bool>(&self, gid: GraphId, inputs: &Set<OpId>, cid: OpId) -> Vec<OpId> {
        let mut deps = Vec::new();
        for nid in self.graph_class_nodes(gid, cid) {
            match self.ops[nid].op {
                Op::Program { inputs: kin, .. } => {
                    if WITHOUT_KERNELS && !inputs.contains(&cid) {
                        continue;
                    }
                    if !kin.is_null() {
                        let Op::Stack { ref ops } = self.ops[kin].op else {
                            unreachable!()
                        };
                        for p in ops.iter() {
                            if *p != cid && !deps.contains(p) && !(WITHOUT_KERNELS && inputs.contains(p)) {
                                deps.push(*p);
                            }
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
                Op::ToDevice { x, .. } => {
                    if WITHOUT_KERNELS && !inputs.contains(&cid) {
                        continue;
                    }
                    if x != cid && !deps.contains(&x) && !(WITHOUT_KERNELS && inputs.contains(&x)) {
                        deps.push(x);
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

    fn extract_deps(&self, gid: GraphId, cid: OpId) -> Vec<OpId> {
        let mut kdeps: Vec<OpId> = Vec::new();
        for nid in self.graph_class_nodes(gid, cid) {
            match self.ops[nid].op {
                Op::Program { inputs, .. } => {
                    if !inputs.is_null() {
                        let Op::Stack { ref ops } = self.ops[inputs].op else {
                            unreachable!()
                        };
                        for p in ops.iter() {
                            if *p != cid && !kdeps.contains(p) {
                                kdeps.push(*p);
                            }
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
            return self.deps::<false>(gid, &Set::default(), cid);
        }
        for nid in self.graph_class_nodes(gid, cid) {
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

    fn topo_sort_for_extract(&self, gid: GraphId, outputs: &BTreeSet<OpId>) -> Vec<OpId> {
        let mut rcs: Map<OpId, u32> = Map::default();
        let mut stack: Vec<OpId> = outputs.iter().copied().collect();
        while let Some(cid) = stack.pop() {
            rcs.entry(cid).and_modify(|rc| *rc += 1).or_insert_with(|| {
                stack.extend(self.extract_deps(gid, cid));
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
                    stack.extend(self.extract_deps(gid, cid));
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
            if let Op::Kernel(inner) = &self.ops[cid].op {
                let outs: Vec<String> =
                    inner.outputs.iter().map(|(c, s, d)| format!("{c:?}: shape={:?} dtype={d:?}", self.class_dims(*s))).collect();
                println!("Class {:?} Custom outputs=[{}]", cid, outs.join(", "));
            } else {
                let shape_str = format!("{:?}", self.class_shape(cid));
                let dtype_str = format!("{:?}", self.class_dtype(cid));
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

    /// Bucket shape/dtype helper for `Op::Stack`.
    pub(crate) fn class_dims(&self, shape: OpId) -> Vec<OpId> {
        if shape.is_null() {
            return Vec::new();
        }
        match &self.ops[shape].op {
            Op::Stack { ops } => ops.to_vec(),
            _ => vec![shape],
        }
    }

    pub(crate) fn class_rank(&self, class: OpId) -> usize {
        if class.is_null() {
            return 0;
        }
        match &self.ops[class].op {
            Op::Const(_) | Op::Variable(_) => 0,
            Op::Select { cond, if_true, if_false } => {
                let st = self.class_rank(*if_true);
                if st != 0 {
                    st
                } else {
                    let sf = self.class_rank(*if_false);
                    if sf != 0 { sf } else { self.class_rank(*cond) }
                }
            }
            Op::Stack { ops } => {
                for &e in ops.iter() {
                    let r = self.class_rank(e);
                    if r != 0 {
                        if self.ops_hash.contains_key(&Op::Const(Constant::idx(ops.len() as i64))) {
                            return 1 + r;
                        }
                        return 0;
                    }
                }
                0
            }
            Op::Index { vec, idx } => match &self.ops[*vec].op {
                Op::Stack { ops } => self.class_rank(ops[*idx]),
                Op::Kernel(inner) => {
                    let shape = inner.outputs[*idx].1;
                    if shape.is_null() {
                        0
                    } else {
                        match &self.ops[shape].op {
                            Op::Stack { ops } => ops.len(),
                            _ => 1,
                        }
                    }
                }
                n => panic!("Index vec must be a Stack or Custom class, got {n:?}"),
            },
            Op::Param { shape, .. } | Op::Expand { shape, .. } | Op::Reshape { shape, .. } => {
                if shape.is_null() {
                    0
                } else {
                    match &self.ops[*shape].op {
                        Op::Stack { ops } => ops.len(),
                        _ => 1,
                    }
                }
            }
            Op::Permute { x, .. } => self.class_rank(*x),
            Op::Pad { x, .. } | Op::Narrow { x, .. } => self.class_rank(*x),
            Op::Flip { x, .. }
            | Op::Cast { x, .. }
            | Op::Bitcast { x, .. }
            | Op::Unary { x, .. }
            | Op::After { x, .. }
            | Op::ToDevice { x, .. }
            | Op::Contiguous { x }
            | Op::Detach { x } => self.class_rank(*x),
            Op::Binary { x, y, .. } => {
                let sx = self.class_rank(*x);
                if sx != 0 { sx } else { self.class_rank(*y) }
            }
            Op::Reduce { x, .. } => {
                let r = self.class_rank(*x);
                debug_assert!(r > 0, "Reduce of scalar");
                r - 1
            }
            Op::Store { dst, .. } => self.class_rank(*dst),
            Op::Program { outputs, .. } => {
                if outputs.is_null() {
                    0
                } else {
                    let Op::Stack { ref ops } = self.ops[*outputs].op else {
                        unreachable!("shape: kernel outputs must be a Stack class")
                    };
                    self.class_rank(ops[0])
                }
            }
            Op::Kernel(inner) => {
                let (_, shape, _) =
                    inner.outputs.iter().find(|(c, _, _)| *c == class).expect("Custom node queried outside its output classes");
                if shape.is_null() {
                    0
                } else {
                    match &self.ops[*shape].op {
                        Op::Stack { ops } => ops.len(),
                        _ => 1,
                    }
                }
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
            | Op::Dim { .. }
            | Op::Placement { .. }
            | Op::Tensor { .. } => unreachable!("shape: kernel-internal op never appears in graph classes"),
        }
    }

    pub(crate) fn class_shape(&self, class: OpId) -> Vec<OpId> {
        if class.is_null() {
            return Vec::new();
        }
        match &self.ops[class].op {
            Op::Const(_) | Op::Variable(_) => Vec::new(),
            Op::Select { cond, if_true, if_false } => {
                if self.class_rank(*if_true) != 0 {
                    return self.class_shape(*if_true);
                }
                if self.class_rank(*if_false) != 0 {
                    return self.class_shape(*if_false);
                }
                self.class_shape(*cond)
            }
            Op::Stack { ops } => {
                if let Some(&e) = ops.iter().find(|&&e| self.class_rank(e) != 0)
                    && let Some(&nid) = self.ops_hash.get(&Op::Const(Constant::idx(ops.len() as i64)))
                {
                    let mut s = self.class_shape(e);
                    s.insert(0, self.ops[nid].class_of);
                    return s;
                }
                Vec::new()
            }
            Op::Index { vec, idx } => match &self.ops[*vec].op {
                Op::Stack { ops } => self.class_shape(ops[*idx]),
                Op::Kernel(inner) => self.class_dims(inner.outputs[*idx].1),
                n => panic!("Index vec must be a Stack or Custom class, got {n:?}"),
            },
            Op::Param { shape, .. } => self.class_dims(*shape),
            Op::Expand { shape, .. } | Op::Reshape { shape, .. } => self.class_dims(*shape),
            Op::Permute { x, axes } => {
                let s = self.class_shape(*x);
                axes.iter().map(|&a| s[a as usize]).collect()
            }
            Op::Pad { x, axis, len, .. } => {
                let mut s = self.class_shape(*x);
                s[*axis as usize] = *len;
                s
            }
            Op::Narrow { x, axis, len, .. } => {
                let mut s = self.class_shape(*x);
                s[*axis as usize] = *len;
                s
            }
            Op::Flip { x, .. }
            | Op::Cast { x, .. }
            | Op::Bitcast { x, .. }
            | Op::Unary { x, .. }
            | Op::After { x, .. }
            | Op::ToDevice { x, .. }
            | Op::Contiguous { x } => self.class_shape(*x),
            Op::Detach { x } => self.class_shape(*x),
            Op::Binary { x, y, .. } => {
                if self.class_rank(*x) != 0 {
                    self.class_shape(*x)
                } else {
                    self.class_shape(*y)
                }
            }
            Op::Reduce { x, reduce_axis, .. } => {
                let mut s = self.class_shape(*x);
                debug_assert!(
                    reduce_axis.is_null() || *s.last().expect("Reduce of scalar") == *reduce_axis,
                    "Reduce axis must be trailing"
                );
                s.pop().expect("Reduce of scalar");
                s
            }
            Op::Store { dst, .. } => self.class_shape(*dst),
            Op::Program { outputs, .. } => {
                if outputs.is_null() {
                    return Vec::new();
                }
                let Op::Stack { ref ops } = self.ops[*outputs].op else {
                    unreachable!("shape: kernel outputs must be a Stack class")
                };
                self.class_shape(ops[0])
            }
            Op::Kernel(inner) => {
                let (_, shape, _) =
                    inner.outputs.iter().find(|(c, _, _)| *c == class).expect("Custom node queried outside its output classes");
                self.class_dims(*shape)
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
            | Op::Dim { .. }
            | Op::Placement { .. }
            | Op::Tensor { .. } => unreachable!("shape: kernel-internal op never appears in graph classes"),
        }
    }

    pub(crate) fn class_dtype(&self, class: OpId) -> DType {
        match &self.ops[class].op {
            Op::Const(c) | Op::Variable(c) => c.dtype(),
            Op::Index { vec, idx } => match &self.ops[*vec].op {
                Op::Stack { ops } => self.class_dtype(ops[*idx]),
                Op::Kernel(inner) => inner.outputs[*idx].2,
                n => panic!("Index vec must be a Stack or Custom class, got {n:?}"),
            },
            Op::Param { dtype, .. } => *dtype,
            Op::Cast { dtype, .. } => *dtype,
            Op::Bitcast { dtype, .. } => *dtype,
            Op::Store { dst, .. } => self.class_dtype(*dst),
            Op::Program { outputs, .. } => {
                if outputs.is_null() {
                    panic!("dtype: Program has no outputs");
                }
                let Op::Stack { ref ops } = self.ops[*outputs].op else {
                    unreachable!("dtype: kernel outputs must be a Stack class")
                };
                self.class_dtype(ops[0])
            }
            Op::Kernel(inner) => {
                let (_, _, dtype) =
                    inner.outputs.iter().find(|(c, ..)| *c == class).expect("Custom node queried outside its output classes");
                *dtype
            }
            Op::Stack { ops } => self.class_dtype(ops[0]),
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
            | Op::Contiguous { x } => self.class_dtype(*x),
            Op::Binary { x, y: _, bop } => {
                if bop.returns_bool() {
                    DType::Bool
                } else {
                    self.class_dtype(*x)
                }
            }
            Op::Detach { x } => self.class_dtype(*x),
            Op::Select { if_true, .. } => self.class_dtype(*if_true),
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
            | Op::Dim { .. }
            | Op::Placement { .. }
            | Op::Tensor { .. } => unreachable!("dtype: kernel-internal op never appears in graph classes"),
        }
    }

    pub fn add_memory_ops(
        &mut self,
        leaf_buffers: &Map<OpId, Arc<Placement>>,
        chosen: &[OpId],
        class_bytes: &Map<OpId, Dim>,
    ) -> Vec<OpId> {
        let mut pool_of: Map<OpId, Pool> = Map::default();
        for (&cid, buf) in leaf_buffers {
            let [Shard { pool, .. }] = &buf.shards[..] else {
                todo!("multi-shard leaf in add_memory_ops")
            };
            pool_of.insert(cid, *pool);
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
                    let dst_pool = device.pool();
                    let time = pool_of.get(x).copied().filter(|&src| src != dst_pool).map_or(0, |src| {
                        let bytes = *class_bytes.get(x).expect("add_memory_ops: ToDevice input has no byte size");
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
            if let Op::Program { outputs, .. } = self.ops[nid].op
                && !outputs.is_null()
            {
                let Op::Stack { ref ops } = self.ops[outputs].op else {
                    unreachable!()
                };
                for &oc in ops {
                    pool_of.insert(oc, dev_pool);
                }
            }
            let inputs: Vec<OpId> = if inputs.is_null() {
                Vec::new()
            } else {
                let Op::Stack { ref ops } = self.ops[inputs].op else {
                    unreachable!("add_memory_ops: kernel inputs must be a Stack class")
                };
                ops.to_vec()
            };
            let mut new_inputs: Option<Vec<OpId>> = None;
            for (i, &input_cid) in inputs.iter().enumerate() {
                if pool_of.get(&input_cid) == Some(&dev_pool) {
                    continue;
                }
                if !pool_of.contains_key(&input_cid) {
                    continue;
                }
                let src_pool = *pool_of.get(&input_cid).expect("add_memory_ops: placed input has no pool");
                let bytes = *class_bytes.get(&input_cid).expect("add_memory_ops: kernel input has no byte size");
                let time = crate::backend::copy_cost(src_pool, dev_pool, bytes);
                let to_cid = self.push_to_device(input_cid, device_id, time);
                if to_cid != class_of {
                    let tnode = Op::ToDevice { x: input_cid, device: device_id, time };
                    let tnid = self.ops_hash.get(&tnode).copied().expect("push_to_device just inserted the transfer");
                    pool_of.insert(to_cid, dev_pool);
                    if emitted.insert(tnid) {
                        repaired.push(tnid);
                    }
                    let new_inputs = new_inputs.get_or_insert_with(|| inputs.clone());
                    new_inputs[i] = to_cid;
                }
            }
            if let Some(new_inputs) = new_inputs {
                let stack = if new_inputs.is_empty() {
                    OpId::NULL
                } else {
                    self.push_op(Op::Stack { ops: new_inputs.into_boxed_slice() })
                };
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

    pub fn extract(
        &self,
        gid: GraphId,
        outputs: &BTreeSet<OpId>,
        leaf_pools: &Map<OpId, Pool>,
        class_bytes: &Map<OpId, Dim>,
    ) -> Vec<OpId> {
        let order = self.topo_sort_for_extract(gid, outputs);
        let n: usize = self.ops.max_id().into();
        let mut is_leaf: Vec<bool> = vec![false; n];
        for &cid in &order {
            is_leaf[cid.0 as usize] = self.graph_class_nodes(gid, cid).any(|nid| matches!(&self.ops[nid].op, Op::Param { .. }));
        }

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
            for nid in self.graph_class_nodes(gid, cid) {
                let (time, pool, inputs, outputs) = match &self.ops[nid].op {
                    Op::Program { inputs, outputs, info, .. } => {
                        let time = info.1;
                        let ins = if inputs.is_null() {
                            Vec::new()
                        } else {
                            let Op::Stack { ref ops } = self.ops[*inputs].op else {
                                unreachable!("extract: kernel inputs must be a Stack class")
                            };
                            ops.to_vec()
                        };
                        let outs = if outputs.is_null() {
                            Vec::new()
                        } else {
                            let Op::Stack { ref ops } = self.ops[*outputs].op else {
                                unreachable!("extract: kernel outputs must be a Stack class")
                            };
                            ops.to_vec()
                        };
                        (time, Some(info.0.dev.pool()), ins, outs)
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

        let mut after_chain: Vec<Vec<OpId>> = vec![Vec::new(); n];
        for &cid in &order {
            let mut chain = Vec::new();
            let mut cur = cid;
            while let Some(nid2) = self.graph_class_nodes(gid, cur).find(|&nid| matches!(&self.ops[nid].op, Op::After { .. })) {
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

            let mut pools: Vec<Pool> = Vec::new();
            let mut pool_ids: Map<Pool, usize> = Map::default();
            for &p in leaf_pools.values() {
                if let std::collections::hash_map::Entry::Vacant(e) = pool_ids.entry(p) {
                    e.insert(pools.len());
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
            let dp_order: Vec<OpId> = order.iter().rev().copied().collect();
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
                panic!("extract: no valid plan (no empty final DP state, {} states)", last.len());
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

        let (_, produced) = ctx.pending_and_produced(&winning);
        for &ocid in outputs {
            if !is_leaf[ocid.0 as usize] && !produced.contains(&ocid) {
                panic!("class {ocid:?} has no valid producer path through Kernel or ToDevice nodes");
            }
        }

        let mut producer: Vec<Option<OpId>> = vec![None; n];
        for &nid in &winning {
            for &oc in &node_out[nid.0 as usize] {
                producer[oc.0 as usize] = Some(nid);
            }
        }

        let mut needed: Vec<bool> = vec![false; n];
        let mut stack: Vec<OpId> = outputs.iter().copied().collect();
        loop {
            while let Some(cid) = stack.pop() {
                if !needed[cid.0 as usize] {
                    needed[cid.0 as usize] = true;
                    if let Some(nid) = producer[cid.0 as usize] {
                        match &self.ops[nid].op {
                            Op::Program { inputs, .. } => {
                                if !inputs.is_null() {
                                    let Op::Stack { ref ops } = self.ops[*inputs].op else {
                                        unreachable!("extract: kernel inputs must be a Stack class")
                                    };
                                    stack.extend(ops.iter().copied());
                                }
                            }
                            Op::ToDevice { x, .. } => stack.push(*x),
                            _ => {}
                        }
                    }
                    if let Some(nid2) =
                        self.graph_class_nodes(gid, cid).find(|&nid| matches!(&self.ops[nid].op, Op::After { .. }))
                        && let Op::After { x, dep } = &self.ops[nid2].op
                    {
                        stack.push(*x);
                        stack.push(*dep);
                    }
                }
            }
            let mut add: Vec<OpId> = Vec::new();
            for &cid in &order {
                if !needed[cid.0 as usize]
                    && self
                        .graph_class_nodes(gid, cid)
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
}
