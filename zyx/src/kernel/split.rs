// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Split optimization.
//!
//! Splits dimensions of the index space: a global group range into a smaller
//! group plus local threads ([`SplitMode::Local`]), a global group range into
//! a smaller part plus unroll lanes or a reduce loop unrolled per element
//! ([`SplitMode::Unroll`]), and a loop into two nested loops
//! ([`SplitMode::Loop`]).
//!
//! Every split composes the split index as the affine combination of
//! the parts inline in [`Kernel::split`], so the IR stays linear in op
//! count per variant: lane growth happens only when devectorization
//! desugars the chosen variant.

use super::autotune::Optimization;
use crate::{
    Set,
    dtype::Constant,
    kernel::{BOp, Kernel, MemScope, Op, OpId, RangeKind},
    shape::Dim,
};

/// The kind of the split's secondary part. The site kind (a [`Op::Range`]
/// group or an [`Op::Loop`]) and this variant together decide the split:
/// `Local` splits a group into a smaller group plus local threads;
/// `Group` splits a group into two nested groups (outer and inner);
/// `Unroll` splits a group into a smaller part plus unroll lanes, or
/// unrolls a reduce loop per element with the per-element values chained
/// into the accumulator store. A group split grows only the register
/// storages that become lane-dependent (coarsen's slotting).
#[derive(Debug, Clone, Copy)]
pub enum SplitMode {
    /// Secondary part is a local thread range.
    Local,
    /// Secondary part is a nested group range.
    #[allow(dead_code)] // no caller splits by group yet; `split` still handles it
    Group,
    /// Secondary part is unroll lanes; the lane axis is the next free one
    /// at apply time.
    Unroll,
    /// Secondary part is a loop nest; the new loop is inserted right after
    /// the split site and its end lands at the kernel tail.
    Loop,
}

/// The split optimization: one config splits one site by one factor.
#[derive(Debug)]
pub struct OptSplit {
    /// (site, mode, factor) per config. Ordering prefers hardware-aligned
    /// factors that are likely to perform better.
    pub configs: Vec<(OpId, SplitMode, u16)>,
}

impl Kernel {
    /// Unroll a straight-line constant-count loop body in place, so later
    /// loop-invariant code motion can hoist per-iteration values out of an
    /// enclosing loop. Only innermost register-only loops are transformed.
    pub(crate) fn unroll_small_loops(&mut self, max_len: i64) -> bool {
        let mut changed = false;
        for _ in 0..64 {
            let mut found = None;
            let mut id = self.tail;
            while !id.is_null() {
                if let Op::Loop { len } = self.ops[id].op
                    && self.dtype(len) != crate::DType::Bool
                    && let Some(n) = self.resolve_const(len).and_then(Constant::as_dim)
                    && (2..=max_len).contains(&n)
                {
                    found = Some((id, n));
                    break;
                }
                id = self.prev_op(id);
            }
            let Some((loop_id, n)) = found else { break };
            let end = self.get_last_dim_op(loop_id);
            if end.is_null() {
                break;
            }
            let mut body = Vec::new();
            let mut cur = self.next_op(loop_id);
            let mut ok = true;
            while cur != end {
                if cur.is_null() {
                    ok = false;
                    break;
                }
                match &self.ops[cur].op {
                    Op::Loop { .. }
                    | Op::EndLoop
                    | Op::Barrier
                    | Op::Dim { .. }
                    | Op::Param { .. }
                    | Op::Storage { .. }
                    | Op::TT(_)
                    | Op::PTX(_) => {
                        ok = false;
                        break;
                    }
                    Op::Store { dst, .. } | Op::Copy { dst, .. } => {
                        if !matches!(self.ops[*dst].op, Op::Storage { scope: MemScope::Register, .. }) {
                            ok = false;
                            break;
                        }
                    }
                    Op::Load { .. } => {}
                    op if op.is_effect() => {
                        ok = false;
                        break;
                    }
                    _ => {}
                }
                body.push(cur);
                cur = self.next_op(cur);
            }
            if !ok || body.is_empty() {
                break;
            }
            let mut body_set: Set<OpId> = Set::default();
            body_set.insert(loop_id);
            for &b in &body {
                body_set.insert(b);
            }
            let mut after = self.next_op(end);
            while !after.is_null() {
                if self.ops[after].op.parameters().any(|p| body_set.contains(&p)) {
                    ok = false;
                    break;
                }
                after = self.next_op(after);
            }
            if !ok {
                break;
            }
            let mut seen: Set<OpId> = Set::default();
            for &b in &body {
                for p in self.ops[b].op.parameters() {
                    if body_set.contains(&p) && p != loop_id && !seen.contains(&p) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
                seen.insert(b);
            }
            if !ok {
                break;
            }
            for k in 0..n {
                let k_op = self.insert_before(loop_id, Op::Const(Constant::idx(k)));
                let mut map: crate::Map<OpId, OpId> = crate::Map::default();
                map.insert(loop_id, k_op);
                for &b in &body {
                    let mut op = self.ops[b].op.clone();
                    for p in op.parameters_mut() {
                        if let Some(&np) = map.get(p) {
                            *p = np;
                        }
                    }
                    let nid = self.insert_before(loop_id, op);
                    map.insert(b, nid);
                }
            }
            for &b in &body {
                self.remove_op(b);
            }
            self.remove_op(end);
            self.remove_op(loop_id);
            changed = true;
        }
        if changed {
            self.verify();
        }
        changed
    }
}

impl Optimization for OptSplit {
    fn nconfigs(&self) -> u64 {
        self.configs.len() as u64
    }

    fn apply(&self, kernel: &mut Kernel, config: u64) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("OptSplit::apply");
        // See `PadIndex::apply`: an id that is not in this instance's list
        // means the config is unavailable on the state being replayed.
        let Some(&(axis_id, mode, factor)) = self.configs.get(config as usize) else {
            return;
        };
        kernel.split(axis_id, mode, factor);
        kernel.verify();
    }
}

impl Kernel {
    /// Single split of one axis into `split_mode` by `factor`.
    ///
    /// Returns the new secondary node (`Local`/`Group`/`Unroll`/`Loop`);
    /// `OpId::NULL` when the config cannot apply. All validity gates
    /// live here so `OptSplit::apply` stays a straight call.
    pub fn split(&mut self, axis_id: OpId, split_mode: SplitMode, factor: u16) -> OpId {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("split");
        // A split multiplies the IR by its factor (an unroll duplicates the
        // body `factor` times, a lane split keeps the same ops but grows the
        // vector width that `devectorize` later unfolds). Refuse a factor that
        // would push the kernel past the render ceiling: the epilogue is
        // superlinear in op count, so emitting one is a hang, not a slow
        // candidate.
        if self.ops.len().0.saturating_mul(u32::from(factor)) > crate::kernel::MAX_OPS / 2 {
            return OpId::NULL;
        }
        let factor_dim = Dim::from(factor);
        match split_mode {
            SplitMode::Local => {
                // A lane split of a kernel that already holds a staged tile
                // makes the tile's readers lane-dependent on indices the tile
                // was neither sized nor filled for. Refuse: staging owns the
                // lanes it shares across, and it runs last in a recipe.
                if self.iter_unordered().any(|(_, op)| matches!(op, Op::Storage { scope: MemScope::Local, .. })) {
                    return OpId::NULL;
                }
                let Op::Range { axis, kind: RangeKind::Group(len_id) } = self.ops[axis_id].op else {
                    return OpId::NULL;
                };
                if !self.is_sym_multiple(len_id, factor_dim) {
                    return OpId::NULL;
                }
                // The quotient stays symbolic when the length is: dividing a
                // provably divisible expression by a constant is exact, and
                // constant folding collapses the `Div` when the length is a
                // constant after all.
                let f_const = self.insert_const_idx_before(axis_id, factor_dim);
                let group_len = self.insert_before(axis_id, Op::Binary { x: len_id, y: f_const, bop: BOp::Div });
                // Index composition for exactly two parts: group * factor + local.
                let zero = self.insert_before(axis_id, Op::Const(Constant::idx(0)));
                let scale = self.insert_before(axis_id, Op::Const(Constant::idx(factor_dim)));
                let group_id = self.insert_before(axis_id, Op::Range { axis, kind: RangeKind::Group(group_len) });
                let scaled = self.insert_before(axis_id, Op::Binary { x: scale, y: group_id, bop: BOp::Mul });
                let acc = self.insert_before(axis_id, Op::Binary { x: scaled, y: zero, bop: BOp::Add });
                let local_id = self.insert_before(axis_id, Op::Range { axis, kind: RangeKind::Local(u32::from(factor)) });

                // The accesses are repaired by the caller only after the
                // composition exists, so the composition itself does not run
                // the shape verifier; the caller verifies.
                self.ops[axis_id].op = Op::Binary { x: acc, y: local_id, bop: BOp::Add };
                local_id
            }
            SplitMode::Group => {
                let Op::Range { axis, kind: RangeKind::Group(len_id) } = self.ops[axis_id].op else {
                    return OpId::NULL;
                };
                if !self.is_sym_multiple(len_id, factor_dim) {
                    return OpId::NULL;
                }
                // Same composition as the Local arm, but the secondary
                // part stays a group range: splitting a group into two
                // nested groups (outer and inner), no lanes involved.
                let f_const = self.insert_const_idx_before(axis_id, factor_dim);
                let group_len = self.insert_before(axis_id, Op::Binary { x: len_id, y: f_const, bop: BOp::Div });
                let zero = self.insert_before(axis_id, Op::Const(Constant::idx(0)));
                let scale = self.insert_before(axis_id, Op::Const(Constant::idx(factor_dim)));
                let group_id = self.insert_before(axis_id, Op::Range { axis, kind: RangeKind::Group(group_len) });
                let scaled = self.insert_before(axis_id, Op::Binary { x: scale, y: group_id, bop: BOp::Mul });
                let acc = self.insert_before(axis_id, Op::Binary { x: scaled, y: zero, bop: BOp::Add });
                let inner_len = self.insert_const_idx_before(axis_id, factor_dim);
                let inner_id = self.insert_before(axis_id, Op::Range { axis, kind: RangeKind::Group(inner_len) });
                self.ops[axis_id].op = Op::Binary { x: acc, y: inner_id, bop: BOp::Add };
                inner_id
            }
            SplitMode::Unroll => {
                // The lane axis is the next free one; nothing runs between
                // the make scan and apply, so the state matches make's view.
                let mut next_lane_axis = 0u64;
                for (_, op) in self.iter_unordered() {
                    if let Op::Dim { axis, .. } = op {
                        next_lane_axis = next_lane_axis.max(u64::from(*axis) + 1)
                    }
                }
                let axis = u32::try_from(next_lane_axis).expect("unroll lane axis overflows u32");
                match self.ops[axis_id].op {
                    Op::Range { axis: group_axis, kind: RangeKind::Group(len_id) } => {
                        // Global -> unroll lanes. Soundness validation first,
                        // no mutation yet: coarsen's gates rooted at the range
                        // whose lanes the split introduces. Whole-view writes
                        // (dst is an SSA value) and shared-memory effects a
                        // lane axis cannot slot refuse the split silently,
                        // mirroring `coarsen`'s refusal contract.
                        let factor = Dim::from(factor);

                        let mut varies: Set<OpId> = Set::default();
                        varies.insert(axis_id);
                        for _ in 0..10_000 {
                            let mut grown = false;
                            for (op, _) in self.iter_unordered() {
                                if !varies.contains(&op) && self.at(op).parameters().any(|p| varies.contains(&p)) {
                                    varies.insert(op);
                                    grown = true;
                                }
                            }
                            if !grown {
                                break;
                            }
                        }
                        let mut valid = true;
                        for (_, op) in self.iter_unordered() {
                            match *op {
                                Op::Store { dst, dst_idx, src, .. } => {
                                    let addr_varies = !dst_idx.is_null() && varies.contains(&dst_idx);
                                    let val_varies = varies.contains(&src);
                                    let base = self.at(dst);
                                    let global = matches!(base, Op::Storage { scope: MemScope::Global, .. } | Op::Param { .. });
                                    if !matches!(base, Op::Storage { .. } | Op::Param { .. })
                                        || (global && !addr_varies)
                                        || (!global
                                            && !matches!(base, Op::Storage { scope: MemScope::Register, .. })
                                            && !addr_varies
                                            && val_varies)
                                    {
                                        valid = false;
                                    }
                                }
                                Op::Copy { dst, dst_idx, .. } => {
                                    let addr_varies = !dst_idx.is_null() && varies.contains(&dst_idx);
                                    let base = self.at(dst);
                                    let global = matches!(base, Op::Storage { scope: MemScope::Global, .. } | Op::Param { .. });
                                    if !matches!(base, Op::Storage { .. } | Op::Param { .. }) || (global && !addr_varies) {
                                        valid = false;
                                    }
                                }
                                _ => {}
                            }
                        }
                        if !valid {
                            return OpId::NULL;
                        }

                        // Unrolling vectorizes every downstream consumer of
                        // the new lanes — including scalar conditionals over
                        // this axis. A bool-len `if` guarding stores (pad's
                        // OOB skip) would then execute all-or-nothing instead
                        // of per-lane, so refuse axes with one depending on
                        // this axis.
                        {
                            let mut op_id = self.next_op(axis_id);
                            while !op_id.is_null() {
                                if let Op::Loop { len, .. } = self.ops[op_id].op
                                    && self.dtype(len) == crate::DType::Bool
                                    && self.depends_on(len, axis_id, &mut Set::default())
                                {
                                    return OpId::NULL;
                                }
                                op_id = self.next_op(op_id);
                            }
                        }

                        // Split the group range: [Group(len/factor), Unroll
                        // lanes]; the composed index rides the inline affine
                        // composition and its
                        // consumers become lane-dependent through the shape
                        // algebra. The quotient is the symbolic `Div` when the
                        // length is symbolic.
                        let f_const = self.insert_const_idx_before(axis_id, factor_dim);
                        let group_len = self.insert_before(axis_id, Op::Binary { x: len_id, y: f_const, bop: BOp::Div });
                        let mut splits = vec![
                            Op::Range { axis: group_axis, kind: RangeKind::Group(group_len) },
                            Op::Dim { axis, len: f_const },
                        ];
                        // Each part's stride is the product of the lengths
                        // inside it. A symbolic length has no value to
                        // multiply, so its stride is unknown; the composition
                        // needs a stride only for the parts it keeps, which are
                        // the constant ones (the unroll lanes). Check before
                        // mutating so a refused split leaves the kernel
                        // untouched.
                        let mut strides: Vec<Option<Dim>> = Vec::new();
                        let mut st: Option<Dim> = Some(1);
                        for op in splits.iter().rev() {
                            strides.push(st);
                            let len = match op {
                                Op::Loop { len, .. } => self.resolve_const(*len).and_then(crate::dtype::Constant::as_dim),
                                Op::Range { kind: RangeKind::Group(len), .. } => {
                                    self.resolve_const(*len).and_then(crate::dtype::Constant::as_dim)
                                }
                                Op::Range { kind: RangeKind::Local(len), .. } => Some(i64::from(*len)),
                                Op::Dim { len, .. } => self.resolve_const(*len).and_then(Constant::as_dim),
                                _ => unreachable!("split can be only index or loop"),
                            };
                            st = st.zip(len).map(|(s, l)| s * l);
                        }
                        strides.reverse();
                        strides.pop();
                        let last_op = splits.pop().unwrap();
                        if strides.iter().any(Option::is_none) {
                            return OpId::NULL;
                        }

                        let mut split_ids: Vec<OpId> = Vec::new();
                        let mut acc = self.insert_before(axis_id, Op::Const(Constant::idx(0)));
                        for (&st, op) in strides.iter().zip(splits) {
                            let Some(st) = st else {
                                return OpId::NULL;
                            };
                            let x = self.insert_before(axis_id, Op::Const(Constant::idx(st)));
                            let y = self.insert_before(axis_id, op);
                            let xy = self.insert_before(axis_id, Op::Binary { x, y, bop: BOp::Mul });
                            acc = self.insert_before(axis_id, Op::Binary { x: xy, y: acc, bop: BOp::Add });
                            split_ids.push(y);
                        }

                        // The accesses are repaired by the caller only after the
                        // composition exists, so the composition itself does not run
                        // the shape verifier; the caller verifies.
                        let y = self.insert_before(axis_id, last_op);
                        split_ids.push(y);
                        self.ops[axis_id].op = Op::Binary { x: acc, y, bop: BOp::Add };
                        let unroll_id = split_ids[1];

                        // Lane-dependent ops in a single program-order pass:
                        // everything consuming the unroll node, plus everything
                        // downstream of a load from an already-grown storage
                        // (values that become lane-varying through grown
                        // storages). Program order visits producers before
                        // consumers, so one pass computes the full closure;
                        // `grows` is consulted inline, so a single
                        // lane-varying access grows the storage it belongs to.
                        let mut lane: Set<OpId> = Set::default();
                        lane.insert(unroll_id);
                        let op_ids: Vec<OpId> = self.ops.ids().collect();
                        let mut grows: Set<OpId> = Set::default();
                        #[cfg(debug_assertions)]
                        let mut visited: Set<OpId> = Set::default();
                        let mut walk_id = self.head;
                        while !walk_id.is_null() {
                            #[cfg(debug_assertions)]
                            {
                                for p in self.at(walk_id).parameters() {
                                    debug_assert!(p.is_null() || visited.contains(&p), "split: use before def in program order");
                                }
                                visited.insert(walk_id);
                            }
                            if !lane.contains(&walk_id)
                                && (self.at(walk_id).parameters().any(|p| lane.contains(&p))
                                    || matches!(self.at(walk_id), Op::Load { src, .. } if grows.contains(src)))
                            {
                                lane.insert(walk_id);
                            }
                            match self.at(walk_id) {
                                Op::Store { dst, dst_idx, src, .. } => {
                                    let is_register = matches!(self.at(*dst), Op::Storage { scope: MemScope::Register, .. });
                                    let lane_dep = lane.contains(src)
                                        || (!dst_idx.is_null() && lane.contains(dst_idx))
                                        || grows.contains(dst);
                                    if is_register && lane_dep {
                                        grows.insert(*dst);
                                    }
                                }
                                Op::Load { src, src_idx, .. } => {
                                    let is_register = matches!(self.at(*src), Op::Storage { scope: MemScope::Register, .. });
                                    let lane_dep = (!src_idx.is_null() && lane.contains(src_idx)) || grows.contains(src);
                                    if is_register && lane_dep {
                                        grows.insert(*src);
                                    }
                                }
                                Op::Copy { dst, dst_idx, .. } => {
                                    let is_register = matches!(self.at(*dst), Op::Storage { scope: MemScope::Register, .. });
                                    let lane_dep = (!dst_idx.is_null() && lane.contains(dst_idx)) || grows.contains(dst);
                                    if is_register && lane_dep {
                                        grows.insert(*dst);
                                    }
                                }
                                _ => {}
                            }
                            walk_id = self.next_op(walk_id);
                        }
                        // Grow the storages themselves: one slot block
                        // per lane.
                        for &growth_id in &grows {
                            match self.at(growth_id) {
                                Op::Storage { dtype, scope, len, .. } => {
                                    let (dtype, scope, len) = (*dtype, *scope, *len);
                                    self.ops[growth_id].op = Op::Storage { dtype, scope, len: len * factor, id: 0 };
                                }
                                _ => unreachable!("lane split grows a storage"),
                            }
                        }
                        // Re-index accesses to grown storages: every address
                        // becomes `idx*factor + lane` (coarsen's slot blocks),
                        // and lane-invariant stored values broadcast across
                        // the slot block as `value + 0*lane`.
                        for &walk_id in &op_ids {
                            match self.ops[walk_id].op {
                                Op::Load { src, src_idx } if grows.contains(&src) => {
                                    let scale = self.insert_const_idx_before(walk_id, factor);
                                    let mul = self.insert_before(walk_id, Op::Binary { x: src_idx, y: scale, bop: BOp::Mul });
                                    let new_idx = self.insert_before(walk_id, Op::Binary { x: mul, y: unroll_id, bop: BOp::Add });
                                    self.ops[walk_id].op = Op::Load { src, src_idx: new_idx };
                                }
                                Op::Store { dst, dst_idx, src } if grows.contains(&dst) => {
                                    let scale = self.insert_const_idx_before(walk_id, factor);
                                    let mul = self.insert_before(walk_id, Op::Binary { x: dst_idx, y: scale, bop: BOp::Mul });
                                    let new_idx = self.insert_before(walk_id, Op::Binary { x: mul, y: unroll_id, bop: BOp::Add });
                                    self.ops[walk_id].op = Op::Store { dst, dst_idx: new_idx, src };
                                }
                                Op::Copy { src, src_idx, dst, dst_idx } if grows.contains(&src) || grows.contains(&dst) => {
                                    let mut new_src_idx = src_idx;
                                    if !new_src_idx.is_null() {
                                        let scale = self.insert_const_idx_before(walk_id, factor);
                                        let mul =
                                            self.insert_before(walk_id, Op::Binary { x: new_src_idx, y: scale, bop: BOp::Mul });
                                        new_src_idx =
                                            self.insert_before(walk_id, Op::Binary { x: mul, y: unroll_id, bop: BOp::Add });
                                    }
                                    let mut new_dst_idx = dst_idx;
                                    if !new_dst_idx.is_null() {
                                        let scale = self.insert_const_idx_before(walk_id, factor);
                                        let mul =
                                            self.insert_before(walk_id, Op::Binary { x: new_dst_idx, y: scale, bop: BOp::Mul });
                                        new_dst_idx =
                                            self.insert_before(walk_id, Op::Binary { x: mul, y: unroll_id, bop: BOp::Add });
                                    }
                                    self.ops[walk_id].op = Op::Copy { src, src_idx: new_src_idx, dst, dst_idx: new_dst_idx };
                                }
                                _ => {}
                            }
                        }
                        unroll_id
                    }
                    Op::Loop { len: len_id } => {
                        // Loop unroll: strip-mine into Loop(len/factor) plus
                        // Unroll lanes, reducing the per-lane values with a
                        // Reduce. No replication: the body stays single,
                        // values widen to lane vectors through the shape
                        // algebra, and the loop-carried accumulation becomes
                        // acc + Reduce(prod) per outer iteration. The whole
                        // loop becomes bare lanes when len == factor.
                        if factor_dim < 2 || !self.is_sym_multiple(len_id, factor_dim) {
                            return OpId::NULL;
                        }

                        // Unrolling vectorizes the whole body — including
                        // scalar conditionals over this axis. A bool-len
                        // `if` guarding stores (pad's OOB skip) would then
                        // execute all-or-nothing instead of per-lane, so
                        // refuse loops with one depending on this axis.
                        {
                            let end = self.get_last_dim_op(axis_id);
                            let mut op_id = self.next_op(axis_id);
                            while op_id != end {
                                if op_id.is_null() {
                                    break;
                                }
                                if let Op::Loop { len, .. } = self.ops[op_id].op
                                    && self.dtype(len) == crate::DType::Bool
                                    && self.depends_on(len, axis_id, &mut Set::default())
                                {
                                    return OpId::NULL;
                                }
                                op_id = self.next_op(op_id);
                            }
                        }

                        // Find the acc.
                        let acc_id;
                        let mut op_id = self.prev_op(axis_id);
                        loop {
                            if op_id.is_null() {
                                return OpId::NULL; // not a reduce, just a loop
                            }
                            match self.ops[op_id].op {
                                Op::Loop { .. } => return OpId::NULL, // nested reduce or no reduce
                                Op::Storage { scope: MemScope::Register, .. } => {
                                    acc_id = op_id;
                                    break;
                                }
                                _ => {}
                            }
                            op_id = self.prev_op(op_id);
                        }

                        // Find the store to acc. The backward scan only
                        // proves a register storage precedes this loop, not
                        // that the loop writes it: a tensorized kernel keeps
                        // its accumulator in fragment slots written by a
                        // nested update. No store before the axis simply means
                        // this loop is not a reduce, so refuse the split.
                        let mut op_id = acc_id;
                        let _acc_init;
                        loop {
                            if let Op::Store { dst, src: x, .. } = self.ops[op_id].op
                                && dst == acc_id
                            {
                                _acc_init = x;
                                break;
                            }
                            op_id = self.next_op(op_id);
                            if op_id == axis_id {
                                return OpId::NULL;
                            }
                        }

                        let mut has_store = false;
                        let mut op_id = self.next_op(axis_id);
                        let endloop_id;
                        loop {
                            match self.ops[op_id].op {
                                Op::Loop { .. } => return OpId::NULL, // no nested loops
                                Op::Store { dst, .. } => {
                                    if has_store {
                                        return OpId::NULL;
                                    }
                                    if !matches!(self.ops[dst].op, Op::Storage { scope: MemScope::Register, .. }) {
                                        return OpId::NULL;
                                    }
                                    has_store = true;
                                }
                                Op::Copy { src, dst, .. } => {
                                    if has_store
                                        || !matches!(self.ops[src].op, Op::Storage { scope: MemScope::Register, .. })
                                        || !matches!(self.ops[dst].op, Op::Storage { scope: MemScope::Register, .. })
                                    {
                                        return OpId::NULL;
                                    }
                                    has_store = true;
                                }
                                Op::EndLoop => {
                                    endloop_id = op_id;
                                    break;
                                }
                                _ => {}
                            }
                            op_id = self.next_op(op_id);
                        }

                        // Unroll gives repetition only through use: side
                        // effects come only from copy and store, so the
                        // loop var must feed every one of them (directly
                        // or transitively). A fed side effect keeps its
                        // repetitions through width; an unfed one would
                        // silently lose them.
                        {
                            let mut unfed = false;
                            let mut use_id = self.next_op(axis_id);
                            while use_id != endloop_id && !unfed {
                                if use_id.is_null() {
                                    break;
                                }
                                match self.ops[use_id].op {
                                    Op::Copy { .. } | Op::Store { .. }
                                        if !self
                                            .at(use_id)
                                            .parameters()
                                            .any(|p| p == axis_id || self.depends_on(p, axis_id, &mut Set::default())) =>
                                    {
                                        unfed = true;
                                    }
                                    _ => {}
                                }
                                use_id = self.next_op(use_id);
                            }
                            if unfed {
                                return OpId::NULL;
                            }
                        }

                        // No body value may escape the loop: post-loop
                        // users would read lane vectors. The acc storage
                        // is defined before the loop; the acc store itself
                        // is the designated exit.
                        let end = self.get_last_dim_op(axis_id);
                        let mut body_set: crate::Set<OpId> = crate::Set::default();
                        body_set.insert(axis_id);
                        let mut walk_id = self.next_op(axis_id);
                        while walk_id != end {
                            if walk_id.is_null() {
                                break;
                            }
                            body_set.insert(walk_id);
                            walk_id = self.next_op(walk_id);
                        }
                        let mut walk_id = self.next_op(end);
                        while !walk_id.is_null() {
                            if self.at(walk_id).parameters().any(|p| body_set.contains(&p)) {
                                return OpId::NULL;
                            }
                            walk_id = self.next_op(walk_id);
                        }

                        // The acc store must combine the acc load with a
                        // lane-varying prod via one Binary; anything else
                        // is not a reducible accumulation.
                        let (acc_store_id, acc_store_idx, acc_store_src) = {
                            let mut found = None;
                            let mut op_id = self.next_op(axis_id);
                            while op_id != endloop_id {
                                if let Op::Store { dst, dst_idx, src } = self.ops[op_id].op
                                    && dst == acc_id
                                {
                                    found = Some((op_id, dst_idx, src));
                                    break;
                                }
                                op_id = self.next_op(op_id);
                            }
                            let Some(f) = found else { return OpId::NULL };
                            f
                        };
                        let acc_load_id = {
                            let mut found = OpId::NULL;
                            let mut op_id = self.next_op(axis_id);
                            while op_id != endloop_id {
                                if let Op::Load { src, .. } = self.ops[op_id].op
                                    && src == acc_id
                                {
                                    found = op_id;
                                    break;
                                }
                                op_id = self.next_op(op_id);
                            }
                            found
                        };
                        if acc_load_id.is_null() {
                            return OpId::NULL;
                        }
                        let (sx, sy, bop) = match self.ops[acc_store_src].op {
                            Op::Binary { x, y, bop } => (x, y, bop),
                            _ => return OpId::NULL,
                        };
                        let x_acc = sx == acc_load_id || self.depends_on(sx, acc_load_id, &mut Set::default());
                        let y_acc = sy == acc_load_id || self.depends_on(sy, acc_load_id, &mut Set::default());
                        if x_acc == y_acc {
                            return OpId::NULL;
                        }
                        let (acc_side, prod_side) = if x_acc { (sx, sy) } else { (sy, sx) };

                        // `depends_on` is transitive, so the acc can sit nested
                        // inside a per-lane chain (`acc + (prod + acc)`, what
                        // `simplify_accumulating_loop` leaves behind). The
                        // operand classified as the acc is then itself
                        // lane-varying, and reducing the other (invariant) side
                        // leaves the lane on the value stored into the scalar
                        // acc slot. Unrolling is a lane reduce only when the acc
                        // operand *is* the acc load.
                        if acc_side != acc_load_id {
                            return OpId::NULL;
                        }
                        // ...and only when the other operand actually carries
                        // the split axis: an axis-invariant prod would be added
                        // once instead of once per iteration.
                        if !self.depends_on(prod_side, axis_id, &mut Set::default()) {
                            return OpId::NULL;
                        }

                        // Next free lane axis for the Unroll node.
                        let mut next_lane_axis = 0u64;
                        for (_, op) in self.iter_unordered() {
                            if let Op::Dim { axis, .. } = op {
                                next_lane_axis = next_lane_axis.max(u64::from(*axis) + 1)
                            }
                        }
                        let lane_axis = u32::try_from(next_lane_axis).expect("unroll lane axis overflows u32");

                        // Lane composition: bare lanes when the factor
                        // covers the loop, else outer * factor + lane. A
                        // symbolic length is never assumed to equal the
                        // factor, so it takes the strip-mined form.
                        let len = self.resolve_const(len_id).and_then(Constant::as_dim);
                        let unroll_id = if len == Some(factor_dim) {
                            let factor = self.insert_const_idx_before(axis_id, factor_dim);
                            self.ops[axis_id].op = Op::Dim { axis: lane_axis, len: factor };
                            self.remove_op(endloop_id);
                            axis_id
                        } else {
                            let new_len = match self.resolve_const(len_id).and_then(Constant::as_dim) {
                                // A known length keeps its folded quotient; a
                                // symbolic one carries the exact `Div`.
                                Some(l) => self.insert_const_idx_before(axis_id, l / factor_dim),
                                None => {
                                    let f_const = self.insert_const_idx_before(axis_id, factor_dim);
                                    self.insert_before(axis_id, Op::Binary { x: len_id, y: f_const, bop: BOp::Div })
                                }
                            };
                            let outer_id = self.insert_before(axis_id, Op::Loop { len: new_len });
                            let stride = self.insert_before(axis_id, Op::Const(Constant::idx(factor_dim)));
                            let scaled = self.insert_before(axis_id, Op::Binary { x: outer_id, y: stride, bop: BOp::Mul });
                            let lane_id = self.insert_before(axis_id, Op::Dim { axis: lane_axis, len: stride });
                            self.ops[axis_id].op = Op::Binary { x: scaled, y: lane_id, bop: BOp::Add };
                            lane_id
                        };

                        // Reduce the prod side; the acc side stays scalar.
                        let red = self.insert_before(acc_store_id, Op::Reduce { x: prod_side, rop: bop, reduce_axis: unroll_id });
                        let (nx, ny) = if x_acc { (acc_side, red) } else { (red, acc_side) };
                        self.ops[acc_store_id].op = Op::Store {
                            dst: acc_id,
                            dst_idx: acc_store_idx,
                            src: self.insert_before(acc_store_id, Op::Binary { x: nx, y: ny, bop }),
                        };

                        unroll_id
                    }
                    _ => OpId::NULL,
                }
            }
            SplitMode::Loop => {
                // Strip-mine into a nested loop: the new loop goes right
                // after the split site, its end lands at the kernel tail.
                // No reduce: plain nesting needs no lane combine.
                let (outer_len_id, is_loop) = match self.ops[axis_id].op {
                    Op::Range { kind: RangeKind::Group(len_id), .. } => (len_id, false),
                    Op::Loop { len: len_id } => (len_id, true),
                    _ => return OpId::NULL,
                };
                if !self.is_sym_multiple(outer_len_id, factor_dim) {
                    return OpId::NULL;
                }
                let f_const = self.insert_const_idx_before(axis_id, factor_dim);
                let outer_len = self.insert_before(axis_id, Op::Binary { x: outer_len_id, y: f_const, bop: BOp::Div });
                let outer = if is_loop {
                    Op::Loop { len: outer_len }
                } else {
                    let Op::Range { axis, .. } = self.ops[axis_id].op else {
                        return OpId::NULL;
                    };
                    Op::Range { axis, kind: RangeKind::Group(outer_len) }
                };
                let inner_len = self.insert_const_idx_before(axis_id, factor_dim);
                // A split loop closes at the original loop's end; a split
                // range extends to the kernel tail.
                if is_loop {
                    self.insert_after(self.get_last_dim_op(axis_id), Op::EndLoop);
                }
                // Index composition for exactly two parts: outer * factor + inner.
                let zero = self.insert_before(axis_id, Op::Const(Constant::idx(0)));
                let scale = self.insert_before(axis_id, Op::Const(Constant::idx(factor_dim)));
                let outer_id = self.insert_before(axis_id, outer);
                let scaled = self.insert_before(axis_id, Op::Binary { x: scale, y: outer_id, bop: BOp::Mul });
                let acc = self.insert_before(axis_id, Op::Binary { x: scaled, y: zero, bop: BOp::Add });
                let inner_id = self.insert_before(axis_id, Op::Loop { len: inner_len });

                // The accesses are repaired by the caller only after the
                // composition exists, so the composition itself does not run
                // the shape verifier; the caller verifies.
                self.ops[axis_id].op = Op::Binary { x: acc, y: inner_id, bop: BOp::Add };
                if !is_loop {
                    self.push_back(Op::EndLoop);
                }
                inner_id
            }
        }
    }

    /// Read-only counterpart of [`Kernel::split`]'s refusal contract: `true`
    /// only when `split(axis_id, split_mode, factor)` would apply.
    ///
    /// A make function uses this to enumerate variants without cloning or
    /// mutating the kernel. Every `return OpId::NULL` in `split` has a
    /// matching `return false` here, so a config this admits is a config
    /// `split` applies; a config it refuses is not enumerated at all, because
    /// an applied optimization never fails.
    pub(crate) fn can_split(&self, axis_id: OpId, split_mode: SplitMode, factor: u16) -> bool {
        // The render ceiling: a split multiplies the IR it renders.
        if self.ops.len().0.saturating_mul(u32::from(factor)) > crate::kernel::MAX_OPS / 2 {
            return false;
        }
        let factor_dim = Dim::from(factor);
        match split_mode {
            SplitMode::Local => {
                // A lane split on top of a staged tile is refused.
                if self.iter_unordered().any(|(_, op)| matches!(op, Op::Storage { scope: MemScope::Local, .. })) {
                    return false;
                }
                let Op::Range { kind: RangeKind::Group(len_id), .. } = self.ops[axis_id].op else {
                    return false;
                };
                self.is_sym_multiple(len_id, factor_dim)
            }
            SplitMode::Group => {
                let Op::Range { kind: RangeKind::Group(len_id), .. } = self.ops[axis_id].op else {
                    return false;
                };
                self.is_sym_multiple(len_id, factor_dim)
            }
            SplitMode::Unroll => match self.ops[axis_id].op {
                Op::Range { kind: RangeKind::Group(len_id), .. } => {
                    if !self.is_sym_multiple(len_id, factor_dim) {
                        return false;
                    }
                    // Soundness: the lane closure the split introduces must
                    // only feed per-lane addresses, exactly as the mutation
                    // path validates before it touches the kernel.
                    let mut varies: Set<OpId> = Set::default();
                    varies.insert(axis_id);
                    for _ in 0..10_000 {
                        let mut grown = false;
                        for (op, _) in self.iter_unordered() {
                            if !varies.contains(&op) && self.at(op).parameters().any(|p| varies.contains(&p)) {
                                varies.insert(op);
                                grown = true;
                            }
                        }
                        if !grown {
                            break;
                        }
                    }
                    for (_, op) in self.iter_unordered() {
                        match *op {
                            Op::Store { dst, dst_idx, src, .. } => {
                                let addr_varies = !dst_idx.is_null() && varies.contains(&dst_idx);
                                let val_varies = varies.contains(&src);
                                let base = self.at(dst);
                                let global = matches!(base, Op::Storage { scope: MemScope::Global, .. } | Op::Param { .. });
                                if !matches!(base, Op::Storage { .. } | Op::Param { .. })
                                    || (global && !addr_varies)
                                    || (!global
                                        && !matches!(base, Op::Storage { scope: MemScope::Register, .. })
                                        && !addr_varies
                                        && val_varies)
                                {
                                    return false;
                                }
                            }
                            Op::Copy { dst, dst_idx, .. } => {
                                let addr_varies = !dst_idx.is_null() && varies.contains(&dst_idx);
                                let base = self.at(dst);
                                let global = matches!(base, Op::Storage { scope: MemScope::Global, .. } | Op::Param { .. });
                                if !matches!(base, Op::Storage { .. } | Op::Param { .. }) || (global && !addr_varies) {
                                    return false;
                                }
                            }
                            _ => {}
                        }
                    }
                    // A bool-len `if` over this axis would execute
                    // all-or-nothing once unrolled.
                    let mut op_id = self.next_op(axis_id);
                    while !op_id.is_null() {
                        if let Op::Loop { len, .. } = self.ops[op_id].op
                            && self.dtype(len) == crate::DType::Bool
                            && self.depends_on(len, axis_id, &mut Set::default())
                        {
                            return false;
                        }
                        op_id = self.next_op(op_id);
                    }
                    true
                }
                Op::Loop { len: len_id } => {
                    // Loop unroll: strip-mine plus a Reduce of the lane
                    // product into the accumulator store.
                    if factor_dim < 2 || !self.is_sym_multiple(len_id, factor_dim) {
                        return false;
                    }
                    {
                        let end = self.get_last_dim_op(axis_id);
                        let mut op_id = self.next_op(axis_id);
                        while op_id != end {
                            if op_id.is_null() {
                                break;
                            }
                            if let Op::Loop { len, .. } = self.ops[op_id].op
                                && self.dtype(len) == crate::DType::Bool
                                && self.depends_on(len, axis_id, &mut Set::default())
                            {
                                return false;
                            }
                            op_id = self.next_op(op_id);
                        }
                    }
                    // The accumulator: a register storage preceding the loop
                    // with no other loop in between.
                    let acc_id;
                    let mut op_id = self.prev_op(axis_id);
                    loop {
                        if op_id.is_null() {
                            return false;
                        }
                        match self.ops[op_id].op {
                            Op::Loop { .. } => return false,
                            Op::Storage { scope: MemScope::Register, .. } => {
                                acc_id = op_id;
                                break;
                            }
                            _ => {}
                        }
                        op_id = self.prev_op(op_id);
                    }
                    // The loop must write it: an init store exists before it.
                    op_id = acc_id;
                    loop {
                        if let Op::Store { dst, .. } = self.ops[op_id].op
                            && dst == acc_id
                        {
                            break;
                        }
                        op_id = self.next_op(op_id);
                        if op_id == axis_id {
                            return false;
                        }
                    }
                    // The body is one loop, at most one register side effect,
                    // and the loop var feeds every side effect.
                    let mut has_store = false;
                    let endloop_id;
                    let mut op_id = self.next_op(axis_id);
                    loop {
                        if op_id.is_null() {
                            return false;
                        }
                        match self.ops[op_id].op {
                            Op::Loop { .. } => return false,
                            Op::Store { dst, .. } => {
                                if has_store {
                                    return false;
                                }
                                if !matches!(self.ops[dst].op, Op::Storage { scope: MemScope::Register, .. }) {
                                    return false;
                                }
                                has_store = true;
                            }
                            Op::Copy { src, dst, .. } => {
                                if has_store
                                    || !matches!(self.ops[src].op, Op::Storage { scope: MemScope::Register, .. })
                                    || !matches!(self.ops[dst].op, Op::Storage { scope: MemScope::Register, .. })
                                {
                                    return false;
                                }
                                has_store = true;
                            }
                            Op::EndLoop => {
                                endloop_id = op_id;
                                break;
                            }
                            _ => {}
                        }
                        op_id = self.next_op(op_id);
                    }
                    {
                        let mut unfed = false;
                        let mut use_id = self.next_op(axis_id);
                        while use_id != endloop_id && !unfed {
                            if use_id.is_null() {
                                break;
                            }
                            match self.ops[use_id].op {
                                Op::Copy { .. } | Op::Store { .. }
                                    if !self
                                        .at(use_id)
                                        .parameters()
                                        .any(|p| p == axis_id || self.depends_on(p, axis_id, &mut Set::default())) =>
                                {
                                    unfed = true;
                                }
                                _ => {}
                            }
                            use_id = self.next_op(use_id);
                        }
                        if unfed {
                            return false;
                        }
                    }
                    // No body value may escape the loop.
                    let end = self.get_last_dim_op(axis_id);
                    let mut body_set: Set<OpId> = Set::default();
                    body_set.insert(axis_id);
                    let mut walk_id = self.next_op(axis_id);
                    while walk_id != end {
                        if walk_id.is_null() {
                            break;
                        }
                        body_set.insert(walk_id);
                        walk_id = self.next_op(walk_id);
                    }
                    let mut walk_id = self.next_op(end);
                    while !walk_id.is_null() {
                        if self.at(walk_id).parameters().any(|p| body_set.contains(&p)) {
                            return false;
                        }
                        walk_id = self.next_op(walk_id);
                    }
                    // The acc store combines the acc load with a lane-varying
                    // product through one binary, and the acc operand is the
                    // load itself (not a nested chain).
                    let acc_store_src = {
                        let mut found = None;
                        let mut op_id = self.next_op(axis_id);
                        while op_id != endloop_id {
                            if let Op::Store { dst, src, .. } = self.ops[op_id].op
                                && dst == acc_id
                            {
                                found = Some(src);
                                break;
                            }
                            op_id = self.next_op(op_id);
                        }
                        let Some(src) = found else { return false };
                        src
                    };
                    let acc_load_id = {
                        let mut found = OpId::NULL;
                        let mut op_id = self.next_op(axis_id);
                        while op_id != endloop_id {
                            if let Op::Load { src, .. } = self.ops[op_id].op
                                && src == acc_id
                            {
                                found = op_id;
                                break;
                            }
                            op_id = self.next_op(op_id);
                        }
                        found
                    };
                    if acc_load_id.is_null() {
                        return false;
                    }
                    let (sx, sy) = match self.ops[acc_store_src].op {
                        Op::Binary { x, y, .. } => (x, y),
                        _ => return false,
                    };
                    let x_acc = sx == acc_load_id || self.depends_on(sx, acc_load_id, &mut Set::default());
                    let y_acc = sy == acc_load_id || self.depends_on(sy, acc_load_id, &mut Set::default());
                    if x_acc == y_acc {
                        return false;
                    }
                    let (acc_side, prod_side) = if x_acc { (sx, sy) } else { (sy, sx) };
                    if acc_side != acc_load_id {
                        return false;
                    }
                    self.depends_on(prod_side, axis_id, &mut Set::default())
                }
                _ => false,
            },
            SplitMode::Loop => {
                let len_id = match self.ops[axis_id].op {
                    Op::Range { kind: RangeKind::Group(len_id), .. } | Op::Loop { len: len_id } => len_id,
                    _ => return false,
                };
                self.is_sym_multiple(len_id, factor_dim)
            }
        }
    }
}

impl Kernel {
    /// Make the split optimization: scan the kernel for splittable axis_ids and
    /// emit one config per (axis_id, factor, mode).
    ///
    /// Validity for lane-emitting modes is checked here so `apply` can assume
    /// a validated config; the boolean-loop gate for local splits and the
    /// lane factor caps live here for the same reason.
    pub fn opt_split(&self) -> Box<dyn Optimization> {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("opt_split");
        let dev_info = self.dev_info();

        // Kernel-wide facts, one pass: boolean loops and staged tiles gate
        // local splits; tile-shaped accesses (rank > 1) and barriers refuse to
        // share the kernel with lane splits.
        let mut bool_loop = false;
        let mut shared = false;
        let mut tile_access = false;
        let mut barrier = false;
        let mut local_axis_sizes: crate::Map<u32, u32> = crate::Map::default();
        for (_, op) in self.iter_unordered() {
            match *op {
                Op::Loop { len } if self.dtype(len) == crate::DType::Bool => bool_loop = true,
                Op::Storage { scope: MemScope::Local, .. } => shared = true,
                Op::Range { axis, kind: RangeKind::Local(len) } => {
                    local_axis_sizes.entry(axis).or_insert(len);
                }
                Op::Load { src_idx, .. } | Op::Store { dst_idx: src_idx, .. } | Op::Copy { src_idx, .. }
                    if !src_idx.is_null() && self.shape(src_idx).len() > 1 =>
                {
                    tile_access = true;
                }
                Op::Barrier => barrier = true,
                _ => {}
            }
        }
        let op_len: u64 = self.ops.len().0 as u64;

        // Once a staged tile exists, the thread and loop decomposition is
        // pinned: a lane or loop split would move work the tile was sized and
        // filled for. The recipes apply their splits *before* staging, so this
        // only refuses the unsound order.
        if shared {
            return Box::new(OptSplit { configs: Vec::new() });
        }

        let used_threads: u32 = local_axis_sizes.values().product();
        let remaining_threads = if local_axis_sizes.is_empty() {
            dev_info.max_local_threads
        } else {
            dev_info.max_local_threads / used_threads
        };

        let mut configs = Vec::new();

        // Tenstorrent tiles are architecturally 32-wide: 32 is the only
        // factor, and the search explores which axes to tile instead.
        let tt = dev_info.tenstorrent;
        let group_unroll: &[u64] = if tt { &[32] } else { &[16, 8, 4] };
        let loop_factors: &[u64] = if tt { &[32] } else { &[8, 16, 4, 2, 32] };

        let mut op_id = self.head;
        while !op_id.is_null() {
            match self.ops[op_id].op {
                Op::Range { axis, kind: RangeKind::Group(len) } => {
                    // Divisibility is decided symbolically: a range whose
                    // length is a symbolic expression (a `Param` times a
                    // constant, an index sum) is split when it is provably a
                    // multiple of the factor, never because it happened to
                    // resolve. Bounds that need the actual value (the
                    // remaining trip count) hold only for a resolved length;
                    // an unresolved one is not assumed small.
                    let len_value = self.resolve_const(len).and_then(crate::dtype::Constant::as_dim);
                    // Global -> local: hardware-aligned factors, bounded by the
                    // free local thread budget and the per-axis local limit.
                    if !bool_loop && !shared && !local_axis_sizes.contains_key(&axis) {
                        let max_per_axis = dev_info.max_local_work_dims[axis as usize];
                        let mut l_factors: Vec<u32> = if tt { vec![32] } else { vec![64, 32, 16, 8, 4, 2] };
                        l_factors.retain(|&f| {
                            self.is_sym_multiple(len, Dim::from(f))
                                && f <= remaining_threads
                                && f <= max_per_axis
                                && u64::from(f) * op_len <= 10_000
                        });
                        for f in l_factors {
                            configs.push((op_id, SplitMode::Local, f as u16));
                        }
                    }
                    // Global -> unroll lanes: vectorized per-thread loads and
                    // stores. Barriers and tile accesses refuse to coexist
                    // with a new lane axis; tile accesses would gain a third
                    // lane axis and barriers pin ordering around them.
                    if !tile_access && !barrier {
                        for &f in group_unroll {
                            let f_dim = Dim::try_from(f).expect("lane factor overflows i64");
                            if self.is_sym_multiple(len, f_dim) && len_value.is_none_or(|l| l / f_dim > 0) && f * op_len <= 10_000
                            {
                                configs.push((op_id, SplitMode::Unroll, f as u16));
                            }
                        }
                    }
                }
                Op::Loop { len } => {
                    if self.dtype(len) == crate::DType::Bool {
                        op_id = self.next_op(op_id);
                        continue;
                    }
                    let len_value = self.resolve_const(len).and_then(crate::dtype::Constant::as_dim);
                    if len_value.is_some_and(|l| l < 2) {
                        op_id = self.next_op(op_id);
                        continue;
                    }
                    for &f in loop_factors {
                        if !self.is_sym_multiple(len, Dim::try_from(f).expect("loop factor overflows i64")) {
                            continue;
                        }
                        if f * op_len <= 10_000 {
                            configs.push((op_id, SplitMode::Unroll, f as u16));
                        }
                    }
                    // Plain nested loops (the deleted `SplitLoop`): large
                    // loops strip-mine without lanes or reduces.
                    if len_value.is_none_or(|l| l >= 16) {
                        for &f in loop_factors {
                            if self.is_sym_multiple(len, Dim::try_from(f).expect("loop factor overflows i64")) {
                                configs.push((op_id, SplitMode::Loop, f as u16));
                            }
                        }
                    }
                }
                _ => {}
            }
            op_id = self.next_op(op_id);
        }
        // A config this constructor can spell but the split itself would refuse
        // is not a config: an applied optimization never fails, so the refusal
        // belongs at enumeration. `can_split` mirrors every refusal in
        // `split`, so what is left is exactly what applies.
        configs.retain(|&(axis_id, mode, factor)| self.can_split(axis_id, mode, factor));
        Box::new(OptSplit { configs })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DType;
    use crate::backend::{DTypeCapability, DeviceInfo};
    use crate::kernel::{Dev, MemScope, OpId};
    use std::sync::Arc;

    fn cpu() -> DeviceInfo {
        DeviceInfo {
            compute: 1_000_000,
            max_global_work_dims: vec![Dim::from(1_000_000_000); 3],
            max_local_threads: 1024,
            max_local_work_dims: vec![1024, 1024, 1024],
            preferred_vector_size: 8,
            local_mem_size: 8192,
            max_register_bytes: 256_000,
            tensor_cores: false,
            warp_size: 1,
            cc: [0, 0],
            dtype_capability: [DTypeCapability::all(); DType::N_DTYPES],
            has_native_exp2: false,
            supported_vec_lens: vec![2, 4, 8, 16],
            vector_depth: 1,
            tenstorrent: false,
            tile: [1, 1],
            tile_sizes: vec![],
            mma_variants: vec![],
            num_circular_buffers: 0,
            has_openmp: false,
            name: "cpu".into(),
        }
    }

    /// A reduce loop over 64 iterations splits at factor 4: the loop
    /// strip-mines to 16 trips, the lane dimension becomes an
    /// `Op::Unroll` vector, and the per-lane values reduce through a
    /// single `Op::Reduce`. The accumulator keeps length 1.
    #[test]
    fn split_reduce_loop_unrolls_into_tree() {
        let mut k = Kernel::new(Dev::Auto);
        k.dev_info = Some(Arc::new(cpu()));
        let inp = k.param(DType::F32);
        let out = k.param_mut(DType::F32);
        let acc = k.storage(DType::F32, MemScope::Register, 1);
        let init = k.const_val(0.0f32);
        k.store(acc, init, 0i64);
        let loop_id = {
            let mut lv = OpId::NULL;
            let acc_ref = acc;
            k.loop_over(64i64, |k, lv_id| {
                lv = lv_id;
                let x = k.load(inp, lv_id);
                let prev = k.load(acc_ref, 0i64);
                let sum = k.add(prev, x);
                k.store(acc_ref, sum, 0i64);
            });
            lv
        };
        let result = k.load(acc, 0i64);
        k.store(out, result, 0i64);

        // Apply the structural split via the optimization interface: one
        // reduce-loop unroll config at factor 4.
        super::super::autotune::Optimization::apply(&OptSplit { configs: vec![(loop_id, SplitMode::Unroll, 4)] }, &mut k, 0);
        k.verify();

        // The accumulator stays scalar.
        assert!(matches!(k.at(acc), Op::Storage { len, scope: MemScope::Register, .. } if *len == 1));
        // Vector form: one Add reduce over the k-lane, unroll nodes
        // present for the lane dimension.
        let mut reduces = 0;
        let mut unrolls = 0;
        for (_, op) in k.iter_unordered() {
            if matches!(op, Op::Reduce { rop, .. } if *rop == crate::kernel::BOp::Add) {
                reduces += 1;
            }
            if let Op::Dim { len, .. } = op
                && k.resolve_const(*len) == Some(crate::dtype::Constant::new(4i64))
            {
                unrolls += 1;
            }
        }
        assert_eq!(reduces, 1);
        assert!(unrolls >= 1);
        // The loop strip-mined to 16 trips.
        let mut sixteens = 0;
        for (_, op) in k.iter_unordered() {
            if let Op::Loop { len } = op
                && k.resolve_const(*len) == Some(crate::dtype::Constant::new(16i64))
            {
                sixteens += 1;
            }
        }
        assert_eq!(sixteens, 1);
    }

    /// A group range whose lane-dependent value flows into a scalar register
    /// accumulator: splitting by unroll grows the accumulator to one slot
    /// per lane (coarsen's slotting), re-indexes its accesses, and verifies.
    #[test]
    fn split_group_unroll_grows_acc() {
        let mut k = Kernel::new(Dev::Auto);
        k.dev_info = Some(Arc::new(cpu()));
        let inp = k.param(DType::F32);
        let out = k.param_mut(DType::F32);
        let acc = k.storage(DType::F32, MemScope::Register, 1);
        let g = k.group_range(0, 64i64);
        let x = k.load(inp, g);
        let prev = k.load(acc, 0i64);
        let sum = k.add(x, prev);
        k.store(acc, sum, 0i64);
        let result = k.load(acc, 0i64);
        k.store(out, result, g);

        // Apply the structural split via the optimization interface: one
        // group lane config at factor 8.
        super::super::autotune::Optimization::apply(&OptSplit { configs: vec![(g, SplitMode::Unroll, 8)] }, &mut k, 0);
        k.verify();

        // The accumulator grew to one slot per lane.
        assert!(matches!(k.at(acc), Op::Storage { len, scope: MemScope::Register, .. } if *len == 8));
        let mut unrolls = 0;
        for (_, op) in k.iter_unordered() {
            if let Op::Dim { len, .. } = op
                && k.resolve_const(*len) == Some(crate::dtype::Constant::new(8i64))
            {
                unrolls += 1
            }
        }
        assert!(unrolls >= 1);
    }

    /// A group range split into local threads composes index = group*8+local.
    #[test]
    fn split_global_to_local_composes_index() {
        let mut k = Kernel::new(Dev::Auto);
        k.dev_info = Some(Arc::new(cpu()));
        let inp = k.param(DType::F32);
        let out = k.param_mut(DType::F32);
        let g = k.group_range(0, 64i64);
        let x = k.load(inp, g);
        k.store(out, x, g);

        // Apply the structural split via the optimization interface: one
        // local config at factor 8.
        super::super::autotune::Optimization::apply(&OptSplit { configs: vec![(g, SplitMode::Local, 8)] }, &mut k, 0);
        k.verify();

        let mut groups = 0;
        let mut locals = 0;
        for (id, op) in k.iter_unordered() {
            match op {
                Op::Range { kind: RangeKind::Group(len), .. } => {
                    assert_ne!(id, g, "the original range was composed away");
                    assert_eq!(k.resolve_const(*len).and_then(crate::dtype::Constant::as_dim), Some(8));
                    groups += 1;
                }
                Op::Range { kind: RangeKind::Local(8), .. } => locals += 1,
                _ => {}
            }
        }
        assert_eq!(groups, 1);
        assert_eq!(locals, 1);
    }
}
