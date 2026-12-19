// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Accumulator-loop mask simplification.
//!
//! A scalar accumulation loop can carry the same predicate both inside the
//! loop and around its final value:
//!
//! ```text
//! acc = 0
//! for k in 0..N {
//!     inner = cond ? prod : 0
//!     acc = acc + inner
//! }
//! out = cond ? cast(acc) : 0
//! ```
//!
//! The outer select discards every value accumulated when `cond` is false, so
//! the inner select is redundant. This pass rewrites the accumulating add to
//! use the inner select's true arm directly and leaves the outer mask intact.

use crate::{
    dtype::Constant,
    kernel::{BOp, Kernel, MemScope, Op, OpId},
};

impl Kernel {
    /// Remove the redundant inner select from an accumulator loop when every
    /// post-loop read of the accumulator is masked by the same predicate.
    pub(crate) fn simplify_accumulator_masks(&mut self) {
        let is_zero = |k: &Kernel, o: OpId| {
            matches!(
                k.resolve_const(o).and_then(Constant::as_dim),
                Some(0)
            )
        };
        let before = |k: &Kernel, a: OpId, b: OpId| -> bool {
            let mut id = k.head;
            while !id.is_null() {
                if id == a {
                    return true;
                }
                if id == b {
                    return false;
                }
                id = k.next_op(id);
            }
            false
        };
        let after = |k: &Kernel, a: OpId, b: OpId| -> bool { a != b && !before(k, a, b) };
        let value_only = |k: &Kernel,
                          select: OpId,
                          acc: OpId,
                          loop_id: OpId,
                          end_loop: OpId|
         -> bool {
            let mut work = vec![select];
            let mut seen: Vec<OpId> = Vec::new();
            let mut steps = 0usize;
            while let Some(cur) = work.pop() {
                steps += 1;
                if steps > 256 {
                    return false;
                }
                for (uid, user) in k.iter_unordered().filter(|(_, op)| op.parameters().any(|p| p == cur)) {
                    if seen.contains(&uid) {
                        continue;
                    }
                    seen.push(uid);
                    if !(after(k, uid, loop_id) && before(k, uid, end_loop)) {
                        return false;
                    }
                    match *user {
                        Op::Binary { .. } | Op::Unary { .. } | Op::Cast { .. } | Op::Bitcast { .. } => work.push(uid),
                        Op::Select { cond, .. } if cond == cur => return false,
                        Op::Select { .. } => work.push(uid),
                        Op::Store { dst, dst_idx, src } => {
                            if dst_idx == cur || dst != acc || src != cur {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }
            }
            true
        };

        let mut rewrites: Vec<(OpId, OpId, OpId)> = Vec::new();
        let mut value_rewrites: Vec<(OpId, OpId)> = Vec::new();
        let mut loop_id = self.head;
        while !loop_id.is_null() {
            if !matches!(self.at(loop_id), Op::Loop { .. }) {
                loop_id = self.next_op(loop_id);
                continue;
            }
            let mut depth = 0u32;
            let mut end_loop = OpId::NULL;
            let mut cur = self.next_op(loop_id);
            while !cur.is_null() {
                match self.at(cur) {
                    Op::Loop { .. } => depth += 1,
                    Op::EndLoop if depth == 0 => {
                        end_loop = cur;
                        break;
                    }
                    Op::EndLoop => depth -= 1,
                    _ => {}
                }
                cur = self.next_op(cur);
            }
            if end_loop.is_null() {
                loop_id = self.next_op(loop_id);
                continue;
            }

            // Find the accumulate updates directly in this loop: a store of
            // `acc + value` into a scalar register accumulator.
            let mut candidates: Vec<(OpId, OpId, OpId, OpId, Option<(OpId, OpId)>)> = Vec::new();
            let mut body_depth = 0u32;
            let mut body_id = self.next_op(loop_id);
            while body_id != end_loop {
                match self.at(body_id) {
                    Op::Loop { .. } => {
                        body_depth += 1;
                        body_id = self.next_op(body_id);
                        continue;
                    }
                    Op::EndLoop => {
                        body_depth -= 1;
                        body_id = self.next_op(body_id);
                        continue;
                    }
                    _ => {}
                }
                if body_depth == 0
                    && let Op::Store { dst: acc, dst_idx, src: sum } = *self.at(body_id)
                    && matches!(self.at(acc), Op::Storage { scope: MemScope::Register, len: 1, .. })
                    && is_zero(self, dst_idx)
                    && let Op::Binary { x, y, bop: BOp::Add } = *self.at(sum)
                {
                    let is_acc_load = |o: OpId| {
                        matches!(self.at(o), Op::Load { src: s, src_idx } if *s == acc && is_zero(self, *src_idx))
                    };
                    let (load_id, value_id) = if is_acc_load(x) {
                        (x, y)
                    } else if is_acc_load(y) {
                        (y, x)
                    } else {
                        (OpId::NULL, OpId::NULL)
                    };
                    if !load_id.is_null() {
                        let inner = match *self.at(value_id) {
                            Op::Select { cond, if_true, .. } => Some((cond, if_true)),
                            _ => None,
                        };
                        candidates.push((acc, body_id, sum, load_id, inner));
                    }
                }
                body_id = self.next_op(body_id);
            }

            for (acc, update, sum, acc_load, inner) in candidates {
                // Every access to the accumulator inside the loop must be the
                // accumulating load/store pair; accesses before the loop are
                // unaffected, while every post-loop load must be masked below.
                let mut loop_ops = 0usize;
                let mut after_loads: Vec<OpId> = Vec::new();
                let mut valid = true;
                let mut scan = self.head;
                while !scan.is_null() {
                    match *self.at(scan) {
                        Op::Store { dst, .. } if dst == acc => {
                            if scan == update {
                                loop_ops += 1;
                            } else if after(self, scan, loop_id) {
                                valid = false;
                            }
                        }
                        Op::Load { src, src_idx } if src == acc && is_zero(self, src_idx) => {
                            if scan == acc_load {
                                loop_ops += 1;
                            } else if after(self, scan, end_loop) {
                                after_loads.push(scan);
                            } else if !before(self, scan, loop_id) {
                                valid = false;
                            }
                        }
                        Op::Load { src, .. } if src == acc => valid = false,
                        Op::Copy { src, dst, .. } if src == acc || dst == acc => valid = false,
                        _ => {}
                    }
                    scan = self.next_op(scan);
                }
                if !valid || loop_ops != 2 || after_loads.is_empty() {
                    continue;
                }

                // Every post-loop load must pass uniquely through casts to a
                // select with the loaded value as its true arm, so the false
                // value never depends on the accumulator.
                let mut all_masked = true;
                let mut mask_cond: Option<OpId> = None;
                for after_load in after_loads {
                    let mut cur_id = after_load;
                    let mut masked = false;
                    for _ in 0..32 {
                        let mut users = self
                            .iter_unordered()
                            .filter(|(_, op)| op.parameters().any(|p| p == cur_id))
                            .map(|(id, op)| (id, op.clone()));
                        let Some((uid, user)) = users.next() else { break };
                        if users.next().is_some() {
                            break;
                        }
                        match user {
                            Op::Cast { x, .. } | Op::Bitcast { x, .. } if x == cur_id => cur_id = uid,
                            Op::Select { cond: c2, if_true: t2, if_false: f2 } if t2 == cur_id && f2 != cur_id => {
                                if mask_cond.is_some_and(|prev| prev != c2) {
                                    all_masked = false;
                                }
                                mask_cond = Some(c2);
                                masked = true;
                                break;
                            }
                            _ => break,
                        }
                    }
                    if !masked {
                        all_masked = false;
                        break;
                    }
                }
                if all_masked && let Some(cond) = mask_cond {
                    let value_id = match *self.at(sum) {
                        Op::Binary { x, y, .. } => {
                            if x == acc_load {
                                y
                            } else {
                                x
                            }
                        }
                        _ => OpId::NULL,
                    };
                    let inner_ok = inner
                        .filter(|(sel_cond, _)| *sel_cond == cond)
                        .filter(|_| matches!(self.at(value_id), Op::Select { .. }));
                    if let Some((_, if_true)) = inner_ok {
                        rewrites.push((sum, value_id, if_true));
                    }
                    let inner_id = if inner_ok.is_some() { value_id } else { OpId::NULL };
                    let mut sel_id = self.next_op(loop_id);
                    while sel_id != end_loop {
                        if let Op::Select { cond: c2, if_true, .. } = *self.at(sel_id)
                            && c2 == cond
                            && sel_id != inner_id
                            && value_only(self, sel_id, acc, loop_id, end_loop)
                        {
                            value_rewrites.push((sel_id, if_true));
                        }
                        sel_id = self.next_op(sel_id);
                    }
                }
            }
            loop_id = self.next_op(loop_id);
        }

        if rewrites.is_empty() && value_rewrites.is_empty() {
            return;
        }
        for (sum, select, value) in rewrites {
            if let Op::Binary { x, y, .. } = &mut self.ops[sum].op {
                if *x == select {
                    *x = value;
                } else if *y == select {
                    *y = value;
                }
            }
        }
        for (select, value) in value_rewrites {
            self.remap(select, value);
        }
        self.verify();
    }
}
