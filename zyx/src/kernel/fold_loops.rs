// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! ## Loop Folding (`fold_loops.rs`)
//!
//! This module optimizes loops that iteratively accumulate values into a closed-form
//! computation. The classic pattern this transforms is:
//!
//! ```c
//! acc = 0           // register storage, length 1
//! acc[0] = 0       // store init value at index 0
//! for (i = 0; i < n; i++) {
//!     tmp = acc[0]            // load accumulator
//!     tmp = tmp + f(i)        // add new value
//!     acc[0] = tmp            // store back to accumulator
//! }
//! result = acc[0]            // load after loop
//! ```
//!
//! This is essentially computing something like `sum(f(0) + f(1) + ... + f(n-1))` or
//! `arange(0, n, 1).sum()`. The `fold_loops` optimization detects this pattern and replaces
//! it with a direct closed-form computation instead of iterating.
//!
//! The transformation works by:
//! 1. Detecting the accumulate pattern (a register write, loop, load-add-store sequence)
//! 2. Analyzing what value is being accumulated (must be loop-index-based arithmetic)
//! 3. If it's a simple pattern (like sum of 0+1+2+...), replace with arithmetic formula

use crate::{
    Set,
    dtype::{Constant, DType},
    kernel::{BOp, IDX_T, Kernel, MemScope, Op, OpId, RangeKind},
    shape::Dim,
};

impl Kernel {
    /// Main entry point for loop folding optimization.
    /// Scans through operations looking for accumulating loops that can be simplified.
    /// Currently processes only one such loop per call (bails early after first match).
    pub(crate) fn simplify_accumulating_loop(&mut self) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("simplify_accumulating_loop");
        let mut op_id = self.head;
        while !op_id.is_null() {
            if self.fold_loop(op_id) {
                break;
            }
            op_id = self.next_op(op_id);
        }
        self.verify();
    }

    /// Attempts to fold a specific accumulating loop starting at the given accumulator storage.
    ///
    /// This is the main pattern matcher for `fold_loops`. It looks for:
    ///
    /// 1. A register storage with length 1 (the accumulator variable)
    /// 2. An initial store to index 0 (the init value)
    /// 3. A Loop (the accumulating iteration)
    /// 4. The accumulate pattern inside the loop (load, add, store)
    /// 5. A load after the loop (the final value)
    ///
    /// Returns true if the loop was successfully folded, false otherwise.
    /// On success, the loop and accumulator are removed and replaced with closed-form ops.
    fn fold_loop(&mut self, acc_id: OpId) -> bool {
        // Check that acc_id is a register storage with length 1 (scalar accumulator)
        let &Op::Storage { dtype: acc_dtype, scope, len, .. } = self.at(acc_id) else {
            return false;
        };
        if len != 1 {
            return false;
        }
        // We only fold register-scoped accumulators; global/local have different semantics
        if scope != MemScope::Register {
            return false;
        }

        // Find the initial store to the accumulator (acc[0] = init_value)
        let mut store_id = self.next_op(acc_id);
        while !store_id.is_null() {
            if let &Op::Store { dst, dst_idx, .. } = self.at(store_id)
                && dst == acc_id
            {
                // Looking for store at index 0 (the init value)
                if let Op::Const(cst) = self.at(dst_idx)
                    && cst.as_dim() == Some(0)
                {
                    break;
                }
            }
            store_id = self.next_op(store_id);
        }
        if store_id.is_null() {
            return false;
        }

        // Skip forward until we find the Loop, guarding against other uses of accumulator
        // (if accumulator is used elsewhere, we can't fold)
        let mut loop_id = self.next_op(store_id);
        while !loop_id.is_null() {
            if matches!(self.at(loop_id), Op::Loop { .. }) {
                break;
            }
            // If accumulator is touched before the loop by anything other than the init store, abort
            match self.at(loop_id) {
                Op::Load { src, .. } if *src == acc_id => return false,
                Op::Store { dst, .. } if *dst == acc_id => return false,
                Op::Copy { src, dst, .. } if *src == acc_id || *dst == acc_id => {
                    return false;
                }
                _ => {}
            }
            loop_id = self.next_op(loop_id);
        }
        let Op::Loop { .. } = self.at(loop_id) else { return false };

        // Identify the accumulate pattern inside the loop
        // Pattern: load(acc[0]) -> add(value) -> store(acc[0])
        let Some((accumulated_value_id, after_loop_load_id)) = self.identify_accumulate_pattern(acc_id, loop_id) else {
            return false;
        };

        // Re-find the initial store to get the init_value (we need it for closed-form)
        let mut search_id = self.next_op(acc_id);
        let mut store_id = OpId::NULL;
        while !search_id.is_null() {
            if let &Op::Store { dst, .. } = self.at(search_id)
                && dst == acc_id
            {
                store_id = search_id;
                break;
            }
            search_id = self.next_op(search_id);
        }
        if store_id.is_null() {
            return false;
        }

        // : Replace the loop with closed-form arithmetic (arange)
        if self.replace_arange_loop(acc_id, store_id, loop_id, accumulated_value_id, after_loop_load_id) {
            return true;
        }

        // : Replace the loop with closed-form arithmetic (gather)
        if self.replace_gather_loop(acc_dtype, loop_id, accumulated_value_id, after_loop_load_id) {
            return true;
        }

        // Invariant step: no body op mentions the loop id, so every
        // iteration repeats identically. Closed form per update op:
        // Add -> init + n*step, Mul -> init * step^n, Max -> max(init, step).
        let &Op::Loop { len: loop_len_id } = self.at(loop_id) else {
            return false;
        };
        let Some(n) = self.resolve_const(loop_len_id).and_then(Constant::as_dim) else {
            return false;
        };
        // Strict gate: direct loop_id use nowhere in the body region.
        let mut body = self.next_op(loop_id);
        let mut depth = 0u32;
        let mut endloop_id = OpId::NULL;
        while !body.is_null() {
            match self.at(body) {
                Op::Loop { .. } => depth += 1,
                Op::EndLoop if depth > 0 => depth -= 1,
                Op::EndLoop => {
                    endloop_id = body;
                    break;
                }
                _ => {}
            }
            if self.at(body).parameters().any(|p| p == loop_id) {
                return false;
            }
            body = self.next_op(body);
        }
        if endloop_id.is_null() {
            return false;
        }
        // No body-defined variant value used after the loop either.
        let mut after = self.next_op(endloop_id);
        while !after.is_null() {
            if self.at(after).parameters().any(|p| p == loop_id) {
                return false;
            }
            after = self.next_op(after);
        }
        // Re-link the update op exactly through the body acc store.
        let mut update_bop = None;
        let mut op = self.next_op(loop_id);
        while op != endloop_id {
            if let Op::Store { dst, src, .. } = self.at(op)
                && *dst == acc_id
                && let Op::Binary { x, y, bop } = self.at(*src)
                && matches!(bop, BOp::Add | BOp::Mul | BOp::Max)
                && *x == accumulated_value_id
                && let Op::Load { src: load_src, .. } = self.at(*y)
                && *load_src == acc_id
            {
                update_bop = Some(*bop);
                break;
            }
            op = self.next_op(op);
        }
        let Some(bop) = update_bop else { return false };
        // The step must dominate the loop (defined before it); a body-
        // defined step is LICM's job on a later round, not ours.
        let mut op = self.next_op(loop_id);
        while op != endloop_id {
            if op == accumulated_value_id {
                return false;
            }
            op = self.next_op(op);
        }
        let &Op::Store { src: init_id, .. } = self.at(store_id) else {
            return false;
        };
        let step_id = accumulated_value_id;
        // n == 0: the body never runs, the result is the init value.
        // n >= 1: closed form per update op.
        if n == 0 {
            let init_op = self.at(init_id).clone();
            self.ops[after_loop_load_id].op = init_op;
        } else {
            let result_id = match bop {
                BOp::Add => {
                    let n_id = self.insert_before(after_loop_load_id, Op::Const(Constant::idx(n)));
                    let n_typed = self.insert_before(after_loop_load_id, Op::Cast { x: n_id, dtype: acc_dtype });
                    let prod_id = self.insert_before(after_loop_load_id, Op::Binary { x: n_typed, y: step_id, bop: BOp::Mul });
                    self.insert_before(after_loop_load_id, Op::Binary { x: init_id, y: prod_id, bop: BOp::Add })
                }
                BOp::Mul => {
                    let n_id = self.insert_before(after_loop_load_id, Op::Const(Constant::idx(n)));
                    let n_typed = self.insert_before(after_loop_load_id, Op::Cast { x: n_id, dtype: acc_dtype });
                    let pow_id = self.insert_before(after_loop_load_id, Op::Binary { x: step_id, y: n_typed, bop: BOp::Pow });
                    self.insert_before(after_loop_load_id, Op::Binary { x: init_id, y: pow_id, bop: BOp::Mul })
                }
                BOp::Max => self.insert_before(after_loop_load_id, Op::Binary { x: init_id, y: step_id, bop: BOp::Max }),
                _ => unreachable!("invariant fold gated to Add/Mul/Max"),
            };
            let result_op = self.at(result_id).clone();
            self.ops[after_loop_load_id].op = result_op;
        }
        // Remove the loop body, the loop, the init store, the accumulator.
        let mut current = self.next_op(loop_id);
        while !current.is_null() {
            let next = self.next_op(current);
            if matches!(self.at(current), Op::EndLoop) {
                self.remove_op(current);
                break;
            }
            self.remove_op(current);
            current = next;
        }
        self.remove_op(loop_id);
        self.remove_op(store_id);
        self.remove_op(acc_id);
        self.verify();
        true
    }

    /// Identifies the accumulate pattern inside a loop.
    ///
    /// Looks for this specific sequence inside the loop:
    /// - Load from accumulator at index 0
    /// - Binary add with some value
    /// - Store back to accumulator at index 0
    ///
    /// If found, returns the accumulated value ID and the load after the loop.
    /// The accumulated value is typically something like `i` or `i*i` (loop-index-based).
    fn identify_accumulate_pattern(&self, acc_id: OpId, loop_id: OpId) -> Option<(OpId, OpId)> {
        let mut load_id = loop_id;
        loop {
            if let Op::Load { src, .. } = self.ops[load_id].op
                && src == acc_id
            {
                break;
            }
            load_id = self.next_op(load_id);
        }

        let &Op::Load { src, src_idx: index } = self.at(load_id) else {
            return None;
        };
        let &Op::Const(index) = self.at(index) else { return None };
        if index.as_dim() != Some(0) {
            return None;
        }
        if src != acc_id {
            return None;
        }

        let mut add_id = self.next_op(load_id);
        let accumulated_value_id = loop {
            if add_id.is_null() {
                return None;
            }
            match self.at(add_id) {
                Op::EndLoop => {
                    return None;
                }
                Op::Store { dst, .. } if *dst == acc_id => return None,
                Op::Copy { dst, .. } if *dst == acc_id => return None,
                Op::Binary { x, y, bop: BOp::Add | BOp::Mul | BOp::Max } if *y == load_id => break *x,
                _ => {}
            }
            add_id = self.next_op(add_id);
        };

        let store_id = self.next_op(add_id);
        let &Op::Store { dst, dst_idx: index, src: x } = self.at(store_id) else {
            return None;
        };
        let &Op::Const(index) = self.at(index) else { return None };
        if index.as_dim() != Some(0) {
            return None;
        }
        if dst != acc_id || x != add_id {
            return None;
        }

        let endloop_id = self.next_op(store_id);
        let Op::EndLoop = self.at(endloop_id) else { return None };

        let load2_id = self.next_op(endloop_id);
        let &Op::Load { src, src_idx: index } = self.at(load2_id) else {
            return None;
        };
        let &Op::Const(index) = self.at(index) else { return None };
        if index.as_dim() != Some(0) {
            return None;
        }
        if src != acc_id {
            return None;
        }

        Some((accumulated_value_id, load2_id))
    }

    /// Detects and replaces the `index_select`/`gather` loop pattern.
    ///
    /// Pattern:
    /// ```c
    /// acc = 0;
    /// for (i = 0; i < dim_size; i++) {
    ///     if (index == i) {
    ///         acc += source;
    ///     }
    /// }
    /// ```
    ///
    /// Replaces with:
    /// ```c
    /// i = index
    /// acc = source;
    /// ```
    ///
    /// `mask * source` reaches this pass in either spelling: the product
    /// itself, or the `select(mask, source, 0)` rewrite that
    /// `algebraic_simplifications` makes for `cast(bool) * value` (a Bool is
    /// 0/1, so the product is a pick). Both are the same indicator, so both
    /// are folded here — the Select form is what a gather actually looks like
    /// after the default epilogue.
    fn replace_gather_loop(
        &mut self,
        _acc_dtype: DType,
        loop_id: OpId,
        accumulated_value_id: OpId,
        after_loop_load_id: OpId,
    ) -> bool {
        // Peel through Cast ops to find the mask-and-value product
        // (e.g., f32(select(mask, source, 0))).
        let acc_id = self.peel_casts(accumulated_value_id);
        let (source_id, indices_id, offset) = match *self.at(acc_id) {
            Op::Binary { x, y, bop: BOp::Mul } => {
                if let Some((indices_id, offset)) = self.get_indices(x, loop_id) {
                    (y, indices_id, offset)
                } else if let Some((indices_id, offset)) = self.get_indices(y, loop_id) {
                    (x, indices_id, offset)
                } else {
                    return false;
                }
            }
            // `select(cond, source, 0)` is `float(cond) * source`. Only the
            // zero false-arm qualifies: it is the indicator's "no value",
            // and the true-arm must carry the source (no constant).
            Op::Select { cond, if_true, if_false } => {
                let zero = self.peel_casts(if_false);
                if !matches!(self.at(zero), Op::Const(c) if c.is_zero()) {
                    return false;
                }
                let Some((indices_id, offset)) = self.get_indices(cond, loop_id) else {
                    return false;
                };
                (if_true, indices_id, offset)
            }
            _ => return false,
        };

        // Sort it so that indices_id comes first in the loop body
        let mut parents = Set::default();
        let mut params = vec![indices_id];
        while let Some(parent) = params.pop() {
            if parents.insert(parent) {
                params.extend(self.ops[parent].op.parameters());
            }
        }
        // The invariant chain is hoisted out of the body before the loop's
        // end. An op that already sits before the loop is loop-invariant by
        // position; an op
        // inside the body is only invariant while it reads no storage the body
        // declares or writes. A load of such a storage is written by the loop
        // itself (an inner accumulator, whose own loop folds separately), so
        // hoisting it would leave the load above the store that initialises the
        // storage: an uninitialised read, and an out-of-range index derived from
        // it. Refuse the rewrite instead — the enclosing loop stays, and the
        // inner one folds on its own.
        if parents.contains(&loop_id) {
            return false;
        }
        let mut body_storages = Set::default();
        let mut op_id = loop_id;
        while op_id != after_loop_load_id {
            match self.at(op_id) {
                Op::Storage { .. } => {
                    body_storages.insert(op_id);
                }
                Op::Store { dst, .. } | Op::Copy { dst, .. } => {
                    body_storages.insert(*dst);
                }
                _ => {}
            }
            op_id = self.next_op(op_id);
        }
        for &parent in &parents {
            if let Op::Load { src, .. } = self.at(parent)
                && body_storages.contains(src)
            {
                return false;
            }
        }
        let after_loop = self.next_op(loop_id);
        let after_indices = self.next_op(indices_id);
        let mut op_id = loop_id;
        while op_id != after_indices && op_id != after_loop_load_id {
            let next = self.next_op(op_id);
            if parents.contains(&op_id) {
                self.move_op_before(op_id, after_loop);
            }
            op_id = next;
        }

        //println!("Applying loop removal with loop_id={loop_id}, indices_id={indices_id}, source_id={source_id}");

        self.ops[loop_id].op = Op::Const(Constant::idx(0));

        //let Op::Loop { len: loop_len } = self.ops[loop_id].op else { return false };

        // Convert indices to IDX_T. The mask may compare an affine function of
        // the loop variable (`(loop + 1) - 1`, which is what a cumsum-based
        // `arange` leaves behind), so the index the body must run at is
        // `token - offset`, not `token`.
        let loop_replace = self.insert_after(indices_id, Op::Cast { x: indices_id, dtype: IDX_T });
        let loop_replace = if offset == 0 {
            loop_replace
        } else {
            let c = self.insert_after(loop_replace, Op::Const(Constant::idx(offset)));
            self.insert_after(c, Op::Binary { x: loop_replace, y: c, bop: BOp::Sub })
        };

        let endloop_id = self.prev_op(after_loop_load_id);
        let mut op_id = self.next_op(loop_replace);
        while op_id != endloop_id {
            for param in self.ops[op_id].op.parameters_mut() {
                if *param == loop_id {
                    *param = loop_replace;
                }
            }
            op_id = self.next_op(op_id);
        }
        self.remove_op(endloop_id);
        // Replace accumulator load
        self.remap(after_loop_load_id, source_id);
        self.verify();
        true
    }

    /// Find the equality op
    fn get_indices(&self, mask_id: OpId, loop_id: OpId) -> Option<(OpId, i64)> {
        let Op::Binary { x, y, bop: BOp::Eq } = self.ops[self.peel_casts(mask_id)].op else {
            return None;
        };
        if let Some(offset) = self.loop_offset(x, loop_id) {
            return Some((y, offset));
        }
        if let Some(offset) = self.loop_offset(y, loop_id) {
            return Some((x, offset));
        }
        None
    }

    /// How far `op_id` is from the loop variable, when it is an affine
    /// function of it: `loop`, `loop + c`, `loop - c`, through casts.
    ///
    /// A cumsum-based `arange` reaches the kernel as `(loop + 1) - 1`, so a
    /// strict "is the loop variable" test misses the one-hot mask even though
    /// its value is exactly the loop index.
    fn loop_offset(&self, op_id: OpId, loop_id: OpId) -> Option<i64> {
        let op_id = self.peel_casts(op_id);
        if op_id == loop_id {
            return Some(0);
        }
        let &Op::Binary { x, y, bop } = self.at(op_id) else {
            return None;
        };
        match bop {
            BOp::Add => {
                if let Some(c) = self.const_int(y) {
                    return self.loop_offset(x, loop_id).map(|o| o.saturating_add(c));
                }
                if let Some(c) = self.const_int(x) {
                    return self.loop_offset(y, loop_id).map(|o| o.saturating_add(c));
                }
                None
            }
            BOp::Sub => {
                if let Some(c) = self.const_int(y) {
                    return self.loop_offset(x, loop_id).map(|o| o.saturating_sub(c));
                }
                None
            }
            _ => None,
        }
    }

    /// The integer value of a constant (through casts), if it has one.
    fn const_int(&self, op_id: OpId) -> Option<i64> {
        match self.at(self.peel_casts(op_id)) {
            Op::Const(c) => c.as_dim(),
            _ => None,
        }
    }

    /// Check if `op_id` traces back to `loop_id` through Casts
    /// Peel through consecutive Cast ops to find the inner op
    fn peel_casts(&self, mut op_id: OpId) -> OpId {
        loop {
            match self.ops[op_id].op {
                Op::Cast { x, .. } => op_id = x,
                _ => return op_id,
            }
        }
    }

    /// Replaces a loop with closed-form arithmetic if possible.
    ///
    /// This analyzes what value is being accumulated and tries to replace the iteration
    /// with a direct formula. For example, if accumulating `i` from 0 to n-1:
    /// - Original: sum = 0; for(i=0;i<n;i++) sum += i;
    /// - Closed form: sum = (n-1) * n / 2
    ///
    /// The arithmetic formula generated is:
    ///   result = (gidx + offset) * step
    /// Where `offset` = `loop_len` - `c` - 1 (for summing `0..n-1`, this is `n-1`)
    /// And step is the multiplication factor if the value is like `i*i` (step=1) or `2*i` (step=2)
    ///
    /// Returns true if closed-form was applied, false if the pattern can't be simplified.
    fn replace_arange_loop(
        &mut self,
        acc_id: OpId,
        store_id: OpId,
        loop_id: OpId,
        accumulated_value_id: OpId,
        after_loop_load_id: OpId,
    ) -> bool {
        let &Op::Loop { len: loop_len_id } = self.at(loop_id) else {
            return false;
        };
        let Some(loop_len) = self.resolve_const(loop_len_id).and_then(crate::dtype::Constant::as_dim) else {
            return false;
        };
        let &Op::Storage { dtype, scope: MemScope::Register, len, .. } = self.at(acc_id) else {
            return false;
        };
        if len != 1 {
            return false;
        }

        // A branchless indicator inside a loop may carry a loop-invariant
        // validity guard: `select(inv && (loop + gidx >= c), k, 0)`. Fold the
        // loop-variant comparison into the closed form and keep the invariant
        // guard as a select around the result. The guard factors must all be
        // defined before the loop, so they are constant across every
        // iteration; any other factor is the comparison the arange fold
        // recognizes.
        type Guarded = (Dim, Dim, Dim, Dim, OpId, bool, Vec<OpId>);
        let mut guarded: Option<Guarded> = None;
        if let Op::Select { cond, if_true, if_false } = *self.at(accumulated_value_id) {
            let cond = self.peel_casts(cond);
            if matches!(self.at(cond), Op::Binary { bop: BOp::And, .. }) {
                let t = self.peel_casts(if_true);
                let f = self.peel_casts(if_false);
                if let (Op::Const(one), Op::Const(zero)) = (self.at(t), self.at(f))
                    && let (Some(mul_const), Some(0)) = (one.as_dim(), zero.as_dim())
                {
                    let before_loop = |o: OpId| {
                        let mut p = self.head;
                        while !p.is_null() {
                            if p == loop_id {
                                return false;
                            }
                            if p == o {
                                return true;
                            }
                            p = self.next_op(p);
                        }
                        false
                    };
                    let mut stack = vec![cond];
                    let mut inv = Vec::new();
                    let mut cmp = None;
                    let mut ok = true;
                    while let Some(c) = stack.pop() {
                        if let Op::Binary { x, y, bop: BOp::And } = *self.at(c) {
                            stack.push(y);
                            stack.push(x);
                        } else if before_loop(c) {
                            inv.push(c);
                        } else if cmp.is_none() {
                            cmp = Some(c);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok
                        && !inv.is_empty()
                        && let Some(cmp) = cmp
                        && let Some((a, b, c, m, gidx, inclusive)) = self.trace_cmpgt(cmp, mul_const, loop_id)
                    {
                        guarded = Some((a, b, c, m, gidx, inclusive, inv));
                    }
                }
            }
        }
        let (a, b, c, mul_const, gidx_id, inclusive, guard) = match guarded {
            Some((a, b, c, m, gidx, inclusive, inv)) => (a, b, c, m, gidx, inclusive, Some(inv)),
            None => {
                let Some((a, b, c, m, gidx, inclusive)) = self.trace_to_linear_comparison(accumulated_value_id, loop_id) else {
                    return false;
                };
                if !self.is_condition_based_accumulation(accumulated_value_id) {
                    return false;
                }
                (a, b, c, m, gidx, inclusive, None)
            }
        };

        if a != 1 || b != 1 {
            return false;
        }

        let step = mul_const;
        // `a OP b > c` counts `loop_len - c - 1` iterations; `>= c` counts one more.
        let offset = if inclusive {
            loop_len - c as Dim
        } else {
            loop_len - c as Dim - 1
        };
        let offset_id = self.insert_before(after_loop_load_id, Op::Const(Constant::idx(offset)));
        let sum_id = self.insert_before(after_loop_load_id, Op::Binary { x: gidx_id, y: offset_id, bop: BOp::Add });
        let step_id = self.insert_before(after_loop_load_id, Op::Const(Constant::idx(step)));
        let result_id = self.insert_before(after_loop_load_id, Op::Binary { x: sum_id, y: step_id, bop: BOp::Mul });

        if let Some(inv) = guard {
            let &Op::Store { src: init_id, .. } = self.at(store_id) else {
                return false;
            };
            let cast_id = self.insert_before(after_loop_load_id, Op::Cast { x: result_id, dtype });
            let mut cond_id = inv[0];
            for &factor in &inv[1..] {
                cond_id = self.insert_before(after_loop_load_id, Op::Binary { x: cond_id, y: factor, bop: BOp::And });
            }
            self.ops[after_loop_load_id].op = Op::Select { cond: cond_id, if_true: cast_id, if_false: init_id };
        } else {
            self.ops[after_loop_load_id].op = Op::Cast { x: result_id, dtype };
        }

        // Remove the now-obsolete loop operations (Loop, body, EndLoop, init store, accumulator storage)
        let mut current = self.next_op(loop_id);
        while !current.is_null() {
            let next = self.next_op(current);
            if matches!(self.at(current), Op::EndLoop) {
                self.remove_op(current);
                break;
            }
            self.remove_op(current);
            current = next;
        }
        self.remove_op(loop_id);
        self.remove_op(store_id);
        self.remove_op(acc_id);

        self.verify();
        true
    }

    /// Traces through operations to find a linear comparison pattern.
    ///
    /// This walks backwards from the accumulated value to find:
    /// - A multiplication by a constant (like 1*i, 2*i, etc.)
    /// - An addition with the loop index
    /// - A comparison gt with a threshold
    ///
    /// Returns (a, b, c, `mul_const`, gidx) where the pattern being accumulated is:
    ///   `a * (loop_idx + b) * mul_const < c`
    /// Or for simple sum-of-index case: `loop_idx < n`
    ///
    /// For example, if accumulating `i` (the loop index directly):
    ///   a=1, b=1, c=n, `mul_const`=1, gidx is the loop index variable
    fn trace_to_linear_comparison(&self, accumulated_value_id: OpId, loop_id: OpId) -> Option<(Dim, Dim, Dim, Dim, OpId, bool)> {
        if let Op::Range { kind: RangeKind::Group(_), .. } = self.at(accumulated_value_id) {
            return None;
        }

        if let Op::Cast { x, .. } = self.at(accumulated_value_id) {
            return self.trace_cmpgt(*x, 1, loop_id);
        }

        if let Op::Select { cond, if_true, if_false } = self.at(accumulated_value_id) {
            // Branchless mask from linearize: `select(cond, k, 0)` is the
            // same 0/k indicator the old mask-multiply produced. Peel
            // casts on the arms and require a const zero false arm; the
            // const true arm scales the count.
            let t = self.peel_casts(*if_true);
            let f = self.peel_casts(*if_false);
            let (Op::Const(one), Op::Const(zero)) = (self.at(t), self.at(f)) else {
                return None;
            };
            let (Some(mul_const), Some(0)) = (one.as_dim(), zero.as_dim()) else {
                return None;
            };
            return self.trace_cmpgt(self.peel_casts(*cond), mul_const, loop_id);
        }

        if let Op::Binary { x: mul_x, y: mul_y, bop: BOp::Mul } = self.at(accumulated_value_id) {
            let mul_const = if let Op::Const(c) = self.at(*mul_x) {
                c.as_dim().unwrap_or(1)
            } else if let Op::Const(c) = self.at(*mul_y) {
                c.as_dim().unwrap_or(1)
            } else {
                return None;
            };
            let next_op = if let Op::Const(_) = self.at(*mul_x) { *mul_y } else { *mul_x };
            if let Op::Cast { x, .. } = self.at(next_op) {
                return self.trace_cmpgt(*x, mul_const, loop_id);
            }
        }

        if let Op::Binary { x: add_x, y: add_y, bop: BOp::Add } = self.at(accumulated_value_id) {
            if let Op::Cast { x, .. } = self.at(*add_x) {
                return self.trace_cmpgt(*x, 1, loop_id);
            }
            if let Op::Cast { x, .. } = self.at(*add_y) {
                return self.trace_cmpgt(*x, 1, loop_id);
            }
            let next_op = *add_x;
            if let Op::Cast { x, .. } = self.at(next_op) {
                let mul_const = if let Op::Cast { .. } = self.at(*add_y) { 2 } else { 1 };
                return self.trace_cmpgt(*x, mul_const, loop_id);
            }
            let next_op = *add_y;
            if let Op::Cast { x, .. } = self.at(next_op) {
                let mul_const = if let Op::Cast { .. } = self.at(*add_x) { 2 } else { 1 };
                return self.trace_cmpgt(*x, mul_const, loop_id);
            }
        }

        None
    }

    /// Looks for a comparison pattern: `loop_idx + offset > threshold` (or `>=`).
    ///
    /// This is the innermost pattern we expect: a Binary with Cmpgt/Cmpge where one operand
    /// is the loop index plus/minus a constant, and the other is a constant threshold.
    /// `>=` (inclusive) sets the returned `bool` so the caller counts one extra iteration.
    ///
    /// Example: `gidx + 1 > n` returns (1, 1, n, `mul_const`, gidx, false)
    fn trace_cmpgt(&self, op_id: OpId, mul_const: Dim, loop_id: OpId) -> Option<(Dim, Dim, Dim, Dim, OpId, bool)> {
        if let Op::Binary { x, y, bop: bop @ (BOp::Cmpgt | BOp::Cmpge) } = self.at(op_id) {
            let c = if let Op::Const(threshold) = self.at(*y) {
                threshold.as_dim().unwrap_or(0)
            } else {
                return None;
            };

            // `>=` (inclusive) counts one more iteration than `>` (strict).
            let inclusive = matches!(bop, BOp::Cmpge);

            if let Op::Binary { x: add_x, y: add_y, bop: BOp::Add } = self.at(*x) {
                let gidx = if *add_x == loop_id {
                    Some(*add_y)
                } else if *add_y == loop_id {
                    Some(*add_x)
                } else {
                    // The operand need not name the loop directly: `linearize`
                    // splits a flattened lane index back into its high and low
                    // parts (`(flat >> k) + (flat & (2^k - 1))`) before the
                    // comparison, so recover `loop + gidx` from that split.
                    self.trace_flattened_index(*x, loop_id)
                };
                if let Some(gidx) = gidx {
                    // We need to check gidx is declared before loop
                    let mut x = gidx;
                    while x != op_id {
                        if x == loop_id {
                            return Some((1, 1, c, mul_const, gidx, inclusive));
                        }
                        x = self.next_op(x);
                    }
                }
            }
            // Fallback: the comparison may be a ceil-style mask
            // `((k + gidx + coeff*loop) >> 1) > 0` that folds to `gidx > 0` at
            // `loop == 0` and is always true for `loop >= 1`. See trace_masked_ceil.
            if let Some(gidx) = self.trace_masked_ceil(op_id, loop_id) {
                return Some((1, 1, c, mul_const, gidx, false));
            }
        }
        None
    }

    /// Recovers `loop + gidx` from a flattened lane index split back into its
    /// parts: `(flat >> k) + (flat & (2^k - 1))` with `flat = low + 2^k * loop`
    /// (either addend order; the multiple spelled as a multiply or a shift).
    ///
    /// For `low < 2^k` the split is exact: `flat >> k == loop` and
    /// `flat & (2^k - 1) == low`, so the compared value is `loop + low` — the
    /// same shape as the direct `Add` case in [`Self::trace_cmpgt`]. Returns
    /// the part that is not the loop; the bounds prove `low < 2^k`.
    fn trace_flattened_index(&self, op_id: OpId, loop_id: OpId) -> Option<OpId> {
        let &Op::Binary { x, y, bop: BOp::Add } = self.at(op_id) else {
            return None;
        };
        // One arm shifts, the other masks; both read the same flattened index.
        let (shift_arm, mask_arm) = match (self.at(x), self.at(y)) {
            (Op::Binary { bop: BOp::BitShiftRight, .. }, _) => (x, y),
            (_, Op::Binary { bop: BOp::BitShiftRight, .. }) => (y, x),
            _ => return None,
        };
        let &Op::Binary { x: flat, y: shift, bop: BOp::BitShiftRight } = self.at(shift_arm) else {
            return None;
        };
        let k = self.resolve_const(shift).and_then(|c| c.as_dim())?;
        if !(1..63).contains(&k) {
            return None;
        }
        let bits = 1i64 << k;
        let &Op::Binary { x: mask_x, y: mask_y, bop: BOp::BitAnd } = self.at(mask_arm) else {
            return None;
        };
        let (mask, mask_flat) = match (self.at(mask_x), self.at(mask_y)) {
            (Op::Const(c), _) => (c.as_dim(), mask_y),
            (_, Op::Const(c)) => (c.as_dim(), mask_x),
            _ => return None,
        };
        if mask != Some(bits - 1) || mask_flat != flat {
            return None;
        }
        // `flat = low + 2^k * high`; the multiple is a multiply or a shift.
        let scaled = |t: OpId| -> Option<OpId> {
            match *self.at(t) {
                Op::Binary { x, y, bop: BOp::Mul } => {
                    let (c, other) = match (self.at(x), self.at(y)) {
                        (Op::Const(c), _) => (c.as_dim(), y),
                        (_, Op::Const(c)) => (c.as_dim(), x),
                        _ => return None,
                    };
                    (c == Some(bits)).then_some(other)
                }
                Op::Binary { x, y, bop: BOp::BitShiftLeft } => {
                    (self.resolve_const(y).and_then(|c| c.as_dim()) == Some(k)).then_some(x)
                }
                _ => None,
            }
        };
        let &Op::Binary { x: add_x, y: add_y, bop: BOp::Add } = self.at(flat) else {
            return None;
        };
        let (low, high) = match scaled(add_y) {
            Some(high) => (add_x, high),
            None => (add_y, scaled(add_x)?),
        };
        // The split is only exact when the low part fits below the mask.
        let low = self.peel_casts(low);
        let high = self.peel_casts(high);
        let bounds = self.compute_bounds();
        let fits = |t: OpId| bounds.get(&t).is_some_and(|&(_, hi)| hi < bits);
        if high == loop_id && fits(low) {
            Some(low)
        } else if low == loop_id && fits(low) {
            Some(high)
        } else {
            None
        }
    }

    /// Matches a ceil-style mask: `((k + gidx + coeff*loop) >> 1) > 0`.
    ///
    /// For unsigned arithmetic, `(x >> 1) > 0` is equivalent to `x >= 2`. With
    /// `k == 1` and `coeff >= 1`, `k + gidx + coeff*loop >= 2` fails only at
    /// `loop == 0` when `gidx == 0`. The number of true iterations over
    /// `loop in 0..len` is therefore `len - 1 + min(gidx, 1)`, which equals
    /// `gidx + len - 1` when the bounds of `gidx` are contained in `{0, 1}`.
    ///
    /// Returns the gidx op if the mask is of this form and the bounds check
    /// holds; the caller can then use the standard `(gidx + len - 1) * step`
    /// closed form.
    fn trace_masked_ceil(&self, mask_id: OpId, loop_id: OpId) -> Option<OpId> {
        let Op::Binary { x, y, bop: BOp::Cmpgt } = self.at(mask_id) else {
            return None;
        };
        let Op::Const(threshold) = self.at(*y) else {
            return None;
        };
        if threshold.as_dim() != Some(0) {
            return None;
        }
        let Op::Binary { x: sh_x, y: sh_y, bop: BOp::BitShiftRight } = self.at(*x) else {
            return None;
        };
        let Op::Const(shift) = self.at(*sh_y) else {
            return None;
        };
        if shift.as_dim() != Some(1) {
            return None;
        }
        let (k, coeff, gidx) = self.peel_mask_add(*sh_x, loop_id, 0, 0, OpId::NULL)?;
        if k != 1 || coeff == 0 || gidx == OpId::NULL {
            return None;
        }
        // Only safe when the outer index is provably in {0, 1}.
        let bounds = self.compute_bounds();
        match bounds.get(&gidx) {
            Some((_, hi)) if *hi <= 1 => Some(gidx),
            _ => None,
        }
    }

    /// Peels an addition tree rooted at `id` into `k + coeff * loop_id + gidx`.
    ///
    /// Returns `(k, coeff, gidx)` where `k` is the accumulated constant, `coeff`
    /// is the coefficient of the loop variable, and `gidx` is the single
    /// non-constant, non-loop term. Returns `None` if the tree contains anything
    /// else (e.g. multiple outer variables or a loop-dependent gidx).
    fn peel_mask_add(&self, id: OpId, loop_id: OpId, k: i64, coeff: Dim, gidx: OpId) -> Option<(i64, Dim, OpId)> {
        if id == loop_id {
            return Some((k, coeff.saturating_add(1), gidx));
        }
        match self.at(id) {
            Op::Binary { x, y, bop: BOp::Add } => {
                let (kx, cx, gx) = self.peel_mask_add(*x, loop_id, k, coeff, gidx)?;
                self.peel_mask_add(*y, loop_id, kx, cx, gx)
            }
            Op::Binary { x, y, bop: BOp::Mul } => {
                let (c, loop_side) = if *x == loop_id {
                    if let Op::Const(v) = self.at(*y) {
                        (v.as_dim(), true)
                    } else {
                        (None, false)
                    }
                } else if *y == loop_id {
                    if let Op::Const(v) = self.at(*x) {
                        (v.as_dim(), true)
                    } else {
                        (None, false)
                    }
                } else {
                    (None, false)
                };
                match c {
                    Some(d) if loop_side => Some((k, coeff.saturating_add(d), gidx)),
                    _ => None,
                }
            }
            Op::Binary { x, y, bop: BOp::BitShiftLeft } if *x == loop_id => {
                let Op::Const(v) = self.at(*y) else { return None };
                let d = v.as_dim()?;
                Some((k, coeff.saturating_add(1i64.checked_shl(u32::try_from(d).ok()?).unwrap_or(i64::MAX)), gidx))
            }
            Op::Const(v) => {
                let d = v.as_dim()?;
                Some((k.saturating_add(d), coeff, gidx))
            }
            _ => {
                if gidx == OpId::NULL {
                    Some((k, coeff, id))
                } else {
                    None
                }
            }
        }
    }

    /// Checks if the operation represents accumulation based on the loop condition.
    ///
    /// This detects whether the accumulated value comes from a comparison with the loop index.
    /// The pattern is typically: something * (`loop_idx` < threshold ? 1 : 0)
    /// Which means "add 1 if condition is true, else add 0" - i.e., conditionally accumulate.
    ///
    /// We verify this by walking through Cast and Mul operations until we find a Cmpgt.
    /// If the chain ends in Cmpgt, it's condition-based accumulation.
    fn is_condition_based_accumulation(&self, op_id: OpId) -> bool {
        match self.at(op_id) {
            Op::Cast { x, .. } => self.is_condition_based_accumulation(*x),
            Op::Binary { x: _, y: _, bop: BOp::Mul } => {
                let mut current = op_id;
                loop {
                    match self.at(current) {
                        Op::Cast { x, .. } => current = *x,
                        Op::Binary { x: mul_x, y: mul_y, bop: BOp::Mul } => {
                            if let Op::Const(_) = self.at(*mul_x) {
                                current = *mul_y;
                            } else if let Op::Const(_) = self.at(*mul_y) {
                                current = *mul_x;
                            } else {
                                return false;
                            }
                        }
                        Op::Binary { bop: BOp::Cmpgt | BOp::Cmpge, .. } => return true,
                        _ => return false,
                    }
                }
            }
            Op::Binary { bop: BOp::Cmpgt | BOp::Cmpge, .. } => true,
            Op::Select { cond, if_true, if_false } => {
                // Indicator `select(cond, k, 0)`: condition-based iff the
                // arms are const (k, 0) and the cond itself is.
                let t = self.peel_casts(*if_true);
                let f = self.peel_casts(*if_false);
                let (Op::Const(one), Op::Const(zero)) = (self.at(t), self.at(f)) else {
                    return false;
                };
                if one.as_dim().is_none() || zero.as_dim() != Some(0) {
                    return false;
                }
                self.is_condition_based_accumulation(*cond)
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::dtype::Constant;
    use crate::dtype::DType;
    use crate::kernel::{Dev, Kernel, MemScope, Op, OpId};

    /// Build a kernel matching the REAL index_select IR pattern
    /// where the accumulated value is computed AFTER load(acc).
    /// This is the pattern that fold_loops FAILS to optimize.
    ///
    /// Kernel IR structure:
    ///   acc = 0
    ///   for i in 0..len:
    ///     src = load(source_tensor, i)         // some computation
    ///     tmp = load(acc, 0)                    // LOAD (found by identify_accumulate_pattern)
    ///     eq = Eq(loop_id, 5)                   // mask computation (interleaved!)
    ///     eq_f32 = Cast(eq, f32)
    ///     mul = Mul(eq_f32, src)               // accumulated value
    ///     add = Add(mul, tmp)                   // ADD (next_op(load) is NOT add!)
    ///     store(acc, add, 0)
    ///   end
    ///   result = load(acc, 0)
    ///
    /// identify_accumulate_pattern fails because next_op(load(tmp)) is eq, not Add.
    fn make_interleaved_gather_kernel(loop_len: u32) -> (Kernel, OpId) {
        let mut k = Kernel::new(Dev::Auto);
        let acc = k.storage(DType::F32, MemScope::Register, 1);

        let zi = k.const_idx(0u32);
        let zf = k.const_val(0.0f32);
        k.store(acc, zf, zi);

        let lc = k.const_idx(loop_len as i64);
        let mut loop_id = OpId::NULL;
        k.loop_over(lc, |k, lv| {
            loop_id = lv;

            // Some computation before load(acc) — e.g. loading source
            let _source = k.const_val(42.0f32); // simplified: no tensor load

            // LOAD ACC — identify_accumulate_pattern finds this
            let load_acc = k.load(acc, zi);

            // Accumulated value computation AFTER load(acc) — interleaved!
            let index_val = k.const_idx(5u32);
            let eq = k.equal(loop_id, index_val);
            let eq_f32 = k.cast(eq, DType::F32);
            let _src = k.const_val(42.0f32); // source value (could be from tensor load above)
            let mul = k.mul(eq_f32, _src);

            // ADD: references load_acc (tmp), but next_op(load_acc) is NOT add
            let add = k.add(mul, load_acc);
            k.store(acc, add, zi);
        });
        let _result = k.load(acc, zi);

        (k, loop_id)
    }

    /// Sanity test: the simple pattern (accum value BEFORE load) IS optimized.
    fn make_flat_gather_kernel(loop_len: u32) -> (Kernel, OpId, OpId) {
        let mut k = Kernel::new(Dev::Auto);
        let acc = k.storage(DType::F32, MemScope::Register, 1);

        let zi = k.const_idx(0u32);
        let zf = k.const_val(0.0f32);
        k.store(acc, zf, zi);

        let lc = k.const_idx(loop_len as i64);
        let mut loop_id = OpId::NULL;
        k.loop_over(lc, |k, lv| {
            loop_id = lv;

            let index_val = k.const_idx(5u32);
            let eq = k.equal(loop_id, index_val);
            let eq_f32 = k.cast(eq, DType::F32);
            let source = k.const_val(42.0f32);
            let mul = k.mul(eq_f32, source);

            let load_acc = k.load(acc, zi);
            let add = k.add(mul, load_acc);
            k.store(acc, add, zi);
        });
        let result = k.load(acc, zi);

        (k, loop_id, result)
    }

    #[test]
    fn test_flat_gather_is_optimized() {
        let (mut k, loop_id, _result) = make_flat_gather_kernel(10);
        k.simplify_accumulating_loop();
        assert_eq!(k.at(loop_id), &Op::Const(Constant::idx(0)), "loop should fold");
    }

    #[test]
    fn test_interleaved_gather_is_optimized() {
        let (mut k, loop_id) = make_interleaved_gather_kernel(10);
        k.simplify_accumulating_loop();
        assert_eq!(k.at(loop_id), &Op::Const(Constant::idx(0)), "loop should fold");
    }

    /// The arange (`cumsum(ones)`) mask exactly as `linearize` leaves it: the
    /// loop-variant lane index is split back into its high and low parts, so
    /// neither comparison arm names the loop variable directly.
    ///
    /// ```c
    /// acc = 0
    /// for (r = 0; r < 128; r++) {
    ///     flat = pos + 128*r
    ///     x    = (flat >> 7) + (flat & 127)      // == pos + r
    ///     acc += x >= 127 ? 1 : 0                // == pos + 1
    /// }
    /// ```
    ///
    /// The count over the loop is `pos + 1`, the arange value at index `pos`.
    fn make_flattened_index_arange_kernel(pos: i64) -> (Kernel, OpId, OpId) {
        let mut k = Kernel::new(Dev::Auto);
        let out = k.param_mut(DType::I64);
        let acc = k.storage(DType::I64, MemScope::Register, 1);

        let zi = k.const_idx(0u32);
        let zero = k.const_idx(0);
        k.store(acc, zero, zi);

        let p = k.const_idx(pos);
        let bits = k.const_idx(128);
        let shift = k.const_idx(7);
        let mask = k.const_idx(127);
        let threshold = k.const_idx(127);
        let one = k.const_idx(1);
        let lc = k.const_idx(128);

        let mut loop_id = OpId::NULL;
        k.loop_over(lc, |k, lv| {
            loop_id = lv;
            let high = k.mul(lv, bits);
            let flat = k.add(p, high);
            let hi = k.bit_shift_right(flat, shift);
            let lo = k.bit_and(flat, mask);
            let x = k.add(hi, lo);
            let cond = k.cmpge(x, threshold);
            let sel = k.select(cond, one, zero);

            let load_acc = k.load(acc, zi);
            let add = k.add(sel, load_acc);
            k.store(acc, add, zi);
        });
        let result = k.load(acc, zi);
        k.store(out, result, zi);

        (k, loop_id, result)
    }

    #[test]
    fn test_flattened_index_arange_is_optimized() {
        let (mut k, _loop_id, result) = make_flattened_index_arange_kernel(5);
        k.simplify_accumulating_loop();
        assert_eq!(k.resolve_const(result).and_then(|c| c.as_dim()), Some(6), "arange value is pos + 1");
    }

    /// Build a kernel matching the real gather kernel IR where the source index
    /// computation (which uses loop_id) appears BEFORE indices_id in the op order.
    /// This means replace_gather_loop's parameter replacement (which starts at
    /// loop_replace, inserted after indices_id) misses the source index computation,
    /// leaving it to reference the loop op which later becomes Const(0) — producing
    /// source[row*5+0] instead of source[row*5+indices[row][col]].
    fn make_gather_kernel_with_source_before_indices() -> (Kernel, OpId) {
        let mut k = Kernel::new(Dev::Auto);

        let r95 = k.param(DType::U16);
        let r114 = k.param(DType::U16);
        let r122 = k.param_mut(DType::U16);
        let sh3 = k.const_idx(3u32);
        let r7 = k.const_idx(0u32);
        let r22 = k.const_val(0u16);
        let r74 = k.const_idx(3u32);
        let r26 = k.const_val(0i32);
        let r31 = k.const_val(5i32);
        let r110 = k.const_idx(5u32);
        let r37 = k.group_range(0, sh3);
        let r5 = k.group_range(1, sh3);
        let r1 = k.storage(DType::U16, MemScope::Register, 1);
        k.store(r1, r22, r7);
        let r123 = k.mul(r37, r74);
        let r92 = k.add(r123, r5);
        let r71 = k.mul(r37, r110);

        let c5 = k.const_idx(5u32);
        let mut loop_id = OpId::NULL;
        k.loop_over(c5, |k, lv| {
            loop_id = lv;

            let r20 = k.cast(loop_id, DType::I32);
            let r96 = k.load(r95, r92);
            let r111 = k.add(r71, loop_id);
            let r115 = k.load(r114, r111);
            let r18 = k.load(r1, r7);
            let r24 = k.cast(r96, DType::I32);
            let r29 = k.cmplt(r24, r26);
            let r30 = k.cast(r29, DType::I32);
            let r118 = k.mul(r30, r31);
            let r35 = k.add(r24, r118);
            let r38 = k.equal(r35, r20);
            let r39 = k.cast(r38, DType::U16);
            let r97 = k.mul(r39, r115);
            let r42 = k.add(r97, r18);
            k.store(r1, r42, r7);
        });

        let r46 = k.load(r1, r7);
        let r121 = k.add(r5, r123);
        k.store(r122, r46, r121);

        (k, loop_id)
    }

    /// Test that identifies the bug: source index computation using loop_id
    /// appears BEFORE indices_id, so replace_gather_loop misses it.
    #[test]
    fn test_gather_source_before_indices() {
        if !crate::Tensor::dtype_capability(crate::DType::U16).any() {
            return;
        }
        let (mut k, loop_id) = make_gather_kernel_with_source_before_indices();
        k.simplify_accumulating_loop();

        assert_eq!(k.at(loop_id), &Op::Const(Constant::idx(0)), "loop should fold");

        let compiled = k.compile().unwrap();
        let source = crate::Tensor::from([[10u16, 20, 30, 40, 50], [11, 21, 31, 41, 51], [12, 22, 32, 42, 52]]);
        let indices = crate::Tensor::from([[0u16, 2, 4], [1, 3, 0], [4, 1, 2]]);
        let Ok(mut result) = compiled.forward(&[&indices, &source], vec![[3, 3]]) else {
            return;
        };
        assert_eq!(result.pop().unwrap(), [[10u16, 30, 50], [21, 41, 11], [52, 22, 32]]);
    }

    /// Build the exact IR of the mnist gather (index_select) kernel captured via
    /// ZYX_DUMP_FOLD at simplify_accumulating_loop time (pre-autotune).
    ///
    /// Structure:
    ///   indices = load(indices_tensor, r26)      // loop-invariant
    ///   arange  = load(arange_tensor, loop_id)   // LOOP-DEPENDENT via Load!
    ///   mask    = f32(indices == arange)
    ///   src     = load(source_tensor, r10 + loop_id*784)
    ///   acc     = acc + f32(mask * src)
    ///
    /// The mask's loop operand is a Load indexed by the loop, so check_loop
    /// (which only peels casts) fails to recognize it → not folded.
    fn make_mnist_gather_kernel(dim: u64) -> (Kernel, OpId) {
        let mut k = Kernel::new(Dev::Auto);

        let r29 = k.param(DType::I32);
        let r38 = k.param(DType::I32);
        let r49 = k.param(DType::F32);
        let r57 = k.param_mut(DType::F32);
        let r1 = k.const_idx(0u32);
        let r8 = k.const_val(0.0f32);
        let r15 = k.const_idx(dim);
        let r25 = k.const_idx(dim);
        let r7 = k.group_range(0, r15);
        let r10 = k.group_range(1, r25);

        let r3 = k.storage(DType::F32, MemScope::Register, 1);
        k.store(r3, r8, r1);

        let r58 = k.mul(r7, r25);
        let r26 = k.add(r58, r10);

        let mut loop_id = OpId::NULL;
        k.loop_over(r15, |k, lv| {
            loop_id = lv;

            let r30 = k.load(r29, r26);
            let r39 = k.load(r38, loop_id);
            let r4 = k.equal(r30, r39);
            let r5 = k.cast(r4, DType::F32);
            let r44 = k.mul(loop_id, r25);
            let r46 = k.add(r10, r44);
            let r50 = k.load(r49, r46);
            let r11 = k.mul(r5, r50);
            let r12 = k.cast(r11, DType::F32);
            let r17 = k.load(r3, r1);
            let r18 = k.add(r12, r17);
            k.store(r3, r18, r1);
        });

        let r13 = k.load(r3, r1);
        let r54 = k.mul(r7, r25);
        let r56 = k.add(r10, r54);
        k.store(r57, r13, r56);

        (k, loop_id)
    }

    /// The mnist gather (index_select) loop must NOT be folded. The mask's
    /// loop-dependent operand is `load(arange_tensor, loop_id)` — a global
    /// arange BUFFER. From the IR alone it is indistinguishable from arbitrary
    /// indices data, so the fold must not fire. Only a kernelizer-fused arange
    /// (mask operand == loop_id directly) would be foldable.
    #[test]
    fn test_mnist_gather_not_folded() {
        let (mut k, loop_id) = make_mnist_gather_kernel(3);
        k.simplify_accumulating_loop();
        assert!(matches!(k.at(loop_id), &Op::Loop { .. }), "loop must NOT be folded");

        let compiled = k.compile().unwrap();
        let source = crate::Tensor::from([[10.0f32, 20.0, 30.0], [11.0, 21.0, 31.0], [12.0, 22.0, 32.0]]);
        let indices = crate::Tensor::from([[2u32, 0, 1], [1, 2, 0], [0, 1, 2]]);
        let arange = crate::Tensor::from([0u32, 1, 2]);
        let Ok(mut result) = compiled.forward(&[&indices, &arange, &source], vec![[3, 3]]) else {
            return;
        };
        assert_eq!(result.pop().unwrap(), [[12.0f32, 20.0, 31.0], [11.0, 22.0, 30.0], [10.0, 21.0, 32.0]]);
    }

    /// Reproduce the exact scatter pre-fold IR (ZYX_DUMP_FOLD output from
    /// `scatter_1d`, /tmp/scatter_dump.txt lines 598-624).
    ///
    /// Structure (note: the loop-dependent mask operand is the INDICES load,
    /// indexed by loop_id; the arange load is loop-invariant at group_range):
    ///   acc = 0
    ///   for i in 0..3:
    ///     idx  = load(indices, i)          // LOOP-DEPENDENT
    ///     cls  = load(arange, group)       // loop-invariant
    ///     mask = i32(idx == cls)
    ///     src  = load(src, i)
    ///     acc += mask * src
    ///   out[group] = acc
    ///
    /// scatter_1d: x=zeros(10), src=[100,200,300], indices=[0,5,9]
    /// expected result = [100, 0, 0, 0, 0, 200, 0, 0, 0, 300]
    fn make_scatter_kernel(dim: u64, num_indices: u64) -> (Kernel, OpId) {
        let mut k = Kernel::new(Dev::Auto);

        let r29 = k.param(DType::I32);
        let r38 = k.param(DType::I32);
        let r47 = k.param(DType::I32);
        let r61 = k.param_mut(DType::I32);
        let r14 = k.const_idx(0u32);
        let r1 = k.const_val(0i32);
        let r10 = k.const_idx(num_indices);
        let sh_dim = k.const_idx(dim);
        let r7 = k.group_range(0, sh_dim);

        let r9 = k.storage(DType::I32, MemScope::Register, 1);
        k.store(r9, r1, r14);

        let mut loop_id = OpId::NULL;
        k.loop_over(r10, |k, lv| {
            loop_id = lv;

            let r30 = k.load(r29, loop_id);
            let r39 = k.load(r38, r7);
            let r4 = k.equal(r30, r39);
            let r5 = k.cast(r4, DType::I32);
            let r48 = k.load(r47, loop_id);
            let r8 = k.mul(r5, r48);
            let r11 = k.cast(r8, DType::I32);
            let r19 = k.load(r9, r14);
            let r20 = k.add(r11, r19);
            k.store(r9, r20, r14);
        });

        let r12 = k.load(r9, r14);
        k.store(r61, r12, r7);

        (k, loop_id)
    }

    /// The scatter (one-hot accumulate) loop must NOT be folded. The loop's
    /// mask operand `load(indices, loop_id)` is arbitrary indices data (not an
    /// arange, and indistinguishable from one at the IR level), so the fold
    /// must not fire — folding would produce `src[group]` for duplicate index
    /// classes. The loop stays intact and computes the correct scatter.
    #[test]
    fn test_scatter_loop_not_folded() {
        let (mut k, loop_id) = make_scatter_kernel(10, 3);
        k.simplify_accumulating_loop();
        assert!(matches!(k.at(loop_id), &Op::Loop { .. }), "loop must NOT be folded");

        let compiled = k.compile().unwrap();
        let indices = crate::Tensor::from([0i32, 5, 9]);
        let arange = crate::Tensor::from([0i32, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let src = crate::Tensor::from([100i32, 200, 300]);
        let Ok(mut result) = compiled.forward(&[&indices, &arange, &src], vec![[10]]) else {
            return;
        };
        assert_eq!(result.pop().unwrap(), [100, 0, 0, 0, 0, 200, 0, 0, 0, 300]);
    }

    /// Reproduce the ceil-style inner accumulation loop from the
    /// `gather_3d_tensor` IR: over `i in 0..2`, accumulate
    /// `i32(((1 + g + 2*i) >> 1) > 0)` for an outer index `g` in `{0, 1}`.
    ///
    /// The closed form for the count is `g + 1`, so after folding the loop the
    /// kernel should write `out[g] = g + 1` (i.e. `[1, 2]`).
    #[test]
    fn test_ceil_mask_loop_folds() {
        let mut k = Kernel::new(Dev::Auto);
        let out = k.param_mut(DType::I32);
        let out_shape = k.const_idx(2u32);
        let g = k.group_range(0, out_shape);
        let acc = k.storage(DType::I32, MemScope::Register, 1);
        let zi = k.const_idx(0u32);
        let ziv = k.const_val(0i32);
        k.store(acc, ziv, zi);

        let ilen = k.const_idx(2u32);
        k.loop_over(ilen, |k, loop_id| {
            let i2 = k.add(loop_id, loop_id);
            let body = k.add(g, i2);
            let c1 = k.const_idx(1u32);
            let b2 = k.add(c1, body);
            let shr1 = k.const_idx(1u32);
            let sh = k.bit_shift_right(b2, shr1);
            let z = k.const_idx(0u32);
            let cmp = k.cmpgt(sh, z);
            let mask = k.cast(cmp, DType::I32);
            let l = k.load(acc, zi);
            let sum = k.add(mask, l);
            k.store(acc, sum, zi);
        });

        let res = k.load(acc, zi);
        k.store(out, res, g);

        k.simplify_accumulating_loop();

        // The after-loop load must be rewritten to the closed form (not a Load).
        assert!(matches!(k.at(res), Op::Cast { .. }), "ceil mask loop should fold");

        let compiled = k.compile().unwrap();
        let result = compiled.forward(&[], vec![[2]]).unwrap().pop().unwrap();
        assert_eq!(result, [1, 2]);
    }

    /// Reproduce the llama one-hot/embedding IR from ZYX_DEBUG=8 (llama/src,
    /// the `embedding` reduce). Per (batch, vocab) thread it counts, over a
    /// full vocab loop, `loop + v > V - 2` (via a divmod round-trip packing
    /// through `% 1` and `(a*2V + b) % (2V-1)`), accumulates the count, then
    /// compares `count - 1 == token` after the loop.
    ///
    /// With `V = 8` the closed form of the inner loop is `v + 1`, so after
    /// folding the whole kernel is just a one-hot lookup: `out[b,p,v] =
    /// (v == tokens[b,p])`. The loop must fold.
    #[test]
    fn test_llama_onehot_loop_folds() {
        if !crate::Tensor::dtype_capability(DType::F16).any() {
            return;
        }
        let mut k = Kernel::new(Dev::Auto);

        let r67 = k.param(DType::U32);
        let r30 = k.param_mut(DType::F16);
        let c0 = k.const_idx(0u32);
        let c1 = k.const_idx(1u32);
        let c2 = k.const_idx(2u32);
        let c8 = k.const_idx(8u32);
        let c16 = k.const_idx(16u32);
        let c15 = k.const_idx(15u32);
        let c6 = k.const_idx(6u32);
        let ctrue = k.const_val(true);
        let c0i = k.const_val(0i64);
        let c1i = k.const_val(1i64);

        let r97_len = k.const_idx(2);
        let r97 = k.group_range(0, r97_len);
        let r37_len = k.const_idx(8);
        let r37 = k.group_range(1, r37_len);
        let r34_len = k.const_idx(1);
        let r34 = k.group_range(2, r34_len);

        let r43 = k.mod_(r97, c1);
        let r3 = k.div(r97, c1);
        let r40 = k.mod_(r3, c2);
        let _r45 = k.div(r3, c2);
        let r46 = k.mad(r43, c16, c0);
        let r47 = k.mad(r40, c8, r46);
        let r48 = k.mad(r37, c1, r47);
        let r49 = k.mad(r34, c1, r48);
        let r54 = k.mad(r43, c2, c0);
        let r55 = k.mad(r40, c1, r54);
        let r56 = k.mad(r37, c0, r55);
        let r57 = k.mad(r34, c1, r56);
        let r59 = k.div(r57, c2);
        let r60 = k.mod_(r57, c2);
        let r65 = k.mad(r59, c2, c0);
        let r66 = k.mad(r60, c1, r65);
        let r72 = k.mad(r43, c8, c0);
        let r73 = k.mad(r40, c0, r72);
        let r74 = k.mad(r37, c1, r73);
        let r75 = k.mad(r34, c1, r74);

        let r81 = k.storage(DType::I64, MemScope::Register, 1);
        k.store(r81, c0i, c0);
        k.loop_over(c8, |k, r84| {
            let r88 = k.load(r81, c0);
            let r95 = k.mad(r84, c8, c0);
            let r96 = k.mad(r75, c1, r95);
            let r98 = k.div(r96, c8);
            let r99 = k.mod_(r96, c8);
            let _r102 = k.div(r99, c1);
            let r103 = k.mod_(r99, c1);
            let r113 = k.mad(r98, c8, c0);
            let r114 = k.mad(_r102, c1, r113);
            let r115 = k.mad(r103, c1, r114);
            let r117 = k.div(r115, c8);
            let r118 = k.mod_(r115, c8);
            let r126 = k.mad(r117, c16, c0);
            let r127 = k.mad(r118, c1, r126);
            let r132 = k.mad(r127, c1, c0);
            let r134 = k.div(r132, c15);
            let r135 = k.mod_(r132, c15);
            let r140 = k.mad(r134, c0, c0);
            let r141 = k.mad(r135, c1, r140);
            let r148 = k.cmpgt(r141, c6);
            let r149 = k.and_(r148, ctrue);
            let r150 = k.cast(r149, DType::I64);
            let r0 = k.mul(r150, c1i);
            let r13 = k.cast(r0, DType::I64);
            let r89 = k.add(r13, r88);
            k.store(r81, r89, c0);
        });

        let r14 = k.load(r81, c0);
        let r17 = k.add(r14, c0i);
        let r20 = k.sub(r17, c1i);
        let r22 = k.cast(r20, DType::F32);
        let r24 = k.load(r67, r66);
        let r25 = k.cast(r24, DType::F32);
        let r28 = k.equal(r22, r25);
        let r29 = k.cast(r28, DType::F16);
        k.store(r30, r29, r49);

        k.constant_folding();
        k.algebraic_simplifications();
        k.constant_folding();
        k.algebraic_simplifications();
        k.simplify_accumulating_loop();

        let tokens = crate::Tensor::from([[1u32, 5]]);
        let tokens_host: Vec<u32> = tokens.clone().try_into().unwrap();

        let compiled = k.compile().unwrap();
        let Ok(mut result) = compiled.forward(&[&tokens], vec![[1, 2, 8, 1]]) else {
            return;
        };
        let got: Vec<f32> = result.pop().unwrap().cast(DType::F32).try_into().unwrap();

        let mut expected = vec![0f32; 2 * 8];
        for p in 0..2 {
            expected[p * 8 + tokens_host[p] as usize] = 1.0;
        }
        assert_eq!(got, expected);
    }

    /// Regression: a gather/one-hot mask written as `>=` (Cmpge) must fold, not
    /// just `>` (Cmpgt). The inner loop of index_select/embedding counts
    /// `i64((g + loop) >= threshold)`; with loop_len=60 and threshold=59 the
    /// closed form is `g + 1`. The off-by-one between `>` (`loop_len - c - 1`)
    /// and `>=` (`loop_len - c`) must be honored.
    #[test]
    fn test_cmpge_arange_loop_folds() {
        let mut k = Kernel::new(Dev::Auto);
        let out = k.param_mut(DType::I64);
        let out_shape = k.const_idx(2u32);
        let g = k.group_range(0, out_shape);
        let acc = k.storage(DType::I64, MemScope::Register, 1);
        let zi = k.const_idx(0u32);
        let ziv = k.const_val(0i64);
        k.store(acc, ziv, zi);

        let ilen = k.const_idx(60u32);
        k.loop_over(ilen, |k, loop_id| {
            // r350 = g + loop
            let r350 = k.add(g, loop_id);
            let c59 = k.const_idx(59u32);
            let cmp = k.cmpge(r350, c59);
            let mask = k.cast(cmp, DType::I64);
            let l = k.load(acc, zi);
            let sum = k.add(mask, l);
            k.store(acc, sum, zi);
        });

        let res = k.load(acc, zi);
        k.store(out, res, g);

        k.simplify_accumulating_loop();

        // The after-loop load must be rewritten to the closed form (not a Load).
        assert!(matches!(k.at(res), Op::Cast { .. }), "cmpge loop should fold");

        let compiled = k.compile().unwrap();
        let result = compiled.forward(&[], vec![[2]]).unwrap().pop().unwrap();
        // out[g] = g + 1 for g in 0..2
        assert_eq!(result, [1i64, 2]);
    }
}

#[cfg(test)]
mod affine_mask_tests {
    //! The one-hot mask may compare an *affine* function of the loop variable:
    //! a cumsum-based `arange` reaches the kernel as `(loop + 1) - 1`, so a
    //! strict "operand is the loop variable" test misses it even though its
    //! value is exactly the loop index.
    use crate::dtype::Constant;
    use crate::dtype::DType;
    use crate::kernel::{Dev, Kernel, MemScope, Op, OpId};

    fn make_affine_gather_kernel() -> (Kernel, OpId) {
        let mut k = Kernel::new(Dev::Auto);
        let acc = k.storage(DType::F32, MemScope::Register, 1);
        let zi = k.const_idx(0u32);
        let zf = k.const_val(0.0f32);
        k.store(acc, zf, zi);

        let one = k.const_idx(1u32);
        let lc = k.const_idx(10i64);
        let mut loop_id = OpId::NULL;
        k.loop_over(lc, |k, lv| {
            loop_id = lv;
            // arange as the graph builds it: full(1).cumsum(0) collapses to
            // `(i + 1) - 1`, which is `i` but is not the loop op itself.
            let plus_one = k.add(lv, one);
            let arange = k.sub(plus_one, one);
            let index_val = k.const_idx(5u32);
            let eq = k.equal(arange, index_val);
            let eq_f32 = k.cast(eq, DType::F32);
            let source = k.const_val(42.0f32);
            let mul = k.mul(eq_f32, source);

            let load_acc = k.load(acc, zi);
            let add = k.add(mul, load_acc);
            k.store(acc, add, zi);
        });
        let _result = k.load(acc, zi);
        (k, loop_id)
    }

    #[test]
    fn test_affine_arange_mask_folds() {
        let (mut k, loop_id) = make_affine_gather_kernel();
        k.simplify_accumulating_loop();
        assert_eq!(k.at(loop_id), &Op::Const(Constant::idx(0)), "affine arange mask should fold");
    }

    /// Nonzero offset: the body must run at `token - offset`, not `token`.
    #[test]
    fn test_nonzero_offset_picks_the_right_row() {
        let mut k = Kernel::new(Dev::Auto);
        let source = k.param(DType::F32);
        let token = k.param(DType::U32);
        let out = k.param_mut(DType::F32);
        let acc = k.storage(DType::F32, MemScope::Register, 1);
        let zi = k.const_idx(0u32);
        let zf = k.const_val(0.0f32);
        k.store(acc, zf, zi);

        let one = k.const_idx(1u32);
        let five = k.const_idx(5i64);
        let mut loop_id = OpId::NULL;
        k.loop_over(five, |k, lv| {
            loop_id = lv;
            // arange: `full(1).cumsum(0) - 1` collapses to `(i + 1) - 1`; here
            // keep a real offset so the fold must run the body at `token - 1`.
            let arange = k.add(lv, one);
            let arange_u = k.cast(arange, DType::U32);
            let t = k.load(token, zi);
            let eq = k.equal(arange_u, t);
            let src = k.load(source, lv);
            let pick = k.select(eq, src, zf);
            let load_acc = k.load(acc, zi);
            let add = k.add(pick, load_acc);
            k.store(acc, add, zi);
        });
        let result = k.load(acc, zi);
        k.store(out, result, zi);

        k.simplify_accumulating_loop();
        assert!(matches!(k.at(loop_id), Op::Const(_)), "affine mask with an offset must fold");

        let compiled = k.compile().unwrap();
        let dev = compiled.device();
        let source = crate::Tensor::from([10.0f32, 20.0, 30.0, 40.0, 50.0]).to(dev).unwrap();
        let token = crate::Tensor::from([3u32]).to(dev).unwrap();
        let got = compiled.forward(&[&source, &token], vec![[1]]).unwrap().pop().unwrap();
        // arange[i] == 3 runs at i = 2 -> source[2].
        assert_eq!(got, [30.0f32]);
    }
}
