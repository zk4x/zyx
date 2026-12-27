// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Algebraic simplification for kernel optimization.
//!
//! This module provides algebraic simplification techniques for kernels,
//! including:
//!
//! - Div/mod simplification with constant divisors
//! - Bitwise identity simplification
//! - Shift-left/shift-right roundtrip simplification
//! - Pattern matching for common algebraic expressions
//!
//! These optimizations reduce instruction count and improve performance.

use crate::{
    DType, Map,
    dtype::Constant,
    kernel::{BOp, IDX_T, Kernel, Op, OpId, Pat, RangeKind, UOp, VExpr},
    shape::Dim,
};

use super::fold_constants::record;
use super::verify::{FormMode, Lin};

type SplitByFactor = (Vec<(Dim, Vec<OpId>)>, Vec<usize>, Dim);

impl Kernel {
    /// Apply algebraic simplification to the kernel.
    ///
    /// This method simplifies algebraic expressions in the kernel IR,
    /// including:
    ///
    /// 1. Div/mod simplification with constant divisors
    /// 2. Bitwise identity simplification (e.g., x & 0xFFFF_FFFF = x)
    /// 3. Shift-left/shift-right roundtrip simplification
    /// 4. Dead code elimination and verification
    ///
    /// The simplification uses bounds analysis to determine when
    /// algebraic patterns can be simplified safely.
    pub fn algebraic_simplifications(&mut self) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("algebraic_simplification");

        // Single fused walk applying all per-op simplifications (shl_shr
        // roundtrip, bitwise identities, div/mod, zero shifts, constant
        // comparisons) at once instead of one full-IR walk per check. Bounds are
        // computed once and are conservative (see `compute_bounds`), so reusing
        // them across these value-preserving checks is sound.
        let mut bounds = self.compute_bounds();
        // A rewrite remaps its users, and a remapped user is only revisited on
        // the next sweep — a recovery chain (a divide, then a modulo of its
        // residue) folds level by level. Sweep until a round stops changing the
        // op count (the symbolic folds insert ops, so this is the signal), with
        // a small cap so a single pass stays inside the budget.
        let mut round = 0;
        loop {
            let rewrites = self.simplify_fused(&bounds);
            round += 1;
            if rewrites == 0 || round >= 4 {
                break;
            }
            bounds = self.compute_bounds();
        }
        self.reduce_pow2_div_mod(&bounds);
        self.simplify_mod_shift_sequences(&bounds);
        self.simplify_mod_div_identity(&bounds);
        self.simplify_demux_roundtrip(&bounds);
        self.distribute_scaling_constants();

        self.dead_code_elimination();
        self.verify();
    }

    /// Push the constant part of an additive chain out of an exact scaling:
    /// `(s + c) << k` and `(s + c) * 2^k` become `(s << k) + (c << k)`, and
    /// `(s + c) >> k` becomes `(s >> k) + (c >> k)` when `c` is a whole
    /// number of `2^k`.
    ///
    /// All three scalings are exact under that condition (`<<` and `* 2^k`
    /// truncate, and a right shift only splits the constant when its low `k`
    /// bits are zero — otherwise the shift's rounding stays inside `s`), so
    /// the rewrite is value-preserving for any wrap-around, and the constant
    /// it exposes is a literal at the top of the chain: the backend folds
    /// that into an instruction's immediate, and two accesses that differ
    /// only in their offset then share the whole scaled part.
    fn distribute_scaling_constants(&mut self) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("distribute_scaling_constants");
        let mut op_id = self.head;
        while !op_id.is_null() {
            let next = self.next_op(op_id);
            // A narrowing integer cast is exact modulo the wrap, so it
            // distributes over the sum too: `cast(s + c)` becomes
            // `cast(s) + cast(c)`. That is what exposes the additive constant
            // a scaled index carries (the byte address of a shared access is
            // `cast(element index) << 1`, so without this the constant stays
            // behind the shift).
            if let Op::Cast { x, dtype } = self.ops[op_id].op {
                let xdtype = self.dtype(x);
                if dtype.is_int() && xdtype.is_int() && dtype.bit_size() <= xdtype.bit_size() {
                    let mut terms = Vec::new();
                    let mut konst = 0i64;
                    if flatten_add(self, x, &mut terms, &mut konst) && konst != 0 && !terms.is_empty()
                        && let Some(c) = scaled_constant(konst, 0, dtype) {
                            let mut sum = terms[0];
                            for &term in &terms[1..] {
                                sum = self.insert_before(op_id, Op::Binary { x: sum, y: term, bop: BOp::Add });
                            }
                            let narrow = self.insert_before(op_id, Op::Cast { x: sum, dtype });
                            let c = self.insert_before(op_id, Op::Const(c));
                            self.ops[op_id].op = Op::Binary { x: narrow, y: c, bop: BOp::Add };
                        }
                }
                op_id = next;
                continue;
            }
            let Op::Binary { x, y, bop } = self.ops[op_id].op else {
                op_id = next;
                continue;
            };
            // A constant power-of-two multiplier distributes over an add
            // chain's terms, exposing those scaled terms to CSE.
            if bop == BOp::Mul && self.dtype(op_id) == IDX_T {
                let const_side = match (self.at(x), self.at(y)) {
                    (Op::Const(_), _) => Some((y, x)),
                    (_, Op::Const(_)) => Some((x, y)),
                    _ => None,
                };
                if let Some((other, const_op)) = const_side
                    && let Some(c) = self.resolve_const(const_op).and_then(Constant::as_dim)
                    && c > 0
                    && c & (c - 1) == 0
                    && matches!(self.at(other), Op::Binary { bop: BOp::Add, .. })
                {
                    let mut terms = Vec::new();
                    let mut konst = 0i64;
                    if flatten_add(self, other, &mut terms, &mut konst) && !terms.is_empty() {
                        let mut parts: Vec<OpId> = terms
                            .iter()
                            .map(|&term| self.insert_before(op_id, Op::Binary { x: term, y: const_op, bop: BOp::Mul }))
                            .collect();
                        if konst != 0 {
                            let scaled = self.insert_before(op_id, Op::Const(Constant::idx(konst.wrapping_mul(c))));
                            parts.push(scaled);
                        }
                        if parts.len() == 1 {
                            self.ops[op_id].op = Op::Binary { x: terms[0], y: const_op, bop: BOp::Mul };
                        } else {
                            let last = parts.pop().unwrap();
                            let mut sum = parts[0];
                            for &term in &parts[1..] {
                                sum = self.insert_before(op_id, Op::Binary { x: sum, y: term, bop: BOp::Add });
                            }
                            self.ops[op_id].op = Op::Binary { x: sum, y: last, bop: BOp::Add };
                        }
                        op_id = next;
                        continue;
                    }
                }
            }
            // The scaling amount and its direction: `<< k` and `* 2^k` scale
            // up, `>> k` scales down.
            let (shift, right) = match bop {
                BOp::BitShiftLeft => match self.resolve_const(y).and_then(Constant::as_dim) {
                    Some(k) if (0..63).contains(&k) => (k, false),
                    _ => {
                        op_id = next;
                        continue;
                    }
                },
                BOp::Mul => match self.resolve_const(y).and_then(Constant::as_dim) {
                    Some(c) if c > 0 && c & (c - 1) == 0 => (i64::from(c.trailing_zeros()), false),
                    _ => {
                        op_id = next;
                        continue;
                    }
                },
                BOp::BitShiftRight => match self.resolve_const(y).and_then(Constant::as_dim) {
                    Some(k) if (0..63).contains(&k) => (k, true),
                    _ => {
                        op_id = next;
                        continue;
                    }
                },
                _ => {
                    op_id = next;
                    continue;
                }
            };
            if !matches!(self.ops[x].op, Op::Binary { bop: BOp::Add, .. }) {
                op_id = next;
                continue;
            }
            let mut terms = Vec::new();
            let mut konst = 0i64;
            if !flatten_add(self, x, &mut terms, &mut konst) || konst == 0 || terms.is_empty() {
                op_id = next;
                continue;
            }
            let dtype = self.dtype(terms[0]);
            // A right shift only splits the constant when its low `k` bits are
            // zero: `(s + c) >> k` is `(s >> k) + (c >> k)` exactly then, and
            // otherwise the shift's rounding of `s` would be lost.
            if right && konst & ((1i64 << shift) - 1) != 0 {
                op_id = next;
                continue;
            }
            let scaled = if right {
                Some(Constant::idx(konst >> shift))
            } else {
                scaled_constant(konst, shift, dtype)
            };
            let Some(scaled) = scaled else {
                op_id = next;
                continue;
            };
            // Rebuild the variable part (it is what several accesses share),
            // scale it, and leave the constant as the last addend. The scaling
            // moves to a new op and this one becomes the final add, so every
            // user keeps reading the same id.
            let mut sum = terms[0];
            for &term in &terms[1..] {
                sum = self.insert_before(op_id, Op::Binary { x: sum, y: term, bop: BOp::Add });
            }
            let scaled_var = self.insert_before(op_id, Op::Binary { x: sum, y, bop });
            let c = self.insert_before(op_id, Op::Const(scaled));
            self.ops[op_id].op = Op::Binary { x: scaled_var, y: c, bop: BOp::Add };
            op_id = next;
        }
    }

    /// Single linear walk applying every per-op simplification check. This fuses
    /// what used to be several separate full-IR walks (`simplify_shl_shr_roundtrips`,
    /// `simplify_bitwise_identities`, the div/mod simplification,
    /// `simplify_zero_shifts`, `simplify_constant_comparisons`) into one O(N)
    /// pass. `dead_code_elimination`, `verify`, and the structural
    /// passes `simplify_mod_shift_sequences` / `simplify_demux_roundtrip` remain
    /// separate.
    fn simplify_fused(&mut self, bounds: &Map<OpId, (Dim, Dim)>) -> usize {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("simplify_fused");
        let mut remaps: Map<OpId, OpId> = Map::default();
        let before_len = self.ops.len().0 as usize;
        let mut rewrites = 0usize;
        // Arm patterns, built once: constructing these trees per visited op
        // (millions of throwaway allocs per search) dominated this pass.
        let pat_shl_shr = ((Pat::bind('y') << Pat::bind_const('d').dim_lt(64)) + Pat::bind('r')) >> Pat::bind_const('d').int();
        let pat_and_or = {
            let x = Pat::bind('x');
            Pat::any([&x & Pat::const_if(Constant::is_max), &x | 0])
        };
        let pat_div_simp =
            (Pat::bind('a').int() * Pat::bind_const('d').int() + Pat::bind('b').int()) / Pat::bind_const('d').int();
        let pat_shl_div = Pat::all([
            (Pat::bind('a').int() << (Pat::bind_const('k').int() + Pat::bind('b').int())) / Pat::bind_const('d').int(),
            Pat::ge('k', 0),
            Pat::lt('k', 64),
            Pat::eq('d', VExpr::shl(1, 'k')),
        ]);
        let pat_div_zero = Pat::bind('x').int() / Pat::bind_const('d').int();
        let pat_mod = Pat::bind('x') % Pat::bind_const('d').int();
        let pat_mod_mullike = (Pat::bind('a').int() * Pat::bind_const('c').int()) + Pat::bind('b').int();
        let pat_mod_shllike = (Pat::bind('a').int() << Pat::bind_const('k').int()) + Pat::bind('b').int();
        let pat_add_mod = (Pat::bind('a') + Pat::bind('b')) % Pat::bind_const('d').int();
        let pat_mul_mod = (Pat::bind('a') * Pat::bind_const('c').int()) % Pat::bind_const('d').int();
        let pat_addc_mod = (Pat::bind('a') + Pat::bind_const('y').int()) % Pat::bind_const('d').int();
        let pat_shr_zero = Pat::bind('x') >> Pat::bind_const('k').int().dim_lt(64);
        let pat_sub_eq = Pat::binary(BOp::Eq, Pat::bind('a').int() - Pat::bind('b').int(), 0);
        let pat_sub_neq = Pat::binary(BOp::NotEq, Pat::bind('a').int() - Pat::bind('b').int(), 0);
        let pat_sub_ge = Pat::binary(BOp::Cmpge, Pat::bind('a').int() - Pat::bind('b').int(), 0);
        let pat_sub_gt = Pat::binary(BOp::Cmpgt, Pat::bind('a').int() - Pat::bind('b').int(), 0);
        let pat_sub_lt = Pat::binary(BOp::Cmplt, Pat::bind('a').int() - Pat::bind('b').int(), 0);
        let implies = |k: &Self, outer: OpId, inner: OpId| -> bool {
            let mut stack = vec![outer];
            let mut steps = 0usize;
            while let Some(cur) = stack.pop() {
                steps += 1;
                if steps > 64 {
                    return false;
                }
                if cur == inner {
                    return true;
                }
                if let Op::Binary { x, y, bop: BOp::And } = *k.at(cur) {
                    stack.push(x);
                    stack.push(y);
                }
            }
            false
        };
        let propagate_assumed = |k: &mut Self, root: OpId, cond: OpId, assumed_true: bool, anchor: OpId| -> Option<OpId> {
            let mut stack = vec![(root, false)];
            let mut memo: Map<OpId, OpId> = Map::default();
            let mut steps = 0usize;
            while let Some((o, visited)) = stack.pop() {
                steps += 1;
                if steps > 512 {
                    return None;
                }
                if memo.contains_key(&o) {
                    continue;
                }
                if !visited {
                    let rebuildable = matches!(
                        *k.at(o),
                        Op::Unary { .. } | Op::Cast { .. } | Op::Bitcast { .. } | Op::Binary { .. } | Op::Select { .. }
                    );
                    if !rebuildable {
                        memo.insert(o, o);
                        continue;
                    }
                    stack.push((o, true));
                    let params: Vec<OpId> = k.at(o).parameters().collect();
                    for p in params.into_iter().rev() {
                        if !memo.contains_key(&p) {
                            stack.push((p, false));
                        }
                    }
                    continue;
                }
                if let Op::Select { cond: c2, if_true: t2, if_false: f2 } = k.at(o).clone() {
                    let arm = if assumed_true {
                        if implies(k, cond, c2) {
                            Some(t2)
                        } else if let Op::Unary { x, uop: UOp::Not } = *k.at(c2)
                            && implies(k, cond, x)
                        {
                            Some(f2)
                        } else {
                            None
                        }
                    } else if implies(k, c2, cond) {
                        Some(f2)
                    } else if let Op::Unary { x, uop: UOp::Not } = *k.at(c2)
                        && implies(k, x, cond)
                    {
                        Some(t2)
                    } else {
                        None
                    };
                    if let Some(arm) = arm {
                        let repl = memo.get(&arm).copied().unwrap_or(arm);
                        memo.insert(o, repl);
                        continue;
                    }
                }
                let old = k.at(o).clone();
                let mut new_op = old.clone();
                for p in new_op.parameters_mut() {
                    if let Some(&new) = memo.get(p) {
                        *p = new;
                    }
                }
                if new_op == old {
                    memo.insert(o, o);
                } else {
                    let nid = k.insert_before(anchor, new_op);
                    memo.insert(o, nid);
                }
            }
            let new_root = memo.get(&root).copied().unwrap_or(root);
            (new_root != root).then_some(new_root)
        };
        let mut next = self.head;
        while !next.is_null() {
            let op_id = next;
            next = self.next_op(next);
            // Combine a binary op over two `Select` operands with the same
            // predicate into one `Select`: `select(c, a, b) op select(c, d, e)`
            // becomes `select(c, a op d, b op e)`. Div/Mod stay excluded.
            if let Op::Binary { x, y, bop } = self.ops[op_id].op
                && let (Op::Select { cond: c1, if_true: t1, if_false: f1 }, Op::Select { cond: c2, if_true: t2, if_false: f2 }) =
                    (self.at(x).clone(), self.at(y).clone())
                && c1 == c2
                && !matches!(bop, BOp::Div | BOp::Mod)
            {
                let ta = self.insert_before(op_id, Op::Binary { x: t1, y: t2, bop });
                let tb = self.insert_before(op_id, Op::Binary { x: f1, y: f2, bop });
                self.ops[op_id].op = Op::Select { cond: c1, if_true: ta, if_false: tb };
                rewrites += 1;
                continue;
            }
            // A comparison against a constant over a `Select` collapses only
            // when bounds decide both arms. Then the comparison and select
            // disappear entirely into `cond`, `!cond`, or a constant; partial
            // arm rewrites (And/Or) would just reshuffle the same computation.
            if let Op::Binary { x, y, bop } = self.ops[op_id].op
                && matches!(bop, BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge | BOp::Eq | BOp::NotEq)
            {
                let (other, select_left, cond, arm_t, arm_f) = match (self.at(x).clone(), self.at(y).clone()) {
                    (Op::Select { cond, if_true, if_false }, Op::Const(_)) => (y, true, cond, if_true, if_false),
                    (Op::Const(_), Op::Select { cond, if_true, if_false }) => (x, false, cond, if_true, if_false),
                    _ => (OpId::NULL, false, OpId::NULL, OpId::NULL, OpId::NULL),
                };
                if !other.is_null()
                    && let Some(c) = self.resolve_const(other).and_then(Constant::as_dim)
                {
                    let decide = |arm: OpId| -> Option<bool> {
                        let &(lb, ub) = bounds.get(&arm)?;
                        fold_cmp(bop, lb, ub, c, !select_left)
                    };
                    let period_terms = |k: &Self, bounds: &Map<OpId, (Dim, Dim)>, x: OpId, c: Dim| -> Option<Vec<(OpId, i128)>> {
                        if c <= 1 {
                            return None;
                        }
                        let mut stack = vec![(x, 1i128)];
                        let mut low_max = 0i128;
                        let mut k_terms: Vec<(OpId, i128)> = Vec::new();
                        let mut steps = 0usize;
                        while let Some((t, coef)) = stack.pop() {
                            steps += 1;
                            if steps > 512 || coef <= 0 {
                                return None;
                            }
                            match *k.at(t) {
                                Op::Const(v) => {
                                    let v = v.as_dim()?;
                                    if v < 0 {
                                        return None;
                                    }
                                    low_max += coef.checked_mul(i128::from(v))?;
                                    if low_max >= i128::from(c) {
                                        return None;
                                    }
                                }
                                Op::Binary { x: u, y: v, bop: BOp::Add } => {
                                    stack.push((u, coef));
                                    stack.push((v, coef));
                                }
                                Op::Binary { x: u, y: v, bop: BOp::Mul } => {
                                    let (cc, base) = match (k.at(u), k.at(v)) {
                                        (Op::Const(vc), _) => (vc.as_dim(), v),
                                        (_, Op::Const(vc)) => (vc.as_dim(), u),
                                        _ => return None,
                                    };
                                    let cc = cc?;
                                    if cc <= 0 {
                                        return None;
                                    }
                                    let next = coef.checked_mul(i128::from(cc))?;
                                    stack.push((base, next));
                                }
                                _ => {
                                    let &(lo, hi) = bounds.get(&t)?;
                                    if lo < 0 {
                                        return None;
                                    }
                                    if coef % i128::from(c) == 0 {
                                        k_terms.push((t, coef / i128::from(c)));
                                    } else {
                                        low_max += i128::from(hi).checked_mul(coef)?;
                                        if low_max >= i128::from(c) {
                                            return None;
                                        }
                                    }
                                }
                            }
                        }
                        (!k_terms.is_empty()).then_some(k_terms)
                    };
                    let arm_equals_cond = |arm: OpId| -> bool {
                        if arm == cond {
                            return true;
                        }
                        if select_left
                            && matches!(bop, BOp::Cmplt | BOp::Cmpge)
                            && c > 1
                            && self.dtype(arm).is_int()
                            && let Some(terms) = period_terms(self, bounds, arm, c)
                            && terms.len() == 1
                            && terms[0].1 == 1
                            && let Op::Binary { x: cx, y: cy, bop: cbop } = *self.at(cond)
                        {
                            return cbop == bop
                                && cx == terms[0].0
                                && self.resolve_const(cy).and_then(Constant::as_dim) == Some(1);
                        }
                        false
                    };
                    let t_bool = decide(arm_t);
                    let f_bool = decide(arm_f);
                    let t_cond = t_bool.is_none() && arm_equals_cond(arm_t);
                    let f_cond = f_bool.is_none() && arm_equals_cond(arm_f);
                    if let (Some(t), Some(f)) = (t_bool, f_bool) {
                        if t == f {
                            self.ops[op_id].op = Op::Const(Constant::Bool(t));
                        } else if t {
                            record(&mut remaps, op_id, cond);
                        } else {
                            self.ops[op_id].op = Op::Unary { x: cond, uop: UOp::Not };
                        }
                        rewrites += 1;
                        continue;
                    } else if t_cond && (f_cond || f_bool == Some(false)) {
                        record(&mut remaps, op_id, cond);
                        rewrites += 1;
                        continue;
                    } else if t_cond && f_bool == Some(true) {
                        self.ops[op_id].op = Op::Const(Constant::Bool(true));
                        rewrites += 1;
                        continue;
                    } else if f_cond && t_bool == Some(true) {
                        record(&mut remaps, op_id, cond);
                        rewrites += 1;
                        continue;
                    } else if f_cond && t_bool == Some(false) {
                        self.ops[op_id].op = Op::Const(Constant::Bool(false));
                        rewrites += 1;
                        continue;
                    }
                }
            }
            // `(low + C*k) < C` (and `>= C`) with `0 <= low < C` and `k >= 0`
            // is exactly `k < 1` (`k >= 1`). Bounds prove the low part stays
            // below one period, so the comparison over a guarded range index
            // collapses to the guard on the period index itself.
            if let Op::Binary { x, y, bop: cmp @ (BOp::Cmplt | BOp::Cmpge) } = self.ops[op_id].op
                && let Op::Const(cy) = *self.at(y)
                && let Some(c) = cy.as_dim()
                && c > 1
            {
                let dtype = self.dtype(x);
                if dtype.is_int() {
                    let mut stack = vec![(x, 1i128)];
                    let mut low_max = 0i128;
                    let mut k_terms: Vec<(OpId, i128)> = Vec::new();
                    let mut ok = true;
                    let mut steps = 0usize;
                    while let Some((t, coef)) = stack.pop() {
                        steps += 1;
                        if steps > 512 || coef <= 0 {
                            ok = false;
                            break;
                        }
                        match *self.at(t) {
                            Op::Const(v) => {
                                let Some(v) = v.as_dim() else {
                                    ok = false;
                                    break;
                                };
                                if v < 0 {
                                    ok = false;
                                    break;
                                }
                                let Some(add) = coef.checked_mul(i128::from(v)) else {
                                    ok = false;
                                    break;
                                };
                                low_max += add;
                                if low_max >= i128::from(c) {
                                    ok = false;
                                    break;
                                }
                            }
                            Op::Binary { x: u, y: v, bop: BOp::Add } => {
                                stack.push((u, coef));
                                stack.push((v, coef));
                            }
                            Op::Binary { x: u, y: v, bop: BOp::Mul } => {
                                let (cc, base) = match (self.at(u), self.at(v)) {
                                    (Op::Const(vc), _) => (vc.as_dim(), v),
                                    (_, Op::Const(vc)) => (vc.as_dim(), u),
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                };
                                let Some(cc) = cc else {
                                    ok = false;
                                    break;
                                };
                                if cc <= 0 {
                                    ok = false;
                                    break;
                                }
                                let Some(next) = coef.checked_mul(i128::from(cc)) else {
                                    ok = false;
                                    break;
                                };
                                stack.push((base, next));
                            }
                            _ => {
                                let Some(&(lo, hi)) = bounds.get(&t) else {
                                    ok = false;
                                    break;
                                };
                                if lo < 0 {
                                    ok = false;
                                    break;
                                }
                                if coef % i128::from(c) == 0 {
                                    k_terms.push((t, coef / i128::from(c)));
                                } else {
                                    let Some(add) = i128::from(hi).checked_mul(coef) else {
                                        ok = false;
                                        break;
                                    };
                                    low_max += add;
                                    if low_max >= i128::from(c) {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if ok && !k_terms.is_empty() {
                        let mut k_expr = if k_terms[0].1 == 1 {
                            k_terms[0].0
                        } else {
                            let q = i64::try_from(k_terms[0].1).unwrap_or(i64::MAX);
                            let qc = self.insert_before(op_id, Op::Const(Constant::from_le_bytes(&q.to_le_bytes(), dtype)));
                            self.insert_before(op_id, Op::Binary { x: k_terms[0].0, y: qc, bop: BOp::Mul })
                        };
                        for &(t, coef) in &k_terms[1..] {
                            let term = if coef == 1 {
                                t
                            } else {
                                let q = i64::try_from(coef).unwrap_or(i64::MAX);
                                let qc = self.insert_before(op_id, Op::Const(Constant::from_le_bytes(&q.to_le_bytes(), dtype)));
                                self.insert_before(op_id, Op::Binary { x: t, y: qc, bop: BOp::Mul })
                            };
                            k_expr = self.insert_before(op_id, Op::Binary { x: k_expr, y: term, bop: BOp::Add });
                        }
                        let one = self.insert_before(op_id, Op::Const(Constant::from_le_bytes(&1i64.to_le_bytes(), dtype)));
                        self.ops[op_id].op = Op::Binary { x: k_expr, y: one, bop: cmp };
                        rewrites += 1;
                        continue;
                    }
                }
            }
            match self.ops[op_id].op {
                Op::Binary { x, y, bop } => match bop {
                    BOp::BitShiftRight => {
                        // `(x & (2^j - 1)) >> k` keeps bits k..j-1:
                        // `(x >> k) & (2^(j-k) - 1)`. No value is changed;
                        // the mask shifts with the value. The BitAnd may carry
                        // the constant mask on either side.
                        if self.dtype(op_id).is_int()
                            && let Some(k) = self.resolve_const(y).and_then(Constant::as_dim)
                            && k > 0
                            && k < 64
                            && let Op::Binary { x: bx, y: by, bop: BOp::BitAnd } = *self.at(x)
                            && let Some((inner, mask_op, m)) = match (
                                self.resolve_const(bx).and_then(Constant::as_dim),
                                self.resolve_const(by).and_then(Constant::as_dim),
                            ) {
                                (Some(m), None) => Some((by, bx, m)),
                                (None, Some(m)) => Some((bx, by, m)),
                                _ => None,
                            }
                            && m > 0
                            && m & (m + 1) == 0
                            && m >> k != m
                        {
                            let new_mask = m >> k;
                            let shifted = self.insert_before(op_id, Op::Binary { x: inner, y, bop: BOp::BitShiftRight });
                            let dtype = self.dtype(mask_op);
                            let nm =
                                self.insert_before(op_id, Op::Const(Constant::from_le_bytes(&new_mask.to_le_bytes(), dtype)));
                            self.ops[op_id].op = Op::Binary { x: shifted, y: nm, bop: BOp::BitAnd };
                            rewrites += 1;
                            continue;
                        }
                        // shl_shr roundtrip: ((y << d) + rest) >> d -> y when
                        // 0 <= rest < 2^d: the residue shifts out exactly. Both shift
                        // amounts share one value name; dim_lt keeps the < 64 range
                        // in-pattern; retry covers the Add order.
                        if let Some(m) = self.match_pat(op_id, &pat_shl_shr) {
                            let (y, rest, dv) = (m.op('y'), m.op('r'), m.int('d'));
                            if bounds.get(&rest).is_some_and(|&(lo, hi)| lo >= 0 && hi < (1 << dv)) {
                                record(&mut remaps, op_id, y);
                            }
                        } else if let Some(m) = self.match_pat(op_id, &pat_shr_zero) {
                            // x >> k -> 0 when 0 <= x < 2^k. dim_lt keeps the range in-pattern.
                            let (x, kv) = (m.op('x'), m.int('k'));
                            if let Some(&(lo, xu)) = bounds.get(&x)
                                && lo >= 0
                                && xu < (1i64 << kv)
                            {
                                let dtype = self.dtype(x);
                                self.ops[op_id].op = Op::Const(dtype.zero_constant());
                                rewrites += 1;
                            }
                        } else {
                            self.fold_binary_const(op_id, bounds);
                        }
                    }
                    BOp::BitAnd | BOp::BitOr => {
                        let (x, y) =
                            if bop == BOp::BitAnd && matches!(self.at(x), Op::Const(_)) && !matches!(self.at(y), Op::Const(_)) {
                                (y, x)
                            } else {
                                (x, y)
                            };
                        // x & MAX -> x and x | 0 -> x as one alternation: a single
                        // match binds x either way; failed alternatives leave nothing.
                        if let Some(replacement) = self.match_pat(op_id, &pat_and_or).map(|m| m.op('x')) {
                            record(&mut remaps, op_id, replacement);
                        } else {
                            // A low-bit mask keeps only the bits a constant addend
                            // cannot reach: `(s + c) & (2^j - 1)` is `s & mask` when
                            // `c` is a whole number of `2^j`. Left in place, the mask
                            // makes every step of an additive index walk a value of
                            // its own — one base register per step — instead of one
                            // base plus immediates.
                            let mut rewritten = false;
                            if bop == BOp::BitAnd
                                && let Some(mask) = self.resolve_const(y).and_then(Constant::as_dim)
                                && mask > 0
                                && mask & (mask + 1) == 0
                            {
                                let pow = mask + 1;
                                // Combine nested constant masks: `(t & c1) & c2`
                                // keeps only the bits both masks keep.
                                if let Op::Binary { x: inner_x, y: inner_y, bop: BOp::BitAnd } = *self.at(x) {
                                    let inner_const = match (self.at(inner_x), self.at(inner_y)) {
                                        (Op::Const(c), _) => c.as_dim().map(|c1| (inner_y, c1)),
                                        (_, Op::Const(c)) => c.as_dim().map(|c1| (inner_x, c1)),
                                        _ => None,
                                    };
                                    if let Some((inner_term, c1)) = inner_const
                                        && self.dtype(op_id).is_int()
                                    {
                                        let combined = c1 & mask;
                                        // A zero mask stays in place: fold_loops matches
                                        // masked arange guards structurally before it can fold
                                        // a direct `loop >= c` comparison.
                                        if combined != 0 {
                                            if combined == c1 {
                                                record(&mut remaps, op_id, x);
                                            } else if combined == mask {
                                                self.ops[op_id].op = Op::Binary { x: inner_term, y, bop: BOp::BitAnd };
                                                rewrites += 1;
                                            } else {
                                                let dtype = self.dtype(y);
                                                let c = self.insert_before(
                                                    op_id,
                                                    Op::Const(Constant::from_le_bytes(&combined.to_le_bytes(), dtype)),
                                                );
                                                self.ops[op_id].op = Op::Binary { x: inner_term, y: c, bop: BOp::BitAnd };
                                                rewrites += 1;
                                            }
                                            rewritten = true;
                                        }
                                    }
                                }
                                if !rewritten && bounds.get(&x).is_some_and(|&(lo, hi)| lo >= 0 && hi <= mask) {
                                    record(&mut remaps, op_id, x);
                                    rewritten = true;
                                }
                                let multiple = |k: &Self, o: OpId| {
                                    match *k.at(o) {
                                    Op::Const(c) => c.as_dim().is_some_and(|v| v.rem_euclid(pow) == 0),
                                    Op::Binary { x, y, bop: BOp::Mul } => {
                                        [x, y].iter().any(|o| matches!(k.at(*o), Op::Const(c) if c.as_dim().is_some_and(|v| v.rem_euclid(pow) == 0)))
                                    }
                                    Op::Binary { y, bop: BOp::BitShiftLeft, .. } => {
                                        k.resolve_const(y).and_then(Constant::as_dim).is_some_and(|s| s >= 0 && (1i128 << s.min(126)) >= i128::from(pow))
                                    }
                                    _ => false,
                                }
                                };
                                if !rewritten && let Op::Binary { x: u, y: v, bop: BOp::Add } = *self.at(x) {
                                    if multiple(self, u) {
                                        self.ops[op_id].op = Op::Binary { x: v, y, bop: BOp::BitAnd };
                                        rewritten = true;
                                        rewrites += 1;
                                    } else if multiple(self, v) {
                                        self.ops[op_id].op = Op::Binary { x: u, y, bop: BOp::BitAnd };
                                        rewritten = true;
                                        rewrites += 1;
                                    }
                                }
                                if !rewritten {
                                    let mut terms = Vec::new();
                                    let mut konst = 0i64;
                                    if flatten_add(self, x, &mut terms, &mut konst) && !terms.is_empty() {
                                        let before = terms.len();
                                        let kept: Vec<OpId> = terms.iter().copied().filter(|&t| !multiple(self, t)).collect();
                                        let rk = konst.rem_euclid(pow);
                                        let dropped_const = konst != 0 && rk == 0;
                                        let dropped_term = kept.len() != before;
                                        if !kept.is_empty() && (dropped_term || dropped_const) && (konst == 0 || dropped_const) {
                                            let mut sum = kept[0];
                                            for &term in &kept[1..] {
                                                sum = self.insert_before(op_id, Op::Binary { x: sum, y: term, bop: BOp::Add });
                                            }
                                            self.ops[op_id].op = Op::Binary { x: sum, y, bop: BOp::BitAnd };
                                            rewritten = true;
                                            rewrites += 1;
                                        }
                                    }
                                }
                            }
                            if !rewritten {
                                self.fold_binary_const(op_id, bounds);
                            }
                        }
                    }
                    BOp::Div => {
                        // A symbolic divisor: split the numerator into exact
                        // multiples and a residue (see `fold_divmod_forms`).
                        if self.fold_divmod_forms(op_id, x, y, BOp::Div, &mut remaps) {
                            continue;
                        }
                        // ((a*d)+b)/d → a when |b| < |dv|: truncated division's
                        // correction term vanishes. Integer operands only (float
                        // division is never exact here); dv == 0 cannot fire.
                        if let Some(m) = self.match_pat(op_id, &pat_div_simp) {
                            let (a, b, dv) = (m.op('a'), m.op('b'), m.int('d'));
                            if bounds.get(&b).is_some_and(|&(lo, hi)| {
                                let ad = dv.unsigned_abs();
                                lo.unsigned_abs() < ad && hi.unsigned_abs() < ad
                            }) {
                                record(&mut remaps, op_id, a);
                            }
                        } else if let Some(m) = self.match_pat(op_id, &pat_shl_div) {
                            // ((a<<k)+b)/d → a when d == 2^k and |b| < d. The pow2
                            // relation is a first-class comparison; the bounds guard
                            // is the same truncated-division correction as above.
                            let (a, b, dv) = (m.op('a'), m.op('b'), m.int('d'));
                            if bounds.get(&b).is_some_and(|&(lo, hi)| {
                                let ad = dv.unsigned_abs();
                                lo.unsigned_abs() < ad && hi.unsigned_abs() < ad
                            }) {
                                record(&mut remaps, op_id, a);
                            }
                        } else if let Some(m) = self.match_pat(op_id, &pat_div_zero) {
                            // x/d → 0 when 0 <= x < d (dv > 0 follows). Integer only:
                            // float division has no truncating correction (1.0/2 = 0.5).
                            let (x, dv) = (m.op('x'), m.int('d'));
                            if let Some(&(lo, xu)) = bounds.get(&x)
                                && lo >= 0
                                && xu < dv
                            {
                                self.ops[op_id].op = Op::Const(self.dtype(m.op('d')).zero_constant());
                                rewrites += 1;
                            }
                        } else {
                            self.fold_binary_const(op_id, bounds);
                        }
                    }
                    BOp::Mod => {
                        // A symbolic divisor: split the numerator into exact
                        // multiples and a residue (see `fold_divmod_forms`).
                        if self.fold_divmod_forms(op_id, x, y, BOp::Mod, &mut remaps) {
                            continue;
                        }
                        // `dv` is the divisor value, `m["d"]` its op. Each acted
                        // rule ends with `continue`: skip patterns 3-5,
                        // advance the walk. Fall-through leaves the op untouched.
                        if let Some(m) = self.match_pat(op_id, &pat_mod) {
                            let (x, d, dv) = (m.op('x'), m.op('d'), m.int('d'));

                            // Pattern 1: x % d when 0 <= x < d -> x.
                            if let Some(&(lo_x, max_x)) = bounds.get(&x)
                                && lo_x >= 0
                                && max_x < dv
                            {
                                record(&mut remaps, op_id, x);
                                continue;
                            }
                            // Resolve (a*c)+b or (a<<k)+b (any add/mul order) to
                            // (a, cval, b): a shape disjunction over two Pat matches
                            // sharing one body below. Integer operands only (float
                            // remainder is never exact here). Commutativity retry covers
                            // the orderings; the shl form computes its 2^k multiple.
                            let mul_like = self
                                .match_pat(x, &pat_mod_mullike)
                                .map(|ma| (ma.op('a'), ma.int('c'), ma.op('b')))
                                .or_else(|| {
                                    self.match_pat(x, &pat_mod_shllike).and_then(|ma| {
                                        let kv = ma.int('k');
                                        (0..64).contains(&kv).then(|| (ma.op('a'), 1i64 << kv, ma.op('b')))
                                    })
                                });
                            if let Some((a, c, b)) = mul_like {
                                // Truncated remainder keeps the dividend's sign, so
                                // the mathematical-mod identities below only hold
                                // when the x and b they compare are non-negative
                                // and the sum cannot wrap.
                                let nonneg = |o: OpId| bounds.get(&o).is_some_and(|&(lo, _)| lo >= 0);
                                let no_overflow = |a: OpId, c: i64, b: OpId| -> bool {
                                    let (Some(&(min_a, max_a)), Some(&(min_b, max_b))) = (bounds.get(&a), bounds.get(&b)) else {
                                        return false;
                                    };
                                    let amag = min_a.unsigned_abs().max(max_a.unsigned_abs());
                                    let bmag = min_b.unsigned_abs().max(max_b.unsigned_abs());
                                    let total = u128::from(amag) * u128::from(c.unsigned_abs()) + u128::from(bmag);
                                    total <= u128::from(dtype_max(self.dtype(a)))
                                };
                                // Pattern 2: (a*c + b) % c -> b % c (because (a*c) % c = 0)
                                // Math: (a*c + b) % c = ((a*c) % c + b % c) % c = (0 + b % c) % c = b % c
                                // Since c == dv: result = b % dv
                                if c == dv && dv > 0 && nonneg(x) && nonneg(b) && no_overflow(a, c, b) {
                                    self.ops[op_id].op = Op::Binary { x: b, y: d, bop: BOp::Mod };
                                    rewrites += 1;
                                    // Pattern 1 on result: if 0 <= b < dv, b % dv = b
                                    if let Some(&(lo_b, max_b)) = bounds.get(&b)
                                        && lo_b >= 0
                                        && max_b < dv
                                    {
                                        record(&mut remaps, op_id, b);
                                    }
                                    continue;
                                }
                                // Pattern 2b: (a*c + b) % d when c % d == 1 -> (a + b) % d
                                // Math: (a*c + b) % d = ((a*(c%d) + b) % d) = ((a*1 + b) % d) = (a + b) % d
                                // checked_rem never fires (instead of panicking) when dv == 0.
                                if c.checked_rem(dv) == Some(1) && dv > 0 && nonneg(a) && nonneg(b) && no_overflow(a, c, b) {
                                    let a_plus_b = self.insert_before(op_id, Op::Binary { x: a, y: b, bop: BOp::Add });
                                    self.ops[op_id].op = Op::Binary { x: a_plus_b, y: d, bop: BOp::Mod };
                                    rewrites += 1;
                                    // Pattern 1 on result: if 0 <= a+b < dv, (a+b) % dv = a+b
                                    if let Some(&(min_a, max_a)) = bounds.get(&a)
                                        && let Some(&(min_b, max_b)) = bounds.get(&b)
                                        && min_a.saturating_add(min_b) >= 0
                                        && max_a.saturating_add(max_b) < dv
                                    {
                                        record(&mut remaps, op_id, a_plus_b);
                                    }
                                    continue;
                                }
                                // Patterns 2c/2d (unsound `(a*c+b) % d -> b` family) are
                                // gone: their sound cases are subsumed by Pattern 1,
                                // which matches x = (a*c+b) directly with x's own bounds.
                            }
                        } else if let Some(m) = self.match_pat(op_id, &pat_add_mod) {
                            // Pattern 3: (a + b) % d when min_a > 0, min_b > 0, max(a+b) < d.
                            // Both positive and sum < d: no wraparound, result = a + b.
                            let (x, (a, b), dv) = (m.op('x'), (m.op('a'), m.op('b')), m.int('d'));
                            if let Some(&(min_a, max_a)) = bounds.get(&a)
                                && let Some(&(min_b, max_b)) = bounds.get(&b)
                                && min_a > 0
                                && min_b > 0
                            {
                                let sum = max_a.saturating_add(max_b);
                                if sum < dv && sum > 0 {
                                    record(&mut remaps, op_id, x);
                                }
                            }
                        } else if let Some(m) = self.match_pat(op_id, &pat_mul_mod) {
                            // Pattern 4: (a * c) % d -> reduce c modulo d.
                            // Math: (a * c) % d = (a * (c % d)) % d.
                            let (x, (a, c), dv) = (m.op('x'), (m.op('a'), m.int('c')), m.int('d'));
                            // checked_rem never fires (instead of panicking) when dv == 0.
                            if let Some(c_reduced) = c.checked_rem(dv)
                                && c_reduced != c
                                && c_reduced > 0
                                && let Some(&(min_a, max_a)) = bounds.get(&a)
                                && min_a > 0
                            {
                                let prod = max_a.saturating_mul(c_reduced);
                                if prod < dv && prod > 0 {
                                    record(&mut remaps, op_id, x);
                                }
                            }
                        } else if let Some(m) = self.match_pat(op_id, &pat_addc_mod) {
                            // Pattern 5: (a + C) % d where C is const and 0 <= a+C < d.
                            // No wraparound, result = a + C. Saturating adds never fire
                            // (instead of overflowing) on huge bounds.
                            let (x, (a, y), dv) = (m.op('x'), (m.op('a'), m.int('y')), m.int('d'));
                            if let Some(&(min_a, max_a)) = bounds.get(&a)
                                && min_a.saturating_add(y) >= 0
                                && max_a.saturating_add(y) < dv
                            {
                                record(&mut remaps, op_id, x);
                            }
                        } else {
                            self.fold_binary_const(op_id, bounds);
                        }
                    }
                    BOp::Sub => {
                        if self.dtype(op_id).is_int()
                            && let Op::Binary { x: add_x, y: add_y, bop: BOp::Add } = *self.at(x)
                            && (y == add_x || y == add_y)
                        {
                            let replacement = if y == add_x { add_y } else { add_x };
                            record(&mut remaps, op_id, replacement);
                        } else {
                            self.fold_binary_const(op_id, bounds);
                        }
                    }
                    // `(a - b) == 0` equals `a == b` for integers, but only if
                    // `a - b` cannot overflow (otherwise wrapping breaks the
                    // equivalence). Sub is not commutative: no operand swap.
                    BOp::Eq => match self.match_pat(op_id, &pat_sub_eq) {
                        Some(m) => {
                            let (a, b) = (m.op('a'), m.op('b'));
                            if bounds.get(&a).zip(bounds.get(&b)).is_some_and(|(&(a_lb, a_ub), &(b_lb, b_ub))| {
                                a_ub.saturating_sub(b_lb) != i64::MAX && a_lb.saturating_sub(b_ub) != i64::MIN
                            }) {
                                self.ops[op_id].op = Op::Binary { x: a, y: b, bop: BOp::Eq };
                                rewrites += 1;
                            }
                        }
                        None => self.fold_binary_const(op_id, bounds),
                    },
                    // `(a - b) != 0` equals `a != b`. Same overflow guard.
                    BOp::NotEq => match self.match_pat(op_id, &pat_sub_neq) {
                        Some(m) => {
                            let (a, b) = (m.op('a'), m.op('b'));
                            if bounds.get(&a).zip(bounds.get(&b)).is_some_and(|(&(a_lb, a_ub), &(b_lb, b_ub))| {
                                a_ub.saturating_sub(b_lb) != i64::MAX && a_lb.saturating_sub(b_ub) != i64::MIN
                            }) {
                                self.ops[op_id].op = Op::Binary { x: a, y: b, bop: BOp::NotEq };
                                rewrites += 1;
                            }
                        }
                        None => self.fold_binary_const(op_id, bounds),
                    },
                    // `(a - b) >= 0` equals `a >= b`. Same overflow guard.
                    BOp::Cmpge => {
                        if !self.fold_range_bound(op_id, x, y, BOp::Cmpge) {
                            match self.match_pat(op_id, &pat_sub_ge) {
                                Some(m) => {
                                    let (a, b) = (m.op('a'), m.op('b'));
                                    if bounds.get(&a).zip(bounds.get(&b)).is_some_and(|(&(a_lb, a_ub), &(b_lb, b_ub))| {
                                        a_ub.saturating_sub(b_lb) != i64::MAX && a_lb.saturating_sub(b_ub) != i64::MIN
                                    }) {
                                        self.ops[op_id].op = Op::Binary { x: a, y: b, bop: BOp::Cmpge };
                                        rewrites += 1;
                                    }
                                }
                                None => self.fold_binary_const(op_id, bounds),
                            }
                        }
                    }
                    // `(a - b) > 0` equals `a > b`. Same overflow guard.
                    BOp::Cmpgt => match self.match_pat(op_id, &pat_sub_gt) {
                        Some(m) => {
                            let (a, b) = (m.op('a'), m.op('b'));
                            if bounds.get(&a).zip(bounds.get(&b)).is_some_and(|(&(a_lb, a_ub), &(b_lb, b_ub))| {
                                a_ub.saturating_sub(b_lb) != i64::MAX && a_lb.saturating_sub(b_ub) != i64::MIN
                            }) {
                                self.ops[op_id].op = Op::Binary { x: a, y: b, bop: BOp::Cmpgt };
                                rewrites += 1;
                            }
                        }
                        None => self.fold_binary_const(op_id, bounds),
                    },
                    // `(a - b) < 0` equals `a < b`. Same overflow guard.
                    BOp::Cmplt => {
                        if !self.fold_range_bound(op_id, x, y, BOp::Cmplt) {
                            match self.match_pat(op_id, &pat_sub_lt) {
                                Some(m) => {
                                    let (a, b) = (m.op('a'), m.op('b'));
                                    if bounds.get(&a).zip(bounds.get(&b)).is_some_and(|(&(a_lb, a_ub), &(b_lb, b_ub))| {
                                        a_ub.saturating_sub(b_lb) != i64::MAX && a_lb.saturating_sub(b_ub) != i64::MIN
                                    }) {
                                        self.ops[op_id].op = Op::Binary { x: a, y: b, bop: BOp::Cmplt };
                                        rewrites += 1;
                                    }
                                }
                                None => self.fold_binary_const(op_id, bounds),
                            }
                        }
                    }
                    BOp::And | BOp::Or => {
                        // A conjunction/disjunction with a bounds-decided side
                        // resolves outright: false absorbs, true is identity.
                        let (x, y) = (x, y);
                        if self.dtype(op_id) != DType::Bool {
                            self.fold_binary_const(op_id, bounds);
                        } else if bop == BOp::And && ((bounds.get(&x) == Some(&(0, 0))) || (bounds.get(&y) == Some(&(0, 0)))) {
                            self.ops[op_id].op = Op::Const(Constant::Bool(false));
                            rewrites += 1;
                        } else if bop == BOp::And && bounds.get(&x) == Some(&(1, 1)) {
                            record(&mut remaps, op_id, y);
                        } else if bop == BOp::And && bounds.get(&y) == Some(&(1, 1)) {
                            record(&mut remaps, op_id, x);
                        } else if bop == BOp::Or && ((bounds.get(&x) == Some(&(1, 1))) || (bounds.get(&y) == Some(&(1, 1)))) {
                            self.ops[op_id].op = Op::Const(Constant::Bool(true));
                            rewrites += 1;
                        } else if bop == BOp::Or && bounds.get(&x) == Some(&(0, 0)) {
                            record(&mut remaps, op_id, y);
                        } else if (bop == BOp::Or && bounds.get(&y) == Some(&(0, 0))) || x == y {
                            record(&mut remaps, op_id, x);
                        } else {
                            let comp = |a: OpId, b: OpId| matches!(self.at(a), Op::Unary { x, uop: UOp::Not } if *x == b);
                            if (bop == BOp::And && (comp(x, y) || comp(y, x)))
                                || (bop == BOp::Or && (comp(x, y) || comp(y, x)))
                            {
                                self.ops[op_id].op = Op::Const(Constant::Bool(bop == BOp::Or));
                                rewrites += 1;
                            } else {
                                let (sel, other) = match self.at(x) {
                                    Op::Select { .. } => (Some(x), y),
                                    _ => match self.at(y) {
                                        Op::Select { .. } => (Some(y), x),
                                        _ => (None, OpId::NULL),
                                    },
                                };
                                let mut folded = false;
                                if let Some(sel) = sel
                                    && let Op::Select { cond, if_true, if_false } = *self.at(sel)
                                {
                                    let rel = if cond == other {
                                        Some(true)
                                    } else if matches!(self.at(other), Op::Unary { x, uop: UOp::Not } if *x == cond) {
                                        Some(false)
                                    } else {
                                        None
                                    };
                                    if let Some(c) = rel {
                                        let arm = match (bop == BOp::And, c) {
                                            (true, true) | (false, false) => if_true,
                                            _ => if_false,
                                        };
                                        self.ops[op_id].op = Op::Binary { x: arm, y: other, bop };
                                        rewrites += 1;
                                        folded = true;
                                    }
                                }
                                if !folded {
                                    // Absorption: `x && (x && z)` and `x && (x || z)`
                                    // both remain `x` (and the dual for `||`).
                                    let dual = if bop == BOp::And { BOp::Or } else { BOp::And };
                                    let absorb = |k: &Self, other: OpId| -> Option<OpId> {
                                        let Op::Binary { x: a, y: b, bop: ob } = *k.at(other) else {
                                            return None;
                                        };
                                        if a != x && b != x && a != y && b != y {
                                            return None;
                                        }
                                        if ob == bop {
                                            Some(other)
                                        } else if ob == dual {
                                            if a == x || b == x { Some(x) } else { Some(y) }
                                        } else {
                                            None
                                        }
                                    };
                                    // Resolution: `a && (!a || b) -> a && b` and the
                                    // dual `a || (!a && b) -> a || b`.
                                    let resolve = |k: &Self, cond: OpId, other: OpId| -> Option<OpId> {
                                        let Op::Binary { x: a, y: b, bop: ob } = *k.at(other) else {
                                            return None;
                                        };
                                        if ob != dual {
                                            return None;
                                        }
                                        if matches!(k.at(a), Op::Unary { x, uop: UOp::Not } if *x == cond) {
                                            Some(b)
                                        } else if matches!(k.at(b), Op::Unary { x, uop: UOp::Not } if *x == cond) {
                                            Some(a)
                                        } else {
                                            None
                                        }
                                    };
                                    if let Some(r) = resolve(self, x, y) {
                                        self.ops[op_id].op = Op::Binary { x, y: r, bop };
                                        rewrites += 1;
                                    } else if let Some(r) = resolve(self, y, x) {
                                        self.ops[op_id].op = Op::Binary { x: r, y, bop };
                                        rewrites += 1;
                                    } else if let Some(r) = absorb(self, x).or_else(|| absorb(self, y)) {
                                        record(&mut remaps, op_id, r);
                                    } else if bop == BOp::And {
                                        if let Some(new_y) = propagate_assumed(self, y, x, true, op_id) {
                                            self.ops[op_id].op = Op::Binary { x, y: new_y, bop };
                                            rewrites += 1;
                                        } else if let Some(new_x) = propagate_assumed(self, x, y, true, op_id) {
                                            self.ops[op_id].op = Op::Binary { x: new_x, y, bop };
                                            rewrites += 1;
                                        }
                                    } else if let Some(new_y) = propagate_assumed(self, y, x, false, op_id) {
                                        self.ops[op_id].op = Op::Binary { x, y: new_y, bop };
                                        rewrites += 1;
                                    } else if let Some(new_x) = propagate_assumed(self, x, y, false, op_id) {
                                        self.ops[op_id].op = Op::Binary { x: new_x, y, bop };
                                        rewrites += 1;
                                    }
                                }
                            }
                        }
                    }
                    BOp::Mul => {
                        let (x, y) = match self.ops[op_id].op {
                            Op::Binary { x, y, .. } => (x, y),
                            _ => unreachable!(),
                        };
                        // `bool * x` is a pick, not a product: a Bool is 0/1, so
                        // the product is `select(cond, x, 0)` elementwise. The
                        // frontend writes `relu` (and `leaky_relu`, `selu`,
                        // `hard_sigmoid`, every `elu` shape) as
                        // `cast(cmp, dtype) * x`, and the *cast* is what forces
                        // `tt_sfp_compare`'s whole IEEE comparison tile -- ~40
                        // instructions holding `L0..L7` -- to be materialised for
                        // a single predicate. `Select` lowers to a masked move,
                        // which is the cheaper spelling on every backend.
                        let dt = self.dtype(op_id);
                        let zero = match dt {
                            DType::F32 => Some(Constant::new(0.0f32)),
                            DType::I32 => Some(Constant::new(0i32)),
                            _ => None,
                        };
                        let pred = |k: &Kernel, o: OpId| match k.at(o) {
                            Op::Cast { x: c, dtype } if *dtype == dt && k.dtype(*c) == DType::Bool => Some(*c),
                            _ => None,
                        };
                        let pick = zero.and_then(|z| {
                            // `if_true` must be the tile: `Select` follows it for
                            // the result shape.
                            pred(self, x)
                                .filter(|_| !matches!(self.ops[y].op, Op::Const(_)))
                                .map(|c| (c, y, z))
                                .or_else(|| pred(self, y).filter(|_| !matches!(self.ops[x].op, Op::Const(_))).map(|c| (c, x, z)))
                        });
                        match pick {
                            Some((cond, keep, zero)) => {
                                let zero = self.insert_before(op_id, Op::Const(zero));
                                self.ops[op_id].op = Op::Select { cond, if_true: keep, if_false: zero };
                                rewrites += 1;
                            }
                            None => self.fold_binary_const(op_id, bounds),
                        }
                    }
                    _ => self.fold_binary_const(op_id, bounds),
                },
                Op::Select { cond, if_true, if_false } => {
                    // Banker's rounding written as
                    // `cond ? -floor(-(x - 0.5)) : floor(x + 0.5)` with
                    // `cond = (x > 0) == (trunc(trunc(x) / 2) == trunc(x) / 2)`:
                    // the parity condition flips the tie towards the even
                    // integer, so the whole select is `round_neven(x)` (PTX
                    // `cvt.rni`).
                    let round_arg = {
                        let const_is = |k: &Self, o: OpId, v: f64| k.resolve_const(o).and_then(|c| c.as_float()) == Some(v);
                        let neg_of = |k: &Self, o: OpId| -> Option<OpId> {
                            match *k.at(o) {
                                Op::Unary { x, uop: UOp::Neg } => Some(x),
                                Op::Binary { x, y, bop: BOp::Mul } => {
                                    if const_is(k, y, -1.0) {
                                        Some(x)
                                    } else if const_is(k, x, -1.0) {
                                        Some(y)
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        };
                        let floor_of = |k: &Self, o: OpId| -> Option<OpId> {
                            match *k.at(o) {
                                Op::Unary { x, uop: UOp::Floor } => Some(x),
                                _ => None,
                            }
                        };
                        let trunc_of = |k: &Self, o: OpId| -> Option<OpId> {
                            match *k.at(o) {
                                Op::Unary { x, uop: UOp::Trunc } => Some(x),
                                _ => None,
                            }
                        };
                        (|| -> Option<OpId> {
                            let inner = neg_of(self, if_true)?;
                            let arg = floor_of(self, inner)?;
                            let sub = neg_of(self, arg)?;
                            let x = match *self.at(sub) {
                                Op::Binary { x, y, bop: BOp::Sub } if const_is(self, y, 0.5) => x,
                                Op::Binary { x, y, bop: BOp::Add } if const_is(self, y, -0.5) => x,
                                Op::Binary { x, y, bop: BOp::Add } if const_is(self, x, -0.5) => y,
                                _ => return None,
                            };
                            let dtype = self.dtype(x);
                            if !matches!(dtype, DType::F32 | DType::F64)
                                || self.dtype(if_true) != dtype
                                || self.dtype(if_false) != dtype
                            {
                                return None;
                            }
                            let add = floor_of(self, if_false)?;
                            match *self.at(add) {
                                Op::Binary { x: a, y: b, bop: BOp::Add }
                                    if (a == x && const_is(self, b, 0.5)) || (b == x && const_is(self, a, 0.5)) => {}
                                _ => return None,
                            }
                            let Op::Binary { x: ca, y: cb, bop: BOp::Eq } = *self.at(cond) else {
                                return None;
                            };
                            let gt_zero = |o: OpId| -> bool {
                                let Op::Binary { x: a, y: b, bop: BOp::Cmpgt } = *self.at(o) else {
                                    return false;
                                };
                                (a == x && const_is(self, b, 0.0)) || (b == x && const_is(self, a, 0.0))
                            };
                            let parity = |o: OpId| -> bool {
                                let Op::Binary { x: a, y: b, bop: BOp::Eq } = *self.at(o) else {
                                    return false;
                                };
                                let check = |trunc_side: OpId, div_side: OpId| -> bool {
                                    if trunc_of(self, trunc_side) != Some(div_side) {
                                        return false;
                                    }
                                    let Op::Binary { x: dv, y: dc, bop: BOp::Div } = *self.at(div_side) else {
                                        return false;
                                    };
                                    const_is(self, dc, 2.0) && trunc_of(self, dv) == Some(x)
                                };
                                check(a, b) || check(b, a)
                            };
                            ((gt_zero(ca) && parity(cb)) || (gt_zero(cb) && parity(ca))).then_some(x)
                        })()
                    };
                    if let Some(x) = round_arg {
                        self.ops[op_id].op = Op::Unary { x, uop: UOp::RoundNEven };
                        rewrites += 1;
                        continue;
                    }
                    let zero_bits =
                        |k: &Self, o: OpId| matches!(k.at(o), Op::Const(c) if c.to_le_bytes().iter().all(|&b| b == 0));
                    let zero_on_false = |k: &Self, root: OpId, cond: OpId| -> bool {
                        let mut stack = vec![root];
                        let mut steps = 0usize;
                        while let Some(o) = stack.pop() {
                            steps += 1;
                            if steps > 64 {
                                return false;
                            }
                            if zero_bits(k, o) {
                                continue;
                            }
                            match *k.at(o) {
                                Op::Select { cond: c2, if_false: f2, .. } => {
                                    // With `cond` false, `c2 -> cond` forces the
                                    // nested select into its false arm.
                                    if implies(k, c2, cond) {
                                        stack.push(f2);
                                    } else {
                                        return false;
                                    }
                                }
                                Op::Unary { x, uop: UOp::Trunc | UOp::Floor } => stack.push(x),
                                Op::Cast { x, .. } | Op::Bitcast { x, .. } => stack.push(x),
                                Op::Binary { x, y, bop } => match bop {
                                    BOp::Add | BOp::Sub | BOp::BitOr | BOp::BitXor | BOp::BitAnd | BOp::And => {
                                        stack.push(x);
                                        stack.push(y);
                                    }
                                    BOp::BitShiftLeft | BOp::BitShiftRight => stack.push(x),
                                    _ => return false,
                                },
                                _ => return false,
                            }
                        }
                        true
                    };
                    // A predicate provably constant by bounds takes its arm
                    // outright (remap, never a guard). Bool bounds are 0/1:
                    // (0,0) is false, (1,1) is true. This collapses
                    // bounds-clamped index guards (linearize masked views)
                    // without waiting for the condition chain itself to fold
                    // to a constant op first: narrowed And/Cmp bounds already
                    // decide the predicate here.
                    let decided = bounds.get(&cond).copied();
                    if decided == Some((0, 0)) {
                        record(&mut remaps, op_id, if_false);
                    } else if decided == Some((1, 1)) || if_true == if_false {
                        record(&mut remaps, op_id, if_true);
                    } else if let (Op::Const(Constant::Bool(tv)), Op::Const(Constant::Bool(fv))) =
                        (self.at(if_true), self.at(if_false))
                    {
                        match (tv, fv) {
                            (true, false) => record(&mut remaps, op_id, cond),
                            (false, true) => {
                                self.ops[op_id].op = Op::Unary { x: cond, uop: UOp::Not };
                                rewrites += 1;
                            }
                            (true, true) => {
                                let c = self.insert_before(op_id, Op::Const(Constant::Bool(true)));
                                record(&mut remaps, op_id, c);
                            }
                            (false, false) => {
                                let c = self.insert_before(op_id, Op::Const(Constant::Bool(false)));
                                record(&mut remaps, op_id, c);
                            }
                        }
                    } else if zero_bits(self, if_false) && zero_on_false(self, if_true, cond) {
                        record(&mut remaps, op_id, if_true);
                    } else if let Op::Select { cond: c2, if_true: t2, .. } = self.at(if_true)
                        && implies(self, cond, *c2)
                    {
                        self.ops[op_id].op = Op::Select { cond, if_true: *t2, if_false };
                        rewrites += 1;
                    } else if let Op::Select { cond: c2, if_false: f2, .. } = self.at(if_false)
                        && implies(self, *c2, cond)
                    {
                        self.ops[op_id].op = Op::Select { cond, if_true, if_false: *f2 };
                        rewrites += 1;
                    } else if let Op::Select { cond: c2, if_true: t2, if_false: f2 } = self.at(if_true)
                        && *f2 == if_false
                    {
                        let (c2, t2) = (*c2, *t2);
                        let c = self.insert_before(op_id, Op::Binary { x: cond, y: c2, bop: BOp::And });
                        self.ops[op_id].op = Op::Select { cond: c, if_true: t2, if_false };
                        rewrites += 1;
                    } else if let Op::Select { cond: c2, if_true: t2, if_false: f2 } = self.at(if_false)
                        && *t2 == if_true
                    {
                        let (c2, f2) = (*c2, *f2);
                        let c = self.insert_before(op_id, Op::Binary { x: cond, y: c2, bop: BOp::Or });
                        self.ops[op_id].op = Op::Select { cond: c, if_true, if_false: f2 };
                        rewrites += 1;
                    } else if let Some(new_true) = match *self.at(if_true) {
                        Op::Unary { x: inner, uop } => match *self.at(inner) {
                            Op::Select { cond: c2, if_true: t2, .. } if implies(self, cond, c2) => Some(Op::Unary { x: t2, uop }),
                            _ => None,
                        },
                        Op::Cast { x: inner, dtype } => match *self.at(inner) {
                            Op::Select { cond: c2, if_true: t2, .. } if implies(self, cond, c2) => {
                                Some(Op::Cast { x: t2, dtype })
                            }
                            _ => None,
                        },
                        Op::Bitcast { x: inner, dtype } => match *self.at(inner) {
                            Op::Select { cond: c2, if_true: t2, .. } if implies(self, cond, c2) => {
                                Some(Op::Bitcast { x: t2, dtype })
                            }
                            _ => None,
                        },
                        _ => None,
                    } {
                        let repl = self.insert_before(op_id, new_true);
                        self.ops[op_id].op = Op::Select { cond, if_true: repl, if_false };
                        rewrites += 1;
                    } else if let Some(new_false) = match *self.at(if_false) {
                        Op::Unary { x: inner, uop } => match *self.at(inner) {
                            Op::Select { cond: c2, if_false: f2, .. } if implies(self, c2, cond) => {
                                Some(Op::Unary { x: f2, uop })
                            }
                            _ => None,
                        },
                        Op::Cast { x: inner, dtype } => match *self.at(inner) {
                            Op::Select { cond: c2, if_false: f2, .. } if implies(self, c2, cond) => {
                                Some(Op::Cast { x: f2, dtype })
                            }
                            _ => None,
                        },
                        Op::Bitcast { x: inner, dtype } => match *self.at(inner) {
                            Op::Select { cond: c2, if_false: f2, .. } if implies(self, c2, cond) => {
                                Some(Op::Bitcast { x: f2, dtype })
                            }
                            _ => None,
                        },
                        _ => None,
                    } {
                        let repl = self.insert_before(op_id, new_false);
                        self.ops[op_id].op = Op::Select { cond, if_true, if_false: repl };
                        rewrites += 1;
                    } else if let Some(new_true) = propagate_assumed(self, if_true, cond, true, op_id) {
                        self.ops[op_id].op = Op::Select { cond, if_true: new_true, if_false };
                        rewrites += 1;
                    } else if self.dtype(op_id) == DType::Bool {
                        if self.at(if_false) == &Op::Const(Constant::Bool(false)) {
                            self.ops[op_id].op = Op::Binary { x: cond, y: if_true, bop: BOp::And };
                            rewrites += 1;
                        } else if self.at(if_false) == &Op::Const(Constant::Bool(true)) {
                            let n = self.insert_before(op_id, Op::Unary { x: cond, uop: UOp::Not });
                            self.ops[op_id].op = Op::Binary { x: n, y: if_true, bop: BOp::Or };
                            rewrites += 1;
                        } else if self.at(if_true) == &Op::Const(Constant::Bool(true)) {
                            self.ops[op_id].op = Op::Binary { x: cond, y: if_false, bop: BOp::Or };
                            rewrites += 1;
                        } else if self.at(if_true) == &Op::Const(Constant::Bool(false)) {
                            let n = self.insert_before(op_id, Op::Unary { x: cond, uop: UOp::Not });
                            self.ops[op_id].op = Op::Binary { x: n, y: if_false, bop: BOp::And };
                            rewrites += 1;
                        }
                    }
                }
                _ => {}
            }
        }

        let remapped = remaps.len();
        self.apply_remaps(&remaps);
        rewrites + remapped + (self.ops.len().0 as usize).saturating_sub(before_len)
    }

    /// An index variable never leaves its own extent: `idx < len` and
    /// `idx >= 0` hold by construction for a group range, a loop counter and a
    /// local range, where `len` is the range's own extent. Identity is the
    /// whole relation — the same extent op, or an equal resolved constant
    /// (identical chains are CSE'd before this pass runs) — so a clamp that
    /// really narrows the index (`idx - lp < len - lp - rp` after a pad) keeps
    /// its comparison, and a dropped one can never hide a mask.
    ///
    /// Linearize writes these two checks for every masked view
    /// (`linearize.rs`, the `pc` terms over `SDim { idx, len }`); proving them
    /// here instead of at the point they are written keeps the lowering free of
    /// any shape judgement.
    fn fold_range_bound(&mut self, op_id: OpId, x: OpId, y: OpId, bop: BOp) -> bool {
        let symbolic = match *self.at(x) {
            Op::Range { kind: RangeKind::Group(len), .. } | Op::Loop { len } => Some(len),
            Op::Range { kind: RangeKind::Local(_), .. } => None,
            _ => return false,
        };
        let holds = match bop {
            // A range's lower bound is 0 by definition.
            BOp::Cmpge => self.resolve_const(y).and_then(Constant::as_dim) == Some(0),
            BOp::Cmplt => match symbolic {
                Some(len) => {
                    len == y
                        || self
                            .resolve_const(len)
                            .and_then(Constant::as_dim)
                            .zip(self.resolve_const(y).and_then(Constant::as_dim))
                            .is_some_and(|(l, r)| l == r)
                }
                None => {
                    let Op::Range { kind: RangeKind::Local(width), .. } = *self.at(x) else {
                        return false;
                    };
                    self.resolve_const(y).and_then(Constant::as_dim) == Some(i64::from(width))
                }
            },
            _ => return false,
        };
        if holds {
            self.ops[op_id].op = Op::Const(Constant::Bool(true));
        }
        holds
    }

    /// Fold a `Binary` whose operands are constant or bounds-decided: the
    /// generic fallthrough for every BOp that has no shape rule of its own.
    fn fold_binary_const(&mut self, op_id: OpId, bounds: &Map<OpId, (Dim, Dim)>) {
        let &Op::Binary { x, y, bop } = self.at(op_id) else {
            return;
        };
        if self.dtype(x).is_float() {
            return;
        }
        let folded: Option<Constant> = match (self.at(x).clone(), self.at(y).clone()) {
            (Op::Const(cx), Op::Const(cy)) => Some(Constant::binary(cx, cy, bop)),
            (Op::Const(cx), _) => bounds
                .get(&y)
                .and_then(|&(lb, ub)| cx.as_dim().and_then(|cv| fold_cmp(bop, lb, ub, cv, true).map(Constant::Bool))),
            (_, Op::Const(cy)) => bounds
                .get(&x)
                .and_then(|&(lb, ub)| cy.as_dim().and_then(|cv| fold_cmp(bop, lb, ub, cv, false).map(Constant::Bool))),
            _ => None,
        };
        if let Some(c) = folded {
            self.ops[op_id].op = Op::Const(c);
        }
    }

    /// Rewrite `x / 2^k` into `x >> k` and `x % 2^k` into `x & (2^k - 1)` when
    /// `x` is provably non-negative. For such an `x` the quotient and the
    /// residue are exactly the shift and the low bits, while the backend prints
    /// an integer `Div`/`Mod` as a `div`/`rem` instruction: a 64-bit one lowers
    /// to a subroutine call worth tens of instructions per execution.
    ///
    /// The non-negativity comes from the conservative bounds, so the rewrite
    /// never changes a truncated (negative) quotient's rounding.
    fn reduce_pow2_div_mod(&mut self, bounds: &Map<OpId, (Dim, Dim)>) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("reduce_pow2_div_mod");
        let mut op_id = self.head;
        while !op_id.is_null() {
            let next = self.next_op(op_id);
            let &Op::Binary { x, y, bop } = self.at(op_id) else {
                op_id = next;
                continue;
            };
            if !matches!(bop, BOp::Div | BOp::Mod) {
                op_id = next;
                continue;
            }
            let Some(d) = self.resolve_const(y).and_then(Constant::as_dim) else {
                op_id = next;
                continue;
            };
            if d <= 0 || d & (d - 1) != 0 {
                op_id = next;
                continue;
            }
            let dtype = self.dtype(x);
            if !dtype.is_int() {
                op_id = next;
                continue;
            }
            if !bounds.get(&x).is_some_and(|&(lo, _)| lo >= 0) {
                op_id = next;
                continue;
            }
            let amount = i64::from(d.trailing_zeros());
            let konst = match bop {
                BOp::Div => amount,
                BOp::Mod => d - 1,
                _ => unreachable!("the arm above kept only Div and Mod"),
            };
            let c = self.insert_before(op_id, Op::Const(Constant::from_le_bytes(&konst.to_le_bytes(), dtype)));
            let bop = if bop == BOp::Div { BOp::BitShiftRight } else { BOp::BitAnd };
            self.ops[op_id].op = Op::Binary { x, y: c, bop };
            op_id = next;
        }
    }

    /// Collapse `(a % n) + n * (a / n)` (and its commutation) back to `a`, the
    /// general integer round-trip identity `a = n * (a / n) + (a % n)`. This
    /// fires for non-power-of-two strides where `simplify_demux_roundtrip`
    /// (which requires power-of-two strides) cannot simplify the chain. Guarded
    /// to non-negative `a` and positive `n` (truncated div/mod), using the
    /// conservative bounds.
    fn simplify_mod_div_identity(&mut self, bounds: &Map<OpId, (Dim, Dim)>) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("simplify_mod_div_identity");
        let mut remaps: Map<OpId, OpId> = Map::default();
        // `(a % n) + (n * (a / n))` (in either order at both levels): the
        // truncated-division round-trip, valid for non-negative `a` and
        // positive `n`. Operand orders are handled by the matcher's
        // commutativity retry; the repeated `a`/`n` binders assert the
        // shared operands (replacing `match_div_a_n`'s `==` checks); the
        // integer binders replace the float-dtype guard.
        let a = Pat::bind('a').int();
        let n = Pat::bind('n').int();
        let pat = (&a % &n) + (&n * (&a / &n));
        let mut op_id = self.head;
        while !op_id.is_null() {
            let next = self.next_op(op_id);
            // Bulk refusal: the round-trip identity is rooted at an `Add`.
            if !matches!(self.at(op_id), Op::Binary { bop: BOp::Add, .. }) {
                op_id = next;
                continue;
            }
            // Second, cheaper gate: the Add must join a `%` with a `*` (either
            // order); the div is nested under the multiply. Two discriminant
            // reads instead of the full pattern walk.
            let &Op::Binary { x: add_x, y: add_y, .. } = self.at(op_id) else {
                op_id = next;
                continue;
            };
            let modulo = |k: &Self, o: OpId| matches!(k.at(o), Op::Binary { bop: BOp::Mod, .. });
            let product = |k: &Self, o: OpId| matches!(k.at(o), Op::Binary { bop: BOp::Mul, .. });
            if !(modulo(self, add_x) && product(self, add_y) || modulo(self, add_y) && product(self, add_x)) {
                op_id = next;
                continue;
            }
            if let Some(m) = self.match_pat(op_id, &pat) {
                let (a, n) = (m.op('a'), m.op('n'));
                // Default to the widest possible (negative) bound so a missing entry in
                // the conservative bounds map does NOT silently satisfy `a >= 0`. `n`
                // defaults to 0, which fails the `n > 0` check, so an unbounded `n` is
                // also refused.
                let a_lb = bounds.get(&a).map_or(Dim::MIN, |&(lb, _)| lb);
                let n_lb = bounds.get(&n).map_or(0, |&(lb, _)| lb);
                if a_lb >= 0 && n_lb > 0 {
                    record(&mut remaps, op_id, a);
                }
            }
            op_id = next;
        }

        self.apply_remaps(&remaps);
    }

    /// Try to recognize an expression as `root * weight + constant` where the
    /// expression extracts disjoint mixed-radix digits of `root` via
    /// div/mod/shr, scales each digit via mul/shl, and sums them (a
    /// round-trip after merge + constant folding). A power-of-two radix makes
    /// the digits bit slices and the weight a shift, but no radix has to be a
    /// power of two.
    fn simplify_demux_roundtrip(&mut self, bounds: &Map<OpId, (Dim, Dim)>) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("simplify_demux_roundtrip");
        let mut remaps: Map<OpId, OpId> = Map::default();
        /// One field of a variable: `((root / lo) % width) * shift`, for
        /// non-negative integers, where all three are positive multipliers.
        ///
        /// The fields of a round trip are the mixed-radix digits of `root`:
        /// `lo` is the product of the lower radices, `width` the digit's
        /// radix, and `shift` the weight the digit was multiplied by on the
        /// way back. A power-of-two radix makes this the old bit-slice model
        /// (`lo = 2^l`, `width = 2^w`), but nothing here needs a radix to be
        /// a power of two; `width == Dim::MAX` means "to the top of `root`",
        /// filled in from the bounds.
        #[derive(Clone)]
        struct Slice {
            root: OpId,
            lo: Dim,
            width: Dim,
            shift: Dim,
        }

        /// Returns (slices derived from a loop root, constant expression not derived from root).
        fn collect_slices_inner(
            k: &mut Kernel,
            op_id: OpId,
            memo: &mut Map<OpId, (Vec<Slice>, Option<OpId>)>,
        ) -> (Vec<Slice>, Option<OpId>) {
            if let Some(cached) = memo.get(&op_id) {
                return cached.clone();
            }
            let result = (|| {
                match *k.at(op_id) {
                    Op::Binary { x, y, bop: BOp::Add } => {
                        let (mut ls, lc) = collect_slices_inner(k, x, memo);
                        let (rs, rc) = collect_slices_inner(k, y, memo);
                        // Try to merge slices; if roots differ, non-root side becomes constant
                        let slices = if !ls.is_empty() && !rs.is_empty() && ls[0].root != rs[0].root {
                            // One side's root is not the loop — treat the whole other
                            // operand as an opaque constant term (it may carry its own
                            // scale, e.g. `4*loop`), never just its bare loop root.
                            // The kept side's own constant (if any) joins the term:
                            // dropping it would silently lose a summand.
                            if matches!(k.at(ls[0].root), Op::Loop { .. }) {
                                let constant = match lc {
                                    Some(a) => Some(k.insert_before(op_id, Op::Binary { x: a, y, bop: BOp::Add })),
                                    None => Some(y),
                                };
                                return (ls, constant);
                            } else {
                                let constant = match rc {
                                    Some(b) => Some(k.insert_before(op_id, Op::Binary { x, y: b, bop: BOp::Add })),
                                    None => Some(x),
                                };
                                return (rs, constant);
                            }
                        } else {
                            if ls.is_empty() {
                                ls = rs;
                            } else if !rs.is_empty() {
                                ls.extend(rs);
                            }
                            ls
                        };
                        // Merge constant terms
                        let constant = match (lc, rc) {
                            (Some(a), Some(b)) => Some(k.insert_before(op_id, Op::Binary { x: a, y: b, bop: BOp::Add })),
                            (Some(a), None) => Some(a),
                            (None, Some(b)) => Some(b),
                            (None, None) => None,
                        };
                        (slices, constant)
                    }
                    Op::Binary { x, y, bop: BOp::BitShiftLeft } if is_const(k, y) => {
                        let c = match const_u64(k, y) {
                            Some(c) => c,
                            None => return (vec![], None),
                        };
                        let (mut slices, constant) = collect_slices_inner(k, x, memo);
                        let factor = if (0..64).contains(&c) {
                            Dim::from(1i64) << c
                        } else {
                            return (vec![], Some(op_id));
                        };
                        for s in &mut slices {
                            s.shift = s.shift.saturating_mul(factor);
                        }
                        // (S + C) << k distributes exactly: the carried constant
                        // shifts with the slices.
                        let constant = match constant {
                            Some(cc) if !is_zero_const(k, cc) => {
                                Some(k.insert_before(op_id, Op::Binary { x: cc, y, bop: BOp::BitShiftLeft }))
                            }
                            c => c,
                        };
                        (slices, constant)
                    }
                    Op::Binary { x, y, bop: BOp::Mul } if is_const(k, x) || is_const(k, y) => {
                        let (term, cy) = if is_const(k, y) { (x, y) } else { (y, x) };
                        let c = match const_u64(k, cy) {
                            Some(c) => c,
                            None => return (vec![], Some(op_id)),
                        };
                        if c == 0 {
                            return (vec![], Some(op_id));
                        }
                        let (mut slices, constant) = collect_slices_inner(k, term, memo);
                        if slices.is_empty() {
                            return (vec![], Some(op_id));
                        }
                        for s in &mut slices {
                            s.shift = s.shift.saturating_mul(c);
                        }
                        // `(S + C) * c` distributes exactly: the carried constant
                        // scales with the multiply (keeping it unscaled would
                        // silently drop the factor). Any positive `c` is a digit
                        // weight, not just a power of two.
                        let constant = match constant {
                            Some(cc) if !is_zero_const(k, cc) => {
                                Some(k.insert_before(op_id, Op::Binary { x: cc, y: cy, bop: BOp::Mul }))
                            }
                            c => c,
                        };
                        (slices, constant)
                    }
                    Op::Binary { x, y, bop: BOp::Div } if is_const(k, y) => {
                        let c = match const_u64(k, y) {
                            Some(c) => c,
                            None => return (vec![], Some(op_id)),
                        };
                        if c == 0 {
                            return (vec![], Some(op_id));
                        }
                        let (slices, constant) = collect_slices_inner(k, x, memo);
                        // A digit only exists when the whole operand is the digit
                        // source. With a carried additive constant (or nothing to
                        // slice at all) the operand becomes the root itself: the
                        // identity is `d*(A + x/d) + (B + x%d) = d*A + B + x` for
                        // any `A`, `B`, which is what makes a stride that neither
                        // divides the root nor is a power of two — `k / 5120` —
                        // a digit at all.
                        let carries_const = matches!(constant, Some(cc) if !is_zero_const(k, cc));
                        if carries_const || slices.is_empty() {
                            return (vec![root_slice(x, c, Dim::MAX)], None);
                        }
                        let mut slices = slices;
                        let mut ok = true;
                        for s in &mut slices {
                            let shift = s.shift;
                            if shift > 0 && shift % c == 0 {
                                s.shift = shift / c;
                            } else if shift > 0 && c % shift == 0 {
                                let q = c / shift;
                                if s.width == Dim::MAX {
                                    s.lo = s.lo.saturating_mul(q);
                                } else if s.width % q == 0 {
                                    s.lo = s.lo.saturating_mul(q);
                                    s.width /= q;
                                } else {
                                    ok = false;
                                    break;
                                }
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            return (vec![root_slice(x, c, Dim::MAX)], None);
                        }
                        (slices, constant)
                    }
                    Op::Binary { x, y, bop: BOp::BitShiftRight } if is_const(k, y) => {
                        let c = match const_u64(k, y) {
                            Some(c) => c,
                            None => return (vec![], None),
                        };
                        let factor = if (0..64).contains(&c) {
                            Dim::from(1i64) << c
                        } else {
                            return (vec![], Some(op_id));
                        };
                        let (mut slices, constant) = collect_slices_inner(k, x, memo);
                        if slices.is_empty() {
                            // An opaque operand keeps its shift: `C >> k` is a
                            // constant term of its own, not `C`.
                            let constant =
                                constant.map(|cc| k.insert_before(op_id, Op::Binary { x: cc, y, bop: BOp::BitShiftRight }));
                            return (vec![], constant);
                        }
                        // A carried additive constant cannot be separated from
                        // the shift's rounding: `(S + C) >> k` is not
                        // `(S >> k) + C`. Treat the whole operand as the root.
                        if matches!(constant, Some(cc) if !is_zero_const(k, cc)) {
                            return (vec![root_slice(x, factor, Dim::MAX)], None);
                        }
                        let mut ok = true;
                        for s in &mut slices {
                            let shift = s.shift;
                            if shift > 0 && shift % factor == 0 {
                                s.shift = shift / factor;
                            } else if shift > 0 && factor % shift == 0 {
                                let q = factor / shift;
                                if s.width == Dim::MAX {
                                    s.lo = s.lo.saturating_mul(q);
                                } else if s.width % q == 0 {
                                    s.lo = s.lo.saturating_mul(q);
                                    s.width /= q;
                                } else {
                                    ok = false;
                                    break;
                                }
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            return (vec![root_slice(x, factor, Dim::MAX)], None);
                        }
                        (slices, constant)
                    }
                    Op::Binary { x, y, bop: BOp::Mod } if is_const(k, y) => {
                        let c = match const_u64(k, y) {
                            Some(c) => c,
                            None => return (vec![], Some(op_id)),
                        };
                        if c == 0 {
                            return (vec![], Some(op_id));
                        }
                        let (slices, constant) = collect_slices_inner(k, x, memo);
                        let carries_const = matches!(constant, Some(cc) if !is_zero_const(k, cc));
                        if carries_const || slices.is_empty() {
                            return (vec![root_slice(x, 1, c)], None);
                        }
                        let mut slices = slices;
                        let mut ok = true;
                        for s in &mut slices {
                            if s.shift != 1 {
                                ok = false;
                                break;
                            }
                            if s.width == Dim::MAX {
                                s.width = c;
                            } else if c >= s.width {
                            } else if s.width % c == 0 {
                                s.width = c;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            return (vec![root_slice(x, 1, c)], None);
                        }
                        // Mod does not distribute over addition: a carried
                        // nonzero constant would leak into the residue, so the
                        // operand becomes the root for its residue digit.
                        (slices, constant)
                    }
                    Op::Binary { x, y, bop: BOp::BitAnd } if is_const(k, x) || is_const(k, y) => {
                        let (term, cy) = if is_const(k, y) { (x, y) } else { (y, x) };
                        let Some(mask) = const_u64(k, cy) else {
                            return (vec![], Some(op_id));
                        };
                        if mask <= 0 {
                            return (vec![], Some(op_id));
                        }
                        let Some(c) = mask.checked_add(1) else {
                            return (vec![], Some(op_id));
                        };
                        // A low-bit mask `x & (2^k - 1)` is the residue modulo `2^k`.
                        if mask & c != 0 {
                            return (vec![], Some(op_id));
                        }
                        let (slices, constant) = collect_slices_inner(k, term, memo);
                        let carries_const = matches!(constant, Some(cc) if !is_zero_const(k, cc));
                        if carries_const || slices.is_empty() {
                            return (vec![root_slice(term, 1, c)], None);
                        }
                        let mut slices = slices;
                        let mut ok = true;
                        for s in &mut slices {
                            if s.shift != 1 {
                                ok = false;
                                break;
                            }
                            if s.width == Dim::MAX {
                                s.width = c;
                            } else if c >= s.width {
                            } else if s.width % c == 0 {
                                s.width = c;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            return (vec![root_slice(term, 1, c)], None);
                        }
                        (slices, constant)
                    }
                    _ => {
                        if matches!(k.at(op_id), Op::Loop { .. }) {
                            (vec![root_slice(op_id, 1, Dim::MAX)], None)
                        } else {
                            // Not a loop root — treat entire expression as constant
                            (vec![], Some(op_id))
                        }
                    }
                }
            })();
            memo.insert(op_id, result.clone());
            result
        }

        fn const_u64(k: &Kernel, op_id: OpId) -> Option<Dim> {
            match k.at(op_id) {
                Op::Const(c) => c.as_dim(),
                _ => None,
            }
        }
        fn is_const(k: &Kernel, op_id: OpId) -> bool {
            matches!(k.at(op_id), Op::Const(_))
        }
        /// A const op holding numeric zero. A zero carried constant is the
        /// identity for the slice roundtrip (slices + 0), so the div/mod
        /// demote and mul/shl scaling below leave it untouched.
        fn is_zero_const(k: &Kernel, op_id: OpId) -> bool {
            matches!(k.at(op_id), Op::Const(c) if c.is_zero())
        }
        /// The operand itself as a one-slice root, `((x / lo) % width) * 1`.
        fn root_slice(root: OpId, lo: Dim, width: Dim) -> Slice {
            Slice { root, lo, width, shift: 1 }
        }

        let mut slice_memo: Map<OpId, (Vec<Slice>, Option<OpId>)> = Map::default();
        let mut op_id = self.head;
        while !op_id.is_null() {
            let next = self.next_op(op_id);
            let (x, y) = match self.at(op_id) {
                &Op::Binary { x, y, bop: BOp::Add } => (x, y),
                _ => {
                    op_id = next;
                    continue;
                }
            };

            // Skip if either operand is a constant
            if is_const(self, x) || is_const(self, y) {
                op_id = next;
                continue;
            }

            let ((x_slices, x_const), (y_slices, y_const)) =
                (collect_slices_inner(self, x, &mut slice_memo), collect_slices_inner(self, y, &mut slice_memo));

            let mut slices;
            let constant_term;
            match (x_slices.is_empty(), y_slices.is_empty()) {
                (true, true) => {
                    op_id = next;
                    continue;
                }
                (false, true) => {
                    slices = x_slices;
                    // y has no slices, so it is a constant term itself. If x also
                    // carried a non-derived constant, both must be preserved.
                    constant_term = if let Some(a) = x_const {
                        self.insert_before(op_id, Op::Binary { x: a, y, bop: BOp::Add })
                    } else {
                        y
                    };
                }
                (true, false) => {
                    slices = y_slices;
                    constant_term = if let Some(b) = y_const {
                        self.insert_before(op_id, Op::Binary { x, y: b, bop: BOp::Add })
                    } else {
                        x
                    };
                }
                (false, false) => {
                    if x_slices[0].root == y_slices[0].root {
                        slices = x_slices;
                        slices.extend(y_slices);
                        constant_term = match (x_const, y_const) {
                            (None, None) => OpId::NULL,
                            (Some(a), None) => a,
                            (None, Some(b)) => b,
                            (Some(a), Some(b)) => self.insert_before(op_id, Op::Binary { x: a, y: b, bop: BOp::Add }),
                        };
                    } else {
                        op_id = next;
                        continue;
                    }
                }
            }

            let root = slices[0].root;
            if slices.iter().any(|s| s.root != root) {
                op_id = next;
                continue;
            }
            // Below zero, `x / d` truncates toward zero and `x % d` carries the
            // sign: the digits are no longer a radix partition, so only fold a
            // root the bounds prove non-negative.
            if !bounds.get(&root).is_some_and(|&(lo, _)| lo >= 0) {
                op_id = next;
                continue;
            }

            // A digit is only a digit at its own radix position: the weight
            // `shift / lo` must be the same exact multiplier for every slice.
            let weight = |s: &Slice| (s.lo != 0 && s.shift % s.lo == 0).then(|| s.shift / s.lo);
            let Some(k_val) = weight(&slices[0]) else {
                op_id = next;
                continue;
            };
            if slices.iter().any(|s| weight(s) != Some(k_val)) {
                op_id = next;
                continue;
            }

            // The value span of `root` (bounds are conservative, so the span
            // may over-cover; the radices only have to reach it).
            let Some(&(_, max_root)) = bounds.get(&root) else {
                op_id = next;
                continue;
            };
            let span = max_root.saturating_add(1);

            // Filter radix-1 slices (e.g. x%1 == 0) — they are constant 0, not a partition piece.
            slices.retain(|s| s.width != 1);
            if slices.is_empty() {
                op_id = next;
                continue;
            }
            // Re-derive k_val after filtering (in case the empty slice was the first)
            let Some(k_val) = weight(&slices[0]) else {
                op_id = next;
                continue;
            };
            if slices.iter().any(|s| weight(s) != Some(k_val)) {
                op_id = next;
                continue;
            }

            // Sort by lo, fill in MAX widths from the span, verify the radices
            // tile: each slice starts where the previous radices end.
            slices.sort_by_key(|s| s.lo);
            let mut cursor = 1i64;
            let mut ok = true;
            for s in &slices {
                if s.lo != cursor {
                    ok = false;
                    break;
                }
                let w = if s.width == Dim::MAX {
                    span.saturating_add(s.lo - 1) / s.lo
                } else {
                    s.width
                };
                if w < 1 {
                    ok = false;
                    break;
                }
                cursor = s.lo.saturating_mul(w);
            }
            if !ok || cursor < span {
                op_id = next;
                continue;
            }

            // Only simplify true demux/roundtrip patterns (multiple slices).
            // A single slice is just an identity or shift — no roundtrip to collapse.
            if slices.len() < 2 {
                op_id = next;
                continue;
            }

            // Replace with root * k_val + constant (a shift when the weight is
            // a power of two, nothing when it is one).
            let scaled = if k_val == 1 {
                root
            } else if k_val > 0 && k_val & (k_val - 1) == 0 {
                let shift_const = self.insert_before(op_id, Op::Const(Constant::idx(k_val.trailing_zeros() as i64)));
                self.insert_before(op_id, Op::Binary { x: root, y: shift_const, bop: BOp::BitShiftLeft })
            } else {
                let weight_const = self.insert_before(op_id, Op::Const(Constant::idx(k_val)));
                self.insert_before(op_id, Op::Binary { x: root, y: weight_const, bop: BOp::Mul })
            };
            if !constant_term.is_null() {
                self.ops[op_id].op = Op::Binary { x: scaled, y: constant_term, bop: BOp::Add };
            } else {
                record(&mut remaps, op_id, scaled);
            }
            slice_memo.remove(&op_id);

            op_id = next;
        }

        self.apply_remaps(&remaps);
    }

    /// Simplify modulo and shift sequences using valid algebraic identities.
    ///
    /// Two sweeps run in order:
    ///
    /// 1. Ceiling identity (k = 1): `(x >> 1) + (x & 1)` collapses to `(x + 1) >> 1`
    ///    since `floor(x/2) + (x mod 2) = ceil(x/2)`.
    /// 2. Distribution: `(a + c*b) % m` -> `a % m` when `m | c`, and
    ///    `(a + c*b) >> k` / `(a + c*b) / c` -> `(a >> k) + b` / `(a / c) + b`.
    ///
    /// Every rewrite is guarded by conservative bounds so it only fires when
    /// provably valid (no overflow, non-negative operands).
    fn simplify_mod_shift_sequences(&mut self, bounds: &Map<OpId, (Dim, Dim)>) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("simplify_mod_shift_sequences");
        let mut remaps: Map<OpId, OpId> = Map::default();
        // `(x >> 1) + (x & 1)` -> `(x + 1) >> 1` (also `(x % 2)` residue).
        // Requires non-negative `x` (unsigned dtype) and `x + 1` not
        // overflowing. Restricted to `k == 1`: for `k >= 2` the sum
        // `floor(x/2^k) + (x mod 2^k)` is not `ceil(x/2^k)`. The repeated
        // `r` asserts the shared root structurally; the Add commutativity
        // retry covers both operand orders. `dtype` comes from the root
        // (shifts/residues preserve it; the old code read whichever Add
        // operand came first).
        // Arm pattern, built once (per-op construction dominated this pass).
        let pat_ceil_div = Pat::any([
            Pat::all([
                (Pat::bind('r') >> Pat::bind_const('k').int()) + (Pat::bind('r') % Pat::bind_const('s').int()),
                Pat::eq('k', 1),
                Pat::any([Pat::eq('s', 1), Pat::eq('s', 2)]),
            ]),
            Pat::all([
                (Pat::bind('r') >> Pat::bind_const('k').int()) + (Pat::bind('r') & Pat::bind_const('s').int()),
                Pat::eq('k', 1),
                Pat::any([Pat::eq('s', 1), Pat::eq('s', 2)]),
            ]),
        ]);
        let mut op_id = self.head;
        while !op_id.is_null() {
            let next = self.next_op(op_id);
            // Bulk refusal: `pat_ceil_div` is rooted at an `Add`, so anything
            // else cannot match and skips the (large, alternation-heavy)
            // pattern walk.
            if !matches!(self.at(op_id), Op::Binary { bop: BOp::Add, .. }) {
                op_id = next;
                continue;
            }
            // Second, cheaper gate: the Add must join a right-shift with a
            // residue (`%` or `&`) in either order. That is a pair of
            // discriminant reads, versus the full alternation walk.
            let &Op::Binary { x: add_x, y: add_y, .. } = self.at(op_id) else {
                op_id = next;
                continue;
            };
            let shift = |k: &Self, o: OpId| matches!(k.at(o), Op::Binary { bop: BOp::BitShiftRight, .. });
            let residue = |k: &Self, o: OpId| matches!(k.at(o), Op::Binary { bop: BOp::Mod | BOp::BitAnd, .. });
            if !(shift(self, add_x) && residue(self, add_y) || shift(self, add_y) && residue(self, add_x)) {
                op_id = next;
                continue;
            }
            if let Some(m) = self.match_pat(op_id, &pat_ceil_div) {
                let r = m.op('r');
                let dtype = self.dtype(r);
                if is_unsigned(dtype)
                    && let Some(&(_, max_root)) = bounds.get(&r)
                    && max_root.saturating_add(1) <= dtype_max(dtype) as Dim
                {
                    let add_const = self.insert_before(op_id, Op::Const(Constant::from_le_bytes(&1i64.to_le_bytes(), dtype)));
                    let plus = self.insert_before(op_id, Op::Binary { x: r, y: add_const, bop: BOp::Add });
                    let k_const = self.insert_before(op_id, Op::Const(Constant::from_le_bytes(&1i64.to_le_bytes(), dtype)));
                    let result = self.insert_before(op_id, Op::Binary { x: plus, y: k_const, bop: BOp::BitShiftRight });
                    record(&mut remaps, op_id, result);
                }
            }
            op_id = next;
        }

        // Distribution: `(a + c*b) % m` -> `a % m` when `m | c`, and
        // `(a + c*b) >> k` / `(a + c*b) / c` -> `(a >> k) + b` / `(a / c) + b`.
        // Inlined single walk; the multiple `c*b` matches `b + b` (c = 2),
        // `b << k` (c = 2^k), or `b * const`, inlined at both arms below.
        // All sides are unsigned, so minima are 0 and upper bounds suffice.
        // Const patterns built once.
        let pat_divisor = Pat::bind_const('m').int();
        let pat_amount = Pat::bind_const('a').int();
        let pat_dup_add = Pat::bind('b') + Pat::bind('b');
        let pat_shl_c = Pat::bind('b') << Pat::bind_const('k').int();
        let pat_mul_c = Pat::bind('b') * Pat::bind_const('c').int();
        let mut op_id = self.head;
        while !op_id.is_null() {
            let next = self.next_op(op_id);
            if let &Op::Binary { x, y, bop } = self.at(op_id) {
                match bop {
                    BOp::Mod => {
                        // Flattened sum: drop every addend that is a multiple
                        // of `m`, keeping the remainder under `% m`.
                        'modflat: {
                            let Some(m) = self.resolve_const(y).and_then(Constant::as_dim) else {
                                break 'modflat;
                            };
                            if m <= 0 {
                                break 'modflat;
                            }
                            let dtype = self.dtype(x);
                            if !dtype.is_int() {
                                break 'modflat;
                            }
                            let mut terms = Vec::new();
                            let mut konst = 0i64;
                            if !flatten_add(self, x, &mut terms, &mut konst) || terms.is_empty() || konst < 0 {
                                break 'modflat;
                            }
                            let mut ok = true;
                            for &t in &terms {
                                if !bounds.get(&t).is_some_and(|&(lo, _)| lo >= 0) {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok {
                                break 'modflat;
                            }
                            let is_multiple = |k: &Self, t: OpId| match *k.at(t) {
                                Op::Binary { x, y, bop: BOp::Mul } => [x, y]
                                    .iter()
                                    .any(|o| matches!(k.at(*o), Op::Const(c) if c.as_dim().is_some_and(|v| v > 0 && v % m == 0))),
                                Op::Binary { y, bop: BOp::BitShiftLeft, .. } => k
                                    .resolve_const(y)
                                    .and_then(Constant::as_dim)
                                    .is_some_and(|s| (0..63).contains(&s) && (1i128 << s) % i128::from(m) == 0),
                                Op::Const(c) => c.as_dim().is_some_and(|v| v % m == 0),
                                _ => false,
                            };
                            let mut rem = Vec::new();
                            let mut moved = false;
                            for &t in &terms {
                                if is_multiple(self, t) {
                                    moved = true;
                                } else {
                                    rem.push(t);
                                }
                            }
                            let rk = konst % m;
                            if rk != 0 {
                                rem.push(self.insert_before(op_id, Op::Const(Constant::from_le_bytes(&rk.to_le_bytes(), dtype))));
                            }
                            if !moved {
                                break 'modflat;
                            }
                            let rem_sum = if rem.is_empty() {
                                self.insert_before(op_id, Op::Const(dtype.zero_constant()))
                            } else {
                                let mut sum = rem[0];
                                for &t in &rem[1..] {
                                    sum = self.insert_before(op_id, Op::Binary { x: sum, y: t, bop: BOp::Add });
                                }
                                sum
                            };
                            self.ops[op_id].op = Op::Binary { x: rem_sum, y, bop: BOp::Mod };
                        }
                        // `(a + c*b) % m` -> `a % m` when `m` divides `c`.
                        // Guarded against overflow since a wrapping sum
                        // would break the identity.
                        if let Some(m) = self.match_pat(y, &pat_divisor).map(|m| m.int('m'))
                            && m != 0
                            && let Op::Binary { x: a, y: mult, bop: BOp::Add } = self.ops[x].op
                        {
                            for (a_side, mult_side) in [(a, mult), (mult, a)] {
                                if !is_unsigned(self.dtype(a_side)) {
                                    continue;
                                }
                                let mult_match = self
                                    .match_pat(mult_side, &pat_dup_add)
                                    .map(|m| (m.op('b'), 2))
                                    .or_else(|| {
                                        self.match_pat(mult_side, &pat_shl_c).and_then(|m| {
                                            let kv = m.int('k');
                                            (0..64).contains(&kv).then(|| (m.op('b'), 1i64 << kv))
                                        })
                                    })
                                    .or_else(|| self.match_pat(mult_side, &pat_mul_c).map(|m| (m.op('b'), m.int('c'))));
                                let Some((b, c)) = mult_match else {
                                    continue;
                                };
                                // c <= 0 never occurred under as_dim; the max
                                // reasoning below needs c >= 0 (c == 0 skips
                                // exactly as before).
                                if c <= 0 || c % m != 0 {
                                    continue;
                                }
                                let (Some(&(_, max_a)), Some(&(_, max_b))) = (bounds.get(&a_side), bounds.get(&b)) else {
                                    continue;
                                };
                                if max_a.saturating_add((c as Dim).saturating_mul(max_b)) > dtype_max(self.dtype(a_side)) as Dim {
                                    continue;
                                }
                                self.ops[op_id].op = Op::Binary { x: a_side, y, bop: BOp::Mod };
                                if max_a < m {
                                    record(&mut remaps, op_id, a_side);
                                }
                                break;
                            }
                        }
                    }
                    BOp::BitShiftRight | BOp::Div => {
                        // `(a + c*b) >> k` -> `(a >> k) + b` and
                        // `(a + c*b) / c` -> `(a / c) + b`, generalized to a
                        // flattened sum: every addend that is an exact multiple
                        // of the divisor moves out as its quotient; the leftover
                        // remainder stays under the shift/div. Requires integer
                        // operands proven non-negative and no sum overflow.
                        'shift: {
                            let Some(amount) = self.match_pat(y, &pat_amount).map(|m| m.int('a')) else {
                                break 'shift;
                            };
                            let c = match bop {
                                BOp::BitShiftRight if (1..64).contains(&amount) => 1i64 << amount,
                                BOp::Div if amount > 1 => amount,
                                _ => break 'shift,
                            };
                            let dtype = self.dtype(x);
                            if !dtype.is_int() {
                                break 'shift;
                            }
                            let mut terms = Vec::new();
                            let mut konst = 0i64;
                            if !flatten_add(self, x, &mut terms, &mut konst) || terms.is_empty() || konst < 0 {
                                break 'shift;
                            }
                            let mut max_sum = konst as Dim;
                            let mut ok = true;
                            for &t in &terms {
                                let Some(&(lo, hi)) = bounds.get(&t) else {
                                    ok = false;
                                    break;
                                };
                                if lo < 0 {
                                    ok = false;
                                    break;
                                }
                                max_sum = max_sum.saturating_add(hi);
                            }
                            if !ok || max_sum > dtype_max(dtype) as Dim {
                                break 'shift;
                            }
                            let factor = |c: i64, k: &Self, t: OpId| -> Option<(OpId, i64)> {
                                match *k.at(t) {
                                    Op::Binary { x, y, bop: BOp::Mul } => {
                                        let (c2, base) = match (k.at(x), k.at(y)) {
                                            (Op::Const(v), _) => (v.as_dim()?, y),
                                            (_, Op::Const(v)) => (v.as_dim()?, x),
                                            _ => return None,
                                        };
                                        if c2 > 0 && c2 % c == 0 { Some((base, c2 / c)) } else { None }
                                    }
                                    Op::Binary { x, y, bop: BOp::BitShiftLeft } => {
                                        let s = k.resolve_const(y).and_then(Constant::as_dim)?;
                                        if !(0..63).contains(&s) {
                                            return None;
                                        }
                                        let pow = 1i128 << s;
                                        if pow % i128::from(c) == 0 {
                                            Some((x, (pow / i128::from(c)) as i64))
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                }
                            };
                            let mut rem_terms = Vec::new();
                            let mut quot_terms = Vec::new();
                            let mut moved = false;
                            for &t in &terms {
                                if let Some((base, q)) = factor(c, self, t) {
                                    moved = true;
                                    if q == 1 {
                                        quot_terms.push(base);
                                    } else {
                                        let qc = self
                                            .insert_before(op_id, Op::Const(Constant::from_le_bytes(&q.to_le_bytes(), dtype)));
                                        quot_terms.push(self.insert_before(op_id, Op::Binary { x: base, y: qc, bop: BOp::Mul }));
                                    }
                                } else {
                                    rem_terms.push(t);
                                }
                            }
                            if !moved {
                                // A shift `>> amount` can peel a smaller power-of-two
                                // divisor `c = 2^m` of `2^amount` when the remaining
                                // sum is provably below `c`: `rem + c*Q < c*(Q+1)`
                                // shifts to `Q >> (amount - m)`. This is the strip-mined
                                // index case `(inner_factor * outer + inner) >> s` where
                                // the inner counter is bounded by its strip length.
                                if bop == BOp::BitShiftRight && amount > 1 {
                                    let mut handled = false;
                                    for mbits in (1..amount).rev() {
                                        let c2 = 1i64 << mbits;
                                        let mut quot: Vec<(OpId, i64)> = Vec::new();
                                        let mut rem_max: Dim = (konst % c2) as Dim;
                                        let mut ok2 = true;
                                        for &t in &terms {
                                            if let Some((base, q)) = factor(c2, self, t) {
                                                quot.push((base, q));
                                            } else if let Some(&(_, hi)) = bounds.get(&t) {
                                                rem_max = rem_max.saturating_add(hi);
                                            } else {
                                                ok2 = false;
                                                break;
                                            }
                                        }
                                        if !ok2 || quot.is_empty() || rem_max >= c2 as Dim {
                                            continue;
                                        }
                                        let mut parts = Vec::new();
                                        for (base, q) in quot {
                                            if q == 1 {
                                                parts.push(base);
                                            } else {
                                                let qc = self.insert_before(
                                                    op_id,
                                                    Op::Const(Constant::from_le_bytes(&q.to_le_bytes(), dtype)),
                                                );
                                                parts.push(
                                                    self.insert_before(op_id, Op::Binary { x: base, y: qc, bop: BOp::Mul }),
                                                );
                                            }
                                        }
                                        let qk = konst / c2;
                                        if qk > 0 {
                                            parts.push(self.insert_before(
                                                op_id,
                                                Op::Const(Constant::from_le_bytes(&qk.to_le_bytes(), dtype)),
                                            ));
                                        }
                                        let mut sum = parts[0];
                                        for &t in &parts[1..] {
                                            sum = self.insert_before(op_id, Op::Binary { x: sum, y: t, bop: BOp::Add });
                                        }
                                        let shift = amount - mbits;
                                        let sc = self.insert_before(
                                            op_id,
                                            Op::Const(Constant::from_le_bytes(&shift.to_le_bytes(), dtype)),
                                        );
                                        let result =
                                            self.insert_before(op_id, Op::Binary { x: sum, y: sc, bop: BOp::BitShiftRight });
                                        record(&mut remaps, op_id, result);
                                        handled = true;
                                        break;
                                    }
                                    if handled {
                                        break 'shift;
                                    }
                                }
                                break 'shift;
                            }
                            let qk = konst / c;
                            let rk = konst % c;
                            if qk > 0 {
                                quot_terms.push(
                                    self.insert_before(op_id, Op::Const(Constant::from_le_bytes(&qk.to_le_bytes(), dtype))),
                                );
                            }
                            if rk > 0 {
                                rem_terms.push(
                                    self.insert_before(op_id, Op::Const(Constant::from_le_bytes(&rk.to_le_bytes(), dtype))),
                                );
                            }
                            let rem_sum = if rem_terms.is_empty() {
                                self.insert_before(op_id, Op::Const(dtype.zero_constant()))
                            } else {
                                let mut sum = rem_terms[0];
                                for &t in &rem_terms[1..] {
                                    sum = self.insert_before(op_id, Op::Binary { x: sum, y: t, bop: BOp::Add });
                                }
                                sum
                            };
                            let shifted = self.insert_before(op_id, Op::Binary { x: rem_sum, y, bop });
                            let mut quot_sum = quot_terms[0];
                            for &t in &quot_terms[1..] {
                                quot_sum = self.insert_before(op_id, Op::Binary { x: quot_sum, y: t, bop: BOp::Add });
                            }
                            let result = self.insert_before(op_id, Op::Binary { x: shifted, y: quot_sum, bop: BOp::Add });
                            record(&mut remaps, op_id, result);
                        }
                    }
                    _ => {}
                }
            }
            op_id = next;
        }

        self.apply_remaps(&remaps);
    }
}

fn is_unsigned(dtype: DType) -> bool {
    matches!(dtype, DType::U8 | DType::U16 | DType::U32 | DType::U64)
}

fn dtype_max(dtype: DType) -> u64 {
    match dtype {
        DType::U8 => u64::from(u8::MAX),
        DType::U16 => u64::from(u16::MAX),
        DType::U32 => u64::from(u32::MAX),
        DType::U64 => u64::MAX,
        DType::I8 => i8::MAX as u64,
        DType::I16 => i16::MAX as u64,
        DType::I32 => i32::MAX as u64,
        DType::I64 => i64::MAX as u64,
        _ => u64::MAX,
    }
}

/// Statically evaluate a comparison / equality op `x <op> c` (or `c <op> x`)
/// when `x` has a conservative integer bound `(lb, ub)` and `c` is a
/// compile-time constant. Returns `Some(true)` / `Some(false)` when the bound
/// forces a single outcome, `None` when it cannot be decided from the bound
/// alone. `const_is_left` distinguishes `c <op> x` (`true`) from `x <op> c`
/// (`false`). See `compute_bounds` for the meaning of "conservative".
fn fold_cmp(bop: BOp, lb: Dim, ub: Dim, c: Dim, const_is_left: bool) -> Option<bool> {
    match bop {
        BOp::Cmpge => {
            if const_is_left {
                if c >= ub {
                    Some(true)
                } else if c < lb {
                    Some(false)
                } else {
                    None
                }
            } else if lb >= c {
                Some(true)
            } else if ub < c {
                Some(false)
            } else {
                None
            }
        }
        BOp::Cmpgt => {
            if const_is_left {
                if c > ub {
                    Some(true)
                } else if c <= lb {
                    Some(false)
                } else {
                    None
                }
            } else if lb > c {
                Some(true)
            } else if ub <= c {
                Some(false)
            } else {
                None
            }
        }
        BOp::Cmplt => {
            if const_is_left {
                if c < lb {
                    Some(true)
                } else if c >= ub {
                    Some(false)
                } else {
                    None
                }
            } else if ub < c {
                Some(true)
            } else if lb >= c {
                Some(false)
            } else {
                None
            }
        }
        BOp::Eq => {
            if lb == ub {
                Some(lb == c)
            } else if c < lb || c > ub {
                Some(false)
            } else {
                None
            }
        }
        BOp::NotEq => {
            if lb == ub {
                Some(lb != c)
            } else if c < lb || c > ub {
                Some(true)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Collect the additive terms of an `Add` chain and sum its *literal*
/// constants. `false` when a literal constant is not a dimension, so the
/// caller leaves the chain alone.
///
/// Only `Op::Const` nodes count: `resolve_const` also evaluates range
/// extents, and a thread index would then fold to the range's *length* — a
/// number, but not this thread's value.
/// A term as a coefficient times a multiset of factors: `6·n·h` is
/// `(6, [n, h])`. Constants fold into the coefficient, so a product of leaves
/// is one term and cancellation is multiset difference.
fn term_mul(a: (Dim, Vec<OpId>), b: (Dim, Vec<OpId>)) -> (Dim, Vec<OpId>) {
    let mut factors = a.1;
    factors.extend(b.1);
    factors.sort_unstable();
    (a.0.saturating_mul(b.0), factors)
}

/// `a / b` when the division is exact: every factor of `b` appears in `a` and
/// the coefficient divides. The remainder is a genuine sum, never dropped.
fn term_div(a: &(Dim, Vec<OpId>), b: &(Dim, Vec<OpId>)) -> Option<(Dim, Vec<OpId>)> {
    if b.0 == 0 || a.0 % b.0 != 0 {
        return None;
    }
    let mut rest = a.1.clone();
    for factor in &b.1 {
        let position = rest.binary_search(factor).ok()?;
        rest.remove(position);
    }
    Some((a.0 / b.0, rest))
}

/// `a * b` when one side is a resolved number: a product of two symbolic
/// bounds is not a linear form, so that case proves nothing.
fn lin_mul(a: &Lin, b: &Lin) -> Option<Lin> {
    if let Some(k) = a.as_const() {
        return Some(b.scale(k));
    }
    if let Some(k) = b.as_const() {
        return Some(a.scale(k));
    }
    None
}

/// `f` as a linear form. A factor is a single monomial, so at most one factor
/// op is expressible — a product of two dims is not a linear form, and a
/// comparison against it proves nothing.
fn term_form(f: &(Dim, Vec<OpId>)) -> Option<Lin> {
    match f.1.as_slice() {
        [] => Some(Lin::constant(f.0)),
        [factor] => Some(Lin::leaf(*factor).scale(f.0)),
        _ => None,
    }
}

/// Greatest common divisor of two dimensions.
fn dim_gcd(a: Dim, b: Dim) -> Dim {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Candidate factors of `divisor` for [`Kernel::fold_divmod_forms`], largest
/// first.
///
/// The numeric part is the divisor's coefficient or its gcd with a numerator
/// term's coefficient — the shared numeric content. It is a gcd search, not a
/// divisor enumeration: what peels is the content both sides carry (`256` in
/// `256·6·n` against `d + 256·(...)`), and a number that does not divide both
/// sides cannot be a factor at all.
///
/// The symbolic part is the divisor's whole factor set, the set minus one
/// factor, or the empty set: keep every extent, take one dim out, or take all
/// of them out (the numeric side is then all that is left).
fn factor_candidates(divisor: &(Dim, Vec<OpId>), terms: &[(Dim, Vec<OpId>)]) -> Vec<(Dim, Vec<OpId>)> {
    let mut coeffs = vec![divisor.0];
    for term in terms {
        let g = dim_gcd(divisor.0, term.0);
        if !coeffs.contains(&g) {
            coeffs.push(g);
        }
    }
    let mut subsets: Vec<Vec<OpId>> = vec![divisor.1.clone()];
    for i in 0..divisor.1.len() {
        let mut removed = divisor.1.clone();
        removed.remove(i);
        if !subsets.contains(&removed) {
            subsets.push(removed);
        }
    }
    if !divisor.1.is_empty() && !subsets.iter().any(Vec::is_empty) {
        subsets.push(Vec::new());
    }
    let mut candidates = Vec::new();
    for &coeff in &coeffs {
        for factors in &subsets {
            let f = (coeff, factors.clone());
            if f.0 <= 0 {
                continue;
            }
            candidates.push(f);
        }
    }
    // Largest first: the most extent taken out leaves the smallest residue and
    // the smallest divisor behind it.
    candidates.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()).then(b.0.cmp(&a.0)));
    candidates
}

impl Kernel {
    /// Fold `x / y` and `x % y` when `y` is a symbolic extent.
    ///
    /// The numerator is written as `f·K + r` with `f` a factor of the divisor
    /// and `0 <= r < f`, so with `D' = y / f`
    ///
    /// - `x / (f·D') = (x/f) / D' = K / D'`
    /// - `x % (f·D') = f·(K % D') + r`
    ///
    /// hold by construction. `K` is the sum of the terms that are exact
    /// multiples of `f`, `r` the rest plus the constant's remainder modulo `f`,
    /// and `0 <= r < f` is proved from the factor bounds ([`Kernel::form`]) —
    /// a residue that is not provably there proves nothing and the candidate is
    /// skipped. `f > 0` follows from `0 <= r < f`, so no separate proof exists
    /// or is needed.
    ///
    /// This is what folds an index-recovery chain without knowing any extent's
    /// value: the divisor keeps its dims and `256n - 1 < 256n` is decided by the
    /// constant one, and `0 <= d` because a dim is a length (`param_bounds`).
    ///
    /// With `f = y` the rule is the plain exact-multiple peel (`D' = 1`):
    /// `x % y` is the residue, `x / y` the sum of the quotient terms. With
    /// `0 <= x < y` the numerator never reaches one whole divisor at all,
    /// which is the half that peels the *inner* divisions of a chain.
    fn fold_divmod_forms(&mut self, op_id: OpId, x: OpId, y: OpId, bop: BOp, remaps: &mut Map<OpId, OpId>) -> bool {
        let Some(divisor) = self.form(y, FormMode::Exact) else {
            return false;
        };
        // A resolved divisor is the numeric rules' business (they also see
        // powers of two and the pattern arms); only a symbolic one lands here.
        if divisor.as_const().is_some() {
            return false;
        }
        // `0 <= x < y`: the numerator never reaches one whole divisor.
        if let (Some(lower), Some(upper)) = (self.form(x, FormMode::Lower), self.form(x, FormMode::Upper))
            && lower.ge_const(0)
            && upper.lt(&divisor)
        {
            let replacement = if bop == BOp::Mod {
                x
            } else {
                self.insert_before(op_id, Op::Const(Constant::idx(0)))
            };
            record(remaps, op_id, replacement);
            return true;
        }
        // The divisor's own form and terms are read once; every candidate
        // factor is a divisor of it.
        let divisor_term = self.term_of(y);
        if divisor_term.0 <= 0 {
            return false;
        }
        let mut term_ops = Vec::new();
        let mut konst = 0i64;
        if !flatten_add(self, x, &mut term_ops, &mut konst) {
            return false;
        }
        let terms: Vec<(Dim, Vec<OpId>)> = term_ops.iter().map(|&term| self.term_of(term)).collect();
        // Both identities are read as truncated integer arithmetic, so the
        // split needs a non-negative numerator: `f·K + r` is non-negative when
        // the constant is and every term is (a positive coefficient times
        // non-negative factors) — a coefficient is a count and a factor is a dim
        // or an index, both lengths. That is the same fact the residue range
        // rests on, checked once per numerator.
        let non_negative = konst >= 0
            && terms.iter().all(|(coeff, factors)| {
                *coeff > 0 && factors.iter().all(|factor| self.form(*factor, FormMode::Lower).is_some_and(|fl| fl.ge_const(0)))
            });
        if !non_negative {
            return false;
        }
        for f in factor_candidates(&divisor_term, &terms) {
            // `D' = y / f` must exist: the factor has to divide the divisor.
            let Some(d_prime) = term_div(&divisor_term, &f) else {
                continue;
            };
            // `f = 1` leaves the divisor unchanged and would fold the same op
            // again on every sweep.
            if d_prime == divisor_term {
                continue;
            }
            let Some((quotients, residue, resid_konst)) = self.split_by_factor(&terms, konst, &f) else {
                continue;
            };
            if quotients.is_empty() {
                continue;
            }
            let Some(f_form) = term_form(&f) else { continue };
            let residue_terms: Vec<(Dim, Vec<OpId>)> = residue.iter().map(|&i| terms[i].clone()).collect();
            let Some((lower, upper)) = self.terms_range(&residue_terms, resid_konst) else {
                continue;
            };
            if !(lower.ge_const(0) && upper.lt(&f_form)) {
                continue;
            }
            let residue_ops: Vec<OpId> = residue.iter().map(|&i| term_ops[i]).collect();
            let Some(k_expr) = self.sum_terms(op_id, &quotients, 0) else {
                continue;
            };
            let whole = d_prime.0 == 1 && d_prime.1.is_empty();
            let expr = if whole && bop == BOp::Div {
                // `D' = 1`: the divisor is the factor itself, x / y is K.
                k_expr
            } else if whole {
                match self.sum_ops(op_id, &residue_ops, resid_konst) {
                    Some(residue) => residue,
                    None => self.insert_before(op_id, Op::Const(Constant::idx(0))),
                }
            } else {
                let d_expr = self.product_expr(op_id, d_prime.0, &d_prime.1).unwrap();
                let inner = if bop == BOp::Div {
                    self.insert_before(op_id, Op::Binary { x: k_expr, y: d_expr, bop: BOp::Div })
                } else {
                    let inner = self.insert_before(op_id, Op::Binary { x: k_expr, y: d_expr, bop: BOp::Mod });
                    let f_expr = self.product_expr(op_id, f.0, &f.1).unwrap();
                    self.insert_before(op_id, Op::Binary { x: f_expr, y: inner, bop: BOp::Mul })
                };
                if bop == BOp::Div {
                    inner
                } else {
                    match self.sum_ops(op_id, &residue_ops, resid_konst) {
                        Some(residue) => self.insert_before(op_id, Op::Binary { x: inner, y: residue, bop: BOp::Add }),
                        None => inner,
                    }
                }
            };
            record(remaps, op_id, expr);
            return true;
        }
        false
    }

    /// Split the additive terms of a numerator by the factor `f`: the terms
    /// that are exact multiples of `f` as quotients, the indices of the rest as
    /// residue, and the constant's own remainder — its multiple of `f` joins the
    /// quotients when `f` is a plain number.
    ///
    /// The residue is returned as indices so the caller can keep using the
    /// *original* term ops: rebuilding a residue term's product would clone a
    /// subexpression the kernel already has (and change what later passes see).
    fn split_by_factor(
        &self,
        terms: &[(Dim, Vec<OpId>)],
        konst: Dim,
        f: &(Dim, Vec<OpId>),
    ) -> Option<SplitByFactor> {
        let mut quotients = Vec::new();
        let mut residue = Vec::new();
        for (i, term) in terms.iter().enumerate() {
            match term_div(term, f) {
                Some(quotient) => quotients.push(quotient),
                None => residue.push(i),
            }
        }
        let resid_konst = if f.1.is_empty() {
            if f.0 <= 0 {
                return None;
            }
            // `konst = (konst / f)·f + konst % f`: the multiple joins the
            // quotients, the remainder stays in the residue.
            if konst / f.0 != 0 {
                quotients.push((konst / f.0, Vec::new()));
            }
            konst % f.0
        } else {
            konst
        };
        Some((quotients, residue, resid_konst))
    }

    /// The range of a sum of terms plus a constant, from each term's factor
    /// bounds. `None` when a bound is not expressible as a linear form.
    fn terms_range(&self, terms: &[(Dim, Vec<OpId>)], konst: Dim) -> Option<(Lin, Lin)> {
        let mut lower = Lin::constant(konst);
        let mut upper = Lin::constant(konst);
        for (coeff, factors) in terms {
            let mut term_lower = Lin::constant(*coeff);
            let mut term_upper = Lin::constant(*coeff);
            for factor in factors {
                let fl = self.form(*factor, FormMode::Lower)?;
                let fu = self.form(*factor, FormMode::Upper)?;
                if !fl.ge_const(0) {
                    return None;
                }
                term_lower = lin_mul(&term_lower, &fl)?;
                term_upper = lin_mul(&term_upper, &fu)?;
            }
            lower = lower.add(&term_lower);
            upper = upper.add(&term_upper);
        }
        Some((lower, upper))
    }

    /// Build `Σ coeff·factors + konst` before `at`. `None` when there is
    /// nothing to build (no terms and no constant).
    fn sum_terms(&mut self, at: OpId, terms: &[(Dim, Vec<OpId>)], konst: Dim) -> Option<OpId> {
        let mut expr: Option<OpId> = None;
        for (coeff, factors) in terms {
            let term = self.product_expr(at, *coeff, factors)?;
            expr = Some(match expr {
                None => term,
                Some(previous) => self.insert_before(at, Op::Binary { x: previous, y: term, bop: BOp::Add }),
            });
        }
        self.add_konst(at, expr, konst)
    }

    /// Build the sum of the given term ops plus `konst` before `at`. `None`
    /// when there is nothing to build.
    fn sum_ops(&mut self, at: OpId, ops: &[OpId], konst: Dim) -> Option<OpId> {
        let mut expr: Option<OpId> = None;
        for &term in ops {
            expr = Some(match expr {
                None => term,
                Some(previous) => self.insert_before(at, Op::Binary { x: previous, y: term, bop: BOp::Add }),
            });
        }
        self.add_konst(at, expr, konst)
    }

    /// Append `+ konst` to `expr`, when there is a constant to add.
    fn add_konst(&mut self, at: OpId, expr: Option<OpId>, konst: Dim) -> Option<OpId> {
        if konst == 0 {
            return expr;
        }
        let k = self.insert_before(at, Op::Const(Constant::idx(konst)));
        Some(match expr {
            None => k,
            Some(previous) => self.insert_before(at, Op::Binary { x: previous, y: k, bop: BOp::Add }),
        })
    }

    /// `op` as a coefficient times a multiset of factors. Only products of
    /// constants and leaves are terms: a sum here is a sum, not a factor.
    fn term_of(&self, op: OpId) -> (Dim, Vec<OpId>) {
        match *self.at(op) {
            Op::Const(c) => (c.as_dim().unwrap_or(1), Vec::new()),
            Op::Cast { x, .. } | Op::Bitcast { x, .. } => self.term_of(x),
            Op::Binary { x, y, bop: BOp::Mul } => term_mul(self.term_of(x), self.term_of(y)),
            _ => (1, vec![op]),
        }
    }

    /// Build `coeff · f0 · f1 · ...` before `at`.
    fn product_expr(&mut self, at: OpId, coeff: Dim, factors: &[OpId]) -> Option<OpId> {
        let mut expr: Option<OpId> = None;
        for &factor in factors {
            expr = Some(match expr {
                None => factor,
                Some(previous) => self.insert_before(at, Op::Binary { x: previous, y: factor, bop: BOp::Mul }),
            });
        }
        let mut expr = match expr {
            Some(expr) => expr,
            None => self.insert_before(at, Op::Const(Constant::idx(1))),
        };
        if coeff != 1 {
            let c = self.insert_before(at, Op::Const(Constant::idx(coeff)));
            expr = self.insert_before(at, Op::Binary { x: c, y: expr, bop: BOp::Mul });
        }
        Some(expr)
    }
}

fn flatten_add(kernel: &Kernel, id: OpId, terms: &mut Vec<OpId>, konst: &mut i64) -> bool {
    if let Op::Binary { x, y, bop: BOp::Add } = kernel.at(id) {
        let (x, y) = (*x, *y);
        return flatten_add(kernel, x, terms, konst) && flatten_add(kernel, y, terms, konst);
    }
    match kernel.at(id) {
        Op::Const(c) => match c.as_dim() {
            Some(dim) => {
                *konst += dim;
                true
            }
            None => false,
        },
        _ => {
            terms.push(id);
            true
        }
    }
}

/// `konst << shift` as a constant of `dtype`, or `None` when it does not fit.
fn scaled_constant(konst: i64, shift: i64, dtype: DType) -> Option<Constant> {
    let v = konst.checked_shl(u32::try_from(shift).ok()?)?;
    match dtype {
        DType::I64 => Some(Constant::idx(v)),
        DType::U64 => Some(Constant::new(v as u64)),
        DType::I32 => i32::try_from(v).ok().map(Constant::new),
        DType::U32 => u32::try_from(v).ok().map(Constant::new),
        DType::I16 => i16::try_from(v).ok().map(Constant::new),
        DType::U16 => u16::try_from(v).ok().map(Constant::new),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Dev, MemScope};

    /// Build the cumsum-window mask kernel exactly as linearize produces it
    /// for the gather_f32_dtype one-hot reduce: thread index r47 (outer loop)
    /// and reduce index r81 (inner loop) are packed as `r47 + 4*r81`, split
    /// back into (row, col) via >>2 / %4, repacked as `col + 8*row`, then
    /// masked with `% 7 > 2`. Returns the kernel and the mask cmpgt op.
    fn make_mask_kernel() -> (Kernel, OpId) {
        let mut k = Kernel::new(Dev::Auto);

        let r72 = k.param(DType::I32);
        let r65 = k.param(DType::F32);
        let r41 = k.param_mut(DType::F32);

        let c0 = k.const_idx(0u32);
        let c1 = k.const_idx(1u32);
        let c2 = k.const_idx(2u32);
        let c3 = k.const_idx(3u32);
        let c4 = k.const_idx(4u32);
        let c7 = k.const_idx(7u32);

        let r37 = k.group_range(0, c4);

        // Outer loop r47 (0..4), inner loop r81 (0..4).
        let mut mask = OpId::NULL;
        k.loop_over(c4, |k, r47| {
            let r78 = k.storage(DType::I64, MemScope::Register, 1);
            let r77 = k.const_val(0i64);
            k.store(r78, r77, c0);
            k.loop_over(c4, |k, r81| {
                let r92 = k.bit_shift_left(r81, c2);
                let r93 = k.add(r47, r92);
                let r95 = k.bit_shift_right(r93, c2);
                let r96 = k.mod_(r93, c4);
                let _r98 = k.div(r96, c1);
                let r99 = k.mod_(r93, c1);
                let r104 = k.bit_shift_left(r95, c2);
                let r105 = k.add(r96, r104);
                let r106 = k.add(r99, r105);
                let r108 = k.bit_shift_right(r106, c2);
                let r109 = k.mod_(r106, c4);
                let r113 = k.bit_shift_left(r108, c3);
                let r114 = k.add(r109, r113);
                let r120 = k.mod_(r114, c7);
                let r129 = k.cmpgt(r120, c2);
                mask = r129;

                // Keep the mask alive via an accumulate that feeds a store.
                let r131 = k.cast(r129, DType::I64);
                let r85 = k.load(r78, c0);
                let r86 = k.add(r131, r85);
                k.store(r78, r86, c0);
            });

            let r14 = k.load(r78, c0);
            let r21 = k.cast(r14, DType::I32);
            let r23 = k.load(r72, r37);
            let r25 = k.equal(r23, r21);
            let r26 = k.cast(r25, DType::F32);
            let r27 = k.load(r65, r47);
            let r32 = k.mul(r26, r27);
            k.store(r41, r32, r37);
        });

        (k, mask)
    }

    /// Evaluate the mask (r129) for every (r47, r81) pair using the kernel's op
    /// graph. Returns a 4x4 truth table.
    fn eval_mask(k: &Kernel, mask: OpId) -> [[bool; 4]; 4] {
        use std::collections::HashMap;
        let mut table = [[false; 4]; 4];
        for outer in 0i64..4i64 {
            for inner in 0i64..4i64 {
                let mut vals: HashMap<usize, Dim> = HashMap::new();
                let mut op_id = k.head;
                let mut loop_idx = 0usize;
                while !op_id.is_null() {
                    let next = k.next_op(op_id);
                    let id = op_id.0 as usize;
                    match k.at(op_id) {
                        Op::Loop { .. } => {
                            vals.insert(id, if loop_idx == 0 { outer } else { inner });
                            loop_idx += 1;
                        }
                        Op::Const(c) => {
                            if let Some(v) = c.as_dim() {
                                vals.insert(id, v);
                            } else if let crate::dtype::Constant::Bool(v) = c {
                                vals.insert(id, *v as i64);
                            }
                        }
                        Op::Binary { x, y, bop } => {
                            if let (Some(&a), Some(&b)) = (vals.get(&(x.0 as usize)), vals.get(&(y.0 as usize))) {
                                let v = match bop {
                                    BOp::Add => a.wrapping_add(b),
                                    BOp::Sub => a.wrapping_sub(b),
                                    BOp::Mul => a.wrapping_mul(b),
                                    BOp::Div => a.wrapping_div(b),
                                    BOp::Mod => a.wrapping_rem(b),
                                    BOp::Cmpgt => (a > b) as i64,
                                    BOp::Cmplt => (a < b) as i64,
                                    BOp::Eq => (a == b) as i64,
                                    BOp::BitShiftLeft => a << b,
                                    BOp::BitShiftRight => a >> b,
                                    BOp::And => (a != 0 && b != 0) as i64,
                                    BOp::BitAnd => a & b,
                                    _ => continue,
                                };
                                vals.insert(id, v);
                            }
                        }
                        Op::Unary { x, uop } => {
                            if let Some(&a) = vals.get(&(x.0 as usize)) {
                                vals.insert(
                                    id,
                                    match uop {
                                        crate::kernel::UOp::BitNot => !a,
                                        crate::kernel::UOp::Not => (a == 0) as i64,
                                        _ => a,
                                    },
                                );
                            }
                        }
                        _ => {}
                    }
                    op_id = next;
                }
                table[outer as usize][inner as usize] = vals.get(&(mask.0 as usize)).copied().unwrap_or(0) != 0;
            }
        }
        table
    }

    fn expected_mask() -> [[bool; 4]; 4] {
        // mask = (r47 + 8*r81) % 7 > 2 == (r47 + r81) % 7 > 2 == (r47 + r81) > 2
        // since r47, r81 in 0..4 and r47+r81 <= 6 < 7.
        let mut t = [[false; 4]; 4];
        for (i, row) in t.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = i + j > 2;
            }
        }
        t
    }

    #[test]
    fn mask_survives_algebraic_simplification() {
        let (mut k, mask) = make_mask_kernel();
        let before = eval_mask(&k, mask);
        assert_eq!(before, expected_mask(), "mask must be correct before simplification");

        k.move_constants_to_beginning();
        k.algebraic_simplifications();

        let after = eval_mask(&k, mask);
        assert_eq!(after, expected_mask(), "mask must stay correct after algebraic_simplification");
    }

    /// The index-recovery chain a reshaped attention operand lowers to:
    /// `x = d·n + h·256n + j` split by `256n`, then its residue split by `n`.
    ///
    /// Every extent here is symbolic, so no numeric interval can decide
    /// anything; the folds come from the dims themselves — `256n - 1 < 256n`
    /// and `0 <= d·n` because a dimension is a length (`param_bounds`). The
    /// result is the direct index the grouped lowering would have produced:
    /// `x % 256n = d·n + j`, `x / 256n = h`, and then `d` and `j` out of the
    /// residue.
    #[test]
    fn recovery_chain_folds_symbolically() {
        let mut k = Kernel::new(Dev::Auto);
        let n = k.variable(crate::kernel::IDX_T);
        // A dimension: non-negative, no upper bound the kernel may rely on.
        k.set_param_bounds(n, (0, Dim::MAX));
        let out = k.param_mut(DType::I64);
        let c256 = k.const_idx(256);
        let c24 = k.const_idx(24);
        let zero = k.const_idx(0);
        let d = k.group_range(0, c256);
        let h = k.group_range(1, c24);
        let j = k.push_back(Op::Loop { len: n });
        let stride = k.push_back(Op::Binary { x: n, y: c256, bop: BOp::Mul });
        let hn = k.push_back(Op::Binary { x: h, y: stride, bop: BOp::Mul });
        let dn = k.push_back(Op::Binary { x: d, y: n, bop: BOp::Mul });
        let s1 = k.push_back(Op::Binary { x: hn, y: dn, bop: BOp::Add });
        let x = k.push_back(Op::Binary { x: s1, y: j, bop: BOp::Add });
        let divisor = k.push_back(Op::Binary { x: c256, y: n, bop: BOp::Mul });
        let m = k.push_back(Op::Binary { x, y: divisor, bop: BOp::Mod });
        let q = k.push_back(Op::Binary { x, y: divisor, bop: BOp::Div });
        let inner_m = k.push_back(Op::Binary { x: m, y: n, bop: BOp::Mod });
        let inner_q = k.push_back(Op::Binary { x: m, y: n, bop: BOp::Div });
        for src in [m, q, inner_m, inner_q] {
            k.push_back(Op::Store { dst: out, dst_idx: zero, src });
        }
        k.push_back(Op::EndLoop);
        k.algebraic_simplifications();

        let mut srcs = Vec::new();
        let mut op_id = k.head;
        while !op_id.is_null() {
            if let Op::Store { src, .. } = *k.at(op_id) {
                srcs.push(src);
            }
            op_id = k.next_op(op_id);
        }
        assert_eq!(srcs.len(), 4, "one store per folded value");
        for src in &srcs {
            assert!(
                !matches!(k.at(*src), Op::Binary { bop: BOp::Div | BOp::Mod, .. }),
                "the recovery chain must not survive as a division: got {:?}",
                k.at(*src)
            );
        }
        assert_eq!(srcs[1], h, "x / 256n is h");
        assert_eq!(srcs[2], j, "the residue modulo n is j");
        assert_eq!(srcs[3], d, "the residue divided by n is d");
    }

    /// The shape the decode kernel actually lowers to: the numerator shares a
    /// *stride* with a wider divisor (`x = d + 256·(h·n + j)` against
    /// `6·256·n`), so the factor that peels is `256` — not the divisor, and not
    /// a bound. `nest_by_factor` on a symbolic divisor.
    ///
    /// `x / (6·256n) = (h·n + j) / (6n)` and
    /// `x % (6·256n) = 256·((h·n + j) % 6n) + d`, and the quotient and residue
    /// fold again by the inner extent `n`. What must be left afterwards is a
    /// division by a *number*, never by a dim: that is what a recovery chain
    /// costs, one constant divide per level.
    #[test]
    fn stride_recovery_chain_folds_symbolically() {
        let mut k = Kernel::new(Dev::Auto);
        let n = k.variable(crate::kernel::IDX_T);
        k.set_param_bounds(n, (0, Dim::MAX));
        let out = k.param_mut(DType::I64);
        let c256 = k.const_idx(256);
        let c6 = k.const_idx(6);
        let c24 = k.const_idx(24);
        let zero = k.const_idx(0);
        let d = k.group_range(0, c256);
        let h = k.group_range(1, c24);
        let j = k.push_back(Op::Loop { len: n });
        let stride = k.push_back(Op::Binary { x: n, y: c256, bop: BOp::Mul });
        let hn = k.push_back(Op::Binary { x: h, y: stride, bop: BOp::Mul });
        let di = k.push_back(Op::Binary { x: c256, y: j, bop: BOp::Mul });
        let hi = k.push_back(Op::Binary { x: hn, y: di, bop: BOp::Add });
        // x = d + 256·(h·n + j)
        let x = k.push_back(Op::Binary { x: d, y: hi, bop: BOp::Add });
        // divisor = 6·256·n
        let c256n = k.push_back(Op::Binary { x: c256, y: n, bop: BOp::Mul });
        let divisor = k.push_back(Op::Binary { x: c6, y: c256n, bop: BOp::Mul });
        let q = k.push_back(Op::Binary { x, y: divisor, bop: BOp::Div });
        let m = k.push_back(Op::Binary { x, y: divisor, bop: BOp::Mod });
        // The two levels the kernel reads back: the quotient by 6, and the
        // residue split by the inner extent.
        let inner_q = k.push_back(Op::Binary { x: q, y: c6, bop: BOp::Div });
        let m256 = k.push_back(Op::Binary { x: m, y: c256, bop: BOp::Div });
        let inner_m = k.push_back(Op::Binary { x: m, y: c256n, bop: BOp::Mod });
        for src in [q, m, inner_q, m256, inner_m] {
            k.push_back(Op::Store { dst: out, dst_idx: zero, src });
        }
        k.push_back(Op::EndLoop);
        k.algebraic_simplifications();

        // No division or modulo by an extent may survive: every remaining one
        // must be by a resolved number (the compiler turns those into a
        // multiply-high).
        let mut op_id = k.head;
        while !op_id.is_null() {
            if let Op::Binary { y, bop: BOp::Div | BOp::Mod, .. } = *k.at(op_id) {
                assert!(
                    k.resolve_const(y).and_then(|c| c.as_dim()).is_some(),
                    "a symbolic divisor survived at {op_id:?}: {:?}",
                    k.at(op_id)
                );
            }
            op_id = k.next_op(op_id);
        }
        // The addressed values, in store order: the quotient, the reconstructed
        // modulo, the quotient of that quotient, the residue's 256-split gate
        // and its inner split. The modulo must be an `Add` (`256·(…) + d`) — a
        // remainder op cannot survive as itself.
        let mut srcs = Vec::new();
        let mut op_id = k.head;
        while !op_id.is_null() {
            if let Op::Store { src, .. } = *k.at(op_id) {
                srcs.push(src);
            }
            op_id = k.next_op(op_id);
        }
        assert_eq!(srcs.len(), 5, "one store per folded value");
        assert!(
            matches!(k.at(srcs[1]), Op::Binary { bop: BOp::Add, .. }),
            "x % (6·256n) is reconstructed, got {:?}",
            k.at(srcs[1])
        );
    }
}
