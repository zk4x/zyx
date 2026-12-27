// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Online softmax rewrite for kernel loops.
//!
//! Matches the max pass followed by the accumulation pass that both the
//! standalone fused softmax kernel and the fused attention kernel emit. The
//! max loop computes `m = max(m, x)` and the next loop recomputes `x`,
//! accumulates `exp2((x - m) * c)` into a sum, and (for attention) accumulates
//! `p * v` into an output accumulator.
//!
//! The rewrite drops the separate max loop and turns the accumulation loop
//! into an online softmax pass: each iteration computes the new maximum,
//! rescales the running sum and output accumulator, and adds the new term.
//! The standalone softmax normalization loop then reads the final maximum and
//! sum as before. The rewrite is driven by [`Pat`] matches on the max/sum/exp
//! expressions; the loop and storage validation keeps it symbolic and
//! device-generic.

use super::autotune::Optimization;
use crate::{
    DType, Map, Set,
    dtype::Constant,
    kernel::{BOp, Kernel, MemScope, Op, OpId, Pat, UOp},
};

/// One online softmax rewrite site.
#[derive(Debug, Clone)]
struct OnlineSoftmaxMatch {
    /// Max-pass loop span to remove.
    max_loop: OpId,
    max_end: OpId,
    /// Accumulation loop span rewritten in place.
    acc_loop: OpId,
    acc_end: OpId,
    max_acc: OpId,
    max_init: OpId,
    maxv: OpId,
    maxv_idx: OpId,
    diff: OpId,
    score: OpId,
    log2e: OpId,
    sum_add: OpId,
    sum_prev: OpId,
    out: Option<OutUpdate>,
}

/// Optional output-accumulator update in an attention accumulation loop.
#[derive(Debug, Clone, Copy)]
struct OutUpdate {
    add: OpId,
    prev: OpId,
}

/// One candidate config of the online softmax rewrite.
#[derive(Debug, Clone, Copy)]
struct OnlineConfig {
    match_idx: usize,
}

/// The online softmax optimization.
#[derive(Debug)]
pub struct OnlineSoftmax {
    matches: Vec<OnlineSoftmaxMatch>,
    configs: Vec<OnlineConfig>,
}

#[derive(Debug, Clone, Copy)]
struct LoopSpan {
    header: OpId,
    end: OpId,
    len: OpId,
}

#[derive(Debug, Clone, Copy)]
struct MaxSite {
    max_acc: OpId,
    max_init: OpId,
    score: OpId,
}

#[derive(Debug, Clone, Copy)]
struct AccumSite {
    sum_acc: OpId,
    sum_add: OpId,
    sum_prev: OpId,
    diff: OpId,
    score: OpId,
    maxv: OpId,
    maxv_idx: OpId,
    log2e: OpId,
    out: Option<(OpId, OutUpdate, OpId)>,
}

fn is_reg_f32_scalar(kernel: &Kernel, id: OpId) -> bool {
    matches!(
        kernel.at(id),
        Op::Storage { dtype: DType::F32, scope: MemScope::Register, len, .. } if *len == 1
    )
}

fn is_zero(kernel: &Kernel, id: OpId) -> bool {
    kernel.resolve_const(id).and_then(Constant::as_dim) == Some(0)
}

fn is_load_from(kernel: &Kernel, id: OpId, storage: OpId) -> Option<OpId> {
    match kernel.at(id) {
        Op::Load { src, src_idx } if *src == storage => Some(*src_idx),
        _ => None,
    }
}

fn is_const_neg_inf(kernel: &Kernel, id: OpId) -> bool {
    kernel.resolve_const(id).and_then(Constant::as_float).is_some_and(|v| v.is_infinite() && v.is_sign_negative())
}

fn is_const_zero(kernel: &Kernel, id: OpId) -> bool {
    kernel.resolve_const(id).and_then(Constant::as_float).is_some_and(|v| v == 0.0)
}

fn depends_on(kernel: &Kernel, id: OpId, target: OpId) -> bool {
    let mut stack = vec![id];
    let mut seen = Set::default();
    while let Some(cur) = stack.pop() {
        if cur.is_null() || cur == target {
            return cur == target;
        }
        if !seen.insert(cur) {
            continue;
        }
        for p in kernel.at(cur).parameters() {
            if !p.is_null() {
                stack.push(p);
            }
        }
    }
    false
}

/// Structural expression equality with loop variables renamed by `loop_map`.
/// It is used to confirm the max pass and accumulation pass compute the same
/// score (up to the outer loop variable and shared storage loads).
fn expr_eq(kernel: &Kernel, a: OpId, b: OpId, loop_map: &Map<OpId, OpId>) -> bool {
    if a == b {
        return true;
    }
    if let Some(&mapped) = loop_map.get(&a)
        && mapped == b
    {
        return true;
    }
    if let Some(&mapped) = loop_map.get(&b)
        && mapped == a
    {
        return true;
    }
    match (kernel.at(a), kernel.at(b)) {
        (Op::Const(ca), Op::Const(cb)) => ca == cb,
        (Op::Cast { x: x1, dtype: d1 }, Op::Cast { x: x2, dtype: d2 }) => d1 == d2 && expr_eq(kernel, *x1, *x2, loop_map),
        (Op::Bitcast { x: x1, dtype: d1 }, Op::Bitcast { x: x2, dtype: d2 }) => d1 == d2 && expr_eq(kernel, *x1, *x2, loop_map),
        (Op::Unary { x: x1, uop: u1 }, Op::Unary { x: x2, uop: u2 }) => u1 == u2 && expr_eq(kernel, *x1, *x2, loop_map),
        (Op::Binary { x: x1, y: y1, bop: b1 }, Op::Binary { x: x2, y: y2, bop: b2 }) => {
            if b1 != b2 {
                return false;
            }
            if expr_eq(kernel, *x1, *x2, loop_map) && expr_eq(kernel, *y1, *y2, loop_map) {
                return true;
            }
            b1.is_commutative() && expr_eq(kernel, *x1, *y2, loop_map) && expr_eq(kernel, *y1, *x2, loop_map)
        }
        (Op::Select { cond: c1, if_true: t1, if_false: f1 }, Op::Select { cond: c2, if_true: t2, if_false: f2 }) => {
            expr_eq(kernel, *c1, *c2, loop_map) && expr_eq(kernel, *t1, *t2, loop_map) && expr_eq(kernel, *f1, *f2, loop_map)
        }
        (Op::Load { src: s1, src_idx: i1 }, Op::Load { src: s2, src_idx: i2 }) => s1 == s2 && expr_eq(kernel, *i1, *i2, loop_map),
        (Op::Index { vec: v1, idx: k1 }, Op::Index { vec: v2, idx: k2 }) => k1 == k2 && expr_eq(kernel, *v1, *v2, loop_map),
        (Op::Stack { ops: a1 }, Op::Stack { ops: a2 }) => {
            a1.len() == a2.len() && a1.iter().zip(a2.iter()).all(|(&x, &y)| expr_eq(kernel, x, y, loop_map))
        }
        _ => false,
    }
}

fn top_loops(kernel: &Kernel) -> Option<Vec<LoopSpan>> {
    let mut stack: Vec<(OpId, OpId)> = Vec::new();
    let mut spans = Vec::new();
    let mut id = kernel.head;
    while !id.is_null() {
        match kernel.at(id) {
            Op::Loop { len } => stack.push((id, *len)),
            Op::EndLoop => {
                let (header, len) = stack.pop()?;
                if stack.is_empty() {
                    spans.push(LoopSpan { header, end: id, len });
                }
            }
            _ => {}
        }
        id = kernel.next_op(id);
    }
    if stack.is_empty() { Some(spans) } else { None }
}

fn loop_body(kernel: &Kernel, span: LoopSpan) -> Option<Vec<(OpId, usize)>> {
    let mut body = Vec::new();
    let mut depth = 0usize;
    let mut id = kernel.next_op(span.header);
    while !id.is_null() && id != span.end {
        match kernel.at(id) {
            Op::Loop { .. } => depth += 1,
            Op::EndLoop => depth = depth.checked_sub(1)?,
            _ => body.push((id, depth)),
        }
        id = kernel.next_op(id);
    }
    if id != span.end || depth != 0 {
        return None;
    }
    Some(body)
}

fn loop_ops(kernel: &Kernel, span: LoopSpan) -> Option<Vec<OpId>> {
    let mut ops = Vec::new();
    let mut id = span.header;
    loop {
        ops.push(id);
        if id == span.end {
            break;
        }
        id = kernel.next_op(id);
        if id.is_null() {
            return None;
        }
    }
    Some(ops)
}

fn external_uses(kernel: &Kernel, removed: &Set<OpId>) -> bool {
    let mut id = kernel.head;
    while !id.is_null() {
        if !removed.contains(&id) && kernel.at(id).parameters().any(|p| !p.is_null() && removed.contains(&p)) {
            return true;
        }
        id = kernel.next_op(id);
    }
    false
}

fn match_max_loop(kernel: &Kernel, span: LoopSpan, body: &[(OpId, usize)]) -> Option<MaxSite> {
    let mut site: Option<(OpId, OpId, OpId, OpId)> = None;
    for &(id, depth) in body {
        if depth != 0 {
            continue;
        }
        let Op::Store { dst, dst_idx, src } = kernel.at(id) else {
            continue;
        };
        if !is_reg_f32_scalar(kernel, *dst) || !is_zero(kernel, *dst_idx) {
            continue;
        }
        let Op::Binary { bop: BOp::Max, x, y } = kernel.at(*src) else {
            continue;
        };
        let old_load = if is_load_from(kernel, *x, *dst).is_some_and(|idx| is_zero(kernel, idx)) {
            *x
        } else if is_load_from(kernel, *y, *dst).is_some_and(|idx| is_zero(kernel, idx)) {
            *y
        } else {
            continue;
        };
        let score = if old_load == *x { *y } else { *x };
        if site.replace((*dst, id, score, old_load)).is_some() {
            return None;
        }
    }
    let (max_acc, _max_store, score, _old_load) = site?;

    // Require exactly one -inf initialization before the max loop.
    let mut init = None;
    let mut id = kernel.head;
    while !id.is_null() && id != span.header {
        if let Op::Store { dst, src, .. } = kernel.at(id)
            && *dst == max_acc
            && is_const_neg_inf(kernel, *src)
            && init.replace(id).is_some()
        {
            return None;
        }
        id = kernel.next_op(id);
    }
    let max_init = init?;
    Some(MaxSite { max_acc, max_init, score })
}

fn parse_sum_store(
    kernel: &Kernel,
    store_id: OpId,
    max_acc: OpId,
    max_score: OpId,
    loop_map: &Map<OpId, OpId>,
    order: &Map<OpId, usize>,
    max_loop_end: OpId,
    acc_loop: OpId,
) -> Option<AccumSite> {
    let Op::Store { dst: sum_acc, dst_idx, src } = kernel.at(store_id) else {
        return None;
    };
    if !is_reg_f32_scalar(kernel, *sum_acc) || *sum_acc == max_acc || !is_zero(kernel, *dst_idx) {
        return None;
    }
    let Op::Binary { bop: BOp::Add, x, y } = kernel.at(*src) else {
        return None;
    };
    let (sum_prev, e_cand) = if let Some(idx) = is_load_from(kernel, *x, *sum_acc) {
        if !is_zero(kernel, idx) {
            return None;
        }
        (*x, *y)
    } else if let Some(idx) = is_load_from(kernel, *y, *sum_acc) {
        if !is_zero(kernel, idx) {
            return None;
        }
        (*y, *x)
    } else {
        return None;
    };

    // e = exp2((score - maxv) * log2e)
    let exp_pat = Pat::all([
        Pat::bind('e'),
        Pat::unary(
            Pat::binary(
                BOp::Mul,
                Pat::all([Pat::bind('d'), Pat::binary(BOp::Sub, Pat::bind('s'), Pat::bind('m'))]),
                Pat::bind('c'),
            ),
            UOp::Exp2,
        ),
    ]);
    let m = kernel.match_pat(e_cand, &exp_pat)?;
    if m.op('e') != e_cand {
        return None;
    }
    let diff = m.op('d');
    let score = m.op('s');
    let maxv = m.op('m');
    let log2e = m.op('c');
    let maxv_idx = match kernel.at(maxv) {
        Op::Load { src, src_idx } if *src == max_acc && is_zero(kernel, *src_idx) => *src_idx,
        _ => return None,
    };
    if !expr_eq(kernel, score, max_score, loop_map) {
        return None;
    }

    // maxv must be loaded after the max loop and before the accumulation loop.
    let maxv_pos = *order.get(&maxv)?;
    let max_end_pos = *order.get(&max_loop_end)?;
    let acc_pos = *order.get(&acc_loop)?;
    if !(max_end_pos < maxv_pos && maxv_pos < acc_pos) {
        return None;
    }

    // The only use of maxv inside the accumulation loop is the diff op.
    let acc_end = loop_end_for(kernel, acc_loop)?;
    for (&op_id, &pos) in order.iter() {
        if op_id == maxv || !kernel.at(op_id).parameters().any(|p| p == maxv) {
            continue;
        }
        if op_id == diff {
            continue;
        }
        if pos < *order.get(&acc_end)? {
            return None;
        }
    }

    Some(AccumSite { sum_acc: *sum_acc, sum_add: *src, sum_prev, diff, score, maxv, maxv_idx, log2e, out: None })
}

fn loop_end_for(kernel: &Kernel, header: OpId) -> Option<OpId> {
    let mut depth = 0usize;
    let mut id = kernel.next_op(header);
    while !id.is_null() {
        match kernel.at(id) {
            Op::Loop { .. } => depth += 1,
            Op::EndLoop => {
                if depth == 0 {
                    return Some(id);
                }
                depth -= 1;
            }
            _ => {}
        }
        id = kernel.next_op(id);
    }
    None
}

fn match_acc_loop(
    kernel: &Kernel,
    acc_span: LoopSpan,
    body: &[(OpId, usize)],
    max_span: LoopSpan,
    max: MaxSite,
    order: &Map<OpId, usize>,
) -> Option<AccumSite> {
    let mut loop_map: Map<OpId, OpId> = Map::default();
    loop_map.insert(max_span.header, acc_span.header);

    let mut sum_site = None;
    for &(id, depth) in body {
        if depth != 0 {
            continue;
        }
        let Op::Store { .. } = kernel.at(id) else {
            continue;
        };
        if let Some(site) = parse_sum_store(kernel, id, max.max_acc, max.score, &loop_map, order, max_span.end, acc_span.header) {
            if sum_site.replace(site).is_some() {
                return None;
            }
        }
    }
    let mut acc = sum_site?;

    // Optional attention output accumulator: out += prod where prod depends on e.
    let mut out_site = None;
    for &(id, depth) in body {
        if depth != 0 {
            continue;
        }
        let Op::Store { dst, dst_idx, src } = kernel.at(id) else {
            continue;
        };
        if !is_reg_f32_scalar(kernel, *dst) || *dst == max.max_acc || *dst == acc.sum_acc || !is_zero(kernel, *dst_idx) {
            continue;
        }
        let Op::Binary { bop: BOp::Add, x, y } = kernel.at(*src) else {
            continue;
        };
        let (prev, prod) = if let Some(idx) = is_load_from(kernel, *x, *dst) {
            if !is_zero(kernel, idx) {
                continue;
            }
            (*x, *y)
        } else if let Some(idx) = is_load_from(kernel, *y, *dst) {
            if !is_zero(kernel, idx) {
                continue;
            }
            (*y, *x)
        } else {
            continue;
        };
        // The exp result is the y operand of the sum add; find it from sum_add.
        let e_id = match kernel.at(acc.sum_add) {
            Op::Binary { x, y, .. } => {
                if *x == acc.sum_prev {
                    *y
                } else if *y == acc.sum_prev {
                    *x
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        if !depends_on(kernel, prod, e_id) {
            return None;
        }
        if out_site.replace((*dst, OutUpdate { add: *src, prev }, prod)).is_some() {
            return None;
        }
    }
    acc.out = out_site;

    // Any register accumulator written in this loop and read after it must be
    // the handled output accumulator; otherwise the rewrite would leave it
    // unscaled.
    let acc_end = loop_end_for(kernel, acc_span.header)?;
    let acc_end_pos = *order.get(&acc_end)?;
    let mut other_stores: Set<OpId> = Set::default();
    for &(id, depth) in body {
        if depth != 0 {
            continue;
        }
        if let Op::Store { dst, .. } = kernel.at(id)
            && matches!(kernel.at(*dst), Op::Storage { scope: MemScope::Register, .. })
            && *dst != max.max_acc
            && *dst != acc.sum_acc
        {
            other_stores.insert(*dst);
        }
    }
    for (&op_id, &pos) in order.iter() {
        if pos <= acc_end_pos {
            continue;
        }
        if let Op::Load { src, .. } = kernel.at(op_id)
            && other_stores.contains(src)
            && acc.out.map(|(out_acc, _, _)| out_acc) != Some(*src)
        {
            return None;
        }
    }

    // Validate zero initialization of sum and out accumulators before the loop.
    let max_end_pos = *order.get(&max_span.end)?;
    let acc_pos = *order.get(&acc_span.header)?;
    let mut sum_init = false;
    for (&op_id, &pos) in order.iter() {
        if !(max_end_pos..acc_pos).contains(&pos) {
            continue;
        }
        if let Op::Store { dst, src, .. } = kernel.at(op_id) {
            if *dst == acc.sum_acc {
                if !is_const_zero(kernel, *src) || sum_init {
                    return None;
                }
                sum_init = true;
            }
            if let Some((out_acc, _, _)) = acc.out
                && *dst == out_acc
            {
                if !is_const_zero(kernel, *src) {
                    return None;
                }
            }
        }
    }
    if !sum_init {
        return None;
    }
    if let Some((out_acc, _, _)) = acc.out {
        let mut out_init = false;
        for (&op_id, &pos) in order.iter() {
            if !(max_end_pos..acc_pos).contains(&pos) {
                continue;
            }
            if let Op::Store { dst, .. } = kernel.at(op_id)
                && *dst == out_acc
            {
                if out_init {
                    return None;
                }
                out_init = true;
            }
        }
        if !out_init {
            return None;
        }
    }
    Some(acc)
}

fn match_site(kernel: &Kernel, spans: &[LoopSpan], i: usize) -> Option<OnlineSoftmaxMatch> {
    let max_span = spans[i];
    let acc_span = spans[i + 1];
    if max_span.len != acc_span.len {
        return None;
    }
    let max_body = loop_body(kernel, max_span)?;
    let acc_body = loop_body(kernel, acc_span)?;

    let mut order: Map<OpId, usize> = Map::default();
    let mut pos = 0usize;
    let mut id = kernel.head;
    while !id.is_null() {
        order.insert(id, pos);
        pos += 1;
        id = kernel.next_op(id);
    }

    let max = match_max_loop(kernel, max_span, &max_body)?;
    let acc = match_acc_loop(kernel, acc_span, &acc_body, max_span, max, &order)?;

    let max_ops = loop_ops(kernel, max_span)?;
    let removed: Set<OpId> = max_ops.iter().copied().collect();
    if external_uses(kernel, &removed) {
        return None;
    }

    Some(OnlineSoftmaxMatch {
        max_loop: max_span.header,
        max_end: max_span.end,
        acc_loop: acc_span.header,
        acc_end: acc_span.end,
        max_acc: max.max_acc,
        max_init: max.max_init,
        maxv: acc.maxv,
        maxv_idx: acc.maxv_idx,
        diff: acc.diff,
        score: acc.score,
        log2e: acc.log2e,
        sum_add: acc.sum_add,
        sum_prev: acc.sum_prev,
        out: acc.out.map(|(_, out, _)| out),
    })
}

impl Optimization for OnlineSoftmax {
    fn nconfigs(&self) -> u64 {
        self.configs.len() as u64
    }

    fn apply(&self, kernel: &mut Kernel, config: u64) {
        let Some(cfg) = self.configs.get(config as usize) else {
            return;
        };
        kernel.rewrite_online_softmax(&self.matches[cfg.match_idx]);
    }
}

impl Kernel {
    /// Make the online softmax optimization.
    pub fn opt_online_softmax(&self) -> Box<dyn Optimization> {
        let mut matches = Vec::new();
        if let Some(spans) = top_loops(self) {
            let mut i = 0usize;
            while i + 1 < spans.len() {
                if let Some(m) = match_site(self, &spans, i) {
                    matches.push(m);
                    i += 2;
                } else {
                    i += 1;
                }
            }
        }
        let configs = (0..matches.len()).map(|match_idx| OnlineConfig { match_idx }).collect();
        Box::new(OnlineSoftmax { matches, configs })
    }

    fn rewrite_online_softmax(&mut self, m: &OnlineSoftmaxMatch) {
        // Guard against a stale match if the state changed.
        if !matches!(self.at(m.max_loop), Op::Loop { .. })
            || !matches!(self.at(m.acc_loop), Op::Loop { .. })
            || !matches!(self.at(m.diff), Op::Binary { bop: BOp::Sub, .. })
        {
            return;
        }

        // Replace the -inf sentinel with the finite minimum so processing a
        // leading -inf score does not compute -inf - -inf = NaN.
        let min_c = self.insert_before(m.max_init, Op::Const(Constant::new(f32::MIN)));
        if let Op::Store { src, .. } = &mut self.ops[m.max_init].op {
            *src = min_c;
        }

        // The standalone softmax normalization loop reads the final maximum
        // after the accumulation loop.
        self.move_op_after(m.maxv, m.acc_end);

        // Online max/scale before the existing (score - max) subtraction.
        let old_m = self.insert_before(m.diff, Op::Load { src: m.max_acc, src_idx: m.maxv_idx });
        let new_m = self.insert_before(m.diff, Op::Binary { x: old_m, y: m.score, bop: BOp::Max });
        self.insert_before(m.diff, Op::Store { dst: m.max_acc, dst_idx: m.maxv_idx, src: new_m });
        let diff_m = self.insert_before(m.diff, Op::Binary { x: old_m, y: new_m, bop: BOp::Sub });
        let scaled_m = self.insert_before(m.diff, Op::Binary { x: diff_m, y: m.log2e, bop: BOp::Mul });
        let scale = self.insert_before(m.diff, Op::Unary { x: scaled_m, uop: UOp::Exp2 });

        match &mut self.ops[m.diff].op {
            Op::Binary { x, y, bop: BOp::Sub } => {
                if *y == m.maxv {
                    *y = new_m;
                } else if *x == m.maxv {
                    *x = new_m;
                } else {
                    return;
                }
            }
            _ => return,
        }

        // Rescale the running sum before adding the new exponential.
        let scaled_sum = self.insert_before(m.sum_add, Op::Binary { x: m.sum_prev, y: scale, bop: BOp::Mul });
        match &mut self.ops[m.sum_add].op {
            Op::Binary { x, y, bop: BOp::Add } => {
                if *x == m.sum_prev {
                    *x = scaled_sum;
                } else if *y == m.sum_prev {
                    *y = scaled_sum;
                } else {
                    return;
                }
            }
            _ => return,
        }

        // Attention output accumulator is rescaled the same way.
        if let Some(out) = &m.out {
            let scaled_out = self.insert_before(out.add, Op::Binary { x: out.prev, y: scale, bop: BOp::Mul });
            match &mut self.ops[out.add].op {
                Op::Binary { x, y, bop: BOp::Add } => {
                    if *x == out.prev {
                        *x = scaled_out;
                    } else if *y == out.prev {
                        *y = scaled_out;
                    } else {
                        return;
                    }
                }
                _ => return,
            }
        }

        // Drop the separate max loop (header through EndLoop inclusive).
        let mut remove = Vec::new();
        let mut id = m.max_loop;
        loop {
            remove.push(id);
            if id == m.max_end {
                break;
            }
            id = self.next_op(id);
            if id.is_null() {
                return;
            }
        }
        for id in remove {
            self.remove_op(id);
        }
        self.verify();
    }
}
