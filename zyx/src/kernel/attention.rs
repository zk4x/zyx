// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Attention block-reduction rewrite.
//!
//! Matches the hand-written scalar fused attention seed (`group_range` over
//! `(rows, d)`) both before online softmax (two outer loops over the key/cache
//! length, each with an inner loop over the head dimension reducing into one
//! register accumulator) and after online softmax (one online outer loop with
//! one inner QK-dot loop and coupled `max`/`sum`/`out` state). Both forms are
//! rewritten so one work group owns a row and a warp of 32 output `d` lanes,
//! with `kv` work items across the key loop. All 32 lanes of a warp share a
//! key: the QK dot is a per-lane partial over strided `d` chunks, reduced
//! across the warp with a butterfly `ShflXor` chain. Each warp lane then
//! accumulates `p * v` for its own output `d`; the partial `(max, sum, out)`
//! states of the `kv` lanes merge through shared memory after the key loop.
//!
//! The rewrite keeps symbolic dimensions: the `d` tile count is
//! `ceil(d_dim / 32)` and tail lanes are guarded/clamped. It also keeps the
//! key-loop split generic by looping over trips and guarding the body.

use super::autotune::Optimization;
use crate::{
    DType, Set,
    dtype::Constant,
    kernel::{BOp, GPUOp, Kernel, MemScope, Op, OpId, RangeKind},
    shape::Dim,
};

/// One candidate config of the attention rewrite.
#[derive(Debug, Clone, Copy)]
struct AttentionConfig {
    match_idx: usize,
    tile: u32,
    tree_branch: u32,
}

/// Matched scalar fused-attention sites.
#[derive(Debug, Clone)]
struct AttentionMatch {
    /// Old `group_range(1, d_dim)` node, rewritten in place to the tiled
    /// output coordinate `tile_group * tile + lane`.
    d_range: OpId,
    /// The head dimension length expression.
    d_dim: OpId,
    /// The inner dot loop(s): two before online softmax, one after it.
    dots: [DotSite; 2],
}

#[derive(Debug, Clone, Copy)]
struct DotSite {
    loop_id: OpId,
    end_loop: OpId,
    dot_acc: OpId,
    final_load: OpId,
}

/// The attention block-reduction optimization.
#[derive(Debug)]
pub struct AttentionReduce {
    matches: Vec<AttentionMatch>,
    configs: Vec<AttentionConfig>,
}

fn depends_on(kernel: &Kernel, id: OpId, target: OpId) -> bool {
    let mut stack = vec![id];
    let mut seen = Set::default();
    while let Some(cur) = stack.pop() {
        if cur.is_null() {
            continue;
        }
        if cur == target {
            return true;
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

fn collect_between(kernel: &Kernel, start_exclusive: OpId, end_exclusive: OpId) -> Vec<OpId> {
    let mut ids = Vec::new();
    let mut id = kernel.next_op(start_exclusive);
    while !id.is_null() && id != end_exclusive {
        ids.push(id);
        id = kernel.next_op(id);
    }
    ids
}

fn match_attention(kernel: &Kernel) -> Option<AttentionMatch> {
    // This rewrite introduces a local axis, local storage and barriers; only
    // fire on a clean scalar seed.
    let mut has_row_group = false;
    let mut regs_len1 = 0usize;
    let mut has_exp2 = false;
    for op in kernel.ops_in_order() {
        match op {
            Op::Barrier
            | Op::Unroll { .. }
            | Op::Storage { scope: MemScope::Local, .. }
            | Op::Range { kind: RangeKind::Local(_), .. } => return None,
            Op::Range { axis: 0, kind: RangeKind::Group(_), .. } => has_row_group = true,
            Op::Storage { scope: MemScope::Register, len, .. } if *len == 1 => regs_len1 += 1,
            Op::Unary { uop: crate::kernel::UOp::Exp2, .. } => has_exp2 = true,
            _ => {}
        }
    }
    if !has_row_group || !has_exp2 || regs_len1 < 4 {
        return None;
    }

    // Find the unique axis-1 group range and its d_dim length op.
    let mut d_group = None;
    for (id, node) in kernel.ops.iter() {
        if let Op::Range { axis: 1, kind: RangeKind::Group(len) } = node.op {
            if d_group.replace((id, len)).is_some() {
                return None;
            }
        }
    }
    let (d_range, d_dim) = d_group?;

    // Walk loops, pairing Loop/EndLoop, and find the two depth-1 inner loops
    // whose length is d_dim inside two outer loops with the same length.
    let mut stack: Vec<(OpId, OpId)> = Vec::new();
    let mut dot_loops: Vec<(OpId, OpId, OpId)> = Vec::new(); // loop, end, parent
    let mut id = kernel.head;
    while !id.is_null() {
        match kernel.at(id) {
            Op::Loop { len } => stack.push((id, *len)),
            Op::EndLoop => {
                let (loop_id, len) = stack.pop()?;
                if len == d_dim {
                    if stack.len() != 1 {
                        return None;
                    }
                    dot_loops.push((loop_id, id, stack[0].0));
                }
            }
            _ => {}
        }
        id = kernel.next_op(id);
    }
    if !stack.is_empty() {
        return None;
    }
    if dot_loops.len() != 1 && dot_loops.len() != 2 {
        return None;
    }
    if dot_loops.len() == 2 {
        let parent1 = dot_loops[0].2;
        let parent2 = dot_loops[1].2;
        if parent1 == parent2 {
            return None;
        }
        let t1 = match kernel.at(parent1) {
            Op::Loop { len } => *len,
            _ => return None,
        };
        let t2 = match kernel.at(parent2) {
            Op::Loop { len } => *len,
            _ => return None,
        };
        if t1 != t2 {
            return None;
        }
    }

    let mut sites = Vec::with_capacity(2);
    for &(loop_id, end_loop, _parent) in &dot_loops {
        let body = collect_between(kernel, loop_id, end_loop);
        if body.iter().any(|&id| matches!(kernel.at(id), Op::Loop { .. } | Op::EndLoop)) {
            return None;
        }
        let mut acc = None;
        for &id in &body {
            if let Op::Store { dst, .. } = kernel.at(id) {
                if let Op::Storage { scope: MemScope::Register, len, .. } = kernel.at(*dst) {
                    if *len == 1 {
                        if acc.is_some_and(|a| a != *dst) {
                            return None;
                        }
                        acc = Some(*dst);
                    }
                }
            }
        }
        let dot_acc = acc?;
        if !body.iter().any(|&id| matches!(kernel.at(id), Op::Load { src, .. } if *src == dot_acc)) {
            return None;
        }
        let mut final_load = None;
        let mut cur = kernel.next_op(end_loop);
        while !cur.is_null() {
            match kernel.at(cur) {
                Op::EndLoop => break,
                Op::Load { src, .. } if *src == dot_acc => {
                    final_load = Some(cur);
                    break;
                }
                _ => {}
            }
            cur = kernel.next_op(cur);
        }
        let final_load = final_load?;
        sites.push(DotSite { loop_id, end_loop, dot_acc, final_load });
    }
    if sites.len() == 2 && sites[0].dot_acc != sites[1].dot_acc {
        return None;
    }
    let null_dot = DotSite { loop_id: OpId::NULL, end_loop: OpId::NULL, dot_acc: OpId::NULL, final_load: OpId::NULL };
    let second = sites.get(1).copied().unwrap_or(null_dot);
    Some(AttentionMatch { d_range, d_dim, dots: [sites[0], second] })
}

fn parent_loop(kernel: &Kernel, target: OpId) -> Option<OpId> {
    let mut stack: Vec<OpId> = Vec::new();
    let mut id = kernel.head;
    while !id.is_null() {
        match kernel.at(id) {
            Op::Loop { .. } => {
                if id == target {
                    return stack.last().copied();
                }
                stack.push(id);
            }
            Op::EndLoop => {
                stack.pop();
            }
            _ => {}
        }
        id = kernel.next_op(id);
    }
    None
}

fn loop_end(kernel: &Kernel, loop_id: OpId) -> OpId {
    kernel.get_last_dim_op(loop_id)
}

/// Register storages defined before `outer` whose incoming value is live at
/// the loop header: they are loaded before any store to them in the body.
fn carried_storages(kernel: &Kernel, outer: OpId, end_loop: OpId) -> Vec<OpId> {
    let mut candidates = Vec::new();
    let mut id = kernel.head;
    while !id.is_null() && id != outer {
        if let Op::Storage { scope: MemScope::Register, len, .. } = kernel.at(id)
            && *len == 1
        {
            candidates.push(id);
        }
        id = kernel.next_op(id);
    }
    let mut killed: Vec<OpId> = Vec::new();
    let mut carried: Vec<OpId> = Vec::new();
    let mut id = kernel.next_op(outer);
    while !id.is_null() && id != end_loop {
        match kernel.at(id) {
            Op::Load { src, .. } if candidates.contains(src) => {
                if !killed.contains(src) && !carried.contains(src) {
                    carried.push(*src);
                }
            }
            Op::Store { dst, .. } | Op::Copy { dst, .. } if candidates.contains(dst) => {
                if !killed.contains(dst) {
                    killed.push(*dst);
                }
            }
            _ => {}
        }
        id = kernel.next_op(id);
    }
    carried
}

/// The one carried storage updated by `max(old, score)` in this loop, if any.
fn max_storage(kernel: &Kernel, outer: OpId, end_loop: OpId, carried: &[OpId]) -> Option<OpId> {
    let mut found = None;
    let mut id = kernel.next_op(outer);
    while !id.is_null() && id != end_loop {
        if let Op::Store { dst, src, .. } = kernel.at(id)
            && carried.contains(dst)
        {
            let is_max = match kernel.at(*src) {
                Op::Binary { bop: BOp::Max, x, y } => {
                    matches!(kernel.at(*x), Op::Load { src: s, .. } if s == dst)
                        || matches!(kernel.at(*y), Op::Load { src: s, .. } if s == dst)
                }
                _ => false,
            };
            if is_max {
                if found.is_some_and(|f| f != *dst) {
                    return None;
                }
                found = Some(*dst);
            }
        }
        id = kernel.next_op(id);
    }
    found
}

impl Optimization for AttentionReduce {
    fn nconfigs(&self) -> u64 {
        self.configs.len() as u64
    }

    fn apply(&self, kernel: &mut Kernel, config: u64) {
        let Some(cfg) = self.configs.get(config as usize) else {
            return;
        };
        let tile = cfg.tile;
        let kv = cfg.tree_branch;
        let m = &self.matches[cfg.match_idx];
        if !m.dots[1].loop_id.is_null() {
            let online = kernel.opt_online_softmax();
            if online.nconfigs() > 0 {
                online.apply(kernel, 0);
                kernel.default_epilogue();
                if let Some(m) = match_attention(kernel) {
                    kernel.rewrite_attention(&m, tile, kv);
                }
                return;
            }
        }
        kernel.rewrite_attention(m, tile, kv);
    }
}

impl Kernel {
    /// Make the attention block-reduction optimization.
    pub fn opt_attention(&self) -> Box<dyn Optimization> {
        let mut matches = Vec::new();
        if let Some(m) = match_attention(self) {
            matches.push(m);
        }
        let mut configs = Vec::new();
        if !matches.is_empty() {
            let info = self.dev_info();
            for match_idx in 0..matches.len() {
                let tile = 32u32;
                if tile > info.max_local_threads || tile > u32::from(info.warp_size) {
                    continue;
                }
                // Tuning happens at the current cache length (the first
                // decode token for a model plan), where fewer KV lanes look
                // cheapest. Keep at least 8 lanes whenever the block fits so
                // the winner does not degrade as the context grows; smaller
                // devices still get the 2/4-lane variants.
                let kvs: &[u32] = if tile.saturating_mul(8) <= info.max_local_threads {
                    &[8, 16, 32]
                } else {
                    &[2, 4, 8, 16, 32]
                };
                for &kv in kvs {
                    let threads = tile.saturating_mul(kv);
                    if threads > info.max_local_threads {
                        continue;
                    }
                    let required = Dim::from(i64::from(threads) * 4 * 3);
                    if required > info.local_mem_size {
                        continue;
                    }
                    configs.push(AttentionConfig { match_idx, tile, tree_branch: kv });
                }
            }
        }
        Box::new(AttentionReduce { matches, configs })
    }

    fn rewrite_attention(&mut self, m: &AttentionMatch, tile: u32, kv: u32) {
        if tile != 32 || kv < 2 {
            return;
        }
        let d_dim = m.d_dim;
        let d_range = m.d_range;
        if !matches!(self.at(d_range), Op::Range { axis: 1, kind: RangeKind::Group(len) } if *len == d_dim) {
            return;
        }
        for dot in &m.dots {
            if dot.loop_id.is_null() {
                continue;
            }
            if !matches!(self.at(dot.loop_id), Op::Loop { len } if *len == d_dim)
                || !matches!(self.at(dot.final_load), Op::Load { src, .. } if *src == dot.dot_acc)
            {
                return;
            }
        }

        let mut dot_stores: Vec<(usize, OpId)> = Vec::new();
        for (di, dot) in m.dots.iter().enumerate() {
            if dot.loop_id.is_null() {
                continue;
            }
            let body = collect_between(self, dot.loop_id, dot.end_loop);
            let stores: Vec<OpId> =
                body.iter().copied().filter(|&id| matches!(self.at(id), Op::Store { dst, .. } if *dst == dot.dot_acc)).collect();
            if stores.len() != 1 {
                return;
            }
            dot_stores.push((di, stores[0]));
        }

        // Each dot site names one outer key loop. The pre-online form has two
        // (max and sum/out); the online form has one. Collect the carried
        // state of every such loop before mutating the kernel.
        let mut outer_loops: Vec<OpId> = Vec::new();
        for dot in &m.dots {
            if dot.loop_id.is_null() {
                continue;
            }
            let Some(outer) = parent_loop(self, dot.loop_id) else {
                return;
            };
            if !outer_loops.contains(&outer) {
                outer_loops.push(outer);
            }
        }
        if outer_loops.is_empty() {
            return;
        }
        let mut plans: Vec<(OpId, OpId, Vec<OpId>, Option<OpId>)> = Vec::new();
        let mut all_states: Vec<OpId> = Vec::new();
        for &outer in &outer_loops {
            if !matches!(self.at(outer), Op::Loop { .. }) {
                return;
            }
            let end = loop_end(self, outer);
            let carried = carried_storages(self, outer, end);
            if carried.is_empty() {
                return;
            }
            for &st in &carried {
                let ok = match self.at(st) {
                    Op::Storage { scope: MemScope::Register, dtype: DType::F32, len, .. } => *len == 1,
                    _ => false,
                };
                if !ok {
                    return;
                }
                if !all_states.contains(&st) {
                    all_states.push(st);
                }
            }
            let max_st = max_storage(self, outer, end, &carried);
            plans.push((outer, end, carried, max_st));
        }
        let threads = u64::from(tile) * u64::from(kv);
        if threads > u64::from(self.dev_info().max_local_threads) {
            return;
        }
        let required: Dim = (threads * 4 * all_states.len() as u64) as Dim;
        if required > self.dev_info().local_mem_size {
            return;
        }

        let tile_i = i64::from(tile);
        let tile_c = self.insert_before(d_range, Op::Const(Constant::idx(tile_i)));
        let kv_c = self.insert_before(d_range, Op::Const(Constant::idx(i64::from(kv))));
        let zero_c = self.insert_before(d_range, Op::Const(Constant::idx(0i64)));
        let last_c = self.insert_before(d_range, Op::Const(Constant::idx(tile_i - 1)));
        let d_pad = self.insert_before(d_range, Op::Binary { x: d_dim, y: last_c, bop: BOp::Add });
        let tiles = self.insert_before(d_range, Op::Binary { x: d_pad, y: tile_c, bop: BOp::Div });
        let tile_group = self.insert_before(d_range, Op::Range { axis: 1, kind: RangeKind::Group(tiles) });
        let tile_base = self.insert_before(d_range, Op::Binary { x: tile_group, y: tile_c, bop: BOp::Mul });
        let lane = self.insert_before(d_range, Op::Range { axis: 0, kind: RangeKind::Local(tile) });
        let kv_lane = self.insert_before(d_range, Op::Range { axis: 1, kind: RangeKind::Local(kv) });
        let kv_tile = self.insert_before(d_range, Op::Binary { x: kv_lane, y: tile_c, bop: BOp::Mul });
        let sh_idx = self.insert_before(d_range, Op::Binary { x: kv_tile, y: lane, bop: BOp::Add });
        let kv_zero = self.insert_before(d_range, Op::Binary { x: kv_lane, y: zero_c, bop: BOp::Eq });
        let sh_len: Dim = tile_i * i64::from(kv);
        let mut shared: Vec<(OpId, OpId)> = Vec::new();
        for &st in &all_states {
            let dtype = match self.at(st) {
                Op::Storage { dtype, .. } => *dtype,
                _ => return,
            };
            let sh = self.insert_before(d_range, Op::Storage { dtype, scope: MemScope::Local, len: sh_len, id: 0 });
            shared.push((st, sh));
        }
        self.ops[d_range].op = Op::Binary { x: tile_base, y: lane, bop: BOp::Add };
        let valid_d = self.insert_after(d_range, Op::Binary { x: d_range, y: d_dim, bop: BOp::Cmplt });
        let shared_of = |st: OpId| shared.iter().find_map(|&(s, sh)| (s == st).then_some(sh)).unwrap_or(OpId::NULL);

        // Turn each inner QK-dot loop into a warp-cooperative partial sum:
        // lane `lane` takes the strided d chunks, then five shuffle steps sum
        // all 32 lanes into the full dot. The outer key loop split below gives
        // every lane of a warp the same key.
        for (di, store_id) in dot_stores {
            let dot = &m.dots[di];
            let loop_id = dot.loop_id;
            let end_loop = dot.end_loop;
            let body_ids = collect_between(self, loop_id, end_loop);
            let first_body = self.next_op(loop_id);
            let scaled = self.insert_before(first_body, Op::Binary { x: loop_id, y: tile_c, bop: BOp::Mul });
            let dd = self.insert_before(first_body, Op::Binary { x: scaled, y: lane, bop: BOp::Add });
            let valid = self.insert_before(first_body, Op::Binary { x: dd, y: d_dim, bop: BOp::Cmplt });
            let dd_safe = self.insert_before(first_body, Op::Select { cond: valid, if_true: dd, if_false: zero_c });
            self.ops[loop_id].op = Op::Loop { len: tiles };
            for &id in &body_ids {
                for p in self.ops[id].op.parameters_mut() {
                    if *p == loop_id {
                        *p = dd_safe;
                    }
                }
            }
            let store_src = match self.at(store_id) {
                Op::Store { src, .. } => *src,
                _ => return,
            };
            let prev = self.insert_before(store_id, Op::Load { src: dot.dot_acc, src_idx: zero_c });
            let masked = self.insert_before(store_id, Op::Select { cond: valid, if_true: store_src, if_false: prev });
            if let Op::Store { src, .. } = &mut self.ops[store_id].op {
                *src = masked;
            }

            let fl = dot.final_load;
            let partial = self.insert_before(fl, Op::Load { src: dot.dot_acc, src_idx: zero_c });
            let mut acc = partial;
            for mask in [16u32, 8, 4, 2, 1] {
                let mask_c = self.insert_before(fl, Op::Const(Constant::new(mask)));
                let shf = self.insert_before(fl, Op::GPU(Box::new(GPUOp::ShuffleXor { value: acc, mask: mask_c })));
                if mask == 1 {
                    self.ops[fl].op = Op::Binary { x: acc, y: shf, bop: BOp::Add };
                } else {
                    acc = self.insert_before(fl, Op::Binary { x: acc, y: shf, bop: BOp::Add });
                }
            }
        }

        for (plan_idx, (outer, end_loop, carried, max_st)) in plans.into_iter().enumerate() {
            let broadcast = max_st.is_some() && outer_loops.len() > 1 && plan_idx == 0;
            let len_id = match self.at(outer) {
                Op::Loop { len } => *len,
                _ => return,
            };
            let body_ids = collect_between(self, outer, end_loop);
            let first_body = self.next_op(outer);
            if first_body.is_null() || first_body == end_loop {
                return;
            }
            let kv_minus_1 = self.insert_before(outer, Op::Const(Constant::idx(i64::from(kv) - 1)));
            let padded = self.insert_before(outer, Op::Binary { x: len_id, y: kv_minus_1, bop: BOp::Add });
            let trips = self.insert_before(outer, Op::Binary { x: padded, y: kv_c, bop: BOp::Div });
            let trip_kv = self.insert_before(first_body, Op::Binary { x: outer, y: kv_c, bop: BOp::Mul });
            let key = self.insert_before(first_body, Op::Binary { x: trip_kv, y: kv_lane, bop: BOp::Add });
            let valid = self.insert_before(first_body, Op::Binary { x: key, y: len_id, bop: BOp::Cmplt });
            self.ops[outer].op = Op::Loop { len: trips };
            for &id in &body_ids {
                for p in self.ops[id].op.parameters_mut() {
                    if *p == outer {
                        *p = key;
                    }
                }
            }
            self.insert_before(first_body, Op::Loop { len: valid });
            self.insert_before(end_loop, Op::EndLoop);

            let anchor = self.next_op(end_loop);
            if anchor.is_null() {
                return;
            }
            for &st in &carried {
                let sh = shared_of(st);
                if sh.is_null() {
                    return;
                }
                let val = self.insert_before(anchor, Op::Load { src: st, src_idx: zero_c });
                self.insert_before(anchor, Op::Store { dst: sh, dst_idx: sh_idx, src: val });
            }
            self.insert_before(anchor, Op::Barrier);
            if !broadcast {
                self.insert_before(anchor, Op::Loop { len: kv_zero });
            }

            let mut merged_vals: Vec<(OpId, OpId)> = Vec::new();
            if let Some(max_st) = max_st {
                let max_sh = shared_of(max_st);
                if max_sh.is_null() {
                    return;
                }
                let mut gmax: Option<OpId> = None;
                for k in 0..kv {
                    let off = i64::from(k) * tile_i;
                    let idx = if off == 0 {
                        lane
                    } else {
                        let off_c = self.insert_before(anchor, Op::Const(Constant::idx(off)));
                        self.insert_before(anchor, Op::Binary { x: off_c, y: lane, bop: BOp::Add })
                    };
                    let v = self.insert_before(anchor, Op::Load { src: max_sh, src_idx: idx });
                    gmax = Some(match gmax {
                        None => v,
                        Some(prev) => self.insert_before(anchor, Op::Binary { x: prev, y: v, bop: BOp::Max }),
                    });
                }
                let gmax = gmax.unwrap_or(OpId::NULL);
                if gmax.is_null() {
                    return;
                }
                let nonmax: Vec<OpId> = carried.iter().copied().filter(|&s| s != max_st).collect();
                let mut accs: Vec<Option<OpId>> = vec![None; nonmax.len()];
                if !nonmax.is_empty() {
                    let log2e = self.insert_before(anchor, Op::Const(Constant::new(std::f32::consts::LOG2_E)));
                    for k in 0..kv {
                        let off = i64::from(k) * tile_i;
                        let idx = if off == 0 {
                            lane
                        } else {
                            let off_c = self.insert_before(anchor, Op::Const(Constant::idx(off)));
                            self.insert_before(anchor, Op::Binary { x: off_c, y: lane, bop: BOp::Add })
                        };
                        let mk = self.insert_before(anchor, Op::Load { src: max_sh, src_idx: idx });
                        let diff = self.insert_before(anchor, Op::Binary { x: mk, y: gmax, bop: BOp::Sub });
                        let scaled = self.insert_before(anchor, Op::Binary { x: diff, y: log2e, bop: BOp::Mul });
                        let factor = self.insert_before(anchor, Op::Unary { x: scaled, uop: crate::kernel::UOp::Exp2 });
                        for (j, &st) in nonmax.iter().enumerate() {
                            let sh = shared_of(st);
                            if sh.is_null() {
                                return;
                            }
                            let v = self.insert_before(anchor, Op::Load { src: sh, src_idx: idx });
                            let w = self.insert_before(anchor, Op::Binary { x: v, y: factor, bop: BOp::Mul });
                            accs[j] = Some(match accs[j] {
                                None => w,
                                Some(prev) => self.insert_before(anchor, Op::Binary { x: prev, y: w, bop: BOp::Add }),
                            });
                        }
                    }
                }
                merged_vals.push((max_st, gmax));
                for (j, &st) in nonmax.iter().enumerate() {
                    let Some(val) = accs[j] else {
                        return;
                    };
                    merged_vals.push((st, val));
                }
            } else {
                for &st in &carried {
                    let sh = shared_of(st);
                    if sh.is_null() {
                        return;
                    }
                    let mut acc: Option<OpId> = None;
                    for k in 0..kv {
                        let off = i64::from(k) * tile_i;
                        let idx = if off == 0 {
                            lane
                        } else {
                            let off_c = self.insert_before(anchor, Op::Const(Constant::idx(off)));
                            self.insert_before(anchor, Op::Binary { x: off_c, y: lane, bop: BOp::Add })
                        };
                        let v = self.insert_before(anchor, Op::Load { src: sh, src_idx: idx });
                        acc = Some(match acc {
                            None => v,
                            Some(prev) => self.insert_before(anchor, Op::Binary { x: prev, y: v, bop: BOp::Add }),
                        });
                    }
                    let Some(val) = acc else {
                        return;
                    };
                    merged_vals.push((st, val));
                }
            }
            for (st, val) in merged_vals {
                self.insert_before(anchor, Op::Store { dst: st, dst_idx: zero_c, src: val });
            }
            if !broadcast {
                self.insert_before(anchor, Op::EndLoop);
            }
            // All lanes have finished reading the shared partials before a
            // following key-loop plan reuses the same shared buffers.
            if plan_idx + 1 < outer_loops.len() {
                self.insert_before(anchor, Op::Barrier);
            }
        }

        // Clamp every global load whose index depends on the output `d`, so
        // tail lanes of a partial tile stay in bounds.
        let mut load_fixes = Vec::new();
        let mut id = self.head;
        while !id.is_null() {
            if let Op::Load { src_idx, .. } = self.at(id) {
                if !src_idx.is_null() && depends_on(self, *src_idx, d_range) {
                    load_fixes.push((id, *src_idx));
                }
            }
            id = self.next_op(id);
        }
        for (load_id, idx) in load_fixes {
            let safe = self.insert_before(load_id, Op::Select { cond: valid_d, if_true: idx, if_false: zero_c });
            if let Op::Load { src_idx, .. } = &mut self.ops[load_id].op {
                *src_idx = safe;
            }
        }

        // Guard global output stores for tail lanes and keep only one KV lane
        // writing each output element.
        let mut store_fixes = Vec::new();
        let mut id = self.head;
        while !id.is_null() {
            if let Op::Store { dst, dst_idx, .. } = self.at(id) {
                let is_global_mut = matches!(self.at(*dst), Op::Param { kind: crate::kernel::ParamKind::GlobalMut, .. });
                if is_global_mut {
                    let depends_d = !dst_idx.is_null() && depends_on(self, *dst_idx, d_range);
                    store_fixes.push((id, depends_d));
                }
            }
            id = self.next_op(id);
        }
        for (store_id, depends_d) in store_fixes {
            let cond = if depends_d {
                self.insert_before(store_id, Op::Binary { x: valid_d, y: kv_zero, bop: BOp::And })
            } else {
                kv_zero
            };
            self.insert_before(store_id, Op::Loop { len: cond });
            self.insert_after(store_id, Op::EndLoop);
        }

        self.verify();
    }
}
