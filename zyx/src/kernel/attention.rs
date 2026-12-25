// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Attention block-reduction rewrite.
//!
//! Matches the hand-written scalar fused attention seed (`group_range` over
//! `(rows, d)`, two outer loops over the key/cache length, each with an inner
//! loop over the head dimension reducing into one register accumulator) and
//! rewrites it so one work group owns a row and a tile of output `d` lanes.
//! Each lane owns one output `d`; the QK dot is computed as per-lane partials
//! over strided `d` chunks, reduced through local memory with a tree, and
//! broadcast to every lane. The output pass then accumulates `p * v` per lane.
//!
//! The rewrite keeps symbolic dimensions: the `d` tile count is
//! `ceil(d_dim / threads)` and tail lanes are guarded/clamped. It inserts only
//! `Local` storage, a local range, barriers and explicit loops, so it stays
//! device-generic and works with the existing devectorizer/backends.

use super::autotune::Optimization;
use crate::{
    DType, Set,
    dtype::Constant,
    kernel::{BOp, Kernel, MemScope, Op, OpId, RangeKind},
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
    /// The two inner dot loops (max pass and output pass).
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
    if dot_loops.len() != 2 {
        return None;
    }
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
    if sites[0].dot_acc != sites[1].dot_acc {
        return None;
    }
    Some(AttentionMatch { d_range, d_dim, dots: [sites[0], sites[1]] })
}

impl Optimization for AttentionReduce {
    fn nconfigs(&self) -> u64 {
        self.configs.len() as u64
    }

    fn apply(&self, kernel: &mut Kernel, config: u64) {
        let Some(cfg) = self.configs.get(config as usize) else {
            return;
        };
        kernel.rewrite_attention(&self.matches[cfg.match_idx], cfg.tile, cfg.tree_branch);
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
                for tile in [32u32, 128, 64, 256] {
                    if tile > info.max_local_threads {
                        continue;
                    }
                    let required = Dim::from(i64::from(tile) * 4);
                    if required > info.local_mem_size {
                        continue;
                    }
                    for tree_branch in [2u32, 4, 8, 16] {
                        if tree_branch > tile {
                            continue;
                        }
                        configs.push(AttentionConfig { match_idx, tile, tree_branch });
                    }
                }
            }
        }
        Box::new(AttentionReduce { matches, configs })
    }

    fn rewrite_attention(&mut self, m: &AttentionMatch, tile: u32, tree_branch: u32) {
        let d_dim = m.d_dim;
        let d_range = m.d_range;
        if !matches!(self.at(d_range), Op::Range { axis: 1, kind: RangeKind::Group(len) } if *len == d_dim) {
            return;
        }
        for dot in &m.dots {
            if !matches!(self.at(dot.loop_id), Op::Loop { len } if *len == d_dim)
                || !matches!(self.at(dot.final_load), Op::Load { src, .. } if *src == dot.dot_acc)
            {
                return;
            }
        }

        let tile_i = i64::from(tile);
        let tile_c = self.insert_before(d_range, Op::Const(Constant::idx(tile_i)));
        let zero_c = self.insert_before(d_range, Op::Const(Constant::idx(0i64)));
        let last_c = self.insert_before(d_range, Op::Const(Constant::idx(tile_i - 1)));
        let d_pad = self.insert_before(d_range, Op::Binary { x: d_dim, y: last_c, bop: BOp::Add });
        let tiles = self.insert_before(d_range, Op::Binary { x: d_pad, y: tile_c, bop: BOp::Div });
        let tile_group = self.insert_before(d_range, Op::Range { axis: 1, kind: RangeKind::Group(tiles) });
        let tile_base = self.insert_before(d_range, Op::Binary { x: tile_group, y: tile_c, bop: BOp::Mul });
        let lane = self.insert_before(d_range, Op::Range { axis: 0, kind: RangeKind::Local(tile) });
        let red_buf =
            self.insert_before(d_range, Op::Storage { dtype: DType::F32, scope: MemScope::Local, len: tile as Dim, id: 0 });
        self.ops[d_range].op = Op::Binary { x: tile_base, y: lane, bop: BOp::Add };
        let valid_d = self.insert_after(d_range, Op::Binary { x: d_range, y: d_dim, bop: BOp::Cmplt });

        for dot in &m.dots {
            let body_ids = collect_between(self, dot.loop_id, dot.end_loop);
            let mut store_id = None;
            for &id in &body_ids {
                if matches!(self.at(id), Op::Store { dst, .. } if *dst == dot.dot_acc) {
                    if store_id.replace(id).is_some() {
                        return;
                    }
                }
            }
            let Some(store_id) = store_id else {
                return;
            };
            let anchor = self.next_op(dot.loop_id);
            let scaled = self.insert_before(anchor, Op::Binary { x: dot.loop_id, y: tile_c, bop: BOp::Mul });
            let dd = self.insert_before(anchor, Op::Binary { x: scaled, y: lane, bop: BOp::Add });
            let valid = self.insert_before(anchor, Op::Binary { x: dd, y: d_dim, bop: BOp::Cmplt });
            let dd_safe = self.insert_before(anchor, Op::Select { cond: valid, if_true: dd, if_false: zero_c });
            self.ops[dot.loop_id].op = Op::Loop { len: tiles };
            for &id in &body_ids {
                for p in self.ops[id].op.parameters_mut() {
                    if *p == dot.loop_id {
                        *p = dd_safe;
                    }
                }
            }
            let store_src = match self.at(store_id) {
                Op::Store { src, .. } => *src,
                _ => unreachable!(),
            };
            let prev = self.insert_before(store_id, Op::Load { src: dot.dot_acc, src_idx: zero_c });
            let masked = self.insert_before(store_id, Op::Select { cond: valid, if_true: store_src, if_false: prev });
            if let Op::Store { src, .. } = &mut self.ops[store_id].op {
                *src = masked;
            }

            let partial = self.insert_before(dot.final_load, Op::Load { src: dot.dot_acc, src_idx: zero_c });
            self.insert_before(dot.final_load, Op::Store { dst: red_buf, dst_idx: lane, src: partial });
            self.insert_before(dot.final_load, Op::Barrier);

            let mut stride = tile;
            while stride > 1 {
                let use_tree = stride >= tree_branch;
                let active = if use_tree { stride / tree_branch } else { stride / 2 };
                let branch = if use_tree { tree_branch } else { 2 };
                let active_c = self.insert_before(dot.final_load, Op::Const(Constant::idx(i64::from(active))));
                let cond = self.insert_before(dot.final_load, Op::Binary { x: lane, y: active_c, bop: BOp::Cmplt });
                self.insert_before(dot.final_load, Op::Loop { len: cond });
                let base = self.insert_before(dot.final_load, Op::Load { src: red_buf, src_idx: lane });
                let mut sum = base;
                for i in 1..branch {
                    let off = self.insert_before(dot.final_load, Op::Const(Constant::idx(i64::from(i) * i64::from(active))));
                    let at = self.insert_before(dot.final_load, Op::Binary { x: lane, y: off, bop: BOp::Add });
                    let part = self.insert_before(dot.final_load, Op::Load { src: red_buf, src_idx: at });
                    sum = self.insert_before(dot.final_load, Op::Binary { x: sum, y: part, bop: BOp::Add });
                }
                self.insert_before(dot.final_load, Op::Store { dst: red_buf, dst_idx: lane, src: sum });
                self.insert_before(dot.final_load, Op::EndLoop);
                self.insert_before(dot.final_load, Op::Barrier);
                stride = active;
            }

            self.ops[dot.final_load].op = Op::Load { src: red_buf, src_idx: zero_c };
            self.insert_after(dot.final_load, Op::Barrier);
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

        // Guard global output stores for tail lanes.
        let mut store_fixes = Vec::new();
        let mut id = self.head;
        while !id.is_null() {
            if let Op::Store { dst, dst_idx, .. } = self.at(id) {
                let is_global_mut = matches!(self.at(*dst), Op::Param { kind: crate::kernel::ParamKind::GlobalMut, .. });
                if is_global_mut && depends_on(self, *dst_idx, d_range) {
                    store_fixes.push(id);
                }
            }
            id = self.next_op(id);
        }
        for store_id in store_fixes {
            self.insert_before(store_id, Op::Loop { len: valid_d });
            self.insert_after(store_id, Op::EndLoop);
        }

        self.verify();
    }
}
