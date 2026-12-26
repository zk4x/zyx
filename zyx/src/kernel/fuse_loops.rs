// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Fuse two loops over the same trip count, splitting the block between them.
//!
//! Two post-linearize loops with equal trip counts can become one loop whose
//! body is loop 1's body followed by loop 2's body; the second loop's
//! induction value is replaced by the first's.
//!
//! Fusion is legal when the loops have no cross-loop memory dependence. Under
//! the kernel memory contract distinct `Param` buffers do not alias and
//! distinct `Storage` allocations are separate objects, so alias classes are
//! exact base `OpId`s (no `Param.id`/`Storage.id` comparison). A base written
//! by either loop must not be read or written by the other loop; shared
//! read-only bases are fine.
//!
//! The loops need not be adjacent: the straight-line block between them is
//! partitioned into ops that run **before** the fused loop and ops that run
//! **after** it. The partition keeps every memory effect and every dominance
//! edge exactly where it was:
//!
//! - an op reading a base written by loop 1 runs after (it observed loop 1's
//!   final value); reading a base written by loop 2 runs before (it observed
//!   the value loop 2 starts from — loop 1 never writes it);
//! - an op writing a base runs after where loop 1 touches that base (loop 1's
//!   reads must keep seeing the old value, its writes must keep preceding) and
//!   before where loop 2 touches it (loop 2 must keep seeing the write);
//!   a base both loops touch, or one that rejects both sides, rejects the pair;
//! - an op whose value a loop-2 body op references runs before (the body, now
//!   inside the fused loop, needs it);
//! - an op reading a block op forced after runs after (dominance); an op forced
//!   both ways rejects;
//! - anything unconstrained runs before: its operands all dominate the fused
//!   loop header (a block op can only reference pre-loop or earlier block
//!   values), and no loop or tail op is disturbed by its earlier position.
//!
//! The block must be straight-line: a nested loop, range, barrier or other
//! opaque/effectful op in it rejects the pair, as does any block op referencing
//! the first loop's induction value (the before group would move ahead of its
//! definition).

use super::autotune::Optimization;
use crate::{
    DType, Map, Set,
    dtype::Constant,
    kernel::{GPUOp, Kernel, Op, OpId, PTXOp},
};

/// One fusable pair with its split of the intervening block: `before` runs
/// before the fused loop, the block ops left in place (the `after` set) run
/// after it.
#[derive(Debug)]
struct FusePair {
    first: OpId,
    second: OpId,
    before: Vec<OpId>,
}

/// The loop-fusion optimization: one config per fusable loop pair.
#[derive(Debug)]
struct FuseLoops {
    pairs: Vec<FusePair>,
}

impl Optimization for FuseLoops {
    fn nconfigs(&self) -> u64 {
        self.pairs.len() as u64
    }

    fn apply(&self, kernel: &mut Kernel, config: u64) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("opt_fuse_loops apply");
        let Some(pair) = self.pairs.get(config as usize) else {
            return;
        };
        let (first, second) = (pair.first, pair.second);
        if !matches!(kernel.at(first), Op::Loop { .. }) || !matches!(kernel.at(second), Op::Loop { .. }) {
            return;
        }
        let first_end = kernel.get_last_dim_op(first);
        let second_end = kernel.get_last_dim_op(second);

        // Move loop 2's body into loop 1 before its EndLoop, then remove the
        // second loop's header/EndLoop; the first EndLoop closes the fused loop.
        let mut body = Vec::new();
        let mut op_id = kernel.next_op(second);
        while op_id != second_end {
            if op_id.is_null() {
                return;
            }
            body.push(op_id);
            op_id = kernel.next_op(op_id);
        }
        let mut remap: Map<OpId, OpId> = Map::default();
        remap.insert(second, first);
        kernel.apply_remaps(&remap);
        for op_id in body {
            kernel.move_op_before(op_id, first_end);
        }
        kernel.remove_op(second);
        kernel.remove_op(second_end);
        // The block ops not in the before set stay between the fused loop's
        // EndLoop and the tail: they run after it. The before set moves ahead
        // of the loop header, in original order.
        for op_id in &pair.before {
            kernel.move_op_before(*op_id, first);
        }
        kernel.verify();
    }
}

impl Kernel {
    /// Make the loop-fusion optimization: one config per fusable loop pair.
    /// Never mutates.
    pub fn opt_fuse_loops(&self) -> Box<dyn Optimization> {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("opt_fuse_loops");
        let mut pairs = Vec::new();
        let mut loops = Vec::new();
        let mut op_id = self.head;
        while !op_id.is_null() {
            if matches!(self.at(op_id), Op::Loop { .. }) {
                loops.push(op_id);
            }
            op_id = self.next_op(op_id);
        }

        let is_base = |base: OpId| matches!(self.at(base), Op::Param { .. } | Op::Storage { .. });

        // Read/write base sets of a loop body (including nested loops).
        let effects = |loop_id: OpId, end_id: OpId| -> Option<(Set<OpId>, Set<OpId>)> {
            let mut reads: Set<OpId> = Set::default();
            let mut writes: Set<OpId> = Set::default();
            let mut id = self.next_op(loop_id);
            while id != end_id {
                if id.is_null() {
                    return None;
                }
                match *self.at(id) {
                    Op::Load { src, .. } => {
                        if !is_base(src) {
                            return None;
                        }
                        reads.insert(src);
                    }
                    Op::Store { dst, .. } => {
                        if !is_base(dst) {
                            return None;
                        }
                        writes.insert(dst);
                    }
                    Op::Copy { src, dst, .. } => {
                        if !is_base(src) || !is_base(dst) {
                            return None;
                        }
                        reads.insert(src);
                        writes.insert(dst);
                    }
                    Op::Barrier
                    | Op::TT(_)
                    | Op::Source(_)
                    | Op::Spirv(_)
                    | Op::After { .. }
                    | Op::ToDevice { .. }
                    | Op::Contiguous { .. }
                    | Op::Program { .. }
                    | Op::Kernel(_)
                    | Op::Detach { .. } => return None,
                    Op::GPU(ref g) => match g.as_ref() {
                        GPUOp::Shuffle { .. } | GPUOp::ShuffleXor { .. } => {}
                        GPUOp::LocalWorkSize(_) | GPUOp::Grid(_) | GPUOp::Params(_) | GPUOp::SubgroupSync => {
                            return None;
                        }
                    },
                    Op::PTX(ref p) => match p.as_ref() {
                        PTXOp::VLdMatrix { src, .. } => {
                            if !is_base(*src) {
                                return None;
                            }
                            reads.insert(*src);
                        }
                        PTXOp::LdShared { buf, .. } => {
                            if !is_base(*buf) {
                                return None;
                            }
                            reads.insert(*buf);
                        }
                        PTXOp::StShared { buf, .. } => {
                            if !is_base(*buf) {
                                return None;
                            }
                            writes.insert(*buf);
                        }
                        PTXOp::Bytes(_) | PTXOp::LdMatrix { .. } | PTXOp::CvtaShared { .. } | PTXOp::SharedBase { .. } => {
                            return None;
                        }
                        PTXOp::Prmt { .. } | PTXOp::Dp4a { .. } | PTXOp::CvtRni { .. } => {}
                    },
                    _ => {}
                }
                id = self.next_op(id);
            }
            Some((reads, writes))
        };

        'pairs: for first in loops {
            let Op::Loop { len: len1 } = *self.at(first) else {
                unreachable!("loop scan yielded a non-loop")
            };
            if self.dtype(len1) == DType::Bool {
                continue;
            }
            let first_end = self.get_last_dim_op(first);
            // The fusion partner is the next loop *after* this loop's EndLoop:
            // a nested loop is already inside the body and cannot be fused in.
            let mut second = self.next_op(first_end);
            while !second.is_null() && !matches!(self.at(second), Op::Loop { .. }) {
                second = self.next_op(second);
            }
            if second.is_null() {
                continue;
            }
            let Op::Loop { len: len2 } = *self.at(second) else {
                unreachable!("fusion partner is a loop")
            };
            if self.dtype(len2) == DType::Bool {
                continue;
            }
            let same_len = len1 == len2
                || match (
                    self.resolve_const(len1).and_then(Constant::as_dim),
                    self.resolve_const(len2).and_then(Constant::as_dim),
                ) {
                    (Some(a), Some(b)) => a == b && a >= 0,
                    _ => false,
                };
            if !same_len {
                continue;
            }
            let second_end = self.get_last_dim_op(second);
            let Some((reads1, writes1)) = effects(first, first_end) else {
                continue;
            };
            let Some((reads2, writes2)) = effects(second, second_end) else {
                continue;
            };
            // A write in either loop may not alias any read or write in the
            // other loop. Shared read-only bases are allowed.
            if writes1.iter().any(|b| reads2.contains(b) || writes2.contains(b)) {
                continue;
            }
            if writes2.iter().any(|b| reads1.contains(b) || writes1.contains(b)) {
                continue;
            }
            // The second induction value may only be used inside its body:
            // remapping it to the first loop index would otherwise change a
            // value outside the fused loop.
            let mut body2: Set<OpId> = Set::default();
            let mut id = self.next_op(second);
            while id != second_end {
                if id.is_null() {
                    break;
                }
                body2.insert(id);
                id = self.next_op(id);
            }
            let mut used_outside = false;
            let mut id = self.head;
            while !id.is_null() {
                if !body2.contains(&id) && self.at(id).parameters().any(|p| p == second) {
                    used_outside = true;
                    break;
                }
                id = self.next_op(id);
            }
            if used_outside {
                continue;
            }

            // Partition the straight-line block between the two EndLoops.
            let mut block: Vec<OpId> = Vec::new();
            let mut block_reads: Vec<Vec<OpId>> = Vec::new();
            let mut block_writes: Vec<Vec<OpId>> = Vec::new();
            let mut id = self.next_op(first_end);
            let mut straight = true;
            while id != second {
                if id.is_null() {
                    straight = false;
                    break;
                }
                match *self.at(id) {
                    Op::Loop { .. } | Op::EndLoop | Op::Range { .. } => {
                        straight = false;
                        break;
                    }
                    Op::Load { src, .. } => {
                        if !is_base(src) {
                            straight = false;
                            break;
                        }
                        block_reads.push(vec![src]);
                        block_writes.push(Vec::new());
                    }
                    Op::Store { dst, .. } => {
                        if !is_base(dst) {
                            straight = false;
                            break;
                        }
                        block_reads.push(Vec::new());
                        block_writes.push(vec![dst]);
                    }
                    Op::Copy { src, dst, .. } => {
                        if !is_base(src) || !is_base(dst) {
                            straight = false;
                            break;
                        }
                        block_reads.push(vec![src]);
                        block_writes.push(vec![dst]);
                    }
                    Op::Barrier
                    | Op::TT(_)
                    | Op::Source(_)
                    | Op::Spirv(_)
                    | Op::After { .. }
                    | Op::ToDevice { .. }
                    | Op::Contiguous { .. }
                    | Op::Program { .. }
                    | Op::Kernel(_)
                    | Op::Detach { .. } => {
                        straight = false;
                        break;
                    }
                    Op::GPU(ref g) => match g.as_ref() {
                        GPUOp::Shuffle { .. } | GPUOp::ShuffleXor { .. } => {
                            block_reads.push(Vec::new());
                            block_writes.push(Vec::new());
                        }
                        GPUOp::LocalWorkSize(_) | GPUOp::Grid(_) | GPUOp::Params(_) | GPUOp::SubgroupSync => {
                            straight = false;
                            break;
                        }
                    },
                    Op::PTX(ref p) => match p.as_ref() {
                        PTXOp::VLdMatrix { src, .. } | PTXOp::LdShared { buf: src, .. } => {
                            if !is_base(*src) {
                                straight = false;
                                break;
                            }
                            block_reads.push(vec![*src]);
                            block_writes.push(Vec::new());
                        }
                        PTXOp::StShared { buf, .. } => {
                            if !is_base(*buf) {
                                straight = false;
                                break;
                            }
                            block_reads.push(Vec::new());
                            block_writes.push(vec![*buf]);
                        }
                        PTXOp::Bytes(_) | PTXOp::LdMatrix { .. } | PTXOp::CvtaShared { .. } | PTXOp::SharedBase { .. } => {
                            straight = false;
                            break;
                        }
                        PTXOp::Prmt { .. } | PTXOp::Dp4a { .. } | PTXOp::CvtRni { .. } => {
                            block_reads.push(Vec::new());
                            block_writes.push(Vec::new());
                        }
                    },
                    _ => {
                        block_reads.push(Vec::new());
                        block_writes.push(Vec::new());
                    }
                }
                block.push(id);
                id = self.next_op(id);
            }
            if !straight {
                continue;
            }
            if block.is_empty() {
                // Adjacent loops: nothing to split, fuse directly.
                pairs.push(FusePair { first, second, before: Vec::new() });
                continue;
            }
            let n = block.len();

            // Every value a loop-2 body op references must dominate the fused
            // body: block ops it references run before the loop.
            let mut refs2: Set<OpId> = Set::default();
            for id in &body2 {
                for p in self.at(*id).parameters() {
                    refs2.insert(p);
                }
            }

            let mut pos: Map<OpId, usize> = Map::default();
            for (i, id) in block.iter().enumerate() {
                pos.insert(*id, i);
            }
            let mut before_side = vec![false; n];
            let mut after_side = vec![false; n];
            for i in 0..n {
                // No block op may read the first loop's induction value: the
                // before group would move ahead of its definition.
                if self.at(block[i]).parameters().any(|p| p == first) {
                    continue 'pairs;
                }
                if refs2.contains(&block[i]) {
                    before_side[i] = true;
                }
                for b in &block_reads[i] {
                    if writes1.contains(b) {
                        after_side[i] = true;
                    }
                    if writes2.contains(b) {
                        before_side[i] = true;
                    }
                }
                for b in &block_writes[i] {
                    if reads1.contains(b) || writes1.contains(b) {
                        after_side[i] = true;
                    }
                    if reads2.contains(b) || writes2.contains(b) {
                        before_side[i] = true;
                    }
                }
                if before_side[i] && after_side[i] {
                    continue 'pairs;
                }
            }
            // Dominance: an op reading a block op forced after runs after too.
            loop {
                let mut changed = false;
                for i in 0..n {
                    for p in self.at(block[i]).parameters() {
                        if let Some(&j) = pos.get(&p)
                            && after_side[j]
                            && !after_side[i]
                        {
                            if before_side[i] {
                                continue 'pairs;
                            }
                            after_side[i] = true;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            let before: Vec<OpId> = block.iter().enumerate().filter(|(i, _)| !after_side[*i]).map(|(_, id)| *id).collect();
            pairs.push(FusePair { first, second, before });
        }
        Box::new(FuseLoops { pairs })
    }
}
