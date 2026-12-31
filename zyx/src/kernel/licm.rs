// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Loop-invariant code motion and reassociation.
//!
//! This module provides optimizations for loop-invariant code motion
//! and reassociation of commutative operations.
//!
//! Optimizations include:
//!
//! - `opt_reassociate_commutative`: Reassociate commutative operations
//! - `swap_commutative`: Swap commutative operands
//! - `loop_invariant_code_motion`: Hoist loop-invariant computations
//!
//! These optimizations reduce redundant computations and improve performance.

use super::autotune::Optimization;
use crate::kernel::{GPUOp, Kernel, Op, OpId, PTXOp, ParamKind};
use crate::{DType, Map, Set};

/// Reassociate commutative operations (addition, multiplication)
/// to group them and reduce instruction count.
#[derive(Debug)]
pub struct ReassociateCommutative;

impl Optimization for ReassociateCommutative {
    fn nconfigs(&self) -> u64 {
        1
    }

    fn apply(&self, kernel: &mut Kernel, _config: u64) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("opt_reassociate apply");
        kernel.reassociate_commutative();
    }
}

impl Kernel {
    /// Make the `ReassociateCommutative` optimization.
    pub fn opt_reassociate_commutative(&self) -> Box<dyn Optimization> {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("opt_reassociate");
        Box::new(ReassociateCommutative)
    }

    /// Swap commutative operands for better instruction scheduling.
    ///
    /// This method swaps operands of commutative operations (addition,
    /// multiplication) to improve instruction scheduling and pipeline
    /// utilization.
    pub(crate) fn swap_commutative(&mut self) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("swap_commutative");
        // Tracks whether a value depends on a loop index
        let mut loop_dep: Map<OpId, usize> = Map::default();
        let mut loop_depth = 0;
        let mut op_id = self.head;
        while !op_id.is_null() {
            let depth = match self.ops[op_id].op {
                Op::Reshape { .. }
                | Op::Source(_)
                | Op::Spirv(_)
                | Op::Pad { .. }
                | Op::Permute { .. }
                | Op::Expand { .. }
                | Op::Flip { .. }
                | Op::Narrow { .. }
                | Op::After { .. }
                | Op::ToDevice { .. }
                | Op::Contiguous { .. }
                | Op::Program { .. }
                | Op::Kernel(_)
                | Op::Placement { .. }
                | Op::Tensor { .. }
                | Op::Variable(_) => {
                    unreachable!()
                }
                Op::GPU(ref g) => match g.as_ref() {
                    GPUOp::LocalWorkSize(_) | GPUOp::Grid(_) | GPUOp::Params(_) => unreachable!(),
                    GPUOp::Shuffle { value, lane } => loop_dep[value].max(loop_dep[lane]),
                    GPUOp::ShuffleXor { value, mask } => loop_dep[value].max(loop_dep[mask]),
                    GPUOp::SubgroupSync => loop_depth,
                },
                // PTX-level instructions are real IR ops now; an assembled
                // payload is post-render and must never appear here.
                Op::PTX(ref p) => match p.as_ref() {
                    crate::kernel::PTXOp::Bytes(_) => unreachable!(),
                    // Pinned where it is: an ldmatrix reads its loop's tile.
                    crate::kernel::PTXOp::VLdMatrix { .. } => loop_depth,
                    // A register move inside the loop stays there.
                    crate::kernel::PTXOp::CvtRni { .. }
                    | crate::kernel::PTXOp::Prmt { .. }
                    | crate::kernel::PTXOp::Dp4a { .. } => loop_depth,
                    // Device-lowered PTX: a shared access orders against the
                    // loop like a load/store; the address ops are pinned with
                    // the access they feed (`loop_invariant_code_motion` never
                    // hoists a `PTX` op).
                    crate::kernel::PTXOp::LdMatrix { .. }
                    | crate::kernel::PTXOp::CvtaShared { .. }
                    | crate::kernel::PTXOp::SharedBase { .. }
                    | crate::kernel::PTXOp::LdShared { .. }
                    | crate::kernel::PTXOp::StShared { .. } => loop_depth,
                },
                // Graph-only marker, erased at kernelization: never present.
                Op::Detach { .. } => {
                    unreachable!()
                }
                Op::TT(_) => loop_depth,
                Op::Index { .. } | Op::Stack { .. } => loop_depth,
                // A pure value like any other: its depth is its operands'.
                Op::Wmma { a, b, c, .. } => loop_dep[&a].max(loop_dep[&b]).max(loop_dep[&c]),
                Op::Loop { .. } => {
                    loop_depth += 1;
                    loop_depth
                }
                Op::EndLoop => {
                    loop_depth -= 1;
                    loop_depth
                }
                Op::Reduce { x, .. } | Op::Unary { x, .. } | Op::Cast { x, .. } | Op::Bitcast { x, .. } => loop_dep[&x],
                Op::Binary { x, y, bop } => {
                    if bop.is_commutative()
                        && !self.ops[x].op.is_const()
                        && (loop_dep[&x] > loop_dep[&y] || self.ops[y].op.is_const() || self.ops[x].op.is_load())
                    {
                        //println!("Swapping {x}, {y}, loop dep {} > {}: {:?}, {:?}", loop_dep[&x], loop_dep[&y], self.ops[x].op, self.ops[y].op);
                        if let Op::Binary { x, y, .. } = &mut self.ops[op_id].op {
                            std::mem::swap(x, y);
                        }
                    }
                    loop_dep[&x].max(loop_dep[&y])
                }
                Op::Select { cond, if_true, if_false } => loop_dep[&cond].max(loop_dep[&if_true]).max(loop_dep[&if_false]),
                Op::Param { .. }
                | Op::Barrier
                | Op::Range { .. }
                | Op::Load { .. }
                | Op::Store { .. }
                | Op::Copy { .. }
                | Op::Const(_)
                | Op::Dim { .. }
                | Op::Storage { .. } => loop_depth,
            };
            loop_dep.insert(op_id, depth);
            op_id = self.next_op(op_id);
        }

        self.verify();
    }

    /// Reassociate commutative operations to group them.
    ///
    /// This method reassociates commutative operations (addition,
    /// multiplication) to group them and reduce instruction count.
    ///
    /// For example, `a + b + c` can be transformed to `(a + b) + c`
    /// to enable better instruction scheduling.
    pub(crate) fn reassociate_commutative(&mut self) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("reassociate_commutative");
        // Reassociation inserts shared subterms and can nearly double the IR;
        // leave enough room under the render ceiling that it cannot cross it.
        if self.ops.len().0 > crate::kernel::MAX_OPS / 2 {
            return;
        }
        let mut loop_dep: Map<OpId, usize> = Map::default();
        let mut chained: Set<OpId> = Set::default();
        let mut loop_depth = 0;
        let mut op_id = self.head;
        while !op_id.is_null() {
            let depth = match self.at(op_id) {
                Op::Reshape { .. }
                | Op::Pad { .. }
                | Op::Permute { .. }
                | Op::Expand { .. }
                | Op::Flip { .. }
                | Op::Narrow { .. }
                | Op::Source(_)
                | Op::Spirv(_)
                | Op::After { .. }
                | Op::ToDevice { .. }
                | Op::Contiguous { .. }
                | Op::Program { .. }
                | Op::Kernel(_)
                | Op::Placement { .. }
                | Op::Tensor { .. }
                | Op::Variable(_) => {
                    unreachable!()
                }
                Op::GPU(g) => match g.as_ref() {
                    GPUOp::LocalWorkSize(_) | GPUOp::Grid(_) | GPUOp::Params(_) => unreachable!(),
                    GPUOp::Shuffle { value, lane } => loop_dep[value].max(loop_dep[lane]),
                    GPUOp::ShuffleXor { value, mask } => loop_dep[value].max(loop_dep[mask]),
                    GPUOp::SubgroupSync => loop_depth,
                },
                // Graph-only marker, erased at kernelization: never present.
                Op::Detach { .. } => {
                    unreachable!()
                }
                // Effect-only TT ops: pinned like Store/Copy, never hoisted.
                Op::TT(_) => loop_depth,
                Op::PTX(p) => match p.as_ref() {
                    PTXOp::Bytes(_) => unreachable!(),
                    PTXOp::VLdMatrix { src, addr, .. } => loop_dep[src].max(loop_dep[addr]),
                    PTXOp::CvtRni { x, .. } => loop_dep[x],
                    PTXOp::Prmt { a, b, c } => loop_dep[a].max(loop_dep[b]).max(loop_dep[c]),
                    PTXOp::Dp4a { a, b, c } => loop_dep[a].max(loop_dep[b]).max(loop_dep[c]),
                    // Device-lowered PTX is pinned with the loop it feeds.
                    PTXOp::LdMatrix { .. }
                    | PTXOp::CvtaShared { .. }
                    | PTXOp::SharedBase { .. }
                    | PTXOp::LdShared { .. }
                    | PTXOp::StShared { .. } => loop_depth,
                },
                Op::Stack { ops } => {
                    let mut max = 0;
                    for op in ops.iter() {
                        max = max.max(loop_dep[op]);
                    }
                    max
                }
                Op::Index { vec, .. } => loop_dep[vec],
                Op::Loop { .. } => {
                    loop_depth += 1;
                    loop_depth
                }
                Op::EndLoop => {
                    loop_depth -= 1;
                    loop_depth
                }
                Op::Unary { x, .. } | Op::Cast { x, .. } | Op::Bitcast { x, .. } | Op::Reduce { x, .. } => loop_dep[x],
                Op::Binary { x, y, bop } => {
                    if bop.is_commutative() && bop.is_associative() {
                        for child in [*x, *y] {
                            if matches!(self.at(child), Op::Binary { bop: child_bop, .. } if child_bop == bop) {
                                chained.insert(child);
                            }
                        }
                    }
                    loop_dep[x].max(loop_dep[y])
                }
                Op::Select { cond, if_true, if_false } => loop_dep[cond].max(loop_dep[if_true]).max(loop_dep[if_false]),
                Op::Range { .. }
                | Op::Barrier
                | Op::Load { .. }
                | Op::Store { .. }
                | Op::Copy { .. }
                | Op::Const(_)
                | Op::Dim { .. }
                | Op::Param { .. }
                | Op::Storage { .. } => loop_depth,
                // A pure value like any other: its depth is its operands'.
                Op::Wmma { a, b, c, .. } => loop_dep[a].max(loop_dep[b]).max(loop_dep[c]),
            };
            loop_dep.insert(op_id, depth);
            op_id = self.next_op(op_id);
        }

        let mut op_id = self.head;
        'a: while !op_id.is_null() {
            let next = self.next_op(op_id);
            if let &Op::Binary { bop, .. } = self.at(op_id) {
                if !bop.is_commutative() || !bop.is_associative() || chained.contains(&op_id) {
                    op_id = next;
                    continue 'a;
                }

                // Get all the leafs
                let mut params = vec![op_id];
                let mut chain = Vec::new();
                while let Some(param) = params.pop() {
                    if let &Op::Binary { x, y, bop: t_bop } = self.at(param)
                        && t_bop == bop
                    {
                        params.push(x);
                        params.push(y);
                        continue;
                    }
                    chain.push(param);
                    // We have to be somewhat reasonabe about those chains
                    if chain.len() > 20 {
                        op_id = next;
                        continue 'a;
                    }
                }
                if chain.len() < 2 || chain.windows(2).all(|w| (loop_dep[&w[0]], w[0]) <= (loop_dep[&w[1]], w[1])) {
                    op_id = next;
                    continue 'a;
                }
                chain.sort_by_key(|&id| (loop_dep[&id], id));

                // Rebuild chain
                let mut prev_acc = chain[0];
                let mut j = 1;
                while j < chain.len() - 1 {
                    let op = Op::Binary { x: chain[j], y: prev_acc, bop };
                    let new_acc = self.insert_before(op_id, op);
                    prev_acc = new_acc;
                    j += 1;
                }
                self.ops[op_id].op = Op::Binary { x: chain[j], y: prev_acc, bop };
            }
            op_id = next;
        }

        self.verify();
    }

    /// Hoist loop-invariant computations outside loops.
    ///
    /// This method identifies computations that are invariant within
    /// loops and moves them outside the loop to reduce redundant
    /// computations and improve performance.
    pub fn loop_invariant_code_motion(&mut self) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("loop_invariant_code_motion");
        let mut endloop_is = Vec::new();
        let mut loop_id = self.tail;
        while !loop_id.is_null() {
            if *self.at(loop_id) == Op::EndLoop {
                endloop_is.push(loop_id);
            }
            if let &Op::Loop { len } = self.at(loop_id) {
                let endloop_id = endloop_is.pop().unwrap();
                // Boolean loops are conditionals: hoisting their body out
                // would execute it unconditionally. Only counted loops hoist
                // (top-level conditionals never hoisted before either).
                // The pop above still runs so enclosing loops pair correctly.
                if self.dtype(len) == DType::Bool {
                    loop_id = self.prev_op(loop_id);
                    continue;
                }
                let mut op_ids_in_loop = Set::default();
                op_ids_in_loop.insert(loop_id); // Loop op is the primary op that breaks LICM

                // Scan the loop once for effects that block load hoisting: any
                // write through a param can alias a read-only param, and an
                // unknown effect (barrier, TT, shared PTX) may write memory.
                // Storage writes are tracked by their exact OpId so a register
                // accumulator load is never hoisted out of the loop that stores it.
                let mut writes_param = false;
                let mut unknown_effect = false;
                let mut written_storages: Set<OpId> = Set::default();
                let mut scan = self.next_op(loop_id);
                while scan != endloop_id {
                    match *self.at(scan) {
                        Op::Store { dst, .. } | Op::Copy { dst, .. } => match *self.at(dst) {
                            Op::Param { .. } => writes_param = true,
                            Op::Storage { .. } => {
                                written_storages.insert(dst);
                            }
                            _ => unknown_effect = true,
                        },
                        Op::Load { .. } => {}
                        Op::Source(_) | Op::Spirv(_) => unknown_effect = true,
                        Op::GPU(ref g) => match g.as_ref() {
                            GPUOp::Shuffle { .. } | GPUOp::ShuffleXor { .. } => {}
                            GPUOp::LocalWorkSize(_) | GPUOp::Grid(_) | GPUOp::Params(_) | GPUOp::SubgroupSync => {
                                unknown_effect = true;
                            }
                        },
                        ref op if op.is_effect() => unknown_effect = true,
                        _ => {}
                    }
                    scan = self.next_op(scan);
                }

                let mut op_id = loop_id;
                while op_id != endloop_id {
                    let next_op_id = self.next_op(op_id);

                    // Memory loads hoist only when the loop cannot change the
                    // value they read: a read-only global/variable load with no
                    // param write or opaque effect in the loop, or a storage load
                    // whose storage has no store/copy in the loop. Structural and
                    // other effect ops stay where they are; every pure value whose
                    // operands stay outside the loop hoists.
                    let hoistable = match *self.at(op_id) {
                        Op::Load { src, .. } => match *self.at(src) {
                            Op::Param { kind: ParamKind::Global | ParamKind::Variable, .. } => !writes_param && !unknown_effect,
                            Op::Storage { .. } => !unknown_effect && !written_storages.contains(&src),
                            _ => false,
                        },
                        ref op => !op.is_effect() && !matches!(op, Op::Loop { .. } | Op::EndLoop | Op::Storage { .. }),
                    };
                    if hoistable && self.at(op_id).parameters().all(|p| !op_ids_in_loop.contains(&p)) {
                        self.move_op_before(op_id, loop_id);
                    } else {
                        op_ids_in_loop.insert(op_id);
                    }

                    op_id = next_op_id;
                }
            }
            loop_id = self.prev_op(loop_id);
        }

        self.verify();
    }
}
