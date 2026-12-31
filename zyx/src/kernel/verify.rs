// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

use std::ops::RangeInclusive;

use crate::{
    DType, Map, Set,
    dtype::Constant,
    kernel::{BOp, GPUOp, IDX_T, Kernel, MemScope, Op, OpId, PTXOp, ParamKind, RangeKind, TTOp, UOp},
    shape::Dim,
};

impl Kernel {
    /// Verify the kernel IR.
    ///
    /// Validates that the kernel has correct operation ordering
    /// (no uses before declarations) and proper data type propagation.
    /// This is an internal method used during kernel compilation.
    pub fn verify(&self) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("verify");
        // A kernel above the render limit is not a kernel: every backend
        // refuses it (`render_*: kernel exceeds MAX_OPS op render limit`), and
        // by then a pass has already produced a state whose size makes the
        // epilogue superlinear in the op count — which is how a search grinds
        // for hours instead of failing. Checked *above* the debug bail so it
        // also fires in release; this is a hard invariant, not a debug
        // assertion.
        let n_ops = self.ops.len().0;
        if n_ops > crate::kernel::MAX_OPS {
            panic!("kernel IR has {n_ops} ops, above the {} -op render limit", crate::kernel::MAX_OPS);
        }
        if !cfg!(debug_assertions) {
            return;
        }
        // A kernel carrying hand-written backend source is the renderer's own
        // descriptor: the body is in the source, not in the ops, so the SSA
        // and dataflow invariants below have nothing to describe.
        if self.ops_in_order().any(|op| matches!(op, Op::Source(_))) {
            return;
        }
        // Past the Tenstorrent phase boundary the IR is native: a value is a
        // DST tile, a `[32]` vector is only a shape carrier, and row ops own
        // their results. None of the generic SSA/shape invariants below
        // describe that form; `tt_verify` is its checker.
        if self.dev_info.as_ref().is_some_and(|d| d.tenstorrent)
            && self.iter_unordered().any(|(_, op)| matches!(op, Op::TT(TTOp::EndReader)))
        {
            return;
        }

        // Detect the kernel's linearization state from its stores — the rule
        // that always holds: a pre-linearize store writes a whole view and
        // carries a NULL index; linearization gives every store its index
        // expression. The destination node says nothing about the stage: a
        // pre-linearize store may write through a movement chain (a narrow
        // assign). (Param shapes can NOT be used for detection: `Variable`
        // params have null shapes even pre-linearization.)
        let mut null_index_stores = 0u32;
        let mut indexed_stores = 0u32;
        let mut has_post_linearize_ops = false;
        let mut has_move_or_reduce = false;
        {
            let mut scan = self.head;
            while !scan.is_null() {
                match self.at(scan) {
                    Op::Placement { .. } | Op::Tensor { .. } | Op::Variable(_) => {
                        todo!("runtime-only op reached kernel verify")
                    }
                    // No compile-time NaN may enter the IR: a folded NaN is
                    // always a bug (invalid folding or invalid input data).
                    Op::Const(c) => {
                        let is_nan = match c {
                            Constant::F32(x) => f32::from_le_bytes(*x).is_nan(),
                            Constant::F64(x) => f64::from_le_bytes(*x).is_nan(),
                            Constant::BF16(x) => u16::from_le_bytes(*x) & 0x7fff > 0x7f80,
                            Constant::F16(x) => {
                                let b = u16::from_le_bytes(*x);
                                b & 0x7c00 == 0x7c00 && b & 0x03ff != 0
                            }
                            _ => false,
                        };
                        if is_nan {
                            self.debug();
                        }
                        debug_assert!(!is_nan, "kernel contains a NaN constant at op {scan:?}");
                    }
                    Op::Store { dst_idx, .. } => {
                        if dst_idx.is_null() {
                            null_index_stores += 1;
                        } else {
                            indexed_stores += 1;
                        }
                    }
                    // A traffic `Copy` is effect-only like a
                    // store: pure-copy kernels have no `Store`.
                    Op::Copy { .. } | Op::TT(TTOp::Copy { .. }) => {
                        indexed_stores += 1;
                    }
                    Op::Load { .. }
                    | Op::Storage { .. }
                    | Op::Range { .. }
                    | Op::Loop { .. }
                    | Op::EndLoop
                    | Op::Index { .. }
                    | Op::Dim { .. }
                    | Op::Barrier
                    | Op::Wmma { .. }
                    | Op::TT(_) => has_post_linearize_ops = true,
                    Op::Permute { .. }
                    | Op::Expand { .. }
                    | Op::Reshape { .. }
                    | Op::Pad { .. }
                    | Op::Narrow { .. }
                    | Op::Flip { .. } => has_move_or_reduce = true,
                    // Params and elementwise/compute ops appear in every
                    // kernel, pre- and post-linearization; they carry no
                    // linearization signal.
                    Op::Param { .. }
                    | Op::Cast { .. }
                    | Op::Bitcast { .. }
                    | Op::Unary { .. }
                    | Op::Binary { .. }
                    // Post-linearize lane-space reduces are legal until the
                    // device epilogue devectorizes them.
                    | Op::Reduce { .. }
                    | Op::Stack { .. }
                    | Op::Select { .. } => {}
                    // The descriptor of a kernel carrying hand-written
                    // source: it has no IR body (the early return above).
                    Op::Source(_) | Op::GPU(_) => {}
                    // Graph-only and post-render ops must never reach
                    // kernel IR at this (pre-render) stage.
                    Op::Spirv(_)
                | Op::After { .. }
                | Op::ToDevice { .. }
                | Op::Contiguous { .. }
                | Op::Program { .. }
                | Op::Kernel(_) => {
                    todo!()
                }
                // PTX-level instructions are IR here (they are not portable
                // enough for the portable op set, but they are still ops the
                // passes see); assembled payloads never reach this stage.
                Op::PTX(p) => match p.as_ref() {
                    PTXOp::Bytes(_) => todo!("assembled PTX payload in kernel IR"),
                    PTXOp::VLdMatrix { .. }
                    | PTXOp::CvtRni { .. }
                    | PTXOp::Prmt { .. }
                    | PTXOp::Dp4a { .. } => {}
                    // Device-lowered PTX: its operands are ordinary values and
                    // its addresses are not element indices, so the generic
                    // index/shape rules do not apply. Verification is for
                    // general IR, not for the specialized form.
                    PTXOp::LdMatrix { .. }
                    | PTXOp::CvtaShared { .. }
                    | PTXOp::SharedBase { .. }
                    | PTXOp::LdShared { .. }
                    | PTXOp::StShared { .. } => {}
                },
                    // Graph-only marker, erased at kernelization: never present.
                    Op::Detach { .. } => {
                        todo!()
                    }
                }
                scan = self.next_op(scan);
            }
        }
        debug_assert!(null_index_stores + indexed_stores > 0, "kernel must contain at least one store");
        if null_index_stores > 0 && indexed_stores > 0 {
            println!("Invalid mixed kernel: stores with both NULL and actual indices.");
            self.debug();
            panic!();
        }

        // Verify param/storage ordering: global params (RO) → GlobalMut params → local storages → everything else.
        // Only meaningful post-linearization; skipped for pre-linearize DAGs.
        if null_index_stores == 0 {
            debug_assert!(!has_move_or_reduce, "post-linearize kernel must not contain Move/graph-shape ops");
            #[derive(PartialEq, Eq)]
            #[allow(dead_code)]
            enum Phase {
                GlobalRo,
                GlobalRw,
                LocalRo,
                LocalRw,
                Done,
            }
            let mut phase = Phase::GlobalRo;
            // A tiled device keeps its params' shapes past linearize, and a
            // shape is an operand of its param: it must be declared before it,
            // which puts the shape's dependencies ahead of the params. That
            // prefix is metadata, not kernel preamble, so it does not close
            // the RO-param phase.
            let mut shape_deps: Set<OpId> = Set::default();
            for (_op_id, node) in self.iter_unordered() {
                if let Op::Param { shape, .. } = node {
                    let mut stack = vec![*shape];
                    while let Some(id) = stack.pop() {
                        if id.is_null() || !shape_deps.insert(id) {
                            continue;
                        }
                        stack.extend(self.ops[id].op.parameters());
                    }
                }
            }
            let mut scan = self.head;
            while !scan.is_null() {
                // A pure scalar constant is not a buffer argument: it may sit
                // in front of the params (a shape's dependencies are one such
                // prefix).
                if shape_deps.contains(&scan) || matches!(self.at(scan), Op::Const(_)) {
                    scan = self.next_op(scan);
                    continue;
                }
                match self.at(scan) {
                    Op::Param { kind, .. } => match kind {
                        ParamKind::Variable | ParamKind::Global => {
                            if phase != Phase::GlobalRo {
                                println!("Global read-only params must come first.");
                                self.debug();
                                panic!();
                            }
                        }
                        ParamKind::GlobalMut => {
                            if phase == Phase::GlobalRo {
                                phase = Phase::GlobalRw;
                            }
                            if phase != Phase::GlobalRw {
                                println!("Global read-write params must come before local storages.");
                                self.debug();
                                panic!();
                            }
                        }
                    },
                    Op::Storage { scope: MemScope::Local, .. } | Op::Storage { scope: MemScope::Circular, .. } => {
                        // Relaxed: a Local storage may appear anywhere (e.g.
                        // custom kernels emit ranges/consts before planning
                        // smem tiles), so no ordering panic here.
                        if phase != Phase::LocalRw {
                            phase = Phase::LocalRw;
                        }
                    }
                    _ => {
                        if phase != Phase::Done {
                            phase = Phase::Done;
                        }
                    }
                }
                scan = self.next_op(scan);
            }
        } else {
            // Pre-linearize DAG: no lowered memory/control ops may exist.
            debug_assert!(!has_post_linearize_ops, "pre-linearize kernel must not contain Load/Copy/Storage/Loop ops");
        }

        let mut stack = Vec::new();
        stack.push(Set::default());
        let check = |op_id, x: OpId, stack: &[Set<OpId>]| {
            if !stack.iter().any(|set| set.contains(&x)) {
                println!("{op_id} {:?} uses {x} -> {:?} before declaration.", self.ops[op_id].op, self.ops[x].op);
                self.debug();
                panic!();
            }
        };

        let mut gids = Set::default();
        // Local axis -> length. Several local ranges may share an axis (they
        // are the same hardware thread id); their declared lengths must agree.
        let mut lids: Map<u32, u32> = Map::default();

        let mut params: Map<OpId, ParamKind> = Map::default();
        let mut storages: Map<OpId, (MemScope, Dim)> = Map::default();

        let mut op_id = self.head;
        let mut prev: OpId;
        let mut dtypes: Map<OpId, DType> = Map::default();
        // Value shapes for the access checks below: single map
        // computation up front, never `Kernel::shape` (which is a
        // check-free accessor, not a verifier).
        let (shapes, _) = self.compute_dtypes_and_rcs();
        while !op_id.is_null() {
            match self.ops[op_id].op {
                Op::Placement { .. } | Op::Tensor { .. } | Op::Variable(_) => {
                    todo!("runtime-only op reached kernel verify")
                }
                Op::Store { dst, dst_idx, src: x } => {
                    check(op_id, dst, &stack);
                    check(op_id, x, &stack);
                    match self.at(dst) {
                        // Pre-linearize whole-view write: no index.
                        Op::Param { .. } => {
                            if dst_idx.is_null() {
                                // Pre-linearize write to a bare Param,
                                // whole view: no index.
                                // Post-linearize scalar checks now.
                            } else {
                                // Post-linearize element write into a
                                // global-mut Param: index required.
                                debug_assert_eq!(dtypes[&dst_idx], IDX_T, "store index must be {IDX_T}");
                                check(op_id, dst_idx, &stack);
                            }
                        }
                        // Pre-linearize whole-view write through a movement
                        // view (a narrow assign into a slice of the buffer):
                        // the destination names the buffer through the view,
                        // so there is no index to check yet.
                        Op::Narrow { .. }
                        | Op::Pad { .. }
                        | Op::Reshape { .. }
                        | Op::Expand { .. }
                        | Op::Permute { .. }
                        | Op::Flip { .. } => {
                            debug_assert!(dst_idx.is_null(), "a movement destination must be a whole-view store");
                        }
                        Op::Storage { .. } => {
                            if !params.contains_key(&dst) && !storages.contains_key(&dst) {
                                println!("store={op_id} targets unbound variable");
                                self.debug();
                                panic!();
                            }
                            check(op_id, dst, &stack);
                            // A store's access shape (its index expres-
                            // sion's lane shape) must match its src
                            // value's shape: a tile store carries a tile
                            // access and its src must be a tile value (a
                            // scalar stored as a tile is a builder
                            // misuse, not a valid store). A src whose
                            // lanes are a subset of the access lanes is a
                            // broadcast (one value written to every lane
                            // address sharing its lanes): every unroll
                            // node in the source's dependency set must appear
                            // in the index's, and (both dim lists sorted
                            // ascending by axis) the src dims must form a
                            // subsequence of the access dims.
                            let src_shape = shapes[&x].1.clone();
                            if !dst_idx.is_null() {
                                let access_shape = shapes[&dst_idx].1.clone();
                                // A value produced by an instruction that
                                // *consumes* its operand lanes (the mma reads
                                // its `a`/`b` slots itself) carries the store's
                                // access shape whatever lanes its operands
                                // name, so it is not held to the subset rule.
                                let instruction = matches!(self.ops[x].op, Op::Wmma { .. } | Op::PTX(_) | Op::GPU(_));
                                // Scalar src broadcasts to any access.
                                let mut subset = instruction || src_shape == access_shape || src_shape.is_empty();
                                if !subset && !src_shape.is_empty() {
                                    let mut src_seen = Set::default();
                                    let mut src_unrolls = Set::default();
                                    let mut stack = vec![x];
                                    while let Some(id) = stack.pop() {
                                        if !src_seen.insert(id) {
                                            continue;
                                        }
                                        if matches!(self.ops[id].op, Op::Dim { .. }) {
                                            src_unrolls.insert(id);
                                        }
                                        stack.extend(self.ops[id].op.parameters());
                                    }
                                    let mut idx_seen = Set::default();
                                    let mut idx_unrolls = Set::default();
                                    stack = vec![dst_idx];
                                    while let Some(id) = stack.pop() {
                                        if !idx_seen.insert(id) {
                                            continue;
                                        }
                                        if matches!(self.ops[id].op, Op::Dim { .. }) {
                                            idx_unrolls.insert(id);
                                        }
                                        stack.extend(self.ops[id].op.parameters());
                                    }
                                    let mut rest = access_shape.iter();
                                    subset = src_unrolls.iter().all(|u| idx_unrolls.contains(u))
                                        && src_shape.iter().all(|d| rest.any(|e| e == d));
                                }
                                if !subset {
                                    println!("store={op_id} access index {dst_idx:?} does not match src {x} shape {src_shape:?}");
                                    self.debug();
                                    panic!();
                                }
                            }
                            debug_assert!(!dst_idx.is_null(), "storage store without index");
                            debug_assert_eq!(dtypes[&dst_idx], IDX_T, "store index must be {IDX_T}");
                            check(op_id, dst_idx, &stack);
                        }
                        _ => {
                            println!("store={op_id} dst is not a Param or Storage");
                            self.debug();
                            panic!();
                        }
                    }
                    dtypes.insert(op_id, dtypes[&x]);
                }
                Op::Cast { x, dtype } => {
                    check(op_id, x, &stack);
                    dtypes.insert(op_id, dtype);
                }
                Op::Bitcast { x, dtype } => {
                    check(op_id, x, &stack);
                    dtypes.insert(op_id, dtype);
                }
                Op::Reduce { x, reduce_axis, .. } => {
                    // Lane-space reduce: a value op whose operands are the
                    // reduced value and the axis expression naming the
                    // reduced lane space.
                    check(op_id, x, &stack);
                    check(op_id, reduce_axis, &stack);
                    dtypes.insert(op_id, dtypes[&x]);
                }
                Op::TT(TTOp::Unpacr { src, .. }) => {
                    // Native unpack: a CB in, a Src bank out.
                    check(op_id, src, &stack);
                    if !matches!(self.at(src), Op::Storage { scope: MemScope::Circular, .. }) {
                        println!("tt unpacr op={op_id} src {src} is not a Circular storage");
                        self.debug();
                        panic!();
                    }
                    dtypes.insert(op_id, dtypes[&src]);
                }
                Op::TT(TTOp::Setrwc { dst }) => {
                    // The accumulator is a DST row of an existing storage.
                    check(op_id, dst, &stack);
                    if !matches!(self.at(dst), Op::Storage { scope: MemScope::Register, .. }) {
                        println!("tt setrwc op={op_id} dst {dst} is not a Register storage");
                        self.debug();
                        panic!();
                    }
                    dtypes.insert(op_id, dtypes[&dst]);
                }
                Op::TT(TTOp::Setadczw { .. })
                | Op::TT(TTOp::Setadcx { .. })
                | Op::TT(TTOp::Zeroacc { .. })
                | Op::TT(TTOp::Mvmul { .. })
                | Op::TT(TTOp::Setc16 { .. })
                | Op::TT(TTOp::Setcfg { .. })
                | Op::TT(TTOp::Post { .. })
                | Op::TT(TTOp::Wait { .. })
                | Op::TT(TTOp::WaitBelowMax { .. })
                | Op::TT(TTOp::Semset { .. })
                | Op::TT(TTOp::SfpConst(_))
                | Op::TT(TTOp::Sfp(_))
                | Op::TT(TTOp::Replay { .. })
                | Op::TT(TTOp::Unpack(_))
                | Op::TT(TTOp::Math(_))
                | Op::TT(TTOp::Pack(_))
                | Op::TT(TTOp::Reader(_))
                | Op::TT(TTOp::Writer(_))
                | Op::TT(TTOp::ReserveBack { .. })
                | Op::TT(TTOp::PushBack { .. })
                | Op::TT(TTOp::WaitFront { .. })
                | Op::TT(TTOp::PopFront { .. }) => {}
                Op::TT(TTOp::SfpLoad(ref load)) => {
                    check(op_id, load.slot, &stack);
                    dtypes.insert(op_id, dtypes[&load.slot]);
                }
                Op::TT(TTOp::SfpStore(ref store)) => {
                    check(op_id, store.slot, &stack);
                    dtypes.insert(op_id, dtypes[&store.slot]);
                }
                Op::TT(TTOp::Sfpu { a, b, slot, .. }) => {
                    // Native SFPU: DST inputs and DST result.
                    for &f in &[a, b] {
                        if f.is_null() {
                            continue;
                        }
                        check(op_id, f, &stack);
                        if !matches!(self.at(f), Op::Storage { scope: MemScope::Register, .. }) {
                            println!("tt sfpu op={op_id} operand {f} is not a Register storage");
                            self.debug();
                            panic!();
                        }
                    }
                    check(op_id, slot, &stack);
                    if !matches!(self.at(slot), Op::Storage { scope: MemScope::Register, .. }) {
                        println!("tt sfpu op={op_id} slot {slot} is not a Register storage");
                        self.debug();
                        panic!();
                    }
                    dtypes.insert(op_id, dtypes[&a]);
                }
                Op::TT(TTOp::Copy { src, src_idx, dst, dst_idx, bytes }) => {
                    // Lowered traffic copy: DRAM param or Circular
                    // storage sides, unroll-free scalar indices,
                    // explicit non-zero size. No value produced.
                    for &f in &[src, src_idx, dst, dst_idx] {
                        check(op_id, f, &stack);
                    }
                    if !matches!(
                        self.at(src),
                        Op::Param { kind: ParamKind::Global | ParamKind::GlobalMut, .. }
                            | Op::Storage { scope: MemScope::Circular, .. }
                            | Op::Storage { scope: MemScope::Register, .. }
                            // A transfer page: the pure-copy kernel's L1 span.
                            | Op::Storage { scope: MemScope::Local, .. }
                    ) {
                        println!("tt copy op={op_id} has non-traffic src {src:?}");
                        self.debug();
                        panic!();
                    }
                    let src_is_register = matches!(self.at(src), Op::Storage { scope: MemScope::Register, .. });
                    let dst_is_register = matches!(self.at(dst), Op::Storage { scope: MemScope::Register, .. });
                    if !matches!(
                        self.at(dst),
                        Op::Param { kind: ParamKind::GlobalMut, .. }
                            | Op::Storage { scope: MemScope::Circular, .. }
                            | Op::Storage { scope: MemScope::Register, .. }
                            // A transfer page: the pure-copy kernel's L1 span.
                            | Op::Storage { scope: MemScope::Local, .. }
                    ) {
                        println!("tt copy op={op_id} has non-traffic dst {dst:?}");
                        self.debug();
                        panic!();
                    }
                    // CB->DST is the unpack, DST->CB is the pack; DRAM only
                    // lands in a CB, so a Register never touches a Param.
                    if dst_is_register && !matches!(self.at(src), Op::Storage { scope: MemScope::Circular, .. }) {
                        println!("tt copy op={op_id} unpacks from non-CB src {src:?}");
                        self.debug();
                        panic!();
                    }
                    if src_is_register && !matches!(self.at(dst), Op::Storage { scope: MemScope::Circular, .. }) {
                        println!("tt copy op={op_id} packs into non-CB dst {dst:?}");
                        self.debug();
                        panic!();
                    }
                    for &i in &[src_idx, dst_idx] {
                        if self.contains_unroll(i) {
                            println!("tt copy op={op_id} indexes with lanes at {i:?}");
                            self.debug();
                            panic!();
                        }
                    }
                    if bytes == 0 {
                        println!("tt copy op={op_id} has zero size");
                        self.debug();
                        panic!();
                    }
                }
                Op::TT(TTOp::EndReader)
                | Op::TT(TTOp::EndCompute)
                | Op::TT(TTOp::DmRead(_))
                | Op::TT(TTOp::DmWrite(_))
                | Op::TT(TTOp::DmReadTransposed(_))
                | Op::TT(TTOp::DmReadBroadcastCol(_))
                | Op::TT(TTOp::DmFill(_))
                | Op::TT(TTOp::DmCopyWords(_))
                | Op::TT(TTOp::DmIndexPick(_))
                | Op::TT(TTOp::DmKernel(_))
                | Op::TT(TTOp::DmWait)
                | Op::TT(TTOp::TensixGrid(_)) => {}
                Op::Unary { x, .. }
                | Op::Permute { x, .. }
                | Op::Pad { x, .. }
                | Op::Expand { x, .. }
                | Op::Reshape { x, .. }
                | Op::Flip { x, .. }
                | Op::Narrow { x, .. } => {
                    check(op_id, x, &stack);
                    dtypes.insert(op_id, dtypes[&x]);
                }
                Op::Binary { x, y, bop } => {
                    check(op_id, x, &stack);
                    check(op_id, y, &stack);
                    // C-like promotion: F16 x F32 -> F32. A tile matmul is
                    // typed by its inputs (F16) but holds F32 under 32-bit
                    // DST, and the emitted add_binary_tile is F32-correct.
                    let dtype = match (dtypes[&x], dtypes[&y]) {
                        (DType::F16, DType::F32) | (DType::F32, DType::F16) => DType::F32,
                        (dx, dy) if dx == dy => dx,
                        _ => {
                            println!(
                                "Binary dtype mismatch on op={op_id}: x={x:?} {:?} y={y:?} {:?} bop={bop:?}",
                                dtypes[&x], dtypes[&y]
                            );
                            self.debug();
                            panic!();
                        }
                    };
                    if bop.returns_bool() {
                        dtypes.insert(op_id, DType::Bool);
                    } else {
                        dtypes.insert(op_id, dtype);
                    }
                    // A binary's dtype compatibility is checked above;
                    // shape compatibility is the passes' own business
                    // (symbolic checks happen at tensor level, never in
                    // the kernel), so no shape proof is forced here.
                }
                Op::Select { cond, if_true, if_false } => {
                    check(op_id, cond, &stack);
                    check(op_id, if_true, &stack);
                    check(op_id, if_false, &stack);
                    if dtypes[&cond] != DType::Bool {
                        println!("Select cond must be bool on op={op_id}.");
                        self.debug();
                        panic!();
                    }
                    // Both arms must share the value dtype (no promotion:
                    // select is not arithmetic); result is that dtype.
                    if dtypes[&if_true] != dtypes[&if_false] {
                        println!(
                            "Select arm dtype mismatch on op={op_id}: if_true={} ({:?}) if_false={} ({:?}).",
                            dtypes[&if_true], self.ops[if_true].op, dtypes[&if_false], self.ops[if_false].op
                        );
                        self.debug();
                        panic!();
                    }
                    dtypes.insert(op_id, dtypes[&if_true]);
                }
                Op::Stack { ref ops } => {
                    let dtype = dtypes[&ops[0]];
                    for &x in ops.iter() {
                        check(op_id, x, &stack);
                        if dtypes[&x] != dtype {
                            println!("Vectorize dtype mismatch on op={op_id}.");
                            self.debug();
                            panic!();
                        }
                    }
                    dtypes.insert(op_id, dtype);
                }
                Op::Index { vec, .. } => {
                    let dtype = dtypes[&vec];
                    dtypes.insert(op_id, dtype);
                }
                Op::Wmma { c, a, b, .. } => {
                    let dtype = dtypes[&c];
                    check(op_id, c, &stack);
                    check(op_id, a, &stack);
                    check(op_id, b, &stack);
                    if dtypes[&a] != dtypes[&b] {
                        println!("MMA dtype mismatch on op={op_id}.");
                        self.debug();
                        panic!();
                    }
                    dtypes.insert(op_id, dtype);
                }
                Op::Const(v) => {
                    dtypes.insert(op_id, v.dtype());
                }
                Op::Dim { len, .. } => {
                    dtypes.insert(op_id, IDX_T);
                    debug_assert!(
                        self.resolve_const(len).and_then(Constant::as_dim).map_or(true, |len| len > 0),
                        "unroll with zero lanes"
                    );
                }
                Op::Param { dtype, kind, shape, .. } => {
                    params.insert(op_id, kind);
                    dtypes.insert(op_id, dtype);
                    if shape != OpId::NULL {
                        // A param's shape is its own metadata: on a tiled
                        // device (Tenstorrent) it is kept past linearize and
                        // ordered after the param, which is the first thing in
                        // the kernel by the argument-order rule above. It is
                        // not a value the kernel computes, so it is exempt
                        // from the declared-before-use check; its own
                        // dependencies are still checked in their own order.
                        debug_assert!(self.ops.contains_id(shape), "param {op_id} names a deleted shape {shape}");
                    }
                }
                Op::Storage { dtype, scope, len, .. } => {
                    storages.insert(op_id, (scope, len));
                    dtypes.insert(op_id, dtype);
                }
                Op::Load { src, src_idx: index } => {
                    if !params.contains_key(&src) && !storages.contains_key(&src) {
                        println!("load={op_id} is trying to load from unbound variable");
                        self.debug();
                        panic!();
                    }
                    debug_assert_eq!(dtypes[&index], IDX_T, "load index must be {IDX_T}");
                    check(op_id, src, &stack);
                    check(op_id, index, &stack);
                    dtypes.insert(op_id, dtypes[&src]);
                }
                Op::Copy { src, src_idx, dst, dst_idx } => {
                    for &side in &[src, dst] {
                        if !matches!(self.at(side), Op::Param { .. } | Op::Storage { .. }) {
                            println!("copy={op_id} side is not a Param or Storage");
                            self.debug();
                            panic!();
                        }
                        check(op_id, side, &stack);
                    }
                    for &o in &[src_idx, dst_idx] {
                        if !o.is_null() {
                            check(op_id, o, &stack);
                        }
                    }
                    dtypes.insert(op_id, dtypes[&src]);
                }
                Op::Range { axis, kind: scope, .. } => {
                    match scope {
                        RangeKind::Group(len) => {
                            if !gids.insert(axis) {
                                println!("index={op_id} is using {scope} axis={axis} for the second time");
                                self.debug();
                                panic!();
                            }
                            if let Some(d) = self.resolve_const(len).and_then(Constant::as_dim)
                                && d < 0
                            {
                                println!("Group index length resolves to negative constant {d} at op {op_id:?}");
                                self.debug();
                                panic!();
                            }
                            check(op_id, len, &stack);
                        }
                        RangeKind::Local(len) => {
                            // Ranges on one axis are the same hardware thread
                            // id; they may repeat, but must agree on length.
                            if let Some(&prev) = lids.get(&axis) {
                                if prev != len {
                                    println!("index={op_id} reuses local axis={axis} with length {len}, first was {prev}");
                                    self.debug();
                                    panic!();
                                }
                            } else {
                                lids.insert(axis, len);
                            }
                        }
                    }
                    dtypes.insert(op_id, IDX_T);
                }
                Op::Loop { len } => {
                    // Boolean length = conditional (0-or-1 trip): the old
                    // `If` boolean assertion lives here now. Counted loops
                    // keep the negativity check.
                    if self.dtype(len) != DType::Bool
                        && let Some(d) = self.resolve_const(len).and_then(Constant::as_dim)
                        && d < 0
                    {
                        println!("Loop length resolves to negative constant {d} at op {op_id:?}");
                        self.debug();
                        panic!();
                    }
                    check(op_id, len, &stack);
                    stack.push(Set::default());
                    dtypes.insert(op_id, IDX_T);
                }
                Op::EndLoop => {
                    if stack.is_empty() {
                        println!("Endloop without matching loop.");
                        self.debug();
                        panic!();
                    }
                    stack.pop();
                }
                Op::Barrier => {}
                Op::Source(_)
                | Op::Spirv(_)
                | Op::After { .. }
                | Op::ToDevice { .. }
                | Op::Contiguous { .. }
                | Op::Program { .. }
                | Op::Kernel(_) => {
                    todo!()
                }
                Op::GPU(ref g) => match g.as_ref() {
                    GPUOp::LocalWorkSize(_) | GPUOp::Grid(_) | GPUOp::Params(_) => {
                        todo!("GPU launch descriptor in verified kernel IR")
                    }
                    GPUOp::Shuffle { value, lane } => {
                        check(op_id, *value, &stack);
                        check(op_id, *lane, &stack);
                        dtypes.insert(op_id, DType::F16);
                    }
                    GPUOp::ShuffleXor { value, mask } => {
                        check(op_id, *value, &stack);
                        check(op_id, *mask, &stack);
                        let dtype = dtypes[value];
                        dtypes.insert(op_id, dtype);
                    }
                    GPUOp::SubgroupSync => {}
                },
                // PTX-level instruction: `ldmatrix` reads a shared storage at
                // an index and yields `num` 32-bit fragment registers.
                Op::PTX(ref p) => match p.as_ref() {
                    PTXOp::Bytes(_) => todo!(),
                    PTXOp::VLdMatrix { src, addr, .. } => {
                        if !matches!(self.at(*src), Op::Storage { scope: MemScope::Local, .. }) {
                            println!("ldmatrix={op_id} source is not local storage");
                            self.debug();
                            panic!();
                        }
                        check(op_id, *src, &stack);
                        check(op_id, *addr, &stack);
                        dtypes.insert(op_id, DType::U32);
                    }
                    // Device-lowered PTX addresses are byte offsets, not
                    // element indices: nothing to check against the general
                    // index rules, but the result dtype each op carries is
                    // what its users are verified against.
                    PTXOp::LdMatrix { addr, .. } => {
                        check(op_id, *addr, &stack);
                        dtypes.insert(op_id, DType::U32);
                    }
                    PTXOp::CvtaShared { addr } => {
                        check(op_id, *addr, &stack);
                        dtypes.insert(op_id, DType::U64);
                    }
                    PTXOp::SharedBase { buf } => {
                        check(op_id, *buf, &stack);
                        dtypes.insert(op_id, DType::U32);
                    }
                    PTXOp::LdShared { buf, addr } => {
                        check(op_id, *buf, &stack);
                        check(op_id, *addr, &stack);
                        dtypes.insert(op_id, dtypes[buf]);
                    }
                    PTXOp::StShared { buf, addr, src } => {
                        check(op_id, *buf, &stack);
                        check(op_id, *addr, &stack);
                        check(op_id, *src, &stack);
                    }
                    PTXOp::CvtRni { x, dtype } => {
                        check(op_id, *x, &stack);
                        dtypes.insert(op_id, *dtype);
                    }
                    PTXOp::Prmt { a, b, c } => {
                        for x in [*a, *b, *c] {
                            check(op_id, x, &stack);
                        }
                        dtypes.insert(op_id, DType::U32);
                    }
                    PTXOp::Dp4a { a, b, c } => {
                        for x in [*a, *b, *c] {
                            check(op_id, x, &stack);
                        }
                        dtypes.insert(op_id, DType::U32);
                    }
                },
                // Graph-only marker, erased at kernelization: never present.
                Op::Detach { .. } => {
                    todo!()
                }
            }
            stack.last_mut().unwrap().insert(op_id);
            prev = op_id;
            op_id = self.ops[op_id].next;
            if !op_id.is_null() && self.ops[op_id].prev != prev {
                println!("Inconsistency in prev.");
                self.debug();
                panic!()
            }
        }
        if stack.len() != 1 {
            println!("Wrong {} closing endloops.", stack.len());
            self.debug();
            panic!();
        }
        self.check_oob();
    }

    pub(crate) fn check_oob(&self) {
        let mut storages = Map::default();
        let mut op_id = self.head;
        while !op_id.is_null() {
            match *self.at(op_id) {
                Op::Storage { len, .. } => {
                    storages.insert(op_id, len);
                }
                Op::Load { src, src_idx: index, .. } => {
                    let idx_range = Self::get_bounds(index);
                    if let Some(range) = idx_range
                        && let Some(&len) = storages.get(&src)
                        && *range.end() >= len
                    {
                        self.debug();
                        panic!("OOB detected in op {}: index {:?} exceeds buffer length {:?}", op_id, range, len);
                    }
                }
                Op::Store { dst, dst_idx: index, .. } => {
                    let idx_range = Self::get_bounds(index);
                    if let Some(range) = idx_range
                        && let Some(&len) = storages.get(&dst)
                        && *range.start() > len + 1
                    {
                        self.debug();
                        panic!("OOB detected in op {}: index {:?} exceeds buffer length {:?}", op_id, range, len);
                    }
                }
                _ => {}
            }
            op_id = self.ops[op_id].next;
        }
    }
}

/// A linear form over op values: `Σ coeff·op + konst`.
///
/// This is the expression half of [`Kernel::compute_bounds`]: an op keeps its
/// identity instead of being replaced by a number, so `256n - 1` and `256n`
/// differ by the constant one — an inequality that is decidable *without
/// knowing* `n`. That is exactly what an index-recovery chain needs, where a
/// divisor is a product of dims and a numeric interval cannot see the
/// identity (`compute_bounds` bounds a dynamic extent as unknown, correctly:
/// an interval is not an identity).
///
/// A term that is not a dim (a range index, a loaded value) stays a term of
/// its own, so the form is exact for whatever it is asked about: it is the
/// value, not a bound, and `Kernel::form` is what turns it into a bound by
/// replacing the leaves.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub(crate) struct Lin {
    /// Coefficients by op, ascending by `OpId` so equality is structural.
    terms: Vec<(OpId, Dim)>,
    konst: Dim,
}

impl Lin {
    /// A plain number.
    pub(crate) fn constant(v: Dim) -> Self {
        Self { terms: Vec::new(), konst: v }
    }

    /// The value of one op, as a single term.
    pub(crate) fn leaf(op: OpId) -> Self {
        Self { terms: vec![(op, 1)], konst: 0 }
    }

    /// The number this form equals, when it is one.
    pub(crate) fn as_const(&self) -> Option<Dim> {
        self.terms.is_empty().then_some(self.konst)
    }

    pub(crate) fn add(&self, other: &Self) -> Self {
        let (a, b) = (&self.terms, &other.terms);
        let mut terms = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() || j < b.len() {
            match (a.get(i), b.get(j)) {
                (Some(&(x, cx)), Some(&(y, cy))) if x == y => {
                    let coefficient = cx.saturating_add(cy);
                    if coefficient != 0 {
                        terms.push((x, coefficient));
                    }
                    i += 1;
                    j += 1;
                }
                (Some(&(x, cx)), Some(&(y, _))) if x < y => {
                    terms.push((x, cx));
                    i += 1;
                }
                (Some(_), Some(&(y, cy))) => {
                    terms.push((y, cy));
                    j += 1;
                }
                (Some(&(x, cx)), None) => {
                    terms.push((x, cx));
                    i += 1;
                }
                (None, Some(&(y, cy))) => {
                    terms.push((y, cy));
                    j += 1;
                }
                (None, None) => break,
            }
        }
        Self { terms, konst: self.konst.saturating_add(other.konst) }
    }

    pub(crate) fn sub(&self, other: &Self) -> Self {
        self.add(&other.scale(-1))
    }

    pub(crate) fn scale(&self, k: Dim) -> Self {
        if k == 0 {
            return Self::constant(0);
        }
        Self { terms: self.terms.iter().map(|&(op, c)| (op, c.saturating_mul(k))).collect(), konst: self.konst.saturating_mul(k) }
    }

    /// Compare two forms: `Some(ordering)` only when the difference is a
    /// resolved number, `None` when their dimensions differ (conservative —
    /// the caller then proves nothing).
    pub(crate) fn cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        let diff = self.sub(other);
        diff.terms.is_empty().then(|| diff.konst.cmp(&0))
    }

    /// `self >= v`, when the difference is a number.
    pub(crate) fn ge_const(&self, v: Dim) -> bool {
        self.cmp(&Self::constant(v)).is_some_and(|o| o != std::cmp::Ordering::Less)
    }

    /// `self < other`, when the difference is a number.
    pub(crate) fn lt(&self, other: &Self) -> bool {
        self.cmp(other) == Some(std::cmp::Ordering::Less)
    }
}

impl Kernel {
    /// Compute value-range bounds for every operation in the kernel.
    ///
    /// # Invariant
    ///
    /// `compute_bounds` can **never be precise**. It always returns
    /// **conservative (over-approximating)** bounds: for every op, its true
    /// runtime value is contained in `[lb, ub]`. The single guarantee we MUST
    /// uphold is that bounds are **never too tight** — they must never
    /// *under*-approximate the true range. Being wider than reality is always
    /// safe; being tighter than reality is the only forbidden failure mode,
    /// because it would let a constant fold assume a value the op can never take.
    ///
    /// # Why it is always imprecise
    ///
    /// The imprecision is fundamental and expected, not a bug: variables are
    /// bounded **independently**, which ignores *correlations* between them. For
    /// example, `x` and `y` may always satisfy `x <= y` at runtime, but their
    /// independent ranges are derived separately and will overlap / be wider
    /// than the true joint set of reachable values. The resulting range is
    /// therefore wider than reality — that is correct and intended. Precision
    /// can never be recovered without tracking joint constraints, which this
    /// pass deliberately does not do.
    ///
    /// Because the bounds never under-approximate, they are safe to use for
    /// proving a comparison or boolean op is statically constant (if the
    /// conservative range already forces the comparison to one result, that
    /// result holds for every concrete value). They are **NOT** safe for
    /// replacing an op with a specific non-constant value, only for deciding
    /// constant outcomes.
    #[allow(clippy::match_same_arms)]
    pub(crate) fn compute_bounds(&self) -> Map<OpId, (Dim, Dim)> {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("compute_bounds");
        // Single linear walk, O(number of ops). Bounds are ALWAYS conservative
        // (wide): we never narrow from guard conditions and never narrow across
        // scopes, so a single global map suffices — no scope stack, no cloning,
        // no per-op merge. Each op's bound is derived once from its
        // (already-processed) operands. This is intentionally not precise (see
        // the doc comment above): variables are bounded independently and
        // correlations are ignored, so ranges are wider than reality, which is
        // correct and required.
        let mut bounds: Map<OpId, (Dim, Dim)> = Map::default();
        let mut op_id = self.head;
        while !op_id.is_null() {
            match *self.at(op_id) {
                Op::Const(x) => {
                    if let Some(v) = x.as_dim() {
                        bounds.insert(op_id, (v, v));
                    }
                }
                Op::Storage { .. } => {}
                Op::Loop { .. } | Op::Unary { .. } | Op::Cast { .. } | Op::Binary { .. } => {
                    self.rederive_bounds(&mut bounds, op_id);
                }
                Op::Range { kind: scope, .. } => {
                    let len = match scope {
                        RangeKind::Group(len) => self.resolve_const(len).and_then(crate::dtype::Constant::as_dim),
                        RangeKind::Local(len) => Some(i64::from(len)),
                    };
                    // A range index is always non-negative. An unresolved
                    // (dynamic) group length leaves the upper bound unknown,
                    // but the lower bound 0 is still exact; downstream
                    // arithmetic saturates, so `Dim::MAX` cannot wrap into a
                    // false tight range. Without the lower bound every index
                    // derived from a dynamic range loses its range completely.
                    match len {
                        Some(len) => bounds.insert(op_id, (0, len.saturating_sub(1))),
                        None => bounds.insert(op_id, (0, Dim::MAX)),
                    };
                }
                Op::Dim { len, .. } => {
                    // Lane vectors hold exactly 0..len-1. A dynamic length
                    // still has lower bound 0; zero lanes are malformed — leave
                    // them unbounded (conservative) rather than fabricate a range.
                    match self.resolve_const(len).and_then(Constant::as_dim) {
                        Some(len) if len > 0 => {
                            bounds.insert(op_id, (0, len - 1));
                        }
                        Some(_) => {}
                        None => {
                            bounds.insert(op_id, (0, Dim::MAX));
                        }
                    }
                }
                Op::TT(TTOp::Unpacr { src, .. }) => {
                    if let Some(&(xl, xu)) = bounds.get(&src) {
                        bounds.insert(op_id, (xl, xu));
                    }
                }
                Op::TT(TTOp::Setrwc { dst }) => {
                    if let Some(&(xl, xu)) = bounds.get(&dst) {
                        bounds.insert(op_id, (xl, xu));
                    }
                }
                Op::TT(TTOp::Sfpu { a, b, slot, .. }) => {
                    let mut r = None;
                    for f in [a, b, slot] {
                        if f.is_null() {
                            continue;
                        }
                        if let Some(&(xl, xu)) = bounds.get(&f) {
                            r = Some(match r {
                                Some((l, u)) => (xl.min(l), xu.max(u)),
                                None => (xl, xu),
                            });
                        }
                    }
                    if let Some((xl, xu)) = r {
                        bounds.insert(op_id, (xl, xu));
                    }
                }
                Op::Stack { ref ops } => {
                    let mut r = None;
                    for x in ops.iter() {
                        if let Some(&(xl, xu)) = bounds.get(x) {
                            r = Some(match r {
                                Some((l, u)) => (xl.min(l), xu.max(u)),
                                None => (xl, xu),
                            });
                        }
                    }
                    if let Some((xl, xu)) = r {
                        bounds.insert(op_id, (xl, xu));
                    }
                }
                Op::Select { cond, if_true, if_false } => {
                    // A predicate decided by bounds takes its arm's range
                    // outright; otherwise the union (conservative). Program
                    // order guarantees the cond entry is ready here, so a
                    // decided outer guard narrows the whole guarded chain
                    // in this same walk (no second bounds pass needed for
                    // a bounds-clamped index select to collapse).
                    if let Some(&(lo, hi)) = bounds.get(&cond) {
                        if lo == 1 && hi == 1 {
                            if let Some(&b) = bounds.get(&if_true) {
                                bounds.insert(op_id, b);
                            }
                        } else if lo == 0 && hi == 0 {
                            if let Some(&b) = bounds.get(&if_false) {
                                bounds.insert(op_id, b);
                            }
                        } else if let (Some(&(tlo, thi)), Some(&(flo, fhi))) = (bounds.get(&if_true), bounds.get(&if_false)) {
                            bounds.insert(op_id, (tlo.min(flo), thi.max(fhi)));
                        }
                    } else if let (Some(&(tlo, thi)), Some(&(flo, fhi))) = (bounds.get(&if_true), bounds.get(&if_false)) {
                        bounds.insert(op_id, (tlo.min(flo), thi.max(fhi)));
                    }
                }
                _ => {}
            }
            op_id = self.ops[op_id].next;
        }
        bounds
    }
}

/// Which way [`Kernel::form`] reads a leaf: its exact value, its lower bound,
/// or its upper bound.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FormMode {
    Exact,
    Lower,
    Upper,
}

impl Kernel {
    /// The value of `op` as a linear form ([`Lin`]), read in `mode`.
    ///
    /// `Exact` is the value itself and always succeeds — an op that is not
    /// built from constants, sums, differences and constant products stays a
    /// single leaf term. `Lower`/`Upper` replace every leaf by its bound: a
    /// range index is `0` / `len - 1`, and a scalar variable contributes the
    /// range recorded on it ([`Kernel::param_bounds`]), so a dimension —
    /// non-negative, no upper bound — gives `[0, itself]`. `None` means "no
    /// such bound can be expressed", which the caller treats as "nothing
    /// proved".
    ///
    /// This is what a numeric interval cannot do: `256n - 1 < 256n` is decided
    /// from the identity of `n` alone, with no knowledge of its value.
    pub(crate) fn form(&self, op: OpId, mode: FormMode) -> Option<Lin> {
        self.form_within(op, mode, 0)
    }

    fn form_within(&self, op: OpId, mode: FormMode, depth: u32) -> Option<Lin> {
        if depth > 512 {
            return (mode == FormMode::Exact).then(|| Lin::leaf(op));
        }
        let combine = |a: Lin, b: Lin, sub: bool| if sub { a.sub(&b) } else { a.add(&b) };
        let scale = |k: Dim, other: OpId| -> Option<Lin> {
            // The sign of a constant factor decides which end of the other
            // operand's range lands on this end of the product's.
            let inner = match (mode, k >= 0) {
                (FormMode::Exact, _) => FormMode::Exact,
                (FormMode::Lower, true) | (FormMode::Upper, false) => FormMode::Lower,
                (FormMode::Lower, false) | (FormMode::Upper, true) => FormMode::Upper,
            };
            Some(self.form_within(other, inner, depth + 1)?.scale(k))
        };
        match *self.at(op) {
            Op::Const(c) => c.as_dim().map(Lin::constant),
            Op::Cast { x, .. } | Op::Bitcast { x, .. } => self.form_within(x, mode, depth + 1),
            Op::Binary { x, y, bop: BOp::Add } => {
                let a = self.form_within(x, mode, depth + 1)?;
                let b = self.form_within(y, mode, depth + 1)?;
                Some(combine(a, b, false))
            }
            Op::Binary { x, y, bop: BOp::Sub } => {
                let a = self.form_within(x, mode, depth + 1)?;
                let b = self.form_within(y, mode, depth + 1)?;
                Some(combine(a, b, true))
            }
            Op::Binary { x, y, bop: BOp::Mul } => {
                // Only a *literal* constant is a scalar factor: `resolve_const`
                // also answers a `Range` with its extent — the length, not this
                // thread's index value — so `(h % 6)` would resolve to `0` and
                // the whole product to `0`.
                let literal = |id: OpId| match self.at(id) {
                    Op::Const(c) => c.as_dim(),
                    _ => None,
                };
                if let Some(k) = literal(x) {
                    scale(k, y)
                } else if let Some(k) = literal(y) {
                    scale(k, x)
                } else if mode == FormMode::Exact {
                    Some(Lin::leaf(op))
                } else {
                    None
                }
            }
            Op::Binary { x, y, bop: BOp::Mod } => match mode {
                FormMode::Exact => Some(Lin::leaf(op)),
                // `0 <= x % y < y` for a non-negative dividend and a positive
                // divisor. This is the bound a folded recovery chain needs: the
                // remainder of a division by a small extent is below that
                // extent, so the *next* level up can see it fits.
                _ => {
                    let dividend = self.form_within(x, FormMode::Lower, depth + 1)?;
                    let divisor = self.form_within(y, FormMode::Lower, depth + 1)?;
                    if !(dividend.ge_const(0) && divisor.ge_const(1)) {
                        return None;
                    }
                    match mode {
                        FormMode::Lower => Some(Lin::constant(0)),
                        _ => Some(self.form_within(y, FormMode::Exact, depth + 1)?.add(&Lin::constant(-1))),
                    }
                }
            },
            Op::Binary { x, y, bop: BOp::Div } => match mode {
                FormMode::Exact => Some(Lin::leaf(op)),
                // For a non-negative dividend and a positive divisor the
                // quotient stays within the dividend's own range.
                _ => {
                    let dividend = self.form_within(x, FormMode::Lower, depth + 1)?;
                    let divisor = self.form_within(y, FormMode::Lower, depth + 1)?;
                    if !(dividend.ge_const(0) && divisor.ge_const(1)) {
                        return None;
                    }
                    match mode {
                        FormMode::Lower => Some(Lin::constant(0)),
                        _ => self.form_within(x, FormMode::Upper, depth + 1),
                    }
                }
            },
            Op::Range { kind, .. } => match mode {
                FormMode::Exact => Some(Lin::leaf(op)),
                FormMode::Lower => Some(Lin::constant(0)),
                FormMode::Upper => {
                    let len = match kind {
                        RangeKind::Group(len) => len,
                        // A local range's width is an immediate.
                        RangeKind::Local(len) => return Some(Lin::constant(i64::from(len).saturating_sub(1))),
                    };
                    Some(match self.resolve_const(len).and_then(crate::dtype::Constant::as_dim) {
                        Some(len) => Lin::constant(len.saturating_sub(1)),
                        None => Lin::leaf(len).add(&Lin::constant(-1)),
                    })
                }
            },
            Op::Loop { len } => match mode {
                FormMode::Exact => Some(Lin::leaf(op)),
                FormMode::Lower => Some(Lin::constant(0)),
                FormMode::Upper => Some(match self.resolve_const(len).and_then(crate::dtype::Constant::as_dim) {
                    Some(len) => Lin::constant(len.saturating_sub(1)),
                    None => Lin::leaf(len).add(&Lin::constant(-1)),
                }),
            },
            Op::Param { .. } => match mode {
                FormMode::Exact => Some(Lin::leaf(op)),
                _ => self.param_bounds(op).map(|(lo, hi)| match mode {
                    FormMode::Lower => Lin::constant(lo),
                    // An unbounded dimension is exactly itself: that is the
                    // tightest statement available, and the one the identity
                    // proofs need.
                    _ if hi == Dim::MAX => Lin::leaf(op),
                    _ => Lin::constant(hi),
                }),
            },
            _ => (mode == FormMode::Exact).then(|| Lin::leaf(op)),
        }
    }

    fn rederive_bounds(&self, prev: &mut Map<OpId, (Dim, Dim)>, op_id: OpId) {
        match *self.at(op_id) {
            Op::Cast { x, .. } | Op::Bitcast { x, .. } => {
                if let Some(&b) = prev.get(&x) {
                    prev.insert(op_id, b);
                }
            }
            Op::Unary { x, uop } => {
                let Some(&(lo, hi)) = prev.get(&x) else { return };
                let range = match uop {
                    UOp::Not => (1 - hi, 1 - lo),
                    UOp::Neg => (-hi, -lo),
                    UOp::Abs => {
                        if lo >= 0 {
                            (lo, hi)
                        } else if hi <= 0 {
                            (-hi, -lo)
                        } else {
                            (0, hi.max(-lo))
                        }
                    }
                    UOp::BitNot => (!hi, !lo),
                    _ => return,
                };
                prev.insert(op_id, range);
            }
            Op::Select { cond, if_true, if_false } => {
                let if_cond = prev.get(&cond).copied();
                match if_cond {
                    Some((1, 1)) => {
                        if let Some(&b) = prev.get(&if_true) {
                            prev.insert(op_id, b);
                        }
                    }
                    Some((0, 0)) => {
                        if let Some(&b) = prev.get(&if_false) {
                            prev.insert(op_id, b);
                        }
                    }
                    _ => {
                        if let (Some(&(tlo, thi)), Some(&(flo, fhi))) = (prev.get(&if_true), prev.get(&if_false)) {
                            prev.insert(op_id, (tlo.min(flo), thi.max(fhi)));
                        }
                    }
                }
            }
            Op::Binary { x, y, bop } => {
                let Some(&(min_x, max_x)) = prev.get(&x) else { return };
                let Some(&(min_y, max_y)) = prev.get(&y) else { return };
                let range = match bop {
                    // Saturating, never wrapping: an overflow must not
                    // fabricate a small upper bound out of huge ones.
                    BOp::Add => (min_x.saturating_add(min_y), max_x.saturating_add(max_y)),
                    BOp::Sub => (min_x.saturating_sub(max_y), max_x.saturating_sub(min_y)),
                    BOp::Mul => {
                        // The true range is the min/max over the four corner
                        // products; the naive (min_x*min_y, max_x*max_y) is only
                        // valid for non-negative operands and under-approximates
                        // (non-conservative) when signs mix.
                        let p1 = min_x.saturating_mul(min_y);
                        let p2 = min_x.saturating_mul(max_y);
                        let p3 = max_x.saturating_mul(min_y);
                        let p4 = max_x.saturating_mul(max_y);
                        (p1.min(p2).min(p3).min(p4), p1.max(p2).max(p3).max(p4))
                    }
                    BOp::Div | BOp::Mod if min_y == 0 || max_y == 0 => (Dim::MIN, Dim::MAX),
                    BOp::Div => {
                        // x / y over the rectangle: min/max of the four corner
                        // quotients (saturating — a divisor near zero would
                        // otherwise fabricate a tiny bound).
                        let q1 = min_x.saturating_div(min_y);
                        let q2 = min_x.saturating_div(max_y);
                        let q3 = max_x.saturating_div(min_y);
                        let q4 = max_x.saturating_div(max_y);
                        (q1.min(q2).min(q3).min(q4), q1.max(q2).max(q3).max(q4))
                    }
                    BOp::Mod => {
                        // zyx integer remainder has the same sign as the
                        // dividend (truncated division), so `|x % y| < |y|` and
                        // the sign follows `x`. When the dividend is known
                        // non-negative the remainder lies in `[0, |y|-1]`, and
                        // when it is known non-positive in `[-(|y|-1), 0]`.
                        // These are sound (conservative) tightenings of the
                        // sign-agnostic `[-(|y|-1), |y|-1]`.
                        let mag = max_y.unsigned_abs().max(min_y.unsigned_abs());
                        if mag == 0 {
                            (Dim::MIN, Dim::MAX)
                        } else {
                            let m = mag as i64 - 1;
                            if min_x >= 0 {
                                (0, m)
                            } else if max_x <= 0 {
                                (-m, 0)
                            } else {
                                (-m, m)
                            }
                        }
                    }
                    BOp::BitShiftLeft => {
                        let shl = |v: Dim, s: Dim| {
                            let s = s.clamp(0, 63) as u32;
                            (i128::from(v) << s).clamp(i128::from(Dim::MIN), i128::from(Dim::MAX)) as Dim
                        };
                        (shl(min_x, min_y), shl(max_x, max_y))
                    }
                    BOp::BitShiftRight => (min_x >> min_y.clamp(0, 63), max_x >> max_y.clamp(0, 63)),
                    BOp::Pow => {
                        let min_val = if min_y == 0 {
                            1
                        } else if min_x == 0 {
                            0
                        } else {
                            min_x.saturating_pow(min_y.min(u32::MAX as i64) as u32)
                        };
                        let max_val = if max_y == 0 {
                            1
                        } else if max_x == 0 {
                            0
                        } else {
                            max_x.saturating_pow(max_y.min(u32::MAX as i64) as u32)
                        };
                        (min_val, max_val)
                    }
                    BOp::Eq => {
                        let always = (min_x == max_x) && (min_y == max_y) && (min_x == min_y);
                        let maybe = !(max_x < min_y || max_y < min_x || always);
                        let lower = Dim::from(always as u8);
                        let upper = Dim::from((always || maybe) as u8);
                        (lower, upper)
                    }
                    BOp::NotEq => {
                        let always = max_x < min_y || max_y < min_x;
                        let maybe = !(always || min_x == max_x && min_y == max_y && min_x == min_y);
                        let lower = Dim::from(always as u8);
                        let upper = Dim::from((always || maybe) as u8);
                        (lower, upper)
                    }
                    BOp::Cmpgt => {
                        let always = min_x > max_y;
                        let never = max_x <= min_y;
                        let maybe = !always && !never;
                        let lower = Dim::from(always as u8);
                        let upper = Dim::from((always || maybe) as u8);
                        (lower, upper)
                    }
                    BOp::Cmpge => {
                        let always = min_x >= max_y;
                        let never = max_x < min_y;
                        let maybe = !always && !never;
                        let lower = Dim::from(always as u8);
                        let upper = Dim::from((always || maybe) as u8);
                        (lower, upper)
                    }
                    BOp::Cmple => {
                        let always = max_x <= min_y;
                        let never = min_x > max_y;
                        let maybe = !always && !never;
                        let lower = Dim::from(always as u8);
                        let upper = Dim::from((always || maybe) as u8);
                        (lower, upper)
                    }
                    BOp::Cmplt => {
                        let always = max_x < min_y;
                        let never = max_y <= min_x;
                        let maybe = !always && !never;
                        let lower = Dim::from(always as u8);
                        let upper = Dim::from((always || maybe) as u8);
                        (lower, upper)
                    }
                    BOp::And => {
                        let always = (min_x == 1 && max_x == 1) && (min_y == 1 && max_y == 1);
                        let maybe = (max_x >= 1) && (max_y >= 1);
                        (Dim::from(always as u8), Dim::from((always || maybe) as u8))
                    }
                    BOp::Or => {
                        let always = (min_x == 1 && max_x == 1) || (min_y == 1 && max_y == 1);
                        let maybe = (min_x == 1) || (min_y == 1) || (max_x == 1) || (max_y == 1);
                        (Dim::from(always), Dim::from(always || maybe))
                    }
                    BOp::Max => (min_x.max(min_y), max_x.max(max_y)),
                    BOp::BitAnd => (0, max_x.min(max_y)),
                    BOp::BitOr => (min_x | min_y, max_x | max_y),
                    BOp::BitXor => (0, max_x.max(max_y)),
                };
                prev.insert(op_id, range);
            }
            Op::Loop { len } => {
                if let Some(&(_, upper)) = prev.get(&len) {
                    prev.insert(op_id, (0, upper.saturating_sub(1)));
                }
            }
            _ => {}
        }
    }
}

impl Kernel {
    const fn get_bounds(_op_id: OpId) -> Option<RangeInclusive<Dim>> {
        // TODO
        None
    }
}
