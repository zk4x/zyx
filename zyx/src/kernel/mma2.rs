// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! General tensorization: detect a matmul contraction in the linearized scalar
//! IR and emit a warp-level matrix multiply (`Op::Wmma`).
//!
//! The detection is structural and says nothing about what the operands *are*.
//! A contraction is an accumulator that a K loop updates by
//! `acc += x * y`; the instruction variant is the dtypes of `x` and `y`'s
//! values and of the accumulator, and nothing else. Each operand is an
//! arbitrary chain of ops over a global buffer — a bare load, a fused dequant,
//! a broadcast, a transposed view, a batched offset. The chain is *opaque*: it
//! is followed only to recover the affine index one element is read at (so the
//! fill can rebuild it at a tile's coordinates) and the buffer it bottoms out
//! at. It is never analyzed for what it computes — no quantization format, no
//! rescale, no code/scale split, no table.
//!
//! Orientation is a property of the index maps, not a plan flag: the output's
//! own strides name the M and N axes, and whichever operand's view indexes M is
//! A, whichever indexes N is B. A batch or head axis is an ordinary extra index
//! term present in both views — a fixed term the tile grid does not cross, never
//! a special case. A transposed operand is one whose K stride differs from its
//! output stride; the fill reads that off the strides.
//!
//! The epilogue is total: every store whose value depends on the accumulator is
//! collected and rebuilt from the fragment, and a contraction whose accumulator
//! has a reader that cannot be rebuilt is refused rather than emitted wrong.

#![allow(dead_code, unused_imports)] // wired up after the f16 matmuls pass.

use crate::{
    DType, Map, Set,
    backend::{FragAxis, FragMap, MMAVariant},
    dtype::Constant,
    kernel::{
        BOp, Kernel, MemScope, Op, OpId, ParamKind, RangeKind, autotune::Optimization, split::SplitMode,
    },
    shape::Dim,
};

// ---------------------------------------------------------------------------
// Operand views
// ---------------------------------------------------------------------------

/// One side of the product, as the tensorizer sees it: the op producing its
/// value, the affine index an element is read at, that value's dtype (which
/// selects the instruction variant), and the index's affine map. The chain
/// below `value` is opaque — never inspected for meaning, followed only for
/// this index and dtype.
#[derive(Debug, Clone)]
struct View {
    /// The op producing the operand value: a `Load`, or a chain's output.
    value: OpId,
    /// The affine element index the value is read at.
    index: OpId,
    /// The value's dtype — the MMA variant's operand dtype is matched on this.
    dtype: DType,
    /// Affine map of the index: axis var -> (extent, stride); a null key is the
    /// constant offset.
    strides: Map<OpId, (Dim, Dim)>,
}

/// Whether two index ops name the same element (identical, or equal folded
/// constants).
fn same_index(k: &Kernel, a: OpId, b: OpId) -> bool {
    a == b
        || k.resolve_const(a).and_then(Constant::as_dim) == k.resolve_const(b).and_then(Constant::as_dim)
}

/// Every computed op reachable from `value`, in dependency order, leaves
/// (params, storages, constants, ranges, loops, unrolls) excluded — those are
/// referenced, never part of the computed chain.
fn reach(k: &Kernel, value: OpId, seen: &mut Set<OpId>, out: &mut Vec<OpId>) {
    if value.is_null() || !seen.insert(value) {
        return;
    }
    let op = k.at(value);
    let leaf = matches!(
        op,
        Op::Param { .. } | Op::Storage { .. } | Op::Const(_) | Op::Range { .. } | Op::Loop { .. } | Op::EndLoop | Op::Unroll { .. }
    );
    if !leaf {
        for p in op.parameters() {
            reach(k, p, seen, out);
        }
        out.push(value);
    }
}

/// The affine index root of an operand's (opaque) chain: the one index
/// expression every other affine part of the chain is derived from. Among the
/// chain's affine ops it carries the most axis keys, and that maximum must be
/// unique — the chain is rooted at exactly one index over the output and
/// contraction axes.
fn chain_index_root(k: &Kernel, value: OpId) -> Option<OpId> {
    let mut order = Vec::new();
    let mut seen = Set::default();
    reach(k, value, &mut seen, &mut order);
    let keys = |id: OpId| k.get_strides(id).map_or(0, |m| m.keys().filter(|v| !v.is_null()).count());
    let cands: Vec<(usize, OpId)> = order.iter().copied().filter(|&id| keys(id) >= 2).map(|id| (keys(id), id)).collect();
    if cands.is_empty() {
        return None;
    }
    let maxv = cands.iter().map(|(n, _)| *n).max()?;
    let top: Vec<OpId> = cands.iter().filter(|(n, _)| *n == maxv).map(|(_, id)| *id).collect();
    if top.len() != 1 {
        return None;
    }
    let root = top[0];
    if root == value {
        return None;
    }
    Some(root)
}

/// The operand behind one side of the product: its value's dtype and the affine
/// index it is read at, whether it is a bare load or an arbitrary chain. The
/// chain is followed only to this index — never analyzed.
fn operand_view(k: &Kernel, value: OpId) -> Option<View> {
    let index = match k.at(value) {
        Op::Load { src_idx, .. } => *src_idx,
        _ => chain_index_root(k, value)?,
    };
    let strides = k.get_strides(index)?;
    Some(View { value, index, dtype: k.dtype(value), strides })
}

// ---------------------------------------------------------------------------
// Epilogue: totality
// ---------------------------------------------------------------------------

/// Whether `value` reads `acc` (a register storage) anywhere below it.
fn depends_on_acc(k: &Kernel, value: OpId, acc: OpId) -> bool {
    let mut stack = vec![value];
    let mut seen: Set<OpId> = Set::default();
    while let Some(cur) = stack.pop() {
        if cur.is_null() || !seen.insert(cur) {
            continue;
        }
        match k.at(cur) {
            Op::Load { src, .. } if *src == acc => return true,
            Op::Param { .. } | Op::Const(_) | Op::Storage { .. } | Op::Range { .. } | Op::Loop { .. } | Op::Unroll { .. } => {}
            op => stack.extend(op.parameters()),
        }
    }
    false
}

/// The epilogue: every output store that reads the accumulator, with the cast
/// chain between the store's value and the accumulator load (outermost first).
/// Returns `None` — refusing the contraction — when the accumulator has a
/// reader that is not such a store: a value consumed as a scalar outside the
/// epilogue (`silu(acc)`, say), or a store whose value mixes the accumulator
/// with something the fragment scatter cannot reindex. Refusing is total: the
/// kernel is left untouched rather than emitted with a stale reader.
fn epilogue_chains(
    k: &Kernel,
    order: &[OpId],
    users: &Map<OpId, Vec<OpId>>,
    acc: OpId,
    k_protect: &Set<OpId>,
) -> Option<Vec<(OpId, OpId, Vec<DType>)>> {
    let mut out = Vec::new();
    for &id in order {
        let &Op::Store { dst, src, .. } = k.at(id) else { continue };
        // The value reaches the accumulator only through casts/bitcasts.
        let mut chain = Vec::new();
        let mut val = src;
        let mut reached = false;
        loop {
            match k.at(val) {
                Op::Cast { x, dtype } | Op::Bitcast { x, dtype } => {
                    chain.push(*dtype);
                    val = *x;
                }
                Op::Load { src: s, .. } if *s == acc => {
                    reached = true;
                    break;
                }
                _ => break,
            }
        }
        if reached {
            out.push((id, dst, chain));
        }
    }
    if out.is_empty() {
        return None;
    }
    // Totality: every consumer of an accumulator load is a cast/bitcast on the
    // path to one of these stores. Anything else would be left reading a
    // storage whose stores the tiling deletes.
    let store_set: Set<OpId> = out.iter().map(|(s, _, _)| *s).collect();
    // The K loop's own accumulator reads belong to the contraction (its update),
    // which the tiling deletes; they are not epilogue readers. Only reads
    // OUTSIDE the loop must feed an epilogue store.
    let mut stack: Vec<OpId> = order
        .iter()
        .filter(|&&id| !k_protect.contains(&id) && matches!(k.at(id), Op::Load { src, .. } if *src == acc))
        .copied()
        .collect();
    let mut seen: Set<OpId> = Set::default();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        for &u in users.get(&cur).map_or(&[][..], Vec::as_slice) {
            if store_set.contains(&u) {
                continue;
            }
            match k.at(u) {
                Op::Cast { .. } | Op::Bitcast { .. } => stack.push(u),
                _ => return None,
            }
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Contraction detection
// ---------------------------------------------------------------------------

/// One detected matmul: the accumulator and its loop, the two operand views
/// oriented by the output, the variant their dtypes name, and the epilogue.
#[derive(Debug, Clone)]
struct Contraction {
    variant: MMAVariant,
    /// The register accumulator.
    acc: OpId,
    /// Its zero init store (before the K loop).
    init_store: OpId,
    /// The `acc += x * y` store inside the K loop.
    update: OpId,
    /// The K loop the update runs in.
    k_loop: OpId,
    /// The first output store after the loop (the region's exit).
    final_store: OpId,
    /// Every output store reading the accumulator, with its cast chain.
    epilogue: Vec<(OpId, OpId, Vec<DType>)>,
    a: View,
    b: View,
    /// The output's M and N axis ranges.
    m_range: OpId,
    n_range: OpId,
    /// Whole-matmul extents.
    m: Dim,
    n: Dim,
    k: Dim,
    /// The output's row/column strides (from the final store's index).
    c_m: Dim,
    c_n: Dim,
}

/// Scan the IR for matmul contractions. Pure: it reads the IR and mutates
/// nothing, so `apply` sees exactly the IR the detection was derived from.
fn find_contractions(k: &Kernel) -> Vec<Contraction> {
    let info = k.device_info();
    if !info.tensor_cores || info.mma_variants.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<OpId> = Vec::new();
    let mut id = k.head;
    while !id.is_null() {
        order.push(id);
        id = k.next_op(id);
    }
    // Consumers of every op, for the epilogue totality gate.
    let mut users: Map<OpId, Vec<OpId>> = Map::default();
    for &id in &order {
        for p in k.at(id).parameters().filter(|p| !p.is_null()) {
            users.entry(p).or_default().push(id);
        }
    }

    let mut out = Vec::new();
    let mut seen_acc: Set<OpId> = Set::default();
    for (idx, &update) in order.iter().enumerate() {
        // The update: a store of `acc + prod` into a register slot.
        let &Op::Store { dst: acc, dst_idx, src, .. } = k.at(update) else { continue };
        if !matches!(k.at(acc), Op::Storage { scope: MemScope::Register, .. }) || seen_acc.contains(&acc) {
            continue;
        }
        let &Op::Binary { x, y, bop: BOp::Add } = k.at(src) else { continue };
        // Exactly one side is the accumulator read at the stored slot.
        let acc_read = |v: OpId| matches!(k.at(v), Op::Load { src: s, src_idx } if *s == acc && same_index(k, *src_idx, dst_idx));
        let (x_acc, y_acc) = (acc_read(x), acc_read(y));
        if x_acc == y_acc {
            continue;
        }
        let mut prod = if x_acc { y } else { x };
        if let Op::Cast { x: inner, .. } = k.at(prod) {
            prod = *inner;
        }
        let &Op::Binary { x: la, y: lb, bop: BOp::Mul } = k.at(prod) else { continue };
        let (Some(a_view), Some(b_view)) = (operand_view(k, la), operand_view(k, lb)) else { continue };
        eprintln!("[mma2] TMPDBG update+views matched at {update}");

        // The K loop around the update: walk back to the innermost one open.
        let mut depth = 0usize;
        let mut k_loop = OpId::NULL;
        for &lid in order[..idx].iter().rev() {
            match k.at(lid) {
                Op::EndLoop => depth += 1,
                Op::Loop { .. } => {
                    if depth == 0 {
                        k_loop = lid;
                        break;
                    }
                    depth -= 1;
                }
                _ => {}
            }
        }
        if k_loop.is_null() {
            eprintln!("[mma2] TMPDBG no open K loop above {update}");
            continue;
        }
        eprintln!("[mma2] TMPDBG k_loop={k_loop}");
        let Some(loop_pos) = order[..idx].iter().rposition(|&lid| lid == k_loop) else { continue };
        // Its matching EndLoop.
        let mut depth = 0usize;
        let mut end_pos = 0usize;
        for (pos, &lid) in order.iter().enumerate().skip(loop_pos) {
            match k.at(lid) {
                Op::Loop { .. } => depth += 1,
                Op::EndLoop => {
                    depth -= 1;
                    if depth == 0 {
                        end_pos = pos;
                        break;
                    }
                }
                _ => {}
            }
        }
        if end_pos == 0 {
            eprintln!("[mma2] TMPDBG bail: end_pos");
            continue;
        }
        // The accumulator's zero init before the loop.
        let Some(init_store) = order[..idx].iter().rev().copied().find(|&sid| {
            matches!(k.at(sid), Op::Store { dst, src, .. }
                if *dst == acc && matches!(k.at(*src), Op::Const(_)))
        }) else {
            eprintln!("[mma2] TMPDBG bail: init_store");
            continue;
        };
        // The first output store after the loop: an acc read, possibly cast.
        let mut final_store = OpId::NULL;
        for &sid in &order[end_pos + 1..] {
            let Op::Store { src, .. } = k.at(sid) else { continue };
            let mut val = *src;
            while let Op::Cast { x, .. } | Op::Bitcast { x, .. } = k.at(val) {
                val = *x;
            }
            if let Op::Load { src: s, src_idx } = k.at(val)
                && *s == acc
                && same_index(k, *src_idx, dst_idx)
            {
                final_store = sid;
                break;
            }
        }
        if final_store.is_null() {
            eprintln!("[mma2] TMPDBG bail: final_store");
            continue;
        }
        // The epilogue, with totality. The K loop's reads are the contraction's.
        let k_protect: Set<OpId> = order[loop_pos..=end_pos].iter().copied().collect();
        let Some(epilogue) = epilogue_chains(k, &order, &users, acc, &k_protect) else {
            eprintln!("[mma2] TMPDBG bail: epilogue");
            continue;
        };

        // Orientation by the OUTPUT map: C names {m, n}; the operand indexing M
        // is A, the one indexing N is B. This is what admits a transposed or
        // NT operand with no plan flag — the strides say which is which.
        let &Op::Store { dst_idx: c_idx, .. } = k.at(final_store) else { unreachable!() };
        let (Some(c_map), Some(a_map), Some(b_map)) =
            (k.get_strides(c_idx), Some(a_view.strides.clone()), Some(b_view.strides.clone()))
        else {
            eprintln!("[mma2] TMPDBG bail: strides");
            continue;
        };
        let mut c_keys = c_map.iter().filter(|(v, _)| !v.is_null());
        let Some((&cr0, &(_, cs0))) = c_keys.next() else { eprintln!("[mma2] TMPDBG bail: c_keys0"); continue };
        let Some((&cr1, &(_, cs1))) = c_keys.next() else { eprintln!("[mma2] TMPDBG bail: c_keys1"); continue };
        // Row-major C: the row (M) range carries the larger stride.
        let (m_range, n_range) = if cs0 >= cs1 { (cr0, cr1) } else { (cr1, cr0) };
        if m_range == n_range || !a_map.contains_key(&m_range) && !a_map.contains_key(&n_range) {
            eprintln!("[mma2] TMPDBG bail: orient");
            continue;
        }
        // Assign A/B by which output axis each indexes; both must carry K.
        let (a_view, b_view, a_map, b_map) = if a_map.contains_key(&m_range) && b_map.contains_key(&n_range) {
            (a_view, b_view, a_map, b_map)
        } else if a_map.contains_key(&n_range) && b_map.contains_key(&m_range) {
            (b_view, a_view, b_map, a_map)
        } else {
            eprintln!("[mma2] TMPDBG bail: ab_assign");
            continue;
        };
        if !a_map.contains_key(&k_loop) || !b_map.contains_key(&k_loop) {
            eprintln!("[mma2] TMPDBG bail: k_in_map");
            continue;
        }
        // First emission pass reads operands with plain loads; a chain would
        // need its ops re-emitted per fragment slot, so it falls back instead.
        if !matches!(k.at(a_view.value), Op::Load { .. }) || !matches!(k.at(b_view.value), Op::Load { .. }) {
            eprintln!("[mma2] TMPDBG bail: plain_load");
            continue;
        }
        // Each view names exactly its two axes {m,k} / {n,k} plus optional fixed
        // (batch/head) terms; the contraction axis is the K loop.
        let a_axes = a_map.keys().filter(|v| !v.is_null()).count();
        let b_axes = b_map.keys().filter(|v| !v.is_null()).count();
        if a_axes < 2 || b_axes < 2 {
            eprintln!("[mma2] TMPDBG bail: axes a={a_axes} b={b_axes}");
            continue;
        }

        let m_extent = a_map[&m_range].0;
        let k_extent = a_map[&k_loop].0;
        let n_extent = b_map[&n_range].0;
        let c_m = c_map[&m_range].1;
        let c_n = c_map[&n_range].1;
        let c_dtype = match k.at(acc) {
            Op::Storage { dtype, .. } => *dtype,
            _ => continue,
        };

        // One config per device instruction the dtypes and extents fit. The
        // variant is the operand VALUES' dtypes and the accumulator dtype — the
        // chains are never looked past.
        eprintln!(
            "[mma2] TMPDBG candidate: a_dt={:?} b_dt={:?} c_dt={:?} m={} n={} k={}",
            a_view.dtype, b_view.dtype, c_dtype, m_extent, n_extent, k_extent
        );
        for variant in info.mma_variants.iter() {
            if variant.a_dtype != a_view.dtype || variant.b_dtype != b_view.dtype || variant.c_dtype != c_dtype {
                continue;
            }
            let (fm, fn_, fk) = variant.dims.decompose_mnk();
            let (fm, fn_, fk) = (fm as Dim, fn_ as Dim, fk as Dim);
            if m_extent % fm != 0 || n_extent % fn_ != 0 || k_extent % fk != 0 {
                eprintln!("[mma2] TMPDBG bail: extent {}x{}x{} vs {}x{}x{}", m_extent, n_extent, k_extent, fm, fn_, fk);
                continue;
            }
            out.push(Contraction {
                variant: variant.clone(),
                acc,
                init_store,
                update,
                k_loop,
                final_store,
                epilogue: epilogue.clone(),
                a: a_view.clone(),
                b: b_view.clone(),
                m_range,
                n_range,
                m: m_extent,
                n: n_extent,
                k: k_extent,
                c_m,
                c_n,
            });
        }
        seen_acc.insert(acc);
    }
    out
}
// ---------------------------------------------------------------------------
// Enumeration + emission
// ---------------------------------------------------------------------------

/// The tensorize optimization: one config per detected contraction.
#[derive(Debug)]
struct Tensorize {
    contractions: Vec<Contraction>,
}

impl Kernel {
    /// Detect tensor contractions and expose one config per contraction.
    pub fn opt_tensorize2(&self) -> Box<dyn Optimization> {
        let contractions = find_contractions(self);
        eprintln!("[mma2] TMPDBG {} contractions", contractions.len());
        Box::new(Tensorize { contractions })
    }
}

impl Optimization for Tensorize {
    fn nconfigs(&self) -> u64 {
        self.contractions.len() as u64
    }

    fn apply(&self, kernel: &mut Kernel, config: u64) {
        let Some(c) = self.contractions.get(config as usize) else {
            return;
        };
        emit_region(kernel, c);
    }
}

/// Element index of one fragment slot: the lane's `(row, col)` pair from the
/// variant's lane bit-fields, plus the slot's own offset, placed at the block's
/// `(base_row, base_col)` in the view's coordinate space and strided by the
/// view's strides. A field reads `width` bits of the lane id at `shift` and
/// adds `stride` per step — divisor arithmetic, which is how every documented
/// fragment layout is described.
fn frag_index(
    kernel: &mut Kernel,
    map: &FragMap,
    lane: OpId,
    warp_size: u32,
    (base_row, base_col): (OpId, OpId),
    (stride_row, stride_col): (Dim, Dim),
    slot: (i16, i16),
) -> OpId {
    let mut row = kernel.const_idx(0u32);
    for field in map.fields.iter().filter(|f| f.axis == FragAxis::Row) {
        let mut term = lane;
        if field.shift > 0 {
            let d = kernel.const_idx(1u32 << field.shift);
            term = kernel.div(term, d);
        }
        if (1u32 << field.width) < warp_size {
            let w = kernel.const_idx(1u32 << field.width);
            term = kernel.mod_(term, w);
        }
        if field.stride != 1 {
            let s = kernel.const_idx(i64::from(field.stride));
            term = kernel.mul(term, s);
        }
        row = kernel.add(row, term);
    }
    let mut col = kernel.const_idx(0u32);
    for field in map.fields.iter().filter(|f| f.axis == FragAxis::Col) {
        let mut term = lane;
        if field.shift > 0 {
            let d = kernel.const_idx(1u32 << field.shift);
            term = kernel.div(term, d);
        }
        if (1u32 << field.width) < warp_size {
            let w = kernel.const_idx(1u32 << field.width);
            term = kernel.mod_(term, w);
        }
        if field.stride != 1 {
            let s = kernel.const_idx(i64::from(field.stride));
            term = kernel.mul(term, s);
        }
        col = kernel.add(col, term);
    }
    row = kernel.add(row, base_row);
    col = kernel.add(col, base_col);
    if slot.0 != 0 {
        let off = kernel.const_idx(i64::from(slot.0));
        row = kernel.add(row, off);
    }
    if slot.1 != 0 {
        let off = kernel.const_idx(i64::from(slot.1));
        col = kernel.add(col, off);
    }
    if stride_col != 1 {
        let s = kernel.const_idx(stride_col);
        col = kernel.mul(col, s);
    }
    let s = kernel.const_idx(stride_row);
    kernel.mad(row, s, col)
}

/// Emit one contraction as a warp-level tensor-core region: narrow the M/N
/// ranges to the tile grid, run one `wmma` per K step over fragment slots
/// loaded straight from the operand buffers, and scatter the accumulator
/// through the epilogue cast chains. The scalar accumulation is then deleted.
fn emit_region(kernel: &mut Kernel, c: &Contraction) {
    eprintln!("[mma2] TMPDBG emit_region m={} n={} k={}", c.m, c.n, c.k);
    let v = &c.variant;
    let (fm, fn_, fk) = v.dims.decompose_mnk();
    let (fm, fn_, fk) = (fm as u16, fn_ as u16, fk as u16);
    let warp_size = kernel.device_info().warp_size as u32;

    // The operand buffers (detection guarantees plain loads) and the view
    // strides: A is indexed (m, k), B (n, k).
    let a_buf = match kernel.at(c.a.value) {
        Op::Load { src, .. } => *src,
        _ => unreachable!("detection gates operands to plain loads"),
    };
    let b_buf = match kernel.at(c.b.value) {
        Op::Load { src, .. } => *src,
        _ => unreachable!("detection gates operands to plain loads"),
    };
    let a_m = c.a.strides[&c.m_range].1;
    let a_k = c.a.strides[&c.k_loop].1;
    let b_n = c.b.strides[&c.n_range].1;
    let b_k = c.b.strides[&c.k_loop].1;

    // Narrow the M/N ranges to the tile grid: each block owns one tile.
    for (range, len) in [(c.m_range, c.m / Dim::from(fm)), (c.n_range, c.n / Dim::from(fn_))] {
        let len_op = kernel.insert_before(range, Op::Const(Constant::idx(len)));
        let Op::Range { axis, .. } = kernel.at(range) else {
            unreachable!("m_range/n_range are ranges")
        };
        let axis = *axis;
        kernel.ops[range].op = Op::Range { axis, kind: RangeKind::Group(len_op) };
    }

    // The warp lane (local axis 0) and this block's tile origin.
    let lane = kernel.local_range(0, warp_size);
    let fm_c = kernel.const_idx(fm);
    let m_base = kernel.mul(c.m_range, fm_c);
    let fn_c = kernel.const_idx(fn_);
    let n_base = kernel.mul(c.n_range, fn_c);

    // The accumulator: one register per fragment slot, zero-initialized and
    // read/written scalar-wise (no vector lanes for the epilogue to undo).
    let c_slots = v.c.slots.len();
    let acc = kernel.zeros(v.c_dtype, c_slots as i32);

    // One mma per `fk` of K.
    let rounds = c.k / Dim::from(fk);
    kernel.loop_over(rounds, |k, kv| {
        let fk_c = k.const_idx(fk);
        let k_base = k.mul(kv, fk_c);
        let mut a_elems = Vec::with_capacity(v.a.slots.len());
        for &slot in &v.a.slots {
            let idx = frag_index(k, &v.a, lane, warp_size, (m_base, k_base), (a_m, a_k), slot);
            a_elems.push(k.load(a_buf, idx));
        }
        let a_frag = k.stack(&a_elems);
        let mut b_elems = Vec::with_capacity(v.b.slots.len());
        for &slot in &v.b.slots {
            let idx = frag_index(k, &v.b, lane, warp_size, (n_base, k_base), (b_n, b_k), slot);
            b_elems.push(k.load(b_buf, idx));
        }
        let b_frag = k.stack(&b_elems);
        let mut c_elems = Vec::with_capacity(c_slots);
        for i in 0..c_slots {
            let at = k.const_idx(i as u32);
            c_elems.push(k.load(acc, at));
        }
        let c_frag = k.stack(&c_elems);
        let d = k.wmma(v.dims, v.layout, v.dtype, a_frag, b_frag, c_frag);
        for i in 0..c_slots {
            let elem = k.index(d, i);
            let at = k.const_idx(i as u32);
            k.store(acc, elem, at);
        }
    });

    // Scatter the accumulator: each lane writes its own fragment slots through
    // the epilogue cast chains, at the output coordinate of each slot.
    for (_, dst, chain) in &c.epilogue {
        for i in 0..c_slots {
            let at = kernel.const_idx(i as u32);
            let mut elem = kernel.load(acc, at);
            for dtype in chain.iter().rev() {
                elem = kernel.cast(elem, *dtype);
            }
            let idx = frag_index(kernel, &v.c, lane, warp_size, (m_base, n_base), (c.c_m, c.c_n), v.c.slots[i]);
            kernel.store(*dst, elem, idx);
        }
    }

    // The scalar accumulation is obsolete: delete the stores that rooted it —
    // the init, the K-loop update, and the epilogue stores just replaced — and
    // let DCE take the reads, the slot arithmetic and the storage itself.
    for store in c.epilogue.iter().map(|(s, _, _)| *s).chain([c.init_store, c.update]) {
        kernel.remove_op(store);
    }
    kernel.dead_code_elimination();
    kernel.verify();
}
