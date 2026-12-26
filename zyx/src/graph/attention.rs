// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Pattern-matched fused attention JIT kernels.
//!
//! Runs after the kernelizer has filled structural gaps and produced its
//! competing JIT kernels. Matches the attention core
//! `softmax(q @ k^T * scale (+ mask)) @ v` across the kernelizer's stored
//! boundary classes and adds a hand-written post-linearize candidate storing
//! the exact output class downstream kernels consume. Extraction then picks
//! this candidate or falls back to the kernelizer split chain by measured
//! time, like any other JIT candidate.

use crate::{
    DType, Map, Set,
    graph::kernelizer::{JitKernelData, JitKernelId, Kernelizer},
    kernel::{BOp, Dev, Kernel, MemScope, Op, OpId, ParamKind, Pat, UOp},
    shape::Dim,
};

#[derive(Clone, Copy)]
struct AttentionMatch {
    output: OpId,
    q: OpId,
    k: OpId,
    v_t: OpId,
    mask: Option<OpId>,
    prob_dtype: DType,
    out_dtype: DType,
    scale: f32,
}

#[derive(Clone)]
struct DotMatch {
    lhs: OpId,
    rhs: OpId,
    lhs_shape: Vec<OpId>,
    rhs_shape: Vec<OpId>,
    out_shape: Vec<OpId>,
}

#[derive(Clone)]
struct BoundView {
    root: OpId,
    leaves: Vec<OpId>,
}

#[derive(Clone)]
enum OutStep {
    Identity,
    Cast(DType),
    Permute {
        axes: Vec<u8>,
    },
    Reshape {
        parent_shape: Vec<OpId>,
        child_shape: Vec<OpId>,
    },
}

fn peel_id(kz: &Kernelizer<'_>, mut cid: OpId) -> OpId {
    let pat = Pat::any([
        Pat::cast(Pat::bind('x'), 'd'),
        Pat::bitcast(Pat::bind('x'), 'd'),
        Pat::contiguous(Pat::bind('x')),
        Pat::detach(Pat::bind('x')),
    ]);
    while let Some(m) = kz.match_pat(kz.graph_id, cid, &pat) {
        cid = m.op('x');
    }
    cid
}

fn peel_views(kz: &Kernelizer<'_>, mut cid: OpId) -> OpId {
    let pat = Pat::any([
        Pat::reshape(Pat::bind('x')),
        Pat::expand(Pat::bind('x')),
        Pat::permute(Pat::bind('x')),
        Pat::flip(Pat::bind('x')),
        Pat::pad(Pat::bind('x')),
        Pat::narrow(Pat::bind('x')),
        Pat::cast(Pat::bind('x'), 'd'),
        Pat::bitcast(Pat::bind('x'), 'd'),
        Pat::contiguous(Pat::bind('x')),
        Pat::detach(Pat::bind('x')),
    ]);
    while let Some(m) = kz.match_pat(kz.graph_id, cid, &pat) {
        cid = m.op('x');
    }
    cid
}

fn match_exp_diff(kz: &Kernelizer<'_>, e: OpId) -> Option<OpId> {
    let e = peel_views(kz, e);
    let exp_pat = Pat::unary(Pat::binary(BOp::Mul, Pat::bind('a'), Pat::bind('b')), UOp::Exp2);
    let m = kz.match_pat(kz.graph_id, e, &exp_pat)?;
    let sub_pat = Pat::binary(BOp::Sub, Pat::bind('s'), Pat::bind('m'));
    for candidate in [m.op('a'), m.op('b')] {
        let c = peel_views(kz, candidate);
        if kz.match_pat(kz.graph_id, c, &sub_pat).is_some() {
            return Some(c);
        }
    }
    None
}

fn match_softmax_score(kz: &Kernelizer<'_>, cid: OpId) -> Option<OpId> {
    let c = peel_id(kz, cid);
    let m = kz.match_pat(kz.graph_id, c, &Pat::binary(BOp::Div, Pat::bind('e'), Pat::bind('n')))?;
    let (e, den) = (m.op('e'), m.op('n'));
    let diff = match_exp_diff(kz, e)?;
    let sub_pat = Pat::binary(BOp::Sub, Pat::bind('s'), Pat::bind('m'));
    let dm = kz.match_pat(kz.graph_id, peel_views(kz, diff), &sub_pat)?;
    let (score, max_term) = (dm.op('s'), dm.op('m'));
    let den_red = peel_views(kz, den);
    let rm = kz.match_pat(kz.graph_id, den_red, &Pat::reduce(Pat::bind('r'), BOp::Add))?;
    if peel_id(kz, rm.op('r')) != peel_id(kz, e) {
        return None;
    }
    let max_red = peel_views(kz, max_term);
    let mm = kz.match_pat(kz.graph_id, max_red, &Pat::reduce(Pat::bind('r'), BOp::Max))?;
    if peel_id(kz, mm.op('r')) != peel_id(kz, score) {
        return None;
    }
    let score_shape = kz.class_shape(score);
    if score_shape.len() != 4 {
        return None;
    }
    let prefix = &score_shape[..3];
    if !shape_eq(kz, &kz.class_shape(den_red), prefix) || !shape_eq(kz, &kz.class_shape(max_red), prefix) {
        return None;
    }
    Some(score)
}

fn is_const_one(kz: &Kernelizer<'_>, d: OpId) -> bool {
    kz.match_pat(kz.graph_id, d, Pat::Int(1)).is_some()
        || kz.resolve_symbolic_class(kz.graph_id, d).and_then(|c| c.as_dim()) == Some(1)
}

fn reshape_operand(kz: &Kernelizer<'_>, cid: OpId) -> Option<(OpId, Vec<OpId>)> {
    let mut c = peel_id(kz, cid);
    if let Some(m) = kz.match_pat(kz.graph_id, c, &Pat::expand(Pat::bind('x'))) {
        c = peel_id(kz, m.op('x'));
    }
    let m = kz.match_pat(kz.graph_id, c, &Pat::reshape(Pat::bind('x')))?;
    Some((m.op('x'), kz.class_shape(c)))
}

fn dim_eq(kz: &Kernelizer<'_>, a: OpId, b: OpId) -> bool {
    if a == b {
        return true;
    }
    let va = kz.resolve_symbolic_class(kz.graph_id, a).and_then(|c| c.as_dim());
    let vb = kz.resolve_symbolic_class(kz.graph_id, b).and_then(|c| c.as_dim());
    matches!((va, vb), (Some(x), Some(y)) if x == y)
}

fn shape_eq(kz: &Kernelizer<'_>, a: &[OpId], b: &[OpId]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(&x, &y)| dim_eq(kz, x, y))
}

fn match_dot(kz: &Kernelizer<'_>, cid: OpId) -> Option<DotMatch> {
    let red = peel_id(kz, cid);
    let rm = kz.match_pat(kz.graph_id, red, &Pat::reduce(Pat::bind('x'), BOp::Add))?;
    let mul_c = peel_id(kz, rm.op('x'));
    let mm = kz.match_pat(kz.graph_id, mul_c, &Pat::binary(BOp::Mul, Pat::bind('a'), Pat::bind('b')))?;
    let (base_a, sh_a) = reshape_operand(kz, mm.op('a'))?;
    let (base_b, sh_b) = reshape_operand(kz, mm.op('b'))?;
    let base_sh_a = kz.class_shape(base_a);
    let base_sh_b = kz.class_shape(base_b);
    let m = sh_a.len();
    if m < 3 || sh_b.len() != m || base_sh_a.len() + 1 != m || base_sh_b.len() + 1 != m {
        return None;
    }
    let lhs_ok = |sh: &[OpId], base: &[OpId]| -> bool {
        if base.len() + 1 != sh.len() || m < 2 {
            return false;
        }
        shape_eq(kz, &sh[..m - 2], &base[..m - 2]) && is_const_one(kz, sh[m - 2]) && dim_eq(kz, sh[m - 1], base[m - 2])
    };
    let rhs_ok = |sh: &[OpId], base: &[OpId]| -> bool {
        if base.len() + 1 != sh.len() || m < 3 {
            return false;
        }
        shape_eq(kz, &sh[..m - 3], &base[..m - 3])
            && is_const_one(kz, sh[m - 3])
            && dim_eq(kz, sh[m - 2], base[m - 3])
            && dim_eq(kz, sh[m - 1], base[m - 2])
    };
    let (lhs, rhs) = if lhs_ok(&sh_a, &base_sh_a) && rhs_ok(&sh_b, &base_sh_b) {
        (base_a, base_b)
    } else if lhs_ok(&sh_b, &base_sh_b) && rhs_ok(&sh_a, &base_sh_a) {
        (base_b, base_a)
    } else {
        return None;
    };
    let lhs_shape = kz.class_shape(lhs);
    let rhs_shape = kz.class_shape(rhs);
    let out_shape = kz.class_shape(red);
    let r = lhs_shape.len();
    if r != 4 || rhs_shape.len() != r || out_shape.len() != r {
        return None;
    }
    for i in 0..r - 2 {
        if !dim_eq(kz, lhs_shape[i], rhs_shape[i]) || !dim_eq(kz, lhs_shape[i], out_shape[i]) {
            return None;
        }
    }
    if !dim_eq(kz, lhs_shape[r - 1], rhs_shape[r - 1]) {
        return None;
    }
    if !dim_eq(kz, out_shape[r - 2], lhs_shape[r - 2]) || !dim_eq(kz, out_shape[r - 1], rhs_shape[r - 2]) {
        return None;
    }
    Some(DotMatch { lhs, rhs, lhs_shape, rhs_shape, out_shape })
}

fn scalar_const(kz: &Kernelizer<'_>, mut cid: OpId) -> Option<f64> {
    let wrap = Pat::any([
        Pat::cast(Pat::bind('x'), 'd'),
        Pat::bitcast(Pat::bind('x'), 'd'),
        Pat::contiguous(Pat::bind('x')),
        Pat::detach(Pat::bind('x')),
        Pat::expand(Pat::bind('x')),
        Pat::reshape(Pat::bind('x')),
        Pat::permute(Pat::bind('x')),
    ]);
    loop {
        if kz.match_pat(kz.graph_id, cid, Pat::Const).is_some() {
            return kz.graph_class_nodes(kz.graph_id, cid).find_map(|nid| match &kz.ops[nid].op {
                Op::Const(c) => c.as_float(),
                _ => None,
            });
        }
        if let Some(m) = kz.match_pat(kz.graph_id, cid, &wrap) {
            cid = m.op('x');
        } else {
            return None;
        }
    }
}

fn match_scaled_dot(kz: &Kernelizer<'_>, cid: OpId) -> Option<(DotMatch, f32)> {
    let mul = peel_id(kz, cid);
    let m = kz.match_pat(kz.graph_id, mul, &Pat::binary(BOp::Mul, Pat::bind('x'), Pat::bind('y')))?;
    for (const_c, dot_c) in [(m.op('x'), m.op('y')), (m.op('y'), m.op('x'))] {
        if let Some(scale) = scalar_const(kz, const_c) {
            let dot_c = peel_id(kz, dot_c);
            if let Some(dot) = match_dot(kz, dot_c) {
                return Some((dot, scale as f32));
            }
        }
    }
    None
}

fn is_available(kz: &Kernelizer<'_>, cid: OpId, producer: &Map<OpId, (JitKernelId, usize)>) -> bool {
    let pat = Pat::any([
        Pat::param(),
        Pat::after(Pat::bind('x')),
        Pat::program(),
        Pat::kernel(),
        Pat::to_device(Pat::bind('x')),
    ]);
    producer.get(&cid).is_some_and(|&(_, store)| store == 0) || kz.match_pat(kz.graph_id, cid, &pat).is_some()
}

fn walk_bound_expr(
    kz: &Kernelizer<'_>,
    cur: OpId,
    producer: &Map<OpId, (JitKernelId, usize)>,
    dims: &mut Vec<OpId>,
    leaves: &mut Vec<OpId>,
) -> Option<()> {
    let shape = kz.class_shape(cur);
    dims.extend(shape.iter().copied());
    if is_available(kz, cur, producer) {
        if !leaves.contains(&cur) {
            leaves.push(cur);
        }
        return Some(());
    }
    match &kz.ops[cur].op {
        Op::Cast { x, .. }
        | Op::Bitcast { x, .. }
        | Op::Unary { x, .. }
        | Op::Reshape { x, .. }
        | Op::Expand { x, .. }
        | Op::Permute { x, .. }
        | Op::Flip { x, .. }
        | Op::Contiguous { x }
        | Op::Detach { x } => walk_bound_expr(kz, *x, producer, dims, leaves),
        Op::Binary { x, y, .. } => {
            walk_bound_expr(kz, *x, producer, dims, leaves)?;
            walk_bound_expr(kz, *y, producer, dims, leaves)
        }
        Op::Select { cond, if_true, if_false } => {
            walk_bound_expr(kz, *cond, producer, dims, leaves)?;
            walk_bound_expr(kz, *if_true, producer, dims, leaves)?;
            walk_bound_expr(kz, *if_false, producer, dims, leaves)
        }
        Op::Narrow { x, start, .. } => {
            dims.push(*start);
            walk_bound_expr(kz, *x, producer, dims, leaves)
        }
        Op::Pad { x, lp, len, .. } => {
            dims.push(*lp);
            dims.push(*len);
            walk_bound_expr(kz, *x, producer, dims, leaves)
        }
        Op::Reduce { x, .. } => walk_bound_expr(kz, *x, producer, dims, leaves),
        Op::Stack { ops } => {
            for &o in ops.iter() {
                walk_bound_expr(kz, o, producer, dims, leaves)?;
            }
            Some(())
        }
        Op::Index { vec, idx } => match &kz.ops[*vec].op {
            Op::Stack { ops } => {
                let selected = *ops.get(*idx)?;
                walk_bound_expr(kz, selected, producer, dims, leaves)
            }
            _ => None,
        },
        Op::Const(_) => Some(()),
        _ => None,
    }
}

fn collect_view(
    kz: &Kernelizer<'_>,
    start: OpId,
    producer: &Map<OpId, (JitKernelId, usize)>,
    dims: &mut Vec<OpId>,
) -> Option<BoundView> {
    let mut leaves = Vec::new();
    walk_bound_expr(kz, start, producer, dims, &mut leaves)?;
    Some(BoundView { root: start, leaves })
}

fn collect_output(kz: &Kernelizer<'_>, out: OpId, dims: &mut Vec<OpId>) -> Option<(OpId, Vec<OutStep>)> {
    let cast = Pat::cast(Pat::bind('x'), 'd');
    let identity = Pat::any([
        Pat::bitcast(Pat::bind('x'), 'd'),
        Pat::contiguous(Pat::bind('x')),
        Pat::detach(Pat::bind('x')),
    ]);
    let permute = Pat::permute(Pat::bind('x'));
    let reshape = Pat::reshape(Pat::bind('x'));
    let reduce_add = Pat::reduce(Pat::bind('x'), BOp::Add);
    let mut cur = out;
    let mut down = Vec::new();
    loop {
        let shape = kz.class_shape(cur);
        dims.extend(shape.iter().copied());
        if let Some(m) = kz.match_pat(kz.graph_id, cur, &cast) {
            let dtype = match &kz.ops[cur].op {
                Op::Cast { dtype, .. } => *dtype,
                op => unimplemented!("attention: cast pattern matched non-cast {op:?}"),
            };
            down.push(OutStep::Cast(dtype));
            cur = m.op('x');
            continue;
        }
        if let Some(m) = kz.match_pat(kz.graph_id, cur, &identity) {
            down.push(OutStep::Identity);
            cur = m.op('x');
            continue;
        }
        if let Some(m) = kz.match_pat(kz.graph_id, cur, &permute) {
            let axes = match &kz.ops[cur].op {
                Op::Permute { axes, .. } => axes.iter().map(|&a| a as u8).collect(),
                op => unimplemented!("attention: permute pattern matched non-permute {op:?}"),
            };
            down.push(OutStep::Permute { axes });
            cur = m.op('x');
            continue;
        }
        if let Some(m) = kz.match_pat(kz.graph_id, cur, &reshape) {
            let child = m.op('x');
            let parent_shape = kz.class_shape(child);
            dims.extend(parent_shape.iter().copied());
            down.push(OutStep::Reshape { parent_shape, child_shape: shape });
            cur = child;
            continue;
        }
        break;
    }
    if kz.match_pat(kz.graph_id, cur, &reduce_add).is_none() {
        return None;
    }
    down.reverse();
    Some((cur, down))
}

fn match_attention(
    kz: &Kernelizer<'_>,
    out: OpId,
    producer: &Map<OpId, (JitKernelId, usize)>,
    dims: &mut Vec<OpId>,
) -> Option<(AttentionMatch, Vec<OutStep>)> {
    let (pv_red, out_steps) = collect_output(kz, out, dims)?;
    let pv = match_dot(kz, pv_red)?;
    let probs = pv.lhs;
    let score = match_softmax_score(kz, probs)?;
    let score_shape = kz.class_shape(score);
    if !shape_eq(kz, &kz.class_shape(probs), &score_shape) {
        return None;
    }
    if !shape_eq(kz, &pv.out_shape[..3], &score_shape[..3]) {
        return None;
    }
    let score_c = peel_id(kz, score);
    let (qk, scale, mask) =
        if let Some(m) = kz.match_pat(kz.graph_id, score_c, &Pat::binary(BOp::Add, Pat::bind('x'), Pat::bind('y'))) {
            let (x, y) = (m.op('x'), m.op('y'));
            if let Some((dot, scale)) = match_scaled_dot(kz, x) {
                (dot, scale, Some(y))
            } else if let Some((dot, scale)) = match_scaled_dot(kz, y) {
                (dot, scale, Some(x))
            } else {
                return None;
            }
        } else {
            let (dot, scale) = match_scaled_dot(kz, score_c)?;
            (dot, scale, None)
        };
    if !shape_eq(kz, &qk.out_shape, &score_shape) {
        return None;
    }
    // q: [B,H,S,D], k: [B,H,T,D], v_t: [B,H,D,T]
    if !shape_eq(kz, &qk.lhs_shape[..3], &score_shape[..3]) || !shape_eq(kz, &qk.rhs_shape[..2], &score_shape[..2]) {
        return None;
    }
    if !dim_eq(kz, qk.rhs_shape[2], score_shape[3]) {
        return None;
    }
    if !shape_eq(kz, &pv.rhs_shape[..2], &score_shape[..2])
        || !dim_eq(kz, pv.rhs_shape[3], score_shape[3])
        || !dim_eq(kz, pv.rhs_shape[2], pv.out_shape[3])
    {
        return None;
    }
    let q_view = collect_view(kz, qk.lhs, producer, dims)?;
    let k_view = collect_view(kz, qk.rhs, producer, dims)?;
    let v_view = collect_view(kz, pv.rhs, producer, dims)?;
    let mask_view = match mask {
        Some(m) => {
            let m_shape = kz.class_shape(m);
            if m_shape.len() != score_shape.len() {
                return None;
            }
            Some(collect_view(kz, m, producer, dims)?)
        }
        None => None,
    };
    dims.extend(kz.class_shape(out).iter().copied());
    let _ = (q_view, k_view, v_view, mask_view);
    Some((
        AttentionMatch {
            output: out,
            q: qk.lhs,
            k: qk.rhs,
            v_t: pv.rhs,
            mask,
            prob_dtype: kz.class_dtype(probs),
            out_dtype: kz.class_dtype(out),
            scale,
        },
        out_steps,
    ))
}

fn dim_of(map: &Map<OpId, OpId>, d: OpId) -> OpId {
    *map.get(&d).expect("attention: dim class was not replayed")
}

fn flatten_index(k: &mut Kernel, map: &Map<OpId, OpId>, coords: &[OpId], shape: &[OpId]) -> OpId {
    let mut idx = k.const_idx(0i64);
    for (&coord, &d) in coords.iter().zip(shape) {
        let len = dim_of(map, d);
        idx = k.mad(idx, len, coord);
    }
    idx
}

fn unflatten_index(k: &mut Kernel, map: &Map<OpId, OpId>, flat: OpId, shape: &[OpId]) -> Vec<OpId> {
    let n = shape.len();
    if n == 0 {
        return Vec::new();
    }
    let one = k.const_idx(1i64);
    let mut strides = vec![one; n];
    let mut stride = one;
    for a in (0..n).rev() {
        strides[a] = stride;
        stride = k.mul(stride, dim_of(map, shape[a]));
    }
    let mut coords = Vec::with_capacity(n);
    let mut q = flat;
    for a in 0..n {
        if a == n - 1 {
            coords.push(q);
        } else {
            let stride = strides[a];
            let div = k.div(q, stride);
            let rem = k.mod_(q, stride);
            coords.push(div);
            q = rem;
        }
    }
    coords
}

fn eval_bound_expr(
    k: &mut Kernel,
    map: &Map<OpId, OpId>,
    kz: &Kernelizer<'_>,
    leaf_params: &Map<OpId, OpId>,
    cur: OpId,
    coords: &[OpId],
) -> OpId {
    if let Some(&param) = leaf_params.get(&cur) {
        let shape = kz.class_shape(cur);
        let idx = flatten_index(k, map, coords, &shape);
        return k.load(param, idx);
    }
    let child_coords = |child: OpId| -> Vec<OpId> {
        let rank = kz.class_shape(child).len();
        if rank == coords.len() {
            coords.to_vec()
        } else if rank == 0 {
            Vec::new()
        } else {
            coords[coords.len() - rank..].to_vec()
        }
    };
    match &kz.ops[cur].op {
        Op::Const(value) => k.push_back(Op::Const(*value)),
        Op::Cast { x, dtype } => {
            let a = eval_bound_expr(k, map, kz, leaf_params, *x, &child_coords(*x));
            k.cast(a, *dtype)
        }
        Op::Bitcast { x, dtype } => {
            let a = eval_bound_expr(k, map, kz, leaf_params, *x, &child_coords(*x));
            k.bitcast(a, *dtype)
        }
        Op::Unary { x, uop } => {
            let a = eval_bound_expr(k, map, kz, leaf_params, *x, &child_coords(*x));
            k.unary(a, *uop)
        }
        Op::Binary { x, y, bop } => {
            let a = eval_bound_expr(k, map, kz, leaf_params, *x, &child_coords(*x));
            let b = eval_bound_expr(k, map, kz, leaf_params, *y, &child_coords(*y));
            k.binary(a, b, *bop)
        }
        Op::Select { cond, if_true, if_false } => {
            let c = eval_bound_expr(k, map, kz, leaf_params, *cond, &child_coords(*cond));
            let t = eval_bound_expr(k, map, kz, leaf_params, *if_true, &child_coords(*if_true));
            let f = eval_bound_expr(k, map, kz, leaf_params, *if_false, &child_coords(*if_false));
            k.select(c, t, f)
        }
        Op::Contiguous { x } | Op::Detach { x } => eval_bound_expr(k, map, kz, leaf_params, *x, &child_coords(*x)),
        Op::Permute { x, axes } => {
            let mut inv = vec![0usize; axes.len()];
            for (i, &a) in axes.iter().enumerate() {
                inv[a as usize] = i;
            }
            let child: Vec<OpId> = inv.iter().map(|&j| coords[j]).collect();
            eval_bound_expr(k, map, kz, leaf_params, *x, &child)
        }
        Op::Flip { x, axes } => {
            let parent_shape = kz.class_shape(*x);
            let one = k.const_idx(1i64);
            let mut child = coords.to_vec();
            for &axis in axes.iter() {
                let len = dim_of(map, parent_shape[axis as usize]);
                let last = k.sub(len, one);
                child[axis as usize] = k.sub(last, child[axis as usize]);
            }
            eval_bound_expr(k, map, kz, leaf_params, *x, &child)
        }
        Op::Reshape { x, .. } => {
            let child_shape = kz.class_shape(cur);
            let parent_shape = kz.class_shape(*x);
            // A row-major reshape keeps the coordinates of a common trailing
            // suffix unchanged. Reshaping only the prefixes keeps symbolic
            // inner dims like the cache length out of the flat index, where
            // unflattening them would emit runtime div/mod in inner loops.
            let mut suffix = 0usize;
            while suffix < child_shape.len() && suffix < parent_shape.len() {
                let cd = child_shape[child_shape.len() - 1 - suffix];
                let pd = parent_shape[parent_shape.len() - 1 - suffix];
                let same = cd == pd
                    || match (map.get(&cd).copied(), map.get(&pd).copied()) {
                        (Some(a), Some(b)) if a == b => true,
                        (Some(a), Some(b)) => {
                            k.resolve_const(a).and_then(|c| c.as_dim()) == k.resolve_const(b).and_then(|c| c.as_dim())
                                && k.resolve_const(a).and_then(|c| c.as_dim()).is_some()
                        }
                        _ => false,
                    };
                if !same {
                    break;
                }
                suffix += 1;
            }
            let child_end = child_shape.len() - suffix;
            let parent_end = parent_shape.len() - suffix;
            let flat = flatten_index(k, map, &coords[..child_end], &child_shape[..child_end]);
            let mut child = unflatten_index(k, map, flat, &parent_shape[..parent_end]);
            child.extend_from_slice(&coords[child_end..]);
            eval_bound_expr(k, map, kz, leaf_params, *x, &child)
        }
        Op::Expand { x, .. } => {
            let child_shape = kz.class_shape(cur);
            let parent_shape = kz.class_shape(*x);
            let offset = child_shape.len() - parent_shape.len();
            let zero = k.const_idx(0i64);
            let mut child = Vec::with_capacity(parent_shape.len());
            for a in 0..parent_shape.len() {
                let child_dim = child_shape[offset + a];
                let parent_dim = parent_shape[a];
                let broadcast = is_const_one_kernel(k, map, parent_dim) && !is_const_one_kernel(k, map, child_dim);
                child.push(if broadcast { zero } else { coords[offset + a] });
            }
            eval_bound_expr(k, map, kz, leaf_params, *x, &child)
        }
        Op::Narrow { x, axis, start, .. } => {
            let start_op = dim_of(map, *start);
            let mut child = coords.to_vec();
            child[*axis as usize] = k.add(child[*axis as usize], start_op);
            eval_bound_expr(k, map, kz, leaf_params, *x, &child)
        }
        Op::Pad { x, axis, lp, .. } => {
            let axis = *axis as usize;
            let start_op = dim_of(map, *lp);
            let parent_shape = kz.class_shape(*x);
            let end_op = k.add(start_op, dim_of(map, parent_shape[axis]));
            let mut child = coords.to_vec();
            let inside_low = k.cmpge(child[axis], start_op);
            let inside_high = k.cmplt(child[axis], end_op);
            let inside = k.and(inside_low, inside_high);
            child[axis] = k.sub(child[axis], start_op);
            let value = eval_bound_expr(k, map, kz, leaf_params, *x, &child);
            let zero = k.push_back(Op::Const(kz.class_dtype(cur).zero_constant()));
            k.select(inside, value, zero)
        }
        Op::Reduce { x, rop, .. } => {
            let parent_shape = kz.class_shape(*x);
            let reduce_len = dim_of(map, *parent_shape.last().expect("attention: reduce of scalar"));
            let dtype = kz.class_dtype(cur);
            let acc = k.storage(dtype, MemScope::Register, 1);
            let idx0 = k.const_idx(0i64);
            let init = k.push_back(Op::Const(dtype.init_for_rop(*rop)));
            k.store(acc, init, idx0);
            k.loop_over(reduce_len, |k, i| {
                let mut child = coords.to_vec();
                child.push(i);
                let value = eval_bound_expr(k, map, kz, leaf_params, *x, &child);
                let prev = k.load(acc, idx0);
                let next = k.binary(prev, value, *rop);
                k.store(acc, next, idx0);
            });
            k.load(acc, idx0)
        }
        Op::Stack { ops } => {
            let member_coords = &coords[1..];
            let members: Vec<OpId> =
                ops.iter().map(|&member| eval_bound_expr(k, map, kz, leaf_params, member, member_coords)).collect();
            let mut acc = *members.last().expect("attention: empty stack in bound expression");
            for (idx, &member) in members.iter().enumerate().take(members.len() - 1).rev() {
                let probe = k.const_idx(idx as i64);
                let cond = k.equal(coords[0], probe);
                acc = k.select(cond, member, acc);
            }
            acc
        }
        Op::Index { vec, idx } => {
            let Op::Stack { ops } = &kz.ops[*vec].op else {
                unimplemented!("attention: index over non-stack in bound expression");
            };
            let selected = ops[*idx];
            eval_bound_expr(k, map, kz, leaf_params, selected, &child_coords(selected))
        }
        op => unimplemented!("attention: unsupported bound expression op {op:?}"),
    }
}

fn is_const_one_kernel(k: &Kernel, map: &Map<OpId, OpId>, d: OpId) -> bool {
    let op = dim_of(map, d);
    k.resolve_const(op).and_then(|c| c.as_dim()) == Some(1)
}

fn map_output_forward(k: &mut Kernel, map: &Map<OpId, OpId>, steps: &[OutStep], out_shape: &[OpId], coords: &[OpId]) -> OpId {
    let mut coords = coords.to_vec();
    for step in steps {
        match step {
            OutStep::Identity | OutStep::Cast(_) => {}
            OutStep::Permute { axes } => {
                coords = axes.iter().map(|&a| coords[a as usize]).collect();
            }
            OutStep::Reshape { parent_shape, child_shape } => {
                let flat = flatten_index(k, map, &coords, parent_shape);
                coords = unflatten_index(k, map, flat, child_shape);
            }
        }
    }
    flatten_index(k, map, &coords, out_shape)
}

fn build_attention_kernel(kz: &Kernelizer<'_>, out: OpId, out_steps: &[OutStep], dims: &[OpId]) -> Option<JitKernelData> {
    let producer: Map<OpId, (JitKernelId, usize)> =
        kz.jit_kernels.iter().flat_map(|(kid, d)| d.stores.iter().enumerate().map(move |(si, &cid)| (cid, (kid, si)))).collect();
    let mut all_dims = dims.to_vec();
    let (m, _) = match_attention(kz, out, &producer, &mut all_dims)?;
    let score_shape = kz.class_shape(m.q);
    let q_shape = kz.class_shape(m.q);
    let k_shape = kz.class_shape(m.k);
    let v_shape = kz.class_shape(m.v_t);
    let out_shape = kz.class_shape(m.output);
    if score_shape.len() != 4 || q_shape.len() != 4 || k_shape.len() != 4 || v_shape.len() != 4 {
        return None;
    }
    let mut kernel = Kernel::new(Dev::Auto);
    let mut loads: Vec<OpId> = Vec::new();

    let q_view = collect_view(kz, m.q, &producer, &mut all_dims)?;
    let k_view = collect_view(kz, m.k, &producer, &mut all_dims)?;
    let v_view = collect_view(kz, m.v_t, &producer, &mut all_dims)?;
    let mask_view = match m.mask {
        Some(mask) => Some(collect_view(kz, mask, &producer, &mut all_dims)?),
        None => None,
    };

    let order = kz.symbolic_postorder(&all_dims).ok()?;
    let mut map: Map<OpId, OpId> = Map::default();
    for &c in &order {
        if let Op::Param { dtype, shape, id: cons_id, .. } = &kz.ops[c].op {
            if !shape.is_null() || *dtype != crate::kernel::IDX_T {
                return None;
            }
            let op_id = kernel.variable(crate::kernel::IDX_T);
            if let Op::Param { id, .. } = &mut kernel.ops[op_id].op {
                *id = *cons_id + 1;
            }
            kernel.set_param_bounds(op_id, (0, Dim::MAX));
            loads.push(c);
            map.insert(c, op_id);
        }
    }

    // Data params after all Variable dim params.
    let mut leaf_params: Map<OpId, OpId> = Map::default();
    let mut ordered_leaves: Vec<OpId> = Vec::new();
    for view in [&q_view, &k_view, &v_view].into_iter().chain(mask_view.iter()) {
        for &leaf in &view.leaves {
            if !ordered_leaves.contains(&leaf) {
                ordered_leaves.push(leaf);
            }
        }
    }
    for leaf in ordered_leaves {
        let param = kernel.push_back(Op::Param {
            dtype: kz.class_dtype(leaf),
            kind: ParamKind::Global,
            shape: OpId::NULL,
            id: leaf.0 + 1,
            bounds: 0,
        });
        loads.push(leaf);
        leaf_params.insert(leaf, param);
    }
    let out_param = kernel.push_back(Op::Param {
        dtype: m.out_dtype,
        kind: ParamKind::GlobalMut,
        shape: OpId::NULL,
        id: m.output.0 + 1,
        bounds: 0,
    });

    // Replay derived scalar expressions after all params so the kernel head
    // satisfies the verifier's parameter-order invariant.
    for &c in &order {
        if map.contains_key(&c) {
            continue;
        }
        let op_id = match &kz.ops[c].op {
            Op::Const(value) => kernel.push_back(Op::Const(*value)),
            Op::Cast { x, dtype } => {
                let a = *map.get(x)?;
                kernel.cast(a, *dtype)
            }
            Op::Bitcast { x, dtype } => {
                let a = *map.get(x)?;
                kernel.bitcast(a, *dtype)
            }
            Op::Unary { x, uop } => {
                let a = *map.get(x)?;
                kernel.unary(a, *uop)
            }
            Op::Binary { x, y, bop } => {
                let (a, b) = (*map.get(x)?, *map.get(y)?);
                kernel.binary(a, b, *bop)
            }
            Op::Select { cond, if_true, if_false } => {
                let (cnd, t, f) = (*map.get(cond)?, *map.get(if_true)?, *map.get(if_false)?);
                kernel.select(cnd, t, f)
            }
            Op::Stack { ops } => {
                let os: Vec<OpId> = ops.iter().map(|o| map.get(o).copied()).collect::<Option<_>>()?;
                kernel.stack(&os)
            }
            Op::Index { vec, idx } => {
                let Op::Stack { ops } = &kz.ops[*vec].op else {
                    return None;
                };
                let selected = *ops.get(*idx)?;
                let mapped = *map.get(&selected)?;
                map.insert(c, mapped);
                continue;
            }
            _ => return None,
        };
        map.insert(c, op_id);
    }

    let b_dim = dim_of(&map, q_shape[0]);
    let h_dim = dim_of(&map, q_shape[1]);
    let s_dim = dim_of(&map, q_shape[2]);
    let d_dim = dim_of(&map, q_shape[3]);
    let t_dim = dim_of(&map, k_shape[2]);
    let bh_dim = kernel.mul(b_dim, h_dim);
    let rows = kernel.mul(bh_dim, s_dim);
    let row = kernel.group_range(0, rows);
    let d_out = kernel.group_range(1, d_dim);
    let s_idx = kernel.mod_(row, s_dim);
    let bh = kernel.div(row, s_dim);
    let h_idx = kernel.mod_(bh, h_dim);
    let b_idx = kernel.div(bh, h_dim);

    let zero = kernel.const_val(0.0f32);
    let neg_inf = kernel.const_val(f32::NEG_INFINITY);
    let log2e = kernel.const_val(std::f32::consts::LOG2_E);
    let scale = kernel.const_val(m.scale);
    let max_acc = kernel.storage(DType::F32, MemScope::Register, 1);
    let sum_acc = kernel.storage(DType::F32, MemScope::Register, 1);
    let out_acc = kernel.storage(DType::F32, MemScope::Register, 1);
    let dot_acc = kernel.storage(DType::F32, MemScope::Register, 1);
    let idx0 = kernel.const_idx(0i64);

    let compute_score = |k: &mut Kernel, t: OpId| -> OpId {
        k.store(dot_acc, zero, idx0);
        k.loop_over(d_dim, |k, dd| {
            let q_coords = [b_idx, h_idx, s_idx, dd];
            let k_coords = [b_idx, h_idx, t, dd];
            let qv = eval_bound_expr(k, &map, kz, &leaf_params, q_view.root, &q_coords);
            let qv = if k.dtype(qv) == DType::F32 {
                qv
            } else {
                k.cast(qv, DType::F32)
            };
            let kv = eval_bound_expr(k, &map, kz, &leaf_params, k_view.root, &k_coords);
            let kv = if k.dtype(kv) == DType::F32 {
                kv
            } else {
                k.cast(kv, DType::F32)
            };
            let prod = k.mul(qv, kv);
            let prev = k.load(dot_acc, idx0);
            let sum = k.add(prev, prod);
            k.store(dot_acc, sum, idx0);
        });
        let dot = k.load(dot_acc, idx0);
        let mut sc = k.mul(dot, scale);
        if let Some(mv) = &mask_view {
            let m_coords = [b_idx, h_idx, s_idx, t];
            let mv_val = eval_bound_expr(k, &map, kz, &leaf_params, mv.root, &m_coords);
            let mv_val = if k.dtype(mv_val) == DType::F32 {
                mv_val
            } else {
                k.cast(mv_val, DType::F32)
            };
            sc = k.add(sc, mv_val);
        }
        sc
    };

    kernel.store(max_acc, neg_inf, idx0);
    kernel.loop_over(t_dim, |k, t| {
        let sc = compute_score(k, t);
        let prev = k.load(max_acc, idx0);
        let new_max = k.max(prev, sc);
        k.store(max_acc, new_max, idx0);
    });

    let maxv = kernel.load(max_acc, idx0);
    kernel.store(sum_acc, zero, idx0);
    kernel.store(out_acc, zero, idx0);
    kernel.loop_over(t_dim, |k, t| {
        let sc = compute_score(k, t);
        let diff = k.sub(sc, maxv);
        let scaled = k.mul(diff, log2e);
        let e = k.exp2(scaled);
        let prev_sum = k.load(sum_acc, idx0);
        let sum = k.add(prev_sum, e);
        k.store(sum_acc, sum, idx0);
        let v_coords = [b_idx, h_idx, d_out, t];
        let vv = eval_bound_expr(k, &map, kz, &leaf_params, v_view.root, &v_coords);
        let vv = if k.dtype(vv) == DType::F32 {
            vv
        } else {
            k.cast(vv, DType::F32)
        };
        let p = if m.prob_dtype == DType::F32 {
            e
        } else {
            let pc = k.cast(e, m.prob_dtype);
            k.cast(pc, DType::F32)
        };
        let prod = k.mul(p, vv);
        let prev_out = k.load(out_acc, idx0);
        let out = k.add(prev_out, prod);
        k.store(out_acc, out, idx0);
    });
    let sumv = kernel.load(sum_acc, idx0);
    let acc = kernel.load(out_acc, idx0);
    let mut val = kernel.div(acc, sumv);
    let mut val_dtype = DType::F32;
    for step in out_steps {
        if let OutStep::Cast(dtype) = step {
            val = kernel.cast(val, *dtype);
            val_dtype = *dtype;
        }
    }
    if val_dtype != m.out_dtype {
        val = kernel.cast(val, m.out_dtype);
    }
    let out_idx = map_output_forward(&mut kernel, &map, out_steps, &out_shape, &[b_idx, h_idx, s_idx, d_out]);
    kernel.store(out_param, val, out_idx);
    Some(JitKernelData { kernel, outputs: Vec::new(), loads, stores: vec![m.output] })
}

#[derive(Clone)]
struct NormMatch {
    output: OpId,
    x: OpId,
    weight: OpId,
    eps: f32,
    out_dtype: DType,
    out_shape: Vec<OpId>,
}

fn norm_unwrap_output(kz: &Kernelizer<'_>, out: OpId, dims: &mut Vec<OpId>) -> Option<(OpId, Vec<OutStep>)> {
    let mut down = Vec::new();
    let mut cur = out;
    loop {
        dims.extend(kz.class_shape(cur).iter().copied());
        match &kz.ops[cur].op {
            Op::Cast { x, dtype } => {
                down.push(OutStep::Cast(*dtype));
                cur = *x;
            }
            Op::Contiguous { x } | Op::Detach { x } => {
                down.push(OutStep::Identity);
                cur = *x;
            }
            _ => break,
        }
    }
    down.reverse();
    Some((cur, down))
}

fn match_rmsnorm(kz: &Kernelizer<'_>, out: OpId, dims: &mut Vec<OpId>) -> Option<(NormMatch, Vec<OutStep>)> {
    let (root, steps) = norm_unwrap_output(kz, out, dims)?;
    let out_shape = kz.class_shape(out);
    let out_dtype = kz.class_dtype(out);
    let rank = out_shape.len();
    if rank == 0 {
        return None;
    }
    let last_dim = out_shape[rank - 1];
    if !shape_eq(kz, &kz.class_shape(root), &out_shape) {
        return None;
    }
    let Op::Binary { x: lhs, y: rhs, bop: BOp::Mul } = kz.ops[root].op else {
        return None;
    };
    let mut weight = None;
    let mut prod = None;
    for (cand, other) in [(lhs, rhs), (rhs, lhs)] {
        if let Op::Expand { x: base, .. } = kz.ops[cand].op {
            let base_shape = kz.class_shape(base);
            if base_shape.len() == 1 && dim_eq(kz, base_shape[0], last_dim) {
                weight = Some(base);
                prod = Some(other);
                break;
            }
        }
    }
    let (weight, prod) = (weight?, prod?);
    if !shape_eq(kz, &kz.class_shape(prod), &out_shape) {
        return None;
    }
    let Op::Binary { x: pa, y: pb, bop: BOp::Mul } = kz.ops[prod].op else {
        return None;
    };
    let is_scale_expand = |cid: OpId| -> bool {
        matches!(kz.ops[cid].op, Op::Expand { x, .. } if matches!(kz.ops[x].op, Op::Unary { uop: UOp::Rsqrt, .. }))
    };
    let (scale_exp, x_expr) = if is_scale_expand(pa) {
        (pa, pb)
    } else if is_scale_expand(pb) {
        (pb, pa)
    } else {
        return None;
    };
    if !shape_eq(kz, &kz.class_shape(scale_exp), &out_shape) || !shape_eq(kz, &kz.class_shape(x_expr), &out_shape) {
        return None;
    }
    let Op::Expand { x: rsqrt, .. } = kz.ops[scale_exp].op else {
        return None;
    };
    let Op::Unary { x: add, uop: UOp::Rsqrt } = kz.ops[rsqrt].op else {
        return None;
    };
    let Op::Binary { x: aa, y: ab, bop: BOp::Add } = kz.ops[add].op else {
        return None;
    };
    let (mean_reshaped, eps_expr) = if scalar_const(kz, aa).is_some() {
        (ab, aa)
    } else if scalar_const(kz, ab).is_some() {
        (aa, ab)
    } else {
        return None;
    };
    let Some(eps) = scalar_const(kz, eps_expr) else {
        return None;
    };
    let eps = eps as f32;
    let Op::Reshape { x: mean_div, .. } = kz.ops[mean_reshaped].op else {
        return None;
    };
    if !shape_eq(kz, &kz.class_shape(mean_div), &out_shape[..rank - 1]) {
        return None;
    }
    let Op::Binary { x: da, y: db, bop: BOp::Div } = kz.ops[mean_div].op else {
        return None;
    };
    let (reduce, h_expr) = if scalar_const(kz, db).is_some() {
        (da, db)
    } else if scalar_const(kz, da).is_some() {
        (db, da)
    } else {
        return None;
    };
    let Some(h_value) = scalar_const(kz, h_expr) else {
        return None;
    };
    if let Some(last) = kz.resolve_symbolic_class(kz.graph_id, last_dim).and_then(|c| c.as_dim()) {
        if (last as f64 - h_value).abs() > 0.5 {
            return None;
        }
    }
    let Op::Reduce { x: square, rop: BOp::Add, .. } = kz.ops[reduce].op else {
        return None;
    };
    if !shape_eq(kz, &kz.class_shape(square), &out_shape) {
        return None;
    }
    let Op::Binary { x: sa, y: sb, bop: BOp::Mul } = kz.ops[square].op else {
        return None;
    };
    if sa != x_expr || sb != x_expr {
        return None;
    }
    dims.extend(kz.class_shape(x_expr).iter().copied());
    dims.extend(kz.class_shape(weight).iter().copied());
    Some((NormMatch { output: out, x: x_expr, weight, eps, out_dtype, out_shape }, steps))
}

fn build_rmsnorm_kernel(kz: &Kernelizer<'_>, m: &NormMatch, steps: &[OutStep], dims: &[OpId]) -> Option<JitKernelData> {
    const THREADS: u32 = 512;
    let producer: Map<OpId, (JitKernelId, usize)> =
        kz.jit_kernels.iter().flat_map(|(kid, d)| d.stores.iter().map(move |&cid| (cid, (kid, 0)))).collect();
    let mut all_dims = dims.to_vec();
    let x_view = collect_view(kz, m.x, &producer, &mut all_dims)?;
    let w_view = collect_view(kz, m.weight, &producer, &mut all_dims)?;
    let order = kz.symbolic_postorder(&all_dims).ok()?;
    let mut kernel = Kernel::new(Dev::Auto);
    let mut loads: Vec<OpId> = Vec::new();
    let mut map: Map<OpId, OpId> = Map::default();
    for &c in &order {
        if let Op::Param { dtype, shape, id: cons_id, .. } = &kz.ops[c].op {
            if !shape.is_null() || *dtype != crate::kernel::IDX_T {
                return None;
            }
            let op_id = kernel.variable(crate::kernel::IDX_T);
            if let Op::Param { id, .. } = &mut kernel.ops[op_id].op {
                *id = *cons_id + 1;
            }
            kernel.set_param_bounds(op_id, (0, Dim::MAX));
            loads.push(c);
            map.insert(c, op_id);
        }
    }
    let mut leaf_params: Map<OpId, OpId> = Map::default();
    let mut ordered_leaves: Vec<OpId> = Vec::new();
    for view in [&x_view, &w_view] {
        for &leaf in &view.leaves {
            if !ordered_leaves.contains(&leaf) {
                ordered_leaves.push(leaf);
            }
        }
    }
    for leaf in ordered_leaves {
        let param = kernel.push_back(Op::Param {
            dtype: kz.class_dtype(leaf),
            kind: ParamKind::Global,
            shape: OpId::NULL,
            id: leaf.0 + 1,
            bounds: 0,
        });
        loads.push(leaf);
        leaf_params.insert(leaf, param);
    }
    let out_param = kernel.push_back(Op::Param {
        dtype: m.out_dtype,
        kind: ParamKind::GlobalMut,
        shape: OpId::NULL,
        id: m.output.0 + 1,
        bounds: 0,
    });
    for &c in &order {
        if map.contains_key(&c) {
            continue;
        }
        let op_id = match &kz.ops[c].op {
            Op::Const(value) => kernel.push_back(Op::Const(*value)),
            Op::Cast { x, dtype } => kernel.cast(*map.get(x)?, *dtype),
            Op::Bitcast { x, dtype } => kernel.bitcast(*map.get(x)?, *dtype),
            Op::Unary { x, uop } => kernel.unary(*map.get(x)?, *uop),
            Op::Binary { x, y, bop } => kernel.binary(*map.get(x)?, *map.get(y)?, *bop),
            Op::Select { cond, if_true, if_false } => kernel.select(*map.get(cond)?, *map.get(if_true)?, *map.get(if_false)?),
            Op::Stack { ops } => {
                let os: Vec<OpId> = ops.iter().map(|o| map.get(o).copied()).collect::<Option<_>>()?;
                kernel.stack(&os)
            }
            Op::Index { vec, idx } => {
                let Op::Stack { ops } = &kz.ops[*vec].op else {
                    return None;
                };
                let selected = *ops.get(*idx)?;
                let mapped = *map.get(&selected)?;
                map.insert(c, mapped);
                continue;
            }
            _ => return None,
        };
        map.insert(c, op_id);
    }
    let out_shape = &m.out_shape;
    let rank = out_shape.len();
    let h_dim = dim_of(&map, out_shape[rank - 1]);
    let zero_i = kernel.const_idx(0i64);
    let one_i = kernel.const_idx(1i64);
    let block_i = kernel.const_idx(i64::from(THREADS));
    let mut rows = one_i;
    for &d in &out_shape[..rank - 1] {
        rows = kernel.mul(rows, dim_of(&map, d));
    }
    let row = kernel.group_range(0, rows);
    let row_coords = unflatten_index(&mut kernel, &map, row, &out_shape[..rank - 1]);
    let tx = kernel.local_range(0, THREADS);
    let h_minus_1 = kernel.sub(h_dim, one_i);
    let padded = kernel.add(h_minus_1, block_i);
    let trips = kernel.div(padded, block_i);
    let zero = kernel.const_val(0.0f32);
    let acc = kernel.storage(DType::F32, MemScope::Register, 1);
    let shared = kernel.storage(DType::F32, MemScope::Local, i64::from(THREADS / 32));
    kernel.store(acc, zero, zero_i);
    kernel.loop_over(trips, |k, trip| {
        let d = k.mad(trip, block_i, tx);
        let valid = k.cmplt(d, h_dim);
        let d_safe = k.select(valid, d, zero_i);
        let mut coords = row_coords.clone();
        coords.push(d_safe);
        let xv = eval_bound_expr(k, &map, kz, &leaf_params, x_view.root, &coords);
        let xf = if k.dtype(xv) == DType::F32 {
            xv
        } else {
            k.cast(xv, DType::F32)
        };
        let sq = k.mul(xf, xf);
        let masked = k.select(valid, sq, zero);
        let prev = k.load(acc, zero_i);
        let sum = k.add(prev, masked);
        k.store(acc, sum, zero_i);
    });
    let partial = kernel.load(acc, zero_i);
    let warp_sum = kernel.warp_reduce(partial);
    let thirty_two = kernel.const_idx(32i64);
    let lane = kernel.mod_(tx, thirty_two);
    let warp_id = kernel.div(tx, thirty_two);
    let is_lane0 = kernel.equal(lane, zero_i);
    kernel.if_over(is_lane0, |k| {
        k.store(shared, warp_sum, warp_id);
    });
    kernel.barrier();
    let total_acc = kernel.storage(DType::F32, MemScope::Register, 1);
    kernel.if_over(is_lane0, |k| {
        k.store(total_acc, zero, zero_i);
        k.loop_over(i64::from(THREADS / 32), |k, i| {
            let v = k.load(shared, i);
            let p = k.load(total_acc, zero_i);
            let s = k.add(p, v);
            k.store(total_acc, s, zero_i);
        });
        let total = k.load(total_acc, zero_i);
        k.store(shared, total, zero_i);
    });
    kernel.barrier();
    let total = kernel.load(shared, zero_i);
    let h_f = kernel.cast(h_dim, DType::F32);
    let mean = kernel.div(total, h_f);
    let eps = kernel.const_val(m.eps);
    let shifted = kernel.add(mean, eps);
    let inv = kernel.rsqrt(shifted);
    kernel.loop_over(trips, |k, trip| {
        let d = k.mad(trip, block_i, tx);
        let valid = k.cmplt(d, h_dim);
        let d_safe = k.select(valid, d, zero_i);
        let mut coords = row_coords.clone();
        coords.push(d_safe);
        let xv = eval_bound_expr(k, &map, kz, &leaf_params, x_view.root, &coords);
        let xf = if k.dtype(xv) == DType::F32 {
            xv
        } else {
            k.cast(xv, DType::F32)
        };
        let wv = eval_bound_expr(k, &map, kz, &leaf_params, w_view.root, &[d_safe]);
        let wf = if k.dtype(wv) == DType::F32 {
            wv
        } else {
            k.cast(wv, DType::F32)
        };
        let xin = k.mul(xf, inv);
        let mut val = k.mul(xin, wf);
        let mut val_dtype = DType::F32;
        for step in steps {
            if let OutStep::Cast(dtype) = step {
                val = k.cast(val, *dtype);
                val_dtype = *dtype;
            }
        }
        if val_dtype != m.out_dtype {
            val = k.cast(val, m.out_dtype);
        }
        let out_idx = flatten_index(k, &map, &coords, out_shape);
        k.if_over(valid, |k| {
            k.store(out_param, val, out_idx);
        });
    });
    Some(JitKernelData { kernel, outputs: Vec::new(), loads, stores: vec![m.output] })
}

impl Kernelizer<'_> {
    /// Add a hand-written fused RMSNorm JIT-kernel candidate for every stored
    /// norm output class visible in the e-graph.
    pub fn fuse_rmsnorm(&mut self) {
        let producer: Map<OpId, (JitKernelId, usize)> = self
            .jit_kernels
            .iter()
            .flat_map(|(kid, data)| data.stores.iter().enumerate().map(move |(si, &cid)| (cid, (kid, si))))
            .collect();
        let mut candidates: Vec<OpId> = producer.keys().copied().collect();
        candidates.sort_by_key(|c| c.0);
        let mut seen: Set<OpId> = Set::default();
        for cid in candidates {
            let mut dims = Vec::new();
            let Some((m, steps)) = match_rmsnorm(self, cid, &mut dims) else {
                continue;
            };
            if !seen.insert(m.output) {
                continue;
            }
            if let Some(data) = build_rmsnorm_kernel(self, &m, &steps, &dims) {
                self.jit_kernels.push(data);
            }
        }
    }

    /// Add a hand-written fused attention JIT-kernel candidate for every
    /// stored attention output class visible in the e-graph.
    pub fn fuse_attention(&mut self) {
        let producer: Map<OpId, (JitKernelId, usize)> = self
            .jit_kernels
            .iter()
            .flat_map(|(kid, data)| data.stores.iter().enumerate().map(move |(si, &cid)| (cid, (kid, si))))
            .collect();
        let mut candidates: Vec<OpId> = producer.keys().copied().collect();
        candidates.sort_by_key(|c| c.0);
        let mut seen: Set<OpId> = Set::default();
        for cid in candidates {
            let mut dims = Vec::new();
            let Some((m, steps)) = match_attention(self, cid, &producer, &mut dims) else {
                continue;
            };
            if !seen.insert(m.output) {
                continue;
            }
            if let Some(data) = build_attention_kernel(self, cid, &steps, &dims) {
                self.jit_kernels.push(data);
            }
        }
    }
}
