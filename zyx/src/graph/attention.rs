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
    kernel::{BOp, Dev, Kernel, MemScope, Op, OpId, ParamKind, UOp},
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
enum ViewStep {
    Identity,
    Permute {
        axes: Vec<u8>,
    },
    Reshape {
        child_shape: Vec<OpId>,
        parent_shape: Vec<OpId>,
    },
    Expand {
        child_shape: Vec<OpId>,
        parent_shape: Vec<OpId>,
    },
    Narrow {
        axis: u8,
        start: OpId,
    },
    Flip {
        axes: Vec<u8>,
        parent_shape: Vec<OpId>,
    },
}

#[derive(Clone)]
struct BoundView {
    source: OpId,
    source_shape: Vec<OpId>,
    source_dtype: DType,
    logical_dtype: DType,
    path: Vec<ViewStep>,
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

/// Replay shape/scalar classes into the kernel, creating every Variable param
/// first so head-order params match `loads`.
fn replay_scalars(kz: &Kernelizer<'_>, needed: &[OpId], kernel: &mut Kernel, loads: &mut Vec<OpId>) -> Option<Map<OpId, OpId>> {
    let order = kz.symbolic_postorder(needed).ok()?;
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
    Some(map)
}

fn peel_id(kz: &Kernelizer<'_>, mut cid: OpId) -> OpId {
    loop {
        match &kz.ops[cid].op {
            Op::Cast { x, .. } | Op::Bitcast { x, .. } | Op::Contiguous { x } | Op::Detach { x } => cid = *x,
            _ => return cid,
        }
    }
}

fn peel_views(kz: &Kernelizer<'_>, mut cid: OpId) -> OpId {
    loop {
        match &kz.ops[cid].op {
            Op::Reshape { x, .. }
            | Op::Expand { x, .. }
            | Op::Permute { x, .. }
            | Op::Flip { x, .. }
            | Op::Pad { x, .. }
            | Op::Narrow { x, .. }
            | Op::Cast { x, .. }
            | Op::Bitcast { x, .. }
            | Op::Contiguous { x }
            | Op::Detach { x } => cid = *x,
            _ => return cid,
        }
    }
}

fn match_exp_diff(kz: &Kernelizer<'_>, e: OpId) -> Option<OpId> {
    let e = peel_views(kz, e);
    let Op::Unary { x, uop: UOp::Exp2 } = &kz.ops[e].op else {
        return None;
    };
    let inner = peel_views(kz, *x);
    let Op::Binary { x: a, y: b, bop: BOp::Mul } = &kz.ops[inner].op else {
        return None;
    };
    for candidate in [*a, *b] {
        let c = peel_views(kz, candidate);
        if matches!(&kz.ops[c].op, Op::Binary { bop: BOp::Sub, .. }) {
            return Some(c);
        }
    }
    None
}

fn match_softmax_score(kz: &Kernelizer<'_>, cid: OpId) -> Option<OpId> {
    let c = peel_id(kz, cid);
    let Op::Binary { x: e, y: den, bop: BOp::Div } = &kz.ops[c].op else {
        return None;
    };
    let diff = match_exp_diff(kz, *e)?;
    let Op::Binary { x: score, y: max_term, bop: BOp::Sub } = &kz.ops[peel_views(kz, diff)].op else {
        return None;
    };
    let den_red = peel_views(kz, *den);
    let Op::Reduce { x: den_src, rop: BOp::Add, .. } = &kz.ops[den_red].op else {
        return None;
    };
    if peel_id(kz, *den_src) != peel_id(kz, *e) {
        return None;
    }
    let max_red = peel_views(kz, *max_term);
    let Op::Reduce { x: max_src, rop: BOp::Max, .. } = &kz.ops[max_red].op else {
        return None;
    };
    if peel_id(kz, *max_src) != peel_id(kz, *score) {
        return None;
    }
    let score_shape = kz.class_shape(*score);
    if score_shape.len() != 4 {
        return None;
    }
    let prefix = &score_shape[..3];
    if kz.class_shape(den_red) != prefix || kz.class_shape(max_red) != prefix {
        return None;
    }
    Some(*score)
}

fn is_const_one(kz: &Kernelizer<'_>, d: OpId) -> bool {
    matches!(&kz.ops[d].op, Op::Const(c) if c.as_dim() == Some(1))
}

fn reshape_operand(kz: &Kernelizer<'_>, cid: OpId) -> Option<(OpId, Vec<OpId>)> {
    let mut c = peel_id(kz, cid);
    if matches!(&kz.ops[c].op, Op::Expand { .. }) {
        let Op::Expand { x, .. } = &kz.ops[c].op else { unreachable!() };
        c = peel_id(kz, *x);
    }
    let Op::Reshape { x, .. } = &kz.ops[c].op else {
        return None;
    };
    Some((*x, kz.class_shape(c)))
}

fn match_dot(kz: &Kernelizer<'_>, cid: OpId) -> Option<DotMatch> {
    let red = peel_id(kz, cid);
    let Op::Reduce { x, rop: BOp::Add, .. } = &kz.ops[red].op else {
        return None;
    };
    let mul_c = peel_id(kz, *x);
    let Op::Binary { x: a, y: b, bop: BOp::Mul } = &kz.ops[mul_c].op else {
        return None;
    };
    let (base_a, sh_a) = reshape_operand(kz, *a)?;
    let (base_b, sh_b) = reshape_operand(kz, *b)?;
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
        sh[..m - 2] == base[..m - 2] && is_const_one(kz, sh[m - 2]) && sh[m - 1] == base[m - 2]
    };
    let rhs_ok = |sh: &[OpId], base: &[OpId]| -> bool {
        if base.len() + 1 != sh.len() || m < 3 {
            return false;
        }
        sh[..m - 3] == base[..m - 3] && is_const_one(kz, sh[m - 3]) && sh[m - 2] == base[m - 3] && sh[m - 1] == base[m - 2]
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
        if lhs_shape[i] != rhs_shape[i] || lhs_shape[i] != out_shape[i] {
            return None;
        }
    }
    if lhs_shape[r - 1] != rhs_shape[r - 1] {
        return None;
    }
    if out_shape[r - 2] != lhs_shape[r - 2] || out_shape[r - 1] != rhs_shape[r - 2] {
        return None;
    }
    Some(DotMatch { lhs, rhs, lhs_shape, rhs_shape, out_shape })
}

fn scalar_const(kz: &Kernelizer<'_>, mut cid: OpId) -> Option<f64> {
    loop {
        match &kz.ops[cid].op {
            Op::Const(c) => return c.as_float(),
            Op::Cast { x, .. }
            | Op::Bitcast { x, .. }
            | Op::Contiguous { x }
            | Op::Detach { x }
            | Op::Expand { x, .. }
            | Op::Reshape { x, .. }
            | Op::Permute { x, .. } => cid = *x,
            _ => return None,
        }
    }
}

fn match_scaled_dot(kz: &Kernelizer<'_>, cid: OpId) -> Option<(DotMatch, f32)> {
    let mul = peel_id(kz, cid);
    let Op::Binary { x, y, bop: BOp::Mul } = &kz.ops[mul].op else {
        return None;
    };
    for (const_c, dot_c) in [(*x, *y), (*y, *x)] {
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
    producer.contains_key(&cid)
        || kz.graph_class_nodes(kz.graph_id, cid).any(|nid| {
            matches!(
                &kz.ops[nid].op,
                Op::Param { .. } | Op::After { .. } | Op::Program { .. } | Op::Kernel(_) | Op::ToDevice { .. }
            )
        })
}

fn collect_view(
    kz: &Kernelizer<'_>,
    start: OpId,
    producer: &Map<OpId, (JitKernelId, usize)>,
    dims: &mut Vec<OpId>,
) -> Option<BoundView> {
    let logical_dtype = kz.class_dtype(start);
    let mut cur = start;
    let mut path = Vec::new();
    loop {
        let shape = kz.class_shape(cur);
        dims.extend(shape.iter().copied());
        if is_available(kz, cur, producer) {
            return Some(BoundView { source: cur, source_shape: shape, source_dtype: kz.class_dtype(cur), logical_dtype, path });
        }
        match &kz.ops[cur].op {
            Op::Cast { x, .. } | Op::Bitcast { x, .. } | Op::Contiguous { x } | Op::Detach { x } => {
                path.push(ViewStep::Identity);
                cur = *x;
            }
            Op::Permute { x, axes } => {
                path.push(ViewStep::Permute { axes: axes.iter().map(|&a| a as u8).collect() });
                cur = *x;
            }
            Op::Flip { x, axes } => {
                let parent_shape = kz.class_shape(*x);
                dims.extend(parent_shape.iter().copied());
                path.push(ViewStep::Flip { axes: axes.iter().map(|&a| a as u8).collect(), parent_shape });
                cur = *x;
            }
            Op::Reshape { x, .. } => {
                let parent_shape = kz.class_shape(*x);
                dims.extend(parent_shape.iter().copied());
                path.push(ViewStep::Reshape { child_shape: shape, parent_shape });
                cur = *x;
            }
            Op::Expand { x, .. } => {
                let parent_shape = kz.class_shape(*x);
                dims.extend(parent_shape.iter().copied());
                path.push(ViewStep::Expand { child_shape: shape, parent_shape });
                cur = *x;
            }
            Op::Narrow { x, axis, start, .. } => {
                let parent_shape = kz.class_shape(*x);
                dims.extend(parent_shape.iter().copied());
                dims.push(*start);
                path.push(ViewStep::Narrow { axis: *axis as u8, start: *start });
                cur = *x;
            }
            _ => return None,
        }
    }
}

fn collect_output(kz: &Kernelizer<'_>, out: OpId, dims: &mut Vec<OpId>) -> Option<(OpId, Vec<OutStep>)> {
    let mut cur = out;
    let mut down = Vec::new();
    loop {
        let shape = kz.class_shape(cur);
        dims.extend(shape.iter().copied());
        match &kz.ops[cur].op {
            Op::Cast { x, dtype } => {
                down.push(OutStep::Cast(*dtype));
                cur = *x;
            }
            Op::Bitcast { x, .. } | Op::Contiguous { x } | Op::Detach { x } => {
                down.push(OutStep::Identity);
                cur = *x;
            }
            Op::Permute { x, axes } => {
                down.push(OutStep::Permute { axes: axes.iter().map(|&a| a as u8).collect() });
                cur = *x;
            }
            Op::Reshape { x, .. } => {
                let parent_shape = kz.class_shape(*x);
                dims.extend(parent_shape.iter().copied());
                down.push(OutStep::Reshape { parent_shape, child_shape: shape });
                cur = *x;
            }
            _ => break,
        }
    }
    if !matches!(&kz.ops[cur].op, Op::Reduce { rop: BOp::Add, .. }) {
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
    if kz.class_shape(probs) != score_shape {
        return None;
    }
    if pv.out_shape[..3] != score_shape[..3] {
        return None;
    }
    let score_c = peel_id(kz, score);
    let (qk, scale, mask) = match &kz.ops[score_c].op {
        Op::Binary { x, y, bop: BOp::Add } => {
            if let Some((dot, scale)) = match_scaled_dot(kz, *x) {
                (dot, scale, Some(*y))
            } else if let Some((dot, scale)) = match_scaled_dot(kz, *y) {
                (dot, scale, Some(*x))
            } else {
                return None;
            }
        }
        _ => {
            let (dot, scale) = match_scaled_dot(kz, score_c)?;
            (dot, scale, None)
        }
    };
    if qk.out_shape != score_shape {
        return None;
    }
    // q: [B,H,S,D], k: [B,H,T,D], v_t: [B,H,D,T]
    if qk.lhs_shape[..3] != score_shape[..3] || qk.rhs_shape[..2] != score_shape[..2] {
        return None;
    }
    if qk.rhs_shape[2] != score_shape[3] {
        return None;
    }
    if pv.rhs_shape[..2] != score_shape[..2] || pv.rhs_shape[3] != score_shape[3] || pv.rhs_shape[2] != pv.out_shape[3] {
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

fn map_view_back(k: &mut Kernel, map: &Map<OpId, OpId>, view: &BoundView, coords: &[OpId]) -> OpId {
    let mut coords = coords.to_vec();
    for step in &view.path {
        match step {
            ViewStep::Identity => {}
            ViewStep::Permute { axes } => {
                let mut inv = vec![0usize; axes.len()];
                for (i, &a) in axes.iter().enumerate() {
                    inv[a as usize] = i;
                }
                coords = inv.iter().map(|&j| coords[j]).collect();
            }
            ViewStep::Reshape { child_shape, parent_shape } => {
                let flat = flatten_index(k, map, &coords, child_shape);
                coords = unflatten_index(k, map, flat, parent_shape);
            }
            ViewStep::Expand { child_shape, parent_shape } => {
                let offset = child_shape.len() - parent_shape.len();
                let zero = k.const_idx(0i64);
                let mut out = Vec::with_capacity(parent_shape.len());
                for a in 0..parent_shape.len() {
                    let child_dim = child_shape[offset + a];
                    let parent_dim = parent_shape[a];
                    let broadcast = is_const_one_kernel(k, map, parent_dim) && !is_const_one_kernel(k, map, child_dim);
                    out.push(if broadcast { zero } else { coords[offset + a] });
                }
                coords = out;
            }
            ViewStep::Narrow { axis, start } => {
                let start_op = dim_of(map, *start);
                coords[*axis as usize] = k.add(coords[*axis as usize], start_op);
            }
            ViewStep::Flip { axes, parent_shape } => {
                let one = k.const_idx(1i64);
                for &axis in axes {
                    let len = dim_of(map, parent_shape[axis as usize]);
                    let last = k.sub(len, one);
                    coords[axis as usize] = k.sub(last, coords[axis as usize]);
                }
            }
        }
    }
    flatten_index(k, map, &coords, &view.source_shape)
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

fn load_view_f32(k: &mut Kernel, param: OpId, idx: OpId, source_dtype: DType, logical_dtype: DType) -> OpId {
    let mut v = k.load(param, idx);
    if source_dtype != logical_dtype {
        v = k.cast(v, logical_dtype);
    }
    if logical_dtype != DType::F32 {
        v = k.cast(v, DType::F32);
    }
    v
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

    let map = replay_scalars(kz, &all_dims, &mut kernel, &mut loads)?;

    // Data params after all Variable dim params.
    let q_param = kernel.push_back(Op::Param {
        dtype: q_view.source_dtype,
        kind: ParamKind::Global,
        shape: OpId::NULL,
        id: q_view.source.0 + 1,
        bounds: 0,
    });
    loads.push(q_view.source);
    let k_param = kernel.push_back(Op::Param {
        dtype: k_view.source_dtype,
        kind: ParamKind::Global,
        shape: OpId::NULL,
        id: k_view.source.0 + 1,
        bounds: 0,
    });
    loads.push(k_view.source);
    let v_param = kernel.push_back(Op::Param {
        dtype: v_view.source_dtype,
        kind: ParamKind::Global,
        shape: OpId::NULL,
        id: v_view.source.0 + 1,
        bounds: 0,
    });
    loads.push(v_view.source);
    let mask_param = mask_view.as_ref().map(|mv| {
        let p = kernel.push_back(Op::Param {
            dtype: mv.source_dtype,
            kind: ParamKind::Global,
            shape: OpId::NULL,
            id: mv.source.0 + 1,
            bounds: 0,
        });
        loads.push(mv.source);
        p
    });
    let out_param = kernel.push_back(Op::Param {
        dtype: m.out_dtype,
        kind: ParamKind::GlobalMut,
        shape: OpId::NULL,
        id: m.output.0 + 1,
        bounds: 0,
    });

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
            let q_idx = map_view_back(k, &map, &q_view, &[b_idx, h_idx, s_idx, dd]);
            let k_idx = map_view_back(k, &map, &k_view, &[b_idx, h_idx, t, dd]);
            let qv = load_view_f32(k, q_param, q_idx, q_view.source_dtype, q_view.logical_dtype);
            let kv = load_view_f32(k, k_param, k_idx, k_view.source_dtype, k_view.logical_dtype);
            let prod = k.mul(qv, kv);
            let prev = k.load(dot_acc, idx0);
            let sum = k.add(prev, prod);
            k.store(dot_acc, sum, idx0);
        });
        let dot = k.load(dot_acc, idx0);
        let mut sc = k.mul(dot, scale);
        if let (Some(mv), Some(mp)) = (&mask_view, mask_param) {
            let m_idx = map_view_back(k, &map, mv, &[b_idx, h_idx, s_idx, t]);
            let mv_val = load_view_f32(k, mp, m_idx, mv.source_dtype, mv.logical_dtype);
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
        let v_idx = map_view_back(k, &map, &v_view, &[b_idx, h_idx, d_out, t]);
        let vv = load_view_f32(k, v_param, v_idx, v_view.source_dtype, v_view.logical_dtype);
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

impl Kernelizer<'_> {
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
        if std::env::var_os("ZYX_ATT_DEBUG").is_some() {
            for &cid in &candidates {
                let (kid, si) = producer[&cid];
                let kernel = &self.jit_kernels[kid].kernel;
                let shape = self.class_shape(cid);
                let dims: Vec<Option<i64>> =
                    shape.iter().map(|&d| self.resolve_symbolic_class(self.graph_id, d).and_then(|v| v.as_dim())).collect();
                eprintln!(
                    "ATT_CAND {cid:?} kernel={:?} store={si} name={} shape={dims:?} dtype={:?}",
                    kid,
                    kernel.name(),
                    self.class_dtype(cid)
                );
            }
        }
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
