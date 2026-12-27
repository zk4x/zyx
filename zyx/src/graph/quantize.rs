// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Pattern-matched fused q8_1 quantization JIT kernels.
//!
//! Matches the graph expression of llama.cpp's activation q8_1 pre-pass
//! (`d = max(amax / 127, eps)`, `code = round(x / d)`) and adds a hand-written
//! post-linearize [`JitKernelData`] candidate that writes both the `I8` codes
//! and the per-group `F32` scales from one kernel. The normal autotune/extract
//! path picks it over the kernelizer's separate reduce and elementwise
//! kernels.

use crate::{
    DType, Map, Set,
    graph::kernelizer::{JitKernelData, Kernelizer},
    kernel::{BOp, Dev, Kernel, Op, OpId, ParamKind, UOp},
    shape::Dim,
};

#[derive(Clone, Copy)]
struct QuantizeMatch {
    /// Stored graph class of the I8 code output (possibly wrapped in
    /// Contiguous/Detach).
    output_code: OpId,
    /// Graph class of the per-group F32 scale.
    output_scale: OpId,
    /// Graph class of the activation input (before the group reshape).
    input: OpId,
    /// `max(amax / 127, eps)`'s eps.
    eps: f32,
}

fn peel_identity(kz: &Kernelizer<'_>, mut cid: OpId) -> OpId {
    loop {
        match kz.ops[cid].op {
            Op::Contiguous { x } | Op::Detach { x } => cid = x,
            _ => return cid,
        }
    }
}

fn peel_views(kz: &Kernelizer<'_>, mut cid: OpId) -> OpId {
    loop {
        match kz.ops[cid].op {
            Op::Reshape { x, .. }
            | Op::Expand { x, .. }
            | Op::Permute { x, .. }
            | Op::Flip { x, .. }
            | Op::Pad { x, .. }
            | Op::Narrow { x, .. }
            | Op::Cast { x, .. }
            | Op::Bitcast { x, .. }
            | Op::Contiguous { x }
            | Op::Detach { x } => cid = x,
            _ => return cid,
        }
    }
}

fn scalar_const(kz: &Kernelizer<'_>, mut cid: OpId) -> Option<f64> {
    loop {
        if kz.match_pat(kz.graph_id, cid, crate::kernel::Pat::Const).is_some() {
            return kz.graph_class_nodes(kz.graph_id, cid).find_map(|nid| match &kz.ops[nid].op {
                Op::Const(c) => c.as_float(),
                _ => None,
            });
        }
        match kz.ops[cid].op {
            Op::Cast { x, .. }
            | Op::Bitcast { x, .. }
            | Op::Contiguous { x }
            | Op::Detach { x }
            | Op::Expand { x, .. }
            | Op::Reshape { x, .. }
            | Op::Permute { x, .. } => cid = x,
            _ => return None,
        }
    }
}

fn same(kz: &Kernelizer<'_>, a: OpId, b: OpId) -> bool {
    peel_views(kz, a) == peel_views(kz, b)
}

/// Follow order-preserving layout wrappers (reshape/contiguous/detach) to the
/// class that holds the same linear element stream.
fn peel_layout(kz: &Kernelizer<'_>, mut cid: OpId) -> OpId {
    loop {
        match kz.ops[cid].op {
            Op::Reshape { x, .. } | Op::Contiguous { x } | Op::Detach { x } => cid = x,
            _ => return cid,
        }
    }
}

/// Match `x.cmpgt(0) * x`, the graph decomposition of `relu(x)`.
fn match_relu(kz: &Kernelizer<'_>, cid: OpId) -> Option<OpId> {
    let c = peel_identity(kz, cid);
    let Op::Binary { x, y, bop: BOp::Mul } = kz.ops[c].op else {
        return None;
    };
    for (cond_side, val_side) in [(x, y), (y, x)] {
        let Op::Cast { x: cond, dtype } = kz.ops[peel_identity(kz, cond_side)].op else {
            continue;
        };
        if !dtype.is_float() {
            continue;
        }
        let Op::Binary { x: a, y: b, bop: BOp::Cmpgt } = kz.ops[cond].op else {
            continue;
        };
        let (val, zero) = if same(kz, a, val_side) {
            (a, b)
        } else if same(kz, b, val_side) {
            (b, a)
        } else {
            continue;
        };
        if scalar_const(kz, zero) == Some(0.0) && same(kz, val, val_side) {
            return Some(peel_identity(kz, val_side));
        }
    }
    None
}

fn match_neg(kz: &Kernelizer<'_>, cid: OpId) -> Option<OpId> {
    match kz.ops[peel_identity(kz, cid)].op {
        Op::Unary { x, uop: UOp::Neg } => Some(x),
        _ => None,
    }
}

/// Match `relu(x) + relu(-x)`, the graph decomposition of `abs(x)`.
fn match_abs(kz: &Kernelizer<'_>, cid: OpId) -> Option<OpId> {
    let c = peel_identity(kz, cid);
    match kz.ops[c].op {
        Op::Unary { x, uop: UOp::Abs } => Some(x),
        Op::Binary { x, y, bop: BOp::Add } => {
            let a = match_relu(kz, x)?;
            let b = match_relu(kz, y)?;
            if same(kz, a, b) {
                return Some(peel_identity(kz, a));
            }
            if let Some(na) = match_neg(kz, a)
                && same(kz, na, b)
            {
                return Some(peel_identity(kz, b));
            }
            if let Some(nb) = match_neg(kz, b)
                && same(kz, nb, a)
            {
                return Some(peel_identity(kz, a));
            }
            None
        }
        _ => None,
    }
}

/// Match `max(amax / 127, eps)` where `amax` is the max of `abs(groups)`.
fn match_scale(kz: &Kernelizer<'_>, cid: OpId, groups: OpId) -> Option<f32> {
    let c = peel_views(kz, cid);
    let Op::Binary { x, y, bop: BOp::Max } = kz.ops[c].op else {
        return None;
    };
    let (eps, other) = if let Some(v) = scalar_const(kz, x) {
        (v, y)
    } else {
        let v = scalar_const(kz, y)?;
        (v, x)
    };
    let other = peel_views(kz, other);
    let Op::Binary { x: num, y: den, bop: BOp::Div } = kz.ops[other].op else {
        return None;
    };
    if scalar_const(kz, den).is_none_or(|v| (v - 127.0).abs() > 1e-6) {
        return None;
    }
    let Op::Reduce { x: abs_expr, rop: BOp::Max, .. } = kz.ops[peel_views(kz, num)].op else {
        return None;
    };
    let abs_input = match_abs(kz, abs_expr)?;
    if !same(kz, abs_input, groups) {
        return None;
    }
    Some(eps as f32)
}

/// Match `floor(q + 0.5)`.
fn match_round_upper(kz: &Kernelizer<'_>, cid: OpId) -> Option<OpId> {
    let Op::Unary { x: add, uop: UOp::Floor } = kz.ops[peel_identity(kz, cid)].op else {
        return None;
    };
    let Op::Binary { x, y, bop: BOp::Add } = kz.ops[peel_identity(kz, add)].op else {
        return None;
    };
    if scalar_const(kz, x) == Some(0.5) {
        return Some(y);
    }
    if scalar_const(kz, y) == Some(0.5) {
        return Some(x);
    }
    None
}

/// Match `floor(-(q - 0.5)) * -1`.
fn match_round_lower(kz: &Kernelizer<'_>, cid: OpId) -> Option<OpId> {
    let Op::Binary { x, y, bop: BOp::Mul } = kz.ops[peel_identity(kz, cid)].op else {
        return None;
    };
    let (inner, neg_side) = if scalar_const(kz, x) == Some(-1.0) {
        (y, x)
    } else if scalar_const(kz, y) == Some(-1.0) {
        (x, y)
    } else {
        return None;
    };
    let _ = neg_side;
    let Op::Unary { x: neg, uop: UOp::Floor } = kz.ops[peel_identity(kz, inner)].op else {
        return None;
    };
    let Op::Unary { x: sub, uop: UOp::Neg } = kz.ops[peel_identity(kz, neg)].op else {
        return None;
    };
    let Op::Binary { x: a, y: b, bop: BOp::Sub } = kz.ops[peel_identity(kz, sub)].op else {
        return None;
    };
    if scalar_const(kz, b) == Some(0.5) {
        return Some(a);
    }
    if scalar_const(kz, a) == Some(0.5) {
        return Some(b);
    }
    None
}

/// Match the graph decomposition of `q.round()` and return `q`.
fn match_round(kz: &Kernelizer<'_>, cid: OpId) -> Option<OpId> {
    let Op::Select { if_true, if_false, .. } = kz.ops[peel_identity(kz, cid)].op else {
        return None;
    };
    let upper = match_round_upper(kz, if_false)?;
    let lower = match_round_lower(kz, if_true)?;
    if !same(kz, upper, lower) {
        return None;
    }
    Some(upper)
}

/// Match `code = round(groups / expand(scale)).cast(I8)` rooted at a stored
/// code class.
fn match_quantize(kz: &Kernelizer<'_>, cid: OpId) -> Option<QuantizeMatch> {
    let code = peel_identity(kz, cid);
    let Op::Cast { x: rounded, dtype } = kz.ops[code].op else {
        return None;
    };
    if dtype != DType::I8 {
        return None;
    }
    let q = match_round(kz, rounded)?;
    let Op::Binary { x: groups, y: scale_den, bop: BOp::Div } = kz.ops[peel_identity(kz, q)].op else {
        return None;
    };
    let groups = peel_identity(kz, groups);
    let Op::Reshape { x: input, .. } = kz.ops[groups].op else {
        return None;
    };
    let scale_root = peel_views(kz, scale_den);
    let eps = match_scale(kz, scale_root, groups)?;
    Some(QuantizeMatch { output_code: cid, output_scale: scale_root, input, eps })
}

fn is_external_available(kz: &Kernelizer<'_>, cid: OpId) -> bool {
    let pat = crate::kernel::Pat::any([
        crate::kernel::Pat::param(),
        crate::kernel::Pat::after(crate::kernel::Pat::bind('x')),
        crate::kernel::Pat::program(),
        crate::kernel::Pat::kernel(),
        crate::kernel::Pat::to_device(crate::kernel::Pat::bind('x')),
    ]);
    kz.match_pat(kz.graph_id, cid, &pat).is_some()
}

fn build_quantize_kernel(kz: &Kernelizer<'_>, m: QuantizeMatch) -> Option<JitKernelData> {
    let code_shape = kz.class_shape(m.output_code);
    let scale_shape = kz.class_shape(m.output_scale);
    let input_shape = kz.class_shape(m.input);
    if code_shape.is_empty() {
        return None;
    }
    let group_dim = kz.resolve_symbolic_class(kz.graph_id, *code_shape.last()?).and_then(|c| c.as_dim())?;
    if group_dim <= 0 || group_dim > i64::from(u16::MAX) {
        return None;
    }
    let group_size = u16::try_from(group_dim).ok()?;
    let mut dims: Vec<OpId> = Vec::new();
    dims.extend_from_slice(&input_shape);
    dims.extend_from_slice(&code_shape);
    dims.extend_from_slice(&scale_shape);
    let order = kz.symbolic_postorder(&dims).ok()?;
    let mut kernel = Kernel::new(Dev::Auto);
    let mut loads: Vec<OpId> = Vec::new();
    let mut map: Map<OpId, OpId> = Map::default();

    for &c in &order {
        if let Op::Param { kind, dtype, shape, id: cons_id, .. } = &kz.ops[c].op {
            if *kind != ParamKind::Variable || !shape.is_null() || *dtype != crate::kernel::IDX_T {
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

    let in_dtype = kz.class_dtype(m.input);
    let code_dtype = kz.class_dtype(m.output_code);
    let scale_dtype = kz.class_dtype(m.output_scale);
    let x_param = kernel.push_back(Op::Param {
        dtype: in_dtype,
        kind: ParamKind::Global,
        shape: OpId::NULL,
        id: m.input.0 + 1,
        bounds: 0,
    });
    loads.push(m.input);
    let code_param = kernel.push_back(Op::Param {
        dtype: code_dtype,
        kind: ParamKind::GlobalMut,
        shape: OpId::NULL,
        id: m.output_code.0 + 1,
        bounds: 0,
    });
    let scale_param = kernel.push_back(Op::Param {
        dtype: scale_dtype,
        kind: ParamKind::GlobalMut,
        shape: OpId::NULL,
        id: m.output_scale.0 + 1,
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
            Op::Select { cond, if_true, if_false } => {
                kernel.select(*map.get(cond)?, *map.get(if_true)?, *map.get(if_false)?)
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

    let dim_of = |map: &Map<OpId, OpId>, d: OpId| -> Option<OpId> { map.get(&d).copied() };
    let mut outer = kernel.const_idx(1i64);
    for &d in &code_shape[..code_shape.len() - 1] {
        let dim = dim_of(&map, d)?;
        outer = kernel.mul(outer, dim);
    }
    let group = kernel.group_range(0, outer);
    let g_size_idx = kernel.const_idx(group_dim);
    let base = kernel.mul(group, g_size_idx);
    let lane = kernel.unroll(1, group_size);
    let idx = kernel.add(base, lane);
    let raw = kernel.load(x_param, idx);
    let vals = if in_dtype == DType::F32 {
        raw
    } else {
        kernel.cast(raw, DType::F32)
    };
    let av = kernel.abs(vals);
    let amax = kernel.reduce_max(av, lane);
    let c127 = kernel.const_val(127.0f32);
    let scaled = kernel.div(amax, c127);
    let eps = kernel.const_val(m.eps);
    let scale = kernel.max(scaled, eps);
    kernel.store(scale_param, scale, group);
    let qf = kernel.div(vals, scale);
    let rounded = kernel.unary(qf, UOp::RoundNEven);
    let code = kernel.cast(rounded, code_dtype);
    kernel.store(code_param, code, idx);

    Some(JitKernelData { kernel, outputs: Vec::new(), loads, stores: vec![m.output_code, m.output_scale] })
}

impl Kernelizer<'_> {
    /// Add a hand-written fused q8_1 quantization JIT-kernel candidate for
    /// every stored activation code expression.
    pub fn fuse_quantize(&mut self) {
        let producer: Map<OpId, (super::kernelizer::JitKernelId, usize)> = self
            .jit_kernels
            .iter()
            .flat_map(|(kid, data)| data.stores.iter().enumerate().map(move |(si, &cid)| (cid, (kid, si))))
            .collect();
        let mut candidates: Vec<OpId> = producer.keys().copied().collect();
        candidates.sort_by_key(|c| c.0);
        let mut matches: Vec<QuantizeMatch> = Vec::new();
        let mut seen: Set<OpId> = Set::default();
        for cid in candidates {
            let Some(mut m) = match_quantize(self, cid) else {
                continue;
            };
            if !seen.insert(m.output_code) {
                continue;
            }
            if !producer.contains_key(&m.input) && !is_external_available(self, m.input) {
                let input_base = peel_layout(self, m.input);
                let Some(&stored) = producer.keys().find(|&&p| peel_layout(self, p) == input_base) else {
                    continue;
                };
                m.input = stored;
            }
            matches.push(m);
        }
        for m in matches {
            if let Some(data) = build_quantize_kernel(self, m) {
                self.jit_kernels.push(data);
            }
        }
    }
}
