// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Pattern-matched fused softmax JIT kernels.
//!
//! This pass runs after the kernelizer has filled every structural gap and
//! produced its competing JIT kernels. It matches the lowered trailing-axis
//! softmax graph (`(x - max) -> exp2 -> / sum`) and adds a hand-written,
//! post-linearize [`JitKernelData`](super::kernelizer::JitKernelData) candidate
//! next to the kernelizer kernels. The normal autotune/extract path then picks
//! whichever candidate is faster.
//!
//! The kernel is written as explicit `Range`/`Loop`/`Storage`/`Load`/`Store`
//! ops, so it bypasses `linearize` (its stores are already indexed). The
//! search passes still optimize it like any other JIT kernel.

use crate::{
    DType, Map, Set,
    graph::kernelizer::{JitKernelData, Kernelizer},
    kernel::{BOp, Dev, Kernel, MemScope, Op, OpId, ParamKind, Pat, UOp},
    shape::Dim,
};

#[derive(Clone, Copy)]
struct SoftmaxMatch {
    /// Graph class produced by the fused kernel (softmax output, possibly
    /// wrapped in a Cast/Contiguous).
    output: OpId,
    /// Graph class consumed by the fused kernel (the softmax input).
    input: OpId,
}

/// Follow view-like graph ops to their source class.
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

/// Match `(x * LOG2_E).exp2()` and return the subtraction class.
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

/// Follow dtype-only casts to their source class.
fn peel_cast(kz: &Kernelizer<'_>, mut cid: OpId) -> OpId {
    let pat = Pat::any([Pat::cast(Pat::bind('x'), 'd'), Pat::bitcast(Pat::bind('x'), 'd')]);
    while let Some(m) = kz.match_pat(kz.graph_id, cid, &pat) {
        cid = m.op('x');
    }
    cid
}

/// Match `e / sum_keepdim(e)` where `e = exp(score - max(score))`, returning
/// the score class (the input to softmax).
fn match_softmax(kz: &Kernelizer<'_>, cid: OpId) -> Option<OpId> {
    let c = peel_cast(kz, cid);
    let m = kz.match_pat(kz.graph_id, c, &Pat::binary(BOp::Div, Pat::bind('e'), Pat::bind('n')))?;
    let (e, den) = (m.op('e'), m.op('n'));
    let diff = match_exp_diff(kz, e)?;
    let sub_pat = Pat::binary(BOp::Sub, Pat::bind('s'), Pat::bind('m'));
    let dm = kz.match_pat(kz.graph_id, peel_views(kz, diff), &sub_pat)?;
    let (score, max_term) = (dm.op('s'), dm.op('m'));
    let den_red = peel_views(kz, den);
    let rm = kz.match_pat(kz.graph_id, den_red, &Pat::reduce(Pat::bind('r'), BOp::Add))?;
    if peel_cast(kz, rm.op('r')) != peel_cast(kz, e) {
        return None;
    }
    let max_red = peel_views(kz, max_term);
    let mm = kz.match_pat(kz.graph_id, max_red, &Pat::reduce(Pat::bind('r'), BOp::Max))?;
    if peel_cast(kz, mm.op('r')) != peel_cast(kz, score) {
        return None;
    }
    Some(score)
}

fn is_external_available(kz: &Kernelizer<'_>, cid: OpId) -> bool {
    let pat = Pat::any([
        Pat::param(),
        Pat::after(Pat::bind('x')),
        Pat::program(),
        Pat::kernel(),
        Pat::to_device(Pat::bind('x')),
    ]);
    kz.match_pat(kz.graph_id, cid, &pat).is_some()
}

fn match_fused_softmax(
    kz: &Kernelizer<'_>,
    output: OpId,
    producer: &Map<OpId, (super::kernelizer::JitKernelId, usize)>,
) -> Option<SoftmaxMatch> {
    // The fused kernel writes the stored output class. Walk through pure
    // dtype/contiguity wrappers around the softmax result so the kernel can
    // produce that materialized class directly.
    let wrap = Pat::any([
        Pat::cast(Pat::bind('x'), 'd'),
        Pat::contiguous(Pat::bind('x')),
        Pat::detach(Pat::bind('x')),
    ]);
    let mut p = output;
    while let Some(m) = kz.match_pat(kz.graph_id, p, &wrap) {
        p = m.op('x');
    }
    let input = match_softmax(kz, p)?;
    if !producer.contains_key(&input) && !is_external_available(kz, input) {
        return None;
    }
    let shape = kz.class_shape(input);
    let out_shape = kz.class_shape(output);
    if shape.is_empty() || shape.len() != out_shape.len() {
        return None;
    }
    Some(SoftmaxMatch { output, input })
}

/// Replay symbolic shape classes into `kernel`, registering every graph dim
/// leaf in `loads` in head-order Param order.
fn replay_dims(kz: &Kernelizer<'_>, dims: &[OpId], kernel: &mut Kernel, loads: &mut Vec<OpId>) -> Option<Vec<OpId>> {
    let order = kz.symbolic_postorder(dims).ok()?;
    let mut map: Map<OpId, OpId> = Map::default();

    // Params must all precede GlobalMut/non-param ops in a post-linearize
    // kernel, so create every Variable leaf first.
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

    dims.iter().map(|d| map.get(d).copied()).collect()
}

fn build_softmax_kernel(kz: &Kernelizer<'_>, m: SoftmaxMatch) -> Option<JitKernelData> {
    let dims = kz.class_shape(m.input);
    if dims.is_empty() {
        return None;
    }
    let in_dtype = kz.class_dtype(m.input);
    let out_dtype = kz.class_dtype(m.output);
    let mut kernel = Kernel::new(Dev::Auto);
    let mut loads: Vec<OpId> = Vec::new();

    let dim_ops = replay_dims(kz, &dims, &mut kernel, &mut loads)?;

    // Data params after the dim Variable params, so Global/Variable params
    // come before the GlobalMut output in head order.
    let x_param =
        kernel.push_back(Op::Param { dtype: in_dtype, kind: ParamKind::Global, shape: OpId::NULL, id: m.input.0 + 1, bounds: 0 });
    loads.push(m.input);
    let out_param = kernel.push_back(Op::Param {
        dtype: out_dtype,
        kind: ParamKind::GlobalMut,
        shape: OpId::NULL,
        id: m.output.0 + 1,
        bounds: 0,
    });

    let n = *dim_ops.last()?;
    let rows = if dim_ops.len() == 1 {
        kernel.const_idx(1i64)
    } else {
        let mut it = dim_ops[..dim_ops.len() - 1].iter().copied();
        let mut r = it.next()?;
        for d in it {
            r = kernel.mul(r, d);
        }
        r
    };

    let row = kernel.group_range(0, rows);
    let base = kernel.mul(row, n);

    let max_acc = kernel.storage(DType::F32, MemScope::Register, 1);
    let neg_inf = kernel.const_val(f32::NEG_INFINITY);
    kernel.store(max_acc, neg_inf, 0i64);
    kernel.loop_over(n, |k, i| {
        let idx = k.add(base, i);
        let xv = k.load(x_param, idx);
        let xv = if in_dtype == DType::F32 { xv } else { k.cast(xv, DType::F32) };
        let prev = k.load(max_acc, 0i64);
        let m = k.max(prev, xv);
        k.store(max_acc, m, 0i64);
    });
    let maxv = kernel.load(max_acc, 0i64);

    let sum_acc = kernel.storage(DType::F32, MemScope::Register, 1);
    let zero = kernel.const_val(0.0f32);
    kernel.store(sum_acc, zero, 0i64);
    let log2e = kernel.const_val(std::f32::consts::LOG2_E);
    kernel.loop_over(n, |k, j| {
        let idx = k.add(base, j);
        let xv = k.load(x_param, idx);
        let xv = if in_dtype == DType::F32 { xv } else { k.cast(xv, DType::F32) };
        let diff = k.sub(xv, maxv);
        let scaled = k.mul(diff, log2e);
        let e = k.exp2(scaled);
        let prev = k.load(sum_acc, 0i64);
        let s = k.add(prev, e);
        k.store(sum_acc, s, 0i64);
    });
    let sumv = kernel.load(sum_acc, 0i64);
    let one = kernel.const_val(1.0f32);
    let recip = kernel.div(one, sumv);
    kernel.loop_over(n, |k, j| {
        let idx = k.add(base, j);
        let xv = k.load(x_param, idx);
        let xv = if in_dtype == DType::F32 { xv } else { k.cast(xv, DType::F32) };
        let diff = k.sub(xv, maxv);
        let scaled = k.mul(diff, log2e);
        let e = k.exp2(scaled);
        let p = k.mul(e, recip);
        let p = if out_dtype == DType::F32 { p } else { k.cast(p, out_dtype) };
        k.store(out_param, p, idx);
    });

    Some(JitKernelData { kernel, outputs: Vec::new(), loads, stores: vec![m.output] })
}

impl Kernelizer<'_> {
    /// Add a hand-written fused softmax JIT-kernel candidate for every stored
    /// softmax expression visible in the e-graph, after the kernelizer has
    /// filled the structural gaps and before the JIT kernels are autotuned.
    pub fn fuse_softmax(&mut self) {
        let mut producer: Map<OpId, (super::kernelizer::JitKernelId, usize)> = Map::default();
        for (kid, data) in self.jit_kernels.iter() {
            for (si, &cid) in data.stores.iter().enumerate() {
                producer.entry(cid).or_insert((kid, si));
            }
        }
        let mut candidates: Vec<OpId> = producer.keys().copied().collect();
        candidates.sort_by_key(|c| c.0);

        let mut matches: Vec<SoftmaxMatch> = Vec::new();
        let mut seen: Set<OpId> = Set::default();
        for cid in candidates {
            if let Some(m) = match_fused_softmax(self, cid, &producer)
                && seen.insert(m.output)
            {
                matches.push(m);
            }
        }
        for m in matches {
            if let Some(data) = build_softmax_kernel(self, m) {
                self.jit_kernels.push(data);
            }
        }
    }
}
