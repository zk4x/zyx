// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0
use crate::{
    DType, Map, Set,
    dtype::Constant,
    graph::{Graph, GraphId, Op, OpId},
    kernel::{BOp, UOp},
    runtime::{Runtime, TensorData},
    shape::{Dim, UAxis},
    tensor::TensorId,
    types::TinyVec,
};
use std::collections::BTreeSet;

impl Runtime {
    pub(crate) fn gradient(&mut self, target: TensorId, sources: Set<TensorId>, graph_id: GraphId) -> Map<TensorId, TensorId> {
        let target_class = match self.tensors[target] {
            TensorData::Graph { class_id, .. }
            | TensorData::GraphLeaf { class_id, .. }
            | TensorData::Promoted { class_id, .. } => class_id,
            TensorData::Eager { .. } | TensorData::Leaf { .. } | TensorData::PendingLeaf { .. } | TensorData::Symbolic { .. } => {
                panic!("gradient on non-graph tensor")
            }
        };
        let source_classes: Set<OpId> = sources
            .iter()
            .map(|tid| match self.tensors[*tid] {
                TensorData::Graph { class_id, .. }
                | TensorData::GraphLeaf { class_id, .. }
                | TensorData::Promoted { class_id, .. } => class_id,
                TensorData::Eager { .. }
                | TensorData::Leaf { .. }
                | TensorData::PendingLeaf { .. }
                | TensorData::Symbolic { .. } => {
                    panic!("one of the sources is non-graph tensor: {tid}")
                }
            })
            .collect();

        let output_set: BTreeSet<OpId> = [target_class].into();
        let topo = self.graphs[graph_id].build_topo(&output_set, &source_classes);

        let mut grads: Map<OpId, OpId> = Map::default();

        // Seed gradient: ones expanded to the target's shape. Never a bare
        // const — a const class has no producer path, so it cannot be realized
        // as a tape output on its own. (Rank-0 targets keep the bare const;
        // the kernelizer stores consts like any other value.)
        let target_dtype = self.graphs[graph_id].dtype(target_class);
        let one_cid = self.push_const(graph_id, Constant::new(1u8).cast(target_dtype));
        let target_dims = self.graphs[graph_id].shape(target_class);
        let ones = if target_dims.is_empty() {
            one_cid
        } else {
            let shape_class = self.shape_class(graph_id, target_dims);
            self.push_op(graph_id, Op::Expand { x: one_cid, shape: shape_class })
        };
        grads.insert(target_class, ones);

        for &cid in &topo {
            let Some(&grad) = grads.get(&cid) else {
                continue;
            };

            let nid = cid;
            if matches!(&self.graphs[graph_id].ops[nid].op, Op::Param { .. } | Op::Const { .. } | Op::Program { .. }) {
                continue;
            }

            match self.graphs[graph_id].ops[nid].op {
                Op::Unary { x, uop } => match uop {
                    UOp::Neg => {
                        let g = self.push_op(graph_id, Op::Unary { x: grad, uop: UOp::Neg });
                        accum_grad(self, graph_id, &mut grads, x, g);
                    }
                    UOp::Reciprocal => {
                        let z_sq = self.push_binary_node(graph_id, cid, cid, BOp::Mul);
                        let neg_z_sq = self.push_op(graph_id, Op::Unary { x: z_sq, uop: UOp::Neg });
                        let g = self.push_binary_node(graph_id, grad, neg_z_sq, BOp::Mul);
                        accum_grad(self, graph_id, &mut grads, x, g);
                    }
                    UOp::Exp2 => {
                        // `ln(2)` at the gradient's own precision: an F64
                        // spelling in an F32 graph promotes the multiply to
                        // F64, and Vulkan cannot store that into an F32 buffer.
                        let x_dtype = self.graphs[graph_id].dtype(x);
                        let ln2_cid = self.push_const(
                            graph_id,
                            match x_dtype {
                                DType::F64 => Constant::new(std::f64::consts::LN_2),
                                _ => Constant::new(std::f32::consts::LN_2),
                            },
                        );
                        let z_ln2 = self.push_binary_node(graph_id, cid, ln2_cid, BOp::Mul);
                        let g = self.push_binary_node(graph_id, grad, z_ln2, BOp::Mul);
                        accum_grad(self, graph_id, &mut grads, x, g);
                    }
                    UOp::Log2 => {
                        let x_dtype = self.graphs[graph_id].dtype(x);
                        let ln2_cid = self.push_const(
                            graph_id,
                            match x_dtype {
                                DType::F64 => Constant::new(std::f64::consts::LN_2),
                                _ => Constant::new(std::f32::consts::LN_2),
                            },
                        );
                        let x_ln2 = self.push_binary_node(graph_id, x, ln2_cid, BOp::Mul);
                        let g = self.push_binary_node(graph_id, grad, x_ln2, BOp::Div);
                        accum_grad(self, graph_id, &mut grads, x, g);
                    }
                    UOp::Sqrt => {
                        let two_cid = self.push_const(graph_id, Constant::new(2));
                        let z2 = self.push_binary_node(graph_id, cid, two_cid, BOp::Mul);
                        let g = self.push_binary_node(graph_id, grad, z2, BOp::Div);
                        accum_grad(self, graph_id, &mut grads, x, g);
                    }
                    UOp::Rsqrt => {
                        // dz/dx = -z^3/2 where z = rsqrt(x).
                        let z2 = self.push_binary_node(graph_id, cid, cid, BOp::Mul);
                        let z3 = self.push_binary_node(graph_id, z2, cid, BOp::Mul);
                        let two_cid = self.push_const(graph_id, Constant::new(2));
                        let z3_2 = self.push_binary_node(graph_id, z3, two_cid, BOp::Div);
                        let neg = self.push_op(graph_id, Op::Unary { x: z3_2, uop: UOp::Neg });
                        let g = self.push_binary_node(graph_id, grad, neg, BOp::Mul);
                        accum_grad(self, graph_id, &mut grads, x, g);
                    }
                    UOp::Sin => {
                        let cos_x = self.push_op(graph_id, Op::Unary { x, uop: UOp::Cos });
                        let g = self.push_binary_node(graph_id, grad, cos_x, BOp::Mul);
                        accum_grad(self, graph_id, &mut grads, x, g);
                    }
                    UOp::Cos => {
                        let sin_x = self.push_op(graph_id, Op::Unary { x, uop: UOp::Sin });
                        let neg_sin = self.push_op(graph_id, Op::Unary { x: sin_x, uop: UOp::Neg });
                        let g = self.push_binary_node(graph_id, grad, neg_sin, BOp::Mul);
                        accum_grad(self, graph_id, &mut grads, x, g);
                    }
                    UOp::Abs => {
                        let zero = self.push_const(graph_id, Constant::new(0u8));
                        let one = self.push_const(graph_id, Constant::new(1u8));
                        let neg_one = self.push_const(graph_id, Constant::new(-1i8));
                        let is_pos = self.push_binary_node(graph_id, x, zero, BOp::Cmpgt);
                        let is_neg = self.push_binary_node(graph_id, x, zero, BOp::Cmplt);
                        let sign_pos = self.push_binary_node(graph_id, is_pos, one, BOp::Mul);
                        let sign_neg = self.push_binary_node(graph_id, is_neg, neg_one, BOp::Mul);
                        let sign = self.push_binary_node(graph_id, sign_pos, sign_neg, BOp::Add);
                        let g = self.push_binary_node(graph_id, grad, sign, BOp::Mul);
                        accum_grad(self, graph_id, &mut grads, x, g);
                    }
                    UOp::Floor | UOp::Trunc | UOp::RoundNEven | UOp::BitNot | UOp::Not => {}
                },
                Op::Binary { x, y, bop } => match bop {
                    BOp::Add => {
                        accum_grad(self, graph_id, &mut grads, x, grad);
                        accum_grad(self, graph_id, &mut grads, y, grad);
                    }
                    BOp::Sub => {
                        accum_grad(self, graph_id, &mut grads, x, grad);
                        let neg_grad = self.push_op(graph_id, Op::Unary { x: grad, uop: UOp::Neg });
                        accum_grad(self, graph_id, &mut grads, y, neg_grad);
                    }
                    BOp::Mul => {
                        let gx = self.push_binary_node(graph_id, grad, y, BOp::Mul);
                        accum_grad(self, graph_id, &mut grads, x, gx);
                        let gy = self.push_binary_node(graph_id, grad, x, BOp::Mul);
                        accum_grad(self, graph_id, &mut grads, y, gy);
                    }
                    BOp::Div => {
                        let gx = self.push_binary_node(graph_id, grad, y, BOp::Div);
                        accum_grad(self, graph_id, &mut grads, x, gx);
                        let neg_grad = self.push_op(graph_id, Op::Unary { x: grad, uop: UOp::Neg });
                        let x_mul = self.push_binary_node(graph_id, neg_grad, x, BOp::Mul);
                        let y_sq = self.push_binary_node(graph_id, y, y, BOp::Mul);
                        let gy = self.push_binary_node(graph_id, x_mul, y_sq, BOp::Div);
                        accum_grad(self, graph_id, &mut grads, y, gy);
                    }
                    BOp::Pow => {
                        // Guarded chain rule, mirroring tinygrad's gradient
                        // rule (`mixin/gradient.py`, `Ops.POW`):
                        //   gx = ctx * where(y==0, y, y*x^(y-1))
                        //   gy = ctx * where(x==0, where(y<0, -inf, 0),
                        //                    ret*log2(x)*ln2)
                        // The guards select exact values at the x==0 / y==0
                        // singularities, where the raw forms divide by zero /
                        // take log(0). tinygrad coerces its `math.log(2.0)`
                        // (f64) to the result dtype via `const_like`; the f32
                        // ln2 spelling here passes the f32 AND f64 gradient
                        // tests as-is, and every select arm stays dtype-exact
                        // so `verify` holds.
                        let one = self.push_const(graph_id, Constant::new(1u8));
                        let y_1 = self.push_binary_node(graph_id, y, one, BOp::Sub);
                        let x_pow_ym1 = self.push_binary_node(graph_id, x, y_1, BOp::Pow);
                        let y_mul = self.push_binary_node(graph_id, y, x_pow_ym1, BOp::Mul);
                        let y_dtype = self.graphs[graph_id].dtype(y);
                        let y_zero = self.push_const(graph_id, y_dtype.zero_constant());
                        let y_is_zero = self.push_binary_node(graph_id, y, y_zero, BOp::Eq);
                        let gx_numer = self.push_op(graph_id, Op::Select { cond: y_is_zero, if_true: y, if_false: y_mul });
                        let gx = self.push_binary_node(graph_id, grad, gx_numer, BOp::Mul);
                        accum_grad(self, graph_id, &mut grads, x, gx);
                        let x_dtype = self.graphs[graph_id].dtype(x);
                        let x_zero = self.push_const(graph_id, x_dtype.zero_constant());
                        let x_is_zero = self.push_binary_node(graph_id, x, x_zero, BOp::Eq);
                        let log2_x = self.push_op(graph_id, Op::Unary { x, uop: UOp::Log2 });
                        // `ln(2)` at the gradient's own precision: an F32
                        // spelling in an F64 graph misses `grad_pow_*`'s
                        // 1e-12 tolerance by the constant's own rounding.
                        let ln2_cid = self.push_const(
                            graph_id,
                            match y_dtype {
                                DType::F64 => Constant::new(std::f64::consts::LN_2),
                                _ => Constant::new(std::f32::consts::LN_2),
                            },
                        );
                        let z_log2 = self.push_binary_node(graph_id, cid, log2_x, BOp::Mul);
                        let z_lnx = self.push_binary_node(graph_id, z_log2, ln2_cid, BOp::Mul);
                        let y_is_neg = self.push_binary_node(graph_id, y, y_zero, BOp::Cmplt);
                        let neg_inf = self.push_const(graph_id, Constant::new(f32::NEG_INFINITY));
                        // `Select` arms must be dtype-exact (no promotion), and
                        // the constant above is F32 while `y_zero` carries the
                        // gradient's dtype, so widen it once here.
                        let neg_inf = if y_dtype == DType::F32 {
                            neg_inf
                        } else {
                            self.push_op(graph_id, Op::Cast { x: neg_inf, dtype: y_dtype })
                        };
                        let inner = self.push_op(graph_id, Op::Select { cond: y_is_neg, if_true: neg_inf, if_false: y_zero });
                        let gy_numer = self.push_op(graph_id, Op::Select { cond: x_is_zero, if_true: inner, if_false: z_lnx });
                        let gy = self.push_binary_node(graph_id, grad, gy_numer, BOp::Mul);
                        accum_grad(self, graph_id, &mut grads, y, gy);
                    }
                    BOp::Mod => {
                        accum_grad(self, graph_id, &mut grads, x, grad);
                        let x_div_y = self.push_binary_node(graph_id, x, y, BOp::Div);
                        let floored = self.push_op(graph_id, Op::Unary { x: x_div_y, uop: UOp::Floor });
                        let neg_floor = self.push_op(graph_id, Op::Unary { x: floored, uop: UOp::Neg });
                        let gy = self.push_binary_node(graph_id, neg_floor, grad, BOp::Mul);
                        accum_grad(self, graph_id, &mut grads, y, gy);
                    }
                    BOp::Max => {
                        // Mirrors tinygrad: ties split the gradient evenly.
                        // gx = where(x>y, grad, where(x==y, grad/2, 0))
                        // (`grad/2` is bitwise-identical to tinygrad's
                        // `grad*0.5` and needs no dtype-specific const.)
                        let g_dtype = self.graphs[graph_id].dtype(grad);
                        let zero = self.push_const(graph_id, Constant::new(0u8).cast(g_dtype));
                        let one = self.push_const(graph_id, Constant::new(1u8).cast(g_dtype));
                        let two = self.push_binary_node(graph_id, one, one, BOp::Add);
                        let grad_half = self.push_binary_node(graph_id, grad, two, BOp::Div);
                        let x_gt_y = self.push_binary_node(graph_id, x, y, BOp::Cmpgt);
                        let x_eq_y = self.push_binary_node(graph_id, x, y, BOp::Eq);
                        let tie = self.push_op(graph_id, Op::Select { cond: x_eq_y, if_true: grad_half, if_false: zero });
                        let gx = self.push_op(graph_id, Op::Select { cond: x_gt_y, if_true: grad, if_false: tie });
                        accum_grad(self, graph_id, &mut grads, x, gx);
                        let x_lt_y = self.push_binary_node(graph_id, x, y, BOp::Cmplt);
                        let tie_y = self.push_op(graph_id, Op::Select { cond: x_eq_y, if_true: grad_half, if_false: zero });
                        let gy = self.push_op(graph_id, Op::Select { cond: x_lt_y, if_true: grad, if_false: tie_y });
                        accum_grad(self, graph_id, &mut grads, y, gy);
                    }
                    BOp::Cmplt
                    | BOp::Cmpgt
                    | BOp::Cmpge
                    | BOp::Cmple
                    | BOp::Eq
                    | BOp::NotEq
                    | BOp::Or
                    | BOp::And
                    | BOp::BitXor
                    | BOp::BitOr
                    | BOp::BitAnd
                    | BOp::BitShiftLeft
                    | BOp::BitShiftRight => {}
                },
                // Select backward: masked grads to both arms, none to
                // the bool cond. grad where the arm was taken, zero
                // elsewhere (mirrors the forward exactness: the dead arm
                // contributed nothing, so it receives nothing).
                Op::Select { cond, if_true, if_false } => {
                    // Scalar consts broadcast implicitly in kernel IR, so
                    // the zero arm stays a bare const (no Expand node).
                    let grad_dtype = self.graphs[graph_id].dtype(grad);
                    let zero = self.push_const(graph_id, grad_dtype.zero_constant());
                    let gx = self.push_op(graph_id, Op::Select { cond, if_true: grad, if_false: zero });
                    accum_grad(self, graph_id, &mut grads, if_true, gx);
                    let gy = self.push_op(graph_id, Op::Select { cond, if_true: zero, if_false: grad });
                    accum_grad(self, graph_id, &mut grads, if_false, gy);
                }
                Op::Cast { x, .. } => {
                    let g = self.push_op(graph_id, Op::Cast { x: grad, dtype: self.graphs[graph_id].dtype(x) });
                    accum_grad(self, graph_id, &mut grads, x, g);
                }
                Op::Bitcast { x, .. } => {
                    let g = self.push_op(graph_id, Op::Bitcast { x: grad, dtype: self.graphs[graph_id].dtype(x) });
                    accum_grad(self, graph_id, &mut grads, x, g);
                }
                Op::Reshape { x, .. } => {
                    let in_dims = self.graphs[graph_id].shape(x);
                    let shape = self.shape_class(graph_id, in_dims.clone());
                    let in_conc: Vec<Dim> = in_dims
                        .iter()
                        .map(|&d| self.graphs[graph_id].resolve_const(d).and_then(Constant::as_dim).unwrap_or(-1))
                        .collect();
                    let xc_conc: Vec<Dim> = self.graphs[graph_id]
                        .shape(shape)
                        .iter()
                        .map(|&d| self.graphs[graph_id].resolve_const(d).and_then(Constant::as_dim).unwrap_or(-1))
                        .collect();
                    if in_conc.iter().any(|&v| v != 0) && xc_conc.iter().any(|&v| v != 0) && in_conc != xc_conc {
                        eprintln!("RESGRAD in={:?} x_shape={:?}", in_conc, xc_conc);
                    }
                    let g = self.push_op(graph_id, Op::Reshape { x: grad, shape });
                    accum_grad(self, graph_id, &mut grads, x, g);
                }
                Op::Expand { x, .. } => {
                    let out_dims = self.graphs[graph_id].shape(cid);
                    let in_dims = self.graphs[graph_id].shape(x);
                    // Right-align the input against the expanded output per broadcast
                    // semantics. The input is broadcast to the output by (a) leading
                    // `pad` dims that the input did not have at all (implicitly size 1)
                    // and (b) trailing-aligned dims where the input is a singleton (1)
                    // broadcast to a larger output extent. The gradient of a broadcast
                    // must be summed over *all* of these axes to drop back to the
                    // input shape.
                    //
                    // Symbolic broadcast decision: an axis needs summing iff the input dim is
                    // provably a singleton (1); unknown symbolic dims default
                    // to NOT broadcast.
                    let pad = out_dims.len() - in_dims.len();
                    let mut sum_axes: Vec<UAxis> = (0..pad).map(|i| i as UAxis).collect();
                    for (i, &xd) in in_dims.iter().enumerate() {
                        if self.graph_const_dim(graph_id, xd) == Some(1) {
                            sum_axes.push((pad + i) as UAxis);
                        }
                    }
                    if sum_axes.is_empty() {
                        accum_grad(self, graph_id, &mut grads, x, grad);
                    } else {
                        let reduced_dims: Vec<OpId> = out_dims
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| !sum_axes.contains(&(*i as UAxis)))
                            .map(|(_, &d)| d)
                            .collect();
                        // Multi-axis sum as one permute (kept axes first,
                        // summed axes trailing) followed by ReduceLast steps.
                        let rank = out_dims.len();
                        let perm: Vec<UAxis> = (0..rank)
                            .map(|i| i as UAxis)
                            .filter(|i| !sum_axes.contains(i))
                            .chain(sum_axes.iter().copied())
                            .collect();
                        let mut cur = grad;
                        if !perm.iter().copied().eq(0..rank as UAxis) {
                            cur = self.push_op(graph_id, Op::Permute { x: cur, axes: TinyVec::new(&perm) });
                        }
                        for _ in 0..sum_axes.len() {
                            let axis = *self.graphs[graph_id].shape(cur).last().expect("Reduce of scalar");
                            cur = self.push_op(graph_id, Op::Reduce { x: cur, rop: BOp::Add, reduce_axis: axis });
                        }
                        // The graph reduce drops the reduced dims; restore the
                        // original shape (keepdim) with an explicit reshape.
                        let reduced = if reduced_dims == in_dims {
                            cur
                        } else {
                            let xs = self.shape_class(graph_id, in_dims);
                            self.push_op(graph_id, Op::Reshape { x: cur, shape: xs })
                        };
                        accum_grad(self, graph_id, &mut grads, x, reduced);
                    }
                }
                Op::Permute { x, ref axes, .. } => {
                    let mut inv_axes: Vec<UAxis> = vec![0; axes.len()];
                    for (i, &a) in axes.iter().enumerate() {
                        inv_axes[a as usize] = i as UAxis;
                    }
                    let g = self.push_op(graph_id, Op::Permute { x: grad, axes: TinyVec::new(&inv_axes) });
                    accum_grad(self, graph_id, &mut grads, x, g);
                }
                Op::Pad { x, axis, lp, .. } => {
                    // Pad backward: narrow the gradient back to the original extent.
                    let orig_len = self.graphs[graph_id].shape(x)[axis as usize];
                    let g = self.push_op(graph_id, Op::Narrow { x: grad, axis, start: lp, len: orig_len });
                    accum_grad(self, graph_id, &mut grads, x, g);
                }
                Op::Narrow { x, axis, start, .. } => {
                    // Narrow backward: pad the gradient with zeros back to the
                    // original extent.
                    let orig_len = self.graphs[graph_id].shape(x)[axis as usize];
                    let g = self.push_op(graph_id, Op::Pad { x: grad, axis, lp: start, len: orig_len });
                    accum_grad(self, graph_id, &mut grads, x, g);
                }
                Op::Flip { x, ref axes, .. } => {
                    // Flip is its own inverse: the gradient back-propagates by
                    // flipping along the same axes.
                    let g = self.push_op(graph_id, Op::Flip { x: grad, axes: axes.clone() });
                    accum_grad(self, graph_id, &mut grads, x, g);
                }
                Op::Reduce { x, rop: bop, .. } => {
                    let x_dims = self.graphs[graph_id].shape(x);
                    let last = x_dims.len() - 1;
                    match bop {
                        BOp::Add => {
                            let one_dim = self.push_const(graph_id, Constant::new(1i64));
                            let kept: Vec<OpId> =
                                x_dims.iter().enumerate().map(|(i, &d)| if i == last { one_dim } else { d }).collect();
                            let kept_shape = self.shape_class(graph_id, kept);
                            let grad_r = self.push_op(graph_id, Op::Reshape { x: grad, shape: kept_shape });
                            let shape = self.shape_class(graph_id, x_dims);
                            let g = self.push_op(graph_id, Op::Expand { x: grad_r, shape });
                            accum_grad(self, graph_id, &mut grads, x, g);
                        }
                        BOp::Max => {
                            // Mirrors tinygrad's reduce_gradient for MAX:
                            // tied positions split the gradient evenly
                            // (mask/count; count >= 1 always since the max
                            // ties with itself).
                            let x_dims = self.graphs[graph_id].shape(x);
                            let dtype = self.graphs[graph_id].dtype(x);
                            let axis = *x_dims.last().expect("Reduce of scalar");
                            let one_dim = self.push_const(graph_id, Constant::new(1i64));
                            let kept: Vec<OpId> =
                                x_dims.iter().enumerate().map(|(i, &d)| if i == last { one_dim } else { d }).collect();
                            let kept_shape = self.shape_class(graph_id, kept);
                            let x_shape = self.shape_class(graph_id, x_dims);
                            let z_reshaped = self.push_op(graph_id, Op::Reshape { x: cid, shape: kept_shape });
                            let z_broadcasted = self.push_op(graph_id, Op::Expand { x: z_reshaped, shape: x_shape });
                            let eq = self.push_binary_node(graph_id, x, z_broadcasted, BOp::Eq);
                            let mask = self.push_op(graph_id, Op::Cast { x: eq, dtype });
                            let cnt = self.push_op(graph_id, Op::Reduce { x: mask, rop: BOp::Add, reduce_axis: axis });
                            let cnt_r = self.push_op(graph_id, Op::Reshape { x: cnt, shape: kept_shape });
                            let cnt_e = self.push_op(graph_id, Op::Expand { x: cnt_r, shape: x_shape });
                            let grad_r = self.push_op(graph_id, Op::Reshape { x: grad, shape: kept_shape });
                            let grad_e = self.push_op(graph_id, Op::Expand { x: grad_r, shape: x_shape });
                            let grad_m = self.push_binary_node(graph_id, grad_e, mask, BOp::Mul);
                            let grad_x = self.push_binary_node(graph_id, grad_m, cnt_e, BOp::Div);
                            accum_grad(self, graph_id, &mut grads, x, grad_x);
                        }
                        BOp::Mul => {
                            let x_dims = self.graphs[graph_id].shape(x);
                            let axis = *x_dims.last().expect("Reduce of scalar");
                            let dtype = self.graphs[graph_id].dtype(x);
                            let zero = self.push_const(graph_id, Constant::new(0u8).cast(dtype));
                            let one = self.push_const(graph_id, Constant::new(1u8).cast(dtype));
                            let one_dim = self.push_const(graph_id, Constant::new(1i64));
                            let kept: Vec<OpId> =
                                x_dims.iter().enumerate().map(|(i, &d)| if i == last { one_dim } else { d }).collect();
                            let kept_shape = self.shape_class(graph_id, kept);
                            let x_shape = self.shape_class(graph_id, x_dims);
                            let is_zero_b = self.push_binary_node(graph_id, x, zero, BOp::Eq);
                            let is_zero = self.push_op(graph_id, Op::Cast { x: is_zero_b, dtype });
                            let safe_x = self.push_binary_node(graph_id, x, is_zero, BOp::Add);
                            let p = self.push_op(graph_id, Op::Reduce { x: safe_x, rop: BOp::Mul, reduce_axis: axis });
                            let nz = self.push_op(graph_id, Op::Reduce { x: is_zero, rop: BOp::Add, reduce_axis: axis });
                            let p_r = self.push_op(graph_id, Op::Reshape { x: p, shape: kept_shape });
                            let p_e = self.push_op(graph_id, Op::Expand { x: p_r, shape: x_shape });
                            let nz_r = self.push_op(graph_id, Op::Reshape { x: nz, shape: kept_shape });
                            let nz_e = self.push_op(graph_id, Op::Expand { x: nz_r, shape: x_shape });
                            let no_zero_b = self.push_binary_node(graph_id, nz_e, zero, BOp::Eq);
                            let no_zero = self.push_op(graph_id, Op::Cast { x: no_zero_b, dtype });
                            let quot = self.push_binary_node(graph_id, p_e, safe_x, BOp::Div);
                            let dense = self.push_binary_node(graph_id, quot, no_zero, BOp::Mul);
                            let one_zero_b = self.push_binary_node(graph_id, nz_e, one, BOp::Eq);
                            let one_zero = self.push_op(graph_id, Op::Cast { x: one_zero_b, dtype });
                            let at_zero = self.push_binary_node(graph_id, one_zero, is_zero, BOp::Mul);
                            let sparse = self.push_binary_node(graph_id, p_e, at_zero, BOp::Mul);
                            let partial = self.push_binary_node(graph_id, dense, sparse, BOp::Add);
                            let grad_r = self.push_op(graph_id, Op::Reshape { x: grad, shape: kept_shape });
                            let grad_e = self.push_op(graph_id, Op::Expand { x: grad_r, shape: x_shape });
                            let grad_x = self.push_binary_node(graph_id, partial, grad_e, BOp::Mul);
                            accum_grad(self, graph_id, &mut grads, x, grad_x);
                        }
                        ref bop => todo!("gradient for reduce_last {bop:?} is not yet supported"),
                    }
                }
                Op::ToDevice { x, .. } => {
                    accum_grad(self, graph_id, &mut grads, x, grad);
                }
                Op::Contiguous { x } => {
                    accum_grad(self, graph_id, &mut grads, x, grad);
                }
                // Detach is the autograd cut: the value flows forward
                // unchanged, but no gradient propagates back through it.
                // grads[x] keeps whatever other (non-detached) paths
                // accumulated; a source reached only through detach
                // reads back as zeros (see the missing-entry arm below).
                Op::Detach { .. } => {}
                Op::Store { src, .. } => {
                    accum_grad(self, graph_id, &mut grads, src, grad);
                }
                Op::After { x, .. } => {
                    accum_grad(self, graph_id, &mut grads, x, grad);
                }
                Op::Stack { .. } => todo!("stack backward"),
                Op::Index { vec, .. } => {
                    // Selecting one output of a multi-output kernel passes the
                    // gradient through to the Stack class.
                    accum_grad(self, graph_id, &mut grads, vec, grad);
                }
                Op::Param { .. } | Op::Const { .. } => {}
                Op::Program { .. } => todo!("backward through custom kernel"),
                Op::Kernel { .. } => todo!("backward through custom kernel"),
                Op::Source { .. }
                | Op::GPU { .. }
                | Op::Spirv { .. }
                | Op::PTX { .. }
                | Op::Storage { .. }
                | Op::Load { .. }
                | Op::Copy { .. }
                | Op::Range { .. }
                | Op::Loop { .. }
                | Op::EndLoop
                | Op::Barrier
                | Op::Wmma { .. }
                | Op::TT { .. }
                | Op::Unroll { .. } => {
                    unreachable!("gradient runs on graph ops, never kernel-only: {:?}", self.graphs[graph_id].ops[nid].op)
                }
            }
        }

        grads.retain(|k, _| source_classes.contains(k));

        let mut res = Map::default();
        for tid in sources {
            // The gradient result shares the source's shape expression.
            let (shape_id, dtype) = match self.tensors[tid] {
                TensorData::Graph { shape_id, dtype, .. }
                | TensorData::GraphLeaf { shape_id, dtype, .. }
                | TensorData::Promoted { shape_id, dtype, .. } => (shape_id, dtype),
                TensorData::Eager { .. }
                | TensorData::Leaf { .. }
                | TensorData::PendingLeaf { .. }
                | TensorData::Symbolic { .. } => {
                    panic!("gradient source {tid} is not a graph tensor: {:?}", self.tensors[tid])
                }
            };
            // Shape expressions live in the append-only expr slab: shared by
            // reference, no retain needed.
            let _ = shape_id;
            let grad_tid = match grads.get(&match self.tensors[tid] {
                TensorData::Graph { class_id, .. }
                | TensorData::GraphLeaf { class_id, .. }
                | TensorData::Promoted { class_id, .. } => class_id,
                TensorData::Eager { .. }
                | TensorData::Leaf { .. }
                | TensorData::PendingLeaf { .. }
                | TensorData::Symbolic { .. } => {
                    unreachable!("{:?}", self.tensors[tid])
                }
            }) {
                Some(&gcid) => gcid,
                None => {
                    let shape: Vec<Dim> = self.resolve_shape(tid);
                    let dtype = self.dtype(tid);
                    let zero_cid = self.push_const(graph_id, Constant::new(0u8).cast(dtype));
                    let ops: Box<[OpId]> = shape.iter().map(|&d| self.push_const(graph_id, Constant::idx(d))).collect();
                    let shape_cid = if ops.len() == 1 {
                        ops[0]
                    } else {
                        self.push_op(graph_id, Op::Stack { ops })
                    };
                    self.push_op(graph_id, Op::Expand { x: zero_cid, shape: shape_cid })
                }
            };
            self.graphs[graph_id].ref_count += 1;
            let grad_tid = self.tensors.push(TensorData::Graph { class_id: grad_tid, graph_id, shape_id, dtype, rc: 1 });
            res.insert(tid, grad_tid);
        }
        res
    }
}

impl Graph {
    pub fn build_topo(&self, outputs: &BTreeSet<OpId>, sources: &Set<OpId>) -> Vec<OpId> {
        let mut stack: Vec<OpId> = outputs.iter().copied().collect();
        let mut rcs: Map<OpId, u32> = Map::default();
        while let Some(cid) = stack.pop() {
            rcs.entry(cid).and_modify(|rc| *rc += 1).or_insert_with(|| {
                let nid = cid;
                let node = &self.ops[nid].op;
                if !matches!(
                    node,
                    Op::Binary {
                        bop: BOp::Cmpgt
                            | BOp::Cmplt
                            | BOp::Eq
                            | BOp::NotEq
                            | BOp::Or
                            | BOp::And
                            | BOp::BitAnd
                            | BOp::BitOr
                            | BOp::BitXor
                            | BOp::BitShiftLeft
                            | BOp::BitShiftRight,
                        ..
                    }
                ) {
                    for p in node.parameters() {
                        if !stack.contains(&p) {
                            stack.push(p);
                        }
                    }
                }
                1
            });
        }

        let mut order = Vec::new();
        let mut internal_rcs: Map<OpId, u32> = Map::default();
        let mut stack: Vec<OpId> = outputs.iter().copied().collect();
        while let Some(cid) = stack.pop() {
            if let Some(&rc) = rcs.get(&cid)
                && rc == *internal_rcs.entry(cid).and_modify(|c| *c += 1).or_insert(1)
            {
                order.push(cid);
                // Same comparison/logical skip as the counting walk above:
                // comparison operands are not gradient paths, so the
                // reference counts only cover non-comparison edges. Pushing
                // comparison operands here would over-visit shared nodes
                // (e.g. a diff feeding both a mask and a quadratic term),
                // order them early, and drop real paths in the filter below.
                let node = &self.ops[cid].op;
                if !matches!(
                    node,
                    Op::Binary {
                        bop: BOp::Cmpgt
                            | BOp::Cmplt
                            | BOp::Eq
                            | BOp::NotEq
                            | BOp::Or
                            | BOp::And
                            | BOp::BitAnd
                            | BOp::BitOr
                            | BOp::BitXor
                            | BOp::BitShiftLeft
                            | BOp::BitShiftRight,
                        ..
                    }
                ) {
                    for p in node.parameters() {
                        if !stack.contains(&p) {
                            stack.push(p);
                        }
                    }
                }
            }
        }

        let mut topo = Vec::new();
        let mut req_grad = sources.clone();
        let mut visited: Set<OpId> = Set::default();
        for cid in order.into_iter().rev() {
            for p in self.ops[cid].op.parameters() {
                if req_grad.contains(&p) && visited.insert(cid) {
                    req_grad.insert(cid);
                    topo.push(cid);
                    break;
                }
            }
        }
        topo.reverse();
        topo
    }
}

fn accum_grad(rt: &mut Runtime, graph_id: GraphId, grads: &mut Map<OpId, OpId>, nid: OpId, grad: OpId) {
    match grads.entry(nid) {
        std::collections::hash_map::Entry::Vacant(e) => {
            e.insert(grad);
        }
        std::collections::hash_map::Entry::Occupied(mut e) => {
            let eg = *e.get();
            let sum = rt.push_binary_node(graph_id, eg, grad, BOp::Add);
            e.insert(sum);
        }
    }
}

impl Runtime {
    /// Build a shape class from dim classes: rank-1 uses the dim directly,
    /// higher ranks get a `Stack`, rank-0 is `NULL`.
    pub(crate) fn shape_class(&mut self, graph_id: GraphId, dims: Vec<OpId>) -> OpId {
        match dims.len() {
            0 => OpId::NULL,
            1 => dims[0],
            _ => self.push_op(graph_id, Op::Stack { ops: dims.into_boxed_slice() }),
        }
    }

    /// Numeric value of a dim class, only if it is a constant. Symbolic dims
    /// return `None` — callers must not guess.
    fn graph_const_dim(&self, graph_id: GraphId, dim: OpId) -> Option<Dim> {
        self.graphs[graph_id].resolve_const(dim).and_then(|c| c.as_dim())
    }
}
