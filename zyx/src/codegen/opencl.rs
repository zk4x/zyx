// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

use super::Register;
use crate::{
    DType, Map,
    backend::{GwsDim, gws_from_kernel},
    dtype::Constant,
    error::{BackendError, ErrorStatus},
    kernel::{BOp, GPUOp, Kernel, MemScope, Op, OpId, ParamKind, RangeKind, SourceBlock, UOp},
    scalar::{bf16, f16},
    shape::Dim,
    slab::Slab,
};
use std::{fmt::Write, hash::BuildHasherDefault};

const VEC_COMPONENTS: [&str; 16] = [
    "x", "y", "z", "w", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "sa", "sb",
];

impl Kernel {
    /// OpenCL render: lower to a descriptor-only kernel — head order
    /// `Params`, `Grid`, `LocalWorkSize`, `Source`. The unlowered ops
    /// are consumed, never carried: params table the ordinal space the
    /// grid expressions index into, grid expressions resolve once via
    /// `gws_from_kernel`, the source emits once. The launcher only ever
    /// reads head positions. Local size is validated against the
    /// device snapshot here, so backend `compile` never re-checks.
    pub(crate) fn render_opencl(&self) -> Result<Kernel, BackendError> {
        let mut lws = [1u32; 3];
        let mut op_id = self.head;
        let mut steps_op_id = 0usize;
        while !op_id.is_null() {
            steps_op_id += 1;
            if steps_op_id > crate::kernel::MAX_OPS as usize {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: "render_opencl: kernel exceeds the op render limit".into(),
                });
            }
            if let Op::Range { axis, kind: RangeKind::Local(len) } = self.ops[op_id].op {
                lws[axis as usize] = len;
            }
            op_id = self.next_op(op_id);
        }
        if lws.iter().map(|&x| u64::from(x)).product::<u64>() > u64::from(self.dev_info().max_local_threads) {
            return Err(BackendError { status: ErrorStatus::KernelCompilation, context: "Invalid local work size.".into() });
        }
        let name = format!("k_{}", lws.iter().map(ToString::to_string).collect::<Vec<_>>().join("_"),);
        // Reject group lengths that are constant and exceed the device grid
        // limits; the same vector becomes the rendered `Grid` below.
        let gws_vec = gws_from_kernel(self, &self.dev_info().max_global_work_dims)?;
        let mut global_args = String::new();
        let mut op_id = self.head;
        let mut steps_op_id = 0usize;
        while !op_id.is_null() {
            steps_op_id += 1;
            if steps_op_id > crate::kernel::MAX_OPS as usize {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: "generate_opencl: kernel exceeds the op render limit".into(),
                });
            }
            let op = self.at(op_id);
            if let &Op::Param { dtype, kind, .. } = op {
                match kind {
                    ParamKind::Variable => _ = writeln!(global_args, "  const {} p{op_id},", dtype.ocl()),
                    ParamKind::Global => _ = writeln!(global_args, "  __global const {}* p{op_id},", dtype.ocl()),
                    ParamKind::GlobalMut => _ = writeln!(global_args, "  __global {}* p{op_id},", dtype.ocl()),
                }
            } else {
                break;
            }
            op_id = self.next_op(op_id);
        }
        global_args.pop();
        global_args.pop();
        global_args.push('\n');

        let (dtypes, rcs) = self.compute_dtypes_and_rcs();
        // Rank-1 shape widths lower to u16 vector lanes. Widths are
        // always concrete here — a symbolic width cannot lower, and the
        // conversion panics loudly instead of emitting wrong lanes.
        let width = |n: &Dim| u16::try_from(*n).expect("OpenCL codegen: vector width is not a u16");

        let mut reg_map: Map<OpId, usize> = Map::with_capacity_and_hasher(self.ops.len().into(), BuildHasherDefault::new());
        let mut registers: Vec<Register> = Vec::new();

        let mut constants: Map<OpId, Constant> = Map::with_capacity_and_hasher(100, BuildHasherDefault::new());
        let mut indices: Map<OpId, u8> = Map::with_capacity_and_hasher(20, BuildHasherDefault::new());

        let mut loop_id = 0;
        let mut indent = String::from("  ");
        let mut source = String::with_capacity(1000);

        let mut op_id = self.head;
        let mut steps_op_id = 0usize;
        while !op_id.is_null() {
            steps_op_id += 1;
            if steps_op_id > crate::kernel::MAX_OPS as usize {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: "generate_opencl: kernel exceeds the op render limit".into(),
                });
            }
            match self.ops[op_id].op {
                Op::Source(_) => todo!(),
                Op::GPU(ref g) => match g.as_ref() {
                    GPUOp::LocalWorkSize(_) | GPUOp::Grid(_) | GPUOp::Params(_) => {
                        todo!("OpenCL codegen: launch descriptor in kernel body")
                    }
                    GPUOp::Shuffle { value, lane } => {
                        let dtype = dtypes[&op_id].clone();
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                        let src = get_var(*value, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                        let l = get_var(*lane, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                        if dtype.1.is_empty() {
                            _ = writeln!(source, "{indent}r{reg} = sub_group_shuffle({src}, (uint){l});");
                        } else {
                            // OpenCL shuffles accept scalar types only; the
                            // word form carries two f16 halves, so move the
                            // 32-bit word and reinterpret it back.
                            _ = writeln!(
                                source,
                                "{indent}{{ uint v{op_id} = sub_group_shuffle(*(const uint*)&{src}, (uint){l}); r{reg} = *(__private half2*)&v{op_id}; }}"
                            );
                        }
                    }
                    GPUOp::ShuffleXor { value, mask } => {
                        let dtype = dtypes[&op_id].clone();
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype, rcs[&op_id], loop_id);
                        let src = get_var(*value, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                        let m = get_var(*mask, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                        _ = writeln!(source, "{indent}r{reg} = sub_group_shuffle_xor({src}, (uint){m});");
                    }
                    GPUOp::SubgroupSync => _ = writeln!(source, "{indent}sub_group_barrier(CLK_LOCAL_MEM_FENCE);"),
                },
                Op::Spirv(_) => todo!(),
                Op::PTX(_) => todo!(),
                // An address lane the device supports: the load/store covers
                // the lanes, so the address is the lane-0 base.
                Op::Dim { .. } => {
                    constants.insert(op_id, Constant::new::<i64>(0));
                }
                // Branchless select via the ternary (see the C backend):
                // per-component copy, so ±inf on the dead side stays dead.
                Op::Select { cond, if_true, if_false } => {
                    let dtype = dtypes[&op_id].clone();
                    let cond = get_var(cond, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                    let if_true = get_var(if_true, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                    let if_false = get_var(if_false, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    match dtype.1.as_slice() {
                        [len] => {
                            for &c in VEC_COMPONENTS.iter().take(width(len) as usize) {
                                _ = writeln!(source, "{indent}r{reg}.{c} = {cond}.{c} ? {if_true}.{c} : {if_false}.{c};");
                            }
                        }
                        [] => {
                            _ = writeln!(source, "{indent}r{reg} = {cond} ? {if_true} : {if_false};");
                        }
                        _ => {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: format!("OpenCL codegen: unsupported select shape {:?}", dtype.1).into(),
                            });
                        }
                    }
                }
                Op::TT { .. }
                | Op::Reduce { .. }
                | Op::Expand { .. }
                | Op::Permute { .. }
                | Op::Flip { .. }
                | Op::Narrow { .. }
                | Op::Reshape { .. }
                | Op::Pad { .. }
                | Op::After { .. }
                | Op::ToDevice { .. }
                | Op::Contiguous { .. }
                | Op::Program { .. }
                | Op::Kernel(_) => {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "OpenCL codegen: unexpected kernel op (should be unfolded)".into(),
                    });
                }
                // Graph-only marker, erased at kernelization: reaching
                // codegen means the kernelizer failed to erase it.
                Op::Detach { .. } => {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "OpenCL codegen: Detach should be erased at kernelization".into(),
                    });
                }
                Op::Copy { .. } => {
                    todo!("Copy lowering for OpenCL (tenstorrent phase)");
                }
                Op::Const(x) => {
                    constants.insert(op_id, x);
                }
                Op::Param { kind: ParamKind::Variable, .. } => {
                    // Scalar variables are kernel arguments; copy the argument
                    // into a register so every later use resolves through the
                    // normal register path. Params precede their uses.
                    // No refcount: nothing references this variable.
                    // Every operand kind is refcounted in
                    // compute_dtypes_and_rcs (including Range/Loop
                    // lengths), and DCE never removes Params, so this
                    // is a live-but-unused kernel argument that stays
                    // declared in the signature. No register needed.
                    if let Some(&rc) = rcs.get(&op_id) {
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtypes[&op_id].clone(), rc, loop_id);
                        _ = writeln!(source, "{indent}r{reg} = p{op_id};");
                    }
                }
                Op::Param { .. } => {}
                Op::Storage { dtype, scope, len, .. } => match scope {
                    MemScope::Local => {
                        _ = writeln!(source, "{indent}__local {} p{op_id}[{len}] __attribute__ ((aligned));", dtype.ocl())
                    }
                    MemScope::Register => {
                        _ = writeln!(source, "{indent}{} p{op_id}[{len}] __attribute__ ((aligned));", dtype.ocl())
                    }
                    _ => unreachable!("opencl only handles local or register storage"),
                },
                Op::Load { src: x, src_idx } => {
                    let access_shape = self.shape(op_id);
                    if rcs.contains_key(&op_id) {
                        let dtype = dtypes[&op_id].clone();
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                        if matches!(self.ops[x].op, Op::Param { kind: ParamKind::Variable, .. }) {
                            _ = writeln!(source, "{indent}r{reg} = p{x};");
                        } else {
                            let idx = get_var_addr(src_idx, &constants, &indices, &reg_map)?;
                            match access_shape.as_slice() {
                                [] => _ = writeln!(source, "{indent}r{reg} = p{x}[{idx}];"),
                                [len] => {
                                    _ = writeln!(
                                        source,
                                        "{indent}r{reg} = *((__global {}*)(p{x} + {idx}));",
                                        dtype.0.ocl_vec_type(width(len))
                                    );
                                }
                                [_, _] => todo!("OpenCL codegen: tile load"),
                                _ => todo!("OpenCL codegen: rank-3+ load access"),
                            }
                        }
                    }
                }
                Op::Store { dst: dst_buf, dst_idx, src } => {
                    let access_shape = self.shape(op_id);
                    let idx = get_var_addr(dst_idx, &constants, &indices, &reg_map)?;
                    let x = get_var(src, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                    match access_shape.as_slice() {
                        [] => _ = writeln!(source, "{indent}p{dst_buf}[{idx}] = {x};"),
                        [len] => {
                            let ocl_type = dtypes[&op_id].0.ocl_vec_type(width(len));
                            _ = writeln!(source, "{indent}*((__global {ocl_type}*)(p{dst_buf} + {idx})) = {x};");
                        }
                        [_, _] => todo!("OpenCL codegen: tile store"),
                        _ => todo!("OpenCL codegen: rank-3+ store access"),
                    }
                }
                Op::Cast { x: xop, dtype } => {
                    let shape = dtypes[&xop].1.clone();
                    let x = get_var(xop, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, (dtype, shape.clone()), rcs[&op_id], loop_id);
                    match shape.as_slice() {
                        [len] => {
                            for &c in VEC_COMPONENTS.iter().take(width(len) as usize) {
                                _ = writeln!(source, "{indent}r{reg}.{c} = ({}){x}.{c};", dtype.ocl());
                            }
                        }
                        _ => _ = writeln!(source, "{indent}r{reg} = ({}){x};", dtype.ocl()),
                    }
                }
                Op::Bitcast { x: xop, dtype } => {
                    let shape = dtypes[&xop].1.clone();
                    let src_dtype = dtypes[&xop].0;
                    let x = get_var(xop, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, (dtype, shape.clone()), rcs[&op_id], loop_id);
                    // `as_type` has no bool variant. A plain value cast is an exact
                    // bit reinterpretation whenever Bool is on either side: bool's
                    // representation is 0/1, its numeric value equals its bit pattern,
                    // and 8-bit `value != 0` equals `bits != 0`.
                    fn bit_expr(dtype: DType, src_dtype: DType, lane: String) -> String {
                        if dtype == DType::Bool {
                            format!("(bool)({lane} != 0)")
                        } else if src_dtype == DType::Bool {
                            format!("({}){lane}", dtype.ocl())
                        } else {
                            format!("as_{}({lane})", dtype.ocl())
                        }
                    }
                    match shape.as_slice() {
                        [len] => {
                            for &c in VEC_COMPONENTS.iter().take(width(len) as usize) {
                                _ = writeln!(source, "{indent}r{reg}.{c} = {};", bit_expr(dtype, src_dtype, format!("{x}.{c}")));
                            }
                        }
                        _ => _ = writeln!(source, "{indent}r{reg} = {};", bit_expr(dtype, src_dtype, x)),
                    }
                }
                Op::Unary { x, uop } => {
                    let dtype = dtypes[&x].clone();
                    let x = get_var(x, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    match dtype.1.as_slice() {
                        [len] => {
                            for &c in VEC_COMPONENTS.iter().take(width(len) as usize) {
                                _ = match uop {
                                    UOp::BitNot => writeln!(source, "{indent}r{reg}.{c} = ~{x}.{c};"),
                                    UOp::Not => writeln!(source, "{indent}r{reg}.{c} = !{x}.{c};"),
                                    UOp::Neg => writeln!(source, "{indent}r{reg}.{c} = -{x}.{c};"),
                                    UOp::Exp2 => {
                                        if dtype.0 == DType::F16 {
                                            writeln!(source, "{indent}r{reg}.{c} = (half)exp2((float){x}.{c});")
                                        } else {
                                            writeln!(source, "{indent}r{reg}.{c} = exp2({x}.{c});")
                                        }
                                    }
                                    UOp::Log2 => writeln!(source, "{indent}r{reg}.{c} = log2({x}.{c});"),
                                    UOp::Reciprocal => {
                                        writeln!(source, "{indent}r{reg}.{c} = {}/{x}.{c};", dtype.0.one_constant().ocl())
                                    }
                                    UOp::Sqrt => writeln!(source, "{indent}r{reg}.{c} = sqrt({x}.{c});"),
                                    UOp::Rsqrt => writeln!(source, "{indent}r{reg}.{c} = rsqrt({x}.{c});"),
                                    UOp::Sin => writeln!(source, "{indent}r{reg}.{c} = sin({x}.{c});"),
                                    UOp::Cos => writeln!(source, "{indent}r{reg}.{c} = cos({x}.{c});"),
                                    UOp::Floor => writeln!(source, "{indent}r{reg}.{c} = floor({x}.{c});"),
                                    UOp::Trunc => writeln!(source, "{indent}r{reg}.{c} = trunc({x}.{c});"),
                                    UOp::Abs => writeln!(source, "{indent}r{reg}.{c} = fabs({x}.{c});"),
                                    UOp::RoundNEven => writeln!(source, "{indent}r{reg}.{c} = rint({x}.{c});"),
                                };
                            }
                        }
                        [] => match uop {
                            UOp::BitNot => _ = writeln!(source, "{indent}r{reg} = ~{x};"),
                            UOp::Not => _ = writeln!(source, "{indent}r{reg} = !{x};"),
                            UOp::Neg => _ = writeln!(source, "{indent}r{reg} = -{x};"),
                            UOp::Exp2 => {
                                if dtype.0 == DType::F16 {
                                    _ = writeln!(source, "{indent}r{reg} = (half)exp2((float){x});");
                                } else {
                                    _ = writeln!(source, "{indent}r{reg} = exp2({x});");
                                }
                            }
                            UOp::Log2 => _ = writeln!(source, "{indent}r{reg} = log2({x});"),
                            UOp::Reciprocal => {
                                _ = writeln!(source, "{indent}r{reg} = {}/{x};", dtype.0.one_constant().ocl());
                            }
                            UOp::Sqrt => _ = writeln!(source, "{indent}r{reg} = sqrt({x});"),
                            UOp::Rsqrt => _ = writeln!(source, "{indent}r{reg} = rsqrt({x});"),
                            UOp::Sin => _ = writeln!(source, "{indent}r{reg} = sin({x});"),
                            UOp::Cos => _ = writeln!(source, "{indent}r{reg} = cos({x});"),
                            UOp::Floor => _ = writeln!(source, "{indent}r{reg} = floor({x});"),
                            UOp::Trunc => _ = writeln!(source, "{indent}r{reg} = trunc({x});"),
                            UOp::Abs => _ = writeln!(source, "{indent}r{reg} = fabs({x});"),
                            UOp::RoundNEven => _ = writeln!(source, "{indent}r{reg} = rint({x});"),
                        },
                        _ => {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: format!("OpenCL codegen: unsupported unary shape {:?}", dtype.1).into(),
                            });
                        }
                    }
                }
                Op::Stack { ref ops } => {
                    let dtype = dtypes[&op_id].clone();
                    let mut vars = String::new();
                    for &x in ops.iter() {
                        let x = get_var(x, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                        _ = write!(vars, "{x}, ");
                    }
                    vars.pop();
                    vars.pop();
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    let dtype = dtypes[&op_id].clone();
                    let vlen = match dtype.1.as_slice() {
                        [len] => width(len),
                        _ => {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: "OpenCL codegen: Vectorize requires rank-1 shape".into(),
                            });
                        }
                    };
                    _ = writeln!(source, "{indent}r{reg} = ({})({vars});", dtype.0.ocl_vec_type(vlen));
                }
                Op::Index { vec, idx } => {
                    let dtype = dtypes[&op_id].clone();
                    let vec = get_var(vec, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    _ = writeln!(source, "{indent}r{reg} = {vec}.{};", VEC_COMPONENTS[idx]);
                }
                Op::Wmma { .. } => {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "OpenCL codegen does not support WMMA".into(),
                    });
                }
                Op::Binary { x, y, bop } => {
                    let dtype = dtypes[&op_id].clone();
                    let x = get_var(x, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                    let y = get_var(y, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    match dtype.1.as_slice() {
                        [len] => {
                            for &c in VEC_COMPONENTS.iter().take(width(len) as usize) {
                                _ = match bop {
                                    BOp::Add => writeln!(source, "{indent}r{reg}.{c} = {x}.{c} + {y}.{c};"),
                                    BOp::Sub => writeln!(source, "{indent}r{reg}.{c} = {x}.{c} - {y}.{c};"),
                                    BOp::Mul => writeln!(source, "{indent}r{reg}.{c} = {x}.{c} * {y}.{c};"),
                                    BOp::Div => writeln!(source, "{indent}r{reg}.{c} = {x}.{c} / {y}.{c};"),
                                    BOp::Pow => writeln!(source, "{indent}r{reg}.{c} = pow((double){x}.{c}, (double){y}.{c});"),
                                    BOp::Mod => writeln!(source, "{indent}r{reg}.{c} = {x}.{c} % {y}.{c};"),
                                    BOp::Cmplt => writeln!(source, "{indent}r{reg}.{c} = (unsigned int)({x}.{c} < {y}.{c});"),
                                    BOp::Cmpgt => writeln!(source, "{indent}r{reg}.{c} = (unsigned int)({x}.{c} > {y}.{c});"),
                                    BOp::Cmpge => writeln!(source, "{indent}r{reg}.{c} = (unsigned int)({x}.{c} >= {y}.{c});"),
                                    BOp::Cmple => writeln!(source, "{indent}r{reg}.{c} = (unsigned int)({x}.{c} <= {y}.{c});"),
                                    BOp::Max => writeln!(source, "{indent}r{reg}.{c} = max({x}.{c}, {y}.{c});"),
                                    BOp::Or => writeln!(source, "{indent}r{reg}.{c} = {x}.{c} || {y}.{c};"),
                                    BOp::And => writeln!(source, "{indent}r{reg}.{c} = {x}.{c} && {y}.{c};"),
                                    BOp::BitXor => writeln!(source, "{indent}r{reg}.{c} = {x}.{c} ^ {y}.{c};"),
                                    BOp::BitOr => writeln!(source, "{indent}r{reg}.{c} = {x}.{c} | {y}.{c};"),
                                    BOp::BitAnd => writeln!(source, "{indent}r{reg}.{c} = {x}.{c} & {y}.{c};"),
                                    BOp::BitShiftLeft => writeln!(source, "{indent}r{reg}.{c} = {x}.{c} << {y}.{c};"),
                                    BOp::BitShiftRight => writeln!(source, "{indent}r{reg}.{c} = {x}.{c} >> {y}.{c};"),
                                    BOp::NotEq => writeln!(source, "{indent}r{reg}.{c} = (unsigned int)({x}.{c} != {y}.{c});"),
                                    BOp::Eq => writeln!(source, "{indent}r{reg}.{c} = (unsigned int)({x}.{c} == {y}.{c});"),
                                };
                            }
                        }
                        [] => {
                            _ = match bop {
                                BOp::Add => writeln!(source, "{indent}r{reg} = {x} + {y};"),
                                BOp::Sub => writeln!(source, "{indent}r{reg} = {x} - {y};"),
                                BOp::Mul => writeln!(source, "{indent}r{reg} = {x} * {y};"),
                                BOp::Div => writeln!(source, "{indent}r{reg} = {x} / {y};"),
                                BOp::Pow => writeln!(source, "{indent}r{reg} = pow((double){x}, (double){y});"),
                                BOp::Mod => writeln!(source, "{indent}r{reg} = {x} % {y};"),
                                BOp::Cmplt => writeln!(source, "{indent}r{reg} = {x} < {y};"),
                                BOp::Cmpgt => writeln!(source, "{indent}r{reg} = {x} > {y};"),
                                BOp::Cmpge => writeln!(source, "{indent}r{reg} = {x} >= {y};"),
                                BOp::Cmple => writeln!(source, "{indent}r{reg} = {x} <= {y};"),
                                BOp::Max => writeln!(source, "{indent}r{reg} = max({x}, {y});"),
                                BOp::Or => writeln!(source, "{indent}r{reg} = {x} || {y};"),
                                BOp::And => writeln!(source, "{indent}r{reg} = {x} && {y};"),
                                BOp::BitXor => writeln!(source, "{indent}r{reg} = {x} ^ {y};"),
                                BOp::BitOr => writeln!(source, "{indent}r{reg} = {x} | {y};"),
                                BOp::BitAnd => writeln!(source, "{indent}r{reg} = {x} & {y};"),
                                BOp::BitShiftLeft => writeln!(source, "{indent}r{reg} = {x} << {y};"),
                                BOp::BitShiftRight => writeln!(source, "{indent}r{reg} = {x} >> {y};"),
                                BOp::NotEq => writeln!(source, "{indent}r{reg} = {x} != {y};"),
                                BOp::Eq => writeln!(source, "{indent}r{reg} = {x} == {y};"),
                            }
                        }
                        _ => {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: format!("OpenCL codegen: unsupported binary shape {:?}", dtype.1).into(),
                            });
                        }
                    }
                }
                Op::Range { axis, kind: scope } => {
                    indices.insert(op_id, loop_id);
                    let (idx_expr, max_idx) = match scope {
                        RangeKind::Group(len_id) => {
                            // Dynamic dims are `-1`; the bound is only a source comment.
                            let max = self
                                .resolve_const(len_id)
                                .and_then(crate::dtype::Constant::as_dim)
                                .unwrap_or(-1)
                                .saturating_sub(1);
                            (format!("get_group_id({axis})"), max)
                        }
                        RangeKind::Local(len) => (format!("get_local_id({axis})"), i64::from(len).saturating_sub(1)),
                    };
                    _ = writeln!(
                        source,
                        "{indent}{idx_type} idx{loop_id} = {idx_expr}; // 0..={max_idx}",
                        idx_type = self.dtype(op_id).ocl(),
                    );
                    loop_id += 1;
                }
                Op::Loop { len, .. } => {
                    indices.insert(op_id, loop_id);
                    // Boolean length = conditional (the old `If`); the
                    // length dtype comes from the global dtypes map.
                    let is_bool = dtypes[&len].0 == DType::Bool;
                    let len = get_var(len, &constants, &indices, &reg_map, &mut registers, loop_id)?;
                    if is_bool {
                        _ = writeln!(source, "{indent}if ({len}) {{");
                    } else {
                        _ = writeln!(
                            source,
                            "{indent}for ({idx_type} idx{loop_id} = 0; idx{loop_id} < {len}; ++idx{loop_id}) {{",
                            idx_type = self.dtype(op_id).ocl()
                        );
                    }
                    indent += "  ";
                    loop_id += 1;
                }
                Op::EndLoop => {
                    indent.pop();
                    indent.pop();
                    _ = writeln!(source, "{indent}}}");
                    loop_id -= 1;
                }
                Op::Barrier => _ = writeln!(source, "{indent}barrier(CLK_LOCAL_MEM_FENCE);"),
                Op::Placement { .. } | Op::Tensor { .. } | Op::Variable(_) => {
                    todo!("runtime-only op reached OpenCL codegen")
                }
            }
            op_id = self.next_op(op_id);
        }
        let mut reg_str = String::new();
        if !registers.is_empty() {
            let (dt, _, _) = registers.remove(0);
            let mut prev_dt = dt.clone();
            _ = write!(
                reg_str,
                "{indent}{} r0",
                match dt.1.as_slice() {
                    [] => dt.0.ocl().to_string(),
                    [len] => dt.0.ocl_vec_type(width(len)),
                    _ =>
                        return Err(BackendError {
                            status: ErrorStatus::KernelCompilation,
                            context: format!("OpenCL codegen: unsupported register shape {:?}", dt.1).into()
                        }),
                }
            );
            for (i, (dt, _, _)) in (1..).zip(registers) {
                if dt == prev_dt {
                    _ = write!(reg_str, ", r{i}");
                } else {
                    _ = write!(
                        reg_str,
                        ";\n{indent}{} r{i}",
                        match dt.1.as_slice() {
                            [] => dt.0.ocl().to_string(),
                            [len] => dt.0.ocl_vec_type(width(len)),
                            _ =>
                                return Err(BackendError {
                                    status: ErrorStatus::KernelCompilation,
                                    context: format!("OpenCL codegen: unsupported register shape {:?}", dt.1).into()
                                }),
                        }
                    );
                }
                prev_dt = dt;
            }
            _ = writeln!(reg_str, ";");
        }

        let mut pragma = String::new();
        let needs_subgroups = self.ops_in_order().any(|op| {
            matches!(
                op,
                Op::GPU(g)
                    if matches!(
                        g.as_ref(),
                        GPUOp::Shuffle { .. } | GPUOp::ShuffleXor { .. } | GPUOp::SubgroupSync
                    )
            )
        });
        if needs_subgroups {
            pragma += "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n";
        }
        // F16 constants emit `as_half`, which needs the extension even when
        // no register is F16 (e.g. a half zero stored through a wider op).
        let has_f16_const = self.ops.values().any(|node| matches!(node.op, Op::Const(Constant::F16(_))));
        if dtypes.values().any(|x| x.0 == DType::F16) || has_f16_const {
            pragma += "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n";
        }
        if dtypes.values().any(|x| x.0 == DType::F64) {
            pragma += "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n";
        }

        let source = format!("{pragma}__kernel void {name}(\n{global_args}) {{\n{reg_str}{source}}}\n");
        if gws_vec.len() > 3 {
            return Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: format!("OpenCL render: grid rank {} exceeds 3D", gws_vec.len()).into(),
            });
        }
        let mut gws = [GwsDim::Const(1), GwsDim::Const(1), GwsDim::Const(1)];
        for (i, g) in gws_vec.into_iter().enumerate() {
            gws[i] = g;
        }
        let mut params = Vec::new();
        let mut op_id = self.head;
        while !op_id.is_null() {
            if let Op::Param { kind, .. } = self.ops[op_id].op {
                params.push(kind);
            }
            op_id = self.next_op(op_id);
        }
        let mut rendered = Kernel {
            ops: Slab::new(),
            head: OpId::NULL,
            tail: OpId::NULL,
            dev: self.dev,
            dev_info: self.dev_info.clone(),
            param_bounds: Vec::new(),
        };
        rendered.push_back(Op::GPU(Box::new(GPUOp::Params(params.into_boxed_slice()))));
        rendered.push_back(Op::GPU(Box::new(GPUOp::Grid(gws))));
        rendered.push_back(Op::GPU(Box::new(GPUOp::LocalWorkSize(lws))));
        rendered.push_back(Op::Source(SourceBlock(source.into_boxed_str())));
        Ok(rendered)
    }
}

fn new_reg(
    op_id: OpId,
    reg_map: &mut Map<OpId, usize>,
    registers: &mut Vec<Register>,
    dtype: (DType, Vec<Dim>),
    rc: u32,
    current_loop_level: u8,
) -> usize {
    for (i, (dt, nrc, loop_level)) in registers.iter_mut().enumerate() {
        if *nrc == 0 && *dt == dtype && current_loop_level <= *loop_level {
            reg_map.insert(op_id, i);
            *nrc = rc;
            *loop_level = current_loop_level;
            return i;
        }
    }
    let i = registers.len();
    registers.push((dtype, rc, current_loop_level));
    reg_map.insert(op_id, i);
    i
}

fn get_var(
    op_id: OpId,
    constants: &Map<OpId, Constant>,
    indices: &Map<OpId, u8>,
    reg_map: &Map<OpId, usize>,
    registers: &mut [Register],
    loop_level: u8,
) -> Result<String, BackendError> {
    if let Some(c) = constants.get(&op_id) {
        Ok(c.ocl())
    } else if let Some(id) = indices.get(&op_id) {
        Ok(format!("idx{id}"))
    } else if let Some(reg) = reg_map.get(&op_id) {
        if registers[*reg].2 == loop_level {
            registers[*reg].1 -= 1;
        }
        Ok(format!("r{reg}"))
    } else {
        Err(BackendError {
            status: ErrorStatus::KernelCompilation,
            context: format!("OpenCL codegen: variable {op_id} not found").into(),
        })
    }
}

/// Like [`get_var`], but for address composition only (index operands at
/// load/store sites): the returned C expression is written inline as
/// `p{buf}[{expr}]` and the index op's register must NOT be decremented.
/// One address expression is routinely shared by several load/store users
/// (accumulator pattern), and a "consumed per read" account would underflow
/// on the second user. The index op's register instead stays live for the
/// whole kernel.
fn get_var_addr(
    op_id: OpId,
    constants: &Map<OpId, Constant>,
    indices: &Map<OpId, u8>,
    reg_map: &Map<OpId, usize>,
) -> Result<String, BackendError> {
    if let Some(c) = constants.get(&op_id) {
        Ok(c.ocl())
    } else if let Some(id) = indices.get(&op_id) {
        Ok(format!("idx{id}"))
    } else if let Some(reg) = reg_map.get(&op_id) {
        Ok(format!("r{reg}"))
    } else {
        Err(BackendError {
            status: ErrorStatus::KernelCompilation,
            context: format!("OpenCL codegen: variable {op_id} not found").into(),
        })
    }
}

impl DType {
    fn ocl(self) -> &'static str {
        match self {
            Self::BF16 => todo!("bf16 should be casted to f16 or f32"),
            Self::F16 => "half",
            Self::F32 => "float",
            Self::F64 => "double",
            Self::U8 => "uchar",
            Self::U16 => "ushort",
            Self::I8 => "char",
            Self::I16 => "short",
            Self::I32 => "int",
            Self::I64 => "long",
            Self::Bool => "bool",
            Self::U32 => "uint",
            Self::U64 => "ulong",
            Self::F8E4M3 | Self::F8E5M2 => todo!("fp8 not yet supported on OpenCL"),
        }
    }
    fn ocl_vec_type(self, len: u16) -> String {
        match self {
            Self::Bool => format!("uint{len}"),
            other => format!("{}{len}", other.ocl()),
        }
    }
}

impl Constant {
    fn ocl(self) -> String {
        match self {
            Self::BF16(x) => {
                let val = f32::from(bf16::from_le_bytes(x));
                if val.is_finite() {
                    format!("{:.16}f", val)
                } else {
                    format!("as_float(0x{:08X}u)", val.to_bits())
                }
            }
            Self::F16(x) => {
                let bits: u16 = f16::from_le_bytes(x).to_bits();
                format!("as_half((ushort)0x{:04X})", bits)
            }
            Self::F32(x) => {
                let val = f32::from_le_bytes(x);
                if val.is_finite() {
                    format!("{:.16}f", val)
                } else {
                    format!("as_float(0x{:08X}u)", val.to_bits())
                }
            }
            Self::F64(x) => {
                let val = f64::from_le_bytes(x);
                if val.is_finite() {
                    format!("(double){:.16}", val)
                } else {
                    format!("as_double(0x{:016X}ul)", val.to_bits())
                }
            }
            Self::U8(x) => format!("{x}"),
            Self::I8(x) => format!("{x}"),
            Self::I16(x) => format!("{x}"),
            Self::U16(x) => format!("{x}"),
            Self::U32(x) => format!("{x}"),
            Self::U64(x) => format!("{}", u64::from_le_bytes(x)),
            Self::I32(x) => format!("(int){x}"),
            Self::I64(x) => format!("(long){}", i64::from_le_bytes(x)),
            Self::Bool(x) => format!("{x}"),
            Self::F8E4M3(_) | Self::F8E5M2(_) => todo!("fp8 not yet supported on OpenCL"),
        }
    }
}
