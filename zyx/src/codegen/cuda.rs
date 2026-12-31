// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

use crate::{
    backend::{GwsDim, gws_from_kernel},
    error::{BackendError, ErrorStatus},
    kernel::{GPUOp, Kernel, Op, OpId, PTXOp, RangeKind},
    slab::Slab,
};
#[cfg(feature = "cuda_c")]
use super::Register;
#[cfg(feature = "cuda_c")]
use crate::{
    DType, Map, Set,
    dtype::Constant,
    kernel::{BOp, MMADType, MMADims, MMALayout, MemScope, ParamKind, SourceBlock, UOp},
    scalar::{bf16, f16},
    shape::Dim,
};
#[cfg(feature = "cuda_c")]
use std::hash::BuildHasherDefault;

#[cfg(feature = "cuda_c")]
const VEC_COMPONENTS: [&str; 16] = [
    "x", "y", "z", "w", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "sa", "sb",
];

/// Bit width of one MMA input element.
#[cfg(feature = "cuda_c")]
const fn mma_input_bits(dtype: MMADType) -> u64 {
    match dtype {
        MMADType::f16_f16_f16_f32 | MMADType::f16_f16_f16_f16 => 16,
        MMADType::s8_s8_s32_s32 => 8,
        MMADType::s4_s4_s32_s32 => 4,
        MMADType::b1_b1_s32_xor_popc | MMADType::b1_b1_s32_and_popc => 1,
    }
}

/// (input type, accumulator type, op suffix, accumulator PTX constraint, accumulator C type)
#[cfg(feature = "cuda_c")]
const fn mma_dtype_parts(dtype: MMADType) -> (&'static str, &'static str, &'static str, char, &'static str) {
    match dtype {
        MMADType::f16_f16_f16_f32 => ("f16", "f32", "", 'f', "float"),
        MMADType::f16_f16_f16_f16 => ("f16", "f16", "", 'r', "unsigned"),
        MMADType::s8_s8_s32_s32 => ("s8", "s32", "", 'r', "unsigned"),
        MMADType::s4_s4_s32_s32 => ("s4", "s32", "", 'r', "unsigned"),
        MMADType::b1_b1_s32_xor_popc => ("b1", "s32", ".xor.popc", 'r', "unsigned"),
        MMADType::b1_b1_s32_and_popc => ("b1", "s32", ".and.popc", 'r', "unsigned"),
    }
}

/// MMA layout as a PTX instruction modifier.
#[cfg(feature = "cuda_c")]
const fn mma_layout_parts(layout: MMALayout) -> &'static str {
    match layout {
        MMALayout::row_col => "row.col",
    }
}

/// Name of the generated `__device__` helper for one (dims, layout, dtype) combo.
#[cfg(feature = "cuda_c")]
fn mma_helper_name(dims: MMADims, layout: MMALayout, dtype: MMADType) -> String {
    let (m, n, k) = dims.decompose_mnk();
    let (in_s, acc_s, op_s, _, _) = mma_dtype_parts(dtype);
    let layout_s = mma_layout_parts(layout).replace('.', "_");
    let op_name = op_s.replace(['.', '-'], "_");
    let prefix = if op_s.is_empty() { "" } else { "_" };
    format!("wmma_m{m}n{n}k{k}_{layout_s}_{acc_s}_{in_s}_{in_s}_{acc_s}{prefix}{op_name}")
}

/// Emit a `__device__` helper wrapping one `mma.sync` instruction.
///
/// Fragments are passed as 32-bit register arrays (a, b) and accumulator array (c).
/// Per PTX ISA, A holds m*k/32 elements per thread, B holds n*k/32, C/D holds
/// m*n/32 accumulator elements; sub-32-bit elements are bit-packed into registers.
#[cfg(feature = "cuda_c")]
fn mma_helper(dims: MMADims, layout: MMALayout, dtype: MMADType) -> String {
    use std::fmt::Write;
    let (m, n, k) = dims.decompose_mnk();
    let (in_s, acc_s, op_s, acc_ptype, acc_ct) = mma_dtype_parts(dtype);
    let in_bits = mma_input_bits(dtype);
    let na = (m * k * in_bits / 1024) as usize;
    let nb = (n * k * in_bits / 1024) as usize;
    let nc = (if acc_s == "f16" { m * n / 64 } else { m * n / 32 }) as usize;

    // D operands: %0..%{nc-1} (in-out accumulator), then A, then B.
    let mut d_list = String::from("{");
    let mut outs = String::new();
    for i in 0..nc {
        if i > 0 {
            d_list.push(',');
            outs.push_str(", ");
        }
        _ = write!(d_list, "%{i}");
        _ = write!(outs, "\"+{acc_ptype}\"(c[{i}])");
    }
    d_list.push('}');
    let mut a_list = String::from("{");
    let mut a_ins = String::new();
    for (i, r) in (0..na).enumerate() {
        if i > 0 {
            a_list.push(',');
            a_ins.push_str(", ");
        }
        _ = write!(a_list, "%{}", nc + r);
        _ = write!(a_ins, "\"r\"(a[{r}])");
    }
    a_list.push('}');
    let mut b_list = String::from("{");
    let mut b_ins = String::new();
    for (i, r) in (0..nb).enumerate() {
        if i > 0 {
            b_list.push(',');
            b_ins.push_str(", ");
        }
        _ = write!(b_list, "%{}", nc + na + r);
        _ = write!(b_ins, "\"r\"(b[{r}])");
    }
    b_list.push('}');

    let name = mma_helper_name(dims, layout, dtype);
    let mut s = String::new();
    _ = writeln!(s, "__device__ void {name}(unsigned* a, unsigned* b, {acc_ct}* c) {{");
    _ = writeln!(
        s,
        "  asm(\"mma.sync.aligned.m{m}n{n}k{k}.{}.{acc_s}.{in_s}.{in_s}.{acc_s}{op_s} \\n\\t\"",
        mma_layout_parts(layout)
    );
    _ = writeln!(s, "    \"{d_list}, {a_list}, {b_list}, {d_list};\"");
    _ = writeln!(s, "    : {outs}");
    _ = writeln!(s, "    : {a_ins}, {b_ins});");
    _ = writeln!(s, "}}");
    s
}

impl Kernel {
    /// CUDA render: lower to a descriptor-only kernel — head order `Params`,
    /// `Grid`, `LocalWorkSize`, and either assembled PTX (`PTX`, the default)
    /// or CUDA C++ source (`Source`, with `ZYX_CUDAC` set). The source emits
    /// once here; backend `compile` only decodes positions and drives NVRTC.
    pub(crate) fn render_cuda(&self) -> Result<Kernel, BackendError> {
        let mut lws = [1u32; 3];
        let mut op_id = self.head;
        let mut steps_op_id = 0usize;
        while !op_id.is_null() {
            steps_op_id += 1;
            if steps_op_id > crate::kernel::MAX_OPS as usize {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: "render_cuda: kernel exceeds the op render limit".into(),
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
        // The rendered descriptor: params, grid, block, and the renderer's
        // payload as the fourth op. Both renderers share it.
        let descriptor = |fourth: Op| -> Result<Kernel, BackendError> {
            if gws_vec.len() > 3 {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: format!("CUDA render: grid rank {} exceeds 3D", gws_vec.len()).into(),
                });
            }
            let mut gws = [GwsDim::Const(1), GwsDim::Const(1), GwsDim::Const(1)];
            for (i, g) in gws_vec.iter().enumerate() {
                gws[i] = g.clone();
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
            rendered.push_back(fourth);
            Ok(rendered)
        };
        #[cfg(feature = "cuda_c")]
        let use_cuda_c = std::env::var("ZYX_CUDAC").is_ok();
        #[cfg(not(feature = "cuda_c"))]
        let use_cuda_c = false;
        // The PTX-direct renderer is the default: the kernel is lowered by
        // `generate_ptx` alone. The CUDA C++ emission below is a different
        // renderer with its own restrictions (`ZYX_CUDAC`), and those
        // rejections would fail candidates before the PTX emitter ever saw
        // them, so it must not run at all — not even to throw the text away.
        if !use_cuda_c {
            let (ptx, _) = self.generate_ptx(&name)?;
            return descriptor(Op::PTX(Box::new(PTXOp::Bytes(ptx.into_boxed_slice()))));
        }
        #[cfg(feature = "cuda_c")]
        {
        use std::fmt::Write;

        let mut global_args = String::new();
        let mut op_id = self.head;
        let mut steps_op_id = 0usize;
        while !op_id.is_null() {
            steps_op_id += 1;
            if steps_op_id > crate::kernel::MAX_OPS as usize {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: "generate_cuda: kernel exceeds the op render limit".into(),
                });
            }
            let op = &self.ops[op_id].op;
            if let &Op::Param { dtype, kind, .. } = op {
                match kind {
                    ParamKind::Variable => _ = writeln!(global_args, "  const {}* p{op_id},", dtype.cu()),
                    ParamKind::Global => _ = writeln!(global_args, "  const {}* __restrict__ p{op_id},", dtype.cu()),
                    ParamKind::GlobalMut => _ = writeln!(global_args, "  {}* __restrict__ p{op_id},", dtype.cu()),
                }
            }
            // Walk the ENTIRE op list: Params may sit anywhere in the
            // kernel (merges append them after compute ops), and the argument
            // order must match the positional `loads` mapping used at launch.
            op_id = self.next_op(op_id);
        }
        global_args.pop();
        global_args.pop();
        global_args.push('\n');

        // Variable params are device-resident scalar slots pointer-addressed as `p{op_id}`.
        let mut var_params: Map<OpId, DType> = Map::with_hasher(BuildHasherDefault::new());
        let mut op_id = self.head;
        while !op_id.is_null() {
            if let Op::Param { dtype, kind: ParamKind::Variable, .. } = &self.ops[op_id].op {
                var_params.insert(op_id, *dtype);
            }
            op_id = self.next_op(op_id);
        }

        let (dtypes, rcs) = self.compute_dtypes_and_rcs();
        // Rank-1 shape widths lower to u16 vector lanes. Widths are
        // always concrete here — a symbolic width cannot lower, and the
        // conversion panics loudly instead of emitting wrong lanes.
        let width = |n: &Dim| u16::try_from(*n).expect("CUDA codegen: vector width is not a u16");

        let mut reg_map: Map<OpId, usize> = Map::with_capacity_and_hasher(self.ops.len().into(), BuildHasherDefault::new());
        let mut registers: Vec<Register> = Vec::new();

        let mut constants: Map<OpId, Constant> = Map::with_capacity_and_hasher(100, BuildHasherDefault::new());
        let mut indices: Map<OpId, u8> = Map::with_capacity_and_hasher(20, BuildHasherDefault::new());

        // A vector access carries its width as an unroll lane in the index.
        // The address is the scalar base (lane 0): strip the lane term and
        // skip the lane-dependent address op, which would otherwise render
        // as vector arithmetic and cannot index a pointer.
        let mut lane_base: Map<OpId, OpId> = Map::default();
        let mut skip: Set<OpId> = Set::default();
        {
            let mut probe = self.head;
            while !probe.is_null() {
                let idx = match &self.ops[probe].op {
                    Op::Load { src_idx, .. } => Some(*src_idx),
                    Op::Store { dst_idx, .. } => Some(*dst_idx),
                    _ => None,
                };
                if let Some(idx) = idx
                    && let Op::Binary { x, y, bop: BOp::Add } = *self.at(idx)
                {
                    if matches!(self.at(x), Op::Dim { .. }) {
                        lane_base.insert(probe, y);
                        skip.insert(idx);
                    } else if matches!(self.at(y), Op::Dim { .. }) {
                        lane_base.insert(probe, x);
                        skip.insert(idx);
                    }
                }
                probe = self.next_op(probe);
            }
        }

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
                    context: "generate_cuda: kernel exceeds the op render limit".into(),
                });
            }
            if skip.contains(&op_id) {
                op_id = self.next_op(op_id);
                continue;
            }
            match self.ops[op_id].op {
                Op::Source(_) => todo!(),
                Op::GPU(ref g) => match g.as_ref() {
                    GPUOp::LocalWorkSize(_) | GPUOp::Grid(_) | GPUOp::Params(_) => {
                        todo!("CUDA codegen: launch descriptor in kernel body")
                    }
                    GPUOp::Shuffle { value, lane } => {
                        let dtype = dtypes[&op_id].clone();
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype, rcs[&op_id], loop_id);
                        let src = get_var(*value, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        let l = get_var(*lane, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        _ = writeln!(
                            source,
                            "{indent}*(unsigned*)&r{reg} = __shfl_sync(0xffffffffu, *(const unsigned*)&{src}, (int){l});"
                        );
                    }
                    GPUOp::ShuffleXor { value, mask } => {
                        let dtype = dtypes[&op_id].clone();
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype, rcs[&op_id], loop_id);
                        let src = get_var(*value, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        let m = get_var(*mask, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        _ = writeln!(
                            source,
                            "{indent}*(unsigned*)&r{reg} = __shfl_xor_sync(0xffffffffu, *(const unsigned*)&{src}, (int){m});"
                        );
                    }
                    GPUOp::SubgroupSync => _ = writeln!(source, "{indent}__syncwarp();"),
                },
                Op::Spirv(_) => todo!(),
                Op::PTX(ref p) => match p.as_ref() {
                    PTXOp::VLdMatrix { dims, num, trans, dtype: _, src, addr } => {
                        let dtype = dtypes[&op_id].clone();
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype, rcs[&op_id], loop_id);
                        let idx = get_var_addr(*addr, &constants, &indices, &reg_map, loop_id, &var_params)?;
                        // `ldmatrix` takes per-lane shared-memory addresses.
                        // The generic pointer is passed as-is (`"l"`): NVRTC
                        // faults on the `__cvta_generic_to_shared` + `"r"`
                        // form, and the instruction accepts the generic
                        // shared address directly (llama.cpp does the same).
                        let words = num.words();
                        let pattern = (0..words).map(|i| format!("%{i}")).collect::<Vec<_>>().join(",");
                        let outs =
                            (0..words).map(|i| format!("\"=r\"(((unsigned*)&r{reg})[{i}])")).collect::<Vec<_>>().join(", ");
                        _ = writeln!(
                            source,
                            "{indent}asm volatile(\"ldmatrix.sync.aligned.{}.{}{}.b16 {{{pattern}}}, [%{words}];\" : {outs} : \"l\"(&p{src}[{idx}]));",
                            dims.name(),
                            num.name(),
                            trans.name(),
                        );
                    }
                    PTXOp::Bytes(_) => todo!("CUDA codegen: assembled PTX payload in kernel IR"),
                    // The device lowering that forms these runs only on the
                    // default PTX render, which discards this source: reaching
                    // here means `ZYX_CUDAC` asked for a lowered kernel, which
                    // is a bug. Only the register bookkeeping has to stay
                    // consistent.
                    PTXOp::LdMatrix { .. } | PTXOp::CvtaShared { .. } | PTXOp::SharedBase { .. } | PTXOp::LdShared { .. } => {
                        assert!(
                            std::env::var("ZYX_CUDAC").is_err(),
                            "CUDA codegen: device-lowered PTX is only formed for the PTX-direct render"
                        );
                        let dtype = dtypes[&op_id].clone();
                        let _ = new_reg(op_id, &mut reg_map, &mut registers, dtype, rcs[&op_id], loop_id);
                    }
                    PTXOp::StShared { .. } => {
                        assert!(
                            std::env::var("ZYX_CUDAC").is_err(),
                            "CUDA codegen: device-lowered PTX is only formed for the PTX-direct render"
                        );
                    }
                    PTXOp::CvtRni { x, .. } => {
                        assert!(
                            std::env::var("ZYX_CUDAC").is_err(),
                            "CUDA codegen: device-lowered PTX is only formed for the PTX-direct render"
                        );
                        let _ = get_var(*x, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        let dtype = dtypes[&op_id].clone();
                        let _ = new_reg(op_id, &mut reg_map, &mut registers, dtype, rcs[&op_id], loop_id);
                    }
                    // `prmt.b32`: the TCC byte permute, spelled `__byte_perm`.
                    PTXOp::Prmt { a, b, c } => {
                        let dtype = dtypes[&op_id].clone();
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype, rcs[&op_id], loop_id);
                        let av = get_var(*a, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        let bv = get_var(*b, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        let cv = get_var(*c, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        _ = writeln!(source, "{indent}r{reg} = __byte_perm((unsigned){av}, (unsigned){bv}, (unsigned){cv});");
                    }
                    // The exact integer dot: `__dp4a` is `dp4a.s32.s32`.
                    PTXOp::Dp4a { a, b, c } => {
                        let dtype = dtypes[&op_id].clone();
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype, rcs[&op_id], loop_id);
                        let av = get_var(*a, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        let bv = get_var(*b, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        let cv = get_var(*c, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        _ = writeln!(source, "{indent}r{reg} = __dp4a((int){av}, (int){bv}, (int){cv});");
                    }
                },
                // An address lane the device supports: the load/store covers
                // the lanes, so the address is the lane-0 base.
                Op::Dim { .. } => {
                    constants.insert(op_id, Constant::new::<i64>(0));
                }
                // Branchless select via the ternary (see the C backend):
                // per-component copy, so ±inf on the dead side stays dead.
                Op::Select { cond, if_true, if_false } => {
                    let dtype = dtypes[&op_id].clone();
                    let cond = get_var(cond, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let if_true = get_var(if_true, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let if_false = get_var(if_false, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    // NVRTC rejects mixed-type ternary arms (e.g. a half
                    // const zero against a double grad arm from autograd),
                    // so both arms cast to the select result type.
                    let ctype = dtype.0.cu();
                    match dtype.1.as_slice() {
                        [len] => {
                            for &c in VEC_COMPONENTS.iter().take(width(len) as usize) {
                                _ = writeln!(
                                    source,
                                    "{indent}r{reg}.{c} = {cond}.{c} ? ({ctype}){if_true}.{c} : ({ctype}){if_false}.{c};"
                                );
                            }
                        }
                        [] => {
                            _ = writeln!(source, "{indent}r{reg} = {cond} ? ({ctype}){if_true} : ({ctype}){if_false};");
                        }
                        _ => {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: format!("CUDA codegen: unsupported select shape {:?}", dtype.1).into(),
                            });
                        }
                    }
                }
                Op::TT { .. }
                | Op::Expand { .. }
                | Op::Permute { .. }
                | Op::Flip { .. }
                | Op::Narrow { .. }
                | Op::Reshape { .. }
                | Op::Pad { .. }
                | Op::Reduce { .. }
                | Op::After { .. }
                | Op::ToDevice { .. }
                | Op::Contiguous { .. }
                | Op::Program { .. }
                | Op::Kernel(_) => {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "CUDA codegen: unexpected kernel op (should be unfolded)".into(),
                    });
                }
                // Graph-only marker, erased at kernelization: reaching
                // codegen means the kernelizer failed to erase it.
                Op::Detach { .. } => {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "CUDA codegen: Detach should be erased at kernelization".into(),
                    });
                }
                Op::Copy { .. } => {
                    todo!("Copy lowering for CUDA (tenstorrent phase)");
                }
                Op::Const(x) => {
                    constants.insert(op_id, x);
                }
                Op::Param { .. } => {}
                Op::Storage { dtype, scope, len, .. } => match scope {
                    // 16-byte aligned: `ldmatrix` requires it for every row,
                    // and a plain shared array is only element-aligned.
                    MemScope::Local => _ = writeln!(source, "{indent}__shared__ __align__(16) {} p{op_id}[{len}];", dtype.cu()),
                    MemScope::Register => _ = writeln!(source, "{indent}{} p{op_id}[{len}];", dtype.cu()),
                    _ => unreachable!("cuda supports only local and register scopes"),
                },
                Op::Load { src: x, src_idx } => {
                    let access_shape = self.shape(op_id);
                    if rcs.contains_key(&op_id) {
                        let dtype = dtypes[&op_id].clone();
                        let rcount =
                            rcs.get(&op_id).unwrap_or_else(|| panic!("rcs missing for binary {op_id}: {:?}", self.ops[op_id].op));
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), *rcount, loop_id);
                        if matches!(self.ops[x].op, Op::Param { kind: ParamKind::Variable, .. }) {
                            _ = writeln!(source, "{indent}r{reg} = *p{x};");
                        } else {
                            let idx_id = lane_base.get(&op_id).copied().unwrap_or(src_idx);
                            let idx = get_var_addr(idx_id, &constants, &indices, &reg_map, loop_id, &var_params)?;
                            match access_shape.as_slice() {
                                [] => _ = writeln!(source, "{indent}r{reg} = p{x}[{idx}];"),
                                [len] => {
                                    _ = writeln!(
                                        source,
                                        "{indent}r{reg} = *reinterpret_cast<const {}*>(&p{x}[{idx}]);",
                                        dtype.0.cu_vec_type(width(len))
                                    )
                                }
                                [_, _] => todo!("CUDA codegen: tile load"),
                                _ => todo!("CUDA codegen: rank-3+ load access"),
                            }
                        }
                    }
                }
                Op::Store { dst: dst_buf, dst_idx, src } => {
                    // The access shape rides on the index: a store's value may
                    // be narrower (a broadcast) or an instruction result with
                    // no lane shape of its own.
                    let access_shape = self.shape(dst_idx);
                    let x = get_var(src, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let idx_id = lane_base.get(&op_id).copied().unwrap_or(dst_idx);
                    let idx = get_var_addr(idx_id, &constants, &indices, &reg_map, loop_id, &var_params)?;
                    match access_shape.as_slice() {
                        [] => _ = writeln!(source, "{indent}p{dst_buf}[{idx}] = {x};"),
                        [len] => {
                            let vec_type = dtypes[&src].0.cu_vec_type(width(len));
                            _ = writeln!(source, "{indent}*reinterpret_cast<{vec_type}*>(&p{dst_buf}[{idx}]) = {x};",);
                        }
                        [_, _] => todo!("CUDA codegen: tile store"),
                        _ => todo!("CUDA codegen: rank-3+ store access"),
                    }
                }
                Op::Wmma { dims, layout, dtype, c, a, b } => {
                    // The instruction accumulates in place over its `c`
                    // operand: running it on a `c` that another instruction
                    // still reads clobbers that shared value. Such a `c` is
                    // copied into the destination register first, and only
                    // then are `a`/`b` released, so the fresh register cannot
                    // be one the instruction still reads.
                    if rcs.get(&c).copied().unwrap_or(0) > 1 {
                        let c = get_var(c, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtypes[&op_id].clone(), rcs[&op_id], loop_id);
                        let name = mma_helper_name(dims, layout, dtype);
                        let c_cast = mma_dtype_parts(dtype).4;
                        _ = writeln!(source, "{indent}r{reg} = {c};");
                        let a = get_var(a, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        let b = get_var(b, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        _ = writeln!(source, "{indent}{name}((unsigned*)&{a}, (unsigned*)&{b}, ({c_cast}*)&r{reg});");
                    } else {
                        let a = get_var(a, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        let b = get_var(b, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        let c = get_var(c, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtypes[&op_id].clone(), rcs[&op_id], loop_id);
                        let name = mma_helper_name(dims, layout, dtype);
                        let c_cast = mma_dtype_parts(dtype).4;
                        _ = writeln!(source, "{indent}{name}((unsigned*)&{a}, (unsigned*)&{b}, ({c_cast}*)&{c});");
                        _ = writeln!(source, "{indent}r{reg} = {c};");
                    }
                }
                Op::Cast { x, dtype } => {
                    let x_var = get_var(x, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let mem_shape = dtypes[&x].1.clone();
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, (dtype, mem_shape.clone()), rcs[&op_id], loop_id);
                    if dtype == DType::BF16 {
                        _ = writeln!(source, "{indent}r{reg} = __float2bfloat16((float){x_var});");
                    } else {
                        match mem_shape.as_slice() {
                            [len] => {
                                for &c in VEC_COMPONENTS.iter().take(width(len) as usize) {
                                    _ = writeln!(source, "{indent}r{reg}.{c} = ({}){x_var}.{c};", dtype.cu());
                                }
                            }
                            _ => _ = writeln!(source, "{indent}r{reg} = ({}){x_var};", dtype.cu()),
                        }
                    }
                }
                Op::Bitcast { x, dtype } => {
                    let x_var = get_var(x, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let mem_shape = dtypes[&x].1.clone();
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, (dtype, mem_shape.clone()), rcs[&op_id], loop_id);
                    let byte_size = dtype.bit_size() as usize / 8;
                    match mem_shape.as_slice() {
                        [len] => {
                            for &c in VEC_COMPONENTS.iter().take(width(len) as usize) {
                                _ = writeln!(source, "{indent}memcpy(&r{reg}.{c}, &{x_var}.{c}, {byte_size});");
                            }
                        }
                        _ => _ = writeln!(source, "{indent}memcpy(&r{reg}, &{x_var}, {byte_size});"),
                    }
                }
                Op::Unary { x, uop } => {
                    let dtype = dtypes[&x].clone();
                    let x = get_var(x, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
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
                                        writeln!(source, "{indent}r{reg}.{c} = {}/{x}.{c};", dtype.0.one_constant().cu())
                                    }
                                    UOp::Sqrt => writeln!(source, "{indent}r{reg}.{c} = sqrt({x}.{c});"),
                                    UOp::Rsqrt => writeln!(source, "{indent}r{reg}.{c} = rsqrt({x}.{c});"),
                                    UOp::Sin => writeln!(source, "{indent}r{reg}.{c} = sin({x}.{c});"),
                                    UOp::Cos => writeln!(source, "{indent}r{reg}.{c} = cos({x}.{c});"),
                                    UOp::Floor => writeln!(source, "{indent}r{reg}.{c} = floor({x}.{c});"),
                                    UOp::Trunc => writeln!(source, "{indent}r{reg}.{c} = trunc({x}.{c});"),
                                    UOp::Abs => writeln!(source, "{indent}r{reg}.{c} = fabsf({x}.{c});"),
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
                                _ = writeln!(source, "{indent}r{reg} = {}/{x};", dtype.0.one_constant().cu());
                            }
                            UOp::Sqrt => _ = writeln!(source, "{indent}r{reg} = sqrt({x});"),
                            UOp::Rsqrt => _ = writeln!(source, "{indent}r{reg} = rsqrt({x});"),
                            UOp::Sin => _ = writeln!(source, "{indent}r{reg} = sin({x});"),
                            UOp::Cos => _ = writeln!(source, "{indent}r{reg} = cos({x});"),
                            UOp::Floor => _ = writeln!(source, "{indent}r{reg} = floor({x});"),
                            UOp::Trunc => _ = writeln!(source, "{indent}r{reg} = trunc({x});"),
                            UOp::Abs => _ = writeln!(source, "{indent}r{reg} = fabsf({x});"),
                            UOp::RoundNEven => _ = writeln!(source, "{indent}r{reg} = rint({x});"),
                        },
                        _ => {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: format!("CUDA codegen: unsupported unary shape {:?}", dtype.1).into(),
                            });
                        }
                    }
                }
                Op::Binary { x, y, bop } => {
                    let dtype = dtypes[&op_id].clone();
                    // A kept lane is an *access width*: its value is the lane-0
                    // base and the load/store covers the remaining lanes. A
                    // lane consumed as a value operand has no per-component
                    // form here (`Unroll` renders as 0, which would write lane
                    // 0 into every lane), so reject the candidate loudly
                    // instead of emitting a wrong kernel.
                    if matches!(self.at(x), Op::Dim { .. }) || matches!(self.at(y), Op::Dim { .. }) {
                        return Err(BackendError {
                            status: ErrorStatus::KernelCompilation,
                            context: format!("CUDA codegen: lane op used as a value operand of binary {op_id}").into(),
                        });
                    }
                    // The lane suffix belongs to the operand only when the
                    // operand renders as a vector register: a scalar operand
                    // broadcast into the vector, a constant, or an `Unroll`
                    // lane rendered as 0 has no component to name, and
                    // `0L.x` is not C.
                    let (x_vec, y_vec) = (
                        dtypes[&x].1.len() == 1 && reg_map.contains_key(&x),
                        dtypes[&y].1.len() == 1 && reg_map.contains_key(&y),
                    );
                    let x = get_var(x, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let y = get_var(y, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    match dtype.1.as_slice() {
                        [len] => {
                            for &c in VEC_COMPONENTS.iter().take(width(len) as usize) {
                                let x = if x_vec { format!("{x}.{c}") } else { x.clone() };
                                let y = if y_vec { format!("{y}.{c}") } else { y.clone() };
                                _ = match bop {
                                    BOp::Add => writeln!(source, "{indent}r{reg}.{c} = {x} + {y};"),
                                    BOp::Sub => writeln!(source, "{indent}r{reg}.{c} = {x} - {y};"),
                                    BOp::Mul => writeln!(source, "{indent}r{reg}.{c} = {x} * {y};"),
                                    BOp::Div => writeln!(source, "{indent}r{reg}.{c} = {x} / {y};"),
                                    BOp::Pow => writeln!(source, "{indent}r{reg}.{c} = pow((double){x}, (double){y});"),
                                    BOp::Mod if dtype.0.is_float() => {
                                        writeln!(source, "{indent}r{reg}.{c} = fmodf({x}, {y});")
                                    }
                                    BOp::Mod => writeln!(source, "{indent}r{reg}.{c} = {x} % {y};"),
                                    BOp::Cmplt => writeln!(source, "{indent}r{reg}.{c} = (unsigned int)({x} < {y});"),
                                    BOp::Cmpgt => writeln!(source, "{indent}r{reg}.{c} = (unsigned int)({x} > {y});"),
                                    BOp::Cmpge => writeln!(source, "{indent}r{reg}.{c} = (unsigned int)({x} >= {y});"),
                                    BOp::Cmple => writeln!(source, "{indent}r{reg}.{c} = (unsigned int)({x} <= {y});"),
                                    BOp::Max if dtype.0 == DType::F16 => {
                                        writeln!(source, "{indent}r{reg}.{c} = (half)fmaxf((float){x}, (float){y});")
                                    }
                                    BOp::Max if dtype.0 == DType::BF16 => {
                                        writeln!(source, "{indent}r{reg}.{c} = (__nv_bfloat16)fmaxf((float){x}, (float){y});")
                                    }
                                    BOp::Max => writeln!(source, "{indent}r{reg}.{c} = max({x}, {y});"),
                                    BOp::Or => writeln!(source, "{indent}r{reg}.{c} = {x} || {y};"),
                                    BOp::And => writeln!(source, "{indent}r{reg}.{c} = {x} && {y};"),
                                    BOp::BitXor => writeln!(source, "{indent}r{reg}.{c} = {x} ^ {y};"),
                                    BOp::BitOr => writeln!(source, "{indent}r{reg}.{c} = {x} | {y};"),
                                    BOp::BitAnd => writeln!(source, "{indent}r{reg}.{c} = {x} & {y};"),
                                    BOp::BitShiftLeft => writeln!(source, "{indent}r{reg}.{c} = {x} << {y};"),
                                    BOp::BitShiftRight => writeln!(source, "{indent}r{reg}.{c} = {x} >> {y};"),
                                    BOp::NotEq => writeln!(source, "{indent}r{reg}.{c} = (unsigned int)({x} != {y});"),
                                    BOp::Eq => writeln!(source, "{indent}r{reg}.{c} = (unsigned int)({x} == {y});"),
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
                                BOp::Mod if dtype.0.is_float() => writeln!(source, "{indent}r{reg} = fmodf({x}, {y});"),
                                BOp::Mod => writeln!(source, "{indent}r{reg} = {x} % {y};"),
                                BOp::Cmplt => writeln!(source, "{indent}r{reg} = {x} < {y};"),
                                BOp::Cmpgt => writeln!(source, "{indent}r{reg} = {x} > {y};"),
                                BOp::Cmpge => writeln!(source, "{indent}r{reg} = {x} >= {y};"),
                                BOp::Cmple => writeln!(source, "{indent}r{reg} = {x} <= {y};"),
                                BOp::Max if dtype.0 == DType::F16 => {
                                    writeln!(source, "{indent}r{reg} = (half)fmaxf((float){x}, (float){y});")
                                }
                                BOp::Max if dtype.0 == DType::BF16 => {
                                    writeln!(source, "{indent}r{reg} = (__nv_bfloat16)fmaxf((float){x}, (float){y});")
                                }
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
                                context: format!("CUDA codegen: unsupported binary shape {:?}", dtype.1).into(),
                            });
                        }
                    }
                }
                Op::Stack { ref ops } => {
                    let dtype = dtypes[&op_id].clone();
                    let mut vars = String::new();
                    for &x in ops.iter() {
                        let x = get_var(x, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        _ = write!(vars, "{x}, ");
                    }
                    vars.pop();
                    vars.pop();
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    _ = writeln!(source, "{indent}r{reg} = {{{vars}}};");
                }
                Op::Index { vec, idx } => {
                    let dtype = dtypes[&op_id].clone();
                    let x = get_var(vec, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    _ = writeln!(source, "{indent}r{reg} = {x}.{};", VEC_COMPONENTS[idx]);
                }
                Op::Range { axis, kind: scope } => {
                    indices.insert(op_id, loop_id);
                    let axis_letter = ["x", "y", "z"][axis as usize];
                    let (idx_expr, max_idx) = match scope {
                        // Dynamic dims are `-1`; the bound is only a source comment.
                        RangeKind::Group(len_id) => {
                            let max = self
                                .resolve_const(len_id)
                                .and_then(crate::dtype::Constant::as_dim)
                                .unwrap_or(-1)
                                .saturating_sub(1);
                            (format!("blockIdx.{axis_letter}"), max)
                        }
                        RangeKind::Local(len) => (format!("threadIdx.{axis_letter}"), i64::from(len).saturating_sub(1)),
                    };
                    let idx_type = self.dtype(op_id).cu();
                    _ = writeln!(source, "{indent}{idx_type} idx{loop_id} = {idx_expr}; // 0..={max_idx}");
                    loop_id += 1;
                }
                Op::Loop { len, .. } => {
                    indices.insert(op_id, loop_id);
                    // Boolean length = conditional (the old `If`); the
                    // length dtype comes from the global dtypes map.
                    let is_bool = dtypes[&len].0 == DType::Bool;
                    let len = get_var(len, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    if is_bool {
                        _ = writeln!(source, "{indent}if ({len}) {{");
                    } else {
                        _ = writeln!(
                            source,
                            "{indent}for ({idx_type} idx{loop_id} = 0; idx{loop_id} < {len}; ++idx{loop_id}) {{",
                            idx_type = self.dtype(op_id).cu()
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
                Op::Barrier => _ = writeln!(source, "{indent}__syncthreads();"),
                Op::Placement { .. } | Op::Tensor { .. } | Op::Variable(_) => {
                    todo!("runtime-only op reached CUDA codegen")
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
                    [] => dt.0.cu().to_string(),
                    [len] => dt.0.cu_vec_type(width(len)),
                    _ =>
                        return Err(BackendError {
                            status: ErrorStatus::KernelCompilation,
                            context: format!("CUDA codegen: unsupported register shape {:?}", dt.1).into()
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
                            [] => dt.0.cu().to_string(),
                            [len] => dt.0.cu_vec_type(width(len)),
                            _ =>
                                return Err(BackendError {
                                    status: ErrorStatus::KernelCompilation,
                                    context: format!("CUDA codegen: unsupported register shape {:?}", dt.1).into()
                                }),
                        }
                    );
                }
                prev_dt = dt;
            }
            _ = writeln!(reg_str, ";");
        }

        let mut pragma = String::new();
        if dtypes.values().any(|x| x.0 == DType::F16) {
            pragma += "#include <cuda_fp16.h>\n";
            pragma += "struct __align__(8) half4 { half x, y, z, w; };\n";
            pragma += "struct __align__(16) half8 { half x, y, z, w, s0, s1, s2, s3; };\n";
        }
        if dtypes.values().any(|x| x.0 == DType::BF16) {
            pragma += "#include <cuda_bf16.h>\n";
        }

        // Emit one mma helper per distinct (dims, layout, dtype) combo used by the kernel.
        let mut helper_funcs = String::new();
        let mut wmma_combos: Vec<(MMADims, MMALayout, MMADType)> = vec![];
        for (_, op) in self.iter_unordered() {
            if let Op::Wmma { dims, layout, dtype, .. } = op {
                let combo = (*dims, *layout, *dtype);
                if !wmma_combos.contains(&combo) {
                    wmma_combos.push(combo);
                }
            }
        }
        for combo in &wmma_combos {
            helper_funcs += &mma_helper(combo.0, combo.1, combo.2);
        }

        let source =
            format!("{pragma}{helper_funcs}extern \"C\"\n__global__ void {name}(\n{global_args}) {{\n{reg_str}{source}}}\n\t\0");
        return descriptor(Op::Source(SourceBlock(source.into_boxed_str())));
        }
        #[cfg(not(feature = "cuda_c"))]
        {
            unreachable!("CUDA C codegen requires feature `cuda_c`");
        }
    }
}

#[cfg(feature = "cuda_c")]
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

#[cfg(feature = "cuda_c")]
fn get_var(
    op_id: OpId,
    constants: &Map<OpId, Constant>,
    indices: &Map<OpId, u8>,
    reg_map: &Map<OpId, usize>,
    registers: &mut [Register],
    loop_level: u8,
    var_params: &Map<OpId, DType>,
) -> Result<String, BackendError> {
    if var_params.contains_key(&op_id) {
        Ok(format!("(*p{op_id})"))
    } else if let Some(c) = constants.get(&op_id) {
        Ok(c.cu())
    } else if let Some(id) = indices.get(&op_id) {
        Ok(format!("idx{id}"))
    } else if let Some(reg) = reg_map.get(&op_id) {
        if loop_level == registers[*reg].2 {
            registers[*reg].1 -= 1;
        }
        Ok(format!("r{reg}"))
    } else {
        Err(BackendError {
            status: ErrorStatus::KernelCompilation,
            context: format!("CUDA codegen: variable {op_id} not found").into(),
        })
    }
}

/// Like [`get_var`], but for address composition only (index operands at
/// load/store sites): the returned C expression is written inline as
/// `p{buf}[{expr}]` and the index op's register must NOT be decremented.
/// One address expression is routinely shared by several load/store users
/// (accumulator pattern: store / in-loop load + store / final load), and a
/// "consumed per read" account would underflow on the second user. The
/// index op's register instead stays live for the whole kernel; the
/// Load/Copy arms in `compute_dtypes_and_rcs` still count their operands
/// once (flat) for consistency with the rest of the accounting.
#[cfg(feature = "cuda_c")]
#[allow(clippy::too_many_arguments)]
fn get_var_addr(
    op_id: OpId,
    constants: &Map<OpId, Constant>,
    indices: &Map<OpId, u8>,
    reg_map: &Map<OpId, usize>,
    loop_level: u8,
    var_params: &Map<OpId, DType>,
) -> Result<String, BackendError> {
    if var_params.contains_key(&op_id) {
        Ok(format!("(*p{op_id})"))
    } else if let Some(c) = constants.get(&op_id) {
        Ok(c.cu())
    } else if let Some(id) = indices.get(&op_id) {
        Ok(format!("idx{id}"))
    } else if let Some(reg) = reg_map.get(&op_id) {
        let _ = loop_level;
        Ok(format!("r{reg}"))
    } else {
        Err(BackendError {
            status: ErrorStatus::KernelCompilation,
            context: format!("CUDA codegen: variable {op_id} not found").into(),
        })
    }
}
#[cfg(feature = "cuda_c")]
impl DType {
    pub(super) fn cu(&self) -> &'static str {
        match self {
            Self::BF16 => "__nv_bfloat16",
            Self::F16 => "half",
            Self::F32 => "float",
            Self::F64 => "double",
            Self::I8 => "signed char",
            Self::U8 => "unsigned char",
            Self::I16 => "short",
            Self::I32 => "int",
            Self::I64 => "long",
            Self::Bool => "bool",
            Self::U16 => "unsigned short",
            Self::U32 => "unsigned int",
            Self::U64 => "unsigned long",
            Self::F8E4M3 | Self::F8E5M2 => todo!("fp8 not yet supported on CUDA"),
        }
    }
    pub(super) fn cu_vec_type(&self, len: u16) -> String {
        match self {
            Self::Bool => format!("uint{len}"),
            Self::U16 => format!("ushort{len}"),
            Self::U32 => format!("uint{len}"),
            Self::U64 => format!("ulong{len}"),
            other => format!("{}{len}", other.cu()),
        }
    }
}

#[cfg(feature = "cuda_c")]
impl Constant {
    fn cu(&self) -> String {
        fn format_precise(val: impl std::fmt::Display, decimals: usize) -> String {
            let s = format!("{val:.decimals$}");
            let s = s.trim_end_matches('0').trim_end_matches('.');
            if s.contains('.') { s.to_string() } else { format!("{s}.0") }
        }
        match self {
            &Self::BF16(x) => {
                let val: f32 = bf16::from_le_bytes(x).into();
                if val.is_finite() {
                    format!("__float2bfloat16({}f)", format_precise(val, 9))
                } else {
                    format!("__float2bfloat16(__int_as_float(0x{:08X}u))", val.to_bits())
                }
            }
            &Self::F16(x) => {
                let bits: u16 = f16::from_le_bytes(x).to_bits();
                format!("__ushort_as_half(0x{:04X})", bits)
            }
            &Self::F32(x) => {
                let val = f32::from_le_bytes(x);
                if val.is_finite() {
                    format!("{}f", format_precise(val, 9))
                } else {
                    format!("__int_as_float(0x{:08X}u)", val.to_bits())
                }
            }
            &Self::F64(x) => {
                let val = f64::from_le_bytes(x);
                if val.is_finite() {
                    format_precise(val, 18)
                } else {
                    format!("__longlong_as_double(0x{:016X}ull)", val.to_bits())
                }
            }
            Self::U8(x) => format!("{x}"),
            Self::I8(x) => format!("{x}"),
            Self::I16(x) => format!("{x}"),
            Self::U16(x) => format!("{x}"),
            Self::U32(x) => format!("{x}U"),
            &Self::U64(x) => format!("{}UL", u64::from_le_bytes(x)),
            Self::I32(x) => format!("(int){x}"),
            &Self::I64(x) => format!("{}L", i64::from_le_bytes(x)),
            &Self::Bool(x) => format!("{}", x as i32),
            Self::F8E4M3(_) | Self::F8E5M2(_) => todo!("fp8 not yet supported on CUDA"),
        }
    }
}
