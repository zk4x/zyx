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

impl Kernel {
    /// C render: lower to a descriptor-only kernel — head order `Params`,
    /// `Grid`, `Source`. The C source emits once here, with the device
    /// snapshot's OpenMP setting baked into the pragma; backend `compile`
    /// only decodes positions and drives clang. The unlowered ops are
    /// consumed, never carried.
    pub(crate) fn render_c(&self) -> Result<Kernel, BackendError> {
        if self.ops.len().0 > 10000 {
            return Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: "too large kernel with more than 10k ops".to_string().into(),
            });
        }
        // Symbol name keys on the ORIGINAL kernel hash: compile hashes
        // pre-render for its disk cache, so both sides compute the same
        // value independently.
        let name = format!("k_{:016x}", self.get_hash());
        let has_openmp = self.dev_info().has_openmp;
        // Reject group lengths that are constant and exceed the device grid
        // limits; the same vector becomes the rendered `Grid` below.
        let gws_vec = gws_from_kernel(self, &self.dev_info().max_global_work_dims)?;
        let (dtypes, rcs) = self.compute_dtypes_and_rcs();
        // Rank-1 shape widths lower to u16 vector lanes. Widths are
        // always concrete here — a symbolic width cannot lower, and the
        // conversion panics loudly instead of emitting an empty loop.
        let width = |n: &Dim| u16::try_from(*n).expect("C codegen: vector width is not a u16");

        let mut reg_map: Map<OpId, usize> = Map::with_capacity_and_hasher(self.ops.len().into(), BuildHasherDefault::new());
        let mut registers: Vec<Register> = Vec::new();
        let mut constants: Map<OpId, Constant> = Map::with_capacity_and_hasher(100, BuildHasherDefault::new());
        let mut indices: Map<OpId, u8> = Map::with_capacity_and_hasher(20, BuildHasherDefault::new());
        let mut var_params: Map<OpId, DType> = Map::with_hasher(BuildHasherDefault::new());

        let mut loop_id: u8 = 0;
        let mut omp_first_private: usize = 0;
        let mut global_cast = String::new();
        let mut n_params: usize = 0;
        {
            let mut op_id = self.head;
            let mut steps_op_id = 0usize;
            while !op_id.is_null() {
                steps_op_id += 1;
                if steps_op_id > crate::kernel::MAX_OPS as usize {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "generate_c: kernel exceeds the op render limit".into(),
                    });
                }
                match self.ops[op_id].op {
                    Op::Range { kind: scope, .. } => {
                        if !matches!(scope, RangeKind::Group(_)) {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: "C codegen: C only supports group index".into(),
                            });
                        }
                        indices.insert(op_id, loop_id);
                        loop_id = loop_id.checked_add(1).expect("C: too many loops (>255)");
                    }
                    Op::Storage { dtype, scope: MemScope::Global, .. } => {
                        if dtype == DType::F16 {
                            _ = writeln!(global_cast, "  zyx_f16* p{op_id} = (zyx_f16*)args[{n_params}];");
                        } else if dtype == DType::BF16 {
                            _ = writeln!(global_cast, "  unsigned short* p{op_id} = (unsigned short*)args[{n_params}];");
                        } else {
                            let ct = dtype.c_type();
                            _ = writeln!(global_cast, "  {ct}* p{op_id} = ({ct}*)args[{n_params}];");
                        }
                        n_params += 1;
                    }
                    Op::Param { kind: ParamKind::Variable, dtype, .. } => {
                        var_params.insert(op_id, dtype);
                        if dtype == DType::F16 {
                            _ = writeln!(global_cast, "  zyx_f16 p{op_id} = *(zyx_f16*)args[{n_params}];");
                        } else if dtype == DType::BF16 {
                            _ = writeln!(global_cast, "  unsigned short p{op_id} = *(unsigned short*)args[{n_params}];");
                        } else {
                            let ct = dtype.c_type();
                            _ = writeln!(global_cast, "  {ct} p{op_id} = *({ct}*)args[{n_params}];");
                        }
                        n_params += 1;
                    }
                    Op::Param { kind: ParamKind::Global | ParamKind::GlobalMut, dtype, .. } => {
                        if dtype == DType::F16 {
                            _ = writeln!(global_cast, "  zyx_f16* p{op_id} = (zyx_f16*)args[{n_params}];");
                        } else if dtype == DType::BF16 {
                            _ = writeln!(global_cast, "  unsigned short* p{op_id} = (unsigned short*)args[{n_params}];");
                        } else {
                            let ct = dtype.c_type();
                            _ = writeln!(global_cast, "  {ct}* p{op_id} = ({ct}*)args[{n_params}];");
                        }
                        n_params += 1;
                    }
                    _ => {}
                }
                op_id = self.next_op(op_id);
            }
        }

        let mut indent = String::from("  ");
        let mut source = String::with_capacity(1000);

        let mut index_loop_depth: u8 = 0;
        loop_id = 0;
        let mut op_id = self.head;
        let mut steps_op_id = 0usize;
        while !op_id.is_null() {
            steps_op_id += 1;
            if steps_op_id > crate::kernel::MAX_OPS as usize {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: "generate_c: kernel exceeds the op render limit".into(),
                });
            }
            match self.ops[op_id].op {
                Op::Source(_) => todo!(),
                Op::GPU(_) => todo!(),
                Op::Spirv(_) => todo!(),
                Op::PTX(_) => todo!(),
                // An address lane the device supports: the load/store covers
                // the lanes, so the address is the lane-0 base.
                Op::Dim { .. } => {
                    constants.insert(op_id, Constant::new::<i64>(0));
                }
                // Branchless select: the ternary copies the winning arm's
                // bits, so ±inf on the dead side stays dead (unlike the
                // old sel*a + (1-sel)*b decomposition).
                Op::Select { cond, if_true, if_false } => {
                    let dtype = dtypes[&op_id].clone();
                    // A scalar operand broadcasts into every lane: only a
                    // vector-shaped, register-held value is lane-indexed.
                    let cond_vec = !dtypes[&cond].1.is_empty()
                        && !constants.contains_key(&cond)
                        && !indices.contains_key(&cond)
                        && !var_params.contains_key(&cond);
                    let true_vec = !dtypes[&if_true].1.is_empty()
                        && !constants.contains_key(&if_true)
                        && !indices.contains_key(&if_true)
                        && !var_params.contains_key(&if_true);
                    let false_vec = !dtypes[&if_false].1.is_empty()
                        && !constants.contains_key(&if_false)
                        && !indices.contains_key(&if_false)
                        && !var_params.contains_key(&if_false);
                    // A lane node is its own index: the value of the vector it
                    // shapes is `0, 1, ... len-1`, so a value operand that *is*
                    // the lane takes the loop's lane, not the address-marker
                    // zero `get_var` hands back.
                    let cond_lane = matches!(self.ops[cond].op, Op::Dim { .. });
                    let true_lane = matches!(self.ops[if_true].op, Op::Dim { .. });
                    let false_lane = matches!(self.ops[if_false].op, Op::Dim { .. });
                    let cond = get_var(cond, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let if_true = get_var(if_true, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let if_false = get_var(if_false, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    match dtype.1.as_slice() {
                        [n] => {
                            for i in 0..width(n) {
                                let cl = if cond_lane {
                                    format!("{i}l")
                                } else if cond_vec {
                                    lane_access(&cond, i as usize)
                                } else {
                                    cond.clone()
                                };
                                let tl = if true_lane {
                                    format!("{i}l")
                                } else if true_vec {
                                    lane_access(&if_true, i as usize)
                                } else {
                                    if_true.clone()
                                };
                                let fl = if false_lane {
                                    format!("{i}l")
                                } else if false_vec {
                                    lane_access(&if_false, i as usize)
                                } else {
                                    if_false.clone()
                                };
                                let dst = lane_access(&format!("r{reg}"), i as usize);
                                _ = writeln!(source, "{indent}{dst} = {cl} ? {tl} : {fl};");
                            }
                        }
                        _ => _ = writeln!(source, "{indent}r{reg} = {cond} ? {if_true} : {if_false};"),
                    }
                }
                Op::Range { kind: scope, .. } => {
                    let RangeKind::Group(len) = scope else {
                        return Err(BackendError {
                            status: ErrorStatus::KernelCompilation,
                            context: "C codegen: LocalIndex not expected".into(),
                        });
                    };
                    if index_loop_depth == 0 && has_openmp {
                        omp_first_private = registers.len();
                        _ = writeln!(source, "{indent}#pragma omp parallel for zyx_omp_private");
                    }
                    let len = get_var(len, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    _ = writeln!(
                        source,
                        "{indent}for ({idx_type} idx{loop_id} = 0; idx{loop_id} < {len}; ++idx{loop_id}) {{",
                        idx_type = self.dtype(op_id).c_type(),
                    );
                    indent += "  ";
                    index_loop_depth += 1;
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
                            idx_type = self.dtype(op_id).c_type()
                        );
                    }
                    indent += "  ";
                    loop_id += 1;
                }
                Op::EndLoop => {
                    indent.pop();
                    indent.pop();
                    if indent.len() < 2 {
                        indent = String::from("  ");
                    }
                    _ = writeln!(source, "{indent}}}");
                    loop_id -= 1;
                }
                Op::Const(x) => {
                    constants.insert(op_id, x);
                }
                Op::Load { src: x, src_idx } => {
                    // Access shape rides on the load itself (vector/tile
                    // loads are shaped).
                    let access_shape = self.shape(op_id);
                    if let Some(&rc) = rcs.get(&op_id) {
                        let dtype = dtypes[&op_id].clone();
                        let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rc, loop_id);
                        if matches!(self.ops[x].op, Op::Param { kind: ParamKind::Variable, .. }) {
                            match dtypes[&x].0 {
                                DType::F16 => _ = writeln!(source, "{indent}r{reg} = zyx_f16_to_f32(p{x});"),
                                DType::BF16 => _ = writeln!(source, "{indent}r{reg} = bf16tof32(p{x});"),
                                _ => _ = writeln!(source, "{indent}r{reg} = p{x};"),
                            }
                        } else {
                            let idx = get_var_addr(src_idx, &constants, &indices, &reg_map, &var_params)?;
                            // A vector access covers the lanes, so its address is
                            // the lane-0 base: a lane-shaped index expression is a
                            // vector register whose first lane names the first
                            // element the access moves. A constant, index loop
                            // variable or symbolic scalar already is that base.
                            let idx = if !dtypes[&src_idx].1.is_empty()
                                && !constants.contains_key(&src_idx)
                                && !indices.contains_key(&src_idx)
                                && !var_params.contains_key(&src_idx)
                            {
                                lane_access(&idx, 0)
                            } else {
                                idx
                            };
                            match access_shape.as_slice() {
                                [] => match dtypes[&x].0 {
                                    DType::F16 => {
                                        _ = writeln!(source, "{indent}r{reg} = zyx_f16_to_f32(p{x}[{idx}]);");
                                    }
                                    DType::BF16 => {
                                        _ = writeln!(source, "{indent}r{reg} = bf16tof32(p{x}[{idx}]);");
                                    }
                                    _ => {
                                        _ = writeln!(source, "{indent}r{reg} = p{x}[{idx}];");
                                    }
                                },
                                [len] => match dtypes[&x].0 {
                                    DType::F16 => {
                                        for i in 0..width(len) {
                                            _ = writeln!(
                                                source,
                                                "{indent}{} = zyx_f16_to_f32(p{x}[{idx} + {i}]);",
                                                lane_access(&format!("r{reg}"), i as usize)
                                            );
                                        }
                                    }
                                    DType::BF16 => {
                                        for i in 0..width(len) {
                                            _ = writeln!(
                                                source,
                                                "{indent}{} = bf16tof32(p{x}[{idx} + {i}]);",
                                                lane_access(&format!("r{reg}"), i as usize)
                                            );
                                        }
                                    }
                                    _ if !self.dev_info().supported_vec_lens.is_empty() => {
                                        _ = writeln!(
                                            source,
                                            "{indent}r{reg} = *(({}*)(p{x} + {idx}));",
                                            dtype.0.vec_type_name(width(len))
                                        );
                                    }
                                    _ => {
                                        for i in 0..width(len) {
                                            _ = writeln!(
                                                source,
                                                "{indent}{} = p{x}[{idx} + {i}];",
                                                lane_access(&format!("r{reg}"), i as usize)
                                            );
                                        }
                                    }
                                },
                                _ => {
                                    return Err(BackendError {
                                        status: ErrorStatus::KernelCompilation,
                                        context: format!("C codegen: unsupported load access {access_shape:?}").into(),
                                    });
                                }
                            }
                        }
                    }
                }
                Op::Store { dst: dst_buf, dst_idx, src } => {
                    // The access shape rides on the index arithmetic, not on
                    // the stored value: an implicit broadcast stores a scalar
                    // into every lane of a vector index. A whole-view store
                    // (null index) has no index shape, so it covers the
                    // value's own lanes.
                    let access_shape = if dst_idx.is_null() {
                        self.shape(op_id)
                    } else {
                        self.shape(dst_idx)
                    };
                    let idx = get_var_addr(dst_idx, &constants, &indices, &reg_map, &var_params)?;
                    // Same as the load: a vector access writes from its lane-0
                    // base, so a lane-shaped store index uses its first lane.
                    let idx = if !dtypes[&dst_idx].1.is_empty()
                        && !constants.contains_key(&dst_idx)
                        && !indices.contains_key(&dst_idx)
                        && !var_params.contains_key(&dst_idx)
                    {
                        lane_access(&idx, 0)
                    } else {
                        idx
                    };
                    let x_vec = !dtypes[&src].1.is_empty()
                        && !constants.contains_key(&src)
                        && !indices.contains_key(&src)
                        && !var_params.contains_key(&src);
                    let x_lane = matches!(self.ops[src].op, Op::Dim { .. });
                    let x = get_var(src, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    match access_shape.as_slice() {
                        [] => match dtypes[&dst_buf].0 {
                            DType::F16 => {
                                _ = writeln!(source, "{indent}p{dst_buf}[{idx}] = zyx_f32_to_f16({x});");
                            }
                            DType::BF16 => {
                                _ = writeln!(source, "{indent}p{dst_buf}[{idx}] = f32tobf16({x});");
                            }
                            _ => {
                                _ = writeln!(source, "{indent}p{dst_buf}[{idx}] = {x};");
                            }
                        },
                        [len] => match dtypes[&dst_buf].0 {
                            DType::F16 => {
                                for i in 0..width(len) {
                                    let xl = if x_lane {
                                        format!("{i}l")
                                    } else if x_vec {
                                        lane_access(&x, i as usize)
                                    } else {
                                        x.clone()
                                    };
                                    _ = writeln!(source, "{indent}p{dst_buf}[{idx} + {i}] = zyx_f32_to_f16({xl});");
                                }
                            }
                            DType::BF16 => {
                                for i in 0..width(len) {
                                    let xl = if x_lane {
                                        format!("{i}l")
                                    } else if x_vec {
                                        lane_access(&x, i as usize)
                                    } else {
                                        x.clone()
                                    };
                                    _ = writeln!(source, "{indent}p{dst_buf}[{idx} + {i}] = f32tobf16({xl});");
                                }
                            }
                            _ if !self.dev_info().supported_vec_lens.is_empty() => {
                                let ocl_type = dtypes[&dst_buf].0.c_type();
                                let len = width(len);
                                if !x_vec && !x_lane {
                                    // Implicit broadcast: the value is one
                                    // scalar, the access many lanes.
                                    for i in 0..len {
                                        _ = writeln!(source, "{indent}p{dst_buf}[{idx} + {i}] = {x};");
                                    }
                                } else {
                                    _ = writeln!(source, "{indent}*(({ocl_type}{len}*)(p{dst_buf} + {idx})) = {x};");
                                }
                            }
                            _ => {
                                for i in 0..width(len) {
                                    let xl = if x_lane {
                                        format!("{i}l")
                                    } else if x_vec {
                                        lane_access(&x, i as usize)
                                    } else {
                                        x.clone()
                                    };
                                    _ = writeln!(source, "{indent}p{dst_buf}[{idx} + {i}] = {xl};");
                                }
                            }
                        },
                        _ => {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: format!("C codegen: unsupported store access {access_shape:?}").into(),
                            });
                        }
                    }
                }
                Op::Cast { x, dtype } => {
                    let vlen = dtypes[&x].1.clone();
                    let src_dt = dtypes[&x].0;
                    // A scalar source broadcasts; only a vector register is
                    // lane-indexed.
                    let x_vec = !vlen.is_empty()
                        && !constants.contains_key(&x)
                        && !indices.contains_key(&x)
                        && !var_params.contains_key(&x);
                    let x_lane = matches!(self.ops[x].op, Op::Dim { .. });
                    let x = get_var(x, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, (dtype, vlen.clone()), rcs[&op_id], loop_id);
                    // F8 needs real encode/decode: a plain C cast would
                    // convert the raw byte value instead of the float it
                    // encodes. Rounding is nearest ties-up, matching
                    // scalar::f8e4m3/f8e5m2::from_f32 exactly.
                    let cast_expr = |x: &str| -> String {
                        match (src_dt, dtype) {
                            (DType::F8E4M3, DType::F8E4M3) | (DType::F8E5M2, DType::F8E5M2) => x.to_string(),
                            (DType::F8E4M3, _) => format!("({})f8e4m3_to_f32({x})", dtype.c_type()),
                            (DType::F8E5M2, _) => format!("({})f8e5m2_to_f32({x})", dtype.c_type()),
                            (_, DType::F8E4M3) => format!("f32_to_f8e4m3((float){x})"),
                            (_, DType::F8E5M2) => format!("f32_to_f8e5m2((float){x})"),
                            _ => format!("({}){x}", dtype.c_type()),
                        }
                    };
                    match vlen.as_slice() {
                        [n] => {
                            for i in 0..width(n) {
                                let xl = if x_lane {
                                    format!("{i}l")
                                } else if x_vec {
                                    lane_access(&x, i as usize)
                                } else {
                                    x.clone()
                                };
                                _ = writeln!(
                                    source,
                                    "{indent}{} = {};",
                                    lane_access(&format!("r{reg}"), i as usize),
                                    cast_expr(&xl),
                                );
                            }
                        }
                        _ => _ = writeln!(source, "{indent}r{reg} = {};", cast_expr(&x)),
                    }
                }
                Op::Bitcast { x, dtype } => {
                    let src_dtype = dtypes[&x].0;
                    let vlen = dtypes[&x].1.clone();
                    let x_vec = !vlen.is_empty()
                        && !constants.contains_key(&x)
                        && !indices.contains_key(&x)
                        && !var_params.contains_key(&x);
                    let x_lane = matches!(self.ops[x].op, Op::Dim { .. });
                    let x = get_var(x, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, (dtype, vlen.clone()), rcs[&op_id], loop_id);
                    // F16/BF16 compute regs are float, so a raw memcpy is only
                    // valid between int/float32 types. Half-precision on either
                    // side must round-trip the STORAGE bits through the
                    // conversion helpers (bit-exact: every helper below is
                    // exact on its own domain; int16 sign flips preserve bits
                    // through the unsigned-short helper params).
                    let bitcast_expr = |dst: &str, src: &str| -> String {
                        let half = |dt: DType| matches!(dt, DType::F16 | DType::BF16);
                        if src_dtype == dtype {
                            format!("{dst} = {src};")
                        } else if !half(src_dtype) && !half(dtype) {
                            format!("memcpy(&{dst}, &{src}, {});", dtype.bit_size() as usize / 8)
                        } else {
                            match (src_dtype, dtype) {
                                (DType::F16, DType::BF16) => {
                                    format!("{dst} = bf16tof32(f32tof16({src}));")
                                }
                                (DType::BF16, DType::F16) => {
                                    format!("{dst} = f16tof32(f32tobf16({src}));")
                                }
                                (_, DType::F16) => format!("{dst} = f16tof32({src});"),
                                (_, DType::BF16) => format!("{dst} = bf16tof32({src});"),
                                (DType::F16, _) => format!("{dst} = f32tof16({src});"),
                                (DType::BF16, _) => format!("{dst} = f32tobf16({src});"),
                                _ => unreachable!("bitcast half pairs covered above"),
                            }
                        }
                    };
                    match vlen.as_slice() {
                        [n] => {
                            for i in 0..width(n) {
                                let xl = if x_lane {
                                    format!("{i}l")
                                } else if x_vec {
                                    lane_access(&x, i as usize)
                                } else {
                                    x.clone()
                                };
                                _ = writeln!(
                                    source,
                                    "{indent}{}",
                                    bitcast_expr(&lane_access(&format!("r{reg}"), i as usize), &xl)
                                );
                            }
                        }
                        _ => _ = writeln!(source, "{indent}{}", bitcast_expr(&format!("r{reg}"), &x)),
                    }
                }
                Op::Unary { x, uop } => {
                    let dtype = dtypes[&x].clone();
                    let x_vec = !dtype.1.is_empty()
                        && !constants.contains_key(&x)
                        && !indices.contains_key(&x)
                        && !var_params.contains_key(&x);
                    let x_lane = matches!(self.ops[x].op, Op::Dim { .. });
                    let x = get_var(x, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    match dtype.1.as_slice() {
                        [n] => {
                            for i in 0..width(n) {
                                let lane = if x_lane {
                                    format!("{i}l")
                                } else if x_vec {
                                    lane_access(&x, i as usize)
                                } else {
                                    x.clone()
                                };
                                let dst = lane_access(&format!("r{reg}"), i as usize);
                                match uop {
                                    UOp::BitNot => _ = writeln!(source, "{indent}{dst} = ~{lane};"),
                                    UOp::Not => _ = writeln!(source, "{indent}{dst} = !{lane};"),
                                    UOp::Neg => _ = writeln!(source, "{indent}{dst} = -{lane};"),
                                    UOp::Exp2 => _ = writeln!(source, "{indent}{dst} = exp2({lane});"),
                                    UOp::Log2 => _ = writeln!(source, "{indent}{dst} = log2({lane});"),
                                    UOp::Reciprocal => {
                                        _ = writeln!(source, "{indent}{dst} = {}/{lane};", dtype.0.one_constant().c_code())
                                    }
                                    UOp::Sqrt => _ = writeln!(source, "{indent}{dst} = sqrt({lane});"),
                                    UOp::Rsqrt => {
                                        _ = writeln!(source, "{indent}{dst} = {}/sqrt({lane});", dtype.0.one_constant().c_code())
                                    }
                                    UOp::Sin => _ = writeln!(source, "{indent}{dst} = sin({lane});"),
                                    UOp::Cos => _ = writeln!(source, "{indent}{dst} = cos({lane});"),
                                    UOp::Floor => _ = writeln!(source, "{indent}{dst} = floor({lane});"),
                                    UOp::Trunc => _ = writeln!(source, "{indent}{dst} = trunc({lane});"),
                                    UOp::Abs => _ = writeln!(source, "{indent}{dst} = fabs({lane});"),
                                    UOp::RoundNEven => _ = writeln!(source, "{indent}{dst} = rint({lane});"),
                                }
                            }
                        }
                        _ => match uop {
                            UOp::BitNot => _ = writeln!(source, "{indent}r{reg} = ~{x};"),
                            UOp::Not => _ = writeln!(source, "{indent}r{reg} = !{x};"),
                            UOp::Neg => _ = writeln!(source, "{indent}r{reg} = -{x};"),
                            UOp::Exp2 => _ = writeln!(source, "{indent}r{reg} = exp2({x});"),
                            UOp::Log2 => _ = writeln!(source, "{indent}r{reg} = log2({x});"),
                            UOp::Reciprocal => _ = writeln!(source, "{indent}r{reg} = {}/{x};", dtype.0.one_constant().c_code()),
                            UOp::Sqrt => _ = writeln!(source, "{indent}r{reg} = sqrt({x});"),
                            UOp::Rsqrt => _ = writeln!(source, "{indent}r{reg} = {}/sqrt({x});", dtype.0.one_constant().c_code()),
                            UOp::Sin => _ = writeln!(source, "{indent}r{reg} = sin({x});"),
                            UOp::Cos => _ = writeln!(source, "{indent}r{reg} = cos({x});"),
                            UOp::Floor => _ = writeln!(source, "{indent}r{reg} = floor({x});"),
                            UOp::Trunc => _ = writeln!(source, "{indent}r{reg} = trunc({x});"),
                            UOp::Abs => _ = writeln!(source, "{indent}r{reg} = fabs({x});"),
                            UOp::RoundNEven => _ = writeln!(source, "{indent}r{reg} = rint({x});"),
                        },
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
                    let dtype = dtypes[&op_id].clone();
                    let vlen = match dtype.1.as_slice() {
                        [n] => width(n),
                        _ => {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: "C codegen: Vectorize requires rank-1 shape".into(),
                            });
                        }
                    };
                    _ = writeln!(source, "{indent}r{reg} = ({}){{{}}};", dtype.0.vec_type_name(vlen), vars);
                }
                Op::Wmma { .. } => {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "C codegen does not support WMMA".into(),
                    });
                }
                Op::Index { vec, idx } => {
                    let dtype = dtypes[&op_id].clone();
                    // An extract of a lane node names the lane's own index; the
                    // node itself is the address marker `get_var` renders as 0.
                    let x = if matches!(self.ops[vec].op, Op::Dim { .. }) {
                        format!("{idx}l")
                    } else {
                        let vec = get_var(vec, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                        lane_access(&vec, idx)
                    };
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    _ = writeln!(source, "{indent}r{reg} = {x};");
                }
                Op::Binary { x, y, bop } => {
                    let dtype = dtypes[&op_id].clone();
                    let x_vec = !dtypes[&x].1.is_empty()
                        && !constants.contains_key(&x)
                        && !indices.contains_key(&x)
                        && !var_params.contains_key(&x);
                    let y_vec = !dtypes[&y].1.is_empty()
                        && !constants.contains_key(&y)
                        && !indices.contains_key(&y)
                        && !var_params.contains_key(&y);
                    let x_lane = matches!(self.ops[x].op, Op::Dim { .. });
                    let y_lane = matches!(self.ops[y].op, Op::Dim { .. });
                    let x = get_var(x, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let y = get_var(y, &constants, &indices, &reg_map, &mut registers, loop_id, &var_params)?;
                    let reg = new_reg(op_id, &mut reg_map, &mut registers, dtype.clone(), rcs[&op_id], loop_id);
                    match dtype.1.as_slice() {
                        [n] => {
                            for i in 0..width(n) {
                                let xl = if x_lane {
                                    format!("{i}l")
                                } else if x_vec {
                                    lane_access(&x, i as usize)
                                } else {
                                    x.clone()
                                };
                                let yl = if y_lane {
                                    format!("{i}l")
                                } else if y_vec {
                                    lane_access(&y, i as usize)
                                } else {
                                    y.clone()
                                };
                                emit_binary_op(&mut source, &indent, reg, i as usize, &xl, &yl, bop);
                            }
                        }
                        _ => emit_binary_op(&mut source, &indent, reg, usize::MAX, &x, &y, bop),
                    }
                }
                Op::Param { .. } => {}
                Op::Storage { dtype, scope, len, .. } => {
                    debug_assert_eq!(scope, MemScope::Register, "C backend only supports register scoped storage");
                    _ = writeln!(source, "{indent}{} p{op_id}[{len}] __attribute__((aligned));", dtype.c_type(),);
                }
                Op::Barrier => {}
                Op::Copy { .. } => {
                    todo!("Copy lowering for C (tenstorrent phase)");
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
                | Op::Kernel(_)
                | Op::Placement { .. }
                | Op::Tensor { .. }
                | Op::Variable(_) => {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "C codegen: ConstView/LoadView/StoreView/Move/Reduce should not appear".into(),
                    });
                }
                // Graph-only marker, erased at kernelization: reaching
                // codegen means the kernelizer failed to erase it.
                Op::Detach { .. } => {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "C codegen: Detach should be erased at kernelization".into(),
                    });
                }
            }
            op_id = self.next_op(op_id);
        }

        for _ in 0..index_loop_depth {
            indent.pop();
            indent.pop();
            if indent.len() < 2 {
                indent = String::from("  ");
            }
            _ = writeln!(source, "{indent}}}");
        }

        if has_openmp && source.contains("zyx_omp_private") {
            // Registers assigned before the parallel loop hold loop-invariant
            // values: each thread must start with a copy (firstprivate), not
            // an uninitialized private slot. Registers created inside the loop
            // belong solely to that thread.
            let first = omp_first_private.min(registers.len());
            let mut clauses = String::new();
            if first > 0 {
                let list = (0..first).map(|i| format!("r{i}")).collect::<Vec<_>>().join(", ");
                _ = write!(clauses, " firstprivate({list})");
            }
            if registers.len() > first {
                let list = (first..registers.len()).map(|i| format!("r{i}")).collect::<Vec<_>>().join(", ");
                _ = write!(clauses, " private({list})");
            }
            source = source.replace(" zyx_omp_private", &clauses);
        }
        let mut reg_str = String::new();
        if !registers.is_empty() {
            let (dt, _, _) = &registers[0];
            let mut prev_dt = dt;
            let prefix = "  ";
            _ = write!(
                reg_str,
                "{prefix}{} r0",
                match dt.1.as_slice() {
                    [] => dt.0.c_type().into(),
                    [len] => dt.0.vec_type_name(width(len)),
                    _ =>
                        return Err(BackendError {
                            status: ErrorStatus::KernelCompilation,
                            context: format!("C codegen: unsupported register shape {:?}", dt.1).into()
                        }),
                }
            );
            for (i, (dt, _, _)) in (1..).zip(registers[1..].iter()) {
                if dt == prev_dt {
                    _ = write!(reg_str, ", r{i}");
                } else {
                    _ = write!(
                        reg_str,
                        ";\n{prefix}{} r{i}",
                        match dt.1.as_slice() {
                            [] => dt.0.c_type().into(),
                            [len] => dt.0.vec_type_name(width(len)),
                            _ =>
                                return Err(BackendError {
                                    status: ErrorStatus::KernelCompilation,
                                    context: format!("C codegen: unsupported register shape {:?}", dt.1).into()
                                }),
                        }
                    );
                }
                prev_dt = dt;
            }
            _ = writeln!(reg_str, ";");
        }

        let f16_helpers = if !dtypes.values().any(|(dt, _)| matches!(dt, DType::F16 | DType::BF16)) {
            String::new()
        } else {
            r"static inline float f16tof32(unsigned short h) {
  unsigned int sign = (unsigned int)(h & 0x8000) << 16;
  unsigned int mantissa = (unsigned int)(h & 0x03FF);
  unsigned int exp = (unsigned int)((h >> 10) & 0x1F);
  unsigned int f;
  if (exp == 0) {
    if (mantissa == 0) { f = sign; }
    else {
      // Subnormal: value = m * 2^-24. After s shifts bit 10 is set and
      // the normalized exponent field is 113 - s, so e starts at -14.
      int e = -14; unsigned int m = mantissa;
      while ((m & 0x0400) == 0) { m <<= 1; e--; }
      f = sign | ((127 + e) << 23) | ((m & 0x03FF) << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000 | (mantissa << 13);
  } else {
    f = sign | ((exp + 112) << 23) | (mantissa << 13);
  }
  float r; memcpy(&r, &f, sizeof(r)); return r;
}
// Round to nearest, ties to even -- the same conversion `__float2half` and
// `f16::from_f32` perform. Truncating here biases every store downwards, so a
// reduction that stores its accumulator in F16 loses about half an ULP per
// term and diverges on long sums.
static inline unsigned short f32tof16(float v) {
  unsigned int f; memcpy(&f, &v, sizeof(f));
  unsigned int sign = (f >> 16) & 0x8000;
  unsigned int exp = (f >> 23) & 0xFF;
  unsigned int mantissa = f & 0x007FFFFF;
  if (exp == 255) { return (unsigned short)(sign | 0x7C00 | (mantissa ? 0x0200 : 0)); }
  int new_exp = (int)exp - 127 + 15;
  if (new_exp >= 31) { return (unsigned short)(sign | 0x7C00); }
  if (new_exp <= 0) {
    // Subnormal (or zero): shift the hidden bit out and round what remains.
    if (new_exp < -10) { return (unsigned short)sign; }
    mantissa |= 0x00800000;
    int shift = 14 - new_exp;
    unsigned int m = mantissa >> shift;
    unsigned int rem = mantissa & ((1u << shift) - 1);
    unsigned int half = 1u << (shift - 1);
    if (rem > half || (rem == half && (m & 1u))) { m++; }
    return (unsigned short)(sign | m);
  }
  unsigned int m = mantissa >> 13;
  unsigned int rem = mantissa & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) { m++; }
  return (unsigned short)(sign | ((unsigned int)new_exp << 10) + m);
}
#if defined(__F16C__)
typedef _Float16 zyx_f16;
static inline float zyx_f16_to_f32(zyx_f16 h) { return (float)h; }
static inline zyx_f16 zyx_f32_to_f16(float v) { return (zyx_f16)v; }
#else
typedef unsigned short zyx_f16;
static inline float zyx_f16_to_f32(zyx_f16 h) { return f16tof32(h); }
static inline zyx_f16 zyx_f32_to_f16(float v) { return f32tof16(v); }
#endif
static inline float bf16tof32(unsigned short h) {
  unsigned int b = (unsigned int)h << 16; float r; memcpy(&r, &b, sizeof(r)); return r;
}
// Round to nearest, ties to even, like `__float2bfloat16`. The discarded 16
// bits are added back before the shift; truncation would bias every store
// downwards and make long BF16 reductions drift.
static inline unsigned short f32tobf16(float v) {
  unsigned int b; memcpy(&b, &v, sizeof(b));
  if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu)) {
    return (unsigned short)((b >> 16) | 0x0040u); // quiet NaN, keep it a NaN
  }
  b += 0x7FFFu + ((b >> 16) & 1u);
  return (unsigned short)(b >> 16);
}
"
            .to_string()
        };
        // F8 encode/decode mirrors scalar::f8e4m3/f8e5m2 bit-for-bit:
        // nearest ties-up, E4M3 saturates (never inf), E5M2 is IEEE.
        let f8_helpers = if !dtypes.values().any(|(dt, _)| matches!(dt, DType::F8E4M3 | DType::F8E5M2)) {
            String::new()
        } else {
            r"static inline float f8e4m3_to_f32(unsigned char b) {
  unsigned int sign = (b & 0x80) ? 0x80000000u : 0u;
  unsigned int e = (b >> 3) & 0x0Fu;
  unsigned int m = b & 0x07u;
  unsigned int f;
  if (e == 0) {
    if (m == 0) { f = sign; }
    else {
      int e2 = -6; unsigned int mm = m;
      while ((mm & 0x08u) == 0) { mm <<= 1; e2--; }
      f = sign | ((unsigned int)(127 + e2) << 23) | ((mm & 0x07u) << 20);
    }
  } else if (e == 15 && m == 7) {
    f = sign | 0x7F800000u | 0x00400000u;
  } else {
    f = sign | ((unsigned int)(127 + (int)e - 7) << 23) | (m << 20);
  }
  float r; memcpy(&r, &f, sizeof(r)); return r;
}
static inline unsigned char f32_to_f8e4m3(float v) {
  if (v != v) return 0x7Fu;
  unsigned int b; memcpy(&b, &v, sizeof(b));
  unsigned char sign = (unsigned char)((b >> 24) & 0x80u);
  float a = v < 0.0f ? -v : v;
  if (a == 0.0f) return sign;
  if (a >= 448.0f) return (unsigned char)(sign | 0x7Eu);
  int e = (int)floorf(log2f(a));
  if (e < -6) {
    unsigned int m = (unsigned int)(a * 512.0f + 0.5f);
    if (m >= 8) return (unsigned char)(sign | 0x08u);
    return (unsigned char)(sign | (m & 0x07u));
  }
  if (e > 8) e = 8;
  int m = (int)((a / ldexpf(1.0f, e) - 1.0f) * 8.0f + 0.5f);
  if (m >= 8) { e++; m = 0; }
  if (e > 8) return (unsigned char)(sign | 0x7Eu);
  if (e == 8 && m >= 7) return (unsigned char)(sign | 0x7Eu);
  return (unsigned char)(sign | (((e + 7) << 3) | (m & 0x07)));
}
static inline float f8e5m2_to_f32(unsigned char b) {
  unsigned int sign = (b & 0x80) ? 0x80000000u : 0u;
  unsigned int e = (b >> 2) & 0x1Fu;
  unsigned int m = b & 0x03u;
  unsigned int f;
  if (e == 0) {
    if (m == 0) { f = sign; }
    else {
      int e2 = -14; unsigned int mm = m;
      while ((mm & 0x04u) == 0) { mm <<= 1; e2--; }
      f = sign | ((unsigned int)(127 + e2) << 23) | ((mm & 0x03u) << 21);
    }
  } else if (e == 31) {
    f = sign | 0x7F800000u | (m << 21);
  } else {
    f = sign | ((unsigned int)(127 + (int)e - 15) << 23) | (m << 21);
  }
  float r; memcpy(&r, &f, sizeof(r)); return r;
}
static inline unsigned char f32_to_f8e5m2(float v) {
  if (v != v) return 0x7Fu;
  unsigned int b; memcpy(&b, &v, sizeof(b));
  unsigned char sign = (unsigned char)((b >> 24) & 0x80u);
  float a = v < 0.0f ? -v : v;
  if (a == 0.0f) return sign;
  if (a > 57344.0f) return (unsigned char)(sign | 0x7Cu);
  if (a < 0.00000762939453125f) return sign;
  int e = (int)floorf(log2f(a));
  if (e < -14) {
    unsigned int m = (unsigned int)(a * 65536.0f + 0.5f);
    if (m >= 4) return (unsigned char)(sign | 0x04u);
    return (unsigned char)(sign | (m & 0x03u));
  }
  if (e > 15) e = 15;
  int m = (int)((a / ldexpf(1.0f, e) - 1.0f) * 4.0f + 0.5f);
  if (m >= 4) { e++; m = 0; }
  if (e > 15) return (unsigned char)(sign | 0x7Cu);
  return (unsigned char)(sign | (((e + 15) << 2) | (m & 0x03)));
}
"
            .to_string()
        };

        let mut vec_types = String::new();
        for (dt, _, _) in &registers {
            if let [len] = dt.1.as_slice() {
                let len = width(len);
                let name = dt.0.vec_type_name(len);
                if !vec_types.contains(&format!("\ntypedef {} {name}", dt.0.c_type())) {
                    // A vector access is a pointer cast (`*((int32_t4*)(p + idx))`),
                    // and its lane-0 index is not necessarily aligned to the
                    // vector width (a cumsum window starts at an arbitrary
                    // offset). `ext_vector_type` alone assumes natural
                    // alignment, and clang then emits aligned SSE moves
                    // (`movdqa`/`paddd mem`) that fault on such an address.
                    // `aligned(1)` makes every vector access unaligned-safe.
                    _ = writeln!(
                        vec_types,
                        "typedef {} {name} __attribute__((ext_vector_type({len}))) __attribute__((aligned(1)));",
                        dt.0.c_type()
                    );
                }
            }
        }
        let nargs_check = if n_params > 0 {
            format!("  if (nargs != {n_params}) return;\n")
        } else {
            String::new()
        };
        let source = format!(
            "#include <math.h>\n#include <stdint.h>\n#include <string.h>\n\
             {vec_types}\
             {f16_helpers}\
             {f8_helpers}\
             void {name}(void** args, unsigned long nargs) {{\n\
             {nargs_check}\
             {global_cast}\
             {reg_str}\
             {source}}}\n"
        );
        if gws_vec.len() > 3 {
            return Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: format!("C render: grid rank {} exceeds 3D", gws_vec.len()).into(),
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
    var_params: &Map<OpId, DType>,
) -> Result<String, BackendError> {
    if var_params.contains_key(&op_id) {
        Ok(format!("p{op_id}"))
    } else if let Some(c) = constants.get(&op_id) {
        Ok(c.c_code())
    } else if let Some(&id) = indices.get(&op_id) {
        Ok(format!("idx{id}"))
    } else if let Some(&reg) = reg_map.get(&op_id) {
        if registers[reg].2 == loop_level {
            registers[reg].1 -= 1;
        }
        Ok(format!("r{reg}"))
    } else {
        Err(BackendError {
            status: ErrorStatus::KernelCompilation,
            context: format!("C codegen: variable {op_id} not found in constants, indices, or registers").into(),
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
    var_params: &Map<OpId, DType>,
) -> Result<String, BackendError> {
    if var_params.contains_key(&op_id) {
        Ok(format!("p{op_id}"))
    } else if let Some(c) = constants.get(&op_id) {
        Ok(c.c_code())
    } else if let Some(&id) = indices.get(&op_id) {
        Ok(format!("idx{id}"))
    } else if let Some(&reg) = reg_map.get(&op_id) {
        Ok(format!("r{reg}"))
    } else {
        Err(BackendError {
            status: ErrorStatus::KernelCompilation,
            context: format!("C codegen: variable {op_id} not found in constants, indices, or registers").into(),
        })
    }
}

fn lane_access(var: &str, lane: usize) -> String {
    if lane < 10 {
        format!("{var}.s{lane}")
    } else {
        // clang parses `.s10`..`.s15` as multi-lane swizzles, not decimal
        // lanes, so lanes >= 10 must use subscript indexing.
        format!("{var}[{lane}]")
    }
}

fn emit_binary_op(source: &mut String, indent: &str, reg: usize, lane: usize, x: &str, y: &str, bop: BOp) {
    let dst = if lane == usize::MAX {
        format!("r{reg}")
    } else {
        lane_access(&format!("r{reg}"), lane)
    };
    _ = match bop {
        BOp::Add => writeln!(source, "{indent}{dst} = {x} + {y};"),
        BOp::Sub => writeln!(source, "{indent}{dst} = {x} - {y};"),
        BOp::Mul => writeln!(source, "{indent}{dst} = {x} * {y};"),
        BOp::Div => writeln!(source, "{indent}{dst} = {x} / {y};"),
        BOp::Pow => writeln!(source, "{indent}{dst} = pow({x}, {y});"),
        BOp::Mod => writeln!(source, "{indent}{dst} = (int){x} % (int){y};"),
        BOp::Cmplt => writeln!(source, "{indent}{dst} = {x} < {y};"),
        BOp::Cmpgt => writeln!(source, "{indent}{dst} = {x} > {y};"),
        BOp::Cmpge => writeln!(source, "{indent}{dst} = {x} >= {y};"),
        BOp::Cmple => writeln!(source, "{indent}{dst} = {x} <= {y};"),
        BOp::Max => writeln!(source, "{indent}{dst} = fmax({x}, {y});"),
        BOp::Or => writeln!(source, "{indent}{dst} = {x} || {y};"),
        BOp::And => writeln!(source, "{indent}{dst} = {x} && {y};"),
        BOp::BitXor => writeln!(source, "{indent}{dst} = {x} ^ {y};"),
        BOp::BitOr => writeln!(source, "{indent}{dst} = {x} | {y};"),
        BOp::BitAnd => writeln!(source, "{indent}{dst} = {x} & {y};"),
        BOp::BitShiftLeft => writeln!(source, "{indent}{dst} = {x} << {y};"),
        BOp::BitShiftRight => writeln!(source, "{indent}{dst} = {x} >> {y};"),
        BOp::NotEq => writeln!(source, "{indent}{dst} = {x} != {y};"),
        BOp::Eq => writeln!(source, "{indent}{dst} = {x} == {y};"),
    };
}

impl DType {
    pub(crate) fn c_type(self) -> &'static str {
        match self {
            Self::F64 => "double",
            Self::U8 | Self::Bool => "uint8_t",
            Self::U16 => "uint16_t",
            Self::U32 => "uint32_t",
            Self::U64 => "uint64_t",
            Self::I8 => "int8_t",
            Self::I16 => "int16_t",
            Self::I32 => "int32_t",
            Self::I64 => "int64_t",
            Self::F32 | Self::F16 | Self::BF16 => "float",
            // F8 rides in uint8_t lanes holding the raw bits; Cast arms
            // convert via the f8 helpers below, never plain C casts.
            Self::F8E4M3 | Self::F8E5M2 => "uint8_t",
        }
    }

    fn vec_type_name(self, len: u16) -> String {
        format!("{}{}", self.c_type(), len).replace(' ', "_")
    }
}

impl Constant {
    pub fn c_code(self) -> String {
        match self {
            // Nine significant digits round-trip an f32 exactly, seventeen an
            // f64 (`{:.8e}` prints one digit before the point and eight after).
            // C's strtod is correctly rounded, so the literal is the value.
            Self::F32(x) => {
                let val = f32::from_le_bytes(x);
                if val.is_finite() {
                    format!("{:.8e}f", val)
                } else if val.is_nan() {
                    "NAN".to_string()
                } else if val.is_sign_negative() {
                    "(-INFINITY)".to_string()
                } else {
                    "INFINITY".to_string()
                }
            }
            Self::F64(x) => {
                let val = f64::from_le_bytes(x);
                if val.is_finite() {
                    format!("{:.16e}", val)
                } else if val.is_nan() {
                    "NAN".to_string()
                } else if val.is_sign_negative() {
                    "(-INFINITY)".to_string()
                } else {
                    "INFINITY".to_string()
                }
            }
            Self::U8(x) => format!("{x}"),
            Self::U16(x) => format!("{x}"),
            Self::U32(x) => format!("{x}"),
            Self::U64(x) => format!("{}ul", u64::from_le_bytes(x)),
            Self::I8(x) => format!("{x}"),
            Self::I16(x) => format!("{x}"),
            Self::I32(x) => format!("(int){x}"),
            Self::I64(x) => format!("{}l", i64::from_le_bytes(x)),
            Self::Bool(x) => format!("{}", x as i32),
            Self::F16(x) => {
                let val = f16::from_le_bytes(x).to_f32();
                if val.is_finite() {
                    format!("{:.8e}f", val)
                } else if val.is_nan() {
                    "NAN".to_string()
                } else if val.is_sign_negative() {
                    "(-INFINITY)".to_string()
                } else {
                    "INFINITY".to_string()
                }
            }
            Self::BF16(x) => {
                let val = bf16::from_le_bytes(x).to_f32();
                if val.is_finite() {
                    format!("{:.8e}f", val)
                } else if val.is_nan() {
                    "NAN".to_string()
                } else if val.is_sign_negative() {
                    "(-INFINITY)".to_string()
                } else {
                    "INFINITY".to_string()
                }
            }
            // F8 constants ride as raw bits; conversion happens in Cast arms.
            Self::F8E4M3(x) | Self::F8E5M2(x) => format!("{x}"),
        }
    }
}
