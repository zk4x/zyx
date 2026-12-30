// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! PTX assembly codegen from zyx kernel IR.

use crate::{
    DType, Map, Set,
    backend::gws_from_kernel,
    dtype::Constant,
    error::{BackendError, ErrorStatus},
    kernel::{BOp, GPUOp, IDX_T, Kernel, MMADType, MMADims, MMALayout, MemScope, Op, OpId, PTXOp, ParamKind, RangeKind, UOp},
    shape::Dim,
};
use std::fmt::Write;

/// One PTX register slot: the value's `(dtype, lane shape)`, its live
/// reference count, the loop level it was assigned at, and its physical
/// base register.
type PhysRegister = ((DType, Vec<Dim>), u32, u8, u16);

impl DType {
    fn ptx(&self) -> &'static str {
        match self {
            Self::BF16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I8 => "s8",
            Self::I16 => "s16",
            Self::I32 => "s32",
            Self::I64 => "s64",
            Self::Bool => "pred",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::F8E4M3 => "e4m3",
            Self::F8E5M2 => "e5m2",
        }
    }

    fn mem_ptx(&self) -> &'static str {
        match self {
            Self::BF16 | Self::F16 => "b16",
            Self::Bool => "u8",
            _ => self.ptx(),
        }
    }

    fn reg_ptx(&self) -> &'static str {
        match self {
            Self::BF16 | Self::F16 => "b16",
            Self::Bool => "pred",
            // mma.sync operands and bit-packed pairs require the untyped
            // 32-bit register type.
            Self::U32 | Self::I32 => "b32",
            _ => self.ptx(),
        }
    }
}

impl Constant {
    fn ptx(&self) -> String {
        fn format_precise(val: impl std::fmt::Display, decimals: usize) -> String {
            let s = format!("{:.*}", decimals, val);
            let s = s.trim_end_matches('0').trim_end_matches('.');
            if s.contains('.') { s.to_string() } else { format!("{s}.0") }
        }
        match self {
            // bf16 lives in a b16 register and every use is a raw bit pattern
            // (`ld/st.b16`, the f32 pack around arithmetic), so the immediate
            // is the 16-bit encoding, exactly like f16.
            Self::BF16(x) => format!("0x{:04X}", u16::from_le_bytes(*x)),
            Self::F16(x) => format!("0x{:04X}", u16::from_le_bytes(*x)),
            Self::F32(x) => {
                let val = f32::from_le_bytes(*x);
                if val.is_finite() {
                    format_precise(val, 9)
                } else {
                    format!("0f{:08X}", val.to_bits())
                }
            }
            Self::F64(x) => {
                let val = f64::from_le_bytes(*x);
                if val.is_finite() {
                    format_precise(val, 18)
                } else {
                    format!("0d{:016X}", val.to_bits())
                }
            }
            Self::U8(x) => format!("{x}"),
            Self::I8(x) => format!("{x}"),
            Self::I16(x) => format!("{x}"),
            Self::U16(x) => format!("{x}"),
            Self::U32(x) => format!("{x}U"),
            Self::U64(x) => format!("{}", u64::from_le_bytes(*x)),
            Self::I32(x) => format!("{x}"),
            Self::I64(x) => format!("{}", i64::from_le_bytes(*x)),
            Self::Bool(x) => format!("{}", if *x { 1 } else { 0 }),
            Self::F8E4M3(_) | Self::F8E5M2(_) => todo!("fp8 immediates not yet supported in PTX"),
        }
    }
}

/// The element offset and width of a register-scope access. A register file
/// has no address, so the index must name registers statically: a constant, or
/// a constant base plus an `Unroll(n)` lane — the index vector `{0, .., n-1}`,
/// which is a run of `n` consecutive registers.
/// The slot a register-storage access starts at: lane 0 of its index.
///
/// A compile-time constant, or `base + lane` where the lane is the access
/// width (its value at lane 0 is 0) — the same convention every access uses.
/// A register file has no runtime index, so anything else is a loud error:
/// the IR has to unroll that lane before codegen.
fn slot_base(kernel: &Kernel, idx: OpId) -> u16 {
    let at = match kernel.at(idx) {
        // A loop op *is* the loop index: its value is runtime, never its
        // trip count.
        Op::Loop { .. } => todo!("PTX: runtime index into a register storage"),
        // Lane 0 of an unroll vector sits at offset 0.
        Op::Dim { .. } => 0i64,
        // Both sides contribute to lane 0; a nested `(c + lane) + d` must
        // sum every constant instead of dropping the inner one.
        Op::Binary { x, y, bop: BOp::Add } => {
            let a = i64::from(slot_base(kernel, *x));
            let b = i64::from(slot_base(kernel, *y));
            a.checked_add(b).expect("PTX: register slot out of range")
        }
        _ => kernel
            .resolve_const(idx)
            .and_then(Constant::as_dim)
            .unwrap_or_else(|| todo!("PTX: runtime index into a register storage")),
    };
    u16::try_from(at).expect("PTX: register slot out of range")
}

/// The factor the lane-0 offset of an index expression is known to be
/// divisible by. `0` means "always divisible" (an `Unroll` lane starts at
/// offset 0). The vector codegen uses this to keep `ld/st.v4` only on
/// naturally aligned addresses; PTX vector accesses fault otherwise, and a
/// cumsum window or an odd row stride is not alignable.
fn index_align_factor(kernel: &Kernel, id: OpId) -> i64 {
    let gcd = |mut a: i64, mut b: i64| {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a.abs()
    };
    match kernel.at(id) {
        Op::Const(c) => c.as_dim().map(|v| v.saturating_abs()).unwrap_or(1),
        Op::Dim { .. } => 0,
        Op::Cast { x, .. } | Op::Bitcast { x, .. } | Op::Unary { x, .. } => index_align_factor(kernel, *x),
        Op::Binary { x, y, bop } => {
            let kx = index_align_factor(kernel, *x);
            let ky = index_align_factor(kernel, *y);
            match bop {
                BOp::Add | BOp::Sub => gcd(kx, ky),
                BOp::Mul => {
                    if kx == 0 || ky == 0 {
                        0
                    } else {
                        kx.saturating_mul(ky)
                    }
                }
                BOp::Div => match kernel.resolve_const(*y).and_then(Constant::as_dim) {
                    Some(c) if c > 0 && (kx == 0 || kx % c == 0) => {
                        if kx == 0 {
                            0
                        } else {
                            kx / c
                        }
                    }
                    _ => 1,
                },
                BOp::BitShiftLeft => match kernel.resolve_const(*y).and_then(Constant::as_dim) {
                    Some(s) if (0..=62).contains(&s) => {
                        if kx == 0 {
                            0
                        } else {
                            kx.saturating_mul(1i64 << s)
                        }
                    }
                    _ => 1,
                },
                _ => 1,
            }
        }
        _ => 1,
    }
}

fn index_aligned(kernel: &Kernel, idx: OpId, width: Dim) -> bool {
    if width <= 1 {
        return true;
    }
    let factor = index_align_factor(kernel, idx);
    factor == 0 || factor % width == 0
}

struct Compiler {
    var_map: Map<OpId, u16>,
    /// Ops that name an existing register instead of owning one (a component
    /// extract): their value is one register of another op, so reading them
    /// must not consume that op's slot.
    aliases: Set<OpId>,
    loops: Vec<(u16, u16, u16)>,
    if_labels: Vec<u16>,
    // Parallels every open Loop: true = boolean (conditional) close,
    // false = counted-loop close. The closes emit different code
    // (ENDIF label vs loop back-edge), unlike the C-like backends.
    scope_is_bool: Vec<bool>,
    scopes: Map<OpId, MemScope>,
    header: String,
    body: String,
    indent: String,
    // One slot per op; a Vector(len) slot owns `len` consecutive physical
    // PTX registers, `var_map` holds the physical base register index.
    registers: Vec<PhysRegister>,
    phys_regs: u16,
    loop_level: u8,
}

impl Compiler {
    fn bop_to_ptx(&self, bop: BOp, dtype: DType) -> &'static str {
        match bop {
            // bf16 arithmetic rounds at each step: `add.bf16` is not a valid
            // form, `add.rn.bf16` is.
            BOp::Add if dtype == DType::BF16 => "add.rn",
            BOp::Sub if dtype == DType::BF16 => "sub.rn",
            BOp::Add => "add",
            BOp::Sub => "sub",
            BOp::Mul => {
                if dtype == DType::BF16 {
                    "mul.rn"
                } else if dtype.is_float() {
                    "mul"
                } else {
                    "mul.lo"
                }
            }
            BOp::Div => {
                if dtype == DType::F32 {
                    "div.approx"
                } else if dtype == DType::F64 {
                    "div.rn"
                } else {
                    "div"
                }
            }
            BOp::Pow => todo!(),
            BOp::Mod => "rem",
            BOp::Cmplt => "setp.lt",
            BOp::Cmpgt => "setp.gt",
            BOp::Cmpge => "setp.ge",
            BOp::Cmple => "setp.le",
            BOp::Max => "max",
            BOp::Or => "or",
            BOp::And => "and",
            BOp::BitXor => "xor",
            BOp::BitOr => "or",
            BOp::BitAnd => "and",
            BOp::BitShiftLeft => "shl",
            BOp::BitShiftRight => "shr",
            // C `!=` is unordered: it is true when either side is NaN, so
            // floats need `setp.neu`, not the ordered `setp.ne`.
            BOp::NotEq if dtype.is_float() => "setp.neu",
            BOp::NotEq => "setp.ne",
            BOp::Eq => "setp.eq",
        }
    }

    fn uop_to_ptx(&self, uop: UOp, dtype: DType) -> Result<&'static str, BackendError> {
        match uop {
            UOp::Neg => Ok("neg"),
            // Not/BitNot need dedicated emission (setp+selp / .bN suffix
            // with b-typed registers); a bare name here would miscompile.
            UOp::Not | UOp::BitNot => Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: "PTX: Not/BitNot must use the dedicated Unary emission arms".into(),
            }),
            UOp::Exp2 => match dtype {
                DType::F32 | DType::F64 => Ok("ex2.approx"),
                DType::F16 => Ok("ex2.approx"),
                _ => Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: format!("PTX: ex2.approx is only available for f32/f64/f16, not {dtype:?}").into(),
                }),
            },
            UOp::Log2 => match dtype {
                DType::F32 | DType::F64 => Ok("lg2.approx"),
                _ => Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: format!("PTX: lg2.approx is only available for f32/f64, not {dtype:?}").into(),
                }),
            },
            UOp::Reciprocal => Ok("rcp.ftz.approx"),
            UOp::Sqrt => match dtype {
                DType::F32 => Ok("sqrt.approx"),
                DType::F64 => Ok("sqrt.rn"),
                _ => Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: format!("PTX: sqrt not available for {dtype:?}").into(),
                }),
            },
            UOp::Rsqrt => match dtype {
                DType::F32 => Ok("rsqrt.approx"),
                DType::F16 => Ok("rsqrt.approx"),
                // `rsqrt.approx.f64` has existed since PTX ISA 7.0 and is
                // accepted for sm_75; there is no need for a reciprocal of a
                // square root.
                DType::F64 => Ok("rsqrt.approx"),
                _ => Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: format!("PTX: rsqrt not available for {dtype:?}").into(),
                }),
            },
            UOp::Sin => match dtype {
                DType::F32 => Ok("sin.approx"),
                _ => Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: format!("PTX: sin.approx is only available for f32, not {dtype:?}").into(),
                }),
            },
            UOp::Cos => match dtype {
                DType::F32 => Ok("cos.approx"),
                _ => Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: format!("PTX: cos.approx is only available for f32, not {dtype:?}").into(),
                }),
            },
            UOp::Floor => Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: "PTX: UOp::Floor must use cvt.rmi, not a separate instruction".into(),
            }),
            UOp::Trunc => Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: "PTX: UOp::Trunc must use cvt.rzi, not a separate instruction".into(),
            }),
            UOp::Abs => Ok("abs"),
            UOp::RoundNEven => Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: "PTX: UOp::RoundNEven must use cvt.rni, not a separate instruction".into(),
            }),
        }
    }

    fn get_scope(&self, ops: &Kernel, var: OpId) -> MemScope {
        if let Some(&scope) = self.scopes.get(&var) {
            return scope;
        }
        // Kernel buffer arguments are Op::Param — they live in global memory.
        if matches!(ops.ops[var].op, Op::Param { kind: ParamKind::Global | ParamKind::GlobalMut, .. }) {
            return MemScope::Global;
        }
        MemScope::Register
    }

    /// Number of physical PTX registers owned by one logical slot:
    /// the shape's element count. Widths are always concrete here — a
    /// symbolic width cannot lower, and the conversion panics loudly.
    fn slot_len(shape: &[Dim]) -> u16 {
        match shape {
            [] => 1,
            [n] => u16::try_from(*n).expect("PTX: vector width is not a u16"),
            [_, _] => todo!("PTX: tile shape not implemented"),
            _ => todo!("PTX: rank-3+ shape not implemented"),
        }
    }

    fn slot_of(&self, base: u16) -> usize {
        self.registers.iter().position(|r| r.3 == base).expect("PTX: register base without owning slot")
    }

    fn new_reg(&mut self, dtype: DType, shape: Vec<Dim>, rc: u32) -> u16 {
        for reg in self.registers.iter_mut() {
            if reg.1 == 0 && reg.0.0 == dtype && reg.0.1 == shape && self.loop_level <= reg.2 {
                // Freed slot: reuse it (its physical base is unchanged).
                reg.1 = rc;
                reg.2 = self.loop_level;
                return reg.3;
            }
        }
        let base = self.phys_regs;
        self.phys_regs += Self::slot_len(&shape);
        self.registers.push(((dtype, shape), rc, self.loop_level, base));
        base
    }

    fn new_var(&mut self, op_id: OpId, dtype: DType, shape: Vec<Dim>, rc: u32) -> u16 {
        let base = self.new_reg(dtype, shape, rc);
        self.var_map.insert(op_id, base);
        base
    }

    /// Pack the four int8 elements one lane holds for an `m8n8k16` int8 mma
    /// operand into the one 32-bit register the instruction takes (k
    /// ascending, lowest k in the lowest byte). A single 32-bit component is
    /// already that word — the form a packed int8 tile is read in, one
    /// `ld.shared.b32` per operand — and is used as it is.
    /// The one 32-bit operand word an `m8n8k16` int8 mma lane holds: four
    /// int8 values, lowest k in the lowest byte. The instruction reads the
    /// word, not its bytes, so a staged int8 tile is read as one `u32` per
    /// operand and used as it is.
    fn pack_s8_mma_operand(&mut self, comps: &[u16]) -> u16 {
        match comps {
            [w] => {
                let reg = self.new_reg(DType::U32, Vec::new(), 1);
                _ = writeln!(self.body, "{}mov.b32 %r{reg}, %r{w};", self.indent);
                reg
            }
            other => todo!(
                "PTX: s8 mma operand must be one packed 32-bit word (four int8 bytes), got {} components: \
                 stage the operand as a word, a per-byte operand needs the register widening first",
                other.len()
            ),
        }
    }

    fn get_var(&mut self, x: OpId) -> u16 {
        let r = self.var_map[&x];
        if self.aliases.contains(&x) {
            return r;
        }
        let slot = self.slot_of(r);
        if self.loop_level == self.registers[slot].2 {
            self.registers[slot].1 -= 1;
        }
        r
    }

    /// Like [`Compiler::get_var`], but for address composition only (index
    /// operands at load/store sites): the returned register indexes the inline
    /// address expression and the index op's register must NOT be decremented.
    /// One address expression is routinely shared by several load/store users
    /// (accumulator pattern), and a "consumed per read" account would underflow
    /// on the second user. The index op's register instead stays live for the
    /// whole kernel.
    fn get_var_addr(&mut self, x: OpId) -> u16 {
        self.var_map[&x]
    }

    /// Physical register indices of an operand's components. A Stack groups
    /// already-mapped scalar registers; a Vector-layout op owns consecutive
    /// registers from its base.
    fn components_of(
        &mut self,
        kernel: &Kernel,
        op: OpId,
        dtypes: &Map<OpId, (DType, Vec<Dim>)>,
    ) -> Result<Vec<u16>, BackendError> {
        match &kernel.ops[op].op {
            Op::Stack { ops } => Ok(ops.iter().map(|&x| self.var_map[&x]).collect()),
            _ => {
                let (_, shape) = dtypes[&op].clone();
                let len = Self::slot_len(&shape);
                let base = self.var_map[&op];
                Ok((0..len).map(|i| base + i).collect())
            }
        }
    }

    fn release_reg(&mut self, x: u16) {
        let slot = self.slot_of(x);
        self.registers[slot].1 -= 1;
    }

    /// Emit a load from `[ %address ]` into the register(s) at `reg`.
    /// `space` is one of "global", "shared", "local".
    fn emit_load(
        &mut self,
        shape: &[Dim],
        dtype: DType,
        reg: u16,
        space: &str,
        addr: &str,
        aligned: bool,
    ) -> Result<(), BackendError> {
        match shape {
            [] if dtype == DType::Bool => {
                // A predicate has no memory form: read the byte, then compare.
                let tmp = self.new_reg(DType::U32, Vec::new(), 1);
                _ = writeln!(self.body, "{}ld.{}.u8 %r{tmp}, [{addr}];", self.indent, space);
                _ = writeln!(self.body, "{}setp.ne.u32 %r{reg}, %r{tmp}, 0;", self.indent);
                self.release_reg(tmp);
            }
            [] => {
                if matches!(dtype, DType::F16 | DType::BF16) {
                    let tmp = self.new_reg(DType::U16, Vec::new(), 1);
                    _ = writeln!(self.body, "{}ld.{}.b16 %r{tmp}, [{addr}];", self.indent, space);
                    _ = writeln!(self.body, "{}mov.b16 %r{reg}, %r{tmp};", self.indent);
                    self.release_reg(tmp);
                } else {
                    _ = writeln!(self.body, "{}ld.{}.{} %r{reg}, [{addr}];", self.indent, space, dtype.mem_ptx());
                }
            }
            [n] if dtype == DType::Bool => {
                let n = usize::try_from(*n).expect("PTX: vector width");
                for i in 0..n {
                    let off = i;
                    let a = if off == 0 { addr.to_string() } else { format!("{addr}+{off}") };
                    let tmp = self.new_reg(DType::U32, Vec::new(), 1);
                    _ = writeln!(self.body, "{}ld.{}.u8 %r{tmp}, [{a}];", self.indent, space);
                    _ = writeln!(self.body, "{}setp.ne.u32 %r{}, %r{tmp}, 0;", self.indent, reg + i as u16);
                    self.release_reg(tmp);
                }
            }
            [4] if dtype == DType::F32 && aligned => {
                _ = writeln!(
                    self.body,
                    "{}ld.{}.v4.f32 {{%r{reg}, %r{}, %r{}, %r{}}}, [{addr}];",
                    self.indent,
                    space,
                    reg + 1,
                    reg + 2,
                    reg + 3
                );
            }
            // A vector of f16 pairs: one 32-bit word per pair, unpacked into
            // one 16-bit slot per element. Only on a naturally aligned
            // address; otherwise the generic arm reads each element scalar.
            [n] if aligned && matches!(dtype, DType::F16 | DType::BF16) && *n % 2 == 0 && *n <= 8 => {
                let words = usize::try_from(n / 2).expect("pack word count");
                let t = self.new_reg(DType::U32, vec![Dim::from(words as i64)], words as u32);
                match words {
                    1 => _ = writeln!(self.body, "{}ld.{}.b32 %r{t}, [{addr}];", self.indent, space),
                    2 => _ = writeln!(self.body, "{}ld.{}.v2.b32 {{%r{t}, %r{}}}, [{addr}];", self.indent, space, t + 1),
                    _ => {
                        _ = writeln!(
                            self.body,
                            "{}ld.{}.v4.b32 {{%r{t}, %r{}, %r{}, %r{}}}, [{addr}];",
                            self.indent,
                            space,
                            t + 1,
                            t + 2,
                            t + 3
                        )
                    }
                }
                for w in 0..words {
                    let (lo, hi) = (reg + 2 * w as u16, reg + 2 * w as u16 + 1);
                    _ = writeln!(self.body, "{}mov.b32 {{%r{lo}, %r{hi}}}, %r{};", self.indent, t + w as u16);
                }
                self.release_reg(t);
            }
            [_] => {
                // PTX vectors hold at most four 32-bit elements, and the
                // register file has no address: a wider (or odd) access is a
                // run of scalar loads at ascending byte offsets. A one-element
                // value broadcasts.
                let n = usize::try_from(shape[0]).expect("PTX: vector width");
                let elem = usize::from(dtype.bit_size() / 8);
                for i in 0..n {
                    let off = i * elem;
                    let a = if off == 0 { addr.to_string() } else { format!("{addr}+{off}") };
                    if matches!(dtype, DType::F16 | DType::BF16) {
                        let tmp = self.new_reg(DType::U16, Vec::new(), 1);
                        _ = writeln!(self.body, "{}ld.{}.b16 %r{tmp}, [{a}];", self.indent, space);
                        _ = writeln!(self.body, "{}mov.b16 %r{}, %r{tmp};", self.indent, reg + i as u16);
                        self.release_reg(tmp);
                    } else {
                        _ = writeln!(self.body, "{}ld.{}.{} %r{}, [{a}];", self.indent, space, dtype.mem_ptx(), reg + i as u16);
                    }
                }
            }
            [_, _] => todo!("PTX: tile load not implemented"),
            _ => todo!("PTX: rank-3+ load not implemented"),
        }
        Ok(())
    }

    /// Convert one value register between float widths. `Select` and `Store`
    /// can see an arm/value of a different dtype than the result (the graph
    /// promotes), and PTX registers are typed: the value is converted, never
    /// moved at the wrong width.
    fn convert_value(&mut self, reg: u16, from: DType, to: DType) -> Result<u16, BackendError> {
        if from == to {
            return Ok(reg);
        }
        let (op, tmp) = match (from, to) {
            (DType::F16, DType::F32) => ("cvt.f32.f16", DType::F32),
            (DType::BF16, DType::F32) => ("cvt.f32.bf16", DType::F32),
            (DType::F32, DType::F16) => ("cvt.rn.f16.f32", DType::F16),
            (DType::F32, DType::BF16) => ("cvt.rn.bf16.f32", DType::BF16),
            _ => {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: format!("PTX: no {from:?} to {to:?} conversion").into(),
                });
            }
        };
        let t = self.new_reg(tmp, Vec::new(), 1);
        _ = writeln!(self.body, "{}{op} %r{t}, %r{reg};", self.indent);
        Ok(t)
    }

    /// Convert store components to the buffer's dtype before the store.
    fn convert_store(&mut self, regs: &[u16], from: DType, to: DType) -> Result<Vec<u16>, BackendError> {
        let mut out = Vec::with_capacity(regs.len());
        for &r in regs {
            out.push(self.convert_value(r, from, to)?);
        }
        Ok(out)
    }

    fn emit_store(&mut self, shape: &[Dim], dtype: DType, regs: &[u16], addr: &str, aligned: bool) -> Result<(), BackendError> {
        if matches!(dtype, DType::F16 | DType::BF16) && shape.is_empty() {
            let tmp = self.new_reg(DType::U16, Vec::new(), 1);
            _ = writeln!(self.body, "{}mov.b16 %r{tmp}, %r{};", self.indent, regs[0]);
            _ = writeln!(self.body, "{}st.global.b16 [{addr}], %r{tmp};", self.indent);
            self.release_reg(tmp);
        } else {
            self.emit_store_space(shape, dtype, regs, "global", addr, aligned)?;
        }
        Ok(())
    }

    /// Emit a store of the operand's registers (in component order) to
    /// `[addr]`. `space` is one of "global", "shared", "local".
    fn emit_store_space(
        &mut self,
        shape: &[Dim],
        dtype: DType,
        regs: &[u16],
        space: &str,
        addr: &str,
        aligned: bool,
    ) -> Result<(), BackendError> {
        let list = |regs: &[u16]| regs.iter().map(|r| format!("%r{r}")).collect::<Vec<_>>().join(", ");
        match shape {
            [] if dtype == DType::Bool => {
                let gstu = self.new_reg(DType::U32, Vec::new(), 1);
                _ = writeln!(self.body, "{}selp.u32 %r{gstu}, 1, 0, %r{};", self.indent, regs[0]);
                _ = writeln!(self.body, "{}st.{}.u8 [{addr}], %r{gstu};", self.indent, space);
                self.release_reg(gstu);
            }
            [] => {
                _ = writeln!(self.body, "{}st.{}.{} [{addr}], %r{};", self.indent, space, dtype.mem_ptx(), regs[0]);
            }
            [n] if dtype == DType::Bool => {
                let n = usize::try_from(*n).expect("vector width");
                for i in 0..n {
                    let off = i;
                    let a = if off == 0 { addr.to_string() } else { format!("{addr}+{off}") };
                    let r = if regs.len() == 1 { regs[0] } else { regs[i] };
                    let gstu = self.new_reg(DType::U32, Vec::new(), 1);
                    _ = writeln!(self.body, "{}selp.u32 %r{gstu}, 1, 0, %r{r};", self.indent);
                    _ = writeln!(self.body, "{}st.{}.u8 [{a}], %r{gstu};", self.indent, space);
                    self.release_reg(gstu);
                }
            }
            // A vector of f32 (or any non-f16 element): one `v<n>` store of
            // the operand's registers, in component order — a `Stack` of
            // accumulator slots is exactly this. A value with a single
            // component broadcasts into every lane. v2/v4 require natural
            // alignment; unaligned accesses fall through to scalar stores.
            [n] if aligned && dtype != DType::F16 && dtype != DType::BF16 && (*n == 2 || *n == 4) => {
                let v = usize::try_from(*n).expect("vector width");
                let regs: Vec<u16> = if regs.len() == 1 { vec![regs[0]; v] } else { regs.to_vec() };
                let op = format!("st.{}.v{v}.{}", space, dtype.mem_ptx());
                _ = writeln!(self.body, "{}{op} [{addr}], {{{list}}};", self.indent, list = list(&regs));
            }
            // A vector of f16 pairs: pack the 16-bit slots into 32-bit words.
            [n] if aligned && matches!(dtype, DType::F16 | DType::BF16) && *n % 2 == 0 && *n <= 8 => {
                let words = usize::try_from(n / 2).expect("pack word count");
                let t = self.new_reg(DType::U32, vec![Dim::from(words as i64)], words as u32);
                for w in 0..words {
                    // A one-component value broadcasts into every lane.
                    let (lo, hi) = if regs.len() == 1 {
                        (regs[0], regs[0])
                    } else {
                        (regs[2 * w], regs[2 * w + 1])
                    };
                    _ = writeln!(self.body, "{}mov.b32 %r{}, {{%r{lo}, %r{hi}}};", self.indent, t + w as u16);
                }
                match words {
                    1 => _ = writeln!(self.body, "{}st.{}.b32 [{addr}], %r{t};", self.indent, space),
                    2 => _ = writeln!(self.body, "{}st.{}.v2.b32 [{addr}], {{%r{t}, %r{}}};", self.indent, space, t + 1),
                    _ => {
                        _ = writeln!(
                            self.body,
                            "{}st.{}.v4.b32 [{addr}], {{%r{t}, %r{}, %r{}, %r{}}};",
                            self.indent,
                            space,
                            t + 1,
                            t + 2,
                            t + 3
                        )
                    }
                }
                self.release_reg(t);
            }
            [_] => {
                // PTX vectors hold at most four 32-bit elements, and the
                // register file has no address: a wider (or odd) access is a
                // run of scalar stores at ascending byte offsets. A value with
                // a single component broadcasts into every lane.
                let n = usize::try_from(shape[0]).expect("PTX: vector width");
                let elem = usize::from(dtype.bit_size() / 8);
                for i in 0..n {
                    let off = i * elem;
                    let a = if off == 0 { addr.to_string() } else { format!("{addr}+{off}") };
                    let r = if regs.len() == 1 { regs[0] } else { regs[i] };
                    if matches!(dtype, DType::F16 | DType::BF16) {
                        let tmp = self.new_reg(DType::U16, Vec::new(), 1);
                        _ = writeln!(self.body, "{}mov.b16 %r{tmp}, %r{r};", self.indent);
                        _ = writeln!(self.body, "{}st.{}.b16 [{a}], %r{tmp};", self.indent, space);
                        self.release_reg(tmp);
                    } else {
                        _ = writeln!(self.body, "{}st.{}.{} [{a}], %r{r};", self.indent, space, dtype.mem_ptx());
                    }
                }
            }
            [_, _] => todo!("PTX: tile store not implemented"),
            _ => todo!("PTX: rank-3+ store not implemented"),
        }
        Ok(())
    }
}

impl Kernel {
    /// Compile kernel to PTX assembly.
    #[allow(clippy::type_complexity)] // complex return type inherent to PTX backend API
    pub(crate) fn generate_ptx(&self, name: &str) -> Result<(Vec<u8>, Vec<Dim>), BackendError> {
        // Reject group lengths that are constant and exceed the device grid limits.
        gws_from_kernel(self, &self.dev_info().max_global_work_dims)?;
        let mut comp = Compiler {
            var_map: Map::default(),
            aliases: Set::default(),
            loops: Vec::new(),
            if_labels: Vec::new(),
            scope_is_bool: Vec::new(),
            header: String::new(),
            body: String::new(),
            indent: "  ".to_string(),
            registers: Vec::new(),
            phys_regs: 0,
            loop_level: 0,
            scopes: Map::default(),
        };

        let mut lws = vec![1; 3];
        let mut op_id = self.head;
        let mut steps_op_id = 0usize;
        while !op_id.is_null() {
            steps_op_id += 1;
            if steps_op_id > crate::kernel::MAX_OPS as usize {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: "generate_ptx: kernel exceeds the op render limit".into(),
                });
            }
            if let Op::Range { axis, kind: scope } = self.ops[op_id].op {
                match scope {
                    RangeKind::Group(_) => {}
                    RangeKind::Local(len) => lws[axis as usize] = Dim::from(len),
                }
            }
            op_id = self.next_op(op_id);
        }
        if lws.iter().product::<Dim>() > self.dev_info().max_local_threads as Dim {
            return Err(BackendError { status: ErrorStatus::KernelCompilation, context: "Invalid local work size.".into() });
        }
        let cc = self.dev_info().cc;
        // bf16 is its own 16-bit type with its own instructions: `cvt` and
        // `min`/`max`/`neg`/`abs` from sm_80, `add`/`sub`/`mul` from sm_90
        // (Ampere has bf16 tensor cores, not scalar bf16 arithmetic). Nothing
        // is emulated here: a kernel that needs an instruction the target does
        // not have is rejected, so any emulation is the caller's.
        let bf16_cvt = cc[0] >= 8;
        let bf16_arith = cc[0] >= 9;
        _ = writeln!(comp.header, ".version {0}.{1}\n.target sm_{0}{1}\n.address_size 64\n.visible .entry {name}(", cc[0], cc[1]);
        let mut op_id = self.head;
        let mut steps_op_id = 0usize;
        while !op_id.is_null() {
            steps_op_id += 1;
            if steps_op_id > crate::kernel::MAX_OPS as usize {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: "generate_ptx: kernel exceeds the op render limit".into(),
                });
            }
            // Kernel arguments are Op::Param defines, flat head order —
            // the same order the backend passes `args` at launch.
            if let Op::Param { kind, .. } = self.ops[op_id].op {
                match kind {
                    ParamKind::Variable => {
                        // A variable is a device-resident scalar slot; the
                        // kernel param is the slot's device pointer.
                        writeln!(comp.header, "{}.param .u64 g{op_id},", comp.indent).unwrap();
                    }
                    ParamKind::Global | ParamKind::GlobalMut => {
                        writeln!(comp.header, "{}.param .u64 g{op_id},", comp.indent).unwrap();
                    }
                }
            }
            op_id = self.next_op(op_id);
        }
        comp.header.pop();
        comp.header.pop();
        // The block size is part of the entry's declaration: `ptxas` sizes the
        // register file for the threads the kernel is actually launched with,
        // instead of the 1024-thread default that always leaves 255 registers
        // (a 512-thread block cannot launch on that).
        _ = writeln!(comp.header, "\n) .maxntid {}, {}, {} {{", lws[0], lws[1], lws[2]);

        let mut loop_id_label_map: Map<u8, u32> = Map::default();
        let mut label = 0;

        let (dtypes, rcs) = self.compute_dtypes_and_rcs();
        let mut loop_id: u8 = 0;
        let mut op_id = self.head;
        let mut steps_op_id = 0usize;
        while !op_id.is_null() {
            steps_op_id += 1;
            if steps_op_id > crate::kernel::MAX_OPS as usize {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: "generate_ptx: kernel exceeds the op render limit".into(),
                });
            }
            match self.ops[op_id].op {
                Op::Param { kind, .. } => match kind {
                    ParamKind::Variable => {
                        // Runtime scalar (IDX_T dims etc.): load the device
                        // slot pointer, then the typed scalar from global memory.
                        let dtype = dtypes[&op_id].0;
                        let rc = rcs.get(&op_id).copied().unwrap_or(0);
                        let reg = comp.new_var(op_id, dtype, Vec::new(), rc);
                        let ptr = comp.new_reg(DType::U64, Vec::new(), 1);
                        _ = writeln!(comp.body, "{}ld.param.u64 %r{ptr}, [g{op_id}];", comp.indent);
                        comp.emit_load(&[], dtype, reg, "global", &format!("%r{ptr}"), true)?;
                        comp.release_reg(ptr);
                    }
                    ParamKind::Global | ParamKind::GlobalMut => {
                        _ = writeln!(comp.body, "{}ld.param.u64 %p{op_id}, [g{op_id}];", comp.indent)
                    }
                },
                Op::Storage { dtype, scope, len, .. } => {
                    comp.scopes.insert(op_id, scope);
                    match scope {
                        MemScope::Local => {
                            // 16-byte alignment so vectorized (v4) accesses are legal.
                            // A shared buffer of f16/bf16 is an array of 16-bit
                            // words; `.bf16` does not exist below sm_80.
                            let elem = if dtype == DType::BF16 { "b16" } else { dtype.ptx() };
                            _ = writeln!(comp.body, "{}.shared .align 16 .{elem} __ld{op_id}[{len}];", comp.indent);
                        }
                        MemScope::Register => {
                            // A register-scope storage is a register file, not
                            // memory: reserve `len` registers and index them
                            // statically (the CUDA backend gets this from the
                            // C compiler promoting `T p[len]`). A `.local`
                            // array would put every accumulator access through
                            // local memory.
                            _ = comp.new_var(op_id, dtype, vec![len], u32::MAX);
                        }
                        MemScope::Circular | MemScope::Global => {
                            unreachable!("ptx only supports local or register storage")
                        }
                    }
                }
                Op::Range { axis, kind: scope, .. } => {
                    let rc = rcs.get(&op_id).copied().unwrap_or(0);
                    let reg = comp.new_var(op_id, IDX_T, Vec::new(), rc);
                    let axis_letter = ["x", "y", "z"][axis as usize];
                    // Special registers are 32-bit: read into a u32 temp,
                    // then convert to IDX_T.
                    let t = comp.new_reg(DType::U32, Vec::new(), 1);
                    let src = match scope {
                        RangeKind::Group(_) => "%ctaid",
                        RangeKind::Local(_) => "%tid",
                    };
                    match scope {
                        RangeKind::Group(_) | RangeKind::Local(_) => {
                            _ = writeln!(comp.body, "{}mov.u32 %r{t}, {src}.{};", comp.indent, axis_letter);
                        }
                    }
                    match IDX_T {
                        DType::U32 => _ = writeln!(comp.body, "{}mov.u32 %r{reg}, %r{t};", comp.indent),
                        DType::I64 => _ = writeln!(comp.body, "{}cvt.s64.u32 %r{reg}, %r{t};", comp.indent),
                        DType::U64 => _ = writeln!(comp.body, "{}cvt.u64.u32 %r{reg}, %r{t};", comp.indent),
                        _ => unreachable!("PTX: unexpected IDX_T {IDX_T:?}"),
                    }
                    comp.release_reg(t);
                }
                Op::Const(ref constant) => {
                    let reg = comp.new_var(op_id, constant.dtype(), Vec::new(), u32::MAX);
                    if constant.dtype() == DType::U8 || constant.dtype() == DType::I8 {
                        // No `mov.u8`: materialize the byte through a 16-bit
                        // register and narrow, which keeps the register a
                        // byte wide for the `ld/st.u8` it feeds.
                        let (t, outcvt) = if constant.dtype() == DType::I8 {
                            (DType::I16, "cvt.s8.s16")
                        } else {
                            (DType::U16, "cvt.u8.u16")
                        };
                        let tmp = comp.new_reg(t, Vec::new(), 1);
                        _ = writeln!(comp.body, "{}mov.{} %r{tmp}, {};", comp.indent, t.ptx(), constant.ptx());
                        _ = writeln!(comp.body, "{}{outcvt} %r{reg}, %r{tmp};", comp.indent);
                        comp.release_reg(tmp);
                    } else {
                        let ptx_dtype = if constant.dtype() == DType::F16 || constant.dtype() == DType::BF16 {
                            "b16"
                        } else {
                            constant.dtype().ptx()
                        };
                        _ = writeln!(comp.body, "{}mov.{ptx_dtype} %r{reg}, {};", comp.indent, constant.ptx());
                    }
                }
                Op::Load { src: buf, src_idx } => {
                    let access_shape = self.shape(op_id);
                    let dtype = dtypes[&buf].0;
                    match comp.get_scope(self, buf) {
                        MemScope::Circular => unreachable!(),
                        MemScope::Global => {
                            let byte_shift = (dtype.bit_size() / 8).ilog2();
                            let idx = comp.get_var_addr(src_idx);
                            let offset = comp.new_reg(DType::U64, Vec::new(), 1);
                            let reg = comp.new_var(op_id, dtype, access_shape.clone(), rcs[&op_id]);
                            // One address register per access: a shared
                            // `%address` scratch makes every load war-write it,
                            // so the address math of consecutive accesses cannot
                            // overlap (and ptxas must serialize them).
                            let address = comp.new_reg(DType::U64, Vec::new(), 1);
                            if IDX_T.bit_size() == 64 {
                                if offset != idx {
                                    _ = writeln!(comp.body, "{}mov.u64 %r{offset}, %r{idx};", comp.indent);
                                }
                            } else {
                                _ = writeln!(comp.body, "{}cvt.u64.u32 %r{offset}, %r{idx};", comp.indent);
                            }
                            _ = writeln!(comp.body, "{}shl.b64 %r{offset}, %r{offset}, {byte_shift};", comp.indent);
                            _ = writeln!(comp.body, "{}add.u64 %r{address}, %p{buf}, %r{offset};", comp.indent);
                            comp.release_reg(offset);
                            let addr = format!("%r{address}");
                            // A read-only parameter is never written by the
                            // kernel, so its loads may take the non-coherent
                            // path: `ld.global.nc` renders as
                            // `LDG.E...CONSTANT` (the read-only cache) and
                            // frees ptxas to hoist the load, which is what the
                            // reference's `LDG.E.LTC128B.128.CONSTANT.GPU` is.
                            // `.L2::128B` is the 128-byte L2 sector promotion
                            // that gives it the `.LTC128B` modifier: a hint
                            // only, so it changes no value, and the reads are
                            // streaming tiles whose neighbours are used next.
                            let space = match self.ops[buf].op {
                                Op::Param { kind: ParamKind::Global, .. } => "global.nc.L2::128B",
                                _ => "global",
                            };
                            let aligned = match access_shape.as_slice() {
                                [width] => index_aligned(self, src_idx, *width),
                                _ => true,
                            };
                            comp.emit_load(&access_shape, dtype, reg, space, &addr, aligned)?;
                            comp.release_reg(address);
                        }
                        MemScope::Local => {
                            let idx = comp.get_var_addr(src_idx);
                            let reg = comp.new_var(op_id, dtype, access_shape.clone(), rcs[&op_id]);
                            let byte_shift = (dtype.bit_size() / 8).ilog2();
                            // A shared variable's address is a 32-bit offset in
                            // the shared window, in a register of its own.
                            let address = comp.new_reg(DType::U32, Vec::new(), 1);
                            _ = writeln!(comp.body, "{}mov.u32 %r{address}, __ld{buf};", comp.indent);
                            let t = comp.new_reg(DType::U32, Vec::new(), 1);
                            if IDX_T.bit_size() == 64 {
                                _ = writeln!(comp.body, "{}cvt.u32.u64 %r{t}, %r{idx};", comp.indent);
                            } else {
                                _ = writeln!(comp.body, "{}mov.b32 %r{t}, %r{idx};", comp.indent);
                            }
                            _ = writeln!(comp.body, "{}shl.b32 %r{t}, %r{t}, {byte_shift};", comp.indent);
                            _ = writeln!(comp.body, "{}add.u32 %r{address}, %r{address}, %r{t};", comp.indent);
                            comp.release_reg(t);
                            let addr = format!("%r{address}");
                            let aligned = match access_shape.as_slice() {
                                [width] => index_aligned(self, src_idx, *width),
                                _ => true,
                            };
                            comp.emit_load(&access_shape, dtype, reg, "shared", &addr, aligned)?;
                            comp.release_reg(address);
                        }
                        MemScope::Register => {
                            // Static component of a register-scope storage: a
                            // register move, not a memory access. A register
                            // file has no runtime index — the IR unrolls the
                            // lane before codegen, so the slot is a constant.
                            let at = slot_base(self, src_idx);
                            let base = comp.var_map[&buf];
                            let reg = comp.new_var(op_id, dtype, access_shape.clone(), rcs[&op_id]);
                            let len = Compiler::slot_len(&access_shape);
                            for i in 0..len {
                                let dst = reg + i;
                                let src = base + at + i;
                                // A register moves as the type it was *declared*
                                // with (`reg_ptx`): `mov.b32` between `.f32`
                                // registers is an argument mismatch ptxas
                                // refuses, and `mov.b8` is not an instruction at
                                // all (a predicate moves as `mov.pred`).
                                _ = writeln!(comp.body, "{}mov.{} %r{dst}, %r{src};", comp.indent, dtype.reg_ptx());
                            }
                        }
                    }
                }
                Op::Store { dst: dst_buf, dst_idx, src: x } => {
                    // The access shape rides on the index: a store's value may
                    // be narrower (a broadcast) or an instruction result with
                    // no lane shape of its own.
                    let access_shape = self.shape(dst_idx);
                    // The buffer decides the element width: a graph can carry
                    // an f32 expression into an f16 output (the gradient of an
                    // f16 tensor picks up f32 constants), and the value is
                    // converted here, exactly like the C and CUDA renders, not
                    // reinterpreted at the wider stride.
                    let value_dtype = dtypes[&x].0;
                    let dtype = dtypes[&dst_buf].0;
                    let byte_shift = (dtype.bit_size() / 8).ilog2();
                    let offset = comp.new_reg(DType::U64, Vec::new(), 1);
                    match comp.get_scope(self, dst_buf) {
                        MemScope::Circular => unreachable!(),
                        MemScope::Global => {
                            // One address register per access: a shared
                            // `%address` scratch makes every store war-write it,
                            // so consecutive accesses cannot overlap their
                            // address math and ptxas must serialize them.
                            let address = comp.new_reg(DType::U64, Vec::new(), 1);
                            let idx = comp.get_var_addr(dst_idx);
                            let regs = comp.components_of(self, x, &dtypes)?;
                            let regs = comp.convert_store(&regs, value_dtype, dtype)?;
                            if IDX_T.bit_size() == 64 {
                                if offset != idx {
                                    _ = writeln!(comp.body, "{}mov.u64 %r{offset}, %r{idx};", comp.indent);
                                }
                            } else {
                                _ = writeln!(comp.body, "{}cvt.u64.u32 %r{offset}, %r{idx};", comp.indent);
                            }
                            if dtype != DType::Bool {
                                _ = writeln!(comp.body, "{}shl.b64 %r{offset}, %r{offset}, {byte_shift};", comp.indent);
                            }
                            _ = writeln!(comp.body, "{}add.u64 %r{address}, %p{dst_buf}, %r{offset};", comp.indent);
                            let addr = format!("%r{address}");
                            let aligned = match access_shape.as_slice() {
                                [width] => index_aligned(self, dst_idx, *width),
                                _ => true,
                            };
                            comp.emit_store(&access_shape, dtype, &regs, &addr, aligned)?;
                            comp.release_reg(address);
                        }
                        MemScope::Local => {
                            let idx = comp.get_var_addr(dst_idx);
                            let regs = comp.components_of(self, x, &dtypes)?;
                            let regs = comp.convert_store(&regs, value_dtype, dtype)?;
                            let byte_shift = (dtype.bit_size() / 8).ilog2();
                            // A shared variable's address is a 32-bit offset in
                            // the shared window, in a register of its own.
                            let address = comp.new_reg(DType::U32, Vec::new(), 1);
                            _ = writeln!(comp.body, "{}mov.u32 %r{address}, __ld{dst_buf};", comp.indent);
                            let t = comp.new_reg(DType::U32, Vec::new(), 1);
                            if IDX_T.bit_size() == 64 {
                                _ = writeln!(comp.body, "{}cvt.u32.u64 %r{t}, %r{idx};", comp.indent);
                            } else {
                                _ = writeln!(comp.body, "{}mov.b32 %r{t}, %r{idx};", comp.indent);
                            }
                            _ = writeln!(comp.body, "{}shl.b32 %r{t}, %r{t}, {byte_shift};", comp.indent);
                            _ = writeln!(comp.body, "{}add.u32 %r{address}, %r{address}, %r{t};", comp.indent);
                            comp.release_reg(t);
                            let addr = format!("%r{address}");
                            let aligned = match access_shape.as_slice() {
                                [width] => index_aligned(self, dst_idx, *width),
                                _ => true,
                            };
                            comp.emit_store_space(&access_shape, dtype, &regs, "shared", &addr, aligned)?;
                            comp.release_reg(address);
                        }
                        MemScope::Register => {
                            let at = slot_base(self, dst_idx);
                            let regs = comp.components_of(self, x, &dtypes)?;
                            let base = comp.var_map[&dst_buf];
                            for (i, &r) in regs.iter().enumerate() {
                                let dst = base + at + i as u16;
                                // A predicate register moves as `mov.pred`:
                                // `mov.b8` is not an instruction ptxas takes.
                                if dtype == DType::Bool {
                                    _ = writeln!(comp.body, "{}mov.pred %r{dst}, %r{r};", comp.indent);
                                } else {
                                    _ = writeln!(comp.body, "{}mov.b{} %r{dst}, %r{r};", comp.indent, dtype.bit_size());
                                }
                            }
                        }
                    }
                    comp.release_reg(offset);
                }
                Op::Cast { x, dtype } => {
                    let xdtype = dtypes[&x].0;
                    // An element-wise op over a register value of shape `[n]`
                    // is `n` independent scalar ops (see `Binary`): the value
                    // owns `n` consecutive registers and a scalar operand
                    // broadcasts into every component.
                    let shape = dtypes[&op_id].1.clone();
                    let n = Compiler::slot_len(&shape);
                    let xn = Compiler::slot_len(&dtypes[&x].1);
                    let xb = comp.get_var(x);
                    let base = comp.new_var(op_id, dtype, shape, rcs[&op_id]);
                    for component in 0..n {
                        let x = xb + if xn > 1 { component } else { 0 };
                        let reg = base + component;
                        // bf16 conversions are `cvt` instructions (sm_80+). There is
                        // no emulation: below sm_80 the kernel is rejected.
                        if (dtype == DType::BF16 || xdtype == DType::BF16) && dtype != xdtype {
                            if !bf16_cvt {
                                return Err(BackendError {
                                    status: ErrorStatus::KernelCompilation,
                                    context: format!("PTX: no bf16 conversion for sm_{}{} (cvt.bf16 needs sm_80)", cc[0], cc[1])
                                        .into(),
                                });
                            }
                            let f = comp.new_reg(DType::F32, Vec::new(), 1);
                            match xdtype {
                                DType::BF16 => _ = writeln!(comp.body, "{}cvt.f32.bf16 %r{f}, %r{x};", comp.indent),
                                DType::F16 => _ = writeln!(comp.body, "{}cvt.f32.f16 %r{f}, %r{x};", comp.indent),
                                DType::F32 => _ = writeln!(comp.body, "{}mov.f32 %r{f}, %r{x};", comp.indent),
                                DType::Bool => _ = writeln!(comp.body, "{}selp.f32 %r{f}, 1.0, 0.0, %r{x};", comp.indent),
                                _ => _ = writeln!(comp.body, "{}cvt.rn.f32.{} %r{f}, %r{x};", comp.indent, xdtype.ptx()),
                            }
                            match dtype {
                                DType::F32 => _ = writeln!(comp.body, "{}mov.f32 %r{reg}, %r{f};", comp.indent),
                                DType::F16 => _ = writeln!(comp.body, "{}cvt.rn.f16.f32 %r{reg}, %r{f};", comp.indent),
                                DType::BF16 => _ = writeln!(comp.body, "{}cvt.rn.bf16.f32 %r{reg}, %r{f};", comp.indent),
                                _ => _ = writeln!(comp.body, "{}cvt.rni.{}.f32 %r{reg}, %r{f};", comp.indent, dtype.ptx()),
                            }
                            comp.release_reg(f);
                            continue;
                        }
                        match (dtype, xdtype) {
                            (DType::Bool, _) => {
                                // bf16 has no `setp`: nonzero bits are a nonzero
                                // value (NaN included), which is what C yields.
                                let t = if xdtype == DType::BF16 { "u16" } else { xdtype.ptx() };
                                if dtype.is_float() {
                                    _ = writeln!(comp.body, "{}setp.ne.{} %r{reg}, %r{x}, 0.0;", comp.indent, t);
                                } else {
                                    _ = writeln!(comp.body, "{}setp.ne.{} %r{reg}, %r{x}, 0;", comp.indent, t);
                                }
                            }
                            (_, DType::Bool) => {
                                if dtype == DType::F64 || dtype == DType::F32 {
                                    _ = writeln!(comp.body, "{}selp.{} %r{reg}, 1.0, 0.0, %r{x};", comp.indent, dtype.ptx());
                                } else if dtype == DType::F16 {
                                    _ = writeln!(comp.body, "{}selp.b16 %r{reg}, 0x3C00, 0, %r{x};", comp.indent);
                                } else if dtype == DType::BF16 {
                                    _ = writeln!(comp.body, "{}selp.b16 %r{reg}, 0x3F80, 0, %r{x};", comp.indent);
                                } else if dtype == DType::U8 || dtype == DType::I8 {
                                    // `selp.u8` does not exist: pick in 32 bits and
                                    // truncate into the byte register.
                                    let (wide, outcvt) = if dtype == DType::I8 {
                                        (DType::I32, "cvt.s8.s32")
                                    } else {
                                        (DType::U32, "cvt.u8.u32")
                                    };
                                    let t = comp.new_reg(wide, Vec::new(), 1);
                                    _ = writeln!(comp.body, "{}selp.{} %r{t}, 1, 0, %r{x};", comp.indent, wide.ptx());
                                    _ = writeln!(comp.body, "{}{outcvt} %r{reg}, %r{t};", comp.indent);
                                    comp.release_reg(t);
                                } else {
                                    _ = writeln!(comp.body, "{}selp.{} %r{reg}, 1, 0, %r{x};", comp.indent, dtype.ptx());
                                }
                            }
                            (DType::I32, DType::F32) => {
                                _ = writeln!(
                                    comp.body,
                                    "{}cvt.rni.{}.{} %r{reg}, %r{x};",
                                    comp.indent,
                                    dtype.ptx(),
                                    xdtype.ptx()
                                );
                            }
                            _ if dtype == xdtype => {
                                if reg != x {
                                    _ = writeln!(comp.body, "{}mov.{} %r{reg}, %r{x};", comp.indent, dtype.reg_ptx());
                                }
                            }
                            (_, _) if xdtype.is_float() && dtype.is_float() && dtype.bit_size() > xdtype.bit_size() => {
                                _ = writeln!(comp.body, "{}cvt.{}.{} %r{reg}, %r{x};", comp.indent, dtype.ptx(), xdtype.ptx());
                            }
                            (_, _) if xdtype.is_float() && !dtype.is_float() => {
                                _ = writeln!(
                                    comp.body,
                                    "{}cvt.rni.{}.{} %r{reg}, %r{x};",
                                    comp.indent,
                                    dtype.ptx(),
                                    xdtype.ptx()
                                );
                            }
                            (_, _) if !xdtype.is_float() && dtype.is_float() => {
                                _ = writeln!(comp.body, "{}cvt.rn.{}.{} %r{reg}, %r{x};", comp.indent, dtype.ptx(), xdtype.ptx());
                            }
                            (_, _) if xdtype.is_float() && dtype.is_float() => {
                                _ = writeln!(comp.body, "{}cvt.rn.{}.{} %r{reg}, %r{x};", comp.indent, dtype.ptx(), xdtype.ptx());
                            }
                            (_, _) => {
                                _ = writeln!(comp.body, "{}cvt.{}.{} %r{reg}, %r{x};", comp.indent, dtype.ptx(), xdtype.ptx());
                            }
                        }
                    }
                }
                Op::Bitcast { x, dtype } => {
                    // Equal bit widths (asserted upstream): a raw bit move.
                    let xdtype = dtypes[&x].0;
                    // Per component, as `Binary`.
                    let shape = dtypes[&op_id].1.clone();
                    let n = Compiler::slot_len(&shape);
                    let xn = Compiler::slot_len(&dtypes[&x].1);
                    let xb = comp.get_var(x);
                    let base = comp.new_var(op_id, dtype, shape, rcs[&op_id]);
                    for component in 0..n {
                        let x = xb + if xn > 1 { component } else { 0 };
                        let reg = base + component;
                        if (dtype == DType::U8 || dtype == DType::I8) && (xdtype == DType::U8 || xdtype == DType::I8) {
                            // `mov.b8` does not exist; widen through s32 and take
                            // the low byte back, which preserves the two's-
                            // complement bits.
                            let t = comp.new_reg(DType::I32, Vec::new(), 1);
                            let incvt = if xdtype == DType::I8 { "cvt.s32.s8" } else { "cvt.s32.u8" };
                            let outcvt = if dtype == DType::I8 { "cvt.s8.s32" } else { "cvt.u8.s32" };
                            _ = writeln!(comp.body, "{}{incvt} %r{t}, %r{x};", comp.indent);
                            _ = writeln!(comp.body, "{}{outcvt} %r{reg}, %r{t};", comp.indent);
                            comp.release_reg(t);
                        } else {
                            _ = writeln!(comp.body, "{}mov.b{} %r{reg}, %r{x};", comp.indent, dtype.bit_size());
                        }
                    }
                }
                Op::Unary { x, uop } => {
                    let dtype = dtypes[&x].0;
                    // An element-wise op over a register value of shape `[n]`
                    // is `n` independent scalar ops (see `Binary`).
                    let shape = dtypes[&op_id].1.clone();
                    let n = Compiler::slot_len(&shape);
                    let xn = Compiler::slot_len(&dtypes[&x].1);
                    let xb = comp.get_var(x);
                    let base = comp.new_var(op_id, dtype, shape, rcs[&op_id]);
                    let widen = match uop {
                        UOp::Not | UOp::BitNot => false,
                        UOp::Log2 | UOp::Sqrt | UOp::Rsqrt | UOp::Reciprocal | UOp::Sin | UOp::Cos if dtype == DType::F16 => true,
                        _ => false,
                    };
                    for component in 0..n {
                        let x = xb + if xn > 1 { component } else { 0 };
                        let reg = base + component;
                        // sm_75 has no f16 `sqrt`/`rsqrt`/`lg2`/`rcp`/`sin`/`cos`:
                        // those run in f32 and the result narrows back. bf16 is
                        // never emulated: `neg`/`abs` need their own instruction
                        // (sm_80), everything else has none at any target.
                        if dtype == DType::BF16 && !matches!(uop, UOp::Not | UOp::BitNot) {
                            let native = match uop {
                                UOp::Neg | UOp::Abs => bf16_cvt,
                                UOp::RoundNEven => cc[0] >= 9,
                                _ => false,
                            };
                            if !native {
                                return Err(BackendError {
                                    status: ErrorStatus::KernelCompilation,
                                    context: format!("PTX: no bf16 {uop:?} instruction for sm_{}{}", cc[0], cc[1]).into(),
                                });
                            }
                        }
                        if widen {
                            let f = comp.new_reg(DType::F32, Vec::new(), 1);
                            _ = writeln!(comp.body, "{}cvt.f32.f16 %r{f}, %r{x};", comp.indent);
                            match uop {
                                UOp::Floor => _ = writeln!(comp.body, "{}cvt.rmi.f32.f32 %r{f}, %r{f};", comp.indent),
                                UOp::Trunc => _ = writeln!(comp.body, "{}cvt.rzi.f32.f32 %r{f}, %r{f};", comp.indent),
                                UOp::RoundNEven => _ = writeln!(comp.body, "{}cvt.rni.f32.f32 %r{f}, %r{f};", comp.indent),
                                _ => {
                                    _ = writeln!(
                                        comp.body,
                                        "{}{}.f32 %r{f}, %r{f};",
                                        comp.indent,
                                        comp.uop_to_ptx(uop, DType::F32)?
                                    )
                                }
                            }
                            _ = writeln!(comp.body, "{}cvt.rn.f16.f32 %r{reg}, %r{f};", comp.indent);
                            comp.release_reg(f);
                            continue;
                        }
                        match uop {
                            UOp::Floor => {
                                _ = writeln!(comp.body, "{}cvt.rmi.{t}.{t} %r{reg}, %r{x};", comp.indent, t = dtype.ptx())
                            }
                            UOp::Trunc => {
                                _ = writeln!(comp.body, "{}cvt.rzi.{t}.{t} %r{reg}, %r{x};", comp.indent, t = dtype.ptx())
                            }
                            UOp::RoundNEven => {
                                _ = writeln!(comp.body, "{}cvt.rni.{t}.{t} %r{reg}, %r{x};", comp.indent, t = dtype.ptx())
                            }
                            UOp::Not if dtype == DType::Bool => {
                                _ = writeln!(comp.body, "{}not.pred %r{reg}, %r{x};", comp.indent);
                            }
                            UOp::Not => {
                                // Logical not yields 0/1 in the input dtype (C
                                // `!x` semantics). PTX `not` is bitwise-only and
                                // `cnot` writes int bits (0x1 = 1.4e-45 as f32,
                                // not 1.0), so: compare-then-select. The b16
                                // path compares bits (-0.0 reads nonzero);
                                // float paths compare by value.
                                let pred = comp.new_reg(DType::Bool, Vec::new(), 1);
                                let (t, one, zero) = match dtype {
                                    DType::F32 => ("f32", "0f3F800000", "0f00000000"),
                                    DType::F64 => ("f64", "0d3FF0000000000000", "0d0000000000000000"),
                                    DType::F16 => ("u16", "0x3C00", "0x0"),
                                    DType::BF16 => ("u16", "0x3F80", "0x0"),
                                    DType::U32 | DType::I32 => ("b32", "1", "0"),
                                    _ => {
                                        return Err(BackendError {
                                            status: ErrorStatus::KernelCompilation,
                                            context: format!("PTX: logical not unsupported for {dtype:?}").into(),
                                        });
                                    }
                                };
                                _ = writeln!(comp.body, "{indent}setp.eq.{t} %r{pred}, %r{x}, {zero};", indent = comp.indent);
                                _ = writeln!(
                                    comp.body,
                                    "{indent}selp.{t} %r{reg}, {one}, {zero}, %r{pred};",
                                    indent = comp.indent
                                );
                                comp.release_reg(pred);
                            }
                            UOp::BitNot => {
                                // PTX `not` exists only as .b16/.b32/.b64 and the
                                // datum must already live in a b-typed register.
                                // No float form exists: loud error, never a
                                // wrong op.
                                let t = match dtype {
                                    DType::U32 | DType::I32 => "b32",
                                    DType::U64 | DType::I64 => "b64",
                                    DType::U16 | DType::I16 | DType::F16 | DType::BF16 => "b16",
                                    _ => {
                                        return Err(BackendError {
                                            status: ErrorStatus::KernelCompilation,
                                            context: format!("PTX: bitwise not unsupported for {dtype:?}").into(),
                                        });
                                    }
                                };
                                _ = writeln!(comp.body, "{}not.{t} %r{reg}, %r{x};", comp.indent);
                            }
                            _ => {
                                _ = writeln!(
                                    comp.body,
                                    "{}{}.{} %r{reg}, %r{x};",
                                    comp.indent,
                                    comp.uop_to_ptx(uop, dtype)?,
                                    dtype.ptx()
                                )
                            }
                        }
                    }
                }
                Op::Binary { x, y, bop } => {
                    let dtype = dtypes[&op_id].0;
                    // An element-wise op over a register value of shape `[n]`
                    // is `n` independent scalar ops: the value owns `n`
                    // consecutive registers (`new_var`), and a scalar operand
                    // broadcasts into every component.
                    let shape = dtypes[&op_id].1.clone();
                    let n = Compiler::slot_len(&shape);
                    let xn = Compiler::slot_len(&dtypes[&x].1);
                    let yn = Compiler::slot_len(&dtypes[&y].1);
                    // A constant operand is written as the literal, not a
                    // register: ptxas folds `x / 8192` and `x % 8192` into a
                    // shift and a mask only when it sees the value, and a
                    // register divisor makes it call the 64-bit integer
                    // division helper instead (which spills the kernel).
                    // f16/bf16 immediates are not accepted by `setp` below
                    // sm_80, so those stay in the register the `Const` op owns.
                    let imm = |kernel: &Kernel, o: OpId| match kernel.ops[o].op {
                        Op::Const(ref c) if !matches!(c.dtype(), DType::F16 | DType::BF16) => Some(c.ptx()),
                        _ => None,
                    };
                    // One read per operand: the components are the run its
                    // register owns, not separate reads.
                    let xr = if imm(self, x).is_some() { None } else { Some(comp.get_var(x)) };
                    let yr = if imm(self, y).is_some() { None } else { Some(comp.get_var(y)) };
                    // A lane is the vector `[0, 1, .., len-1]`: its component
                    // is the lane number, which is what the C renderer writes
                    // into `.s0..` too. Its one register stays 0 for the
                    // addresses that read it as a width.
                    let xu = matches!(self.at(x), Op::Dim { .. });
                    let yu = matches!(self.at(y), Op::Dim { .. });
                    let base = comp.new_var(op_id, dtype, shape, rcs[&op_id]);
                    for component in 0..n {
                        let xs = match imm(self, x) {
                            Some(lit) => lit,
                            None if xu => format!("{component}"),
                            None => format!("%r{}", xr.expect("PTX: binary operand read") + if xn > 1 { component } else { 0 }),
                        };
                        let ys = match imm(self, y) {
                            Some(lit) => lit,
                            None if yu => format!("{component}"),
                            None => format!("%r{}", yr.expect("PTX: binary operand read") + if yn > 1 { component } else { 0 }),
                        };
                        let reg = base + component;
                        // `setp` has no predicate form: compare the two predicates
                        // as 0/1 words and write the predicate. `and`/`or` do have
                        // one, so only the comparisons take this path.
                        let predicate_compare = matches!(bop, BOp::Eq | BOp::NotEq | BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge);
                        if bop.returns_bool() && dtypes[&x].0 == DType::Bool && predicate_compare {
                            // `setp` has no predicate form: compare the two
                            // predicates as 0/1 words and write the predicate.
                            let t1 = comp.new_reg(DType::U32, Vec::new(), 1);
                            let t2 = comp.new_reg(DType::U32, Vec::new(), 1);
                            _ = writeln!(comp.body, "{}selp.u32 %r{t1}, 1, 0, {xs};", comp.indent);
                            _ = writeln!(comp.body, "{}selp.u32 %r{t2}, 1, 0, {ys};", comp.indent);
                            _ = writeln!(
                                comp.body,
                                "{}{}.u32 %r{reg}, %r{t1}, %r{t2};",
                                comp.indent,
                                comp.bop_to_ptx(bop, dtype)
                            );
                            comp.release_reg(t1);
                            comp.release_reg(t2);
                            continue;
                        }
                        let xdtype = dtypes[&x].0;
                        // bf16 has its own instructions, and only some of them: a
                        // target that lacks the one this op needs rejects the
                        // kernel (nothing is emulated here).
                        if xdtype == DType::BF16 {
                            let native = match bop {
                                BOp::Add | BOp::Sub | BOp::Mul => bf16_arith,
                                BOp::Max => bf16_cvt,
                                BOp::And | BOp::Or | BOp::BitAnd | BOp::BitOr | BOp::BitXor => true,
                                _ => false,
                            };
                            if !native {
                                return Err(BackendError {
                                    status: ErrorStatus::KernelCompilation,
                                    context: format!("PTX: no bf16 {bop:?} instruction for sm_{}{}", cc[0], cc[1]).into(),
                                });
                            }
                        }
                        let bitwise = matches!(
                            bop,
                            BOp::BitShiftLeft | BOp::BitShiftRight | BOp::BitAnd | BOp::BitOr | BOp::BitXor | BOp::And | BOp::Or
                        );
                        // PTX has no 8-bit `mov`, logic, arithmetic or shift
                        // (only `ld/st/cvt` take `.u8`), and its `shl/shr` stop at
                        // `.b32`: those run in 32 bits, truncated back afterwards.
                        // The value itself stays a byte/half in its own register so
                        // `ld/st.u8` remains a byte access.
                        let shift = matches!(bop, BOp::BitShiftLeft | BOp::BitShiftRight);
                        // PTX takes the shift count as a 32-bit value whatever the
                        // operand width, so a 64-bit count is narrowed first.
                        let ys = if shift && dtypes[&y].0.bit_size() == 64 && imm(self, y).is_none() {
                            let t = comp.new_reg(DType::U32, Vec::new(), 1);
                            _ = writeln!(comp.body, "{}cvt.u32.u64 %r{t}, {ys};", comp.indent);
                            format!("%r{t}")
                        } else {
                            ys
                        };
                        let byte = xdtype == DType::U8 || xdtype == DType::I8;
                        let shift16 = shift && (xdtype == DType::U16 || xdtype == DType::I16);
                        if byte || shift16 {
                            let signed = xdtype == DType::I8 || xdtype == DType::I16;
                            let wide = if signed { DType::I32 } else { DType::U32 };
                            let (cvt_in, cvt_out) = if xdtype == DType::I8 {
                                ("cvt.s32.s8", "cvt.s8.s32")
                            } else if xdtype == DType::U8 {
                                ("cvt.u32.u8", "cvt.u8.u32")
                            } else if xdtype == DType::I16 {
                                ("cvt.s32.s16", "cvt.s16.s32")
                            } else {
                                ("cvt.u32.u16", "cvt.u16.u32")
                            };
                            let ta = comp.new_reg(wide, Vec::new(), 1);
                            if let Some(lit) = imm(self, x) {
                                _ = writeln!(comp.body, "{}mov.{} %r{ta}, {lit};", comp.indent, wide.ptx());
                            } else {
                                _ = writeln!(comp.body, "{}{cvt_in} %r{ta}, {xs};", comp.indent);
                            }
                            // The shift amount has its own dtype (often a u16
                            // constant), so it widens by what it is, not by what
                            // the left operand is.
                            let yt = dtypes[&y].0;
                            let ycvt = match yt {
                                DType::U8 => "cvt.u32.u8",
                                DType::I8 => "cvt.s32.s8",
                                DType::U16 => "cvt.u32.u16",
                                DType::I16 => "cvt.s32.s16",
                                DType::U64 => "cvt.u32.u64",
                                DType::I64 => "cvt.s32.s64",
                                _ => "",
                            };
                            let tb = comp.new_reg(wide, Vec::new(), 1);
                            if let Some(lit) = imm(self, y) {
                                _ = writeln!(comp.body, "{}mov.{} %r{tb}, {lit};", comp.indent, wide.ptx());
                            } else if ycvt.is_empty() {
                                _ = writeln!(comp.body, "{}mov.b32 %r{tb}, {ys};", comp.indent);
                            } else {
                                _ = writeln!(comp.body, "{}{ycvt} %r{tb}, {ys};", comp.indent);
                            }
                            let suffix = match bop {
                                // A signed right shift is arithmetic.
                                BOp::BitShiftRight if signed => "s32",
                                _ if bitwise => "b32",
                                _ => wide.ptx(),
                            };
                            if bop.returns_bool() {
                                _ = writeln!(
                                    comp.body,
                                    "{}{}.{suffix} %r{reg}, %r{ta}, %r{tb};",
                                    comp.indent,
                                    comp.bop_to_ptx(bop, wide)
                                );
                            } else {
                                let f = comp.new_reg(wide, Vec::new(), 1);
                                _ = writeln!(
                                    comp.body,
                                    "{}{}.{suffix} %r{f}, %r{ta}, %r{tb};",
                                    comp.indent,
                                    comp.bop_to_ptx(bop, wide)
                                );
                                _ = writeln!(comp.body, "{}{cvt_out} %r{reg}, %r{f};", comp.indent);
                                comp.release_reg(f);
                            }
                            comp.release_reg(ta);
                            comp.release_reg(tb);
                            continue;
                        }
                        // sm_75 has no f16 `div`/`max`: those run in f32 and narrow
                        // back. bf16 is never widened here — its own instructions
                        // are used, and a target without them rejects the kernel.
                        let widen = !bitwise && xdtype == DType::F16 && matches!(bop, BOp::Div | BOp::Max);
                        if widen {
                            let fa = comp.new_reg(DType::F32, Vec::new(), 1);
                            let fb = comp.new_reg(DType::F32, Vec::new(), 1);
                            for (dst, s, o) in [(fa, &xs, x), (fb, &ys, y)] {
                                if let Some(lit) = imm(self, o) {
                                    let t = comp.new_reg(DType::U16, Vec::new(), 1);
                                    _ = writeln!(comp.body, "{}mov.u16 %r{t}, {lit};", comp.indent);
                                    _ = writeln!(comp.body, "{}cvt.f32.f16 %r{dst}, %r{t};", comp.indent);
                                    comp.release_reg(t);
                                } else {
                                    _ = writeln!(comp.body, "{}cvt.f32.f16 %r{dst}, {s};", comp.indent);
                                }
                            }
                            let f = comp.new_reg(DType::F32, Vec::new(), 1);
                            _ = writeln!(
                                comp.body,
                                "{}{}.f32 %r{f}, %r{fa}, %r{fb};",
                                comp.indent,
                                comp.bop_to_ptx(bop, DType::F32)
                            );
                            _ = writeln!(comp.body, "{}cvt.rn.f16.f32 %r{reg}, %r{f};", comp.indent);
                            comp.release_reg(f);
                            comp.release_reg(fa);
                            comp.release_reg(fb);
                            continue;
                        }
                        let type_ext = match bop {
                            // Shifts are not bit-size instructions: `shr` takes
                            // `.s32`/`.u32`/`.s64`/`.u64` (a `.b32` shift fills with
                            // zeros, so `-8 >> 2` comes out huge), while `shl` only
                            // takes the bit-size types.
                            BOp::BitShiftLeft => match dtypes[&x].0 {
                                DType::Bool => "pred",
                                dt => match dt.bit_size() {
                                    16 | 32 => "b32",
                                    64 => "b64",
                                    n => {
                                        return Err(BackendError {
                                            status: ErrorStatus::KernelCompilation,
                                            context: format!("PTX: unsupported shift bit size {n}").into(),
                                        });
                                    }
                                },
                            },
                            BOp::BitShiftRight => match dtypes[&x].0 {
                                DType::Bool => "pred",
                                dt => {
                                    let signed = matches!(dt, DType::I8 | DType::I16 | DType::I32 | DType::I64);
                                    match (signed, dt.bit_size()) {
                                        (true, 16 | 32) => "s32",
                                        (true, 64) => "s64",
                                        (false, 16 | 32) => "u32",
                                        (false, 64) => "u64",
                                        (_, n) => {
                                            return Err(BackendError {
                                                status: ErrorStatus::KernelCompilation,
                                                context: format!("PTX: unsupported shift bit size {n}").into(),
                                            });
                                        }
                                    }
                                }
                            },
                            // Bit-size instructions: PTX has no signed or unsigned
                            // form for them, and `.s64`/`.u64` are rejected by
                            // ptxas. Booleans keep the predicate form.
                            BOp::BitAnd | BOp::BitOr | BOp::BitXor | BOp::And | BOp::Or => match dtypes[&x].0 {
                                DType::Bool => "pred",
                                dtype => match dtype.bit_size() {
                                    16 => "b16",
                                    32 => "b32",
                                    64 => "b64",
                                    n => {
                                        return Err(BackendError {
                                            status: ErrorStatus::KernelCompilation,
                                            context: format!("PTX: unsupported bitwise bit size {n}").into(),
                                        });
                                    }
                                },
                            },
                            _ => dtypes[&x].0.ptx(),
                        };
                        // The instruction is named by the operand dtype: a
                        // comparison's result is `bool`, and only the operand
                        // tells an f32 `setp.neu` from an integer `setp.ne`.
                        let op_dtype = dtypes[&x].0;
                        _ = writeln!(
                            comp.body,
                            "{}{}.{} %r{reg}, {xs}, {ys};",
                            comp.indent,
                            comp.bop_to_ptx(bop, op_dtype),
                            type_ext,
                        );
                    }
                }
                // Branchless select. Bit-size `selp` copies the winning arm's
                // bits, so ±inf on the dead side stays dead. (A predicated
                // mov-pair has the same semantics, but ptxas 12.4.131 -O3
                // miscompiles it for b16/f16 selects; -O0 is correct.)
                // Predicates have no `selp.pred`, so they keep the
                // predicated mov-pair.
                Op::Select { cond, if_true, if_false } => {
                    let dtype = dtypes[&op_id].0;
                    // Per component, as `Binary`: the condition, both arms and
                    // the result are `n` consecutive registers when they carry
                    // the shape, and a scalar one broadcasts.
                    let shape = dtypes[&op_id].1.clone();
                    let n = Compiler::slot_len(&shape);
                    let cn = Compiler::slot_len(&dtypes[&cond].1);
                    let tn = Compiler::slot_len(&dtypes[&if_true].1);
                    let fnn = Compiler::slot_len(&dtypes[&if_false].1);
                    let condb = comp.get_var(cond);
                    let tb = comp.get_var(if_true);
                    let fb = comp.get_var(if_false);
                    let base = comp.new_var(op_id, dtype, shape, rcs[&op_id]);
                    if dtype == DType::U8 || dtype == DType::I8 {
                        // No `mov.u8`: pick in 32 bits and truncate back.
                        let (wide, incvt, outcvt) = if dtype == DType::I8 {
                            (DType::I32, "cvt.s32.s8", "cvt.s8.s32")
                        } else {
                            (DType::U32, "cvt.u32.u8", "cvt.u8.u32")
                        };
                        for component in 0..n {
                            let cond = condb + if cn > 1 { component } else { 0 };
                            let t = tb + if tn > 1 { component } else { 0 };
                            let f = fb + if fnn > 1 { component } else { 0 };
                            let reg = base + component;
                            let wt = comp.new_reg(wide, Vec::new(), 1);
                            let wf = comp.new_reg(wide, Vec::new(), 1);
                            let w = comp.new_reg(wide, Vec::new(), 1);
                            _ = writeln!(comp.body, "{}{incvt} %r{wt}, %r{t};", comp.indent);
                            _ = writeln!(comp.body, "{}{incvt} %r{wf}, %r{f};", comp.indent);
                            _ = writeln!(comp.body, "{}selp.{} %r{w}, %r{wt}, %r{wf}, %r{cond};", comp.indent, wide.ptx());
                            _ = writeln!(comp.body, "{}{outcvt} %r{reg}, %r{w};", comp.indent);
                            comp.release_reg(wt);
                            comp.release_reg(wf);
                            comp.release_reg(w);
                        }
                    } else {
                        let sel_ty = match dtype {
                            DType::F16 | DType::BF16 | DType::U16 | DType::I16 => "b16",
                            DType::F32 | DType::U32 | DType::I32 => "b32",
                            DType::F64 | DType::U64 | DType::I64 => "b64",
                            DType::Bool => "pred",
                            DType::U8 | DType::I8 => unreachable!("8-bit select handled above"),
                            DType::F8E4M3 | DType::F8E5M2 => todo!("PTX: fp8 select not implemented"),
                        };
                        // The arms may carry a different dtype than the result
                        // (an f16 value selected against an f32 one). An arm
                        // whose last use is this op already has refcount 0, so
                        // `convert_value` could hand its physical slot out as
                        // the destination temp and clobber the value before
                        // the select reads it: pin both arms across both
                        // conversions.
                        let t_slot = comp.slot_of(tb);
                        let f_slot = comp.slot_of(fb);
                        // A constant or an unroll lane is owned for the whole
                        // kernel (`u32::MAX`, never freed): pinning it must not
                        // wrap the refcount.
                        comp.registers[t_slot].1 = comp.registers[t_slot].1.saturating_add(1);
                        comp.registers[f_slot].1 = comp.registers[f_slot].1.saturating_add(1);
                        for component in 0..n {
                            let cond = condb + if cn > 1 { component } else { 0 };
                            let t = tb + if tn > 1 { component } else { 0 };
                            let f = fb + if fnn > 1 { component } else { 0 };
                            let t = comp.convert_value(t, dtypes[&if_true].0, dtype)?;
                            let f = comp.convert_value(f, dtypes[&if_false].0, dtype)?;
                            let reg = base + component;
                            if sel_ty == "pred" {
                                _ = writeln!(comp.body, "{}@%r{cond} mov.pred %r{reg}, %r{t};", comp.indent);
                                _ = writeln!(comp.body, "{}@!%r{cond} mov.pred %r{reg}, %r{f};", comp.indent);
                            } else {
                                _ = writeln!(comp.body, "{}selp.{sel_ty} %r{reg}, %r{t}, %r{f}, %r{cond};", comp.indent);
                            }
                        }
                        comp.registers[t_slot].1 = comp.registers[t_slot].1.saturating_sub(1);
                        comp.registers[f_slot].1 = comp.registers[f_slot].1.saturating_sub(1);
                    }
                }
                Op::Loop { len } => {
                    comp.loop_level += 1;
                    // Boolean length = conditional (the old `If`); the
                    // length dtype comes from the global dtypes map.
                    if dtypes[&len].0 == DType::Bool {
                        let cond = comp.get_var(len);
                        let endif_label = label as u16;
                        label += 1;
                        comp.if_labels.push(endif_label);
                        comp.scope_is_bool.push(true);
                        _ = writeln!(comp.body, "{}@!%r{cond} bra ENDIF_{endif_label};", comp.indent);
                        comp.indent += "  ";
                        loop_id += 1;
                    } else {
                        let len = comp.get_var(len);
                        let loop_idx = comp.new_var(op_id, IDX_T, Vec::new(), rcs.get(&op_id).copied().unwrap_or(0) + 1);
                        let loop_pred = comp.new_reg(DType::Bool, Vec::new(), 2);
                        comp.loops.push((len, loop_pred, loop_idx));
                        comp.scope_is_bool.push(false);
                        _ = writeln!(comp.body, "{}mov.{} %r{loop_idx}, 0;", comp.indent, IDX_T.ptx());
                        _ = writeln!(comp.body, "{}LOOP_{label}:", comp.indent);
                        loop_id_label_map.insert(loop_id, label);
                        label += 1;
                        comp.indent += "  ";
                        loop_id += 1;
                    }
                }
                Op::EndLoop => {
                    loop_id -= 1;
                    if comp.scope_is_bool.pop() == Some(true) {
                        comp.indent.pop();
                        comp.indent.pop();
                        if let Some(endif_label) = comp.if_labels.pop() {
                            _ = writeln!(comp.body, "{}ENDIF_{endif_label}:", comp.indent);
                        }
                    } else if let Some((len, loop_pred, loop_idx)) = comp.loops.pop() {
                        _ = writeln!(comp.body, "{}add.{} %r{loop_idx}, %r{loop_idx}, 1;", comp.indent, IDX_T.ptx());
                        writeln!(comp.body, "{}setp.lt.{} %r{loop_pred}, %r{loop_idx}, %r{len};", comp.indent, IDX_T.ptx(),)
                            .unwrap();
                        _ = writeln!(comp.body, "{}@%r{loop_pred} bra LOOP_{};", comp.indent, loop_id_label_map[&loop_id]);
                        comp.indent.pop();
                        comp.indent.pop();
                    }
                    comp.loop_level -= 1;
                }
                Op::Barrier => {
                    _ = writeln!(comp.body, "{}bar.sync 1;", comp.indent);
                }
                // A kept lane is the vector width: the access covers its
                // lanes, so the address is the lane-0 base and the value's
                // shape (from `Op::Unroll` in the operand chain) is the access width.
                Op::Dim { len, .. } => {
                    // The lane vector `0..len`: element `i` is the constant
                    // `i`, and its base (element 0) is the lane-0 address
                    // marker. It is never released, so it must not be
                    // refcounted (like a constant).
                    let len = self
                        .resolve_const(len)
                        .and_then(Constant::as_dim)
                        .expect("PTX: Dim len must resolve to a constant");
                    let len = u16::try_from(len).expect("PTX: Dim len overflows u16");
                    let shape = vec![Dim::from(i64::from(len))];
                    let reg = comp.new_var(op_id, DType::I64, shape, u32::MAX);
                    for lane in 0..len {
                        _ = writeln!(comp.body, "{}mov.s64 %r{}, {lane};", comp.indent, reg + lane);
                    }
                }
                // A Stack is a pure register grouping (e.g. an mma operand
                // fragment): its components are already mapped registers and
                // consumers read them via `components_of`. Nothing to emit.
                Op::Stack { .. } => {}
                Op::Index { vec, idx } => {
                    // Component extract: the component *is* a register of the
                    // vector, so the extraction is a rename, not an
                    // instruction. Consumers then read the vector's own
                    // registers (`LDSM` output straight into `HMMA`, like the
                    // reference), instead of moving through a copy.
                    let (dtype, shape) = dtypes[&vec].clone();
                    debug_assert!(!shape.is_empty(), "PTX: Op::Index on a scalar");
                    let len = Compiler::slot_len(&shape);
                    debug_assert!(idx < len as usize, "PTX: Op::Index {idx} out of bounds for len {len}");
                    let _ = dtype;
                    let vb = comp.components_of(self, vec, &dtypes)?;
                    comp.var_map.insert(op_id, vb[idx]);
                    comp.aliases.insert(op_id);
                }
                // Integer 8x8x16: the Turing `mma.sync.aligned.m8n8k16` int8
                // instruction (sm_75 has this shape, not Ampere's
                // m16n8k16/m16n8k32). One lane holds four int8 elements of a
                // row (k ascending, lowest k in the lowest byte) as one
                // 32-bit word: A row-major 8x16, B col-major 16x8 (addressed
                // as the 8 x 16 `N x K` view), C 8x8 s32 in two words.
                //
                // The operand is either
                // - four int8 components (a `Stack` of the four k values the
                //   lane holds), packed into the word here with `prmt`, or
                // - one 32-bit component, which *is* the packed word — the
                //   form the staged int8 tile is read in (one `ld.shared.b32`
                //   of four consecutive k bytes), so no packing is emitted.
                Op::Wmma { dims, layout, dtype: MMADType::s8_s8_s32_s32, c, a, b } => {
                    if dims != MMADims::m8n8k16 || layout != MMALayout::row_col {
                        todo!("PTX: s8 wmma combo dims={dims:?} layout={layout:?} not implemented");
                    }
                    let a_comps = comp.components_of(self, a, &dtypes)?;
                    let b_comps = comp.components_of(self, b, &dtypes)?;
                    let c_comps = comp.components_of(self, c, &dtypes)?;
                    let a_word = Compiler::pack_s8_mma_operand(&mut comp, &a_comps);
                    let b_word = Compiler::pack_s8_mma_operand(&mut comp, &b_comps);
                    // A broadcast accumulator names one register for both
                    // words; the instruction reads two.
                    let (c0, c1) = match c_comps.as_slice() {
                        [c] => (*c, *c),
                        [c0, c1] => (*c0, *c1),
                        other => todo!("PTX: s8 mma C fragment must hold 1 or 2 words, got {}", other.len()),
                    };
                    let reg = comp.new_var(op_id, DType::I32, vec![2], rcs[&op_id]);
                    _ = writeln!(
                        comp.body,
                        "{}mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{%r{reg}, %r{}}}, {{%r{a_word}}}, {{%r{b_word}}}, {{%r{c0}, %r{c1}}};",
                        comp.indent,
                        reg + 1,
                    );
                    comp.release_reg(a_word);
                    comp.release_reg(b_word);
                }
                Op::Wmma { dims, layout, dtype, c, a, b } => {
                    // The m16n8k8 f16 paths (f32 and f16 accumulator) are
                    // implemented; other combos must be added with their
                    // correct operand packing.
                    if dims != MMADims::m16n8k8 || layout != MMALayout::row_col {
                        todo!("PTX: wmma combo dims={dims:?} layout={layout:?} not implemented");
                    }
                    if dtype != MMADType::f16_f16_f16_f32 && dtype != MMADType::f16_f16_f16_f16 {
                        todo!("PTX: wmma combo dtype={dtype:?} not implemented");
                    }
                    let f16_acc = dtype == MMADType::f16_f16_f16_f16;
                    // A scalar operand broadcasts into every slot: `a`, `b`
                    // and `c` are all allowed to be one value, so a
                    // single-component operand names its register once per slot
                    // the instruction reads. Any other width is a fragment that
                    // does not match the instruction.
                    let fragment = |mut comps: Vec<u16>, slots: usize| -> Vec<u16> {
                        if comps.len() == 1 {
                            comps.resize(slots, comps[0]);
                        }
                        comps
                    };
                    let a_comps = comp.components_of(self, a, &dtypes)?;
                    let b_comps = comp.components_of(self, b, &dtypes)?;
                    let c_comps = fragment(comp.components_of(self, c, &dtypes)?, 4);
                    // An operand is either its elements (f16 values that have
                    // to be packed into `.b32` register pairs) or an
                    // `ldmatrix` result, which is already the instruction's
                    // destination list: one word per 8x8 matrix.
                    let a_words = dtypes.get(&a).is_some_and(|(dtype, _)| *dtype == DType::U32);
                    let b_words = dtypes.get(&b).is_some_and(|(dtype, _)| *dtype == DType::U32);
                    let mut packed = Vec::new();
                    let (a01, a23, b01) = if a_words && b_words {
                        debug_assert_eq!(
                            a_comps.len(),
                            2,
                            "PTX: mma A words, got {}: dims={dims:?} a={a:?} {:?} dt={:?}",
                            a_comps.len(),
                            self.ops[a].op,
                            dtypes.get(&a)
                        );
                        debug_assert_eq!(
                            b_comps.len(),
                            1,
                            "PTX: mma B word, got {}: b={b:?} {:?}",
                            b_comps.len(),
                            self.ops[b].op
                        );
                        (a_comps[0], a_comps[1], b_comps[0])
                    } else {
                        let a_comps = fragment(a_comps.clone(), 4);
                        let b_comps = fragment(b_comps.clone(), 2);
                        debug_assert_eq!(
                            a_comps.len(),
                            4,
                            "PTX: mma A fragment must hold 4 f16 values: a={a:?} {:?}",
                            self.ops[a].op
                        );
                        debug_assert_eq!(b_comps.len(), 2, "PTX: mma B fragment must hold 2 f16 values");
                        // Pack the f16 pairs into .b32 registers: a = {a01, a23},
                        // b = {b01}.
                        let a01 = comp.new_reg(DType::U32, Vec::new(), 1);
                        let a23 = comp.new_reg(DType::U32, Vec::new(), 1);
                        let b01 = comp.new_reg(DType::U32, Vec::new(), 1);
                        _ = writeln!(comp.body, "{}mov.b32 %r{a01}, {{%r{}, %r{}}};", comp.indent, a_comps[0], a_comps[1]);
                        _ = writeln!(comp.body, "{}mov.b32 %r{a23}, {{%r{}, %r{}}};", comp.indent, a_comps[2], a_comps[3]);
                        _ = writeln!(comp.body, "{}mov.b32 %r{b01}, {{%r{}, %r{}}};", comp.indent, b_comps[0], b_comps[1]);
                        packed.extend([a01, a23, b01]);
                        (a01, a23, b01)
                    };
                    let rc = rcs[&op_id];
                    if f16_acc {
                        // The f16 accumulator reads C and writes D as two
                        // packed .b32 words (two f16 each); the IR carries four
                        // f16 per lane in individual slots, so pack C in and
                        // unpack D out around the instruction.
                        let c01 = comp.new_reg(DType::U32, Vec::new(), 1);
                        let c23 = comp.new_reg(DType::U32, Vec::new(), 1);
                        _ = writeln!(comp.body, "{}mov.b32 %r{c01}, {{%r{}, %r{}}};", comp.indent, c_comps[0], c_comps[1]);
                        _ = writeln!(comp.body, "{}mov.b32 %r{c23}, {{%r{}, %r{}}};", comp.indent, c_comps[2], c_comps[3]);
                        let d0 = comp.new_reg(DType::U32, Vec::new(), 1);
                        let d1 = comp.new_reg(DType::U32, Vec::new(), 1);
                        _ = writeln!(
                            comp.body,
                            "{}mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {{%r{d0}, %r{d1}}}, {{%r{a01}, %r{a23}}}, {{%r{b01}}}, {{%r{c01}, %r{c23}}};",
                            comp.indent,
                        );
                        let reg = comp.new_var(op_id, DType::F16, vec![4], rc);
                        _ = writeln!(comp.body, "{}mov.b32 {{%r{reg}, %r{}}}, %r{d0};", comp.indent, reg + 1);
                        _ = writeln!(comp.body, "{}mov.b32 {{%r{}, %r{}}}, %r{d1};", comp.indent, reg + 2, reg + 3);
                        for r in [c01, c23, d0, d1] {
                            comp.release_reg(r);
                        }
                    } else {
                        // Result: fresh 4-wide f32 vector, mma.sync writes D in place.
                        let reg = comp.new_var(op_id, DType::F32, vec![4], rc);
                        _ = writeln!(
                            comp.body,
                            "{}mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%r{reg}, %r{}, %r{}, %r{}}}, {{%r{a01}, %r{a23}}}, {{%r{b01}}}, {{%r{}, %r{}, %r{}, %r{}}};",
                            comp.indent,
                            reg + 1,
                            reg + 2,
                            reg + 3,
                            c_comps[0],
                            c_comps[1],
                            c_comps[2],
                            c_comps[3],
                        );
                    }
                    for r in packed {
                        comp.release_reg(r);
                    }
                }
                // Cross-lane subgroup operations shared by all GPU backends.
                Op::GPU(ref g) => match g.as_ref() {
                    GPUOp::LocalWorkSize(_) | GPUOp::Grid(_) | GPUOp::Params(_) => {
                        return Err(BackendError {
                            status: ErrorStatus::KernelCompilation,
                            context: "PTX: GPU launch descriptor in kernel body".into(),
                        });
                    }
                    GPUOp::Shuffle { value, lane } => {
                        let vb = comp.get_var(*value);
                        let l = comp.get_var(*lane);
                        let reg = comp.new_var(op_id, DType::F16, vec![Dim::from(2)], rcs[&op_id]);
                        _ = writeln!(comp.body, "{}shfl.sync.idx.b32 %r{reg}, %r{vb}, %r{l}, 0x1f, 0xffffffff;", comp.indent);
                    }
                    GPUOp::ShuffleXor { value, mask } => {
                        let vb = comp.get_var(*value);
                        let m = comp.get_var(*mask);
                        let dtype = dtypes.get(value).map_or(DType::U32, |(dtype, _)| *dtype);
                        let reg = comp.new_var(op_id, dtype, Vec::new(), rcs[&op_id]);
                        _ = writeln!(comp.body, "{}shfl.sync.bfly.b32 %r{reg}, %r{vb}, %r{m}, 0x1f, 0xffffffff;", comp.indent);
                    }
                    GPUOp::SubgroupSync => _ = writeln!(comp.body, "{}bar.warp.sync 0xffffffff;", comp.indent),
                },
                // One 32-bit word read from another lane of the warp, every
                // lane naming its own source.
                Op::PTX(ref p) => match p.as_ref() {
                    PTXOp::Bytes(_) => todo!("PTX: assembled payload in kernel IR"),
                    PTXOp::CvtRni { x, dtype } => {
                        let xdtype = dtypes[x].0;
                        let out = *dtype;
                        let shape = dtypes[&op_id].1.clone();
                        let n = Compiler::slot_len(&shape);
                        let xn = Compiler::slot_len(&dtypes[x].1);
                        let xb = comp.get_var(*x);
                        let base = comp.new_var(op_id, out, shape, rcs[&op_id]);
                        for component in 0..n {
                            let xs = xb + if xn > 1 { component } else { 0 };
                            let reg = base + component;
                            _ = writeln!(comp.body, "{}cvt.rni.{}.{} %r{reg}, %r{xs};", comp.indent, out.ptx(), xdtype.ptx());
                        }
                    }
                    PTXOp::Prmt { a, b, c } => {
                        let av = comp.get_var(*a);
                        let bv = comp.get_var(*b);
                        let cv = comp.get_var(*c);
                        let reg = comp.new_var(op_id, DType::U32, Vec::new(), rcs[&op_id]);
                        _ = writeln!(comp.body, "{}prmt.b32 %r{reg}, %r{av}, %r{bv}, %r{cv};", comp.indent);
                    }
                    // Four signed-byte products summed with the accumulator.
                    PTXOp::Dp4a { a, b, c } => {
                        let av = comp.get_var(*a);
                        let bv = comp.get_var(*b);
                        let cv = comp.get_var(*c);
                        let reg = comp.new_var(op_id, DType::U32, Vec::new(), rcs[&op_id]);
                        _ = writeln!(comp.body, "{}dp4a.s32.s32 %r{reg}, %r{av}, %r{bv}, %r{cv};", comp.indent);
                    }
                    // `ldmatrix` reads one 8x8 b16 tile per group of eight
                    // lanes into one register per tile, in lane order.
                    PTXOp::VLdMatrix { dims, num, trans, dtype, src, addr } => {
                        let idx = comp.get_var_addr(*addr);
                        let words = num.words();
                        let reg = comp.new_var(op_id, DType::U32, vec![Dim::from(i64::from(words))], rcs[&op_id]);
                        // A shared variable's address is a 32-bit offset in the
                        // shared window; the index is in elements of the tile's
                        // own storage. One register per load: the reference
                        // keeps a base per tile row and reaches its sub-tiles
                        // with immediates, so the address math is not a serial
                        // chain through one scratch register.
                        let saddr = comp.new_reg(DType::U32, Vec::new(), 1);
                        _ = writeln!(comp.body, "{}mov.u32 %r{saddr}, __ld{src};", comp.indent);
                        let off = comp.new_reg(DType::U32, Vec::new(), 1);
                        if IDX_T.bit_size() == 64 {
                            _ = writeln!(comp.body, "{}cvt.u32.u64 %r{off}, %r{idx};", comp.indent);
                        } else {
                            _ = writeln!(comp.body, "{}mov.b32 %r{off}, %r{idx};", comp.indent);
                        }
                        // The index counts elements of `src`, so the byte
                        // scale is that storage's element width.
                        let elem_bytes = dtypes.get(src).map_or(2, |(dtype, _)| dtype.bit_size() / 8);
                        let shift = elem_bytes.ilog2();
                        _ = writeln!(comp.body, "{}shl.b32 %r{off}, %r{off}, {shift};", comp.indent);
                        _ = writeln!(comp.body, "{}add.u32 %r{saddr}, %r{saddr}, %r{off};", comp.indent);
                        comp.release_reg(off);
                        // The instruction takes the generic address of the
                        // shared slot (`mov.u32` yields the window address; a
                        // 32-bit operand is left for the driver's JIT to
                        // resolve and it does not always convert it).
                        let rd = comp.new_reg(DType::U64, Vec::new(), 1);
                        _ = writeln!(comp.body, "{}cvt.u64.u32 %r{rd}, %r{saddr};", comp.indent);
                        _ = writeln!(comp.body, "{}cvta.shared.u64 %r{rd}, %r{rd};", comp.indent);
                        comp.release_reg(saddr);
                        // The instruction writes its own destination list: one
                        // 32-bit word per 8x8 matrix, straight into the
                        // fragment's registers.
                        let pattern = (0..words).map(|i| format!("%r{}", reg + u16::from(i))).collect::<Vec<_>>().join(", ");
                        _ = writeln!(
                            comp.body,
                            "{}ldmatrix.sync.aligned.{}.{}{}.{} {{{pattern}}}, [%r{rd}];",
                            comp.indent,
                            dims.name(),
                            num.name(),
                            trans.name(),
                            dtype.name()
                        );
                        comp.release_reg(rd);
                    }
                    // The hardware `ldmatrix` at an address the IR already
                    // built: no window base, no offset arithmetic.
                    PTXOp::LdMatrix { dims, num, trans, dtype, addr } => {
                        let a = comp.get_var_addr(*addr);
                        let words = num.words();
                        let reg = comp.new_var(op_id, DType::U32, vec![Dim::from(i64::from(words))], rcs[&op_id]);
                        let pattern = (0..words).map(|i| format!("%r{}", reg + u16::from(i))).collect::<Vec<_>>().join(", ");
                        _ = writeln!(
                            comp.body,
                            "{}ldmatrix.sync.aligned.{}.{}{}.shared.{} {{{pattern}}}, [%r{a}];",
                            comp.indent,
                            dims.name(),
                            num.name(),
                            trans.name(),
                            dtype.name()
                        );
                    }
                    // `cvta.shared.u64 %rd, %rs`.
                    PTXOp::CvtaShared { addr } => {
                        let a = comp.get_var_addr(*addr);
                        let reg = comp.new_var(op_id, DType::U64, Vec::new(), rcs[&op_id]);
                        _ = writeln!(comp.body, "{}cvta.shared.u64 %r{reg}, %r{a};", comp.indent);
                    }
                    // `mov.u32 %r, __ldN`: the storage's window offset.
                    PTXOp::SharedBase { buf } => {
                        let reg = comp.new_var(op_id, DType::U32, Vec::new(), rcs[&op_id]);
                        let b = buf.0;
                        _ = writeln!(comp.body, "{}mov.u32 %r{reg}, __ld{b};", comp.indent);
                    }
                    // `ld.shared` at a byte offset the IR computed.
                    PTXOp::LdShared { buf, addr } => {
                        let access_shape = self.shape(op_id);
                        let dtype = dtypes[buf].0;
                        let a = comp.get_var_addr(*addr);
                        let reg = comp.new_var(op_id, dtype, access_shape.clone(), rcs[&op_id]);
                        let addr = format!("%r{a}");
                        comp.emit_load(&access_shape, dtype, reg, "shared", &addr, false)?;
                    }
                    // `st.shared` at a byte offset the IR computed.
                    PTXOp::StShared { addr, src, .. } => {
                        let access_shape = self.shape(*addr);
                        let dtype = dtypes[src].0;
                        let a = comp.get_var_addr(*addr);
                        let regs = comp.components_of(self, *src, &dtypes)?;
                        let addr = format!("%r{a}");
                        comp.emit_store_space(&access_shape, dtype, &regs, "shared", &addr, false)?;
                    }
                },
                Op::Copy { .. } => {
                    todo!("Copy lowering for PTX (tenstorrent phase)");
                }
                ref op => {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: format!("PTX: unexpected kernel op={op:?} (should be unfolded)").into(),
                    });
                }
            }
            op_id = self.next_op(op_id);
        }

        _ = writeln!(comp.body, "{}ret;\n}}", comp.indent);

        // Pointer registers for global params (filled by ld.param above).
        let mut op_id = self.head;
        let mut steps_op_id = 0usize;
        while !op_id.is_null() {
            steps_op_id += 1;
            if steps_op_id > crate::kernel::MAX_OPS as usize {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: "generate_ptx: kernel exceeds the op render limit".into(),
                });
            }
            if matches!(self.ops[op_id].op, Op::Param { kind: ParamKind::Global | ParamKind::GlobalMut, .. }) {
                _ = writeln!(comp.header, "{}.reg .u64 %p{op_id};", comp.indent);
            }
            op_id = self.next_op(op_id);
        }

        _ = writeln!(comp.header, "{}.reg .u64 %address;", comp.indent);
        _ = writeln!(comp.header, "{}.reg .b32 %saddress;", comp.indent);
        _ = writeln!(comp.header, "{}.reg .u64 %rd_saddress;", comp.indent);
        for (dtype_layout, _, _, base) in comp.registers.iter() {
            let len = Compiler::slot_len(&dtype_layout.1);
            for i in 0..len {
                _ = writeln!(comp.header, "{}.reg .{} %r{};", comp.indent, dtype_layout.0.reg_ptx(), base + i);
            }
        }

        comp.header.push_str(&comp.body);
        // cuModuleLoadDataEx reads a nul-terminated image.
        comp.header.push('\0');

        Ok((comp.header.into_bytes(), lws))
    }
}
