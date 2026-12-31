// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! SPIR-V binary codegen from zyx kernel IR.
//! Translates kernel IR ops to SPIR-V machine code (`Vec<u32>`).

use crate::{
    DType, Map,
    backend::{GwsDim, gws_from_kernel},
    dtype::Constant,
    error::{BackendError, ErrorStatus},
    kernel::{BOp, GPUOp, IDX_T, Kernel, MemScope, Op, OpId, PTXOp, ParamKind, RangeKind, SpirvOp, UOp},
    shape::Dim,
    slab::Slab,
};
use std::hash::BuildHasherDefault;

// SPIR-V magic and version
const MAGIC: u32 = 0x0723_0203;
const VERSION: u32 = 0x0001_0500;
const GENERATOR: u32 = 0;
const SCHEMA: u32 = 0;

// Storage classes
const SC_FUNCTION: u32 = 7;
const SC_INPUT: u32 = 1;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_WORKGROUP: u32 = 4;
const SC_PUSH_CONSTANT: u32 = 9;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub enum Decoration {
    DecBlock = 2,
    DecArrayStride = 6,
    DecBuiltIn = 11,
    DecNonWritable = 24,
    DecBinding = 33,
    DecDescriptorSet = 34,
    DecOffset = 35,
    DecNoContraction = 42,
}

impl TryFrom<u32> for Decoration {
    type Error = ();
    fn try_from(v: u32) -> Result<Self, ()> {
        match v {
            2 => Ok(Self::DecBlock),
            6 => Ok(Self::DecArrayStride),
            11 => Ok(Self::DecBuiltIn),
            24 => Ok(Self::DecNonWritable),
            33 => Ok(Self::DecBinding),
            34 => Ok(Self::DecDescriptorSet),
            35 => Ok(Self::DecOffset),
            42 => Ok(Self::DecNoContraction),
            _ => Err(()),
        }
    }
}

// BuiltIns
const BI_WORKGROUP_ID: u32 = 26;
const BI_LOCAL_INVOCATION_ID: u32 = 27;

// Execution model
const EXEC_GL_COMPUTE: u32 = 5;

// Execution modes
const MODE_LOCAL_SIZE: u32 = 17;
const MODE_ROUNDING_MODE_RTE: u32 = 4462;

const LOOP_CTRL_NONE: u32 = 0;
const SELECT_CTRL_NONE: u32 = 0;
const FN_CTRL_NONE: u32 = 0;

// Barrier scopes/semantics
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
const SEM_ACQUIRE_RELEASE: u32 = 0x8;
const SEM_WORKGROUP_MEMORY: u32 = 0x100;

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpCode {
    OpCapability = 17,
    OpExtInstImport = 11,
    OpExtension = 10,
    OpMemoryModel = 14,
    OpEntryPoint = 15,
    OpExecutionMode = 16,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    OpTypeVoid = 19,
    OpTypeBool = 20,
    OpTypeInt = 21,
    OpTypeFloat = 22,
    OpTypeVector = 23,
    OpTypeArray = 28,
    OpTypeRuntimeArray = 29,
    OpTypeStruct = 30,
    OpTypePointer = 32,
    OpTypeFunction = 33,
    OpConstant = 43,
    OpConstantTrue = 41,
    OpConstantFalse = 42,
    OpVariable = 59,
    OpFunction = 54,
    OpFunctionEnd = 56,
    OpLabel = 248,
    OpBranch = 249,
    OpBranchConditional = 250,
    OpLoopMerge = 246,
    OpSelectionMerge = 247,
    OpReturn = 253,
    OpLoad = 61,
    OpStore = 62,
    OpAccessChain = 65,
    OpFAdd = 129,
    OpFSub = 131,
    OpFMul = 133,
    OpFDiv = 136,
    OpFNegate = 127,
    OpFMod = 141,
    OpIAdd = 128,
    OpISub = 130,
    OpIMul = 132,
    OpSDiv = 135,
    OpUDiv = 134,
    OpUMod = 137,
    OpSRem = 138,
    OpSNegate = 126,
    OpNot = 200,
    OpLogicalNot = 168,
    OpShiftLeftLogical = 196,
    OpShiftRightLogical = 194,
    OpShiftRightArithmetic = 195,
    OpBitwiseAnd = 199,
    OpBitwiseOr = 197,
    OpBitwiseXOr = 198,
    OpIEqual = 170,
    OpINotEqual = 171,
    OpLogicalEqual = 164,
    OpLogicalNotEqual = 165,
    OpLogicalOr = 166,
    OpLogicalAnd = 167,
    OpULessThan = 176,
    OpUGreaterThan = 172,
    OpSLessThan = 177,
    OpSGreaterThan = 173,
    OpUGreaterThanEqual = 174,
    OpSGreaterThanEqual = 175,
    OpULessThanEqual = 178,
    OpSLessThanEqual = 179,
    OpFOrdLessThan = 184,
    OpFOrdGreaterThan = 186,
    OpFOrdGreaterThanEqual = 190,
    OpFOrdLessThanEqual = 191,
    OpFOrdEqual = 180,
    OpFOrdNotEqual = 182,
    OpConvertFToU = 109,
    OpConvertFToS = 110,
    OpConvertSToF = 111,
    OpConvertUToF = 112,
    OpFConvert = 115,
    OpSConvert = 114,
    OpUConvert = 113,
    OpSelect = 169,
    OpExtInst = 12,
    OpControlBarrier = 224,
    OpGroupNonUniformShuffle = 345,
    OpGroupNonUniformShuffleXor = 346,
    OpCompositeConstruct = 80,
    OpCompositeExtract = 81,
    OpBitcast = 124,
}

impl TryFrom<u16> for OpCode {
    type Error = ();
    fn try_from(v: u16) -> Result<Self, ()> {
        match v {
            17 => Ok(Self::OpCapability),
            11 => Ok(Self::OpExtInstImport),
            10 => Ok(Self::OpExtension),
            14 => Ok(Self::OpMemoryModel),
            15 => Ok(Self::OpEntryPoint),
            16 => Ok(Self::OpExecutionMode),
            71 => Ok(Self::OpDecorate),
            72 => Ok(Self::OpMemberDecorate),
            19 => Ok(Self::OpTypeVoid),
            20 => Ok(Self::OpTypeBool),
            21 => Ok(Self::OpTypeInt),
            22 => Ok(Self::OpTypeFloat),
            23 => Ok(Self::OpTypeVector),
            28 => Ok(Self::OpTypeArray),
            29 => Ok(Self::OpTypeRuntimeArray),
            30 => Ok(Self::OpTypeStruct),
            32 => Ok(Self::OpTypePointer),
            33 => Ok(Self::OpTypeFunction),
            43 => Ok(Self::OpConstant),
            41 => Ok(Self::OpConstantTrue),
            42 => Ok(Self::OpConstantFalse),
            59 => Ok(Self::OpVariable),
            54 => Ok(Self::OpFunction),
            56 => Ok(Self::OpFunctionEnd),
            248 => Ok(Self::OpLabel),
            249 => Ok(Self::OpBranch),
            250 => Ok(Self::OpBranchConditional),
            246 => Ok(Self::OpLoopMerge),
            247 => Ok(Self::OpSelectionMerge),
            253 => Ok(Self::OpReturn),
            61 => Ok(Self::OpLoad),
            62 => Ok(Self::OpStore),
            65 => Ok(Self::OpAccessChain),
            129 => Ok(Self::OpFAdd),
            131 => Ok(Self::OpFSub),
            133 => Ok(Self::OpFMul),
            136 => Ok(Self::OpFDiv),
            127 => Ok(Self::OpFNegate),
            141 => Ok(Self::OpFMod),
            128 => Ok(Self::OpIAdd),
            130 => Ok(Self::OpISub),
            132 => Ok(Self::OpIMul),
            135 => Ok(Self::OpSDiv),
            134 => Ok(Self::OpUDiv),
            137 => Ok(Self::OpUMod),
            138 => Ok(Self::OpSRem),
            126 => Ok(Self::OpSNegate),
            200 => Ok(Self::OpNot),
            168 => Ok(Self::OpLogicalNot),
            196 => Ok(Self::OpShiftLeftLogical),
            194 => Ok(Self::OpShiftRightLogical),
            195 => Ok(Self::OpShiftRightArithmetic),
            199 => Ok(Self::OpBitwiseAnd),
            197 => Ok(Self::OpBitwiseOr),
            198 => Ok(Self::OpBitwiseXOr),
            170 => Ok(Self::OpIEqual),
            171 => Ok(Self::OpINotEqual),
            164 => Ok(Self::OpLogicalEqual),
            165 => Ok(Self::OpLogicalNotEqual),
            166 => Ok(Self::OpLogicalOr),
            167 => Ok(Self::OpLogicalAnd),
            176 => Ok(Self::OpULessThan),
            172 => Ok(Self::OpUGreaterThan),
            177 => Ok(Self::OpSLessThan),
            173 => Ok(Self::OpSGreaterThan),
            174 => Ok(Self::OpUGreaterThanEqual),
            175 => Ok(Self::OpSGreaterThanEqual),
            184 => Ok(Self::OpFOrdLessThan),
            186 => Ok(Self::OpFOrdGreaterThan),
            190 => Ok(Self::OpFOrdGreaterThanEqual),
            180 => Ok(Self::OpFOrdEqual),
            182 => Ok(Self::OpFOrdNotEqual),
            109 => Ok(Self::OpConvertFToU),
            110 => Ok(Self::OpConvertFToS),
            111 => Ok(Self::OpConvertSToF),
            112 => Ok(Self::OpConvertUToF),
            115 => Ok(Self::OpFConvert),
            114 => Ok(Self::OpSConvert),
            113 => Ok(Self::OpUConvert),
            169 => Ok(Self::OpSelect),
            12 => Ok(Self::OpExtInst),
            224 => Ok(Self::OpControlBarrier),
            345 => Ok(Self::OpGroupNonUniformShuffle),
            346 => Ok(Self::OpGroupNonUniformShuffleXor),
            79 => Ok(Self::OpCompositeConstruct),
            81 => Ok(Self::OpCompositeExtract),
            124 => Ok(Self::OpBitcast),
            _ => Err(()),
        }
    }
}

// GLSL.std.450 extended instructions used
#[allow(non_upper_case_globals)]
mod glsl {
    pub const RoundEven: u32 = 2;
    pub const Trunc: u32 = 3;
    pub const FAbs: u32 = 4;
    pub const Floor: u32 = 8;
    pub const FMax: u32 = 40;
    pub const Sin: u32 = 13;
    pub const Cos: u32 = 14;
    pub const Exp2: u32 = 29;
    pub const Log2: u32 = 30;
    pub const Sqrt: u32 = 31;
    pub const InverseSqrt: u32 = 32;
    pub const Pow: u32 = 26;
}

// ---------- SPIR-V binary assembler ----------

struct Asm {
    words: Vec<u32>,
    next_id: u32,
}

impl Asm {
    fn new() -> Self {
        Self { words: Vec::new(), next_id: 1 }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn set_bound(&mut self) {
        self.words[3] = self.next_id;
    }

    // Emit instruction without result (opcode + operands)
    fn emit(&mut self, op: OpCode, operands: &[u32]) {
        let wc = 1u16 + operands.len() as u16;
        self.words.push((wc as u32) << 16 | op as u32);
        self.words.extend_from_slice(operands);
    }

    // Emit instruction with result type + id (type, id, opcode, operands...)
    fn emit_typed(&mut self, op: OpCode, type_id: u32, result_id: u32, operands: &[u32]) {
        let wc = 3u16 + operands.len() as u16;
        self.words.push((wc as u32) << 16 | op as u32);
        self.words.push(type_id);
        self.words.push(result_id);
        self.words.extend_from_slice(operands);
    }

    // Emit type declaration (id, opcode, operands...)
    fn emit_type(&mut self, op: OpCode, result_id: u32, operands: &[u32]) {
        let wc = 2u16 + operands.len() as u16;
        self.words.push((wc as u32) << 16 | op as u32);
        self.words.push(result_id);
        self.words.extend_from_slice(operands);
    }
}

// ---------- Type helpers ----------

fn emit_type(asm: &mut Asm, cache: &mut Map<DType, u32>, dt: DType) -> u32 {
    use OpCode::*;
    if let Some(&id) = cache.get(&dt) {
        return id;
    }
    let id = match dt {
        DType::F8E4M3 | DType::F8E5M2 => todo!("SPIR-V has no 8-bit float type"),
        DType::Bool => {
            let i = asm.id();
            asm.emit_type(OpTypeBool, i, &[]);
            i
        }
        DType::U8 => {
            let i = asm.id();
            asm.emit_type(OpTypeInt, i, &[8, 0]);
            i
        }
        DType::U16 => {
            let i = asm.id();
            asm.emit_type(OpTypeInt, i, &[16, 0]);
            i
        }
        DType::U32 => {
            let i = asm.id();
            asm.emit_type(OpTypeInt, i, &[32, 0]);
            i
        }
        DType::U64 => {
            let i = asm.id();
            asm.emit_type(OpTypeInt, i, &[64, 0]);
            i
        }
        DType::I8 => {
            let i = asm.id();
            asm.emit_type(OpTypeInt, i, &[8, 1]);
            i
        }
        DType::I16 => {
            let i = asm.id();
            asm.emit_type(OpTypeInt, i, &[16, 1]);
            i
        }
        DType::I32 => {
            let i = asm.id();
            asm.emit_type(OpTypeInt, i, &[32, 1]);
            i
        }
        DType::I64 => {
            let i = asm.id();
            asm.emit_type(OpTypeInt, i, &[64, 1]);
            i
        }
        DType::F16 => {
            let i = asm.id();
            asm.emit_type(OpTypeFloat, i, &[16]);
            i
        }
        DType::BF16 => {
            let i = asm.id();
            asm.emit_type(OpTypeFloat, i, &[16, 0]);
            i
        }
        DType::F32 => {
            let i = asm.id();
            asm.emit_type(OpTypeFloat, i, &[32]);
            i
        }
        DType::F64 => {
            let i = asm.id();
            asm.emit_type(OpTypeFloat, i, &[64]);
            i
        }
    };
    cache.insert(dt, id);
    id
}

// ---------- Compute dtypes for all ops ----------

fn compute_dtypes(kernel: &Kernel) -> Map<OpId, (DType, Vec<Dim>)> {
    let (dt, _) = kernel.compute_dtypes_and_rcs();
    dt
}

// ---------- Public compile function ----------

fn elem_stride(dt: DType) -> usize {
    match dt {
        DType::Bool | DType::I8 | DType::U8 | DType::F8E4M3 | DType::F8E5M2 => 1,
        DType::I16 | DType::U16 | DType::F16 | DType::BF16 => 2,
        DType::I32 | DType::U32 | DType::F32 => 4,
        DType::I64 | DType::U64 | DType::F64 => 8,
    }
}

impl Kernel {
    /// SPIR-V render: lower to a descriptor-only kernel — head order
    /// `Params`, `Grid`, `LocalWorkSize`, `Spirv(WordBytes)`, and the
    /// `Spirv(PushConstants)` size the Vulkan launcher mirrors. The module
    /// emits once here; backend `compile` only hands the words to the driver.
    pub(crate) fn render_spirv(&self) -> Result<Kernel, BackendError> {
        use OpCode::*;
        // Reject group lengths that are constant and exceed the device grid
        // limits; the same vector becomes the rendered `Grid` below.
        let gws_vec = gws_from_kernel(self, &self.dev_info().max_global_work_dims)?;
        let dtypes = compute_dtypes(self);
        // Final capability guard: placement already filters devices, but a
        // late pass can introduce an op the chosen device cannot run.
        let required = self.required_capabilities();
        for (dt, caps) in &required {
            let have = self.dev_info().supports_dtype(*dt);
            if !have.contains(*caps) {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: format!("dtype {dt:?} does not support required ops {caps:?} on this device").into(),
                });
            }
        }
        let mut asm = Asm::new();

        // === SPIR-V Header ===
        asm.words.push(MAGIC);
        asm.words.push(VERSION);
        asm.words.push(GENERATOR);
        asm.words.push(0); // Bound will be set later
        asm.words.push(SCHEMA);

        // Pre-scan: does this kernel have global bool buffers?
        let needs_u8 = {
            let mut op_id = self.head;
            let mut found = false;
            let mut steps_op_id = 0usize;
            while !op_id.is_null() {
                steps_op_id += 1;
                if steps_op_id > crate::kernel::MAX_OPS as usize {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "generate_spirv: kernel exceeds the op render limit".into(),
                    });
                }
                if let Op::Param { dtype: DType::Bool, kind, .. } = self.at(op_id)
                    && matches!(kind, ParamKind::Global | ParamKind::GlobalMut)
                {
                    found = true;
                    break;
                }
                op_id = self.next_op(op_id);
            }
            found
        };

        // Pre-scan: does this kernel use BF16?
        let needs_bf16 = {
            let mut op_id = self.head;
            let mut found = false;
            let mut steps_op_id = 0usize;
            while !op_id.is_null() {
                steps_op_id += 1;
                if steps_op_id > crate::kernel::MAX_OPS as usize {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "generate_spirv: kernel exceeds the op render limit".into(),
                    });
                }
                if let Op::Storage { dtype: DType::BF16, .. } = self.at(op_id) {
                    found = true;
                    break;
                }
                op_id = self.next_op(op_id);
            }
            found
        };

        // Pre-scan: does this kernel use subgroup operations?
        let needs_subgroup = {
            let mut op_id = self.head;
            let mut found = false;
            let mut steps_op_id = 0usize;
            while !op_id.is_null() {
                steps_op_id += 1;
                if steps_op_id > crate::kernel::MAX_OPS as usize {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "generate_spirv: kernel exceeds the op render limit".into(),
                    });
                }
                if let Op::GPU(g) = self.at(op_id)
                    && matches!(g.as_ref(), GPUOp::Shuffle { .. } | GPUOp::ShuffleXor { .. } | GPUOp::SubgroupSync)
                {
                    found = true;
                    break;
                }
                op_id = self.next_op(op_id);
            }
            found
        };

        // Required SPIR-V instructions
        asm.emit(OpCapability, &[1]); // Shader capability
        asm.emit(OpCapability, &[11]); // Int64 (IDX_T is i64, index math is 64-bit)
        if needs_subgroup {
            asm.emit(OpCapability, &[61]); // GroupNonUniform
            asm.emit(OpCapability, &[65]); // GroupNonUniformShuffle
        }
        let needs_f16 = dtypes.values().any(|(dt, _)| *dt == DType::F16);
        let needs_f64 = dtypes.values().any(|(dt, _)| *dt == DType::F64);
        let needs_i16 = dtypes.values().any(|(dt, _)| matches!(dt, DType::I16 | DType::U16));
        let needs_i8 = dtypes.values().any(|(dt, _)| matches!(dt, DType::I8 | DType::U8));
        if needs_f16 {
            asm.emit(OpCapability, &[9]); // Float16
        }
        if needs_f64 {
            asm.emit(OpCapability, &[10]); // Float64
        }
        if needs_i16 {
            asm.emit(OpCapability, &[22]); // Int16
        }
        if needs_i8 {
            asm.emit(OpCapability, &[39]); // Int8
        }
        if needs_u8 {
            asm.emit(OpCapability, &[44]); // StorageUniform8BitAccess (for bool buffers)
        }
        if needs_bf16 {
            asm.emit(OpCapability, &[5116]); // BFloat16TypeKHR (BF16 encoding)
        }
        if needs_bf16 {
            let mut words = Vec::new();
            for chunk in b"SPV_KHR_bfloat16\0".chunks(4) {
                let mut w = 0u32;
                for (i, &b) in chunk.iter().enumerate() {
                    w |= (b as u32) << (i * 8);
                }
                words.push(w);
            }
            asm.emit(OpExtension, &words);
        }
        let glsl_id = asm.id();
        let glsl_name = b"GLSL.std.450\x00";
        let mut glsl_words = Vec::new();
        for chunk in glsl_name.chunks(4) {
            let mut w = 0u32;
            for (i, &b) in chunk.iter().enumerate() {
                w |= (b as u32) << (i * 8);
            }
            glsl_words.push(w);
        }
        let void_id = asm.id(); // reserved for OpTypeVoid (emitted later in types section)
        asm.emit_type(OpExtInstImport, glsl_id, &glsl_words);
        asm.emit(OpMemoryModel, &[0, 1]); // Logical GLSL450

        // === Type helpers (closures) ===
        let push_dtype = |asm: &mut Asm, cache: &mut Map<DType, u32>, entries: &mut Vec<(OpCode, u32, Vec<u32>)>, dt: DType| {
            if let Some(&id) = cache.get(&dt) {
                return id;
            }
            let id = match dt {
                DType::F8E4M3 | DType::F8E5M2 => todo!("SPIR-V has no 8-bit float type"),
                DType::Bool => {
                    let i = asm.id();
                    entries.push((OpTypeBool, i, vec![]));
                    i
                }
                DType::U8 => {
                    let i = asm.id();
                    entries.push((OpTypeInt, i, vec![8, 0]));
                    i
                }
                DType::U16 => {
                    let i = asm.id();
                    entries.push((OpTypeInt, i, vec![16, 0]));
                    i
                }
                DType::U32 => {
                    let i = asm.id();
                    entries.push((OpTypeInt, i, vec![32, 0]));
                    i
                }
                DType::U64 => {
                    let i = asm.id();
                    entries.push((OpTypeInt, i, vec![64, 0]));
                    i
                }
                DType::I8 => {
                    let i = asm.id();
                    entries.push((OpTypeInt, i, vec![8, 1]));
                    i
                }
                DType::I16 => {
                    let i = asm.id();
                    entries.push((OpTypeInt, i, vec![16, 1]));
                    i
                }
                DType::I32 => {
                    let i = asm.id();
                    entries.push((OpTypeInt, i, vec![32, 1]));
                    i
                }
                DType::I64 => {
                    let i = asm.id();
                    entries.push((OpTypeInt, i, vec![64, 1]));
                    i
                }
                DType::F16 => {
                    let i = asm.id();
                    entries.push((OpTypeFloat, i, vec![16]));
                    i
                }
                DType::BF16 => {
                    let i = asm.id();
                    entries.push((OpTypeFloat, i, vec![16, 0]));
                    i
                }
                DType::F32 => {
                    let i = asm.id();
                    entries.push((OpTypeFloat, i, vec![32]));
                    i
                }
                DType::F64 => {
                    let i = asm.id();
                    entries.push((OpTypeFloat, i, vec![64]));
                    i
                }
            };
            cache.insert(dt, id);
            id
        };

        let push_ptr_type = |asm: &mut Asm,
                             cache: &mut Map<(u32, u32), u32>,
                             entries: &mut Vec<(OpCode, u32, Vec<u32>)>,
                             class: u32,
                             elem_type: u32| {
            if let Some(&id) = cache.get(&(class, elem_type)) {
                return id;
            }
            let id = asm.id();
            entries.push((OpTypePointer, id, vec![class, elem_type]));
            cache.insert((class, elem_type), id);
            id
        };

        let push_vec_type = |asm: &mut Asm,
                             cache: &mut Map<(u32, u16), u32>,
                             entries: &mut Vec<(OpCode, u32, Vec<u32>)>,
                             scalar_type: u32,
                             len: u16| {
            if let Some(&id) = cache.get(&(scalar_type, len)) {
                return id;
            }
            let id = asm.id();
            entries.push((OpTypeVector, id, vec![scalar_type, len as u32]));
            cache.insert((scalar_type, len), id);
            id
        };

        let layout_type_id = |asm: &mut Asm,
                              type_cache: &mut Map<DType, u32>,
                              vec_type_cache: &mut Map<(u32, u16), u32>,
                              entries: &mut Vec<(OpCode, u32, Vec<u32>)>,
                              dt: DType,
                              shape: &[Dim]|
         -> u32 {
            let scalar_id = push_dtype(asm, type_cache, entries, dt);
            match shape {
                [] => scalar_id,
                [len] => push_vec_type(
                    asm,
                    vec_type_cache,
                    entries,
                    scalar_id,
                    u16::try_from(*len).expect("SPIR-V: vector width is not a u16"),
                ),
                // Tiles lower as scalars (same as the old Tile arm).
                [_, _] => scalar_id,
                _ => todo!("SPIR-V: rank-3+ value shape"),
            }
        };

        // === SPIR-V state ===
        let mut type_cache: Map<DType, u32> = Map::with_capacity_and_hasher(16, BuildHasherDefault::new());
        let mut vec_type_cache: Map<(u32, u16), u32> = Map::with_capacity_and_hasher(4, BuildHasherDefault::new());
        // Deferred type declarations: (opcode, result_id, operands) where `operands`
        // is the literal words for the instruction (width, signedness, fp_encoding, etc.).
        // Batch-emitted before the function body so all types are pre-declared.
        let mut type_entries: Vec<(OpCode, u32, Vec<u32>)> = Vec::with_capacity(32);
        let mut const_entries: Vec<(u32, u32, Vec<u32>)> = Vec::with_capacity(16);
        // Bool constants must use OpConstantTrue/False, never OpConstant.
        let mut bool_const_entries: Vec<(u32, u32, bool)> = Vec::new();
        let mut len_const_ids: std::collections::HashSet<u32> = std::collections::HashSet::new(); // constant IDs used as array lengths
        let mut spv_values: Map<OpId, u32> = Map::with_capacity_and_hasher(100, BuildHasherDefault::new());
        let mut var_entries: Vec<(u32, u32, u32, bool)> = Vec::with_capacity(16);
        let mut global_var_ids: Vec<u32> = Vec::with_capacity(4);
        let mut decorations: Vec<(u32, Decoration, Vec<u32>)> = Vec::with_capacity(8);
        let mut late_decorations: Vec<(u32, Decoration)> = Vec::new();
        let mut member_decorations: Vec<(u32, u32, Decoration, Vec<u32>)> = Vec::with_capacity(4);
        let mut binding: u32 = 0;
        let mut spv_variables: Map<OpId, u32> = Map::with_capacity_and_hasher(20, BuildHasherDefault::new());
        let mut bool_buffers: std::collections::HashSet<OpId> = std::collections::HashSet::new(); // global buffers storing bool as u32
        let mut ptr_cache: Map<(u32, u32), u32> = Map::with_capacity_and_hasher(16, BuildHasherDefault::new());
        let mut reg_arrays: Map<OpId, (u32, u32)> = Map::with_capacity_and_hasher(8, BuildHasherDefault::new());
        // Function-scope loop counters: (pointer type, variable id). Declared
        // at function entry (SPIR-V requires all Function OpVariable in the
        // entry block), initialized in the loop pre-header.
        let mut loop_vars: Map<OpId, (u32, u32)> = Map::with_capacity_and_hasher(8, BuildHasherDefault::new());
        let mut cast_u32_consts: Map<OpId, (u32, u32)> = Map::with_capacity_and_hasher(4, BuildHasherDefault::new());
        let mut const_pool: Map<Constant, u32> = Map::with_capacity_and_hasher(16, BuildHasherDefault::new());
        // Scalar variables (Param { kind: Variable }): collected in param order and
        // exposed through a single push-constant block (SPIR-V has no by-value
        // kernel params). Maps kernel param op_id -> member index.
        let mut variable_defs: Vec<(OpId, DType)> = Vec::new();
        // Maps kernel param op_id -> (member index, member storage type id, is_bool)
        let mut variable_members: Map<OpId, (u32, u32, bool)> = Map::with_capacity_and_hasher(4, BuildHasherDefault::new());

        // Pre-define common types
        type_entries.push((OpTypeVoid, void_id, vec![]));
        let u32_id = push_dtype(&mut asm, &mut type_cache, &mut type_entries, DType::U32);
        let const_u32_0 = asm.id();
        const_entries.push((u32_id, const_u32_0, vec![0]));
        const_pool.insert(Constant::U32(0), const_u32_0);

        // Pre-populate all vector types needed by dtypes, so they're emitted before function body
        for (dt, shape) in dtypes.values() {
            if let [len] = shape.as_slice() {
                let scalar_id = push_dtype(&mut asm, &mut type_cache, &mut type_entries, *dt);
                push_vec_type(
                    &mut asm,
                    &mut vec_type_cache,
                    &mut type_entries,
                    scalar_id,
                    u16::try_from(*len).expect("SPIR-V: vector width is not a u16"),
                );
            }
        }
        let const_u32_1 = asm.id();
        const_entries.push((u32_id, const_u32_1, vec![1]));
        const_pool.insert(Constant::U32(1), const_u32_1);
        for i in 2u32..8 {
            let c = asm.id();
            const_entries.push((u32_id, c, vec![i]));
            const_pool.insert(Constant::U32(i), c);
        }
        // u8 type for bool storage in Vulkan buffers (StorageUniform8BitAccess)
        let (u8_id, const_u8_0, const_u8_1) = if needs_u8 {
            let id = push_dtype(&mut asm, &mut type_cache, &mut type_entries, DType::U8);
            let c0 = asm.id();
            const_entries.push((id, c0, vec![0]));
            let c1 = asm.id();
            const_entries.push((id, c1, vec![1]));
            (Some(id), Some(c0), Some(c1))
        } else {
            (None, None, None)
        };
        let vec3_id = asm.id();
        type_entries.push((OpTypeVector, vec3_id, vec![u32_id, 3]));

        // GLSL extension set
        let glsl_set = 1; // GLSL extension set number

        // === Pass 1: scan for work sizes, collect info ===
        let mut lws: Vec<u64> = vec![1; 3];
        {
            let mut op_id = self.head;
            let mut steps_op_id = 0usize;
            while !op_id.is_null() {
                steps_op_id += 1;
                if steps_op_id > crate::kernel::MAX_OPS as usize {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "generate_spirv: kernel exceeds the op render limit".into(),
                    });
                }
                match self.at(op_id) {
                    Op::Const(c) => {
                        let dt = c.dtype();
                        let st = push_dtype(&mut asm, &mut type_cache, &mut type_entries, dt);
                        let cid = asm.id();
                        if let Constant::Bool(v) = c {
                            bool_const_entries.push((st, cid, *v));
                        } else {
                            let words = const_to_words(c);
                            const_entries.push((st, cid, words));
                        }
                        spv_values.insert(op_id, cid);
                    }
                    &Op::Param { dtype, kind, .. } => {
                        match kind {
                            ParamKind::Variable => variable_defs.push((op_id, dtype)),
                            ParamKind::Global | ParamKind::GlobalMut => {
                                let st = push_dtype(&mut asm, &mut type_cache, &mut type_entries, dtype);
                                let is_bool = dtype == DType::Bool;
                                if is_bool {
                                    bool_buffers.insert(op_id);
                                }
                                // Use u8 as storage type for bool buffers (Vulkan can't store bool in StorageBuffer)
                                let storage_st = if is_bool { u8_id.unwrap() } else { st };
                                let arr = asm.id();
                                type_entries.push((OpTypeRuntimeArray, arr, vec![storage_st]));
                                let stride = if is_bool { 1 } else { elem_stride(dtype) as u32 };
                                decorations.push((arr, Decoration::DecArrayStride, vec![stride]));
                                let struct_id = asm.id();
                                type_entries.push((OpTypeStruct, struct_id, vec![arr]));
                                decorations.push((struct_id, Decoration::DecBlock, vec![]));
                                member_decorations.push((struct_id, 0, Decoration::DecOffset, vec![0]));
                                let ptr = asm.id();
                                type_entries.push((OpTypePointer, ptr, vec![SC_STORAGE_BUFFER, struct_id]));
                                let var = asm.id();
                                var_entries.push((ptr, var, SC_STORAGE_BUFFER, true));
                                global_var_ids.push(var);
                                decorations.push((var, Decoration::DecDescriptorSet, vec![0]));
                                decorations.push((var, Decoration::DecBinding, vec![binding]));
                                if kind == ParamKind::Global {
                                    decorations.push((var, Decoration::DecNonWritable, vec![]));
                                }
                                binding += 1;
                                spv_variables.insert(op_id, var);
                                // Pre-cache element pointer type using the actual storage type (u8 for bool, logical type otherwise)
                                push_ptr_type(
                                    &mut asm,
                                    &mut ptr_cache,
                                    &mut type_entries,
                                    SC_STORAGE_BUFFER,
                                    if is_bool { u8_id.unwrap() } else { st },
                                );
                            }
                        }
                    }
                    &Op::Storage { dtype, scope, len, .. } => {
                        match scope {
                            MemScope::Circular => unreachable!(),
                            MemScope::Global => {
                                unreachable!()
                            }
                            MemScope::Local => {
                                let st = push_dtype(&mut asm, &mut type_cache, &mut type_entries, dtype);
                                let len_cid = asm.id();
                                const_entries.push((u32_id, len_cid, vec![len as u32]));
                                len_const_ids.insert(len_cid);
                                let arr = asm.id();
                                type_entries.push((OpTypeArray, arr, vec![st, len_cid]));
                                let ptr = asm.id();
                                type_entries.push((OpTypePointer, ptr, vec![SC_WORKGROUP, arr]));
                                let var = asm.id();
                                var_entries.push((ptr, var, SC_WORKGROUP, false));
                                global_var_ids.push(var);
                                spv_variables.insert(op_id, var);
                                push_ptr_type(&mut asm, &mut ptr_cache, &mut type_entries, SC_WORKGROUP, st);
                            }
                            MemScope::Register => {
                                let st = push_dtype(&mut asm, &mut type_cache, &mut type_entries, dtype);
                                let len_cid = asm.id();
                                const_entries.push((u32_id, len_cid, vec![len as u32]));
                                len_const_ids.insert(len_cid);
                                let arr = asm.id();
                                type_entries.push((OpTypeArray, arr, vec![st, len_cid]));
                                let ptr = asm.id();
                                type_entries.push((OpTypePointer, ptr, vec![SC_FUNCTION, arr]));
                                reg_arrays.insert(op_id, (ptr, st));
                                push_ptr_type(&mut asm, &mut ptr_cache, &mut type_entries, SC_FUNCTION, st);
                            }
                        };
                    }
                    &Op::Cast { x, dtype } => {
                        let src = dtypes[&x].0;
                        let dst = dtype;
                        if src == DType::Bool && dst.is_float() {
                            let u32_type = push_dtype(&mut asm, &mut type_cache, &mut type_entries, DType::U32);
                            let one_cid = asm.id();
                            let zero_cid = asm.id();
                            const_entries.push((u32_type, one_cid, vec![1u32]));
                            const_entries.push((u32_type, zero_cid, vec![0u32]));
                            cast_u32_consts.insert(op_id, (one_cid, zero_cid));
                        } else if src == DType::Bool
                            && (dst == DType::U32
                                || dst == DType::I32
                                || dst == DType::U64
                                || dst == DType::I64
                                || dst == DType::U16
                                || dst == DType::I16
                                || dst == DType::U8
                                || dst == DType::I8)
                        {
                            let int_type = push_dtype(&mut asm, &mut type_cache, &mut type_entries, dst);
                            let one_cid = asm.id();
                            let zero_cid = asm.id();
                            let one_words = match dst.bit_size() {
                                64 => vec![1u32, 0u32],
                                _ => vec![1u32],
                            };
                            let zero_words = match dst.bit_size() {
                                64 => vec![0u32, 0u32],
                                _ => vec![0u32],
                            };
                            const_entries.push((int_type, one_cid, one_words));
                            const_entries.push((int_type, zero_cid, zero_words));
                            cast_u32_consts.insert(op_id, (one_cid, zero_cid));
                        } else if (src == DType::U32
                            || src == DType::I32
                            || src == DType::U64
                            || src == DType::I64
                            || src == DType::U16
                            || src == DType::I16
                            || src == DType::U8
                            || src == DType::I8)
                            && dst == DType::Bool
                        {
                            let src_type = push_dtype(&mut asm, &mut type_cache, &mut type_entries, src);
                            let zero_cid = asm.id();
                            let zero_words = match src.bit_size() {
                                64 => vec![0u32, 0u32],
                                _ => vec![0u32],
                            };
                            const_entries.push((src_type, zero_cid, zero_words));
                            cast_u32_consts.insert(op_id, (zero_cid, 0));
                        }
                    }
                    _ => {}
                }
                // Pre-allocate constants for Recip, Abs, and Loop
                match *self.at(op_id) {
                    Op::Unary { uop: UOp::Reciprocal, x } => {
                        let dt = dtypes[&x].0;
                        let one_c = float_one(dt);
                        const_pool.entry(one_c).or_insert_with(|| {
                            let tid = type_cache[&dt];
                            let cid = asm.id();
                            let words = const_to_words(&one_c);
                            const_entries.push((tid, cid, words));
                            cid
                        });
                    }
                    Op::Unary { uop, x } if uop == UOp::Abs && dtypes[&x].0.is_int() && !dtypes[&x].0.is_uint() => {
                        let dt = dtypes[&x].0;
                        let tid = type_cache[&dt];
                        let zero = dt.zero_constant();
                        const_pool.entry(zero).or_insert_with(|| {
                            let cid = asm.id();
                            let words = const_to_words(&zero);
                            const_entries.push((tid, cid, words));
                            cid
                        });
                    }
                    Op::Loop { len } => {
                        // Boolean loops are conditionals (the old `If`):
                        // no loop consts needed.
                        if dtypes[&len].0 != DType::Bool {
                            // Constant lengths need their bound constant; a
                            // variable length is read as an SSA value.
                            if let Some(len) = self.resolve_const(len).and_then(crate::dtype::Constant::as_dim) {
                                for &val in &[0u32, 1, len as u32] {
                                    let key = match IDX_T {
                                        DType::U32 => Constant::U32(val),
                                        DType::I32 => Constant::I32(val as i32),
                                        DType::U64 => Constant::U64((val as i64).to_le_bytes()),
                                        DType::I64 => Constant::I64((val as i64).to_le_bytes()),
                                        dt => {
                                            return Err(BackendError {
                                                status: ErrorStatus::KernelCompilation,
                                                context: format!("SPIR-V: unexpected index type {dt:?} for const value").into(),
                                            });
                                        }
                                    };
                                    const_pool.entry(key).or_insert_with(|| {
                                        let tid = type_cache[&IDX_T];
                                        let cid = asm.id();
                                        let words = const_to_words(&key);
                                        const_entries.push((tid, cid, words));
                                        cid
                                    });
                                }
                            } else {
                                // Variable length: only the zero/one constants
                                // are needed to start and advance the counter.
                                for &val in &[0u32, 1] {
                                    let key = match IDX_T {
                                        DType::U32 => Constant::U32(val),
                                        DType::I32 => Constant::I32(val as i32),
                                        DType::U64 => Constant::U64((val as i64).to_le_bytes()),
                                        DType::I64 => Constant::I64((val as i64).to_le_bytes()),
                                        dt => {
                                            return Err(BackendError {
                                                status: ErrorStatus::KernelCompilation,
                                                context: format!("SPIR-V: unexpected index type {dt:?} for const value").into(),
                                            });
                                        }
                                    };
                                    const_pool.entry(key).or_insert_with(|| {
                                        let tid = type_cache[&IDX_T];
                                        let cid = asm.id();
                                        let words = const_to_words(&key);
                                        const_entries.push((tid, cid, words));
                                        cid
                                    });
                                }
                            }
                            let idx_type = type_cache[&IDX_T];
                            let counter_ptr_type =
                                push_ptr_type(&mut asm, &mut ptr_cache, &mut type_entries, SC_FUNCTION, idx_type);
                            let counter_var = asm.id();
                            loop_vars.insert(op_id, (counter_ptr_type, counter_var));
                        }
                    }
                    Op::Barrier => {
                        for &val in &[SCOPE_WORKGROUP, SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY] {
                            let key = Constant::U32(val);
                            const_pool.entry(key).or_insert_with(|| {
                                let tid = type_cache[&DType::U32];
                                let cid = asm.id();
                                const_entries.push((tid, cid, vec![val]));
                                cid
                            });
                        }
                    }
                    Op::GPU(ref g)
                        if matches!(g.as_ref(), GPUOp::Shuffle { .. } | GPUOp::ShuffleXor { .. } | GPUOp::SubgroupSync) =>
                    {
                        for &val in &[SCOPE_SUBGROUP, SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY] {
                            let key = Constant::U32(val);
                            const_pool.entry(key).or_insert_with(|| {
                                let tid = type_cache[&DType::U32];
                                let cid = asm.id();
                                const_entries.push((tid, cid, vec![val]));
                                cid
                            });
                        }
                    }
                    Op::PTX(ref p) if matches!(p.as_ref(), PTXOp::Prmt { .. } | PTXOp::Dp4a { .. }) => {
                        for val in [8u32, 12, 15, 16, 24, 128, 255] {
                            let key = Constant::U32(val);
                            const_pool.entry(key).or_insert_with(|| {
                                let tid = type_cache[&DType::U32];
                                let cid = asm.id();
                                const_entries.push((tid, cid, vec![val]));
                                cid
                            });
                        }
                    }
                    _ => {}
                }
                // Track work sizes from Index ops
                if let Op::Range { axis, kind: scope } = self.ops[op_id].op {
                    match scope {
                        RangeKind::Group(_) => {}
                        RangeKind::Local(len) => {
                            if axis < 3 {
                                lws[axis as usize] = lws[axis as usize].max(u64::from(len));
                            }
                        }
                    }
                }
                op_id = self.next_op(op_id);
            }
        }

        // Pre-populate all dtypes (kernel dtypes + internal ones like Bool for loop conditions)
        push_dtype(&mut asm, &mut type_cache, &mut type_entries, DType::Bool);
        // 32-bit integer type used to narrow 64-bit index division/remainder.
        push_dtype(&mut asm, &mut type_cache, &mut type_entries, DType::I32);
        for &(dt, _) in dtypes.values() {
            push_dtype(&mut asm, &mut type_cache, &mut type_entries, dt);
        }
        // Pre-populate pointer types needed during body processing
        let idx_type = type_cache[&IDX_T];
        push_ptr_type(&mut asm, &mut ptr_cache, &mut type_entries, SC_FUNCTION, idx_type);

        // === Push-constant block for scalar variables ===
        // SPIR-V has no by-value kernel params, so Param { kind: Variable } args are
        // exposed through a single push-constant block struct (param order).
        // Layout: std140 scalar alignment (8 for 64-bit types, 4 otherwise),
        // total padded to a multiple of 4. The Vulkan backend mirrors this layout
        // at launch (it must satisfy Vulkan push-constant layout rules).
        let push_constant_var: u32 = if variable_defs.is_empty() {
            0
        } else {
            let mut member_types: Vec<u32> = Vec::with_capacity(variable_defs.len());
            let mut cur: u32 = 0;
            for (idx, &(op_id, dt)) in variable_defs.iter().enumerate() {
                // Bool members are stored as u32 (Vulkan blocks can't contain OpTypeBool)
                let (storage_dt, is_bool) = if dt == DType::Bool { (DType::U32, true) } else { (dt, false) };
                let st = push_dtype(&mut asm, &mut type_cache, &mut type_entries, storage_dt);
                let size = elem_stride(storage_dt) as u32;
                let align = if size >= 8 { 8 } else { 4 };
                cur = cur.next_multiple_of(align);
                member_types.push(st);
                cur += size;
                // Member index constant for OpAccessChain
                let member_const = asm.id();
                const_entries.push((u32_id, member_const, vec![idx as u32]));
                variable_members.insert(op_id, (member_const, st, is_bool));
            }
            let total = cur.next_multiple_of(4).max(4);
            let struct_id = asm.id();
            type_entries.push((OpTypeStruct, struct_id, member_types));
            decorations.push((struct_id, Decoration::DecBlock, vec![]));
            let mut op_id = self.head;
            let mut idx = 0u32;
            let mut off = 0u32;
            while !op_id.is_null() && idx < variable_defs.len() as u32 {
                if let Op::Param { kind: ParamKind::Variable, dtype, .. } = self.at(op_id) {
                    let storage_dt = if *dtype == DType::Bool { DType::U32 } else { *dtype };
                    let size = elem_stride(storage_dt) as u32;
                    let align = if size >= 8 { 8 } else { 4 };
                    off = off.next_multiple_of(align);
                    member_decorations.push((struct_id, idx, Decoration::DecOffset, vec![off]));
                    off += size;
                    idx += 1;
                }
                op_id = self.next_op(op_id);
            }
            debug_assert_eq!(idx, variable_defs.len() as u32);
            debug_assert_eq!(off.next_multiple_of(4).max(4), total);
            let ptr_t = asm.id();
            type_entries.push((OpTypePointer, ptr_t, vec![SC_PUSH_CONSTANT, struct_id]));
            let var = asm.id();
            var_entries.push((ptr_t, var, SC_PUSH_CONSTANT, false));
            global_var_ids.push(var);
            for &(_, dt) in &variable_defs {
                let st =
                    push_dtype(&mut asm, &mut type_cache, &mut type_entries, if dt == DType::Bool { DType::U32 } else { dt });
                push_ptr_type(&mut asm, &mut ptr_cache, &mut type_entries, SC_PUSH_CONSTANT, st);
            }
            var
        };

        // === Builtin variables for Index ops ===
        let needs_global = {
            let mut op_id = self.head;
            let mut found = false;
            let mut steps_op_id = 0usize;
            while !op_id.is_null() {
                steps_op_id += 1;
                if steps_op_id > crate::kernel::MAX_OPS as usize {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "generate_spirv: kernel exceeds the op render limit".into(),
                    });
                }
                if let &Op::Range { .. } = self.at(op_id) {
                    found = true;
                    break;
                }
                op_id = self.next_op(op_id);
            }
            found
        };

        let (wg_id_var, local_inv_var) = if needs_global {
            let wiv = asm.id();
            let liv = asm.id();
            let inp_ptr = asm.id();
            type_entries.push((OpTypePointer, inp_ptr, vec![SC_INPUT, vec3_id]));
            var_entries.push((inp_ptr, wiv, SC_INPUT, true));
            var_entries.push((inp_ptr, liv, SC_INPUT, true));
            decorations.push((wiv, Decoration::DecBuiltIn, vec![BI_WORKGROUP_ID]));
            decorations.push((liv, Decoration::DecBuiltIn, vec![BI_LOCAL_INVOCATION_ID]));
            global_var_ids.push(wiv);
            global_var_ids.push(liv);
            (wiv, liv)
        } else {
            (0, 0)
        };

        // === Phase 2: emit in SPIR-V binary order ===

        // Allocate function ID
        let func_id = asm.id();

        // Entry point: GLCompute %func_id "name" %interfaces...
        let ep_name = format!("k_lws_{}", lws.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("_"),);
        {
            let mut ep_words = vec![EXEC_GL_COMPUTE, func_id];
            let name_bytes: Vec<u8> = ep_name.bytes().chain(std::iter::once(0)).collect();
            for chunk in name_bytes.chunks(4) {
                let mut w = 0u32;
                for (i, &b) in chunk.iter().enumerate() {
                    w |= (b as u32) << (i * 8);
                }
                ep_words.push(w);
            }
            ep_words.extend_from_slice(&global_var_ids);
            let wc = 1 + ep_words.len() as u16;
            asm.words.push((wc as u32) << 16 | OpEntryPoint as u32);
            asm.words.extend_from_slice(&ep_words);
        }

        // Execution mode
        asm.emit(OpExecutionMode, &[func_id, MODE_LOCAL_SIZE, lws[0] as u32, lws[1] as u32, lws[2] as u32]);
        // The default conversion rounding mode is implementation-defined
        // (NVIDIA's Vulkan compiler rounds f32->f16 toward zero); require
        // round-to-nearest-even to match CUDA/C and the host references.
        if dtypes.values().any(|(dt, _)| *dt == DType::F16) {
            asm.emit(OpExecutionMode, &[func_id, MODE_ROUNDING_MODE_RTE, 16]);
        }
        asm.emit(OpExecutionMode, &[func_id, MODE_ROUNDING_MODE_RTE, 32]);
        if dtypes.values().any(|(dt, _)| *dt == DType::F64) {
            asm.emit(OpExecutionMode, &[func_id, MODE_ROUNDING_MODE_RTE, 64]);
        }

        // Annotations
        let annotations_pos = asm.words.len();
        for (var_id, dec, operands) in &decorations {
            let mut args = vec![*var_id, *dec as u32];
            args.extend_from_slice(operands);
            asm.emit(OpDecorate, &args);
        }
        for (struct_id, member, dec, operands) in &member_decorations {
            let mut args = vec![*struct_id, *member, *dec as u32];
            args.extend_from_slice(operands);
            asm.emit(OpMemberDecorate, &args);
        }

        // Types (emit array-length constants inline before OpTypeArray that references them)
        let mut emitted_consts: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for (op, id, operands) in &type_entries {
            if *op == OpTypeArray {
                // OpTypeArray [result_id, element_type, length_const_id]
                if let Some(&len_cid) = operands.get(1)
                    && emitted_consts.insert(len_cid)
                {
                    // Find and emit the constant before the array type that references it
                    for &(ct, cr, ref cw) in &const_entries {
                        if cr == len_cid {
                            asm.emit_typed(OpConstant, ct, cr, cw);
                            break;
                        }
                    }
                }
            }
            asm.emit_type(*op, *id, operands);
        }

        // Remaining constants (not yet emitted inline)
        for &(type_id, result_id, ref words) in &const_entries {
            if emitted_consts.insert(result_id) {
                asm.emit_typed(OpConstant, type_id, result_id, words);
            }
        }
        // Bool constants use dedicated opcodes (OpConstant cannot encode a bool).
        for &(type_id, result_id, value) in &bool_const_entries {
            if emitted_consts.insert(result_id) {
                let op = if value { OpConstantTrue } else { OpConstantFalse };
                asm.emit_typed(op, type_id, result_id, &[]);
            }
        }

        // Global variables (non-Function storage class)
        for &(ptr_type_id, var_id, storage, _is_global) in &var_entries {
            asm.emit(OpVariable, &[ptr_type_id, var_id, storage]);
        }

        // Function type: void()
        let func_type_id = asm.id();
        asm.emit_type(OpTypeFunction, func_type_id, &[void_id]);

        // Function definition
        asm.emit_typed(OpFunction, void_id, func_id, &[FN_CTRL_NONE, func_type_id]);

        // Entry block label
        let entry_label = asm.id();
        asm.emit(OpLabel, &[entry_label]);

        // Function-scope variables (register arrays)
        let mut reg_vars: Map<OpId, u32> = Map::with_capacity_and_hasher(8, BuildHasherDefault::new());
        for (&op_id, &(ptr_type, _elem_type)) in reg_arrays.iter() {
            let var_id = asm.id();
            asm.emit(OpVariable, &[ptr_type, var_id, SC_FUNCTION]);
            reg_vars.insert(op_id, var_id);
        }
        // Loop counters too: all Function-storage OpVariable instructions
        // must be in the entry block (SPIR-V §2.4).
        for &(ptr_type, var_id) in loop_vars.values() {
            asm.emit(OpVariable, &[ptr_type, var_id, SC_FUNCTION]);
        }

        // === Function body: walk kernel ops ===

        // Loop stack: (header_label, merge_label, continue_label, counter_var, length OpId)
        let mut loop_stack: Vec<(u32, u32, u32, u32, OpId)> = Vec::new();
        let mut if_stack: Vec<u32> = Vec::new(); // merge_label
        // Parallels every open Loop: true = boolean (conditional) close.
        let mut scope_is_bool: Vec<bool> = Vec::new();

        {
            let mut op_id = self.head;
            let mut steps_op_id = 0usize;
            while !op_id.is_null() {
                steps_op_id += 1;
                if steps_op_id > crate::kernel::MAX_OPS as usize {
                    return Err(BackendError {
                        status: ErrorStatus::KernelCompilation,
                        context: "generate_spirv: kernel exceeds the op render limit".into(),
                    });
                }
                match self.ops[op_id].op {
                    Op::Source(_) => todo!(),
                    Op::GPU(ref g) => match g.as_ref() {
                        GPUOp::LocalWorkSize(_) | GPUOp::Grid(_) | GPUOp::Params(_) => {
                            todo!("SPIR-V: launch descriptor in kernel body")
                        }
                        GPUOp::Shuffle { value, lane } => {
                            let (res_dt, res_shape) = dtypes[&op_id].clone();
                            let result_type = layout_type_id(
                                &mut asm,
                                &mut type_cache,
                                &mut vec_type_cache,
                                &mut type_entries,
                                res_dt,
                                &res_shape,
                            );
                            let scope_id = const_pool[&Constant::U32(SCOPE_SUBGROUP)];
                            let rid = asm.id();
                            asm.emit_typed(
                                OpGroupNonUniformShuffle,
                                result_type,
                                rid,
                                &[scope_id, spv_values[value], spv_values[lane]],
                            );
                            spv_values.insert(op_id, rid);
                        }
                        GPUOp::ShuffleXor { value, mask } => {
                            let (res_dt, res_shape) = dtypes[&op_id].clone();
                            let result_type = layout_type_id(
                                &mut asm,
                                &mut type_cache,
                                &mut vec_type_cache,
                                &mut type_entries,
                                res_dt,
                                &res_shape,
                            );
                            let scope_id = const_pool[&Constant::U32(SCOPE_SUBGROUP)];
                            let rid = asm.id();
                            asm.emit_typed(
                                OpGroupNonUniformShuffleXor,
                                result_type,
                                rid,
                                &[scope_id, spv_values[value], spv_values[mask]],
                            );
                            spv_values.insert(op_id, rid);
                        }
                        GPUOp::SubgroupSync => {
                            let scope_id = const_pool[&Constant::U32(SCOPE_SUBGROUP)];
                            let sem_id = const_pool[&Constant::U32(SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY)];
                            asm.emit(OpControlBarrier, &[scope_id, scope_id, sem_id]);
                        }
                    },
                    Op::Spirv(_) => todo!(),
                    Op::PTX(ref p) => match p.as_ref() {
                        PTXOp::Prmt { a, b, c } => {
                            let u32_ty = type_cache[&DType::U32];
                            let bool_ty = type_cache[&DType::Bool];
                            let a_id = spv_values[a];
                            let b_id = spv_values[b];
                            let c_id = spv_values[c];
                            let c0 = const_pool[&Constant::U32(0)];
                            let c3 = const_pool[&Constant::U32(3)];
                            let c4 = const_pool[&Constant::U32(4)];
                            let c7 = const_pool[&Constant::U32(7)];
                            let c8 = const_pool[&Constant::U32(8)];
                            let c15 = const_pool[&Constant::U32(15)];
                            let c128 = const_pool[&Constant::U32(128)];
                            let c255 = const_pool[&Constant::U32(255)];
                            let mut out = c0;
                            for (i, shift) in [0u32, 4, 8, 12].into_iter().enumerate() {
                                let sel_raw = asm.id();
                                if shift == 0 {
                                    asm.emit_typed(OpBitwiseAnd, u32_ty, sel_raw, &[c_id, c15]);
                                } else {
                                    let shifted = asm.id();
                                    let sh = const_pool[&Constant::U32(shift)];
                                    asm.emit_typed(OpShiftRightLogical, u32_ty, shifted, &[c_id, sh]);
                                    asm.emit_typed(OpBitwiseAnd, u32_ty, sel_raw, &[shifted, c15]);
                                }
                                let idx = asm.id();
                                asm.emit_typed(OpBitwiseAnd, u32_ty, idx, &[sel_raw, c7]);
                                let hi = asm.id();
                                asm.emit_typed(OpUGreaterThanEqual, bool_ty, hi, &[idx, c4]);
                                let word = asm.id();
                                asm.emit_typed(OpSelect, u32_ty, word, &[hi, b_id, a_id]);
                                let byte_off = asm.id();
                                asm.emit_typed(OpBitwiseAnd, u32_ty, byte_off, &[idx, c3]);
                                let bit_sh = asm.id();
                                asm.emit_typed(OpShiftLeftLogical, u32_ty, bit_sh, &[byte_off, c3]);
                                let byte = asm.id();
                                asm.emit_typed(OpShiftRightLogical, u32_ty, byte, &[word, bit_sh]);
                                asm.emit_typed(OpBitwiseAnd, u32_ty, byte, &[byte, c255]);
                                let sign_bit = asm.id();
                                asm.emit_typed(OpBitwiseAnd, u32_ty, sign_bit, &[byte, c128]);
                                let is_neg = asm.id();
                                asm.emit_typed(OpINotEqual, bool_ty, is_neg, &[sign_bit, c0]);
                                let sign = asm.id();
                                asm.emit_typed(OpSelect, u32_ty, sign, &[is_neg, c255, c0]);
                                let rep_bit = asm.id();
                                asm.emit_typed(OpBitwiseAnd, u32_ty, rep_bit, &[sel_raw, c8]);
                                let rep = asm.id();
                                asm.emit_typed(OpINotEqual, bool_ty, rep, &[rep_bit, c0]);
                                let chosen = asm.id();
                                asm.emit_typed(OpSelect, u32_ty, chosen, &[rep, sign, byte]);
                                let part = asm.id();
                                let out_shift = const_pool[&Constant::U32((i as u32) * 8)];
                                if out_shift == c0 {
                                    asm.emit_typed(OpBitwiseOr, u32_ty, part, &[out, chosen]);
                                } else {
                                    let placed = asm.id();
                                    asm.emit_typed(OpShiftLeftLogical, u32_ty, placed, &[chosen, out_shift]);
                                    asm.emit_typed(OpBitwiseOr, u32_ty, part, &[out, placed]);
                                }
                                out = part;
                            }
                            spv_values.insert(op_id, out);
                        }
                        PTXOp::Dp4a { a, b, c } => {
                            let u32_ty = type_cache[&DType::U32];
                            let i32_ty = type_cache[&DType::I32];
                            let a_id = spv_values[a];
                            let b_id = spv_values[b];
                            let c_id = spv_values[c];
                            let c24 = const_pool[&Constant::U32(24)];
                            let mut acc = asm.id();
                            asm.emit_typed(OpBitcast, i32_ty, acc, &[c_id]);
                            for shift in [0u32, 8, 16, 24] {
                                let shift_id = const_pool[&Constant::U32(shift)];
                                let byte = |asm: &mut Asm, word: u32| -> u32 {
                                    let shifted = asm.id();
                                    if shift == 0 {
                                        asm.emit_typed(OpShiftLeftLogical, u32_ty, shifted, &[word, c24]);
                                    } else {
                                        let right = asm.id();
                                        asm.emit_typed(OpShiftRightLogical, u32_ty, right, &[word, shift_id]);
                                        asm.emit_typed(OpShiftLeftLogical, u32_ty, shifted, &[right, c24]);
                                    }
                                    let bits = asm.id();
                                    asm.emit_typed(OpBitcast, i32_ty, bits, &[shifted]);
                                    let signed = asm.id();
                                    asm.emit_typed(OpShiftRightArithmetic, i32_ty, signed, &[bits, c24]);
                                    signed
                                };
                                let av = byte(&mut asm, a_id);
                                let bv = byte(&mut asm, b_id);
                                let prod = asm.id();
                                asm.emit_typed(OpIMul, i32_ty, prod, &[av, bv]);
                                let sum = asm.id();
                                asm.emit_typed(OpIAdd, i32_ty, sum, &[acc, prod]);
                                acc = sum;
                            }
                            let rid = asm.id();
                            asm.emit_typed(OpBitcast, u32_ty, rid, &[acc]);
                            spv_values.insert(op_id, rid);
                        }
                        PTXOp::VLdMatrix { .. }
                        | PTXOp::LdMatrix { .. }
                        | PTXOp::CvtaShared { .. }
                        | PTXOp::SharedBase { .. }
                        | PTXOp::LdShared { .. }
                        | PTXOp::StShared { .. }
                        | PTXOp::CvtRni { .. }
                        | PTXOp::Bytes(_) => {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: "SPIR-V: device-specific PTX op reached codegen".into(),
                            });
                        }
                    },
                    // A lane vector that reached here was kept by `devectorize`
                    // because the device advertises that width in
                    // `supported_vec_lens`, but this renderer has no vector
                    // access to emit it with. Reject the candidate rather than
                    // abort the run: the autotuner treats a failed candidate as
                    // unrenderable and keeps tuning the rest.
                    Op::Dim { len, .. } => {
                        return Err(BackendError {
                            status: ErrorStatus::KernelCompilation,
                            context: format!(
                                "SPIR-V codegen: lane vector of {len} survives devectorization (supported_vec_lens claims it, the renderer has no vector access)"
                            )
                            .into(),
                        });
                    }
                    // Branchless select: OpSelect copies the winning arm's
                    // bits, so ±inf on the dead side stays dead. The
                    // condition is a Bool value like every comparison result.
                    Op::Select { cond, if_true, if_false } => {
                        let (res_dt, res_shape) = dtypes[&op_id].clone();
                        let result_type =
                            layout_type_id(&mut asm, &mut type_cache, &mut vec_type_cache, &mut type_entries, res_dt, &res_shape);
                        let rid = asm.id();
                        if res_dt == DType::Bool {
                            // Vulkan's SPIR-V environment rejects (llvmpipe) or
                            // crashes (NVIDIA) OpSelect with Bool result type.
                            // Branchless `(cond & t) | (!cond & f)` is the same
                            // value and stays in the logical family.
                            let cond_id = spv_values[&cond];
                            let not_cond = asm.id();
                            asm.emit_typed(OpLogicalNot, result_type, not_cond, &[cond_id]);
                            let a = asm.id();
                            asm.emit_typed(OpLogicalAnd, result_type, a, &[cond_id, spv_values[&if_true]]);
                            let b = asm.id();
                            asm.emit_typed(OpLogicalAnd, result_type, b, &[not_cond, spv_values[&if_false]]);
                            asm.emit_typed(OpLogicalOr, result_type, rid, &[a, b]);
                        } else {
                            asm.emit_typed(
                                OpSelect,
                                result_type,
                                rid,
                                &[spv_values[&cond], spv_values[&if_true], spv_values[&if_false]],
                            );
                        }
                        spv_values.insert(op_id, rid);
                    }
                    Op::TT { .. }
                    | Op::Expand { .. }
                    | Op::Permute { .. }
                    | Op::Flip { .. }
                    | Op::Narrow { .. }
                    | Op::Reshape { .. }
                    | Op::Pad { .. }
                    | Op::Reduce { .. }
                    | Op::Wmma { .. }
                    | Op::After { .. }
                    | Op::ToDevice { .. }
                    | Op::Contiguous { .. }
                    | Op::Program { .. }
                    | Op::Kernel(_) => {
                        return Err(BackendError {
                            status: ErrorStatus::KernelCompilation,
                            context: "SPIR-V: unexpected kernel op (should be unfolded)".into(),
                        });
                    }
                    // Graph-only marker, erased at kernelization: reaching
                    // codegen means the kernelizer failed to erase it.
                    Op::Detach { .. } => {
                        return Err(BackendError {
                            status: ErrorStatus::KernelCompilation,
                            context: "SPIR-V: Detach should be erased at kernelization".into(),
                        });
                    }
                    Op::Stack { ref ops } => {
                        let (dt, shape) = dtypes[&op_id].clone();
                        let result_type =
                            layout_type_id(&mut asm, &mut type_cache, &mut vec_type_cache, &mut type_entries, dt, &shape);
                        let rid = asm.id();
                        let operands: Vec<u32> = ops.iter().map(|x| spv_values[x]).collect();
                        asm.emit_typed(OpCompositeConstruct, result_type, rid, &operands);
                        spv_values.insert(op_id, rid);
                    }
                    Op::Index { vec, idx } => {
                        let scalar_type = push_dtype(&mut asm, &mut type_cache, &mut type_entries, dtypes[&op_id].0);
                        let rid = asm.id();
                        asm.emit_typed(OpCompositeExtract, scalar_type, rid, &[spv_values[&vec], idx as u32]);
                        spv_values.insert(op_id, rid);
                    }
                    Op::Const(_) => {
                        // Already emitted in pass 1
                    }
                    Op::Param { kind, .. } => {
                        // Already declared as module-level variable. Scalar
                        // Variables additionally load here so every later
                        // use resolves through spv_values (the OpenCL
                        // register-copy pattern). Params precede
                        // their uses; the layout pre-pass ran first, so the
                        // member is present.
                        if matches!(kind, ParamKind::Variable)
                            && let Some(&(member_const, storage_type, is_bool)) = variable_members.get(&op_id)
                        {
                            let elem_ptr =
                                push_ptr_type(&mut asm, &mut ptr_cache, &mut type_entries, SC_PUSH_CONSTANT, storage_type);
                            let access = asm.id();
                            asm.emit_typed(OpAccessChain, elem_ptr, access, &[push_constant_var, member_const]);
                            let loaded = asm.id();
                            asm.emit_typed(OpLoad, storage_type, loaded, &[access]);
                            if is_bool {
                                // Bool stored as u32; compare != 0 to recover the boolean.
                                let bool_type = push_dtype(&mut asm, &mut type_cache, &mut type_entries, DType::Bool);
                                let bool_val = asm.id();
                                asm.emit_typed(OpINotEqual, bool_type, bool_val, &[loaded, const_u32_0]);
                                spv_values.insert(op_id, bool_val);
                            } else {
                                spv_values.insert(op_id, loaded);
                            }
                        }
                    }
                    Op::Storage { scope, .. } => {
                        match scope {
                            MemScope::Circular => unreachable!(),
                            MemScope::Global | MemScope::Local => {
                                // Already declared as module-level variable
                            }
                            MemScope::Register => {
                                // Variable was emitted at function entry
                            }
                        }
                    }
                    Op::Copy { .. } => {
                        todo!("Copy lowering for SPIR-V (tenstorrent phase)");
                    }
                    Op::Load { src: x, src_idx: index } => {
                        let access_shape = self.shape(op_id);
                        if !access_shape.is_empty() {
                            todo!("SPIR-V Load vector/tile via bytes (tenstorrent phase)");
                        }
                        let elem_dt = dtypes[&x].0;
                        let (base_ptr, element_ptr_type, is_storage_buffer, push_member) =
                            if let Some(&(member_const, storage_type, _)) = variable_members.get(&x) {
                                let elem_ptr =
                                    push_ptr_type(&mut asm, &mut ptr_cache, &mut type_entries, SC_PUSH_CONSTANT, storage_type);
                                (push_constant_var, elem_ptr, false, Some(member_const))
                            } else if let Some(&var_id) = spv_variables.get(&x) {
                                let is_local = matches!(self.at(x), &Op::Storage { scope: MemScope::Local, .. });
                                let sc = if is_local { SC_WORKGROUP } else { SC_STORAGE_BUFFER };
                                let is_bool_buf = bool_buffers.contains(&x) && !is_local;
                                let storage_type = if is_bool_buf {
                                    u8_id.unwrap()
                                } else {
                                    push_dtype(&mut asm, &mut type_cache, &mut type_entries, elem_dt)
                                };
                                let elem_ptr = push_ptr_type(&mut asm, &mut ptr_cache, &mut type_entries, sc, storage_type);
                                (var_id, elem_ptr, !is_local, None)
                            } else if let Some(&var_id) = reg_vars.get(&x) {
                                let scalar_type = push_dtype(&mut asm, &mut type_cache, &mut type_entries, elem_dt);
                                let elem_ptr =
                                    push_ptr_type(&mut asm, &mut ptr_cache, &mut type_entries, SC_FUNCTION, scalar_type);
                                (var_id, elem_ptr, false, None)
                            } else {
                                return Err(BackendError {
                                    status: ErrorStatus::KernelCompilation,
                                    context: "SPIR-V: Load from unknown variable".into(),
                                });
                            };
                        let access = asm.id();
                        if is_storage_buffer {
                            let index_id = spv_values[&index];
                            asm.emit_typed(OpAccessChain, element_ptr_type, access, &[base_ptr, const_u32_0, index_id]);
                        } else if let Some(member_const) = push_member {
                            // Push-constant scalar variable: member access ignores the index.
                            asm.emit_typed(OpAccessChain, element_ptr_type, access, &[base_ptr, member_const]);
                        } else {
                            let index_id = spv_values[&index];
                            asm.emit_typed(OpAccessChain, element_ptr_type, access, &[base_ptr, index_id]);
                        }
                        let load_dt = dtypes[&op_id].0;
                        let result_type = layout_type_id(
                            &mut asm,
                            &mut type_cache,
                            &mut vec_type_cache,
                            &mut type_entries,
                            load_dt,
                            &access_shape,
                        );
                        let is_local = matches!(self.at(x), &Op::Storage { scope: MemScope::Local, .. });
                        let is_bool_buf = bool_buffers.contains(&x) && !is_local;
                        let loaded = asm.id();
                        let load_type = if let Some(&(_, storage_type, true)) = variable_members.get(&x) {
                            storage_type
                        } else if is_bool_buf {
                            u8_id.unwrap()
                        } else {
                            result_type
                        };
                        asm.emit_typed(OpLoad, load_type, loaded, &[access]);
                        if let Some(&(_, _, true)) = variable_members.get(&x) {
                            // Bool stored as u32; compare != 0 to recover the boolean
                            let bool_val = asm.id();
                            asm.emit_typed(OpINotEqual, result_type, bool_val, &[loaded, const_u32_0]);
                            spv_values.insert(op_id, bool_val);
                        } else if is_bool_buf {
                            let bool_val = asm.id();
                            asm.emit_typed(OpINotEqual, result_type, bool_val, &[loaded, const_u8_0.unwrap()]);
                            spv_values.insert(op_id, bool_val);
                        } else {
                            spv_values.insert(op_id, loaded);
                        }
                    }
                    Op::Store { dst: dst_buf, dst_idx: index, src: x } => {
                        let access_shape = self.shape(op_id);
                        if !access_shape.is_empty() {
                            todo!("SPIR-V Store vector/tile via bytes (tenstorrent phase)");
                        }
                        if variable_members.contains_key(&dst_buf) {
                            todo!("SPIR-V Store to push-constant Variable (tenstorrent phase)");
                        }
                        let val_id = spv_values[&x];
                        // Compose the element access pointer inline.
                        let elem_dt = dtypes[&dst_buf].0;
                        let (base_ptr, element_ptr_type, is_storage_buffer, _push_member) = if let Some(&var_id) =
                            spv_variables.get(&dst_buf)
                        {
                            let is_local = matches!(self.at(dst_buf), &Op::Storage { scope: MemScope::Local, .. });
                            let sc = if is_local { SC_WORKGROUP } else { SC_STORAGE_BUFFER };
                            let is_bool_dst = bool_buffers.contains(&dst_buf) && !is_local;
                            let storage_type = if is_bool_dst {
                                u8_id.unwrap()
                            } else {
                                push_dtype(&mut asm, &mut type_cache, &mut type_entries, elem_dt)
                            };
                            let elem_ptr = push_ptr_type(&mut asm, &mut ptr_cache, &mut type_entries, sc, storage_type);
                            (var_id, elem_ptr, !is_local, None::<u32>)
                        } else if let Some(&var_id) = reg_vars.get(&dst_buf) {
                            let scalar_type = push_dtype(&mut asm, &mut type_cache, &mut type_entries, elem_dt);
                            let elem_ptr = push_ptr_type(&mut asm, &mut ptr_cache, &mut type_entries, SC_FUNCTION, scalar_type);
                            (var_id, elem_ptr, false, None::<u32>)
                        } else {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: "SPIR-V: Store to unknown variable".into(),
                            });
                        };
                        let access = asm.id();
                        if is_storage_buffer {
                            let index_id = spv_values[&index];
                            asm.emit_typed(OpAccessChain, element_ptr_type, access, &[base_ptr, const_u32_0, index_id]);
                        } else {
                            let index_id = spv_values[&index];
                            asm.emit_typed(OpAccessChain, element_ptr_type, access, &[base_ptr, index_id]);
                        }
                        let is_local = matches!(self.at(dst_buf), &Op::Storage { scope: MemScope::Local, .. });
                        let is_bool_dst = bool_buffers.contains(&dst_buf) && !is_local;
                        let store_val = if is_bool_dst {
                            let u8_tmp = asm.id();
                            asm.emit_typed(OpSelect, u8_id.unwrap(), u8_tmp, &[val_id, const_u8_1.unwrap(), const_u8_0.unwrap()]);
                            u8_tmp
                        } else {
                            val_id
                        };
                        asm.emit(OpStore, &[access, store_val]);
                    }
                    Op::Cast { x, dtype } => {
                        let src_type = dtypes[&x].0;
                        if src_type == dtype {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: format!(
                                    "SPIR-V: same-type cast {src_type:?} at {op_id:?}, const folding should have removed it"
                                )
                                .into(),
                            });
                        }
                        let src_id = spv_values[&x];
                        let dst_type = dtype;
                        let (_, shape) = dtypes[&op_id].clone();
                        let result_type =
                            layout_type_id(&mut asm, &mut type_cache, &mut vec_type_cache, &mut type_entries, dst_type, &shape);

                        let rid = asm.id();
                        if src_type == DType::Bool && dst_type.is_float() {
                            let u32_type = emit_type(&mut asm, &mut type_cache, DType::U32);
                            let (u32_one, u32_zero) = cast_u32_consts[&op_id];
                            let int_tmp = asm.id();
                            asm.emit_typed(OpSelect, u32_type, int_tmp, &[src_id, u32_one, u32_zero]);
                            asm.emit_typed(OpConvertUToF, result_type, rid, &[int_tmp]);
                        } else if src_type == DType::Bool
                            && (dst_type == DType::U32
                                || dst_type == DType::I32
                                || dst_type == DType::U64
                                || dst_type == DType::I64
                                || dst_type == DType::U16
                                || dst_type == DType::I16
                                || dst_type == DType::U8
                                || dst_type == DType::I8)
                        {
                            let (one_cid, zero_cid) = cast_u32_consts[&op_id];
                            let (true_val, false_val) = match shape.as_slice() {
                                [n] => {
                                    let n = u16::try_from(*n).expect("SPIR-V: vector width is not a u16") as usize;
                                    let mut broadcast = |val: u32| -> u32 {
                                        let components = vec![val; n];
                                        let b = asm.id();
                                        asm.emit_typed(OpCompositeConstruct, result_type, b, &components);
                                        b
                                    };
                                    (broadcast(one_cid), broadcast(zero_cid))
                                }
                                _ => (one_cid, zero_cid),
                            };
                            asm.emit_typed(OpSelect, result_type, rid, &[src_id, true_val, false_val]);
                        } else if dst_type == DType::Bool
                            && (src_type == DType::U32
                                || src_type == DType::I32
                                || src_type == DType::U64
                                || src_type == DType::I64
                                || src_type == DType::U16
                                || src_type == DType::I16
                                || src_type == DType::U8
                                || src_type == DType::I8)
                        {
                            let (zero_cid, _) = cast_u32_consts[&op_id];
                            asm.emit_typed(OpINotEqual, result_type, rid, &[src_id, zero_cid]);
                        } else {
                            let op = cast_op(src_type, dst_type)?;
                            asm.emit_typed(op, result_type, rid, &[src_id]);
                        }
                        spv_values.insert(op_id, rid);
                    }
                    Op::Bitcast { x, dtype } => {
                        let src_type = dtypes[&x].0;
                        if src_type == dtype {
                            return Err(BackendError {
                                status: ErrorStatus::KernelCompilation,
                                context: format!("SPIR-V: same-type bitcast {src_type:?}, const folding should have removed it")
                                    .into(),
                            });
                        }
                        let src_id = spv_values[&x];
                        let dst_type = dtype;
                        let (_, shape) = dtypes[&op_id].clone();
                        let result_type =
                            layout_type_id(&mut asm, &mut type_cache, &mut vec_type_cache, &mut type_entries, dst_type, &shape);

                        let rid = asm.id();
                        // OpBitcast requires numeric (non-bool) types. Bool's
                        // representation is 0/1, so a value-based translation is an
                        // exact bit reinterpretation: true -> 1, bits != 0 -> true.
                        if dst_type == DType::Bool {
                            let src_scalar = emit_type(&mut asm, &mut type_cache, src_type);
                            let zero_cid = asm.id();
                            let zero_words = match src_type.bit_size() {
                                64 => vec![0u32, 0u32],
                                _ => vec![0u32],
                            };
                            const_entries.push((src_scalar, zero_cid, zero_words));
                            asm.emit_typed(OpINotEqual, result_type, rid, &[src_id, zero_cid]);
                        } else if src_type == DType::Bool {
                            let dst_scalar = emit_type(&mut asm, &mut type_cache, dst_type);
                            let one_cid = asm.id();
                            let zero_cid = asm.id();
                            let one_words = match dst_type.bit_size() {
                                64 => vec![1u32, 0u32],
                                _ => vec![1u32],
                            };
                            let zero_words = match dst_type.bit_size() {
                                64 => vec![0u32, 0u32],
                                _ => vec![0u32],
                            };
                            const_entries.push((dst_scalar, one_cid, one_words));
                            const_entries.push((dst_scalar, zero_cid, zero_words));
                            asm.emit_typed(OpSelect, result_type, rid, &[src_id, one_cid, zero_cid]);
                        } else {
                            asm.emit_typed(OpBitcast, result_type, rid, &[src_id]);
                        }
                        spv_values.insert(op_id, rid);
                    }
                    Op::Unary { x, uop } => {
                        let src_id = spv_values[&x];
                        let (dt, shape) = dtypes[&x].clone();
                        let result_type =
                            layout_type_id(&mut asm, &mut type_cache, &mut vec_type_cache, &mut type_entries, dt, &shape);
                        let rid = asm.id();

                        match uop {
                            UOp::Neg => {
                                if dt.is_float() {
                                    asm.emit_typed(OpFNegate, result_type, rid, &[src_id]);
                                } else {
                                    asm.emit_typed(OpSNegate, result_type, rid, &[src_id]);
                                }
                            }
                            UOp::BitNot => {
                                asm.emit_typed(OpNot, result_type, rid, &[src_id]);
                            }
                            UOp::Not => {
                                asm.emit_typed(OpLogicalNot, result_type, rid, &[src_id]);
                            }
                            UOp::Exp2 => {
                                asm.emit_typed(OpExtInst, result_type, rid, &[glsl_set, glsl::Exp2, src_id]);
                            }
                            UOp::Log2 => {
                                asm.emit_typed(OpExtInst, result_type, rid, &[glsl_set, glsl::Log2, src_id]);
                            }
                            UOp::Reciprocal => {
                                let one = const_pool[&float_one(dt)];
                                asm.emit_typed(OpFDiv, result_type, rid, &[one, src_id]);
                            }
                            UOp::Sqrt => {
                                asm.emit_typed(OpExtInst, result_type, rid, &[glsl_set, glsl::Sqrt, src_id]);
                            }
                            UOp::Rsqrt => {
                                asm.emit_typed(OpExtInst, result_type, rid, &[glsl_set, glsl::InverseSqrt, src_id]);
                            }
                            UOp::Sin => {
                                asm.emit_typed(OpExtInst, result_type, rid, &[glsl_set, glsl::Sin, src_id]);
                            }
                            UOp::Cos => {
                                asm.emit_typed(OpExtInst, result_type, rid, &[glsl_set, glsl::Cos, src_id]);
                            }
                            UOp::Floor => {
                                asm.emit_typed(OpExtInst, result_type, rid, &[glsl_set, glsl::Floor, src_id]);
                            }
                            UOp::Trunc => {
                                asm.emit_typed(OpExtInst, result_type, rid, &[glsl_set, glsl::Trunc, src_id]);
                            }
                            UOp::RoundNEven => {
                                asm.emit_typed(OpExtInst, result_type, rid, &[glsl_set, glsl::RoundEven, src_id]);
                            }
                            UOp::Abs => {
                                if dt.is_float() {
                                    asm.emit_typed(OpExtInst, result_type, rid, &[glsl_set, glsl::FAbs, src_id]);
                                } else if dt.is_uint() {
                                    spv_values.insert(op_id, src_id);
                                    continue;
                                } else {
                                    // Signed int abs: (x < 0) ? -x : x
                                    let zero = const_pool[&dt.zero_constant()];
                                    let bool_type = emit_type(&mut asm, &mut type_cache, DType::Bool);
                                    let cmp = asm.id();
                                    asm.emit_typed(OpSLessThan, bool_type, cmp, &[src_id, zero]);
                                    let neg = asm.id();
                                    asm.emit_typed(OpSNegate, result_type, neg, &[src_id]);
                                    asm.emit_typed(OpSelect, result_type, rid, &[cmp, neg, src_id]);
                                }
                            }
                        }
                        spv_values.insert(op_id, rid);
                    }
                    Op::Binary { x, y, bop } => {
                        let x_id = spv_values[&x];
                        let y_id = spv_values[&y];
                        let dt = dtypes[&x].0;
                        let (res_dt, res_shape) = dtypes[&op_id].clone();
                        let result_type =
                            layout_type_id(&mut asm, &mut type_cache, &mut vec_type_cache, &mut type_entries, res_dt, &res_shape);
                        let rid = asm.id();

                        // NVIDIA's Vulkan compiler miscompiles 64-bit integer
                        // division/remainder in loop bodies (wrong values once
                        // an accumulator is carried). Index arithmetic is
                        // non-negative and bounded by work sizes, so perform
                        // it in 32 bits and widen the result back to IDX_T.
                        if dt == IDX_T && res_dt == IDX_T && res_shape.is_empty() && matches!(bop, BOp::Div | BOp::Mod) {
                            let i32_type = type_cache[&DType::I32];
                            let x32 = asm.id();
                            asm.emit_typed(OpSConvert, i32_type, x32, &[x_id]);
                            let y32 = asm.id();
                            asm.emit_typed(OpSConvert, i32_type, y32, &[y_id]);
                            let r32 = asm.id();
                            let op = if bop == BOp::Div { OpSDiv } else { OpSRem };
                            asm.emit_typed(op, i32_type, r32, &[x32, y32]);
                            asm.emit_typed(OpSConvert, result_type, rid, &[r32]);
                            spv_values.insert(op_id, rid);
                            op_id = self.next_op(op_id);
                            continue;
                        }

                        let (float_op, int_op, _): (Option<OpCode>, Option<OpCode>, Option<OpCode>) = match bop {
                            BOp::Add => (Some(OpFAdd), Some(OpIAdd), None),
                            BOp::Sub => (Some(OpFSub), Some(OpISub), None),
                            BOp::Mul => (Some(OpFMul), Some(OpIMul), None),
                            BOp::Div => (
                                Some(OpFDiv),
                                if dt.is_float() {
                                    None
                                } else if dt.is_int() {
                                    Some(OpSDiv)
                                } else {
                                    Some(OpUDiv)
                                },
                                None,
                            ),
                            BOp::Pow => {
                                asm.emit_typed(OpExtInst, result_type, rid, &[glsl_set, glsl::Pow, x_id, y_id]);
                                (None, None, None)
                            }
                            BOp::Mod => (Some(OpFMod), if dt.is_uint() { Some(OpUMod) } else { None }, None),

                            BOp::Cmplt => (
                                Some(OpFOrdLessThan),
                                if dt.is_float() {
                                    None
                                } else if matches!(dt, DType::I8 | DType::I16 | DType::I32 | DType::I64) {
                                    Some(OpSLessThan)
                                } else {
                                    Some(OpULessThan)
                                },
                                None,
                            ),
                            BOp::Cmpgt => (
                                Some(OpFOrdGreaterThan),
                                if dt.is_float() {
                                    None
                                } else if matches!(dt, DType::I8 | DType::I16 | DType::I32 | DType::I64) {
                                    Some(OpSGreaterThan)
                                } else {
                                    Some(OpUGreaterThan)
                                },
                                None,
                            ),
                            BOp::Cmpge => (
                                Some(OpFOrdGreaterThanEqual),
                                if dt.is_float() {
                                    None
                                } else if matches!(dt, DType::I8 | DType::I16 | DType::I32 | DType::I64) {
                                    Some(OpSGreaterThanEqual)
                                } else {
                                    Some(OpUGreaterThanEqual)
                                },
                                None,
                            ),
                            BOp::Cmple => (
                                Some(OpFOrdLessThanEqual),
                                if dt.is_float() {
                                    None
                                } else if matches!(dt, DType::I8 | DType::I16 | DType::I32 | DType::I64) {
                                    Some(OpSLessThanEqual)
                                } else {
                                    Some(OpULessThanEqual)
                                },
                                None,
                            ),
                            BOp::Max => {
                                if dt.is_float() {
                                    asm.emit_typed(OpExtInst, result_type, rid, &[glsl_set, glsl::FMax, x_id, y_id]);
                                } else {
                                    let cmp = asm.id();
                                    let cmp_type = emit_type(&mut asm, &mut type_cache, DType::Bool);
                                    if matches!(dt, DType::I8 | DType::I16 | DType::I32 | DType::I64) {
                                        asm.emit_typed(OpSGreaterThan, cmp_type, cmp, &[x_id, y_id]);
                                    } else {
                                        asm.emit_typed(OpUGreaterThan, cmp_type, cmp, &[x_id, y_id]);
                                    }
                                    asm.emit_typed(OpSelect, result_type, rid, &[cmp, x_id, y_id]);
                                }
                                (None, None, None)
                            }
                            BOp::Or => (None, None, Some(OpNot)), // handled differently
                            BOp::And => (None, None, Some(OpNot)),
                            BOp::BitXor => (None, Some(OpBitwiseXOr), None),
                            BOp::BitOr => (None, Some(OpBitwiseOr), None),
                            BOp::BitAnd => (None, Some(OpBitwiseAnd), None),
                            BOp::BitShiftLeft => (None, Some(OpShiftLeftLogical), None),
                            BOp::BitShiftRight => (None, Some(OpShiftRightLogical), None),
                            BOp::NotEq => (Some(OpFOrdNotEqual), Some(OpINotEqual), None),
                            BOp::Eq => (Some(OpFOrdEqual), Some(OpIEqual), None),
                        };

                        if dt == DType::Bool {
                            // Bool algebra uses the Logical family (bitwise ops are integer-only).
                            let op = match bop {
                                BOp::Or => OpLogicalOr,
                                BOp::And => OpLogicalAnd,
                                BOp::Eq => OpLogicalEqual,
                                BOp::NotEq => OpLogicalNotEqual,
                                _ => {
                                    return Err(BackendError {
                                        status: ErrorStatus::KernelCompilation,
                                        context: format!("SPIR-V: unsupported bool binary op {bop:?}").into(),
                                    });
                                }
                            };
                            asm.emit_typed(op, result_type, rid, &[x_id, y_id]);
                        } else if dt.is_float() {
                            if let Some(op) = float_op {
                                asm.emit_typed(op, result_type, rid, &[x_id, y_id]);
                            }
                        } else if bop == BOp::Mod && int_op.is_none() {
                            // Signed C-style remainder, avoiding OpSRem (NVIDIA
                            // Vulkan miscompiles it). Truncating division makes
                            // `x - (x / y) * y` exactly `x % y`.
                            let q = asm.id();
                            asm.emit_typed(OpSDiv, result_type, q, &[x_id, y_id]);
                            let p = asm.id();
                            asm.emit_typed(OpIMul, result_type, p, &[q, y_id]);
                            asm.emit_typed(OpISub, result_type, rid, &[x_id, p]);
                        } else if let Some(op) = int_op {
                            asm.emit_typed(op, result_type, rid, &[x_id, y_id]);
                        }
                        if dt.is_float() && matches!(bop, BOp::Add | BOp::Sub | BOp::Mul | BOp::Div | BOp::Mod) {
                            late_decorations.push((rid, Decoration::DecNoContraction));
                        }
                        spv_values.insert(op_id, rid);
                    }

                    Op::Range { axis, kind: scope, .. } => {
                        let result_type = emit_type(&mut asm, &mut type_cache, IDX_T);
                        let loaded = asm.id();
                        match scope {
                            RangeKind::Group(_) => asm.emit_typed(OpLoad, vec3_id, loaded, &[wg_id_var]),
                            RangeKind::Local(_) => asm.emit_typed(OpLoad, vec3_id, loaded, &[local_inv_var]),
                        }
                        let elem = asm.id();
                        asm.emit_typed(OpCompositeExtract, u32_id, elem, &[loaded, axis]);
                        if IDX_T == DType::U32 {
                            spv_values.insert(op_id, elem);
                        } else {
                            let widened = asm.id();
                            let op = OpUConvert;
                            asm.emit_typed(op, result_type, widened, &[elem]);
                            spv_values.insert(op_id, widened);
                        }
                    }
                    Op::Loop { len } => {
                        // Boolean length = conditional (the old `If`).
                        if dtypes[&len].0 == DType::Bool {
                            let cond_id = spv_values[&len];
                            let true_block = asm.id();
                            let merge = asm.id();

                            asm.emit(OpSelectionMerge, &[merge, SELECT_CTRL_NONE]);
                            asm.emit(OpBranchConditional, &[cond_id, true_block, merge]);

                            // True block
                            asm.emit(OpLabel, &[true_block]);
                            if_stack.push(merge);
                            scope_is_bool.push(true);
                        } else {
                            scope_is_bool.push(false);
                            let header = asm.id();
                            let body = asm.id();
                            let continue_lbl = asm.id();
                            let merge = asm.id();
                            let idx_type = emit_type(&mut asm, &mut type_cache, IDX_T);

                            // Pre-header: counter var was declared in the
                            // entry block; store 0 and branch to header.
                            let (_, counter_var) = loop_vars[&op_id];
                            let zero = const_pool[&Constant::idx(0)];
                            asm.emit(OpStore, &[counter_var, zero]);
                            asm.emit(OpBranch, &[header]);

                            // Header (loop continue target)
                            asm.emit(OpLabel, &[header]);
                            asm.emit(OpLoopMerge, &[merge, continue_lbl, LOOP_CTRL_NONE]);
                            asm.emit(OpBranch, &[body]);

                            // Body block
                            asm.emit(OpLabel, &[body]);

                            // Load current counter value (this is the Loop op's SSA value)
                            let counter_val = asm.id();
                            asm.emit_typed(OpLoad, idx_type, counter_val, &[counter_var]);
                            spv_values.insert(op_id, counter_val);

                            loop_stack.push((header, merge, continue_lbl, counter_var, len));
                        }
                    }
                    Op::EndLoop => {
                        // Boolean loops close like the old `EndIf`.
                        if scope_is_bool.pop() == Some(true) {
                            let merge = if_stack.pop().unwrap();
                            asm.emit(OpBranch, &[merge]);
                            asm.emit(OpLabel, &[merge]);
                        } else {
                            let (header, merge, continue_lbl, counter_var, len) = loop_stack.pop().unwrap();
                            let idx_type = emit_type(&mut asm, &mut type_cache, IDX_T);

                            // Branch to continue block
                            asm.emit(OpBranch, &[continue_lbl]);

                            // Continue block: load, increment, store, check
                            asm.emit(OpLabel, &[continue_lbl]);
                            let old = asm.id();
                            asm.emit_typed(OpLoad, idx_type, old, &[counter_var]);
                            let one = const_pool[&Constant::idx(1)];
                            let inc = asm.id();
                            asm.emit_typed(OpIAdd, idx_type, inc, &[old, one]);
                            asm.emit(OpStore, &[counter_var, inc]);

                            // Check if counter < len
                            let len_id = match self.resolve_const(len).and_then(crate::dtype::Constant::as_dim) {
                                Some(len) => const_pool[&Constant::idx(len)],
                                None => spv_values[&len],
                            };
                            let cmp_type = emit_type(&mut asm, &mut type_cache, DType::Bool);
                            let cmp = asm.id();
                            asm.emit_typed(OpULessThan, cmp_type, cmp, &[inc, len_id]);
                            asm.emit(OpBranchConditional, &[cmp, header, merge]);

                            // Merge block
                            asm.emit(OpLabel, &[merge]);
                        }
                    }
                    Op::Barrier => {
                        let scope_id = const_pool[&Constant::U32(SCOPE_WORKGROUP)];
                        let sem_id = const_pool[&Constant::U32(SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY)];
                        asm.emit(OpControlBarrier, &[scope_id, scope_id, sem_id]);
                    }
                    Op::Placement { .. } | Op::Tensor { .. } | Op::Variable(_) => {
                        todo!("runtime-only op reached SPIR-V codegen")
                    }
                }
                op_id = self.next_op(op_id);
            }
        }

        // Return and end function
        asm.emit(OpReturn, &[]);
        asm.emit(OpFunctionEnd, &[]);

        // Insert NoContraction decorations learned while emitting the body
        // into the annotations section (which precedes types and functions).
        if !late_decorations.is_empty() {
            let mut words = Vec::with_capacity(late_decorations.len() * 3);
            for &(id, dec) in &late_decorations {
                words.push((3u32) << 16 | OpCode::OpDecorate as u32);
                words.push(id);
                words.push(dec as u32);
            }
            asm.words.splice(annotations_pos..annotations_pos, words);
        }

        // Set bound
        asm.set_bound();

        if gws_vec.len() > 3 {
            return Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: format!("spirv render: grid rank {} exceeds 3D", gws_vec.len()).into(),
            });
        }
        let mut gws = [GwsDim::Const(1), GwsDim::Const(1), GwsDim::Const(1)];
        for (i, g) in gws_vec.into_iter().enumerate() {
            gws[i] = g;
        }
        let lws = [lws[0] as u32, lws[1] as u32, lws[2] as u32];
        if lws.iter().map(|&x| u64::from(x)).product::<u64>() > u64::from(self.dev_info().max_local_threads) {
            return Err(BackendError { status: ErrorStatus::KernelCompilation, context: "Invalid local work size.".into() });
        }
        let mut params = Vec::new();
        let mut op_id = self.head;
        while !op_id.is_null() {
            if let Op::Param { kind, .. } = self.ops[op_id].op {
                params.push(kind);
            }
            op_id = self.next_op(op_id);
        }
        // Push-constant block layout from the `Variable` params (same
        // std140-scalar layout the Vulkan launcher writes): the worker only
        // ever sees the descriptor, so this is computed here.
        let mut push_cur: u32 = 0;
        let mut push_vars = 0u32;
        let mut op_id = self.head;
        let mut steps_op_id = 0usize;
        while !op_id.is_null() {
            steps_op_id += 1;
            if steps_op_id > crate::kernel::MAX_OPS as usize {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: "render_spirv: kernel exceeds the op render limit".into(),
                });
            }
            if let Op::Param { dtype, kind: ParamKind::Variable, .. } = self.at(op_id) {
                let storage_bits = if *dtype == DType::Bool { 32 } else { dtype.bit_size() };
                let size = storage_bits as u32 / 8;
                let align = if size >= 8 { 8 } else { 4 };
                push_cur = push_cur.next_multiple_of(align);
                push_cur += size;
                push_vars += 1;
            }
            op_id = self.next_op(op_id);
        }
        let push_constants_size = if push_vars == 0 {
            0
        } else {
            push_cur.next_multiple_of(4).max(4)
        };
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
        rendered.push_back(Op::Spirv(Box::new(SpirvOp::WordBytes(asm.words.into_boxed_slice()))));
        rendered.push_back(Op::Spirv(Box::new(SpirvOp::PushConstants(push_constants_size))));
        Ok(rendered)
    }
}

fn cast_op(src: DType, dst: DType) -> Result<OpCode, BackendError> {
    use DType::*;
    use OpCode::*;
    if src == Bool || dst == Bool {
        return match (src, dst) {
            (Bool, I32) | (Bool, U32) | (I32, Bool) | (U32, Bool) => Ok(OpBitcast),
            _ => Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: format!("Bool cast not handled upstream: {src:?} -> {dst:?}").into(),
            }),
        };
    }
    if dst.is_float() {
        return Ok(if src.is_float() {
            OpFConvert
        } else if src.is_uint() {
            OpConvertUToF
        } else {
            OpConvertSToF
        });
    }
    if dst.is_int() || dst.is_uint() {
        return Ok(if src.is_float() {
            if dst.is_uint() { OpConvertFToU } else { OpConvertFToS }
        } else if src.is_uint() {
            OpUConvert
        } else {
            OpSConvert
        });
    }
    Ok(if bit_size(src) == bit_size(dst) {
        OpBitcast
    } else {
        OpUConvert
    })
}

fn const_to_words(c: &Constant) -> Vec<u32> {
    match *c {
        Constant::U8(x) => vec![x as u32],
        Constant::U16(x) => vec![x as u32],
        Constant::U32(x) => vec![x],
        Constant::U64(x) => {
            let v = u64::from_le_bytes(x);
            vec![v as u32, (v >> 32) as u32]
        }
        Constant::I8(x) => vec![x as u32],
        Constant::I16(x) => vec![x as u32],
        Constant::I32(x) => vec![x as u32],
        Constant::I64(x) => {
            let v = i64::from_le_bytes(x);
            vec![v as u32, (v >> 32) as u32]
        }
        Constant::F16(x) => vec![u16::from_le_bytes(x) as u32],
        Constant::BF16(x) => vec![u16::from_le_bytes(x) as u32],
        Constant::F8E4M3(x) | Constant::F8E5M2(x) => vec![x as u32],
        Constant::F32(x) => vec![u32::from_le_bytes(x)],
        Constant::F64(x) => vec![
            u32::from_le_bytes(x[..4].try_into().unwrap()),
            u32::from_le_bytes(x[4..].try_into().unwrap()),
        ],
        Constant::Bool(x) => vec![x as u32],
    }
}

fn float_one(dt: DType) -> Constant {
    dt.one_constant()
}

fn bit_size(dt: DType) -> u32 {
    match dt {
        DType::Bool => 8,
        DType::I8 | DType::U8 | DType::F8E4M3 | DType::F8E5M2 => 8,
        DType::I16 | DType::U16 | DType::F16 | DType::BF16 => 16,
        DType::I32 | DType::U32 | DType::F32 => 32,
        DType::I64 | DType::U64 | DType::F64 => 64,
    }
}

// ---------- Debug disassembly (viz) ----------

#[cfg(feature = "viz")]
fn storage_class_name(sc: u32) -> &'static str {
    match sc {
        0 => "UniformConstant",
        1 => "Input",
        2 => "Uniform",
        3 => "Output",
        4 => "Workgroup",
        5 => "CrossWorkgroup",
        6 => "Private",
        7 => "Function",
        8 => "Generic",
        9 => "PushConstant",
        12 => "StorageBuffer",
        _ => "??",
    }
}

#[cfg(feature = "viz")]
fn builtin_name(b: u32) -> &'static str {
    match b {
        28 => "GlobalInvocationId",
        27 => "LocalInvocationId",
        24 => "NumWorkgroups",
        26 => "WorkgroupId",
        _ => "??",
    }
}

#[cfg(feature = "viz")]
fn capability_name(c: u32) -> &'static str {
    match c {
        1 => "Shader",
        9 => "Float16",
        12 => "Int64",
        _ => "??",
    }
}

#[cfg(feature = "viz")]
pub fn debug_string(spv: &[u32]) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    if spv.len() < 5 {
        return out;
    }
    let bound = spv[3];
    writeln!(out, "; SPIR-V disassembly (bound={bound})").unwrap();
    writeln!(out, "; {} words", spv.len()).unwrap();

    let mut i = 5;
    while i < spv.len() {
        let w = spv[i];
        let word_count = (w >> 16) as u16;
        let op = (w & 0xffff) as u16;
        if word_count == 0 {
            break;
        }

        if let Ok(op) = OpCode::try_from(op) {
            write!(out, "  {op:?}").unwrap();
        } else {
            write!(out, "  ??").unwrap();
        }

        let operands = if i + word_count as usize <= spv.len() {
            &spv[i + 1..i + word_count as usize]
        } else {
            &spv[i + 1..]
        };

        match op {
            17 => {
                if !operands.is_empty() {
                    write!(out, " {}", capability_name(operands[0])).unwrap();
                }
            }
            11 => {
                if operands.len() >= 2 {
                    write!(out, " %{}", operands[0]).unwrap();
                    let name_bytes: Vec<u8> = operands[1..].iter().flat_map(|w| w.to_le_bytes()).collect();
                    let name_str = String::from_utf8_lossy(&name_bytes).trim_end_matches('\0').to_string();
                    write!(out, " \"{name_str}\"").unwrap();
                }
            }
            14 => {
                if operands.len() >= 2 {
                    write!(out, " {}", if operands[0] == 0 { "Logical" } else { "??" }).unwrap();
                    write!(out, " {}", if operands[1] == 1 { "GLSL450" } else { "??" }).unwrap();
                }
            }
            15 => {
                if operands.len() >= 3 {
                    let model = match operands[0] {
                        5 => "GLCompute",
                        _ => "??",
                    };
                    write!(out, " {} %{}", model, operands[1]).unwrap();
                    let name_bytes: Vec<u8> = operands[2..].iter().flat_map(|w| w.to_le_bytes()).collect();
                    let name_end = name_bytes.iter().position(|&b| b == 0).unwrap_or(name_bytes.len());
                    let name_str = String::from_utf8_lossy(&name_bytes[..name_end]);
                    write!(out, " \"{name_str}\"").unwrap();
                    let name_word_len = (name_end + 4) / 4;
                    for &id in &operands[2 + name_word_len..] {
                        write!(out, " %{id}").unwrap();
                    }
                }
            }
            16 => {
                if operands.len() >= 2 {
                    write!(out, " %{}", operands[0]).unwrap();
                    let mode = match operands[1] {
                        17 => format!(
                            "LocalSize {} {} {}",
                            operands.get(2).unwrap_or(&0),
                            operands.get(3).unwrap_or(&0),
                            operands.get(4).unwrap_or(&0)
                        ),
                        _ => format!("??({})", operands[1]),
                    };
                    write!(out, " {mode}").unwrap();
                }
            }
            71 => {
                if operands.len() >= 2 {
                    write!(out, " %{} {:?}", operands[0], Decoration::try_from(operands[1]).unwrap()).unwrap();
                    if operands.len() > 2 {
                        if operands[1] == 11 {
                            write!(out, " {}", builtin_name(operands[2])).unwrap();
                        } else {
                            for &v in &operands[2..] {
                                write!(out, " {v}").unwrap();
                            }
                        }
                    }
                }
            }
            21 => {
                if operands.len() >= 2 {
                    write!(out, " %{} {} {}", operands[0], operands[1], if operands[2] == 0 { "u" } else { "i" }).unwrap();
                }
            }
            22 => {
                if !operands.is_empty() {
                    write!(out, " %{} {}", operands[0], operands[1]).unwrap();
                }
            }
            19 | 20 => {
                if !operands.is_empty() {
                    write!(out, " %{}", operands[0]).unwrap();
                }
            }
            23 | 28 | 29 | 33 => {
                if !operands.is_empty() {
                    write!(out, " %{}", operands[0]).unwrap();
                    for &v in &operands[1..] {
                        write!(out, " %{v}").unwrap();
                    }
                }
            }
            32 => {
                if operands.len() >= 2 {
                    write!(out, " %{} {} %{}", operands[0], storage_class_name(operands[1]), operands[2]).unwrap();
                }
            }
            43 | 61 | 65 | 81 | 87 | 12 => {
                if operands.len() >= 2 {
                    write!(out, " %{} %{}", operands[0], operands[1]).unwrap();
                    for &v in &operands[2..] {
                        write!(out, " %{v}").unwrap();
                    }
                }
            }
            59 => {
                if operands.len() >= 2 {
                    write!(out, " %{} %{} {}", operands[0], operands[1], storage_class_name(operands[2])).unwrap();
                }
            }
            54 => {
                if operands.len() >= 3 {
                    write!(out, " %{} %{}", operands[0], operands[1]).unwrap();
                    let ctrl = match operands[2] {
                        0 => "None".into(),
                        x => format!("?[{x}]?"),
                    };
                    write!(out, " {ctrl}").unwrap();
                    for &v in &operands[3..] {
                        write!(out, " %{v}").unwrap();
                    }
                }
            }
            248 => {
                if !operands.is_empty() {
                    write!(out, " %{}", operands[0]).unwrap();
                }
            }
            49 => {
                if !operands.is_empty() {
                    write!(out, " %{}", operands[0]).unwrap();
                }
            }
            50 => {
                if operands.len() >= 3 {
                    write!(out, " %{} %{} %{}", operands[0], operands[1], operands[2]).unwrap();
                }
            }
            246 | 247 => {
                if !operands.is_empty() {
                    write!(out, " %{}", operands[0]).unwrap();
                    if operands.len() > 1 {
                        write!(out, " %{}", operands[1]).unwrap();
                    }
                }
            }
            62 => {
                if operands.len() >= 2 {
                    write!(out, " %{} %{}", operands[0], operands[1]).unwrap();
                }
            }
            224 => {
                if operands.len() >= 3 {
                    write!(out, " {} {} {}", operands[0], operands[1], operands[2]).unwrap();
                }
            }
            _ => {
                for (j, &v) in operands.iter().enumerate() {
                    if j == 0 && !matches!(op, 56 | 63) {
                        write!(out, " %{v}").unwrap();
                    } else {
                        write!(out, " {v}").unwrap();
                    }
                }
            }
        }
        writeln!(out).unwrap();
        i += word_count as usize;
    }
    out
}
