// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! The qwen35 projection GEMMs in the explicit grouped `I8 x I8 -> I32` form,
//! split by phase: `prefill_gemm` is the prefill sequence length, `decode_gemm`
//! is a single token plus the lm_head.
//!
//! One bench entry per phase, all ten projections of the two block types and
//! the output projection: this is the graph the port builds — the activation's
//! `q8_1` quantize ([`quantize_q8_1`], llama.cpp's `quantize_q8_1` pre-pass)
//! and the weight's `dequantize_parts` are part of the traced step, and the
//! contraction sums `I8 * I8` to `I32` per 32-wide group before applying both
//! scales and summing the groups. Weights are `[rows*cols/128, 34]` U8
//! super-blocks, the checkpoint's own layout; the activation is f32 and is
//! quantized to its int8 code and per-group scale inside the traced step.
//!
//! Each projection is traced on its own [`Tape`], promoted exactly like the
//! port's `forward`: the activation and the weight blocks are tape leaves and
//! the quantize-dequantize-matmul is one traced step, realized before the next
//! shape. The kernel that runs is therefore the graph kernel, not an eager one.

use zyx::{DType, Dev, QDType, Tape, Tensor, ZyxError};

use super::shapes::{
    CONV_DIM, FFN, HEADS, HEAD_DIM, HIDDEN, KV_HEADS, PQ2_BLOCK, PQ2_ROW, SEQ, VALUE_DIM, VOCAB,
};
use crate::bench::bench_dev;

/// `(name, k, n)` of every projection, in the order a block runs them: the
/// full-attention block's four, the gated-delta block's three, then the SwiGLU
/// feed-forward the two share.
const PROJS: [(&str, i64, i64); 10] = [
    ("attn_q", HIDDEN, 2 * HEADS * HEAD_DIM),
    ("attn_k", HIDDEN, KV_HEADS * HEAD_DIM),
    ("attn_v", HIDDEN, KV_HEADS * HEAD_DIM),
    ("attn_output", HEADS * HEAD_DIM, HIDDEN),
    ("attn_qkv", HIDDEN, CONV_DIM),
    ("attn_gate", HIDDEN, VALUE_DIM),
    ("ssm_out", VALUE_DIM, HIDDEN),
    ("ffn_gate", HIDDEN, FFN),
    ("ffn_up", HIDDEN, FFN),
    ("ffn_down", FFN, HIDDEN),
];

/// Prefill GEMMs: every projection at the padded prefill width.
pub fn prefill_gemm() -> Result<(), ZyxError> {
    gemms(&[SEQ])
}

/// Decode GEMMs: every projection at a single token, plus the lm_head.
pub fn decode_gemm() -> Result<(), ZyxError> {
    gemms(&[1])?;
    lm_head()
}

/// A PQ2_0 weight on `dev`: raw `[rows*cols/128, 34]` U8 super-blocks, exactly
/// the shape the checkpoint stores and `dequantize_parts` consumes.
fn pq2(dev: Dev, rows: i64, cols: i64) -> Result<Tensor, ZyxError> {
    Tensor::rand([rows * cols / PQ2_BLOCK, PQ2_ROW], DType::U8)?.to(dev)
}

/// llama.cpp's activation pre-pass (`ggml-cuda/quantize.cu`, `quantize_q8_1`)
/// in tensor arithmetic, the chain the port traces: one scale per 32-element
/// group of the contraction axis, `d = amax / 127`, and the code `round(x / d)`
/// as `i8`. A group whose amax is zero has zero codes, so the clamped scale it
/// divides by changes nothing. The projection multiplies the code and the
/// scale, so the activation operand stays int8.
fn quantize_q8_1(x: &Tensor, k: i64) -> Result<(Tensor, Tensor), ZyxError> {
    /// Elements per q8_1 group.
    const GROUP: i64 = 32;
    let groups = x.reshape([-1i64, k / GROUP, GROUP])?;
    let amax = groups.abs().max_keepdim([2])?;
    let d = (&amax / 127f32).maximum(1e-30f32)?;
    let code = (groups / d.clone()).round().cast(DType::I8).contiguous()?;
    Ok((code, d))
}

fn gemms(sizes: &[i64]) -> Result<(), ZyxError> {
    let dev = bench_dev();
    for &seq in sizes {
        for (name, k, n) in PROJS {
            eprintln!("[mark] {name}: rand");
            let x = Tensor::rand([seq, k], DType::F32)?.to(dev)?;
            let w = pq2(dev, n, k)?;
            eprintln!("[mark] {name}: built");
            println!("qwen matmul {name} [{seq}x{k}]x[{k}x{n}]");
            // One tape per timed kernel: leaves promoted as the port promotes
            // them, the activation quantize, the weight's explicit parts and
            // the grouped I8 x I8 -> I32 contract traced, then realized.
            let tape = Tape::new([&x, &w])?;
            let (x_code, x_scale) = quantize_q8_1(&x, k)?;
            let (w_code, w_scale) = w.dequantize_parts(QDType::PQ2_0)?;
            let groups = k / 32;
            let w_code = w_code.reshape([1i64, n, groups, 32i64])?;
            let w_scale = w_scale
                .reshape([n, k / PQ2_BLOCK, 1i64])?
                .expand([n, k / PQ2_BLOCK, PQ2_BLOCK / 32])?
                .reshape([1i64, n, groups])?;
            let x_code = x_code.reshape([-1i64, 1i64, groups, 32i64])?;
            let x_scale = x_scale.reshape([-1i64, 1i64, groups])?;
            let dot = (x_code.cast(DType::I32) * w_code.cast(DType::I32)).sum_dtype([3], DType::I32)?;
            let out = (dot.cast(DType::F32) * x_scale * w_scale).sum_dtype([2], DType::F32)?;
            tape.realize([&out])?;
            eprintln!("[mark] {name}: ran");
        }
    }
    Ok(())
}

/// lm_head only ever runs at decode length: one token, the whole table.
fn lm_head() -> Result<(), ZyxError> {
    let dev = bench_dev();
    let x = Tensor::rand([1i64, HIDDEN], DType::F32)?.to(dev)?;
    let w = pq2(dev, VOCAB, HIDDEN)?;
    println!("qwen matmul lm_head [1x{HIDDEN}]x[{HIDDEN}x{VOCAB}]");
    let tape = Tape::new([&x, &w])?;
    let (x_code, x_scale) = quantize_q8_1(&x, HIDDEN)?;
    let (w_code, w_scale) = w.dequantize_parts(QDType::PQ2_0)?;
    let groups = HIDDEN / 32;
    let w_code = w_code.reshape([1i64, VOCAB, groups, 32i64])?;
    let w_scale = w_scale
        .reshape([VOCAB, HIDDEN / PQ2_BLOCK, 1i64])?
        .expand([VOCAB, HIDDEN / PQ2_BLOCK, PQ2_BLOCK / 32])?
        .reshape([1i64, VOCAB, groups])?;
    let x_code = x_code.reshape([-1i64, 1i64, groups, 32i64])?;
    let x_scale = x_scale.reshape([-1i64, 1i64, groups])?;
    let dot = (x_code.cast(DType::I32) * w_code.cast(DType::I32)).sum_dtype([3], DType::I32)?;
    let out = (dot.cast(DType::F32) * x_scale * w_scale).sum_dtype([2], DType::F32)?;
    tape.realize([&out])?;
    Ok(())
}
