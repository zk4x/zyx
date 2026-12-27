// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Ternary-Bonsai-2-27B decode-step op sequences, at the checkpoint's own
//! geometry, exactly as `examples/bonsai-27b/src/model.rs` writes them.
//!
//! One test per sequence, traced on a `Tape` so the graph kernelizer and the
//! autotune passes see what the model's forward sees. Every test checks its
//! values against a scalar reference, so a wrong fusion fails as loudly as a
//! wrong lowering. The point of the file is the lowering: run it with
//! `ZYX_DEBUG=2` (egraph) for the kernel list, or with
//! `ZYX_DEBUG=1 ZYX_REFRESH_CACHE=1` to make the autotune search print the winning
//! kernel's measured time and bandwidth.
//!
//! Decode shape: `seq = 1` at the last cache position (`POS = 4095`), so the
//! prefixes are the real 5120-wide stream, the FFN 17408, the GQA cache 4096
//! rows of 4 KV heads x 256, and the gated delta rule one token of 48 value
//! heads x 128.
//!
//! The trunk geometry comes from the GGUF metadata and is repeated here only
//! as constants: `hidden 5120`, `ffn 17408`, `n_head 24`, `n_kv 4`,
//! `head_dim 256`, `rot_dim 64`, `eps 1e-6`, `ssm_state 128`, `ssm_k_heads 16`,
//! `ssm_v_heads 48`, `ssm_v_head_dim 128`, `conv_kernel 4`, Hadamard block
//! 1024, vocab 248320.

use zyx::kernel::Kernel;
use zyx::kernel::autotune::BeamSearch;
use zyx::{DType, QDType, Scalar, Tape, Tensor, ZyxError, f16};

/// Residual stream width.
const HIDDEN: i64 = 5_120;
/// SwiGLU inner width.
const FFN: i64 = 17_408;
/// Full-attention heads.
const N_HEAD: i64 = 24;
/// Full-attention key/value heads.
const N_KV: i64 = 4;
/// Full-attention head width.
const HEAD_DIM: i64 = 256;
/// Rotated dimensions per head (partial RoPE).
const ROT_DIM: i64 = 64;
/// RMSNorm epsilon.
const EPS: f64 = 1e-6;
/// Width of one linear-attention key head.
const SSM_STATE: i64 = 128;
/// Linear-attention key heads.
const K_HEADS: i64 = 16;
/// Linear-attention value heads.
const V_HEADS: i64 = 48;
/// Width of one linear-attention value head.
const V_HEAD_DIM: i64 = 128;
/// Depthwise conv kernel width.
const CONV_KERNEL: i64 = 4;
/// Conv history rows kept across steps.
const HISTORY: i64 = CONV_KERNEL - 1;
/// `ssm_key_dim()`.
const KEY_DIM: i64 = SSM_STATE * K_HEADS;
/// `ssm_value_dim()`.
const VALUE_DIM: i64 = V_HEADS * V_HEAD_DIM;
/// `conv_dim()`.
const CONV_DIM: i64 = 2 * KEY_DIM + VALUE_DIM;
/// `n_head * head_dim`, the flattened attention output width.
const Q_DIM: i64 = N_HEAD * HEAD_DIM;
/// Cache length the decode tests run at (`max_context`; the model allows up
/// to 262144, 8192 is the parity harness's context).
const MAX_CONTEXT: i64 = 4_096;
/// Decode position: the last cache slot.
const POS: i64 = MAX_CONTEXT - 1;
/// Cache length read after writing this step.
const CACHE_LEN: i64 = POS + 1;
/// Hadamard block width.
const BLOCK: i64 = 1_024;
/// Vocabulary size.
const VOCAB: i64 = 248_320;
/// PQ2_0 blocks per embedding row.
const BLOCKS_PER_ROW: i64 = HIDDEN / 128;

/// Deterministic values in `[-1, 1)`; `seed` varies the pattern per tensor.
fn seq_vals(n: i64, seed: i64) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (i * 17 + seed * 29) % 23;
            (v as f32 - 11.0) / 11.0
        })
        .collect()
}

/// SiLU at the same formula as `Tensor::swish` (`x * sigmoid(x)`).
fn swish(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Normalized Sylvester-Walsh-Hadamard matrix (the same construction as
/// `prism.rs:187-200`).
fn hadamard(block: i64) -> Vec<f32> {
    let n = usize::try_from(block).expect("block fits usize");
    let scale = 1.0f32 / (n as f32).sqrt();
    let mut data = Vec::with_capacity(n * n);
    for row in 0..n {
        for col in 0..n {
            let sign = if (row & col).count_ones() % 2 == 0 { 1.0 } else { -1.0 };
            data.push(sign * scale);
        }
    }
    data
}

/// The checkpoint's folded-weight sign vector, at an arbitrary but fixed
/// pattern (the test supplies it as a `Tape` input, so only its absolute
/// values matter).
fn signs_for(width: i64) -> Vec<f32> {
    (0..width).map(|i| if i % 3 == 1 { -1.0f32 } else { 1.0 }).collect()
}

/// `Prism::forward` (`prism.rs:151-183`): `H (s * x)` on the last width.
fn prism_forward(x: &Tensor, signs: &Tensor, rot: &Tensor) -> Result<Tensor, ZyxError> {
    let x = x * signs;
    let shape = x.shape();
    let rows = x.numel() / BLOCK;
    x.reshape([rows, Tensor::from(BLOCK)])?.matmul(rot)?.reshape(shape)
}

/// `Prism::inverse` (`prism.rs:159-183`): `s * (H z)` on the last width.
fn prism_inverse(x: &Tensor, signs: &Tensor, rot: &Tensor) -> Result<Tensor, ZyxError> {
    let shape = x.shape();
    let rows = x.numel() / BLOCK;
    let x = x.reshape([rows, Tensor::from(BLOCK)])?.matmul(rot)?.reshape(shape)?;
    Ok(x * signs)
}

/// Scalar `H (s * x)` over a whole `[rows, BLOCK]` strip (row-major).
fn rotate_ref(x: &[f32], rot: &[f32]) -> Vec<f32> {
    let rows = x.len() / BLOCK as usize;
    let mut out = vec![0f32; x.len()];
    for r in 0..rows {
        for j in 0..BLOCK as usize {
            let mut acc = 0f32;
            for c in 0..BLOCK as usize {
                acc += x[r * BLOCK as usize + c] * rot[j * BLOCK as usize + c];
            }
            out[r * BLOCK as usize + j] = acc;
        }
    }
    out
}

/// A PQ2_0 weight as the loader hands it over: `[rows*cols/128, 34]` U8 blocks
/// with a 1.0 f16 scale, so the dequantized values are exactly `-1, 0, 1`.
fn pq2_weight(rows: i64, cols: i64, seed: i64) -> (Vec<u8>, Tensor) {
    let blocks = rows * cols / 128;
    let mut packed = vec![0u8; (blocks * 34) as usize];
    for b in 0..blocks {
        let base = (b * 34) as usize;
        packed[base + 1] = 0x3c;
        for j in 0..32usize {
            packed[base + 2 + j] = ((b * 31 + seed + j as i64 * 11) % 251) as u8;
        }
    }
    let t = Tensor::from(packed.clone()).reshape([blocks, 34]).expect("blocks shape");
    (packed, t)
}

/// Dequantized `w` as `[rows, cols]` from its packed blocks (1.0 scale).
/// llama.cpp's q8_1 activation quantization in tensor arithmetic: one `I8`
/// code and one `F32` scale per 32-element group of the contraction axis.
fn quantize_q8_1(x: &Tensor, k: i64) -> Result<(Tensor, Tensor), ZyxError> {
    let groups = x.reshape([-1i64, k / 32, 32])?;
    let amax = groups.abs().max_keepdim([2])?;
    let d = (&amax / 127f32).maximum(1e-30f32)?;
    let code = (groups / d.clone()).round().cast(DType::I8).contiguous()?;
    Ok((code, d))
}

/// The explicit grouped `I8 x I8 -> I32` projection: inner code dot per
/// 32-wide group in `I32`, both scales applied in `F32`, groups summed in
/// `F32`. PQ2_0's 128-weight block scale is expanded over its four groups.
fn quantized_linear(w: &Tensor, x: &Tensor, rows: i64, cols: i64) -> Result<Tensor, ZyxError> {
    let (x_code, x_scale) = quantize_q8_1(x, cols)?;
    let (w_code, w_scale) = w.dequantize_parts(QDType::PQ2_0)?;
    let groups = cols / 32;
    let w_code = w_code.reshape([1i64, rows, groups, 32i64])?;
    let w_scale = w_scale
        .reshape([rows, cols / 128, 1i64])?
        .expand([rows, cols / 128, 4])?
        .reshape([1i64, rows, groups])?;
    let x_code = x_code.reshape([-1i64, 1i64, groups, 32i64])?;
    let x_scale = x_scale.reshape([-1i64, 1i64, groups])?;
    let dot = (x_code.cast(DType::I32) * w_code.cast(DType::I32)).sum_dtype([3], DType::I32)?;
    (dot.cast(DType::F32) * x_scale * w_scale).sum_dtype([2], DType::F32)
}

/// Host q8_1 activation values `code * d` per 32-element group.
fn quantize_row_ref(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (g, seg) in x.chunks(32).enumerate() {
        let amax = seg.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let d = (amax / 127f32).max(1e-30f32);
        for (j, &v) in seg.iter().enumerate() {
            out[g * 32 + j] = (v / d).round() as i8 as f32 * d;
        }
    }
    out
}

fn pq2_values(packed: &[u8], rows: i64, cols: i64) -> Vec<f32> {
    let mut out = vec![0f32; (rows * cols) as usize];
    for r in 0..rows {
        for c in 0..cols {
            // A 128-weight block spans several rows, so the offset inside the
            // block is the flat element index, not the column.
            let e = (r * cols + c) as usize;
            let b = e / 128;
            let j = e % 128;
            let base = b * 34;
            let q = (packed[base + 2 + j / 4] >> (2 * (j % 4))) & 3;
            out[e] = f32::from(q) - 1.0;
        }
    }
    out
}

/// F16 rounding, because the model's projections cast their activation.
fn round16(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

fn assert_close(got: &[f32], want: &[f32], abs: f32, rel: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (g, e)) in got.iter().zip(want.iter()).enumerate() {
        let d = (g - e).abs();
        assert!(d <= abs + rel * e.abs(), "{what}[{i}]: zyx {g} != {e} (diff {d})");
    }
}

/// `RMSNorm::forward` (`zyx-nn/src/rms_norm.rs:24-29`) on the decode row:
/// `x * rsqrt(mean(x^2) + eps) * weight`.
#[test]
fn rms_norm_forward() -> Result<(), ZyxError> {
    let x_vals = seq_vals(HIDDEN, 1);
    let w_vals: Vec<f32> = (0..HIDDEN).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
    let x = Tensor::from_vec(x_vals.clone(), [1, HIDDEN])?;
    let weight = Tensor::from_vec(w_vals.clone(), [HIDDEN])?;

    let tape = Tape::new([&x, &weight])?;
    let dtype = x.dtype();
    let x_normed = &x * ((&x * &x).mean_keepdim([-1])? + Tensor::from(EPS).cast(dtype)).rsqrt();
    let out = x_normed * &weight;
    tape.realize([&out])?;

    let got: Vec<f32> = out.try_into()?;
    let eps = EPS as f32;
    let ss: f32 = x_vals.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / HIDDEN as f32 + eps).sqrt();
    for c in 0..HIDDEN as usize {
        let want = x_vals[c] * inv * w_vals[c];
        assert!(got[c].is_equal(want), "rms_norm[{c}]: zyx {} != {want}", got[c]);
    }
    Ok(())
}

/// The linear block's beta gate (`model.rs:547`): `beta.sigmoid() * valid`.
#[test]
fn ssm_beta_gate() -> Result<(), ZyxError> {
    let beta_vals = seq_vals(V_HEADS, 2);
    let valid_vals = vec![1.0f32];
    let beta = Tensor::from_vec(beta_vals.clone(), [1, V_HEADS])?;
    let valid = Tensor::from_vec(valid_vals.clone(), [1])?;

    let tape = Tape::new([&beta, &valid])?;
    let b = beta.sigmoid() * valid.unsqueeze(1)?;
    tape.realize([&b])?;

    let got: Vec<f32> = b.try_into()?;
    for h in 0..V_HEADS as usize {
        let x = beta_vals[h];
        let want = (1.0 / (1.0 + (-x).exp())) * valid_vals[0];
        assert!(got[h].is_equal(want), "beta_gate[{h}]: zyx {} != {want}", got[h]);
    }
    Ok(())
}

/// The alpha gate (`model.rs:548`) and the decode path's `g.exp()`
/// (`model.rs:645`):
/// `((alpha + ssm_dt).softplus(1, 20) * ssm_a) * valid`, then `exp`.
/// Some heads sit above the softplus threshold so both select branches run.
#[test]
fn ssm_alpha_gate() -> Result<(), ZyxError> {
    let alpha_vals: Vec<f32> = (0..V_HEADS).map(|i| if i % 7 == 0 { 25.0 } else { -0.5 - (i % 5) as f32 }).collect();
    let dt_vals: Vec<f32> = (0..V_HEADS).map(|i| 0.5 + (i % 3) as f32 * 0.25).collect();
    let a_vals: Vec<f32> = (0..V_HEADS).map(|i| -0.25 - (i % 4) as f32 * 0.25).collect();
    let valid_vals = vec![1.0f32];
    let alpha = Tensor::from_vec(alpha_vals.clone(), [1, V_HEADS])?;
    let ssm_dt = Tensor::from_vec(dt_vals.clone(), [V_HEADS])?;
    let ssm_a = Tensor::from_vec(a_vals.clone(), [V_HEADS])?;
    let valid = Tensor::from_vec(valid_vals.clone(), [1])?;

    let tape = Tape::new([&alpha, &ssm_dt, &ssm_a, &valid])?;
    let g = ((&alpha + &ssm_dt).softplus(1.0f32, 20.0f32) * &ssm_a) * valid.unsqueeze(1)?;
    let gexp = g.squeeze([0]).exp();
    tape.realize([&gexp])?;

    let got: Vec<f32> = gexp.try_into()?;
    for h in 0..V_HEADS as usize {
        let x = alpha_vals[h] + dt_vals[h];
        // `softplus(beta, threshold)`: ln(exp(min(x, threshold)) + 1) when
        // x < threshold, else x.
        let sp = if x < 20.0 { ((x.min(20.0)).exp() + 1.0).ln() } else { x };
        let want = (sp * a_vals[h] * valid_vals[0]).exp();
        assert!(got[h].is_equal(want), "alpha_gate[{h}]: zyx {} != {want}", got[h]);
    }
    Ok(())
}

/// `repeat_tiled` (`model.rs:623-630`), the GQA repeat applied to q/k
/// (`model.rs:544-545`): `16` key heads to `48` value heads, `rep = 3`.
#[test]
fn repeat_tiled_gqa() -> Result<(), ZyxError> {
    const REP: i64 = V_HEADS / K_HEADS;
    let x_vals = seq_vals(K_HEADS * SSM_STATE, 3);
    let x = Tensor::from_vec(x_vals.clone(), [1, K_HEADS, SSM_STATE])?;

    let tape = Tape::new([&x])?;
    let out = x.unsqueeze(1)?.expand([-1i64, REP, -1, -1])?.reshape([1, K_HEADS * REP, SSM_STATE])?;
    tape.realize([&out])?;

    let got: Vec<f32> = out.try_into()?;
    for h in 0..V_HEADS as usize {
        for d in 0..SSM_STATE as usize {
            let want = x_vals[(h % K_HEADS as usize) * SSM_STATE as usize + d];
            let g = got[h * SSM_STATE as usize + d];
            assert!(g.is_equal(want), "repeat[{h},{d}]: zyx {g} != {want}");
        }
    }
    Ok(())
}

/// The depthwise causal conv of `LinearBlock::forward` (`model.rs:524-531`)
/// on the decode chunk: three history rows plus this token, four taps, SiLU.
#[test]
fn depthwise_conv_swish() -> Result<(), ZyxError> {
    let h_vals = seq_vals(HISTORY * CONV_DIM, 4);
    let qkv_vals = seq_vals(CONV_DIM, 5);
    let w_vals = seq_vals(CONV_DIM * CONV_KERNEL, 6);
    let history = Tensor::from_vec(h_vals.clone(), [HISTORY, CONV_DIM])?;
    let qkv = Tensor::from_vec(qkv_vals.clone(), [1, CONV_DIM])?;
    let conv_w = Tensor::from_vec(w_vals.clone(), [CONV_DIM, CONV_KERNEL])?;

    let tape = Tape::new([&history, &qkv, &conv_w])?;
    let cat = Tensor::cat([&history, &qkv], 0)?;
    let mut mixed = Tensor::zeros([1, CONV_DIM], DType::F32);
    for k in 0..CONV_KERNEL {
        let window = cat.narrow(0, k, 1i64)?;
        let weight = conv_w.narrow(1, k, 1i64)?.squeeze([1]);
        mixed = mixed + window * weight.unsqueeze(0)?;
    }
    let mixed = mixed.swish();
    tape.realize([&mixed])?;

    let got: Vec<f32> = mixed.try_into()?;
    for c in 0..CONV_DIM as usize {
        let mut acc = 0f32;
        for k in 0..CONV_KERNEL as usize {
            let row = if k < HISTORY as usize { &h_vals } else { &qkv_vals };
            let idx = if k < HISTORY as usize {
                k * CONV_DIM as usize + c
            } else {
                (k - HISTORY as usize) * CONV_DIM as usize + c
            };
            acc += row[idx] * w_vals[c * CONV_KERNEL as usize + k];
        }
        let want = swish(acc);
        assert!(got[c].is_equal(want), "conv[{c}]: zyx {} != {want}", got[c]);
    }
    Ok(())
}

/// The conv-state roll and in-place write (`model.rs:514-515`, `524`,
/// `533-534`): `keep`, `cat`, `narrow(0, real, 3)`, `assign`.
#[test]
fn conv_state_update() -> Result<(), ZyxError> {
    const REAL: i64 = 1;
    let s_vals = seq_vals(HISTORY * CONV_DIM, 7);
    let qkv_vals = seq_vals(CONV_DIM, 8);
    let conv_state = Tensor::from_vec(s_vals.clone(), [HISTORY, CONV_DIM])?;
    let qkv = Tensor::from_vec(qkv_vals.clone(), [1, CONV_DIM])?;
    let pos = Tensor::from(POS);

    let tape = Tape::new([&conv_state, &qkv, &pos])?;
    let keep = Tensor::from(1.0f32) - pos.equal(0i64)?.cast(DType::F32);
    let history = &conv_state * &keep;
    let cat = Tensor::cat([&history, &qkv], 0)?;
    let conv_state_new = cat.narrow(0, REAL, CONV_KERNEL - 1)?.contiguous()?;
    conv_state.clone().assign(&conv_state_new)?;
    tape.realize([&conv_state])?;

    let got: Vec<f32> = conv_state.try_into()?;
    for r in 0..HISTORY as usize {
        for c in 0..CONV_DIM as usize {
            let src = REAL as usize + r;
            let want = if src < HISTORY as usize {
                s_vals[src * CONV_DIM as usize + c]
            } else {
                qkv_vals[(src - HISTORY as usize) * CONV_DIM as usize + c]
            };
            let g = got[r * CONV_DIM as usize + c];
            assert!(g.is_equal(want), "conv_state[{r},{c}]: zyx {g} != {want}");
        }
    }
    Ok(())
}

/// The `split_qkv` helper (`model.rs:613-621`) on the decode row.
#[test]
fn split_qkv() -> Result<(), ZyxError> {
    let m_vals = seq_vals(CONV_DIM, 9);
    let mixed = Tensor::from_vec(m_vals.clone(), [1, CONV_DIM])?;

    let tape = Tape::new([&mixed])?;
    let q = mixed.narrow(1, 0i64, KEY_DIM)?.reshape([1, K_HEADS, SSM_STATE])?;
    let k = mixed.narrow(1, KEY_DIM, KEY_DIM)?.reshape([1, K_HEADS, SSM_STATE])?;
    let v = mixed.narrow(1, 2 * KEY_DIM, VALUE_DIM)?.reshape([1, V_HEADS, V_HEAD_DIM])?;
    tape.realize([&q, &k, &v])?;

    let q_got: Vec<f32> = q.try_into()?;
    let k_got: Vec<f32> = k.try_into()?;
    let v_got: Vec<f32> = v.try_into()?;
    for h in 0..K_HEADS as usize {
        for d in 0..SSM_STATE as usize {
            let i = h * SSM_STATE as usize + d;
            let want_q = m_vals[h * SSM_STATE as usize + d];
            let want_k = m_vals[KEY_DIM as usize + h * SSM_STATE as usize + d];
            assert!(q_got[i].is_equal(want_q), "q[{h},{d}]: zyx {} != {want_q}", q_got[i]);
            assert!(k_got[i].is_equal(want_k), "k[{h},{d}]: zyx {} != {want_k}", k_got[i]);
        }
    }
    for h in 0..V_HEADS as usize {
        for d in 0..V_HEAD_DIM as usize {
            let i = h * V_HEAD_DIM as usize + d;
            let want = m_vals[2 * KEY_DIM as usize + i];
            assert!(v_got[i].is_equal(want), "v[{h},{d}]: zyx {} != {want}", v_got[i]);
        }
    }
    Ok(())
}

/// The q/k RMS scaling (`model.rs:536-541`) on the decode row: normalise each
/// 128-wide head, scale q by `1/sqrt(ssm_state)`.
#[test]
fn qk_norm_scale() -> Result<(), ZyxError> {
    let q_vals = seq_vals(K_HEADS * SSM_STATE, 10);
    let k_vals = seq_vals(K_HEADS * SSM_STATE, 11);
    let q_in = Tensor::from_vec(q_vals.clone(), [1, K_HEADS, SSM_STATE])?;
    let k_in = Tensor::from_vec(k_vals.clone(), [1, K_HEADS, SSM_STATE])?;

    let tape = Tape::new([&q_in, &k_in])?;
    let q = &q_in * ((q_in.square().sum_keepdim([-1])? + EPS).rsqrt());
    let k = &k_in * ((k_in.square().sum_keepdim([-1])? + EPS).rsqrt());
    let scale = Tensor::from(1.0f32 / (SSM_STATE as f32).sqrt());
    let q = q * scale;
    tape.realize([&q, &k])?;

    let q_got: Vec<f32> = q.try_into()?;
    let k_got: Vec<f32> = k.try_into()?;
    let eps = EPS as f32;
    let scale_v = 1.0f32 / (SSM_STATE as f32).sqrt();
    for h in 0..K_HEADS as usize {
        let base = h * SSM_STATE as usize;
        let q_ss: f32 = (0..SSM_STATE as usize).map(|d| q_vals[base + d] * q_vals[base + d]).sum();
        let k_ss: f32 = (0..SSM_STATE as usize).map(|d| k_vals[base + d] * k_vals[base + d]).sum();
        let q_inv = 1.0 / (q_ss + eps).sqrt();
        let k_inv = 1.0 / (k_ss + eps).sqrt();
        for d in 0..SSM_STATE as usize {
            let want_q = q_vals[base + d] * q_inv * scale_v;
            let want_k = k_vals[base + d] * k_inv;
            assert!(q_got[base + d].is_equal(want_q), "q_norm[{h},{d}]: zyx {} != {want_q}", q_got[base + d]);
            assert!(k_got[base + d].is_equal(want_k), "k_norm[{h},{d}]: zyx {} != {want_k}", k_got[base + d]);
        }
    }
    Ok(())
}

/// `Rope::apply` (`model.rs:399-407`) on the decode row at `pos = 8191`:
/// the partial rotation over the first 64 of 256 dims, 24 heads.
#[test]
fn rope_partial() -> Result<(), ZyxError> {
    const HALF: i64 = ROT_DIM / 2;
    const ROPE_THETA: f64 = 10_000_000.0;

    // `Rope::new` (`model.rs:371-387`).
    let mut cos_vals = vec![0.0f32; (MAX_CONTEXT * HALF) as usize];
    let mut sin_vals = vec![0.0f32; (MAX_CONTEXT * HALF) as usize];
    for p in 0..MAX_CONTEXT {
        for pair in 0..HALF {
            let angle = p as f64 * ROPE_THETA.powf(-2.0 * pair as f64 / ROT_DIM as f64);
            let (s, c) = angle.sin_cos();
            cos_vals[(p * HALF + pair) as usize] = c as f32;
            sin_vals[(p * HALF + pair) as usize] = s as f32;
        }
    }
    let cos = Tensor::from_vec(cos_vals.clone(), [MAX_CONTEXT, HALF])?;
    let sin = Tensor::from_vec(sin_vals.clone(), [MAX_CONTEXT, HALF])?;

    let x_vals: Vec<f32> = (0..N_HEAD * HEAD_DIM).map(|i| ((i as i64 % 9) - 4) as f32 * 0.25).collect();
    let x = Tensor::from_vec(x_vals.clone(), [1, N_HEAD, HEAD_DIM])?;

    let tape = Tape::new([&cos, &sin])?;
    tape.add(&x)?;

    let pos = Tensor::variable(POS);
    let cos = cos.narrow(0, pos.clone(), 1i64)?;
    let sin = sin.narrow(0, pos, 1i64)?;
    let x4 = x.transpose(0, 1)?.unsqueeze(0)?;
    let rotated = x4.narrow(3, 0i64, ROT_DIM)?;
    let rest = x4.narrow(3, ROT_DIM, HEAD_DIM - ROT_DIM)?;
    let rotated = rotated.rope(&cos, &sin)?;
    let out = Tensor::cat([&rotated, &rest], 3)?.squeeze([0]).transpose(0, 1)?;
    tape.realize([&out])?;

    let mut want = vec![0.0f32; (N_HEAD * HEAD_DIM) as usize];
    for h in 0..N_HEAD as usize {
        for d in 0..HEAD_DIM as usize {
            let i = h * HEAD_DIM as usize + d;
            want[i] = if (d as i64) < ROT_DIM {
                let pair = d as i64 % HALF;
                let x1 = x_vals[h * HEAD_DIM as usize + pair as usize];
                let x2 = x_vals[h * HEAD_DIM as usize + (pair + HALF) as usize];
                let c = cos_vals[(POS * HALF + pair) as usize];
                let sn = sin_vals[(POS * HALF + pair) as usize];
                if (d as i64) < HALF {
                    x1 * c - x2 * sn
                } else {
                    x1 * sn + x2 * c
                }
            } else {
                x_vals[i]
            };
        }
    }
    let got: Vec<f32> = out.try_into()?;
    assert_close(&got, &want, 1e-6, 1e-6, "partial rope");
    Ok(())
}

/// `FullBlock::forward` (`model.rs:458-490`) on the decode row: 4096-row F16
/// K/V cache, 4 KV heads repeated to 24, the scores/softmax/V dot, the
/// sigmoid gate, the folded output projection and the residual.
#[test]
fn gqa_attention() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    const REP: i64 = N_HEAD / N_KV;

    let q_vals: Vec<f32> = (0..N_HEAD * HEAD_DIM).map(|i| ((i as i64 % 7) - 3) as f32 * 0.25).collect();
    let gate_vals: Vec<f32> = (0..Q_DIM).map(|i| ((i as i64 % 5) - 2) as f32 * 0.5).collect();
    let x_vals: Vec<f32> = (0..HIDDEN).map(|i| ((i as i64 % 3) - 1) as f32 * 0.5).collect();
    let ck_vals: Vec<f32> = (0..CACHE_LEN * N_KV * HEAD_DIM).map(|i| ((i as i64 % 5) - 2) as f32 * 0.5).collect();
    let cv_vals: Vec<f32> = (0..CACHE_LEN * N_KV * HEAD_DIM).map(|i| ((i as i64 % 7) - 3) as f32 * 0.25).collect();
    let o_packed = pq2_weight(HIDDEN, Q_DIM, 12).0;
    let o_w = pq2_values(&o_packed, HIDDEN, Q_DIM);

    let q = Tensor::from_vec(q_vals.clone(), [1, N_HEAD, HEAD_DIM])?;
    let gate = Tensor::from_vec(gate_vals.clone(), [1, Q_DIM])?;
    let x = Tensor::from_vec(x_vals.clone(), [1, HIDDEN])?;
    let cache_k = Tensor::from_vec(ck_vals.clone(), [CACHE_LEN, N_KV, HEAD_DIM])?.cast(DType::F16);
    let cache_v = Tensor::from_vec(cv_vals.clone(), [CACHE_LEN, N_KV, HEAD_DIM])?.cast(DType::F16);
    let o_t = Tensor::from(o_packed.clone()).reshape([HIDDEN * Q_DIM / 128, 34])?;
    let rot = Tensor::from_vec(hadamard(BLOCK), [BLOCK, BLOCK])?;
    let signs = Tensor::from_vec(signs_for(Q_DIM), [Q_DIM])?;

    let tape = Tape::new([&cache_k, &cache_v, &rot, &signs])?;
    tape.add(&q)?;
    tape.add(&gate)?;
    tape.add(&x)?;
    tape.add(&o_t)?;

    let pos = Tensor::variable(POS);
    let real_t = Tensor::variable(1i64);
    let cache_len = &pos + &real_t;

    let kk = cache_k.narrow(0, 0i64, cache_len.clone())?.transpose(0, 1)?;
    let vv = cache_v.narrow(0, 0i64, cache_len.clone())?.transpose(0, 1)?;
    let kk = kk.unsqueeze(1)?.expand([-1i64, REP, -1, -1])?.reshape([
        Tensor::from(N_HEAD),
        cache_len.clone(),
        Tensor::from(HEAD_DIM),
    ])?;
    let vv = vv.unsqueeze(1)?.expand([-1i64, REP, -1, -1])?.reshape([Tensor::from(N_HEAD), cache_len, Tensor::from(HEAD_DIM)])?;

    let q = q.transpose(0, 1)?;
    let scale = Tensor::from(1.0f32 / (HEAD_DIM as f32).sqrt());
    let attn = q.cast(DType::F16).dot_dtype_output(kk.transpose(1, 2)?.cast(DType::F16), DType::F32, DType::F32)? * scale;
    let probs = attn.softmax([-1])?;
    let out = probs.cast(DType::F16).dot_dtype_output(&vv, DType::F32, DType::F32)?.transpose(0, 1)?.reshape([1, Q_DIM])?;
    let out = out * gate.sigmoid();
    let o = quantized_linear(&o_t, &prism_forward(&out, &signs, &rot)?, HIDDEN, Q_DIM)?;
    let y = &x + &o;
    tape.realize([&probs, &y])?;

    // Reference: scores, softmax (p rounded to F16 for the V dot), gate, the
    // folded output rotation (rounded to F16), projection, residual.
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let mut want_probs = vec![0.0f32; (N_HEAD * CACHE_LEN) as usize];
    let mut gated = vec![0.0f32; Q_DIM as usize];
    for h in 0..N_HEAD as usize {
        let kv = h / REP as usize;
        let mut scores = vec![0.0f32; CACHE_LEN as usize];
        for j in 0..CACHE_LEN as usize {
            let mut dot = 0.0f32;
            for d in 0..HEAD_DIM as usize {
                dot += q_vals[h * HEAD_DIM as usize + d] * ck_vals[(j * N_KV as usize + kv) * HEAD_DIM as usize + d];
            }
            scores[j] = dot * scale;
        }
        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in scores.iter_mut() {
            *v = (*v - mx).exp();
            sum += *v;
        }
        for j in 0..CACHE_LEN as usize {
            let p = scores[j] / sum;
            want_probs[h * CACHE_LEN as usize + j] = p;
            let p16 = round16(p);
            for d in 0..HEAD_DIM as usize {
                gated[h * HEAD_DIM as usize + d] += p16 * cv_vals[(j * N_KV as usize + kv) * HEAD_DIM as usize + d];
            }
        }
    }
    for c in 0..Q_DIM as usize {
        gated[c] *= 1.0 / (1.0 + (-gate_vals[c]).exp());
    }
    let signed: Vec<f32> = gated.iter().zip(signs_for(Q_DIM)).map(|(v, s)| v * s).collect();
    let rotated = rotate_ref(&signed, &hadamard(BLOCK));
    let rotated = quantize_row_ref(&rotated);
    let mut want_out = vec![0.0f32; HIDDEN as usize];
    for r in 0..HIDDEN as usize {
        let mut acc = 0.0f32;
        for c in 0..Q_DIM as usize {
            acc += rotated[c] * o_w[r * Q_DIM as usize + c];
        }
        want_out[r] = x_vals[r] + acc;
    }

    let got_probs: Vec<f32> = probs.try_into()?;
    assert_close(&got_probs, &want_probs, 1e-6, 1e-3, "gqa softmax");
    let got: Vec<f32> = y.try_into()?;
    assert_close(&got, &want_out, 1e-2, 2e-3, "gqa out");
    Ok(())
}

/// The cache write (`model.rs:448-456`) on the decode token at `pos = 8191`:
/// one row of 4 KV heads x 256 written as F16, then read back over 4096 rows.
#[test]
fn kv_cache_write() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any() {
        return Ok(());
    }
    let k_vals: Vec<f32> = (0..N_KV * HEAD_DIM).map(|i| ((i as i64 % 9) - 4) as f32 * 0.25).collect();
    let v_vals: Vec<f32> = (0..N_KV * HEAD_DIM).map(|i| ((i as i64 % 7) - 3) as f32 * 0.5).collect();
    let k = Tensor::from_vec(k_vals.clone(), [1, N_KV, HEAD_DIM])?;
    let v = Tensor::from_vec(v_vals.clone(), [1, N_KV, HEAD_DIM])?;

    let cache_k = Tensor::zeros([MAX_CONTEXT, N_KV, HEAD_DIM], DType::F16).contiguous()?;
    let cache_v = Tensor::zeros([MAX_CONTEXT, N_KV, HEAD_DIM], DType::F16).contiguous()?;

    let tape = Tape::empty();
    tape.add(&cache_k)?;
    tape.add(&cache_v)?;

    let pos = Tensor::variable(POS);
    let real_t = Tensor::variable(1i64);
    let cache_len = &pos + &real_t;
    let real = &cache_len - &pos;

    cache_k.clone().narrow(0, pos.clone(), real.clone())?.assign(&k.narrow(0, 0i64, real.clone())?.cast(DType::F16))?;
    cache_v.clone().narrow(0, pos.clone(), real.clone())?.assign(&v.narrow(0, 0i64, real.clone())?.cast(DType::F16))?;

    let kk = cache_k.narrow(0, 0i64, cache_len.clone())?.transpose(0, 1)?;
    let vv = cache_v.narrow(0, 0i64, cache_len)?.transpose(0, 1)?;
    tape.realize([&kk, &vv])?;

    let got_k: Vec<f32> = cache_k.cast(DType::F32).try_into()?;
    let got_v: Vec<f32> = cache_v.cast(DType::F32).try_into()?;
    let row = (POS * N_KV * HEAD_DIM) as usize;
    for c in 0..(N_KV * HEAD_DIM) as usize {
        let idx = row + c;
        assert!(got_k[idx].is_equal(k_vals[c]), "cache_k[{POS},{c}]: zyx {} != {}", got_k[idx], k_vals[c]);
        assert!(got_v[idx].is_equal(v_vals[c]), "cache_v[{POS},{c}]: zyx {} != {}", got_v[idx], v_vals[c]);
    }
    // Everything below the written row is still zero.
    for i in 0..row {
        assert_eq!(got_k[i], 0.0, "cache_k[{i}] not zero");
        assert_eq!(got_v[i], 0.0, "cache_v[{i}] not zero");
    }

    // The symbolic read sees the whole 4096-row cache transposed.
    let got_kk: Vec<f32> = kk.cast(DType::F32).try_into()?;
    for h in 0..N_KV as usize {
        for p in (0..CACHE_LEN as usize).step_by(997) {
            for d in 0..HEAD_DIM as usize {
                let want = got_k[(p * N_KV as usize + h) * HEAD_DIM as usize + d];
                let g = got_kk[(h * CACHE_LEN as usize + p) * HEAD_DIM as usize + d];
                assert_eq!(g, want, "cache_k read[{h},{p},{d}]");
            }
        }
    }
    Ok(())
}

/// `FullBlock::forward`'s `v` projection fused with the cache write
/// (`model.rs:443-456`), at the model's 8192-row cache, built as the exact
/// custom-kernel IR captured from the model's `ZYX_DEBUG=4` print: the folded
/// activation's final Prism scale, the q8_1 pre-pass, the PQ2_0 dequant into
/// the F32 dot, the `[1, 4, 256]` reshape, the F16 cast and the dynamic
/// `narrow`+`assign` into `cache_v`.
#[test]
fn full_v_projection_cache_assign() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    const CACHE: i64 = 8_192;
    const CACHE_POS: i64 = CACHE - 1;
    const KV_DIM: i64 = N_KV * HEAD_DIM;
    const Q8_1_GROUP: i64 = 32;
    const GROUPS: i64 = HIDDEN / Q8_1_GROUP;
    const ROWS: i64 = HIDDEN / BLOCK;

    let dev = zyx::Dev::all().into_iter().find(|d| !matches!(d, zyx::Dev::C | zyx::Dev::Host)).unwrap_or(zyx::Dev::C);
    let (packed, _) = pq2_weight(KV_DIM, HIDDEN, 5);
    let w = Tensor::from_vec(packed.clone(), [KV_DIM * HIDDEN / 128, 34])?.to(dev)?;
    let t_vals = seq_vals(HIDDEN, 24);
    let mut rotated = t_vals.clone();
    let mut h = 1usize;
    while h < BLOCK as usize {
        let group = BLOCK as usize / (2 * h);
        let mut next = vec![0f32; HIDDEN as usize];
        for r in 0..ROWS as usize {
            let base = r * BLOCK as usize;
            for g in 0..group {
                for j in 0..h {
                    let lo = rotated[base + g * 2 * h + j];
                    let hi = rotated[base + g * 2 * h + h + j];
                    next[base + g * 2 * h + j] = lo + hi;
                    next[base + g * 2 * h + h + j] = lo - hi;
                }
            }
        }
        rotated = next;
        h *= 2;
    }
    let act = Tensor::from_vec(rotated.clone(), [ROWS, BLOCK])?.to(dev)?;
    let scale = 1.0f32 / (BLOCK as f32).sqrt();
    let xv: Vec<f32> = rotated.iter().map(|v| v * scale).collect();
    let mut dvals = Vec::with_capacity(GROUPS as usize);
    for g in 0..GROUPS as usize {
        let seg = &xv[g * Q8_1_GROUP as usize..(g + 1) * Q8_1_GROUP as usize];
        let amax = seg.iter().fold(0f32, |a, &v| a.max(v.abs()));
        dvals.push((amax / 127.0f32).max(1e-30f32));
    }
    let d_tensor = Tensor::from_vec(dvals.clone(), [1, GROUPS, 1])?.to(dev)?;
    let pos = Tensor::variable(CACHE_POS);
    let real_t = Tensor::variable(1i64);

    let mut k = Kernel::new(dev);
    let r0 = k.const_idx(1i64);
    let r1 = k.const_idx(4i64);
    let r2 = k.expand(r0, r1);
    let r3 = k.const_idx(3i64);
    let r4 = k.const_idx(4i64);
    let r5 = k.const_idx(3i64);
    let r6 = k.add(r4, r5);
    let r7 = k.const_idx(0i64);
    let r8 = k.add(r6, r7);
    let r9 = k.pad(r2, 0, r3, r8);
    let r10 = k.const_val(true);
    let r11 = k.const_idx(4i64);
    let r12 = k.expand(r10, r11);
    let r13 = k.const_idx(3i64);
    let r14 = k.const_idx(4i64);
    let r15 = k.const_idx(3i64);
    let r16 = k.add(r14, r15);
    let r17 = k.const_idx(0i64);
    let r18 = k.add(r16, r17);
    let r19 = k.pad(r12, 0, r13, r18);
    let r20 = k.const_idx(0i64);
    let r21 = k.const_idx(7i64);
    let r22 = k.expand(r20, r21);
    let r23 = k.select(r19, r22, r22);
    let r24 = k.add(r9, r23);
    let r25 = k.const_idx(1i64);
    let r26 = k.const_idx(7i64);
    let r27 = k.stack(&[r25, r26]);
    let r28 = k.reshape(r24, r27);
    let r29 = k.const_idx(5i64);
    let r30 = k.const_idx(7i64);
    let r31 = k.stack(&[r29, r30]);
    let r32 = k.expand(r28, r31);
    let r33 = k.const_idx(35i64);
    let r34 = k.reshape(r32, r33);
    let r35 = k.const_idx(0i64);
    let r36 = k.const_idx(35i64);
    let r37 = k.const_idx(0i64);
    let r38 = k.add(r36, r37);
    let r39 = k.const_idx(-3i64);
    let r40 = k.add(r38, r39);
    let r41 = k.pad(r34, 0, r35, r40);
    let r42 = k.const_idx(4i64);
    let r43 = k.const_idx(8i64);
    let r44 = k.stack(&[r42, r43]);
    let r45 = k.reshape(r41, r44);
    let r46 = k.const_idx(0i64);
    let r47 = k.const_idx(4i64);
    let r48 = k.const_idx(0i64);
    let r49 = k.add(r47, r48);
    let r50 = k.add(r49, r48);
    let r51 = k.pad(r45, 0, r46, r50);
    let r52 = k.const_idx(0i64);
    let r53 = k.const_idx(8i64);
    let r54 = k.const_idx(0i64);
    let r55 = k.add(r53, r54);
    let r56 = k.const_idx(-4i64);
    let r57 = k.add(r55, r56);
    let r58 = k.pad(r51, 1, r52, r57);
    let r59 = k.const_idx(4i64);
    let r60 = k.const_idx(1i64);
    let r61 = k.stack(&[r59, r59, r60]);
    let r62 = k.reshape(r58, r61);
    let r63 = k.const_idx(0i64);
    let r64 = k.const_idx(4i64);
    let r65 = k.const_idx(0i64);
    let r66 = k.add(r64, r65);
    let r67 = k.add(r66, r65);
    let r68 = k.pad(r62, 0, r63, r67);
    let r69 = k.const_idx(0i64);
    let r70 = k.const_idx(4i64);
    let r71 = k.const_idx(0i64);
    let r72 = k.add(r70, r71);
    let r73 = k.add(r72, r71);
    let r74 = k.pad(r68, 1, r69, r73);
    let r75 = k.const_idx(0i64);
    let r76 = k.const_idx(1i64);
    let r77 = k.const_idx(0i64);
    let r78 = k.add(r76, r77);
    let r79 = k.add(r78, r77);
    let r80 = k.pad(r74, 2, r75, r79);
    let r81 = k.const_idx(4i64);
    let r82 = k.stack(&[r81, r81]);
    let r83 = k.reshape(r80, r82);
    let r84 = k.permute(r83, &[1, 0]);
    let r85 = k.reduce_sum(r84, r81);
    let r86 = k.const_idx(0i64);
    let r87 = k.const_idx(4i64);
    let r88 = k.expand(r86, r87);
    let r89 = k.add(r85, r88);
    let r90 = k.const_idx(1i64);
    let r91 = k.const_idx(4i64);
    let r92 = k.expand(r90, r91);
    let r93 = k.sub(r89, r92);
    let r94 = k.cast(r93, DType::U8);
    let r95 = k.const_val(2u8);
    let r96 = k.const_idx(4i64);
    let r97 = k.expand(r95, r96);
    let r98 = k.mul(r94, r97);
    let r99 = k.const_idx(1i64);
    let r100 = k.const_idx(4i64);
    let r101 = k.stack(&[r99, r99, r100]);
    let r102 = k.reshape(r98, r101);
    let r103 = k.const_idx(40960i64);
    let r104 = k.const_idx(32i64);
    let r105 = k.mul(r103, r104);
    let r106 = k.const_idx(1i64);
    let r107 = k.mul(r104, r106);
    let r108 = k.div(r105, r107);
    let r109 = k.const_idx(4i64);
    let r110 = k.stack(&[r108, r104, r109]);
    let r111 = k.expand(r102, r110);
    let r137 = k.const_val(3u8);
    let r138 = k.const_idx(40960i64);
    let r139 = k.const_idx(32i64);
    let r140 = k.mul(r138, r139);
    let r141 = k.const_idx(1i64);
    let r142 = k.mul(r139, r141);
    let r143 = k.div(r140, r142);
    let r144 = k.const_idx(4i64);
    let r145 = k.stack(&[r143, r139, r144]);
    let r146 = k.expand(r137, r145);
    let r133 = k.const_idx(40960i64);
    let r116 = k.const_idx(34i64);
    let r135 = k.stack(&[r133, r116]);
    let r118 = k.param_shape(DType::U8, r135);
    let r129 = k.const_idx(2i64);
    let r112 = k.const_idx(32i64);
    let r131 = k.narrow(r118, 1, r129, r112);
    let r114 = k.const_idx(40960i64);
    let r124 = k.const_idx(32i64);
    let r126 = k.mul(r114, r124);
    let r120 = k.const_idx(1i64);
    let r122 = k.mul(r124, r120);
    let r117 = k.div(r126, r122);
    let r132 = k.stack(&[r117, r124, r120]);
    let r119 = k.reshape(r131, r132);
    let r134 = k.const_idx(40960i64);
    let r113 = k.const_idx(32i64);
    let r128 = k.mul(r134, r113);
    let r115 = k.const_idx(1i64);
    let r130 = k.mul(r113, r115);
    let r125 = k.div(r128, r130);
    let r147 = k.const_idx(4i64);
    let r127 = k.stack(&[r125, r113, r147]);
    let r121 = k.expand(r119, r127);
    let r136 = k.bit_shift_right(r121, r111);
    let r123 = k.bit_and(r136, r146);
    let r148 = k.const_idx(40960i64);
    let r149 = k.const_idx(32i64);
    let r150 = k.mul(r148, r149);
    let r151 = k.const_idx(1i64);
    let r152 = k.mul(r149, r151);
    let r153 = k.div(r150, r152);
    let r154 = k.mul(r153, r149);
    let r155 = k.const_idx(4i64);
    let r156 = k.mul(r154, r155);
    let r157 = k.const_idx(128i64);
    let r158 = k.div(r156, r157);
    let r159 = k.stack(&[r158, r157]);
    let r160 = k.reshape(r123, r159);
    let r161 = k.cast(r160, DType::F32);
    let r162 = k.const_val(1.0f32);
    let r163 = k.const_idx(40960i64);
    let r164 = k.const_idx(32i64);
    let r165 = k.mul(r163, r164);
    let r166 = k.const_idx(1i64);
    let r167 = k.mul(r164, r166);
    let r168 = k.div(r165, r167);
    let r169 = k.mul(r168, r164);
    let r170 = k.const_idx(4i64);
    let r171 = k.mul(r169, r170);
    let r172 = k.const_idx(128i64);
    let r173 = k.div(r171, r172);
    let r174 = k.stack(&[r173, r172]);
    let r175 = k.expand(r162, r174);
    let r176 = k.sub(r161, r175);
    let r181 = k.const_idx(0i64);
    let r182 = k.const_idx(1i64);
    let r183 = k.narrow(r118, 1, r181, r182);
    let r184 = k.cast(r183, DType::U16);
    let r189 = k.const_idx(1i64);
    let r190 = k.const_idx(1i64);
    let r191 = k.narrow(r118, 1, r189, r190);
    let r192 = k.cast(r191, DType::U16);
    let r193 = k.const_val(8u16);
    let r194 = k.const_idx(40960i64);
    let r195 = k.const_idx(1i64);
    let r196 = k.stack(&[r194, r195]);
    let r197 = k.expand(r193, r196);
    let r198 = k.bit_shift_left(r192, r197);
    let r199 = k.bit_or(r184, r198);
    let r200 = k.bitcast(r199, DType::F16);
    let r201 = k.cast(r200, DType::F32);
    let r202 = k.const_idx(40960i64);
    let r203 = k.const_idx(32i64);
    let r204 = k.mul(r202, r203);
    let r205 = k.const_idx(1i64);
    let r206 = k.mul(r203, r205);
    let r207 = k.div(r204, r206);
    let r208 = k.mul(r207, r203);
    let r209 = k.const_idx(4i64);
    let r210 = k.mul(r208, r209);
    let r211 = k.const_idx(128i64);
    let r212 = k.div(r210, r211);
    let r213 = k.stack(&[r212, r211]);
    let r214 = k.expand(r201, r213);
    let r215 = k.mul(r176, r214);
    let r216 = k.const_idx(40960i64);
    let r217 = k.const_idx(32i64);
    let r218 = k.mul(r216, r217);
    let r219 = k.const_idx(1i64);
    let r220 = k.mul(r217, r219);
    let r221 = k.div(r218, r220);
    let r222 = k.mul(r221, r217);
    let r223 = k.const_idx(4i64);
    let r224 = k.mul(r222, r223);
    let r225 = k.const_idx(128i64);
    let r226 = k.div(r224, r225);
    let r227 = k.mul(r226, r225);
    let r228 = k.reshape(r215, r227);
    let r229 = k.const_idx(1024i64);
    let r230 = k.const_idx(5120i64);
    let r231 = k.stack(&[r229, r230]);
    let r232 = k.reshape(r228, r231);
    let r233 = k.permute(r232, &[1, 0]);
    let r234 = k.permute(r233, &[1, 0]);
    let r235 = k.const_idx(1i64);
    let r236 = k.const_idx(1024i64);
    let r237 = k.const_idx(5120i64);
    let r238 = k.stack(&[r235, r236, r237]);
    let r239 = k.reshape(r234, r238);
    let r240 = k.const_idx(1i64);
    let r241 = k.const_idx(5120i64);
    let r242 = k.mul(r240, r241);
    let r243 = k.const_idx(1024i64);
    let r244 = k.div(r242, r243);
    let r245 = k.stack(&[r244, r243]);
    let r246 = k.param_shape(DType::F32, r245);
    let r247 = k.const_val(0.03125f32);
    let r248 = k.const_idx(1i64);
    let r249 = k.const_idx(5120i64);
    let r250 = k.mul(r248, r249);
    let r251 = k.const_idx(1024i64);
    let r252 = k.div(r250, r251);
    let r253 = k.stack(&[r252, r251]);
    let r254 = k.expand(r247, r253);
    let r255 = k.mul(r246, r254);
    let r256 = k.const_idx(1i64);
    let r257 = k.const_idx(5120i64);
    let r258 = k.stack(&[r256, r257]);
    let r259 = k.reshape(r255, r258);
    let r260 = k.const_idx(1i64);
    let r261 = k.const_idx(5120i64);
    let r262 = k.mul(r260, r261);
    let r263 = k.const_idx(160i64);
    let r264 = k.const_idx(32i64);
    let r265 = k.mul(r263, r264);
    let r266 = k.div(r262, r265);
    let r267 = k.stack(&[r266, r263, r264]);
    let r268 = k.reshape(r259, r267);
    let r269 = k.const_val(0.0f32);
    let r270 = k.const_idx(1i64);
    let r271 = k.const_idx(160i64);
    let r272 = k.const_idx(32i64);
    let r273 = k.stack(&[r270, r271, r272]);
    let r274 = k.expand(r269, r273);
    let r275 = k.const_val(2.0f32);
    let r276 = k.const_idx(1i64);
    let r277 = k.const_idx(160i64);
    let r278 = k.const_idx(32i64);
    let r279 = k.stack(&[r276, r277, r278]);
    let r280 = k.expand(r275, r279);
    let r281 = k.const_val(0.5f32);
    let r282 = k.const_idx(1i64);
    let r283 = k.const_idx(160i64);
    let r284 = k.const_idx(32i64);
    let r285 = k.stack(&[r282, r283, r284]);
    let r286 = k.expand(r281, r285);
    let r287 = k.const_val(-1.0f32);
    let r288 = k.const_idx(1i64);
    let r289 = k.const_idx(160i64);
    let r290 = k.const_idx(32i64);
    let r291 = k.stack(&[r288, r289, r290]);
    let r292 = k.expand(r287, r291);
    let r293 = k.const_idx(1i64);
    let r294 = k.const_idx(5120i64);
    let r295 = k.mul(r293, r294);
    let r296 = k.const_idx(160i64);
    let r297 = k.const_idx(32i64);
    let r298 = k.mul(r296, r297);
    let r299 = k.div(r295, r298);
    let r300 = k.stack(&[r299, r296, r293]);
    let r301 = k.param_shape(DType::F32, r300);
    let r302 = k.const_idx(1i64);
    let r303 = k.const_idx(5120i64);
    let r304 = k.mul(r302, r303);
    let r305 = k.const_idx(160i64);
    let r306 = k.const_idx(32i64);
    let r307 = k.mul(r305, r306);
    let r308 = k.div(r304, r307);
    let r309 = k.stack(&[r308, r305, r306]);
    let r310 = k.expand(r301, r309);
    let r311 = k.div(r268, r310);
    let r312 = k.cmpgt(r311, r274);
    let r313 = k.trunc(r311);
    let r314 = k.div(r313, r280);
    let r315 = k.trunc(r314);
    let r316 = k.equal(r315, r314);
    let r317 = k.equal(r312, r316);
    let r318 = k.sub(r311, r286);
    let r319 = k.neg(r318);
    let r320 = k.floor(r319);
    let r321 = k.mul(r320, r292);
    let r322 = k.add(r311, r286);
    let r323 = k.floor(r322);
    let r324 = k.select(r317, r321, r323);
    let r325 = k.cast(r324, DType::I8);
    let r326 = k.cast(r325, DType::F32);
    let r327 = k.mul(r326, r310);
    let r328 = k.const_idx(1i64);
    let r329 = k.const_idx(5120i64);
    let r330 = k.mul(r328, r329);
    let r331 = k.const_idx(160i64);
    let r332 = k.const_idx(32i64);
    let r333 = k.mul(r331, r332);
    let r334 = k.div(r330, r333);
    let r335 = k.mul(r334, r331);
    let r336 = k.mul(r335, r332);
    let r337 = k.div(r336, r329);
    let r338 = k.stack(&[r337, r329]);
    let r339 = k.reshape(r327, r338);
    let r340 = k.const_idx(1i64);
    let r341 = k.const_idx(5120i64);
    let r342 = k.mul(r340, r341);
    let r343 = k.const_idx(160i64);
    let r344 = k.const_idx(32i64);
    let r345 = k.mul(r343, r344);
    let r346 = k.div(r342, r345);
    let r347 = k.mul(r346, r343);
    let r348 = k.mul(r347, r344);
    let r349 = k.div(r348, r341);
    let r350 = k.stack(&[r349, r340, r341]);
    let r351 = k.reshape(r339, r350);
    let r352 = k.const_idx(1i64);
    let r353 = k.const_idx(1024i64);
    let r354 = k.const_idx(5120i64);
    let r355 = k.stack(&[r352, r353, r354]);
    let r356 = k.expand(r351, r355);
    let r357 = k.mul(r356, r239);
    let r358 = k.reduce_sum(r357, r237);
    let r359 = k.const_idx(1i64);
    let r360 = k.const_idx(4i64);
    let r361 = k.const_idx(256i64);
    let r362 = k.stack(&[r359, r360, r361]);
    let r363 = k.reshape(r358, r362);
    let r364 = k.const_idx(0i64);
    let r365 = k.variable(DType::I64);
    let r366 = k.variable(DType::I64);
    let r367 = k.add(r365, r366);
    let r368 = k.sub(r367, r365);
    let r369 = k.narrow(r363, 0, r364, r368);
    let r370 = k.cast(r369, DType::F16);
    let r371 = k.const_idx(8192i64);
    let r372 = k.const_idx(4i64);
    let r373 = k.const_idx(256i64);
    let r374 = k.stack(&[r371, r372, r373]);
    let r375 = k.param_mut_shape(DType::F16, r374);
    let r376 = k.variable(DType::I64);
    let r377 = k.variable(DType::I64);
    let r378 = k.variable(DType::I64);
    let r379 = k.add(r377, r378);
    let r380 = k.sub(r379, r377);
    let r381 = k.narrow(r375, 0, r376, r380);
    k.store_plain(r381, r370);
    k.verify();

    let values = k.clone();
    k.kernel_prologue_passes();
    k.default_epilogue();
    k.default_epilogue();
    k.default_epilogue();
    k.default_epilogue();
    k.debug();
    let has_tc = k.device_info().tensor_cores;
    let recipe = k.opt_tensorize();
    if has_tc {
        assert!(
            recipe.nconfigs() > 1,
            "the tensorization space must contain more than one config: {} configs",
            recipe.nconfigs()
        );
        recipe.apply(&mut k, 0);
        k.default_epilogue();
    }
    k.verify();
    let scratch = Tensor::zeros([CACHE, N_KV, HEAD_DIM], DType::F16).to(dev)?.contiguous()?;
    let all: Vec<&Tensor> = vec![&w, &act, &d_tensor, &pos, &real_t, &pos, &pos, &real_t, &scratch];
    let (_winner, nanos) = BeamSearch::new().run([k], &all, &[], |_| {}, |_| 0)?;
    let compiled = values.compile()?;
    let out = compiled
        .forward(
            &[&w, &act, &d_tensor, &pos, &real_t, &pos, &pos, &real_t],
            vec![[Tensor::from(CACHE), Tensor::from(N_KV), Tensor::from(HEAD_DIM)]],
        )?
        .pop()
        .unwrap();
    let got: Vec<f32> = out.cast(DType::F32).try_into()?;

    let flop = 2.0 * (N_KV * HEAD_DIM * HIDDEN) as f64;
    let nanos = nanos as f64;
    let tflops = flop / nanos / 1e3;
    println!(
        "bonsai v_proj_cache_assign [{N_KV}x{HEAD_DIM}]x{HIDDEN}: {:.4} ms, {:.2} TFLOP/s (flop {flop:.0}, {nanos:.0} ns)",
        nanos * 1e-6,
        tflops
    );
    if has_tc {
        assert!(nanos <= 100_000.0, "v_proj_cache_assign must finish within 100 us, got {:.2} us ({nanos:.0} ns)", nanos * 1e-3);
    }

    let mut xq = vec![0f32; HIDDEN as usize];
    for g in 0..GROUPS as usize {
        let seg = &xv[g * Q8_1_GROUP as usize..(g + 1) * Q8_1_GROUP as usize];
        let d = dvals[g];
        for (j, &v) in seg.iter().enumerate() {
            xq[g * Q8_1_GROUP as usize + j] = (v / d).round() as i8 as f32 * d;
        }
    }
    let wv = pq2_values(&packed, KV_DIM, HIDDEN);
    let row = (CACHE_POS * KV_DIM) as usize;
    for r in 0..10 {
        let mut acc = 0f32;
        for c in 0..HIDDEN as usize {
            acc += xq[c] * wv[r * HIDDEN as usize + c];
        }
        let want = round16(acc);
        let g = got[row + r];
        assert!((g - want).abs() <= 5e-2 + 1e-2 * want.abs(), "cache_v[{CACHE_POS},{r}]: zyx {g} != {want}");
    }
    Ok(())
}

/// `ffn_forward` (`model.rs:626-637`): the folded activation, the q8_1 pre-pass,
/// both PQ2_0 gate/up dequantized dots, Swish(gate) * up and the folded
/// down-projection signs, built as the exact custom-kernel IR captured from
/// the model's `ZYX_DEBUG=5` print.
#[test]
fn full_ffn_gate_up_projection_swiglu() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    const Q8_1_GROUP: i64 = 32;
    const GROUPS: i64 = HIDDEN / Q8_1_GROUP;
    const ROWS: i64 = HIDDEN / BLOCK;

    let dev = zyx::Dev::all().into_iter().find(|d| !matches!(d, zyx::Dev::C | zyx::Dev::Host)).unwrap_or(zyx::Dev::C);
    let (gate_packed, _) = pq2_weight(FFN, HIDDEN, 1);
    let (up_packed, _) = pq2_weight(FFN, HIDDEN, 2);
    let gate_w = Tensor::from_vec(gate_packed.clone(), [FFN * HIDDEN / 128, 34])?.to(dev)?;
    let up_w = Tensor::from_vec(up_packed.clone(), [FFN * HIDDEN / 128, 34])?.to(dev)?;
    let t_vals: Vec<f32> = seq_vals(HIDDEN, 24).iter().enumerate().map(|(i, &v)| v + 0.1 * (i as f32 * 0.013).sin()).collect();
    let mut rotated = t_vals.clone();
    let mut h = 1usize;
    while h < BLOCK as usize {
        let group = BLOCK as usize / (2 * h);
        let mut next = vec![0f32; HIDDEN as usize];
        for r in 0..ROWS as usize {
            let base = r * BLOCK as usize;
            for g in 0..group {
                for j in 0..h {
                    let lo = rotated[base + g * 2 * h + j];
                    let hi = rotated[base + g * 2 * h + h + j];
                    next[base + g * 2 * h + j] = lo + hi;
                    next[base + g * 2 * h + h + j] = lo - hi;
                }
            }
        }
        rotated = next;
        h *= 2;
    }
    let act = Tensor::from_vec(rotated.clone(), [ROWS, BLOCK])?.to(dev)?;
    let scale = 1.0f32 / (BLOCK as f32).sqrt();
    let xv: Vec<f32> = rotated.iter().map(|v| v * scale).collect();
    let mut dvals = Vec::with_capacity(GROUPS as usize);
    for g in 0..GROUPS as usize {
        let seg = &xv[g * Q8_1_GROUP as usize..(g + 1) * Q8_1_GROUP as usize];
        let amax = seg.iter().fold(0f32, |a, &v| a.max(v.abs()));
        dvals.push((amax / 127.0f32).max(1e-30f32));
    }
    let d_tensor = Tensor::from_vec(dvals.clone(), [1, GROUPS, 1])?.to(dev)?;
    let log2e_t = Tensor::from_vec(vec![std::f32::consts::LOG2_E; FFN as usize], [1, FFN])?.to(dev)?;
    let one_t = Tensor::from_vec(vec![1.0f32; FFN as usize], [1, FFN])?.to(dev)?;
    let signs_f = signs_for(FFN);
    let signs_f_t = Tensor::from_vec(signs_f.clone(), [1, FFN])?.to(dev)?;

    let mut k = Kernel::new(dev);
    let r1 = k.const_idx(1i64);
    let r2 = k.const_idx(4i64);
    let r3 = k.expand(r1, r2);
    let r4 = k.const_idx(3i64);
    let r5 = k.const_idx(4i64);
    let r6 = k.const_idx(3i64);
    let r7 = k.add(r5, r6);
    let r8 = k.const_idx(0i64);
    let r9 = k.add(r7, r8);
    let r10 = k.pad(r3, 0, r4, r9);
    let r11 = k.const_val(true);
    let r12 = k.const_idx(4i64);
    let r13 = k.expand(r11, r12);
    let r14 = k.const_idx(3i64);
    let r15 = k.const_idx(4i64);
    let r16 = k.const_idx(3i64);
    let r17 = k.add(r15, r16);
    let r18 = k.const_idx(0i64);
    let r19 = k.add(r17, r18);
    let r20 = k.pad(r13, 0, r14, r19);
    let r21 = k.const_idx(0i64);
    let r22 = k.const_idx(7i64);
    let r23 = k.expand(r21, r22);
    let r24 = k.select(r20, r23, r23);
    let r25 = k.add(r10, r24);
    let r26 = k.const_idx(1i64);
    let r27 = k.const_idx(7i64);
    let r28 = k.stack(&[r26, r27]);
    let r29 = k.reshape(r25, r28);
    let r30 = k.const_idx(5i64);
    let r31 = k.const_idx(7i64);
    let r32 = k.stack(&[r30, r31]);
    let r33 = k.expand(r29, r32);
    let r34 = k.const_idx(35i64);
    let r35 = k.reshape(r33, r34);
    let r36 = k.const_idx(0i64);
    let r37 = k.const_idx(35i64);
    let r38 = k.const_idx(0i64);
    let r39 = k.add(r37, r38);
    let r40 = k.const_idx(-3i64);
    let r41 = k.add(r39, r40);
    let r42 = k.pad(r35, 0, r36, r41);
    let r43 = k.const_idx(4i64);
    let r44 = k.const_idx(8i64);
    let r45 = k.stack(&[r43, r44]);
    let r46 = k.reshape(r42, r45);
    let r47 = k.const_idx(0i64);
    let r48 = k.const_idx(4i64);
    let r49 = k.const_idx(0i64);
    let r50 = k.add(r48, r49);
    let r51 = k.add(r50, r49);
    let r52 = k.pad(r46, 0, r47, r51);
    let r53 = k.const_idx(0i64);
    let r54 = k.const_idx(8i64);
    let r55 = k.const_idx(0i64);
    let r56 = k.add(r54, r55);
    let r57 = k.const_idx(-4i64);
    let r58 = k.add(r56, r57);
    let r59 = k.pad(r52, 1, r53, r58);
    let r60 = k.const_idx(4i64);
    let r61 = k.const_idx(1i64);
    let r62 = k.stack(&[r60, r60, r61]);
    let r63 = k.reshape(r59, r62);
    let r64 = k.const_idx(0i64);
    let r65 = k.const_idx(4i64);
    let r66 = k.const_idx(0i64);
    let r67 = k.add(r65, r66);
    let r68 = k.add(r67, r66);
    let r69 = k.pad(r63, 0, r64, r68);
    let r70 = k.const_idx(0i64);
    let r71 = k.const_idx(4i64);
    let r72 = k.const_idx(0i64);
    let r73 = k.add(r71, r72);
    let r74 = k.add(r73, r72);
    let r75 = k.pad(r69, 1, r70, r74);
    let r76 = k.const_idx(0i64);
    let r77 = k.const_idx(1i64);
    let r78 = k.const_idx(0i64);
    let r79 = k.add(r77, r78);
    let r80 = k.add(r79, r78);
    let r81 = k.pad(r75, 2, r76, r80);
    let r82 = k.const_idx(4i64);
    let r83 = k.stack(&[r82, r82]);
    let r84 = k.reshape(r81, r83);
    let r85 = k.permute(r84, &[1, 0]);
    let r86 = k.reduce_sum(r85, r82);
    let r87 = k.const_idx(0i64);
    let r88 = k.const_idx(4i64);
    let r89 = k.expand(r87, r88);
    let r90 = k.add(r86, r89);
    let r91 = k.const_idx(1i64);
    let r92 = k.const_idx(4i64);
    let r93 = k.expand(r91, r92);
    let r94 = k.sub(r90, r93);
    let r95 = k.cast(r94, DType::U8);
    let r96 = k.const_val(2u8);
    let r97 = k.const_idx(4i64);
    let r98 = k.expand(r96, r97);
    let r99 = k.mul(r95, r98);
    let r100 = k.const_idx(1i64);
    let r101 = k.const_idx(4i64);
    let r102 = k.stack(&[r100, r100, r101]);
    let r103 = k.reshape(r99, r102);
    let r104 = k.const_idx(696320i64);
    let r105 = k.const_idx(32i64);
    let r106 = k.mul(r104, r105);
    let r107 = k.const_idx(1i64);
    let r108 = k.mul(r105, r107);
    let r109 = k.div(r106, r108);
    let r110 = k.const_idx(4i64);
    let r111 = k.stack(&[r109, r105, r110]);
    let r112 = k.expand(r103, r111);
    let r113 = k.const_val(3u8);
    let r114 = k.const_idx(696320i64);
    let r115 = k.const_idx(32i64);
    let r116 = k.mul(r114, r115);
    let r117 = k.const_idx(1i64);
    let r118 = k.mul(r115, r117);
    let r119 = k.div(r116, r118);
    let r120 = k.const_idx(4i64);
    let r121 = k.stack(&[r119, r115, r120]);
    let r122 = k.expand(r113, r121);
    let r123 = k.const_idx(696320i64);
    let r124 = k.const_idx(34i64);
    let r125 = k.stack(&[r123, r124]);
    let r126 = k.param_shape(DType::U8, r125);
    let r127 = k.const_idx(2i64);
    let r128 = k.const_idx(32i64);
    let r129 = k.narrow(r126, 1, r127, r128);
    let r130 = k.const_idx(696320i64);
    let r131 = k.const_idx(32i64);
    let r132 = k.mul(r130, r131);
    let r133 = k.const_idx(1i64);
    let r134 = k.mul(r131, r133);
    let r135 = k.div(r132, r134);
    let r136 = k.stack(&[r135, r131, r133]);
    let r137 = k.reshape(r129, r136);
    let r138 = k.const_idx(696320i64);
    let r139 = k.const_idx(32i64);
    let r140 = k.mul(r138, r139);
    let r141 = k.const_idx(1i64);
    let r142 = k.mul(r139, r141);
    let r143 = k.div(r140, r142);
    let r144 = k.const_idx(4i64);
    let r145 = k.stack(&[r143, r139, r144]);
    let r146 = k.expand(r137, r145);
    let r147 = k.bit_shift_right(r146, r112);
    let r148 = k.bit_and(r147, r122);
    let r149 = k.const_idx(696320i64);
    let r150 = k.const_idx(32i64);
    let r151 = k.mul(r149, r150);
    let r152 = k.const_idx(1i64);
    let r153 = k.mul(r150, r152);
    let r154 = k.div(r151, r153);
    let r155 = k.mul(r154, r150);
    let r156 = k.const_idx(4i64);
    let r157 = k.mul(r155, r156);
    let r158 = k.const_idx(128i64);
    let r159 = k.div(r157, r158);
    let r160 = k.stack(&[r159, r158]);
    let r161 = k.reshape(r148, r160);
    let r162 = k.cast(r161, DType::F32);
    let r163 = k.const_val(1.0f32);
    let r164 = k.const_idx(696320i64);
    let r165 = k.const_idx(32i64);
    let r166 = k.mul(r164, r165);
    let r167 = k.const_idx(1i64);
    let r168 = k.mul(r165, r167);
    let r169 = k.div(r166, r168);
    let r170 = k.mul(r169, r165);
    let r171 = k.const_idx(4i64);
    let r172 = k.mul(r170, r171);
    let r173 = k.const_idx(128i64);
    let r174 = k.div(r172, r173);
    let r175 = k.stack(&[r174, r173]);
    let r176 = k.expand(r163, r175);
    let r177 = k.sub(r162, r176);
    let r178 = k.const_idx(0i64);
    let r179 = k.const_idx(1i64);
    let r180 = k.narrow(r126, 1, r178, r179);
    let r181 = k.cast(r180, DType::U16);
    let r182 = k.const_idx(1i64);
    let r183 = k.const_idx(1i64);
    let r184 = k.narrow(r126, 1, r182, r183);
    let r185 = k.cast(r184, DType::U16);
    let r186 = k.const_val(8u16);
    let r187 = k.const_idx(696320i64);
    let r188 = k.const_idx(1i64);
    let r189 = k.stack(&[r187, r188]);
    let r190 = k.expand(r186, r189);
    let r191 = k.bit_shift_left(r185, r190);
    let r192 = k.bit_or(r181, r191);
    let r193 = k.bitcast(r192, DType::F16);
    let r194 = k.cast(r193, DType::F32);
    let r195 = k.const_idx(696320i64);
    let r196 = k.const_idx(32i64);
    let r197 = k.mul(r195, r196);
    let r198 = k.const_idx(1i64);
    let r199 = k.mul(r196, r198);
    let r200 = k.div(r197, r199);
    let r201 = k.mul(r200, r196);
    let r202 = k.const_idx(4i64);
    let r203 = k.mul(r201, r202);
    let r204 = k.const_idx(128i64);
    let r205 = k.div(r203, r204);
    let r206 = k.stack(&[r205, r204]);
    let r207 = k.expand(r194, r206);
    let r208 = k.mul(r177, r207);
    let r209 = k.const_idx(696320i64);
    let r210 = k.const_idx(32i64);
    let r211 = k.mul(r209, r210);
    let r212 = k.const_idx(1i64);
    let r213 = k.mul(r210, r212);
    let r214 = k.div(r211, r213);
    let r215 = k.mul(r214, r210);
    let r216 = k.const_idx(4i64);
    let r217 = k.mul(r215, r216);
    let r218 = k.const_idx(128i64);
    let r219 = k.div(r217, r218);
    let r220 = k.mul(r219, r218);
    let r221 = k.reshape(r208, r220);
    let r222 = k.const_idx(17408i64);
    let r223 = k.const_idx(5120i64);
    let r224 = k.stack(&[r222, r223]);
    let r225 = k.reshape(r221, r224);
    let r226 = k.permute(r225, &[1, 0]);
    let r227 = k.permute(r226, &[1, 0]);
    let r228 = k.const_idx(1i64);
    let r229 = k.const_idx(17408i64);
    let r230 = k.const_idx(5120i64);
    let r231 = k.stack(&[r228, r229, r230]);
    let r232 = k.reshape(r227, r231);
    let r233 = k.const_idx(1i64);
    let r234 = k.const_idx(5120i64);
    let r235 = k.mul(r233, r234);
    let r236 = k.const_idx(1024i64);
    let r237 = k.div(r235, r236);
    let r238 = k.stack(&[r237, r236]);
    let r239 = k.param_shape(DType::F32, r238);
    let r240 = k.const_val(0.03125f32);
    let r241 = k.const_idx(1i64);
    let r242 = k.const_idx(5120i64);
    let r243 = k.mul(r241, r242);
    let r244 = k.const_idx(1024i64);
    let r245 = k.div(r243, r244);
    let r246 = k.stack(&[r245, r244]);
    let r247 = k.expand(r240, r246);
    let r248 = k.mul(r239, r247);
    let r249 = k.const_idx(1i64);
    let r250 = k.const_idx(5120i64);
    let r251 = k.stack(&[r249, r250]);
    let r252 = k.reshape(r248, r251);
    let r253 = k.const_idx(1i64);
    let r254 = k.const_idx(5120i64);
    let r255 = k.mul(r253, r254);
    let r256 = k.const_idx(160i64);
    let r257 = k.const_idx(32i64);
    let r258 = k.mul(r256, r257);
    let r259 = k.div(r255, r258);
    let r260 = k.stack(&[r259, r256, r257]);
    let r261 = k.reshape(r252, r260);
    let r262 = k.const_val(0.0f32);
    let r263 = k.const_idx(1i64);
    let r264 = k.const_idx(160i64);
    let r265 = k.const_idx(32i64);
    let r266 = k.stack(&[r263, r264, r265]);
    let r267 = k.expand(r262, r266);
    let r268 = k.const_val(2.0f32);
    let r269 = k.const_idx(1i64);
    let r270 = k.const_idx(160i64);
    let r271 = k.const_idx(32i64);
    let r272 = k.stack(&[r269, r270, r271]);
    let r273 = k.expand(r268, r272);
    let r274 = k.const_val(0.5f32);
    let r275 = k.const_idx(1i64);
    let r276 = k.const_idx(160i64);
    let r277 = k.const_idx(32i64);
    let r278 = k.stack(&[r275, r276, r277]);
    let r279 = k.expand(r274, r278);
    let r280 = k.const_val(-1.0f32);
    let r281 = k.const_idx(1i64);
    let r282 = k.const_idx(160i64);
    let r283 = k.const_idx(32i64);
    let r284 = k.stack(&[r281, r282, r283]);
    let r285 = k.expand(r280, r284);
    let r286 = k.const_idx(1i64);
    let r287 = k.const_idx(5120i64);
    let r288 = k.mul(r286, r287);
    let r289 = k.const_idx(160i64);
    let r290 = k.const_idx(32i64);
    let r291 = k.mul(r289, r290);
    let r292 = k.div(r288, r291);
    let r293 = k.stack(&[r292, r289, r286]);
    let r294 = k.param_shape(DType::F32, r293);
    let r295 = k.const_idx(1i64);
    let r296 = k.const_idx(5120i64);
    let r297 = k.mul(r295, r296);
    let r298 = k.const_idx(160i64);
    let r299 = k.const_idx(32i64);
    let r300 = k.mul(r298, r299);
    let r301 = k.div(r297, r300);
    let r302 = k.stack(&[r301, r298, r299]);
    let r303 = k.expand(r294, r302);
    let r304 = k.div(r261, r303);
    let r305 = k.cmpgt(r304, r267);
    let r306 = k.trunc(r304);
    let r307 = k.div(r306, r273);
    let r308 = k.trunc(r307);
    let r309 = k.equal(r308, r307);
    let r310 = k.equal(r305, r309);
    let r311 = k.sub(r304, r279);
    let r312 = k.neg(r311);
    let r313 = k.floor(r312);
    let r314 = k.mul(r313, r285);
    let r315 = k.add(r304, r279);
    let r316 = k.floor(r315);
    let r317 = k.select(r310, r314, r316);
    let r318 = k.cast(r317, DType::I8);
    let r319 = k.cast(r318, DType::F32);
    let r320 = k.mul(r319, r303);
    let r321 = k.const_idx(1i64);
    let r322 = k.const_idx(5120i64);
    let r323 = k.mul(r321, r322);
    let r324 = k.const_idx(160i64);
    let r325 = k.const_idx(32i64);
    let r326 = k.mul(r324, r325);
    let r327 = k.div(r323, r326);
    let r328 = k.mul(r327, r324);
    let r329 = k.mul(r328, r325);
    let r330 = k.div(r329, r322);
    let r331 = k.stack(&[r330, r322]);
    let r332 = k.reshape(r320, r331);
    let r333 = k.const_idx(1i64);
    let r334 = k.const_idx(5120i64);
    let r335 = k.mul(r333, r334);
    let r336 = k.const_idx(160i64);
    let r337 = k.const_idx(32i64);
    let r338 = k.mul(r336, r337);
    let r339 = k.div(r335, r338);
    let r340 = k.mul(r339, r336);
    let r341 = k.mul(r340, r337);
    let r342 = k.div(r341, r334);
    let r343 = k.stack(&[r342, r333, r334]);
    let r344 = k.reshape(r332, r343);
    let r345 = k.const_idx(1i64);
    let r346 = k.const_idx(17408i64);
    let r347 = k.const_idx(5120i64);
    let r348 = k.stack(&[r345, r346, r347]);
    let r349 = k.expand(r344, r348);
    let r350 = k.mul(r349, r232);
    let r351 = k.reduce_sum(r350, r230);
    let r352 = k.neg(r351);
    let r353 = k.const_idx(1i64);
    let r354 = k.const_idx(17408i64);
    let r355 = k.stack(&[r353, r354]);
    let r356 = k.param_shape(DType::F32, r355);
    let r357 = k.mul(r352, r356);
    let r358 = k.exp2(r357);
    let r359 = k.const_idx(1i64);
    let r360 = k.const_idx(17408i64);
    let r361 = k.stack(&[r359, r360]);
    let r362 = k.param_shape(DType::F32, r361);
    let r363 = k.add(r358, r362);
    let r364 = k.div(r362, r363);
    let r365 = k.mul(r351, r364);
    let r366 = k.const_idx(1i64);
    let r367 = k.const_idx(4i64);
    let r368 = k.expand(r366, r367);
    let r369 = k.const_idx(3i64);
    let r370 = k.const_idx(4i64);
    let r371 = k.const_idx(3i64);
    let r372 = k.add(r370, r371);
    let r373 = k.const_idx(0i64);
    let r374 = k.add(r372, r373);
    let r375 = k.pad(r368, 0, r369, r374);
    let r376 = k.const_val(true);
    let r377 = k.const_idx(4i64);
    let r378 = k.expand(r376, r377);
    let r379 = k.const_idx(3i64);
    let r380 = k.const_idx(4i64);
    let r381 = k.const_idx(3i64);
    let r382 = k.add(r380, r381);
    let r383 = k.const_idx(0i64);
    let r384 = k.add(r382, r383);
    let r385 = k.pad(r378, 0, r379, r384);
    let r386 = k.const_idx(0i64);
    let r387 = k.const_idx(7i64);
    let r388 = k.expand(r386, r387);
    let r389 = k.select(r385, r388, r388);
    let r390 = k.add(r375, r389);
    let r391 = k.const_idx(1i64);
    let r392 = k.const_idx(7i64);
    let r393 = k.stack(&[r391, r392]);
    let r394 = k.reshape(r390, r393);
    let r395 = k.const_idx(5i64);
    let r396 = k.const_idx(7i64);
    let r397 = k.stack(&[r395, r396]);
    let r398 = k.expand(r394, r397);
    let r399 = k.const_idx(35i64);
    let r400 = k.reshape(r398, r399);
    let r401 = k.const_idx(0i64);
    let r402 = k.const_idx(35i64);
    let r403 = k.const_idx(0i64);
    let r404 = k.add(r402, r403);
    let r405 = k.const_idx(-3i64);
    let r406 = k.add(r404, r405);
    let r407 = k.pad(r400, 0, r401, r406);
    let r408 = k.const_idx(4i64);
    let r409 = k.const_idx(8i64);
    let r410 = k.stack(&[r408, r409]);
    let r411 = k.reshape(r407, r410);
    let r412 = k.const_idx(0i64);
    let r413 = k.const_idx(4i64);
    let r414 = k.const_idx(0i64);
    let r415 = k.add(r413, r414);
    let r416 = k.add(r415, r414);
    let r417 = k.pad(r411, 0, r412, r416);
    let r418 = k.const_idx(0i64);
    let r419 = k.const_idx(8i64);
    let r420 = k.const_idx(0i64);
    let r421 = k.add(r419, r420);
    let r422 = k.const_idx(-4i64);
    let r423 = k.add(r421, r422);
    let r424 = k.pad(r417, 1, r418, r423);
    let r425 = k.const_idx(4i64);
    let r426 = k.const_idx(1i64);
    let r427 = k.stack(&[r425, r425, r426]);
    let r428 = k.reshape(r424, r427);
    let r429 = k.const_idx(0i64);
    let r430 = k.const_idx(4i64);
    let r431 = k.const_idx(0i64);
    let r432 = k.add(r430, r431);
    let r433 = k.add(r432, r431);
    let r434 = k.pad(r428, 0, r429, r433);
    let r435 = k.const_idx(0i64);
    let r436 = k.const_idx(4i64);
    let r437 = k.const_idx(0i64);
    let r438 = k.add(r436, r437);
    let r439 = k.add(r438, r437);
    let r440 = k.pad(r434, 1, r435, r439);
    let r441 = k.const_idx(0i64);
    let r442 = k.const_idx(1i64);
    let r443 = k.const_idx(0i64);
    let r444 = k.add(r442, r443);
    let r445 = k.add(r444, r443);
    let r446 = k.pad(r440, 2, r441, r445);
    let r447 = k.const_idx(4i64);
    let r448 = k.stack(&[r447, r447]);
    let r449 = k.reshape(r446, r448);
    let r450 = k.permute(r449, &[1, 0]);
    let r451 = k.reduce_sum(r450, r447);
    let r452 = k.const_idx(0i64);
    let r453 = k.const_idx(4i64);
    let r454 = k.expand(r452, r453);
    let r455 = k.add(r451, r454);
    let r456 = k.const_idx(1i64);
    let r457 = k.const_idx(4i64);
    let r458 = k.expand(r456, r457);
    let r459 = k.sub(r455, r458);
    let r460 = k.cast(r459, DType::U8);
    let r461 = k.const_val(2u8);
    let r462 = k.const_idx(4i64);
    let r463 = k.expand(r461, r462);
    let r464 = k.mul(r460, r463);
    let r465 = k.const_idx(1i64);
    let r466 = k.const_idx(4i64);
    let r467 = k.stack(&[r465, r465, r466]);
    let r468 = k.reshape(r464, r467);
    let r469 = k.const_idx(696320i64);
    let r470 = k.const_idx(32i64);
    let r471 = k.mul(r469, r470);
    let r472 = k.const_idx(1i64);
    let r473 = k.mul(r470, r472);
    let r474 = k.div(r471, r473);
    let r475 = k.const_idx(4i64);
    let r476 = k.stack(&[r474, r470, r475]);
    let r477 = k.expand(r468, r476);
    let r478 = k.const_val(3u8);
    let r479 = k.const_idx(696320i64);
    let r480 = k.const_idx(32i64);
    let r481 = k.mul(r479, r480);
    let r482 = k.const_idx(1i64);
    let r483 = k.mul(r480, r482);
    let r484 = k.div(r481, r483);
    let r485 = k.const_idx(4i64);
    let r486 = k.stack(&[r484, r480, r485]);
    let r487 = k.expand(r478, r486);
    let r488 = k.const_idx(696320i64);
    let r489 = k.const_idx(34i64);
    let r490 = k.stack(&[r488, r489]);
    let r491 = k.param_shape(DType::U8, r490);
    let r492 = k.const_idx(2i64);
    let r493 = k.const_idx(32i64);
    let r494 = k.narrow(r491, 1, r492, r493);
    let r495 = k.const_idx(696320i64);
    let r496 = k.const_idx(32i64);
    let r497 = k.mul(r495, r496);
    let r498 = k.const_idx(1i64);
    let r499 = k.mul(r496, r498);
    let r500 = k.div(r497, r499);
    let r501 = k.stack(&[r500, r496, r498]);
    let r502 = k.reshape(r494, r501);
    let r503 = k.const_idx(696320i64);
    let r504 = k.const_idx(32i64);
    let r505 = k.mul(r503, r504);
    let r506 = k.const_idx(1i64);
    let r507 = k.mul(r504, r506);
    let r508 = k.div(r505, r507);
    let r509 = k.const_idx(4i64);
    let r510 = k.stack(&[r508, r504, r509]);
    let r511 = k.expand(r502, r510);
    let r512 = k.bit_shift_right(r511, r477);
    let r513 = k.bit_and(r512, r487);
    let r514 = k.const_idx(696320i64);
    let r515 = k.const_idx(32i64);
    let r516 = k.mul(r514, r515);
    let r517 = k.const_idx(1i64);
    let r518 = k.mul(r515, r517);
    let r519 = k.div(r516, r518);
    let r520 = k.mul(r519, r515);
    let r521 = k.const_idx(4i64);
    let r522 = k.mul(r520, r521);
    let r523 = k.const_idx(128i64);
    let r524 = k.div(r522, r523);
    let r525 = k.stack(&[r524, r523]);
    let r526 = k.reshape(r513, r525);
    let r527 = k.cast(r526, DType::F32);
    let r528 = k.const_val(1.0f32);
    let r529 = k.const_idx(696320i64);
    let r530 = k.const_idx(32i64);
    let r531 = k.mul(r529, r530);
    let r532 = k.const_idx(1i64);
    let r533 = k.mul(r530, r532);
    let r534 = k.div(r531, r533);
    let r535 = k.mul(r534, r530);
    let r536 = k.const_idx(4i64);
    let r537 = k.mul(r535, r536);
    let r538 = k.const_idx(128i64);
    let r539 = k.div(r537, r538);
    let r540 = k.stack(&[r539, r538]);
    let r541 = k.expand(r528, r540);
    let r542 = k.sub(r527, r541);
    let r543 = k.const_idx(0i64);
    let r544 = k.const_idx(1i64);
    let r545 = k.narrow(r491, 1, r543, r544);
    let r546 = k.cast(r545, DType::U16);
    let r547 = k.const_idx(1i64);
    let r548 = k.const_idx(1i64);
    let r549 = k.narrow(r491, 1, r547, r548);
    let r550 = k.cast(r549, DType::U16);
    let r551 = k.const_val(8u16);
    let r552 = k.const_idx(696320i64);
    let r553 = k.const_idx(1i64);
    let r554 = k.stack(&[r552, r553]);
    let r555 = k.expand(r551, r554);
    let r556 = k.bit_shift_left(r550, r555);
    let r557 = k.bit_or(r546, r556);
    let r558 = k.bitcast(r557, DType::F16);
    let r559 = k.cast(r558, DType::F32);
    let r560 = k.const_idx(696320i64);
    let r561 = k.const_idx(32i64);
    let r562 = k.mul(r560, r561);
    let r563 = k.const_idx(1i64);
    let r564 = k.mul(r561, r563);
    let r565 = k.div(r562, r564);
    let r566 = k.mul(r565, r561);
    let r567 = k.const_idx(4i64);
    let r568 = k.mul(r566, r567);
    let r569 = k.const_idx(128i64);
    let r570 = k.div(r568, r569);
    let r571 = k.stack(&[r570, r569]);
    let r572 = k.expand(r559, r571);
    let r573 = k.mul(r542, r572);
    let r574 = k.const_idx(696320i64);
    let r575 = k.const_idx(32i64);
    let r576 = k.mul(r574, r575);
    let r577 = k.const_idx(1i64);
    let r578 = k.mul(r575, r577);
    let r579 = k.div(r576, r578);
    let r580 = k.mul(r579, r575);
    let r581 = k.const_idx(4i64);
    let r582 = k.mul(r580, r581);
    let r583 = k.const_idx(128i64);
    let r584 = k.div(r582, r583);
    let r585 = k.mul(r584, r583);
    let r586 = k.reshape(r573, r585);
    let r587 = k.const_idx(17408i64);
    let r588 = k.const_idx(5120i64);
    let r589 = k.stack(&[r587, r588]);
    let r590 = k.reshape(r586, r589);
    let r591 = k.permute(r590, &[1, 0]);
    let r592 = k.permute(r591, &[1, 0]);
    let r593 = k.const_idx(1i64);
    let r594 = k.const_idx(17408i64);
    let r595 = k.const_idx(5120i64);
    let r596 = k.stack(&[r593, r594, r595]);
    let r597 = k.reshape(r592, r596);
    let r598 = k.const_val(0.03125f32);
    let r599 = k.const_idx(1i64);
    let r600 = k.const_idx(5120i64);
    let r601 = k.mul(r599, r600);
    let r602 = k.const_idx(1024i64);
    let r603 = k.div(r601, r602);
    let r604 = k.stack(&[r603, r602]);
    let r605 = k.expand(r598, r604);
    let r606 = k.mul(r239, r605);
    let r607 = k.const_idx(1i64);
    let r608 = k.const_idx(5120i64);
    let r609 = k.stack(&[r607, r608]);
    let r610 = k.reshape(r606, r609);
    let r611 = k.const_idx(1i64);
    let r612 = k.const_idx(5120i64);
    let r613 = k.mul(r611, r612);
    let r614 = k.const_idx(160i64);
    let r615 = k.const_idx(32i64);
    let r616 = k.mul(r614, r615);
    let r617 = k.div(r613, r616);
    let r618 = k.stack(&[r617, r614, r615]);
    let r619 = k.reshape(r610, r618);
    let r620 = k.const_val(0.0f32);
    let r621 = k.const_idx(1i64);
    let r622 = k.const_idx(160i64);
    let r623 = k.const_idx(32i64);
    let r624 = k.stack(&[r621, r622, r623]);
    let r625 = k.expand(r620, r624);
    let r626 = k.const_val(2.0f32);
    let r627 = k.const_idx(1i64);
    let r628 = k.const_idx(160i64);
    let r629 = k.const_idx(32i64);
    let r630 = k.stack(&[r627, r628, r629]);
    let r631 = k.expand(r626, r630);
    let r632 = k.const_val(0.5f32);
    let r633 = k.const_idx(1i64);
    let r634 = k.const_idx(160i64);
    let r635 = k.const_idx(32i64);
    let r636 = k.stack(&[r633, r634, r635]);
    let r637 = k.expand(r632, r636);
    let r638 = k.const_val(-1.0f32);
    let r639 = k.const_idx(1i64);
    let r640 = k.const_idx(160i64);
    let r641 = k.const_idx(32i64);
    let r642 = k.stack(&[r639, r640, r641]);
    let r643 = k.expand(r638, r642);
    let r644 = k.const_idx(1i64);
    let r645 = k.const_idx(5120i64);
    let r646 = k.mul(r644, r645);
    let r647 = k.const_idx(160i64);
    let r648 = k.const_idx(32i64);
    let r649 = k.mul(r647, r648);
    let r650 = k.div(r646, r649);
    let r651 = k.stack(&[r650, r647, r648]);
    let r652 = k.expand(r294, r651);
    let r653 = k.div(r619, r652);
    let r654 = k.cmpgt(r653, r625);
    let r655 = k.trunc(r653);
    let r656 = k.div(r655, r631);
    let r657 = k.trunc(r656);
    let r658 = k.equal(r657, r656);
    let r659 = k.equal(r654, r658);
    let r660 = k.sub(r653, r637);
    let r661 = k.neg(r660);
    let r662 = k.floor(r661);
    let r663 = k.mul(r662, r643);
    let r664 = k.add(r653, r637);
    let r665 = k.floor(r664);
    let r666 = k.select(r659, r663, r665);
    let r667 = k.cast(r666, DType::I8);
    let r668 = k.cast(r667, DType::F32);
    let r669 = k.mul(r668, r652);
    let r670 = k.const_idx(1i64);
    let r671 = k.const_idx(5120i64);
    let r672 = k.mul(r670, r671);
    let r673 = k.const_idx(160i64);
    let r674 = k.const_idx(32i64);
    let r675 = k.mul(r673, r674);
    let r676 = k.div(r672, r675);
    let r677 = k.mul(r676, r673);
    let r678 = k.mul(r677, r674);
    let r679 = k.div(r678, r671);
    let r680 = k.stack(&[r679, r671]);
    let r681 = k.reshape(r669, r680);
    let r682 = k.const_idx(1i64);
    let r683 = k.const_idx(5120i64);
    let r684 = k.mul(r682, r683);
    let r685 = k.const_idx(160i64);
    let r686 = k.const_idx(32i64);
    let r687 = k.mul(r685, r686);
    let r688 = k.div(r684, r687);
    let r689 = k.mul(r688, r685);
    let r690 = k.mul(r689, r686);
    let r691 = k.div(r690, r683);
    let r692 = k.stack(&[r691, r682, r683]);
    let r693 = k.reshape(r681, r692);
    let r694 = k.const_idx(1i64);
    let r695 = k.const_idx(17408i64);
    let r696 = k.const_idx(5120i64);
    let r697 = k.stack(&[r694, r695, r696]);
    let r698 = k.expand(r693, r697);
    let r699 = k.mul(r698, r597);
    let r700 = k.reduce_sum(r699, r595);
    let r701 = k.mul(r365, r700);
    let r702 = k.const_idx(1i64);
    let r703 = k.const_idx(17408i64);
    let r704 = k.stack(&[r702, r703]);
    let r705 = k.param_shape(DType::F32, r704);
    let r706 = k.mul(r701, r705);
    let r707 = k.stack(&[r702, r703]);
    let r708 = k.param_mut_shape(DType::F32, r707);
    k.store_plain(r708, r706);
    k.verify();

    let values = k.clone();
    k.kernel_prologue_passes();
    k.default_epilogue();
    k.default_epilogue();
    k.default_epilogue();
    k.default_epilogue();
    let recipe = k.opt_tensorize();
    println!("ffn_gate_up tensorize configs: {}", recipe.nconfigs());
    if recipe.nconfigs() > 0 {
        recipe.apply(&mut k, 0);
    }
    let fuse = k.opt_fuse_loops();
    println!("ffn_gate_up fuse configs: {}", fuse.nconfigs());
    if fuse.nconfigs() > 0 {
        fuse.apply(&mut k, 0);
    }
    let loops: Vec<zyx::kernel::OpId> = {
        let mut ids = Vec::new();
        let mut id = k.head;
        while !id.is_null() {
            if matches!(k.at(id), zyx::kernel::Op::Loop { .. }) {
                ids.push(id);
            }
            id = k.next_op(id);
        }
        ids
    };
    assert_eq!(loops.len(), 1, "gate and up reduce loops fused");
    for id in loops {
        k.split(id, zyx::kernel::SplitMode::Loop, 32);
    }
    k.default_epilogue();
    k.default_epilogue();
    k.debug();
    let recipe = k.opt_tensorize();
    if recipe.nconfigs() > 0 {
        recipe.apply(&mut k, 0);
        k.default_epilogue();
    }
    k.verify();
    let scratch = Tensor::zeros([1, FFN], DType::F32).to(dev)?.contiguous()?;
    let all: Vec<&Tensor> = vec![&gate_w, &act, &d_tensor, &log2e_t, &one_t, &up_w, &signs_f_t, &scratch];
    let (_winner, nanos) = BeamSearch::new().run([k], &all, &[], |_| {}, |_| 0)?;
    let compiled = values.compile()?;
    let out = compiled
        .forward(&[&gate_w, &act, &d_tensor, &log2e_t, &one_t, &up_w, &signs_f_t], vec![[Tensor::from(1), Tensor::from(FFN)]])?
        .pop()
        .unwrap();
    let got: Vec<f32> = out.try_into()?;

    let flop = 2.0 * (2.0 * FFN as f64 * HIDDEN as f64);
    let nanos = nanos as f64;
    let tflops = flop / nanos / 1e3;
    println!(
        "bonsai ffn_gate_up_swiglu [{FFN}x{HIDDEN}]x2: {:.4} ms, {:.2} TFLOP/s (flop {flop:.0}, {nanos:.0} ns)",
        nanos * 1e-6,
        tflops
    );

    let mut xq = vec![0f32; HIDDEN as usize];
    for g in 0..GROUPS as usize {
        let seg = &xv[g * Q8_1_GROUP as usize..(g + 1) * Q8_1_GROUP as usize];
        let d = dvals[g];
        for (j, &v) in seg.iter().enumerate() {
            xq[g * Q8_1_GROUP as usize + j] = (v / d).round_ties_even() as i8 as f32 * d;
        }
    }
    let gw = pq2_values(&gate_packed, FFN, HIDDEN);
    let uw = pq2_values(&up_packed, FFN, HIDDEN);
    let mut want = vec![0f32; FFN as usize];
    for r in 0..FFN as usize {
        let mut gacc = 0f64;
        let mut uacc = 0f64;
        for c in 0..HIDDEN as usize {
            gacc += (xq[c] * gw[r * HIDDEN as usize + c]) as f64;
            uacc += (xq[c] * uw[r * HIDDEN as usize + c]) as f64;
        }
        want[r] = swish(gacc as f32) * uacc as f32 * signs_f[r];
    }
    assert_close(&got, &want, 0.15, 0.05, "ffn_gate_up_swiglu");
    Ok(())
}

/// `delta_step` (`model.rs:642-653`): one decode token of 48 value heads of
/// width 128, `state` `[48, 128, 128]`.
#[test]
fn delta_step_decode() -> Result<(), ZyxError> {
    let q_vals = seq_vals(V_HEADS * SSM_STATE, 13);
    let k_vals = seq_vals(V_HEADS * SSM_STATE, 14);
    let v_vals = seq_vals(V_HEADS * SSM_STATE, 15);
    let g_vals: Vec<f32> = (0..V_HEADS).map(|i| -0.01 * ((i % 4) as f32 + 1.0)).collect();
    let b_vals: Vec<f32> = (0..V_HEADS).map(|i| 0.25 + 0.01 * (i % 3) as f32).collect();
    let state_vals = seq_vals(V_HEADS * SSM_STATE * SSM_STATE, 16);

    let q = Tensor::from_vec(q_vals.clone(), [1, V_HEADS, SSM_STATE])?;
    let k = Tensor::from_vec(k_vals.clone(), [1, V_HEADS, SSM_STATE])?;
    let v = Tensor::from_vec(v_vals.clone(), [1, V_HEADS, SSM_STATE])?;
    let g = Tensor::from_vec(g_vals.clone(), [1, V_HEADS])?;
    let b = Tensor::from_vec(b_vals.clone(), [1, V_HEADS])?;
    let state = Tensor::from_vec(state_vals.clone(), [V_HEADS, SSM_STATE, SSM_STATE])?;

    let tape = Tape::new([&q, &k, &v, &g, &b, &state])?;
    let q = q.squeeze([0]);
    let k = k.squeeze([0]);
    let v = v.squeeze([0]);
    let g = g.squeeze([0]).exp();
    let b = b.squeeze([0]);

    let kv = (state.clone() * k.clone().unsqueeze(2)?).sum([1])?;
    let delta = (v - g.clone().unsqueeze(1)? * kv) * b.unsqueeze(1)?;
    let new_state = state.clone() * g.clone().unsqueeze(1)?.unsqueeze(1)? + k.unsqueeze(2)? * delta.unsqueeze(1)?;
    let core = (new_state.clone() * q.unsqueeze(2)?).sum([1])?;
    let core = core.unsqueeze(0)?;
    tape.realize([&core, &new_state])?;

    let (want_core, want_state) = delta_ref(&q_vals, &k_vals, &v_vals, &g_vals, &b_vals, &state_vals);
    let got_core: Vec<f32> = core.try_into()?;
    let got_state: Vec<f32> = new_state.try_into()?;
    assert_close(&got_core, &want_core, 2e-5, 1e-6, "core");
    assert_close(&got_state, &want_state, 2e-5, 1e-6, "state");
    Ok(())
}

/// The same decode step plus the caller's in-place write
/// (`model.rs:549-554`: `self.state.clone().assign(&new_state)`).
#[test]
fn delta_step_state_assign() -> Result<(), ZyxError> {
    let q_vals = seq_vals(V_HEADS * SSM_STATE, 17);
    let k_vals = seq_vals(V_HEADS * SSM_STATE, 18);
    let v_vals = seq_vals(V_HEADS * SSM_STATE, 19);
    let g_vals: Vec<f32> = (0..V_HEADS).map(|i| -0.01 * ((i % 3) as f32 + 1.0)).collect();
    let b_vals: Vec<f32> = (0..V_HEADS).map(|i| 0.3 + 0.005 * (i % 2) as f32).collect();
    let state_vals = seq_vals(V_HEADS * SSM_STATE * SSM_STATE, 20);

    let q = Tensor::from_vec(q_vals.clone(), [1, V_HEADS, SSM_STATE])?;
    let k = Tensor::from_vec(k_vals.clone(), [1, V_HEADS, SSM_STATE])?;
    let v = Tensor::from_vec(v_vals.clone(), [1, V_HEADS, SSM_STATE])?;
    let g = Tensor::from_vec(g_vals.clone(), [1, V_HEADS])?;
    let b = Tensor::from_vec(b_vals.clone(), [1, V_HEADS])?;
    let state = Tensor::from_vec(state_vals.clone(), [V_HEADS, SSM_STATE, SSM_STATE])?;

    let tape = Tape::new([&q, &k, &v, &g, &b, &state])?;
    let q = q.squeeze([0]);
    let k = k.squeeze([0]);
    let v = v.squeeze([0]);
    let g = g.squeeze([0]).exp();
    let b = b.squeeze([0]);

    let kv = (state.clone() * k.clone().unsqueeze(2)?).sum([1])?;
    let delta = (v - g.clone().unsqueeze(1)? * kv) * b.unsqueeze(1)?;
    let new_state = state.clone() * g.clone().unsqueeze(1)?.unsqueeze(1)? + k.unsqueeze(2)? * delta.unsqueeze(1)?;
    let core = (new_state.clone() * q.unsqueeze(2)?).sum([1])?;
    let core = core.unsqueeze(0)?;
    state.clone().assign(&new_state)?;
    tape.realize([&core, &state])?;

    let (want_core, want_state) = delta_ref(&q_vals, &k_vals, &v_vals, &g_vals, &b_vals, &state_vals);
    let got_core: Vec<f32> = core.try_into()?;
    let got_state: Vec<f32> = state.try_into()?;
    assert_close(&got_core, &want_core, 2e-5, 1e-6, "core");
    assert_close(&got_state, &want_state, 2e-5, 1e-6, "assigned state");
    Ok(())
}

/// Scalar `delta_step` over `[V_HEADS, SSM_STATE, SSM_STATE]`.
fn delta_ref(q: &[f32], k: &[f32], v: &[f32], g: &[f32], b: &[f32], state: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let h = V_HEADS as usize;
    let d = SSM_STATE as usize;
    let mut core = vec![0f32; h * d];
    let mut out = vec![0f32; h * d * d];
    for hh in 0..h {
        let gexp = g[hh].exp();
        let beta = b[hh];
        let mut kv = vec![0f32; d];
        for dd in 0..d {
            for a in 0..d {
                kv[dd] += state[hh * d * d + a * d + dd] * k[hh * d + a];
            }
        }
        let mut delta = vec![0f32; d];
        for dd in 0..d {
            delta[dd] = (v[hh * d + dd] - gexp * kv[dd]) * beta;
        }
        for a in 0..d {
            for dd in 0..d {
                out[hh * d * d + a * d + dd] = state[hh * d * d + a * d + dd] * gexp + k[hh * d + a] * delta[dd];
            }
        }
        for dd in 0..d {
            for a in 0..d {
                core[hh * d + dd] += out[hh * d * d + a * d + dd] * q[hh * d + a];
            }
        }
    }
    (core, out)
}

/// `linear` (`model.rs:585-589`) on the decode row: the folded activation
/// rotation, the `q8_1` activation code/scale, the explicit PQ2_0 code/scale
/// parts and the grouped `I8 x I8 -> I32` contract.
/// Mirrors `ffn_gate`: `[1, 5120] x [17408, 5120]`.
#[test]
fn linear_projection() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    let (packed, w) = pq2_weight(FFN, HIDDEN, 1);
    let x_vals = seq_vals(HIDDEN, 21);
    let x = Tensor::from_vec(x_vals.clone(), [1, HIDDEN])?;
    let rot = Tensor::from_vec(hadamard(BLOCK), [BLOCK, BLOCK])?;
    let signs = Tensor::from_vec(signs_for(HIDDEN), [HIDDEN])?;

    let tape = Tape::new([&w, &rot, &signs])?;
    tape.add(&x)?;
    let out = quantized_linear(&w, &prism_forward(&x, &signs, &rot)?, FFN, HIDDEN)?;
    tape.realize([&out])?;

    let signed: Vec<f32> = x_vals.iter().zip(signs_for(HIDDEN)).map(|(v, s)| v * s).collect();
    let rotated = rotate_ref(&signed, &hadamard(BLOCK));
    let rotated = quantize_row_ref(&rotated);
    let gw = pq2_values(&packed, FFN, HIDDEN);
    let got: Vec<f32> = out.try_into()?;
    let mut want = vec![0f32; FFN as usize];
    for r in 0..FFN as usize {
        let mut acc = 0f32;
        for c in 0..HIDDEN as usize {
            acc += rotated[c] * gw[r * HIDDEN as usize + c];
        }
        want[r] = acc;
    }
    assert_close(&got, &want, 1e-2, 2e-3, "projection");
    Ok(())
}

/// `ffn_forward` (`model.rs:599`): pre-norm, the folded gate/up projections
/// through SwiGLU, the folded down projection and the residual, all in the
/// explicit grouped `I8 x I8 -> I32` form.
#[test]
fn ffn_swiglu() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    let (gate_p, gate_w) = pq2_weight(FFN, HIDDEN, 2);
    let (up_p, up_w) = pq2_weight(FFN, HIDDEN, 3);
    let (down_p, down_w) = pq2_weight(HIDDEN, FFN, 4);
    let norm: Vec<f32> = (0..HIDDEN).map(|i| 0.01 + (i % 5) as f32 * 0.0025).collect();
    let x_vals: Vec<f32> = seq_vals(HIDDEN, 22).iter().map(|v| v * 0.02).collect();

    let norm_t = Tensor::from_vec(norm.clone(), [HIDDEN])?;
    let x = Tensor::from_vec(x_vals.clone(), [1, HIDDEN])?;
    let rot = Tensor::from_vec(hadamard(BLOCK), [BLOCK, BLOCK])?;
    let signs_h = Tensor::from_vec(signs_for(HIDDEN), [HIDDEN])?;
    let signs_f = Tensor::from_vec(signs_for(FFN), [FFN])?;
    let tape = Tape::new([&gate_w, &up_w, &down_w, &norm_t, &rot, &signs_h, &signs_f])?;
    tape.add(&x)?;

    let linear = |x: &Tensor, w: &Tensor, rows: i64, cols: i64| -> Result<Tensor, ZyxError> {
        quantized_linear(w, x, rows, cols)
    };
    // `RMSNorm::forward`, then two folded projections of the same `h`.
    let eps = EPS as f32;
    let h = &x * ((&x * &x).mean_keepdim([-1])? + Tensor::from(EPS).cast(DType::F32)).rsqrt() * &norm_t;
    let gate = linear(&prism_forward(&h, &signs_h, &rot)?, &gate_w, FFN, HIDDEN)?;
    let up = linear(&prism_forward(&h, &signs_h, &rot)?, &up_w, FFN, HIDDEN)?;
    let mid = gate.swish() * &up;
    let down = linear(&prism_forward(&mid, &signs_f, &rot)?, &down_w, HIDDEN, FFN)?;
    let out = &x + &down;
    tape.realize([&out])?;
    let got: Vec<f32> = out.try_into()?;

    // Scalar reference, quantizing each projection's activation to q8_1.
    let ss: f32 = x_vals.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / HIDDEN as f32 + eps).sqrt();
    let hv: Vec<f32> = x_vals.iter().zip(&norm).map(|(v, w)| v * inv * w).collect();
    let h_signed: Vec<f32> = hv.iter().zip(signs_for(HIDDEN)).map(|(v, s)| v * s).collect();
    let h_rot = rotate_ref(&h_signed, &hadamard(BLOCK));
    let h_rot = quantize_row_ref(&h_rot);
    let gw = pq2_values(&gate_p, FFN, HIDDEN);
    let uw = pq2_values(&up_p, FFN, HIDDEN);
    let mut mid_ref = vec![0f32; FFN as usize];
    for r in 0..FFN as usize {
        let mut gacc = 0f32;
        let mut uacc = 0f32;
        for c in 0..HIDDEN as usize {
            let a = h_rot[c];
            gacc += a * gw[r * HIDDEN as usize + c];
            uacc += a * uw[r * HIDDEN as usize + c];
        }
        mid_ref[r] = swish(gacc) * uacc;
    }
    let m_signed: Vec<f32> = mid_ref.iter().zip(signs_for(FFN)).map(|(v, s)| v * s).collect();
    let m_rot = rotate_ref(&m_signed, &hadamard(BLOCK));
    let m_rot = quantize_row_ref(&m_rot);
    let dw = pq2_values(&down_p, HIDDEN, FFN);
    let mut want = vec![0f32; HIDDEN as usize];
    for r in 0..HIDDEN as usize {
        let mut acc = 0f32;
        for c in 0..FFN as usize {
            acc += m_rot[c] * dw[r * FFN as usize + c];
        }
        want[r] = x_vals[r] + acc;
    }
    // The rotated mid is 17408 wide and is cast to F16 before the down dot, so
    // a ~1e-6 f32 reordering in `mid` flips F16 ULPs that the 17408-term sum
    // amplifies to a few percent. The tolerance admits that, and a wrong
    // fusion (a missing rotation, swish or operand) is orders above it.
    assert_close(&got, &want, 0.15, 0.05, "ffn");
    Ok(())
}

/// The embedding step (`model.rs:289-295`) on the full 248320 x 5120 packed
/// table: the block row gather, the PQ2_0 dequant and the inverse rotation
/// (`token_embd.weight` is the one inverse weight).
#[test]
fn embedding_lookup() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    const PICKED: i64 = 7;
    let blocks = VOCAB * BLOCKS_PER_ROW;
    let mut packed = vec![0u8; (blocks * 34) as usize];
    for b in 0..blocks {
        let base = (b * 34) as usize;
        packed[base + 1] = 0x3c;
        packed[base + 2] = (b % 251) as u8;
    }
    let table = Tensor::from(packed.clone()).reshape([blocks, 34])?;
    let ids = Tensor::from_vec(vec![PICKED], [1])?;
    let rot = Tensor::from_vec(hadamard(BLOCK), [BLOCK, BLOCK])?;
    let signs = Tensor::from_vec(signs_for(HIDDEN), [HIDDEN])?;

    let tape = Tape::new([&table, &rot, &signs])?;
    tape.add(&ids)?;
    let row = ids.reshape([1, 1i64])? * BLOCKS_PER_ROW;
    let col = Tensor::arange(0i64, BLOCKS_PER_ROW, 1i64)?.reshape([1i64, BLOCKS_PER_ROW])?;
    let index = (row + col).reshape([BLOCKS_PER_ROW])?.cast(DType::I32);
    let picked = table.index_select(0, index)?;
    let x = picked.dequantize_dense(QDType::PQ2_0, DType::F32)?.reshape([1, HIDDEN])?;
    let x = prism_inverse(&x, &signs, &rot)?;
    tape.realize([&x])?;

    let mut base_vals = vec![0f32; HIDDEN as usize];
    for c in 0..HIDDEN as usize {
        let b = PICKED * BLOCKS_PER_ROW + c as i64 / 128;
        let j = c % 128;
        let q = (packed[(b * 34) as usize + 2 + j / 4] >> (2 * (j % 4))) & 3;
        base_vals[c] = f32::from(q) - 1.0;
    }
    let rotated = rotate_ref(&base_vals, &hadamard(BLOCK));
    let want: Vec<f32> = rotated.iter().zip(signs_for(HIDDEN)).map(|(v, s)| v * s).collect();
    let got: Vec<f32> = x.try_into()?;
    assert_close(&got, &want, 1e-5, 1e-5, "embedding");
    Ok(())
}

/// The Prism rotation pair at the real width (`prism.rs:151-183`): `H (s * x)`
/// then `s * (H z)` must return the input. 5120 = 5 blocks of 1024.
#[test]
fn prism_rotation() -> Result<(), ZyxError> {
    let x_vals = seq_vals(HIDDEN, 23);
    let signs = signs_for(HIDDEN);
    let x = Tensor::from_vec(x_vals.clone(), [1, HIDDEN])?;
    let sign_t = Tensor::from_vec(signs.clone(), [HIDDEN])?;
    let rot = Tensor::from_vec(hadamard(BLOCK), [BLOCK, BLOCK])?;

    let tape = Tape::new([&x, &sign_t, &rot])?;
    let forwarded = prism_forward(&x, &sign_t, &rot)?;
    let back = prism_inverse(&forwarded, &sign_t, &rot)?;
    tape.realize([&forwarded, &back])?;

    let signed: Vec<f32> = x_vals.iter().zip(&signs).map(|(v, s)| v * s).collect();
    let want = rotate_ref(&signed, &hadamard(BLOCK));
    let got: Vec<f32> = forwarded.try_into()?;
    assert_close(&got, &want, 1e-5, 1e-5, "prism forward");
    let round: Vec<f32> = back.try_into()?;
    assert_close(&round, &x_vals, 1e-5, 1e-5, "prism round trip");
    Ok(())
}
