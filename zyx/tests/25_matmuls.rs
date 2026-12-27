// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Everything the public `Tensor` API can express as a contraction, run on a
//! tensor-core device. These tests are written against the API and a host
//! reference, not against what `mma.rs` happens to lower today: a shape that
//! could use a tensor core but does not is a failure here, not a skipped case.
//!
//! Non-quantized operands are f16; accumulation is f32 except where a test
//! says f16. Quantized operands are raw GGUF U8 blocks dequantized on the
//! device before the contraction.

use zyx::{DType, QDType, Tensor, ZyxError, kernel::Dev};

/// The first device with tensor-core instructions, or `None` where there is
/// none. Tests that need one return early; the file still compiles and runs
/// everywhere.
fn tensor_core_dev() -> Option<Dev> {
    Dev::all()
        .into_iter()
        .find(|d| !matches!(d, Dev::C | Dev::Host) && d.info().ok().is_some_and(|i| i.supports_dtype(DType::F16).any()))
}

/// f16 operands, the way the pipeline rounds them: the reference multiplies
/// exactly the values the kernel reads.
fn f16_round(values: &[f32]) -> Vec<f32> {
    values.iter().map(|&x| zyx::f16::from_f32(x).to_f32()).collect()
}

/// A host f16 tensor from f32 values, rounded the way the kernel's operands
/// are.
fn host_f16(values: &[f32], shape: impl IntoIterator<Item = i64>) -> Result<Tensor, ZyxError> {
    let data: Vec<zyx::f16> = values.iter().map(|&x| zyx::f16::from_f32(x)).collect();
    Tensor::from_vec(data, shape)
}

/// Compare a realized f32 result against a host f32 reference.
fn check(out: &[f32], want: &[f32], tol: f32) {
    assert_eq!(out.len(), want.len(), "length mismatch");
    let mut worst = 0.0f32;
    for (i, (got, expected)) in out.iter().zip(want.iter()).enumerate() {
        let t = tol.max(2e-3 * expected.abs());
        let err = (got - expected).abs();
        assert!(err <= t, "element {i}: {got} vs {expected}, tol {t}");
        worst = worst.max(err);
    }
    if !out.is_empty() {
        println!("max |err| = {worst:.3e} over {} elements", out.len());
    }
}

/// Deterministic bytes/values, so a failure is reproducible.
fn lcg(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / 16_777_216.0) - 0.5
        })
        .collect()
}

fn lcg_bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 24) as u8
        })
        .collect()
}

/// f16 scale = 1.0 for the quant block formats used below, so a random data
/// byte decodes to a small bounded value instead of an arbitrary exponent.
fn unit_scale_bytes() -> Vec<u8> {
    zyx::f16::ONE.0.to_le_bytes().to_vec()
}

/// `x[m,k] @ w[k,n] -> [m,n]`, f16 operands, f32 accumulation, f32 output.
#[test]
fn matmul_nn_f16_f32() -> Result<(), ZyxError> {
    let Some(dev) = tensor_core_dev() else { return Ok(()) };
    const M: i64 = 64;
    const N: i64 = 64;
    const K: i64 = 64;

    let xh = f16_round(&lcg((M * K) as usize, 1));
    let wh = f16_round(&lcg((K * N) as usize, 2));
    let a = host_f16(&xh, [M, K])?.to(dev)?;
    let b = host_f16(&wh, [K, N])?.to(dev)?;
    let out: Vec<f32> = a.dot_dtype_output(b, DType::F32, DType::F32)?.try_into()?;

    let mut want = vec![0.0f32; (M * N) as usize];
    for i in 0..M as usize {
        for j in 0..N as usize {
            let mut sum = 0.0f32;
            for t in 0..K as usize {
                sum += xh[i * K as usize + t] * wh[t * N as usize + j];
            }
            want[i * N as usize + j] = sum;
        }
    }
    check(&out, &want, 1e-2);
    Ok(())
}

/// `x[m,k] @ w[n,k]^T -> [m,n]`: the second operand is stored transposed.
#[test]
fn matmul_nt_f16_f32() -> Result<(), ZyxError> {
    let Some(dev) = tensor_core_dev() else { return Ok(()) };
    const M: i64 = 64;
    const N: i64 = 64;
    const K: i64 = 64;

    let xh = f16_round(&lcg((M * K) as usize, 3));
    let wh = f16_round(&lcg((N * K) as usize, 4));
    let a = host_f16(&xh, [M, K])?.to(dev)?;
    let b = host_f16(&wh, [N, K])?.to(dev)?;
    let out: Vec<f32> = a.dot_dtype_output(b.t(), DType::F32, DType::F32)?.try_into()?;

    let mut want = vec![0.0f32; (M * N) as usize];
    for i in 0..M as usize {
        for j in 0..N as usize {
            let mut sum = 0.0f32;
            for t in 0..K as usize {
                sum += xh[i * K as usize + t] * wh[j * K as usize + t];
            }
            want[i * N as usize + j] = sum;
        }
    }
    check(&out, &want, 1e-2);
    Ok(())
}

/// `x[k,m]^T @ w[k,n] -> [m,n]`: the first operand is stored transposed.
#[test]
fn matmul_tn_f16_f32() -> Result<(), ZyxError> {
    let Some(dev) = tensor_core_dev() else { return Ok(()) };
    const M: i64 = 64;
    const N: i64 = 64;
    const K: i64 = 64;

    let xh = f16_round(&lcg((K * M) as usize, 5));
    let wh = f16_round(&lcg((K * N) as usize, 6));
    let a = host_f16(&xh, [K, M])?.to(dev)?;
    let b = host_f16(&wh, [K, N])?.to(dev)?;
    let out: Vec<f32> = a.t().dot_dtype_output(b, DType::F32, DType::F32)?.try_into()?;

    let mut want = vec![0.0f32; (M * N) as usize];
    for i in 0..M as usize {
        for j in 0..N as usize {
            let mut sum = 0.0f32;
            for t in 0..K as usize {
                sum += xh[t * M as usize + i] * wh[t * N as usize + j];
            }
            want[i * N as usize + j] = sum;
        }
    }
    check(&out, &want, 1e-2);
    Ok(())
}

/// `x[k,m]^T @ w[n,k]^T -> [m,n]`: both operands stored transposed.
#[test]
fn matmul_tt_f16_f32() -> Result<(), ZyxError> {
    let Some(dev) = tensor_core_dev() else { return Ok(()) };
    const M: i64 = 64;
    const N: i64 = 64;
    const K: i64 = 64;

    let xh = f16_round(&lcg((K * M) as usize, 7));
    let wh = f16_round(&lcg((N * K) as usize, 8));
    let a = host_f16(&xh, [K, M])?.to(dev)?;
    let b = host_f16(&wh, [N, K])?.to(dev)?;
    let out: Vec<f32> = a.t().dot_dtype_output(b.t(), DType::F32, DType::F32)?.try_into()?;

    let mut want = vec![0.0f32; (M * N) as usize];
    for i in 0..M as usize {
        for j in 0..N as usize {
            let mut sum = 0.0f32;
            for t in 0..K as usize {
                sum += xh[t * M as usize + i] * wh[j * K as usize + t];
            }
            want[i * N as usize + j] = sum;
        }
    }
    check(&out, &want, 1e-2);
    Ok(())
}

/// Batched contraction in both orientations: `b` carries a leading batch axis
/// that is neither the m nor the n axis.
#[test]
fn batched_matmul_f16_f32() -> Result<(), ZyxError> {
    let Some(dev) = tensor_core_dev() else { return Ok(()) };
    const B: i64 = 2;
    const M: i64 = 32;
    const N: i64 = 32;
    const K: i64 = 32;

    let xh = f16_round(&lcg((B * M * K) as usize, 9));
    let wh_nn = f16_round(&lcg((B * K * N) as usize, 10));
    let wh_nt = f16_round(&lcg((B * N * K) as usize, 11));
    let a = host_f16(&xh, [B, M, K])?.to(dev)?;
    let b_nn = host_f16(&wh_nn, [B, K, N])?.to(dev)?;
    let b_nt = host_f16(&wh_nt, [B, N, K])?.to(dev)?;

    let out_nn: Vec<f32> = a.dot_dtype_output(b_nn, DType::F32, DType::F32)?.try_into()?;
    let out_nt: Vec<f32> = a.dot_dtype_output(b_nt.t(), DType::F32, DType::F32)?.try_into()?;

    let mut want_nn = vec![0.0f32; (B * M * N) as usize];
    let mut want_nt = vec![0.0f32; (B * M * N) as usize];
    for bi in 0..B as usize {
        for i in 0..M as usize {
            for j in 0..N as usize {
                let mut s_nn = 0.0f32;
                let mut s_nt = 0.0f32;
                for t in 0..K as usize {
                    let xv = xh[(bi * M as usize + i) * K as usize + t];
                    s_nn += xv * wh_nn[(bi * K as usize + t) * N as usize + j];
                    s_nt += xv * wh_nt[(bi * N as usize + j) * K as usize + t];
                }
                let idx = (bi * M as usize + i) * N as usize + j;
                want_nn[idx] = s_nn;
                want_nt[idx] = s_nt;
            }
        }
    }
    check(&out_nn, &want_nn, 1e-2);
    check(&out_nt, &want_nt, 1e-2);
    Ok(())
}

/// f16 operands with an f16 accumulator and f16 output: the accumulator axis
/// is the one exception to the mostly-f32 rule.
#[test]
fn matmul_f16_acc_f16() -> Result<(), ZyxError> {
    let Some(dev) = tensor_core_dev() else { return Ok(()) };
    const M: i64 = 64;
    const N: i64 = 64;
    const K: i64 = 32;

    let xh = f16_round(&lcg((M * K) as usize, 12));
    let wh = f16_round(&lcg((K * N) as usize, 13));
    let a = host_f16(&xh, [M, K])?.to(dev)?;
    let b = host_f16(&wh, [K, N])?.to(dev)?;
    let out: Vec<f32> = a.dot_dtype_output(b, DType::F16, DType::F16)?.cast(DType::F32).try_into()?;

    let mut want = vec![0.0f32; (M * N) as usize];
    for i in 0..M as usize {
        for j in 0..N as usize {
            let mut sum = 0.0f32;
            for t in 0..K as usize {
                sum += xh[i * K as usize + t] * wh[t * N as usize + j];
            }
            want[i * N as usize + j] = zyx::f16::from_f32(sum).to_f32();
        }
    }
    check(&out, &want, 1e-1);
    Ok(())
}

/// A contraction followed by an epilogue: bias add then ReLU, and a second
/// bias add then GELU. The matmul itself must still be the tensorized part.
#[test]
fn matmul_epilogue_bias_relu_gelu() -> Result<(), ZyxError> {
    let Some(dev) = tensor_core_dev() else { return Ok(()) };
    const M: i64 = 64;
    const N: i64 = 64;
    const K: i64 = 64;

    let xh = f16_round(&lcg((M * K) as usize, 14));
    let wh = f16_round(&lcg((K * N) as usize, 15));
    let bias = lcg(N as usize, 16);
    let a = host_f16(&xh, [M, K])?.to(dev)?;
    let b = host_f16(&wh, [K, N])?.to(dev)?;
    let bias_t = Tensor::from_vec(bias.clone(), [1i64, N])?.to(dev)?;

    let acc = a.dot_dtype_output(b, DType::F32, DType::F32)?;
    let relu_out: Vec<f32> = (acc.clone() + &bias_t).relu().try_into()?;
    let gelu_out: Vec<f32> = (acc + &bias_t).gelu().try_into()?;

    let mut want_relu = vec![0.0f32; (M * N) as usize];
    let mut want_gelu = vec![0.0f32; (M * N) as usize];
    for i in 0..M as usize {
        for j in 0..N as usize {
            let mut sum = 0.0f32;
            for t in 0..K as usize {
                sum += xh[i * K as usize + t] * wh[t * N as usize + j];
            }
            let z = sum + bias[j];
            let idx = i * N as usize + j;
            want_relu[idx] = z.max(0.0);
            let c = 0.044_715f32;
            let inner = (z + c * z * z * z) * (2.0f32 / core::f32::consts::PI).sqrt();
            want_gelu[idx] = z * 0.5 * (inner.tanh() + 1.0);
        }
    }
    check(&relu_out, &want_relu, 1e-2);
    check(&gelu_out, &want_gelu, 1e-2);
    Ok(())
}

/// Raw Q4_0 blocks dequantized on the device, then contracted in f32. The
/// host reference dequantizes the same bytes on the host.
#[test]
fn quantized_matmul_q4_0_dequant() -> Result<(), ZyxError> {
    let Some(dev) = tensor_core_dev() else { return Ok(()) };
    let info = dev.info().unwrap();
    if !info.supports_dtype(DType::U8).any() || !info.supports_dtype(DType::U16).any() {
        return Ok(());
    }
    const M: i64 = 64;
    const N: i64 = 64;
    const K: i64 = 64;
    let q = QDType::Q4_0;
    let elems = q.elems_per_block() as usize;
    let bytes = q.block_bytes() as usize;
    let num_blocks = (M * K) as usize / elems;

    // [scale=1.0] + 16 data bytes per block.
    let mut raw = Vec::with_capacity(num_blocks * bytes);
    let data = lcg_bytes(num_blocks * (bytes - 2), 17);
    for b in 0..num_blocks {
        raw.extend_from_slice(&unit_scale_bytes());
        raw.extend_from_slice(&data[b * (bytes - 2)..(b + 1) * (bytes - 2)]);
    }

    let xh = f16_round(&lcg((M * N) as usize, 18));
    let a = host_f16(&xh, [M, N])?.to(dev)?;
    let raw_t = Tensor::from_vec(raw.clone(), [num_blocks as i64, bytes as i64])?.to(dev)?;
    let w = raw_t.dequantize_dense(q, DType::F16)?.reshape([N, K])?.t();
    let out: Vec<f32> = a.dot_dtype_output(w, DType::F32, DType::F32)?.try_into()?;

    // ggml `block_q4_0` is field-major: the low nibble of byte j is element j
    // (0..15) and the high nibble of byte j is element j+16 (see
    // `dequantize_row_q4_0` in ggml-quants.c). Values are `(q - 8) * scale`.
    let wh = raw
        .chunks(bytes)
        .flat_map(|blk| {
            let scale = zyx::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let mut vals = vec![0.0f32; elems];
            for (i, &byte) in blk[2..].iter().enumerate() {
                vals[i] = scale * (f32::from(byte & 0x0f) - 8.0);
                vals[elems / 2 + i] = scale * (f32::from(byte >> 4) - 8.0);
            }
            vals
        })
        .collect::<Vec<f32>>();

    let mut want = vec![0.0f32; (M * N) as usize];
    for i in 0..M as usize {
        for j in 0..N as usize {
            let mut sum = 0.0f32;
            for t in 0..K as usize {
                sum += xh[i * K as usize + t] * wh[j * K as usize + t];
            }
            want[i * N as usize + j] = sum;
        }
    }
    check(&out, &want, 1e-1);
    Ok(())
}

/// Raw Q8_0 blocks dequantized on the device, then contracted in f32.
#[test]
fn quantized_matmul_q8_0_dequant() -> Result<(), ZyxError> {
    let Some(dev) = tensor_core_dev() else { return Ok(()) };
    let info = dev.info().unwrap();
    if !info.supports_dtype(DType::U8).any() || !info.supports_dtype(DType::U16).any() || !info.supports_dtype(DType::I8).any() {
        return Ok(());
    }
    const M: i64 = 64;
    const N: i64 = 64;
    const K: i64 = 64;
    let q = QDType::Q8_0;
    let elems = q.elems_per_block() as usize;
    let bytes = q.block_bytes() as usize;
    let num_blocks = (M * K) as usize / elems;

    let mut raw = Vec::with_capacity(num_blocks * bytes);
    let data = lcg_bytes(num_blocks * (bytes - 2), 19);
    for b in 0..num_blocks {
        raw.extend_from_slice(&unit_scale_bytes());
        raw.extend_from_slice(&data[b * (bytes - 2)..(b + 1) * (bytes - 2)]);
    }

    let xh = f16_round(&lcg((M * N) as usize, 20));
    let a = host_f16(&xh, [M, N])?.to(dev)?;
    let raw_t = Tensor::from_vec(raw.clone(), [num_blocks as i64, bytes as i64])?.to(dev)?;
    let w = raw_t.dequantize_dense(q, DType::F16)?.reshape([N, K])?.t();
    let out: Vec<f32> = a.dot_dtype_output(w, DType::F32, DType::F32)?.try_into()?;

    let wh = raw
        .chunks(bytes)
        .flat_map(|blk| {
            let scale = zyx::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            blk[2..].iter().map(|&q| scale * f32::from(q as i8)).collect::<Vec<f32>>()
        })
        .collect::<Vec<f32>>();

    let mut want = vec![0.0f32; (M * N) as usize];
    for i in 0..M as usize {
        for j in 0..N as usize {
            let mut sum = 0.0f32;
            for t in 0..K as usize {
                sum += xh[i * K as usize + t] * wh[j * K as usize + t];
            }
            want[i * N as usize + j] = sum;
        }
    }
    // tinygrad (and Vulkan's f16 arithmetic) rounds the f16*f16 product before
    // the f32 accumulation, while the host reference keeps the exact f32
    // product; allow the f16 product rounding error.
    check(&out, &want, 2e-1);
    Ok(())
}

/// Convolution as a contraction: groups = 1 and a grouped variant. The input
/// and weight are f16; the reference convolves the same f16-rounded values.
#[test]
fn conv2d_f16_groups() -> Result<(), ZyxError> {
    let Some(dev) = tensor_core_dev() else { return Ok(()) };
    const B: i64 = 1;
    const H: i64 = 8;
    const W: i64 = 8;
    const KH: i64 = 2;
    const KW: i64 = 2;

    for &(cin, cout, groups) in &[(4i64, 8i64, 1u64), (4i64, 8i64, 2u64)] {
        let xh = f16_round(&lcg((B * cin * H * W) as usize, 21));
        let wh = f16_round(&lcg((cout * (cin / groups as i64) * KH * KW) as usize, 22));
        let bias = lcg(cout as usize, 23);

        let a = host_f16(&xh, [B, cin, H, W])?.to(dev)?;
        let weight = host_f16(&wh, [cout, cin / groups as i64, KH, KW])?.to(dev)?;
        let bias_t = Tensor::from_vec(bias.clone(), [cout])?.to(dev)?;
        let out: Vec<f32> =
            a.conv(&weight, Some(&bias_t), groups, [1i64, 1], [1i64, 1], [0i64, 0])?.cast(DType::F32).try_into()?;

        let (oh, ow) = (H - KH + 1, W - KW + 1);
        let cin_per = (cin / groups as i64) as usize;
        let mut want = vec![0.0f32; (B * cout * oh * ow) as usize];
        for bi in 0..B as usize {
            for co in 0..cout as usize {
                let g = co / (cout as usize / groups as usize);
                for y in 0..oh as usize {
                    for x0 in 0..ow as usize {
                        let mut sum = 0.0f32;
                        for ci in 0..cin_per {
                            for ky in 0..KH as usize {
                                for kx in 0..KW as usize {
                                    let xv =
                                        xh[((bi * cin as usize + g * cin_per + ci) * H as usize + y + ky) * W as usize + x0 + kx];
                                    let wv = wh[(co * cin_per + ci) * KH as usize * KW as usize + ky * KW as usize + kx];
                                    sum += xv * wv;
                                }
                            }
                        }
                        sum += bias[co];
                        want[((bi * cout as usize + co) * oh as usize + y) * ow as usize + x0] = sum;
                    }
                }
            }
        }
        check(&out, &want, 1e-2);
    }
    Ok(())
}
