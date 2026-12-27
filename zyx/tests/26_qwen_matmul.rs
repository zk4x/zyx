// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! qwen3.5 (Ternary-Bonsai-2-27B) `ffn_gate` prefill projection in the
//! explicit grouped `I8 x I8 -> I32` form, written as the *naive* custom kernel
//! the linearizer emits, so the grouped tensorization and the per-group scale
//! epilogue come from the optimization passes applied afterwards.
//!
//! The entry is the prefill one: `[128 x 5120] x [5120 x 17408]`, the width
//! `qwen prefill_gemm` measures. The contraction runs over 32-wide groups:
//!
//! ```text
//! for g in 0..K/32:
//!     dot = 0                                  // I32 register
//!     for kk in 0..32:
//!         dot += i32(a_code[m, g*32 + kk]) * i32(w_code[n, g*32 + kk])
//!     acc += f32(dot) * a_scale[m, g] * w_scale[n, g]   // F32 register
//! out[m, n] = acc
//! ```
//!
//! Both codes are stored as `I8` (the activation's `q8_1` code and PQ2_0's
//! centered code), both scales as `F32` per 32-element group. There is no
//! implicit retyping and no fused dequant chain: the multiply is the explicit
//! `Cast(I32)` product the grouped matcher requires.
//!
//! Asserts the result against a host GEMM on the same dequantized operands,
//! the reference decoding the same super-block bytes, and asserts the
//! tensorization space offers the grouped WMMA form: `opt_tensorize` matches
//! the two-loop region and lowers it to two `m8n8k16` instructions per group
//! with the per-slot `F32` scales.

use zyx::kernel::autotune::BeamSearch;
use zyx::kernel::{Dev, Kernel, MemScope};
use zyx::{DType, Tensor, ZyxError, f16};

/// The reference grouped config: the `128x128` output block (`mt = 16, nt =
/// 16`), a `128`-wide K chunk (four 32-wide groups, `kg = 4`), staged with the
/// swizzled row layout at the `4x2` warp grid.
const REFERENCE_TILE: u64 = 68;

/// Prefill width: the padded sequence length of a prefill chunk.
const M: i64 = 128;
/// `ffn_gate` output features.
const N: i64 = 17408;
/// `ffn_gate` input features.
const K: i64 = 5120;
/// Weights per PQ2_0 super-block.
const BLOCK: i64 = 128;
/// Bytes per PQ2_0 super-block: 2 scale bytes, then 32 code bytes.
const ROW: i64 = 34;
/// One int8 activation scale per this many elements.
const QG: i64 = 32;
/// Activation groups per row (`K / QG`).
const KGROUP: i64 = K / QG;

/// The naive explicit grouped kernel the linearizer emits for the projection:
/// two output ranges, an outer loop over the 32-wide groups, an inner `I8 x
/// I8 -> I32` dot loop, per-group `F32` scales, an outer `F32` accumulator and
/// one final store.
fn grouped_gemm(dev: Dev) -> Kernel {
    let mut k = Kernel::new(dev);
    let a_code = k.param(DType::I8);
    let a_scale = k.param(DType::F32);
    let b_code = k.param(DType::I8);
    let b_scale = k.param(DType::F32);
    let c = k.param_mut(DType::F32);
    let m = k.group_range(0, M);
    let n = k.group_range(1, N);
    let out = k.storage(DType::F32, MemScope::Register, 1);
    let zero_f = k.const_val(0.0f32);
    k.store(out, zero_f, 0i64);
    let dot = k.storage(DType::I32, MemScope::Register, 1);
    let zero_i = k.const_val(0i32);
    let ck = k.const_val(K);
    let ckg = k.const_val(KGROUP);
    let cqg = k.const_val(QG);
    k.loop_over(KGROUP, |k, group| {
        k.store(dot, zero_i, 0i64);
        k.loop_over(QG, |k, kk| {
            let gbase = k.mul(group, cqg);
            let abs_k = k.add(gbase, kk);
            let a_idx = k.mad(m, ck, abs_k);
            let a_v = k.load(a_code, a_idx);
            let a_i = k.cast(a_v, DType::I32);
            let b_idx = k.mad(n, ck, abs_k);
            let b_v = k.load(b_code, b_idx);
            let b_i = k.cast(b_v, DType::I32);
            let prod = k.mul(a_i, b_i);
            let prev = k.load(dot, 0i64);
            let sum = k.add(prod, prev);
            k.store(dot, sum, 0i64);
        });
        let d = k.load(dot, 0i64);
        let df = k.cast(d, DType::F32);
        let sa_idx = k.mad(m, ckg, group);
        let sb_idx = k.mad(n, ckg, group);
        let sa = k.load(a_scale, sa_idx);
        let sb = k.load(b_scale, sb_idx);
        let dot_scaled = k.mul(df, sa);
        let scaled = k.mul(dot_scaled, sb);
        let prev = k.load(out, 0i64);
        let sum = k.add(scaled, prev);
        k.store(out, sum, 0i64);
    });
    let res = k.load(out, 0i64);
    let c_idx = k.mad(m, N, n);
    k.store(c, res, c_idx);
    k.verify();
    k
}

#[test]
fn qwen_ffn_gate() -> Result<(), ZyxError> {
    // The optimizations read the device's warp size and budgets, so the kernel
    // is bound to a concrete device up front. Without a GPU there is no warp
    // size and no tensor core to measure: skip rather than fail.
    let Some(dev) = Dev::all().into_iter().find(|d| {
        !matches!(d, Dev::C | Dev::Host)
            && d.info().ok().is_some_and(|i| {
                i.tensor_cores
                    && i.supports_dtype(DType::F16).any()
                    && i.supports_dtype(DType::I8).any()
                    && i.supports_dtype(DType::F32).any()
            })
    }) else {
        return Ok(());
    };

    let mut k = grouped_gemm(dev);

    // ---- the operands, and the reference they must reproduce ------------
    // Deterministic bytes on the host: the super-block layout the checkpoint
    // stores, decoded into its explicit I8 code and per-group F32 scale. The
    // scale is the block's f16 widened to f32 and repeated over its four
    // 32-element groups.
    let blocks = usize::try_from(N * K / BLOCK).expect("block count fits usize");
    let mut raw = vec![0u8; blocks * usize::try_from(ROW).expect("row fits usize")];
    let mut state = 0x2545_f491u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as u8
    };
    for b in 0..blocks {
        let scale = 0.01f32 + (b % 97) as f32 * 0.001;
        let bits = f16::from_f32(scale).0;
        raw[b * 34] = (bits & 0xff) as u8;
        raw[b * 34 + 1] = (bits >> 8) as u8;
        for j in 0..32 {
            raw[b * 34 + 2 + j] = next();
        }
    }
    let elems = usize::try_from(N * K).expect("weight fits usize");
    let groups_n = usize::try_from(N * KGROUP).expect("weight scales fit usize");
    let mut w_code = vec![0i8; elems];
    let mut w_scale = vec![0f32; groups_n];
    let mut b_host = vec![0f32; elems];
    for e in 0..elems {
        let blk = e / 128;
        let off = e % 128;
        let base = blk * 34;
        let bits = u16::from(raw[base]) | (u16::from(raw[base + 1]) << 8);
        let scale = f16(bits).to_f32();
        let code = i32::from((raw[base + 2 + off / 4] >> (2 * (off % 4))) & 3) - 1;
        w_code[e] = code as i8;
        w_scale[e / 32] = scale;
        b_host[e] = code as f32 * scale;
    }

    // The activations, quantized to q8_1 on the host exactly as the pre-pass
    // does (one int8 value per element, one f32 scale per 32-element group).
    let a_f16: Vec<f16> = (0..usize::try_from(M * K).expect("activation fits usize"))
        .map(|i| f16::from_f32(((i as u64 * 2654435761) % 1000) as f32 / 1000.0 - 0.5))
        .collect();
    let a_len = usize::try_from(M * K).expect("activation fits usize");
    let sa_len = usize::try_from(M * KGROUP).expect("scales fit usize");
    let mut q8_host = vec![0i8; a_len];
    let mut sa_host = vec![0f32; sa_len];
    let k_usize = usize::try_from(K).unwrap();
    let kgroup_usize = usize::try_from(KGROUP).unwrap();
    for row in 0..usize::try_from(M).unwrap() {
        for g in 0..kgroup_usize {
            let base = row * k_usize + g * 32;
            let mut amax = 0f32;
            for i in 0..32 {
                amax = amax.max(a_f16[base + i].to_f32().abs());
            }
            let scale = if amax == 0.0 { 1.0 } else { amax / 127.0 };
            sa_host[row * kgroup_usize + g] = scale;
            for i in 0..32 {
                let v = a_f16[base + i].to_f32();
                // `cvt.rni` (the kernel's cast) rounds ties to even.
                let q = (v / scale).round_ties_even() as i32;
                q8_host[base + i] = q as i8;
            }
        }
    }
    let a_host: Vec<f32> = (0..a_len)
        .map(|i| {
            let row = i / k_usize;
            let g = (i % k_usize) / 32;
            f32::from(q8_host[i]) * sa_host[row * kgroup_usize + g]
        })
        .collect();

    // `sgemm` is row-major `a @ b.T`: A is the m x k `a_host` (row stride k),
    // B is k x n laid out as the row-major n x k weights (row stride 1, column
    // stride k). The dequantized operands multiply to the sum of the grouped
    // integer dots times both scales.
    let mut want = vec![0f32; usize::try_from(M * N).expect("output fits usize")];
    unsafe {
        matrixmultiply::sgemm(
            usize::try_from(M).unwrap(),
            usize::try_from(K).unwrap(),
            usize::try_from(N).unwrap(),
            1.0,
            a_host.as_ptr(),
            K as isize,
            1,
            b_host.as_ptr(),
            1,
            K as isize,
            0.0,
            want.as_mut_ptr(),
            N as isize,
            1,
        )
    };

    // ---- the selected optimization -------------------------------------
    // The tensorization space offers the grouped two-loop region as a grouped
    // WMMA plan: one warp computes an 8x8 output tile, staging both operands'
    // packed code words per 32-wide group and applying both per-group scales
    // to the int32 dot before accumulating in F32.
    let t0 = std::time::Instant::now();
    let recipe = k.opt_tensorize();
    eprintln!("T opt_tensorize {} ms", t0.elapsed().as_millis());
    assert!(
        REFERENCE_TILE < recipe.nconfigs(),
        "the tensorization space must contain the grouped WMMA plan: {} configs",
        recipe.nconfigs()
    );
    recipe.apply(&mut k, REFERENCE_TILE);
    eprintln!("T apply {} ms", t0.elapsed().as_millis());
    k.default_epilogue();
    eprintln!("T epilogue {} ms", t0.elapsed().as_millis());
    k.verify();

    // The lowered kernel must carry the grouped m8n8k16 form for the selected
    // tile grid: two staged tiles, one ldmatrix per (group, fragment pair)
    // and two WMMA instructions per (fragment, group).
    let (mut local, mut ldmatrix, mut mma) = (0usize, 0usize, 0usize);
    let mut op_id = k.head;
    while !op_id.is_null() {
        match k.at(op_id) {
            zyx::kernel::Op::Storage { scope: MemScope::Local, .. } => local += 1,
            zyx::kernel::Op::PTX(p) if matches!(**p, zyx::kernel::PTXOp::VLdMatrix { .. }) => ldmatrix += 1,
            zyx::kernel::Op::Wmma { dtype: zyx::kernel::MMADType::s8_s8_s32_s32, .. } => mma += 1,
            _ => {}
        }
        op_id = k.next_op(op_id);
    }
    assert_eq!((local, ldmatrix, mma), (2, 8, 256), "grouped tensorize must emit the 128x128x128 staged block");

    // ---- run -----------------------------------------------------------
    // The q8_1 pre-pass first: llama.cpp's quantizer is its own kernel, and the
    // projection consumes its two outputs as ordinary inputs.
    let a: Tensor = Tensor::from_vec(a_f16.clone(), [M, K])?.to(dev)?;
    let q8_kernel = quantize_q8_kernel(dev).compile()?;
    let q8_out = q8_kernel.forward(&[&a], vec![[M, K], [M, KGROUP]])?;
    let (q8_t, sa_t) = (&q8_out[0], &q8_out[1]);
    let q8_got: Vec<i8> = q8_t.clone().try_into()?;
    let sa_got: Vec<f32> = sa_t.clone().try_into()?;
    for (i, (g, h)) in q8_got.iter().zip(q8_host.iter()).enumerate() {
        if g != h {
            return Err(ZyxError::kernel_error(format!("q8 value {i}: {g} != {h}").into()));
        }
    }
    for (i, (g, h)) in sa_got.iter().zip(sa_host.iter()).enumerate() {
        if (g - h).abs() > 1e-6 * h.abs().max(1.0) {
            return Err(ZyxError::kernel_error(format!("q8 scale {i}: {g} != {h}").into()));
        }
    }
    let w_code_t: Tensor = Tensor::from_vec(w_code.clone(), [N, K])?.to(dev)?;
    let w_scale_t: Tensor = Tensor::from_vec(w_scale.clone(), [N, KGROUP])?.to(dev)?;
    // The timing is the search's device-side measurement: one warmup and one
    // timed launch, bracketed by timing events, not host wall time around a
    // queue of launches. The values come from a copy compiled on its own.
    let scratch = Tensor::zeros([M, N], DType::F32).to(dev)?;
    let values = k.clone();
    let (_winner, nanos) = BeamSearch::new().run(
        [k],
        &[&q8_t, &sa_t, &w_code_t, &w_scale_t, &scratch],
        &[],
        |_| {},
        |_| 0,
    )?;
    let compiled = values.compile()?;
    let out = compiled.forward(&[&q8_t, &sa_t, &w_code_t, &w_scale_t], vec![[M, N]])?.pop().unwrap();
    let got: Vec<f32> = out.try_into()?;
    let nanos = nanos as f64;

    let flop = 2.0 * (M * N * K) as f64;
    // The packed operands: the activations are int8 with one f32 scale per 32,
    // the weight is int8 with one f32 scale per 32, plus the f32 output.
    let bytes = (M * K) as f64
        + (M * KGROUP) as f64 * 4.0
        + (N * K) as f64
        + (N * KGROUP) as f64 * 4.0
        + (M * N) as f64 * 4.0;
    println!(
        "qwen ffn_gate {M}x{K}x{N}: {:.4} ms, {:.2} GFLOP/s, {:.1} GB/s (grouped wmma)",
        nanos * 1e-6,
        flop / nanos,
        bytes / nanos
    );
    // Cold-clock floor: on an idle device the SMs sit below boost, the same
    // clock that bounds the llama gate's 17 TFLOP/s floor. The GB/s figure
    // rides the same launch and is printed, not gated.
    let tflops = flop / nanos / 1e3;
    assert!(tflops > 17.0, "ffn_gate must clear the cold-clock floor (17 TFLOP/s), got {tflops:.2}");

    // ---- the kernel must reproduce the reference ------------------------
    // The grouped form sums exact integer dots per 32-wide group and applies
    // both scales in f32; the host reference uses the same integer products and
    // scales, so the bound is the f32 rounding of the dequantized GEMM. Layout,
    // scale, or group-index bugs are O(1), far outside it.
    let n_usize = usize::try_from(N).unwrap();
    let mut worst = (0f32, 0i64, 0i64);
    for i in 0..usize::try_from(M).unwrap() {
        for j in 0..n_usize {
            let got = got[i * n_usize + j];
            let want = want[i * n_usize + j];
            let err = (got - want).abs();
            let tol = 5e-2f32.max(2e-3 * want.abs());
            if (got - want).abs() > tol {
                return Err(ZyxError::kernel_error(
                    format!("ffn_gate disagrees with the host GEMM at (m={i}, n={j}): {got} vs {want}, tol {tol}").into(),
                ));
            }
            if err > worst.0 {
                worst = (err, i as i64, j as i64);
            }
        }
    }
    println!("ffn_gate matches the host GEMM, max |err| = {:.3e} at (m={}, n={})", worst.0, worst.1, worst.2);
    Ok(())
}

/// Quantize the fp16 activations to `q8_1`: one int8 scale per
/// [`QG`]-element group and one int8 value per activation element.
fn quantize_q8_kernel(dev: Dev) -> Kernel {
    let mut k = Kernel::new(dev);
    let a = k.param(DType::F16);
    let q8 = k.param_mut(DType::I8);
    let sa = k.param_mut(DType::F32);
    let row = k.group_range(0, M);
    let g = k.local_range(0, u32::try_from(KGROUP).expect("groups fit u32"));
    let kg = k.const_val(K);
    let cg = k.const_val(QG);
    let gk = k.mul(g, cg);
    let base = k.mad(row, kg, gk);
    let l32 = k.unroll(1, 32);
    let vidx = k.add(base, l32);
    let raw = k.load(a, vidx);
    let vals = k.cast(raw, DType::F32);
    let av = k.abs(vals);
    let amax = k.reduce_max(av, l32);
    let hundred = k.const_val(127.0f32);
    let zero = k.const_val(0f32);
    let cond = k.equal(amax, zero);
    let scaled = k.div(amax, hundred);
    let one_f = k.const_val(1.0f32);
    let scale = k.select(cond, one_f, scaled);
    let ckg = k.const_val(KGROUP);
    let qidx = k.mad(row, ckg, g);
    k.store(sa, scale, qidx);
    let qf = k.div(vals, scale);
    let q = k.cast(qf, DType::I32);
    let qb = k.cast(q, DType::I8);
    k.store(q8, qb, vidx);
    k.verify();
    k
}
