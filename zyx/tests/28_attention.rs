// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Search on the hand-written scalar fused attention kernel.
//!
//! The scalar seed is the explicit post-linearize kernel from
//! `src/graph/attention.rs`: one work item per `(batch*head*seq, d)` output
//! element, two passes over the cache, register accumulators and serial loops.

use zyx::{
    DType, Tape, Tensor, ZyxError, f16,
    kernel::{BeamSearch, Dev, Kernel, MemScope, OpId, ParamKind},
};

const B: i64 = 1;
const H: i64 = 2;
const S: i64 = 4;
const T: i64 = 4;
const D: i64 = 128;

/// One `(b, h, s, d)` output element: two serial passes over the cache with
/// the score dot recomputed in each pass, matching `attention.rs`'s seed.
fn attention_scalar(dev: Dev) -> Kernel {
    let mut k = Kernel::new(dev);
    let q = k.param(DType::F32);
    let kk = k.param(DType::F32);
    let v = k.param(DType::F32);
    let mask = k.param(DType::F32);
    let b_dim = k.variable(DType::I64);
    let h_dim = k.variable(DType::I64);
    let s_dim = k.variable(DType::I64);
    let t_dim = k.variable(DType::I64);
    let d_dim = k.variable(DType::I64);
    let out = k.param_mut(DType::F32);

    let bh_dim = k.mul(b_dim, h_dim);
    let rows = k.mul(bh_dim, s_dim);
    let row = k.group_range(0, rows);
    let d_out = k.group_range(1, d_dim);
    let s_idx = k.mod_(row, s_dim);
    let bh = k.div(row, s_dim);
    let h_idx = k.mod_(bh, h_dim);
    let b_idx = k.div(bh, h_dim);
    let bh_idx = k.mad(b_idx, h_dim, h_idx);
    let qkv_row = k.mad(bh_idx, s_dim, s_idx);
    let score_mask_base = k.mul(qkv_row, t_dim);
    let q_row_base = k.mul(qkv_row, d_dim);
    let out_base = k.add(q_row_base, d_out);
    let kv_bh_base = k.mul(bh_idx, t_dim);
    let kv_bh_d = k.mul(kv_bh_base, d_dim);

    let zero = k.const_val(0.0f32);
    let neg_inf = k.const_val(f32::NEG_INFINITY);
    let log2e = k.const_val(std::f32::consts::LOG2_E);
    let scale = k.const_val(1.0f32 / (D as f32).sqrt());
    let idx0 = k.const_idx(0i64);
    let max_acc = k.storage(DType::F32, MemScope::Register, 1);
    let sum_acc = k.storage(DType::F32, MemScope::Register, 1);
    let out_acc = k.storage(DType::F32, MemScope::Register, 1);
    let dot_acc = k.storage(DType::F32, MemScope::Register, 1);

    let score_at = |k: &mut Kernel, t_coord: OpId, mask_idx: OpId| -> OpId {
        k.store(dot_acc, zero, idx0);
        k.loop_over(d_dim, |k, dd| {
            let q_idx = k.add(q_row_base, dd);
            let kv_idx = k.mad(t_coord, d_dim, kv_bh_d);
            let kv_idx = k.add(kv_idx, dd);
            let qv = k.load(q, q_idx);
            let kv = k.load(kk, kv_idx);
            let prod = k.mul(qv, kv);
            let prev = k.load(dot_acc, idx0);
            let sum = k.add(prev, prod);
            k.store(dot_acc, sum, idx0);
        });
        let dot = k.load(dot_acc, idx0);
        let sc = k.mul(dot, scale);
        let mask_v = k.load(mask, mask_idx);
        k.add(sc, mask_v)
    };

    k.store(max_acc, neg_inf, idx0);
    k.loop_over(t_dim, |k, t_coord| {
        let mask_idx = k.add(score_mask_base, t_coord);
        let sc = score_at(k, t_coord, mask_idx);
        let prev = k.load(max_acc, idx0);
        let new_max = k.max(prev, sc);
        k.store(max_acc, new_max, idx0);
    });

    let maxv = k.load(max_acc, idx0);
    k.store(sum_acc, zero, idx0);
    k.store(out_acc, zero, idx0);
    k.loop_over(t_dim, |k, t_coord| {
        let mask_idx = k.add(score_mask_base, t_coord);
        let sc = score_at(k, t_coord, mask_idx);
        let diff = k.sub(sc, maxv);
        let scaled = k.mul(diff, log2e);
        let e = k.exp2(scaled);
        let prev_sum = k.load(sum_acc, idx0);
        let sum = k.add(prev_sum, e);
        k.store(sum_acc, sum, idx0);
        let v_idx = k.mad(t_coord, d_dim, kv_bh_d);
        let v_idx = k.add(v_idx, d_out);
        let vv = k.load(v, v_idx);
        let prod = k.mul(e, vv);
        let prev_out = k.load(out_acc, idx0);
        let out_sum = k.add(prev_out, prod);
        k.store(out_acc, out_sum, idx0);
    });
    let sumv = k.load(sum_acc, idx0);
    let acc = k.load(out_acc, idx0);
    let val = k.div(acc, sumv);
    k.store(out, val, out_base);
    k.verify();
    k
}

fn declare_dimensions(k: &mut Kernel) {
    use zyx::kernel::Op;
    let mut ids = Vec::new();
    let mut op_id = k.head;
    while !op_id.is_null() {
        if matches!(k.at(op_id), Op::Param { kind: ParamKind::Variable, .. }) {
            ids.push(op_id);
        }
        op_id = k.next_op(op_id);
    }
    for id in ids {
        k.set_param_bounds(id, (0, i64::MAX));
    }
}

#[test]
fn attention_scalar_search() -> Result<(), ZyxError> {
    let Some(dev) = Dev::all().into_iter().find(|d| !matches!(d, Dev::C | Dev::Host)) else {
        return Ok(());
    };
    let q_host: Vec<f32> = (0..B * H * S * D).map(|i| ((i * 7) % 19) as f32 / 19.0 - 0.5).collect();
    let k_host: Vec<f32> = (0..B * H * T * D).map(|i| ((i * 5) % 17) as f32 / 17.0 - 0.5).collect();
    let v_host: Vec<f32> = (0..B * H * T * D).map(|i| ((i * 3) % 7) as f32 / 7.0 - 0.5).collect();
    let mut mask_host = vec![0.0f32; (B * H * S * T) as usize];
    for b in 0..B {
        for h in 0..H {
            for i in 0..S {
                for j in 0..T {
                    if j > i {
                        mask_host[(((b * H + h) * S + i) * T + j) as usize] = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }
    let q_t = Tensor::from_vec(q_host.clone(), [B, H, S, D])?.to(dev)?;
    let k_t = Tensor::from_vec(k_host.clone(), [B, H, T, D])?.to(dev)?;
    let v_t = Tensor::from_vec(v_host.clone(), [B, H, T, D])?.to(dev)?;
    let mask_t = Tensor::from_vec(mask_host.clone(), [B, H, S, T])?.to(dev)?;
    let b_t = Tensor::variable(B);
    let h_t = Tensor::variable(H);
    let s_t = Tensor::variable(S);
    let t_t = Tensor::variable(T);
    let d_t = Tensor::variable(D);
    let scratch = Tensor::zeros([B, H, S, D], DType::F32).to(dev)?;

    let mut seed = attention_scalar(dev);
    declare_dimensions(&mut seed);

    let (winner, nanos) = BeamSearch::new().run(
        [seed],
        &[&q_t, &k_t, &v_t, &mask_t, &b_t, &h_t, &s_t, &t_t, &d_t, &scratch],
        &Kernel::default_optimizations(),
        Kernel::default_epilogue,
        Kernel::base_cost,
    )?;
    println!("attention_scalar_search: winner {nanos} ns");
    println!("{winner}");
    let compiled = winner.compile()?;
    let out_t = compiled
        .forward(
            &[&q_t, &k_t, &v_t, &mask_t, &b_t, &h_t, &s_t, &t_t, &d_t],
            vec![[Tensor::from(B), Tensor::from(H), Tensor::from(S), Tensor::from(D)]],
        )?
        .pop()
        .unwrap();
    let got: Vec<f32> = out_t.try_into()?;
    let scale = 1.0f32 / (D as f32).sqrt();
    for b in 0..B {
        for h in 0..H {
            for s in 0..S {
                let scores: Vec<f32> = (0..T)
                    .map(|t| {
                        let mut dot = 0.0f32;
                        for dd in 0..D {
                            let qi = (((b * H + h) * S + s) * D + dd) as usize;
                            let ki = (((b * H + h) * T + t) * D + dd) as usize;
                            dot += q_host[qi] * k_host[ki];
                        }
                        dot * scale + mask_host[(((b * H + h) * S + s) * T + t) as usize]
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|sc| (sc - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..D {
                    let mut acc = 0.0f32;
                    for t in 0..T {
                        let vi = (((b * H + h) * T + t) * D + d) as usize;
                        acc += exps[t as usize] / sum * v_host[vi];
                    }
                    let oi = (((b * H + h) * S + s) * D + d) as usize;
                    let err = (got[oi] - acc).abs();
                    assert!(err < 1e-3, "attention_scalar_search mismatch at {oi}: {} != {acc} (err {err})", got[oi]);
                }
            }
        }
    }
    Ok(())
}

/// `DecoderBlock::forward`'s GQA repeat at llama-3.2-3B decode geometry:
/// `[1, 8, T, 128] -> [1, 24, T, 128]`.
fn llama_repeat_kv(xs: Tensor, n_rep: i64) -> Result<Tensor, ZyxError> {
    let [b, n_kv, seq, hd] = xs.dims::<4>()?;
    xs.unsqueeze(2)?.expand([-1i64, -1, n_rep, -1, -1])?.reshape([b, n_kv * n_rep, seq, hd])
}

/// Llama-3.2-3B decode attention through the graph/fused matcher:
/// `B=1, S=1, H=24, KV=8, D=128`, F16 q/K/V (the F16 K/V cache), no mask
/// (`seq_len <= 1`), GQA repeat 8 -> 24, softmax, F16 probs @ V, then the
/// `[1, 1, 3072]` output. Cache storage is the real 4096 rows; the symbolic
/// `cache_len` reads the first 100 rows.
#[test]
fn llama_decode_attention_graph() -> Result<(), ZyxError> {
    const LB: i64 = 1;
    const LH: i64 = 24;
    const LKV: i64 = 8;
    const LS: i64 = 1;
    const LD: i64 = 128;
    const LCTX: i64 = 4096;
    const LT: i64 = 100;
    const LREP: i64 = LH / LKV;
    let Some(dev) = Dev::all()
        .into_iter()
        .find(|d| !matches!(d, Dev::C | Dev::Host) && d.info().ok().is_some_and(|i| i.supports_dtype(DType::F16).any()))
    else {
        return Ok(());
    };

    let q_host: Vec<f32> = (0..LB * LH * LS * LD).map(|i| (((i * 17 + 3 * 29) % 23) as f32 - 11.0) / 11.0).collect();
    let mut k_host = vec![f16::from_f32(0.0); (LCTX * LKV * LD) as usize];
    let mut v_host = vec![f16::from_f32(0.0); (LCTX * LKV * LD) as usize];
    for i in 0..LT * LKV * LD {
        k_host[i as usize] = f16::from_f32((((i * 19 + 5 * 31) % 23) as f32 - 11.0) / 11.0);
        v_host[i as usize] = f16::from_f32((((i * 13 + 7 * 37) % 23) as f32 - 11.0) / 11.0);
    }

    let q = Tensor::from_vec(q_host.clone(), [LB, LH, LS, LD])?.to(dev)?;
    let cache_k = Tensor::from_vec(k_host.clone(), [LCTX, LKV, LD])?.to(dev)?;
    let cache_v = Tensor::from_vec(v_host.clone(), [LCTX, LKV, LD])?.to(dev)?;

    let tape = Tape::empty();
    tape.add(&q)?;
    tape.add(&cache_k)?;
    tape.add(&cache_v)?;

    let cache_len = Tensor::variable(LT);
    let k = cache_k.narrow(0, 0i64, cache_len.clone())?.unsqueeze(0)?.transpose(1, 2)?;
    let v = cache_v.narrow(0, 0i64, cache_len.clone())?.unsqueeze(0)?.transpose(1, 2)?;
    let k = llama_repeat_kv(k, LREP)?;
    let v = llama_repeat_kv(v, LREP)?.contiguous()?;

    let scale = Tensor::from(1.0f32 / (LD as f32).sqrt()).cast(DType::F32);
    let attn = q.cast(k.dtype()).matmul(k.transpose(2, 3)?)?.cast(DType::F32) * scale;
    let probs = attn.softmax([-1])?.cast(v.dtype()).contiguous()?;
    let out = probs.matmul(&v)?.cast(DType::F32).transpose(1, 2)?;
    let out = out.reshape([LB, LS, LH * LD])?;
    tape.realize([&out])?;

    let got: Vec<f32> = out.try_into()?;
    let scale = 1.0f32 / (LD as f32).sqrt();
    let mut want = vec![0.0f32; (LB * LH * LS * LD) as usize];
    for h in 0..LH {
        let kv = h / LREP;
        let scores: Vec<f32> = (0..LT)
            .map(|t| {
                let mut dot = 0.0f32;
                for d in 0..LD {
                    let qi = ((h * LD + d) as usize).min(q_host.len() - 1);
                    let qv = f16::from_f32(q_host[qi]).to_f32();
                    let kvv = k_host[((t * LKV + kv) * LD + d) as usize].to_f32();
                    dot += qv * kvv;
                }
                dot * scale
            })
            .collect();
        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for t in 0..LT {
            let p = f16::from_f32(exps[t as usize] / sum).to_f32();
            for d in 0..LD {
                let vv = v_host[((t * LKV + kv) * LD + d) as usize].to_f32();
                want[(h * LD + d) as usize] += p * vv;
            }
        }
    }
    assert_eq!(got.len(), want.len(), "llama decode attention length");
    let mut worst = 0.0f32;
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let err = (g - w).abs();
        worst = worst.max(err);
        assert!(err <= 0.02 + 0.02 * w.abs(), "llama decode attention[{i}]: got {g}, expected {w} (err {err})");
    }
    println!("llama_decode_attention_graph: {} values, max |err| {worst:.3e}", got.len());
    Ok(())
}
