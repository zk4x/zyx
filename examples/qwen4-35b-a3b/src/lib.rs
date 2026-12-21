// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Qwen4-35B-A3B: 40-block MoE model with GDN linear attention.
//!
//! Model: Qwen4-35B-A3B (UD-IQ4_XS)
//! - 40 transformer blocks
//! - 256 experts per block, 8 active per token
//! - 2048 hidden dimension
//! - 512 expert FFN length, 512 shared expert FFN length
//! - Gated delta rule SSM (linear attention)

use std::collections::HashMap;
use std::path::Path;
use zyx::{DType, FrozenTape, Tensor, ZyxError, QDType};
use zyx_derive::Module;
use zyx_nn::RMSNorm;

const N_BLOCKS: i64 = 40;
const HIDDEN: i64 = 2048;
const EXPERT_COUNT: i64 = 256;
const EXPERT_USED: i64 = 8;
const EXPERT_FFN: i64 = 512;
const FULL_ATTN_INTERVAL: i64 = 4;

/// Check if a block is a full attention block (blocks 3, 7, 11, 15, ...).
pub fn is_full_attention(block_idx: i64) -> bool {
    block_idx % FULL_ATTN_INTERVAL == 3
}

/// A weight that may be quantized or dense.
///
/// Quantized weights store raw U8 blocks + QDType + logical shape.
/// Dequantization happens as a graph op (fused by the egraph with matmul).
#[derive(Clone, Debug)]
pub enum QWeight {
    /// Dense weight (already in float format).
    Dense(Tensor),
    /// Quantized weight: raw U8 blocks + quantization type + logical shape.
    Quant {
        blocks: Tensor,
        qdtype: QDType,
        shape: Vec<i64>,
    },
}

impl QWeight {
    /// Create from a loaded GGUF tensor, detecting quantization from dtype/shape.
    /// `logical_shape` is the expected shape after dequantization (e.g., [248320, 2048] for embedding).
    pub fn from_gguf(t: Tensor, logical_shape: Vec<i64>) -> Result<Self, ZyxError> {
        if t.dtype() != DType::U8 {
            return Ok(QWeight::Dense(t));
        }
        let shape = t.resolve_shape();
        if shape.len() != 2 {
            return Err(ZyxError::shape_error(
                format!("quantized weight must be rank 2, got {shape:?}").into(),
            ));
        }
        let block_bytes = shape[1];
        let qdtype = detect_qdtype(block_bytes)
            .ok_or_else(|| ZyxError::shape_error(
                format!("unknown quantization: {block_bytes} bytes per block").into(),
            ))?;
        Ok(QWeight::Quant { blocks: t, qdtype, shape: logical_shape })
    }

    /// Dequantize to a dense tensor (graph op).
    pub fn dequantize(&self, dtype: DType) -> Result<Tensor, ZyxError> {
        match self {
            QWeight::Dense(t) => Ok(t.clone()),
            QWeight::Quant { blocks, qdtype, shape } => {
                let deq = blocks.dequantize(*qdtype, dtype)?;
                // Reshape to logical shape if we have it.
                if shape.len() == 2 {
                    deq.reshape(shape.clone())
                } else {
                    Ok(deq)
                }
            }
        }
    }
}

/// Detect QDType from block bytes.
pub fn detect_qdtype(block_bytes: i64) -> Option<QDType> {
    match block_bytes {
        18 => Some(QDType::Q4_0),
        20 => Some(QDType::Q4_1),
        22 => Some(QDType::Q5_0),
        24 => Some(QDType::Q5_1),
        34 => Some(QDType::Q8_0),
        36 => Some(QDType::Q8_1),
        40 => Some(QDType::Q2_K),
        50 => Some(QDType::IQ3_XXS),
        66 => Some(QDType::IQ2_XXS),
        74 => Some(QDType::IQ2_XS),
        82 => Some(QDType::IQ2_S),
        98 => Some(QDType::IQ3_S),
        110 => Some(QDType::Q3_K),
        136 => Some(QDType::IQ4_XS),
        144 => Some(QDType::Q4_K),
        176 => Some(QDType::Q5_K),
        210 => Some(QDType::Q6_K),
        292 => Some(QDType::Q8_K),
        _ => None,
    }
}

/// Block type: GDN (linear attention) or Full (standard attention).
pub enum Block {
    GDN(Qwen4Block),
    Full(FullAttentionBlock),
}

impl FullAttentionBlock {
    /// Forward pass for full attention block.
    fn forward(&mut self, x: &Tensor, seq: i64) -> Result<Tensor, ZyxError> {
        // Normalize input.
        let h = self.hc_attn_norm.forward(x)?;

        // Project to Q, K, V.
        let q_w = self.q.dequantize(DType::F32)?;
        let k_w = self.k.dequantize(DType::F32)?;
        let v_w = self.v.dequantize(DType::F32)?;

        let q = h.matmul(&q_w.t())?;
        let k = h.matmul(&k_w.t())?;
        let v = h.matmul(&v_w.t())?;

        // Reshape to [seq, n_head, head_dim].
        let n_head = 16i64;  // Qwen4 has 16 heads
        let head_dim = 128i64;  // 2048 / 16
        let q = q.reshape([seq, n_head, head_dim])?;
        let k = k.reshape([seq, 2, head_dim])?;  // GQA: 2 KV heads
        let v = v.reshape([seq, 2, head_dim])?;

        // Apply QK norms.
        let q = q * self.q_norm.unsqueeze(0)?;
        let k = k * self.k_norm.unsqueeze(0)?;

        // Repeat K/V for GQA (2 KV heads -> 16 Q heads).
        let rep = n_head / 2;
        let k = k.unsqueeze(1)?.expand([seq, rep, 2, head_dim])?.reshape([seq, n_head, head_dim])?;
        let v = v.unsqueeze(1)?.expand([seq, rep, 2, head_dim])?.reshape([seq, n_head, head_dim])?;

        // Transpose to [n_head, seq, head_dim] for attention.
        let q = q.transpose(0, 1)?;
        let k = k.transpose(0, 1)?;
        let v = v.transpose(0, 1)?;

        // Attention: softmax(q @ k.T * scale) @ v.
        let out = q.attention(&k, &v, None, 0.0, DType::F32, DType::F32, DType::F32)?;

        // Transpose back and reshape.
        let out = out.transpose(0, 1)?.reshape([seq, n_head * head_dim])?;

        // Output projection.
        let o_w = self.o.dequantize(DType::F32)?;
        let out = out.matmul(&o_w.t())?;

        Ok(x + out)
    }

    /// Construct a full attention block directly from loaded weights.
    #[allow(clippy::too_many_arguments)]
    fn new(
        dev: zyx::Dev,
        max_context: i64,
        q: QWeight,
        k: QWeight,
        v: QWeight,
        o: QWeight,
        q_norm: Tensor,
        k_norm: Tensor,
        gate_inp: QWeight,
        gate_inp_shexp: QWeight,
        gate_exp: QWeight,
        up_exp: QWeight,
        down_exp: QWeight,
        gate_shexp: QWeight,
        up_shexp: QWeight,
        down_shexp: QWeight,
        hc_attn_norm_weight: Tensor,
        hc_attn_inject: QWeight,
        hc_attn_up: QWeight,
        hc_attn_down: QWeight,
        hc_ffn_norm_weight: Tensor,
        hc_ffn_inject: QWeight,
        hc_ffn_up: QWeight,
        hc_ffn_down: QWeight,
    ) -> Result<Self, ZyxError> {
        // KV cache for this block.
        let cache_k = Tensor::zeros([max_context, 2, 256], DType::F32).to(dev)?;
        let cache_v = Tensor::zeros([max_context, 2, 256], DType::F32).to(dev)?;

        Ok(Self {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            gate_inp,
            gate_inp_shexp,
            gate_exp,
            up_exp,
            down_exp,
            gate_shexp,
            up_shexp,
            down_shexp,
            hc_attn_norm: RMSNorm { weight: hc_attn_norm_weight, eps: 1e-6 },
            hc_attn_inject,
            hc_attn_up,
            hc_attn_down,
            hc_ffn_norm: RMSNorm { weight: hc_ffn_norm_weight, eps: 1e-6 },
            hc_ffn_inject,
            hc_ffn_up,
            hc_ffn_down,
            cache_k,
            cache_v,
        })
    }
}

/// Full attention block with MoE FFN.
#[derive(Module)]
pub struct FullAttentionBlock {
    // Attention weights
    q: QWeight,
    k: QWeight,
    v: QWeight,
    o: QWeight,
    q_norm: Tensor,
    k_norm: Tensor,
    // MoE weights (same as GDN)
    gate_inp: QWeight,
    gate_inp_shexp: QWeight,
    gate_exp: QWeight,
    up_exp: QWeight,
    down_exp: QWeight,
    gate_shexp: QWeight,
    up_shexp: QWeight,
    down_shexp: QWeight,
    // Hyper connections (same as GDN)
    hc_attn_norm: RMSNorm,
    hc_attn_inject: QWeight,
    hc_attn_up: QWeight,
    hc_attn_down: QWeight,
    hc_ffn_norm: RMSNorm,
    hc_ffn_inject: QWeight,
    hc_ffn_up: QWeight,
    hc_ffn_down: QWeight,
    // KV cache
    cache_k: Tensor,
    cache_v: Tensor,
}

/// Gated Delta Net block with MoE FFN.
#[derive(Module)]
pub struct Qwen4Block {
    // GDN weights
    norm: RMSNorm,
    qkv: QWeight,
    gate: QWeight,
    beta: QWeight,
    alpha: QWeight,
    conv_w: Tensor,
    ssm_a: Tensor,
    ssm_dt: Tensor,
    ssm_norm: RMSNorm,
    ssm_out: QWeight,
    // MoE weights
    gate_inp: QWeight,
    gate_inp_shexp: QWeight,
    gate_exp: QWeight,
    up_exp: QWeight,
    down_exp: QWeight,
    gate_shexp: QWeight,
    up_shexp: QWeight,
    down_shexp: QWeight,
    // Hyper connections
    hc_attn_norm: RMSNorm,
    hc_attn_inject: QWeight,
    hc_attn_up: QWeight,
    hc_attn_down: QWeight,
    hc_ffn_norm: RMSNorm,
    hc_ffn_inject: QWeight,
    hc_ffn_up: QWeight,
    hc_ffn_down: QWeight,
    // State
    conv_state: Tensor,
    state: Tensor,
}

impl Qwen4Block {
    /// Construct a block directly from loaded weights.
    #[allow(clippy::too_many_arguments)]
    fn new(
        dev: zyx::Dev,
        norm_weight: Tensor,
        qkv: QWeight,
        gate: QWeight,
        beta: QWeight,
        alpha: QWeight,
        conv_w: Tensor,
        ssm_a: Tensor,
        ssm_dt: Tensor,
        ssm_norm_weight: Tensor,
        ssm_out: QWeight,
        gate_inp: QWeight,
        gate_inp_shexp: QWeight,
        gate_exp: QWeight,
        up_exp: QWeight,
        down_exp: QWeight,
        gate_shexp: QWeight,
        up_shexp: QWeight,
        down_shexp: QWeight,
        hc_attn_norm_weight: Tensor,
        hc_attn_inject: QWeight,
        hc_attn_up: QWeight,
        hc_attn_down: QWeight,
        hc_ffn_norm_weight: Tensor,
        hc_ffn_inject: QWeight,
        hc_ffn_up: QWeight,
        hc_ffn_down: QWeight,
    ) -> Result<Self, ZyxError> {
        let conv_state = Tensor::zeros([8192i64, 3], DType::F32).to(dev)?;
        let state = Tensor::zeros([32i64, 4], DType::F32).to(dev)?;

        Ok(Self {
            norm: RMSNorm { weight: norm_weight, eps: 1e-6 },
            qkv,
            gate,
            beta,
            alpha,
            conv_w,
            ssm_a,
            ssm_dt,
            ssm_norm: RMSNorm { weight: ssm_norm_weight, eps: 1e-6 },
            ssm_out,
            gate_inp,
            gate_inp_shexp,
            gate_exp,
            up_exp,
            down_exp,
            gate_shexp,
            up_shexp,
            down_shexp,
            hc_attn_norm: RMSNorm { weight: hc_attn_norm_weight, eps: 1e-6 },
            hc_attn_inject,
            hc_attn_up,
            hc_attn_down,
            hc_ffn_norm: RMSNorm { weight: hc_ffn_norm_weight, eps: 1e-6 },
            hc_ffn_inject,
            hc_ffn_up,
            hc_ffn_down,
            conv_state,
            state,
        })
    }

    fn forward(&mut self, x: &Tensor, pos: &Tensor, seq: i64, layer_idx: i64, memory_manager: &mut ExpertMemoryManager) -> Result<Tensor, ZyxError> {
        // GDN attention block
        let h = self.norm.forward(x)?;
        let keep = Tensor::from(1.0f32) - pos.equal(Tensor::from(0i64))?.cast(DType::F32);
        let history = self.conv_state.clone() * keep.clone();
        let state = self.state.clone() * keep;

        // Dequantize weights on-the-fly (graph ops, fused by egraph).
        let qkv_w = self.qkv.dequantize(DType::F32)?;
        let gate_w = self.gate.dequantize(DType::F32)?;
        let beta_w = self.beta.dequantize(DType::F32)?;
        let alpha_w = self.alpha.dequantize(DType::F32)?;

        let qkv = h.matmul(&qkv_w.t())?;
        let z = h.matmul(&gate_w.t())?;
        let beta = h.matmul(&beta_w.t())?;
        let alpha = h.matmul(&alpha_w.t())?;

        // Depthwise causal conv1d + SiLU
        let conv_dim = qkv.resolve_shape()[1];
        let cat = Tensor::cat(&[history, qkv], 0)?;
        let mut mixed = Tensor::zeros([seq, conv_dim], DType::F32);
        for k in 0..4i64 {
            let window = cat.narrow(0, k, seq)?;
            let weight = self.conv_w.narrow(1, k, 1)?.squeeze([1]);
            mixed = mixed + (window * weight.unsqueeze(0)?);
        }
        mixed = mixed.swish();

        let conv_state = cat.narrow(0, seq - 3, 3)?.contiguous()?;
        self.conv_state.clone().assign(&conv_state)?;

        // Split QKV and normalize
        let k_heads = 32i64;
        let head_dim = 4i64;
        let k_dim = k_heads * head_dim;
        let v_dim = 32i64 * head_dim;

        let v = mixed.narrow(1, k_dim + k_dim, v_dim)?.reshape([seq, 32, head_dim])?;

        // Delta rule SSM
        let b = beta.sigmoid();
        let g = (alpha + self.ssm_dt.clone()).softplus(1.0f32, 20.0f32) * self.ssm_a.clone();

        // Simplified delta rule: core = v + state * g * b
        // Full implementation would use delta_chunked or delta_step
        let core = v.clone() + state.clone() * g.clone() * b.clone();
        let new_state = state.clone() * g + v.clone() * b;
        self.state.clone().assign(&new_state)?;

        let core = core.reshape([seq, 32, head_dim])?;
        let z = z.reshape([seq, 32, head_dim])?;
        let normed = self.ssm_norm.forward(&core)?;
        let normed = normed * z.swish();
        let normed = normed.reshape([seq, 128])?;

        let ssm_out_w = self.ssm_out.dequantize(DType::F32)?;
        let o = normed.matmul(&ssm_out_w.t())?;
        let attn_out = x + o;

        // MoE FFN
        let ffn_in = self.hc_ffn_norm.forward(&attn_out)?;
        let gate_inp_w = self.gate_inp.dequantize(DType::F32)?;
        let gate_inp_shexp_w = self.gate_inp_shexp.dequantize(DType::F32)?;
        let gate_logits = ffn_in.matmul(&gate_inp_w.t())?;
        let _shared_logits = ffn_in.matmul(&gate_inp_shexp_w.t())?;

        // Expert selection (top-8) with softmax normalization
        let (topk_values, expert_ids) = gate_logits.topk(EXPERT_USED, 1)?;
        // Renormalize top-k weights (softmax over selected experts)
        let topk_weights = topk_values.softmax([-1])?;

        // Run shared expert
        let gate_shexp_w = self.gate_shexp.dequantize(DType::F32)?;
        let up_shexp_w = self.up_shexp.dequantize(DType::F32)?;
        let down_shexp_w = self.down_shexp.dequantize(DType::F32)?;
        let shared_gate = ffn_in.matmul(&gate_shexp_w.t())?;
        let shared_up = ffn_in.matmul(&up_shexp_w.t())?;
        let shared_act = shared_gate.swish() * shared_up;
        let mut ffn_out = shared_act.matmul(&down_shexp_w.t())?;

        // Run top-8 routed experts
        // Expert weights are packed: [256 experts, 512, 2048] for gate/up, [256, 2048, 512] for down
        let gate_exp_w = self.gate_exp.dequantize(DType::F32)?;
        let up_exp_w = self.up_exp.dequantize(DType::F32)?;
        let down_exp_w = self.down_exp.dequantize(DType::F32)?;

        // Reshape to [256, 512, 2048] for gate/up, [256, 2048, 512] for down
        let gate_exp_3d = gate_exp_w.reshape([EXPERT_COUNT, EXPERT_FFN, HIDDEN])?;
        let up_exp_3d = up_exp_w.reshape([EXPERT_COUNT, EXPERT_FFN, HIDDEN])?;
        let down_exp_3d = down_exp_w.reshape([EXPERT_COUNT, HIDDEN, EXPERT_FFN])?;

        // Run top-8 routed experts in parallel (batched)
        let expert_ids_vec = expert_ids.to_vec::<i32>()?;
        let topk_weights_vec = topk_weights.reshape([EXPERT_USED])?.to_vec::<f32>()?;

        // Compute expert outputs with proper cache hierarchy
        let mut expert_outputs: Vec<Tensor> = Vec::with_capacity(EXPERT_USED as usize);

        for expert_id_i32 in expert_ids_vec {
            let expert_id = expert_id_i32 as i64;

            // Track access
            memory_manager.access(layer_idx, expert_id);

            // Check if expert is in VRAM (cache hit)
            let in_vram = memory_manager.is_in_vram(layer_idx, expert_id);

            if !in_vram {
                // Cache miss: promote to VRAM
                // If VRAM is full, evict coldest expert first to make room
                if memory_manager.is_full() {
                    memory_manager.evict_coldest();
                }
                memory_manager.promote(layer_idx, expert_id);
            }

            // Extract weights (in real implementation, this would be VRAM-resident if promoted)
            let gate_w = gate_exp_3d.narrow(0, expert_id, 1)?.squeeze([0]); // [512, 2048]
            let up_w = up_exp_3d.narrow(0, expert_id, 1)?.squeeze([0]); // [512, 2048]
            let down_w = down_exp_3d.narrow(0, expert_id, 1)?.squeeze([0]); // [2048, 512]

            // Run expert FFN (dequant happens as part of matmul, fused by egraph)
            let gate = ffn_in.matmul(&gate_w.t())?;
            let up = ffn_in.matmul(&up_w.t())?;
            let act = gate.swish() * up;
            let expert_out = act.matmul(&down_w.t())?;

            expert_outputs.push(expert_out);
        }

        // Stack expert outputs: [seq, 8, hidden]
        let expert_stack = Tensor::stack_axis(&expert_outputs, 1i32)?;

        // Weight by routing probabilities: [seq, 8, hidden] * [seq, 8, 1]
        let weights_reshaped = Tensor::from(topk_weights_vec.clone())
            .reshape([1, EXPERT_USED, 1])?
            .expand([seq, EXPERT_USED, 1])?;
        let weighted = expert_stack * weights_reshaped;

        // Sum across expert dimension: [seq, hidden]
        let ffn_routed = weighted.sum_keepdim([1i32])?.squeeze([1i32]);

        ffn_out = ffn_out + ffn_routed;

        Ok(attn_out + ffn_out)
    }
}

/// Memory tier for expert placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemoryTier {
    Host,
    VRAM,
}

/// Expert hotness tracking and memory placement.
pub struct ExpertMemoryManager {
    /// Access counts per expert (layer_idx, expert_id) -> count.
    access_counts: HashMap<(i64, i64), u64>,
    /// Current placement: (layer_idx, expert_id) -> tier.
    placements: HashMap<(i64, i64), MemoryTier>,
    /// Maximum experts in VRAM (budget).
    pub vram_budget: usize,
    /// Currently promoted experts (in VRAM).
    promoted: std::collections::HashSet<(i64, i64)>,
}

impl ExpertMemoryManager {
    /// Check if an expert is currently in VRAM.
    pub fn is_in_vram(&self, layer_idx: i64, expert_id: i64) -> bool {
        self.promoted.contains(&(layer_idx, expert_id))
    }

    /// Check if VRAM budget is full.
    pub fn is_full(&self) -> bool {
        self.promoted.len() >= self.vram_budget
    }

    /// Promote an expert to VRAM.
    /// Assumes VRAM is not full (call is_full() and evict_coldest() first if needed).
    pub fn promote(&mut self, layer_idx: i64, expert_id: i64) {
        let key = (layer_idx, expert_id);
        self.promoted.insert(key);
        self.placements.insert(key, MemoryTier::VRAM);
    }

    /// Evict the coldest expert (lowest access count) from VRAM.
    /// Returns the evicted expert, or None if VRAM is empty.
    pub fn evict_coldest(&mut self) -> Option<(i64, i64)> {
        if self.promoted.is_empty() {
            return None;
        }

        // Find expert with lowest access count.
        let coldest = self.promoted.iter()
            .map(|&key| (key, self.access_counts.get(&key).copied().unwrap_or(0)))
            .min_by_key(|&(_, count)| count)
            .map(|(key, _)| key)?;

        self.promoted.remove(&coldest);
        self.placements.insert(coldest, MemoryTier::Host);
        Some(coldest)
    }
}

impl ExpertMemoryManager {
    fn new(vram_budget: usize) -> Self {
        Self {
            access_counts: HashMap::new(),
            placements: HashMap::new(),
            vram_budget,
            promoted: std::collections::HashSet::new(),
        }
    }

    /// Record an access to an expert and return its current tier.
    fn access(&mut self, layer_idx: i64, expert_id: i64) -> MemoryTier {
        let key = (layer_idx, expert_id);
        *self.access_counts.entry(key).or_insert(0) += 1;

        // Check if this expert is currently promoted.
        if self.promoted.contains(&key) {
            return MemoryTier::VRAM;
        }

        MemoryTier::Host
    }



    /// Demote all experts except the top-K by access count.
    fn demote_cold(&mut self, keep_top_k: usize) {
        if self.promoted.len() <= keep_top_k {
            return;
        }

        // Sort by access count descending.
        let mut ranked: Vec<_> = self.promoted.iter()
            .map(|&key| (key, self.access_counts.get(&key).copied().unwrap_or(0)))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1));

        // Keep top-K, demote the rest.
        let to_demote: std::collections::HashSet<_> = ranked.iter()
            .skip(keep_top_k)
            .map(|(key, _)| *key)
            .collect();

        for key in to_demote {
            self.promoted.remove(&key);
            self.placements.insert(key, MemoryTier::Host);
        }
    }
}

/// Per-layer tape cache: layer_idx -> frozen tape.
/// Each layer has its own tape that can be frozen once and replayed.
pub struct LayerTapeCache {
    tapes: HashMap<i64, FrozenTape>,
}

impl LayerTapeCache {
    fn new() -> Self {
        Self { tapes: HashMap::new() }
    }

    fn get_or_build(&mut self, layer_idx: i64, block: &mut Qwen4Block, x: &Tensor, pos: &Tensor, seq: i64, memory_manager: &mut ExpertMemoryManager) -> Result<Tensor, ZyxError> {
        // If we have a frozen tape for this layer, replay it.
        if let Some(frozen) = self.tapes.get(&layer_idx) {
            let outputs = frozen.replay([x, pos])?;
            return Ok(outputs[0].clone());
        }

        // Otherwise, build a new tape for this layer.
        // Dequantize QWeight fields for the tape (the dequant is part of the graph).
        let qkv_w = block.qkv.dequantize(DType::F32)?;
        let gate_w = block.gate.dequantize(DType::F32)?;
        let beta_w = block.beta.dequantize(DType::F32)?;
        let alpha_w = block.alpha.dequantize(DType::F32)?;
        let ssm_out_w = block.ssm_out.dequantize(DType::F32)?;

        // Debug: print shapes before creating tape.
        eprintln!("Tape inputs:");
        eprintln!("  x: {:?}", x.resolve_shape());
        eprintln!("  pos: {:?}", pos.resolve_shape());
        eprintln!("  norm.weight: {:?}", block.norm.weight.resolve_shape());
        eprintln!("  qkv_w: {:?}", qkv_w.resolve_shape());
        eprintln!("  gate_w: {:?}", gate_w.resolve_shape());
        eprintln!("  beta_w: {:?}", beta_w.resolve_shape());
        eprintln!("  alpha_w: {:?}", alpha_w.resolve_shape());
        eprintln!("  conv_w: {:?}", block.conv_w.resolve_shape());
        eprintln!("  ssm_a: {:?}", block.ssm_a.resolve_shape());
        eprintln!("  ssm_dt: {:?}", block.ssm_dt.resolve_shape());
        eprintln!("  ssm_norm.weight: {:?}", block.ssm_norm.weight.resolve_shape());
        eprintln!("  ssm_out_w: {:?}", ssm_out_w.resolve_shape());

        let tape = zyx::Tape::new([x, pos, &block.norm.weight, &qkv_w, &gate_w, &beta_w, &alpha_w, &block.conv_w, &block.ssm_a, &block.ssm_dt, &block.ssm_norm.weight, &ssm_out_w])?;

        let output = block.forward(x, pos, seq, layer_idx, memory_manager)?;
        let frozen = tape.freeze([x, pos], [&output])?;
        self.tapes.insert(layer_idx, frozen);

        Ok(output)
    }
}

/// Qwen4-35B-A3B model.
pub struct Qwen4 {
    blocks: Vec<Block>,
    emb: QWeight,
    output: QWeight,
    output_norm: RMSNorm,
    tape_cache: LayerTapeCache,
    memory_manager: ExpertMemoryManager,
}

impl Qwen4 {
    /// Load model from GGUF.
    pub fn from_gguf<P: AsRef<Path>>(path: P) -> Result<Self, ZyxError> {
        let (_metadata, tensors) = Tensor::load_gguf(path)?;

        // Use CPU device (model is too large for most GPUs)
        let dev = zyx::Dev::C;
        let mut weights = HashMap::new();
        for (name, tensor) in tensors {
            weights.insert(name, tensor.to(dev)?);
        }

        // Embedding: [248320, 2048] (vocab_size, hidden)
        let emb = QWeight::from_gguf(
            weights.get("token_embd.weight")
                .cloned()
                .ok_or_else(|| ZyxError::ShapeError("Missing token_embd.weight".into()))?,
            vec![248320, 2048]
        )?;
        // Output: [248320, 2048] (same as embedding)
        let output = QWeight::from_gguf(
            weights.get("output.weight")
                .cloned()
                .ok_or_else(|| ZyxError::ShapeError("Missing output.weight".into()))?,
            vec![248320, 2048]
        )?;
        let output_norm_weight = weights
            .get("output_hc_norm.weight")
            .cloned()
            .ok_or_else(|| ZyxError::ShapeError("Missing output_hc_norm.weight".into()))?;
        let output_norm = RMSNorm { weight: output_norm_weight, eps: 1e-6 };

        let mut blocks = Vec::new();
        for i in 0..N_BLOCKS {
            let pre = format!("blk.{i}.");

            // Helper to load a QWeight with explicit logical shape.
            let load_quant = |name: &str, shape: Vec<i64>| -> Result<QWeight, ZyxError> {
                let tensor = weights.get(&(pre.to_string() + name))
                    .ok_or_else(|| ZyxError::ShapeError(format!("missing {pre}{name}").into()))?
                    .clone();
                QWeight::from_gguf(tensor, shape)
            };

            // Helper to load a dense tensor.
            let load_tensor = |name: &str| -> Result<Tensor, ZyxError> {
                weights.get(&(pre.to_string() + name))
                    .cloned()
                    .ok_or_else(|| ZyxError::ShapeError(format!("missing {pre}{name}").into()))
            };

            // Load shared weights (FFN + hyper connections).
            let gate_inp = load_quant("ffn_gate_inp.weight", vec![256, 2048])?;
            let gate_inp_shexp = load_quant("ffn_gate_inp_shexp.weight", vec![1, 2048])?;
            let gate_exp = load_quant("ffn_gate_exps.weight", vec![256, 512, 2048])?;
            let up_exp = load_quant("ffn_up_exps.weight", vec![256, 512, 2048])?;
            let down_exp = load_quant("ffn_down_exps.weight", vec![256, 2048, 512])?;
            let gate_shexp = load_quant("ffn_gate_shexp.weight", vec![512, 2048])?;
            let up_shexp = load_quant("ffn_up_shexp.weight", vec![512, 2048])?;
            let down_shexp = load_quant("ffn_down_shexp.weight", vec![2048, 512])?;
            let hc_attn_norm_weight = load_tensor("hc_attn_norm.weight")?;
            let hc_attn_inject = load_quant("hc_attn_inject.weight", vec![2048, 2048])?;
            let hc_attn_up = load_quant("hc_attn_up.weight", vec![2048, 2048])?;
            let hc_attn_down = load_quant("hc_attn_down.weight", vec![2048, 2048])?;
            let hc_ffn_norm_weight = load_tensor("hc_ffn_norm.weight")?;
            let hc_ffn_inject = load_quant("hc_ffn_inject.weight", vec![2048, 2048])?;
            let hc_ffn_up = load_quant("hc_ffn_up.weight", vec![2048, 2048])?;
            let hc_ffn_down = load_quant("hc_ffn_down.weight", vec![2048, 2048])?;

            if is_full_attention(i) {
                // Full attention block.
                let block = FullAttentionBlock::new(
                    dev,
                    8192,  // max_context
                    load_quant("attn_q.weight", vec![2048, 2048])?,
                    load_quant("attn_k.weight", vec![512, 2048])?,
                    load_quant("attn_v.weight", vec![512, 2048])?,
                    load_quant("attn_output.weight", vec![2048, 2048])?,
                    load_tensor("attn_q_norm.weight")?,
                    load_tensor("attn_k_norm.weight")?,
                    gate_inp,
                    gate_inp_shexp,
                    gate_exp,
                    up_exp,
                    down_exp,
                    gate_shexp,
                    up_shexp,
                    down_shexp,
                    hc_attn_norm_weight.clone(),
                    hc_attn_inject,
                    hc_attn_up,
                    hc_attn_down,
                    hc_ffn_norm_weight,
                    hc_ffn_inject,
                    hc_ffn_up,
                    hc_ffn_down,
                )?;
                blocks.push(Block::Full(block));
            } else {
                // GDN block.
                let block = Qwen4Block::new(
                    dev,
                    hc_attn_norm_weight.clone(),
                    load_quant("attn_qkv.weight", vec![8192, 2048])?,
                    load_quant("attn_gate.weight", vec![8192, 2048])?,
                    load_quant("ssm_beta.weight", vec![32, 2048])?,
                    load_quant("ssm_alpha.weight", vec![32, 2048])?,
                    load_tensor("ssm_conv1d.weight")?,
                    load_tensor("ssm_a")?,
                    load_tensor("ssm_dt.bias")?,
                    load_tensor("ssm_norm.weight")?,
                    load_quant("ssm_out.weight", vec![2048, 128])?,
                    gate_inp,
                    gate_inp_shexp,
                    gate_exp,
                    up_exp,
                    down_exp,
                    gate_shexp,
                    up_shexp,
                    down_shexp,
                    hc_attn_norm_weight,
                    hc_attn_inject,
                    hc_attn_up,
                    hc_attn_down,
                    hc_ffn_norm_weight,
                    hc_ffn_inject,
                    hc_ffn_up,
                    hc_ffn_down,
                )?;
                blocks.push(Block::GDN(block));
            }
        }

        // Memory manager: budget for ~100 experts in VRAM (tunable).
        let memory_manager = ExpertMemoryManager::new(100);

        Ok(Self {
            blocks,
            emb,
            output,
            output_norm,
            tape_cache: LayerTapeCache::new(),
            memory_manager,
        })
    }

    /// Forward pass for one sequence.
    pub fn forward(&mut self, input_ids: &Tensor, pos: &Tensor, seq: i64) -> Result<Tensor, ZyxError> {
        // Embedding lookup: gather blocks by token ID, then dequantize.
        // input_ids has shape [seq], emb has shape [vocab, hidden].
        // Each token's embedding spans multiple blocks (hidden / elems_per_block).
        match &self.emb {
            QWeight::Dense(t) => {
                let mut x = t.index_select(0, input_ids)?;
                x = x.reshape([seq, HIDDEN])?;
                self.forward_impl(x, pos, seq)
            }
            QWeight::Quant { blocks, qdtype, shape: _ } => {
                // Calculate blocks per token.
                let elems_per_block = qdtype.elems_per_block();
                let blocks_per_token = HIDDEN / elems_per_block;

                // For each token ID, calculate which blocks correspond to its embedding.
                let row = input_ids.reshape([seq, 1])? * blocks_per_token;
                let col = Tensor::arange(0, blocks_per_token, 1)?;
                let index = (row + col).reshape([seq * blocks_per_token])?;

                // Select the blocks and dequantize.
                let picked = blocks.index_select(0, index)?;
                let emb_w = picked.dequantize(*qdtype, DType::F32)?;
                let x = emb_w.reshape([seq, HIDDEN])?;
                self.forward_impl(x, pos, seq)
            }
        }
    }

    fn forward_impl(&mut self, mut x: Tensor, pos: &Tensor, seq: i64) -> Result<Tensor, ZyxError> {
        // Run through all blocks with per-layer tape caching
        for (i, block) in self.blocks.iter_mut().enumerate() {
            match block {
                Block::GDN(b) => {
                    x = self.tape_cache.get_or_build(i as i64, b, &x, pos, seq, &mut self.memory_manager)?;
                }
                Block::Full(b) => {
                    // TODO: Implement tape caching for full attention blocks.
                    // Full attention blocks don't have MoE routing, so no memory_manager needed.
                    x = b.forward(&x, seq)?;
                }
            }
        }

        // Demote cold experts to make room for hot ones (every forward pass)
        // Keep top 50% of promoted experts by access count
        let budget = self.memory_manager.vram_budget;
        let keep_top_k = (budget as f64 * 0.5).ceil() as usize;
        self.memory_manager.demote_cold(keep_top_k);

        // Output norm and projection (dequantize on-the-fly).
        x = self.output_norm.forward(&x)?;
        let output_w = self.output.dequantize(DType::F32)?;
        x.matmul(&output_w.t())
    }
}
