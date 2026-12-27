// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Qwen4-35B-A3B inference (UD-IQ4_XS GGUF trunk + Unsloth PLE shard).
//!
//! Weights stay packed in their GGUF super-block form. Dense trunk weights
//! live on the compute device; the engram table and the cold routed experts
//! stay in host RAM; a small LRU cache of hot experts lives on the compute
//! device in packed form. Dequantization is part of the traced matmul graph,
//! so the egraph fuses it into the product on the card.
//!
//! One frozen tape is kept per block (split into the pre-routing half and the
//! routed-expert half, because routing chooses the expert tensors that are
//! rebound on replay), plus one for the embedding and one for the head.

use std::collections::HashMap;
use std::path::Path;

use zyx::{DType, Dev, FrozenTape, GGUFMetadata, QDType, Tape, Tensor, ZyxError};

const N_BLOCKS: i64 = 40;
const HIDDEN: i64 = 2048;
const STREAMS: i64 = 4;
const STREAM_WIDTH: i64 = HIDDEN * STREAMS;
const HC_LOWRANK: i64 = 256;
const EPS: f64 = 1e-6;

const VOCAB: i64 = 248_320;
const N_HEAD: i64 = 16;
const N_KV: i64 = 2;
const HEAD_DIM: i64 = 256;
const ROT_DIM: i64 = 64;
const ROPE_THETA: f64 = 10_000_000.0;

const EXPERT_COUNT: i64 = 256;
const EXPERT_USED: usize = 8;
const EXPERT_FF: i64 = 512;
const SHARED_FF: i64 = 512;
const FULL_ATTN_INTERVAL: i64 = 4;

const GDN_K_HEADS: i64 = 16;
const GDN_V_HEADS: i64 = 32;
const GDN_STATE: i64 = 128;
const GDN_CONV: i64 = 4;
const GDN_KEY_DIM: i64 = GDN_K_HEADS * GDN_STATE;
const GDN_VALUE_DIM: i64 = GDN_V_HEADS * GDN_STATE;
const GDN_CONV_DIM: i64 = 2 * GDN_KEY_DIM + GDN_VALUE_DIM;

const PLE_LAYER: usize = 1;
const PLE_DIM: i64 = 2048;
const PLE_HEADS: usize = 16;
const PLE_CONV: i64 = 4;
const PLE_DILATION: i64 = 3;
const PLE_PAST: i64 = (PLE_CONV - 1) * PLE_DILATION;
const PLE_TABLE_ROWS: i64 = 160_003_584;
const PLE_BLOCKS_PER_TOKEN: usize = PLE_HEADS * 4;

fn compute_device() -> Dev {
    if let Ok(s) = std::env::var("ZYX_QWEN4_DEVICE") {
        return s
            .parse()
            .unwrap_or_else(|e| panic!("ZYX_QWEN4_DEVICE: {e}"));
    }
    Dev::all()
        .into_iter()
        .find(|d| !matches!(d, Dev::C))
        .unwrap_or(Dev::C)
}

fn detect_qdtype(block_bytes: i64) -> Option<QDType> {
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

#[derive(Clone)]
struct QWeight {
    blocks: Tensor,
    qdtype: QDType,
    shape: Vec<i64>,
}

impl QWeight {
    fn new(blocks: Tensor, qdtype: QDType, shape: Vec<i64>) -> Result<Self, ZyxError> {
        let bshape = blocks.resolve_shape();
        if blocks.dtype() != DType::U8 || bshape.len() != 2 {
            return Err(ZyxError::shape_error(
                format!(
                    "quantized weight must be rank-2 U8 blocks, got {bshape:?} {:?}",
                    blocks.dtype()
                )
                .into(),
            ));
        }
        let elems_per_block = qdtype.elems_per_block();
        let expected_blocks = shape.iter().product::<i64>() / elems_per_block;
        if bshape[0] != expected_blocks {
            return Err(ZyxError::shape_error(
                format!(
                    "quantized weight shape {:?} needs {} blocks of {elems_per_block} values, file has {}",
                    shape, expected_blocks, bshape[0]
                )
                .into(),
            ));
        }
        Ok(Self {
            blocks,
            qdtype,
            shape,
        })
    }

    fn dequant(&self, dtype: DType) -> Result<Tensor, ZyxError> {
        self.blocks
            .dequantize_dense(self.qdtype, dtype)?
            .reshape(self.shape.clone())
    }

    fn linear(&self, x: &Tensor) -> Result<Tensor, ZyxError> {
        let w = self.dequant(DType::F32)?;
        x.cast(DType::F32)
            .dot_dtype_output(&w.t(), DType::F32, DType::F32)
    }
}

#[derive(Clone)]
enum Weight {
    Dense(Tensor),
    Quant(QWeight),
}

impl Weight {
    fn linear(&self, x: &Tensor) -> Result<Tensor, ZyxError> {
        match self {
            Weight::Dense(w) => {
                let w = w.cast(DType::F32);
                x.cast(DType::F32)
                    .dot_dtype_output(&w.t(), DType::F32, DType::F32)
            }
            Weight::Quant(w) => w.linear(x),
        }
    }

    fn tensors(&self, out: &mut Vec<Tensor>) {
        match self {
            Weight::Dense(t) => out.push(t.clone()),
            Weight::Quant(w) => out.push(w.blocks.clone()),
        }
    }
}

fn move_tensor(t: Tensor, dev: Dev) -> Result<Tensor, ZyxError> {
    t.to(dev)
}

fn from_gguf_tensor(t: Tensor, logical_shape: Vec<i64>, dev: Dev) -> Result<Weight, ZyxError> {
    if t.dtype() == DType::U8 {
        let bshape = t.resolve_shape();
        if bshape.len() != 2 {
            return Err(ZyxError::shape_error(
                format!("quantized tensor is not rank-2: {bshape:?}").into(),
            ));
        }
        let qdtype = detect_qdtype(bshape[1]).ok_or_else(|| {
            ZyxError::parse_error(
                format!("unsupported quant block size {} bytes", bshape[1]).into(),
            )
        })?;
        Ok(Weight::Quant(QWeight::new(
            t.to(dev)?,
            qdtype,
            logical_shape,
        )?))
    } else {
        let t = move_tensor(t, dev)?;
        let shape = logical_shape.clone();
        let got = t.resolve_shape();
        if got != shape {
            if got.len() == 1 && shape.len() == 2 && shape[0] == 1 && got[0] == shape[1] {
                return Ok(Weight::Dense(t.reshape(shape)?));
            }
            return Err(ZyxError::shape_error(
                format!("dense tensor shape {got:?} does not match logical {shape:?}").into(),
            ));
        }
        Ok(Weight::Dense(t))
    }
}

fn rms_norm_last(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor, ZyxError> {
    let x = x.cast(DType::F32);
    let ms = (&x * &x).mean_keepdim([-1])?;
    let y = &x * (ms + eps).rsqrt();
    Ok(y * w.cast(DType::F32))
}

fn l2_norm_last(x: &Tensor, eps: f64) -> Result<Tensor, ZyxError> {
    let x = x.cast(DType::F32);
    let sq = (&x * &x).sum_keepdim([-1])?;
    Ok(&x * (sq + eps).rsqrt())
}

macro_rules! tsh {
    ($($e:expr),+ $(,)?) => { vec![$(Tensor::from($e)),+] };
}

fn grouped_norm_2d(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor, ZyxError> {
    let [seq, _] = x.dims::<2>()?;
    let x3 = x
        .cast(DType::F32)
        .reshape(tsh![seq.clone(), STREAMS, HIDDEN])?;
    let ms = (&x3 * &x3).mean_keepdim([-1])?;
    let normed = &x3 * (ms + eps).rsqrt();
    let w3 = w.cast(DType::F32).reshape(tsh![1, STREAMS, HIDDEN])?;
    (normed * w3).reshape(tsh![seq, STREAM_WIDTH])
}

fn hyper_read(
    x: &Tensor,
    norm: &Tensor,
    down: &Weight,
    up: &Weight,
    inject: Option<&Weight>,
    eps: f64,
) -> Result<(Tensor, Option<Tensor>), ZyxError> {
    let [seq, _] = x.dims::<2>()?;
    let xn = grouped_norm_2d(x, norm, eps)?;
    let lo = down.linear(&xn)?;
    let lo = (&lo / STREAMS as f32).swish();
    let gate = up.linear(&lo)?;
    let m = gate.sigmoid();
    let gated = (&xn * &m).reshape(tsh![seq.clone(), STREAMS, HIDDEN])?;
    let mixed = gated.mean([1])?;
    let w = inject
        .map(|inj| -> Result<Tensor, ZyxError> {
            let z = inj.linear(&xn)? / STREAMS as f32;
            Ok(z.sigmoid() * 2.0f32)
        })
        .transpose()?;
    Ok((mixed, w))
}

fn hyper_write(x: &Tensor, y: &Tensor, w: &Tensor) -> Result<Tensor, ZyxError> {
    let [seq, _] = x.dims::<2>()?;
    let x3 = x.reshape(tsh![seq.clone(), STREAMS, HIDDEN])?;
    let w3 = w.reshape(tsh![seq.clone(), STREAMS, 1])?;
    let y3 = y.reshape(tsh![seq.clone(), 1, HIDDEN])?;
    (x3 + w3 * y3).reshape(tsh![seq, STREAM_WIDTH])
}

struct Hyper {
    norm: Tensor,
    down: Weight,
    up: Weight,
    inject: Option<Weight>,
}

impl Hyper {
    fn tensors(&self, out: &mut Vec<Tensor>) {
        out.push(self.norm.clone());
        self.down.tensors(out);
        self.up.tensors(out);
        if let Some(inj) = &self.inject {
            inj.tensors(out);
        }
    }
}

struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    fn new(max_context: i64, dev: Dev) -> Result<Self, ZyxError> {
        let half = ROT_DIM / 2;
        let exp_scale = Tensor::from(-2.0f32 * (ROPE_THETA as f32).ln() / ROT_DIM as f32);
        let inv_freq = (Tensor::arange(0i64, half, 1i64)?.cast(DType::F32) * exp_scale)
            .exp()
            .reshape([1i64, half])?;
        let positions = Tensor::arange(0i64, max_context, 1i64)?
            .cast(DType::F32)
            .reshape([max_context, 1i64])?;
        let freqs = positions.matmul(&inv_freq)?;
        Ok(Self {
            cos: freqs.cos().to(dev)?,
            sin: freqs.sin().to(dev)?,
        })
    }

    fn apply(&self, x: &Tensor, pos: &Tensor, _heads: i64) -> Result<Tensor, ZyxError> {
        // x is [1, heads, HEAD_DIM]; zyx rope rotates the first ROT_DIM values.
        let cos = self.cos.narrow(0, pos.clone(), 1i64)?;
        let sin = self.sin.narrow(0, pos.clone(), 1i64)?;
        let x4 = x.transpose(0, 1)?.unsqueeze(0)?;
        let rotated = x4.narrow(3, 0i64, ROT_DIM)?;
        let rest = x4.narrow(3, ROT_DIM, HEAD_DIM - ROT_DIM)?;
        let rotated = rotated.rope(&cos, &sin)?;
        Tensor::cat([&rotated, &rest], 3)?
            .squeeze([0])
            .transpose(0, 1)
    }
}

struct Gdn {
    qkv: Weight,
    gate: Weight,
    beta: Weight,
    alpha: Weight,
    conv_w: Tensor,
    ssm_a: Tensor,
    ssm_dt: Tensor,
    ssm_norm: Tensor,
    ssm_out: Weight,
    conv_state: Tensor,
    state: Tensor,
}

impl Gdn {
    fn tensors(&self, out: &mut Vec<Tensor>) {
        self.qkv.tensors(out);
        self.gate.tensors(out);
        self.beta.tensors(out);
        self.alpha.tensors(out);
        out.push(self.conv_w.clone());
        out.push(self.ssm_a.clone());
        out.push(self.ssm_dt.clone());
        out.push(self.ssm_norm.clone());
        self.ssm_out.tensors(out);
        out.push(self.conv_state.clone());
        out.push(self.state.clone());
    }

    fn delta_step(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g_log: &Tensor,
        beta: &Tensor,
        state: &Tensor,
    ) -> Result<(Tensor, Tensor), ZyxError> {
        let q = q.squeeze([0]);
        let k = k.squeeze([0]);
        let v = v.squeeze([0]);
        let g = g_log.squeeze([0]).exp();
        let b = beta.squeeze([0]);

        let kv = (state * k.unsqueeze(2)?).sum([1])?;
        let delta = (v - g.unsqueeze(1)? * kv) * b.unsqueeze(1)?;
        let state = state * g.unsqueeze(1)?.unsqueeze(1)? + k.unsqueeze(2)? * delta.unsqueeze(1)?;
        let core = (state.clone() * q.unsqueeze(2)?).sum([1])?;
        Ok((core.unsqueeze(0)?, state))
    }

    fn forward(&mut self, h: &Tensor, pos: &Tensor) -> Result<Tensor, ZyxError> {
        let qkv = self.qkv.linear(h)?.contiguous()?;
        let z = self.gate.linear(h)?;
        let beta = self.beta.linear(h)?;
        let alpha = self.alpha.linear(h)?;

        let keep = Tensor::from(1.0f32) - pos.equal(0i64)?.cast(DType::F32);
        let history = &self.conv_state * &keep;
        let state_in = &self.state * &keep;

        let cat = Tensor::cat([&history, &qkv], 0)?;
        let mut mixed = cat.narrow(0, 0i64, 1i64)? * self.conv_w.narrow(1, 0i64, 1i64)?.t();
        for k in 1..GDN_CONV {
            mixed = mixed + cat.narrow(0, k, 1i64)? * self.conv_w.narrow(1, k, 1i64)?.t();
        }
        let mixed = mixed.swish();
        let new_conv = cat.narrow(0, 1i64, GDN_CONV - 1)?.contiguous()?;
        self.conv_state.clone().assign(&new_conv)?;

        let q = mixed
            .narrow(1, 0i64, GDN_KEY_DIM)?
            .reshape([1, GDN_K_HEADS, GDN_STATE])?;
        let k = mixed
            .narrow(1, GDN_KEY_DIM, GDN_KEY_DIM)?
            .reshape([1, GDN_K_HEADS, GDN_STATE])?;
        let v = mixed.narrow(1, 2 * GDN_KEY_DIM, GDN_VALUE_DIM)?.reshape([
            1,
            GDN_V_HEADS,
            GDN_STATE,
        ])?;

        let q = l2_norm_last(&q, EPS)? * (1.0f32 / (GDN_STATE as f32).sqrt());
        let k = l2_norm_last(&k, EPS)?;
        let rep = GDN_V_HEADS / GDN_K_HEADS;
        let q = q
            .unsqueeze(2)?
            .expand([1, GDN_K_HEADS, rep, GDN_STATE])?
            .reshape([1, GDN_V_HEADS, GDN_STATE])?;
        let k = k
            .unsqueeze(2)?
            .expand([1, GDN_K_HEADS, rep, GDN_STATE])?
            .reshape([1, GDN_V_HEADS, GDN_STATE])?;

        let b = beta.sigmoid();
        let g_log = (&alpha + &self.ssm_dt).softplus(1.0f32, 20.0f32) * &self.ssm_a;
        let (core, new_state) = Self::delta_step(&q, &k, &v, &g_log, &b, &state_in)?;
        self.state.clone().assign(&new_state)?;

        let core = core.reshape([1, GDN_V_HEADS, GDN_STATE])?;
        let z = z.reshape([1, GDN_V_HEADS, GDN_STATE])?;
        let normed = rms_norm_last(&core, &self.ssm_norm, EPS)? * z.sigmoid();
        let normed = normed.reshape([1, GDN_VALUE_DIM])?.contiguous()?;
        self.ssm_out.linear(&normed)
    }
}

struct Full {
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
    q_norm: Tensor,
    k_norm: Tensor,
    cache_k: Tensor,
    cache_v: Tensor,
    rope: Rope,
}

impl Full {
    fn tensors(&self, out: &mut Vec<Tensor>) {
        self.q.tensors(out);
        self.k.tensors(out);
        self.v.tensors(out);
        self.o.tensors(out);
        out.push(self.q_norm.clone());
        out.push(self.k_norm.clone());
        out.push(self.cache_k.clone());
        out.push(self.cache_v.clone());
        out.push(self.rope.cos.clone());
        out.push(self.rope.sin.clone());
    }

    fn forward(
        &mut self,
        h: &Tensor,
        pos: &Tensor,
        cache_len: &Tensor,
    ) -> Result<Tensor, ZyxError> {
        let qg = self.q.linear(h)?;
        let qg = qg.reshape([1, N_HEAD, 2, HEAD_DIM])?;
        let q = qg.narrow(2, 0i64, 1i64)?.squeeze([2]);
        let gate = qg.narrow(2, 1i64, 1i64)?.squeeze([2]);
        let q = rms_norm_last(&q, &self.q_norm, EPS)?;
        let k = self.k.linear(h)?.reshape([1, N_KV, HEAD_DIM])?;
        let k = rms_norm_last(&k, &self.k_norm, EPS)?;
        let v = self.v.linear(h)?.reshape([1, N_KV, HEAD_DIM])?;

        let q = self.rope.apply(&q, pos, N_HEAD)?;
        let k = self.rope.apply(&k, pos, N_KV)?;

        self.cache_k
            .clone()
            .narrow(0, pos.clone(), 1i64)?
            .assign(&k)?;
        self.cache_v
            .clone()
            .narrow(0, pos.clone(), 1i64)?
            .assign(&v)?;

        let kk = self
            .cache_k
            .narrow(0, 0i64, cache_len.clone())?
            .transpose(0, 1)?;
        let vv = self
            .cache_v
            .narrow(0, 0i64, cache_len.clone())?
            .transpose(0, 1)?;
        let rep = N_HEAD / N_KV;
        let kk = kk.unsqueeze(1)?.expand([-1i64, rep, -1, -1])?.reshape([
            Tensor::from(N_HEAD),
            cache_len.clone(),
            Tensor::from(HEAD_DIM),
        ])?;
        let vv = vv.unsqueeze(1)?.expand([-1i64, rep, -1, -1])?.reshape([
            Tensor::from(N_HEAD),
            cache_len.clone(),
            Tensor::from(HEAD_DIM),
        ])?;

        let q = q.transpose(0, 1)?;
        let out = q
            .attention(
                &kk,
                &vv,
                None,
                0.0,
                DType::F32,
                DType::F32,
                DType::F32,
            )?
            .transpose(0, 1)?
            .reshape([1, N_HEAD * HEAD_DIM])?;
        let gate = gate.reshape([1, N_HEAD * HEAD_DIM])?;
        let out = out * gate.sigmoid();
        self.o.linear(&out)
    }
}

enum Mixer {
    Gdn(Gdn),
    Full(Full),
}

impl Mixer {
    fn tensors(&self, out: &mut Vec<Tensor>) {
        match self {
            Mixer::Gdn(g) => g.tensors(out),
            Mixer::Full(f) => f.tensors(out),
        }
    }
}

struct Ple {
    key: Weight,
    value: Weight,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    conv_w: Tensor,
    conv_state: Tensor,
}

impl Ple {
    fn tensors(&self, out: &mut Vec<Tensor>) {
        self.key.tensors(out);
        self.value.tensors(out);
        out.push(self.norm_key.clone());
        out.push(self.norm_query.clone());
        out.push(self.norm_conv.clone());
        out.push(self.conv_w.clone());
        out.push(self.conv_state.clone());
    }

    fn forward(&mut self, x: &Tensor, row_blocks: &Tensor) -> Result<Tensor, ZyxError> {
        let emb = row_blocks
            .dequantize_dense(QDType::IQ4_NL, DType::F32)?
            .reshape([1, PLE_DIM])?;
        let key = self.key.linear(&emb)?;
        let value = self.value.linear(&emb)?;
        let key = grouped_norm_2d(&key, &self.norm_key, EPS)?;
        let query = grouped_norm_2d(x, &self.norm_query, EPS)?;
        let key3 = key.reshape([1, STREAMS, HIDDEN])?;
        let query3 = query.reshape([1, STREAMS, HIDDEN])?;
        let s = (key3 * query3).sum_keepdim([-1])?;
        let s = s * (1.0f32 / (HIDDEN as f32).sqrt());
        let mag = s
            .abs()
            .clamp(Tensor::from(1e-6f32), Tensor::from(1e30f32))?
            .sqrt();
        let gate = (s.sign() * mag).sigmoid();
        let value3 = value.reshape([1, 1, HIDDEN])?;
        let gated = (value3 * gate).reshape([1, STREAM_WIDTH])?;
        let normed = grouped_norm_2d(&gated, &self.norm_conv, EPS)?;
        let padded = Tensor::cat([&self.conv_state, &normed], 0)?.contiguous()?; // [past + 1, width]
        let mut conv_out = padded.narrow(0, 0i64, 1i64)? * self.conv_w.narrow(1, 0i64, 1i64)?.t();
        for j in 1..PLE_CONV {
            conv_out = conv_out
                + padded.narrow(0, j * PLE_DILATION, 1i64)? * self.conv_w.narrow(1, j, 1i64)?.t();
        }
        let conv_out = conv_out.swish();
        let new_state = padded.narrow(0, 1i64, PLE_PAST)?.contiguous()?;
        self.conv_state.clone().assign(&new_state)?;
        Ok((gated + conv_out).contiguous()?)
    }
}

struct ExpertHost {
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    gate_qdtype: QDType,
    up_qdtype: QDType,
    down_qdtype: QDType,
    gate_blocks: i64,
    up_blocks: i64,
    down_blocks: i64,
    gate_row_bytes: i64,
    up_row_bytes: i64,
    down_row_bytes: i64,
    gate_off: i64,
    up_off: i64,
    down_off: i64,
    gate_bytes: i64,
    up_bytes: i64,
    down_bytes: i64,
    slot_stride: i64,
}

impl ExpertHost {
    fn new(
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        gate_qdtype: QDType,
        up_qdtype: QDType,
        down_qdtype: QDType,
        gate_blocks: i64,
        up_blocks: i64,
        down_blocks: i64,
        gate_row_bytes: i64,
        up_row_bytes: i64,
        down_row_bytes: i64,
    ) -> Self {
        let gate_bytes = gate_blocks * gate_row_bytes;
        let up_bytes = up_blocks * up_row_bytes;
        let down_bytes = down_blocks * down_row_bytes;
        let gate_off = 0;
        let up_off = gate_bytes;
        let down_off = gate_off + gate_bytes + up_bytes;
        let blob = down_off + down_bytes;
        let slot_stride = (blob + 255) / 256 * 256;
        Self {
            gate,
            up,
            down,
            gate_qdtype,
            up_qdtype,
            down_qdtype,
            gate_blocks,
            up_blocks,
            down_blocks,
            gate_row_bytes,
            up_row_bytes,
            down_row_bytes,
            gate_off,
            up_off,
            down_off,
            gate_bytes,
            up_bytes,
            down_bytes,
            slot_stride,
        }
    }

    /// Fill `slot` in the single persistent slot allocation with expert `expert`,
    /// copying gate/up/down straight from the mmap-backed host tensors into the
    /// strata blob layout `[gate | up | down]`.
    fn fill_slot(&self, slots: &Tensor, slot: usize, expert: u32) -> Result<(), ZyxError> {
        let id = i64::from(expert);
        let base = slot as i64 * self.slot_stride;
        let dst_gate = slots
            .narrow(0, base + self.gate_off, self.gate_bytes)?
            .reshape([self.gate_blocks, self.gate_row_bytes])?;
        let src_gate = self.gate.narrow(0, id * self.gate_blocks, self.gate_blocks)?;
        dst_gate.assign(&src_gate)?;
        let dst_up = slots
            .narrow(0, base + self.up_off, self.up_bytes)?
            .reshape([self.up_blocks, self.up_row_bytes])?;
        let src_up = self.up.narrow(0, id * self.up_blocks, self.up_blocks)?;
        dst_up.assign(&src_up)?;
        let dst_down = slots
            .narrow(0, base + self.down_off, self.down_bytes)?
            .reshape([self.down_blocks, self.down_row_bytes])?;
        let src_down = self.down.narrow(0, id * self.down_blocks, self.down_blocks)?;
        dst_down.assign(&src_down)?;
        Ok(())
    }
}

struct Moe {
    gate_inp: Weight,
    gate_inp_shexp: Weight,
    gate_shexp: Weight,
    up_shexp: Weight,
    down_shexp: Weight,
    host: ExpertHost,
}

impl Moe {
    fn shared_tensors(&self, out: &mut Vec<Tensor>) {
        self.gate_inp_shexp.tensors(out);
        self.gate_shexp.tensors(out);
        self.up_shexp.tensors(out);
        self.down_shexp.tensors(out);
    }

    fn compute(
        &self,
        h: &Tensor,
        x_after_attn: &Tensor,
        w_ffn: &Tensor,
        weights: &Tensor,
        slots: &Tensor,
        slot_ids: &[Tensor],
    ) -> Result<Tensor, ZyxError> {
        let mut routed: Option<Tensor> = None;
        for (i, slot_id) in slot_ids.iter().enumerate() {
            let base = slot_id.clone() * self.host.slot_stride;
            let gate_blocks = slots
                .narrow(0, base.clone() + self.host.gate_off, self.host.gate_bytes)?
                .reshape([self.host.gate_blocks, self.host.gate_row_bytes])?;
            let up_base = slot_id.clone() * self.host.slot_stride;
            let up_blocks = slots
                .narrow(0, up_base + self.host.up_off, self.host.up_bytes)?
                .reshape([self.host.up_blocks, self.host.up_row_bytes])?;
            let down_base = slot_id.clone() * self.host.slot_stride;
            let down_blocks = slots
                .narrow(0, down_base + self.host.down_off, self.host.down_bytes)?
                .reshape([self.host.down_blocks, self.host.down_row_bytes])?;
            let gate_w = QWeight {
                blocks: gate_blocks,
                qdtype: self.host.gate_qdtype,
                shape: vec![EXPERT_FF, HIDDEN],
            };
            let up_w = QWeight {
                blocks: up_blocks,
                qdtype: self.host.up_qdtype,
                shape: vec![EXPERT_FF, HIDDEN],
            };
            let down_w = QWeight {
                blocks: down_blocks,
                qdtype: self.host.down_qdtype,
                shape: vec![HIDDEN, EXPERT_FF],
            };
            let gate = gate_w.linear(h)?;
            let up = up_w.linear(h)?;
            let act = (gate.swish() * up).contiguous()?;
            let out = down_w.linear(&act)?;
            let wi = weights.narrow(1, i as i64, 1i64)?;
            let out = out * wi;
            routed = Some(match routed {
                Some(r) => r + out,
                None => out,
            });
        }
        let routed = routed.expect("eight routed experts");
        let shared_gate = self.gate_shexp.linear(h)?;
        let shared_up = self.up_shexp.linear(h)?;
        let shared_act = (shared_gate.swish() * shared_up).contiguous()?;
        let shared_out = self.down_shexp.linear(&shared_act)?;
        let shared_scale = self.gate_inp_shexp.linear(h)?.sigmoid();
        let ffn_out = routed + shared_out * shared_scale;
        hyper_write(x_after_attn, &ffn_out, w_ffn)
    }
}

struct ExpertCache {
    budget: usize,
    n_layers: usize,
    layer_next: Vec<usize>,
    entries: HashMap<(usize, u32), usize>,
    slots: Tensor,
    hits: u64,
    misses: u64,
}

impl ExpertCache {
    fn new(budget: usize, n_layers: usize, slot_stride: i64, dev: Dev) -> Result<Self, ZyxError> {
        assert!(n_layers > 0, "ExpertCache needs at least one layer");
        let total_slots = budget + EXPERT_USED;
        let total_bytes = total_slots as i64 * slot_stride;
        let slots = Tensor::zeros([total_bytes], DType::U8)
            .contiguous()?
            .to(dev)?;
        Ok(Self {
            budget,
            n_layers,
            layer_next: vec![0; n_layers],
            entries: HashMap::new(),
            slots,
            hits: 0,
            misses: 0,
        })
    }

    /// Slots layer `layer` may admit into, matching strata's per-layer admission:
    /// `q = slots / n_layers`, layer `l` owns `[l*q, (l+1)*q)` and the last
    /// layer takes the remainder.
    fn layer_slot_range(&self, layer: usize) -> (usize, usize) {
        let q = self.budget / self.n_layers;
        let lo = layer * q;
        let hi = if layer == self.n_layers - 1 {
            self.budget
        } else {
            (layer + 1) * q
        };
        (lo, hi)
    }

    fn get(
        &mut self,
        layer: usize,
        expert: u32,
        host: &ExpertHost,
        scratch_index: usize,
    ) -> Result<usize, ZyxError> {
        let key = (layer, expert);
        if let Some(&slot) = self.entries.get(&key) {
            self.hits += 1;
            return Ok(slot);
        }
        self.misses += 1;
        let (_, hi) = self.layer_slot_range(layer);
        let slot = if self.layer_next[layer] < hi {
            let slot = self.layer_next[layer];
            self.layer_next[layer] += 1;
            self.entries.insert(key, slot);
            slot
        } else {
            // Per-layer quota full: keep every resident expert and overwrite
            // one of the shared miss slots in place in the same allocation.
            self.budget + scratch_index
        };
        host.fill_slot(&self.slots, slot, expert)?;
        Ok(slot)
    }
}

struct Block {
    hc_attn: Hyper,
    hc_ffn: Hyper,
    mixer: Mixer,
    moe: Moe,
    ple: Option<Ple>,
    pre_plan: Option<FrozenTape>,
    moe_plan: Option<FrozenTape>,
}

struct PreOut {
    x_after_attn: Tensor,
    h_ffn: Tensor,
    w_ffn: Tensor,
    router_weights: Tensor,
    router_ids: Tensor,
}

impl Block {
    fn pre_params(&self) -> Vec<Tensor> {
        let mut out = Vec::new();
        self.hc_attn.tensors(&mut out);
        self.hc_ffn.tensors(&mut out);
        self.mixer.tensors(&mut out);
        self.moe.gate_inp.tensors(&mut out);
        if let Some(ple) = &self.ple {
            ple.tensors(&mut out);
        }
        out
    }

    fn moe_params(&self) -> Vec<Tensor> {
        let mut out = Vec::new();
        self.moe.shared_tensors(&mut out);
        out
    }

    fn compute_pre(
        &mut self,
        x: &Tensor,
        pos: &Tensor,
        cache_len: &Tensor,
        ple_blocks: Option<&Tensor>,
    ) -> Result<PreOut, ZyxError> {
        let streams = if let Some(ple) = &mut self.ple {
            let rows = ple_blocks.expect("PLE row blocks input");
            x + &ple.forward(x, rows)?
        } else {
            x.clone()
        };
        let (h, w_attn) = hyper_read(
            &streams,
            &self.hc_attn.norm,
            &self.hc_attn.down,
            &self.hc_attn.up,
            self.hc_attn.inject.as_ref(),
            EPS,
        )?;
        let w_attn = w_attn.expect("block attention inject");
        let y = match &mut self.mixer {
            Mixer::Gdn(g) => g.forward(&h, pos)?,
            Mixer::Full(f) => f.forward(&h, pos, cache_len)?,
        };
        let x_after_attn = hyper_write(&streams, &y, &w_attn)?;
        let (h_ffn, w_ffn) = hyper_read(
            &x_after_attn,
            &self.hc_ffn.norm,
            &self.hc_ffn.down,
            &self.hc_ffn.up,
            self.hc_ffn.inject.as_ref(),
            EPS,
        )?;
        let w_ffn = w_ffn.expect("block ffn inject");
        let router_logits = self.moe.gate_inp.linear(&h_ffn)?;
        let (topk_values, topk_ids) = router_logits.topk(EXPERT_USED as i64, 1)?;
        let router_weights = topk_values.softmax([-1])?;
        let router_ids = topk_ids.cast(DType::I32);
        Ok(PreOut {
            x_after_attn,
            h_ffn,
            w_ffn,
            router_weights,
            router_ids,
        })
    }

    fn pre_state_outputs(&self) -> Vec<Tensor> {
        match &self.mixer {
            Mixer::Gdn(g) => vec![g.conv_state.clone(), g.state.clone()],
            Mixer::Full(f) => vec![f.cache_k.clone(), f.cache_v.clone()],
        }
    }

    fn forward_pre(
        &mut self,
        x: &Tensor,
        pos: &Tensor,
        cache_len: &Tensor,
        ple_blocks: Option<&Tensor>,
    ) -> Result<PreOut, ZyxError> {
        let uses_cache_len = matches!(self.mixer, Mixer::Full(_));
        if let Some(plan) = &self.pre_plan {
            eprintln!("[qwen4] forward_pre replay start");
            let mut inputs = vec![x, pos];
            if uses_cache_len {
                inputs.push(cache_len);
            }
            if let Some(rows) = ple_blocks {
                inputs.push(rows);
            }
            let res = plan.replay(inputs)?;
            eprintln!("[qwen4] forward_pre replay done");
            return Ok(PreOut {
                x_after_attn: res[0].clone(),
                h_ffn: res[1].clone(),
                w_ffn: res[2].clone(),
                router_weights: res[3].clone(),
                router_ids: res[4].clone(),
            });
        }
        eprintln!("[qwen4] forward_pre build start");
        let params = self.pre_params();
        let tape = Tape::new(params.iter())?;
        tape.add(x)?;
        if let Some(rows) = ple_blocks {
            tape.add(rows)?;
        }
        let out = self.compute_pre(x, pos, cache_len, ple_blocks)?;
        eprintln!("[qwen4] forward_pre compute done");
        let mut outputs = vec![
            out.x_after_attn.clone(),
            out.h_ffn.clone(),
            out.w_ffn.clone(),
            out.router_weights.clone(),
            out.router_ids.clone(),
        ];
        outputs.extend(self.pre_state_outputs());
        let plan = {
            let mut inputs = vec![x, pos];
            if uses_cache_len {
                inputs.push(cache_len);
            }
            if let Some(rows) = ple_blocks {
                inputs.push(rows);
            }
            eprintln!("[qwen4] forward_pre freeze start");
            let p = tape.freeze(inputs, &outputs)?;
            eprintln!("[qwen4] forward_pre freeze done");
            p
        };
        let mut inputs = vec![x, pos];
        if uses_cache_len {
            inputs.push(cache_len);
        }
        if let Some(rows) = ple_blocks {
            inputs.push(rows);
        }
        eprintln!("[qwen4] forward_pre initial replay start");
        let res = plan.replay(inputs)?;
        eprintln!("[qwen4] forward_pre initial replay done");
        let out = PreOut {
            x_after_attn: res[0].clone(),
            h_ffn: res[1].clone(),
            w_ffn: res[2].clone(),
            router_weights: res[3].clone(),
            router_ids: res[4].clone(),
        };
        self.pre_plan = Some(plan);
        Ok(out)
    }

    fn forward_moe(
        &mut self,
        x_after_attn: &Tensor,
        h_ffn: &Tensor,
        w_ffn: &Tensor,
        weights: &Tensor,
        slots: &Tensor,
        slot_ids: &[usize],
    ) -> Result<Tensor, ZyxError> {
        let mut unique_slot_vars: Vec<(usize, Tensor)> = Vec::new();
        let mut slot_vars: Vec<Tensor> = Vec::with_capacity(slot_ids.len());
        for &s in slot_ids {
            if let Some((_, v)) = unique_slot_vars.iter().find(|(u, _)| *u == s) {
                slot_vars.push(v.clone());
            } else {
                let v = Tensor::variable(s as i64);
                unique_slot_vars.push((s, v.clone()));
                slot_vars.push(v);
            }
        }
        if let Some(plan) = &self.moe_plan {
            eprintln!("[qwen4] forward_moe replay start");
            let mut inputs = vec![
                x_after_attn.clone(),
                h_ffn.clone(),
                w_ffn.clone(),
                weights.clone(),
                slots.clone(),
            ];
            for &(s, _) in &unique_slot_vars {
                inputs.push(Tensor::variable(s as i64));
            }
            let res = plan.replay(inputs.iter())?;
            eprintln!("[qwen4] forward_moe replay done");
            return Ok(res[0].clone());
        }
        eprintln!("[qwen4] forward_moe build start");
        let params = self.moe_params();
        let tape = Tape::new(params.iter())?;
        let mut inputs = vec![
            x_after_attn.clone(),
            h_ffn.clone(),
            w_ffn.clone(),
            weights.clone(),
            slots.clone(),
        ];
        for (_, v) in &unique_slot_vars {
            inputs.push(v.clone());
        }
        for t in &inputs[..5] {
            tape.add(t)?;
        }
        let out = self
            .moe
            .compute(h_ffn, x_after_attn, w_ffn, weights, slots, &slot_vars)?;
        eprintln!("[qwen4] forward_moe compute done");
        eprintln!("[qwen4] forward_moe freeze start");
        let plan = tape.freeze(inputs.iter(), [&out])?;
        eprintln!("[qwen4] forward_moe freeze done");
        eprintln!("[qwen4] forward_moe initial replay start");
        let res = plan.replay(inputs.iter())?;
        eprintln!("[qwen4] forward_moe initial replay done");
        self.moe_plan = Some(plan);
        Ok(res[0].clone())
    }
}

struct NgramHash {
    multipliers: Vec<u64>,
    offsets: Vec<u64>,
    vocab_sizes: Vec<u64>,
    heads_per_ngram: usize,
    ngram: usize,
    eos: u32,
    history: Vec<u32>,
}

impl NgramHash {
    fn new(meta: &GGUFMetadata) -> Result<Self, ZyxError> {
        let multipliers = meta
            .ints("qwen4exp.ple.layer_multipliers")?
            .into_iter()
            .map(|v| v as u64)
            .collect::<Vec<_>>();
        let offsets = meta
            .ints("qwen4exp.ple.head_offsets")?
            .into_iter()
            .map(|v| v as u64)
            .collect::<Vec<_>>();
        let vocab_sizes = meta
            .ints("qwen4exp.ple.head_vocab_sizes")?
            .into_iter()
            .map(|v| v as u64)
            .collect::<Vec<_>>();
        let heads_per_ngram = meta.int("qwen4exp.ple.heads_per_ngram")? as usize;
        let ngram = meta.int("qwen4exp.ple.ngram_size")? as usize;
        let eos = meta.int("qwen4exp.ple.eos_token_id")? as u32;
        let history = vec![eos; ngram - 1];
        Ok(Self {
            multipliers,
            offsets,
            vocab_sizes,
            heads_per_ngram,
            ngram,
            eos,
            history,
        })
    }

    fn row_ids(&mut self, token: u32) -> Vec<u64> {
        let mut shifted = vec![token as u64; self.ngram];
        let mut cut = false;
        for p in 1..self.ngram {
            let back = self.history[self.ngram - 1 - p];
            cut |= back == self.eos;
            shifted[p] = if cut { self.eos } else { back } as u64;
        }
        let mut mixed = shifted[0].wrapping_mul(self.multipliers[0]);
        let mut out = Vec::with_capacity(self.offsets.len());
        for order in 2..=self.ngram {
            mixed ^= shifted[order - 1].wrapping_mul(self.multipliers[order - 1]);
            let start = (order - 2) * self.heads_per_ngram;
            let end = (order - 1) * self.heads_per_ngram;
            for h in start..end {
                out.push(mixed % self.vocab_sizes[h] + self.offsets[h]);
            }
        }
        self.history.rotate_left(1);
        if let Some(last) = self.history.last_mut() {
            *last = token;
        }
        out
    }
}

struct EngramTable {
    blocks: Tensor,
    lookup_plan: Option<FrozenTape>,
}

impl EngramTable {
    fn lookup_blocks(&mut self, ids: &[u64], dev: Dev) -> Result<Tensor, ZyxError> {
        let rows = Tensor::from(ids);
        if self.lookup_plan.is_none() {
            let tape = Tape::new([&self.blocks])?;
            tape.add(&rows)?;
            let starts = rows.reshape([PLE_HEADS as i64, 1i64])? * 4i64;
            let offs = Tensor::arange(0i64, 4i64, 1i64)?.reshape([1i64, 4i64])?;
            let index = (starts + offs)
                .reshape([PLE_BLOCKS_PER_TOKEN as i64])?
                .cast(DType::I32);
            let gathered = self.blocks.index_select(0, index)?;
            self.lookup_plan = Some(tape.freeze([&rows], [&gathered])?);
        }
        let gathered = self.lookup_plan.as_ref().unwrap().replay([&rows])?.remove(0);
        gathered.to(dev)
    }
}

fn load_engram<B: AsRef<Path>>(path: B) -> Result<EngramTable, ZyxError> {
    let (_, mut tensors) = Tensor::load_gguf(path)?;
    let t = tensors
        .remove("per_layer_token_embd.weight")
        .ok_or_else(|| {
            ZyxError::parse_error("engram gguf is missing per_layer_token_embd.weight".into())
        })?;
    if t.dtype() != DType::U8 {
        return Err(ZyxError::parse_error(
            "engram table is not quantized U8".into(),
        ));
    }
    let shape = t.resolve_shape();
    if shape != [PLE_TABLE_ROWS * 4, 18] {
        return Err(ZyxError::parse_error(
            format!("engram table shape {shape:?}").into(),
        ));
    }
    Ok(EngramTable {
        blocks: t.to(Dev::C)?,
        lookup_plan: None,
    })
}

pub struct Qwen4 {
    dev: Dev,
    blocks: Vec<Block>,
    emb: QWeight,
    emb_blocks_per_token: i64,
    output: Weight,
    hc_head: Hyper,
    cache: ExpertCache,
    max_context: i64,
    pos: i64,
    engram: EngramTable,
    ngram: NgramHash,
    embed_plan: Option<FrozenTape>,
    head_plan: Option<FrozenTape>,
}

impl Qwen4 {
    pub fn from_gguf(
        trunk_path: impl AsRef<Path>,
        engram_path: impl AsRef<Path>,
        max_context: i64,
        hot_experts: usize,
    ) -> Result<Self, ZyxError> {
        if hot_experts == 0 {
            return Err(ZyxError::parse_error("hot_experts must be positive".into()));
        }
        let (metadata, mut host) = Tensor::load_gguf(trunk_path)?;
        let block_count = metadata.int("qwen4exp.block_count")?;
        if block_count != N_BLOCKS {
            return Err(ZyxError::parse_error(
                format!("block_count {block_count}, expected {N_BLOCKS}").into(),
            ));
        }
        let engram = load_engram(&engram_path)?;
        let ngram = NgramHash::new(&metadata)?;
        let dev = compute_device();

        fn take_weight(
            host: &mut HashMap<String, Tensor>,
            name: &str,
            shape: Vec<i64>,
            dev: Dev,
        ) -> Result<Weight, ZyxError> {
            let t = host.remove(name).ok_or_else(|| {
                ZyxError::parse_error(format!("gguf is missing tensor `{name}`").into())
            })?;
            from_gguf_tensor(t, shape, dev)
        }
        fn take_f32(
            host: &mut HashMap<String, Tensor>,
            name: &str,
            dev: Dev,
        ) -> Result<Tensor, ZyxError> {
            let t = host.remove(name).ok_or_else(|| {
                ZyxError::parse_error(format!("gguf is missing tensor `{name}`").into())
            })?;
            move_tensor(t, dev)
        }
        fn take_expert(
            host: &mut HashMap<String, Tensor>,
            name: &str,
        ) -> Result<(Tensor, QDType, i64, i64), ZyxError> {
            let t = host.remove(name).ok_or_else(|| {
                ZyxError::parse_error(format!("gguf is missing tensor `{name}`").into())
            })?;
            if t.dtype() != DType::U8 {
                return Err(ZyxError::parse_error(
                    format!("{name} is not quantized").into(),
                ));
            }
            let shape = t.resolve_shape();
            if shape.len() != 2 {
                return Err(ZyxError::parse_error(
                    format!("{name} is not rank-2 blocks").into(),
                ));
            }
            let row_bytes = shape[1];
            let qdtype = detect_qdtype(row_bytes).ok_or_else(|| {
                ZyxError::parse_error(format!("{name}: unsupported quant row {row_bytes}").into())
            })?;
            let total_blocks = shape[0];
            let blocks_per_expert = total_blocks / EXPERT_COUNT;
            let expected = (EXPERT_FF * HIDDEN) / qdtype.elems_per_block();
            if blocks_per_expert != expected {
                return Err(ZyxError::parse_error(
                    format!("{name}: {blocks_per_expert} blocks/expert, expected {expected}")
                        .into(),
                ));
            }
            Ok((t, qdtype, blocks_per_expert, row_bytes))
        }

        let emb_blocks = host
            .remove("token_embd.weight")
            .ok_or_else(|| ZyxError::parse_error("missing token_embd.weight".into()))?;
        let emb_bshape = emb_blocks.resolve_shape();
        let emb_qdtype = detect_qdtype(emb_bshape[1])
            .ok_or_else(|| ZyxError::parse_error("unknown token_embd quant".into()))?;
        let emb = QWeight::new(emb_blocks.to(dev)?, emb_qdtype, vec![VOCAB, HIDDEN])?;
        let emb_blocks_per_token = HIDDEN / emb_qdtype.elems_per_block();

        let output = take_weight(&mut host, "output.weight", vec![VOCAB, HIDDEN], dev)?;

        let hc_head = Hyper {
            norm: take_f32(&mut host, "output_hc_norm.weight", dev)?,
            down: take_weight(
                &mut host,
                "output_hc_down.weight",
                vec![HC_LOWRANK, STREAM_WIDTH],
                dev,
            )?,
            up: take_weight(
                &mut host,
                "output_hc_up.weight",
                vec![STREAM_WIDTH, HC_LOWRANK],
                dev,
            )?,
            inject: None,
        };

        let rope = Rope::new(max_context, dev)?;
        let mut blocks = Vec::with_capacity(N_BLOCKS as usize);
        for i in 0..N_BLOCKS {
            let pre = format!("blk.{i}.");
            let add = |name: &str| format!("{pre}{name}");

            let hc_attn = Hyper {
                norm: take_f32(&mut host, &add("hc_attn_norm.weight"), dev)?,
                down: take_weight(
                    &mut host,
                    &add("hc_attn_down.weight"),
                    vec![HC_LOWRANK, STREAM_WIDTH],
                    dev,
                )?,
                up: take_weight(
                    &mut host,
                    &add("hc_attn_up.weight"),
                    vec![STREAM_WIDTH, HC_LOWRANK],
                    dev,
                )?,
                inject: Some(take_weight(
                    &mut host,
                    &add("hc_attn_inject.weight"),
                    vec![STREAMS, STREAM_WIDTH],
                    dev,
                )?),
            };
            let hc_ffn = Hyper {
                norm: take_f32(&mut host, &add("hc_ffn_norm.weight"), dev)?,
                down: take_weight(
                    &mut host,
                    &add("hc_ffn_down.weight"),
                    vec![HC_LOWRANK, STREAM_WIDTH],
                    dev,
                )?,
                up: take_weight(
                    &mut host,
                    &add("hc_ffn_up.weight"),
                    vec![STREAM_WIDTH, HC_LOWRANK],
                    dev,
                )?,
                inject: Some(take_weight(
                    &mut host,
                    &add("hc_ffn_inject.weight"),
                    vec![STREAMS, STREAM_WIDTH],
                    dev,
                )?),
            };

            let mixer = if (i + 1) % FULL_ATTN_INTERVAL == 0 {
                Mixer::Full(Full {
                    q: take_weight(
                        &mut host,
                        &add("attn_q.weight"),
                        vec![2 * N_HEAD * HEAD_DIM, HIDDEN],
                        dev,
                    )?,
                    k: take_weight(
                        &mut host,
                        &add("attn_k.weight"),
                        vec![N_KV * HEAD_DIM, HIDDEN],
                        dev,
                    )?,
                    v: take_weight(
                        &mut host,
                        &add("attn_v.weight"),
                        vec![N_KV * HEAD_DIM, HIDDEN],
                        dev,
                    )?,
                    o: take_weight(
                        &mut host,
                        &add("attn_output.weight"),
                        vec![HIDDEN, N_HEAD * HEAD_DIM],
                        dev,
                    )?,
                    q_norm: take_f32(&mut host, &add("attn_q_norm.weight"), dev)?,
                    k_norm: take_f32(&mut host, &add("attn_k_norm.weight"), dev)?,
                    cache_k: Tensor::zeros([max_context, N_KV, HEAD_DIM], DType::F32)
                        .contiguous()?
                        .to(dev)?,
                    cache_v: Tensor::zeros([max_context, N_KV, HEAD_DIM], DType::F32)
                        .contiguous()?
                        .to(dev)?,
                    rope: Rope {
                        cos: rope.cos.clone(),
                        sin: rope.sin.clone(),
                    },
                })
            } else {
                Mixer::Gdn(Gdn {
                    qkv: take_weight(
                        &mut host,
                        &add("attn_qkv.weight"),
                        vec![GDN_CONV_DIM, HIDDEN],
                        dev,
                    )?,
                    gate: take_weight(
                        &mut host,
                        &add("attn_gate.weight"),
                        vec![GDN_VALUE_DIM, HIDDEN],
                        dev,
                    )?,
                    beta: take_weight(
                        &mut host,
                        &add("ssm_beta.weight"),
                        vec![GDN_V_HEADS, HIDDEN],
                        dev,
                    )?,
                    alpha: take_weight(
                        &mut host,
                        &add("ssm_alpha.weight"),
                        vec![GDN_V_HEADS, HIDDEN],
                        dev,
                    )?,
                    conv_w: take_f32(&mut host, &add("ssm_conv1d.weight"), dev)?,
                    ssm_a: take_f32(&mut host, &add("ssm_a"), dev)?,
                    ssm_dt: take_f32(&mut host, &add("ssm_dt.bias"), dev)?,
                    ssm_norm: take_f32(&mut host, &add("ssm_norm.weight"), dev)?,
                    ssm_out: take_weight(
                        &mut host,
                        &add("ssm_out.weight"),
                        vec![HIDDEN, GDN_VALUE_DIM],
                        dev,
                    )?,
                    conv_state: Tensor::zeros([GDN_CONV - 1, GDN_CONV_DIM], DType::F32)
                        .contiguous()?
                        .to(dev)?,
                    state: Tensor::zeros([GDN_V_HEADS, GDN_STATE, GDN_STATE], DType::F32)
                        .contiguous()?
                        .to(dev)?,
                })
            };

            let gate_inp = take_weight(
                &mut host,
                &add("ffn_gate_inp.weight"),
                vec![EXPERT_COUNT, HIDDEN],
                dev,
            )?;
            let gate_inp_shexp = take_weight(
                &mut host,
                &add("ffn_gate_inp_shexp.weight"),
                vec![1, HIDDEN],
                dev,
            )?;
            let gate_shexp = take_weight(
                &mut host,
                &add("ffn_gate_shexp.weight"),
                vec![SHARED_FF, HIDDEN],
                dev,
            )?;
            let up_shexp = take_weight(
                &mut host,
                &add("ffn_up_shexp.weight"),
                vec![SHARED_FF, HIDDEN],
                dev,
            )?;
            let down_shexp = take_weight(
                &mut host,
                &add("ffn_down_shexp.weight"),
                vec![HIDDEN, SHARED_FF],
                dev,
            )?;
            let (gate_exp, gate_qdtype, gate_blocks, gate_row_bytes) =
                take_expert(&mut host, &add("ffn_gate_exps.weight"))?;
            let (up_exp, up_qdtype, up_blocks, up_row_bytes) =
                take_expert(&mut host, &add("ffn_up_exps.weight"))?;
            let (down_exp, down_qdtype, down_blocks, down_row_bytes) =
                take_expert(&mut host, &add("ffn_down_exps.weight"))?;
            let moe = Moe {
                gate_inp,
                gate_inp_shexp,
                gate_shexp,
                up_shexp,
                down_shexp,
                host: ExpertHost::new(
                    gate_exp,
                    up_exp,
                    down_exp,
                    gate_qdtype,
                    up_qdtype,
                    down_qdtype,
                    gate_blocks,
                    up_blocks,
                    down_blocks,
                    gate_row_bytes,
                    up_row_bytes,
                    down_row_bytes,
                ),
            };

            let ple = if i as usize == PLE_LAYER {
                Some(Ple {
                    key: take_weight(
                        &mut host,
                        &add("ple_key.weight"),
                        vec![STREAM_WIDTH, PLE_DIM],
                        dev,
                    )?,
                    value: take_weight(
                        &mut host,
                        &add("ple_value.weight"),
                        vec![HIDDEN, PLE_DIM],
                        dev,
                    )?,
                    norm_key: take_f32(&mut host, &add("ple_norm_key.weight"), dev)?,
                    norm_query: take_f32(&mut host, &add("ple_norm_query.weight"), dev)?,
                    norm_conv: take_f32(&mut host, &add("ple_norm_conv.weight"), dev)?,
                    conv_w: take_f32(&mut host, &add("ple_conv1d.weight"), dev)?,
                    conv_state: Tensor::zeros([PLE_PAST, STREAM_WIDTH], DType::F32)
                        .contiguous()?
                        .to(dev)?,
                })
            } else {
                None
            };

            blocks.push(Block {
                hc_attn,
                hc_ffn,
                mixer,
                moe,
                ple,
                pre_plan: None,
                moe_plan: None,
            });
        }

        let n_layers = blocks.len();
        let slot_stride = blocks[0].moe.host.slot_stride;
        for block in &blocks {
            assert_eq!(block.moe.host.slot_stride, slot_stride, "expert slot stride differs between layers");
        }
        Ok(Self {
            dev,
            blocks,
            emb,
            emb_blocks_per_token,
            output,
            hc_head,
            cache: ExpertCache::new(hot_experts, n_layers, slot_stride, dev)?,
            max_context,
            pos: 0,
            engram,
            ngram,
            embed_plan: None,
            head_plan: None,
        })
    }

    fn embed(&mut self, token: u32) -> Result<Tensor, ZyxError> {
        let ids = Tensor::variable(token as i64);
        if let Some(plan) = &self.embed_plan {
            eprintln!("[qwen4] embed replay start");
            let r = plan.replay([&ids])?.remove(0);
            eprintln!("[qwen4] embed replay done");
            return Ok(r);
        }
        eprintln!("[qwen4] embed build start");
        let input = Tensor::variable(token as i64);
        let params = vec![self.emb.blocks.clone()];
        let tape = Tape::new(params.iter())?;
        tape.add(&ids)?;
        let out = self.embed_compute(&ids)?;
        eprintln!("[qwen4] embed compute done; freeze start");
        let plan = tape.freeze([&input], [&out])?;
        eprintln!("[qwen4] embed freeze done; replay start");
        let res = plan.replay([&input])?.remove(0);
        eprintln!("[qwen4] embed initial replay done");
        self.embed_plan = Some(plan);
        Ok(res)
    }

    fn embed_compute(&self, ids: &Tensor) -> Result<Tensor, ZyxError> {
        let row = ids.clone() * self.emb_blocks_per_token;
        let col = Tensor::arange(0i64, self.emb_blocks_per_token, 1i64)?.to(self.dev)?;
        let index = (row + col).cast(DType::I32);
        let picked = self.emb.blocks.index_select(0, index)?;
        let x = picked
            .dequantize_dense(self.emb.qdtype, DType::F32)?
            .reshape([1, HIDDEN])?;
        x.unsqueeze(1)?
            .expand([1, STREAMS, HIDDEN])?
            .reshape([1, STREAM_WIDTH])
    }

    fn head_forward(&mut self, streams: &Tensor) -> Result<Tensor, ZyxError> {
        if let Some(plan) = &self.head_plan {
            eprintln!("[qwen4] head replay start");
            let r = plan.replay([streams])?.remove(0);
            eprintln!("[qwen4] head replay done");
            return Ok(r);
        }
        eprintln!("[qwen4] head build start");
        let mut params = Vec::new();
        self.hc_head.tensors(&mut params);
        self.output.tensors(&mut params);
        let tape = Tape::new(params.iter())?;
        tape.add(streams)?;
        let out = self.head_compute(streams)?;
        eprintln!("[qwen4] head compute done; freeze start");
        let plan = tape.freeze([streams], [&out])?;
        eprintln!("[qwen4] head freeze done; replay start");
        let res = plan.replay([streams])?.remove(0);
        eprintln!("[qwen4] head initial replay done");
        self.head_plan = Some(plan);
        Ok(res)
    }

    fn head_compute(&self, streams: &Tensor) -> Result<Tensor, ZyxError> {
        let (mixed, _) = hyper_read(
            streams,
            &self.hc_head.norm,
            &self.hc_head.down,
            &self.hc_head.up,
            self.hc_head.inject.as_ref(),
            EPS,
        )?;
        self.output.linear(&mixed)
    }

    /// Runs one token through the model and returns logits `[1, vocab]`.
    pub fn forward_token(&mut self, token: u32) -> Result<Tensor, ZyxError> {
        if self.pos >= self.max_context {
            return Err(ZyxError::shape_error(
                format!(
                    "position {} reached max_context {}",
                    self.pos, self.max_context
                )
                .into(),
            ));
        }
        eprintln!(
            "[qwen4] forward_token pos={} token={} embed start",
            self.pos, token
        );
        let mut x = self.embed(token)?;
        eprintln!("[qwen4] forward_token embed done");
        let pos = Tensor::variable(self.pos);
        let cache_len = Tensor::variable(self.pos + 1);

        let mut ple_blocks: Option<Tensor> = None;
        if let Some(block) = self.blocks.get(PLE_LAYER) {
            if block.ple.is_some() {
                eprintln!("[qwen4] ngram row_ids start");
                let ids = self.ngram.row_ids(token);
                eprintln!("[qwen4] engram lookup start");
                ple_blocks = Some(self.engram.lookup_blocks(&ids, self.dev)?);
                eprintln!("[qwen4] engram lookup done");
            }
        } else {
            let _ = self.ngram.row_ids(token);
        }

        for i in 0..self.blocks.len() {
            eprintln!("[qwen4] block {i} pre start");
            let pre = {
                let block = &mut self.blocks[i];
                let rows = if i == PLE_LAYER {
                    ple_blocks.as_ref()
                } else {
                    None
                };
                block.forward_pre(&x, &pos, &cache_len, rows)?
            };
            eprintln!("[qwen4] block {i} pre done; router ids start");
            let ids = pre
                .router_ids
                .reshape([EXPERT_USED as i64])?
                .to_vec::<i32>()?;
            eprintln!("[qwen4] block {i} router ids={ids:?}; cache get start");
            let slot_ids = {
                let host = &self.blocks[i].moe.host;
                let mut slot_ids = Vec::with_capacity(EXPERT_USED);
                for (scratch_index, &id) in ids.iter().enumerate() {
                    slot_ids.push(self.cache.get(i, id as u32, host, scratch_index)?);
                }
                slot_ids
            };
            let slots = self.cache.slots.clone();
            eprintln!("[qwen4] block {i} cache done; moe start");
            let block = &mut self.blocks[i];
            x = block.forward_moe(
                &pre.x_after_attn,
                &pre.h_ffn,
                &pre.w_ffn,
                &pre.router_weights,
                &slots,
                &slot_ids,
            )?;
            eprintln!("[qwen4] block {i} moe done");
        }

        self.pos += 1;
        eprintln!("[qwen4] head start");
        let out = self.head_forward(&x)?;
        eprintln!("[qwen4] head done");
        Ok(out)
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        (self.cache.hits, self.cache.misses)
    }
}
