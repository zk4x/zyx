// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Llama CLI: loads weights, samples tokens, prints text.
//!
//! The model itself lives in the `llama` library target (`src/lib.rs`), so
//! benchmarks and other examples can reuse it without going through the CLI.

use clap::Parser;
use llama::Llama;
use rand::{distr::Distribution, SeedableRng};
use tokenizers::Tokenizer;
use zyx::{DType, Module, Tensor, ZyxError};

fn parse_dtype(s: &str) -> Result<DType, String> {
    match s.to_lowercase().as_str() {
        "f32" => Ok(DType::F32),
        "f16" => Ok(DType::F16),
        "bf16" => Ok(DType::BF16),
        _ => Err(format!("unsupported dtype: {s} (use f32, f16, bf16)")),
    }
}

pub struct LogitsProcessor {
    rng: rand::rngs::StdRng,
    sampling: Sampling,
}

#[derive(Clone, PartialEq, Debug)]
pub enum Sampling {
    ArgMax,
    All { temperature: f64 },
    TopK { k: usize, temperature: f64 },
    TopP { p: f64, temperature: f64 },
    TopKThenTopP { k: usize, p: f64, temperature: f64 },
}

impl LogitsProcessor {
    pub fn new(seed: u64, temperature: Option<f64>, top_p: Option<f64>) -> Self {
        let temperature = temperature.and_then(|v| if v < 1e-7 { None } else { Some(v) });
        let sampling = match temperature {
            None => Sampling::ArgMax,
            Some(temperature) => match top_p {
                None => Sampling::All { temperature },
                Some(p) => Sampling::TopP { p, temperature },
            },
        };
        let rng = rand::rngs::StdRng::seed_from_u64(seed);
        Self { rng, sampling }
    }

    fn sample_argmax(&mut self, logits: &Tensor) -> u32 {
        use std::sync::OnceLock;
        use zyx::kernel::{CompiledKernel, Dev, Kernel, MemScope};

        const NBLOCKS: u32 = 128;
        const THREADS: u32 = 256;
        static KERNEL: OnceLock<(zyx::FrozenTape, Tensor, CompiledKernel, CompiledKernel)> =
            OnceLock::new();
        let (frozen, n, kernel1, _kernel2) = KERNEL.get_or_init(|| {
            let mut k = Kernel::new(Dev::Auto);
            let x = k.param(DType::F32);
            let n = k.variable(DType::I64);
            let block_v = k.param_mut(DType::F32);
            let block_i = k.param_mut(DType::I32);
            let block = k.group_range(0, i64::from(NBLOCKS));
            let tid = k.local_range(0, THREADS);
            let zero_idx = k.const_idx(0i64);
            let threads_c = k.const_idx(i64::from(THREADS));
            let block_base = k.mul(block, threads_c);
            let global_tid = k.add(block_base, tid);
            let stride = k.const_idx(i64::from(NBLOCKS * THREADS));
            let last = k.const_idx(i64::from(NBLOCKS * THREADS) - 1);
            let padded = k.add(n, last);
            let trips = k.div(padded, stride);
            let max_v = k.storage(DType::F32, MemScope::Register, 1);
            let max_i = k.storage(DType::I32, MemScope::Register, 1);
            let neg_inf = k.const_val(f32::NEG_INFINITY);
            let zero_i = k.const_val(0i32);
            k.store(max_v, neg_inf, zero_idx);
            k.store(max_i, zero_i, zero_idx);
            k.loop_over(trips, |k, trip| {
                let base = k.mul(trip, stride);
                let idx = k.add(base, global_tid);
                let valid = k.cmplt(idx, n);
                k.if_over(valid, |k| {
                    let v = k.load(x, idx);
                    let cur = k.load(max_v, zero_idx);
                    let better = k.cmpgt(v, cur);
                    let next_v = k.select(better, v, cur);
                    let cur_i = k.load(max_i, zero_idx);
                    let idx_i32 = k.cast(idx, DType::I32);
                    let next_i = k.select(better, idx_i32, cur_i);
                    k.store(max_v, next_v, zero_idx);
                    k.store(max_i, next_i, zero_idx);
                });
            });

            let smem_v = k.storage(DType::F32, MemScope::Local, i64::from(THREADS));
            let smem_i = k.storage(DType::I32, MemScope::Local, i64::from(THREADS));
            let local_v = k.load(max_v, zero_idx);
            let local_i = k.load(max_i, zero_idx);
            k.store(smem_v, local_v, tid);
            k.store(smem_i, local_i, tid);
            k.barrier();
            let mut half = THREADS / 2;
            while half >= 1 {
                let half_c = k.const_idx(i64::from(half));
                let active = k.cmplt(tid, half_c);
                k.if_over(active, |k| {
                    let other = k.add(tid, half_c);
                    let v1 = k.load(smem_v, tid);
                    let i1 = k.load(smem_i, tid);
                    let v2 = k.load(smem_v, other);
                    let i2 = k.load(smem_i, other);
                    let gt = k.cmpgt(v2, v1);
                    let eq = k.equal(v2, v1);
                    let tie = k.cmplt(i2, i1);
                    let tied = k.and(eq, tie);
                    let better = k.or_(gt, tied);
                    let best_v = k.select(better, v2, v1);
                    let best_i = k.select(better, i2, i1);
                    k.store(smem_v, best_v, tid);
                    k.store(smem_i, best_i, tid);
                });
                k.barrier();
                half /= 2;
            }
            let first_thread = k.equal(tid, zero_idx);
            k.if_over(first_thread, |k| {
                let best_v = k.load(smem_v, zero_idx);
                let best_i = k.load(smem_i, zero_idx);
                k.store(block_v, best_v, block);
                k.store(block_i, best_i, block);
            });
            k.verify();
            let compiled1 = k.compile().unwrap();

            let mut k = Kernel::new(Dev::Auto);
            let block_v = k.param(DType::F32);
            let block_i = k.param(DType::I32);
            let out = k.param_mut(DType::I32);
            let tid = k.local_range(0, NBLOCKS);
            let zero_idx = k.const_idx(0i64);
            let max_v = k.storage(DType::F32, MemScope::Register, 1);
            let max_i = k.storage(DType::I32, MemScope::Register, 1);
            let v = k.load(block_v, tid);
            let i = k.load(block_i, tid);
            k.store(max_v, v, zero_idx);
            k.store(max_i, i, zero_idx);
            let smem_v = k.storage(DType::F32, MemScope::Local, i64::from(NBLOCKS));
            let smem_i = k.storage(DType::I32, MemScope::Local, i64::from(NBLOCKS));
            let local_v = k.load(max_v, zero_idx);
            let local_i = k.load(max_i, zero_idx);
            k.store(smem_v, local_v, tid);
            k.store(smem_i, local_i, tid);
            k.barrier();
            let mut half = NBLOCKS / 2;
            while half >= 1 {
                let half_c = k.const_idx(i64::from(half));
                let active = k.cmplt(tid, half_c);
                k.if_over(active, |k| {
                    let other = k.add(tid, half_c);
                    let v1 = k.load(smem_v, tid);
                    let i1 = k.load(smem_i, tid);
                    let v2 = k.load(smem_v, other);
                    let i2 = k.load(smem_i, other);
                    let gt = k.cmpgt(v2, v1);
                    let eq = k.equal(v2, v1);
                    let tie = k.cmplt(i2, i1);
                    let tied = k.and(eq, tie);
                    let better = k.or_(gt, tied);
                    let best_v = k.select(better, v2, v1);
                    let best_i = k.select(better, i2, i1);
                    k.store(smem_v, best_v, tid);
                    k.store(smem_i, best_i, tid);
                });
                k.barrier();
                half /= 2;
            }
            let first_thread = k.equal(tid, zero_idx);
            k.if_over(first_thread, |k| {
                let result = k.load(smem_i, zero_idx);
                k.store(out, result, zero_idx);
            });
            k.verify();
            let compiled2 = k.compile().unwrap();
            assert_eq!(
                compiled1.device(),
                compiled2.device(),
                "argmax kernels compiled on different devices"
            );

            let len = logits.dims::<1>().unwrap()[0].item::<i64>();
            let n = Tensor::variable(len);
            let proxy = Tensor::zeros([len], DType::F32);
            let proxy = if proxy.device() != compiled1.device() {
                proxy.to(compiled1.device()).unwrap()
            } else {
                proxy
            };
            let tape = zyx::Tape::empty();
            tape.add(&proxy).unwrap();
            let blocks = compiled1
                .forward(
                    &[&proxy, &n],
                    vec![[i64::from(NBLOCKS)], [i64::from(NBLOCKS)]],
                )
                .unwrap();
            let outputs = compiled2
                .forward(&[&blocks[0], &blocks[1]], vec![Vec::<Tensor>::new()])
                .unwrap();
            let frozen = tape.freeze([&proxy, &n], &outputs).unwrap();
            (frozen, n, compiled1, compiled2)
        });
        let converted = if logits.device() != kernel1.device() {
            Some(logits.to(kernel1.device()).unwrap())
        } else {
            None
        };
        let logits = converted.as_ref().unwrap_or(logits);
        let out = frozen.replay([logits, n]).unwrap();
        let idx: i32 = out.into_iter().next().unwrap().item();
        idx as u32
    }

    fn sample_multinomial(&mut self, prs: &[f32]) -> u32 {
        let distr = rand::distr::weighted::WeightedIndex::new(prs).unwrap();
        distr.sample(&mut self.rng) as u32
    }

    fn sample_topp(&mut self, prs: &mut [f32], top_p: f32) -> u32 {
        let mut argsort: Vec<usize> = (0..prs.len()).collect();
        argsort.sort_by(|&i, &j| prs[j].total_cmp(&prs[i]));
        let mut cumsum = 0.0;
        for &i in &argsort {
            if cumsum >= top_p {
                prs[i] = 0.0;
            } else {
                cumsum += prs[i];
            }
        }
        self.sample_multinomial(prs)
    }

    fn sample_topk(&mut self, prs: &mut [f32], top_k: usize) -> u32 {
        if top_k >= prs.len() {
            return self.sample_multinomial(prs);
        }
        let mut argsort: Vec<usize> = (0..prs.len()).collect();
        let (indices, _, _) =
            argsort.select_nth_unstable_by(top_k, |&i, &j| prs[j].total_cmp(&prs[i]));
        let top_prs: Vec<f32> = indices.iter().map(|&i| prs[i]).collect();
        let index = self.sample_multinomial(&top_prs);
        indices[index as usize] as u32
    }

    pub fn sample(&mut self, logits: &Tensor) -> u32 {
        let logits = logits.cast(DType::F32);
        match &self.sampling {
            Sampling::ArgMax => self.sample_argmax(&logits),
            Sampling::All { temperature: _ } => {
                let prs = logits.softmax([-1]).unwrap();
                let prs: Vec<f32> = prs.try_into().unwrap();
                self.sample_multinomial(&prs)
            }
            Sampling::TopK { k, temperature } => {
                let logits = &logits / *temperature;
                let prs = logits.softmax([-1]).unwrap();
                let mut prs: Vec<f32> = prs.try_into().unwrap();
                self.sample_topk(&mut prs, *k)
            }
            Sampling::TopP { p, temperature } => {
                let logits = &logits / *temperature;
                let prs = logits.softmax([-1]).unwrap();
                let mut prs: Vec<f32> = prs.try_into().unwrap();
                if *p <= 0.0 || *p >= 1.0 {
                    self.sample_multinomial(&prs)
                } else {
                    self.sample_topp(&mut prs, *p as f32)
                }
            }
            Sampling::TopKThenTopP { k, p, temperature } => {
                let logits = &logits / *temperature;
                let prs = logits.softmax([-1]).unwrap();
                let prs: Vec<f32> = prs.try_into().unwrap();
                let mut argsort: Vec<usize> = (0..prs.len()).collect();
                let (indices, _, _) =
                    argsort.select_nth_unstable_by(*k, |&i, &j| prs[j].total_cmp(&prs[i]));
                let mut prs_topk = vec![0.0f32; prs.len()];
                let sum: f32 = indices.iter().map(|&i| prs[i]).sum();
                for &i in indices.iter() {
                    prs_topk[i] = prs[i] / sum;
                }
                if *p <= 0.0 || *p >= 1.0 {
                    self.sample_multinomial(&prs_topk)
                } else {
                    self.sample_topp(&mut prs_topk, *p as f32)
                }
            }
        }
    }
}

pub fn apply_repeat_penalty(logits: &Tensor, penalty: f32, context: &[u32]) -> Tensor {
    let mut logits: Vec<f32> = logits.cast(DType::F32).try_into().unwrap();
    let mut seen = std::collections::HashSet::new();
    for &tid in context {
        if seen.contains(&tid) {
            continue;
        }
        seen.insert(tid);
        if let Some(logit) = logits.get_mut(tid as usize) {
            if *logit >= 0.0 {
                *logit /= penalty;
            } else {
                *logit *= penalty;
            }
        }
    }
    Tensor::from(logits)
}

struct TextGeneration {
    model: Llama,
    tokenizer: Tokenizer,
    logits_processor: LogitsProcessor,
    repeat_penalty: f32,
    repeat_last_n: usize,
    verbose_prompt: bool,
}

impl TextGeneration {
    fn new(
        model: Llama,
        tokenizer: Tokenizer,
        seed: u64,
        temp: Option<f64>,
        top_p: Option<f64>,
        repeat_penalty: f32,
        repeat_last_n: usize,
        verbose_prompt: bool,
    ) -> Self {
        let logits_processor = LogitsProcessor::new(seed, temp, top_p);
        Self {
            model,
            tokenizer,
            logits_processor,
            repeat_penalty,
            repeat_last_n,
            verbose_prompt,
        }
    }

    fn run(&mut self, prompt: &str, sample_len: usize) -> Result<(), ZyxError> {
        use std::io::Write;
        let encoding = self.tokenizer.encode(prompt, true).unwrap();
        if encoding.is_empty() {
            panic!("Empty prompts are not supported.");
        }
        if self.verbose_prompt {
            for (token, id) in encoding.get_tokens().iter().zip(encoding.get_ids().iter()) {
                println!(
                    "{id:7} -> '{}'",
                    token.replace('▁', " ").replace("<0x0A>", "\n")
                );
            }
        }
        let tokens: Vec<u32> = encoding.get_ids().to_vec();
        let eos_token = self.tokenizer.token_to_id("<|end_of_text|>").unwrap_or(2);
        let mut generated_tokens = 0usize;
        println!("prompt:\n{prompt}");
        std::io::stdout().flush().unwrap();
        // The first three decoded tokens pay kernel compilation and BeamSearch
        // for the decode shapes; the throughput clock starts after them.
        let mut measured: Option<std::time::Instant> = None;

        let mut start_pos = 0usize;
        // prefill: process the entire prompt at once
        let input = Tensor::from(tokens.clone()).unsqueeze(0).unwrap();
        let mut logits = self.model.forward(&input, start_pos);
        logits = logits.squeeze([0]);
        let decode_device = logits.device();
        let next_token = self.logits_processor.sample(&logits);
        let token_str = self.tokenizer.decode(&[next_token], true).unwrap();
        // Tokens stream as text: one piece at a time, no ids, no line per
        // token. The tokenizer's pieces concatenate into the final text.
        print!("{token_str}");
        std::io::stdout().flush().unwrap();
        start_pos = tokens.len();
        let mut last_tok = next_token;
        let decode_input = Tensor::from(vec![0u32])
            .unsqueeze(0)
            .unwrap()
            .to(decode_device)
            .unwrap();

        // generate one token at a time
        let mut pending_print: Option<u32> = None;
        for _ in 1..sample_len {
            decode_input
                .clone()
                .assign(Tensor::from_vec(vec![last_tok], [1i64, 1i64]).unwrap())
                .unwrap();
            let mut logits = self.model.forward(&decode_input, start_pos);
            // Decode and print the previous token while the GPU runs this
            // step, instead of after the wait for its logits.
            if let Some(tok) = pending_print.take() {
                let token_str = self.tokenizer.decode(&[tok], true).unwrap();
                print!("{token_str}");
                std::io::stdout().flush().unwrap();
            }
            logits = logits.squeeze([0]);
            let logits = if self.repeat_penalty == 1.0 {
                logits
            } else {
                apply_repeat_penalty(
                    &logits,
                    self.repeat_penalty,
                    &tokens[tokens.len().saturating_sub(self.repeat_last_n)..],
                )
            };
            let next_token = self.logits_processor.sample(&logits);
            pending_print = Some(next_token);
            start_pos += 1;
            last_tok = next_token;
            generated_tokens += 1;
            if generated_tokens == 3 {
                measured = Some(std::time::Instant::now());
            }
            if next_token == eos_token {
                break;
            }
        }
        if let Some(tok) = pending_print {
            let token_str = self.tokenizer.decode(&[tok], true).unwrap();
            print!("{token_str}");
            std::io::stdout().flush().unwrap();
        }
        match measured {
            Some(started) if generated_tokens > 3 => println!(
                "\n{generated_tokens} tokens generated ({:.2} token/s)",
                (generated_tokens - 3) as f64 / started.elapsed().as_secs_f64()
            ),
            _ => println!("\n{generated_tokens} tokens generated"),
        }
        Ok(())
    }
}

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[arg(long)]
    verbose_prompt: bool,
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long)]
    temperature: Option<f64>,
    #[arg(long)]
    top_p: Option<f64>,
    #[arg(long, default_value_t = 299792458)]
    seed: u64,
    #[arg(long, short = 'n', default_value_t = 500)]
    sample_len: usize,
    #[arg(long)]
    model_id: Option<String>,
    #[arg(long)]
    weight_file: Option<String>,
    #[arg(long)]
    tokenizer_file: Option<String>,
    #[arg(long, default_value_t = 1.0)]
    repeat_penalty: f32,
    #[arg(long, default_value_t = 64)]
    repeat_last_n: usize,

    #[arg(long, default_value_t = 4096)]
    max_context: usize,

    #[arg(long, value_parser = parse_dtype, default_value_t = DType::F16)]
    dtype: DType,
}

fn main() -> Result<(), ZyxError> {
    Tensor::set_implicit_casts(false);
    let args = Args::parse();
    let weight_file = args
        .weight_file
        .unwrap_or_else(|| "../models/llama-3.2-3b/Llama-3.2-3B-Instruct-f16.gguf".to_string());
    let tokenizer_file = args
        .tokenizer_file
        .unwrap_or_else(|| "tokenizer.json".to_string());
    let tokenizer = Tokenizer::from_file(&tokenizer_file).unwrap();

    let model = Llama::from_gguf(&weight_file).unwrap();

    let prompt = args.prompt.clone().unwrap_or_else(|| "Hello".to_string());
    let mut pipeline = TextGeneration::new(
        model,
        tokenizer,
        args.seed,
        args.temperature,
        args.top_p,
        args.repeat_penalty,
        args.repeat_last_n,
        args.verbose_prompt,
    );
    pipeline.run(&prompt, args.sample_len).unwrap();
    Ok(())
}
