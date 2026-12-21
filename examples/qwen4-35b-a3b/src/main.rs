// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Qwen4-35B-A3B serving: CLI, tokenizer, sampling loop.

use clap::Parser;
use rand::distr::weighted::WeightedIndex;
use rand::distr::Distribution;
use rand::SeedableRng;
use std::io::Write;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;
use zyx::{DType, Tensor, ZyxError};

use qwen4_35b_a3b::Qwen4;

#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    /// Path to the prepared trunk GGUF.
    model_path: PathBuf,

    /// Path to the engram (PLE) shard GGUF. Defaults to the Unsloth shard 2 beside the trunk.
    #[arg(long)]
    engram_file: Option<PathBuf>,

    /// Path to the tokenizer JSON file (optional).
    #[arg(long)]
    tokenizer_file: Option<String>,

    /// Prompt text or space-separated token IDs.
    #[arg(long, default_value = "Hello")]
    prompt: String,

    /// Number of tokens to sample.
    #[arg(long, default_value = "32")]
    sample_len: usize,

    /// Random seed.
    #[arg(long, default_value = "42")]
    seed: u64,

    /// Sampling temperature; 0 is greedy.
    #[arg(long, default_value = "0.8")]
    temperature: f64,

    /// Top-p (nucleus) sampling threshold.
    #[arg(long, default_value = "0.9")]
    top_p: f64,

    /// Top-k sampling limit.
    #[arg(long, default_value = "40")]
    top_k: usize,

    /// Full-attention KV cache length.
    #[arg(long, default_value = "8192")]
    max_context: i64,

    /// Number of routed experts kept hot in VRAM.
    #[arg(long, default_value = "100")]
    hot_experts: usize,
}

struct Sampler {
    rng: rand::rngs::StdRng,
    temperature: f64,
    top_p: f64,
    top_k: usize,
}

impl Sampler {
    fn new(seed: u64, temperature: f64, top_p: f64, top_k: usize) -> Self {
        Self {
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            temperature,
            top_p,
            top_k,
        }
    }

    fn sample(&mut self, logits: &[f32]) -> u32 {
        let best = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .expect("logits is non-empty");
        if self.temperature <= 0.0 {
            return best;
        }
        let inv = 1.0 / self.temperature;
        let max = logits[best as usize] as f64;
        let mut probs: Vec<(usize, f64)> = logits
            .iter()
            .enumerate()
            .map(|(i, &x)| (i, ((x as f64 - max) * inv).exp()))
            .collect();
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        probs.truncate(self.top_k.min(probs.len()));
        let sum: f64 = probs.iter().map(|(_, p)| p).sum();
        for (_, p) in probs.iter_mut() {
            *p /= sum;
        }
        if self.top_p > 0.0 && self.top_p < 1.0 {
            let mut cum = 0.0;
            let mut keep = probs.len();
            for (i, (_, p)) in probs.iter().enumerate() {
                cum += *p;
                if cum >= self.top_p {
                    keep = i + 1;
                    break;
                }
            }
            probs.truncate(keep);
            let sum: f64 = probs.iter().map(|(_, p)| p).sum();
            for (_, p) in probs.iter_mut() {
                *p /= sum;
            }
        }
        let weights: Vec<f64> = probs.iter().map(|(_, p)| *p).collect();
        let dist = WeightedIndex::new(&weights).expect("positive sampling weights");
        probs[dist.sample(&mut self.rng)].0 as u32
    }
}

fn find_engram(model_path: &Path) -> Result<PathBuf, ZyxError> {
    let dir = model_path.parent().unwrap_or_else(|| Path::new("."));
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if name.contains("00002-of-00002") {
                    return Ok(path);
                }
            }
        }
    }
    Err(ZyxError::parse_error(
        format!(
            "no *00002-of-00002.gguf engram shard in {}; pass --engram-file",
            dir.display()
        )
        .into(),
    ))
}

fn main() -> Result<(), ZyxError> {
    let args = Args::parse();
    let engram_path = match &args.engram_file {
        Some(p) => p.clone(),
        None => find_engram(&args.model_path)?,
    };

    println!("Loading model from {}...", args.model_path.display());
    let mut model = Qwen4::from_gguf(
        &args.model_path,
        &engram_path,
        args.max_context,
        args.hot_experts,
    )?;
    println!(
        "Model loaded (engram {}, hot experts {})",
        engram_path.display(),
        args.hot_experts
    );

    let tokenizer = match &args.tokenizer_file {
        Some(tok_path) => {
            println!("Loading tokenizer from {tok_path}...");
            Some(Tokenizer::from_file(tok_path).map_err(|e| {
                ZyxError::shape_error(format!("failed to load tokenizer: {e}").into())
            })?)
        }
        None => None,
    };

    let input_ids: Vec<u32> = if let Some(ref tok) = tokenizer {
        tok.encode(args.prompt.clone(), true)
            .map_err(|e| ZyxError::shape_error(format!("failed to encode prompt: {e}").into()))?
            .get_ids()
            .to_vec()
    } else {
        args.prompt
            .split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect()
    };
    if input_ids.is_empty() {
        eprintln!("Error: empty input");
        std::process::exit(1);
    }
    println!("Input: {} tokens", input_ids.len());

    let mut sampler = Sampler::new(args.seed, args.temperature, args.top_p, args.top_k);
    let mut logits: Option<Tensor> = None;
    let start = std::time::Instant::now();
    for &token in &input_ids {
        eprintln!("[qwen4 main] prompt token {token}: forward_token start");
        logits = Some(model.forward_token(token)?);
        eprintln!("[qwen4 main] prompt token {token}: forward_token done");
    }
    let mut next = {
        let logits = logits.expect("non-empty prompt");
        eprintln!("[qwen4 main] logits to_vec start");
        let v = logits.squeeze([0]).cast(DType::F32).to_vec::<f32>()?;
        eprintln!("[qwen4 main] logits to_vec done; sample start");
        let n = sampler.sample(&v);
        eprintln!("[qwen4 main] sample done: {n}");
        n
    };

    let mut generated = 0usize;
    for _ in 0..args.sample_len {
        if let Some(ref tok) = tokenizer {
            if let Ok(decoded) = tok.decode(&[next], true) {
                print!("{decoded}");
                std::io::stdout().flush()?;
            }
        } else {
            print!("{next} ");
            std::io::stdout().flush()?;
        }
        generated += 1;
        if next == 248046 || next == 248044 {
            break;
        }
        if generated == args.sample_len {
            break;
        }
        eprintln!("[qwen4 main] decode token {next}: forward_token start");
        let out = model.forward_token(next)?;
        eprintln!("[qwen4 main] decode token {next}: forward_token done; to_vec start");
        let v = out.squeeze([0]).cast(DType::F32).to_vec::<f32>()?;
        eprintln!("[qwen4 main] decode token {next}: to_vec done; sample start");
        next = sampler.sample(&v);
        eprintln!("[qwen4 main] decode token {next}: sample done");
    }
    println!();

    let elapsed = start.elapsed();
    let (hits, misses) = model.cache_stats();
    eprintln!(
        "Generated {} tokens in {:.2}s ({:.2} tok/s), expert cache: {} hits / {} misses",
        generated,
        elapsed.as_secs_f64(),
        generated as f64 / elapsed.as_secs_f64(),
        hits,
        misses
    );
    Ok(())
}
