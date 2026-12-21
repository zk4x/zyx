// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Qwen4-35B-A3B serving: CLI, tokenizer, sampling loop.

use std::io::Write;
use std::path::Path;
use clap::Parser;
use rand::distr::Distribution;
use rand::distr::weighted::WeightedIndex;
use rand::SeedableRng;
use tokenizers::Tokenizer;
use zyx::{DType, Tensor, ZyxError};
use zyx::FrozenTape;

use qwen4_35b_a3b::{Qwen4, Qwen4Block, FullAttentionBlock, Block, LayerTapeCache, ExpertMemoryManager};

#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    /// Path to the GGUF model file.
    model_path: String,
    
    /// Path to the tokenizer JSON file (optional).
    #[arg(long)]
    tokenizer_file: Option<String>,
    
    /// Prompt text or space-separated token IDs.
    #[arg(long, default_value = "1 2 3")]
    prompt: String,
    
    /// Number of tokens to sample.
    #[arg(long, default_value = "10")]
    sample_len: usize,
    
    /// Random seed.
    #[arg(long, default_value = "42")]
    seed: u64,
    
    /// Sampling temperature.
    #[arg(long, default_value = "0.8")]
    temperature: f64,
    
    /// Top-p (nucleus) sampling threshold.
    #[arg(long, default_value = "0.9")]
    top_p: f64,
    
    /// Top-k sampling limit.
    #[arg(long, default_value = "40")]
    top_k: usize,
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
            probs.truncate(probs.iter().take_while(|(_, p)| *p < self.top_p).count() + 1);
        }
        let weights: Vec<f64> = probs.iter().map(|(_, p)| *p).collect();
        let dist = WeightedIndex::new(&weights).expect("positive sampling weights");
        probs[dist.sample(&mut self.rng)].0 as u32
    }
}

fn main() -> Result<(), ZyxError> {
    let args = Args::parse();
    
    println!("Loading model from {}...", args.model_path);
    let mut model = Qwen4::from_gguf(Path::new(&args.model_path))?;
    println!("Model loaded with {} blocks", 40);
    
    // Load tokenizer if provided.
    let tokenizer = if let Some(ref tok_path) = args.tokenizer_file {
        println!("Loading tokenizer from {}...", tok_path);
        Some(Tokenizer::from_file(tok_path).map_err(|e| ZyxError::shape_error(format!("failed to load tokenizer: {e}").into()))?)
    } else {
        None
    };
    
    // Encode prompt.
    let input_ids: Vec<u32> = if let Some(ref tok) = tokenizer {
        tok.encode(args.prompt.clone(), true)
            .map_err(|e| ZyxError::shape_error(format!("failed to encode prompt: {e}").into()))?
            .get_ids()
            .to_vec()
    } else {
        // Parse as space-separated integers.
        args.prompt.split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect()
    };
    
    if input_ids.is_empty() {
        eprintln!("Error: empty input");
        std::process::exit(1);
    }
    
    println!("Input: {} tokens", input_ids.len());
    
    // Run inference.
    let mut generated = input_ids.clone();
    let start = std::time::Instant::now();
    
    for _i in 0..args.sample_len {
        let x = Tensor::from(generated.clone()).reshape([1, generated.len() as i64])?;
        let pos_vec: Vec<i64> = (0..generated.len() as i64).collect();
        let pos = Tensor::from(pos_vec).reshape([1, generated.len() as i64])?;
        let logits = model.forward(&x, &pos, generated.len() as i64)?;
        
        // Get logits for the last token.
        let logits_last = logits.squeeze([0]).squeeze([0]).cast(DType::F32).to_vec::<f32>()?;
        
        // Sample next token.
        let mut sampler = Sampler::new(args.seed, args.temperature, args.top_p, args.top_k);
        let next_token = sampler.sample(&logits_last);
        
        generated.push(next_token);
        
        // Print incrementally.
        if let Some(ref tok) = tokenizer {
            if let Ok(decoded) = tok.decode(&[next_token], true) {
                print!("{}", decoded);
                std::io::stdout().flush()?;
            }
        }
        
        // Check for EOS.
        if next_token == 151645 || next_token == 248044 {
            break;
        }
    }
    
    let elapsed = start.elapsed();
    let tokens_per_sec = (generated.len() - input_ids.len()) as f64 / elapsed.as_secs_f64();
    eprintln!("\nGenerated {} tokens in {:.2}s ({:.2} tok/s)", generated.len() - input_ids.len(), elapsed.as_secs_f64(), tokens_per_sec);
    
    Ok(())
}
