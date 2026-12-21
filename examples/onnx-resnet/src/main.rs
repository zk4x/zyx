// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! ResNet-50 ImageNet classification through `zyx-onnx`.
//!
//! `prepare.py` writes ten real ImageNet images (already resized, cropped and
//! normalised exactly as torchvision does) plus the ONNX Runtime logits for
//! each one into `examples/data/onnx-resnet.safetensors`. This binary replays
//! the same graph in zyx and checks that every image gets the same top-1 class
//! as ONNX Runtime, then times one inference step against the ORT numbers
//! `prepare.py` measured.

use std::collections::HashMap;
use std::time::Instant;
use zyx::{Dev, Tensor, ZyxError};
use zyx_onnx::OnnxModel;

const N_INPUTS: usize = 10;
const WARMUP: usize = 5;
const ITERS: usize = 50;

/// Device for the timed run: `ZYX_DEV` when set, otherwise the first
/// available non-CPU device.
fn device() -> Dev {
    if let Ok(s) = std::env::var("ZYX_DEV") {
        return s.parse().unwrap_or_else(|e| panic!("ZYX_DEV: {e}"));
    }
    Dev::all()
        .into_iter()
        .find(|d| !matches!(d, Dev::C | Dev::Host))
        .unwrap_or(Dev::C)
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 0 {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    } else {
        values[n / 2]
    }
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

fn main() -> Result<(), ZyxError> {
    let dir = env!("CARGO_MANIFEST_DIR");
    let model_path = format!("{dir}/../models/resnet50-v2-7.onnx");
    let data_path = format!("{dir}/../data/onnx-resnet.safetensors");
    let timings_path = format!("{dir}/../data/onnx-resnet-ort.txt");

    let model = OnnxModel::from_file(&model_path)?;
    let data: HashMap<String, Tensor> = Tensor::load(&data_path)?;
    let dev = device();
    println!("model:   {model_path}");
    println!("device:  {dev:?}");
    println!("inputs:  {}", model.input_names().join(", "));

    let input_name = model.input_names()[0].clone();
    let output_name = model.output_names()[0].clone();

    // Compare the top-1 class of every input against ONNX Runtime.
    let mut matches = 0;
    let mut worst = 0.0f64;
    for i in 0..N_INPUTS {
        let x = data[&format!("input_{i}")].clone().to(dev)?;
        let mut inputs = HashMap::new();
        inputs.insert(input_name.clone(), x);
        let outs = model.run(inputs)?;
        let got: Vec<f32> = outs[&output_name].clone().try_into()?;
        let reference: Vec<f32> = data[&format!("ref_{i}")].clone().try_into()?;
        let got_class = argmax(&got);
        let want_class = argmax(&reference);
        let max_diff = got
            .iter()
            .zip(reference.iter())
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs() as f64));
        worst = worst.max(max_diff);
        if got_class == want_class {
            matches += 1;
        }
        println!(
            "input {i:2}: zyx top-1 {got_class:4}  ort top-1 {want_class:4}  max|diff| {max_diff:.3e}  {}",
            if got_class == want_class { "ok" } else { "MISMATCH" }
        );
    }
    println!("top-1 agreement: {matches}/{N_INPUTS} (max logit diff {worst:.3e})");

    // One inference step, model already built and warmed up.
    let timed = data["input_0"].clone().to(dev)?;
    for _ in 0..WARMUP {
        let mut inputs = HashMap::new();
        inputs.insert(input_name.clone(), timed.clone());
        let outs = model.run(inputs)?;
        let _: Vec<f32> = outs[&output_name].clone().try_into()?;
    }
    let mut step_ms = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let mut inputs = HashMap::new();
        inputs.insert(input_name.clone(), timed.clone());
        let start = Instant::now();
        let outs = model.run(inputs)?;
        let _: Vec<f32> = outs[&output_name].clone().try_into()?;
        step_ms.push(start.elapsed().as_secs_f64() * 1e3);
    }

    let zyx_median = median(&mut step_ms.clone());
    let zyx_min = step_ms.iter().copied().fold(f64::INFINITY, f64::min);
    println!("\nzyx {dev:?} one inference step: median {zyx_median:.3} ms, min {zyx_min:.3} ms");

    if let Ok(text) = std::fs::read_to_string(&timings_path) {
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let (Some(kind), Some(provider), Some(_median_label), Some(ort_median)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let Ok(ort_median) = ort_median.parse::<f64>() else {
                continue;
            };
            println!(
                "ORT {provider} one inference step: median {ort_median:.3} ms  ({kind}-measured)  zyx/ort {:.2}x",
                zyx_median / ort_median
            );
        }
    } else {
        println!("no ONNX Runtime timings at {timings_path}; run prepare.py first");
    }

    if matches != N_INPUTS {
        return Err(ZyxError::ParseError(
            format!(
                "zyx and ONNX Runtime disagree on {}/{N_INPUTS} inputs",
                N_INPUTS - matches
            )
            .into(),
        ));
    }
    Ok(())
}
