// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

use zyx::{DType, Module, Tape, Tensor, ZyxError};
use zyx_nn::{Linear, Module};
use zyx_optim::SGD;

#[derive(Module)]
struct TinyNet {
    l0: Linear,
    l1: Linear,
}

impl TinyNet {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.l0.forward(x).unwrap().relu();
        self.l1.forward(x).unwrap()
    }
}

fn main() -> Result<(), ZyxError> {
    let mut net = TinyNet {
        l0: Linear::new(3, 1024, true, DType::F16)?,
        l1: Linear::new(1024, 2, true, DType::F16)?,
    };

    let mut optim = SGD {
        learning_rate: 0.01,
        momentum: 0.9,
        nesterov: true,
        ..Default::default()
    };

    let x = Tensor::from([2, 3, 1]).cast(DType::F16);
    let target = Tensor::from([5, 7]).cast(DType::F16);

    for _ in 0..100 {
        let tape = Tape::new(&net)?;
        tape.extend(optim.iter())?;
        let y = net.forward(&x);
        let loss = y.mse_loss(&target)?;
        let grads = tape.gradient(&loss, &net);
        optim.update(&mut net, grads);

        // The optimizer update replaced the parameters with graph tensors of
        // this tape; without `realize` their values are never computed and
        // the dropped tape leaves them as unusable tombstones.
        tape.realize(net.iter().chain(optim.iter()).chain([&loss]))?;
    }

    Ok(())
}
