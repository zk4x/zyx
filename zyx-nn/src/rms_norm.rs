// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

use zyx::{DType, Tensor, ZyxError};
use zyx_derive::Module;

/// RMS norm layer
#[derive(Debug, Clone, Module)]
#[cfg_attr(feature = "py", pyo3::pyclass(from_py_object))]
pub struct RMSNorm {
    /// weight
    pub weight: Tensor,
    /// small value to avoid division by zero
    #[gguf("attention.layer_norm_rms_epsilon", default = 1e-6)]
    pub eps: f64,
}

impl RMSNorm {
    /// Initialize RMSNorm layer
    pub fn new(dim: i64, dtype: DType) -> RMSNorm {
        RMSNorm { weight: Tensor::ones([dim], dtype), eps: 1e-6 }
    }

    /// RMSNorm forward function
    pub fn forward(&self, x: impl Into<Tensor>) -> Result<Tensor, ZyxError> {
        let x = x.into();
        let dtype = x.dtype();
        let x_normed = &x * ((&x * &x).mean_keepdim([-1])? + Tensor::from(self.eps).cast(dtype)).rsqrt();
        let x_normed = x_normed * &self.weight;
        x_normed.contiguous()
    }
}
