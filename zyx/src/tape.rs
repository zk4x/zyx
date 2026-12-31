// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0
//! Tape-scoped lazy graph for autograd and optimization.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::{DType, Map, RT, Tensor, ZyxError, dtype::Constant, graph::GraphId, kernel::{Op, OpId}, slab::SlabId};

/// Tape-scoped lazy graph.
#[cfg_attr(feature = "py", pyo3::pyclass)]
pub struct Tape {
    graph_id: GraphId,
}

impl Tape {
    /// Create a tape scope, promoting the given tensors to graph mode.
    pub fn new<'a>(params: impl IntoIterator<Item = &'a Tensor>) -> Result<Tape, ZyxError> {
        let mut rt = RT.lock();
        let graph_id = rt.new_graph_tape();
        for p in params {
            rt.attach_to_graph(p.id, graph_id)?;
        }
        Ok(Tape { graph_id })
    }

    /// Create a tape scope without promoting any tensors yet.
    pub fn empty() -> Tape {
        Self::new(std::iter::empty()).unwrap()
    }

    /// Promote a tensor into the tape's graph scope.
    pub fn add(&self, tensor: &Tensor) -> Result<(), ZyxError> {
        let mut rt = RT.lock();
        rt.attach_to_graph(tensor.id, self.graph_id)?;
        Ok(())
    }

    /// Promote multiple tensors into the tape's graph scope at once.
    pub fn extend<'a>(&self, params: impl IntoIterator<Item = &'a Tensor>) -> Result<(), ZyxError> {
        let mut rt = RT.lock();
        for p in params {
            rt.attach_to_graph(p.id, self.graph_id)?;
        }
        Ok(())
    }
}

impl Tape {
    /// Returns gradients of target derived w.r.t. sources.
    #[must_use]
    pub fn gradient<'a>(&self, target: &Tensor, sources: impl IntoIterator<Item = &'a Tensor>) -> Vec<Tensor> {
        let sources: Vec<OpId> = sources.into_iter().map(Tensor::id).collect();
        let mut rt = RT.lock();
        let grads: Map<OpId, OpId> = rt.gradient(target.id(), sources.iter().copied().collect(), self.graph_id);
        sources
            .into_iter()
            .map(|x: OpId| {
                let id = match grads.get(&x) {
                    Some(&id) => id,
                    None => {
                        let shape = rt.resolve_shape(x);
                        let dtype = rt.dtype(x);
                        let ids: Vec<OpId> = shape.iter().map(|&d| rt.new_constant_tensor(Constant::idx(d))).collect();
                        let stid = if ids.is_empty() {
                            OpId::NULL
                        } else {
                            let s = rt.stack(&ids).unwrap();
                            for id in &ids {
                                rt.release(*id);
                            }
                            s
                        };
                        rt.new_full(stid, dtype.zero_constant())
                    }
                };
                Tensor { id }
            })
            .collect()
    }

    /// Materialize the given graph tensors by compiling and executing the
    /// subgraph they depend on, then release the tape scope.
    pub fn realize<'a>(self, tensors: impl IntoIterator<Item = &'a Tensor>) -> Result<(), ZyxError> {
        let mut rt = RT.lock();
        let graph_id = self.graph_id;
        let tids: Vec<OpId> = tensors.into_iter().map(|t| t.id).collect();
        rt.realize(&tids)?;
        rt.finish_tape(graph_id);
        std::mem::forget(self);
        Ok(())
    }

    /// Create a frozen tape (fixed control flow, minimum overhead).
    pub fn freeze<'a>(
        self,
        inputs: impl IntoIterator<Item = &'a Tensor>,
        outputs: impl IntoIterator<Item = &'a Tensor>,
    ) -> Result<FrozenTape, ZyxError> {
        let mut rt = RT.lock();
        let graph_id = self.graph_id;
        let input_list: Vec<&Tensor> = inputs.into_iter().collect();

        let input_classes: Vec<Vec<OpId>> = input_list
            .iter()
            .map(|t| {
                let (op, graph) = match &rt.ops[t.id].op {
                    Op::Tensor { op, graph } => (*op, *graph),
                    other => panic!("tensor handle {} is not an Op::Tensor cell: {other:?}", t.id),
                };
                if graph == graph_id {
                    let mut base = op;
                    while let crate::kernel::Op::After { x, .. } = &rt.ops[base].op {
                        base = *x;
                    }
                    vec![if rt.graphs[graph_id].inputs.contains_key(&base) {
                        base
                    } else {
                        op
                    }]
                } else if graph.is_null() && !matches!(rt.ops[op].op, crate::kernel::Op::Placement { .. }) {
                    rt.graphs[graph_id]
                        .inputs
                        .iter()
                        .filter(|(_, l)| matches!(l, crate::graph::Leaf::Symbolic(o) if *o == op))
                        .map(|(&c, _)| c)
                        .collect()
                } else {
                    panic!("freeze input tid {} is not a tape tensor", t.id)
                }
            })
            .collect();
        let outputs: Vec<(OpId, Vec<OpId>, DType)> = outputs
            .into_iter()
            .map(|t| {
                let (class_id, graph) = match &rt.ops[t.id].op {
                    Op::Tensor { op, graph } => (*op, *graph),
                    other => panic!("tensor handle {} is not an Op::Tensor cell: {other:?}", t.id),
                };
                if graph != graph_id {
                    panic!("non-graph tensor in freeze: tid {}", t.id);
                }
                let dims = rt.class_shape(class_id);
                let dtype = rt.dtype(t.id);
                (class_id, dims, dtype)
            })
            .collect();

        let output_set: BTreeSet<OpId> = outputs.iter().map(|x| x.0).collect();
        let cache_key = rt.compiler.plan_cache_key(&rt, graph_id, &output_set);
        if !rt.compiler.plan_cache.contains_key(&cache_key) {
            let plan = rt.compile_graph(graph_id, &output_set)?;
            rt.compiler.plan_cache.insert(cache_key, plan);
        }
        // Keep the graph alive for replay via its compiled plan; the tape
        // scope ends here, leaving graph rows dead so stale use panics.
        rt.finish_tape(graph_id);
        std::mem::forget(self);
        Ok(FrozenTape { cache_key, input_classes, outputs })
    }
}

impl Drop for Tape {
    fn drop(&mut self) {
        let mut rt = RT.lock();
        rt.finish_tape(self.graph_id);
    }
}

/// Frozen tape for minimal overhead replay.
#[cfg_attr(feature = "py", pyo3::pyclass)]
pub struct FrozenTape {
    cache_key: u64,
    input_classes: Vec<Vec<OpId>>,
    outputs: Vec<(OpId, Vec<OpId>, DType)>,
}

impl FrozenTape {
    /// Replay the frozen computation with fresh inputs.
    pub fn replay<'a>(&self, inputs: impl IntoIterator<Item = &'a Tensor>) -> Result<Vec<Tensor>, ZyxError> {
        let mut rt = RT.lock();
        let mut overrides: Map<OpId, crate::graph::Leaf> = Map::default();
        for (i, t) in inputs.into_iter().enumerate() {
            if let Some(classes) = self.input_classes.get(i) {
                for &cid in classes {
                    if let Some(buf) = {
                        let this = &rt;
                        let x = t.id;
                        this.leaf_placement(x).map(|pid| this.placement_data(pid))
                    } {
                        overrides.insert(cid, crate::graph::Leaf::Data(buf));
                    } else if rt.resolve_symbolic(t.id).is_some() {
                        let op = match &rt.ops[t.id].op {
                            Op::Tensor { op, graph } => (*op, *graph),
                            other => panic!("tensor handle {} is not an Op::Tensor cell: {other:?}", t.id),
                        }
                        .0;
                        overrides.insert(cid, crate::graph::Leaf::Symbolic(op));
                    } else {
                        rt.realize(&[t.id])?;
                        let buf = {
                            let this = &rt;
                            let x = t.id;
                            this.leaf_placement(x).map(|pid| this.placement_data(pid))
                        }
                        .expect("replay input neither buffer nor symbolic");
                        overrides.insert(cid, crate::graph::Leaf::Data(buf));
                    }
                }
            }
        }
        {
            let plan = rt.compiler.plan_cache.get(&self.cache_key).expect("frozen plan missing from cache");
            // Data defaults are already in the plan's base placement table;
            // only symbolic bindings are needed for output-shape export.
            for (&cid, leaf) in &plan.inputs {
                if matches!(leaf, crate::graph::Leaf::Symbolic(_)) {
                    overrides.entry(cid).or_insert_with(|| leaf.clone());
                }
            }
        }
        let out = {
            let plan = rt.compiler.plan_cache.get(&self.cache_key).expect("frozen plan missing from cache");
            plan.replay(&rt, &overrides)?
        };
        let effective_inputs = &overrides;
        let mut res = Vec::with_capacity(self.outputs.len());
        for (cid, dims, dtype) in &self.outputs {
            let buf = Arc::clone(out.get(cid).expect("frozen output missing from replay result"));
            let dims: Vec<OpId> = dims.iter().map(|&d| rt.export_symbolic_op(effective_inputs, d)).collect();
            let shape = rt.shape_class_global(dims);
            let tid = rt.new_eager_tensor_from_parts(shape, *dtype, buf);
            res.push(Tensor { id: tid });
        }
        Ok(res)
    }
}
