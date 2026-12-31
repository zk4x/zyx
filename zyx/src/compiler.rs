// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0
//! Plan compilation, kernel autotuning, and the compiled-program cache.

use std::collections::BTreeSet;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::Arc;

use crate::{
    DType, Map, Set, ZyxError,
    backend::{Cmd, CmdQueue, Dev, DeviceProgramId, LaunchArg, Placement, Plan, Pool, ProgramId, Shard},
    graph::{GraphId, JitKernelId, Kernelizer, Leaf},
    kernel::{Kernel, Op, OpId, ParamKind},
    runtime::Runtime,
    shape::Dim,
    slab::SlabId,
};

/// Identifier of an interned kernel in the compiler's compilation cache.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Eq, Ord, Hash)]
pub struct KernelId(u16);

impl From<usize> for KernelId {
    fn from(value: usize) -> Self {
        KernelId(value as u16)
    }
}
impl From<KernelId> for usize {
    fn from(value: KernelId) -> usize {
        value.0 as usize
    }
}
impl SlabId for KernelId {
    const ZERO: Self = Self(0);
    const NULL: Self = Self(u16::MAX);
    fn inc(&mut self) {
        self.0 += 1;
    }
}

/// Owns compiled-program bookkeeping, tuning results, and scheduled plans.
pub(crate) struct Compiler {
    kernel_map: Map<Kernel, KernelId>,
    programs: Map<KernelId, DeviceProgramId>,
    timings: Map<ProgramId, u64>,
    pub(crate) plan_cache: Map<u64, Plan>,
}

impl Compiler {
    pub(crate) const fn new() -> Self {
        Compiler {
            kernel_map: Map::with_hasher(BuildHasherDefault::new()),
            programs: Map::with_hasher(BuildHasherDefault::new()),
            timings: Map::with_hasher(BuildHasherDefault::new()),
            plan_cache: Map::with_hasher(BuildHasherDefault::new()),
        }
    }

    fn class_numel(rt: &Runtime, gid: GraphId, class: OpId) -> Dim {
        let mut len: Dim = 1;
        for d in rt.class_shape(class) {
            let v = rt
                .resolve_symbolic_class(gid, d)
                .unwrap_or_else(|| panic!("buffer dim {d:?} does not resolve"))
                .as_dim()
                .unwrap_or_else(|| panic!("buffer dim {d:?} is not an integer"));
            len = len.checked_mul(v).unwrap();
        }
        len
    }

    pub(crate) fn plan_cache_key(&self, rt: &Runtime, gid: GraphId, outputs: &BTreeSet<OpId>) -> u64 {
        let graph = &rt.graphs[gid];
        let mut h = std::collections::hash_map::DefaultHasher::new();
        gid.hash(&mut h);
        for &o in outputs {
            o.hash(&mut h);
        }
        for (&cid, leaf) in &graph.inputs {
            cid.hash(&mut h);
            match leaf {
                Leaf::Data(buf) => buf.shards.hash(&mut h),
                Leaf::Symbolic(op) => op.hash(&mut h),
            }
        }
        for &cid in graph.ops.iter().chain(outputs.iter().filter(|o| !graph.ops.contains(*o))) {
            cid.hash(&mut h);
            for nid in rt.class_nodes(cid) {
                if matches!(rt.ops[nid].op, Op::Program { .. }) {
                    continue;
                }
                rt.ops[nid].op.hash(&mut h);
            }
        }
        h.finish()
    }

    pub(crate) fn compile_graph(&mut self, rt: &mut Runtime, gid: GraphId, output_set: &BTreeSet<OpId>) -> Result<Plan, ZyxError> {
        debug_assert!(rt.graphs.contains_id(gid));

        if crate::debug_mask().egraph() {
            rt.debug();
        }

        let mut kz = Kernelizer::new(rt, gid);
        kz.lower_custom_kernels();
        let graph_ops = kz.graphs[gid].ops.clone();

        let mut pool_kernel_outputs: Map<Pool, Set<OpId>> = Map::default();
        let mut memory_outputs: Set<OpId> = Set::default();
        for &cid in &graph_ops {
            if kz.ops[cid].class_of != cid {
                continue;
            }
            for nid in kz.graph_class_nodes(gid, cid) {
                match &kz.ops[nid].op {
                    Op::Program { info, inputs, .. } => {
                        pool_kernel_outputs.entry(info.0.dev.pool()).or_default().insert(cid);
                        if !inputs.is_null()
                            && let Op::Stack { ops } = &kz.ops[*inputs].op
                        {
                            for &p in ops {
                                if kz.graph_class_nodes(gid, p).any(|n| matches!(&kz.ops[n].op, Op::ToDevice { .. })) {
                                    memory_outputs.insert(p);
                                }
                            }
                        }
                    }
                    Op::ToDevice { .. } => {
                        memory_outputs.insert(cid);
                    }
                    _ => {}
                }
            }
        }
        let mut all_kernel_outputs: Set<OpId> = pool_kernel_outputs.values().flatten().copied().collect();
        all_kernel_outputs.extend(memory_outputs.iter().copied());
        kz.fill_gaps(&all_kernel_outputs, output_set);
        for active_outputs in pool_kernel_outputs.values() {
            let mut active = active_outputs.clone();
            active.extend(memory_outputs.iter().copied());
            kz.fill_gaps(&active, output_set);
        }
        kz.fuse_softmax();
        kz.fuse_attention();
        kz.fuse_rmsnorm();
        kz.fuse_quantize();

        let kids: Vec<JitKernelId> = kz.jit_kernels.iter().map(|(kid, _)| kid).collect();
        for kid in kids.iter().copied() {
            let ek = &kz.jit_kernels[kid];
            let mut keys = Vec::new();
            let mut li = 0usize;
            for op in ek.kernel.ops_in_order() {
                if let Op::Param { kind, .. } = op {
                    match kind {
                        ParamKind::Variable => li += 1,
                        ParamKind::Global => {
                            keys.push(ek.loads[li]);
                            li += 1;
                        }
                        ParamKind::GlobalMut => {}
                    }
                }
            }
            let ek = &mut kz.jit_kernels[kid];
            ek.kernel.dedup_params(&mut ek.loads, &keys);
        }
        let kernel_count = kids.len() as u64;
        let device_ids = Dev::all();
        let mut progress_bar = crate::progress::ProgressBar::new(kernel_count * device_ids.len() as u64);
        for kid in kids {
            let ek = kz.jit_kernels[kid].clone();
            let output_classes: Vec<OpId> = if ek.stores.is_empty() {
                ek.outputs.clone()
            } else {
                ek.stores.clone()
            };
            if output_classes.is_empty() {
                continue;
            }
            let mut arg_template: Vec<LaunchArg> = Vec::new();
            let mut ro_specs: Vec<(DType, Dim, OpId)> = Vec::new();
            let mut mut_specs: Vec<(DType, Dim, OpId)> = Vec::new();
            let mut li = 0usize;
            let mut si = 0usize;
            for op in ek.kernel.ops_in_order() {
                match op {
                    Op::Param { kind: ParamKind::Variable, .. } => {
                        let v = kz
                            .resolve_symbolic_class(kz.graph_id, ek.loads[li])
                            .unwrap_or_else(|| panic!("variable load {:?} does not resolve", ek.loads[li]));
                        li += 1;
                        arg_template.push(LaunchArg::Variable(v));
                    }
                    Op::Param { kind: ParamKind::Global, dtype, .. } => {
                        let cid = ek.loads[li];
                        let len = Self::class_numel(&kz, kz.graph_id, cid);
                        li += 1;
                        ro_specs.push((*dtype, len, cid));
                    }
                    Op::Param { kind: ParamKind::GlobalMut, dtype, .. } => {
                        let cid = ek.stores[si];
                        let len = Self::class_numel(&kz, kz.graph_id, cid);
                        si += 1;
                        mut_specs.push((*dtype, len, cid));
                    }
                    _ => {}
                }
            }
            let required_caps = ek.kernel.required_capabilities();
            let mut tuned = false;
            for &dev_id in &device_ids {
                let Ok(info) = dev_id.info() else { continue };
                if !required_caps.iter().all(|(dt, caps)| info.supports_dtype(*dt).contains(*caps)) {
                    continue;
                }
                let mut kernel = ek.kernel.clone();
                kernel.dev = dev_id;
                kernel.dev_info = Some(info);
                progress_bar.inc(1, &format!("autotune {} on dev={dev_id:?}", kernel.name()));
                let pool_id = dev_id.pool();
                let bytes_alloc = |dtype: DType, len: Dim, cid: OpId| -> Dim {
                    if pool_id.is_tt_layout() {
                        let shape = kz.class_shape(cid);
                        let mut dims: Vec<Dim> = Vec::with_capacity(shape.len());
                        for &d in &shape {
                            let v =
                                kz.resolve_symbolic_class(kz.graph_id, d).expect("tt param buffer: dim class does not resolve");
                            dims.push(v.as_dim().expect("tt param buffer: dim is not a length"));
                        }
                        let (rows, cols) = match dims.as_slice() {
                            [.., r, c] => (*r, *c),
                            [c] => (*c, 1),
                            [] => (1, 1),
                        };
                        let outer: Dim = if dims.len() >= 2 {
                            dims[..dims.len() - 2].iter().product()
                        } else {
                            1
                        };
                        let pr = ((rows + 31) / 32) * 32;
                        let pc = ((cols + 31) / 32) * 32;
                        let el = Dim::from(dtype.bit_size() / 8);
                        (outer * pr * pc) / 1024 * 1024 * el
                    } else {
                        (dtype.bit_size() as Dim * (len + 1)) / 8
                    }
                };
                let mut full_args: Vec<LaunchArg> = Vec::with_capacity(arg_template.len() + ro_specs.len());
                let mut mut_bytes: Vec<Dim> = Vec::with_capacity(mut_specs.len());
                let mut fresh: Vec<Arc<Placement>> = Vec::new();
                let mut fits = true;
                let mut vi = 0usize;
                let mut ri = 0usize;
                let mut mi = 0usize;
                for op in kernel.ops_in_order() {
                    if let Op::Param { kind, dtype, .. } = op {
                        match kind {
                            ParamKind::Variable => {
                                full_args.push(arg_template[vi].clone());
                                vi += 1;
                            }
                            ParamKind::Global => {
                                let (_dt, len, cid) = ro_specs[ri];
                                ri += 1;
                                let bytes = bytes_alloc(*dtype, len, cid);
                                let needed = if pool_id == Pool::Host { bytes * 2 } else { bytes };
                                if pool_id.free_bytes() < needed || (pool_id != Pool::Host && Pool::Host.free_bytes() < bytes) {
                                    fits = false;
                                    break;
                                }
                                // Pre-fill timing inputs with dtype ONE, like
                                // eager inputs; uninitialised data can make a
                                // data-dependent index kernel read out of bounds.
                                let elem = dtype.one_constant().to_le_bytes();
                                let fill_bytes = bytes as usize;
                                let host_chunk = Pool::Host.allocate(fill_bytes as Dim)?;
                                {
                                    let dst = Pool::Host.buffer_ptr_mut(host_chunk);
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(elem.as_ptr(), dst, elem.len());
                                        let mut filled = elem.len();
                                        while filled < fill_bytes {
                                            let chunk = filled.min(fill_bytes - filled);
                                            std::ptr::copy_nonoverlapping(dst, dst.add(filled), chunk);
                                            filled += chunk;
                                        }
                                    }
                                }
                                let host_placed = Arc::new(Placement {
                                    shards: vec![Shard { pool: Pool::Host, chunk: host_chunk, offset: 0, len: fill_bytes }],
                                });
                                let placed = if pool_id == Pool::Host {
                                    let placed = host_placed;
                                    fresh.push(Arc::clone(&placed));
                                    placed
                                } else {
                                    let chunk = pool_id.allocate(bytes)?;
                                    let placed = Arc::new(Placement {
                                        shards: vec![Shard { pool: pool_id, chunk, offset: 0, len: fill_bytes }],
                                    });
                                    crate::backend::copy_to_placement(&host_placed, &placed, bytes)?;
                                    fresh.push(Arc::clone(&placed));
                                    placed
                                };
                                let [shard] = &placed.shards[..] else { unreachable!() };
                                full_args.push(LaunchArg::Buffer {
                                    chunk: shard.chunk,
                                    offset: shard.offset,
                                    len: shard.len,
                                });
                            }
                            ParamKind::GlobalMut => {
                                let (_dt, len, cid) = mut_specs[mi];
                                mi += 1;
                                mut_bytes.push(bytes_alloc(*dtype, len, cid));
                            }
                        }
                    }
                }
                if !fits {
                    continue;
                }
                let mut needed_mut: Dim = 0;
                for &bytes in &mut_bytes {
                    needed_mut += bytes;
                }
                if pool_id.free_bytes() < needed_mut {
                    continue;
                }
                let (dev_prog, timing) = self.get_or_autotune(kernel, &full_args, &mut_bytes)?;
                drop(fresh);
                let prog = ProgramId { dev: dev_id, program_id: dev_prog };
                let inputs = if ek.loads.is_empty() {
                    OpId::NULL
                } else {
                    kz.push_op(Op::Stack { ops: ek.loads.clone().into_boxed_slice() })
                };
                let outputs = if ek.stores.is_empty() {
                    OpId::NULL
                } else {
                    kz.push_op(Op::Stack { ops: ek.stores.clone().into_boxed_slice() })
                };
                for &class_of in &output_classes {
                    kz.mint_node(gid, Op::Program { inputs, outputs, info: Box::new((prog, timing)) }, class_of);
                }
                tuned = true;
            }
            if !tuned {
                return Err(ZyxError::AllocationError(
                    format!("autotune: no device has enough memory for kernel {}", ek.kernel.name()).into(),
                ));
            }
        }
        kz.verify(gid);

        let mut leaf_buffers: Map<OpId, Arc<Placement>> = Map::default();
        let mut leaf_pools: Map<OpId, Pool> = Map::default();
        for (&cid, leaf) in &kz.graphs[gid].inputs {
            if let Leaf::Data(buf) = leaf {
                let [shard] = &buf.shards[..] else { todo!("multi-shard leaf") };
                leaf_pools.insert(cid, shard.pool);
                leaf_buffers.insert(cid, Arc::clone(buf));
            }
        }
        let relevant_classes: Set<OpId> = graph_ops.iter().chain(output_set.iter()).copied().collect();
        let mut transfer_classes: Set<OpId> = kz.graphs[gid].inputs.keys().copied().collect();
        for &cid in &relevant_classes {
            for nid in kz.graph_class_nodes(gid, cid) {
                match &kz.ops[nid].op {
                    Op::Program { inputs, outputs, .. } => {
                        for &stack in [inputs, outputs].iter() {
                            if !stack.is_null()
                                && let Op::Stack { ops } = &kz.ops[*stack].op
                            {
                                transfer_classes.extend(ops.iter().copied());
                            }
                        }
                    }
                    Op::ToDevice { x, .. } => {
                        transfer_classes.insert(*x);
                        transfer_classes.insert(kz.ops[nid].class_of);
                    }
                    _ => {}
                }
            }
        }
        let mut class_bytes: Map<OpId, Dim> = Map::default();
        for cid in transfer_classes {
            let dtype = kz.class_dtype(cid);
            let elems = Self::class_numel(&kz, gid, cid);
            class_bytes.insert(cid, (elems * dtype.bit_size() as Dim + 7) / 8);
        }

        let nodes = kz.extract(gid, output_set, &leaf_pools, &class_bytes);
        let nodes = kz.add_memory_ops(&leaf_buffers, &nodes, &class_bytes);

        if crate::debug_mask().egraph() {
            let mut kernels = 0usize;
            let mut transfers = 0usize;
            for &nid in &nodes {
                match &kz.ops[nid].op {
                    Op::Program { .. } => kernels += 1,
                    Op::ToDevice { .. } => transfers += 1,
                    _ => {}
                }
            }
            let line = "─".repeat(60);
            println!("\n{line}");
            println!("  Picked Nodes: {kernels} kernels launched, {transfers} ToDevice");
            println!("{line}");
            for &nid in &nodes {
                match &kz.ops[nid].op {
                    Op::Program { inputs, outputs, info } => {
                        let (prog, time) = &**info;
                        println!("  Kernel {nid:?}: dev={:?} time={time} inputs={inputs:?} outputs={outputs:?}", prog.dev);
                    }
                    Op::ToDevice { x, device, time } => {
                        println!("  ToDevice {nid:?}: x={x:?} dev={device:?} time={time}");
                    }
                    other => println!("  Other {nid:?}: {other:?}"),
                }
            }
            println!("{line}\n");
        }

        let mut aliases: Vec<(OpId, OpId, DType, Vec<OpId>)> = Vec::new();
        for &cid in &relevant_classes {
            for nid in kz.graph_class_nodes(gid, cid) {
                if let Op::After { x, .. } = &kz.ops[nid].op
                    && (output_set.contains(&kz.ops[nid].class_of) || graph_ops.contains(&kz.ops[nid].class_of))
                {
                    let base = kz.base_leaf(*x);
                    aliases.push((nid, base, kz.class_dtype(nid), kz.class_shape(nid)));
                }
            }
        }

        let mut store_pool: Map<OpId, Pool> = Map::default();
        for &nid in &nodes {
            if let Op::Program { outputs, ref info, .. } = kz.ops[nid].op
                && !outputs.is_null()
                && let Op::Stack { ops } = &kz.ops[outputs].op
            {
                for &oc in ops {
                    store_pool.insert(oc, info.0.dev.pool());
                }
            }
        }
        let mut queue = CmdQueue::new();
        let mut leaf_copy: Map<OpId, OpId> = Map::default();
        for &(class, to, ref dtype, ref dims) in &aliases {
            match store_pool.get(&class) {
                Some(pool) if leaf_pools.get(&to).copied().is_some_and(|p| p != *pool) => {
                    let owner = *leaf_copy.entry(to).or_insert_with(|| {
                        queue.push(Cmd::Copy { src: to, dst: class, dst_pool: *pool, dst_dtype: *dtype, dst_dims: dims.clone() });
                        class
                    });
                    if owner != class {
                        queue.push(Cmd::Alias { class, to: owner });
                    }
                }
                _ => queue.push(Cmd::Alias { class, to }),
            }
        }
        let mut emitted: Set<OpId> = Set::default();
        for &nid in &nodes {
            match kz.ops[nid].op.clone() {
                Op::Program { inputs, outputs, ref info, .. } => {
                    let inputs: Vec<OpId> = if inputs.is_null() {
                        Vec::new()
                    } else {
                        let Op::Stack { ops } = kz.ops[inputs].op.clone() else {
                            unreachable!()
                        };
                        ops.into_vec()
                    };
                    let outputs: Vec<OpId> = if outputs.is_null() {
                        Vec::new()
                    } else {
                        let Op::Stack { ops } = kz.ops[outputs].op.clone() else {
                            unreachable!()
                        };
                        ops.into_vec()
                    };
                    let mut args: Vec<OpId> = inputs;
                    let mut specs = Vec::new();
                    for &oc in outputs.iter() {
                        args.push(oc);
                        if emitted.insert(oc) {
                            specs.push((oc, kz.class_dtype(oc), kz.class_shape(oc)));
                        }
                    }
                    queue.push(Cmd::Launch { program: info.0, args, outputs: specs });
                }
                Op::ToDevice { x, device, .. } => {
                    let pool = device.pool();
                    let class_of = kz.ops[nid].class_of;
                    let dtype = kz.class_dtype(class_of);
                    let dims = kz.class_shape(class_of);
                    queue.push(Cmd::Copy { src: x, dst: class_of, dst_pool: pool, dst_dtype: dtype, dst_dims: dims });
                }
                _ => unreachable!(),
            }
        }
        let outputs_set: Set<OpId> = output_set.iter().copied().collect();
        let mut schedule_outputs = outputs_set.clone();
        for &(class, to, _, _) in &aliases {
            if kz.graphs[gid].inputs.contains_key(&to) && store_pool.get(&class).is_some_and(|p| leaf_pools.get(&to) != Some(p)) {
                schedule_outputs.insert(class);
            }
        }
        let mut plan = queue.schedule(&schedule_outputs);
        plan.set_inputs(kz.graphs[gid].inputs.clone());
        Ok(plan)
    }

    pub(crate) fn get_or_autotune(
        &mut self,
        kernel: Kernel,
        buffers: &[LaunchArg],
        mut_lens: &[Dim],
    ) -> Result<(DeviceProgramId, u64), ZyxError> {
        let mut kernel = kernel;
        {
            let mut raw_to_ordinal: Map<u32, u32> = Map::default();
            let mut next_ordinal: u32 = 1;
            let mut next_unknown: u32 = u32::MAX;
            let mut op_id = kernel.head;
            while !op_id.is_null() {
                if let Op::Param { id, .. } = &mut kernel.ops[op_id].op {
                    if *id == 0 {
                        *id = next_unknown;
                        next_unknown -= 1;
                    } else if let Some(&ordinal) = raw_to_ordinal.get(id) {
                        *id = ordinal;
                    } else {
                        raw_to_ordinal.insert(*id, next_ordinal);
                        *id = next_ordinal;
                        next_ordinal += 1;
                    }
                }
                op_id = kernel.next_op(op_id);
            }
        }
        let kernel_id = if let Some(&cached_kid) = self.kernel_map.get(&kernel) {
            if let Some(&program_id) = self.programs.get(&cached_kid) {
                let pid = ProgramId { dev: kernel.dev, program_id };
                let timing = self.timings.get(&pid).copied().unwrap_or(10_000_000_000);
                return Ok((program_id, timing));
            }
            cached_kid
        } else {
            let kernel_id =
                KernelId::from(self.kernel_map.values().copied().max().map_or(0, |id| usize::from(id).checked_add(1).unwrap()));
            self.kernel_map.insert(kernel.clone(), kernel_id);
            kernel_id
        };
        if crate::debug_mask().sched() {
            kernel.debug();
        }

        let device_id = kernel.dev;
        let tuned_hash = kernel.get_hash();
        if !crate::debug_mask().no_search()
            && let Some((mut winner, timing)) = load_tuned_kernel(tuned_hash, device_id, kernel.dev_info.as_deref())
        {
            let attention_like = winner
                .iter_unordered()
                .any(|(_, op)| matches!(op, Op::GPU(g) if matches!(g.as_ref(), crate::kernel::GPUOp::ShuffleXor { .. })))
                && winner.iter_unordered().any(|(_, op)| matches!(op, Op::Unary { uop: crate::kernel::UOp::Exp2, .. }));
            if attention_like && winner.unroll_small_loops(8) {
                winner.loop_invariant_code_motion();
                winner.constant_folding();
                winner.common_subexpression_elimination();
                winner.dead_code_elimination();
                winner.instruction_schedule();
                winner.verify();
            }
            if crate::debug_mask().ir() {
                winner.debug();
            }
            if crate::debug_mask().dev() {
                let (flop, read, write) = winner.flop_mem_rw();
                println!("{}", crate::get_perf(flop, read, write, timing));
            }
            let program_id = device_id.compile(&winner, crate::debug_mask().asm())?;
            self.programs.insert(kernel_id, program_id);
            self.timings.insert(ProgramId { dev: device_id, program_id }, timing);
            return Ok((program_id, timing));
        }
        kernel.kernel_prologue_passes();
        let pool = device_id.pool();
        let mut tuning: Vec<LaunchArg> = Vec::with_capacity(buffers.len() + mut_lens.len());
        tuning.extend_from_slice(buffers);
        let mut scratch: Vec<Arc<Placement>> = Vec::with_capacity(mut_lens.len());
        for &len in mut_lens {
            let chunk = pool.allocate(len)?;
            scratch.push(Arc::new(Placement { shards: vec![Shard { pool, chunk, offset: 0, len: len as usize }] }));
            tuning.push(LaunchArg::Buffer { chunk, offset: 0, len: len as usize });
        }
        let beam_search = crate::backend::autotune_config();
        let (winner, timing) = if crate::debug_mask().no_search() {
            let (_w, program_id, timing) = crate::kernel::autotune::NoSearch.run_with_launch_args(kernel, &tuning)?;
            self.programs.insert(kernel_id, program_id);
            self.timings.insert(ProgramId { dev: device_id, program_id }, timing);
            drop(scratch);
            return Ok((program_id, timing));
        } else {
            beam_search.run_with_launch_args(
                [kernel],
                &tuning,
                &Kernel::default_optimizations(),
                Kernel::default_epilogue,
                Kernel::base_cost,
            )?
        };
        if crate::debug_mask().ir() {
            winner.debug();
        }
        let program_id = device_id.compile(&winner, crate::debug_mask().asm())?;
        self.programs.insert(kernel_id, program_id);
        self.timings.insert(ProgramId { dev: device_id, program_id }, timing);
        store_tuned_kernel(tuned_hash, &winner, timing);
        Ok((program_id, timing))
    }
}

fn kernel_cache_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("XDG_CONFIG_HOME")
        .and_then(|p| {
            let p = std::path::PathBuf::from(p);
            if p.is_absolute() { Some(p) } else { None }
        })
        .or_else(|| std::env::home_dir().map(|h| h.join(".config")))
        .map(|p| p.join("zyx/cache/kernel"))
}

fn load_tuned_kernel(hash: u64, dev: Dev, info: Option<&crate::backend::DeviceInfo>) -> Option<(Kernel, u64)> {
    use nanoserde::DeBin;
    if crate::cache_refresh() {
        return None;
    }
    let path = kernel_cache_dir()?.join(format!("{hash:016x}.bin"));
    let bytes = std::fs::read(path).ok()?;
    let mut offset = 0usize;
    let entries: Vec<(crate::kernel::autotune::BeamSearch, Kernel, u64)> = Vec::de_bin(&mut offset, &bytes).ok()?;
    let config = crate::backend::autotune_config();
    if !entries.iter().any(|(c, k, _)| *c == config && k.dev_info.as_deref() == info) {
        return None;
    }
    let (_, mut kernel, timing) =
        entries.into_iter().filter(|(_, k, _)| k.dev_info.as_deref() == info).min_by_key(|(_, _, timing)| *timing)?;
    kernel.dev = dev;
    Some((kernel, timing))
}

fn store_tuned_kernel(hash: u64, kernel: &Kernel, timing: u64) {
    use nanoserde::{DeBin, SerBin};
    let Some(dir) = kernel_cache_dir() else { return };
    let path = dir.join(format!("{hash:016x}.bin"));
    let mut entries: Vec<(crate::kernel::autotune::BeamSearch, Kernel, u64)> = if crate::cache_refresh() {
        Vec::new()
    } else {
        std::fs::read(&path)
            .ok()
            .and_then(|bytes| {
                let mut offset = 0usize;
                Vec::de_bin(&mut offset, &bytes).ok()
            })
            .unwrap_or_default()
    };
    let config = crate::backend::autotune_config();
    let info = kernel.dev_info.clone();
    entries.retain(|(c, k, _)| !(*c == config && k.dev_info == info));
    let mut kernel = kernel.clone();
    kernel.dev = Dev::Auto;
    entries.push((config, kernel, timing));
    let mut bytes = Vec::new();
    entries.ser_bin(&mut bytes);
    let _ = std::fs::create_dir_all(&dir);
    let tmp = dir.join(format!(".{hash:016x}.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, &bytes).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}
