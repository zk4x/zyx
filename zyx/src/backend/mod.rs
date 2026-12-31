// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! This file creates backend agnostic API to backends
//! That is it contains enums that dispatch function calls to appropriate backends.
//! Backend automatically keeps track of hardware queues.
//! Interfaces use events independent from underlying implementation.
//! Events are used to achieve maximum asynchronous execution.
//!
//! Handles and ownership:
//! - [`Pool`] and [`Dev`] are `Copy` handles. They name the backend plus the
//!   ordinal and resolve directly to that backend's process-wide globals —
//!   one `Arc<Mutex<pool>>` per pool ordinal, one `Arc<Mutex<device>>` per
//!   device. There are no tables, no slab ids, no `Runtime`-owned pools/devices.
//! - The mapping direction is fixed: **the pool is always derived from the
//!   device, never the other way around** ([`Dev::pool`] is a pure function).
//!   Nothing derives a device from a pool; callers that need both take the
//!   `Dev` and derive the `Pool` from it.
//! - Both pools and devices are lazily initialized on first access, per
//!   backend, from the backend config file (see [`config`]). The only
//!   lock takers are the device-API entry points (alloc/free/copy/compile/
//!   launch); the per-op tensor path never touches the globals directly.

#![allow(clippy::needless_pass_by_ref_mut)]
#![allow(clippy::upper_case_acronyms)]

// Because I don't want to write struct and inner enum for MemoryPool and Device

use crate::graph::Leaf;
use crate::runtime::Runtime;
use crate::{Map, Set, hashers::FHasher};
use crate::{
    dtype::{Constant, DType},
    error::{BackendError, ErrorStatus, ZyxError},
    kernel::{BOp, Kernel, MMADType, MMADims, MMALayout, Op, OpId, ParamKind, RangeKind, UOp},
    shape::Dim,
    slab::{Slab, SlabId},
};
use nanoserde::{DeBin, DeBinErr, DeJson, SerBin};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::{hash::BuildHasherDefault, mem::ManuallyDrop, sync::Arc, time::Instant};

mod c;
mod cuda;
mod disk;
mod host;
mod opencl;
pub(crate) mod tenstorrent;
mod vulkan;
#[cfg(feature = "wgpu")]
mod wgpu;

/// One piece of a placed value: a chunk in a backend pool (host memory
/// is just [`Pool::Host`]). The chunk's address is stable for the chunk's
/// lifetime; reuse from the free list preserves it. One shard for the
/// common single-device case, several for sharded tensors.
///
/// A shard names its live region, not just its chunk: best-fit reuse
/// hands out chunks larger than the tensor, so `len` (region bytes from
/// `offset`) is what kernels may touch. `offset` is 0 everywhere today —
/// no sub-chunk views exist yet — but the field makes the region
/// explicit so a chunk id is never ambiguous.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Shard {
    pub pool: Pool,
    pub chunk: ChunkId,
    pub offset: usize,
    pub len: usize,
}

/// A placed value: one [`Shard`] per device holding it (one shard for the
/// common single-device case, several for sharded tensors).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Placement {
    pub shards: Vec<Shard>,
}

impl Drop for Placement {
    /// Last-owner cleanup: every shard goes back on its pool's free
    /// list (`Pool::release` frees nothing — only `dispose` reclaims).
    /// A placement shared by cloned `Arc`s releases each chunk exactly
    /// once, when the final clone drops.
    fn drop(&mut self) {
        for shard in &self.shards {
            shard.pool.release(shard.chunk);
        }
    }
}

/// Scheduler commands. Args and outputs are queue-local [`OpId`] slots;
/// the per-replay boundary table maps input slots to [`Placement`]s.
#[derive(Debug, Clone)]
pub enum Cmd {
    /// Run `program`. Arg regions must agree (cross-device staging of one
    /// value into one node is later work). Every output carries its dtype
    /// plus one dim expression per axis: replay evaluates them from `vars`
    /// and allocates the output, unless the slot is already bound (a
    /// realized leaf class reuses its buffer).
    Launch {
        program: ProgramId,
        args: Vec<OpId>,
        outputs: Vec<(OpId, DType, Vec<OpId>)>,
    },
    /// Copy from `src` value to `dst` value. `dst_pool` names the
    /// destination pool: same-pool fresh `dst`s are assigned there; a
    /// cross-pool fresh `dst` is rejected (cross into a caller pre-placed
    /// boundary value). Cross-pool copies stage through host temps or go
    /// peer (same vendor). Host-resident sources never become nodes: they
    /// upload eagerly around capture/launch. The destination carries its
    /// dtype plus one dim expression per axis, like a launch output:
    /// replay allocates it unless the slot is already bound.
    Copy {
        src: OpId,
        dst: OpId,
        dst_pool: Pool,
        dst_dtype: DType,
        dst_dims: Vec<OpId>,
    },
    /// Bind slot `class` to the placement of slot `to`: an in-place assign
    /// output aliases its base buffer. Zero-cost — replay resolves both
    /// slots to one placement, no executable.
    Alias { class: OpId, to: OpId },
}

impl Cmd {
    /// Value reads: launch args plus copy sources plus alias targets.
    /// Outputs excluded.
    pub(crate) fn reads(&self) -> Vec<OpId> {
        match self {
            Cmd::Launch { args, .. } => args.clone(),
            Cmd::Copy { src, .. } => vec![*src],
            Cmd::Alias { to, .. } => vec![*to],
        }
    }
}

/// Ordered command batch. Eager builds one per kernel; plan builds one per
/// graph. Slots are queue-local ([`OpId`]s minted per queue, e.g. 0 and 1
/// for a single-copy queue); the boundary table passed to [`Plan::replay`]
/// binds them to [`Placement`]s.
#[derive(Debug, Default)]
pub struct CmdQueue {
    pub(crate) cmds: Vec<Cmd>,
}

impl CmdQueue {
    /// Empty queue. Slots are minted per queue by the caller.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append one command, in program order.
    pub fn push(&mut self, cmd: Cmd) {
        self.cmds.push(cmd);
    }
}

impl CmdQueue {
    /// Schedule the queue against `outputs` (slots escaping the plan):
    /// slice into maximal same-device launch runs (each scheduled by its
    /// device); every copy becomes a [`PlanPartition::Copy`] executed by
    /// the destination device — device runs never copy. Aliases join the
    /// surrounding run (zero-cost map binds). Residency note: every run
    /// pins `outputs` plus the slots read after it, so replay frees
    /// everything else at last use.
    pub fn schedule(self, outputs: &Set<OpId>) -> Plan {
        let n = self.cmds.len();
        // suffix[idx] = slots read by cmds[idx..]: a run ending at `end`
        // pins outputs plus suffix[end].
        let mut suffix: Vec<Set<OpId>> = vec![Set::default(); n + 1];
        for (idx, cmd) in self.cmds.iter().enumerate().rev() {
            suffix[idx] = suffix[idx + 1].clone();
            suffix[idx].extend(cmd.reads());
        }
        let mut partitions: Vec<PlanPartition> = Vec::new();
        let mut run_dev: Dev = Dev::Auto;
        let mut run: Vec<Cmd> = Vec::new();
        // Aliases before the first launch of a run wait in `pending` and
        // join the next run in program order.
        let mut pending: Vec<Cmd> = Vec::new();
        let mut idx = 0;
        for cmd in self.cmds {
            let end = idx + 1;
            match cmd {
                Cmd::Copy { src, dst, dst_pool, dst_dtype, dst_dims } => {
                    // Pending came textually first: run it before the copy.
                    run.append(&mut pending);
                    Self::flush_run(&mut partitions, &mut run_dev, &mut run, idx, outputs, &suffix);
                    let dst_dev = match dst_pool {
                        Pool::Host => Dev::Host,
                        Pool::Cuda(id) => Dev::Cuda(id),
                        Pool::Disk => todo!("schedule copy into the disk pool"),
                        Pool::OpenCL(id) => Dev::OpenCL(id),
                        Pool::Vulkan(id) => Dev::Vulkan(id),

                        Pool::TT(id) => Dev::TT(id),
                        #[cfg(feature = "wgpu")]
                        Pool::WGPU(id) => Dev::WGPU(id),
                    };
                    let free_src = !suffix[end].contains(&src) && !outputs.contains(&src);
                    partitions.push(PlanPartition::Copy {
                        dst: dst_dev,
                        ops: vec![CopyOp { src, dst, dtype: dst_dtype, dims: dst_dims, free_src }],
                    });
                }
                Cmd::Launch { program, args, outputs: specs } => {
                    // Aliases bind slots, not buffers: resolve them in a
                    // deviceless run at their position instead of inside the
                    // device run. A device replay reports only fresh chunks, so
                    // an alias merged into the run would vanish from the slot
                    // map (the aliased class is pre-bound to the target, which
                    // also skips the launch's output allocation).
                    if !pending.is_empty() {
                        Self::flush_run(&mut partitions, &mut run_dev, &mut pending, idx, outputs, &suffix);
                    }
                    if run_dev != Dev::Auto && run_dev != program.dev {
                        Self::flush_run(&mut partitions, &mut run_dev, &mut run, idx, outputs, &suffix);
                    }
                    run_dev = program.dev;
                    run.append(&mut pending);
                    run.push(Cmd::Launch { program, args, outputs: specs });
                }
                cmd => pending.push(cmd),
            }
            idx = end;
        }
        // Trailing pending with no run left: a queue of only aliases.
        if !pending.is_empty() {
            run.append(&mut pending);
        }
        Self::flush_run(&mut partitions, &mut run_dev, &mut run, n, outputs, &suffix);

        // Statically collect the per-replay hot-path metadata (dimension
        // expressions to evaluate, alias map, launch output slots) once.
        let mut dim_ops: Vec<OpId> = Vec::new();
        let mut dim_seen: Set<OpId> = Set::default();
        let mut launch_outputs: Vec<(OpId, Dev)> = Vec::new();
        let mut alias_to: Map<OpId, OpId> = Map::default();
        let mut note_dim = |d: OpId| {
            if dim_seen.insert(d) {
                dim_ops.push(d);
            }
        };
        for partition in &partitions {
            let cmds: &[Cmd] = match partition {
                PlanPartition::C(p) => &p.cmds,
                PlanPartition::Cuda(p) => &p.cmds,
                PlanPartition::OpenCL(p) => &p.cmds,
                PlanPartition::Vulkan(p) => &p.cmds,
                PlanPartition::TT(p) => &p.cmds,
                #[cfg(feature = "wgpu")]
                PlanPartition::WGPU(p) => &p.cmds,
                PlanPartition::Alias { cmds, .. } => cmds,
                PlanPartition::Copy { ops, .. } => {
                    for op in ops {
                        for &d in &op.dims {
                            note_dim(d);
                        }
                    }
                    continue;
                }
            };
            for cmd in cmds {
                match cmd {
                    Cmd::Launch { program, outputs, .. } => {
                        for (slot, _, out_dims) in outputs {
                            launch_outputs.push((*slot, program.dev));
                            for &d in out_dims {
                                note_dim(d);
                            }
                        }
                    }
                    Cmd::Copy { dst_dims, .. } => {
                        for &d in dst_dims {
                            note_dim(d);
                        }
                    }
                    Cmd::Alias { class, to } => {
                        alias_to.insert(*class, *to);
                    }
                }
            }
        }
        Plan {
            partitions,
            inputs: Map::default(),
            base_resolved: Map::default(),
            base_symbolic: Map::default(),
            dim_ops,
            launch_outputs,
            alias_to,
        }
    }

    /// Finalize the current run (`run[..]` = cmds[start..end]) into a device
    /// partition. A run with no launches holds only aliases — zero-cost map
    /// binds needing no compute, so it runs anywhere: C.
    fn flush_run(
        partitions: &mut Vec<PlanPartition>,
        run_dev: &mut Dev,
        run: &mut Vec<Cmd>,
        end: usize,
        outputs: &Set<OpId>,
        suffix: &[Set<OpId>],
    ) {
        if run.is_empty() {
            *run_dev = Dev::Auto;
            return;
        }
        let live_out = suffix[end].clone();
        match *run_dev {
            Dev::C => partitions.push(PlanPartition::C(c::CDevice::schedule(std::mem::take(run), outputs, live_out))),
            Dev::Cuda(id) => {
                partitions.push(PlanPartition::Cuda(cuda::CUDADevice::schedule(std::mem::take(run), outputs, live_out, id)))
            }
            Dev::OpenCL(id) => {
                partitions.push(PlanPartition::OpenCL(opencl::OpenCLDevice::schedule(std::mem::take(run), outputs, live_out, id)))
            }
            Dev::Vulkan(id) => {
                partitions.push(PlanPartition::Vulkan(vulkan::VulkanDevice::schedule(std::mem::take(run), outputs, live_out, id)))
            }

            Dev::TT(id) => {
                partitions.push(PlanPartition::TT(tenstorrent::TTDevice::schedule(std::mem::take(run), outputs, live_out, id)))
            }
            #[cfg(feature = "wgpu")]
            Dev::WGPU(id) => {
                partitions.push(PlanPartition::WGPU(wgpu::WGPUDevice::schedule(std::mem::take(run), outputs, live_out, id)))
            }
            Dev::Host => {
                unreachable!("schedule launch run for Host: it never compiles")
            }
            Dev::Auto => {
                // Deviceless run: only aliases (any Launch would have set
                // a device). Deaths come from the same pure last-use
                // computation as C runs; replay needs no device.
                let cpu = c::CDevice::schedule(std::mem::take(run), outputs, live_out);
                partitions.push(PlanPartition::Alias { cmds: cpu.cmds, deaths: cpu.deaths });
            }
        }
        *run_dev = Dev::Auto;
    }
}

pub struct Plan {
    partitions: Vec<PlanPartition>,
    pub(crate) inputs: Map<OpId, Leaf>,
    /// Pre-split input bindings: ready-to-clone placements and symbolic ops.
    base_resolved: Map<OpId, Arc<Placement>>,
    base_symbolic: Map<OpId, OpId>,
    /// Unique dimension expressions evaluated at replay.
    dim_ops: Vec<OpId>,
    /// Launch output slots relevant to cross-pool alias checks.
    launch_outputs: Vec<(OpId, Dev)>,
    /// Static alias class -> target map.
    alias_to: Map<OpId, OpId>,
}

impl Plan {
    /// Bind the finalized graph inputs and precompute the hot-path replay
    /// tables (base placements, symbolic leaves, relevant launch outputs).
    pub(crate) fn set_inputs(&mut self, inputs: Map<OpId, Leaf>) {
        self.inputs = inputs;
        self.base_resolved.clear();
        self.base_resolved.reserve(self.inputs.len());
        self.base_symbolic.clear();
        for (&cid, leaf) in &self.inputs {
            match leaf {
                Leaf::Data(buf) => {
                    self.base_resolved.insert(cid, Arc::clone(buf));
                }
                Leaf::Symbolic(op) => {
                    self.base_symbolic.insert(cid, *op);
                }
            }
        }
        // Leading device-free alias partitions only bind classes onto input
        // placements and drop dead slots. Fold them into the base table once
        // instead of replaying them on every call.
        let partitions = std::mem::take(&mut self.partitions);
        let mut kept = Vec::with_capacity(partitions.len());
        let mut iter = partitions.into_iter();
        let mut working = self.base_resolved.clone();
        for partition in iter.by_ref() {
            let PlanPartition::Alias { cmds, deaths } = &partition else {
                kept.push(partition);
                break;
            };
            let mut local = working.clone();
            let mut ok = true;
            for (idx, cmd) in cmds.iter().enumerate() {
                match cmd {
                    Cmd::Alias { class, to } => {
                        let Some(placed) = local.get(to).cloned() else {
                            ok = false;
                            break;
                        };
                        local.insert(*class, placed);
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
                for dead in &deaths[idx] {
                    local.remove(dead);
                }
            }
            if !ok {
                kept.push(partition);
                break;
            }
            working = local;
        }
        kept.extend(iter);
        self.partitions = kept;
        self.base_resolved = working;
        self.launch_outputs.retain(|(slot, _)| self.alias_to.contains_key(slot) || self.inputs.contains_key(slot));
    }

    /// Execution lane per launch, in plan order: `(program, queue)` where
    /// queue is the queue/stream index within the program's device.
    /// OpenCL reports its static assignment; every other backend reports 0
    /// (single queue today, including CUDA on streams[0] —
    /// `CudaPartition.queues` carries the real assignment once multi-stream
    /// lands, with no changes needed here).
    #[cfg(feature = "viz")]
    pub(crate) fn lanes(&self) -> Vec<(ProgramId, usize)> {
        fn push(out: &mut Vec<(ProgramId, usize)>, cmds: &[Cmd], queues: Option<&[usize]>) {
            debug_assert!(queues.map(|q| q.len() == cmds.len()).unwrap_or(true), "lane assignment length mismatch");
            for (idx, cmd) in cmds.iter().enumerate() {
                if let Cmd::Launch { program, .. } = cmd {
                    out.push((*program, queues.map(|q| q[idx]).unwrap_or(0)));
                }
            }
        }
        let mut out = Vec::new();
        for partition in &self.partitions {
            match partition {
                PlanPartition::C(p) => push(&mut out, &p.cmds, None),
                PlanPartition::Cuda(p) => push(&mut out, &p.cmds, Some(&p.queues)),
                PlanPartition::OpenCL(p) => push(&mut out, &p.cmds, Some(&p.queues)),
                PlanPartition::Vulkan(p) => push(&mut out, &p.cmds, None),
                PlanPartition::TT(p) => push(&mut out, &p.cmds, None),
                #[cfg(feature = "wgpu")]
                PlanPartition::WGPU(p) => push(&mut out, &p.cmds, None),
                PlanPartition::Copy { .. } | PlanPartition::Alias { .. } => {}
            }
        }
        out
    }
    /// Replay the plan against the boundary table and symbolic overrides:
    /// one shared slot map threads through every partition in order
    /// (allocated once, never rehashed on the hot path); each partition
    /// allocates its unbound defs, executes, and drains its dead slots.
    /// Eager replays immediately; ping-pong replays repeatedly. Returns
    /// the placements — intermediaries drain by `Drop` once the caller
    /// drops everything but the escaping outputs.
    pub(crate) fn replay(&self, rt: &Runtime, overrides: &Map<OpId, Leaf>) -> Result<Map<OpId, Arc<Placement>>, ZyxError> {
        let mut resolved: Map<OpId, Arc<Placement>> = self.base_resolved.clone();
        let mut symbolic: Map<OpId, OpId> = self.base_symbolic.clone();
        for (&cid, leaf) in overrides {
            match leaf {
                Leaf::Symbolic(op) => {
                    resolved.remove(&cid);
                    symbolic.insert(cid, *op);
                }
                Leaf::Data(buf) => {
                    symbolic.remove(&cid);
                    resolved.insert(cid, Arc::clone(buf));
                }
            }
        }
        let alias_to = &self.alias_to;
        let dim_ops = &self.dim_ops;
        let mut roots: Vec<OpId> = Vec::with_capacity(symbolic.len() + dim_ops.len());
        for &op in symbolic.values() {
            roots.push(op);
        }
        roots.extend_from_slice(dim_ops);
        let evaluated = rt.eval_symbolic_ops(&roots, &symbolic);
        let mut vars: Map<OpId, Constant> = Map::default();
        vars.reserve(symbolic.len());
        for (&cid, &op) in &symbolic {
            let value = evaluated
                .as_ref()
                .and_then(|values| values.get(&op).copied())
                .or_else(|| rt.eval_symbolic_ops(&[op], &symbolic).and_then(|m| m.get(&op).copied()))
                .unwrap_or_else(|| panic!("symbolic input {op:?} does not resolve to a value"));
            vars.insert(cid, value);
        }
        let mut dims: Map<OpId, Dim> = Map::default();
        dims.reserve(dim_ops.len());
        for &op in dim_ops {
            let value = evaluated
                .as_ref()
                .and_then(|values| values.get(&op).copied())
                .or_else(|| rt.eval_symbolic_ops(&[op], &symbolic).and_then(|m| m.get(&op).copied()))
                .unwrap_or_else(|| panic!("dim {op:?} is unbound at execution time"));
            let dim = value.as_dim().unwrap_or_else(|| panic!("dim {op:?} is not an integer: {value:?}"));
            dims.insert(op, dim);
        }
        // A launch writing into a slot aliased to an input leaf on another
        // pool cannot use the input buffer directly. Seed a device buffer from
        // the input, let the launch write it, and copy the result back into
        // the input buffer afterwards.
        let mut synced: Map<OpId, (OpId, Arc<Placement>, Arc<Placement>)> = Map::default();
        for &(slot, dev) in &self.launch_outputs {
            if !alias_to.contains_key(&slot) && !resolved.contains_key(&slot) {
                continue;
            }
            let mut target = slot;
            while let Some(&to) = alias_to.get(&target) {
                if to == target {
                    break;
                }
                target = to;
            }
            let Some(orig) = resolved.get(&target).cloned() else {
                continue;
            };
            let [shard] = &orig.shards[..] else {
                todo!("sync input leaf with multi-shard placement")
            };
            let pool = dev.pool();
            if shard.pool == pool {
                continue;
            }
            if synced.contains_key(&slot) {
                continue;
            }
            let bytes = shard.len as Dim;
            let chunk = pool.allocate(bytes)?;
            let placed = Arc::new(Placement { shards: vec![Shard { pool, chunk, offset: 0, len: bytes as usize }] });
            crate::backend::copy_to_placement(&orig, &placed, bytes)?;
            synced.insert(slot, (target, orig, placed));
        }
        // A cross-pool alias is seeded by a pre-launch `Cmd::Copy` from the
        // input buffer to a device buffer; after the launch writes that device
        // buffer, copy it back into the input buffer.
        let mut copy_back: Map<OpId, (OpId, Arc<Placement>)> = Map::default();
        if self.partitions.iter().any(|p| matches!(p, PlanPartition::Copy { ops, .. } if !ops.is_empty())) {
            let mut launch_outputs: Set<OpId> = Set::default();
            for partition in &self.partitions {
                let cmds: &[Cmd] = match partition {
                    PlanPartition::C(p) => &p.cmds,
                    PlanPartition::Cuda(p) => &p.cmds,
                    PlanPartition::OpenCL(p) => &p.cmds,
                    PlanPartition::Vulkan(p) => &p.cmds,
                    PlanPartition::TT(p) => &p.cmds,
                    #[cfg(feature = "wgpu")]
                    PlanPartition::WGPU(p) => &p.cmds,
                    PlanPartition::Alias { cmds, .. } => cmds,
                    PlanPartition::Copy { .. } => continue,
                };
                for cmd in cmds {
                    if let Cmd::Launch { outputs, .. } = cmd {
                        for (slot, _, _) in outputs {
                            launch_outputs.insert(*slot);
                        }
                    }
                }
            }
            for partition in &self.partitions {
                let PlanPartition::Copy { ops, .. } = partition else {
                    continue;
                };
                for op in ops {
                    if !launch_outputs.contains(&op.dst) {
                        continue;
                    }
                    let Some(orig) = resolved.get(&op.src).cloned() else {
                        continue;
                    };
                    copy_back.insert(op.dst, (op.src, orig));
                }
            }
        }
        for (&slot, (_, _, placed)) in &synced {
            resolved.insert(slot, Arc::clone(placed));
        }
        for partition in &self.partitions {
            match partition {
                PlanPartition::C(cpu) => {
                    let device = c::device()?;
                    let mut dev = dlock(Dev::C, device);
                    cpu.replay(&mut dev, &mut resolved, &vars, &dims)?;
                }
                PlanPartition::Alias { cmds, deaths } => {
                    // Deviceless: only alias binds plus death drops. No
                    // device init, so this works with every compute
                    // backend configured out.
                    for (idx, cmd) in cmds.iter().enumerate() {
                        match cmd {
                            Cmd::Alias { class, to } => {
                                if let Some((_, _, placed)) = synced.get(class) {
                                    resolved.insert(*class, Arc::clone(placed));
                                } else {
                                    let placed = resolved
                                        .get(to)
                                        .unwrap_or_else(|| panic!("alias replay: target {to:?} is unplaced"))
                                        .clone();
                                    resolved.insert(*class, placed);
                                }
                            }
                            Cmd::Launch { .. } => {
                                unreachable!("alias-only partition holds a launch")
                            }
                            Cmd::Copy { .. } => {
                                unreachable!("copies are Copy partitions, never device runs")
                            }
                        }
                        for dead in &deaths[idx] {
                            resolved.remove(dead);
                        }
                    }
                }
                PlanPartition::Cuda(cuda_part) => {
                    let device = cuda::device(cuda_part.dev)?;
                    let mut dev = dlock(Dev::Cuda(cuda_part.dev), device);
                    cuda_part.replay(&mut dev, &mut resolved, &vars, &dims)?;
                }
                PlanPartition::OpenCL(ocl_part) => {
                    let device = opencl::device(ocl_part.dev)?;
                    let mut dev = dlock(Dev::OpenCL(ocl_part.dev), device);
                    ocl_part.replay(&mut dev, &mut resolved, &vars, &dims)?;
                }
                PlanPartition::Vulkan(vk_part) => {
                    let device = vulkan::device(vk_part.dev)?;
                    let mut dev = dlock(Dev::Vulkan(vk_part.dev), device);
                    vk_part.replay(&mut dev, &mut resolved, &vars, &dims)?;
                }

                PlanPartition::TT(tt_part) => {
                    let device = tenstorrent::device(tt_part.dev)?;
                    let mut dev = dlock(Dev::TT(tt_part.dev), device);
                    tt_part.replay(&mut dev, &mut resolved, &vars, &dims)?;
                }
                #[cfg(feature = "wgpu")]
                PlanPartition::WGPU(wgpu_part) => {
                    let device = wgpu::device(wgpu_part.dev)?;
                    let dead = {
                        let mut dev = dlock(Dev::WGPU(wgpu_part.dev), device);
                        wgpu_part.replay(&mut dev, &mut resolved, &vars, &dims)?
                    };
                    drop(dead);
                }
                PlanPartition::Copy { dst, ops } => {
                    for op in ops {
                        if resolved.contains_key(&op.dst) {
                            continue;
                        }
                        let src_placed =
                            resolved.get(&op.src).unwrap_or_else(|| panic!("replay: copy src {:?} is unplaced", op.src)).clone();
                        let el = Dim::from(op.dtype.bit_size() / 8);
                        let bytes = op.dims.iter().map(|d| dims[d]).fold(el, |a, b| a * b);
                        debug_assert!(bytes >= 0, "replay copied negative bytes");
                        // TT sources move physical bytes (whole tiles);
                        // logical dims undercount, so take the shard lens.
                        let bytes = match src_placed.shards.first() {
                            Some(Shard { pool: Pool::TT(_), .. }) => src_placed.shards.iter().map(|s| s.len as Dim).sum(),
                            _ => bytes,
                        };
                        let pool = dst.pool();
                        let chunk = pool.allocate(bytes)?;
                        let placed = Arc::new(Placement { shards: vec![Shard { pool, chunk, offset: 0, len: bytes as usize }] });
                        match dst {
                            Dev::C => {
                                let device = c::device()?;
                                let dev = dlock(Dev::C, device);
                                dev.copy(&src_placed, &placed, bytes)?;
                            }
                            Dev::Host => {
                                // Transfer-only: needs no device init, so it
                                // works with every compute backend out.
                                host::copy(&src_placed, &placed, bytes)?;
                            }
                            Dev::Cuda(id) => {
                                let device = cuda::device(*id)?;
                                let dev = dlock(Dev::Cuda(*id), device);
                                dev.copy(&src_placed, &placed, bytes)?;
                            }
                            Dev::OpenCL(id) => {
                                let device = opencl::device(*id)?;
                                let dev = dlock(Dev::OpenCL(*id), device);
                                dev.copy(&src_placed, &placed, bytes)?;
                            }
                            Dev::Vulkan(id) => {
                                let device = vulkan::device(*id)?;
                                let dev = dlock(Dev::Vulkan(*id), device);
                                dev.copy(&src_placed, &placed, bytes)?;
                            }

                            Dev::TT(id) => {
                                let device = tenstorrent::device(*id)?;
                                let dev = dlock(Dev::TT(*id), device);
                                dev.copy(&src_placed, &placed, bytes)?;
                            }
                            Dev::Auto => {
                                unreachable!("replay copy into Auto: copies always name a concrete pool")
                            }
                            #[cfg(feature = "wgpu")]
                            Dev::WGPU(id) => {
                                let device = wgpu::device(*id)?;
                                let mut dev = dlock(Dev::WGPU(*id), &device);
                                dev.copy(&src_placed, &placed, bytes)?;
                            }
                        }
                        if op.free_src {
                            resolved.remove(&op.src);
                        }
                        resolved.insert(op.dst, placed);
                    }
                }
            }
        }
        for (&slot, (target, orig, _)) in &synced {
            let placed =
                resolved.get(&slot).unwrap_or_else(|| panic!("synced input slot {slot:?} was released before copy-back")).clone();
            let bytes = orig.shards[0].len as Dim;
            crate::backend::copy_to_placement(&placed, orig, bytes)?;
            resolved.insert(*target, Arc::clone(orig));
            resolved.insert(slot, Arc::clone(orig));
        }
        for (&dst, (src, orig)) in &copy_back {
            let Some(placed) = resolved.get(&dst).cloned() else {
                continue;
            };
            let bytes = orig.shards[0].len as Dim;
            crate::backend::copy_to_placement(&placed, orig, bytes)?;
            resolved.insert(*src, Arc::clone(orig));
            resolved.insert(dst, Arc::clone(orig));
        }
        Ok(resolved)
    }
}

/// One preplanned transfer of a cross-pool copy: queue-local slots plus
/// the dtype and one dim expression per axis (flat bytes at replay).
/// `free_src` releases the source right after the copy when nothing
/// later reads it and it escapes nowhere.
pub(crate) struct CopyOp {
    src: OpId,
    dst: OpId,
    dtype: DType,
    dims: Vec<OpId>,
    free_src: bool,
}

/// Per-def allocation plan, computed by schedule. `Reuse` hands the def
/// the dead slot's chunk (same shape ⇒ same bytes, structurally equal
/// spec); `Fresh` allocates from the free-list snapshot or fresh VRAM.
/// The worker resolves `Reuse` by array lookup — no search, no polling.
#[derive(Debug, Clone)]
pub(crate) enum AllocPlan {
    Reuse(OpId),
    Fresh,
}

pub(crate) enum PlanPartition {
    /// Ordered CPU commands with death lists, executed by the C device.
    C(c::CPartition),
    /// Ordered CUDA commands with death lists, executed by a CUDA device
    /// through its worker (captured graphs, one roundtrip per replay).
    Cuda(cuda::CudaPartition),
    /// Ordered OpenCL commands with death lists and static queue
    /// assignment, executed by an OpenCL device through its worker (one
    /// roundtrip per replay, direct multi-queue submit, no capture).
    OpenCL(opencl::OpenCLPartition),
    /// Ordered Vulkan commands with death lists (no queues, no edges —
    /// the single in-order micro-batch window is the ordering), executed
    /// by a Vulkan device through its worker (one roundtrip per replay,
    /// async: the reply fires after submit while kernels still run).
    Vulkan(vulkan::VulkanPartition),
    /// Ordered Tenstorrent commands with death lists (no queues, no edges —
    /// the synchronous shim IPC is the ordering), executed directly by a
    /// Tenstorrent device (one blocking run per launch).
    TT(tenstorrent::TTPartition),
    /// Ordered WGPU commands with death lists and allocation plans, executed
    /// directly by a WGPU device through its in-order micro-batch window.
    #[cfg(feature = "wgpu")]
    WGPU(wgpu::WGPUPartition),
    /// Cross-pool copies, executed by the destination device.
    Copy { dst: Dev, ops: Vec<CopyOp> },
    /// Deviceless alias binds with death lists (a run with no launches).
    /// Replays with no device init, so it works with every compute
    /// backend configured out.
    Alias { cmds: Vec<Cmd>, deaths: Vec<Vec<OpId>> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkId(u64);

/// One allocated chunk's backend payload. The shared [`ChunkPool`] owns the
/// slab, size accounting, capacity-class cache and timeline; backend modules
/// only create and destroy the payload.
#[derive(Debug)]
pub(super) enum Buffer {
    Cuda(cuda::CUDABuffer),
    OpenCl(opencl::OpenCLBuffer),
    Vulkan(vulkan::VulkanBuffer),
    #[cfg(feature = "wgpu")]
    Wgpu(wgpu::WGPUBuffer),
    Host(host::HostBuffer),
    TT(tenstorrent::DramChunk),
}

// SAFETY: backend handles are bare device pointers/handles. They are only
// dereferenced/used by the owning backend's worker thread or under the pool's
// mutex; the enum merely moves them between those synchronized contexts.
unsafe impl Send for Buffer {}

impl Buffer {
    pub(super) fn cuda(&self) -> &cuda::CUDABuffer {
        match self {
            Buffer::Cuda(b) => b,
            _ => unreachable!("expected a CUDA buffer"),
        }
    }
    pub(super) fn opencl(&self) -> &opencl::OpenCLBuffer {
        match self {
            Buffer::OpenCl(b) => b,
            _ => unreachable!("expected an OpenCL buffer"),
        }
    }
    pub(super) fn vulkan(&self) -> &vulkan::VulkanBuffer {
        match self {
            Buffer::Vulkan(b) => b,
            _ => unreachable!("expected a Vulkan buffer"),
        }
    }
    #[cfg(feature = "wgpu")]
    pub(super) fn wgpu(&self) -> &wgpu::WGPUBuffer {
        match self {
            Buffer::Wgpu(b) => b,
            _ => unreachable!("expected a WGPU buffer"),
        }
    }
    pub(super) fn host(&self) -> &host::HostBuffer {
        match self {
            Buffer::Host(b) => b,
            _ => unreachable!("expected a host buffer"),
        }
    }
    pub(super) fn tt(&self) -> &tenstorrent::DramChunk {
        match self {
            Buffer::TT(b) => b,
            _ => unreachable!("expected a TT buffer"),
        }
    }
}

/// Worker-local context passed to the shared pool so physical allocation and
/// destruction can reach the backend driver without per-backend free-list
/// code in mod.rs.
pub(super) enum MemCtx {
    Cuda(Box<cuda::CudaMemCtx>),
    OpenCl(opencl::OpenCLMemCtx),
    Vulkan(vulkan::VulkanMemCtx),
    #[cfg(feature = "wgpu")]
    Wgpu(wgpu::WgpuMemCtx),
    Host,
    TT,
}

/// One chunk: backend payload plus its canonical reserved byte size.
#[derive(Debug)]
pub(super) struct Chunk {
    pub(super) buffer: Buffer,
    pub(super) bytes: usize,
}

#[derive(Debug)]
struct Cached {
    id: ChunkId,
    freed_at: u64,
}

/// Shared allocator state for every backend. Cached chunks are reusable by
/// any request that fits their capacity (best-fit), reuse is gated on the
/// device timeline having reached the chunk's release point, and fresh chunks
/// reserve bounded growth headroom so gradually growing tensors keep stable
/// addresses across steps. On OOM the whole cache is freed before retrying.
/// Physical create/destroy is dispatched through [`Pool`] methods.
#[derive(Debug)]
pub(super) struct ChunkPool {
    pool: Pool,
    pub(super) chunks: Slab<ChunkId, Chunk>,
    cache: BTreeMap<usize, Vec<Cached>>,
    free_bytes: Arc<AtomicU64>,
    submitted: u64,
    completed: u64,
}

/// Growth headroom for a fresh chunk: quarter of the request plus a 512 KiB
/// floor for non-trivial buffers, capped at 2 MiB so large static tensors do
/// not pay proportional slack. Linearly growing activation buffers then
/// reallocate only every ~80 decode steps instead of every few steps.
fn growth_slack(bytes: usize) -> usize {
    let floor = if bytes >= 4096 { 512 * 1024 } else { 0 };
    (bytes / 4).saturating_add(floor).min(2 * 1024 * 1024)
}

impl ChunkPool {
    pub(super) fn new(pool: Pool, free_bytes: Arc<AtomicU64>) -> Self {
        Self { pool, chunks: Slab::new(), cache: BTreeMap::new(), free_bytes, submitted: 0, completed: 0 }
    }

    pub(super) fn free_bytes(&self) -> Dim {
        self.free_bytes.load(Ordering::SeqCst) as Dim
    }

    /// Record one submitted device batch (tinygrad's `timeline[1]`).
    pub(super) fn note_submit(&mut self) {
        self.submitted += 1;
    }

    /// Record that every submitted batch has completed (`timeline[0]` reached
    /// `timeline[1]`).
    pub(super) fn note_complete(&mut self) {
        self.completed = self.submitted;
    }

    pub(super) fn allocate(&mut self, ctx: &mut MemCtx, bytes: Dim) -> Result<ChunkId, BackendError> {
        let n = usize::try_from(bytes).map_err(|_| BackendError {
            status: ErrorStatus::MemoryAllocation,
            context: "allocation size is negative or too large".into(),
        })?;
        let required = self.pool.reserved_size(n);
        let completed = self.completed;
        let hit = self.cache.range_mut(required..).find_map(|(capacity, entries)| {
            let pos = entries.iter().position(|e| completed >= e.freed_at)?;
            let entry = entries.remove(pos);
            Some((*capacity, entry, entries.is_empty()))
        });
        if let Some((capacity, entry, empty)) = hit {
            if empty {
                self.cache.remove(&capacity);
            }
            return Ok(entry.id);
        }
        let want = n.saturating_add(growth_slack(n));
        let size = self.pool.reserved_size(want);
        match self.alloc_fresh(ctx, size) {
            Ok(id) => Ok(id),
            Err(first) => {
                if self.cache.is_empty() {
                    return Err(first);
                }
                // OOM path: free the whole cache, synchronize the device, and
                // retry once (exact request if the growth-padded size still
                // does not fit).
                self.pool.sync_for_free(ctx);
                self.free_cache(ctx);
                match self.alloc_fresh(ctx, size) {
                    Ok(id) => Ok(id),
                    Err(_) if size > required => self.alloc_fresh(ctx, required),
                    Err(e) => Err(e),
                }
            }
        }
    }

    fn alloc_fresh(&mut self, ctx: &mut MemCtx, size: usize) -> Result<ChunkId, BackendError> {
        let buffer = self.pool.alloc_buffer(ctx, size, &self.free_bytes)?;
        self.free_bytes.fetch_sub(size as u64, Ordering::SeqCst);
        Ok(self.chunks.push(Chunk { buffer, bytes: size }))
    }

    /// Insert an already-filled live buffer (host `insert_host`).
    pub(super) fn insert_live(&mut self, buffer: Buffer, bytes: usize) -> ChunkId {
        self.free_bytes.fetch_sub(bytes as u64, Ordering::SeqCst);
        self.chunks.push(Chunk { buffer, bytes })
    }

    pub(super) fn release(&mut self, id: ChunkId) {
        if !self.chunks.contains_id(id) {
            debug_assert!(false, "release of unknown buffer {id:?}");
            return;
        }
        let bytes = self.chunks[id].bytes;
        debug_assert!(
            !self.cache.get(&bytes).is_some_and(|entries| entries.iter().any(|e| e.id == id)),
            "double release of buffer {id:?}"
        );
        let entries = self.cache.entry(bytes).or_default();
        entries.push(Cached { id, freed_at: self.submitted });
        // Stable order independent of release order: identical allocation
        // sequences get identical chunk assignments (stable device pointers
        // for graph replay).
        entries.sort_unstable_by_key(|e| e.id);
    }

    /// Free every cached chunk at once (tinygrad's `free_cache`). Live chunks
    /// are untouched; every released id becomes invalid.
    pub(super) fn dispose(&mut self, ctx: &mut MemCtx) {
        self.pool.sync_for_free(ctx);
        self.free_cache(ctx);
    }

    pub(super) fn free_cache(&mut self, ctx: &mut MemCtx) {
        let cached = core::mem::take(&mut self.cache);
        for (_, entries) in cached {
            for entry in entries {
                if !self.chunks.contains_id(entry.id) {
                    continue;
                }
                let chunk = unsafe { self.chunks.remove_and_return(entry.id) };
                self.free_bytes.fetch_add(chunk.bytes as u64, Ordering::SeqCst);
                self.pool.free_buffer(ctx, chunk.buffer);
            }
        }
    }
}

/// Global memory-pool handle. `Copy`, names both the backend and the ordinal,
/// and resolves directly to that pool's global `Arc<Mutex<...>>` — no slab ids.
///
/// Each variant owns its globals (one `Arc<Mutex<pool>>` per ordinal, singletons
/// for `Host`/`Disk`), lazily initialized on first pool access. Pools are
/// process-wide: they outlive any `Runtime` and are never deinitialized.
/// The only lock takers are the device-API entry points below
/// (alloc/free/copy/compile/launch); the per-op tensor path never touches them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Pool {
    /// Host RAM. Shared by the C and Host devices, which own no pool.
    Host,
    /// Disk-backed tensors (paths, not bytes).
    Disk,
    /// CUDA device VRAM, one pool per GPU driver ordinal.
    Cuda(u16),
    /// OpenCL device memory, one pool per device.
    OpenCL(u16),
    /// Vulkan device memory, one pool per device.
    Vulkan(u16),
    /// Tenstorrent device memory, one pool per accelerator.
    TT(u16),
    /// WGPU device memory, one pool per device.
    #[cfg(feature = "wgpu")]
    WGPU(u16),
}

/// Device selector and handle. `Copy`, names the backend plus the hardware
/// ordinal, and resolves directly to that device's global `Arc<Mutex<...>>`.
///
/// `Auto` is the default scheduling selector (first available device);
/// every other variant is a concrete device. The device's memory pool is
/// always derived from the device via [`Dev::pool`] — never the reverse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum Dev {
    /// Auto-select: resolves to the first available device from [`Dev::all`].
    Auto,
    /// CPU backend (runs on the host pool).
    C,
    /// Transfer-only pseudo-device (runs on the host pool). Always
    /// available, never enumerated by [`Dev::all`]: it implements copies
    /// into host memory, never compiles or launches.
    Host,
    /// CUDA GPU with the given driver ordinal.
    Cuda(u16),
    /// Tenstorrent chip with the given id.
    TT(u16),
    /// Vulkan physical device with the given index.
    Vulkan(u16),
    /// OpenCL device with the given index.
    OpenCL(u16),
    /// WGPU device with the given index.
    #[cfg(feature = "wgpu")]
    WGPU(u16),
}

impl std::str::FromStr for Dev {
    type Err = String;

    /// Parse a device selector: case-insensitive `name` or `name:index`
    /// (tinygrad's device syntax), index defaulting to 0. Names: `auto`,
    /// `c`/`cpu`, `host`, `cuda`, `tt`/`tenstorrent`,
    /// `vulkan`/`vk`, `opencl`/`cl`, `wgpu`. An index on an indexless device
    /// (`c`, `host`, `auto`) is an error, not silently dropped.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (name, index) = match s.split_once(':') {
            Some((name, index)) => {
                let index: u16 = index.parse().map_err(|_| format!("device `{s}`: `{index}` is not a u16 index"))?;
                (name, index)
            }
            None => (s, 0),
        };
        let dev = match name.to_ascii_uppercase().as_str() {
            "AUTO" => Dev::Auto,
            "C" | "CPU" => Dev::C,
            "HOST" => Dev::Host,
            "CUDA" => Dev::Cuda(index),

            "TT" | "TENSTORRENT" => Dev::TT(index),
            "VULKAN" | "VK" => Dev::Vulkan(index),
            "OPENCL" | "CL" => Dev::OpenCL(index),
            #[cfg(feature = "wgpu")]
            "WGPU" => Dev::WGPU(index),
            _ => {
                return Err(format!("unknown device `{name}` (expected auto, c, host, cuda, tt, vulkan, opencl or wgpu)"));
            }
        };
        // Devices without an ordinal reject an explicit one: `c:1` must not
        // silently mean `c`.
        if s.contains(':') && matches!(dev, Dev::Auto | Dev::C | Dev::Host) {
            return Err(format!("device `{name}` has no index, got `{s}`"));
        }
        Ok(dev)
    }
}

pub(super) fn lock<'a, T>(pool: Pool, mutex: &'a Mutex<T>) -> std::sync::MutexGuard<'a, T> {
    mutex.lock().unwrap_or_else(|_| panic!("{pool:?} pool lock poisoned by a panicking holder"))
}

pub(super) fn dlock<'a, T>(dev: Dev, mutex: &'a Mutex<T>) -> std::sync::MutexGuard<'a, T> {
    mutex.lock().unwrap_or_else(|_| panic!("{dev:?} device lock poisoned by a panicking holder"))
}

impl Dev {
    /// All currently available devices, triggering lazy init of every
    /// backend (backends that are configured out or whose hardware/driver
    /// is missing contribute nothing). Enumerated once per process:
    /// failed backends are not re-probed (a failed init, e.g. Tenstorrent,
    /// must not be retried), so every later call returns the same set.
    #[must_use]
    pub fn all() -> Vec<Dev> {
        static ALL: std::sync::OnceLock<Vec<Dev>> = std::sync::OnceLock::new();
        ALL.get_or_init(|| {
            let mut out = Vec::new();
            if c::device().is_ok() {
                out.push(Dev::C);
            }
            for i in 0..cuda::device_count() {
                out.push(Dev::Cuda(i));
            }

            for i in 0..tenstorrent::device_count() {
                out.push(Dev::TT(i));
            }
            for i in 0..vulkan::device_count() {
                out.push(Dev::Vulkan(i));
            }
            for i in 0..opencl::device_count() {
                out.push(Dev::OpenCL(i));
            }
            #[cfg(feature = "wgpu")]
            for i in 0..wgpu::device_count() {
                out.push(Dev::WGPU(i));
            }
            out
        })
        .clone()
    }

    /// The memory pool belonging to this device. Pure function — the pool
    /// is always derived from the device, never the reverse.
    #[must_use]
    pub fn pool(self) -> Pool {
        match self {
            Dev::Auto => panic!("Dev::Auto has no pool; resolve it with Dev::auto() first"),
            Dev::C | Dev::Host => Pool::Host,
            Dev::Cuda(i) => Pool::Cuda(i),

            Dev::TT(i) => Pool::TT(i),
            Dev::Vulkan(i) => Pool::Vulkan(i),
            Dev::OpenCL(i) => Pool::OpenCL(i),
            #[cfg(feature = "wgpu")]
            Dev::WGPU(i) => Pool::WGPU(i),
        }
    }

    /// Device info for this device.
    ///
    /// # Errors
    ///
    /// If the device is unavailable (backend disabled or init failed).
    pub fn info(self) -> Result<Arc<DeviceInfo>, ZyxError> {
        match self {
            Dev::Auto => panic!("Dev::Auto has no info; resolve it with Dev::auto() first"),
            Dev::C => Ok(c::device()?.lock().unwrap().info()),
            Dev::Host => panic!("Dev::Host has no device info; it is transfer-only"),
            Dev::Cuda(id) => Ok(dlock(self, cuda::device(id)?).info()),
            Dev::OpenCL(id) => Ok(dlock(self, opencl::device(id)?).info()),

            Dev::TT(id) => Ok(dlock(self, tenstorrent::device(id)?).info()),
            Dev::Vulkan(id) => Ok(dlock(self, vulkan::device(id)?).info()),
            #[cfg(feature = "wgpu")]
            Dev::WGPU(id) => Ok(dlock(self, wgpu::device(id)?).info()),
        }
    }

    /// How much compute is available on the device.
    ///
    /// # Errors
    ///
    /// If the device is unavailable (backend disabled or init failed).
    pub fn free_compute(self) -> Result<u128, ZyxError> {
        match self {
            Dev::Auto => panic!("Dev::Auto has no compute; resolve it with Dev::auto() first"),
            Dev::C => Ok(c::device()?.lock().unwrap().free_compute()),
            Dev::Host => panic!("Dev::Host has no compute; it is transfer-only"),
            Dev::Cuda(id) => Ok(dlock(self, cuda::device(id)?).free_compute()),
            Dev::OpenCL(id) => Ok(dlock(self, opencl::device(id)?).free_compute()),

            Dev::TT(id) => Ok(dlock(self, tenstorrent::device(id)?).free_compute()),
            Dev::Vulkan(id) => Ok(dlock(self, vulkan::device(id)?).free_compute()),
            #[cfg(feature = "wgpu")]
            Dev::WGPU(id) => Ok(dlock(self, wgpu::device(id)?).free_compute()),
        }
    }

    /// Blocks until every piece of work previously submitted to this device
    /// has completed. The barrier a caller needs before trusting a wall-clock
    /// measurement, or before reusing host memory a device may still write.
    ///
    /// Host backends execute synchronously and return immediately. This does
    /// not take the runtime lock: the backend worker owns the device context,
    /// so all that is needed is to wait on its reply.
    ///
    /// # Errors
    ///
    /// If the device is unavailable (backend disabled or init failed), or the
    /// backend reports a failure while draining.
    pub fn synchronize(self) -> Result<(), ZyxError> {
        match self {
            Dev::Auto => panic!("Dev::Auto has no device to synchronize; resolve it with Dev::auto() first"),
            Dev::C | Dev::Host => {
                // Host execution is synchronous: `Plan::replay` returns only
                // after every launch for these devices has already run.
                Ok(())
            }
            Dev::Cuda(id) => {
                let mut device = dlock(self, cuda::device(id)?);
                Ok(device.synchronize()?)
            }
            Dev::OpenCL(_) => todo!("Dev::synchronize for OpenCL"),

            Dev::TT(_) => todo!("Dev::synchronize for Tenstorrent"),
            Dev::Vulkan(_) => todo!("Dev::synchronize for Vulkan"),
            #[cfg(feature = "wgpu")]
            Dev::WGPU(id) => {
                let mut device = dlock(self, wgpu::device(id)?);
                Ok(device.synchronize()?)
            }
        }
    }

    /// Whether buffers on this device use the Tenstorrent tile layout:
    /// 32x32 physical tiles with 16x16 face order. Both the native tt-metal
    /// backend and the metalium backend consume the same layout.
    #[must_use]
    pub const fn is_tt_layout(self) -> bool {
        matches!(self, Dev::TT(_))
    }

    /// Host-staged logical -> physical tile layout transfer. Dispatches to
    /// whichever TT-family backend owns this device.
    pub(crate) fn tilize(
        &self,
        rt: &mut Runtime,
        src: &Arc<Placement>,
        shape: &[Dim],
        dtype: DType,
    ) -> Result<Arc<Placement>, ZyxError> {
        if let Dev::TT(_) = *self {
            return self.tilize_transfer(rt, src, shape, dtype);
        }
        let _ = (rt, src, shape, dtype);
        panic!("tilize: not a TT-layout device: {self:?}");
    }

    /// Host-staged physical tile -> logical layout transfer.
    pub(crate) fn untilize(
        &self,
        rt: &mut Runtime,
        src: &Arc<Placement>,
        shape: &[Dim],
        dtype: DType,
        dst_pool: Pool,
    ) -> Result<Arc<Placement>, ZyxError> {
        if let Dev::TT(_) = *self {
            return self.untilize_transfer(rt, src, shape, dtype, dst_pool);
        }
        let _ = (rt, src, shape, dtype, dst_pool);
        panic!("untilize: not a TT-layout device: {self:?}");
    }

    /// Human-readable device name (e.g. "CUDA", "OpenCL", "C").
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Dev::Auto => "Auto",
            Dev::C => "C",
            Dev::Host => "Host",
            Dev::Cuda(_) => "CUDA",
            Dev::OpenCL(_) => "OpenCL",

            Dev::TT(_) => "Tenstorrent",
            Dev::Vulkan(_) => "Vulkan",
            #[cfg(feature = "wgpu")]
            Dev::WGPU(_) => "WGPU",
        }
    }

    /// Compile a kernel into a device program. Returns a program ID usable with
    /// `launch` and `release`. The `debug_asm` flag controls whether the backend
    /// prints the compiled assembly/source (for `ZYX_DEBUG=16`).
    pub fn compile(self, kernel: &Kernel, debug_asm: bool) -> Result<DeviceProgramId, BackendError> {
        let result = match self {
            Dev::Auto => panic!("Dev::Auto cannot compile; resolve it with Dev::auto() first"),
            Dev::C => c::device().expect("C device unavailable").lock().unwrap().compile(kernel, debug_asm),
            Dev::Host => panic!("Dev::Host cannot compile; it is transfer-only"),
            Dev::Cuda(id) => dlock(self, cuda::device(id).expect("CUDA device unavailable")).compile(kernel, debug_asm),
            Dev::OpenCL(id) => dlock(self, opencl::device(id).expect("OpenCL device unavailable")).compile(kernel, debug_asm),

            Dev::TT(id) => dlock(self, tenstorrent::device(id).expect("TT device unavailable")).compile(kernel, debug_asm),
            Dev::Vulkan(id) => dlock(self, vulkan::device(id).expect("Vulkan device unavailable")).compile(kernel, debug_asm),
            #[cfg(feature = "wgpu")]
            Dev::WGPU(id) => dlock(self, &wgpu::device(id).expect("WGPU device unavailable")).compile(kernel, debug_asm),
        };
        if crate::debug_mask().compile() {
            println!("[{}] compile kernel", self.name());
        }
        result
    }

    /// Free a compiled program and its device resources (pipeline, shader module, etc.).
    pub fn release(self, program_id: DeviceProgramId) {
        match self {
            Dev::Auto => panic!("Dev::Auto cannot release; resolve it with Dev::auto() first"),
            Dev::C => c::device().expect("C device unavailable").lock().unwrap().release(program_id),
            Dev::Host => panic!("Dev::Host cannot release; it holds no programs"),
            Dev::Cuda(id) => dlock(self, cuda::device(id).expect("CUDA device unavailable")).release(program_id),
            Dev::OpenCL(id) => dlock(self, opencl::device(id).expect("OpenCL device unavailable")).release(program_id),

            Dev::TT(id) => dlock(self, tenstorrent::device(id).expect("TT device unavailable")).release(program_id),
            Dev::Vulkan(id) => dlock(self, vulkan::device(id).expect("Vulkan device unavailable")).release(program_id),
            #[cfg(feature = "wgpu")]
            Dev::WGPU(id) => dlock(self, &wgpu::device(id).expect("WGPU device unavailable")).release(program_id),
        }
    }

    /// Timed launch for autotune: returns the kernel's run time in nanos.
    /// The measurement is uncontended — the device's pending work is
    /// submitted and drained before the timed kernel runs solo.
    pub fn launch_timed(self, program_id: DeviceProgramId, args: &[LaunchArg]) -> Result<u64, BackendError> {
        // A kernel always has at least one Param (its output); launching with
        // no args means buffer binding failed upstream — backends would pass
        // garbage param pointers to the driver.
        debug_assert!(!args.is_empty(), "launch_timed with empty args: buffer binding failed upstream");
        // Dry run: skip device execution. Fixed 1s placeholder, never a
        // measurement — autotune winner-picking under dry run is arbitrary
        // (first seed wins) and output buffers hold uninitialized contents.
        if std::env::var("ZYX_DRY_RUN").is_ok() {
            return Ok(1_000_000_000);
        }
        match self {
            Dev::Auto => panic!("Dev::Auto cannot launch; resolve it with Dev::auto() first"),
            Dev::Cuda(id) => dlock(self, cuda::device(id).expect("CUDA device unavailable")).launch_timed(program_id, args),
            Dev::OpenCL(id) => dlock(self, opencl::device(id).expect("OpenCL device unavailable")).launch_timed(program_id, args),
            Dev::C => {
                let pool = self.pool();
                c::device().expect("C device unavailable").lock().unwrap().launch_timed(program_id, pool, args)
            }
            Dev::Host => panic!("Dev::Host cannot launch; it is transfer-only"),
            Dev::Vulkan(id) => dlock(self, vulkan::device(id).expect("Vulkan device unavailable")).launch_timed(program_id, args),

            Dev::TT(id) => dlock(self, tenstorrent::device(id).expect("TT device unavailable")).launch_timed(program_id, args),
            #[cfg(feature = "wgpu")]
            Dev::WGPU(id) => dlock(self, &wgpu::device(id).expect("WGPU device unavailable")).launch_timed(program_id, args),
        }
    }
}

/// Measured copy performance between two memory pools.
///
/// A transfer is modelled as a fixed latency plus a byte-rate term:
/// `latency_ns + bytes / bytes_per_ns`. The two constants come from timing a
/// small and a large copy through the same path the planner uses for real
/// transfers, so the fixed per-transfer cost (worker roundtrip, driver call)
/// and the steady-state bandwidth are both represented.
#[derive(Clone, Copy)]
struct CopySpeed {
    latency_ns: f64,
    bytes_per_ns: f64,
}

impl CopySpeed {
    fn cost_ns(self, bytes: Dim) -> u64 {
        if bytes <= 0 {
            return 0;
        }
        let nanos = self.latency_ns + bytes as f64 / self.bytes_per_ns;
        if nanos <= 0.0 {
            0
        } else if nanos >= u64::MAX as f64 {
            u64::MAX
        } else {
            nanos.ceil() as u64
        }
    }
}

/// Lazy timing table: one `(latency, bandwidth)` entry per ordered pool pair.
/// `None` marks a pair whose copy path could not be measured (for example an
/// unsupported cross-vendor route); extraction charges such a pair an
/// effectively infinite cost so it never chooses a path that would fail.
type CopySpeedTable = Map<(Pool, Pool), Option<CopySpeed>>;

static COPY_SPEED: OnceLock<Mutex<CopySpeedTable>> = OnceLock::new();

/// Transfer cost in nanoseconds between two pools for a `bytes`-sized value.
///
/// Same-pool transfers cost zero (no copy is scheduled). Cross-pool timings
/// are measured once per ordered pool pair on first use: a small copy gives
/// the fixed latency, a large copy gives the incremental byte rate. Under
/// `ZYX_DRY_RUN` no copy is executed and every transfer gets the same fixed
/// placeholder as a timed kernel launch.
#[must_use]
pub(crate) fn copy_cost(src: Pool, dst: Pool, bytes: Dim) -> u64 {
    if src == dst || bytes <= 0 {
        return 0;
    }
    if std::env::var("ZYX_DRY_RUN").is_ok() {
        return 1_000_000_000;
    }
    let table = COPY_SPEED.get_or_init(|| Mutex::new(Map::default()));
    let mut guard = table.lock().expect("copy timing table poisoned");
    let speed = *guard.entry((src, dst)).or_insert_with(|| measure_copy_speed(src, dst));
    match speed {
        Some(speed) => speed.cost_ns(bytes),
        // Unsupported route: still produce a finite cost so the solver can
        // report a plan, but never prefer it over a working path.
        None => u64::MAX / 4,
    }
}

fn copy_supported(src: Pool, dst: Pool) -> bool {
    if src == dst {
        return true;
    }
    match dst {
        Pool::Disk => false,
        Pool::Host => matches!(src, Pool::Host | Pool::Disk | Pool::Cuda(_) | Pool::OpenCL(_) | Pool::TT(_)),
        Pool::Cuda(_) => matches!(src, Pool::Host | Pool::Cuda(_) | Pool::Disk),
        Pool::OpenCL(_) => matches!(src, Pool::Host | Pool::OpenCL(_) | Pool::Disk),
        Pool::Vulkan(_) | Pool::TT(_) => true,
        #[cfg(feature = "wgpu")]
        Pool::WGPU(_) => true,
    }
}

fn measure_copy_speed(src_pool: Pool, dst_pool: Pool) -> Option<CopySpeed> {
    if !copy_supported(src_pool, dst_pool) {
        return None;
    }
    // Disk chunks are read-only file mappings; there is no allocatable disk
    // buffer to benchmark against. Model them as host-memory copies (the
    // mapped pages are read through the same host path).
    let bench_src = if src_pool == Pool::Disk { Pool::Host } else { src_pool };
    if dst_pool == Pool::Disk {
        return None;
    }
    const SMALL: Dim = 4096;
    let mut large = 1024 * 1024;
    while large >= SMALL * 8 {
        let Some((src, dst)) = allocate_pair(bench_src, dst_pool, large) else {
            large /= 4;
            continue;
        };
        // Warm up once so lazy device workers / first-touch mappings are not
        // part of either measurement.
        if copy_to_placement(&src, &dst, large).is_err() {
            return None;
        }
        let small = allocate_pair(bench_src, dst_pool, SMALL)?;
        let mut min_small = u64::MAX;
        for _ in 0..5 {
            let start = Instant::now();
            if copy_to_placement(&small.0, &small.1, SMALL).is_err() {
                return None;
            }
            min_small = min_small.min(start.elapsed().as_nanos() as u64);
        }
        let mut min_large = u64::MAX;
        for _ in 0..3 {
            let start = Instant::now();
            if copy_to_placement(&src, &dst, large).is_err() {
                return None;
            }
            min_large = min_large.min(start.elapsed().as_nanos() as u64);
        }
        let (latency_ns, bytes_per_ns) = if min_large > min_small && large > SMALL {
            let bw = (large - SMALL) as f64 / (min_large - min_small) as f64;
            let lat = (min_small as f64 - SMALL as f64 / bw).max(0.0);
            (lat, bw)
        } else {
            (min_small as f64, large as f64 / min_large.max(1) as f64)
        };
        return Some(CopySpeed { latency_ns, bytes_per_ns });
    }
    None
}

fn allocate_pair(src_pool: Pool, dst_pool: Pool, bytes: Dim) -> Option<(Arc<Placement>, Arc<Placement>)> {
    let make = |pool: Pool| -> Option<Arc<Placement>> {
        let chunk = pool.allocate(bytes).ok()?;
        Some(Arc::new(Placement { shards: vec![Shard { pool, chunk, offset: 0, len: bytes as usize }] }))
    };
    Some((make(src_pool)?, make(dst_pool)?))
}

pub(crate) fn copy_to_placement(src: &Arc<Placement>, dst: &Arc<Placement>, bytes: Dim) -> Result<(), BackendError> {
    let [src_shard] = &src.shards[..] else {
        todo!("copy of multi-shard source placement")
    };
    let [dst_shard] = &dst.shards[..] else {
        todo!("copy of multi-shard destination placement")
    };
    copy_shards(*src_shard, *dst_shard, bytes)
}

/// Copy `bytes` from `src_shard` to `dst_shard`, honoring each shard's byte
/// offset. The placements are borrowed as shards so no ownership release runs.
pub(crate) fn copy_shards(src_shard: Shard, dst_shard: Shard, bytes: Dim) -> Result<(), BackendError> {
    let src_owned = ManuallyDrop::new(Placement { shards: vec![src_shard] });
    let dst_owned = ManuallyDrop::new(Placement { shards: vec![dst_shard] });
    // SAFETY: `ManuallyDrop` is repr(transparent); the references never escape
    // this call and the inner Placement is never dropped here.
    let src = unsafe { &*(&src_owned as *const ManuallyDrop<Placement>).cast::<Placement>() };
    let dst = unsafe { &*(&dst_owned as *const ManuallyDrop<Placement>).cast::<Placement>() };
    match dst_shard.pool {
        Pool::Host => host::copy(src, dst, bytes),
        Pool::Cuda(id) => {
            let device = cuda::device(id)?;
            let dev = dlock(Dev::Cuda(id), device);
            dev.copy(src, dst, bytes)
        }
        Pool::OpenCL(id) => {
            let device = opencl::device(id)?;
            let dev = dlock(Dev::OpenCL(id), device);
            dev.copy(src, dst, bytes)
        }
        Pool::Vulkan(id) => {
            let device = vulkan::device(id)?;
            let dev = dlock(Dev::Vulkan(id), device);
            dev.copy(src, dst, bytes)
        }
        Pool::TT(id) => {
            let device = tenstorrent::device(id)?;
            let dev = dlock(Dev::TT(id), device);
            dev.copy(src, dst, bytes)
        }
        Pool::Disk => todo!("copy into the disk pool"),
        #[cfg(feature = "wgpu")]
        Pool::WGPU(id) => {
            let device = wgpu::device(id)?;
            let mut dev = dlock(Dev::WGPU(id), &device);
            dev.copy(src, dst, bytes)
        }
    }
}

impl Pool {
    /// Whether this pool stores Tenstorrent tile-layout bytes.
    #[must_use]
    pub const fn is_tt_layout(self) -> bool {
        self.tt_layout_device().is_some()
    }

    /// The device that owns this tile-layout pool, if any.
    #[must_use]
    pub const fn tt_layout_device(self) -> Option<Dev> {
        match self {
            Pool::TT(id) => Some(Dev::TT(id)),
            _ => None,
        }
    }

    /// Canonical reserved size for a request on this pool.
    pub(super) fn reserved_size(self, bytes: usize) -> usize {
        match self {
            Pool::Vulkan(_) => (bytes + 3) & !3,
            #[cfg(feature = "wgpu")]
            Pool::WGPU(_) => wgpu::reserved_size(bytes),
            _ => bytes,
        }
    }

    /// Physical allocation for one fresh chunk; called by the shared pool.
    pub(super) fn alloc_buffer(
        self,
        ctx: &mut MemCtx,
        bytes: usize,
        free_bytes: &Arc<AtomicU64>,
    ) -> Result<Buffer, BackendError> {
        if !matches!(self, Pool::Cuda(_)) && bytes as u64 > free_bytes.load(Ordering::SeqCst) {
            return Err(BackendError { status: ErrorStatus::MemoryAllocation, context: "OOM".into() });
        }
        match (self, ctx) {
            (Pool::Cuda(_), MemCtx::Cuda(c)) => cuda::alloc_buffer(c, bytes, free_bytes).map(Buffer::Cuda),
            (Pool::OpenCL(_), MemCtx::OpenCl(c)) => opencl::alloc_buffer(c, bytes).map(Buffer::OpenCl),
            (Pool::Vulkan(_), MemCtx::Vulkan(c)) => vulkan::alloc_buffer(c, bytes).map(Buffer::Vulkan),
            #[cfg(feature = "wgpu")]
            (Pool::WGPU(_), MemCtx::Wgpu(c)) => wgpu::alloc_buffer(c, bytes).map(Buffer::Wgpu),
            (Pool::Host, MemCtx::Host) => Ok(Buffer::Host(host::alloc_buffer(bytes))),
            (Pool::TT(_), MemCtx::TT) => tenstorrent::alloc_buffer(bytes).map(Buffer::TT),
            _ => unreachable!("pool {self:?} allocated with the wrong backend memory context"),
        }
    }

    /// Physical destruction of a chunk removed from the shared pool.
    pub(super) fn free_buffer(self, ctx: &mut MemCtx, buffer: Buffer) {
        match (ctx, buffer) {
            (MemCtx::Cuda(c), Buffer::Cuda(b)) => cuda::free_buffer(c, b),
            (MemCtx::OpenCl(c), Buffer::OpenCl(b)) => opencl::free_buffer(c, b),
            (MemCtx::Vulkan(c), Buffer::Vulkan(b)) => vulkan::free_buffer(c, b),
            #[cfg(feature = "wgpu")]
            (MemCtx::Wgpu(c), Buffer::Wgpu(b)) => wgpu::free_buffer(c, b),
            (_, Buffer::Host(_)) | (_, Buffer::TT(_)) => {}
            _ => unreachable!("buffer freed with the wrong backend memory context"),
        }
    }

    /// Drain device work before cached buffers are destroyed on dispose/OOM.
    pub(super) fn sync_for_free(self, ctx: &mut MemCtx) {
        match (self, ctx) {
            (Pool::Cuda(_), MemCtx::Cuda(c)) => cuda::sync_for_free(c),
            (Pool::OpenCL(_), MemCtx::OpenCl(c)) => opencl::sync_for_free(c),
            (Pool::Vulkan(_), MemCtx::Vulkan(_)) | (Pool::Host, MemCtx::Host) | (Pool::TT(_), MemCtx::TT) => {}
            #[cfg(feature = "wgpu")]
            (Pool::WGPU(_), MemCtx::Wgpu(_)) => {}
            _ => unreachable!("pool {self:?} synced with the wrong backend memory context"),
        }
    }

    /// Allocate a buffer. Lazily initializes the pool (and its device worker, if any).
    pub fn allocate(self, bytes: Dim) -> Result<ChunkId, BackendError> {
        let free = self.free_bytes();
        let (result, name) = match self {
            Pool::Host => (lock(self, host::pool()).allocate(bytes), "host"),
            Pool::Disk => todo!("disk is not allocatable"),
            Pool::Cuda(id) => (lock(self, cuda::pool(id)?).allocate(bytes), "cuda"),
            Pool::OpenCL(id) => (lock(self, opencl::pool(id)?).allocate(bytes), "opencl"),
            Pool::Vulkan(id) => (lock(self, vulkan::pool(id)?).allocate(bytes), "vulkan"),

            Pool::TT(id) => (lock(self, tenstorrent::pool(id)?).allocate(bytes), "tenstorrent"),
            #[cfg(feature = "wgpu")]
            Pool::WGPU(id) => (lock(self, wgpu::pool(id)?).allocate(bytes), "wgpu"),
        };
        if let Ok(buffer_id) = &result {
            if crate::debug_mask().memory() {
                println!("[{name}] allocate {bytes} -> {buffer_id:?} (free {free} B)");
            }
        } else {
            eprintln!("[{name}] allocate FAILED {bytes} -> free {free} B");
        }
        result
    }

    /// Insert an already-filled host buffer into the pool. Only valid for
    /// [`Pool::Host`]; any other pool is a programming error and panics.
    pub fn insert_host(self, buf: Box<[u8]>) -> ChunkId {
        match self {
            Pool::Host => lock(self, host::pool()).insert(buf),
            _ => unreachable!("Pool::insert is only valid for the host pool, got {self:?}"),
        }
    }

    /// Map a slice of a file on disk into the disk pool. Only valid for
    /// [`Pool::Disk`]; any other pool is a programming error and panics.
    pub fn disk_buffer_from_path(self, bytes: Dim, path: &std::path::Path, offset_bytes: u64) -> ChunkId {
        match self {
            Pool::Disk => lock(self, disk::pool()).buffer_from_path(bytes, path, offset_bytes),
            _ => unreachable!("Pool::disk_buffer_from_path is only valid for the disk pool, got {self:?}"),
        }
    }

    /// Put a buffer into the free list for stable-address reuse. Frees
    /// nothing; VRAM is reclaimed only by [`Pool::dispose`].
    pub fn release(self, buffer_id: ChunkId) {
        if crate::debug_mask().memory() {
            println!("[{self:?}] release {buffer_id:?}");
        }
        match self {
            Pool::Cuda(id) => {
                if let Ok(pool) = cuda::pool(id) {
                    lock(self, pool).release(buffer_id);
                }
            }
            Pool::Host => lock(self, host::pool()).release(buffer_id),
            Pool::Disk => lock(self, disk::pool()).release(buffer_id),
            Pool::OpenCL(id) => {
                if let Ok(pool) = opencl::pool(id) {
                    lock(self, pool).release(buffer_id);
                }
            }
            Pool::Vulkan(id) => {
                if let Ok(pool) = vulkan::pool(id) {
                    lock(self, pool).release(buffer_id);
                }
            }

            Pool::TT(id) => {
                if let Ok(pool) = tenstorrent::pool(id) {
                    lock(self, pool).release(buffer_id);
                }
            }
            #[cfg(feature = "wgpu")]
            Pool::WGPU(id) => {
                // Free must not race unsubmitted launches that still use the
                // buffer.
                if wgpu::flush_pending(id).is_ok()
                    && let Ok(pool) = wgpu::pool(id)
                {
                    lock(self, &pool).release(buffer_id);
                }
            }
        }
    }

    /// Free all buffers in the free list at once (hard sync first). The
    /// only VRAM reclamation; every released id becomes invalid.
    pub fn dispose(self) {
        match self {
            Pool::Host => lock(self, host::pool()).dispose(),
            Pool::Disk => {}
            Pool::Cuda(id) => {
                if let Ok(pool) = cuda::pool(id) {
                    lock(self, pool).dispose();
                }
            }
            Pool::OpenCL(id) => {
                if let Ok(pool) = opencl::pool(id) {
                    lock(self, pool).dispose();
                }
            }
            Pool::Vulkan(id) => {
                if let Ok(pool) = vulkan::pool(id) {
                    lock(self, pool).dispose();
                }
            }

            Pool::TT(id) => {
                if let Ok(pool) = tenstorrent::pool(id) {
                    lock(self, pool).dispose();
                }
            }
            #[cfg(feature = "wgpu")]
            Pool::WGPU(id) => {
                if let Ok(pool) = wgpu::pool(id) {
                    lock(self, &pool).dispose();
                }
            }
        }
    }

    pub fn free_bytes(self) -> Dim {
        match self {
            Pool::Host => lock(self, host::pool()).free_bytes(),
            Pool::Disk => lock(self, disk::pool()).free_bytes(),
            Pool::Cuda(id) => cuda::pool(id).map(|p| lock(self, p).free_bytes()).unwrap_or(0),
            Pool::OpenCL(id) => opencl::pool(id).map(|p| lock(self, p).free_bytes()).unwrap_or(0),
            Pool::Vulkan(id) => vulkan::pool(id).map(|p| lock(self, p).free_bytes()).unwrap_or(0),

            Pool::TT(id) => tenstorrent::pool(id).map(|p| lock(self, p).free_bytes()).unwrap_or(0),
            #[cfg(feature = "wgpu")]
            Pool::WGPU(id) => wgpu::pool(id).map(|p| lock(self, &p).free_bytes()).unwrap_or(0),
        }
    }

    pub fn pool_to_host(self, src: ChunkId, dst: &mut [u8]) -> Result<(), BackendError> {
        match self {
            Pool::Host => lock(self, host::pool()).pool_to_host(src, dst),
            Pool::Disk => lock(self, disk::pool()).pool_to_host(src, dst),
            Pool::Cuda(id) => lock(self, cuda::pool(id)?).pool_to_host(src, dst),
            Pool::OpenCL(id) => lock(self, opencl::pool(id)?).pool_to_host(src, dst),
            Pool::Vulkan(id) => lock(self, vulkan::pool(id)?).pool_to_host(src, dst),

            Pool::TT(id) => lock(self, tenstorrent::pool(id)?).pool_to_host(src, dst),
            #[cfg(feature = "wgpu")]
            Pool::WGPU(id) => {
                wgpu::flush_pending(id)?;
                lock(self, wgpu::pool(id)?).pool_to_host(src, dst)
            }
        }
    }

    /// Raw pointer to a pool buffer's memory, for writing staging data
    /// directly into a buffer (host-pool staging buffers only).
    pub fn buffer_ptr_mut(self, buffer_id: ChunkId) -> *mut u8 {
        match self {
            Pool::Host => lock(self, host::pool()).buffer_ptr_mut(buffer_id),
            // Device buffers are not CPU-addressable; staging writes go
            // through Pool::Host buffers only.
            Pool::Disk => todo!("disk buffers have no staging pointer"),
            Pool::Cuda(_) => todo!("cuda buffers have no staging pointer"),
            Pool::OpenCL(_) => todo!("opencl buffers have no staging pointer"),
            Pool::Vulkan(_) => todo!("vulkan buffers have no staging pointer"),

            Pool::TT(_) => todo!("TT buffers have no staging pointer"),
            #[cfg(feature = "wgpu")]
            Pool::WGPU(_) => todo!("wgpu buffers have no staging pointer"),
        }
    }
}

/// Process-wide backend config, parsed once from `$XDG_CONFIG_HOME/zyx/config.json`
/// (else `~/.config/zyx/config.json`) on first access. Missing or unparsable
/// file means defaults.
pub(crate) fn config() -> &'static Config {
    static CONFIG: std::sync::OnceLock<Config> = std::sync::OnceLock::new();
    CONFIG.get_or_init(load_config_file)
}

impl Config {
    /// Leave exactly `dev` available: every other backend is configured out,
    /// and a device with an ordinal keeps only that ordinal.
    ///
    /// This is the `ZYX_DEV` override, applied on top of the config file.
    fn select_only(&mut self, dev: Dev) {
        self.c.enabled = false;
        self.cuda.device_ids = Some(Vec::new());
        self.opencl.platform_ids = Some(Vec::new());
        self.vulkan.device_ids = Some(Vec::new());

        {
            self.tenstorrent.device_ids = Some(Vec::new());
        }
        #[cfg(feature = "wgpu")]
        {
            self.wgpu.enabled = false;
        }
        match dev {
            // The caller does not narrow for `auto` (it means "first
            // available"), so it cannot arrive here.
            Dev::Auto => unreachable!("select_only: `auto` narrows nothing"),
            Dev::C => self.c.enabled = true,
            // Always available, never enumerated: nothing to enable.
            Dev::Host => {}
            Dev::Cuda(i) => self.cuda.device_ids = Some(vec![i32::from(i)]),

            Dev::TT(i) => self.tenstorrent.device_ids = Some(vec![i32::from(i)]),
            Dev::Vulkan(i) => self.vulkan.device_ids = Some(vec![i32::from(i)]),
            Dev::OpenCL(i) => self.opencl.platform_ids = Some(vec![usize::from(i)]),
            // WGPU selects by being enabled only; it has no ordinal filter, so
            // a non-zero index would silently mean device 0 — reject it.
            #[cfg(feature = "wgpu")]
            Dev::WGPU(i) => {
                assert_eq!(i, 0, "ZYX_DEV: wgpu has no ordinal filter, got wgpu:{i}");
                self.wgpu.enabled = true;
            }
        }
    }
}

/// Read the backend config file (same search `Runtime::initialize_backends`
/// used to do). Missing or unparsable file means defaults.
fn load_config_file() -> Config {
    use std::path::PathBuf;
    let debug = debug_backends();
    let config_file = std::env::var_os("XDG_CONFIG_HOME")
        .and_then(|path| {
            let path = PathBuf::from(path);
            if path.is_absolute() { Some(path) } else { None }
        })
        .or_else(|| std::env::home_dir().map(|home| home.join(".config")))
        .map(|path| path.join("zyx/config.json"))
        .and_then(|path| std::fs::read_to_string(&path).ok());
    let mut config = config_file
        .and_then(|file| {
            DeJson::deserialize_json(&file)
                .map_err(|e| {
                    if debug {
                        println!("Failed to parse config.json, {e}");
                    }
                })
                .ok()
        })
        .inspect(|_| {
            if debug {
                println!("Device config successfully read and parsed.");
            }
        })
        .unwrap_or_else(|| {
            if debug {
                println!("Failed to get device config, using defaults.");
            }
            Config::default()
        });
    // `ZYX_DEV` is applied on top of the file, so a run can target one device
    // without editing the config (`ZYX_DEV=cuda:0`). A bad value is loud:
    // silently falling back would run on the wrong hardware.
    if let Ok(dev) = std::env::var("ZYX_DEV") {
        let dev: Dev = dev.parse().unwrap_or_else(|e| panic!("ZYX_DEV: {e}"));
        if debug {
            println!("ZYX_DEV override: {dev:?}");
        }
        if dev != Dev::Auto {
            config.select_only(dev);
        }
    }
    config
}

/// Whether backend debug printing is enabled (`ZYX_DEBUG` device bit).
pub(crate) fn debug_backends() -> bool {
    crate::debug_mask().dev()
}

/// Autotune config from the backend config file.
/// Falls back to `BeamSearch::new()` defaults when the file is missing or
/// unparsable — the same values `Runtime` used before lazy init existed.
pub(crate) fn autotune_config() -> crate::kernel::autotune::BeamSearch {
    config().autotune.clone()
}

#[derive(Debug, Clone)]
pub enum LaunchArg {
    /// A placed value's live region: the backend offsets the chunk's raw
    /// pointer by `offset` and touches `len` bytes. Plain data — dropping
    /// it releases nothing, so workers can hold it freely (no last-clone
    /// trap). Read off the single shard at construction; multi-shard
    /// launches are later work.
    Buffer { chunk: ChunkId, offset: usize, len: usize },
    /// A scalar value for a `Param { kind: Variable }`. Used both as a kernel
    /// param and (via group-index lengths) to derive the grid size host-side.
    Variable(Constant),
}

/// Per-gws-axis launch size for a compiled kernel. Backends store one of these
/// per gws axis at compile time and derive the actual grid at launch from it +
/// the bound `args`. See AGENTS.md "gws (Global Work Size)".
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum GwsDim {
    /// The group length is an `Op::Const`; use this size directly.
    Const(Dim),
    /// The group length is an `Op::Param { kind: Variable }`; read
    /// `args[ordinal]`, which must be a `LaunchArg::Variable`, and take its
    /// value (`Constant::as_dim()`).
    Param(usize),
    /// The group length is a dim *expression* (e.g. an inferred reshape dim):
    /// a unary op over a recursively-evaluable group dim.
    Unary { x: Box<GwsDim>, uop: UOp },
    /// The group length is a dim *expression* (e.g. an inferred reshape dim):
    /// a binary op over two recursively-evaluable group dims.
    Binary { x: Box<GwsDim>, y: Box<GwsDim>, bop: BOp },
    /// The group length is a value-preserving cast of a dim expression (e.g.
    /// a `Variable` param cast to `IDX_T`).
    Cast { x: Box<GwsDim>, dtype: DType },
}

impl GwsDim {
    /// Evaluate to the concrete grid extent. `param` resolves a variable
    /// ordinal (same mapping as compile-time `Param` ordinals) to its value.
    #[must_use]
    pub fn eval(&self, param: &mut dyn FnMut(usize) -> Dim) -> Dim {
        match self {
            GwsDim::Const(d) => *d,
            GwsDim::Param(ordinal) => param(*ordinal),
            GwsDim::Unary { x, uop } => Constant::unary(Constant::idx(x.eval(param)), *uop)
                .as_dim()
                .expect("gws expression evaluated to a non-integer dim"),
            GwsDim::Binary { x, y, bop } => {
                let xv = Constant::idx(x.eval(param));
                let yv = Constant::idx(y.eval(param));
                Constant::binary(xv, yv, *bop).as_dim().expect("gws expression evaluated to a non-integer dim")
            }
            GwsDim::Cast { x, dtype } => {
                Constant::idx(x.eval(param)).cast(*dtype).as_dim().expect("cast gws expression evaluated to a non-integer dim")
            }
        }
    }
}

/// Walk the kernel's `Op::Index` ops and return one `GwsDim` per gws axis.
///
/// Each group length `op_id` is a dim expression over `Op::Const` and
/// `Op::Param { kind: Variable }` leaves, composed freely from
/// unary/binary/cast/load ops (`Const` → `Const`, `Param { Variable }` →
/// `Param`, and likewise for the composite ops); anything else is unreachable.
///
/// Constant group lengths are validated against `max_grid_dims` (the device's
/// per-axis max grid extent, `DeviceInfo::max_global_work_dims`); a constant
/// group length that exceeds the device limit is a compilation error. Symbolic
/// (param-backed) lengths cannot be checked here — backends must check the
/// evaluated grid extents before launching.
///
/// The returned extents are therefore expressions, not sizes: the numeric grid
/// exists only once the launch args are known, which is why a benchmark row
/// records the grid per launch rather than deriving it from the IR. Local
/// (block) extents are different: `RangeKind::Local(u32)` carries a static
/// length, so block dims *are* in the IR.
pub(crate) fn gws_from_kernel(kernel: &Kernel, max_grid_dims: &[Dim]) -> Result<Vec<GwsDim>, BackendError> {
    // Head-order position of every `Op::Param`, matching the arg ordering.
    let mut param_ordinal: Map<OpId, usize> = Map::with_hasher(BuildHasherDefault::<FHasher>::new());
    let mut param_idx = 0usize;
    let mut op_id = kernel.head;
    while !op_id.is_null() {
        if matches!(kernel.ops[op_id].op, Op::Param { .. }) {
            param_ordinal.insert(op_id, param_idx);
            param_idx += 1;
        }
        op_id = kernel.next_op(op_id);
    }

    fn conv(kernel: &Kernel, len: OpId, ordinals: &Map<OpId, usize>) -> GwsDim {
        match &kernel.ops[len].op {
            Op::Const(c) => GwsDim::Const(c.as_dim().unwrap()),
            Op::Param { kind: ParamKind::Variable, .. } => GwsDim::Param(ordinals[&len]),
            Op::Unary { x, uop } => GwsDim::Unary { x: Box::new(conv(kernel, *x, ordinals)), uop: *uop },
            Op::Binary { x, y, bop } => {
                GwsDim::Binary { x: Box::new(conv(kernel, *x, ordinals)), y: Box::new(conv(kernel, *y, ordinals)), bop: *bop }
            }
            // A load moves a value from global to local address space — it
            // never changes the value, so for length purposes it passes its
            // source through. Lengths only bottom out in `Param { Variable }`
            // leaves; a load from a buffer would be runtime data, not a dim.
            Op::Load { src, .. } => match &kernel.ops[*src].op {
                Op::Param { kind: ParamKind::Variable, .. } => GwsDim::Param(ordinals[src]),
                ref op => unreachable!("group length load from non-variable storage, got {op:?}"),
            },
            Op::Cast { x, dtype } => GwsDim::Cast { x: Box::new(conv(kernel, *x, ordinals)), dtype: *dtype },
            ref op => unreachable!("group length must be a dim over Const/Param Variable, got {op:?}"),
        }
    }

    let mut gws = Vec::new();
    let mut op_id = kernel.head;
    let mut steps_op_id = 0usize;
    while !op_id.is_null() {
        steps_op_id += 1;
        if steps_op_id > 250_000 {
            panic!("gws_from_kernel did not finish in 250000 steps");
        }
        if let Op::Range { axis, kind: RangeKind::Group(len) } = kernel.ops[op_id].op {
            let gdim = conv(kernel, len, &param_ordinal);
            let axis = axis as usize;
            if let GwsDim::Const(c) = gdim
                && let Some(&max) = max_grid_dims.get(axis)
                && c > max
            {
                return Err(BackendError {
                    status: ErrorStatus::KernelCompilation,
                    context: format!("grid dim {axis} {c} exceeds device max {max}").into(),
                });
            }
            if gws.len() <= axis {
                gws.resize(axis + 1, GwsDim::Const(1));
            }
            gws[axis] = gdim;
        }
        op_id = kernel.next_op(op_id);
    }
    Ok(gws)
}

impl From<usize> for ChunkId {
    fn from(value: usize) -> Self {
        ChunkId(value as u64)
    }
}

impl From<ChunkId> for usize {
    fn from(value: ChunkId) -> Self {
        value.0 as usize
    }
}

impl SlabId for ChunkId {
    const ZERO: Self = Self(0);
    const NULL: Self = Self(u64::MAX);

    fn inc(&mut self) {
        self.0 += 1;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, DeBin, SerBin)]
pub struct DeviceProgramId(u32);

impl From<usize> for DeviceProgramId {
    fn from(value: usize) -> Self {
        DeviceProgramId(u32::try_from(value).unwrap())
    }
}

impl From<DeviceProgramId> for usize {
    fn from(value: DeviceProgramId) -> Self {
        value.0 as usize
    }
}

impl SlabId for DeviceProgramId {
    const ZERO: Self = Self(0);
    const NULL: Self = Self(u32::MAX);

    fn inc(&mut self) {
        self.0 += 1;
    }
}

/// Globally unique program identifier: the owning device plus the
/// program id within that device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub struct ProgramId {
    pub dev: Dev,
    pub program_id: DeviceProgramId,
}

impl ProgramId {
    pub const NULL: Self = Self { dev: Dev::Auto, program_id: DeviceProgramId(u32::MAX) };
}

impl From<ProgramId> for usize {
    fn from(value: ProgramId) -> Self {
        value.program_id.0 as usize
    }
}

impl From<libloading::Error> for BackendError {
    fn from(value: libloading::Error) -> Self {
        BackendError { status: ErrorStatus::Initialization, context: value.to_string().into() }
    }
}

/// Device configuration
#[cfg_attr(feature = "py", pyo3::pyclass)]
#[derive(DeJson, Debug, Default)]
#[nserde(default)]
pub struct Config {
    /// Kernel autotune configuration
    pub autotune: crate::kernel::autotune::BeamSearch,
    /// C/Clang backend configuration
    pub c: c::CConfig,
    /// CUDA configuration
    pub cuda: cuda::CUDAConfig,
    /// `OpenCL` configuration
    pub opencl: opencl::OpenCLConfig,
    /// Tenstorrent configuration
    pub tenstorrent: tenstorrent::TTConfig,
    // Vulkan configuration
    pub vulkan: vulkan::VulkanConfig,
    /// WGSL configuration
    #[cfg(feature = "wgpu")]
    pub wgpu: wgpu::WGPUConfig,
}

/// Per-dtype capability bitmask — one bit per unary/binary operation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub struct DTypeCapability(u64);

impl DTypeCapability {
    /// No operations supported.
    pub const ZERO: Self = Self(0);
}

macro_rules! op_cap {
    ($name:ident, $bit:expr, $method:ident) => {
        pub const $name: Self = Self(1u64 << $bit);
        pub fn $method(&self) -> bool {
            self.0 & Self::$name.0 != 0
        }
    };
}

impl std::ops::BitOr for DTypeCapability {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

#[allow(missing_docs)]
impl DTypeCapability {
    op_cap!(NEG, 0, neg);
    op_cap!(BITNOT, 1, bitnot);
    op_cap!(EXP, 2, exp);
    op_cap!(EXP2, 3, exp2);
    op_cap!(LN, 4, ln);
    op_cap!(LOG2, 5, log2);
    op_cap!(RECIPROCAL, 6, reciprocal);
    op_cap!(SQRT, 7, sqrt);
    op_cap!(SIN, 8, sin);
    op_cap!(COS, 9, cos);
    op_cap!(FLOOR, 10, floor);
    op_cap!(TRUNC, 11, trunc);
    op_cap!(ABS, 12, abs);
    op_cap!(ADD, 13, add);
    op_cap!(SUB, 14, sub);
    op_cap!(MUL, 15, mul);
    op_cap!(DIV, 16, div);
    op_cap!(POW, 17, pow);
    op_cap!(MOD, 18, r#mod);
    op_cap!(CMPLT, 19, cmplt);
    op_cap!(CMPGT, 20, cmpgt);
    op_cap!(MAX, 21, max);
    op_cap!(OR, 22, or);
    op_cap!(AND, 23, and);
    op_cap!(BITXOR, 24, bitxor);
    op_cap!(BITOR, 25, bitor);
    op_cap!(BITAND, 26, bitand);
    op_cap!(BITSHIFTLEFT, 27, bitshiftleft);
    op_cap!(BITSHIFTRIGHT, 28, bitshiftright);
    op_cap!(NOTEQ, 29, noteq);
    op_cap!(EQ, 30, eq);
    // Value conversion (`Op::Cast`, `Op::Bitcast`) in either direction.
    op_cap!(CAST, 31, cast);
    // Load/store/constant/parameter/composite movement: the dtype can be
    // materialized in memory, but not necessarily computed on.
    op_cap!(STORAGE, 32, storage);
    op_cap!(ROUND_NEVEN, 33, round_neven);

    #[must_use]
    pub const fn all() -> Self {
        Self(u64::MAX)
    }

    #[must_use]
    pub const fn none() -> Self {
        Self(0)
    }

    #[must_use]
    pub fn any(&self) -> bool {
        self.0 != 0
    }

    #[must_use]
    pub fn invert(&self) -> Self {
        Self(!self.0)
    }

    #[must_use]
    pub fn exclude(&self, capability: DTypeCapability) -> Self {
        Self(self.0 & !capability.0)
    }

    #[must_use]
    pub fn include(&self, capability: DTypeCapability) -> Self {
        Self(self.0 | capability.0)
    }

    /// Whether every bit in `required` is present.
    #[must_use]
    pub const fn contains(&self, required: Self) -> bool {
        self.0 & required.0 == required.0
    }
}

/// Axis a lane bit-field contributes to, in a fragment's own coordinate
/// space (row = first axis of the view, column = second).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub enum FragAxis {
    /// Row of the operand view.
    Row,
    /// Column of the operand view.
    Col,
}

/// One bit-field of the lane id, contributing a stride to one axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub struct FragField {
    /// Axis this field feeds.
    pub axis: FragAxis,
    /// Low bit of the lane id the field reads.
    pub shift: u8,
    /// Width of the field in bits.
    pub width: u8,
    /// Element stride per step of the field.
    pub stride: i16,
}

/// How one operand's fragment is distributed over a warp: data, never code.
///
/// The lane id builds a `(row, col)` pair from the fields
/// (`axis += ((lane >> shift) & mask) * stride`), and register slot `i` then
/// lands at `(row + slots[i].0, col + slots[i].1)`. Both CUDA's `mma.sync`
/// and AMD's MFMA/WMMA layouts are bit-field decompositions of the lane id,
/// so one variant table covers every instruction without per-variant logic.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub struct FragMap {
    /// Lane bit-fields, summed per axis.
    pub fields: Vec<FragField>,
    /// Per-register-slot `(row, col)` offsets, in the order codegen expects.
    pub slots: Vec<(i16, i16)>,
}

/// One tensor-core instruction a device can execute: geometry, dtypes, layout
/// and the operand fragment maps. The per-instruction emission (the actual
/// intrinsic) stays in each codegen, keyed by the same `(dims, layout, dtype)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, SerBin, DeBin)]
pub struct MMAVariant {
    /// Fragment geometry.
    pub dims: MMADims,
    /// Operand layout.
    pub layout: MMALayout,
    /// Instruction dtype combo (operands and accumulator).
    pub dtype: MMADType,
    /// Left operand element dtype (must match `dtype`).
    pub a_dtype: DType,
    /// Right operand element dtype (must match `dtype`).
    pub b_dtype: DType,
    /// Accumulator element dtype (must match `dtype`).
    pub c_dtype: DType,
    /// Left operand, `M x K`.
    pub a: FragMap,
    /// Right operand, addressed as `N x K`: each lane reads one `n` and a
    /// pair of neighbouring `k` (row = n, column = k).
    pub b: FragMap,
    /// Accumulator, `M x N`.
    pub c: FragMap,
}

/// Hardware information needed for applying optimizations
#[derive(Debug, Default, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceInfo {
    /// Device compute in flops
    pub compute: u128,
    /// Biggest kernel dimensions
    pub max_global_work_dims: Vec<Dim>,
    /// Maximum local work size threads
    pub max_local_threads: u32,
    /// Maximum local work size dimensions
    pub max_local_work_dims: Vec<u32>,
    /// Preferred vector size in bytes
    pub preferred_vector_size: u8,
    /// Local memory size in bytes
    pub local_mem_size: Dim,
    /// private memory size in bytes
    pub max_register_bytes: Dim,
    /// Does this hardware have tensor cores?
    pub tensor_cores: bool,
    /// Warp size
    pub warp_size: u16,
    /// Compute capability as [major, minor] (e.g. [7, 5] = sm_75).
    /// [0, 0] on devices without NVIDIA-style compute capability.
    pub cc: [i32; 2],
    /// Per-dtype operation capabilities. Partial masks mean those specific
    /// ops lack native support; a full NONE means the dtype is unusable on
    /// this device — its codegen rejects it outright (e.g. `todo!()` on the
    /// cast). A working emulation means the dtype is NOT NONE (bf16 through
    /// `cuda_bf16.h` on pre-sm80 CUDA is still usable).
    pub dtype_capability: [DTypeCapability; DType::N_DTYPES],
    /// Whether the device has a native exp2 instruction
    pub has_native_exp2: bool,
    /// Supported vector lengths for loads/stores/compute
    pub supported_vec_lens: Vec<u8>,
    /// Maximum vector nesting depth the device lowers natively:
    /// 0 = no vectors, 1 = flat vectors, 2 = vectors of vectors (tiles)
    pub vector_depth: u8,
    /// Whether this device is a Tenstorrent Tensix accelerator
    pub tenstorrent: bool,
    /// Native tile shape [x, y] for tile-based (SIMD) accelerators
    pub tile: [Dim; 2],
    /// Supported tile sizes [x, y] for tile-based accelerators (empty = no tile support)
    pub tile_sizes: Vec<[Dim; 2]>,
    /// Tensor-core instruction variants this device executes (empty = no
    /// tensor core support). Defined by each backend: it is hardware
    /// description, so the fragment maps live here, not in a pass.
    pub mma_variants: Vec<MMAVariant>,
    /// Number of hardware circular buffers (Tenstorrent: CB0-CB31 = 32).
    /// This is an architectural count and does not depend on the CB page
    /// size (2KB vs 4KB tiles); page size constrains L1 budget, not count.
    /// Zero on devices without circular buffers.
    pub num_circular_buffers: u32,
    /// Whether the C backend was compiled with OpenMP support.
    /// Only meaningful for the C device; false everywhere else.
    pub has_openmp: bool,
    /// Hardware name as the backend reports it (the CUDA/OpenCL/Vulkan device
    /// name, `C` or `Tenstorrent` elsewhere). Perf assertions key on this.
    pub name: Box<str>,
}

// `Box<str>` is not serialized by nanoserde's blanket `Box<T>` impl (`str` has
// no `SerBin`), so the record is written field by field in declaration order,
// with the name as a length-prefixed UTF-8 string (the same bytes a `String`
// writes).
impl SerBin for DeviceInfo {
    fn ser_bin(&self, output: &mut Vec<u8>) {
        self.compute.ser_bin(output);
        self.max_global_work_dims.ser_bin(output);
        self.max_local_threads.ser_bin(output);
        self.max_local_work_dims.ser_bin(output);
        self.preferred_vector_size.ser_bin(output);
        self.local_mem_size.ser_bin(output);
        self.max_register_bytes.ser_bin(output);
        self.tensor_cores.ser_bin(output);
        self.warp_size.ser_bin(output);
        self.cc.ser_bin(output);
        self.dtype_capability.ser_bin(output);
        self.has_native_exp2.ser_bin(output);
        self.supported_vec_lens.ser_bin(output);
        self.vector_depth.ser_bin(output);
        self.tenstorrent.ser_bin(output);
        self.tile.ser_bin(output);
        self.tile_sizes.ser_bin(output);
        self.mma_variants.ser_bin(output);
        self.num_circular_buffers.ser_bin(output);
        self.has_openmp.ser_bin(output);
        self.name.to_string().ser_bin(output);
    }
}

impl DeBin for DeviceInfo {
    fn de_bin(offset: &mut usize, bytes: &[u8]) -> Result<Self, DeBinErr> {
        Ok(Self {
            compute: DeBin::de_bin(offset, bytes)?,
            max_global_work_dims: DeBin::de_bin(offset, bytes)?,
            max_local_threads: DeBin::de_bin(offset, bytes)?,
            max_local_work_dims: DeBin::de_bin(offset, bytes)?,
            preferred_vector_size: DeBin::de_bin(offset, bytes)?,
            local_mem_size: DeBin::de_bin(offset, bytes)?,
            max_register_bytes: DeBin::de_bin(offset, bytes)?,
            tensor_cores: DeBin::de_bin(offset, bytes)?,
            warp_size: DeBin::de_bin(offset, bytes)?,
            cc: DeBin::de_bin(offset, bytes)?,
            dtype_capability: DeBin::de_bin(offset, bytes)?,
            has_native_exp2: DeBin::de_bin(offset, bytes)?,
            supported_vec_lens: DeBin::de_bin(offset, bytes)?,
            vector_depth: DeBin::de_bin(offset, bytes)?,
            tenstorrent: DeBin::de_bin(offset, bytes)?,
            tile: DeBin::de_bin(offset, bytes)?,
            tile_sizes: DeBin::de_bin(offset, bytes)?,
            mma_variants: DeBin::de_bin(offset, bytes)?,
            num_circular_buffers: DeBin::de_bin(offset, bytes)?,
            has_openmp: DeBin::de_bin(offset, bytes)?,
            name: String::de_bin(offset, bytes)?.into_boxed_str(),
        })
    }
}

impl DeviceInfo {
    /// Returns operation capabilities for a dtype (none() if dtype is unsupported)
    pub const fn supports_dtype(&self, dtype: DType) -> DTypeCapability {
        self.dtype_capability[dtype as usize]
    }

    /// Physical tile extents for logical `(rows, cols)`: each dim ceiled
    /// up to a multiple of the device tile (`self.tile`). Identity on
    /// devices with a `[1, 1]` tile; on Tenstorrent this is the padded
    /// physical shape backing a logical tensor (tile layout in buffers,
    /// logical shape in metadata). Single shared helper for buffer
    /// sizing, drain bytes, and CB lengths.
    pub fn tile_physical_dims(&self, rows: Dim, cols: Dim) -> (Dim, Dim) {
        let [tr, tc] = self.tile;
        let pr = (rows + (tr - 1)) / tr * tr;
        let pc = (cols + (tc - 1)) / tc * tc;
        (pr, pc)
    }
}
