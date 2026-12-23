// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Autotuning system for kernel optimization.
//!
//! The autotuner ([`BeamSearch`]) is egraph-agnostic — its world is linear
//! SSA kernels. Its inputs are
//!
//! - a **seed** iterator (kernels to start from),
//! - a list of optimization make functions ([`MakeOpt`], e.g.
//!   [`Kernel::default_optimizations`]),
//! - an **epilogue** closure run on every kernel state after each
//!   optimization step (the default is [`Kernel::default_epilogue`]),
//! - a **cost** closure ranking candidates without launching them (the
//!   default is [`Kernel::base_cost`]).
//!
//! The search expands optimization sequences (`OptSeq`, private to this
//! module) as `state_{i+1} = epilogue(opt_i(state_i))`, ranks candidates by
//! cost and finally launches the best [`n_launches`](BeamSearch::n_launches)
//! candidates, keeping the fastest. Every compiled program is released; the
//! winner is returned as a `Kernel` together with its measured time.

#![allow(clippy::cast_precision_loss)]
#![allow(clippy::derived_hash_with_manual_eq)]

use crate::backend::{Dev, DeviceProgramId, LaunchArg, gws_from_kernel};
use crate::dtype::{Constant, DType};
use crate::error::BackendError;
use crate::hashers::AHasher;
use crate::kernel::cost::Features;
use crate::kernel::{IDX_T, Kernel, Op, OpId, PTXOp, ParamKind, UOp};
use crate::rng::Rng;
use crate::shape::Dim;
use crate::{DebugMask, Set, Tensor, ZyxError};
use nanoserde::{DeBin, SerBin};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A kernel optimization the autotuner can apply.
///
/// Instances are created by a make function ([`MakeOpt`]) which scans the
/// kernel at a stable state and may embed `OpId`s. No other optimization
/// runs between make and apply, so embedded `OpId`s remain valid through
/// `apply`.
pub trait Optimization: std::fmt::Debug {
    /// Number of configurations this optimization exposes. Config `x` in
    /// `0..nconfigs` selects a variant; lower ids prefer hardware-aligned
    /// factors that are likely to perform better.
    fn nconfigs(&self) -> u64;
    /// Apply configuration `config` to the kernel in place.
    fn apply(&self, kernel: &mut Kernel, config: u64);
}

/// A make function scans the kernel at a stable state and returns an
/// [`Optimization`] instance ready to be applied.
pub type MakeOpt = fn(&Kernel) -> Box<dyn Optimization>;

impl Kernel {
    /// The default optimization set: the search space [`BeamSearch`] explores
    /// unless the caller provides its own list of make functions.
    pub const fn default_optimizations() -> [MakeOpt; 10] {
        [
            Kernel::opt_split,
            Kernel::opt_reassociate_commutative,
            Kernel::opt_local_reduce,
            Kernel::opt_merge,
            Kernel::opt_pad,
            Kernel::opt_tensorize,
            Kernel::opt_local_staging,
            Kernel::opt_register_tiling,
            Kernel::opt_tile_and_stage,
            Kernel::opt_fuse_loops,
        ]
    }

    /// Seed preparation that runs before the beam search on every graph
    /// kernel: linearize, the basic post-linearize passes, group-index
    /// merging/renumbering, and the epilogue three times so loop folding
    /// converges.
    pub fn kernel_prologue_passes(&mut self) {
        self.linearize();
        self.common_subexpression_elimination();
        self.dead_code_elimination();
        self.instruction_schedule();
        {
            let global_indices = self.get_group_indices();
            let max_global_dims = self.device_info().max_global_work_dims.len();
            if global_indices.len() > max_global_dims {
                let n = global_indices.len() + 1 - max_global_dims;
                let indices: Vec<OpId> = global_indices.values().copied().take(n).collect();
                self.merge_indices(&indices);
            }
            self.renumber_indices();
            self.verify();
        }
        self.delete_useless_loops();
        self.renumber_indices();
        for _ in 0..3 {
            self.default_epilogue();
        }
    }

    /// The default epilogue, run on every kernel state during autotuning and
    /// before compilation: the standard always-on pipeline (unrolling of
    /// length-1 loops, constant folding, LICM, algebraic simplification, CSE,
    /// instruction scheduling, DCE, ...). It is device-independent: nothing
    /// here converts a transcendental, and `Pow` is left alone (see
    /// `Kernel::device_epilogue`). Users can provide their own epilogue.
    pub fn default_epilogue(&mut self) {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("default_epilogue");
        self.delete_useless_loops();
        self.constant_folding();
        self.move_constants_to_beginning();
        self.loop_invariant_code_motion();
        self.fold_accs();
        self.algebraic_simplifications();
        self.simplify_accumulator_masks();
        self.simplify_accumulating_loop();
        self.simplify_accumulating_loop();
        self.constant_folding();
        self.move_constants_to_beginning();
        self.loop_invariant_code_motion();
        self.fold_accs();
        self.simplify_accumulating_loop();
        self.reassociate_commutative();
        self.swap_commutative();
        self.common_subexpression_elimination();
        self.dead_code_elimination();
    }

    /// Device specific epilogue
    ///
    /// Runs exactly once per kernel, on the two paths that hand it to a
    /// backend: the autotune search (after the winner is picked) and
    /// [`Kernel::compile`]. Nothing else lowers a kernel; a caller that
    /// wants the lowered IR gets it by compiling.
    ///
    /// # Errors
    ///
    /// Fails when a lowering step cannot produce a renderable kernel — today
    /// that is `devectorize` growing the IR past [`crate::kernel::MAX_OPS`],
    /// which is a property of the candidate, not of the device.
    pub(crate) fn device_epilogue(&mut self) -> Result<(), ZyxError> {
        // A kernel carrying hand-written backend source is rendered exactly as
        // written. The descriptor ops the backend reads (param kinds, grid,
        // block, payload) produce no value and no memory traffic, so the
        // passes below would drop them as dead.
        if self.ops_in_order().any(|op| matches!(op, Op::Source(_))) {
            return Ok(());
        }
        // `Pow` -> `exp2(y * log2 x)` is a *lowering* decision, so it happens
        // exactly once, here, for every backend. Keeping it out of
        // `default_epilogue` means a kernel that is optimized many times during
        // the search is not re-expanded each time, and a user-supplied epilogue
        // cannot skip it.
        self.unfold_pows();
        // Unroll vectors never survive to a scalar backend: they unfold
        // to per-element statements. Tenstorrent tiles the vector IR
        // (there is no way to tile a devectorized kernel), so no
        // devectorize runs on the TT path.
        let dev_info = self.device_info();
        if dev_info.tenstorrent {
            if std::env::var_os("ZYX_TT_IR").is_some() {
                eprintln!("=== IR before tt_tile ===");
                self.debug();
            }
            // The tiled IR is the program skamandros compiles: everything
            // after tiling (movers, CB sync, `Dst` allocation, the encoders)
            // lives in `libskamandros.so`, reached through `render`.
            self.tt_tile();
            if std::env::var_os("ZYX_TT_IR").is_some() {
                eprintln!("=== IR after tt_tile ===");
                self.debug();
            }
        } else {
            self.devectorize()?;
            // The devectorized IR is what gets coded out, and the index
            // arithmetic it leaves (the addresses the lane collapse produces,
            // the staged offsets) is exactly what the standard epilogue folds.
            // The runtime runs it three times before the lowering, so it runs
            // three times here too — otherwise those passes never see this IR.
            for _ in 0..3 {
                self.default_epilogue();
            }
            // The PTX-specific lowering is last: it turns the index arithmetic
            // into the byte addresses the instructions take, so nothing
            // element-indexed may follow it. Skipped for the CUDA C++ source,
            // which does not render those ops.
            if self.device_info().cc != [0, 0] && std::env::var("ZYX_CUDAC").is_err() {
                // Fuse `round_neven(x)` followed by an integer cast into one
                // PTX `cvt.rni.<dst>.f32`; the original float operand is all
                // the instruction needs, and the standalone round becomes dead.
                let mut op_id = self.head;
                while !op_id.is_null() {
                    let next = self.next_op(op_id);
                    if let Op::Cast { x, dtype } = self.at(op_id).clone()
                        && dtype.is_int()
                        && let Op::Unary { x: src, uop: UOp::RoundNEven } = *self.at(x)
                        && self.dtype(src) == DType::F32
                    {
                        self.ops[op_id].op = Op::PTX(Box::new(PTXOp::CvtRni { x: src, dtype }));
                    }
                    op_id = next;
                }
                self.lower_shared_addr();
                // The lowered form is decomposed, not optimized: the standard
                // pipeline now folds the constants into the address, shares
                // the window base, hoists what is invariant and drops what
                // the rewrite abandoned.
                for _ in 0..3 {
                    self.default_epilogue();
                }
            }
            // Last, so this order is the one codegen writes: scheduling above
            // the lowering works on lane bundles (`ldmatrix` covering eight
            // lanes, the fill covering sixteen loads), and only the scalar form
            // lets a body interleave the fragment loads with the `mma`s that
            // consume them. Nothing reorders the IR after this point.
            self.instruction_schedule();
        }
        Ok(())
    }

    /// Get a hash of the kernel for deduplication during autotuning.
    ///
    /// This hash is used to track visited kernel states and avoid
    /// exploring duplicate optimization sequences.
    pub(crate) fn get_hash(&self) -> u64 {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("kernel hash");
        let mut hasher = AHasher::default();
        self.hash(&mut hasher);
        hasher.finish()
    }

    /// Compile the kernel, launch it once and measure the execution time.
    ///
    /// Returns the program id and the measured time in nanoseconds.
    fn launch_with_timings(
        &self,
        buffers: &[LaunchArg],
        device: Dev,
        debug: DebugMask,
    ) -> Result<(DeviceProgramId, u64), BackendError> {
        #[cfg(feature = "time")]
        let _timer = crate::Timer::new("device compile");
        if debug.ir() {
            self.debug();
        }
        let program_id = device.compile(self, debug.asm())?;
        // Warmup: the first device execution pays cold-start overhead
        // (kernel load, fabric init) that would otherwise dominate
        // single-launch timings and drown real config differences.
        // Plain `launch` is async (enqueue only), so the warmup must
        // itself be timed (synchronous) to actually execute.
        let _ = device.launch_timed(program_id, buffers)?;
        let nanos = device.launch_timed(program_id, buffers)?;
        // Same perf line as the eager `forward` path (custom.rs): flop and
        // byte counts are compile-time estimates, nanos device-measured.
        if debug.dev() {
            let (flop, read, write) = self.flop_mem_rw();
            println!("{}", crate::get_perf(flop, read, write, nanos));
        }
        Ok((program_id, nanos))
    }
}

/// A candidate optimization sequence explored by [`BeamSearch`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct OptSeq {
    /// List of (optimization_id, config_id) pairs to apply.
    opts: Vec<(usize, u64)>,
    /// Cost estimate for this optimization sequence.
    cost: u64,
}

/// One candidate expanded from a beam-search state.
struct ExpandedCandidate {
    /// `(opt_id, config_id)` applied on top of the parent state.
    suffix: Vec<(usize, u64)>,
    /// Hash of the resulting kernel after the epilogue.
    hash: u64,
    /// Cost-model estimate of the resulting kernel.
    cost: u64,
    /// Number of ops in the resulting kernel.
    ops_len: u32,
}

/// Expand every single-optimization child of `state` in parallel.
///
/// The expansion is pure CPU work (kernel clone, optimization apply, epilogue,
/// hash, cost) so it runs across worker threads. Results are returned in the
/// original `(opt_id, config_id)` order so the caller's visited-set insertion
/// and beam contents are identical to a serial expansion.
fn expand_state(
    state: &Kernel,
    optimizations: &[MakeOpt],
    epilogue: &(impl Fn(&mut Kernel) + Sync),
    cost: &(impl Fn(&Kernel) -> u64 + Sync),
    budget: usize,
) -> Vec<ExpandedCandidate> {
    let n_configs: Vec<u64> = optimizations.iter().map(|make| make(state).nconfigs()).collect();
    let total_configs: u64 = n_configs.iter().sum();
    if total_configs == 0 {
        return Vec::new();
    }
    let mult = budget.min(total_configs as usize) as u64;
    let mut tasks: Vec<(usize, u64)> = Vec::new();
    for (opt_id, &count) in n_configs.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let n_try = ((count * mult) as f32 / total_configs as f32).ceil() as u64;
        for config_id in 0..n_try {
            tasks.push((opt_id, config_id));
        }
    }
    if tasks.is_empty() {
        return Vec::new();
    }

    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(tasks.len()).max(1);
    let next = AtomicUsize::new(0);
    let collected = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            handles.push(scope.spawn(|| {
                let mut local: Vec<(usize, ExpandedCandidate)> = Vec::new();
                let mut cached: Vec<(usize, Box<dyn Optimization>)> = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= tasks.len() {
                        break;
                    }
                    let (opt_id, config_id) = tasks[i];
                    let cached_idx = match cached.iter().position(|(id, _)| *id == opt_id) {
                        Some(p) => p,
                        None => {
                            cached.push((opt_id, optimizations[opt_id](state)));
                            cached.len() - 1
                        }
                    };
                    let opt = &cached[cached_idx].1;
                    let mut new_kernel = state.clone();
                    opt.apply(&mut new_kernel, config_id);
                    epilogue(&mut new_kernel);
                    let hash = new_kernel.get_hash();
                    let candidate = ExpandedCandidate {
                        suffix: vec![(opt_id, config_id)],
                        hash,
                        cost: cost(&new_kernel),
                        ops_len: new_kernel.ops.len().0,
                    };
                    local.push((i, candidate));
                }
                local
            }));
        }
        let mut collected: Vec<(usize, ExpandedCandidate)> = Vec::new();
        for handle in handles {
            collected.extend(handle.join().expect("autotune expansion worker panicked"));
        }
        collected
    });

    let mut ordered: Vec<Option<ExpandedCandidate>> = (0..tasks.len()).map(|_| None).collect();
    for (i, candidate) in collected {
        ordered[i] = Some(candidate);
    }
    ordered.into_iter().map(|c| c.expect("autotune expansion task missing")).collect()
}

/// Apply an optimization sequence to the kernel, running the epilogue after
/// each step: `state_{i+1} = epilogue(opt_i(state_i))`. This is the
/// deterministic repro of a searched kernel state.
fn apply_seq(kernel: &mut Kernel, seq: &OptSeq, optimizations: &[MakeOpt], epilogue: &impl Fn(&mut Kernel)) {
    for &(opt_id, config) in &seq.opts {
        optimizations[opt_id](kernel).apply(kernel, config);
        epilogue(kernel);
    }
}

fn remove_worst(items: &mut Vec<OptSeq>, mut n: usize, rng: &mut Rng) {
    if items.len() < 10 * n {
        return;
    }
    while n > 0 && !items.is_empty() {
        // Tournament among random samples biased toward high cost
        const K: usize = 2; // number of candidates
        let mut worst_idx = rng.range::<u64>(0..items.len() as u64) as usize;
        let mut worst_cost = items[worst_idx].cost;
        for _ in 1..K {
            let i = rng.range::<u64>(0..items.len() as u64) as usize;
            let cost = items[i].cost;
            if cost > worst_cost {
                worst_idx = i;
                worst_cost = cost;
            }
        }

        items.swap_remove(worst_idx);

        n -= 1;
    }
}

fn sample_best<'a>(items: &'a [OptSeq], exhausted: &Set<OptSeq>, rng: &mut Rng) -> Option<&'a OptSeq> {
    for _ in 0..5 {
        const K: usize = 2;
        debug_assert!(!items.is_empty(), "sample_best called with empty items");
        let len = items.len();
        let mut best_idx = rng.range::<u64>(0..len as u64) as usize;
        let mut best_cost = items[best_idx].cost;
        for _ in 1..K {
            let i = rng.range::<u64>(0..len as u64) as usize;
            let cost = items[i].cost;
            if cost < best_cost {
                best_idx = i;
                best_cost = cost;
            }
        }

        if exhausted.contains(&items[best_idx]) {
            continue;
        }

        return Some(&items[best_idx]);
    }

    None
}

/// Beam search autotuner.
///
/// Explores optimization sequences over the seed kernels, ranking candidates
/// with the cost closure and measuring the most promising ones on the device.
#[cfg_attr(feature = "py", pyo3::pyclass(from_py_object))]
#[derive(Debug, Clone, PartialEq, Eq, SerBin, DeBin, nanoserde::DeJson)]
#[nserde(default)]
pub struct BeamSearch {
    /// Max number of kernel launches
    pub n_launches: usize,
    /// Number of initial optimization seeds
    pub n_seeds: usize,
    /// How many optimizations to try each iteration
    pub n_added_per_step: usize,
    /// How many iterations to remove each iteration
    pub n_removed_per_step: usize,
    /// Max number of candidate sequences the search holds, and therefore the
    /// largest set the measurement can draw from.
    pub n_total_opts: usize,
    /// Measure candidates in a random order instead of the cost ranking.
    ///
    /// A bench run trains the cost model, so it needs the good *and* the bad
    /// configs: a cost-ranked prefix can never measure a config the model
    /// misranks, which is exactly the config the model has to learn about.
    /// The runtime path keeps the ranking, where the model's opinion should
    /// decide. Seeded, so a run is reproducible.
    pub random_order: bool,
}

impl Default for BeamSearch {
    fn default() -> Self {
        Self::new()
    }
}

impl BeamSearch {
    /// Defaults mirroring the config-file fallbacks.
    pub const fn new() -> Self {
        Self {
            n_added_per_step: 200,
            n_launches: 20,
            n_removed_per_step: 0,
            n_seeds: 200,
            n_total_opts: 1000,
            random_order: false,
        }
    }
}

impl BeamSearch {
    /// Autotune using beam search, binding buffers from realized tensors.
    ///
    /// Each tensor must be realized: present in the runtime's `buffer_map`
    /// or resolvable to a constant (bound as a scalar variable argument) —
    /// `Runtime::is_realized` decides. Tensors are consumed positionally:
    /// read-only (Global + Variable) params first, then GlobalMut params,
    /// matching the kernel argument order. Returns an error if a tensor is
    /// not realized.
    pub fn run(
        &self,
        seeds: impl IntoIterator<Item = Kernel>,
        tensors: &[&Tensor],
        optimizations: &[MakeOpt],
        epilogue: impl Fn(&mut Kernel) + Sync,
        cost: impl Fn(&Kernel) -> u64 + Sync,
    ) -> Result<(Kernel, u64), ZyxError> {
        let rt = crate::RT.lock();
        let mut args: Vec<LaunchArg> = Vec::with_capacity(tensors.len());
        for tensor in tensors {
            if let Some(buf) = rt.leaf_buffer(tensor.id()) {
                let [shard] = &buf.shards[..] else {
                    todo!("multi-shard tensor in autotune launch")
                };
                args.push(LaunchArg::Buffer { chunk: shard.chunk, offset: shard.offset, len: shard.len });
            } else if let Some(value) = rt.resolve_symbolic(tensor.id()) {
                args.push(LaunchArg::Variable(value));
            } else {
                return Err(ZyxError::kernel_error(format!("autotune: tensor {} is not realized", tensor.id()).into()));
            }
        }
        self.run_with_launch_args(seeds, &args, optimizations, epilogue, cost)
    }

    /// Autotune using beam search.
    ///
    /// Raw-args entry for in-crate callers that already hold launch
    /// buffers ([`BeamSearch::run`] is the tensor-bound public entry;
    /// positional raw args misbind silently, so this stays private).
    /// The seeds must be prepared by the caller: already linearized
    /// ([`Kernel::is_linearized`]), with basic optimizations and the epilogue
    /// applied — the search does no seed preprocessing. All seeds must belong
    /// to the same device and share the same parameter signature; `args` must
    /// match that signature positionally (read-only params first, then
    /// GlobalMut params; interleaved GlobalMut is rejected). The epilogue
    /// runs on every kernel state after each optimization step
    /// (`state_{i+1} = epilogue(opt_i(state_i))`), so the final state of a
    /// sequence is exactly what gets launched. Every program compiled during
    /// measurement is released; the winner is returned as a kernel together
    /// with its measured time in nanoseconds.
    pub(crate) fn run_with_launch_args(
        &self,
        seeds: impl IntoIterator<Item = Kernel>,
        args: &[LaunchArg],
        optimizations: &[MakeOpt],
        epilogue: impl Fn(&mut Kernel) + Sync,
        cost: impl Fn(&Kernel) -> u64 + Sync,
    ) -> Result<(Kernel, u64), ZyxError> {
        let debug = crate::debug_mask();
        let seeds: Vec<Kernel> = seeds.into_iter().collect();
        if seeds.is_empty() {
            return Err(ZyxError::kernel_error("autotune: no seeds".into()));
        }
        let dev = seeds[0].dev;
        if seeds.iter().any(|seed| seed.dev != dev) {
            return Err(ZyxError::kernel_error("autotune: seeds span multiple devices".into()));
        }

        // Every seed must be linearized and share one parameter signature;
        // `args` binds against it positionally (read-only params first, then
        // GlobalMut params). Interleaved GlobalMut would misbind the args.
        let mut signature: Option<Vec<(ParamKind, DType)>> = None;
        for seed in &seeds {
            if !seed.is_linearized() {
                return Err(ZyxError::kernel_error("autotune: seed kernel is not linearized".into()));
            }
            let params: Vec<(ParamKind, DType)> = {
                let mut params = Vec::new();
                let mut op_id = seed.head;
                while !op_id.is_null() {
                    if let Op::Param { dtype, kind, .. } = seed.ops[op_id].op {
                        params.push((kind, dtype));
                    }
                    op_id = seed.next_op(op_id);
                }
                params
            };
            match &signature {
                None => {
                    let mut seen_mut = false;
                    for (kind, _) in &params {
                        if *kind == ParamKind::GlobalMut {
                            seen_mut = true;
                        } else if seen_mut {
                            return Err(ZyxError::kernel_error(
                                "autotune: kernel has interleaved GlobalMut params (read-only params must come first)".into(),
                            ));
                        }
                    }
                    if params.len() != args.len() {
                        return Err(ZyxError::kernel_error(
                            format!("autotune: kernel has {} params but {} args were given", params.len(), args.len()).into(),
                        ));
                    }
                    signature = Some(params);
                }
                Some(sig) if sig != &params => {
                    return Err(ZyxError::kernel_error("autotune: seeds have differing parameter signatures".into()));
                }
                _ => {}
            }
            seed.verify();
        }

        let mut programs: Vec<DeviceProgramId> = Vec::new();
        let mut best_kernel: Option<Kernel> = None;
        let mut best_time = u64::MAX;
        let mut last_error: Option<ZyxError> = None;

        for seed in seeds {
            let base = seed;
            // Identity of the kernel being tuned: candidates of different
            // kernels of the same plan (e.g. a two-stage reduce) must never be
            // ranked or reported against each other.
            let seed_id = base.get_hash();

            let mut visited = Set::default();
            visited.insert(base.get_hash());
            let mut items: Vec<OptSeq> = vec![OptSeq { opts: Vec::new(), cost: cost(&base) }];

            // `ZYX_SEQ="opt:cfg,opt:cfg"` measures exactly that sequence and
            // skips the search, so a single failing candidate is reproduced in
            // seconds instead of minutes.
            let forced: Option<Vec<(usize, u64)>> = std::env::var("ZYX_SEQ").ok().map(|spec| {
                spec.split(',')
                    .filter(|pair| !pair.is_empty())
                    .map(|pair| {
                        let (opt, config) = pair.split_once(':').expect("ZYX_SEQ entries are `opt:config`");
                        (opt.parse().expect("ZYX_SEQ opt id"), config.parse().expect("ZYX_SEQ config id"))
                    })
                    .collect()
            });
            if let Some(opts) = &forced {
                items = vec![OptSeq { opts: opts.clone(), cost: 0 }];
            }

            // Initial candidates: one optimization applied to state_0.
            if forced.is_none() {
                for candidate in expand_state(&base, optimizations, &epilogue, &cost, self.n_seeds) {
                    if visited.contains(&candidate.hash) {
                        continue;
                    }
                    visited.insert(candidate.hash);
                    items.push(OptSeq { opts: candidate.suffix, cost: candidate.cost });
                }
            }

            let mut rng = Rng::seed_from_u64(3_498_203_498);
            let mut exhausted = Set::default();
            // `n_total_opts` caps the candidate list at the push site below;
            // it is not a bound on how many search steps it takes to fill.
            while forced.is_none() && !items.is_empty() {
                let Some(opt_seq) = sample_best(&items, &exhausted, &mut rng).cloned() else {
                    break;
                };
                let mut thread_kernel = base.clone();
                apply_seq(&mut thread_kernel, &opt_seq, optimizations, &epilogue);

                let mut added = 0;
                for candidate in expand_state(&thread_kernel, optimizations, &epilogue, &cost, self.n_added_per_step) {
                    if visited.contains(&candidate.hash) {
                        continue;
                    }
                    visited.insert(candidate.hash);

                    let mut opts = opt_seq.opts.clone();
                    opts.extend(candidate.suffix);
                    let new_seq = OptSeq { opts, cost: candidate.cost };
                    if candidate.ops_len > 10000 {
                        exhausted.insert(new_seq.clone());
                    }

                    // `n_total_opts` caps the list here: once it is full
                    // nothing more is pushed, so this step adds nothing,
                    // and `added == 0` ends the search.
                    if items.len() >= self.n_total_opts {
                        break;
                    }
                    items.push(new_seq);
                    added += 1;
                }

                if added == 0 {
                    // State can't be optimized further
                    break;
                }

                remove_worst(&mut items, self.n_removed_per_step, &mut rng);
            }

            // Measurement: rebuild each candidate deterministically and launch.
            // Keep trying past a candidate that fails to compile/launch (an
            // invalid optimization variant) until `n_launches` successes have
            // been measured.
            //
            // Runtime measures the cost model's ranking; a training bench sets
            // `random_order` so the measured set covers configs the model ranks
            // badly — otherwise the model never sees the very candidates it
            // would have to learn about.
            if self.random_order {
                for i in (1..items.len()).rev() {
                    let j = rng.range::<u64>(0..(i as u64 + 1)) as usize;
                    items.swap(i, j);
                }
            } else {
                items.sort_by_key(|seq| seq.cost);
            }
            let mut launched = Set::default();
            let mut measured = 0usize;
            let mut next = 0usize;
            while measured < self.n_launches && next < items.len() {
                let opt_seq = &items[next];
                next += 1;
                let mut kernel = base.clone();
                apply_seq(&mut kernel, opt_seq, optimizations, &epilogue);
                // The cost model runs before `device_epilogue`, so its training
                // data is this candidate, not the lowered one: record the
                // pre-lowering kernel. Lowering `kernel` below still produces
                // the artifact that is launched.
                let candidate = kernel.clone();
                // Hardware lowering runs once here, right before timed
                // launches — never inside the search loop above. A candidate
                // whose lowering refuses to produce a renderable kernel (an
                // oversized devectorization) is a rejected candidate, not a
                // broken run: record it and move on.
                if let Err(e) = kernel.device_epilogue() {
                    record_measurement(&candidate, opt_seq, seed_id, self.n_launches, None, None, "failed");
                    last_error = Some(e);
                    continue;
                }
                // The resolved grid: computed before the launch so a launch
                // that hangs still names its extents. A candidate whose grid
                // exceeds the device limits cannot be launched at all, so it
                // is rejected like any other invalid optimization variant.
                let grid = match gws_from_kernel(&kernel, &kernel.dev_info().max_global_work_dims) {
                    Ok(gws) => {
                        let mut dims: [Dim; 3] = [1, 1, 1];
                        let mut dim = |ordinal: usize| match &args[ordinal] {
                            LaunchArg::Variable(c) => c.as_dim().expect("gws param is not a dim"),
                            LaunchArg::Buffer { .. } => unreachable!("gws param must be a Variable launch arg"),
                        };
                        for (axis, g) in gws.iter().enumerate().take(3) {
                            dims[axis] = g.eval(&mut dim);
                        }
                        dims
                    }
                    Err(e) => {
                        eprintln!("autotune: candidate seq={:?} failed: {e:?}", opt_seq.opts);
                        record_measurement(&candidate, opt_seq, seed_id, self.n_launches, None, None, "failed");
                        last_error = Some(e.into());
                        continue;
                    }
                };
                if launched.insert(kernel.get_hash()) {
                    match kernel.launch_with_timings(args, dev, debug) {
                        Ok((program_id, time)) => {
                            record_measurement(&candidate, opt_seq, seed_id, self.n_launches, Some(time), Some(grid), "measured");
                            programs.push(program_id);
                            measured += 1;
                            if time < best_time {
                                best_time = time;
                                best_kernel = Some(kernel);
                            }
                        }
                        Err(e) => {
                            eprintln!("autotune: candidate seq={:?} failed: {e:?}", opt_seq.opts);
                            record_measurement(&candidate, opt_seq, seed_id, self.n_launches, None, None, "failed");
                            last_error = Some(e.into());
                        }
                    }
                }
            }
        }

        // Drop all compiled programs; the winner is returned as a kernel.
        for program_id in programs {
            dev.release(program_id);
        }

        match best_kernel {
            Some(kernel) => Ok((kernel, best_time)),
            None => Err(last_error.unwrap_or_else(|| ZyxError::kernel_error("autotune: no successful kernel launches".into()))),
        }
    }
}

/// One measured autotune candidate, handed to the recorder installed by a
/// benchmark harness.
///
/// This is the *only* way a measurement leaves `zyx`: there is no file, no
/// environment variable and no database. A harness installs a recorder with
/// [`set_measurement_recorder`] and is free to put the rows wherever it wants.
pub struct Measurement {
    /// Device label, e.g. `Cuda(0)`.
    pub dev: String,
    /// Compute capability.
    pub cc: [i32; 2],
    /// Hash of the seed kernel the candidate was tuned for.
    pub seed: u64,
    /// Hash of the final kernel.
    pub kernel_hash: u64,
    /// The optimization path: `(optimization index, config index)`.
    pub seq: Vec<(usize, u64)>,
    /// The search budget this candidate was measured under
    /// ([`BeamSearch::n_launches`]).
    ///
    /// Not derivable from the winner's IR: the same kernel can be the best at
    /// budget 20 and lose at budget 1000, so rows from different budgets are
    /// different experiments even when the stored IR is identical.
    pub n_launches: usize,
    /// Measured time in nanoseconds; `None` when the launch failed.
    pub nanos: Option<u64>,
    /// The grid the launch used: one extent per gws axis, padded with `1`.
    ///
    /// Not derivable from the IR: group lengths bottom out in
    /// `Op::Param { kind: Variable }` leaves (`crate::backend::gws_from_kernel`),
    /// so the extents only exist once the launch args fill them in — which is
    /// why they are recorded per launch. `None` when the launch failed.
    pub grid: Option<[Dim; 3]>,
    /// `"measured"` or `"failed"`.
    pub status: &'static str,
    /// The cost-model feature vector of the measured candidate.
    ///
    /// Captured *before* `device_epilogue`: the search ranks candidates in
    /// that form, so the model must be trained on it. The lowered IR is a
    /// different program and would train the model on features it never sees.
    pub features: Features,
    /// The measured candidate's serialized IR (`SerBin`), before lowering.
    /// Stored so features stay re-derivable after a feature or cost-model
    /// change. This is the kernel the model ranks; it is not the lowered
    /// artifact that ran.
    pub ir: Vec<u8>,
}

/// Sink for measurements, installed by a benchmark harness.
pub type MeasurementRecorder = Box<dyn FnMut(&Measurement) + Send>;

static RECORDER: std::sync::Mutex<Option<MeasurementRecorder>> = std::sync::Mutex::new(None);

/// Install (or clear) the measurement recorder.
///
/// Nothing is recorded unless a recorder is installed; `zyx` itself never
/// writes files or opens a database.
pub fn set_measurement_recorder(recorder: Option<MeasurementRecorder>) {
    *RECORDER.lock().unwrap_or_else(|e| e.into_inner()) = recorder;
}

/// Hand one measured candidate to the installed recorder, if any.
fn record_measurement(
    kernel: &Kernel,
    seq: &OptSeq,
    seed_id: u64,
    n_launches: usize,
    nanos: Option<u64>,
    grid: Option<[Dim; 3]>,
    status: &'static str,
) {
    let mut guard = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(recorder) = guard.as_mut() else {
        return;
    };
    let info = kernel.dev_info();
    // The rendering path is part of the measurement: PTX-direct skips NVRTC and
    // can produce different SASS, so it must not mix with NVRTC rows.
    let codegen = if std::env::var("ZYX_CUDAC").is_ok() { "" } else { "+ptx" };
    let measurement = Measurement {
        dev: format!("{:?}{codegen}", kernel.dev),
        cc: info.cc,
        seed: seed_id,
        kernel_hash: kernel.get_hash(),
        seq: seq.opts.clone(),
        n_launches,
        nanos,
        grid,
        status,
        features: kernel.features(),
        ir: kernel.serialize_bin(),
    };
    recorder(&measurement);
}

/// Debug-only stand-in for [`BeamSearch`], enabled by `ZYX_DEBUG=256`
/// (`DebugMask::no_search`).
///
/// Skips the search entirely: runs `linearize`, a few readability passes
/// (`algebraic_simplifications`, `move_constants_to_beginning`,
/// `common_subexpression_elimination`) and `dead_code_elimination` on the
/// seed, compiles it once and times a single launch. Used to bisect
/// wrong-code bugs between the search space
/// ([`Kernel::default_optimizations`]) and seed preparation / the epilogue:
/// if `NoSearch` output is correct, the culprit is one of the search
/// optimizations.
pub struct NoSearch;

impl NoSearch {
    /// Compile the seed with the minimal pipeline and time one launch.
    ///
    /// Returns the kernel, its program and the measured time in nanoseconds.
    /// Unlike [`BeamSearch::run_with_launch_args`] the program is NOT released: the
    /// caller stores it in `programs` exactly like an autotune winner.
    pub(crate) fn run_with_launch_args(
        &self,
        mut seed: Kernel,
        args: &[LaunchArg],
    ) -> Result<(Kernel, DeviceProgramId, u64), ZyxError> {
        seed.linearize();
        // TT tiling first: scalar row-major traffic becomes tile traffic
        // (tt_tile gates on the TT device itself, other devices skip).
        // Readability passes (relative order mirrors `default_epilogue`).

        seed.tt_tile();
        for _ in 0..3 {
            seed.default_epilogue();
        }

        seed.device_epilogue()?;
        seed.dead_code_elimination();

        let debug = crate::debug_mask();
        if debug.ir() {
            seed.debug();
        }
        let program_id = seed.dev.compile(&seed, debug.asm())?;
        // Warmup + single timed launch, mirroring `launch_with_timings`.
        let _ = seed.dev.launch_timed(program_id, args)?;
        let nanos = seed.dev.launch_timed(program_id, args)?;
        Ok((seed, program_id, nanos))
    }
}

impl Kernel {
    /// Generate tiling variants of this kernel by replacing the given
    /// `Const` index operations with concrete values.
    ///
    /// Each row of `variants` is one complete configuration — the N values
    /// replace the N `ops` (row-wise, NOT a cross-product). Chain further
    /// variant generators on the returned iterator with `flat_map`.
    ///
    /// Every op in `ops` must be an `Op::Const` of dtype `IDX_T`.
    pub fn generate_tiling_variants<const N: usize>(
        &self,
        ops: [OpId; N],
        variants: Vec<[Dim; N]>,
    ) -> Result<impl Iterator<Item = Kernel>, ZyxError> {
        for &op_id in &ops {
            match self.ops[op_id].op {
                Op::Const(c) if c.dtype() == IDX_T => {}
                _ => return Err(ZyxError::kernel_error("generate_tiling_variants: op must be a Const of dtype IDX_T".into())),
            }
        }
        let base = self.clone();
        Ok(variants.into_iter().map(move |dims| {
            let mut kernel = base.clone();
            for (&op_id, &dim) in ops.iter().zip(dims.iter()) {
                kernel.ops[op_id].op = Op::Const(Constant::idx(dim));
            }
            kernel
        }))
    }
}
