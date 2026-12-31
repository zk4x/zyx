// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

#![allow(unused)]
#![allow(non_snake_case)]
#![allow(non_camel_case_types)]
#![allow(clippy::needless_continue)]
#![allow(clippy::unnecessary_semicolon)]
#![allow(clippy::manual_assert)]
#![allow(clippy::get_first)]
#![allow(clippy::uninlined_format_args)]
#![allow(clippy::single_char_pattern)]
#![allow(clippy::useless_format)]
#![allow(clippy::cast_lossless)]
#![allow(clippy::similar_names)]
#![allow(clippy::len_zero)]
#![allow(clippy::question_mark)]
#![allow(clippy::type_complexity)]
#![allow(clippy::manual_string_new)]

// ── Global state ──────────────────────────────────────────────────────────────

static CUDA_POOLS: OnceLock<Vec<Mutex<CUDAMemoryPool>>> = OnceLock::new();
static CUDA_DEVICES: OnceLock<Vec<Mutex<CUDADevice>>> = OnceLock::new();

const VEC_COMPONENTS: [&str; 16] = [
    "x", "y", "z", "w", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "sa", "sb",
];

use std::{
    ffi::{CString, c_char, c_int, c_uint, c_void},
    hash::BuildHasherDefault,
    path::PathBuf,
    ptr,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
};

use crate::hashers::FHasher;
use libloading::Library;
use nanoserde::DeJson;

use crate::{
    DType, Map, Set,
    dtype::Constant,
    error::{BackendError, ErrorStatus},
    graph::Graph,
    kernel::{GPUOp, Kernel, MMADType, MMADims, MMALayout, Op, OpId, PTXOp, ParamKind, RangeKind},
    shape::Dim,
    slab::{Slab, SlabId},
};

macro_rules! send_or_continue {
    ($expr:expr, $tx:expr) => {
        match $expr {
            Ok(v) => v,
            Err(e) => {
                let _ = $tx.send(Err(e));
                continue;
            }
        }
    };
}

use super::{
    Buffer, ChunkId, ChunkPool, Cmd, DTypeCapability, Dev, DeviceInfo, DeviceProgramId, FragAxis, FragField, FragMap, GwsDim,
    LaunchArg, MMAVariant, MemCtx, Placement, Pool, ProgramId, Shard, gws_from_kernel,
};

/// Receives on a worker channel, spinning briefly before parking so the
/// request/reply handoff between the main thread and a CUDA worker does not
/// pay two scheduler wakeups per command.
fn recv_low_latency<T>(rx: &Receiver<T>) -> Result<T, std::sync::mpsc::RecvError> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_micros(250);
    loop {
        match rx.try_recv() {
            Ok(v) => return Ok(v),
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                if std::time::Instant::now() >= deadline {
                    return rx.recv();
                }
                std::hint::spin_loop();
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => return rx.recv(),
        }
    }
}

/// The tensor-core instruction table of an NVIDIA device with `mma.sync`.
///
/// Fragment maps for `m16n8k8` (PTX ISA, "Warp-level matrix fragment"):
/// the lane id is `groupID * 4 + threadID_in_group`, where `groupID` selects
/// the row (0..7) and `threadID_in_group` a pair of neighbouring columns.
/// A's slots are `(row, col)`, `(row, col+1)`, `(row+8, col)`, `(row+8, col+1)`;
/// B (addressed as `N x K`) reads one `n` and the same `k` pair; the
/// accumulator has A's shape in `M x N`.
fn cuda_mma_variants() -> Vec<MMAVariant> {
    let lanes = FragField { axis: FragAxis::Row, shift: 2, width: 3, stride: 1 };
    let cols = FragField { axis: FragAxis::Col, shift: 0, width: 2, stride: 2 };
    let mn = FragMap { fields: vec![lanes, cols], slots: vec![(0, 0), (0, 1), (8, 0), (8, 1)] };
    let nk = FragMap { fields: vec![lanes, cols], slots: vec![(0, 0), (0, 1)] };
    let variant = |dtype: MMADType, c_dtype: DType| MMAVariant {
        dims: MMADims::m16n8k8,
        layout: MMALayout::row_col,
        dtype,
        a_dtype: DType::F16,
        b_dtype: DType::F16,
        c_dtype,
        a: mn.clone(),
        b: nk.clone(),
        c: mn.clone(),
    };
    // Turing's int8 instruction: 8x8x16 with one 32-bit word per lane on each
    // input (four signed int8 values, k ascending) and two s32 accumulators.
    // Both idents are `I8` tiles: A's `M x K` view and B's `N x K` view each
    // read four consecutive k bytes per lane, so the two maps are the same
    // shape.
    let i8_rows = FragField { axis: FragAxis::Row, shift: 2, width: 3, stride: 1 };
    let i8_bytes = FragField { axis: FragAxis::Col, shift: 0, width: 2, stride: 4 };
    let i8_acc = FragField { axis: FragAxis::Col, shift: 0, width: 2, stride: 2 };
    let i8_ab = FragMap { fields: vec![i8_rows, i8_bytes], slots: vec![(0, 0), (0, 1), (0, 2), (0, 3)] };
    let i8_c = FragMap { fields: vec![i8_rows, i8_acc], slots: vec![(0, 0), (0, 1)] };
    vec![
        variant(MMADType::f16_f16_f16_f32, DType::F32),
        variant(MMADType::f16_f16_f16_f16, DType::F16),
        MMAVariant {
            dims: MMADims::m8n8k16,
            layout: MMALayout::row_col,
            dtype: MMADType::s8_s8_s32_s32,
            a_dtype: DType::I8,
            b_dtype: DType::I8,
            c_dtype: DType::I32,
            a: i8_ab.clone(),
            b: i8_ab,
            c: i8_c,
        },
    ]
}

/// CUDA configuration
#[allow(clippy::question_mark)]
#[derive(Debug, Default, DeJson)]
#[nserde(default)]
pub struct CUDAConfig {
    /// If set to None, then it will automatically use all CUDA devices,
    /// otherwise it uses only selected devices
    pub device_ids: Option<Vec<i32>>,
    /// Number of hardware queues (CUDA streams) per device used by the
    /// batched-submission worker. Defaults to 8 when unset.
    queues: Option<usize>,
}

#[derive(Debug)]
pub struct CUDAMemoryPool {
    tx: Sender<CUDACommand>,
    free_bytes: Arc<AtomicU64>,
    /// CUDA device handle owned by this pool's worker thread.
    pub(super) device: CUdevice,
    /// Driver ordinal (nvidia-smi id) of this pool's GPU.
    pub(super) dev_ordinal: i32,
    /// Resolved driver symbols, copied per pool so device init never
    /// needs a process-global driver handle.
    pub(super) fns: CudaFns,
    /// Keeps libcuda loaded for the worker thread's symbols.
    _lib: Arc<Library>,
}

#[derive(Debug)]
pub(crate) struct CUDABuffer {
    pub ptr: u64,
}

pub(crate) struct CudaMemCtx {
    fns: CudaFns,
}

pub(super) fn alloc_buffer(ctx: &CudaMemCtx, bytes: usize, free_bytes: &Arc<AtomicU64>) -> Result<CUDABuffer, BackendError> {
    let mut ptr: CUdeviceptr = 0;
    let alloc = unsafe { (ctx.fns.cuMemAlloc)(&raw mut ptr, bytes) };
    if alloc == CUDAStatus::CUDA_ERROR_OUT_OF_MEMORY {
        // Resync the free counter from the driver. It tracks total - allocated
        // and over-reports when another process holds VRAM.
        let (mut free, mut total) = (0usize, 0usize);
        if unsafe { (ctx.fns.cuMemGetInfo)(&raw mut free, &raw mut total) } == CUDAStatus::CUDA_SUCCESS {
            free_bytes.store(free as u64, Ordering::SeqCst);
        }
    }
    alloc.check(ErrorStatus::MemoryAllocation)?;
    assert!(ptr.is_multiple_of(8), "Memory is not 8-byte aligned!");
    Ok(CUDABuffer { ptr })
}

pub(super) fn free_buffer(ctx: &CudaMemCtx, buffer: CUDABuffer) {
    let _ = unsafe { (ctx.fns.cuMemFree)(buffer.ptr) }.check(ErrorStatus::MemoryDeallocation);
}

pub(super) fn sync_for_free(ctx: &CudaMemCtx) {
    let _ = unsafe { (ctx.fns.cuCtxSynchronize)() }.check(ErrorStatus::KernelSync);
}

#[derive(Debug)]
pub struct CUDADevice {
    tx: Sender<CUDACommand>,
    device: CUdevice,
    /// Real CUDA driver ordinal (nvidia-smi id), set at init. Not the pool ordinal.
    pub(crate) dev_id: u32,
    memory_pool: Pool,
    dev_info: Arc<DeviceInfo>,
    pub compute_capability: [c_int; 2],
}

/// Partition-held handle of a worker-captured graph executable. Dropping
/// it destroys the graph on the worker (fire-and-forget — drop never
/// blocks or fails loudly).
#[derive(Debug)]
pub(super) struct CudaGraph {
    id: CudaGraphId,
    tx: Sender<CUDACommand>,
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        let _ = self.tx.send(CUDACommand::DestroyGraph { id: self.id });
    }
}

#[derive(Debug)]
pub(super) struct CUDAProgram {
    module: CUmodule,
    function: CUfunction,
    lws: [u32; 3],
    gws: Vec<GwsDim>,
    /// Per-`Param` kinds in head order, used at submission to split launch
    /// args into reads (`Global`), writes (`GlobalMut`) and variable slots.
    params: Vec<ParamKind>,
    /// Device-resident scalar slots for direct launches (`LaunchTimed`),
    /// 8 bytes per `ParamKind::Variable`.
    var_device: CUdeviceptr,
    /// Host staging image of `var_device` (kept alive across async uploads).
    var_host: Vec<u8>,
}

#[derive(Debug)]
pub(super) struct CUDAStream {
    stream: CUstream,
}

/// Worker-side id of a captured CUDA graph executable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct CudaGraphId(u32);

impl From<usize> for CudaGraphId {
    fn from(value: usize) -> Self {
        CudaGraphId(u32::try_from(value).unwrap())
    }
}

impl From<CudaGraphId> for usize {
    fn from(value: CudaGraphId) -> Self {
        value.0 as usize
    }
}

impl SlabId for CudaGraphId {
    const ZERO: Self = Self(0);
    const NULL: Self = Self(u32::MAX);

    fn inc(&mut self) {
        self.0 += 1;
    }
}

/// A captured partition executable plus the original graph whose kernel
/// nodes it was instantiated from. The graph stays alive so every replay can
/// patch changed buffer pointers and grid extents in place through
/// `cuGraphExecKernelNodeSetParams`. Scalar variables live in `var_device`
/// and are copied into place before each launch, so an unchanged set of
/// buffer pointers and grids can relaunch the executable directly.
pub(super) struct CapturedGraph {
    exec: CUgraphExec,
    graph: CUgraph,
    /// Kernel-node handles, one per launch command in capture order.
    nodes: Vec<CUgraphNode>,
    /// Per-launch metadata for incremental node patching.
    launches: Vec<GraphLaunch>,
    /// Flat kernel-arg values (buffer pointers and variable-slot pointers),
    /// in launch order, matching the currently instantiated graph nodes.
    arg_values: Vec<u64>,
    /// Per-launch grid extents matching the current graph nodes.
    grids: Vec<[u32; 3]>,
    /// Device-resident variable slots for every launch in this graph, 8
    /// bytes per variable argument occurrence.
    var_device: CUdeviceptr,
    /// Host staging image of `var_device`.
    var_host: Vec<u8>,
    /// Unique variable slots in device-slot order; every occurrence of a slot
    /// points at the same 8-byte device entry.
    var_slots: Vec<OpId>,
    /// Slot regions (chunk + offset) last bound into this graph; unchanged
    /// regions relaunch without rebuilding the flattened arg vector.
    regions: Map<OpId, (ChunkId, usize)>,
    /// Static output/alias layout used to allocate replay slots.
    layout: Vec<LayoutItem>,
    /// Launch indices whose grid depends on a variable value.
    dynamic_launches: Vec<usize>,
    /// Chunks owned by the graph for intermediate outputs that die inside
    /// this partition; reused across replays so their addresses stay stable.
    slot_chunks: Map<OpId, ChunkId>,
    /// Bound slot regions and resolved dimensions the cached layout was built
    /// for; a replay repeating both can reuse the layout without rewalking it.
    bound: Vec<(OpId, ChunkId, usize)>,
    resolved_dims: Vec<(OpId, Dim)>,
}

/// One static slot-allocation step derived from a partition's commands.
enum LayoutItem {
    Alias {
        class: OpId,
        to: OpId,
    },
    Output {
        slot: OpId,
        dtype: crate::DType,
        dims: Vec<OpId>,
        dead: bool,
    },
}

/// One cached graph node's launch metadata used on the replay fast path.
pub(super) struct GraphLaunch {
    node: CUgraphNode,
    program: ProgramId,
    /// Start and length of this launch's args in `CapturedGraph::arg_values`.
    arg_off: u32,
    arg_len: u32,
    /// Launch args (for evaluating grid expressions that reference a
    /// variable argument); empty when the grid is fully constant.
    grid_args: Vec<OpId>,
    dynamic_grid: bool,
}

/// Worker reply to `Replay`: freshly allocated chunks plus the captured
/// graph id (`None` when nothing was captured: dry run or direct submit).
/// Fresh triples carry the region length (evaluated bytes, offset 0) so the
/// caller names the live region on the (possibly over-allocated) chunk.
pub(super) struct ReplayResult {
    pub fresh: Vec<(OpId, ChunkId, usize)>,
    pub graph: Option<CudaGraphId>,
}

enum CUDACommand {
    Allocate {
        bytes: Dim,
        reply: Sender<Result<ChunkId, BackendError>>,
    },
    Dispose,
    Release {
        buffer_id: ChunkId,
    },
    /// Blocking read-back: the reply is sent after the data arrived in
    /// host memory. This is a sync point — all pending work is submitted
    /// and the device is drained first.
    PoolToHost {
        src: ChunkId,
        dst: *mut u8,
        bytes: Dim,
        reply: Sender<Result<(), BackendError>>,
    },
    /// Blocking barrier: the reply is sent after every stream has drained,
    /// i.e. every command submitted before this one has completed. Unlike
    /// the opening drain in `Replay` (which is a scheduling primitive and
    /// cannot report), a failure here is returned to the caller.
    Synchronize {
        reply: Sender<Result<(), BackendError>>,
    },
    /// Export the device pointer, context and in-flight barrier events of a
    /// buffer so another device's worker can copy from it (peer-copy source side).
    Compile {
        lws: [u32; 3],
        gws: Vec<GwsDim>,
        /// Per-`Param` kinds in head order, used at submission to split launch
        /// args into reads (`Global`) and writes (`GlobalMut`).
        params: Vec<ParamKind>,
        name: Box<str>,
        ptx: Vec<u8>,
        reply: Sender<Result<DeviceProgramId, BackendError>>,
    },
    /// Timed launch for autotune: flush + drain first (uncontended timing),
    /// then launch solo on one stream, bracket with timing events, reply nanos.
    LaunchTimed {
        program_id: DeviceProgramId,
        args: Vec<LaunchArg>,
        reply: Sender<Result<u64, BackendError>>,
    },
    /// Execute a preplanned partition: allocate unbound defs from their
    /// specs, capture to a CUDA graph on first sight (or patch + relaunch
    /// the `graph` executable), launch, reply fresh chunks + graph id.
    /// Dynamic-shape repeats (vars mismatch) recapture in place
    /// under the same id.
    Replay {
        cmds: Arc<Vec<Cmd>>,
        /// Bound slots (inputs + kept outputs): queue-local slot to resident chunk.
        bound: Vec<(OpId, ChunkId, usize)>,
        /// Scalar values for variable slots.
        vars: Vec<(OpId, Constant)>,
        /// Resolved allocation dimensions.
        dims: Vec<(OpId, Dim)>,
        /// Static stream assignment per command (slot affinity from
        /// schedule) and cross-stream producer edges by command index.
        /// Same-stream launches need no edge (FIFO); the opening drain
        /// covers bound inputs from previous partitions.
        queues: Arc<Vec<usize>>,
        waits: Arc<Vec<Vec<usize>>>,
        /// Slots whose last use is inside this partition; their output
        /// chunks stay worker-owned instead of being returned to the caller.
        dead: Arc<Set<OpId>>,
        /// Device-side reuse hint: a live captured-graph id, if any.
        graph: Option<CudaGraphId>,
        reply: Sender<Result<ReplayResult, BackendError>>,
    },
    /// Blocking host-to-device upload for Copy partitions into CUDA.
    /// The host pointer stays valid for the roundtrip (caller holds the
    /// host pool lock across send + recv).
    CopyHtoD {
        src: *const u8,
        dst: ChunkId,
        dst_offset: usize,
        bytes: Dim,
        reply: Sender<Result<(), BackendError>>,
    },
    /// Blocking upload straight from a file mapping: registers the mapped
    /// range for DMA, uploads, unregisters — all on the worker thread, which
    /// owns the CUDA context (caller threads have none). No staging buffer,
    /// no read call.
    CopyDiskToD {
        ptr: *const u8,
        extent: Dim,
        bytes: Dim,
        dst: ChunkId,
        dst_offset: usize,
        reply: Sender<Result<(), BackendError>>,
    },
    /// Blocking same-device device-to-device copy (single pool).
    CopyDtoD {
        src: ChunkId,
        src_offset: usize,
        dst: ChunkId,
        dst_offset: usize,
        bytes: Dim,
        reply: Sender<Result<(), BackendError>>,
    },
    /// Destroy a captured graph exec (from `CudaGraph::drop`): tolerant —
    /// an unknown id is already gone.
    DestroyGraph {
        id: CudaGraphId,
    },
    ReleaseProgram {
        program_id: DeviceProgramId,
    },
}

unsafe impl Send for CUDACommand {}

/// Resolved CUDA driver symbols (`Copy`, so each pool owns its copy and no
/// process-global driver handle is needed). The `Library` itself lives in an
/// `Arc` on each pool + worker thread, OpenCL-style, keeping symbols valid.
#[derive(Debug, Clone, Copy)]
pub(super) struct CudaFns {
    cuInit: unsafe extern "C" fn(c_uint) -> CUDAStatus,
    cuDriverGetVersion: unsafe extern "C" fn(*mut c_int) -> CUDAStatus,
    cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUDAStatus,
    cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUDAStatus,
    cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUDAStatus,
    cuDeviceComputeCapability: unsafe extern "C" fn(*mut c_int, *mut c_int, CUdevice) -> CUDAStatus,
    cuDeviceTotalMem: unsafe extern "C" fn(*mut usize, CUdevice) -> CUDAStatus,
    cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, CUdevice_attribute, CUdevice) -> CUDAStatus,
    cuCtxCreate: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUDAStatus,
    cuCtxSynchronize: unsafe extern "C" fn() -> CUDAStatus,
    cuMemAlloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUDAStatus,
    cuMemGetInfo: unsafe extern "C" fn(*mut usize, *mut usize) -> CUDAStatus,
    cuMemFree: unsafe extern "C" fn(CUdeviceptr) -> CUDAStatus,
    cuMemcpyHtoD: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUDAStatus,
    cuMemcpyDtoH: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUDAStatus,
    cuMemcpyHtoDAsync: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUDAStatus,
    cuMemcpyDtoHAsync: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUDAStatus,
    cuModuleLoadDataEx:
        unsafe extern "C" fn(*mut CUmodule, *const c_void, c_uint, *mut CUjit_option, *mut *mut c_void) -> CUDAStatus,
    cuModuleGetFunction: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUDAStatus,
    cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUDAStatus,
    cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUDAStatus,
    cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUDAStatus,
    cuStreamQuery: unsafe extern "C" fn(CUstream) -> CUDAStatus,
    cuStreamWaitEvent: unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUDAStatus,
    cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUDAStatus,
    cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUDAStatus,
    cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUDAStatus,
    cuEventSynchronize: unsafe extern "C" fn(CUevent) -> CUDAStatus,
    /// Non-blocking poll: CUDA_SUCCESS if complete, CUDA_ERROR_NOT_READY if not.
    cuEventQuery: unsafe extern "C" fn(CUevent) -> CUDAStatus,
    /// Elapsed time between two completed events in milliseconds (needs
    /// timing-enabled events, i.e. NOT created with CU_EVENT_DISABLE_TIMING).
    cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUDAStatus,
    cuEventDestroy: unsafe extern "C" fn(CUevent) -> CUDAStatus,
    cuCtxEnablePeerAccess: unsafe extern "C" fn(CUcontext, c_uint) -> CUDAStatus,
    cuMemcpyPeerAsync: unsafe extern "C" fn(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, usize, CUstream) -> CUDAStatus,
    cuStreamBeginCapture: unsafe extern "C" fn(CUstream, CUstreamCaptureMode) -> CUDAStatus,
    cuStreamEndCapture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUDAStatus,
    cuGraphCreate: unsafe extern "C" fn(*mut CUgraph, c_uint) -> CUDAStatus,
    cuGraphAddKernelNode:
        unsafe extern "C" fn(*mut CUgraphNode, CUgraph, *const CUgraphNode, usize, *const CUDA_KERNEL_NODE_PARAMS) -> CUDAStatus,
    cuGraphInstantiate: unsafe extern "C" fn(*mut CUgraphExec, CUgraph, *mut c_void, *mut c_char, usize) -> CUDAStatus,
    cuGraphLaunch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUDAStatus,
    cuGraphExecDestroy: unsafe extern "C" fn(CUgraphExec) -> CUDAStatus,
    cuGraphDestroy: unsafe extern "C" fn(CUgraph) -> CUDAStatus,
    cuGraphExecKernelNodeSetParams: unsafe extern "C" fn(CUgraphExec, CUgraphNode, *const CUDA_KERNEL_NODE_PARAMS) -> CUDAStatus,
    cuMemcpyDtoDAsync: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUDAStatus,
}

/// Single entry point: builds pools + devices together in one enumeration,
/// publishes both tables, returns both. No init locks — `OnceLock::set`
/// publishes exactly once; losers' workers exit when their channels drop.
fn backend() -> Result<(&'static Vec<Mutex<CUDAMemoryPool>>, &'static Vec<Mutex<CUDADevice>>), BackendError> {
    if let Some(pools) = CUDA_POOLS.get()
        && let Some(devs) = CUDA_DEVICES.get()
    {
        return Ok((pools, devs));
    }
    let (pools, devs) = initialize_backend()?;
    let _ = CUDA_POOLS.set(pools);
    let _ = CUDA_DEVICES.set(devs);
    match (CUDA_POOLS.get(), CUDA_DEVICES.get()) {
        (Some(pools), Some(devs)) => Ok((pools, devs)),
        _ => Err(BackendError { status: ErrorStatus::Initialization, context: "CUDA init failed".into() }),
    }
}

pub(super) fn pool(id: u16) -> Result<&'static Mutex<CUDAMemoryPool>, BackendError> {
    backend()?.0.get(id as usize).ok_or_else(|| no_pool(id))
}

fn no_pool(id: u16) -> BackendError {
    BackendError { status: ErrorStatus::Initialization, context: format!("Pool::Cuda({id}) is not available").into() }
}

fn load_driver() -> Result<(Arc<Library>, Vec<i32>, CudaFns), BackendError> {
    let debug_dev = super::debug_backends();
    let config = super::config();
    if let Some(device_ids) = &config.cuda.device_ids
        && device_ids.is_empty()
    {
        if debug_dev {
            println!("[cuda] configured out");
        }
        return Err(BackendError { status: ErrorStatus::Initialization, context: "[cuda] configured out".into() });
    }

    let cuda_paths = [
        "libcuda.so.1",
        "libcuda.so",
        "/lib64/libcuda.so",
        "/lib/libcuda.so",
        "/usr/lib64/libcuda.so",
        "/usr/lib/libcuda.so",
        "/lib/x86_64-linux-gnu/libcuda.so",
        "/lib64/x86_64-linux-gnu/libcuda.so",
    ];
    let cuda = cuda_paths.into_iter().find_map(|path| unsafe { Library::new(path) }.ok());

    let Some(cuda) = cuda else {
        if debug_dev {
            println!("[cuda] libcuda.so not found");
        }
        return Err(BackendError { status: ErrorStatus::DyLibNotFound, context: "[cuda] libcuda.so not found.".into() });
    };

    let cuInit: unsafe extern "C" fn(c_uint) -> CUDAStatus = *unsafe { cuda.get(b"cuInit\0") }?;
    let cuDriverGetVersion: unsafe extern "C" fn(*mut c_int) -> CUDAStatus = *unsafe { cuda.get(b"cuDriverGetVersion\0") }?;
    let cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUDAStatus = *unsafe { cuda.get(b"cuDeviceGetCount\0") }?;
    let cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUDAStatus = *unsafe { cuda.get(b"cuDeviceGet\0") }?;
    let cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUDAStatus =
        *unsafe { cuda.get(b"cuDeviceGetName\0") }?;
    let cuDeviceComputeCapability: unsafe extern "C" fn(*mut c_int, *mut c_int, CUdevice) -> CUDAStatus =
        *unsafe { cuda.get(b"cuDeviceComputeCapability\0") }?;
    let cuDeviceTotalMem: unsafe extern "C" fn(*mut usize, CUdevice) -> CUDAStatus =
        *unsafe { cuda.get(b"cuDeviceTotalMem_v2\0") }?;
    let cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, CUdevice_attribute, CUdevice) -> CUDAStatus =
        *unsafe { cuda.get(b"cuDeviceGetAttribute\0") }?;
    let cuCtxCreate: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUDAStatus =
        *unsafe { cuda.get(b"cuCtxCreate_v2\0") }?;
    let cuCtxSynchronize: unsafe extern "C" fn() -> CUDAStatus = *unsafe { cuda.get(b"cuCtxSynchronize\0") }?;
    //let cuMemAllocAsync = *unsafe { cuda.get(b"cuMemAllocAsync\0") }?;
    let cuMemAlloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUDAStatus = *unsafe { cuda.get(b"cuMemAlloc_v2\0") }?;
    let cuMemGetInfo: unsafe extern "C" fn(*mut usize, *mut usize) -> CUDAStatus = *unsafe { cuda.get(b"cuMemGetInfo_v2\0") }?;
    //let cuMemFreeAsync = *unsafe { cuda.get(b"cuMemFreeAsync\0") }?;
    let cuMemFree: unsafe extern "C" fn(CUdeviceptr) -> CUDAStatus = *unsafe { cuda.get(b"cuMemFree_v2\0") }?;
    let cuMemcpyHtoD: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUDAStatus =
        *unsafe { cuda.get(b"cuMemcpyHtoD_v2\0") }?;
    let cuMemcpyDtoH: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUDAStatus =
        *unsafe { cuda.get(b"cuMemcpyDtoH_v2\0") }?;
    let cuMemcpyHtoDAsync: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUDAStatus =
        *unsafe { cuda.get(b"cuMemcpyHtoDAsync_v2\0") }?;
    let cuMemcpyDtoHAsync: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUDAStatus =
        *unsafe { cuda.get(b"cuMemcpyDtoHAsync_v2\0") }?;
    //let cuMemcpyPeer = *unsafe { cuda.get(b"cuMemcpyPeer\0") }?;
    //let cuCtxSetCurrent = *unsafe { cuda.get(b"cuCtxGetCurrent\0") };
    //let cuCtxDestroy = *unsafe { cuda.get(b"cuCtxDestroy_v2\0") }?;
    let cuModuleLoadDataEx: unsafe extern "C" fn(
        *mut CUmodule,
        *const c_void,
        c_uint,
        *mut CUjit_option,
        *mut *mut c_void,
    ) -> CUDAStatus = *unsafe { cuda.get(b"cuModuleLoadDataEx\0") }?;
    let cuModuleGetFunction: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUDAStatus =
        *unsafe { cuda.get(b"cuModuleGetFunction\0") }?;
    let cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUDAStatus = *unsafe { cuda.get(b"cuLaunchKernel\0") }?;
    let cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUDAStatus = *unsafe { cuda.get(b"cuStreamCreate\0") }?;
    let cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUDAStatus = *unsafe { cuda.get(b"cuStreamSynchronize\0") }?;
    let cuStreamQuery: unsafe extern "C" fn(CUstream) -> CUDAStatus = *unsafe { cuda.get(b"cuStreamQuery\0") }?;
    let cuStreamWaitEvent: unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUDAStatus =
        *unsafe { cuda.get(b"cuStreamWaitEvent\0") }?;
    //let cuStreamDestroy = *unsafe { cuda.get(b"cuStreamDestroy\0") }?;
    let cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUDAStatus = *unsafe { cuda.get(b"cuModuleUnload\0") }?;
    let cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUDAStatus = *unsafe { cuda.get(b"cuEventCreate\0") }?;
    let cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUDAStatus = *unsafe { cuda.get(b"cuEventRecord\0") }?;
    let cuEventSynchronize: unsafe extern "C" fn(CUevent) -> CUDAStatus = *unsafe { cuda.get(b"cuEventSynchronize\0") }?;
    let cuEventQuery: unsafe extern "C" fn(CUevent) -> CUDAStatus = *unsafe { cuda.get(b"cuEventQuery\0") }?;
    let cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUDAStatus =
        *unsafe { cuda.get(b"cuEventElapsedTime\0") }?;
    let cuEventDestroy: unsafe extern "C" fn(CUevent) -> CUDAStatus = *unsafe { cuda.get(b"cuEventDestroy\0") }?;
    let cuCtxEnablePeerAccess: unsafe extern "C" fn(CUcontext, c_uint) -> CUDAStatus =
        *unsafe { cuda.get(b"cuCtxEnablePeerAccess\0") }?;
    let cuMemcpyPeerAsync: unsafe extern "C" fn(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, usize, CUstream) -> CUDAStatus =
        *unsafe { cuda.get(b"cuMemcpyPeerAsync\0") }?;
    let cuStreamBeginCapture: unsafe extern "C" fn(CUstream, CUstreamCaptureMode) -> CUDAStatus =
        *unsafe { cuda.get(b"cuStreamBeginCapture_v2\0") }?;
    let cuStreamEndCapture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUDAStatus =
        *unsafe { cuda.get(b"cuStreamEndCapture\0") }?;
    let cuGraphCreate: unsafe extern "C" fn(*mut CUgraph, c_uint) -> CUDAStatus = *unsafe { cuda.get(b"cuGraphCreate\0") }?;
    let cuGraphAddKernelNode: unsafe extern "C" fn(
        *mut CUgraphNode,
        CUgraph,
        *const CUgraphNode,
        usize,
        *const CUDA_KERNEL_NODE_PARAMS,
    ) -> CUDAStatus = *unsafe { cuda.get(b"cuGraphAddKernelNode_v2\0") }?;
    let cuGraphInstantiate: unsafe extern "C" fn(*mut CUgraphExec, CUgraph, *mut c_void, *mut c_char, usize) -> CUDAStatus =
        *unsafe { cuda.get(b"cuGraphInstantiate_v2\0") }?;
    let cuGraphLaunch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUDAStatus = *unsafe { cuda.get(b"cuGraphLaunch\0") }?;
    let cuGraphExecDestroy: unsafe extern "C" fn(CUgraphExec) -> CUDAStatus = *unsafe { cuda.get(b"cuGraphExecDestroy\0") }?;
    let cuGraphDestroy: unsafe extern "C" fn(CUgraph) -> CUDAStatus = *unsafe { cuda.get(b"cuGraphDestroy\0") }?;
    let cuGraphExecKernelNodeSetParams: unsafe extern "C" fn(
        CUgraphExec,
        CUgraphNode,
        *const CUDA_KERNEL_NODE_PARAMS,
    ) -> CUDAStatus = *unsafe { cuda.get(b"cuGraphExecKernelNodeSetParams_v2\0") }?;
    let cuMemcpyDtoDAsync: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUDAStatus =
        *unsafe { cuda.get(b"cuMemcpyDtoDAsync_v2\0") }?;
    //let cuCtxDestroy: unsafe extern "C" fn(CUcontext) -> CUDAStatus = *unsafe { cuda.get(b"cuCtxDestroy_v2\0") }?;
    //let cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUDAStatus = *unsafe { cuda.get(b"cuDevicePrimaryCtxRetain\0") }?;

    if let Err(err) = unsafe { cuInit(0) }.check(ErrorStatus::Initialization) {
        if debug_dev {
            println!("[cuda] cuInit failed: {err:?}");
        }
        return Err(err);
    }
    let mut driver_version = 0;
    unsafe { cuDriverGetVersion(&raw mut driver_version) }.check(ErrorStatus::DeviceQuery)?;
    let mut num_devices = 0;
    unsafe { cuDeviceGetCount(&raw mut num_devices) }.check(ErrorStatus::DeviceQuery)?;
    if num_devices == 0 {
        return Err(BackendError { status: ErrorStatus::DeviceEnumeration, context: "[CUDA] no available device.".into() });
    }
    let device_ids: Vec<i32> =
        (0..num_devices).filter(|id| config.cuda.device_ids.as_ref().is_none_or(|ids| ids.contains(id))).collect();
    if debug_dev && !device_ids.is_empty() {
        println!(
            "[cuda] driver version {}.{} on devices:",
            driver_version / 1000,
            (driver_version - (driver_version / 1000 * 1000)) / 10
        );
    }
    let fns = CudaFns {
        cuInit,
        cuDriverGetVersion,
        cuDeviceGetCount,
        cuDeviceGet,
        cuDeviceGetName,
        cuDeviceComputeCapability,
        cuDeviceTotalMem,
        cuDeviceGetAttribute,
        cuCtxCreate,
        cuCtxSynchronize,
        cuMemAlloc,
        cuMemGetInfo,
        cuMemFree,
        cuMemcpyHtoD,
        cuMemcpyDtoH,
        cuMemcpyHtoDAsync,
        cuMemcpyDtoHAsync,
        cuModuleLoadDataEx,
        cuModuleGetFunction,
        cuLaunchKernel,
        cuStreamCreate,
        cuStreamSynchronize,
        cuStreamQuery,
        cuStreamWaitEvent,
        cuModuleUnload,
        cuEventCreate,
        cuEventRecord,
        cuEventSynchronize,
        cuEventQuery,
        cuEventElapsedTime,
        cuEventDestroy,
        cuCtxEnablePeerAccess,
        cuMemcpyPeerAsync,
        cuStreamBeginCapture,
        cuStreamEndCapture,
        cuGraphCreate,
        cuGraphAddKernelNode,
        cuGraphInstantiate,
        cuGraphLaunch,
        cuGraphExecDestroy,
        cuGraphDestroy,
        cuGraphExecKernelNodeSetParams,
        cuMemcpyDtoDAsync,
    };
    let lib = Arc::new(cuda);
    Ok((lib, device_ids, fns))
}

/// Spawns one GPU's worker thread (owns the CUDA context) and returns nothing;
/// all communication goes through the pool's channel. Moved verbatim out of
/// the old `initialize_device` so pool init can run without device init.
fn spawn_worker(
    fns: CudaFns,
    lib: Arc<Library>,
    device: CUdevice,
    dev_ordinal: i32,
    debug_dev: bool,
    rx: Receiver<CUDACommand>,
    free_bytes_atomic: Arc<AtomicU64>,
    pool: Pool,
) {
    let CudaFns {
        cuCtxCreate,
        cuDeviceGetAttribute,
        cuEventCreate,
        cuEventDestroy,
        cuEventQuery,
        cuEventElapsedTime,
        cuEventRecord,
        cuEventSynchronize,
        cuCtxEnablePeerAccess,
        cuMemcpyPeerAsync,
        cuLaunchKernel,
        cuMemAlloc,
        cuMemGetInfo,
        cuMemFree,
        cuMemcpyDtoH,
        cuMemcpyDtoHAsync,
        cuMemcpyHtoD,
        cuMemcpyHtoDAsync,
        cuModuleGetFunction,
        cuModuleLoadDataEx,
        cuModuleUnload,
        cuStreamCreate,
        cuStreamSynchronize,
        cuStreamQuery,
        cuStreamWaitEvent,
        cuStreamBeginCapture,
        cuStreamEndCapture,
        cuGraphCreate,
        cuGraphAddKernelNode,
        cuGraphInstantiate,
        cuGraphLaunch,
        cuGraphExecDestroy,
        cuGraphDestroy,
        cuGraphExecKernelNodeSetParams,
        cuMemcpyDtoDAsync,
        ..
    } = fns;
    std::thread::spawn(move || {
        let _lib = lib;
        //println!("INIT receiver");
        // Initialize raw CUDA context
        let mut context: CUcontext = ptr::null_mut();
        if let Err(e) = unsafe { cuCtxCreate(&raw mut context, 0, device) }.check(ErrorStatus::Initialization) {
            if debug_dev {
                println!("[cuda] context init failed: {e:?}");
            }
            return;
        }

        // Hardware queues (streams). Launches submit directly; graph
        // capture replays them via a captured CUDA graph. Non-blocking:
        // see CU_STREAM_NON_BLOCKING (blocking streams cannot express
        // cross-stream waits inside a capture). Safe: every launch and
        // copy takes an explicit stream here (no NULL-stream users),
        // intra-partition order is explicit event edges, and every fence
        // point (replay entry, update tier, copies, readback, timed
        // launches) drains all streams.
        let queue_count = super::config().cuda.queues.unwrap_or(8);
        let mut streams: Vec<CUDAStream> = Vec::new();
        for _ in 0..queue_count {
            let mut stream = ptr::null_mut();
            if let Err(err) =
                unsafe { cuStreamCreate(&raw mut stream, CU_STREAM_NON_BLOCKING) }.check(ErrorStatus::Initialization)
            {
                if debug_dev {
                    println!("[cuda] device {dev_ordinal}: stream init failed: {err:?}");
                }
                continue;
            }
            streams.push(CUDAStream { stream });
        }
        if streams.is_empty() {
            if debug_dev {
                println!("[cuda] device {dev_ordinal}: no streams created");
            }
            return;
        }
        // Per-axis max grid extents, checked against every evaluated
        // grid dimension before launching (see gws_from_kernel for the
        // compile-time counterpart covering constant dims).
        let mut max_grid = [0; 3];
        for (axis, attr) in [
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
        ]
        .into_iter()
        .enumerate()
        {
            let mut value: c_int = 0;
            if let Err(err) = unsafe { (cuDeviceGetAttribute)(&raw mut value, attr, device) }.check(ErrorStatus::DeviceQuery) {
                if debug_dev {
                    println!("[cuda] device {dev_ordinal}: grid dim query failed: {err:?}");
                }
                return;
            }
            max_grid[axis] = i64::from(value);
        }

        let mut chunks = ChunkPool::new(pool, Arc::clone(&free_bytes_atomic));
        let mut mem_ctx = MemCtx::Cuda(Box::new(CudaMemCtx { fns }));
        let mut programs: Slab<DeviceProgramId, CUDAProgram> = Slab::new();
        // Captured partition executables by worker-side id. The
        // partition holds the live handle; a stale id recaptures, a
        // vars-mismatched id updates in place under the same id.
        let mut graphs: Slab<CudaGraphId, CapturedGraph> = Slab::new();
        // This worker's pool identity: placements resolve through the shard
        // addressed to this pool.
        let my_pool = pool;

        // Worker loop
        'work_thread_loop: while let Ok(cmd) = recv_low_latency(&rx) {
            match cmd {
                CUDACommand::Allocate { bytes, reply } => {
                    let _ = reply.send(chunks.allocate(&mut mem_ctx, bytes));
                }
                CUDACommand::Release { buffer_id } => {
                    chunks.release(buffer_id);
                }
                CUDACommand::Dispose => {
                    let _ = unsafe { (cuStreamSynchronize)(streams[0].stream) }.check(ErrorStatus::MemoryDeallocation);
                    chunks.note_complete();
                    chunks.dispose(&mut mem_ctx);
                }
                CUDACommand::PoolToHost { src, dst, bytes, reply } => {
                    // Sync point: drain all submitted work, then read back.
                    // No scheduler state: launches are submitted directly.
                    if let Err(err) = unsafe { (cuStreamSynchronize)(streams[0].stream) }.check(ErrorStatus::MemoryCopyP2H) {
                        let _ = reply.send(Err(err));
                        continue 'work_thread_loop;
                    }
                    chunks.note_complete();
                    let Some(src_chunk) = chunks.chunks.get(src) else {
                        let _ = reply.send(Err(BackendError {
                            status: ErrorStatus::MemoryCopyP2H,
                            context: "readback of unknown buffer".into(),
                        }));
                        continue;
                    };
                    // Never read past the device buffer's allocation (the
                    // requested length comes from the dst side, which may
                    // carry a larger padded allocation).
                    let bytes = bytes.min(src_chunk.bytes as i64);
                    let src_ptr = src_chunk.buffer.cuda().ptr;
                    if let Err(err) =
                        unsafe { (cuMemcpyDtoH)(dst.cast(), src_ptr, bytes as usize) }.check(ErrorStatus::MemoryCopyP2H)
                    {
                        let _ = reply.send(Err(err));
                        continue;
                    }
                    let _ = reply.send(Ok(()));
                }
                CUDACommand::Synchronize { reply } => {
                    // Public barrier: drain all submitted work so the reply
                    // means "everything submitted before this command is done".
                    // Same drain as the opening drain in `Replay`, but the
                    // failure is reported instead of swallowed.
                    if let Err(err) = unsafe { (cuStreamSynchronize)(streams[0].stream) }.check(ErrorStatus::KernelSync) {
                        let _ = reply.send(Err(err));
                        continue 'work_thread_loop;
                    }
                    chunks.note_complete();
                    let _ = reply.send(Ok(()));
                }
                CUDACommand::Compile { lws, gws, params, name, ptx, reply } => {
                    //println!("name {name}, gws {gws:?}, lws {lws:?} ptx:\n{}", std::ffi::CString::from_vec_with_nul(ptx.clone()).unwrap().into_string().unwrap());

                    let mut module = ptr::null_mut();
                    if let Err(err) =
                        unsafe { (cuModuleLoadDataEx)(&raw mut module, ptx.as_ptr().cast(), 0, ptr::null_mut(), ptr::null_mut()) }
                            .check(ErrorStatus::KernelCompilation)
                    {
                        if debug_dev {
                            println!("[cuda] PTX compilation failed: {err:?}");
                        }
                        //panic!();
                        _ = reply.send(Err(err));
                        continue;
                    }
                    let mut function: CUfunction = ptr::null_mut();
                    // Don't forget that the name is null terminated string
                    if let Err(err) = unsafe { (cuModuleGetFunction)(&raw mut function, module, name.as_ptr().cast()) }
                        .check(ErrorStatus::KernelLaunch)
                    {
                        if debug_dev {
                            println!("[cuda] kernel launch failed: {err:?}\n");
                        }
                        _ = reply.send(Err(err));
                        continue;
                    }

                    if std::env::var_os("ZYX_SASS").is_some()
                        && let Ok(get_attr) = unsafe {
                            _lib.get::<unsafe extern "C" fn(*mut c_int, c_int, CUfunction) -> CUDAStatus>(b"cuFuncGetAttribute\0")
                        }
                    {
                        // CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1, NUM_REGS = 4
                        let mut n = 0i32;
                        let _ = unsafe { get_attr(&raw mut n, 1, function) };
                        let mut regs = 0i32;
                        let _ = unsafe { get_attr(&raw mut regs, 4, function) };
                        println!("[cuda] launched kernel: {n} bytes shared, {regs} registers");
                    }
                    let var_count = params.iter().filter(|k| matches!(k, ParamKind::Variable)).count();
                    let (var_device, var_host) = if var_count > 0 {
                        let bytes = var_count * 8;
                        let mut ptr: CUdeviceptr = 0;
                        if let Err(err) = unsafe { (cuMemAlloc)(&raw mut ptr, bytes) }.check(ErrorStatus::MemoryAllocation) {
                            let _ = reply.send(Err(err));
                            continue;
                        }
                        free_bytes_atomic.fetch_sub(bytes as u64, Ordering::SeqCst);
                        (ptr, vec![0u8; bytes])
                    } else {
                        (0, Vec::new())
                    };
                    let program_id = programs.push(CUDAProgram { module, function, lws, gws, params, var_device, var_host });
                    _ = reply.send(Ok(program_id));
                }
                CUDACommand::LaunchTimed { program_id, args, reply } => {
                    // Uncontended timing for autotune: drain all submitted
                    // work, then run the kernel solo bracketed by timing events.
                    if let Err(err) = unsafe { (cuStreamSynchronize)(streams[0].stream) }.check(ErrorStatus::KernelSync) {
                        let _ = reply.send(Err(err));
                        continue 'work_thread_loop;
                    }
                    chunks.note_complete();
                    let mut start = ptr::null_mut();
                    let mut end = ptr::null_mut();
                    // Default event flags include timing support (needed by
                    // cuEventElapsedTime); blocking-sync-only (0x2) events
                    // used elsewhere do not record timestamps.
                    if let Err(err) = unsafe { (cuEventCreate)(&raw mut start, 0) }.check(ErrorStatus::KernelSync) {
                        let _ = reply.send(Err(err));
                        continue;
                    }
                    if let Err(err) = unsafe { (cuEventCreate)(&raw mut end, 0) }.check(ErrorStatus::KernelSync) {
                        let _ = reply.send(Err(err));
                        continue;
                    }
                    let result = (|| -> Result<u64, BackendError> {
                        {
                            let program =
                                programs.iter_mut().find(|(id, _)| *id == program_id).map(|(_, p)| p).ok_or_else(|| {
                                    BackendError {
                                        status: ErrorStatus::KernelLaunch,
                                        context: "launch_timed: unknown program".into(),
                                    }
                                })?;
                            if !program.var_host.is_empty() {
                                program.var_host.fill(0);
                                let mut vi = 0usize;
                                for (arg, kind) in args.iter().zip(program.params.iter()) {
                                    if matches!(kind, ParamKind::Variable) {
                                        let LaunchArg::Variable(c) = arg else {
                                            return Err(BackendError {
                                                status: ErrorStatus::IncorrectKernelArg,
                                                context: "launch_timed: variable param got non-variable arg".into(),
                                            });
                                        };
                                        let bytes = c.to_le_bytes();
                                        assert!(bytes.len() <= 8, "variable wider than one slot");
                                        let off = vi * 8;
                                        program.var_host[off..off + bytes.len()].copy_from_slice(&bytes);
                                        vi += 1;
                                    }
                                }
                                debug_assert_eq!(vi, program.var_host.len() / 8);
                                if std::env::var("ZYX_DRY_RUN").is_err() {
                                    unsafe {
                                        (cuMemcpyHtoDAsync)(
                                            program.var_device,
                                            program.var_host.as_ptr().cast(),
                                            program.var_host.len(),
                                            streams[0].stream,
                                        )
                                    }
                                    .check(ErrorStatus::MemoryCopyP2P)?;
                                }
                            }
                        }
                        unsafe { (cuEventRecord)(start, streams[0].stream) }.check(ErrorStatus::KernelSync)?;
                        submit_launch(&programs, &chunks, program_id, &args, streams[0].stream, &max_grid, cuLaunchKernel)?;
                        chunks.note_submit();
                        unsafe { (cuEventRecord)(end, streams[0].stream) }.check(ErrorStatus::KernelSync)?;
                        unsafe { (cuEventSynchronize)(end) }.check(ErrorStatus::KernelSync)?;
                        let mut ms = 0f32;
                        unsafe { (cuEventElapsedTime)(&raw mut ms, start, end) }.check(ErrorStatus::KernelSync)?;
                        Ok((ms * 1_000_000.0) as u64)
                    })();
                    let _ = unsafe { (cuEventDestroy)(start) };
                    let _ = unsafe { (cuEventDestroy)(end) };
                    if result.is_ok() {
                        chunks.note_complete();
                    }
                    let _ = reply.send(result);
                }
                CUDACommand::Replay { cmds, bound, vars, dims, queues, waits, dead, graph, reply } => {
                    let dry_run = std::env::var("ZYX_DRY_RUN").is_ok();
                    let result = (|| -> Result<ReplayResult, BackendError> {
                        let dims_map: Map<OpId, Dim> = dims.iter().copied().collect();
                        let mut scalars: Map<OpId, Constant> = vars.iter().copied().collect();
                        if !dry_run && unsafe { (cuStreamQuery)(streams[0].stream) } == CUDAStatus::CUDA_SUCCESS {
                            // Stream already idle: record all prior submitted
                            // work complete so cached chunks are reusable.
                            // Otherwise launches simply queue on the same
                            // stream in order; no drain is needed.
                            chunks.note_complete();
                        }
                        let mut cached = graph
                            .filter(|id| graphs.contains_id(*id))
                            .and_then(|id| graphs.iter_mut().find(|(gid, _)| *gid == id).map(|(_, g)| g));
                        let mut fresh: Vec<(OpId, ChunkId, usize)> = Vec::new();
                        // Grid + block for a Module program under current
                        // scalars, addressed by queue-local slot. Duplicates
                        // submit_launch's evaluation: that fn submits, here
                        // only the geometry is needed for capture-time
                        // recording.
                        let geometry_of =
                            |program_id: DeviceProgramId, slots: &[OpId]| -> Result<([u32; 3], [u32; 3]), BackendError> {
                                let CUDAProgram { lws, gws, .. } = &programs[program_id];
                                let grid = |gdim: &GwsDim| -> Dim {
                                    gdim.eval(&mut |ordinal| {
                                        scalars
                                            .get(&slots[ordinal])
                                            .and_then(|c| c.as_dim())
                                            .expect("gws param must be a Variable slot")
                                    })
                                };
                                let default_gws = GwsDim::Const(1);
                                let (gx, gy, gz) = (
                                    grid(gws.first().unwrap_or(&default_gws)),
                                    grid(gws.get(1).unwrap_or(&default_gws)),
                                    grid(gws.get(2).unwrap_or(&default_gws)),
                                );
                                if gx < 0 || gy < 0 || gz < 0 || gx > max_grid[0] || gy > max_grid[1] || gz > max_grid[2] {
                                    return Err(BackendError {
                                        status: ErrorStatus::KernelLaunch,
                                        context: format!("grid dims ({gx},{gy},{gz}) exceed device max {max_grid:?}").into(),
                                    });
                                }
                                Ok(([gx as u32, gy as u32, gz as u32], [lws[0], lws[1], lws[2]]))
                            };
                        // Enumerate variable argument occurrences across all
                        // launches: each gets an 8-byte device-resident slot
                        // that graph nodes point to.
                        let mut var_slots: Vec<OpId> = match cached.as_deref() {
                            Some(g) => g.var_slots.clone(),
                            None => {
                                let mut slots = Vec::new();
                                for cmd in cmds.iter() {
                                    let Cmd::Launch { program, args, .. } = cmd else { continue };
                                    let params = &programs[program.program_id].params;
                                    if params.len() != args.len() {
                                        return Err(BackendError {
                                            status: ErrorStatus::KernelLaunch,
                                            context: "replay: launch arg/param count changed".into(),
                                        });
                                    }
                                    for (slot, kind) in args.iter().zip(params.iter()) {
                                        if matches!(kind, ParamKind::Variable) && !slots.contains(slot) {
                                            slots.push(*slot);
                                        }
                                    }
                                }
                                slots
                            }
                        };
                        let var_count = var_slots.len();
                        let var_bytes = var_count * 8;
                        // Pack all current variable values into the host
                        // staging image (one 8-byte slot per unique variable).
                        let pack_vars = |host: &mut [u8], slots: &[OpId]| -> Result<usize, BackendError> {
                            host.fill(0);
                            for (idx, slot) in slots.iter().enumerate() {
                                let value = scalars.get(slot).ok_or_else(|| BackendError {
                                    status: ErrorStatus::KernelLaunch,
                                    context: format!("replay: variable slot {slot:?} is unbound").into(),
                                })?;
                                let bytes = value.to_le_bytes();
                                assert!(bytes.len() <= 8, "variable wider than one slot");
                                let off = idx * 8;
                                host[off..off + bytes.len()].copy_from_slice(&bytes);
                            }
                            Ok(slots.len())
                        };
                        // Stable cached layout: bound regions and resolved
                        // dimensions unchanged, so the captured layout only
                        // needs fresh output allocations and the variable
                        // upload (plus any changed dynamic grid).
                        if !dry_run
                            && let Some(g) = cached.as_deref_mut()
                            && g.bound == bound
                            && g.resolved_dims == dims
                        {
                            let mut fast_fresh: Vec<(OpId, ChunkId, usize)> = Vec::new();
                            let mut layout_matches = true;
                            for item in &g.layout {
                                if let LayoutItem::Output { slot, dtype, dims: odims, dead: false } = item {
                                    let bytes = odims.iter().map(|d| dims_map[d]).fold(dtype.bit_size() as i64 / 8, |a, b| a * b);
                                    if bytes < 0 {
                                        for &(_, prev, _) in &fast_fresh {
                                            chunks.release(prev);
                                        }
                                        return Err(BackendError {
                                            status: ErrorStatus::MemoryAllocation,
                                            context: format!("replay allocated negative bytes for {slot:?}").into(),
                                        });
                                    }
                                    let id = chunks.allocate(&mut mem_ctx, bytes)?;
                                    if g.regions.get(slot) != Some(&(id, 0)) {
                                        chunks.release(id);
                                        for &(_, prev, _) in &fast_fresh {
                                            chunks.release(prev);
                                        }
                                        layout_matches = false;
                                        break;
                                    }
                                    fast_fresh.push((*slot, id, bytes as usize));
                                }
                            }
                            if layout_matches {
                                if !g.var_host.is_empty() {
                                    let packed = pack_vars(&mut g.var_host, &g.var_slots)?;
                                    debug_assert_eq!(packed, g.var_slots.len());
                                    unsafe {
                                        (cuMemcpyHtoDAsync)(
                                            g.var_device,
                                            g.var_host.as_ptr().cast(),
                                            g.var_host.len(),
                                            streams[0].stream,
                                        )
                                    }
                                    .check(ErrorStatus::KernelLaunch)?;
                                }
                                let mut dirty_nodes: Vec<usize> = Vec::new();
                                for &idx in &g.dynamic_launches {
                                    let program = g.launches[idx].program;
                                    let (grid, _) = geometry_of(program.program_id, &g.launches[idx].grid_args)?;
                                    if grid != g.grids[idx] {
                                        g.grids[idx] = grid;
                                        dirty_nodes.push(idx);
                                    }
                                }
                                for idx in dirty_nodes {
                                    let node = g.launches[idx].node;
                                    let program = g.launches[idx].program;
                                    let off = g.launches[idx].arg_off as usize;
                                    let len = g.launches[idx].arg_len as usize;
                                    let grid = g.grids[idx];
                                    let CUDAProgram { function, lws, .. } = &programs[program.program_id];
                                    let function = *function;
                                    let lws = *lws;
                                    let start_ptr = g.arg_values[off..off + len].as_mut_ptr();
                                    let mut kernel_params: Vec<*mut core::ffi::c_void> =
                                        (0..len).map(|k| unsafe { start_ptr.add(k).cast() }).collect();
                                    let node_params = CUDA_KERNEL_NODE_PARAMS {
                                        func: function,
                                        grid_dim_x: grid[0],
                                        grid_dim_y: grid[1],
                                        grid_dim_z: grid[2],
                                        block_dim_x: lws[0],
                                        block_dim_y: lws[1],
                                        block_dim_z: lws[2],
                                        shared_mem_bytes: 0,
                                        kernel_params: kernel_params.as_mut_ptr(),
                                        extra: ptr::null_mut(),
                                        kern: ptr::null_mut(),
                                        ctx: ptr::null_mut(),
                                    };
                                    unsafe { (cuGraphExecKernelNodeSetParams)(g.exec, node, &node_params) }
                                        .check(ErrorStatus::KernelLaunch)?;
                                }
                                unsafe { (cuGraphLaunch)(g.exec, streams[0].stream) }.check(ErrorStatus::KernelLaunch)?;
                                chunks.note_submit();
                                return Ok(ReplayResult { fresh: fast_fresh, graph });
                            }
                        }
                        // Resident (chunk, offset) by slot, then fresh allocations.
                        let mut slot_chunk: Map<OpId, (ChunkId, usize)> = Map::default();
                        slot_chunk.reserve(bound.len() + cmds.len() * 2);
                        for &(s, c, o) in &bound {
                            slot_chunk.insert(s, (c, o));
                        }
                        let mut dead_chunks: Map<OpId, ChunkId> = match cached.as_deref_mut() {
                            Some(g) if !dry_run => std::mem::take(&mut g.slot_chunks),
                            _ => {
                                let mut m = Map::default();
                                m.reserve(cmds.len());
                                m
                            }
                        };
                        let mut built_layout = if cached.is_none() {
                            let mut layout = Vec::new();
                            for cmd in cmds.iter() {
                                match cmd {
                                    Cmd::Launch { outputs, .. } => {
                                        for (slot, dtype, dims) in outputs {
                                            layout.push(LayoutItem::Output {
                                                slot: *slot,
                                                dtype: *dtype,
                                                dims: dims.clone(),
                                                dead: dead.contains(slot),
                                            });
                                        }
                                    }
                                    Cmd::Alias { class, to } => {
                                        layout.push(LayoutItem::Alias { class: *class, to: *to });
                                    }
                                    Cmd::Copy { .. } => unreachable!("copies are Copy partitions, never device runs"),
                                }
                            }
                            Some(layout)
                        } else {
                            None
                        };
                        {
                            let layout: &[LayoutItem] = match cached.as_ref() {
                                Some(g) => &g.layout[..],
                                None => &built_layout.as_ref().unwrap()[..],
                            };
                            for item in layout {
                                match item {
                                    LayoutItem::Alias { class, to } => {
                                        let region = *slot_chunk.get(to).ok_or_else(|| BackendError {
                                            status: ErrorStatus::KernelLaunch,
                                            context: format!("replay: alias target {to:?} is unplaced").into(),
                                        })?;
                                        slot_chunk.insert(*class, region);
                                    }
                                    LayoutItem::Output { slot, dtype, dims, dead: is_dead } => {
                                        if slot_chunk.contains_key(slot) {
                                            continue;
                                        }
                                        let bytes =
                                            dims.iter().map(|d| dims_map[d]).fold(dtype.bit_size() as i64 / 8, |a, b| a * b);
                                        if bytes < 0 {
                                            return Err(BackendError {
                                                status: ErrorStatus::MemoryAllocation,
                                                context: format!("replay allocated negative bytes for {slot:?}").into(),
                                            });
                                        }
                                        let needed = bytes as usize;
                                        if *is_dead {
                                            let old = dead_chunks.get(slot).copied();
                                            let id = match old {
                                                Some(chunk) if chunks.chunks.get(chunk).is_some_and(|c| c.bytes >= needed) => {
                                                    chunk
                                                }
                                                Some(chunk) => {
                                                    let id = chunks.allocate(&mut mem_ctx, bytes)?;
                                                    chunks.release(chunk);
                                                    dead_chunks.insert(*slot, id);
                                                    id
                                                }
                                                None => {
                                                    let id = chunks.allocate(&mut mem_ctx, bytes)?;
                                                    dead_chunks.insert(*slot, id);
                                                    id
                                                }
                                            };
                                            slot_chunk.insert(*slot, (id, 0));
                                        } else {
                                            let id = chunks.allocate(&mut mem_ctx, bytes)?;
                                            slot_chunk.insert(*slot, (id, 0));
                                            fresh.push((*slot, id, needed));
                                        }
                                    }
                                }
                            }
                        }
                        if dry_run {
                            for (_, chunk) in dead_chunks {
                                chunks.release(chunk);
                            }
                            return Ok(ReplayResult { fresh, graph: None });
                        }
                        // Slot resolution straight from the buffer slab.
                        // No Placement values are ever constructed here:
                        // they own their chunk and would release it.
                        let ptr_of = |slot: &OpId| -> Result<u64, BackendError> {
                            let (chunk, offset) = slot_chunk.get(slot).ok_or_else(|| BackendError {
                                status: ErrorStatus::KernelLaunch,
                                context: format!("replay: launch slot {slot:?} is unplaced").into(),
                            })?;
                            chunks.chunks.get(*chunk).map(|c| c.buffer.cuda().ptr + *offset as u64).ok_or_else(|| BackendError {
                                status: ErrorStatus::KernelLaunch,
                                context: format!("replay: unknown buffer for slot {slot:?}").into(),
                            })
                        };
                        // Build flat kernel arg values (buffer pointers and
                        // variable-slot pointers) for one launch.
                        let arg_values_of = |program_id: DeviceProgramId,
                                             args: &[OpId],
                                             var_device: CUdeviceptr,
                                             out: &mut Vec<u64>|
                         -> Result<(), BackendError> {
                            let params = &programs[program_id].params;
                            for (slot, kind) in args.iter().zip(params.iter()) {
                                match kind {
                                    ParamKind::Variable => {
                                        if !scalars.contains_key(slot) {
                                            return Err(BackendError {
                                                status: ErrorStatus::KernelLaunch,
                                                context: format!("replay: variable slot {slot:?} is unbound").into(),
                                            });
                                        }
                                        let idx = var_slots.iter().position(|s| s == slot).expect("variable slot scanned above");
                                        out.push(var_device + (idx * 8) as u64);
                                    }
                                    ParamKind::Global | ParamKind::GlobalMut => {
                                        out.push(ptr_of(slot)?);
                                    }
                                }
                            }
                            Ok(())
                        };
                        // Existing graph: scalar values now live in the
                        // device-resident slots, so an unchanged set of
                        // buffer pointers and grids relaunches the captured
                        // executable with just a variable-slot upload. A
                        // pointer/grid change patches the nodes in place.
                        if let Some(g) = cached {
                            g.slot_chunks = dead_chunks;
                            let var_device = g.var_device;
                            let regions_same = slot_chunk.len() == g.regions.len()
                                && slot_chunk.iter().all(|(slot, region)| g.regions.get(slot) == Some(region));
                            if regions_same {
                                // Stable layout: only variable values and
                                // dynamic-grid extents can change.
                                if !g.var_host.is_empty() {
                                    let packed = pack_vars(&mut g.var_host, &g.var_slots)?;
                                    debug_assert_eq!(packed, var_count);
                                    unsafe {
                                        (cuMemcpyHtoDAsync)(
                                            g.var_device,
                                            g.var_host.as_ptr().cast(),
                                            g.var_host.len(),
                                            streams[0].stream,
                                        )
                                    }
                                    .check(ErrorStatus::KernelLaunch)?;
                                }
                                let mut dirty_nodes: Vec<usize> = Vec::new();
                                for &idx in &g.dynamic_launches {
                                    let program = g.launches[idx].program;
                                    let (grid, _) = geometry_of(program.program_id, &g.launches[idx].grid_args)?;
                                    if grid != g.grids[idx] {
                                        g.grids[idx] = grid;
                                        dirty_nodes.push(idx);
                                    }
                                }
                                for idx in dirty_nodes {
                                    let node = g.launches[idx].node;
                                    let program = g.launches[idx].program;
                                    let off = g.launches[idx].arg_off as usize;
                                    let len = g.launches[idx].arg_len as usize;
                                    let grid = g.grids[idx];
                                    let CUDAProgram { function, lws, .. } = &programs[program.program_id];
                                    let function = *function;
                                    let lws = *lws;
                                    let start_ptr = g.arg_values[off..off + len].as_mut_ptr();
                                    let mut kernel_params: Vec<*mut core::ffi::c_void> =
                                        (0..len).map(|k| unsafe { start_ptr.add(k).cast() }).collect();
                                    let node_params = CUDA_KERNEL_NODE_PARAMS {
                                        func: function,
                                        grid_dim_x: grid[0],
                                        grid_dim_y: grid[1],
                                        grid_dim_z: grid[2],
                                        block_dim_x: lws[0],
                                        block_dim_y: lws[1],
                                        block_dim_z: lws[2],
                                        shared_mem_bytes: 0,
                                        kernel_params: kernel_params.as_mut_ptr(),
                                        extra: ptr::null_mut(),
                                        kern: ptr::null_mut(),
                                        ctx: ptr::null_mut(),
                                    };
                                    unsafe { (cuGraphExecKernelNodeSetParams)(g.exec, node, &node_params) }
                                        .check(ErrorStatus::KernelLaunch)?;
                                }
                                unsafe { (cuGraphLaunch)(g.exec, streams[0].stream) }.check(ErrorStatus::KernelLaunch)?;
                                chunks.note_submit();
                                return Ok(ReplayResult { fresh, graph });
                            }
                            g.regions = slot_chunk.clone();
                            g.bound = bound.clone();
                            g.resolved_dims = dims.clone();
                            let mut cur_values: Vec<u64> = Vec::with_capacity(g.arg_values.len());
                            let mut cur_grids: Vec<[u32; 3]> = Vec::with_capacity(g.grids.len());
                            for cmd in cmds.iter() {
                                let Cmd::Launch { program, args, .. } = cmd else { continue };
                                let (grid, _) = geometry_of(program.program_id, args)?;
                                cur_grids.push(grid);
                                arg_values_of(program.program_id, args, var_device, &mut cur_values)?;
                            }
                            if !g.var_host.is_empty() {
                                let packed = pack_vars(&mut g.var_host, &g.var_slots)?;
                                debug_assert_eq!(packed, var_count);
                                unsafe {
                                    (cuMemcpyHtoDAsync)(
                                        g.var_device,
                                        g.var_host.as_ptr().cast(),
                                        g.var_host.len(),
                                        streams[0].stream,
                                    )
                                }
                                .check(ErrorStatus::KernelLaunch)?;
                            }
                            if cur_grids != g.grids || cur_values != g.arg_values {
                                let mut off = 0usize;
                                let mut launch_idx = 0usize;
                                for cmd in cmds.iter() {
                                    let Cmd::Launch { program, args, .. } = cmd else { continue };
                                    let CUDAProgram { function, lws, .. } = &programs[program.program_id];
                                    let nargs = args.len();
                                    let slice = off..off + nargs;
                                    if cur_grids[launch_idx] != g.grids[launch_idx]
                                        || cur_values[slice.clone()] != g.arg_values[slice.clone()]
                                    {
                                        let node = *g.nodes.get(launch_idx).ok_or_else(|| BackendError {
                                            status: ErrorStatus::KernelLaunch,
                                            context: "replay: graph node count changed".into(),
                                        })?;
                                        let mut kernel_params: Vec<*mut core::ffi::c_void> =
                                            cur_values[slice].iter_mut().map(|v| (v as *mut u64).cast()).collect();
                                        let grid = cur_grids[launch_idx];
                                        let node_params = CUDA_KERNEL_NODE_PARAMS {
                                            func: *function,
                                            grid_dim_x: grid[0],
                                            grid_dim_y: grid[1],
                                            grid_dim_z: grid[2],
                                            block_dim_x: lws[0],
                                            block_dim_y: lws[1],
                                            block_dim_z: lws[2],
                                            shared_mem_bytes: 0,
                                            kernel_params: kernel_params.as_mut_ptr(),
                                            extra: ptr::null_mut(),
                                            kern: ptr::null_mut(),
                                            ctx: ptr::null_mut(),
                                        };
                                        unsafe { (cuGraphExecKernelNodeSetParams)(g.exec, node, &node_params) }
                                            .check(ErrorStatus::KernelLaunch)?;
                                    }
                                    off += nargs;
                                    launch_idx += 1;
                                }
                                if launch_idx != g.nodes.len() || off != cur_values.len() {
                                    return Err(BackendError {
                                        status: ErrorStatus::KernelLaunch,
                                        context: "replay: graph launch count changed".into(),
                                    });
                                }
                                g.arg_values = cur_values;
                                g.grids = cur_grids;
                            }
                            unsafe { (cuGraphLaunch)(g.exec, streams[0].stream) }.check(ErrorStatus::KernelLaunch)?;
                            chunks.note_submit();
                            return Ok(ReplayResult { fresh, graph });
                        }
                        // First replay: build the graph explicitly from the
                        // scheduled command order. Same-queue commands are
                        // chained in stream order; cross-queue RAW/WAR/WAW
                        // edges come directly from `waits`, so no stream
                        // capture or event nodes are needed.
                        let (var_device, mut var_host) = if var_bytes > 0 {
                            let mut ptr: CUdeviceptr = 0;
                            if let Err(err) =
                                unsafe { (cuMemAlloc)(&raw mut ptr, var_bytes) }.check(ErrorStatus::MemoryAllocation)
                            {
                                return Err(err);
                            }
                            free_bytes_atomic.fetch_sub(var_bytes as u64, Ordering::SeqCst);
                            (ptr, vec![0u8; var_bytes])
                        } else {
                            (0, Vec::new())
                        };
                        if !var_host.is_empty() {
                            let packed = match pack_vars(&mut var_host, &var_slots) {
                                Ok(v) => v,
                                Err(e) => {
                                    free_bytes_atomic.fetch_add(var_host.len() as u64, Ordering::SeqCst);
                                    let _ = unsafe { (cuMemFree)(var_device) }.check(ErrorStatus::MemoryDeallocation);
                                    return Err(e);
                                }
                            };
                            debug_assert_eq!(packed, var_count);
                        }
                        let built = (|| -> Result<
                            (CUgraph, CUgraphExec, Vec<CUgraphNode>, Vec<GraphLaunch>, Vec<u64>, Vec<[u32; 3]>),
                            BackendError,
                        > {
                            let mut graph_raw: CUgraph = ptr::null_mut();
                            unsafe { (cuGraphCreate)(&raw mut graph_raw, 0) }.check(ErrorStatus::KernelLaunch)?;
                            let inner = (|| -> Result<
                                (Vec<CUgraphNode>, Vec<GraphLaunch>, Vec<u64>, Vec<[u32; 3]>),
                                BackendError,
                            > {
                                let mut cmd_nodes: Vec<CUgraphNode> = vec![ptr::null_mut(); cmds.len()];
                                let mut last_on_queue: Vec<CUgraphNode> = vec![ptr::null_mut(); streams.len()];
                                let mut nodes: Vec<CUgraphNode> = Vec::new();
                                let mut launches: Vec<GraphLaunch> = Vec::new();
                                let mut arg_values: Vec<u64> = Vec::new();
                                let mut grids: Vec<[u32; 3]> = Vec::new();
                                for (idx, cmd) in cmds.iter().enumerate() {
                                    let Cmd::Launch { program, args, .. } = cmd else { continue };
                                    let CUDAProgram { function, lws, .. } = &programs[program.program_id];
                                    let function = *function;
                                    let (grid, _) = geometry_of(program.program_id, args)?;
                                    grids.push(grid);
                                    let start = arg_values.len();
                                    arg_values_of(program.program_id, args, var_device, &mut arg_values)?;
                                    let end = arg_values.len();
                                    let mut kernel_params: Vec<*mut core::ffi::c_void> =
                                        arg_values[start..end].iter_mut().map(|v| (v as *mut u64).cast()).collect();
                                    let q = queues[idx];
                                    let mut deps: Vec<CUgraphNode> = Vec::new();
                                    let prev = last_on_queue[q];
                                    if !prev.is_null() {
                                        deps.push(prev);
                                    }
                                    for &p in &waits[idx] {
                                        if let Some(&dep) = cmd_nodes.get(p)
                                            && !dep.is_null()
                                            && !deps.contains(&dep)
                                        {
                                            deps.push(dep);
                                        }
                                    }
                                    let node_params = CUDA_KERNEL_NODE_PARAMS {
                                        func: function,
                                        grid_dim_x: grid[0],
                                        grid_dim_y: grid[1],
                                        grid_dim_z: grid[2],
                                        block_dim_x: lws[0],
                                        block_dim_y: lws[1],
                                        block_dim_z: lws[2],
                                        shared_mem_bytes: 0,
                                        kernel_params: kernel_params.as_mut_ptr(),
                                        extra: ptr::null_mut(),
                                        kern: ptr::null_mut(),
                                        ctx: ptr::null_mut(),
                                    };
                                    let mut node: CUgraphNode = ptr::null_mut();
                                    unsafe {
                                        (cuGraphAddKernelNode)(&raw mut node, graph_raw, deps.as_ptr(), deps.len(), &node_params)
                                    }
                                    .check(ErrorStatus::KernelLaunch)?;
                                    cmd_nodes[idx] = node;
                                    last_on_queue[q] = node;
                                    nodes.push(node);
                                    let dynamic_grid =
                                        programs[program.program_id].gws.iter().any(|g| !matches!(g, GwsDim::Const(_)));
                                    launches.push(GraphLaunch {
                                        node,
                                        program: *program,
                                        arg_off: start as u32,
                                        arg_len: (end - start) as u32,
                                        grid_args: if dynamic_grid { args.clone() } else { Vec::new() },
                                        dynamic_grid,
                                    });
                                }
                                Ok((nodes, launches, arg_values, grids))
                            })();
                            let (nodes, launches, arg_values, grids) = match inner {
                                Ok(v) => v,
                                Err(e) => {
                                    let _ = unsafe { (cuGraphDestroy)(graph_raw) };
                                    return Err(e);
                                }
                            };
                            let mut exec: CUgraphExec = ptr::null_mut();
                            if let Err(e) =
                                unsafe { (cuGraphInstantiate)(&raw mut exec, graph_raw, ptr::null_mut(), ptr::null_mut(), 0) }
                                    .check(ErrorStatus::KernelLaunch)
                            {
                                let _ = unsafe { (cuGraphDestroy)(graph_raw) };
                                return Err(e);
                            }
                            Ok((graph_raw, exec, nodes, launches, arg_values, grids))
                        })();
                        let (graph_raw, exec, nodes, launches, arg_values, grids) = match built {
                            Ok(v) => v,
                            Err(e) => {
                                if var_device != 0 {
                                    free_bytes_atomic.fetch_add(var_host.len() as u64, Ordering::SeqCst);
                                    let _ = unsafe { (cuMemFree)(var_device) }.check(ErrorStatus::MemoryDeallocation);
                                }
                                return Err(e);
                            }
                        };
                        if !var_host.is_empty() {
                            unsafe {
                                (cuMemcpyHtoDAsync)(var_device, var_host.as_ptr().cast(), var_host.len(), streams[0].stream)
                            }
                            .check(ErrorStatus::KernelLaunch)?;
                        }
                        let dynamic_launches: Vec<usize> =
                            launches.iter().enumerate().filter(|(_, l)| l.dynamic_grid).map(|(i, _)| i).collect();
                        let id = graphs.push(CapturedGraph {
                            exec,
                            graph: graph_raw,
                            nodes,
                            launches,
                            arg_values,
                            grids,
                            var_device,
                            var_host,
                            var_slots,
                            regions: slot_chunk,
                            layout: built_layout.take().expect("capture path has no cached layout"),
                            dynamic_launches,
                            slot_chunks: dead_chunks,
                            bound: bound.clone(),
                            resolved_dims: dims.clone(),
                        });
                        unsafe { (cuGraphLaunch)(exec, streams[0].stream) }.check(ErrorStatus::KernelLaunch)?;
                        chunks.note_submit();
                        Ok(ReplayResult { fresh, graph: Some(id) })
                    })();
                    let _ = reply.send(result);
                }
                CUDACommand::CopyHtoD { src, dst, dst_offset, bytes, reply } => {
                    let result = (|| -> Result<(), BackendError> {
                        // Sync point: drain first so no in-flight writer
                        // aliases the fresh destination.
                        unsafe { (cuStreamSynchronize)(streams[0].stream) }.check(ErrorStatus::MemoryCopyP2P)?;
                        chunks.note_complete();
                        let Some(dst_chunk) = chunks.chunks.get(dst) else {
                            return Err(BackendError {
                                status: ErrorStatus::MemoryCopyP2P,
                                context: "upload into unknown buffer".into(),
                            });
                        };
                        assert!(dst_offset + bytes as usize <= dst_chunk.bytes, "CUDA upload past destination extent");
                        let dst_ptr = dst_chunk.buffer.cuda().ptr + dst_offset as u64;
                        if std::env::var("ZYX_DRY_RUN").is_err() {
                            unsafe { (cuMemcpyHtoDAsync)(dst_ptr, src.cast(), bytes as usize, streams[0].stream) }
                                .check(ErrorStatus::MemoryCopyP2P)?;
                            unsafe { (cuStreamSynchronize)(streams[0].stream) }.check(ErrorStatus::MemoryCopyP2P)?;
                        }
                        Ok(())
                    })();
                    let _ = reply.send(result);
                }
                CUDACommand::CopyDiskToD { ptr, extent, bytes, dst, dst_offset, reply } => {
                    let result = (|| -> Result<(), BackendError> {
                        unsafe { (cuStreamSynchronize)(streams[0].stream) }.check(ErrorStatus::MemoryCopyP2P)?;
                        chunks.note_complete();
                        let Some(dst_chunk) = chunks.chunks.get(dst) else {
                            return Err(BackendError {
                                status: ErrorStatus::MemoryCopyP2P,
                                context: "disk upload into unknown buffer".into(),
                            });
                        };
                        assert!(dst_offset + bytes as usize <= dst_chunk.bytes, "CUDA disk upload past destination extent");
                        // No pinning: the driver rejects registering file
                        // mappings, and async DMA needs none (registration
                        // is bandwidth-only, a measured optimization later).
                        // The caller clamps to the mapped extent already.
                        debug_assert!(bytes <= extent, "disk upload past the mapped extent");
                        let dst_ptr = dst_chunk.buffer.cuda().ptr + dst_offset as u64;
                        if std::env::var("ZYX_DRY_RUN").is_err() {
                            unsafe { (cuMemcpyHtoDAsync)(dst_ptr, ptr.cast(), bytes as usize, streams[0].stream) }
                                .check(ErrorStatus::MemoryCopyP2P)?;
                            unsafe { (cuStreamSynchronize)(streams[0].stream) }.check(ErrorStatus::MemoryCopyP2P)?;
                        }
                        Ok(())
                    })();
                    let _ = reply.send(result);
                }
                CUDACommand::CopyDtoD { src, src_offset, dst, dst_offset, bytes, reply } => {
                    let result = (|| -> Result<(), BackendError> {
                        unsafe { (cuStreamSynchronize)(streams[0].stream) }.check(ErrorStatus::MemoryCopyP2P)?;
                        chunks.note_complete();
                        let (src_ptr, dst_ptr) = match (chunks.chunks.get(src), chunks.chunks.get(dst)) {
                            (Some(s), Some(d)) => {
                                assert!(src_offset + bytes as usize <= s.bytes, "CUDA copy past source extent");
                                assert!(dst_offset + bytes as usize <= d.bytes, "CUDA copy past destination extent");
                                (s.buffer.cuda().ptr + src_offset as u64, d.buffer.cuda().ptr + dst_offset as u64)
                            }
                            _ => {
                                return Err(BackendError {
                                    status: ErrorStatus::MemoryCopyP2P,
                                    context: "device copy of unknown buffer".into(),
                                });
                            }
                        };
                        if std::env::var("ZYX_DRY_RUN").is_err() {
                            unsafe { (cuMemcpyDtoDAsync)(dst_ptr, src_ptr, bytes as usize, streams[0].stream) }
                                .check(ErrorStatus::MemoryCopyP2P)?;
                            unsafe { (cuStreamSynchronize)(streams[0].stream) }.check(ErrorStatus::MemoryCopyP2P)?;
                        }
                        Ok(())
                    })();
                    let _ = reply.send(result);
                }
                CUDACommand::DestroyGraph { id } => {
                    // Tolerant: an unknown id is already gone. Drain: the
                    // handle may drop while its launch is in flight.
                    let _ = unsafe { (cuStreamSynchronize)(streams[0].stream) }.check(ErrorStatus::KernelSync);
                    chunks.note_complete();
                    if graphs.contains_id(id) {
                        let old = unsafe { graphs.remove_and_return(id) };
                        let _ = unsafe { (cuGraphExecDestroy)(old.exec) }.check(ErrorStatus::Deinitialization);
                        let _ = unsafe { (cuGraphDestroy)(old.graph) }.check(ErrorStatus::Deinitialization);
                        if old.var_device != 0 {
                            free_bytes_atomic.fetch_add(old.var_host.len() as u64, Ordering::SeqCst);
                            let _ = unsafe { (cuMemFree)(old.var_device) }.check(ErrorStatus::MemoryDeallocation);
                        }
                        for (_, chunk) in old.slot_chunks {
                            chunks.release(chunk);
                        }
                    }
                }
                CUDACommand::ReleaseProgram { program_id } => {
                    let CUDAProgram { module, var_device, var_host, .. } = unsafe { programs.remove_and_return(program_id) };
                    let _ = unsafe { (cuModuleUnload)(module) }.check(ErrorStatus::Deinitialization);
                    if var_device != 0 {
                        free_bytes_atomic.fetch_add(var_host.len() as u64, Ordering::SeqCst);
                        let _ = unsafe { (cuMemFree)(var_device) }.check(ErrorStatus::MemoryDeallocation);
                    }
                }
            }
        }
        //println!("DEINIT receiver");
    });
}

/// Single backend initializer: enumerates GPUs once, spawns one worker per
/// GPU, and builds both the pool and device tables in the same loop.
/// Reads config directly; called via `backend()` which publishes both tables.
fn initialize_backend() -> Result<(Vec<Mutex<CUDAMemoryPool>>, Vec<Mutex<CUDADevice>>), BackendError> {
    let debug_dev = super::debug_backends();
    let (lib, device_ids, fns) = load_driver()?;
    let mut pools = Vec::new();
    let mut devs = Vec::new();
    for dev_ordinal in device_ids {
        let mut device = 0;
        if let Err(err) = unsafe { (fns.cuDeviceGet)(&raw mut device, dev_ordinal) }.check(ErrorStatus::DeviceEnumeration) {
            if debug_dev {
                println!("[cuda] device {dev_ordinal}: could not be enumerated: {err:?}.");
            }
            continue;
        }
        let mut device_name = [0; 100];
        let Ok(()) = unsafe { (fns.cuDeviceGetName)(device_name.as_mut_ptr(), 100, device) }.check(ErrorStatus::DeviceQuery)
        else {
            continue;
        };
        let mut major = 0;
        let mut minor = 0;
        let Ok(()) =
            unsafe { (fns.cuDeviceComputeCapability)(&raw mut major, &raw mut minor, device) }.check(ErrorStatus::DeviceQuery)
        else {
            continue;
        };
        let name: Box<str> =
            unsafe { std::ffi::CStr::from_ptr(device_name.as_ptr()) }.to_string_lossy().into_owned().into_boxed_str();
        if debug_dev {
            println!("[cuda] {name:?}, compute: {major}.{minor}");
        }
        let mut free_bytes = 0usize;
        let Ok(()) = unsafe { (fns.cuDeviceTotalMem)(&raw mut free_bytes, device) }.check(ErrorStatus::DeviceQuery) else {
            continue;
        };
        if debug_dev {
            println!("[cuda] device total memory: {} MB", free_bytes / (1024 * 1024));
        }
        let (tx, rx): (Sender<CUDACommand>, Receiver<CUDACommand>) = channel();
        let free_bytes_atomic = Arc::new(AtomicU64::new(free_bytes as u64));
        let index = devs.len();
        spawn_worker(
            fns,
            Arc::clone(&lib),
            device,
            dev_ordinal,
            debug_dev,
            rx,
            Arc::clone(&free_bytes_atomic),
            Pool::Cuda(index as u16),
        );
        pools.push(Mutex::new(CUDAMemoryPool {
            tx: tx.clone(),
            free_bytes: free_bytes_atomic,
            device,
            dev_ordinal,
            fns,
            _lib: Arc::clone(&lib),
        }));
        let mut dev = CUDADevice {
            tx,
            device,
            dev_info: Arc::new(DeviceInfo {
                compute: 1024 * 1024 * 1024 * 1024,
                max_global_work_dims: vec![64, 64, 64],
                max_local_threads: 1,
                max_local_work_dims: vec![1, 1, 1],
                local_mem_size: 0,
                max_register_bytes: 1024,
                preferred_vector_size: 16,
                tensor_cores: major >= 7,
                warp_size: 32,
                cc: [major, minor],
                dtype_capability: [DTypeCapability::none(); DType::N_DTYPES],
                has_native_exp2: true,
                supported_vec_lens: vec![2, 4, 8],
                vector_depth: 1,
                tenstorrent: false,
                tile: [1, 1],
                tile_sizes: vec![],
                mma_variants: if major >= 7 { cuda_mma_variants() } else { vec![] },
                num_circular_buffers: 0,
                has_openmp: false,
                name: name.clone(),
            }),
            memory_pool: Pool::Cuda(index as u16),
            compute_capability: [major, minor],
            dev_id: u32::try_from(dev_ordinal).unwrap(),
        };
        let cuDeviceGetAttribute = fns.cuDeviceGetAttribute;
        let max_regs_per_block: i32 =
            dev.get(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, cuDeviceGetAttribute)?;
        let max_threads_per_block: i32 =
            dev.get(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, cuDeviceGetAttribute)?;
        dev.dev_info = Arc::new(DeviceInfo {
            compute: 1024 * 1024 * 1024 * 1024, // TODO run a kernel to get an estimate
            max_global_work_dims: vec![
                Dim::from(dev.get(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, cuDeviceGetAttribute)?),
                Dim::from(dev.get(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, cuDeviceGetAttribute)?),
                Dim::from(dev.get(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, cuDeviceGetAttribute)?),
            ],
            max_local_threads: u32::try_from(max_threads_per_block).unwrap(),
            max_local_work_dims: vec![
                u32::try_from(dev.get(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, cuDeviceGetAttribute)?).unwrap(),
                u32::try_from(dev.get(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, cuDeviceGetAttribute)?).unwrap(),
                u32::try_from(dev.get(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, cuDeviceGetAttribute)?).unwrap(),
            ],
            local_mem_size: Dim::from(
                dev.get(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, cuDeviceGetAttribute)?,
            ),
            max_register_bytes: (max_regs_per_block as i64 / max_threads_per_block as i64).min(256) * 4,
            preferred_vector_size: 16,
            tensor_cores: major >= 7,
            warp_size: 32,
            cc: [major, minor],
            dtype_capability: {
                let mut capability = [DTypeCapability::all(); DType::N_DTYPES];
                // NONE means the dtype is unusable here (codegen rejects it).
                // BF16 is emulated through cuda_bf16.h on every cc, so it is
                // never NONE; fp8 has no codegen yet at any compute capability.
                capability[DType::F8E4M3 as usize] = DTypeCapability::none();
                capability[DType::F8E5M2 as usize] = DTypeCapability::none();
                // The PTX-direct renderer emits the device instruction itself,
                // and PTX has no f64 `lg2`/`ex2`/`sin`/`cos` at any target
                // (`ex2`/`lg2` are libdevice functions; the approx forms stop
                // at f32). `exp`/`ln` lower onto `ex2`/`lg2`, so they go with
                // them. The CUDA C++ renderer (`ZYX_CUDAC`) calls libdevice and
                // keeps them.
                #[cfg(feature = "cuda_c")]
                let ptx_only = std::env::var("ZYX_CUDAC").is_err();
                #[cfg(not(feature = "cuda_c"))]
                let ptx_only = true;
                if ptx_only {
                    let missing = DTypeCapability::EXP
                        | DTypeCapability::EXP2
                        | DTypeCapability::LN
                        | DTypeCapability::LOG2
                        | DTypeCapability::POW
                        | DTypeCapability::SIN
                        | DTypeCapability::COS;
                    capability[DType::F64 as usize] = missing.invert();
                    // bf16 is its own instruction set, not an emulation:
                    // `cvt` and `neg`/`abs`/`max` from sm_80, `add`/`sub`/`mul`
                    // from sm_90 (Ampere has bf16 tensor cores, not scalar
                    // bf16 add/mul), and no comparison at all. A target
                    // without them reports the dtype as unsupported, so the
                    // frontend and the tests skip instead of failing at
                    // codegen.
                    let native = if major >= 9 {
                        DTypeCapability::STORAGE
                            | DTypeCapability::CAST
                            | DTypeCapability::NEG
                            | DTypeCapability::ABS
                            | DTypeCapability::MAX
                            | DTypeCapability::ADD
                            | DTypeCapability::SUB
                            | DTypeCapability::MUL
                            | DTypeCapability::ROUND_NEVEN
                    } else if major >= 8 {
                        DTypeCapability::STORAGE
                            | DTypeCapability::CAST
                            | DTypeCapability::NEG
                            | DTypeCapability::ABS
                            | DTypeCapability::MAX
                    } else {
                        DTypeCapability::none()
                    };
                    capability[DType::BF16 as usize] = native;
                }
                capability
            },
            has_native_exp2: true,
            supported_vec_lens: vec![2, 4, 8],
            vector_depth: 1,
            tenstorrent: false,
            tile: [1, 1],
            tile_sizes: vec![],
            mma_variants: if major >= 7 { cuda_mma_variants() } else { vec![] },
            num_circular_buffers: 0,
            has_openmp: false,
            name,
        });
        devs.push(Mutex::new(dev));
    }
    Ok((pools, devs))
}

pub(super) fn device(id: u16) -> Result<&'static Mutex<CUDADevice>, BackendError> {
    backend()?.1.get(id as usize).ok_or_else(|| BackendError {
        status: ErrorStatus::Initialization,
        context: format!("Dev::Cuda({id}) is not available").into(),
    })
}

pub(super) fn device_count() -> u16 {
    backend().map(|(_, devs)| devs.len() as u16).unwrap_or(0)
}

impl CUDAMemoryPool {
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub const fn deinitialize(&mut self) {
        let _ = self;
    }

    pub fn free_bytes(&self) -> Dim {
        self.free_bytes.load(Ordering::SeqCst) as i64
    }

    pub fn allocate(&mut self, bytes: Dim) -> Result<ChunkId, BackendError> {
        // No `free_bytes` pre-check: a request may be served from the exact-size
        // cache even when little VRAM is unallocated. The worker tries the cache
        // first and only then asks the driver, which reports a real OOM.
        let (reply, reply_rx) = channel();
        self.tx.send(CUDACommand::Allocate { bytes, reply }).unwrap();
        recv_low_latency(&reply_rx).unwrap()
    }

    /// Put single buffer into the free list
    pub fn release(&mut self, buffer_id: ChunkId) {
        self.tx.send(CUDACommand::Release { buffer_id }).unwrap();
    }

    /// Free all buffers in the free list at once
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn dispose(&mut self) {
        self.tx.send(CUDACommand::Dispose).unwrap();
    }

    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn pool_to_host(&mut self, src: ChunkId, dst: &mut [u8]) -> Result<(), BackendError> {
        let (reply, reply_rx) = channel();
        self.tx.send(CUDACommand::PoolToHost { src, dst: dst.as_mut_ptr(), bytes: dst.len() as i64, reply }).unwrap();
        recv_low_latency(&reply_rx).unwrap()
    }

    /// Direct device->host DMA into caller-owned memory — NO staging buffer.
    /// The caller must keep the destination allocation alive (and untouched)
    /// until the reply arrives.
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn pool_to_host_ptr(&mut self, src: ChunkId, dst: *mut u8, bytes: i64) -> Result<(), BackendError> {
        let (reply, reply_rx) = channel();
        self.tx.send(CUDACommand::PoolToHost { src, dst: dst.cast(), bytes, reply }).unwrap();
        recv_low_latency(&reply_rx).unwrap()
    }
}

impl CUDADevice {
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub const fn deinitialize(&mut self) {
        let _ = self;
    }

    pub fn info(&self) -> Arc<DeviceInfo> {
        self.dev_info.clone()
    }

    pub const fn memory_pool(&self) -> Pool {
        self.memory_pool
    }

    pub fn free_compute(&self) -> u128 {
        self.dev_info.compute
    }

    /// Blocking barrier: returns once every stream has drained, so all work
    /// submitted to this device before the call has completed. Does not
    /// allocate, copy, or otherwise disturb the pool.
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn synchronize(&mut self) -> Result<(), BackendError> {
        let (reply, reply_rx) = channel();
        self.tx.send(CUDACommand::Synchronize { reply }).unwrap();
        recv_low_latency(&reply_rx).unwrap()
    }

    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn compile(&mut self, kernel: &Kernel, debug_asm: bool) -> Result<DeviceProgramId, BackendError> {
        let rendered = kernel.render()?;
        let mut order = rendered.ops_in_order();
        let Some(GPUOp::Params(params)) = order.next().and_then(Op::as_gpu) else {
            return Err(BackendError { status: ErrorStatus::KernelCompilation, context: "head op is not Params".into() });
        };
        let Some(GPUOp::Grid(gws)) = order.next().and_then(Op::as_gpu) else {
            return Err(BackendError { status: ErrorStatus::KernelCompilation, context: "second op is not Grid".into() });
        };
        let Some(GPUOp::LocalWorkSize(lws)) = order.next().and_then(Op::as_gpu) else {
            return Err(BackendError { status: ErrorStatus::KernelCompilation, context: "third op is not LocalWorkSize".into() });
        };
        let Some(fourth) = order.next() else {
            return Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: "descriptor ends before fourth op".into(),
            });
        };
        let lws: [u32; 3] = *lws;
        let mut name = format!("k_{}", lws.iter().map(ToString::to_string).collect::<Vec<_>>().join("_"),);
        // PTX-direct descriptor: assembled bytes ride the descriptor and skip
        // NVRTC entirely.
        if let Op::PTX(ptx) = fourth {
            let PTXOp::Bytes(bytes) = ptx.as_ref() else {
                unreachable!("rendered PTX payload is never an ldmatrix instruction");
            };
            let ptx_vec: Vec<u8> = bytes.to_vec();
            // PTX bytes carry no nul terminator (unlike the C-string
            // path below), so dump lossily instead of via CString.
            if debug_asm {
                println!();
                println!("{}", String::from_utf8_lossy(&ptx_vec));
            }
            if std::env::var_os("ZYX_SASS").is_some() {
                println!("ZYX_SASS: assembling {} PTX bytes", ptx_vec.len());
                print_sass(&ptx_vec, self.compute_capability);
            }
            name += "\0";
            let (reply, reply_rx) = channel();
            self.tx
                .send(CUDACommand::Compile {
                    lws,
                    gws: gws.to_vec(),
                    params: params.to_vec(),
                    name: name.into_boxed_str(),
                    ptx: ptx_vec,
                    reply,
                })
                .unwrap();
            return recv_low_latency(&reply_rx).unwrap();
        }
        #[cfg(feature = "cuda_c")]
        {
        let Op::Source(source) = fourth else {
            return Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: "fourth op is neither Source nor PTX".into(),
            });
        };
        let source = source.as_str().to_string();
        if debug_asm {
            println!();
            println!("{source}");
        }
        // NVRTC takes C strings: `String::as_ptr` is not nul-terminated, and
        // without the terminator the parser reads past the end of the source
        // (into whatever the allocator left next door).
        let source_c = CString::new(source).expect("CUDA source contains a nul byte");
        let name_c = CString::new(name.clone()).expect("program name contains a nul byte");

        let cudartc_paths = [
            "/usr/local/cuda/lib64/libnvrtc.so",
            "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
            "/opt/cuda/lib64/libnvrtc.so",
            "/opt/cuda/targets/x86_64-linux/lib/libnvrtc.so",
            "/lib/x86_64-linux-gnu/libnvrtc.so",
            "/usr/lib/libnvrtc.so",
            "/usr/lib64/libnvrtc.so",
        ];
        let cudartc = cudartc_paths.iter().find_map(|&path| unsafe { Library::new(path) }.ok());
        let Some(cudartc) = cudartc else {
            return Err(BackendError { status: ErrorStatus::Initialization, context: "[CUDA] libnvrtc.so not found.".into() });
        };
        let nvrtcCreateProgram: unsafe extern "C" fn(
            *mut nvrtcProgram,
            *const c_char,
            *const c_char,
            c_int,
            *const *const c_char,
            *const *const c_char,
        ) -> nvrtcResult = *unsafe { cudartc.get(b"nvrtcCreateProgram\0") }.unwrap();
        let nvrtcCompileProgram: unsafe extern "C" fn(nvrtcProgram, c_int, *const *const c_char) -> nvrtcResult =
            *unsafe { cudartc.get(b"nvrtcCompileProgram\0") }.unwrap();
        let nvrtcGetPTXSize: unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult =
            *unsafe { cudartc.get(b"nvrtcGetPTXSize\0") }.unwrap();
        let nvrtcGetPTX: unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult =
            *unsafe { cudartc.get(b"nvrtcGetPTX\0") }.unwrap();
        let nvrtcGetProgramLogSize: unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult =
            *unsafe { cudartc.get(b"nvrtcGetProgramLogSize\0") }.unwrap();
        let nvrtcGetProgramLog: unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult =
            *unsafe { cudartc.get(b"nvrtcGetProgramLog\0") }.unwrap();
        let nvrtcDestroyProgram: unsafe extern "C" fn(*mut nvrtcProgram) -> nvrtcResult =
            *unsafe { cudartc.get(b"nvrtcDestroyProgram\0") }.unwrap();

        let mut program = ptr::null_mut();
        unsafe { nvrtcCreateProgram(&raw mut program, source_c.as_ptr(), name_c.as_ptr(), 0, ptr::null_mut(), ptr::null_mut()) }
            .check(ErrorStatus::KernelCompilation)?;

        let mut opts = vec![
            "--use_fast_math".into(),
            format!("--gpu-architecture=compute_{}{}", self.compute_capability[0], self.compute_capability[1]),
        ];

        let include_paths = [
            "/usr/include",
            "/usr/local/cuda/include",
            "/opt/cuda/targets/x86_64-linux/include",
        ];
        let mut include_path: Option<PathBuf> = None;
        for path in include_paths {
            let mut path_buf = PathBuf::from(path);
            path_buf.push("cuda_fp16.h");
            if path_buf.exists() {
                include_path = Some(PathBuf::from(path));
                break;
            }
        }
        if include_path.is_none() {
            return Err(BackendError { status: ErrorStatus::KernelCompilation, context: "[cuda] cuda_fp16.h not found".into() });
        }

        if let Some(path) = include_path {
            let path = format!("--include-path={}", path.display());
            opts.push(path);
        }
        // Because rust
        let opts_cstrings: Vec<CString> = opts.iter().map(|s| CString::new(s.as_str()).unwrap()).collect();

        let opts: Vec<*const i8> = opts_cstrings.iter().map(|c| c.as_ptr()).collect();

        if let Err(e) =
            unsafe { nvrtcCompileProgram(program, opts.len() as i32, opts.as_ptr()) }.check(ErrorStatus::KernelCompilation)
        {
            println!("[CUDA] compilation error {e:?}");
            let mut program_log_size: usize = 0;
            unsafe { nvrtcGetProgramLogSize(program, &raw mut program_log_size) }.check(ErrorStatus::KernelCompilation)?;
            let mut program_log_vec: Vec<u8> = vec![0; program_log_size + 1];
            unsafe { nvrtcGetProgramLog(program, program_log_vec.as_mut_ptr().cast()) }.check(ErrorStatus::KernelCompilation)?;
            println!("[CUDA] {}", String::from_utf8_lossy(&program_log_vec));
        }
        let mut ptx_size: usize = 0;
        unsafe { nvrtcGetPTXSize(program, &raw mut ptx_size) }.check(ErrorStatus::KernelCompilation)?;
        let mut ptx_vec: Vec<u8> = vec![0; ptx_size];
        unsafe { nvrtcGetPTX(program, ptx_vec.as_mut_ptr().cast()) }.check(ErrorStatus::KernelCompilation)?;
        unsafe { nvrtcDestroyProgram(&raw mut program) }.check(ErrorStatus::KernelCompilation)?;
        if debug_asm {
            println!();
            println!("{}", String::from_utf8_lossy(&ptx_vec));
        }

        name += "\0";
        let (reply, reply_rx) = channel();
        self.tx
            .send(CUDACommand::Compile {
                lws,
                gws: gws.to_vec(),
                params: params.to_vec(),
                name: name.into_boxed_str(),
                ptx: ptx_vec,
                reply,
            })
            .unwrap();
        return recv_low_latency(&reply_rx).unwrap();
        }
        #[cfg(not(feature = "cuda_c"))]
        {
            return Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: "CUDA C codegen requires feature `cuda_c`".into(),
            });
        }
    }

    /// Timed launch for autotune. Returns the kernel's run time in nanos,
    /// measured uncontended: the worker drains all queues, then runs this
    /// kernel solo bracketed by timing events.
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn launch_timed(&mut self, program_id: DeviceProgramId, args: &[LaunchArg]) -> Result<u64, BackendError> {
        let (reply, reply_rx) = channel();
        self.tx.send(CUDACommand::LaunchTimed { program_id, args: args.into(), reply }).unwrap();
        recv_low_latency(&reply_rx).unwrap()
    }

    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn release(&mut self, program_id: DeviceProgramId) {
        self.tx.send(CUDACommand::ReleaseProgram { program_id }).unwrap();
    }
}

/// Preplanned CUDA partition: the ordered commands plus per-command death
/// lists plus the worker-side captured graph, if this partition has run
/// before. Replay ships the whole partition to the worker in one roundtrip
/// (bound slots, scalars, cached-graph hint); the worker allocates unbound
/// defs up front — nothing allocates inside the captured region — captures
/// on first sight, updates + relaunches on repeats. The graph slot is
/// interior-mutable: plans replay through shared references, and replacing
/// the handle destroys the old executable on the worker via `Drop`.
#[derive(Debug)]
pub(crate) struct CudaPartition {
    pub(crate) cmds: Arc<Vec<Cmd>>,
    pub(crate) deaths: Vec<Vec<OpId>>,
    /// Execution lane per command (static stream assignment, slot
    /// affinity mirroring OpenCL queues). All zeros while every launch
    /// submitted on `streams[0]`; real values once multi-stream lands.
    pub(crate) queues: Arc<Vec<usize>>,
    /// Cross-stream producer-command edges per command (producer indices
    /// into this partition's cmds). Replay turns them into event
    /// record/waits by array index. Same-stream launches need no edge:
    /// the in-order stream is the ordering guarantee.
    pub(crate) waits: Arc<Vec<Vec<usize>>>,
    /// Union of `deaths`: slots that die inside this partition.
    dead: Arc<Set<OpId>>,
    pub(crate) dev: u16,
    graph: Mutex<Option<CudaGraph>>,
}

impl CUDADevice {
    pub(crate) fn schedule(cmds: Vec<Cmd>, outputs: &Set<OpId>, live_out: Set<OpId>, dev: u16) -> CudaPartition {
        let mut last_use: Map<OpId, usize> = Map::default();
        for (idx, cmd) in cmds.iter().enumerate() {
            for r in cmd.reads() {
                last_use.insert(r, idx);
            }
        }
        let mut pinned = outputs.clone();
        pinned.extend(live_out);
        let mut deaths: Vec<Vec<OpId>> = vec![Vec::new(); cmds.len()];
        for (slot, idx) in last_use {
            if !pinned.contains(&slot) {
                deaths[idx].push(slot);
            }
        }
        // Static stream assignment (slot affinity), mirroring OpenCL queues:
        // a launch joins its read-slots' stream when they agree (the RAW
        // wait disappears); stream-disjoint chains spread round-robin so
        // independent launches overlap on different streams. Same-stream
        // launches need no edge: the in-order stream is the ordering
        // guarantee. Cross-stream RAW/WAR/WAW become explicit
        // producer-command edges; replay turns them into event
        // record/waits by array index. Bound inputs (no producing command
        // here) need no edge: the opening drain of every replay proves
        // the previous partition complete.
        //
        // Aliases are transparent: tracking is keyed by canonical slot
        // (union-find over rebinds), so readers of an alias order against
        // the base's writer. Allocation stays worker-side (best-fit reuse
        // of chunks freed by earlier replays only — fenced by the opening
        // drain — so no reuse edges are needed here).
        let nq = super::config().cuda.queues.unwrap_or(8).max(1);
        let mut slot_queue: Map<OpId, usize> = Map::default();
        let mut parent: Map<OpId, OpId> = Map::default();
        let canon = |mut slot: OpId, parent: &Map<OpId, OpId>| -> OpId {
            while let Some(&p) = parent.get(&slot) {
                slot = p;
            }
            slot
        };
        let mut writer: Map<OpId, (usize, usize)> = Map::default();
        let mut readers: Map<OpId, Vec<(usize, usize)>> = Map::default();
        let mut round_robin = 0usize;
        let mut assign: Vec<usize> = Vec::with_capacity(cmds.len());
        let mut waits: Vec<Vec<usize>> = Vec::with_capacity(cmds.len());
        for (idx, cmd) in cmds.iter().enumerate() {
            match cmd {
                Cmd::Launch { args, outputs: defs, .. } => {
                    let mut qs: Vec<usize> = Vec::new();
                    for slot in args {
                        if let Some(&q) = slot_queue.get(slot)
                            && !qs.contains(&q)
                        {
                            qs.push(q);
                        }
                    }
                    let queue = qs.first().copied().unwrap_or_else(|| {
                        let q = round_robin % nq;
                        round_robin += 1;
                        q
                    });
                    let mut edges: Vec<usize> = Vec::new();
                    let edge = |producer: usize, queue_of: usize, queue: usize, edges: &mut Vec<usize>| {
                        if queue_of != queue && producer < idx && !edges.contains(&producer) {
                            edges.push(producer);
                        }
                    };
                    for slot in args {
                        let root = canon(*slot, &parent);
                        if let Some(&(w, wq)) = writer.get(&root) {
                            edge(w, wq, queue, &mut edges);
                        }
                        readers.entry(root).or_default().push((idx, queue));
                    }
                    for (slot, _, _) in defs {
                        let root = canon(*slot, &parent);
                        if let Some(&(w, wq)) = writer.get(&root) {
                            edge(w, wq, queue, &mut edges);
                        }
                        if let Some(rs) = readers.get(&root) {
                            for &(r, rq) in rs {
                                edge(r, rq, queue, &mut edges);
                            }
                        }
                        writer.insert(root, (idx, queue));
                        readers.insert(root, Vec::new());
                        slot_queue.insert(*slot, queue);
                    }
                    edges.sort_unstable();
                    waits.push(edges);
                    assign.push(queue);
                }
                Cmd::Alias { class, to } => {
                    // Zero-cost rebind: no executable, no stream traffic, no
                    // edges. Union the slots so later tracking sees one value.
                    let root = canon(*to, &parent);
                    parent.insert(*class, root);
                    let queue = slot_queue.get(to).copied().unwrap_or(0);
                    assign.push(queue);
                    waits.push(Vec::new());
                    slot_queue.insert(*class, queue);
                }
                Cmd::Copy { .. } => unreachable!("copies are Copy partitions, never device runs"),
            }
        }
        let dead: Arc<Set<OpId>> = Arc::new(deaths.iter().flatten().copied().collect());
        CudaPartition {
            cmds: Arc::new(cmds),
            deaths,
            queues: Arc::new(assign),
            waits: Arc::new(waits),
            dead,
            dev,
            graph: Mutex::new(None),
        }
    }

    /// Copy executing a transfer into this device's pool: host uploads go
    /// through a blocking HtoD, same-pool pairs through a blocking DtoD,
    /// everything else is later work. Single-shard placements only.
    pub fn copy(&self, src: &Placement, dst: &Placement, bytes: Dim) -> Result<(), BackendError> {
        debug_assert!(bytes >= 0, "CUDA copy of negative bytes");
        let [src_shard] = &src.shards[..] else {
            todo!("CUDA copy of multi-shard source placement")
        };
        let [dst_shard] = &dst.shards[..] else {
            todo!("CUDA copy of multi-shard destination placement")
        };
        debug_assert_eq!(dst_shard.pool, self.memory_pool, "CUDA copy destination is not on this device");
        let dead = |_| BackendError { status: ErrorStatus::MemoryCopyP2P, context: "cuda worker thread died".into() };
        let dead_rx = |_: std::sync::mpsc::RecvError| BackendError {
            status: ErrorStatus::MemoryCopyP2P,
            context: "cuda worker hung up".into(),
        };
        match src_shard.pool {
            p if p == self.memory_pool => {
                let (reply, reply_rx) = channel();
                self.tx
                    .send(CUDACommand::CopyDtoD {
                        src: src_shard.chunk,
                        src_offset: src_shard.offset,
                        dst: dst_shard.chunk,
                        dst_offset: dst_shard.offset,
                        bytes,
                        reply,
                    })
                    .map_err(dead)?;
                recv_low_latency(&reply_rx).map_err(dead_rx)?
            }
            Pool::Host => {
                // The host lock is held across the blocking roundtrip: the
                // source pointer stays valid. The worker never takes it.
                let host = super::host::pool();
                let pool = super::lock(Pool::Host, host);
                let src_bytes = pool.get_buffer(src_shard.chunk);
                assert!(src_shard.offset + bytes as usize <= src_bytes.len(), "CUDA upload source extent exceeded");
                let src_ptr = unsafe { src_bytes.as_ptr().add(src_shard.offset) };
                let (reply, reply_rx) = channel();
                self.tx
                    .send(CUDACommand::CopyHtoD {
                        src: src_ptr,
                        dst: dst_shard.chunk,
                        dst_offset: dst_shard.offset,
                        bytes,
                        reply,
                    })
                    .map_err(dead)?;
                recv_low_latency(&reply_rx).map_err(dead_rx)?
            }
            #[cfg(unix)]
            Pool::Disk => {
                // Direct DMA from the file mapping, executed fully on the
                // worker (pin bracketing needs the worker's CUDA context).
                // The extent holds exact tensor bytes — never read past the
                // extent.
                let disk = super::disk::pool();
                let dpool = super::lock(Pool::Disk, disk);
                let (base, extent) = dpool.mapped_ptr(src_shard.chunk);
                assert!(src_shard.offset + bytes as usize <= extent as usize, "CUDA disk upload source extent exceeded");
                let ptr = unsafe { base.add(src_shard.offset) };
                let n = bytes.min(extent - src_shard.offset as Dim);
                let (reply, reply_rx) = channel();
                self.tx
                    .send(CUDACommand::CopyDiskToD {
                        ptr,
                        extent,
                        bytes: n,
                        dst: dst_shard.chunk,
                        dst_offset: dst_shard.offset,
                        reply,
                    })
                    .map_err(dead)?;

                recv_low_latency(&reply_rx).map_err(dead_rx)?
            }
            #[cfg(windows)]
            Pool::Disk => todo!("CUDA copy from disk on windows"),
            p => todo!("CUDA copy from {p:?}"),
        }
    }
}

impl CudaPartition {
    pub(crate) fn replay(
        &self,
        dev: &mut CUDADevice,
        resolved: &mut Map<OpId, Arc<Placement>>,
        vars: &Map<OpId, Constant>,
        dims: &Map<OpId, Dim>,
    ) -> Result<(), BackendError> {
        let my_pool = dev.memory_pool;
        let mut bound = Vec::with_capacity(resolved.len());
        for (slot, placement) in resolved.iter() {
            let Some(shard) = placement.shards.iter().find(|s| s.pool == my_pool) else {
                continue;
            };
            bound.push((*slot, shard.chunk, shard.offset));
        }
        // Sorted: the worker compares vars vectors directly for the
        // fast-vs-update decision.
        let mut vars_vec: Vec<(OpId, Constant)> = vars.iter().map(|(s, c)| (*s, *c)).collect();
        vars_vec.sort_unstable_by_key(|(s, _)| *s);
        let mut dims_vec: Vec<(OpId, Dim)> = dims.iter().map(|(s, d)| (*s, *d)).collect();
        dims_vec.sort_unstable_by_key(|(s, _)| *s);
        let cached = self.graph.lock().expect("cuda partition graph slot poisoned").as_ref().map(|g| g.id);
        let (reply, reply_rx) = channel();
        let dead = |_| BackendError { status: ErrorStatus::KernelLaunch, context: "cuda worker thread died".into() };
        let dead_rx = |_: std::sync::mpsc::RecvError| BackendError {
            status: ErrorStatus::KernelLaunch,
            context: "cuda worker hung up".into(),
        };
        dev.tx
            .send(CUDACommand::Replay {
                cmds: Arc::clone(&self.cmds),
                bound,
                vars: vars_vec,
                dims: dims_vec,
                queues: Arc::clone(&self.queues),
                waits: Arc::clone(&self.waits),
                dead: Arc::clone(&self.dead),
                graph: cached,
                reply,
            })
            .map_err(dead)?;
        let res = recv_low_latency(&reply_rx).map_err(dead_rx)??;
        if let Some(id) = res.graph {
            let mut slot = self.graph.lock().expect("cuda partition graph slot poisoned");
            // Repeats return the id they were given: only a fresh id
            // replaces the handle (replacing with the same id would
            // destroy the live executable via `Drop`).
            if slot.as_ref().is_none_or(|g| g.id != id) {
                *slot = Some(CudaGraph { id, tx: dev.tx.clone() });
            }
        }
        for (slot, chunk, len) in res.fresh {
            resolved.insert(slot, Arc::new(Placement { shards: vec![Shard { pool: my_pool, chunk, offset: 0, len }] }));
        }
        resolved.retain(|slot, _| !self.dead.contains(slot));
        Ok(())
    }
}

/// Assemble the rendered PTX exactly as the driver's JIT will (ptxas for the
/// device's `sm_<cc>`) and print the SASS, so the emitted instructions can be
/// compared with a reference kernel's. `ZYX_SASS` only: nothing here feeds the
/// launch path. The disassembler needs a regular file (cuobjdump and nvdisasm
/// both reject `/dev/stdin`), so the PTX and the cubin live in the temp
/// directory for the length of one compile and are removed after.
fn print_sass(ptx: &[u8], cc: [c_int; 2]) {
    let dir = std::env::temp_dir();
    let stem = dir.join(format!("zyx_jit_{}", std::process::id()));
    let ptx_path = stem.with_extension("ptx");
    let cubin_path = stem.with_extension("cubin");
    if std::fs::write(&ptx_path, ptx).is_err() {
        return;
    }
    let arch = format!("-arch=sm_{}{}", cc[0], cc[1]);
    match std::process::Command::new("ptxas").arg(&arch).arg("-v").arg("-o").arg(&cubin_path).arg(&ptx_path).output() {
        Ok(out) => {
            let log = String::from_utf8_lossy(&out.stderr);
            for line in log.lines().filter(|l| l.contains("Used") || l.contains("spill") || l.contains("error")) {
                println!("{line}");
            }
            if out.status.success()
                && let Ok(sass) = std::process::Command::new("cuobjdump").arg("-sass").arg(&cubin_path).output()
            {
                println!("{}", String::from_utf8_lossy(&sass.stdout));
            }
        }
        Err(e) => println!("ZYX_SASS: ptxas did not run: {e}"),
    }
    let _ = std::fs::remove_file(&ptx_path);
    let _ = std::fs::remove_file(&cubin_path);
}

/// Resolves a launch arg region to a device pointer: chunk base plus the
/// region offset. Debug-checked against the allocation size — the region
/// must lie inside the chunk (best-fit slack is allowed, overrun is not).
fn buffer_ptr(chunks: &ChunkPool, chunk: ChunkId, offset: usize, len: usize) -> Result<u64, BackendError> {
    let c = chunks
        .chunks
        .get(chunk)
        .ok_or(BackendError { status: ErrorStatus::KernelLaunch, context: "launch arg addresses an unknown buffer".into() })?;
    debug_assert!(offset + len <= c.bytes, "launch arg region overruns its chunk");
    Ok(c.buffer.cuda().ptr + offset as u64)
}

/// Resolves launch args against the buffer table and submits one kernel onto
/// `stream`. Used by `LaunchTimed`.
#[allow(clippy::too_many_arguments)]
fn submit_launch(
    programs: &Slab<DeviceProgramId, CUDAProgram>,
    buffers: &ChunkPool,
    program_id: DeviceProgramId,
    args: &[LaunchArg],
    stream: CUstream,
    max_grid: &[i64; 3],
    cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUDAStatus,
) -> Result<(), BackendError> {
    let CUDAProgram { function, lws, gws, params, var_device, .. } = &programs[program_id];
    debug_assert_eq!(args.len(), params.len(), "launch arg/param count mismatch");
    let mut arg_values: Vec<u64> = Vec::with_capacity(args.len());
    let mut var_idx = 0usize;
    for (arg, kind) in args.iter().zip(params.iter()) {
        match (kind, arg) {
            (ParamKind::Variable, LaunchArg::Variable(_)) => {
                arg_values.push(*var_device + (var_idx * 8) as u64);
                var_idx += 1;
            }
            (ParamKind::Global | ParamKind::GlobalMut, LaunchArg::Buffer { chunk, offset, len }) => {
                arg_values.push(buffer_ptr(buffers, *chunk, *offset, *len)?);
            }
            _ => {
                return Err(BackendError {
                    status: ErrorStatus::IncorrectKernelArg,
                    context: "launch arg does not match kernel param kind".into(),
                });
            }
        }
    }
    let mut kernel_params: Vec<*mut core::ffi::c_void> = arg_values.iter_mut().map(|v| (v as *mut u64).cast()).collect();
    let grid = |gdim: &GwsDim| -> Dim {
        gdim.eval(&mut |ordinal| match &args[ordinal] {
            LaunchArg::Variable(c) => c.as_dim().unwrap(),
            LaunchArg::Buffer { .. } => unreachable!("gws param must be a Variable launch arg"),
        })
    };
    let default_gws = GwsDim::Const(1);
    let (gx, gy, gz) = (
        grid(gws.first().unwrap_or(&default_gws)),
        grid(gws.get(1).unwrap_or(&default_gws)),
        grid(gws.get(2).unwrap_or(&default_gws)),
    );
    if gx < 0 || gy < 0 || gz < 0 || gx > max_grid[0] || gy > max_grid[1] || gz > max_grid[2] {
        return Err(BackendError {
            status: ErrorStatus::KernelLaunch,
            context: format!("grid dims ({gx},{gy},{gz}) exceed device max {max_grid:?}").into(),
        });
    }
    let (gx, gy, gz) = (u32::try_from(gx).unwrap(), u32::try_from(gy).unwrap(), u32::try_from(gz).unwrap());
    if crate::debug_mask().launch() {
        println!("[cuda] launch {program_id:?} grid=({gx},{gy},{gz}) args={args:?}");
    }
    unsafe {
        (cuLaunchKernel)(*function, gx, gy, gz, lws[0], lws[1], lws[2], 0, stream, kernel_params.as_mut_ptr(), ptr::null_mut())
    }
    .check(ErrorStatus::KernelLaunch)
}

impl CUDADevice {
    fn get(
        &mut self,
        attr: CUdevice_attribute,
        cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, CUdevice_attribute, CUdevice) -> CUDAStatus,
    ) -> Result<c_int, BackendError> {
        let mut v = 0;
        unsafe { cuDeviceGetAttribute(&raw mut v, attr, self.device) }.check(ErrorStatus::DeviceQuery)?;
        Ok(v)
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct CUctx_st {
    _unused: [u8; 0],
}
type CUcontext = *mut CUctx_st;
type CUdevice = c_int;
type CUdeviceptr = u64;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub(super) struct CUmod_st {
    _unused: [u8; 0],
}
pub(super) type CUmodule = *mut CUmod_st;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub(super) struct CUfunc_st {
    _unused: [u8; 0],
}
pub(super) type CUfunction = *mut CUfunc_st;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct CUstream_st {
    _unused: [u8; 0],
}
type CUstream = *mut CUstream_st;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct CUevent_st {
    _unused: [u8; 0],
}
type CUevent = *mut CUevent_st;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct CUgraph_st {
    _unused: [u8; 0],
}
type CUgraph = *mut CUgraph_st;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct CUgraphExec_st {
    _unused: [u8; 0],
}
type CUgraphExec = *mut CUgraphExec_st;
/// Capture mode for `cuStreamBeginCapture` (driver value, global capture).
type CUstreamCaptureMode = c_uint;
/// Stream creation flag disabling the legacy blocking semantics: work on
/// non-blocking streams never implicitly orders against other streams —
/// every cross-stream dependency is an explicit event edge from the
/// schedule. Blocking (flag 0) streams carry implicit legacy sync that
/// stream capture cannot represent (`CUDA_ERROR_STREAM_CAPTURE_ISOLATION`
/// on the first cross-stream wait), and serialize all cross-stream work
/// even outside capture.
const CU_STREAM_NON_BLOCKING: c_uint = 1;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct CUgraphNode_st {
    _unused: [u8; 0],
}
type CUgraphNode = *mut CUgraphNode_st;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct CUarray_st {
    _unused: [u8; 0],
}
type CUarray = *mut CUarray_st;
/// Memory-type tag for `CUDA_MEMCPY3D` (driver values).
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum CUmemorytype {
    Host = 1,
    Device = 2,
    Array = 3,
    Unified = 4,
}
/// 3D memcpy descriptor: covers 1D/2D/3D node params (unused extents are 1).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct CUDA_MEMCPY3D {
    src_x_in_bytes: usize,
    src_y: usize,
    src_z: usize,
    src_lod: usize,
    src_memory_type: CUmemorytype,
    src_host: *const c_void,
    src_device: CUdeviceptr,
    src_array: CUarray,
    reserved0: *mut c_void,
    src_pitch: usize,
    src_height: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_z: usize,
    dst_lod: usize,
    dst_memory_type: CUmemorytype,
    dst_host: *mut c_void,
    dst_device: CUdeviceptr,
    dst_array: CUarray,
    reserved1: *mut c_void,
    dst_pitch: usize,
    dst_height: usize,
    width_in_bytes: usize,
    height: usize,
    depth: usize,
}
/// Node-type tag for `cuGraphNodeGetType` (driver values; only the kernel
/// and memcpy variants are classified, everything else is rejected).
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum CUgraphNodeType {
    Kernel = 0,
    Memcpy = 1,
    Memset = 2,
    Host = 3,
    Graph = 4,
    Empty = 5,
    WaitEvent = 6,
    EventRecord = 7,
    ExtSemasSignal = 8,
    ExtSemasWait = 9,
    BatchMemOp = 10,
    MemAlloc = 11,
    MemFree = 12,
}
/// Kernel-node params for graph construction and capture-free node updates.
/// v2 layout (CUDA 12+): the trailing `kern`/`ctx` are only referenced when
/// `func` is NULL.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct CUDA_KERNEL_NODE_PARAMS {
    func: CUfunction,
    grid_dim_x: u32,
    grid_dim_y: u32,
    grid_dim_z: u32,
    block_dim_x: u32,
    block_dim_y: u32,
    block_dim_z: u32,
    shared_mem_bytes: u32,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
    kern: *mut c_void,
    ctx: *mut c_void,
}
#[allow(unused)]
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum CUjit_option {
    CU_JIT_MAX_REGISTERS = 0,
    CU_JIT_THREADS_PER_BLOCK = 1,
    CU_JIT_WALL_TIME = 2,
    CU_JIT_INFO_LOG_BUFFER = 3,
    CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4,
    CU_JIT_ERROR_LOG_BUFFER = 5,
    CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6,
    CU_JIT_OPTIMIZATION_LEVEL = 7,
    CU_JIT_TARGET_FROM_CUCONTEXT = 8,
    CU_JIT_TARGET = 9,
    CU_JIT_FALLBACK_STRATEGY = 10,
    CU_JIT_GENERATE_DEBUG_INFO = 11,
    CU_JIT_LOG_VERBOSE = 12,
    CU_JIT_GENERATE_LINE_INFO = 13,
    CU_JIT_CACHE_MODE = 14,
    CU_JIT_NEW_SM3X_OPT = 15,
    CU_JIT_FAST_COMPILE = 16,
    CU_JIT_GLOBAL_SYMBOL_NAMES = 17,
    CU_JIT_GLOBAL_SYMBOL_ADDRESSES = 18,
    CU_JIT_GLOBAL_SYMBOL_COUNT = 19,
    CU_JIT_NUM_OPTIONS = 20,
}
#[allow(unused)]
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum CUdevice_attribute {
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X = 2,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y = 3,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z = 4,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X = 5,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y = 6,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z = 7,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8,
    CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY = 9,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE = 10,
    CU_DEVICE_ATTRIBUTE_MAX_PITCH = 11,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK = 12,
    CU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13,
    CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT = 14,
    CU_DEVICE_ATTRIBUTE_GPU_OVERLAP = 15,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT = 17,
    CU_DEVICE_ATTRIBUTE_INTEGRATED = 18,
    CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY = 19,
    CU_DEVICE_ATTRIBUTE_COMPUTE_MODE = 20,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH = 21,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH = 22,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT = 23,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH = 24,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT = 25,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH = 26,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_WIDTH = 27,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_HEIGHT = 28,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_LAYERS = 29,
    CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT = 30,
    CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS = 31,
    CU_DEVICE_ATTRIBUTE_ECC_ENABLED = 32,
    CU_DEVICE_ATTRIBUTE_PCI_BUS_ID = 33,
    CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID = 34,
    CU_DEVICE_ATTRIBUTE_TCC_DRIVER = 35,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = 36,
    CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR = 39,
    CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT = 40,
    CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING = 41,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_WIDTH = 42,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS = 43,
    CU_DEVICE_ATTRIBUTE_CAN_TEX2D_GATHER = 44,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_WIDTH = 45,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_HEIGHT = 46,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH_ALTERNATE = 47,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT_ALTERNATE = 48,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH_ALTERNATE = 49,
    CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID = 50,
    CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT = 51,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_WIDTH = 52,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_WIDTH = 53,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_LAYERS = 54,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_WIDTH = 55,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_WIDTH = 56,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_HEIGHT = 57,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_WIDTH = 58,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_HEIGHT = 59,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_DEPTH = 60,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_WIDTH = 61,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_LAYERS = 62,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_WIDTH = 63,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_HEIGHT = 64,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_LAYERS = 65,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_WIDTH = 66,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_WIDTH = 67,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_LAYERS = 68,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_WIDTH = 70,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_HEIGHT = 71,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_PITCH = 72,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_WIDTH = 73,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_HEIGHT = 74,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_MIPMAPPED_WIDTH = 77,
    CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED = 78,
    CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED = 79,
    CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED = 80,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR = 82,
    CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY = 83,
    CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD = 84,
    CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID = 85,
    CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED = 86,
    CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO = 87,
    CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS = 88,
    CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS = 89,
    CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED = 90,
    CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM = 91,
    CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH = 95,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97,
    CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES = 98,
    CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED = 99,
    CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 100,
    CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST = 101,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED = 103,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED = 104,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED = 105,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR = 106,
    CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED = 107,
    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108,
    CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE = 109,
    CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED = 110,
    CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK = 111,
    CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED = 112,
    CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED = 113,
    CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED = 114,
    CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED = 115,
    CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED = 116,
    CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS = 117,
    CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING = 118,
    CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES = 119,
    CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH = 120,
    CU_DEVICE_ATTRIBUTE_DEFERRED_MAPPING_CUDA_ARRAY_SUPPORTED = 121,
    CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS = 122,
    CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR = 123,
    CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED = 124,
    CU_DEVICE_ATTRIBUTE_IPC_EVENT_SUPPORTED = 125,
    CU_DEVICE_ATTRIBUTE_MEM_SYNC_DOMAIN_COUNT = 126,
    CU_DEVICE_ATTRIBUTE_TENSOR_MAP_ACCESS_SUPPORTED = 127,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED = 128,
    CU_DEVICE_ATTRIBUTE_UNIFIED_FUNCTION_POINTERS = 129,
    CU_DEVICE_ATTRIBUTE_NUMA_CONFIG = 130,
    CU_DEVICE_ATTRIBUTE_NUMA_ID = 131,
    CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED = 132,
    CU_DEVICE_ATTRIBUTE_MPS_ENABLED = 133,
    CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID = 134,
    CU_DEVICE_ATTRIBUTE_D3D12_CIG_SUPPORTED = 135,
    CU_DEVICE_ATTRIBUTE_MAX,
}

#[allow(unused)]
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum CUDAStatus {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_INVALID_VALUE = 1,
    CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_NOT_INITIALIZED = 3,
    CUDA_ERROR_DEINITIALIZED = 4,
    CUDA_ERROR_PROFILER_DISABLED = 5,
    CUDA_ERROR_PROFILER_NOT_INITIALIZED = 6,
    CUDA_ERROR_PROFILER_ALREADY_STARTED = 7,
    CUDA_ERROR_PROFILER_ALREADY_STOPPED = 8,
    CUDA_ERROR_NO_DEVICE = 100,
    CUDA_ERROR_INVALID_DEVICE = 101,
    CUDA_ERROR_INVALID_IMAGE = 200,
    CUDA_ERROR_INVALID_CONTEXT = 201,
    CUDA_ERROR_CONTEXT_ALREADY_CURRENT = 202,
    CUDA_ERROR_MAP_FAILED = 205,
    CUDA_ERROR_UNMAP_FAILED = 206,
    CUDA_ERROR_ARRAY_IS_MAPPED = 207,
    CUDA_ERROR_ALREADY_MAPPED = 208,
    CUDA_ERROR_NO_BINARY_FOR_GPU = 209,
    CUDA_ERROR_ALREADY_ACQUIRED = 210,
    CUDA_ERROR_NOT_MAPPED = 211,
    CUDA_ERROR_NOT_MAPPED_AS_ARRAY = 212,
    CUDA_ERROR_NOT_MAPPED_AS_POINTER = 213,
    CUDA_ERROR_ECC_UNCORRECTABLE = 214,
    CUDA_ERROR_UNSUPPORTED_LIMIT = 215,
    CUDA_ERROR_CONTEXT_ALREADY_IN_USE = 216,
    CUDA_ERROR_PEER_ACCESS_UNSUPPORTED = 217,
    CUDA_ERROR_INVALID_PTX = 218,
    CUDA_ERROR_INVALID_GRAPHICS_CONTEXT = 219,
    CUDA_ERROR_NVLINK_UNCORRECTABLE = 220,
    CUDA_ERROR_JIT_COMPILER_NOT_FOUND = 221,
    CUDA_ERROR_INVALID_SOURCE = 300,
    CUDA_ERROR_FILE_NOT_FOUND = 301,
    CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND = 302,
    CUDA_ERROR_SHARED_OBJECT_INIT_FAILED = 303,
    CUDA_ERROR_OPERATING_SYSTEM = 304,
    CUDA_ERROR_INVALID_HANDLE = 400,
    CUDA_ERROR_ILLEGAL_STATE = 401,
    CUDA_ERROR_NOT_FOUND = 500,
    CUDA_ERROR_NOT_READY = 600,
    CUDA_ERROR_ILLEGAL_ADDRESS = 700,
    CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES = 701,
    CUDA_ERROR_LAUNCH_TIMEOUT = 702,
    CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING = 703,
    CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704,
    CUDA_ERROR_PEER_ACCESS_NOT_ENABLED = 705,
    CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE = 708,
    CUDA_ERROR_CONTEXT_IS_DESTROYED = 709,
    CUDA_ERROR_ASSERT = 710,
    CUDA_ERROR_TOO_MANY_PEERS = 711,
    CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED = 712,
    CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED = 713,
    CUDA_ERROR_HARDWARE_STACK_ERROR = 714,
    CUDA_ERROR_ILLEGAL_INSTRUCTION = 715,
    CUDA_ERROR_MISALIGNED_ADDRESS = 716,
    CUDA_ERROR_INVALID_ADDRESS_SPACE = 717,
    CUDA_ERROR_INVALID_PC = 718,
    CUDA_ERROR_LAUNCH_FAILED = 719,
    CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE = 720,
    CUDA_ERROR_NOT_PERMITTED = 800,
    CUDA_ERROR_NOT_SUPPORTED = 801,
    CUDA_ERROR_SYSTEM_NOT_READY = 802,
    CUDA_ERROR_SYSTEM_DRIVER_MISMATCH = 803,
    CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE = 804,
    CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED = 900,
    CUDA_ERROR_STREAM_CAPTURE_INVALIDATED = 901,
    CUDA_ERROR_STREAM_CAPTURE_MERGE = 902,
    CUDA_ERROR_STREAM_CAPTURE_UNMATCHED = 903,
    CUDA_ERROR_STREAM_CAPTURE_UNJOINED = 904,
    CUDA_ERROR_STREAM_CAPTURE_ISOLATION = 905,
    CUDA_ERROR_STREAM_CAPTURE_IMPLICIT = 906,
    CUDA_ERROR_CAPTURED_EVENT = 907,
    CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD = 908,
    CUDA_ERROR_TIMEOUT = 909,
    CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE = 910,
    CUDA_ERROR_UNKNOWN = 999,
}

impl CUDAStatus {
    fn check(self, status: ErrorStatus) -> Result<(), BackendError> {
        if self == Self::CUDA_SUCCESS {
            Ok(())
        } else {
            /*let cuda_paths = ["/lib/x86_64-linux-gnu/libcuda.so", "/lib64/libcuda.so"];
            let cuda = cuda_paths.iter().find_map(|path| unsafe { Library::new(path) }.ok());
            let Some(cuda) = cuda else {
                return Err(BackendError {
                    status: ErrorStatus::DyLibNotFound,
                    context: "CUDA runtime not found.".into(),
                }
                .into());
            };

            let cudaPeek: unsafe extern "C" fn(c_uint) -> CUDAStatus =
            *unsafe { cuda.get(b"cudaPeekAtLastError\0") }.unwrap();*/

            Err(BackendError { status, context: format!("{self:?}").into() })
        }
    }
}

#[cfg(feature = "cuda_c")]
#[repr(C)]
#[derive(Debug)]
struct _nvrtcProgram {
    _unused: [u8; 0],
}
#[cfg(feature = "cuda_c")]
type nvrtcProgram = *mut _nvrtcProgram;

#[cfg(feature = "cuda_c")]
#[allow(unused)]
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(C)]
enum nvrtcResult {
    NVRTC_SUCCESS = 0,
    NVRTC_ERROR_OUT_OF_MEMORY = 1,
    NVRTC_ERROR_PROGRAM_CREATION_FAILURE = 2,
    NVRTC_ERROR_INVALID_INPUT = 3,
    NVRTC_ERROR_INVALID_PROGRAM = 4,
    NVRTC_ERROR_INVALID_OPTION = 5,
    NVRTC_ERROR_COMPILATION = 6,
    NVRTC_ERROR_BUILTIN_OPERATION_FAILURE = 7,
    NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION = 8,
    NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION = 9,
    NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID = 10,
    NVRTC_ERROR_INTERNAL_ERROR = 11,
    NVRTC_ERROR_TIME_FILE_WRITE_FAILED = 12,
}

#[cfg(feature = "cuda_c")]
impl nvrtcResult {
    fn check(self, status: ErrorStatus) -> Result<(), BackendError> {
        if self == Self::NVRTC_SUCCESS {
            Ok(())
        } else {
            Err(BackendError { status, context: format!("{self:?}").into() })
        }
    }
}
