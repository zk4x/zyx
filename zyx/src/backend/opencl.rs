// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! `OpenCL` backend

#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(clippy::question_mark)]
#![allow(clippy::needless_pass_by_ref_mut)]
#![allow(clippy::unused_self)]

use super::{
    AllocPlan, ChunkId, Cmd, DTypeCapability, DeviceInfo, DeviceProgramId, GwsDim, LaunchArg, ParamKind, Placement, Pool, Shard,
};
use crate::{
    DType,
    dtype::Constant,
    error::{BackendError, ErrorStatus},
    kernel::{GPUOp, Kernel, Op, OpId},
    shape::Dim,
    slab::Slab,
};
use crate::{Map, Set};
use libloading::Library;
use nanoserde::DeJson;
use std::{
    ffi::{CString, c_void},
    ptr,
    sync::Arc,
    sync::atomic::{AtomicU64, Ordering},
    sync::mpsc::{Receiver, Sender, channel},
    sync::{Mutex, OnceLock},
    thread,
    time::Instant,
};

/// One initialized OpenCL memory pool per ordinal (process-wide table).
type PoolTable = Vec<Mutex<OpenCLMemoryPool>>;
/// One initialized OpenCL device per ordinal (process-wide table).
type DeviceTable = Vec<Mutex<OpenCLDevice>>;
/// Worker reply for a `Replay` command: the `(op, chunk, offset)` bindings it
/// resolved for the launch.
type ReplayReply = Sender<Result<Vec<(OpId, ChunkId, usize)>, BackendError>>;

// ── Global state ──────────────────────────────────────────────────────────────

static OPENCL_POOLS: OnceLock<PoolTable> = OnceLock::new();
static OPENCL_DEVICES: OnceLock<DeviceTable> = OnceLock::new();

#[derive(Debug, Default, DeJson)]
#[nserde(default)]
pub struct OpenCLConfig {
    /// Select which platforms will be used by `OpenCL` backend
    /// If set to None, uses all available platforms.
    /// default = None
    pub platform_ids: Option<Vec<usize>>,
    /// Number of in-order command queues per device. Queue assignment is
    /// static: the schedule spreads slot-disjoint launch chains across
    /// queues (slot affinity); the worker submits each command to its
    /// assigned queue with tail-event waits.
    /// default = 8
    pub queues: Option<usize>,
}

// OpenCL does not have the concept of memory pools,
// so we simply say it is all in one memory pool
#[derive(Debug)]
pub struct OpenCLMemoryPool {
    tx: Sender<Command>,
    #[allow(unused)]
    total_bytes: Dim,
    free_bytes: Arc<AtomicU64>,
    dev_info: DeviceInfo,
}

#[derive(Debug)]
pub struct OpenCLBuffer {
    pub ptr: *mut c_void,
    pub bytes: Dim,
}

#[derive(Debug)]
pub struct OpenCLDevice {
    tx: Sender<Command>,
    dev_info: Arc<DeviceInfo>,
    memory_pool: Pool,
}

#[derive(Debug)]
pub(super) struct OpenCLProgram {
    program: *mut c_void,
    kernel: *mut c_void,
    lws: [u32; 3],
    gws: Vec<GwsDim>,
    /// Per-`Param` kinds in head order, used at submission to split launch
    /// args into reads (`Global`) and writes (`GlobalMut`).
    params: Vec<ParamKind>,
}

#[derive(Debug)]
pub(super) struct OpenCLQueue {
    queue: *mut c_void, // points to device queue
}

enum Command {
    Allocate {
        bytes: Dim,
        reply: Sender<Result<ChunkId, BackendError>>,
    },
    /// Put a buffer on the free list for stable-address reuse. Frees
    /// nothing; VRAM is reclaimed only by `Dispose`.
    Release {
        buffer_id: ChunkId,
    },
    /// Free every free-list buffer at once (hard sync first). The only
    /// VRAM reclamation; every released id becomes invalid.
    Dispose,
    /// All-or-nothing claim of free-list ids for stable addresses.
    TryReuse {
        buffer_ids: Set<ChunkId>,
        reply: Sender<Result<bool, BackendError>>,
    },
    /// Blocking read-back: the reply is sent after the data arrived in
    /// host memory. Sync point — every queue drains first.
    PoolToHost {
        src: ChunkId,
        dst: *mut u8,
        bytes: Dim,
        reply: Sender<Result<(), BackendError>>,
    },
    /// Blocking copy into this pool's buffer: the worker drains every
    /// queue first, runs the transfer on queue 0, and replies after the
    /// data arrived. Same-pool pairs use CopyBuffer; anything else reads
    /// from `src_ptr` (host staging or a disk file mapping — valid across
    /// the blocking call, released caller-side after the reply).
    Copy {
        src_pool: Pool,
        src_buf: ChunkId,
        src_ptr: *const u8,
        src_offset: usize,
        bytes: Dim,
        dst_buf: ChunkId,
        dst_offset: usize,
        reply: Sender<Result<(), BackendError>>,
    },
    Compile {
        name: Box<str>,
        source: String,
        lws: [u32; 3],
        gws: Vec<GwsDim>,
        params: Vec<ParamKind>,
        reply: Sender<Result<DeviceProgramId, BackendError>>,
    },
    /// Run a whole partition at once — one roundtrip per replay.
    /// `cmds` are the schedule-ordered launches/aliases; `queues` their
    /// static queue assignment; `waits` the per-command producer-command
    /// edges (cross-queue RAW/WAR/WAW — same-queue needs nothing, the
    /// in-order queue is the guarantee); `allocs` the per-def allocation
    /// plan (`Reuse` a dead slot's chunk or `Fresh`); `bound` maps
    /// already-placed slots to chunks; `vars` are the scalar slots. The
    /// worker resolves edges to events by array index, allocates per plan,
    /// submits every launch to its queue, stashes dead chunks, holds the
    /// command events, and replies the fresh slot→chunk bindings WITHOUT
    /// draining: launches overlap caller-side CPU work, and the next
    /// queue-touching command drains first. No capture: repeats resubmit.
    Replay {
        cmds: Vec<Cmd>,
        queues: Vec<usize>,
        waits: Vec<Vec<usize>>,
        allocs: Vec<Vec<AllocPlan>>,
        bound: Vec<(OpId, ChunkId, usize)>,
        vars: Vec<(OpId, Constant)>,
        dims: Vec<(OpId, Dim)>,
        deaths: Vec<Vec<OpId>>,
        reply: ReplayReply,
    },
    /// Timed launch for autotune: drain every queue first (uncontended
    /// timing), then run the kernel solo on queue 0 and reply nanos.
    LaunchTimed {
        program_id: DeviceProgramId,
        args: Vec<LaunchArg>,
        reply: Sender<Result<u64, BackendError>>,
    },
    ReleaseProgram {
        program_id: DeviceProgramId,
    },
}

unsafe impl Send for Command {}

/// Single backend initializer: builds pools + devices together in one pass,
/// publishes both tables. Reads config directly; no init locks.
fn backend() -> Result<(&'static PoolTable, &'static DeviceTable), BackendError> {
    if let Some(pools) = OPENCL_POOLS.get()
        && let Some(devs) = OPENCL_DEVICES.get()
    {
        return Ok((pools, devs));
    }
    let (pools, devs) = initialize_backend()?;
    let _ = OPENCL_POOLS.set(pools);
    let _ = OPENCL_DEVICES.set(devs);
    match (OPENCL_POOLS.get(), OPENCL_DEVICES.get()) {
        (Some(pools), Some(devs)) => Ok((pools, devs)),
        _ => Err(BackendError { status: ErrorStatus::Initialization, context: "OpenCL init failed".into() }),
    }
}

fn initialize_backend() -> Result<(PoolTable, DeviceTable), BackendError> {
    let config = super::config();
    let debug_dev = super::debug_backends();
    let pools = ensure_pool_table(&config.opencl, debug_dev)?;
    let mut devs = Vec::with_capacity(pools.len());
    for (idx, pool) in pools.iter().enumerate() {
        let pool_id = Pool::OpenCL(u16::try_from(idx).expect("So many OpenCL devices..."));
        let guard = super::lock(pool_id, pool);
        let tx = guard.tx.clone();
        let dev_info = guard.dev_info.clone();
        drop(guard);
        devs.push(Mutex::new(OpenCLDevice { tx, dev_info: Arc::new(dev_info), memory_pool: pool_id }));
    }
    Ok((pools, devs))
}

pub(super) fn pool(id: u16) -> Result<&'static Mutex<OpenCLMemoryPool>, BackendError> {
    backend()?.0.get(id as usize).ok_or_else(|| no_pool(id))
}

fn no_pool(id: u16) -> BackendError {
    BackendError { status: ErrorStatus::Initialization, context: format!("Pool::OpenCL({id}) is not available").into() }
}

/// Builds the per-device pool table: loads the ICD, enumerates platforms and
/// devices, and spawns one worker (one context) per device. Pure builder,
/// called once from `backend()`.
pub(super) fn ensure_pool_table(config: &OpenCLConfig, debug_dev: bool) -> Result<Vec<Mutex<OpenCLMemoryPool>>, BackendError> {
    let mut pools: Vec<Mutex<OpenCLMemoryPool>> = Vec::new();
    if let Some(device_ids) = &config.platform_ids
        && device_ids.is_empty()
    {
        if debug_dev {
            println!("[opencl] configured out");
        }
        return Ok(pools);
    }

    // Block SIGABRT before any OpenCL library loading or API calls,
    // so that any ICD-created threads inherit SIGABRT as blocked.
    unsafe extern "C" {
        fn sigemptyset(set: *mut c_void) -> i32;
        fn sigaddset(set: *mut c_void, signum: i32) -> i32;
        fn pthread_sigmask(how: i32, set: *const c_void, oldset: *mut c_void) -> i32;
    }
    const SIGABRT: i32 = 6;
    const SIG_BLOCK: i32 = 0;
    let mut sigset = std::mem::MaybeUninit::<[u8; 128]>::uninit();
    unsafe { sigemptyset(sigset.as_mut_ptr().cast()) };
    unsafe { sigaddset(sigset.as_mut_ptr().cast(), SIGABRT) };
    let ret = unsafe { pthread_sigmask(SIG_BLOCK, sigset.as_ptr().cast(), ptr::null_mut()) };
    if ret != 0 {
        return Err(BackendError {
            status: ErrorStatus::Initialization,
            context: format!("pthread_sigmask failed: {ret}").into(),
        });
    }

    // Install a process-wide no-op SIGABRT handler to catch the signal
    // that the ROCm runtime sends via abort() when it detects context loss.
    // Must be on the main thread before any OpenCL calls.
    type SigH = unsafe extern "C" fn(i32);
    unsafe extern "C" {
        fn signal(sig: i32, handler: SigH) -> SigH;
    }
    unsafe extern "C" fn sigabrt_handler(_: i32) {}
    let _prev = unsafe { signal(SIGABRT, sigabrt_handler as SigH) };

    // Search for opencl dynamic library path, kinda primitive, but fast and mostly works
    let mut opencl_paths = Vec::new();
    opencl_paths.push(std::path::PathBuf::from("libOpenCL.so"));
    opencl_paths.push(std::path::PathBuf::from("libOpenCL.so.1"));
    for lib_folder in ["/lib", "/lib64", "/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu"] {
        if let Ok(lib_folder) = std::fs::read_dir(lib_folder) {
            for entry in lib_folder.flatten() {
                let path = entry.path();
                if path.is_file() {
                    let name = path.file_name().map_or("", |x| x.to_str().unwrap());
                    if name.contains("libOpenCL.so") {
                        opencl_paths.push(path);
                    }
                }
            }
        }
    }

    let opencl = opencl_paths.into_iter().find_map(|path| unsafe { Library::new(path) }.ok());
    let Some(opencl) = opencl else {
        return Err(BackendError { status: ErrorStatus::DyLibNotFound, context: "[OPENCL] runtime not found.".into() });
    };
    let clGetPlatformIDs: unsafe extern "C" fn(cl_uint, *mut *mut c_void, *mut cl_uint) -> OpenCLStatus =
        *unsafe { opencl.get(b"clGetPlatformIDs\0") }?;
    let clCreateContext: unsafe extern "C" fn(
        *const isize,
        cl_uint,
        *const *mut c_void,
        Option<unsafe extern "C" fn(*const i8, *const c_void, usize, *mut c_void)>,
        *mut c_void,
        *mut OpenCLStatus,
    ) -> *mut c_void = *unsafe { opencl.get(b"clCreateContext\0") }?;
    let clCreateCommandQueue: unsafe extern "C" fn(*mut c_void, *mut c_void, cl_bitfield, *mut OpenCLStatus) -> *mut c_void =
        *unsafe { opencl.get(b"clCreateCommandQueue\0") }?;
    let clGetDeviceIDs: unsafe extern "C" fn(*mut c_void, cl_bitfield, cl_uint, *mut *mut c_void, *mut cl_uint) -> OpenCLStatus =
        *unsafe { opencl.get(b"clGetDeviceIDs\0") }?;
    let _clReleaseCommandQueue: unsafe extern "C" fn(*mut c_void) -> OpenCLStatus =
        *unsafe { opencl.get(b"clReleaseCommandQueue\0") }?;
    let clEnqueueNDRangeKernel: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        cl_uint,
        *const usize,
        *const usize,
        *const usize,
        cl_uint,
        *const *mut c_void,
        *mut *mut c_void,
    ) -> OpenCLStatus = *unsafe { opencl.get(b"clEnqueueNDRangeKernel\0") }?;
    let clGetProgramBuildInfo: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        cl_uint,
        usize,
        *mut c_void,
        *mut usize,
    ) -> OpenCLStatus = *unsafe { opencl.get(b"clGetProgramBuildInfo\0") }?;
    let clBuildProgram: unsafe extern "C" fn(
        *mut c_void,
        cl_uint,
        *const *mut c_void,
        *const i8,
        Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
        *mut c_void,
    ) -> OpenCLStatus = *unsafe { opencl.get(b"clBuildProgram\0") }?;
    let clReleaseProgram: unsafe extern "C" fn(*mut c_void) -> OpenCLStatus = *unsafe { opencl.get(b"clReleaseProgram\0") }?;
    let clReleaseEvent: unsafe extern "C" fn(*mut c_void) -> OpenCLStatus = *unsafe { opencl.get(b"clReleaseEvent\0") }?;
    let _clReleaseContext: unsafe extern "C" fn(*mut c_void) -> OpenCLStatus = *unsafe { opencl.get(b"clReleaseContext\0") }?;
    let clSetKernelArg: unsafe extern "C" fn(*mut c_void, cl_uint, usize, *const c_void) -> OpenCLStatus =
        *unsafe { opencl.get(b"clSetKernelArg\0") }?;
    let clCreateKernel: unsafe extern "C" fn(*mut c_void, *const i8, *mut OpenCLStatus) -> *mut c_void =
        *unsafe { opencl.get(b"clCreateKernel\0") }?;
    let clReleaseMemObject: unsafe extern "C" fn(*mut c_void) -> OpenCLStatus = *unsafe { opencl.get(b"clReleaseMemObject\0") }?;
    let clGetDeviceInfo: unsafe extern "C" fn(*mut c_void, cl_uint, usize, *mut c_void, *mut usize) -> OpenCLStatus =
        *unsafe { opencl.get(b"clGetDeviceInfo\0") }?;
    let clCreateProgramWithSource: unsafe extern "C" fn(
        *mut c_void,
        cl_uint,
        *const *const i8,
        *const usize,
        *mut OpenCLStatus,
    ) -> *mut c_void = *unsafe { opencl.get(b"clCreateProgramWithSource\0") }?;
    let clEnqueueReadBuffer: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        cl_uint,
        usize,
        usize,
        *mut c_void,
        cl_uint,
        *const *mut c_void,
        *mut *mut c_void,
    ) -> OpenCLStatus = *unsafe { opencl.get(b"clEnqueueReadBuffer\0") }?;
    let clEnqueueWriteBuffer: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        cl_uint,
        usize,
        usize,
        *const c_void,
        cl_uint,
        *const *mut c_void,
        *mut *mut c_void,
    ) -> OpenCLStatus = *unsafe { opencl.get(b"clEnqueueWriteBuffer\0") }?;
    let clEnqueueCopyBuffer: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        usize,
        usize,
        usize,
        cl_uint,
        *const *mut c_void,
        *mut *mut c_void,
    ) -> OpenCLStatus = *unsafe { opencl.get(b"clEnqueueCopyBuffer\0") }?;
    let clCreateBuffer: unsafe extern "C" fn(*mut c_void, cl_bitfield, usize, *mut c_void, *mut OpenCLStatus) -> *mut c_void =
        *unsafe { opencl.get(b"clCreateBuffer\0") }?;
    let clFinish: unsafe extern "C" fn(*mut c_void) -> OpenCLStatus = *unsafe { opencl.get(b"clFinish\0") }?;
    let clGetPlatformInfo: unsafe extern "C" fn(*mut c_void, cl_uint, usize, *mut c_void, *mut usize) -> OpenCLStatus =
        *unsafe { opencl.get(b"clGetPlatformInfo\0") }?;

    let library = Arc::new(opencl);
    let platform_ids = {
        // Get the number of platforms
        let mut count: cl_uint = 0;
        unsafe { clGetPlatformIDs(0, ptr::null_mut(), &raw mut count) }.check(ErrorStatus::DeviceEnumeration)?;
        if count > 0 {
            // Get the platform ids.
            let len = count as usize;
            let mut ids: Vec<*mut c_void> = Vec::with_capacity(len);
            unsafe { clGetPlatformIDs(count, ids.as_mut_ptr(), ptr::null_mut()) }.check(ErrorStatus::DeviceEnumeration)?;
            unsafe { ids.set_len(len) };
            ids
        } else {
            Vec::new()
        }
    };
    for (_platform_id, platform) in
        platform_ids.iter().enumerate().filter(|(id, _)| config.platform_ids.as_ref().is_none_or(|ids| ids.contains(id)))
    {
        let platform = *platform;
        let Ok(device_ids) = {
            // Get the number of devices of device_type
            let mut count: cl_uint = 0;
            let mut status = unsafe { clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, ptr::null_mut(), &raw mut count) };
            if (OpenCLStatus::CL_SUCCESS != status) && (OpenCLStatus::CL_DEVICE_NOT_FOUND != status) {
                Err(status)
            } else if 0 < count {
                // Get the device ids.
                let len = count as usize;
                let mut ids: Vec<*mut c_void> = Vec::with_capacity(len);
                unsafe {
                    status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, count, ids.as_mut_ptr(), ptr::null_mut());
                    ids.set_len(len);
                };
                if OpenCLStatus::CL_SUCCESS == status {
                    Ok(ids)
                } else {
                    Err(status)
                }
            } else {
                Ok(Vec::default())
            }
        }
        .map_err(|err| err.check(ErrorStatus::DeviceEnumeration).err().unwrap()) else {
            continue;
        };
        if debug_dev {
            let platform_name = {
                let mut size: usize = 0;
                let Ok(()) = unsafe { clGetPlatformInfo(platform, CL_PLATFORM_NAME, 0, ptr::null_mut(), &raw mut size) }
                    .check(ErrorStatus::Initialization)
                else {
                    continue;
                };
                if size > 0 {
                    let count = size / core::mem::size_of::<u8>();
                    let mut data: Vec<u8> = Vec::with_capacity(count);
                    let Ok(()) = unsafe {
                        data.set_len(count);
                        clGetPlatformInfo(platform, CL_PLATFORM_NAME, size, data.as_mut_ptr().cast(), ptr::null_mut())
                    }
                    .check(ErrorStatus::Initialization) else {
                        continue;
                    };
                    data
                } else {
                    Vec::default()
                }
            };
            println!("[opencl] {} on devices:", String::from_utf8(platform_name).unwrap());
        }
        if device_ids.is_empty() {
            continue;
        }

        // One pool (one context, one worker thread) per device. Device info
        // is queried on the main thread (clGetDeviceInfo doesn't need a
        // context); each pool carries its device's info for later device
        // registration.
        for dev in device_ids.iter().copied() {
            let mut dev_info = DeviceInfo::default();
            let Ok(()) = query_device_info(dev, clGetDeviceInfo, &mut dev_info, debug_dev) else {
                continue;
            };
            let total_bytes = get_device_data(dev, clGetDeviceInfo, CL_DEVICE_GLOBAL_MEM_SIZE)
                .map(|bytes| Dim::from_ne_bytes(bytes.try_into().unwrap()))
                .unwrap_or(0);
            if debug_dev {
                println!("[opencl] device total memory: {} MB", total_bytes / (1024 * 1024));
            }

            let (tx, rx): (Sender<Command>, Receiver<Command>) = channel();
            let free_bytes_atomic = Arc::new(AtomicU64::new(total_bytes as u64));

            // Cast to usize for Send safety through the closure
            let worker_device: usize = dev as usize;
            let worker_library = library.clone();
            // This worker's own pool: submission resolves launch-arg
            // placements through the shard addressed to it.
            let worker_pool = Pool::OpenCL(u16::try_from(pools.len()).expect("So many OpenCL devices..."));
            thread::spawn({
                let free_bytes_atomic = Arc::clone(&free_bytes_atomic);
                move || {
                    let _worker_library = worker_library;
                    let devices: Vec<*mut c_void> = vec![worker_device as *mut c_void];
                    let mut status = OpenCLStatus::CL_SUCCESS;
                    let context = unsafe {
                        clCreateContext(
                            ptr::null(),
                            cl_uint::try_from(devices.len()).expect("So many devices..."),
                            devices.as_ptr(),
                            None,
                            ptr::null_mut(),
                            &raw mut status,
                        )
                    };
                    if status.check(ErrorStatus::Initialization).is_err() {
                        return;
                    }

                    let mut queues: Vec<OpenCLQueue> = Vec::with_capacity(devices.len());
                    for &dev in &devices {
                        // Hardware queues the micro-batch window is distributed
                        // over (`OpenCLConfig::queues`, default 8).
                        let queue_count = super::config().opencl.queues.unwrap_or(8);
                        for _ in 0..queue_count {
                            let mut qstatus = OpenCLStatus::CL_SUCCESS;
                            let new_queue = unsafe { clCreateCommandQueue(context, dev, 0, &raw mut qstatus) };
                            if qstatus.check(ErrorStatus::Initialization).is_ok() {
                                queues.push(OpenCLQueue { queue: new_queue });
                            }
                        }
                    }
                    if queues.is_empty() {
                        if super::debug_backends() {
                            println!("[opencl] device {worker_device}: no command queues created");
                        }
                        return;
                    }

                    let mut buffers: Slab<ChunkId, OpenCLBuffer> = Slab::new();
                    // Free-list ids for stable-address reuse (`Release`
                    // inserts, `TryReuse`/`Allocate` claim, `Dispose` frees),
                    // keyed by the exact byte size. A smaller request never
                    // takes a larger block, so a big buffer cannot be spent on
                    // a small output and then be missing for the big one
                    // (CUDA and tinygrad do the same). Slab entries stay so
                    // ChunkIds are monotonic and never alias a different
                    // buffer.
                    let mut free_set: Map<usize, Vec<ChunkId>> = Map::default();
                    let mut programs: Slab<DeviceProgramId, OpenCLProgram> = Slab::new();

                    // Submission state, all worker-local. `held` retains one
                    // event per replay command (null for aliases) across the
                    // async gap: every queue-touching command drains first
                    // (previous launches complete), then releases these
                    // exactly once. `pending_free` holds same-replay deaths
                    // aside: their last readers may still be in flight, so
                    // they join the free list only at the next drain, when
                    // completion is proven. Fresh allocation scans a
                    // snapshot of the free list taken after that drain —
                    // every scanned chunk is complete, no polling ever.
                    let mut held: Vec<*mut c_void> = Vec::new();
                    let mut pending_free: Vec<ChunkId> = Vec::new();

                    // Unblock SIGABRT so it can be delivered (absorbed by the no-op handler)
                    const SIG_UNBLOCK: i32 = 1;
                    unsafe {
                        let mut mask = std::mem::MaybeUninit::<[u8; 128]>::uninit();
                        sigemptyset(mask.as_mut_ptr().cast());
                        sigaddset(mask.as_mut_ptr().cast(), SIGABRT);
                        pthread_sigmask(SIG_UNBLOCK, mask.as_ptr().cast(), ptr::null_mut());
                    }

                    'work_thread_loop: while let Ok(cmd) = rx.recv() {
                        match cmd {
                            Command::Allocate { bytes, reply } => {
                                // Exact-size reuse first (stable addresses
                                // across repeats — those bytes were already
                                // paid for); else fresh.
                                if let Some(id) = free_set.get_mut(&(bytes as usize)).and_then(|ids| ids.pop()) {
                                    let _ = reply.send(Ok(id));
                                    continue;
                                }
                                if bytes > free_bytes_atomic.load(Ordering::SeqCst) as i64 {
                                    let _ = reply.send(Err(BackendError {
                                        status: ErrorStatus::MemoryAllocation,
                                        context: "Allocation failure".into(),
                                    }));
                                    continue 'work_thread_loop;
                                }
                                let mut status = OpenCLStatus::CL_SUCCESS;
                                let buffer = unsafe {
                                    clCreateBuffer(context, CL_MEM_READ_WRITE, bytes as usize, ptr::null_mut(), &raw mut status)
                                };
                                if let Err(e) = status.check(ErrorStatus::MemoryAllocation) {
                                    let _ = reply.send(Err(e));
                                    continue 'work_thread_loop;
                                }
                                free_bytes_atomic.fetch_sub(bytes as u64, Ordering::SeqCst);
                                let id = buffers.push(OpenCLBuffer { ptr: buffer, bytes });
                                let _ = reply.send(Ok(id));
                            }
                            Command::Release { buffer_id } => {
                                // Put the id on the free list for
                                // stable-address reuse. Frees nothing: VRAM is
                                // reclaimed only by Dispose.
                                if !buffers.contains_id(buffer_id) {
                                    debug_assert!(false, "release of unknown OpenCL buffer {buffer_id:?}");
                                    continue;
                                }
                                debug_assert!(
                                    !free_set
                                        .get(&(buffers[buffer_id].bytes as usize))
                                        .is_some_and(|ids| ids.contains(&buffer_id)),
                                    "double release of OpenCL buffer {buffer_id:?}"
                                );
                                free_set.entry(buffers[buffer_id].bytes as usize).or_default().push(buffer_id);
                            }
                            Command::Dispose => {
                                // The only reclamation: drain every in-order
                                // queue, release the held events, merge
                                // proven-complete deaths, then free the whole
                                // list at once. Every released id becomes
                                // invalid.
                                for q in &queues {
                                    let _ = unsafe { (clFinish)(q.queue) }.check(ErrorStatus::MemoryDeallocation);
                                }
                                for event in held.drain(..) {
                                    if !event.is_null() {
                                        let _ = unsafe { (clReleaseEvent)(event) }.check(ErrorStatus::Deinitialization);
                                    }
                                }
                                for id in pending_free.drain(..) {
                                    free_set.entry(buffers[id].bytes as usize).or_default().push(id);
                                }
                                for (_, ids) in core::mem::take(&mut free_set) {
                                    for buffer_id in ids {
                                        let OpenCLBuffer { ptr, bytes } = buffers[buffer_id];
                                        debug_assert!(!ptr.is_null(), "deallocating null buffer is invalid");
                                        let _ = unsafe { clReleaseMemObject(ptr) }.check(ErrorStatus::MemoryDeallocation);
                                        free_bytes_atomic.fetch_add(bytes as u64, Ordering::SeqCst);
                                        buffers.remove(buffer_id);
                                    }
                                }
                            }
                            Command::TryReuse { buffer_ids, reply } => {
                                // All-or-nothing: every id must be on the free
                                // list, else some address moved and the graph
                                // must be retraced. Exact size, like
                                // `Allocate`.
                                let ok = buffer_ids
                                    .iter()
                                    .all(|id| free_set.get(&(buffers[*id].bytes as usize)).is_some_and(|ids| ids.contains(id)));
                                if ok {
                                    for id in &buffer_ids {
                                        if let Some(ids) = free_set.get_mut(&(buffers[*id].bytes as usize)) {
                                            ids.retain(|x| x != id);
                                        }
                                    }
                                }
                                let _ = reply.send(Ok(ok));
                            }
                            Command::Copy { src_pool, src_buf, src_ptr, src_offset, bytes, dst_buf, dst_offset, reply } => {
                                // Blocking: drain every queue (prior launches
                                // on any queue are ordered before this), run
                                // the transfer on queue 0, reply after the
                                // data arrived. Same-pool pairs use
                                // CopyBuffer; hosted sources (host staging or
                                // a disk mapping) upload from `src_ptr`.
                                for q in &queues {
                                    if let Err(err) = unsafe { (clFinish)(q.queue) }.check(ErrorStatus::MemoryCopyP2P) {
                                        let _ = reply.send(Err(err));
                                        continue 'work_thread_loop;
                                    }
                                }
                                for event in held.drain(..) {
                                    if !event.is_null() {
                                        let _ = unsafe { (clReleaseEvent)(event) }.check(ErrorStatus::Deinitialization);
                                    }
                                }
                                for id in pending_free.drain(..) {
                                    free_set.entry(buffers[id].bytes as usize).or_default().push(id);
                                }
                                let dst_ptr = buffers[dst_buf].ptr;
                                debug_assert!(!dst_ptr.is_null(), "copy into null memory. Internal bug.");
                                let status = if src_pool == worker_pool {
                                    let src_ptr = buffers[src_buf].ptr;
                                    debug_assert!(!src_ptr.is_null(), "copy from null memory. Internal bug.");
                                    unsafe {
                                        (clEnqueueCopyBuffer)(
                                            queues[0].queue,
                                            src_ptr,
                                            dst_ptr,
                                            src_offset,
                                            dst_offset,
                                            bytes as usize,
                                            0,
                                            ptr::null(),
                                            ptr::null_mut(),
                                        )
                                    }
                                    .check(ErrorStatus::MemoryCopyP2P)
                                } else {
                                    debug_assert!(!src_ptr.is_null(), "copy from null host memory. Internal bug.");
                                    unsafe {
                                        (clEnqueueWriteBuffer)(
                                            queues[0].queue,
                                            dst_ptr,
                                            CL_BLOCKING,
                                            dst_offset,
                                            bytes as usize,
                                            src_ptr.cast(),
                                            0,
                                            ptr::null(),
                                            ptr::null_mut(),
                                        )
                                    }
                                    .check(ErrorStatus::MemoryCopyH2P)
                                };
                                let _ = reply.send(status);
                            }
                            Command::PoolToHost { src, dst, bytes, reply } => {
                                // Sync point: drain every queue, then read
                                // back on queue 0.
                                for q in &queues {
                                    if let Err(err) = unsafe { (clFinish)(q.queue) }.check(ErrorStatus::MemoryCopyP2H) {
                                        let _ = reply.send(Err(err));
                                        continue 'work_thread_loop;
                                    }
                                }
                                for event in held.drain(..) {
                                    if !event.is_null() {
                                        let _ = unsafe { (clReleaseEvent)(event) }.check(ErrorStatus::Deinitialization);
                                    }
                                }
                                for id in pending_free.drain(..) {
                                    free_set.entry(buffers[id].bytes as usize).or_default().push(id);
                                }
                                let OpenCLBuffer { ptr, .. } = buffers[src];
                                debug_assert!(!ptr.is_null(), "Trying to read null memory. Internal bug.");
                                let status = unsafe {
                                    (clEnqueueReadBuffer)(
                                        queues[0].queue,
                                        ptr,
                                        CL_BLOCKING,
                                        0,
                                        bytes as usize,
                                        dst.cast(),
                                        0,
                                        ptr::null(),
                                        ptr::null_mut(),
                                    )
                                }
                                .check(ErrorStatus::MemoryCopyP2H);
                                let _ = reply.send(status);
                            }
                            Command::Compile { name, source, lws, gws, params, reply } => {
                                let sources: &[&str] = &[source.as_str()];
                                let mut status = OpenCLStatus::CL_SUCCESS;
                                let program = unsafe {
                                    clCreateProgramWithSource(
                                        context,
                                        1,
                                        sources.as_ptr().cast(),
                                        [source.len()].as_ptr(),
                                        &raw mut status,
                                    )
                                };
                                if let Err(e) = status.check(ErrorStatus::KernelCompilation) {
                                    let _ = reply.send(Err(e));
                                    continue 'work_thread_loop;
                                }
                                if let Err(e) = unsafe {
                                    clBuildProgram(
                                        program,
                                        cl_uint::try_from(devices.len()).expect("So many devices..."),
                                        devices.as_ptr(),
                                        c"-cl-finite-math-only -cl-no-signed-zeros -cl-mad-enable".as_ptr().cast(),
                                        None,
                                        ptr::null_mut(),
                                    )
                                }
                                .check(ErrorStatus::KernelCompilation)
                                {
                                    // Try to get build log from first device
                                    let build_log =
                                        get_program_build_data(program, devices[0], clGetProgramBuildInfo, CL_PROGRAM_BUILD_LOG);
                                    match build_log {
                                        Ok(build_log) => {
                                            // A build failure is a normal backend
                                            // error: return it with the driver
                                            // log. Panicking here would kill the
                                            // worker and turn every later channel
                                            // send into a second panic.
                                            let _ = reply.send(Err(BackendError {
                                                status: ErrorStatus::KernelCompilation,
                                                context: format!("{e} {}", String::from_utf8_lossy(&build_log)).into(),
                                            }));
                                            continue 'work_thread_loop;
                                        }
                                        Err(status) => {
                                            let _ = reply.send(Err(status.check(ErrorStatus::KernelCompilation).err().unwrap()));
                                            continue 'work_thread_loop;
                                        }
                                    }
                                }
                                let mut status = OpenCLStatus::CL_SUCCESS;
                                let program_name = &CString::new(name.as_ref()).unwrap();
                                let kernel = unsafe { clCreateKernel(program, program_name.as_ptr().cast(), &raw mut status) };
                                if let Err(e) = status.check(ErrorStatus::KernelCompilation) {
                                    let _ = reply.send(Err(e));
                                    continue 'work_thread_loop;
                                }
                                let program_id = programs.push(OpenCLProgram { program, kernel, lws, gws, params });
                                let _ = reply.send(Ok(program_id));
                            }
                            Command::Replay { cmds, queues: assign, waits, allocs, bound, vars, dims, deaths, reply } => {
                                // One roundtrip per partition replay.
                                // Opening fence: the previous replay's
                                // launches are async — drain every queue
                                // first, so bound slots and free-list chunks
                                // are complete. Held events release exactly
                                // once; proven-complete deaths join the free
                                // list. NO end drain: this replay's launches
                                // overlap caller-side CPU work; the next
                                // queue-touching command fences.
                                for q in &queues {
                                    if let Err(err) = unsafe { (clFinish)(q.queue) }.check(ErrorStatus::KernelSync) {
                                        let _ = reply.send(Err(err));
                                        continue 'work_thread_loop;
                                    }
                                }
                                for event in held.drain(..) {
                                    if !event.is_null() {
                                        let _ = unsafe { (clReleaseEvent)(event) }.check(ErrorStatus::Deinitialization);
                                    }
                                }
                                for id in pending_free.drain(..) {
                                    free_set.entry(buffers[id].bytes as usize).or_default().push(id);
                                }
                                // Snapshot: everything in here is
                                // drained-complete. Same-replay deaths park
                                // in pending_free, invisible to the
                                // fallback scan by construction — a reused
                                // chunk's last reader may still be in
                                // flight, and only a schedule edge (baked
                                // reuse) or a fence (next replay) proves it
                                // complete. No polling, ever.
                                let mut snapshot: Map<usize, Vec<ChunkId>> = free_set.clone();
                                // Ownership split: bound inputs and escaping
                                // defs are caller-side Placements (Drop
                                // releases them). Intermediaries never become
                                // Placements: the worker allocates them here
                                // and parks them aside at death. Deterministic
                                // order in, stable addresses out.
                                let result = (|| -> Result<Vec<(OpId, ChunkId, usize)>, BackendError> {
                                    let vars_map: Map<OpId, Constant> = vars.into_iter().collect();
                                    let dims_map: Map<OpId, Dim> = dims.into_iter().collect();
                                    let mut slot_chunk: Map<OpId, (ChunkId, usize)> =
                                        bound.into_iter().map(|(s, c, o)| (s, (c, o))).collect();
                                    // Fresh defs' region lengths (offset is 0
                                    // for worker-allocated defs; the length
                                    // travels back so the caller names the
                                    // live region on the chunk).
                                    let mut fresh: Map<OpId, usize> = Map::default();
                                    let mut stashed: Map<OpId, (ChunkId, usize)> = Map::default();
                                    let mut cmd_events: Vec<*mut c_void> = vec![ptr::null_mut(); cmds.len()];
                                    debug_assert_eq!(cmds.len(), assign.len(), "replay queue assignment length mismatch");
                                    debug_assert_eq!(cmds.len(), waits.len(), "replay wait edge length mismatch");
                                    debug_assert_eq!(cmds.len(), allocs.len(), "replay alloc plan length mismatch");
                                    for (idx, cmd) in cmds.iter().enumerate() {
                                        match cmd {
                                            Cmd::Launch { program, args, outputs } => {
                                                let queue = assign[idx];
                                                for ((slot, dtype, dims), plan) in outputs.iter().zip(allocs[idx].iter()) {
                                                    if slot_chunk.contains_key(slot) {
                                                        continue;
                                                    }
                                                    let chunk = match plan {
                                                        AllocPlan::Reuse(dead) => stashed.remove(dead),
                                                        AllocPlan::Fresh => None,
                                                    };
                                                    // Fresh defs name their region length (evaluated
                                                    // bytes, offset 0); reused defs inherit the dead
                                                    // slot's region.
                                                    let (chunk, len) = match chunk {
                                                        Some(region) => region,
                                                        None => {
                                                            let el = Dim::from(dtype.bit_size() / 8);
                                                            let bytes = dims.iter().map(|d| dims_map[d]).fold(el, |a, b| a * b);
                                                            if bytes < 0 {
                                                                return Err(BackendError {
                                                                    status: ErrorStatus::MemoryAllocation,
                                                                    context: format!(
                                                                        "replay allocated negative bytes for {slot:?}"
                                                                    )
                                                                    .into(),
                                                                });
                                                            }
                                                            // Poll-free exact-size
                                                            // reuse over the snapshot
                                                            // only. Fresh VRAM
                                                            // last — parallelism over
                                                            // memory savings, always.
                                                            let key = bytes as usize;
                                                            let reused = snapshot.get_mut(&key).and_then(|ids| ids.pop());
                                                            if let Some(id) = reused {
                                                                if let Some(ids) = free_set.get_mut(&key) {
                                                                    ids.retain(|x| *x != id);
                                                                }
                                                                (id, bytes as usize)
                                                            } else {
                                                                if bytes > free_bytes_atomic.load(Ordering::SeqCst) as i64 {
                                                                    return Err(BackendError {
                                                                        status: ErrorStatus::MemoryAllocation,
                                                                        context: "Allocation failure".into(),
                                                                    });
                                                                }
                                                                let mut status = OpenCLStatus::CL_SUCCESS;
                                                                let buffer = unsafe {
                                                                    clCreateBuffer(
                                                                        context,
                                                                        CL_MEM_READ_WRITE,
                                                                        bytes as usize,
                                                                        ptr::null_mut(),
                                                                        &raw mut status,
                                                                    )
                                                                };
                                                                status.check(ErrorStatus::MemoryAllocation)?;
                                                                free_bytes_atomic.fetch_sub(bytes as u64, Ordering::SeqCst);
                                                                let id = buffers.push(OpenCLBuffer { ptr: buffer, bytes });
                                                                (id, bytes as usize)
                                                            }
                                                        }
                                                    };
                                                    slot_chunk.insert(*slot, (chunk, 0));
                                                    fresh.insert(*slot, len);
                                                }
                                                // Edges resolve to events by
                                                // array index: producers are
                                                // earlier launches (schedule
                                                // invariant); aliases produce
                                                // nothing to wait on.
                                                let mut edge_events: Vec<*mut c_void> = Vec::with_capacity(waits[idx].len());
                                                for &p in &waits[idx] {
                                                    debug_assert!(p < idx, "replay: wait edge points forward");
                                                    let event = cmd_events[p];
                                                    debug_assert!(!event.is_null(), "replay: wait edge points at an alias");
                                                    if !edge_events.contains(&event) {
                                                        edge_events.push(event);
                                                    }
                                                }
                                                cmd_events[idx] = submit_slots(
                                                    &programs,
                                                    &buffers,
                                                    program.program_id,
                                                    args,
                                                    &slot_chunk,
                                                    &vars_map,
                                                    queue,
                                                    &queues,
                                                    &edge_events,
                                                    clEnqueueNDRangeKernel,
                                                    clSetKernelArg,
                                                )?;
                                            }
                                            Cmd::Alias { class, to } => {
                                                let chunk = *slot_chunk.get(to).ok_or_else(|| BackendError {
                                                    status: ErrorStatus::KernelLaunch,
                                                    context: format!("replay: alias target {to:?} is unplaced").into(),
                                                })?;
                                                slot_chunk.insert(*class, chunk);
                                            }
                                            Cmd::Copy { .. } => {
                                                unreachable!("copies are Copy partitions, never device runs")
                                            }
                                        }
                                        for dead in &deaths[idx] {
                                            if let Some(region) = slot_chunk.remove(dead) {
                                                // Worker-owned intermediaries
                                                // park in the stash: a baked
                                                // reuse takes them by slot,
                                                // leftovers join pending at
                                                // the end. Bound inputs stay
                                                // caller-owned — the caller's
                                                // Drop releases those.
                                                // Alias-shared chunks die
                                                // twice; the chunk guard
                                                // keeps one entry.
                                                if fresh.contains_key(dead)
                                                    && !stashed.values().any(|&c| c == region)
                                                    && !pending_free.contains(&region.0)
                                                {
                                                    stashed.insert(*dead, region);
                                                }
                                            }
                                        }
                                    }
                                    // Unclaimed stashes never had a taker:
                                    // park them for the next fence.
                                    pending_free.extend(stashed.drain().map(|(_, region)| region.0));
                                    // This replay's events outlive the reply
                                    // (async): the next fence releases them.
                                    held = cmd_events;
                                    // Survivors escape the partition: caller
                                    // turns them into Placements, naming the
                                    // live region length on each chunk.
                                    Ok(fresh
                                        .iter()
                                        .filter(|(s, _)| slot_chunk.contains_key(s))
                                        .map(|(s, len)| (*s, slot_chunk[s].0, *len))
                                        .collect())
                                })();
                                let _ = reply.send(result);
                            }
                            Command::LaunchTimed { program_id, args, reply } => {
                                // Uncontended timing for autotune: drain
                                // every queue, release the held events, merge
                                // proven-complete deaths, then run the kernel
                                // solo on queue 0 with no waits. The finish
                                // proves it complete, so its event releases
                                // immediately — nothing is held.
                                for q in &queues {
                                    if let Err(err) = unsafe { (clFinish)(q.queue) }.check(ErrorStatus::KernelSync) {
                                        let _ = reply.send(Err(err));
                                        continue 'work_thread_loop;
                                    }
                                }
                                for event in held.drain(..) {
                                    if !event.is_null() {
                                        let _ = unsafe { (clReleaseEvent)(event) }.check(ErrorStatus::Deinitialization);
                                    }
                                }
                                for id in pending_free.drain(..) {
                                    free_set.entry(buffers[id].bytes as usize).or_default().push(id);
                                }
                                let start = Instant::now();
                                let result = submit_launch(
                                    &programs,
                                    &buffers,
                                    program_id,
                                    &args,
                                    &queues,
                                    clEnqueueNDRangeKernel,
                                    clSetKernelArg,
                                )
                                .and_then(|event| {
                                    let status = unsafe { (clFinish)(queues[0].queue) }.check(ErrorStatus::KernelSync);
                                    let _ = unsafe { (clReleaseEvent)(event) }.check(ErrorStatus::Deinitialization);
                                    status
                                });
                                let nanos = start.elapsed().as_nanos() as u64;
                                let _ = reply.send(result.map(|()| nanos));
                            }
                            Command::ReleaseProgram { program_id } => {
                                let _ = unsafe { clReleaseProgram(programs[program_id].program) }
                                    .check(ErrorStatus::Deinitialization);
                                programs.remove(program_id);
                            }
                        }
                    }
                    //println!("DEINIT receiver");
                }
            });

            pools.push(Mutex::new(OpenCLMemoryPool { tx: tx.clone(), total_bytes, free_bytes: free_bytes_atomic, dev_info }));
        }
    }
    #[allow(unused)]
    let _ = library;
    Ok(pools)
}

pub(super) fn device(id: u16) -> Result<&'static Mutex<OpenCLDevice>, BackendError> {
    backend()?.1.get(id as usize).ok_or_else(|| BackendError {
        status: ErrorStatus::Initialization,
        context: format!("Dev::OpenCL({id}) is not available").into(),
    })
}

pub(super) fn device_count() -> u16 {
    backend().map(|(_, devs)| devs.len() as u16).unwrap_or(0)
}

/// Enqueues one kernel onto the given queue with the schedule-computed
/// wait events and returns its completion event. No tracking: ordering
/// is the schedule's edges (same-queue is FIFO) plus the replay fences.
/// The caller holds the event until the next fence releases it.
#[allow(clippy::too_many_arguments)]
fn enqueue_tracked(
    programs: &Slab<DeviceProgramId, OpenCLProgram>,
    program_id: DeviceProgramId,
    params: &[(*const c_void, usize)],
    global_size: Vec<Dim>,
    queue: usize,
    queues: &[OpenCLQueue],
    waits: &[*mut c_void],
    clEnqueueNDRangeKernel: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        cl_uint,
        *const usize,
        *const usize,
        *const usize,
        cl_uint,
        *const *mut c_void,
        *mut *mut c_void,
    ) -> OpenCLStatus,
    clSetKernelArg: unsafe extern "C" fn(*mut c_void, cl_uint, usize, *const c_void) -> OpenCLStatus,
) -> Result<*mut c_void, BackendError> {
    debug_assert!(programs.contains_id(program_id), "launch of unknown program {program_id:?}");
    debug_assert!(queue < queues.len(), "launch on missing queue {queue}");
    let program = &programs[program_id];
    // Callers always pass the full 3D grid (missing group factors are
    // single groups); work_dim is 3 and every ranged axis is addressable.
    // A caller-side empty grid would be work_dim=0, which is invalid.
    debug_assert!(!global_size.is_empty(), "empty global work size is work_dim=0");
    for (i, (arg_ptr, arg_size)) in (0_u32..).zip(params.iter()) {
        unsafe { (clSetKernelArg)(program.kernel, i, *arg_size, *arg_ptr) }.check(ErrorStatus::IncorrectKernelArg)?;
    }
    // The driver requires exactly work_dim local sizes: the stored triple
    // pairs with the 3D grid by construction. Widened to host `size_t`
    // here: the stored `u32` triple must never reach the driver directly.
    let lws64: [u64; 3] = program.lws.map(u64::from);
    let lws_ptr = if global_size.is_empty() {
        ptr::null()
    } else {
        lws64[..global_size.len().min(lws64.len())].as_ptr().cast()
    };
    // Global work size is checked against the device grid limits before
    // enqueueing (same values the compile-time check in gws_from_kernel uses).
    let max_grid = [2_147_483_647i64, 65_535, 65_535];
    for (i, g) in global_size.iter().enumerate().take(3) {
        if *g < 0 || *g > max_grid[i] {
            return Err(BackendError {
                status: ErrorStatus::KernelLaunch,
                context: format!("global work size dim {i} {g} exceeds device max {}", max_grid[i]).into(),
            });
        }
    }
    // The waits are schedule-computed producer events; the enqueued
    // command retains them, the caller holds the returned event.
    let mut event: *mut c_void = ptr::null_mut();
    unsafe {
        (clEnqueueNDRangeKernel)(
            queues[queue].queue,
            program.kernel,
            u32::try_from(global_size.len()).unwrap_or(3),
            ptr::null(),
            global_size.as_ptr().cast(),
            lws_ptr,
            u32::try_from(waits.len()).unwrap_or(0),
            if waits.is_empty() { ptr::null() } else { waits.as_ptr() },
            &raw mut event,
        )
    }
    .check(ErrorStatus::KernelLaunch)?;
    debug_assert!(!event.is_null(), "kernel enqueue returned no event");
    Ok(event)
}

/// Resolves queue-local slots against the replay's slot→chunk map (scalars
/// from `vars`), evaluates the grid, and enqueues with the
/// schedule-computed wait events. The partition-replay path: args are
/// slots, not placements. Returns the completion event.
#[allow(clippy::too_many_arguments)]
fn submit_slots(
    programs: &Slab<DeviceProgramId, OpenCLProgram>,
    buffers: &Slab<ChunkId, OpenCLBuffer>,
    program_id: DeviceProgramId,
    args: &[OpId],
    slot_chunk: &Map<OpId, (ChunkId, usize)>,
    scalars: &Map<OpId, Constant>,
    queue: usize,
    queues: &[OpenCLQueue],
    waits: &[*mut c_void],
    clEnqueueNDRangeKernel: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        cl_uint,
        *const usize,
        *const usize,
        *const usize,
        cl_uint,
        *const *mut c_void,
        *mut *mut c_void,
    ) -> OpenCLStatus,
    clSetKernelArg: unsafe extern "C" fn(*mut c_void, cl_uint, usize, *const c_void) -> OpenCLStatus,
) -> Result<*mut c_void, BackendError> {
    debug_assert!(programs.contains_id(program_id), "launch of unknown program {program_id:?}");
    debug_assert!(queue < queues.len(), "launch on missing queue {queue}");
    assert!(args.len() <= programs[program_id].params.len(), "more launch args than program params");
    // clSetKernelArg copies the value immediately, so stable storage for
    // the cl_mem handles and scalar bytes within this call is enough —
    // reserved up front: `params` below borrows these vecs while they
    // grow, and any reallocation would dangle the stored pointers.
    let mut mem_args: Vec<*mut c_void> = Vec::with_capacity(args.len());
    let mut scalar_values: Vec<Box<[u8]>> = Vec::with_capacity(args.len());
    let mut params: Vec<(*const c_void, usize)> = Vec::with_capacity(args.len());
    for slot in args.iter() {
        if let Some((chunk, offset)) = slot_chunk.get(slot) {
            // cl_mem is opaque: the region offset must be 0.
            debug_assert_eq!(*offset, 0, "OpenCL replay slot with nonzero offset");
            mem_args.push(buffers[*chunk].ptr);
            let value = mem_args.last().unwrap();
            params.push((core::ptr::from_ref(value).cast(), core::mem::size_of::<*mut c_void>()));
        } else if let Some(constant) = scalars.get(slot) {
            scalar_values.push(constant.to_le_bytes().into());
            let value = scalar_values.last().unwrap();
            params.push((value.as_ptr().cast(), value.len()));
        } else {
            return Err(BackendError {
                status: ErrorStatus::KernelLaunch,
                context: format!("replay: launch slot {slot:?} is neither placed nor bound").into(),
            });
        }
    }
    let global_size: Vec<Dim> = (0..3)
        .map(|i| {
            let g = programs[program_id]
                .gws
                .get(i)
                .map(|gdim| {
                    gdim.eval(&mut |ordinal| {
                        scalars.get(&args[ordinal]).and_then(|c| c.as_dim()).expect("gws param must be a Variable slot")
                    })
                })
                .unwrap_or(1);
            // 3D grid always (mirroring CUDA): a missing group factor is a
            // single group, never a dropped axis. Truncating to the zipped
            // length orphans local-only axes, whose indices then read
            // garbage from nonexistent dimensions.
            g * Dim::from(programs[program_id].lws[i])
        })
        .collect();
    enqueue_tracked(programs, program_id, &params, global_size, queue, queues, waits, clEnqueueNDRangeKernel, clSetKernelArg)
}

/// Resolves `LaunchArg` regions against the buffer table, evaluates the
/// grid, and enqueues with no waits (solo use: the caller drained first).
/// The autotune (`LaunchTimed`) path: args carry regions, not slots.
/// Returns the completion event.
#[allow(clippy::too_many_arguments)]
fn submit_launch(
    programs: &Slab<DeviceProgramId, OpenCLProgram>,
    buffers: &Slab<ChunkId, OpenCLBuffer>,
    program_id: DeviceProgramId,
    args: &[LaunchArg],
    queues: &[OpenCLQueue],
    clEnqueueNDRangeKernel: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        cl_uint,
        *const usize,
        *const usize,
        *const usize,
        cl_uint,
        *const *mut c_void,
        *mut *mut c_void,
    ) -> OpenCLStatus,
    clSetKernelArg: unsafe extern "C" fn(*mut c_void, cl_uint, usize, *const c_void) -> OpenCLStatus,
) -> Result<*mut c_void, BackendError> {
    debug_assert!(programs.contains_id(program_id), "launch of unknown program {program_id:?}");
    assert!(args.len() <= programs[program_id].params.len(), "more launch args than program params");
    // clSetKernelArg copies the value immediately, so stable storage for
    // the cl_mem handles and scalar bytes within this call is enough —
    // reserved up front: `params` below borrows these vecs while they
    // grow, and any reallocation would dangle the stored pointers.
    let mut mem_args: Vec<*mut c_void> = Vec::with_capacity(args.len());
    let mut scalar_values: Vec<Box<[u8]>> = Vec::with_capacity(args.len());
    let mut params: Vec<(*const c_void, usize)> = Vec::with_capacity(args.len());
    for arg in args.iter() {
        match arg {
            LaunchArg::Buffer { chunk, offset, len: _ } => {
                // cl_mem objects are opaque: no sub-buffer views, so the
                // region offset must be 0 (Vulkan/CUDA apply it natively).
                debug_assert_eq!(*offset, 0, "OpenCL launch arg with nonzero offset");
                mem_args.push(buffers[*chunk].ptr);
                let value = mem_args.last().unwrap();
                params.push((core::ptr::from_ref(value).cast(), core::mem::size_of::<*mut c_void>()));
            }
            LaunchArg::Variable(constant) => {
                scalar_values.push(constant.to_le_bytes().into());
                let value = scalar_values.last().unwrap();
                params.push((value.as_ptr().cast(), value.len()));
            }
        }
    }
    let global_size: Vec<Dim> = (0..3)
        .map(|i| {
            let g = programs[program_id]
                .gws
                .get(i)
                .map(|gdim| {
                    gdim.eval(&mut |ordinal| match &args[ordinal] {
                        LaunchArg::Variable(c) => c.as_dim().unwrap(),
                        LaunchArg::Buffer { .. } => unreachable!("gws param must be a Variable launch arg"),
                    })
                })
                .unwrap_or(1);
            // 3D grid always (mirroring CUDA): a missing group factor is a
            // single group, never a dropped axis. Truncating to the zipped
            // length orphans local-only axes, whose indices then read
            // garbage from nonexistent dimensions.
            g * Dim::from(programs[program_id].lws[i])
        })
        .collect();
    enqueue_tracked(programs, program_id, &params, global_size, 0, queues, &[], clEnqueueNDRangeKernel, clSetKernelArg)
}

impl OpenCLMemoryPool {
    pub fn free_bytes(&self) -> Dim {
        self.free_bytes.load(Ordering::SeqCst) as i64
    }

    pub fn allocate(&mut self, bytes: Dim) -> Result<ChunkId, BackendError> {
        let (reply, reply_rx) = channel();
        self.tx.send(Command::Allocate { bytes, reply }).unwrap();
        reply_rx.recv().unwrap()
    }

    /// Put a buffer on the free list for stable-address reuse. Frees
    /// nothing; VRAM is reclaimed only by [`OpenCLMemoryPool::dispose`].
    pub fn release(&mut self, buffer_id: ChunkId) {
        self.tx.send(Command::Release { buffer_id }).unwrap();
    }

    /// Free all buffers in the free list at once (hard sync first). The
    /// only VRAM reclamation; every released id becomes invalid.
    pub fn dispose(&mut self) {
        self.tx.send(Command::Dispose).unwrap();
    }

    /// Tries to reuse existing allocations, all or nothing: every id must
    /// be on the free list (stable addresses) or nothing is claimed.
    pub fn try_reuse_allocations(&mut self, buffer_ids: &Set<ChunkId>) -> bool {
        let (reply, reply_rx) = channel();
        self.tx.send(Command::TryReuse { buffer_ids: buffer_ids.clone(), reply }).unwrap();
        reply_rx.recv().unwrap().unwrap_or(false)
    }

    /// Blocking read-back (sync point).
    pub fn pool_to_host(&mut self, src: ChunkId, dst: &mut [u8]) -> Result<(), BackendError> {
        let (reply, reply_rx) = channel();
        self.tx.send(Command::PoolToHost { src, dst: dst.as_mut_ptr(), bytes: dst.len() as Dim, reply }).unwrap();
        reply_rx.recv().unwrap()
    }
}

impl OpenCLDevice {
    pub fn info(&self) -> Arc<DeviceInfo> {
        self.dev_info.clone()
    }

    pub fn compile(&mut self, kernel: &Kernel, debug_asm: bool) -> Result<DeviceProgramId, BackendError> {
        // --- Rendered descriptor: head order Params, Grid, LocalWorkSize, Source ---
        let rendered = kernel.render()?;
        let err = |what: &str| BackendError {
            status: ErrorStatus::KernelCompilation,
            context: format!("OpenCL compile: {what}").into(),
        };
        let mut order = rendered.ops_in_order();
        let Some(GPUOp::Params(params)) = order.next().and_then(Op::as_gpu) else {
            return Err(err("head op is not Params"));
        };
        let Some(GPUOp::Grid(gws)) = order.next().and_then(Op::as_gpu) else {
            return Err(err("second op is not Grid"));
        };
        let Some(GPUOp::LocalWorkSize(lws)) = order.next().and_then(Op::as_gpu) else {
            return Err(err("third op is not LocalWorkSize"));
        };
        let Some(Op::Source(source)) = order.next() else {
            return Err(err("fourth op is not Source"));
        };

        let name = format!("k_{}", lws.iter().map(ToString::to_string).collect::<Vec<_>>().join("_"),);

        if debug_asm {
            println!();
            println!("{}", source.as_str());
        }

        let (reply, reply_rx) = channel();
        self.tx
            .send(Command::Compile {
                name: name.into(),
                source: source.as_str().to_string(),
                lws: *lws,
                gws: gws.to_vec(),
                params: params.to_vec(),
                reply,
            })
            .unwrap();
        reply_rx.recv().unwrap()
    }

    /// Timed launch for autotune: the worker drains every queue first,
    /// then the kernel runs solo on queue 0; the wall-clock nanos are
    /// measured around enqueue+finish.
    pub fn launch_timed(&mut self, program_id: DeviceProgramId, args: &[LaunchArg]) -> Result<u64, BackendError> {
        let (reply, reply_rx) = channel();
        self.tx.send(Command::LaunchTimed { program_id, args: args.to_vec(), reply }).unwrap();
        reply_rx.recv().unwrap()
    }

    pub fn release(&mut self, program_id: DeviceProgramId) {
        //println!("[OPENCL] release program_id={program_id:?}");
        self.tx.send(Command::ReleaseProgram { program_id }).unwrap();
    }

    pub fn free_compute(&self) -> u128 {
        self.dev_info.compute
    }
}

/// A scheduled OpenCL partition: commands plus every decision replay
/// needs — per-command queue, producer-command wait edges, per-def
/// allocation plans, deaths. Replay resolves edges and plans against
/// runtime state (events, chunks) and submits; it computes nothing.
#[derive(Debug)]
pub(crate) struct OpenCLPartition {
    pub(crate) cmds: Vec<Cmd>,
    pub(crate) deaths: Vec<Vec<OpId>>,
    pub(crate) queues: Vec<usize>,
    waits: Vec<Vec<usize>>,
    allocs: Vec<Vec<AllocPlan>>,
    pub(crate) dev: u16,
}

impl OpenCLDevice {
    pub(crate) fn schedule(cmds: Vec<Cmd>, outputs: &Set<OpId>, live_out: Set<OpId>, dev: u16) -> OpenCLPartition {
        // Deaths: a slot dies at its last read unless pinned (a plan
        // output or read after this partition).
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
        // Static queue assignment (slot affinity): a command joins its
        // read-slots' queue when they agree (the RAW wait disappears);
        // slot-disjoint chains spread round-robin so independent launches
        // overlap on different queues. Same-queue commands need no edge:
        // the in-order queue is the ordering guarantee. Cross-queue
        // RAW/WAR/WAW become explicit producer-command edges; replay turns
        // them into event waits by array index. Bound inputs (no producing
        // command here) need no edge: the opening drain of every replay
        // proves the previous partition complete.
        //
        // Aliases are transparent: tracking is keyed by canonical slot
        // (union-find over rebinds), so readers of an alias order against
        // the base's writer, and reuse of a dead base waits the alias's
        // readers too.
        //
        // Allocation pairing is structural: a def reuses a dead slot's
        // chunk only for an identical (dtype, dims) spec — equal bytes
        // by construction, no evaluation. Each dead chunk is paired at
        // most once; the reuse's overwrite edges the dead slot's last
        // readers explicitly (the def may not read the slot itself).
        let nq = super::config().opencl.queues.unwrap_or(8).max(1);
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
        let mut spec: Map<OpId, (DType, Vec<OpId>)> = Map::default();
        let mut paired: Set<OpId> = Set::default();
        let mut round_robin = 0usize;
        let mut assign: Vec<usize> = Vec::with_capacity(cmds.len());
        let mut waits: Vec<Vec<usize>> = Vec::with_capacity(cmds.len());
        let mut allocs: Vec<Vec<AllocPlan>> = Vec::with_capacity(cmds.len());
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
                    let mut plans: Vec<AllocPlan> = Vec::with_capacity(defs.len());
                    for (slot, dtype, dims) in defs {
                        let root = canon(*slot, &parent);
                        if let Some(&(w, wq)) = writer.get(&root) {
                            edge(w, wq, queue, &mut edges);
                        }
                        if let Some(rs) = readers.get(&root) {
                            for &(r, rq) in rs {
                                edge(r, rq, queue, &mut edges);
                            }
                        }
                        // Reuse scan: dead strictly before this command (a
                        // slot dying here may be read by this very launch —
                        // overwriting it would corrupt the read), identical
                        // spec, unpaired. Death order is static; the first
                        // structural match wins (deterministic).
                        let mut reuse = None;
                        for dead_list in deaths.iter().take(idx) {
                            for dead in dead_list {
                                if paired.contains(dead) {
                                    continue;
                                }
                                if spec.get(dead).is_some_and(|s| s.0 == *dtype && s.1 == *dims) {
                                    reuse = Some(*dead);
                                    break;
                                }
                            }
                            if reuse.is_some() {
                                break;
                            }
                        }
                        if let Some(dead) = reuse {
                            paired.insert(dead);
                            for &(r, rq) in readers.get(&canon(dead, &parent)).map(Vec::as_slice).unwrap_or(&[]) {
                                edge(r, rq, queue, &mut edges);
                            }
                            plans.push(AllocPlan::Reuse(dead));
                        } else {
                            plans.push(AllocPlan::Fresh);
                        }
                        writer.insert(root, (idx, queue));
                        readers.insert(root, Vec::new());
                        spec.insert(*slot, (*dtype, dims.clone()));
                        slot_queue.insert(*slot, queue);
                    }
                    edges.sort_unstable();
                    waits.push(edges);
                    allocs.push(plans);
                    assign.push(queue);
                }
                Cmd::Alias { class, to } => {
                    // Zero-cost rebind: no executable, no queue traffic, no
                    // edges. Union the slots so later tracking sees one
                    // value; the alias itself reads nothing executable.
                    let root = canon(*to, &parent);
                    parent.insert(*class, root);
                    let queue = slot_queue.get(to).copied().unwrap_or(0);
                    assign.push(queue);
                    waits.push(Vec::new());
                    allocs.push(Vec::new());
                    slot_queue.insert(*class, queue);
                }
                Cmd::Copy { .. } => unreachable!("copies are Copy partitions, never device runs"),
            }
        }
        OpenCLPartition { cmds, deaths, queues: assign, waits, allocs, dev }
    }

    /// Copy executing a transfer into this device's pool: host uploads go
    /// through a blocking WriteBuffer, same-pool pairs through a blocking
    /// CopyBuffer, disk uploads read straight from the file mapping —
    /// everything else is later work. Single-shard placements only.
    pub fn copy(&self, src: &Placement, dst: &Placement, bytes: Dim) -> Result<(), BackendError> {
        debug_assert!(bytes >= 0, "OpenCL copy of negative bytes");
        let [src_shard] = &src.shards[..] else {
            todo!("OpenCL copy of multi-shard source placement")
        };
        let [dst_shard] = &dst.shards[..] else {
            todo!("OpenCL copy of multi-shard destination placement")
        };
        debug_assert_eq!(dst_shard.pool, self.memory_pool, "OpenCL copy destination is not on this device");
        let dead = |_| BackendError { status: ErrorStatus::MemoryCopyP2P, context: "opencl worker thread died".into() };
        let dead_rx = |_: std::sync::mpsc::RecvError| BackendError {
            status: ErrorStatus::MemoryCopyP2P,
            context: "opencl worker hung up".into(),
        };
        let (reply, reply_rx) = channel();
        let send = |cmd| self.tx.send(cmd).map_err(dead);
        match src_shard.pool {
            p if p == self.memory_pool => {
                send(Command::Copy {
                    src_pool: p,
                    src_buf: src_shard.chunk,
                    src_ptr: ptr::null(),
                    src_offset: src_shard.offset,
                    bytes,
                    dst_buf: dst_shard.chunk,
                    dst_offset: dst_shard.offset,
                    reply,
                })?;
            }
            Pool::Host => {
                // The host lock is held across the blocking roundtrip: the
                // source pointer stays valid. The worker never takes it.
                let host = super::host::pool();
                let pool = super::lock(Pool::Host, host);
                let src_bytes = pool.get_buffer(src_shard.chunk);
                assert!(src_shard.offset + bytes as usize <= src_bytes.len(), "OpenCL upload source extent exceeded");
                let src_ptr = unsafe { src_bytes.as_ptr().add(src_shard.offset) };
                send(Command::Copy {
                    src_pool: Pool::Host,
                    src_buf: src_shard.chunk,
                    src_ptr,
                    src_offset: 0,
                    bytes,
                    dst_buf: dst_shard.chunk,
                    dst_offset: dst_shard.offset,
                    reply,
                })?;
            }
            #[cfg(unix)]
            Pool::Disk => {
                // Straight from the file mapping, no staging buffer. The
                // extent holds exact tensor bytes; the destination is
                // over-allocated — never read past the extent. The chunk
                // stays mapped across the blocking call (released
                // caller-side after the reply).
                let disk = super::disk::pool();
                let dpool = super::lock(Pool::Disk, disk);
                let (base, extent) = dpool.mapped_ptr(src_shard.chunk);
                assert!(src_shard.offset + bytes as usize <= extent as usize, "OpenCL disk upload source extent exceeded");
                let ptr = unsafe { base.add(src_shard.offset) };
                let n = bytes.min(extent - src_shard.offset as Dim);
                send(Command::Copy {
                    src_pool: Pool::Disk,
                    src_buf: src_shard.chunk,
                    src_ptr: ptr,
                    src_offset: 0,
                    bytes: n,
                    dst_buf: dst_shard.chunk,
                    dst_offset: dst_shard.offset,
                    reply,
                })?;
            }
            #[cfg(windows)]
            Pool::Disk => todo!("OpenCL copy from disk on windows"),
            p => todo!("OpenCL copy from {p:?}"),
        }
        reply_rx.recv().map_err(dead_rx)?
    }
}

impl OpenCLPartition {
    pub(crate) fn replay(
        &self,
        dev: &mut OpenCLDevice,
        resolved: &mut Map<OpId, Arc<Placement>>,
        vars: &Map<OpId, Constant>,
        dims: &Map<OpId, Dim>,
    ) -> Result<(), BackendError> {
        let my_pool = dev.memory_pool;
        // Bound slots addressed to this pool; caller-side defs stay
        // unbound for the worker's per-command allocator.
        let mut bound = Vec::with_capacity(resolved.len());
        for (slot, placement) in resolved.iter() {
            if let Some(shard) = placement.shards.iter().find(|s| s.pool == my_pool) {
                bound.push((*slot, shard.chunk, shard.offset));
            }
        }
        let vars_vec: Vec<(OpId, Constant)> = vars.iter().map(|(s, c)| (*s, *c)).collect();
        let dims_vec: Vec<(OpId, Dim)> = dims.iter().map(|(s, d)| (*s, *d)).collect();
        let dead = |_| BackendError { status: ErrorStatus::KernelLaunch, context: "opencl worker thread died".into() };
        let dead_rx = |_: std::sync::mpsc::RecvError| BackendError {
            status: ErrorStatus::KernelLaunch,
            context: "opencl worker hung up".into(),
        };
        let (reply, reply_rx) = channel();
        dev.tx
            .send(Command::Replay {
                cmds: self.cmds.clone(),
                queues: self.queues.clone(),
                waits: self.waits.clone(),
                allocs: self.allocs.clone(),
                bound,
                vars: vars_vec,
                dims: dims_vec,
                deaths: self.deaths.clone(),
                reply,
            })
            .map_err(dead)?;
        for (slot, chunk, len) in reply_rx.recv().map_err(dead_rx)?? {
            resolved.insert(slot, Arc::new(Placement { shards: vec![Shard { pool: my_pool, chunk, offset: 0, len }] }));
        }
        for dead in self.deaths.iter().flatten() {
            resolved.remove(dead);
        }
        Ok(())
    }
}

impl OpenCLStatus {
    fn check(self, status: ErrorStatus) -> Result<(), BackendError> {
        if self == Self::CL_SUCCESS {
            Ok(())
        } else {
            Err(BackendError { status, context: format!("{self:?}").into() })
        }
    }
}

fn query_device_info(
    device: *mut c_void,
    clGetDeviceInfo: unsafe extern "C" fn(*mut c_void, cl_uint, usize, *mut c_void, *mut usize) -> OpenCLStatus,
    dev_info: &mut DeviceInfo,
    debug_dev: bool,
) -> Result<(), BackendError> {
    let device_name = get_device_data(device, clGetDeviceInfo, CL_DEVICE_NAME)?;
    let device_name = String::from_utf8(device_name).unwrap();
    let max_work_item_dims = get_device_data(device, clGetDeviceInfo, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS)?;
    if debug_dev {
        println!("[opencl] {device_name}");
    }
    let max_work_item_dims = u32::from_ne_bytes(max_work_item_dims.try_into().unwrap()) as usize;
    let mwis = get_device_data(device, clGetDeviceInfo, CL_DEVICE_MAX_WORK_ITEM_SIZES)?;
    let mut max_local_work_dims: Vec<u32> = vec![0; max_work_item_dims];
    for i in 0..max_work_item_dims {
        let max_dim_size: usize = usize::from_ne_bytes([
            mwis[i * 8],
            mwis[i * 8 + 1],
            mwis[i * 8 + 2],
            mwis[i * 8 + 3],
            mwis[i * 8 + 4],
            mwis[i * 8 + 5],
            mwis[i * 8 + 6],
            mwis[i * 8 + 7],
        ]);
        max_local_work_dims[i] = max_dim_size as u32;
    }
    let mlt = 256;
    // No portable global-size query exists in OpenCL; hardcode the limits the
    // major implementations (NVIDIA/AMD) enforce: x up to 2^31-1, y/z 65535.
    let max_global_work_dims: Vec<Dim> = (0..max_work_item_dims)
        .map(|i| {
            if i == 0 {
                Dim::from(2_147_483_647i64)
            } else {
                Dim::from(65_535i64)
            }
        })
        .collect();
    *dev_info = DeviceInfo {
        compute: 1024 * 1024 * 1024,
        max_global_work_dims,
        max_local_threads: mlt,
        max_local_work_dims,
        preferred_vector_size: u8::try_from(u32::from_ne_bytes(
            get_device_data(device, clGetDeviceInfo, CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT)?.try_into().unwrap(),
        ))
        .expect("What a vector width...")
            * 4,
        local_mem_size: Dim::try_from(usize::from_ne_bytes(
            get_device_data(device, clGetDeviceInfo, CL_DEVICE_LOCAL_MEM_SIZE)?.try_into().unwrap(),
        ))
        .expect("What a memory size..."),
        max_register_bytes: 256,
        has_native_exp2: true,
        supported_vec_lens: vec![2, 3, 4, 8, 16],
        vector_depth: 1,
        tensor_cores: false,
        tenstorrent: false,
        tile: [1, 1],
        tile_sizes: vec![],
        mma_variants: vec![],
        num_circular_buffers: 0,
        has_openmp: false,
        name: device_name.into_boxed_str(),
        warp_size: {
            if let Ok(device_type_data) = get_device_data(device, clGetDeviceInfo, CL_DEVICE_TYPE) {
                let device_type = u64::from_ne_bytes(device_type_data.try_into().unwrap_or_default());
                if device_type & CL_DEVICE_TYPE_GPU != 0 { 64 } else { 1 }
            } else {
                1
            }
        },
        cc: [0, 0],
        dtype_capability: [DTypeCapability::all(); DType::N_DTYPES],
    };
    dev_info.dtype_capability[DType::BF16 as usize] = DTypeCapability::none();
    // SPIR-V/OpenCL codegen has no fp8 casts yet: unusable dtypes.
    dev_info.dtype_capability[DType::F8E4M3 as usize] = DTypeCapability::none();
    dev_info.dtype_capability[DType::F8E5M2 as usize] = DTypeCapability::none();
    if let Ok(extensions) = get_device_data(device, clGetDeviceInfo, CL_DEVICE_EXTENSIONS) {
        let has_fp16 = extensions.split(|&b| b == b' ').any(|token| token == b"cl_khr_fp16");
        if !has_fp16 {
            dev_info.dtype_capability[DType::F16 as usize] = DTypeCapability::none();
        }
        let has_tensor = extensions.split(|&b| b == b' ').any(|token| token == b"cl_intel_subgroup_matrix_multiply_accumulate");
        if has_tensor {
            dev_info.tensor_cores = true;
        }
    }
    Ok(())
}

fn get_device_data(
    device: *mut c_void,
    clGetDeviceInfo: unsafe extern "C" fn(*mut c_void, cl_uint, usize, *mut c_void, *mut usize) -> OpenCLStatus,
    param_name: cl_uint,
) -> Result<Vec<u8>, BackendError> {
    let size = {
        let mut size: usize = 0;
        let ocl_status = unsafe { clGetDeviceInfo(device, param_name, 0, ptr::null_mut(), &raw mut size) };
        if OpenCLStatus::CL_SUCCESS != ocl_status {
            return Err(BackendError {
                status: ErrorStatus::DeviceQuery,
                context: format!("Failed to get device info {param_name}, {ocl_status:?}").into(),
            });
        }
        Ok::<usize, BackendError>(size)
    }?;
    if 0 < size {
        let count = size / core::mem::size_of::<u8>();
        let mut data: Vec<u8> = Vec::with_capacity(count);
        unsafe {
            data.set_len(count);
            clGetDeviceInfo(device, param_name, size, data.as_mut_ptr().cast(), ptr::null_mut())
        }
        .check(ErrorStatus::DeviceQuery)?;
        Ok(data)
    } else {
        Ok(Vec::default())
    }
}

fn get_program_build_data(
    program: *mut c_void,
    device: *mut c_void,
    clGetProgramBuildInfo: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        cl_uint,
        usize,
        *mut c_void,
        *mut usize,
    ) -> OpenCLStatus,
    param_name: cl_uint,
) -> Result<Vec<u8>, OpenCLStatus> {
    let size = {
        let mut size: usize = 0;
        let status = unsafe { clGetProgramBuildInfo(program, device, param_name, 0, ptr::null_mut(), &raw mut size) };
        if OpenCLStatus::CL_SUCCESS == status {
            Ok(size)
        } else {
            Err(status)
        }
    }?;
    if 0 < size {
        let count = size / core::mem::size_of::<u8>();
        let mut data: Vec<u8> = Vec::with_capacity(count);
        let status = unsafe {
            data.set_len(count);
            clGetProgramBuildInfo(program, device, param_name, size, data.as_mut_ptr().cast(), ptr::null_mut())
        };
        if OpenCLStatus::CL_SUCCESS == status {
            Ok(data)
        } else {
            Err(status)
        }
    } else {
        Ok(Vec::default())
    }
}

type cl_int = i32;
type cl_uint = u32;
type cl_bitfield = u64;

const CL_PLATFORM_NAME: cl_uint = 0x0902; // 2306
const CL_DEVICE_NAME: cl_uint = 0x102B; // 4139
const CL_DEVICE_GLOBAL_MEM_SIZE: cl_uint = 0x101F; // 4127
const CL_DEVICE_LOCAL_MEM_SIZE: cl_uint = 0x1023; // 4131
//const CL_DEVICE_MAX_MEM_ALLOC_SIZE: cl_uint = 0x1010; // 4112
//const CL_DEVICE_MIN_DATA_TYPE_ALIGN_SIZE: cl_uint = 0x101A; // 4122
//const CL_DEVICE_MAX_WORK_GROUP_SIZE: cl_uint = 0x1004; // 4100
const CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS: cl_uint = 0x1003; // 4099
//const CL_DEVICE_MAX_PRIVATE_MEMORY_SIZE: cl_uint = 0x1160; // 4448
const CL_DEVICE_MAX_WORK_ITEM_SIZES: cl_uint = 0x1005; // 4101
const CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT: cl_uint = 0x100A; // 4106
const CL_DEVICE_EXTENSIONS: cl_uint = 0x1030; // 4144

const CL_DEVICE_TYPE: cl_uint = 0x1000;
const CL_DEVICE_TYPE_GPU: cl_bitfield = 1 << 2;
const CL_DEVICE_TYPE_ALL: cl_bitfield = 0xFFFF_FFFF;
const CL_MEM_READ_WRITE: cl_bitfield = 1;
//const CL_MEM_READ_ONLY: cl_bitfield = 4;
const CL_BLOCKING: cl_uint = 1;
const CL_PROGRAM_BUILD_LOG: cl_uint = 0x1183; // 4483

#[allow(clippy::upper_case_acronyms)]
#[derive(Copy, Clone, PartialEq, Debug, Eq)]
#[repr(C)]
enum OpenCLStatus {
    CL_DEVICE_NOT_FOUND = -1, // 0xFFFF_FFFF
    CL_SUCCESS = 0,
    CL_MEM_OBJECT_ALLOCATION_FAILURE = -4,
    CL_OUT_OF_RESOURCES = -5,
    CL_OUT_OF_HOST_MEMORY = -6,
    CL_IMAGE_FORMAT_NOT_SUPPORTED = -10,
    CL_MISALIGNED_SUB_BUFFER_OFFSET = -13,
    CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST = -14,
    CL_INVALID_VALUE = -30,
    CL_INVALID_DEVICE_QUEUE = -33,
    CL_INVALID_CONTEXT = -34,
    CL_INVALID_COMMAND_QUEUE = -36,
    CL_INVALID_MEM_OBJECT = -38,
    CL_INVALID_IMAGE_SIZE = -40,
    CL_INVALID_SAMPLER = -41,
    CL_INVALID_PROGRAM = -44,
    CL_INVALID_PROGRAM_EXECUTABLE = -45,
    CL_INVALID_KERNEL_NAME = -46,
    CL_INVALID_KERNEL_DEFINITION = -47,
    CL_INVALID_KERNEL = -48,
    CL_INVALID_ARG_INDEX = -49,
    CL_INVALID_ARG_VALUE = -50,
    CL_INVALID_ARG_SIZE = -51,
    CL_INVALID_KERNEL_ARGS = -52,
    CL_INVALID_WORK_DIMENSION = -53,
    CL_INVALID_WORK_GROUP_SIZE = -54,
    CL_INVALID_WORK_ITEM_SIZE = -55,
    CL_INVALID_GLOBAL_OFFSET = -56,
    CL_INVALID_EVENT_WAIT_LIST = -57,
    CL_INVALID_EVENT = -58,
    CL_INVALID_OPERATION = -59,
    CL_INVALID_BUFFER_SIZE = -61,
    CL_INVALID_GLOBAL_WORK_SIZE = -63,
    CL_INVALID_PROPERTY = -64,
    CL_MAX_SIZE_RESTRICTION_EXCEEDED = -72,
    UNKNOWN,
}

impl From<cl_int> for OpenCLStatus {
    fn from(status: cl_int) -> Self {
        match status {
            -4 => Self::CL_MEM_OBJECT_ALLOCATION_FAILURE,
            -5 => Self::CL_OUT_OF_RESOURCES,
            -6 => Self::CL_OUT_OF_HOST_MEMORY,
            -10 => Self::CL_IMAGE_FORMAT_NOT_SUPPORTED,
            -13 => Self::CL_MISALIGNED_SUB_BUFFER_OFFSET,
            -14 => Self::CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST,
            -30 => Self::CL_INVALID_VALUE,
            -33 => Self::CL_INVALID_DEVICE_QUEUE,
            -34 => Self::CL_INVALID_CONTEXT,
            -36 => Self::CL_INVALID_COMMAND_QUEUE,
            -38 => Self::CL_INVALID_MEM_OBJECT,
            -40 => Self::CL_INVALID_IMAGE_SIZE,
            -41 => Self::CL_INVALID_SAMPLER,
            -44 => Self::CL_INVALID_PROGRAM,
            -45 => Self::CL_INVALID_PROGRAM_EXECUTABLE,
            -46 => Self::CL_INVALID_KERNEL_NAME,
            -47 => Self::CL_INVALID_KERNEL_DEFINITION,
            -48 => Self::CL_INVALID_KERNEL,
            -49 => Self::CL_INVALID_ARG_INDEX,
            -50 => Self::CL_INVALID_ARG_VALUE,
            -51 => Self::CL_INVALID_ARG_SIZE,
            -52 => Self::CL_INVALID_KERNEL_ARGS,
            -53 => Self::CL_INVALID_WORK_DIMENSION,
            -54 => Self::CL_INVALID_WORK_GROUP_SIZE,
            -55 => Self::CL_INVALID_WORK_ITEM_SIZE,
            -56 => Self::CL_INVALID_GLOBAL_OFFSET,
            -57 => Self::CL_INVALID_EVENT_WAIT_LIST,
            -58 => Self::CL_INVALID_EVENT,
            -59 => Self::CL_INVALID_OPERATION,
            -61 => Self::CL_INVALID_BUFFER_SIZE,
            -63 => Self::CL_INVALID_GLOBAL_WORK_SIZE,
            -64 => Self::CL_INVALID_PROPERTY,
            -72 => Self::CL_MAX_SIZE_RESTRICTION_EXCEEDED,
            _ => Self::UNKNOWN,
        }
    }
}
