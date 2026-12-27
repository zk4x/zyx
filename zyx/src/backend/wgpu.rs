// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

use super::{
    AllocPlan, BackendError, Cmd, ChunkId, ChunkPool, DeviceInfo, ErrorStatus, GwsDim, LaunchArg, MemCtx, Placement, Pool,
    Shard,
};
use crate::{
    DType, Map, Set,
    backend::{DTypeCapability, DeviceProgramId},
    dtype::Constant,
    kernel::{GPUOp, Kernel, Op, OpId, ParamKind},
    shape::Dim,
    slab::Slab,
};
use nanoserde::DeJson;
use pollster::FutureExt;
use std::{
    sync::{Arc, Mutex, OnceLock, atomic::AtomicU64},
    time::Instant,
};
use wgpu::{BindGroupLayout, BufferDescriptor, BufferUsages, ComputePipeline, PowerPreference, ShaderModule, wgt::PollType};

#[derive(DeJson, Debug)]
#[nserde(default)]
pub struct WGPUConfig {
    /// Enable this backend
    pub enabled: bool,
}

impl Default for WGPUConfig {
    fn default() -> Self {
        Self { enabled: true }
    }
}

#[derive(Debug)]
pub struct WGPUBuffer {
    buffer: wgpu::Buffer,
}

pub(crate) struct WgpuMemCtx {
    device: Arc<wgpu::Device>,
}

pub(super) fn reserved_size(bytes: usize) -> usize {
    let align = wgpu::COPY_BUFFER_ALIGNMENT as usize;
    (bytes + align - 1) / align * align
}

/// WGSL uniform member `(size, alignment)` for one scalar parameter type.
fn uniform_scalar_layout(dt: DType) -> Result<(usize, usize), BackendError> {
    Ok(match dt {
        DType::Bool | DType::I8 | DType::I16 | DType::I32 | DType::I64 | DType::U8 | DType::U16 | DType::U32 | DType::U64
        | DType::F32 => (4, 4),
        DType::F16 => (2, 2),
        _ => {
            return Err(BackendError {
                status: ErrorStatus::KernelCompilation,
                context: format!("wgsl: {dt} has no uniform scalar type").into(),
            });
        }
    })
}

/// Write one launch's scalar variable into its slot in the WGSL `Params`
/// uniform buffer, matching the narrowed WGSL scalar types.
fn write_uniform_arg(bytes: &mut [u8], offset: usize, dtype: DType, value: Constant) -> Result<(), BackendError> {
    let bad = |msg: String| BackendError { status: ErrorStatus::KernelLaunch, context: msg.into() };
    let put = |bytes: &mut [u8], raw: &[u8]| {
        bytes[offset..offset + raw.len()].copy_from_slice(raw);
    };
    match dtype {
        DType::Bool => {
            let v = match value {
                Constant::Bool(v) => i32::from(v),
                other => i32::try_from(other.as_integer().ok_or_else(|| bad(format!("wgsl: bool variable {other:?}")))?)
                    .map_err(|_| bad(format!("wgsl: bool variable {other:?}")))?,
            };
            put(bytes, &v.to_le_bytes());
        }
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => {
            let v = value.as_integer().ok_or_else(|| bad(format!("wgsl: integer variable {value:?}")))?;
            let v = i32::try_from(v).map_err(|_| bad(format!("wgsl: variable {v} does not fit i32")))?;
            put(bytes, &v.to_le_bytes());
        }
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => {
            let v = value.as_integer().ok_or_else(|| bad(format!("wgsl: unsigned variable {value:?}")))?;
            let v = u32::try_from(v).map_err(|_| bad(format!("wgsl: variable {v} does not fit u32")))?;
            put(bytes, &v.to_le_bytes());
        }
        DType::F16 => match value {
            Constant::F16(raw) => put(bytes, &raw),
            other => return Err(bad(format!("wgsl: f16 variable got {other:?}"))),
        },
        DType::F32 => match value {
            Constant::F32(raw) => put(bytes, &raw),
            other => return Err(bad(format!("wgsl: f32 variable got {other:?}"))),
        },
        _ => return Err(bad(format!("wgsl: {dtype} variable has no uniform type"))),
    }
    Ok(())
}

pub(super) fn alloc_buffer(ctx: &WgpuMemCtx, bytes: usize) -> Result<WGPUBuffer, BackendError> {
    let buffer = ctx.device.create_buffer(&BufferDescriptor {
        label: None,
        size: bytes as u64,
        usage: BufferUsages::from_bits_truncate(
            BufferUsages::STORAGE.bits() | BufferUsages::COPY_SRC.bits() | BufferUsages::COPY_DST.bits(),
        ),
        mapped_at_creation: false,
    });
    Ok(WGPUBuffer { buffer })
}

pub(super) fn free_buffer(_ctx: &WgpuMemCtx, buffer: WGPUBuffer) {
    buffer.buffer.destroy();
}

#[derive(Debug)]
pub struct WGPUMemoryPool {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter: wgpu::Adapter,
    pub(super) chunks: ChunkPool,
    dev_info: DeviceInfo,
}

static WGPU_POOLS: OnceLock<Vec<Mutex<WGPUMemoryPool>>> = OnceLock::new();
static WGPU_DEVICES: OnceLock<Vec<Mutex<WGPUDevice>>> = OnceLock::new();

/// Single backend initializer: builds pools + devices together in one pass,
/// publishes both tables. Reads config directly; no init locks.
fn backend() -> Result<(&'static Vec<Mutex<WGPUMemoryPool>>, &'static Vec<Mutex<WGPUDevice>>), BackendError> {
    if let Some(pools) = WGPU_POOLS.get()
        && let Some(devs) = WGPU_DEVICES.get()
    {
        return Ok((pools, devs));
    }
    let config = super::config();
    let debug_dev = super::debug_backends();
    let pools = ensure_pool_table(&config.wgpu, debug_dev)?;
    let mut devs = Vec::with_capacity(pools.len());
    for (idx, pool) in pools.iter().enumerate() {
        let pool_id = Pool::WGPU(u16::try_from(idx).expect("So many WGPU devices..."));
        let guard = super::lock(pool_id, pool);
        devs.push(Mutex::new(WGPUDevice {
            dev_info: Arc::new(guard.dev_info.clone()),
            memory_pool: pool_id,
            device: guard.device.clone(),
            adapter: guard.adapter.clone(),
            programs: Slab::new(),
            queue: guard.queue.clone(),
            pending: Vec::new(),
        }));
        drop(guard);
    }
    let _ = WGPU_POOLS.set(pools);
    let _ = WGPU_DEVICES.set(devs);
    match (WGPU_POOLS.get(), WGPU_DEVICES.get()) {
        (Some(pools), Some(devs)) => Ok((pools, devs)),
        _ => Err(BackendError { status: ErrorStatus::Initialization, context: "WGPU init failed".into() }),
    }
}

pub(super) fn pool(id: u16) -> Result<&'static Mutex<WGPUMemoryPool>, BackendError> {
    backend()?.0.get(id as usize).ok_or_else(|| no_pool(id))
}

fn no_pool(id: u16) -> BackendError {
    BackendError { status: ErrorStatus::Initialization, context: format!("Pool::WGPU({id}) is not available").into() }
}

#[derive(Debug)]
pub struct WGPUDevice {
    dev_info: Arc<DeviceInfo>,
    memory_pool: Pool,
    device: Arc<wgpu::Device>,
    #[allow(unused)]
    adapter: wgpu::Adapter,
    programs: Slab<DeviceProgramId, WGPUProgram>,
    queue: Arc<wgpu::Queue>,
    /// Pending micro-batch window: launches accumulate here in program order
    /// until the window is flushed (or a sync point arrives), then
    /// the whole window is recorded into ONE command encoder and submitted
    /// with a single `queue.submit` (the single in-order queue preserves
    /// ordering — no waits are needed).
    pending: Vec<(DeviceProgramId, Vec<LaunchArg>)>,
}

#[derive(Debug)]
#[allow(dead_code)]
pub(super) struct WGPUProgram {
    name: String,
    shader: ShaderModule,
    pipeline: ComputePipeline,
    bind_group_layout: BindGroupLayout,
    gws: Vec<GwsDim>,
    /// Uniform binding index for the scalar `Variable` params, if any.
    uniform_binding: Option<u32>,
    /// Each scalar variable's param ordinals and byte offset in the
    /// `Params` uniform struct, in WGSL declaration order.
    variables: Vec<(usize, DType, usize)>,
    uniform_size: usize,
}

pub(super) fn ensure_pool_table(config: &WGPUConfig, debug_dev: bool) -> Result<Vec<Mutex<WGPUMemoryPool>>, BackendError> {
    let mut pools: Vec<Mutex<WGPUMemoryPool>> = Vec::new();
    if !config.enabled {
        if debug_dev {
            println!("[WGPU] configured out");
        }
        return Ok(pools);
    }

    let power_preference = PowerPreference::from_env().unwrap_or(wgpu::PowerPreference::HighPerformance);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::empty(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds { for_resource_creation: None, for_device_loss: None },
        backend_options: wgpu::BackendOptions::from_env_or_default(),
        display: None,
    });

    if debug_dev {
        println!("[WGPU] requesting device with {power_preference:#?} power preference");
    }

    let (wgpu_adapter, wgpu_device, wgpu_queue, info) = async {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions { power_preference, ..Default::default() })
            .await
            .expect("Failed at adapter creation.");
        let info = adapter.get_info();
        let mut features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::SHADER_F64) {
            features |= wgpu::Features::SHADER_F64;
        }
        if adapter.features().contains(wgpu::Features::SHADER_INT64) {
            features |= wgpu::Features::SHADER_INT64;
        }
        if adapter.features().contains(wgpu::Features::SHADER_F16) {
            features |= wgpu::Features::SHADER_F16;
        }
        if adapter.features().contains(wgpu::Features::SUBGROUP) {
            features |= wgpu::Features::SUBGROUP;
        }
        if adapter.features().contains(wgpu::Features::SUBGROUP_BARRIER) {
            features |= wgpu::Features::SUBGROUP_BARRIER;
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: features,
                required_limits: adapter.limits(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            })
            .await
            .expect("Failed at device creation");
        (adapter, device, queue, info)
    }
    .block_on();

    if debug_dev {
        println!("[WGPU] {} ({}) — {:#?}", info.name, info.device, info.backend);
    }
    let device = Arc::new(wgpu_device);
    let queue = Arc::new(wgpu_queue);
    if debug_dev {
        println!("[WGPU] device total memory: {} MB", 1_000_000_000u64 / (1024 * 1024));
    }
    let limits = device.limits();
    let wgpu_features = wgpu_adapter.features();
    let dtype_capability = {
        let mut ops = [DTypeCapability::all(); DType::N_DTYPES];
        // Vulkan driver produces incorrect f64 results on some AMD GPUs (RADV).
        // Users who need reliable f64 should use the Vulkan backend directly.
        ops[DType::F64 as usize] = DTypeCapability::none();
        if !wgpu_features.contains(wgpu::Features::SHADER_INT64) {
            ops[DType::I64 as usize] = DTypeCapability::none();
            ops[DType::U64 as usize] = DTypeCapability::none();
        }
        if !wgpu_features.contains(wgpu::Features::SHADER_F16) {
            ops[DType::F16 as usize] = DTypeCapability::none();
        }
        ops[DType::BF16 as usize] = DTypeCapability::none();
        // WGSL has no 8-bit float type: fp8 casts are unusable.
        ops[DType::F8E4M3 as usize] = DTypeCapability::none();
        ops[DType::F8E5M2 as usize] = DTypeCapability::none();
        ops
    };
    let pool_id = Pool::WGPU(u16::try_from(pools.len()).expect("So many WGPU devices..."));
    pools.push(Mutex::new(WGPUMemoryPool {
        device,
        queue,
        adapter: wgpu_adapter,
        chunks: ChunkPool::new(pool_id, Arc::new(AtomicU64::new(1_000_000_000))),
        dev_info: DeviceInfo {
            compute: 1024 * 1024 * 1024 * 1024,
            max_global_work_dims: vec![
                i64::from(limits.max_compute_workgroups_per_dimension) * i64::from(limits.max_compute_workgroups_per_dimension),
                i64::from(limits.max_compute_workgroups_per_dimension),
                i64::from(limits.max_compute_workgroups_per_dimension),
            ],
            max_local_threads: limits.max_compute_invocations_per_workgroup,
            max_local_work_dims: vec![
                limits.max_compute_workgroup_size_x,
                limits.max_compute_workgroup_size_y,
                limits.max_compute_workgroup_size_z,
            ],
            preferred_vector_size: 4,
            local_mem_size: 64 * 1024,
            max_register_bytes: 512,
            tensor_cores: false,
            warp_size: 32,
            cc: [0, 0],
            has_native_exp2: true,
            supported_vec_lens: vec![2, 3, 4],
            vector_depth: 1,
            dtype_capability,
            tenstorrent: false,
            tile: [1, 1],
            tile_sizes: vec![],
            mma_variants: vec![],
            num_circular_buffers: 0,
            has_openmp: false,
            name: info.name.clone().into_boxed_str(),
        },
    }));

    Ok(pools)
}

pub(super) fn device(id: u16) -> Result<&'static Mutex<WGPUDevice>, BackendError> {
    backend()?.1.get(id as usize).ok_or_else(|| BackendError {
        status: ErrorStatus::Initialization,
        context: format!("Dev::WGPU({id}) is not available").into(),
    })
}

pub(super) fn device_count() -> u16 {
    backend().map(|(_, devs)| devs.len() as u16).unwrap_or(0)
}

impl WGPUMemoryPool {
    pub fn free_bytes(&self) -> Dim {
        self.chunks.free_bytes()
    }

    fn mem_ctx(&self) -> MemCtx {
        MemCtx::Wgpu(WgpuMemCtx { device: Arc::clone(&self.device) })
    }

    pub fn allocate(&mut self, bytes: Dim) -> Result<ChunkId, BackendError> {
        let mut ctx = self.mem_ctx();
        self.chunks.allocate(&mut ctx, bytes)
    }

    pub fn release(&mut self, buffer_id: ChunkId) {
        self.chunks.release(buffer_id);
    }

    pub fn dispose(&mut self) {
        let mut ctx = self.mem_ctx();
        self.chunks.dispose(&mut ctx);
    }

    /// Blocking read-back (sync point: drains the queue via poll(Wait)).
    #[allow(clippy::unnecessary_box_returns)]
    #[allow(clippy::unnecessary_wraps)]
    pub fn pool_to_host(&mut self, src: ChunkId, dst: &mut [u8]) -> Result<(), BackendError> {
        self.pool_to_host_at(src, 0, dst)
    }
    pub fn pool_to_host_at(&mut self, src: ChunkId, src_offset: usize, dst: &mut [u8]) -> Result<(), BackendError> {
        let n = dst.len();
        if n == 0 {
            return Ok(());
        }
        assert!(src_offset + n <= self.chunks.chunks[src].bytes, "WGPU readback past source extent");
        let align = wgpu::COPY_BUFFER_ALIGNMENT as usize;
        let aligned_start = src_offset / align * align;
        let delta = src_offset - aligned_start;
        let copy_len = reserved_size(delta + n);
        let src = &self.chunks.chunks[src].buffer.wgpu().buffer;

        let download_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DownloadBuffer"),
            size: copy_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("CopyBufferEncoder") });
        encoder.copy_buffer_to_buffer(src, aligned_start as u64, &download_buffer, 0, copy_len as u64);

        // Submit the command to the GPU
        let command_buffer = encoder.finish();
        self.queue.submit(Some(command_buffer));

        // Create a channel to notify when mapping is complete
        let (tx, rx) = std::sync::mpsc::channel();

        // Map the download buffer asynchronously
        download_buffer.map_async(wgpu::MapMode::Read, 0..download_buffer.size(), move |result| {
            // Notify the main thread when the mapping is done
            tx.send(result).unwrap();
        });

        // Poll the device to wait for the buffer mapping to complete
        self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap(); // Make sure polling completes

        // Wait for the map operation to complete
        let mapping_result = rx.recv().unwrap();
        mapping_result.unwrap(); // Ensure the mapping was successful

        let mapped_range = download_buffer.get_mapped_range(0..download_buffer.size());
        dst.copy_from_slice(&mapped_range[delta..delta + n]);
        drop(mapped_range);
        download_buffer.unmap();

        Ok(())
    }
}

impl WGPUDevice {
    pub fn info(&self) -> Arc<DeviceInfo> {
        self.dev_info.clone()
    }

    pub fn free_compute(&self) -> u128 {
        self.dev_info.compute
    }

    pub fn compile(&mut self, kernel: &Kernel, _debug_asm: bool) -> Result<DeviceProgramId, BackendError> {
        // Debugging TBD: render takes no debug flag, so WGSL source
        // is not printed here.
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
        let Some(Op::Source(source)) = order.next() else {
            return Err(BackendError { status: ErrorStatus::KernelCompilation, context: "fourth op is not Source".into() });
        };
        let lws: [u32; 3] = *lws;

        let shader_module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(source.as_str())),
        });

        let name = format!("k_lws_{}", lws.iter().map(ToString::to_string).collect::<Vec<_>>().join("_"),);

        // Scalar `Variable` params: collect their param ordinals and lay out
        // the WGSL `Params` uniform struct (scalars in declaration order).
        let mut variables: Vec<(usize, DType, usize)> = Vec::new();
        let mut param_index = 0usize;
        let mut op_id = kernel.head;
        let mut offset = 0usize;
        let mut max_align = 1usize;
        while !op_id.is_null() {
            if let Op::Param { kind, dtype, .. } = kernel.ops[op_id].op {
                if kind == ParamKind::Variable {
                    let (size, align) = uniform_scalar_layout(dtype)?;
                    offset = offset.div_ceil(align) * align;
                    variables.push((param_index, dtype, offset));
                    offset += size;
                    max_align = max_align.max(align);
                }
                param_index += 1;
            }
            op_id = kernel.next_op(op_id);
        }
        let uniform_size = if variables.is_empty() {
            0
        } else {
            let align = max_align.max(4);
            offset.div_ceil(align) * align
        };

        // Bind-group layout straight from the descriptor's `Params`: buffer
        // params bind read-only unless the kernel has any `GlobalMut`, in which
        // case all buffers are read-write so an in-place update can alias the
        // destination; scalar `Variable` params share one uniform buffer.
        let has_mut = params.iter().any(|kind| *kind == ParamKind::GlobalMut);
        let mut bg_layout_entries: Vec<wgpu::BindGroupLayoutEntry> = params
            .iter()
            .filter_map(|kind| match kind {
                ParamKind::Global => Some(!has_mut),
                ParamKind::GlobalMut => Some(false),
                ParamKind::Variable => None,
            })
            .enumerate()
            .map(|(bind_id, ro)| wgpu::BindGroupLayoutEntry {
                binding: u32::try_from(bind_id).unwrap(),
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    has_dynamic_offset: false,
                    min_binding_size: None,
                    ty: wgpu::BufferBindingType::Storage { read_only: ro },
                },
                count: None,
            })
            .collect();
        let uniform_binding = if variables.is_empty() {
            None
        } else {
            let binding = u32::try_from(bg_layout_entries.len()).unwrap();
            bg_layout_entries.push(wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(uniform_size as u64),
                    ty: wgpu::BufferBindingType::Uniform,
                },
                count: None,
            });
            Some(binding)
        };

        let bind_group_layout =
            self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &bg_layout_entries });

        let pipeline_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            module: &shader_module,
            entry_point: Some(&name),
            layout: Some(&pipeline_layout),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        let gws = gws.to_vec();
        let id = self.programs.push(WGPUProgram {
            name,
            shader: shader_module,
            pipeline,
            bind_group_layout,
            gws,
            uniform_binding,
            variables,
            uniform_size,
        });

        Ok(id)
    }

    pub fn release(&mut self, program_id: DeviceProgramId) {
        self.programs.remove(program_id);
    }

    /// Staged copy into this device's pool, mirroring Vulkan: every source
    /// lands in a host staging chunk first, then `queue.write_buffer` moves
    /// it into the destination buffer. `&mut` (unlike Vulkan's `&self`):
    /// the pending micro-batch window must flush before the staging read,
    /// or the read races unsubmitted launches.
    pub fn copy(&mut self, src: &Placement, dst: &Placement, bytes: Dim) -> Result<(), BackendError> {
        debug_assert!(bytes >= 0, "WGPU copy of negative bytes");
        let [src_shard] = &src.shards[..] else {
            todo!("WGPU copy of multi-shard source placement")
        };
        let [dst_shard] = &dst.shards[..] else {
            todo!("WGPU copy of multi-shard destination placement")
        };
        debug_assert_eq!(dst_shard.pool, self.memory_pool, "WGPU copy destination is not on this device");
        self.flush_window()?;
        let stage = Pool::Host.allocate(bytes)?;
        let host = super::host::pool();
        let mut hpool = super::lock(Pool::Host, host);
        let stage_ptr = hpool.buffer_ptr_mut(stage);
        let n = bytes as usize;
        let stage_slice = unsafe { std::slice::from_raw_parts_mut(stage_ptr, n) };
        match src_shard.pool {
            p if p == self.memory_pool => {
                let Pool::WGPU(id) = p else {
                    unreachable!("WGPU copy source pool is not WGPU")
                };
                super::lock(self.memory_pool, pool(id)?).pool_to_host_at(src_shard.chunk, src_shard.offset, stage_slice)?;
            }
            Pool::Host => {
                let src_bytes = hpool.get_buffer(src_shard.chunk);
                assert!(src_shard.offset + n <= src_bytes.len(), "WGPU copy source host buffer is short");
                unsafe { std::ptr::copy_nonoverlapping(src_bytes.as_ptr().add(src_shard.offset), stage_ptr, n) };
            }
            #[cfg(unix)]
            Pool::Disk => {
                // Straight from the file mapping into the staging chunk.
                // The chunk stays mapped across the memcpy (released
                // caller-side with the plan's deaths).
                let disk = super::disk::pool();
                let dpool = super::lock(Pool::Disk, disk);
                let (base, extent) = dpool.mapped_ptr(src_shard.chunk);
                assert!(src_shard.offset + n <= extent as usize, "WGPU disk copy source extent exceeded");
                let ptr = unsafe { base.add(src_shard.offset) };
                let m = bytes.min(extent - src_shard.offset as Dim);
                debug_assert!(m >= 0, "WGPU copy mapped extent is negative");
                unsafe { std::ptr::copy_nonoverlapping(ptr, stage_ptr, m as usize) };
            }
            #[cfg(windows)]
            Pool::Disk => todo!("WGPU copy from disk on windows"),
            p => {
                // Other device pools read back through their own ordered path.
                assert_eq!(src_shard.offset, 0, "WGPU copy from {p:?} with a nonzero source offset");
                p.pool_to_host(src_shard.chunk, stage_slice)?;
            }
        }
        let Pool::WGPU(id) = dst_shard.pool else {
            unreachable!("WGPU copy destination pool is not WGPU")
        };
        assert_eq!(
            dst_shard.offset % wgpu::COPY_BUFFER_ALIGNMENT as usize,
            0,
            "WGPU copy destination offset is not copy-aligned"
        );
        let padded_len = reserved_size(n);
        let mut padded = vec![0u8; padded_len];
        padded[..n].copy_from_slice(stage_slice);
        let dst_pool = super::lock(self.memory_pool, pool(id)?);
        self.queue.write_buffer(
            &dst_pool.chunks.chunks[dst_shard.chunk].buffer.wgpu().buffer,
            dst_shard.offset as u64,
            &padded,
        );
        // Staging is caller-owned: release it through the held guard
        // (Pool::release would re-lock the held host pool).
        hpool.release(stage);
        Ok(())
    }

    /// Timed launch for autotune: the pending window is submitted first, then
    /// the kernel runs solo and the wall-clock nanos are measured around
    /// submit-to-poll(Wait).
    pub fn launch_timed(&mut self, program_id: DeviceProgramId, args: &[LaunchArg]) -> Result<u64, BackendError> {
        self.flush_window()?;
        let start = Instant::now();
        let mut solo = vec![(program_id, args.to_vec())];
        self.record_and_submit(&mut solo)?;
        self.device
            .poll(PollType::Wait { submission_index: None, timeout: None })
            .map_err(|e| BackendError { status: ErrorStatus::KernelSync, context: format!("wgpu poll: {e:?}").into() })?;
        Ok(start.elapsed().as_nanos() as u64)
    }

    /// Records every pending launch into ONE command encoder (one compute
    /// pass each, program order) and submits with a single `queue.submit`.
    fn flush_window(&mut self) -> Result<(), BackendError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let mut pending = std::mem::take(&mut self.pending);
        self.record_and_submit(&mut pending)
    }

    /// Flushes pending launches and waits for the device to finish them.
    pub fn synchronize(&mut self) -> Result<(), BackendError> {
        self.flush_window()?;
        self.device
            .poll(PollType::Wait { submission_index: None, timeout: None })
            .map(|_| ())
            .map_err(|e| BackendError { status: ErrorStatus::KernelSync, context: format!("wgpu poll: {e:?}").into() })
    }

    /// Locks this device's pool (device → pool, never the reverse) for the
    /// buffer handles, records and submits the window.
    fn record_and_submit(&mut self, pending: &mut Vec<(DeviceProgramId, Vec<LaunchArg>)>) -> Result<(), BackendError> {
        let Pool::WGPU(id) = self.memory_pool else {
            unreachable!("WGPU device with non-WGPU pool")
        };
        let pool_arc = pool(id).expect("flush on unavailable WGPU pool");
        let memory_pool = super::lock(self.memory_pool, &pool_arc);
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Kernel::enqueue") });
        let mut uniform_buffers: Vec<wgpu::Buffer> = Vec::new();
        for (program_id, args) in pending.drain(..) {
            let program = &self.programs[program_id];
            let set;
            let mut uniform_keep = None;
            {
                let mut binds: Vec<wgpu::BindGroupEntry> = Vec::new();
                let mut bind_id = 0u32;
                for arg in &args {
                    if let LaunchArg::Buffer { chunk, .. } = arg {
                        let buffer = &memory_pool.chunks.chunks[*chunk].buffer.wgpu().buffer;
                        binds.push(wgpu::BindGroupEntry { binding: bind_id, resource: buffer.as_entire_binding() });
                        bind_id += 1;
                    }
                }
                if let Some(binding) = program.uniform_binding {
                    let mut bytes = vec![0u8; program.uniform_size];
                    for &(arg_index, dtype, offset) in &program.variables {
                        let Some(LaunchArg::Variable(value)) = args.get(arg_index) else {
                            return Err(BackendError {
                                status: ErrorStatus::KernelLaunch,
                                context: format!("wgpu: uniform arg {arg_index} is not a variable").into(),
                            });
                        };
                        write_uniform_arg(&mut bytes, offset, dtype, *value)?;
                    }
                    let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Params"),
                        size: program.uniform_size as u64,
                        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    self.queue.write_buffer(&uniform, 0, &bytes);
                    uniform_keep = Some(uniform);
                    binds.push(wgpu::BindGroupEntry {
                        binding,
                        resource: uniform_keep.as_ref().unwrap().as_entire_binding(),
                    });
                }
                set = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &program.bind_group_layout,
                    entries: &binds,
                });
            }
            if let Some(uniform) = uniform_keep {
                uniform_buffers.push(uniform);
            }
            {
                let mut cpass = encoder
                    .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("Kernel::enqueue"), timestamp_writes: None });
                cpass.set_pipeline(&program.pipeline);
                cpass.set_bind_group(0, &set, &[]);
                cpass.insert_debug_marker(&program.name);
                let default_gws = GwsDim::Const(1);
                let grid = |gdim: &GwsDim| -> u32 {
                    gdim.eval(&mut |ordinal| match &args[ordinal] {
                        LaunchArg::Variable(c) => c.as_dim().unwrap(),
                        LaunchArg::Buffer { .. } => unreachable!("gws param must be a Variable launch arg"),
                    })
                    .try_into()
                    .unwrap()
                };
                cpass.dispatch_workgroups(
                    grid(program.gws.first().unwrap_or(&default_gws)),
                    grid(program.gws.get(1).unwrap_or(&default_gws)),
                    grid(program.gws.get(2).unwrap_or(&default_gws)),
                );
            }
        }
        self.queue.submit(Some(encoder.finish()));
        drop(uniform_buffers);
        Ok(())
    }
}

/// A scheduled WGPU partition mirroring [`super::vulkan::VulkanPartition`]:
/// commands plus per-def allocation plans and deaths. No worker thread — the
/// device records every launch into its in-order micro-batch window directly.
#[derive(Debug)]
pub(crate) struct WGPUPartition {
    pub(crate) cmds: Vec<Cmd>,
    deaths: Vec<Vec<OpId>>,
    allocs: Vec<Vec<AllocPlan>>,
    pub(crate) dev: u16,
}

impl WGPUDevice {
    pub(crate) fn schedule(cmds: Vec<Cmd>, outputs: &Set<OpId>, live_out: Set<OpId>, dev: u16) -> WGPUPartition {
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
        let mut parent: Map<OpId, OpId> = Map::default();
        let canon = |mut slot: OpId, parent: &Map<OpId, OpId>| -> OpId {
            while let Some(&p) = parent.get(&slot) {
                slot = p;
            }
            slot
        };
        let mut spec: Map<OpId, (DType, Vec<OpId>)> = Map::default();
        let mut paired: Set<OpId> = Set::default();
        let mut allocs: Vec<Vec<AllocPlan>> = Vec::with_capacity(cmds.len());
        for (idx, cmd) in cmds.iter().enumerate() {
            match cmd {
                Cmd::Launch { outputs: defs, .. } => {
                    let mut plans: Vec<AllocPlan> = Vec::with_capacity(defs.len());
                    for (slot, dtype, dims) in defs {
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
                            plans.push(AllocPlan::Reuse(dead));
                        } else {
                            plans.push(AllocPlan::Fresh);
                        }
                        spec.insert(*slot, (*dtype, dims.clone()));
                    }
                    allocs.push(plans);
                }
                Cmd::Alias { class, to } => {
                    let root = canon(*to, &parent);
                    parent.insert(*class, root);
                    allocs.push(Vec::new());
                }
                Cmd::Copy { .. } => unreachable!("copies are Copy partitions, never device runs"),
            }
        }
        WGPUPartition { cmds, deaths, allocs, dev }
    }
}

impl WGPUPartition {
    pub(crate) fn replay(
        &self,
        dev: &mut WGPUDevice,
        resolved: &mut Map<OpId, Arc<Placement>>,
        vars: &Map<OpId, Constant>,
        dims: &Map<OpId, Dim>,
    ) -> Result<Vec<Arc<Placement>>, BackendError> {
        let my_pool = dev.memory_pool;
        let Pool::WGPU(pool_id) = my_pool else {
            unreachable!("WGPU device with non-WGPU pool")
        };
        let mut slot_chunk: Map<OpId, (ChunkId, usize, usize)> = Map::default();
        for (slot, placement) in resolved.iter() {
            if let Some(shard) = placement.shards.iter().find(|s| s.pool == my_pool) {
                slot_chunk.insert(*slot, (shard.chunk, shard.offset, shard.len));
            }
        }
        let mut fresh: Map<OpId, usize> = Map::default();
        let mut stashed: Map<OpId, (ChunkId, usize, usize)> = Map::default();
        let dims_map: Map<OpId, Dim> = dims.iter().map(|(s, d)| (*s, *d)).collect();
        debug_assert_eq!(self.cmds.len(), self.allocs.len(), "replay alloc plan length mismatch");
        debug_assert_eq!(self.cmds.len(), self.deaths.len(), "replay death length mismatch");
        for (idx, cmd) in self.cmds.iter().enumerate() {
            match cmd {
                Cmd::Launch { program, args, outputs } => {
                    for ((slot, dtype, out_dims), plan) in outputs.iter().zip(self.allocs[idx].iter()) {
                        if slot_chunk.contains_key(slot) {
                            continue;
                        }
                        let chunk = match plan {
                            AllocPlan::Reuse(dead) => stashed.remove(dead),
                            AllocPlan::Fresh => None,
                        };
                        let (chunk_id, offset, len) = match chunk {
                            Some(region) => region,
                            None => {
                                let el = Dim::from(dtype.bit_size() / 8);
                                let bytes = out_dims.iter().map(|d| dims_map[d]).fold(el, |a, b| a * b);
                                if bytes < 0 {
                                    return Err(BackendError {
                                        status: ErrorStatus::MemoryAllocation,
                                        context: format!("replay allocated negative bytes for {slot:?}").into(),
                                    });
                                }
                                let id = super::lock(my_pool, pool(pool_id)?).allocate(bytes)?;
                                (id, 0, bytes as usize)
                            }
                        };
                        slot_chunk.insert(*slot, (chunk_id, offset, len));
                        fresh.insert(*slot, len);
                    }
                    let mut launch_args: Vec<LaunchArg> = Vec::with_capacity(args.len());
                    for slot in args {
                        if let Some((chunk, offset, len)) = slot_chunk.get(slot) {
                            launch_args.push(LaunchArg::Buffer { chunk: *chunk, offset: *offset, len: *len });
                        } else if let Some(c) = vars.get(slot) {
                            launch_args.push(LaunchArg::Variable(*c));
                        } else {
                            return Err(BackendError {
                                status: ErrorStatus::KernelLaunch,
                                context: format!("replay: launch slot {slot:?} is neither placed nor bound").into(),
                            });
                        }
                    }
                    debug_assert!(
                        dev.programs.contains_id(program.program_id),
                        "replay: launch of unknown program"
                    );
                    dev.pending.push((program.program_id, launch_args));
                }
                Cmd::Alias { class, to } => {
                    let region = *slot_chunk.get(to).ok_or_else(|| BackendError {
                        status: ErrorStatus::KernelLaunch,
                        context: format!("replay: alias target {to:?} is unplaced").into(),
                    })?;
                    slot_chunk.insert(*class, region);
                }
                Cmd::Copy { .. } => unreachable!("copies are Copy partitions, never device runs"),
            }
            for dead in &self.deaths[idx] {
                if let Some(region) = slot_chunk.remove(dead)
                    && fresh.contains_key(dead)
                    && !stashed.values().any(|&c| c == region)
                {
                    stashed.insert(*dead, region);
                }
            }
        }
        if self.cmds.iter().any(|cmd| matches!(cmd, Cmd::Launch { .. })) {
            dev.flush_window()?;
        }
        for (slot, len) in fresh.iter() {
            if let Some((chunk, offset, _)) = slot_chunk.get(slot) {
                resolved.insert(
                    *slot,
                    Arc::new(Placement { shards: vec![Shard { pool: my_pool, chunk: *chunk, offset: *offset, len: *len }] }),
                );
            }
        }
        let mut dead_placements: Vec<Arc<Placement>> = Vec::new();
        for dead in self.deaths.iter().flatten() {
            if let Some(placement) = resolved.remove(dead) {
                dead_placements.push(placement);
            }
        }
        if !stashed.is_empty() {
            let mut pool_guard = super::lock(my_pool, pool(pool_id)?);
            for (_, (chunk, _, _)) in stashed.drain() {
                pool_guard.release(chunk);
            }
        }
        Ok(dead_placements)
    }
}

/// Flushes the device's pending micro-batch window. Called by the `mod.rs`
/// dispatch before every WGPU sync point (pool_to_host / release), so pool
/// operations never race unsubmitted launches.
pub(super) fn flush_pending(id: u16) -> Result<(), BackendError> {
    let dev = device(id)?;
    let mut dev = dev.lock().unwrap_or_else(|_| panic!("WGPU device lock poisoned"));
    dev.flush_window()
}
